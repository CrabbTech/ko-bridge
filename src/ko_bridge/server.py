"""The ko-bridge MCP server: lets a model drive a connected EP-133 K.O. II.

Runs over stdio (Claude Desktop, Claude Code). Every tool talks to the real device; one device
operation at a time (a process lock here, epsysex's file lock across processes); anything longer than a chat tool call
runs as a job.
"""
from __future__ import annotations

import contextlib
import functools
import glob
import importlib.metadata
import math
import os
import threading
import time
from typing import Annotated, Any, Literal
from uuid import uuid4

import mido
from mcp import MCPError
from mcp.server import CacheHint, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field as Param

from . import chopper as CH
from . import config as C
from . import embeddings as EMB
from . import gemini_producer as GP
from . import groove as GR
from . import knowledge, player
from . import library as L
from . import project as PJ
from .audio import find_audio_input
from . import ep133 as E
from .ep133 import DELETE_ACK, EP133, OVERWRITE_ACK, CheckpointKind, SampleRate
from .jobs import Job, Jobs, check
from .midi import Midi, find_port
from .project import Group, PadLabel, PadSpec, PatternSpec, ProjectSpec

INSTRUCTIONS = """ko-bridge controls a Teenage Engineering EP-133 K.O. II plugged into this computer.
Start with get_guide("quickstart") (five moves, a minute to read), then get_status. The device's sounds live in a
shared library (list_sounds, upload_sound); a project slot (1-9) holds pads, patterns, scenes, BPM and FX and is
written as a whole from a spec (write_project, with assign_pads and write_pattern as short forms); every write is
checkpointed and read back, one that fails that check is taken back, and restore_checkpoint puts a slot back to its state
before the last write. A sound is copied into the library before its slot is replaced or deleted. panic silences the
device. Playback from the Mac needs the device set to receive MIDI clock
(human_steps("midi_clock_in")); play_pattern then records the result and grades it against the grid, play_notes plays
pads live. Anything longer than about 25 s comes back at once as a job: poll job_status(job_id) and send no other
device calls meanwhile. System settings cannot be read or written over USB: human_steps gives the key presses,
and search_manual searches the device's own guide."""


def _version() -> str:
    try:
        return importlib.metadata.version("ko-bridge")
    except importlib.metadata.PackageNotFoundError:
        return "0.0.0"


_STATIC = CacheHint(ttl_ms=3_600_000, scope="public")
CACHE_HINTS = {"tools/list": _STATIC, "prompts/list": _STATIC, "resources/list": _STATIC, "resources/templates/list": _STATIC,
               "server/discover": _STATIC}

_server = MCPServer("ko-bridge", title="EP-133 K.O. II bridge", instructions=INSTRUCTIONS, version=_version(), cache_hints=CACHE_HINTS)


class _Registrar:
    """Wraps every tool so refusals and device errors reach the model as readable tool errors."""

    def __init__(self, server):
        self._s = server

    def __getattr__(self, name):
        return getattr(self._s, name)

    def tool(self, **kw):
        def deco(fn):
            kw.setdefault("title", fn.__name__.replace("_", " ").capitalize())

            @functools.wraps(fn)
            def wrapped(*a, **k):
                try:
                    return fn(*a, **k)
                except (ToolError, MCPError):
                    raise
                except Exception as e:
                    raise ToolError(f"{type(e).__name__}: {e}") from e
            self._s.tool(**kw)(wrapped)
            return wrapped
        return deco


mcp = _Registrar(_server)
_device_lock = threading.Lock()
JOBS = Jobs()
SYNC_LIMIT = float(os.environ.get("KO_BRIDGE_SYNC_LIMIT", "25"))
# After a project switch or reload the device needs a moment: the epsysex docs saw MIDI floods when transport started at
# once, and this bridge saw the USB audio output stuck on one repeating packet when a note hit 3 s after a switch.
SETTLE_SECONDS = 6.0
# Sample names: the epsysex docs say up to 20 ASCII characters, but this device rejected a 19-character name with
# "invalid length" (metadata set after the PCM had landed, leaving a nameless slot); 16 is safe.
NAME_LIMIT = 16

RO = ToolAnnotations(read_only_hint=True, open_world_hint=False)
RW = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)
SETS = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
OVERWRITES = ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=False)

Project = Annotated[int, Param(ge=1, le=9, description="project slot 1-9")]
Slot = Annotated[int, Param(ge=1, le=999, description="sample slot 1-999")]
Bpm = Annotated[float, Param(ge=40, le=399, description="BPM")]
Bars = Annotated[int, Param(ge=1, le=99)]
GuideTopic = Literal["quickstart", "device", "project", "library", "human", "manual"]
HumanStepTopic = Literal[tuple(sorted(knowledge.HUMAN_STEPS))]
MidiClock = Literal["unknown", "off", "in", "out"]


# ------------------------------------------------------------------ plumbing

def _cfg() -> C.Config:
    return C.Config.load()


def _ports(cfg: C.Config) -> tuple[dict[str, Any], list[str]]:
    """The device's ports, None for one that is missing or cannot be told from others, and what was said about the latter."""
    ports, errors = {}, []
    for name, look in (("midi_in", lambda: find_port(mido.get_input_names(), cfg.midi_hint)), ("midi_out", lambda: find_port(mido.get_output_names(), cfg.midi_hint)),
                       ("audio", lambda: find_audio_input(cfg.audio_hint))):
        try:
            ports[name] = look()
        except RuntimeError as e:
            ports[name] = None
            errors.append(str(e))
    return ports, list(dict.fromkeys(errors))


def _require_midi(cfg: C.Config) -> None:
    if find_port(mido.get_output_names(), cfg.midi_hint) is None:
        raise RuntimeError("EP-133 not found over USB MIDI: connect it with USB-C and leave it on its normal screen")


@contextlib.contextmanager
def _device(timeout: float = 3.0):
    """The connected device, held exclusively by this process. A call that cannot get it in `timeout` says which job has it."""
    if JOBS.over:
        raise RuntimeError("the server is about to end")
    if not _device_lock.acquire(timeout=timeout):
        running = JOBS.running()
        if running:
            j = running[0].snapshot()
            if not running[0].background:
                raise RuntimeError(f"the EP-133 is busy with another call ({j['kind']} '{j['name']}', {j['stage']}, about {j['remaining_seconds']} s left); retry then, or panic() stops it")
            raise RuntimeError(f"the EP-133 is busy with job {j['job_id']} ({j['kind']} '{j['name']}', {j['stage']}, about {j['remaining_seconds']} s left): poll job_status, or cancel_job, then retry")
        raise RuntimeError("the EP-133 is busy with another call; retry in a moment")
    try:
        cfg = _cfg()
        _require_midi(cfg)
        yield EP133(port_hint=cfg.midi_hint), cfg
    finally:
        _device_lock.release()


def _stage(job: Job | None, text: str) -> None:
    if job is not None:
        job.stage = text


def _cancel(job: Job | None):
    return job.cancel if job is not None else None


def _run_or_job(kind: str, name: str, expected_seconds: float, wait: bool | None, work) -> dict[str, Any]:
    """Run `work(job)` inline when it fits in a tool call, else on a background job. wait=True forces inline, wait=False forces a job."""
    if wait is True or (wait is None and expected_seconds <= SYNC_LIMIT):
        return JOBS.run(kind, name, expected_seconds, work)
    job = JOBS.start(f"{C.new_id(f'job-{name}')}-{uuid4().hex[:4]}", kind, name, expected_seconds, work)
    return {"job_id": job.id, "status": "running", "kind": kind, "expected_seconds": round(expected_seconds, 1),
            "note": f"about {expected_seconds:.0f} s of work, longer than a chat tool call allows, so it runs in the background: poll job_status(\"{job.id}\") every few seconds until status is done; its result is exactly what a direct call returns."}


def _pause(job: Job | None, seconds: float) -> None:
    """Sleep, unless the work is cancelled meanwhile."""
    cancel, until = _cancel(job), time.monotonic() + seconds
    if cancel is None:
        time.sleep(seconds)
        return
    while (left := until - time.monotonic()) > 0:
        check(cancel)
        time.sleep(min(0.1, left))


def _joined(*warnings: str | None) -> dict[str, str]:
    """The warnings there are as one `warning` entry of a result."""
    said = [w for w in warnings if w]
    return {"warning": "; ".join(said)} if said else {}


def _settle(job: Job | None) -> float:
    """Wait until SETTLE_SECONDS have passed since the last FILE session; returns how long it waited."""
    remaining = E.LAST_FILE_IO + SETTLE_SECONDS - time.monotonic()
    if remaining > 0:
        _stage(job, f"settling {remaining:.1f} s after FILE traffic")
        _pause(job, remaining)
        return remaining
    return 0.0


def _audio_index(cfg: C.Config, record: bool) -> int | None:
    if not record:
        return None
    dev = find_audio_input(cfg.audio_hint)
    return None if dev is None else dev["index"]


def _take_id(kind: str) -> str:
    return f"{C.new_id(kind)}-{uuid4().hex[:4]}"


def _save_take(tid: str, recording, meta: dict[str, Any]) -> dict[str, Any]:
    wav = C.file_path("takes", tid + ".wav")
    recording.save(wav)
    info = {"take_id": tid, "wav": wav, "samplerate": recording.samplerate, "marks": recording.marks, **meta, **player.levels(recording)}
    C.write_json(C.file_path("takes", tid + ".json"), info)
    return {k: v for k, v in info.items() if k != "marks"}


def _safe_id(take_id: str) -> str:
    if not take_id or any(c in take_id for c in "/\\\x00") or take_id in (".", ".."):
        raise ValueError(f"{take_id!r} is not a take id (list_takes shows them)")
    return take_id


def _wav_to_pcm(path: str, samplerate: int, mono: bool, normalize_dbfs: float | None) -> tuple[bytes, dict[str, Any]]:
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    path = os.path.expanduser(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no such WAV: {path}")
    x, sr = sf.read(path, dtype="float64", always_2d=True)
    if mono and x.shape[1] > 1:
        x = x.mean(axis=1, keepdims=True)
    if x.shape[1] > 2:
        raise ValueError("the EP-133 takes mono or stereo samples")
    if sr != samplerate:
        g = math.gcd(int(sr), int(samplerate))
        x = resample_poly(x, samplerate // g, int(sr) // g, axis=0)
    if normalize_dbfs is not None:
        peak = float(np.max(np.abs(x))) if len(x) else 0.0
        if peak > 0:
            x = x * (10 ** (normalize_dbfs / 20.0) / peak)
    x = np.clip(x, -1.0, 1.0)
    seconds = len(x) / samplerate
    limit = 40.0 if x.shape[1] == 1 else 20.0
    if seconds > limit:
        raise ValueError(f"{seconds:.1f} s is over the device limit of {limit:.0f} s for {'mono' if x.shape[1] == 1 else 'stereo'} samples; trim the file first")
    source = sf.info(path)
    pcm = (x * 32767.0).astype("<i2").tobytes()
    if source.subtype == "PCM_16" and sr == samplerate and source.channels == x.shape[1] and normalize_dbfs is None:
        pcm = sf.read(path, dtype="int16", always_2d=True)[0].astype("<i2").tobytes()        # nothing to convert: sample for sample
    return pcm, {"source_samplerate": int(sr), "source_channels": int(source.channels), "channels": int(x.shape[1]),
                 "frames": int(len(x)), "seconds": round(seconds, 3)}


# ------------------------------------------------------------------ status and knowledge

@mcp.tool(annotations=RO)
def get_status() -> dict[str, Any]:
    """Connection state of the EP-133, what the human has told the bridge about its settings, the active project, the
    library summary, running jobs and recent takes. Call this first."""
    cfg = _cfg()
    ports, unusable = _ports(cfg)
    connected = bool(ports["midi_out"] and ports["midi_in"])
    out: dict[str, Any] = {
        "device": {"midi_in": ports["midi_in"], "midi_out": ports["midi_out"], "audio_device": ports["audio"] and ports["audio"]["name"],
                   "connected": connected,
                   "hint": "; ".join(unusable) if unusable else None if connected else "no EP-133 MIDI port on this computer: connect it over USB-C and leave it on its normal screen"},
        "settings_per_human": {"midi_clock": cfg.midi_clock, "note": "system settings cannot be read over USB; set_config records what the human set"},
        "default_bpm": cfg.default_bpm,
        "scratch_project": cfg.scratch_project,
        "latency_ms": cfg.latency_ms,
        "jobs_running": [j.snapshot() for j in JOBS.running()],
        "home": C.HOME,
    }
    lib = C.read_json(os.path.join(C.HOME, "library.json"))
    if lib:
        occupied = {int(n["id"]) for n in lib["sounds"]}
        out["library"] = {"listed_at": lib["time"], "sounds": len(occupied), "mb": round(sum(int(n["size"]) for n in lib["sounds"]) / 1e6, 2),
                          "first_free_slots_600_plus": [s for s in range(600, 1000) if s not in occupied][:8]}
    takes_dir = os.path.join(C.HOME, "takes")
    if os.path.isdir(takes_dir):
        files = sorted((f for f in os.listdir(takes_dir) if f.endswith(".json")), key=lambda f: os.path.getmtime(os.path.join(takes_dir, f)))
        out["takes"] = [f[:-5] for f in files][-10:]
    if connected and not JOBS.running() and _device_lock.acquire(timeout=0.2):
        try:
            out["active_project"] = EP133(port_hint=cfg.midi_hint).active_project()
        except Exception as e:
            out["active_project"] = {"error": f"{type(e).__name__}: {e}"}
        finally:
            _device_lock.release()
    secrets = C.load_secrets()
    out["gemini"] = {"api_key": "set" if (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")) else "missing",
                     "secrets_file": secrets.get("file"), "lyria_model": GP.LYRIA_MODEL, "embedding_model": EMB.MODEL,
                     "note": "generate_lyria_chop_group, the Gemini path of critique_take and the semantic sound tools "
                             "(search_sounds semantic=True, find_similar_sounds, vibe_distance) need the key; critique_take falls back to a labelled no-model path without it"}
    try:
        idx = EMB.index_status()
        out["embedding_index"] = {k: idx.get(k) for k in ("exists", "items", "built", "stale", "missing", "changed", "action") if idx.get(k) is not None}
    except Exception as e:   # the status must never fail because of the vector store
        out["embedding_index"] = {"error": f"{type(e).__name__}: {e}"}
    if cfg.midi_clock != "in":
        out["notes_for_human"] = ["play_pattern needs MIDI clock set to receive on the device: human_steps('midi_clock_in'), then set_config(midi_clock='in')"]
    return out


@mcp.tool(annotations=RO)
def get_guide(topic: GuideTopic = "quickstart", section: str | None = None) -> str:
    """Reference: quickstart (a beat in five moves), device (what was verified on the real EP-133), project (the write_project spec), library (finding sounds: measured features, labels, meaning and examples; vibe distance), human (the human_steps topics), manual (Teenage Engineering's own guide, if fetched locally: its contents, or with section= one page or section of it)."""
    return knowledge.guide(topic, section)


@mcp.tool(annotations=RO)
def search_manual(query: str) -> str:
    """Search the device's own manual (Teenage Engineering's EP-133 K.O. II guide, if fetched locally; get_guide("manual") says which version) for a word or phrase, or for pages with all its words; get_guide("manual", section=...) reads a whole section."""
    return knowledge.manual_search(query)


@mcp.tool(annotations=RO)
def human_steps(topic: HumanStepTopic) -> str:
    """Exact key presses for what only the human can do at the device: MIDI clock and channel settings, USB audio input mode, sample rate, selecting a project or group, sound edit, sampling, power-cycling after an error."""
    return knowledge.human_steps(topic)


@mcp.tool(annotations=SETS)
def set_config(midi_clock: MidiClock | None = None, default_bpm: Bpm | None = None, scratch_project: Project | None = None) -> dict[str, Any]:
    """Record facts the bridge cannot read from the device: the MIDI clock setting the human made (off/in/out), the default BPM, and a project slot the human has declared expendable."""
    cfg = _cfg()
    if midi_clock is not None:
        cfg.midi_clock = midi_clock
    if default_bpm is not None:
        cfg.default_bpm = float(default_bpm)
    if scratch_project is not None:
        cfg.scratch_project = int(scratch_project)
    cfg.save()
    return {"midi_clock": cfg.midi_clock, "default_bpm": cfg.default_bpm, "scratch_project": cfg.scratch_project}


# ------------------------------------------------------------------ sounds

@mcp.tool(annotations=RO)
def list_sounds(min_slot: Slot = 1, max_slot: Slot = 999, refresh: bool = True) -> dict[str, Any]:
    """Occupied sample slots with name and size (factory banks: kick 1-99, snare 100-199, hat 200-299, perc 300-399, bass 400-499, melodic 500-599), and the free slots from 600 up. refresh=False reads the cached list."""
    lib = None if refresh else C.read_json(os.path.join(C.HOME, "library.json"))
    if lib is None:
        with _device() as (ep, _cfg_):
            nodes = ep.list_sounds()
        listed_at = time.strftime("%Y-%m-%d %H:%M:%S")
    else:
        nodes, listed_at = lib["sounds"], lib["time"]
    occupied = {int(n["id"]) for n in nodes}
    lib = L.Library()
    rows = []
    for n in sorted(nodes, key=lambda n: int(n["id"])):
        slot = int(n["id"])
        if not min_slot <= slot <= max_slot:
            continue
        rec = lib.get(slot)
        rows.append({"slot": slot, "name": (rec or {}).get("name") or n["name"], "category": (rec or {}).get("category"),
                     "kb": round(int(n["size"]) / 1024, 1)})
    free = [s for s in range(600, 1000) if s not in occupied]
    return {"listed_at": listed_at, "occupied": len(occupied), "total_mb": round(sum(int(n["size"]) for n in nodes) / 1e6, 2),
            "capacity_mb": 128, "sounds": rows, "free_slots_600_plus": free[:30], "free_count_600_plus": len(free),
            "note": "sizes are raw PCM bytes (2 bytes per frame per channel); describe_sound gives rate, channels and seconds"}


@mcp.tool(annotations=RO)
def describe_sound(slot: Slot) -> dict[str, Any]:
    """One slot's name, size, sample rate, channels, length in frames and seconds, and its metadata (trim, play mode, root note, bpm)."""
    with _device() as (ep, _c):
        return ep.sound_info(slot)


@mcp.tool(annotations=RW)
def audition_sound(slot: Slot) -> str:
    """Play a slot's raw sample on the device (no envelope or trim applied), to hear what is in it."""
    with _device() as (ep, _c):
        ep.audition(slot)
    return f"auditioned slot {slot}"


def _copy_seconds(slot: int | None) -> float:
    """About how long it takes to copy a slot into the library before it is replaced or deleted, from the last list of the
    slots: nothing when the slot is free or the library has its audio."""
    size = next((int(n["size"]) for n in (C.read_json(os.path.join(C.HOME, "library.json")) or {}).get("sounds", []) if int(n["id"]) == slot), 0)
    path = ((L.Library().get(slot) or {}).get("source") or {}).get("path") if size else None
    return 0.0 if not size or (path and os.path.exists(path) and os.path.getsize(path) == size) else 1.0 + size / 25000.0


def _record_of_file(lib: L.Library, path: str) -> dict[str, Any] | None:
    """The library record whose audio this file is, if it is one of the library's own."""
    real = os.path.realpath(os.path.expanduser(path))
    return next((r for r in lib.records.values() if (own := (r.get("source") or {}).get("path")) and os.path.realpath(own) == real), None)


@mcp.tool(annotations=RW)
def upload_sound(wav_path: str, slot: Slot | None = None, name: str | None = None, samplerate: SampleRate = 46875, mono: bool = True,
                 normalize_dbfs: Annotated[float | None, Param(le=0, description="peak-normalise to this dBFS; None keeps the level")] = None,
                 acknowledge_overwrite: str | None = None, wait: bool | None = None) -> dict[str, Any]:
    """Convert a WAV (any rate, mono or stereo) to the device's 16-bit PCM at `samplerate` and upload it into `slot` (default: the first free slot from 600), byte-verified by reading it back. Replacing an occupied slot needs acknowledge_overwrite="OVERWRITE SOUND N"; what it held is copied into the library first (`kept_copy` says where, and how load_sound puts it back). Long files run as a job (~24 KB/s)."""
    pcm, info = _wav_to_pcm(wav_path, samplerate, mono, normalize_dbfs)
    label = (name or os.path.splitext(os.path.basename(wav_path))[0])[:NAME_LIMIT]
    expected = len(pcm) / 24000.0 + len(pcm) / 30000.0 + 3.0 + _copy_seconds(slot)

    def work(job: Job | None) -> dict[str, Any]:
        with _device() as (ep, _c):
            _stage(job, "listing slots")
            occupied = {int(n["id"]) for n in ep.list_sounds()}
            target = slot
            if target is None:
                free = ep.free_slots(occupied)
                if not free:
                    raise RuntimeError("no free slot from 600 up; delete_sound frees one")
                target = free[0]
            _stage(job, f"uploading {len(pcm) // 1024} KB to slot {target}")
            r = ep.upload_sound(target, pcm, name=label, samplerate=samplerate, channels=info["channels"],
                                acknowledge_overwrite=acknowledge_overwrite, occupied=occupied)
            ep.list_sounds()   # refresh the cache
            lib = L.Library()
            known = _record_of_file(lib, wav_path)
            if known is not None and normalize_dbfs is not None:
                known = {**known, "id": None}            # described by that record, but not the same sound any more
            rec = lib.note_upload(target, pcm, samplerate, info["channels"], label, wav_path, source_record=known)
            r.update({"wav": wav_path, "source": info, "library": L.Library.row(rec),
                      "pad_hint": f"assign with assign_pads: slot {target}, trim_end {r['frames']} (or leave trim_end null)"})
            return r
    return _run_or_job("upload_sound", label, expected, wait, work)


@mcp.tool(annotations=RW)
def upload_sounds(wav_paths: list[str], start_slot: Slot | None = None, samplerate: SampleRate = 46875, mono: bool = True,
                  normalize_dbfs: float | None = None, wait: bool | None = None) -> dict[str, Any]:
    """Upload several WAVs into consecutive free slots (from start_slot, default the first free from 600), each byte-verified; runs as a job (a 12-chop crate of 2 s chops takes about 3 minutes)."""
    prepared = [(_wav_to_pcm(p, samplerate, mono, normalize_dbfs), os.path.splitext(os.path.basename(p))[0][:NAME_LIMIT], p) for p in wav_paths]
    total = sum(len(pcm) for (pcm, _i), _n, _p in prepared)
    expected = total / 24000.0 + total / 30000.0 + 3.0 * len(prepared)

    def work(job: Job | None) -> dict[str, Any]:
        results = []
        lib = L.Library()
        with _device() as (ep, _c):
            occupied = {int(n["id"]) for n in ep.list_sounds()}
            free = [s for s in ep.free_slots(occupied) if start_slot is None or s >= start_slot]
            if len(free) < len(prepared):
                raise RuntimeError(f"only {len(free)} free slots from {start_slot or 600}; need {len(prepared)}")
            for i, (((pcm, info), label, path), target) in enumerate(zip(prepared, free)):
                if job is not None and job.cancel.is_set():
                    break
                _stage(job, f"uploading {i + 1}/{len(prepared)}: {label} -> slot {target}")
                r = ep.upload_sound(target, pcm, name=label, samplerate=samplerate, channels=info["channels"], occupied=occupied)
                occupied.add(target)
                rec = lib.note_upload(target, pcm, samplerate, info["channels"], label, path)
                r.update({"wav": path, "source": info, "category": rec["category"]})
                results.append(r)
            ep.list_sounds()
        return {"uploaded": results, "slots": [r["slot"] for r in results], "bytes": sum(r["bytes"] for r in results),
                "seconds": round(sum(r["upload_seconds"] + r.get("readback_seconds", 0) for r in results), 1)}
    return _run_or_job("upload_sounds", f"crate-{len(prepared)}", expected, wait, work)


@mcp.tool(annotations=OVERWRITES)
def delete_sound(slot: Slot, acknowledge: Annotated[str, Param(description='must be exactly "DELETE SOUND <slot>"')], allow_factory: bool = False,
                 wait: bool | None = None) -> dict[str, Any]:
    """Delete a sample slot. The device has no undo, so what the slot holds is copied into the library first (without that copy nothing is deleted): `kept_copy` says where it is, and load_sound puts it back. Factory slots 1-599 need allow_factory=True. A long sound the library does not know yet is read as a job."""
    def work(job: Job | None) -> dict[str, Any]:
        with _device() as (ep, _c):
            _stage(job, f"copying slot {slot} into the library, then deleting it")
            out = ep.delete_sound(slot, acknowledge, allow_factory=allow_factory)
            if out["deleted"]:
                L.Library().forget_slot(slot)
        return out
    return _run_or_job("delete_sound", f"slot-{slot}", 2.0 + _copy_seconds(slot), wait, work)


# ------------------------------------------------------------------ projects

@mcp.tool(annotations=RO)
def describe_project(project: Project) -> dict[str, Any]:
    """Decode a project slot: assigned pads by group and keypad label (slot, trim, root, release, play mode), patterns with their events and fader lanes, scenes and the scene cursor, BPM, fader assignment, FX."""
    with _device() as (ep, _c):
        return ep.describe_project(project)


def _spec(spec) -> ProjectSpec:
    return spec if isinstance(spec, ProjectSpec) else ProjectSpec.model_validate(spec)


def _write(project: int, spec: ProjectSpec, label: str, reload: bool, wait: bool | None) -> dict[str, Any]:
    expected = 15.0 + 1.5 * len({p.slot for p in spec.pads if p.slot and p.trim_end is None})

    def work(job: Job | None) -> dict[str, Any]:
        with _device() as (ep, _c):
            _stage(job, f"reading project {project}")
            base, _meta, read_s = ep.read_project(project)
            slots = PJ.referenced_slots(spec)
            frames: dict[int, int] = {}
            if slots:
                _stage(job, "checking sound slots")
                occupied = {int(n["id"]) for n in ep.list_sounds()}
                missing = sorted(slots - occupied)
                if missing:
                    raise RuntimeError(f"sound slots {missing} are empty on the device; a pad assigned to them would play nothing (list_sounds, upload_sound)")
                frames = ep.frames_for_slots({p.slot for p in spec.pads if p.slot and p.trim_end is None})
            template = PJ.find_settings_template(str(ep.backup_root)) if (spec.bpm is not None or spec.fader_bases) else None
            pitches = None
            if PJ.concert_slots(spec):
                lib = L.Library()
                pitches = {}
                for rec in lib.records.values():
                    f = rec.get("features", {})
                    if rec.get("slot") is not None and f.get("midi_note") is not None and f.get("pitch_confidence", 0) > 0.5:
                        pitches[rec["slot"]] = float(f["midi_note"])
            tar, _doc, changes = PJ.compile_spec(spec, base, frames, template, pitch_by_slot=pitches)
            _stage(job, f"writing {len(tar) // 1024} KB")
            result = ep.write_project(project, tar, label, reload=reload, base=base)
            result["checkpoint_seconds"] = round(read_s, 2)
            result["changes"] = changes
            result["note"] = "allow about 6 s before starting playback so the sequencer settles on the new project"
            return result
    return _run_or_job("write_project", f"P{project}-{label}", expected, wait, work)


@mcp.tool(annotations=OVERWRITES)
def write_project(project: Project, spec: Annotated[ProjectSpec, Param(description='the format of get_guide("project")')], reload: bool = True, wait: bool | None = None) -> dict[str, Any]:
    """Write pads, patterns, fader lanes, scenes, BPM and FX into a project slot: compile the spec over the slot's current archive (unmentioned pads, patterns and members survive; `scene` changes scene 1 only, `scenes` replaces the whole list, neither leaves the scenes alone), checkpoint the slot, write, read back and compare byte for byte, then reload so the device plays it. When the comparison fails the previous archive is put back and this raises. `changes` in the result lists what the write did to the slot; describe_project shows the whole of it. About 13 s for a 60 KB project."""
    return _write(project, _spec(spec), "write", reload, wait)


@mcp.tool(annotations=OVERWRITES)
def assign_pads(project: Project, pads: list[PadSpec], wait: bool | None = None) -> dict[str, Any]:
    """Put sample slots on pads (group A-D, keypad label "." "0" "enter" "1".."9") with trim, root note, release and play mode. A pad's record is written whole, exactly as given: a field left out gets its default (trim the whole sample, amplitude 100, release 255, oneshot, no choke...), not the value the pad had, so repeat what should stay (describe_project shows it). Other pads and the rest of the project are untouched."""
    pads = [p if isinstance(p, PadSpec) else PadSpec.model_validate(p) for p in pads]
    return _write(project, ProjectSpec(pads=pads), "pads", True, wait)


@mcp.tool(annotations=OVERWRITES)
def write_pattern(project: Project, pattern: PatternSpec, bpm: Bpm | None = None, set_scene: bool = True, wait: bool | None = None) -> dict[str, Any]:
    """Write one group pattern (events by 16th step or tick, fader lanes) and, by default, point scene 1 at it for its group: the other groups of scene 1, every other scene, the song and the scene cursor stay as they are (play_pattern(scene=1) plays it wherever the cursor is). set_scene=False leaves the scenes alone altogether; only a slot without any scene gets scene 1 from the pattern. bpm patches the project tempo."""
    pattern = pattern if isinstance(pattern, PatternSpec) else PatternSpec.model_validate(pattern)
    spec = ProjectSpec(bpm=bpm, patterns=[pattern], scene=PJ.SceneSpec(patterns={pattern.group: pattern.number}) if set_scene else None)
    return _write(project, spec, f"{pattern.id}", True, wait)


@mcp.tool(annotations=SETS)
def select_project(project: Project) -> dict[str, Any]:
    """Make a project slot the active one (what pads, notes and playback use), from the Mac."""
    with _device() as (ep, _c):
        out = ep.select_project(project)
    out["note"] = f"allow about {SETTLE_SECONDS:.0f} s before playing: the sequencer and the USB audio output settle after a switch"
    return out


@mcp.tool(annotations=RO)
def list_checkpoints(project: Project | None = None, limit: Annotated[int, Param(ge=1)] = 20, kind: CheckpointKind | None = "write") -> list[dict[str, Any]]:
    """The archives saved before each write, the last `limit` of them, newest last. kind "write" (default): before the writes that were asked for; the newest of a slot is what restore_checkpoint(project) without a name puts back, the state before the last such write. "restore": what a restore replaced, so naming the newest of them undoes the restore. "play": before the bridge's own writes while playing a scene. None: all."""
    return EP133(port_hint=_cfg().midi_hint).checkpoints(project, kind)[-limit:]


@mcp.tool(annotations=OVERWRITES)
def restore_checkpoint(project: Project, checkpoint: str | None = None) -> dict[str, Any]:
    """Put a project slot back to a saved archive. Without a name: to its state before the last write that was asked for (write_project, assign_pads, write_pattern, chop_sample); asking again gives the same state, it does not go further back or undo the restore. With `checkpoint` (a path from list_checkpoints): to that one. What the slot held is checkpointed first (kind "restore"). The result says which one was restored, and `changed` is false when the slot held exactly that already."""
    with _device() as (ep, _c):
        if checkpoint is not None:
            real = os.path.realpath(os.path.expanduser(checkpoint))
            root = os.path.realpath(str(ep.checkpoint_dir))
            if os.path.dirname(real) != root:
                raise PermissionError(f"checkpoints live under {root}; list_checkpoints shows them")
            checkpoint = real
        return ep.restore_checkpoint(project, checkpoint)


@mcp.tool(annotations=RW)
def backup_device(sounds: bool = True, wait: bool | None = None) -> dict[str, Any]:
    """Save every project TAR (seconds) and, with sounds=True, every sample slot with its metadata plus a .pak (about 30 minutes for a full library) under the bridge's backups folder; the folder's name ends in .partial until the backup is complete. Runs as a job."""
    expected = 30.0 + (1800.0 if sounds else 0.0)

    def work(job: Job | None) -> dict[str, Any]:
        with _device() as (ep, _c):
            return ep.backup(sounds=sounds, stage=lambda t: _stage(job, t), cancel=_cancel(job))
    return _run_or_job("backup_device", "backup", expected, wait, work)


# ------------------------------------------------------------------ playing and listening

class LiveNote(BaseModel):
    """One pad hit at a time, by group and keypad label or by MIDI note."""
    time_s: float = Param(ge=0, description="when, from the start")
    group: Group | None = None
    pad: PadLabel | None = None
    note: int | None = Param(default=None, ge=0, le=127, description="MIDI note; alternative to group+pad (36-83 are the pads)")
    velocity: int = Param(default=100, ge=1, le=127)
    duration_s: float = Param(default=0.25, gt=0, le=30)
    channel: int | None = Param(default=None, ge=1, le=16)

    def midi_note(self) -> int:
        if self.note is not None:
            return self.note
        if self.group is None or self.pad is None:
            raise ValueError("a live note needs note, or group and pad")
        return PJ.pad_note(self.group, self.pad)


@mcp.tool(annotations=RW)
def play_pattern(bpm: Bpm | None = None, bars: Bars = 4, record: bool = True, project: Project | None = None, name: str | None = None,
                 scene: int | None = None, wait: bool | None = None) -> dict[str, Any]:
    """Play a scene of the active project from the Mac: MIDI START then clock at `bpm` (default the bridge's default BPM) for `bars` bars, then STOP. Records the USB audio to a take and the device's MIDI note output, and grades onsets against the grid. The device must be set to receive MIDI clock (human_steps("midi_clock_in")). `project` selects a slot first; `scene` plays that scene (it is written into scene 1 for the play and the slot's archive is put back byte for byte afterwards, also when the play fails or is cancelled: two checkpointed writes), otherwise whatever is in scene 1 plays."""
    cfg = _cfg()
    tempo = float(bpm or cfg.default_bpm)
    expected = bars * 240.0 / tempo + 6.0 + (4.0 + SETTLE_SECONDS if project else 0.0) + (40.0 if scene else 0.0)

    def work(job: Job | None) -> dict[str, Any]:
        with _device() as (ep, cfg2):
            if project is not None:
                _stage(job, f"selecting project {project}")
                ep.select_project(project)
                _stage(job, "settling after the project switch")
                _pause(job, SETTLE_SECONDS)
            active = ep.active_project()
            if scene is None:
                desc = ep.describe_project(active["project"]) if active.get("project") else {}
                out, res, expected_events = _clocked_play(ep, cfg2, desc, tempo, bars, record, job)
            elif active.get("project"):
                with _any_scene_in_front(ep, active["project"], job) as (desc, put_in_front):
                    put_in_front(scene)
                    out, res, expected_events = _clocked_play(ep, cfg2, {**desc, "scene_cursor": scene}, tempo, bars, record, job)
            else:
                raise RuntimeError(f"no project is active, so there is no scene {scene} to play: pass `project`")
        out["project"] = active.get("project")
        if scene is not None:
            out["scene"] = scene
        if "recording" in res:
            rec = res["recording"]
            grade = player.grade(rec, res["start_sample"], [e["time_s"] for e in expected_events]) if expected_events else {}
            take = _save_take(_take_id(name or "pattern"), rec, {"kind": "pattern", "bpm": tempo, "bars": bars, "start_sample": res["start_sample"],
                                                               "expected": expected_events, "grade": grade, "midi_note_ons": res["midi_note_ons"]})
            out.update({"take": take, "grade": grade})
        return out
    return _run_or_job("play_pattern", name or "pattern", expected, wait, work)


def _clocked_play(ep: EP133, cfg: C.Config, desc: dict[str, Any], tempo: float, bars: int, record: bool, job: Job | None):
    """Settle after FILE traffic, then START + clock for `bars` bars on the active project; returns (summary, raw result, expected events)."""
    expected_events = PJ.expected_events(desc, tempo, bars) if desc else []
    settled = _settle(job)
    _stage(job, "playing")
    with Midi(cfg.midi_hint) as midi:
        res = player.play_pattern(midi, tempo, bars, audio_device=_audio_index(cfg, record), stage=lambda t: _stage(job, t), cancel=_cancel(job))
    out: dict[str, Any] = {"bpm": tempo, "bars": bars, "midi_note_ons": len(res["midi_note_ons"]), "first_midi_note_ons": res["midi_note_ons"][:12],
                           "clock_jitter_ms": res["clock_jitter_ms"], "expected_events": len(expected_events), "settled_seconds": round(settled, 1)}
    out.update({k: res[k] for k in ("note", "cancelled") if res.get(k)})
    meter = PJ.time_signature_note(desc, [desc.get("scene_cursor", 1)])
    if meter:
        out["time_signature"] = meter
    ons = res["midi_note_ons"]
    unsettled = None
    if ons and all(e["time_s"] < 0.05 for e in ons) and bars * 240.0 / tempo > 1.0:
        unsettled = ("the device fired notes only at START and then nothing: the sequencer was not settled (this happens "
                          "when playback follows FILE traffic too closely); wait about 6 s and play again")
    out.update(_joined(res.get("warning"), unsettled))
    if ons and cfg.midi_clock != "in":
        cfg2 = C.Config.load(); cfg2.midi_clock = "in"; cfg2.save()      # the device clearly follows the clock; remember that
        out["config_changed"] = f'the device followed the Mac\'s clock, so midi_clock is now recorded as "in" (it was "{cfg.midi_clock}"), as set_config would'
    return out, res, expected_events


class ClockNotReceived(RuntimeError):
    pass


@contextlib.contextmanager
def _any_scene_in_front(ep: EP133, project: int, job: Job | None):
    """For playing single scenes of a project: gives its describe() view and a function that makes a scene the one the Mac's
    START plays (see project.scene_in_front). However the block ends, the slot gets its original archive back."""
    original, _meta, _seconds = ep.read_project(project)
    slot, front, saved = original, None, None

    def put_in_front(scene: int) -> None:
        nonlocal slot, front, saved
        if front == scene:
            return
        tar = PJ.scene_in_front(original, scene)
        check(_cancel(job))
        _stage(job, f"putting scene {scene} in front")
        if saved is None:
            saved = ep.checkpoint_of(project, original, f"front-{scene}", "play")
        ep.write_project(project, tar, f"front-{scene}", base=slot, kind="play", checkpoint=saved if slot is original else None)
        slot, front = tar, scene

    failure: BaseException | None = None
    try:
        yield PJ.describe(original), put_in_front
    except BaseException as e:
        failure = e
        raise
    finally:
        if saved is not None:
            _stage(job, "putting the original scenes back")
            try:
                current, _meta, _seconds = ep.read_project(project)
                if current != original:
                    ep.write_project(project, original, "scenes-restore", base=current, kind="play")
            except Exception as e:
                trouble = str(e) if isinstance(e, E.NotReloaded) else (
                    f"project {project} may still have another scene in front, because its original archive could not be written back ({type(e).__name__}: {e}). "
                    f"The original is the checkpoint {saved}: restore_checkpoint({project}, checkpoint=<that path>) puts it back")
                first = f"{type(failure).__name__}: {failure}".removesuffix(": ") + ". Besides, " if failure else ""
                raise RuntimeError(first + trouble) from (failure or e)


@mcp.tool(annotations=RW)
def render_song(project: Project, positions: list[int] | None = None, bpm: Bpm | None = None, name: str | None = None, wait: bool | None = None) -> dict[str, Any]:
    """Record a project's whole song from the Mac with nobody at the device: for each song position its scene is copied into
    scene 1 (a checkpointed write, about 13 s), plays under MIDI clock for the length of its longest pattern and is
    recorded, and the pieces are stitched into one WAV (plus one take per position with its MIDI grade). However this ends,
    the slot gets its original archive back. The device must be set to receive MIDI clock (101) once; the song mode of the
    device itself is not used. Runs as a job; cancel_job stops it, and the positions that were finished are stitched."""
    def work(job: Job | None) -> dict[str, Any]:
        import numpy as np

        pieces, takes = [], []
        sr = 48000
        with _device() as (ep, cfg), _any_scene_in_front(ep, project, job) as (desc, put_in_front):
            song = [int(p) for p in (positions or desc.get("song") or [desc.get("scene_cursor") or 1])]
            tempo = float(bpm or desc.get("bpm") or cfg.default_bpm)
            scenes = {s["scene"]: s for s in desc.get("scenes", [])}
            if not scenes:
                raise RuntimeError(f"project {project} has no scenes to render")
            active = ep.active_project().get("project")
            if active != project:
                _stage(job, f"selecting project {project}")
                ep.select_project(project)
            bar_s = 240.0 / tempo
            for index, scene_no in enumerate(song):
                if job is not None and job.cancel.is_set():
                    break
                scene = scenes.get(scene_no)
                if scene is None:
                    raise RuntimeError(f"song position {index + 1} names scene {scene_no}, which is not defined")
                bars = max([desc["patterns"][f"{g}{n:02d}"]["bars"] for g, n in scene["patterns"].items() if n and f"{g}{n:02d}" in desc["patterns"]] or [1])
                put_in_front(scene_no)
                _stage(job, f"position {index + 1}/{len(song)}: scene {scene_no}, {bars} bars")
                out, res, expected = _clocked_play(ep, cfg, {**desc, "scene_cursor": scene_no}, tempo, bars, True, job)
                if res.get("cancelled"):
                    break
                if not res["midi_note_ons"] and expected:
                    raise ClockNotReceived("the device sent no notes under the Mac's clock: set MIDI clock to receive once "
                                           "(SHIFT+ERASE, 1 0 1, MAIN) and render again; nothing else is needed at the device")
                rec = res["recording"]
                sr = rec.samplerate
                start = res["start_sample"]
                length = int(round(bars * bar_s * sr))
                tail_n = int(0.8 * sr)
                pieces.append((rec.audio[start: start + length], rec.audio[start + length: start + length + tail_n]))
                grade = player.grade(rec, start, [e["time_s"] for e in expected]) if expected else {}
                take = _save_take(_take_id(f"{name or 'song'}-pos{index + 1}"), rec, {"kind": "pattern", "bpm": tempo, "bars": bars, "scene": scene_no,
                                                                                      "start_sample": start, "expected": expected, "grade": grade,
                                                                                      "midi_note_ons": res["midi_note_ons"]})
                takes.append({"position": index + 1, "scene": scene_no, "bars": bars, "midi_note_ons": out["midi_note_ons"], "expected_events": out["expected_events"],
                              "take_id": take["take_id"], "warning": out.get("warning")})
        if not pieces:
            return {"positions": takes, "note": "nothing rendered"}
        audio = np.concatenate([body for body, _tail in pieces], axis=0)
        offset = 0
        for body, tail in pieces[:-1]:                       # releases and reverbs of a position ring into the next one
            offset += len(body)
            n = min(len(tail), len(audio) - offset)
            if n > 0:
                fade = np.linspace(1.0, 0.0, n)[:, None]
                audio[offset: offset + n] += tail[:n] * fade
        audio = np.clip(audio, -1.0, 1.0)
        from .audio import Recording
        stitched = Recording(audio=audio, samplerate=sr)
        take = _save_take(_take_id(name or "song"), stitched, {"kind": "song", "project": project, "bpm": tempo, "song": song[: len(pieces)], "start_sample": 0,
                                                              "positions": takes})
        meter = PJ.time_signature_note(desc, song[: len(pieces)])
        return {"song": take, "bpm": tempo, "seconds": round(len(audio) / sr, 2), "positions": takes, **({"time_signature": meter} if meter else {})}
    bars_total = 0
    try:
        with _device(timeout=1.0) as (ep, cfg):
            desc = ep.describe_project(project)
        song = positions or desc.get("song") or [desc.get("scene_cursor") or 1]
        scenes = {s["scene"]: s for s in desc.get("scenes", [])}
        for scene_no in song:
            sc = scenes.get(int(scene_no))
            if sc:
                bars_total += max([desc["patterns"][f"{g}{n:02d}"]["bars"] for g, n in sc["patterns"].items() if n and f"{g}{n:02d}" in desc["patterns"]] or [1])
        tempo = float(bpm or desc.get("bpm") or cfg.default_bpm)
        expected_seconds = len(song) * (14.0 + SETTLE_SECONDS + 2.0) + bars_total * 240.0 / tempo + 16.0
    except Exception:
        expected_seconds = 180.0
    return _run_or_job("render_song", name or "song", expected_seconds, wait, work)


@mcp.tool(annotations=RW)
def play_notes(notes: list[LiveNote], record: bool = True, name: str | None = None, wait: bool | None = None) -> dict[str, Any]:
    """Play pads live from the Mac at the given times (group + keypad label, or MIDI note), on the active project; records the result and reports the measured note-to-audio latency of each hit."""
    notes = [n if isinstance(n, LiveNote) else LiveNote.model_validate(n) for n in notes]
    events = [{"time_s": n.time_s, "note": n.midi_note(), "velocity": n.velocity, "duration_s": n.duration_s, "channel": n.channel} for n in notes]
    length = max((e["time_s"] + e["duration_s"] for e in events), default=0.0)
    expected = length + 3.0

    def work(job: Job | None) -> dict[str, Any]:
        with _device() as (ep, cfg):
            settled = _settle(job)
            with Midi(cfg.midi_hint) as midi:
                res = player.play_notes(midi, events, audio_device=_audio_index(cfg, record), cancel=_cancel(job))
        out: dict[str, Any] = {"sent": res["sent"], "settled_seconds": round(settled, 1), **_joined(res.get("warning"))}
        if "recording" in res:
            out["latency_stats_ms"] = res.get("latency_stats_ms")
            out["take"] = _save_take(_take_id(name or "notes"), res["recording"], {"kind": "notes", "start_sample": res["start_sample"], "sent": res["sent"]})
        return out
    return _run_or_job("play_notes", name or "notes", expected, wait, work)


@mcp.tool(annotations=RW)
def record_audio(seconds: Annotated[float, Param(gt=0, le=600)], name: str | None = None, wait: bool | None = None) -> dict[str, Any]:
    """Record the EP-133's USB audio for a while (the human plays, or the device runs its own sequencer) into a take."""
    def work(job: Job | None) -> dict[str, Any]:
        with _device() as (ep, cfg):
            dev = find_audio_input(cfg.audio_hint)
            if dev is None:
                raise RuntimeError("no EP-133 audio device: the device must be connected over USB with OS 2.5 or later")
            _settle(job)
            _stage(job, f"recording {seconds:g} s")
            rec = player.record(dev["index"], float(seconds))
        return {"take": _save_take(_take_id(name or "record"), rec, {"kind": "record", "start_sample": rec.mark_sample("start")})}
    return _run_or_job("record_audio", name or "record", float(seconds) + 2.0, wait, work)


@mcp.tool(annotations=RO)
def list_takes() -> list[dict[str, Any]]:
    """Recorded takes (newest last): id, kind, seconds, peak."""
    d = os.path.join(C.HOME, "takes")
    if not os.path.isdir(d):
        return []
    out = []
    for f in sorted((f for f in os.listdir(d) if f.endswith(".json")), key=lambda f: os.path.getmtime(os.path.join(d, f))):
        info = C.read_json(os.path.join(d, f), {}) or {}
        out.append({k: info.get(k) for k in ("take_id", "kind", "seconds", "peak_dbfs", "bpm", "bars")})
    return out


@mcp.tool(annotations=RO)
def get_take(take_id: str) -> dict[str, Any]:
    """A take's record: WAV path, levels, the events that were played or expected, and the timing grade."""
    info = C.read_json(os.path.join(C.HOME, "takes", _safe_id(take_id) + ".json"))
    if info is None:
        raise FileNotFoundError(f"no take {take_id!r} (list_takes shows them)")
    return {k: v for k, v in info.items() if k != "marks"}


@mcp.tool(annotations=RO)
def measure_take(take_id: str, expected_times_s: list[float] | None = None, bpm: Bpm | None = None, ticks: list[int] | None = None) -> dict[str, Any]:
    """Grade a take's onsets against expected times (seconds from the take's start mark, or ticks at a BPM); without them, list every onset and silent span."""
    import soundfile as sf
    from .audio import Recording

    info = get_take(take_id)
    audio, sr = sf.read(info["wav"], dtype="float32", always_2d=True)
    rec = Recording(audio=audio, samplerate=sr)
    start = int(info.get("start_sample") or 0)
    if ticks is not None:
        expected_times_s = [t * 60.0 / (float(bpm or _cfg().default_bpm) * PJ.PPQN) for t in ticks]
    return player.grade(rec, start, expected_times_s or [])


# ------------------------------------------------------------------ the sample library

Category = Literal[tuple(L.CATEGORIES)]
Bank = Literal["kick", "snare", "hat", "perc", "bass", "melodic", "user"]


@mcp.tool(annotations=RO)
def library_status() -> dict[str, Any]:
    """The companion sample library: how many sounds are indexed (device slots from the last backup, imports, uploads), how many are loaded on the device, when it was built, and the state of the vector index behind the semantic tools (missing or stale means: ask Tyler to run scripts/embed_sounds.py)."""
    lib = L.Library()
    return {**lib.status(), "embeddings": EMB.index_status(library=lib)}


def _filters(labels, exclude, min_seconds, max_seconds, pitched, bank, on_device, pitch_class) -> dict[str, Any]:
    return {"labels": labels, "exclude": exclude, "min_seconds": min_seconds, "max_seconds": max_seconds, "pitched": pitched, "bank": bank,
            "on_device": on_device, "pitch_class": pitch_class}


def _index_summary(status: dict[str, Any]) -> dict[str, Any]:
    keys = ("exists", "items", "windows", "built", "model", "dimension", "stale", "missing", "changed", "gone", "preparation_changed", "missing_examples", "note", "action")
    return {k: status[k] for k in keys if k in status and (status[k] not in (None, [], 0, False) or k in ("exists", "items", "stale"))}


def _semantic_rows(hits: list[tuple[str, float]], lib: L.Library) -> list[dict[str, Any]]:
    rows = []
    for rid, sim in hits:
        row = L.Library.row(lib.records[rid])
        row["similarity"] = round(sim, 4)
        rows.append(row)
    return rows


@mcp.tool(annotations=RO)
def search_sounds(query: str | None = None, labels: list[str] | None = None, exclude: list[str] | None = None,
                  min_seconds: float | None = None, max_seconds: float | None = None, pitched: bool | None = None,
                  bank: Bank | None = None, on_device: bool | None = None, pitch_class: str | None = None, limit: int = 25,
                  semantic: bool = False) -> dict[str, Any]:
    """Find sounds by words in their name or labels, by labels (a category such as kick, snare, hat_closed, hat_open, bass, reese, chord, pad, vocal, fx, plus descriptors such as short, long, punchy, bright, dark, tonal, noisy, stereo, and bank:kick..bank:melodic), by length, pitch, bank, or whether they are loaded on the device. list_labels shows every label with counts.
    semantic=True ranks by meaning instead: the query is embedded with gemini-embedding-2 by one request inside this process (a fraction of a cent, cached by its words) and compared by cosine similarity with the vectors of every sound Tyler's embed_sounds script indexed; the filters still apply and each row carries `similarity`. `mode` says which ranking answered: without the vector index or without GEMINI_API_KEY the word search answers and `index`/`note` say what is missing (only Tyler can run the script). Use words or labels for what the measurements know (length, pitch, bank, brightness) and meaning for character ("dusty boom bap snare", "warm Rhodes stab")."""
    lib = L.Library()
    filters = _filters(labels, exclude, min_seconds, max_seconds, pitched, bank, on_device, pitch_class)
    if not semantic or not (query or "").strip():
        out: dict[str, Any] = {"mode": "words", "sounds": lib.search(query=query, limit=limit, **filters)}
        if semantic:
            out["note"] = "semantic search needs a query; the filters alone answered"
        return out
    store = EMB.Store.load()
    status = EMB.index_status(store, lib)
    if not store.exists:
        return {"mode": "words", "sounds": lib.search(query=query, limit=limit, **filters), "index": _index_summary(status),
                "note": f"no vector index, so these are word matches: {status['action']}"}
    emb = EMB.Embedder()
    try:
        qvec = emb.embed_text(query)
    except GP.GeminiUnavailable as e:
        return {"mode": "words", "sounds": lib.search(query=query, limit=limit, **filters), "index": _index_summary(status),
                "note": f"the query could not be embedded ({e}), so these are word matches"}
    hits = store.search(qvec, limit=limit, kinds=("sound",), keep=lambda rid, _rec: rid in lib.records and L.Library.matches(lib.records[rid], **filters))
    out = {"mode": "meaning", "query": query, "sounds": _semantic_rows(hits, lib), "index": _index_summary(status),
           "paid_requests": emb.requests, "embedded_now": emb.embedded_now}
    if status.get("stale"):
        out["note"] = f"the vector index is stale ({status.get('missing', 0)} sounds missing, {status.get('changed', 0)} changed): {status['action']}"
    return out


@mcp.tool(annotations=RO)
def find_similar_sounds(like: str, start_s: float | None = None, seconds: float | None = None,
                        labels: list[str] | None = None, exclude: list[str] | None = None, min_seconds: float | None = None, max_seconds: float | None = None,
                        pitched: bool | None = None, bank: Bank | None = None, on_device: bool | None = None, pitch_class: str | None = None,
                        limit: int = 15) -> dict[str, Any]:
    """Library sounds that sound like an example, by cosine similarity in gemini-embedding-2's space. `like` is a library sound (a slot number or id), a take id, a WAV path, or words. A library sound uses its stored vector (free); a take, a file, words, and any window (start_s/seconds, for a moment inside a recording) are embedded now inside this process (about $0.00016 per second of audio, cached, said in `query`). Only library sounds are ever returned: the index holds the library and nothing else. The usual filters apply. The result says when the index is missing or stale, which only Tyler's embed_sounds script fixes; the example itself is left out of the results."""
    lib = L.Library()
    store = EMB.Store.load()
    status = EMB.index_status(store, lib)
    if not store.exists:
        return {"query": {"like": like}, "sounds": [], "index": _index_summary(status), "note": f"no vector index, nothing to compare against: {status['action']}"}
    ref = EMB.resolve_reference(like, lib, store)
    emb = EMB.Embedder()
    qvec, how = EMB.reference_vector(ref, emb, store, start_s=start_s, seconds=seconds)
    filters = _filters(labels, exclude, min_seconds, max_seconds, pitched, bank, on_device, pitch_class)
    hits = store.search(qvec, limit=limit, kinds=("sound",), keep=lambda rid, _rec: rid in lib.records and L.Library.matches(lib.records[rid], **filters),
                        exclude={ref.get("id")} if ref.get("id") else None)
    out = {"query": {"like": like, "kind": ref["kind"], "id": ref.get("id"), "label": ref["label"], **how},
           "sounds": _semantic_rows(hits, lib), "index": _index_summary(status), "paid_requests": emb.requests, "embedded_now": emb.embedded_now}
    if status.get("stale"):
        out["note"] = f"the vector index is stale ({status.get('missing', 0)} sounds missing, {status.get('changed', 0)} changed), so some sounds cannot appear: {status['action']}"
    return out


@mcp.tool(annotations=RO)
def vibe_distance(take_id: str, references: list[str], per_position: bool = True) -> dict[str, Any]:
    """How far a recorded take sits from each reference in gemini-embedding-2's space (distance = 1 - cosine similarity; smaller is closer), beside the 4-band spectral report. A reference is a genre or mood description in words, a reference audio file (WAV path), a library sound, an indexed piece or another take. A song render is measured per position too (each scene's span of the stitched WAV, from the take's record), so the result shows where the track drifts from the brief. The take and its positions are embedded now inside this process (about $0.00016 per second of audio, so a cent or two for a song, cached for repeats); an indexed reference costs nothing. Distances say character, not tuning or timing: measure_take and critique_take keep those."""
    info = get_take(take_id)
    if not references:
        raise ValueError("give at least one reference: words (a genre or mood), a WAV path, a library sound, a piece id or a take id")
    x, sr = EMB.read_audio(info["wav"])
    lib = L.Library()
    store = EMB.Store.load()
    refs = [EMB.resolve_reference(r, lib, store) for r in references]
    positions = EMB.song_positions(info, len(x) / sr) if per_position else None
    if positions is not None and len(positions) < 2:
        positions = None
    out = EMB.vibe_distance(x, sr, refs, EMB.Embedder(), positions=positions, store=store)
    out["take_id"] = take_id
    out["take_kind"] = info.get("kind")
    out["index"] = {"exists": store.exists, "items": len([r for r in store.items.values() if not r.get("parent")])}
    return out


@mcp.tool(annotations=RO)
def list_labels() -> dict[str, Any]:
    """Every label in the library with its count and three example sounds, plus the fixed category and descriptor vocabularies."""
    return L.Library().labels()


@mcp.tool(annotations=RO)
def describe_library_sound(sound: str) -> dict[str, Any]:
    """Everything the library measured about one sound (a slot number or a library id): length, attack, decay, sustain, brightness, pitch and confidence, low/high energy shares, device metadata, labels and tags."""
    rec = L.Library().get(sound)
    if rec is None:
        raise KeyError(f"no library record for {sound!r} (search_sounds finds ids; rebuild_library indexes the last backup)")
    return rec


@mcp.tool(annotations=SETS)
def tag_sound(sound: str, add: list[str] | None = None, remove: list[str] | None = None) -> dict[str, Any]:
    """Add or remove free-form tags on a library sound (a slot number or id), e.g. "boop", "amen", "dark"; tags are searchable like labels."""
    return L.Library.row(L.Library().tag(sound, add, remove))


@mcp.tool(annotations=RW)
def import_sounds(paths: list[str], tags: list[str] | None = None, origin: str | None = None, license_note: str | None = None) -> list[dict[str, Any]]:
    """Copy WAVs into the library and index them with measured features and guessed labels, without touching the device; load_sound puts one on a slot later. Record where they came from and under what licence."""
    lib = L.Library()
    out = []
    for p in paths:
        p = os.path.expanduser(p)
        files = sorted(glob.glob(os.path.join(p, "*.wav")) + glob.glob(os.path.join(p, "*.WAV"))) if os.path.isdir(p) else [p]
        for f in files:
            out.append(L.Library.row(lib.import_wav(f, tags=tags, origin=origin, license_note=license_note)))
    return out


@mcp.tool(annotations=RW)
def extract_sounds(wav_path: str, mode: L.ExtractMode = "hits", max_sounds: Annotated[int, Param(ge=1, le=48)] = 12, prefix: str | None = None,
                   tags: list[str] | None = None, origin: str | None = None, max_seconds: float | None = None,
                   centroid_min_hz: float | None = None, centroid_max_hz: float | None = None) -> dict[str, Any]:
    """Grow the library from a longer recording or generation (a Lyria piece, a sampled loop, a field recording): cut it into single sounds and add each to the library as a record with measured features and labels. mode "hits" takes transient one-shots (drum hits, stabs), "notes" held pitched notes (bass, pads, voices), "phrases" silence-delimited passages. The pieces are ranked by level and kept distinct, up to max_sounds; centroid_min_hz/centroid_max_hz keep only hits of a brightness (kicks under 200 Hz, snares 800-4000, shouts 500-3000). Nothing goes to the device until load_sound; the new sounds join the vector index when Tyler next runs scripts/embed_sounds.py (the result says so). This is how generated material belongs in a song: as library sounds the sequencer plays on its grid, not as loops played back. forget_sound drops a cut that was not worth keeping."""
    lib = L.Library()
    res = lib.extract_sounds(wav_path, mode=mode, max_sounds=max_sounds, prefix=prefix, tags=tags, origin=origin, max_seconds=max_seconds,
                             centroid_min_hz=centroid_min_hz, centroid_max_hz=centroid_max_hz)
    res["sounds"] = [L.Library.row(r) for r in res.pop("records")]
    res["note"] = ("the new sounds are library records (search_sounds finds them by words and features now); ask Tyler to run "
                   "`uv run python scripts/embed_sounds.py` so they join the vector index, and load_sound to put one on a device slot")
    return res


@mcp.tool(annotations=OVERWRITES)
def forget_sound(sound: str, delete_file: bool = False) -> dict[str, Any]:
    """Drop a library record that is not on the device (an import or an extracted sound) and, with delete_file, its WAV under library/wav; it leaves the vector index at Tyler's next embed_sounds run. Device slots are removed with delete_sound instead."""
    return L.Library().forget(sound, delete_file=delete_file)


@mcp.tool(annotations=RW)
def load_sound(sound: str, slot: Slot | None = None, samplerate: SampleRate = 46875, mono: bool = True, acknowledge_overwrite: str | None = None,
               wait: bool | None = None) -> dict[str, Any]:
    """Upload a library sound (by id) to a device slot (default the first free from 600), converted and byte-verified; the library then knows which slot holds it, and the slot's record keeps the sound's description, category, tags and origin. Replacing an occupied slot needs acknowledge_overwrite, as in upload_sound."""
    rec = L.Library().get(sound)
    if rec is None:
        raise KeyError(f"no library record {sound!r}")
    path = (rec.get("source") or {}).get("path")
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"the library has no audio file for {sound!r} ({path})")
    if path.endswith(".pcm"):
        raise ValueError(f"{sound!r} is a device slot already (slot {rec.get('slot')}); upload_sound takes WAVs")
    return upload_sound(path, slot=slot, name=rec.get("name"), samplerate=samplerate, mono=mono, acknowledge_overwrite=acknowledge_overwrite, wait=wait)


@mcp.tool(annotations=RW)
def sync_library(wait: bool | None = None) -> dict[str, Any]:
    """Bring the library in line with the device: index slots it does not know (read from the device, about 7 s each) and forget slots that were deleted on the device."""
    def work(job: Job | None) -> dict[str, Any]:
        with _device() as (ep, _c):
            return L.Library().sync_with_device(ep, stage=lambda t: _stage(job, t))
    return _run_or_job("sync_library", "library-sync", 20.0, wait, work)


@mcp.tool(annotations=RW)
def rebuild_library(backup: str | None = None) -> dict[str, Any]:
    """Re-index every device slot from the newest complete backup with sounds (or the named backup folder; one that was cut short is refused), keeping imports and tags; a few seconds, no device traffic."""
    return L.Library().rebuild_from_backup(backup)


# ------------------------------------------------------------------ chopping, groove & Gemini/Lyria producer

@mcp.tool(annotations=RW)
def chop_sample(
    wav_path: str,
    group: Group = "C",
    mode: CH.ChopMode = "hybrid",
    num_slices: Annotated[int, Param(ge=1, le=12)] = 12,
    screw_semitones: Annotated[float, Param(ge=-12.0, le=12.0, description="turntable/SP-1200 pitch+speed shift in semitones (-3.5 for Houston DJ Screw)")] = 0.0,
    source_bpm: float | None = None,
    target_bpm: float | None = None,
    samplerate: SampleRate = 46875,
    mono: bool = False,
    reverse_last_pad: bool = True,
    shared_slot: bool = True,
    slot: Slot | None = None,
    project: Project | None = None,
    upload: bool = True,
    acknowledge_overwrite: str | None = None,
    wait: bool | None = None,
) -> dict[str, Any]:
    """Auto-chop a loop, breakbeat, or musical stem across up to 12 pads of `group` (default Group C: pads 1..9, 0, ., enter).

    By default (`shared_slot=True`), uploads the resampled/screwed loop into ONE sample slot and assigns all 12 pads
    using non-destructive `trim_start`/`trim_end` frame boundaries, `choke=True`, and `time_mode='reverse'` on pad
    `enter` — saving 11 SysEx transfers (~2.5 minutes). Set `upload=False` to preview slice boundaries and PadSpecs
    without touching the hardware, or pass `project` to immediately assign the 12 pads in that project slot.
    """
    audio, pcm, info = CH.prepare_chopped_audio(
        wav_path,
        samplerate=samplerate,
        mono=mono,
        normalize_dbfs=-1.0,
        screw_semitones=screw_semitones,
        source_bpm=source_bpm,
        target_bpm=target_bpm,
    )
    slices = CH.detect_chop_slices(audio, samplerate, num_slices=num_slices, mode=mode, reverse_last_pad=reverse_last_pad)
    eff_bpm = float(target_bpm or source_bpm or _cfg().default_bpm)

    if not upload:
        target_slot = int(slot or 600)
        pads = CH.build_shared_slot_chop_pads(slices, slot=target_slot, group=group, sample_bpm=eff_bpm)
        return {
            "uploaded": False,
            "shared_slot": shared_slot,
            "slot": target_slot,
            "group": group,
            "audio_info": info,
            "slices": [s.model_dump() for s in slices],
            "pads": [p.model_dump() for p in pads],
        }

    if shared_slot:
        label = os.path.splitext(os.path.basename(wav_path))[0][:NAME_LIMIT]
        expected = len(pcm) / 24000.0 + len(pcm) / 30000.0 + 4.0 + (15.0 if project else 0.0) + _copy_seconds(slot)

        def work(job: Job | None) -> dict[str, Any]:
            with _device() as (ep, _c):
                _stage(job, "listing sound slots")
                occupied = {int(n["id"]) for n in ep.list_sounds()}
                target_slot = slot
                if target_slot is None:
                    free = ep.free_slots(occupied)
                    if not free:
                        raise RuntimeError("no free slot from 600 up; delete_sound frees one")
                    target_slot = free[0]
                _stage(job, f"uploading chopped loop ({len(pcm) // 1024} KB) to slot {target_slot}")
                up_res = ep.upload_sound(
                    target_slot,
                    pcm,
                    name=label,
                    samplerate=samplerate,
                    channels=info["channels"],
                    acknowledge_overwrite=acknowledge_overwrite,
                    occupied=occupied,
                )
                ep.list_sounds()
                L.Library().note_upload(target_slot, pcm, samplerate, info["channels"], label, wav_path)
                pads = CH.build_shared_slot_chop_pads(slices, slot=target_slot, group=group, sample_bpm=eff_bpm)
                proj_res = None
                if project is not None:
                    _stage(job, f"assigning 12 chop pads on group {group} in project {project}")
                    base, _meta, _seconds = ep.read_project(project)
                    try:
                        tar, _doc, changes = PJ.compile_spec(ProjectSpec(pads=pads), base, {target_slot: info["frames"]})
                        proj_res = {**ep.write_project(project, tar, f"chop-{group}", base=base), "changes": changes}
                    except Exception as e:
                        raise RuntimeError(f"{type(e).__name__}: {e}. The loop itself is uploaded, in slot {target_slot}") from e
                return {
                    "uploaded": True,
                    "shared_slot": True,
                    "slot": target_slot,
                    "group": group,
                    "upload": up_res,
                    "audio_info": info,
                    "slices": [s.model_dump() for s in slices],
                    "pads": [p.model_dump() for p in pads],
                    "project_write": proj_res,
                }

        return _run_or_job("chop_sample", label, expected, wait, work)

    # Multi-slot crate export + upload
    crate_dir = C.folder("library", "chops", C.new_id("crate"))
    exported = CH.export_chop_crate_wavs(audio, samplerate, slices, crate_dir, prefix=os.path.splitext(os.path.basename(wav_path))[0][:8])
    up = upload_sounds([e["wav"] for e in exported], start_slot=slot, samplerate=samplerate, mono=mono, wait=True)
    slots = up.get("slots", [])
    pads = [
        PadSpec(
            group=group,
            pad=sl.pad,
            slot=slots[i],
            trim_start=0,
            trim_end=exported[i]["frames"],
            sample_bpm=eff_bpm,
            choke=True,
            time_mode="off",
        )
        for i, sl in enumerate(slices[: len(slots)])
    ]
    proj_res = assign_pads(project, pads, wait=True) if (project is not None and pads) else None
    return {
        "uploaded": True,
        "shared_slot": False,
        "slots": slots,
        "group": group,
        "crate_dir": crate_dir,
        "slices": [s.model_dump() for s in slices],
        "pads": [p.model_dump() for p in pads],
        "project_write": proj_res,
    }


@mcp.tool(annotations=RW)
def generate_lyria_chop_group(
    prompt: str,
    bpm: Bpm = 68.0,
    bars: Bars = 4,
    group: Group = "C",
    screw_semitones: float = -3.0,
    mode: CH.ChopMode = "hybrid",
    samplerate: SampleRate = 46875,
    slot: Slot | None = None,
    project: Project | None = None,
    upload: bool = True,
    wait: bool | None = None,
) -> dict[str, Any]:
    """Generate an instrumental loop with Google Lyria 3.5 (a paid call, about $0.08; GEMINI_API_KEY from
    ~/Music/ko-bridge/secrets.env), apply the optional `screw_semitones` turntable pitch/time shift, and auto-chop it
    across 12 pads of `group`. When Lyria is unavailable or fails this reports the error: nothing is synthesized in its
    place (the library holds real samples only)."""
    stem = GP.generate_lyria_stem(prompt=prompt, bpm=float(bpm), bars=int(bars))
    chop = chop_sample(
        wav_path=stem["wav_path"],
        group=group,
        mode=mode,
        num_slices=12,
        screw_semitones=screw_semitones,
        source_bpm=float(bpm),
        samplerate=samplerate,
        mono=False,
        reverse_last_pad=True,
        shared_slot=True,
        slot=slot,
        project=project,
        upload=upload,
        wait=wait,
    )
    return {"stem": stem, "chop": chop}


@mcp.tool(annotations=RO)
def critique_take(
    take_id: str,
    target_vibe: str = "Houston Chop & Screw beat with warm sub-bass, crisp snare pocket, and smooth sample chops",
    use_gemini: bool = True,
) -> dict[str, Any]:
    """Closed-loop audio critic: a recorded take's 4-band spectral balance (sub, low-mid mud, mid, high air), crest
    factor, clipping and dual-band onset accuracy, then the WAV itself sent to `gemini-3.1-pro-preview` for a structured
    producer critique with concrete pad/fader/swing adjustments (the recording leaves the machine). Without
    GEMINI_API_KEY, or with `use_gemini=False`, the DSP reading comes back alone and `model` says no model was used."""
    info = get_take(take_id)
    return GP.critique_take_with_gemini(
        wav_path=info["wav"],
        grade_report=info.get("grade"),
        target_vibe=target_vibe,
        use_gemini=use_gemini,
    )


# ------------------------------------------------------------------ jobs

@mcp.tool(annotations=RO)
def job_status(job_id: str) -> dict[str, Any]:
    """Progress of a background job; when done, its result is exactly what a direct call would have returned."""
    job = JOBS.get(job_id)
    if job is None:
        raise KeyError(f"no job {job_id!r} (list_jobs shows them)")
    return job.snapshot()


@mcp.tool(annotations=RO)
def list_jobs() -> list[dict[str, Any]]:
    """Running and recent jobs."""
    return [j.snapshot() for j in JOBS.all()]


@mcp.tool(annotations=RW)
def cancel_job(job_id: str) -> dict[str, Any]:
    """Ask a running job to stop between steps (a backup or crate upload stops after the current file)."""
    return JOBS.cancel(job_id).snapshot()


PANIC_WAIT = 5.0            # seconds panic waits for whatever holds the device


@mcp.tool(annotations=SETS)
def panic() -> dict[str, Any]:
    """Silence the device: ask everything that runs here to stop, a job in the background too, then send STOP and, on all 16 channels, all notes off, sustain off, pitch bend centred and controllers reset. Harmless when nothing plays. A call that holds the device gets a few seconds to stop; if it needs longer, the error says who holds it."""
    stopped = [{k: v for k, v in job.snapshot().items() if k in ("job_id", "kind", "name", "stage")} for job in JOBS.stop()]
    try:
        with _device(timeout=PANIC_WAIT) as (_ep, cfg), Midi(cfg.midi_hint) as midi:
            midi.panic()
    except Exception as e:
        asked = f"asked to stop: {', '.join(j['kind'] for j in stopped)}; " if stopped else ""
        raise RuntimeError(f"{asked}the messages that silence the device were not all sent: {e}") from e
    return {"stopped": stopped, "sent": "STOP, then on 16 channels: all notes off, sustain off, pitch bend centred, controllers reset"}


LEAVE_SECONDS = 45.0        # what still holds the device when the server ends gets this long to finish the step it is in


def run() -> None:
    C.load_secrets()   # GEMINI_API_KEY and friends from ~/Music/ko-bridge/secrets.env; values are never logged
    try:
        _server.run(transport="stdio")
    finally:           # job threads die with the process: not in the middle of a write, nor with another scene in front
        JOBS.stop(over=True)
        until = time.monotonic() + LEAVE_SECONDS
        while _device_lock.locked() and time.monotonic() < until:
            time.sleep(0.05)
