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
from collections.abc import Callable, Sequence
from typing import Annotated, Any, Literal
from uuid import uuid4

import mido
from mcp import MCPError
from mcp.server import CacheHint, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import Tool, ToolAnnotations
from pydantic import BaseModel, BeforeValidator, Field as Param, model_validator

from . import chopper as CH
from . import config as C
from . import embeddings as EMB
from . import gemini_producer as GP
from . import knowledge, listening, music, player
from . import library as L
from . import project as PJ
from . import sampling as S
from .analysis import rms_db
from .audio import find_audio_input
from . import ep133 as E
from .ep133 import EP133, CheckpointKind, SampleRate
from .jobs import Cancelled, Job, Jobs, check
from .midi import CC_FX_X, CC_FX_Y, Midi, find_port, knob, live_control
from .project import Group, PadChange, PadLabel, PadSpec, PatternSpec, ProjectSpec

INSTRUCTIONS = """ko-bridge controls a Teenage Engineering EP-133 K.O. II plugged into this computer. It is a sampler: its
sounds are whatever is sampled into it. Start with get_guide("quickstart") (from an idea to a beat, a minute to read), then
get_status. Sounds live in slots that all projects share (list_sounds); search_sounds finds them in the library on this
computer, generate_sounds makes any sound you can describe (about $0.10 a request, under a daily limit), and load_sound
puts one on the device. A project slot (1-9) holds pads, patterns, scenes, BPM and FX: describe_project reads it,
write_project writes it from a spec, assign_pads and write_pattern are the short forms.
get_guide("beats") is the know-how for making a beat move. Every project write saves the slot
as a checkpoint first, is read back, and is undone if it differs; restore_checkpoint makes the slot exactly what it was
before the last write, briefly switching the device to another project if it is the active one. Checkpoints do not hold
sounds: what a sound slot held is copied into the library before it is replaced or deleted. play_notes plays pads live;
play_pattern records the scene under the scene cursor, or the one you name, and grades it against the grid, which needs the device
set to receive MIDI clock (human_steps("midi_clock_in")). listen asks a model that hears about a sound or a take, for an
opinion that is often wrong about single drum hits: get_guide("listening"). panic silences the device. Anything longer than about 25 s
comes back at once as a job: poll job_status(job_id) and send no other device calls meanwhile. System settings cannot be
read or written over USB: human_steps gives the key presses, and search_manual searches the device's own guide."""


def _version() -> str:
    try:
        return importlib.metadata.version("ko-bridge")
    except importlib.metadata.PackageNotFoundError:
        return "0.0.0"


_STATIC = CacheHint(ttl_ms=3_600_000, scope="public")
CACHE_HINTS = {"tools/list": _STATIC, "prompts/list": _STATIC, "resources/list": _STATIC, "resources/templates/list": _STATIC,
               "server/discover": _STATIC}


def _untitled(schema: Any) -> Any:
    """A JSON schema without its `title` annotations. The names of properties and definitions are kept, one called "title" too, and so
    is every value that is data (a default, the choices of an enum)."""
    if isinstance(schema, list):
        return [_untitled(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out = {}
    for key, value in schema.items():
        if key == "title" and isinstance(value, str):
            continue
        if key in ("properties", "patternProperties", "$defs"):
            out[key] = {name: _untitled(s) for name, s in value.items()}
        else:
            out[key] = value if key in ("default", "const", "enum", "examples") else _untitled(value)
    return out


class _Server(MCPServer):
    """Lists the tools without the text that tells a client nothing: the titles pydantic makes of the parameters' names, and the output
    schemas, which say no more than "an object", "a text" or "a list". mcp has no setting for the first, and its setting for the second
    (structured_output=False) also takes `structuredContent` out of the results. So only the list is changed: this relies on
    MCPServer answering tools/list with what its public method list_tools returns, and on calls being validated and answered from
    the registered tools, which stay as they are (mcp 2.3)."""

    async def list_tools(self) -> list[Tool]:
        return [t.model_copy(update={"input_schema": _untitled(t.input_schema), "output_schema": None}) for t in await super().list_tools()]


_server = _Server("ko-bridge", title="EP-133 K.O. II bridge", instructions=INSTRUCTIONS, version=_version(), cache_hints=CACHE_HINTS)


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
RO_GOOGLE = ToolAnnotations(read_only_hint=True, open_world_hint=True)             # reads, and can send text or audio to Google
RW = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)
RW_GOOGLE = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=True)
SETS = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
OVERWRITES = ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=False)

Project = Annotated[int, Param(ge=1, le=9, description="project slot 1-9")]
Slot = Annotated[int, Param(ge=1, le=999, description="sample slot 1-999")]
SoundRef = Annotated[str, BeforeValidator(lambda v: str(v) if isinstance(v, int) and not isinstance(v, bool) else v)]   # a slot number may come as a number
Bpm = Annotated[float, Param(ge=40, le=399, description="BPM")]
Bars = Annotated[int, Param(ge=1, le=99)]
PeakDbfs = Annotated[float | None, Param(le=0, description="peak-normalise to this dBFS; None keeps the level")]
GuideTopic = Literal["quickstart", "beats", "device", "project", "library", "sampling", "listening", "human", "manual"]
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
    return _brief_take(info)


def _brief_grade(grade: dict[str, Any]) -> dict[str, Any]:
    """A grade without its lists of single events, onsets and silences."""
    return {k: v for k, v in grade.items() if k not in ("events", "all_onsets_s", "silent_spans_s")}


def _brief_take(info: dict[str, Any]) -> dict[str, Any]:
    """A take's record without its lists of single events; `left_out` says how long each of them is."""
    grade = info.get("grade") or {}
    out = {k: v for k, v in info.items() if k not in ("marks", "expected", "midi_note_ons", "sent")}
    if grade:
        out["grade"] = _brief_grade(grade)
    lists = {**{k: info[k] for k in ("expected", "midi_note_ons", "sent") if info.get(k)}, **{f"grade.{k}": grade[k] for k in grade.keys() - out.get("grade", {}).keys() if grade[k]}}
    return {**out, **({"left_out": {k: len(lists[k]) for k in sorted(lists)}} if lists else {})}


def _take_files() -> list[str]:
    """The records of the takes, newest first."""
    d = os.path.join(C.HOME, "takes")
    files = [os.path.join(d, f) for f in os.listdir(d) if f.endswith(".json")] if os.path.isdir(d) else []
    return sorted(files, key=os.path.getmtime, reverse=True)


def _safe_id(take_id: str) -> str:
    if not take_id or any(c in take_id for c in "/\\\x00") or take_id in (".", ".."):
        raise ValueError(f"{take_id!r} is not a take id (list_takes shows them)")
    return take_id


def _check_length(seconds: float, channels: int, remedy: str) -> None:
    limit = 40.0 if channels == 1 else 20.0
    if seconds > limit:
        raise ValueError(f"{seconds:.1f} s is over the device limit of {limit:.0f} s for {'mono' if channels == 1 else 'stereo'} samples; {remedy}")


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
    _check_length(seconds, x.shape[1], "trim the file first")
    source = sf.info(path)
    pcm = (x * 32767.0).astype("<i2").tobytes()
    if source.subtype == "PCM_16" and sr == samplerate and source.channels == x.shape[1] and normalize_dbfs is None:
        pcm = sf.read(path, dtype="int16", always_2d=True)[0].astype("<i2").tobytes()        # nothing to convert: sample for sample
    return pcm, {"source_samplerate": int(sr), "source_channels": int(source.channels), "channels": int(x.shape[1]),
                 "frames": int(len(x)), "seconds": round(seconds, 3)}


# ------------------------------------------------------------------ status and knowledge

@mcp.tool(annotations=RO)
def get_status() -> dict[str, Any]:
    """Connection state of the EP-133, what the human has told the bridge about its settings, the active project, how full the
    sound slots are, running jobs, recent takes, what was spent today on generated sounds and listening, and how many library sounds
    semantic search cannot find yet. Call this first."""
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
    takes = _take_files()
    if takes:
        out["newest_takes"] = [os.path.basename(f)[:-5] for f in takes[:10]]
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
                     "note": "generate_sounds, listen, find_similar_sounds and vibe_distance need the key; without it search_sounds(semantic=True) answers by words "
                             "and critique_take with the measurements alone"}
    out["spending"] = {"today_usd": round(C.spend_today(), 2), "daily_limit_usd": cfg.daily_spend_limit_usd,
                       "note": "generate_sounds, listen and critique_take are counted and limited, embedded queries are not; only the human changes the limit, in config.json"}
    try:
        idx = EMB.index_status()
        out["embedding_index"] = {k: idx.get(k) for k in ("exists", "items", "built", "stale", "missing", "changed") if idx.get(k) is not None}
        if idx["stale"]:
            out["embedding_index"]["in_words"] = f"{idx['missing']} library sounds have no vector yet, so search by meaning or by example does not find them: {idx['action']}"
    except Exception as e:   # the status must never fail because of the vector store
        out["embedding_index"] = {"error": f"{type(e).__name__}: {e}"}
    if cfg.midi_clock != "in":
        out["notes_for_human"] = ["play_pattern needs MIDI clock set to receive on the device: human_steps('midi_clock_in'), then set_config(midi_clock='in')"]
    return out


@mcp.tool(annotations=RO)
def get_guide(topic: GuideTopic = "quickstart", section: str | None = None) -> str:
    """Reference: quickstart (from an idea to a beat, and what costs money), beats (how to make one move: drum grids by style, swing and feel, arrangement, what to check), device (what was measured on a real EP-133), project (the write_project spec), library (finding sounds: measured features, meaning, examples; judging a take), sampling (generate_sounds: any sound from a description), listening (listen: when to ask a model that hears, and how far to believe it), human (the human_steps topics), manual (Teenage Engineering's own guide, if fetched locally: its contents, or with section= one page or section of it)."""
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
def list_sounds(min_slot: Slot = 1, max_slot: Slot = 999, refresh: bool = True, limit: Annotated[int, Param(ge=1)] = 100) -> dict[str, Any]:
    """The device's occupied sample slots with name, category, size and, for generated sounds, their description: the first `limit` between min_slot and max_slot, and in `next_page` the call that goes on. Also how many slots are occupied in all and per bank (kick 1-99, snare 100-199, hat 200-299, perc 300-399, bass 400-499, melodic 500-599, user 600-999), and the first free slots from 600 up. refresh=False reads the cached list."""
    lib = None if refresh else C.read_json(os.path.join(C.HOME, "library.json"))
    if lib is None:
        with _device() as (ep, _cfg_):
            nodes = ep.list_sounds()
        listed_at = time.strftime("%Y-%m-%d %H:%M:%S")
    else:
        nodes, listed_at = lib["sounds"], lib["time"]
    nodes = {int(n["id"]): n for n in sorted(nodes, key=lambda n: int(n["id"]))}
    lib = L.Library()
    slots = [slot for slot in nodes if min_slot <= slot <= max_slot]
    rows = []
    for slot in slots[:limit]:
        rec = lib.get(slot) or {}
        rows.append({"slot": slot, "name": rec.get("name") or nodes[slot]["name"], "kb": round(int(nodes[slot]["size"]) / 1024, 1),
                     **({"category": rec["category"]} if rec.get("category") else {}),
                     **({"description": rec["description"][:80]} if rec.get("description") else {})})
    out = {"listed_at": listed_at, "occupied": len(nodes), "by_bank": {bank: sum(lo <= slot <= hi for slot in nodes) for bank, lo, hi in L.BANKS},
           "total_mb": round(sum(int(n["size"]) for n in nodes.values()) / 1e6, 2), "capacity_mb": 128, "sounds": rows}
    if len(slots) > limit:
        page = "" if limit == 100 else f", limit={limit}"
        out["next_page"] = f"list_sounds(min_slot={slots[limit]}, max_slot={max_slot}, refresh=False{page}): {len(slots) - limit} more in this range"
    free = [s for s in range(600, 1000) if s not in nodes]
    return {**out, "free_slots_600_plus": free[:30], "free_count_600_plus": len(free), "note": "describe_sound gives a slot's rate, channels and seconds"}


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


@mcp.tool(annotations=OVERWRITES)
def upload_sound(wav_path: str, slot: Slot | None = None, name: str | None = None, samplerate: SampleRate = 46875, mono: bool = True,
                 normalize_dbfs: PeakDbfs = None, acknowledge_overwrite: str | None = None, wait: bool | None = None) -> dict[str, Any]:
    """Convert a WAV (any rate, mono or stereo) to the device's 16-bit PCM at `samplerate` and upload it into `slot` (default: the first free slot from 600), byte-verified by reading it back. The device takes up to 20 s in stereo and 40 s in mono. Replacing an occupied slot, a factory sound too, needs acknowledge_overwrite="OVERWRITE SOUND N"; what it held is copied into the library first (`kept_copy` says where, and how load_sound puts it back). Long files run as a job (~24 KB/s)."""
    return _upload(wav_path, slot, name, samplerate, mono, normalize_dbfs, acknowledge_overwrite, wait)


class PadPlace(BaseModel):
    """A pad of a project."""
    project: Project
    group: Group
    pad: PadLabel


def _upload(wav_path: str, slot: int | None, name: str | None, samplerate: int, mono: bool, normalize_dbfs: float | None, acknowledge_overwrite: str | None,
            wait: bool | None, assign: PadPlace | None = None) -> dict[str, Any]:
    """upload_sound, and with `assign` the slot onto that pad while the device is still held."""
    pcm, info = _wav_to_pcm(wav_path, samplerate, mono, normalize_dbfs)
    label = (name or os.path.splitext(os.path.basename(wav_path))[0])[:NAME_LIMIT]
    expected = len(pcm) / 24000.0 + len(pcm) / 30000.0 + 3.0 + _copy_seconds(slot) + (15.0 if assign else 0.0)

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
            r.update({"wav": wav_path, "source": info, "library": L.Library.row(rec)})
            if assign is None:
                return {**r, "pad_hint": f"assign with assign_pads: slot {target}, trim_end {r['frames']} (or leave trim_end null)"}
            # the pad's old trim belongs to its old sound, also when the new one is in the same slot
            pad = PadChange(group=assign.group, pad=assign.pad, slot=target, trim_start=0, trim_end=r["frames"])
            try:
                written = _write_spec(ep, job, assign.project, ProjectSpec(pads=[pad]), "pads", keep_unset=True)
            except Exception as e:
                raise RuntimeError(f"{type(e).__name__}: {e}. The sound itself is uploaded, in slot {target}") from e
            had = written["changes"]["pad_fields"][f"{assign.group}:{assign.pad}"].get("slot", {"before": target})["before"]
            return {**r, "assigned": {"group": assign.group, "pad": assign.pad, **written,
                                      "pad_note": f"the pad had slot {had}: its trim belonged to that sound and is now the whole new one, everything else on the pad stayed" if had else
                                                  "the pad had no sound, so all but the slot is at the defaults"}}
    return _run_or_job("upload_sound", label, expected, wait, work)


@mcp.tool(annotations=RW)
def upload_sounds(wav_paths: list[str], start_slot: Slot | None = None, samplerate: SampleRate = 46875, mono: bool = True,
                  normalize_dbfs: PeakDbfs = None, wait: bool | None = None) -> dict[str, Any]:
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
def describe_project(project: Project,
                     patterns: Annotated[list[str] | None, Param(description='patterns to return in full, such as ["A01", "C02"]')] = None,
                     pads: Annotated[Group | None, Param(description="group whose pads to return in full")] = None) -> dict[str, Any]:
    """What a project slot holds. Pads by group and keypad label: slot, the sound's name, and only the fields that differ from a pad's defaults (no trim shown: the whole sample). Patterns with bars, the number of events and of points per fader lane. Scenes, song, scene cursor, BPM, effect, fader assignment and the base values that were set, output compressor, sidechain. `patterns` returns the events and lanes of the patterns it names (a full pattern is up to 27,000 characters, so ask for a few), `pads` every field of one group's pads."""
    with _device() as (ep, _c):
        desc = ep.describe_project(project)
    lib = L.Library()
    known = {slot: lib.get(slot) or {} for slot in {p["slot"] for p in desc["pads"].values()}}
    return PJ.summary(desc, {slot: {"name": r.get("name"), "frames": r.get("frames")} for slot, r in known.items()}, patterns, pads)


def _spec(spec) -> ProjectSpec:
    return spec if isinstance(spec, ProjectSpec) else ProjectSpec.model_validate(spec)


def _write(project: int, spec: ProjectSpec, label: str, reload: bool, wait: bool | None, into_scene_one: bool = False, keep_unset: bool | None = None) -> dict[str, Any]:
    """Write a spec into a project; `keep_unset` as in _write_spec."""
    expected = 15.0 + 1.5 * len({p.slot for p in spec.pads if p.slot and p.trim_end is None})

    def work(job: Job | None) -> dict[str, Any]:
        with _device() as (ep, _c):
            return _write_spec(ep, job, project, spec, label, reload, into_scene_one, keep_unset)
    return _run_or_job("write_project", f"P{project}-{label}", expected, wait, work)


def _write_spec(ep: EP133, job: Job | None, project: int, spec: ProjectSpec, label: str, reload: bool = True, into_scene_one: bool = False,
                keep_unset: bool | None = None) -> dict[str, Any]:
    """Compile a spec over what the slot holds and write it, on the device the caller holds. `keep_unset` is for a spec of pads: True keeps
    what the pads' records have for every field that was not given, and with True or False `changes` has the fields of each pad."""
    _stage(job, f"reading project {project}")
    base, _meta, read_s = ep.read_project(project)
    kept: PJ.Kept = {}
    if keep_unset:
        pads, kept = PJ.keep_unset(spec.pads, base)
        spec = spec.model_copy(update={"pads": pads})

    def looked_up(p: PadSpec) -> bool:
        """Whether the slot of a pad matters to the write: not when the pad keeps the slot and the trim it has."""
        fields = kept.get(PJ.pad_member(p.group, p.pad), (b"", {"slot"}))[1]
        return bool(p.slot and {"slot", "trim_start", "trim_end"} & fields)
    slots = {p.slot for p in spec.pads if looked_up(p)}
    frames: dict[int, int] = {}
    if slots:
        _stage(job, "checking sound slots")
        occupied = {int(n["id"]) for n in ep.list_sounds()}
        missing = sorted(slots - occupied)
        if missing:
            raise RuntimeError(f"sound slots {missing} are empty on the device; a pad assigned to them would play nothing (list_sounds, upload_sound)")
        frames = ep.frames_for_slots({p.slot for p in spec.pads if looked_up(p) and (p.trim_end is None or kept)})
    template = PJ.find_settings_template(str(ep.backup_root)) if (spec.bpm is not None or spec.fader_bases) else None
    pitches = None
    if PJ.concert_slots(spec):
        lib = L.Library()
        pitches = {}
        for rec in lib.records.values():
            f = rec.get("features", {})
            if rec.get("slot") is not None and f.get("midi_note") is not None and f.get("pitch_confidence", 0) > 0.5:
                pitches[rec["slot"]] = float(f["midi_note"])
    tar, _doc, changes = PJ.compile_spec(spec, base, frames, template, pitch_by_slot=pitches, kept=kept)
    if keep_unset is not None:
        changes["pad_fields"] = PJ.pad_changes(base, tar, spec.pads)
    _stage(job, f"writing {len(tar) // 1024} KB")
    result = ep.write_project(project, tar, label, reload=reload, base=base)
    result["checkpoint_seconds"] = round(read_s, 2)
    result["changes"] = changes
    result["note"] = "allow about 6 s before starting playback so the sequencer settles on the new project"
    if into_scene_one:
        cursor = PJ.scene_cursor(tar)
        result["scene_note"] = ("the scene cursor is on scene 1, so play_pattern() plays the pattern just written" if cursor == 1 else
                                f"the scene cursor is on scene {cursor}, which play_pattern() plays: play_pattern(scene=1) plays the pattern just written")
    return result


@mcp.tool(annotations=OVERWRITES)
def write_project(project: Project, spec: Annotated[ProjectSpec, Param(description='the format of get_guide("project")')], reload: bool = True, wait: bool | None = None) -> dict[str, Any]:
    """Write pads, patterns (events, or a drum `grid` with `swing` and `copy_of`: get_guide("beats")), fader lanes, scenes, BPM and FX into a project slot, about 13 s. What the spec does not name stays, no pattern is removed; `scene` changes scene 1 only, `scenes` replaces the whole list. A pad that is named is written whole: a field left out gets its default, not the value the pad had. The slot is checkpointed first (restore_checkpoint takes the write back), then written, read back and compared; when that differs the previous archive is put back and this raises. `changes` lists what the write did. get_guide("project") has the format and the rest of the result."""
    return _write(project, _spec(spec), "write", reload, wait)


@mcp.tool(annotations=OVERWRITES)
def assign_pads(project: Project, pads: list[PadChange], keep_unset: bool = False, wait: bool | None = None) -> dict[str, Any]:
    """Put sample slots on pads (group A-D, keypad label "." "0" "enter" "1".."9") with trim, root note, release and play mode; other pads and the rest of the project are untouched. A pad's record is written whole, exactly as given: a field left out gets its default (the whole sample, amplitude 100, release 255, oneshot, no choke...), not the value the pad had. keep_unset=True changes only the fields given, `slot` may then be left out too, and all else in the record stays (get_guide("project") says what a new slot does to the trim). `changes.pad_fields` lists what changed."""
    pads = [p if isinstance(p, PadSpec) else PadChange.model_validate(p) for p in pads]
    if not keep_unset:
        pads = [PadSpec.model_validate(p.model_dump(exclude_unset=True)) if isinstance(p, PadChange) else p for p in pads]
    return _write(project, ProjectSpec(pads=pads), "pads", True, wait, keep_unset=keep_unset)


@mcp.tool(annotations=OVERWRITES)
def write_pattern(project: Project, pattern: PatternSpec, bpm: Bpm | None = None, set_scene: bool = True, wait: bool | None = None) -> dict[str, Any]:
    """Write one group pattern (events by 16th step or tick, a drum `grid` with `swing`, `copy_of` another, fader lanes: get_guide("beats")) and, by default, point scene 1 at it for its group: the other groups of scene 1, every other scene, the song and the scene cursor stay as they are. play_pattern(scene=1) plays it wherever the cursor is; `scene_note` says where that is. set_scene=False leaves the scenes alone altogether; only a slot without any scene gets scene 1 from the pattern. bpm patches the project tempo."""
    pattern = pattern if isinstance(pattern, PatternSpec) else PatternSpec.model_validate(pattern)
    spec = ProjectSpec(bpm=bpm, patterns=[pattern], scene=PJ.SceneSpec(patterns={pattern.group: pattern.number}) if set_scene else None)
    return _write(project, spec, f"{pattern.id}", True, wait, into_scene_one=set_scene)


@mcp.tool(annotations=SETS)
def select_project(project: Project) -> dict[str, Any]:
    """Make a project slot the active one (what pads, notes and playback use), from the Mac."""
    with _device() as (ep, _c):
        out = ep.select_project(project)
    out["note"] = f"allow about {SETTLE_SECONDS:.0f} s before playing: the sequencer and the USB audio output settle after a switch"
    return out


@mcp.tool(annotations=RO)
def list_checkpoints(project: Project | None = None, limit: Annotated[int, Param(ge=1)] = 20, kind: CheckpointKind | None = "write") -> list[dict[str, Any]]:
    """The archives saved before each write, the last `limit` of them, newest last. kind "write" (default): before the writes that were asked for; the newest of a slot is what restore_checkpoint(project) without a name puts back, what the slot held before the last such write. "restore": what a restore replaced, so naming the newest of them undoes the restore. "play": before the bridge's own moves of the scene cursor while playing. None: all."""
    return EP133(port_hint=_cfg().midi_hint).checkpoints(project, kind)[-limit:]


@mcp.tool(annotations=OVERWRITES)
def restore_checkpoint(project: Project, checkpoint: str | None = None) -> dict[str, Any]:
    """Make a project slot exactly what a saved archive holds, byte for byte: what was added since is gone, and a checkpoint of an empty slot empties it. Without a name: what the slot held before the last write that was asked for; asking again gives the same state, it does not go further back or undo the restore. With `checkpoint` (a path from list_checkpoints): that one. What the slot held is checkpointed first (kind "restore"). If the slot is the active project, the device is switched to another project for the write and back. get_guide("project") explains the result."""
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


class LiveControl(BaseModel):
    """A control moved while the notes play. get_guide("device") says what each does and to which pads."""
    kind: Literal["bend", "vibrato", "sustain", "fx_x", "fx_y"] = Param(description="fx_x and fx_y are the active effect's two knobs")
    value: float = Param(ge=-1, le=1, description="bend -1..1 (1 is two semitones up); the others 0..1, sustain on from 0.5. It holds until the next one")
    time_s: float | None = Param(default=None, ge=0, description="when, in seconds from the start: for play_notes")
    step: float | None = Param(default=None, ge=0, description="when, in 16th steps from the start, fractions allowed: for play_pattern")
    channel: int | None = Param(default=None, ge=1, le=16, description="left out: 1")

    @model_validator(mode="after")
    def _in_range(self) -> "LiveControl":
        if self.value < 0 and self.kind != "bend":
            raise ValueError(f"{self.kind} goes from 0 to 1; only bend goes below 0")
        return self


FX_KNOBS = ("fx_x", "fx_y")
CLOCKS_PER_STEP = 6
OWN_CHANNEL_ONLY = ("bend, vibrato and sustain act only on pads with a MIDI channel of their own, on notes sent on that channel; on a pad's ordinary note "
                    "they do nothing (measured 2026-12-24)")


def _controls(controls: list[LiveControl] | None, when: Literal["time_s", "step"], tool: str) -> list[LiveControl]:
    """The controls in the order of their time, which this tool takes from the field `when` and from no other."""
    out = [c if isinstance(c, LiveControl) else LiveControl.model_validate(c) for c in controls or []]
    other = "step" if when == "time_s" else "time_s"
    if any(getattr(c, when) is None or getattr(c, other) is not None for c in out):
        raise ValueError(f"a control of {tool} says when it comes with `{when}`, not with `{other}`")
    return sorted(out, key=lambda c: getattr(c, when))


def _control_event(c: LiveControl) -> dict[str, Any]:
    return {**live_control(c.kind, c.value), "channel": c.channel and c.channel - 1}


def _own_channel_facts(controls: Sequence[LiveControl], desc: dict[str, Any] | None) -> dict[str, str]:
    """What to say about controls that act on pads with a channel of their own only: a warning when the project was read (`desc`)
    and has no such pad on a control's channel, a note when it was not."""
    channels = {c.channel or 1 for c in controls if c.kind not in FX_KNOBS}
    if not channels:
        return {}
    if not desc:
        return {"note": OWN_CHANNEL_ONLY}
    without = sorted(channels - {p["midi_channel"] for p in desc["pads"].values()})
    return {"warning": f"no pad of the project has channel {', '.join(map(str, without))} as its own midi_channel, and {OWN_CHANNEL_ONLY}"} if without else {}


class _EffectKnobs:
    """The knobs of the active project's effect during a play that moves them. The device keeps every move in the project, so the project
    is read and saved as a checkpoint before, and afterwards the knobs are sent back to where they were, however the play ended,
    unless they are to stay (`keep`)."""

    def __init__(self, ep: EP133, project: int | None, controls: list[LiveControl], keep: bool):
        if not project:
            raise RuntimeError("fx_x and fx_y move the effect of the active project, and it is not known which project is active: select_project makes one active")
        self.project, self.controls, self.keep = project, [c for c in controls if c.kind in FX_KNOBS], keep
        self.archive, _meta, _seconds = ep.read_project(project)
        self.effect = PJ.effect(self.archive)
        if "x" not in self.effect:
            raise RuntimeError(f"fx_x and fx_y have nothing to move: the effect of project {project} is {self.effect['type']}. Set one with write_project first "
                               "(fx, and a fader base \"fx\" for the group that is to go through it)")
        self.checkpoint = ep.checkpoint_of(project, self.archive, "effect-knobs", "play")
        self.trouble: str | None = None

    @contextlib.contextmanager
    def during(self, midi: Midi):
        try:
            yield
        except BaseException as e:
            self._put_back(midi)
            if self.trouble and isinstance(e, Exception):
                raise (Cancelled if isinstance(e, Cancelled) else RuntimeError)(f"{type(e).__name__}: {e}".removesuffix(": ") + f". Besides, {self.trouble}") from e
            raise
        self._put_back(midi)

    def _put_back(self, midi: Midi) -> None:
        if self.keep:
            return
        try:
            for ch in sorted({(c.channel or 1) - 1 for c in self.controls}):
                midi.cc(CC_FX_X, knob(self.effect["x"]), ch)
                midi.cc(CC_FX_Y, knob(self.effect["y"]), ch)
        except Exception as e:                      # the play is done and its take worth having
            self.trouble = (f"the effect's knobs may not be back where they were ({type(e).__name__}: {e}); the project from before the play is the checkpoint "
                            f"{self.checkpoint}: restore_checkpoint({self.project}, checkpoint=<that path>)")

    def report(self, sent: Callable[[LiveControl], bool]) -> dict[str, Any]:
        """The `effect` entry of the result; `sent` tells the controls that went out from those a cancelled play did not reach."""
        left = {k: self.effect[k] for k in "xy"} if self.keep else {k: knob(self.effect[k]) / 127 for k in "xy"}
        if self.keep:
            left.update({c.kind[-1]: knob(c.value) / 127 for c in self.controls if sent(c)})
        return {"type": self.effect["type"], "before": {k: round(self.effect[k], 3) for k in "xy"}, "left": {k: round(v, 3) for k, v in left.items()},
                "checkpoint": str(self.checkpoint),
                "note": f"the device stores knob moves in the project, in steps of 1/127; restore_checkpoint({self.project}, checkpoint=<that path>) puts back exactly what was there"}


# The scene the device plays on the Mac's START: the one under the scene cursor. Measured 2026-12-24: a project whose three scenes play
# three different pads, written with the cursor on scene 2, 3, 1 and 2, sent back the notes of 2, 3, 1 and 2. On 2026-10-16 START was
# seen to play scene 1 whatever the cursor said, after the cursor had selected the scene earlier that day; the device does not do that now.
START_PLAYS = "cursor"


@mcp.tool(annotations=RW, description=f"""Play a scene of the active project (`project` selects a slot first) under the Mac's MIDI clock and record it: `grade` says how far onsets are from the grid. The device must be set to receive MIDI clock (human_steps("midi_clock_in")). `bpm` defaults to the bridge's, not the project's. Without `scene` the scene under the scene {START_PLAYS} plays and nothing is written; `scene` moves the cursor there and back (two checkpointed writes, 40 s more). `controls`: get_guide("device"); the effect's knobs are sent back afterwards unless keep_effect. `solo` plays only some groups and `stems` each group alone in turn, with levels, notes and clashes between them (two writes more, and one more for each group).""")
def play_pattern(bpm: Bpm | None = None, bars: Bars = 4, record: bool = True, project: Project | None = None, name: str | None = None,
                 scene: int | None = None, controls: list[LiveControl] | None = None, keep_effect: bool = False,
                 solo: Annotated[list[Group] | None, Param(description="play only these groups of the scene")] = None,
                 stems: Annotated[bool, Param(description="play each group that has hits alone, one after another, and compare them")] = False,
                 wait: bool | None = None) -> dict[str, Any]:
    """Play a scene of the active project from the Mac, record and grade it (the description above is what an agent reads)."""
    cfg = _cfg()
    tempo = float(bpm or cfg.default_bpm)
    moves = _controls(controls, "step", "play_pattern")
    late = [c.step for c in moves if round(c.step * CLOCKS_PER_STEP) >= bars * 16 * CLOCKS_PER_STEP]
    if late:
        raise ValueError(f"a control at step {late[0]:g} is beyond the {bars} bars that are played ({bars * 16} steps)")
    selecting = 4.0 + SETTLE_SECONDS if project else 0.0
    if solo or stems:
        if solo and stems:
            raise ValueError("solo plays the groups you name together and stems each group alone: give one of them")
        if moves:
            raise ValueError("controls cannot be combined with solo or stems: play the groups alone first, or the whole scene with the controls")
        if stems and not record:
            raise ValueError("stems compares recordings: leave record at true, or name the groups to hear with solo")
        plays = 4 if stems else 1               # how many groups have hits is not known before the project is read
        expected = selecting + plays * (bars * 240.0 / tempo + 2.0 + SETTLE_SECONDS) + (2 + plays) * WRITE_SECONDS
        return _run_or_job("play_pattern", name or ("stems" if stems else "solo"), expected, wait,
                           lambda job: _play_groups(job, project, scene, sorted(set(solo)) if solo else None, tempo, bars, record, name))
    expected = bars * 240.0 / tempo + 6.0 + selecting + (40.0 if scene else 0.0)

    def work(job: Job | None) -> dict[str, Any]:
        with _device() as (ep, cfg2):
            active = _made_active(ep, project, job)
            knobs = _EffectKnobs(ep, active.get("project"), moves, keep_effect) if any(c.kind in FX_KNOBS for c in moves) else None
            if scene is None:
                desc = ep.describe_project(active["project"]) if active.get("project") else {}
                graded = desc.get("scene_cursor") or 1
                desc = {**desc, "scene_cursor": graded} if desc else {}
                out, res, expected_events = _clocked_play(ep, cfg2, desc, tempo, bars, record, job, moves, knobs)
            elif active.get("project"):
                with _moving_cursor(ep, active["project"], job) as (desc, move_to):
                    move_to(scene)
                    out, res, expected_events = _clocked_play(ep, cfg2, {**desc, "scene_cursor": scene}, tempo, bars, record, job, moves, knobs)
            else:
                raise RuntimeError(f"no project is active, so there is no scene {scene} to play: pass `project`")
        out["project"] = active.get("project")
        if scene is not None:
            out["scene"] = scene
        elif desc.get("scenes"):
            out["graded_scene"] = graded
        if "recording" in res:
            out.update(_keep_play(name or "pattern", res, expected_events, tempo, bars))
        return out
    return _run_or_job("play_pattern", name or "pattern", expected, wait, work)


def _made_active(ep: EP133, project: int | None, job: Job | None) -> dict[str, Any]:
    """The active project, after `project` has been made that one if it is given."""
    if project is not None:
        _stage(job, f"selecting project {project}")
        ep.select_project(project)
        _stage(job, "settling after the project switch")
        _pause(job, SETTLE_SECONDS)
    return ep.active_project()


def _keep_play(name: str, res: dict[str, Any], expected_events: list[dict[str, Any]], tempo: float, bars: int, **more: Any) -> dict[str, Any]:
    """Grade a recorded play and save it, with `more` in its record: the `take` and `grade` entries of a result."""
    rec = res["recording"]
    grade = player.grade(rec, res["start_sample"], [e["time_s"] for e in expected_events]) if expected_events else {}
    take = _save_take(_take_id(name), rec, {"kind": "pattern", "bpm": tempo, "bars": bars, "start_sample": res["start_sample"],
                                            "expected": expected_events, "grade": grade, "midi_note_ons": res["midi_note_ons"], **more})
    return {"take": {k: v for k, v in take.items() if k != "grade" and k not in more}, "grade": _brief_grade(grade)}


WRITE_SECONDS = 13.0        # a project write with its checks
STEMS_BELIEVE = ("Each group was recorded alone, one after another, so effects that depend on other groups (the sidechain) are not in these takes. Levels are RMS over the "
                 "whole take. Notes are measured, not heard: see analyze_music.")


def _stem_music(res: dict[str, Any], tempo: float, bars: int) -> dict[str, Any] | None:
    """What music.clashes compares, for the bars that were played; None for a recording without a clear pitch, drums first of all."""
    rec, start = res["recording"], int(res["start_sample"] or 0)
    try:
        reading = music.read(rec.audio[start: start + round(bars * 240.0 / tempo * rec.samplerate)], rec.samplerate, bpm=tempo, first_beat_s=0.0)
    except music.NothingToRead:
        return None
    return music.stem(reading) if reading["tuning_clear"] >= music.CLEAR else None


def _play_groups(job: Job | None, project: int | None, scene: int | None, solo: list[str] | None, tempo: float, bars: int, record: bool, name: str | None) -> dict[str, Any]:
    """Play the `solo` groups of a scene together, or without them each group that has hits alone, by way of scenes that are written for
    it. The slot is back to the bytes it held before anything is measured, and however the plays end."""
    with _device() as (ep, cfg):
        active = _made_active(ep, project, job).get("project")
        if not active:
            raise RuntimeError("no project is active, so there is no scene to play groups of: pass `project`")
        if not solo and _audio_index(cfg, True) is None:
            raise RuntimeError("no EP-133 audio device, and stems compares recordings: the device must be connected over USB with OS 2.5 or later")
        original, _meta, _seconds = ep.read_project(active)
        desc = PJ.describe(original)
        scene = scene or desc.get("scene_cursor") or 1
        PJ.need_scene(original, scene)
        row = next(s for s in desc["scenes"] if s["scene"] == scene)
        with_hits = [g for g, n in row["patterns"].items() if desc["patterns"].get(f"{g}{n:02d}", {}).get("events")]
        plays = [solo] if solo else [[g] for g in with_hits]
        if not set(with_hits) & {g for groups in plays for g in groups}:
            raise ValueError(f"nothing to play: scene {scene} has hits in {_groups(with_hits) or 'no group'}{f', not in {_groups(solo)}' if solo else ''}")
        free = {g: next((n for n in range(99, 0, -1) if f"{g}{n:02d}" not in desc["patterns"]), None) for g in "ABCD"}
        if None in free.values():
            raise ValueError("a group is silenced with a pattern number it does not use, and one group has all 99: free one, or play the scene whole")
        rows = [{**row, "patterns": {g: n if g in groups and n else free[g] for g, n in row["patterns"].items()}} for groups in plays]
        done = []
        with _temporary_scenes(ep, active, original, rows, f"{'solo' if solo else 'stems'}-{scene}", job) as (move_to, saved):
            for index, (groups, alone) in enumerate(zip(plays, rows)):
                try:
                    move_to(index)
                    out, res, expected = _clocked_play(ep, cfg, {**desc, "scenes": [alone], "scene_cursor": scene}, tempo, bars, record, job)
                except Cancelled:
                    if not done:
                        raise
                    break
                if not solo and res.get("cancelled"):               # a part of a play says nothing about its level
                    if not done:
                        raise Cancelled()
                    break
                if not solo and not done and not res["midi_note_ons"] and rms_db(res["recording"].audio) < music.SILENT_DBFS:
                    raise ClockNotReceived("the device sent no notes and no sound under the Mac's clock: set MIDI clock to receive once (human_steps(\"midi_clock_in\")) and play again")
                done.append((groups, out, res, expected))
    kept = {"restored": True, "checkpoint": str(saved)}
    _stage(job, "measuring")
    if solo:
        _groups_played, out, res, expected = done[0]
        out.update({"project": active, "scene": scene, "solo": solo})
        if "recording" in res:
            heard = _stem_music(res, tempo, bars)
            out.update(_keep_play(name or "solo", res, expected, tempo, bars, solo=solo) | ({"music": heard} if heard else {}))
        return {**out, **kept}
    return {"project": active, "scene": scene, "bpm": tempo, "bars": bars, **kept, **_compared([(g[0], *rest) for g, *rest in done], tempo, bars, name or "stem"),
            **({"cancelled": True, "not_played": [g for g, in plays[len(done):]]} if len(done) < len(plays) else {}), "believe_it": STEMS_BELIEVE}


def _groups(names: Sequence[str]) -> str:
    return f"group{'s' if len(names) > 1 else ''} {', '.join(names)}" if names else ""


def _compared(played: list[tuple[str, dict[str, Any], dict[str, Any], list[dict[str, Any]]]], tempo: float, bars: int, name: str) -> dict[str, Any]:
    """Save the plays of single groups as takes and set them beside each other: what each is, and what does not go together."""
    levels = {group: rms_db(res["recording"].audio) for group, _out, res, _expected in played}
    groups, missing, once = {}, {}, {}
    for group, out, res, expected in played:
        take = _keep_play(f"{name}-{group}", res, expected, tempo, bars, solo=[group])["take"]
        heard = _stem_music(res, tempo, bars)
        said = _joined(out.get("warning"), take.get("warning"))
        groups[group] = {"take_id": take["take_id"], "hits": len(expected), "rms_dbfs": round(levels[group], 1), "peak_dbfs": take["peak_dbfs"],
                         "level": round(levels[group] - max(levels.values()), 1), **({"music": heard} if heard else {}), **said}
        if out["midi_note_ons"] < len(expected):
            missing[group] = {k: out[k] for k in ("midi_note_ons", "expected_events")}
        once.update({k: out[k] for k in ("time_signature", "config_changed") if k in out})
    return {"groups": groups, **({"missing": missing} if missing else {}), "clashes": music.clashes({g: row["music"] for g, row in groups.items() if "music" in row}, bars * 4), **once}


def _clocked_play(ep: EP133, cfg: C.Config, desc: dict[str, Any], tempo: float, bars: int, record: bool, job: Job | None,
                  controls: Sequence[LiveControl] = (), knobs: _EffectKnobs | None = None):
    """Settle after FILE traffic, then START + clock for `bars` bars on the active project, with the live `controls` at their steps;
    returns (summary, raw result, expected events)."""
    automation: dict[int, list[dict]] = {}
    for c in controls:
        automation.setdefault(round(c.step * CLOCKS_PER_STEP), []).append(_control_event(c))
    expected_events = PJ.expected_events(desc, tempo, bars) if desc else []
    settled = _settle(job)
    _stage(job, "playing")
    with Midi(cfg.midi_hint) as midi, knobs.during(midi) if knobs else contextlib.nullcontext():
        res = player.play_pattern(midi, tempo, bars, audio_device=_audio_index(cfg, record), stage=lambda t: _stage(job, t), cancel=_cancel(job),
                                  clock_automation=automation)
    out: dict[str, Any] = {"bpm": tempo, "bars": bars, "midi_note_ons": len(res["midi_note_ons"]), "first_midi_note_ons": res["midi_note_ons"][:12],
                           "clock_jitter_ms": res["clock_jitter_ms"], "expected_events": len(expected_events), "settled_seconds": round(settled, 1)}
    facts = _own_channel_facts(controls, desc)
    out.update({k: res[k] for k in ("note", "cancelled") if res.get(k)})
    if "note" in facts:
        out["note"] = "; ".join(filter(None, [out.get("note"), facts["note"]]))
    if knobs:
        out["effect"] = knobs.report(lambda c: round(c.step * CLOCKS_PER_STEP) < res["clocks_sent"])
    meter = PJ.time_signature_note(desc, [desc.get("scene_cursor", 1)])
    if meter:
        out["time_signature"] = meter
    ons = res["midi_note_ons"]
    unsettled = None
    if ons and all(e["time_s"] < 0.05 for e in ons) and bars * 240.0 / tempo > 1.0:
        unsettled = ("the device fired notes only at START and then nothing: the sequencer was not settled (this happens "
                          "when playback follows FILE traffic too closely); wait about 6 s and play again")
    out.update(_joined(res.get("warning"), unsettled, facts.get("warning"), knobs and knobs.trouble))
    if ons and cfg.midi_clock != "in":
        cfg2 = C.Config.load(); cfg2.midi_clock = "in"; cfg2.save()      # the device clearly follows the clock; remember that
        out["config_changed"] = f'the device followed the Mac\'s clock, so midi_clock is now recorded as "in" (it was "{cfg.midi_clock}"), as set_config would'
    return out, res, expected_events


class ClockNotReceived(RuntimeError):
    pass


@contextlib.contextmanager
def _moving_cursor(ep: EP133, project: int, job: Job | None):
    """For playing single scenes of a project: gives its describe() view and a function that moves the scene cursor, which is what
    the Mac's START plays (START_PLAYS). However the block ends, the cursor is moved back. Each move is a checkpointed write that
    changes the cursor byte and nothing else; a cursor that is there already is not written."""
    original, _meta, _seconds = ep.read_project(project)
    home, slot, saved = PJ.scene_cursor(original), original, None

    def move_to(scene: int) -> None:
        nonlocal slot, saved
        PJ.need_scene(original, scene)
        if PJ.scene_cursor(slot) == scene:
            return
        check(_cancel(job))
        _stage(job, f"moving the scene cursor to scene {scene}")
        first = saved is None
        if first:
            saved = ep.checkpoint_of(project, original, f"cursor-{scene}", "play")
        tar = PJ.with_cursor(slot, scene)
        ep.write_project(project, tar, f"cursor-{scene}", base=slot, kind="play", checkpoint=saved if first else None)
        slot = tar

    failure: BaseException | None = None
    try:
        yield PJ.describe(original), move_to
    except BaseException as e:
        failure = e
        raise
    finally:
        if saved is not None:
            _stage(job, f"moving the scene cursor back to scene {home}")
            try:
                current, _meta, _seconds = ep.read_project(project)
                back = PJ.with_cursor(current, home) if PJ.is_whole(current) and PJ.scene_cursor(current) is not None else original     # a move that was cut short
                if current != back:
                    ep.write_project(project, back, f"cursor-{home}", base=current, kind="play")
            except Exception as e:
                trouble = str(e) if isinstance(e, E.NotReloaded) else (
                    f"the scene cursor of project {project} may not be back on scene {home}, because moving it back failed ({type(e).__name__}: {e}). "
                    f"The archive from before the play is the checkpoint {saved}: restore_checkpoint({project}, checkpoint=<that path>) puts it back")
                first = f"{type(failure).__name__}: {failure}".removesuffix(": ") + ". Besides, " if failure else ""
                raise RuntimeError(first + trouble) from (failure or e)


@contextlib.contextmanager
def _temporary_scenes(ep: EP133, project: int, original: bytes, rows: list[dict[str, Any]], label: str, job: Job | None):
    """For playing scenes that a project does not have: writes `rows` (as describe() has scenes) behind the project's own scenes and gives
    a function that moves the scene cursor to one of them by its index, and the path of the checkpoint. However the block ends, the slot is
    put back to exactly the archive `original`, which the checkpoint holds."""
    scenes, _song = PJ.scenes_from_base(original)
    first = len(scenes) + 1
    if len(scenes) + len(rows) > 99:
        raise ValueError(f"project {project} has {len(scenes)} scenes and playing groups alone needs {len(rows)} more, over the limit of 99: remove some, or play a scene whole")
    added = [PJ.SceneSpec(patterns=row["patterns"], time_signature=[v or 4 for v in row["time_signature"]]) for row in rows]
    tar, _doc, _changes = PJ.compile_spec(ProjectSpec(scenes=[*scenes, *added]), original, {})
    check(_cancel(job))
    saved = ep.checkpoint_of(project, original, label, "play")
    slot = original

    def put(archive: bytes, stage: str) -> None:
        nonlocal slot
        check(_cancel(job))
        _stage(job, stage)
        ep.write_project(project, archive, label, base=slot, kind="play", checkpoint=saved)
        slot = archive

    failure: BaseException | None = None
    try:
        put(tar, f"writing {len(rows)} scene{'s' if len(rows) > 1 else ''} for the groups alone")
        yield lambda index: put(PJ.with_cursor(slot, first + index), f"moving the scene cursor to play {index + 1} of {len(rows)}"), saved
    except BaseException as e:
        failure = e
        raise
    finally:
        _stage(job, f"putting project {project} back")
        try:
            current, _meta, _seconds = ep.read_project(project)
            if current != original:
                # what somebody changed in the slot during the play goes too, so it gets a checkpoint of its own
                ep.write_project(project, original, f"{label}-back", base=current, kind="play", checkpoint=saved if PJ.same_files(current, slot) else None, exact=True)
        except Exception as e:
            trouble = (f"project {project} holds again what it held before the play, but the device may be on another project: {e}" if isinstance(e, E.NotReloaded) else
                       f"project {project} may still have the scenes that were written for the play, because putting it back failed ({type(e).__name__}: {e}). The archive "
                       f"from before the play is the checkpoint {saved}: restore_checkpoint({project}, checkpoint=<that path>) puts it back")
            said = f"{type(failure).__name__}: {failure}".removesuffix(": ") + ". Besides, " if failure else ""
            raise RuntimeError(said + trouble) from (failure or e)


@mcp.tool(annotations=RW)
def render_song(project: Project, positions: Annotated[list[int] | None, Param(description="scene numbers to play, in this order, instead of the song")] = None, bpm: Bpm | None = None, name: str | None = None, wait: bool | None = None) -> dict[str, Any]:
    """Record a project's whole song from the Mac with nobody at the device: for each song position the scene cursor is moved to
    its scene (a checkpointed write, about 13 s), which plays under MIDI clock for the length of its longest pattern and is
    recorded, and the pieces are stitched into one WAV (plus one take per position with its timing grade). However this ends,
    the cursor is moved back to where it was. The device must be set to receive MIDI clock (101) once; the song mode of the
    device itself is not used. Runs as a job; cancel_job stops it, and the positions that were finished are stitched."""
    def work(job: Job | None) -> dict[str, Any]:
        import numpy as np

        pieces, takes, changed = [], [], None
        sr = 48000
        with _device() as (ep, cfg), _moving_cursor(ep, project, job) as (desc, move_to):
            song = [int(p) for p in (positions or desc.get("song") or [desc.get("scene_cursor") or 1])]
            tempo = float(bpm or desc.get("bpm") or cfg.default_bpm)
            scenes = {s["scene"]: s for s in desc.get("scenes", [])}
            if not scenes:
                raise RuntimeError(f"project {project} has no scenes to render")
            unknown = [n for n in song if n not in scenes]
            if positions and unknown:        # before anything plays: a wrong number at the end used to cost the scenes before it
                raise ValueError(f"positions names scene {unknown[0]}, and project {project} has scenes {min(scenes)} to {max(scenes)}: positions takes scene numbers "
                                 f"in the order to play them, not places in the song, which is {desc.get('song')}")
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
                move_to(scene_no)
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
                changed = changed or out.get("config_changed")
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
        take.pop("positions")
        meter = PJ.time_signature_note(desc, song[: len(pieces)])
        return {"song": take, "bpm": tempo, "seconds": round(len(audio) / sr, 2), "positions": takes, **({"time_signature": meter} if meter else {}),
                **({"config_changed": changed} if changed else {})}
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
def play_notes(notes: list[LiveNote], record: bool = True, name: str | None = None, controls: list[LiveControl] | None = None, keep_effect: bool = False,
               wait: bool | None = None) -> dict[str, Any]:
    """Play pads live from the Mac at the given times (group + keypad label, or MIDI note), on the active project; records them into a take and reports the measured note-to-audio latency of each hit (`sent`, the first 100). A pad with a MIDI channel of its own is played chromatically with note and channel. `controls` moves bend, vibrato, sustain or the effect's knobs at given times (get_guide("device"), live controls); the effect's knobs are sent back afterwards unless keep_effect."""
    notes = [n if isinstance(n, LiveNote) else LiveNote.model_validate(n) for n in notes]
    events = [{"time_s": n.time_s, "note": n.midi_note(), "velocity": n.velocity, "duration_s": n.duration_s, "channel": n.channel} for n in notes]
    moves = _controls(controls, "time_s", "play_notes")
    moves_fx = any(c.kind in FX_KNOBS for c in moves)
    length = max([e["time_s"] + e["duration_s"] for e in events] + [c.time_s for c in moves], default=0.0)
    expected = length + 3.0 + (4.0 + SETTLE_SECONDS if moves_fx else 0.0)
    unheard = sorted({e["note"] for e in events if e["channel"] is None and not 36 <= e["note"] <= 83})

    def work(job: Job | None) -> dict[str, Any]:
        with _device() as (ep, cfg):
            knobs = _EffectKnobs(ep, ep.active_project().get("project"), moves, keep_effect) if moves_fx else None
            settled = _settle(job)
            with Midi(cfg.midi_hint) as midi, knobs.during(midi) if knobs else contextlib.nullcontext():
                res = player.play_notes(midi, events, audio_device=_audio_index(cfg, record), cancel=_cancel(job),
                                        controls=[{"time_s": c.time_s, **_control_event(c)} for c in moves])
        facts = _own_channel_facts(moves, PJ.describe(knobs.archive) if knobs else None)
        outside = (f"note {', '.join(map(str, unheard))} without a channel: on the shared channel the pads answer 36-83 only; a pad with a midi_channel of its own "
                   "plays other notes on that channel") if unheard else None
        out: dict[str, Any] = {"sent": res["sent"][:100], "sent_total": len(res["sent"]), "settled_seconds": round(settled, 1),
                               **_joined(res.get("warning"), outside, facts.get("warning"), knobs and knobs.trouble), **({"note": facts["note"]} if "note" in facts else {})}
        if knobs:
            out["effect"] = knobs.report(lambda c: True)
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
def list_takes(limit: Annotated[int, Param(ge=1)] = 30) -> dict[str, Any]:
    """The newest recorded takes, newest first: id, kind, seconds, peak, and bpm and bars where they apply. `total` says how many there are; a larger limit reaches the older ones."""
    files = _take_files()
    rows = [C.read_json(f, {}) or {} for f in files[:limit]]
    return {"total": len(files), "takes": [{k: r[k] for k in ("take_id", "kind", "seconds", "peak_dbfs", "bpm", "bars") if r.get(k) is not None} for r in rows]}


def _take(take_id: str) -> dict[str, Any]:
    info = C.read_json(os.path.join(C.HOME, "takes", _safe_id(take_id) + ".json"))
    if info is None:
        raise FileNotFoundError(f"no take {take_id!r} (list_takes shows them)")
    return info


@mcp.tool(annotations=RO)
def get_take(take_id: str, detail: bool = False) -> dict[str, Any]:
    """A take's record: WAV path, levels and the timing grade. The lists of single events (played, expected, sent by the device, each one's offset, onsets, silences) are left out and counted in `left_out`; detail=True returns them."""
    info = _take(take_id)
    return {k: v for k, v in info.items() if k != "marks"} if detail else _brief_take(info)


ONSETS_SHOWN = 200


@mcp.tool(annotations=RO)
def measure_take(take_id: str, expected_times_s: list[float] | None = None, bpm: Bpm | None = None, ticks: list[int] | None = None) -> dict[str, Any]:
    """Grade a take's onsets against expected times (seconds from the take's start mark, or ticks at a BPM; `bpm` defaults to the bridge's default BPM). Also lists the first 200 onsets and silent spans, with their totals, and the 4-band balance; without expected times that is all."""
    import soundfile as sf
    from .audio import Recording

    info = _take(take_id)
    audio, sr = sf.read(info["wav"], dtype="float32", always_2d=True)
    rec = Recording(audio=audio, samplerate=sr)
    start = int(info.get("start_sample") or 0)
    if ticks is not None:
        expected_times_s = [t * 60.0 / (float(bpm or _cfg().default_bpm) * PJ.PPQN) for t in ticks]
    out = player.grade(rec, start, expected_times_s or [])
    for key, total in (("all_onsets_s", "onsets_total"), ("silent_spans_s", "silent_spans_total")):
        out[total], out[key] = len(out[key]), out[key][:ONSETS_SHOWN]
    return out


READ_SECONDS, BARS_SHOWN = 120.0, 16


@mcp.tool(annotations=RO)
def analyze_music(sound: SoundRef, bpm: Bpm | None = None, bars: Bars | None = None, start_s: float | None = None, seconds: float | None = None,
                  semitones: float | None = None, target_bpm: Bpm | None = None) -> dict[str, Any]:
    """Read the music in a sound by measurement, free and offline: tempo and bars, tuning in cents, key, and for each bar its strongest notes, a chord guess and the bass note of each beat. `sound` is a library sound (slot number or id), a take id or a WAV path; give `bpm` or `bars` when you know them. `semitones` or `target_bpm` adds the reading as it will sound when the pad is pitched by that much. Use it before writing a bass or a melody over a loop: get_guide("beats")."""
    if semitones is not None and target_bpm is not None:
        raise ValueError("semitones and target_bpm both say how far the pad is pitched: give one of them")
    if start_s is not None and start_s < 0 or seconds is not None and seconds <= 0:
        raise ValueError("start_s must be 0 or more and seconds more than 0")
    ref = listening._source(sound, L.Library())
    x, sr = EMB.read_audio(ref["path"], ref.get("samplerate"), ref.get("channels"))
    if ref["kind"] == "take":
        x = x[int(ref["info"].get("start_sample") or 0):]
        if seconds is None and ref["info"].get("kind") == "pattern" and ref["info"].get("bars") and ref["info"].get("bpm"):
            x = x[: round(ref["info"]["bars"] * 240.0 / ref["info"]["bpm"] * sr)]          # what rings on after the last bar is no part of it
    x = x[round((start_s or 0.0) * sr):]
    if seconds is not None:
        x = x[: round(seconds * sr)]
    asked, x = len(x) / sr, x[: int(READ_SECONDS * sr)]
    reading = music.read(x, sr, bpm=bpm, bars=bars)
    label = ref["label"]
    if ref["id"].startswith("slot-"):
        label = f"{int(ref['id'][5:])}{label.removeprefix(ref['id'])}"
    out = {"sound": label, **({"cut": f"only the first {READ_SECONDS:g} s of {asked:.0f} were read: start_s and seconds choose another stretch"} if asked > READ_SECONDS else {}),
           **_first_bars(reading)}
    if semitones is not None or target_bpm is not None:
        out["as_it_will_sound"] = _pitched(reading, semitones if semitones is not None else 12 * math.log2(target_bpm / reading["tempo"]["bpm"]))
    out["believe_it"] = out.pop("believe_it")
    return out


def _first_bars(reading: dict[str, Any]) -> dict[str, Any]:
    rows = reading["bars"]
    return {**reading, "bars": rows[:BARS_SHOWN], **({"more_bars": len(rows) - BARS_SHOWN} if len(rows) > BARS_SHOWN else {})}


def _pitched(reading: dict[str, Any], semitones: float) -> dict[str, Any]:
    """The `as_it_will_sound` entry of analyze_music: the reading at that pitch, and the ways to get concert notes in tune with it."""
    def brief(steps: float) -> dict[str, Any]:
        there = music.transposed(reading, steps)
        return {"semitones": round(steps, 2), "bpm": there["tempo"]["bpm"], **{k: there[k] for k in ("key", "tuning_cents") if k in there}}
    out = {**brief(semitones), "bars": _first_bars(music.transposed(reading, semitones))["bars"]}
    if round(semitones, 2) % 1:
        out["whole_semitones"] = [brief(steps) for steps in (math.floor(semitones), math.floor(semitones) + 1)]
    if out["tuning_cents"]:
        out["tune_to"] = f"tuning_cents {out['tuning_cents']} in the project spec puts concert notes in tune with it"
    own, bpm = reading["tuning_cents"], reading["tempo"]["bpm"]
    kept = ", ".join(filter(None, [reading.get("key"), f"{abs(own)} cents {'sharp' if own > 0 else 'flat'}" if own else None]))
    return {**out, "or_stretch": f"time_mode \"bpm\" with sample_bpm {bpm} plays it at the project's tempo in its own key{f' ({kept})' if kept else ''}; measured 2026-12-25, the "
                                 "stretched loop read less clearly in pitch"}


# ------------------------------------------------------------------ the sample library

Bank = Literal["kick", "snare", "hat", "perc", "bass", "melodic", "user"]


@mcp.tool(annotations=RO)
def library_status() -> dict[str, Any]:
    """The companion sample library: how many sounds are indexed (device slots from the last backup, imports, uploads), how many are loaded on the device, when it was built, and the state of the vector index behind the semantic tools: how many sounds have no vector yet, and what to ask the human for then."""
    lib = L.Library()
    return {**lib.status(), "embeddings": EMB.index_status(library=lib)}


def _filters(labels, exclude, min_seconds, max_seconds, pitched, bank, on_device, pitch_class) -> dict[str, Any]:
    return {"labels": labels, "exclude": exclude, "min_seconds": min_seconds, "max_seconds": max_seconds, "pitched": pitched, "bank": bank,
            "on_device": on_device, "pitch_class": pitch_class}


def _index_summary(status: dict[str, Any]) -> dict[str, Any]:
    keys = ("exists", "items", "windows", "built", "model", "dimension", "stale", "missing", "changed", "gone", "preparation_changed", "missing_examples", "note", "action")
    return {k: status[k] for k in keys if k in status and (status[k] not in (None, [], 0, False) or k in ("exists", "items", "stale"))}


def _found(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Library rows without what they have nothing to say about; the slot stays, None for a sound that is not on the device."""
    return [{k: v for k, v in row.items() if k == "slot" or v not in (None, [], False)} for row in rows]


def _semantic_rows(hits: list[tuple[str, float]], lib: L.Library) -> list[dict[str, Any]]:
    return _found([{**L.Library.row(lib.records[rid]), "similarity": round(sim, 4)} for rid, sim in hits])


@mcp.tool(annotations=RO_GOOGLE)
def search_sounds(query: str | None = None, labels: list[str] | None = None, exclude: list[str] | None = None,
                  min_seconds: float | None = None, max_seconds: float | None = None, pitched: bool | None = None,
                  bank: Bank | None = None, on_device: bool | None = None, pitch_class: str | None = None, limit: int = 25,
                  semantic: bool = False) -> dict[str, Any]:
    """Find library sounds by words in their name or labels, by labels (kick, snare, hat_closed, bass, chord, vocal, short, punchy, dark, bank:kick...: list_labels has them all), length, pitch, bank, or whether they are on the device. semantic=True ranks by meaning instead, for character ("dusty boom bap snare"): the query is sent to Google (a fraction of a cent, needs GEMINI_API_KEY), the filters still apply, and only sounds that have a vector are found. `mode` says which ranking answered: without vectors or the key it is the word search. get_guide("library") says when to use which."""
    lib = L.Library()
    filters = _filters(labels, exclude, min_seconds, max_seconds, pitched, bank, on_device, pitch_class)
    if not semantic or not (query or "").strip():
        out: dict[str, Any] = {"mode": "words", "sounds": _found(lib.search(query=query, limit=limit, **filters))}
        if semantic:
            out["note"] = "semantic search needs a query; the filters alone answered"
        return out
    store = EMB.Store.load()
    status = EMB.index_status(store, lib)
    if not store.exists:
        return {"mode": "words", "sounds": _found(lib.search(query=query, limit=limit, **filters)), "index": _index_summary(status),
                "note": f"no vector index, so these are word matches: {status['action']}"}
    emb = EMB.Embedder()
    try:
        qvec = emb.embed_text(query)
    except GP.GeminiUnavailable as e:
        return {"mode": "words", "sounds": _found(lib.search(query=query, limit=limit, **filters)), "index": _index_summary(status),
                "note": f"the query could not be embedded ({e}), so these are word matches"}
    hits = store.search(qvec, limit=limit, kinds=("sound",), keep=lambda rid, _rec: rid in lib.records and L.Library.matches(lib.records[rid], **filters))
    out = {"mode": "meaning", "query": query, "sounds": _semantic_rows(hits, lib), "index": _index_summary(status),
           "paid_requests": emb.requests, "embedded_now": emb.embedded_now}
    if status.get("stale"):
        out["note"] = f"the vector index is stale ({status.get('missing', 0)} sounds missing, {status.get('changed', 0)} changed): {status['action']}"
    return out


@mcp.tool(annotations=RO_GOOGLE)
def find_similar_sounds(like: str, start_s: float | None = None, seconds: float | None = None,
                        labels: list[str] | None = None, exclude: list[str] | None = None, min_seconds: float | None = None, max_seconds: float | None = None,
                        pitched: bool | None = None, bank: Bank | None = None, on_device: bool | None = None, pitch_class: str | None = None,
                        limit: int = 15) -> dict[str, Any]:
    """Library sounds that sound like an example, by cosine similarity in gemini-embedding-2's space. `like` is a library sound (a slot number or id), a take id, a WAV path, or words. A library sound that has a stored vector costs nothing; one without, a take, a file, words, and any window (start_s/seconds, for a moment inside a recording) are sent to Google to be embedded (about $0.00016 per second of audio, cached; `query` says so), which needs GEMINI_API_KEY. Only library sounds that have a vector can be found; `index` says how many have none and what to ask the human for. The usual filters apply, and the example itself is left out."""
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


@mcp.tool(annotations=RO_GOOGLE)
def vibe_distance(take_id: str, references: list[str], per_position: bool = True) -> dict[str, Any]:
    """How far a recorded take sits from each reference in character (distance = 1 - cosine similarity; smaller is closer), beside the 4-band spectral report. A reference is a genre or mood in words, a WAV path, a library sound or another take. A song render is measured per position too. The take, its positions and every reference without a stored vector are sent to Google to be embedded (about $0.00016 per second of audio, so a cent or two for a song), which needs GEMINI_API_KEY. It says nothing about tuning or timing: measure_take grades the timing. get_guide("library") says how to read distances."""
    info = _take(take_id)
    if not references:
        raise ValueError("give at least one reference: words (a genre or mood), a WAV path, a library sound or a take id")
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
def describe_library_sound(sound: SoundRef) -> dict[str, Any]:
    """Everything the library measured about one sound (a slot number or a library id): length, attack, decay, sustain, brightness, pitch and confidence, low/high energy shares, device metadata, labels and tags."""
    rec = L.Library().get(sound)
    if rec is None:
        raise KeyError(f"no library record for {sound!r} (search_sounds finds ids; rebuild_library indexes the last backup)")
    return rec


@mcp.tool(annotations=SETS)
def tag_sound(sound: SoundRef, add: list[str] | None = None, remove: list[str] | None = None) -> dict[str, Any]:
    """Add or remove free-form tags on a library sound (a slot number or id), e.g. "boop", "amen", "dark"; tags are searchable like labels."""
    return L.Library.row(L.Library().tag(sound, add, remove))


@mcp.tool(annotations=RW)
def import_sounds(paths: list[str], tags: list[str] | None = None, origin: str | None = None, license_note: str | None = None) -> dict[str, Any]:
    """Copy WAVs, or every WAV of a folder, into the library and index them with measured features and guessed labels, without touching the device; load_sound puts one on a slot later. Record where they came from and under what licence. The result has the number of files and the first 20 of the new records."""
    lib = L.Library()
    imported = []
    for p in paths:
        p = os.path.expanduser(p)
        files = sorted(glob.glob(os.path.join(p, "*.wav")) + glob.glob(os.path.join(p, "*.WAV"))) if os.path.isdir(p) else [p]
        for f in files:
            imported.append(lib.import_wav(f, tags=tags, origin=origin, license_note=license_note))
    return {"imported": len(imported), "sounds": [L.Library.row(r) for r in imported[:20]],
            **({"note": "only the first 20 are listed; search_sounds finds the others"} if len(imported) > 20 else {})}


@mcp.tool(annotations=RW)
def extract_sounds(wav_path: str, mode: L.ExtractMode = "hits", max_sounds: Annotated[int, Param(ge=1, le=48)] = 12, prefix: str | None = None,
                   tags: list[str] | None = None, origin: str | None = None, max_seconds: float | None = None,
                   centroid_min_hz: float | None = None, centroid_max_hz: float | None = None) -> dict[str, Any]:
    """Cut a longer recording (a loop, a field recording, a generated piece) into single sounds and add each to the library with measured features and labels; nothing goes to the device until load_sound. mode "hits" takes transient one-shots, "notes" held pitched notes and "phrases" passages with silence between, "events" sounds that ring into each other, "windows" stretches of continuous material. Up to max_sounds are kept, and of hits, notes and phrases that are alike only one. centroid_min_hz/centroid_max_hz choose by brightness (get_guide("library")). forget_sound drops a bad cut."""
    lib = L.Library()
    res = lib.extract_sounds(wav_path, mode=mode, max_sounds=max_sounds, prefix=prefix, tags=tags, origin=origin, max_seconds=max_seconds,
                             centroid_min_hz=centroid_min_hz, centroid_max_hz=centroid_max_hz)
    res["sounds"] = [L.Library.row(r) for r in res.pop("records")]
    res["note"] = (f"the new sounds are in the library: search_sounds finds them by words and features now, and by meaning once the human has run `{EMB.SCRIPT}`; "
                   "load_sound puts one on the device")
    return res


@mcp.tool(annotations=OVERWRITES)
def forget_sound(sound: SoundRef, delete_file: bool = False) -> dict[str, Any]:
    """Drop a library record that is not on the device (an import or an extracted sound) and, with delete_file, its WAV under library/wav, which cannot be undone. A sound on the device is removed with delete_sound instead."""
    return L.Library().forget(sound, delete_file=delete_file)


@mcp.tool(annotations=OVERWRITES)
def load_sound(sound: SoundRef, slot: Slot | None = None, samplerate: SampleRate = 46875, mono: bool = True, acknowledge_overwrite: str | None = None,
               start_s: Annotated[float | None, Param(ge=0, description="where the stretch to load starts")] = None,
               seconds: Annotated[float | None, Param(gt=0, description="how long the stretch is; left out, to the end")] = None,
               name: str | None = None, assign: Annotated[PadPlace | None, Param(description="put the sound on this pad as well")] = None,
               wait: bool | None = None) -> dict[str, Any]:
    """Upload a sound to a device slot (default the first free from 600), converted and byte-verified: a library sound (by id), a take (by id) or a WAV path, whole or the stretch that start_s and seconds choose. A take, a file or a stretch becomes a library sound first. The library then knows which slot holds it, and the slot's record keeps the sound's description, category, tags and origin. `assign` also puts the slot on a pad of a project: the pad's trim becomes the whole new sound, its other fields stay. At most 20 s in stereo, 40 s in mono. Replacing an occupied slot needs acknowledge_overwrite, as in upload_sound."""
    assign = PadPlace.model_validate(assign) if isinstance(assign, dict) else assign
    lib = L.Library()
    rec, stretch = lib.get(sound), start_s is not None or seconds is not None
    path = ((rec or {}).get("source") or {}).get("path")
    if rec is not None and (not path or not os.path.exists(path)):
        raise FileNotFoundError(f"the library has no audio file for {sound!r} ({path})")
    if rec is not None and path.endswith(".pcm") and not stretch:
        raise ValueError(f"{sound!r} is a device slot already (slot {rec.get('slot')}); assign_pads puts it on a pad, upload_sound takes WAVs")
    if rec is None or stretch:
        rec = _into_library(lib, sound, start_s, seconds, mono, name)
    return _upload(rec["source"]["path"], slot, name or rec.get("name"), samplerate, mono, None, acknowledge_overwrite, wait, assign)


def _into_library(lib: L.Library, sound: str, start_s: float | None, seconds: float | None, mono: bool, name: str | None) -> dict[str, Any]:
    """The library record of a take, an audio file, or a stretch of one or of a library sound, made now unless it is there already.
    What the device would not take is refused before."""
    ref = EMB.resolve_reference(sound, lib)
    if ref["kind"] == "text" or ref["kind"] == "file" and ref["path"].endswith(".pcm"):
        raise KeyError(f"no library record {sound!r}, nor a take or an audio file of that name (search_sounds, list_takes)")
    x, sr = EMB.read_audio(ref["path"], ref.get("samplerate"), ref.get("channels"))
    start = int(round((start_s or 0.0) * sr))
    if start >= len(x):
        raise ValueError(f"start_s {start_s or 0:g} is at or beyond the end of {ref['label']} ({len(x) / sr:.2f} s)")
    cut = x[start: len(x) if seconds is None else start + max(1, int(round(seconds * sr)))]
    _check_length(len(cut) / sr, 1 if mono else cut.shape[1], "choose a stretch with start_s and seconds")
    take = ref["label"] if ref["kind"] == "take" else None
    if len(cut) == len(x) and not ref["path"].endswith(".pcm"):
        return _record_of_file(lib, ref["path"]) or lib.import_wav(ref["path"], origin=take and f"take {take}", name=name)
    parent = lib.records.get(ref["id"] or "") or {}
    origin = f"take {take}" if take else (parent.get("source") or {}).get("origin") or ref["label"]
    return lib.import_audio(cut, sr, name or f"{(parent.get('name') or os.path.splitext(ref['label'])[0])[:12]} {start / sr:.1f}s",
                            {"original": ref["path"], "origin": origin, "stretch": {"start_s": round(start / sr, 3), "seconds": round(len(cut) / sr, 3)}})


@mcp.tool(annotations=OVERWRITES)
def sync_library(wait: bool | None = None) -> dict[str, Any]:
    """Bring the library in line with the device: index slots it does not know (read from the device, about 7 s each) and forget slots that were deleted on the device."""
    def work(job: Job | None) -> dict[str, Any]:
        with _device() as (ep, _c):
            return L.Library().sync_with_device(ep, stage=lambda t: _stage(job, t))
    return _run_or_job("sync_library", "library-sync", 20.0, wait, work)


@mcp.tool(annotations=OVERWRITES)
def rebuild_library(backup: str | None = None) -> dict[str, Any]:
    """Re-index every device slot from the newest complete backup with sounds (or the named backup folder; one that was cut short is refused), keeping imports and tags; a few seconds, no device traffic."""
    return L.Library().rebuild_from_backup(backup)


# ------------------------------------------------------------------ making sounds, chopping, a critic

@mcp.tool(annotations=RW_GOOGLE)
def generate_sounds(brief: str, kind: S.SoundKind, max_sounds: Annotated[int, Param(ge=1, le=S.MAX_SOUNDS)] = 12, name: str | None = None,
                    bpm: Bpm | None = None, bars: Bars | None = None, key: str | None = None, seconds: Annotated[float | None, Param(gt=0)] = None,
                    vocals: bool = False, verbatim: bool = False, from_piece: str | None = None, edit: S.Edit | None = None, like: str | None = None,
                    wait: bool | None = None) -> dict[str, Any]:
    """Make any sound you can describe, when nothing in the library fits: Google's Lyria 4 makes a piece from `brief`, cut by `kind` into library sounds, or for "loop" into WAVs for chop_sample; each call costs about $0.10 under the human's daily limit, runs as a job of about 30 s and sends nothing to the device. `from_piece` (an earlier result's interaction_id) with `edit` isolates, removes, adds or swaps the part `brief` names: melodic parts and a version without drums work, drums alone are refused. `like` (a library sound's id, a take id, a WAV or MP3 path; no voice) is uploaded to Google as a reference: see get_guide("sampling")."""
    clip = None
    if like:
        clip = EMB.resolve_reference(like).get("path")
        if not clip or clip.endswith(".pcm"):        # words, or a device slot, whose audio is kept here as raw samples
            raise ValueError(f"like={like!r} names no WAV or MP3: give a library sound that has a file (not a device slot), a take id or a path")

    def work(_job: Job | None) -> dict[str, Any]:
        return S.generate_sounds(brief, kind, max_sounds=max_sounds, name=name, bpm=bpm, bars=bars, key=key, seconds=seconds, vocals=vocals, verbatim=verbatim,
                                 from_piece=from_piece, edit=edit, like=clip)
    return _run_or_job("generate_sounds", kind, 30.0, wait, work)


@mcp.tool(annotations=OVERWRITES)
def chop_sample(
    wav_path: str,
    group: Group = "C",
    start_s: Annotated[float | None, Param(ge=0, description="where the part to chop starts in the file")] = None,
    seconds: Annotated[float | None, Param(gt=0, description="how long the part to chop is, before any change of speed")] = None,
    mode: CH.ChopMode = "hybrid",
    num_slices: Annotated[int, Param(ge=1, le=12)] = 12,
    screw_semitones: Annotated[float, Param(ge=-12.0, le=12.0, description="pitch and speed together, as on a turntable, in semitones; -3.5 is a slow chopped-and-screwed feel")] = 0.0,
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
    """Cut a loop, a breakbeat or a part of a longer recording (start_s, seconds; at most 20 s in stereo, 40 s in mono) into up to 12 slices for the pads of `group`: mode "hybrid" (eighths of the loop, then its strongest other attacks), "equal" or "transients". The audio is uploaded into ONE sample slot, of which each pad plays its part, one cutting off the other; upload=False only shows the slices. With `project` the pads are written into that project, else the result's `pads` are for assign_pads. Replacing an occupied slot needs acknowledge_overwrite. get_guide("project") has the details."""
    audio, pcm, info = CH.prepare_chopped_audio(
        wav_path,
        samplerate=samplerate,
        mono=mono,
        normalize_dbfs=-1.0,
        screw_semitones=screw_semitones,
        source_bpm=source_bpm,
        target_bpm=target_bpm,
        start_s=start_s,
        seconds=seconds,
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


@mcp.tool(annotations=RO_GOOGLE)
def critique_take(
    take_id: str,
    target_vibe: str = "Houston Chop & Screw beat with warm sub-bass, crisp snare pocket, and smooth sample chops",
    use_gemini: bool = True,
) -> dict[str, Any]:
    """Measure a recorded take: 4-band balance (sub, low, mid, high), crest factor, clipping, warnings, and its timing grade. With GEMINI_API_KEY set this also sends the recording to Google, where `gemini-3.1-pro-preview` listens to it and returns a critique against `target_vibe` with suggested changes: a paid request of a few cents under the daily limit, and an opinion that can be wrong. Without the key, or with use_gemini=False, nothing is sent and the measurements come back alone."""
    info = _take(take_id)
    return GP.critique_take_with_gemini(
        wav_path=info["wav"],
        grade_report=_brief_grade(info.get("grade") or {}),
        target_vibe=target_vibe,
        use_gemini=use_gemini,
    )


@mcp.tool(annotations=RO_GOOGLE)
def listen(sound: SoundRef, question: Annotated[str | None, Param(min_length=1, max_length=listening.MAX_QUESTION, description="left out, the model describes what it hears")] = None,
           start_s: Annotated[float | None, Param(ge=0, description="where the stretch to hear starts")] = None,
           seconds: Annotated[float | None, Param(ge=listening.MIN_SECONDS, le=listening.MAX_SECONDS, description="how long it is; left out, to the end, at most 30 s")] = None,
           model: Literal[listening.MODELS] | None = None, wait: bool | None = None) -> dict[str, Any]:
    """Ask a model that hears what is in a sound: a library sound (a slot number or id), a take id, or the path of a WAV or MP3. The audio is sent to Google, for a fraction of a cent to about a cent under the human's daily limit, and nothing is written to the library. The answer is one more opinion, better on what plays in a piece than on single drum hits, about which it is often wrong: get_guide("listening")."""
    def work(_job: Job | None) -> dict[str, Any]:
        return listening.listen(sound, question, start_s=start_s, seconds=seconds, model=model)
    return _run_or_job("listen", "listen", 8.0, wait, work)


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
    """Running and recent jobs, oldest first. A finished one is listed without its result, which job_status(job_id) returns."""
    rows = []
    for job in JOBS.all():
        row = job.snapshot()
        if job.done:
            row = {k: row[k] for k in ("job_id", "kind", "name", "status", "elapsed_seconds")} | ({"error": row["error"][:160]} if row["error"] else {})
        rows.append(row)
    return rows


@mcp.tool(annotations=RW)
def cancel_job(job_id: str) -> dict[str, Any]:
    """Ask a running job to stop between steps (a backup or crate upload stops after the current file)."""
    return JOBS.cancel(job_id).snapshot()


PANIC_WAIT = 5.0            # seconds panic waits for whatever holds the device


@mcp.tool(annotations=SETS)
def panic() -> dict[str, Any]:
    """Silence the device: ask everything that runs here to stop, a job in the background too, then send STOP and, on all 16 channels, all notes off, sustain off, pitch bend centred and vibrato at 0. The effect and its knobs stay as they are. Harmless when nothing plays. A call that holds the device gets a few seconds to stop; if it needs longer, the error says who holds it."""
    stopped = [{k: v for k, v in job.snapshot().items() if k in ("job_id", "kind", "name", "stage")} for job in JOBS.stop()]
    try:
        with _device(timeout=PANIC_WAIT) as (_ep, cfg), Midi(cfg.midi_hint) as midi:
            midi.panic()
    except Exception as e:
        asked = f"asked to stop: {', '.join(j['kind'] for j in stopped)}; " if stopped else ""
        raise RuntimeError(f"{asked}the messages that silence the device were not all sent: {e}") from e
    return {"stopped": stopped, "sent": "STOP, then on 16 channels: all notes off, sustain off, pitch bend centred, vibrato at 0"}


LEAVE_SECONDS = 45.0        # what still holds the device when the server ends gets this long to finish the step it is in


def run() -> None:
    C.load_secrets()   # GEMINI_API_KEY and friends from ~/Music/ko-bridge/secrets.env; values are never logged
    try:
        _server.run(transport="stdio")
    finally:           # job threads die with the process: not in the middle of a write, nor with the scene cursor moved
        JOBS.stop(over=True)
        until = time.monotonic() + LEAVE_SECONDS
        while _device_lock.locked() and time.monotonic() < until:
            time.sleep(0.05)
