"""Authoring an EP-133 project: typed specs in, an epsysex JSON document (compiled over the slot's current archive) out.

Pads are addressed the way the device labels them: group A-D and the keypad label "." "0" "enter" "1".."9". The archive's
pNN numbering and the MIDI note are derived (epsysex midi-reference.md, calibrated on the device):

    label:   .    0   enter  1    2    3    4    5    6    7    8    9
    note:   +0   +1   +2    +3   +4   +5   +6   +7   +8   +9  +10  +11   (group base: A 36, B 48, C 60, D 72)
    member: p10  p11  p12   p07  p08  p09  p04  p05  p06  p01  p02  p03

Timing is 96 PPQN: a 16th step is 24 ticks, a bar 384. A pattern event's note is the pitch relative to the pad's root
note and is also what the device sends out over MIDI, so the default root is the pad's own note and the default event
note is that root: native pitch unless asked otherwise. Fader lanes take parameter names and 0..1 values.
"""
from __future__ import annotations

import base64
import glob
import os
import re
import struct
from typing import Any, Literal

from epsysex.compile import (SCENE_CHUNK_SIZE, SCENE_CURSOR_OFFSET, SCENE_HEADER_SIZE, SCENES_SIZE, SONG_ENTRIES_OFFSET, SONG_LENGTH_OFFSET,
                             compile_project)
from epsysex.tar import build_archive, iter_members, member_payloads, patch_member_in_place, tar_padding
from pydantic import BaseModel, Field

PPQN = 96
STEP_TICKS = 24
BAR_TICKS = 384

Group = Literal["A", "B", "C", "D"]
PAD_LABELS = (".", "0", "enter", "1", "2", "3", "4", "5", "6", "7", "8", "9")   # by note offset 0..11
PAD_MEMBER_BY_OFFSET = (10, 11, 12, 7, 8, 9, 4, 5, 6, 1, 2, 3)                   # archive pNN for the same offsets
GROUP_BASE_NOTE = {"A": 36, "B": 48, "C": 60, "D": 72}
PadLabel = Literal[".", "0", "enter", "1", "2", "3", "4", "5", "6", "7", "8", "9"]

FADER_PARAMETERS = ("level", "pitch", "time", "lowpass", "highpass", "fx", "attack", "release", "pan", "tune", "velocity", "modulation")
FaderParameter = Literal["level", "pitch", "time", "lowpass", "highpass", "fx", "attack", "release", "pan", "tune", "velocity", "modulation"]
TIME_MODES = ("off", "bpm", "bar", "reverse")
PLAY_MODES = ("oneshot", "key", "legato")
FX_TYPES = ("off", "delay", "reverb", "distortion", "chorus", "filter", "compressor")


# ----------------------------------------------------------------------------- pad addressing

def pad_offset(label: str) -> int:
    label = str(label).lower()
    if label not in PAD_LABELS:
        raise ValueError(f"pad {label!r} is not a keypad label; use one of {PAD_LABELS}")
    return PAD_LABELS.index(label)


def pad_member_number(label: str) -> int:
    """Archive pad number 1-12 (pads/<g>/pNN) for a keypad label."""
    return PAD_MEMBER_BY_OFFSET[pad_offset(label)]


def pad_note(group: str, label: str) -> int:
    return GROUP_BASE_NOTE[group.upper()] + pad_offset(label)


def label_for_member(number: int) -> str:
    return PAD_LABELS[PAD_MEMBER_BY_OFFSET.index(number)]


def pad_for_note(note: int) -> dict[str, Any]:
    if not 36 <= note <= 83:
        raise ValueError(f"note {note} is outside the pad range 36..83")
    group = "ABCD"[(note - 36) // 12]
    offset = (note - 36) % 12
    return {"note": note, "group": group, "pad": PAD_LABELS[offset], "member": f"pads/{group.lower()}/p{PAD_MEMBER_BY_OFFSET[offset]:02d}"}


# ----------------------------------------------------------------------------- specs

class PadSpec(BaseModel):
    """One pad's sound assignment and sound design (the per-project pad record)."""
    group: Group
    pad: PadLabel = Field(description='keypad label: "." "0" "enter" or "1".."9"')
    slot: int = Field(ge=0, le=999, description="sample slot 1-999; 0 clears the pad")
    trim_start: int = Field(default=0, ge=0, description="frames at the sample's native rate")
    trim_end: int | None = Field(default=None, ge=1, description="trim LENGTH in frames from trim_start (not an end frame; the device resets a pad whose start + length exceeds the sample to the whole sample); None = the whole sample")
    sample_bpm: float = Field(default=120.0, ge=1, le=399)
    amplitude: int = Field(default=100, ge=0, le=200, description="100 = unity, ~0.5 dB per unit below")
    pitch: int = Field(default=0, ge=-12, le=12, description="semitones")
    pan: int = Field(default=0, ge=-16, le=16)
    attack: int = Field(default=0, ge=0, le=255)
    release: int = Field(default=255, ge=0, le=255, description="255 = play through; lower = decay from note-on in oneshot")
    time_mode: Literal["off", "bpm", "bar", "reverse"] = "off"
    choke: bool = Field(default=False, description="member of the single shared mute group")
    play_mode: Literal["oneshot", "key", "legato"] = "oneshot"
    root_note: int | None = Field(default=None, ge=0, le=127, description="None = the pad's own MIDI note (native pitch when that note plays)")
    midi_channel: int = Field(default=0, ge=0, le=16, description="0 = the device's channel setting")

    @property
    def note(self) -> int:
        return pad_note(self.group, self.pad)

    @property
    def root(self) -> int:
        return self.note if self.root_note is None else self.root_note


NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
FLATS = {"DB": "C#", "EB": "D#", "GB": "F#", "AB": "G#", "BB": "A#"}


def note_number(name: str) -> int:
    """MIDI number of a note name such as "E3", "Bb2", "F#4" (C4 = 60)."""
    m = re.fullmatch(r"\s*([A-Ga-g])([#b]?)(-?\d+)\s*", str(name))
    if not m:
        raise ValueError(f"{name!r} is not a note name like E3 or Bb2")
    letter = (m.group(1).upper() + ("#" if m.group(2) == "#" else "")).upper()
    if m.group(2) == "b":
        letter = FLATS[(m.group(1).upper() + "B")]
    return NOTE_NAMES.index(letter) + 12 * (int(m.group(3)) + 1)


class NoteEvent(BaseModel):
    """One hit. Pitch, three ways: `note` (the raw byte, relative to the pad's root), `semitones` (offset from the pad's
    native pitch), or `concert` (a note name the sound should actually sound at, resolved through the library's measured
    pitch of the sample). Leaving all three out plays the sample at its native pitch."""
    pad: PadLabel
    step: float | None = Field(default=None, ge=0, description="position in 16th steps from the pattern start (24 ticks each); fractions allowed")
    tick: int | None = Field(default=None, ge=0, description="position in ticks (96 per beat); alternative to step")
    note: int | None = Field(default=None, ge=0, le=127, description="raw note byte: the pad's root = native pitch; other values repitch")
    semitones: int | None = Field(default=None, ge=-60, le=60, description="offset from the pad's native pitch; alternative to note")
    concert: str | None = Field(default=None, description='note name the sound should sound at, e.g. "E3" (needs the sample pitch from the library)')
    velocity: int = Field(default=100, ge=1, le=127)
    duration: int = Field(default=24, ge=1, le=BAR_TICKS, description="ticks; audible only in key/legato play modes")

    def tick_value(self) -> int:
        if self.tick is not None:
            return int(self.tick)
        if self.step is not None:
            return int(round(self.step * STEP_TICKS))
        raise ValueError("a note event needs step or tick")


class LanePoint(BaseModel):
    step: float | None = Field(default=None, ge=0)
    tick: int | None = Field(default=None, ge=0)
    value: float = Field(ge=0.0, le=1.0, description="0..1 of the fader's range")

    def tick_value(self) -> int:
        if self.tick is not None:
            return int(self.tick)
        if self.step is not None:
            return int(round(self.step * STEP_TICKS))
        raise ValueError("a lane point needs step or tick")


class Lane(BaseModel):
    """A group-fader automation lane; values latch until the next point and slew over tens of milliseconds."""
    parameter: FaderParameter
    points: list[LanePoint]


class PatternSpec(BaseModel):
    group: Group
    number: int = Field(default=1, ge=1, le=99)
    bars: int = Field(default=1, ge=1, le=99)
    events: list[NoteEvent] = []
    lanes: list[Lane] = []

    @property
    def member(self) -> str:
        return f"patterns/{self.group.lower()}{self.number:02d}"

    @property
    def id(self) -> str:
        return f"{self.group}{self.number:02d}"


class SceneSpec(BaseModel):
    """Which pattern each group plays; groups left out keep that scene's current reference (or scene 1's, or an empty pattern)."""
    patterns: dict[Group, int] = Field(default_factory=dict, description="group -> pattern number")
    time_signature: list[int] = Field(default=[4, 4], min_length=2, max_length=2, description="left out of `scene`, scene 1 keeps its own")


class SidechainSource(BaseModel):
    group: Group
    pad: PadLabel


class FxSpec(BaseModel):
    type: Literal["off", "delay", "reverb", "distortion", "chorus", "filter", "compressor"] = "off"
    x: float | None = Field(default=None, ge=0, le=1, description="knob X: delay length, reverb length, drive, modulation, cutoff, drive")
    y: float | None = Field(default=None, ge=0, le=1, description="knob Y: feedback, color, color, feedback, resonance, speed")
    output_compressor_drive: float | None = Field(default=None, ge=0, le=1)
    output_compressor_speed: float | None = Field(default=None, ge=0, le=1)
    sidechain_sources: list[SidechainSource] = Field(default=[], description="pads whose hits duck the destination groups (note-triggered sidechain)")
    sidechain_destinations: list[Group] = Field(default=[], description="groups that get ducked")
    sidechain_length: float | None = Field(default=None, ge=0, le=1, description="duck length (SHIFT+FX knob X)")
    sidechain_shape: float | None = Field(default=None, ge=0, le=1, description="duck shape (SHIFT+FX knob Y)")
    clear_sidechain: bool = Field(default=False, description="write an empty routing (no source pads, no ducked groups): without this or explicit sources/destinations the slot's current routing survives a write, so a pad reused on a former source pad keeps ducking")


class FaderBase(BaseModel):
    group: Group
    parameter: FaderParameter
    value: float = Field(ge=0, le=1)


class ProjectSpec(BaseModel):
    """Everything write_project can change in a slot. Unmentioned members, pads and patterns are preserved."""
    bpm: float | None = Field(default=None, ge=40, le=399)
    pads: list[PadSpec] = []
    patterns: list[PatternSpec] = []
    scene: SceneSpec | None = Field(default=None, description="point scene 1 at these patterns for the groups named; every other scene, the song and the cursor stay. With neither `scene` nor `scenes` the scenes stay as they are, also when patterns are written (a slot without any scene gets scene 1 from them)")
    scenes: list[SceneSpec] = Field(default=[], description="scenes 1..N in order (an arrangement); REPLACES the whole scene list, so scenes beyond N are removed; overrides `scene`")
    song: list[int] = Field(default=[], description="song order as 1-based scene numbers, played by the device's own song mode (left out, it stays; [1] when `scenes` is given)")
    current_scene: int | None = Field(default=None, ge=1, le=99, description="the scene cursor: the scene an external MIDI START plays (left out, it stays; 1 when `scenes` is given)")
    fader_bases: list[FaderBase] = Field(default=[], description="group fader base positions and assignment (settings member)")
    fx: FxSpec | None = None


# ----------------------------------------------------------------------------- archive decoding

def decode_pad(record: bytes) -> dict[str, Any]:
    return {"slot": struct.unpack_from("<H", record, 1)[0], "midi_channel": record[3],
            "trim_start": struct.unpack_from("<I", record, 4)[0], "trim_end": struct.unpack_from("<I", record, 8)[0],
            "sample_bpm": round(struct.unpack_from("<f", record, 12)[0], 2), "amplitude": record[16],
            "pitch": struct.unpack_from("<b", record, 17)[0], "pan": struct.unpack_from("<b", record, 18)[0],
            "attack": record[19], "release": record[20], "time_mode": TIME_MODES[record[21]] if record[21] < 4 else record[21],
            "choke": bool(record[22]), "play_mode": PLAY_MODES[record[23]] if record[23] < 3 else record[23],
            "root_note": record[24], "record_bytes": len(record)}


def decode_pattern(payload: bytes) -> dict[str, Any]:
    bars, count = payload[1], payload[2]
    events, lanes = [], {}
    for i in range(count):
        r = payload[4 + i * 8: 12 + i * 8]
        if len(r) < 8:
            break
        tick = r[0] | (r[1] << 8)
        if r[2] == 1 and r[4] == 0 and r[3] < 12:      # automation record
            lanes.setdefault(FADER_PARAMETERS[r[3]], []).append({"tick": tick, "step": round(tick / STEP_TICKS, 3),
                                                                  "value": round((r[5] | (r[6] << 8)) / 32767, 4)})
        else:
            number = r[2] // 8 + 1
            events.append({"tick": tick, "step": round(tick / STEP_TICKS, 3), "pad": label_for_member(number) if 1 <= number <= 12 else r[2],
                           "note": r[3], "velocity": r[4], "duration": r[5] | (r[6] << 8), "flag": r[7]})
    return {"bars": bars, "records": count, "events": events, "lanes": lanes}


def _fader_bases(settings: bytes) -> dict[str, dict[str, float]]:
    """The fader base values that were set, by group and parameter: 4 x 12 floats from byte 24; -1 is one nobody has touched."""
    values = struct.unpack_from("<48f", settings, 24)
    rows = {g: {p: round(v, 3) for p, v in zip(FADER_PARAMETERS, values[i * 12: (i + 1) * 12]) if 0.0 <= v <= 1.0} for i, g in enumerate("ABCD")}
    return {g: row for g, row in rows.items() if row}


def _sidechain(fx: bytes) -> dict[str, Any]:
    """The sidechain of an fx_settings member: which pads duck which groups. One word per group from byte 152: a bit for each source
    pad (bit 0 is p01), and the highest bit when the group is ducked."""
    words = dict(zip("ABCD", struct.unpack_from("<4H", fx, 152)))
    length, shape = struct.unpack_from("<2f", fx, 144)
    return {"sources": [f"{g}:{label}" for g, w in words.items() for label in PAD_LABELS if w >> (pad_member_number(label) - 1) & 1],
            "destinations": [g for g, w in words.items() if w & 0x8000], "length": round(length, 3), "shape": round(shape, 3)}


def describe(tar: bytes) -> dict[str, Any]:
    """Everything the bridge can read in a project archive: assigned pads by label, decoded patterns, scenes, song, cursor, BPM,
    fader assignment and base values, the effect, the output compressor and the sidechain."""
    members = list(iter_members(tar))
    files = member_payloads(tar)
    pads = {}
    for name, p in files.items():
        if name.startswith("pads/") and len(p) >= 26:
            d = decode_pad(p)
            if d["slot"]:
                group = name.split("/")[1].upper()
                number = int(name[-2:])
                label = label_for_member(number)
                d.update({"note": pad_note(group, label), "member": name})
                pads[f"{group}:{label}"] = d
    patterns = {n[9:].upper(): decode_pattern(p) for n, p in files.items() if n.startswith("patterns/") and len(p) >= 4}
    out: dict[str, Any] = {"bytes": len(tar), "members": len(members), "pads": pads, "patterns": patterns,
                           "has_settings": "settings" in files, "has_fx_settings": "fx_settings" in files}
    if "settings" in files and len(files["settings"]) >= 220:
        st = files["settings"]
        out["bpm"] = round(struct.unpack_from("<f", st, 4)[0], 2)
        out["fader_assignment"] = {g: FADER_PARAMETERS[st[216 + i]] if st[216 + i] < 12 else st[216 + i] for i, g in enumerate("ABCD")}
        out["fader_bases"] = _fader_bases(st)
    if "fx_settings" in files and len(files["fx_settings"]) >= 12:
        fx = files["fx_settings"]
        out["fx"] = {"type": FX_TYPES[fx[4]] if fx[4] < 7 else fx[4]}
        if 1 <= fx[4] <= 6 and len(fx) >= 100:
            out["fx"]["x"] = round(struct.unpack_from("<f", fx, 12 + (fx[4] - 1) * 4)[0], 3)
            out["fx"]["y"] = round(struct.unpack_from("<f", fx, 76 + (fx[4] - 1) * 4)[0], 3)
        if len(fx) >= 144:
            drive, speed = struct.unpack_from("<2f", fx, 136)
            out["output_compressor"] = {"drive": round(drive, 3), "speed": round(speed, 3)}
        if len(fx) >= 160:
            out["sidechain"] = _sidechain(fx)
    if "scenes" in files and len(files["scenes"]) == 712:
        sc = files["scenes"]
        cursor = sc[7 + 99 * 6 + 3]
        scenes = []
        for i in range(99):
            chunk = sc[7 + i * 6: 13 + i * 6]
            if any(chunk[:4]):
                scenes.append({"scene": i + 1, "patterns": {g: chunk[j] for j, g in enumerate("ABCD")}, "time_signature": [chunk[4], chunk[5]]})
        out["scenes"] = scenes
        out["scene_cursor"] = cursor
        out["song"] = list(sc[7 + 99 * 6 + 12: 7 + 99 * 6 + 12 + sc[7 + 99 * 6 + 11]])
    return out


DETAIL_RECORDS = 1200          # events and lane points one answer may carry: about 130,000 characters


def _pad_summary(pad: dict[str, Any], sound: dict[str, Any]) -> dict[str, Any]:
    """A pad's slot, the sound's name when it is known, and what differs from the defaults of PadSpec. The trim is left out when
    it is the whole sample, which takes the sample's length to know."""
    out = {"slot": pad["slot"], **({"name": sound["name"]} if sound.get("name") else {})}
    if pad["trim_start"] or pad["trim_end"] != sound.get("frames"):
        out.update(trim_start=pad["trim_start"], trim_end=pad["trim_end"])
    fields = ("sample_bpm", "amplitude", "pitch", "pan", "attack", "release", "time_mode", "choke", "play_mode", "midi_channel")
    out.update({k: pad[k] for k in fields if pad[k] != PadSpec.model_fields[k].default})
    if pad["root_note"] != pad["note"]:
        out["root_note"] = pad["root_note"]
    return out


def summary(desc: dict[str, Any], sounds: dict[int, dict[str, Any]], patterns: list[str] | None = None, pads: str | None = None) -> dict[str, Any]:
    """A describe() view small enough to read: pads by _pad_summary, patterns as their number of events and of points per lane. The
    patterns named and the pads of group `pads` come whole. `sounds` has the name and frames of the sound slots that are known."""
    wanted = [str(p).strip().upper() for p in patterns or []]
    unknown = [p for p in wanted if p not in desc["patterns"]]
    if unknown:
        raise ValueError(f"the project has no pattern {', '.join(unknown)}; it has {', '.join(sorted(desc['patterns'])) or 'none'}")
    records = sum(desc["patterns"][p]["records"] for p in set(wanted))
    if records > DETAIL_RECORDS:
        raise ValueError(f"these patterns hold {records} events and lane points, and one answer carries {DETAIL_RECORDS}: ask for fewer patterns at a time")
    out = {k: v for k, v in desc.items() if k not in ("pads", "patterns", "members", "has_settings", "has_fx_settings")}
    out["pads"] = {}
    for key, pad in desc["pads"].items():
        sound = sounds.get(pad["slot"], {})
        out["pads"][key] = {"name": sound.get("name"), **pad} if key[0] == pads else _pad_summary(pad, sound)
    out["patterns"] = {pid: p if pid in wanted else {"bars": p["bars"], "events": len(p["events"]),
                                                     **({"lanes": {name: len(points) for name, points in p["lanes"].items()}} if p["lanes"] else {})}
                       for pid, p in sorted(desc["patterns"].items())}
    return out


def scene_refs(tar: bytes, scene: int = 1) -> dict[str, int]:
    """Scene `scene` (1-based) group references from an archive's scenes member, {} when absent or undefined."""
    files = member_payloads(tar)
    if "scenes" in files and len(files["scenes"]) == 712:
        chunk = files["scenes"][7 + (scene - 1) * 6: 11 + (scene - 1) * 6]
        if any(chunk):
            return {g: chunk[i] for i, g in enumerate("ABCD")}
    return {}


def scene_one(tar: bytes) -> dict[str, int]:
    return scene_refs(tar, 1)


def is_whole(tar: bytes) -> bool:
    """False for an archive that was cut short: a whole one ends with 1024 zero bytes after its last member."""
    end = 0
    for _name, start, size, _type in iter_members(tar):
        end = start + size + tar_padding(size)
    return len(tar) - end >= 1024 and not any(tar[end:])


# The device unpacks an archive into the slot: it writes the members the archive has and keeps those it lacks (measured
# 2026-12-24: 10,752 B written over 61,952 B read back at 58,880 B, with the patterns the archive did not hold still there).

def _members(tar: bytes) -> dict[str, bytes | None]:
    """Every member's payload by name; None for a directory."""
    return {name: None if kind == "5" else tar[start: start + size] for name, start, size, kind in iter_members(tar)}


def holds(slot: bytes, wanted: bytes) -> tuple[bool, list[str]]:
    """Whether a slot that reads back as `slot` holds everything the archive `wanted` holds, each member with the same bytes, and
    the names of the members the slot has beyond those. A read-back that is not a whole archive holds nothing for certain."""
    if slot == wanted:
        return True, []
    try:
        if not is_whole(slot):
            return False, []
        have, want = _members(slot), _members(wanted)
    except ValueError:              # a header that cannot be read
        return False, []
    return all(name in have and have[name] == payload for name, payload in want.items()), [name for name in have if name not in want]


def unpacked(slot: bytes, sent: bytes) -> bytes:
    """What the slot holds after the device has unpacked the archive `sent` into it."""
    have, new = _members(slot), _members(sent)
    if set(have) <= set(new):
        return sent
    return build_archive([{"name": name, "type": "5"} if payload is None else {"name": name, "payload": payload} for name, payload in {**have, **new}.items()])


def scene_patterns(tar: bytes) -> set[str]:
    """The pattern members that the archive's scenes name, whether it has them or not."""
    sc, defined = _scenes_member(tar)
    return {f"patterns/{g}{ref:02d}" for n in defined for g, ref in zip("abcd", sc[_scene_at(n): _scene_at(n) + 4]) if ref}


def _scene_at(number: int) -> int:
    """Where the six bytes of a scene (four pattern references, time signature) start in the scenes member."""
    return SCENE_HEADER_SIZE + (number - 1) * SCENE_CHUNK_SIZE


def _scenes_member(tar: bytes) -> tuple[bytes, list[int]]:
    """The scenes member and the numbers of its defined scenes, (b"", []) when there is none."""
    sc = member_payloads(tar).get("scenes", b"")
    if len(sc) != SCENES_SIZE:
        return b"", []
    return sc, [n for n in range(1, 100) if any(sc[_scene_at(n): _scene_at(n) + 4])]


def scenes_from_base(tar: bytes) -> tuple[list["SceneSpec"], list[int]]:
    """Every defined scene of an archive as SceneSpecs, plus its song order, for whoever writes the scene list anew. A list
    cannot say that a scene between two others is undefined, so an archive with such a gap is refused."""
    sc, defined = _scenes_member(tar)
    gap = sorted(set(range(1, max(defined, default=0))) - set(defined))
    if gap:
        raise ValueError(f"scene {', '.join(map(str, gap))} is not defined but scene {defined[-1]} is: the scene list cannot be rewritten without "
                         "losing or renumbering the scenes after the gap")
    chunks = [sc[_scene_at(n): _scene_at(n + 1)] for n in defined]
    scenes = [SceneSpec(patterns={g: c[j] for j, g in enumerate("ABCD") if c[j]}, time_signature=[c[4] or 4, c[5] or 4]) for c in chunks]
    return scenes, [int(b) for b in _song(sc) if b]


def _song(sc: bytes) -> bytes:
    return sc[SONG_ENTRIES_OFFSET: SONG_ENTRIES_OFFSET + sc[SONG_LENGTH_OFFSET]] if sc else b""


def scene_cursor(tar: bytes) -> int | None:
    """The cursor byte of the scenes member, None when there is none."""
    sc, _defined = _scenes_member(tar)
    return sc[SCENE_CURSOR_OFFSET] if sc else None


def need_scene(tar: bytes, scene: int) -> None:
    """Raises when the archive does not define the scene."""
    _sc, defined = _scenes_member(tar)
    if scene not in defined:
        raise ValueError(f"there is no scene {scene} (defined: {', '.join(map(str, defined)) or 'none'})")


def with_cursor(tar: bytes, scene: int) -> bytes:
    """The archive with the scene cursor on `scene`, every other byte as it is."""
    out = bytearray(_scenes_member(tar)[0])
    out[SCENE_CURSOR_OFFSET] = scene
    return patch_member_in_place(tar, "scenes", bytes(out))


def time_signature_note(desc: dict[str, Any], numbers) -> str | None:
    """One sentence when any of these scenes of a describe() view is not in 4/4, which is all the bridge calculates with."""
    odd = [f"scene {s['scene']} ({s['time_signature'][0]}/{s['time_signature'][1]})" for s in desc.get("scenes", [])
           if s["scene"] in set(numbers) and s["time_signature"] != [4, 4]]
    return f"not in 4/4: {', '.join(odd)}; bar lengths, the grading and the clock count assume 4/4 and may be wrong there" if odd else None


def changes(base: bytes, new: bytes) -> dict[str, Any]:
    """What writing the archive `new` does to a slot that holds `base`, from comparing what the slot holds before and after the device
    has unpacked it; only what differs is listed."""
    before, after = describe(base), describe(unpacked(base, new))
    out: dict[str, Any] = {}

    def differs(key: str, a: Any, b: Any) -> None:
        if a != b:
            out[key] = {"before": a, "after": b}

    written = [k for k, pad in after["pads"].items() if pad != before["pads"].get(k)]
    cleared = [k for k in before["pads"] if k not in after["pads"]]
    patterns = [{"pattern": k, "events": len(p["events"]), "change": "replaced" if k in before["patterns"] else "new"}
                for k, p in sorted(after["patterns"].items()) if p != before["patterns"].get(k)]
    out.update({k: v for k, v in (("pads", written), ("pads_cleared", cleared), ("patterns", patterns)) if v})
    old, now = ({s["scene"]: s for s in d.get("scenes", [])} for d in (before, after))
    changed = [n for n in now if n in old and now[n] != old[n]]
    added = [n for n in now if n not in old]
    out["scenes"] = {"before": len(old), "after": len(now), **{k: v for k, v in (("changed", changed), ("added", added), ("removed", [n for n in old if n not in now])) if v}}
    differs("song", before.get("song"), after.get("song"))
    differs("scene_cursor", before.get("scene_cursor"), after.get("scene_cursor"))
    differs("bpm", before.get("bpm"), after.get("bpm"))
    differs("fader_assignment", before.get("fader_assignment"), after.get("fader_assignment"))
    differs("fader_bases", before.get("fader_bases") or {}, after.get("fader_bases") or {})
    for key in ("fx", "output_compressor", "sidechain"):
        differs(key, before.get(key), after.get(key))
    note = time_signature_note(after, changed + added)
    if note:
        out["time_signature"] = note
    return out


def find_settings_template(backup_root: str) -> bytes | None:
    """A genuine device-written settings member from the newest backup that has one (never fabricate one)."""
    candidates = sorted(glob.glob(os.path.join(backup_root, "*", "projects", "P*.tar")) + glob.glob(os.path.join(backup_root, "checkpoints", "*.tar")),
                        key=os.path.getmtime, reverse=True)
    for path in candidates:
        try:
            files = member_payloads(open(path, "rb").read())
        except Exception:
            continue
        st = files.get("settings")
        if st is not None and len(st) in (222, 224):
            return st
    return None


# ----------------------------------------------------------------------------- compiling

def to_document(spec: ProjectSpec, base: bytes, frames_by_slot: dict[int, int], settings_template: bytes | None = None,
                pitch_by_slot: dict[int, float] | None = None) -> dict[str, Any]:
    """Lower a ProjectSpec onto the slot's current archive as an epsysex ep.project.v1 document. The document has a scene
    list only when the spec has one or the slot has no scene yet; else the scenes member is patched in the bytes the spec
    names (rawMembers), or left out of the document when it names none.

    `pitch_by_slot` gives each sample's native sounding pitch as a MIDI number (from the library) for `concert` events."""
    files = member_payloads(base)
    roots: dict[tuple[str, str], int] = {}
    slots: dict[tuple[str, str], int] = {}
    for name, p in files.items():
        if name.startswith("pads/") and len(p) >= 26:
            group, number = name.split("/")[1].upper(), int(name[-2:])
            roots[(group, label_for_member(number))] = p[24]
            slots[(group, label_for_member(number))] = struct.unpack_from("<H", p, 1)[0]
    doc: dict[str, Any] = {"schema": "ep.project.v1", "product": "ep133"}

    pads = []
    for pad in spec.pads:
        roots[(pad.group, pad.pad)] = pad.root
        slots[(pad.group, pad.pad)] = pad.slot
        trim_end = pad.trim_end
        if pad.slot and pad.slot in frames_by_slot:
            # trim_end is a LENGTH from trim_start and start + length may not exceed the sample: the device silently resets
            # such a pad to the whole sample and the readback then differs (measured 2026-10-17)
            frames = frames_by_slot[pad.slot]
            if pad.trim_start >= frames:
                raise ValueError(f"pad {pad.group} {pad.pad}: trim_start {pad.trim_start} is at or beyond the end of slot {pad.slot} ({frames} frames)")
            if trim_end is None:
                trim_end = frames - pad.trim_start          # the rest of the sample, not the whole sample
            elif pad.trim_start + trim_end > frames:
                raise ValueError(f"pad {pad.group} {pad.pad}: trim_start {pad.trim_start} + trim_end {trim_end} exceeds slot {pad.slot}'s {frames} frames (trim_end is a length)")
        elif pad.slot and trim_end is None:
            raise ValueError(f"slot {pad.slot} has no known length; pass trim_end or let the device layer look the slot up")
        pads.append({"group": pad.group, "pad": pad_member_number(pad.pad), "slot": pad.slot, "trimStart": pad.trim_start,
                     "trimEnd": trim_end or 0, "sampleBpm": pad.sample_bpm, "amplitude": pad.amplitude, "pitch": pad.pitch,
                     "pan": pad.pan, "attack": pad.attack, "release": pad.release, "timeMode": TIME_MODES.index(pad.time_mode),
                     "chokeGroup": 1 if pad.choke else 0, "playMode": PLAY_MODES.index(pad.play_mode), "rootNote": pad.root,
                     "midiChannel": pad.midi_channel})
    if pads:
        doc["pads"] = pads

    patterns = []
    for pat in spec.patterns:
        events = []
        for ev in pat.events:
            tick = ev.tick_value()
            if tick >= pat.bars * BAR_TICKS:
                raise ValueError(f"event at tick {tick} is beyond the {pat.bars}-bar pattern {pat.id}")
            root = roots.get((pat.group, ev.pad), pad_note(pat.group, ev.pad))
            if ev.note is not None:
                note = ev.note
            elif ev.semitones is not None:
                note = root + ev.semitones
            elif ev.concert is not None:
                slot = slots.get((pat.group, ev.pad))
                native = (pitch_by_slot or {}).get(slot) if slot else None
                if native is None:
                    raise ValueError(f"event on {pat.group} {ev.pad!r} asks for concert pitch {ev.concert} but the library has no pitch for slot {slot}; "
                                     "use semitones or note, or index the slot (sync_library)")
                note = root + int(round(note_number(ev.concert) - native))
            else:
                note = root
            if not 0 <= note <= 127:
                raise ValueError(f"event on {pat.group} {ev.pad!r} resolves to note {note}, outside 0..127")
            events.append({"tick": tick, "pad": pad_member_number(ev.pad), "note": note, "velocity": ev.velocity, "duration": ev.duration})
        automation = []
        for lane in pat.lanes:
            for pt in lane.points:
                automation.append({"tick": pt.tick_value(), "parameterID": FADER_PARAMETERS.index(lane.parameter),
                                   "value": int(round(pt.value * 32767))})
        entry: dict[str, Any] = {"id": pat.id, "bars": pat.bars, "events": events}
        if automation:
            entry["automation"] = automation
        patterns.append(entry)

    authored = {p["id"] for p in patterns}

    def add_missing(refs: dict[str, int]) -> None:
        """A scene has to name a pattern of every group that exists: a silent group gets an empty pattern member."""
        for g, n in refs.items():
            if f"patterns/{g.lower()}{n:02d}" not in files and f"{g}{n:02d}" not in authored:
                patterns.append({"id": f"{g}{n:02d}", "bars": 1, "events": []})
                authored.add(f"{g}{n:02d}")

    member, defined = _scenes_member(base)
    scene_list = list(spec.scenes)
    if not scene_list and not defined:                  # the slot's first scene
        if spec.scene is not None:
            scene_list = [spec.scene]
        elif spec.patterns:
            scene_list = [SceneSpec(patterns={p.group: p.number for p in spec.patterns})]
        elif spec.song or spec.current_scene is not None:
            raise ValueError("song or current_scene alone needs a project that already has scenes")
    if scene_list:
        chunks = []
        fallback = scene_one(base)
        for index, scene in enumerate(scene_list, start=1):
            current = scene_refs(base, index) or fallback
            refs = {g: scene.patterns.get(g) or current.get(g) or 1 for g in "ABCD"}
            add_missing(refs)
            chunks.append({"groupPatterns": [refs[g] for g in "ABCD"], "timeSignature": list(scene.time_signature)})
        song = [int(s) for s in spec.song] or [1]
        if any(s < 1 or s > len(chunks) for s in song):
            raise ValueError(f"song {song} references a scene outside 1..{len(chunks)}")
        cursor = spec.current_scene if spec.current_scene is not None else 1
        if cursor > len(chunks):
            raise ValueError(f"current_scene {cursor} is outside the {len(chunks)} scenes written")
        doc["scenes"] = chunks
        doc["song"] = song
        doc["currentScene"] = cursor
    elif spec.scene is not None or spec.song or spec.current_scene is not None:
        patched = bytearray(member)
        if spec.scene is not None:
            current = scene_refs(base, 1)
            refs = {g: spec.scene.patterns.get(g) or current.get(g) or 1 for g in "ABCD"}
            add_missing(refs)
            patched[_scene_at(1): _scene_at(1) + 4] = bytes(refs.values())
            if "time_signature" in spec.scene.model_fields_set:
                if not all(1 <= v <= 255 for v in spec.scene.time_signature):
                    raise ValueError(f"time_signature {spec.scene.time_signature} is outside 1..255")
                patched[_scene_at(1) + 4: _scene_at(2)] = bytes(spec.scene.time_signature)
            defined = sorted({1, *defined})
        for what, numbers in (("song", spec.song), ("current_scene", [spec.current_scene] if spec.current_scene is not None else [])):
            unknown = [n for n in numbers if n not in defined]
            if unknown:
                raise ValueError(f"{what} names scene {unknown[0]}, which is not one of the project's scenes ({', '.join(map(str, defined))})")
        if spec.song:
            if len(spec.song) > SCENES_SIZE - SONG_ENTRIES_OFFSET:
                raise ValueError(f"a song has at most {SCENES_SIZE - SONG_ENTRIES_OFFSET} positions, not {len(spec.song)}")
            patched[SONG_LENGTH_OFFSET] = len(spec.song)
            patched[SONG_ENTRIES_OFFSET:] = bytes(spec.song).ljust(SCENES_SIZE - SONG_ENTRIES_OFFSET, b"\0")
        if spec.current_scene is not None:
            patched[SCENE_CURSOR_OFFSET] = spec.current_scene
        doc["rawMembers"] = [{"name": "scenes", "base64": base64.b64encode(patched).decode("ascii")}]
    if patterns:
        doc["patterns"] = patterns

    if spec.bpm is not None or spec.fader_bases:
        settings: dict[str, Any] = {}
        if spec.bpm is not None:
            settings["bpm"] = spec.bpm
        if spec.fader_bases:
            settings["groupFaders"] = [{"group": fb.group, "parameter": FADER_PARAMETERS.index(fb.parameter), "baseValue": fb.value} for fb in spec.fader_bases]
        if "settings" not in files:
            if settings_template is None:
                raise ValueError("this slot has no settings member and no device-written template was found in the backups; "
                                 "take a backup of a project that has one first (never fabricate settings: ERR CLOCK 43)")
            settings["templateBase64"] = base64.b64encode(settings_template).decode("ascii")
        doc["settings"] = settings

    if spec.fx is not None:
        fx: dict[str, Any] = {"type": spec.fx.type}
        params = {k: v for k, v in (("x", spec.fx.x), ("y", spec.fx.y)) if v is not None}
        if params:
            if spec.fx.type == "off":
                raise ValueError("fx x/y need a non-off fx type")
            fx["parameters"] = params
        comp = {k: v for k, v in (("drive", spec.fx.output_compressor_drive), ("speed", spec.fx.output_compressor_speed)) if v is not None}
        if comp:
            fx["outputCompressor"] = comp
        if spec.fx.sidechain_sources or spec.fx.sidechain_destinations or spec.fx.clear_sidechain:
            routing: dict[str, dict[str, Any]] = {g: {"sourcePads": [], "destination": False} for g in "ABCD"}   # unnamed groups are cleared
            for src in spec.fx.sidechain_sources:
                routing.setdefault(src.group, {}).setdefault("sourcePads", []).append(pad_member_number(src.pad))
            for g in spec.fx.sidechain_destinations:
                routing.setdefault(g, {})["destination"] = True
            side: dict[str, Any] = {"routing": routing}
            if spec.fx.sidechain_length is not None:
                side["length"] = spec.fx.sidechain_length
            if spec.fx.sidechain_shape is not None:
                side["shape"] = spec.fx.sidechain_shape
            fx["sidechain"] = side
        doc["fxSettings"] = fx
    return doc


def compile_spec(spec: ProjectSpec, base: bytes, frames_by_slot: dict[int, int], settings_template: bytes | None = None,
                 pitch_by_slot: dict[int, float] | None = None) -> tuple[bytes, dict[str, Any], dict[str, Any]]:
    """The archive a spec makes of the slot's current one, the document in between, and what changes in the slot."""
    if not is_whole(base):
        raise ValueError("the slot holds only a part of a project archive (a write to it was cut short), and building on that would lose the rest: "
                         "put a whole one back first (restore_checkpoint)")
    doc = to_document(spec, base, frames_by_slot, settings_template, pitch_by_slot=pitch_by_slot)
    tar = compile_project(doc, base_archive=base)
    return tar, doc, changes(base, tar)


def concert_slots(spec: ProjectSpec) -> bool:
    return any(ev.concert is not None for pat in spec.patterns for ev in pat.events)


def referenced_slots(spec: ProjectSpec) -> set[int]:
    return {p.slot for p in spec.pads if p.slot}


def expected_events(spec_or_desc: dict[str, Any], bpm: float, bars_window: int) -> list[dict[str, Any]]:
    """Note events of the patterns of the scene under the view's cursor, repeated through `bars_window` bars, with their nominal times at `bpm`
    (from a describe() view)."""
    desc = spec_or_desc
    refs = next((s["patterns"] for s in desc.get("scenes", []) if s["scene"] == desc.get("scene_cursor", 1)), None)
    if refs is None:
        return []
    out = []
    tick_s = 60.0 / (bpm * PPQN)
    for g, n in refs.items():
        pat = desc.get("patterns", {}).get(f"{g}{n:02d}")
        if not pat or not pat["events"]:
            continue
        length = pat["bars"] * BAR_TICKS
        reps = (bars_window * BAR_TICKS + length - 1) // length
        for rep in range(reps):
            for ev in pat["events"]:
                tick = ev["tick"] + rep * length
                if tick < bars_window * BAR_TICKS:
                    out.append({"group": g, "pad": ev["pad"], "note": ev["note"], "velocity": ev["velocity"], "tick": tick, "time_s": tick * tick_s})
    return sorted(out, key=lambda e: (e["tick"], e["note"]))
