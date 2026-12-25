"""An EP-133 made of software: the device's state and the rules it was seen to follow, behind the same client class the
bridge uses for the real one. Nothing here opens a MIDI port or an audio stream, waits for real time, or reads a file.

`VirtualEP133` holds nine project archives, the sound slots, the active project and the log of operations, and takes the
faults a test asks for. `VirtualEP133.client_class()` gives the class that stands in for epsysex's FileClient. All seed
data is synthetic: archives come from epsysex's own compiler, sounds are short tones and noise bursts.

The rules, and where each one was observed (S = docs/spike-results.md, FC = epsysex/fileclient.py, EC = epsysex/compile.py,
J = docs/spike/*.json, the raw results behind S). ASSUMED marks what nobody has measured: check it on the device before
relying on it.

 rule                                                        | citation
 ------------------------------------------------------------+---------------------------------------------------------------
 1  a project write replaces the slot's files with the       | measured on the device 2026-12-24, thirteen writes, see the
    archive's, each byte for byte. Only the active project   | tables below and S, "Addendum 2026-12-24"; S "Writes" row 5
    has more: a file for each of its 48 pads, also for those |
    the archive lacks                                        |
 1b making a project active writes out its 48 pad files: the | measured 2026-12-24: slots of 6 and of 8 files read back with
    slot reads back with a file for every pad                | 53 and 55 right after they were selected
 1c an archive reads back with its members, directories too, | measured 2026-12-24: (pads/a/p10, settings, fx_settings) sent to
    in the byte order of their full names, whatever order    | a slot that was not active came back as (fx_settings, pads/a/p10,
    they were sent in: fx_settings, pads, pads/a, pads/a/p01 | settings), 7168 B both, every member the same (S, "Addendum
    ..., patterns, patterns/a01 ..., scenes, settings        | 2026-12-24, live controls and fine pitch", fact 8). All 436
                                                             | archives read from the device since October are in this order. The
                                                             | thirteen writes of rule 1 were of archives that had it already
 2  a sound's PCM reads back byte for byte as written        | S:99-100, S:124
 3  file id of project P = 3000 + (P - 1) * 1000; a sound's  | FC project_fid, sound_fid; ep133.py active_project;
    is its slot number; /sounds is 1000, /projects 2000      | J roundtrip.json active_before (4000 = project 2)
 4  reload_project makes the project active, with cycle by   | FC reload_project, _alternate_project_fid; S:114;
    way of the first other project in the /projects list     | J roundtrip.json (9 cycles through 3000)
 5  a project never activated reports no group and no pad;   | S:114; J roundtrip.json (null, null), then pattern-120.json
    after its first activation it reports group A and a pad  | (11200, 11206)
 6  an empty project is six directories, 4096 bytes          | S:22, S:97
 7  LIST gives node names ("600.pcm"), not display names;    | S:191-192, S:290; J upload_sounds.json nodeName
    only occupied sound slots are listed                     | FC list_sounds
 8  a fresh sound gets its sound.*, envelope.*, sample.* and | S:99, S:134; J upload_sounds.json (all 19 fields; the crc of
    crc fields from the device; crc is CRC-32 of the PCM     | both uploads is zlib.crc32 of their PCM)
 9  a name of 19 characters is rejected with status 1        | S:289-291; server.py, comment above NAME_LIMIT
    "invalid length" after the PCM has landed: the slot then |
    has audio and no name; 16 characters are accepted        |
 10 a pad whose trim start + length exceeds its sample is    | project.py to_document, comment "measured 2026-10-17";
    reset to the whole sample, so the archive reads back     | PadSpec.trim_end description
    differently; reaching the end exactly is accepted        |
 11 a defined scene with a zero pattern reference puts the   | EC:737-747 (compile_project, "isolated live on both devices",
    device into a debug loop until it is power-cycled        | err pattern 187); epsysex/products.py:26-32
 12 so does a scene that names a pattern the archive lacks   | EC:759-764 (err pattern 187)
 13 so does a pattern member whose first byte is not zero    | EC:59-61, EC:144 (err pattern 71)
 14 in the debug loop every FILE operation raises            | FC _session, _assert_not_looping, _request; sysex.py
    DebugFrameError, the writing ones before sending         | DebugFrameError, match_response
 15 a rejection raises StatusRejectionError(status, reason)  | FC _request; sysex.py StatusRejectionError
 16 one FILE session at a time: a second one waits for the   | FC _locked; epsysex/devicelock.py DeviceLock.acquire;
    device lock and then raises DeviceLockError              | S:125
 17 a small project write takes about 2 s, a small read 0.2 s| S:41-43 (only to keep checkpoint time stamps apart)
 ------------------------------------------------------------+---------------------------------------------------------------
 A1 names of 17 and 18 characters are rejected as well       | ASSUMED: only 16 (accepted) and 19 (rejected) were tried
 A2 after a rejected name the slot has the device's own      | ASSUMED: S:290 says only that the slot is nameless; the
    fields and none of the client's                          | client sends rate, channels, format and name in one write
 A3 replacing an occupied slot renews its metadata as for a  | ASSUMED: only fresh slots were looked at (S:134)
    fresh one, and sample.end counts frames in stereo too    |
 A4 reading, describing, auditioning or deleting an empty    | ASSUMED: status and wording are not recorded anywhere; the
    slot is rejected with status 1; "not found", and for     | delete wording is what FC _delete quotes for a delete that
    delete "failed to delete"                                | did nothing. Do not match on either in a test of the bridge
 A5 a write that breaks rule 11-13 is itself acknowledged,   | ASSUMED: FC _request says a loop can start after the request
    the archive is stored, and the next operation raises     | that triggered it; whether this one does was not noted
 A6 a power cycle ends the loop, and keeps projects, sounds  | ASSUMED: the recovery is documented (devicelock.py), what the
    and the active project                                   | device does with the bad archive afterwards is not
 A7 /projects lists the slots in ascending order             | ASSUMED from rule 4's one observation (project 9 cycled
                                                             | through project 1)
 A8 a pad record on an empty sound slot is stored as written | ASSUMED: not tried; the bridge refuses to write one
 A9 the flags of a node are the ones it was created with     | ASSUMED: created with 0x06 and 0x05 (S:114, S:124), the
                                                             | flags in a reply were not recorded
 A10 a pad file that an archive written to the active        | ASSUMED: the files were counted, not compared: they may as
    project lacks keeps the bytes the slot had               | well be reset, or written out from the device's memory
 A11 activation leaves the pad files that exist as they are  | ASSUMED: whether the device rewrites them was not looked at
 A12 the pad files it adds are those of an unassigned pad    | ASSUMED: the compiler's record of one (EC base_pad_payload). A
                                                             | slot that holds a part of an archive is left as it is
 A13 a write that is cut short leaves the first part of the  | ASSUMED: never seen; the worst case for the bridge. The device
    archive and nothing else in the slot                     | may as well keep the members that did not arrive
 A14 a write to the slot that was active is safe as soon as  | ASSUMED: whether the device needs time after a switch, or still
    the switch to another project has been read back         | writes to the slot it left, was not looked at
 ------------------------------------------------------------+---------------------------------------------------------------

Rule 1, as measured on 2026-12-24 (project 8, with project 9 or 8 active; "sparse" is an archive of 10,752 B):

 slot       | archive written          | slot before        | slot after                            | reads back as sent
 -----------+--------------------------+--------------------+---------------------------------------+-------------------
 not active | full, 57,856 B, 52 files | 62,976 B, 57 files | 57,856 B, 52 files                    | yes
 not active | sparse, 6 files          | 57,856 B, 52 files | 10,752 B, 6 files                     | yes
 not active | empty, 4,096 B, 0 files  | 10,752 B, 6 files  | 4,096 B, 0 files                      | yes
 not active | sparse, 6 files          | 4,096 B, 0 files   | 10,752 B, 6 files                     | yes
 active     | empty, 0 files           | 58,880 B, 53 files | 53,248 B, 48 files (pads, no pattern) | no
 active     | full, 52 files           | 53,248 B, 48 files | 57,856 B, 52 files                    | yes
 active     | sparse, 6 files          | 57,856 B, 52 files | 58,880 B, 53 files                    | no
 not active | empty, 0 files           | 58,880 B, 53 files | 4,096 B, 0 files                      | yes

The same day on project 8, the names of the files read back each time ("six" is one pad, patterns a01 a02 a03 b01 c01 d01 and, going
by its size, the scenes, 12,800 B; "four" the same without a02 and a03, 10,752 B):

   | slot       | archive written              | slot after                                                | reads back as sent
 --+------------+------------------------------+-----------------------------------------------------------+-------------------
 A | not active | six                          | 12,800 B; 60,928 B with 48 pads once it was selected      | yes
 B | active     | four                         | 58,880 B, 48 pads, patterns a01 b01 c01 d01               | no
 C | active     | six                          | 60,928 B, 48 pads, six patterns                           | no
 D | active     | the 58,880 B read back in B  | the same                                                  | yes
 E | not active | empty                        | 4,096 B, 0 files                                          | yes

Not simulated, because this device has no MIDI: CC 12 and 13 move the active effect's knobs, at every value, 0 too, and the device stores
the move in the project's fx_settings as value/127 (measured 2026-12-24, S, "live controls and fine pitch", facts 1 to 3). An external
MIDI START plays the scene under the scene cursor (measured on the device 2026-12-24: a project of three scenes written with the
cursor on 2, 3, 1 and 2 sent back the notes of 2, 3, 1 and 2). An observation of 2026-10-16 that it played scene 1 whatever the cursor said (S, "Which scene the Mac's START plays") no longer holds.
"""
from __future__ import annotations

import copy
import struct
import threading
import time
import zlib
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from epsysex.compile import SCENE_CHUNK_SIZE, SCENE_HEADER_SIZE, SCENES_SIZE, base_pad_payload, compile_project
from epsysex.devicelock import LOCK_PATH, DeviceLockError
from epsysex.fileclient import (PROJECTS_NODE_ID, SOUND_CREATE_FLAGS, SOUNDS_NODE_ID, FileClient, _validate_sample_metadata, group_root_fid,
                                project_fid, sound_fid)
from epsysex.sysex import EP133_PRODUCT, DebugFrameError, EPSysExError, StatusRejectionError
from epsysex.tar import BLOCK, build_archive, iter_members, member_payloads, tar_padding

NAME_ACCEPTED = 16                   # rule 9, A1
PROJECT_FLAGS = 0x06                 # rule 3, A9
WRITE_SECONDS, READ_SECONDS = 2.0, 0.2   # rule 17
RATE = 46875


# ----------------------------------------------------------------------------- synthetic material

def pcm16(x: np.ndarray) -> bytes:
    """Samples in [-1, 1], frames or frames x channels, as the device's interleaved 16-bit PCM."""
    return (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def tone(hz: float, seconds: float = 0.2, rate: int = RATE, decay: float | None = None, level: float = 0.6) -> np.ndarray:
    t = np.arange(int(round(seconds * rate))) / rate
    return level * np.sin(2 * np.pi * hz * t) * (np.exp(-t / decay) if decay else 1.0)


def noise(seconds: float = 0.2, rate: int = RATE, decay: float = 0.03, level: float = 0.8, seed: int = 1) -> np.ndarray:
    n = int(round(seconds * rate))
    return level * np.random.default_rng(seed).uniform(-1.0, 1.0, n) * np.exp(-np.arange(n) / (decay * rate))


def _blocks(tar: bytes) -> dict[str, bytes]:
    """Each member as it stands in the archive, header and padding included, by name; one that was cut short is left out."""
    ends = {name: (at - BLOCK, at + size + tar_padding(size)) for name, at, size, _typeflag in iter_members(tar)}
    return {name: tar[start: end] for name, (start, end) in ends.items() if end <= len(tar)}


def cut_short(tar: bytes) -> bool:
    end = max((at + size + tar_padding(size) for _name, at, size, _typeflag in iter_members(tar)), default=0)
    return len(tar) - end < 1024


def in_device_order(tar: bytes) -> bytes:
    """The archive as the device gives it back (rule 1c). A part of an archive is left as it is."""
    return tar if cut_short(tar) else b"".join(block for _name, block in sorted(_blocks(tar).items())) + b"\0" * 1024


EMPTY_PROJECT = build_archive([{"name": n, "type": "5"} for n in ("pads", "pads/a", "pads/b", "pads/c", "pads/d", "patterns")])   # rule 6


def make_project(scenes: int | list[list[int]] = 3, song: list[int] | None = None, pads: dict[tuple[str, int], dict[str, Any]] | None = None,
                 patterns: dict[str, dict[str, Any]] | None = None, bpm: float | None = 120.0, current_scene: int = 1, fx: bool = True) -> bytes:
    """A project archive from epsysex's compiler, in the device's order. `scenes` is a count (scene n plays pattern n in every group) or the
    pattern numbers of groups A-D per scene; `pads` maps (group, archive pad number 1-12) to epsysex pad fields; `patterns`
    maps an id such as "C02" to its bars, events and automation. A pattern a scene names and `patterns` does not is
    written with one hit, at a tick that tells the patterns apart. No scenes, no song. The settings member is SYNTHETIC
    (epsysex's unsafeFabricate, 222 bytes; the device writes 224): enough for describe() to read BPM and fader
    assignment, and never to be sent to a real device. bpm=None leaves the settings member out."""
    refs = [[n] * 4 for n in range(1, scenes + 1)] if isinstance(scenes, int) else scenes
    authored = {pid: {"bars": 1, "events": [], **p} for pid, p in (patterns or {}).items()}
    for row in refs:
        for group, n in zip("ABCD", row):
            authored.setdefault(f"{group}{n:02d}", {"bars": 1, "events": [{"tick": 24 * (n % 16), "pad": 10, "note": 60, "velocity": 100, "duration": 24}]})
    doc: dict[str, Any] = {"schema": "ep.project.v1", "product": "ep133", "pads": [{"group": g, "pad": n, **p} for (g, n), p in (pads or {}).items()],
                           "patterns": [{"id": pid, **p} for pid, p in authored.items()], "fxSettings": fx}
    if refs:
        doc.update({"scenes": [{"groupPatterns": row} for row in refs], "song": song or [1], "currentScene": current_scene})
    if bpm is not None:
        doc["settings"] = {"bpm": bpm, "unsafeFabricate": True}
    return in_device_order(compile_project(doc))


def sparse(tar: bytes, *files: str) -> bytes:
    """The archive with its directories and, of its files, only those named."""
    return build_archive([{"name": name, "type": typeflag, "payload": tar[at: at + size]} for name, at, size, typeflag in iter_members(tar)
                          if typeflag == "5" or name in files])


def over_active(slot: bytes, tar: bytes) -> bytes:
    """What the slot of the active project holds after the archive has been written to it: the archive, and the pad files of the
    slot that it lacks (rule 1, 1c, A10). A member that was cut short (A13) is dropped."""
    kept = {name: block for name, block in _blocks(slot).items() if name.startswith("pads") or name == "patterns"}
    return b"".join(block for _name, block in sorted({**kept, **_blocks(tar)}.items())) + b"\0" * 1024


ALL_PADS = {f"pads/{g}/p{n:02d}" for g in "abcd" for n in range(1, 13)}
BLANK_PADS = over_active(EMPTY_PROJECT, build_archive([{"name": name, "payload": bytes(base_pad_payload())} for name in sorted(ALL_PADS)]))


def written_out(slot: bytes) -> bytes:
    """What a slot holds once its project has been made active (rule 1b, A11, A12)."""
    return slot if cut_short(slot) or ALL_PADS <= set(member_payloads(slot)) else over_active(BLANK_PADS, slot)


def flip(data: bytes, at: int) -> bytes:
    return data[:at] + bytes([data[at] ^ 0xFF]) + data[at + 1:]


def flip_last_file(tar: bytes) -> bytes:
    """The archive with the last byte of its last file changed; of an archive without a file, the last byte of all."""
    return flip(tar, max((at + size for _name, at, size, typeflag in iter_members(tar) if typeflag != "5" and size), default=len(tar)) - 1)


# ----------------------------------------------------------------------------- the device

@dataclass
class Sound:
    pcm: bytes
    metadata: dict[str, Any]
    node_name: str

    @property
    def frames(self) -> int:
        return len(self.pcm) // (2 * int(self.metadata.get("channels", 1)))


@dataclass
class Operation:
    """One call that reached the device: the client's method name and its arguments."""
    name: str
    args: dict[str, Any] = field(default_factory=dict)


class Clock:
    """Stands in for the time module in ko_bridge.ep133: sleep returns at once, and the time of day moves on by what the
    operations would have taken, so checkpoints of successive writes get successive names as they do with the device."""

    def __init__(self):
        self._start, self.elapsed = time.time(), 0.0

    def __getattr__(self, name):
        return getattr(time, name)

    def sleep(self, seconds: float) -> None:
        self.elapsed += max(0.0, seconds)

    def strftime(self, fmt: str, t=None) -> str:
        return time.strftime(fmt, time.localtime(self._start + self.elapsed) if t is None else t)


class Hold:
    """An operation stopped on its way: `reached` is set when it arrives, `release()` lets it go on."""

    def __init__(self):
        self.reached, self._go = threading.Event(), threading.Event()

    def release(self) -> None:
        self._go.set()

    def _wait(self) -> None:
        self.reached.set()
        if not self._go.wait(30.0):
            raise EPSysExError("the test never released the operation it held")


class VirtualEP133:
    def __init__(self):
        self.projects: dict[int, bytes] = {p: EMPTY_PROJECT for p in range(1, 10)}
        self.sounds: dict[int, Sound] = {}
        self.active = 1
        self.activations: list[int] = []                         # every project made active, in order, cycling included
        self.debug_loop: str | None = None                       # the text the looping firmware sends, None when healthy
        self.operations: list[Operation] = []
        self.clock = Clock()
        self._selected: dict[int, tuple[int, int]] = {}          # project -> (group fid, pad fid), rule 5
        self._session = threading.Lock()
        self._holder: str | None = None
        self._watchers: dict[str, list[Callable[[Operation], None]]] = {}
        self._failures: list[list] = []                          # [operation, calls to let through, exception]
        self._interruptions: dict[str, tuple[float, BaseException]] = {}
        self._holds: list[list] = []                             # [operation, calls to let through, Hold]
        self._all_holds: list[Hold] = []
        self._altered: dict[tuple[str, int], list] = {}          # (kind, number) -> [written since, change]

    @classmethod
    def seeded(cls) -> "VirtualEP133":
        """Seven short sounds, and projects like those the spike found: 1 a three-scene song, 2 a one-scene project and
        active, 3 pads only (no patterns, no settings), the others empty."""
        d = cls()
        d.put_sound(1, pcm16(tone(55, decay=0.05)), "test kick")
        d.put_sound(100, pcm16(noise(decay=0.04)), "test snare")
        d.put_sound(200, pcm16(noise(0.05, decay=0.01, seed=2)), "test closed hat")
        d.put_sound(400, pcm16(tone(41.2, 0.4)), "test bass")
        d.put_sound(500, pcm16(np.stack([tone(329.6, 0.3), tone(415.3, 0.3)], axis=1)), "test chord", channels=2)
        d.put_sound(600, pcm16(tone(880)), "test tone")
        d.put_sound(601, pcm16(tone(440, rate=26250)), "test tone low", samplerate=26250)
        pads = {(g, 10): {"slot": s, "trimEnd": d.sounds[s].frames, "rootNote": n}
                for g, s, n in (("A", 1, 36), ("B", 400, 48), ("C", 600, 60), ("D", 500, 72))}
        d.projects[1] = make_project(scenes=3, song=[1, 2, 3], pads=pads, bpm=126.0)
        d.projects[2] = make_project(scenes=1, pads=pads, bpm=114.0)
        d.projects[3] = make_project(scenes=0, pads=pads, bpm=None, fx=False)
        d.active = 2
        return d

    def client_class(self) -> type:
        """The class to put in FileClient's place: a VirtualFileClient whose instances all talk to this device."""
        return type("VirtualFileClient", (VirtualFileClient,), {"device": self})

    # -- what a test sets up or looks at --------------------------------------------
    def put_sound(self, slot: int, pcm: bytes, name: str | None, samplerate: int = RATE, channels: int = 1) -> None:
        """A sound already in the slot, without an operation."""
        self._land(slot, pcm, f"{slot:03d}.pcm")
        self._describe(slot, {"samplerate": samplerate, "channels": channels, "format": "s16", **({"name": name} if name else {})})

    def names(self) -> list[str]:
        return [op.name for op in self.operations]

    def calls(self, name: str) -> list[dict[str, Any]]:
        return [op.args for op in self.operations if op.name == name]

    def power_cycle(self) -> None:
        self.debug_loop = None                                   # rule 11, A6

    # -- faults, for the paths hardware cannot be made to take -----------------------
    def before(self, operation: str, look: Callable[[Operation], None]) -> None:
        """Call `look(op)` whenever the operation arrives, before it changes anything."""
        self._watchers.setdefault(operation, []).append(look)

    def fail_next(self, operation: str, error: BaseException, after: int = 0) -> None:
        """The next call of the operation (or the one `after` more) raises, and changes nothing."""
        self._failures.append([operation, after, error])

    def interrupt_next(self, operation: str, keep: float = 0.5, error: BaseException | None = None) -> None:
        """The next write_project_archive or upload_sound stops part way: the slot keeps the first `keep` of the file and
        the call raises."""
        if operation not in ("write_project_archive", "upload_sound"):
            raise ValueError(f"{operation} does not write a file")
        self._interruptions[operation] = (keep, error or EPSysExError("timed out waiting for response to request id 768"))

    def alter_readback(self, project: int | None = None, sound: int | None = None, change: Callable[[bytes], bytes] | None = None) -> None:
        """The first read of the project or the sound after its next write returns other bytes than are stored (the last byte of
        the project's last file or of the sound flipped, or `change(data)`); what is stored, and every later read, is right."""
        key = ("project", project) if project is not None else ("sound", sound)
        self._altered[key] = [False, change or (flip_last_file if project is not None else lambda data: flip(data, len(data) - 1))]

    def hold(self, operation: str, after: int = 0) -> Hold:
        """Stop the next call of the operation (or the one `after` more) until the test releases it."""
        h = Hold()
        self._holds.append([operation, after, h])
        self._all_holds.append(h)
        return h

    def release_all(self) -> None:
        self._holds.clear()
        for h in self._all_holds:
            h.release()

    def lock_for(self, holder: str | None) -> None:
        """Another process holds the device lock (None: it lets go)."""
        self._holder = holder

    # -- one operation ---------------------------------------------------------------
    def perform(self, client: "VirtualFileClient", name: str, args: dict[str, Any], body: Callable[[], Any], writes: bool) -> Any:
        if self._holder is not None and client.use_lock:                               # rule 16
            self.clock.sleep(client.lock_timeout)
            raise DeviceLockError(f"EP device lock is busy: {self._holder}")
        if not self._session.acquire(timeout=client.lock_timeout):
            raise DeviceLockError(f"EP device lock is busy: {client.lock_owner}")
        try:
            op = Operation(name, args)
            self.operations.append(op)
            for look in self._watchers.get(name, []):
                look(op)
            h = self._due(self._holds, name)
            if h is not None:
                h._wait()
            self.clock.sleep(WRITE_SECONDS if writes else READ_SECONDS)
            if self.debug_loop is not None:                                            # rule 14
                raise DebugFrameError(f"(preflight, no request sent) {self.debug_loop}" if writes else self.debug_loop)
            error = self._due(self._failures, name)
            if error is not None:
                raise error
            return body()
        finally:
            self._session.release()

    @staticmethod
    def _due(queue: list[list], name: str):
        """The first entry waiting for this operation, when its turn has come."""
        for entry in queue:
            if entry[0] == name:
                if entry[1] == 0:
                    queue.remove(entry)
                    return entry[2]
                entry[1] -= 1
                return None
        return None

    def _written(self, kind: str, number: int) -> None:
        if (kind, number) in self._altered:
            self._altered[(kind, number)][0] = True

    def _read(self, kind: str, number: int, data: bytes) -> bytes:
        written, change = self._altered.get((kind, number), (False, None))
        if not written:
            return data
        del self._altered[(kind, number)]
        return change(data)

    def _need_sound(self, slot: int, reason: str = "not found") -> Sound:
        if slot not in self.sounds:
            raise StatusRejectionError(1, reason)                                      # rule 15, A4
        return self.sounds[slot]

    def _need_project(self, number: int) -> bytes:
        if number not in self.projects:
            raise StatusRejectionError(1, "not found")                                 # rule 15, A4: the device has nine
        return self.projects[number]

    # -- projects --------------------------------------------------------------------
    def _store_project(self, number: int, tar: bytes) -> None:
        self._need_project(number)
        if "write_project_archive" in self._interruptions:
            keep, error = self._interruptions.pop("write_project_archive")
            self.projects[number] = tar[: int(len(tar) * keep)]
            raise error
        tar = self._reset_long_trims(tar)
        self.projects[number] = written_out(over_active(self.projects[number], tar)) if number == self.active else in_device_order(tar)     # rules 1, 1c
        self._written("project", number)
        self.debug_loop = self._loader_error(self.projects[number])                    # A5

    def _reset_long_trims(self, tar: bytes) -> bytes:
        """Rule 10; a pad on an empty slot is left as it is (A8)."""
        out = bytearray(tar)
        for name, at, size, typeflag in iter_members(tar):
            if typeflag == "5" or not name.startswith("pads/") or size < 26:
                continue
            slot, start, length = struct.unpack_from("<H", tar, at + 1)[0], *struct.unpack_from("<II", tar, at + 4)
            if slot in self.sounds and start + length > self.sounds[slot].frames:
                struct.pack_into("<II", out, at + 4, 0, self.sounds[slot].frames)
        return bytes(out)

    @staticmethod
    def _loader_error(tar: bytes) -> str | None:
        files = member_payloads(tar)
        if any(n.startswith("patterns/") and p[:1] != b"\0" for n, p in files.items()):
            return "err pattern 71"                                                    # rule 13
        scenes = files.get("scenes", b"")
        if len(scenes) == SCENES_SIZE:
            for i in range(99):
                refs = scenes[SCENE_HEADER_SIZE + i * SCENE_CHUNK_SIZE:][:4]
                if any(refs) and any(n == 0 or f"patterns/{g}{n:02d}" not in files for g, n in zip("abcd", refs)):
                    return "err pattern 187"                                           # rules 11 and 12
        return None

    def _activate(self, number: int) -> None:
        self.active = number
        self.projects[number] = written_out(self.projects[number])                    # rule 1b
        self.activations.append(number)
        self._selected.setdefault(number, (project_fid(number) + 200, project_fid(number) + 206))   # rule 5

    # -- sounds ----------------------------------------------------------------------
    def _land(self, slot: int, pcm: bytes, node_name: str) -> None:
        """The PCM has arrived and the device has filled in its own fields (rule 8, A3)."""
        self.sounds[slot] = Sound(pcm, {"crc": zlib.crc32(pcm), "sound.loopstart": -1, "sound.loopend": -1, "sound.amplitude": 100, "sound.playmode": "oneshot",
                                        "sound.pan": 0, "sound.pitch": 0.0, "sound.rootnote": 60, "time.mode": "off", "sound.bpm": 0.0, "sound.bars": 1.0,
                                        "envelope.attack": 0, "envelope.release": 255, "sample.start": 0, "sample.end": len(pcm) // 2}, node_name)

    def _describe(self, slot: int, metadata: dict[str, Any]) -> None:
        if len(str(metadata.get("name", ""))) > NAME_ACCEPTED:
            raise StatusRejectionError(1, "invalid length")                            # rule 9, A1, A2
        sound = self.sounds[slot]
        sound.metadata.update(metadata)
        sound.metadata["sample.end"] = sound.frames


# ----------------------------------------------------------------------------- the client

class VirtualFileClient:
    """epsysex's FileClient, as far as ko_bridge uses it, on a VirtualEP133: the same signatures, return shapes and
    exceptions. A method that is missing here has not been needed yet. Made by VirtualEP133.client_class()."""

    device: VirtualEP133

    def __init__(self, input_name=None, output_name=None, product_byte=EP133_PRODUCT, port_hint=None, lock_owner="epsysex", lock_timeout=15,
                 lock_path=LOCK_PATH, use_lock=True, put_page_delay=0.006, put_payload_bytes=None):
        self.input_name = input_name
        self.output_name = output_name
        self.product_byte = product_byte
        self.port_hint = port_hint
        self.lock_owner = lock_owner
        self.lock_timeout = lock_timeout
        self.lock_path = lock_path
        self.use_lock = use_lock
        self.put_page_delay = max(0.0, float(put_page_delay))
        self.put_payload_bytes = None if put_payload_bytes is None else max(1, int(put_payload_bytes))

    def _do(self, name: str, args: dict[str, Any], body: Callable[[], Any], op: str | None = None) -> Any:
        """`op` is the name epsysex runs the session under, where it differs from the method's."""
        return self.device.perform(self, name, args, body, writes=(op or name) in FileClient._PREFLIGHT_OPS)

    def get_metadata(self, file_id, key=None):
        def body():
            if file_id == PROJECTS_NODE_ID and key in (None, "active"):
                return {"active": project_fid(self.device.active)}
            raise NotImplementedError(f"the virtual device has no observation of the metadata {key!r} of node {file_id}")
        return self._do("get_metadata", {"file_id": file_id, "key": key}, body)

    def stat(self, file_id):
        def body():
            if not 1 <= file_id <= 999:
                raise NotImplementedError(f"the virtual device only answers STAT for sound slots, not for node {file_id}")
            s = self.device._need_sound(file_id)
            return {"fid": file_id, "parent": SOUNDS_NODE_ID, "flags": SOUND_CREATE_FLAGS, "byteSize": len(s.pcm), "name": s.node_name}
        return self._do("stat", {"file_id": file_id}, body)

    def read_project_archive(self, project_number):
        fid = project_fid(project_number)

        def body():
            data = self.device._read("project", project_number, self.device._need_project(project_number))
            return data, {"fid": fid, "flags": PROJECT_FLAGS, "byteSize": len(data), "name": f"{project_number:02d}", "project": project_number}
        return self._do("read_project_archive", {"project": project_number}, body)

    def write_project_archive(self, project_number, tar_bytes):
        project_fid(project_number)
        return self._do("write_project_archive", {"project": project_number, "data": bytes(tar_bytes)},
                        lambda: self.device._store_project(project_number, bytes(tar_bytes)))

    def reload_project(self, project_number, cycle=True):
        fid = project_fid(project_number)
        group_root_fid(project_number)

        def body():
            d = self.device
            d._need_project(project_number)
            group, pad = d._selected.get(project_number, (None, None))
            other = next(p for p in sorted(d.projects) if p != project_number) if cycle else None   # rule 4, A7
            if other is not None:
                d._activate(other)
            d._activate(project_number)
            return {"activeProjectFid": fid, "activeGroupFid": group, "activePadFid": pad, "cycledProjectFid": None if other is None else project_fid(other)}
        return self._do("reload_project", {"project": project_number, "cycle": cycle}, body)

    def list_sounds(self):
        return self._do("list_sounds", {}, lambda: [{"id": slot, "flags": SOUND_CREATE_FLAGS, "size": len(s.pcm), "name": s.node_name}
                                                    for slot, s in sorted(self.device.sounds.items())])

    def read_sound(self, slot):
        fid = sound_fid(slot)

        def body():
            s = self.device._need_sound(slot)
            data = self.device._read("sound", slot, s.pcm)
            return data, {"fid": fid, "flags": SOUND_CREATE_FLAGS, "byteSize": len(data), "name": s.node_name, "slot": slot}
        return self._do("read_sound", {"slot": slot}, body)

    def get_sample_metadata(self, slot, key=None):
        sound_fid(slot)

        def body():
            md = copy.deepcopy(self.device._need_sound(slot).metadata)
            return md if key is None else {k: v for k, v in md.items() if k == key}
        return self._do("get_sample_metadata", {"slot": slot, "key": key}, body)

    def upload_sound(self, slot, pcm_bytes, *, name=None, node_name=None, samplerate=46875, channels=1, sample_format="s16",
                     extra_metadata=None, write_metadata=True):
        fid = sound_fid(slot)
        pcm_bytes = bytes(pcm_bytes)
        node_name = node_name or f"{slot:03d}.pcm"
        meta = None
        if write_metadata:
            meta = {"samplerate": int(samplerate), "channels": int(channels), "format": sample_format}
            if name is not None:
                meta["name"] = str(name)[:20]
            if extra_metadata:
                meta.update(extra_metadata)
            _validate_sample_metadata(meta)

        def body():
            d = self.device
            if "upload_sound" in d._interruptions:
                keep, error = d._interruptions.pop("upload_sound")
                d._land(slot, pcm_bytes[: int(len(pcm_bytes) * keep) // 2 * 2], node_name)
                raise error
            d._land(slot, pcm_bytes, node_name)
            if meta is not None:
                d._describe(slot, meta)
            d._written("sound", slot)
            return {"slot": slot, "fid": fid, "bytes": len(pcm_bytes), "nodeName": node_name, "metadata": meta}
        return self._do("upload_sound", {"slot": slot, "pcm": pcm_bytes, "name": name, "samplerate": samplerate, "channels": channels}, body)

    def delete_sound(self, slot):
        sound_fid(slot)

        def body():
            self.device._need_sound(slot, "failed to delete")
            del self.device.sounds[slot]
        return self._do("delete_sound", {"slot": slot}, body, op="delete_file")

    def audition_sound(self, slot):
        sound_fid(slot)

        def body():
            self.device._need_sound(slot)
        return self._do("audition_sound", {"slot": slot}, body, op="audition")
