"""The EP-133 device layer: epsysex FileClient plus the rules ko-bridge adds.

Every project write checkpoints the slot first, writes, reads back and compares, and runs the activation dance only when
the slot holds what was sent; otherwise the previous archive is written back. A write replaces the slot's files, but the
active project always has a file for each of its 48 pads, also for those the archive lacks. The device lists the files in an order
of its own, so the comparison is file by file and the order does not count. A write that must be exact, as
every restore is, switches the device to another project for as long as it takes (write_project, `exact`). Sound uploads refuse occupied slots
unless told otherwise; deletes need the acknowledgement string and spare the factory banks; what a slot held is in the library first.
All FILE I/O is serialized by epsysex's /tmp/ep-device.lock; nothing here parallelizes it. Pad numbering helpers live
in ko_bridge.project.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, get_args

from epsysex.compile import compile_project
from epsysex.fileclient import PROJECTS_NODE_ID, FileClient
from epsysex.sysex import EP133_PRODUCT
from epsysex.tar import member_payloads

from . import config as C
from . import library as L
from .jobs import check
from .project import describe, holds, is_whole, same_files, scene_patterns

FACTORY_SLOTS = range(1, 600)

# monotonic time of the last FILE session on this process: playback waits a settle window after it (see server.SETTLE_SECONDS)
LAST_FILE_IO = 0.0


def _touch() -> None:
    global LAST_FILE_IO
    LAST_FILE_IO = time.monotonic()


class _TouchingClient:
    """Every FileClient call stamps LAST_FILE_IO, so the player can keep its distance from FILE traffic."""

    def __init__(self, client: FileClient):
        self._client = client

    def __getattr__(self, name):
        attr = getattr(self._client, name)
        if not callable(attr):
            return attr

        def call(*a, **k):
            _touch()
            try:
                return attr(*a, **k)
            finally:
                _touch()
        return call


DELETE_ACK = "DELETE SOUND {slot}"
OVERWRITE_ACK = "OVERWRITE SOUND {slot}"
SampleRate = Literal[26250, 32000, 46875, 48000]        # what the bridge uploads at

CheckpointKind = Literal["write", "restore", "play"]
STAMP = "%Y%m%d-%H%M%S"
PADS = 48
_CHECKPOINT = re.compile(r"(\d{8}-\d{6})-P(\d+)-(.+)")


class WriteNotVerified(RuntimeError):
    """A project write that did not end with the slot holding what was sent, as far as anybody can tell. The message says what
    the slot holds now, which project is active if the device was switched for the write, and names the checkpoint with what the
    slot held before. `slot_known` is False when what the slot holds could not be verified."""

    def __init__(self, message: str, slot_known: bool = True):
        super().__init__(message)
        self.slot_known = slot_known


class NotReloaded(RuntimeError):
    """A project write that is in the slot and verified, but the device did not reload the project, or switch back to it, afterwards."""


def checkpoint_kind(label: str) -> CheckpointKind | None:
    """What a checkpoint was taken before, by its label (the file name after the slot): a write the agent asked for, a
    restore, or one of the bridge's own transient writes during playback, which used to be labelled before-front-N,
    before-cursor-N and before-scenes-restore. None for a read-back, which used to be saved in the same folder."""
    if label.startswith("readback-"):
        return None
    if label.startswith("before-restore"):
        return "restore"
    if label.startswith("play-") or re.match(r"before-(front-\d|cursor-\d|scenes-restore)", label):
        return "play"
    return "write"


def decode_pad(record: bytes) -> dict:   # kept for the spike scripts
    from .project import decode_pad as _d
    return _d(record)


def describe_archive(tar: bytes) -> dict:  # kept for the spike scripts
    return describe(tar)


def pad_for_note(note: int) -> dict:     # kept for the spike scripts
    from .project import pad_for_note as _p
    d = _p(note)
    return {"note": note, "group": d["group"], "pad": int(d["member"][-2:]), "member": d["member"], "label": d["pad"]}


def note_for_pad(group: str, pad_number: int) -> int:
    from .project import label_for_member, pad_note
    return pad_note(group, label_for_member(pad_number))


SAME_FILES = "every file in the slot is byte for byte the one that was sent; the device only lists them in an order of its own, by name, which changes nothing"


def _order(slot: bytes, sent: bytes) -> dict[str, Any]:
    """What a result says about a slot that has the files that were sent, when their order is another one."""
    return {"same_files": True, "same_files_why": SAME_FILES} if slot != sent and same_files(slot, sent) else {}


def _restore_note(project: int, checkpoint: bytes, active: int | None, switched: bool, reordered: bool) -> str:
    """What the slot holds after a restore and which project is active, in words."""
    held = "files, each byte for byte, in the device's own order" if reordered else "archive, byte for byte"
    out = f"the slot holds exactly the checkpoint's {held}; {f'project {active}' if active else 'no project'} is active, as before"
    if switched:
        out += f" (the device was switched to project {_other_project(project)} for the write and back)"
        pads = sum(name.startswith("pads/") for name in member_payloads(checkpoint))
        if pads < PADS:
            out += f". The checkpoint has files for {pads} of the {PADS} pads; the device adds the others whenever it makes a project active, so they are in the slot again"
    return out


def _other_project(project: int) -> int:
    """The first other slot, which is the one the client's reload_project cycles through as well."""
    return 2 if project == 1 else 1


def save_json(path, data) -> None:
    Path(path).write_text(json.dumps(data, indent=2, default=str))


class EP133:
    def __init__(self, port_hint: str = "EP-133", backup_root: str | Path | None = None, put_page_delay: float = 0.006,
                 lock_owner: str = "ko-bridge"):
        self.client = _TouchingClient(FileClient(product_byte=EP133_PRODUCT, port_hint=port_hint, lock_owner=lock_owner, put_page_delay=put_page_delay))
        self.backup_root = Path(backup_root) if backup_root else Path(C.HOME) / "backups"
        self.checkpoint_dir = self.backup_root / "checkpoints"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # -- state ------------------------------------------------------------------
    def active_project(self) -> dict[str, Any]:
        fid = self.client.get_metadata(PROJECTS_NODE_ID, key="active").get("active")
        number = (fid - 3000) // 1000 + 1 if isinstance(fid, int) and fid >= 3000 else None
        return {"fid": fid, "project": number}

    def select_project(self, project: int) -> dict[str, Any]:
        """Make `project` the active project (the activation dance; cycles through another slot when it is already active)."""
        active = self.active_project().get("project")
        t0 = time.monotonic()
        result = self.client.reload_project(project, cycle=(active == project))
        return {"project": project, "was_active": active, "seconds": round(time.monotonic() - t0, 2), "reload": result}

    # -- projects ---------------------------------------------------------------
    def read_project(self, project: int) -> tuple[bytes, dict, float]:
        t0 = time.monotonic()
        data, meta = self.client.read_project_archive(project)
        return data, meta, time.monotonic() - t0

    def describe_project(self, project: int) -> dict[str, Any]:
        data, meta, seconds = self.read_project(project)
        out = describe(data)
        out.update({"project": project, "read_seconds": round(seconds, 2)})
        return out

    def checkpoint(self, project: int, label: str) -> tuple[Path, bytes, float]:
        data, _meta, seconds = self.read_project(project)
        return self._save(self.checkpoint_dir, project, label, data), data, seconds

    def checkpoint_of(self, project: int, data: bytes, label: str, kind: CheckpointKind = "write") -> Path:
        """Save an archive that was read from the slot, before the write `label` of that kind."""
        return self._save(self.checkpoint_dir, project, f"{'play' if kind == 'play' else 'before'}-{label}", data)

    def _save(self, folder: Path, project: int, label: str, data: bytes) -> Path:
        """Write <stamp>-P<nn>-<label>.tar. The stamp is the time, or a second after the slot's newest one in the folder when
        that is not older (two in a second, a clock set back): no file is overwritten and the names keep the order."""
        folder.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime(STAMP)
        newest = max((m[1] for p in folder.glob("*.tar") if (m := _CHECKPOINT.fullmatch(p.stem)) and int(m[2]) == project), default="")
        while True:
            if stamp <= newest:
                stamp = (datetime.strptime(newest, STAMP) + timedelta(seconds=1)).strftime(STAMP)
            path = folder / f"{stamp}-P{project:02d}-{label}.tar"
            try:
                with open(path, "xb") as f:
                    f.write(data)
                return path
            except FileExistsError:             # another process was faster
                newest = stamp
            except BaseException:
                path.unlink(missing_ok=True)    # half a checkpoint is worse than none
                raise

    def checkpoints(self, project: int | None = None, kind: CheckpointKind | None = None) -> list[dict[str, Any]]:
        """The saved archives, oldest first, each with its kind (see checkpoint_kind)."""
        out = []
        for p in self.checkpoint_dir.glob("*.tar"):
            m = _CHECKPOINT.fullmatch(p.stem)
            its_kind = checkpoint_kind(m[3]) if m and p.is_file() else None
            if its_kind is None or project not in (None, int(m[2])) or kind not in (None, its_kind):
                continue
            stat = p.stat()
            out.append((m[1], stat.st_mtime_ns, {"path": str(p), "project": int(m[2]), "kind": its_kind, "label": m[3], "bytes": stat.st_size, "time": m[1]}))
        return [row for _stamp, _mtime, row in sorted(out, key=lambda r: r[:2])]

    def _write_and_read_back(self, project: int, tar: bytes, settle: float) -> tuple[bytes, float, float]:
        """What the slot holds after the write, and the seconds of the write and of the read."""
        t0 = time.monotonic()
        self.client.write_project_archive(project, tar)
        write_s = time.monotonic() - t0
        time.sleep(settle)
        after, _meta, read_s = self.read_project(project)
        return after, write_s, read_s

    @contextlib.contextmanager
    def _not_active(self, project: int, ckpt: Path, settle: float) -> Iterator[int | None]:
        """For a write that has to replace the slot: while the block runs `project` is not the active project. Gives the number of
        the one that was active. If that was `project`, the device is switched to another one first and back again afterwards, also
        when the block fails, unless it is then not known what the slot holds: a part of an archive must not be loaded, so the
        device stays on the other project. An error also says which project is active."""
        active = self.active_project()["project"]
        if active != project:
            yield active
            return
        other, failure = _other_project(project), None
        try:
            try:
                self.client.reload_project(other, cycle=False)
            except Exception as e:
                raise RuntimeError(f"project {project} was not written, because the device could not be switched to project {other} for the write ({type(e).__name__}: {e})") from e
            time.sleep(settle)
            yield active
        except BaseException as e:
            failure = e
            raise
        finally:
            now = f"project {project} is active again"
            try:
                if failure is None or (isinstance(failure, RuntimeError) and getattr(failure, "slot_known", True)):
                    self.client.reload_project(project, cycle=False)
                else:
                    now = f"project {other} is active now, so that the device does not load that slot; select_project({project}) switches back once the slot has been restored"
            except Exception as e:
                now = (f"the device could not be switched back from project {other} ({type(e).__name__}: {e}), so another project than {project} may be active; "
                       f"select_project({project}) switches back")
                if failure is None:
                    raise NotReloaded(f"project {project} was written and verified, but {now}. The previous archive is the checkpoint {ckpt}") from e
            if isinstance(failure, WriteNotVerified):
                raise WriteNotVerified(f"{failure}. After that: {now}", failure.slot_known) from failure
            if isinstance(failure, Exception):
                raise RuntimeError(f"{failure}. After that: {now}") from failure

    def _verify(self, project: int, after: bytes, sent: bytes, exact: bool) -> tuple[bool, list[str]]:
        """Whether the read-back `after` is what a write of `sent` has to leave, and the names of the files the slot has beyond it:
        only the active project may have any, only pads, and not when the write has to be exact."""
        if same_files(after, sent):
            return True, []
        if exact or self.active_project()["project"] != project:
            return False, []
        held, left = holds(after, sent)
        return held and all(name.startswith("pads/") for name in left), left

    def write_project(self, project: int, tar: bytes, label: str, reload: bool = True, settle: float = 0.25, base: bytes | None = None,
                      kind: CheckpointKind = "write", checkpoint: Path | None = None, exact: bool = False) -> dict[str, Any]:
        """Checkpoint, FILE_PUT, read back, compare, activation dance. Returns timings; raises WriteNotVerified, without the
        activation, when the slot does not read back as what was sent, after putting the previous archive back. The active
        project has a file for every pad, so the pads that what was sent has none for are named in `left_in_place`.
        `identical` says whether the slot is byte for byte what was sent, `same_files` that it has the same files in another order. `base` is the slot's archive when the caller has just
        read it (it becomes the checkpoint without a second read), `checkpoint` the file when the caller has saved it too. `kind`
        "play" marks the bridge's own transient writes during playback, which a restore without a name passes over.
        `exact` is for an archive that is to replace the slot, also with fewer files or none: the slot has to read back with the same files,
        for which another project is made active during the write if this one is. Afterwards the project that was active before
        is active (`active_project`), and `reload` has no meaning."""
        ckpt_s = 0.0
        if base is None:
            base, _meta, ckpt_s = self.read_project(project)
        ckpt = checkpoint or self.checkpoint_of(project, base, label, kind)
        if exact:
            with self._not_active(project, ckpt, settle) as active:
                result = self._write_verified(project, tar, label, base, ckpt, settle, exact=True)
            return {**result, "checkpoint_seconds": round(ckpt_s, 2), "active_project": active}
        result = {**self._write_verified(project, tar, label, base, ckpt, settle), "checkpoint_seconds": round(ckpt_s, 2)}
        if reload:
            t0 = time.monotonic()
            try:
                result["reload"] = self.client.reload_project(project)
            except Exception as e:
                raise NotReloaded(f"project {project} was written and verified, but the device did not reload it ({type(e).__name__}: {e}); select_project({project}) "
                                  f"does that, and the previous archive is the checkpoint {ckpt}") from e
            result["reload_seconds"] = round(time.monotonic() - t0, 2)
        return result

    def _write_verified(self, project: int, tar: bytes, label: str, base: bytes, ckpt: Path, settle: float, exact: bool = False) -> dict[str, Any]:
        """The write and its check, for write_project: what it reports, or WriteNotVerified."""
        try:
            after, write_s, read_s = self._write_and_read_back(project, tar, settle)
            held, left = self._verify(project, after, tar, exact)
        except Exception as e:
            raise WriteNotVerified(f"the write to project {project} could not be finished and checked ({type(e).__name__}: {e}): the slot may hold a part of an archive"
                                   f"{'' if exact else ', and the device was not reloaded onto it'}. Its previous archive is the checkpoint {ckpt}; "
                                   "restore_checkpoint with that path puts it back", slot_known=False) from e
        if not held:
            self._take_back(project, label, base, ckpt, after, len(tar), settle, exact)
        return {"project": project, "label": label, "checkpoint": str(ckpt), "checkpoint_bytes": len(base), "bytes": len(tar),
                "write_seconds": round(write_s, 2), "write_kbps": round(len(tar) / 1024 / write_s, 1) if write_s else None,
                "readback_seconds": round(read_s, 2), "readback_bytes": len(after), "identical": after == tar, **_order(after, tar),
                **({"left_in_place": left, "left_in_place_why": f"project {project} is the active project, which always has a file for each of its {PADS} pads"}
                   if left else {})}

    def _take_back(self, project: int, label: str, previous: bytes, ckpt: Path, readback: bytes, sent: int, settle: float, exact: bool) -> None:
        """After a read-back that differs: save it, put the previous archive back, check that too, and raise with how it went."""
        what = (f"project {project} read back differently after the write ({len(readback)} B, {sent} B were sent)"
                f"{'' if exact else ', so the device was not reloaded onto it'}")
        try:
            path = self._save(self.checkpoint_dir / "readback", project, label, readback)
        except OSError as e:                    # the slot comes first
            path = f"lost, because it could not be saved ({e})"
        saved = f"The previous archive is the checkpoint {ckpt}, what was read back is {path}"
        try:
            after, _write_s, _read_s = self._write_and_read_back(project, previous, settle)
            held, left = self._verify(project, after, previous, exact)
            trouble = None if held else f"that read back differently too, {len(after)} B"
        except Exception as e:
            trouble = f"{type(e).__name__}: {e}"
        if trouble is None:
            back = "is back on its previous archive, verified" if not left else (
                f"holds every file of its previous archive again, verified; pads it has no file for are still in it as the failed write left them, because this is the "
                f"active project: {', '.join(left)}. restore_checkpoint with the checkpoint's path takes it out")
            raise WriteNotVerified(f"{what}. The slot {back}. {saved}")
        raise WriteNotVerified(f"{what}. Writing the previous archive back was not verified either ({trouble}): the state of the slot is unknown. {saved}; "
                               "restore_checkpoint with the checkpoint's path tries again", slot_known=False)

    def restore_checkpoint(self, project: int, path: str | Path | None = None) -> dict[str, Any]:
        """Make the slot exactly a checkpoint TAR, every file byte for byte: the file named, or the slot's newest checkpoint of kind "write",
        which was saved before the last write the agent asked for. Files added since are gone then; which project is active does
        not change (see write_project, `exact`), and `note` says both. The restore's own checkpoint is of kind "restore", so
        asking again gives the same state. Nothing is written when the slot is exactly the checkpoint already."""
        if path is None:
            cps = self.checkpoints(project, "write")
            if not cps:
                raise FileNotFoundError(f"no checkpoint for project {project} from before a write under {self.checkpoint_dir}")
            path = cps[-1]["path"]
        tar = Path(path).read_bytes()
        if not is_whole(tar):
            raise ValueError(f"{path} is not a whole project archive, so it was not written")
        m = _CHECKPOINT.fullmatch(Path(path).stem)
        restored = {"restored_from": str(path), "restored": {"label": m[3] if m else Path(path).stem, "time": m[1] if m else None}}
        current, _meta, _seconds = self.read_project(project)
        if same_files(current, tar):
            active = self.active_project()["project"]
            return {"project": project, "changed": False, "identical": current == tar, **_order(current, tar), "active_project": active, **restored,
                    "note": f"nothing was written and nothing changed: {_restore_note(project, tar, active, switched=False, reordered=current != tar)}"}
        lacking = scene_patterns(tar) - set(member_payloads(tar))
        if lacking:
            raise ValueError(f"{path} was not written: its scenes name patterns it does not hold ({', '.join(sorted(lacking))}), "
                             "which would put the device into a debug loop until it is power-cycled")
        result = self.write_project(project, tar, "restore", base=current, kind="restore", exact=True)
        active = result["active_project"]
        return {**result, "changed": True, **restored, "note": _restore_note(project, tar, active, switched=active == project, reordered=not result["identical"])}

    def compile(self, doc: dict, base: bytes) -> bytes:
        return compile_project(doc, base_archive=base)

    # -- sounds -----------------------------------------------------------------
    def list_sounds(self) -> list[dict]:
        nodes = self.client.list_sounds()
        C.write_json(C.file_path("library.json"), {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "sounds": nodes})
        return nodes

    def cached_library(self) -> dict[str, Any] | None:
        return C.read_json(os.path.join(C.HOME, "library.json"))

    def sound_info(self, slot: int) -> dict[str, Any]:
        stat = self.client.stat(slot)
        meta = self.client.get_sample_metadata(slot)
        channels = int(meta.get("channels", 1) or 1)
        rate = int(meta.get("samplerate", 46875) or 46875)
        frames = stat["byteSize"] // (2 * channels)
        return {"slot": slot, "name": meta.get("name"), "bytes": stat["byteSize"], "channels": channels, "samplerate": rate,
                "frames": frames, "seconds": round(frames / rate, 3), "metadata": meta}

    def frames_for_slots(self, slots: set[int] | list[int]) -> dict[int, int]:
        return {s: self.sound_info(s)["frames"] for s in sorted(set(slots))}

    def _keep_copy(self, slot: int, replacing: bool = False) -> dict[str, Any]:
        """See to it that the library has what a slot holds, before the slot changes. Raises when it cannot."""
        try:
            kept = L.Library().keep_slot(self, slot)
        except Exception as e:
            raise RuntimeError(f"slot {slot} was left as it is, because what it holds could not be copied into the library first: {type(e).__name__}: {e}") from e
        rate = kept["samplerate"] if kept["samplerate"] in get_args(SampleRate) else 46875
        overwrite = f', acknowledge_overwrite="{OVERWRITE_ACK.format(slot=slot)}"' if replacing else ""
        return {"library_id": kept["id"], "name": kept["name"], "file": kept["path"],
                "note": f'load_sound("{kept["id"]}", slot={slot}, samplerate={rate}, mono={kept["channels"] == 1}{overwrite}) puts it back'}

    def upload_sound(self, slot: int, pcm: bytes, name: str, samplerate: int, channels: int = 1, acknowledge_overwrite: str | None = None,
                     verify: bool = True, occupied: set[int] | None = None) -> dict[str, Any]:
        """Write a sound into a slot and read it back. What an occupied slot held is copied into the library first."""
        if occupied is None:
            occupied = {int(n["id"]) for n in self.list_sounds()}
        if slot in occupied and acknowledge_overwrite != OVERWRITE_ACK.format(slot=slot):
            raise RuntimeError(f"sound slot {slot} is occupied; to replace it pass acknowledge_overwrite={OVERWRITE_ACK.format(slot=slot)!r}")
        kept = self._keep_copy(slot, replacing=True) if slot in occupied else None
        try:
            result = self._upload(slot, pcm, name, samplerate, channels, verify)
        except Exception as e:
            if kept is None:
                raise
            raise RuntimeError(f"{type(e).__name__}: {e}. What slot {slot} held before is in the library: {kept['note']}") from e
        return {**result, "replaced": slot in occupied, **({"kept_copy": kept} if kept else {})}

    def _upload(self, slot: int, pcm: bytes, name: str, samplerate: int, channels: int, verify: bool) -> dict[str, Any]:
        name = (name or f"slot {slot}")[:16]      # 19 characters were rejected with "invalid length" on this device
        t0 = time.monotonic()
        summary = self.client.upload_sound(slot, pcm, name=name, samplerate=samplerate, channels=channels)
        up_s = time.monotonic() - t0
        result: dict[str, Any] = {"slot": slot, "bytes": len(pcm), "frames": len(pcm) // (2 * channels), "samplerate": samplerate, "channels": channels,
                                  "seconds": round(len(pcm) / (2 * channels) / samplerate, 3), "upload_seconds": round(up_s, 2),
                                  "upload_kbps": round(len(pcm) / 1024 / up_s, 1) if up_s else None, "name": summary["metadata"]["name"] if summary.get("metadata") else name}
        if verify:
            t0 = time.monotonic()
            back, _meta = self.client.read_sound(slot)
            result["readback_seconds"] = round(time.monotonic() - t0, 2)
            result["identical"] = back == pcm
            if back != pcm:
                raise RuntimeError(f"slot {slot} read back differently ({len(back)} B vs {len(pcm)} B written)")
        return result

    def delete_sound(self, slot: int, acknowledge: str, allow_factory: bool = False) -> dict[str, Any]:
        """Delete a slot, after what it holds has been copied into the library."""
        if acknowledge != DELETE_ACK.format(slot=slot):
            raise RuntimeError(f"deleting is destructive; pass acknowledge={DELETE_ACK.format(slot=slot)!r}")
        if slot in FACTORY_SLOTS and not allow_factory:
            raise RuntimeError(f"slot {slot} is in the factory banks 1-599; pass allow_factory=True to delete it anyway")
        kept = self._keep_copy(slot)
        self.client.delete_sound(slot)
        remaining = {int(n["id"]) for n in self.list_sounds()}
        return {"slot": slot, "deleted": slot not in remaining, "kept_copy": kept}

    def free_slots(self, occupied: set[int], minimum: int = 600) -> list[int]:
        return [s for s in range(minimum, 1000) if s not in occupied]

    def audition(self, slot: int) -> None:
        self.client.audition_sound(slot)

    # -- backup -----------------------------------------------------------------
    def backup(self, sounds: bool = True, stage: Callable[[str], None] | None = None, cancel=None) -> dict[str, Any]:
        """Projects 1-9 (always) and every sound slot (optionally) into backups/<timestamp>/, plus a .pak. The folder is
        called <timestamp>.partial until everything is in it, so one that was cut short keeps that name."""
        stamp = time.strftime(STAMP)
        final = self.backup_root / stamp
        root = self.backup_root / f"{stamp}.partial"
        (root / "projects").mkdir(parents=True)
        manifest: dict[str, Any] = {"timestamp": stamp, "projects": {}, "sounds": None}
        t_all = time.monotonic()
        for p in range(1, 10):
            check(cancel)
            if stage:
                stage(f"project {p}")
            data, meta, s = self.read_project(p)
            (root / "projects" / f"P{p:02d}.tar").write_bytes(data)
            manifest["projects"][str(p)] = {"bytes": len(data), "seconds": round(s, 2), "name": meta.get("name")}
        nodes = self.list_sounds()
        save_json(root / "sounds-list.json", nodes)
        manifest["sounds"] = {"count": len(nodes), "total_bytes": sum(int(n["size"]) for n in nodes), "downloaded": 0}
        if sounds:
            out = root / "sounds"
            out.mkdir(exist_ok=True)
            total = 0
            for i, node in enumerate(sorted(nodes, key=lambda n: int(n["id"]))):
                check(cancel)
                slot = int(node["id"])
                if stage:
                    stage(f"sound {slot} ({i + 1}/{len(nodes)}, {total / 1e6:.1f} MB)")
                data, _open = self.client.read_sound(slot)
                meta = self.client.get_sample_metadata(slot)
                (out / f"{slot:03d}.pcm").write_bytes(data)
                save_json(out / f"{slot:03d}.json", {"node": node, "metadata": meta})
                total += len(data)
            manifest["sounds"]["downloaded"] = len(nodes)
            manifest["sounds"]["bytes"] = total
            build_pak(root)
        manifest["seconds"] = round(time.monotonic() - t_all, 1)
        save_json(root / "manifest.json", manifest)
        root.rename(final)
        manifest["path"] = str(final)
        return manifest


def build_pak(root: Path, device_version: str = "2.5.1", sku: str = "TE032AS001") -> Path:
    """A Sample-Tool-layout .pak from a backup directory (leading-slash entries; acceptance by TE's tool untested)."""
    import io
    import re
    import wave
    import zipfile

    out = root / "ep133-backup.pak"
    meta = {"info": "teenage engineering - pak file", "pak_version": 1, "pak_type": "user", "pak_release": "1.2.0", "device_name": "EP",
            "device_sku": sku, "device_version": device_version, "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime()),
            "author": "ko-bridge", "base_sku": sku}
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("/meta.json", json.dumps(meta, indent=1))
        for tar in sorted((root / "projects").glob("P*.tar")):
            zf.write(tar, f"/projects/{tar.name}")
        for pcm_path in sorted((root / "sounds").glob("*.pcm")):
            meta_path = pcm_path.with_suffix(".json")
            if not meta_path.exists():
                continue
            md = json.loads(meta_path.read_text())["metadata"]
            name = re.sub(r"[^A-Za-z0-9 _.-]", "_", str(md.get("name") or f"slot{pcm_path.stem}")).strip() or f"slot{pcm_path.stem}"
            buf = io.BytesIO()
            with wave.open(buf, "wb") as w:
                w.setnchannels(int(md.get("channels", 1)))
                w.setsampwidth(2)
                w.setframerate(int(md.get("samplerate", 46875)))
                w.writeframes(pcm_path.read_bytes())
            zf.writestr(f"/sounds/{int(pcm_path.stem):03d} {name}.wav", buf.getvalue())
    return out
