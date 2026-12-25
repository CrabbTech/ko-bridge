"""What the bridge does to the device, on the virtual one: sounds in and out with their refusals, project writes with the
checkpoint before and the comparison after, restores, and backups."""
import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from epsysex.sysex import EPSysExError
from epsysex.tar import member_payloads
from mcp.server.mcpserver.exceptions import ToolError

from ko_bridge import config as C
from ko_bridge import ep133
from ko_bridge import library as L
from ko_bridge import server as srv
from ko_bridge.ep133 import EP133
from ko_bridge.project import describe

from .virtual_ep133 import EMPTY_PROJECT, make_project, noise, pcm16, tone

PATTERN = {"group": "C", "number": 2, "bars": 1, "events": [{"pad": ".", "step": 0}, {"pad": ".", "step": 8, "velocity": 80}]}
PAD = {"group": "A", "pad": "1", "slot": 1}


@pytest.fixture
def wav(tmp_path) -> str:
    path = str(tmp_path / "a rather long file name.wav")
    sf.write(path, noise(0.1).astype(np.float32), 46875, subtype="PCM_16")
    return path


def _saved(isolated) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in (isolated / "backups" / "checkpoints").glob("*.tar")}


# ----------------------------------------------------------------------------- sounds

def test_upload_refuses_an_occupied_slot_without_the_exact_acknowledgement(virtual_device, wav):
    before = virtual_device.sounds[600].pcm
    for ack in (None, "", "yes", "overwrite sound 600", "OVERWRITE SOUND 60", "OVERWRITE SOUND 601", "OVERWRITE SOUND 600 "):
        with pytest.raises(ToolError, match="slot 600 is occupied.*OVERWRITE SOUND 600"):
            srv.upload_sound(wav, slot=600, acknowledge_overwrite=ack, wait=True)
        with pytest.raises(RuntimeError, match="slot 600 is occupied"):
            EP133().upload_sound(600, b"\0\0", "x", 46875, acknowledge_overwrite=ack)        # lists the slots itself
    assert virtual_device.sounds[600].pcm == before and virtual_device.calls("upload_sound") == []
    r = srv.upload_sound(wav, slot=600, name="new", acknowledge_overwrite="OVERWRITE SOUND 600", wait=True)
    assert r["replaced"] is True and r["identical"] is True and virtual_device.sounds[600].pcm != before
    assert virtual_device.sounds[600].metadata["name"] == "new" and L.Library().get(600)["name"] == "new"


def test_upload_takes_the_first_free_slot_from_600_and_reads_the_sound_back(virtual_device, wav):
    r = srv.upload_sound(wav, name="fresh", wait=True)
    assert (r["slot"], r["replaced"], r["identical"], r["frames"], r["channels"]) == (602, False, True, 4688, 1)
    assert virtual_device.names() == ["list_sounds", "upload_sound", "read_sound", "list_sounds"]
    assert srv.describe_sound(602)["name"] == "fresh" and 602 not in srv.list_sounds(refresh=False)["free_slots_600_plus"], "the cached list knows"


def test_upload_raises_when_the_sound_reads_back_differently(virtual_device, wav):
    virtual_device.alter_readback(sound=602)
    with pytest.raises(ToolError, match="slot 602 read back differently"):
        srv.upload_sound(wav, slot=602, wait=True)
    assert L.Library().get(602) is None, "a sound that failed its check does not enter the library"
    virtual_device.alter_readback(sound=603, change=lambda data: data[:-2])
    with pytest.raises(RuntimeError, match=r"slot 603 read back differently \(2 B vs 4 B written\)"):
        EP133().upload_sound(603, b"\1\0\2\0", "short", 46875)


def test_long_names_are_cut_to_sixteen_characters(virtual_device, wav):
    r = srv.upload_sound(wav, slot=602, wait=True)
    assert r["name"] == virtual_device.sounds[602].metadata["name"] == "a rather long fi"
    EP133().upload_sound(603, b"\0\0", "reverse_crash_1_bar", 46875)
    assert virtual_device.sounds[603].metadata["name"] == "reverse_crash_1_"
    EP133().upload_sound(604, b"\0\0", "", 46875)
    assert virtual_device.sounds[604].metadata["name"] == "slot 604"


def test_a_crate_goes_into_consecutive_free_slots(virtual_device, tmp_path):
    paths = []
    for i, hz in enumerate((220, 330, 440)):
        paths.append(str(tmp_path / f"chop {i}.wav"))
        sf.write(paths[-1], tone(hz, 0.05), 46875, subtype="PCM_16")
    virtual_device.put_sound(603, b"\0\0", "in the way")
    r = srv.upload_sounds(paths, wait=True)
    assert r["slots"] == [602, 604, 605] and all(u["identical"] and not u["replaced"] for u in r["uploaded"])
    assert [virtual_device.sounds[s].metadata["name"] for s in r["slots"]] == ["chop 0", "chop 1", "chop 2"]
    assert srv.upload_sounds(paths[:1], start_slot=990, wait=True)["slots"] == [990]
    with pytest.raises(ToolError, match="only 2 free slots from 998"):
        srv.upload_sounds(paths, start_slot=998, wait=True)


def test_delete_refuses_a_wrong_acknowledgement(virtual_device):
    for ack in ("", "please", "DELETE SOUND 60", "delete sound 600", "DELETE SOUND 601"):
        with pytest.raises(ToolError, match="destructive.*DELETE SOUND 600"):
            srv.delete_sound(600, acknowledge=ack)
    assert 600 in virtual_device.sounds and virtual_device.operations == []


@pytest.mark.parametrize("slot, factory", [(1, True), (599, True), (600, False)])
def test_delete_spares_the_factory_banks_unless_told_otherwise(virtual_device, slot, factory):
    virtual_device.put_sound(slot, pcm16(tone(440, 0.01)), "here")
    ack = f"DELETE SOUND {slot}"
    if factory:
        with pytest.raises(ToolError, match="factory banks 1-599"):
            srv.delete_sound(slot, acknowledge=ack)
        with pytest.raises(ToolError, match="destructive"):
            srv.delete_sound(slot, acknowledge="yes", allow_factory=True)
        assert slot in virtual_device.sounds and virtual_device.operations == []
    assert srv.delete_sound(slot, acknowledge=ack, allow_factory=factory)["deleted"] is True
    assert slot not in virtual_device.sounds


def test_delete_forgets_the_slot_in_the_library(virtual_device, wav):
    srv.upload_sound(wav, slot=602, wait=True)
    srv.upload_sound(wav, slot=603, wait=True)
    srv.delete_sound(602, acknowledge="DELETE SOUND 602")
    assert L.Library().get(602) is None and L.Library().get(603) is not None
    assert 602 in srv.list_sounds(refresh=False)["free_slots_600_plus"]


def test_sync_brings_the_library_in_line_with_the_device(virtual_device):
    out = srv.sync_library(wait=True)
    assert out["added"] == sorted(virtual_device.sounds) and out["forgotten"] == []
    assert L.Library().get(500)["channels"] == 2 and L.Library().get(601)["samplerate"] == 26250 and L.Library().get(1)["name"] == "test kick"
    del virtual_device.sounds[600]
    assert srv.sync_library(wait=True)["forgotten"] == [600] and L.Library().get(600) is None


def test_a_sound_the_library_lacks_is_filed_before_it_is_replaced(virtual_device, wav):
    old = virtual_device.sounds[601]                    # 26,250 Hz, never indexed
    r = srv.upload_sound(wav, slot=601, acknowledge_overwrite="OVERWRITE SOUND 601", wait=True)
    names = virtual_device.names()
    assert names.index("read_sound") < names.index("upload_sound")
    kept = L.Library().get(r["kept_copy"]["library_id"])
    assert kept["slot"] is None and kept["name"] == "test tone low" and kept["samplerate"] == 26250 and kept["source"]["path"] == r["kept_copy"]["file"]
    assert r["kept_copy"]["note"] == f'load_sound("{kept["id"]}", slot=601, samplerate=26250, mono=True, acknowledge_overwrite="OVERWRITE SOUND 601") puts it back'
    srv.load_sound(kept["id"], slot=601, samplerate=26250, mono=True, acknowledge_overwrite="OVERWRITE SOUND 601", wait=True)
    assert virtual_device.sounds[601].pcm == old.pcm and virtual_device.sounds[601].metadata["name"] == "test tone low", "sample for sample"


@pytest.mark.parametrize("known", [False, True])
def test_a_deleted_sound_stays_in_the_library(virtual_device, isolated, known):
    pcm = virtual_device.sounds[500].pcm                # stereo
    if known:
        srv.sync_library(wait=True)
        srv.tag_sound("500", add=["favourite"])
    done = len(virtual_device.operations)
    out = srv.delete_sound(500, acknowledge="DELETE SOUND 500", allow_factory=True)
    assert out["deleted"] and ("read_sound" in virtual_device.names()[done:]) is not known, "read only when the library lacks it"
    lib = L.Library()
    rec = lib.get(out["kept_copy"]["library_id"])
    assert lib.get(500) is None and rec["slot"] is None and rec["channels"] == 2 and rec["user_tags"] == (["favourite"] if known else [])
    assert not list((isolated / "library" / "pcm").glob("slot-500*")), "no file without a record"
    assert srv.load_sound(rec["id"], slot=500, mono=False, wait=True)["identical"] and virtual_device.sounds[500].pcm == pcm
    again = srv.delete_sound(500, acknowledge="DELETE SOUND 500", allow_factory=True)
    assert again["kept_copy"]["library_id"] == rec["id"] and len([r for r in L.Library().records.values() if r["slot"] is None]) == 1, "one record, not one per round"


@pytest.mark.parametrize("change", ["length", "content", "file gone"])
def test_a_record_that_is_not_what_the_slot_holds_is_read_again(virtual_device, change):
    srv.sync_library(wait=True)
    srv.tag_sound("600", add=["the old one"])
    new = virtual_device.sounds[600].pcm
    if change == "file gone":
        os.remove(L.Library().get(600)["source"]["path"])
    else:                                               # resampled at the device: the library has not seen it
        new = pcm16(tone(330, 0.2 if change == "content" else 0.1))
        virtual_device.put_sound(600, new, "resampled")
    out = srv.delete_sound(600, acknowledge="DELETE SOUND 600")
    assert sf.read(out["kept_copy"]["file"], dtype="int16")[0].tobytes() == new
    assert out["kept_copy"]["name"] == ("test tone" if change == "file gone" else "resampled") and L.Library().get(out["kept_copy"]["library_id"])["user_tags"] == []


def test_without_the_copy_nothing_is_replaced_or_deleted(virtual_device, wav):
    before = virtual_device.sounds[600].pcm
    for call in (lambda: srv.delete_sound(600, acknowledge="DELETE SOUND 600"),
                 lambda: srv.upload_sound(wav, slot=600, acknowledge_overwrite="OVERWRITE SOUND 600", wait=True)):
        virtual_device.fail_next("read_sound", EPSysExError("timed out"))
        with pytest.raises(ToolError, match="slot 600 was left as it is.*timed out"):
            call()
    assert virtual_device.sounds[600].pcm == before and not {"delete_sound", "upload_sound"} & set(virtual_device.names())


def test_a_replacement_that_fails_says_where_the_old_sound_is(virtual_device, wav):
    virtual_device.interrupt_next("upload_sound")
    with pytest.raises(ToolError, match=r"timed out.*What slot 600 held before is in the library: load_sound\(\"wav-"):
        srv.upload_sound(wav, slot=600, acknowledge_overwrite="OVERWRITE SOUND 600", wait=True)


def test_a_library_sound_on_the_device_keeps_what_is_known_about_it(virtual_device, wav):
    rid = srv.import_sounds([wav], tags=["Dusty"], origin="a tape")["sounds"][0]["id"]
    lib = L.Library()
    lib.records[rid].update(description="a hiss from a tape", category="texture", label_source="brief")
    lib.save()
    for r in (srv.load_sound(rid, wait=True), srv.upload_sound(L.Library().get(rid)["source"]["path"], normalize_dbfs=-3.0, wait=True)):
        rec = L.Library().get(r["slot"])
        assert (rec["description"], rec["category"], rec["user_tags"], rec["source"]["origin"]) == ("a hiss from a tape", "texture", ["Dusty"], "a tape")
    assert srv.delete_sound(602, acknowledge="DELETE SOUND 602")["kept_copy"]["library_id"] == rid
    other = srv.delete_sound(603, acknowledge="DELETE SOUND 603")["kept_copy"]["library_id"]
    assert other != rid and L.Library().get(other)["description"] == "a hiss from a tape", "normalised, so another sound"


# ----------------------------------------------------------------------------- project writes

def _chop(project):
    path = C.file_path("in", "loop.wav")
    sf.write(path, np.concatenate([noise(0.25, seed=i) for i in range(8)]), 46875, subtype="PCM_16")
    return srv.chop_sample(path, source_bpm=120.0, project=project, wait=True)


WRITES = {
    "write_project": lambda p: srv.write_project(p, {"bpm": 99, "pads": [PAD]}, wait=True),
    "assign_pads": lambda p: srv.assign_pads(p, [PAD], wait=True),
    "write_pattern": lambda p: srv.write_pattern(p, PATTERN, wait=True),
    "chop_sample": _chop,
}


@pytest.mark.parametrize("tool", WRITES)
def test_every_project_write_saves_the_previous_archive_first(virtual_device, isolated, tool):
    previous = virtual_device.projects[1]
    at_write = []
    virtual_device.before("write_project_archive", lambda op: at_write.append((op.args["project"], _saved(isolated))))
    WRITES[tool](1)
    names = virtual_device.names()
    assert names.index("read_project_archive") < names.index("write_project_archive") < names.index("reload_project")
    (project, saved), = at_write
    assert project == 1 and previous in saved.values(), "the slot's archive is on disk before the device is written"
    assert all(data == previous and "-P01-before-" in name for name, data in saved.items())
    assert virtual_device.projects[1] != previous and virtual_device.active == 1
    assert {Path(c["path"]).name for c in srv.list_checkpoints(1)} == set(saved) and srv.list_checkpoints(2) == []


def test_an_archive_the_caller_has_read_becomes_the_checkpoint(virtual_device):
    ep, previous, tar = EP133(), virtual_device.projects[1], make_project(scenes=4)
    r = ep.write_project(1, tar, "own", base=previous)
    assert Path(r["checkpoint"]).read_bytes() == previous and r["identical"] and virtual_device.projects[1] == tar
    assert virtual_device.names() == ["write_project_archive", "read_project_archive", "reload_project"], "no second read before the write"


def test_a_restore_is_checkpointed_itself(virtual_device, isolated):
    original = virtual_device.projects[1]
    ckpt = srv.write_project(1, {"bpm": 99}, wait=True)["checkpoint"]
    written = virtual_device.projects[1]
    at_write = []
    virtual_device.before("write_project_archive", lambda op: at_write.append(_saved(isolated)))
    r = srv.restore_checkpoint(1, ckpt)
    assert r["identical"] is True and r["restored_from"] == os.path.realpath(ckpt) and virtual_device.projects[1] == original
    assert written in at_write[0].values(), "what the restore replaces is saved as well"


def test_a_write_changes_what_it_names_and_nothing_else(virtual_device):
    before = member_payloads(virtual_device.projects[1])
    r = srv.write_project(1, {"bpm": 99, "pads": [PAD]}, wait=True)
    after = member_payloads(virtual_device.projects[1])
    assert {n for n in after if after[n] != before.get(n)} == {"settings", "pads/a/p07"} and set(after) == set(before)
    assert r["identical"] and r["changes"] == {"pads": ["A:1"], "scenes": {"before": 3, "after": 3}, "bpm": {"before": 126.0, "after": 99.0}}
    assert "project_after" not in r and "document" not in r
    assert describe(virtual_device.projects[1])["pads"]["A:1"]["trim_end"] == virtual_device.sounds[1].frames, "the whole sample, looked up on the device"


@pytest.mark.parametrize("tool", ["write_project", "assign_pads", "write_pattern"])
def test_a_write_raises_when_the_project_reads_back_differently(virtual_device, isolated, tool):
    previous = virtual_device.projects[1]
    virtual_device.alter_readback(project=1)
    with pytest.raises(ToolError, match="project 1 read back differently after the write") as ex:
        WRITES[tool](1)
    named = [data for name, data in _saved(isolated).items() if name in str(ex.value)]
    assert named == [previous], "the error names the checkpoint that undoes it"


def test_an_interrupted_write_can_be_undone(virtual_device, isolated):
    previous = virtual_device.projects[1]
    virtual_device.interrupt_next("write_project_archive", keep=0.3)
    with pytest.raises(ToolError, match="timed out"):
        srv.write_project(1, {"bpm": 99}, wait=True)
    assert len(virtual_device.projects[1]) < len(previous) and virtual_device.projects[1] != previous, "the slot holds a part of a file"
    assert "reload_project" not in virtual_device.names()
    name = next(name for name, data in _saved(isolated).items() if data == previous)
    assert srv.restore_checkpoint(1, str(isolated / "backups" / "checkpoints" / name))["identical"] and virtual_device.projects[1] == previous


@pytest.mark.parametrize("write", [lambda pad: srv.assign_pads(9, [pad], wait=True), lambda pad: srv.write_project(9, {"pads": [PAD, pad]}, wait=True)],
                         ids=["assign_pads", "write_project"])
@pytest.mark.parametrize("trim", [{}, {"trim_end": 100}], ids=["whole sample", "own trim"])
def test_a_pad_on_an_empty_sound_slot_is_refused_before_any_write(virtual_device, write, trim):
    with pytest.raises(ToolError, match=r"sound slots \[777\] are empty on the device"):
        write({"group": "D", "pad": "9", "slot": 777, **trim})
    assert virtual_device.calls("write_project_archive") == [] and virtual_device.projects[9] == EMPTY_PROJECT
    assert srv.assign_pads(9, [{"group": "D", "pad": "9", "slot": 0, "trim_end": 1}], wait=True)["identical"], "slot 0 clears a pad"


def test_a_trim_past_the_end_is_refused_and_one_to_the_end_survives(virtual_device):
    frames = virtual_device.sounds[600].frames
    pad = {"group": "C", "pad": "0", "slot": 600, "trim_start": 1000}
    r = srv.assign_pads(9, [pad], wait=True)
    assert r["identical"] and describe(virtual_device.projects[9])["pads"]["C:0"]["trim_end"] == frames - 1000
    with pytest.raises(ToolError, match="beyond the end"):
        srv.assign_pads(9, [{**pad, "trim_start": frames}], wait=True)
    with pytest.raises(ToolError, match="exceeds|read back differently"):    # the device would reset the pad: never reported as written
        srv.assign_pads(9, [{**pad, "trim_end": frames}], wait=True)


def test_select_project_cycles_only_when_the_project_is_active_already(virtual_device):
    out = srv.select_project(9)
    assert (out["was_active"], virtual_device.active, virtual_device.activations) == (2, 9, [9])
    out = srv.select_project(9)
    assert out["was_active"] == 9 and virtual_device.active == 9 and virtual_device.activations == [9, 1, 9]


# ----------------------------------------------------------------------------- restoring

def test_restore_refuses_a_path_outside_the_checkpoint_folder(virtual_device, isolated, tmp_path):
    srv.write_project(1, {"bpm": 99}, wait=True)
    folder = isolated / "backups" / "checkpoints"
    outside = tmp_path / "elsewhere.tar"
    outside.write_bytes(make_project(scenes=1))
    sibling = isolated / "backups" / "checkpoints-not" / "x.tar"
    sibling.parent.mkdir()
    sibling.write_bytes(outside.read_bytes())
    (folder / "link.tar").symlink_to(outside)
    done = len(virtual_device.operations)
    for path in (outside, sibling, folder / ".." / "checkpoints-not" / "x.tar", folder / "link.tar", folder):
        with pytest.raises(ToolError, match="checkpoints live under"):
            srv.restore_checkpoint(1, str(path))
    assert len(virtual_device.operations) == done, "refused before the device is asked anything"


def test_restore_without_a_name_undoes_the_last_write_of_that_slot(virtual_device):
    srv.write_project(9, {"pads": [PAD]}, wait=True)
    before_last = virtual_device.projects[9]
    srv.write_project(9, {"pads": [{**PAD, "amplitude": 50}]}, wait=True)
    srv.write_project(1, {"bpm": 99}, wait=True)                       # a newer checkpoint, of another slot
    r = srv.restore_checkpoint(9)
    assert r["identical"] and virtual_device.projects[9] == before_last != EMPTY_PROJECT


def test_restore_without_a_name_needs_a_checkpoint_of_that_slot(virtual_device):
    srv.write_project(1, {"bpm": 99}, wait=True)
    with pytest.raises(ToolError, match="no checkpoint for project 9"):
        srv.restore_checkpoint(9)
    assert virtual_device.projects[9] == EMPTY_PROJECT


# ----------------------------------------------------------------------------- backup

def test_a_backup_holds_everything_and_ends_with_the_manifest(virtual_device, isolated):
    out = srv.backup_device(wait=True)
    root = Path(out["path"])
    assert root.parent == isolated / "backups"
    assert {p.name: p.read_bytes() for p in (root / "projects").iterdir()} == {f"P{n:02d}.tar": tar for n, tar in virtual_device.projects.items()}
    for slot, sound in virtual_device.sounds.items():
        assert (root / "sounds" / f"{slot:03d}.pcm").read_bytes() == sound.pcm
        saved = json.loads((root / "sounds" / f"{slot:03d}.json").read_text())
        assert saved["metadata"] == sound.metadata and saved["node"]["id"] == slot
    assert len(list((root / "sounds").iterdir())) == 2 * len(virtual_device.sounds) and (root / "ep133-backup.pak").is_file()
    manifest = json.loads((root / "manifest.json").read_text())
    assert set(manifest["projects"]) == {str(n) for n in range(1, 10)}
    assert manifest["sounds"]["downloaded"] == manifest["sounds"]["count"] == len(virtual_device.sounds)
    assert manifest["sounds"]["bytes"] == sum(len(s.pcm) for s in virtual_device.sounds.values())
    newest = max((p for p in root.rglob("*") if p.is_file()), key=lambda p: p.stat().st_mtime_ns)
    assert newest.name == "manifest.json", "its presence says the backup is complete"


def test_a_backup_of_the_projects_alone(virtual_device):
    out = srv.backup_device(sounds=False, wait=True)
    root = Path(out["path"])
    assert len(list((root / "projects").iterdir())) == 9 and not (root / "sounds").exists() and (root / "manifest.json").is_file()
    assert out["sounds"]["downloaded"] == 0 and virtual_device.calls("read_sound") == []


@pytest.mark.parametrize("operation, after", [("read_project_archive", 4), ("list_sounds", 0), ("read_sound", 3), ("get_sample_metadata", 6)])
def test_an_interrupted_backup_has_no_manifest(virtual_device, isolated, operation, after):
    virtual_device.fail_next(operation, EPSysExError("timed out waiting for response"), after=after)
    with pytest.raises(ToolError, match="timed out"):
        srv.backup_device(wait=True)
    root, = [p for p in (isolated / "backups").iterdir() if p.name != "checkpoints"]
    assert root.name.endswith(".partial") and (root / "projects" / "P01.tar").is_file() and not (root / "manifest.json").exists()
    with pytest.raises(ToolError, match="no complete backup"):
        srv.rebuild_library()
    with pytest.raises(ToolError, match="is not a complete backup"):
        srv.rebuild_library(str(root))


def test_a_backup_without_its_manifest_never_gets_its_final_name(virtual_device, isolated, monkeypatch):
    save = ep133.save_json

    def full_disk(path, data):
        if Path(path).name == "manifest.json":
            raise OSError("no space left on device")
        return save(path, data)
    monkeypatch.setattr(ep133, "save_json", full_disk)
    with pytest.raises(ToolError, match="no space left"):
        srv.backup_device(wait=True)
    root, = [p for p in (isolated / "backups").iterdir() if p.name != "checkpoints"]
    assert root.name.endswith(".partial") and (root / "ep133-backup.pak").is_file(), "everything else is in it"
    with pytest.raises(ToolError, match="no complete backup"):
        srv.rebuild_library()


def test_the_library_is_rebuilt_from_the_newest_complete_backup(virtual_device, isolated):
    good = Path(srv.backup_device(wait=True)["path"])
    virtual_device.fail_next("read_sound", EPSysExError("timed out"), after=2)
    with pytest.raises(ToolError, match="timed out"):
        srv.backup_device(wait=True)
    srv.backup_device(sounds=False, wait=True)
    backups = isolated / "backups"
    cut = backups / "20990101-000000"                        # as an earlier version left one: sounds, and no manifest
    (cut / "sounds").mkdir(parents=True)
    assert srv.rebuild_library()["backup"] == str(good) and len(L.Library().records) == len(virtual_device.sounds)
    with pytest.raises(ToolError, match="no manifest.json, so it was cut short"):
        srv.rebuild_library(str(cut))
    (cut / "manifest.json").write_text(json.dumps({"sounds": {"count": 7, "total_bytes": 1}}))       # the shape of scripts/backup_projects.py
    with pytest.raises(ToolError, match="lists 7 sounds, and nothing says"):
        srv.rebuild_library(str(cut))
    assert srv.rebuild_library()["backup"] == str(good)
    (cut / "sounds-summary.json").write_text("{}")
    assert srv.rebuild_library()["backup"] == str(cut)


# ----------------------------------------------------------------------------- what a write leaves alone, and undoing it

def test_write_pattern_keeps_the_other_scenes_and_the_song(virtual_device):
    before = describe(virtual_device.projects[1])
    srv.write_pattern(1, {**PATTERN, "number": 9}, wait=True)
    after = describe(virtual_device.projects[1])
    assert after["scenes"][0]["patterns"] == {"A": 1, "B": 1, "C": 9, "D": 1}
    assert len(after["scenes"]) == 3 and after["scenes"][1:] == before["scenes"][1:]
    assert after["song"] == [1, 2, 3]


def test_write_pattern_without_set_scene_leaves_the_scenes_alone(virtual_device):
    before = member_payloads(virtual_device.projects[1])["scenes"]
    srv.write_pattern(1, {**PATTERN, "number": 9}, set_scene=False, wait=True)
    assert member_payloads(virtual_device.projects[1])["scenes"] == before


def test_restoring_twice_without_a_name_stays_at_the_state_before_the_last_write(virtual_device):
    srv.write_project(9, {"pads": [PAD]}, wait=True)
    before_b = member_payloads(virtual_device.projects[9])
    srv.write_project(9, {"pads": [{**PAD, "amplitude": 50}, {**PAD, "pad": "2"}]}, wait=True)
    after_b = member_payloads(virtual_device.projects[9])
    r = srv.restore_checkpoint(9)
    first = virtual_device.projects[9]
    again = srv.restore_checkpoint(9)
    assert member_payloads(first) == {**before_b, "pads/a/p08": after_b["pads/a/p08"]} and virtual_device.projects[9] == first
    assert r["left_in_place"] == again["left_in_place"] == ["pads/a/p08"] and "the pads, scenes and settings among them still apply" in r["note"]
    assert (r["changed"], again["changed"], r["identical"]) == (True, False, False)


def test_a_restore_without_a_name_never_takes_a_failed_readback(virtual_device):
    previous = virtual_device.projects[1]
    virtual_device.alter_readback(project=1)
    with pytest.raises(ToolError, match="read back differently"):
        srv.write_project(1, {"bpm": 99}, wait=True)
    srv.restore_checkpoint(1)
    assert virtual_device.projects[1] == previous


def test_the_device_is_not_reloaded_onto_an_archive_that_failed_its_check(virtual_device):
    virtual_device.alter_readback(project=1)
    with pytest.raises(ToolError, match="read back differently"):
        srv.write_project(1, {"bpm": 99}, wait=True)
    assert "reload_project" not in virtual_device.names() and virtual_device.active == 2
