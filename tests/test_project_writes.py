"""What a project write changes and what it leaves alone, what it reports, and how it is undone: on synthetic archives and on
the virtual device, checked on the bytes."""
import json
from pathlib import Path

import pytest
from epsysex.sysex import EPSysExError
from epsysex.tar import build_archive, iter_members, member_payloads, patch_member_in_place
from mcp.server.mcpserver.exceptions import ToolError

from ko_bridge import project as PJ
from ko_bridge import server as srv
from ko_bridge.ep133 import EP133, NotReloaded, WriteNotVerified, checkpoint_kind

from .virtual_ep133 import ALL_PADS, EMPTY_PROJECT, flip_last_file, make_project, over_active, sparse

CURSOR, SONG = 7 + 99 * 6 + 3, 7 + 99 * 6 + 11        # offsets in the scenes member: the cursor byte, the song's length and entries
HIT = {"pad": ".", "step": 0}


def _compiled(spec: dict, base: bytes) -> tuple[bytes, dict]:
    tar, _doc, account = PJ.compile_spec(PJ.ProjectSpec.model_validate(spec), base, {})
    return tar, account


def _scenes(tar: bytes) -> bytes:
    return member_payloads(tar)["scenes"]


def _patched(tar: bytes, *changes: tuple[int, bytes]) -> bytes:
    sc = bytearray(_scenes(tar))
    for at, data in changes:
        sc[at: at + len(data)] = data
    return patch_member_in_place(tar, "scenes", bytes(sc))


def _chunk(n: int) -> int:
    return 7 + (n - 1) * 6


@pytest.fixture
def song() -> bytes:
    """Three scenes, a song of three steps, the cursor on scene 2, scene 3 in 3/4, and behind the song a byte of an older,
    longer one, as device archives have."""
    tar = make_project(scenes=3, song=[3, 1, 2], current_scene=2, bpm=126.0)
    return _patched(tar, (_chunk(3) + 4, b"\3"), (SONG + 4, b"\1"))


@pytest.fixture
def gapped() -> bytes:
    """Scenes 1 and 3 defined, scene 2 not."""
    return _patched(make_project(scenes=3, song=[1, 3]), (_chunk(2), bytes(4)))


# ----------------------------------------------------------------------------- the scenes member

def test_patterns_alone_leave_the_scenes_member_alone(song):
    tar, account = _compiled({"patterns": [{"group": "C", "number": 9, "events": [HIT]}]}, song)
    before, after = member_payloads(song), member_payloads(tar)
    assert {n for n in after if after[n] != before.get(n)} == {"patterns/c09"} and set(before) <= set(after)
    assert account == {"patterns": [{"pattern": "C09", "events": 1, "change": "new"}], "scenes": {"before": 3, "after": 3}}


@pytest.mark.parametrize("base", [EMPTY_PROJECT, make_project(scenes=0), _patched(make_project(scenes=1), (_chunk(1), bytes(4)))],
                         ids=["empty", "no scenes member", "no scene defined"])
def test_patterns_in_a_slot_without_a_scene_get_scene_one(base):
    tar, account = _compiled({"patterns": [{"group": "C", "number": 2, "events": [HIT]}]}, base)
    d = PJ.describe(tar)
    assert [s["patterns"] for s in d["scenes"]] == [{"A": 1, "B": 1, "C": 2, "D": 1}] and (d["song"], d["scene_cursor"]) == ([1], 1)
    assert account["scenes"] == {"before": 0, "after": 1, "added": [1]}


def test_scene_changes_the_named_groups_of_scene_one_only(song):
    tar, account = _compiled({"patterns": [{"group": "C", "number": 9, "events": [HIT]}], "scene": {"patterns": {"C": 9, "A": 7}}}, song)
    old, new = _scenes(song), _scenes(tar)
    assert {i: new[i] for i in range(712) if new[i] != old[i]} == {_chunk(1): 7, _chunk(1) + 2: 9}
    assert PJ.describe(tar)["patterns"]["A07"]["events"] == [], "a pattern that did not exist becomes a silent one"
    assert account["scenes"] == {"before": 3, "after": 3, "changed": [1]} and "song" not in account and "scene_cursor" not in account
    assert _scenes(_compiled({"scene": {"patterns": {"C": 3}}}, _patched(song, (_chunk(1) + 4, b"\7\x08")))[0])[_chunk(1) + 4:_chunk(2)] == b"\7\x08", \
        "a time signature that is not given stays"
    timed, account = _compiled({"scene": {"patterns": {"C": 1}, "time_signature": [6, 8]}}, song)
    assert _scenes(timed)[_chunk(1):_chunk(2)] == bytes([1, 1, 1, 1, 6, 8]) and "scene 1 (6/8)" in account["time_signature"]
    with pytest.raises(ValueError, match="time_signature"):
        _compiled({"scene": {"patterns": {"C": 1}, "time_signature": [0, 4]}}, song)


def test_scenes_replaces_the_list(song):
    tar, account = _compiled({"scenes": [{"patterns": {"A": 3}}]}, song)
    d = PJ.describe(tar)
    assert [s["patterns"] for s in d["scenes"]] == [{"A": 3, "B": 1, "C": 1, "D": 1}] and (d["song"], d["scene_cursor"]) == ([1], 1)
    assert account["scenes"] == {"before": 3, "after": 1, "changed": [1], "removed": [2, 3]}
    assert account["song"] == {"before": [3, 1, 2], "after": [1]} and account["scene_cursor"] == {"before": 2, "after": 1}


def test_the_cursor_and_the_song_are_moved_alone(song):
    old = _scenes(song)
    new = _scenes(_compiled({"current_scene": 3}, song)[0])
    assert [i for i in range(712) if new[i] != old[i]] == [CURSOR] and new[CURSOR] == 3
    tar, account = _compiled({"song": [2, 2]}, song)
    assert _scenes(tar)[:SONG] == old[:SONG] and _scenes(tar)[SONG:SONG + 5] == bytes([2, 2, 2, 0, 0]), "the cursor stays"
    assert account == {"scenes": {"before": 3, "after": 3}, "song": {"before": [3, 1, 2], "after": [2, 2]}}
    tar, _account = _compiled({"song": [1], "current_scene": 1, "patterns": [{"group": "A", "number": 9}]}, song)
    assert _scenes(tar)[7:CURSOR] == old[7:CURSOR] and PJ.describe(tar)["song"] == [1] and PJ.describe(tar)["scene_cursor"] == 1
    for spec in ({"song": [4]}, {"current_scene": 4}):
        with pytest.raises(ValueError, match=r"names scene 4, which is not one of the project's scenes \(1, 2, 3\)"):
            _compiled(spec, song)
        with pytest.raises(ValueError, match="needs a project that already has scenes"):
            _compiled(spec, EMPTY_PROJECT)
    with pytest.raises(ValueError, match="at most 99 positions"):
        _compiled({"song": [1] * 100}, song)


def test_a_gap_in_the_scenes_loses_nothing(gapped):
    old = _scenes(gapped)
    assert _scenes(_compiled({"patterns": [{"group": "C", "number": 9}]}, gapped)[0]) == old
    new = _scenes(_compiled({"scene": {"patterns": {"D": 3}}}, gapped)[0])
    assert [i for i in range(712) if new[i] != old[i]] == [_chunk(1) + 3]
    moved = _scenes(PJ.with_cursor(gapped, 3))
    assert [i for i in range(712) if moved[i] != old[i]] == [CURSOR] and moved[CURSOR] == 3
    for spec in ({"song": [2]}, {"current_scene": 2}):
        with pytest.raises(ValueError, match=r"names scene 2, .* \(1, 3\)"):
            _compiled(spec, gapped)
    with pytest.raises(ValueError, match=r"there is no scene 2 \(defined: 1, 3\)"):
        PJ.need_scene(gapped, 2)


def test_reading_the_scene_list_refuses_a_gap(song, gapped):
    scenes, order = PJ.scenes_from_base(song)
    assert [s.patterns for s in scenes] == [dict.fromkeys("ABCD", n) for n in (1, 2, 3)] and order == [3, 1, 2]
    assert scenes[2].time_signature == [3, 4] and PJ.scenes_from_base(EMPTY_PROJECT) == ([], [])
    with pytest.raises(ValueError, match="scene 2 is not defined but scene 3 is"):
        PJ.scenes_from_base(gapped)


def test_a_part_of_an_archive_is_no_base(song):
    for keep in (0.05, 0.3, 0.7, 0.99):
        with pytest.raises(ValueError, match="only a part of a project archive"):
            _compiled({"bpm": 100}, song[: int(len(song) * keep)])
    assert PJ.is_whole(song) and PJ.is_whole(EMPTY_PROJECT) and not PJ.is_whole(b"")


# ----------------------------------------------------------------------------- the account

def test_the_account_says_what_the_write_did(song):
    spec = {"bpm": 100, "pads": [{"group": "B", "pad": "enter", "slot": 600, "trim_end": 10}], "fx": {"type": "delay", "x": 0.5},
            "patterns": [{"group": "A", "number": 1, "events": [HIT, {"pad": "1", "step": 4}]}, {"group": "B", "number": 5, "events": [HIT]}],
            "scenes": [{"patterns": {"B": 5}}, {}]}
    account = _compiled(spec, song)[1]
    assert account.pop("fx")["after"]["type"] == "delay"
    assert account == {"pads": ["B:enter"], "patterns": [{"pattern": "A01", "events": 2, "change": "replaced"}, {"pattern": "B05", "events": 1, "change": "new"}],
                       "scenes": {"before": 3, "after": 2, "changed": [1], "removed": [3]}, "song": {"before": [3, 1, 2], "after": [1]},
                       "bpm": {"before": 126.0, "after": 100.0}}, "scene 3 is gone and the song with it, scene 2 is not and keeps the cursor"


def test_the_account_reports_what_happened_and_not_what_was_asked(song):
    spec = {"bpm": 100, "patterns": [{"group": "A", "number": 1, "events": [HIT]}], "pads": [{"group": "A", "pad": "1", "slot": 1, "trim_end": 5}]}
    once = _compiled(spec, song)[0]
    assert _compiled(spec, once)[1] == {"scenes": {"before": 3, "after": 3}}, "the same write again changes nothing"
    assert _compiled({"pads": [{"group": "A", "pad": "1", "slot": 0}]}, once)[1]["pads_cleared"] == ["A:1"]
    account = _compiled({"fx": {"type": "off", "sidechain_destinations": ["B"], "output_compressor_drive": 0.2}}, once)[1]
    assert account["sidechain"]["after"]["destinations"] == ["B"] and account["output_compressor"]["after"]["drive"] == 0.2 and "fx" not in account
    assert _compiled({"fader_bases": [{"group": "A", "parameter": "level", "value": 0.2}]}, once)[1]["fader_bases"] == {"before": {}, "after": {"A": {"level": 0.2}}}


def test_the_account_is_of_what_the_slot_holds_after_the_write(song):
    assert PJ.changes(song, song) == {"scenes": {"before": 3, "after": 3}}
    account = PJ.changes(song, make_project(scenes=1, song=[1], current_scene=1, bpm=100.0))
    assert account == {"scenes": {"before": 3, "after": 1, "removed": [2, 3]}, "song": {"before": [3, 1, 2], "after": [1]},
                       "scene_cursor": {"before": 2, "after": 1}, "bpm": {"before": 126.0, "after": 100.0}}
    fewer = _compiled({"scenes": [{"patterns": {"A": 1}}]}, song)[0]
    assert set(member_payloads(song)) <= set(member_payloads(fewer)), "a compiled archive holds every file of its base, so it is what the slot holds then"


def test_whether_a_slot_holds_an_archive(song):
    more = _compiled({"patterns": [{"group": "C", "number": 9, "events": [HIT]}]}, song)[0]
    assert PJ.holds(song, song) == (True, []) and PJ.holds(more, song) == (True, ["patterns/c09"])
    assert PJ.holds(song, more) == (False, []) and PJ.holds(flip_last_file(more), song)[0] is False
    assert PJ.holds(song, EMPTY_PROJECT) == (True, list(member_payloads(song)))
    for broken in (more[:-1] + b"\1", more[: len(more) // 2], b"", b"\xff" * 2048):
        assert PJ.holds(broken, song)[0] is False, "not a whole archive"


def test_write_pattern_says_which_scene_the_cursor_is_on(virtual_device, song):
    pattern = {"group": "C", "number": 9, "events": [HIT]}
    assert "cursor is on scene 1, so play_pattern() plays" in srv.write_pattern(1, pattern, wait=True)["scene_note"]
    virtual_device.projects[1] = song
    assert "cursor is on scene 2, which play_pattern() plays: play_pattern(scene=1) plays" in srv.write_pattern(1, pattern, wait=True)["scene_note"]
    assert "scene_note" not in srv.write_pattern(1, pattern, set_scene=False, wait=True)


def test_the_results_stay_short(virtual_device):
    ids = [(g, n) for g in "ABCD" for n in range(1, 9)][:30]
    patterns = [{"group": g, "number": n, "bars": 2, "events": [{"pad": p, "step": s} for s in range(32) for p in (".", "0", "1")]} for g, n in ids]
    first = srv.write_project(1, {"patterns": patterns}, wait=True)
    assert len(first["changes"]["patterns"]) == 30
    others = [srv.write_pattern(1, {**patterns[0], "number": 40}, wait=True), srv.assign_pads(1, [{"group": "A", "pad": "1", "slot": 1}], wait=True)]
    assert max(len(json.dumps(r)) for r in (first, *others)) < 4000
    assert all(Path(r["checkpoint"]).is_file() and r["write_seconds"] >= 0 and "document" not in r and "project_after" not in r for r in (first, *others))


# ----------------------------------------------------------------------------- a write that fails

def _readbacks(isolated) -> list[Path]:
    return sorted((isolated / "backups" / "checkpoints" / "readback").glob("*"))


def test_a_differing_readback_takes_the_write_back(virtual_device, isolated):
    previous = virtual_device.projects[1]
    virtual_device.alter_readback(project=1)
    with pytest.raises(ToolError, match="WriteNotVerified: project 1 read back differently after the write") as ex:
        srv.write_project(1, {"bpm": 99}, wait=True)
    assert virtual_device.projects[1] == previous and "reload_project" not in virtual_device.names()
    sent = [c["data"] for c in virtual_device.calls("write_project_archive")]
    saved, = _readbacks(isolated)
    assert len(sent) == 2 and sent[1] == previous and saved.read_bytes() == flip_last_file(sent[0])
    ckpt, = srv.list_checkpoints(1, kind=None)
    assert "back on its previous archive, verified" in str(ex.value) and str(saved) in str(ex.value) and ckpt["path"] in str(ex.value)
    with pytest.raises(ToolError, match="checkpoints live under"):
        srv.restore_checkpoint(1, str(saved))


@pytest.mark.parametrize("change", [flip_last_file, lambda tar: tar[:-1] + b"\1", lambda tar: tar[: len(tar) // 2],
                                    lambda tar: build_archive([{"name": n, "payload": p} for n, p in member_payloads(tar).items() if n != "patterns/c09"])],
                         ids=["a byte of a file", "the end mark", "cut short", "a file missing"])
def test_after_a_failed_check_the_previous_archive_is_back(virtual_device, song, change):
    for active in (2, 1):
        virtual_device.projects[1], virtual_device.active = song, active
        virtual_device.alter_readback(project=1, change=change)
        with pytest.raises(ToolError, match="read back differently.*The slot is back on its previous archive, verified") as ex:
            srv.write_pattern(1, {"group": "C", "number": 9, "events": [HIT]}, bpm=99, wait=True)
        assert virtual_device.projects[1] == song and "reload_project" not in virtual_device.names()
        assert srv.list_checkpoints(1)[-1]["path"] in str(ex.value)


def test_after_a_failed_check_the_pads_the_active_project_keeps_are_named(virtual_device):
    ep, few = EP133(), sparse(make_project(scenes=1), "pads/a/p01", "patterns/a01")
    path = ep.checkpoint_of(9, few, "few")
    virtual_device.projects[9], virtual_device.active = few, 9
    virtual_device.alter_readback(project=9)
    with pytest.raises(WriteNotVerified, match="every file of its previous archive again, verified; pads.*the active project: pads/a/p02, .*restore_checkpoint.*takes it out"):
        ep.write_project(9, make_project(scenes=2), "own")
    assert set(member_payloads(virtual_device.projects[9])) == ALL_PADS | {"patterns/a01"}
    seen = []
    virtual_device.before("reload_project", lambda op: seen.append(virtual_device.projects[9]))
    srv.restore_checkpoint(9, str(path))
    assert seen[1] == few, "as the error says"


def test_a_write_to_the_active_project_leaves_the_pads_it_lacks_and_nothing_else(virtual_device):
    previous, tar = virtual_device.projects[1], sparse(make_project(scenes=2), "pads/a/p01", "patterns/a01", "patterns/a02")
    virtual_device.active = 1
    r = EP133().write_project(1, tar, "own")
    files, before = member_payloads(virtual_device.projects[1]), member_payloads(previous)
    assert "patterns/a03" in before and set(files) == ALL_PADS | {"patterns/a01", "patterns/a02"}, "a pattern it lacks is gone"
    assert files["pads/a/p10"] == before["pads/a/p10"] and files["pads/a/p01"] == member_payloads(tar)["pads/a/p01"]
    assert set(r["left_in_place"]) == ALL_PADS - {"pads/a/p01"} and r["identical"] is False and "reload" in r
    assert "project 1 is the active project, which always has a file for each of its 48 pads" == r["left_in_place_why"]


def _with(tar: bytes, name: str) -> bytes:
    """The archive with one more file."""
    return tar[:-1024] + build_archive([{"name": name, "payload": bytes(4)}])


@pytest.mark.parametrize("name", ["patterns/a03", "fx_settings"])
def test_a_file_that_is_no_pad_may_not_stay_in_the_active_project_either(virtual_device, name):
    previous, tar = virtual_device.projects[1], sparse(make_project(scenes=2), *ALL_PADS, "patterns/a01")
    virtual_device.active = 1
    virtual_device.alter_readback(project=1, change=lambda data: _with(data, name))
    with pytest.raises(WriteNotVerified, match="read back differently.*back on its previous archive, verified"):
        EP133().write_project(1, tar, "own")
    assert virtual_device.projects[1] == previous and "reload_project" not in virtual_device.names()


def test_a_write_to_a_slot_that_is_not_active_has_to_replace_it(virtual_device):
    previous, tar = virtual_device.projects[1], sparse(make_project(scenes=2), "pads/a/p01", "patterns/a01")
    r = EP133().write_project(1, tar, "own", reload=False)
    assert r["identical"] is True and "left_in_place" not in r and "left_in_place_why" not in r and virtual_device.projects[1] == tar
    virtual_device.projects[1] = previous
    virtual_device.alter_readback(project=1, change=lambda data: over_active(previous, data))         # as if it were active
    with pytest.raises(WriteNotVerified, match="read back differently.*back on its previous archive, verified"):
        EP133().write_project(1, tar, "own")
    assert virtual_device.projects[1] == previous and virtual_device.activations == []


def _names(tar: bytes) -> list[str]:
    return [m[0] for m in iter_members(tar)]


@pytest.mark.parametrize("active", [2, 9])
def test_the_same_files_in_the_devices_own_order_are_the_same_project(virtual_device, active):
    """An effect written into a project that has none: the compiler puts fx_settings last, the device lists it first."""
    virtual_device.projects[9] = previous = sparse(make_project(scenes=1), *ALL_PADS, *(f"patterns/{g}01" for g in "abcd"), "scenes", "settings")
    virtual_device.active = active
    r = srv.write_project(9, {"fx": {"type": "filter", "x": 0.5}}, wait=True)
    sent, = [c["data"] for c in virtual_device.calls("write_project_archive")]
    held = virtual_device.projects[9]
    assert _names(sent)[-1] == "fx_settings" == _names(held)[0] and held != sent and member_payloads(held) == member_payloads(sent), "written once, not taken back"
    assert r["identical"] is False and r["same_files"] is True and "byte for byte" in r["same_files_why"] and "left_in_place" not in r
    assert PJ.describe(held)["fx"]["type"] == "filter" and held != previous
    again = srv.write_project(9, {"bpm": 99}, wait=True)
    assert again["identical"] is True and "same_files" not in again and "same_files_why" not in again


@pytest.mark.parametrize("change", [flip_last_file, lambda tar: _with(tar, "patterns/d09"),
                                    lambda tar: build_archive([{"name": n, "payload": p} for n, p in member_payloads(tar).items() if n != "patterns/a01"])],
                         ids=["a byte", "a file more", "a file missing"])
@pytest.mark.parametrize("exact", [False, True])
def test_another_order_hides_no_difference(virtual_device, change, exact):
    virtual_device.projects[9] = previous = sparse(make_project(scenes=1), "pads/a/p01", "patterns/a01")
    tar = _backwards(make_project(scenes=2))
    virtual_device.alter_readback(project=9, change=change)
    with pytest.raises(WriteNotVerified, match="read back differently.*back on its previous archive, verified"):
        EP133().write_project(9, tar, "own", exact=exact)
    assert virtual_device.projects[9] == previous


def _backwards(tar: bytes) -> bytes:
    """The same files, the last one first."""
    return build_archive([{"name": n, "payload": tar[at: at + size], "type": kind} for n, at, size, kind in reversed(list(iter_members(tar)))])


@pytest.mark.parametrize("active", [2, 1])
def test_a_checkpoint_in_another_order_is_restored(virtual_device, song, active):
    ep = EP133()
    path = ep.checkpoint_of(1, _backwards(song), "own")
    virtual_device.active = active
    r = srv.restore_checkpoint(1, str(path))
    assert virtual_device.projects[1] == song or active == 1 and member_payloads(song).items() <= member_payloads(virtual_device.projects[1]).items()
    assert (r["changed"], r["identical"], r["same_files"]) == (True, False, True) and virtual_device.active == active
    assert r["note"].startswith("the slot holds exactly the checkpoint's files, each byte for byte, in the device's own order; ")
    writes = len(virtual_device.calls("write_project_archive"))
    again = srv.restore_checkpoint(1, str(path))
    assert (again["changed"], again["identical"], again["same_files"]) == (False, False, True) and len(virtual_device.calls("write_project_archive")) == writes


@pytest.mark.parametrize("fault", ["raises", "differs"])
def test_when_the_way_back_fails_too_the_error_says_the_state_is_unknown(virtual_device, isolated, fault):
    previous = virtual_device.projects[1]
    virtual_device.alter_readback(project=1)
    if fault == "raises":
        virtual_device.fail_next("write_project_archive", EPSysExError("the cable was pulled"), after=1)
    else:
        writes = []

        def alter_again(op):
            writes.append(op)
            if len(writes) == 2:
                virtual_device.alter_readback(project=1)
        virtual_device.before("write_project_archive", alter_again)
    with pytest.raises(WriteNotVerified, match="read back differently.*state of the slot is unknown") as ex:
        EP133().write_project(1, make_project(scenes=2), "own")
    ckpt, = srv.list_checkpoints(1)
    assert Path(ckpt["path"]).read_bytes() == previous and ckpt["path"] in str(ex.value) and str(_readbacks(isolated)[0]) in str(ex.value)
    assert "reload_project" not in virtual_device.names()


def test_a_readback_that_cannot_be_saved_does_not_keep_the_slot_from_being_put_back(virtual_device, isolated):
    previous = virtual_device.projects[1]
    ep = EP133()
    (isolated / "backups" / "checkpoints" / "readback").write_text("in the way")
    virtual_device.alter_readback(project=1)
    with pytest.raises(WriteNotVerified, match="verified.*could not be saved"):
        ep.write_project(1, make_project(scenes=2), "own")
    assert virtual_device.projects[1] == previous


def test_after_a_write_cut_short_only_a_restore_goes_on(virtual_device):
    previous = virtual_device.projects[1]
    virtual_device.interrupt_next("write_project_archive", keep=0.3)
    with pytest.raises(ToolError, match="could not be finished and checked.*timed out.*restore_checkpoint") as ex:
        srv.write_project(1, {"bpm": 99}, wait=True)
    ckpt, = srv.list_checkpoints(1)
    assert ckpt["path"] in str(ex.value)
    with pytest.raises(ToolError, match="only a part of a project archive"):
        srv.write_project(1, {"bpm": 99}, wait=True)
    assert len(srv.list_checkpoints(1)) == 1, "the refused write left no checkpoint to be mistaken for the state before a write"
    assert srv.restore_checkpoint(1)["changed"] is True and virtual_device.projects[1] == previous


def test_a_write_the_device_did_not_reload_is_said_to_be_in_the_slot(virtual_device):
    virtual_device.fail_next("reload_project", EPSysExError("timed out"))
    with pytest.raises(ToolError, match=r"NotReloaded: project 1 was written and verified.*select_project\(1\)"):
        srv.write_project(1, {"bpm": 99}, wait=True)
    assert PJ.describe(virtual_device.projects[1])["bpm"] == 99.0


def test_chop_sample_reports_a_write_that_was_not_verified(virtual_device, isolated):
    import soundfile as sf

    from .virtual_ep133 import noise
    path = str(isolated.parent / "loop.wav")
    sf.write(path, noise(2.0, decay=5.0), 46875, subtype="PCM_16")
    previous = virtual_device.projects[1]
    virtual_device.alter_readback(project=1)
    with pytest.raises(ToolError, match="read back differently.*uploaded, in slot 602"):
        srv.chop_sample(path, source_bpm=120.0, project=1, wait=True)
    assert virtual_device.projects[1] == previous and 602 in virtual_device.sounds
    r = srv.chop_sample(path, source_bpm=120.0, project=1, wait=True)["project_write"]
    assert r["identical"] and len(r["changes"]["pads"]) == 12


# ----------------------------------------------------------------------------- checkpoints and restoring

def test_two_checkpoints_in_one_second_are_two_files_in_order(virtual_device, monkeypatch):
    monkeypatch.setattr(virtual_device.clock, "sleep", lambda seconds: None)         # time stands still
    ep, archives = EP133(), [make_project(scenes=n) for n in (1, 2, 3, 4)]
    first = virtual_device.projects[9]
    for i, tar in enumerate(archives):
        ep.write_project(9, tar, "zyx"[i % 3])
    saved = ep.checkpoints(9)
    assert [Path(c["path"]).read_bytes() for c in saved] == [first, *archives[:3]] and [c["label"][-1] for c in saved] == list("zyxz")
    r = ep.restore_checkpoint(9)
    assert r["restored_from"] == saved[-1]["path"] and virtual_device.projects[9] == archives[2]


def test_a_clock_that_was_set_back_does_not_change_the_order(virtual_device, monkeypatch):
    ep = EP133()
    ep.write_project(9, make_project(scenes=1), "early")
    monkeypatch.setattr(virtual_device.clock, "strftime", lambda fmt, t=None: "20200101-000000")
    ep.write_project(9, make_project(scenes=2), "late")
    ep.write_project(8, make_project(scenes=2), "other")
    assert [c["label"] for c in ep.checkpoints(9)] == ["before-early", "before-late"] and ep.checkpoints(8)[0]["time"] == "20200101-000000"


OLD_NAMES = {"before-write": "write", "before-C02": "write", "before-tests": "write", "before-play-tests": "write", "before-after-tests": "write", "initial": "write",
             "before-restore": "restore", "before-front-3": "play", "before-cursor-2": "play", "before-scenes-restore": "play", "readback-pads": None}


def test_checkpoints_of_earlier_versions_are_understood(virtual_device, isolated):
    folder = isolated / "backups" / "checkpoints"
    folder.mkdir(parents=True)
    write, other = make_project(scenes=2), make_project(scenes=3)
    for i, label in enumerate(OLD_NAMES):
        (folder / f"20261016-1400{i:02d}-P09-{label}.tar").write_bytes(write if OLD_NAMES[label] == "write" else other)
    (folder / "20261016-150000-Px-before-write.tar").write_bytes(other)
    (folder / "notes.tar").write_bytes(other)
    assert {label: checkpoint_kind(label) for label in OLD_NAMES} == OLD_NAMES
    assert [(c["label"], c["kind"]) for c in srv.list_checkpoints(9, kind=None)] == [(k, v) for k, v in OLD_NAMES.items() if v]
    assert [c["label"] for c in srv.list_checkpoints(9, kind="play")] == ["before-front-3", "before-cursor-2", "before-scenes-restore"]
    assert [c["label"] for c in srv.list_checkpoints(limit=2)] == ["before-after-tests", "initial"]
    r = srv.restore_checkpoint(9)
    assert r["restored"] == {"label": "initial", "time": "20261016-140005"} and virtual_device.projects[9] == write


def test_a_restore_stays_at_the_state_before_the_last_write_until_there_is_a_new_one(virtual_device):
    srv.write_project(1, {"bpm": 90}, wait=True)
    before_b = virtual_device.projects[1]
    b = srv.write_project(1, {"bpm": 91}, wait=True)
    after_b = virtual_device.projects[1]
    ep = EP133()
    ep.write_project(1, PJ.with_cursor(after_b, 2), "cursor-2", kind="play")          # what playing a scene leaves in the folder
    ep.write_project(1, after_b, "cursor-1", kind="play")
    for n in range(3):
        r = srv.restore_checkpoint(1)
        assert virtual_device.projects[1] == before_b and r["restored_from"] == b["checkpoint"] and r["restored"]["label"] == "before-write"
        assert r["changed"] is (n == 0) and r["identical"] is True
    assert "nothing changed" in r["note"]
    assert [c["kind"] for c in srv.list_checkpoints(1, kind=None)] == ["write", "write", "play", "play", "restore"], "an empty restore leaves none"
    assert [Path(c["path"]).name[15:] for c in srv.list_checkpoints(1, kind="play")] == ["-P01-play-cursor-2.tar", "-P01-play-cursor-1.tar"]
    undo, = srv.list_checkpoints(1, kind="restore")
    srv.restore_checkpoint(1, undo["path"])
    assert virtual_device.projects[1] == after_b, "a restore is undone by name"
    srv.write_project(1, {"bpm": 92}, wait=True)
    srv.restore_checkpoint(1)
    assert virtual_device.projects[1] == after_b


def _added_to(project: int) -> None:
    """A write that changes most of what a project has, and adds a pattern and a pad."""
    srv.write_project(project, {"bpm": 90, "pads": [{"group": "A", "pad": ".", "slot": 600}, {"group": "D", "pad": "9", "slot": 1}], "scenes": [{"patterns": {"C": 9}}],
                                "fx": {"type": "delay"}, "patterns": [{"group": "A", "number": 1, "events": [HIT, HIT]}, {"group": "C", "number": 9, "events": [HIT]}]}, wait=True)


def test_a_restore_of_the_active_project_is_exact_and_leaves_it_active(virtual_device, song):
    virtual_device.projects[1] = song
    _added_to(1)
    assert virtual_device.active == 1 and "patterns/c09" in member_payloads(virtual_device.projects[1])
    at_write = []
    virtual_device.before("write_project_archive", lambda op: at_write.append((op.args["project"], virtual_device.active)))
    done, reloads = len(virtual_device.operations), len(virtual_device.calls("reload_project"))
    r = srv.restore_checkpoint(1)
    assert virtual_device.projects[1] == song and virtual_device.active == 1 and at_write == [(1, 2)], "written while another project was active"
    assert virtual_device.names()[done:] == ["read_project_archive", "get_metadata", "reload_project", "write_project_archive", "read_project_archive", "reload_project"]
    assert virtual_device.calls("reload_project")[reloads:] == [{"project": 2, "cycle": False}, {"project": 1, "cycle": False}]
    assert (r["changed"], r["identical"], r["active_project"]) == (True, True, 1) and "left_in_place" not in r
    assert r["note"] == ("the slot holds exactly the checkpoint's archive, byte for byte; project 1 is active, as before "
                         "(the device was switched to project 2 for the write and back)")
    writes = len(virtual_device.calls("write_project_archive"))
    again = srv.restore_checkpoint(1)
    assert (again["changed"], again["identical"], again["active_project"]) == (False, True, 1) and "nothing changed" in again["note"]
    assert len(virtual_device.calls("write_project_archive")) == writes and len(virtual_device.calls("reload_project")) == reloads + 2


def test_a_restore_of_another_project_is_exact_and_switches_nothing(virtual_device, song):
    virtual_device.projects[1] = song
    _added_to(1)
    srv.select_project(2)
    done, activations = len(virtual_device.operations), list(virtual_device.activations)
    r = srv.restore_checkpoint(1)
    assert virtual_device.projects[1] == song and virtual_device.active == 2 and virtual_device.activations == activations
    assert virtual_device.names()[done:] == ["read_project_archive", "get_metadata", "write_project_archive", "read_project_archive"]
    assert (r["changed"], r["identical"], r["active_project"]) == (True, True, 2) and "left_in_place" not in r
    assert r["note"] == "the slot holds exactly the checkpoint's archive, byte for byte; project 2 is active, as before"


@pytest.mark.parametrize("active", [1, 2])
def test_a_restore_that_reads_back_differently_is_taken_back_with_the_same_project_active(virtual_device, song, active):
    virtual_device.projects[1] = song
    _added_to(1)
    srv.select_project(active)
    held = virtual_device.projects[1]
    virtual_device.alter_readback(project=1)
    with pytest.raises(ToolError, match="WriteNotVerified: project 1 read back differently.*back on its previous archive, verified") as ex:
        srv.restore_checkpoint(1)
    assert virtual_device.projects[1] == held and virtual_device.active == active
    assert ("project 1 is active again" in str(ex.value)) is (active == 1) and "not reloaded" not in str(ex.value)
    assert srv.restore_checkpoint(1)["changed"] is True and virtual_device.projects[1] == song and virtual_device.active == active


def test_after_a_restore_that_was_cut_short_the_device_does_not_load_the_slot(virtual_device, song):
    virtual_device.projects[1] = song
    _added_to(1)
    virtual_device.interrupt_next("write_project_archive", keep=0.3)
    with pytest.raises(ToolError, match=r"could not be finished and checked.*may hold a part of an archive.*project 2 is active now.*select_project\(1\) switches back once"):
        srv.restore_checkpoint(1)
    assert virtual_device.active == 2 and virtual_device.activations[-1] == 2
    assert srv.restore_checkpoint(1)["identical"] is True and virtual_device.projects[1] == song and virtual_device.active == 2
    srv.select_project(1)
    assert virtual_device.projects[1] == song and virtual_device.active == 1


def test_after_a_restore_that_could_not_be_taken_back_the_device_does_not_load_the_slot(virtual_device, song):
    virtual_device.projects[1] = song
    _added_to(1)
    virtual_device.alter_readback(project=1)
    virtual_device.fail_next("write_project_archive", EPSysExError("the cable was pulled"), after=1)
    with pytest.raises(ToolError, match="WriteNotVerified.*state of the slot is unknown.*project 2 is active now"):
        srv.restore_checkpoint(1)
    assert virtual_device.active == 2


def test_an_interrupted_program_leaves_the_device_on_the_other_project(virtual_device, song):
    virtual_device.projects[1] = song
    _added_to(1)
    virtual_device.interrupt_next("write_project_archive", keep=0.3, error=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        EP133().restore_checkpoint(1)
    assert virtual_device.active == 2


def test_a_restore_is_not_written_when_the_device_cannot_be_switched_away(virtual_device, song):
    virtual_device.projects[1] = song
    _added_to(1)
    held, writes = virtual_device.projects[1], len(virtual_device.calls("write_project_archive"))
    virtual_device.fail_next("reload_project", EPSysExError("timed out"))
    with pytest.raises(ToolError, match="project 1 was not written, because the device could not be switched to project 2.*timed out.*project 1 is active again"):
        srv.restore_checkpoint(1)
    assert virtual_device.projects[1] == held and virtual_device.active == 1 and len(virtual_device.calls("write_project_archive")) == writes


def test_a_restore_that_cannot_switch_back_says_so(virtual_device, song):
    virtual_device.projects[1] = song
    _added_to(1)
    virtual_device.fail_next("reload_project", EPSysExError("timed out"), after=1)
    with pytest.raises(ToolError, match=r"NotReloaded: project 1 was written and verified, but the device could not be switched back from project 2.*select_project\(1\)"):
        srv.restore_checkpoint(1)
    assert virtual_device.projects[1] == song and virtual_device.active == 2
    srv.select_project(1)
    _added_to(1)
    held = virtual_device.projects[1]
    virtual_device.alter_readback(project=1)
    virtual_device.fail_next("reload_project", EPSysExError("timed out"), after=1)
    with pytest.raises(ToolError, match=r"WriteNotVerified: project 1 read back differently.*verified.*could not be switched back from project 2.*select_project\(1\)"):
        srv.restore_checkpoint(1)
    assert virtual_device.projects[1] == held and virtual_device.active == 2


def test_a_restore_is_not_exact_when_the_human_selects_the_project_during_it(virtual_device, song):
    virtual_device.projects[1] = song
    _added_to(1)

    path = EP133().checkpoint_of(1, sparse(song, "pads/a/p01"), "one-pad")

    def select(_op):
        virtual_device.active = 1
    virtual_device.before("write_project_archive", select)
    with pytest.raises(ToolError, match="WriteNotVerified: project 1 read back differently"):
        srv.restore_checkpoint(1, str(path))            # the pads it lacks are there, which is not what was asked for


def test_restoring_a_checkpoint_of_an_empty_slot_empties_it(virtual_device):
    srv.write_project(9, {"patterns": [{"group": "C", "number": 1, "events": [HIT]}], "pads": [{"group": "C", "pad": ".", "slot": 600}]}, wait=True)
    empty, = srv.list_checkpoints(9)
    held, readbacks = virtual_device.projects[9], []
    virtual_device.before("reload_project", lambda op: readbacks.append(virtual_device.projects[9]))
    r = srv.restore_checkpoint(9)                                     # project 9 is active since the write
    assert readbacks == [held, EMPTY_PROJECT] and r["identical"] is True and virtual_device.active == 9
    assert set(member_payloads(virtual_device.projects[9])) == ALL_PADS and PJ.describe(virtual_device.projects[9])["pads"] == {}, "what the device adds to an active project"
    assert "has files for 0 of the 48 pads; the device adds the others" in r["note"]
    srv.select_project(2)
    r = srv.restore_checkpoint(9, empty["path"])
    assert virtual_device.projects[9] == EMPTY_PROJECT and r["identical"] is True and virtual_device.active == 2 and "of the 48 pads" not in r["note"]


def test_a_write_can_be_asked_to_replace_the_slot(virtual_device):
    tar = sparse(make_project(scenes=1), "pads/a/p01", "patterns/a01")
    virtual_device.active = 1
    seen = []
    virtual_device.before("reload_project", lambda op: seen.append(virtual_device.projects[1]))
    r = EP133().write_project(1, tar, "own", exact=True)
    assert seen[1] == tar and r["identical"] and r["active_project"] == virtual_device.active == 1 and srv.list_checkpoints(1)[0]["path"] == r["checkpoint"]


def test_a_restore_whose_scenes_name_a_pattern_it_lacks_is_refused(virtual_device, song):
    ep = EP133()
    path = ep.checkpoint_of(1, _patched(song, (_chunk(2) + 1, b"\x4d")), "bad")
    srv.write_pattern(1, {"group": "B", "number": 77, "events": [HIT]}, set_scene=False, wait=True)
    done = len(virtual_device.calls("write_project_archive"))
    with pytest.raises(ToolError, match=r"was not written: its scenes name patterns it does not hold \(patterns/b77\)"):
        srv.restore_checkpoint(1, str(path))            # that the slot has the pattern is no help: the restore would take it out
    assert len(virtual_device.calls("write_project_archive")) == done and virtual_device.debug_loop is None


def test_a_refused_write_does_not_move_what_a_restore_goes_back_to(virtual_device):
    original = virtual_device.projects[1]
    srv.write_project(1, {"bpm": 90}, wait=True)
    for bad in ({"pads": [{"group": "A", "pad": "1", "slot": 777}]}, {"patterns": [{"group": "A", "bars": 1, "events": [{"pad": ".", "step": 16}]}]}):
        with pytest.raises(ToolError):
            srv.write_project(1, bad, wait=True)
    srv.restore_checkpoint(1)
    assert virtual_device.projects[1] == original


def test_what_is_not_a_whole_archive_is_never_restored(virtual_device, isolated):
    ckpt = Path(srv.write_project(1, {"bpm": 90}, wait=True)["checkpoint"])
    ckpt.write_bytes(ckpt.read_bytes()[:3000])
    done = len(virtual_device.calls("write_project_archive"))
    with pytest.raises(ToolError, match="is not a whole project archive"):
        srv.restore_checkpoint(1)
    assert len(virtual_device.calls("write_project_archive")) == done
