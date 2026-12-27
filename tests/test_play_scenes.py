"""Playing one scene and rendering a song on the virtual device, with a player of the test's own: the scene cursor is moved to
what shall play, nothing else in the slot changes at any time, and whatever becomes of the play the cursor is afterwards where it
was. Also panic, and what the results pass on from the player."""
import threading
from pathlib import Path

import mido
import numpy as np
import pytest
from epsysex.sysex import EPSysExError
from epsysex.tar import iter_members, member_payloads, patch_member_in_place
from mcp.server.mcpserver.exceptions import ToolError

from ko_bridge import config as C
from ko_bridge import project as PJ
from ko_bridge import server as srv
from ko_bridge.audio import Recording
from ko_bridge.jobs import check

from .conftest import finished
from .virtual_ep133 import make_project


class FakeMidi:
    log: list[str] = []

    def __init__(self, hint):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def panic(self):
        self.log.append("panic")


CURSOR = 7 + 99 * 6 + 3        # the cursor byte in the scenes member


class Player:
    """In player.play_pattern's place: keeps where the slot's scene cursor was at each play and answers with `notes` notes."""

    def __init__(self, device, project):
        self.device, self.project = device, project
        self.cursors: list[int] = []
        self.result: dict = {}
        self.notes = 3
        self.during = lambda cancel: None

    def __call__(self, midi, bpm, bars, audio_device=None, stage=None, cancel=None, **_k):
        self.cursors.append(PJ.scene_cursor(self.device.projects[self.project]))
        self.during(cancel)
        sr = 48000
        rec = Recording(audio=np.zeros((int(sr * (bars * 240.0 / bpm + 1.5)), 2), np.float32), samplerate=sr, marks=[("start", 4800)])
        return {"midi_note_ons": [{"time_s": 0.3 * i, "note": 60, "velocity": 100, "channel": 1} for i in range(self.notes)], "clock_jitter_ms": {"n": 0},
                "recording": rec, "start_sample": 4800, "cancelled": bool(cancel is not None and cancel.is_set()), **self.result}


def _scenes_patched(tar: bytes, at: int, value: int) -> bytes:
    sc = bytearray(member_payloads(tar)["scenes"])
    sc[at] = value
    return patch_member_in_place(tar, "scenes", bytes(sc))


@pytest.fixture
def play(virtual_device, monkeypatch) -> Player:
    """Project 1: a song that starts with scene 3, the cursor on scene 1, a byte behind the song that the compiler would drop."""
    virtual_device.projects[1] = _scenes_patched(make_project(scenes=3, song=[3, 1, 2], current_scene=1, bpm=240.0), CURSOR + 9 + 5, 1)
    virtual_device.active = 1
    p = Player(virtual_device, 1)
    monkeypatch.setattr(srv.player, "play_pattern", p)
    monkeypatch.setattr(srv, "Midi", FakeMidi)
    monkeypatch.setattr(srv, "SETTLE_SECONDS", 0.0)
    FakeMidi.log = []
    return p


def _raise(error):
    def during(_cancel):
        raise error
    return during


def _cursor_writes(device, original: bytes) -> list[int]:
    """Where each write to the device so far put the cursor, after checking that it changed the cursor byte and nothing else."""
    at = next(start for name, start, _size, _type in iter_members(original) if name == "scenes") + CURSOR
    before, out = original, []
    for call in device.calls("write_project_archive"):
        assert len(call["data"]) == len(before) and [i for i, (a, b) in enumerate(zip(before, call["data"])) if a != b] == [at]
        before = call["data"]
        out.append(before[at])
    return out


# ----------------------------------------------------------------------------- one scene

def test_a_scene_is_played_by_moving_the_cursor_there_and_back(virtual_device, play):
    original = virtual_device.projects[1]
    r = srv.play_pattern(bars=1, scene=3, wait=True)
    assert play.cursors == [3] and _cursor_writes(virtual_device, original) == [3, 1] and virtual_device.projects[1] == original
    assert (r["scene"], r["project"], r["expected_events"], r["grade"]["expected"]) == (3, 1, 4, 4) and "time_signature" not in r and "warning" not in r
    kept = srv.list_checkpoints(1, kind="play")
    assert [c["label"] for c in kept] == ["play-cursor-3", "play-cursor-1"] and Path(kept[0]["path"]).read_bytes() == original
    assert srv.list_checkpoints(1) == [] and virtual_device.active == 1


@pytest.mark.parametrize("scene", [3, None])
def test_nothing_is_written_when_the_cursor_is_there_already(virtual_device, play, scene):
    virtual_device.projects[1] = _scenes_patched(virtual_device.projects[1], CURSOR, 3)
    srv.play_pattern(bars=1, scene=scene, wait=True)
    assert play.cursors == [3] and virtual_device.calls("write_project_archive") == [] and srv.list_checkpoints(1, kind=None) == []


def test_without_a_scene_the_one_under_the_cursor_is_graded(virtual_device, play, monkeypatch):
    virtual_device.projects[1] = _scenes_patched(virtual_device.projects[1], CURSOR, 2)
    seen = []
    monkeypatch.setattr(srv.PJ, "expected_events", lambda desc, *_a: seen.append(desc["scene_cursor"]) or [])
    r = srv.play_pattern(bars=1, wait=True)
    assert srv.START_PLAYS == "cursor" and r["graded_scene"] == 2 and seen == [2] == play.cursors
    r = srv.play_pattern(bars=1, scene=1, wait=True)
    assert r["scene"] == 1 and "graded_scene" not in r and seen == [2, 1] == play.cursors


def test_results_of_playing_carry_no_lists_of_events(virtual_device, play):
    r = srv.play_pattern(bars=1, scene=3, wait=True)
    assert r["take"]["left_out"]["expected"] == 4 and "grade" not in r["take"] and not {"events", "all_onsets_s"} & set(r["grade"])
    assert len(srv.get_take(r["take"]["take_id"], detail=True)["grade"]["events"]) == 4


@pytest.mark.parametrize("error", [RuntimeError("the MIDI clock failed after 3 of 96 clocks"), OSError("no such port")])
def test_a_play_that_raises_puts_the_cursor_back(virtual_device, play, error):
    original = virtual_device.projects[1]
    play.during = _raise(error)
    with pytest.raises(ToolError, match=str(error)):
        srv.play_pattern(bars=1, scene=3, wait=True)
    assert play.cursors == [3] and _cursor_writes(virtual_device, original) == [3, 1] and virtual_device.projects[1] == original


@pytest.mark.parametrize("at", ["before the clock", "during the clock"])
def test_a_cancelled_play_puts_the_cursor_back(virtual_device, play, at):
    original, playing, go = virtual_device.projects[1], threading.Event(), threading.Event()

    def during(cancel):
        playing.set()
        assert go.wait(5)
        if at == "before the clock":
            check(cancel)
    play.during = during
    job_id = srv.play_pattern(bars=1, scene=3, wait=False)["job_id"]
    assert playing.wait(5)
    assert _cursor_writes(virtual_device, original) == [3]
    srv.cancel_job(job_id)
    go.set()
    st = finished(job_id)
    assert _cursor_writes(virtual_device, original) == [3, 1] and virtual_device.projects[1] == original and play.cursors == [3]
    assert st["status"] == "cancelled" if at == "before the clock" else st["result"]["cancelled"] is True


def test_a_play_without_a_clock_puts_the_cursor_back(virtual_device, play):
    original = virtual_device.projects[1]
    play.notes, play.result = 0, {"note": "the device sent no notes while clocked"}
    r = srv.play_pattern(bars=1, scene=3, wait=True)
    assert r["midi_note_ons"] == 0 and "no notes" in r["note"]
    assert _cursor_writes(virtual_device, original) == [3, 1] and virtual_device.projects[1] == original


def test_what_changed_in_the_slot_during_the_play_stays(virtual_device, play):
    """The way back moves the cursor in what the slot holds then; it does not put an older archive over it."""
    def during(_cancel):
        virtual_device.projects[1] = PJ.compile_spec(PJ.ProjectSpec(bpm=99), virtual_device.projects[1], {})[0]
    play.during = during
    srv.play_pattern(bars=1, scene=3, wait=True)
    d = PJ.describe(virtual_device.projects[1])
    assert (d["bpm"], d["scene_cursor"]) == (99.0, 1)


def test_a_cursor_write_that_fails_leaves_the_archive_too(virtual_device, play):
    original = virtual_device.projects[1]
    virtual_device.alter_readback(project=1)
    with pytest.raises(ToolError, match="read back differently"):
        srv.play_pattern(bars=1, scene=2, wait=True)
    assert virtual_device.projects[1] == original
    virtual_device.interrupt_next("write_project_archive")
    with pytest.raises(ToolError, match="could not be finished"):
        srv.play_pattern(bars=1, scene=2, wait=True)
    assert virtual_device.projects[1] == original and play.cursors == []
    done = len(virtual_device.calls("write_project_archive"))
    with pytest.raises(ToolError, match=r"there is no scene 7 \(defined: 1, 2, 3\)"):
        srv.play_pattern(bars=1, scene=7, wait=True)
    assert len(virtual_device.calls("write_project_archive")) == done


@pytest.mark.parametrize("played", [True, False])
def test_when_the_cursor_cannot_be_put_back_the_error_names_the_checkpoint(virtual_device, play, played):
    original = virtual_device.projects[1]
    if not played:
        play.during = _raise(RuntimeError("the clock died"))
    virtual_device.fail_next("write_project_archive", EPSysExError("the cable was pulled"), after=1)
    with pytest.raises(ToolError, match="cursor of project 1 may not be back on scene 1.*the cable was pulled") as ex:
        srv.play_pattern(bars=1, scene=2, wait=True)
    first = srv.list_checkpoints(1, kind="play")[0]["path"]
    assert f"The archive from before the play is the checkpoint {first}" in str(ex.value) and Path(first).read_bytes() == original
    assert ("the clock died" in str(ex.value)) is not played
    srv.restore_checkpoint(1, first)
    assert virtual_device.projects[1] == original


# ----------------------------------------------------------------------------- a song

def test_a_song_is_rendered_by_moving_the_cursor_along_it(virtual_device, play):
    virtual_device.projects[1] = original = _scenes_patched(virtual_device.projects[1], CURSOR, 2)
    virtual_device.active = 5
    r = srv.render_song(1, wait=True)
    assert play.cursors == [3, 1, 2] and [p["scene"] for p in r["positions"]] == [3, 1, 2]
    assert _cursor_writes(virtual_device, original) == [3, 1, 2], "the song ends on the scene the cursor was on, so there is no way back to write"
    assert r["seconds"] == 3.0 and virtual_device.projects[1] == original and virtual_device.active == 1
    srv.render_song(1, positions=[1, 1], wait=True)
    assert play.cursors[3:] == [1, 1] and _cursor_writes(virtual_device, original)[3:] == [1, 2], "a scene that repeats is written once"
    assert {c["kind"] for c in srv.list_checkpoints(1, kind=None)} == {"play"}


def test_the_cursor_goes_back_after_a_song_that_ends_elsewhere(virtual_device, play):
    original = virtual_device.projects[1]
    srv.render_song(1, wait=True)
    assert play.cursors == [3, 1, 2] and _cursor_writes(virtual_device, original) == [3, 1, 2, 1] and virtual_device.projects[1] == original


def test_a_song_that_fails_in_its_second_position_puts_the_cursor_back(virtual_device, play):
    virtual_device.projects[1] = original = _scenes_patched(virtual_device.projects[1], CURSOR, 2)

    def during(_cancel):
        if len(play.cursors) == 2:
            raise RuntimeError("the clock died")
    play.during = during
    with pytest.raises(ToolError, match="the clock died"):
        srv.render_song(1, wait=True)
    assert play.cursors == [3, 1] and _cursor_writes(virtual_device, original) == [3, 1, 2] and virtual_device.projects[1] == original


def test_a_song_the_device_does_not_follow_is_put_back(virtual_device, play):
    original = virtual_device.projects[1]
    play.notes = 0
    with pytest.raises(ToolError, match="ClockNotReceived"):
        srv.render_song(1, wait=True)
    assert play.cursors == [3] and virtual_device.projects[1] == original
    play.notes = 3
    with pytest.raises(ToolError, match="names scene 9"):
        srv.render_song(1, positions=[2, 9], wait=True)
    assert _cursor_writes(virtual_device, original) == [3, 1] and virtual_device.projects[1] == original, "refused before scene 2 was played"


def test_a_cancelled_render_keeps_what_was_finished(virtual_device, play):
    original, second, go = virtual_device.projects[1], threading.Event(), threading.Event()

    def during(_cancel):
        if len(play.cursors) == 2:
            second.set()
            assert go.wait(5)
    play.during = during
    job_id = srv.render_song(1, positions=[3, 2, 1], wait=False)["job_id"]
    assert second.wait(5)
    srv.cancel_job(job_id)
    go.set()
    r = finished(job_id)["result"]
    assert [p["scene"] for p in r["positions"]] == [3] and r["seconds"] == 1.0, "the position that was cut off is not in it"
    assert _cursor_writes(virtual_device, original) == [3, 2, 1] and virtual_device.projects[1] == original and len(play.cursors) == 2


# ----------------------------------------------------------------------------- what the results say

def test_a_scene_in_another_time_signature_is_pointed_out(virtual_device, play):
    virtual_device.projects[1] = _scenes_patched(virtual_device.projects[1], 7 + 2 * 6 + 4, 3)
    assert "scene 3 (3/4)" in srv.play_pattern(bars=1, scene=3, wait=True)["time_signature"]
    assert "time_signature" not in srv.play_pattern(bars=1, scene=2, wait=True)
    assert "scene 3 (3/4)" in srv.render_song(1, wait=True)["time_signature"]


def test_the_players_warning_and_the_changed_setting_are_passed_on(virtual_device, play, monkeypatch):
    play.notes, play.result = 1, {"warning": "the hook failed"}
    r = srv.play_pattern(bars=2, wait=True)
    assert r["warning"].startswith("the hook failed; the device fired notes only at START")
    assert 'midi_clock is now recorded as "in" (it was "unknown")' in r["config_changed"] and C.Config.load().midi_clock == "in"
    assert "config_changed" not in srv.play_pattern(bars=1, wait=True)
    srv.set_config(midi_clock="unknown")
    play.notes, play.result = 3, {}
    assert 'midi_clock is now recorded as "in" (it was "unknown")' in srv.render_song(1, wait=True)["config_changed"] and C.Config.load().midi_clock == "in"
    assert "config_changed" not in srv.render_song(1, wait=True)
    monkeypatch.setattr(srv.player, "play_notes", lambda *a, **k: {"sent": [], "warning": "audio level constant"})
    assert srv.play_notes([{"time_s": 0, "note": 60}], wait=True)["warning"] == "audio level constant"


def test_the_status_answers_when_the_ports_are_ambiguous(virtual_device, monkeypatch):
    monkeypatch.setattr(mido, "get_output_names", lambda: ["EP-133 1", "EP-133 2"])
    st = srv.get_status()
    assert st["device"]["connected"] is False and "2 MIDI ports match" in st["device"]["hint"] and st["device"]["audio_device"] == "EP-133"


# ----------------------------------------------------------------------------- panic

def test_panic_when_nothing_plays(virtual_device, play):
    r = srv.panic()
    assert FakeMidi.log == ["panic"] and r["stopped"] == [] and "STOP" in r["sent"] and virtual_device.operations == []


def test_panic_stops_a_job_and_then_sends(virtual_device, play):
    original, playing = virtual_device.projects[1], threading.Event()

    def during(cancel):
        playing.set()
        while not cancel.wait(0.01):
            pass
    play.during = during
    job_id = srv.play_pattern(bars=1, scene=2, wait=False)["job_id"]
    assert playing.wait(5)
    assert [j["job_id"] for j in srv.panic()["stopped"]] == [job_id] and FakeMidi.log == ["panic"]
    assert virtual_device.projects[1] == original and finished(job_id)["result"]["cancelled"] is True


def test_panic_says_who_holds_the_device(virtual_device, play, monkeypatch):
    monkeypatch.setattr(srv, "PANIC_WAIT", 0.05)
    hold = virtual_device.hold("read_project_archive")
    job_id = srv.backup_device(wait=False)["job_id"]
    assert hold.reached.wait(5)
    with pytest.raises(ToolError, match=f"asked to stop: backup_device.*busy with job {job_id}"):
        srv.panic()
    assert FakeMidi.log == []
    hold.release()
    assert finished(job_id)["status"] == "cancelled" and srv.panic()["stopped"] == []
