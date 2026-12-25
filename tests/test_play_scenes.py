"""Playing one scene and rendering a song on the virtual device, with a player of the test's own: whatever becomes of the play,
the slot's archive is afterwards what it was. Also panic, and what the results pass on from the player."""
import threading
from pathlib import Path

import mido
import numpy as np
import pytest
from epsysex.sysex import EPSysExError
from epsysex.tar import member_payloads, patch_member_in_place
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


class Player:
    """In player.play_pattern's place: keeps what scene 1 of the slot held at each play and answers with `notes` notes."""

    def __init__(self, device, project):
        self.device, self.project = device, project
        self.fronts: list[dict] = []
        self.result: dict = {}
        self.notes = 3
        self.during = lambda cancel: None

    def __call__(self, midi, bpm, bars, audio_device=None, stage=None, cancel=None, **_k):
        self.fronts.append(PJ.scene_one(self.device.projects[self.project]))
        self.during(cancel)
        sr = 48000
        rec = Recording(audio=np.zeros((int(sr * (bars * 240.0 / bpm + 1.5)), 2), np.float32), samplerate=sr, marks=[("start", 4800)])
        return {"midi_note_ons": [{"time_s": 0.3 * i, "note": 60, "velocity": 100, "channel": 1} for i in range(self.notes)], "clock_jitter_ms": {"n": 0},
                "recording": rec, "start_sample": 4800, "cancelled": bool(cancel is not None and cancel.is_set()), **self.result}


@pytest.fixture
def play(virtual_device, monkeypatch) -> Player:
    """Project 1: a song that starts with scene 3, the cursor on scene 2, a byte behind the song that the compiler would drop."""
    tar = make_project(scenes=3, song=[3, 1, 2], current_scene=2, bpm=240.0)
    sc = bytearray(member_payloads(tar)["scenes"])
    sc[7 + 99 * 6 + 12 + 5] = 1
    virtual_device.projects[1] = patch_member_in_place(tar, "scenes", bytes(sc))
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


# ----------------------------------------------------------------------------- one scene

def test_a_scene_is_played_and_the_archive_put_back(virtual_device, play):
    original = virtual_device.projects[1]
    r = srv.play_pattern(bars=1, scene=3, wait=True)
    assert play.fronts == [dict.fromkeys("ABCD", 3)] and virtual_device.projects[1] == original
    assert (r["scene"], r["project"], r["expected_events"], r["grade"]["expected"]) == (3, 1, 4, 4) and "time_signature" not in r and "warning" not in r
    kept = srv.list_checkpoints(1, kind="play")
    assert [c["label"] for c in kept] == ["play-front-3", "play-scenes-restore"] and Path(kept[0]["path"]).read_bytes() == original
    assert srv.list_checkpoints(1) == [] and virtual_device.active == 1
    srv.play_pattern(bars=1, wait=True)
    assert len(srv.list_checkpoints(1, kind=None)) == 2, "without a scene nothing is written"


@pytest.mark.parametrize("plays, graded, unsure", [(None, 2, True), ("cursor", 2, False), ("first", 1, False)])
def test_without_a_scene_the_result_says_which_one_was_graded(virtual_device, play, monkeypatch, plays, graded, unsure):
    """The cursor is on scene 2; what START plays is one constant."""
    monkeypatch.setattr(srv, "START_PLAYS", plays)
    seen = []
    monkeypatch.setattr(srv.PJ, "expected_events", lambda desc, *_a: seen.append(desc["scene_cursor"]) or [])
    r = srv.play_pattern(bars=1, wait=True)
    assert r["graded_scene"] == graded == seen[0] and ("scene=1 is the way to be sure" in r.get("graded_scene_note", "")) is unsure
    r = srv.play_pattern(bars=1, scene=1, wait=True)
    assert r["scene"] == 1 and "graded_scene_note" not in r


def test_results_of_playing_carry_no_lists_of_events(virtual_device, play):
    r = srv.play_pattern(bars=1, scene=3, wait=True)
    assert r["take"]["left_out"]["expected"] == 4 and "grade" not in r["take"] and not {"events", "all_onsets_s"} & set(r["grade"])
    assert len(srv.get_take(r["take"]["take_id"], detail=True)["grade"]["events"]) == 4


@pytest.mark.parametrize("error", [RuntimeError("the MIDI clock failed after 3 of 96 clocks"), OSError("no such port")])
def test_a_play_that_raises_puts_the_archive_back(virtual_device, play, error):
    original = virtual_device.projects[1]
    play.during = _raise(error)
    with pytest.raises(ToolError, match=str(error)):
        srv.play_pattern(bars=1, scene=2, wait=True)
    assert play.fronts == [dict.fromkeys("ABCD", 2)] and virtual_device.projects[1] == original


@pytest.mark.parametrize("at", ["before the clock", "during the clock"])
def test_a_cancelled_play_puts_the_archive_back(virtual_device, play, at):
    original, playing, go = virtual_device.projects[1], threading.Event(), threading.Event()

    def during(cancel):
        playing.set()
        assert go.wait(5)
        if at == "before the clock":
            check(cancel)
    play.during = during
    job_id = srv.play_pattern(bars=1, scene=2, wait=False)["job_id"]
    assert playing.wait(5)
    assert virtual_device.projects[1] != original
    srv.cancel_job(job_id)
    go.set()
    st = finished(job_id)
    assert virtual_device.projects[1] == original and play.fronts == [dict.fromkeys("ABCD", 2)]
    assert st["status"] == "cancelled" if at == "before the clock" else st["result"]["cancelled"] is True


def test_a_play_without_a_clock_puts_the_archive_back(virtual_device, play):
    original = virtual_device.projects[1]
    play.notes, play.result = 0, {"note": "the device sent no notes while clocked"}
    r = srv.play_pattern(bars=1, scene=2, wait=True)
    assert r["midi_note_ons"] == 0 and "no notes" in r["note"] and virtual_device.projects[1] == original


def test_a_front_write_that_fails_leaves_the_archive_too(virtual_device, play):
    original = virtual_device.projects[1]
    virtual_device.alter_readback(project=1)
    with pytest.raises(ToolError, match="read back differently"):
        srv.play_pattern(bars=1, scene=2, wait=True)
    assert virtual_device.projects[1] == original
    virtual_device.interrupt_next("write_project_archive")
    with pytest.raises(ToolError, match="could not be finished"):
        srv.play_pattern(bars=1, scene=2, wait=True)
    assert virtual_device.projects[1] == original and play.fronts == []
    with pytest.raises(ToolError, match=r"there is no scene 7 \(defined: 1, 2, 3\)"):
        srv.play_pattern(bars=1, scene=7, wait=True)


@pytest.mark.parametrize("played", [True, False])
def test_when_the_archive_cannot_be_put_back_the_error_names_where_it_is(virtual_device, play, played):
    original = virtual_device.projects[1]
    if not played:
        play.during = _raise(RuntimeError("the clock died"))
    virtual_device.fail_next("write_project_archive", EPSysExError("the cable was pulled"), after=1)
    with pytest.raises(ToolError, match="may still have another scene in front.*the cable was pulled") as ex:
        srv.play_pattern(bars=1, scene=2, wait=True)
    first = srv.list_checkpoints(1, kind="play")[0]["path"]
    assert f"The original is the checkpoint {first}" in str(ex.value) and Path(first).read_bytes() == original
    assert ("the clock died" in str(ex.value)) is not played
    srv.restore_checkpoint(1, first)
    assert virtual_device.projects[1] == original


# ----------------------------------------------------------------------------- a song

def test_a_song_is_rendered_and_the_archive_put_back(virtual_device, play):
    original = virtual_device.projects[1]
    virtual_device.active = 5
    r = srv.render_song(1, wait=True)
    assert [f["A"] for f in play.fronts] == [3, 1, 2] and [p["scene"] for p in r["positions"]] == [3, 1, 2]
    assert r["seconds"] == 3.0 and virtual_device.projects[1] == original and virtual_device.active == 1
    srv.render_song(1, positions=[2, 2], wait=True)
    assert [c["label"] for c in srv.list_checkpoints(1, kind="play", limit=2)] == ["play-front-2", "play-scenes-restore"], "a scene that repeats is written once"


def test_a_song_the_device_does_not_follow_is_put_back(virtual_device, play):
    original = virtual_device.projects[1]
    play.notes = 0
    with pytest.raises(ToolError, match="ClockNotReceived"):
        srv.render_song(1, wait=True)
    assert [f["A"] for f in play.fronts] == [3] and virtual_device.projects[1] == original
    play.notes = 3
    with pytest.raises(ToolError, match="names scene 9"):
        srv.render_song(1, positions=[1, 9], wait=True)
    assert virtual_device.projects[1] == original


def test_a_cancelled_render_keeps_what_was_finished(virtual_device, play):
    original, second, go = virtual_device.projects[1], threading.Event(), threading.Event()

    def during(_cancel):
        if len(play.fronts) == 2:
            second.set()
            assert go.wait(5)
    play.during = during
    job_id = srv.render_song(1, wait=False)["job_id"]
    assert second.wait(5)
    srv.cancel_job(job_id)
    go.set()
    r = finished(job_id)["result"]
    assert [p["scene"] for p in r["positions"]] == [3] and r["seconds"] == 1.0, "the position that was cut off is not in it"
    assert virtual_device.projects[1] == original and len(play.fronts) == 2


# ----------------------------------------------------------------------------- what the results say

def test_a_scene_in_another_time_signature_is_pointed_out(virtual_device, play):
    tar = virtual_device.projects[1]
    sc = bytearray(member_payloads(tar)["scenes"])
    sc[7 + 2 * 6 + 4] = 3
    virtual_device.projects[1] = patch_member_in_place(tar, "scenes", bytes(sc))
    assert "scene 3 (3/4)" in srv.play_pattern(bars=1, scene=3, wait=True)["time_signature"]
    assert "time_signature" not in srv.play_pattern(bars=1, scene=2, wait=True)
    assert "scene 3 (3/4)" in srv.render_song(1, wait=True)["time_signature"]


def test_the_players_warning_and_the_changed_setting_are_passed_on(virtual_device, play, monkeypatch):
    play.notes, play.result = 1, {"warning": "the hook failed"}
    r = srv.play_pattern(bars=2, wait=True)
    assert r["warning"].startswith("the hook failed; the device fired notes only at START")
    assert 'midi_clock is now recorded as "in" (it was "unknown")' in r["config_changed"] and C.Config.load().midi_clock == "in"
    assert "config_changed" not in srv.play_pattern(bars=1, wait=True)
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
