"""Playing groups of a scene alone on the virtual device: which scenes are written for it, that the slot is afterwards byte for byte what
it was however the play ends, and what the results say. The player is the test's own: it makes the sound of the groups that have hits in the
scene under the cursor."""
import threading
from pathlib import Path

import numpy as np
import pytest
from epsysex.sysex import EPSysExError
from mcp.server.mcpserver.exceptions import ToolError

from ko_bridge import project as PJ
from ko_bridge import server as srv
from ko_bridge.audio import Recording

from .conftest import finished
from .test_play_scenes import CURSOR, FakeMidi, _scenes_patched
from .virtual_ep133 import make_project, noise, tone, written_out

SR = 48000
HIT = {"note": 60, "velocity": 100, "duration": 24}
PATTERNS = {"A01": {"events": [{"tick": 96 * i, "pad": 10, **HIT} for i in range(4)]}, "B01": {"events": [{"tick": 0, "pad": 10, **HIT}, {"tick": 192, "pad": 10, **HIT}]},
            "C01": {"events": [{"tick": 0, "pad": 10, **HIT}]}, "D01": {"events": []}, "D02": {"events": [{"tick": 0, "pad": 10, **HIT}]}, "B99": {"events": []}, "B97": {"events": []}}


def _notes(*midi: int, seconds: float, level: float) -> np.ndarray:
    return sum(tone(440 * 2 ** ((m - 69) / 12), seconds, SR, level=level) for m in midi)


class Band:
    """In player.play_pattern's place: A is drums, B a bass on E2, C a loop of F minor with its own bass on F2, D a lead."""

    def __init__(self, device):
        self.device = device
        self.scenes: list[dict[str, int]] = []         # the patterns of the scene under the cursor at each play
        self.during = lambda cancel: None
        self.lost = 0                                   # notes the device does not send
        self.silent = False

    def sound(self, group: str, seconds: float) -> np.ndarray:
        if group == "A":
            return np.concatenate([noise(0.25, SR, decay=0.02, seed=i) for i in range(int(seconds * 4) + 1)])[: round(seconds * SR)]
        return _notes(*{"B": (40, 52), "C": (41, 60, 65, 68), "D": (76,)}[group], seconds=seconds, level={"B": 0.2, "C": 0.1, "D": 0.02}[group])

    def __call__(self, midi, bpm, bars, audio_device=None, stage=None, cancel=None, **_k):
        d = PJ.describe(self.device.projects[self.device.active])
        refs = next(s["patterns"] for s in d["scenes"] if s["scene"] == d["scene_cursor"])
        self.scenes.append(refs)
        self.during(cancel)
        events = {g: d["patterns"][f"{g}{n:02d}"]["events"] for g, n in refs.items()}
        seconds = bars * 240.0 / bpm
        x = np.zeros((4800 + round((seconds + 1.0) * SR), 2), np.float32)
        for g in events if not self.silent else ():
            if events[g]:
                x[4800: 4800 + round(seconds * SR)] += self.sound(g, seconds)[:, None].astype(np.float32)
        hits = 0 if self.silent else sum(map(len, events.values())) * bars - self.lost
        return {"midi_note_ons": [{"time_s": 0.3 * i, "note": 60, "velocity": 100, "channel": 1} for i in range(hits)], "clock_jitter_ms": {"n": 0},
                "recording": Recording(audio=x, samplerate=SR, marks=[("start", 4800)]), "start_sample": 4800, "clocks_sent": 96 * bars,
                "cancelled": bool(cancel is not None and cancel.is_set())}


@pytest.fixture
def band(virtual_device, monkeypatch) -> Band:
    """Project 1 is active: scene 1 has the four groups' first patterns, of which D's is empty, scene 2 has D's second; the song is 2, 1, the
    cursor on scene 1, and a byte behind the song is one the compiler would drop."""
    archive = make_project(scenes=[[1, 1, 1, 1], [1, 1, 1, 2]], song=[2, 1], patterns=PATTERNS, bpm=120.0)
    virtual_device.projects[1] = written_out(_scenes_patched(archive, CURSOR + 9 + 5, 1))
    virtual_device.active = 1
    b = Band(virtual_device)
    monkeypatch.setattr(srv.player, "play_pattern", b)
    monkeypatch.setattr(srv, "Midi", FakeMidi)
    monkeypatch.setattr(srv, "SETTLE_SECONDS", 0.0)
    return b


def _raise(error):
    def during(_cancel):
        raise error
    return during


def _writes(device) -> list[dict]:
    """What each write to the device held, as describe() has it."""
    return [PJ.describe(call["data"]) for call in device.calls("write_project_archive")]


# ----------------------------------------------------------------------------- the scenes, and the way back

def test_solo_plays_the_groups_in_a_scene_of_their_own(virtual_device, band):
    original = virtual_device.projects[1]
    r = srv.play_pattern(bpm=120, bars=1, scene=1, solo=["C", "B"], wait=True)
    assert virtual_device.projects[1] == original and virtual_device.active == 1
    assert band.scenes == [{"A": 99, "B": 1, "C": 1, "D": 99}]
    added, moved, back = _writes(virtual_device)
    before = PJ.describe(original)
    assert added["scenes"] == [*before["scenes"], {"scene": 3, "patterns": band.scenes[0], "time_signature": [4, 4]}] and added["patterns"]["A99"]["events"] == []
    assert (added["song"], added["scene_cursor"], moved["scene_cursor"]) == ([2, 1], 1, 3) and back == before
    assert {k: v for k, v in added["patterns"].items() if k in before["patterns"]} == before["patterns"]
    assert (r["project"], r["scene"], r["solo"], r["expected_events"], r["midi_note_ons"], r["restored"]) == (1, 1, ["B", "C"], 3, 3, True)
    assert Path(r["checkpoint"]).read_bytes() == original and r["grade"]["expected"] == 3 and r["take"]["kind"] == "pattern" and "solo" not in r["take"]
    assert srv.get_take(r["take"]["take_id"])["solo"] == ["B", "C"]
    assert set(r["music"]) == {"tuning_cents", "tuning_clear", "bass", "bars"} and len(r["music"]["bass"]) == 4
    kept = srv.list_checkpoints(1, kind=None)
    assert [(c["kind"], c["label"]) for c in kept] == [("play", "play-solo-1")], "one, and a restore without a name does not go back to it"


def test_stems_play_each_group_with_hits(virtual_device, band):
    original = virtual_device.projects[1]
    r = srv.play_pattern(bpm=120, bars=2, scene=1, stems=True, wait=True)
    assert virtual_device.projects[1] == original and virtual_device.active == 1
    assert band.scenes == [{"A": 1, "B": 98, "C": 99, "D": 99}, {"A": 99, "B": 1, "C": 99, "D": 99}, {"A": 99, "B": 98, "C": 1, "D": 99}], "B has a pattern 99 already"
    assert [d["scene_cursor"] for d in _writes(virtual_device)] == [1, 3, 4, 5, 1] and all(d["song"] == [2, 1] for d in _writes(virtual_device))
    assert {k: r[k] for k in ("project", "scene", "bpm", "bars", "restored")} == {"project": 1, "scene": 1, "bpm": 120.0, "bars": 2, "restored": True}
    assert Path(r["checkpoint"]).read_bytes() == original and not {"missing", "cancelled", "not_played"} & set(r) and list(r)[-1] == "believe_it"
    a, b, c = (r["groups"][g] for g in "ABC")
    assert set(r["groups"]) == set("ABC") and (a["hits"], b["hits"], c["hits"]) == (8, 4, 2)
    assert max(row["level"] for row in r["groups"].values()) == 0.0 and b["level"] - c["level"] == pytest.approx(b["rms_dbfs"] - c["rms_dbfs"], abs=0.11)
    assert set(a) == {"take_id", "hits", "rms_dbfs", "peak_dbfs", "level"}, "drums have no notes"
    assert b["music"]["bass"] == ["E2"] * 8 and c["music"]["bass"] == ["F2"] * 8 and [bar["bar"] for bar in c["music"]["bars"]] == [1, 2]
    assert set(c["music"]["bars"][0]) == {"bar", "notes"} and {"F", "C", "G#"} <= set(c["music"]["bars"][0]["notes"]) and abs(c["music"]["tuning_cents"]) <= 2
    assert r["clashes"][0].startswith("Groups B and C both play bass notes, and on different notes in 8 of the 8 beats where both sound (beat 1: E against F;")
    assert r["believe_it"].startswith("Each group was recorded alone, one after another, so effects that depend on other groups (the sidechain) are not in these takes.")
    take = srv.get_take(b["take_id"])
    assert take["solo"] == ["B"] and take["grade"]["expected"] == 4 and take["bars"] == 2
    assert srv.analyze_music(b["take_id"], bpm=120)["bars"][1]["bass"] == ["E2"] * 4


def test_without_a_scene_the_one_under_the_cursor_is_played(virtual_device, band):
    virtual_device.projects[1] = original = _scenes_patched(virtual_device.projects[1], CURSOR, 2)
    r = srv.play_pattern(bpm=120, bars=1, stems=True, wait=True)
    assert r["scene"] == 2 and list(r["groups"]) == list("ABCD") and band.scenes[3] == {"A": 99, "B": 98, "C": 99, "D": 2} and virtual_device.projects[1] == original


def test_a_project_that_is_not_active_is_selected_first(virtual_device, band):
    virtual_device.active = 5
    original = virtual_device.projects[1]
    r = srv.play_pattern(bpm=120, bars=1, project=1, solo=["A"], wait=True)
    assert (r["project"], virtual_device.active) == (1, 1) and virtual_device.projects[1] == original and "music" not in r


@pytest.mark.parametrize("args", [{"solo": ["B"]}, {"stems": True}])
def test_a_play_that_raises_leaves_the_slot_as_it_was(virtual_device, band, args):
    original = virtual_device.projects[1]
    band.during = _raise(RuntimeError("the MIDI clock failed"))
    with pytest.raises(ToolError, match="the MIDI clock failed"):
        srv.play_pattern(bpm=120, bars=1, scene=1, wait=True, **args)
    assert len(band.scenes) == 1 and virtual_device.projects[1] == original and virtual_device.active == 1


def test_a_cancelled_job_leaves_the_slot_as_it_was_and_gives_what_was_finished(virtual_device, band):
    original, second, go = virtual_device.projects[1], threading.Event(), threading.Event()

    def during(_cancel):
        if len(band.scenes) == 2:
            second.set()
            assert go.wait(5)
    band.during = during
    job_id = srv.play_pattern(bpm=240, bars=1, scene=1, stems=True, wait=False)["job_id"]
    assert second.wait(5)
    assert virtual_device.projects[1] != original
    srv.cancel_job(job_id)
    go.set()
    r = finished(job_id)["result"]
    assert virtual_device.projects[1] == original and list(r["groups"]) == ["A"] and r["cancelled"] is True and r["not_played"] == ["B", "C"] and len(band.scenes) == 2


@pytest.mark.parametrize("at", ["the first write", "the first play"])
def test_a_job_that_is_cancelled_before_anything_was_played(virtual_device, band, at):
    original, reached, go = virtual_device.projects[1], threading.Event(), threading.Event()

    def stop(*_a):
        reached.set()
        assert go.wait(5)
    if at == "the first play":
        band.during = stop
    else:
        virtual_device.before("write_project_archive", stop)
    job_id = srv.play_pattern(bpm=240, bars=1, scene=1, stems=True, wait=False)["job_id"]
    assert reached.wait(5)
    srv.cancel_job(job_id)
    go.set()
    assert finished(job_id)["status"] == "cancelled" and virtual_device.projects[1] == original


def test_a_write_of_the_scenes_that_fails_leaves_the_slot_as_it_was(virtual_device, band):
    original = virtual_device.projects[1]
    virtual_device.interrupt_next("write_project_archive")
    with pytest.raises(ToolError, match="could not be finished"):
        srv.play_pattern(bpm=120, bars=1, scene=1, stems=True, wait=True)
    virtual_device.alter_readback(project=1)
    with pytest.raises(ToolError, match="read back differently"):
        srv.play_pattern(bpm=120, bars=1, scene=1, stems=True, wait=True)
    assert virtual_device.projects[1] == original and band.scenes == []


@pytest.mark.parametrize("played", [True, False])
def test_when_the_slot_cannot_be_put_back_the_error_names_the_checkpoint(virtual_device, band, played):
    original = virtual_device.projects[1]
    if not played:
        band.during = _raise(RuntimeError("the clock died"))
    virtual_device.fail_next("write_project_archive", EPSysExError("the cable was pulled"), after=2)
    with pytest.raises(ToolError, match="project 1 may still have the scenes that were written for the play.*the cable was pulled") as ex:
        srv.play_pattern(bpm=120, bars=1, scene=1, solo=["B"], wait=True)
    saved = srv.list_checkpoints(1, kind="play")[0]["path"]
    assert f"The archive from before the play is the checkpoint {saved}" in str(ex.value) and ("the clock died" in str(ex.value)) is not played
    srv.restore_checkpoint(1, saved)
    assert virtual_device.projects[1] == original


def test_what_somebody_changed_during_the_play_is_in_a_checkpoint(virtual_device, band):
    original = virtual_device.projects[1]

    def during(_cancel):
        virtual_device.projects[1] = changed.append(PJ.compile_spec(PJ.ProjectSpec(bpm=99), virtual_device.projects[1], {})[0]) or changed[0]
    changed, band.during = [], during
    srv.play_pattern(bpm=120, bars=1, scene=1, solo=["B"], wait=True)
    assert virtual_device.projects[1] == original
    assert [Path(c["path"]).read_bytes() == changed[0] for c in srv.list_checkpoints(1, kind="play")] == [False, True]


# ----------------------------------------------------------------------------- what is refused

@pytest.mark.parametrize("args, said", [
    ({"solo": ["B"], "stems": True}, "give one of them"), ({"solo": ["B"], "controls": [{"kind": "bend", "value": 1, "step": 0}]}, "controls cannot be combined with solo or stems"),
    ({"stems": True, "controls": [{"kind": "fx_x", "value": 1, "step": 0}]}, "controls cannot be combined"), ({"stems": True, "record": False}, "stems compares recordings")])
def test_what_does_not_go_together_costs_nothing(virtual_device, band, args, said):
    with pytest.raises(ToolError, match=said):
        srv.play_pattern(bpm=120, bars=1, **args)
    assert virtual_device.operations == [] and srv.JOBS.all() == []


def test_what_cannot_be_played_is_refused_before_a_write(virtual_device, band, monkeypatch):
    for args, said in (({"scene": 1, "solo": ["D"]}, "scene 1 has hits in groups A, B, C, not in group D"), ({"scene": 7, "stems": True}, "there is no scene 7")):
        with pytest.raises(ToolError, match=said):
            srv.play_pattern(bpm=120, bars=1, wait=True, **args)
    kept = virtual_device.projects[1]
    virtual_device.projects[1] = written_out(make_project(scenes=97, patterns={}))
    with pytest.raises(ToolError, match="97 scenes and playing groups alone needs 4 more, over the limit of 99"):
        srv.play_pattern(bpm=120, bars=1, stems=True, wait=True)
    virtual_device.projects[1] = written_out(make_project(scenes=1, patterns={f"C{n:02d}": {"events": []} for n in range(1, 100)}))
    with pytest.raises(ToolError, match="one group has all 99"):
        srv.play_pattern(bpm=120, bars=1, stems=True, wait=True)
    virtual_device.projects[1] = kept
    monkeypatch.setattr(srv, "find_audio_input", lambda _hint: None)
    with pytest.raises(ToolError, match="no EP-133 audio device"):
        srv.play_pattern(bpm=120, bars=1, stems=True, wait=True)
    assert virtual_device.calls("write_project_archive") == [] and srv.list_checkpoints(kind=None) == [] and band.scenes == []


# ----------------------------------------------------------------------------- what the results say

def test_a_device_without_the_clock_is_noticed_after_one_group(virtual_device, band):
    original, band.silent = virtual_device.projects[1], True
    with pytest.raises(ToolError, match="ClockNotReceived.*human_steps"):
        srv.play_pattern(bpm=240, bars=1, scene=1, stems=True, wait=True)
    assert len(band.scenes) == 1 and virtual_device.projects[1] == original


def test_notes_that_did_not_come_back_and_another_time_signature(virtual_device, band):
    virtual_device.projects[1] = _scenes_patched(virtual_device.projects[1], 7 + 4, 3)
    band.lost = 1
    r = srv.play_pattern(bpm=240, bars=2, scene=1, stems=True, wait=True)
    assert r["missing"]["A"] == {"midi_note_ons": 7, "expected_events": 8} and set(r["missing"]) == set("ABC")
    assert "scene 1 (3/4)" in r["time_signature"] and _writes(virtual_device)[0]["scenes"][-1]["time_signature"] == [3, 4]


def test_the_estimate_counts_the_writes(virtual_device, band):
    solo = srv.play_pattern(bpm=240, bars=1, scene=1, solo=["B"])
    assert finished(solo["job_id"])["status"] == "done" and 3 * srv.WRITE_SECONDS < solo["expected_seconds"] < 50
    stems = srv.play_pattern(bpm=240, bars=1, scene=1, stems=True)
    assert finished(stems["job_id"])["status"] == "done" and 6 * srv.WRITE_SECONDS < stems["expected_seconds"] < 100
