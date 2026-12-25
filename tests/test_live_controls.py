"""Bend, vibrato, sustain and the effect's knobs moved while notes play: the exact MIDI messages, what the project's effect is left at,
and what is refused. The ports and the clock are the fakes of test_playback_offline, the project is on the virtual device."""
import threading

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from ko_bridge import midi, player
from ko_bridge import project as PJ
from ko_bridge import server as srv
from ko_bridge.jobs import Cancelled

from .test_playback_offline import FakeMidi, FakeTime
from .virtual_ep133 import make_project

NOTE = {"time_s": 0.0, "note": 36, "duration_s": 0.5}
CENTRED = [("pitchwheel", 0), (1, 0), (64, 0)]


def moves(m: FakeMidi, channel: int | None = None) -> list[tuple]:
    """What went out besides notes, clock and transport: (controller, value), or ("pitchwheel", pitch)."""
    return [(x.type, x.pitch) if x.type == "pitchwheel" else (x.control, x.value) for x in m.log
            if x.type in ("pitchwheel", "control_change") and channel in (None, x.channel)]


@pytest.fixture
def port(virtual_device, monkeypatch) -> FakeMidi:
    """Project 2 is active, with a filter at X 0.5 and Y 0.2 and pad A 1 on channel 2 of its own; what the bridge sends is in the log."""
    base = make_project(scenes=2, pads={("A", 7): {"slot": 1, "trimEnd": 100, "midiChannel": 2, "playMode": 1}})
    virtual_device.projects[2] = PJ.compile_spec(PJ.ProjectSpec(fx={"type": "filter", "x": 0.5, "y": 0.2}), base, {})[0]
    clock, m = FakeTime(), FakeMidi(channel=0)
    for module in (midi, player):
        monkeypatch.setattr(module, "time", clock)
    monkeypatch.setattr(srv, "Midi", lambda _hint: m)
    monkeypatch.setattr(srv, "SETTLE_SECONDS", 0.0)
    return m


# ----------------------------------------------------------------------------- the messages

@pytest.mark.parametrize("kind, value, message", [
    ("bend", 1, ("pitchwheel", 8191)), ("bend", -1, ("pitchwheel", -8192)), ("bend", 0.5, ("pitchwheel", 4096)), ("bend", 0, ("pitchwheel", 0)),
    ("vibrato", 1, (1, 127)), ("vibrato", 0, (1, 0)), ("vibrato", 0.5, (1, 64)), ("sustain", 0.5, (64, 127)), ("sustain", 0.49, (64, 0)),
    ("fx_x", 1, (12, 127)), ("fx_x", 0, (12, 1)), ("fx_x", 0.5, (12, 64)), ("fx_y", 0.25, (13, 32)), ("fx_y", 0, (13, 1)),
])
def test_each_kind_is_one_message_in_both_tools(port, kind, value, message):
    srv.play_notes([NOTE], controls=[{"kind": kind, "value": value, "time_s": 0.2, "channel": 3}], keep_effect=True, record=False, wait=True)
    assert moves(port) == [message, *CENTRED] and {x.channel for x in port.log if x.type != "note_on" and x.type != "note_off"} == {2}
    assert [x.type for x in port.log][:3] == ["note_on", message[0] if message[0] == "pitchwheel" else "control_change", "note_off"]
    port.log.clear()
    srv.play_pattern(bpm=120, bars=1, controls=[{"kind": kind, "value": value, "step": 2.5, "channel": 3}], keep_effect=True, record=False, wait=True)
    assert moves(port) == [message, *CENTRED]
    assert port.types()[:17] == ["start"] + ["clock"] * 16 and port.types()[17] != "clock" and port.types()[-1] == "stop", "right after clock 15, which is step 2.5"


def test_a_control_goes_out_before_a_note_and_a_note_off_of_the_same_time(port):
    controls = [{"kind": "sustain", "value": 0, "time_s": 0.8}, {"kind": "sustain", "value": 1, "time_s": 0.5}, {"kind": "bend", "value": 1, "time_s": 0.0}]
    srv.play_notes([NOTE], controls=controls, record=False, wait=True)
    assert port.types() == ["pitchwheel", "note_on", "control_change", "note_off", "control_change", "pitchwheel", "control_change", "control_change"]
    assert moves(port) == [("pitchwheel", 8191), (64, 127), (64, 0), *CENTRED]


def test_controls_can_be_played_without_a_note(port):
    r = srv.play_notes([], controls=[{"kind": "vibrato", "value": 1, "time_s": 0.1}], record=False, wait=True)
    assert moves(port) == [(1, 127), *CENTRED] and r["sent"] == []


# ----------------------------------------------------------------------------- the effect

def test_the_knobs_go_back_to_where_the_project_had_them(virtual_device, port):
    before = virtual_device.projects[2]
    controls = [{"kind": "fx_x", "value": 0.1, "time_s": 0.1}, {"kind": "fx_x", "value": 1, "time_s": 0.3}]
    r = srv.play_notes([NOTE], controls=controls, record=False, wait=True)
    assert moves(port) == [(12, 13), (12, 127), *CENTRED, (12, 64), (13, 25)]
    effect = r["effect"]
    assert (effect["type"], effect["before"], effect["left"]) == ("filter", {"x": 0.5, "y": 0.2}, {"x": 0.504, "y": 0.197}) and "stores knob moves in the project" in effect["note"]
    saved, = srv.list_checkpoints(2, kind="play")
    assert effect["checkpoint"] == saved["path"] and open(saved["path"], "rb").read() == before and srv.list_checkpoints(2) == []
    assert virtual_device.calls("write_project_archive") == []


@pytest.mark.parametrize("scene", [None, 2])
def test_the_knobs_go_back_after_a_pattern_and_before_the_cursor_does(virtual_device, port, scene):
    before, order = virtual_device.projects[2], []
    port.on_send = lambda _n, msg: order.append(msg.type if msg.type != "control_change" else msg.control)
    virtual_device.before("write_project_archive", lambda _op: order.append("write"))
    r = srv.play_pattern(bpm=120, bars=1, scene=scene, controls=[{"kind": "fx_y", "value": 1, "step": 0}], record=False, wait=True)
    assert moves(port) == [(13, 127), *CENTRED, (12, 64), (13, 25)] and order[order.index("stop"):] == ["stop", 12, 13] + ["write"] * (scene is not None)
    assert r["effect"]["left"] == {"x": 0.504, "y": 0.197} and open(r["effect"]["checkpoint"], "rb").read() == before, "from before the cursor was moved"


def test_the_knobs_stay_when_asked(port):
    r = srv.play_notes([NOTE], controls=[{"kind": "fx_x", "value": 0.25, "time_s": 0.1}], keep_effect=True, record=False, wait=True)
    assert moves(port) == [(12, 32), *CENTRED] and r["effect"]["left"] == {"x": 0.252, "y": 0.2}


def test_without_an_effect_control_the_project_is_not_read_and_the_knobs_not_touched(virtual_device, port):
    r = srv.play_notes([NOTE], controls=[{"kind": "bend", "value": 1, "time_s": 0.1}], record=False, wait=True)
    assert virtual_device.operations == [] and "effect" not in r and not {12, 13} & {c for c, _v in moves(port)}


@pytest.mark.parametrize("play", [lambda c: srv.play_notes([NOTE], controls=[{**c, "time_s": 0}], record=False, wait=True),
                                  lambda c: srv.play_pattern(bars=1, controls=[{**c, "step": 0}], record=False, wait=True)], ids=["notes", "pattern"])
def test_the_knobs_of_no_effect_are_refused(virtual_device, port, monkeypatch, play):
    for off in (PJ.compile_spec(PJ.ProjectSpec(fx={"type": "off"}), virtual_device.projects[2], {})[0], make_project(scenes=1, fx=False)):
        virtual_device.projects[2] = off
        with pytest.raises(ToolError, match="nothing to move: the effect of project 2 is off. Set one with write_project first"):
            play({"kind": "fx_x", "value": 0.5})
    monkeypatch.setattr(srv.EP133, "active_project", lambda self: {"fid": None, "project": None})
    with pytest.raises(ToolError, match="not known which project is active"):
        play({"kind": "fx_y", "value": 0.5})
    assert port.log == [] and srv.list_checkpoints(kind=None) == []


# ----------------------------------------------------------------------------- however it ends

def test_a_cancelled_phrase_leaves_no_control_moved(port):
    cancel = threading.Event()
    port.on_send = lambda n, _msg: cancel.set() if n == 4 else None
    controls = [{"time_s": 0.0, **midi.live_control("bend", 1), "channel": 3}, {"time_s": 0.0, **midi.live_control("sustain", 1), "channel": 1}]
    with pytest.raises(Cancelled):
        player.play_notes(port, [NOTE, {**NOTE, "time_s": 0.1, "note": 40}], controls=controls, cancel=cancel)
    assert port.held() == [] and moves(port, 3) == [("pitchwheel", 8191), *CENTRED] and moves(port, 1) == [(64, 127), *CENTRED]


@pytest.mark.parametrize("keep", [False, True])
def test_a_phrase_that_fails_puts_the_knobs_back_too(port, keep):
    port.fail = {3}
    with pytest.raises(ToolError, match="send 3 failed"):
        srv.play_notes([NOTE], controls=[{"kind": "fx_x", "value": 1, "time_s": 0.1}], keep_effect=keep, record=False, wait=True)
    assert port.held() == [] and [x for x in moves(port) if x[0] in (12, 13)] == [(12, 127)] + [(12, 64), (13, 25)] * (not keep)


def test_a_cancelled_pattern_puts_everything_back(port):
    def on_send(n, _msg):
        if n == 21:
            srv.JOBS.stop()
            assert threading.current_thread()._halt.wait(10)
    port.on_send = on_send
    controls = [{"kind": "fx_x", "value": 1, "step": 1}, {"kind": "vibrato", "value": 1, "step": 1.5}, {"kind": "fx_x", "value": 0, "step": 12}]
    r = srv.play_pattern(bpm=120, bars=1, controls=controls, record=False, wait=True)
    assert r["cancelled"] is True and moves(port) == [(12, 127), (1, 127), *CENTRED, (12, 64), (13, 25)] and port.types().count("stop") == 1


def test_a_cancelled_pattern_reports_the_knobs_it_left(port):
    def on_send(n, _msg):
        if n == 21:
            srv.JOBS.stop()
            assert threading.current_thread()._halt.wait(10)
    port.on_send = on_send
    controls = [{"kind": "fx_x", "value": 1, "step": 1}, {"kind": "fx_x", "value": 0, "step": 12}]
    assert srv.play_pattern(bpm=120, bars=1, controls=controls, keep_effect=True, record=False, wait=True)["effect"]["left"] == {"x": 1.0, "y": 0.2}


@pytest.mark.parametrize("played", [True, False])
def test_knobs_that_could_not_be_sent_back_are_reported_with_the_checkpoint(port, played):
    """The messages: note on, knob, note off, three to centre the controls, then the way back; or the note off fails already."""
    port.fail = {7} if played else range(3, 100)
    args = dict(controls=[{"kind": "fx_x", "value": 1, "time_s": 0.1}], record=False, wait=True)
    if played:
        said = srv.play_notes([NOTE], **args)["warning"]
    else:
        with pytest.raises(ToolError, match="send 3 failed. Besides, ") as ex:
            srv.play_notes([NOTE], **args)
        said = str(ex.value)
    assert "knobs may not be back" in said and srv.list_checkpoints(2, kind="play")[0]["path"] in said


# ----------------------------------------------------------------------------- what the caller is told

def test_controls_that_reach_no_pad_of_their_own_channel(port):
    bend, knob = {"kind": "bend", "value": 1}, {"kind": "fx_x", "value": 1}
    r = srv.play_notes([NOTE], controls=[{**bend, "time_s": 0}], record=False, wait=True)
    assert r["note"] == srv.OWN_CHANNEL_ONLY and "warning" not in r, "the project was not read"
    r = srv.play_notes([NOTE], controls=[{**bend, "time_s": 0}, {**knob, "time_s": 0}], record=False, wait=True)
    assert "no pad of the project has channel 1 as its own midi_channel" in r["warning"] and srv.OWN_CHANNEL_ONLY in r["warning"] and "note" not in r
    assert "warning" not in srv.play_notes([NOTE], controls=[{**bend, "time_s": 0, "channel": 2}, {**knob, "time_s": 0}], record=False, wait=True)
    r = srv.play_pattern(bars=1, controls=[{**bend, "step": 0}, {**bend, "step": 1, "channel": 2}, {**bend, "step": 1, "channel": 7}], record=False, wait=True)
    assert "has channel 1, 7 as its own" in r["warning"]
    r = srv.play_pattern(bars=1, controls=[{**bend, "step": 0, "channel": 2}], record=False, wait=True)
    assert "warning" not in r and srv.OWN_CHANNEL_ONLY not in r["note"]
    assert "warning" not in srv.play_pattern(bars=1, controls=[{**knob, "step": 0}], record=False, wait=True), "the knobs need no such pad"


def test_a_note_no_pad_answers_is_pointed_out(port):
    r = srv.play_notes([NOTE, {**NOTE, "note": 35}, {**NOTE, "note": 84}, {**NOTE, "note": 100, "channel": 2}], record=False, wait=True)
    assert "note 35, 84 without a channel" in r["warning"] and "36-83" in r["warning"] and r["sent_total"] == 4
    assert "warning" not in srv.play_notes([{**NOTE, "note": n} for n in (36, 83)] + [{**NOTE, "note": 0, "channel": 2}], record=False, wait=True)


@pytest.mark.parametrize("play, control, said", [
    ("notes", {"kind": "bend", "value": 1, "step": 0}, "play_notes says when it comes with `time_s`, not with `step`"),
    ("notes", {"kind": "bend", "value": 1}, "with `time_s`"),
    ("pattern", {"kind": "bend", "value": 1, "time_s": 0}, "play_pattern says when it comes with `step`, not with `time_s`"),
    ("pattern", {"kind": "bend", "value": 1, "time_s": 0, "step": 0}, "with `step`"),
    ("pattern", {"kind": "bend", "value": 1, "step": 16}, r"step 16 is beyond the 1 bars that are played \(16 steps\)"),
    ("notes", {"kind": "vibrato", "value": -0.5, "time_s": 0}, "vibrato goes from 0 to 1"),
    ("notes", {"kind": "bend", "value": 1.5, "time_s": 0}, "less than or equal to 1"),
])
def test_a_control_that_makes_no_sense_is_refused(virtual_device, port, play, control, said):
    with pytest.raises(ToolError, match=said):
        if play == "notes":
            srv.play_notes([NOTE], controls=[control], record=False, wait=True)
        else:
            srv.play_pattern(bars=1, controls=[control], record=False, wait=True)
    assert port.log == [] and virtual_device.operations == []
