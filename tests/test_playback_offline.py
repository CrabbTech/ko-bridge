"""Playback without the instrument: what goes out over MIDI when a play ends, is cancelled or fails, which port and audio device
are chosen, and when PortAudio's device list is read again. Every port, stream and clock here is a fake."""
from __future__ import annotations

import threading
from types import SimpleNamespace

import mido
import numpy as np
import pytest

from ko_bridge import audio, midi, player
from ko_bridge.jobs import Cancelled

PHRASE = [{"time_s": 0.0, "note": 36, "duration_s": 0.3, "channel": 1},
          {"time_s": 0.1, "note": 48, "duration_s": 0.5, "channel": 3},
          {"time_s": 0.2, "note": 60, "duration_s": 0.1},
          {"time_s": 0.9, "note": 36, "duration_s": 0.1, "channel": 1}]
OWN = 5         # the channel (0-15) of the connection, for events that name none
CLOCKS_PER_BAR = 4 * 24


class FakeTime:
    """A clock that moves only when somebody sleeps."""

    def __init__(self):
        self.now = 1000.0

    def perf_counter(self) -> float:
        return self.now

    monotonic = perf_counter

    def sleep(self, seconds: float) -> None:
        self.now += max(seconds, 1e-9)              # a wait too short for the float at `now` must still end


class FakeMidi(midi.Midi):
    """The real Midi over a port that keeps what was sent. Sends are counted from 1; those in `fail` raise and are not kept."""

    def __init__(self, fail=(), on_send=None, channel: int = OWN):
        super().__init__(channel=channel)
        self.log: list[mido.Message] = []
        self.count = 0
        self.fail, self.on_send = fail, on_send
        self.open()

    def push(self, msg: mido.Message) -> None:
        self.count += 1
        if self.on_send is not None:
            self.on_send(self.count, msg)
        if self.count in self.fail:
            raise OSError(f"send {self.count} failed")
        self.log.append(msg)

    def open(self) -> "FakeMidi":
        self._out = SimpleNamespace(send=self.push, close=lambda: None)
        return self

    def types(self) -> list[str]:
        return [m.type for m in self.log]

    def controls(self) -> list[tuple[int, int, int]]:
        return [(m.channel, m.control, m.value) for m in self.log if m.type == "control_change"]

    def held(self) -> list[tuple[int, int]]:
        """The (channel, note) pairs that were switched on and never off again."""
        on: list[tuple[int, int]] = []
        for m in self.log:
            if m.type == "note_on":
                on.append((m.channel, m.note))
            elif m.type == "note_off" and (m.channel, m.note) in on:
                on.remove((m.channel, m.note))
        return on


class FakeSoundDevice:
    """Stands in for the sounddevice module: `now` is what PortAudio has listed, `plugged` what it lists once initialised again."""

    class PortAudioError(Exception):
        pass

    def __init__(self, now=(), plugged=None):
        self.now, self.plugged = list(now), list(now if plugged is None else plugged)
        self.calls: list[str] = []
        self.open_streams = 0
        self.up = True
        self.fail_open = self.fail_start = self.fail_initialize = False

    def query_devices(self):
        if not self.up:
            raise self.PortAudioError("PortAudio not initialized")
        return self.now

    def _terminate(self):
        assert self.open_streams == 0, "PortAudio was re-initialised under an open stream"
        self.calls.append("terminate")
        if not self.up:
            raise self.PortAudioError("PortAudio not initialized")
        self.up = False

    def _initialize(self):
        self.calls.append("initialize")
        if self.fail_initialize:
            raise self.PortAudioError("no")
        self.up, self.now = True, self.plugged

    def InputStream(self, callback, channels, **_kw):
        if self.fail_open:
            raise self.PortAudioError("cannot open")
        module = self

        class Stream:
            time = 1.0

            def start(self):
                if module.fail_start:
                    raise module.PortAudioError("cannot start")
                callback(np.zeros((48000, channels), np.float32), 48000, SimpleNamespace(inputBufferAdcTime=1.0), None)

            def stop(self):
                pass

            def close(self):
                module.open_streams -= 1

        self.open_streams += 1
        return Stream()


def device(name: str, inputs: int = 2) -> dict:
    return {"name": name, "max_input_channels": inputs, "max_output_channels": 2, "default_samplerate": 48000.0}


def refuse(*_a, **_kw):
    raise AssertionError("a test reached for a real MIDI port")


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    """No test here can reach a port, an audio device or the wall clock; returns what stands in for them."""
    ports = SimpleNamespace(outputs=["EP-133"], inputs=["EP-133"])
    monkeypatch.setattr(midi, "mido", SimpleNamespace(Message=mido.Message, get_output_names=lambda: ports.outputs,
                                                      get_input_names=lambda: ports.inputs, open_output=refuse, open_input=refuse))
    clock, sd = FakeTime(), FakeSoundDevice([device("EP-133")])
    for module in (midi, player, audio):
        monkeypatch.setattr(module, "time", clock)
    monkeypatch.setattr(audio, "sd", sd)
    monkeypatch.setattr(audio, "_last_refresh", None)
    yield SimpleNamespace(ports=ports, time=clock, sd=sd, use=lambda other: monkeypatch.setattr(audio, "sd", other))
    assert audio._open_streams == 0


# ------------------------------------------------------------------ play_notes

def test_notes_go_off_on_the_channel_they_went_on(fakes):
    m = FakeMidi()
    out = player.play_notes(m, PHRASE)
    ons = [(x.channel, x.note) for x in m.log if x.type == "note_on"]
    offs = [(x.channel, x.note) for x in m.log if x.type == "note_off"]
    assert ons == [(0, 36), (2, 48), (OWN, 60), (0, 36)]
    assert sorted(offs) == sorted(ons) and m.held() == []
    assert m.controls() == []                       # nothing else is sent when all went well
    assert [s["time_s"] for s in out["sent"]] == pytest.approx([0.0, 0.1, 0.2, 0.9], abs=0.002)
    assert "warning" not in out


def test_notes_cancelled_mid_phrase_are_released(fakes):
    cancel = threading.Event()
    m = FakeMidi(on_send=lambda n, _msg: cancel.set() if n == 2 else None)
    with pytest.raises(Cancelled):
        player.play_notes(m, PHRASE, audio_device=0, cancel=cancel)
    assert m.types()[:2] == ["note_on", "note_on"]
    assert m.types().count("note_off") == 2 and m.held() == []
    assert sorted(m.controls()) == [(0, 64, 0), (0, 123, 0), (2, 64, 0), (2, 123, 0)]
    assert m.types()[-4:] == ["control_change"] * 4
    assert fakes.sd.open_streams == 0


def test_notes_cancelled_before_the_first_send_nothing(fakes):
    cancel = threading.Event()
    cancel.set()
    m = FakeMidi()
    with pytest.raises(Cancelled):
        player.play_notes(m, PHRASE, cancel=cancel)
    assert m.log == []


def test_third_note_on_failing_releases_the_first_two(fakes):
    m = FakeMidi(fail={3})
    with pytest.raises(OSError, match="send 3 failed"):
        player.play_notes(m, PHRASE, audio_device=0)
    assert [(x.channel, x.note) for x in m.log if x.type == "note_on"] == [(0, 36), (2, 48)]
    assert m.held() == []
    assert {(ch, 123, 0) for ch in (0, 2, OWN)} | {(ch, 64, 0) for ch in (0, 2, OWN)} == set(m.controls())
    assert fakes.sd.open_streams == 0


@pytest.mark.parametrize("nth", range(1, 9))
def test_no_single_failed_send_leaves_a_note_on(fakes, nth):
    m = FakeMidi(fail={nth})
    with pytest.raises(OSError, match=f"send {nth} failed"):
        player.play_notes(m, PHRASE)
    assert m.held() == []
    assert {c for _ch, c, _v in m.controls()} == {64, 123}


def test_an_impossible_note_does_not_keep_the_others_from_being_released(fakes):
    m = FakeMidi()
    with pytest.raises(ValueError):
        player.play_notes(m, [PHRASE[0], {"time_s": 0.1, "note": 200, "channel": 1}])
    assert m.held() == [] and (0, 123, 0) in m.controls()


def test_a_failing_clean_up_does_not_hide_the_first_error(fakes):
    m = FakeMidi(fail=range(3, 100))
    with pytest.raises(OSError, match="send 3 failed") as caught:
        player.play_notes(m, PHRASE)
    assert any("send 4 failed" in note for note in caught.value.__notes__)


def test_notes_with_a_recorder_that_does_not_start(fakes):
    fakes.sd.fail_start = True
    m = FakeMidi()
    with pytest.raises(fakes.sd.PortAudioError):
        player.play_notes(m, PHRASE, audio_device=0)
    assert m.log == [] and fakes.sd.open_streams == 0


# ------------------------------------------------------------------ ClockDriver and play_pattern

@pytest.mark.parametrize("bpm,bars", [(120.0, 1), (171.5, 3)])
def test_pattern_is_start_then_24_clocks_per_quarter_then_stop(fakes, bpm, bars):
    m = FakeMidi()
    began = fakes.time.now
    out = player.play_pattern(m, bpm, bars, audio_device=0, pre_roll=0.5, tail=1.0)
    assert m.types() == ["start"] + ["clock"] * (bars * CLOCKS_PER_BAR) + ["stop"]
    assert out["clocks_sent"] == bars * CLOCKS_PER_BAR and out["cancelled"] is False
    last_clock = (bars * CLOCKS_PER_BAR - 1) * 60.0 / (bpm * 24)
    assert fakes.time.now - began == pytest.approx(0.5 + last_clock + 1.0, abs=0.005)
    assert m.on_message_hook is None and m._capture is None and fakes.sd.open_streams == 0


def test_clocks_are_a_24th_of_a_quarter_note_apart(fakes):
    driver = midi.ClockDriver(FakeMidi(), 100.0, clocks=48)
    driver.run()
    gaps = np.diff(driver.clock_times)
    assert len(gaps) == 47 and gaps == pytest.approx(60.0 / 100.0 / 24, abs=1e-6)
    assert driver.clock_times[0] == driver.started_at and driver.error is None and driver.stopped_at is not None


def test_clock_without_stop_when_asked(fakes):
    m = FakeMidi()
    midi.ClockDriver(m, 120.0, clocks=3, send_stop=False).run()
    assert m.types() == ["start", "clock", "clock", "clock"]


@pytest.mark.parametrize("nth", [1, 2, 11, CLOCKS_PER_BAR + 2])
@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_a_failed_send_still_ends_in_stop(fakes, nth):
    """The nth send is START, the first clock, the tenth clock, and STOP itself."""
    m = FakeMidi(fail={nth})
    driver = midi.ClockDriver(m, 120.0, clocks=CLOCKS_PER_BAR)
    driver.start()
    driver.join(10)
    assert not driver.is_alive()
    assert m.types()[-1] == "stop" and m.types().count("stop") == 1
    if nth <= CLOCKS_PER_BAR + 1:
        assert isinstance(driver.error, OSError) and str(driver.error) == f"send {nth} failed"
    else:
        assert driver.error is None                 # the second try got through


def test_no_stop_when_start_was_never_sent(fakes):
    def on_start():
        raise ValueError("no mark")
    m = FakeMidi()
    driver = midi.ClockDriver(m, 120.0, clocks=4, on_start=on_start)
    with pytest.raises(ValueError, match="no mark"):
        driver.run()
    assert m.log == [] and isinstance(driver.error, ValueError)


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_pattern_reports_a_dead_clock(fakes):
    m = FakeMidi(fail={11})
    with pytest.raises(RuntimeError, match=r"MIDI clock failed after 9 of 96 clocks.*OSError: send 11 failed"):
        player.play_pattern(m, 120.0, 1, audio_device=0)
    assert m.types() == ["start"] + ["clock"] * 9 + ["stop"]
    assert m.on_message_hook is None and m._capture is None and fakes.sd.open_streams == 0


def test_pattern_cancelled_while_clocked(fakes):
    cancel = threading.Event()

    def on_send(n, _msg):
        if n == 21:                                 # hold the clock here until the player has asked it to halt
            cancel.set()
            assert threading.current_thread()._halt.wait(10)
    m = FakeMidi(on_send=on_send)
    out = player.play_pattern(m, 120.0, 2, audio_device=0, cancel=cancel)
    assert out["cancelled"] is True and out["clocks_sent"] == 20
    assert m.types() == ["start"] + ["clock"] * 20 + ["stop"]
    assert m.on_message_hook is None and fakes.sd.open_streams == 0
    assert not any(t.name == "ko-bridge-clock" for t in threading.enumerate())


def test_pattern_cancelled_before_the_clock(fakes):
    cancel = threading.Event()
    cancel.set()
    m = FakeMidi()
    with pytest.raises(Cancelled):
        player.play_pattern(m, 120.0, 1, audio_device=0, cancel=cancel)
    assert m.log == [] and m.on_message_hook is None and m._capture is None and fakes.sd.open_streams == 0


def test_pattern_interrupted_while_the_clock_runs(fakes, monkeypatch):
    running = threading.Event()

    def on_send(n, _msg):
        if n == 5:
            running.set()
            assert threading.current_thread()._halt.wait(10)
    m = FakeMidi(on_send=on_send)
    join = midi.ClockDriver.join

    def interrupted(self, timeout=None):
        if timeout is not None:
            assert running.wait(10)
            raise KeyboardInterrupt
        join(self)
    monkeypatch.setattr(midi.ClockDriver, "join", interrupted)
    with pytest.raises(KeyboardInterrupt):
        player.play_pattern(m, 120.0, 1, audio_device=0)
    assert m.types() == ["start"] + ["clock"] * 4 + ["stop"]
    assert m.on_message_hook is None and fakes.sd.open_streams == 0


def test_pattern_with_a_recorder_that_does_not_open(fakes):
    fakes.sd.fail_open = True
    m = FakeMidi()
    with pytest.raises(fakes.sd.PortAudioError):
        player.play_pattern(m, 120.0, 1, audio_device=0)
    assert m.log == [] and m.on_message_hook is None and m._capture is None


def test_automated_channels_are_reset_before_stop(fakes):
    m = FakeMidi()
    automation = {0: [{"kind": "cc", "control": 12, "value": 90}], 2: [{"kind": "pitchwheel", "pitch": -4096, "channel": 9}],
                  50: [{"kind": "cc", "control": 1, "value": 90, "channel": 2}]}        # after the end: never sent
    midi.ClockDriver(m, 120.0, clocks=4, clock_automation=automation).run()
    end = m.log[-7:]
    assert end[-1].type == "stop" and m.controls()[0] == (OWN, 12, 90)
    for ch in (OWN, 9):
        assert [x.pitch for x in end if x.type == "pitchwheel" and x.channel == ch] == [0]
        assert [(x.control, x.value) for x in end if x.type == "control_change" and x.channel == ch] == [(1, 0), (64, 0)]
    assert not any(x.channel == 2 for x in m.log if hasattr(x, "channel"))


def test_automation_is_reset_when_a_clock_fails(fakes):
    m = FakeMidi(fail={4})                          # START, clock, controller, clock
    driver = midi.ClockDriver(m, 120.0, clocks=8, clock_automation={0: [{"kind": "cc", "control": 1, "value": 90}]})
    with pytest.raises(OSError, match="send 4 failed"):
        driver.run()
    assert m.controls() == [(OWN, 1, 90), (OWN, 1, 0), (OWN, 64, 0)] and m.types()[-1] == "stop"


# ------------------------------------------------------------------ Midi

def test_panic_covers_every_channel(fakes):
    m = FakeMidi()
    m.panic()
    assert m.types().count("stop") == 1 and m.types()[0] == "stop"
    assert sorted(m.controls()) == [(ch, control, 0) for ch in range(16) for control in (1, 64, 123)]
    assert [(x.channel, x.pitch) for x in m.log if x.type == "pitchwheel"] == [(ch, 0) for ch in range(16)]


@pytest.mark.parametrize("way", ["panic", "reset_controllers", "release", "clock automation", "a phrase that fails"])
def test_nothing_that_silences_or_resets_moves_the_knobs_of_the_effect(fakes, way):
    """CC 12 and CC 13 are knob moves at every value, 0 too, and the device keeps them in the project (measured 2026-12-24)."""
    m = FakeMidi(fail={3} if way == "a phrase that fails" else ())
    if way == "panic":
        m.panic()
    elif way == "reset_controllers":
        m.reset_controllers()
        m.reset_controllers(3)
    elif way == "release":
        m.release([(36, 0)], [0, OWN])
    elif way == "clock automation":
        midi.ClockDriver(m, 120.0, clocks=4, clock_automation={0: [{"kind": "pitchwheel", "amount": 1.0}]}).run()
    else:
        with pytest.raises(OSError):
            player.play_notes(m, PHRASE)
    assert m.controls() and not {12, 13} & {control for _ch, control, _value in m.controls()}


def test_panic_goes_on_past_a_failed_send(fakes):
    whole = FakeMidi()
    whole.panic()
    m = FakeMidi(fail={1, 20})
    with pytest.raises(OSError, match="send 1 failed"):
        m.panic()
    assert m.log == [x for i, x in enumerate(whole.log, 1) if i not in (1, 20)]


def test_a_raising_hook_is_kept_and_not_passed_on(fakes):
    def hook(_t, msg):
        raise KeyError(msg.note)
    m = FakeMidi()
    m.on_message_hook = hook
    m.capture_start()
    for note in range(midi.HOOK_ERRORS_KEPT + 5):
        m._on_message(mido.Message("note_on", note=note))
    assert m.hook_errors == [f"KeyError: {n}" for n in range(midi.HOOK_ERRORS_KEPT)]
    assert len(m.capture_stop()) == midi.HOOK_ERRORS_KEPT + 5


def test_a_raising_hook_is_a_warning_in_the_result(fakes, monkeypatch):
    def device_plays(n, _msg):
        if n == 3:
            m._on_message(mido.Message("note_on", note=40, velocity=90, channel=1))
    m = FakeMidi(on_send=device_plays)
    out = player.play_pattern(m, 120.0, 1, audio_device=0)
    assert [(x["note"], x["channel"]) for x in out["midi_note_ons"]] == [(40, 2)]
    assert len(out["midi_marks"]) == 1 and "warning" not in out

    mark = audio.Recorder.mark
    monkeypatch.setattr(audio.Recorder, "mark", lambda self, label: mark(self, label) if label == "start" else 1 / 0)
    m = FakeMidi(on_send=device_plays)
    out = player.play_pattern(m, 120.0, 1, audio_device=0)
    assert "ZeroDivisionError" in out["warning"] and len(out["midi_note_ons"]) == 1

    m = FakeMidi(on_send=device_plays)
    m.on_message_hook = lambda _t, _msg: 1 / 0
    assert "ZeroDivisionError" in player.play_notes(m, PHRASE)["warning"]


@pytest.mark.parametrize("names,found", [(["OP-1", "EP-133"], "EP-133"), (["EP-133"], "EP-133"), (["OP-1"], None), ([], None),
                                         (["EP-133 Port 2", "ep-133"], "ep-133"), (["OP-1", "K.O. EP-133 II"], "K.O. EP-133 II")])
def test_find_port(names, found):
    assert midi.find_port(names, "EP-133") == found


@pytest.mark.parametrize("names", [["EP-133 A", "OP-1", "EP-133 B"], ["EP-133", "EP-133"]])
def test_find_port_refuses_to_guess(names):
    with pytest.raises(RuntimeError, match="midi_hint") as caught:
        midi.find_port(names, "EP-133")
    assert all(n in str(caught.value) for n in names if "EP" in n) and "OP-1" not in str(caught.value)


def test_midi_never_takes_another_instrument(fakes):
    fakes.ports.outputs, fakes.ports.inputs = ["OP-1", "EP-133"], ["OP-1", "EP-133"]
    m = midi.Midi("EP-133")
    assert (m.out_name, m.in_name) == ("EP-133", "EP-133")
    fakes.ports.outputs = ["OP-1"]
    with pytest.raises(RuntimeError, match="no MIDI port matching"):
        midi.Midi("EP-133")
    fakes.ports.outputs = ["EP-133 A", "EP-133 B"]
    with pytest.raises(RuntimeError, match="set midi_hint"):
        midi.Midi("EP-133")


# ------------------------------------------------------------------ the audio device

OTHERS = [device("Built-in Microphone", 1), device("OP-1", 10)]
REFRESH = ["terminate", "initialize"]


def test_audio_input_that_is_listed_needs_no_refresh(fakes):
    fakes.use(sd := FakeSoundDevice([*OTHERS, device("EP-133", 0), device("EP-133")]))
    found = audio.find_audio_input("ep-133")
    assert (found["index"], found["name"], found["inputs"]) == (3, "EP-133", 2)
    assert sd.calls == []


def test_audio_input_plugged_in_later_is_found_after_one_refresh(fakes):
    fakes.use(sd := FakeSoundDevice(OTHERS, plugged=[*OTHERS, device("EP-133")]))
    assert audio.find_audio_input("EP-133")["index"] == 2
    assert audio.find_audio_input("EP-133")["index"] == 2
    assert sd.calls == REFRESH


def test_no_refresh_under_an_open_stream(fakes):
    fakes.use(sd := FakeSoundDevice(OTHERS, plugged=[device("EP-133")]))
    rec = audio.Recorder(0).start()
    assert audio.find_audio_input("EP-133") is None and sd.calls == []
    rec.stop()
    rec.stop()                                      # a second stop does not count twice
    assert audio.find_audio_input("EP-133")["name"] == "EP-133" and sd.calls == REFRESH


@pytest.mark.parametrize("fault", ["fail_open", "fail_start"])
def test_a_stream_that_failed_does_not_block_the_refresh(fakes, fault):
    fakes.use(sd := FakeSoundDevice(OTHERS, plugged=[device("EP-133")]))
    setattr(sd, fault, True)
    with pytest.raises(sd.PortAudioError):
        audio.Recorder(0).start()
    assert sd.open_streams == 0
    assert audio.find_audio_input("EP-133") is not None


def test_refreshes_keep_their_distance(fakes):
    fakes.use(sd := FakeSoundDevice(OTHERS))
    assert audio.find_audio_input("EP-133") is None and sd.calls == REFRESH
    fakes.time.sleep(audio.REFRESH_INTERVAL - 0.1)
    assert audio.find_audio_input("EP-133") is None and sd.calls == REFRESH
    fakes.time.sleep(0.2)
    assert audio.find_audio_input("EP-133") is None and sd.calls == REFRESH * 2


def test_portaudio_that_did_not_come_back_is_tried_again(fakes):
    fakes.use(sd := FakeSoundDevice(OTHERS, plugged=[device("EP-133")]))
    sd.fail_initialize = True
    assert audio.find_audio_input("EP-133") is None
    sd.fail_initialize = False
    fakes.time.sleep(audio.REFRESH_INTERVAL + 0.1)
    assert audio.find_audio_input("EP-133")["name"] == "EP-133"


def test_audio_input_is_not_guessed(fakes):
    fakes.use(FakeSoundDevice([device("EP-133 USB"), device("EP-133")]))
    assert audio.find_audio_input("EP-133")["index"] == 1
    fakes.use(FakeSoundDevice([device("EP-133 A"), device("EP-133 B")]))
    with pytest.raises(RuntimeError, match="audio_hint") as caught:
        audio.find_audio_input("EP-133")
    assert "EP-133 A" in str(caught.value) and "EP-133 B" in str(caught.value)
    fakes.use(FakeSoundDevice(OTHERS))
    assert audio.find_audio_input("EP-133") is None


# ----------------------------------------------------------------------------- the grade

@pytest.mark.parametrize("off_ms", [12.0, -12.0], ids=["late", "early"])
def test_a_late_stroke_has_a_positive_offset_and_an_early_one_a_negative(off_ms):
    sr, start = 48000, 24000
    times = [0.25 * i for i in range(8)]
    stroke = np.random.default_rng(1).uniform(-0.8, 0.8, sr // 10) * np.exp(-np.arange(sr // 10) / (0.02 * sr))
    x = np.zeros(3 * sr, np.float32)
    for t in times:
        at = start + round((t + off_ms / 1000) * sr)
        x[at: at + len(stroke)] += stroke
    grade = player.grade(audio.Recording(np.stack([x, x], axis=1), sr), start, times)
    assert (grade["expected"], grade["matched"]) == (8, 8)
    assert grade["offset_stats_ms"]["mean_ms"] == pytest.approx(off_ms, abs=0.5)
    assert [e["offset_ms"] for e in grade["events"]] == pytest.approx([off_ms] * 8, abs=0.5)
