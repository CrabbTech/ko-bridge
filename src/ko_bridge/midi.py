"""Plain MIDI to and from the EP-133: notes, transport, a clock driver, and a timestamped input capture.

SysEx FILE traffic lives in epsysex.FileClient, which opens its own port handles; CoreMIDI delivers to every client, so a
clock driver here can run while a FILE session is open on the same endpoint.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Iterable

import mido

DEFAULT_NAME = "EP-133"

CC_MODWHEEL = 1
CC_PUNCH_IN_X = 12
CC_PUNCH_IN_Y = 13
CC_SUSTAIN = 64
CC_ALL_NOTES_OFF = 123

HOOK_ERRORS_KEPT = 10


def find_port(names: list[str], hint: str = DEFAULT_NAME) -> str | None:
    """The one port whose name contains `hint` (case ignored), or None. Of several, the one named exactly `hint`; when that
    does not settle it, an error that lists them, since sending to the wrong instrument is worse than not sending."""
    found = [n for n in names if hint.lower() in n.lower()]
    found = [n for n in found if n.lower() == hint.lower()] or found
    if len(found) > 1:
        raise RuntimeError(f"{len(found)} MIDI ports match {hint!r}: {found}; set midi_hint to the full name of the right port")
    return found[0] if found else None


def _zero(control: int, channel: int) -> dict:
    return {"type": "control_change", "control": control, "value": 0, "channel": channel}


def _reset_messages(channel: int) -> list[dict]:
    return [{"type": "pitchwheel", "pitch": 0, "channel": channel},
            *(_zero(control, channel) for control in (CC_MODWHEEL, CC_PUNCH_IN_X, CC_PUNCH_IN_Y, CC_SUSTAIN))]


class Midi:
    def __init__(self, hint: str = DEFAULT_NAME, channel: int = 0, on_message=None):
        self.on_message_hook = on_message  # called from the input thread with (perf_counter, message)
        self.hook_errors: list[str] = []   # what the hook raised, the first HOOK_ERRORS_KEPT of them
        self.out_name = find_port(mido.get_output_names(), hint)
        self.in_name = find_port(mido.get_input_names(), hint)
        if self.out_name is None or self.in_name is None:
            raise RuntimeError(f"no MIDI port matching {hint!r}: in={mido.get_input_names()} out={mido.get_output_names()}")
        self.channel = channel
        self._out = None
        self._in = None
        self._capture: list[tuple[float, mido.Message]] | None = None
        self._lock = threading.Lock()

    def open(self) -> "Midi":
        self._out = mido.open_output(self.out_name)
        self._in = mido.open_input(self.in_name, callback=self._on_message)
        return self

    def close(self) -> None:
        if self._in is not None:
            self._in.close()
            self._in = None
        if self._out is not None:
            self._out.close()
            self._out = None

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        self.close()

    def _on_message(self, msg: mido.Message) -> None:
        if msg.type == "sysex":
            return
        now = time.perf_counter()
        with self._lock:
            if self._capture is not None:
                self._capture.append((now, msg))
        hook = self.on_message_hook        # read once: the playing thread clears it
        if hook is None:
            return
        try:
            hook(now, msg)
        except Exception as e:             # this thread belongs to the MIDI library
            if len(self.hook_errors) < HOOK_ERRORS_KEPT:
                self.hook_errors.append(f"{type(e).__name__}: {e}")

    def capture_start(self) -> None:
        with self._lock:
            self._capture = []

    def capture_stop(self) -> list[tuple[float, mido.Message]]:
        with self._lock:
            got, self._capture = self._capture or [], None
        return got

    def send(self, msg: mido.Message) -> float:
        t = time.perf_counter()
        self._out.send(msg)
        return t

    def _send_each(self, messages: Iterable[dict]) -> None:
        """Make and send every message even when one of them is invalid or fails, then raise the first failure."""
        failure: Exception | None = None
        for fields in messages:
            try:
                self.send(mido.Message(**fields))
            except Exception as e:
                failure = failure or e
        if failure is not None:
            raise failure

    def note_on(self, note: int, velocity: int = 100, channel: int | None = None) -> float:
        return self.send(mido.Message("note_on", note=note, velocity=velocity, channel=self.channel if channel is None else channel))

    def note_off(self, note: int, channel: int | None = None) -> float:
        return self.send(mido.Message("note_off", note=note, velocity=0, channel=self.channel if channel is None else channel))

    def cc(self, control: int, value: int, channel: int | None = None) -> float:
        """Send a MIDI Control Change message (e.g. CC 12 Punch-In FX X, CC 13 Punch-In FX Y, CC 64 Sustain)."""
        ch = self.channel if channel is None else channel
        return self.send(mido.Message("control_change", control=max(0, min(127, int(control))), value=max(0, min(127, int(value))), channel=ch))

    def pitchwheel(self, pitch: int, channel: int | None = None) -> float:
        """Send a 14-bit MIDI Pitch Bend message in [-8192, 8191] (0 = center)."""
        ch = self.channel if channel is None else channel
        return self.send(mido.Message("pitchwheel", pitch=max(-8192, min(8191, int(pitch))), channel=ch))

    def pitch_bend_normalized(self, amount: float, channel: int | None = None) -> float:
        """Send a normalized pitch bend in [-1.0, 1.0] (e.g. -1.0 for tape-stop dive, 0.0 for center)."""
        clamped = max(-1.0, min(1.0, float(amount)))
        pitch = int(round(clamped * 8191)) if clamped >= 0 else int(round(clamped * 8192))
        return self.pitchwheel(pitch, channel=channel)

    def reset_controllers(self, channel: int | None = None) -> None:
        """On one channel (default: this connection's own): pitch bend to the centre, then value 0 on CC 1 (mod wheel),
        CC 12 and 13 (punch-in FX X and Y) and CC 64 (sustain). No other controller is touched."""
        self._send_each(_reset_messages(self.channel if channel is None else channel))

    def start(self) -> float:
        return self.send(mido.Message("start"))

    def stop(self) -> float:
        return self.send(mido.Message("stop"))

    def clock(self) -> float:
        return self.send(mido.Message("clock"))

    def all_notes_off(self) -> None:
        for ch in range(16):
            self.send(mido.Message("control_change", control=CC_ALL_NOTES_OFF, value=0, channel=ch))

    def release(self, held: Iterable[tuple[int, int]], channels: Iterable[int]) -> None:
        """Switch off the `held` (note, channel) pairs, then all-notes-off and sustain-off on each of `channels`."""
        self._send_each([*({"type": "note_off", "note": note, "velocity": 0, "channel": ch} for note, ch in held),
                         *(_zero(control, ch) for ch in channels for control in (CC_ALL_NOTES_OFF, CC_SUSTAIN))])

    def panic(self) -> None:
        """Silence the device, whoever set it going: STOP, then on all 16 channels all-notes-off and what reset_controllers sends
        (sustain off, pitch bend centred, mod wheel and punch-in FX at 0). Harmless when nothing plays. Every message is tried
        even when one fails; the first failure is raised at the end."""
        messages = [{"type": "stop"}]
        for ch in range(16):
            messages += [_zero(CC_ALL_NOTES_OFF, ch), *_reset_messages(ch)]
        self._send_each(messages)


class ClockDriver(threading.Thread):
    """Sends MIDI start, then 24-PPQN clocks at `bpm`, until `clocks` have gone out or `halt()` is called.

    `started_at` is the perf_counter time of the start message; `clock_times` are the send times of every clock, so
    sequencer events can be placed against the clock the Mac actually delivered. `send_stop` controls whether a stop
    message follows the last clock (the EP chokes ringing voices on stop); it also follows when a send fails. What ended
    the thread early is kept in `error`: whoever joins the thread has to look at it.

    Optional `clock_automation` maps 0-based clock pulse index (6 clocks = 1 16th step) to a list of live MIDI
    dicts (`{"kind": "cc", "control": 12, "value": 90}` or `{"kind": "pitchwheel", "pitch": -4096}`), allowing
    zero-slew live Punch-In FX and tape-stop pitch dives locked to the 24-PPQN clock. On the way out every channel it
    reached gets reset_controllers(); controllers outside that set keep their last value.
    """

    def __init__(self, midi: Midi, bpm: float, clocks: int | None = None, send_stop: bool = True, on_start=None,
                 clock_automation: dict[int, list[dict]] | None = None):
        super().__init__(name="ko-bridge-clock", daemon=True)
        self.midi = midi
        self.bpm = float(bpm)
        self.clocks = clocks
        self.send_stop = send_stop
        self.on_start = on_start
        self.clock_automation = clock_automation or {}
        self.started_at: float | None = None
        self.stopped_at: float | None = None
        self.clock_times: list[float] = []
        self.error: BaseException | None = None
        self._automated: set[int] = set()       # channels that automation reached
        self._begun = False
        self._halt = threading.Event()
        self._ready = threading.Event()

    def halt(self) -> None:
        self._halt.set()

    def wait_started(self, timeout: float = 5.0) -> bool:
        return self._ready.wait(timeout)

    def _fire_automation(self, clock_idx: int) -> None:
        for ev in self.clock_automation.get(clock_idx, ()):
            kind = ev.get("kind")
            ch = ev.get("channel")
            self._automated.add(self.midi.channel if ch is None else ch)
            if kind == "cc":
                self.midi.cc(int(ev["control"]), int(ev["value"]), channel=ch)
            elif kind == "pitchwheel":
                if "amount" in ev and ev["amount"] is not None:
                    self.midi.pitch_bend_normalized(float(ev["amount"]), channel=ch)
                else:
                    self.midi.pitchwheel(int(ev.get("pitch", 0)), channel=ch)

    def run(self) -> None:
        try:
            self._play()
        except BaseException as e:
            self.error = e
        ending = [lambda ch=ch: self.midi.reset_controllers(ch) for ch in sorted(self._automated)]
        if self._begun and self.send_stop:
            ending.append(self._send_stop)
        for step in ending:
            try:
                step()
            except Exception as e:
                self.error = self.error or e
        if self.error is not None:
            raise self.error                        # so that a caller that never looks at `error` still gets the traceback

    def _play(self) -> None:
        interval = 60.0 / (self.bpm * 24.0)
        if self.on_start is not None:
            self.on_start()
        self._begun = True                          # before the send: a START that fails may still have gone out
        self.started_at = self.midi.start()
        self._ready.set()
        next_clock = self.started_at
        sent = 0
        while not self._halt.is_set() and (self.clocks is None or sent < self.clocks):
            while True:
                remaining = next_clock - time.perf_counter()
                if remaining <= 0:
                    break
                time.sleep(min(0.0005, remaining))
            self.clock_times.append(self.midi.clock())
            if self.clock_automation:
                self._fire_automation(sent)
            sent += 1
            next_clock += interval

    def _send_stop(self) -> None:
        try:
            self.stopped_at = self.midi.stop()
        except Exception:                           # one more try: without STOP the device's sequencer stays running
            self.stopped_at = self.midi.stop()
