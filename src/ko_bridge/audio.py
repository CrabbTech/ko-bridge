"""USB audio capture from the EP-133 (class-compliant since OS 2.5), with sample-accurate marks.

Copied in shape from op-bridge's device.Recorder: the first callback pins the stream's ADC clock to a sample index, and
`mark(label)` stores the sample that corresponds to "now", so a MIDI message sent right after the mark can be lined up
with the audio to well under a block. `duplex=True` opens a full-duplex stream (silence out) for devices that only
deliver input while an output stream is open.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import numpy as np
import sounddevice as sd

DEFAULT_NAME = "EP-133"

# PortAudio reads the device list once, when it is initialised. Observed: a server started before the instrument was
# connected saw its MIDI ports but not its audio device until it was restarted. Re-initialising reads the list again but
# tears down every open stream, so streams are counted from before they are opened until they are closed, and the refresh
# runs only at a count of zero. Tool calls and job threads look for the device at the same time, hence the lock.
REFRESH_INTERVAL = 5.0     # seconds between two refreshes at least
_streams_lock = threading.RLock()
_open_streams = 0          # streams opening or open; read and written only under _streams_lock
_last_refresh: float | None = None


def _count_stream(delta: int) -> None:
    global _open_streams
    with _streams_lock:
        _open_streams += delta


def _refresh_devices() -> bool:
    """Make PortAudio read the device list again. False when a stream is open, the last refresh is too recent or PortAudio
    would not start again (the next refresh tries that anew)."""
    global _last_refresh
    with _streams_lock:
        now = time.monotonic()
        if _open_streams or (_last_refresh is not None and now - _last_refresh < REFRESH_INTERVAL):
            return False
        _last_refresh = now
        try:
            sd._terminate()
        except sd.PortAudioError:
            pass                # not initialised, after a refresh that failed: the call below is what matters
        try:
            sd._initialize()
        except sd.PortAudioError:
            return False
        return True


def audio_devices() -> list[dict]:
    with _streams_lock:         # no refresh from another thread during the query
        try:
            devices = list(sd.query_devices())
        except sd.PortAudioError:       # it did not start again after a refresh
            devices = []
    out = []
    for i, d in enumerate(devices):
        out.append({"index": i, "name": d["name"], "inputs": d["max_input_channels"], "outputs": d["max_output_channels"],
                    "samplerate": d["default_samplerate"]})
    return out


def _match_input(hint: str) -> dict | None:
    found = [d for d in audio_devices() if hint.lower() in d["name"].lower() and d["inputs"] > 0]
    found = [d for d in found if d["name"].lower() == hint.lower()] or found
    if len(found) > 1:
        raise RuntimeError(f"{len(found)} audio inputs match {hint!r}: {[d['name'] for d in found]}; set audio_hint to the full name of the right device")
    return found[0] if found else None


def find_audio_input(hint: str = DEFAULT_NAME) -> dict | None:
    """The one input device whose name contains `hint` (case ignored), or None; of several, the one named exactly `hint`, else an
    error that lists them. When none matches, the device list is refreshed and searched once more, if that is possible now."""
    with _streams_lock:
        found = _match_input(hint)
        if found is None and _refresh_devices():
            found = _match_input(hint)
        return found


@dataclass
class Recording:
    audio: np.ndarray  # frames x channels, float32 in [-1, 1]
    samplerate: int
    marks: list[tuple[str, int]] = field(default_factory=list)
    statuses: list[str] = field(default_factory=list)

    @property
    def seconds(self) -> float:
        return len(self.audio) / self.samplerate

    def mark_sample(self, label: str) -> int | None:
        for name, idx in self.marks:
            if name == label:
                return idx
        return None

    def save(self, path: str) -> str:
        import soundfile as sf

        sf.write(path, self.audio, self.samplerate, subtype="PCM_24")
        return path


class Recorder:
    def __init__(self, device: int, channels: int = 2, samplerate: int = 48000, blocksize: int = 128, duplex: bool = False):
        self.device = device
        self.channels = channels
        self.samplerate = samplerate
        self.blocksize = blocksize
        self.duplex = duplex
        self._blocks: list[np.ndarray] = []
        self._lock = threading.Lock()
        self._stream = None
        self._t0_adc: float | None = None
        self._use_perf = False
        self.marks: list[tuple[str, int]] = []
        self.statuses: list[str] = []

    def _ingest(self, indata, time_info, status):
        if status:
            self.statuses.append(str(status))
        with self._lock:
            if self._t0_adc is None:
                adc = float(time_info.inputBufferAdcTime) if time_info is not None else 0.0
                if adc > 0:
                    self._t0_adc = adc
                else:
                    self._use_perf = True
                    self._t0_adc = time.perf_counter()
            self._blocks.append(indata.copy())

    def _callback(self, indata, frames, time_info, status):
        self._ingest(indata, time_info, status)

    def _duplex_callback(self, indata, outdata, frames, time_info, status):
        outdata.fill(0)
        self._ingest(indata, time_info, status)

    def start(self) -> "Recorder":
        _count_stream(+1)               # before it is opened, so that no refresh comes in between
        try:
            if self.duplex:
                self._stream = sd.Stream(device=(self.device, self.device), channels=(self.channels, 2), samplerate=self.samplerate,
                                         blocksize=self.blocksize, dtype="float32", callback=self._duplex_callback)
            else:
                self._stream = sd.InputStream(device=self.device, channels=self.channels, samplerate=self.samplerate,
                                              blocksize=self.blocksize, dtype="float32", callback=self._callback)
        except BaseException:
            _count_stream(-1)
            raise
        try:
            self._stream.start()
            deadline = time.perf_counter() + 2.0
            while time.perf_counter() < deadline:
                with self._lock:
                    if self._t0_adc is not None:
                        return self
                time.sleep(0.002)
            raise RuntimeError("audio input never delivered a block")
        except BaseException:
            self.stop()
            raise

    def now(self) -> float:
        if self._use_perf or self._stream is None:
            return time.perf_counter()
        return float(self._stream.time)

    def sample_at(self, t: float) -> int:
        assert self._t0_adc is not None
        return int(round((t - self._t0_adc) * self.samplerate))

    def mark(self, label: str) -> int:
        idx = self.sample_at(self.now())
        self.marks.append((label, idx))
        return idx

    def stop(self) -> Recording:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
            finally:
                try:
                    stream.close()
                finally:
                    _count_stream(-1)
        with self._lock:
            audio = np.concatenate(self._blocks, axis=0) if self._blocks else np.zeros((0, self.channels), np.float32)
        return Recording(audio=audio, samplerate=self.samplerate, marks=list(self.marks), statuses=list(self.statuses))

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
