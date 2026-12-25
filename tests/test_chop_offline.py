"""chop_sample without the device: a window of a longer file, the refusal of audio that is longer than the device takes, and
what each pad then plays of the sound that was uploaded."""
import numpy as np
import pytest
import soundfile as sf
from mcp.server.mcpserver.exceptions import ToolError

from ko_bridge import server as srv

SR = 48000


@pytest.fixture
def long_file(tmp_path) -> str:
    """60 s in stereo whose level says where one is: second n has the constant level n / 100."""
    x = np.repeat(np.arange(60) / 100.0, SR).astype(np.float32)
    path = str(tmp_path / "long.wav")
    sf.write(path, np.stack([x, x], axis=1), SR, subtype="PCM_16")
    return path


def _preview(path: str, **kw) -> dict:
    return srv.chop_sample(path, samplerate=48000, upload=False, **kw)


def test_a_window_of_a_longer_file_is_chopped(virtual_device, long_file):
    info = _preview(long_file, start_s=30, seconds=8)["audio_info"]
    assert (info["seconds"], info["frames"], info["channels"]) == (8.0, 8 * SR, 2)
    assert _preview(long_file, start_s=55)["audio_info"]["seconds"] == 5.0, "to the end of the file"
    assert _preview(long_file, seconds=20)["audio_info"]["seconds"] == 20.0, "from its beginning"
    assert virtual_device.operations == []
    r = srv.chop_sample(long_file, samplerate=48000, start_s=30, seconds=2, wait=True)
    pcm = np.frombuffer(virtual_device.sounds[r["slot"]].pcm, dtype="<i2").reshape(-1, 2)[:, 0] / 32767.0
    assert len(pcm) == 2 * SR and pcm[3 * SR // 2] / pcm[SR // 2] == pytest.approx(31 / 30, abs=1e-3), "seconds 30 and 31 of the file"


@pytest.mark.parametrize("asked, says", [
    ({}, r"60\.0 s long, and the device takes at most 20 s of a stereo sample.*start_s and seconds, or pass mono=True"),
    ({"mono": True}, r"60\.0 s long, and the device takes at most 40 s of a mono sample"),
    ({"start_s": 10, "seconds": 20.5}, r"20\.5 s long, and .* 20 s of a stereo"),
    ({"seconds": 15, "screw_semitones": -12}, r"15\.0 s long, 30\.0 s at the new speed, and .* 20 s"),
    ({"start_s": 60}, r"start_s 60 is at or beyond the end of the file, which is 60\.0 s long"),
])
def test_audio_the_device_cannot_take_is_refused_and_not_cut_short(virtual_device, long_file, asked, says):
    with pytest.raises(ToolError, match=says):
        _preview(long_file, **asked)
    assert _preview(long_file, mono=True, seconds=40)["audio_info"]["seconds"] == 40.0
    assert virtual_device.operations == []


# ----------------------------------------------------------------------------- which part of the sound a pad plays

PAD_ORDER = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0", ".", "enter"]
STEPS_HZ = [300.0 + 100.0 * i for i in range(12)]


def _loudest_hz(x: np.ndarray, rate: int) -> float:
    """The frequency that holds the most energy, to the nearest 5 Hz or better."""
    return float(np.argmax(np.abs(np.fft.rfft(x * np.hanning(len(x)), rate // 5)))) * 5.0


@pytest.fixture
def staircase(tmp_path) -> str:
    """3 s in mono: twelve tones of 0.25 s each, 300 Hz first and 1400 Hz last, so the pitch says which twelfth one hears."""
    t = np.arange(SR // 4) / SR
    path = str(tmp_path / "staircase.wav")
    sf.write(path, np.concatenate([0.5 * np.sin(2 * np.pi * hz * t) for hz in STEPS_HZ]).astype(np.float32), SR, subtype="PCM_16")
    return path


def test_every_pad_plays_its_own_twelfth_of_the_loop_in_keypad_order(virtual_device, staircase):
    r = srv.chop_sample(staircase, samplerate=48000, mode="equal", project=9, wait=True)
    assert [s["pad"] for s in r["slices"]] == PAD_ORDER, "the slices are listed in the order of the pads"
    assert [s["start_s"] for s in r["slices"]] == pytest.approx([0.25 * i for i in range(12)], abs=0.003), "and of the loop"
    heard = np.frombuffer(virtual_device.sounds[r["slot"]].pcm, dtype="<i2") / 32767.0
    pads = srv.describe_project(9, pads=["C"])["pads"]
    for i, (pad, hz) in enumerate(zip(PAD_ORDER, STEPS_HZ)):
        start, length = pads[f"C:{pad}"]["trim_start"], pads[f"C:{pad}"]["trim_end"]
        assert start == pytest.approx(i * SR // 4, abs=128), f"pad {pad} starts at twelfth {i + 1}"
        assert length == pytest.approx(SR // 4, abs=256), f"pad {pad} plays the whole of its twelfth and no more"
        assert _loudest_hz(heard[start: start + length], SR) == pytest.approx(hz, abs=5), f"pad {pad} plays tone {i + 1}"


def test_the_first_eight_pads_start_on_the_strokes_and_enter_plays_the_end_backwards(virtual_device, tmp_path):
    x = np.zeros(4 * SR)
    strokes = [0.0, 0.51, 1.0, 1.49, 2.0, 2.52, 3.0, 3.48]            # an eighth of the loop is 0.5 s; played a little unevenly
    burst = np.random.default_rng(5).uniform(-0.8, 0.8, SR // 5) * np.exp(-np.arange(SR // 5) / (0.03 * SR))
    for at in strokes:
        x[int(at * SR): int(at * SR) + len(burst)] += burst
    path = str(tmp_path / "beat.wav")
    sf.write(path, x.astype(np.float32), SR, subtype="PCM_16")
    r = _preview(path)
    assert [s["pad"] for s in r["slices"]] == [p["pad"] for p in r["pads"]] == PAD_ORDER
    assert [s["start_s"] for s in r["slices"][:8]] == pytest.approx(strokes, abs=0.006), "moved from the even eighths to the strokes"
    assert [p["trim_end"] for p in r["pads"][:8]] == pytest.approx([SR * (b - a) for a, b in zip(strokes, strokes[1:] + [4.0])], abs=600)
    last = r["pads"][-1]
    assert last["trim_start"] + last["trim_end"] == 4 * SR and [p["time_mode"] for p in r["pads"]] == ["off"] * 11 + ["reverse"]


def test_the_chopped_loop_fades_in_and_out_over_two_milliseconds(virtual_device, tmp_path):
    path = str(tmp_path / "level.wav")
    sf.write(path, np.full(SR, 0.5, dtype=np.float32), SR, subtype="PCM_16")
    r = srv.chop_sample(path, samplerate=48000, wait=True)
    x = np.frombuffer(virtual_device.sounds[r["slot"]].pcm, dtype="<i2") / 32767.0
    full, fade = 10 ** (-1 / 20), 96                                  # normalised to -1 dBFS; 2 ms at 48 kHz
    assert x[0] == x[-1] == 0.0, "no click where a pad starts or the loop ends"
    assert x[fade // 2] == pytest.approx(full / 2, abs=0.02) and x[-1 - fade // 2] == pytest.approx(full / 2, abs=0.02), "half way up after 1 ms"
    assert x[fade:-fade] == pytest.approx(full, abs=1e-3), "and nothing else is touched"


@pytest.mark.parametrize("rate", [26250, 32000, 46875])
def test_the_loop_is_uploaded_at_the_rate_asked_for_and_keeps_its_pitch(virtual_device, tmp_path, rate):
    path = str(tmp_path / "tone.wav")
    sf.write(path, 0.5 * np.sin(2 * np.pi * 1000 * np.arange(2 * SR) / SR), SR, subtype="PCM_16")
    r = srv.chop_sample(path, samplerate=rate, wait=True)
    sound = virtual_device.sounds[r["slot"]]
    x = np.frombuffer(sound.pcm, dtype="<i2") / 32767.0
    assert (sound.metadata["samplerate"], len(x)) == (rate, 2 * rate), "2 s of it, at the rate the device is told"
    assert _loudest_hz(x, rate) == pytest.approx(1000, abs=5)
    assert (r["audio_info"]["samplerate"], r["audio_info"]["frames"], r["audio_info"]["source_samplerate"]) == (rate, 2 * rate, SR)
