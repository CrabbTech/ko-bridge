"""A WAV on its way to the device: 16-bit PCM at the asked rate, mono or stereo, within the device's length limits."""
import numpy as np
import pytest
import soundfile as sf

from ko_bridge import server as srv

from .virtual_ep133 import tone


def _wav(folder, x, sr, subtype="FLOAT") -> str:
    path = str(folder / "in.wav")
    sf.write(path, x, sr, subtype=subtype)
    return path


def _pcm(path, samplerate=46875, mono=True, normalize=None):
    data, info = srv._wav_to_pcm(path, samplerate, mono, normalize)
    x = np.frombuffer(data, "<i2").reshape(-1, info["channels"])
    assert len(x) == info["frames"]
    return x, info


@pytest.mark.parametrize("channels, limit", [(1, 40.0), (2, 20.0)])
def test_the_longest_sample_is_40_s_mono_and_20_s_stereo(tmp_path, channels, limit):
    sr = 26250
    fits, over = (np.zeros((int(round(s * sr)), channels), np.float32) for s in (limit, limit + 0.1))
    _x, info = _pcm(_wav(tmp_path, fits, sr), sr, mono=False)
    assert info["seconds"] == limit and info["channels"] == channels
    with pytest.raises(ValueError, match=f"over the device limit of {limit:.0f} s for {'mono' if channels == 1 else 'stereo'}"):
        _pcm(_wav(tmp_path, over, sr), sr, mono=False)
    if channels == 2:
        assert _pcm(_wav(tmp_path, over, sr), sr, mono=True)[1]["channels"] == 1, "20.1 s fit once they are mixed down"


def test_mono_is_the_mean_of_the_channels_and_stereo_keeps_both(tmp_path):
    left, right = np.full(1000, 0.5, np.float32), np.full(1000, -0.25, np.float32)
    path = _wav(tmp_path, np.stack([left, right], axis=1), 46875)
    mono, info = _pcm(path)
    assert (info["source_channels"], info["channels"], mono.shape) == (2, 1, (1000, 1)) and np.all(mono == int(0.125 * 32767))
    stereo, info = _pcm(path, mono=False)
    assert info["channels"] == 2 and np.all(stereo[:, 0] == int(0.5 * 32767)) and np.all(stereo[:, 1] == int(-0.25 * 32767))
    with pytest.raises(ValueError, match="mono or stereo"):
        _pcm(_wav(tmp_path, np.zeros((100, 3), np.float32), 46875), mono=False)


@pytest.mark.parametrize("rate", [26250, 32000, 46875, 48000])
@pytest.mark.parametrize("source", [22050, 44100, 48000, 96000])
def test_resampling_keeps_length_and_pitch(tmp_path, source, rate):
    x, info = _pcm(_wav(tmp_path, tone(1000.0, 0.4, rate=source), source), rate)
    assert info["source_samplerate"] == source and abs(info["frames"] - 0.4 * rate) <= 1 and info["seconds"] == pytest.approx(0.4, abs=1e-3)
    spectrum = np.abs(np.fft.rfft(x[:, 0] * np.hanning(len(x))))
    assert np.argmax(spectrum) * rate / len(x) == pytest.approx(1000.0, abs=3.0)


def test_full_scale_does_not_wrap_around(tmp_path):
    square = np.sign(np.sin(2 * np.pi * 100 * (np.arange(44100) + 0.5) / 44100)).astype(np.float32)
    x, _info = _pcm(_wav(tmp_path, 1.5 * square, 44100), 44100)
    assert x.max() == 32767 and x.min() == -32767 and np.all(np.sign(x[:, 0]) == square)
    y = _pcm(_wav(tmp_path, square, 44100), 46875)[0][:, 0].astype(int)      # resampling a square overshoots full scale
    assert np.abs(y).max() == 32767
    held = np.sign(y[:-1]) == np.sign(y[1:])
    assert np.count_nonzero(~held) == 199, "the sign changes only where the square's does"


def test_normalising_sets_the_peak(tmp_path):
    x, _info = _pcm(_wav(tmp_path, tone(200.0, 0.1, level=0.1), 46875), normalize=-6.0)
    assert np.abs(x).max() == pytest.approx(32767 * 10 ** (-6 / 20), abs=2)
    assert not _pcm(_wav(tmp_path, np.zeros(100, np.float32), 46875), normalize=-1.0)[0].any(), "silence stays silence"
    with pytest.raises(FileNotFoundError, match="no such WAV"):
        _pcm(str(tmp_path / "missing.wav"))
