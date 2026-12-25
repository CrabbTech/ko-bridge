"""chop_sample without the device: a window of a longer file, and the refusal of audio that is longer than the device takes."""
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
