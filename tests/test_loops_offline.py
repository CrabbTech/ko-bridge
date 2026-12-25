"""Picking and cutting loops from a piece with strokes at known times."""
import numpy as np
import pytest

from ko_bridge import loops

SR = 48000


def test_every_picked_loop_starts_on_a_stroke_and_the_best_in_the_loud_part():
    """12 s at 120 BPM, a stroke every half second from 0.2 s on; the first 6 s are 15 dB quieter."""
    strokes = np.arange(0.2, 11.8, 0.5)
    x = np.zeros(12 * SR)
    burst = np.random.default_rng(3).uniform(-0.8, 0.8, SR // 5) * np.exp(-np.arange(SR // 5) / (0.04 * SR))
    for t in strokes:
        a = int(round(t * SR))
        x[a: a + len(burst)] += burst * (1.0 if t > 6 else 10 ** (-15 / 20))
    picks = loops.pick_loops(x, SR, bpm=120, bars=1, top=5)
    assert len(picks) >= 3 and all(p["seconds"] == 2.0 for p in picks), "one bar of 4/4 at 120 BPM"
    for p in picks:
        assert np.min(np.abs(strokes - p["start_s"])) <= 0.011, f"{p['start_s']} s is not on a stroke (within a frame of 10 ms)"
        assert p["end_onset_gap_ms"] <= 11 or p["start_s"] + 2.0 > strokes[-1], "a bar later there is a stroke again, so the loop closes"
    assert picks[0]["start_s"] > 6 and [p["score"] for p in picks] == sorted((p["score"] for p in picks), reverse=True)
    assert all(p["start_s"] >= 7 for p in loops.pick_loops(x, SR, bpm=120, bars=1, min_start_s=7))


@pytest.mark.parametrize("channels", [1, 2])
def test_a_cut_loop_begins_just_before_the_attack_and_fades_at_both_ends(channels):
    level = np.full(2 * SR, 0.8, dtype=np.float32)
    x = level if channels == 1 else np.stack([level, level / 2], axis=1)
    cut = loops.cut_loop(x, SR, start_s=1.0, seconds=0.5)
    preroll, fade = 384, 192                                          # 8 ms and 4 ms at 48 kHz
    assert len(cut) == SR // 2 + preroll
    left = cut if channels == 1 else cut[:, 0]
    assert left[0] == left[-1] == 0.0, "no click at the seam"
    assert left[fade // 2] == pytest.approx(0.4, abs=0.01) and left[-1 - fade // 2] == pytest.approx(0.4, abs=0.01), "half way up after 2 ms"
    assert left[fade:-fade] == pytest.approx(0.8), "and at full level before the attack comes"
    if channels == 2:
        assert cut[:, 1] == pytest.approx(left / 2)
    assert np.all(x == (level if channels == 1 else np.stack([level, level / 2], axis=1))), "the piece itself is not changed"
    place = np.arange(2 * SR, dtype=np.float32)
    assert loops.cut_loop(place, SR, start_s=1.0, seconds=0.5)[SR // 4] == SR - preroll + SR // 4, "8 ms before the second that was asked for"
