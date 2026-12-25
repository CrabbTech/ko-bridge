"""The measurements on signals whose level, frequency and strokes are known from how they were made."""
import numpy as np
import pytest

from ko_bridge import analysis as an

SR = 48000
BANDS = ("sub_20_80hz", "low_80_250hz", "mid_250_4khz", "high_4k_20khz")


def _sine(hz: float, seconds: float = 2.0, level: float = 0.5) -> np.ndarray:
    return level * np.sin(2 * np.pi * hz * np.arange(int(seconds * SR)) / SR)


def _square(seconds: float, level_db: float) -> np.ndarray:
    """A signal that is at plus or minus the same level in every sample, so any stretch of it has exactly that level."""
    n = int(seconds * SR)
    return 10 ** (level_db / 20) * np.where(np.arange(n) % 2, 1.0, -1.0)


def test_rms_and_peak_of_known_signals():
    assert an.rms_db(_sine(100)) == pytest.approx(-9.03, abs=0.01), "a sine at half scale: its peak is -6.02 dBFS and its RMS 3.01 dB less"
    assert an.peak_db(_sine(100)) == pytest.approx(-6.02, abs=0.01)
    assert (an.rms_db(_square(1, -20)), an.peak_db(_square(1, -20))) == pytest.approx((-20, -20)), "the same level throughout"
    one_in_four = np.where(np.arange(4000) % 4 == 0, 1.0, 0.0)
    assert (an.peak_db(one_in_four), an.rms_db(one_in_four)) == pytest.approx((0.0, -6.02), abs=0.01), "a quarter of the energy"
    assert an.rms_db(np.zeros(0)) == -120.0
    assert an.channel_levels(np.stack([_sine(100), _sine(100, level=0.05)], axis=1)) == pytest.approx([-9.03, -29.03], abs=0.01)


def test_eight_strokes_are_eight_onsets():
    x = np.zeros(int(2.5 * SR))
    stroke = np.random.default_rng(1).uniform(-0.8, 0.8, SR // 5) * np.exp(-np.arange(SR // 5) / (0.05 * SR))
    at = [int((0.1 + 0.25 * i) * SR) for i in range(8)]
    for s in at:
        x[s: s + len(stroke)] += stroke
    assert an.all_onsets(x, SR) == pytest.approx(at, abs=0.002 * SR), "each once, at its place"


def test_strokes_inside_the_refractory_time_are_not_onsets():
    x = np.zeros(SR)
    for s in (0.2, 0.23, 0.6):
        x[int(s * SR): int(s * SR) + SR // 200] = _square(0.005, -6)

    def onsets(refractory_ms):
        return [round(o / SR, 2) for o in an.all_onsets(x, SR, lookback_ms=10, refractory_ms=refractory_ms)]
    assert onsets(20) == [0.2, 0.23, 0.6]
    assert onsets(60) == [0.2, 0.6], "the second comes 30 ms after the first"


@pytest.mark.parametrize("rise_db, found_s", [(3, 0.5), (12, 1.0), (22, 1.0), (30, None)])
def test_an_onset_is_the_rise_that_was_asked_for(rise_db, found_s):
    """The level is -40 dBFS, from 0.5 s on 6 dB more, and from 1 s on 26 dB more."""
    x = np.concatenate([_square(0.5, -40), _square(0.5, -34), _square(0.5, -14)])
    found = an.onset_sample(x, SR, start=int(0.2 * SR), rise_db=rise_db)
    assert found == (None if found_s is None else pytest.approx(found_s * SR, abs=0.002 * SR))
    assert an.onsets_near(x, SR, [SR], before_ms=600, rise_db=rise_db) == [found]


@pytest.mark.parametrize("hz, band, far", [
    (50, "sub_20_80hz", ("mid_250_4khz", "high_4k_20khz")),
    (150, "low_80_250hz", ("mid_250_4khz", "high_4k_20khz")),
    (1000, "mid_250_4khz", ("sub_20_80hz", "low_80_250hz", "high_4k_20khz")),
    (8000, "high_4k_20khz", ("sub_20_80hz", "low_80_250hz", "mid_250_4khz")),
])
def test_a_tone_is_reported_in_its_own_band(hz, band, far):
    report = an.spectral_mix_report(_sine(hz), SR)
    assert tuple(report["bands_dbfs"]) == BANDS
    assert report["bands_dbfs"][band] == pytest.approx(-9.0, abs=0.5), "all of the tone"
    assert all(report["bands_dbfs"][other] < -39 for other in far), "and next to nothing where it is not"
    assert (report["rms_dbfs"], report["clipped_samples"]) == (-9.0, 0)


@pytest.mark.parametrize("hz, band, other", [(50, "sub_20_80hz", "low_80_250hz"), (150, "low_80_250hz", "sub_20_80hz")])
def test_the_sub_and_the_low_band_are_told_apart(hz, band, other):
    bands = an.spectral_mix_report(_sine(hz), SR)["bands_dbfs"]
    assert bands[band] - bands[other] > 20


RATES = (26250, 46875, 48000)


@pytest.mark.parametrize("sr", RATES)
@pytest.mark.parametrize("phase", [0.0, 1.0])
@pytest.mark.parametrize("hz, band", [(30, 0), (50, 0), (100, 1), (150, 1), (300, 2), (1000, 2), (6000, 3), (12000, 3)])
def test_a_tone_has_its_level_in_its_own_band_at_every_rate(hz, band, phase, sr):
    """At phase 1 the tone starts and ends in the middle of a swing, as a cut recording does."""
    tone = 0.5 * np.sin(2 * np.pi * hz * np.arange(2 * sr) / sr + phase)
    levels = list(an.spectral_mix_report(tone, sr)["bands_dbfs"].values())
    assert levels[band] == pytest.approx(-9.03, abs=1.0)
    assert all(level < levels[band] - 12 for i, level in enumerate(levels) if abs(i - band) > 1), levels


def test_a_strong_sub_is_not_muddy():
    x = _sine(50) + _sine(1000, level=0.05)
    assert not any("muddy" in w for w in an.spectral_mix_report(x, SR)["warnings"]), "20 dB of sub over the mids, and nothing at 80-250 Hz"


@pytest.mark.parametrize("sr, sub_db", [(26250, -23.4), (46875, -25.9), (48000, -26.0)])
def test_white_noise_reads_as_the_widths_of_the_bands(sr, sub_db):
    """A flat spectrum has in each band the share width / (sr / 2) of its energy. At 48 kHz, against the whole: 20-80 Hz
    10 log10(60 / 24000) = -26.0 dB, 80-250 Hz -21.5, 250-4000 Hz -8.1, 4-20 kHz -1.8. The low band is 13.4 dB under the mids
    at every rate, far from the 6.5 dB over them that is called muddy. The sub is 23.4 to 26.0 dB under the whole, and the
    warning for a thin one starts at 18: with these thresholds a flat spectrum has a thin sub, and only that."""
    noise = np.random.default_rng(3).normal(0, 0.1, 20 * sr)
    report = an.spectral_mix_report(noise, sr)
    widths = (60, 170, 3750, min(20000, 0.48 * sr) - 4000)
    flat = [10 * np.log10(w / (sr / 2)) for w in widths]
    assert flat[0] == pytest.approx(sub_db, abs=0.05)
    assert [level - report["rms_dbfs"] for level in report["bands_dbfs"].values()] == pytest.approx(flat, abs=0.8)
    assert [w.split(":")[0] for w in report["warnings"]] == ["thin sub-bass"]
