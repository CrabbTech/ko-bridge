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


@pytest.mark.xfail(strict=True, reason="bandpass takes no edge under 0.005 of half the sample rate (120 Hz at 48 kHz) for the lower one and widens the upper "
                                       "one: at 48 kHz the band 80-250 Hz is everything under 250 Hz, and 20-80 Hz everything under about 170 Hz")
@pytest.mark.parametrize("hz, band, other", [(50, "sub_20_80hz", "low_80_250hz"), (150, "low_80_250hz", "sub_20_80hz")])
def test_the_sub_and_the_low_band_are_told_apart(hz, band, other):
    bands = an.spectral_mix_report(_sine(hz), SR)["bands_dbfs"]
    assert bands[band] - bands[other] > 20
