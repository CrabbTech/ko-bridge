"""The music in a piece of audio, read by measurement: tempo and bars, tuning, key, the notes of each bar and the bass note of each beat.

Pure functions on audio, mono or frames x channels, at any sample rate. Tuning and note names come from the strongest spectral peaks,
counted against the tuning the peaks agree on; the bass from the autocorrelation of the low end; the tempo from the onsets and from the
length, which for a loop is a whole number of bars. `read` puts it all together, `transposed` says how it will sound at another pitch,
and `clashes` compares the readings of groups that were recorded alone.
"""
from __future__ import annotations

import math
import re
from itertools import combinations
from typing import Any

import numpy as np
from scipy.signal import butter, correlate, sosfiltfilt

from . import analysis as an
from .project import NOTE_NAMES

# Krumhansl's key profiles, from the tonic up
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
CHORDS = {"": (0, 4, 7), "m": (0, 3, 7), "maj7": (0, 4, 7, 11), "m7": (0, 3, 7, 10), "7": (0, 4, 7, 10)}

WINDOW, HOP = 8192, 2048                # of the spectral peaks
ONSET_WINDOW, ONSET_HOP = 1024, 256
SLOWEST, FASTEST = 60.0, 180.0          # the tempos that are looked for
FIT_BARS = (1, 2, 4, 8, 16, 32)         # the lengths a loop is taken to have
MIN_SECONDS = 1.0
SILENT_DBFS = -60.0
QUIET_BASS_DBFS = -48.0
CLEAR = 0.4                             # tuning_clear under this: no pitch to speak of
CLEAR_TO_COMPARE = 0.5
CLOSE_KEYS = 0.05
MAX_CLASHES = 6

BELIEVE = ("Measured, not heard: tuning and note names were right on six factory sounds with known notes and on test chords (2026-12-25). "
           "A chord guess is the best fit to the bar's notes and can be its relative or a neighbour. Which beat is the one of the bar "
           "is assumed: the bars start at first_beat_s.")
UNCLEAR = ("The pitch is not clear here (tuning_clear under 0.4): drums, noise, a dense mix or a stretched sound. Read the notes with doubt.")
CLOSE_CALL = "The key is a close call between the two named."


class NothingToRead(ValueError):
    """The audio is silent or too short."""


# ----------------------------------------------------------------------------- pitch

def peaks(x: np.ndarray, sr: int, low_hz: float = 70.0, high_hz: float = 2000.0, per_frame: int = 12) -> np.ndarray:
    """The strongest spectral peaks as rows of (time of the frame's middle, frequency, magnitude); the frequencies are refined by a
    parabola through the log magnitudes."""
    x, window, out = an.mono(x), np.hanning(WINDOW), []
    lo, hi = int(low_hz * WINDOW / sr), int(high_hz * WINDOW / sr)
    for i in range(0, len(x) - WINDOW + 1, HOP):
        m = np.abs(np.fft.rfft(x[i: i + WINDOW] * window))[lo:hi]
        if m.max() <= 1e-6:
            continue
        at = np.nonzero((m[1:-1] > m[:-2]) & (m[1:-1] >= m[2:]) & (m[1:-1] > 0.05 * m.max()))[0] + 1
        at = at[np.argsort(m[at])[::-1][:per_frame]]
        a, b, c = (np.log(m[at + k] + 1e-12) for k in (-1, 0, 1))
        bend = a - 2 * b + c
        shift = np.divide(0.5 * (a - c), bend, out=np.zeros_like(bend), where=bend != 0)
        out.append(np.column_stack([np.full(len(at), (i + WINDOW / 2) / sr), (lo + at + shift) * sr / WINDOW, m[at]]))
    return np.concatenate(out) if out else np.zeros((0, 3))


def _semitones(hz: Any, cents: float = 0.0) -> Any:
    """The MIDI number, with fractions, of a frequency on a scale that lies `cents` from standard pitch."""
    return 69 + 12 * np.log2(hz / 440.0) - cents / 100


def _tuning(pk: np.ndarray) -> tuple[float, float]:
    if not len(pk):
        return 0.0, 0.0
    semitones, weight = _semitones(pk[:, 1]), np.log1p(pk[:, 2])
    mean = np.sum(weight * np.exp(2j * np.pi * semitones)) / np.sum(weight)
    return float(np.angle(mean) / (2 * np.pi) * 100), float(abs(mean))


def tuning(x: np.ndarray, sr: int) -> tuple[float, float]:
    """How many cents from standard pitch the audio is tuned (-50 to 50), and how well its peaks agree on that (0 to 1)."""
    return _tuning(peaks(x, sr))


def pitch_classes(pk: np.ndarray, cents: float, t0: float | None = None, t1: float | None = None) -> np.ndarray:
    """The share of each of the 12 pitch classes, from C, in the peaks between two times, counted against the tuned reference."""
    if t0 is not None:
        pk = pk[(pk[:, 0] >= t0) & (pk[:, 0] < t1)]
    shares = np.zeros(12)
    if len(pk):
        np.add.at(shares, np.round(_semitones(pk[:, 1], cents)).astype(int) % 12, np.log1p(pk[:, 2]))
    return shares / (shares.sum() or 1.0)


def _keys(shares: np.ndarray) -> list[tuple[str, float]]:
    """All 24 keys with their correlation, the best first."""
    if np.ptp(shares) == 0:
        return []
    found = [(f"{NOTE_NAMES[k]} {mode}", float(np.corrcoef(shares, np.roll(profile, k))[0, 1])) for k in range(12) for mode, profile in (("major", MAJOR), ("minor", MINOR))]
    return sorted(found, key=lambda row: -row[1])


def key(shares: np.ndarray) -> tuple[str, str, float] | None:
    """The key that fits best, the runner-up, and the margin between their correlations; None without any notes."""
    ranked = _keys(shares)
    return (ranked[0][0], ranked[1][0], ranked[0][1] - ranked[1][1]) if ranked else None


def chord_guess(shares: np.ndarray) -> str:
    """The major, minor, maj7, m7 or 7 chord whose notes stand out most from the others."""
    def fit(root: int, steps: tuple[int, ...]) -> float:
        inside = {(root + s) % 12 for s in steps}
        return sum(shares[i] for i in inside) / len(steps) - 0.5 * sum(shares[i] for i in range(12) if i not in inside) / (12 - len(steps))
    root, kind = max(((r, k) for r in range(12) for k in CHORDS), key=lambda c: fit(c[0], CHORDS[c[1]]))
    return NOTE_NAMES[root] + kind


def _strongest(shares: np.ndarray) -> list[str]:
    return [NOTE_NAMES[i] for i in np.argsort(-shares, kind="stable")[:4] if shares[i] > 0]


# ----------------------------------------------------------------------------- bass

def _low_pass(x: np.ndarray, sr: int) -> np.ndarray:
    return sosfiltfilt(butter(4, 220.0, "low", fs=sr, output="sos"), x)


def _period_hz(low: np.ndarray, sr: int, lowest_hz: float = 30.0, highest_hz: float = 260.0) -> float | None:
    """The frequency a low-passed segment repeats at, None when it is quiet or does not repeat."""
    n = len(low)
    if n < sr * 0.08 or an.rms_db(low) < QUIET_BASS_DBFS:
        return None
    spectrum = np.fft.rfft((low - low.mean()) * np.hanning(n), 2 * n)
    ac = np.fft.irfft(spectrum * np.conj(spectrum))[:n]
    first, last = int(sr / highest_hz), min(int(sr / lowest_hz), n - 2)
    below = np.nonzero(ac[1:last] < 0)[0]
    if len(below):
        first = max(first, int(below[0]) + 1)
    lags = np.arange(first + 1, last - 1)
    lags = lags[(ac[lags] >= ac[lags - 1]) & (ac[lags] >= ac[lags + 1]) & (ac[lags] >= 0.5 * ac[0])]
    if not len(lags):
        return None
    # twice the period correlates as well as the period itself, so the shortest that is nearly as strong as the strongest is the note
    lag = int(lags[ac[lags] >= 0.9 * ac[lags].max()][0])
    a, b, c = ac[lag - 1], ac[lag], ac[lag + 1]
    bend = a - 2 * b + c
    return float(sr / (lag + (0.5 * (a - c) / bend if bend else 0.0)))


def _named(hz: float | None, cents: float) -> str | None:
    if hz is None:
        return None
    number = round(float(_semitones(hz, cents)))
    return f"{NOTE_NAMES[number % 12]}{number // 12 - 1}"


def low_note(segment: np.ndarray, sr: int, cents: float = 0.0) -> str | None:
    """The note below 260 Hz in a segment, named on a scale `cents` from standard pitch, such as "A2"; None without one."""
    segment = an.mono(segment)
    return None if len(segment) < sr * 0.08 else _named(_period_hz(_low_pass(segment, sr), sr), cents)


# ----------------------------------------------------------------------------- tempo

def _onsets(x: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """The spectral flux, how much louder the spectrum gets from frame to frame, and the seconds of a frame."""
    window, before, flux = np.hanning(ONSET_WINDOW), None, []
    for i in range(0, len(x) - ONSET_WINDOW, ONSET_HOP):
        now = np.log1p(50 * np.abs(np.fft.rfft(x[i: i + ONSET_WINDOW] * window)))
        flux.append(0.0 if before is None else float(np.maximum(now - before, 0).sum()))
        before = now
    return np.array(flux), ONSET_HOP / sr


def _estimate(flux: np.ndarray, frame_s: float) -> float:
    """The tempo whose beat, two beats, bar and half beat the onsets repeat at most."""
    e = flux - flux.mean()
    ac = correlate(e, e, method="fft")[len(e) - 1:]
    ac = ac / (ac[0] + 1e-12)
    tempos = np.round(np.arange(SLOWEST, FASTEST + 0.05, 0.1), 1)
    score = sum(weight * np.interp(60 / tempos / frame_s * times, np.arange(len(ac)), ac, right=0.0) for times, weight in ((1, 1.0), (2, 0.5), (4, 0.25), (0.5, 0.3)))
    return float(tempos[int(np.argmax(score))])


def _first_beat(flux: np.ndarray, frame_s: float, bpm: float) -> float:
    """Where the beats fall: the phase of a comb at the tempo with the most onset energy; 0 within 60 ms of a beat at the start."""
    period = 60 / bpm / frame_s
    phases = np.arange(0, period, 1.0)
    energy = [flux[np.minimum(np.round(np.arange(p, len(flux), period)).astype(int), len(flux) - 1)].sum() for p in phases]
    first = float(phases[int(np.argmax(energy))] * frame_s)
    return 0.0 if min(first, 60 / bpm - first) <= 0.06 else first


def tempo(x: np.ndarray, sr: int, bpm: float | None = None, bars: int | None = None) -> dict[str, Any]:
    """`bpm`, `bars` when the length is a whole number of them, `from` (how it is known), `first_beat_s`, and `other_fits`: the other
    whole-bar readings of the length. Given `bpm` or `bars` are taken as they are."""
    x = an.mono(x)
    seconds = len(x) / sr
    fits = [(n, n * 240 / seconds) for n in FIT_BARS if SLOWEST <= n * 240 / seconds <= FASTEST]
    flux, frame_s = _onsets(x, sr)
    if bpm:
        said = "the bpm you gave"
        bars = bars or next((n for n in FIT_BARS if abs(n * 240 / seconds / bpm - 1) <= 0.005), None)
    elif bars:
        bpm, said = bars * 240 / seconds, "the bars you gave and the length"
        if not 30 <= bpm <= 400:
            raise ValueError(f"{bars} bars in {seconds:.2f} s would be {bpm:.0f} BPM: give the bars this stretch has, or another stretch with start_s and seconds")
    else:
        heard = _estimate(flux, frame_s)
        agree = [f for f in fits if any(abs(f[1] / (heard * k) - 1) <= 0.02 for k in (0.5, 1, 2))]
        if agree:
            bars, bpm = min(agree, key=lambda f: (not 70 <= f[1] <= 140, abs(math.log2(f[1] / heard))))
            said = f"its length is {bars} bar{'s' if bars > 1 else ''} at {bpm:.1f} BPM, and the onsets agree"
        else:
            bpm, said = heard, "onsets only: the length is not a whole number of bars at that tempo"
    others = [{"bars": n, "bpm": b} for n, b in fits if n != bars]
    return {"bpm": bpm, **({"bars": bars} if bars else {}), "from": said, "first_beat_s": 0.0 if bars else _first_beat(flux, frame_s, bpm),
            **({"other_fits": others} if others else {})}


# ----------------------------------------------------------------------------- the whole reading

def read(x: np.ndarray, sr: int, bpm: float | None = None, bars: int | None = None, first_beat_s: float | None = None) -> dict[str, Any]:
    """Tempo, tuning, key, and for each bar its four strongest notes, a chord guess and the bass note of each beat, with how far to
    believe it. What is not there is left out. Audio shorter than a bar is read as one. Raises NothingToRead."""
    x = an.mono(np.asarray(x, dtype=np.float64))
    seconds = len(x) / sr
    if seconds < MIN_SECONDS:
        raise NothingToRead(f"{seconds:.2f} s of audio is too short to read music from: choose at least {MIN_SECONDS:g} s with start_s and seconds")
    if an.peak_db(x) < SILENT_DBFS:
        raise NothingToRead(f"these {seconds:.1f} s are silent (peak under {SILENT_DBFS:g} dBFS): choose another stretch with start_s and seconds")
    time = tempo(x, sr, bpm, bars)
    beat, first = 60 / time["bpm"], time["first_beat_s"] if first_beat_s is None else first_beat_s
    pk, low = peaks(x, sr), _low_pass(x, sr)
    cents, clear = _tuning(pk)

    def stretch(audio: np.ndarray, start: float, end: float) -> np.ndarray:
        return audio[round(start * sr): round(end * sr)]

    rows = []
    for i in range(max(1, int((seconds - first) / (4 * beat) + 0.02))):         # a few samples short of a bar is a bar
        t = first + i * 4 * beat
        row: dict[str, Any] = {"bar": i + 1}
        shares = pitch_classes(pk, cents, t, t + 4 * beat)
        if shares.any() and an.peak_db(stretch(x, t, t + 4 * beat)) >= SILENT_DBFS:
            row.update(notes=_strongest(shares), chord_guess=chord_guess(shares))
        bass = [_named(_period_hz(stretch(low, t + b * beat, t + (b + 1) * beat), sr), cents) for b in range(4)]
        if any(bass):
            row["bass"] = bass
        rows.append(row)
    found = key(pitch_classes(pk, cents))
    names = {"key": found[0], "key_runner_up": found[1], "key_margin": round(found[2], 2)} if found else {}
    doubts = [text for text, applies in ((UNCLEAR, round(clear, 2) < CLEAR), (CLOSE_CALL, found is not None and round(found[2], 2) < CLOSE_KEYS)) if applies]
    shown = {**time, "bpm": round(time["bpm"], 1), "first_beat_s": round(first, 2)}
    if "other_fits" in time:
        shown["other_fits"] = [{**f, "bpm": round(f["bpm"], 1)} for f in time["other_fits"]]
    return {"seconds": round(seconds, 2), "tempo": shown, "tuning_cents": round(cents), "tuning_clear": round(clear, 2), **names, "bars": rows,
            "believe_it": " ".join([BELIEVE, *doubts])}


def _moved(name: str | None, semitones: int, octave: bool = False) -> str | None:
    """A note, chord or key name so many semitones up; with `octave` the number behind the note is its octave."""
    if name is None:
        return None
    note, rest = re.fullmatch(r"([A-G]#?)(.*)", name).groups()
    number = NOTE_NAMES.index(note) + semitones
    return NOTE_NAMES[number % 12] + (str(int(rest) + number // 12) if octave else rest)


def transposed(reading: dict[str, Any], semitones: float) -> dict[str, Any]:
    """The reading as it will sound when the sound is pitched by so many semitones, fractions allowed, which changes its speed as well."""
    cents = reading["tuning_cents"] + 100 * semitones
    up, faster = math.floor(cents / 100 + 0.5), 2 ** (semitones / 12)
    time = {k: v for k, v in reading["tempo"].items() if k != "from"}
    time.update(bpm=round(time["bpm"] * faster, 1), first_beat_s=round(time["first_beat_s"] / faster, 2))
    if "other_fits" in time:
        time["other_fits"] = [{**f, "bpm": round(f["bpm"] * faster, 1)} for f in time["other_fits"]]
    bars = [{**bar, **({"notes": [_moved(n, up) for n in bar["notes"]], "chord_guess": _moved(bar["chord_guess"], up)} if "notes" in bar else {}),
             **({"bass": [_moved(n, up, octave=True) for n in bar["bass"]]} if "bass" in bar else {})} for bar in reading["bars"]]
    return {**reading, "seconds": round(reading["seconds"] / faster, 2), "tempo": time, "tuning_cents": round(cents - 100 * up),
            **{k: _moved(reading[k], up) for k in ("key", "key_runner_up") if k in reading}, "bars": bars}


# ----------------------------------------------------------------------------- groups beside each other

def stem(reading: dict[str, Any]) -> dict[str, Any]:
    """What `clashes` compares: the tuning, the bass note of each beat over all bars in one list, and the strongest notes of each bar."""
    bass = [note for bar in reading["bars"] for note in bar.get("bass", [None] * 4)]
    return {**{k: reading[k] for k in ("tuning_cents", "tuning_clear")}, **({"bass": bass} if any(bass) else {}),
            "bars": [{"bar": bar["bar"], "notes": bar["notes"]} for bar in reading["bars"] if "notes" in bar]}


def _semitone_apart(a: str, b: str) -> bool:
    return (NOTE_NAMES.index(a) - NOTE_NAMES.index(b)) % 12 in (1, 11)


def _in_words(names: list[str]) -> str:
    return " and ".join(filter(None, [", ".join(names[:-1]), names[-1]]))


BASS_OCTAVE = 2


def _octave(note: str) -> int:
    return int(note.lstrip("ABCDEFG#"))


def _two_basses(a: str, b: str, ra: dict[str, Any], rb: dict[str, Any], beats: int) -> tuple[int, str] | None:
    # a bass is a note below C3: a lead that dips to D3 is no second bass
    both = [(beat, *(n.rstrip("-0123456789") for n in pair)) for beat, pair in enumerate(zip(ra.get("bass", [])[:beats], rb.get("bass", [])), start=1)
            if all(pair) and all(_octave(n) <= BASS_OCTAVE for n in pair)]
    differ = [row for row in both if row[1] != row[2]]
    if len(differ) < max(2, len(both) / 4):
        return None
    named = sorted(differ, key=lambda row: not _semitone_apart(row[1], row[2]))[:3]
    return len(differ), (f"Groups {a} and {b} both play bass notes, and on different notes in {len(differ)} of the {len(both)} beats where both sound "
                         f"({'; '.join(f'beat {beat}: {na} against {nb}' for beat, na, nb in named)}): two bass lines at once. If the low end blurs, high-pass the loop's group or "
                         "follow its notes.")


def _two_tunings(a: str, b: str, ra: dict[str, Any], rb: dict[str, Any]) -> tuple[int, str] | None:
    ca, cb = ra["tuning_cents"], rb["tuning_cents"]
    apart = abs((ca - cb + 50) % 100 - 50)
    if apart <= 20:
        return None
    return apart, (f"Group {a} is tuned {ca} cents and group {b} {cb} cents from standard pitch: {apart} apart. Give the spec tuning_cents: {max(ca, cb, key=abs)} so that "
                   "concert notes follow the loop, or pitch the loop by whole semitones.")


def _neighbours(x: str, y: str, rx: dict[str, Any], ry: dict[str, Any]) -> tuple[float, str] | None:
    others = {bar["bar"]: bar["notes"] for bar in ry["bars"]}
    found = []
    for bar in rx["bars"]:
        theirs = others.get(bar["bar"], [])
        # a semitone that one of the two groups has inside its own bar is harmony, a major seventh for one: only a pair of notes that
        # neither group plays together counts
        pairs = [(n, m) for n in bar["notes"] for m in theirs if n not in theirs and m not in bar["notes"] and _semitone_apart(n, m)]
        notes = list(dict.fromkeys(n for n, _m in pairs))
        if notes:
            found.append((bar["bar"], notes, list(dict.fromkeys(m for _n, m in pairs))))
    if not found or len(found) < len(rx["bars"]) / 2:
        return None
    bar, notes, theirs = found[0]
    return len(found) / len(rx["bars"]), (f"Group {x} plays notes a semitone from group {y}'s in {len(found)} of {len(rx['bars'])} bars (bar {bar}: {_in_words(notes)} against "
                                          f"{_in_words(theirs)}): they will sound wrong unless it is a passing note. Use the notes analyze_music gives for the bar.")


def clashes(groups: dict[str, dict[str, Any]], beats: int) -> list[str]:
    """What does not go together between groups that were read alone (see `stem`), in at most six sentences: two basses first, then
    tunings, then notes a semitone apart, and of each kind the worst first. A pair of groups gets one sentence of a kind."""
    clear = [(g, r) for g, r in sorted(groups.items()) if r["tuning_clear"] >= CLEAR_TO_COMPARE]
    basses, tunings, notes = [], [], []
    pairs: dict[frozenset[str], dict[str, tuple[float, str]]] = {}
    for (a, ra), (b, rb) in combinations(clear, 2):
        basses.append(_two_basses(a, b, ra, rb, beats))
        tunings.append(_two_tunings(a, b, ra, rb))
        off = {x: found for x, found in ((a, _neighbours(a, b, ra, rb)), (b, _neighbours(b, a, rb, ra))) if found}
        if off:
            pairs[frozenset((a, b))] = off
    # what is a semitone from one side is one from the other as well, so a pair is named once, and a group that is off from several others
    # is named once for all of them: the group in the most such pairs first (of equals the later one, which was added to the others)
    while pairs:
        count = {g: sum(g in pair for pair in pairs) for pair in pairs for g in pair}
        worst = max(count, key=lambda g: (count[g], g))
        own = [off[worst] if worst in off else next(iter(off.values())) for pair, off in pairs.items() if worst in pair]
        notes.append(max(own, key=lambda found: found[0]))
        pairs = {pair: off for pair, off in pairs.items() if worst not in pair}
    return [text for kind in (basses, tunings, notes) for _weight, text in sorted(filter(None, kind), key=lambda found: -found[0])][:MAX_CLASHES]
