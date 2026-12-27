"""The companion sample library: every saved sound indexed with measured features and labels, searchable.

Records come from the device (every slot of the newest backup, with TE's display names and metadata), from WAVs imported
on the Mac (not necessarily loaded on the device) and from uploads. Each record carries measured features (length,
attack, decay, brightness, pitch and its confidence, low/high energy shares), labels (a fixed category vocabulary plus
descriptors; from the name when it says something, otherwise guessed from the features and marked so, unless the importer
gave the category), free user tags and an optional free-text description. The index lives at ~/Music/ko-bridge/library/index.json; imported audio is copied to ~/Music/ko-bridge/library/wav/.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import re
import shutil
import time
import zlib
from typing import Any, Literal

import numpy as np

from . import config as C

CATEGORIES = ("kick", "snare", "rim", "clap", "hat_closed", "hat_open", "ride", "crash", "cymbal", "tom", "shaker", "tambourine",
              "conga", "bongo", "cowbell", "clave", "perc", "bass", "sub", "reese", "chord", "pad", "string", "piano", "keys", "organ",
              "pluck", "stab", "lead", "brass", "wind", "guitar", "bell", "vocal", "fx", "texture", "loop", "note", "phrase", "hit", "unknown")
DESCRIPTORS = ("short", "medium", "long", "sustained", "decaying", "bright", "dark", "punchy", "soft", "noisy", "tonal", "pitched",
               "stereo", "low", "high", "clangy")
BANKS = (("kick", 1, 99), ("snare", 100, 199), ("hat", 200, 299), ("perc", 300, 399), ("bass", 400, 499), ("melodic", 500, 599), ("user", 600, 999))
BANK_CATEGORY = {"kick": "kick", "snare": "snare", "hat": "hat_closed", "perc": "perc", "bass": "bass", "melodic": "keys"}
ExtractMode = Literal["hits", "notes", "phrases", "events", "windows"]

# name fragments -> categories (TE's factory names are descriptive; checked longest fragment first)
NAME_RULES = [
    ("closed hat", "hat_closed"), ("hat closed", "hat_closed"), ("hh closed", "hat_closed"), ("open hat", "hat_open"), ("hat open", "hat_open"),
    ("hh open", "hat_open"), ("hihat", "hat_closed"), ("dbl hat", "hat_closed"), ("golden hat", "hat_closed"), ("shine hat", "hat_closed"),
    ("crunch hat", "hat_closed"), ("brush hat", "hat_open"), ("hat", "hat_closed"),
    ("rimshot", "rim"), ("rim", "rim"), ("snare", "snare"), ("snr", "snare"), ("quik roll", "snare"), ("kick", "kick"), ("kik", "kick"),
    ("clap", "clap"), ("ride", "ride"), ("crash", "crash"), ("china", "cymbal"), ("splash", "cymbal"), ("cymbal", "cymbal"), ("cym ", "cymbal"),
    ("tom", "tom"), ("shaker", "shaker"), ("shake", "shaker"), ("cabasa", "shaker"), ("cabase", "shaker"), ("maraca", "shaker"),
    ("tambo", "tambourine"), ("tamb", "tambourine"), ("conga", "conga"), ("bongo", "bongo"), ("cowbell", "cowbell"), ("agogo", "cowbell"),
    ("clave", "clave"), ("guiro", "perc"), ("hand drum", "perc"), ("hundobell", "perc"), ("perc", "perc"),
    ("reese", "reese"), ("sub", "sub"), ("bass", "bass"), ("chordy", "chord"), ("chord", "chord"), ("soothe", "pad"), ("string", "string"),
    ("cello", "string"), ("epiano", "keys"), ("piano", "piano"), ("wurli", "keys"), ("clav", "keys"), ("vibes", "keys"), ("organ", "organ"),
    ("pluck", "pluck"), ("stab", "stab"), ("lead", "lead"), ("trumpet", "brass"), ("trombone", "brass"), ("horn", "brass"), ("flute", "wind"),
    ("guitar", "guitar"), ("strato", "guitar"), ("sitar", "guitar"), ("guzheng", "guitar"), ("vox", "vocal"), ("vocal", "vocal"),
    ("bell", "bell"), ("birds", "fx"), ("tape", "fx"), ("fx", "fx"), ("noise", "fx"), ("sky", "pad"), ("search chord", "chord"),
    ("square", "bass"), ("buzz", "bass"), ("growl", "bass"), ("wobb", "bass"), ("twang", "bass"), ("thmp", "bass"), ("thub", "bass"),
    ("mud", "bass"), ("boing", "fx"), ("puff", "fx"), ("tock", "perc"), ("revy", "fx"), ("orga", "organ"),
]


def _dir() -> str:
    return C.folder("library")


def index_path() -> str:
    return os.path.join(_dir(), "index.json")


# ----------------------------------------------------------------------------- features

def _env_db(x: np.ndarray, sr: int, win_ms: float = 1.0) -> np.ndarray:
    win = max(1, int(sr * win_ms / 1000))
    n = len(x) // win
    if n == 0:
        return np.full(1, -120.0)
    frames = x[: n * win].reshape(n, win).astype(np.float64)
    return 20 * np.log10(np.sqrt(np.mean(frames * frames, axis=1)) + 1e-12)


_PITCH_CLASSES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_FLAT_TO_SHARP = {"DB": "C#", "EB": "D#", "GB": "F#", "AB": "G#", "BB": "A#"}
_TONAL_WORDS = {"bass", "reese", "growl", "wub", "chord", "chords", "stab", "key", "keys", "note", "pad", "lead", "pluck",
                "piano", "epiano", "rhodes", "organ", "synth", "arp", "bell", "string", "strings", "vox", "vocal", "choir", "root", "tone",
                "in", "808"}


def parse_note_from_name(name: str | None) -> dict[str, Any] | None:
    """Extract an explicit musical pitch class (and optional octave/MIDI note) from a sample name or filename.

    Examples:
    - `"Cymatics - Dubstep Bass E"` -> `{"pitch_class": "E", "octave": None, "midi_note": None}`
    - `"808_F#1"` -> `{"pitch_class": "F#", "octave": 1, "midi_note": 30}`
    - `"liquid chord em7"` -> `{"pitch_class": "E", "octave": None, "midi_note": None}`
    """
    if not name:
        return None
    stem = re.sub(r"\.(wav|pcm|aif|aiff|flac)$", "", str(name), flags=re.IGNORECASE).strip()
    tokens = [t for t in re.split(r"[\s_\-]+", stem) if t]
    for idx in range(len(tokens) - 1, -1, -1):
        tok = tokens[idx]
        # Avoid matching a standalone English article "a" in the middle of a phrase unless it's the final token
        if tok.lower() == "a" and idx < len(tokens) - 1:
            continue
        m = re.fullmatch(r"([A-Ga-g])([#b]?)(?:m|min|maj|m7|maj7|7)?([0-6])?", tok)
        if not m:
            continue
        letter = m.group(1).upper()
        acc = m.group(2)
        oct_str = m.group(3)
        # A bare letter (no octave, no accidental) is a variant marker in TE's naming ("nt kick b", "snare mini bm":
        # 46 factory names) unless a tonal word precedes it ("dubstep bass e", "chord em7").
        if oct_str is None and not acc:
            prev = tokens[idx - 1].lower() if idx > 0 else ""
            if prev not in _TONAL_WORDS:
                continue
        pc = letter + ("#" if acc == "#" else "")
        if acc == "b":
            pc = _FLAT_TO_SHARP.get(letter + "B", letter)
        if pc not in _PITCH_CLASSES:
            continue
        octave = int(oct_str) if oct_str is not None else None
        midi_note = (_PITCH_CLASSES.index(pc) + 12 * (octave + 1)) if octave is not None else None
        return {"pitch_class": pc, "octave": octave, "midi_note": midi_note}
    return None


def _f0(seg: np.ndarray, sr: int, fmin: float = 30.0, fmax: float = 2500.0) -> tuple[float | None, float]:
    seg = seg.astype(np.float64)
    if len(seg) < sr * 0.03 or not np.any(seg):
        return None, 0.0
    seg = seg - seg.mean()
    n = len(seg)
    f = np.fft.rfft(seg * np.hanning(n), 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    lo, hi = int(sr / fmax), min(int(sr / fmin), n - 2)
    if hi <= lo:
        return None, 0.0
    # skip the slow fall from lag 0 (a low sine has barely changed after a few samples): search only past the first
    # dip below zero, so the first real peak is the period
    below = np.nonzero(ac[1:hi] < 0)[0]
    start = max(lo, int(below[0]) + 1) if len(below) else lo
    if hi <= start + 1:
        return None, 0.0
    lag = start + int(np.argmax(ac[start:hi]))
    # For a periodic tone the autocorrelation at every multiple of the period is as high as at the period, and a period that is not
    # a whole number of samples is sampled off its top: an electric piano at 522 Hz (89.8 samples) read 0.981 at lag 90 and 0.986 at
    # lag 358, and was filed two octaves low (2026-12-26). So the period is the shortest lag whose peak, taken between the samples,
    # comes within 3 % of the highest.
    def top(i: int) -> tuple[float, float]:
        a, b, c = ac[i - 1], ac[i], ac[i + 1]
        denom = a - 2 * b + c
        shift = 0.5 * (a - c) / denom if denom != 0 else 0.0
        return i + shift, b - 0.25 * (a - c) * shift
    # The longer lag still says how long the period is, and says it better: divided by the periods in it, its error is divided too. That
    # piano's hammer rings at 5.76 times the note and pulls the first peak to 91 samples, 25 cents flat; 358.4 / 4 is right within 2.
    length, best = top(lag)
    for i in range(max(start, 2), int(lag * 0.6)):          # a shorter period is at most half as long; ripples beside the top are not one
        if ac[i] >= ac[i - 1] and ac[i] > ac[i + 1] and top(i)[1] >= 0.97 * best:
            length /= max(1, round(length / top(i)[0]))
            lag = i
            break
    conf = float(ac[lag] / (ac[0] + 1e-12))
    lag = length
    if not np.isfinite(lag) or lag <= 0 or not np.isfinite(conf):
        return None, 0.0
    f0 = float(sr / lag)
    if not (fmin * 0.5 <= f0 <= fmax * 2):
        return None, 0.0
    return f0, max(0.0, min(1.0, conf))


CLANG_DB = -20.0            # a partial between the harmonics this close to the strongest one is heard as metal, and as a note of its own


def _clang(seg: np.ndarray, sr: int, f0: float) -> tuple[float, float] | None:
    """The strongest partial that is no harmonic of the note: its level under the strongest partial in dB, and how many times the note it
    is. A bell or an electric piano's hammer has one. In one note it is colour; every note of a chord brings its own, and they are in no
    key: an electric piano with one at 5.76 times the note, 12.5 dB down, was called "clanging and atonal" in chords (2026-12-27)."""
    if len(seg) < 0.08 * sr:
        return None
    n = 1 << 16
    spec = np.abs(np.fft.rfft((seg - seg.mean()) * np.hanning(len(seg)), n))
    freqs = np.fft.rfftfreq(n, 1 / sr)
    ratio = freqs / f0
    apart = np.abs(ratio - np.round(ratio)) * f0
    # further from a harmonic than the window's own width and than a detuned or bent harmonic strays, above the first and up to the twelfth
    between = (ratio > 1.2) & (ratio < 12.0) & (apart > np.maximum(3.0 * sr / len(seg), 0.035 * freqs)) & (freqs < 0.45 * sr)
    if not between.any():
        return None
    i = int(np.argmax(np.where(between, spec, 0.0)))
    if not (spec[i] >= spec[i - 1] and spec[i] >= spec[i + 1]):
        return None                                         # the flank of a harmonic, not a partial
    return float(20 * np.log10(spec[i] / (spec.max() + 1e-18) + 1e-12)), float(ratio[i])


def clangs(f: dict[str, Any]) -> bool:
    return f.get("clang_db") is not None and f["clang_db"] > CLANG_DB          # 0.0 is the loudest there is


def features(x: np.ndarray, sr: int, channels: int = 1, name: str | None = None) -> dict[str, Any]:
    """Measured features of one sound (x = mono float32 in [-1, 1])."""
    x = np.asarray(x, dtype=np.float32)
    n = len(x)
    seconds = n / sr
    if n == 0:
        return {"seconds": 0.0}
    peak = float(np.max(np.abs(x))) if n else 0.0
    env = _env_db(x, sr, 1.0)                           # 1 ms RMS envelope in dB
    peak_i = int(np.argmax(env))
    peak_db = float(env[peak_i])
    lin = 10 ** (env / 20)
    # attack: first 10% to first 90% of the peak amplitude
    i10 = int(np.argmax(lin >= 0.1 * lin[peak_i])) if lin[peak_i] > 0 else 0
    i90 = int(np.argmax(lin >= 0.9 * lin[peak_i])) if lin[peak_i] > 0 else 0
    attack_ms = max(0.0, (i90 - i10) * 1.0)
    # decay: ms from the peak until the envelope stays 20 dB under it
    below = np.nonzero(env[peak_i:] < peak_db - 20)[0]
    decay_ms = float(below[0]) if len(below) else None
    # sustain: level in the middle third relative to the first 100 ms after the peak
    third = max(1, len(env) // 3)
    mid = float(np.mean(env[third: 2 * third])) if len(env) >= 3 else peak_db
    head = float(np.mean(env[peak_i: peak_i + 100])) if len(env) > peak_i else peak_db
    sustain_db = (mid - head) if seconds > 0.3 else -60.0
    # spectra: first 100 ms after onset and whole
    def centroid_and_shares(seg):
        if len(seg) < 64:
            return None, None, None
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
        freqs = np.fft.rfftfreq(len(seg), 1 / sr)
        total = float(spec.sum()) + 1e-18
        return float((freqs * spec).sum() / total), float(spec[freqs < 150].sum() / total), float(spec[freqs > 4000].sum() / total)
    onset = int(i10 * sr / 1000)
    cen_head, low_head, high_head = centroid_and_shares(x[onset: onset + int(0.1 * sr)])
    cen_all, low_all, high_all = centroid_and_shares(x[onset:])
    # pitch on the 200 ms after the attack (skipping the first 20 ms transient)
    seg = x[onset + int(0.02 * sr): onset + int(0.22 * sr)]
    f0, conf = _f0(seg, sr)
    # Measure pitch drift between early (20-120 ms) and late (120-220 ms) windows to detect sweeping FX / 808 drops
    seg_early = x[onset + int(0.02 * sr): onset + int(0.12 * sr)]
    seg_late = x[onset + int(0.12 * sr): onset + int(0.22 * sr)]
    f0_early, conf_early = _f0(seg_early, sr)
    f0_late, conf_late = _f0(seg_late, sr)
    pitch_drift_cents = None
    if f0_early and f0_late and conf_early > 0.45 and conf_late > 0.45:
        pitch_drift_cents = round(float(1200.0 * np.log2(f0_late / f0_early)), 1)
    pitch_stable = True if pitch_drift_cents is None else (abs(pitch_drift_cents) <= 150.0)

    midi = float(69 + 12 * np.log2(f0 / 440)) if (f0 and f0 > 0) else None
    hint = parse_note_from_name(name)
    # If the sample name explicitly states a note (e.g. "Dubstep Bass E") and autocorrelation locked onto the 3rd
    # harmonic (+7 semitones / fifth above), disambiguate back to the fundamental pitch class.
    if hint and midi is not None and conf > 0.45:
        hint_pc_idx = _PITCH_CLASSES.index(hint["pitch_class"])
        meas_pc_idx = int(round(midi)) % 12
        diff = (meas_pc_idx - hint_pc_idx) % 12
        if diff == 7:  # 3rd harmonic: 19.02 semitones above the fundamental (an octave and a fifth), so drop 19, not 7
            midi = round(midi) - 19.0
            f0 = float(440.0 * (2.0 ** ((midi - 69.0) / 12.0)))

    # spectral flatness (0 tonal .. 1 noisy), bandwidth and the share of energy in body (150-800) and presence (800-4000) bands
    body = x[onset: onset + int(0.4 * sr)] if n - onset > 64 else x
    spec = np.abs(np.fft.rfft(body * np.hanning(len(body)))) ** 2 + 1e-18
    freqs = np.fft.rfftfreq(len(body), 1 / sr)
    band = (freqs > 60) & (freqs < 16000)
    flatness = float(np.exp(np.mean(np.log(spec[band]))) / np.mean(spec[band]))
    total = float(spec.sum())
    cen_b = float((freqs * spec).sum() / total)
    bandwidth = float(np.sqrt(((freqs - cen_b) ** 2 * spec).sum() / total))
    mid_share = float(spec[(freqs >= 150) & (freqs < 800)].sum() / total)
    presence_share = float(spec[(freqs >= 800) & (freqs < 4000)].sum() / total)
    head = x[onset: onset + int(0.02 * sr)]
    crest = float(np.max(np.abs(head)) / (np.sqrt(np.mean(head.astype(np.float64) ** 2)) + 1e-9)) if len(head) else 0.0
    # decay shape: how much level is left a third and two thirds of the way through
    third = max(1, len(env) // 3)
    late_db = float(np.mean(env[2 * third:])) - peak_db if len(env) > 3 else -60.0
    clang = _clang(x[onset: onset + int(0.15 * sr)], sr, f0) if f0 and conf >= 0.85 and flatness < 0.08 else None
    return {
        "flatness": round(flatness, 3), "bandwidth_hz": round(bandwidth), "mid_share": round(mid_share, 3), "presence_share": round(presence_share, 3),
        "crest": round(crest, 1), "late_level_db": round(late_db, 1),
        "seconds": round(seconds, 3), "peak_dbfs": round(20 * np.log10(peak + 1e-12), 1), "rms_dbfs": round(float(20 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)), 1),
        "attack_ms": round(attack_ms, 1), "decay_ms": None if decay_ms is None else round(decay_ms, 0), "sustain_db": round(sustain_db, 1),
        "centroid_hz": None if cen_head is None else round(cen_head), "centroid_hz_overall": None if cen_all is None else round(cen_all),
        "low_share": None if low_all is None else round(low_all, 3), "high_share": None if high_all is None else round(high_all, 3),
        "f0_hz": None if f0 is None else round(f0, 1), "pitch_confidence": round(conf, 2),
        "midi_note": None if midi is None else round(float(midi), 1),
        "pitch_class": None if midi is None else _PITCH_CLASSES[int(round(midi)) % 12],
        "pitch_drift_cents": pitch_drift_cents,
        "pitch_stable": pitch_stable,
        "clang_db": None if clang is None else round(clang[0], 1), "clang_ratio": None if clang is None else round(clang[1], 2),
        "name_pitch_hint": hint["pitch_class"] if hint else None,
        "stereo": channels > 1,
    }


# ----------------------------------------------------------------------------- labels

def category_from_name(name: str | None) -> str | None:
    if not name:
        return None
    low = f" {name.lower()} "
    for frag, cat in NAME_RULES:
        if frag in low:
            return cat
    return None


def bank_of(slot: int | None) -> str | None:
    if slot is None:
        return None
    for label, lo, hi in BANKS:
        if lo <= slot <= hi:
            return label
    return None


def guess_category(f: dict[str, Any], bank: str | None) -> str:
    """A category from features alone, for sounds whose name says nothing (user slots, imports)."""
    sec, att = f.get("seconds", 0), f.get("attack_ms", 0)
    dec = f.get("decay_ms")
    dec = sec * 1000.0 if dec is None else dec          # a file that ends before falling 20 dB decayed with its length
    cen = f.get("centroid_hz") or 0
    low, high = f.get("low_share") or 0, f.get("high_share") or 0
    conf, f0 = f.get("pitch_confidence", 0), f.get("f0_hz") or 0
    sustained = f.get("sustain_db", -60) > -12
    percussive = att < 15 and dec < 500 and not sustained
    # factory banks are a strong prior when the name says nothing
    if bank == "kick":
        return "kick"
    if bank == "snare":
        return "snare"
    if bank == "hat":
        return "hat_closed" if sec < 0.15 else ("hat_open" if sec < 1.2 else "cymbal")
    if sec > 2.5 and not (conf > 0.75 and f0 < 150):
        return "loop" if (f.get("rms_dbfs", -60) > -30 and not sustained) else "texture"
    if percussive:
        if low > 0.45 and (f0 < 120 or conf < 0.5):
            return "kick"
        if cen > 5000 and sec < 0.15:
            return "hat_closed"
        if cen > 3500 and sec >= 0.15:
            return "hat_open" if sec < 1.2 else "cymbal"
        if conf > 0.7 and 70 < f0 < 450 and low < 0.45:
            return "tom"
        if 1000 < cen <= 3500:
            return "snare"
        return "perc"
    if conf > 0.5:
        if f0 and f0 < 130:
            return "bass"
        return "keys" if sec < 1.5 else "pad"
    if bank in BANK_CATEGORY:
        return BANK_CATEGORY[bank]
    return "unknown"


def descriptors(f: dict[str, Any]) -> list[str]:
    out = []
    sec = f.get("seconds", 0)
    out.append("short" if sec < 0.15 else "long" if sec > 1.0 else "medium")
    if f.get("sustain_db", -40) > -12:
        out.append("sustained")
    elif f.get("decay_ms") is not None:
        out.append("decaying")
    cen = f.get("centroid_hz") or 0
    if cen > 3000:
        out.append("bright")
    elif cen and cen < 800:
        out.append("dark")
    if f.get("attack_ms", 0) < 5:
        out.append("punchy")
    elif f.get("attack_ms", 0) > 40:
        out.append("soft")
    conf = f.get("pitch_confidence", 0)
    if conf > 0.75:
        out.append("tonal")
    if conf > 0.5:
        out.append("pitched")
    elif conf < 0.3 and (f.get("high_share") or 0) > 0.15:
        out.append("noisy")
    if f.get("stereo"):
        out.append("stereo")
    if (f.get("low_share") or 0) > 0.5:
        out.append("low")
    if (f.get("high_share") or 0) > 0.5:
        out.append("high")
    if clangs(f):
        out.append("clangy")
    return out


def character(record: dict[str, Any]) -> str:
    """One readable line about what a sound is like, from its measurements."""
    f = record.get("features", {})
    sec = f.get("seconds", 0)
    words = []
    words.append("very short" if sec < 0.08 else "short" if sec < 0.25 else "medium" if sec < 1.0 else "long" if sec < 3 else "very long")
    conf = f.get("pitch_confidence", 0)
    if conf > 0.75 and f.get("pitch_class"):
        words.append(f"clearly pitched at {f['pitch_class']}{'' if f.get('midi_note') is None else int(round(f['midi_note'])) // 12 - 1}")
    elif conf > 0.5 and f.get("pitch_class"):
        words.append(f"loosely pitched around {f['pitch_class']}")
    else:
        words.append("unpitched")
    flat = f.get("flatness") or 0
    words.append("noisy" if flat > 0.3 else "textured" if flat > 0.08 else "tonal")
    cen = f.get("centroid_hz") or 0
    words.append("very bright" if cen > 6000 else "bright" if cen > 2500 else "mid" if cen > 800 else "dark" if cen > 200 else "sub-heavy")
    att = f.get("attack_ms", 0)
    words.append("clicky attack" if (f.get("crest") or 0) > 6 and att < 5 else "hard attack" if att < 10 else "soft attack" if att > 60 else "medium attack")
    late = f.get("late_level_db", -60)
    words.append("sustains" if late > -12 else "rings" if late > -30 else "decays fast")
    if clangs(f):
        words.append(f"also rings at {f['clang_ratio']:g} times its note ({f['clang_db']:.0f} dB), which clashes in chords")
    if f.get("stereo"):
        words.append("stereo" + (" wide" if (f.get("stereo_width") or 0) > 0.5 else ""))
    return ", ".join(words)


def auto_name(record: dict[str, Any]) -> str:
    """A descriptive stand-in for placeholder names like '845 sample_01'."""
    f = record.get("features", {})
    cat = record.get("category", "sound")
    pitch = f.get("pitch_class") if f.get("pitch_confidence", 0) > 0.5 else None
    ms = int(round((f.get("seconds") or 0) * 1000))
    bits = [cat]
    if pitch:
        bits.append(pitch + ("" if f.get("midi_note") is None else str(int(round(f["midi_note"])) // 12 - 1)))
    cen = f.get("centroid_hz") or 0
    bits.append("bright" if cen > 3000 else "dark" if cen < 400 else "mid")
    bits.append(f"{ms}ms" if ms < 1000 else f"{ms / 1000:.1f}s")
    return " ".join(bits)


def is_placeholder(name: str | None) -> bool:
    return not name or bool(re.fullmatch(r"\s*\d*\s*sample_\d+\s*|\s*\d+\.pcm\s*|\s*\d+[-_]\d+_\d+\s*", name))


def label(record: dict[str, Any], category: str | None = None, label_source: str | None = None) -> None:
    """Fill in category, label_source, labels and character. A given `category` is stored as it is (label_source "given"
    unless named); otherwise the name decides, and when it says nothing the features do."""
    f = record.get("features", {})
    name_cat = category_from_name(record.get("name"))
    if category:
        record["category"], record["label_source"] = category, label_source or "given"
    elif name_cat:
        record["category"], record["label_source"] = name_cat, "name"
    else:
        record["category"], record["label_source"] = guess_category(f, record.get("bank")), "guessed"
    record["labels"] = [record["category"]] + descriptors(f)
    if record.get("bank") and record["bank"] != "user":
        record["labels"].append(f"bank:{record['bank']}")
    record["character"] = character(record)
    if is_placeholder(record.get("name")):
        record["auto_name"] = auto_name(record)
        record["labels"].append("placeholder-name")


# ----------------------------------------------------------------------------- cutting

def _cut_pitch(c: dict[str, Any], m: np.ndarray, sr: int) -> float | None:
    """The MIDI pitch of a cut when it is confidently pitched, measured as its record's will be and remembered on the cut."""
    if "midi" not in c:
        f = features(m[c["start"]: c["end"]], sr)
        c["midi"] = f.get("midi_note") if f.get("pitch_confidence", 0) > 0.75 else None
    return c["midi"]


def _alike(a: dict[str, Any], b: dict[str, Any], m: np.ndarray, sr: int) -> bool:
    """Two cuts of `m` with length and brightness within 15%, unless both are confidently pitched half a semitone or more apart."""
    if abs(math.log(a["seconds"] / b["seconds"])) > 0.15 or abs(math.log((a["centroid_hz"] + 50) / (b["centroid_hz"] + 50))) > 0.15:
        return False
    pa, pb = _cut_pitch(a, m, sr), _cut_pitch(b, m, sr)
    return pa is None or pb is None or abs(pa - pb) < 0.5


def _stroke_onsets(m: np.ndarray, sr: int) -> list[int]:
    """The samples where a stroke starts: sharp rises of the level or of what lies above 1500 Hz, in 5 ms frames, more
    than 60 ms apart. A 5 ms frame is shorter than one cycle of a low drum, so its level also rises and falls inside the
    drum's own waveform. Where most of the energy is under 150 Hz a rise therefore counts only if the 25 ms after it, long
    enough for a whole cycle, hold at least twice the energy of the 25 ms before it, and the stroke starts at the frame
    of those 25 ms where the two differ most."""
    from . import analysis as an

    win, cycle = int(sr * 0.005), int(sr * 0.025)
    hp = an.transients(m, sr, cutoff_hz=1500.0)
    total, above_1500, above_150 = (np.concatenate([[0.0], np.cumsum(y * y)]) for y in (m, hp, an.transients(m, sr, cutoff_hz=150.0)))

    def energy(running: np.ndarray, a: int, b: int) -> float:
        return float(running[min(b, len(m))] - running[min(max(0, a), len(m))])

    def placed(o: int, running: np.ndarray) -> int | None:
        if energy(above_150, o, o + cycle) >= 0.5 * energy(total, o, o + cycle):
            return o
        rise = [energy(running, t, t + cycle) / (energy(running, t - cycle, t) + 1e-9) for t in range(o, o + cycle, win)]
        return o + int(np.argmax(rise)) * win if rise[0] >= 2.0 else None

    found: set[int] = set()
    for y, running, rise_db, lookback_ms, refractory, floor_db in ((m, total, 8.0, 50.0, 12 * win, -45.0), (hp, above_1500, 9.0, 40.0, 10 * win, -50.0)):
        last = -refractory
        for o in an.all_onsets(y, sr, rise_db=rise_db, lookback_ms=lookback_ms, refractory_ms=5.0, floor_db=floor_db, win_ms=5.0):
            start = placed(o, running) if o - last >= refractory else None
            if start is not None:
                found.add(start)
                last = start
    onsets = sorted(found)
    return [o for i, o in enumerate(onsets) if i == 0 or o - onsets[i - 1] > int(0.06 * sr)]


def _hit_spans(m: np.ndarray, sr: int, limit_s: float) -> list[tuple[int, int, str, int]]:
    """(start, end, what ended it, room) of transient one-shots: from 2 ms before each onset to the next one, to where the
    level has fallen 36 dB from the stroke's peak, or to limit_s; under 30 ms is dropped. What ended it is "next_onset",
    "decay", "limit" or "piece_end"; the room is the time from the onset to the next one, or to the end of the piece."""
    from . import analysis as an

    onsets = _stroke_onsets(m, sr)
    win, lev = an.frame_levels_db(m, sr, 5.0)
    spans = []
    for i, o in enumerate(onsets):
        nxt = onsets[i + 1] if i + 1 < len(onsets) else len(m)
        end, ended_by = _first_end(o, nxt, len(m), int(limit_s * sr))
        seg_lev = lev[o // win: end // win]
        if len(seg_lev):
            top = int(np.argmax(seg_lev))        # the onset's own frame can still be near silence: the fall counts from the peak
            below = np.nonzero(seg_lev[top:] < seg_lev[top] - 36.0)[0]
            if len(below):
                end, ended_by = min(end, o + (top + int(below[0]) + 1) * win), "decay"
        a = max(0, o - int(0.002 * sr))
        if end - a >= int(0.03 * sr):
            spans.append((a, end, ended_by, nxt - o))
    return spans


def _first_end(start: int, nxt: int, length: int, limit: int) -> tuple[int, str]:
    """Where a sound that has not decayed is cut, and why: at the limit, at the next onset, or at the end of the piece."""
    if start + limit < nxt:
        return start + limit, "limit"
    return nxt, "next_onset" if nxt < length else "piece_end"


def _event_spans(m: np.ndarray, sr: int, limit_s: float) -> list[tuple[int, int, str, int]]:
    """(start, end, what ended it, room), the last two as in _hit_spans, of sounds that follow one another without
    silence: from each full-band onset, at least 250 ms apart, to the next one, to where the level has fallen 36 dB from the event's peak, or to limit_s; under 0.25 s is dropped.
    The onsets are looked for in 50 ms frames, because notes ringing together beat against each other at 10 to 30 Hz and
    shorter frames take every beat for an onset; each is then placed on the 10 ms step near it where the 50 ms after it
    stand out most from the 50 ms before it. A strike that
    raises the level by less than 4 dB, over notes that still ring loudly, is not found."""
    from . import analysis as an

    wide = max(1, int(sr * 0.05))
    padded = np.concatenate([np.zeros(2 * wide), m])        # silence in front, so a sound at the very start is an onset too
    onsets = an.all_onsets(padded, sr, rise_db=4.0, lookback_ms=100.0, refractory_ms=250.0, floor_db=-45.0, win_ms=50.0)
    win, lev = an.frame_levels_db(m, sr, 10.0)
    power = np.concatenate([np.full(5, 1e-6), 10 ** (np.maximum(lev, -60.0) / 10), np.full(5, 1e-6)])
    mean = np.convolve(power, np.ones(5) / 5, mode="valid")  # mean[k] covers the 50 ms before step k, mean[k + 5] the 50 ms after it
    step = mean[5:] / mean[:-5]
    starts = []
    for o in onsets:
        lo = max(0, (o - 3 * wide) // win)
        best = lo + int(np.argmax(step[lo: (o - wide) // win + 1]))
        starts.append(max(0, best - 1) * win)                # one frame early, so the attack is whole
    starts = sorted(set(starts))
    spans = []
    for i, a in enumerate(starts):
        nxt = starts[i + 1] if i + 1 < len(starts) else len(m)
        end, ended_by = _first_end(a, nxt, len(m), int(limit_s * sr))
        seg = lev[a // win: max(a // win + 1, end // win)]
        if len(seg):
            top = int(np.argmax(seg))
            fallen = np.nonzero(seg[top:] < seg[top] - 36.0)[0]
            if len(fallen):
                end, ended_by = min(end, a + (top + int(fallen[0]) + 1) * win), "decay"
        if end - a >= int(0.25 * sr):
            spans.append((a, end, ended_by, nxt - a))
    return spans


def _window_spans(n: int, sr: int, limit_s: float) -> list[tuple[int, int]]:
    """As many windows of limit_s as fit in n samples side by side, spread evenly; one shorter window when none fits."""
    w = min(n, max(1, int(limit_s * sr)))
    if w == 0:
        return []
    count = n // w
    hop = (n - w) / (count - 1) if count > 1 else 0.0
    return [(int(i * hop), int(i * hop) + w) for i in range(count)]


def _most_different_first(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The loudest row, then always the one farthest from those already taken in level (6 dB as one step) and brightness (a third as one step)."""
    left = sorted(rows, key=lambda r: -r["rms_db"])
    points = {id(r): (r["rms_db"] / 6.0, math.log(r["centroid_hz"] + 50.0) / math.log(4 / 3)) for r in left}
    out = left[:1]
    left = left[1:]
    while left:
        far = max(left, key=lambda r: min(math.dist(points[id(r)], points[id(o)]) for o in out))
        out.append(far)
        left.remove(far)
    return out


def _whole_then_varied(rows: list[dict[str, Any]], m: np.ndarray, sr: int, count: int, alike_kept: int | None) -> tuple[list[dict[str, Any]], int]:
    """Up to `count` hits or events worth keeping, and how many were left out because `alike_kept` like them were taken
    (None: no such cap). Those that ended on their own (by decay or at the length limit) come first, then the 2 * count
    with the most room among those cut off by the next onset or the end of the piece, then the rest. Within each group
    the next one is always the farthest from all taken so far in length, brightness, pitch and, counted twice, place in
    the piece; the very first is the one with the most room."""
    if not rows:
        return [], 0

    def scaled(values: list[float]) -> np.ndarray:
        """Divided by the spread of the middle 90%, or by a factor of two when they differ by less."""
        logs = np.log(values)
        return logs / max(math.log(2.0), float(np.percentile(logs, 95) - np.percentile(logs, 5)))

    points = np.stack([scaled([r["seconds"] for r in rows]), scaled([r["centroid_hz"] + 50.0 for r in rows]),
                       np.array([2.0 * r["start"] / len(m) for r in rows])], axis=1)
    midi = [_cut_pitch(r, m, sr) for r in rows]
    pitched = np.array([p is not None for p in midi])
    octaves = np.array([p or 0.0 for p in midi]) / 12.0

    def distances(i: int) -> np.ndarray:
        """From row i to every row. An octave or more of pitch counts as 1, pitched against unpitched as a half."""
        by_pitch = np.where(pitched & pitched[i], np.minimum(1.0, np.abs(octaves - octaves[i])), np.where(pitched != pitched[i], 0.5, 0.0))
        return np.sqrt(((points - points[i]) ** 2).sum(axis=1) + by_pitch ** 2)

    by_room = sorted(range(len(rows)), key=lambda i: (-rows[i]["room_s"], -rows[i]["peak_db"]))
    whole = [i for i in by_room if rows[i]["ended_by"] in ("decay", "limit")]
    cut_off = [i for i in by_room if rows[i]["ended_by"] not in ("decay", "limit")]
    nearest = np.full(len(rows), np.inf)
    kept: list[dict[str, Any]] = []
    left_out = 0
    for group in (whole, cut_off[: 2 * count], cut_off[2 * count:]):
        while group and len(kept) < count:
            i = group.pop(int(np.argmax(nearest[group])))
            if alike_kept is not None and sum(_alike(rows[i], k, m, sr) for k in kept) >= alike_kept:
                left_out += 1
                continue
            kept.append(rows[i])
            nearest = np.minimum(nearest, distances(i))
    return kept, left_out


# ----------------------------------------------------------------------------- the index

def backup_flaw(folder: str) -> str | None:
    """Why a folder is not a complete backup with sounds, or None. backup_device writes manifest.json last, with the number of
    sounds it saved; scripts/backup_projects.py writes one without that number before scripts/backup_sounds.py fetches the
    sounds, and there sounds-summary.json is what comes last."""
    if not os.path.isdir(os.path.join(folder, "sounds")):
        return "it has no sounds folder"
    manifest = C.read_json(os.path.join(folder, "manifest.json"))
    if not isinstance(manifest, dict):
        return "it has no manifest.json, so it was cut short"
    sounds = manifest.get("sounds")
    if isinstance(sounds, dict) and "count" in sounds and sounds.get("downloaded") != sounds["count"] and not os.path.exists(os.path.join(folder, "sounds-summary.json")):
        return f"its manifest lists {sounds['count']} sounds, and nothing says that they were all saved"
    return None


class Library:
    def __init__(self, path: str | None = None):
        self.path = path or index_path()
        data = C.read_json(self.path, {}) or {}
        self.records: dict[str, dict[str, Any]] = data.get("records", {})
        self.meta: dict[str, Any] = data.get("meta", {})

    def save(self) -> None:
        C.write_json(self.path, {"meta": {**self.meta, "saved": time.strftime("%Y-%m-%d %H:%M:%S"), "count": len(self.records)}, "records": self.records})

    # -- building ---------------------------------------------------------------
    def add_pcm(self, rid: str, pcm: bytes, samplerate: int, channels: int, name: str | None, slot: int | None, source: dict[str, Any],
                metadata: dict[str, Any] | None = None, user_tags: list[str] | None = None, description: str | None = None,
                category: str | None = None, label_source: str | None = None) -> dict[str, Any]:
        arr = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        mono = arr.reshape(-1, channels).mean(axis=1) if channels > 1 else arr
        hint_name = name or os.path.basename(str((source or {}).get("original") or (source or {}).get("path") or ""))
        feats = features(mono, samplerate, channels, name=hint_name)
        if channels == 2:
            lr = arr.reshape(-1, 2)
            side = float(np.sqrt(np.mean((lr[:, 0] - lr[:, 1]) ** 2)) + 1e-9)
            midv = float(np.sqrt(np.mean((lr[:, 0] + lr[:, 1]) ** 2)) + 1e-9)
            feats["stereo_width"] = round(side / midv, 3)
        rec: dict[str, Any] = {"id": rid, "name": name, "slot": slot, "bank": bank_of(slot), "samplerate": samplerate, "channels": channels,
                               "frames": len(mono), "source": source, "features": feats,
                               "user_tags": list(user_tags or self.records.get(rid, {}).get("user_tags", []))}
        if metadata:
            rec["device"] = {k: metadata.get(k) for k in ("sound.rootnote", "sound.playmode", "sound.bpm", "time.mode", "sound.amplitude", "sample.start", "sample.end") if k in metadata}
        if description:
            rec["description"] = description
        label(rec, category, label_source)
        self.records[rid] = rec
        return rec

    def rebuild_from_backup(self, backup_dir: str | None = None) -> dict[str, Any]:
        """Index every slot of a complete backup with sounds (default: the newest one)."""
        if backup_dir is None:
            dirs = sorted(d for d in glob.glob(os.path.join(C.HOME, "backups", "*")) if not d.endswith(".partial") and backup_flaw(d) is None)
            if not dirs:
                raise FileNotFoundError(f"no complete backup with sounds under {os.path.join(C.HOME, 'backups')}; run backup_device first")
            backup_dir = dirs[-1]
        elif flaw := backup_flaw(os.path.expanduser(backup_dir)):
            raise ValueError(f"{backup_dir} is not a complete backup with sounds: {flaw}. Without a name the newest complete one is used")
        backup_dir = os.path.expanduser(backup_dir)
        count = 0
        for meta_path in sorted(glob.glob(os.path.join(backup_dir, "sounds", "*.json"))):
            slot = int(os.path.basename(meta_path)[:3])
            d = json.load(open(meta_path))
            md = d["metadata"]
            pcm_path = meta_path[:-5] + ".pcm"
            if not os.path.exists(pcm_path):
                continue
            self.add_pcm(f"slot-{slot:03d}", open(pcm_path, "rb").read(), int(md.get("samplerate", 46875) or 46875), int(md.get("channels", 1) or 1),
                         md.get("name"), slot, {"kind": "device-backup", "path": pcm_path, "backup": os.path.basename(backup_dir)}, md)
            count += 1
        self.meta["backup"] = backup_dir
        refreshed = self.reanalyze_local(exclude_prefix="slot-", only_without_backup=True)
        self.save()
        return {"indexed": count, "backup": backup_dir, "records": len(self.records), "reanalyzed": refreshed}

    def reanalyze_local(self, exclude_prefix: str | None = None, only_without_backup: bool = False) -> int:
        """Recompute features and labels for records whose audio is on this Mac (imports, cached device reads, uploads)."""
        import soundfile as sf

        count = 0
        for rid, rec in list(self.records.items()):
            src = rec.get("source") or {}
            if only_without_backup and src.get("kind") == "device-backup":
                continue
            path = src.get("path")
            if not path or not os.path.exists(path):
                continue
            if path.endswith(".pcm"):
                pcm = open(path, "rb").read()
                sr, ch = int(rec.get("samplerate", 46875)), int(rec.get("channels", 1))
            else:
                x, sr = sf.read(path, dtype="float32", always_2d=True)
                ch = x.shape[1]
                pcm = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
            self.add_pcm(rid, pcm, sr, ch, rec.get("name"), rec.get("slot"), src, (rec.get("device") or None) and {k.replace("sound.", "sound."): v for k, v in rec["device"].items()},
                         rec.get("user_tags"), description=rec.get("description"),
                         category=None if rec.get("label_source") in (None, "name", "guessed") else rec.get("category"), label_source=rec.get("label_source"))
            count += 1
        return count

    def import_wav(self, path: str, tags: list[str] | None = None, origin: str | None = None, license_note: str | None = None,
                   name: str | None = None) -> dict[str, Any]:
        """Copy a WAV into the library and index it (not loaded on the device until load_sound)."""
        import soundfile as sf

        path = os.path.expanduser(path)
        data = open(path, "rb").read()
        rid = "wav-" + hashlib.sha1(data).hexdigest()[:10]
        dest_dir = C.folder("library", "wav")
        dest = os.path.join(dest_dir, f"{rid}-{re.sub(r'[^A-Za-z0-9_.-]', '_', os.path.basename(path))}")
        if not os.path.exists(dest):
            shutil.copy(path, dest)
        x, sr = sf.read(dest, dtype="float32", always_2d=True)
        channels = x.shape[1]
        pcm = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
        rec = self.add_pcm(rid, pcm, int(sr), channels, name or os.path.splitext(os.path.basename(path))[0][:20], None,
                           {"kind": "import", "path": dest, "original": path, "origin": origin, "license": license_note}, None, tags)
        self.save()
        return rec

    def import_audio(self, x: np.ndarray, sr: int, name: str, source: dict[str, Any], tags: list[str] | None = None, save: bool = True,
                     description: str | None = None, category: str | None = None, label_source: str | None = None) -> dict[str, Any]:
        """Index audio held in memory (frames x channels, float32): written as a 16-bit WAV under library/wav, named by
        its content hash, so the same cut twice is one record. `description` is free text kept on the record and searched
        by words; a given `category` is stored with `label_source` instead of being guessed."""
        import soundfile as sf

        x = np.clip(np.asarray(x, dtype=np.float32).reshape(len(x), -1), -1.0, 1.0)
        pcm = (x * 32767).astype("<i2").tobytes()
        rid = "wav-" + hashlib.sha1(pcm + f"|{sr}|{x.shape[1]}".encode()).hexdigest()[:10]
        dest = os.path.join(C.folder("library", "wav"), f"{rid}-{re.sub(r'[^A-Za-z0-9_.-]', '_', name)[:40]}.wav")
        if not os.path.exists(dest):
            sf.write(dest, x, int(sr), subtype="PCM_16")
        rec = self.add_pcm(rid, pcm, int(sr), int(x.shape[1]), name[:20], None, {"kind": "import", "path": dest, **source}, None, tags,
                           description=description, category=category, label_source=label_source)
        if save:
            self.save()
        return rec

    def forget(self, key: str | int, delete_file: bool = False) -> dict[str, Any]:
        """Drop a library record that is not on the device (an import or an extracted sound); with delete_file the WAV
        under library/wav goes too. Records of device slots are left to delete_sound."""
        rec = self.get(key)
        if rec is None:
            raise KeyError(f"no library record {key!r}")
        if rec.get("slot") is not None:
            raise ValueError(f"{rec['id']} is device slot {rec['slot']}: delete_sound removes it from the device and the library together")
        path = (rec.get("source") or {}).get("path")
        removed = False
        if delete_file and path and os.path.isfile(path) and os.path.realpath(path).startswith(os.path.realpath(C.folder("library")) + os.sep):
            os.remove(path)
            removed = True
        self.records.pop(rec["id"], None)
        self.save()
        return {"forgotten": rec["id"], "name": rec.get("name"), "file_deleted": removed, "records": len(self.records)}

    def extract_sounds(self, path: str, mode: ExtractMode = "hits", max_sounds: int = 12, prefix: str | None = None, tags: list[str] | None = None,
                       origin: str | None = None, max_seconds: float | None = None, normalize_dbfs: float = -1.0,
                       centroid_min_hz: float | None = None, centroid_max_hz: float | None = None, description: str | None = None,
                       category: str | None = None, label_source: str | None = None, name_base: str | None = None,
                       alike_kept: int = 1) -> dict[str, Any]:
        """Cut a longer recording into single sounds and index each one: "hits" are transient one-shots (from an onset to
        the next one or to where the sound has fallen 36 dB, at most max_seconds, default 2 s), "notes" are held pitched
        segments (level above -40 dBFS for at least 0.3 s, at most 4 s), "phrases" silence-delimited passages (at most
        8 s), "events" sounds that follow one another without silence, such as struck chords that ring (from each onset to
        the next one or to where the level has fallen 36 dB, 0.25 s to max_seconds, default 6 s), "windows" stretches of
        continuous material (max_seconds long, default 4 s, never overlapping, chosen to differ most in level and
        brightness). Up to max_sounds are kept, in the order of the piece. Hits and events are chosen for wholeness first
        (one that decayed on its own before one cut off by the next onset, and of those the ones with the most room) and
        then to span the lengths, brightnesses, pitches and places the piece holds; those more than 30 dB under its
        loudest are dropped. Notes and phrases are ranked by level. Of hits, notes and phrases that are alike (length and
        brightness within 15%, and not confidently pitched half a semitone or more apart) only the first `alike_kept`
        are kept, and `left_out_alike` counts the others met on the way; events and windows may be alike. A centroid band
        (Hz, measured on the first 100 ms, for windows on all of it) keeps only hits of a certain brightness, so shouts can be told from thumps.
        Each cut gets 2 ms fades (10 ms at the end of events and windows, which still sound there), peak normalisation and a name "<prefix> <mode><n>" (prefix defaults to the file's
        stem), or "<name_base> <n>" when name_base is given. `description`, `category` and `label_source` go onto every
        record as in import_audio. The piece itself is not indexed. Returns the records and what was found; for hits and
        events each of the `cuts` says what ended it (`ended_by`: "decay", "next_onset", "limit" or "piece_end") and the
        seconds from its onset to the next one (`room_s`, for the last one to the end of the piece), and
        `ended_by_next_onset` and `kept_ended_by_next_onset` count the candidates and the kept ones cut off that way."""
        import soundfile as sf

        from . import analysis as an

        path = os.path.expanduser(path)
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        m = x.mean(axis=1).astype(np.float64)
        limit_s = max_seconds or {"hits": 2.0, "notes": 4.0, "phrases": 8.0, "events": 6.0, "windows": 4.0}[mode]
        label = prefix or os.path.splitext(os.path.basename(path))[0][:12]
        cands: list[tuple[int, int]] = []
        ends: list[tuple[str, int]] = []         # when the mode has onsets, for each candidate: what ended the cut and the room after its onset
        if mode in ("hits", "events"):
            spans = (_hit_spans if mode == "hits" else _event_spans)(m, int(sr), limit_s)
            cands, ends = [s[:2] for s in spans], [s[2:] for s in spans]
        elif mode == "windows":
            cands = _window_spans(len(m), int(sr), limit_s)
        else:
            min_s = 0.3 if mode == "notes" else 0.5
            win, lev = an.frame_levels_db(m, sr, 10.0)
            loud = lev > (-40.0 if mode == "notes" else -45.0)
            i = 0
            while i < len(loud):
                if loud[i]:
                    j = i
                    while j < len(loud) and loud[j]:
                        j += 1
                    if (j - i) * win / sr >= min_s:
                        cands.append((i * win, min(j * win, i * win + int(limit_s * sr))))
                    i = j
                else:
                    i += 1
        scored = []
        for a, b in cands:
            seg = m[a:b]
            head = seg if mode == "windows" else seg[: max(64, int(0.1 * sr))]
            spec = np.abs(np.fft.rfft(head * np.hanning(len(head)))) ** 2
            cen = float((np.fft.rfftfreq(len(head), 1 / sr) * spec).sum() / (spec.sum() + 1e-18))
            scored.append({"start": a, "end": b, "peak_db": an.peak_db(seg), "rms_db": an.rms_db(seg), "seconds": (b - a) / sr, "centroid_hz": cen})
        for c, (ended_by, room) in zip(scored, ends):
            c.update(ended_by=ended_by, room_s=room / sr)
        scored.sort(key=lambda c: -(c["rms_db"] + 2.0 * math.log10(c["seconds"] + 0.1)))
        if mode == "windows":
            scored = _most_different_first([c for c in scored if c["rms_db"] > -50.0])
        if mode in ("hits", "events"):
            floor = max((c["peak_db"] for c in scored), default=0.0) - 30.0       # against the piece's own loudest sound
        else:
            floor = -math.inf if mode == "windows" else -30.0
        usable = [c for c in scored if c["peak_db"] >= floor and (centroid_min_hz is None or c["centroid_hz"] >= centroid_min_hz)
                  and (centroid_max_hz is None or c["centroid_hz"] <= centroid_max_hz)]
        if mode in ("hits", "events"):
            kept, left_out = _whole_then_varied(usable, m, int(sr), max_sounds, alike_kept if mode == "hits" else None)
        else:
            kept, left_out = [], 0
            for c in usable:
                if mode != "windows" and sum(_alike(c, k, m, int(sr)) for k in kept) >= alike_kept:
                    left_out += 1
                    continue
                kept.append(c)
                if len(kept) >= max_sounds:
                    break
        kept.sort(key=lambda c: c["start"])
        f = max(1, int(sr * 0.002))
        ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)
        tail = np.linspace(1.0, 0.0, max(1, int(sr * 0.01)), dtype=np.float32) if mode in ("events", "windows") else ramp[::-1]
        records = []
        for n, c in enumerate(kept, 1):
            seg = np.array(x[c["start"]: c["end"]], dtype=np.float32, copy=True)
            peak = float(np.max(np.abs(seg))) if len(seg) else 0.0
            if peak > 0:
                seg *= 10 ** (normalize_dbfs / 20.0) / peak
            seg[:f] *= ramp[:, None]
            seg[-len(tail):] *= tail[:, None]
            name = f"{name_base} {n}" if name_base else f"{label} {mode[:-1]}{n}"
            rec = self.import_audio(seg, int(sr), name, {"original": path, "origin": origin, "extracted": {"mode": mode, "start_s": round(c["start"] / sr, 3), "seconds": round(c["seconds"], 3)}},
                                    tags=list(tags or []) + ["extracted"], save=False, description=description, category=category, label_source=label_source)
            records.append(rec)
        self.save()
        cuts = [{"start_s": round(c["start"] / sr, 3), "seconds": round(c["seconds"], 3), "peak_dbfs": round(c["peak_db"], 1), "centroid_hz": round(c["centroid_hz"]),
                 **({"ended_by": c["ended_by"], "room_s": round(c["room_s"], 3)} if "room_s" in c else {})} for c in kept]
        found = {"source": path, "mode": mode, "candidates": len(scored), "kept": len(records), "left_out_alike": left_out, "records": records, "cuts": cuts}
        if mode in ("hits", "events"):
            found["ended_by_next_onset"], found["kept_ended_by_next_onset"] = (sum(c["ended_by"] == "next_onset" for c in some) for some in (scored, kept))
        return found

    def note_upload(self, slot: int, pcm: bytes, samplerate: int, channels: int, name: str, source_path: str | None,
                    source_record: dict[str, Any] | None = None) -> dict[str, Any]:
        """Index what was just written to a device slot. With `source_record`, the library record the audio came from, the
        slot's record keeps its description, category and label_source, tags and origin."""
        src = source_record or {}
        source = {"kind": "upload", "path": self._cache_pcm(slot, pcm), "wav": source_path, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        if source_record is not None:
            self.records.pop(f"slot-{slot:03d}", None)       # the tags of the sound that was in the slot before do not carry over
            source["origin"] = (src.get("source") or {}).get("origin")
            source["record"] = src.get("id")
        rec = self.add_pcm(f"slot-{slot:03d}", pcm, samplerate, channels, name, slot, source, user_tags=src.get("user_tags"),
                           description=src.get("description"), category=src.get("category"), label_source=src.get("label_source"))
        self.save()
        return rec

    def _cache_pcm(self, slot: int, pcm: bytes) -> str:
        path = os.path.join(C.folder("library", "pcm"), f"slot-{slot:03d}.pcm")
        with open(path, "wb") as f:
            f.write(pcm)
        return path

    def sync_with_device(self, ep, stage=None) -> dict[str, Any]:
        """Index every device slot missing from the library (read from the device) and forget slots that are gone."""
        nodes = ep.list_sounds()
        present = {int(n["id"]) for n in nodes}
        indexed = {r["slot"] for r in self.records.values() if r.get("slot") is not None}
        added = []
        for slot in sorted(present - indexed):
            if stage:
                stage(f"indexing slot {slot}")
            self._read_slot(ep, slot, ep.client.get_sample_metadata(slot))
            added.append(slot)
        gone = sorted(indexed - present)
        for slot in gone:
            self.records.pop(f"slot-{slot:03d}", None)
        self.save()
        return {"added": added, "forgotten": gone, "on_device": len(present), "records": len(self.records)}

    def _read_slot(self, ep, slot: int, md: dict[str, Any]) -> dict[str, Any]:
        """Read a device slot, keep its audio on this computer and index it."""
        pcm, _open = ep.client.read_sound(slot)
        return self.add_pcm(f"slot-{slot:03d}", pcm, int(md.get("samplerate", 46875) or 46875), int(md.get("channels", 1) or 1), md.get("name"), slot,
                            {"kind": "device", "path": self._cache_pcm(slot, pcm), "time": time.strftime("%Y-%m-%d %H:%M:%S")}, md)

    def keep_slot(self, ep, slot: int) -> dict[str, Any]:
        """Before a device slot is replaced or deleted: see to it that its sound is in the library as a record that is not on the
        device. The slot is read unless its record has the audio already, with the length and the checksum the device reports.
        A sound that came from a library record and is unchanged is that record; any other gets one of its own, with its WAV
        under library/wav and all that was known about it. Returns that record's id, name and file, and the slot's rate and
        channels."""
        size, md = ep.client.stat(slot)["byteSize"], ep.client.get_sample_metadata(slot)

        def audio(rec: dict[str, Any] | None) -> bytes | None:
            path = ((rec or {}).get("source") or {}).get("path")
            if not path or not os.path.exists(path):
                return None
            with open(path, "rb") as f:
                pcm = f.read()
            return pcm if len(pcm) == size and md.get("crc", zlib.crc32(pcm)) == zlib.crc32(pcm) else None

        rec = self.get(slot)
        pcm = audio(rec)
        if pcm is None:
            self.records.pop(f"slot-{slot:03d}", None)          # it is about another sound: its tags do not carry over
            rec = self._read_slot(ep, slot, md)
            pcm = open(rec["source"]["path"], "rb").read()
            if len(pcm) != size:
                raise RuntimeError(f"the slot has {size} bytes, but {len(pcm)} were read")
        rate, channels = int(rec["samplerate"]), int(rec["channels"])
        kept = self.records.get(rec["source"].get("record") or "")
        if kept is None or not os.path.exists((kept.get("source") or {}).get("path") or ""):
            kept = self._off_device(rec, pcm, rate, channels)
        kept["user_tags"] = sorted({*kept.get("user_tags", []), *rec.get("user_tags", [])})
        self.save()
        return {"id": kept["id"], "name": kept.get("name"), "path": kept["source"]["path"], "samplerate": rate, "channels": channels}

    def _off_device(self, rec: dict[str, Any], pcm: bytes, rate: int, channels: int) -> dict[str, Any]:
        """A record that is not on the device with the sound of a slot's record, its audio sample for sample in a 16-bit WAV."""
        import soundfile as sf

        rid = "wav-" + hashlib.sha1(pcm + f"|{rate}|{channels}".encode()).hexdigest()[:10]
        same = self.records.get(rid)
        if same is not None and os.path.exists(same["source"]["path"]):
            return same
        path = os.path.join(C.folder("library", "wav"), f"{rid}-{re.sub(r'[^A-Za-z0-9_.-]', '_', rec.get('name') or rec['id'])[:40]}.wav")
        sf.write(path, np.frombuffer(pcm, dtype="<i2").reshape(-1, channels), rate, subtype="PCM_16")
        source = {"kind": "import", "path": path, "origin": rec["source"].get("origin"), "from_slot": rec["slot"], "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        return self.add_pcm(rid, pcm, rate, channels, rec.get("name"), None, source, rec.get("device"), rec.get("user_tags"), rec.get("description"),
                            rec.get("category"), rec.get("label_source"))

    def forget_slot(self, slot: int) -> None:
        """Drop the record of a slot that was deleted, and the copy of its audio that belongs to the slot; keep_slot has made a
        record of the sound before."""
        self.records.pop(f"slot-{slot:03d}", None)
        self.save()
        path = os.path.join(C.HOME, "library", "pcm", f"slot-{slot:03d}.pcm")
        if os.path.exists(path):
            os.remove(path)

    # -- querying ---------------------------------------------------------------
    def get(self, key: str | int) -> dict[str, Any] | None:
        if isinstance(key, int) or (isinstance(key, str) and key.isdigit()):
            return self.records.get(f"slot-{int(key):03d}")
        return self.records.get(key)

    def tag(self, key: str | int, add: list[str] | None = None, remove: list[str] | None = None) -> dict[str, Any]:
        rec = self.get(key)
        if rec is None:
            raise KeyError(f"no library record {key!r}")
        tags = set(rec.get("user_tags", []))
        tags |= {t.strip().lower() for t in (add or []) if t.strip()}
        tags -= {t.strip().lower() for t in (remove or [])}
        rec["user_tags"] = sorted(tags)
        self.save()
        return rec

    def labels(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        examples: dict[str, list[str]] = {}
        for rec in self.records.values():
            for lab in rec.get("labels", []) + rec.get("user_tags", []):
                counts[lab] = counts.get(lab, 0) + 1
                if len(examples.setdefault(lab, [])) < 3 and rec.get("name"):
                    examples[lab].append(rec["name"])
        return {"labels": {k: {"count": counts[k], "examples": examples[k]} for k in sorted(counts, key=lambda k: -counts[k])},
                "categories": list(CATEGORIES), "descriptors": list(DESCRIPTORS)}

    @staticmethod
    def matches(rec: dict[str, Any], labels: list[str] | None = None, exclude: list[str] | None = None,
                min_seconds: float | None = None, max_seconds: float | None = None, pitched: bool | None = None,
                bank: str | None = None, on_device: bool | None = None, pitch_class: str | None = None) -> bool:
        """The filters of `search` (labels, length, pitch, bank, loaded on the device) applied to one record, so a
        semantic ranking can use the same ones."""
        f = rec.get("features", {})
        labs = set(rec.get("labels", [])) | set(rec.get("user_tags", []))
        want = {l.lower() for l in (labels or [])}
        avoid = {l.lower() for l in (exclude or [])}
        if want and not want <= labs:
            return False
        if avoid & labs:
            return False
        if bank and rec.get("bank") != bank:
            return False
        if on_device is not None and (rec.get("slot") is not None) != on_device:
            return False
        if min_seconds is not None and f.get("seconds", 0) < min_seconds:
            return False
        if max_seconds is not None and f.get("seconds", 0) > max_seconds:
            return False
        if pitched is not None and (f.get("pitch_confidence", 0) > 0.5) != pitched:
            return False
        if pitch_class and f.get("pitch_class") != pitch_class:
            return False
        return True

    def search(self, query: str | None = None, labels: list[str] | None = None, exclude: list[str] | None = None,
               min_seconds: float | None = None, max_seconds: float | None = None, pitched: bool | None = None,
               bank: str | None = None, on_device: bool | None = None, pitch_class: str | None = None, limit: int = 25) -> list[dict[str, Any]]:
        words = [w for w in re.split(r"[\s,]+", (query or "").lower()) if w]
        rows = []
        for rec in self.records.values():
            if not self.matches(rec, labels, exclude, min_seconds, max_seconds, pitched, bank, on_device, pitch_class):
                continue
            labs = set(rec.get("labels", [])) | set(rec.get("user_tags", []))
            score = 0.0
            text = f"{rec.get('name') or ''} {rec.get('auto_name') or ''} {rec.get('character') or ''} {' '.join(labs)} {rec.get('description') or ''}".lower()
            for w in words:
                if w in text:
                    score += 2.0 if w in (rec.get("name") or "").lower() else 1.0
            if words and score == 0:
                continue
            rows.append((score, rec))
        rows.sort(key=lambda r: (-r[0], r[1].get("slot") or 9999, r[1].get("name") or ""))
        return [self.row(rec) for _s, rec in rows[:limit]]

    @staticmethod
    def row(rec: dict[str, Any]) -> dict[str, Any]:
        f = rec.get("features", {})
        described = {"description": rec["description"][:80]} if rec.get("description") else {}
        return {"id": rec["id"], "slot": rec.get("slot"), "name": rec.get("name"), "auto_name": rec.get("auto_name"), "character": rec.get("character"),
                "category": rec.get("category"), "label_source": rec.get("label_source"),
                "labels": [l for l in rec.get("labels", []) if l != rec.get("category")], "tags": rec.get("user_tags", []),
                "seconds": f.get("seconds"), "stereo": f.get("stereo"), "samplerate": rec.get("samplerate"),
                "pitch": (f"{f.get('pitch_class')}{'' if f.get('midi_note') is None else int(round(f['midi_note'])) // 12 - 1} ({f.get('f0_hz')} Hz)" if f.get("pitch_confidence", 0) > 0.5 else None),
                "root_note_device": (rec.get("device") or {}).get("sound.rootnote"), "attack_ms": f.get("attack_ms"), "decay_ms": f.get("decay_ms"),
                "centroid_hz": f.get("centroid_hz"), **described}

    def status(self) -> dict[str, Any]:
        on_dev = sum(1 for r in self.records.values() if r.get("slot") is not None)
        return {"records": len(self.records), "on_device": on_dev, "imports_not_loaded": len(self.records) - on_dev, "index": self.path,
                "backup": self.meta.get("backup"), "saved": self.meta.get("saved"),
                "guessed_labels": sum(1 for r in self.records.values() if r.get("label_source") == "guessed")}
