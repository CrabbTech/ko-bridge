"""From words to library sounds: describe a sound, have Lyria 4 make a piece of it, cut the piece, file the cuts.

`generate_sounds` sends one paid request (gemini_producer.request_lyria: the daily limit is checked before it, the spend
recorded after it), keeps the whole piece as a WAV under library/wav, measures it, cuts it by `kind` and indexes every cut
as a library record. Nothing here reaches the device: load_sound, assign_pads and chop_sample take it from the library.
"""
from __future__ import annotations

import re
import threading
import unicodedata
from typing import Any, Literal, get_args
from uuid import uuid4

import numpy as np
import soundfile as sf

from . import analysis as an
from . import config as C
from . import gemini_producer as GP
from . import library as L
from . import loops

SoundKind = Literal["notes", "phrases", "hits", "loop", "texture"]
OPENING = "Not a song: "
# What the prompt asks for, by kind. {bars} and {bpm} are filled in for "loop". "hits" asks for a performance on purpose:
# requests for isolated single strokes, one after another, were refused as recitation (2026-12-24).
SENTENCES = {
    "notes": "One sound at a time: each is sounded once and left to ring, then comes about a second of silence before the next. Nothing else is playing.",
    "phrases": "Short separate phrases, each followed by about a second of silence. Nothing else is playing.",
    "hits": "A sparse solo performance with clear space between the strokes and nothing else playing.",
    "loop": "A steady pattern of {bars} bars at {bpm} BPM in 4/4 that repeats and starts on the downbeat.",
    "texture": "A continuous, slowly evolving texture with no beat.",
}
KEY_SENTENCE = "In {key}."
TEMPO_SENTENCE = "Tempo {bpm} BPM."
INSTRUMENTAL_SENTENCE = "Instrumental only, no vocals."
LENGTH_SENTENCE = "About {seconds} seconds."

ALIKE_KEPT = {"notes": 2, "phrases": 2, "hits": 3}   # takes of the same sound worth having; textures are not compared
LOOPS_SAVED = 3
CATEGORY = {"notes": "note", "phrases": "phrase", "hits": "hit", "texture": "texture"}
MAX_SOUNDS = 24                # keeps the result small enough for a chat
NAME_LIMIT = 16                # the device rejects longer names
QUIET_DB = -40.0
GAP_MS = 300.0
SECONDS_PER_GAP = 6.0          # "notes" cuts on silence when the piece has a gap at least this often, else on onsets
TEMPO_TOLERANCE = 0.03
MIN_TEMPO_CONFIDENCE = 0.1
MIN_PITCH_CONFIDENCE = 0.75
_INDEXING = threading.Lock()   # the library index is read, extended and written whole: two generations ending together must take turns

GUIDE = f"""Sampling with words: any sound you can describe, made, cut and filed, ready for a pad.

What it is for. The K.O. II is a sampler, so its instruments are whatever is sampled into it. generate_sounds takes a
description ("a felt piano chord, close and dusty", "a low male voice humming one note"), has Google's Lyria 4 make a
piece of it, cuts separate sounds out of the piece, measures them and files them in the library. Use it when the library
has nothing that fits: search_sounds first, it is free. Nothing reaches the device until you load it.

The five kinds, and when to use each:
- notes: single sustained sounds one after another: a chord stab, a sung note, a bell. For a pad you will play as a melody.
- phrases: short separate phrases: an ad-lib, a riff, a sung line. For one-shot vocals and answers.
- hits: percussive material, asked for as a sparse solo performance. For drums and percussion.
- loop: a steady pattern at a tempo. The best bar-aligned windows are saved as WAVs for
  chop_sample; they are not library records.
- texture: continuous material with no beat: rain, tape hiss, a drone. Cut into windows that differ from each other.

From an idea to a pad:
1. search_sounds(query=...): is it there already?
2. generate_sounds(brief="...", kind="notes", name="felt"): describe the source, how it is played, the room and the
   recording, not a song. bpm, key and seconds are requests. vocals=True lets it sing. verbatim=True sends your text alone.
3. It runs as a job of about 30 s: job_status(job_id) until it is done.
4. Read `measured` and `asked_vs_measured`, then the `sounds`: length, pitch, level, where each one starts in the piece.
5. describe_library_sound(id) for the measurements of one cut, find_similar_sounds(id) for its neighbours. forget_sound(id)
   drops a bad cut; extract_sounds(piece path, mode=...) cuts the same piece another way without paying again.
6. load_sound(id) puts one in a free slot of the device; assign_pads(project, pads) places that slot on a pad.
7. play_notes to hear it on the instrument; write_pattern to use it. For a loop: chop_sample(wav_path=<a path in loops>).

What it costs. About ${GP.LYRIA_PRICE_USD:.2f} for each request, whatever comes back. Every result says cost_usd and spend_today_usd. A daily limit
stops the next request before it is sent; only the human can raise it, in config.json. One good brief beats five vague ones.

What gets refused. Google refuses prompts that come too close to existing recordings (code "recitation"), and has refused
requests for isolated single drum strokes one by one. Ask for a sparse solo performance instead and let kind="hits" cut
it. Leave out names of artists, songs and well-known breaks. According to Google a refusal is not billed.

What to believe. The model's description of its piece (`model_description_claim`) is a claim: it has said "a second of
silence after each chord" about chords that ran into each other. The measurements are the evidence, and
asked_vs_measured says where they contradict the request. Length is the model's choice: 38 to 89 s came back.
Neither knows whether a sound is good. The human's ears outrank both: play it to them and ask."""


def build_prompt(brief: str, kind: SoundKind, bpm: float | None = None, bars: int | None = None, key: str | None = None,
                 seconds: float | None = None, vocals: bool = False, verbatim: bool = False) -> str:
    """The text sent to the model: the brief framed by the sentences above, or the brief alone when verbatim."""
    if verbatim:
        return brief
    brief = brief.strip()
    parts = [OPENING + brief + ("" if brief[-1:] in ".!?" else "."), SENTENCES[kind].format(bars=bars, bpm=f"{bpm or 0:g}")]
    if key:
        parts.append(KEY_SENTENCE.format(key=key.strip().rstrip(".")))
    if bpm and kind != "loop":
        parts.append(TEMPO_SENTENCE.format(bpm=f"{bpm:g}"))
    if not vocals:
        parts.append(INSTRUMENTAL_SENTENCE)
    if seconds:
        parts.append(LENGTH_SENTENCE.format(seconds=f"{seconds:g}"))
    return " ".join(parts)


def _name_base(text: str, fallback: str) -> str:
    """The first whole words of `text` in plain ASCII, short enough that a number up to MAX_SOUNDS still fits in NAME_LIMIT."""
    room = NAME_LIMIT - 1 - len(str(MAX_SOUNDS))
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    words = re.findall(r"[A-Za-z0-9#'&-]+", ascii_text)
    while len(words) > 1 and words[0].lower() in ("a", "an", "the", "one", "some"):
        words = words[1:]
    out = (words or [fallback])[0][:room]
    for w in words[1:]:
        if len(out) + 1 + len(w) > room:
            break
        out += " " + w
    return out


_KEY = re.compile(r"\s*([A-Ga-g])(#|b|♯|♭|[ -](?i:sharp|flat))?\s*(m(?!\w)|(?i:minor|min|major|maj)(?!\w))?(?![\w#])")


def _parse_key(key: str | None) -> tuple[int, str | None] | None:
    """(pitch class, "major" / "minor" / None) of a key written as "E minor", "Bbm" or "F# major"; None when it cannot be read."""
    m = _KEY.match(key or "")
    if not m:
        return None
    accidental, word = (m.group(2) or "").strip(" -").lower(), (m.group(3) or "").lower()
    shift = 0 if not accidental else 1 if accidental in ("#", "♯", "sharp") else -1
    return (loops.PITCH_CLASSES.index(m.group(1).upper()) + shift) % 12, None if not word else "major" if word.startswith("maj") else "minor"


def _measure(x: np.ndarray, sr: int, kind: str, bpm: float | None) -> dict[str, Any]:
    m = an.mono(x)
    seconds = len(m) / sr
    _win, lev = an.frame_levels_db(m, sr, 10.0)
    gaps = [b - a for a, b in an.silent_spans(m, sr, threshold_db=QUIET_DB, min_ms=GAP_MS, win_ms=10.0) if a > 0 and b < seconds - 0.02]
    out: dict[str, Any] = {"seconds": round(seconds, 2), "rms_dbfs": round(an.rms_db(m), 1), "peak_dbfs": round(an.peak_db(x), 1),
                           "share_under_minus_40_dbfs": round(float(np.mean(lev < QUIET_DB)), 3) if len(lev) else None,
                           "silence_gaps": len(gaps), "median_gap_s": round(float(np.median(gaps)), 2) if gaps else None}
    if kind in ("hits", "loop"):
        tempo = loops.estimate_bpm(x, sr, hint=bpm)
        steady = tempo["confidence"] >= MIN_TEMPO_CONFIDENCE
        out.update(tempo_bpm=tempo["bpm"] if steady else None, tempo_confidence=tempo["confidence"])
    if kind != "hits":
        k = loops.estimate_key(x, sr)
        out.update(key=f"{k['tonic']} {k['mode']}" if k["tonic"] else None, key_correlation=k["correlation"], key_runner_up=k["runner_up"])
        if "note" in k:
            out["key_note"] = k["note"]
    return out


def _contradictions(measured: dict[str, Any], kind: str, candidates: int, bpm: float | None, key: str | None, seconds: float | None,
                    verbatim: bool) -> list[str]:
    """Where the measurements contradict the request. A verbatim prompt never asked for what the kind's sentence asks."""
    out = []
    gaps, quiet = measured["silence_gaps"], measured["share_under_minus_40_dbfs"] or 0.0
    if not verbatim:
        if kind in ("notes", "phrases") and gaps < candidates - 1:
            out.append(f"Silence was asked for after each sound, but {candidates} sounds have only {gaps} gaps of {GAP_MS:.0f} ms or more below "
                       f"{QUIET_DB:.0f} dBFS between them: they run into each other.")
        if kind == "hits" and quiet < 0.1:
            out.append(f"Clear space between the strokes was asked for, but only {quiet:.0%} of the piece is below {QUIET_DB:.0f} dBFS.")
        if kind == "texture" and gaps:
            out.append(f"A continuous texture was asked for, but the piece has {gaps} silence gaps of {GAP_MS:.0f} ms or more.")
    if bpm and "tempo_bpm" in measured:
        found = measured["tempo_bpm"]
        if found is None:
            out.append(f"{bpm:g} BPM was asked for, but no steady tempo was found.")
        elif abs(found - bpm) / bpm > TEMPO_TOLERANCE:
            out.append(f"{bpm:g} BPM was asked for, but the piece measures {found:g} BPM.")
    asked = _parse_key(key)
    if asked and measured.get("key"):
        tonic, mode = measured["key"].split()
        pc = loops.PITCH_CLASSES.index(tonic)
        if pc != asked[0] or asked[1] not in (None, mode):
            relative = asked[1] is not None and mode != asked[1] and pc == (asked[0] + (3 if asked[1] == "minor" else -3)) % 12
            second = _parse_key(measured["key_runner_up"]) if measured.get("key_runner_up") else None
            out.append(f"{key} was asked for, but the piece measures {measured['key']} (correlation {measured['key_correlation']})"
                       + (", the relative key, which has the same notes." if relative else
                          ", with the asked key as the second best match." if second and second[0] == asked[0] and asked[1] in (None, second[1]) else "."))
    if seconds and measured["seconds"] < seconds * 2 / 3:
        out.append(f"About {seconds:g} seconds were asked for, but the piece lasts {measured['seconds']:g}.")
    return out


def _sound_row(rec: dict[str, Any], cut: dict[str, Any]) -> dict[str, Any]:
    f = rec["features"]
    row = {"id": rec["id"], "name": rec["name"], "seconds": round(f["seconds"], 2), "start_s": round(cut["start_s"], 2), "peak_dbfs_in_piece": cut["peak_dbfs"]}
    if f.get("midi_note") is not None and f.get("pitch_confidence", 0) > MIN_PITCH_CONFIDENCE:
        row["pitch"] = f"{f['pitch_class']}{int(round(f['midi_note'])) // 12 - 1}"
    return row


def generate_sounds(brief: str, kind: SoundKind, max_sounds: int = 12, name: str | None = None, bpm: float | None = None, bars: int | None = None,
                    key: str | None = None, seconds: float | None = None, vocals: bool = False, verbatim: bool = False, client=None) -> dict[str, Any]:
    """Have Lyria 4 make a piece from `brief`, cut it by `kind` and index the cuts in the library. One paid request.

    `kind` decides the prompt's framing and the cutter: "notes" (on silence, or on onsets when the sounds ring into each
    other), "phrases", "hits", "texture" (windows), or "loop" (the best bar-aligned windows are saved beside the piece as WAVs, not records; `bpm`
    defaulting to the configured tempo and `bars` to 2). `verbatim` sends the brief alone. The piece is kept as a WAV and
    is not a record. The result says what was measured and where that contradicts the request. Raises what
    gemini_producer.request_lyria raises; after a refusal nothing is saved or indexed."""
    if kind not in get_args(SoundKind):
        raise ValueError(f"kind must be one of {', '.join(get_args(SoundKind))}, not {kind!r}")
    if not brief.strip():
        raise ValueError("the brief is empty: describe the sound")
    if not 1 <= max_sounds <= MAX_SOUNDS:
        raise ValueError(f"max_sounds must be 1 to {MAX_SOUNDS}")
    for label, value in (("bpm", bpm), ("bars", bars), ("seconds", seconds)):
        if value is not None and not value > 0:
            raise ValueError(f"{label} must be above 0")
    if kind == "loop":
        bars = int(bars or 2)
        if bpm is None and not verbatim:
            bpm = float(C.Config.load().default_bpm)
    prompt = build_prompt(brief, kind, bpm=bpm, bars=bars, key=key, seconds=seconds, vocals=vocals, verbatim=verbatim)
    piece = GP.request_lyria(prompt, client=client, purpose=f"sounds:{kind}")
    x, sr = piece["audio"], piece["samplerate"]
    path = C.file_path("library", "wav", f"{C.new_id('lyria')}-{uuid4().hex[:4]}.wav")
    sf.write(path, x, sr, subtype="PCM_16")
    try:
        found = _cut(path, x, sr, kind, brief, name, max_sounds, bpm, bars, piece)
    except Exception as e:
        raise RuntimeError(f"the piece was made and paid for and is kept at {path}, but measuring or cutting it failed: {type(e).__name__}: {e}") from e
    measured = found.pop("measured")
    return {"piece": {"path": path, "seconds": round(len(x) / sr, 2), "samplerate": sr, "channels": int(x.shape[1])},
            "model": piece["model"], "interaction_id": piece["interaction_id"], "prompt": prompt, "cost_usd": piece["cost_usd"],
            "spend_today_usd": round(C.spend_today(), 2), "model_description_claim": piece["text"][:300], "measured": measured,
            "asked_vs_measured": _contradictions(measured, kind, found.get("cut", {}).get("candidates", 0), bpm, key, seconds, verbatim), **found}


def _cut(path: str, x: np.ndarray, sr: int, kind: str, brief: str, name: str | None, max_sounds: int, bpm: float | None, bars: int | None,
         piece: dict[str, Any]) -> dict[str, Any]:
    """Measure the saved piece and cut it: `measured`, `sounds` and `next`, with `cut` (mode, candidates, kept, left_out_alike) or, for a loop, `loops`."""
    measured = _measure(x, sr, kind, bpm)
    if kind == "loop":
        tempo = measured["tempo_bpm"] or bpm
        saved = []
        for n, p in enumerate(loops.pick_loops(x, sr, tempo, bars=bars, top=LOOPS_SAVED) if tempo else [], 1):
            loop_path = f"{path.removesuffix('.wav')}-loop{n}.wav"
            sf.write(loop_path, loops.cut_loop(x, sr, p["start_s"], p["seconds"]), sr, subtype="PCM_16")
            saved.append({"path": loop_path, **{k: p[k] for k in ("start_s", "seconds", "score", "note") if k in p}})
        if not saved:
            return {"measured": measured, "loops": [], "sounds": [], "next": f"No window with a clear start was found; the whole piece is at {path}."}
        mono = ", mono=True" if saved[0]["seconds"] > 19.9 else ""        # chop_sample keeps 20 s in stereo and 40 s in mono
        return {"measured": measured, "loops": saved, "sounds": [],
                "next": f"chop_sample(wav_path=\"{saved[0]['path']}\", source_bpm={tempo:g}{mono}) slices the best window across 12 pads."}
    mode = {"notes": "notes", "phrases": "phrases", "hits": "hits", "texture": "windows"}[kind]
    if kind == "notes" and measured["silence_gaps"] < measured["seconds"] / SECONDS_PER_GAP:
        mode = "events"
    with _INDEXING:
        res = L.Library().extract_sounds(path, mode=mode, max_sounds=max_sounds, tags=["generated", kind], description=brief.strip(),
                                         category=CATEGORY[kind], label_source="brief", name_base=_name_base(name or brief, CATEGORY[kind]),
                                         alike_kept=ALIKE_KEPT.get(kind, 1),
                                         origin=f"{piece['model']}, interaction {piece['interaction_id']}, cut from {path}")
    sounds = [_sound_row(rec, cut) for rec, cut in zip(res["records"], res["cuts"])]
    then = ("describe_library_sound and find_similar_sounds compare the cuts, load_sound puts one on the device, assign_pads places it on a pad "
            "and play_notes plays it on the instrument.") if sounds else (
            f"Nothing could be cut this way; extract_sounds(wav_path=\"{path}\", mode=...) tries another mode on the same piece without paying again.")
    return {"measured": measured, "cut": {"mode": mode, "candidates": res["candidates"], "kept": res["kept"], "left_out_alike": res["left_out_alike"]}, "sounds": sounds, "next": then}
