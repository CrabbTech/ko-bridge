"""From words to library sounds: describe a sound, have Lyria 4 make a piece of it, cut the piece, file the cuts.

`generate_sounds` sends one paid request (gemini_producer.request_lyria: the daily limit is checked before it, the spend
recorded after it), keeps the whole piece as a WAV under library/wav, measures it, cuts it by `kind` and indexes every cut
as a library record. The request can also edit an earlier piece (isolate, remove, add or swap one part) or follow a clip. Nothing
here reaches the device: load_sound, assign_pads and chop_sample take it from the library.
"""
from __future__ import annotations

import os
import re
import threading
import unicodedata
from collections import Counter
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
Edit = Literal["isolate", "remove", "add", "swap"]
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
LOOP_TEMPO = " at {bpm} BPM"     # left out of the loop's sentence when a reference clip sets the tempo
LIKE_OPENING = "Using the tempo, the feel and the sound of this reference, "
# The short patterns of Google's prompt guide (ai.google.dev/gemini-api/docs/lyria-prompt-guide, read 2026-12-25). Lyria restates every
# edit in its own words before it renders, so longer sentences add nothing.
EDIT_PROMPTS = {
    "isolate": "Isolate only the {part}.",
    "remove": "Remove the {part} across the entire song while keeping everything else unchanged.",
    "add": "Add {part}.",
    "swap": "Swap the {part}.",
}
ARTICLE = re.compile(r"^(the|an?)\s+", re.I)
SWAP_FOR = re.compile(r"\s+for\s+", re.I)      # between what goes and what comes in the brief of a swap
DRUMS = re.compile(r"\b(drums?|kit|percussion|hi-?hats?|hats?|snares?|kicks?|cymbals?|toms?)\b", re.I)
CLIP_SECONDS = (3.0, 307.0)      # what Google's guide allows for a reference
WIDE_DB = -1.5                   # a piece that loses more than this in mono gets a note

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
has nothing that fits: search_sounds by words first, it is free. Nothing reaches the device until you load it.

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
4. Read `measured` and `asked_vs_measured`, then the `sounds`: length, pitch, where each one starts in the piece, its level
   when the levels differ, and `room_s`, the seconds until the next onset: a sound as long as its room was cut off by it.
5. describe_library_sound(id) for the measurements of one cut, find_similar_sounds(id) for its neighbours (a fraction of a
   cent while the cut has no vector). forget_sound(id) drops a bad cut; extract_sounds(piece path, mode=...) cuts the same
   piece another way without paying again.
6. load_sound(id) puts one in a free slot of the device; assign_pads(project, pads) places that slot on a pad.
7. play_notes to hear it on the instrument; write_pattern to use it. For a loop: chop_sample(wav_path=<a path in loops>).

Stems: one part of a piece that was already made. Every result carries an `interaction_id`: give it as from_piece, with edit
and any kind, to work on that piece again. Documented by Google: one stem for each request (isolate, remove, add or swap), pieces stay
editable for 55 days, and its filters check the finished audio as well as the prompt. The wordings sent are the short ones of Google's
prompt guide. Measured by 2026-12-25 on two pieces, a 45 s groove of drums, bass guitar and electric piano and a 90 s synthwave song
with a singer, and not judged by ear: what decides a request is what the result would contain.
- A result with chords, a melody or a voice in it was accepted every time, 8 of 8: an electric piano, a lead vocal and an arpeggio
  alone, a piece without its bass, without its vocal and without its drums, a bass added, an electric piano swapped for a vibraphone.
- Drums alone were refused every time: 13 edits in eight wordings, the example of Google's own prompt guide among them. Bass alone was
  accepted 2 times in 9, drums with bass 0 times in 1. The same words were accepted and refused. A refusal has the code "recitation",
  takes as long as a piece and costs nothing, according to Google.
- edit="isolate", brief="electric piano": that part alone, in time with the piece.
- edit="remove", brief="drums": the piece without it. This is the way to a drumless version for chopping.
- edit="add", brief="a warm cello counter-melody": the piece with one more part. When a bass was added, little arrived in the low end:
  check that the new part can be heard.
- edit="swap", brief="electric piano for a warm vibraphone": one part played by another instrument, the rest kept.
So plan on melodic stems and drumless versions, not on drum stems. Make drums as a piece of their own, with kind="hits" or "loop", and
check what came back: a piece asked for as a solo drum break on 2026-12-24 turned out to have a bass and more in it.
A stem is rendered anew, so the piece minus a stem is not the same audio as the rest. The model restates each edit in its own words
(`model_description_claim`) and has called an electric piano "clean electric guitars": read it to see what it took the part to be.
bpm, bars, key, seconds and vocals belong to new pieces and are errors with edit.
Stems can be wide: the electric piano lost 3.7 dB when summed to mono. `mono_loss_db` says it for every piece, and load_sound
with mono=False keeps the width.

References: like=<the id of a library sound that is not a device slot, a take id, or the path of a WAV or MP3> makes a new
piece that follows a clip: its tempo, feel and sound. The clip is uploaded to Google. Documented: 3 to 307 seconds, purely instrumental (a detected voice is refused), about 30 seconds of
it are listened to for style, and a piece made this way can be edited only until the clip expires at Google, after 48 hours.
Measured once, on 2026-12-24: a new piece came back at about 89 BPM for a clip at 90. Refused: a solo drum break in the
style of a groove, and the bass of an uploaded clip alone. Google documents a second way to use a clip, keeping it on its own
timeline and building around it; that is not built here. like and from_piece do not go together.

What it costs. About ${GP.LYRIA_PRICE_USD:.2f} for each request, whatever comes back. Every result says cost_usd and spend_today_usd. A daily limit
stops the next request before it is sent; only the human can raise it, in config.json. An edit is one more request at the same price.
One good brief beats five vague ones.

What gets refused. Google's filters check the prompt, an uploaded clip and the finished audio, and refuse what comes too close to
existing recordings (code "recitation"). Requests for isolated single drum strokes one by one were refused, and so was every stem of
drums alone. Ask for a sparse solo performance instead and let kind="hits" cut it. Leave out names of artists, songs and
well-known breaks. According to Google a refusal is not billed.

What to believe. The model's description of its piece (`model_description_claim`) is a claim: it has said "a second of
silence after each chord" about chords that ran into each other. The measurements are the evidence, and
asked_vs_measured says where they contradict the request. Length is the model's choice: Google documents about 45 seconds
to 5 minutes, and 38 to 90 s came back.
The key is not judged there, because `key_estimate_rough` has been wrong on pieces with a clear key: `pitches_of_cuts`, which
counts the pitch classes of the confidently pitched cuts of notes and phrases, is better evidence.
Neither knows whether a sound is good. The human's ears outrank both: play it to them and ask."""


def build_prompt(brief: str, kind: SoundKind, bpm: float | None = None, bars: int | None = None, key: str | None = None,
                 seconds: float | None = None, vocals: bool = False, verbatim: bool = False, edit: Edit | None = None, like: bool = False) -> str:
    """The text sent to the model: the brief framed by the sentences above, or the brief alone when verbatim. With `edit` the brief names or
    describes the part (for a swap, what goes and what comes) and nothing else enters; with `like` the prompt speaks of the reference clip sent beside it."""
    if verbatim:
        return brief
    brief = brief.strip()
    if edit:
        return EDIT_PROMPTS[edit].format(part=_part(brief, edit))
    sentence = SENTENCES[kind] if bpm or not like else SENTENCES[kind].replace(LOOP_TEMPO, "")
    opening = LIKE_OPENING + OPENING[0].lower() + OPENING[1:] if like else OPENING
    parts = [opening + brief + ("" if brief[-1:] in ".!?" else "."), sentence.format(bars=bars, bpm=f"{bpm or 0:g}")]
    if key:
        parts.append(KEY_SENTENCE.format(key=key.strip().rstrip(".")))
    if bpm and kind != "loop":
        parts.append(TEMPO_SENTENCE.format(bpm=f"{bpm:g}"))
    if not vocals:
        parts.append(INSTRUMENTAL_SENTENCE)
    if seconds:
        parts.append(LENGTH_SENTENCE.format(seconds=f"{seconds:g}"))
    return " ".join(parts)


def _part(brief: str, edit: Edit) -> str:
    """The brief as it stands inside an edit's sentence: no full stop, and no article before the name of an instrument."""
    part = brief.strip().rstrip(".!? ")
    return part if edit == "add" else ARTICLE.sub("", part)


def _described(brief: str, edit: Edit | None, verbatim: bool) -> tuple[str, str]:
    """The description of the cuts in the library, and what they are named after when no name is given. What is left when an
    instrument is removed is not that instrument, and a piece with a part added or swapped is more than the part."""
    if verbatim or edit not in ("remove", "add", "swap"):
        return brief.strip(), brief
    part = _part(brief, edit)
    if edit == "swap":
        return f"a piece with one part swapped: {part}", ARTICLE.sub("", SWAP_FOR.split(part, maxsplit=1)[1])
    return (f"what is left of a piece without its {part}", f"no {part}") if edit == "remove" else (f"a piece with a part added: {part}", part)


def _check_clip(path: str) -> str:
    """The path of a reference clip that Google takes, or an error before anything is spent."""
    path = os.path.expanduser(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no such reference clip: {path}")
    if os.path.splitext(path)[1].lower() not in (".wav", ".mp3"):
        raise ValueError(f"a reference clip must be a WAV or MP3 file, not {os.path.basename(path)!r}")
    try:
        info = sf.info(path)
    except sf.LibsndfileError as e:
        raise ValueError(f"the reference clip {os.path.basename(path)!r} cannot be read as audio: {e}") from e
    low, high = CLIP_SECONDS
    seconds = info.frames / info.samplerate
    if not low <= seconds <= high:
        raise ValueError(f"a reference clip must last {low:g} to {high:g} seconds, and {os.path.basename(path)!r} lasts {seconds:.1f}")
    return path


def _mono_loss(x: np.ndarray) -> dict[str, Any]:
    """How much level the piece loses when its channels are summed to mono, with a note when that is a lot."""
    loss = round(an.rms_db(an.mono(x)) - an.rms_db(x), 1) + 0.0
    note = {"note": f"Summed to mono this piece loses {-loss:g} dB: loading its sounds with mono=False keeps their width and level."} if loss < WIDE_DB else {}
    return {"mono_loss_db": loss, **note}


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
        out.update(key_estimate_rough=f"{k['tonic']} {k['mode']}" if k["tonic"] else None, key_correlation=k["correlation"], key_runner_up=k["runner_up"])
        if "note" in k:
            out["key_note"] = k["note"]
    return out


def _contradictions(measured: dict[str, Any], kind: str, candidates: int, bpm: float | None, seconds: float | None, own_words: bool) -> list[str]:
    """Where the measurements contradict the request. A verbatim prompt or an edit never asked for what the kind's sentence asks.
    The key is left out: its estimate is too often wrong to contradict anyone."""
    out = []
    gaps, quiet = measured["silence_gaps"], measured["share_under_minus_40_dbfs"] or 0.0
    if not own_words:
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
    if seconds and measured["seconds"] < seconds * 2 / 3:
        out.append(f"About {seconds:g} seconds were asked for, but the piece lasts {measured['seconds']:g}.")
    return out


def _pitch_class(rec: dict[str, Any]) -> str | None:
    """The pitch class of a cut that is confidently pitched."""
    f = rec["features"]
    return f["pitch_class"] if f.get("midi_note") is not None and f.get("pitch_confidence", 0) > MIN_PITCH_CONFIDENCE else None


def _sound_row(rec: dict[str, Any], cut: dict[str, Any], with_level: bool) -> dict[str, Any]:
    f = rec["features"]
    row = {"id": rec["id"], "name": rec["name"], "seconds": round(f["seconds"], 2), "start_s": round(cut["start_s"], 2)}
    if "room_s" in cut:
        row["room_s"] = round(cut["room_s"], 2)
    if with_level:
        row["peak_dbfs_in_piece"] = cut["peak_dbfs"]
    if _pitch_class(rec):
        row["pitch"] = f"{f['pitch_class']}{int(round(f['midi_note'])) // 12 - 1}"
    return row


def generate_sounds(brief: str, kind: SoundKind, max_sounds: int = 12, name: str | None = None, bpm: float | None = None, bars: int | None = None,
                    key: str | None = None, seconds: float | None = None, vocals: bool = False, verbatim: bool = False, from_piece: str | None = None,
                    edit: Edit | None = None, like: str | None = None, client=None) -> dict[str, Any]:
    """Have Lyria 4 make a piece from `brief`, cut it by `kind` and index the cuts in the library. One paid request.

    `kind` decides the prompt's framing and the cutter: "notes" (on silence, or on onsets when the sounds ring into each
    other), "phrases", "hits", "texture" (windows), or "loop" (the best bar-aligned windows are saved beside the piece as WAVs, not records; `bpm`
    defaulting to the configured tempo and `bars` to 2). `verbatim` sends the brief alone. The piece is kept as a WAV and
    is not a record. The result says what was measured and where that contradicts the request.

    `from_piece` (the interaction_id of an earlier result) with `edit` works on that piece: `brief` names the instrument to isolate or
    remove, describes the part to add, or for a swap names what goes and what comes, joined by "for"; `kind` only
    chooses the cutter. `like`, the path of a WAV or MP3, is uploaded as a reference for a new piece; for kind "loop" the clip then sets
    the tempo unless `bpm` does. Raises what gemini_producer.request_lyria raises; after a refusal nothing is saved or indexed."""
    if kind not in get_args(SoundKind):
        raise ValueError(f"kind must be one of {', '.join(get_args(SoundKind))}, not {kind!r}")
    if not brief.strip():
        raise ValueError("the brief is empty: describe the sound")
    if not 1 <= max_sounds <= MAX_SOUNDS:
        raise ValueError(f"max_sounds must be 1 to {MAX_SOUNDS}")
    for label, value in (("bpm", bpm), ("bars", bars), ("seconds", seconds)):
        if value is not None and not value > 0:
            raise ValueError(f"{label} must be above 0")
    if edit and edit not in get_args(Edit):
        raise ValueError(f"edit must be one of {', '.join(get_args(Edit))}, not {edit!r}")
    if from_piece and like:
        raise ValueError("like and from_piece cannot be combined: a request either edits an earlier piece or follows a reference clip")
    if bool(from_piece) != bool(edit):
        raise ValueError("from_piece (the interaction_id of an earlier result) and edit (isolate, remove, add or swap) go together: give both or neither")
    if edit:
        given = [label for label, value in (("bpm", bpm), ("bars", bars), ("key", key), ("seconds", seconds), ("vocals", vocals)) if value]
        if given:
            raise ValueError(f"{', '.join(given)} cannot be given with edit: an edit keeps the timeline of the piece, and only brief says what changes")
        if edit == "isolate" and not verbatim and DRUMS.search(brief):
            raise ValueError("not sent: Google has refused every request that would leave only the drums of a piece: 13 edits in eight wordings by 2026-12-25, "
                             "the example of its own prompt guide among them. Generate drums as a new piece instead, with kind=\"hits\" or kind=\"loop\" and without "
                             "from_piece, or take the drums out with edit=\"remove\" to get the piece without them; verbatim=True sends your own wording anyway.")
        if edit == "swap" and not verbatim and not SWAP_FOR.search(_part(brief, edit)):
            raise ValueError('with edit="swap" the brief says what goes and what comes, joined by "for": "electric piano for a warm vibraphone"')
    if like:
        like = _check_clip(like)
    if kind == "loop":
        bars = int(bars or 2)
        if bpm is None and not (verbatim or edit or like):
            bpm = float(C.Config.load().default_bpm)
    prompt = build_prompt(brief, kind, bpm=bpm, bars=bars, key=key, seconds=seconds, vocals=vocals, verbatim=verbatim, edit=edit, like=bool(like))
    piece = GP.request_lyria(prompt, client=client, purpose=f"sounds:{kind}", previous_interaction_id=from_piece or None, reference=like or None)
    x, sr = piece["audio"], piece["samplerate"]
    path = C.file_path("library", "wav", f"{C.new_id('lyria')}-{uuid4().hex[:4]}.wav")
    sf.write(path, x, sr, subtype="PCM_16")
    try:
        found = _cut(path, x, sr, kind, *_described(brief, edit, verbatim), name, max_sounds, bpm, bars, piece)
    except Exception as e:
        raise RuntimeError(f"the piece was made and paid for and is kept at {path}, but measuring or cutting it failed: {type(e).__name__}: {e}") from e
    measured = found.pop("measured")
    return {"piece": {"path": path, "seconds": round(len(x) / sr, 2), "samplerate": sr, "channels": int(x.shape[1])},
            "model": piece["model"], "interaction_id": piece["interaction_id"],
            **{k: piece[k] for k in ("edit_of", "reference") if k in piece}, "prompt": prompt, "cost_usd": piece["cost_usd"],
            "spend_today_usd": round(C.spend_today(), 2), "model_description_claim": piece["text"][:300], "measured": measured,
            **_mono_loss(x),
            "asked_vs_measured": _contradictions(measured, kind, found.get("cut", {}).get("candidates", 0), bpm, seconds, verbatim or bool(edit)), **found}


def _cut(path: str, x: np.ndarray, sr: int, kind: str, description: str, named_after: str, name: str | None, max_sounds: int, bpm: float | None,
         bars: int | None, piece: dict[str, Any]) -> dict[str, Any]:
    """Measure the saved piece and cut it: `measured`, `sounds` and `next`, with `cut` (mode, candidates, kept, left_out_alike
    and, for cuts at onsets, how many of the candidates and of the kept were ended by the next one) or, for a loop, `loops`."""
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
        res = L.Library().extract_sounds(path, mode=mode, max_sounds=max_sounds, tags=["generated", kind], description=description,
                                         category=CATEGORY[kind], label_source="brief", name_base=_name_base(name or named_after, CATEGORY[kind]),
                                         alike_kept=ALIKE_KEPT.get(kind, 1),
                                         origin=f"{piece['model']}, interaction {piece['interaction_id']}, cut from {path}")
    with_level = len({cut["peak_dbfs"] for cut in res["cuts"]}) > 1        # a limited piece puts every cut at the same level
    sounds = [_sound_row(rec, cut, with_level) for rec, cut in zip(res["records"], res["cuts"])]
    if kind in ("notes", "phrases"):
        measured["pitches_of_cuts"] = dict(Counter(filter(None, map(_pitch_class, res["records"]))).most_common())
    then = ("describe_library_sound and find_similar_sounds compare the cuts, load_sound puts one on the device, assign_pads places it on a pad "
            "and play_notes plays it on the instrument.") if sounds else (
            f"Nothing could be cut this way; extract_sounds(wav_path=\"{path}\", mode=...) tries another mode on the same piece without paying again.")
    counts = ("candidates", "kept", "left_out_alike", "ended_by_next_onset", "kept_ended_by_next_onset")
    return {"measured": measured, "cut": {"mode": mode, **{k: res[k] for k in counts if k in res}}, "sounds": sounds, "next": then}
