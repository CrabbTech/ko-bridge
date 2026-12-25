"""A model that hears, asked for a second opinion on a sound, a take or a file.

`listen` is what the tool calls. It cuts the stretch to send (`prepare`: mono, 16 kHz, at most 30 s), sends it once to one of
Google's models with a question (`ask`), and returns the answer beside what was sent, what it cost and how far to believe it.
The daily limit is checked before the request, and what Google bills is written to the spend ledger after it, also when the
answer cannot be used. The library is read and never written, and no answer is kept: it is an opinion, not a measurement.

The model is not told the sound's name, so that its answer can be set against it.
"""
from __future__ import annotations

import base64
import http.client
import io
import json
import math
import os
import time
import urllib.error
import urllib.request
from typing import Any

import numpy as np

from . import analysis as an
from . import config as C
from . import embeddings as EMB
from . import gemini_producer as GP
from . import library as L

# US dollars per million tokens, in and out, as the sibling project read them on Google's pricing page on PRICING_CHECKED. It also
# noted that the first pair doubles with the year 2027: check the page again then.
RATES = {"gemini-3.8-flash": (0.75, 3.75), "gemini-4-hydrogen": (1.5, 7.5), "gemini-4-carbon": (4.0, 20.0)}
MODELS = tuple(RATES)
DEFAULT_MODEL = "gemini-4-hydrogen"
PRICING_CHECKED = "2026-12-22"
# Of 30 one-shots from the factory banks, and of the 5 kicks among them: how many got a kind that fits their bank, on 2026-12-25 (the guide
# "listening" has the rest).
ONE_SHOTS_RIGHT = {"gemini-3.8-flash": (11, 1), "gemini-4-hydrogen": (16, 1), "gemini-4-carbon": (14, 0)}
# What the daily limit must have room for before a request, and what is recorded when Google may have billed one without saying how
# many tokens. The dearest answer about 30 s cost 0.0065.
REQUEST_CEILING_USD = 0.05     # above any one request: 2,048 tokens out and 30 s of audio in at the dearest model's rate come to about 0.046

API = "https://generativelanguage.googleapis.com/v1beta/models/"
MAX_OUTPUT_TOKENS = 2048
MAX_RESPONSE_BYTES = 1_000_000
SEND_SAMPLERATE = 16000
MIN_SECONDS, MAX_SECONDS = 0.1, 30.0
PAD_SECONDS = 1.0                    # the models want at least a second
SILENT_DBFS = -60.0
CANCELS_DB = 6.0                     # an average of the channels this far under the louder one has lost what it should show
MAX_QUESTION = 400

KINDS = ("kick", "snare", "clap", "rimshot", "hi-hat", "cymbal", "tom", "percussion", "bass", "keys", "synth", "guitar", "strings or brass", "voice",
         "effect or noise", "other")
SYSTEM = ("You are listening to audio for a music producer: one sound from a sampler's library, or a passage of music. Answer only from what you hear. "
          "Do not name an instrument that you cannot hear, and when you cannot tell, say so.")
QUESTION = ("Describe what you hear in at most 30 words that would help a producer: character, length and tone. List the instruments that can be heard. "
            "If it is a single sound, give its kind; if it is not, or if you cannot tell, choose \"other\". Say whether it has a clear musical pitch.")
SCHEMA = {"type": "OBJECT",
          "properties": {"description": {"type": "STRING"}, "instruments": {"type": "ARRAY", "items": {"type": "STRING"}},
                         "kind": {"type": "STRING", "enum": list(KINDS)}, "pitched": {"type": "BOOLEAN"}},
          "required": ["description", "instruments", "kind", "pitched"]}

# The kinds that do not contradict a category of the library. A category that is not here (an effect, a loop) contradicts none.
_PERCUSSION, _TONAL = {"percussion", "tom", "rimshot", "clap", "cymbal", "effect or noise"}, {"keys", "synth", "guitar", "strings or brass"}
KINDS_OF = {"kick": {"kick"}, "snare": {"snare"}, "rim": {"rimshot"}, "clap": {"clap"}, "hat_closed": {"hi-hat", "cymbal"}, "hat_open": {"hi-hat", "cymbal"},
            "ride": {"cymbal"}, "crash": {"cymbal"}, "cymbal": {"cymbal"}, "tom": {"tom"},
            **dict.fromkeys(("shaker", "tambourine", "conga", "bongo", "cowbell", "clave", "perc"), _PERCUSSION),
            **dict.fromkeys(("bass", "sub", "reese"), {"bass", "synth"}), **dict.fromkeys(("chord", "stab", "pluck", "lead"), _TONAL), "pad": _TONAL | {"voice"},
            **dict.fromkeys(("piano", "keys", "organ"), {"keys", "synth"}), "bell": {"keys", "synth", "percussion"},
            "string": {"strings or brass"}, "brass": {"strings or brass"}, "guitar": {"guitar"}, "vocal": {"voice"}}


class ListeningError(RuntimeError):
    """The request failed. `usd` is what to record for it: 0 when Google took nothing, the ceiling when it may have billed."""

    def __init__(self, message: str, usd: float = 0.0):
        super().__init__(message)
        self.usd = usd


# ----------------------------------------------------------------------------- the audio

def prepare(source: str | np.ndarray, samplerate: int | None = None, channels: int | None = None, start_s: float | None = None,
            seconds: float | None = None, label: str | None = None) -> tuple[bytes, dict[str, Any]]:
    """The stretch to send as a WAV (mono, SEND_SAMPLERATE, 16 bits, PAD_SECONDS to MAX_SECONDS long), and `evidence`: what was cut
    from where, and the level of what is sent, which is not changed. `source` is a path, raw device PCM included (its record knows
    `samplerate` and `channels`), or frames x channels at `samplerate`."""
    from scipy.signal import resample_poly
    import soundfile as sf

    if isinstance(source, str):
        x, sr = EMB.read_audio(source, samplerate, channels)
        label = label or os.path.basename(source)
    else:
        x, sr = np.asarray(source, dtype=np.float32), int(samplerate or SEND_SAMPLERATE)
    x = x if x.ndim == 2 else x[:, None]
    start = int(round((start_s or 0.0) * sr))
    if start >= len(x):
        raise ValueError(f"start_s {start_s or 0:g} is at or beyond the end of {label or 'the audio'} ({len(x) / sr:.2f} s)")
    rest = len(x) - start
    x = x[start: start + max(1, int(round(min(MAX_SECONDS if seconds is None else seconds, MAX_SECONDS) * sr)))]
    notes = []
    if (seconds is None or seconds > MAX_SECONDS) and rest > len(x):
        notes.append(f"cut at {MAX_SECONDS:g} s of {rest / sr:.1f} s: start_s and seconds choose another stretch")
    m = x.mean(axis=1)
    if x.shape[1] > 1:
        levels = an.channel_levels(x)
        lost = max(levels) - an.rms_db(m)
        if lost > CANCELS_DB:
            louder = int(np.argmax(levels))
            m = x[:, louder]
            notes.append(f"the average of the channels is {lost:.1f} dB under the louder one, so channel {louder + 1} alone was sent")
    if sr != SEND_SAMPLERATE:
        g = math.gcd(SEND_SAMPLERATE, sr)
        m = resample_poly(m.astype(np.float64), SEND_SAMPLERATE // g, sr // g)
    m = np.clip(np.asarray(m, dtype=np.float32), -1.0, 1.0)
    short = int(PAD_SECONDS * SEND_SAMPLERATE) - len(m)
    if short > 0:
        m = np.concatenate([m, np.zeros(short, np.float32)])
        notes.append(f"padded with silence to {PAD_SECONDS:g} s")
    buf = io.BytesIO()
    sf.write(buf, m, SEND_SAMPLERATE, format="WAV", subtype="PCM_16")
    return buf.getvalue(), {"source": label, "start_s": round(start / sr, 3), "seconds": round(len(x) / sr, 3), "source_samplerate": sr,
                            "source_channels": int(x.shape[1]), "sent_samplerate": SEND_SAMPLERATE, "peak_dbfs": round(an.peak_db(m), 1),
                            "rms_dbfs": round(an.rms_db(m), 1), "notes": notes}


# ----------------------------------------------------------------------------- the request

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """The key travels in a header, which urllib would send along to wherever a redirect points."""

    def redirect_request(self, *_a, **_k):
        return None


def _what_google_said(e: urllib.error.HTTPError) -> str:
    try:
        said = json.loads(e.read(MAX_RESPONSE_BYTES))["error"]["message"]
    except Exception:
        return ""
    return str(said)


def ask(audio: bytes, question: str, system: str, schema: dict[str, Any] | None, model: str, api_key: str, opener=None,
        timeout_s: float = 120.0) -> dict[str, Any]:
    """One request, never repeated: `answer` (the text, or with a schema the parsed JSON; None when it is not `usable`, and `why_not`
    and `raw` then say what came), `finish_reason`, the token counts, `usd` (None when Google gave no counts) and `seconds`.
    Raises ListeningError. `opener` stands in for urllib's in tests."""
    payload = {"contents": [{"role": "user", "parts": [{"inlineData": {"mimeType": "audio/wav", "data": base64.b64encode(audio).decode("ascii")}},
                                                       {"text": question}]}],
               "generationConfig": {"maxOutputTokens": MAX_OUTPUT_TOKENS, "candidateCount": 1, "thinkingConfig": {"thinkingLevel": "LOW"},
                                    **({"responseMimeType": "application/json", "responseSchema": schema} if schema else {})},
               "systemInstruction": {"parts": [{"text": system}]}}
    request = urllib.request.Request(f"{API}{model}:generateContent", data=json.dumps(payload).encode(), method="POST",
                                     headers={"x-goog-api-key": api_key, "Content-Type": "application/json"})
    t0 = time.monotonic()
    # `from None` throughout: the errors underneath can hold the request, and with it the key.
    try:
        with (opener or urllib.request.build_opener(_NoRedirect)).open(request, timeout=timeout_s) as response:
            body = response.read(MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as e:
        said = GP._scrub(_what_google_said(e), api_key)[:300]
        raise ListeningError(f"{model} did not take the request (HTTP {e.code}{': ' + said if said else ''}); it was not repeated") from None
    except (urllib.error.URLError, ValueError) as e:         # before the request was out: no connection, or a key no header can hold
        reason = getattr(e, "reason", None)
        raise ListeningError(GP._scrub(f"{model} could not be reached: {type(reason or e).__name__}{f': {reason}' if reason else ''}", api_key)) from None
    except (OSError, http.client.HTTPException) as e:        # after it: the wait timed out or the answer broke off, and either may be billed
        raise ListeningError(f"{model} did not answer the request ({type(e).__name__}); it was not repeated, and Google may bill it", REQUEST_CEILING_USD) from None
    took = round(time.monotonic() - t0, 2)
    if len(body) > MAX_RESPONSE_BYTES:
        raise ListeningError(f"the answer of {model} is over {MAX_RESPONSE_BYTES} bytes and was not read", REQUEST_CEILING_USD)
    try:
        return {**_parse(json.loads(body), model, schema), "seconds": took}
    except (ValueError, TypeError, AttributeError, LookupError, RecursionError):
        raise ListeningError(f"{model} answered with something that is not a response of its API", REQUEST_CEILING_USD) from None


def _parse(d: dict[str, Any], model: str, schema: dict[str, Any] | None) -> dict[str, Any]:
    candidate = (d.get("candidates") or [{}])[0]
    text = "".join(p.get("text") or "" for p in (candidate.get("content") or {}).get("parts") or [] if not p.get("thought")).strip()
    finish = candidate.get("finishReason") or (d.get("promptFeedback") or {}).get("blockReason") or "no candidate"
    usage = d.get("usageMetadata") or {}
    into = usage.get("promptTokenCount")
    out = int(usage.get("candidatesTokenCount") or 0) + int(usage.get("thoughtsTokenCount") or 0)
    answer, why_not = None, None
    if finish != "STOP":
        why_not = f"the answer is not complete ({finish})"
    elif not text:
        why_not = "the answer is empty"
    elif schema:
        try:
            answer = json.loads(text)
        except (ValueError, RecursionError):
            why_not = "the answer is not the JSON that was asked for"
        else:
            missing = [k for k in schema["required"] if k not in answer] if isinstance(answer, dict) else schema["required"]
            if missing:
                answer, why_not = None, f"the answer lacks {', '.join(missing)}"
    else:
        answer = text
    return {"answer": answer, "usable": why_not is None, **({"why_not": why_not, "raw": text[:400]} if why_not else {}), "finish_reason": finish,
            "tokens_in": into, "tokens_out": out, "usd": None if into is None else round((into * RATES[model][0] + out * RATES[model][1]) / 1e6, 6)}


# ----------------------------------------------------------------------------- the opinion

def believe_it(model: str) -> str:
    right, kicks = ONE_SHOTS_RIGHT[model]
    return ("One opinion, to set beside the sound's name, its labels and the measurements; it sounds just as sure when it is wrong. Asked for the kind of 30 "
            f"single sounds from the factory banks, this model gave one that fits for {right}, and for {kicks} of the 5 kicks. It is better at what plays in a "
            "longer piece, yet it heard a bass in one from which the bass had been removed: get_guide(\"listening\").")


def _disagreement(rec: dict[str, Any], kind: str) -> str | None:
    """What to believe when the model hears another kind than the sound's name says; a guessed label is no better than the model."""
    fits = KINDS_OF.get(rec.get("category") or "")
    if rec.get("label_source") != "name" or not fits or kind in fits or kind == "other":
        return None
    return f"the model hears {kind!r}, the sound's name ({rec.get('name')!r}) says {rec['category']!r}: trust the name"


def _source(sound: str, lib: L.Library) -> dict[str, Any]:
    ref = EMB.resolve_reference(sound, lib)
    if ref["kind"] == "text" and lib.get(sound) is not None:
        raise FileNotFoundError(f"the library has no audio file for {sound!r} on this computer")
    if ref["kind"] == "text" or ref["kind"] == "file" and ref["path"].endswith(".pcm"):       # raw samples whose rate nobody knows
        raise KeyError(f"no library sound, take or audio file {sound!r} (search_sounds, list_takes)")
    return ref


def listen(sound: str, question: str | None = None, start_s: float | None = None, seconds: float | None = None, model: str | None = None,
           library: L.Library | None = None, api_key: str | None = None, opener=None, timeout_s: float = 120.0) -> dict[str, Any]:
    """What a model hears in a library sound, a take or an audio file, or in a stretch of it: `heard` has description, instruments, kind
    and pitched, or the answer to `question` in words. At most one paid request; silence is not sent.

    Raises GeminiUnavailable without a key, before any audio is read, SpendLimitReached, and ListeningError when the request fails."""
    model = model or DEFAULT_MODEL
    if model not in MODELS:
        raise ValueError(f"model must be one of {', '.join(MODELS)}, not {model!r}")
    if question is not None and not 1 <= len(question := question.strip()) <= MAX_QUESTION:
        raise ValueError(f"question must have 1 to {MAX_QUESTION} characters; left out, the model describes what it hears")
    if seconds is not None and not MIN_SECONDS <= seconds <= MAX_SECONDS:
        raise ValueError(f"seconds must be {MIN_SECONDS:g} to {MAX_SECONDS:g}, not {seconds:g}")
    if start_s is not None and not 0 <= start_s < math.inf:
        raise ValueError(f"start_s must be 0 or more, not {start_s:g}")
    key = GP._api_key(api_key)
    if not key:
        raise GP.GeminiUnavailable("no GEMINI_API_KEY, so no model can listen: the human puts it in secrets.env in the bridge's home")
    lib = library or L.Library()
    ref = _source(sound, lib)
    audio, evidence = prepare(ref["path"], ref.get("samplerate"), ref.get("channels"), start_s, seconds, ref["label"])
    rec = lib.records.get(ref["id"]) if ref["kind"] == "sound" else None
    says = {"library_says": {k: rec.get(k) for k in ("name", "category", "label_source", "character")}} if rec else {}
    if evidence["peak_dbfs"] < SILENT_DBFS:
        return {"heard": None, "usable": False, "model_invoked": False, "model": model, "cost_usd": 0.0, "spend_today_usd": round(C.spend_today(), 4),
                **says, "evidence": evidence, "note": f"silence (peak under {SILENT_DBFS:g} dBFS): nothing was sent to Google"}
    C.check_spend_limit(REQUEST_CEILING_USD)
    detail = {"sound": ref["label"], "seconds": evidence["seconds"]}
    try:
        got = ask(audio, question or QUESTION, SYSTEM, None if question else SCHEMA, model, key, opener, timeout_s)
    except ListeningError as e:
        C.record_spend("listen", model, e.usd, {**detail, "failed": str(e)[:200]})
        raise
    counted = got["usd"] is not None
    usd = got["usd"] if counted else REQUEST_CEILING_USD
    C.record_spend("listen", model, usd, {**detail, **({} if got["usable"] else {"not_usable": got["why_not"]}), **({} if counted else {"estimated": True})})
    disagrees = _disagreement(rec, str(got["answer"]["kind"])) if rec and got["usable"] and not question else None
    return {"heard": got["answer"], "usable": got["usable"], **{k: got[k] for k in ("why_not", "raw") if k in got}, "model_invoked": True, "model": model,
            **says, **({"disagrees_with_name": disagrees} if disagrees else {}), "believe_it": believe_it(model),
            "cost_usd": usd, **({} if counted else {"cost_note": "Google gave no token counts: this is the most a request is held to cost"}),
            "spend_today_usd": round(C.spend_today(), 4), "seconds_waited": got["seconds"], "evidence": evidence}
