"""Lyria 4 and Gemini 3.1 Pro for ko-bridge: a model that makes audio, and a model that listens to a recorded take.

- `request_lyria`: one paid request to Lyria 4 (`lyria-4`, WAV through `response_format`), decoded, counted in the spend
  ledger and held to the daily limit. `generate_lyria_stem` saves an instrumental loop from it as a WAV for chopping;
  `sampling.generate_sounds` cuts library sounds from it. Nothing stands in for it: without a key, without the `gemini`
  extra, or on a failed request it raises, because the library rule is real samples only (no synthesized audio, ever).
- `critique_take_with_gemini`: the recorded take WAV plus a 4-band DSP report sent to `gemini-3.1-pro-preview` for a
  structured critique, held to the daily limit and counted in the ledger as well; without a key the measurements come back alone,
  labelled (`model` = "dsp-spectral-critic").

GEMINI_API_KEY comes from the environment: `config.load_secrets` fills it from ~/Music/ko-bridge/secrets.env at server
start, and `_api_key` calls it again so scripts and tests find the key too. A failed cloud
request is never swallowed: it surfaces as an exception that the MCP tool reports.
"""
from __future__ import annotations

import base64
import io
import json
import os
import urllib.request
from typing import Any

import numpy as np
import soundfile as sf
from pydantic import BaseModel, Field

from . import analysis as an
from . import config as C
from .project import Group, PadLabel

GEMINI_PRO_MODEL = "gemini-3.1-pro-preview"
GEMINI_PRO_RATES = (2.0, 12.0)       # US dollars per million tokens in and out, as the sibling project read them on Google's pricing page on 2026-12-22
AUDIO_TOKENS_PER_SECOND = 32         # with CRITIQUE_TOKENS_OUT, what a critique is taken to cost where Google does not say
CRITIQUE_TOKENS_OUT = 1500
CRITIQUE_BELIEVE_IT = ("One model's opinion, to set beside the measurements in dsp. How well this one hears was not measured; three others were often "
                       "wrong in confident sentences: get_guide(\"listening\").")
# Lyria 4 as observed on 2026-12-24 with google-genai 2.31.0: it needs API version v1beta, returns 48 kHz stereo 16-bit WAV (response_format)
# in 16 to 19 s, and decides the length itself (38 to 89 s came back; length can only be asked for in the prompt). It sings unless the
# prompt says not to, and its own description of a piece is not evidence of what the audio holds.
LYRIA_MODEL = "lyria-4"
LYRIA_API_VERSION = "v1beta"
# US dollars per request, from Google's Lyria 4 model page as read on 2026-12-24, which also says refused requests are not billed.
LYRIA_PRICE_USD = 0.10
DSP_CRITIC = "dsp-spectral-critic"
NO_KEY_NOTE = "no model listened: GEMINI_API_KEY is not set (the human puts it in secrets.env in the bridge's home), so these are the measurements alone"
NO_MODEL_REQUESTED_NOTE = "no model listened, as asked (use_gemini=False): these are the measurements alone"


def no_model_note(use_gemini: bool = True) -> str:
    """Why a result carries a no-model `model` value: the caller asked for it, or there is no key."""
    return NO_KEY_NOTE if use_gemini else NO_MODEL_REQUESTED_NOTE


# --------------------------------------------------------------------------- Structured Schemas for Gemini 3.1 Pro

class PadDeltaRecommendation(BaseModel):
    group: Group
    pad: PadLabel
    amplitude_delta: int = Field(ge=-40, le=40, description="Suggested change to PadSpec.amplitude (-20 to +20)")
    pitch_delta: int = Field(default=0, ge=-12, le=12)
    reason: str


class GeminiAudioCritique(BaseModel):
    """Structured closed-loop audio critique returned by Gemini 3.1 Pro after listening to a recorded take."""
    overall_score: int = Field(ge=1, le=100)
    timing_tightness_score: int = Field(ge=1, le=100)
    groove_assessment: str
    spectral_balance_assessment: str
    swing_recommendation: float = Field(ge=0.50, le=0.68)
    snare_pocket_ticks: int = Field(ge=0, le=8)
    pad_adjustments: list[PadDeltaRecommendation] = []
    fader_recommendations: list[str] = []
    next_scene_variation_idea: str


# --------------------------------------------------------------------------- Client Helper

class GeminiUnavailable(RuntimeError):
    """No Gemini API key or no google-genai package: the cloud path cannot run, and nothing stands in for it."""


class LyriaError(RuntimeError):
    """Lyria took the request but gave no usable audio (a failed interaction, a filtered prompt, an unreadable payload)."""


class LyriaRefused(LyriaError):
    """Google refused the prompt; `code` is the reason in the error body, such as "recitation"."""

    def __init__(self, message: str, code: str):
        super().__init__(message)
        self.code = code


def _api_key(api_key: str | None = None) -> str | None:
    if api_key:
        return api_key
    C.load_secrets()   # GEMINI_API_KEY from ~/Music/ko-bridge/secrets.env, never overriding the environment
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def _scrub(text: str, api_key: str | None = None) -> str:
    """`text` with every configured key value replaced, so an SDK error that echoes a request can never leak the key."""
    for key in {api_key, os.environ.get("GEMINI_API_KEY"), os.environ.get("GOOGLE_API_KEY")} - {None, ""}:
        text = text.replace(key, "<GEMINI_API_KEY>")
    return text


def _get_client(api_key: str | None = None, api_version: str | None = None, timeout_s: float | None = None):
    """A google-genai client, or GeminiUnavailable saying exactly what is missing (never None). `api_version` and
    `timeout_s` go in as HTTP options; without them the client has the SDK's defaults."""
    key = _api_key(api_key)
    if not key:
        raise GeminiUnavailable("no GEMINI_API_KEY: put GEMINI_API_KEY=... in ~/Music/ko-bridge/secrets.env (never in the repo) or export it")
    try:
        from google import genai
        from google.genai import types
    except ImportError as e:
        raise GeminiUnavailable("the google-genai package is not installed: uv sync --extra gemini") from e
    if api_version is None and timeout_s is None:
        return genai.Client(api_key=key)
    timeout_ms = None if timeout_s is None else int(timeout_s * 1000)
    return genai.Client(api_key=key, http_options=types.HttpOptions(api_version=api_version, timeout=timeout_ms))


def _optional_client(api_key: str | None = None):
    """The client when a key is configured, else None so the caller takes its labelled no-model path."""
    if not _api_key(api_key):
        return None
    return _get_client(api_key)


# --------------------------------------------------------------------------- 1. Lyria 4: Music Requests and the Stem Generator

# The codes Google documents for a blocked Lyria request (music-generation guide, "Safety and responsible use", read 2026-12-25).
BLOCK_CODES = ("prohibited_content", "recitation", "safety", "blocklist", "content_blocked")


def _refusal_code(e: Exception) -> str | None:
    """The one of BLOCK_CODES in a 400 answer's error body, in lower case, or None for any other error, a 400 with another code included."""
    if (getattr(e, "status_code", None) or getattr(e, "code", None)) != 400:
        return None
    body = getattr(e, "body", None)
    error = body.get("error", body) if isinstance(body, dict) else None
    code = error.get("code") if isinstance(error, dict) else None
    return code.lower() if isinstance(code, str) and code.lower() in BLOCK_CODES else None


def _refusal_message(code: str, e: Exception, edit: bool = False, reference: bool = False) -> str:
    text = (f"Google refused the prompt (400, code {code!r}: {e.body.get('error', e.body).get('message', 'no message')}). "
            "Refused requests are not billed, according to Google's pricing page.")
    if code == "recitation" and edit:
        text += (" Google's filters check the finished audio too, and what they have refused is a result of drums, of bass, or of the two together: "
                 "drums alone every time (13 edits by 2026-12-25, the example of Google's own prompt guide among them), bass alone 7 times in 9, drums "
                 "with bass the one time it was asked. Every edit whose result kept chords, a melody or a voice was accepted, 8 times in 8. The same "
                 "words have been accepted and refused, so one more try is fair. For drums, generate them on their own, as a new piece.")
    elif code == "recitation" and reference:
        text += " A solo drum break in the style of a reference has been refused this way: generate drums on their own, without a reference."
    elif code == "prohibited_content" and reference:
        text += " The reference clip must be purely instrumental: one in which a voice is detected is refused."
    elif code == "recitation":
        text += (" Requests for isolated single hits of common instruments (kick, silence, snare, silence, ...) have been refused this way; "
                 "asking for a sparse solo performance works.")
    return text


def request_lyria(prompt: str, api_key: str | None = None, timeout_s: float = 300.0, client=None, purpose: str = "music",
                  previous_interaction_id: str | None = None, reference: str | None = None) -> dict[str, Any]:
    """Send `prompt` to Lyria exactly as given and return the decoded piece: `audio` (float32 frames x channels), `samplerate`, `mime_type`,
    `interaction_id`, `text` (the model's own description), `model` and `cost_usd`.

    With `previous_interaction_id` the prompt edits that earlier piece (`edit_of` in the result and the ledger). With `reference`, the path
    of a WAV or MP3, the clip is uploaded to Google first and sent beside the prompt (`reference`, its base name, likewise). Not both.

    One paid request. config.check_spend_limit runs before it and config.record_spend after it: the price when Google answered with an
    interaction (also an unusable one) or when the wait timed out, because either may be billed; 0 for a refusal, an HTTP error
    or an upload that failed. Raises GeminiUnavailable (no key or no package), SpendLimitReached, LyriaRefused (the prompt was refused) or
    LyriaError (any other failure, a status other than completed, no audio, undecodable audio)."""
    if previous_interaction_id and reference:
        raise ValueError("an edit of an earlier piece and a reference clip cannot be combined in one request: that has not been tried")
    client = client or _get_client(api_key, api_version=LYRIA_API_VERSION, timeout_s=timeout_s)
    C.check_spend_limit(LYRIA_PRICE_USD)
    made_from = {**({"edit_of": previous_interaction_id} if previous_interaction_id else {}),
                 **({"reference": os.path.basename(reference)} if reference else {})}

    def spent(usd: float, **detail) -> None:
        C.record_spend("lyria", LYRIA_MODEL, usd, {"for": purpose, **made_from, **detail})

    request: dict[str, Any] = {"model": LYRIA_MODEL, "input": prompt, "response_format": {"type": "audio", "mime_type": "audio/wav"}}
    if previous_interaction_id:
        request["previous_interaction_id"] = previous_interaction_id
    if reference:
        try:
            clip = client.files.upload(file=reference)
        except Exception as e:   # no music was asked for yet, so not even a timeout can be billed
            spent(0.0, failed=type(e).__name__)
            raise LyriaError(_scrub(f"the reference clip could not be uploaded, and no music was asked for: {type(e).__name__}: {e}", api_key)) from e
        request["input"] = [{"type": "text", "text": prompt}, {"type": "audio", "uri": clip.uri, "mime_type": clip.mime_type}]
    try:
        interaction = client.interactions.create(**request)
    except Exception as e:   # the SDK's own errors (status errors, timeouts): report them, never substitute audio
        code = _refusal_code(e)
        if code:
            spent(0.0, refused=code)
            raise LyriaRefused(_scrub(_refusal_message(code, e, edit=bool(previous_interaction_id), reference=bool(reference)), api_key), code) from e
        spent(LYRIA_PRICE_USD if "timeout" in type(e).__name__.lower() else 0.0, failed=type(e).__name__)
        raise LyriaError(_scrub(f"Lyria request failed: {type(e).__name__}: {e}", api_key)) from e
    interaction_id = getattr(interaction, "id", None)
    spent(LYRIA_PRICE_USD, interaction_id=interaction_id)
    status = getattr(interaction, "status", None)
    if status not in (None, "completed"):
        raise LyriaError(_scrub(f"Lyria interaction {interaction_id or '?'} ended with status {status!r}: {getattr(interaction, 'errors', None)}", api_key))
    text = str(getattr(interaction, "output_text", "") or "")
    audio = _audio_block(interaction)
    if audio is None:
        raise LyriaError(_scrub(f"Lyria returned no audio block (status {status!r}; text {text[:200]!r})", api_key))
    mime_type = getattr(audio, "mime_type", None)
    try:
        data, sr = sf.read(io.BytesIO(_audio_bytes(audio)), dtype="float32", always_2d=True)
    except LyriaError:
        raise
    except Exception as e:
        raise LyriaError(_scrub(f"Lyria audio ({mime_type or '?'}) could not be decoded: {type(e).__name__}: {e}", api_key)) from e
    if not len(data):
        raise LyriaError(f"Lyria returned an empty audio file (interaction {interaction_id or '?'})")
    return {"audio": data, "samplerate": int(sr), "mime_type": mime_type, "interaction_id": interaction_id, "text": text,
            "model": LYRIA_MODEL, "cost_usd": LYRIA_PRICE_USD, **made_from}


def generate_lyria_stem(
    prompt: str,
    bpm: float = 68.0,
    bars: int = 4,
    out_wav_path: str | None = None,
    api_key: str | None = None,
    instrumental: bool = True,
    trim_to_bars: bool = True,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Generate a loop with Lyria 4 and save it as a 16-bit WAV. A paid call (LYRIA_PRICE_USD), counted by request_lyria.

    Lyria sings by default and the prompt text is the only control, so the request says "Instrumental only, no vocals"
    unless `instrumental` is off, and it asks for `bars` bars at `bpm`. Pieces last from about 40 seconds to minutes: the
    whole generation is kept at `<stem>-full.wav`; `wav_path` holds the first `bars` bars from the first onset when
    `trim_to_bars` is set, which is what the chopper wants. Raises what request_lyria raises (GeminiUnavailable,
    SpendLimitReached, LyriaError): there is no synthesized stand-in.
    """
    bar_s = 240.0 / float(bpm)
    loop_s = int(bars) * bar_s
    parts = [prompt.strip().rstrip(".")]
    if instrumental:
        parts.append("Instrumental only, no vocals")
    parts.append(f"Tempo {bpm:g} BPM in 4/4, a {int(bars)}-bar loop of about {loop_s:.0f} seconds that repeats and starts on the downbeat. "
                 "Crisp transients for sampler chopping, no heavy limiting")
    full_prompt = ". ".join(parts) + "."
    piece = request_lyria(full_prompt, api_key=api_key, timeout_s=timeout_s, purpose="stem")
    data, sr = piece["audio"], piece["samplerate"]
    if out_wav_path is None:
        out_wav_path = C.file_path("library", "wav", f"{C.new_id('lyria-stem')}.wav")
    out_wav_path = os.path.expanduser(out_wav_path)
    os.makedirs(os.path.dirname(out_wav_path) or ".", exist_ok=True)
    full_path = (out_wav_path[:-4] if out_wav_path.endswith(".wav") else out_wav_path) + "-full.wav"
    sf.write(full_path, data, sr, subtype="PCM_16")
    loop, first_onset_s = (_first_bars(data, sr, loop_s) if trim_to_bars else (data, 0.0))
    sf.write(out_wav_path, loop, sr, subtype="PCM_16")
    return {
        "wav_path": out_wav_path,
        "full_wav_path": full_path,
        "source": LYRIA_MODEL,
        "model": LYRIA_MODEL,
        "interaction_id": piece["interaction_id"],   # Google's opaque trace id for the billing record; no field here carries the key
        "prompt": full_prompt,
        "mime_type": piece["mime_type"],
        "samplerate": sr,
        "channels": int(data.shape[1]),
        "generated_seconds": round(len(data) / sr, 3),
        "seconds": round(len(loop) / sr, 3),
        "trimmed_from_s": round(first_onset_s, 3) if trim_to_bars else None,
        "text": piece["text"][:500] or None,
        "cost_usd": piece["cost_usd"],
    }


def _audio_block(interaction):
    """The audio content block of an Interaction: `output_audio` when the SDK filled it, else the last audio item of a
    model_output step (interleaved output)."""
    audio = getattr(interaction, "output_audio", None)
    if audio is not None:
        return audio
    for step in getattr(interaction, "steps", None) or []:
        if getattr(step, "type", None) == "model_output":
            for item in getattr(step, "content", None) or []:
                if getattr(item, "type", None) == "audio":
                    audio = item
    return audio


def _audio_bytes(audio) -> bytes:
    data = getattr(audio, "data", None)
    if data:
        return base64.b64decode(data) if isinstance(data, str) else bytes(data)
    uri = getattr(audio, "uri", None)
    if uri:
        with urllib.request.urlopen(uri, timeout=120) as r:   # delivery="uri": the payload sits on a Google-hosted file
            return r.read()
    raise LyriaError("the audio block has neither inline data nor a uri")


def _first_bars(data: np.ndarray, sr: int, loop_s: float) -> tuple[np.ndarray, float]:
    """The first `loop_s` seconds from the first onset (leading silence skipped), or everything when the clip is shorter."""
    start = an.onset_sample(an.mono(data), sr, start=0, rise_db=12.0, floor_min_db=-60.0) or 0
    end = min(len(data), start + int(round(loop_s * sr)))
    return data[start:end], start / sr


# --------------------------------------------------------------------------- 2. Multimodal Audio Critic

def _critique_cost(usage, audio_seconds: float) -> tuple[float, bool]:
    """US dollars for a critique, and whether that is Google's token count rather than an estimate from the length of the audio."""
    into = getattr(usage, "prompt_token_count", None)
    out = (getattr(usage, "candidates_token_count", None) or 0) + (getattr(usage, "thoughts_token_count", None) or 0)
    counted = into is not None
    if not counted:
        into, out = audio_seconds * AUDIO_TOKENS_PER_SECOND, CRITIQUE_TOKENS_OUT
    return round((into * GEMINI_PRO_RATES[0] + out * GEMINI_PRO_RATES[1]) / 1e6, 6), counted


def critique_take_with_gemini(
    wav_path: str,
    grade_report: dict[str, Any] | None = None,
    target_vibe: str = "Houston Chop & Screw beat with warm sub-bass, crisp snare pocket, and smooth sample chops",
    api_key: str | None = None,
    use_gemini: bool = True,
) -> dict[str, Any]:
    """Critique a recorded EP-133 take: a 4-band DSP report, plus `gemini-3.1-pro-preview` listening to the WAV when a
    key is configured and `use_gemini` is set (the recording leaves the machine; a failed request raises). The daily limit is
    checked before the request and its cost recorded after it, also for an answer that cannot be used. Without a key
    the report comes back alone, with model DSP_CRITIC and a note that no model listened."""
    path = os.path.expanduser(wav_path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no such take WAV: {path}")

    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    spectral = an.spectral_mix_report(audio, int(sr))
    dsp_summary = {
        "spectral_mix": spectral,
        "onset_grade": {k: v for k, v in (grade_report or {}).items() if k != "events"},
    }

    client = _optional_client(api_key) if use_gemini else None
    if client is not None:
        from google.genai import types
        wav_bytes = open(path, "rb").read()
        prompt_text = (
            f"Listen to this recorded hardware take from a Teenage Engineering EP-133 K.O. II sampler.\n"
            f"Target vibe: {target_vibe}\n"
            f"Measured DSP metrics: {json.dumps(dsp_summary)}\n"
            "Critique the pocket/groove, chop transitions, and 4-band spectral balance (sub, low-mid mud, presence, air), "
            "and return concrete parameter adjustments for the next pass."
        )
        seconds = len(audio) / sr
        estimate, _ = _critique_cost(None, seconds)
        C.check_spend_limit(estimate)
        detail = {"take": os.path.basename(path), "seconds": round(seconds, 2)}
        try:
            resp = client.models.generate_content(
                model=GEMINI_PRO_MODEL,
                contents=[
                    types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
                    prompt_text,
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=GeminiAudioCritique,
                    temperature=0.3,
                ),
            )
        except Exception as e:   # as in request_lyria: only a wait that timed out may be billed
            C.record_spend("critique", GEMINI_PRO_MODEL, estimate if "timeout" in type(e).__name__.lower() else 0.0, {**detail, "failed": type(e).__name__})
            raise
        usd, counted = _critique_cost(getattr(resp, "usage_metadata", None), seconds)
        C.record_spend("critique", GEMINI_PRO_MODEL, usd, {**detail, **({} if counted else {"estimated": True})})
        if not resp.text:
            raise RuntimeError(f"{GEMINI_PRO_MODEL} returned no text for the critique; nothing was substituted")
        critique = GeminiAudioCritique.model_validate_json(resp.text)
        return {"model": GEMINI_PRO_MODEL, "dsp": dsp_summary, "critique": critique.model_dump(), "believe_it": CRITIQUE_BELIEVE_IT, "cost_usd": usd,
                **({} if counted else {"cost_note": f"estimated, because Google gave no token counts: {AUDIO_TOKENS_PER_SECOND} tokens in per second of audio "
                                                    f"and {CRITIQUE_TOKENS_OUT:,} out"})}

    return {"model": DSP_CRITIC, "note": no_model_note(use_gemini), "dsp": dsp_summary}
