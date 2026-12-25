"""The second opinion of a model that hears, without the network: the request as it leaves the computer (through an opener of the
test's own), what is made of the answers, the audio that is sent, when nothing is sent, what is written to the ledger, and the tool as
a client sees it. Also the accounts of critique_take, which pays for the same kind of request."""
from __future__ import annotations

import base64
import http.client
import io
import json
import os
import re
import urllib.error
from types import SimpleNamespace

import anyio
import numpy as np
import pytest
import soundfile as sf
from mcp import Client

from ko_bridge import config as C
from ko_bridge import gemini_producer as GP
from ko_bridge import knowledge
from ko_bridge import library as L
from ko_bridge import listening as LI
from ko_bridge import server as srv

from .conftest import ATTEMPTS
from .test_producer_surface import google, no_key  # noqa: F401  (fixtures)
from .test_sampling_offline import ledger
from .virtual_ep133 import noise, pcm16, tone

KEY = "AIza-a-made-up-key"
USAGE = {"promptTokenCount": 1000, "candidatesTokenCount": 100, "thoughtsTokenCount": 300}
USD = (1000 * 1.5 + 400 * 7.5) / 1e6                     # of USAGE with the default model
HEARD = {"description": "a short dry crack", "instruments": ["snare drum"], "kind": "snare", "pitched": False}


def reply(text=None, finish="STOP", usage=USAGE, **more):
    parts = [{"text": "private reasoning", "thought": True}, {"text": json.dumps(HEARD) if text is None else text}]
    return {"candidates": [{"content": {"parts": parts}, "finishReason": finish}], **({"usageMetadata": usage} if usage is not None else {}), **more}


class Google:
    """Stands where urllib's opener does: keeps every request, and answers with `body` or raises it."""

    def __init__(self, body=None):
        self.body, self.requests, self.timeouts = reply() if body is None else body, [], []

    def open(self, request, timeout):
        self.requests.append(request)
        self.timeouts.append(timeout)
        if isinstance(self.body, BaseException):
            raise self.body
        return io.BytesIO(self.body if isinstance(self.body, bytes) else json.dumps(self.body).encode())


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", KEY)


@pytest.fixture
def wav(tmp_path):
    path = tmp_path / "private-song-name.wav"
    sf.write(path, tone(220, 2.0, 48000), 48000, subtype="PCM_16")
    return str(path)


def decoded(audio: bytes) -> np.ndarray:
    x, sr = sf.read(io.BytesIO(audio), dtype="float32", always_2d=True)
    assert sr == 16000 and x.shape[1] == 1 and sf.info(io.BytesIO(audio)).subtype == "PCM_16"
    return x[:, 0]


# ----------------------------------------------------------------------------- the request

def test_the_request_is_exactly_this(key, wav):
    google = Google()
    LI.listen(wav, opener=google, timeout_s=77)
    (request,), body = google.requests, json.loads(google.requests[0].data)
    assert request.full_url == "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-hydrogen:generateContent" and request.get_method() == "POST"
    assert dict(request.header_items()) == {"X-goog-api-key": KEY, "Content-type": "application/json"} and google.timeouts == [77]
    audio = body["contents"][0]["parts"][0]["inlineData"]
    assert len(decoded(base64.b64decode(audio["data"]))) == 32000
    assert body == {"contents": [{"role": "user", "parts": [{"inlineData": {"mimeType": "audio/wav", "data": audio["data"]}}, {"text": LI.QUESTION}]}],
                    "generationConfig": {"maxOutputTokens": 2048, "candidateCount": 1, "thinkingConfig": {"thinkingLevel": "LOW"},
                                         "responseMimeType": "application/json", "responseSchema": LI.SCHEMA},
                    "systemInstruction": {"parts": [{"text": LI.SYSTEM}]}}
    assert KEY not in request.data.decode() and "private-song-name" not in request.data.decode(), "the model is not told the name"
    assert LI.SCHEMA["required"] == ["description", "instruments", "kind", "pitched"] and "other" in LI.SCHEMA["properties"]["kind"]["enum"]


def test_a_question_is_answered_in_words(key, wav):
    google = Google(reply("A bass and nothing else."))
    r = LI.listen(wav, "  Is there a bass? ", model="gemini-4-carbon", opener=google)
    body = json.loads(google.requests[0].data)
    assert body["contents"][0]["parts"][1] == {"text": "Is there a bass?"} and body["systemInstruction"]["parts"][0]["text"] == LI.SYSTEM
    assert not {"responseSchema", "responseMimeType"} & set(body["generationConfig"]) and "/gemini-4-carbon:" in google.requests[0].full_url
    assert r["heard"] == "A bass and nothing else." and r["usable"] and r["model"] == "gemini-4-carbon"


def http_error(code):
    body = {"error": {"code": code, "message": f"Consumer 'api_key:{KEY}' has a problem"}}
    return urllib.error.HTTPError(f"https://example.invalid/?key={KEY}", code, KEY, {}, io.BytesIO(json.dumps(body).encode()))


@pytest.mark.parametrize("error, says, usd", [
    *[(lambda code=code: http_error(code), f"HTTP {code}: Consumer 'api_key:<GEMINI_API_KEY>' has a problem", 0.0) for code in (400, 403, 429, 500)],
    (lambda: urllib.error.URLError(OSError(f"no route for {KEY}")), "could not be reached: OSError: no route for <GEMINI_API_KEY>", 0.0),
    (lambda: ValueError(f"Invalid header value b'{KEY}\\n'"), "could not be reached: ValueError", 0.0),
    (lambda: TimeoutError(f"timed out with {KEY}"), "did not answer the request (TimeoutError)", LI.REQUEST_CEILING_USD),
    (lambda: http.client.IncompleteRead(KEY.encode()), "did not answer the request (IncompleteRead)", LI.REQUEST_CEILING_USD),
], ids=["400", "403", "429", "500", "unreachable", "bad key", "timeout", "broken off"])
def test_a_failed_request_is_told_without_the_key_and_not_repeated(key, wav, isolated, error, says, usd):
    google = Google(error())
    with pytest.raises(LI.ListeningError) as e:
        LI.listen(wav, opener=google)
    assert says in str(e.value) and KEY not in str(e.value) and e.value.__cause__ is None and e.value.__suppress_context__
    assert len(google.requests) == 1 and KEY not in google.requests[0].full_url
    (row,) = ledger(isolated)
    assert (row["kind"], row["usd"]) == ("listen", usd) and "failed" in row["detail"] and KEY not in json.dumps(row)


def test_no_redirect_is_followed(key, wav, monkeypatch):
    """urllib would take the header with the key along to the new address."""
    made = []
    monkeypatch.setattr(LI.urllib.request, "build_opener", lambda *handlers: made.append(handlers) or Google())
    LI.listen(wav)
    (handler,), = made
    assert handler().redirect_request(None, None, 302, "Found", {}, "https://elsewhere.invalid") is None


def test_a_real_request_from_this_module_is_stopped_by_the_guard(key, wav):
    with pytest.raises(pytest.fail.Exception, match="an offline test tried to reach the network"):
        LI.listen(wav)
    assert ATTEMPTS
    ATTEMPTS.clear()


# ----------------------------------------------------------------------------- the answer

def test_thoughts_are_left_out_and_paid_for(key, wav, isolated):
    before = C.spend_today()
    r = LI.listen(wav, opener=Google())
    assert r["heard"] == HEARD and r["usable"] and r["model_invoked"] and "why_not" not in r and "raw" not in r
    assert r["cost_usd"] == pytest.approx(USD) and before == 0.0 and r["spend_today_usd"] == pytest.approx(USD, abs=1e-4) and r["seconds_waited"] >= 0
    assert ledger(isolated)[0] | {"time": ""} == {"time": "", "kind": "listen", "model": "gemini-4-hydrogen", "usd": pytest.approx(USD),
                                                  "detail": {"sound": "private-song-name.wav", "seconds": 2.0}}
    assert LI.listen(wav, opener=Google())["spend_today_usd"] == pytest.approx(2 * USD, abs=1e-4), "nothing is cached: the second is paid for as well"


@pytest.mark.parametrize("model, usd", [("gemini-3.8-flash", 0.00225), ("gemini-4-hydrogen", 0.0045), ("gemini-4-carbon", 0.012)])
def test_what_known_token_counts_cost(key, wav, model, usd):
    r = LI.listen(wav, model=model, opener=Google())
    assert r["cost_usd"] == pytest.approx(usd) and f"fits for {LI.ONE_SHOTS_RIGHT[model][0]}," in r["believe_it"] and "bass had been removed" in r["believe_it"]


@pytest.mark.parametrize("body, why", [
    (reply('{"description": "a sho', "MAX_TOKENS"), "not complete (MAX_TOKENS)"),
    (reply(finish="SAFETY"), "not complete (SAFETY)"),
    (reply(""), "is empty"),
    (reply("a snare, I think"), "not the JSON"),
    (reply(json.dumps({k: v for k, v in HEARD.items() if k != "kind"})), "lacks kind"),
    (reply("[1]"), "lacks description, instruments, kind, pitched"),
    ({"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}, "usageMetadata": USAGE}, "not complete (PROHIBITED_CONTENT)"),
], ids=["cut off", "safety", "empty", "no json", "a key missing", "a list", "blocked"])
def test_an_answer_that_cannot_be_used_is_not_passed_on_and_was_still_paid_for(key, wav, isolated, body, why):
    r = LI.listen(wav, opener=Google(body))
    assert r["heard"] is None and not r["usable"] and why in r["why_not"] and "private reasoning" not in json.dumps(r)
    (row,) = ledger(isolated)
    assert row["usd"] == r["cost_usd"] == pytest.approx(USD) and why in row["detail"]["not_usable"]


def test_a_cut_off_text_is_no_answer_either(key, wav):
    r = LI.listen(wav, "What plays?", opener=Google(reply("There is a", "MAX_TOKENS")))
    assert r["heard"] is None and not r["usable"] and r["raw"] == "There is a"


@pytest.mark.parametrize("body, says", [*[(b, "not a response of its API") for b in (b"<html>", b"[]", b'{"candidates": [3]}')],
                                        (b" " * (LI.MAX_RESPONSE_BYTES + 1), "over 1000000 bytes")], ids=["html", "list", "number", "too long"])
def test_what_is_no_response_of_the_api_is_an_error_and_counted(key, wav, isolated, body, says):
    with pytest.raises(LI.ListeningError, match=says):
        LI.listen(wav, opener=Google(body))
    assert [r["usd"] for r in ledger(isolated)] == [LI.REQUEST_CEILING_USD]


def test_without_token_counts_the_ceiling_is_recorded_and_said(key, wav, isolated):
    r = LI.listen(wav, opener=Google(reply(usage=None)))
    assert r["usable"] and r["cost_usd"] == LI.REQUEST_CEILING_USD == ledger(isolated)[0]["usd"] and "no token counts" in r["cost_note"]
    assert ledger(isolated)[0]["detail"]["estimated"] is True


# ----------------------------------------------------------------------------- the audio

def stereo(left, right):
    return np.stack([left, right], axis=1).astype(np.float32)


def test_stereo_becomes_the_average_and_the_evidence_says_what_was_sent():
    left = tone(200, 2.0, 48000, level=0.4)
    audio, evidence = LI.prepare(stereo(left, 0.5 * left), 48000, start_s=0.5, seconds=1.25, label="a take")
    x = decoded(audio)
    assert len(x) == 20000 and np.allclose(x[2000:18000], (0.75 * left)[24000:84000:3][2000:18000], atol=0.01), "the average, at its own level, from 0.5 s on"
    assert evidence == {"source": "a take", "start_s": 0.5, "seconds": 1.25, "source_samplerate": 48000, "source_channels": 2, "sent_samplerate": 16000,
                        "peak_dbfs": pytest.approx(20 * np.log10(np.max(np.abs(x))), abs=0.1), "rms_dbfs": pytest.approx(10 * np.log10(np.mean(x ** 2)), abs=0.1), "notes": []}


def test_channels_that_cancel_are_not_averaged():
    left = tone(200, 1.5, 48000)
    audio, evidence = LI.prepare(stereo(-0.9 * left, left), 48000)
    assert np.sqrt(np.mean(decoded(audio) ** 2)) == pytest.approx(np.sqrt(np.mean(left ** 2)), rel=0.02)
    assert len(evidence["notes"]) == 1 and "channel 2 alone was sent" in evidence["notes"][0]
    assert LI.prepare(stereo(-0.3 * left, left), 48000)[1]["notes"] != [] and LI.prepare(stereo(0.1 * left, left), 48000)[1]["notes"] == [], "6 dB decide"


def test_raw_samples_of_the_device_are_read_at_their_own_rate(tmp_path):
    path = tmp_path / "slot-001.pcm"
    path.write_bytes(pcm16(np.sin(2 * np.pi * 1000 * np.arange(46875 * 2) / 46875) * 0.5))
    audio, evidence = LI.prepare(str(path), 46875, 1)
    x = decoded(audio)
    assert len(x) == 32000 and int(np.argmax(np.abs(np.fft.rfft(x)))) == 2000, "still 1 kHz"
    assert (evidence["source_samplerate"], evidence["source_channels"], evidence["seconds"], evidence["source"]) == (46875, 1, 2.0, "slot-001.pcm")


def test_at_most_30_seconds_and_at_least_one_are_sent():
    long = noise(40.0, 48000)
    audio, evidence = LI.prepare(long, 48000)
    assert len(decoded(audio)) == 480000 and evidence["seconds"] == 30.0 and "cut at 30 s" in evidence["notes"][0]
    assert LI.prepare(long, 48000, seconds=30)[1]["notes"] == [], "as asked for"
    audio, evidence = LI.prepare(noise(0.1, 48000), 48000)
    x = decoded(audio)
    assert len(x) == 16000 and not np.any(x[1700:]) and np.any(x[:1500]) and evidence["seconds"] == 0.1 and evidence["notes"] == ["padded with silence to 1 s"]
    with pytest.raises(ValueError, match="beyond the end"):
        LI.prepare(noise(0.2), 48000, start_s=5)
    with pytest.raises(ValueError, match="beyond the end"):
        LI.prepare(np.zeros((0, 2)), 48000)


# ----------------------------------------------------------------------------- when nothing is sent

def test_without_a_key_no_audio_is_even_read(no_key, wav, monkeypatch, isolated):  # noqa: F811
    monkeypatch.setattr(LI, "prepare", lambda *a, **k: pytest.fail("audio was prepared"))
    google = Google()
    with pytest.raises(GP.GeminiUnavailable, match="GEMINI_API_KEY"):
        LI.listen(wav, opener=google)
    assert google.requests == [] and ledger(isolated) == []


def test_silence_is_not_sent(key, tmp_path, isolated):
    path, google = tmp_path / "silence.wav", Google()
    sf.write(path, 0.0005 * np.ones(48000), 48000, subtype="PCM_16")            # -66 dBFS
    r = LI.listen(str(path), opener=google)
    assert google.requests == [] and ledger(isolated) == [] and r["model_invoked"] is False and r["heard"] is None and r["cost_usd"] == 0.0
    assert "nothing was sent" in r["note"] and r["evidence"]["peak_dbfs"] < -60
    sf.write(path, 0.002 * np.ones(48000), 48000, subtype="PCM_16")             # -54 dBFS is quiet, not silent
    assert LI.listen(str(path), opener=google)["model_invoked"] is True


def test_the_daily_limit_stops_it(key, wav, isolated):
    google = Google()
    C.record_spend("lyria", "lyria-4", 2.0 - LI.REQUEST_CEILING_USD + 0.001)
    with pytest.raises(C.SpendLimitReached):
        LI.listen(wav, opener=google)
    assert google.requests == [] and len(ledger(isolated)) == 1


@pytest.mark.parametrize("wrong, says", [
    ({"model": "gemini-3.1-pro-preview"}, "model must be one of"), ({"seconds": 30.5}, "seconds must be"), ({"seconds": 0.05}, "seconds must be"),
    ({"start_s": -1.0}, "start_s must be"), ({"question": " "}, "1 to 400 characters"), ({"question": "x" * 401}, "1 to 400 characters")])
def test_what_is_out_of_bounds_is_refused(key, wav, isolated, wrong, says):
    google = Google()
    with pytest.raises(ValueError, match=says):
        LI.listen(wav, opener=google, **wrong)
    assert google.requests == [] and ledger(isolated) == []


def test_what_names_no_audio_is_refused(key, tmp_path):
    loose, lib, google = tmp_path / "loose.pcm", L.Library(), Google()
    loose.write_bytes(pcm16(tone(220, 0.5)))
    for sound in ("a warm bass", "12", str(loose)):
        with pytest.raises(KeyError, match="no library sound, take or audio file"):
            LI.listen(sound, opener=google)
    rec = lib.note_upload(601, pcm16(tone(220, 0.5)), 46875, 1, "nt kick", None)
    os.remove(rec["source"]["path"])
    with pytest.raises(FileNotFoundError, match="no audio file for '601'"):
        LI.listen("601", opener=google)
    assert google.requests == []


# ----------------------------------------------------------------------------- beside what the library says

def test_the_name_stands_beside_the_opinion_and_outranks_it(key, isolated):
    lib = L.Library()
    lib.note_upload(601, pcm16(noise(0.4)), 46875, 1, "nt kick", None)
    lib.note_upload(602, pcm16(noise(0.4)), 46875, 1, "602.pcm", None)
    index = (isolated / "library" / "index.json").read_bytes()
    named, guessed = LI.listen("601", opener=Google()), LI.listen("slot-602", opener=Google())
    assert named["library_says"] == {"name": "nt kick", "category": "kick", "label_source": "name", "character": lib.get(601)["character"]}
    assert "'snare'" in named["disagrees_with_name"] and "'kick'" in named["disagrees_with_name"] and "trust the name" in named["disagrees_with_name"]
    assert guessed["library_says"]["label_source"] == "guessed" and "disagrees_with_name" not in guessed
    for kind in ("kick", "other"):                       # it agrees, or cannot tell
        assert "disagrees_with_name" not in LI.listen("601", opener=Google(reply(json.dumps({**HEARD, "kind": kind}))))
    assert "disagrees_with_name" not in LI.listen("601", "What is it?", opener=Google(reply("a snare")))
    assert (isolated / "library" / "index.json").read_bytes() == index, "nothing is written to the library"


def test_every_kind_in_the_table_is_one_the_model_can_give():
    assert set(LI.KINDS_OF) <= set(L.CATEGORIES) and set().union(*LI.KINDS_OF.values()) <= set(LI.KINDS)


# ----------------------------------------------------------------------------- the tool

def call(name, args):
    async def go():
        async with Client(srv._server) as c:
            return await c.call_tool(name, args)
    return anyio.run(go)


def test_the_tool_as_a_client_sees_it(key, wav, monkeypatch):
    async def go():
        async with Client(srv._server) as c:
            return {t.name: t for t in (await c.list_tools()).tools}
    tools = anyio.run(go)
    tool = tools["listen"]
    assert tool.annotations.open_world_hint and tool.annotations.read_only_hint
    assert len(re.findall(r"\.(?:\s|$)", tool.description)) <= 3 and all(w in tool.description for w in ("sent to Google", "cent", "often wrong", 'get_guide("listening")'))
    assert tool.input_schema["properties"]["model"]["anyOf"][0]["enum"] == list(LI.MODELS)
    assert "listening" in tools["get_guide"].input_schema["properties"]["topic"]["enum"] and "listen(sound)" in knowledge.guide("listening")
    assert 'get_guide("listening")' in srv.INSTRUCTIONS
    google = Google(reply("a sine and its overtones"))
    monkeypatch.setattr(LI.urllib.request, "build_opener", lambda *_a: google)
    r = call("listen", {"sound": wav, "question": "What is it?", "start_s": 0.5, "seconds": 1.0, "model": "gemini-3.8-flash"})
    data = r.structured_content or json.loads(r.content[0].text)
    assert data["heard"] == "a sine and its overtones" and (data["evidence"]["start_s"], data["evidence"]["seconds"]) == (0.5, 1.0), "at once, not as a job"
    assert data["model"] == "gemini-3.8-flash" and "/gemini-3.8-flash:" in google.requests[0].full_url
    for wrong in ({"seconds": 31}, {"seconds": 0.05}, {"model": "gemini-3.1-pro-preview"}, {"question": ""}, {"start_s": -1}):
        assert call("listen", {"sound": wav, **wrong}).is_error
    assert len(google.requests) == 1


def test_a_take_can_be_listened_to(key, wav, monkeypatch):
    C.write_json(C.file_path("takes", "take-1.json"), {"take_id": "take-1", "wav": wav})
    monkeypatch.setattr(LI.urllib.request, "build_opener", lambda *_a: Google())
    r = srv.listen("take-1")
    assert r["heard"] == HEARD and r["evidence"]["source"] == "take-1" and "library_says" not in r


# ----------------------------------------------------------------------------- the accounts of critique_take

@pytest.fixture
def take(key, wav):
    C.write_json(C.file_path("takes", "take-1.json"), {"take_id": "take-1", "wav": wav})
    return "take-1"


def answers(monkeypatch, google, **fields):  # noqa: F811
    """Google's answer to the critique, with other fields."""
    genai = pytest.importorskip("google.genai")
    whole = genai.Client.generate_content

    def generate_content(self, **request):
        return SimpleNamespace(**{**vars(whole(self, **request)), **fields})
    monkeypatch.setattr(genai.Client, "generate_content", generate_content)


def test_a_critique_is_counted_by_its_tokens(no_key, google, take, monkeypatch, isolated):  # noqa: F811
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    answers(monkeypatch, google, usage_metadata=SimpleNamespace(prompt_token_count=1000, candidates_token_count=200, thoughts_token_count=300))
    r = srv.critique_take(take)
    assert r["cost_usd"] == pytest.approx((1000 * 2.0 + 500 * 12.0) / 1e6) and "cost_note" not in r and 'get_guide("listening")' in r["believe_it"]
    (row,) = ledger(isolated)
    assert (row["kind"], row["model"], row["usd"]) == ("critique", "gemini-3.1-pro-preview", r["cost_usd"]) and "estimated" not in row["detail"]


def test_a_critique_without_token_counts_is_estimated_and_says_so(no_key, google, take, monkeypatch, isolated):  # noqa: F811
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    r = srv.critique_take(take)
    assert r["cost_usd"] == pytest.approx((2 * 32 * 2.0 + 1500 * 12.0) / 1e6) and "estimated" in r["cost_note"]
    assert [(x["usd"], x["detail"]["estimated"]) for x in ledger(isolated)] == [(r["cost_usd"], True)]


def test_the_daily_limit_stops_a_critique(no_key, google, take, monkeypatch, isolated):  # noqa: F811
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    C.record_spend("lyria", "lyria-4", 1.99)
    with pytest.raises(Exception, match="SpendLimitReached"):
        srv.critique_take(take)
    assert google.sent == [] and len(ledger(isolated)) == 1
    assert srv.critique_take(take, use_gemini=False)["model"] == GP.DSP_CRITIC, "measuring costs nothing"


def test_a_critique_that_fails_is_accounted_for_too(no_key, google, take, monkeypatch, isolated):  # noqa: F811
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    answers(monkeypatch, google, text="")
    with pytest.raises(Exception, match="returned no text"):
        srv.critique_take(take)
    genai = pytest.importorskip("google.genai")
    for error in (RuntimeError("500"), type("ReadTimeout", (Exception,), {})("slow")):
        def fail(self, error=error, **_request):
            raise error
        monkeypatch.setattr(genai.Client, "generate_content", fail)
        with pytest.raises(Exception, match=type(error).__name__):
            srv.critique_take(take)
    estimate = pytest.approx((2 * 32 * 2.0 + 1500 * 12.0) / 1e6)
    assert [x["usd"] for x in ledger(isolated)] == [estimate, 0.0, estimate], "answered, refused, and a wait that may be billed"
