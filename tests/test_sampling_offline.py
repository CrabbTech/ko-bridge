"""generate_sounds from the words to the library records, against a client that answers with synthesised audio: the exact
request, the prompt of each kind, the cuts, the measurements, the refusal, the spend ledger and its limit. No request
leaves the process and the device is not involved."""
import base64
import io
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from ko_bridge import config as C
from ko_bridge import gemini_producer as GP
from ko_bridge import library as L
from ko_bridge import loops
from ko_bridge import sampling as S

SR = 48000


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """A home of the test's own, no key in the environment and no secrets file consulted."""
    folder = tmp_path / "home"
    monkeypatch.setattr(C, "HOME", str(folder))
    monkeypatch.setattr(C, "SECRETS_FILES", (str(folder / "secrets.env"),))
    monkeypatch.setattr(C, "_SECRETS_REPORT", {"file": None, "loaded": [], "already_set": [], "skipped_lines": 0})
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return folder


# ----------------------------------------------------------------------------- synthetic pieces

def tone(freq, seconds, tau=None, amp=0.3):
    t = np.arange(int(seconds * SR)) / SR
    x = sum(np.sin(2 * np.pi * freq * k * t) / k for k in (1, 2, 3))
    env = np.minimum(1.0, t / 0.004) * (np.exp(-t / tau) if tau else np.minimum(1.0, (seconds - t) / 0.01))
    return amp * x * env


def place(sounds, seconds):
    x = np.zeros(int(seconds * SR))
    for start, s in sounds:
        a = int(start * SR)
        s = s[: len(x) - a]
        x[a: a + len(s)] += s
    return x


FREQS = (220.0, 277.2, 349.2, 440.0, 554.4, 698.5)


def gapped(count=6):
    """A 1 s tone, 1 s of silence, and so on."""
    return place([(0.5 + 2.0 * i, tone(FREQS[i % 6], 1.0)) for i in range(count)], 0.5 + 2.0 * count)


def ringing(count=8, every=1.5):
    """Chords struck every 1.5 s that ring for longer than that."""
    chords = [sum(tone(f * r, 6.0, tau=1.5, amp=0.12) for r in (1.0, 1.25, 1.5)) for f in (220.0, 196.0, 174.6, 246.9)]
    return place([(0.2 + every * i, chords[i % 4]) for i in range(count)], 0.2 + every * count)


def bursts(bpm=90.0, count=32, tau=0.03):
    rng = np.random.default_rng(5)
    beat = 60.0 / bpm
    n = int(0.3 * SR)
    hits = []
    for i in range(count):
        noise = rng.uniform(-1, 1, n) * np.exp(-np.arange(n) / (tau * (1 + i % 4) * SR))
        hits.append((0.1 + beat * i, 0.8 * noise))
    return place(hits, 0.1 + beat * count)


def drone(seconds=40.0):
    t = np.arange(int(seconds * SR)) / SR
    return 0.2 * np.sin(2 * np.pi * 110.0 * t) * (1 + 0.6 * np.sin(2 * np.pi * t / 23.0)) + 0.1 * (t / seconds) * np.sin(2 * np.pi * 1760.0 * t)


# ----------------------------------------------------------------------------- the fake client

class FakeClient:
    """interactions.create answers with a completed interaction around `x`, or raises `error`."""

    def __init__(self, x=None, error=None, text="Calm Piece. " + "The model describes what it made. " * 40, **override):
        self.requests, self.error, self.override, self.text = [], error, override, text
        if x is not None:
            buf = io.BytesIO()
            sf.write(buf, np.stack([x, x], axis=1).astype(np.float32), SR, format="WAV", subtype="PCM_16")
            self.data = base64.b64encode(buf.getvalue()).decode()
        self.interactions = SimpleNamespace(create=self.create)

    def create(self, **request):
        self.requests.append(request)
        if self.error:
            raise self.error
        fields = {"id": "int-123", "status": "completed", "output_text": self.text, "steps": [],
                  "output_audio": SimpleNamespace(type="audio", mime_type="audio/wav", data=getattr(self, "data", None))}
        return SimpleNamespace(**{**fields, **self.override})


class BadRequestError(Exception):
    """Shaped like the SDK's: a status code, and the parsed body with the reason."""
    status_code = 400

    def __init__(self, code="recitation"):
        super().__init__("Error code: 400")
        self.body = {"error": {"message": "Request blocked due to copyright/recitation content. Please modify your input and retry.", "code": code}}


def ledger(home):
    path = home / "spend.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


# ----------------------------------------------------------------------------- the request

def test_the_request_and_the_client_options(monkeypatch):
    genai = pytest.importorskip("google.genai", reason="the gemini extra is not installed (uv sync --extra gemini)")
    fake, made = FakeClient(gapped()), []
    monkeypatch.setattr(genai, "Client", lambda **kw: made.append(kw) or fake)
    monkeypatch.setenv("GEMINI_API_KEY", "a-test-key")
    res = S.generate_sounds("a glass bell", "notes")
    options = made[0]["http_options"]
    assert made[0]["api_key"] == "a-test-key" and options.api_version == "v1beta" and options.timeout == 300_000
    assert fake.requests == [{"model": "lyria-4", "input": res["prompt"], "response_format": {"type": "audio", "mime_type": "audio/wav"}}]
    GP._get_client()
    assert made[1] == {"api_key": "a-test-key"}, "other callers get the client without options"


def test_without_a_key_nothing_is_sent(home):
    with pytest.raises(GP.GeminiUnavailable, match="GEMINI_API_KEY"):
        S.generate_sounds("a glass bell", "notes")
    assert ledger(home) == []


@pytest.mark.parametrize("kind", ["notes", "phrases", "hits", "loop", "texture"])
def test_prompt_of_each_kind(kind):
    prompt = S.build_prompt("a felt piano", kind, bpm=90, bars=4, key="E minor", seconds=60)
    assert prompt.startswith("Not a song: a felt piano. " + S.SENTENCES[kind].format(bars=4, bpm="90"))
    assert "In E minor." in prompt and prompt.count("90 BPM") == 1 and prompt.endswith("Instrumental only, no vocals. About 60 seconds.")
    bare = S.build_prompt("a felt piano.", kind, bpm=90 if kind == "loop" else None, bars=2, vocals=True)
    assert bare == "Not a song: a felt piano. " + S.SENTENCES[kind].format(bars=2, bpm="90")


def test_prompt_sentences_say_what_each_kind_needs():
    assert "silence" in S.SENTENCES["notes"] and "silence" in S.SENTENCES["phrases"]
    assert "sparse solo performance" in S.SENTENCES["hits"] and "one at a time" not in S.SENTENCES["hits"].lower()
    assert "4/4" in S.SENTENCES["loop"] and "downbeat" in S.SENTENCES["loop"] and "no beat" in S.SENTENCES["texture"]


def test_verbatim_sends_the_brief_alone():
    fake = FakeClient(ringing())
    res = S.generate_sounds("  My own words, as they are", "notes", key="E minor", seconds=10, verbatim=True, client=fake)
    assert fake.requests[0]["input"] == res["prompt"] == "  My own words, as they are"
    assert res["cut"]["mode"] == "events", "the kind still decides the cutting"
    assert not any("Silence was asked" in s for s in res["asked_vs_measured"]), "a verbatim prompt did not ask for silence"


@pytest.mark.parametrize("bad", [{"kind": "songs"}, {"brief": "  "}, {"max_sounds": 0}, {"max_sounds": S.MAX_SOUNDS + 1}, {"bpm": 0}, {"seconds": -1}])
def test_bad_arguments_cost_nothing(home, bad):
    fake = FakeClient(gapped())
    with pytest.raises(ValueError):
        S.generate_sounds(**{"brief": "a bell", "kind": "notes", "client": fake, **bad})
    assert fake.requests == [] and ledger(home) == []


# ----------------------------------------------------------------------------- failures and money

def test_a_refusal_explains_itself_and_charges_and_indexes_nothing(home):
    fake = FakeClient(error=BadRequestError())
    with pytest.raises(GP.LyriaError) as e:
        S.generate_sounds("kick, silence, snare", "hits", client=fake)
    text = str(e.value)
    assert "refused the prompt" in text and "'recitation'" in text and "not billed" in text and "pricing page" in text
    assert "isolated single hits" in text and "sparse solo performance" in text
    assert C.spend_total() == 0.0 and [(r["usd"], r["detail"]["refused"]) for r in ledger(home)] == [(0.0, "recitation")]
    assert not L.Library().records and not (home / "library" / "wav").exists()
    with pytest.raises(GP.LyriaRefused) as other:
        GP.request_lyria("x", client=FakeClient(error=BadRequestError("safety")))
    assert other.value.code == "safety" and "isolated" not in str(other.value)


@pytest.mark.parametrize("client, says, usd", [
    (FakeClient(status="failed"), "status 'failed'", GP.LYRIA_PRICE_USD),
    (FakeClient(output_audio=None), "no audio block", GP.LYRIA_PRICE_USD),
    (FakeClient(output_audio=SimpleNamespace(mime_type="audio/wav", data=base64.b64encode(b"not audio" * 50).decode())), "could not be decoded", GP.LYRIA_PRICE_USD),
    (FakeClient(error=ConnectionError("offline")), "ConnectionError: offline", 0.0),
    (FakeClient(error=TimeoutError("300 s")), "TimeoutError", GP.LYRIA_PRICE_USD),
])
def test_other_failures_are_named_and_counted_when_they_may_be_billed(client, says, usd):
    with pytest.raises(GP.LyriaError, match=says):
        GP.request_lyria("a bell", client=client)
    assert C.spend_total() == pytest.approx(usd) and not L.Library().records


def test_error_text_does_not_carry_the_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "a-secret-value")
    with pytest.raises(GP.LyriaError) as e:
        GP.request_lyria("a bell", client=FakeClient(error=RuntimeError("bad header a-secret-value")))
    assert "a-secret-value" not in str(e.value)


def test_audio_in_the_steps_of_an_older_response_is_read():
    fake = FakeClient(gapped(2))
    audio = SimpleNamespace(type="audio", mime_type="audio/wav", data=fake.data)
    fake.override = {"output_audio": None, "steps": [SimpleNamespace(type="model_output", content=[audio])]}
    piece = GP.request_lyria("a bell", client=fake)
    assert piece["samplerate"] == SR and piece["audio"].dtype == np.float32 and piece["audio"].shape == (int(4.5 * SR), 2)


def test_mp3_audio_is_decoded():
    buf = io.BytesIO()
    sf.write(buf, np.stack([gapped(2)] * 2, axis=1), SR, format="MP3")
    fake = FakeClient(output_audio=SimpleNamespace(type="audio", mime_type="audio/mpeg", data=base64.b64encode(buf.getvalue()).decode()))
    piece = GP.request_lyria("a bell", client=fake)
    assert piece["mime_type"] == "audio/mpeg" and len(piece["audio"]) / SR == pytest.approx(4.5, abs=0.1)


def test_the_ledger_counts_today_and_in_total(home):
    C.record_spend("lyria", "lyria-4", 0.10, {"for": "test"})
    C.record_spend("lyria", "lyria-4", 0.0, {"refused": "recitation"})
    with open(home / "spend.jsonl", "a") as f:
        f.write(json.dumps({"time": "2001-01-01 10:00:00", "kind": "lyria", "model": "lyria-4", "usd": 5.0, "detail": None}) + "\n" + '{"time": "20')
    assert C.spend_today() == pytest.approx(0.10) and C.spend_total() == pytest.approx(5.10)
    assert set(json.loads((home / "spend.jsonl").read_text().splitlines()[0])) == {"time", "kind", "model", "usd", "detail"}


def test_the_limit_refuses_before_the_request(home):
    fake = FakeClient(gapped(2))
    C.write_json(C.file_path("config.json"), {"daily_spend_limit_usd": 0.3})
    for _ in range(3):
        GP.request_lyria("a bell", client=fake)          # three times 0.10 is exactly the limit
    with pytest.raises(C.SpendLimitReached) as e:
        S.generate_sounds("a bell", "notes", client=fake)
    assert len(fake.requests) == 3 and len(ledger(home)) == 3
    assert "$0.30 was already spent today" in str(e.value) and "limit of $0.30" in str(e.value) and "daily_spend_limit_usd" in str(e.value)
    assert C.Config().daily_spend_limit_usd == 2.0


# ----------------------------------------------------------------------------- cutting

def test_notes_with_silence_between_them():
    res = S.generate_sounds("a warm felt piano note", "notes", client=FakeClient(gapped()))
    assert res["cut"] == {"mode": "notes", "candidates": 6, "kept": 6, "left_out_alike": 0}
    assert [s["start_s"] for s in res["sounds"]] == pytest.approx([0.5 + 2.0 * i for i in range(6)], abs=0.02)
    assert all(s["seconds"] == pytest.approx(1.0, abs=0.03) for s in res["sounds"])
    assert [s["pitch"] for s in res["sounds"]] == ["A3", "C#4", "F4", "A4", "C#5", "F5"]
    assert res["asked_vs_measured"] == []
    assert res["measured"]["silence_gaps"] == 5 and res["measured"]["median_gap_s"] == pytest.approx(1.0, abs=0.03)
    assert res["measured"]["share_under_minus_40_dbfs"] == pytest.approx(0.52, abs=0.02)
    assert res["cost_usd"] == 0.10 and res["spend_today_usd"] == 0.10 and res["model"] == "lyria-4" and res["interaction_id"] == "int-123"
    assert len(res["model_description_claim"]) == 300


def test_notes_that_ring_into_each_other_are_cut_at_their_onsets():
    res = S.generate_sounds("electric piano chords", "notes", client=FakeClient(ringing()))
    assert res["cut"] == {"mode": "events", "candidates": 8, "kept": 8, "left_out_alike": 0, "ended_by_next_onset": 7, "kept_ended_by_next_onset": 7}
    starts = [s["start_s"] for s in res["sounds"]]
    assert starts == pytest.approx([0.2 + 1.5 * i for i in range(8)], abs=0.02)
    assert all(s["seconds"] == pytest.approx(1.5, abs=0.03) for s in res["sounds"])
    assert any("Silence was asked for" in s and "8 sounds have only 0 gaps" in s for s in res["asked_vs_measured"])
    by_silence = L.Library().extract_sounds(res["piece"]["path"], mode="notes")
    assert by_silence["candidates"] == 1, "the silence cutter hears one long sound"


def test_events_end_where_the_sound_has_died_and_at_the_limit(tmp_path):
    x = place([(0.0, tone(220, 3.0, tau=0.1)), (3.0, tone(330, 9.0, tau=20.0)), (12.0, tone(440, 0.1))], 13.0)
    sf.write(tmp_path / "events.wav", x, SR)
    lib = L.Library()
    cuts = lib.extract_sounds(str(tmp_path / "events.wav"), mode="events")["cuts"]
    assert [c["start_s"] for c in cuts] == pytest.approx([0.0, 3.0], abs=0.02), "a sound at the very start counts, one under 0.25 s does not"
    assert cuts[0]["seconds"] == pytest.approx(0.1 * np.log(10 ** (36 / 20)), abs=0.05) and cuts[1]["seconds"] == pytest.approx(6.0, abs=0.01)
    assert lib.extract_sounds(str(tmp_path / "events.wav"), mode="events", max_seconds=2.0)["cuts"][1]["seconds"] == pytest.approx(2.0, abs=0.01)


def test_phrases():
    phrase = np.concatenate([tone(f, 0.4) for f in (220, 330, 262)])
    x = place([(0.3, phrase), (3.0, phrase[: int(0.8 * SR)]), (5.5, np.concatenate([phrase, phrase]))], 9.0)
    res = S.generate_sounds("a sung ad-lib", "phrases", vocals=True, client=FakeClient(x))
    assert res["cut"]["mode"] == "phrases" and [s["start_s"] for s in res["sounds"]] == pytest.approx([0.3, 3.0, 5.5], abs=0.02)
    assert [s["seconds"] for s in res["sounds"]] == pytest.approx([1.2, 0.8, 2.4], abs=0.03) and res["asked_vs_measured"] == []


def test_hits_and_their_tempo():
    res = S.generate_sounds("a dusty drum kit", "hits", bpm=90, client=FakeClient(bursts()))
    assert res["cut"]["mode"] == "hits" and res["cut"]["candidates"] == 32 and 3 <= len(res["sounds"]) <= 12
    beat = 60.0 / 90.0
    for s in res["sounds"]:
        offset = (s["start_s"] - 0.1) / beat
        assert abs(offset - round(offset)) * beat < 0.02, "every cut starts on a stroke"
    assert res["measured"]["tempo_bpm"] == pytest.approx(90, rel=0.01) and not {"key_estimate_rough", "pitches_of_cuts"} & set(res["measured"])
    assert res["asked_vs_measured"] == []


def test_every_stroke_is_a_whole_hit(tmp_path):
    """Strokes placed so that many onsets fall one frame early, where the level is still near silence."""
    sf.write(tmp_path / "strokes.wav", bursts(), SR)
    res = L.Library().extract_sounds(str(tmp_path / "strokes.wav"), mode="hits", max_sounds=48, alike_kept=48)
    assert res["candidates"] == res["kept"] == 32 and res["left_out_alike"] == 0
    for i, cut in enumerate(res["cuts"]):
        audible = min(0.3, 0.03 * (1 + i % 4) * np.log(10 ** (36 / 20)))        # until the decay has fallen 36 dB
        assert cut["start_s"] <= 0.1 + i / 1.5 + 0.001 and cut["start_s"] + cut["seconds"] >= 0.1 + i / 1.5 + audible - 0.015


def stroke(freq, seconds, tau, seed=0):
    """A struck sound of one brightness: a sine with a little noise, faded out at its end."""
    t = np.arange(int(seconds * SR)) / SR
    x = np.sin(2 * np.pi * freq * t) + 0.02 * np.random.default_rng(seed).uniform(-1, 1, len(t))
    return 0.8 * x * np.exp(-t / tau) * np.minimum(1.0, t / 0.001) * np.minimum(1.0, (seconds - t) / 0.005)


ROOMY = [(2.0, 200.0, 0.05), (2.9, 3000.0, 0.02), (9.0, 800.0, 0.1), (15.0, 5000.0, 0.06), (15.8, 300.0, 0.12), (21.0, 1500.0, 0.03)]


def dense():
    """24 s of strokes about 0.12 s apart, each still ringing when the next one comes, but for six that have room."""
    hits = [(start, stroke(freq, 0.75, tau)) for start, freq, tau in ROOMY]
    clear = [0.2] + [start for start, _f, _tau in ROOMY] + [24.0]
    for a, b in zip(clear, clear[1:]):
        a = a if a == 0.2 else a + 0.75
        count = round((b - a) / 0.12)
        hits += [(a + (b - a) * i / count, stroke((400.0, 900.0, 2000.0)[i % 3], (b - a) / count, 0.05, seed=i)) for i in range(count)]
    return place(hits, 24.0)


def test_whole_strokes_are_chosen_from_a_dense_performance(tmp_path):
    sf.write(tmp_path / "dense.wav", dense(), SR)
    cut = lambda n: L.Library().extract_sounds(str(tmp_path / "dense.wav"), mode="hits", max_sounds=n, alike_kept=3)  # noqa: E731
    res = cut(6)
    assert [c["start_s"] for c in res["cuts"]] == pytest.approx([start for start, _f, _tau in ROOMY], abs=0.01), "all six with room, in the piece's order"
    assert all(c["ended_by"] == "decay" and c["room_s"] >= 0.7 and c["seconds"] < c["room_s"] for c in res["cuts"])
    assert res["candidates"] > 100 and res["ended_by_next_onset"] >= res["candidates"] - 10 and res["kept_ended_by_next_onset"] == 0
    more = cut(9)
    assert {c["start_s"] for c in res["cuts"]} < {c["start_s"] for c in more["cuts"]} and more["kept"] == 9, "then the strokes that were cut off"
    late = [c for c in more["cuts"] if c["ended_by"] == "next_onset"]
    assert more["kept_ended_by_next_onset"] == len(late) >= 2 and all(c["seconds"] == pytest.approx(c["room_s"] + 0.002, abs=0.001) for c in late)


@pytest.mark.parametrize("mode", ["hits", "events"])
def test_the_kept_strokes_span_what_the_piece_holds(tmp_path, mode):
    """Every stroke is whole: 30 much the same and loud, and four quieter ones unlike them and each other."""
    odd = {12: (150.0, 0.12), 20: (6000.0, 0.08), 27: (400.0, 0.14), 33: (2500.0, 0.08)}
    x = place([(0.2 + 1.0 * i, 0.5 * stroke(odd[i][0], 0.9, odd[i][1]) if i in odd else stroke(900.0, 0.9, 0.07, seed=i)) for i in range(34)], 34.5)
    sf.write(tmp_path / "varied.wav", x, SR)
    res = L.Library().extract_sounds(str(tmp_path / "varied.wav"), mode=mode, max_sounds=8, alike_kept=3)
    places = [int(c["start_s"]) for c in res["cuts"]]
    assert res["candidates"] == 34 and res["ended_by_next_onset"] == 0 and places == sorted(places)
    assert set(odd) <= set(places), "each unlike stroke is taken, though the others are louder"
    if mode == "hits":
        assert len(places) == 7 and res["left_out_alike"] == 27, "three of the thirty that are alike"
    else:
        assert len(places) == 8 and min(places) < 9 and max(np.diff(places)) < 13, "events may be alike, and are spread over the piece"


def test_the_floor_is_30_db_under_the_loudest_stroke(tmp_path):
    levels = (0.0, -20.0, -27.0, -33.0)          # the loudest peaks at -6 dBFS
    x = place([(0.2 + i, 0.6 * 10 ** (db / 20) * stroke(300.0 * 2 ** i, 0.9, 0.08)) for i, db in enumerate(levels)], 4.5)
    sf.write(tmp_path / "quiet.wav", x, SR, subtype="FLOAT")
    assert [int(c["start_s"]) for c in L.Library().extract_sounds(str(tmp_path / "quiet.wav"), mode="hits")["cuts"]] == [0, 1, 2]


def test_what_ended_a_cut(tmp_path):
    x = place([(0.2, stroke(500.0, 0.5, 0.08)), (1.2, 0.3 * stroke(500.0, 0.3, 0.3)), (1.5, stroke(900.0, 3.0, 9.0)), (5.0, stroke(700.0, 1.0, 9.0))], 5.5)
    sf.write(tmp_path / "ends.wav", x, SR)
    for mode in ("hits", "events"):
        res = L.Library().extract_sounds(str(tmp_path / "ends.wav"), mode=mode, max_seconds=2.0)
        assert [c["ended_by"] for c in res["cuts"]] == ["decay", "next_onset", "limit", "piece_end"], mode
        assert [c["room_s"] for c in res["cuts"]] == pytest.approx([1.0, 0.3, 3.5, 0.5], abs=0.03) and res["ended_by_next_onset"] == res["kept_ended_by_next_onset"] == 1
    assert "ended_by_next_onset" not in L.Library().extract_sounds(str(tmp_path / "ends.wav"), mode="notes")


def test_rows_give_the_room_and_the_level_only_when_it_differs():
    limited = S.generate_sounds("congas", "hits", max_sounds=6, client=FakeClient(np.clip(1.5 * dense(), -0.5, 0.5)))
    assert all("peak_dbfs_in_piece" not in s and s["room_s"] >= 0.7 for s in limited["sounds"])
    assert limited["cut"]["kept_ended_by_next_onset"] == 0 and limited["cut"]["ended_by_next_onset"] > 100
    toms = place([(0.5 + i, tone(110.0 * 2 ** (i / 3), 0.5, tau=0.1) * (1 - 0.1 * i)) for i in range(6)], 6.5)
    assert len({s["peak_dbfs_in_piece"] for s in S.generate_sounds("toms", "hits", client=FakeClient(toms))["sounds"]}) > 1
    assert all("room_s" not in s for s in S.generate_sounds("a bell", "notes", client=FakeClient(gapped()))["sounds"]), "cut on silence, not at onsets"


@pytest.mark.parametrize("name, kick", [
    ("60 Hz with its harmonics", tone(60.0, 0.9, tau=0.2, amp=0.5)),
    ("a 40 Hz sine", 0.8 * np.sin(2 * np.pi * 40.0 * np.arange(int(0.9 * SR)) / SR) * np.exp(-np.arange(int(0.9 * SR)) / (0.4 * SR))),
])
def test_a_low_kick_is_one_stroke(tmp_path, name, kick):
    """The 5 ms frames of the onset detector are shorter than one cycle, so the waveform itself looked like onsets 65 to 80 ms apart."""
    kick = kick * np.minimum(1.0, np.arange(len(kick))[::-1] / (0.05 * SR))
    hat = 0.2 * np.random.default_rng(2).uniform(-1, 1, 2400) * np.exp(-np.arange(2400) / (0.01 * SR))
    sf.write(tmp_path / "kicks.wav", place([(0.3 + 1.1 * i, kick) for i in range(5)], 6.0), SR)
    res = L.Library().extract_sounds(str(tmp_path / "kicks.wav"), mode="hits", max_sounds=48, alike_kept=48)
    assert res["candidates"] == 5, f"{name}: cuts of {sorted({c['seconds'] for c in res['cuts']})} s"
    assert [c["start_s"] for c in res["cuts"]] == pytest.approx([0.3 + 1.1 * i for i in range(5)], abs=0.012) and all(c["seconds"] > 0.6 for c in res["cuts"])
    sf.write(tmp_path / "close.wav", place([(0.3 + 0.3 * i, kick) for i in range(5)] + [(2.2, kick), (2.5, hat)], 4.0), SR)
    close = L.Library().extract_sounds(str(tmp_path / "close.wav"), mode="hits", max_sounds=48, alike_kept=48)
    assert [c["start_s"] for c in close["cuts"]] == pytest.approx([0.3, 0.6, 0.9, 1.2, 1.5, 2.2, 2.5], abs=0.015), "a new kick, or a hat, over one that still rings"


def test_alike_cuts(tmp_path):
    lib = L.Library()

    def cut(x, **kw):
        sf.write(tmp_path / "alike.wav", x, SR)
        res = lib.extract_sounds(str(tmp_path / "alike.wav"), **kw)
        return res["kept"], res["left_out_alike"]

    tones = place([(0.5 + 2.0 * i, tone(220.0 * 2 ** (i / 6), 1.0)) for i in range(5)], 10.5)
    assert cut(tones, mode="notes") == (5, 0), "equal lengths a whole tone apart are different notes"
    same = place([(0.5 + 2.0 * i, tone(220.0, 1.0)) for i in range(5)], 10.5)
    assert cut(same, mode="notes") == (1, 4) and cut(same, mode="notes", alike_kept=2) == (2, 3)
    noise = [np.random.default_rng(i).uniform(-0.5, 0.5, SR) for i in range(5)]
    assert cut(place([(0.5 + 2.0 * i, n) for i, n in enumerate(noise)], 10.5), mode="notes") == (1, 4), "unpitched: length and brightness decide"


def test_generated_kinds_keep_a_few_takes_of_the_same_sound():
    same = place([(0.5 + 2.0 * i, tone(220.0, 1.0) * (1 - 0.05 * i)) for i in range(5)], 10.5)
    assert S.generate_sounds("a bell", "notes", client=FakeClient(same))["cut"] == {"mode": "notes", "candidates": 5, "kept": 2, "left_out_alike": 3}
    assert S.generate_sounds("a riff", "phrases", client=FakeClient(same))["cut"]["kept"] == 2
    toms = place([(0.5 + i, tone(110.0, 0.5, tau=0.1) * (1 - 0.05 * i)) for i in range(6)], 6.5)
    assert S.generate_sounds("a floor tom", "hits", client=FakeClient(toms))["cut"] == {"mode": "hits", "candidates": 6, "kept": 3, "left_out_alike": 3,
                                                                                            "ended_by_next_onset": 0, "kept_ended_by_next_onset": 0}


def test_the_best_loops_are_saved_beside_the_piece():
    res = S.generate_sounds("a dusty drum loop", "loop", bpm=100, bars=2, client=FakeClient(bursts(bpm=90.0)))
    assert res["sounds"] == [] and "cut" not in res and not L.Library().records
    assert res["loops"] and all(p["seconds"] == pytest.approx(8 * 60 / 90, rel=0.01) and "score" in p for p in res["loops"]), "bars at the measured tempo"
    stem = res["piece"]["path"][:-4]
    assert [p["path"] for p in res["loops"]] == [f"{stem}-loop{n}.wav" for n in (1, 2, 3)]
    piece, _ = sf.read(res["piece"]["path"], always_2d=True)
    for p in res["loops"]:
        x, sr = sf.read(p["path"], always_2d=True)
        assert sr == SR and x.shape[1] == 2 and len(x) / SR == pytest.approx(p["seconds"] + 0.008, abs=0.001), "the window and 8 ms before its attack"
        a = int(round((p["start_s"] - 0.008) * SR))
        assert np.allclose(x[1000:20000], piece[a + 1000: a + 20000], atol=1e-3)
    assert f'chop_sample(wav_path="{stem}-loop1.wav", source_bpm=' in res["next"] and "mono" not in res["next"]
    assert res["measured"]["tempo_bpm"] == pytest.approx(90, rel=0.01)
    assert any(s.startswith("100 BPM was asked for") and f"measures {res['measured']['tempo_bpm']:g} BPM" in s for s in res["asked_vs_measured"])


def test_a_loop_without_a_tempo_uses_the_configured_one():
    fake = FakeClient(bursts(bpm=120.0))
    S.generate_sounds("a drum loop", "loop", client=fake)
    assert "2 bars at 120 BPM in 4/4" in fake.requests[0]["input"]


def test_texture_windows_do_not_overlap_and_differ():
    x = drone()
    res = S.generate_sounds("a slow drone", "texture", max_sounds=4, client=FakeClient(x))
    starts = [s["start_s"] for s in res["sounds"]]
    assert res["cut"] == {"mode": "windows", "candidates": 10, "kept": 4, "left_out_alike": 0} and all(s["seconds"] == pytest.approx(4.0) for s in res["sounds"])
    assert all(b - a >= 4.0 for a, b in zip(starts, starts[1:]))
    level = [20 * np.log10(np.sqrt(np.mean(x[int(a * SR): int((a + 4) * SR)] ** 2))) for a in starts]
    assert max(level) - min(level) > 6.0, "the loud and the quiet stretch are both taken"
    assert res["asked_vs_measured"] == []
    assert len(S.generate_sounds("a slow drone", "texture", client=FakeClient(x))["sounds"]) == 10, "as many as fit"


def test_silence_yields_no_sounds_and_says_what_to_do():
    res = S.generate_sounds("a bell", "notes", client=FakeClient(np.zeros(5 * SR)))
    assert res["sounds"] == [] and "extract_sounds" in res["next"] and os.path.isfile(res["piece"]["path"])
    assert res["measured"]["key_estimate_rough"] is None and res["measured"]["pitches_of_cuts"] == {}


# ----------------------------------------------------------------------------- records, names, search

def test_records_carry_where_they_came_from_and_are_found_by_the_brief():
    brief = "a Wurlitzer struck softly in a tiled stairwell, close microphones, no reverb added after the recording was made"
    res = S.generate_sounds(brief, "notes", client=FakeClient(gapped()))
    lib = L.Library()
    assert set(lib.records) == {s["id"] for s in res["sounds"]}, "the piece itself is not a record"
    for s in res["sounds"]:
        rec = lib.get(s["id"])
        assert rec["description"] == brief and rec["category"] == "note" and rec["label_source"] == "brief" and "note" in rec["labels"]
        assert {"generated", "notes"} <= set(rec["user_tags"])
        assert all(part in rec["source"]["origin"] for part in ("lyria-4", "int-123", res["piece"]["path"]))
    found = lib.search(query="stairwell")
    assert len(found) == 6 and found[0]["description"] == brief[:80]
    assert lib.search(query="submarine") == []
    lib.reanalyze_local()
    again = lib.get(res["sounds"][0]["id"])
    assert again["description"] == brief and again["category"] == "note" and again["label_source"] == "brief", "kept when the library is rebuilt"


def test_generations_that_end_together_all_reach_the_library():
    clients = [FakeClient(gapped() * g) for g in (1.0, 0.9, 0.8, 0.7)]
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda c: S.generate_sounds("a bell", "notes", client=c), clients))
    assert len({r["piece"]["path"] for r in results}) == 4, "no piece overwrites another"
    assert {s["id"] for r in results for s in r["sounds"]} == set(L.Library().records) and C.spend_today() == pytest.approx(0.40)


def test_a_sound_loaded_onto_the_device_keeps_what_is_known_about_it():
    sound = S.generate_sounds("a tiled stairwell bell", "notes", client=FakeClient(gapped()))["sounds"][0]
    lib = L.Library()
    rec, pcm = lib.get(sound["id"]), (tone(220, 0.5) * 32767).astype("<i2").tobytes()
    lib.note_upload(600, pcm, SR, 1, "old", None)
    lib.tag(600, add=["old-tag"])
    slot = lib.note_upload(600, pcm, SR, 1, rec["name"], rec["source"]["path"], source_record=rec)
    assert slot["slot"] == 600 and slot["source"]["kind"] == "upload" and slot["source"]["origin"] == rec["source"]["origin"]
    assert all(slot[k] == rec[k] for k in ("description", "category", "label_source", "user_tags"))
    assert L.Library().search(query="stairwell", on_device=True)[0]["slot"] == 600
    plain = lib.note_upload(601, pcm, SR, 1, "old snare", None)
    assert plain["category"] == "snare" and plain["user_tags"] == [] and "description" not in plain and "origin" not in plain["source"]


def test_generated_categories_are_in_the_vocabulary():
    assert set(S.CATEGORY.values()) <= set(L.Library().labels()["categories"])


@pytest.mark.parametrize("brief, name, first", [
    ("a warm felt piano", None, "warm felt 1"),
    ("an extraordinarily-long-first-word", None, "extraordinari 1"),
    ("Größe", None, "Groe 1"),
    ("日本", None, "note 1"),
    ("a bell", "The Bells of St Mary", "Bells of St 1"),
])
def test_names_fit_the_device(brief, name, first):
    res = S.generate_sounds(brief, "notes", name=name, client=FakeClient(gapped()))
    names = [s["name"] for s in res["sounds"]]
    assert names[0] == first and len(set(names)) == 6 and all(len(n) <= 16 and n.isascii() for n in names)


def test_records_without_the_new_fields_are_labelled_as_before():
    lib = L.Library()
    named = lib.import_audio(tone(220, 0.5), SR, "old snare", {})
    plain = lib.import_audio(tone(330, 0.5), SR, "thing", {})
    assert (named["category"], named["label_source"]) == ("snare", "name") and plain["label_source"] == "guessed"
    assert "description" not in named and "description" not in L.Library.row(named)
    given = lib.import_audio(tone(440, 0.5), SR, "old snare", {}, category="bell", description="a bell")
    assert (given["category"], given["label_source"]) == ("bell", "given")


# ----------------------------------------------------------------------------- measuring

def cadence(*roots):
    """Major triads of plain sines, two seconds each."""
    t = np.arange(int(1.9 * SR)) / SR
    chords = [sum(0.1 * np.sin(2 * np.pi * 261.63 * 2 ** ((root + s) / 12) * t) for s in (0, 4, 7)) for root in roots]
    return place([(0.1 + 2.0 * i, c) for i, c in enumerate(chords)], 0.1 + 2.0 * len(roots))


def test_the_key_estimate_is_reported_and_contradicts_nobody():
    res = S.generate_sounds("chords", "notes", key="F# minor", client=FakeClient(cadence(0, 5, 7, 0)))
    assert res["measured"]["key_estimate_rough"] == "C major" and res["measured"]["key_correlation"] > 0.5 and "key" not in res["measured"]
    assert not any("F# minor" in s or "C major" in s for s in res["asked_vs_measured"])


def test_the_pitches_of_the_cuts_are_counted():
    """E minor, mostly its tonic; the noise at the end has no pitch to count."""
    notes = [tone(f, 1.0) for f in (164.8, 196.0, 329.6, 246.9, 164.8 * 2 ** (1 / 100), 493.9)] + [np.random.default_rng(3).uniform(-0.3, 0.3, SR)]
    x = place([(0.5 + 2.0 * i, n) for i, n in enumerate(notes)], 0.5 + 2.0 * len(notes))
    res = S.generate_sounds("a voice", "notes", key="E minor", client=FakeClient(x))
    pitches = res["measured"]["pitches_of_cuts"]
    assert pitches == {"E": 3, "B": 2, "G": 1} and list(pitches)[0] == "E" and len(res["sounds"]) == 7
    assert "pitches_of_cuts" not in S.generate_sounds("a drone", "texture", client=FakeClient(drone()))["measured"]
    assert "pitches_of_cuts" in S.GUIDE and "key_estimate_rough" in S.GUIDE


def test_a_short_piece_is_reported():
    ask = lambda seconds: S.generate_sounds("a bell", "notes", seconds=seconds, client=FakeClient(gapped()))["asked_vs_measured"]  # noqa: E731
    assert ask(15) == [] and any("60 seconds were asked for" in s and "12.5" in s for s in ask(60))


def test_too_short_for_a_key_is_said_and_not_nan():
    short = tone(220, 0.2)
    for res in (loops.estimate_key(short, SR), loops.bass_pitch_class(short, SR)):
        assert res["pc"] is None and "too short" in res["note"] and "nan" not in json.dumps(res).lower()
    assert not loops.chroma(short, SR).any()
    assert loops.estimate_key(tone(220, 2.0), SR)["pc"] is not None and "note" not in loops.bass_pitch_class(tone(110, 3.0), SR)


# ----------------------------------------------------------------------------- the result and the rest

def test_the_result_stays_small():
    x = np.concatenate([gapped(6) * g for g in (1.0, 0.8, 0.6, 0.5, 0.4)])
    for kind, piece in (("notes", ringing(40)), ("notes", x), ("hits", bursts(count=80)), ("texture", drone(120.0)), ("loop", bursts(count=80))):
        res = S.generate_sounds("a long description of a sound " * 10, kind, max_sounds=S.MAX_SOUNDS, bpm=90, key="E minor", seconds=300, client=FakeClient(piece))
        assert len(json.dumps(res)) < 6000, kind
        assert kind not in ("texture",) or len(res["sounds"]) == S.MAX_SOUNDS


def test_generate_lyria_stem_keeps_its_result(monkeypatch, home):
    fake = FakeClient(bursts(bpm=90.0))
    monkeypatch.setattr(GP, "_get_client", lambda *a, **k: fake)
    res = GP.generate_lyria_stem("soul loop", bpm=90, bars=2)
    assert {"wav_path", "full_wav_path", "source", "model", "interaction_id", "prompt", "mime_type", "samplerate", "channels", "generated_seconds", "seconds",
            "trimmed_from_s", "text"} <= set(res)
    assert res["model"] == res["source"] == "lyria-4" and "20 seconds" not in res["prompt"] and "Instrumental only, no vocals" in res["prompt"]
    assert res["seconds"] == pytest.approx(8 * 60 / 90, abs=0.01) and res["trimmed_from_s"] == pytest.approx(0.1, abs=0.01)
    assert res["full_wav_path"] == res["wav_path"][:-4] + "-full.wav" and sf.info(res["full_wav_path"]).frames == len(bursts(bpm=90.0))
    assert C.spend_today() == pytest.approx(0.10)


def test_sampling_never_imports_the_device_layer(home):
    code = "import sys, ko_bridge.sampling; print([m for m in ('ko_bridge.ep133', 'ko_bridge.midi', 'mido', 'sounddevice') if m in sys.modules])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env={**os.environ, "KO_BRIDGE_HOME": str(home)})
    assert out.stdout.strip() == "[]"


def test_the_guide_names_real_tools_and_every_kind():
    from ko_bridge import server as srv
    for tool in ("search_sounds", "job_status", "describe_library_sound", "find_similar_sounds", "forget_sound", "extract_sounds", "load_sound", "assign_pads",
                 "play_notes", "write_pattern", "chop_sample"):
        assert tool in S.GUIDE and callable(getattr(srv, tool))
    assert all(f"- {kind}:" in S.GUIDE for kind in S.SENTENCES) and "$0.10" in S.GUIDE
