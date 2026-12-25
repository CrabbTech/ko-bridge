"""The semantic layer without the network or the device: the vector store's round trip and cosine search, the corpus
walk and its staleness report, the incremental plan with its cost estimate, windowing of long audio, the embedder's
batching and cache through a fake request, the on-brief loop picker's blend, vibe distances per song position, the
script's dry run and its refusal without a key, and the MCP surface of the three tools with their fallbacks. No
request leaves the machine: the key is absent (conftest) and the API path is monkeypatched to fail loudly."""
from __future__ import annotations

import hashlib
import io
import json
import os
import runpy
import sys

import anyio
import numpy as np
import pytest
import soundfile as sf
from mcp import Client

from ko_bridge import config as C
from ko_bridge import embeddings as EMB
from ko_bridge import gemini_producer as GP
from ko_bridge import library as L
from ko_bridge import loops
from ko_bridge import server as srv

DIM = 8
SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "embed_sounds.py")


def _data(result):
    return result.structured_content if result.structured_content is not None else json.loads(result.content[0].text)


def fake_request(batch):
    """Deterministic 8-dimensional vectors: a text is hashed; audio is decoded and described by its level and shape, so
    windows of different loudness get different vectors and a text can be aimed at one of them."""
    out = []
    for it in batch:
        if "text" in it:
            h = hashlib.sha1(it["text"].encode()).digest()
            v = np.frombuffer(h[:DIM], dtype=np.uint8).astype(np.float32) - 128.0
            if "quiet" in it["text"]:
                v = np.array([0.0, 1.0, 0, 0, 0, 0, 0, 0], np.float32)
            if "loud" in it["text"]:
                v = np.array([1.0, 0.0, 0, 0, 0, 0, 0, 0], np.float32)
        else:
            x, sr = sf.read(io.BytesIO(it["audio"]), dtype="float32")
            assert sr == EMB.SEND_SAMPLERATE and x.ndim == 1, "payloads are mono at the send rate"
            assert len(x) >= EMB.MIN_SECONDS * sr and len(x) <= EMB.MAX_WINDOW_SECONDS * sr + 1
            rms = float(np.sqrt(np.mean(x ** 2)))
            v = np.array([rms, 1.0 - rms, float(np.mean(np.abs(x[: sr // 10]))), float(x.std()), 0.1, 0.1, 0.1, 0.1], np.float32)
        out.append(v.tolist())
    return out


@pytest.fixture(autouse=True)
def small_vectors(monkeypatch):
    """The fake answers in DIM dimensions; stores and embedders made in these tests take that as their default."""
    monkeypatch.setattr(EMB, "DIMENSION", DIM)


@pytest.fixture
def never_online(monkeypatch):
    """Any attempt at a real request is a test failure."""
    def boom(*_a, **_k):
        raise AssertionError("a test tried to build a Gemini client")
    monkeypatch.setattr(GP, "_get_client", boom)
    monkeypatch.setattr(EMB.Embedder, "_api_request", lambda self, batch: boom())


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A KO_BRIDGE_HOME with two library sounds (raw PCM), one imported WAV (a Lyria-style piece that became a library
    record), a loose WAV under library/wav that is not a record, and a song take with three positions and its record:
    only the three records belong to the corpus."""
    monkeypatch.setattr(C, "HOME", str(tmp_path))
    rng = np.random.default_rng(7)
    lib = L.Library()
    backup = tmp_path / "backups" / "20260101-000000" / "sounds"
    backup.mkdir(parents=True)
    for slot, seconds in ((1, 0.3), (2, 1.5)):
        x = (rng.uniform(-0.5, 0.5, int(seconds * 46875)) * np.exp(-np.arange(int(seconds * 46875)) / (0.05 * 46875))).astype(np.float32)
        pcm = (x * 32767).astype("<i2").tobytes()
        path = backup / f"{slot:03d}.pcm"
        path.write_bytes(pcm)
        lib.add_pcm(f"slot-{slot:03d}", pcm, 46875, 1, f"test sound {slot}", slot, {"kind": "device-backup", "path": str(path), "backup": "20260101-000000"})
    lib.save()
    wav_dir = tmp_path / "library" / "wav"
    wav_dir.mkdir(parents=True)
    sr = 44100
    piece = (rng.uniform(-0.3, 0.3, (int(6.0 * sr), 2))).astype(np.float32)
    sf.write(tmp_path / "lyria-test-piece.wav", piece, sr, subtype="PCM_16")
    lib.import_wav(str(tmp_path / "lyria-test-piece.wav"), tags=["lyria"], origin="test", name="test piece")
    sf.write(wav_dir / "loose-not-a-record.wav", piece[: sr], sr, subtype="PCM_16")
    takes = tmp_path / "takes"
    takes.mkdir()
    bpm, bars = 120.0, 1
    bar_s = 240.0 / bpm
    n = int(bar_s * 48000)
    sparse = np.zeros(n, np.float32)                                   # position 1: four short clicks, mostly silence
    for i in range(4):
        sparse[i * n // 4: i * n // 4 + 480] = 0.3
    square = (0.4 * np.sign(np.sin(2 * np.pi * 110 * np.arange(n) / 48000))).astype(np.float32)   # position 2: dense and loud
    noise = rng.uniform(-0.2, 0.2, n).astype(np.float32)                 # position 3: noise
    song = np.stack([np.concatenate([sparse, square, noise])] * 2, axis=1)
    sf.write(takes / "song-test.wav", song, 48000, subtype="PCM_16")
    info = {"take_id": "song-test", "wav": str(takes / "song-test.wav"), "samplerate": 48000, "kind": "song", "bpm": bpm, "song": [1, 2, 1],
            "positions": [{"position": i + 1, "scene": s, "bars": bars, "take_id": f"song-test-pos{i + 1}"} for i, s in enumerate((1, 2, 1))],
            "seconds": round(len(song) / 48000, 3), "peak_dbfs": -8.0}
    (takes / "song-test.json").write_text(json.dumps(info))
    notes = (rng.uniform(-0.2, 0.2, (48000, 2))).astype(np.float32)
    sf.write(takes / "notes-test.wav", notes, 48000, subtype="PCM_16")
    (takes / "notes-test.json").write_text(json.dumps({"take_id": "notes-test", "wav": str(takes / "notes-test.wav"), "kind": "notes", "seconds": 1.0}))
    return tmp_path


def test_store_round_trip_and_cosine_search(tmp_path):
    store = EMB.Store(str(tmp_path / "e.npz"))
    assert not store.exists and store.dimension == DIM
    store.put("slot-001", [1, 0, 0, 0, 0, 0, 0, 0], {"kind": "sound", "path": "/x/1.pcm"})
    store.put("slot-002", [0.7, 0.7, 0, 0, 0, 0, 0, 0], {"kind": "sound", "path": "/x/2.pcm"})
    store.put("take:a", [0, 1, 0, 0, 0, 0, 0, 0], {"kind": "take", "path": "/x/a.wav", "seconds": 90})
    store.put("take:a#w0", [0, 1, 0, 0, 0, 0, 0, 0], {"kind": "take", "parent": "take:a", "window": 0})
    store.put("slot-001", [0.99, 0.1, 0, 0, 0, 0, 0, 0], {"kind": "sound", "path": "/x/1.pcm"})   # an update replaces the row
    assert len(store.ids) == 4 and np.allclose(np.linalg.norm(store.vectors, axis=1), 1.0)
    store.save()
    again = EMB.Store.load(str(tmp_path / "e.npz"))
    assert again.exists and again.ids == store.ids and again.dimension == DIM and again.meta["model"] == EMB.MODEL
    hits = again.search([1, 0, 0, 0, 0, 0, 0, 0], limit=10)
    assert [h[0] for h in hits] == ["slot-001", "slot-002", "take:a"], "window rows are hidden, best first"
    assert hits[0][1] > hits[1][1] > hits[2][1]
    assert [h[0] for h in again.search([0, 1, 0, 0, 0, 0, 0, 0], kinds=("take",))] == ["take:a"]
    assert [h[0] for h in again.search([1, 0, 0, 0, 0, 0, 0, 0], keep=lambda rid, rec: rid != "slot-001")][0] == "slot-002"
    assert again.search([1, 0, 0, 0, 0, 0, 0, 0], exclude={"slot-001"}, limit=1)[0][0] == "slot-002"
    assert again.status()["by_kind"] == {"sound": 2, "take": 1} and again.status()["windows"] == 1
    again.drop("take:a")
    assert "take:a#w0" not in again.ids and len(again.ids) == 2
    with pytest.raises(EMB.EmbeddingError):
        again.put("bad", np.ones(3), {})


def test_windows_payloads_and_cost():
    assert EMB.windows(10.0) == [(0.0, 10.0)]
    w = EMB.windows(400.0)
    assert len(w) == 3 and all(abs(length - 400 / 3) < 1e-9 for _s, length in w) and w[-1][0] + w[-1][1] == pytest.approx(400.0)
    assert EMB.billed_seconds(0.2) == EMB.MIN_SECONDS and EMB.billed_seconds(361.0) == pytest.approx(361.0)
    x = np.zeros((int(0.25 * 46875), 2), np.float32)
    x[100, :] = 0.5
    p = EMB.payloads(x, 46875)
    assert len(p) == 1 and p[0][0] == (0.0, 0.25)
    y, sr = sf.read(io.BytesIO(p[0][1]), dtype="float32")
    assert sr == EMB.SEND_SAMPLERATE and y.ndim == 1 and len(y) == EMB.MIN_SECONDS * sr, "mono, resampled, padded to the minimum"
    assert abs(20 * np.log10(np.max(np.abs(y)))) < 1.5, "peak near -1 dBFS"
    cost = EMB.estimate(3337.4, texts=2)
    assert cost["usd_estimate"] == pytest.approx(3337.4 * EMB.USD_PER_AUDIO_SECOND, abs=1e-3) and cost["audio_tokens_estimate"] == round(3337.4 * 25)
    assert EMB.requests_needed([1.0] * 40) == 3, "16 contents per request"
    assert EMB.requests_needed([170.0, 170.0]) == 2, "two big payloads do not share a request"
    assert EMB.requests_needed([]) == 0


def test_the_price_is_googles():
    """$0.00016 for a second of audio and $0.20 for a million tokens of text, written out here and not taken from the code."""
    assert EMB.estimate(100.0)["usd_estimate"] == 0.016
    assert EMB.estimate(3600.0)["usd_estimate"] == 0.576, "an hour of audio"
    assert EMB.estimate(0.0, texts=25_000)["usd_estimate"] == 0.20, "a short text counts as 40 tokens"
    assert "$0.00016 per audio second" in EMB.estimate(1.0)["basis"] and "$0.00016 per audio second" in srv.get_guide("library")


def test_corpus_plan_build_and_staleness(home, never_online):
    lib = L.Library()
    items = EMB.corpus(lib)
    import_id = next(rid for rid in lib.records if rid.startswith("wav-"))
    assert sorted(it["id"] for it in items) == sorted(["slot-001", "slot-002", import_id]), "records only: no loose WAV, no take"
    assert all(it["kind"] == "sound" for it in items)
    store = EMB.Store.load()
    status = EMB.index_status(store, lib)
    assert not status["exists"] and status["stale"] and status["missing"] == 3 and "embed_sounds" in status["action"]
    dup = {**next(it for it in items if it["id"] == import_id), "id": "dup-same-file"}
    p = EMB.plan(items + [dup], store)
    assert len(p["todo"]) == 4 and p["to_send"] == 3, "identical content under two ids is sent once"
    assert p["by_kind"] == {"sound": 4} and p["windows"] == 3 and p["requests_estimate"] == 1
    assert p["cost"]["audio_seconds"] == pytest.approx(1.0 + 1.5 + 6.0, abs=0.05), "short sounds are billed at the minimum length"
    emb = EMB.Embedder(request=fake_request, cache=False)
    summary = EMB.build(p, store, emb, progress=lambda _t: None)
    assert summary["embedded"] == 3 and summary["requests"] == 1 and summary["items"] == 4 and summary["unreadable"] == []
    assert emb.audio_seconds_sent == pytest.approx(p["cost"]["audio_seconds"], abs=0.05)
    again = EMB.Store.load()
    assert again.exists and set(again.ids) == {it["id"] for it in items} | {"dup-same-file"}
    assert np.allclose(again.vector(import_id), again.vector("dup-same-file")), "identical content, one vector"
    rec = again.items["slot-001"]
    assert rec["hash"] and rec["stat"] and rec["kind"] == "sound" and rec["slot"] == 1 and rec["prep_version"] == EMB.PREP_VERSION
    status = EMB.index_status(again, lib)
    assert not status["stale"] and status["missing"] == 0 and status["changed"] == 0 and "action" not in status
    # nothing to do on a second plan, except the row that is not a record any more
    p2 = EMB.plan(EMB.corpus(lib), again)
    assert p2["todo"] == [] and p2["skipped_unchanged"] == 3 and p2["gone"] == ["dup-same-file"] and p2["cost"]["usd_estimate"] == 0
    # a changed file, a new record and a deleted file
    pcm = home / "backups" / "20260101-000000" / "sounds" / "001.pcm"
    data = bytearray(pcm.read_bytes())
    data[:2] = b"\x10\x20"
    pcm.write_bytes(bytes(data))
    os.utime(pcm, (1, 1))
    sf.write(home / "new-sound.wav", np.random.default_rng(2).uniform(-0.2, 0.2, (44100, 1)).astype(np.float32), 44100, subtype="PCM_16")
    new_id = lib.import_wav(str(home / "new-sound.wav"), name="new sound")["id"]
    os.remove(lib.records[import_id]["source"]["path"])
    status = EMB.index_status(again, lib)
    assert status["stale"] and status["missing"] == 1 and status["changed"] == 1 and status["gone"] == 2
    assert status["missing_examples"] == [new_id] and status["changed_examples"] == ["slot-001"] and "embed_sounds" in status["action"]
    p3 = EMB.plan(EMB.corpus(lib), again)
    assert sorted(it["id"] for it in p3["todo"]) == sorted([new_id, "slot-001"]) and sorted(p3["gone"]) == sorted(["dup-same-file", import_id])
    EMB.build(p3, again, EMB.Embedder(request=fake_request, cache=False))
    assert import_id not in again.ids and "dup-same-file" not in again.ids and not EMB.index_status(EMB.Store.load(), lib)["stale"]
    # a preparation change makes everything stale
    again.meta["prep_version"] = EMB.PREP_VERSION - 1
    assert EMB.staleness(again, EMB.corpus(lib))["preparation_changed"] and EMB.plan(EMB.corpus(lib), again)["full_rebuild"]


def test_long_audio_is_windowed_and_averaged(home, never_online, monkeypatch):
    monkeypatch.setattr(EMB, "MAX_WINDOW_SECONDS", 2.0)
    emb = EMB.Embedder(request=fake_request, cache=False)
    x = np.random.default_rng(1).uniform(-0.3, 0.3, (int(5.0 * 48000), 2)).astype(np.float32)
    v = emb.embed_audio([(x, 48000)], labels=["long"])[0]
    assert emb.requests == 1 and len(emb.embedded_now) == 3 and all("window" in e for e in emb.embedded_now)
    assert np.linalg.norm(v) == pytest.approx(1.0, abs=1e-5)
    wav = home / "library" / "wav" / "long.wav"
    sf.write(wav, x, 48000, subtype="PCM_16")
    store = EMB.Store(str(home / "library" / "e.npz"), dimension=DIM)
    item = {"id": "piece:long", "kind": "piece", "path": str(wav), "name": "long", "seconds": 5.0}
    p = EMB.plan([item], store)
    assert p["windows"] == 3 and p["cost"]["audio_seconds"] == pytest.approx(5.0, abs=0.01)
    EMB.build(p, store, EMB.Embedder(request=fake_request, cache=False))
    assert store.items["piece:long"]["windows"] == 3 and [store.items[f"piece:long#w{i}"]["parent"] for i in range(3)] == ["piece:long"] * 3
    assert store.search(v, limit=5) == [("piece:long", pytest.approx(1.0, abs=1e-5))], "the item's vector is the normalised mean of its windows"
    rows = store.search(v, limit=5, windows_too=True)
    assert len(rows) == 4 and dict(rows)["piece:long"] >= max(sim for _rid, sim in rows) - 1e-6


def test_embedder_batches_caches_and_refuses_without_a_key(home, never_online, tmp_path):
    calls = []

    def counting(batch):
        calls.append(batch)
        return fake_request(batch)

    cache = EMB.Store(str(tmp_path / "cache.npz"), dimension=DIM)
    emb = EMB.Embedder(request=counting, cache=cache)
    v1 = emb.embed_text("a dusty boom bap snare")
    v2 = emb.embed_text("a dusty   boom bap snare ")
    assert np.allclose(v1, v2) and len(calls) == 1 and calls[0][0]["text"] == EMB.QUERY_PREFIX + "a dusty boom bap snare", "whitespace-insensitive, prefixed, cached"
    assert EMB.Store.load(str(tmp_path / "cache.npz")).items[next(iter(cache.items))]["kind"] == "text"
    rng = np.random.default_rng(11)
    clips = [(rng.uniform(-1, 1, 24000).astype(np.float32) * (0.2 + i / 50), 24000) for i in range(40)]
    vs = emb.embed_audio(clips)
    assert len(vs) == 40 and len(calls) == 1 + 3, "40 clips in three requests of at most 16"
    assert all(len(b) <= EMB.MAX_REQUEST_ITEMS for b in calls[1:]) and emb.audio_seconds_sent == pytest.approx(40.0)
    emb.embed_audio(clips[:5])
    assert len(calls) == 4, "repeated audio comes from the cache"
    fresh = EMB.Embedder(request=counting, cache=EMB.Store.load(str(tmp_path / "cache.npz")))
    fresh.embed_text("a dusty boom bap snare")
    assert len(calls) == 4 and fresh.requests == 0, "the cache survives on disk"
    # without a key and without a fake, no request can start
    with pytest.raises(GP.GeminiUnavailable, match="GEMINI_API_KEY"):
        EMB.Embedder(cache=False).embed_text("anything")

    def flaky(batch):
        calls.append(batch)
        if len(calls) < 7:
            raise type("APIError", (Exception,), {"code": 429})("rate limited")
        return fake_request(batch)
    import time as _time
    sleeps = []
    with pytest.MonkeyPatch.context() as m:
        m.setattr(_time, "sleep", lambda s: sleeps.append(s))
        v = EMB.Embedder(request=flaky, cache=False).embed_text("retry me")
    assert v.shape == (DIM,) and sleeps == [2.0, 4.0], "429 is retried with backoff"

    def broken(batch):
        raise RuntimeError("boom key=SECRET")
    with pytest.raises(EMB.EmbeddingError, match="boom"):
        EMB.Embedder(request=broken, cache=False).embed_text("fail")


def _clicks(sr=48000, bars=12, bar_s=2.0, hits=(4, 4, 4, 4, 1, 1, 1, 1, 4, 4, 4, 4)):
    """Bars of decaying noise bursts, dense or sparse by bar, so pick_loops has onsets to start on and the windows
    differ in shape (a level difference alone would vanish in the payload's peak normalisation)."""
    rng = np.random.default_rng(5)
    x = np.zeros(int(bars * bar_s * sr), np.float32)
    burst = (rng.uniform(-1, 1, int(0.03 * sr)) * np.exp(-np.arange(int(0.03 * sr)) / (0.006 * sr))).astype(np.float32)
    for bar in range(bars):
        for beat in range(hits[bar]):
            i = int((bar * bar_s + beat * bar_s / 4) * sr)
            x[i: i + len(burst)] += 0.5 * burst
    return x, sr


def test_pick_loops_on_brief_blends_the_brief_with_the_acoustic_score(never_online):
    x, sr = _clicks()
    acoustic = loops.pick_loops(x, sr, bpm=120.0, bars=2, top=8)
    assert len(acoustic) >= 3
    text_vec = np.array(fake_request([{"text": EMB.QUERY_PREFIX + "the quiet part"}])[0])
    sims = {c["start_s"]: EMB.cosine(text_vec, np.array(fake_request([{"audio": EMB.payloads(x[int(c["start_s"] * sr): int((c["start_s"] + c["seconds"]) * sr)], sr)[0][1]}])[0]))
            for c in acoustic}
    assert len({round(v, 6) for v in sims.values()}) > 1, "the windows must differ for the test to mean anything"
    expected = max(sims, key=sims.get)
    emb = EMB.Embedder(request=fake_request, cache=False)
    on_brief = loops.pick_loops_on_brief(x, sr, bpm=120.0, bars=2, prompt="the quiet part", top=3, candidates=8, weight=1.0, embedder=emb)
    assert emb.texts_sent == 1 and emb.audio_seconds_sent <= 8 * 4.0 + 1e-6 and emb.requests <= 2, "one text, at most eight windows"
    assert on_brief[0]["start_s"] == expected, "with the brief alone the window nearest the brief wins"
    assert on_brief[0]["similarity"] == pytest.approx(sims[expected], abs=1e-4)
    assert {"score", "acoustic_score", "similarity", "brief_rank", "acoustic_rank", "brief_weight", "rms_dbfs", "high_onsets"} <= set(on_brief[0])
    assert on_brief[0]["brief_rank"] == 1 and on_brief[0]["score"] >= on_brief[1]["score"]
    only_acoustic = loops.pick_loops(x, sr, bpm=120.0, bars=2, top=3, prompt="the quiet part", brief_weight=0.0, embedder=emb)
    assert only_acoustic[0]["start_s"] == acoustic[0]["start_s"], "with no weight on the brief the acoustic order stands"
    assert loops.pick_loops(x, sr, bpm=120.0, bars=2, top=3, prompt="", embedder=emb)[0] == acoustic[0]
    assert loops.pick_loops_on_brief(x[: sr], sr, bpm=120.0, bars=2, prompt="too short", embedder=emb)[0]["note"] == "shorter than the window"


def test_vibe_distance_per_song_position(home, never_online):
    info = json.load(open(home / "takes" / "song-test.json"))
    x, sr = EMB.read_audio(info["wav"])
    positions = EMB.song_positions(info, len(x) / sr)
    assert [p["position"] for p in positions] == [1, 2, 3] and positions[1]["start_s"] == pytest.approx(2.0) and positions[2]["seconds"] == pytest.approx(2.0)
    assert EMB.song_positions({"kind": "pattern"}, 3.0) == [{"position": None, "start_s": 0.0, "seconds": 3.0}]
    lib = L.Library()
    refs = [EMB.resolve_reference(r, lib) for r in ("a loud take", "1", str(home / "library" / "wav" / "loose-not-a-record.wav"), "song-test")]
    assert [r["kind"] for r in refs] == ["text", "sound", "file", "take"] and refs[2]["id"].startswith("file:") and refs[3]["id"] == "take:song-test"
    emb = EMB.Embedder(request=fake_request, cache=False)
    out = EMB.vibe_distance(x, sr, refs, emb, positions=positions)
    assert [r["reference"] for r in out["references"]] == ["a loud take", "slot-001 test sound 1", "loose-not-a-record.wav", "song-test"]
    for r in out["references"]:
        assert 0.0 <= r["distance"] <= 2.0 and len(r["per_position"]) == 3 and all(0.0 <= p["distance"] <= 2.0 for p in r["per_position"])
    loud = next(r for r in out["references"] if r["reference"] == "a loud take")
    assert min(loud["per_position"], key=lambda p: p["distance"])["position"] == 2, "the loud position is nearest to 'loud'"
    assert out["references"][3]["distance"] == pytest.approx(0.0, abs=1e-5), "the take against itself"
    assert out["nearest"] == "song-test" and len(out["positions"]) == 3 and "bands_dbfs" in out["positions"][0] and "bands_dbfs" in out["spectral"]
    assert out["paid_requests"] >= 1 and out["audio_seconds_sent"] > 0


def test_script_dry_run_and_no_key_refusal(home, never_online, capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["embed_sounds.py", "--dry-run"])
    with pytest.raises(SystemExit) as ex:
        runpy.run_path(SCRIPT, run_name="__main__")
    assert ex.value.code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["to_embed"] == 3 and report["distinct_files_to_send"] == 3 and report["cost"]["usd_estimate"] > 0 and not report["store_exists"]
    assert report["model"] == EMB.MODEL and report["dimension"] == EMB.DIMENSION
    monkeypatch.setattr(sys, "argv", ["embed_sounds.py", "--status"])
    with pytest.raises(SystemExit) as ex:
        runpy.run_path(SCRIPT, run_name="__main__")
    assert ex.value.code == 0 and json.loads(capsys.readouterr().out)["missing"] == 3
    monkeypatch.setattr(sys, "argv", ["embed_sounds.py"])
    monkeypatch.setattr(sys, "stdin", io.StringIO("y\n"))
    monkeypatch.setenv("GEMINI_API_KEY", "a-test-key")
    with pytest.raises(SystemExit) as ex:
        runpy.run_path(SCRIPT, run_name="__main__")
    assert ex.value.code == 1 and "pass --yes" in capsys.readouterr().err and not os.path.exists(EMB.store_path()), "no terminal to ask at: nothing sent"
    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.setattr(sys, "argv", ["embed_sounds.py", "--yes"])
    with pytest.raises(SystemExit) as ex:
        runpy.run_path(SCRIPT, run_name="__main__")
    captured = capsys.readouterr()
    assert ex.value.code == 2 and "GEMINI_API_KEY" in captured.err and not os.path.exists(EMB.store_path()), "no key: nothing sent, nothing written"


def test_tools_over_mcp_without_an_index(home, never_online):
    async def go():
        async with Client(srv._server) as c:
            tools = {t.name: t for t in (await c.list_tools()).tools}
            assert {"search_sounds", "find_similar_sounds", "vibe_distance", "library_status", "extract_sounds"} <= set(tools)
            assert "kinds" not in tools["find_similar_sounds"].input_schema["properties"], "only library sounds are ever returned"
            assert tools["search_sounds"].input_schema["properties"]["semantic"]["default"] is False
            assert tools["find_similar_sounds"].annotations.read_only_hint is True and tools["vibe_distance"].annotations.read_only_hint is True
            assert "library" in tools["get_guide"].input_schema["properties"]["topic"]["enum"]
            r = await c.call_tool("get_guide", {"topic": "library"})
            assert "find_similar_sounds" in r.content[0].text and "embed_sounds" in r.content[0].text
            r = _data(await c.call_tool("search_sounds", {"query": "test sound", "semantic": True}))
            assert r["mode"] == "words" and r["index"]["exists"] is False and "embed_sounds" in r["note"] and len(r["sounds"]) == 3
            r = _data(await c.call_tool("search_sounds", {"query": "test sound 2"}))
            assert r["mode"] == "words" and r["sounds"][0]["slot"] == 2 and "index" not in r
            r = _data(await c.call_tool("find_similar_sounds", {"like": "1"}))
            assert r["sounds"] == [] and "embed_sounds" in r["note"]
            r = await c.call_tool("vibe_distance", {"take_id": "no-such-take", "references": ["lo-fi"]})
            assert r.is_error and "no take" in r.content[0].text
            r = _data(await c.call_tool("library_status", {}))
            assert r["embeddings"]["exists"] is False and r["embeddings"]["missing"] == 3
    anyio.run(go)


def test_tools_over_mcp_with_an_index_but_no_key(home, never_online):
    """With vectors on disk but no key, a text query falls back to words and says why; an indexed example needs no key."""
    lib = L.Library()
    store = EMB.Store.load()
    EMB.build(EMB.plan(EMB.corpus(lib), store), store, EMB.Embedder(request=fake_request, cache=False))
    r = srv.search_sounds(query="test sound", semantic=True)
    assert r["mode"] == "words" and "GEMINI_API_KEY" in r["note"] and r["index"]["exists"] and r["index"]["stale"] is False
    r = srv.find_similar_sounds(like="2")
    assert r["query"]["source"] == "index" and r["query"]["embedded_now"] is False and r["paid_requests"] == 0
    ids = [row["id"] for row in r["sounds"]]
    assert "slot-002" not in ids and "slot-001" in ids and len(ids) == 2 and all(row["id"] in lib.records for row in r["sounds"]), "library sounds only"
    r = srv.find_similar_sounds(like="2", max_seconds=1.0)
    assert [row["id"] for row in r["sounds"]] == ["slot-001"], "the library filters apply"
    with pytest.raises(Exception, match="GEMINI_API_KEY"):
        srv.find_similar_sounds(like="2", start_s=0.0, seconds=0.5)   # a window must be embedded now, which needs the key
    with pytest.raises(Exception, match="GEMINI_API_KEY"):
        srv.vibe_distance("song-test", ["lo-fi"])
    st = srv.get_status()
    assert st["embedding_index"]["exists"] and st["gemini"]["embedding_model"] == EMB.MODEL and "in_words" not in st["embedding_index"]
    import_id = next(rid for rid in lib.records if rid.startswith("wav-"))
    store.drop(import_id)
    store.save()
    said = srv.get_status()["embedding_index"]["in_words"]
    assert said.startswith("1 library sounds have no vector yet") and "ask the human to run" in said


def test_extract_sounds_grows_the_library(home, never_online):
    """A recording cut into hits and notes becomes library records (features, labels, tags) and corpus items."""
    sr = 44100
    rng = np.random.default_rng(9)
    x = np.zeros(int(4.0 * sr), np.float32)
    for i, (amp, tau) in enumerate(((0.9, 0.01), (0.5, 0.05), (0.9, 0.01), (0.7, 0.2), (0.5, 0.05), (0.9, 0.01))):
        a = int((0.3 + 0.6 * i) * sr)
        n = int(0.3 * sr)
        x[a: a + n] += (amp * rng.uniform(-1, 1, n) * np.exp(-np.arange(n) / (tau * sr))).astype(np.float32)
    sf.write(home / "beats.wav", x, sr, subtype="PCM_16")
    lib = L.Library()
    before = len(lib.records)
    res = lib.extract_sounds(str(home / "beats.wav"), mode="hits", max_sounds=4, prefix="bt", tags=["lyria"], origin="test")
    assert res["candidates"] >= 6 and 3 <= res["kept"] <= 4 and len(res["records"]) == res["kept"]
    rec = res["records"][0]
    assert rec["name"].startswith("bt hit") and "extracted" in rec["user_tags"] and "lyria" in rec["user_tags"]
    assert rec["source"]["kind"] == "import" and rec["source"]["extracted"]["mode"] == "hits" and os.path.isfile(rec["source"]["path"])
    assert 0.03 <= rec["features"]["seconds"] <= 2.0 and rec["features"]["peak_dbfs"] == pytest.approx(-1.0, abs=0.3)
    assert len(L.Library().records) == before + res["kept"], "saved"
    assert {it["id"] for it in EMB.corpus(L.Library())} >= {r["id"] for r in res["records"]}, "new records join the corpus"
    tone = (0.6 * np.sin(2 * np.pi * 110.0 * np.arange(int(1.2 * sr)) / sr)).astype(np.float32)
    sf.write(home / "note.wav", np.concatenate([np.zeros(sr // 2, np.float32), tone, np.zeros(sr // 2, np.float32)]), sr, subtype="PCM_16")
    res2 = lib.extract_sounds(str(home / "note.wav"), mode="notes", prefix="nt")
    assert res2["kept"] == 1 and res2["records"][0]["features"]["pitch_class"] == "A" and res2["records"][0]["name"] == "nt note1"
    out = srv.extract_sounds(str(home / "note.wav"), mode="notes", prefix="again")
    assert out["kept"] == 1 and "embed_sounds" in out["note"] and out["sounds"][0]["id"] == res2["records"][0]["id"], "the same cut twice is one record"
    bright = lib.extract_sounds(str(home / "beats.wav"), mode="hits", max_sounds=8, prefix="br", centroid_min_hz=2000)
    assert bright["kept"] >= 1 and all(c["centroid_hz"] >= 2000 for c in bright["cuts"]), "the centroid band keeps only bright hits"
    gone = srv.forget_sound(res2["records"][0]["id"], delete_file=True)
    assert gone["forgotten"] == res2["records"][0]["id"] and gone["file_deleted"] and L.Library().get(res2["records"][0]["id"]) is None
    with pytest.raises(Exception, match="delete_sound"):
        srv.forget_sound("1")   # a device slot is not forgotten, it is deleted from the device
