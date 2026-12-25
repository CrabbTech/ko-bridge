"""One real request to gemini-embedding-2 (a text and a one-second sound together: about $0.0002), only with
KO_BRIDGE_PAID_TESTS=1 and a key; otherwise this skips. The sound is a synthetic snare in a library of the test's own, and
nothing is written to the owner's store or query cache."""
from __future__ import annotations

import numpy as np
import pytest

from ko_bridge import embeddings as EMB
from ko_bridge import gemini_producer as GP
from ko_bridge import library as L

from .virtual_ep133 import noise, pcm16

pytestmark = pytest.mark.paid


def test_one_request_embeds_text_and_audio_in_one_space(tmp_path):
    pytest.importorskip("google.genai", reason="the gemini extra is not installed (uv sync --extra gemini)")
    if not GP._api_key():
        pytest.skip("no GEMINI_API_KEY in the environment or the secrets file")
    lib = L.Library()
    lib.note_upload(600, pcm16(noise(0.5, decay=0.06)), 46875, 1, "test snare", None)
    items = EMB.corpus(lib)
    assert [it["id"] for it in items] == ["slot-600"] and items[0]["kind"] == "sound" and items[0]["seconds"] <= 1.0
    x, sr = EMB.read_audio(items[0]["path"], items[0].get("samplerate"), items[0].get("channels"))
    emb = EMB.Embedder(cache=EMB.Store(str(tmp_path / "cache.npz")))
    text = emb.embed_text(f"a {items[0]['name']} one-shot")
    audio = emb.embed_audio([(x, sr)], labels=[items[0]["id"]])[0]
    assert text.shape == audio.shape == (EMB.DIMENSION,)
    assert np.linalg.norm(text) == pytest.approx(1.0, abs=1e-3) and np.linalg.norm(audio) == pytest.approx(1.0, abs=1e-3)
    sim = EMB.cosine(text, audio)
    assert -1.0 <= sim <= 1.0 and np.isfinite(sim)
    assert emb.requests == 2 and emb.texts_sent == 1 and emb.audio_seconds_sent == pytest.approx(EMB.MIN_SECONDS)
    assert np.allclose(emb.embed_text(f"a {items[0]['name']} one-shot"), text) and emb.requests == 2, "the cache answers the repeat"
