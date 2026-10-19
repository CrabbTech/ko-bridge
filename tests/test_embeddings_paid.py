"""One real request to gemini-embedding-2 (a text and a one-second library sound together: about $0.0002), only with
KO_BRIDGE_PAID_TESTS=1 and a key; otherwise this skips. Nothing is written to Tyler's store or query cache."""
from __future__ import annotations

import os

import numpy as np
import pytest

from ko_bridge import embeddings as EMB
from ko_bridge import gemini_producer as GP
from ko_bridge import library as L

from .conftest import PAID_OPT_IN

pytestmark = pytest.mark.skipif(os.environ.get(PAID_OPT_IN) != "1", reason=f"paid tests run only with {PAID_OPT_IN}=1")


def test_one_request_embeds_text_and_audio_in_one_space(tmp_path):
    pytest.importorskip("google.genai", reason="the gemini extra is not installed (uv sync --extra gemini)")
    if not GP._api_key():
        pytest.skip("no GEMINI_API_KEY in the environment or the secrets file")
    lib = L.Library()
    items = [it for it in EMB.corpus(lib, take_kinds=()) if it["kind"] == "sound" and (it["seconds"] or 0) <= 1.0]
    if not items:
        pytest.skip("no library sound of at most a second to embed")
    x, sr = EMB.read_audio(items[0]["path"], items[0].get("samplerate"), items[0].get("channels"))
    emb = EMB.Embedder(cache=EMB.Store(str(tmp_path / "cache.npz")))
    text = emb.embed_text(f"a {items[0]['name'] or 'drum'} one-shot")
    audio = emb.embed_audio([(x, sr)], labels=[items[0]["id"]])[0]
    assert text.shape == audio.shape == (EMB.DIMENSION,)
    assert np.linalg.norm(text) == pytest.approx(1.0, abs=1e-3) and np.linalg.norm(audio) == pytest.approx(1.0, abs=1e-3)
    sim = EMB.cosine(text, audio)
    assert -1.0 <= sim <= 1.0 and np.isfinite(sim)
    assert emb.requests == 2 and emb.texts_sent == 1 and emb.audio_seconds_sent == pytest.approx(EMB.MIN_SECONDS)
    assert np.allclose(emb.embed_text(f"a {items[0]['name'] or 'drum'} one-shot"), text) and emb.requests == 2, "the cache answers the repeat"
