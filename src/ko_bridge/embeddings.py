"""Semantic layer over sound: Gemini Embedding 2 vectors for the library's sounds, the Lyria pieces and the rendered takes.

`gemini-embedding-2` maps text and audio into one vector space, so a sound can be found by what it means ("a dusty
boom bap snare with vinyl crackle"), by an example (another slot, a take, a WAV, a window of one), and a render can be
measured against a genre description or a reference track. The measured features in `library` stay the ground truth
for length, attack, pitch and brightness; this layer answers "what does it sound like", which the features cannot.

Vectors live in ~/Music/ko-bridge/library/embeddings.npz, built by scripts/embed_sounds.py, which Tyler runs himself:
every second of audio sent costs money (USD_PER_AUDIO_SECOND). The server embeds queries on the fly inside its own
process (a text query is one request; an audio query uses the stored vector when the audio is indexed) and caches them
in embedding-cache.npz. Nothing here calls the API without a key, and a failed request is reported, never papered over.

Preparation is the same for every item and every query: mono, SEND_SAMPLERATE, peak at -1 dBFS, 16-bit WAV, at least
MIN_SECONDS (one-shots are padded with silence) and at most MAX_WINDOW_SECONDS per request (longer audio is cut into
equal windows, embedded one by one, and the item's own vector is their normalised mean). PREP_VERSION changes when any
of that changes, which makes every stored vector stale.
"""
from __future__ import annotations

import glob
import hashlib
import io
import json
import math
import os
import threading
import time
from typing import Any, Callable

import numpy as np

from . import analysis as an
from . import config as C
from . import gemini_producer as GP
from . import library as L

MODEL = "gemini-embedding-2"
DIMENSION = 768                      # Matryoshka: 768 is Google's recommended compact size, auto-normalised for this model
SEND_SAMPLERATE = 24000              # mono at 24 kHz: keeps everything to 12 kHz and a minute of music under 3 MB
MIN_SECONDS = 1.0                    # one-shots are padded with silence to this length
MAX_WINDOW_SECONDS = 180.0           # the model's limit per audio input
PREP_VERSION = 1                     # bump when the preparation above changes: every stored vector is then stale
QUERY_PREFIX = "task: search result | query: "   # the documented retrieval-query form for gemini-embedding-2 (no task_type)
# Google prices audio at $0.00016 per second ($6.50 per million tokens), i.e. about 25 tokens per second; text at $0.20
# per million tokens (pricing page, 2026-10-19). The Batch API halves both, but a few dollars of audio needs no batch.
USD_PER_AUDIO_SECOND = 0.00016
AUDIO_TOKENS_PER_SECOND = 25.0
USD_PER_TEXT_MILLION_TOKENS = 0.20
MAX_REQUEST_ITEMS = 16               # contents per request (each gives its own embedding)
MAX_REQUEST_BYTES = 6_000_000        # raw audio per request; base64 adds a third and the API takes 20 MB
STORE_NAME = "embeddings.npz"
CACHE_NAME = "embedding-cache.npz"
SCRIPT = "uv run python scripts/embed_sounds.py"
KINDS = ("sound", "piece", "take")
TAKE_KINDS_DEFAULT = ("song", "record")   # the renders and free recordings; per-position and test takes need --take-kinds all


class EmbeddingError(RuntimeError):
    """The embedding request failed or answered wrongly (the key never appears in the text)."""


def store_path() -> str:
    return os.path.join(C.folder("library"), STORE_NAME)


def cache_path() -> str:
    return os.path.join(C.folder("library"), CACHE_NAME)


# ----------------------------------------------------------------------------- audio preparation

def read_audio(path: str, samplerate: int | None = None, channels: int | None = None) -> tuple[np.ndarray, int]:
    """Audio as float32 frames x channels: a device .pcm (16-bit little-endian at the library's rate and channels) or
    anything soundfile reads."""
    path = os.path.expanduser(path)
    if path.endswith(".pcm"):
        raw = np.frombuffer(open(path, "rb").read(), dtype="<i2").astype(np.float32) / 32768.0
        ch = int(channels or 1)
        return raw.reshape(-1, ch), int(samplerate or 46875)
    import soundfile as sf

    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return x, int(sr)


def audio_seconds(path: str, samplerate: int | None = None, channels: int | None = None) -> float | None:
    """Length in seconds from the header (or the byte count of a .pcm), without decoding."""
    try:
        if path.endswith(".pcm"):
            return os.path.getsize(path) / (2 * int(channels or 1)) / int(samplerate or 46875)
        import soundfile as sf

        return float(sf.info(path).duration)
    except Exception:
        return None


def prepare(x: np.ndarray, sr: int) -> np.ndarray:
    """What is sent: mono at SEND_SAMPLERATE, peak at -1 dBFS, at least MIN_SECONDS long (silence appended)."""
    from scipy.signal import resample_poly

    m = x.mean(axis=1) if x.ndim == 2 else x
    m = np.asarray(m, dtype=np.float32)
    if sr != SEND_SAMPLERATE and len(m):
        g = math.gcd(int(sr), SEND_SAMPLERATE)
        m = resample_poly(m.astype(np.float64), SEND_SAMPLERATE // g, int(sr) // g).astype(np.float32)
    peak = float(np.max(np.abs(m))) if len(m) else 0.0
    if peak > 0:
        m = m * (10 ** (-1.0 / 20.0) / peak)
    n_min = int(MIN_SECONDS * SEND_SAMPLERATE)
    if len(m) < n_min:
        m = np.concatenate([m, np.zeros(n_min - len(m), np.float32)])
    return np.clip(m, -1.0, 1.0)


def wav_bytes(m: np.ndarray) -> bytes:
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, m, SEND_SAMPLERATE, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def windows(seconds: float, max_s: float | None = None) -> list[tuple[float, float]]:
    """(start, length) windows covering the audio: one when it fits the limit, otherwise the fewest equal ones that do."""
    max_s = max_s or MAX_WINDOW_SECONDS
    if seconds <= max_s:
        return [(0.0, float(seconds))]
    n = int(math.ceil(seconds / max_s))
    w = seconds / n
    return [(i * w, w) for i in range(n)]


def payloads(x: np.ndarray, sr: int) -> list[tuple[tuple[float, float], bytes]]:
    """The WAV payload of every window of `x`, each prepared the same way."""
    out = []
    for start, length in windows(len(x) / sr):
        a, b = int(round(start * sr)), int(round((start + length) * sr))
        out.append(((round(start, 3), round(length, 3)), wav_bytes(prepare(x[a:b], sr))))
    return out


def billed_seconds(seconds: float) -> float:
    """Audio seconds a file costs: every window is at least MIN_SECONDS long."""
    return sum(max(MIN_SECONDS, length) for _s, length in windows(seconds))


def estimate(audio_seconds_total: float, texts: int = 0) -> dict[str, Any]:
    """The cost of sending that much audio (and a few short texts) to gemini-embedding-2, from Google's published rates."""
    usd = audio_seconds_total * USD_PER_AUDIO_SECOND + texts * 40 * USD_PER_TEXT_MILLION_TOKENS / 1e6
    return {"audio_seconds": round(audio_seconds_total, 1), "audio_tokens_estimate": int(round(audio_seconds_total * AUDIO_TOKENS_PER_SECOND)),
            "texts": texts, "usd_estimate": round(usd, 4),
            "basis": f"${USD_PER_AUDIO_SECOND} per audio second (${USD_PER_AUDIO_SECOND * 1e6 / AUDIO_TOKENS_PER_SECOND:.2f} per million tokens at about "
                     f"{AUDIO_TOKENS_PER_SECOND:.0f} tokens/s), ${USD_PER_TEXT_MILLION_TOKENS} per million text tokens; Google's pricing page, 2026-10-19"}


# ----------------------------------------------------------------------------- hashing and vectors

def content_hash(path: str, samplerate: int | None = None, channels: int | None = None) -> str:
    """SHA-1 of the file's bytes (plus rate and channels for raw PCM, which the bytes do not carry)."""
    h = hashlib.sha1()
    with open(os.path.expanduser(path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if path.endswith(".pcm"):
        h.update(f"|{samplerate}|{channels}".encode())
    return h.hexdigest()


def file_stat(path: str) -> list[int] | None:
    try:
        st = os.stat(os.path.expanduser(path))
    except OSError:
        return None
    return [int(st.st_size), int(st.st_mtime_ns)]


def normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(normalize(a), normalize(b)))


# ----------------------------------------------------------------------------- the vector store

class Store:
    """Every embedded item's vector, with what it was computed from (file, content hash, size and mtime), so a search
    can say what is missing or has changed since the script last ran. One npz: `ids`, `vectors` (float32), `meta` (JSON
    with the model, dimension, preparation version and the per-item records). Windows of long items are rows of their
    own (`<id>#w<n>`, with `parent`), beside the item's mean vector."""

    def __init__(self, path: str | None = None, dimension: int | None = None):
        self.path = path or store_path()
        dimension = int(dimension or DIMENSION)
        self.meta: dict[str, Any] = {"model": MODEL, "dimension": dimension, "prep_version": PREP_VERSION, "built": None, "items": {}}
        self.ids: list[str] = []
        self.vectors = np.zeros((0, dimension), np.float32)
        self.exists = False
        self._pos: dict[str, int] = {}

    @classmethod
    def load(cls, path: str | None = None) -> "Store":
        s = cls(path)
        if os.path.isfile(s.path):
            with np.load(s.path, allow_pickle=False) as d:
                s.meta = json.loads(str(d["meta"].item()))
                s.ids = [str(i) for i in d["ids"]]
                s.vectors = np.asarray(d["vectors"], dtype=np.float32).reshape(len(s.ids), -1) if len(s.ids) else np.zeros((0, s.dimension), np.float32)
            s.exists = True
            s._pos = {rid: i for i, rid in enumerate(s.ids)}
        return s

    @property
    def items(self) -> dict[str, dict[str, Any]]:
        return self.meta.setdefault("items", {})

    @property
    def dimension(self) -> int:
        return int(self.meta.get("dimension") or DIMENSION)

    def save(self) -> str:
        self.meta["built"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self.meta["count"] = len([r for r in self.items.values() if not r.get("parent")])
        tmp = self.path[:-4] + ".tmp.npz"
        np.savez_compressed(tmp, ids=np.array(self.ids, dtype=str), vectors=self.vectors.astype(np.float32), meta=np.array(json.dumps(self.meta)))
        os.replace(tmp, self.path)
        self.exists = True
        return self.path

    def vector(self, item_id: str) -> np.ndarray | None:
        i = self._pos.get(item_id)
        return None if i is None else self.vectors[i]

    def put(self, item_id: str, vector: np.ndarray, record: dict[str, Any]) -> None:
        v = normalize(vector).reshape(1, -1)
        if v.shape[1] != self.vectors.shape[1]:
            raise EmbeddingError(f"vector of {v.shape[1]} dimensions does not fit a store of {self.vectors.shape[1]}")
        i = self._pos.get(item_id)
        if i is None:
            self._pos[item_id] = len(self.ids)
            self.ids.append(item_id)
            self.vectors = np.concatenate([self.vectors, v], axis=0)
        else:
            self.vectors[i] = v[0]
        self.items[item_id] = record

    def drop(self, item_id: str) -> None:
        """Remove an item and its windows."""
        gone = [rid for rid in self.ids if rid == item_id or self.items.get(rid, {}).get("parent") == item_id]
        if not gone:
            return
        keep = [i for i, rid in enumerate(self.ids) if rid not in gone]
        self.vectors = self.vectors[keep]
        self.ids = [self.ids[i] for i in keep]
        self._pos = {rid: i for i, rid in enumerate(self.ids)}
        for rid in gone:
            self.items.pop(rid, None)

    def search(self, query: np.ndarray, limit: int = 25, kinds: tuple[str, ...] | list[str] | None = None,
               keep: Callable[[str, dict[str, Any]], bool] | None = None, windows_too: bool = False, exclude: set[str] | None = None) -> list[tuple[str, float]]:
        """Items by cosine similarity to `query`, best first: of the given kinds, passing `keep(id, record)`, without
        window rows unless asked."""
        if not len(self.ids):
            return []
        sims = self.vectors @ normalize(query)
        out: list[tuple[str, float]] = []
        for i in np.argsort(-sims):
            rid = self.ids[i]
            rec = self.items.get(rid, {})
            if (rec.get("parent") and not windows_too) or (kinds and rec.get("kind") not in kinds) or (exclude and rid in exclude):
                continue
            if keep is not None and not keep(rid, rec):
                continue
            out.append((rid, float(sims[i])))
            if len(out) >= limit:
                break
        return out

    def status(self) -> dict[str, Any]:
        kinds: dict[str, int] = {}
        for rec in self.items.values():
            if not rec.get("parent"):
                kinds[rec.get("kind", "?")] = kinds.get(rec.get("kind", "?"), 0) + 1
        return {"path": self.path, "exists": self.exists, "model": self.meta.get("model"), "dimension": self.dimension,
                "prep_version": self.meta.get("prep_version"), "built": self.meta.get("built"),
                "items": sum(kinds.values()), "windows": sum(1 for r in self.items.values() if r.get("parent")), "by_kind": kinds}


# ----------------------------------------------------------------------------- the corpus and its freshness

def corpus(library: L.Library | None = None, take_kinds: tuple[str, ...] | list[str] | None = TAKE_KINDS_DEFAULT, with_seconds: bool = True) -> list[dict[str, Any]]:
    """Every item that should have a vector: library sounds whose audio is on this Mac (the backup PCM, cached device
    reads, imports), the WAVs under library/wav and library/loops that are not library records (Lyria pieces, loops,
    chops), and the takes of the given kinds ("all" for every take)."""
    lib = library or L.Library()
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for rid, rec in lib.records.items():
        src = rec.get("source") or {}
        path = src.get("path")
        if not path or not os.path.isfile(path):
            continue
        f = rec.get("features") or {}
        items.append({"id": rid, "kind": "sound", "path": path, "name": rec.get("name"), "slot": rec.get("slot"),
                      "samplerate": rec.get("samplerate"), "channels": rec.get("channels"), "seconds": f.get("seconds")})
        seen.add(os.path.realpath(path))
    for folder in ("wav", "loops"):
        for path in sorted(glob.glob(os.path.join(C.HOME, "library", folder, "*.wav")) + glob.glob(os.path.join(C.HOME, "library", folder, "*.WAV"))):
            if os.path.realpath(path) in seen:
                continue
            stem = os.path.splitext(os.path.basename(path))[0]
            items.append({"id": f"piece:{stem}", "kind": "piece", "path": path, "name": stem, "seconds": audio_seconds(path) if with_seconds else None})
    wanted = None if (not take_kinds or "all" in take_kinds) else set(take_kinds)
    for jpath in sorted(glob.glob(os.path.join(C.HOME, "takes", "*.json"))):
        info = C.read_json(jpath, {}) or {}
        kind = info.get("kind") or "unknown"
        if wanted is not None and kind not in wanted:
            continue
        wav = info.get("wav") or jpath[:-5] + ".wav"
        if not os.path.isfile(wav):
            continue
        tid = info.get("take_id") or os.path.basename(jpath)[:-5]
        items.append({"id": f"take:{tid}", "kind": "take", "path": wav, "name": tid, "take_kind": kind, "seconds": info.get("seconds"), "bpm": info.get("bpm")})
    return items


def staleness(store: Store, items: list[dict[str, Any]]) -> dict[str, Any]:
    """What the store lacks against the current corpus, cheaply (file size and mtime; the script compares content
    hashes): missing items, items whose file changed, items whose file is gone, and a preparation or model change."""
    missing = [it["id"] for it in items if it["id"] not in store.items]
    changed = [it["id"] for it in items if it["id"] in store.items and store.items[it["id"]].get("stat") not in (None, file_stat(it["path"]))]
    gone = [rid for rid, rec in store.items.items() if not rec.get("parent") and rec.get("path") and not os.path.isfile(rec["path"])]
    prep = store.meta.get("prep_version") != PREP_VERSION or store.meta.get("model") != MODEL
    stale = bool(missing or changed or prep) or not store.exists
    out: dict[str, Any] = {"stale": stale, "missing": len(missing), "changed": len(changed), "gone": len(gone),
                           "preparation_changed": bool(prep and store.exists)}
    if missing:
        out["missing_examples"] = missing[:6]
    if changed:
        out["changed_examples"] = changed[:6]
    if not store.exists:
        out["note"] = f"no vector index at {store.path}"
    if stale:
        out["action"] = (f"ask Tyler to run `{SCRIPT}` (it embeds only what is new or changed; the whole corpus is under a dollar)"
                         if store.exists else f"ask Tyler to run `{SCRIPT}` (a one-off, under a dollar for the whole corpus; --dry-run shows the cost)")
    return out


def index_status(store: Store | None = None, library: L.Library | None = None) -> dict[str, Any]:
    """The store's summary plus its freshness against the library, the pieces and the takes (no decoding, no network)."""
    st = store if store is not None else Store.load()
    return {**st.status(), **staleness(st, corpus(library, with_seconds=False))}


# ----------------------------------------------------------------------------- the embedder (requests, cache)

class Embedder:
    """Requests to gemini-embedding-2: batched (MAX_REQUEST_ITEMS contents, MAX_REQUEST_BYTES of audio), retried on
    429 and 5xx, every text and audio query cached by content so a repeated question is free. `requests`,
    `audio_seconds_sent` and `texts_sent` count what left the machine. A `request` callable replaces the API in tests."""

    def __init__(self, api_key: str | None = None, dimension: int | None = None, request: Callable[[list[dict[str, Any]]], list[list[float]]] | None = None,
                 cache: Store | None | bool = True):
        self.api_key = api_key
        self.dimension = int(dimension or DIMENSION)
        self._request = request
        self._client = None
        self._cache: Store | None = None
        self._cache_arg = cache
        self._lock = threading.Lock()
        self.requests = 0
        self.audio_seconds_sent = 0.0
        self.texts_sent = 0
        self.embedded_now: list[str] = []

    # -- cache --
    def _cache_store(self) -> Store | None:
        if self._cache_arg is False:
            return None
        if self._cache is None:
            self._cache = self._cache_arg if isinstance(self._cache_arg, Store) else Store.load(cache_path())
        return self._cache

    def _cached(self, key: str) -> np.ndarray | None:
        c = self._cache_store()
        return None if c is None else c.vector(key)

    def _remember(self, key: str, vector: np.ndarray, record: dict[str, Any]) -> None:
        c = self._cache_store()
        if c is None:
            return
        with self._lock:
            c.put(key, vector, {**record, "cached": time.strftime("%Y-%m-%d %H:%M:%S")})
            c.save()

    # -- requests --
    def _get_client(self):
        if self._client is None:
            self._client = GP._get_client(self.api_key)   # GeminiUnavailable without a key or the gemini extra
        return self._client

    def _api_request(self, batch: list[dict[str, Any]]) -> list[list[float]]:
        client = self._get_client()
        from google.genai import types

        contents = []
        for it in batch:
            if "text" in it:
                contents.append(types.Content(role="user", parts=[types.Part.from_text(text=it["text"])]))
            else:
                contents.append(types.Content(role="user", parts=[types.Part.from_bytes(data=it["audio"], mime_type="audio/wav")]))
        resp = client.models.embed_content(model=MODEL, contents=contents, config=types.EmbedContentConfig(output_dimensionality=self.dimension))
        embs = resp.embeddings or []
        if len(embs) != len(batch) or any(not e.values for e in embs):
            raise EmbeddingError(f"{MODEL} returned {len(embs)} embeddings for {len(batch)} inputs")
        return [list(e.values) for e in embs]

    def _send(self, batch: list[dict[str, Any]]) -> list[np.ndarray]:
        if self._request is None and not GP._api_key(self.api_key):
            raise GP.GeminiUnavailable("no GEMINI_API_KEY: semantic search embeds queries with gemini-embedding-2 inside this process; put the key in ~/Music/ko-bridge/secrets.env")
        delay = 2.0
        for attempt in range(5):
            try:
                vectors = (self._request or self._api_request)(batch)
                break
            except (GP.GeminiUnavailable, EmbeddingError):
                raise
            except Exception as e:
                code = getattr(e, "code", None)
                if code in (429, 500, 502, 503, 504) and attempt < 4:
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise EmbeddingError(GP._scrub(f"{MODEL} request failed: {type(e).__name__}: {e}", self.api_key)) from e
        self.requests += 1
        self.texts_sent += sum(1 for it in batch if "text" in it)
        self.audio_seconds_sent += sum(it.get("seconds", 0.0) for it in batch if "audio" in it)
        out = []
        for v in vectors:
            arr = normalize(np.asarray(v, dtype=np.float32))
            if arr.shape != (self.dimension,):
                raise EmbeddingError(f"{MODEL} returned a vector of {arr.shape[0]} dimensions, expected {self.dimension}")
            out.append(arr)
        return out

    def embed_items(self, items: list[dict[str, Any]]) -> list[np.ndarray]:
        """Vectors for items of the form {"text": str} or {"audio": wav bytes, "seconds": float}, in order, in as few
        requests as the limits allow. No cache: the corpus script keeps its own store."""
        out: list[np.ndarray] = []
        batch: list[dict[str, Any]] = []
        size = 0
        for it in items:
            n = len(it.get("audio", b"")) + len(it.get("text", "").encode())
            if batch and (len(batch) >= MAX_REQUEST_ITEMS or size + n > MAX_REQUEST_BYTES):
                out.extend(self._send(batch))
                batch, size = [], 0
            batch.append(it)
            size += n
        if batch:
            out.extend(self._send(batch))
        return out

    def embed_text(self, text: str, prefix: str | None = QUERY_PREFIX) -> np.ndarray:
        """One text as a retrieval query (prefixed the way the model was trained for search), cached by its words."""
        full = (prefix or "") + " ".join(text.split())
        key = "text:" + hashlib.sha1(f"{MODEL}|{self.dimension}|{full}".encode()).hexdigest()
        v = self._cached(key)
        if v is None:
            v = self.embed_items([{"text": full}])[0]
            self._remember(key, v, {"kind": "text", "text": full[:160]})
            self.embedded_now.append(f"text {text[:60]!r}")
        return v

    def embed_audio(self, clips: list[tuple[np.ndarray, int]], labels: list[str] | None = None) -> list[np.ndarray]:
        """One vector per clip (frames x channels, rate), each prepared like the corpus; clips over MAX_WINDOW_SECONDS
        are windowed and averaged. Cached by the prepared payload's hash."""
        todo: list[tuple[int, int, bytes, float]] = []     # (clip index, window index, payload, seconds)
        parts: list[list[np.ndarray | None]] = []
        keys: list[list[str]] = []
        for ci, (x, sr) in enumerate(clips):
            pl = payloads(np.asarray(x), sr)
            parts.append([None] * len(pl))
            keys.append([])
            for wi, ((_start, length), data) in enumerate(pl):
                key = "audio:" + hashlib.sha1(f"{MODEL}|{self.dimension}|{PREP_VERSION}|".encode() + data).hexdigest()
                keys[ci].append(key)
                v = self._cached(key)
                if v is None:
                    todo.append((ci, wi, data, max(MIN_SECONDS, length)))
                else:
                    parts[ci][wi] = v
        if todo:
            vectors = self.embed_items([{"audio": data, "seconds": secs} for _c, _w, data, secs in todo])
            for (ci, wi, _data, secs), v in zip(todo, vectors):
                parts[ci][wi] = v
                self._remember(keys[ci][wi], v, {"kind": "audio", "seconds": secs, "label": (labels or [None] * len(clips))[ci]})
                self.embedded_now.append((labels[ci] if labels else f"clip {ci}") + (f" window {wi}" if len(parts[ci]) > 1 else ""))
        return [normalize(np.mean(np.stack([v for v in ws if v is not None]), axis=0)) for ws in parts]


# ----------------------------------------------------------------------------- building the corpus index (the script)

def plan(items: list[dict[str, Any]], store: Store) -> dict[str, Any]:
    """Which items the script must send: those the store lacks, whose content hash changed, or everything when the
    preparation version, model or dimension changed. Identical content under several paths (Lyria keeps a piece twice)
    is sent once. Also the items whose files are gone, and the cost."""
    full = store.exists and (store.meta.get("prep_version") != PREP_VERSION or store.meta.get("model") != MODEL or store.dimension != DIMENSION)
    todo, skipped, unique = [], 0, {}
    for it in items:
        h = content_hash(it["path"], it.get("samplerate"), it.get("channels"))
        it = {**it, "hash": h, "stat": file_stat(it["path"])}
        if it.get("seconds") is None:
            it["seconds"] = audio_seconds(it["path"], it.get("samplerate"), it.get("channels")) or 0.0
        rec = store.items.get(it["id"])
        if not full and rec and rec.get("hash") == h and rec.get("prep_version", PREP_VERSION) == PREP_VERSION:
            skipped += 1
            continue
        todo.append(it)
        unique.setdefault(h, it)
    present = {it["id"] for it in items}
    gone = [rid for rid, rec in store.items.items() if not rec.get("parent") and rid not in present]
    seconds = sum(billed_seconds(it["seconds"]) for it in unique.values())
    n_windows = sum(len(windows(it["seconds"])) for it in unique.values())
    by_kind: dict[str, int] = {}
    for it in todo:
        by_kind[it["kind"]] = by_kind.get(it["kind"], 0) + 1
    return {"todo": todo, "to_send": len(unique), "skipped_unchanged": skipped, "gone": gone, "full_rebuild": bool(full), "by_kind": by_kind,
            "windows": n_windows, "requests_estimate": requests_needed([length for it in unique.values() for _s, length in windows(it["seconds"])]),
            "cost": estimate(seconds)}


def requests_needed(window_seconds: list[float]) -> int:
    """How many requests the batching limits allow for windows of these lengths, each sent as a prepared WAV."""
    n, count, size = 0, 0, 0
    for length in window_seconds:
        nbytes = int(max(MIN_SECONDS, length) * SEND_SAMPLERATE * 2) + 44
        if count and (count >= MAX_REQUEST_ITEMS or size + nbytes > MAX_REQUEST_BYTES):
            n += 1
            count, size = 0, 0
        count += 1
        size += nbytes
    return n + (1 if count else 0)


def build(plan_: dict[str, Any], store: Store, embedder: Embedder, progress: Callable[[str], None] | None = None, limit: int | None = None) -> dict[str, Any]:
    """Embed the planned items into `store`: files are read one at a time, their windows fill requests up to the
    batching limits (so many short sounds share a request), a file is written to the store once all its windows are
    back, and the store is saved after every request so a crash loses nothing. Files that cannot be read are reported
    and skipped; a failed request stops the run (every later one would fail the same way). `limit` caps the files."""
    say = progress or (lambda _t: None)
    groups: dict[str, list[dict[str, Any]]] = {}
    for it in plan_["todo"]:
        groups.setdefault(it["hash"], []).append(it)
    for rid in plan_["gone"]:
        store.drop(rid)
        say(f"dropped {rid}: its file is gone")
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    unreadable: list[dict[str, Any]] = []
    results: dict[str, list[np.ndarray | None]] = {}
    spans: dict[str, list[tuple[float, float]]] = {}
    batch: list[tuple[str, int, bytes, float]] = []      # (hash, window, payload, billed seconds)
    size = 0
    finished = 0

    def finish(h: str) -> None:
        nonlocal finished
        vectors = [v for v in results[h] if v is not None]
        mean = normalize(np.mean(np.stack(vectors), axis=0))
        for it in groups[h]:
            record = {k: it.get(k) for k in ("kind", "path", "name", "slot", "take_kind", "bpm", "samplerate", "channels") if it.get(k) is not None}
            record.update({"hash": h, "stat": it["stat"], "seconds": round(float(it["seconds"]), 3), "windows": len(vectors), "prep_version": PREP_VERSION, "embedded": stamp})
            store.drop(it["id"])
            store.put(it["id"], mean, record)
            if len(vectors) > 1:
                for wi, ((start, length), v) in enumerate(zip(spans[h], vectors)):
                    store.put(f"{it['id']}#w{wi}", v, {"kind": it["kind"], "parent": it["id"], "window": wi, "start_s": start, "seconds": length, "path": it["path"]})
        finished += 1

    def flush() -> None:
        nonlocal batch, size
        if not batch:
            return
        vectors = embedder.embed_items([{"audio": data, "seconds": secs} for _h, _w, data, secs in batch])
        touched: list[str] = []
        for (h, wi, _data, _secs), v in zip(batch, vectors):
            results[h][wi] = v
            if h not in touched:
                touched.append(h)
        for h in touched:
            if all(v is not None for v in results[h]):
                finish(h)
        store.save()
        say(f"request {embedder.requests}: {len(batch)} window{'s' if len(batch) != 1 else ''}, {sum(b[3] for b in batch):.0f} s of audio; "
            f"files done {finished}/{len(groups)}, {embedder.audio_seconds_sent:.0f} s sent so far")
        batch, size = [], 0

    queued = 0
    for h, group in groups.items():
        if limit is not None and queued >= limit:
            break
        first = group[0]
        try:
            x, sr = read_audio(first["path"], first.get("samplerate"), first.get("channels"))
            pl = payloads(x, sr)
        except Exception as e:
            unreadable.append({"id": first["id"], "error": f"{type(e).__name__}: {e}"})
            say(f"skipped {first['id']}: {type(e).__name__}: {e}")
            continue
        results[h] = [None] * len(pl)
        spans[h] = [span for span, _data in pl]
        for wi, ((_start, length), data) in enumerate(pl):
            if batch and (len(batch) >= MAX_REQUEST_ITEMS or size + len(data) > MAX_REQUEST_BYTES):
                flush()
            batch.append((h, wi, data, max(MIN_SECONDS, length)))
            size += len(data)
        queued += 1
    flush()
    store.save()
    return {"embedded": finished, "unreadable": unreadable, "requests": embedder.requests, "audio_seconds_sent": round(embedder.audio_seconds_sent, 1),
            "usd_estimate": round(embedder.audio_seconds_sent * USD_PER_AUDIO_SECOND, 4), "store": store.path, **store.status()}


# ----------------------------------------------------------------------------- queries (the server)

def _safe_take_id(take_id: str) -> bool:
    return bool(take_id) and not any(c in take_id for c in "/\\\x00") and take_id not in (".", "..")


def resolve_reference(ref: str, library: L.Library | None = None, store: Store | None = None) -> dict[str, Any]:
    """What a reference names: a library sound (slot number or id), a take id, an embedded piece ("piece:<name>"), an
    audio file path, or, failing all of those, words. Audio references carry `path` (and rate/channels for raw PCM)."""
    lib = library or L.Library()
    text = str(ref).strip()
    rec = lib.get(text)
    if rec is not None and (rec.get("source") or {}).get("path") and os.path.isfile(rec["source"]["path"]):
        return {"kind": "sound", "id": rec["id"], "label": f"{rec['id']} {rec.get('name') or ''}".strip(), "path": rec["source"]["path"],
                "samplerate": rec.get("samplerate"), "channels": rec.get("channels")}
    if _safe_take_id(text):
        info = C.read_json(os.path.join(C.HOME, "takes", text + ".json"))
        if info and os.path.isfile(info.get("wav") or ""):
            return {"kind": "take", "id": f"take:{text}", "label": text, "path": info["wav"], "info": info}
    if store is not None and text in store.items and os.path.isfile(store.items[text].get("path") or ""):
        it = store.items[text]
        return {"kind": it.get("kind", "piece"), "id": text, "label": text, "path": it["path"]}
    path = os.path.expanduser(text)
    if os.path.isfile(path) and os.path.splitext(path)[1].lower() in (".wav", ".aif", ".aiff", ".flac", ".mp3", ".ogg", ".pcm"):
        stem = os.path.splitext(os.path.basename(path))[0]
        lib_dir = os.path.realpath(os.path.join(C.HOME, "library"))
        real = os.path.realpath(path)
        rid = f"piece:{stem}" if real.startswith(lib_dir + os.sep) else f"file:{real}"
        return {"kind": "piece" if rid.startswith("piece:") else "file", "id": rid, "label": os.path.basename(path), "path": path}
    return {"kind": "text", "id": None, "label": text[:80], "text": text}


def reference_vector(ref: dict[str, Any], embedder: Embedder, store: Store | None = None, start_s: float | None = None, seconds: float | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """The vector of a resolved reference: a stored one when the whole item is indexed (free), otherwise embedded now
    (a window of it when start_s/seconds are given; the first MAX_WINDOW_SECONDS of a longer file otherwise, said so)."""
    if ref["kind"] == "text":
        return embedder.embed_text(ref["text"]), {"source": "text", "embedded_now": True}
    window = start_s is not None or seconds is not None
    if store is not None and ref.get("id") and not window:
        v = store.vector(ref["id"])
        if v is not None:
            return v, {"source": "index", "embedded_now": False}
    x, sr = read_audio(ref["path"], ref.get("samplerate"), ref.get("channels"))
    total = len(x) / sr
    note = None
    if window:
        a = int(round(max(0.0, start_s or 0.0) * sr))
        b = int(round(((start_s or 0.0) + (seconds or MAX_WINDOW_SECONDS)) * sr))
        x = x[a:b]
        if not len(x):
            raise ValueError(f"the window from {start_s} s lies beyond the end of {ref['label']} ({total:.1f} s)")
    elif total > MAX_WINDOW_SECONDS:
        x = x[: int(MAX_WINDOW_SECONDS * sr)]
        note = f"only the first {MAX_WINDOW_SECONDS:.0f} s of {total:.0f} s were embedded; pass start_s/seconds for another window"
    v = embedder.embed_audio([(x, sr)], labels=[ref["label"]])[0]
    out = {"source": "embedded now", "embedded_now": True, "seconds": round(len(x) / sr, 2)}
    if note:
        out["note"] = note
    return v, out


def song_positions(info: dict[str, Any], total_seconds: float) -> list[dict[str, Any]]:
    """The (start, length) of every song position in a stitched render, from the take's record (bars per position at
    its BPM); a take that is not a song is one span."""
    positions = info.get("positions") or []
    bpm = float(info.get("bpm") or 0)
    if info.get("kind") != "song" or not positions or bpm <= 0:
        return [{"position": None, "start_s": 0.0, "seconds": round(total_seconds, 3)}]
    bar_s = 240.0 / bpm
    out, start = [], 0.0
    for p in positions:
        length = float(p.get("bars") or 1) * bar_s
        out.append({"position": p.get("position"), "scene": p.get("scene"), "bars": p.get("bars"), "start_s": round(start, 3), "seconds": round(min(length, max(0.0, total_seconds - start)), 3)})
        start += length
    return [p for p in out if p["seconds"] > 0.05]


def vibe_distance(x: np.ndarray, sr: int, references: list[dict[str, Any]], embedder: Embedder, positions: list[dict[str, Any]] | None = None,
                  store: Store | None = None) -> dict[str, Any]:
    """Distance (1 - cosine) of audio to each reference, for the whole and per position, each beside the 4-band
    spectral reading of the same span. References are resolved dicts (resolve_reference) or {"label", "vector"}."""
    spans = positions or [{"position": None, "start_s": 0.0, "seconds": round(len(x) / sr, 3)}]
    refs = []
    for ref in references:
        if "vector" in ref:
            refs.append((ref, np.asarray(ref["vector"], dtype=np.float32), {"source": "given"}))
        else:
            v, how = reference_vector(ref, embedder, store)
            refs.append((ref, v, how))
    whole_vec = embedder.embed_audio([(x, sr)], labels=["take"])[0]
    clips = [(x[int(round(p["start_s"] * sr)): int(round((p["start_s"] + p["seconds"]) * sr))], sr) for p in spans]
    span_vecs = embedder.embed_audio(clips, labels=[f"position {p['position']}" if p.get("position") else "take" for p in spans]) if len(spans) > 1 else [whole_vec]
    out_refs = []
    for ref, v, how in refs:
        out_refs.append({"reference": ref["label"], "kind": ref["kind"], **how, "distance": round(1.0 - cosine(whole_vec, v), 4),
                         "per_position": [{"position": p.get("position"), "distance": round(1.0 - cosine(sv, v), 4)} for p, sv in zip(spans, span_vecs)] if len(spans) > 1 else None})
    spectral = an.spectral_mix_report(x, sr)
    per_pos = []
    if len(spans) > 1:
        for p, (clip, _sr) in zip(spans, clips):
            rep = an.spectral_mix_report(clip, sr)
            per_pos.append({**{k: p.get(k) for k in ("position", "scene", "bars", "start_s", "seconds")}, "rms_dbfs": rep.get("rms_dbfs"),
                            "bands_dbfs": rep.get("bands_dbfs"), "warnings": rep.get("warnings")})
    nearest = min(out_refs, key=lambda r: r["distance"])["reference"] if out_refs else None
    return {"seconds": round(len(x) / sr, 2), "references": out_refs, "nearest": nearest, "spectral": spectral, "positions": per_pos or None,
            "paid_requests": embedder.requests, "audio_seconds_sent": round(embedder.audio_seconds_sent, 1), "embedded_now": embedder.embedded_now,
            "reading": "distance = 1 - cosine similarity in gemini-embedding-2's space: smaller is closer; compare references against each "
                       "other and positions against each other rather than reading one number alone. The spectral report is the "
                       "measured balance (levels, bands); the distances are about character, not tuning or timing."}
