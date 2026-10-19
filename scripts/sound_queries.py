#!/usr/bin/env python3
"""Ask the sound library by meaning: embed text queries with gemini-embedding-2 (paid, a fraction of a cent each, cached
by the words) and rank the indexed sounds, and optionally the Lyria pieces and takes, by cosine similarity with the
library's filters; or ask by example (a slot, a take id, a piece id or a WAV) from the stored vectors, which costs nothing.

    uv run python scripts/sound_queries.py --query "a cracking drum and bass snare" --labels snare --limit 10
    uv run python scripts/sound_queries.py --set-file ~/Music/ko-bridge/songs/<song>-queries.json    # several queries, each with filters
    uv run python scripts/sound_queries.py --like 604 --kinds sound piece                            # by example, no request

A set file is JSON: {"name": "...", "queries": [{"name": "kick", "text": "...", "labels": ["kick"], "max_seconds": 0.6,
"bank": "kick", "exclude": ["placeholder-name"], "limit": 10}, ...]} (filters as search_sounds takes them, plus "kinds").
Results print as a table and land in ~/Music/ko-bridge/notes/sound-queries-<name>-<stamp>.json for a session to read.
The vector index must exist (scripts/embed_sounds.py); GEMINI_API_KEY comes from the secrets file and is never printed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from ko_bridge import embeddings as EMB
from ko_bridge import gemini_producer as GP
from ko_bridge import library as L

NOTES = os.path.expanduser("~/Music/ko-bridge/notes")
FILTERS = ("labels", "exclude", "min_seconds", "max_seconds", "pitched", "bank", "on_device", "pitch_class")


def run_query(q: dict, lib: L.Library, store: EMB.Store, emb: EMB.Embedder) -> dict:
    filters = {k: q.get(k) for k in FILTERS}
    kinds = tuple(q.get("kinds") or ("sound",))
    limit = int(q.get("limit") or 12)
    exclude_ids: set[str] = set()
    if q.get("text"):
        vec = emb.embed_text(q["text"])
        how = {"source": "text", "text": q["text"]}
    else:
        ref = EMB.resolve_reference(str(q["like"]), lib, store)
        vec, how = EMB.reference_vector(ref, emb, store, start_s=q.get("start_s"), seconds=q.get("seconds"))
        how = {**how, "like": q["like"], "kind": ref["kind"], "label": ref["label"]}
        if ref.get("id"):
            exclude_ids.add(ref["id"])

    def keep(rid: str, rec: dict) -> bool:
        if rec.get("kind") == "sound":
            return rid in lib.records and L.Library.matches(lib.records[rid], **filters)
        secs = rec.get("seconds") or 0.0
        return (filters["min_seconds"] is None or secs >= filters["min_seconds"]) and (filters["max_seconds"] is None or secs <= filters["max_seconds"])

    rows = []
    for rid, sim in store.search(vec, limit=limit, kinds=kinds, keep=keep, exclude=exclude_ids or None):
        rec = lib.records.get(rid)
        row = L.Library.row(rec) if rec is not None else {"id": rid, **{k: store.items.get(rid, {}).get(k) for k in ("kind", "name", "path", "seconds", "take_kind")}}
        row["similarity"] = round(sim, 4)
        rows.append(row)
    return {"name": q.get("name") or (q.get("text") or str(q.get("like")))[:40], "query": how, "filters": {k: v for k, v in filters.items() if v is not None},
            "kinds": list(kinds), "sounds": rows}


def print_result(res: dict) -> None:
    print(f"\n== {res['name']}: {res['query'].get('text') or ('like ' + str(res['query'].get('label')))} {res['filters'] or ''}")
    for row in res["sounds"]:
        if row.get("category"):
            print(f"   {str(row.get('slot')):>4} {str(row.get('name'))[:22]:22} {str(row.get('category')):10} {row['similarity']:.3f} {row.get('seconds')} s "
                  f"{str(row.get('pitch') or '')[:12]:12} {str(row.get('character'))[:60]}")
        else:
            print(f"   {str(row.get('kind')):5} {str(row.get('name'))[:48]:48} {row['similarity']:.3f} {row.get('seconds')} s")


def main() -> int:
    ap = argparse.ArgumentParser(description="Rank library sounds by meaning (paid text queries) or by example (free)")
    ap.add_argument("--query", action="append", default=[], help="text to search by meaning (repeatable; paid, cached)")
    ap.add_argument("--like", action="append", default=[], help="an example: slot, library id, take id, piece id or WAV path (repeatable; stored vectors, free unless the example is not indexed)")
    ap.add_argument("--set-file", default=None, help="a JSON set of queries with per-query filters (kept outside the repository)")
    ap.add_argument("--labels", nargs="*", default=None)
    ap.add_argument("--exclude", nargs="*", default=None)
    ap.add_argument("--bank", default=None)
    ap.add_argument("--min-seconds", type=float, default=None)
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--pitched", type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    ap.add_argument("--kinds", nargs="*", default=None, choices=list(EMB.KINDS))
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--name", default=None, help="name for the notes file (default: the set's name or the stamp)")
    a = ap.parse_args()
    queries: list[dict] = []
    set_name = a.name
    if a.set_file:
        s = json.load(open(os.path.expanduser(a.set_file)))
        queries += s.get("queries", [])
        set_name = set_name or s.get("name")
    common = {"labels": a.labels, "exclude": a.exclude, "bank": a.bank, "min_seconds": a.min_seconds, "max_seconds": a.max_seconds,
              "pitched": a.pitched, "kinds": a.kinds, "limit": a.limit}
    queries += [{"text": t, **common} for t in a.query] + [{"like": l, **common} for l in a.like]
    if not queries:
        ap.error("give --query, --like or --set-file")
    lib = L.Library()
    store = EMB.Store.load()
    status = EMB.index_status(store, lib)
    if not store.exists:
        print(f"no vector index: run scripts/embed_sounds.py first ({status.get('action')})", file=sys.stderr)
        return 2
    if status.get("stale"):
        print(f"note: the index is stale ({status['missing']} missing, {status['changed']} changed); scripts/embed_sounds.py updates it", file=sys.stderr)
    if any(q.get("text") for q in queries) and not GP._api_key():
        print("no GEMINI_API_KEY: text queries are embedded by a paid request; put the key in ~/Music/ko-bridge/secrets.env", file=sys.stderr)
        return 2
    emb = EMB.Embedder()
    results = []
    for q in queries:
        try:
            res = run_query(q, lib, store, emb)
        except (GP.GeminiUnavailable, EMB.EmbeddingError) as e:
            print(f"stopped: {e}", file=sys.stderr)
            return 3
        print_result(res)
        results.append(res)
    os.makedirs(NOTES, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = os.path.join(NOTES, f"sound-queries-{set_name or stamp}-{stamp}.json")
    json.dump({"time": stamp, "index": {k: status.get(k) for k in ("items", "built", "stale", "missing", "changed")},
               "paid_requests": emb.requests, "texts_sent": emb.texts_sent, "audio_seconds_sent": round(emb.audio_seconds_sent, 1), "results": results},
              open(out, "w"), indent=1, default=str)
    print(f"\nsaved {out} ({emb.requests} paid requests, {emb.texts_sent} texts)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
