#!/usr/bin/env python3
"""Embed every library sound with Gemini Embedding 2 into
~/Music/ko-bridge/library/embeddings.npz (paid: $0.00016 per second of audio sent, about 25 tokens a second).

    uv run python scripts/embed_sounds.py --dry-run           # what would be sent and what it costs; no request is made
    uv run python scripts/embed_sounds.py                     # embed what is new or changed; asks before spending
    uv run python scripts/embed_sounds.py --yes               # does not ask; without a terminal nothing is sent unless this is given
    uv run python scripts/embed_sounds.py --limit 20          # a first trial on twenty files
    uv run python scripts/embed_sounds.py --status            # the store and its freshness; no request

The corpus is the sample library's records (the newest backup's PCM, cached device reads, imports and extracted sounds)
and nothing else: takes and other recordings are never indexed. Incremental: a content hash per file skips what is
unchanged, identical content under two paths is sent once, audio over 180 s is cut into equal windows, and the store is
saved after every request; records that left the library leave the store. GEMINI_API_KEY comes from the secrets file through
config.load_secrets and is never printed; request errors are scrubbed of it.
"""
from __future__ import annotations

import argparse
import json
import sys

from ko_bridge import embeddings as EMB
from ko_bridge import gemini_producer as GP
from ko_bridge import library as L

def main() -> int:
    ap = argparse.ArgumentParser(description="Embed the ko-bridge sound corpus with gemini-embedding-2 (paid, incremental)")
    ap.add_argument("--dry-run", action="store_true", help="list what would be sent and the cost; make no request")
    ap.add_argument("--status", action="store_true", help="the store's summary and freshness; make no request")
    ap.add_argument("--yes", action="store_true", help="do not ask before spending")
    ap.add_argument("--limit", type=int, default=None, help="embed at most this many files this run (a trial)")
    a = ap.parse_args()

    lib = L.Library()
    if not lib.records:
        print(f"the library index at {lib.path} is empty: run rebuild_library (or ko-bridge backup) first", file=sys.stderr)
    store = EMB.Store.load()
    if a.status:
        print(json.dumps(EMB.index_status(store, lib), indent=1))
        return 0

    items = EMB.corpus(lib)
    print(f"corpus: {len(items)} library sounds; hashing files ...", file=sys.stderr)
    p = EMB.plan(items, store)
    report = {"store": store.path, "store_exists": store.exists, "model": EMB.MODEL, "dimension": EMB.DIMENSION, "prep_version": EMB.PREP_VERSION,
              "corpus_items": len(items), "to_embed": len(p["todo"]), "by_kind": p["by_kind"], "distinct_files_to_send": p["to_send"],
              "skipped_unchanged": p["skipped_unchanged"], "gone": len(p["gone"]), "full_rebuild": p["full_rebuild"],
              "windows": p["windows"], "requests_estimate": p["requests_estimate"], "cost": p["cost"]}
    if a.limit is not None:
        report["limit"] = a.limit
    print(json.dumps(report, indent=1))
    if a.dry_run:
        return 0
    if not p["todo"] and not p["gone"]:
        print("nothing to do: the store is complete and current", file=sys.stderr)
        return 0
    if p["todo"] and not a.yes and not sys.stdin.isatty():
        print(f"nothing sent: this would cost about ${p['cost']['usd_estimate']}, and there is no terminal to ask at; pass --yes to spend it", file=sys.stderr)
        return 1
    if p["todo"] and not GP._api_key():
        print("no GEMINI_API_KEY: put it in ~/Music/ko-bridge/secrets.env (never in the repository) and run again", file=sys.stderr)
        return 2
    if p["todo"] and not a.yes:
        answer = input(f"send {p['to_send']} files ({p['cost']['audio_seconds']} s of audio, about ${p['cost']['usd_estimate']}) to {EMB.MODEL}? [y/N] ")
        if answer.strip().lower() not in ("y", "yes"):
            print("nothing sent", file=sys.stderr)
            return 1
    emb = EMB.Embedder(cache=False)
    try:
        summary = EMB.build(p, store, emb, progress=lambda t: print(t, file=sys.stderr), limit=a.limit)
    except (GP.GeminiUnavailable, EMB.EmbeddingError) as e:
        print(f"stopped: {e}\nthe store at {store.path} keeps what was embedded so far; run again to continue", file=sys.stderr)
        return 3
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
