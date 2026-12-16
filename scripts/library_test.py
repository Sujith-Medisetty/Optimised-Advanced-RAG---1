"""The library test (eval item 26, B5), see src/rag/eval/library.py: does search still find the right passage as the
library grows (a set's own files, then + 50, + 200, + 500 articles), or when it holds old drafts with other numbers?

Usage: PYTHONPATH=src python scripts/library_test.py fetch [--articles 500]   # Wikipedia pages, no keys
       PYTHONPATH=src python scripts/library_test.py run [--set Golden-v1] [--steps 0 50 200 500]
       PYTHONPATH=src python scripts/library_test.py clean                     # delete both copies
`run` indexes into two experiment copies (never the live index) and runs the set's search-only test on each step,
saved as normal runs ("Library 56 files · Golden-v1"). It uses the person's Voyage key (embedding the articles once,
then one search per question): needs the owner's permission (rag eval-allow). No chat model is used."""

from __future__ import annotations

import argparse
import sys
import time

from rag.config import Settings
from rag.eval import chunk_exp, library, qsets
from rag.eval.agent_eval import open_search, run_eval
from rag.eval.results import AdminStore, store_path
from rag.store.manifest import SqliteManifest, SqliteStore


def search_test(settings: Settings, store: AdminStore, name: str, size: int, set_name: str, files: int,
                extra: dict[str, object]) -> str:
    """One search-only run of the set on a copy, over every file in it."""
    questions, _, version = qsets.load(store, set_name)
    live = open_search(settings, None, {}, None, index_copy=chunk_exp.copy_settings(settings, size, name))
    try:
        fp = {**live.fingerprint, "set_version": version, "set_hash": qsets.set_hash(store, set_name),
              "run_params": {"repeats": 1, "overrides": {}, "files": files, "judge": "none", "mode": "search",
                             "library": {"copy": name, **extra}}}
        label = f"Library {files} files{' with old drafts' if name == 'drafts' else ''} · {set_name}"
        return run_eval(questions, live.answer, store, label=label, set_name=set_name, fingerprint=fp,
                        rerank_candidates=live.rerank_candidates, workers=4, record=live.record)
    finally:
        live.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("fetch", "run", "clean"))
    ap.add_argument("--articles", type=int, default=max(library.STEPS))
    ap.add_argument("--steps", type=int, nargs="+", default=list(library.STEPS))
    ap.add_argument("--set", default="Golden-v1")
    args = ap.parse_args()
    settings = Settings()
    base = settings.data_dir / "eval" / "library"
    size = library.live_chunk_size(settings)
    if args.action == "clean":
        for name in ("library", "drafts"):
            chunk_exp.clean(settings, size, name)
        print("deleted both copies")
        return 0
    if args.action == "fetch":
        got = library.fetch(base / "articles", args.articles)
        print(f"{len(got)} articles saved in {base / 'articles'}")
        return 0
    articles = library.saved(base / "articles")
    if len(articles) < max(args.steps):
        print(f"only {len(articles)} articles saved: run fetch first")
        return 1
    store = AdminStore(store_path(settings.data_dir))
    try:
        _, requires, _ = qsets.load(store, args.set)
        files = chunk_exp.uploaded_files(settings, {f.lower() for f in requires})
        if len(files) != len(requires):
            print("not indexed in the live app:", ", ".join(sorted({f.lower() for f in requires} - set(files))))
            return 1
        own = sorted(files.values())
        rows = []
        for n in sorted(args.steps):
            b = chunk_exp.build(settings, size, own + articles[:n], name="library")
            rid = search_test(settings, store, "library", size, args.set, b.files, {"articles": n})
            s = library.summary(store.answers(rid))
            rows.append((f"{b.files} files", s, rid))
            print(f"{b.files} files ({b.passages} passages, {b.embed_tokens:,} embedding tokens): right passage given "
                  f"{s['found']}/{s['scored']}, MRR {s['mrr']}, search {s['search_ms']} ms ({rid})", flush=True)
        live_manifest = SqliteManifest(SqliteStore(settings.store_path or settings.data_dir / "store.sqlite"))
        drafts = library.write_drafts(live_manifest, own, base / "drafts")
        b = chunk_exp.build(settings, size, own + drafts, name="drafts")
        rid = search_test(settings, store, "drafts", size, args.set, b.files, {"drafts": len(drafts)})
        copy = chunk_exp.copy_settings(settings, size, "drafts")
        m = SqliteManifest(SqliteStore(copy["store_path"]))
        doc_of = {c.chunk_id: meta.source_path for meta, _ in m.docs() for c in m.chunks(meta.doc_id)}
        recs = store.answers(rid)
        s, d = library.summary(recs), library.from_drafts(recs, doc_of, {str(p) for p in drafts})
        rows.append((f"{b.files} files with old drafts", s, rid))
        print(f"with old drafts: right passage given {s['found']}/{s['scored']}, MRR {s['mrr']}; passages from a draft "
              f"{d['from_drafts']}/{d['passages']}, a draft first {d['draft_first']} times ({rid})", flush=True)
        print(f"\n{time.strftime('%d %b %H:%M')}  library        right passage given   MRR    search")
        for label, s, rid in rows:
            print(f"  {label:28} {s['found']:3}/{s['scored']:<3}            {s['mrr']:<6} {s['search_ms']} ms  {rid}")
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    sys.exit(main())
