"""Chunk-size experiment (eval plan item 3), see src/rag/eval/chunk_exp.py.

  build: index the sets' files into one copy per size (its own folder and collection; the live index is not touched)
  run:   a search-only test of each set on each copy, saved as normal runs ("Chunks 300 · Golden-v1") so Results and
         Compare show them
  clean: delete the copies and their collections

Usage: PYTHONPATH=src python scripts/chunk_experiment.py build|run|clean [--sizes 300 500 800]
       [--sets Golden-v1 NIST-Plain-Words]
Uses the person's Voyage key (embeddings and reranking): needs the owner's permission (rag eval-allow)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from rag.config import Settings
from rag.eval import chunk_exp, qsets
from rag.eval.agent_eval import open_search, run_eval
from rag.eval.results import AdminStore, store_path
from rag.store.manifest import SqliteManifest, SqliteStore


def uploads(settings: Settings, names: set[str]) -> dict[str, Path]:
    """File name (lower case) -> its uploaded path, from the live passages database (read only)."""
    m = SqliteManifest(SqliteStore(settings.store_path or settings.data_dir / "store.sqlite"))
    out: dict[str, Path] = {}
    for doc_id in m.doc_ids():
        state = m.get_doc(doc_id)
        if state and Path(state[0].source_path).name.lower() in names:
            out[Path(state[0].source_path).name.lower()] = Path(state[0].source_path)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("build", "run", "clean"))
    ap.add_argument("--sizes", type=int, nargs="+", default=[300, 500, 800])
    ap.add_argument("--sets", nargs="+", default=["Golden-v1", "NIST-Plain-Words"])
    args = ap.parse_args()
    settings = Settings()
    store = AdminStore(store_path(settings.data_dir))
    try:
        if args.action == "clean":  # needs no question set: a set whose file was deleted must not block the clean-up
            for size in args.sizes:
                chunk_exp.clean(settings, size)
                print(f"deleted copy {size}")
            return 0
        sets = {name: qsets.load(store, name) for name in args.sets}
        names = {f.lower() for _, requires, _ in sets.values() for f in requires}
        files = uploads(settings, names)
        missing = names - set(files)
        if missing:
            print("not indexed in the live app:", ", ".join(sorted(missing)))
            return 1
        if args.action == "build":
            for size in args.sizes:
                b = chunk_exp.build(settings, size, sorted(files.values()))
                print(f"copy {size}: {b.files} files, {b.passages} passages, {b.embed_tokens:,} embedding tokens, "
                      f"{b.seconds}s" + (f", FAILED: {', '.join(b.failed)}" if b.failed else ""), flush=True)
            return 0
        for size in args.sizes:
            for name, (questions, requires, version) in sets.items():
                fids = [files[f.lower()].parent.name for f in requires]
                live = open_search(settings, None, {}, fids, index_copy=chunk_exp.copy_settings(settings, size))
                try:
                    fp = {**live.fingerprint, "set_version": version, "set_hash": qsets.set_hash(store, name),
                          "run_params": {"repeats": 1, "overrides": {}, "files": len(fids), "judge": "none",
                                         "mode": "search", "chunk_size": size}}
                    label = f"Chunks {size} · {name} {time.strftime('%d %b %H:%M')}"
                    run_id = run_eval(questions, live.answer, store, label=label, set_name=name, fingerprint=fp,
                                      rerank_candidates=live.rerank_candidates, workers=4, record=live.record)
                finally:
                    live.close()
                run = store.run(run_id) or {}
                print(f"{label}: {run.get('status')} ({run_id})", flush=True)
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    sys.exit(main())
