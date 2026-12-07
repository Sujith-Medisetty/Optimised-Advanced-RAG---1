"""Estimates what re-uploading each version should do, using the app's own splitting and comparing on the text of each
version (not the paid reader, which words layout a little differently, so expect the same shape, not equal numbers).

    PYTHONPATH=src python eval/diff_test/estimate.py OUT_DIR      (OUT_DIR = where make_versions.py wrote its files)

Prints JSON: the original's passage count and, per step, kept / added / removed / embedded. Uses no keys or services."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from rag.config import Settings
from rag.ingest.diff import plan_update
from rag.ingest.hashing import embedding_key
from rag.ingest.pipeline import chunk_markdown, diff_policy, for_parser, ingest_config

settings = Settings(_env_file=None)  # type: ignore[call-arg]  # defaults only: never reads the project's .env
cfg = ingest_config(settings)
folder = Path(sys.argv[1])
steps = sorted((p for p in folder.glob(".v*-*.md") if p.name != ".v0-original.md"), key=lambda p: int(p.name[2:].split("-")[0]))


def chunks(path: Path):  # type: ignore[no-untyped-def]
    return chunk_markdown(path.read_text(encoding="utf-8"), for_parser(cfg, "llamaparse"))


previous = chunks(folder / ".v0-original.md")
base, rows = len(previous), []
for path in steps:
    current = chunks(path)
    plan = plan_update([c.content_hash for c in previous], [c.content_hash for c in current], diff_policy(settings))
    known = {embedding_key(c, "t", "m") for c in previous}
    needed = {embedding_key(current[j], "t", "m") for j in plan.add} - known
    rows.append({"name": path.name[1:-3], "old": len(previous), "new": len(current), "kept": len(plan.keep),
                 "added": len(plan.add), "removed": len(plan.remove), "embed": len(needed), "full": plan.full_reindex})
    previous = current
print(json.dumps({"base_chunks": base, "rows": rows}))
