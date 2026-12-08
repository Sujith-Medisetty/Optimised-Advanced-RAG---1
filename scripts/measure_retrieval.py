"""Retrieval only (no answering model): how often is a page that holds the answer among the top-k search results?

Uses the saved Voyage key (the owner's permission is required), the app's real index and the same search the assistant
uses, with the question as the query. Reports hit@k and recall@k by page for a question set, split by question kind.
Usage: PYTHONPATH=src python scripts/measure_retrieval.py eval/sets/eba.json [--rerank-candidates 40] [--top-k 8]
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

from rag.config import Settings
from rag.eval import permission
from rag.eval.questions import load_questions
from rag.eval.scoring import page_matches

KS = (1, 3, 5, 8, 12)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("questions")
    ap.add_argument("--rerank-candidates", type=int)
    ap.add_argument("--top-k", type=int, default=max(KS))
    ap.add_argument("--json")
    args = ap.parse_args()
    s = Settings()  # type: ignore[call-arg]
    permission.require(s.data_dir)
    from rag import credentials
    from rag.api.db import AppDB
    from rag.api.settings import SettingsService
    from rag.api.vault import load_box
    from rag.app import build_app
    from rag.tools import Tools

    db = AppDB(s.data_dir / "app.db")
    prefs = SettingsService(db, load_box(s.settings_key, s.data_dir), s)
    over: dict[str, Any] = {**prefs.workspace_overrides()}
    if args.rerank_candidates:
        over["search_rerank_candidates"] = args.rerank_candidates
    effective = s.model_copy(update=over)
    prefs.set_policy(effective)
    user = next(u for u in db.users() if u.is_admin and not u.disabled)
    creds = prefs.service_credentials(user.id)
    rag = build_app(effective, deferred=True)
    name, questions = load_questions(args.questions)
    tools = Tools(rag, ("admin",), viewer=user.id)
    rows: list[dict[str, Any]] = []
    t_all = time.monotonic()
    for q in questions:
        if q.kind == "abstain" or not q.pages:
            continue
        t0 = time.monotonic()
        with credentials.using(creds):
            found = tools.search_docs(q.question, top_k=args.top_k)
        ms = (time.monotonic() - t0) * 1000
        results = [{"path": c.get("source_path", ""), "page_start": c.get("page_start"), "page_end": c.get("page_end")}
                   for c in (r.get("citation", {}) for r in found.get("results", []))]
        first = next((i + 1 for i in range(len(results)) if page_matches(q, results[: i + 1])), None)
        rows.append({"id": q.id, "kind": q.kind, "group": q.group, "rank": first, "ms": round(ms)})
    rag.close()
    db.close()
    n = len(rows)
    print(f"{name}: {n} questions with a known page; search settings: rerank candidates "
          f"{effective.search_rerank_candidates}, top_k {args.top_k}")
    for k in KS:
        hit = sum(1 for r in rows if r["rank"] is not None and r["rank"] <= k)
        print(f"  hit@{k:<2} {hit / n:6.1%}   ({hit}/{n})")
    mrr = statistics.fmean(1 / r["rank"] if r["rank"] else 0 for r in rows)
    print(f"  MRR   {mrr:.3f}   median search {statistics.median(r['ms'] for r in rows):.0f} ms   "
          f"total {time.monotonic() - t_all:.0f} s")
    miss = [r for r in rows if r["rank"] is None or r["rank"] > 8]
    print(f"  not in the top 8: {len(miss)} -> {[r['id'] for r in miss]}")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
