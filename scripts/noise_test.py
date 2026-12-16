"""The noise test (eval item 45, B8), see src/rag/eval/noise.py: right answers as related-but-useless passages crowd
out the one that holds the answer (0%, 50%, 75%, 90%, then 100%: the answer taken away).

Usage: PYTHONPATH=src python scripts/noise_test.py [--set Golden-v1] [--questions 12] [--plan-only]
Each level is saved as a normal run of the set "Noise-B8" ("Noise 75% · Golden-v1"), so Results and Compare show it,
and is graded by the judge model saved in Settings. Answers use the chat model saved in Settings (with its thinking
level). Uses the person's keys (chat model and judge; Voyage for one search per question): needs the owner's
permission (rag eval-allow). --plan-only makes the searches and prints the plan, without the chat model or judge."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from rag.api.evals_view import run_detail
from rag.config import load_settings
from rag.eval import permission, qsets
from rag.eval.agent_eval import open_live, run_eval
from rag.eval.noise import DISTRACTORS, plans_for, share, without_answer
from rag.eval.questions import question_dict
from rag.eval.results import AdminStore, store_path

SET = "Noise-B8"
ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", default="Golden-v1", help="the question set to take facts questions from")
    ap.add_argument("--questions", type=int, default=12)
    ap.add_argument("--user", help="the account to run as (default: the first active admin)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()
    s = load_settings()
    permission.require(s.data_dir)
    store = AdminStore(store_path(s.data_dir))
    try:
        source = store.qset(args.set)
        questions = list(qsets.questions_by_id(store, args.set).values())
        plans = plans_for(s, args.user, questions, args.questions)
        print(f"{len(plans)} questions fit (of {len(questions)} in {args.set}):")
        for p in plans:
            print(f"  {p.question.id:10} {p.question.question[:80]}")
        if args.plan_only or not plans:
            return 0 if plans else 1
        store.put_qset(SET, list(source["requires"]) if source else [],
                       [question_dict(p.question) for p in plans] + [question_dict(without_answer(p.question))
                                                                     for p in plans],
                       source["checked"] if source else None)
        levels = [(n, True) for n in DISTRACTORS] + [(max(DISTRACTORS), False)]
        summary = []
        for n, evidence in levels:
            pct = share(n, evidence)
            asked = [p.question if evidence else without_answer(p.question) for p in plans]
            live = open_live(s, args.user, fixed={p.question.question: (p.passages(n, evidence), p.scores)
                                                  for p in plans})
            try:
                rid = run_eval(asked, live.answer, store, label=f"Noise {pct}% · {args.set}", set_name=SET,
                               fingerprint={**live.fingerprint, "noise": {"distractors": n, "evidence": evidence}},
                               workers=args.workers, rerank_candidates=live.rerank_candidates, locate=live.locate,
                               guard=lambda: permission.require(s.data_dir))
            finally:
                live.close()
            subprocess.run([sys.executable, "-m", "rag.cli", "eval-judge", rid, "--yes"], cwd=ROOT, check=True)
            detail = run_detail(store, rid) or {"answers": []}
            right = sum(1 for a in detail["answers"] if a.get("verdict") == "pass")
            summary.append((pct, right, len(detail["answers"]), rid))
            print(f"Noise {pct:3}%: {right}/{len(detail['answers'])} right  ({rid})", flush=True)
        print("\nnoise  right")
        for pct, right, total, rid in summary:
            print(f"{pct:4}%  {right}/{total}  {rid}")
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
