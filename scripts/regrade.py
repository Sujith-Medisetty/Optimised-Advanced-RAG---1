"""Re-grade stored runs with the current scorer (8: every answer graded by the judge, by meaning).

What it does, for each run named: the answers stay exactly as recorded; each one's verdict is worked out again by
`score_answer` (an error stays an error, a `never` code word is a hard fail, everything else becomes "unscored",
waiting for the judge), the old word-rule fields (`missing`, `anchors`) are cleared, and the run's fingerprint records
scorer 8 with a note. No model is called here and nothing is spent. Then grade the answers with the judge (that uses
the model key and needs the owner's permission):

    PYTHONPATH=src python scripts/regrade.py RUN [RUN ...]
    rag eval-judge RUN --yes      (or "Judge this run again" on the run's page)

The results database is copied first (data/eval/results.before-regrade-<time>.sqlite), so nothing is lost.
"""

from __future__ import annotations

import argparse
import sqlite3
import time
from dataclasses import replace
from pathlib import Path

from rag.config import Settings
from rag.eval import qsets
from rag.eval.questions import EvalQuestion
from rag.eval.results import AdminStore, AnswerRecord
from rag.eval.scoring import SCORER_VERSION, score_answer


def regraded(records: list[AnswerRecord], questions: dict[str, EvalQuestion]) -> list[AnswerRecord]:
    out = []
    for r in records:
        q = questions.get(r.qid)
        if q is None or r.verdict == "error":
            out.append(r)
            continue
        sc = score_answer(q, r.answer, r.sources, r.error)
        out.append(replace(r, verdict=sc.verdict, missing=[], forbidden=list(sc.forbidden), anchors=None,
                           page_ok=sc.page_ok, page_exact=sc.page_exact, judged_by="", judge_failed=False,
                           declined=None))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()
    s = Settings()
    path = Path(s.data_dir) / "eval" / "results.sqlite"
    backup = path.with_name(f"results.before-regrade-{time.strftime('%Y%m%d-%H%M%S')}.sqlite")
    src = sqlite3.connect(path)
    try:
        with sqlite3.connect(backup) as dst:
            src.backup(dst)
    finally:
        src.close()
    print(f"backed up to {backup}")
    store = AdminStore(path)
    try:
        for rid in args.runs:
            run = store.run(rid)
            if run is None:
                print(f"{rid}: unknown run")
                continue
            if (run["fingerprint"].get("mode") or "answers") != "answers":
                print(f"{rid}: a search-only run has no answers to grade")
                continue
            questions = qsets.questions_by_id(store, run["set"])
            new = regraded(store.answers(rid), questions)
            note = f"Re-graded {time.strftime('%Y-%m-%d')} for scorer {SCORER_VERSION} (judge, by meaning)"
            store.replace_scoring(rid, new, SCORER_VERSION, note)
            counts: dict[str, int] = {}
            for r in new:
                counts[r.verdict] = counts.get(r.verdict, 0) + 1
            print(f"{rid} ({run['label']}): {counts}; now judge it: rag eval-judge {rid} --yes")
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
