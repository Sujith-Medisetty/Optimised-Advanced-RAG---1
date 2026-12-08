"""Re-score stored runs with the CURRENT scorer, without a model and without changing anything stored.

Why: the check for "the document does not say" was a phrase list, and it marked correct abstentions wrong when they
were worded differently. Runs scored before the fix cannot be compared fairly with runs after it, so this recomputes
every run with the same (current) scorer and prints both numbers side by side.
Usage: PYTHONPATH=src python scripts/rescore.py RUN [RUN ...] [--questions eval/sets/eba.json] [--show-changed]
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from rag.config import Settings
from rag.eval.questions import load_questions
from rag.eval.results import ResultStore, apply_judgments, summarize
from rag.eval.scoring import score_answer


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--questions", default="eval/sets/eba.json")
    ap.add_argument("--show-changed", action="store_true")
    ap.add_argument("--compare", nargs=2, action="append", metavar=("BEFORE", "AFTER"),
                    help="also compare two runs, both re-scored with the current scorer (repeatable)")
    args = ap.parse_args()
    s = Settings()  # type: ignore[call-arg]
    store = ResultStore(Path(s.data_dir) / "eval" / "results.sqlite")
    _, questions = load_questions(args.questions)
    by_id = {q.id: q for q in questions}
    print(f"{'run':<24}{'label':<10}{'scored':>8}{'rescored':>10}{'  absent(as scored -> rescored)'}")
    for rid in args.runs:
        run = store.run(rid)
        if run is None:
            print(rid, "unknown run")
            continue
        old = store.answers(rid)
        new = []
        for r in old:
            q = by_id.get(r.qid)
            if q is None or q.kind == "judge" or r.verdict == "error":
                new.append(r)
                continue
            sc = score_answer(q, r.answer, r.sources)
            new.append(replace(r, verdict=sc.verdict))
            if args.show_changed and sc.verdict != r.verdict:
                print(f"   changed {r.qid}#{r.repeat}: {r.verdict} -> {sc.verdict} | {r.answer[:110]!r}")
        jid = next(iter(store.judge_ids(rid)), None)
        if jid:
            old = apply_judgments(old, store.judgments(rid, jid), jid)
            new = apply_judgments(new, store.judgments(rid, jid), jid)
        so, sn = summarize(old), summarize(new)
        ga, gb = so["by_group"].get("absent"), sn["by_group"].get("absent")
        ab = f"{ga['accuracy']:.0%} -> {gb['accuracy']:.0%}" if ga and gb else "-"
        print(f"{rid:<24}{run['label'][:9]:<10}{so['accuracy']:>8.1%}{sn['accuracy']:>10.1%}  {ab}")
    from rag.eval.results import compare, verdict

    def fair(rid: str) -> list:  # type: ignore[type-arg]
        recs = [r if (by_id.get(r.qid) is None or by_id[r.qid].kind == "judge" or r.verdict == "error")
                else replace(r, verdict=score_answer(by_id[r.qid], r.answer, r.sources).verdict)
                for r in store.answers(rid)]
        jid = next(iter(store.judge_ids(rid)), None)
        return apply_judgments(recs, store.judgments(rid, jid), jid) if jid else recs

    for a, b in args.compare or []:
        c = compare(fair(a), fair(b))
        v, why = verdict(c)
        lo, hi = c["accuracy_ci"] or (0, 0)
        print(f"\n{a} -> {b}: accuracy {c['accuracy_before']:.1%} -> {c['accuracy_after']:.1%} "
              f"(range {lo:+.1%} to {hi:+.1%}); median time {c['seconds_median_change_pct']:+.0f}%; "
              f"tokens (in+out) {c['tokens_mean_change_pct']:+.0f}%; model calls {c['model_calls_mean_change_pct']:+.0f}%")
        print(f"   verdict: {v.upper()}: {why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
