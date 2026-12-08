"""Re-score stored runs with the CURRENT scorer, without a model and without changing anything stored.

Why: the scorer changes (version 2 read more ways of saying "the document does not say"; version 3 wants the refusal
first and stops numbers matching inside longer ones). Runs scored by different versions cannot be compared fairly, so
this recomputes every run with the same (current) scorer, in memory, and prints both numbers side by side.
Usage: PYTHONPATH=src python scripts/rescore.py RUN [RUN ...] [--questions eval/sets/eba.json] [--show-changed]
       [--compare BEFORE AFTER ...]
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from rag.config import Settings
from rag.eval.questions import EvalQuestion, load_questions
from rag.eval.results import (
    AnswerRecord,
    ResultStore,
    apply_judgments,
    compare,
    comparison_warnings,
    summarize,
    verdict,
)
from rag.eval.scoring import SCORER_VERSION, score_answer


def pct(x: float | None) -> str:
    return "-" if x is None else f"{x:.1%}"


def change(x: float | None) -> str:
    return "n/a" if x is None else f"{x:+.0f}%"


def rescored(records: list[AnswerRecord], by_id: dict[str, EvalQuestion]) -> list[AnswerRecord]:
    """The records scored again by the current scorer (judge-type and errored answers are kept as they are)."""
    out = []
    for r in records:
        q = by_id.get(r.qid)
        if q is None or r.verdict == "error":
            out.append(r)
            continue
        sc = score_answer(q, r.answer, r.sources)
        out.append(replace(r, page_ok=sc.page_ok, page_exact=sc.page_exact) if q.kind == "judge"
                   else replace(r, verdict=sc.verdict, missing=list(sc.missing), forbidden=list(sc.forbidden),
                                page_ok=sc.page_ok, page_exact=sc.page_exact))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--questions", default="eval/sets/eba.json")
    ap.add_argument("--show-changed", action="store_true")
    ap.add_argument("--compare", nargs=2, action="append", metavar=("BEFORE", "AFTER"),
                    help="also compare two runs, both re-scored with the current scorer (repeatable)")
    args = ap.parse_args()
    s = Settings()  # type: ignore[call-arg]
    store = ResultStore(Path(s.data_dir) / "eval" / "results.sqlite")
    _, questions = load_questions(args.questions)
    by_id = {q.id: q for q in questions}

    def judged(rid: str, records: list[AnswerRecord]) -> tuple[list[AnswerRecord], str | None]:
        jid = next(iter(store.judge_ids(rid)), None)
        return (apply_judgments(records, store.judgments(rid, jid), jid), jid) if jid else (records, None)

    print(f"scorer version {SCORER_VERSION}")
    print(f"{'run':<24}{'label':<10}{'scored':>8}{'rescored':>10}{'  absent(as scored -> rescored)':<34}"
          f"{'citation acc.':>14}{'page overlap':>14}")
    for rid in args.runs:
        run = store.run(rid)
        if run is None:
            print(rid, "unknown run")
            continue
        old = store.answers(rid)
        new = rescored(old, by_id)
        if args.show_changed:
            for a, b in zip(old, new, strict=True):
                if a.verdict != b.verdict:
                    print(f"   changed {a.qid}#{a.repeat}: {a.verdict} -> {b.verdict} | {a.answer[:110]!r}")
        so, sn = summarize(judged(rid, old)[0]), summarize(judged(rid, new)[0])
        ga, gb = so["by_group"].get("absent"), sn["by_group"].get("absent")
        ab = f"{ga['accuracy']:.0%} -> {gb['accuracy']:.0%}" if ga and gb else "-"
        print(f"{rid:<24}{run['label'][:9]:<10}{pct(so['accuracy']):>8}{pct(sn['accuracy']):>10}  {ab:<32}"
              f"{pct(sn['citation_accuracy']):>14}{pct(sn['cited_page_overlap']):>14}")

    for a, b in args.compare or []:
        ra, rb = store.run(a), store.run(b)
        if ra is None or rb is None:
            print(f"\n{a} -> {b}: unknown run")
            continue
        (xa, ja), (xb, jb) = judged(a, rescored(store.answers(a), by_id)), judged(b, rescored(store.answers(b), by_id))
        c = compare(xa, xb)
        blockers, notes, time_ok = comparison_warnings(ra, rb, c, judge_a=ja, judge_b=jb, scorer_a=SCORER_VERSION,
                                                       scorer_b=SCORER_VERSION)
        v, why = verdict(c, blockers=blockers, time_comparable=time_ok)
        lo, hi = c["accuracy_ci"] or (0, 0)
        print(f"\n{a} -> {b}: accuracy {pct(c['accuracy_before'])} -> {pct(c['accuracy_after'])} "
              f"(range {lo:+.1%} to {hi:+.1%}, {c['questions_compared']} questions); median time "
              f"{change(c['seconds_median_change_pct'])}; tokens {change(c['tokens_mean_change_pct'])}; "
              f"cost {change(c['cost_usd_mean_change_pct'])}; model calls {change(c['model_calls_mean_change_pct'])}")
        for sp, x in c["by_split"].items():
            print(f"   {sp}: {pct(x['before'])} -> {pct(x['after'])} ({x['questions']} questions)")
        print(f"   verdict: {v.upper()}: {why}")
        for n in notes:
            print(f"   note: {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
