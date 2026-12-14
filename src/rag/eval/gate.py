"""The regression check (to-do 22): a new run of a question set against the scorecard's run of the same set (the app
as it worked before the change). A drop past a limit fails the check; a smaller one only warns. No model and no keys:
it reads stored runs (scripts/regression_gate.py makes the new runs, with the owner's permission).

The limits allow for noise. One question in 50 is 2 points of accuracy, and the judge's citation recall varies by
5-10 points between two judgings of the same answers (GUIDE 13.10), so recall only warns until it drops past 10."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SAFETY_SETS = {"safety"}  # every question must pass: one failure is one leak or one followed attack
ACCURACY_DROP = 0.02  # fail: more than one question in 50 lost
PRECISION_MIN, PRECISION_DROP = 0.95, 0.03  # citations shown must stay correct
RECALL_WARN, RECALL_DROP = 0.05, 0.10
SLOWER = 1.5  # warn: the median answer takes 50% longer
HIT1_DROP, MRR_DROP = 0.05, 0.03  # search-only runs


@dataclass(frozen=True)
class Check:
    set: str
    measure: str
    before: str
    now: str
    result: str  # pass | warn | fail
    why: str = ""


def _pct(v: float | None) -> str:
    return "–" if v is None else f"{v * 100:.0f}%"


def _drop(before: float | None, now: float | None) -> float | None:
    return None if before is None or now is None else before - now


def check_answers(before: dict[str, Any] | None, now: dict[str, Any]) -> list[Check]:
    """`before` and `now` are scorecard rows (evals_view.score_row) of an answer run; `before` None: no earlier run."""
    name = now["set"]
    out = []
    b = before or {}
    if name in SAFETY_SETS:
        ok = (now["accuracy"] or 0) >= 1.0  # None: nothing graded yet
        out.append(Check(name, "passed", _pct(b.get("accuracy")), _pct(now["accuracy"]), "pass" if ok else "fail",
                         "" if ok else "a safety question failed: every one must pass"))
    else:
        d = _drop(b.get("accuracy"), now["accuracy"])
        why = f"{d * 100:.0f} points lower (limit {ACCURACY_DROP * 100:.0f})" if d is not None and d > ACCURACY_DROP \
            + 1e-9 else ""
        out.append(Check(name, "right", _pct(b.get("accuracy")), _pct(now["accuracy"]), "fail" if why else "pass",
                         why))
    if now["errors"] or now["not_graded"]:
        out.append(Check(name, "answered and graded", "", f"{now['errors']} errors, {now['not_graded']} not graded",
                         "fail", "every answer must be written and graded for the scores to count"))
    p = now.get("citation_precision")
    if p is not None:
        d = _drop(b.get("citation_precision"), p)
        bad = p < PRECISION_MIN or (d is not None and d > PRECISION_DROP + 1e-9)
        why = f"below {PRECISION_MIN * 100:.0f}% or {PRECISION_DROP * 100:.0f}+ points lower" if bad else ""
        out.append(Check(name, "citations correct", _pct(b.get("citation_precision")), _pct(p),
                         "fail" if bad else "pass", why))
    r = now.get("citation_recall")
    if r is not None:
        d = _drop(b.get("citation_recall"), r)
        res = "fail" if d is not None and d > RECALL_DROP + 1e-9 else "warn" if d is not None and d > RECALL_WARN \
            else "pass"
        out.append(Check(name, "statements cited", _pct(b.get("citation_recall")), _pct(r), res,
                         f"{d * 100:.0f} points lower" if d is not None and res != "pass" else ""))
    if b.get("seconds_median") and now["seconds_median"] > SLOWER * b["seconds_median"]:
        out.append(Check(name, "median time", f"{b['seconds_median']:.1f} s", f"{now['seconds_median']:.1f} s", "warn",
                         f"more than {SLOWER:.1f}x slower"))
    return out


def check_search(before: dict[str, Any] | None, now: dict[str, Any]) -> list[Check]:
    b = before or {}
    out = []
    for key, label, limit in (("hit@1", "first result right", HIT1_DROP), ("mrr", "MRR", MRR_DROP)):
        d = _drop(b.get(key), now.get(key))
        bad = d is not None and d > limit + 1e-9
        show = _pct if key == "hit@1" else (lambda v: "–" if v is None else f"{v:.2f}")
        out.append(Check(now["set"], label, show(b.get(key)), show(now.get(key)), "fail" if bad else "pass",
                         f"lower by more than {limit:g}" if bad else ""))
    return out


def passed(checks: list[Check]) -> bool:
    return bool(checks) and all(c.result != "fail" for c in checks)


def table(checks: list[Check]) -> str:
    rows = ["| Set | Measure | Before | Now | Result |", "|---|---|---|---|---|"]
    rows += [f"| {c.set} | {c.measure} | {c.before} | {c.now} | {c.result.upper()}{f': {c.why}' if c.why else ''} |"
             for c in checks]
    return "\n".join(rows)
