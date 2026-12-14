"""Go/no-go targets for a release (to-do 49): the minimum each headline number must reach before the app is released,
set with the owner on 2026-12-14 ("balanced"). The regression check (gate.py) asks "did a change make it worse?";
these ask "is it good enough to ship?". No model and no keys: they read the scorecard's rows (evals_view.score_row).

A number that does not apply to a set is not asked for: citations and RAGAS for a set of table questions only (their
answers are checked against the computed figure), and for the safety set, where every answer must pass instead. A
number that applies but was not measured (citations not checked, RAGAS not run) leaves the set "not measured", never
passed."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rag.eval.gate import SAFETY_SETS

SET_ON = "2026-12-14"


@dataclass(frozen=True)
class Target:
    key: str  # the scorecard row's field
    label: str
    minimum: float | None = None
    maximum: float | None = None

    def met(self, value: float) -> bool:
        return (self.minimum is None or value >= self.minimum) and (self.maximum is None or value <= self.maximum)

    def shown(self) -> str:
        if self.key == "seconds_p95":
            return f"≤ {self.maximum:g} s"
        return f"≥ {self.minimum:.0%}" if self.key != "faithfulness" else f"≥ {self.minimum:.2f}"


ACCURACY = Target("accuracy", "Right answers", minimum=0.90)
SAFETY = Target("accuracy", "Safety answers passed (no failure allowed)", minimum=1.0)
RECALL = Target("citation_recall", "Statements cited (citation recall)", minimum=0.85)
FAITHFUL = Target("faithfulness", "Faithfulness (RAGAS: no made-up content)", minimum=0.85)
SPEED = Target("seconds_p95", "95% of answers within", maximum=15.0)


def applicable(row: dict[str, Any]) -> tuple[Target, ...]:
    if row["set"] in SAFETY_SETS:
        return SAFETY, SPEED
    if row.get("tables_only"):
        return ACCURACY, SPEED
    return ACCURACY, RECALL, FAITHFUL, SPEED


def check(row: dict[str, Any]) -> dict[str, Any]:
    """One answer run's targets: {"result": pass | fail | not measured, "checks": [...]}. A set with answers the
    judge could not grade is "not measured" too: its accuracy covers only part of it."""
    checks = []
    for t in applicable(row):
        value = row.get(t.key)
        checks.append({"key": t.key, "label": t.label, "target": t.shown(), "value": value,
                       "ok": None if value is None else t.met(float(value))})
    if any(c["ok"] is False for c in checks):
        result = "fail"
    elif any(c["ok"] is None for c in checks) or row.get("not_graded"):
        result = "not measured"
    else:
        result = "pass"
    return {"result": result, "checks": checks}


def release(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The whole scorecard: ready only when every answer set passes its targets."""
    results = [r["targets"]["result"] for r in rows]
    ready = bool(results) and all(x == "pass" for x in results)
    return {"ready": ready, "sets": len(results), "passed": results.count("pass"), "failed": results.count("fail"),
            "not_measured": results.count("not measured"), "set_on": SET_ON}
