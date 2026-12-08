"""Run named experiment steps through the same job engine as the Evals page (limits, ledger, judge included).

Each step changes the assistant for that run only. The model that answers also judges, at the judge's own
thinking effort (Settings, medium by default), never at the step's effort.
Usage: PYTHONPATH=src python scripts/run_ladder.py A B C   (needs the owner's valid key permission)
Steps (each builds on the one before; thinking effort medium unless the step says otherwise):
  A  baseline                      B  A + skip passages already read      C  B + system first search + prompt v5
  D  C + rerank 25 passages        E  D at low thinking effort            A2 baseline again (noise estimate)
  C1 B + first search only         C2 B + prompt v5 only                  D1 B + rerank 25     E1 B at low effort
"""

from __future__ import annotations

import sys
import time
from typing import Any

from rag.api import evals_view
from rag.api.db import AppDB
from rag.config import Settings
from rag.eval.jobs import EvalJobs, JobError, RunRequest

SET = "eba-rts-2026-08"
BASE: dict[str, Any] = {"thinking_effort": "medium"}
B = {**BASE, "agent_skip_seen_passages": True}
C = {**B, "agent_first_search": True, "prompt_version": "v5"}
D = {**C, "search_rerank_candidates": 25}
# C changed two things at once and lost accuracy, so it is split: C1 = B + the system's first search only,
# C2 = B + prompt v5 only. D1 and E1 then build on B (the kept step), not on the rejected C.
C1 = {**B, "agent_first_search": True}
C2 = {**B, "prompt_version": "v5"}
D1 = {**B, "search_rerank_candidates": 25}
STEPS: dict[str, dict[str, Any]] = {
    "A": BASE, "A2": BASE, "B": B, "C": C, "D": D, "E": {**D, "thinking_effort": "low"},
    "C1": C1, "C2": C2, "D1": D1, "E1": {**B, "thinking_effort": "low"}}


def main(names: list[str]) -> int:
    s = Settings()  # type: ignore[call-arg]
    db = AppDB(s.data_dir / "app.db")
    email = next(u.email for u in db.users() if u.is_admin and not u.disabled)
    db.close()
    jobs = EvalJobs(s, evals_view.store_path(s.data_dir))
    for name in names:
        req = RunRequest(set_name=SET, label=f"x2-{name}", split="dev", repeats=2, workers=4, overrides=STEPS[name],
                         judge={"mode": "answering", "model": "", "repeats": 1}, acknowledged=True,
                         confirmed_high=True, check_permission=True)
        try:
            st = jobs.start(req, email, "ladder-script")
        except JobError as exc:
            print(f"{name}: could not start: {exc}", flush=True)
            return 1
        print(f"{name}: started {st['id']} {STEPS[name]}", flush=True)
        last = ""
        while jobs.active():
            time.sleep(20)
            j = jobs.status() or {}
            line = (f"{name}: {j.get('status')} {j.get('done')}/{j.get('total')} in {j.get('input_tokens')} "
                    f"out {j.get('output_tokens')} errors {j.get('errors')}")
            if line != last:
                print(line, flush=True)
                last = line
        j = jobs.status() or {}
        print(f"{name}: {j.get('status')} run {j.get('run_ids')} | {j.get('message')}", flush=True)
        if j.get("status") not in ("done",):
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:] or ["A"]))
