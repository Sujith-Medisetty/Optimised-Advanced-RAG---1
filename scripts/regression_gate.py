"""The regression check (to-do 22): one command before a change goes live.

    .venv/bin/python scripts/regression_gate.py                      # no keys: security tests, drills, load, deps
    .venv/bin/python scripts/regression_gate.py --compare RUN [RUN]  # no keys: check runs made on the Evals page
    .venv/bin/python scripts/regression_gate.py --with-models        # ALSO re-runs Golden-v1 and safety on your keys

--with-models answers every question of each set with the chat model in Settings, judges each answer and checks its
citations (Golden-v1 and safety on Sonnet 5.5: about 1.1M tokens). It needs the time-limited permission first
(`rag eval-allow --hours 1`), given only after the owner said yes to this one run. Each new run is compared with the
scorecard's run of the same set (eval/gate.py); the exit code is 1 when any check fails."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
# the no-key proofs: nobody reaches another person's files, attacks inside files are ignored, the app recovers from
# outages, backups restore, saved keys stay sealed, ten people chatting at once all get their own answers
GATE_TESTS = ["tests/test_safety_matrix.py", "tests/test_isolation.py", "tests/test_injection.py",
              "tests/test_failure_drills.py", "tests/test_backup_drill.py", "tests/test_hardening.py",
              "tests/test_load.py"]
DEFAULT_SETS = ["Golden-v1", "safety"]


def no_key_checks() -> bool:
    print("== Security tests, failure drills, backup drill, load test (no keys)", flush=True)
    tests = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *GATE_TESTS], cwd=ROOT,
                           check=False)
    print("\n== Dependency scan (no keys)", flush=True)
    scan = subprocess.run([sys.executable, "scripts/dependency_scan.py"], cwd=ROOT, check=False)
    return tests.returncode == 0 and scan.returncode == 0


def live_settings() -> Any:
    """The settings the app runs with: the server's, plus what admins saved on the Settings page."""
    from rag.api.db import AppDB
    from rag.api.settings import SettingsService
    from rag.api.vault import load_box
    from rag.config import load_settings

    s = load_settings()
    db = AppDB(s.data_dir / "app.db")
    try:
        return s.model_copy(update=SettingsService(db, load_box(s.settings_key, s.data_dir), s).workspace_overrides())
    finally:
        db.close()


def run_sets(sets: list[str], judge_model: str, email: str) -> list[str]:
    """Answer, judge and citation-check every question of each set; returns the new run ids."""
    from rag.api.db import AppDB
    from rag.api.evals_view import store_path
    from rag.eval.jobs import EvalJobs, RunRequest

    s = live_settings()
    if not email:
        db = AppDB(s.data_dir / "app.db")
        email = next(u.email for u in db.users() if u.is_admin and not u.disabled)
        db.close()
    jobs = EvalJobs(s, store_path(s.data_dir))
    judge = {"mode": "model", "model": judge_model, "repeats": 1} if judge_model else {"mode": "saved"}
    req = RunRequest(set_names=sets, label=f"Regression check {time.strftime('%d %b %H:%M')}", mode="answers",
                     acknowledged=True, check_permission=True, judge=judge, citations=True, workers=8)
    jobs.start(req, email, "regression-gate")
    while jobs.active():
        time.sleep(5)
    status = jobs.status() or {}
    print(f"   runs finished: {status.get('status')} · {status.get('tokens', 0):,} tokens", flush=True)
    if status.get("status") != "done":
        raise SystemExit(f"the runs did not finish: {status.get('message', '')}")
    return list(status.get("run_ids") or [])


def compare(run_ids: list[str]) -> bool:
    from rag.api.evals_view import latest_scores, list_runs, score_row, store_path
    from rag.app import embedding_identity
    from rag.eval.agent_eval import index_state
    from rag.eval.gate import check_answers, check_search, passed, table
    from rag.eval.results import AdminStore
    from rag.store.manifest import SqliteStore

    s = live_settings()
    store = AdminStore(store_path(s.data_dir))
    manifest_store = SqliteStore(s.store_path or s.data_dir / "store.sqlite")

    def index_now(docs: list[str]) -> str:
        return str(index_state(manifest_store.manifest, frozenset(docs), embedding_identity(s))["state"])

    try:
        card = latest_scores(store, s, exclude=frozenset(run_ids), index_now=index_now)
        rows = {r["id"]: r for r in list_runs(store, include_archived=True)}
        checks = []
        for rid in run_ids:
            if rid not in rows or rows[rid]["status"] != "done":
                raise SystemExit(f"{rid}: no finished run with that id")
            now = score_row(store, rows[rid], index_now)
            before = next((r for r in card[now["kind"]] if r["set"] == now["set"]), None)
            print(f"   {now['set']}: {now['label']} against "
                  f"{before['label'] + ' (judge ' + str(before['judge']) + ')' if before else 'nothing earlier'}"
                  f"; this run's judge {now['judge']}")
            if before and before.get("index_changed"):
                print("     (the earlier run was made before the index changed: this measures the change itself)")
            if now.get("index_changed"):
                print("     (this run's own files changed since it ran: run the sets again for today's index)")
            checks += check_answers(before, now) if now["kind"] == "answers" else check_search(before, now)
    finally:
        store.close()
        manifest_store.close()
    print(table(checks))
    return passed(checks)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compare", nargs="+", metavar="RUN", help="check these finished runs (no keys)")
    ap.add_argument("--with-models", action="store_true", help="also re-run the sets on your keys (asks permission)")
    ap.add_argument("--sets", default=",".join(DEFAULT_SETS), help="question sets for --with-models")
    ap.add_argument("--judge-model", default="", help="judge with this model on the chat key (default: saved judge)")
    ap.add_argument("--as", dest="email", default="", help="the admin whose keys run the sets")
    ap.add_argument("--skip-tests", action="store_true", help="skip the no-key checks")
    args = ap.parse_args()
    ok = args.skip_tests or no_key_checks()
    runs = list(args.compare or [])
    if args.with_models:
        print("\n== Answer runs on your keys", flush=True)
        runs += run_sets([x.strip() for x in args.sets.split(",") if x.strip()], args.judge_model, args.email)
    if runs:
        print("\n== Compared with the scorecard", flush=True)
        ok = compare(runs) and ok
    print("\nREGRESSION CHECK " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
