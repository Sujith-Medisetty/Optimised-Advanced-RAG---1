"""Bugs found by the 2026-12-08 review of the Evals feature: Stop and the limits during judging, edits lost while
drafting, runs left "running" by a restart, comparisons blocked by drafts, re-judging, and input checks."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from rag.eval import permission
from rag.eval.costs import JobError, judge_repeats, spend_of
from rag.eval.jobs import EvalJobs
from rag.eval.judge import judge_run
from rag.eval.qsets import content_hash
from rag.eval.questions import parse_question
from rag.eval.results import AdminStore, AnswerRecord, comparison_warnings


def jq(i: int) -> Any:
    return parse_question({"id": f"j{i}", "question": "Why?", "kind": "judge", "rubric": ["a", "b"]})


def rec(qid: str, verdict: str = "unscored", cost: float | None = 0.01) -> AnswerRecord:
    return AnswerRecord(qid=qid, group="g", kind="judge", repeat=1, split="dev", question="Why?",
                        answer="Because a and b.", verdict=verdict, cost_usd=cost)


REPLY = json.dumps({"covered": [True, True], "mistakes": [], "unsupported": [], "reason": "ok"})


# ------------------------------------------------------------------------------------------------ judging
def test_stop_during_judging_takes_effect_within_a_few_calls_not_after_every_answer() -> None:
    qs = {f"j{i}": jq(i) for i in range(40)}
    records = [rec(f"j{i}") for i in range(40)]
    asked: list[int] = []
    lock = threading.Lock()

    def ask(system: str, user: str) -> str:
        with lock:
            asked.append(1)
        time.sleep(0.01)
        return REPLY

    def guard() -> None:  # Stop pressed after the 6th call has started
        if len(asked) >= 6:
            raise permission.EvalPermissionError("You stopped the run.")

    out = judge_run(records, qs, ask, workers=3, guard=guard)
    assert len(asked) <= 6 + 3  # at most the calls already in flight finish
    assert len(out) == len(asked) < 40


def test_progress_counts_against_every_answer_to_judge() -> None:
    qs = {f"j{i}": jq(i) for i in range(5)}
    seen: list[tuple[int, int]] = []
    judge_run([rec(f"j{i}") for i in range(5)], qs, lambda s, u: REPLY, workers=2,
              progress=lambda n, total: seen.append((n, total)))
    assert seen[-1] == (5, 5) and {t for _, t in seen} == {5}


def test_judge_repeats_must_be_a_whole_number_from_1_to_5() -> None:
    assert judge_repeats({}) == 1 and judge_repeats({"repeats": "3"}) == 3
    for bad in ("x", None, 0, 6, -1, 2.5, "2.5", True):  # a decimal is refused, never cut to a whole number
        with pytest.raises(JobError, match="Judge repeats"):
            judge_repeats({"repeats": bad})
    assert judge_repeats({"repeats": 2.0}) == 2


def test_a_decimal_for_a_whole_number_run_option_is_refused_not_cut() -> None:
    from rag.eval import setups

    key = next(o.key for o in setups.OPTIONS if o.kind == "int")
    lo = setups.BY_KEY[key].lo or 1
    with pytest.raises(setups.OverrideError, match="whole number"):
        setups.validate({key: lo + 0.5})
    assert setups.validate({key: float(lo)}) == {key: int(lo)}


# -------------------------------------------------------------------------------------------- spending
def test_an_errored_answer_does_not_make_the_run_unpriced() -> None:
    ok, broken = rec("a", "pass", 0.02), rec("b", "error", None)
    assert spend_of([ok, broken])["usd"] == pytest.approx(0.02)
    assert spend_of([ok, rec("c", "pass", None)])["usd"] is None  # a real answer with no price: unpriced


def test_an_unknown_voyage_price_makes_the_run_unpriced_not_free() -> None:
    """E8: an answer that used Voyage with no Voyage price was counted as $0 of Voyage."""
    from dataclasses import replace

    ok = rec("a", "pass", 0.02)
    reranked = replace(rec("b", "pass", 0.01), rerank_tokens=900, voyage_cost_usd=None)
    assert spend_of([ok, reranked])["usd"] is None
    paid = replace(reranked, voyage_cost_usd=0.001)
    assert spend_of([ok, paid])["usd"] == pytest.approx(0.031)
    assert spend_of([ok, replace(ok, qid="c")])["usd"] == pytest.approx(0.04), "no Voyage use needs no Voyage price"


# ------------------------------------------------------------------------------------------ question sets
def test_a_change_to_a_set_is_never_lost_to_another_at_the_same_moment(tmp_path: Path) -> None:
    store = AdminStore(tmp_path / "evals.sqlite")
    store.put_qset("s", ["a.pdf"], [])
    other = AdminStore(tmp_path / "evals.sqlite")

    def add(st: AdminStore, i: int) -> None:
        st.edit_qset("s", lambda cur: (cur["requires"], [*cur["questions"], {"id": f"q{i}"}], None))

    threads = [threading.Thread(target=add, args=(store if i % 2 else other, i)) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(q["id"] for q in store.qset("s")["questions"]) == sorted(f"q{i}" for i in range(20))
    assert store.edit_qset("missing", lambda cur: None) is None


def test_drafts_waiting_for_approval_do_not_change_what_a_set_asks() -> None:
    approved = [{"id": "q1", "question": "?", "status": "approved"}]
    assert content_hash(approved, ["a.pdf"]) == content_hash(
        [*approved, {"id": "d1", "question": "?", "status": "pending"}], ["a.pdf"])
    assert content_hash(approved, ["a.pdf"]) != content_hash([*approved, {"id": "q2"}], ["a.pdf"])


def test_runs_that_asked_the_same_questions_compare_even_after_drafting_raised_the_version() -> None:
    def run(version: int, digest: str) -> dict[str, Any]:
        return {"id": f"r{version}", "label": "x", "set": "s", "status": "done",
                "fingerprint": {"set_version": version, "set_hash": digest}}

    blockers, _, _ = comparison_warnings(run(3, "abc"), run(5, "abc"), {"questions": 40})
    assert not any("question set" in b or "changed" in b for b in blockers)
    blockers, _, _ = comparison_warnings(run(3, "abc"), run(5, "def"), {"questions": 40})
    assert any("changed" in b or "edited" in b or "set" in b for b in blockers)


# ------------------------------------------------------------------------------------------------ restarts
def test_a_run_left_running_by_a_restart_is_marked_failed_when_the_server_starts(tmp_path: Path) -> None:
    from rag.config import Settings

    path = tmp_path / "evals.sqlite"
    store = AdminStore(path)
    rid = store.create_run("cut off", "s", 1, {})
    store.close()
    EvalJobs(Settings(data_dir=tmp_path), path)
    after = AdminStore(path).run(rid) or {}
    assert after["status"] == "failed" and "interrupted" in after["note"]


def test_tokens_have_no_limit_unless_one_is_set(tmp_path: Path) -> None:
    from rag.eval.costs import DEFAULT_LIMITS, limits, over, set_limits

    assert DEFAULT_LIMITS["per_run_tokens"] == 0 and DEFAULT_LIMITS["per_day_tokens"] == 0
    assert not over(0, 10**12) and over(100, 101) and not over(100, 100)
    store = AdminStore(tmp_path / "evals.sqlite")
    assert limits(store)["per_run_tokens"] == 0
    set_limits(store, {"per_run_tokens": 1000})
    assert limits(store)["per_run_tokens"] == 1000
    set_limits(store, {"per_run_tokens": 0})
    assert limits(store)["per_run_tokens"] == 0


def test_a_job_whose_worker_ended_is_never_reported_as_running(tmp_path: Path) -> None:
    """The page warns "a test is already running" while the status says active: a job left "running" by a worker that
    ended must read as ended at once, not only when the next run is started."""
    from rag.config import Settings
    from rag.eval.jobs import JobState

    jobs = EvalJobs(Settings(data_dir=tmp_path), tmp_path / "evals.sqlite")
    jobs._job = JobState(id="j1", kind="run", label="x", set_name="s", status="running")
    worker = threading.Thread(target=lambda: None)
    worker.start()
    worker.join()
    jobs._thread = worker
    st = jobs.status() or {}
    assert st["active"] is False and st["status"] == "failed"


def test_a_lone_string_in_an_imported_question_is_one_item_not_its_letters() -> None:
    from rag.eval.questions import parse_question

    q = parse_question({"id": "x", "question": "What is the refund window?", "kind": "judge",
                        "rubric": "Covers the refund window", "mistakes": "Says 60 days", "pages": "12",
                        "never": "sixty"})
    assert q.rubric == ("Covers the refund window",) and q.mistakes == ("Says 60 days",)
    assert q.pages == (12,) and q.never == ("sixty",)



def test_an_unknown_email_is_never_swapped_for_the_first_admin(tmp_path: Any) -> None:
    """E8: two openers ran as the first admin when the e-mail named no account."""
    from rag.api.db import AppDB

    db = AppDB(tmp_path / "app.db")
    try:
        user = db.add_user("alice@x.test", "Alice", "h")
        admin = db.add_user("admin@x.test", "Admin", "h", "admin")
        assert db.run_as("nobody@x.test") is None
        assert db.run_as("Alice@x.test ") == user
        assert db.run_as(None) == admin and db.run_as("") == admin
        db.set_disabled(admin.id, True)
        assert db.run_as(None) is None, "a disabled admin is not used"
    finally:
        db.close()


def test_the_saved_store_is_opened_from_the_settings(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """P11: four readers opened the SQLite file even when the manifest is kept in Postgres."""
    import rag.app as app_mod
    from rag.config import Settings
    from rag.store.manifest import SqliteStore

    store = app_mod.open_store(Settings(data_dir=tmp_path, manifest_backend="sqlite"))
    try:
        assert isinstance(store, SqliteStore) and store.manifest.doc_ids() == []
    finally:
        store.close()
    opened: list[str] = []
    monkeypatch.setattr(app_mod, "PostgresStore", lambda dsn: opened.append(dsn))
    app_mod.open_store(Settings(data_dir=tmp_path, manifest_backend="postgres", database_url="postgresql://x/db"))
    assert opened == ["postgresql://x/db"]
