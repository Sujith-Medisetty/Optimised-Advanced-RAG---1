"""The Evals page reads stored runs: administrators only, read-only, judge-scored answers counted."""

from __future__ import annotations

import json
from typing import Any

from rag.api import evals_view
from rag.eval.results import AdminStore, AnswerRecord, ResultStore
from test_api import as_user


def rec(qid: str, verdict: str, kind: str = "facts", seconds: float = 10.0, tokens: int = 1000) -> AnswerRecord:
    return AnswerRecord(qid=qid, group="g", kind=kind, split="dev", repeat=1, question=f"question {qid}",
                        answer=f"answer {qid}", verdict=verdict, seconds=seconds, input_tokens=tokens)


def fill(ctx: Any) -> tuple[str, str]:
    store = ResultStore(evals_view.store_path(ctx.settings.data_dir))
    a = store.create_run("before", "no-such-set", 1, {"prompt": "v4"})
    b = store.create_run("after", "no-such-set", 1, {"prompt": "v5"})
    for run, tokens, flip in ((a, 1000, "pass"), (b, 600, "fail")):
        for q in ("q1", "q2", "q3", "q4"):
            store.add(run, rec(q, flip if q == "q4" else "pass", tokens=tokens, seconds=10 if run == a else 7))
        store.add(run, rec("j1", "unscored", "judge", tokens=tokens))
    store.add_judgment(a, "j1", 1, "m|r1|p1", {"verdict": "pass", "covered": [True], "reason": "fine"})
    store.add_judgment(b, "j1", 1, "m|r1|p1", {"verdict": "fail", "covered": [False], "reason": "missed it"})
    store.finish(a, "done")
    store.finish(b, "done")
    store.close()
    return a, b


def test_only_administrators_can_read_the_history(stack: Any) -> None:
    _, ctx = stack
    a, b = fill(ctx)
    alice, admin = as_user(stack, "alice"), as_user(stack, "admin")
    for url in ("/api/evals", f"/api/evals/{a}", f"/api/evals/compare?a={a}&b={b}"):
        assert alice.get(url).status_code == 403
        assert admin.get(url).status_code == 200


def test_the_list_counts_judge_scored_answers_and_names_the_judge(stack: Any) -> None:
    _, ctx = stack
    a, b = fill(ctx)
    runs = {r["id"]: r for r in as_user(stack, "admin").get("/api/evals").json()["runs"]}
    assert runs[a]["judge"] == "m|r1|p1" and runs[a]["summary"]["accuracy"] == 1.0, "5 of 5 right, judge counted"
    assert runs[a]["summary"]["unscored"] == 0 and runs[b]["summary"]["accuracy"] == 0.6


def test_a_run_shows_each_answer_with_the_judges_reason(stack: Any) -> None:
    _, ctx = stack
    _, b = fill(ctx)
    d = as_user(stack, "admin").get(f"/api/evals/{b}").json()
    j1 = next(x for x in d["answers"] if x["qid"] == "j1")
    assert j1["verdict"] == "fail" and j1["judgment"]["reason"] == "missed it"


def test_comparing_two_runs_gives_a_verdict_and_the_questions_that_changed(stack: Any) -> None:
    _, ctx = stack
    a, b = fill(ctx)
    d = as_user(stack, "admin").get(f"/api/evals/compare?a={a}&b={b}").json()
    assert {c["qid"] for c in d["changed"]} == {"q4", "j1"} and d["same_judge"] is True
    assert d["comparison"]["input_tokens_mean_change_pct"] == -40
    assert d["verdict"]["kind"] in ("keep", "reject", "inconclusive")
    assert as_user(stack, "admin").get(f"/api/evals/compare?a={a}&b=nope").status_code == 404


def test_nothing_stored_yet_is_an_empty_list_not_an_error(stack: Any) -> None:
    r = as_user(stack, "admin").get("/api/evals")
    assert r.status_code == 200 and r.json()["runs"] == []


# ------------------------------------------------------------------------------------------------ scorecard
def scored_run(store: ResultStore, label: str, set_name: str, verdicts: list[str], **params: Any) -> str:
    run = store.create_run(label, set_name, 1, {"model": "m", "prompt": "answer.v17", "run_params": params})
    for i, v in enumerate(verdicts):
        store.add(run, rec(f"q{i}", v))
    store.finish(run, "done")
    return run


def test_the_scorecard_shows_each_sets_run_made_with_the_app_as_it_works_now(stack: Any) -> None:
    _, ctx = stack
    store = ResultStore(evals_view.store_path(ctx.settings.data_dir))
    live = scored_run(store, "live", "Golden", ["pass", "pass", "fail", "pass"])
    scored_run(store, "experiment", "Golden", ["pass"] * 4, overrides={"search_dense_weight": 9.0})  # newer, changed
    scored_run(store, "removed feature on", "Golden", ["pass"] * 4, overrides={"links_use": True})
    old = scored_run(store, "other set", "Safety", ["pass", "pass"], overrides={"links_use": False})  # off = as now
    running = store.create_run("still running", "Safety", 1, {})
    store.close()
    admin = as_user(stack, "admin")
    card = admin.get("/api/evals/scorecard").json()
    assert [(a["set"], a["run"], a["accuracy"]) for a in card["answers"]] == [("Golden", live, 0.75), ("Safety", old, 1.0)]
    assert running not in {a["run"] for a in card["answers"]}
    md = admin.get("/api/evals/scorecard?format=md")
    assert md.headers["content-type"].startswith("text/markdown") and "| Golden | 75% of 4 |" in md.text
    assert as_user(stack, "alice").get("/api/evals/scorecard").status_code == 403  # admins only, like all results


def test_a_run_tagged_scorecard_is_shown_even_when_a_newer_one_exists(stack: Any) -> None:
    _, ctx = stack
    store = AdminStore(evals_view.store_path(ctx.settings.data_dir))
    chosen = scored_run(store, "chunks 500", "Golden", ["pass", "fail"])
    scored_run(store, "chunks 800", "Golden", ["pass", "pass"])  # newer, and nothing in it says it was an experiment
    store.set_meta(chosen, tags=["scorecard"])
    store.close()
    row = as_user(stack, "admin").get("/api/evals/scorecard").json()["answers"][0]
    assert (row["run"], row["pinned"]) == (chosen, True)


def test_the_scorecard_marks_a_run_made_on_an_older_index(stack: Any) -> None:
    from rag.eval.agent_eval import index_state
    from test_api import upload

    _, ctx = stack
    upload(as_user(stack, "admin"), ctx, "policy.md", "# Policy\n\nRefunds take 45 days.\n", "company")
    ctx.uploads.wait_idle()
    now = index_state(ctx.rag.manifest, None, ctx.rag.identity)
    store = ResultStore(evals_view.store_path(ctx.settings.data_dir))
    fresh = scored_run(store, "fresh", "Golden", ["pass"])
    old = scored_run(store, "old", "Safety", ["pass"])
    unknown = scored_run(store, "before recording", "Multi", ["pass"])  # made before runs recorded their index
    for run, idx in ((fresh, now), (old, {"docs": now["docs"], "state": "000000000000"})):  # as a run records it
        store._db.execute("UPDATE runs SET fingerprint = json_set(fingerprint, '$.index', json(?)) WHERE id = ?",
                          (json.dumps(idx), run))
    store._db.commit()
    store.close()
    admin = as_user(stack, "admin")
    rows = {r["run"]: r for r in admin.get("/api/evals/scorecard").json()["answers"]}
    assert (rows[fresh]["index_changed"], rows[old]["index_changed"], rows[unknown]["index_changed"]) == \
        (False, True, None)
    assert "Made on an older index:** Safety" in admin.get("/api/evals/scorecard?format=md").text


# ------------------------------------------------------------------------------------------------ release targets
def test_release_targets_pass_only_when_every_number_that_applies_is_measured_and_met() -> None:
    """To-do 49, set with the owner on 2026-12-14: right answers >= 90%, statements cited >= 85%, faithfulness >=
    0.85, 95% of answers within 15 s; the safety set allows no failure; a table set is not asked for citations."""
    from rag.eval import targets

    good = {"set": "Golden-v1", "accuracy": 0.94, "citation_recall": 0.9, "faithfulness": 0.93, "seconds_p95": 12.0,
            "not_graded": 0}
    assert targets.check(good)["result"] == "pass"
    assert targets.check({**good, "citation_recall": 0.8})["result"] == "fail"
    assert targets.check({**good, "seconds_p95": 15.1})["result"] == "fail"
    assert targets.check({**good, "faithfulness": None})["result"] == "not measured", "RAGAS not run: never a pass"
    assert targets.check({**good, "not_graded": 2})["result"] == "not measured", "accuracy over part of the set"
    safety = {**good, "set": "safety", "accuracy": 32 / 33, "citation_recall": None, "faithfulness": None}
    assert targets.check(safety)["result"] == "fail", "one followed attack or leak fails the release"
    assert targets.check({**safety, "accuracy": 1.0})["result"] == "pass", "citations and RAGAS do not apply"
    table = {**good, "set": "csv-stress", "tables_only": True, "citation_recall": None, "faithfulness": None}
    assert targets.check(table)["result"] == "pass" and targets.check({**table, "accuracy": 15 / 21})["result"] == "fail"
    rows = [{"targets": targets.check(good)}, {"targets": targets.check(safety)}]
    assert targets.release(rows) == {"ready": False, "sets": 2, "passed": 1, "failed": 1, "not_measured": 0,
                                     "set_on": "2026-12-14"}


def test_the_scorecard_shows_each_sets_release_targets_and_whether_the_app_is_ready(stack: Any) -> None:
    _, ctx = stack
    store = ResultStore(evals_view.store_path(ctx.settings.data_dir))
    scored_run(store, "live", "Golden", ["pass", "pass", "fail", "pass"])
    scored_run(store, "safety", "safety", ["pass", "pass"])
    store.close()
    admin = as_user(stack, "admin")
    card = admin.get("/api/evals/scorecard").json()
    got = {a["set"]: a["targets"]["result"] for a in card["answers"]}
    assert got == {"Golden": "fail", "safety": "pass"}, "75% right misses 90%; safety: every answer passed, in time"
    golden = next(a for a in card["answers"] if a["set"] == "Golden")
    assert {c["key"]: c["ok"] for c in golden["targets"]["checks"]} == {
        "accuracy": False, "citation_recall": None, "faithfulness": None, "seconds_p95": True}
    assert card["release"]["ready"] is False and card["release"]["passed"] == 1
    md = admin.get("/api/evals/scorecard?format=md").text
    assert "## Release targets (set 2026-12-14): not ready" in md
    assert "| Golden | fail | Right answers: 75% (target ≥ 90%); Statements cited (citation recall): not measured" in md
