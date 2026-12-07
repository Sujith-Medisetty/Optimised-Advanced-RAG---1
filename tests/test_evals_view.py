"""The Evals page reads stored runs: administrators only, read-only, judge-scored answers counted."""

from __future__ import annotations

from typing import Any

from rag.api import evals_view
from rag.eval.results import AnswerRecord, ResultStore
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
    assert d["judge"]["validated"] is False and d["judge"]["compared"] == 0, "no person has graded anything yet"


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
