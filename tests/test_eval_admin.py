"""The Evals page's actions: custom question sets, setups and make-default, limits and estimates, starting a run,
stopping it, judging it, blind grading, export. No real model or Voyage call is made: the answering function and the
judge are fakes. A run started from the page needs no time-limited permission (that is for the command line)."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest

from rag.api import evals_view
from rag.eval import costs, permission
from rag.eval import jobs as jobs_mod
from rag.eval.agent_eval import Answer, LiveAgent
from rag.eval.results import AdminStore, store_path
from test_api import H, as_user

FACT = {"id": "q1", "group": "g", "question": "What is the limit?", "kind": "facts", "must_include": [["42"]]}
FACT2 = {"id": "q2", "group": "g", "question": "What is the cap?", "kind": "facts", "must_include": [["7"]]}
JUDGE_Q = {"id": "j1", "group": "g", "question": "Explain the policy.", "kind": "judge", "rubric": ["a", "b"]}


def admin(stack: Any) -> Any:
    return as_user(stack, "admin")


def make_set(c: Any, name: str = "mine", questions: list[dict[str, Any]] | None = None, requires: list[str] | None = None
             ) -> None:
    assert c.post("/api/evals/sets", json={"name": name, "requires": requires or []}, headers=H).status_code == 200
    for q in questions if questions is not None else [FACT, FACT2]:
        r = c.put(f"/api/evals/sets/{name}/questions", json={"question": q}, headers=H)
        assert r.status_code == 200, r.text


def fake_live(monkeypatch: pytest.MonkeyPatch, answer: Callable[[str], Answer] | None = None) -> None:
    fn = answer or (lambda q: Answer(text="it is 42 and 7", usage={"input_tokens": 1000, "output_tokens": 100}))
    monkeypatch.setattr(jobs_mod, "open_live", lambda *a, **k: LiveAgent(
        answer=fn, fingerprint={"model": "fake", "prompt": "v4"}, rerank_candidates=0, close=lambda: None))


def run_body(**over: Any) -> dict[str, Any]:
    # the citation check (on by default) is switched off here: these tests count the judge's calls and tokens without
    # it; test_the_citation_check_runs_after_the_answers_by_default covers it
    return {"set_name": "mine", "acknowledged": True, "workers": 1, "citations": False, **over}


def wait_job(ctx: Any) -> dict[str, Any]:
    ctx.evals.wait(30)
    return ctx.evals.status() or {}


# ------------------------------------------------------------------------------------------------ access
def test_every_evals_action_is_for_administrators_only(stack: Any) -> None:
    alice = as_user(stack, "alice")
    for method, url in (("get", "/api/evals/options"), ("post", "/api/evals/start"),
                        ("post", "/api/evals/estimate"), ("get", "/api/evals/sets"), ("post", "/api/evals/sets"),
                        ("put", "/api/evals/limits"), ("get", "/api/evals/audit"), ("post", "/api/evals/job/stop")):
        assert getattr(alice, method)(url, headers=H).status_code == 403, url


def test_changes_need_the_csrf_header(stack: Any) -> None:
    from fastapi.testclient import TestClient

    bare = TestClient(stack[0].app)
    bare.cookies.update(admin(stack).cookies)
    for method, url in (("post", "/api/evals/sets"), ("post", "/api/evals/start"), ("put", "/api/evals/limits"),
                        ("post", "/api/evals/job/stop")):
        assert getattr(bare, method)(url, json={}).status_code == 403, url


# ------------------------------------------------------------------------------------------------ question sets
def test_a_custom_set_can_be_built_edited_and_deleted(stack: Any) -> None:
    c = admin(stack)
    make_set(c)
    detail = c.get("/api/evals/sets/mine").json()
    assert detail["editable"] and detail["questions"] == 2 and detail["small"] is True
    assert detail["dev"] + detail["test"] == 2
    assert c.delete("/api/evals/sets/mine/questions/q2", headers=H).status_code == 200
    assert c.get("/api/evals/sets/mine").json()["questions"] == 1
    assert c.delete("/api/evals/sets/mine", headers=H).status_code == 200
    assert c.get("/api/evals/sets/mine").status_code == 404


def test_built_in_sets_are_listed_but_cannot_be_changed(stack: Any) -> None:
    c = admin(stack)
    names = {s["name"]: s for s in c.get("/api/evals/sets").json()["sets"]}
    assert names and all(s["source"] == "built-in" for s in names.values())
    name = next(iter(names))
    assert c.delete(f"/api/evals/sets/{name}", headers=H).status_code == 404
    assert c.put(f"/api/evals/sets/{name}/questions", json={"question": FACT}, headers=H).status_code == 400


def test_an_invalid_question_or_set_name_is_refused_with_a_reason(stack: Any) -> None:
    c = admin(stack)
    make_set(c, questions=[])
    bad = c.put("/api/evals/sets/mine/questions", json={"question": {"id": "x", "question": "q", "kind": "facts"}},
                headers=H)
    assert bad.status_code == 400 and "must_include" in bad.json()["detail"]
    assert c.post("/api/evals/sets", json={"name": "../evil", "requires": []}, headers=H).status_code == 400
    assert c.post("/api/evals/sets", json={"name": "mine", "requires": []}, headers=H).status_code == 400


def test_drafted_questions_do_not_count_until_a_person_approves_them(stack: Any) -> None:
    c = admin(stack)
    make_set(c, questions=[FACT])
    r = c.put("/api/evals/sets/mine/questions", json={"question": FACT2, "approve": False}, headers=H)
    assert r.json()["question"]["status"] == "pending"
    d = c.get("/api/evals/sets/mine").json()
    assert d["questions"] == 1 and d["pending"] == 1
    assert c.post("/api/evals/sets/mine/questions/q2/approve", headers=H).status_code == 200
    assert c.get("/api/evals/sets/mine").json()["questions"] == 2


def test_questions_can_be_imported_in_bulk(stack: Any) -> None:
    c = admin(stack)
    make_set(c, questions=[])
    r = c.post("/api/evals/sets/mine/import", json={"questions": [FACT, FACT2, JUDGE_Q]}, headers=H)
    assert r.json() == {"added": 3, "total": 3}
    bad = c.post("/api/evals/sets/mine/import", json={"questions": [{"id": "z", "question": "q", "kind": "judge"}]},
                 headers=H)
    assert bad.status_code == 400


def test_drafting_runs_in_the_background_stores_pending_questions_and_needs_the_tick(
        stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from rag.eval import live_judge
    from test_api import POLICY, upload

    _, ctx = stack
    seen: list[str] = []

    class Writer(FakeJudge):
        def ask(self, system: str, prompt: str) -> str:
            seen.append(system)
            if "answer KEY" in system:  # the comparison of the answer-back with the key, by meaning
                return json.dumps([{"n": 1, "agrees": True}])
            if "NOT STATED" in system:  # the answer-back call
                return json.dumps([{"n": 1, "answer": "45 days"}])
            assert "45 days" in prompt, "the model was shown the real text of the chosen file"
            return json.dumps([{"question": "How many days do customers have to return physical goods?",
                                "expected": "45 days", "must_include": [["45 days"]], "evidence": "45 days"}])

    monkeypatch.setattr(live_judge, "open_judge", lambda *a, **k: Writer())
    c = admin(stack)
    doc = upload(c, ctx, "policy.md", POLICY)
    make_set(c, questions=[])
    body = {"file_ids": [doc["id"]], "n": 1, "complexity": "easy", "kinds": ["facts"],
            "instructions": "Ask like a customer would."}
    assert c.post("/api/evals/sets/mine/draft", json=body, headers=H).status_code == 400, "no tick, nothing spent"
    est = c.post("/api/evals/sets/mine/draft/estimate", json=body, headers=H).json()
    assert est["calls"] == 3 and est["questions"] == 1 and est["tokens"]["mid"] > 0
    r = c.post("/api/evals/sets/mine/draft", json={**body, "acknowledged": True}, headers=H)
    assert r.status_code == 200 and r.json()["kind"] == "draft", r.text
    job = wait_job(ctx)
    assert job["status"] == "done" and job["done"] == 3 and "Drafted 1 of 1" in job["message"]
    d = c.get("/api/evals/sets/mine").json()
    assert d["pending"] == 1 and d["questions"] == 0, "drafts count for nothing until approved"
    assert any("Ask like a customer would." in x for x in seen), "the owner's own instructions reach the writer"
    q = d["items"][0]
    assert q["status"] == "pending" and q["source"] == "policy.md" and q["group"] == "drafted-facts"
    assert c.post("/api/evals/sets/mine/draft", json={**body, "file_ids": ["nope"], "acknowledged": True},
                  headers=H).status_code == 400
    assert c.post("/api/evals/sets/mine/draft", json={**body, "n": 51, "acknowledged": True},
                  headers=H).status_code == 422, "at most 50 at a time"
    assert c.post("/api/evals/sets/mine/draft", json={**body, "complexity": "extreme", "acknowledged": True},
                  headers=H).status_code == 422


def test_drafting_from_a_spreadsheet_and_a_document_computes_each_tables_answer(
        stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from rag.eval import live_judge
    from test_api import POLICY, upload

    _, ctx = stack

    class Writer(FakeJudge):
        def ask(self, system: str, prompt: str) -> str:
            if system.startswith("You answer test questions about spreadsheets with SQL"):  # the second query
                asked = prompt.split("Questions:\n\n")[1].splitlines()
                return json.dumps([{"n": i, "sql": "SELECT COUNT(*) AS n FROM orders"} for i in range(1, len(asked) + 1)])
            if "SQL name" in system:  # the table drafter
                assert "order_id" in prompt and "Table `" in prompt, "the model saw the table's columns"
                return json.dumps([{"question": "How many orders are in the shop's order list?",
                                    "sql": "SELECT COUNT(*) FROM orders", "evidence": "45 days"}])
            if "answer KEY" in system:
                return json.dumps([{"n": 1, "agrees": True}])
            if "NOT STATED" in system:
                return json.dumps([{"n": 1, "answer": "45 days"}])
            return json.dumps([{"question": "How many days do customers have to return physical goods?",
                                "expected": "45 days", "must_include": [["45 days"]], "evidence": "45 days"}])

    monkeypatch.setattr(live_judge, "open_judge", lambda *a, **k: Writer())
    c = admin(stack)
    doc = upload(c, ctx, "policy.md", POLICY)
    sheet = upload(c, ctx, "orders.csv", "order_id,amount\n" + "\n".join(f"O{i},{i}" for i in range(1, 8)) + "\n")
    make_set(c, questions=[])
    body = {"file_ids": [doc["id"], sheet["id"]], "n": 4, "complexity": "easy", "kinds": ["facts"]}
    est = c.post("/api/evals/sets/mine/draft/estimate", json=body, headers=H).json()
    assert est["tables"] == 1 and est["sections"] >= 1 and est["questions"] >= 2, est
    assert c.post("/api/evals/sets/mine/draft", json={**body, "acknowledged": True}, headers=H).status_code == 200
    job = wait_job(ctx)
    assert job["status"] == "done", job
    items = c.get("/api/evals/sets/mine").json()["items"]
    tabled = [q for q in items if q["group"] in ("drafted-table", "drafted-doc-and-table")]
    assert tabled and all(q["expected"] == "7" and "orders.csv" in q["source"] for q in tabled)
    assert "kept unchecked" not in (job.get("message") or ""), "every table question was confirmed by a second query"
    assert any(q["group"] == "drafted-facts" for q in items), "the document's questions are drafted in the same run"
    ragas = c.post("/api/evals/sets/mine/draft/estimate", json={**body, "file_ids": [sheet["id"]], "source": "ragas"},
                   headers=H)
    assert ragas.status_code == 400 and "documents only" in ragas.text


# ------------------------------------------------------------------------------------------------ limits, estimate
def test_limits_have_safe_defaults_and_validate_what_is_saved(stack: Any) -> None:
    c = admin(stack)
    v = c.get("/api/evals/limits").json()
    assert v["values"]["per_run_usd"] == 5.0 and v["values"]["per_day_usd"] == 20.0
    assert c.put("/api/evals/limits", json={"values": {"per_run_usd": 2}}, headers=H).json()["values"]["per_run_usd"] == 2
    assert c.put("/api/evals/limits", json={"values": {"nope": 1}}, headers=H).status_code == 400
    assert c.put("/api/evals/limits", json={"values": {"per_run_usd": -1}}, headers=H).status_code == 400
    assert c.put("/api/evals/limits", json={"values": {"per_run_usd": "x"}}, headers=H).status_code == 400


def test_an_estimate_says_when_it_is_only_an_assumption_and_hides_dollars_without_prices(stack: Any) -> None:
    c = admin(stack)
    make_set(c)
    e = c.post("/api/evals/estimate", json=run_body(repeats=2), headers=H).json()
    assert e["answers"] == 4 and e["assumed"] is True and e["usd"] is None
    assert e["tokens"]["low"] < e["tokens"]["mid"] < e["tokens"]["high"] and e["notes"]
    p = c.post("/api/evals/estimate", json=run_body(price_in=1, price_out=4, voyage_rerank_price=0.05,
                                                    voyage_embed_price=0.1), headers=H).json()
    assert p["usd"]["mid"] > 0
    only_model = c.post("/api/evals/estimate", json=run_body(price_in=1, price_out=4), headers=H).json()
    assert only_model["usd"] is None, "a figure that leaves out the reranker would understate the cost"


def test_an_estimate_learns_from_earlier_runs_of_the_same_set(stack: Any) -> None:
    _, ctx = stack
    store = AdminStore(store_path(ctx.settings.data_dir))
    from rag.eval.results import AnswerRecord

    run = store.create_run("old", "mine", 1, {})
    for q in ("q1", "q2"):
        store.add(run, AnswerRecord(qid=q, group="g", kind="facts", split="dev", repeat=1, question=q, answer="a",
                                    verdict="pass", seconds=10, input_tokens=9000, output_tokens=1000))
    store.finish(run, "done")
    store.close()
    c = admin(stack)
    make_set(c)
    e = c.post("/api/evals/estimate", json=run_body(), headers=H).json()
    assert e["assumed"] is False and e["tokens"]["mid"] == 20000


def test_an_estimate_flags_what_would_break_a_limit_or_is_missing(stack: Any) -> None:
    c = admin(stack)
    make_set(c, requires=["not-uploaded.pdf"])
    c.put("/api/evals/limits", json={"values": {"per_run_tokens": 100}}, headers=H)
    e = c.post("/api/evals/estimate", json=run_body(), headers=H).json()
    assert "over the per-run token limit" in e["blocked"] and e["missing_files"] == ["not-uploaded.pdf"]


# ------------------------------------------------------------------------------------------------ starting a run
def start(c: Any, **over: Any) -> Any:
    return c.post("/api/evals/start", json=run_body(**over), headers=H)


def test_a_run_from_the_page_needs_the_tick_and_the_files_but_no_time_limited_permission(
        stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _, ctx = stack
    fake_live(monkeypatch)
    c = admin(stack)
    make_set(c)
    assert start(c, acknowledged=False).status_code == 400
    assert not permission.read(ctx.settings.data_dir), "no permission was ever given"
    assert start(c).status_code == 200, "pressing Start on the page is the owner's consent"
    wait_job(ctx)
    make_set(c, "needs", requires=["absent.pdf"])
    r = start(c, set_name="needs")
    assert r.status_code == 400 and r.json()["detail"]["code"] == "files" and "absent.pdf" in r.json()["detail"]["message"]
    assert start(c, set_name="no-such").status_code == 400


def test_started_from_code_with_the_permission_check_on_it_still_refuses_without_permission(
        stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _, ctx = stack
    fake_live(monkeypatch)
    make_set(admin(stack))
    req = jobs_mod.RunRequest(set_name="mine", acknowledged=True, check_permission=True)
    with pytest.raises(costs.JobError) as err:
        ctx.evals.start(req, "admin@x.test", "admin")
    assert err.value.code == "permission"


def test_several_question_sets_are_run_one_after_another_as_separate_runs(
        stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _, ctx = stack
    fake_live(monkeypatch)
    c = admin(stack)
    make_set(c, "first", questions=[FACT])
    make_set(c, "second", questions=[FACT2, {**FACT, "id": "q3"}])
    r = c.post("/api/evals/start", json={"set_names": ["first", "second"], "label": "both", "acknowledged": True,
                                         "workers": 1, "citations": False}, headers=H)
    assert r.status_code == 200, r.text
    job = wait_job(ctx)
    assert job["status"] == "done" and job["done"] == 3 and job["total"] == 3 and len(job["run_ids"]) == 2
    runs = {x["set"]: x for x in c.get("/api/evals").json()["runs"]}
    assert set(runs) == {"first", "second"} and runs["second"]["label"] == "both · second"
    est = c.post("/api/evals/estimate", json={"set_names": ["first", "second"], "workers": 1}, headers=H).json()
    assert est["questions"] == 3 and est["sets"] == {"first": 1, "second": 2}
    assert c.post("/api/evals/estimate", json={"set_names": []}, headers=H).status_code == 400


def test_a_started_run_answers_every_question_and_is_recorded_with_its_settings(
        stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _, ctx = stack
    fake_live(monkeypatch)
    c = admin(stack)
    make_set(c)
    r = start(c, label="first", repeats=2, overrides={"search_top_k": 5})
    assert r.status_code == 200, r.text
    job = wait_job(ctx)
    assert job["status"] == "done" and job["done"] == 4 and job["active"] is False and job["tokens"] == 4400
    run = c.get(f"/api/evals/{job['run_id']}").json()
    # with no judge chosen, nothing is counted right or wrong: every answer waits for the judge
    assert run["summary"]["accuracy"] is None and run["summary"]["unscored"] == 4 and run["run"]["label"] == "first"
    params = run["run"]["params"]
    assert params["overrides"] == {"search_top_k": 5} and params["repeats"] == 2
    assert [a["action"] for a in c.get("/api/evals/audit").json()["audit"]][:2] == ["run done", "run started"]


def test_only_one_run_goes_at_a_time_and_it_can_be_stopped(stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    _, ctx = stack
    gate = threading.Event()

    def slow(q: str) -> Answer:
        gate.wait(10)
        return Answer(text="42 7", usage={"input_tokens": 10})

    fake_live(monkeypatch, slow)
    c = admin(stack)
    make_set(c, questions=[FACT, FACT2, {**FACT, "id": "q3"}, {**FACT, "id": "q4"}])
    assert start(c).status_code == 200
    second = start(c)
    assert second.status_code == 409 and second.json()["detail"]["code"] == "busy"
    assert c.post("/api/evals/job/stop", headers=H).json()["stopped"] is True
    gate.set()
    job = wait_job(ctx)
    assert job["status"] == "stopped" and job["done"] < 4
    assert c.post("/api/evals/job/stop", headers=H).json()["stopped"] is False, "nothing is running now"


def test_a_run_over_the_limits_is_refused_before_anything_is_spent(stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _, ctx = stack
    fake_live(monkeypatch)
    c = admin(stack)
    make_set(c)
    c.put("/api/evals/limits", json={"values": {"per_run_tokens": 1000}}, headers=H)
    r = start(c)
    assert r.status_code == 400 and r.json()["detail"]["code"] == "limit"
    assert c.get("/api/evals").json()["runs"] == []


def test_a_costly_run_asks_for_a_second_confirmation(stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _, ctx = stack
    fake_live(monkeypatch)
    c = admin(stack)
    make_set(c)
    c.put("/api/evals/limits", json={"values": {"confirm_over_usd": 0.0001}}, headers=H)
    prices = {"price_in": 3, "price_out": 15, "voyage_rerank_price": 0.05, "voyage_embed_price": 0.1}
    r = start(c, **prices)
    assert r.status_code == 400 and r.json()["detail"]["code"] == "confirm"
    assert start(c, confirmed_high=True, **prices).status_code == 200
    wait_job(ctx)


def test_the_cost_cap_stops_a_run_part_way(stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _, ctx = stack
    fake_live(monkeypatch, lambda q: Answer(text="42 7", usage={"input_tokens": 10, "cost_usd": 0.5,
                                                                "voyage_cost_usd": 0.0}))
    c = admin(stack)
    make_set(c, questions=[{**FACT, "id": f"q{i}"} for i in range(6)])
    assert start(c, price_in=0.0001, price_out=0.0001, voyage_rerank_price=0.0001, max_usd=0.9).status_code == 200
    job = wait_job(ctx)
    assert job["status"] == "stopped" and 1 <= job["done"] < 6 and "limit" in job["message"].lower()


# ------------------------------------------------------------------------------------------------ judging
class FakeJudge:
    name = "judge-model"

    def __init__(self) -> None:
        self.calls = 0

    def ask(self, system: str, prompt: str) -> str:
        self.calls += 1
        points = prompt.split("POINTS:\n", 1)[1].split("\n\n", 1)[0].splitlines()
        return json.dumps({"covered": [True] * len(points), "mistakes": [], "unsupported": [], "reason": "covers both"})

    def close(self) -> None:
        pass


def test_a_run_can_be_judged_in_the_same_job_and_judged_again_later(stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from rag.eval import live_judge

    _, ctx = stack
    fake_live(monkeypatch)
    judge = FakeJudge()
    seen: dict[str, Any] = {}

    def opener(settings: Any, email: Any = None, model: Any = None, use_separate: bool = True,
               check_permission: bool = True, effort: Any = None) -> FakeJudge:
        seen.update(model=model, use_separate=use_separate, check_permission=check_permission, effort=effort)
        return judge

    monkeypatch.setattr(live_judge, "open_judge", opener)
    c = admin(stack)
    make_set(c, questions=[FACT, JUDGE_Q])
    assert start(c, judge={"mode": "answering", "repeats": 1}).status_code == 200
    job = wait_job(ctx)
    assert job["status"] == "done" and judge.calls == 2 and seen["use_separate"] is False, "every answer is judged"
    assert seen["check_permission"] is False, "the page is the owner: no time-limited permission is asked for"
    run = c.get(f"/api/evals/{job['run_id']}").json()
    j1 = next(a for a in run["answers"] if a["qid"] == "j1")
    assert j1["verdict"] == "pass" and j1["judgment"]["reason"] == "covers both"
    q1 = next(a for a in run["answers"] if a["qid"] == "q1")
    assert q1["verdict"] == "pass" and q1["rubric"] == ["Gives 42"], "a short exact answer is judged too, by meaning"
    assert run["judge"]["model"] == "judge-model" and run["judge"]["answers_judged"] == 2
    assert run["judge"]["id"].startswith("judge-model@medium|"), "the judge id names its own effort"
    again = c.post(f"/api/evals/{job['run_id']}/judge", json={"judge": {"mode": "model", "model": "other"}}, headers=H)
    assert again.status_code == 200
    wait_job(ctx)
    assert seen["model"] == "other" and judge.calls == 4
    assert c.post("/api/evals/nope/judge", json={"judge": {"mode": "saved"}}, headers=H).status_code == 400


def test_the_citation_check_runs_after_the_answers_by_default(stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from rag.eval import live_judge

    _, ctx = stack
    fake_live(monkeypatch, lambda q: Answer(text="The answer is 42 [1].", usage={"input_tokens": 1000},
                                            sources=[{"n": 1, "path": "a.md", "passage": "It is 42.", "snippet": "x"}]))

    class CiteJudge(FakeJudge):
        def ask(self, system: str, prompt: str) -> str:
            self.calls += 1
            assert "Passages the answer cites" in prompt and "It is 42." in prompt
            return json.dumps({"sentences": [{"s": 1, "label": "supported", "helps": {"1": True}}]})

    judge = CiteJudge()
    monkeypatch.setattr(live_judge, "open_judge", lambda *a, **k: judge)
    c = admin(stack)
    make_set(c, questions=[FACT])
    est = c.post("/api/evals/estimate", json={**run_body(), "citations": True}, headers=H).json()
    assert est["citations"]["answers"] == 1, "the check is in the estimate"
    assert c.post("/api/evals/start", json={"set_name": "mine", "acknowledged": True, "workers": 1},
                  headers=H).status_code == 200, "on when not said otherwise"
    job = wait_job(ctx)
    assert job["status"] == "done" and judge.calls == 1
    run = c.get(f"/api/evals/{job['run_id']}").json()
    assert run["citations"]["summary"]["recall"] == 1.0 and run["citations"]["summary"]["precision"] == 1.0
    assert run["answers"][0]["citations"]["scores"]["claims"] == 1
    assert c.post(f"/api/evals/{job['run_id']}/citations", json={"judge": {"mode": "saved"}},
                  headers=H).status_code == 200, "a finished run can be checked again"
    wait_job(ctx)
    assert judge.calls == 2


def test_answers_are_judged_and_checked_while_the_next_answers_are_written(
        stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    import time

    from rag.eval import live_judge

    _, ctx = stack
    events: list[str] = []
    lock = threading.Lock()

    def answer(q: str) -> Answer:
        time.sleep(0.3)  # a slow answering model: the checks of earlier answers run meanwhile
        with lock:
            events.append("answer")
        return Answer(text="It is 42 [1].", usage={"input_tokens": 1000},
                      sources=[{"n": 1, "path": "a.md", "passage": "It is 42.", "snippet": "x"}])

    class Both(FakeJudge):
        def ask(self, system: str, prompt: str) -> str:
            with lock:
                self.calls += 1
                events.append("check")
            if "Passages the answer cites" in prompt:
                return json.dumps({"sentences": [{"s": 1, "label": "supported", "helps": {"1": True}}]})
            return super().ask(system, prompt)

    judge = Both()
    monkeypatch.setattr(live_judge, "open_judge", lambda *a, **k: judge)
    fake_live(monkeypatch, answer)
    c = admin(stack)
    make_set(c, questions=[{**FACT, "id": f"q{i}"} for i in range(4)])
    assert start(c, judge={"mode": "saved"}, citations=True).status_code == 200
    job = wait_job(ctx)
    assert job["status"] == "done" and events.count("check") == 8, "every answer judged and checked once"
    assert events.index("check") < len(events) - 1 - events[::-1].index("answer"), \
        "checks started before the last answer was written"
    run = c.get(f"/api/evals/{job['run_id']}").json()
    assert run["judge"]["answers_judged"] == 4 and run["citations"]["summary"]["recall"] == 1.0
    assert all(a["verdict"] == "pass" for a in run["answers"])


def test_after_the_last_answer_the_bar_counts_checks_two_per_answer_not_answers(
        stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    import time

    from rag.eval import live_judge

    _, ctx = stack
    release = threading.Event()

    class Slow(FakeJudge):
        def ask(self, system: str, prompt: str) -> str:
            release.wait(20)  # the checks are still going when the last answer is saved
            if "Passages the answer cites" in prompt:
                return json.dumps({"sentences": [{"s": 1, "label": "supported", "helps": {"1": True}}]})
            return super().ask(system, prompt)

    monkeypatch.setattr(live_judge, "open_judge", lambda *a, **k: Slow())
    fake_live(monkeypatch, lambda q: Answer(text="It is 42 [1].", usage={"input_tokens": 1000},
                                           sources=[{"n": 1, "path": "a.md", "passage": "It is 42.", "snippet": "x"}]))
    c = admin(stack)
    make_set(c, questions=[{**FACT, "id": f"q{i}"} for i in range(4)])
    assert start(c, judge={"mode": "saved"}, citations=True).status_code == 200
    seen: dict[str, Any] = {}
    for _ in range(200):
        seen = c.get("/api/evals/job").json()["job"] or {}
        if seen.get("status") == "checking":
            break
        time.sleep(0.05)
    release.set()
    assert seen.get("status") == "checking" and seen["total"] == 8 and seen["active"], \
        "4 answers, each judged and citation-checked: 8 checks, shown as checks"
    assert wait_job(ctx)["status"] == "done"


def test_answers_drawn_only_from_tables_are_judged_but_not_citation_checked_or_ragas_scored(
        stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from rag.eval import live_judge

    _, ctx = stack
    prompts: list[str] = []

    class Seeing(FakeJudge):
        def ask(self, system: str, prompt: str) -> str:
            prompts.append(prompt)
            if "Passages the answer cites" in prompt:
                return json.dumps({"sentences": [{"s": 1, "label": "supported", "helps": {"1": True}}]})
            return super().ask(system, prompt)

    def answer(q: str) -> Answer:  # q0 from a table query, q1 from a document
        table = q.endswith("0")
        src = ({"n": 1, "kind": "table", "path": "orders.csv", "passage": "SELECT 42\n| 42 |", "snippet": "x"}
               if table else {"n": 1, "path": "a.md", "passage": "It is 42.", "snippet": "x"})
        return Answer(text="It is 42 [1].", usage={"input_tokens": 1000}, sources=[src])

    monkeypatch.setattr(live_judge, "open_judge", lambda *a, **k: Seeing())
    fake_live(monkeypatch, answer)
    c = admin(stack)
    make_set(c, questions=[{**FACT, "id": "q0", "question": "Question 0"}, {**FACT, "id": "q1", "question": "Question 1"}])
    assert start(c, judge={"mode": "saved"}, citations=True).status_code == 200
    job = wait_job(ctx)
    run = c.get(f"/api/evals/{job['run_id']}").json()
    assert run["judge"]["answers_judged"] == 2, "both answers are judged against their expected answer"
    assert sum("Passages the answer cites" in p for p in prompts) == 1, "only the document answer is citation-checked"
    assert "1 answers to table questions were not citation-checked" in job["message"]
    store = ctx.evals.store()
    try:
        kept = {r.qid: r.sources[0] for r in store.answers(job["run_id"])}
        assert kept["q0"].get("kind") == "table" and kept["q1"].get("kind") != "table", \
            "a stored answer keeps which of its sources are table query results"
        assert costs.ragas_count(store, job["run_id"]) == 1, "RAGAS reads passages: the table answer is left out"
    finally:
        store.close()


def test_a_run_of_table_questions_leaves_the_citation_check_and_ragas_out_and_the_pages_know(
        stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Questions about spreadsheets are checked against their computed answer. The citation check and RAGAS read
    passages: with only table questions chosen they are not estimated, not run and not shown, whatever was ticked; a
    refusal to a table question (it cites nothing) is not citation-checked either."""
    from rag.eval import jobs, live_judge

    _, ctx = stack
    prompts: list[str] = []

    class Seeing(FakeJudge):
        def ask(self, system: str, prompt: str) -> str:
            prompts.append(prompt)
            return super().ask(system, prompt)

    monkeypatch.setattr(live_judge, "open_judge", lambda *a, **k: Seeing())
    fake_live(monkeypatch, lambda q: Answer(text="It is 42.", usage={"input_tokens": 1000}, sources=[]))
    c = admin(stack)
    table_qs = [{**FACT, "id": "t1", "source": "orders.csv"},
                {"id": "t2", "group": "g", "question": "What profit?", "kind": "abstain", "source": "orders.csv"}]
    make_set(c, questions=table_qs)
    sets = {s["name"]: s for s in c.get("/api/evals/sets").json()["sets"]}
    assert sets["mine"]["tables"] == 2
    assert all(q["table"] for q in c.get("/api/evals/sets/mine").json()["items"])
    est = c.post("/api/evals/estimate", json=run_body(citations=True), headers=H).json()
    assert est["table_questions"] == 2 and "citations" not in est, "nothing is estimated for a check that won't run"
    assert start(c, judge={"mode": "saved"}, citations=True).status_code == 200
    job = wait_job(ctx)
    assert job["status"] == "done" and job["message"].endswith(jobs.TABLES_ONLY), job
    assert not any("Passages the answer cites" in p for p in prompts), "no citation check was sent"
    run = c.get(f"/api/evals/{job['run_id']}").json()
    assert run["tables"] == {"questions": 2, "table_questions": 2} and run["citations"]["summary"] is None

    make_set(c, name="mixed", questions=[{**FACT, "id": "t1", "source": "orders.csv"}, {**FACT, "id": "d1"}])
    assert c.post("/api/evals/estimate", json=run_body(set_name="mixed", citations=True),
                  headers=H).json()["citations"]["answers"] == 1, "only the document question is citation-checked"


def test_old_citation_and_ragas_results_on_table_questions_are_shown_and_counted_nowhere(
        stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Runs before 2026-12-14 citation-checked a refusal to a table question. Results (the run and each answer), the
    scorecard, the comparison and the command-line report all read stored checks without the table questions'."""
    from rag.eval import qsets
    from rag.eval.report import format_summary

    _, ctx = stack
    fake_live(monkeypatch, lambda q: Answer(text="It is 42.", usage={"input_tokens": 1000}, sources=[]))
    c = admin(stack)
    make_set(c, questions=[{**FACT, "id": "t1", "source": "orders.csv"}, {**FACT, "id": "d1"}])
    assert start(c).status_code == 200
    job = wait_job(ctx)
    rid = job["run_id"]
    store = ctx.evals.store()
    try:
        check = {"version": 1, "error": "", "scores": {"claims": 1, "unsupported": 1, "citations": 0},
                 "statements": [{"text": "It is 42.", "refs": [], "label": "unsupported", "helps": {}}]}
        for qid in ("t1", "d1"):
            store.put_citations(rid, qid, 1, "judge-model", check)
            store.put_ragas(rid, qid, 1, "judge-model", {"faithfulness": 0.0})
        tables = qsets.table_question_ids(store, "mine")
        report = format_summary(store.run(rid), store.answers(rid), tables=tables)
    finally:
        store.close()
    assert tables == {"t1"}
    run = c.get(f"/api/evals/{rid}").json()
    by_q = {a["qid"]: a for a in run["answers"]}
    assert by_q["t1"]["citations"] is None and by_q["t1"]["ragas"] is None and by_q["t1"]["numbers_not_found"] == []
    assert by_q["d1"]["citations"] is not None and by_q["d1"]["ragas"] is not None
    assert run["tables"] == {"questions": 2, "table_questions": 1}
    assert run["citations"]["summary"]["answers"] == 1, "the run's citation figures count the document question only"
    assert "citation accuracy" in report, "a mixed run keeps its citation lines"
    card = c.get("/api/evals/scorecard").json()
    assert [a["citation_recall"] for a in card["answers"] if a["set"] == "mine"] == [0.0]


def test_stop_during_the_citation_check_ends_the_job_stopped_not_failed() -> None:
    from rag.eval import citations, permission

    def guard() -> None:
        raise permission.EvalPermissionError("You stopped the run.")

    assert citations.check_run([("q", 1, "Q?", "A [1].", {1: "A."})], lambda prompt: "{}", guard=guard) == {}


def test_the_judge_keeps_its_own_effort_and_its_tokens_count_in_the_days_ledger(
        stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from rag.eval import live_judge

    class Spending(FakeJudge):
        effort = "high"
        tokens = 5000
        used = {"input_tokens": 4000, "output_tokens": 1000, "cache_write_tokens": 0, "calls": 1}
        judge_id_name = "judge-model@high"

    seen: dict[str, Any] = {}

    def opener(*a: Any, **k: Any) -> Spending:
        seen.update(k)
        return Spending()

    monkeypatch.setattr(live_judge, "open_judge", opener)
    _, ctx = stack
    fake_live(monkeypatch)
    c = admin(stack)
    make_set(c, questions=[FACT, JUDGE_Q])
    assert start(c, judge={"mode": "answering"}, overrides={"thinking_effort": "low"}).status_code == 200
    job = wait_job(ctx)
    assert seen.get("effort") is None, "the run's effort is never handed to the judge (none chosen: its own)"
    run = c.get(f"/api/evals/{job['run_id']}").json()
    assert run["judge"]["id"].startswith("judge-model@high|") and run["judge"]["effort"] == "high"
    store = AdminStore(store_path(ctx.settings.data_dir))
    try:
        assert costs.ledger(store)["tokens"] == 2 * 1100 + 5000, "two answers and the judge"
    finally:
        store.close()


def test_todays_limit_is_checked_before_every_answer_not_only_at_the_start(
        stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _, ctx = stack
    fake_live(monkeypatch, lambda q: Answer(text="42 7", usage={"input_tokens": 40_000}))
    c = admin(stack)
    make_set(c, questions=[{**FACT, "id": f"q{i}"} for i in range(4)])
    c.put("/api/evals/limits", json={"values": {"per_day_tokens": 100_000}}, headers=H)
    assert start(c).status_code == 200, "the estimate (4 x 17,000) fits the day"
    job = wait_job(ctx)
    assert job["status"] == "stopped" and job["done"] == 3 and "today" in job["message"].lower()


def test_judging_needs_a_run_with_answers_waiting_for_the_judge(stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _, ctx = stack
    fake_live(monkeypatch)
    c = admin(stack)
    make_set(c, questions=[{**FACT, "never": ["42"]}])  # the answer holds the code word: failed outright, no judge
    start(c)
    run_id = wait_job(ctx)["run_id"]
    r = c.post(f"/api/evals/{run_id}/judge", json={"judge": {"mode": "saved"}}, headers=H)
    assert r.status_code == 400 and "no answers waiting for the judge" in r.json()["detail"]["message"]


# ------------------------------------------------------------------------------------------------ runs, export, grading
def finished_run(stack: Any, monkeypatch: pytest.MonkeyPatch, questions: list[dict[str, Any]] | None = None) -> str:
    _, ctx = stack
    fake_live(monkeypatch)
    c = admin(stack)
    make_set(c, questions=questions)
    start(c)
    return str(wait_job(ctx)["run_id"])


def test_a_run_can_be_renamed_tagged_archived_and_deleted(stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    run_id = finished_run(stack, monkeypatch)
    c = admin(stack)
    r = c.patch(f"/api/evals/{run_id}", json={"label": "baseline", "tags": ["baseline"], "archived": True}, headers=H)
    assert r.json()["tags"] == ["baseline"] and r.json()["archived"] is True
    assert c.get("/api/evals").json()["runs"] == []
    shown = c.get("/api/evals?archived=true").json()["runs"]
    assert shown[0]["label"] == "baseline" and shown[0]["archived"] is True
    assert c.delete(f"/api/evals/{run_id}", headers=H).status_code == 200
    assert c.get(f"/api/evals/{run_id}").status_code == 404 and c.delete(f"/api/evals/{run_id}", headers=H).status_code == 404


def test_several_runs_are_deleted_together_all_or_nothing_and_each_is_audited(stack: Any) -> None:
    _, ctx = stack
    store = AdminStore(store_path(ctx.settings.data_dir))
    ids = [store.create_run(f"r{i}", "mine", 1, {}) for i in range(3)]
    store.close()
    c = admin(stack)
    # one unknown id: nothing is deleted
    assert c.post("/api/evals/delete", json={"ids": [ids[0], "nope"]}, headers=H).status_code == 404
    assert c.get(f"/api/evals/{ids[0]}").status_code == 200
    assert c.post("/api/evals/delete", json={"ids": []}, headers=H).status_code == 422
    r = c.post("/api/evals/delete", json={"ids": ids[:2] + [ids[0]]}, headers=H)
    assert r.status_code == 200 and r.json()["deleted"] == 2
    assert [c.get(f"/api/evals/{i}").status_code for i in ids] == [404, 404, 200]
    store = AdminStore(store_path(ctx.settings.data_dir))
    assert sum(a["action"] == "run deleted" for a in store.audits()) == 2
    store.close()


def test_a_run_exports_as_csv_and_json(stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    run_id = finished_run(stack, monkeypatch)
    c = admin(stack)
    csv_r = c.get(f"/api/evals/{run_id}/export?format=csv")
    assert csv_r.headers["content-type"].startswith("text/csv") and "attachment" in csv_r.headers["content-disposition"]
    lines = csv_r.text.strip().splitlines()
    assert lines[0].startswith("qid,group,kind") and len(lines) == 3
    js = c.get(f"/api/evals/{run_id}/export?format=json").json()
    assert len(js["answers"]) == 2 and js["run"]["id"] == run_id
    assert c.get("/api/evals/nope/export").status_code == 404


def test_the_options_list_gives_the_wizard_everything_it_offers(stack: Any) -> None:
    o = admin(stack).get("/api/evals/options").json()
    assert o["files"] == [] and set(o["judge"]) == {"answering_model", "saved_model", "saved_provider", "effort"}
    assert "presets" not in o and "permission" not in o
    assert any(f["key"] == "search_rerank_candidates" for f in o["fields"])
    assert o["current"]["search_top_k"] and o["limits"]["values"] and "price_in" in o["prices"]


def test_the_compare_view_warns_when_the_two_runs_are_not_alike(stack: Any) -> None:
    _, ctx = stack
    store = AdminStore(store_path(ctx.settings.data_dir))
    from rag.eval.results import AnswerRecord

    def mk(label: str, workers: int, version: int) -> str:
        run = store.create_run(label, "mine", 1, {"workers": workers, "set_version": version})
        for i in range(3):
            store.add(run, AnswerRecord(qid=f"q{i}", group="g", kind="facts", split="dev", repeat=1, question="q",
                                        answer="a", verdict="pass"))
        store.finish(run, "done")
        return run

    a, b = mk("a", 1, 1), mk("b", 4, 2)
    store.close()
    d = admin(stack).get(f"/api/evals/compare?a={a}&b={b}").json()
    text = " ".join(d["warnings"])
    assert "answers at once" in text and "question set changed" in text and "Only 3 questions" in text


def test_a_custom_sets_documents_can_be_changed_but_a_built_in_sets_cannot(stack: Any) -> None:
    c = admin(stack)
    make_set(c, requires=["a.pdf"])
    r = c.patch("/api/evals/sets/mine", json={"requires": ["b.pdf", " c.pdf ", "b.pdf", ""]}, headers=H)
    assert r.json() == {"requires": ["b.pdf", "c.pdf"]}
    assert [x["name"] for x in c.get("/api/evals/sets/mine").json()["requires"]] == ["b.pdf", "c.pdf"]
    assert c.get("/api/evals/sets/mine").json()["questions"] == 2, "the questions are kept"
    built_in = next(s["name"] for s in c.get("/api/evals/sets").json()["sets"] if s["source"] == "built-in")
    assert c.patch(f"/api/evals/sets/{built_in}", json={"requires": []}, headers=H).status_code == 404


def test_approve_all_turns_every_valid_draft_into_a_counted_question_in_one_new_version(stack: Any) -> None:
    c = admin(stack)
    make_set(c, questions=[FACT])
    for qid in ("d1", "d2"):
        q = {**FACT, "id": qid, "question": f"Drafted {qid}?"}
        c.put("/api/evals/sets/mine/questions", json={"question": q, "approve": False}, headers=H)
    before = c.get("/api/evals/sets/mine").json()
    assert before["questions"] == 1 and before["pending"] == 2
    r = c.post("/api/evals/sets/mine/approve-all", headers=H).json()
    assert r == {"approved": 2, "skipped": []}
    after = c.get("/api/evals/sets/mine").json()
    assert after["questions"] == 3 and after["pending"] == 0 and after["version"] == before["version"] + 1
    assert c.post("/api/evals/sets/mine/approve-all", headers=H).json() == {"approved": 0, "skipped": []}
    built_in = next(s["name"] for s in c.get("/api/evals/sets").json()["sets"] if s["source"] == "built-in")
    assert c.post(f"/api/evals/sets/{built_in}/approve-all", headers=H).status_code == 404
    assert c.post("/api/evals/sets/nope/approve-all", headers=H).status_code == 404


def test_a_runs_spend_and_the_live_job_tell_in_cached_and_out_tokens_apart(
        stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _, ctx = stack
    fake_live(monkeypatch, lambda q: Answer(text="42 7", usage={"input_tokens": 900, "output_tokens": 120,
                                                                "cache_read_tokens": 4000}))
    c = admin(stack)
    make_set(c)
    assert start(c).status_code == 200
    job = wait_job(ctx)
    assert (job["input_tokens"], job["output_tokens"], job["cache_read_tokens"]) == (1800, 240, 8000)
    assert job["tokens"] == 2040, "the total (limits use it) is in + out, cache apart"
    spend = c.get("/api/evals").json()["runs"][0]["spend"]
    assert (spend["input_tokens"], spend["output_tokens"], spend["cache_read_tokens"]) == (1800, 240, 8000)
    est = c.post("/api/evals/estimate", json={"set_names": ["mine"], "workers": 1, "citations": False}, headers=H).json()
    assert set(est["split"]) == {"input", "output", "cached"} and est["split"]["output"] > 0
    assert abs(est["split"]["input"] + est["split"]["output"] - est["tokens"]["mid"]) <= 2


def test_a_job_whose_worker_died_does_not_block_the_next_run(stack: Any) -> None:
    import threading

    from rag.eval.jobs import JobState

    _, ctx = stack
    jobs = ctx.evals
    t = threading.Thread(target=lambda: None)
    t.start()
    t.join()
    jobs._job, jobs._thread = JobState(id="j_x", kind="run", label="x", set_name="s", status="running"), t
    assert jobs.active() is False and jobs._job.status == "failed"



def test_the_model_to_test_and_the_judges_effort_are_chosen_per_run(stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Model to test: the chat model or the judge model saved in Settings. The judge thinks at the effort chosen for
    this run (else its Settings effort); a wrong effort is refused before anything starts."""
    from rag.eval import live_judge

    _, ctx = stack
    opened: dict[str, Any] = {}

    def live(*a: Any, **k: Any) -> LiveAgent:
        opened.update(k)
        return LiveAgent(answer=lambda q: Answer(text="it is 42 and 7"), fingerprint={"model": "judge-model"},
                         rerank_candidates=0, close=lambda: None)

    monkeypatch.setattr(jobs_mod, "open_live", live)
    seen: dict[str, Any] = {}

    def opener(*a: Any, **k: Any) -> FakeJudge:
        seen.update(k)
        return FakeJudge()

    monkeypatch.setattr(live_judge, "open_judge", opener)
    c = admin(stack)
    make_set(c, questions=[FACT, JUDGE_Q])
    bad = start(c, judge={"mode": "saved", "effort": "extreme"}, answer_with="judge")
    assert bad.status_code == 400 and "Judge thinking effort" in bad.text
    assert start(c, judge={"mode": "saved", "effort": "high"}, answer_with="judge").status_code == 200
    assert wait_job(ctx)["status"] == "done"
    assert opened["use_judge_model"] is True and seen["effort"] == "high" and seen["use_separate"] is True
    assert c.post("/api/evals/start", json=run_body(answer_with="other"), headers=H).status_code == 422


# ------------------------------------------------------------------------------------------------ RAGAS
class FakeRagasProcess:
    """Stands in for the RAGAS process: stores scores for each answer as the real one does, prints its progress."""
    def __init__(self, args: dict[str, Any], store_file: Any, tokens: int = 3000) -> None:
        store = AdminStore(store_file)
        lines = []
        todo = [r for r in store.answers(args["run_id"]) if r.kind != "abstain"]
        for i, r in enumerate(todo, 1):
            store.put_ragas(args["run_id"], r.qid, r.repeat, "fake@medium|ragas1",
                            {"version": 1, "scores": {"faithfulness": 0.5}, "skipped": {}, "failed": {},
                             "unsupported": [{"claim": "made up", "why": "not in the passages"}]})
            lines.append(json.dumps({"type": "progress", "done": i, "total": len(todo), "tokens": tokens * i}))
        lines.append(json.dumps({"type": "done", "done": len(todo), "total": len(todo), "tokens": tokens * len(todo)}))
        store.close()
        self.args = args
        self.stdout = iter(line + "\n" for line in lines)

    def poll(self) -> int:
        return 0

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def terminate(self) -> None: ...

    def kill(self) -> None: ...


def test_a_stored_run_can_be_scored_with_ragas_and_the_scores_show_in_results(
        stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from rag.eval import jobs, ragas_eval

    _, ctx = stack
    run_id = finished_run(stack, monkeypatch)
    seen: list[dict[str, Any]] = []
    path = store_path(ctx.settings.data_dir)

    def spawn(self: Any, args: dict[str, Any]) -> FakeRagasProcess:
        seen.append(args)
        return FakeRagasProcess(args, path)
    monkeypatch.setattr(jobs.EvalJobs, "_spawn", spawn)
    monkeypatch.setattr(ragas_eval, "available", lambda: True)
    c = admin(stack)
    assert c.post(f"/api/evals/{run_id}/ragas", json={"metrics": ["vibes"]}, headers=H).status_code == 400
    r = c.post(f"/api/evals/{run_id}/ragas", json={"metrics": ["faithfulness"]}, headers=H)
    assert r.status_code == 200, r.text
    job = wait_job(ctx)
    assert job["status"] == "done" and "RAGAS scored" in job["message"]
    assert seen[0]["metrics"] == ["faithfulness"] and seen[0]["run_id"] == run_id
    detail = c.get(f"/api/evals/{run_id}").json()
    assert detail["ragas"]["grader"] == "fake@medium|ragas1"
    assert detail["ragas"]["summary"]["metrics"]["faithfulness"]["mean"] == 0.5
    scored = [a for a in detail["answers"] if a["ragas"]]
    assert scored and scored[0]["ragas"]["unsupported"][0]["claim"] == "made up"
    csv_text = c.get(f"/api/evals/{run_id}/export?format=csv").text
    assert "ragas_faithfulness" in csv_text.splitlines()[0] and ",0.5," in csv_text, "RAGAS scores in the download"
    store = AdminStore(path)
    try:
        assert sum(t for t, _ in store.spend_rows("ragas")) > 0, "RAGAS's tokens count in the day's spend"
        from rag.eval.costs import ledger, spend_of
        from rag.eval.jobs import forget_run

        before, own = ledger(store)["tokens"], spend_of(store.answers(run_id))["tokens"]
        forget_run(store, run_id)
        assert ledger(store)["tokens"] == before > 0, "deleting today's run does not free today's limit"
        assert own == 0 or any(r["kind"] == "deleted run" and r["tokens"] == own for r in store.spends())
        assert store.ragas(run_id) == (None, {}), "deleting a run deletes its RAGAS scores"
    finally:
        store.close()


def test_ragas_is_refused_when_it_is_not_installed(
        stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from rag.eval import ragas_eval

    run_id = finished_run(stack, monkeypatch)
    monkeypatch.setattr(ragas_eval, "available", lambda: False)
    r = admin(stack).post(f"/api/evals/{run_id}/ragas", json={}, headers=H)
    assert r.status_code == 400 and "not installed" in r.json()["detail"]["message"]


def test_compare_shows_ragas_changes_over_the_questions_both_runs_have(
        stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _, ctx = stack
    first = finished_run(stack, monkeypatch)
    c = admin(stack)
    start(c)
    second = str(wait_job(ctx)["run_id"])
    store = AdminStore(store_path(ctx.settings.data_dir))
    try:
        assert evals_view.compare_ragas(store, first, second) is None, "nothing to compare without RAGAS scores"
        qids = [r.qid for r in store.answers(first)]
        for run, v, grader in ((first, 0.5, "m@medium|ragas3"), (second, 1.0, "m@medium|ragas3")):
            for q in qids:
                store.put_ragas(run, q, 1, grader, {"scores": {"faithfulness": v}})
        got = evals_view.compare_ragas(store, first, second)
        assert got is not None and got["same_grader"]
        assert got["metrics"] == [{"metric": "faithfulness", "label": got["metrics"][0]["label"],
                                   "questions": len(set(qids)), "before": 0.5, "after": 1.0}]
        store.put_ragas(second, qids[0], 1, "other@medium|ragas3", {"scores": {"faithfulness": 0.0}})
        later = evals_view.compare_ragas(store, first, second)
        assert later is not None and not later["same_grader"], "another grader is said"
    finally:
        store.close()
    assert "ragas" in c.get(f"/api/evals/compare?a={first}&b={second}").json()


class FakeDraftProcess:
    """Stands in for RAGAS's drafting process: prints a start line, one question written from the chosen text, and
    done, as the real one does."""
    def __init__(self, args: dict[str, Any], tokens: int = 50_000) -> None:
        passage = next(p["text"] for p in args["pieces"] if "45 days" in p["text"])
        lines = [{"type": "start", "passages": len(args["pieces"]), "asked": 2, "tokens": 0},
                 {"type": "sample", "question": "How many days do customers have to return physical goods?",
                  "reference": "45 days", "contexts": [passage], "synthesizer": "single_hop_specific"},
                 {"type": "done", "written": 1, "tokens": tokens}]
        self.args = args
        self.stdout = iter(json.dumps(x) + "\n" for x in lines)

    def poll(self) -> int:
        return 0

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def terminate(self) -> None: ...

    def kill(self) -> None: ...


def test_drafting_with_ragas_runs_our_checks_on_its_questions_and_counts_its_tokens(
        stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from rag.eval import jobs, live_judge, ragas_eval
    from test_api import POLICY, upload

    _, ctx = stack

    class Converter(FakeJudge):
        def ask(self, system: str, prompt: str) -> str:
            if "answer KEY" in system:
                return json.dumps([{"n": 1, "agrees": True}])
            if "NOT STATED" in system:
                return json.dumps([{"n": 1, "answer": "45 days"}])
            assert "Do not change the question" in system and "45 days" in prompt
            return json.dumps({"kind": "facts", "expected": "45 days", "must_include": [["45 days"]],
                               "evidence": ["45 days"]})

    spawned: list[tuple[dict[str, Any], str]] = []

    def spawn(self: Any, args: dict[str, Any], module: str = "") -> FakeDraftProcess:
        spawned.append((args, module))
        return FakeDraftProcess(args)
    monkeypatch.setattr(live_judge, "open_judge", lambda *a, **k: Converter())
    monkeypatch.setattr(jobs.EvalJobs, "_spawn", spawn)
    monkeypatch.setattr(ragas_eval, "available", lambda: True)
    c = admin(stack)
    doc = upload(c, ctx, "policy.md", POLICY)
    make_set(c, questions=[])
    body = {"file_ids": [doc["id"]], "n": 1, "source": "ragas"}
    est = c.post("/api/evals/sets/mine/draft/estimate", json=body, headers=H).json()
    assert est["written"] == 2 and any("RAGAS reads" in n for n in est["notes"])
    r = c.post("/api/evals/sets/mine/draft", json={**body, "acknowledged": True}, headers=H)
    assert r.status_code == 200, r.text
    job = wait_job(ctx)
    assert job["status"] == "done" and "Drafted 1 of 1" in job["message"] and "written by RAGAS" in job["message"]
    assert spawned[0][1] == "rag.eval.ragas_draft" and spawned[0][0]["n"] == 1
    q = c.get("/api/evals/sets/mine").json()["items"][0]
    assert q["status"] == "pending" and q["group"] == "ragas-single-hop" and q["must_include"] == [["45 days"]]
    store = AdminStore(store_path(ctx.settings.data_dir))
    try:
        assert sum(t for t, _ in store.spend_rows("draft")) >= 50_000, "RAGAS's own tokens count in the day's spend"
    finally:
        store.close()
    monkeypatch.setattr(ragas_eval, "available", lambda: False)
    off = c.post("/api/evals/sets/mine/draft/estimate", json=body, headers=H)
    assert off.status_code == 400 and "not installed" in off.json()["detail"]["message"]


def test_a_ragas_process_that_dies_silently_says_it_ended_early(stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from rag.eval import jobs, ragas_eval

    _, ctx = stack
    run_id = finished_run(stack, monkeypatch)

    class Dying(FakeRagasProcess):
        returncode = -9

        def __init__(self, args: dict[str, Any]) -> None:
            self.args, self.stdout = args, iter([])

        def poll(self) -> int:
            return -9

    monkeypatch.setattr(jobs.EvalJobs, "_spawn", lambda self, args: Dying(args))
    monkeypatch.setattr(ragas_eval, "available", lambda: True)
    c = admin(stack)
    assert c.post(f"/api/evals/{run_id}/ragas", json={"metrics": ["faithfulness"]}, headers=H).status_code == 200
    job = wait_job(ctx)
    assert "scored 0 of" in job["message"] and "ended before it finished (exit code -9)" in job["message"]


def test_a_citation_check_ended_by_a_limit_says_how_many_answers_it_skipped(
        stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from rag.eval import jobs, live_judge, permission

    _, ctx = stack
    run_id = finished_run(stack, monkeypatch)
    judge = FakeJudge()
    monkeypatch.setattr(live_judge, "open_judge", lambda *a, **k: judge)

    def limit(self: Any, state: Any, live_tokens: Any = None) -> Any:
        def guard() -> None:
            raise permission.EvalPermissionError("The token limit (10) was reached.")
        return guard

    monkeypatch.setattr(jobs.EvalJobs, "_guard", limit)
    c = admin(stack)
    store = AdminStore(store_path(ctx.settings.data_dir))
    try:
        n = len(costs.citable_answers(store, run_id)[0])
    finally:
        store.close()
    assert n > 0
    assert c.post(f"/api/evals/{run_id}/citations", json={"judge": {"mode": "saved"}}, headers=H).status_code == 200
    job = wait_job(ctx)
    assert f"{n} of {n} answers were not checked: The token limit (10) was reached." in job["message"]
    assert judge.calls == 0



def test_a_judge_model_chosen_for_the_run_also_grades_ragas(stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """E6: RAGAS graded with the chat model when the run's judge was a named model."""
    from rag.eval import jobs, ragas_eval
    from rag.eval.live_judge import judge_choice

    assert judge_choice({"mode": "model", "model": " grader-x "}) == ("grader-x", False)
    assert judge_choice({"mode": "saved", "model": "ignored"}) == (None, True)
    assert judge_choice({"mode": "chat"}) == (None, False)
    _, ctx = stack
    run_id = finished_run(stack, monkeypatch)
    sent: list[dict[str, Any]] = []

    class Dying(FakeRagasProcess):
        returncode = 0

        def __init__(self, args: dict[str, Any]) -> None:
            sent.append(args)
            self.args, self.stdout = args, iter([])

        def poll(self) -> int:
            return 0

    monkeypatch.setattr(jobs.EvalJobs, "_spawn", lambda self, args: Dying(args))
    monkeypatch.setattr(ragas_eval, "available", lambda: True)
    c = admin(stack)
    body = {"metrics": ["faithfulness"], "judge": {"mode": "model", "model": "grader-x"}}
    assert c.post(f"/api/evals/{run_id}/ragas", json=body, headers=H).status_code == 200
    wait_job(ctx)
    assert sent and judge_choice(sent[0]["judge"]) == ("grader-x", False)


def test_a_judge_that_cannot_start_alongside_a_run_is_named_in_the_runs_message(
        stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """E8: the run's own note replaced the message, so the run looked done and judged."""
    from rag.eval import live_judge

    _, ctx = stack

    def refuse(*_a: Any, **_k: Any) -> Any:
        raise ValueError("no judge model is set up")

    monkeypatch.setattr(live_judge, "open_judge", refuse)
    fake_live(monkeypatch)
    c = admin(stack)
    make_set(c)
    assert start(c, judge={"mode": "saved"}).status_code == 200
    job = wait_job(ctx)
    assert job["status"] == "done"
    assert "The judge could not start: no judge model is set up" in job["message"]
    assert "unjudged" in job["message"]
