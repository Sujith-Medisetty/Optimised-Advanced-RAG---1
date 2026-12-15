"""Search-only tests (eval/retrieval.py): the metrics on worked examples, how a search's lists are read, the record one
search makes, and a whole search-only run from the Evals page with a fake search (no Voyage or model call is made)."""

from __future__ import annotations

import math
from typing import Any

import pytest

from rag.api import evals_view
from rag.eval import jobs as jobs_mod
from rag.eval import retrieval
from rag.eval.agent_eval import Answer, LiveSearch, search_record_of
from rag.eval.questions import EvalQuestion
from rag.eval.results import AdminStore
from rag.eval.trace import ChunkView, DocView, Evidence
from test_api import H
from test_eval_admin import admin, make_set, run_body, wait_job


def chunk(cid: str, text: str, page: int) -> ChunkView:
    return ChunkView(cid, text, page, page, 1, 2)


DOC = DocView("d1", "/uploads/f1/policy.pdf", "policy.pdf", (
    chunk("c1", "Refunds are allowed within 45 days of delivery.", 3),
    chunk("c2", "Shipping is free above 50 euros for every order.", 4),
    chunk("c3", "The warranty lasts two years from the purchase date.", 5),
    chunk("c4", "Contact support by email at any time of the day.", 6),
))


# ------------------------------------------------------------------------------------------------ the metrics
def test_one_piece_question_metrics_by_hand() -> None:
    r = retrieval.rank_one((frozenset({"c3"}),), ["c1", "c2", "c3", "c4"])
    assert r["first"] == 3 and r["pieces"] == [3] and r["right_at"] == [3]
    m = retrieval.metrics([r])
    assert (m["hit@1"], m["hit@3"], m["hit@5"]) == (0.0, 1.0, 1.0)
    assert m["mrr"] == pytest.approx(1 / 3)
    assert m["ndcg@10"] == pytest.approx(1 / math.log2(4))  # rank 3; the ideal is rank 1
    assert m["precision@5"] == pytest.approx(1 / 5)
    assert m["recall@5"] == 1.0 and m["not_found"] == 0


def test_two_piece_question_needs_both_for_full_recall() -> None:
    # needs c1 and c4: c1 at rank 2, c4 at rank 7
    ranked = ["x1", "c1", "x2", "x3", "x4", "x5", "c4"]
    r = retrieval.rank_one((frozenset({"c1"}), frozenset({"c4"})), ranked)
    m = retrieval.metrics([r])
    assert m["hit@1"] == 0.0 and m["hit@3"] == 1.0
    assert m["recall@5"] == 0.5 and m["recall@10"] == 1.0
    ideal = 1 + 1 / math.log2(3)
    assert m["ndcg@10"] == pytest.approx((1 / math.log2(3) + 1 / math.log2(8)) / ideal)


def test_a_piece_with_several_passages_counts_once_found() -> None:
    # the quote sits on two passages (it crosses a chunk border): either one finds the piece
    r = retrieval.rank_one((frozenset({"c2", "c3"}),), ["c3", "c2"])
    assert r["pieces"] == [1] and r["right_at"] == [1, 2]


def test_not_found_scores_zero_and_is_counted() -> None:
    m = retrieval.metrics([retrieval.rank_one((frozenset({"c9"}),), ["c1", "c2"]),
                           retrieval.rank_one((frozenset({"c1"}),), ["c1"])])
    assert m["n"] == 2 and m["not_found"] == 1 and m["hit@1"] == 0.5 and m["mrr"] == 0.5


def test_the_reranked_list_is_the_rerank_pool_then_the_rest_of_the_fused_order() -> None:
    debug = {"fused": ["a", "b", "c", "d"], "dense": ["b"], "sparse": ["a"], "returned": ["c", "a"],
             "reranked": [("c", 0.9), ("a", 0.5), ("b", 0.1)]}
    lists = retrieval.lists_of(debug)
    assert lists["reranked"] == ["c", "a", "b", "d"]
    assert lists["returned"] == ["c", "a"] and lists["dense"] == ["b"]
    assert retrieval.lists_of({"fused": ["a", "b"]})["reranked"] == ["a", "b"]  # no reranker: the fused order


def test_the_abstain_sweep_counts_wrong_and_right_refusals() -> None:
    rows = {r["threshold"]: r for r in retrieval.threshold_sweep([0.8, 0.6, 0.25], [0.1, 0.35], steps=(0.3, 0.5))}
    assert rows[0.3] == {"threshold": 0.3, "wrongly_refused": pytest.approx(1 / 3), "rightly_refused": 0.5}
    assert rows[0.5]["rightly_refused"] == 1.0


# ------------------------------------------------------------------------------------------------ one record
def searched(returned: list[str], fused: list[str] | None = None, best: float | None = 0.7) -> Answer:
    fused = fused or returned
    return Answer("", [], {"search": {"lists": {"returned": returned, "reranked": returned, "fused": fused,
                                                "dense": fused, "sparse": list(reversed(fused))}, "best": best},
                           "rerank_tokens": 900, "embed_tokens": 12})


def test_a_question_placed_by_its_quote_passes_when_the_assistant_would_get_it() -> None:
    q = EvalQuestion("q1", "refunds", "How long do I have to return it?", kind="facts", source="policy.pdf",
                     evidence=("allowed within 45 days of delivery",))
    rec = search_record_of(q, 1, searched(["c2", "c1"]), 0.4, [DOC], 40)
    assert rec.verdict == "pass" and rec.answer == "" and rec.cost_usd == 0.0
    assert rec.search is not None and rec.search["method"] == "quote"
    assert rec.search["ranks"]["returned"]["first"] == 2
    assert rec.search["ranks"]["sparse"]["first"] == 1  # the reversed list in the fake
    assert rec.rerank_tokens == 900 and rec.searches == 1

    miss = search_record_of(q, 1, searched(["c2", "c3"]), 0.4, [DOC], 40)
    assert miss.verdict == "fail"


def test_a_question_with_only_a_page_is_placed_by_its_page() -> None:
    q = EvalQuestion("q2", "warranty", "How long is the warranty?", kind="facts", source="policy.pdf", pages=(5,))
    rec = search_record_of(q, 1, searched(["c3"]), 0.1, [DOC], 40)
    assert rec.search is not None and rec.search["method"] == "page" and rec.verdict == "pass"


def test_not_in_the_document_and_unplaceable_questions_are_not_scored() -> None:
    absent = EvalQuestion("n1", "absent", "What is the CEO's salary?", kind="abstain")
    rec = search_record_of(absent, 1, searched(["c4"], best=0.05), 0.1, [DOC], 40)
    assert rec.verdict == "unscored" and rec.search is not None and rec.search["abstain"]
    assert rec.search["best_score"] == 0.05

    loose = EvalQuestion("u1", "x", "Anything?", kind="facts", source="policy.pdf")  # no quote, no page
    assert search_record_of(loose, 1, searched(["c1"]), 0.1, [DOC], 40).verdict == "unscored"


def test_a_failed_search_is_an_error_record() -> None:
    q = EvalQuestion("q1", "g", "q", kind="facts", source="policy.pdf", pages=(3,))
    rec = search_record_of(q, 1, Answer(error="the search failed: busy"), 0.1, [DOC], 40)
    assert rec.verdict == "error" and "busy" in rec.error


# ------------------------------------------------------------------------------------------------ a whole run
QUOTED = {"id": "s1", "group": "refunds", "question": "How long do I have to return it?", "kind": "facts",
          "must_include": [["45"]], "source": "policy.pdf", "evidence": ["allowed within 45 days of delivery"]}
PAGED = {"id": "s2", "group": "warranty", "question": "How long is the warranty?", "kind": "facts",
         "must_include": [["two years"]], "source": "policy.pdf", "pages": [5]}
ABSENT = {"id": "s3", "group": "absent", "question": "What is the CEO's salary?", "kind": "abstain"}


def fake_search(monkeypatch: pytest.MonkeyPatch, seen: dict[str, Any]) -> None:
    order = {"How long do I have to return it?": ["c1", "c2"], "How long is the warranty?": ["c1", "c2", "c4"],
             "What is the CEO's salary?": ["c4"]}

    def opener(*a: Any, **k: Any) -> LiveSearch:
        seen["opened"] = True
        seen["overrides"] = a[2] if len(a) > 2 else k.get("overrides")
        return LiveSearch(
            answer=lambda question: searched(order[question], best=0.05 if "salary" in question else 0.7),
            record=lambda q, rep, ans, s: search_record_of(q, rep, ans, s, [DOC], 40),
            fingerprint={"mode": "search", "model": ""}, rerank_candidates=40, close=lambda: None)

    monkeypatch.setattr(jobs_mod, "open_search", opener)
    monkeypatch.setattr(jobs_mod, "open_live", lambda *a, **k: pytest.fail("a search-only run opened the model"))


def test_a_search_only_run_from_the_page_uses_no_model_and_reports_the_search_numbers(
        stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    c = admin(stack)
    make_set(c, "srch", [QUOTED, PAGED, ABSENT])
    seen: dict[str, Any] = {}
    fake_search(monkeypatch, seen)
    est = c.post("/api/evals/estimate", json=run_body(set_name="srch", mode="search"), headers=H).json()
    assert est["tokens"]["mid"] == 0 and est["search_only"] and est["judge_calls"] == 0

    # a judge or several tries asked for are dropped: there is no answer to judge or to repeat
    r = c.post("/api/evals/start", json=run_body(set_name="srch", mode="search", repeats=3,
                                                  judge={"mode": "saved"}), headers=H)
    assert r.status_code == 200, r.text
    job = wait_job(stack[1])
    assert job["status"] == "done" and seen["opened"] and job["tokens"] == 0

    detail = c.get(f"/api/evals/{job['run_id']}", headers=H).json()
    assert detail["run"]["params"]["mode"] == "search" and detail["run"]["repeats"] == 1
    ret = detail["retrieval"]
    assert ret["scored"] == 2 and ret["abstain"] == 1
    returned = ret["lists"]["returned"]
    assert returned["hit@1"] == 0.5 and returned["mrr"] == pytest.approx((1 + 0) / 2)  # s2's page-5 chunk is absent
    assert [m["qid"] for m in ret["misses"]] == ["s2"]
    assert ret["sweep"] is not None and ret["best_score"]["absent_median"] == 0.05
    verdicts = {a["qid"]: a["verdict"] for a in detail["answers"]}
    assert verdicts == {"s1": "pass", "s2": "fail", "s3": "unscored"}

    listed = next(x for x in c.get("/api/evals", headers=H).json()["runs"] if x["id"] == job["run_id"])
    assert listed["params"]["mode"] == "search" and listed["search"]["hit@1"] == 0.5


def test_an_answers_run_still_opens_the_model_and_has_no_search_summary(stack: Any,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    from test_eval_admin import fake_live

    c = admin(stack)
    make_set(c)
    fake_live(monkeypatch)
    monkeypatch.setattr(jobs_mod, "open_search", lambda *a, **k: pytest.fail("an answers run opened the search"))
    assert c.post("/api/evals/start", json=run_body(), headers=H).status_code == 200
    job = wait_job(stack[1])
    detail = c.get(f"/api/evals/{job['run_id']}", headers=H).json()
    assert detail["retrieval"] is None and detail["run"]["params"]["mode"] == "answers"


def test_a_wrong_mode_is_refused(stack: Any) -> None:
    c = admin(stack)
    make_set(c)
    assert c.post("/api/evals/start", json=run_body(mode="guess"), headers=H).status_code == 422


def test_old_records_without_the_search_field_still_load(tmp_path: Any) -> None:
    store = AdminStore(tmp_path / "r.sqlite")
    run = store.create_run("old", "mine", 1, {})
    store._db.execute("INSERT INTO answers VALUES (?,?,?,?)", (run, "q1", 1, '{"qid": "q1", "group": "g", '
                      '"kind": "facts", "split": "dev", "repeat": 1, "question": "q", "answer": "a"}'))
    store._db.commit()
    assert store.answers(run)[0].search is None
    assert evals_view.run_detail(store, run)["retrieval"] is None  # type: ignore[index]
    store.close()


def test_evidence_none_placement_keeps_its_note() -> None:
    rec = retrieval.search_record(Evidence("none", note="no indexed file matches 'x.pdf'"), {}, None, False)
    assert "ranks" not in rec and rec["note"].startswith("no indexed file")


def test_a_search_run_and_an_answers_run_are_never_compared_as_equals() -> None:
    from rag.eval.results import comparison_warnings

    base = {"set": "s", "status": "done", "label": "x"}
    a = {**base, "fingerprint": {"mode": "search", "search_metrics": 1}}
    b = {**base, "fingerprint": {"model": "m"}}
    cmp: dict[str, Any] = {"n": 40}
    blockers, _, _ = comparison_warnings(a, b, cmp)
    assert any("search only" in x for x in blockers)
    same, _, _ = comparison_warnings(a, {**base, "fingerprint": {"mode": "search", "search_metrics": 1}}, cmp)
    assert not any("search" in x for x in same)


def test_sets_keep_their_creation_time_and_are_listed_newest_first(tmp_path: Any, monkeypatch: pytest.MonkeyPatch
                                                                    ) -> None:
    import sqlite3
    import time as time_mod

    path = tmp_path / "r.sqlite"
    # a store made before sets had a creation time: filled from the audit entry, else from the last change
    old = sqlite3.connect(path)
    old.executescript("CREATE TABLE qsets (name TEXT PRIMARY KEY, version INTEGER NOT NULL, requires TEXT NOT NULL, "
                      "questions TEXT NOT NULL, updated REAL NOT NULL, checked TEXT NOT NULL DEFAULT '{}');"
                      "CREATE TABLE audit (id INTEGER PRIMARY KEY AUTOINCREMENT, at REAL NOT NULL, who TEXT NOT NULL,"
                      " action TEXT NOT NULL, detail TEXT NOT NULL DEFAULT '{}');")
    old.execute("INSERT INTO qsets VALUES ('a', 3, '[]', '[]', 500.0, '{}')")
    old.execute("INSERT INTO qsets VALUES ('b', 1, '[]', '[]', 700.0, '{}')")
    old.execute("INSERT INTO audit (at, who, action, detail) VALUES (100.0, 'x', 'question set created', "
                "'{\"set\": \"a\"}')")
    old.commit()
    old.close()
    store = AdminStore(path)
    assert {s["name"]: s["created"] for s in store.qsets()} == {"a": 100.0, "b": 700.0}

    monkeypatch.setattr(time_mod, "time", lambda: 900.0)
    store.put_qset("c", [], [])
    monkeypatch.setattr(time_mod, "time", lambda: 950.0)
    store.put_qset("a", [], [])  # an edit keeps the creation time
    got = {s["name"]: (s["created"], s["updated"]) for s in store.qsets()}
    assert got["a"] == (100.0, 950.0) and got["c"] == (900.0, 900.0)
    order = [s["name"] for s in evals_view.sets_overview(store, tmp_path) if s["source"] == "custom"]
    assert order == ["c", "b", "a"]
    store.close()


def test_ndcg_never_passes_one_when_a_passage_holds_two_pieces() -> None:
    from rag.eval.retrieval import _ndcg

    assert _ndcg({"pieces": [1, 1]}) == 1.0  # both pieces in the top passage: perfect, not 1.23
    assert _ndcg({"pieces": [1, 2]}) == 1.0
    assert 0 < _ndcg({"pieces": [2, 2]}) < 1
    assert 0 < _ndcg({"pieces": [1, None]}) < 1


def test_two_search_runs_are_compared_by_rank_not_by_time_or_answers() -> None:
    from types import SimpleNamespace

    from rag.eval.retrieval import compare_search, rank_one

    def run(firsts: dict[str, int | None], tokens: int) -> list[Any]:
        out = []
        for q, f in firsts.items():
            rank = rank_one([frozenset({"right"})], [] if f is None else ["x"] * (f - 1) + ["right"])
            out.append(SimpleNamespace(qid=q, repeat=1, question=f"question {q}", group="g", rerank_tokens=tokens,
                                       search={"ranks": {name: rank for name in
                                                         ("returned", "reranked", "fused", "dense", "sparse")}}))
        return out

    same = compare_search(run({"a": 1, "b": 2}, 10), run({"a": 1, "b": 2}, 8))
    assert same is not None and same["verdict"]["kind"] == "inconclusive" and "No question moved" in same["verdict"]["why"]
    assert same["rerank_tokens"] == [20, 16]
    one = compare_search(run({"a": 1, "b": 3, "c": 1}, 1), run({"a": 1, "b": 1, "c": 1}, 1))
    assert one is not None and one["better"] == 1 and one["worse"] == 0 and one["verdict"]["kind"] == "inconclusive"
    assert one["moved"] == [{"qid": "b", "question": "question b", "group": "g", "before": 3, "after": 1,
                             "better": True}]
    assert one["lists"]["returned"]["hit@1"] == [2 / 3, 1.0]
    qs = {f"q{i}": 4 for i in range(8)}
    up = compare_search(run(qs, 1), run({q: 1 for q in qs}, 1))
    assert up is not None and up["verdict"]["kind"] == "keep" and up["p"] < 0.05
    down = compare_search(run({q: 1 for q in qs}, 1), run({q: None for q in qs}, 1))
    assert down is not None and down["verdict"]["kind"] == "reject" and down["lists"]["returned"]["not_found"] == [0, 8]
    assert compare_search([], run(qs, 1)) is None, "not two search-only runs"


def test_search_records_keep_the_rerankers_scores_in_pool_order() -> None:
    debug = {"returned": ["b"], "fused": ["a", "b", "c"], "reranked": [("b", 0.912345), ("a", 0.3)]}
    assert retrieval.scores_of(debug) == [0.9123, 0.3], "rounded, in the reranked list's order"
    assert retrieval.lists_of(debug)["reranked"][:2] == ["b", "a"], "the scores line up with this list"
    assert retrieval.scores_of({"fused": ["a"]}) == [], "no reranker: no scores"
    rec = retrieval.search_record(Evidence("quote", groups=(frozenset({"b"}),)), retrieval.lists_of(debug), 0.9123,
                                  False, retrieval.scores_of(debug))
    assert rec["scores"] == [0.9123, 0.3] and rec["ranks"]["reranked"]["first"] == 1
    assert "scores" not in retrieval.search_record(Evidence("none"), {}, None, False), "nothing kept when none"
