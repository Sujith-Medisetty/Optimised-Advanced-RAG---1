"""How the assistant worked on each answer (eval/agent_metrics.py, to-do 9): computed from stored answers only."""

from __future__ import annotations

from typing import Any

from rag.api.agent import ToolCall, call_input
from rag.eval import agent_eval
from rag.eval.agent_metrics import is_table_question, of_answer, summarize
from rag.eval.questions import EvalQuestion
from rag.eval.results import AnswerRecord


def rec(qid: str, tool_calls: int = 2, steps: list[dict[str, Any]] | None = None, searches: list[list[str]] | None = None,
        **kw: Any) -> AnswerRecord:
    retrieval = {"searches": [{"candidates": s, "returned": s} for s in searches or []], "read": [], "tables": []}
    return AnswerRecord(qid=qid, group="g", kind="judge", split="", repeat=1, question="q", answer="a", verdict="pass",
                        tool_calls=tool_calls, steps=steps, retrieval=retrieval, **kw)


def step(tool: str, key: str, ok: bool = True) -> dict[str, Any]:
    return {"tool": tool, "args": "{}", "key": key, "ok": ok}


def test_two_calls_asking_exactly_the_same_share_one_fingerprint() -> None:
    a = call_input(ToolCall("1", "search_docs", {"query": "refund window", "top_k": 8}))
    b = call_input(ToolCall("2", "search_docs", {"top_k": 8, "query": "refund window"}))  # same input, other order
    c = call_input(ToolCall("3", "search_docs", {"query": "refund window for digital goods", "top_k": 8}))
    d = call_input(ToolCall("4", "read_section", {"query": "refund window", "top_k": 8}))  # same input, other tool
    assert a[1] == b[1] and len({a[1], c[1], d[1]}) == 3
    assert a[0] == '{"query": "refund window", "top_k": 8}'
    long_sql = "SELECT " + "x, " * 200
    shown, _, whole = call_input(ToolCall("5", "query_table", {"sql": long_sql}))
    assert len(shown) == 160 and long_sql in whole, "a long query is kept whole beside its short form"
    assert a[2] == "", "a short input is not kept twice"


def test_repeats_failed_calls_and_searches_that_brought_nothing_new() -> None:
    r = rec("q1", tool_calls=4, steps=[step("search_docs", "k1"), step("search_docs", "k1"),
                                       step("query_table", "k2", ok=False), step("search_docs", "k3")],
            searches=[["a", "b"], ["a", "b"], ["b", "c"]])
    m = of_answer(r, None)
    assert (m["repeated"], m["failed"], m["nothing_new"], m["searches"]) == (1, 1, 1, 3)
    assert m["tools"] == {"search_docs": 3, "query_table": 1} and m["used_table_tool"]


def test_a_run_made_before_inputs_were_kept_says_not_recorded_instead_of_zero() -> None:
    m = of_answer(rec("q1", steps=None, searches=[["a"]]), None)
    assert m["repeated"] is None and m["failed"] is None and m["tools"] is None and m["nothing_new"] == 0
    s = summarize([rec("q1", steps=None)], {}, [])
    assert s is not None and s["repeated"] is None and s["failed"] is None and s["inputs_kept"] == 0


def test_table_questions_are_known_from_their_source_or_a_set_of_only_tables() -> None:
    q = EvalQuestion(id="q", group="g", question="?", source="orders.csv")
    assert is_table_question(q, []) is True
    assert is_table_question(EvalQuestion(id="q", group="g", question="?", source="budget.pdf"), ["orders.csv"]) is False
    assert is_table_question(EvalQuestion(id="q", group="g", question="?"), ["orders.csv", "fx.xlsx"]) is True
    assert is_table_question(EvalQuestion(id="q", group="g", question="?"), ["orders.csv", "budget.pdf"]) is False
    assert is_table_question(None, []) is None


def test_a_table_answer_must_cite_every_spreadsheet_its_question_names() -> None:
    from rag.eval.agent_metrics import cited_right_files

    q = EvalQuestion(id="q", group="g", question="?", source="orders.csv | fx_rates.csv", must_include=(("42",),))
    up = "data/uploads/u1/"
    both = [{"kind": "table", "path": up + "orders.csv"}, {"kind": "table", "path": "", "paths": [up + "fx_rates.csv"]}]
    assert cited_right_files(rec("q", sources=both), q) is True
    assert cited_right_files(rec("q", sources=both[:1]), q) is False  # the rate table is missing
    assert cited_right_files(rec("q", sources=[{"kind": "doc", "path": up + "orders.csv"}]), q) is False
    old = [{"path": up + "orders.csv"}, {"path": up + "fx_rates.csv"}]  # stored before sources kept their kind
    assert cited_right_files(rec("q", sources=old), q) is True
    sheet = EvalQuestion(id="s", group="g", question="?", source="report.xlsx#Sales", must_include=(("1",),))
    assert cited_right_files(rec("s", sources=[{"kind": "table", "path": up + "report.xlsx"}]), sheet) is True
    refuse = EvalQuestion(id="r", group="g", question="?", source="orders.csv", kind="abstain")
    assert cited_right_files(rec("r"), refuse) is None  # a refusal cites nothing: not counted
    assert cited_right_files(rec("d"), EvalQuestion(id="d", group="g", question="?", source="a.pdf",
                                                    must_include=(("1",),))) is None
    out = summarize([rec("q", sources=both), rec("x", sources=both[:1])],
                    {"q": q, "x": EvalQuestion(id="x", group="g", question="?", source="orders.csv | fx_rates.csv",
                                               must_include=(("42",),))}, [])
    assert out and out["right_files"] == {"cited": 1, "of": 2, "wrong": ["x"]}


def test_the_run_summary_lists_what_to_look_at() -> None:
    records = [
        rec("t1", steps=[step("search_docs", "a"), step("query_table", "b")]),
        rec("t2", steps=[step("search_docs", "a"), step("search_docs", "a")], cost_usd=0.02),
        rec("t3", tool_calls=0, steps=[], cost_usd=0.04),
        rec("t4", tool_calls=12, steps=[step("search_docs", str(i)) for i in range(12)], lookup_limit=True),
        rec("t5", error="the model failed"),  # an answer that was never written is left out
    ]
    s = summarize(records, {}, ["orders.csv"])
    assert s is not None and s["answers"] == 4
    assert s["steps"] == {"median": 2.0, "p95": 10.5, "max": 12}
    assert s["repeated"] == {"answers": 1, "calls": 1, "qids": ["t2"]}
    assert s["no_lookup"] == ["t3"] and s["lookup_limit"] == ["t4"]
    assert s["right_tool"] == {"used": 1, "of": 4, "missed": ["t2", "t3", "t4"]}
    assert s["cost_per_answer"] == 0.03 and s["tools"] == {"search_docs": 15, "query_table": 1}


def test_an_old_run_that_ran_out_of_lookups_is_found_from_its_trace() -> None:
    old = rec("q1", steps=None, trace={"stages": {"out_of_lookups": True}})
    assert summarize([old], {}, [])["lookup_limit"] == ["q1"]  # type: ignore[index]


def test_a_test_answer_keeps_each_tool_call_in_order() -> None:
    usage = {"timeline": [{"kind": "model", "ms": 10},
                          {"kind": "tool", "name": "search_docs", "ms": 5, "ok": True, "args": '{"query": "x"}',
                           "key": "k1"},
                          {"kind": "tool", "name": "query_table", "ms": 5, "ok": False, "args": "{}", "key": "k2",
                           "input": '{"sql": "SELECT month FROM t"}', "error": "column month not found"}],
             "lookup_limit_reached": True}
    r = agent_eval.record_of(EvalQuestion(id="q", group="g", question="?"), 1, agent_eval.Answer("x", usage=usage), 1.0, 40)
    assert r.steps == [{"tool": "search_docs", "args": '{"query": "x"}', "key": "k1", "ok": True, "ms": 5},
                       {"tool": "query_table", "args": "{}", "key": "k2", "ok": False, "ms": 5,
                        "input": '{"sql": "SELECT month FROM t"}', "error": "column month not found"}]
    assert r.lookup_limit is True
