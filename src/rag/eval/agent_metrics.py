"""How the assistant worked on each answer of a test run (to-do 9): how many steps (tool calls) it took and which
tools, calls that repeated an earlier one exactly, searches that brought only passages it already had, failed calls,
answers that used every lookup allowed, answers given without looking anything up, whether table questions were
answered with a table tool and cite the spreadsheets they need. Computed from the stored answers: no model, no keys.

Time, tokens, searches and model calls per answer are in the run's summary (results.summarize); cost per answer is
here. Repeats and failed calls need each call's input, kept since 2026-12-13 (`AnswerRecord.steps`); for older runs
they are None ("not recorded"), and everything else is computed from what those runs kept."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from rag.eval.citations import TABLE_FILES, is_table_source
from rag.eval.questions import EvalQuestion
from rag.eval.results import AnswerRecord, percentile

TABLE_TOOLS = ("query_table", "query_tables", "describe_table")


def is_table_question(q: EvalQuestion | None, required: list[str]) -> bool | None:
    """True when the question is about a table (its source names a table file, or its set uses only table files),
    False when it is about documents, None when the set does not say."""
    source = (q.source if q else "").lower()
    if source:
        return any(ext in source for ext in TABLE_FILES)
    if required:
        return all(r.lower().endswith(TABLE_FILES) for r in required)
    return None


def cited_right_files(r: AnswerRecord, q: EvalQuestion | None) -> bool | None:
    """Whether an answer to a table question cites every spreadsheet the question names, by file name (a worksheet
    "book.xlsx#Sales" counts as book.xlsx). None when it does not apply: no table file named, or the question
    expects no answer (a refusal cites nothing)."""
    if q is None or q.kind != "facts" or not q.must_include:
        return None
    wanted = {s.split("#")[0].strip().lower() for s in q.sources() if s.lower().split("#")[0].endswith(TABLE_FILES)}
    if not wanted:
        return None
    cited = {Path(str(p)).name.lower() for s in r.sources if is_table_source(s)
             for p in [s.get("path"), *(s.get("paths") or [])] if p}
    return wanted <= cited


def of_answer(r: AnswerRecord, table: bool | None) -> dict[str, Any]:
    """One answer's numbers. `repeated` and `failed` are None when the run did not keep each call's input."""
    seen: set[str] = set()
    nothing_new = 0
    searches = (r.retrieval or {}).get("searches", [])
    for s in searches:
        got = set(s.get("returned", []))
        if got and got <= seen:  # every passage it returned had come back from an earlier search
            nothing_new += 1
        seen |= got
    steps = r.steps
    keys = [s["key"] for s in steps or [] if s.get("key")]
    stages = (r.trace or {}).get("stages") or {}
    used_table = bool((r.retrieval or {}).get("tables")) or any(s["tool"] in TABLE_TOOLS for s in steps or [])
    return {"steps": r.tool_calls, "tools": dict(Counter(s["tool"] for s in steps)) if steps is not None else None,
            "repeated": len(keys) - len(set(keys)) if steps is not None else None,
            "failed": sum(not s.get("ok", True) for s in steps) if steps is not None else None,
            "searches": len(searches), "nothing_new": nothing_new,
            "lookup_limit": r.lookup_limit or bool(stages.get("out_of_lookups")),
            "looked": r.tool_calls > 0, "table_question": table, "used_table_tool": used_table}


def summarize(records: list[AnswerRecord], questions: dict[str, EvalQuestion],
              required: list[str]) -> dict[str, Any] | None:
    """A run's numbers over the answers that were written (errors and search-only runs are left out)."""
    rows = [(r, of_answer(r, is_table_question(questions.get(r.qid), required))
             | {"right_files": cited_right_files(r, questions.get(r.qid))})
            for r in records if not r.error and r.search is None]
    if not rows:
        return None
    m = [x for _, x in rows]
    steps = sorted(x["steps"] for x in m)
    kept = [x for x in m if x["repeated"] is not None]
    tables = [x for x in m if x["table_question"]]
    filed = [(r, x) for r, x in rows if x["right_files"] is not None]
    priced = [r.cost_usd for r, _ in rows if r.cost_usd is not None]
    tools: Counter[str] = Counter()
    for x in kept:
        tools.update(x["tools"] or {})
    return {
        "answers": len(m),
        "steps": {"median": round(percentile(steps, 0.5), 1), "p95": round(percentile(steps, 0.95), 1),
                  "max": steps[-1]},
        "tools": dict(tools.most_common()) if kept else None,
        "inputs_kept": len(kept),  # answers whose calls were kept one by one (runs since 2026-12-13)
        "repeated": {"answers": sum(x["repeated"] > 0 for x in kept), "calls": sum(x["repeated"] for x in kept),
                     "qids": [r.qid for r, x in rows if x["repeated"]]} if kept else None,
        "failed": {"calls": sum(x["failed"] for x in kept), "qids": [r.qid for r, x in rows if x["failed"]]}
        if kept else None,
        "nothing_new": {"searches": sum(x["nothing_new"] for x in m), "of": sum(x["searches"] for x in m)},
        "lookup_limit": [r.qid for r, x in rows if x["lookup_limit"]],
        "no_lookup": [r.qid for r, x in rows if not x["looked"]],
        "right_tool": {"used": sum(x["used_table_tool"] for x in tables), "of": len(tables),
                       "missed": [r.qid for r, x in rows if x["table_question"] and not x["used_table_tool"]]}
        if tables else None,
        # table answers that cite every spreadsheet their question names (questions that name their files)
        "right_files": {"cited": sum(x["right_files"] for _, x in filed), "of": len(filed),
                        "wrong": [r.qid for r, x in filed if not x["right_files"]]} if filed else None,
        "cost_per_answer": round(sum(priced) / len(priced), 5) if priced else None,
    }
