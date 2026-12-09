"""Answers that need more than one document, fair rubrics, and "not in the document" questions checked against
every file: what the first mixed-set run (ABCD, 2026-12-08) showed was missing."""

from __future__ import annotations

import json
from typing import Any

from rag.eval.draft import Job, Library, Options, Piece, Unit, _partners, finalize, process
from rag.eval.judge import SYSTEM, decide
from rag.eval.questions import parse_question, question_dict
from rag.eval.scoring import page_exact, page_matches
from rag.eval.trace import ChunkView, DocView, locate

BUDGET = DocView("b", "/u/budget-2026.pdf", "Budget 2026", (
    ChunkView("b1", "Budget 2026 proposes $18.5 billion over 10 years for on-reserve infrastructure.", 57, 57, 0, 1),
    ChunkView("b2", "The Women's Program receives $8 million over four years.", 60, 60, 1, 2),
))
CLIMATE = DocView("c", "/u/ipcc-spm.pdf", "IPCC SPM", (
    ChunkView("c1", "Vulnerabilities are reduced by policies that address context specific inequities.", 38, 38, 0, 1),
))


def q(**kw: Any) -> Any:
    base: dict[str, Any] = {"id": "m", "question": "?", "kind": "facts", "must_include": [["8 million"]]}
    return parse_question({**base, **kw})


# ------------------------------------------------------------------------------------- the question format
def test_a_question_may_name_several_files_with_pages_in_each() -> None:
    x = q(source="budget-2026.pdf | ipcc-spm.pdf",
          page_refs=[{"source": "budget-2026.pdf", "pages": [60]}, {"source": "ipcc-spm.pdf", "pages": [38]}])
    assert x.sources() == ["budget-2026.pdf", "ipcc-spm.pdf"] and x.has_pages()
    assert parse_question(question_dict(x)) == x  # saved and read back unchanged


def test_citations_must_reach_a_right_page_in_every_file() -> None:
    x = q(source="budget-2026.pdf | ipcc-spm.pdf",
          page_refs=[{"source": "budget-2026.pdf", "pages": [60]}, {"source": "ipcc-spm.pdf", "pages": [38]}])
    both = [{"path": "/u/budget-2026.pdf", "page_start": 60, "page_end": 60},
            {"path": "/u/ipcc-spm.pdf", "page_start": 38, "page_end": 38}]
    assert page_matches(x, both) is True and page_exact(x, both) is True
    assert page_matches(x, both[:1]) is False  # the climate half is not cited
    wrong_file = [{"path": "/u/budget-2026.pdf", "page_start": 38, "page_end": 38}, both[0]]
    assert page_matches(x, wrong_file) is False  # page 38 of the budget is not page 38 of the IPCC report


# -------------------------------------------------------------------------------------------- the trace
def test_a_quote_from_a_file_the_question_does_not_name_is_found_not_called_a_parse_loss() -> None:
    x = q(source="ipcc-spm.pdf", evidence=["policies that address context specific inequities",
                                           "The Women's Program receives $8 million over four years"])
    ev = locate(x, [BUDGET, CLIMATE])
    assert ev.parsed is True and ev.groups == (frozenset({"c1"}), frozenset({"b2"}))
    assert ev.files[1] == frozenset({"/u/budget-2026.pdf"})


def test_a_question_naming_several_files_is_traced_in_each() -> None:
    x = q(source="budget-2026.pdf | ipcc-spm.pdf",
          page_refs=[{"source": "budget-2026.pdf", "pages": [60]}, {"source": "ipcc-spm.pdf", "pages": [38]}])
    ev = locate(x, [BUDGET, CLIMATE])
    assert ev.method == "page" and ev.groups == (frozenset({"b2"}), frozenset({"c1"}))


# ------------------------------------------------------------------------------------------------ drafting
def unit(file: str, text: str, page: int, label: str) -> Unit:
    return Unit(file, label, [Piece(text, page, page, label)])


def test_two_part_questions_join_related_passages_not_whatever_sits_halfway() -> None:
    units = [unit("budget.pdf", "Indigenous water infrastructure funding for First Nations communities", 1, "A"),
             unit("budget.pdf", "Defence procurement and ammunition supply chains", 2, "B"),
             unit("budget.pdf", "Tax measures for small business owners and payroll", 3, "C"),
             unit("ipcc.pdf", "Water security and infrastructure for Indigenous communities under warming", 4, "D"),
             unit("ipcc.pdf", "Ocean acidification and coral reef ecosystems", 5, "E")]
    partners = _partners(units)
    assert partners[0] == 3 and partners[3] == 0  # water + Indigenous, across the two documents


def test_a_drafted_answer_from_two_documents_names_both_with_their_pages() -> None:
    job = Job("judge", 1, [unit("budget.pdf", "The Women's Program receives $8 million over four years.", 60, "A"),
                           unit("ipcc.pdf", "Policies address context specific inequities such as gender.", 38, "B")])
    raw = {"question": "How do both address gender inequity?", "expected": "...",
           "rubric": ["$8 million for the Women's Program", "policies address inequities"], "mistakes": [],
           "evidence": ["Women's Program receives $8 million", "address context specific inequities"]}
    out = finalize(raw, "judge", job, "d1", Options())
    assert out is not None and out["source"] == "budget.pdf | ipcc.pdf" and out["pages"] == []
    assert out["page_refs"] == [{"source": "budget.pdf", "pages": [60]}, {"source": "ipcc.pdf", "pages": [38]}]


def test_a_long_drafted_rubric_passes_at_all_points_but_one_with_no_mistake_made() -> None:
    job = Job("judge", 1, [unit("budget.pdf", "The fund gets $51 billion over 10 years and $3 billion per year.", 41,
                                "A")])
    raw = {"question": "How do the two streams compare?", "expected": "...",
           "rubric": ["5.1 billion a year", "2.1 billion less", "8.1 billion a year", "81 billion in total"],
           "mistakes": ["treats 51 billion as annual"], "evidence": "$51 billion over 10 years"}
    out = finalize(raw, "judge", job, "d2", Options())
    assert out is not None and out["needed"] == 3
    x = parse_question(out)
    assert decide(x, [True, True, False, True], [False]) == "pass"
    assert decide(x, [True, True, False, True], [True]) == "fail"  # a listed mistake still fails it
    assert decide(x, [True, False, False, True], [False]) == "fail"


def test_the_drafter_and_the_judge_are_told_that_sensible_rounding_is_the_same_value() -> None:
    assert "rounded sensibly" in SYSTEM and "18.2733" in SYSTEM


def test_a_not_in_the_document_question_is_dropped_when_another_file_answers_it() -> None:
    lab = Unit("results.pdf", "Screening", [Piece("A1c screening ranges: below 5.7 percent is normal.", 3, 3, "S")])
    other = Unit("results.pdf", "Values", [Piece("Hemoglobin A1c result 5.4 percent, final.", 3, 3, "V")])
    job = Job("abstain", 1, [lab])
    seen: dict[str, str] = {}

    def model(system: str, prompt: str) -> str:
        if "NOT STATED" in system:
            seen["check"] = prompt
            answer = "5.4 percent" if "result 5.4" in prompt else "NOT STATED"
            return json.dumps([{"n": 1, "answer": answer}])
        return json.dumps([{"question": "What hemoglobin A1c percentage was reported?",
                            "expected": "The text does not say.", "evidence": ""}])

    res = process(model, job, Options(check=True), [], lambda: None, Library.of([lab, other]))
    assert res.drafted == [] and res.dropped["a 'not in the document' question the files do answer"] == 1
    assert "result 5.4" in seen["check"]  # the check read the other passage of the file
    kept = process(model, job, Options(check=True), [], lambda: None, Library.of([lab]))
    assert len(kept.drafted) == 1  # nothing in the files answers it: kept


# ------------------------------------------------------------------------------------- reaching the count asked
def test_drafts_the_checks_leave_out_are_replaced_until_the_count_asked_is_reached() -> None:
    from rag.eval.draft import build_units, draft_set
    from test_draft import doc, writer

    checks = {"n": 0}

    def strict_first(system: str, prompt: str) -> str:
        if "NOT STATED" in system:
            checks["n"] += 1
            if checks["n"] <= 2:  # the first two batches all fail their answer-back check
                count = len(prompt.split("Questions:\n")[1].splitlines())
                return json.dumps([{"n": n, "answer": "something else"} for n in range(1, count + 1)])
        return writer(system, prompt)

    grown: list[int] = []
    res = draft_set(strict_first, build_units(doc(8)), Options(n=12, kinds=("facts",), complexity="easy"), [],
                    workers=1, more_calls=grown.append)
    assert len(res.drafted) == res.asked == 12
    assert res.dropped["answer key did not survive the answer-back check"] >= 1 and grown
    assert any("later rounds" in n for n in res.notes)
    assert len({q["id"] for q in res.drafted}) == 12  # ids stay unique across rounds


def test_topping_up_stops_when_the_model_fails() -> None:
    from rag.eval.draft import build_units, draft_set
    from test_draft import doc

    def broken(system: str, prompt: str) -> str:
        raise RuntimeError("provider down")

    calls: list[int] = []
    res = draft_set(broken, build_units(doc(4)), Options(n=6, kinds=("facts",)), [], workers=1, more_calls=calls.append)
    assert res.drafted == [] and calls == []  # no extra rounds against a provider that is down
