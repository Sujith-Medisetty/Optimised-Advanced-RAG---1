"""The evidence trace: where a question's evidence is in the index, how far each answer got with it, and where the
wrong answers were lost (parse, no search, retrieval, ranking, the answer itself, or the citation)."""

from __future__ import annotations

from typing import Any

from rag.api.agent import Agent, AgentConfig, Refs, ToolCall
from rag.eval.agent_eval import Answer, record_of, recording_tools
from rag.eval.draft import finalize
from rag.eval.questions import parse_question, question_dict
from rag.eval.trace import (
    ChunkView,
    DocView,
    Evidence,
    Retrieval,
    chunks_in_lines,
    docs_from_manifest,
    locate,
    scorecard,
    trace,
)
from rag.tools import Tools
from test_api import POLICY, Scripted, as_user, calls, says, upload

DOC = DocView("d1", "/data/uploads/company/u1/refunds-2026.md", "Refunds", (
    ChunkView("c1", "# Refunds\n\nPhysical goods can be returned within **45 days** of delivery.", 1, 1, 0, 3),
    ChunkView("c2", "Digital goods are refundable within 14 days. Gift cards", 2, 2, 3, 5),
    ChunkView("c3", "are never refundable, whatever the reason.", 2, 3, 5, 7),
))
OTHER = DocView("d2", "/data/uploads/company/u2/salaries.md", "Salaries", (ChunkView("s1", "Bands.", 1, 1, 0, 1),))


def q(**kw: Any) -> Any:
    base: dict[str, Any] = {"id": "x", "question": "?", "kind": "facts", "must_include": [["45"]],
                            "source": "refunds-2026"}
    return parse_question({**base, **kw})


# --------------------------------------------------------------------------------------------- locating
def test_a_quote_is_found_in_its_chunk_ignoring_formatting() -> None:
    ev = locate(q(evidence="returned within 45 days of delivery"), [DOC, OTHER])
    assert (ev.method, ev.parsed, ev.intact) == ("quote", True, True)
    assert ev.groups == (frozenset({"c1"}),)


def test_a_quote_split_across_two_chunks_is_parsed_but_not_intact() -> None:
    ev = locate(q(evidence="Gift cards are never refundable, whatever the reason"), [DOC])
    assert (ev.parsed, ev.intact) == (True, False)
    assert ev.groups == (frozenset({"c2", "c3"}),)


def test_a_quote_the_parse_lost_is_reported_as_not_parsed() -> None:
    ev = locate(q(evidence="Refunds are paid within 30 days to the original card"), [DOC])
    assert (ev.parsed, ev.intact) == (False, False)


def test_without_quotes_the_pages_of_the_source_file_are_the_evidence() -> None:
    ev = locate(q(pages=[2]), [DOC, OTHER])
    assert ev.method == "page" and ev.groups == (frozenset({"c2", "c3"}),)
    assert ev.parsed is None and ev.intact is None  # the page method cannot check parsing or chunking


def test_questions_that_cannot_be_traced_say_why() -> None:
    assert locate(q(kind="abstain", must_include=[]), [DOC]).method == "none"
    assert "no indexed file" in locate(q(source="missing-file", pages=[1]), [DOC]).note
    assert locate(q(source=""), [DOC]).method == "none"  # no quote and no page
    assert locate(q(evidence="too short"), [DOC]).method == "none"  # a tiny quote would match anything


# ------------------------------------------------------------------------------------------- one answer
EV = Evidence("quote", (frozenset({"c1"}),), True, True)


def got(candidates: list[str] | None = None, returned: list[str] | None = None,
        read: list[str] | None = None) -> Retrieval:
    searches = [] if candidates is None else [{"candidates": candidates, "returned": returned or []}]
    return Retrieval(searches, read or [])


def test_a_wrong_answer_is_lost_at_the_first_stage_it_failed() -> None:
    assert trace(EV, got([], []), "fail", None)["lost_at"] == "retrieve"
    assert trace(EV, got(["c9", "c1"], ["c9"]), "fail", None)["lost_at"] == "rank"
    assert trace(EV, got(["c1"], ["c1"]), "fail", None)["lost_at"] == "answer"
    assert trace(EV, got(), "fail", None)["lost_at"] == "no_search"
    lost = Evidence("quote", (frozenset(),), False, False)
    assert trace(lost, got(["c1"], ["c1"]), "fail", None)["lost_at"] == "parse"


def test_reading_the_passage_counts_as_being_given_it() -> None:
    t = trace(EV, got(["c9"], ["c9"], read=["c1"]), "fail", None)
    assert t["stages"]["given"] is True and t["lost_at"] == "answer"


def test_a_right_answer_with_a_wrong_page_is_a_citation_loss_and_a_right_one_is_no_loss() -> None:
    assert trace(EV, got(["c1"], ["c1"]), "pass", False)["lost_at"] == "citation"
    t = trace(EV, got(["c1"], ["c1"]), "pass", True)
    assert t["lost_at"] == "" and t["stages"]["found"] and t["stages"]["given"] and t["stages"]["cited"]


def test_every_quote_of_a_two_part_question_must_be_reached() -> None:
    two = Evidence("quote", (frozenset({"c1"}), frozenset({"c2"})), True, True)
    assert trace(two, got(["c1", "c2"], ["c1"]), "fail", None)["lost_at"] == "rank"
    assert trace(two, got(["c1", "c2"], ["c1", "c2"]), "fail", None)["lost_at"] == "answer"


# ------------------------------------------------------------------------------------------- a whole run
class Rec:
    def __init__(self, qid: str, verdict: str, t: dict[str, Any] | None, page_ok: bool | None = None) -> None:
        self.qid, self.verdict, self.trace, self.page_ok = qid, verdict, t, page_ok


def test_the_scorecard_counts_stages_and_names_the_questions_behind_each_loss() -> None:
    recs = [Rec("a", "pass", trace(EV, got(["c1"], ["c1"]), "pass", True), True),
            Rec("b", "fail", trace(EV, got(["c1"], []), "fail", None)),
            Rec("b", "fail", trace(EV, got(["c1"], []), "fail", None)),  # a repeat: the question is named once
            Rec("c", "fail", trace(EV, got([], []), "fail", None)),
            Rec("d", "pass", {"method": "none", "note": "abstain"}),  # not traced
            Rec("e", "error", None)]
    card = scorecard(recs)
    assert card is not None and card["traced"] == 4 and card["wrong"] == 3
    assert card["stages"]["found"] == {"passed": 3, "of": 4}
    assert card["stages"]["given"] == {"passed": 1, "of": 4}
    assert card["stages"]["cited"] == {"passed": 1, "of": 1}  # only answers with a page check count
    losses = {x["stage"]: (x["count"], x["questions"]) for x in card["losses"]}
    assert losses == {"retrieve": (1, ["c"]), "rank": (2, ["b"])}


def test_runs_made_before_traces_have_no_scorecard() -> None:
    assert scorecard([Rec("a", "pass", None)]) is None


# ------------------------------------------------------------------------------------- questions and drafts
def test_evidence_quotes_survive_saving_a_question() -> None:
    one = q(evidence="returned within 45 days of delivery")
    assert one.evidence == ("returned within 45 days of delivery",)
    assert parse_question(question_dict(one)).evidence == one.evidence
    assert q(evidence=["a quote here", " ", ""]).evidence == ("a quote here",)
    assert "evidence" not in question_dict(q())  # no empty field on questions that have none


def test_a_drafted_question_keeps_the_quote_its_grounding_check_verified(monkeypatch: Any) -> None:
    import rag.eval.draft as draft_mod

    class Job:
        units = ()

    class Opts:
        complexity, check = "mixed", True

    raw = {"question": "How long for physical goods?", "expected": "45 days", "must_include": [["45 days"]],
           "evidence": "returned within 45 days of delivery"}
    monkeypatch.setattr(draft_mod, "_pages", lambda raw, job: ("refunds-2026.md", [1]))
    out = finalize(raw, "facts", Job(), "d-1", Opts())  # type: ignore[arg-type]
    assert out is not None and out["evidence"] == ["returned within 45 days of delivery"]


def test_lines_a_read_showed_map_to_the_chunks_that_hold_them() -> None:
    assert chunks_in_lines(DOC, 1, 3) == ["c1"]  # c1 holds 0-based lines 0..2 = 1-based 1..3
    assert chunks_in_lines(DOC, 4, 6) == ["c2", "c3"]


# ------------------------------------------------------------------------------------ with the real agent
def answer_with(stack: Any, steps: list[Any]) -> tuple[Answer, Any]:
    _, ctx = stack
    alice = as_user(stack, "alice")
    upload(alice, ctx, "refunds-2026.md", POLICY)
    got_ = Retrieval()
    tools = recording_tools(Tools)(ctx.rag, (), viewer=alice.get("/api/me").json()["user"]["id"], got=got_)
    out = list(Agent(Scripted(steps), AgentConfig()).run("How long to return physical goods?", [], tools, Refs()))
    final = next(e for e in out if e["type"] == "final")
    return Answer(final["text"], list(final["sources"]), final["usage"], "", got_), ctx


def test_a_real_search_is_recorded_and_the_trace_follows_the_quote_to_the_answer(stack: Any) -> None:
    ans, ctx = answer_with(stack, [calls(ToolCall("t1", "search_docs", {"query": "return physical goods days"})),
                                   says("Physical goods: 45 days [1].")])
    assert ans.retrieval is not None and len(ans.retrieval.searches) == 1
    assert ans.retrieval.searches[0]["returned"]  # the passages the model was given
    docs = docs_from_manifest(ctx.rag.manifest)
    question = q(evidence="returned within 45 days of delivery", pages=[])
    rec = record_of(question, 1, ans, 1.0, 40, lambda x: locate(x, docs))
    assert rec.verdict == "pass" and rec.retrieval == ans.retrieval.to_json()
    assert rec.trace is not None and rec.trace["method"] == "quote" and rec.trace["lost_at"] == ""
    assert rec.trace["stages"]["found"] and rec.trace["stages"]["given"]


def test_an_answer_made_without_searching_is_lost_at_no_search(stack: Any) -> None:
    ans, ctx = answer_with(stack, [says("About 30 days, I think.")])
    docs = docs_from_manifest(ctx.rag.manifest)
    rec = record_of(q(evidence="returned within 45 days of delivery"), 1, ans, 1.0, 40, lambda x: locate(x, docs))
    assert rec.verdict == "fail" and rec.trace is not None and rec.trace["lost_at"] == "no_search"


def test_a_failing_trace_never_costs_the_answer() -> None:
    def broken(_: Any) -> Evidence:
        raise RuntimeError("index unavailable")
    rec = record_of(q(), 1, Answer("45 days", [], {}, "", Retrieval()), 1.0, 40, broken)
    assert rec.verdict == "pass" and rec.trace == {"method": "none", "note": "the trace failed (RuntimeError)"}


def test_a_judges_later_verdict_decides_where_an_explanation_was_lost() -> None:
    stored = trace(EV, got(["c1"], ["c1"]), "unscored", None)  # an explanation: unscored until a judge looks
    assert stored["lost_at"] == ""

    card = scorecard([Rec("j", "fail", stored)])
    assert card is not None and card["losses"][0]["stage"] == "answer"
    assert card["stages"]["correct"] == {"passed": 0, "of": 1}


# ------------------------------------------------------------------------------- the report and the run page
def stored_run(tmp_path: Any, traced: bool = True) -> tuple[Any, str]:
    from rag.api.evals_view import open_store
    from rag.eval.results import AnswerRecord
    store = open_store(tmp_path)
    rid = store.create_run("trace test", "no-such-set", 1, {})
    store.add(rid, AnswerRecord("a", "lookup", "facts", "dev", 1, "?", "45 days", verdict="pass", page_ok=True,
                                trace=trace(EV, got(["c1"], ["c1"]), "pass", True) if traced else None))
    store.add(rid, AnswerRecord("b", "lookup", "facts", "dev", 1, "?", "30 days", verdict="fail",
                                trace=trace(EV, got(["c1"], []), "fail", None) if traced else None))
    store.finish(rid, "done", "")
    return store, rid


def test_the_run_page_gets_the_scorecard_and_each_answer_where_it_was_lost(tmp_path: Any) -> None:
    from rag.api.evals_view import run_detail
    store, rid = stored_run(tmp_path)
    d = run_detail(store, rid)
    assert d is not None and d["evidence"]["losses"] == [
        {"stage": "rank", "label": "Found, but not in the passages given (ranking)", "count": 1, "questions": ["b"]}]
    assert {a["qid"]: a["lost_at"] for a in d["answers"]} == {"a": "", "b": "rank"}


def test_the_text_report_shows_the_trace_or_says_why_it_has_none(tmp_path: Any) -> None:
    from rag.eval.report import format_summary
    store, rid = stored_run(tmp_path)
    text = format_summary(store.run(rid), store.answers(rid))
    assert "evidence trace: 2 answers traced" in text and "given to the assistant" in text
    assert "Found, but not in the passages given (ranking)" in text and "(b)" in text
    old, old_rid = stored_run(tmp_path / "old", traced=False)
    assert "made before answers recorded" in format_summary(old.run(old_rid), old.answers(old_rid))


def test_editing_a_question_keeps_its_quotes_and_expected_pages(tmp_path: Any) -> None:
    from rag.api.evals_view import open_store, save_question
    store = open_store(tmp_path)
    store.put_qset("mine", ["refunds-2026.md"], [])
    first = save_question(store, "mine", {"id": "r1", "question": "How long?", "must_include": [["45"]],
                                          "source": "refunds-2026", "pages": [1],
                                          "evidence": ["returned within 45 days of delivery"]})
    # the page sends back the fields it does not show, with the edited ones
    edited = save_question(store, "mine", {**first, "question": "How many days for physical goods?"})
    assert edited["pages"] == [1] and edited["evidence"] == ["returned within 45 days of delivery"]


# ------------------------------------------------------------------------- answers built from several places
def test_a_summary_from_several_places_says_how_many_pieces_got_how_far_and_which_were_missed() -> None:
    quotes = ["returned within 45 days of delivery", "Digital goods are refundable within 14 days",
              "never refundable, whatever the reason"]
    ev = locate(q(evidence=quotes), [DOC])
    assert ev.groups == (frozenset({"c1"}), frozenset({"c2"}), frozenset({"c3"}))
    t = trace(ev, got(["c1", "c2", "c3"], ["c1", "c2"]), "fail", None)
    assert t["lost_at"] == "rank"
    assert t["pieces"] == {"total": 3, "found": 3, "given": 2, "not_given": ["never refundable, whatever the reason"]}
    # pieces gathered over several lookups all count
    two = Retrieval([{"candidates": ["c1"], "returned": ["c1"]}, {"candidates": ["c2"], "returned": ["c2"]}], ["c3"])
    assert trace(ev, two, "pass", None)["pieces"]["given"] == 3
    assert "pieces" not in trace(EV, got(["c1"], ["c1"]), "pass", None)  # one quote: nothing extra to say


# ------------------------------------------------------------------------------- checking quotes on save
def test_saving_a_question_refuses_a_quote_that_is_not_in_the_document_word_for_word(tmp_path: Any) -> None:
    import pytest

    from rag.api.evals_view import open_store, save_question
    store = open_store(tmp_path)
    store.put_qset("mine", ["refunds-2026.md"], [])
    base = {"id": "r1", "question": "How long?", "must_include": [["45"]]}
    # formatting differences are fine: case, spaces, markdown
    ok = save_question(store, "mine", {**base, "evidence": ["PHYSICAL goods can be returned   within 45 days"]},
                       docs=[DOC, OTHER])
    assert ok["evidence"]
    with pytest.raises(ValueError, match="not in the document word for word"):  # a summary, not a copy
        save_question(store, "mine", {**base, "evidence": ["physical items may be sent back for 45 days"]},
                      docs=[DOC, OTHER])
    with pytest.raises(ValueError, match="under 12 characters"):
        save_question(store, "mine", {**base, "evidence": ["45 days"]}, docs=[DOC])
    pay = DocView("d3", "/data/uploads/company/u2/salaries.md", "Salaries",
                  (ChunkView("p1", "Senior engineers earn between 70,000 and 92,000 EUR.", 1, 1, 0, 1),))
    with pytest.raises(ValueError):  # only the set's own documents count
        save_question(store, "mine", {**base, "evidence": ["Senior engineers earn between"]}, docs=[DOC, pay])
    # nothing indexed yet: nothing to check against, so it is saved
    assert save_question(store, "mine", {**base, "evidence": ["any sentence at all here"]}, docs=[OTHER])
