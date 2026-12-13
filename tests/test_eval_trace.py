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
    assert rec.verdict == "unscored" and rec.retrieval == ans.retrieval.to_json()  # the judge grades it afterwards
    assert rec.trace is not None and rec.trace["method"] == "quote" and rec.trace["lost_at"] == ""
    assert rec.trace["stages"]["found"] and rec.trace["stages"]["given"]


def test_an_answer_made_without_searching_is_lost_at_no_search(stack: Any) -> None:
    ans, ctx = answer_with(stack, [says("About 30 days, I think.")])
    docs = docs_from_manifest(ctx.rag.manifest)
    rec = record_of(q(evidence="returned within 45 days of delivery"), 1, ans, 1.0, 40, lambda x: locate(x, docs))
    assert rec.verdict == "unscored" and rec.trace is not None
    # once the judge fails it, the run's page works out where it was lost from the stored stages
    from rag.eval.trace import lost_at

    assert lost_at(rec.trace["stages"], "fail", rec.page_ok) == "no_search"


def test_a_failing_trace_never_costs_the_answer() -> None:
    def broken(_: Any) -> Evidence:
        raise RuntimeError("index unavailable")
    rec = record_of(q(), 1, Answer("45 days", [], {}, "", Retrieval()), 1.0, 40, broken)
    assert rec.verdict == "unscored" and rec.trace == {"method": "none", "note": "the trace failed (RuntimeError)"}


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
    with pytest.raises(ValueError, match="not in the document.s indexed text"):  # a summary, not a copy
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


# ------------------------------------------------------------------------------------- table queries
SHEET = DocView("t1", "/data/uploads/company/u1/orders.csv", "orders",
                (ChunkView("r1", "# orders.csv\n\nTable with 3 rows and 2 columns.", 1, 1, 0, 2),), "data")


def test_a_table_query_on_the_evidence_file_counts_as_reaching_it() -> None:
    ev = locate(q(source="orders", pages=[1]), [SHEET])
    asked = Retrieval(tables=["/data/uploads/company/u1/orders.csv"])  # SQL over the file: no passages at all
    t = trace(ev, asked, "pass", None)
    assert t["stages"]["searched"] and t["stages"]["found"] and t["stages"]["given"]
    assert trace(ev, asked, "fail", None)["lost_at"] == "answer"  # it had the table and still answered wrongly
    other = Retrieval(tables=["/data/uploads/company/u1/customers.csv"])
    assert trace(ev, other, "fail", None)["lost_at"] == "retrieve"  # it queried the wrong file


def test_table_queries_survive_storing_and_reading_back() -> None:
    r = Retrieval([{"candidates": ["a"], "returned": ["a"]}], ["b"], ["/x/orders.csv"])
    assert Retrieval.from_json(r.to_json()) == r
    assert Retrieval.from_json({"searches": [], "read": []}).tables == []  # answers stored before table queries


def test_the_recording_toolbox_notes_a_real_table_query(stack: Any) -> None:
    _, ctx = stack
    alice = as_user(stack, "alice")
    upload(alice, ctx, "orders.csv", "order,total\n1,40\n2,60\n")
    got_ = Retrieval()
    tools = recording_tools(Tools)(ctx.rag, (), viewer=alice.get("/api/me").json()["user"]["id"], got=got_)
    out = tools.query_table("orders.csv", "SELECT SUM(total) AS s FROM t")
    assert "error" not in out, out
    assert len(got_.tables) == 1 and got_.tables[0].endswith("orders.csv")
    assert tools.query_table("orders.csv", "DELETE FROM t").get("error") and len(got_.tables) == 1  # failures don't count



def test_a_spreadsheet_row_quoted_as_evidence_is_reached_only_by_a_table_query() -> None:
    # a spreadsheet's passages are a summary: the row is not in them, and that is not a parse loss
    ev = locate(q(source="orders", evidence="ORD-000000042,C00000007,2019-01-03"), [SHEET])
    assert (ev.method, ev.parsed, ev.intact) == ("table", None, None)
    read_summary = Retrieval([{"candidates": ["r1"], "returned": ["r1"]}])
    assert trace(ev, read_summary, "fail", None)["lost_at"] == "retrieve"  # the summary does not hold the row
    queried = Retrieval(tables=[SHEET.source_path])
    assert trace(ev, queried, "fail", None)["lost_at"] == "answer"


def test_a_spreadsheet_question_without_quotes_is_traced_by_table_query() -> None:
    ev = locate(q(source="orders"), [SHEET])
    assert ev.method == "table" and ev.labels == ("a table query on orders.csv",)
    assert locate(q(source=""), [SHEET]).method == "table"  # a set over spreadsheets only, questions name no file
    assert locate(q(source=""), [SHEET, DOC]).method == "none"  # mixed, no file named, no quote: nothing to follow


def test_a_question_over_a_pdf_and_a_spreadsheet_checks_each_quote_where_it_can_be() -> None:
    ev = locate(q(source="", evidence=["returned within 45 days of delivery", "ORD-000000042,C00000007"]),
                [DOC, SHEET])
    assert ev.method == "quote" and ev.parsed is True  # the spreadsheet row does not count against parsing
    assert ev.groups == (frozenset({"c1"}), frozenset())
    both = Retrieval([{"candidates": ["c1"], "returned": ["c1"]}], tables=[SHEET.source_path])
    t = trace(ev, both, "pass", None)
    assert t["stages"]["given"] and t["pieces"]["given"] == 2


def test_quotes_for_a_spreadsheet_are_not_refused_on_save(tmp_path: Any) -> None:
    from rag.api.evals_view import open_store, save_question
    store = open_store(tmp_path)
    store.put_qset("sheets", ["orders.csv"], [])
    saved = save_question(store, "sheets", {"id": "o1", "question": "Total of order 42?", "must_include": [["40"]],
                                            "evidence": ["ORD-000000042,C00000007"]}, docs=[SHEET])
    assert saved["evidence"] == ["ORD-000000042,C00000007"]


# ------------------------------------------------------------------------- meaning vs keyword search
def test_the_trace_says_which_kind_of_search_found_the_evidence() -> None:
    found_by_keywords = Retrieval([{"candidates": ["c1"], "returned": ["c1"], "dense": ["c9"], "sparse": ["c1"]}])
    t = trace(EV, found_by_keywords, "pass", None)
    assert (t["stages"]["by_meaning"], t["stages"]["by_keyword"]) == (False, True)
    older = Retrieval.from_json({"searches": [{"candidates": ["c1"], "returned": ["c1"]}], "read": []})
    assert "dense" not in older.searches[0]  # answers stored before this keep their shape
    card = scorecard([Rec("a", "pass", t)])
    assert card is not None and card["stages"]["by_keyword"] == {"passed": 1, "of": 1}


# ----------------------------------------------------------------------------- ran out of lookups
def test_running_out_of_lookups_before_reaching_the_evidence_is_its_own_loss() -> None:
    missed = got(["c9"], ["c9"])
    assert trace(EV, missed, "fail", None, out_of_lookups=True)["lost_at"] == "out_of_lookups"
    assert trace(EV, missed, "fail", None)["lost_at"] == "retrieve"  # it stopped by itself: the search missed it
    # it had the evidence and still answered wrongly: the limit is not to blame
    assert trace(EV, got(["c1"], ["c1"]), "fail", None, out_of_lookups=True)["lost_at"] == "answer"


def test_the_agent_says_when_it_used_every_lookup_it_was_allowed(stack: Any) -> None:
    _, ctx = stack
    alice = as_user(stack, "alice")
    upload(alice, ctx, "refunds-2026.md", POLICY)
    tools = Tools(ctx.rag, (), viewer=alice.get("/api/me").json()["user"]["id"])

    def final(steps: list[Any], limit: int) -> dict[str, Any]:
        out = list(Agent(Scripted(steps), AgentConfig(max_tool_calls=limit)).run("Refunds?", [], tools, Refs()))
        return next(e for e in out if e["type"] == "final")["usage"]

    search = calls(ToolCall("t1", "search_docs", {"query": "refund"}))
    assert final([search, says("45 days [1].")], limit=1)["lookup_limit_reached"] is True
    assert final([search, says("45 days [1].")], limit=5)["lookup_limit_reached"] is False


def test_a_real_search_records_what_meaning_and_keyword_search_found(stack: Any) -> None:
    ans, _ = answer_with(stack, [calls(ToolCall("t1", "search_docs", {"query": "return physical goods days"})),
                                 says("45 days [1].")])
    assert ans.retrieval is not None
    s = ans.retrieval.searches[0]
    assert s["dense"] and s["sparse"] and set(s["returned"]) <= set(s["candidates"])


# --------------------------------------------------------------------------- a replaced document
def test_a_set_warns_when_its_document_was_replaced_since_its_questions_were_checked(tmp_path: Any) -> None:
    from rag.api.evals_view import open_store
    from rag.eval import qsets
    store = open_store(tmp_path)
    store.put_qset("mine", ["refunds-2026.md"], [], checked={"refunds-2026.md": "aaa"})
    store.put_qset("mine", ["refunds-2026.md"], [])  # an edit keeps what the questions were checked against
    assert store.qset("mine")["checked"] == {"refunds-2026.md": "aaa"}
    same = qsets.describe(store, "mine", {"refunds-2026.md"}, indexed={"refunds-2026.md": "aaa"})
    assert same["requires"] == [{"name": "refunds-2026.md", "ready": True, "changed": False}]
    other = qsets.describe(store, "mine", {"refunds-2026.md"}, indexed={"refunds-2026.md": "bbb"})
    assert other["requires"][0]["changed"] is True
    assert qsets.changed_files({"x.pdf": "aaa"}, {}) == []  # not indexed: nothing to compare


def test_the_built_in_sets_name_the_file_versions_they_were_checked_against() -> None:
    from rag.eval import qsets
    sets = qsets.built_in()
    assert sets["canada-budget-2026"]["checked"] == {
        "canada-budget-2026-chapters3-5-100pages.pdf":
            "6c0c66de0ef2a2748f39b1b632817a9854a8af2a2847a6ec047cf90583eab4d8"}
    assert len(sets["eba-rts-2026-08"]["checked"]) == 1


def test_a_results_store_made_before_file_versions_gets_the_new_column(tmp_path: Any) -> None:
    import sqlite3

    from rag.eval.results import AdminStore
    path = tmp_path / "old.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE qsets (name TEXT PRIMARY KEY, version INTEGER NOT NULL, requires TEXT NOT NULL, "
                "questions TEXT NOT NULL, updated REAL NOT NULL)")
    con.execute("INSERT INTO qsets VALUES ('old', 3, '[]', '[]', 0)")
    con.commit()
    con.close()
    store = AdminStore(path)
    # `created` too (stores made before sets recorded it): the last change, with no audit entry to go by
    assert store.qset("old") == {"name": "old", "version": 3, "requires": [], "questions": [], "updated": 0,
                                 "checked": {}, "created": 0.0}


# ------------------------------------------------------------------------------ per question on the run page
def test_each_answer_on_the_run_page_carries_its_whole_evidence_path(tmp_path: Any) -> None:
    from rag.api.evals_view import run_detail
    store, rid = stored_run(tmp_path)
    d = run_detail(store, rid)
    assert d is not None
    paths = {a["qid"]: a["path"] for a in d["answers"]}
    assert paths["a"]["method"] == "quote" and paths["a"]["stages"]["given"] is True
    assert paths["b"]["stages"]["found"] is True and paths["b"]["stages"]["given"] is False
    assert paths["b"]["stages"]["correct"] is False


def test_right_answers_that_never_got_the_evidence_are_named() -> None:
    lucky = trace(EV, got(["c9"], ["c9"]), "pass", None)  # right, but c1 never reached it
    card = scorecard([Rec("lucky", "pass", lucky), Rec("ok", "pass", trace(EV, got(["c1"], ["c1"]), "pass", None))])
    assert card is not None and card["right_without_evidence"] == ["lucky"]


def test_subscripts_footnote_marks_and_unicode_forms_match_plain_text() -> None:
    # a parser writes CO<sub>2</sub>, CO₂ or footnote marks as <sup>47</sup>; a quote copied from the PDF says CO2
    from rag.eval.draft import norm
    assert norm("on the order of 1000 GtCO<sub>2</sub>, which") == norm("on the order of 1000 GtCO2, which")
    assert norm("CO₂ emissions") == "co2 emissions"
    assert norm("removal (CDR)<sup>47</sup>.") == norm("removal (CDR)47.")
    assert norm("a<br>b") == "a b"  # a tag that is not inline formatting still separates words
    sub = DocView("s", "/d/ipcc.pdf", "IPCC", (ChunkView("k1", "storage of 1000 GtCO<sub>2</sub> in total", 27, 27,
                                                          0, 1),))
    assert locate(q(source="ipcc", evidence="storage of 1000 GtCO2 in total"), [sub]).groups == (frozenset({"k1"}),)
