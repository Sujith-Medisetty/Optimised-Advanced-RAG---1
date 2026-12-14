"""Citation check (eval/citations.py): ALCE citation recall and precision, judged by a model; here a fake judge."""

from __future__ import annotations

import json
from typing import Any

from rag.api.agent import Refs, renumber
from rag.eval import citations
from rag.eval.agent_eval import keep_source, with_passages


def fake_judge(sentences: list[dict[str, Any]], seen: list[str] | None = None) -> Any:
    def ask(prompt: str) -> str:
        assert "Passages the answer cites" in prompt and "one sentence per line" in prompt
        if seen is not None:
            seen.append(prompt)
        return "<think>hm</think>" + json.dumps({"sentences": sentences})
    return ask


def test_sentences_are_split_in_code_and_labelled_by_number_as_in_alce() -> None:
    answer = "Here is what I found. The term is four years [1][2]. It began in 1789 [2]. So 3 + 4 = 7. No source here."
    seen: list[str] = []
    ask = fake_judge([
        {"s": 1, "label": "not_claim"},
        {"s": 2, "label": "supported", "helps": {"1": True, "2": False}},
        {"s": 3, "label": "partly", "helps": {"2": True}},
        {"s": 4, "label": "derived"},
        {"s": 5, "label": "supported"},  # no citation: never "supported"
    ], seen)
    check = citations.check_answer(ask, "q", answer, {1: "four years", 2: "1789"})
    assert "S2: The term is four years.  (cites [1][2])" in seen[0] and "S5: No source here.  (no citation)" in seen[0]
    assert [s["text"] for s in check.statements][1] == "The term is four years."
    s = check.scores()
    assert (s["claims"], s["supported"], s["derived"], s["partly"], s["unsupported"], s["uncited"]) == (4, 1, 1, 1, 1, 2)
    assert s["recall"] == 0.5, "backed = supported + derived"
    assert (s["citations"], s["helpful"], s["precision"]) == (3, 2, round(2 / 3, 4))


def test_a_sentence_before_a_citation_is_covered_by_it_and_one_left_out_is_unchecked() -> None:
    answer = "Jane trusts her. She reads the letter [1]. Later she doubts it [2]."
    check = citations.check_answer(fake_judge([{"s": 1, "label": "supported", "helps": {"1": True}},
                                               {"s": 2, "label": "supported", "helps": {"1": True}}]),
                                   "q", answer, {1: "a", 2: "b"})
    first, _, third = check.statements
    assert first["refs"] == [1] and first["inherited"] and third["label"] == "unchecked"
    assert check.scores()["claims"] == 2, "an unchecked sentence is not scored"


def test_the_judge_sees_only_the_passages_the_answer_cites() -> None:
    seen: list[str] = []
    citations.check_answer(lambda p: seen.append(p) or '{"sentences": []}', "q", "A fact [2].",
                           {1: "NOT CITED", 2: "the cited one"})
    assert "the cited one" in seen[0] and "NOT CITED" not in seen[0]


def test_a_cited_number_the_answer_was_never_given_never_helps() -> None:
    ask = fake_judge([{"s": 1, "label": "supported", "helps": {"5": True}}])
    assert citations.check_answer(ask, "q", "A fact [5].", {1: "x"}).scores()["helpful"] == 0


def test_a_bad_reply_or_failed_call_is_an_error_not_a_score() -> None:
    assert citations.check_answer(lambda p: "no json", "q", "A fact [1].", {1: "x"}).error
    assert citations.check_answer(lambda p: '{"other": 1}', "q", "A fact [1].", {1: "x"}).error

    def boom(p: str) -> str:
        raise RuntimeError("down")
    assert "failed" in citations.check_answer(boom, "q", "A fact [1].", {1: "x"}).error
    assert citations.summarize({("a", 0): {"scores": {}, "error": "x"}})["errors"] == 1


def test_run_summary_counts_over_all_statements() -> None:
    one = {"scores": {"claims": 2, "supported": 2, "partly": 0, "uncited": 0, "citations": 2, "helpful": 2}}
    two = {"scores": {"claims": 8, "supported": 4, "derived": 2, "partly": 1, "uncited": 1, "citations": 8,
                      "helpful": 4}}
    s = citations.summarize({("a", 0): one, ("b", 0): two})
    assert (s["recall"], s["precision"]) == (0.8, 0.6)


def test_test_answers_keep_the_full_passage_of_each_cited_source() -> None:
    refs = Refs(next_n=1)
    refs.ref(("c", "x"), kind="doc", path="a.pdf", section="S", page_start=3, page_end=3, snippet="s", text="full A")
    refs.ref(("c", "y"), kind="doc", path="b.pdf", section="T", page_start=9, page_end=9, snippet="t", text="full B")
    text, cited, _ = renumber("Fact [2].", refs.sources)
    kept = [keep_source(s) for s in with_passages(cited, refs)]
    assert text == "Fact [1]." and kept[0]["n"] == 1 and kept[0]["passage"] == "full B"


def test_sources_keep_their_passage_after_quotes_are_added_documents_and_tables_alike() -> None:
    from rag.api.evidence import attach
    refs = Refs(next_n=1)
    refs.ref(("c", "x"), kind="doc", path="a.pdf", section="S", page_start=3, page_end=3, snippet="s",
             text="The warranty lasts 15 months from the date of purchase.")
    refs.ref(("t", "query_table", "orders.csv", "SELECT 1", "", 1), kind="table", path="orders.csv", title=None,
             section=None, snippet="[[15027, 30054]]", text="SQL: SELECT 1\n\n| dupes | rows |\n| 15027 | 30054 |")
    text, cited, mapping = renumber("The warranty lasts 15 months [1]. There are 15027 duplicates [2].", refs.sources)
    attach(text, cited, {new: refs.texts[old] for old, new in mapping.items()})  # what every answer goes through
    assert any("quotes" in s or "evidence" in s for s in cited)
    kept = {s["n"]: keep_source(s) for s in with_passages(cited, refs)}
    assert kept[1]["passage"].startswith("The warranty") and "15027" in kept[2]["passage"]


def test_older_answers_find_their_passage_by_file_page_and_snippet() -> None:
    chunks = [(1, 1, "Intro text about other things"), (4, 5, "The President shall hold his Office during the Term "
                                                             "of four Years and be elected as follows")]
    src = [{"n": 1, "path": "c.pdf", "page_start": 5, "page_end": 5,
            "snippet": "The President shall hold his Office during the Term of four Years…"},
           {"n": 2, "path": "c.pdf", "page_start": 1, "snippet": "nowhere to be found"}]
    got = citations.passages_of(src, lambda path: chunks)
    assert list(got) == [1] and "four Years" in got[1]


def test_renumbering_drops_unknown_numbers_and_their_space() -> None:
    known = {1: {"n": 1}, 2: {"n": 2}}
    assert renumber("A [1]. B [7]. C [2].", known)[0] == "A [1]. B. C [2]."
    assert renumber("A [2][9][1].", known)[0] == "A [1][2]."
