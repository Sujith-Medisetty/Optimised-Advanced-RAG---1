"""Citation check (eval/citations.py): ALCE citation recall and precision, judged by a model; here a fake judge."""

from __future__ import annotations

import json
from typing import Any

from rag.api.agent import Refs, renumber
from rag.eval import citations
from rag.eval.agent_eval import keep_source, with_passages


def test_statements_split_sentences_and_keep_their_citations() -> None:
    got = citations.statements("## Answer\n\nThe term is **four years** [1]. Senators serve six [2][3].\n"
                               "- A list item [2]\n\n```\ncode [9]\n```\nTrailing fact.\n[4]")
    assert got == [("The term is four years .", [1]), ("Senators serve six .", [2, 3]), ("A list item", [2]),
                   ("Trailing fact.", [4])]


def test_a_citation_covers_the_sentences_before_it_on_its_line() -> None:
    got = citations.statements("It is raised. The amount is not given. Details come in 2027 [1]. Then this [2]. Last.")
    assert [r for _, r in got] == [[1], [1], [1], [2], []]
    assert len(citations.statements("None. The U.S. Constitution names no language, e.g. English [1].")) == 2


def fake_judge(replies: dict[int, dict[str, Any]]) -> Any:
    def ask(prompt: str) -> str:
        assert "Passages the answer cites" in prompt
        return "<think>hm</think>" + json.dumps({"statements": [{"i": i, **r} for i, r in replies.items()]})
    return ask


def test_recall_and_precision_are_counted_as_in_alce() -> None:
    answer = "Here is what I found. The term is four years [1][2]. It began in 1789 [2]. No source here."
    ask = fake_judge({1: {"claim": False},
                      2: {"claim": True, "supported": "yes", "helps": {"1": True, "2": False}},
                      3: {"claim": True, "supported": "partly", "helps": {"2": True}},
                      4: {"claim": True, "supported": "yes"}})
    check = citations.check_answer(ask, "q", answer, {1: "four years", 2: "1789"})
    s = check.scores()
    # 3 claims: one fully backed, one partly (not counted), one with no citation (never backed, whatever the judge says)
    assert (s["claims"], s["supported"], s["partly"], s["uncited"]) == (3, 1, 1, 1)
    assert s["recall"] == round(1 / 3, 4)
    # 3 citations on claims: [1] helps, [2] on statement 2 does not, [2] on statement 3 does
    assert (s["citations"], s["helpful"], s["precision"]) == (3, 2, round(2 / 3, 4))


def test_a_cited_number_the_answer_was_never_given_never_helps() -> None:
    ask = fake_judge({1: {"claim": True, "supported": "yes", "helps": {"5": True}}})
    s = citations.check_answer(ask, "q", "A fact [5].", {1: "x"}).scores()
    assert s["helpful"] == 0


def test_a_bad_reply_or_failed_call_is_an_error_not_a_score() -> None:
    assert citations.check_answer(lambda p: "no json", "q", "A fact [1].", {1: "x"}).error
    assert citations.check_answer(lambda p: '{"other": 1}', "q", "A fact [1].", {1: "x"}).error

    def boom(p: str) -> str:
        raise RuntimeError("down")
    assert "failed" in citations.check_answer(boom, "q", "A fact [1].", {1: "x"}).error
    assert citations.summarize({("a", 0): {"scores": {}, "error": "x"}})["errors"] == 1


def test_run_summary_counts_over_all_statements() -> None:
    one = {"scores": {"claims": 2, "supported": 2, "partly": 0, "uncited": 0, "citations": 2, "helpful": 2}}
    two = {"scores": {"claims": 8, "supported": 6, "partly": 1, "uncited": 1, "citations": 8, "helpful": 4}}
    s = citations.summarize({("a", 0): one, ("b", 0): two})
    assert (s["recall"], s["precision"]) == (0.8, 0.6)


def test_test_answers_keep_the_full_passage_of_each_cited_source() -> None:
    refs = Refs(next_n=1)
    refs.ref(("c", "x"), kind="doc", path="a.pdf", section="S", page_start=3, page_end=3, snippet="s", text="full A")
    refs.ref(("c", "y"), kind="doc", path="b.pdf", section="T", page_start=9, page_end=9, snippet="t", text="full B")
    text, cited, _ = renumber("Fact [2].", refs.sources)
    kept = [keep_source(s) for s in with_passages(cited, refs)]
    assert text == "Fact [1]." and kept[0]["n"] == 1 and kept[0]["passage"] == "full B"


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
