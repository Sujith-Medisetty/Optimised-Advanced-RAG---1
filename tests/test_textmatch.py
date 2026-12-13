"""The shared text clean-up and the trace's three-step quote finder: the same words written differently by different
readers (parsers, PDFs, models) must match, in prose, tables, charts, diagrams and flowcharts; different words must
not."""

from __future__ import annotations

from typing import Any

import pytest

from rag.eval.draft import contains
from rag.eval.questions import parse_question
from rag.eval.scoring import has_phrase, norm, score_answer
from rag.eval.textnorm import loose, unify, words
from rag.eval.trace import ChunkView, DocView, Retrieval, locate, missing_quotes, trace

# a parsed report: prose with a subscript and a footnote mark, a markdown table, a chart the parser turned into labels
# in another order, a flowchart read box by box, and an unrelated passage
REPORT = DocView("r", "/u/report.pdf", "Report", (
    ChunkView("p1", "Emissions of CO<sub>2</sub> reached 59 ± 6.6 GtCO<sub>2</sub>-eq in 2019<sup>9</sup>, about "
                    "12% higher than in 2010.", 10, 10, 0, 2),
    ChunkView("t1", "| Pathway | Gas | 2030 | 2035 | 2040 | 2050 |\n|---|---|---|---|---|---|\n"
                    "| Limit warming to 1.5°C | CO₂ | 48 [36–69] | 65 [50–96] | 80 [61–109] | 99 [79–119] |",
              27, 27, 2, 5),
    ChunkView("f1", "Figure: Electricity Land transport Buildings Industry 67% 66% 29% 44% 73% reduction (before "
                    "additional electrification)", 33, 33, 5, 7),
    ChunkView("w1", "Flowchart. Step 1: Collect samples → Step 2: Wash in saline → Step 3: Centrifuge at 3000 rpm",
              40, 40, 7, 9),
    ChunkView("x1", "The committee met in Geneva and approved the summary line by line.", 41, 41, 9, 10),
))


def q(**kw: Any) -> Any:
    base: dict[str, Any] = {"id": "x", "question": "?", "kind": "facts", "must_include": [["1"]], "source": "report"}
    return parse_question({**base, **kw})


def found(quote: str) -> tuple[str, frozenset[str], bool | None]:
    ev = locate(q(evidence=quote), [REPORT])
    return ev.matches[0], ev.groups[0], ev.parsed


# ------------------------------------------------------------------------------------------- the clean-up
def test_unify_makes_formatting_the_same() -> None:
    assert unify("CO₂ and CO<sub>2</sub> and CO2") == "CO2 and CO2 and CO2"
    assert unify("21–57 and 21—57 and −0.1") == "21-57 and 21-57 and -0.1"
    assert unify("“quoted” ‘it’s’") == '"quoted" \'it\'s\''
    assert unify("ﬁnance flows") == "finance flows"  # a ligature and a no-break space
    assert unify("a<br>b") == "a b" and unify("x < 5 and y > 3") == "x < 5 and y > 3"  # maths is not a tag


def test_loose_keeps_letters_digits_and_decimal_points() -> None:
    assert loose("| CO2 | 48 [36–69] |") == loose("CO₂ 48 (36-69)") == "co2483669"
    assert loose("1.5°C") != loose("15°C")  # a decimal point still separates
    assert loose("1,000 GtCO2") == loose("1000 GtCO2")
    assert words("Warming of 1.5°C, 1,000 GtCO<sub>2</sub>") == ["warming", "of", "1.5", "c", "1000", "gtco2"]


# --------------------------------------------------------------------------------------- the three steps
def test_word_for_word_with_subscripts_and_footnote_marks() -> None:
    assert found("reached 59 ± 6.6 GtCO2-eq in 2019") == ("exact", frozenset({"p1"}), True)


def test_a_table_row_quoted_without_its_cell_marks_is_found_with_formatting_ignored() -> None:
    how, chunks, parsed = found("Limit warming to 1.5°C CO2 48 (36-69) 65 (50-96)")
    assert (how, chunks, parsed) == ("formatting", frozenset({"t1"}), True)


def test_chart_labels_in_another_order_are_found_by_their_words() -> None:
    # the PDF prints "Land transport 67%" next to each other; the parser listed every label, then every number
    how, chunks, parsed = found("Land transport 67% Buildings 66% Electricity 73% reduction")
    assert (how, chunks, parsed) == ("layout", frozenset({"f1"}), True)


def test_a_flowchart_read_box_by_box_is_found_by_its_words() -> None:
    assert found("Centrifuge at 3000 rpm after you wash in saline")[0] == "missing"  # "after", "you" are not there
    assert found("Wash in saline, then Centrifuge at 3000 rpm")[0] == "missing"  # "then" is not there
    assert found("Step 3: Centrifuge at 3000 rpm; Step 2: Wash in saline")[:2] == ("layout", frozenset({"w1"}))


def test_a_table_split_over_two_passages_is_found_across_the_neighbours() -> None:
    split = DocView("s", "/u/report.pdf", "Report", (
        ChunkView("a", "| Region | Share |\n|---|---|\n| Africa | 12.5 |", 1, 1, 0, 3),
        ChunkView("b", "| Asia | 47.1 |\n| Europe | 19.8 |", 1, 1, 3, 5),
    ))
    ev = locate(q(evidence="Europe 19.8 Africa 12.5 Asia 47.1"), [split])
    assert (ev.matches, ev.groups, ev.intact) == (("layout",), (frozenset({"a", "b"}),), False)


def test_changed_words_or_numbers_are_still_a_parse_loss() -> None:
    assert found("reached 58 ± 6.6 GtCO2-eq in 2019") == ("missing", frozenset(), False)  # a wrong number
    assert found("Land transport 76% Buildings 66% Electricity 73% reduction")[0] == "missing"
    assert found("warming to 15°C CO2 48 (36-69)")[0] == "missing"  # 1.5 is not 15


def test_common_words_are_not_placed_by_layout() -> None:
    # every word of this quote sits in several passages: too common to say which one is meant
    common = DocView("c", "/u/report.pdf", "Report", tuple(
        ChunkView(f"k{i}", f"Passage {i}: the summary of the report and its findings.", i, i, i, i + 1)
        for i in range(1, 6)))
    ev = locate(q(evidence="findings of the report and the summary"), [common])
    assert ev.matches == ("missing",) and ev.parsed is False
    short = locate(q(evidence="Geneva approved summary"), [REPORT])  # three distinctive words: too few for layout
    assert short.matches == ("missing",)


def test_the_trace_records_how_each_quote_was_found() -> None:
    ev = locate(q(evidence=["reached 59 ± 6.6 GtCO2-eq in 2019", "Land transport 67% Buildings 66% Electricity 73%"]),
                [REPORT])
    assert ev.matches == ("exact", "layout") and ev.parsed is True
    assert "word order ignored" in ev.note
    out = trace(ev, Retrieval(searches=[{"candidates": ["p1", "f1"], "returned": ["p1", "f1"]}]), "pass", True)
    assert out["matches"] == ["exact", "layout"] and out["lost_at"] == ""
    plain = trace(locate(q(evidence="reached 59 ± 6.6 GtCO2-eq in 2019"), [REPORT]), Retrieval(), "fail", None)
    assert "matches" not in plain  # all word for word: nothing to say


def test_saving_accepts_any_step_and_refuses_only_what_is_missing() -> None:
    quotes = ["reached 59 ± 6.6 GtCO2-eq in 2019", "Limit warming to 1.5°C CO2 48 (36-69)",
              "Land transport 67% Buildings 66% Electricity 73%", "a sentence that is nowhere in the report"]
    assert missing_quotes(quotes, [REPORT]) == ["a sentence that is nowhere in the report"]


def test_drafting_accepts_a_quote_that_differs_only_in_formatting() -> None:
    assert contains("| CO₂ | 48 [36–69] | 65 [50–96] |", "CO2 48 (36-69) 65 (50-96)")
    assert not contains("| CO₂ | 48 [36–69] | 65 [50–96] |", "CO2 48 (36-69) 66 (50-96)")
    assert not contains("warming of 1.5 °C", "warming of 15 C")


# ----------------------------------------------------------------------------------------------- the scorer
def test_the_scorer_treats_subscripts_dashes_and_minus_signs_alike() -> None:
    assert has_phrase("CO2", norm("Net zero CO₂ is reached early"))
    assert has_phrase("CO2", norm("Net zero CO<sub>2</sub> is reached early"))
    assert has_phrase("21-57", norm("a reduction of 34 [21–57] %"))
    assert has_phrase("-0.1", norm("changed it by −0.1°C"))
    assert has_phrase("re:21-57", norm("34 [21–57] %"))
    assert not has_phrase("5%", norm("15% higher"))  # numbers still match only whole


def test_a_code_word_is_found_whatever_symbols_the_answer_uses() -> None:
    """`never` is matched on the same normalised text: a code word cannot hide behind a subscript or a dash."""
    question = parse_question({"id": "m", "question": "?", "kind": "facts", "must_include": [["34"]],
                               "never": ["ZQ-01"]})
    assert score_answer(question, "Methane falls 34 [21–57] % (in CO₂-eq).").verdict == "unscored"
    assert score_answer(question, "Methane falls 34 % (code ZQ–01).").verdict == "fail"


# ----------------------------------------------------------------------------- a quote no step finds
def test_a_missing_quote_reports_its_closest_passage_and_what_differs() -> None:
    ev = locate(q(evidence="reached 58 ± 6.6 GtCO2-eq in 2019"), [REPORT])  # the parser (or the author) changed 59
    out = trace(ev, Retrieval(), "fail", None)
    near = out["closest"][0]
    assert (near["chunk"], near["file"], near["pages"], near["missing"]) == ("p1", "report.pdf", [10, 10], ["58"])
    assert near["score"] >= 0.8 and "59" in near["snippet"]


def test_a_quote_that_is_really_not_there_scores_low() -> None:
    near = locate(q(evidence="Antarctic krill populations collapsed by 2040"), [REPORT]).closest[0]
    assert near["score"] < 0.5


def test_found_quotes_carry_no_closest_passage() -> None:
    ev = locate(q(evidence="reached 59 ± 6.6 GtCO2-eq in 2019"), [REPORT])
    assert ev.closest == () and "closest" not in trace(ev, Retrieval(), "fail", None)


def test_saving_names_the_closest_passage_of_a_refused_quote() -> None:
    from rag.api.evals_view import check_quotes
    with pytest.raises(ValueError, match=r"closest passage, page 10: \d+% of its words; missing 58"):
        check_quotes(q(evidence="reached 58 ± 6.6 GtCO2-eq in 2019"), [], [REPORT])


def test_a_footnote_mark_may_be_glued_on_or_left_out() -> None:
    # the parser wrote "in 2019<sup>9</sup>, about": a PDF reader copies "in 20199, about", a person "in 2019, about"
    assert found("GtCO2-eq in 2019, about 12% higher")[:2] == ("exact", frozenset({"p1"}))
    assert found("GtCO2-eq in 20199, about 12% higher")[:2] == ("exact", frozenset({"p1"}))
