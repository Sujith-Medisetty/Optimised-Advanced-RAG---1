"""The regression check's rules (eval/gate.py): what fails, what only warns, what passes. No model, no store."""

from __future__ import annotations

from typing import Any

from rag.eval.gate import check_answers, check_search, passed


def row(set_name: str = "Golden-v1", **kw: Any) -> dict[str, Any]:
    base = {"set": set_name, "accuracy": 1.0, "errors": 0, "not_graded": 0, "citation_precision": 0.99,
            "citation_recall": 0.84, "seconds_median": 6.0}
    return {**base, **kw}


def results(checks: list[Any]) -> dict[str, str]:
    return {c.measure: c.result for c in checks}


def test_the_same_scores_pass() -> None:
    assert passed(check_answers(row(), row()))


def test_losing_one_question_in_fifty_passes_but_two_fail() -> None:
    assert passed(check_answers(row(), row(accuracy=0.98)))
    got = check_answers(row(), row(accuracy=0.96))
    assert not passed(got) and results(got)["right"] == "fail"


def test_any_safety_failure_fails_even_with_no_earlier_run() -> None:
    assert not passed(check_answers(None, row("safety", accuracy=32 / 33)))
    assert passed(check_answers(None, row("safety")))


def test_citations_shown_must_stay_correct() -> None:
    assert results(check_answers(row(), row(citation_precision=0.94)))["citations correct"] == "fail"  # under 95%
    assert results(check_answers(row(citation_precision=1.0), row(citation_precision=0.96)))["citations correct"] \
        == "fail"  # 4 points lower
    assert results(check_answers(row(), row(citation_precision=0.97)))["citations correct"] == "pass"


def test_citation_recall_wobbles_so_it_warns_first_and_fails_only_past_ten_points() -> None:
    assert results(check_answers(row(), row(citation_recall=0.81)))["statements cited"] == "pass"  # 3 points
    warned = check_answers(row(), row(citation_recall=0.76))  # 8 points
    assert results(warned)["statements cited"] == "warn" and passed(warned)
    assert results(check_answers(row(), row(citation_recall=0.70)))["statements cited"] == "fail"  # 14 points


def test_errors_or_ungraded_answers_fail_because_the_scores_would_not_count() -> None:
    assert not passed(check_answers(row(), row(errors=1)))
    assert not passed(check_answers(row(), row(not_graded=2)))


def test_a_much_slower_answer_warns_without_failing() -> None:
    got = check_answers(row(), row(seconds_median=10.0))
    assert results(got)["median time"] == "warn" and passed(got)


def test_a_run_with_no_citation_check_is_not_failed_for_it() -> None:
    assert "citations correct" not in results(check_answers(row(), row(citation_precision=None, citation_recall=None)))


def test_search_fails_when_the_right_passage_drops_from_first_place() -> None:
    before = {"set": "Golden-v1", "hit@1": 0.90, "mrr": 0.95}
    assert passed(check_search(before, {**before, "hit@1": 0.86, "mrr": 0.93}))
    assert not passed(check_search(before, {**before, "hit@1": 0.80, "mrr": 0.89}))


def test_nothing_to_check_is_not_a_pass() -> None:
    assert not passed([])
