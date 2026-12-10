"""RAGAS scores (eval/ragas_eval.py) with a fake judge that answers each RAGAS step with fixed JSON: the adapter, the
scores and the unsupported claims, what is skipped and why, a reply that needs a second try, a failure that stops
everything. No model, key or network is used. Skipped when RAGAS is not installed (it is an optional extra)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

pytest.importorskip("ragas")

from rag.eval import ragas_eval  # noqa: E402
from rag.eval.ragas_eval import Fatal, Sample, contexts_of, parse_object, score_sample  # noqa: E402


def fake_ask(replies: dict[str, Any], calls: list[str] | None = None) -> Any:
    """Answers by the schema RAGAS asks for (its title is in the system prompt)."""
    def ask(system: str, user: str) -> str:
        title = json.loads(system.split("\n", 1)[1])["title"]
        if calls is not None:
            calls.append(title)
        reply = replies[title]
        return reply(user) if callable(reply) else json.dumps(reply)
    return ask


REPLIES: dict[str, Any] = {
    "StatementGeneratorOutput": {"statements": ["Refunds are allowed for 45 days.", "Shipping is always free."]},
    "NLIStatementOutput": {"statements": [
        {"statement": "Refunds are allowed for 45 days.", "reason": "stated", "verdict": 1},
        {"statement": "Shipping is always free.", "reason": "the passage says above 50 euros only", "verdict": 0}]},
    "AnswerRelevanceOutput": {"question": "How long do I have to return an item?", "noncommittal": 0},
    "ClaimDecompositionOutput": {"claims": ["Refunds are allowed for 45 days."]},
    "ContextRecallOutput": {"classifications": [
        {"statement": "Refunds within 45 days.", "reason": "in passage 1", "attributed": 1}]},
    "ContextPrecisionOutput": {"reason": "useful", "verdict": 1},
}
SAMPLE = Sample("How long can I return an item?", "Refunds are allowed for 45 days. Shipping is always free.",
                ["Refunds are allowed within 45 days of delivery.", "Shipping is free above 50 euros."],
                "45 days from delivery.")


def embeddings() -> Any:
    return ragas_eval.make_embeddings(lambda texts: [[1.0, 0.0, 0.0] for _ in texts])  # every text the same


def test_faithfulness_scores_the_share_of_supported_claims_and_lists_the_unsupported_ones() -> None:
    out = asyncio.run(score_sample(SAMPLE, ["faithfulness"], ragas_eval.make_llm(fake_ask(REPLIES))))
    assert out["scores"]["faithfulness"] == 0.5 and out["claims"] == 2
    assert out["unsupported"] == [{"claim": "Shipping is always free.", "why": "the passage says above 50 euros only"}]


def test_every_metric_runs_through_the_fake_judge() -> None:
    calls: list[str] = []
    llm = ragas_eval.make_llm(fake_ask(REPLIES, calls))
    out = asyncio.run(score_sample(SAMPLE, list(ragas_eval.METRICS), llm, embeddings()))
    s = out["scores"]
    assert s["answer_relevancy"] == pytest.approx(1.0)  # same vectors, not noncommittal
    assert s["context_recall"] == 1.0 and s["context_precision"] == pytest.approx(1.0)
    assert s["factual_correctness"] is not None and not out["failed"]
    assert calls.count("ContextPrecisionOutput") == 2  # one call per passage


def test_metrics_that_cannot_apply_are_skipped_with_the_reason() -> None:
    bare = Sample("q?", "An answer.", [], "")
    out = asyncio.run(score_sample(bare, list(ragas_eval.METRICS), ragas_eval.make_llm(fake_ask(REPLIES)), None))
    assert set(out["skipped"]) == set(ragas_eval.METRICS) and not out["scores"]
    assert out["skipped"]["faithfulness"] == "the answer was given no passages"


def test_a_reply_wrapped_in_thinking_and_a_fence_is_read_and_a_bad_one_is_asked_again() -> None:
    assert parse_object('<think>hmm {"x": 1}</think>```json\n{"statements": ["a"]}\n```') == {"statements": ["a"]}
    tries = {"n": 0}

    def flaky(user: str) -> str:
        tries["n"] += 1
        return "not json at all" if tries["n"] == 1 else json.dumps(REPLIES["StatementGeneratorOutput"])
    replies = {**REPLIES, "StatementGeneratorOutput": flaky}
    out = asyncio.run(score_sample(SAMPLE, ["faithfulness"], ragas_eval.make_llm(fake_ask(replies))))
    assert tries["n"] == 2 and out["scores"]["faithfulness"] == 0.5


def test_a_failing_metric_is_recorded_and_a_key_failure_stops_everything() -> None:
    class Busy(Exception):
        status_code = 529

    class BadKey(Exception):
        status_code = 401

    def boom(exc: Exception) -> Any:
        def f(user: str) -> str:
            raise exc
        return f
    busy = {**REPLIES, "ClaimDecompositionOutput": boom(Busy())}
    out = asyncio.run(score_sample(SAMPLE, ["faithfulness", "factual_correctness"],
                                   ragas_eval.make_llm(fake_ask(busy))))
    assert out["scores"]["faithfulness"] == 0.5 and out["failed"] == {"factual_correctness": "down"}
    with pytest.raises(Fatal):
        asyncio.run(score_sample(SAMPLE, ["faithfulness"],
                                 ragas_eval.make_llm(fake_ask({**REPLIES, "StatementGeneratorOutput": boom(BadKey())}))))


def test_contexts_are_the_passages_given_in_order_without_repeats() -> None:
    text = {"a": "A", "b": "B", "c": "C"}
    got = contexts_of({"searches": [{"returned": ["b", "a"]}, {"returned": ["a", "x"]}], "read": ["c", "b"]}, text)
    assert got == ["B", "A", "C"]
    assert contexts_of(None, text) == []


def test_unknown_metrics_are_refused_and_none_means_the_defaults() -> None:
    with pytest.raises(ValueError):
        ragas_eval.check_metrics(["faithfulness", "vibes"])
    assert ragas_eval.check_metrics([]) == list(ragas_eval.DEFAULT_METRICS)


def test_summary_averages_each_metric_over_the_answers_that_have_it() -> None:
    s = ragas_eval.summarize({("q1", 1): {"scores": {"faithfulness": 1.0}},
                              ("q2", 1): {"scores": {"faithfulness": 0.5, "answer_relevancy": 0.9}},
                              ("q3", 1): {"scores": {}, "failed": {"faithfulness": "busy"}}})
    assert s is not None and s["metrics"]["faithfulness"] == {"mean": 0.75, "n": 2, "failed": 1,
                                                              "label": ragas_eval.LABELS["faithfulness"]}
    assert s["order"] == ["faithfulness", "answer_relevancy"]
