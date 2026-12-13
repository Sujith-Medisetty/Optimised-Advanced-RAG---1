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
    assert s["factual_correctness"] == 0.5 and out["expected_facts"] == 2 and len(out["missing"]) == 1
    assert not out["failed"]
    assert calls.count("ContextPrecisionOutput") == 2  # one call per passage


def test_factual_correctness_checks_the_expected_facts_with_the_question_and_ignores_extra_detail() -> None:
    """A short expected answer ("No later than 2028.") is split together with its question, and each of its facts is
    checked against the answer (with the question): an answer that adds correct detail is not marked down."""
    seen: list[str] = []

    def split(user: str) -> str:
        seen.append(user)
        return json.dumps({"claims": ["A review is expected no later than 2028.", "The review is formal."]})

    def check(user: str) -> str:
        seen.append(user)
        return json.dumps({"statements": [
            {"statement": "A review is expected no later than 2028.", "reason": "stated", "verdict": 1},
            {"statement": "The review is formal.", "reason": "the answer does not say formal", "verdict": 0}]})
    sample = Sample("When is the AI RMF due for review?", "No later than 2028, with community input. [1]",
                    ["…"], "No later than 2028.")
    llm = ragas_eval.make_llm(fake_ask({**REPLIES, "ClaimDecompositionOutput": split, "NLIStatementOutput": check}))
    out = asyncio.run(score_sample(sample, ["factual_correctness"], llm))
    assert out["scores"]["factual_correctness"] == 0.5 and out["expected_facts"] == 2
    assert out["missing"] == [{"claim": "The review is formal.", "why": "the answer does not say formal"}]
    assert "When is the AI RMF due for review?" in seen[0] and "No later than 2028." in seen[0], "split with the question"
    assert "When is the AI RMF due for review?" in seen[1] and "with community input" in seen[1], "checked on the answer"


def test_a_passage_carries_its_document_section_and_pages() -> None:
    got = ragas_eval.passage_text("NIST AI RMF", ("Part 1", "1.2.3 Risk Prioritization"), 12, 13, "Residual risk is…")
    assert got == "Document: NIST AI RMF\nSection: Part 1 > 1.2.3 Risk Prioritization\nPages 12-13\n\nResidual risk is…"
    assert ragas_eval.passage_text("", (), None, None, "x") == "x"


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


def test_a_many_part_answer_is_graded_against_every_passage_it_was_given() -> None:
    # Multi-Questions mq-08 read 40 passages; a cap of 30 dropped its last part's pages and true claims about them
    # were marked unsupported. There is no cap: the answer's own lookup limits bound what it was given.
    text = {f"p{i}": f"P{i}" for i in range(150)}
    got = contexts_of({"searches": [{"returned": [f"p{i}" for i in range(150)]}]}, text)
    assert got == [f"P{i}" for i in range(150)]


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


def test_citation_markers_leave_the_answer_and_asides_leave_the_expected_answer() -> None:
    assert ragas_eval.clean_answer('… as an example [1]. Also this [2, 3][4].') == "… as an example. Also this."
    assert ragas_eval.clean_answer("a list [s] stays") == "a list [s] stays", "only numbered markers go"
    assert ragas_eval.core_expected("MEASURE 2.8 (not MEASURE 2.7, which is security and resilience).") == "MEASURE 2.8."
    assert ragas_eval.core_expected("Robustness (or generalizability).") == "Robustness."
    assert ragas_eval.core_expected("(only an aside)") == "(only an aside)", "never empty"


def test_ragas_drafting_picks_long_passages_spread_over_the_text_and_estimates_its_cost() -> None:
    from rag.eval import ragas_draft

    pieces = [{"text": ("x" * 400) if i % 2 == 0 else "short"} for i in range(200)]
    chosen = ragas_draft.pick(pieces, limit=10)
    assert len(chosen) == 10 and all(len(p["text"]) >= ragas_draft.MIN_PASSAGE_CHARS for p in chosen)
    assert chosen[0] is pieces[0] and chosen[-1] is not pieces[2], "spread over the text, not the first ten"
    est = ragas_draft.estimate(40, 10, True)
    assert est["written"] == 16 and est["calls"] == 40 * 4 + 16 * 3 + 16 * 3 and est["tokens"]["mid"] > 0


def test_the_ragas_drafting_adapters_answer_through_our_model() -> None:
    from langchain_core.prompt_values import StringPromptValue

    from rag.eval import ragas_draft

    seen: list[str] = []
    llm = ragas_draft.make_llm(lambda system, user: seen.append(user) or '{"ok": 1}')
    out = asyncio.run(llm.agenerate_text(StringPromptValue(text="write a question"), n=2))
    assert [g.text for g in out.generations[0]] == ['{"ok": 1}', '{"ok": 1}'] and seen == ["write a question"] * 2
    thinker = ragas_draft.make_llm(lambda system, user: '<think>hmm</think>\n{"ok": 2}')
    assert thinker.generate_text(StringPromptValue(text="q")).generations[0][0].text == '{"ok": 2}'

    emb = ragas_draft.make_embeddings(lambda texts: [[float(len(t))] for t in texts])
    assert emb.embed_query("abc") == [3.0] and asyncio.run(emb.aembed_documents(["a", "bb"])) == [[1.0], [2.0]]
    assert asyncio.run(emb.embed_text("abcd")) == [4.0], "RAGAS's graph step calls embed_text (needs its run config)"
