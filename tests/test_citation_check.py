"""The answer's own citation check (Settings: Check citations before showing an answer): one more call to the chat
model judges each citation, and a citation that does not back its sentence is taken out of that sentence only."""

from __future__ import annotations

import json
import time
from typing import Any

import pytest

from rag.api import agent as agent_mod
from rag.api.agent import ToolCall, keep_backing_citations
from test_api import POLICY, LLMTurn, Scripted, as_user, calls, events, says, upload


def st(text: str, refs: list[int], label: str, helps: dict[int, bool]) -> dict[str, Any]:
    return {"text": text, "refs": refs, "label": label, "helps": {str(n): v for n, v in helps.items()}}


def test_a_decline_loses_the_citations_that_only_show_what_was_searched() -> None:
    text = "I couldn't find market news [1][2]. Your files cover budgets and FX rates [3]."
    out = keep_backing_citations(text, [st("I couldn't find market news", [1, 2], "not_claim", {1: False, 2: False}),
                                        st("Your files cover budgets and FX rates", [3], "not_claim", {3: False})],
                                 {1, 2, 3})
    assert out == ("I couldn't find market news. Your files cover budgets and FX rates.", 3)


def test_a_wrong_citation_goes_from_its_own_sentence_only_and_commentary_loses_its_citation() -> None:
    text = "Bingley rents Netherfield [1]. Darcy is proud [1][2]. So her envy is really fear [3]."
    out = keep_backing_citations(text, [st("Bingley rents Netherfield", [1], "supported", {1: True}),
                                        st("Darcy is proud", [1, 2], "supported", {1: False, 2: True}),
                                        st("So her envy is really fear", [3], "unsupported", {3: False})],
                                 {1, 2, 3})
    assert out == ("Bingley rents Netherfield [1]. Darcy is proud [2]. So her envy is really fear.", 2)


def test_a_sentence_combining_two_passages_keeps_both() -> None:
    text = "The budget rose to $1,859 from $1,709 [1][2], an increase of $150."
    statements = [st("The budget rose to $1,859 from $1,709", [1, 2], "supported", {1: True, 2: True}),
                  st("an increase of $150", [], "derived", {})]
    assert keep_backing_citations(text, statements, {1, 2}) == (text, 0)


def test_lists_spaced_groups_code_and_unchecked_numbers() -> None:
    text = "- K-03: 24 months [1] [2]\n- See `argv[1]` and [4]\n```\nx[2]\n```\nDone [2]."
    out = keep_backing_citations(text, [st("K-03: 24 months", [1, 2], "supported", {1: True, 2: False}),
                                        st("Done", [2], "unsupported", {2: False})], {1, 2})
    # [4] had no passage text to check, so it stays; code is never touched
    assert out == ("- K-03: 24 months [1]\n- See `argv[1]` and [4]\n```\nx[2]\n```\nDone.", 2)


def test_a_reworded_statement_falls_back_to_whether_the_passage_backs_anything() -> None:
    text = "Elizabeth refuses Darcy at Hunsford [1][3]."
    statements = [st("Elizabeth turned down Mr Darcy's proposal", [1, 3], "supported", {1: True, 3: False})]
    assert keep_backing_citations(text, statements, {1, 3}) == ("Elizabeth refuses Darcy at Hunsford [1].", 1)


# ------------------------------------------------------------------------------------------- in a chat
ANSWER = "Physical goods can be returned within 45 days of delivery [1]. So the policy is generous [1]."


def verdict(m: list[dict[str, Any]], a: bool) -> LLMTurn:
    return LLMTurn(json.dumps({"statements": [
        st("Physical goods can be returned within 45 days of delivery", [1], "supported", {1: True}),
        st("So the policy is generous", [1], "unsupported", {1: False})]}),
        [], {"input_tokens": 400, "output_tokens": 60})


def chat(stack: Any, check: Any, on: bool = True) -> tuple[dict[str, Any], Scripted]:
    _, ctx = stack
    upload(as_user(stack, "admin"), ctx, "refunds.md", POLICY, "company")
    ctx.agent.cfg.check_citations = on
    ctx.agent.llm = fake = Scripted([calls(ToolCall("t1", "search_docs", {"query": "refund window"})), says(ANSWER),
                                     check])
    evs = events(as_user(stack, "alice").post("/api/chat", json={"message": "What is the refund window?"}))
    return next(e for e in evs if e["type"] == "final"), fake


def test_the_chat_shows_only_citations_that_back_their_sentence(stack: Any) -> None:
    final, fake = chat(stack, verdict)
    assert final["text"] == "Physical goods can be returned within 45 days of delivery [1]. So the policy is generous."
    assert [s["n"] for s in final["sources"]] == [1]
    u = final["usage"]
    assert u["citation_check"]["removed"] == 1 and u["model_calls"] == 3
    assert u["timeline"][-1]["action"] == "citation check" and u["input_tokens"] == 100 + 150 + 400
    sent = json.dumps(fake.seen[-1])
    assert "Passages the answer cites" in sent and "45 days of delivery for a full refund" in sent


def test_a_failed_or_slow_check_changes_nothing(stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    final, _ = chat(stack, lambda m, a: RuntimeError("provider down"))
    assert final["text"] == ANSWER and final["usage"]["citation_check"]["removed"] == 0
    assert final["usage"]["citation_check"]["error"]


def test_a_check_slower_than_the_limit_keeps_every_citation(stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agent_mod, "CITATION_CHECK_SECONDS", 0.3)

    def slow(m: list[dict[str, Any]], a: bool) -> LLMTurn:
        time.sleep(1.5)
        return verdict(m, a)

    started = time.monotonic()
    final, _ = chat(stack, slow)
    assert final["text"] == ANSWER and "no reply within" in final["usage"]["citation_check"]["error"]
    assert time.monotonic() - started < 10


def test_with_the_setting_off_there_is_no_extra_call(stack: Any) -> None:
    final, fake = chat(stack, verdict, on=False)
    assert final["text"] == ANSWER and "citation_check" not in final["usage"] and final["usage"]["model_calls"] == 2
    assert len(fake.steps) == 1  # the check's reply was never asked for
