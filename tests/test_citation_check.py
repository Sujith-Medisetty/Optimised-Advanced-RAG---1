"""The answer's own citation check (Settings: Check citations before showing an answer): one more call to the chat
model judges each sentence's citations, and each sentence keeps only those that back it (api/sentences.place)."""

from __future__ import annotations

import json
import time
from typing import Any

import pytest

from rag.api import agent as agent_mod
from rag.api.agent import ToolCall
from rag.api.sentences import place, units
from test_api import POLICY, LLMTurn, Scripted, as_user, calls, events, says, upload


def keeping(*per_sentence: set[int]) -> Any:
    return lambda i, n: n in per_sentence[i]


def test_a_decline_loses_the_citations_that_only_show_what_was_searched() -> None:
    text = "I couldn't find market news [1][2]. Your files cover budgets and FX rates [3]."
    assert place(text, keeping(set(), set())) == ("I couldn't find market news. Your files cover budgets and FX rates.",
                                                  3)


def test_a_wrong_citation_goes_from_its_own_sentence_only_and_commentary_loses_its_citation() -> None:
    text = "Bingley rents Netherfield [1]. Darcy is proud [1][2]. So her envy is really fear [3]."
    assert place(text, keeping({1}, {2}, set())) == (
        "Bingley rents Netherfield [1]. Darcy is proud [2]. So her envy is really fear.", 2)


def test_a_group_at_the_end_of_a_paragraph_is_shared_out_to_the_sentences_it_backs() -> None:
    text = "- Jane trusts the letter. Later she doubts Caroline [4][5].\n- Next item [6]."
    assert [u.refs for u in units(text)] == [[4, 5], [4, 5], [6]]
    assert place(text, keeping({4}, {5}, {6})) == (
        "- Jane trusts the letter [4]. Later she doubts Caroline [5].\n- Next item [6].", 2)
    assert place(text, keeping({4, 5}, {4, 5}, {6})) == (text, 0), "both back both: written as it was"


def test_a_sentence_combining_two_passages_keeps_both() -> None:
    text = "The budget rose to $1,859 from $1,709 [1][2], an increase of $150."
    assert place(text, keeping({1, 2})) == (text, 0)


def test_citations_after_the_full_stop_abbreviations_and_code() -> None:
    text = "Mr. Darcy left in 1.5 days. [1] He wrote `argv[1]` twice. [2]\n```\nx[2] = 1. Next[3]\n```\nDone [2]."
    assert [u.text for u in units(text)] == ["Mr. Darcy left in 1.5 days.", "He wrote argv twice.", "Done."]
    assert place(text, keeping({1}, set(), {2})) == (
        "Mr. Darcy left in 1.5 days. [1] He wrote `argv[1]` twice.\n```\nx[2] = 1. Next[3]\n```\nDone [2].", 1)


def test_an_unbacked_sentence_before_a_backed_one_still_reads_as_covered() -> None:
    # a citation cannot be written as "none": the documented limit of placing citations without changing words
    text = "So her envy is really fear. She refused Darcy [1]."
    assert place(text, keeping(set(), {1}))[0] == text


# ------------------------------------------------------------------------------------------- in a chat
ANSWER = "Physical goods can be returned within 45 days of delivery [1]. So the policy is generous [1]."


def verdict(m: list[dict[str, Any]], a: bool) -> LLMTurn:
    return LLMTurn(json.dumps({"sentences": [{"s": 1, "label": "supported", "helps": {"1": True}},
                                             {"s": 2, "label": "unsupported", "helps": {"1": False}}]}),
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
    assert "S2: So the policy is generous." in sent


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
    # G9: the late reply is not waited for, but its tokens still reach the person's daily count when it comes
    _, ctx = stack
    alice = next(u.id for u in ctx.db.users() if u.email.startswith("alice"))
    deadline = time.time() + 8
    while ctx.db.chat_use(alice, 0)[1] < 120 + 180 + 460 and time.time() < deadline:
        time.sleep(0.05)
    assert ctx.db.chat_use(alice, 0)[1] == 120 + 180 + 460  # the search call, the answer, the late check


def test_with_the_setting_off_there_is_no_extra_call(stack: Any) -> None:
    final, fake = chat(stack, verdict, on=False)
    assert final["text"] == ANSWER and "citation_check" not in final["usage"] and final["usage"]["model_calls"] == 2
    assert len(fake.steps) == 1  # the check's reply was never asked for


def test_only_citations_that_stop_covering_a_sentence_are_counted_as_taken_out() -> None:
    # a heading the judge calls "not a claim" still reads as covered by the group after it: nothing changed, 0
    assert place("**Jane.** She trusts the letter [4][5].", keeping(set(), {4, 5}))[1] == 0
    assert place("Rent rose. Pay fell [1]. Tax held [2].", keeping({1}, set(), {2})) == (
        "Rent rose [1]. Pay fell. Tax held [2].", 1)


def test_a_check_cut_off_at_the_output_limit_says_so(stack: Any) -> None:
    """PR8: a reasoning model that spends its whole output limit thinking returns no verdict; the error says why."""
    final, _ = chat(stack, lambda m, a: LLMTurn("", [], {"input_tokens": 400, "output_tokens": 4096},
                                                meta={"finish_reason": "length"}))
    assert final["text"] == ANSWER and "cut off at the output limit" in final["usage"]["citation_check"]["error"]


@pytest.mark.parametrize(("model", "expected"), [("DeepSeek-Flash", "none"), ("MiniMax-M3.1-Flash", "low")])
def test_the_check_skips_thinking_where_the_model_may(stack: Any, model: str, expected: str) -> None:
    """The check runs without thinking on a model that allows it (same verdicts, about 20x faster on DeepSeek-Flash);
    a model that always thinks keeps the person's level. (Only admins may use an OpenAI-compatible server.)"""
    _, ctx = stack
    admin = as_user(stack, "admin")
    upload(admin, ctx, "refunds.md", POLICY, "company")
    assert admin.put("/api/settings/user", json={"values": {
        "model_provider": "openai_compatible", "base_url": "https://api.minimax.io/v1", "model_name": model,
        "api_key": "sk-test-key-123456", "thinking_effort": "low"}}).status_code == 200
    ctx.agent.cfg.check_citations = True
    main = Scripted([calls(ToolCall("t1", "search_docs", {"query": "refund window"})), says(ANSWER)])
    checker = Scripted([verdict])
    efforts: dict[str, str] = {}

    def factory(setup: Any, name: Any) -> Any:
        checking = setup.max_output_tokens >= ROOM_TO_THINK
        efforts["check" if checking else "answer"] = setup.thinking_effort
        return checker if checking else main

    from rag.api.models import ROOM_TO_THINK

    ctx.agent.factory = factory
    events(admin.post("/api/chat", json={"message": "What is the refund window?"}))
    assert efforts == {"answer": "low", "check": expected}
    assert len(checker.seen) == 1


def test_the_check_gets_room_to_think_beyond_the_answer_limit(stack: Any) -> None:
    """PR8: the check runs on the person's model with the judge's output room (16,000), the answer on its own limit."""
    from rag.api.models import ROOM_TO_THINK

    _, ctx = stack
    upload(as_user(stack, "admin"), ctx, "refunds.md", POLICY, "company")
    bob = as_user(stack, "bob")
    assert bob.put("/api/settings/user", json={"values": {"api_key": "sk-" "ant-api03-FAKE-KEY-123456",
                                                         "model_name": "m"}}).status_code == 200
    ctx.agent.cfg.check_citations = True
    main = Scripted([calls(ToolCall("t1", "search_docs", {"query": "refund window"})), says(ANSWER)])
    checker = Scripted([verdict])
    built: list[int] = []

    def factory(setup: Any, name: Any) -> Any:
        built.append(setup.max_output_tokens)
        return checker if setup.max_output_tokens >= ROOM_TO_THINK else main

    ctx.agent.factory = factory
    evs = events(bob.post("/api/chat", json={"message": "What is the refund window?"}))
    final = next(e for e in evs if e["type"] == "final")
    assert sorted(built) == [4096, ROOM_TO_THINK]
    assert final["usage"]["citation_check"]["removed"] == 1 and len(checker.seen) == 1
