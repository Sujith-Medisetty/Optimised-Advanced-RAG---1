"""Experiment 2 pieces: prompt v5, and the system making the first search itself (off unless switched on)."""

from __future__ import annotations

from typing import Any

import pytest

from rag.api.agent import Agent, AgentConfig, Refs
from rag.api.prompts import CURRENT, PROMPTS, system_prompt
from rag.eval import setups
from rag.tools import Tools
from test_api import POLICY, Scripted, as_user, says, upload

QUESTION = "How many days do I have to return physical goods?"


def run_agent(stack: Any, steps: list[Any], question: str = QUESTION, first: bool = True,
              history: list[dict[str, Any]] | None = None) -> tuple[list[dict[str, Any]], Scripted]:
    _, ctx = stack
    alice = as_user(stack, "alice")
    upload(alice, ctx, "policy.md", POLICY)
    tools = Tools(ctx.rag, (), viewer=alice.get("/api/me").json()["user"]["id"])
    model = Scripted(steps)
    agent = Agent(model, AgentConfig(first_search=first))
    out = list(agent.run(question, history or [], tools, Refs()))
    return out, model


def test_prompt_v5_exists_but_v4_stays_the_default_until_an_evaluation_says_otherwise() -> None:
    assert CURRENT["answer"] == "v4"
    v4, v5 = PROMPTS["answer"]["v4"], PROMPTS["answer"]["v5"]
    assert system_prompt(version="v5")[1] == "answer.v5" and system_prompt()[1] == "answer.v4"
    assert "ask for 8 results" in v5 and "ask for 5 or 6 results" in v4
    assert "Stop rule" in v5 and "Make the FIRST search wide" in v5
    assert "I could not confirm" in v5 and "follow-up" in v5 and "no preamble" in v5
    assert "ONLY what your tools return" in v5 and "END of the point" in v5, "the safety and citation rules are kept"
    assert "v5" in setups.BY_KEY["prompt_version"].choices


def test_the_system_makes_the_first_search_and_the_model_answers_in_one_round(stack: Any) -> None:
    out, model = run_agent(stack, [says("Physical goods can be returned within 45 days. [1]")])
    final = next(e for e in out if e["type"] == "final")
    assert final["usage"]["model_calls"] == 1 and final["usage"]["tool_calls"] == 1
    seen = model.seen[0]
    assert any(m.get("role") == "tool" or m.get("type") == "tool" or "45 days" in str(m.get("content")) for m in seen[1:]), \
        "the model's first turn already holds the search results"
    tool_events = [e for e in out if e["type"] == "tool"]
    assert tool_events[0]["name"] == "search_docs" and tool_events[0]["input"]["query"] == QUESTION


def test_without_the_option_the_model_has_to_ask_for_the_search_itself(stack: Any) -> None:
    out, model = run_agent(stack, [says("I do not know.")], first=False)
    final = next(e for e in out if e["type"] == "final")
    assert final["usage"]["tool_calls"] == 0 and not any(e["type"] == "tool" for e in out)
    assert "45 days" not in str(model.seen[0])


@pytest.mark.parametrize("question", ["thanks!", "what can you do"])
def test_short_messages_are_not_searched_for_the_person(stack: Any, question: str) -> None:
    out, _ = run_agent(stack, [says("Glad to help.")], question=question)
    assert not any(e["type"] == "tool" for e in out)


def test_only_the_first_message_of_a_chat_is_searched_for_automatically(stack: Any) -> None:
    history = [{"id": "m1", "role": "user", "text": "hello there friend"},
               {"id": "m2", "role": "assistant", "text": "Hello! Ask me about your files."}]
    out, _ = run_agent(stack, [says("Seven days.")], history=history)
    assert not any(e["type"] == "tool" for e in out)
