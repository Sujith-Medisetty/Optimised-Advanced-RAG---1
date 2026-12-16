"""Claude's prompt caching in the chat: the instructions carry a cache marker, and every model call asks for automatic
caching of the growing conversation (Claude's "robust combination for agent loops"). Offline: a scripted fake model."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGenerationChunk

from rag.api.agent import ToolCall
from test_api import POLICY, Scripted, as_user, calls, events, says, upload


class Recording(Scripted):
    """The fake model, recording the extra arguments of each call; `claude` makes it pass as Claude."""

    claude: bool = False
    extras: list[dict[str, Any]] = []

    @property
    def _llm_type(self) -> str:
        return "anthropic-chat" if self.claude else "scripted"

    def _stream(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None,
                **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        self.extras.append(dict(kwargs))
        yield from super()._stream(messages, stop, run_manager, **kwargs)


@pytest.mark.parametrize("claude", [True, False])
def test_claude_is_asked_to_cache_the_growing_conversation_on_every_call(stack: Any, claude: bool) -> None:
    """Claude gets automatic caching on each call (the conversation up to its last block, read back by the next call)
    on top of the marker on the instructions; other providers are sent neither (they cache by themselves)."""
    _, ctx = stack
    upload(as_user(stack, "admin"), ctx, "refunds.md", POLICY, "company")
    bob = as_user(stack, "bob")
    assert bob.put("/api/settings/user", json={"values": {"api_key": "sk-" "ant-api03-FAKE-KEY-123456",
                                                         "model_name": "m"}}).status_code == 200
    model = Recording([calls(ToolCall("t1", "search_docs", {"query": "refund window"})),
                       says("Refunds are accepted within 30 days [1].")])
    model.claude, model.extras = claude, []
    ctx.agent.factory = lambda setup, name: model
    evs = events(bob.post("/api/chat", json={"message": "What is the refund window?"}))
    assert any(e["type"] == "final" for e in evs) and len(model.extras) == 2
    expected = {"cache_control": {"type": "ephemeral"}} if claude else {}
    assert all({k: v for k, v in x.items() if k == "cache_control"} == expected for x in model.extras)
