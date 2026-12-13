"""Reasoning models put their thinking in the reply. Every place that reads a model's reply removes it the same way."""

from __future__ import annotations

import re

_THINK = re.compile(r"<think(ing)?>.*?</think(ing)?>", re.S | re.I)
_THINK_END = re.compile(r"</think(ing)?>", re.I)


def strip_thinking(text: str) -> str:
    """The text without a reasoning model's thinking: <think>...</think> blocks, and everything before a lone
    closing tag (some servers drop the opening one). Text with no such tags is returned unchanged."""
    out = _THINK.sub("", text)
    if (end := _THINK_END.search(out)) is not None:
        out = out[end.end():]
    return out.lstrip() if out != text else text
