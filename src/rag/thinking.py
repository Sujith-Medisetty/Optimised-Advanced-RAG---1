"""Reasoning models put their thinking in the reply. Every place that reads a model's reply removes it the same way."""

from __future__ import annotations

import re

_THINK = re.compile(r"<think(ing)?>.*?</think(ing)?>", re.S | re.I)
_THINK_END = re.compile(r"</think(ing)?>", re.I)
_THINK_OPEN = re.compile(r"<think(ing)?>", re.I)
_PARTIAL_TAG = re.compile(r"<[^<>]{0,9}$")


def strip_thinking(text: str) -> str:
    """The text without a reasoning model's thinking: <think>...</think> blocks, and everything before a lone
    closing tag (some servers drop the opening one). Text with no such tags is returned unchanged."""
    out = _THINK.sub("", text)
    if (end := _THINK_END.search(out)) is not None:
        out = out[end.end():]
    return out.lstrip() if out != text else text


def shown_so_far(text: str) -> str:
    """What a reader sees of a reply still being written: finished thinking blocks removed, an unfinished one (opened,
    not yet closed) cut off, and a tag still arriving ("<thi") left out. A server that drops the opening tag cannot be
    told apart until the closing one arrives: its thinking counts as shown."""
    out = strip_thinking(text)
    if (start := _THINK_OPEN.search(out)) is not None:
        out = out[:start.start()]
    return _PARTIAL_TAG.sub("", out)
