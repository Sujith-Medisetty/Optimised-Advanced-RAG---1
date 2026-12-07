"""Counting what one answer spends outside the chat model (Voyage embedding and rerank tokens), safely when several
answers run at once.

An answer opens `collecting()`; code that calls a provider adds what the provider reported with `add(kind, n)`. The
collector is carried in a context variable, so each answer (each worker thread) counts only its own calls, and a call
made with no collector open costs nothing and changes nothing."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from contextvars import ContextVar

_current: ContextVar[dict[str, int] | None] = ContextVar("usage_collector", default=None)


@contextlib.contextmanager
def collecting() -> Iterator[dict[str, int]]:
    counts: dict[str, int] = {}
    token = _current.set(counts)
    try:
        yield counts
    finally:
        _current.reset(token)


def add(kind: str, n: int) -> None:
    counts = _current.get()
    if counts is not None and n:
        counts[kind] = counts.get(kind, 0) + int(n)
