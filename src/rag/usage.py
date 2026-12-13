"""Counting what one answer spends outside the chat model (Voyage embedding and rerank tokens), safely when several
answers run at once.

An answer opens `collecting()`; code that calls a provider adds what the provider reported with `add(kind, n)`. The
collector is carried in a context variable, so each answer (each worker thread) counts only its own calls, and a call
made with no collector open costs nothing and changes nothing."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator
from contextvars import ContextVar

_current: ContextVar[dict[str, int] | None] = ContextVar("usage_collector", default=None)
_LOCK = threading.Lock()  # lookups of one answer may run at once and add to the same counts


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
        with _LOCK:
            counts[kind] = counts.get(kind, 0) + int(n)


def voyage_fields(spent: dict[str, int], rerank_price: float | None,
                  embed_price: float | None) -> dict[str, float | int | None]:
    """What one answer spent at Voyage, for its usage record: the tokens, and the dollars when BOTH prices are known
    (prices are USD per million tokens; a missing price means no dollar figure, never a made-up one)."""
    rr, em = int(spent.get("rerank_tokens", 0)), int(spent.get("embed_tokens", 0))
    cost = round((rr * rerank_price + em * embed_price) / 1_000_000, 6) if rerank_price is not None \
        and embed_price is not None else None
    steps = {k: int(v) for k, v in spent.items() if k.startswith("search_") and k.endswith("_ms")}
    return {"rerank_tokens": rr, "embed_tokens": em, "voyage_cost_usd": cost, **steps}  # + time per search step
