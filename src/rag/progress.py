"""Live progress from deep inside a long step (parsing a big file, embedding many passages) to whoever is watching.

The worker that runs a file installs a sink for the duration of the job; slow code calls `report(stage, ...)` with
plain facts ("done": 12, "total": 62, "waiting": "Voyage rate limit: next try in 23 s"). Nothing is installed in the CLI
or in tests, and then `report` does nothing, so library code never needs to know who is listening."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from typing import Any

Sink = Callable[..., None]
_sink: ContextVar[Sink | None] = ContextVar("rag_progress_sink", default=None)


@contextmanager
def using(sink: Sink | None) -> Iterator[None]:
    token = _sink.set(sink)
    try:
        yield
    finally:
        _sink.reset(token)


def report(stage: str, **detail: Any) -> None:
    """Tell the watcher about `stage`. A value of None removes that key. Never raises: progress must not break work."""
    sink = _sink.get()
    if sink is None:
        return
    with suppress(Exception):  # a broken progress display must never fail an ingest
        sink(stage, **detail)
