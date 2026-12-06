"""Embedding request throttle: keeps a bulk backfill under a provider's requests-per-minute limit."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence

from rag.interfaces import Embedder


class RateLimitedEmbedder:
    """Wraps any embedder; spaces calls so that at most `max_rpm` requests are made per minute."""

    def __init__(
        self,
        inner: Embedder,
        max_rpm: int,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_rpm <= 0:
            raise ValueError("max_rpm must be positive")
        self._inner, self._interval = inner, 60.0 / max_rpm
        self._clock, self._sleep = clock, sleep
        self._next_at = 0.0
        self._lock = threading.Lock()
        self.model, self.version = inner.model, inner.version
        self.waited_seconds = 0.0

    @property
    def dimension(self) -> int:
        return self._inner.dimension

    @property
    def preferred_batch(self) -> int:
        return int(getattr(self._inner, "preferred_batch", 1 << 30))

    def _throttle(self) -> None:
        with self._lock:
            now = self._clock()
            wait = max(0.0, self._next_at - now)
            self._next_at = max(now, self._next_at) + self._interval
        if wait:
            self.waited_seconds += wait
            self._sleep(wait)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self._throttle()
        return self._inner.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._inner.embed_query(text)  # interactive queries are never delayed
