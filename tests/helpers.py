"""Shared test helpers (importable from any test file)."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence


class FakeEmbedder:
    """Deterministic stand-in for an embedding API that counts how much it is asked to embed."""

    model = "fake-embed"
    version = "1"
    dimension = 8

    def __init__(self) -> None:
        self.calls = 0
        self.texts_embedded = 0

    @staticmethod
    def _vec(text: str) -> list[float]:
        return [b / 255 for b in hashlib.sha256(text.encode("utf-8")).digest()[:8]]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        self.texts_embedded += len(texts)
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def scale(n: int) -> int:
    """Number of randomized examples. Set RAG_PROP_SCALE=5 (or more) for a long soak run."""
    return max(1, int(n * float(os.getenv("RAG_PROP_SCALE", "1"))))
