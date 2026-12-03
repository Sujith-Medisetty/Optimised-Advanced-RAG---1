"""Shared contracts. Every vendor choice sits behind one of these, so swapping Voyage, Docling, Qdrant etc.
is a configuration change, not a rewrite. (Index and reranker contracts live next to their implementations in
rag.index and rag.search.)"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class ParsedDocument:
    """What every parser returns: Markdown plus provenance. Parsers never return chunks."""

    markdown: str
    parser: str
    parser_version: str  # includes the settings that affect output, so config changes bust the cache
    pages: int | None = None
    meta: dict[str, Any] = field(default_factory=dict)


class ParserError(Exception):
    """Raised when a parser cannot convert a file. The router may fall back to another parser."""


class Parser(Protocol):
    """Turns a file into Markdown. Local (Docling) and managed (Azure, LlamaParse) parsers all
    implement this, so they are interchangeable and selectable from configuration."""

    name: str
    version: str

    def supports(self, path: Path) -> bool: ...
    def parse(self, path: Path) -> ParsedDocument: ...


class EmbeddingError(Exception):
    """Raised when an embedding provider cannot produce vectors (after retries)."""


class Embedder(Protocol):
    """Turns text into vectors. `model` + `version` are part of every embedding cache key, so changing
    either triggers a deliberate re-embed. Documents and queries are embedded differently by most
    retrieval models, hence two methods."""

    model: str
    version: str

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...
