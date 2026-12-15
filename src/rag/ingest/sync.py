"""The records an index update works with: a stored chunk (what the manifest keeps for each passage) and the report
of one update (ingest/writer.py). The update logic itself is in writer.py; tests/reference.py holds a small
in-memory reference implementation that the tests check the writer against."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StoredChunk:
    chunk_id: str
    content_hash: str
    embed_key: str
    text: str
    section_path: tuple[str, ...]
    kinds: tuple[str, ...]
    ordinal: int
    page_start: int | None
    page_end: int | None
    start_line: int
    end_line: int
    overlap_before: str
    language: str | None = None


@dataclass(frozen=True)
class UpdateReport:
    kept: int
    added: int
    removed: int
    embedded: int  # texts actually sent to the embedding API
    cache_hits: int  # added/re-embedded chunks served from the cache (free)
    reembedded_in_place: int  # kept chunks whose context (title/section) changed
    full_reindex: bool
    reason: str
