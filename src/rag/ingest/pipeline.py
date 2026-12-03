"""One call from Markdown to chunks: normalize -> split into units -> chunk."""

from __future__ import annotations

from dataclasses import dataclass, field

from rag.config import Settings
from rag.ingest.chunker import Chunk, ChunkerConfig, chunk_units
from rag.ingest.diff import DiffPolicy
from rag.ingest.normalize import NormalizeConfig, normalize_markdown
from rag.ingest.units import split_units


@dataclass(frozen=True)
class IngestConfig:
    normalize: NormalizeConfig = field(default_factory=NormalizeConfig)
    chunker: ChunkerConfig = field(default_factory=ChunkerConfig)


def chunk_markdown(markdown: str, cfg: IngestConfig | None = None) -> list[Chunk]:
    cfg = cfg or IngestConfig()
    doc = normalize_markdown(markdown, cfg.normalize)
    return chunk_units(split_units(doc), cfg.chunker)


def ingest_config(s: Settings) -> IngestConfig:
    return IngestConfig(
        normalize=NormalizeConfig(
            dehyphenate=s.normalize_dehyphenate,
            join_wrapped_lines=s.normalize_join_wrapped_lines,
            drop_html_comments=s.normalize_drop_html_comments,
            strip_repeated_lines=s.normalize_strip_repeated_lines,
            repeat_min_count=s.normalize_repeat_min_count,
            merge_across_breaks=s.normalize_merge_across_breaks,
        ),
        chunker=ChunkerConfig(
            target_tokens=s.chunk_target_tokens,
            max_tokens=s.chunk_max_tokens,
            min_tokens=s.chunk_min_tokens,
            overlap_ratio=s.chunk_overlap_ratio,
            merge_tail=s.chunk_merge_tail,
            version=s.chunker_version,
        ),
    )


def diff_policy(s: Settings) -> DiffPolicy:
    return DiffPolicy(s.diff_max_changed_ratio, s.diff_max_edit_distance)
