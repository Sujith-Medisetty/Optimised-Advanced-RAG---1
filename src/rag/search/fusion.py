"""Reciprocal Rank Fusion: merge several ranked lists into one by RANK, never by raw score.

Dense (cosine) and keyword (BM25) scores live on different scales, so adding them is meaningless. RRF gives
each chunk 1/(k + rank) from every list that contains it and sums the contributions, so a chunk ranked high
by either search rises, and one ranked high by both rises the most. `k` (default 60, the usual value)
flattens the curve; per-list weights let one retriever count more than another.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from rag.index.base import Hit


@dataclass(frozen=True)
class Fused:
    hit: Hit
    score: float
    ranks: Mapping[str, int] = field(default_factory=dict)  # retriever name -> 1-based rank
    raw: Mapping[str, float] = field(default_factory=dict)  # retriever name -> its own score


def rrf(
    lists: Mapping[str, Sequence[Hit]],
    k: int = 60,
    weights: Mapping[str, float] | None = None,
) -> list[Fused]:
    if k <= 0:
        raise ValueError("k must be positive")
    weights = weights or {}
    scores: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}
    raws: dict[str, dict[str, float]] = {}
    first: dict[str, Hit] = {}
    for name, hits in lists.items():
        w = weights.get(name, 1.0)
        seen: set[str] = set()
        rank = 0
        for hit in hits:
            if hit.chunk_id in seen:  # a retriever must not count one chunk twice
                continue
            seen.add(hit.chunk_id)
            rank += 1
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + w / (k + rank)
            ranks.setdefault(hit.chunk_id, {})[name] = rank
            raws.setdefault(hit.chunk_id, {})[name] = hit.score
            first.setdefault(hit.chunk_id, hit)
    order = sorted(scores, key=lambda cid: (-scores[cid], min(ranks[cid].values()), cid))
    return [Fused(first[cid], scores[cid], ranks[cid], raws[cid]) for cid in order]
