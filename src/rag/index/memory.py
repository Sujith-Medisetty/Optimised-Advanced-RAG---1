"""In-memory reference index: exact dense search (cosine), BM25 sparse search with collection-wide IDF.

It defines the behaviour every other index must match. Brute force is fine up to ~100k chunks; beyond that
use Qdrant.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from rag.index.base import ChunkRecord, Hit, SearchFilter, matches
from rag.index.text import SparseVector


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class InMemoryIndex:
    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self._records: dict[str, ChunkRecord] = {}
        self._payloads: dict[str, dict[str, Any]] = {}
        self._df: dict[int, int] = defaultdict(int)  # term id -> number of chunks containing it

    # ----------------------------------------------------------------------------- writes
    def upsert(self, records: Sequence[ChunkRecord]) -> None:
        for r in records:
            if len(r.dense) != self.dimension:
                raise ValueError(f"vector has {len(r.dense)} dims, index expects {self.dimension}")
            if r.chunk_id in self._records:
                self._forget(r.chunk_id)
            self._records[r.chunk_id] = r
            self._payloads[r.chunk_id] = {**r.payload, "ordinal": r.ordinal}
            for t in r.sparse.indices:
                self._df[t] += 1

    def _forget(self, chunk_id: str) -> None:
        old = self._records.pop(chunk_id)
        self._payloads.pop(chunk_id, None)
        for t in old.sparse.indices:
            self._df[t] -= 1
            if self._df[t] <= 0:
                del self._df[t]

    def update_payload(self, updates: Mapping[str, Mapping[str, Any]]) -> None:
        for cid, partial in updates.items():
            if cid in self._payloads:
                self._payloads[cid].update(partial)

    def set_doc_payload(self, doc_id: str, payload: Mapping[str, Any]) -> None:
        for cid, r in self._records.items():
            if r.doc_id == doc_id:
                self._payloads[cid].update(payload)

    def doc_ids(self) -> set[str]:
        return {r.doc_id for r in self._records.values()}

    def delete(self, chunk_ids: Sequence[str]) -> None:
        for cid in chunk_ids:
            if cid in self._records:
                self._forget(cid)

    # ------------------------------------------------------------------------------ reads
    def _hit(self, cid: str, score: float) -> Hit:
        r = self._records[cid]
        payload = self._payloads[cid]
        ordinal = int(payload.get("ordinal", r.ordinal))
        return Hit(cid, r.doc_id, ordinal, r.text, score, dict(payload))

    def _candidates(self, flt: SearchFilter | None) -> list[str]:
        return [cid for cid, r in self._records.items() if matches(self._payloads[cid], r.doc_id, flt)]

    def search_dense(self, vector: Sequence[float], flt: SearchFilter | None, limit: int) -> list[Hit]:
        scored = [(cid, _cosine(vector, self._records[cid].dense)) for cid in self._candidates(flt)]
        scored.sort(key=lambda t: (-t[1], t[0]))
        return [self._hit(cid, s) for cid, s in scored[:limit]]

    def search_sparse(self, vector: SparseVector, flt: SearchFilter | None, limit: int) -> list[Hit]:
        n = len(self._records)
        idf = {t: math.log(1 + (n - self._df.get(t, 0) + 0.5) / (self._df.get(t, 0) + 0.5)) for t in vector.indices}
        q = vector.as_dict()
        scored: list[tuple[str, float]] = []
        for cid in self._candidates(flt):
            d = self._records[cid].sparse.as_dict()
            s = sum(q[t] * d[t] * idf[t] for t in q if t in d)
            if s > 0:
                scored.append((cid, s))
        scored.sort(key=lambda t: (-t[1], t[0]))
        return [self._hit(cid, s) for cid, s in scored[:limit]]

    def get(self, chunk_ids: Sequence[str]) -> list[Hit]:
        return [self._hit(c, 0.0) for c in chunk_ids if c in self._records]

    def neighbors(self, doc_id: str, ordinals: Sequence[int]) -> list[Hit]:
        wanted = set(ordinals)
        hits = [self._hit(cid, 0.0) for cid, r in self._records.items()
                if r.doc_id == doc_id and int(self._payloads[cid].get("ordinal", r.ordinal)) in wanted]
        return sorted(hits, key=lambda h: h.ordinal)

    def chunk_ids(self, doc_id: str) -> set[str]:
        return {cid for cid, r in self._records.items() if r.doc_id == doc_id}

    def count(self) -> int:
        return len(self._records)
