"""Qdrant index: dense vectors + sparse (BM25-style, IDF applied by Qdrant) vectors in one collection.

Talks to a Qdrant SERVER (`url=`). There is deliberately no embedded mode: the Python-only local mode is a
different implementation from the real engine, so only the server is tested and used. Point ids are chunk UUIDs.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping, Sequence
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client import models as m

from rag.index.base import PUBLIC, SHARED, ChunkRecord, Hit, SearchFilter
from rag.index.text import SparseVector

DENSE, SPARSE = "dense", "sparse"
KEYWORD_FIELDS = ("doc_id", "product", "doc_version", "doc_type", "kinds", "path_prefixes",
                  "acl_groups", "owner_id", "content_hash", "source_kind")


def _pid(chunk_id: str) -> str:
    return str(uuid.UUID(chunk_id))


def _cid(point_id: Any) -> str:
    return uuid.UUID(str(point_id)).hex


def _flt(f: SearchFilter | None) -> m.Filter | None:
    if f is None or f.is_empty():
        return None
    must: list[m.Condition] = []

    def any_of(key: str, values: Sequence[str] | None) -> None:
        if values is not None:
            must.append(m.FieldCondition(key=key, match=m.MatchAny(any=list(values))))

    any_of("doc_id", f.doc_ids)
    any_of("product", f.products)
    any_of("doc_version", f.doc_versions)
    any_of("doc_type", f.doc_types)
    any_of("kinds", f.kinds)
    any_of("source_kind", f.source_kinds)
    if f.path_prefix is not None:
        must.append(m.FieldCondition(key="path_prefixes", match=m.MatchValue(value=f.path_prefix.rstrip("/"))))
    if f.acl_groups is not None:  # mirrors rag.index.base.visible
        shared = m.Filter(must=[
            m.FieldCondition(key="owner_id", match=m.MatchValue(value=SHARED)),
            m.FieldCondition(key="acl_groups", match=m.MatchAny(any=[PUBLIC, *f.acl_groups])),
        ])
        own: list[m.Condition] = [shared]
        if f.viewer:
            own.append(m.FieldCondition(key="owner_id", match=m.MatchValue(value=f.viewer)))
        must.append(m.Filter(should=own))
    return m.Filter(must=must)


class QdrantIndex:
    def __init__(
        self,
        dimension: int,
        collection: str = "chunks",
        url: str | None = None,
        api_key: str | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        self.dimension = dimension
        self._collection = collection
        if client is not None:
            self._c = client
        elif url:
            self._c = QdrantClient(url=url, api_key=api_key or None, timeout=30)
        else:
            raise ValueError("QdrantIndex needs a server url (there is no embedded mode)")
        try:
            self._ensure_collection()
        except ValueError:
            raise
        except Exception as exc:
            raise RuntimeError(f"cannot reach the Qdrant server at {url or 'the given client'}: {exc}. "
                               "Start it, or set QDRANT_BIN and QDRANT_CONFIG so the app starts a local "
                               "one when it launches.") from exc

    def _ensure_collection(self) -> None:
        if self._c.collection_exists(self._collection):
            info = self._c.get_collection(self._collection)
            params = info.config.params.vectors
            size = params[DENSE].size if isinstance(params, dict) else getattr(params, "size", None)
            if size != self.dimension:
                raise ValueError(
                    f"collection '{self._collection}' has {size}-dim vectors but the embedder produces "
                    f"{self.dimension}. Use a new collection (or re-index) when changing embedding model."
                )
            return
        self._c.create_collection(
            self._collection,
            vectors_config={DENSE: m.VectorParams(size=self.dimension, distance=m.Distance.COSINE)},
            sparse_vectors_config={SPARSE: m.SparseVectorParams(modifier=m.Modifier.IDF)},
        )
        for field_name in KEYWORD_FIELDS:  # payload indexes keep filtered search fast
            self._c.create_payload_index(self._collection, field_name, m.PayloadSchemaType.KEYWORD)

    # ------------------------------------------------------------------------------ writes
    def upsert(self, records: Sequence[ChunkRecord]) -> None:
        points = []
        for r in records:
            if len(r.dense) != self.dimension:
                raise ValueError(f"vector has {len(r.dense)} dims, index expects {self.dimension}")
            payload = {**r.payload, "chunk_id": r.chunk_id, "doc_id": r.doc_id, "ordinal": r.ordinal,
                       "text": r.text}
            points.append(m.PointStruct(
                id=_pid(r.chunk_id),
                vector={DENSE: list(r.dense),
                        SPARSE: m.SparseVector(indices=list(r.sparse.indices), values=list(r.sparse.values))},
                payload=payload,
            ))
        for i in range(0, len(points), 256):
            self._c.upsert(self._collection, points[i:i + 256], wait=True)

    def update_payload(self, updates: Mapping[str, Mapping[str, Any]]) -> None:
        """Batched: chunks that get the same change share one operation, and up to 256 operations go in one call
        (a one-line edit near the top of a long file renumbers thousands of chunks)."""
        same: dict[str, tuple[dict[str, Any], list[m.ExtendedPointId]]] = {}
        for cid, partial in updates.items():
            key = json.dumps(partial, sort_keys=True, default=str)
            same.setdefault(key, (dict(partial), []))[1].append(_pid(cid))
        ops = [m.SetPayloadOperation(set_payload=m.SetPayload(payload=payload, points=points))
               for payload, points in same.values()]
        for i in range(0, len(ops), 256):
            self._c.batch_update_points(self._collection, ops[i:i + 256], wait=True)

    def set_doc_payload(self, doc_id: str, payload: Mapping[str, Any]) -> None:
        flt = m.Filter(must=[m.FieldCondition(key="doc_id", match=m.MatchValue(value=doc_id))])
        self._c.set_payload(self._collection, dict(payload), points=flt, wait=True)

    def doc_ids(self) -> set[str]:
        return {str(p.payload["doc_id"]) for p in self._scroll(None, with_payload=["doc_id"]) if p.payload}

    def delete(self, chunk_ids: Sequence[str]) -> None:
        if chunk_ids:
            self._c.delete(self._collection, m.PointIdsList(points=[_pid(c) for c in chunk_ids]), wait=True)

    # ------------------------------------------------------------------------------- reads
    @staticmethod
    def _hit(point: Any, score: float | None = None) -> Hit:
        p = dict(point.payload or {})
        text = p.pop("text", "")
        doc_id = p.pop("doc_id", "")
        ordinal = int(p.get("ordinal", 0))
        p.pop("chunk_id", None)
        s = score if score is not None else getattr(point, "score", 0.0)
        return Hit(_cid(point.id), doc_id, ordinal, text, float(s or 0.0), p)

    def search_dense(self, vector: Sequence[float], flt: SearchFilter | None, limit: int,
                     exact: bool = False) -> list[Hit]:
        """Meaning search. Qdrant's index is approximate (HNSW); `exact` compares against every vector instead, to
        measure how much the shortcut misses (eval/index_check.py), never in normal search."""
        res = self._c.query_points(self._collection, query=list(vector), using=DENSE, query_filter=_flt(flt),
                                   limit=limit, with_payload=True,
                                   search_params=m.SearchParams(exact=True) if exact else None)
        return [self._hit(p) for p in res.points]

    def graph_copy(self, name: str, wait_s: float = 600.0) -> QdrantIndex:
        """A copy of this collection in which Qdrant always uses its approximate graph. Below about 10 MB per segment
        Qdrant searches every vector exactly, so a small index never shows what the shortcut misses; this copy does,
        as a much bigger library would (eval/index_check.py). The caller drops it after use."""
        import time

        self._c.create_collection(
            name, vectors_config={DENSE: m.VectorParams(size=self.dimension, distance=m.Distance.COSINE)},
            hnsw_config=m.HnswConfigDiff(full_scan_threshold=10),  # KB: the graph is used, filtered searches too
            optimizers_config=m.OptimizersConfigDiff(indexing_threshold=10, default_segment_number=1))  # one graph
        for field_name in KEYWORD_FIELDS:
            self._c.create_payload_index(name, field_name, m.PayloadSchemaType.KEYWORD)
        offset = None
        while True:
            pts, offset = self._c.scroll(self._collection, limit=256, offset=offset, with_payload=True,
                                         with_vectors=[DENSE])
            batch = [m.PointStruct(id=p.id, vector={DENSE: p.vector[DENSE]}, payload=p.payload)
                     for p in pts if isinstance(p.vector, dict) and DENSE in p.vector]
            if batch:
                self._c.upsert(name, batch, wait=True)
            if offset is None:
                break
        copy = QdrantIndex(self.dimension, name, client=self._c)
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:  # the graph is built in the background
            info = self._c.get_collection(name)
            built, total = info.indexed_vectors_count or 0, info.points_count or 0
            if info.status == m.CollectionStatus.GREEN and built >= total:
                return copy
            time.sleep(1)
        copy.drop()
        raise TimeoutError("the copy's search graph was not ready in time")

    def sample_vectors(self, n: int, seed: int = 0) -> list[tuple[str, list[float]]]:
        """`n` stored passages chosen at random (the same ones for the same seed), with their meaning vectors."""
        import random

        ids = sorted(str(p.id) for p in self._scroll(None, with_payload=False))
        chosen = random.Random(seed).sample(ids, min(n, len(ids)))
        pts = self._c.retrieve(self._collection, chosen, with_payload=False, with_vectors=[DENSE])
        out = []
        for p in sorted(pts, key=lambda p: str(p.id)):
            vec = p.vector.get(DENSE) if isinstance(p.vector, dict) else p.vector
            if isinstance(vec, list) and vec and isinstance(vec[0], float):  # a plain dense vector
                out.append((_cid(p.id), [float(x) for x in vec]))
        return out

    def search_sparse(self, vector: SparseVector, flt: SearchFilter | None, limit: int) -> list[Hit]:
        if not vector.indices:
            return []
        res = self._c.query_points(
            self._collection,
            query=m.SparseVector(indices=list(vector.indices), values=list(vector.values)),
            using=SPARSE, query_filter=_flt(flt), limit=limit, with_payload=True,
        )
        return [self._hit(p) for p in res.points if (p.score or 0) > 0]

    def get(self, chunk_ids: Sequence[str]) -> list[Hit]:
        """The chunks with these ids; an id that is not a chunk id (the model may pass a mistyped one) is simply not
        found, as in the in-memory index."""
        ids = []
        for c in chunk_ids:
            try:
                ids.append(_pid(c))
            except (ValueError, TypeError, AttributeError):
                continue
        if not ids:
            return []
        pts = self._c.retrieve(self._collection, ids, with_payload=True)
        return [self._hit(p, 0.0) for p in pts]

    def _scroll(self, flt: m.Filter | None, with_payload: bool | list[str] = True) -> list[Any]:
        out: list[Any] = []
        offset = None
        while True:
            pts, offset = self._c.scroll(self._collection, scroll_filter=flt, limit=512, offset=offset,
                                         with_payload=with_payload)
            out.extend(pts)
            if offset is None:
                return out

    def neighbors(self, doc_id: str, ordinals: Sequence[int]) -> list[Hit]:
        if not ordinals:
            return []
        flt = m.Filter(must=[
            m.FieldCondition(key="doc_id", match=m.MatchValue(value=doc_id)),
            m.FieldCondition(key="ordinal", match=m.MatchAny(any=[int(o) for o in ordinals])),
        ])
        return sorted((self._hit(p, 0.0) for p in self._scroll(flt)), key=lambda h: h.ordinal)

    def chunk_ids(self, doc_id: str) -> set[str]:
        flt = m.Filter(must=[m.FieldCondition(key="doc_id", match=m.MatchValue(value=doc_id))])
        return {_cid(p.id) for p in self._scroll(flt, with_payload=False)}

    def count(self) -> int:
        return int(self._c.count(self._collection, exact=True).count)

    def drop(self) -> None:
        """Delete this whole collection: every passage and vector in it. Used when the embedding setup changed and
        the collection can never be searched again; it holds a full copy of every file's text."""
        if self._c.collection_exists(self._collection):
            self._c.delete_collection(self._collection)

    def close(self) -> None:
        self._c.close()
