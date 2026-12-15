"""Test helpers: a reference implementation of a document update (step 4c), and an in-memory manifest.

Apply a document update to an index, writing only what changed.

`sync_document` is the reference implementation of the update logic, run against an in-memory index. The
same logic is what the real writer (ingest/writer.py) performs. Because the final result is always exactly the
chunk list the chunker produced, the diff and cache can only skip WORK, never change the OUTCOME.
`rebuild_document` is the from-scratch path; tests assert the two always agree.

Rules:
  * kept chunk      same ID, same vector. Metadata (position, pages, lines) is refreshed.
                    If its embedding key changed (title/section renamed) it is re-embedded in place.
  * added chunk     new ID; embedded unless its embedding key is already in the cache.
  * removed chunk   deleted.
  * the new chunk list replaces the old one in a single step (the atomic version swap).
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

from rag.ingest.chunker import Chunk
from rag.ingest.diff import DiffPolicy, plan_update
from rag.ingest.hashing import embedding_key, embedding_text, identity_hash
from rag.ingest.sync import StoredChunk, UpdateReport
from rag.interfaces import Embedder
from rag.store.manifest import DocMeta


class EmbeddingCache:
    """embedding key -> vector. In production the value is a pointer to a vector already in Qdrant."""

    def __init__(self) -> None:
        self._vectors: dict[str, list[float]] = {}

    def get(self, key: str) -> list[float] | None:
        return self._vectors.get(key)

    def has(self, key: str) -> bool:
        return key in self._vectors

    def put(self, key: str, vector: list[float]) -> None:
        self._vectors[key] = vector

    def all_keys(self) -> list[str]:
        return list(self._vectors)

    def delete(self, keys: Sequence[str]) -> None:
        for key in keys:
            self._vectors.pop(key, None)

    def __len__(self) -> int:
        return len(self._vectors)


@dataclass
class InMemoryIndex:
    docs: dict[str, list[StoredChunk]] = field(default_factory=dict)
    versions: dict[str, int] = field(default_factory=dict)

    def chunks(self, doc_id: str) -> list[StoredChunk]:
        return self.docs.get(doc_id, [])

    def snapshot(self, doc_id: str, cache: EmbeddingCache) -> list[tuple[object, ...]]:
        """Everything observable about a document EXCEPT chunk IDs (IDs are an implementation detail)."""
        return [
            (c.content_hash, c.embed_key, c.text, c.section_path, c.kinds, c.ordinal, c.page_start,
             c.page_end, c.start_line, c.end_line, c.overlap_before, tuple(cache.get(c.embed_key) or ()))
            for c in self.chunks(doc_id)
        ]


def _new_id() -> str:
    return uuid.uuid4().hex


def sync_document(
    index: InMemoryIndex,
    cache: EmbeddingCache,
    embedder: Embedder,
    doc_id: str,
    chunks: Sequence[Chunk],
    *,
    title: str = "",
    model_version: str = "",
    policy: DiffPolicy | None = None,
    new_id: Callable[[], str] = _new_id,
    force_full: bool = False,
) -> UpdateReport:
    old = index.chunks(doc_id)
    keys = [embedding_key(c, title, embedder.model, model_version) for c in chunks]
    plan = plan_update([identity_hash(c.text) for c in old], [identity_hash(c.text) for c in chunks], policy)
    if force_full and not plan.full_reindex:
        plan = plan_update([], [identity_hash(c.text) for c in chunks])
        old_for_keep: dict[int, int] = {}
    else:
        old_for_keep = dict((j, i) for i, j in plan.keep)

    # Which new chunks need a vector? New ones, plus kept ones whose embedding key changed.
    need: list[int] = list(plan.add)
    in_place = 0
    for j, i in old_for_keep.items():
        if old[i].embed_key != keys[j]:
            need.append(j)
            in_place += 1

    pending: dict[str, str] = {}
    hits = 0
    for j in need:
        k = keys[j]
        if cache.get(k) is not None:
            hits += 1
        elif k not in pending:
            pending[k] = embedding_text(chunks[j], title)
    if pending:
        vectors = embedder.embed_documents(list(pending.values()))
        for k, vec in zip(pending, vectors, strict=True):
            cache.put(k, vec)

    new_list: list[StoredChunk] = []
    for j, ch in enumerate(chunks):
        cid = old[old_for_keep[j]].chunk_id if j in old_for_keep else new_id()
        new_list.append(
            StoredChunk(cid, ch.content_hash, keys[j], ch.text, ch.section_path, ch.kinds, ch.ordinal,
                        ch.page_start, ch.page_end, ch.start_line, ch.end_line, ch.overlap_before, ch.language)
        )
    index.docs[doc_id] = new_list  # atomic swap of the whole list
    index.versions[doc_id] = index.versions.get(doc_id, 0) + 1
    return UpdateReport(
        kept=len(old_for_keep), added=len(plan.add), removed=len(plan.remove) if not force_full else len(old),
        embedded=len(pending), cache_hits=hits, reembedded_in_place=in_place,
        full_reindex=plan.full_reindex or force_full, reason="forced" if force_full else plan.reason,
    )


def rebuild_document(
    index: InMemoryIndex, cache: EmbeddingCache, embedder: Embedder, doc_id: str,
    chunks: Sequence[Chunk], **kw: object,
) -> UpdateReport:
    """From-scratch path: drop the old chunks and index everything again (cache still applies)."""
    index.docs.pop(doc_id, None)
    return sync_document(index, cache, embedder, doc_id, chunks, **kw)  # type: ignore[arg-type]


class InMemoryManifest:
    def __init__(self) -> None:
        self._docs: dict[str, tuple[DocMeta, int]] = {}
        self._chunks: dict[str, list[StoredChunk]] = {}
        self._dirty: set[str] = set()
        self._staged: dict[str, set[str]] = {}

    def stage(self, doc_id: str, keys: Iterable[str]) -> None:
        self._staged.setdefault(doc_id, set()).update(keys)

    def staged(self, doc_id: str | None = None) -> set[str]:
        if doc_id is not None:
            return set(self._staged.get(doc_id, ()))
        return {k for ks in self._staged.values() for k in ks}

    def unstage(self, doc_id: str | None = None, keys: Iterable[str] | None = None) -> None:
        for d in [doc_id] if doc_id is not None else list(self._staged):
            if keys is None:
                self._staged.pop(d, None)
            elif d in self._staged:
                self._staged[d] -= set(keys)

    def mark_dirty(self, doc_id: str) -> None:
        self._dirty.add(doc_id)

    def is_dirty(self, doc_id: str) -> bool:
        return doc_id in self._dirty

    def get_doc(self, doc_id: str) -> tuple[DocMeta, int] | None:
        return self._docs.get(doc_id)

    def chunks(self, doc_id: str) -> list[StoredChunk]:
        return list(self._chunks.get(doc_id, []))

    def saved(self, pairs: Sequence[tuple[str, str]]) -> set[str]:
        ids = {d: {c.chunk_id for c in self._chunks.get(d, [])} for d in {d for d, _ in pairs}}
        return {c for d, c in pairs if c in ids[d]}

    def commit(self, meta: DocMeta, chunks: list[StoredChunk]) -> int:
        version = (self._docs[meta.doc_id][1] if meta.doc_id in self._docs else 0) + 1
        self._docs[meta.doc_id] = (meta, version)
        self._chunks[meta.doc_id] = list(chunks)
        self._dirty.discard(meta.doc_id)
        return version

    def remove(self, doc_id: str) -> list[StoredChunk]:
        self._docs.pop(doc_id, None)
        self._dirty.discard(doc_id)
        return self._chunks.pop(doc_id, [])

    def doc_ids(self) -> list[str]:
        return sorted(self._docs)

    def docs(self) -> list[tuple[DocMeta, int]]:
        return [self._docs[d] for d in sorted(self._docs)]

    def embed_keys(self) -> set[str]:
        return {c.embed_key for cs in self._chunks.values() for c in cs}
