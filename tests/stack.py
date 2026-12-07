"""Test scaffolding: a complete indexing stack (index + manifest + cache + embedder + writer) on any backend."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_env import new_collection, require_server
from rag.embedding.hashing import HashingEmbedder
from rag.index.base import ChunkRecord, Hit, SearchFilter, VectorIndex
from rag.index.memory import InMemoryIndex
from rag.index.qdrant_index import QdrantIndex
from rag.index.text import SparseEncoder, SparseVector
from rag.ingest.chunker import ChunkerConfig
from rag.ingest.pipeline import IngestConfig, chunk_markdown
from rag.ingest.sync import EmbeddingCache
from rag.ingest.writer import IndexWriter, chunk_payload
from rag.search.rerank import LexicalReranker
from rag.search.searcher import SearchConfig, Searcher
from rag.store.manifest import DocMeta, InMemoryManifest, Manifest, SqliteStore

DIM = 96
CFG = IngestConfig(chunker=ChunkerConfig(target_tokens=60, max_tokens=120, min_tokens=20))


class CountingEmbedder(HashingEmbedder):
    def __init__(self, **kw: Any) -> None:
        super().__init__(dimension=DIM, **kw)
        self.texts_embedded = 0

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.texts_embedded += len(texts)
        return super().embed_documents(texts)


class FlakyIndex:
    """Wraps an index and raises on the Nth call of a chosen operation, to simulate a crash mid-update."""

    def __init__(self, inner: VectorIndex) -> None:
        self._inner = inner
        self.fail_on: str | None = None
        self.dimension = inner.dimension

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._inner, name)
        if callable(attr) and name == self.fail_on:
            def boom(*a: Any, **k: Any) -> Any:
                self.fail_on = None
                raise RuntimeError(f"simulated crash in {name}")
            return boom
        return attr


class FlakyManifest:
    def __init__(self, inner: Manifest) -> None:
        self._inner = inner
        self.fail_commit = False

    def commit(self, meta: DocMeta, chunks: Any) -> int:
        if self.fail_commit:
            self.fail_commit = False
            raise RuntimeError("simulated crash in manifest.commit")
        return self._inner.commit(meta, chunks)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


@dataclass
class Stack:
    index: Any
    manifest: Any
    cache: Any
    embedder: CountingEmbedder
    writer: IndexWriter
    raw_index: VectorIndex

    def searcher(self, **cfg: Any) -> Searcher:
        return Searcher(self.index, self.embedder, SparseEncoder(), LexicalReranker(), SearchConfig(**cfg))

    def ingest(self, md: str, doc_id: str = "d1", **meta: Any):  # type: ignore[no-untyped-def]
        m = DocMeta(doc_id=doc_id, source_path=meta.pop("source_path", f"/data/{doc_id}.md"),
                    title=meta.pop("title", "Handbook"), doc_type=meta.pop("doc_type", "md"), **meta)
        return self.writer.sync(m, chunk_markdown(md, CFG))


def make_stack(backend: str = "memory", manifest: str = "memory", tmp: Path | None = None,
               flaky: bool = False, **embedder_kw: Any) -> Stack:
    emb = CountingEmbedder(**embedder_kw)
    raw: VectorIndex = (QdrantIndex(DIM, collection=new_collection(), url=require_server()) if backend == "qdrant"
                        else InMemoryIndex(DIM))
    index: Any = FlakyIndex(raw) if flaky else raw
    if manifest == "sqlite":
        store = SqliteStore((tmp or Path(".")) / f"s{uuid.uuid4().hex[:6]}.sqlite")
        man, cache = store.manifest, store.cache
    else:
        man, cache = InMemoryManifest(), EmbeddingCache()
    man = FlakyManifest(man) if flaky else man
    return Stack(index, man, cache, emb, IndexWriter(index, man, cache, emb, SparseEncoder()), raw)


def observable(stack: Stack, doc_id: str = "d1") -> list[tuple[Any, ...]]:
    """Everything observable about a document, independent of chunk IDs: used to compare two stacks.

    The embedding KEY is left out on purpose. It is only the name a vector is stored under, and a passage whose words
    did not change (only whitespace or a bold mark did) keeps the key it already had, while a fresh build names it
    after the new exact text. What matters is the vector found through the key, and that is compared."""
    chunks = stack.manifest.chunks(doc_id)
    hits = {h.chunk_id: h for h in stack.raw_index.get([c.chunk_id for c in chunks])}
    out = []
    for c in chunks:
        h = hits[c.chunk_id]
        out.append((c.content_hash, c.ordinal, c.text, tuple(sorted((k, repr(v)) for k, v in h.payload.items())),
                    h.text, tuple(stack.cache.get(c.embed_key) or ())))
    return out


def assert_consistent(stack: Stack, doc_id: str = "d1") -> None:
    """The index holds exactly what the manifest says, with the right vectors and payloads."""
    state = stack.manifest.get_doc(doc_id)
    chunks = stack.manifest.chunks(doc_id)
    ids = {c.chunk_id for c in chunks}
    assert stack.raw_index.chunk_ids(doc_id) == ids, "index and manifest disagree about which chunks exist"
    if not chunks:
        return
    meta = state[0]
    for c in chunks:
        hit = stack.raw_index.get([c.chunk_id])[0]
        assert hit.text == c.text and hit.ordinal == c.ordinal
        expected = {k: v for k, v in chunk_payload(meta, c).items()}
        for k, v in expected.items():
            assert hit.payload.get(k) == v, f"payload {k!r} is stale for chunk ordinal {c.ordinal}"
        top = stack.raw_index.search_dense(stack.cache.get(c.embed_key) or [], None, 1)[0]
        assert top.score == __import__("pytest").approx(1.0, abs=1e-6), "stored vector does not match the cache"


def zero_sparse() -> SparseVector:
    return SparseVector((), ())


__all__ = ["CFG", "DIM", "Stack", "make_stack", "observable", "assert_consistent", "CountingEmbedder",
           "FlakyIndex", "FlakyManifest", "ChunkRecord", "Hit", "SearchFilter", "Callable"]
