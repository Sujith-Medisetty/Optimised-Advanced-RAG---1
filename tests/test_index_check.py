"""Embeddings and index check (to-do 1b.4, eval/index_check.py): embedding cost from upload records, and approximate
vs exact search under each person's filter, on a real Qdrant test collection. No keys."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from qdrant_env import new_collection, require_server
from rag.embedding.hashing import HashingEmbedder
from rag.eval.index_check import ann_recall, embedding_cost
from rag.index.base import PUBLIC, SHARED, ChunkRecord, SearchFilter
from rag.index.text import SparseEncoder

DIM = 64


def upload(embedded: int, tokens: int, ms: float, pages: int | None = None, status: str = "success",
           cache_hits: int = 0) -> dict[str, Any]:
    parse = {"key": "parse", "status": "ok", "ms": 10.0, "detail": {"pages": pages} if pages else {}}
    embed = {"key": "embed", "status": "ok", "ms": ms,
             "detail": {"embedded": embedded, "tokens": tokens, "cache_hits": cache_hits}}
    return {"status": status, "stages": [parse, embed]}


def test_embedding_cost_counts_only_what_was_paid_for_and_never_guesses_a_price() -> None:
    runs = [upload(100, 26_000, 2000, pages=40, cache_hits=3), upload(50, 13_000, 1000),  # a markdown file: no pages
            upload(0, 0, 5, cache_hits=80),  # everything reused: nothing paid
            upload(70, 9_000, 900, pages=10, status="failed")]  # a failed upload is not a cost measurement
    got = embedding_cost(runs, None)
    assert (got["files"], got["passages"], got["tokens"], got["reused_from_cache"]) == (2, 150, 39_000, 3)
    assert got["tokens_per_passage"] == 260 and got["passages_per_second"] == 50.0
    assert got["tokens_per_1000_pages"] == 650_000  # from the PDF only: 26,000 tokens over 40 pages
    assert "usd" not in got and "usd_per_1000_pages" not in got  # no price set: tokens only
    priced = embedding_cost(runs, 0.12)
    assert priced["usd"] == round(39_000 * 0.12 / 1e6, 4) and priced["usd_per_1000_pages"] == 0.078


@pytest.fixture()
def index() -> Any:
    from rag.index.qdrant_index import QdrantIndex

    idx = QdrantIndex(DIM, collection=new_collection(), url=require_server())
    emb, sparse = HashingEmbedder(dimension=DIM), SparseEncoder()
    records = []
    for i in range(120):
        owner = SHARED if i % 3 else "u_alice"  # a third is Alice's own
        text = f"passage {i} about topic {i % 7} and item {i % 11}"
        records.append(ChunkRecord(uuid.uuid4().hex, f"d{i % 6}", i, text, emb.embed_documents([text])[0],
                                   sparse.encode_document(text), {"owner_id": owner, "acl_groups": [PUBLIC]}))
    idx.upsert(records)
    yield idx
    idx.drop()


def test_the_same_sample_comes_back_for_the_same_seed(index: Any) -> None:
    a, b = index.sample_vectors(20, seed=1), index.sample_vectors(20, seed=1)
    assert [c for c, _ in a] == [c for c, _ in b] and len(a) == 20 and len(a[0][1]) == DIM
    assert [c for c, _ in index.sample_vectors(20, seed=2)] != [c for c, _ in a]


def test_exact_search_finds_what_a_full_comparison_finds_and_the_query_passage_is_left_out(index: Any) -> None:
    queries = index.sample_vectors(30, seed=0)
    r = ann_recall(index, queries, None, k=5)
    assert r.queries == 30 and 0.0 <= r.worst <= r.recall <= 1.0
    chunk_id, vector = queries[0]
    exact = index.search_dense(vector, None, 6, exact=True)
    assert exact[0].chunk_id == chunk_id  # the passage itself comes first, which the check leaves out


def test_a_persons_filter_is_kept_in_both_searches(index: Any) -> None:
    bob = SearchFilter(acl_groups=(), viewer="u_bob")  # sees shared passages only
    queries = index.sample_vectors(10, seed=3)
    for _, vector in queries:
        for exact in (False, True):
            assert all(h.payload.get("owner_id") == SHARED for h in index.search_dense(vector, bob, 10, exact=exact))
    assert ann_recall(index, queries, bob, k=5).queries == 10


def test_the_forced_graph_copy_is_searchable_and_dropped(index: Any) -> None:
    name = new_collection()
    copy = index.graph_copy(name, wait_s=120)
    try:
        assert copy.count() == index.count() == 120
        r = ann_recall(copy, index.sample_vectors(20, seed=0), SearchFilter(acl_groups=(), viewer="u_alice"), k=5)
        assert r.queries == 20 and r.recall > 0.5
    finally:
        copy.drop()
    from qdrant_client import QdrantClient

    assert not QdrantClient(url=require_server()).collection_exists(name)
