"""The SAME contract tests run against every VectorIndex implementation (in-memory reference and Qdrant)."""

from __future__ import annotations

import uuid
from collections.abc import Callable

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from helpers import scale
from qdrant_env import new_collection, require_server
from rag.embedding.hashing import HashingEmbedder
from rag.index.base import ChunkRecord, SearchFilter, VectorIndex, path_prefixes
from rag.index.memory import InMemoryIndex
from rag.index.qdrant_index import QdrantIndex
from rag.index.text import SparseEncoder

DIM = 128
EMB = HashingEmbedder(dimension=DIM)
SPARSE = SparseEncoder()

CORPUS = {
    "refund": "Physical goods can be refunded within 45 days of delivery. Digital goods within 14 days.",
    "retry": "A failed payment is retried after 1 minute, then 5 minutes, then 30 minutes.",
    "stock": "Inventory reservations hold stock for 15 minutes. The reservation TTL is configurable.",
    "webhook": "Webhook signatures use HMAC-SHA256 and expire after 5 minutes. Header X-OrderFlow-Signature.",
    "errors": "Error ERR_3010 means the refund window expired. ERR_4001 means insufficient stock.",
    "code": "def retry_payment(order_id): schedule the next attempt using next_retry_delay",
    "limits": "Rate limits are 60 requests per minute for Starter and 1200 for Enterprise.",
    "misc": "The quarterly newsletter celebrates the team picnic and the new office plants.",
}


def hexid() -> str:
    return uuid.uuid4().hex


def record(key: str, text: str, doc: str = "d1", ordinal: int = 0, **payload: object) -> ChunkRecord:
    base = {"doc_title": doc, "source_path": f"/data/{doc}.md", "path_prefixes": path_prefixes(f"/data/{doc}.md"),
            "doc_type": "md", "acl_groups": ["*"], "owner_id": "", "kinds": ["paragraph"], "section_path": ["T"],
            "content_hash": key}
    return ChunkRecord(
        chunk_id=uuid.uuid5(uuid.NAMESPACE_URL, f"{doc}/{key}/{ordinal}").hex, doc_id=doc, ordinal=ordinal,
        text=text, dense=EMB.embed_documents([text])[0], sparse=SPARSE.encode_document(text),
        payload={**base, **payload},
    )


def corpus_records() -> list[ChunkRecord]:
    return [record(k, t, doc="d1", ordinal=i) for i, (k, t) in enumerate(CORPUS.items())]


Factory = Callable[[], VectorIndex]
FACTORIES: dict[str, Factory] = {
    "memory": lambda: InMemoryIndex(DIM),
    "qdrant": lambda: QdrantIndex(DIM, collection=new_collection(), url=require_server()),
}


@pytest.fixture(params=sorted(FACTORIES))
def make_index(request: pytest.FixtureRequest) -> Factory:
    return FACTORIES[request.param]


@pytest.fixture
def index(make_index: Factory) -> VectorIndex:
    idx = make_index()
    idx.upsert(corpus_records())
    return idx


def ids(hits) -> list[str]:  # type: ignore[no-untyped-def]
    return [h.chunk_id for h in hits]


def top_key(index: VectorIndex, hits) -> list[str]:  # type: ignore[no-untyped-def]
    return [h.payload["content_hash"] for h in hits]


# ------------------------------------------------------------------------------------- basics
def test_upsert_count_get_and_delete(index: VectorIndex) -> None:
    assert index.count() == len(CORPUS)
    recs = corpus_records()
    got = index.get([recs[0].chunk_id, recs[1].chunk_id, "0" * 32])
    assert {h.chunk_id for h in got} == {recs[0].chunk_id, recs[1].chunk_id}
    assert next(h for h in got if h.chunk_id == recs[0].chunk_id).text == recs[0].text
    index.delete([recs[0].chunk_id, "f" * 32])  # deleting an unknown id is harmless
    assert index.count() == len(CORPUS) - 1 and recs[0].chunk_id not in index.chunk_ids("d1")


def test_upsert_replaces_an_existing_chunk_instead_of_duplicating(index: VectorIndex) -> None:
    r = corpus_records()[0]
    index.upsert([ChunkRecord(r.chunk_id, r.doc_id, r.ordinal, "totally different words here",
                              EMB.embed_documents(["totally different words here"])[0],
                              SPARSE.encode_document("totally different words here"), r.payload)])
    assert index.count() == len(CORPUS)
    assert index.get([r.chunk_id])[0].text == "totally different words here"
    assert "refunded" not in " ".join(h.text for h in index.search_sparse(SPARSE.encode_query("refunded"), None, 5))


def test_dimension_mismatch_is_rejected(make_index: Factory) -> None:
    idx = make_index()
    bad = ChunkRecord(hexid(), "d", 0, "x", [0.1] * (DIM + 1), SPARSE.encode_document("x"), {})
    with pytest.raises(ValueError):
        idx.upsert([bad])


def test_chunk_ids_are_per_document(make_index: Factory) -> None:
    idx = make_index()
    a, b = record("a", "alpha text here", doc="d1"), record("b", "beta text here", doc="d2")
    idx.upsert([a, b])
    assert idx.chunk_ids("d1") == {a.chunk_id} and idx.chunk_ids("d2") == {b.chunk_id} and idx.chunk_ids("zz") == set()


# --------------------------------------------------------------------------------------- search
def test_sparse_search_finds_exact_terms_and_identifiers(index: VectorIndex) -> None:
    assert top_key(index, index.search_sparse(SPARSE.encode_query("ERR_3010"), None, 3))[0] == "errors"
    assert top_key(index, index.search_sparse(SPARSE.encode_query("retry payment"), None, 3))[0] in ("code", "retry")
    assert top_key(index, index.search_sparse(SPARSE.encode_query("HMAC-SHA256 signature"), None, 3))[0] == "webhook"


def test_sparse_search_only_returns_chunks_that_share_a_term(index: VectorIndex) -> None:
    assert index.search_sparse(SPARSE.encode_query("zebra xylophone"), None, 5) == []
    assert index.search_sparse(SPARSE.encode_query(""), None, 5) == []


def test_dense_search_ranks_the_closest_chunk_first(index: VectorIndex) -> None:
    hits = index.search_dense(EMB.embed_query("how long can goods be refunded after delivery"), None, 3)
    assert top_key(index, hits)[0] == "refund"
    assert hits[0].score >= hits[1].score >= hits[2].score


def test_limit_is_respected(index: VectorIndex) -> None:
    assert len(index.search_dense(EMB.embed_query("minutes"), None, 2)) == 2
    assert len(index.search_dense(EMB.embed_query("minutes"), None, 100)) == len(CORPUS)


def test_rare_terms_outweigh_common_ones_idf(make_index: Factory) -> None:
    idx = make_index()
    docs = [record(f"c{i}", f"common words appear everywhere {i}", ordinal=i) for i in range(6)]
    docs.append(record("rare", "common words with the unique quokka inside", ordinal=9))
    idx.upsert(docs)
    hits = idx.search_sparse(SPARSE.encode_query("common quokka"), None, 3)
    assert hits[0].payload["content_hash"] == "rare"


# -------------------------------------------------------------------------------------- filters
def two_docs(idx: VectorIndex) -> None:
    idx.upsert([
        record("a1", "refund policy for orders", doc="docs/a", product="orderflow", doc_version="v2", doc_type="md"),
        record("a2", "refund policy for orders", doc="docs/b", product="orderflow", doc_version="v1", doc_type="pdf",
               source_path="/data/old/b.pdf", path_prefixes=path_prefixes("/data/old/b.pdf")),
        record("a3", "refund policy for orders", doc="docs/c", product="other", doc_version="v2", doc_type="md",
               kinds=["code"], language="python"),
        record("a4", "refund policy for orders", doc="docs/d", acl_groups=["finance"]),
        record("a5", "refund policy for orders", doc="docs/e", acl_groups=["hr", "finance"]),
    ])


def keys(index: VectorIndex, flt: SearchFilter) -> set[str]:
    q = "refund policy orders"
    dense = index.search_dense(EMB.embed_query(q), flt, 50)
    sparse = index.search_sparse(SPARSE.encode_query(q), flt, 50)
    assert {h.chunk_id for h in dense} == {h.chunk_id for h in sparse}  # both searches honour the same filter
    return {h.payload["content_hash"] for h in dense}


def test_filters_on_each_field(make_index: Factory) -> None:
    idx = make_index()
    two_docs(idx)
    assert keys(idx, SearchFilter(products=("orderflow",))) == {"a1", "a2"}
    assert keys(idx, SearchFilter(doc_versions=("v2",))) == {"a1", "a3"}
    assert keys(idx, SearchFilter(doc_types=("pdf",))) == {"a2"}
    assert keys(idx, SearchFilter(doc_ids=("docs/a", "docs/c"))) == {"a1", "a3"}
    assert keys(idx, SearchFilter(kinds=("code",))) == {"a3"}
    assert keys(idx, SearchFilter(languages=("python",))) == {"a3"}
    assert keys(idx, SearchFilter(path_prefix="/data/old")) == {"a2"}
    assert keys(idx, SearchFilter(path_prefix="/data/old/")) == {"a2"}
    assert keys(idx, SearchFilter(path_prefix="/data/old/b.pdf")) == {"a2"}
    assert keys(idx, SearchFilter(path_prefix="/nowhere")) == set()


def test_filters_combine_with_and(make_index: Factory) -> None:
    idx = make_index()
    two_docs(idx)
    assert keys(idx, SearchFilter(products=("orderflow",), doc_versions=("v2",))) == {"a1"}
    assert keys(idx, SearchFilter(products=("orderflow",), doc_versions=("v3",))) == set()


def test_acl_groups(make_index: Factory) -> None:
    idx = make_index()
    two_docs(idx)
    public = {"a1", "a2", "a3"}
    assert keys(idx, SearchFilter(acl_groups=())) == public  # anonymous: public chunks only
    assert keys(idx, SearchFilter(acl_groups=("finance",))) == public | {"a4", "a5"}
    assert keys(idx, SearchFilter(acl_groups=("hr",))) == public | {"a5"}
    assert keys(idx, SearchFilter(acl_groups=("nobody",))) == public
    assert keys(idx, SearchFilter()) == public | {"a4", "a5"}  # no ACL check at all (trusted caller)


def test_filter_applies_before_ranking_not_after(make_index: Factory) -> None:
    """The best chunk overall is filtered out; the best ALLOWED chunk must still come back."""
    idx = make_index()
    idx.upsert([record("best", "refund policy for orders refund refund", doc="x", product="other"),
                record("ok", "refund mentioned once among many other unrelated words", doc="y", product="mine")])
    hits = idx.search_sparse(SPARSE.encode_query("refund"), SearchFilter(products=("mine",)), 1)
    assert [h.payload["content_hash"] for h in hits] == ["ok"]


# ---------------------------------------------------------------------- neighbours and payloads
def test_neighbors_return_the_requested_ordinals_in_order(index: VectorIndex) -> None:
    got = index.neighbors("d1", [3, 1, 99])
    assert [h.ordinal for h in got] == [1, 3]
    assert index.neighbors("d1", []) == [] and index.neighbors("other", [1]) == []


def test_update_payload_moves_a_chunk_without_touching_its_vector(index: VectorIndex) -> None:
    recs = corpus_records()
    target = recs[2]
    index.update_payload({target.chunk_id: {"ordinal": 40, "page_start": 7}})
    assert [h.chunk_id for h in index.neighbors("d1", [40])] == [target.chunk_id]
    assert index.neighbors("d1", [2]) == []
    hit = index.get([target.chunk_id])[0]
    assert hit.ordinal == 40 and hit.payload["page_start"] == 7 and hit.text == target.text
    assert top_key(index, index.search_dense(EMB.embed_query("reservation stock minutes"), None, 1))[0] == "stock"


def test_hit_payload_round_trips_the_standard_fields(index: VectorIndex) -> None:
    h = index.get([corpus_records()[0].chunk_id])[0]
    assert h.doc_id == "d1" and h.payload["section_path"] == ["T"] and h.payload["content_hash"] == "refund"
    assert "text" not in h.payload and "chunk_id" not in h.payload


# -------------------------------------------------------------- the two backends must agree
@settings(max_examples=scale(10), deadline=None, suppress_health_check=[HealthCheck.too_slow])  # each example creates a server collection
@given(
    st.lists(st.lists(st.sampled_from(["refund", "retry", "stock", "webhook", "error", "limit", "minute", "payment", "order"]),
                      min_size=2, max_size=10), min_size=3, max_size=12),
    st.lists(st.sampled_from(["refund", "retry", "stock", "webhook", "error", "limit", "minute", "payment", "order"]),
             min_size=1, max_size=3),
)
def test_memory_and_qdrant_agree_on_rankings(docs: list[list[str]], query: list[str]) -> None:
    mem, qd = FACTORIES["memory"](), FACTORIES["qdrant"]()
    recs = [record(f"k{i}", " ".join(words), ordinal=i) for i, words in enumerate(docs)]
    mem.upsert(recs)
    qd.upsert(recs)
    q = " ".join(query)
    for search in (lambda i: i.search_dense(EMB.embed_query(q), None, 5),
                   lambda i: i.search_sparse(SPARSE.encode_query(q), None, 5)):
        a, b = search(mem), search(qd)
        assert len(a) == len(b)
        # same scores in the same order (ties may be ordered differently, so compare scores, not ids)
        for x, y in zip(a, b, strict=True):
            assert x.score == pytest.approx(y.score, rel=1e-3, abs=1e-4)


def test_many_payload_updates_are_applied_in_a_few_calls(index: VectorIndex) -> None:
    extra = [record(f"k{i}", f"extra passage number {i}", doc="d2", ordinal=i) for i in range(600)]
    index.upsert(extra)
    calls: list[int] = []
    client = getattr(index, "_c", None)
    if client is not None:  # count the round trips to the server
        real = client.batch_update_points

        def counting(*a, **k):  # type: ignore[no-untyped-def]
            calls.append(len(a[1]))
            return real(*a, **k)

        client.batch_update_points = counting
    updates = {r.chunk_id: {"ordinal": 1000 + r.ordinal, "page_start": 3} for r in extra}
    updates |= {r.chunk_id: {"page_end": 9} for r in corpus_records()}  # the same change for several chunks
    index.update_payload(updates)
    for r in extra[::97]:
        assert index.get([r.chunk_id])[0].ordinal == 1000 + r.ordinal
    assert all(h.payload["page_end"] == 9 for h in index.get([r.chunk_id for r in corpus_records()]))
    if client is not None:
        assert len(calls) <= 3 and sum(calls) == 601  # 600 different changes + 1 shared, not one call per chunk
