"""Writer tests: updates applied to a REAL index + manifest must equal a from-scratch build, survive crashes at
every step, and cost almost nothing when little changed."""

from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from helpers import scale
from rag.index.base import ChunkRecord, SearchFilter, path_prefixes
from rag.index.text import SparseEncoder
from rag.ingest.pipeline import chunk_markdown
from stack import CFG, DIM, assert_consistent, make_stack, observable
from test_exactness import EDITS, apply_edit, doc_st, render

BACKENDS = ["memory", "qdrant"]


def para(i: int) -> str:
    return f"Paragraph {i} explains topic number {i * 7} with a few extra words to give it some weight."


def md(paras: list[str], title: str = "Billing") -> str:
    return f"# {title}\n\n" + "\n\n".join(paras)


@pytest.fixture(params=BACKENDS)
def backend(request: pytest.FixtureRequest) -> str:
    return str(request.param)


# --------------------------------------------------------------------------------------- scenarios
def test_first_ingest_populates_index_manifest_and_cache(backend: str) -> None:
    s = make_stack(backend)
    r = s.ingest(md([para(i) for i in range(40)]))
    assert r.kept == 0 and r.added == len(s.manifest.chunks("d1")) == s.raw_index.count() > 5
    assert s.embedder.texts_embedded == r.embedded
    assert_consistent(s)


def test_reingesting_an_unchanged_document_touches_nothing(backend: str) -> None:
    s = make_stack(backend)
    text = md([para(i) for i in range(40)])
    s.ingest(text)
    before, embedded = observable(s), s.embedder.texts_embedded
    r = s.ingest(text)
    assert (r.added, r.removed, r.embedded, r.reembedded_in_place) == (0, 0, 0, 0)
    assert s.embedder.texts_embedded == embedded and observable(s) == before
    assert s.manifest.get_doc("d1")[1] == 2  # type: ignore[index]  (a new version is still recorded)
    assert_consistent(s)


def test_editing_one_paragraph_embeds_about_one_chunk_and_leaves_the_rest(backend: str) -> None:
    base = [para(i) for i in range(200)]
    s = make_stack(backend)
    s.ingest(md(base))
    ids_before = {c.content_hash: c.chunk_id for c in s.manifest.chunks("d1")}
    edited = list(base)
    edited[100] += " This sentence was added later."
    r = s.ingest(md(edited))
    assert r.embedded <= 3 and r.added <= 3 and r.removed <= 3 and not r.full_reindex
    survivors = [c for c in s.manifest.chunks("d1") if c.content_hash in ids_before]
    assert len(survivors) >= len(s.manifest.chunks("d1")) - 3
    assert all(c.chunk_id == ids_before[c.content_hash] for c in survivors)  # IDs (and citations) survive
    assert_consistent(s)


def test_inserting_early_shifts_ordinals_by_patching_metadata_only(backend: str) -> None:
    base = [para(i) for i in range(120)]
    s = make_stack(backend)
    s.ingest(md(base))
    ords_before = {c.content_hash: c.ordinal for c in s.manifest.chunks("d1")}
    embedded_before = s.embedder.texts_embedded
    big = "A brand new and rather long paragraph inserted right near the top. " * 6
    r = s.ingest(md([base[0], big.strip(), *base[1:]]))
    assert s.embedder.texts_embedded - embedded_before <= 3 and r.kept > 10
    moved = [c for c in s.manifest.chunks("d1") if c.content_hash in ords_before and c.ordinal != ords_before[c.content_hash]]
    assert moved, "later chunks should have moved down one position"
    assert_consistent(s)  # asserts the INDEX payload ordinals were patched too


def test_changing_document_metadata_patches_payloads_without_re_embedding(backend: str) -> None:
    text = md([para(i) for i in range(40)])
    s = make_stack(backend)
    s.ingest(text, product="orderflow", doc_version="v1", acl_groups=())
    embedded = s.embedder.texts_embedded
    r = s.ingest(text, product="payments", doc_version="v2", acl_groups=("finance",))
    assert s.embedder.texts_embedded == embedded and r.reembedded_in_place == 0 and r.added == 0
    assert_consistent(s)
    q = s.embedder.embed_query("paragraph topic")
    assert s.raw_index.search_dense(q, SearchFilter(products=("payments",)), 3)
    assert not s.raw_index.search_dense(q, SearchFilter(products=("orderflow",)), 3)
    assert not s.raw_index.search_dense(q, SearchFilter(acl_groups=()), 3)  # no longer public
    assert s.raw_index.search_dense(q, SearchFilter(acl_groups=("finance",)), 3)


def test_changing_the_title_re_embeds_in_place_and_keeps_chunk_ids(backend: str) -> None:
    text = md([para(i) for i in range(40)])
    s = make_stack(backend)
    s.ingest(text, title="Old title")
    ids = [c.chunk_id for c in s.manifest.chunks("d1")]
    r = s.ingest(text, title="New title")
    assert r.reembedded_in_place == len(ids) and r.added == 0 and r.removed == 0
    assert [c.chunk_id for c in s.manifest.chunks("d1")] == ids
    assert_consistent(s)  # vectors in the index now match the NEW embedding keys


def test_moving_the_file_updates_every_path_payload(backend: str) -> None:
    text = md([para(i) for i in range(30)])
    s = make_stack(backend)
    s.ingest(text, source_path="/data/a/old.md")
    s.ingest(text, source_path="/data/b/new.md")
    assert_consistent(s)
    q = s.embedder.embed_query("paragraph")
    assert s.raw_index.search_dense(q, SearchFilter(path_prefix="/data/b"), 2)
    assert not s.raw_index.search_dense(q, SearchFilter(path_prefix="/data/a"), 2)


def test_identical_text_in_two_documents_is_embedded_once(backend: str) -> None:
    s = make_stack(backend)
    text = md([para(i) for i in range(30)])
    s.ingest(text, doc_id="a")
    spent = s.embedder.texts_embedded
    r = s.ingest(text, doc_id="b", source_path="/data/b.md")
    assert s.embedder.texts_embedded == spent and r.embedded == 0 and r.cache_hits == r.added
    assert_consistent(s, "a")
    assert_consistent(s, "b")
    assert s.raw_index.count() == 2 * len(s.manifest.chunks("a"))  # both documents keep their own records


def test_replacing_a_document_wholesale_cleans_up_completely(backend: str) -> None:
    s = make_stack(backend)
    s.ingest(md([para(i) for i in range(40)]))
    r = s.ingest(md([para(i + 500) for i in range(40)]))
    assert r.kept == 0 and r.removed > 0
    assert s.raw_index.count() == len(s.manifest.chunks("d1"))
    assert_consistent(s)


def test_force_full_rebuilds_but_still_uses_the_cache(backend: str) -> None:
    s = make_stack(backend)
    text = md([para(i) for i in range(40)])
    s.ingest(text)
    spent = s.embedder.texts_embedded
    m = s.manifest.get_doc("d1")[0]  # type: ignore[index]
    r = s.writer.sync(m, chunk_markdown(text, CFG), force_full=True)
    assert r.full_reindex and r.kept == 0 and s.embedder.texts_embedded == spent
    assert_consistent(s)


def test_remove_document_is_complete_and_idempotent(backend: str) -> None:
    s = make_stack(backend)
    s.ingest(md([para(i) for i in range(30)]))
    s.ingest(md([para(i + 9) for i in range(30)]), doc_id="other", source_path="/data/o.md")
    n = len(s.manifest.chunks("d1"))
    assert s.writer.remove("d1") == n
    assert s.raw_index.chunk_ids("d1") == set() and s.manifest.get_doc("d1") is None
    assert s.raw_index.chunk_ids("other")  # the neighbour is untouched
    assert s.writer.remove("d1") == 0
    assert_consistent(s, "other")


# ------------------------------------------------------------------------------- repair
def test_repair_removes_strays_and_restores_missing_points(backend: str) -> None:
    s = make_stack(backend)
    s.ingest(md([para(i) for i in range(40)]))
    chunks = s.manifest.chunks("d1")
    s.raw_index.delete([chunks[0].chunk_id, chunks[3].chunk_id])  # points lost from the index
    stray = ChunkRecord("e" * 32, "d1", 99, "orphan text", s.embedder.embed_documents(["orphan text"])[0],
                        SparseEncoder().encode_document("orphan text"), {"content_hash": "x"})
    s.raw_index.upsert([stray])  # a point the manifest knows nothing about
    strays, restored = s.writer.repair("d1")
    assert (strays, restored) == (1, 2)
    assert_consistent(s)
    assert s.writer.repair("d1") == (0, 0)


# ---------------------------------------------------------------------------------- crash safety
V1 = [para(i) for i in range(120)]
V2 = [V1[0], V1[1], "A paragraph inserted near the top that shifts everything below it.", *V1[2:60],
      V1[60] + " Edited sentence.", *V1[61:90], *V1[91:]]  # insert + edit + delete: exercises every step


@pytest.mark.parametrize("crash_in", ["upsert", "update_payload", "delete", "commit"])
def test_a_crash_at_any_step_is_recoverable_by_retrying(backend: str, crash_in: str) -> None:
    s = make_stack(backend, flaky=True)
    s.ingest(md(V1))
    v1_manifest = s.manifest.chunks("d1")
    if crash_in == "commit":
        s.manifest.fail_commit = True
    else:
        s.index.fail_on = crash_in
    with pytest.raises(RuntimeError, match="simulated crash"):
        s.ingest(md(V2))
    assert s.manifest.chunks("d1") == v1_manifest, "a failed update must not change the manifest"
    s.ingest(md(V2))  # simply retry
    reference = make_stack(backend)
    reference.ingest(md(V2))
    assert observable(s) == observable(reference)
    assert s.raw_index.count() == reference.raw_index.count()
    assert_consistent(s)


@pytest.mark.parametrize("crash_in", ["upsert", "update_payload", "delete", "commit"])
def test_after_a_crash_a_DIFFERENT_update_converges_with_no_manual_repair(backend: str, crash_in: str) -> None:
    s = make_stack(backend, flaky=True)
    s.ingest(md(V1))
    if crash_in == "commit":
        s.manifest.fail_commit = True
    else:
        s.index.fail_on = crash_in
    with pytest.raises(RuntimeError):
        s.ingest(md(V2))
    v3 = [*V1[:30], "Something completely different happened in the meantime.", *V1[30:100]]
    assert s.manifest.is_dirty("d1")  # the interrupted run left a mark
    s.ingest(md(v3))  # the file changed again before any retry: sync repairs first, then applies v3
    assert not s.manifest.is_dirty("d1")
    reference = make_stack(backend)
    reference.ingest(md(v3))
    assert observable(s) == observable(reference)
    assert_consistent(s)


# ------------------------------------------------------ the guarantee, against the real index
def queries_for(text: str) -> list[str]:
    words = [w for w in text.replace("#", " ").split() if w.isalpha() and len(w) > 4]
    return [" ".join(words[i:i + 3]) for i in range(0, min(len(words), 30), 10)] + ["refund", "stock minutes"]


def result_view(s, q: str) -> list[tuple[float, str]]:  # type: ignore[no-untyped-def]
    # no candidate cut-off: tied chunks (identical text) would otherwise fall either side of the limit by ID
    resp = s.searcher(top_k=1000, expand=0, candidates=10_000, rerank_candidates=10_000).search(q)
    return sorted((round(r.score, 5), r.text) for r in resp.results)


@settings(max_examples=scale(60), deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(doc_st, st.lists(st.tuples(st.sampled_from(EDITS), st.integers(0, 10**6)), min_size=1, max_size=3),
       st.integers(40, 100), st.integers(40, 100), st.sampled_from(["memory"] * 7 + ["qdrant"]))  # 1 in 8 on the server: each example creates a collection
def test_updating_a_real_index_incrementally_equals_building_it_fresh(doc, edits, w1, w2, kind) -> None:  # type: ignore[no-untyped-def]
    new_doc = doc
    for e, seed in edits:
        new_doc = apply_edit(new_doc, e, seed)
    old_md, new_md = render(doc, w1), render(new_doc, w2)

    incremental = make_stack(kind)
    incremental.ingest(old_md)
    incremental.ingest(new_md)
    fresh = make_stack(kind)
    fresh.ingest(new_md)

    assert observable(incremental) == observable(fresh)  # same chunks, vectors and payloads
    assert incremental.raw_index.count() == fresh.raw_index.count()  # no stray points
    assert_consistent(incremental)
    for q in queries_for(new_md):  # and the SAME search results
        assert result_view(incremental, q) == result_view(fresh, q)


def test_persistence_across_restarts_with_sqlite_and_the_qdrant_server(tmp_path: Path) -> None:
    from qdrant_env import new_collection, require_server

    url, collection = require_server(), new_collection()
    from rag.embedding.hashing import HashingEmbedder
    from rag.index.qdrant_index import QdrantIndex
    from rag.index.text import SparseEncoder
    from rag.ingest.writer import IndexWriter
    from rag.store.manifest import DocMeta, SqliteStore

    def open_stack():  # type: ignore[no-untyped-def]
        store = SqliteStore(tmp_path / "state.sqlite")
        idx = QdrantIndex(DIM, collection=collection, url=url)
        emb = HashingEmbedder(dimension=DIM)
        return store, idx, emb, IndexWriter(idx, store.manifest, store.cache, emb, SparseEncoder())

    meta = DocMeta("d1", "/data/d1.md", "T", "md")
    text = md([para(i) for i in range(40)])
    store, idx, emb, w = open_stack()
    first = w.sync(meta, chunk_markdown(text, CFG))
    idx.close()
    store.close()

    store, idx, emb, w = open_stack()  # a brand-new process
    assert idx.count() == first.added and len(store.manifest.chunks("d1")) == first.added
    again = w.sync(meta, chunk_markdown(text, CFG))
    assert (again.added, again.removed, again.embedded) == (0, 0, 0)
    edited = w.sync(meta, chunk_markdown(md([*[para(i) for i in range(20)], "Changed text here.", *[para(i) for i in range(21, 40)]]), CFG))
    assert 1 <= edited.added <= 3 and edited.kept > 0
    assert idx.chunk_ids("d1") == {c.chunk_id for c in store.manifest.chunks("d1")}
    assert path_prefixes("/data/d1.md")[0] == "/data"


# ------------------------------------------------------------------------- review fixes P2, P4, P6, P7
def test_a_failed_manifest_remove_leaves_a_mark_that_the_next_sync_repairs(backend: str) -> None:
    s = make_stack(backend, flaky=True)
    text = md([para(i) for i in range(12)])
    s.ingest(text)
    real_remove = s.manifest._inner.remove  # noqa: SLF001

    def broken(doc_id: str) -> None:
        raise RuntimeError("simulated crash in manifest.remove")

    s.manifest._inner.remove = broken  # noqa: SLF001
    with pytest.raises(RuntimeError):
        s.writer.remove("d1")
    s.manifest._inner.remove = real_remove  # noqa: SLF001
    assert s.manifest.is_dirty("d1"), "the file looks finished although its passages are gone"
    assert s.raw_index.chunk_ids("d1") == set()
    s.ingest(text)  # the next sync repairs first
    assert_consistent(s)
    assert s.writer.remove("d1") and not s.manifest.chunks("d1") and not s.manifest.is_dirty("d1")


def test_a_touch_does_not_overwrite_a_newer_version() -> None:
    from dataclasses import replace

    s = make_stack()
    s.ingest(md([para(i) for i in range(6)]))
    old_meta = s.manifest.get_doc("d1")[0]
    stale = replace(old_meta, size=1, mtime_ns=1)
    assert s.writer.touch(stale)
    assert s.manifest.get_doc("d1")[0].size == 1
    newer = replace(old_meta, file_hash="new")  # another sync stored new content meanwhile
    s.writer.sync(newer, chunk_markdown(md([para(i) for i in range(7)]), CFG))
    assert not s.writer.touch(stale)  # the touch was prepared for the old content: it changes nothing
    assert s.manifest.get_doc("d1")[0].file_hash == "new" and len(s.manifest.chunks("d1")) >= 1


def test_touch_holds_the_document_lock() -> None:
    import threading

    s = make_stack()
    s.ingest(md([para(0)]))
    held: list[str] = []

    class Recording:
        def __init__(self) -> None:
            self._lock = threading.Lock()

        def hold(self, doc_id: str):  # type: ignore[no-untyped-def]
            held.append(doc_id)
            return self._lock

    s.writer.locks = Recording()
    s.writer.touch(s.manifest.get_doc("d1")[0])
    assert held == ["d1"]


def test_forgetting_everything_drops_the_old_models_vectors() -> None:
    s = make_stack()
    s.ingest(md([para(i) for i in range(6)]))
    assert s.cache.all_keys()
    assert s.writer.forget_all() > 0
    assert not s.manifest.doc_ids() and not s.cache.all_keys()


def test_keyword_rebuild_rewrites_only_non_ascii_documents_without_embedding(backend: str) -> None:
    s = make_stack(backend)
    s.ingest("# Kunden\n\nHerr Müller zahlt die Rechnung über 400 Euro.", "de")
    s.ingest(md([para(0)]), "en")
    searcher = s.searcher(expand=0)
    assert searcher.search("Müller", rerank=False).results  # found on the new tokens already
    before = s.embedder.texts_embedded
    assert s.writer.rebuild_keywords("de") == len(s.manifest.chunks("de"))
    assert s.writer.rebuild_keywords("en") == 0  # ASCII: the tokens are the same in every version
    assert s.embedder.texts_embedded == before
    assert_consistent(s, "de")


# ------------------------------------------------------------------- every vector has an owner (none left behind)
@pytest.mark.parametrize("manifest", ["memory", "sqlite"])
def test_a_failed_update_keeps_its_vectors_for_the_retry_and_the_retry_pays_nothing_again(
        manifest: str, tmp_path: Path) -> None:
    s = make_stack(manifest=manifest, tmp=tmp_path, flaky=True)
    text = md([para(i) for i in range(10)])
    s.index.fail_on = "upsert"
    with pytest.raises(RuntimeError):
        s.ingest(text)
    held = s.manifest.staged("d1")
    assert held and held <= set(s.cache.all_keys()), "the paid-for vectors of the failed update were not kept"
    assert s.writer.collect_garbage() == 0, "`rag gc` deleted vectors a retry needs"
    paid = s.embedder.texts_embedded
    s.ingest(text)  # the retry
    assert s.embedder.texts_embedded == paid, "the retry embedded again what was already paid for"
    assert not s.manifest.staged("d1") and set(s.cache.all_keys()) == s.writer.vector_keys("d1")
    assert_consistent(s)


@pytest.mark.parametrize("manifest", ["memory", "sqlite"])
def test_deleting_a_file_whose_update_failed_deletes_the_vectors_it_embedded(manifest: str, tmp_path: Path) -> None:
    s = make_stack(manifest=manifest, tmp=tmp_path, flaky=True)
    s.index.fail_on = "upsert"
    with pytest.raises(RuntimeError):
        s.ingest(md([para(i) for i in range(10)]))
    assert s.cache.all_keys()
    s.writer.remove("d1")
    assert not s.cache.all_keys() and not s.manifest.staged(), "a deleted file left vectors behind"


def test_every_sync_deletes_the_vectors_of_passages_that_changed_and_of_a_failed_attempt() -> None:
    """Also when files are indexed from folders (no upload manager): the writer itself cleans up."""
    s = make_stack(flaky=True)
    base = [para(i) for i in range(30)]
    s.ingest(md(base))
    s.index.fail_on = "upsert"
    with pytest.raises(RuntimeError):  # an attempt with other content fails after embedding
        s.ingest(md([*base, "A paragraph that only the failed attempt had, about something else entirely."]))
    edited = list(base)
    edited[5] += " A sentence added later."
    s.ingest(md(edited))
    assert set(s.cache.all_keys()) == s.writer.vector_keys("d1"), "old or failed vectors were left behind"
    assert not s.manifest.staged()
    assert_consistent(s)


def test_a_vector_another_document_uses_or_holds_is_never_deleted() -> None:
    s = make_stack(flaky=True)
    s.ingest(md([para(i) for i in range(6)]), "d2")
    shared = s.writer.vector_keys("d2")
    s.ingest(md([para(i) for i in range(6)]), "d1")  # the same passages and title: the same vectors
    s.writer.remove("d1")
    assert shared <= set(s.cache.all_keys())
    s.index.fail_on = "upsert"
    with pytest.raises(RuntimeError):  # d3 embedded these and has not saved them yet
        s.ingest(md(["Words only d3 has, waiting for a retry."]), "d3")
    held = s.manifest.staged("d3")
    s.writer.remove("d2")
    assert held <= set(s.cache.all_keys()) and not shared & set(s.cache.all_keys())
