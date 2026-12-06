"""Update safety: concurrent writers, interrupted embedding, metadata-only changes and drift repair."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pytest

from qdrant_env import settings_for
from rag.app import build_app, index_paths
from rag.config import Settings
from rag.index.text import SparseEncoder
from rag.ingest.pipeline import chunk_markdown
from rag.ingest.writer import IndexWriter
from rag.store.locks import FileDocLocks
from rag.store.manifest import DocMeta
from rag.tools import Tools
from stack import CFG, DIM, assert_consistent, make_stack


def para(i: int) -> str:
    return f"Paragraph {i} explains topic number {i * 7} with a few extra words to give it some weight."


def md(paras: list[str]) -> str:
    return "# Billing\n\n" + "\n\n".join(paras)


# -------------------------------------------------------------------------------- embedding progress
def test_vectors_already_paid_for_survive_a_failed_batch() -> None:
    s = make_stack("memory")
    s.writer.embed_batch = 5
    calls = {"n": 0}
    real = s.embedder.embed_documents

    def flaky(texts: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("provider outage")
        return real(texts)

    s.embedder.embed_documents = flaky  # type: ignore[method-assign]
    with pytest.raises(RuntimeError):
        s.ingest(md([para(i) for i in range(60)]))
    assert len(s.cache.all_keys()) == 10  # two batches of five were kept
    s.embedder.embed_documents = real  # type: ignore[method-assign]
    before = s.embedder.texts_embedded
    s.ingest(md([para(i) for i in range(60)]))
    total = len(s.manifest.chunks("d1"))
    assert s.embedder.texts_embedded - before == total - 10  # only the unpaid remainder is embedded
    assert_consistent(s)


# ------------------------------------------------------------------------------------- concurrency
def test_two_writers_updating_one_document_leave_no_stray_chunks(tmp_path: Path) -> None:
    s = make_stack("memory")
    real = s.embedder.embed_documents

    def slow(texts: Any) -> Any:
        time.sleep(0.05)
        return real(texts)

    s.embedder.embed_documents = slow  # type: ignore[method-assign]
    locks = FileDocLocks(tmp_path / "locks")
    writers = [IndexWriter(s.index, s.manifest, s.cache, s.embedder, SparseEncoder(), locks=locks) for _ in range(2)]
    docs = [md([para(i) for i in range(30)]), md([para(i + 1000) for i in range(30)])]
    errors: list[BaseException] = []

    def run(w: IndexWriter, text: str) -> None:
        try:
            w.sync(DocMeta(doc_id="d1", source_path="/data/d1.md", title="Billing", doc_type="md"),
                   chunk_markdown(text, CFG))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(w, t)) for w, t in zip(writers, docs, strict=True)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert s.raw_index.chunk_ids("d1") == {c.chunk_id for c in s.manifest.chunks("d1")}
    assert_consistent(s)


def test_a_lock_that_cannot_be_taken_times_out(tmp_path: Path) -> None:
    locks = FileDocLocks(tmp_path, timeout=0.2)
    with locks.hold("d1"), pytest.raises(TimeoutError), locks.hold("d1"):
        pass


# ------------------------------------------------------------------------------ app-level behaviour
def cfg(tmp_path: Path, **kw: object) -> Settings:
    base: dict[str, object] = {"data_dir": tmp_path / "data", "embedder": "hashing", "hashing_dimension": DIM,
                               "reranker": "lexical", **settings_for(tmp_path)}
    return Settings(_env_file=None, **{**base, **kw})  # type: ignore[arg-type]


@pytest.fixture
def kb(tmp_path: Path) -> Path:
    root = tmp_path / "kb" / "docs"
    root.mkdir(parents=True)
    (root / "pay.md").write_text(md([para(i) for i in range(40)]))
    (root / "ret.md").write_text("# Returns\n\nGoods can be returned within thirty days of delivery.\n")
    return root


def test_changing_only_access_updates_the_index_without_parsing_or_embedding(
        tmp_path: Path, kb: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = build_app(cfg(tmp_path, doc_meta_rules={"*/docs/*": {"acl_groups": "hr"}}))
    index_paths(app, [kb])
    assert not Tools(app, groups=("finance",)).search_docs("returned thirty days")["results"]
    app.close()

    app = build_app(cfg(tmp_path, doc_meta_rules={"*/docs/*": {"acl_groups": "finance"}}))

    def no_parse(*a: Any, **k: Any) -> Any:
        raise AssertionError("a metadata-only change must not parse the file again")

    monkeypatch.setattr("rag.app.parse_with_cache", no_parse)
    calls: list[str] = []
    real = app.index.set_doc_payload
    app.index.set_doc_payload = lambda doc_id, payload: (calls.append(doc_id), real(doc_id, payload))[1]  # type: ignore[method-assign]
    run = index_paths(app, [kb])
    assert run.embedded == 0 and not run.failed and len(calls) == 2  # one bulk update per document
    assert Tools(app, groups=("finance",)).search_docs("returned thirty days")["results"]
    assert not Tools(app, groups=("hr",)).search_docs("returned thirty days")["results"]
    app.close()


def test_reconcile_repairs_drift_in_both_directions(tmp_path: Path, kb: Path) -> None:
    app = build_app(cfg(tmp_path))
    index_paths(app, [kb])
    doc_ids = app.manifest.doc_ids()
    orphan_doc, wiped_doc = doc_ids[0], doc_ids[1]
    orphan_chunks = sorted(app.index.chunk_ids(orphan_doc))
    app.manifest.remove(orphan_doc)  # points remain in the index, unknown to the manifest
    app.index.delete(sorted(app.index.chunk_ids(wiped_doc)))  # a wiped collection: manifest still expects them
    before = app.embedder.model  # noqa: F841
    report = app.writer.reconcile()
    assert report.orphan_docs_removed == 1 and report.strays_deleted == len(orphan_chunks)
    assert report.missing_restored >= 1
    assert app.index.doc_ids() == {wiped_doc}
    assert app.index.chunk_ids(wiped_doc) == {c.chunk_id for c in app.manifest.chunks(wiped_doc)}
    assert app.writer.reconcile().strays_deleted == 0  # idempotent
    app.close()
