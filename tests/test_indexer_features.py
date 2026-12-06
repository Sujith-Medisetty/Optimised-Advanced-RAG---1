"""Indexer behaviour: fast change detection, parallel preparation, watch mode, resuming after a crash,
repository-relative names, and the Postgres manifest contract (runs only when TEST_DATABASE_URL is set)."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

import rag.app as appmod
from qdrant_env import settings_for
from rag.app import build_app, index_one, index_paths, rel_path, watch
from rag.config import Settings

DOC = "# Notes\n\nPhysical goods can be refunded within 45 days.\n\n" + "\n\n".join(
    f"Detail paragraph {i} explains topic number {i * 7} in some depth." for i in range(20))


def cfg(tmp_path: Path, **kw: object) -> Settings:
    base: dict[str, object] = {"data_dir": tmp_path / "data", "embedder": "hashing", "hashing_dimension": 128,
                               "reranker": "lexical", "index_backend": "memory"}
    return Settings(_env_file=None, **{**base, **kw})  # type: ignore[arg-type]


def make_corpus(root: Path, n: int = 12) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        (root / f"doc{i}.md").write_text(DOC.replace("Notes", f"Notes {i}").replace("45", str(40 + i)))
    (root / "pkg").mkdir(exist_ok=True)
    (root / "pkg" / "mod.py").write_text("def helper(x):\n    return x + 1\n")
    (root / "compose.yml").write_text("services:\n  api:\n    image: app:1\n")


def state(app) -> dict[str, object]:  # type: ignore[no-untyped-def]
    return {
        "docs": {app.manifest.get_doc(d)[0].source_path: [(c.content_hash, c.ordinal) for c in app.manifest.chunks(d)]
                 for d in app.manifest.doc_ids()},
        "points": app.index.count(),
    }


# ------------------------------------------------------------------------------- fast path
def test_unchanged_files_are_not_even_hashed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "kb"
    make_corpus(root, 5)
    app = build_app(cfg(tmp_path))
    index_paths(app, [root])
    calls: list[str] = []
    real = appmod.sha256_file
    monkeypatch.setattr(appmod, "sha256_file", lambda p: (calls.append(str(p)), real(p))[1])
    run = index_paths(app, [root])
    assert run.unchanged == 7 and run.embedded == 0 and calls == []  # 5 docs + 1 py + 1 yml, zero bytes read
    app.close()


def test_a_touched_but_identical_file_is_hashed_once_then_skipped_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "kb"
    make_corpus(root, 3)
    app = build_app(cfg(tmp_path))
    index_paths(app, [root])
    f = root / "doc0.md"
    os.utime(f, ns=(time.time_ns() + 5_000_000_000, time.time_ns() + 5_000_000_000))  # mtime moves, content does not
    calls: list[str] = []
    real = appmod.sha256_file
    monkeypatch.setattr(appmod, "sha256_file", lambda p: (calls.append(Path(p).name), real(p))[1])
    run = index_paths(app, [root])
    assert calls == ["doc0.md"] and run.indexed == 0 and run.embedded == 0
    calls.clear()
    index_paths(app, [root])
    assert calls == []  # the new mtime was remembered
    app.close()


def test_a_real_edit_with_the_same_size_and_a_new_mtime_is_still_detected(tmp_path: Path) -> None:
    root = tmp_path / "kb"
    make_corpus(root, 2)
    app = build_app(cfg(tmp_path))
    index_paths(app, [root])
    f = root / "doc0.md"
    assert "within 40 days" in f.read_text()
    f.write_text(f.read_text().replace("within 40 days", "within 99 days"))  # same length
    os.utime(f, ns=(time.time_ns() + 9_000_000_000, time.time_ns() + 9_000_000_000))
    run = index_paths(app, [root])
    assert run.indexed == 1 and run.added >= 1
    assert "99 days" in app.searcher.search("refunded within 99 days").results[0].text
    app.close()


def test_changing_metadata_rules_or_chunking_config_re_indexes_deliberately(tmp_path: Path) -> None:
    root = tmp_path / "kb"
    make_corpus(root, 2)
    app = build_app(cfg(tmp_path, **settings_for(tmp_path)))
    index_paths(app, [root])
    app.close()
    app = build_app(cfg(tmp_path, **settings_for(tmp_path), doc_meta_rules={"*/doc0.md": {"doc_version": "v9"}}))
    run = index_paths(app, [root])
    assert run.meta_updated == 1 and run.indexed == 0 and run.embedded == 0  # only metadata changed: one bulk patch
    app.close()
    app = build_app(cfg(tmp_path, **settings_for(tmp_path), chunk_target_tokens=100, chunk_max_tokens=200,
                        chunk_min_tokens=30, doc_meta_rules={"*/doc0.md": {"doc_version": "v9"}}))
    run = index_paths(app, [root])
    assert run.indexed >= 2  # a different chunker is a deliberate re-index of everything it touches
    app.close()


# ------------------------------------------------------------------------------------ parallel
def test_parallel_preparation_gives_exactly_the_same_index_as_serial(tmp_path: Path) -> None:
    root = tmp_path / "kb"
    make_corpus(root, 30)
    (root / "broken.pdf").write_text("not a pdf")  # a failure must not stop the others
    serial = build_app(cfg(tmp_path / "a", index_workers=1))
    parallel = build_app(cfg(tmp_path / "b", index_workers=6))
    r1, r2 = index_paths(serial, [root]), index_paths(parallel, [root])
    assert (r1.indexed, r1.added, len(r1.failed)) == (r2.indexed, r2.added, len(r2.failed)) and len(r1.failed) == 1
    assert state(serial) == state(parallel)
    assert index_paths(parallel, [root]).unchanged == r2.indexed
    serial.close()
    parallel.close()


def test_one_unreadable_file_never_stops_the_run(tmp_path: Path) -> None:
    root = tmp_path / "kb"
    make_corpus(root, 4)
    (root / "bad.pdf").write_text("nope")
    (root / "docs.md").mkdir()  # a directory with a document-like name
    app = build_app(cfg(tmp_path))
    run = index_paths(app, [root])
    assert run.indexed == 6 and [Path(p).name for p, _ in run.failed] == ["bad.pdf"]
    app.close()


# -------------------------------------------------------------------------- resuming a run
def test_a_run_that_dies_midway_resumes_without_redoing_finished_work(tmp_path: Path) -> None:
    root = tmp_path / "kb"
    make_corpus(root, 10)
    app = build_app(cfg(tmp_path, **settings_for(tmp_path)))
    written = {"n": 0}
    real_sync = app.writer.sync

    def dying_sync(meta, chunks, **kw):  # type: ignore[no-untyped-def]
        written["n"] += 1
        if written["n"] == 6:
            raise KeyboardInterrupt  # the process is killed during the 6th document
        return real_sync(meta, chunks, **kw)

    app.writer.sync = dying_sync  # type: ignore[method-assign]
    with pytest.raises(KeyboardInterrupt):
        index_paths(app, [root])
    done = len(app.manifest.doc_ids())
    assert done == 5
    app.writer.sync = real_sync  # type: ignore[method-assign]
    run = index_paths(app, [root])
    assert run.unchanged == done and run.indexed == 12 - done + 0 or run.indexed == len(list(root.rglob("*.*"))) - done
    assert len(app.manifest.doc_ids()) == 12
    assert app.index.count() == sum(len(app.manifest.chunks(d)) for d in app.manifest.doc_ids())
    app.close()


def test_a_crash_inside_one_documents_update_is_repaired_on_the_next_run(tmp_path: Path) -> None:
    root = tmp_path / "kb"
    make_corpus(root, 3)
    app = build_app(cfg(tmp_path, **settings_for(tmp_path)))
    index_paths(app, [root])
    f = root / "doc1.md"
    f.write_text(f.read_text() + "\n\nA newly added closing paragraph about something different.\n")
    real_commit = app.manifest.commit

    def failing_commit(meta, chunks):  # type: ignore[no-untyped-def]
        raise RuntimeError("disk full")

    app.manifest.commit = failing_commit  # type: ignore[method-assign]
    run = index_paths(app, [root])
    assert len(run.failed) == 1 and "disk full" in run.failed[0][1]
    app.manifest.commit = real_commit  # type: ignore[method-assign]
    run = index_paths(app, [root])
    assert run.indexed == 1 and not any(app.manifest.is_dirty(d) for d in app.manifest.doc_ids())
    assert app.index.count() == sum(len(app.manifest.chunks(d)) for d in app.manifest.doc_ids())
    assert any("newly added closing paragraph" in r.text for r in app.searcher.search("newly added closing paragraph").results)
    app.close()


# ---------------------------------------------------------------------------------- watch mode
def test_watch_picks_up_new_edited_and_deleted_files_between_passes(tmp_path: Path) -> None:
    root = tmp_path / "kb"
    make_corpus(root, 2)
    app = build_app(cfg(tmp_path))
    runs = []
    passes = {"n": 0}

    def on_run(run) -> None:  # type: ignore[no-untyped-def]
        runs.append(run)
        passes["n"] += 1
        if passes["n"] == 1:
            (root / "new.md").write_text("# New\n\nA freshly created document about gardening.\n")
            f = root / "doc0.md"
            f.write_text(f.read_text() + "\n\nAn extra paragraph about quarterly planning.\n")
            (root / "doc1.md").unlink()

    n = watch(app, [root], interval=0.0, stop=lambda: passes["n"] >= 2, on_run=on_run, sleep=lambda _s: None)
    assert n == 2
    assert runs[0].indexed == 4 and runs[0].pruned == 0
    assert runs[1].indexed == 2 and runs[1].pruned == 1 and runs[1].unchanged == 2  # new + edited; doc1 pruned
    assert app.searcher.search("gardening").results[0].citation.source_path.endswith("new.md")
    assert all("doc1.md" not in r.citation.source_path for r in app.searcher.search("Notes 1 detail").results)
    app.close()


def test_watch_keep_deleted_leaves_removed_files_indexed(tmp_path: Path) -> None:
    root = tmp_path / "kb"
    make_corpus(root, 2)
    app = build_app(cfg(tmp_path))
    index_paths(app, [root])
    (root / "doc1.md").unlink()
    watch(app, [root], 0.0, stop=lambda: True, on_run=lambda r: None, prune=False)
    assert any(app.manifest.get_doc(d)[0].source_path.endswith("doc1.md") for d in app.manifest.doc_ids())  # type: ignore[index]
    app.close()


def test_index_one_handles_a_single_changed_file(tmp_path: Path) -> None:
    root = tmp_path / "kb"
    make_corpus(root, 2)
    app = build_app(cfg(tmp_path))
    index_paths(app, [root])
    f = root / "doc0.md"
    f.write_text(f.read_text() + "\n\nSingle file update about warehouses.\n")
    run = index_one(app, f, [root])
    assert run.indexed == 1 and run.embedded >= 1
    assert index_one(app, f, [root]).unchanged == 1
    assert index_one(app, root / "pic.png" if (root / "pic.png").write_bytes(b"x") else f).skipped == {"excluded": 1}
    app.close()


# ------------------------------------------------------------------------------- misc behaviour
def test_systemic_failure_aborts_the_run_instead_of_failing_every_file(tmp_path: Path) -> None:
    root = tmp_path / "kb"
    make_corpus(root, 30)
    app = build_app(cfg(tmp_path))

    def broken_sync(meta, chunks, **kw):  # type: ignore[no-untyped-def]
        raise ConnectionError("index unreachable")

    app.writer.sync = broken_sync  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="20 files in a row failed.*index unreachable"):
        index_paths(app, [root])
    app.close()


def test_the_indexer_never_indexes_its_own_data_directory(tmp_path: Path) -> None:
    root = tmp_path / "kb"
    make_corpus(root, 2)
    app = build_app(cfg(tmp_path, data_dir=root / ".ragdata"))  # state lives INSIDE the indexed folder
    index_paths(app, [root])
    run = index_paths(app, [root])  # second pass: the parse cache and store now exist on disk inside the root
    assert run.unchanged == 4 and run.indexed == 0
    assert all(".ragdata" not in app.manifest.get_doc(d)[0].source_path for d in app.manifest.doc_ids())  # type: ignore[index]
    app.close()


def test_citation_names_are_repository_relative_and_unique_across_repos(tmp_path: Path) -> None:
    for name in ("alpha", "beta"):
        (tmp_path / name / ".git").mkdir(parents=True)
        (tmp_path / name / "src").mkdir()
        (tmp_path / name / "src" / "main.py").write_text(f"def run_{name}():\n    return 1\n")
    app = build_app(cfg(tmp_path))
    index_paths(app, [tmp_path / "alpha", tmp_path / "beta"])
    titles = {app.manifest.get_doc(d)[0].title for d in app.manifest.doc_ids()}  # type: ignore[index]
    assert titles == {"alpha/src/main.py", "beta/src/main.py"}
    assert rel_path(tmp_path / "alpha" / "src" / "main.py", None, [tmp_path / "alpha"]) == "alpha/src/main.py"
    app.close()


def test_config_files_are_searchable_as_code(tmp_path: Path) -> None:
    from rag.index.base import SearchFilter

    root = tmp_path / "kb"
    root.mkdir()
    (root / "Dockerfile").write_text("FROM python:3.11-slim\nRUN pip install uvicorn\nCMD [\"uvicorn\", \"app:main\"]\n")
    (root / "settings.toml").write_text("[server]\nport = 8443\nworkers = 4\n")
    app = build_app(cfg(tmp_path))
    assert index_paths(app, [root]).indexed == 2
    hit = app.searcher.search("uvicorn base image", SearchFilter(source_kinds=("code",))).results[0]
    assert hit.citation.source_path.endswith("Dockerfile")
    app.close()


def test_huge_generated_files_are_skipped_not_indexed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "kb"
    root.mkdir()
    (root / "bundle.js").write_text("x" * 100)
    monkeypatch.setattr(appmod, "MAX_TEXT_FILE_BYTES", 50)
    (root / "min.yml").write_text("a: " + "b" * 200)
    app = build_app(cfg(tmp_path))
    run = index_paths(app, [root])
    assert run.indexed == 0 and any("too large" in k for k in run.skipped)
    app.close()


def test_unknown_backend_names_are_rejected_clearly(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="MANIFEST_BACKEND"):
        build_app(cfg(tmp_path, manifest_backend="mongo"))


def test_new_settings_parse_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for k, v in {"INDEX_WORKERS": "4", "EMBED_MAX_RPM": "120", "SECRETS_ACTION": "skip", "TOOL_ACL_GROUPS": "hr,fin",
                 "WATCH_INTERVAL_SECONDS": "5"}.items():
        monkeypatch.setenv(k, v)
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert (s.index_workers, s.embed_max_rpm, s.secrets_action, s.tool_acl_groups, s.watch_interval_seconds) == (
        4, 120, "skip", "hr,fin", 5.0)


# --------------------------------------------------------------- Postgres (needs a real server)
@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="set TEST_DATABASE_URL to a throwaway Postgres database")
def test_postgres_manifest_passes_the_same_contract_as_sqlite() -> None:
    from rag.ingest.sync import StoredChunk
    from rag.store.manifest import DocMeta
    from rag.store.postgres import PostgresStore

    store = PostgresStore(os.environ["TEST_DATABASE_URL"])
    m = store.manifest
    doc = f"pgtest-{time.time_ns()}"
    meta = DocMeta(doc, "/data/x.md", "X", "md", acl_groups=("hr",), source_kind="doc", size=5, mtime_ns=7)
    chunks = [StoredChunk(f"{i:032x}", f"h{i}", f"k{i}", f"text {i}", ("A",), ("paragraph",), i, 1, 1, 0, 1, "", None)
              for i in range(3)]
    try:
        assert m.get_doc(doc) is None and m.chunks(doc) == []
        m.mark_dirty(doc)
        assert m.is_dirty(doc)
        assert m.commit(meta, chunks) == 1 and not m.is_dirty(doc)
        assert m.commit(meta, chunks[:2]) == 2
        assert m.get_doc(doc) == (meta, 2) and [c.ordinal for c in m.chunks(doc)] == [0, 1]
        store.cache.put(f"k-{doc}", [0.1, 1 / 3])
        assert store.cache.get(f"k-{doc}") == [0.1, 1 / 3]
    finally:
        m.remove(doc)
        store.close()
    assert True
