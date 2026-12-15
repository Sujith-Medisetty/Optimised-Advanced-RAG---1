from __future__ import annotations

from pathlib import Path

import pytest

from rag.ingest.sync import StoredChunk
from rag.store.manifest import DocMeta, SqliteStore
from reference import InMemoryManifest
from stack import make_stack


def chunk(i: int, doc: str = "d") -> StoredChunk:
    return StoredChunk(f"{i:032x}", f"hash{i}", f"key{i}", f"text {i}", ("A", "B"), ("paragraph", "code"), i,
                       1, 2, 10 * i, 10 * i + 5, "overlap", "python")


META = DocMeta("d", "/data/d.md", "Doc", "md", product="p", doc_version="v2", acl_groups=("hr", "fin"),
               file_hash="abc", parser="plain", parser_version="1", pipeline_version="x")


@pytest.fixture(params=["memory", "sqlite"])
def manifest(request: pytest.FixtureRequest, tmp_path: Path):  # type: ignore[no-untyped-def]
    return InMemoryManifest() if request.param == "memory" else SqliteStore(tmp_path / "m.sqlite").manifest


def test_commit_versions_and_round_trip(manifest) -> None:  # type: ignore[no-untyped-def]
    assert manifest.get_doc("d") is None and manifest.chunks("d") == []
    assert manifest.commit(META, [chunk(2), chunk(1)]) == 1
    assert manifest.commit(META, [chunk(0), chunk(1), chunk(2)]) == 2
    meta, version = manifest.get_doc("d")
    assert version == 2 and meta == META
    got = manifest.chunks("d")
    assert [c.ordinal for c in got] == [0, 1, 2] and got[0] == chunk(0)  # fully lossless, tuples restored
    assert isinstance(got[0].section_path, tuple) and isinstance(got[0].kinds, tuple)


def test_commit_replaces_rather_than_merges(manifest) -> None:  # type: ignore[no-untyped-def]
    manifest.commit(META, [chunk(0), chunk(1), chunk(2)])
    manifest.commit(META, [chunk(5)])
    assert [c.chunk_id for c in manifest.chunks("d")] == [chunk(5).chunk_id]


def test_documents_are_independent_and_removable(manifest) -> None:  # type: ignore[no-untyped-def]
    other = DocMeta("e", "/data/e.md", "E", "md")
    manifest.commit(META, [chunk(0)])
    manifest.commit(other, [chunk(1), chunk(2)])
    assert manifest.doc_ids() == ["d", "e"]
    removed = manifest.remove("d")
    assert [c.chunk_id for c in removed] == [chunk(0).chunk_id]
    assert manifest.get_doc("d") is None and manifest.chunks("d") == [] and len(manifest.chunks("e")) == 2
    assert manifest.remove("d") == []  # removing twice is harmless


def test_saved_lists_only_passages_of_a_saved_version(manifest) -> None:  # type: ignore[no-untyped-def]
    manifest.commit(META, [chunk(0), chunk(1)])
    manifest.commit(DocMeta("e", "/data/e.md", "E", "md"), [chunk(2)])
    pairs = [("d", chunk(0).chunk_id), ("d", chunk(1).chunk_id), ("d", chunk(9).chunk_id),  # 9: written, not saved
             ("e", chunk(2).chunk_id), ("e", chunk(0).chunk_id), ("x", chunk(3).chunk_id)]  # e has no chunk 0
    assert manifest.saved(pairs) == {chunk(0).chunk_id, chunk(1).chunk_id, chunk(2).chunk_id}
    assert manifest.saved([]) == set()
    manifest.commit(META, [chunk(1)])  # a newer version without chunk 0
    assert manifest.saved([("d", chunk(0).chunk_id), ("d", chunk(1).chunk_id)]) == {chunk(1).chunk_id}


def test_sqlite_state_survives_reopening(tmp_path: Path) -> None:
    path = tmp_path / "persist.sqlite"
    s1 = SqliteStore(path)
    s1.manifest.commit(META, [chunk(0), chunk(1)])
    s1.cache.put("k", [0.1, 0.2, 1 / 3])
    s1.close()
    s2 = SqliteStore(path)
    assert s2.manifest.get_doc("d") == (META, 1) and len(s2.manifest.chunks("d")) == 2
    assert s2.cache.get("k") == [0.1, 0.2, 1 / 3]  # float64, bit-exact


def test_sqlite_commit_is_atomic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = SqliteStore(tmp_path / "a.sqlite")
    store.manifest.commit(META, [chunk(0), chunk(1)])
    bad = [chunk(2), chunk(2)]  # duplicate chunk_id: violates the primary key mid-transaction
    with pytest.raises(Exception, match="UNIQUE|constraint"):
        store.manifest.commit(META, bad)
    # the failed commit left the previous version completely intact
    assert store.manifest.get_doc("d")[1] == 1  # type: ignore[index]
    assert [c.chunk_id for c in store.manifest.chunks("d")] == [chunk(0).chunk_id, chunk(1).chunk_id]


def test_embedding_cache_basics(tmp_path: Path) -> None:
    cache = SqliteStore(tmp_path / "c.sqlite").cache
    assert cache.get("missing") is None and len(cache) == 0
    cache.put("a", [1.0, 2.0])
    cache.put("a", [3.0, 4.0])  # overwrite
    cache.put("b", [])
    assert cache.get("a") == [3.0, 4.0] and cache.get("b") == [] and len(cache) == 2


def test_sqlite_store_works_in_memory_mode() -> None:
    store = SqliteStore(":memory:")
    store.manifest.commit(META, [chunk(0)])
    assert store.manifest.doc_ids() == ["d"]


def test_stack_with_sqlite_manifest_round_trips_a_real_ingest(tmp_path: Path) -> None:
    s = make_stack("memory", "sqlite", tmp_path)
    s.ingest("# T\n\n" + "\n\n".join(f"Paragraph {i} has words about topic {i * 3}." for i in range(30)))
    assert s.manifest.chunks("d1") and s.manifest.get_doc("d1")[1] == 1  # type: ignore[index]


def test_the_migration_file_matches_the_postgres_schema_in_code() -> None:
    from pathlib import Path as _P

    from rag.store.postgres import SCHEMA_SQL

    migration = (_P(__file__).resolve().parent.parent / "migrations" / "001_init.sql").read_text()
    assert migration.endswith(SCHEMA_SQL) and "PARTITION BY HASH (doc_id)" in migration
