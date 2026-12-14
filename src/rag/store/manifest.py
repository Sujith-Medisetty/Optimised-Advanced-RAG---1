"""The manifest: the record of what is indexed for each document (the source of truth for the index).

The vector index holds searchable copies; the manifest says which chunks SHOULD exist for each document, with
their fingerprints. `commit` replaces a document's chunk list in one transaction (the atomic version swap), so
a crash can never leave the manifest half-updated; the index is reconciled against it.

Implementations: InMemoryManifest (tests), SqliteManifest (durable, single file, local use). A Postgres
implementation follows the same protocol for production (see migrations/001_init.sql).
"""

from __future__ import annotations

import json
import sqlite3
import threading
from array import array
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from rag.ingest.sync import StoredChunk


@dataclass(frozen=True)
class DocMeta:
    doc_id: str
    source_path: str
    title: str
    doc_type: str  # md | pdf | docx | ...
    product: str | None = None
    doc_version: str | None = None
    acl_groups: tuple[str, ...] = ()
    file_hash: str = ""
    parser: str = ""
    parser_version: str = ""
    pipeline_version: str = ""  # normalizer + chunker fingerprint
    source_kind: str = "doc"  # doc | data
    size: int = 0  # file size and mtime let an unchanged file be skipped without hashing it
    mtime_ns: int = 0
    owner_id: str = ""  # "" = shared (company) document; otherwise the user who owns a private document


class Manifest(Protocol):
    def get_doc(self, doc_id: str) -> tuple[DocMeta, int] | None: ...
    def chunks(self, doc_id: str) -> list[StoredChunk]: ...
    def saved(self, pairs: Sequence[tuple[str, str]]) -> set[str]:
        """Which of these (doc_id, chunk_id) passages belong to a saved version of their document. Search shows only
        these: a passage the index holds but the manifest does not was written by an update that has not finished
        (or failed halfway), so it is not part of any file yet."""
        ...

    def commit(self, meta: DocMeta, chunks: list[StoredChunk]) -> int:
        """Atomically replace the document's chunk list. Returns the new version number (1, 2, ...)."""
        ...

    def remove(self, doc_id: str) -> list[StoredChunk]: ...
    def doc_ids(self) -> list[str]: ...
    def mark_dirty(self, doc_id: str) -> None:
        """Called BEFORE the index is modified. `commit` clears it in the same transaction, so a dirty
        document means "an update was interrupted: the index may not match the manifest"."""
        ...

    def is_dirty(self, doc_id: str) -> bool: ...
    def stage(self, doc_id: str, keys: Iterable[str]) -> None:
        """Called BEFORE vectors are embedded for a document. They belong to it until an update saves them with its
        chunks (then the writer unstages them), so a failed or interrupted update's vectors are kept for a retry and
        deleted with the file, never left behind."""
        ...

    def staged(self, doc_id: str | None = None) -> set[str]:
        """The keys staged for one document, or for every document (None)."""
        ...

    def unstage(self, doc_id: str | None = None, keys: Iterable[str] | None = None) -> None:
        """Drop these keys (None: all) of one document (None: of every document)."""
        ...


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


def _chunk_to_json(c: StoredChunk) -> str:
    return json.dumps(asdict(c))


def _chunk_from_json(s: str) -> StoredChunk:
    d = json.loads(s)
    for gone in ("symbol", "symbol_kind"):  # rows stored before code search was removed
        d.pop(gone, None)
    d["section_path"] = tuple(d["section_path"])
    d["kinds"] = tuple(d["kinds"])
    return StoredChunk(**d)


class SqliteStore:
    """One SQLite file holding the manifest and the embedding cache."""

    def __init__(self, path: str | Path) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._lock = threading.RLock()
        with self._lock:
            self._conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS docs (doc_id TEXT PRIMARY KEY, version INTEGER NOT NULL, meta TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS chunks (
                    doc_id TEXT NOT NULL, chunk_id TEXT NOT NULL, ordinal INTEGER NOT NULL, data TEXT NOT NULL,
                    PRIMARY KEY (doc_id, chunk_id));
                CREATE INDEX IF NOT EXISTS chunks_doc_ord ON chunks (doc_id, ordinal);
                CREATE TABLE IF NOT EXISTS dirty (doc_id TEXT PRIMARY KEY);
                CREATE TABLE IF NOT EXISTS staged (doc_id TEXT NOT NULL, key TEXT NOT NULL, PRIMARY KEY (doc_id, key));
                CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, dim INTEGER NOT NULL, vec BLOB NOT NULL);
                """
            )
        self.manifest = SqliteManifest(self)
        self.cache = SqliteEmbeddingCache(self)

    def run(self, sql: str, params: tuple[object, ...] = ()) -> list[Any]:
        with self._lock:
            return list(self._conn.execute(sql, params))

    def transaction(self, statements: list[tuple[str, tuple[object, ...]]]) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                for sql, params in statements:
                    self._conn.execute(sql, params)
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def close(self) -> None:
        self._conn.close()


class SqliteManifest:
    def __init__(self, store: SqliteStore) -> None:
        self._s = store

    def get_doc(self, doc_id: str) -> tuple[DocMeta, int] | None:
        rows = self._s.run("SELECT version, meta FROM docs WHERE doc_id=?", (doc_id,))
        if not rows:
            return None
        version, meta = rows[0]
        d = json.loads(str(meta))
        d["acl_groups"] = tuple(d.get("acl_groups", ()))
        return DocMeta(**d), int(version)

    def chunks(self, doc_id: str) -> list[StoredChunk]:
        rows = self._s.run("SELECT data FROM chunks WHERE doc_id=? ORDER BY ordinal", (doc_id,))
        return [_chunk_from_json(str(r[0])) for r in rows]

    def saved(self, pairs: Sequence[tuple[str, str]]) -> set[str]:
        if not pairs:
            return set()
        rows = self._s.run("SELECT chunk_id FROM chunks WHERE (doc_id, chunk_id) IN (VALUES "
                           + ",".join("(?,?)" for _ in pairs) + ")", tuple(x for p in pairs for x in p))
        return {str(r[0]) for r in rows}

    def commit(self, meta: DocMeta, chunks: list[StoredChunk]) -> int:
        current = self.get_doc(meta.doc_id)
        version = (current[1] if current else 0) + 1
        stmts: list[tuple[str, tuple[object, ...]]] = [
            ("DELETE FROM chunks WHERE doc_id=?", (meta.doc_id,)),
            ("DELETE FROM dirty WHERE doc_id=?", (meta.doc_id,)),
            ("INSERT OR REPLACE INTO docs (doc_id, version, meta) VALUES (?,?,?)",
             (meta.doc_id, version, json.dumps(asdict(meta)))),
        ]
        stmts += [("INSERT INTO chunks (doc_id, chunk_id, ordinal, data) VALUES (?,?,?,?)",
                   (meta.doc_id, c.chunk_id, c.ordinal, _chunk_to_json(c))) for c in chunks]
        self._s.transaction(stmts)
        return version

    def remove(self, doc_id: str) -> list[StoredChunk]:
        old = self.chunks(doc_id)
        self._s.transaction([("DELETE FROM chunks WHERE doc_id=?", (doc_id,)),
                             ("DELETE FROM dirty WHERE doc_id=?", (doc_id,)),
                             ("DELETE FROM docs WHERE doc_id=?", (doc_id,))])
        return old

    def mark_dirty(self, doc_id: str) -> None:
        self._s.run("INSERT OR IGNORE INTO dirty (doc_id) VALUES (?)", (doc_id,))

    def is_dirty(self, doc_id: str) -> bool:
        return bool(self._s.run("SELECT 1 FROM dirty WHERE doc_id=?", (doc_id,)))

    def stage(self, doc_id: str, keys: Iterable[str]) -> None:
        self._s.transaction([("INSERT OR IGNORE INTO staged (doc_id, key) VALUES (?,?)", (doc_id, k)) for k in keys])

    def staged(self, doc_id: str | None = None) -> set[str]:
        rows = (self._s.run("SELECT key FROM staged WHERE doc_id=?", (doc_id,)) if doc_id is not None
                else self._s.run("SELECT DISTINCT key FROM staged"))
        return {str(r[0]) for r in rows}

    def unstage(self, doc_id: str | None = None, keys: Iterable[str] | None = None) -> None:
        if keys is None:
            self._s.run(*(("DELETE FROM staged WHERE doc_id=?", (doc_id,)) if doc_id is not None
                          else ("DELETE FROM staged", ())))
        elif doc_id is not None:
            self._s.transaction([("DELETE FROM staged WHERE doc_id=? AND key=?", (doc_id, k)) for k in keys])
        else:
            self._s.transaction([("DELETE FROM staged WHERE key=?", (k,)) for k in keys])

    def doc_ids(self) -> list[str]:
        return [str(r[0]) for r in self._s.run("SELECT doc_id FROM docs ORDER BY doc_id")]


class SqliteEmbeddingCache:
    """embedding key -> vector, durable (float64, lossless)."""

    def __init__(self, store: SqliteStore) -> None:
        self._s = store

    def get(self, key: str) -> list[float] | None:
        rows = self._s.run("SELECT vec FROM embeddings WHERE key=?", (key,))
        if not rows:
            return None
        a = array("d")
        a.frombytes(bytes(rows[0][0]))
        return list(a)

    def put(self, key: str, vector: list[float]) -> None:
        self._s.run("INSERT OR REPLACE INTO embeddings (key, dim, vec) VALUES (?,?,?)",
                    (key, len(vector), array("d", vector).tobytes()))

    def all_keys(self) -> list[str]:
        return [str(r[0]) for r in self._s.run("SELECT key FROM embeddings")]

    def delete(self, keys: Sequence[str]) -> None:
        for key in keys:
            self._s.run("DELETE FROM embeddings WHERE key=?", (key,))

    def __len__(self) -> int:
        return int(self._s.run("SELECT COUNT(*) FROM embeddings")[0][0])
