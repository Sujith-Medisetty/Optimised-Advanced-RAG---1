"""Postgres manifest + embedding cache (production counterpart of the SQLite store).

NOTE: written against psycopg 3 and the same Manifest protocol as SqliteManifest, and covered by the shared
manifest contract tests, but NOT run against a live server in this repo's CI environment (none was available).
Set TEST_DATABASE_URL to a throwaway database to run those tests.
"""

from __future__ import annotations

import json
import threading
from array import array
from collections.abc import Iterable, Sequence
from dataclasses import asdict
from typing import Any

from rag.ingest.sync import StoredChunk
from rag.store.manifest import DocMeta, _chunk_from_json, _chunk_to_json, meta_from

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS docs (
    doc_id     TEXT PRIMARY KEY,
    version    INTEGER NOT NULL,
    meta       JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS chunks (
    doc_id   TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    ordinal  INTEGER NOT NULL,
    data     JSONB NOT NULL,
    PRIMARY KEY (doc_id, chunk_id)
) PARTITION BY HASH (doc_id);
DO $$
BEGIN
    FOR i IN 0..15 LOOP
        EXECUTE format(
            'CREATE TABLE IF NOT EXISTS chunks_p%s PARTITION OF chunks FOR VALUES WITH (MODULUS 16, REMAINDER %s)',
            i, i);
    END LOOP;
END $$;
CREATE INDEX IF NOT EXISTS chunks_doc_ordinal ON chunks (doc_id, ordinal);
CREATE TABLE IF NOT EXISTS dirty (doc_id TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS staged (doc_id TEXT NOT NULL, key TEXT NOT NULL, PRIMARY KEY (doc_id, key));
CREATE TABLE IF NOT EXISTS embeddings (
    key TEXT PRIMARY KEY,
    dim INTEGER NOT NULL,
    vec BYTEA NOT NULL
);
"""


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else json.loads(value)


class PostgresStore:
    def __init__(self, dsn: str, ensure_schema: bool = True) -> None:
        import psycopg

        self._conn = psycopg.connect(dsn, autocommit=True)
        self._lock = threading.RLock()
        if ensure_schema:
            with self._lock:
                self._conn.execute(SCHEMA_SQL)
        self.manifest = PostgresManifest(self)
        self.cache = PostgresEmbeddingCache(self)

    def run(self, sql: str, params: tuple[object, ...] = ()) -> list[Any]:
        with self._lock:
            cur = self._conn.execute(sql, params)
            return cur.fetchall() if cur.description else []

    def transaction(self, statements: list[tuple[str, tuple[object, ...]]]) -> None:
        with self._lock, self._conn.transaction():
            for sql, params in statements:
                self._conn.execute(sql, params)

    def close(self) -> None:
        self._conn.close()


class PostgresManifest:
    def __init__(self, store: PostgresStore) -> None:
        self._s = store

    def get_doc(self, doc_id: str) -> tuple[DocMeta, int] | None:
        rows = self._s.run("SELECT version, meta FROM docs WHERE doc_id=%s", (doc_id,))
        return (meta_from(_as_dict(rows[0][1])), int(rows[0][0])) if rows else None

    def docs(self) -> list[tuple[DocMeta, int]]:
        rows = self._s.run("SELECT version, meta FROM docs ORDER BY doc_id")
        return [(meta_from(_as_dict(meta)), int(version)) for version, meta in rows]

    def embed_keys(self) -> set[str]:
        return {str(r[0]) for r in self._s.run("SELECT DISTINCT data->>'embed_key' FROM chunks")}

    def chunks(self, doc_id: str) -> list[StoredChunk]:
        rows = self._s.run("SELECT data FROM chunks WHERE doc_id=%s ORDER BY ordinal", (doc_id,))
        return [_chunk_from_json(json.dumps(_as_dict(r[0]))) for r in rows]

    def saved(self, pairs: Sequence[tuple[str, str]]) -> set[str]:
        if not pairs:
            return set()
        rows = self._s.run("SELECT chunk_id FROM chunks WHERE (doc_id, chunk_id) IN ("
                           + ",".join("(%s,%s)" for _ in pairs) + ")", tuple(x for p in pairs for x in p))
        return {str(r[0]) for r in rows}

    def commit(self, meta: DocMeta, chunks: list[StoredChunk]) -> int:
        current = self.get_doc(meta.doc_id)
        version = (current[1] if current else 0) + 1
        stmts: list[tuple[str, tuple[object, ...]]] = [
            ("DELETE FROM chunks WHERE doc_id=%s", (meta.doc_id,)),
            ("DELETE FROM dirty WHERE doc_id=%s", (meta.doc_id,)),
            ("INSERT INTO docs (doc_id, version, meta) VALUES (%s,%s,%s::jsonb) "
             "ON CONFLICT (doc_id) DO UPDATE SET version=EXCLUDED.version, meta=EXCLUDED.meta, updated_at=now()",
             (meta.doc_id, version, json.dumps(asdict(meta)))),
        ]
        stmts += [("INSERT INTO chunks (doc_id, chunk_id, ordinal, data) VALUES (%s,%s,%s,%s::jsonb)",
                   (meta.doc_id, c.chunk_id, c.ordinal, _chunk_to_json(c))) for c in chunks]
        self._s.transaction(stmts)  # one transaction: the atomic version swap
        return version

    def remove(self, doc_id: str) -> list[StoredChunk]:
        old = self.chunks(doc_id)
        self._s.transaction([("DELETE FROM chunks WHERE doc_id=%s", (doc_id,)),
                             ("DELETE FROM dirty WHERE doc_id=%s", (doc_id,)),
                             ("DELETE FROM docs WHERE doc_id=%s", (doc_id,))])
        return old

    def doc_ids(self) -> list[str]:
        return [str(r[0]) for r in self._s.run("SELECT doc_id FROM docs ORDER BY doc_id")]

    def mark_dirty(self, doc_id: str) -> None:
        self._s.run("INSERT INTO dirty (doc_id) VALUES (%s) ON CONFLICT DO NOTHING", (doc_id,))

    def is_dirty(self, doc_id: str) -> bool:
        return bool(self._s.run("SELECT 1 FROM dirty WHERE doc_id=%s", (doc_id,)))

    def stage(self, doc_id: str, keys: Iterable[str]) -> None:
        self._s.transaction([("INSERT INTO staged (doc_id, key) VALUES (%s,%s) ON CONFLICT DO NOTHING", (doc_id, k))
                             for k in keys])

    def staged(self, doc_id: str | None = None) -> set[str]:
        rows = (self._s.run("SELECT key FROM staged WHERE doc_id=%s", (doc_id,)) if doc_id is not None
                else self._s.run("SELECT DISTINCT key FROM staged"))
        return {str(r[0]) for r in rows}

    def unstage(self, doc_id: str | None = None, keys: Iterable[str] | None = None) -> None:
        if keys is None:
            self._s.run(*(("DELETE FROM staged WHERE doc_id=%s", (doc_id,)) if doc_id is not None
                          else ("DELETE FROM staged", ())))
        elif doc_id is not None:
            self._s.transaction([("DELETE FROM staged WHERE doc_id=%s AND key=%s", (doc_id, k)) for k in keys])
        else:
            self._s.transaction([("DELETE FROM staged WHERE key=%s", (k,)) for k in keys])


class PostgresEmbeddingCache:
    def __init__(self, store: PostgresStore) -> None:
        self._s = store

    def get(self, key: str) -> list[float] | None:
        rows = self._s.run("SELECT vec FROM embeddings WHERE key=%s", (key,))
        if not rows:
            return None
        a = array("d")
        a.frombytes(bytes(rows[0][0]))
        return list(a)

    def has(self, key: str) -> bool:
        return bool(self._s.run("SELECT 1 FROM embeddings WHERE key=%s", (key,)))

    def put(self, key: str, vector: list[float]) -> None:
        self._s.run("INSERT INTO embeddings (key, dim, vec) VALUES (%s,%s,%s) "
                    "ON CONFLICT (key) DO UPDATE SET dim=EXCLUDED.dim, vec=EXCLUDED.vec",
                    (key, len(vector), array("d", vector).tobytes()))

    def all_keys(self) -> list[str]:
        return [str(r[0]) for r in self._s.run("SELECT key FROM embeddings")]

    def delete(self, keys: Sequence[str]) -> None:
        for key in keys:
            self._s.run("DELETE FROM embeddings WHERE key=%s", (key,))

    def __len__(self) -> int:
        return int(self._s.run("SELECT COUNT(*) FROM embeddings")[0][0])
