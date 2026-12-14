-- Production manifest schema (PostgreSQL). Applied automatically by rag.store.postgres.PostgresStore,
-- and identical to SCHEMA_SQL in that module (a test keeps them in sync).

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
