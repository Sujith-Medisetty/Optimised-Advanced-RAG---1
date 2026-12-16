"""Build the whole system from configuration, and index folders into it.

  EMBEDDER   hashing | voyage        RERANKER  lexical | voyage | cohere | none
  INDEX_BACKEND  qdrant | memory     MANIFEST_BACKEND  sqlite | postgres

Indexing is two phases per file so work can run in parallel without risking the index:
  prepare  (thread-safe, parallelisable): change check, parse, secrets handling, chunking
  apply    (always one at a time):        diff against what is stored, embed only new text, write, commit
A file is skipped without even being hashed when its size and modification time match what was indexed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

from rag import tables
from rag.config import Settings, parse_cache_dir, store_file
from rag.discovery.classify import classify
from rag.discovery.scanner import FileRecord, sha256_file, walk
from rag.embedding.hashing import HashingEmbedder
from rag.embedding.ratelimit import RateLimitedEmbedder
from rag.embedding.voyage import VoyageEmbedder
from rag.index.base import SEARCH_DB_DOWN, VectorIndex, unreachable
from rag.index.memory import InMemoryIndex
from rag.index.qdrant_index import QdrantIndex
from rag.index.qdrant_launcher import ensure_running as ensure_qdrant_running
from rag.index.qdrant_launcher import stop as stop_qdrant
from rag.index.text import TOKENIZER_VERSION, SparseEncoder
from rag.ingest.chunker import Chunk
from rag.ingest.headings import clean_heading
from rag.ingest.pipeline import (
    IngestConfig,
    authored,
    chunk_markdown,
    diff_policy,
    for_parser,
    heading_levels,
    ingest_config,
)
from rag.ingest.sync import UpdateReport
from rag.ingest.trace import StageTrace, span
from rag.ingest.writer import IndexWriter
from rag.interfaces import Embedder, EmbeddingError, ParsedDocument, ParserError
from rag.parsing.cache import ParseCache, parse_with_cache
from rag.parsing.factory import build_router
from rag.parsing.router import MANAGED, ParserRouter
from rag.search.rerank import CohereReranker, LexicalReranker, Reranker, VoyageReranker
from rag.search.searcher import SearchConfig, Searcher
from rag.security import secrets
from rag.store.locks import FileDocLocks
from rag.store.manifest import DocMeta, Manifest, SqliteStore
from rag.store.postgres import PostgresStore
from rag.trace import JsonlTracer

_DOC_NS = uuid.UUID("0b7a1c1e-6a52-4d3e-9a0e-2f1d7a4c9b01")
MAX_CONSECUTIVE_FAILURES = 20  # systemic trouble, not one bad document: stop instead of failing everything
# bump when cleanup or chunking CODE changes, so stored documents are processed again
# 6: each piece of a split block and each block joined across pages carries its own pages and lines; page breaks inside
#    code fences are counted; a table header is not carried into a new section; Unicode keyword tokens
# 7: a raised ordinal the parser split off its number is joined back ("3 rd March" -> "3rd March")
PIPELINE_REVISION = "7"


# ----------------------------------------------------------------------------------- builders
def embedding_identity(s: Settings) -> str:
    """What makes two embedding setups produce incompatible vectors: provider, model and size."""
    if s.embedder == "hashing":
        return f"hashing|{s.hashing_dimension}"
    return f"{s.embedder}|{s.voyage_embed_model}|{s.voyage_output_dimension or ''}"


def _record_file(s: Settings) -> Path:
    return s.data_dir / ".embedding.json"


def collection_for(s: Settings, identity: str) -> str:
    """The collection that holds the vectors of one embedding identity (model, dimension, input format)."""
    return f"{s.qdrant_collection}_{hashlib.sha1(identity.encode()).hexdigest()[:8]}"


def resolve_collection(s: Settings, identity: str) -> tuple[str, bool]:
    """(collection to use, pending). Vectors from different models cannot share a collection, so each embedding setup
    gets its own. `pending` = the setup changed since the data was indexed, so everything must be re-embedded."""
    try:
        saved = json.loads(_record_file(s).read_text())
    except (OSError, ValueError):
        return s.qdrant_collection, False  # first start (or an older install): keep the collection that is there
    if saved.get("identity") == identity:
        return str(saved.get("collection") or s.qdrant_collection), False
    return collection_for(s, identity), True


def drop_old_collection(s: Settings, old: str, current: str) -> None:
    """The embedding setup changed: the old collection's vectors can never be searched again, but its passages are a
    full copy of every file (deleted ones included). Delete it. Best effort: a failure is logged, not raised."""
    if s.index_backend != "qdrant" or not s.qdrant_url or not old or old == current:
        return
    try:
        from qdrant_client import QdrantClient

        client = QdrantClient(url=s.qdrant_url, api_key=s.qdrant_api_key or None, timeout=30)
        try:
            if client.collection_exists(old):
                client.delete_collection(old)
        finally:
            client.close()
    except Exception:
        logging.getLogger(__name__).exception("could not delete the old collection %s", old)


def _remember_embedding(s: Settings, identity: str, collection: str) -> None:
    _record_file(s).parent.mkdir(parents=True, exist_ok=True)
    _record_file(s).write_text(json.dumps({"identity": identity, "collection": collection}))


def _dimension_file(s: Settings) -> Path:
    return s.data_dir / ".embed_dimension"


def remember_dimension(s: Settings, embedder: Embedder) -> None:
    """Keep the vector size once known, so the app can start (and show Settings) before the key is saved."""
    if s.embedder != "voyage":
        return
    _dimension_file(s).parent.mkdir(parents=True, exist_ok=True)
    _dimension_file(s).write_text(json.dumps({"model": s.voyage_embed_model, "dimension": embedder.dimension}))


def known_dimension(s: Settings) -> int | None:
    if s.voyage_output_dimension:
        return s.voyage_output_dimension
    try:
        saved = json.loads(_dimension_file(s).read_text())
    except (OSError, ValueError):
        return None
    return int(saved["dimension"]) if saved.get("model") == s.voyage_embed_model else None


def build_embedder(s: Settings, deferred: bool = False) -> Embedder:
    """`deferred` (the web app): no key is held here; every call uses the key of the person it is made for."""
    inner: Embedder
    if s.embedder == "hashing":
        inner = HashingEmbedder(dimension=s.hashing_dimension)
    elif s.embedder == "voyage":
        inner = VoyageEmbedder(
            s.voyage_api_key, s.voyage_embed_model, dimension=known_dimension(s) if deferred else None,
            output_dimension=s.voyage_output_dimension, base_url=s.voyage_base_url,
            batch_size=s.voyage_batch_size, max_retries=s.parser_max_retries, defer_key=deferred,
        )
    else:
        raise ValueError(f"unknown EMBEDDER {s.embedder!r} (use 'hashing' or 'voyage')")
    return RateLimitedEmbedder(inner, s.embed_max_rpm) if s.embed_max_rpm > 0 else inner


def build_reranker(s: Settings, deferred: bool = False) -> Reranker | None:
    if s.reranker == "none":
        return None
    if s.reranker == "lexical":
        return LexicalReranker()
    if s.reranker == "voyage":  # command line without a key: rank with the offline reranker instead of failing
        if not s.voyage_api_key and not deferred:
            return LexicalReranker()
        return VoyageReranker(s.voyage_api_key, s.voyage_rerank_model, base_url=s.voyage_base_url,
                              defer_key=deferred)
    if s.reranker == "cohere":  # command line only: the web app offers Voyage
        return CohereReranker(s.cohere_api_key, s.cohere_rerank_model) if s.cohere_api_key else LexicalReranker()
    raise ValueError(f"unknown RERANKER {s.reranker!r} (use lexical, voyage, cohere or none)")


def build_index(s: Settings, dimension: int) -> VectorIndex:
    if s.index_backend == "memory":
        return InMemoryIndex(dimension)
    if s.index_backend == "qdrant":
        if not s.qdrant_url:
            raise ValueError("INDEX_BACKEND=qdrant needs QDRANT_URL (there is no embedded mode)")
        return QdrantIndex(dimension, s.qdrant_collection, url=s.qdrant_url, api_key=s.qdrant_api_key)
    raise ValueError(f"unknown INDEX_BACKEND {s.index_backend!r} (use 'qdrant' or 'memory')")


def search_config(s: Settings) -> SearchConfig:
    return SearchConfig(
        candidates=s.search_candidates, fuse_k=s.search_fuse_k, dense_weight=s.search_dense_weight,
        sparse_weight=s.search_sparse_weight, rerank_candidates=s.search_rerank_candidates, top_k=s.search_top_k,
        keep_share=s.search_keep_percent / 100, min_results=s.search_min_results, expand=s.search_expand,
        group_duplicates=s.search_group_duplicates, min_rerank_score=s.search_min_rerank_score,
    )


@dataclass
class App:
    settings: Settings
    embedder: Embedder
    index: VectorIndex
    manifest: Manifest
    cache: object
    writer: IndexWriter
    searcher: Searcher
    router: ParserRouter
    ingest: IngestConfig
    parse_cache: ParseCache
    store: SqliteStore  # local SQLite: manifest and embedding cache (unless Postgres is configured)
    pg: PostgresStore | None = None
    qdrant_proc: Any = None  # a Qdrant server this app started (stopped again on close); None if it was already up
    identity: str = ""  # which embedding setup the index was built with (see embedding_identity)
    collection: str = ""
    reindex_pending: bool = False  # the embedding setup changed: files must be embedded again before search works
    deferred: bool = False  # web app: service keys come from the person each call is for (see rag.credentials)

    def refresh(self, s: Settings) -> bool:
        """Apply changed settings while running (an admin saved workspace settings). Everything is built first and only
        then swapped in, so a bad value raises and leaves the running app untouched. Returns True when the embedding
        setup changed: a new index is started, the old one is deleted and EVERY file must be embedded again."""
        embedder = build_embedder(s, self.deferred)
        ident = embedding_identity(s)
        switched = ident != self.identity
        index = None
        collection = self.collection
        if switched:
            collection = collection_for(s, ident) if s.index_backend == "qdrant" else s.qdrant_collection
            index = build_index(s.model_copy(update={"qdrant_collection": collection}), embedder.dimension)
        reranker = build_reranker(s, self.deferred)
        router = build_router(s, self.deferred)
        if index is not None:
            old = self.index
            # nothing is indexed in the new collection yet; the old model's cached vectors are of no further use
            self.writer.forget_all()
            self.index = self.writer.index = self.searcher._index = index
            self.identity, self.collection, self.reindex_pending = ident, collection, True
            _remember_embedding(s, ident, collection)
            drop = getattr(old, "drop", None)  # the old collection holds a copy of every file: do not keep it
            if callable(drop):
                try:
                    drop()
                except Exception:
                    logging.getLogger(__name__).exception("could not delete the old collection")
            close = getattr(old, "close", None)
            if callable(close):
                close()
        self.embedder = self.writer.embedder = self.searcher._embedder = embedder
        self.writer.embed_price_per_mtok = s.voyage_embed_price_per_mtok
        self.searcher._reranker = reranker
        self.searcher.config = search_config(s)
        self.writer.policy = diff_policy(s)
        self.ingest = ingest_config(s)
        self.router = router
        self.settings = s
        if switched:
            remember_dimension(s, embedder)
        return switched

    def close(self) -> None:
        close = getattr(self.index, "close", None)
        if callable(close):
            close()
        stop_qdrant(self.qdrant_proc)
        self.store.close()
        if self.pg is not None:
            self.pg.close()


def build_app(s: Settings, ephemeral: bool = False, deferred: bool = False) -> App:
    """`ephemeral=True` keeps the index and the passage store in memory (to try a document set without touching the
    real ones); parsed text is still cached on disk, apart, in parse_cache/_eval.
    `deferred=True` (the web app) holds no service keys: each call uses its own person's keys."""
    embedder = build_embedder(s, deferred)
    if not ephemeral:
        try:
            remember_dimension(s, embedder)
        except EmbeddingError as exc:
            raise ValueError("First start with Voyage: the vector size is not known yet. Set VOYAGE_OUTPUT_DIMENSION "
                             "once (or start with the offline embedder and switch to Voyage in Settings).") from exc
    qdrant_proc = None
    if (not ephemeral and s.index_backend == "qdrant" and s.qdrant_url and s.qdrant_bin and s.qdrant_config):
        qdrant_proc = ensure_qdrant_running(s.qdrant_url, s.qdrant_bin, s.qdrant_config)  # no-op if already up
    identity = embedding_identity(s)
    collection, pending = (s.qdrant_collection, False) if ephemeral else resolve_collection(s, identity)
    try:
        index = build_index(s.model_copy(update={"index_backend": "memory"} if ephemeral
                                         else {"qdrant_collection": collection}), embedder.dimension)
    except BaseException:
        stop_qdrant(qdrant_proc)
        raise
    store = SqliteStore(":memory:" if ephemeral else store_file(s))
    pg: PostgresStore | None = None
    manifest: Manifest = store.manifest
    cache: object = store.cache
    if s.manifest_backend == "postgres" and not ephemeral:
        pg = PostgresStore(s.database_url)
        manifest, cache = pg.manifest, pg.cache
    elif s.manifest_backend not in ("sqlite", "postgres"):
        raise ValueError(f"unknown MANIFEST_BACKEND {s.manifest_backend!r} (use 'sqlite' or 'postgres')")
    encoder = SparseEncoder(avg_len=s.sparse_avg_len)
    locks = None if ephemeral else FileDocLocks(s.data_dir / "locks")
    writer = IndexWriter(index, manifest, cache, embedder, encoder, diff_policy(s), locks)  # type: ignore[arg-type]
    writer.embed_price_per_mtok = s.voyage_embed_price_per_mtok
    if pending:  # the data was indexed with a different embedding setup: start clean, files need re-embedding
        writer.forget_all()  # also the old model's cached vectors, which nothing can use any more
        if not ephemeral:
            try:
                previous = str(json.loads(_record_file(s).read_text()).get("collection") or "")
            except (OSError, ValueError):
                previous = ""
            drop_old_collection(s, previous, collection)
    if not ephemeral:
        _remember_embedding(s, identity, collection)
    tracer = JsonlTracer(s.trace_path) if s.trace_path and not ephemeral else None
    searcher = Searcher(index, embedder, encoder, build_reranker(s, deferred), search_config(s), tracer,
                        saved=manifest.saved)
    parse_dir = parse_cache_dir(s)
    return App(s, embedder, index, manifest, cache, writer, searcher, build_router(s, deferred), ingest_config(s),
               ParseCache(parse_dir / "_eval" if ephemeral else parse_dir), store, pg, qdrant_proc,
               identity, collection, pending, deferred)


# ---------------------------------------------------------------------------------- helpers
def open_store(s: Settings) -> SqliteStore | PostgresStore:
    """The saved store (manifest and embedding cache) the settings name, for code that reads it without building the
    whole app: SQLite by default, Postgres when MANIFEST_BACKEND says so. The caller closes it."""
    if s.manifest_backend == "postgres":
        return PostgresStore(s.database_url)
    return SqliteStore(store_file(s))


def doc_id_for(path: Path) -> str:
    return uuid.uuid5(_DOC_NS, str(path.resolve())).hex


def title_of(markdown: str, path: Path) -> str:
    """The first level-1 heading (either Markdown style) outside code blocks and front matter."""
    lines = markdown.replace("\r\n", "\n").split("\n")
    start = 0
    if lines and lines[0].rstrip() == "---":
        start = next((i + 1 for i in range(1, len(lines)) if lines[i].rstrip() in ("---", "...")), 0)
    fence = ""
    for i in range(start, len(lines)):
        line = lines[i]
        marker = re.match(r"^\s*(`{3,}|~{3,})", line)
        if fence:
            if marker and marker.group(1).startswith(fence):
                fence = ""
            continue
        if marker:
            fence = marker.group(1)
            continue
        if m := re.match(r"^\s{0,3}#\s+(.+?)\s*#*\s*$", line):
            return clean_heading(m.group(1))
        if line.strip() and i + 1 < len(lines) and re.match(r"^\s{0,3}=+\s*$", lines[i + 1]):
            return clean_heading(line)
    return path.stem.replace("_", " ").replace("-", " ")


def meta_rules_for(path: Path, rules: dict[str, dict[str, str]]) -> dict[str, str]:
    """Merge every matching rule. For each key the FIRST rule that sets it wins, so a broad rule that says nothing
    about acl_groups can never shadow (and so make public) a narrower rule that restricts the document."""
    posix = path.resolve().as_posix()
    merged: dict[str, str] = {}
    for pattern, meta in rules.items():
        if fnmatch(posix, pattern) or fnmatch(posix, "*/" + pattern):
            for key, value in meta.items():
                merged.setdefault(key, value)
    return merged


def pipeline_versions(app: App) -> dict[str, str]:
    base = "|".join([
        f"rev={PIPELINE_REVISION}", f"bm25len={app.settings.sparse_avg_len:g}", f"kw={TOKENIZER_VERSION}",
        app.ingest.chunker.fingerprint,
        f"{app.embedder.model}:{app.embedder.version}",
        # what is done with a credential changes the stored text. Named only when it is not the default, so files
        # indexed before this was part of the version do not all count as changed.
        *([f"secrets={app.settings.secrets_action}"] if app.settings.secrets_action != "redact" else []),
    ])
    return {
        "doc": f"{base}|{app.ingest.normalize!r}",
        "data": f"{base}|{app.ingest.normalize!r}|table=2",
    }


_SOURCE_KIND = {"doc": "doc", "data": "data", "code_python": "code", "code_other": "code", "config": "code"}
CODE_NOT_INDEXED = "source code files are not indexed: this workspace answers from documents and tables"


# ------------------------------------------------------------------------------------ results
@dataclass
class IndexRun:
    seen: int = 0
    indexed: int = 0
    unchanged: int = 0
    skipped: dict[str, int] = field(default_factory=dict)
    failed: list[tuple[str, str]] = field(default_factory=list)
    pruned: int = 0
    warnings: list[str] = field(default_factory=list)
    kept: int = 0
    added: int = 0
    removed: int = 0
    embedded: int = 0
    cache_hits: int = 0
    secrets_redacted: int = 0
    secrets_skipped: int = 0
    meta_updated: int = 0  # documents whose access/owner/product/version changed (no parsing, no embedding)
    seconds: float = 0.0

    def absorb(self, r: UpdateReport) -> None:
        self.kept += r.kept
        self.added += r.added
        self.removed += r.removed
        self.embedded += r.embedded
        self.cache_hits += r.cache_hits  # reused vectors of passages rewritten in place are already in it

    def skip(self, reason: str) -> None:
        self.skipped[reason] = self.skipped.get(reason, 0) + 1


@dataclass
class Prepared:
    path: Path
    doc_id: str
    outcome: str  # index | unchanged | touch | meta | remove | skip
    meta: DocMeta | None = None
    chunks: list[Chunk] = field(default_factory=list)
    note: str = ""
    redacted: int = 0


@dataclass
class Failed:
    path: Path
    error: str


# ----------------------------------------------------------------------------------- prepare


def read_cost(doc: ParsedDocument, from_cache: bool, price_per_page: float | None) -> dict[str, Any]:
    """What reading a file cost, for its parse step: pages, whether it came from the cache, and (for a paid reader
    with a price set) the dollars. A local reader and a re-read from the cache cost nothing."""
    out: dict[str, Any] = {"from_cache": from_cache}
    if doc.pages:
        out["pages"] = doc.pages
    if doc.parser in MANAGED:
        paid = 0 if from_cache else (doc.pages or 0)
        out["paid_pages"] = paid
        if price_per_page is not None and (paid or from_cache):
            out["cost_usd"] = round(paid * price_per_page, 6)
    return out


def prepare(app: App, rec: FileRecord, versions: dict[str, str], owner_id: str = "",
            trace: StageTrace | None = None, force: bool = False) -> Prepared:
    s = app.settings
    path = Path(rec.path)
    doc_id = doc_id_for(path)
    source_kind = _SOURCE_KIND[rec.kind]
    rules = meta_rules_for(path, s.doc_meta_rules)
    acl = tuple(x.strip() for x in rules.get("acl_groups", "").split(",") if x.strip())
    existing = app.manifest.get_doc(doc_id)
    dirty = app.manifest.is_dirty(doc_id) or force  # `force`: read the file again even though it looks unchanged
    if source_kind == "code":  # source code is not part of this workspace; an older indexed copy must go
        return Prepared(path, doc_id, "remove" if existing else "skip", note=CODE_NOT_INDEXED)
    pv = versions[source_kind]

    def same_settings(m: DocMeta) -> bool:
        return (m.product, m.doc_version, m.acl_groups, m.source_kind, m.pipeline_version, m.owner_id) == (
            rules.get("product"), rules.get("doc_version"), acl, source_kind, pv, owner_id)

    if existing and not dirty and same_settings(existing[0]) and (existing[0].size, existing[0].mtime_ns) == (
            rec.size, rec.mtime_ns):
        return Prepared(path, doc_id, "unchanged")  # not even hashed
    if (existing and not dirty and not same_settings(existing[0]) and existing[0].source_kind == source_kind
            and existing[0].pipeline_version == pv
            and ((existing[0].size, existing[0].mtime_ns) == (rec.size, rec.mtime_ns)
                 or sha256_file(path) == existing[0].file_hash)):
        # only the metadata changed (access, owner, product, version): no parsing, no embedding
        return Prepared(path, doc_id, "meta", replace(
            existing[0], product=rules.get("product"), doc_version=rules.get("doc_version"), acl_groups=acl,
            owner_id=owner_id, size=rec.size, mtime_ns=rec.mtime_ns))
    with span(trace, "fingerprint") as step:
        file_hash = sha256_file(path)
        step.update(sha256=file_hash[:12], bytes=rec.size, previous=existing[0].file_hash[:12] if existing else None)
    if existing and not dirty and same_settings(existing[0]) and existing[0].file_hash == file_hash:
        return Prepared(path, doc_id, "touch", replace(existing[0], size=rec.size, mtime_ns=rec.mtime_ns))

    def drop(note: str, redacted: int = 0) -> Prepared:
        """This file must not be searchable. If an older version is indexed, it has to go."""
        return Prepared(path, doc_id, "remove" if existing else "skip", note=note, redacted=redacted)

    parser, parser_version = "", ""
    table_secrets: list[str] = []
    if source_kind == "doc":
        with span(trace, "parse") as step:
            doc, from_cache = parse_with_cache(app.router, app.parse_cache, path, file_hash)
            step.pop("now", None)
            step.update(parser=doc.parser, characters=len(doc.markdown))
            step.update(read_cost(doc, from_cache, s.parser_price_per_page))
        text, parser, parser_version = doc.markdown, doc.parser, doc.parser_version
        if parser != "plain" and rec.size and not text.strip():
            raise ParserError(f"{parser} returned no text for {path.name}; keeping what was indexed before")
    elif source_kind == "data":
        if not tables.supports(path):
            return drop("data format not supported")
        try:
            with span(trace, "parse") as step:
                text = tables.summarize(path, scrub=s.secrets_action != "off", found=table_secrets,
                                        cache_dir=s.data_dir / "tables")
                try:  # the query copy and its data profile now, so the first question does not wait for them
                    profiled = tables.prepare(path, s.secrets_action != "off", s.data_dir / "tables")
                except Exception:
                    profiled = 0
                step.update(profiled=profiled, engine=("DuckDB + Parquet" if tables.is_big(path) else
                                    "openpyxl, one summary per sheet" if path.suffix.lower() == ".xlsx" else
                                    "streaming read"),
                            rows_indexed=False, secrets_masked=len(table_secrets))
            parser, parser_version = "table-summary", "1"
        except Exception as exc:  # openpyxl / csv raise many types
            raise ParserError(f"cannot read table {path.name}: {exc}") from exc
    now = path.stat()
    if (now.st_size, now.st_mtime_ns) != (rec.size, rec.mtime_ns):
        # hashed and parsed at different moments: storing this would pair new text with the old file hash
        raise OSError(f"{path.name} changed while it was being indexed; it is picked up on the next run")
    redacted = 0
    with span(trace, "redact") as step:
        if s.secrets_action != "off":
            cleaned, findings = secrets.redact(text)  # one pass finds and masks every secret
            kinds = {f.kind for f in findings} | set(table_secrets)
            if kinds and s.secrets_action == "skip":
                step.update(found=len(findings) + len(table_secrets), action="skipped the file")
                return drop(f"secrets ({','.join(sorted(kinds))})", redacted=len(findings) + len(table_secrets))
            text = cleaned
            redacted = len(findings) + len(table_secrets)
        step.update(found=redacted, action=s.secrets_action)

    prior_levels = None  # a new version keeps the last one's heading levels (a parser can flip some between reads)
    if (existing and existing[0].parser == parser and not authored(parser)
            and (existing[0].file_hash, existing[0].parser_version) != (file_hash, parser_version)):
        old = app.parse_cache.get(existing[0].file_hash, existing[0].parser, existing[0].parser_version)
        if old is not None:
            prior_levels = heading_levels(old.markdown, for_parser(app.ingest, parser))
    with span(trace, "chunk") as step:
        chunks = chunk_markdown(text, for_parser(app.ingest, parser), prior_levels)
        step.update(chunks=len(chunks), strategy=("one short summary per file (per sheet for Excel)"
                                                  if source_kind == "data" else
                                                  "sections are hard walls, about 500 tokens (120-800)"))
    title = title_of(text, path)
    if not chunks:
        return drop("empty after parsing")
    meta = DocMeta(
        doc_id, str(path.resolve()), title, rec.ext.lstrip(".") or "txt", rules.get("product"),
        rules.get("doc_version"), acl, file_hash, parser, parser_version, pv, source_kind, rec.size, rec.mtime_ns,
        owner_id,
    )
    return Prepared(path, doc_id, "index", meta, chunks, redacted=redacted)


def _safe_prepare(app: App, rec: FileRecord, versions: dict[str, str],
                  owner_id: str = "", trace: StageTrace | None = None, force: bool = False) -> Prepared | Failed:
    try:
        return prepare(app, rec, versions, owner_id, trace, force)
    except (ParserError, OSError) as exc:
        return Failed(Path(rec.path), str(exc))
    except Exception as exc:  # a malformed file must never abort a whole run
        return Failed(Path(rec.path), f"{type(exc).__name__}: {exc}")


# ------------------------------------------------------------------------------------- apply
def apply(app: App, p: Prepared | Failed, run: IndexRun, on_file: Callable[[str], None] | None,
          trace: StageTrace | None = None) -> None:
    if isinstance(p, Failed):
        run.failed.append((str(p.path), p.error))
        return
    if p.outcome == "unchanged":
        run.unchanged += 1
    elif p.outcome == "meta" and p.meta is not None:
        app.writer.update_meta(p.meta)
        run.meta_updated += 1
    elif p.outcome == "touch" and p.meta is not None:
        app.writer.touch(p.meta)  # under the document's lock; skipped if a sync changed it meanwhile
        run.unchanged += 1
    elif p.outcome == "remove":
        app.writer.remove(p.doc_id)
        run.secrets_skipped += 1 if p.redacted else 0
        run.skip(p.note)
    elif p.outcome == "skip":
        run.secrets_skipped += 1 if p.redacted else 0
        run.skip(p.note)
    elif p.meta is not None:
        run.absorb(app.writer.sync(p.meta, p.chunks, trace=trace))
        run.secrets_redacted += p.redacted
        run.indexed += 1
        if on_file:
            on_file(str(p.path))  # each file indexed


# ----------------------------------------------------------------------------------- driver
def index_paths(
    app: App,
    roots: Iterable[Path],
    prune: bool = False,
    on_file: Callable[[str], None] | None = None,
    workers: int | None = None,
    owner_id: str = "",
) -> IndexRun:
    """Index every supported file under `roots`: documents and tables. `owner_id` makes the
    documents private to that user ("" = shared company documents)."""
    started = time.perf_counter()
    root_list = [Path(r).expanduser() for r in roots]
    n_workers = max(1, workers if workers is not None else app.settings.index_workers)
    versions = pipeline_versions(app)
    run = IndexRun()
    seen_ids: set[str] = set()

    consecutive = {"failures": 0}

    def handle(result: Prepared | Failed) -> None:
        run.seen += 1
        before = len(run.failed)
        try:
            apply(app, result, run, on_file)
        except Exception as exc:  # a write error (disk full, index hiccup) fails THIS file, not the whole run
            reason = SEARCH_DB_DOWN if unreachable(exc) else f"{type(exc).__name__}: {exc}"
            run.failed.append((str(result.path), reason))
        consecutive["failures"] = consecutive["failures"] + 1 if len(run.failed) > before else 0
        if consecutive["failures"] >= MAX_CONSECUTIVE_FAILURES:
            raise RuntimeError(
                f"aborting: {MAX_CONSECUTIVE_FAILURES} files in a row failed (is the index or database down?). "
                f"Last error: {run.failed[-1][1]}")

    own_data = str(app.settings.data_dir.resolve()) + os.sep  # never index the system's own state

    def eligible(rec: FileRecord) -> bool:
        if rec.path.startswith(own_data):
            return False
        if rec.kind == "excluded":
            run.skip("excluded")
            return False
        seen_ids.add(doc_id_for(Path(rec.path)))
        return True

    unreadable: list[Path] = []
    found_in: set[Path] = set()  # roots that yielded at least one file
    resolved = [r.resolve() for r in root_list]

    def discover() -> Iterable[FileRecord]:
        for root in resolved:
            for rec in walk([root], app.settings.ragignore_path, unreadable):
                found_in.add(root)
                yield rec

    records = discover()
    if n_workers == 1:
        for rec in records:
            if eligible(rec):
                handle(_safe_prepare(app, rec, versions, owner_id))
    else:
        window: deque[Future[Prepared | Failed]] = deque()
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for rec in records:
                if not eligible(rec):
                    continue
                window.append(pool.submit(_safe_prepare, app, rec, versions, owner_id))
                while len(window) >= n_workers * 4:  # bounded memory; results are applied in order
                    handle(window.popleft().result())
            while window:
                handle(window.popleft().result())

    for root in resolved:
        if not root.exists():
            run.warnings.append(f"{root} does not exist; nothing under it was changed")
    run.warnings.extend(f"cannot read {p}; nothing under it was pruned" for p in unreadable)
    if prune:
        _prune(app, resolved, found_in, unreadable, seen_ids, run)
    run.seconds = time.perf_counter() - started
    return run


def _under(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _prune(app: App, roots: list[Path], found_in: set[Path], unreadable: list[Path], seen: set[str],
           run: IndexRun) -> None:
    """Remove documents whose files are gone. Absence is only believed where the folder was actually read:
    a missing, empty (an unmounted volume looks like this) or unreadable location removes nothing."""
    indexed = {m.doc_id: Path(m.source_path) for m, _ in app.manifest.docs()}
    protected = list(unreadable)
    for root in roots:
        if root.exists() and root not in found_in and any(_under(p, root) for p in indexed.values()):
            run.warnings.append(f"{root} contains no files; refusing to prune it (delete the files one folder "
                                "at a time, or remove the index, if this is intended)")
        if root not in found_in:
            protected.append(root)
    for doc_id, path in indexed.items():
        if doc_id in seen or not any(_under(path, r) for r in roots):
            continue
        if any(_under(path, p) for p in protected):
            continue
        state = app.manifest.get_doc(doc_id)
        app.writer.remove(doc_id)
        if state is not None:
            _forget_copies(app, state[0])
        run.pruned += 1


def _forget_copies(app: App, meta: DocMeta) -> None:
    """The parsed text and the table copy of a file that is gone are copies of its content: drop them too (as the web
    app does), unless another indexed file has exactly this content."""
    path = Path(meta.source_path)
    if tables.supports(path):
        tables.forget(path, app.settings.data_dir / "tables")
    if meta.file_hash and not any(o.file_hash == meta.file_hash for o, _ in app.manifest.docs()):
        app.parse_cache.forget(meta.file_hash, meta.parser, meta.parser_version)


def index_one(app: App, path: Path, owner_id: str = "",
              trace: StageTrace | None = None, force: bool = False) -> IndexRun:
    """Index (or refresh) a single file. Used by workers and watchers that react to one change event."""
    path = Path(path).expanduser()
    run = IndexRun()
    if path.is_symlink():  # an upload must never pull in a file from somewhere else
        run.skip("symlink")
        return run
    st = path.stat()
    kind, _ = classify(path)
    if kind == "excluded":
        run.skip("excluded")
        return run
    rec = FileRecord(str(path), kind, path.suffix.lower(), st.st_size, st.st_mtime_ns)
    run.seen = 1
    prepared = _safe_prepare(app, rec, pipeline_versions(app), owner_id, trace, force)
    apply(app, prepared, run, None, trace)
    if trace is not None:
        outcome = "failed" if isinstance(prepared, Failed) else prepared.outcome
        reasons = {"unchanged": "the file is identical to the indexed version", "touch": "same content as before",
                   "meta": "only access or labels changed", "failed": "an earlier step failed",
                   "remove": "the file must not be searchable",
                   "skip": prepared.note if isinstance(prepared, Prepared) else ""}
        trace.finish(reasons.get(outcome) or "not needed")
    return run


def watch(
    app: App,
    roots: Iterable[Path],
    interval: float,
    stop: Callable[[], bool],
    on_run: Callable[[IndexRun], None],
    prune: bool = True,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Poll for changes. Each pass is cheap when nothing changed (no file is hashed unless its size or
    modification time moved). Returns the number of passes made."""
    root_list = list(roots)
    passes = 0
    while True:
        on_run(index_paths(app, root_list, prune=prune))
        passes += 1
        if stop():
            return passes
        waited = 0.0
        while waited < interval and not stop():
            sleep(min(0.25, interval - waited))
            waited += 0.25
        if stop():
            return passes
