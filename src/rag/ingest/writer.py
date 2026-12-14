"""Step 5: apply a document update to the real index (and manifest), writing only what changed.

Order of operations is chosen so a crash at ANY point is harmless:
  1. work out the plan and all new chunk IDs (deterministic: a retry computes the same ones)
  2. embed whatever is new (the cache makes this free for text seen before)
  3. upsert new/re-embedded chunks      (idempotent)
  4. patch metadata of kept chunks      (idempotent)
  5. delete removed chunks              (idempotent)
  6. commit the manifest                (one transaction: the atomic swap; also clears the dirty mark)
The document is marked dirty just before step 3. If anything fails before step 6 the manifest still describes
the previous version and the mark stays set; the NEXT sync of that document first repairs the index from the
manifest (deleting strays, restoring and refreshing points), so even a different update converges
correctly. During steps 3-5 a reader can briefly see old and new variants of an edited chunk side by
side, but never a chunk go missing.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol

from rag import progress, usage
from rag.index.base import PUBLIC, ChunkRecord, VectorIndex, path_prefixes
from rag.index.text import SparseEncoder
from rag.ingest.chunker import Chunk
from rag.ingest.diff import DiffPolicy, plan_update
from rag.ingest.hashing import canonical, embedding_key, embedding_text, identity_hash
from rag.ingest.sync import StoredChunk, UpdateReport
from rag.ingest.trace import StageTrace, span
from rag.interfaces import Embedder
from rag.store.locks import DocLocks, NoLocks
from rag.store.manifest import DocMeta, Manifest

log = logging.getLogger(__name__)

_NAMESPACE = uuid.UUID("6f1c5f6e-2b0a-4a63-9a53-0d6f2f1e7d11")


class VectorCache(Protocol):
    def get(self, key: str) -> list[float] | None: ...
    def put(self, key: str, vector: list[float]) -> None: ...
    def all_keys(self) -> list[str]: ...
    def delete(self, keys: Sequence[str]) -> None: ...


def chunk_payload(meta: DocMeta, c: StoredChunk) -> dict[str, Any]:
    """Everything stored next to a chunk's vectors. Pure function of (document metadata, chunk)."""
    return {
        "doc_title": meta.title, "source_path": meta.source_path,
        "path_prefixes": path_prefixes(meta.source_path),
        "product": meta.product, "doc_version": meta.doc_version, "doc_type": meta.doc_type,
        "acl_groups": list(meta.acl_groups) or [PUBLIC], "owner_id": meta.owner_id,
        "section_path": list(c.section_path), "section": " > ".join(c.section_path),
        "kinds": list(c.kinds), "language": c.language,
        "page_start": c.page_start, "page_end": c.page_end,
        "start_line": c.start_line, "end_line": c.end_line,
        "content_hash": c.content_hash, "overlap_before": c.overlap_before, "ordinal": c.ordinal,
        "source_kind": meta.source_kind,
    }


@dataclass
class ReconcileReport:
    docs_checked: int = 0
    strays_deleted: int = 0
    missing_restored: int = 0
    orphan_docs_removed: int = 0


def doc_payload(meta: DocMeta) -> dict[str, Any]:
    """The part of every chunk's payload that comes from document metadata and can change without re-parsing."""
    return {"product": meta.product, "doc_version": meta.doc_version,
            "acl_groups": list(meta.acl_groups) or [PUBLIC], "owner_id": meta.owner_id}


class IndexWriter:
    def __init__(
        self,
        index: VectorIndex,
        manifest: Manifest,
        cache: VectorCache,
        embedder: Embedder,
        encoder: SparseEncoder | None = None,
        policy: DiffPolicy | None = None,
        locks: DocLocks | None = None,
    ) -> None:
        self.index, self.manifest, self.cache, self.embedder = index, manifest, cache, embedder
        self.encoder = encoder or SparseEncoder()
        self.policy = policy or DiffPolicy()
        self.locks: DocLocks = locks or NoLocks()
        self.embed_batch = 128  # vectors are cached after every batch, so a failure keeps what was already paid for
        self.embed_price_per_mtok: float | None = None  # set from the workspace settings: shows each upload's cost

    # ---------------------------------------------------------------------------------- helpers
    def _key(self, c: Any, title: str) -> str:
        return embedding_key(c, title, self.embedder.model, self.embedder.version)

    def _embed_missing(self, items: Mapping[str, str]) -> tuple[int, int]:
        """Ensure every key in `items` (key -> text) is in the cache. Returns (embedded, cache_hits)."""
        todo = list({k: t for k, t in items.items() if self.cache.get(k) is None}.items())
        i = 0
        if todo:
            progress.report("embed", done=0, total=len(todo))
        while i < len(todo):
            # an embedder that has learned its account's limits asks for smaller rounds, so little is lost on failure
            size = max(1, min(self.embed_batch, int(getattr(self.embedder, "preferred_batch", self.embed_batch))))
            batch = todo[i:i + size]
            vectors = self.embedder.embed_documents([t for _, t in batch])
            if len(vectors) != len(batch):
                raise RuntimeError("embedder returned the wrong number of vectors")
            for (k, _), v in zip(batch, vectors, strict=True):
                self.cache.put(k, list(v))
            i += len(batch)
            progress.report("embed", done=i, total=len(todo), waiting=None)
        return len(todo), len(items) - len(todo)

    def _record(self, meta: DocMeta, c: StoredChunk) -> ChunkRecord:
        vec = self.cache.get(c.embed_key)
        if vec is None:
            raise RuntimeError(f"missing vector for chunk {c.chunk_id}")
        return ChunkRecord(
            chunk_id=c.chunk_id, doc_id=meta.doc_id, ordinal=c.ordinal, text=c.text, dense=vec,
            sparse=self.encoder.encode_document(embedding_text(c, meta.title)),
            payload=chunk_payload(meta, c),
        )

    # -------------------------------------------------------------------------------------- sync
    def sync(self, meta: DocMeta, chunks: Sequence[Chunk], *, force_full: bool = False,
             trace: StageTrace | None = None) -> UpdateReport:
        with self.locks.hold(meta.doc_id):
            return self._sync(meta, chunks, force_full, trace)

    def _sync(self, meta: DocMeta, chunks: Sequence[Chunk], force_full: bool,
              trace: StageTrace | None = None) -> UpdateReport:
        if self.manifest.is_dirty(meta.doc_id):
            self._repair(meta.doc_id, deep=True)  # an earlier update was interrupted
        state = self.manifest.get_doc(meta.doc_id)
        old_meta, old_version = state if state else (None, 0)
        old = self.manifest.chunks(meta.doc_id)
        held = self.manifest.staged(meta.doc_id)  # from an update that failed, or handed over (replace_from)
        new_version = old_version + 1
        keys = [self._key(c, meta.title) for c in chunks]

        with span(trace, "diff") as step:
            if force_full:
                plan = plan_update([], [identity_hash(c.text) for c in chunks])
                keep_map: dict[int, int] = {}
                removed_idx = list(range(len(old)))
                reason, full = "forced", True
            else:
                # compared by words, so a parser's changed bold marks or bullet symbols are not an edit
                plan = plan_update([identity_hash(c.text) for c in old], [identity_hash(c.text) for c in chunks],
                                   self.policy)
                keep_map = {j: i for i, j in plan.keep}
                removed_idx = list(plan.remove)
                reason, full = plan.reason, plan.full_reindex
            added = list(plan.add)
            # a pipeline change (model, cleanup, chunking) re-embeds everything; otherwise a kept passage whose words
            # and context are the same reuses its vector even if only the formatting changed
            refresh = old_meta is not None and old_meta.pipeline_version != meta.pipeline_version
            reworded = [j for j, i in keep_map.items() if old[i].text != chunks[j].text]
            if not refresh and old_meta is not None:
                for j, i in keep_map.items():
                    if old[i].embed_key == keys[j]:
                        continue
                    same_words = (canonical(embedding_text(old[i], old_meta.title))
                                  == canonical(embedding_text(chunks[j], meta.title)))
                    if same_words:
                        keys[j] = old[i].embed_key
            step.update(kept=len(keep_map), added=len(added), removed=len(removed_idx), before=len(old),
                        after=len(chunks), full_reindex=full, reason=reason, formatting_only=len(reworded))

        stored: list[StoredChunk] = []
        for j, c in enumerate(chunks):
            cid = (old[keep_map[j]].chunk_id if j in keep_map
                   else uuid.uuid5(_NAMESPACE, f"{meta.doc_id}|{new_version}|{j}|{c.content_hash}").hex)
            stored.append(StoredChunk(cid, c.content_hash, keys[j], c.text, c.section_path, c.kinds, c.ordinal,
                                      c.page_start, c.page_end, c.start_line, c.end_line, c.overlap_before,
                                      c.language))

        # a changed pipeline (cleanup, chunking, keyword settings) rewrites the stored vectors of kept chunks too;
        # a kept passage with new formatting is rewritten with its text refreshed but its vector reused (no model call)
        in_place = [j for j, i in keep_map.items()
                    if refresh or old[i].embed_key != keys[j] or old[i].text != chunks[j].text]
        need = {keys[j]: embedding_text(chunks[j], meta.title) for j in [*added, *in_place]}
        if need:  # recorded BEFORE they exist: whatever happens next, these vectors are never left unowned
            self.manifest.stage(meta.doc_id, need)
        with span(trace, "embed") as step:
            with usage.collecting() as spent:  # this upload's own embedding tokens, as the provider reported them
                embedded, hits = self._embed_missing(need)
            tokens = spent.get("embed_tokens", 0)
            usage.add("embed_tokens", tokens)  # still counted for an answer that uploaded a file while answering
            for transient in ("done", "total", "waiting"):
                step.pop(transient, None)
            step.update(embedded=embedded, cache_hits=hits, model=type(self.embedder).__name__)
            if tokens:
                step["tokens"] = tokens
                if self.embed_price_per_mtok is not None:
                    step["cost_usd"] = round(tokens * self.embed_price_per_mtok / 1_000_000, 6)

        records = [self._record(meta, stored[j]) for j in [*added, *in_place]]
        moved = set(in_place)  # looked up once per kept chunk below
        updates: dict[str, dict[str, Any]] = {}
        for j, i in keep_map.items():
            if j in moved:
                continue
            new_p = chunk_payload(meta, stored[j])
            old_p = chunk_payload(old_meta or meta, old[i])
            diff = {k: v for k, v in new_p.items() if old_p.get(k) != v}
            if diff:
                updates[stored[j].chunk_id] = diff

        # steps 3-6 (see module docstring)
        removed_ids = [old[i].chunk_id for i in removed_idx]
        with span(trace, "index") as step:
            if records or updates or removed_idx:
                self.manifest.mark_dirty(meta.doc_id)
            if records:
                self.index.upsert(records)
            if updates:
                self.index.update_payload(updates)
            if removed_ids:
                self.index.delete(removed_ids)
            self.manifest.commit(meta, stored)
            step.update(written=len(records), removed=len(removed_ids), metadata_updates=len(updates),
                        total_chunks=len(stored))
        self._release(meta.doc_id, held | set(need), {c.embed_key for c in old} | held | set(need),
                      {c.embed_key for c in stored})
        return UpdateReport(
            kept=len(keep_map), added=len(added), removed=len(removed_ids), embedded=embedded,
            cache_hits=hits, reembedded_in_place=len(in_place), full_reindex=full, reason=reason,
        )

    def _release(self, doc_id: str, staged: set[str], had: set[str], kept: set[str]) -> None:
        """After an update is saved: its vectors are owned by its chunks now (unstaged), and every vector it had that
        the new version does not use (a changed or removed passage, a failed attempt's, a handed-over one that did not
        fit) is deleted, unless another document uses it. Cleanup never fails an update that is saved."""
        try:
            self.manifest.unstage(doc_id, staged)
            if had - kept:
                self.forget_vectors(had - kept)
        except Exception:
            log.exception("could not forget the old vectors of %s; `rag gc` removes them", doc_id)

    def _in_use(self) -> set[str]:
        """Every vector a stored chunk uses, or that an update is holding (embedded, not saved yet). Staged keys are
        read first: an update stages, embeds, saves its chunks and only then unstages, so a key moving from staged to
        saved meanwhile is seen in one of the two."""
        held = self.manifest.staged()
        return held | {c.embed_key for doc_id in self.manifest.doc_ids() for c in self.manifest.chunks(doc_id)}

    def collect_garbage(self) -> int:
        """Delete cached vectors that no stored chunk uses and no update holds (see `Manifest.stage`)."""
        cached = self.cache.all_keys()  # listed first: a vector saved after this is not a candidate
        used = self._in_use()
        dead = [k for k in cached if k not in used]
        self.cache.delete(dead)
        return len(dead)

    def rebuild_keywords(self, doc_id: str) -> int | None:
        """Rewrite a document's keyword (sparse) vectors with the current tokenizer, from the stored chunks and the
        cached dense vectors: no parsing and no embedding call. Returns the number of chunks rewritten (0 when the
        tokens cannot have changed: all-ASCII text gives the same tokens in every tokenizer version), or None when a
        vector is not cached (then nothing is written; read the file again instead)."""
        with self.locks.hold(doc_id):
            state = self.manifest.get_doc(doc_id)
            if state is None or self.manifest.is_dirty(doc_id):
                return None if state else 0
            meta, chunks = state[0], self.manifest.chunks(doc_id)
            if all(embedding_text(c, meta.title).isascii() for c in chunks):
                return 0
            if any(self.cache.get(c.embed_key) is None for c in chunks):
                return None
            self.index.upsert([self._record(meta, c) for c in chunks])
            return len(chunks)

    def update_meta(self, meta: DocMeta) -> None:
        """A change to access, owner, product or version only: ONE bulk payload update, no parsing, no embedding.
        The index is changed first (marked dirty beforehand), so a revocation takes effect immediately."""
        with self.locks.hold(meta.doc_id):
            if self.manifest.get_doc(meta.doc_id) is None:
                raise KeyError(f"unknown document {meta.doc_id}")
            chunks = self.manifest.chunks(meta.doc_id)
            self.manifest.mark_dirty(meta.doc_id)
            self.index.set_doc_payload(meta.doc_id, doc_payload(meta))
            self.manifest.commit(meta, chunks)

    def touch(self, meta: DocMeta) -> bool:
        """Record a new size and modification time for a document whose content is unchanged (no index change). Done
        under the document's lock, and only if the stored version is still the one `meta` was read from (same file
        hash, nothing interrupted): a sync that ran in between is never overwritten with stale chunks."""
        with self.locks.hold(meta.doc_id):
            state = self.manifest.get_doc(meta.doc_id)
            if state is None or self.manifest.is_dirty(meta.doc_id) or state[0].file_hash != meta.file_hash:
                return False
            self.manifest.commit(replace(state[0], size=meta.size, mtime_ns=meta.mtime_ns),
                                 self.manifest.chunks(meta.doc_id))
            return True

    def remove(self, doc_id: str, *, forget: bool = True) -> int:
        """Delete a document from the index and the manifest, and its vectors (those its chunks use and any an
        unfinished update embedded for it) unless another document uses them. `forget=False` when removing many
        files: take `vector_keys` first and forget them once at the end."""
        with self.locks.hold(doc_id):
            keys = self.vector_keys(doc_id)
            n = self._remove(doc_id)
        if forget and keys:
            self.forget_vectors(keys)
        return n

    def vector_keys(self, doc_id: str) -> set[str]:
        """Every cached vector a document holds: its chunks' and any embedded for it but not saved yet."""
        return {c.embed_key for c in self.manifest.chunks(doc_id)} | self.manifest.staged(doc_id)

    def forget_all(self) -> int:
        """Forget every document (manifest only) and the cached vectors they used: done when the embedding setup
        changes, because vectors of another model can never be used again and must not stay behind as copies of the
        content. Returns how many vectors were deleted."""
        keys = self.manifest.staged()
        for doc_id in self.manifest.doc_ids():
            keys |= self.vector_keys(doc_id)
            self.manifest.remove(doc_id)
        self.manifest.unstage()
        return self.forget_vectors(keys)

    def forget_vectors(self, keys: set[str]) -> int:
        """Delete these cached vectors unless a stored chunk still uses them (an identical passage in another file) or
        another update holds them. A removed file must not leave a numeric copy of its content behind."""
        if not keys:
            return 0
        dead = sorted(keys - self._in_use())
        self.cache.delete(dead)
        return len(dead)

    def _remove(self, doc_id: str) -> int:
        """Delete a document everywhere. Marked dirty first, then the index, then the manifest (which clears the mark):
        if the manifest step fails, the next sync or reconcile sees the mark and repairs the index from the manifest,
        so the file is never left "ready" with no passages behind it."""
        old = self.manifest.chunks(doc_id)
        ids = [c.chunk_id for c in old]
        if ids or self.manifest.get_doc(doc_id) is not None:
            self.manifest.mark_dirty(doc_id)
        if ids:
            self.index.delete(ids)
        stray = self.index.chunk_ids(doc_id)
        if stray:
            self.index.delete(sorted(stray))
        self.manifest.remove(doc_id)
        self.manifest.unstage(doc_id)  # the caller forgets these (`vector_keys`, taken before)
        return len(ids)

    def repair(self, doc_id: str, deep: bool = False) -> tuple[int, int]:
        with self.locks.hold(doc_id):
            return self._repair(doc_id, deep)

    def reconcile(self) -> ReconcileReport:
        """Compare manifest and index in BOTH directions and fix drift: points of unknown documents are deleted,
        missing or stale chunks are rewritten from the manifest. Safe to run any time (it locks per document)."""
        report = ReconcileReport()
        known = set(self.manifest.doc_ids())
        for doc_id in sorted(known):
            report.docs_checked += 1
            with self.locks.hold(doc_id):
                dirty = self.manifest.is_dirty(doc_id)
                strays, missing = self._repair(doc_id, deep=dirty)
                if dirty and (state := self.manifest.get_doc(doc_id)):
                    self.manifest.commit(state[0], self.manifest.chunks(doc_id))  # clears the dirty flag
            report.strays_deleted += strays
            report.missing_restored += missing
        for doc_id in sorted(self.index.doc_ids() - known):
            with self.locks.hold(doc_id):
                stray = sorted(self.index.chunk_ids(doc_id))
                self.index.delete(stray)
            report.orphan_docs_removed += 1
            report.strays_deleted += len(stray)
        return report

    def _repair(self, doc_id: str, deep: bool = False) -> tuple[int, int]:
        """Make the index match the manifest: delete stray points and restore missing ones from the cache.
        With deep=True every chunk is rewritten from the manifest (vectors, keyword vectors and payloads), which
        also heals points that exist but are stale. Returns (strays_deleted, missing_restored)."""
        expected = {c.chunk_id: c for c in self.manifest.chunks(doc_id)}
        actual = self.index.chunk_ids(doc_id)
        strays = sorted(actual - set(expected))
        if strays:
            self.index.delete(strays)
        missing = [expected[cid] for cid in sorted(set(expected) - actual)]
        state = self.manifest.get_doc(doc_id)
        rewrite = list(expected.values()) if deep else missing
        if rewrite and state:
            meta = state[0]
            self._embed_missing({c.embed_key: embedding_text(c, meta.title) for c in rewrite})
            self.index.upsert([self._record(meta, c) for c in rewrite])
        return len(strays), len(missing)
