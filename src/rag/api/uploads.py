"""Uploads: save safely, index in the background, keep the record in step with what the index really holds.

Shared ("company") files are added by admins and readable by every member; personal files belong to one user.
Every upload is a NEW file, even when its name matches another file (each lives in its own folder), because names
are not identities. A file is only ever REPLACED on explicit request (`replace`): the incremental pipeline then
re-embeds only the chunks that changed.

Indexing runs on ONE worker thread (writes to the index are serialized anyway), so a burst of uploads queues
instead of competing for memory.
"""

from __future__ import annotations

import logging
import queue
import re
import shutil
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from rag import credentials, progress, tables
from rag.api.db import AppDB, new_id
from rag.app import App, doc_id_for, index_one
from rag.discovery.classify import classify
from rag.ingest.trace import Plan, StageTrace

log = logging.getLogger(__name__)
CHUNK = 1024 * 1024
_SAFE = re.compile(r"[^A-Za-z0-9._() \-]")

# The steps of each kind of file, in order. Source code is not here: it is never ingested (see PIPELINE_BLUEPRINT).
DOC_PLAN: Plan = [("upload", "Upload"), ("fingerprint", "Fingerprint"), ("parse", "Parse to Markdown"),
                  ("redact", "Scan for secrets"), ("chunk", "Split into chunks"), ("diff", "Diff against last version"),
                  ("embed", "Embed changed chunks"), ("index", "Write to index")]
TABLE_PLAN: Plan = [("upload", "Upload"), ("fingerprint", "Fingerprint"), ("parse", "Profile the table"),
                    ("redact", "Scan for secrets"), ("chunk", "Summarise into chunks"),
                    ("diff", "Diff against last version"), ("embed", "Embed changed chunks"),
                    ("index", "Write to index")]


def plan_for(filename: str) -> tuple[str, Plan]:
    table = filename.lower().endswith((".csv", ".tsv", ".xlsx"))
    return ("table", TABLE_PLAN) if table else ("document", DOC_PLAN)


class UploadError(Exception):
    """The upload was refused; the message is meant for the user. `status` is the HTTP code."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def safe_filename(name: str) -> str:
    base = _SAFE.sub("_", Path(name.replace("\\", "/")).name).strip(" .")
    if not base or base in {".", ".."}:
        raise UploadError("the file needs a name")
    return base[:120]


def tidy(message: str) -> str:
    """Drop the technical class name our own plain-language errors carry."""
    return re.sub(r"^(EmbeddingError|ParserError|RerankError): ", "", message)


class UploadManager:
    def __init__(self, app: App, db: AppDB, root: Path, max_mb: int,
                 creds: Callable[[str], Mapping[str, str]] | None = None) -> None:
        """`creds(user_id)`: that person's own service keys. A file is read and embedded with the keys of the person it
        was uploaded for, never with anyone else's."""
        self.app, self.db = app, db
        self._creds = creds or (lambda _uid: {})
        self._force: set[str] = set()  # files being read again even though they look unchanged
        self.quota_mb = 0
        self.root = root.resolve()
        self.max_bytes = max_mb * 1024 * 1024
        self._queue: queue.Queue[tuple[str, str] | None] = queue.Queue()
        self._thread = threading.Thread(target=self._work, name="indexer", daemon=True)
        (self.root / "company").mkdir(parents=True, exist_ok=True)
        (self.root / "personal").mkdir(parents=True, exist_ok=True)
        (self.root / ".incoming").mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------------------------- lifecycle
    def start(self) -> None:
        """Re-apply access rules for known uploads, and finish whatever was queued when the app last stopped."""
        for r in self.db.runs(500):
            if r["status"] in ("queued", "running"):
                self.db.update_run(r["id"], status="failed")  # the app stopped before it finished
        for u in self.db.uploads():
            if u["status"] in ("queued", "indexing"):
                self._enqueue(u["id"], u["filename"], u["size"], user_id=self._payer(u))
        self._thread.start()

    def stop(self) -> None:
        self._queue.put(None)
        if self._thread.is_alive():
            self._thread.join(timeout=30)

    def wait_idle(self, timeout: float = 60.0) -> None:
        """Block until the queue is empty (used by tests)."""
        done = threading.Event()

        def wait() -> None:
            self._queue.join()
            done.set()

        threading.Thread(target=wait, daemon=True).start()
        done.wait(timeout)

    def _payer(self, rec: dict[str, Any]) -> str:
        """Whose keys process this file again: its owner's, or for a shared file whoever last uploaded it."""
        return str(rec["owner_id"] or self.db.last_run_user(rec["id"]))

    def _enqueue(self, upload_id: str, filename: str, size: int, upload_ms: float | None = None,
                 user_id: str = "", skip_note: str = "resumed after a restart") -> str:
        kind, plan = plan_for(filename)
        trace = StageTrace(plan)
        if upload_ms is not None:
            trace.record("upload", upload_ms, bytes=size)
        else:
            trace.skip("upload", skip_note)
        run_id = self.db.new_run(upload_id, filename, kind, trace.snapshot(), user_id)
        self._queue.put((upload_id, run_id))
        return run_id

    # ------------------------------------------------------------------------------------- save
    def _write(self, dest: Path, filename: str, stream: Any) -> int:
        """Stream the upload into `dest` (size-capped, atomically). Returns the size."""
        tmp = self.root / ".incoming" / f"{threading.get_ident()}-{filename}"
        size = 0
        try:
            with tmp.open("wb") as out:
                while block := stream.read(CHUNK):
                    size += len(block)
                    if size > self.max_bytes:
                        raise UploadError(f"the file is larger than the {self.max_bytes // (1024 * 1024)} MB limit",
                                          413)
                    out.write(block)
            if size == 0:
                raise UploadError("the file is empty")
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
        dest.chmod(0o600)
        return size

    @staticmethod
    def _check_type(name: str) -> None:
        kind, _ = classify(Path(name))
        if kind in ("code_python", "code_other"):
            raise UploadError("Source code is not uploaded: it is explored live from the configured code folders "
                              "(CODE_ROOTS).", 415)
        if kind not in ("doc", "data"):
            raise UploadError(f"{Path(name).suffix or 'this'} files are not supported. Use PDF, Word, PowerPoint, "
                              "Markdown, text, HTML, CSV, TSV or Excel.", 415)

    def save(self, filename: str, stream: Any, *, space: str, user_id: str) -> dict[str, Any]:
        """Add a NEW file (never replaces another, whatever its name) and queue it for indexing."""
        if space not in ("company", "personal"):
            raise UploadError("space must be company or personal")
        if space == "personal" and self.quota_mb and self.db.personal_bytes(user_id) >= self.quota_mb * 1024 * 1024:
            raise UploadError(f"You have used your {self.quota_mb} MB of storage. Delete a file first.", 413)
        began = time.perf_counter()
        name = safe_filename(filename)
        self._check_type(name)
        upload_id = new_id("f")
        folder = self.root / space / (user_id if space == "personal" else "") / upload_id
        dest = (folder / name).resolve()
        if self.root not in dest.parents:
            raise UploadError("invalid file name")
        size = self._write(dest, name, stream)
        rec = self.db.add_upload(upload_id, name, str(dest), space, user_id if space == "personal" else "", size)
        self._enqueue(upload_id, name, size, (time.perf_counter() - began) * 1000, user_id)
        return rec

    def replace(self, upload_id: str, filename: str, stream: Any, user_id: str = "") -> dict[str, Any]:
        """Put new content into an existing file. Only done on explicit request. The file keeps its identity and
        name; the index diffs the new text against the old and re-embeds only what changed."""
        rec = self.db.upload(upload_id)
        if rec is None:
            raise UploadError("no such file", 404)
        incoming = safe_filename(filename)
        self._check_type(incoming)
        if Path(incoming).suffix.lower() != Path(rec["filename"]).suffix.lower():
            raise UploadError(f"To replace {rec['filename']} the new file must also be a {Path(rec['filename']).suffix}"
                              " file. Add it as a new file instead.")
        if rec["status"] in ("queued", "indexing"):
            raise UploadError("That file is still being processed. Try again in a moment.", 409)
        began = time.perf_counter()
        size = self._write(Path(rec["stored_path"]), rec["filename"], stream)
        self.db.replace_upload(upload_id, size)
        self._enqueue(upload_id, rec["filename"], size, (time.perf_counter() - began) * 1000,
                      user_id or self._payer(rec))
        return self.db.upload(upload_id) or rec

    def replace_from(self, target_id: str, source_id: str, user_id: str = "") -> dict[str, Any]:
        """Replace one file with the content of another already-uploaded file (used when a file is attached in chat),
        then drop the other file. Chunks that did not change are reused, and the embedding cache covers the rest."""
        target, source = self.db.upload(target_id), self.db.upload(source_id)
        if target is None or source is None:
            raise UploadError("no such file", 404)
        with Path(source["stored_path"]).open("rb") as handle:
            rec = self.replace(target_id, source["filename"], handle, user_id)
        # the replacement is about to read this very content: keep its parsed text and vectors (they were paid for)
        self.remove(source_id, forget_vectors=False, keep_parsed=True)
        return rec

    def retry(self, upload_id: str, user_id: str) -> dict[str, Any]:
        """Process a file that failed (rate limit, a bad key, a service outage) again. Nothing is uploaded again: the
        stored file is used, parsed text and vectors already paid for are reused, so only what is missing is redone."""
        rec = self.db.upload(upload_id)
        if rec is None:
            raise UploadError("no such file", 404)
        if rec["status"] != "failed":
            raise UploadError("Only files that failed can be retried.", 409)
        if not Path(rec["stored_path"]).exists():
            raise UploadError("The stored file is gone. Upload it again.", 410)
        self.db.set_upload(upload_id, "queued", "retrying")
        payer = self._payer(rec) if rec["space"] == "personal" else user_id
        self._enqueue(upload_id, rec["filename"], rec["size"], user_id=payer or user_id, skip_note="retried")
        return self.db.upload(upload_id) or rec

    def reread(self, upload_id: str, user_id: str) -> dict[str, Any]:
        """Read a finished file again with the current pipeline (better page numbers, section names, chunking). The
        old version stays searchable until the new one is ready, and only what changed is embedded again."""
        rec = self.db.upload(upload_id)
        if rec is None:
            raise UploadError("no such file", 404)
        if rec["status"] in ("queued", "indexing"):
            raise UploadError("This file is being processed right now.", 409)
        if not Path(rec["stored_path"]).exists():
            raise UploadError("The stored file is gone. Upload it again.", 410)
        self._force.add(upload_id)
        self.db.set_upload(upload_id, "queued", "reading it again")
        payer = self._payer(rec) if rec["space"] == "personal" else user_id
        self._enqueue(upload_id, rec["filename"], rec["size"], user_id=payer or user_id, skip_note="read again")
        return self.db.upload(upload_id) or rec

    def is_stale(self, rec: dict[str, Any], versions: Mapping[str, str]) -> bool:
        """True when the indexed copy was made by an older pipeline than the current one."""
        if rec["status"] != "ready":
            return False
        state = self.app.manifest.get_doc(doc_id_for(Path(rec["stored_path"])))
        if not state:
            return False
        current = versions.get(state[0].source_kind)
        return current is not None and state[0].pipeline_version != current

    def busy(self) -> int:
        return sum(1 for r in self.db.uploads() if r["status"] in ("queued", "indexing"))

    def reindex_all(self) -> int:
        """Embed every file again (after the embedding setup changed). Parsed text is reused from the parse cache, so
        only the embedding step is repeated."""
        count = 0
        for rec in self.db.uploads():
            if rec["status"] in ("queued", "indexing"):
                continue
            self.app.writer.remove(doc_id_for(Path(rec["stored_path"])))  # forget what the old setup indexed
            self.db.set_upload(rec["id"], "queued", "embedding again with the new setup")
            self._enqueue(rec["id"], rec["filename"], rec["size"], user_id=self._payer(rec))
            count += 1
        self.app.reindex_pending = False
        return count

    def remove_person_files(self, user_id: str) -> None:
        """Delete a person's personal files from the search index and from disk (their rows are already gone)."""
        folder = self.root / "personal" / user_id
        keys: set[str] = set()
        for path in sorted(folder.rglob("*")) if folder.exists() else []:
            if path.is_file():
                keys |= self._wipe(path)
        shutil.rmtree(folder, ignore_errors=True)
        self.app.writer.forget_vectors(keys)

    def remove(self, upload_id: str, *, forget_vectors: bool = True, keep_parsed: bool = False) -> set[str]:
        """Delete a file COMPLETELY: its passages in the search index, its chunks and cached vectors, the parsed text,
        a table's converted copy, the file on disk, and its record and run history. Returns the cache keys of its
        vectors; pass `forget_vectors=False` when removing many files and forget them once at the end."""
        rec = self.db.upload(upload_id)
        if rec is None:
            return set()
        keys = self._wipe(Path(rec["stored_path"]), keep_parsed)
        self.db.delete_upload(upload_id)
        if forget_vectors:
            self.app.writer.forget_vectors(keys)
        return keys

    def _wipe(self, path: Path, keep_parsed: bool = False) -> set[str]:
        doc_id = doc_id_for(path)
        state = self.app.manifest.get_doc(doc_id)
        keys = self.app.writer.chunk_keys(doc_id)
        self.app.writer.remove(doc_id)
        # the parsed text is a copy of the file, unless another file is identical
        if state is not None and state[0].file_hash and not keep_parsed:
            shared = any((o := self.app.manifest.get_doc(d)) is not None and o[0].file_hash == state[0].file_hash
                         for d in self.app.manifest.doc_ids())
            if not shared:
                self.app.parse_cache.forget(state[0].file_hash, state[0].parser, state[0].parser_version)
        if tables.supports(path):
            tables.forget(path, self.app.settings.data_dir / "tables")
        path.unlink(missing_ok=True)
        return keys

    # ----------------------------------------------------------------------------------- worker
    def _work(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                self._index(*item)
            except Exception:
                log.exception("indexing %s crashed", item)
            finally:
                self._queue.task_done()

    def _watch(self, trace: StageTrace, upload_id: str) -> Callable[..., None]:
        """Where slow steps (parsing, embedding) report how far they are: the run's stage and the file's note."""
        def sink(stage: str, **detail: Any) -> None:
            trace.progress(stage, **detail)
            live: dict[str, Any] = next((s["detail"] for s in trace.snapshot() if s["key"] == stage), {})
            if live.get("total"):
                text = f"Embedding {live.get('done', 0)} of {live['total']} passages"
            else:
                text = str(live.get("now") or "")
            if live.get("waiting"):
                text = f"{text} · {live['waiting']}" if text else str(live["waiting"])
            if text:
                self.db.set_upload(upload_id, "indexing", text)
        return sink

    def _index(self, upload_id: str, run_id: str) -> None:
        rec, row = self.db.upload(upload_id), self.db.run(run_id)
        if rec is None or row is None:
            return
        trace = StageTrace([], lambda st: self.db.update_run(run_id, stages=st), initial=row["stages"])
        path = Path(rec["stored_path"])
        if not path.exists():
            self.db.set_upload(upload_id, "failed", "the stored file is missing")
            trace.finish("the stored file is missing")
            self.db.update_run(run_id, status="failed", stages=trace.snapshot())
            return
        self.db.set_upload(upload_id, "indexing")
        self.db.update_run(run_id, status="running")
        began = time.perf_counter()
        force = upload_id in self._force
        self._force.discard(upload_id)
        try:
            with credentials.using(self._creds(row.get("user_id", ""))), progress.using(self._watch(trace, upload_id)):
                irun = index_one(self.app, path, [self.root], owner_id=rec["owner_id"], trace=trace,
                                 force=force)
        except Exception as exc:
            trace.finish("an earlier step failed")
            self.db.set_upload(upload_id, "failed", tidy(f"{type(exc).__name__}: {exc}"))
            self.db.update_run(run_id, status="failed", stages=trace.snapshot(),
                               summary={"outcome": "failed", "error": tidy(f"{type(exc).__name__}: {exc}")[:300]})
            return
        summary = {"kept": irun.kept, "added": irun.added, "removed": irun.removed, "embedded": irun.embedded,
                   "cache_hits": irun.cache_hits, "secrets_redacted": irun.secrets_redacted,
                   "seconds": round(time.perf_counter() - began, 2)}
        if irun.failed:
            self.db.set_upload(upload_id, "failed", tidy(irun.failed[0][1]))
            self.db.update_run(run_id, status="failed", stages=trace.snapshot(),
                               summary={**summary, "outcome": "failed", "error": tidy(irun.failed[0][1])[:300]})
        elif irun.skipped:
            reason = next(iter(irun.skipped))
            self.db.set_upload(upload_id, "skipped", f"not indexed: {reason}", 0)
            self.db.update_run(run_id, status="skipped", stages=trace.snapshot(),
                               summary={**summary, "outcome": "skipped", "reason": reason})
        else:
            chunks = len(self.app.manifest.chunks(doc_id_for(path)))
            note = f"{irun.secrets_redacted} secret(s) redacted" if irun.secrets_redacted else ""
            self.db.set_upload(upload_id, "ready", note, chunks)
            if irun.indexed:  # new text is searchable now (not for an identical file or a permissions-only change)
                self.db.mark_content_changed(upload_id)
            outcome = "unchanged" if irun.unchanged else "indexed"
            self.db.update_run(run_id, status="success", stages=trace.snapshot(),
                               summary={**summary, "outcome": outcome, "chunks": chunks})
