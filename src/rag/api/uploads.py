"""Uploads: save safely, index in the background, keep the record in step with what the index really holds.

Shared ("company") files are added by admins and readable by every member; personal files belong to one user.
Every upload is a NEW file, even when its name matches another file (each lives in its own folder), because names
are not identities. A file is only ever REPLACED on explicit request (`replace`): the incremental pipeline then
re-embeds only the chunks that changed.

Indexing runs on ONE worker thread (writes to the index are serialized anyway), so a burst of uploads queues
instead of competing for memory.
"""

from __future__ import annotations

import contextlib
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
from rag.api.overview import BLUEPRINT
from rag.app import App, doc_id_for, index_one, pipeline_versions
from rag.discovery.classify import TABLES, classify
from rag.discovery.scanner import sha256_file
from rag.eval import parse_check
from rag.index.base import SEARCH_DB_DOWN, unreachable
from rag.ingest.trace import Plan, StageTrace
from rag.store.manifest import DocMeta

log = logging.getLogger(__name__)
CHUNK = 1024 * 1024
_SAFE = re.compile(r"[^A-Za-z0-9._() \-]")

# The steps of each kind of file, in order. Source code files are refused at upload (see check_type).
# a file's steps, as the Pipeline page names them (overview.BLUEPRINT), so a label is written once
DOC_PLAN: Plan = [(st["key"], st["label"]) for b in BLUEPRINT if b["kind"] == "document" for st in b["stages"]]
TABLE_PLAN: Plan = [(st["key"], st["label"]) for b in BLUEPRINT if b["kind"] == "table" for st in b["stages"]]


def plan_for(filename: str) -> tuple[str, Plan]:
    table = filename.lower().endswith(TABLES)
    return ("table", TABLE_PLAN) if table else ("document", DOC_PLAN)

BUSY = ("queued", "indexing")  # a file the worker has not finished with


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


def failure_note(exc: Exception) -> str:
    """What a person reads when their file failed."""
    return SEARCH_DB_DOWN if unreachable(exc) else tidy(f"{type(exc).__name__}: {exc}")


class UploadManager:
    def __init__(self, app: App, db: AppDB, root: Path, max_mb: int,
                 creds: Callable[[str], Mapping[str, str]]) -> None:
        """`creds(user_id)`: that person's own service keys. A file is read and embedded with the keys of the person it
        was uploaded for, never with anyone else's."""
        self.app, self.db = app, db
        self._creds = creds
        self.quota_mb = 0
        self.root = root.resolve()
        self.max_bytes = max_mb * 1024 * 1024
        self._queue: queue.Queue[tuple[str, str] | None] = queue.Queue()
        self._thread = threading.Thread(target=self._work, name="indexer", daemon=True)
        (self.root / "company").mkdir(parents=True, exist_ok=True)
        (self.root / "personal").mkdir(parents=True, exist_ok=True)
        (self.root / ".incoming").mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------------------------- lifecycle
    _stopping = False

    def start(self) -> None:
        """After a restart: mark the runs that were going as failed (they cannot resume), queue again every file that
        was waiting or being indexed, and start the worker."""
        self.db.fail_unfinished_runs()
        for u in self.db.uploads():
            if u["status"] in BUSY:
                self._enqueue(u["id"], u["filename"], u["size"], user_id=self._payer(u))
        self._thread.start()

    def stop(self) -> None:
        self._stopping = True  # the file being indexed finishes; the rest stay queued and resume at the next start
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
    def _write(self, dest: Path, filename: str, stream: Any, room: int | None = None) -> int:
        """Stream the upload into `dest` (size-capped, atomically). Returns the size. `room`: bytes left of the
        person's storage; the upload stops as soon as it would pass it, so the quota is never overshot."""
        tmp = self.root / ".incoming" / f"{threading.get_ident()}-{filename}"
        size = 0
        try:
            with tmp.open("wb") as out:
                while block := stream.read(CHUNK):
                    size += len(block)
                    if size > self.max_bytes:
                        raise UploadError(f"the file is larger than the {self.max_bytes // (1024 * 1024)} MB limit",
                                          413)
                    if room is not None and size > room:
                        raise UploadError(self._quota_message(room), 413)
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
    def check_type(name: str) -> None:
        kind, _ = classify(Path(name))
        if kind in ("code_python", "code_other"):
            raise UploadError("Source code files are not accepted: this workspace answers from documents and "
                              "tables.", 415)
        # .eml has no parser in the web app: refuse it now instead of failing later (an old .xls is converted)
        if kind not in ("doc", "data") or Path(name).suffix.lower() == ".eml":
            raise UploadError(f"{Path(name).suffix or 'this'} files are not supported. Use PDF, Word, PowerPoint, "
                              "Markdown, text, HTML, CSV, TSV or Excel (.xlsx or .xls).", 415)

    def _write_old_excel(self, dest: Path, stream: Any, room: int | None) -> int:
        """Receive an old .xls and keep it as the .xlsx at `dest` (see rag/xls.py). The .xls is not kept, and an
        .xlsx already at `dest` (a file being replaced) stays as it was if this fails."""
        from rag.xls import to_xlsx

        raw, part = dest.with_suffix(".xls"), dest.with_name(dest.name + ".part")
        try:
            self._write(raw, raw.name, stream, room)
            try:
                to_xlsx(raw, part)
            except ValueError as exc:
                raise UploadError(str(exc), 415) from None
            size = part.stat().st_size
            if room is not None and size > room:
                raise UploadError(self._quota_message(room), 413)
            part.replace(dest)
        finally:
            raw.unlink(missing_ok=True)
            part.unlink(missing_ok=True)
            if dest.parent.is_dir() and not any(dest.parent.iterdir()):
                dest.parent.rmdir()  # a new upload that failed leaves no empty folder
        dest.chmod(0o600)
        return size

    def _quota_message(self, room: int) -> str:
        if room <= 0:
            return f"You have used your {self.quota_mb} MB of storage. Delete a file first."
        return (f"This file does not fit in your {self.quota_mb} MB of storage ({room / (1024 * 1024):.1f} MB left). "
                "Delete a file first.")

    def _room(self, owner_id: str, freed: int = 0, size: int | None = None) -> int | None:
        """Bytes a personal file of `owner_id` may still take (None: no quota). `freed`: the size of a file the new
        one replaces. Raises at once when nothing is left, or when the announced `size` cannot fit."""
        if not self.quota_mb or not owner_id:
            return None
        room = self.quota_mb * 1024 * 1024 - self.db.personal_bytes(owner_id) + freed
        if room <= 0 or (size is not None and size > room):
            raise UploadError(self._quota_message(room), 413)
        return room

    def save(self, filename: str, stream: Any, *, space: str, user_id: str, size: int | None = None) -> dict[str, Any]:
        """Add a NEW file (never replaces another, whatever its name) and queue it for indexing. `size`, when the
        caller knows it, lets a file that cannot fit the quota be refused before it is read; without it (the upload
        route) the quota is checked as the file is written."""
        if space not in ("company", "personal"):
            raise UploadError("space must be company or personal")
        room = self._room(user_id, size=size) if space == "personal" else None
        began = time.perf_counter()
        name = safe_filename(filename)
        self.check_type(name)
        old_excel = Path(name).suffix.lower() == ".xls"
        if old_excel:  # kept as .xlsx, which the table tools and parsers read
            name = Path(name).with_suffix(".xlsx").name
        upload_id = new_id("f")
        folder = self.root / space / (user_id if space == "personal" else "") / upload_id
        dest = (folder / name).resolve()
        if self.root not in dest.parents:
            raise UploadError("invalid file name")
        size = self._write_old_excel(dest, stream, room) if old_excel else self._write(dest, name, stream, room)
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
        self.check_type(incoming)
        old_excel = Path(incoming).suffix.lower() == ".xls" and Path(rec["filename"]).suffix.lower() == ".xlsx"
        if not old_excel and Path(incoming).suffix.lower() != Path(rec["filename"]).suffix.lower():
            raise UploadError(f"To replace {rec['filename']} the new file must also be a {Path(rec['filename']).suffix}"
                              " file. Add it as a new file instead.")
        if rec["status"] in BUSY:
            raise UploadError("That file is still being processed. Try again in a moment.", 409)
        # the same storage limit as a new upload; the old content's size is given back
        personal = rec["space"] == "personal"
        room = self._room(rec["owner_id"], freed=int(rec["size"] or 0)) if personal else None
        began = time.perf_counter()
        stored = Path(rec["stored_path"])
        unfinished = self._unindexed_hash(stored)  # a version that failed before it was indexed: found by content only
        size = (self._write_old_excel(stored, stream, room) if old_excel
                else self._write(stored, rec["filename"], stream, room))
        if unfinished and unfinished != sha256_file(stored):  # the same bytes again would reuse that (paid) reading
            self._forget_parsed(unfinished)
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
        # its vectors move to the target before the target is read: those the new version uses are reused, the rest
        # (a different title gives different vectors) are deleted when the target is saved
        self.app.manifest.stage(doc_id_for(Path(target["stored_path"])),
                                self.app.writer.vector_keys(doc_id_for(Path(source["stored_path"]))))
        with Path(source["stored_path"]).open("rb") as handle:
            rec = self.replace(target_id, source["filename"], handle, user_id)
        # the replacement is about to read this very content: keep its parsed text (paid for); the vectors moved above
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
        if rec["status"] in BUSY:
            raise UploadError("This file is being processed right now.", 409)
        if not Path(rec["stored_path"]).exists():
            raise UploadError("The stored file is gone. Upload it again.", 410)
        self.db.set_force_read(upload_id, True)  # in the database: a restart before it is read keeps it
        self.db.set_upload(upload_id, "queued", "reading it again")
        payer = self._payer(rec) if rec["space"] == "personal" else user_id
        self._enqueue(upload_id, rec["filename"], rec["size"], user_id=payer or user_id, skip_note="read again")
        return self.db.upload(upload_id) or rec

    def stale_check(self) -> Callable[[dict[str, Any]], bool]:
        """`stale(rec)`: True when the file's indexed copy was made by an older pipeline than the current one. Every
        document's details are read once (one query), however many files are checked."""
        versions = pipeline_versions(self.app)
        indexed = {m.doc_id: m for m, _ in self.app.manifest.docs()}

        def stale(rec: dict[str, Any]) -> bool:
            meta = indexed.get(doc_id_for(Path(rec["stored_path"]))) if rec["status"] == "ready" else None
            current = versions.get(meta.source_kind) if meta else None
            return meta is not None and current is not None and meta.pipeline_version != current

        return stale

    def busy(self) -> int:
        return sum(1 for r in self.db.uploads() if r["status"] in BUSY)

    def reindex_all(self) -> int:
        """Embed every file again (after the embedding setup changed). Parsed text is reused from the parse cache, so
        only the embedding step is repeated."""
        count, keys = 0, set()
        for rec in self.db.uploads():
            if rec["status"] in BUSY:
                continue
            doc_id = doc_id_for(Path(rec["stored_path"]))
            keys |= self.app.writer.vector_keys(doc_id)
            self.app.writer.remove(doc_id, forget=False)  # forget what the old setup indexed (vectors: once, below)
            self.db.set_upload(rec["id"], "queued", "embedding again with the new setup")
            self._enqueue(rec["id"], rec["filename"], rec["size"], user_id=self._payer(rec),
                          skip_note="embedding again with the new setup")
            count += 1
        self.app.writer.forget_vectors(keys)  # one check of what is still in use, not one per file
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
        unfinished = "" if keep_parsed else self._unindexed_hash(path)
        keys = self.app.writer.vector_keys(doc_id)  # also those of an update that failed (kept for a retry)
        self.app.writer.remove(doc_id, forget=False)
        if state is not None and not keep_parsed:
            self._forget_parsed(state[0].file_hash, state[0].parser, state[0].parser_version)
        elif unfinished:
            self._forget_parsed(unfinished)
        if tables.supports(path):
            tables.forget(path, self.app.settings.data_dir / "tables")
        path.unlink(missing_ok=True)
        folder = path.parent  # the file's own folder, when nothing else is in it (never a space's folder)
        if folder not in (self.root, self.root / "company", self.root / "personal", self.root / ".incoming"):
            with contextlib.suppress(OSError):
                folder.rmdir()
        return keys

    def _forget_parsed(self, file_hash: str, parser: str = "", version: str = "") -> None:
        """The parsed text is a copy of the file: drop it, unless an indexed file still has this exact content."""
        if file_hash and not any(o.file_hash == file_hash for o, _ in self.app.manifest.docs()):
            self.app.parse_cache.forget(file_hash, parser, version)

    def _unindexed_hash(self, path: Path) -> str:
        """The content hash of a file that stopped after it was read but before it was indexed (a failed embedding or
        index write): it has a saved reading but no manifest entry to find it by. "" for an indexed or missing file."""
        if self.app.manifest.get_doc(doc_id_for(path)) is not None or not path.is_file():
            return ""
        return sha256_file(path)

    def _forget_old_parse(self, doc_id: str, before: DocMeta | None) -> None:
        """After a file got new content (a replace): the old version's parsed text is a copy of content that is gone.
        (Vectors the new version does not use are deleted by the writer when it saves the update.)"""
        state = self.app.manifest.get_doc(doc_id)
        if before is not None and before.file_hash != (state[0].file_hash if state else None):
            self._forget_parsed(before.file_hash, before.parser, before.parser_version)

    def _check_parse(self, doc_id: str) -> None:
        """Check a document's new reading against the file's own text (shown on the Pipeline page). In the background,
        so the next file does not wait, and never able to fail the file."""
        state = self.app.manifest.get_doc(doc_id)
        if state is None or not parse_check.checkable(state[0]) or parse_check.stored(self.app.parse_cache, state[0]):
            return
        meta = state[0]

        def run() -> None:
            try:
                parse_check.run_and_store(self.app.parse_cache, meta)
            except Exception:
                log.exception("parse check of %s failed", meta.source_path)

        threading.Thread(target=run, name="parse-check", daemon=True).start()

    # ----------------------------------------------------------------------------------- worker
    def _work(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None or self._stopping:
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
        try:
            self._index_marked(upload_id, run_id, rec, row, path, trace)
        except Exception as exc:  # outside the indexing itself (the manifest, the last writes): never left "indexing"
            log.exception("indexing %s stopped", upload_id)
            now, run = self.db.upload(upload_id), self.db.run(run_id)
            if now is not None and now["status"] == "indexing":
                self.db.set_upload(upload_id, "failed", failure_note(exc))
            if run is not None and run["status"] == "running":
                trace.finish("an earlier step failed")
                self.db.update_run(run_id, status="failed", stages=trace.snapshot(),
                                   summary={"outcome": "failed", "error": failure_note(exc)[:300]})

    def _index_marked(self, upload_id: str, run_id: str, rec: dict[str, Any], row: dict[str, Any], path: Path,
                      trace: StageTrace) -> None:
        self.db.set_upload(upload_id, "indexing")
        self.db.update_run(run_id, status="running")
        began = time.perf_counter()
        force = bool((self.db.upload(upload_id) or {}).get("force_read"))  # read again even if it looks unchanged
        doc_id = doc_id_for(path)
        before = self.app.manifest.get_doc(doc_id)
        try:
            with credentials.using(self._creds(row.get("user_id", ""))), progress.using(self._watch(trace, upload_id)):
                irun = index_one(self.app, path, owner_id=rec["owner_id"], trace=trace,
                                 force=force)
        except Exception as exc:
            self.db.set_force_read(upload_id, False)  # read (and failed): a later retry is an ordinary one
            trace.finish("an earlier step failed")
            self.db.set_upload(upload_id, "failed", failure_note(exc))
            self.db.update_run(run_id, status="failed", stages=trace.snapshot(),
                               summary={"outcome": "failed", "error": failure_note(exc)[:300]})
            return
        self.db.set_force_read(upload_id, False)  # it has been read again
        if not irun.failed:
            try:
                self._forget_old_parse(doc_id, before[0] if before else None)
            except Exception:  # cleanup must never fail a file that is indexed
                log.exception("could not forget the old version of %s", upload_id)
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
            # the words really changed: earlier chat answers that used this file must be told. A re-read that only
            # fixes page numbers or splitting keeps every passage's words (nothing added or removed): no false alarm.
            if irun.indexed and (irun.added or irun.removed):
                self.db.mark_content_changed(upload_id)
            outcome = "unchanged" if irun.unchanged else "indexed"
            self.db.update_run(run_id, status="success", stages=trace.snapshot(),
                               summary={**summary, "outcome": outcome, "chunks": chunks})
            self._check_parse(doc_id)
