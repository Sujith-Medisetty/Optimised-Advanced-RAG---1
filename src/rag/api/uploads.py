"""Uploads: save safely, index in the background, keep the record in step with what the index really holds.

Company files are admin-only and may be limited to groups; personal files belong to one user. Uploading the same
filename again in the same place UPDATES it: the incremental pipeline re-embeds only the chunks that changed.
Indexing runs on ONE worker thread (writes to the index are serialized anyway), so a burst of uploads queues
instead of competing for memory.
"""

from __future__ import annotations

import logging
import queue
import re
import threading
import time
from pathlib import Path
from typing import Any

from rag.api.db import AppDB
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


def _glob_escape(path: str) -> str:
    return "".join(f"[{c}]" if c in "*?[" else c for c in path)


class UploadManager:
    def __init__(self, app: App, db: AppDB, root: Path, max_mb: int) -> None:
        self.app, self.db = app, db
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
            self._rule(u["stored_path"], u["acl_groups"])
            if u["status"] in ("queued", "indexing"):
                self._enqueue(u["id"], u["filename"], u["size"])
        self._thread.start()

    def stop(self) -> None:
        self._queue.put(None)
        if self._thread.is_alive():
            self._thread.join(timeout=30)

    def wait_idle(self, timeout: float = 60.0) -> None:
        """Block until the queue is empty (used by tests and by demo seeding)."""
        done = threading.Event()

        def wait() -> None:
            self._queue.join()
            done.set()

        threading.Thread(target=wait, daemon=True).start()
        done.wait(timeout)

    def _enqueue(self, upload_id: str, filename: str, size: int, upload_ms: float | None = None) -> str:
        kind, plan = plan_for(filename)
        trace = StageTrace(plan)
        if upload_ms is not None:
            trace.record("upload", upload_ms, bytes=size)
        else:
            trace.skip("upload", "resumed after a restart")
        run_id = self.db.new_run(upload_id, filename, kind, trace.snapshot())
        self._queue.put((upload_id, run_id))
        return run_id

    # -------------------------------------------------------------------------------- access rules
    def _rule(self, stored_path: str, acl_groups: str) -> None:
        pattern = _glob_escape(Path(stored_path).resolve().as_posix())
        rules = self.app.settings.doc_meta_rules
        if acl_groups:
            rules[pattern] = {"acl_groups": acl_groups}
        else:
            rules.pop(pattern, None)

    # ------------------------------------------------------------------------------------- save
    def save(self, filename: str, stream: Any, *, space: str, user_id: str, acl_groups: str = "") -> dict[str, Any]:
        """Write the upload to disk (size-capped) and queue it. `stream` has .read(n)."""
        if space not in ("company", "personal"):
            raise UploadError("space must be company or personal")
        began = time.perf_counter()
        name = safe_filename(filename)
        kind, _ = classify(Path(name))
        if kind in ("code_python", "code_other"):
            raise UploadError("Source code is not uploaded: it is explored live from the configured code folders "
                              "(CODE_ROOTS).", 415)
        if kind not in ("doc", "data"):
            raise UploadError(f"{Path(name).suffix or 'this'} files are not supported. Use PDF, Word, PowerPoint, "
                              "Markdown, text, HTML, CSV, TSV or Excel.", 415)
        folder = self.root / space / (user_id if space == "personal" else "")
        dest = (folder / name).resolve()
        if self.root not in dest.parents:
            raise UploadError("invalid file name")
        folder.mkdir(parents=True, exist_ok=True)
        tmp = self.root / ".incoming" / f"{threading.get_ident()}-{name}"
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
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
        dest.chmod(0o600)
        rec = self.db.put_upload(name, str(dest), space, user_id if space == "personal" else "", acl_groups, size)
        self._rule(str(dest), acl_groups)
        self._enqueue(rec["id"], name, size, (time.perf_counter() - began) * 1000)
        return rec

    def set_groups(self, upload_id: str, acl_groups: str) -> None:
        rec = self.db.upload(upload_id)
        if rec is None:
            return
        self.db.put_upload(rec["filename"], rec["stored_path"], rec["space"], rec["owner_id"], acl_groups,
                           rec["size"])
        self._rule(rec["stored_path"], acl_groups)
        trace = StageTrace([("access", "Change who can see it"), ("index", "Relabel in the index")])
        run_id = self.db.new_run(upload_id, rec["filename"], "access", trace.snapshot())
        self._queue.put((upload_id, run_id))  # only the access metadata changes: no parsing, no embedding

    def remove(self, upload_id: str) -> None:
        rec = self.db.upload(upload_id)
        if rec is None:
            return
        self.app.writer.remove(doc_id_for(Path(rec["stored_path"])))
        Path(rec["stored_path"]).unlink(missing_ok=True)
        self._rule(rec["stored_path"], "")
        self.db.delete_upload(upload_id)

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
        try:
            irun = index_one(self.app, path, [self.root], owner_id=rec["owner_id"],
                             trace=None if row["kind"] == "access" else trace)
        except Exception as exc:
            trace.finish("an earlier step failed")
            self.db.set_upload(upload_id, "failed", f"{type(exc).__name__}: {exc}")
            self.db.update_run(run_id, status="failed", stages=trace.snapshot(),
                               summary={"outcome": "failed", "error": f"{type(exc).__name__}: {exc}"[:300]})
            return
        if row["kind"] == "access":
            trace.record("access", 0.0, groups=rec["acl_groups"] or "everyone")
            trace.record("index", (time.perf_counter() - began) * 1000, relabelled=irun.meta_updated)
        summary = {"kept": irun.kept, "added": irun.added, "removed": irun.removed, "embedded": irun.embedded,
                   "cache_hits": irun.cache_hits, "secrets_redacted": irun.secrets_redacted,
                   "seconds": round(time.perf_counter() - began, 2)}
        if irun.failed:
            self.db.set_upload(upload_id, "failed", irun.failed[0][1])
            self.db.update_run(run_id, status="failed", stages=trace.snapshot(),
                               summary={**summary, "outcome": "failed", "error": irun.failed[0][1][:300]})
        elif irun.skipped:
            reason = next(iter(irun.skipped))
            self.db.set_upload(upload_id, "skipped", f"not indexed: {reason}", 0)
            self.db.update_run(run_id, status="skipped", stages=trace.snapshot(),
                               summary={**summary, "outcome": "skipped", "reason": reason})
        else:
            chunks = len(self.app.manifest.chunks(doc_id_for(path)))
            note = f"{irun.secrets_redacted} secret(s) redacted" if irun.secrets_redacted else ""
            self.db.set_upload(upload_id, "ready", note, chunks)
            outcome = ("unchanged" if irun.unchanged else "updated" if irun.meta_updated else "indexed")
            self.db.update_run(run_id, status="success", stages=trace.snapshot(),
                               summary={**summary, "outcome": outcome, "chunks": chunks})
