"""Building the link graph (rag.links) for files in the web app: after a file becomes searchable, and on request for
files added before links were turned on.

Who pays: the same person whose keys processed the file (its owner for a personal file; whoever added or last processed
a company file, or the admin who asks to build links for existing ones), with their own model, or their "model for
links" when they saved a cheaper one. Thinking is kept low: writing down facts needs no long reasoning.

Each build shows on the Pipeline page as a "Build link graph" step: on the file's own run when it follows an upload,
or as a run of its own when it was asked for later. One file is built at a time (its passages are read a few at once),
so a burst of uploads queues instead of flooding the model provider. A build never fails the file: it stays searchable
whatever happens to its links.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from rag import links
from rag.api.db import AppDB
from rag.api.settings import ModelSetup
from rag.app import App, doc_id_for
from rag.config import Settings
from rag.ingest.trace import StageTrace

log = logging.getLogger(__name__)
STAGE = ("link", "Build link graph")
NO_MODEL = ("No model to read the passages with. Add an API key in Settings: links are built with the model of the "
            "person who adds the file.")


class LinkBuildError(Exception):
    """Building links failed for a reason worth showing (never contains a key)."""


def _asker(setup: ModelSetup) -> tuple[links.Ask, str]:
    """The call that reads one passage: the person's model for links (else their answering model), thinking low."""
    from langchain_core.messages import HumanMessage, SystemMessage

    from rag.api.models import build_chat_model

    name = setup.link_model or setup.model
    model = build_chat_model(replace(setup, thinking_effort="low", max_output_tokens=4096), name)

    def ask(system: str, user: str) -> tuple[str, int, int]:
        out = model.invoke([SystemMessage(system), HumanMessage(user)])
        meta: Any = getattr(out, "usage_metadata", None) or {}
        return str(out.text), int(meta.get("input_tokens", 0) or 0), int(meta.get("output_tokens", 0) or 0)

    return ask, name


class LinkBuilder:
    def __init__(self, app: App, db: AppDB, models: Callable[[str], ModelSetup | None],
                 policy: Callable[[], Settings]) -> None:
        """`models(user_id)`: that person's model (None when they have none). `policy()`: the workspace's rules now."""
        self.app, self.db = app, db
        self._models, self._policy = models, policy
        self._queue: queue.Queue[tuple[str, str, str] | None] = queue.Queue()
        self._thread = threading.Thread(target=self._work, name="links", daemon=True)
        self._pending: set[str] = set()  # upload ids queued or being built
        self._lock = threading.Lock()

    @property
    def store(self) -> links.LinkStore | None:
        return self.app.links

    # ---------------------------------------------------------------------------------- lifecycle
    def start(self) -> None:
        if self.store is not None:
            for doc_id, status in self.store.statuses().items():
                if status == "building":  # the app stopped during a build: it can be built again
                    info = self.store.status(doc_id) or {}
                    self.store.set_status(doc_id, "failed", {**info, "error": "stopped before it finished"})
        for r in self.db.runs(500):  # links the app stopped in the middle of: no step is left waiting forever
            step = next((s for s in r["stages"] if s["key"] == STAGE[0]), None)
            if step is None or step["status"] not in ("pending", "running"):
                continue
            stages = [{**s, "status": "skipped", "detail": {"reason": "stopped before it finished; build links "
                                                                      "again on the Pipeline page"}}
                      if s["key"] == STAGE[0] else s for s in r["stages"]]
            if [s["key"] for s in r["stages"]] == [STAGE[0]]:  # a run of its own
                self.db.update_run(r["id"], status="failed", stages=stages,
                                   summary={"outcome": "failed", "error": "stopped before it finished"})
            else:
                self.db.update_run(r["id"], stages=stages)
        self._thread.start()

    def stop(self) -> None:
        self._queue.put(None)
        if self._thread.is_alive():
            self._thread.join(timeout=30)

    def wait_idle(self, timeout: float = 60.0) -> None:
        """Block until every queued build is done (used by tests)."""
        done = threading.Event()

        def wait() -> None:
            self._queue.join()
            done.set()

        threading.Thread(target=wait, daemon=True).start()
        done.wait(timeout)

    # ------------------------------------------------------------------------------------ choosing
    def wanted(self, rec: dict[str, Any], scope: str | None = None) -> bool:
        """Whether this file gets links under the workspace rule (or `scope`): documents only, never tables."""
        scope = scope or self._policy().links_build
        if scope == "off" or rec.get("status") not in ("ready", None):
            return False
        if Path(str(rec["filename"])).suffix.lower() in (".csv", ".tsv", ".xlsx"):
            return False
        return scope == "all" or (scope == "company" and rec.get("space") == "company")

    def _fingerprint(self, doc_id: str) -> str:
        return links.fingerprint(f"{c.chunk_id}:{c.content_hash}" for c in self.app.manifest.chunks(doc_id))

    def current(self, doc_id: str) -> bool:
        """The file has complete links for exactly the passages it has now."""
        st = self.store.status(doc_id) if self.store is not None else None
        return bool(st and st["status"] == "built" and not st.get("failed_passages")
                    and st.get("fingerprint") == self._fingerprint(doc_id))

    # ------------------------------------------------------------------------------------ queuing
    def after_index(self, rec: dict[str, Any], run_id: str, payer: str) -> None:
        """Called when a file was indexed: build its links (on its own run) when the workspace wants them, or mark
        links it already had as out of date when its passages changed and nothing rebuilds them."""
        if self.store is None:
            return
        doc_id = doc_id_for(Path(rec["stored_path"]))
        state = self.app.manifest.get_doc(doc_id)
        if state is None or state[0].source_kind != "doc" or self.current(doc_id):
            return
        if self.wanted({**rec, "status": "ready"}):
            row = self.db.run(run_id)
            if row is None or not self._claim(rec["id"]):
                return  # already queued: that build reads the file's passages as they are when it runs
            if not any(s["key"] == STAGE[0] for s in row["stages"]):
                stages = [*row["stages"], {"key": STAGE[0], "label": STAGE[1], "status": "pending", "ms": None,
                                           "detail": {}}]
                self.db.update_run(run_id, stages=stages)
            self._queue.put((rec["id"], run_id, payer))
            return
        old = self.store.status(doc_id)
        if old is not None and old["status"] == "built":
            info = {k: v for k, v in old.items() if k not in ("status", "updated")}
            self.store.set_status(doc_id, "stale", {**info, "note": "the file changed after its links were built"})

    def _claim(self, upload_id: str) -> bool:
        """Mark a file as queued; False when it already is."""
        with self._lock:
            if upload_id in self._pending:
                return False
            self._pending.add(upload_id)
            return True

    def candidates(self, scope: str) -> list[dict[str, Any]]:
        """Ready document files in `scope` whose links are missing, out of date, failed or incomplete."""
        out = []
        for rec in self.db.uploads():
            if not self.wanted(rec, scope) or rec["id"] in self._pending:
                continue
            doc_id = doc_id_for(Path(rec["stored_path"]))
            state = self.app.manifest.get_doc(doc_id)
            if state is not None and state[0].source_kind == "doc" and not self.current(doc_id):
                out.append(rec)
        return out

    def estimate(self, scope: str) -> dict[str, Any]:
        """What building the missing links would read: files, passages, passages not read before, and tokens."""
        files = self.candidates(scope) if self.store is not None else []
        passages = 0
        hashes: set[str] = set()
        for rec in files:
            chunks = self.app.manifest.chunks(doc_id_for(Path(rec["stored_path"])))
            passages += len(chunks)
            hashes.update(c.content_hash for c in chunks)
        new = len(hashes) - len(self.store.known(hashes)) if self.store is not None and hashes else 0
        return {"files": len(files), "passages": passages, "new_passages": new,
                "tokens": links.estimate_tokens(new), "scope": scope}

    def build_missing(self, admin_id: str, scope: str) -> dict[str, Any]:
        """Queue every file in `scope` without complete links, each as a run of its own. A company file is read with
        the admin's model; a personal file with its owner's (the same rule as reading a file again)."""
        if self.store is None:
            raise LinkBuildError("Links are not available in this setup.")
        plan = self.estimate(scope)
        for rec in self.candidates(scope):
            if not self._claim(rec["id"]):
                continue
            payer = str(rec["owner_id"]) if rec["space"] == "personal" else admin_id
            stages = StageTrace([STAGE]).snapshot()
            run_id = self.db.new_run(rec["id"], rec["filename"], "document", stages, payer)
            self._queue.put((rec["id"], run_id, payer))
        return plan

    def overview(self) -> dict[str, Any]:
        """How many document files have links, for the Settings and Pipeline pages."""
        if self.store is None:
            return {"available": False, "files": 0, "built": 0}
        statuses = self.store.statuses()
        files = built = stale = failed = 0
        for rec in self.db.uploads():
            if rec["status"] != "ready" or Path(str(rec["filename"])).suffix.lower() in (".csv", ".tsv", ".xlsx"):
                continue
            files += 1
            doc_id = doc_id_for(Path(rec["stored_path"]))
            status = statuses.get(doc_id)
            if status == "built":
                st = self.store.status(doc_id) or {}
                if st.get("failed_passages"):
                    failed += 1  # some passages could not be read: building again retries them
                elif self.current(doc_id):
                    built += 1
                else:
                    stale += 1
            elif status == "stale":
                stale += 1
            elif status == "failed":
                failed += 1
        p = self._policy()
        return {"available": True, "files": files, "built": built, "stale": stale, "failed": failed,
                "building": len(self._pending), "build": p.links_build, "use": p.links_use}

    def status_of(self, upload_id: str) -> dict[str, Any] | None:
        rec = self.db.upload(upload_id)
        if rec is None or self.store is None:
            return None
        doc_id = doc_id_for(Path(rec["stored_path"]))
        st = self.store.status(doc_id)
        if st is None:
            return {"status": "none"}
        if st["status"] == "built" and not self.current(doc_id):
            st = {**st, "status": "stale"}
        return st

    # ------------------------------------------------------------------------------------ building
    def _work(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                self._build(*item)
            except Exception:
                log.exception("building links for %s crashed", item)
            finally:
                if item is not None:
                    with self._lock:
                        self._pending.discard(item[0])
                self._queue.task_done()

    def _build(self, upload_id: str, run_id: str, payer: str) -> None:
        store = self.store
        rec, row = self.db.upload(upload_id), self.db.run(run_id)
        if store is None or row is None:
            return
        own_run = [s["key"] for s in row["stages"]] == [STAGE[0]]
        trace = StageTrace([], lambda st: self.db.update_run(run_id, stages=st), initial=row["stages"])
        if rec is None or rec["status"] != "ready":
            trace.skip(STAGE[0], "the file is no longer ready")
            if own_run:
                self.db.update_run(run_id, status="skipped", stages=trace.snapshot(),
                                   summary={"outcome": "skipped", "reason": "the file is no longer ready"})
            return
        doc_id = doc_id_for(Path(rec["stored_path"]))
        if own_run:
            self.db.update_run(run_id, status="running")
        began = time.perf_counter()
        info: dict[str, Any] = {}
        try:
            with trace.stage(STAGE[0]) as detail:
                setup = self._models(payer) if payer else None
                if setup is None:
                    raise LinkBuildError(NO_MODEL)
                ask, name = _asker(setup)
                store.set_status(doc_id, "building", {"model": name})
                report = links.build_doc(store, self.app.manifest, doc_id, ask, name,
                                         progress=lambda done, total: trace.progress(STAGE[0], done=done, total=total))
                trace.progress(STAGE[0], done=None, total=None)
                cost = None
                if setup.price_in is not None and setup.price_out is not None:
                    cost = round((report.tokens_in * setup.price_in + report.tokens_out * setup.price_out) / 1e6, 6)
                info = {**report.as_detail(), "model": name, "seconds": round(time.perf_counter() - began, 2),
                        "fingerprint": self._fingerprint(doc_id)}
                if cost is not None:
                    info["cost_usd"] = cost
                if report.errors:
                    info["errors"] = report.errors
                detail.update({k: v for k, v in info.items() if k not in ("fingerprint", "seconds", "errors")})
                if report.failed and not report.read and not report.from_saved:
                    raise LinkBuildError(f"The model could not read any passage: {report.errors[0]}"
                                         if report.errors else "The model could not read any passage.")
        except Exception as exc:
            message = str(exc) if isinstance(exc, LinkBuildError) else f"{type(exc).__name__}: {exc}"
            if self.app.manifest.get_doc(doc_id) is not None:
                store.set_status(doc_id, "failed", {**info, "error": message[:300]})
            if own_run:
                self.db.update_run(run_id, status="failed", stages=trace.snapshot(),
                                   summary={"outcome": "failed", "error": message[:300]})
            return
        store.set_status(doc_id, "built", info)
        if self.app.manifest.get_doc(doc_id) is None:  # the file was deleted while its links were built
            store.forget(doc_id)
            return
        if own_run:
            self.db.update_run(run_id, status="success", stages=trace.snapshot(),
                               summary={"outcome": "links", **{k: info[k] for k in ("links", "passages", "read",
                                                                                    "from_saved", "names")},
                                        "seconds": info["seconds"]})
