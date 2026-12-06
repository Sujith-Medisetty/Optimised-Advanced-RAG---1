"""Stage tracing for one ingestion run: which steps ran, how long each took, and what each one did.

The indexing code calls `span(trace, "parse")` around a step. With no trace (the normal CLI path) that is a no-op;
with a trace (the web app) every step is timed and described, and `on_change` is called each time a step starts or
ends, so a page can show a run while it is still going.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import Any

Plan = list[tuple[str, str]]  # (key, label) in the order the steps normally run


class StageTrace:
    def __init__(self, plan: Plan, on_change: Callable[[list[dict[str, Any]]], None] | None = None,
                 initial: list[dict[str, Any]] | None = None) -> None:
        self._stages: list[dict[str, Any]] = initial if initial is not None else [
            {"key": k, "label": label, "status": "pending", "ms": None, "detail": {}} for k, label in plan]
        self._on_change = on_change
        self._lock = threading.Lock()

    def _get(self, key: str) -> dict[str, Any]:
        for s in self._stages:
            if s["key"] == key:
                return s
        stage: dict[str, Any] = {"key": key, "label": key, "status": "pending", "ms": None, "detail": {}}
        self._stages.append(stage)
        return stage

    def _changed(self) -> None:
        if self._on_change:
            self._on_change(self.snapshot())

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return [{**s, "detail": dict(s["detail"])} for s in self._stages]

    @contextmanager
    def stage(self, key: str) -> Iterator[dict[str, Any]]:
        """Time one step. The yielded dict collects what the step did (counts, names); it is stored with the step."""
        with self._lock:
            s = self._get(key)
            s["status"] = "running"
            detail: dict[str, Any] = {}
            s["detail"] = detail  # the same dict the step fills in, so a watcher sees it while the step runs
        self._changed()
        started = time.perf_counter()
        try:
            yield detail
        except BaseException as exc:
            with self._lock:
                s.update(status="failed", ms=round((time.perf_counter() - started) * 1000, 1),
                         detail={**detail, "error": f"{type(exc).__name__}: {exc}"[:300]})
            self._changed()
            raise
        with self._lock:
            s.update(status="ok", ms=round((time.perf_counter() - started) * 1000, 1), detail=detail)
        self._changed()

    def progress(self, key: str, **detail: Any) -> None:
        """Live facts about a step that is running (None removes a key). Shown to anyone watching the run."""
        with self._lock:
            live = self._get(key)["detail"]
            for k, v in detail.items():
                if v is None:
                    live.pop(k, None)
                else:
                    live[k] = v
        self._changed()

    def record(self, key: str, ms: float, **detail: Any) -> None:
        """A step that was timed elsewhere (for example the upload itself)."""
        with self._lock:
            self._get(key).update(status="ok", ms=round(ms, 1), detail=detail)
        self._changed()

    def skip(self, key: str, reason: str) -> None:
        with self._lock:
            self._get(key).update(status="skipped", ms=None, detail={"reason": reason})
        self._changed()

    def finish(self, reason: str) -> None:
        """Mark every step that never ran as skipped, with the reason."""
        with self._lock:
            for s in self._stages:
                if s["status"] == "pending":
                    s.update(status="skipped", detail={"reason": reason})
        self._changed()


def span(trace: StageTrace | None, key: str) -> AbstractContextManager[dict[str, Any]]:
    return trace.stage(key) if trace is not None else nullcontext({})
