"""Answers that outlive the browser tab.

An answer is produced by a background thread on the server and written, event by event, into a `LiveRun`. The browser
that asked follows it live; a browser that comes back after a refresh (or opens the chat on another device) replays
what has happened so far and keeps following. Closing the tab does not stop the answer: only the Stop button does."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator

KEEP_FINISHED_S = 120  # a finished run stays replayable for a short while (a refresh right at the end)
BEAT_S = 15  # an idle stream sends a comment this often so proxies do not close it


class LiveRun:
    def __init__(self, user_id: str) -> None:
        self.user_id = user_id
        self.events: list[str] = []
        self.finished = False
        self.cancelled = False
        self.ended = 0.0
        self._cond = threading.Condition()
        self._reply = threading.Lock()  # a reply is written, or the run is stopped: never both

    def push(self, line: str) -> None:
        with self._cond:
            self.events.append(line)
            self._cond.notify_all()

    def finish(self) -> None:
        with self._cond:
            self.finished = True
            self.ended = time.monotonic()
            self._cond.notify_all()

    def cancel(self, then: Callable[[], object] | None = None) -> None:
        """Stop the run; `then` (writing "stopped" as its reply) runs at once, before any answer can be written."""
        with self._reply:
            self.cancelled = True
            if then is not None:
                then()

    def reply(self, write: Callable[[], object]) -> bool:
        """Write the answer unless the run was stopped or its chat deleted: checked and written in one step, so a Stop
        landing in between cannot leave both texts, and a deleted chat gets no stray message."""
        with self._reply:
            if self.cancelled:
                return False
            write()
            return True

    def follow(self) -> Iterator[str]:
        """Everything so far, then each new event as it happens, until the run ends."""
        seen = 0
        while True:
            with self._cond:
                if seen >= len(self.events) and not self.finished:
                    self._cond.wait(BEAT_S)
                batch = self.events[seen:]
                seen += len(batch)
                over = self.finished and seen >= len(self.events)
            if batch:
                yield from batch
            elif not over:
                yield ": still working\n\n"
            if over:
                return


class LiveRuns:
    """The answers being written right now, one per conversation."""

    def __init__(self) -> None:
        self._runs: dict[str, LiveRun] = {}
        self._lock = threading.Lock()

    def start(self, cid: str, user_id: str) -> LiveRun | None:
        """A new run for this conversation, or None when it is still answering."""
        with self._lock:
            self._forget_old()
            current = self._runs.get(cid)
            if current is not None and not current.finished:
                return None
            run = self._runs[cid] = LiveRun(user_id)
            return run

    def get(self, cid: str, user_id: str) -> LiveRun | None:
        with self._lock:
            self._forget_old()
            run = self._runs.get(cid)
            return run if run is not None and run.user_id == user_id else None

    def running(self, user_id: str) -> set[str]:
        with self._lock:
            return {cid for cid, r in self._runs.items() if r.user_id == user_id and not r.finished}

    def drop(self, cid: str, user_id: str) -> None:
        """Stop and forget a conversation's run, but only for the person it belongs to."""
        with self._lock:
            run = self._runs.get(cid)
            if run is None or run.user_id != user_id:
                return
            del self._runs[cid]
        run.cancel()

    def _forget_old(self) -> None:
        now = time.monotonic()
        for cid in [c for c, r in self._runs.items() if r.finished and now - r.ended > KEEP_FINISHED_S]:
            del self._runs[cid]
