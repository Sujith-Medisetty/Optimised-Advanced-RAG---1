"""Per-document locks, so two writers (an upload worker and a watcher, or two workers) never update the same
document at once. Without this the loser's freshly written chunks are not in the winner's manifest entry and
stay searchable as strays.

`FileDocLocks` uses an OS advisory lock (flock), which works across threads and processes on one host. A
deployment with several hosts needs a database advisory lock instead (Postgres `pg_advisory_lock`)."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Protocol

try:
    import fcntl
except ImportError:  # Windows: no advisory locks here; callers there must serialize writers themselves
    fcntl = None  # type: ignore[assignment]


class DocLocks(Protocol):
    def hold(self, doc_id: str) -> AbstractContextManager[None]: ...


class NoLocks:
    @contextmanager
    def hold(self, doc_id: str) -> Iterator[None]:
        yield


class FileDocLocks:
    def __init__(self, directory: Path, timeout: float = 300.0, poll: float = 0.02) -> None:
        self.directory, self.timeout, self.poll = Path(directory), timeout, poll

    @contextmanager
    def hold(self, doc_id: str) -> Iterator[None]:
        if fcntl is None:
            yield
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        name = hashlib.sha1(doc_id.encode()).hexdigest()
        with open(self.directory / f"{name}.lock", "a+") as handle:
            deadline = time.monotonic() + self.timeout
            while True:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"another update of document {doc_id} did not finish in "
                                           f"{self.timeout:g}s") from None
                    time.sleep(self.poll)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)
