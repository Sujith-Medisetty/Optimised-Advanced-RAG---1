"""Tests that need a Qdrant server use the local one (QDRANT_TEST_URL, else http://127.0.0.1:6333 if it answers) and
skip when none is available. Each test gets its own collection; the conftest deletes them all at the end."""

from __future__ import annotations

import hashlib
import os
import uuid
from pathlib import Path

import pytest

from rag.index.qdrant_launcher import is_up

PREFIX = "pytest_"
CREATED: list[str] = []  # every collection a test asked for, in order; conftest deletes each test's own at its end


def server_url() -> str | None:
    url = os.getenv("QDRANT_TEST_URL") or "http://127.0.0.1:6333"
    return url if is_up(url) else None


def require_server() -> str:
    url = server_url()
    if url is None:
        pytest.skip("needs a running Qdrant server (set QDRANT_TEST_URL, or start the local one)")
    return url


def new_collection() -> str:
    name = f"{PREFIX}{uuid.uuid4().hex[:10]}"
    CREATED.append(name)
    return name


def settings_for(tmp_path: Path) -> dict[str, object]:
    """Settings that point an app at the server with a collection tied to this test's folder (so re-opening the
    app in the same test finds the same index)."""
    name = PREFIX + hashlib.sha1(str(tmp_path).encode()).hexdigest()[:10]
    CREATED.append(name)
    return {"index_backend": "qdrant", "qdrant_url": require_server(), "qdrant_collection": name}
