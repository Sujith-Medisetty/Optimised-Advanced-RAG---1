from __future__ import annotations

import contextlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from qdrant_env import CREATED, PREFIX, server_url


def _delete(url: str, names: list[str]) -> None:
    for name in names:
        with contextlib.suppress(httpx.HTTPError):
            httpx.delete(f"{url}/collections/{name}", timeout=30)


@pytest.fixture(autouse=True)
def _drop_this_tests_collections() -> Iterator[None]:
    """Each test deletes the Qdrant collections it made, when it ends. Without this a long run piles up thousands of
    collections (each holds files open) and the server runs out of file handles; it also lets the suite run on
    several workers at once, since no worker has to wait for the end of the session to clean up."""
    start = len(CREATED)
    yield
    mine, CREATED[start:] = CREATED[start:], []
    url = server_url() if mine else None
    if url:
        _delete(url, mine)


def pytest_sessionfinish(session: pytest.Session) -> None:
    """A final sweep for anything left (a crashed test). Only the main process does it: a parallel worker finishing
    early must not delete the collections another worker is still using."""
    if hasattr(session.config, "workerinput"):
        return
    url = server_url()
    if url is None:
        return
    try:
        names = [c["name"] for c in httpx.get(f"{url}/collections", timeout=10).json()["result"]["collections"]]
    except httpx.HTTPError:
        return
    _delete(url, [n for n in names if n.startswith(PREFIX)])


@pytest.fixture
def stack(tmp_path: Path) -> Iterator[tuple[Any, Any]]:
    """A web app on a real Qdrant server and hashing embeddings, with an admin and two members."""
    from fastapi.testclient import TestClient

    from qdrant_env import settings_for
    from rag.api import auth
    from rag.api.server import create_app
    from rag.app import build_app
    from rag.config import Settings

    s = Settings(_env_file=None, data_dir=tmp_path / "data", embedder="hashing", hashing_dimension=128,  # type: ignore[call-arg]
                 reranker="lexical", upload_max_mb=1, **settings_for(tmp_path))
    rag = build_app(s)
    api = create_app(s, rag=rag, llm=None)
    with TestClient(api) as client:
        ctx = client.app.state.ctx  # type: ignore[attr-defined]
        ctx.agent.cfg.auto_title = False  # naming a chat makes one more model call; tests that want it turn it on
        ctx.db.add_user("admin@x.test", "Admin", auth.hash_password("admin-pass-1"), "admin")
        ctx.db.add_user("alice@x.test", "Alice", auth.hash_password("alice-pass-1"), "user")
        ctx.db.add_user("bob@x.test", "Bob", auth.hash_password("bob-pass-123"), "user")
        yield client, ctx
    rag.close()
