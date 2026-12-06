from __future__ import annotations

import httpx
import pytest

from qdrant_env import PREFIX, server_url


@pytest.fixture(scope="session", autouse=True)
def _drop_test_collections():  # type: ignore[no-untyped-def]
    yield
    url = server_url()
    if url is None:
        return
    try:
        names = [c["name"] for c in httpx.get(f"{url}/collections", timeout=10).json()["result"]["collections"]]
        for name in names:
            if name.startswith(PREFIX):
                httpx.delete(f"{url}/collections/{name}", timeout=30)
    except httpx.HTTPError:
        pass
