"""Shared HTTP helper for managed services (parsers, embedders, rerankers): retries on 429/5xx/timeouts."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import httpx

RETRY_STATUS = {408, 429, 500, 502, 503, 504}
MAX_RETRY_AFTER = 60.0  # never sleep longer than this because a server asked us to


def request_with_retries(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    max_retries: int = 3,
    backoff_seconds: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
    repeatable: bool = True,
    retry_429: bool = True,
    **kwargs: Any,
) -> httpx.Response:
    """Send a request, retrying transient failures with exponential backoff.

    `repeatable=False` is for a request that starts a billed job: it is retried only when the server clearly did
    not take it (connection failed, or HTTP 429/503), never after a timeout or other 5xx, where it may be running.

    Returns the final response (which may still be an error status; callers decide). Raises the last
    transport error if every attempt failed to connect. `retry_429=False` hands a "too many requests" answer straight
    back, for callers that pace themselves (they know the account's limits better than a fixed backoff does).
    """
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = client.request(method, url, **kwargs)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            if not repeatable and not isinstance(exc, httpx.ConnectError | httpx.ConnectTimeout):
                raise
            last_exc = exc
        else:
            retryable = RETRY_STATUS if repeatable else {429, 503}
            if not retry_429:
                retryable = retryable - {429}
            if resp.status_code not in retryable or attempt == max_retries:
                return resp
            retry_after = resp.headers.get("Retry-After")
            if retry_after and retry_after.isdigit():
                sleep(min(float(retry_after), MAX_RETRY_AFTER))
                continue
        if attempt < max_retries:
            sleep(backoff_seconds * (2**attempt))
    assert last_exc is not None
    raise last_exc
