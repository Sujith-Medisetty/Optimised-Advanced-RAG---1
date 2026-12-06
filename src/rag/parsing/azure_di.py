"""Azure Document Intelligence adapter (managed). Uses the REST API via httpx, so no Azure SDK is
required.

NOTE: written from the documented v4 REST shape (analyze -> 202 + Operation-Location -> poll ->
analyzeResult.content as Markdown) but NOT yet exercised against a live Azure resource. Endpoint path
and `api-version` are configurable because they change between releases. Verify against current Azure
docs before relying on it. Tested here only with a mocked transport.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from rag import credentials
from rag.interfaces import ParsedDocument, ParserError
from rag.parsing.http import request_with_retries

SUPPORTED = {".pdf", ".docx", ".pptx", ".xlsx", ".html", ".htm"}


class AzureDocIntelParser:
    name = "azure"

    def __init__(
        self,
        endpoint: str,
        api_key: str,
        model: str = "prebuilt-layout",
        api_version: str = "2024-11-30",
        query_params: dict[str, str] | None = None,
        timeout_seconds: float = 600.0,
        poll_interval_seconds: float = 3.0,
        max_retries: int = 3,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        defer_key: bool = False,
    ) -> None:
        if (not endpoint or not api_key) and not defer_key:
            raise ValueError("Azure Document Intelligence needs an endpoint and an API key")
        self._endpoint = endpoint.rstrip("/")
        self._key = api_key
        self._model = model
        self._api_version = api_version
        self._extra = dict(query_params or {})
        self._timeout = timeout_seconds
        self._poll = poll_interval_seconds
        self._retries = max_retries
        self._client = client or httpx.Client(timeout=60.0)
        self._sleep = sleep
        extra = ",".join(f"{k}={v}" for k, v in sorted(self._extra.items()))
        self.version = f"{model}|{api_version}|{extra}"

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in SUPPORTED

    def parse(self, path: Path) -> ParsedDocument:
        endpoint = (credentials.get("azure_docintel_endpoint") or self._endpoint).rstrip("/")
        key = credentials.get("azure_docintel_key") or self._key
        if not endpoint or not key:
            raise ParserError("Add your Azure Document Intelligence endpoint and key in Settings (Your keys).")
        headers = {"Ocp-Apim-Subscription-Key": key}
        params = {
            "api-version": self._api_version,
            "outputContentFormat": "markdown",
            **self._extra,
        }
        url = f"{endpoint}/documentintelligence/documentModels/{self._model}:analyze"
        try:
            resp = request_with_retries(
                self._client, "POST", url, params=params, content=path.read_bytes(),
                headers={**headers, "Content-Type": "application/octet-stream"},
                max_retries=self._retries, sleep=self._sleep, repeatable=False,
            )
        except (httpx.HTTPError, OSError) as exc:
            raise ParserError(f"azure request failed for {path.name}: {exc}") from exc
        if resp.status_code != 202:
            raise ParserError(f"azure rejected {path.name}: HTTP {resp.status_code} {resp.text[:200]}")
        operation = resp.headers.get("Operation-Location")
        if not operation:
            raise ParserError("azure response had no Operation-Location header")
        if urlparse(operation).netloc != urlparse(endpoint).netloc:
            raise ParserError("azure returned an Operation-Location on a different host; "
                              "refusing to send the API key there")

        deadline = time.monotonic() + self._timeout
        while True:
            try:
                poll = request_with_retries(
                    self._client, "GET", operation, headers=headers,
                    max_retries=self._retries, sleep=self._sleep,
                )
            except httpx.HTTPError as exc:
                raise ParserError(f"azure polling failed: {exc}") from exc
            if poll.status_code != 200:
                raise ParserError(f"azure poll error: HTTP {poll.status_code}")
            body: dict[str, Any] = poll.json()
            status = str(body.get("status", "")).lower()
            if status == "succeeded":
                result = body.get("analyzeResult", {})
                markdown = result.get("content", "")
                pages = len(result.get("pages", [])) or None
                return ParsedDocument(markdown, self.name, self.version, pages=pages)
            if status in {"failed", "canceled"}:
                raise ParserError(f"azure analysis {status}: {body.get('error')}")
            if time.monotonic() > deadline:
                raise ParserError(f"azure analysis timed out after {self._timeout}s")
            self._sleep(self._poll)
