"""LlamaParse adapter (managed). REST via httpx, so the llama-cloud SDK is not required.

NOTE: written from the documented v1 parsing REST shape (upload -> job id -> poll -> markdown result)
but NOT yet exercised against the live service. Base URL and every upload option are configurable
(LLAMAPARSE_OPTIONS is passed through as form fields, e.g. the parsing mode), because they change.
Verify against current LlamaIndex docs before relying on it. Tested here only with a mocked transport.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from rag import credentials
from rag.interfaces import ParsedDocument, ParserError
from rag.parsing.http import request_with_retries

SUPPORTED = {".pdf", ".docx", ".pptx", ".xlsx", ".html", ".htm"}


class LlamaParseParser:
    name = "llamaparse"

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.cloud.llamaindex.ai",
        options: dict[str, str] | None = None,
        timeout_seconds: float = 900.0,
        poll_interval_seconds: float = 3.0,
        max_retries: int = 3,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        defer_key: bool = False,
    ) -> None:
        if not api_key and not defer_key:
            raise ValueError("LlamaParse needs an API key")
        self._key = api_key
        self._base = base_url.rstrip("/")
        self._options = dict(options or {})
        self._timeout = timeout_seconds
        self._poll = poll_interval_seconds
        self._retries = max_retries
        self._client = client or httpx.Client(timeout=60.0)
        self._sleep = sleep
        opts = ",".join(f"{k}={v}" for k, v in sorted(self._options.items()))
        self.version = f"v1|{opts}"

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in SUPPORTED

    def parse(self, path: Path) -> ParsedDocument:
        key = credentials.get("llamaparse_api_key") or self._key
        if not key:
            raise ParserError("Add your LlamaParse API key in Settings (Your keys) to read this file.")
        headers = {"Authorization": f"Bearer {key}"}
        try:
            upload = request_with_retries(
                self._client, "POST", f"{self._base}/api/parsing/upload",
                headers=headers, data=self._options,
                files={"file": (path.name, path.read_bytes())},
                max_retries=self._retries, sleep=self._sleep, repeatable=False,
            )
        except (httpx.HTTPError, OSError) as exc:
            raise ParserError(f"llamaparse upload failed for {path.name}: {exc}") from exc
        if upload.status_code not in (200, 201):
            raise ParserError(f"llamaparse rejected {path.name}: HTTP {upload.status_code}")
        job_id = upload.json().get("id")
        if not job_id:
            raise ParserError("llamaparse upload returned no job id")

        deadline = time.monotonic() + self._timeout
        while True:
            try:
                status_resp = request_with_retries(
                    self._client, "GET", f"{self._base}/api/parsing/job/{job_id}",
                    headers=headers, max_retries=self._retries, sleep=self._sleep,
                )
            except httpx.HTTPError as exc:
                raise ParserError(f"llamaparse polling failed: {exc}") from exc
            if status_resp.status_code != 200:
                raise ParserError(f"llamaparse poll error: HTTP {status_resp.status_code}")
            status = str(status_resp.json().get("status", "")).upper()
            if status == "SUCCESS":
                break
            if status in {"ERROR", "CANCELED", "FAILED"}:
                raise ParserError(f"llamaparse job {job_id} {status.lower()}")
            if time.monotonic() > deadline:
                raise ParserError(f"llamaparse job {job_id} timed out after {self._timeout}s")
            self._sleep(self._poll)

        try:
            result = request_with_retries(
                self._client, "GET", f"{self._base}/api/parsing/job/{job_id}/result/markdown",
                headers=headers, max_retries=self._retries, sleep=self._sleep,
            )
        except httpx.HTTPError as exc:
            raise ParserError(f"llamaparse result fetch failed: {exc}") from exc
        if result.status_code != 200:
            raise ParserError(f"llamaparse result error: HTTP {result.status_code}")
        body: dict[str, Any] = result.json()
        return ParsedDocument(str(body.get("markdown", "")), self.name, self.version)
