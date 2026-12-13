"""LlamaParse adapter (managed). REST via httpx, so the llama-cloud SDK is not required.

Uses the current (v2) API: POST /api/v2/parse/upload with the file and a `configuration` JSON ({"tier", "version"}),
then GET /api/v2/parse/{id} until the job completes, then the same URL with expand=markdown,markdown_full. Tiers:
fast, cost_effective, agentic, agentic_plus. The web app's only reader; the tests use a mocked transport. Base URL,
tier, version and any extra configuration are settings, because they change.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from rag import credentials, progress
from rag.interfaces import ParsedDocument, ParserError
from rag.net import request_with_retries

TIERS = ("fast", "cost_effective", "agentic", "agentic_plus")
SUPPORTED = {".pdf", ".docx", ".pptx", ".xlsx", ".html", ".htm"}


def paged_markdown(pages: Any) -> str:
    """Per-page markdown joined with form-feed lines, which the ingest pipeline reads as page breaks: every passage then
    knows its page, and a citation can open the right page of the original file. A page that failed or came back
    empty leaves its place, so the later page numbers stay right."""
    if not isinstance(pages, list):
        return ""
    by_number: dict[int, str] = {}
    for index, page in enumerate(pages, start=1):
        if isinstance(page, dict) and isinstance(page.get("markdown"), str):
            number = page.get("page_number")
            by_number[number if isinstance(number, int) and number >= 1 else index] = page["markdown"].strip("\n")
    if not by_number:
        return ""
    return "\n\f\n".join(by_number.get(n, "") for n in range(1, max(by_number) + 1))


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
        tier: str = "cost_effective",
        api_version: str = "latest",
    ) -> None:
        if not api_key and not defer_key:
            raise ValueError("LlamaParse needs an API key")
        if tier not in TIERS:
            raise ValueError(f"LlamaParse tier must be one of {', '.join(TIERS)}")
        self._key = api_key
        self._base = base_url.rstrip("/")
        self._options = dict(options or {})
        self._tier = tier
        self._api_version = api_version
        self._timeout = timeout_seconds
        self._poll = poll_interval_seconds
        self._retries = max_retries
        self._client = client or httpx.Client(timeout=60.0)
        self._sleep = sleep
        opts = ",".join(f"{k}={v}" for k, v in sorted(self._options.items()))
        self.version = f"v2|{tier}|{api_version}|{opts}|pages"  # a different tier is a different parse: not a cache hit

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in SUPPORTED

    def parse(self, path: Path) -> ParsedDocument:
        key = credentials.get("llamaparse_api_key") or self._key
        if not key:
            raise ParserError("Add your LlamaParse API key in Settings (Your keys) to read this file.")
        headers = {"Authorization": f"Bearer {key}"}
        progress.report("parse", now="Sending the file to LlamaParse")
        configuration = {**self._options, "tier": self._tier, "version": self._api_version}
        try:
            upload = request_with_retries(
                self._client, "POST", f"{self._base}/api/v2/parse/upload",
                headers=headers, data={"configuration": json.dumps(configuration)},
                files={"file": (path.name, path.read_bytes())},
                max_retries=self._retries, sleep=self._sleep, repeatable=False,
            )
        except (httpx.HTTPError, OSError) as exc:
            raise ParserError(f"llamaparse upload failed for {path.name}: {exc}") from exc
        if upload.status_code in (401, 403):
            raise ParserError("LlamaParse rejected your API key. Check it in Settings.")
        if upload.status_code not in (200, 201):
            raise ParserError(f"llamaparse rejected {path.name}: HTTP {upload.status_code}")
        job_id = upload.json().get("id")
        if not job_id:
            raise ParserError("llamaparse upload returned no job id")

        url = f"{self._base}/api/v2/parse/{job_id}"
        began = time.monotonic()
        deadline = began + self._timeout
        while True:
            try:
                status_resp = request_with_retries(
                    self._client, "GET", url, headers=headers, max_retries=self._retries, sleep=self._sleep,
                )
            except httpx.HTTPError as exc:
                raise ParserError(f"llamaparse polling failed: {exc}") from exc
            if status_resp.status_code != 200:
                raise ParserError(f"llamaparse poll error: HTTP {status_resp.status_code}")
            job: dict[str, Any] = status_resp.json().get("job") or {}  # polling nests it; the create reply does not
            status = str(job.get("status", "")).upper()
            if status == "COMPLETED":
                break
            if status in {"FAILED", "CANCELLED", "CANCELED", "ERROR"}:
                why = str(job.get("error_message") or "")[:200]
                raise ParserError(f"llamaparse job {job_id} {status.lower()}" + (f": {why}" if why else ""))
            if time.monotonic() > deadline:
                raise ParserError(f"llamaparse job {job_id} timed out after {self._timeout}s")
            label = {"PENDING": "waiting in LlamaParse's queue", "RUNNING": "LlamaParse is reading it"}.get(
                status, f"LlamaParse status: {status.lower() or 'starting'}")
            progress.report("parse", now=f"{label.capitalize()} ({int(time.monotonic() - began)} s so far)")
            self._sleep(self._poll)

        progress.report("parse", now="Downloading the result")
        try:
            result = request_with_retries(
                self._client, "GET", url, params={"expand": "markdown,markdown_full"}, headers=headers,
                max_retries=self._retries, sleep=self._sleep,
            )
        except httpx.HTTPError as exc:
            raise ParserError(f"llamaparse result fetch failed: {exc}") from exc
        if result.status_code != 200:
            raise ParserError(f"llamaparse result error: HTTP {result.status_code}")
        body: dict[str, Any] = result.json()
        pages = (body.get("markdown") or {}).get("pages")
        markdown = paged_markdown(pages)  # keeps page numbers for citations
        if not markdown.strip():
            full = body.get("markdown_full")
            markdown = full if isinstance(full, str) else ""
        # the page count is what LlamaParse charges for: it feeds the read step's cost on the Pipeline page
        return ParsedDocument(markdown, self.name, self.version, pages=len(pages) if isinstance(pages, list) else None)
