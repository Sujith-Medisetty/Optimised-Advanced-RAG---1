"""Voyage AI embeddings (managed). REST via httpx.

NOTE: written from the documented shape of POST {base}/embeddings (input, model, input_type, truncation,
output_dimension -> data[].embedding) but NOT yet exercised against the live service; tested here with a
mocked transport. Model name, base URL, dimension and batch size are all configuration. Verify against the
current Voyage docs (model names, dimensions, batch/token limits) before relying on it.
"""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

import httpx

from rag import credentials, progress, usage
from rag.interfaces import EmbeddingError
from rag.net import request_with_retries

LIMITS_FORGOTTEN_AFTER = 120.0  # seconds without a refusal before the learned limits are dropped and tested again
ROUND_SIZE = 32  # passages per round the caller stores and reports on, so progress is saved and visible
MAX_RATE_RETRIES = 8  # waits between tries are 5 s, 10 s, ... up to a minute: a few minutes in all
QUERY_RATE_RETRIES = 2  # a person is waiting for an answer: do not hold them for minutes
_RPM = re.compile(r"(\d+)\s*RPM", re.I)
_TPM = re.compile(r"(\d+(?:\.\d+)?)\s*([KM]?)\s*TPM", re.I)


class _RateLimited(Exception):
    def __init__(self, wait: float | None, rpm: int | None, tpm: int | None) -> None:
        super().__init__("rate limited")
        self.wait, self.rpm, self.tpm = wait, rpm, tpm


def _est_tokens(text: str) -> int:
    return max(1, len(text) // 3)  # on the cautious side: better to send a little less than to be refused


def rate_limit_message(rpm: int | None, tpm: int | None) -> str:
    limit = f" ({rpm} requests and {int(tpm / 1000)}K tokens a minute)" if rpm and tpm else ""
    return ("Voyage is limiting your account" + limit + ". This usually means no payment method is added in "
            "Voyage's billing page, which keeps the limits very low. Add one there to lift them. Until then files "
            "are embedded slowly and may need a retry.")


NEEDS_KEY = "Add your Voyage API key in Settings (Your keys) so your files and questions can be searched."


class VoyageEmbedder:
    def __init__(
        self,
        api_key: str,
        model: str,
        dimension: int | None = None,
        output_dimension: int | None = None,
        base_url: str = "https://api.voyageai.com/v1",
        batch_size: int = 64,
        max_retries: int = 4,
        timeout_seconds: float = 60.0,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        defer_key: bool = False,
    ) -> None:
        """`defer_key`: the web app builds this without a key; each call uses the key of the person it is for."""
        if not api_key and not defer_key:
            raise ValueError("Voyage needs an API key (VOYAGE_API_KEY)")
        if not model:
            raise ValueError("Voyage needs a model name (VOYAGE_EMBED_MODEL)")
        self.model = model
        self._key = api_key
        self._base = base_url.rstrip("/")
        self._batch = max(1, batch_size)
        self._out_dim = output_dimension
        self._retries = max_retries
        self._sleep = sleep
        self._client = client or httpx.Client(timeout=timeout_seconds)
        self._dimension = dimension or output_dimension
        self.version = f"outdim={output_dimension or 'default'}"
        self.tokens_used = 0
        self._max_batch_tokens: int | None = None  # learned from the account's own limits when Voyage pushes back
        self._min_interval = 0.0
        self._learned_at = 0.0
        self._last_call = 0.0
        self._avg_tokens = 400
        self._pace_lock = threading.Lock()

    @property
    def dimension(self) -> int:
        """Known from config, or discovered with one tiny request the first time it is needed."""
        if self._dimension is None:
            self._dimension = len(self._with_patience(["dimension probe"], "query", QUERY_RATE_RETRIES)[0])
        return self._dimension

    def _embed(self, texts: Sequence[str], input_type: str) -> list[list[float]]:
        key = credentials.get("voyage_api_key") or self._key
        if not key:
            raise EmbeddingError(NEEDS_KEY)
        body: dict[str, Any] = {"input": list(texts), "model": self.model, "input_type": input_type,
                                "truncation": True}
        if self._out_dim:
            body["output_dimension"] = self._out_dim
        try:
            resp = request_with_retries(
                self._client, "POST", f"{self._base}/embeddings", json=body, retry_429=False,
                headers={"Authorization": f"Bearer {key}"}, max_retries=self._retries, sleep=self._sleep,
            )
        except httpx.HTTPError as exc:
            raise EmbeddingError(f"voyage request failed: {exc}") from exc
        if resp.status_code == 429:
            raw = resp.headers.get("Retry-After", "")
            rpm = _RPM.search(resp.text)
            tpm = _TPM.search(resp.text)
            tokens = None
            if tpm:
                tokens = int(float(tpm.group(1)) * {"": 1, "K": 1_000, "M": 1_000_000}[tpm.group(2).upper()])
            raise _RateLimited(float(raw) if raw.isdigit() else None, int(rpm.group(1)) if rpm else None, tokens)
        if resp.status_code != 200:
            raise EmbeddingError(f"voyage returned HTTP {resp.status_code}: {resp.text[:200]}")
        payload = resp.json()
        data = sorted(payload.get("data", []), key=lambda d: d.get("index", 0))
        if len(data) != len(texts):
            raise EmbeddingError(f"voyage returned {len(data)} vectors for {len(texts)} inputs")
        vectors = [list(map(float, d["embedding"])) for d in data]
        if self._dimension is not None and any(len(v) != self._dimension for v in vectors):
            raise EmbeddingError(
                f"voyage returned {len(vectors[0])}-dim vectors but {self._dimension} was configured"
            )
        self.tokens_used += int(payload.get("usage", {}).get("total_tokens", 0))
        usage.add("embed_tokens", int(payload.get("usage", {}).get("total_tokens", 0)))
        return vectors

    def _forget_stale_limits(self) -> None:
        """Limits come from the account (a free account, then a payment method added). They are kept only while Voyage
        keeps refusing: after a quiet spell they are dropped, and if the account is still limited the next refusal
        teaches them again at the cost of one free request."""
        if self._learned_at and time.monotonic() - self._learned_at > LIMITS_FORGOTTEN_AFTER:
            self._max_batch_tokens, self._min_interval, self._learned_at = None, 0.0, 0.0

    @property
    def preferred_batch(self) -> int:
        self._forget_stale_limits()
        """How many passages one round should hold: small once the account's limits are known, so a failure only
        costs a little (the caller stores vectors after every round)."""
        if self._max_batch_tokens is None:
            return min(self._batch, ROUND_SIZE)
        return max(1, min(self._batch, ROUND_SIZE, self._max_batch_tokens // max(1, self._avg_tokens)))

    def _next_batch(self, texts: Sequence[str], start: int) -> list[str]:
        self._forget_stale_limits()
        batch: list[str] = []
        used = 0
        for text in texts[start:start + self._batch]:
            cost = _est_tokens(text)
            if batch and self._max_batch_tokens is not None and used + cost > self._max_batch_tokens:
                break
            batch.append(text)
            used += cost
        if batch:
            self._avg_tokens = max(1, used // len(batch))
        return batch

    def _pace(self) -> None:
        self._forget_stale_limits()
        with self._pace_lock:
            wait = max(0.0, self._last_call + self._min_interval - time.monotonic())
            self._last_call = time.monotonic() + wait
        if wait >= 1:
            progress.report("embed", waiting=f"Keeping within Voyage's rate limit: next request in {int(wait)} s")
        if wait:
            self._sleep(wait)
        progress.report("embed", waiting=None)

    def _learn(self, rl: _RateLimited, batch: Sequence[str]) -> None:
        """Adapt to what the account allows: space the calls out and keep each one within the token budget."""
        self._learned_at = time.monotonic()
        if rl.rpm:
            self._min_interval = max(self._min_interval, 60.0 / rl.rpm * 1.15)
        if rl.tpm:
            per_request = int(rl.tpm / max(rl.rpm or 1, 1) * 0.7)
            self._max_batch_tokens = max(200, min(self._max_batch_tokens or per_request, per_request))
        elif len(batch) > 1:  # no numbers given: try half as much next time
            self._max_batch_tokens = max(200, sum(_est_tokens(t) for t in batch) // 2)

    def _wait_for(self, rl: _RateLimited, attempt: int) -> float:
        return min(60.0, max(rl.wait or 0.0, self._min_interval, 5.0 * attempt))

    def _with_patience(self, texts: Sequence[str], input_type: str, tries: int) -> list[list[float]]:
        attempt = 0
        while True:
            self._pace()
            try:
                return self._embed(texts, input_type)
            except _RateLimited as rl:
                attempt += 1
                self._learn(rl, texts)
                if attempt > tries:
                    raise EmbeddingError(rate_limit_message(rl.rpm, rl.tpm)) from rl
                self._sleep(self._wait_for(rl, attempt))

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        i = attempt = 0
        while i < len(texts):
            batch = self._next_batch(texts, i)  # re-cut after every refusal, with the limits learned so far
            self._pace()
            try:
                out.extend(self._embed(batch, "document"))
            except _RateLimited as rl:
                attempt += 1
                self._learn(rl, batch)
                if attempt > MAX_RATE_RETRIES:
                    raise EmbeddingError(rate_limit_message(rl.rpm, rl.tpm)) from rl
                pause = self._wait_for(rl, attempt)
                progress.report("embed", waiting=f"Voyage asked us to slow down (rate limit): trying again in "
                                                 f"{int(pause)} s (attempt {attempt} of {MAX_RATE_RETRIES})")
                self._sleep(pause)
                continue
            i += len(batch)
            attempt = 0
        return out

    def embed_query(self, text: str) -> list[float]:
        return self._with_patience([text], "query", QUERY_RATE_RETRIES)[0]
