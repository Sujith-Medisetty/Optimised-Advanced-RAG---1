"""Voyage AI embeddings (managed). REST via httpx.

NOTE: written from the documented shape of POST {base}/embeddings (input, model, input_type, truncation,
output_dimension -> data[].embedding) but NOT yet exercised against the live service; tested here with a
mocked transport. Model name, base URL, dimension and batch size are all configuration. Verify against the
current Voyage docs (model names, dimensions, batch/token limits) before relying on it.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

import httpx

from rag import credentials
from rag.interfaces import EmbeddingError
from rag.net import request_with_retries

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

    @property
    def dimension(self) -> int:
        """Known from config, or discovered with one tiny request the first time it is needed."""
        if self._dimension is None:
            self._dimension = len(self._embed(["dimension probe"], "query")[0])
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
                self._client, "POST", f"{self._base}/embeddings", json=body,
                headers={"Authorization": f"Bearer {key}"}, max_retries=self._retries, sleep=self._sleep,
            )
        except httpx.HTTPError as exc:
            raise EmbeddingError(f"voyage request failed: {exc}") from exc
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
        return vectors

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self._batch):
            out.extend(self._embed(texts[i:i + self._batch], "document"))
        return out

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "query")[0]
