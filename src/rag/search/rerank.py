"""Rerankers: take the query and candidate texts and score how well each one answers the query.

A reranker reads query and candidate TOGETHER (unlike the embedding comparison, which compares two
precomputed vectors), so it is slower but much more precise. Implementations:
  * LexicalReranker  offline, deterministic (term coverage + phrase matches). A stand-in for tests and for
                     running with no API; NOT a neural model.
  * VoyageReranker / CohereReranker  managed cross-encoders (REST via httpx). Written from the documented
                     request shapes and tested with mocked transports; verify against current docs.
All return (index_into_candidates, score) sorted best-first, scores higher = better.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any, Protocol

import httpx

from rag import credentials, usage
from rag.index.text import AnalyzerConfig, tokenize
from rag.interfaces import EmbeddingError
from rag.net import request_with_retries


class RerankError(EmbeddingError):
    """A reranking provider failed (after retries)."""


class Reranker(Protocol):
    model: str

    def rerank(self, query: str, candidates: Sequence[str], top_n: int) -> list[tuple[int, float]]: ...


class LexicalReranker:
    model = "lexical"

    def __init__(self, analyzer: AnalyzerConfig | None = None) -> None:
        self._cfg = analyzer or AnalyzerConfig()

    def rerank(self, query: str, candidates: Sequence[str], top_n: int) -> list[tuple[int, float]]:
        q = tokenize(query, self._cfg)
        qset = set(q)
        qbigrams = set(zip(q, q[1:], strict=False))
        scored: list[tuple[int, float]] = []
        for i, text in enumerate(candidates):
            toks = tokenize(text, self._cfg)
            tset = set(toks)
            coverage = len(qset & tset) / len(qset) if qset else 0.0
            bigrams = set(zip(toks, toks[1:], strict=False))
            phrase = len(qbigrams & bigrams) / len(qbigrams) if qbigrams else 0.0
            density = min(1.0, sum(1 for t in toks if t in qset) / max(1, len(toks)) * 8)
            scored.append((i, round(0.6 * coverage + 0.25 * phrase + 0.15 * density, 6)))
        scored.sort(key=lambda t: (-t[1], t[0]))
        return scored[:top_n]


class _RestReranker:
    def __init__(self, api_key: str, model: str, base_url: str, max_retries: int, timeout_seconds: float,
                 client: httpx.Client | None, sleep: Callable[[float], None], key_name: str = "",
                 defer_key: bool = False) -> None:
        if not api_key and not defer_key:
            raise ValueError("a reranker API key is required")
        self._key_name = key_name
        if not model:
            raise ValueError("a reranker model name is required")
        self.model, self._key = model, api_key
        self._base, self._retries, self._sleep = base_url.rstrip("/"), max_retries, sleep
        self._client = client or httpx.Client(timeout=timeout_seconds)

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        key = (credentials.get(self._key_name) if self._key_name else "") or self._key
        if not key:
            raise RerankError(f"Add your {self._key_name.split('_')[0].title()} API key in Settings (Your keys) "
                              "so results can be reranked.")
        try:
            # a person is waiting: when rate limited, fail fast and let the search keep its fused order
            resp = request_with_retries(
                self._client, "POST", f"{self._base}{path}", json=body, retry_429=False,
                headers={"Authorization": f"Bearer {key}"}, max_retries=self._retries, sleep=self._sleep,
            )
        except httpx.HTTPError as exc:
            raise RerankError(f"rerank request failed: {exc}") from exc
        if resp.status_code != 200:
            raise RerankError(f"rerank returned HTTP {resp.status_code}: {resp.text[:200]}")
        result: dict[str, Any] = resp.json()
        usage.add("rerank_tokens", int((result.get("usage") or {}).get("total_tokens", 0) or 0))
        usage.add("rerank_calls", 1)
        return result

    @staticmethod
    def _parse(items: list[dict[str, Any]], n_candidates: int) -> list[tuple[int, float]]:
        out = []
        for it in items:
            idx = int(it["index"])
            if not 0 <= idx < n_candidates:
                raise RerankError(f"reranker returned an out-of-range index {idx}")
            out.append((idx, float(it["relevance_score"])))
        out.sort(key=lambda t: (-t[1], t[0]))
        return out


class VoyageReranker(_RestReranker):
    def __init__(self, api_key: str, model: str, base_url: str = "https://api.voyageai.com/v1",
                 max_retries: int = 4, timeout_seconds: float = 60.0, client: httpx.Client | None = None,
                 sleep: Callable[[float], None] = time.sleep, defer_key: bool = False) -> None:
        super().__init__(api_key, model, base_url, max_retries, timeout_seconds, client, sleep, "voyage_api_key",
                         defer_key)

    def rerank(self, query: str, candidates: Sequence[str], top_n: int) -> list[tuple[int, float]]:
        if not candidates:
            return []
        data = self._post("/rerank", {"query": query, "documents": list(candidates), "model": self.model,
                                      "top_k": min(top_n, len(candidates)), "truncation": True})
        return self._parse(data.get("data", []), len(candidates))


class CohereReranker(_RestReranker):
    def __init__(self, api_key: str, model: str, base_url: str = "https://api.cohere.com/v2",
                 max_retries: int = 4, timeout_seconds: float = 60.0, client: httpx.Client | None = None,
                 sleep: Callable[[float], None] = time.sleep, defer_key: bool = False) -> None:
        super().__init__(api_key, model, base_url, max_retries, timeout_seconds, client, sleep, "cohere_api_key",
                         defer_key)

    def rerank(self, query: str, candidates: Sequence[str], top_n: int) -> list[tuple[int, float]]:
        if not candidates:
            return []
        data = self._post("/rerank", {"query": query, "documents": list(candidates), "model": self.model,
                                      "top_n": min(top_n, len(candidates))})
        return self._parse(data.get("results", []), len(candidates))
