"""Embeddings and index (to-do 1b.4: E2 and E4). No model and no keys: it reads what uploads recorded and searches the
vectors already stored.

* **Embedding cost and time (E2):** summed from each upload's "Embed changed chunks" step (`api/uploads.py`), which
  records the passages embedded, the tokens billed and the time. Dollars only when the Voyage embedding price is set in
  Settings (never a guessed price).
* **Approximate search recall (E4):** Qdrant finds the nearest meaning vectors with a shortcut (an HNSW graph), not by
  comparing against every vector. For a sample of stored passages used as stand-in questions, it compares the top `k`
  of the shortcut with the top `k` of an exact search, under the same permission filter a real search uses. The
  passage itself is left out of both lists, so the check measures its neighbours, as a question would find them.
  Real question vectors are not stored, so this is the standard approximation of ANN benchmarks."""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from typing import Any

from rag.index.base import SearchFilter
from rag.index.qdrant_index import QdrantIndex


def embedding_cost(runs: list[dict[str, Any]], price_per_mtok: float | None) -> dict[str, Any]:
    """`runs` from AppDB.runs: the successful uploads whose embed step embedded something (vectors reused from the
    cache cost nothing and are counted apart)."""
    files = passages = tokens = reused = 0
    seconds = 0.0
    paged_tokens = pages = 0
    for r in runs:
        if r.get("status") != "success":
            continue
        steps = {z["key"]: z for z in r.get("stages") or []}
        e = steps.get("embed")
        d = (e or {}).get("detail") or {}
        if not e or e.get("status") != "ok" or not d.get("embedded"):
            continue
        files += 1
        passages += int(d["embedded"])
        tokens += int(d.get("tokens") or 0)
        reused += int(d.get("cache_hits") or 0)
        seconds += float(e.get("ms") or 0) / 1000
        n_pages = ((steps.get("parse") or {}).get("detail") or {}).get("pages")
        if n_pages:  # a page count exists for PDFs only
            pages += int(n_pages)
            paged_tokens += int(d.get("tokens") or 0)
    out: dict[str, Any] = {"files": files, "passages": passages, "tokens": tokens, "reused_from_cache": reused,
                           "seconds": round(seconds, 1), "pages": pages, "price_per_mtok": price_per_mtok}
    if passages:
        out["tokens_per_passage"] = round(tokens / passages)
        out["passages_per_second"] = round(passages / seconds, 1) if seconds else None
    if pages:
        out["tokens_per_1000_pages"] = round(paged_tokens / pages * 1000)
    if price_per_mtok is not None:
        out["usd"] = round(tokens * price_per_mtok / 1e6, 4)
        if pages:
            out["usd_per_1000_pages"] = round(paged_tokens / pages * 1000 * price_per_mtok / 1e6, 4)
    return out


@dataclass(frozen=True)
class Recall:
    label: str
    queries: int
    recall: float  # share of the exact top k that the shortcut also returned, averaged over the queries
    worst: float  # the lowest single query
    perfect: int  # queries where the two lists hold the same passages
    ms_fast: float  # median time of one shortcut search
    ms_exact: float  # median time of one exact search


def ann_recall(index: QdrantIndex, queries: list[tuple[str, list[float]]], flt: SearchFilter | None, k: int = 10,
               label: str = "") -> Recall:
    shares, fast_ms, exact_ms = [], [], []
    for chunk_id, vector in queries:
        t0 = time.perf_counter()
        fast = index.search_dense(vector, flt, k + 1)
        t1 = time.perf_counter()
        exact = index.search_dense(vector, flt, k + 1, exact=True)
        t2 = time.perf_counter()
        fast_ms.append((t1 - t0) * 1000)
        exact_ms.append((t2 - t1) * 1000)
        want = [h.chunk_id for h in exact if h.chunk_id != chunk_id][:k]
        if not want:  # nothing this person can see
            continue
        got = {h.chunk_id for h in fast if h.chunk_id != chunk_id}
        shares.append(len(got & set(want)) / len(want))
    return Recall(label, len(shares), round(statistics.fmean(shares), 4) if shares else 1.0,
                  round(min(shares), 4) if shares else 1.0, sum(s == 1.0 for s in shares),
                  round(statistics.median(fast_ms), 2) if fast_ms else 0.0,
                  round(statistics.median(exact_ms), 2) if exact_ms else 0.0)
