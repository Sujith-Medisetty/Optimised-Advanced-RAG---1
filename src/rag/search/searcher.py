"""The search pipeline: query -> hybrid retrieve -> fuse -> rerank -> group duplicates -> expand -> cite.

Who does what: the AGENT writes the query and filters (it knows the conversation); this class embeds the query,
asks the index for dense and keyword candidates (filters are applied INSIDE the index, before ranking), fuses
the two ranked lists with RRF, reranks the best candidates with a cross-encoder, collapses identical chunks into
one result that lists every place it was found, attaches neighbouring chunks for context, and abstains when the
evidence is weak. Every stage's outcome is recorded in `debug` so a human can see why a chunk was or was not returned.
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from rag import usage
from rag.index.base import Hit, SearchFilter, VectorIndex
from rag.index.text import SparseEncoder
from rag.interfaces import Embedder
from rag.search.fusion import Fused, rrf
from rag.search.rerank import Reranker

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SearchConfig:
    candidates: int = 60  # per retriever
    fuse_k: int = 60
    dense_weight: float = 2.0  # see Settings.search_dense_weight
    sparse_weight: float = 1.0
    rerank_candidates: int = 40
    top_k: int = 8  # the most passages a search gives (a caller asking for a number gets exactly that many)
    # The adaptive cut, for a search that names no number (every search the assistant makes): after reranking, keep
    # the passages scoring at least `keep_share` of the best one, never fewer than `min_results` nor more than
    # `top_k`. One clear match gives few passages; many close scores (a question spread over several places) give
    # more. 0 = always `top_k`. Tuned on 156 searches over 7 question sets (2026-12-15): 0.6 with 3 to 8 found the
    # right passage for 98.1% (fixed 6: 97.4%) and every needed passage for 79.5% (77.6%), with 6.5 passages on average.
    keep_share: float = 0.6
    min_results: int = 3
    expand: int = 1  # neighbouring chunks to attach on each side (0 = none)
    group_duplicates: bool = True
    # Abstain when the best reranker score is below this. Scores are model-specific, so this is tuned on the
    # golden set. None = never abstain on score (only when nothing at all was found).
    min_rerank_score: float | None = None
    max_context_chars: int = 1200  # per side


@dataclass(frozen=True)
class Citation:
    chunk_id: str
    doc_id: str
    doc_title: str
    source_path: str
    section: str
    doc_version: str | None
    page_start: int | None
    page_end: int | None
    start_line: int | None
    end_line: int | None
    ordinal: int

    @staticmethod
    def from_hit(h: Hit) -> Citation:
        p = h.payload
        return Citation(
            h.chunk_id, h.doc_id, p.get("doc_title") or "", p.get("source_path") or "", p.get("section") or "",
            p.get("doc_version"), p.get("page_start"), p.get("page_end"), p.get("start_line"), p.get("end_line"),
            h.ordinal,
        )


@dataclass(frozen=True)
class SearchResult:
    chunk_id: str
    text: str
    score: float  # the final ordering score (reranker score if reranked, else fused RRF)
    citation: Citation
    also_found_in: tuple[Citation, ...] = ()  # identical text elsewhere (other documents/positions)
    context_before: str = ""
    context_after: str = ""
    signals: dict[str, Any] = field(default_factory=dict)  # per-retriever ranks/scores, rerank score


@dataclass(frozen=True)
class SearchResponse:
    query: str
    results: tuple[SearchResult, ...]
    abstained: bool = False
    reason: str = ""
    debug: dict[str, Any] = field(default_factory=dict)


class _Clock:
    """Times the steps of one search into `ms`, and adds each to the open usage collector (search_<step>_ms), so an
    answer knows how long its searches spent embedding the question, on meaning and keyword search, and reranking."""

    def __init__(self, ms: dict[str, float]) -> None:
        self.ms = ms

    @contextlib.contextmanager
    def __call__(self, step: str) -> Iterator[None]:
        started = time.perf_counter()
        try:
            yield
        finally:
            took = (time.perf_counter() - started) * 1000
            self.ms[step] = round(self.ms.get(step, 0.0) + took, 2)
            usage.add(f"search_{step}_ms", max(1, round(took)))


class Searcher:
    def __init__(
        self,
        index: VectorIndex,
        embedder: Embedder,
        encoder: SparseEncoder | None = None,
        reranker: Reranker | None = None,
        config: SearchConfig | None = None,
        tracer: Callable[[dict[str, Any]], None] | None = None,
        saved: Callable[[Sequence[tuple[str, str]]], set[str]] | None = None,
    ) -> None:
        """`saved` (the manifest's): which (doc_id, chunk_id) candidates belong to a saved file. Without it every
        candidate the index returns is kept."""
        self._tracer = tracer
        self._saved = saved
        self._index, self._embedder = index, embedder
        self._encoder = encoder or SparseEncoder()
        self._reranker = reranker
        self.config = config or SearchConfig()

    def search(self, query: str, flt: SearchFilter | None = None, top_k: int | None = None,
               rerank: bool = True) -> SearchResponse:
        started = time.perf_counter()
        resp = self._search(query, flt, top_k, rerank)
        if self._tracer is not None:
            self._tracer({
                "ts": time.time(), "query": query, "filter": asdict(flt) if flt else None,
                "abstained": resp.abstained, "reason": resp.reason,
                "results": [{"chunk_id": r.chunk_id, "score": r.score, "path": r.citation.source_path,
                             "section": r.citation.section} for r in resp.results],
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                "candidates": {k: len(v) for k, v in resp.debug.items() if k in ("dense", "sparse", "fused")},
            })
        return resp

    def _search(self, query: str, flt: SearchFilter | None, top_k: int | None, rerank: bool) -> SearchResponse:
        cfg = self.config
        adaptive = top_k is None or top_k < 1  # no number asked for: the cut on the scores decides, up to top_k
        top_k = top_k if top_k is not None and top_k >= 1 else max(1, cfg.top_k)  # 0 or negative: the default
        query = query.strip()
        if not query:
            return SearchResponse(query, (), True, "empty query")

        debug: dict[str, Any] = {}
        ms: dict[str, float] = {}
        debug["ms"] = ms  # how long each step took, also added to the answer's usage (search_<step>_ms)
        clock = _Clock(ms)
        try:
            with clock("embed"):
                vector = self._embedder.embed_query(query)
            with clock("meaning"):
                dense = self._index.search_dense(vector, flt, cfg.candidates)
        except Exception as exc:  # embedding provider down: keyword search still works
            log.warning("query embedding failed, falling back to keyword search only: %s", exc)
            debug["embed_error"] = f"{type(exc).__name__}: {exc}"
            dense = []
        with clock("keyword"):
            sparse = self._index.search_sparse(self._encoder.encode_query(query), flt, cfg.candidates)
        with clock("combine"):
            fused = rrf({"dense": dense, "sparse": sparse}, cfg.fuse_k,
                        {"dense": cfg.dense_weight, "sparse": cfg.sparse_weight})
            if self._saved is not None and fused:  # passages of an update that has not finished (or failed halfway)
                keep = self._saved([(f.hit.doc_id, f.hit.chunk_id) for f in fused])
                if len(keep) < len(fused):
                    debug["unsaved"] = [f.hit.chunk_id for f in fused if f.hit.chunk_id not in keep]
                    fused = [f for f in fused if f.hit.chunk_id in keep]
        debug.update({
            "dense": [h.chunk_id for h in dense], "sparse": [h.chunk_id for h in sparse],
            "fused": [f.hit.chunk_id for f in fused],
        })
        if not fused:
            return SearchResponse(query, (), True, "no candidates matched the query and filters", debug)

        ordered: list[tuple[Fused, float, dict[str, Any]]] | None = None
        cut: float | None = None  # passages scoring below this are left out (after the first `min_results`)
        if rerank and self._reranker is not None:
            pool = fused[: cfg.rerank_candidates]
            try:
                with clock("rerank"):
                    scored = self._reranker.rerank(query, [self._rerank_text(f.hit) for f in pool], len(pool))
            except Exception as exc:  # reranker down: keep the fused order rather than failing the search
                log.warning("reranking failed, using the fused order: %s", exc)
                debug["rerank_error"] = f"{type(exc).__name__}: {exc}"
            else:
                ordered = [(pool[i], s, {"rerank": s}) for i, s in scored]
                debug["reranked"] = [(pool[i].hit.chunk_id, s) for i, s in scored]
                best = ordered[0][1] if ordered else 0.0
                # asked for more than the reranker saw: the rest follow in fused order, scored just below the last
                # reranked result so the order holds for anyone sorting by score
                seen = {pool[i].hit.chunk_id for i, _ in scored}
                floor = min((s for _, s in scored), default=0.0)
                tail = [f for f in fused if f.hit.chunk_id not in seen]
                ordered += [(f, floor - (n + 1) * 1e-6, {"rerank": None, "beyond_rerank_pool": True})
                            for n, f in enumerate(tail)]
                if adaptive and cfg.keep_share > 0 and best > 0:
                    cut = best * cfg.keep_share
                    debug["cut"] = round(cut, 4)
                if cfg.min_rerank_score is not None and best < cfg.min_rerank_score:
                    debug["best_rerank_score"] = best
                    return SearchResponse(
                        query, (), True,
                        f"best rerank score {best:.3f} is below the threshold {cfg.min_rerank_score:.3f}", debug)
        if ordered is None:
            ordered = [(f, f.score, {}) for f in fused]

        with clock("assemble"):
            results = self._assemble(ordered, top_k, cut, min(cfg.min_results, top_k))
        debug["returned"] = [r.chunk_id for r in results]
        return SearchResponse(query, tuple(results), False, "", debug)

    @staticmethod
    def _rerank_text(h: Hit) -> str:
        """What the reranker reads: the same document/section context the embedding saw, then the text."""
        p = h.payload
        context = " > ".join(x for x in (p.get("doc_title"), p.get("section")) if x)
        return f"{context}\n\n{h.text}" if context else h.text

    # ------------------------------------------------------------------------------ assembling
    def _assemble(self, ordered: Sequence[tuple[Fused, float, dict[str, Any]]], top_k: int, cut: float | None = None,
                  least: int = 0) -> list[SearchResult]:
        """The first `top_k` distinct passages (duplicates attached to the first copy); with a `cut`, the list also
        ends at the first passage scoring below it, once `least` are in (`ordered` is best first)."""
        groups: list[tuple[Fused, float, dict[str, Any], list[Hit]]] = []
        by_hash: dict[str, int] = {}
        for fused, score, extra in ordered:
            h = fused.hit
            key = h.payload.get("content_hash")
            if self.config.group_duplicates and key is not None and key in by_hash:
                groups[by_hash[key]][3].append(h)
                continue
            if len(groups) >= top_k or (cut is not None and len(groups) >= least and score < cut):
                if self.config.group_duplicates and key is not None:
                    continue  # still scanning only to attach duplicates of already-chosen results
                break
            if key is not None:
                by_hash[key] = len(groups)
            groups.append((fused, score, extra, []))
        before_after = self._neighbors([g[0].hit for g in groups])
        out: list[SearchResult] = []
        for fused, score, extra, dupes in groups:
            h = fused.hit
            before, after = before_after.get(h.chunk_id, ("", ""))
            if self.config.expand <= 0:  # no neighbours requested: still give a split paragraph its lead-in
                before = h.payload.get("overlap_before") or ""
            out.append(SearchResult(
                chunk_id=h.chunk_id, text=h.text, score=score, citation=Citation.from_hit(h),
                also_found_in=tuple(Citation.from_hit(d) for d in dupes),
                context_before=before, context_after=after,
                signals={"ranks": dict(fused.ranks), "raw": dict(fused.raw), "fused": fused.score, **extra},
            ))
        return out

    def _neighbors(self, hits: Sequence[Hit]) -> dict[str, tuple[str, str]]:
        n = self.config.expand
        if n <= 0 or not hits:
            return {}
        chosen = {h.chunk_id for h in hits}
        wanted: dict[str, set[int]] = {}
        for h in hits:
            wanted.setdefault(h.doc_id, set()).update(range(max(0, h.ordinal - n), h.ordinal + n + 1))
        fetched: dict[tuple[str, int], Hit] = {}
        for doc_id, ordinals in wanted.items():
            for nb in self._index.neighbors(doc_id, sorted(ordinals)):
                fetched[(doc_id, nb.ordinal)] = nb
        if self._saved is not None and fetched:  # as for results: no passage of an update that has not finished
            keep = self._saved([(nb.doc_id, nb.chunk_id) for nb in fetched.values()])
            fetched = {k: nb for k, nb in fetched.items() if nb.chunk_id in keep}
        limit = self.config.max_context_chars
        out: dict[str, tuple[str, str]] = {}
        for h in hits:
            before = [fetched[(h.doc_id, o)] for o in range(h.ordinal - n, h.ordinal) if (h.doc_id, o) in fetched]
            after = [fetched[(h.doc_id, o)] for o in range(h.ordinal + 1, h.ordinal + n + 1)
                     if (h.doc_id, o) in fetched]
            b = "\n\n".join(x.text for x in before if x.chunk_id not in chosen)[-limit:]
            a = "\n\n".join(x.text for x in after if x.chunk_id not in chosen)[:limit]
            out[h.chunk_id] = (b, a)
        return out
