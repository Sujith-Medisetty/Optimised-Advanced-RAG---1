"""Golden questions and retrieval metrics.

A golden question says: "for THIS question the right evidence is THIS text in THIS file". A returned result
counts as relevant when its file path matches and its text contains the evidence string (compared after
lowercasing, collapsing whitespace and dropping Markdown emphasis). Measuring retrieval directly, separately
from how an LLM phrases an answer, is what makes accuracy a number instead of a feeling.

Unanswerable questions have no expected evidence: the right behaviour is to abstain (or return nothing
relevant).
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rag.index.base import SearchFilter
from rag.search.searcher import SearchResponse, SearchResult


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[*`_]+", "", text)).strip().lower()


@dataclass(frozen=True)
class Evidence:
    path: str  # matched as a suffix of the result's source path
    text: str  # a short passage that must appear in the result


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    type: str  # single-fact | paraphrase | exact-identifier | version | multi-source | conflict | unanswerable
    expected: tuple[Evidence, ...] = ()
    filter: dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    @property
    def answerable(self) -> bool:
        return bool(self.expected)


def load_golden(path: str | Path) -> list[Question]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        Question(
            id=q["id"], question=q["question"], type=q["type"],
            expected=tuple(Evidence(e["path"], e["evidence"]) for e in q.get("expected", [])),
            filter=q.get("filter", {}), notes=q.get("notes", ""),
        )
        for q in raw["questions"]
    ]


def is_relevant(result: SearchResult, evidence: Evidence) -> bool:
    haystack = normalize(result.text)
    paths = [result.citation.source_path, *(c.source_path for c in result.also_found_in)]
    return normalize(evidence.text) in haystack and any(p.endswith(evidence.path) for p in paths)


def first_relevant_rank(results: Sequence[SearchResult], q: Question) -> int | None:
    """1-based rank of the first result that satisfies ANY expected evidence."""
    for rank, r in enumerate(results, start=1):
        if any(is_relevant(r, e) for e in q.expected):
            return rank
    return None


def evidence_found_at(results: Sequence[SearchResult], q: Question, k: int) -> int:
    """How many distinct expected evidences are covered by the top-k results."""
    return sum(any(is_relevant(r, e) for r in results[:k]) for e in q.expected)


@dataclass(frozen=True)
class QuestionOutcome:
    question: Question
    rank: int | None
    abstained: bool
    top_paths: tuple[str, ...]
    coverage: dict[int, float]  # k -> share of expected evidences found in top k
    best_score: float | None = None  # best reranker score (None if the search was not reranked)


@dataclass
class EvalReport:
    outcomes: list[QuestionOutcome]
    ks: tuple[int, ...]

    def _answerable(self) -> list[QuestionOutcome]:
        return [o for o in self.outcomes if o.question.answerable]

    def recall_at(self, k: int, outcomes: Sequence[QuestionOutcome] | None = None) -> float:
        pool = list(outcomes if outcomes is not None else self._answerable())
        return sum(o.coverage[k] for o in pool) / len(pool) if pool else 0.0

    def hit_at(self, k: int, outcomes: Sequence[QuestionOutcome] | None = None) -> float:
        pool = list(outcomes if outcomes is not None else self._answerable())
        return sum(1 for o in pool if o.rank is not None and o.rank <= k) / len(pool) if pool else 0.0

    def mrr(self, outcomes: Sequence[QuestionOutcome] | None = None) -> float:
        pool = list(outcomes if outcomes is not None else self._answerable())
        return sum(1 / o.rank for o in pool if o.rank) / len(pool) if pool else 0.0

    def abstain_rate_unanswerable(self) -> float | None:
        pool = [o for o in self.outcomes if not o.question.answerable]
        return sum(o.abstained for o in pool) / len(pool) if pool else None

    def false_abstain_rate(self) -> float:
        pool = self._answerable()
        return sum(o.abstained for o in pool) / len(pool) if pool else 0.0

    def by_type(self) -> dict[str, dict[str, float]]:
        groups: dict[str, list[QuestionOutcome]] = defaultdict(list)
        for o in self.outcomes:
            groups[o.question.type].append(o)
        out: dict[str, dict[str, float]] = {}
        for t, pool in sorted(groups.items()):
            if all(not o.question.answerable for o in pool):
                out[t] = {"n": len(pool), "abstained": sum(o.abstained for o in pool) / len(pool)}
            else:
                hits = {f"hit@{k}": self.hit_at(k, pool) for k in self.ks}
                out[t] = {"n": len(pool), "mrr": self.mrr(pool), **hits}
        return out

    def threshold_sweep(self, thresholds: Sequence[float]) -> list[tuple[float, float, float]]:
        """For each candidate abstain threshold: (threshold, share of ANSWERABLE questions wrongly refused,
        share of UNANSWERABLE questions correctly refused). Pick the point that suits the product."""
        answerable = [o for o in self.outcomes if o.question.answerable and o.best_score is not None]
        unanswerable = [o for o in self.outcomes if not o.question.answerable and o.best_score is not None]
        rows = []
        for t in thresholds:
            wrong = sum(1 for o in answerable if (o.best_score or 0.0) < t) / len(answerable) if answerable else 0.0
            refused = sum(1 for o in unanswerable if (o.best_score or 0.0) < t)
            right = refused / len(unanswerable) if unanswerable else 0.0
            rows.append((t, wrong, right))
        return rows

    def misses(self, k: int) -> list[QuestionOutcome]:
        return [o for o in self._answerable() if o.rank is None or o.rank > k]

    def summary(self) -> dict[str, Any]:
        return {
            "questions": len(self.outcomes), "answerable": len(self._answerable()),
            "mrr": round(self.mrr(), 4),
            **{f"hit@{k}": round(self.hit_at(k), 4) for k in self.ks},
            **{f"recall@{k}": round(self.recall_at(k), 4) for k in self.ks},
            "false_abstain_rate": round(self.false_abstain_rate(), 4),
            "abstain_rate_on_unanswerable": self.abstain_rate_unanswerable(),
        }


def filter_from(d: dict[str, Any]) -> SearchFilter | None:
    if not d:
        return None
    mapping = {"doc_ids": "doc_ids", "products": "products", "doc_versions": "doc_versions", "doc_types": "doc_types",
               "kinds": "kinds", "source_kinds": "source_kinds", "languages": "languages",
               "acl_groups": "acl_groups"}
    kwargs: dict[str, Any] = {mapping[k]: tuple(v) for k, v in d.items() if k in mapping}
    if "path_prefix" in d:
        kwargs["path_prefix"] = d["path_prefix"]
    return SearchFilter(**kwargs)


def evaluate(
    search: Callable[[str, SearchFilter | None], SearchResponse],
    questions: Sequence[Question],
    ks: tuple[int, ...] = (1, 3, 5, 8),
) -> EvalReport:
    outcomes: list[QuestionOutcome] = []
    for q in questions:
        resp = search(q.question, filter_from(q.filter))
        results = list(resp.results)
        rank = first_relevant_rank(results, q) if q.answerable else None
        coverage = {k: (evidence_found_at(results, q, k) / len(q.expected) if q.expected else 0.0) for k in ks}
        best = results[0].signals.get("rerank") if results else resp.debug.get("best_rerank_score")
        outcomes.append(QuestionOutcome(q, rank, resp.abstained, tuple(r.citation.source_path for r in results[:3]),
                                        coverage, best))
    return EvalReport(outcomes, ks)


def format_report(rep: EvalReport, show_misses: int = 8, k: int = 5) -> str:
    s = rep.summary()
    lines = [f"Questions: {s['questions']} ({s['answerable']} answerable)",
             "  " + "  ".join(f"hit@{k_}={s[f'hit@{k_}']:.2f}" for k_ in rep.ks) + f"  MRR={s['mrr']:.3f}",
             "  " + "  ".join(f"recall@{k_}={s[f'recall@{k_}']:.2f}" for k_ in rep.ks),
             f"  false-abstain rate (answerable): {s['false_abstain_rate']:.2f}"]
    if s["abstain_rate_on_unanswerable"] is not None:
        lines.append(f"  abstain rate (unanswerable):    {s['abstain_rate_on_unanswerable']:.2f}")
    lines.append("By type:")
    for t, m in rep.by_type().items():
        detail = " ".join(f"{k_}={v:.2f}" if isinstance(v, float) else f"{k_}={v}" for k_, v in m.items())
        lines.append(f"  {t:<18} {detail}")
    sweep = rep.threshold_sweep([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    if any(o.best_score is not None for o in rep.outcomes):
        lines.append("Abstain threshold sweep (scores are model-specific; pick on YOUR reranker):")
        lines.append("  threshold  wrongly-refused(answerable)  correctly-refused(unanswerable)")
        for thr, wrong, right in sweep:
            lines.append(f"  {thr:>8.2f}  {wrong:>27.2f}  {right:>31.2f}")
    misses = rep.misses(k)
    if misses:
        lines.append(f"Misses (not in top {k}): {len(misses)}")
        for o in misses[:show_misses]:
            top = ", ".join(o.top_paths)
            lines.append(f"  [{o.question.id}] {o.question.question}\n      rank={o.rank} top: {top}")
    return "\n".join(lines)
