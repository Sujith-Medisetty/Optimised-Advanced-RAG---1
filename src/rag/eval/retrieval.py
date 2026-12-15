"""Search-only tests: did the search find the passage that holds the answer, and how high did it rank it?

No chat model is used: each question is searched once, as asked, with the app's own search (the same one the assistant
calls first), and the ranked lists every search already keeps are scored:

  sparse    keywords only (BM25)
  dense     meaning only (vectors)
  fused     the two combined (reciprocal rank fusion), before reranking
  reranked  the combined list after the reranker (its whole pool)
  returned  what the assistant is given (the first `top_k` after reranking, duplicates merged)

So one search per question measures hybrid vs dense-only vs keyword-only and the lift from reranking, with no extra
calls. Which passages count as right comes from the evidence trace (`trace.locate`): the passages that hold a
question's evidence quote(s), or failing a quote, the passages on its expected page(s). A question needing several
quotes has one "piece" per quote; a list has found a piece when any of that piece's passages is in it.

Metrics (over the questions whose evidence could be placed):
  hit@k        the first right passage is in the top k
  recall@k     share of a question's pieces found in the top k (= hit@k for one-piece questions)
  MRR          mean of 1 / rank of the first right passage (0 when not found)
  nDCG@10      rank-discounted gain, one unit per piece (ideal: every piece in the first places)
  precision@5  share of the top 5 that are right passages (low by nature when a question has one piece)
  complete     share of questions with EVERY piece somewhere in the list: for "returned", every passage the answer
               needs reached the assistant (the measure for questions whose pieces sit far apart)

Not-in-the-document questions have no right passage: their best rerank score is kept, to set an abstain threshold
(an answerable question should score above it, an unanswerable one below).
"""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

from rag.eval.trace import Evidence

LISTS = ("returned", "reranked", "fused", "dense", "sparse")
LIST_LABELS = {
    "returned": "What the assistant gets (hybrid + rerank, top results)",
    "reranked": "Hybrid + rerank (the whole reranked pool)",
    "fused": "Hybrid, before rerank",
    "dense": "Meaning only (vectors)",
    "sparse": "Keywords only (BM25)",
}
KS = (1, 3, 5, 10)
NDCG_K = 10
PRECISION_K = 5
KEEP_RANKS = 50  # positions of right passages are kept down to here (enough for every metric above)
METRICS_VERSION = 1  # recorded with every search run


def lists_of(debug: dict[str, Any]) -> dict[str, list[str]]:
    """The ranked chunk-id lists of one search, from its debug record."""
    out = {k: [str(x) for x in debug.get(k, [])] for k in ("returned", "fused", "dense", "sparse")}
    reranked = debug.get("reranked")
    if reranked:  # [(chunk_id, score), ...]; the rest of the fused list follows the reranked pool
        head = [str(c) for c, _ in reranked]
        seen = set(head)
        out["reranked"] = head + [c for c in out["fused"] if c not in seen]
    else:  # no reranker (or it failed): the fused order is what was used
        out["reranked"] = list(out["fused"])
    return out


def scores_of(debug: dict[str, Any]) -> list[float]:
    """The reranker's score of each passage in its pool, in the order of the "reranked" list (empty without a
    reranker): kept so a cut on the scores (how many passages to give) can be tried on a stored run."""
    return [round(float(s), 4) for _, s in debug.get("reranked") or []]


def rank_one(groups: Sequence[frozenset[str]], ranked: Sequence[str]) -> dict[str, Any]:
    """Where the right passages sit in one ranked list: the first right rank, each piece's first rank, and the
    positions of right passages (all 1-based)."""
    relevant = frozenset().union(*groups) if groups else frozenset()
    pos = [i + 1 for i, c in enumerate(ranked[:KEEP_RANKS]) if c in relevant]
    pieces = [next((i + 1 for i, c in enumerate(ranked) if c in g), None) for g in groups]
    return {"first": pos[0] if pos else None, "pieces": pieces, "right_at": pos, "length": len(ranked)}


def search_record(ev: Evidence, lists: dict[str, list[str]], best_score: float | None,
                  abstain: bool, scores: Sequence[float] = ()) -> dict[str, Any]:
    """What a search-only answer stores: per list, where the right passages ranked, and the reranker's scores."""
    rec: dict[str, Any] = {"version": METRICS_VERSION, "method": ev.method, "best_score": best_score,
                           "abstain": abstain, "pieces": len(ev.groups), "labels": list(ev.labels),
                           "parsed": ev.parsed, "note": ev.note}
    if scores:
        rec["scores"] = list(scores)
    if not abstain and ev.groups:
        rec["ranks"] = {name: rank_one(ev.groups, lists.get(name, [])) for name in LISTS}
    return rec


# ------------------------------------------------------------------------------------------------- metrics
def _hit(r: dict[str, Any], k: int) -> float:
    return 1.0 if r["first"] is not None and r["first"] <= k else 0.0


def _recall(r: dict[str, Any], k: int) -> float:
    pieces = r["pieces"]
    return sum(1 for p in pieces if p is not None and p <= k) / len(pieces) if pieces else 0.0


def _rr(r: dict[str, Any]) -> float:
    return 1 / r["first"] if r["first"] else 0.0


def _ndcg(r: dict[str, Any], k: int = NDCG_K) -> float:
    """Gain at a rank = the pieces first found there (one passage can hold two pieces' evidence). The ideal puts the
    same gains, plus one per piece not found in the top k, at ranks 1, 2, ... in descending order, so the score is at
    most 1. (Before 2026-12-12 two pieces in one passage both counted at rank 1 against an ideal of ranks 1 and 2,
    which gave scores above 1.)"""
    pieces = r["pieces"]
    if not pieces:
        return 0.0
    found = Counter(p for p in pieces if p is not None and p <= k)
    dcg = sum(g / math.log2(1 + p) for p, g in found.items())
    gains = sorted([*found.values(), *[1] * (len(pieces) - sum(found.values()))], reverse=True)
    ideal = sum(g / math.log2(1 + i) for i, g in enumerate(gains[:k], start=1))
    return min(1.0, dcg / ideal) if ideal else 0.0


def _precision(r: dict[str, Any], k: int = PRECISION_K) -> float:
    return sum(1 for p in r["right_at"] if p <= k) / k


def metrics(ranks: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """The metrics of one list over several questions (each a `rank_one` result)."""
    rs = list(ranks)
    if not rs:
        return {"n": 0}
    out: dict[str, Any] = {"n": len(rs)}
    for k in KS:
        out[f"hit@{k}"] = statistics.fmean(_hit(r, k) for r in rs)
    for k in (5, 10):
        out[f"recall@{k}"] = statistics.fmean(_recall(r, k) for r in rs)
    out["mrr"] = statistics.fmean(_rr(r) for r in rs)
    out[f"ndcg@{NDCG_K}"] = statistics.fmean(_ndcg(r) for r in rs)
    out[f"precision@{PRECISION_K}"] = statistics.fmean(_precision(r) for r in rs)
    out["complete"] = statistics.fmean(1.0 if r["pieces"] and all(p is not None for p in r["pieces"]) else 0.0
                                       for r in rs)
    out["not_found"] = sum(1 for r in rs if r["first"] is None)
    return out


def threshold_sweep(found: Sequence[float], absent: Sequence[float],
                    steps: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)) -> list[dict[str, Any]]:
    """For each abstain threshold on the best rerank score: share of answerable questions that would be wrongly
    refused, and of not-in-the-document questions rightly refused."""
    rows = []
    for t in steps:
        rows.append({"threshold": t,
                     "wrongly_refused": sum(s < t for s in found) / len(found) if found else None,
                     "rightly_refused": sum(s < t for s in absent) / len(absent) if absent else None})
    return rows


def summarize(records: Iterable[Any]) -> dict[str, Any] | None:
    """The search-only results of a run: metrics per list, per question group, the misses and the abstain sweep.
    None when the run is not a search-only run."""
    recs = [r for r in records if getattr(r, "search", None)]
    if not recs:
        return None
    scored = [r for r in recs if r.search.get("ranks")]
    lists = {name: metrics(r.search["ranks"][name] for r in scored) for name in LISTS}
    by_group: dict[str, list[Any]] = defaultdict(list)
    for r in scored:
        by_group[r.group or "(none)"].append(r)
    groups = {g: metrics(x.search["ranks"]["returned"] for x in rs) for g, rs in sorted(by_group.items())}
    abstain = [r for r in recs if r.search.get("abstain")]
    found = [r.search["best_score"] for r in scored
             if r.search["ranks"]["returned"]["first"] is not None and r.search.get("best_score") is not None]
    absent = [r.search["best_score"] for r in abstain if r.search.get("best_score") is not None]
    unplaced = [{"qid": r.qid, "why": r.search.get("note") or "no evidence quote or page to follow"}
                for r in recs if not r.search.get("abstain") and not r.search.get("ranks")]
    not_parsed = [r.qid for r in scored if r.search.get("parsed") is False]
    misses = [{"qid": r.qid, "question": r.question, "group": r.group,
               "ranks": {name: r.search["ranks"][name]["first"] for name in LISTS}}
              for r in scored if r.search["ranks"]["returned"]["first"] is None]
    lift = None
    if lists["reranked"].get("n") and lists["fused"].get("n"):
        lift = {m: lists["reranked"][m] - lists["fused"][m] for m in ("hit@1", "hit@5", "mrr", f"ndcg@{NDCG_K}")}
    return {"version": METRICS_VERSION, "questions": len(recs), "scored": len(scored), "abstain": len(abstain),
            "unplaced": unplaced, "not_parsed": not_parsed, "lists": lists, "labels": LIST_LABELS,
            "order": list(LISTS), "by_group": groups, "misses": misses, "rerank_lift": lift,
            "sweep": threshold_sweep(found, absent) if absent and found else None,
            "best_score": {"answerable_median": statistics.median(found) if found else None,
                           "absent_median": statistics.median(absent) if absent else None}}


# ------------------------------------------------------------------------------------------------ two search runs
COMPARE_METRICS = ("hit@1", "hit@3", "hit@5", "hit@10", "mrr", f"ndcg@{NDCG_K}", "recall@5", "not_found")


def _sign_p(better: int, worse: int) -> float:
    """Two-sided exact sign test: how likely a split at least this lopsided is when nothing really changed."""
    n = better + worse
    if n == 0:
        return 1.0
    k = min(better, worse)
    tail: float = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def compare_search(before: Iterable[Any], after: Iterable[Any]) -> dict[str, Any] | None:
    """Two search-only runs over the questions both placed (first repeat of each): every metric of the list given to
    the assistant before -> after, each question whose rank of the first right passage moved, the rerank tokens,
    and a verdict from the questions that moved (a sign test), never from time or chat-model tokens, which a
    search-only run does not use. None unless both runs are search-only."""
    ra = {r.qid: r for r in before if getattr(r, "search", None) and r.repeat == 1}
    rb = {r.qid: r for r in after if getattr(r, "search", None) and r.repeat == 1}
    if not ra or not rb:
        return None
    both = sorted(q for q in set(ra) & set(rb) if ra[q].search.get("ranks") and rb[q].search.get("ranks"))
    lists: dict[str, dict[str, Any]] = {}
    for name in LISTS:
        ma = metrics(ra[q].search["ranks"][name] for q in both)
        mb = metrics(rb[q].search["ranks"][name] for q in both)
        lists[name] = {m: [ma.get(m), mb.get(m)] for m in COMPARE_METRICS}

    def first(r: Any) -> int | None:
        f = r.search["ranks"]["returned"]["first"]
        return None if f is None else int(f)

    moved, better, worse = [], 0, 0
    for q in both:
        fa, fb = first(ra[q]), first(rb[q])
        if fa == fb:
            continue
        up = fb is not None and (fa is None or fb < fa)
        better, worse = better + up, worse + (not up)
        moved.append({"qid": q, "question": rb[q].question, "group": rb[q].group, "before": fa, "after": fb,
                      "better": up})
    p = _sign_p(better, worse)
    h1, mrr = lists["returned"]["hit@1"], lists["returned"]["mrr"]
    if not both:
        kind, why = "inconclusive", "The two runs have no placed questions in common."
    elif better == worse == 0:
        kind, why = "inconclusive", f"No question moved: the right passage ranked the same in all {len(both)}."
    elif p >= 0.05:
        kind = "inconclusive"
        why = (f"{better} question(s) ranked higher and {worse} lower out of {len(both)}: too few to tell a real "
               f"change from chance (sign test p = {p:.2f}).")
    else:
        kind = "keep" if better > worse else "reject"
        why = (f"{better} question(s) ranked higher and {worse} lower out of {len(both)} (sign test p = {p:.3f}); "
               f"ranked first {h1[0]:.0%} -> {h1[1]:.0%}, MRR {mrr[0]:.2f} -> {mrr[1]:.2f}.")
    tokens = [sum(r.rerank_tokens for r in rs.values()) for rs in (ra, rb)]
    return {"questions": len(both), "only_before": sorted(set(ra) - set(rb)), "only_after": sorted(set(rb) - set(ra)),
            "lists": lists, "order": list(LISTS), "labels": LIST_LABELS, "metrics": list(COMPARE_METRICS),
            "moved": moved, "better": better, "worse": worse, "p": p, "verdict": {"kind": kind, "why": why},
            "rerank_tokens": tokens}
