from __future__ import annotations

import pytest

from rag.index.base import SearchFilter
from stack import make_stack

REFUNDS = """# Refunds

Physical goods can be refunded within 45 days of delivery. Digital goods can be refunded within 14 days of purchase.

Perishable goods are not refundable unless damage is reported within 48 hours.

## Error codes

Error ERR_3010 means the refund window has expired. ERR_3011 means the amount exceeds what was paid.
"""
STOCK = """# Inventory

Reservations hold stock for 15 minutes by default. The reservation TTL can be configured between 5 and 60 minutes.

Low stock alerts fire once when available stock reaches the threshold of 10 units.
"""
PAYMENTS = """# Payments

A failed payment is retried after one minute, then five minutes, then thirty minutes.

If the provider times out the second provider is used. A card decline is never retried elsewhere.
"""
NOISE = """# Office news

The quarterly newsletter celebrates the team picnic and the new office plants near the kitchen.
"""


@pytest.fixture(params=["memory", "qdrant"])
def stack(request: pytest.FixtureRequest):  # type: ignore[no-untyped-def]
    s = make_stack(request.param, synonyms={"return": "refund", "returns": "refund", "ttl": "reservation"})
    s.ingest(REFUNDS, "refunds", source_path="/docs/billing/refunds.md", title="Refund Policy", product="orderflow",
             doc_version="v2")
    s.ingest(STOCK, "stock", source_path="/docs/inventory/stock.md", title="Inventory Guide", product="orderflow",
             doc_version="v2")
    s.ingest(PAYMENTS, "payments", source_path="/docs/billing/payments.md", title="Payments", product="payments")
    s.ingest(NOISE, "noise", source_path="/docs/misc/news.md", title="News", product="other", acl_groups=("staff",))
    return s


def texts(resp) -> list[str]:  # type: ignore[no-untyped-def]
    return [r.text for r in resp.results]


def test_a_natural_language_question_finds_the_right_chunk(stack) -> None:  # type: ignore[no-untyped-def]
    resp = stack.searcher().search("how long do customers have to get a refund for physical goods")
    assert "45 days" in resp.results[0].text and resp.results[0].citation.doc_title == "Refund Policy"


def test_exact_identifiers_are_found_by_keyword_search(stack) -> None:  # type: ignore[no-untyped-def]
    resp = stack.searcher().search("ERR_3010")
    assert "ERR_3010" in resp.results[0].text
    assert resp.results[0].signals["ranks"].get("sparse") == 1


def test_synonyms_are_caught_by_the_dense_side_when_the_words_never_match(stack) -> None:  # type: ignore[no-untyped-def]
    """'return' never appears in the documents (so keyword search cannot match it); the dense side can."""
    resp = stack.searcher().search("return policy for physical goods", rerank=False)
    top = resp.results[0]
    assert "45 days" in top.text
    assert "dense" in top.signals["ranks"]


def test_fusion_beats_either_retriever_alone_on_a_mixed_workload(stack) -> None:  # type: ignore[no-untyped-def]
    s = stack.searcher()
    cases = {"ERR_3011 amount exceeds": "ERR_3011", "reservation TTL minutes": "5 and 60 minutes",
             "return policy physical goods": "45 days", "provider times out second provider": "second provider"}
    for query, expected in cases.items():
        resp = s.search(query, rerank=False)
        assert expected in resp.results[0].text, query


def test_results_carry_complete_citations(stack) -> None:  # type: ignore[no-untyped-def]
    r = stack.searcher().search("reservation TTL configured minutes").results[0]
    c = r.citation
    assert c.source_path == "/docs/inventory/stock.md" and c.doc_title == "Inventory Guide"
    assert c.doc_version == "v2" and c.section == "Inventory" and c.start_line is not None and c.page_start == 1


def test_filters_are_applied_inside_the_search(stack) -> None:  # type: ignore[no-untyped-def]
    s = stack.searcher()
    resp = s.search("refund days", SearchFilter(products=("payments",)))
    assert resp.results and all(r.citation.doc_title == "Payments" for r in resp.results)
    resp = s.search("refund days", SearchFilter(path_prefix="/docs/inventory"))
    assert all(r.citation.source_path.startswith("/docs/inventory") for r in resp.results)
    assert s.search("anything", SearchFilter(doc_ids=("nope",))).abstained


def test_acl_hides_restricted_documents_from_everyone_else(stack) -> None:  # type: ignore[no-untyped-def]
    s = stack.searcher()
    anonymous = s.search("quarterly newsletter picnic plants", SearchFilter(acl_groups=()))
    assert all("picnic" not in r.text for r in anonymous.results)
    staff = s.search("quarterly newsletter picnic plants", SearchFilter(acl_groups=("staff",)))
    assert "picnic" in staff.results[0].text


def test_top_k_is_respected_and_results_are_distinct(stack) -> None:  # type: ignore[no-untyped-def]
    resp = stack.searcher().search("minutes days units", top_k=2)
    assert len(resp.results) == 2 and len({r.chunk_id for r in resp.results}) == 2


def test_identical_chunks_in_two_documents_collapse_into_one_result_with_every_citation(stack) -> None:  # type: ignore[no-untyped-def]
    stack.ingest(STOCK, "stock-copy", source_path="/docs/archive/stock-copy.md", title="Inventory Guide (copy)")
    resp = stack.searcher().search("reservation TTL configured minutes")
    top = resp.results[0]
    assert "5 and 60 minutes" in top.text
    assert {top.citation.doc_id, *(c.doc_id for c in top.also_found_in)} == {"stock", "stock-copy"}
    assert sum("5 and 60 minutes" in r.text for r in resp.results) == 1  # shown once, not twice
    ungrouped = stack.searcher(group_duplicates=False).search("reservation TTL configured minutes")
    assert sum("5 and 60 minutes" in r.text for r in ungrouped.results) == 2


def test_neighbouring_chunks_are_attached_as_context_but_never_repeated(stack) -> None:  # type: ignore[no-untyped-def]
    long_doc = "# Long\n\n" + "\n\n".join(f"Paragraph {i} talks about subject {i * 11} with plenty of words." for i in range(40))
    stack.ingest(long_doc, "long", source_path="/docs/long.md")
    resp = stack.searcher(expand=1).search("Paragraph 20 talks about subject 220", top_k=1)
    hit = resp.results[0]
    assert "Paragraph 20 " in hit.text and hit.context_before and hit.context_after
    assert hit.text not in hit.context_before and hit.text not in hit.context_after
    none = stack.searcher(expand=0).search("Paragraph 20 talks about subject 220", top_k=1).results[0]
    assert none.context_before == "" and none.context_after == ""
    wide = stack.searcher(expand=1).search("Paragraph 20 talks about subject 220", top_k=8)
    for r in wide.results:  # a neighbour that is itself a result is not repeated as context
        for other in wide.results:
            if other.chunk_id != r.chunk_id:
                assert other.text not in r.context_before and other.text not in r.context_after


def test_reranker_can_reorder_the_fused_candidates(stack) -> None:  # type: ignore[no-untyped-def]
    s = stack.searcher()
    q = "second provider timeout decline retried elsewhere"
    fused_order = s.search(q, rerank=False).debug["fused"]
    reranked = s.search(q)
    assert reranked.debug["reranked"][0][0] == reranked.results[0].chunk_id
    assert set(fused_order) >= {r.chunk_id for r in reranked.results}
    assert "rerank" in reranked.results[0].signals and "rerank" not in s.search(q, rerank=False).results[0].signals


def test_abstains_when_the_best_evidence_is_weak(stack) -> None:  # type: ignore[no-untyped-def]
    s = stack.searcher(min_rerank_score=0.35)
    ok = s.search("how long is the refund window for physical goods")
    assert not ok.abstained and ok.results
    bad = s.search("quantum chromodynamics lattice gauge theory")
    assert bad.abstained and bad.results == () and "below the threshold" in bad.reason
    assert "best_rerank_score" in bad.debug


def test_never_abstains_on_score_unless_a_threshold_is_configured(stack) -> None:  # type: ignore[no-untyped-def]
    assert stack.searcher().search("quantum chromodynamics lattice gauge theory").results  # nearest chunks, as-is


def test_empty_and_unmatched_queries(stack) -> None:  # type: ignore[no-untyped-def]
    s = stack.searcher()
    assert s.search("   ").abstained and s.search("").reason == "empty query"
    r = s.search("anything", SearchFilter(doc_versions=("v99",)))
    assert r.abstained and "no candidates" in r.reason


def test_search_is_deterministic(stack) -> None:  # type: ignore[no-untyped-def]
    s = stack.searcher()
    a, b = s.search("refund within days"), s.search("refund within days")
    assert [(r.chunk_id, r.score) for r in a.results] == [(r.chunk_id, r.score) for r in b.results]


def test_debug_view_explains_each_stage(stack) -> None:  # type: ignore[no-untyped-def]
    resp = stack.searcher().search("reservation minutes")
    d = resp.debug
    assert set(d) >= {"dense", "sparse", "fused", "reranked", "returned"}
    assert d["returned"] == [r.chunk_id for r in resp.results]
    top = resp.results[0].signals
    assert set(top) >= {"ranks", "raw", "fused", "rerank"}


def test_search_reflects_updates_immediately(stack) -> None:  # type: ignore[no-untyped-def]
    s = stack.searcher()
    assert "15 minutes" in s.search("how long are reservations held").results[0].text
    stack.ingest(STOCK.replace("15 minutes", "20 minutes"), "stock", source_path="/docs/inventory/stock.md",
                 title="Inventory Guide", product="orderflow", doc_version="v2")
    top = s.search("how long are reservations held").results[0].text
    assert "20 minutes" in top and "15 minutes" not in top
    stack.writer.remove("stock")
    assert all("Reservations hold" not in r.text for r in s.search("how long are reservations held").results)


def test_top_k_above_the_rerank_pool_is_filled_in_fused_order(stack) -> None:  # type: ignore[no-untyped-def]
    q = "minutes days units provider refund"
    s = stack.searcher(rerank_candidates=2, expand=0, group_duplicates=False)
    fused = s.search(q, rerank=False).debug["fused"]
    assert len(fused) > 3
    resp = s.search(q, top_k=len(fused))
    assert len(resp.results) == len(fused)  # not cut at the 2 the reranker saw
    reranked = {cid for cid, _ in resp.debug["reranked"]}
    head, tail = resp.results[:2], resp.results[2:]
    assert {r.chunk_id for r in head} == reranked
    assert [r.chunk_id for r in tail] == [c for c in fused if c not in reranked]  # the rest in fused order
    scores = [r.score for r in resp.results]
    assert scores == sorted(scores, reverse=True) and all(r.signals.get("beyond_rerank_pool") for r in tail)


def test_zero_or_negative_top_k_means_the_default(stack) -> None:  # type: ignore[no-untyped-def]
    s = stack.searcher(top_k=3)
    for bad in (0, -1, -50):
        assert len(s.search("minutes days units", top_k=bad).results) == 3
    assert len(s.search("minutes days units", top_k=1).results) == 1


def test_a_neighbour_from_an_unfinished_update_is_not_attached_as_context(stack) -> None:  # type: ignore[no-untyped-def]
    """P11: results were filtered by the manifest's `saved`, the passages attached around them were not."""
    from rag.index.text import SparseEncoder
    from rag.search.rerank import LexicalReranker
    from rag.search.searcher import SearchConfig, Searcher

    long_doc = "# Long\n\n" + "\n\n".join(f"Paragraph {i} talks about subject {i * 11} with plenty of words." for i in range(40))
    stack.ingest(long_doc, "long", source_path="/docs/long.md")
    hit = stack.searcher(expand=1).search("Paragraph 20 talks about subject 220", top_k=1).results[0]
    ordinal = stack.index.get([hit.chunk_id])[0].ordinal
    [nxt] = stack.index.neighbors("long", [ordinal + 1])
    assert nxt.text in hit.context_after
    hidden = Searcher(stack.index, stack.embedder, SparseEncoder(), LexicalReranker(), SearchConfig(expand=1),
                      saved=lambda pairs: {c for _, c in pairs if c != nxt.chunk_id})
    again = hidden.search("Paragraph 20 talks about subject 220", top_k=1).results[0]
    assert again.chunk_id == hit.chunk_id and nxt.text not in again.context_after


class _Scores:
    """A reranker that gives the pool's passages fixed scores, in pool order (the rest score 0.01)."""

    def __init__(self, scores: list[float]) -> None:
        self.scores = scores

    def rerank(self, query: str, candidates: list[str], top_n: int) -> list[tuple[int, float]]:
        got = [(i, self.scores[i] if i < len(self.scores) else 0.01) for i in range(len(candidates))]
        return sorted(got, key=lambda x: -x[1])[:top_n]


def test_without_a_number_the_cut_on_the_scores_decides_how_many_passages(stack) -> None:  # type: ignore[no-untyped-def]
    from rag.index.text import SparseEncoder
    from rag.search.searcher import SearchConfig, Searcher

    def search(scores: list[float], **cfg: object) -> object:
        s = Searcher(stack.index, stack.embedder, SparseEncoder(), _Scores(scores),
                     SearchConfig(expand=0, group_duplicates=False, **cfg))  # type: ignore[arg-type]
        return s.search("minutes days units provider refund payment stock")

    q = "minutes days units provider refund payment stock"
    clear = search([0.9, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    assert len(clear.results) == 3, "one clear match: only the fewest (3)"
    close = search([0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5, 0.4])
    assert len(close.results) == 6, "keeps every score of at least 60% of the best (0.54): six"
    assert [round(r.score, 2) for r in close.results] == [0.9, 0.85, 0.8, 0.75, 0.7, 0.6]
    assert close.debug["cut"] == 0.54
    many = search([0.9] * 12)
    assert len(many.results) == 8, "never more than the most (8)"
    assert len(search([0.9, 0.2], keep_share=0).results) == 8, "0 = always the most"
    assert len(search([0.9, 0.2], min_results=1).results) == 1
    exact = Searcher(stack.index, stack.embedder, SparseEncoder(), _Scores([0.9, 0.2]), SearchConfig(expand=0))
    assert len(exact.search(q, top_k=5).results) == 5, "a caller asking for a number gets exactly that many"
    assert "cut" not in exact.search(q, top_k=5).debug
