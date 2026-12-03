from __future__ import annotations

import json

import httpx
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from helpers import scale
from rag.index.base import Hit
from rag.search.fusion import rrf
from rag.search.rerank import CohereReranker, LexicalReranker, RerankError, VoyageReranker


# ------------------------------------------------------------------------------------ lexical
def test_lexical_reranker_prefers_the_passage_that_answers_the_question() -> None:
    cands = [
        "The team picnic is on Friday near the office plants.",
        "Physical goods can be refunded within 45 days of delivery.",
        "Refunds are paid to the original payment method.",
    ]
    ranked = LexicalReranker().rerank("refund window for physical goods", cands, 3)
    assert [i for i, _ in ranked][0] == 1 and ranked[0][1] > ranked[1][1] > ranked[2][1] >= 0


def test_lexical_reranker_rewards_exact_phrases() -> None:
    cands = ["payment failed and was retried", "retried payment attempts failed twice"]
    ranked = LexicalReranker().rerank("failed payment retried", cands, 2)
    assert ranked[0][0] == 0  # contains the phrase "failed payment"? covers more bigram overlap


def test_lexical_reranker_top_n_and_empty_inputs() -> None:
    r = LexicalReranker()
    assert len(r.rerank("refund", ["refund a", "refund b", "refund c"], 2)) == 2
    assert r.rerank("refund", [], 5) == []
    assert all(score == 0 for _, score in r.rerank("", ["abc", "def"], 5))


def test_lexical_reranker_is_deterministic_and_breaks_ties_by_position() -> None:
    cands = ["same words here", "same words here", "same words here"]
    ranked = LexicalReranker().rerank("same words", cands, 3)
    assert [i for i, _ in ranked] == [0, 1, 2]
    assert len({score for _, score in ranked}) == 1  # identical text, identical score
    assert ranked == LexicalReranker().rerank("same words", cands, 3)


# ------------------------------------------------------------------------- managed (mocked HTTP)
def rerank_client(items_key: str, scores: list[float], status: int = 200,
                  log: list[httpx.Request] | None = None, bad_index: bool = False) -> httpx.Client:
    def handler(req: httpx.Request) -> httpx.Response:
        if log is not None:
            log.append(req)
        if status != 200:
            return httpx.Response(status, text="nope")
        items = [{"index": (99 if bad_index else i), "relevance_score": s} for i, s in enumerate(scores)]
        return httpx.Response(200, json={items_key: items})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_voyage_reranker_request_and_ordering() -> None:
    log: list[httpx.Request] = []
    r = VoyageReranker("key", "rerank-x", client=rerank_client("data", [0.2, 0.9, 0.5], log=log), sleep=lambda _: None)
    assert r.rerank("q", ["a", "b", "c"], 2) == [(1, 0.9), (2, 0.5), (0, 0.2)]
    body = json.loads(log[0].content)
    assert body == {"query": "q", "documents": ["a", "b", "c"], "model": "rerank-x", "top_k": 2, "truncation": True}
    assert log[0].headers["Authorization"] == "Bearer key" and str(log[0].url).endswith("/v1/rerank")


def test_cohere_reranker_request_and_ordering() -> None:
    log: list[httpx.Request] = []
    r = CohereReranker("key", "rerank-v3", client=rerank_client("results", [0.1, 0.7], log=log), sleep=lambda _: None)
    assert r.rerank("q", ["a", "b"], 5) == [(1, 0.7), (0, 0.1)]
    assert json.loads(log[0].content) == {"query": "q", "documents": ["a", "b"], "model": "rerank-v3", "top_n": 2}
    assert str(log[0].url) == "https://api.cohere.com/v2/rerank"


@pytest.mark.parametrize("cls,key", [(VoyageReranker, "data"), (CohereReranker, "results")])
def test_managed_rerankers_fail_loudly(cls, key) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(RerankError, match="HTTP 500"):
        cls("k", "m", client=rerank_client(key, [], status=500), sleep=lambda _: None).rerank("q", ["a"], 1)
    with pytest.raises(RerankError, match="out-of-range"):
        cls("k", "m", client=rerank_client(key, [0.5], bad_index=True), sleep=lambda _: None).rerank("q", ["a"], 1)
    assert cls("k", "m", client=rerank_client(key, []), sleep=lambda _: None).rerank("q", [], 3) == []
    with pytest.raises(ValueError):
        cls("", "m")


# -------------------------------------------------------------------------------------- fusion
def hit(cid: str, score: float = 0.0) -> Hit:
    return Hit(cid, "d", 0, cid, score, {})


def test_rrf_scores_match_the_formula() -> None:
    fused = rrf({"dense": [hit("a"), hit("b"), hit("c")], "sparse": [hit("b"), hit("d")]}, k=60)
    scores = {f.hit.chunk_id: f.score for f in fused}
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["d"] == pytest.approx(1 / 62)
    assert [f.hit.chunk_id for f in fused] == ["b", "a", "d", "c"]  # b is high in both lists


def test_rrf_reports_ranks_and_raw_scores_per_retriever() -> None:
    f = {x.hit.chunk_id: x for x in rrf({"dense": [hit("a", 0.9)], "sparse": [hit("x", 5.0), hit("a", 1.5)]})}
    assert f["a"].ranks == {"dense": 1, "sparse": 2} and f["a"].raw == {"dense": 0.9, "sparse": 1.5}
    assert f["x"].ranks == {"sparse": 1}


def test_rrf_weights_shift_the_balance() -> None:
    lists = {"dense": [hit("d1"), hit("d2")], "sparse": [hit("s1"), hit("s2")]}
    assert rrf(lists, weights={"dense": 1.0, "sparse": 3.0})[0].hit.chunk_id == "s1"
    assert rrf(lists, weights={"dense": 3.0, "sparse": 1.0})[0].hit.chunk_id == "d1"
    assert rrf(lists, weights={"dense": 1.0, "sparse": 0.0})[-1].hit.chunk_id in ("s1", "s2")


def test_rrf_ignores_repeats_inside_one_list_and_handles_empties() -> None:
    f = rrf({"dense": [hit("a"), hit("a"), hit("b")], "sparse": []})
    assert [x.hit.chunk_id for x in f] == ["a", "b"] and f[1].ranks["dense"] == 2
    assert rrf({}) == [] and rrf({"dense": []}) == []


def test_rrf_rejects_nonpositive_k() -> None:
    with pytest.raises(ValueError):
        rrf({"a": [hit("x")]}, k=0)


@settings(max_examples=scale(200), deadline=None)
@given(st.lists(st.sampled_from("abcdefgh"), max_size=8, unique=True), st.lists(st.sampled_from("abcdefgh"), max_size=8, unique=True))
def test_rrf_properties(a: list[str], b: list[str]) -> None:
    fused = rrf({"dense": [hit(x) for x in a], "sparse": [hit(x) for x in b]})
    ids = [f.hit.chunk_id for f in fused]
    assert set(ids) == set(a) | set(b) and len(ids) == len(set(ids))  # union, no duplicates
    assert all(f.score > 0 for f in fused)
    assert [f.score for f in fused] == sorted((f.score for f in fused), reverse=True)  # sorted best-first
    for x in set(a) & set(b):  # in both lists: never ranked below something in only one at a worse position
        ra, rb = a.index(x), b.index(x)
        for y in set(a) ^ set(b):
            ry = a.index(y) if y in a else b.index(y)
            if ra <= ry and rb <= ry:
                assert ids.index(x) < ids.index(y)
    assert ids == [f.hit.chunk_id for f in rrf({"dense": [hit(x) for x in a], "sparse": [hit(x) for x in b]})]
