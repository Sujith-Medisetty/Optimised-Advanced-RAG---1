from __future__ import annotations

import json
import math

import httpx
import pytest

from rag import usage
from rag.embedding.hashing import HashingEmbedder
from rag.embedding.voyage import VoyageEmbedder
from rag.interfaces import EmbeddingError


def cos(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


# ------------------------------------------------------------------------------- hashing embedder
def test_hashing_embedder_is_deterministic_and_unit_length() -> None:
    e = HashingEmbedder(dimension=256)
    v1, v2 = e.embed_query("refund window for physical goods"), e.embed_query("refund window for physical goods")
    assert v1 == v2 and len(v1) == 256 == e.dimension
    assert math.sqrt(sum(x * x for x in v1)) == pytest.approx(1.0)


def test_hashing_embedder_similarity_tracks_shared_vocabulary() -> None:
    e = HashingEmbedder()
    q = e.embed_query("how long do customers have to request a refund")
    close = e.embed_documents(["Customers can request a refund within 45 days."])[0]
    far = e.embed_documents(["The team picnic is on Friday near the office plants."])[0]
    assert cos(q, close) > cos(q, far) + 0.1


def test_synonym_map_lets_tests_simulate_semantic_matches() -> None:
    plain = HashingEmbedder()
    smart = HashingEmbedder(synonyms={"return": "refund", "give": "grant"})
    doc = "Refunds are granted within forty five days."
    q = "can customers return items"
    assert cos(smart.embed_query(q), smart.embed_documents([doc])[0]) > cos(plain.embed_query(q), plain.embed_documents([doc])[0])


def test_embedder_version_changes_with_configuration() -> None:
    assert HashingEmbedder(dimension=64).version != HashingEmbedder(dimension=128).version
    assert HashingEmbedder().version != HashingEmbedder(synonyms={"a": "b"}).version


def test_empty_text_gives_a_zero_vector_not_a_crash() -> None:
    assert HashingEmbedder(dimension=16).embed_query("") == [0.0] * 16


# --------------------------------------------------------------------------- Voyage (mocked HTTP)
def voyage_client(dim: int = 4, shuffle: bool = False, status: int = 200, drop_one: bool = False,
                  log: list[httpx.Request] | None = None) -> httpx.Client:
    def handler(req: httpx.Request) -> httpx.Response:
        if log is not None:
            log.append(req)
        if status != 200:
            return httpx.Response(status, text="boom")
        body = json.loads(req.content)
        data = [{"index": i, "embedding": [float(i)] * dim} for i, _ in enumerate(body["input"])]
        if shuffle:
            data.reverse()
        if drop_one:
            data = data[:-1]
        return httpx.Response(200, json={"data": data, "usage": {"total_tokens": 7 * len(body["input"])}})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_voyage_request_shape_and_document_vs_query_input_type() -> None:
    log: list[httpx.Request] = []
    e = VoyageEmbedder("sk-test", "voyage-x", dimension=4, output_dimension=4, client=voyage_client(log=log),
                       sleep=lambda _: None)
    e.embed_documents(["a", "b"])
    e.embed_query("q")
    doc, query = (json.loads(r.content) for r in log)
    assert doc == {"input": ["a", "b"], "model": "voyage-x", "input_type": "document", "truncation": True,
                   "output_dimension": 4}
    assert query["input_type"] == "query" and query["input"] == ["q"]
    assert log[0].headers["Authorization"] == "Bearer sk-test" and str(log[0].url).endswith("/v1/embeddings")


def test_voyage_batches_large_inputs_and_keeps_order() -> None:
    log: list[httpx.Request] = []
    e = VoyageEmbedder("k", "m", dimension=4, batch_size=64, client=voyage_client(log=log), sleep=lambda _: None)
    with usage.collecting() as used:
        out = e.embed_documents([f"t{i}" for i in range(130)])
    assert len(out) == 130 and len(log) == 3  # 64 + 64 + 2
    assert [len(json.loads(r.content)["input"]) for r in log] == [64, 64, 2]
    assert used["embed_tokens"] == 7 * 130


def test_voyage_reorders_responses_by_index() -> None:
    e = VoyageEmbedder("k", "m", dimension=4, client=voyage_client(shuffle=True), sleep=lambda _: None)
    out = e.embed_documents(["a", "b", "c"])
    assert [v[0] for v in out] == [0.0, 1.0, 2.0]


def test_voyage_errors_are_explicit() -> None:
    with pytest.raises(EmbeddingError, match="HTTP 401"):
        VoyageEmbedder("k", "m", dimension=4, client=voyage_client(status=401), sleep=lambda _: None).embed_query("x")
    with pytest.raises(EmbeddingError, match="1 vectors for 2 inputs"):
        VoyageEmbedder("k", "m", dimension=4, client=voyage_client(drop_one=True), sleep=lambda _: None
                       ).embed_documents(["a", "b"])
    with pytest.raises(EmbeddingError, match="4-dim vectors but 8"):
        VoyageEmbedder("k", "m", dimension=8, client=voyage_client(dim=4), sleep=lambda _: None).embed_query("x")


def test_voyage_retries_transient_failures() -> None:
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503)
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 2.0]}]})

    e = VoyageEmbedder("k", "m", dimension=2, client=httpx.Client(transport=httpx.MockTransport(handler)),
                       sleep=lambda _: None)
    assert e.embed_query("x") == [1.0, 2.0] and calls["n"] == 3


def test_voyage_discovers_dimension_with_one_probe_when_not_configured() -> None:
    log: list[httpx.Request] = []
    e = VoyageEmbedder("k", "m", client=voyage_client(dim=6, log=log), sleep=lambda _: None)
    assert e.dimension == 6 and e.dimension == 6 and len(log) == 1


def test_voyage_requires_key_and_model() -> None:
    with pytest.raises(ValueError):
        VoyageEmbedder("", "m")
    with pytest.raises(ValueError):
        VoyageEmbedder("k", "")


def test_output_dimension_is_part_of_the_version() -> None:
    a = VoyageEmbedder("k", "m", dimension=4, output_dimension=256, client=voyage_client())
    b = VoyageEmbedder("k", "m", dimension=4, output_dimension=512, client=voyage_client())
    assert a.version != b.version


# ------------------------------------------------------- Voyage's low limits without a payment method (HTTP 429)
FREE_TIER = ('{"detail":"You have not yet added your payment method in the billing page and will have reduced '
             'rate limits of 3 RPM and 10K TPM. To unlock our standard rate limits, please add a payment method"}')


class FreeTierVoyage:
    """A fake Voyage that enforces 3 requests and 10K tokens per (simulated) minute, like an unpaid account."""

    def __init__(self) -> None:
        self.now = 0.0
        self.calls: list[tuple[float, int]] = []  # (time, tokens)

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    def handler(self, req: httpx.Request) -> httpx.Response:
        texts = json.loads(req.content)["input"]
        tokens = sum(max(1, len(t) // 4) for t in texts)
        recent = [(t, n) for t, n in self.calls if self.now - t < 60]
        if len(recent) >= 3 or sum(n for _, n in recent) + tokens > 10_000:
            return httpx.Response(429, text=FREE_TIER)
        self.calls.append((self.now, tokens))
        return httpx.Response(200, json={"data": [{"index": i, "embedding": [1.0, 2.0]} for i in range(len(texts))],
                                         "usage": {"total_tokens": tokens}})


def test_voyage_adapts_to_3_rpm_and_10k_tpm_and_finishes_instead_of_failing() -> None:
    fake = FreeTierVoyage()
    e = VoyageEmbedder("k", "m", dimension=2, batch_size=64, client=httpx.Client(transport=httpx.MockTransport(fake.handler)),
                       sleep=fake.sleep)
    texts = ["word " * 400] * 40  # about 16,000 tokens in one go: far over the unpaid limit
    vectors = e.embed_documents(texts)
    assert len(vectors) == 40
    assert e.preferred_batch < 64  # it learned to ask for smaller rounds
    assert fake.now > 60  # and it spread the work over minutes instead of hammering the limit


def test_voyage_gives_up_politely_when_the_limit_never_lifts() -> None:
    e = VoyageEmbedder("k", "m", dimension=2, client=httpx.Client(transport=httpx.MockTransport(
        lambda _r: httpx.Response(429, text=FREE_TIER))), sleep=lambda _: None)
    with pytest.raises(EmbeddingError, match="payment method"):
        e.embed_documents(["x"] * 5)
    with pytest.raises(EmbeddingError, match="3 requests and 10K tokens"):
        e.embed_query("x")  # a person is waiting: it stops sooner, with the same plain explanation


def test_the_writer_follows_the_embedders_preferred_round_size() -> None:
    from rag.embedding.ratelimit import RateLimitedEmbedder

    class Small:
        model, version, dimension, preferred_batch = "m", "v", 2, 3

        def __init__(self) -> None:
            self.sizes: list[int] = []

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            self.sizes.append(len(texts))
            return [[0.0, 1.0] for _ in texts]

    inner = Small()
    wrapped = RateLimitedEmbedder(inner, 6000, sleep=lambda _: None)  # type: ignore[arg-type]
    assert wrapped.preferred_batch == 3


def test_voyage_forgets_free_tier_limits_once_the_account_is_upgraded(monkeypatch: pytest.MonkeyPatch) -> None:
    """A payment method added while the server runs must speed things up without a restart."""
    import rag.embedding.voyage as v

    fake = FreeTierVoyage()
    e = VoyageEmbedder("k", "m", dimension=2, client=httpx.Client(transport=httpx.MockTransport(fake.handler)),
                       sleep=fake.sleep)
    e.embed_documents(["word " * 400] * 40)  # taught the free limits
    assert e._min_interval > 20 and e.preferred_batch < 32

    clock = {"t": 1_000_000.0}  # two quiet minutes pass, and the account now has a payment method
    monkeypatch.setattr(v.time, "monotonic", lambda: clock["t"])
    e._learned_at = clock["t"] - v.LIMITS_FORGOTTEN_AFTER - 1
    fake.handler = lambda req: httpx.Response(200, json={"data": [{"index": i, "embedding": [1.0, 2.0]} for i in range(
        len(json.loads(req.content)["input"]))], "usage": {"total_tokens": 1}})  # type: ignore[method-assign]
    e._client = httpx.Client(transport=httpx.MockTransport(fake.handler))
    before = fake.now
    assert e.preferred_batch == 32 and e._min_interval == 0.0
    e.embed_documents(["word " * 400] * 40)
    assert fake.now == before  # no waiting at all
