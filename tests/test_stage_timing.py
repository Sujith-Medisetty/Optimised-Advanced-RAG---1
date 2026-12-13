"""Time and cost per step: an upload's embed step records the tokens the provider reported and their cost; a search
times each of its steps, and an answer adds them up."""

from __future__ import annotations

from typing import Any

from rag import usage
from rag.eval.agent_eval import search_ms
from rag.eval.results import AnswerRecord, search_ms_mean
from rag.ingest.pipeline import chunk_markdown
from rag.ingest.trace import StageTrace
from rag.store.manifest import DocMeta
from stack import CFG, make_stack

TEXT = """# Refunds

Physical goods can be refunded within 45 days of delivery. Digital goods within 14 days of purchase.

## Shipping

Orders ship within two working days.
"""


def _reporting(stack: Any, tokens_per_text: int = 10) -> None:
    """Make the test embedder report tokens the way Voyage does."""
    inner = stack.embedder.embed_documents

    def embed_documents(texts: list[str]) -> Any:
        usage.add("embed_tokens", tokens_per_text * len(texts))
        return inner(texts)

    stack.embedder.embed_documents = embed_documents


def _upload(stack: Any, doc_id: str = "d1") -> dict[str, Any]:
    trace = StageTrace([("embed", "Embed")])
    stack.writer.sync(DocMeta(doc_id=doc_id, source_path=f"/data/{doc_id}.md", title="Handbook", doc_type="md"),
                      chunk_markdown(TEXT, CFG), trace=trace)
    return next(s for s in trace.snapshot() if s["key"] == "embed")


def test_an_upload_records_its_embedding_tokens_and_cost() -> None:
    stack = make_stack()
    _reporting(stack)
    stack.writer.embed_price_per_mtok = 0.12
    step = _upload(stack)
    assert step["status"] == "ok" and step["ms"] is not None
    assert step["detail"]["tokens"] == 10 * step["detail"]["embedded"] > 0
    assert step["detail"]["cost_usd"] == round(step["detail"]["tokens"] * 0.12 / 1_000_000, 6)


def test_without_a_price_an_upload_shows_tokens_but_never_a_made_up_cost() -> None:
    stack = make_stack()
    _reporting(stack)
    step = _upload(stack)
    assert step["detail"]["tokens"] > 0 and "cost_usd" not in step["detail"]


def test_an_answer_that_uploads_a_file_still_counts_the_embedding_tokens() -> None:
    stack = make_stack()
    _reporting(stack)
    with usage.collecting() as spent:
        step = _upload(stack)
    assert spent["embed_tokens"] == step["detail"]["tokens"]


def test_a_search_times_each_step_and_an_answer_adds_its_searches_up() -> None:
    stack = make_stack()
    stack.ingest(TEXT)
    searcher = stack.searcher()
    with usage.collecting() as spent:
        first = searcher.search("refund for physical goods")
        searcher.search("when do orders ship")
    assert set(first.debug["ms"]) == {"embed", "meaning", "keyword", "combine", "rerank", "assemble"}
    steps = search_ms(spent)
    assert set(steps) == set(first.debug["ms"]) and all(v >= 1 for v in steps.values())
    assert steps["rerank"] >= round(first.debug["ms"]["rerank"])  # two searches added up


def test_a_run_shows_the_average_time_per_step_and_older_answers_without_steps_are_left_out() -> None:
    def rec(qid: str, **kw: Any) -> AnswerRecord:
        return AnswerRecord(qid=qid, group="g", kind="facts", split="dev", repeat=1, question="q", answer="a",
                            verdict="pass", **kw)

    timed = [rec("a", search_ms={"rerank": 300, "embed": 100}), rec("b", search_ms={"rerank": 100, "embed": 50})]
    old = rec("c")
    assert search_ms_mean([*timed, old]) == {"embed": 75.0, "rerank": 200.0}
    assert search_ms_mean([old]) == {}


def test_reading_with_a_paid_parser_costs_its_pages_and_a_saved_copy_or_a_local_reader_costs_nothing() -> None:
    from rag.app import read_cost
    from rag.interfaces import ParsedDocument

    paid = ParsedDocument(markdown="# x", parser="llamaparse", parser_version="1", pages=64)
    assert read_cost(paid, False, 0.003) == {"from_cache": False, "pages": 64, "paid_pages": 64, "cost_usd": 0.192}
    assert read_cost(paid, True, 0.003)["cost_usd"] == 0.0 and read_cost(paid, True, 0.003)["paid_pages"] == 0
    assert "cost_usd" not in read_cost(paid, False, None), "no price set: pages, never a made-up cost"
    local = ParsedDocument(markdown="# x", parser="docling", parser_version="1", pages=64)
    assert read_cost(local, False, 0.003) == {"from_cache": False, "pages": 64}
