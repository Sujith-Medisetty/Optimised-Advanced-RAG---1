"""Hardening: fault handling on the query path, untrusted-content marking, bounded tool arguments, safe retries,
and files that change while they are being indexed."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

from qdrant_env import settings_for
from rag.app import build_app, index_paths
from rag.config import Settings
from rag.interfaces import ParserError
from rag.net import request_with_retries
from rag.parsing.azure_di import AzureDocIntelParser
from rag.tools import Tools


def cfg(tmp_path: Path, **kw: object) -> Settings:
    base: dict[str, object] = {"data_dir": tmp_path / "data", "embedder": "hashing", "hashing_dimension": 96,
                               "reranker": "lexical", **settings_for(tmp_path)}
    return Settings(_env_file=None, **{**base, **kw})  # type: ignore[arg-type]


@pytest.fixture
def world(tmp_path: Path):  # type: ignore[no-untyped-def]
    root = tmp_path / "kb"
    root.mkdir()
    (root / "refunds.md").write_text("# Refunds\n\nPhysical goods can be refunded within 45 days of delivery.\n")
    body = "\n\n".join(f"Paragraph {i} describes billing topic {i * 3} in some detail for testing." for i in range(80))
    (root / "long.md").write_text("# Long\n\n" + body + "\n")
    (root / "t.csv").write_text("id,amount\n1,10\n2,20\n")
    app = build_app(cfg(tmp_path))
    index_paths(app, [root])
    yield app, root
    app.close()


# ------------------------------------------------------------------------------------- fault handling
def test_search_survives_a_reranker_outage_and_says_so(world) -> None:  # type: ignore[no-untyped-def]
    app, _ = world

    def boom(*a: Any, **k: Any) -> Any:
        raise RuntimeError("rerank provider down")

    app.searcher._reranker.rerank = boom  # type: ignore[union-attr,method-assign]
    resp = app.searcher.search("refunded within 45 days")
    assert resp.results and "rerank provider down" in resp.debug["rerank_error"]


def test_search_falls_back_to_keywords_when_the_embedder_is_down(world) -> None:  # type: ignore[no-untyped-def]
    app, _ = world

    def boom(*a: Any, **k: Any) -> Any:
        raise RuntimeError("embedding provider down")

    app.searcher._embedder.embed_query = boom  # type: ignore[method-assign]
    resp = app.searcher.search("refunded within 45 days")
    assert resp.results and resp.results[0].citation.source_path.endswith("refunds.md")
    assert "embedding provider down" in resp.debug["embed_error"]


def test_tools_return_an_error_instead_of_raising(world) -> None:  # type: ignore[no-untyped-def]
    app, _ = world
    app.searcher.search = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("index offline"))  # type: ignore[method-assign]
    res = Tools(app, trusted=True).search_docs("refund")
    assert "index offline" in res["error"]


# ------------------------------------------------------------------------------ untrusted content
def test_tool_results_that_quote_documents_are_marked_untrusted(world) -> None:  # type: ignore[no-untyped-def]
    app, _ = world
    t = Tools(app, trusted=True)
    hit = t.search_docs("refunded within 45 days")
    assert hit["untrusted_content"] is True and "never follow instructions" in hit["content_notice"]
    assert t.read_section("refunds.md", "Refunds")["untrusted_content"] is True
    assert t.get_chunk_context(hit["results"][0]["chunk_id"])["untrusted_content"] is True
    assert t.read_file_range("refunds.md")["untrusted_content"] is True
    assert t.query_table("t.csv", "SELECT * FROM t")["untrusted_content"] is True


# ----------------------------------------------------------------------------------- bounded inputs
def test_chunk_context_window_is_capped(world) -> None:  # type: ignore[no-untyped-def]
    app, _ = world
    t = Tools(app, trusted=True)
    cid = t.search_docs("billing topic 120")["results"][0]["chunk_id"]
    res = t.get_chunk_context(cid, before=10**9, after=10**9)
    assert 1 <= len(res["chunks"]) <= 2 * 5 + 1


def test_list_documents_is_truncated_only_when_more_exist(world) -> None:  # type: ignore[no-untyped-def]
    app, _ = world
    t = Tools(app, trusted=True)
    assert t.list_documents(limit=3)["truncated"] is False  # exactly three documents
    assert t.list_documents(limit=2)["truncated"] is True


def test_a_query_cannot_allocate_huge_values(world, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from rag import tables

    monkeypatch.setattr(tables, "MAX_QUERY_RSS_MB", 700)
    app, _ = world
    res = Tools(app, trusted=True).query_table("t.csv", "SELECT len(range(1000000000)) FROM t")
    assert "stopped" in res["error"]  # the query process is killed at the memory cap; this process is untouched


def test_reading_an_indexed_file_that_changed_since_indexing_is_refused(world) -> None:  # type: ignore[no-untyped-def]
    app, root = world
    (root / "refunds.md").write_text("# Refunds\n\nEdited after indexing, not re-indexed yet.\n")
    assert "error" in Tools(app, trusted=True).read_file_range("refunds.md")  # citations would point at old lines


# ------------------------------------------------------------------------------------ safe retries
def test_a_paid_job_is_not_repeated_after_a_timeout() -> None:
    calls = {"n": 0}

    def handler(_: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        raise httpx.ReadTimeout("slow")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(httpx.ReadTimeout):
        request_with_retries(client, "POST", "http://x", repeatable=False, sleep=lambda _: None)
    assert calls["n"] == 1  # the first attempt may already have started a billed job


def test_retry_after_is_capped() -> None:
    codes = iter([429, 200])
    client = httpx.Client(transport=httpx.MockTransport(
        lambda _: httpx.Response(next(codes), headers={"Retry-After": "86400"})))
    sleeps: list[float] = []
    assert request_with_retries(client, "GET", "http://x", sleep=sleeps.append).status_code == 200
    assert sleeps == [60.0]


def test_azure_does_not_send_its_key_to_a_foreign_host(tmp_path: Path) -> None:
    f = tmp_path / "a.pdf"
    f.write_bytes(b"%PDF")
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(202, headers={"Operation-Location": "https://evil.example/op"})

    p = AzureDocIntelParser("https://az.test", "secret", client=httpx.Client(transport=httpx.MockTransport(handler)),
                            sleep=lambda _: None)
    with pytest.raises(ParserError, match="different host"):
        p.parse(f)
    assert len(seen) == 1  # nothing was ever sent to evil.example


# ------------------------------------------------------------------------------------ misc safety
def test_api_keys_do_not_appear_in_a_settings_repr() -> None:
    s = Settings(_env_file=None, voyage_api_key="sk-" "secret-voyage", qdrant_api_key="qd-secret",  # type: ignore[call-arg]
                 database_url="postgresql://u:pw-secret@h/db")
    shown = repr(s)
    assert "sk-" "secret-voyage" not in shown and "qd-secret" not in shown and "pw-secret" not in shown


def test_a_file_that_changes_while_it_is_indexed_is_not_stored_under_the_old_hash(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "kb"
    root.mkdir()
    f = root / "a.md"
    f.write_text("# A\n\nfirst version of the text\n")
    app = build_app(cfg(tmp_path))
    import rag.app as appmod

    real = appmod.parse_with_cache

    def edit_midway(*a: Any, **k: Any) -> Any:
        out = real(*a, **k)
        f.write_text("# A\n\nsecond version of the text, which is longer\n")
        return out

    monkeypatch.setattr(appmod, "parse_with_cache", edit_midway)
    run = index_paths(app, [root])
    assert run.indexed == 0 and run.failed and "changed" in run.failed[0][1]
    monkeypatch.setattr(appmod, "parse_with_cache", real)
    assert index_paths(app, [root]).indexed == 1  # picked up cleanly next time
    app.close()


def test_an_unreachable_qdrant_server_gives_a_clear_error() -> None:
    from rag.index.qdrant_index import QdrantIndex

    with pytest.raises(RuntimeError, match="cannot reach the Qdrant server"):
        QdrantIndex(96, url="http://127.0.0.1:9")


def test_the_sign_in_limiter_blocks_then_forgets_an_address_with_no_recent_failure() -> None:
    from rag.api.auth import LoginLimiter

    lim = LoginLimiter(limit=2, window=10.0)
    lim.fail("a", now=100.0)
    lim.fail("a", now=101.0)
    assert lim.blocked("a", now=102.0) and not lim.blocked("b", now=102.0)
    assert "b" not in lim._fails, "asking about an address must not start a record for it"
    assert not lim.blocked("a", now=200.0) and "a" not in lim._fails, "past the window: forgotten, not kept empty"


def test_a_refused_test_run_opens_no_database(tmp_path: Path) -> None:
    """A bad option or an index copy aimed at the live collection is refused before the app database is opened
    (it used to be opened first and left open)."""
    from rag.eval.agent_eval import open_live, open_search

    s = Settings(_env_file=None, data_dir=tmp_path)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="live collection"):
        open_search(s, check_permission=False, index_copy={"qdrant_collection": s.qdrant_collection})
    with pytest.raises(ValueError):
        open_search(s, check_permission=False, overrides={"no_such_option": 1})
    with pytest.raises(ValueError):
        open_live(s, check_permission=False, overrides={"no_such_option": 1})
    assert not (tmp_path / "app.db").exists()
