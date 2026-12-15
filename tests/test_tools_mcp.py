"""The agent toolbox and the MCP server, including a real stdio round trip with an MCP client."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from qdrant_env import require_server, settings_for
from rag.app import App, build_app, index_paths
from rag.config import Settings
from rag.mcp_server import build_server, groups_from_setting
from rag.tools import MAX_READ_LINES, Tools


def cfg(tmp_path: Path, **kw: object) -> Settings:
    base: dict[str, object] = {"data_dir": tmp_path / "data", "embedder": "hashing", "hashing_dimension": 128,
                               "reranker": "lexical", **settings_for(tmp_path),
                               "doc_meta_rules": {"*/hr/*": {"acl_groups": "hr", "product": "people"}}}
    return Settings(_env_file=None, **{**base, **kw})  # type: ignore[arg-type]


def _build_world(tmp_path: Path):  # type: ignore[no-untyped-def]
    root = tmp_path / "kb"
    (root / "hr").mkdir(parents=True)
    (root / "docs").mkdir()
    (root / "data").mkdir()
    (root / "docs" / "refunds.md").write_text(
        "# Refund Policy\n\nPhysical goods can be refunded within 45 days of delivery.\n\n## Exceptions\n\n"
        "Perishable goods are not refundable.\n")
    (root / "hr" / "salaries.md").write_text("# Salary bands\n\nThe confidential salary band for staff is 50000.\n")
    (root / "docs" / "payments.py").write_text(
        'def retry_payment(order):\n    """Retry a failed payment."""\n    return next_delay(order)\n\n\n'
        "def next_delay(order):\n    return 60\n\n\nclass Service:\n    def refund(self, order):\n"
        "        return retry_payment(order)\n")
    (root / "data" / "orders.csv").write_text("id,amount,status\n1,10,paid\n2,20,refunded\n3,30,paid\n")
    app = build_app(cfg(tmp_path))
    index_paths(app, [root])
    yield app, root
    app.close()


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    """One indexed app for the tests of this file that only read it (building it once saves an app per test)."""
    yield from _build_world(tmp_path_factory.mktemp("world"))


@pytest.fixture
def fresh_world(tmp_path: Path):  # type: ignore[no-untyped-def]
    """Its own app, for a test that changes the files or the index."""
    yield from _build_world(tmp_path)


def paths(res: dict[str, Any]) -> set[str]:
    return {Path(r["citation"]["source_path"]).name for r in res["results"]}


# ------------------------------------------------------------------------------------- search
def test_search_docs_never_returns_code_because_code_is_not_indexed(world) -> None:  # type: ignore[no-untyped-def]
    app, _ = world
    t = Tools(app, trusted=True)
    docs = t.search_docs("retry payment refund", top_k=10)
    assert docs["results"] and not any(p.endswith(".py") for p in paths(docs))
    assert not any(hasattr(t, n) for n in ("search_code", "grep_code", "glob_files", "read_code"))  # no code tools


def test_results_are_json_serialisable_and_carry_one_based_lines(world) -> None:  # type: ignore[no-untyped-def]
    app, _ = world
    res = Tools(app, trusted=True).search_docs("refunded within 45 days")
    json.dumps(res)
    c = res["results"][0]["citation"]
    assert c["start_line"] >= 1 and c["source_path"].endswith("refunds.md") and c["section"].startswith("Refund Policy")


def test_data_summaries_are_found_by_search_docs(world) -> None:  # type: ignore[no-untyped-def]
    app, _ = world
    res = Tools(app, trusted=True).search_docs("table with id amount status columns")
    assert any(p == "orders.csv" for p in paths(res))


def test_document_outline_and_listing(world) -> None:  # type: ignore[no-untyped-def]
    app, _ = world
    t = Tools(app, trusted=True)
    out = t.get_document_outline("docs/refunds.md")
    assert out["title"] == "Refund Policy" and [s["section"] for s in out["sections"]] == [
        "Refund Policy", "Refund Policy > Exceptions"]
    kinds = {d["kind"] for d in t.list_documents()["documents"]}
    assert kinds == {"doc", "data"}  # source code is never in the index
    assert {d["title"] for d in t.list_documents(source_kind="data")["documents"]} == {"orders.csv"}
    assert t.list_documents(limit=1)["truncated"] is True


def test_chunk_context_returns_neighbours(fresh_world) -> None:  # type: ignore[no-untyped-def]
    app, root = fresh_world
    (root / "docs" / "long.md").write_text("# Long\n\n" + "\n\n".join(
        f"Paragraph {i} talks about subject {i * 13} with plenty of words in it." for i in range(400)))
    index_paths(app, [root])
    hit = Tools(app, trusted=True).search_docs("Paragraph 200 talks about subject 2600", top_k=1)["results"][0]
    ctx = Tools(app, trusted=True).get_chunk_context(hit["chunk_id"], before=1, after=1)
    assert [c["is_target"] for c in ctx["chunks"]].count(True) == 1 and len(ctx["chunks"]) == 3
    assert [c["ordinal"] for c in ctx["chunks"]] == sorted(c["ordinal"] for c in ctx["chunks"])
    assert "error" in Tools(app, trusted=True).get_chunk_context("0" * 32)


# --------------------------------------------------------------------------------- file access
def test_read_file_range_only_reads_indexed_files_and_caps_the_window(fresh_world) -> None:  # type: ignore[no-untyped-def]
    app, root = fresh_world
    t = Tools(app, trusted=True)
    r = t.read_file_range("docs/refunds.md", 1, 3)
    assert r["start_line"] == 1 and r["end_line"] == 3 and "# Refund Policy" in r["text"] and r["total_lines"] > 5
    big = root / "docs" / "big.md"
    big.write_text("\n\n".join(f"Paragraph number {i} is here." for i in range(2000)))
    index_paths(app, [root])
    wide = t.read_file_range("docs/big.md", 1, 2000)
    assert wide["end_line"] - wide["start_line"] + 1 == MAX_READ_LINES
    for hostile in ("/etc/passwd", "../../../etc/passwd", str(root / "docs" / "nope.md"), "refunds.md/../../x"):
        assert "error" in t.read_file_range(hostile), hostile
    secret = root.parent / "outside.txt"
    secret.write_text("top secret")
    assert "error" in t.read_file_range(str(secret))  # exists on disk but was never indexed


def test_an_ambiguous_path_suffix_is_refused_not_guessed(fresh_world) -> None:  # type: ignore[no-untyped-def]
    app, root = fresh_world
    (root / "hr" / "notes.md").write_text("# Notes\n\nHR notes.\n")
    (root / "docs" / "sub").mkdir()
    (root / "docs" / "sub" / "notes.md").write_text("# Notes\n\nSub notes.\n")
    (root / "docs" / "notes.md").write_text("# Notes\n\nDocs notes.\n")
    index_paths(app, [root])
    assert "error" in Tools(app, trusted=True).read_file_range("notes.md")  # three files end with notes.md
    assert "text" in Tools(app, trusted=True).read_file_range("sub/notes.md")


def test_query_table_runs_sql_and_refuses_everything_else(world) -> None:  # type: ignore[no-untyped-def]
    app, _ = world
    t = Tools(app, trusted=True)
    r = t.query_table("data/orders.csv", "SELECT status, SUM(amount) FROM t GROUP BY status ORDER BY status")
    assert r["rows"] == [["paid", 40], ["refunded", 20]]
    assert "error" in t.query_table("data/orders.csv", "DROP TABLE t")
    assert "error" in t.query_table("data/orders.csv", "SELECT nope FROM t")
    assert "error" in t.query_table("docs/refunds.md", "SELECT 1")  # not a data file
    assert t.query_table("data/orders.csv", "SELECT COUNT(*) FROM t")["rows"] == [[3]]


# ------------------------------------------------------------------------------- permissions
def test_permissions_apply_to_every_tool(world) -> None:  # type: ignore[no-untyped-def]
    app, _ = world
    anon, member, trusted = Tools(app, ()), Tools(app, ("hr",)), Tools(app, trusted=True)
    q = "confidential salary band"
    assert all("salaries.md" not in p for p in paths(anon.search_docs(q)))
    assert "salaries.md" in paths(member.search_docs(q)) and "salaries.md" in paths(trusted.search_docs(q))
    assert "error" in anon.get_document_outline("hr/salaries.md") and "title" in member.get_document_outline("hr/salaries.md")
    assert "error" in anon.read_file_range("hr/salaries.md") and "text" in member.read_file_range("hr/salaries.md")
    assert "salaries.md" not in {Path(d["path"]).name for d in anon.list_documents()["documents"]}
    assert "salaries.md" in {Path(d["path"]).name for d in member.list_documents()["documents"]}
    chunk_id = member.search_docs(q)["results"][0]["chunk_id"]
    assert "error" in anon.get_chunk_context(chunk_id) and "chunks" in member.get_chunk_context(chunk_id)
    assert all("salaries" not in json.dumps(r) for r in anon.search_docs("salary", top_k=20)["results"])


def test_acl_setting_parsing() -> None:
    assert groups_from_setting(None) is None and groups_from_setting("") == ()  # None = not set: tools then deny by default
    assert groups_from_setting(" hr , admin ") == ("hr", "admin")


# ----------------------------------------------------------------------------------------- MCP
def test_mcp_server_exposes_every_tool_with_a_description(world) -> None:  # type: ignore[no-untyped-def]
    app, _ = world
    server = build_server(app, trusted=True)
    tools = asyncio.run(server.list_tools())
    names = {t.name for t in tools}
    assert names == {"search_docs", "get_document_outline", "read_section",
                     "list_documents", "get_chunk_context", "read_file_range", "describe_table", "query_table", "query_tables"}
    assert all(t.description for t in tools)


def test_mcp_tool_calls_return_the_same_data_as_the_python_api(world) -> None:  # type: ignore[no-untyped-def]
    app, _ = world
    server = build_server(app, groups=())
    res = asyncio.run(server.call_tool("search_docs", {"query": "refund physical goods days"}))
    data = json.loads(res.content[0].text)
    assert data["results"][0]["citation"]["source_path"].endswith("refunds.md")
    res = asyncio.run(server.call_tool("search_docs", {"query": "confidential salary band"}))
    assert "salaries.md" not in res.content[0].text  # the server honours the caller's (anonymous) groups


def test_a_real_mcp_client_can_use_the_server_over_stdio(tmp_path: Path) -> None:
    """Spawn `rag mcp` as a subprocess and talk to it with the official MCP client: the real protocol."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    root = tmp_path / "kb"
    root.mkdir()
    (root / "a.md").write_text("# Refunds\n\nPhysical goods can be refunded within 45 days of delivery.\n")
    (root / "p.py").write_text('def retry_payment(order):\n    """Retry."""\n    return 1\n')
    env = {**os.environ, "DATA_DIR": str(tmp_path / "data"), "EMBEDDER": "hashing", "HASHING_DIMENSION": "64",
           "RERANKER": "lexical", "INDEX_BACKEND": "qdrant", "QDRANT_URL": require_server(),
           "QDRANT_COLLECTION": str(settings_for(tmp_path)["qdrant_collection"]), "TOOL_ACL_GROUPS": "", "TOOL_TRUSTED": "false",
           "QDRANT_BIN": "", "QDRANT_CONFIG": "",  # a developer .env must not leak into the subprocess
           # pytest finds `rag` through `pythonpath = ["src"]`; a subprocess does not inherit that, so pass it on
           "PYTHONPATH": os.pathsep.join(filter(None, [str(Path(__file__).resolve().parents[1] / "src"),
                                                       os.environ.get("PYTHONPATH", "")]))}
    app = build_app(Settings(_env_file=None, data_dir=tmp_path / "data", embedder="hashing", hashing_dimension=64,
                             reranker="lexical", **settings_for(tmp_path)))
    index_paths(app, [root])
    app.close()

    async def run() -> tuple[list[str], dict[str, Any], dict[str, Any]]:
        params = StdioServerParameters(command=sys.executable, args=["-m", "rag.cli", "mcp"], env=env)
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            names = [t.name for t in (await session.list_tools()).tools]
            search = json.loads((await session.call_tool("search_docs", {"query": "refund days"})).content[0].text)
            bad = json.loads((await session.call_tool("read_file_range", {"path": "/etc/passwd"})).content[0].text)
            return names, search, bad

    names, search, bad = asyncio.run(run())
    assert "search_docs" in names and len(names) == 9 and "grep_code" not in names
    assert search["results"][0]["citation"]["source_path"].endswith("a.md")
    assert "error" in bad


def test_unknown_tool_name_is_reported_by_the_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from rag.cli import main

    for k, v in {"DATA_DIR": str(tmp_path / "data"), "EMBEDDER": "hashing", "HASHING_DIMENSION": "64",
                 "INDEX_BACKEND": "memory"}.items():
        monkeypatch.setenv(k, v)
    assert main(["tool", "does_not_exist"]) == 2
    assert main(["tool", "list_documents"]) == 0
    assert json.loads(capsys.readouterr().out)["documents"] == []


def test_the_tools_object_has_no_hidden_surface() -> None:
    public = {n for n in dir(Tools) if not n.startswith("_")} - {"last_search"}  # a read-only property, not a tool
    assert isinstance(Tools.last_search, property)
    assert public == {"search_docs", "get_document_outline", "read_section",
                     "list_documents", "get_chunk_context", "read_file_range", "describe_table", "query_table", "query_tables"}
    assert isinstance(App, type)


def test_chunk_context_leaves_out_a_neighbour_of_an_unfinished_update(  # type: ignore[no-untyped-def]
        fresh_world, monkeypatch: pytest.MonkeyPatch) -> None:
    """P11: search hides passages an update has written but not saved; reading around a hit did not."""
    app, root = fresh_world
    (root / "docs" / "long.md").write_text("# Long\n\n" + "\n\n".join(
        f"Paragraph {i} talks about subject {i * 13} with plenty of words in it." for i in range(400)))
    index_paths(app, [root])
    t = Tools(app, trusted=True)
    hit = t.search_docs("Paragraph 200 talks about subject 2600", top_k=1)["results"][0]
    full = t.get_chunk_context(hit["chunk_id"], before=1, after=1)["chunks"]
    after = next(c["chunk_id"] for c in full if c["ordinal"] > min(c["ordinal"] for c in full if c["is_target"]))
    real = app.manifest.saved
    monkeypatch.setattr(app.manifest, "saved", lambda pairs: real(pairs) - {after})
    got = t.get_chunk_context(hit["chunk_id"], before=1, after=1)["chunks"]
    assert after not in [c["chunk_id"] for c in got] and len(got) == 2


def test_mcp_callers_see_paths_and_numbers_as_the_assistant_does(tmp_path: Path,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """G12: the chat hides the uploads folder and masks card, ID and bank numbers; MCP and `rag tool` callers got
    absolute server paths and the full numbers."""
    import rag.mcp_server as mcp_mod

    uploads = (tmp_path / "uploads").resolve()  # indexed here: index_paths never reads the app's own data folder
    monkeypatch.setattr(mcp_mod, "uploads_root", lambda app: str(uploads) + "/")
    app = build_app(cfg(tmp_path))
    try:
        folder = uploads / "company" / "billing"
        folder.mkdir(parents=True)
        (folder / "cards.md").write_text("# Company card\n\nThe travel card number is 4111 1111 1111 1111 for flights.\n")
        index_paths(app, [folder])
        server = build_server(app, trusted=True)
        schema = next(t for t in asyncio.run(server.list_tools()) if t.name == "search_docs").input_schema
        assert "query" in schema["properties"] and "path_prefix" in schema["properties"]  # the tool's own arguments
        text = asyncio.run(server.call_tool("search_docs", {"query": "travel card number flights"})).content[0].text
        data = json.loads(text)
        assert data["results"][0]["citation"]["source_path"] == "company/billing/cards.md"
        assert str(uploads) not in text and "4111 1111 1111 1111" not in text
        assert "•••• 1111" in text and "never guess them" in data["masked"]
        # a folder filter given as shown still finds the file, and a path as shown still reads it
        kept = json.loads(asyncio.run(server.call_tool(
            "search_docs", {"query": "travel card", "path_prefix": "company/billing"})).content[0].text)
        assert kept["results"] and kept["results"][0]["citation"]["source_path"] == "company/billing/cards.md"
        outline = json.loads(asyncio.run(server.call_tool(
            "get_document_outline", {"path": "company/billing/cards.md"})).content[0].text)
        assert "error" not in outline, outline
    finally:
        app.close()
