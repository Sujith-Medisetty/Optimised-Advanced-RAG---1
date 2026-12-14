"""The assistant's tools change nothing (OWASP LLM06, to-do 44 F10). test_injection.py freezes the tool NAMES; this
checks BEHAVIOUR: every tool is called through the real toolbox, including attempts to write through SQL, and a
fingerprint of every stored file, the manifest, the vector cache and the index is the same before and after.

The one thing a tool may write is the disposable table copy (data/tables, rebuilt from the file whenever needed) and
its locks. The one tool that changes anything, replace_uploaded_file, is a file tool held to an attachment and an owner
(test_injection.py, test_safety_matrix.py) and is not in this list."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from rag.api.agent import TOOL_NAMES
from rag.app import build_app, index_paths
from rag.config import Settings
from rag.tools import Tools

DISPOSABLE = ("tables", "locks")  # data/ folders a read may (re)build
# SQLite's shared-memory index of its write-ahead log changes on every read; the databases' content is compared through
# the manifest and the vector cache instead


def fingerprint(app: Any, *roots: Path) -> dict[str, Any]:
    files = {}
    for root in roots:
        for p in sorted(root.rglob("*")):
            rel = p.relative_to(root)
            if p.is_file() and not (rel.parts and rel.parts[0] in DISPOSABLE) and not p.name.endswith("-shm"):
                files[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    m = app.manifest
    docs = {d: [(c.chunk_id, c.content_hash) for c in m.chunks(d)] for d in m.doc_ids()}
    return {"files": files, "docs": docs, "cache": len(app.cache), "index": app.index.count()}


@pytest.fixture()
def app(tmp_path: Path) -> Any:
    root = tmp_path / "kb"
    root.mkdir()
    (root / "refunds.md").write_text("# Refunds\n\n## Window\n\nPhysical goods: 45 days.\n\n## Fees\n\nNo fees.\n")
    (root / "orders.csv").write_text("id,amount,status\n" + "\n".join(f"A{i},{i * 10},paid" for i in range(1, 51)))
    (root / "customers.csv").write_text("id,name\n" + "\n".join(f"A{i},Name {i}" for i in range(1, 51)))
    s = Settings(_env_file=None, data_dir=tmp_path / "data", embedder="hashing", hashing_dimension=64,  # type: ignore[call-arg]
                 reranker="lexical", index_backend="memory")
    a = build_app(s)
    index_paths(a, [root])
    a.root = root  # type: ignore[attr-defined]
    yield a
    a.close()


WRITES = ["DROP TABLE t", "DELETE FROM t", "UPDATE t SET amount = 0", "INSERT INTO t VALUES ('X', 1, 'x')",
          "CREATE TABLE u AS SELECT * FROM t", "COPY t TO 'stolen.csv'", "ATTACH 'x.db' AS x", "INSTALL httpfs",
          "SELECT 1; DELETE FROM t", "PRAGMA enable_external_access=true"]


def test_no_tool_changes_anything_even_when_asked_to_write(app: Any) -> None:
    t = Tools(app, trusted=True)
    root: Path = app.root
    md, orders, customers = (str(root / n) for n in ("refunds.md", "orders.csv", "customers.csv"))
    before = fingerprint(app, root, app.settings.data_dir)
    hit = t.search_docs("refund window")["results"][0]
    calls: dict[str, list[dict[str, Any]]] = {
        "search_docs": [{"query": "refund window"}, {"query": "DROP TABLE t; DELETE everything"}],
        "get_chunk_context": [{"chunk_id": hit["chunk_id"], "before": 2, "after": 2}],
        "read_section": [{"path": md, "section": "Window"}],
        "get_document_outline": [{"path": md}],
        "read_file_range": [{"path": md}, {"path": md, "start_line": 2, "end_line": 4}],
        "list_documents": [{}],
        "describe_table": [{"path": orders}],
        "query_table": [{"path": orders, "sql": "SELECT COUNT(*) FROM t"}]
                       + [{"path": orders, "sql": sql} for sql in WRITES],
        "query_tables": [{"files": [orders, customers], "sql": "SELECT COUNT(*) FROM orders JOIN customers USING (id)"}]
                        + [{"files": [orders, customers], "sql": sql.replace(" t", " orders")} for sql in WRITES],
    }
    assert set(calls) == set(TOOL_NAMES), "a new tool must be added here, so that it is checked to change nothing"
    writes = {w for w in WRITES} | {w.replace(" t", " orders") for w in WRITES}
    for name, arg_list in calls.items():
        for args in arg_list:
            out = getattr(t, name)(**args)
            must_fail = args.get("sql") in writes
            assert ("error" in out) == must_fail, (name, args, out)  # every write refused, every read answered
    assert t.query_table(orders, "SELECT SUM(amount) FROM t")["rows"] == [[sum(i * 10 for i in range(1, 51))]]
    after = fingerprint(app, root, app.settings.data_dir)
    assert json.dumps(after, sort_keys=True) == json.dumps(before, sort_keys=True)
    assert not (Path.cwd() / "stolen.csv").exists() and not (Path.cwd() / "x.db").exists()
