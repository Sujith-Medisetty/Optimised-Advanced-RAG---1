"""CSV/Excel answers come from DuckDB over a disposable, secret-redacted cache of the file.

What must hold: exact answers; the file stays the source of truth (an edit is seen on the next query, deleting
the cache loses nothing); no credential ever reaches the SQL engine; the SQL cannot touch anything but the one
table; and a runaway query is stopped without hurting the caller.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from rag import tables

FAKE_KEY = "AKI" "AIOSFODNN7EXAMPLE"


@pytest.fixture
def orders(tmp_path: Path) -> Path:
    p = tmp_path / "orders.csv"
    rows = ["order_id,amount,status,zip,note"]
    for i in range(1, 1001):
        rows.append(f"{i},{i % 50}.5,{'paid' if i % 4 else 'refunded'},0{1000 + i},ok")
    p.write_text("\n".join(rows) + "\n")
    return p


def test_numbers_are_typed_and_codes_with_leading_zeros_stay_text(orders: Path, tmp_path: Path) -> None:
    d = tables.describe(orders, cache_dir=tmp_path / "c")
    types = {c["name"]: c["type"] for c in d["columns"]}  # type: ignore[attr-defined]
    assert types == {"order_id": "BIGINT", "amount": "DOUBLE", "status": "VARCHAR", "zip": "VARCHAR", "note": "VARCHAR"}
    assert d["rows"] == 1000 and len(d["sample"]) == tables.SAMPLE_ROWS  # type: ignore[arg-type]
    r = tables.query(orders, "SELECT zip FROM t WHERE order_id = 1", cache_dir=tmp_path / "c")
    assert r["rows"] == [["01001"]]


def test_aggregates_joins_windows_and_dates_work(orders: Path, tmp_path: Path) -> None:
    c = tmp_path / "c"
    r = tables.query(orders, "SELECT status, count(*) AS n, round(sum(amount), 1) AS total FROM t GROUP BY status "
                             "ORDER BY status", cache_dir=c)
    assert r["rows"] == [["paid", 750, r["rows"][0][2]], ["refunded", 250, r["rows"][1][2]]]  # type: ignore[index]
    w = tables.query(orders, "SELECT order_id, sum(amount) OVER (ORDER BY order_id) AS running FROM t "
                             "ORDER BY order_id LIMIT 2", cache_dir=c)
    assert [row[0] for row in w["rows"]] == [1, 2]  # type: ignore[attr-defined]
    assert tables.query(orders, "SELECT CAST('2026-03-05' AS DATE) + 1", cache_dir=c)["rows"] == [["2026-03-06"]]


def test_the_cache_follows_the_file_and_is_disposable(orders: Path, tmp_path: Path) -> None:
    c = tmp_path / "c"
    assert tables.query(orders, "SELECT count(*) FROM t", cache_dir=c)["rows"] == [[1000]]
    first = sorted(c.glob("*.duckdb"))
    assert len(first) == 1 and not list(c.glob("*.csv")) and not list(c.glob("*.building"))  # no temp leftovers
    orders.write_text(orders.read_text() + "1001,5,paid,01001,ok\n")  # the file is the source of truth
    st = orders.stat()
    os.utime(orders, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    assert tables.query(orders, "SELECT count(*) FROM t", cache_dir=c)["rows"] == [[1001]]
    assert len(list(c.glob("*.duckdb"))) == 1  # the stale cache was removed
    for f in c.glob("*.duckdb"):
        f.unlink()  # deleting the cache loses nothing
    assert tables.query(orders, "SELECT count(*) FROM t", cache_dir=c)["rows"] == [[1001]]


def test_credentials_never_reach_the_sql_engine(tmp_path: Path) -> None:
    p = tmp_path / "users.csv"
    p.write_text(f"name,password,note\nbob,hunter2-Zq9!x,{FAKE_KEY}\nann,s3cret-Pa55!,fine\n")
    c = tmp_path / "c"
    everything = str(tables.query(p, "SELECT * FROM t", cache_dir=c)["rows"])
    assert "hunter2" not in everything and FAKE_KEY not in everything and "s3cret" not in everything
    probe = tables.query(p, "SELECT count(*) FROM t WHERE note LIKE 'AKIA%' OR password LIKE 'hunter%'", cache_dir=c)
    assert probe["rows"] == [[0]]  # nothing to probe: the values were redacted before they were stored
    raw = b"".join(f.read_bytes() for f in c.glob("*.duckdb"))
    assert b"hunter2" not in raw and FAKE_KEY.encode() not in raw  # nor are they on disk in the cache
    plain = tables.query(p, "SELECT * FROM t", scrub=False, cache_dir=tmp_path / "c2")  # scrub off: caller's choice
    assert "hunter2" in str(plain["rows"])


def test_a_hostile_query_cannot_leave_its_table(orders: Path, tmp_path: Path) -> None:
    c = tmp_path / "c"
    secret = tmp_path / "secret.txt"
    secret.write_text("top secret\n")
    for sql in (f"SELECT * FROM read_csv('{secret}')", f"SELECT * FROM read_text('{secret}')",
                "SELECT * FROM glob('/etc/*')", "SELECT * FROM read_csv('http://example.com/x.csv')",
                f"ATTACH '{tmp_path / 'x.db'}'", f"COPY t TO '{tmp_path / 'out.csv'}'", "SET enable_external_access=true"):
        with pytest.raises(tables.QueryError):
            tables.query(orders, sql, cache_dir=c)
    assert not (tmp_path / "out.csv").exists() and not (tmp_path / "x.db").exists()
    assert tables.query(orders, "SELECT count(*) FROM t", cache_dir=c)["rows"] == [[1000]]  # the table is intact


def test_runaway_queries_are_killed_and_the_caller_is_unharmed(orders: Path, tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    c = tmp_path / "c"
    monkeypatch.setattr(tables, "MAX_QUERY_RSS_MB", 700)
    with pytest.raises(tables.QueryError, match="memory"):
        tables.query(orders, "SELECT len(range(1000000000))", cache_dir=c)
    monkeypatch.setattr(tables, "MAX_QUERY_RSS_MB", 2000)
    monkeypatch.setattr(tables, "QUERY_TIMEOUT_SECONDS", 1.0)
    with pytest.raises(tables.QueryError, match="longer than"):
        tables.query(orders, "SELECT count(*) FROM t a, t b, t c, t d, t e", cache_dir=c)
    monkeypatch.setattr(tables, "QUERY_TIMEOUT_SECONDS", 10.0)
    assert tables.query(orders, "SELECT count(*) FROM t", cache_dir=c)["rows"] == [[1000]]  # still serving


def test_results_are_bounded_and_json_safe(orders: Path, tmp_path: Path) -> None:
    import json

    c = tmp_path / "c"
    big = tables.query(orders, "SELECT repeat('x', 100000) AS s, 1.5::DECIMAL(5,2) AS d, DATE '2026-01-02' AS dt, "
                               "CAST('nan' AS DOUBLE) AS n", cache_dir=c)
    row = big["rows"][0]  # type: ignore[index]
    assert len(row[0]) < tables.MAX_CELL_CHARS + 60 and "cut" in row[0]
    assert row[1:] == [1.5, "2026-01-02", "nan"]
    json.dumps(big)
    assert tables.query(orders, "SELECT * FROM t", limit=10, cache_dir=c)["truncated"] is True


def test_workbooks_use_the_chosen_sheet_and_report_their_sheets(tmp_path: Path) -> None:
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "Sales"
    ws.append(["id", "amount"])
    for i in range(1, 101):
        ws.append([i, 10])
    wb.create_sheet("Returns").append(["id", "reason"])
    wb["Returns"].append([1, "damaged"])
    p = tmp_path / "book.xlsx"
    wb.save(p)
    c = tmp_path / "c"
    assert tables.query(p, "SELECT sum(amount) FROM t", cache_dir=c)["rows"] == [[1000]]
    assert tables.query(p, "SELECT reason FROM t", sheet="Returns", cache_dir=c)["rows"] == [["damaged"]]
    d = tables.describe(p, sheet="Returns", cache_dir=c)
    assert d["sheets"] == ["Sales", "Returns"] and d["rows"] == 1
    with pytest.raises(ValueError, match="no sheet"):
        tables.query(p, "SELECT 1", sheet="Nope", cache_dir=c)


def test_files_over_the_size_limit_are_refused(orders: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tables, "MAX_TABLE_BYTES", 100)
    with pytest.raises(ValueError, match="larger than"):
        tables.query(orders, "SELECT 1", cache_dir=tmp_path / "c")


def test_describe_table_and_query_table_tools(tmp_path: Path) -> None:
    from rag.app import build_app, index_paths
    from rag.config import Settings
    from rag.tools import Tools

    root = tmp_path / "kb"
    root.mkdir()
    (root / "orders.csv").write_text("id,amount,status\n1,10,paid\n2,20,refunded\n3,30,paid\n")
    (root / "a.md").write_text("# A\n\nHello.\n")
    app = build_app(Settings(_env_file=None, data_dir=tmp_path / "data", embedder="hashing",  # type: ignore[call-arg]
                             hashing_dimension=64, reranker="lexical", index_backend="memory"))
    try:
        index_paths(app, [root])
        t = Tools(app, trusted=True)
        d = t.describe_table("orders.csv")
        assert d["rows"] == 3 and [c["name"] for c in d["columns"]] == ["id", "amount", "status"]
        assert d["untrusted_content"] is True
        q = t.query_table("orders.csv", "SELECT status, sum(amount) AS total FROM t GROUP BY 1 ORDER BY 1")
        assert q["rows"] == [["paid", 40], ["refunded", 20]]
        assert list((tmp_path / "data" / "tables").glob("*.duckdb"))  # the cache lives under the data folder
        assert "error" in t.describe_table("a.md") and "error" in t.describe_table("nope.csv")
        assert "error" not in Tools(app, groups=()).describe_table("orders.csv")  # no ACL rule: public like search
    finally:
        app.close()
