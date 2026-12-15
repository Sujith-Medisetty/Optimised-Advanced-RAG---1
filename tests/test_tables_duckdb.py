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
    first = sorted(c.glob("*.parquet"))
    assert len(first) == 1 and not list(c.glob("*.csv")) and not list(c.glob(".build-*"))  # no temp leftovers
    orders.write_text(orders.read_text() + "1001,5,paid,01001,ok\n")  # the file is the source of truth
    st = orders.stat()
    os.utime(orders, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    assert tables.query(orders, "SELECT count(*) FROM t", cache_dir=c)["rows"] == [[1001]]
    assert len(list(c.glob("*.parquet"))) == 1  # the stale cache was removed
    for f in c.glob("*.parquet"):
        f.unlink()  # deleting the cache loses nothing
        f.with_suffix(".json").unlink()
    assert tables.query(orders, "SELECT count(*) FROM t", cache_dir=c)["rows"] == [[1001]]


def test_credentials_never_reach_the_sql_engine(tmp_path: Path) -> None:
    p = tmp_path / "users.csv"
    p.write_text(f"name,password,note\nbob,hunter2-Zq9!x,{FAKE_KEY}\nann,s3cret-Pa55!,fine\n")
    c = tmp_path / "c"
    everything = str(tables.query(p, "SELECT * FROM t", cache_dir=c)["rows"])
    assert "hunter2" not in everything and FAKE_KEY not in everything and "s3cret" not in everything
    probe = tables.query(p, "SELECT count(*) FROM t WHERE note LIKE 'AKIA%' OR password LIKE 'hunter%'", cache_dir=c)
    assert probe["rows"] == [[0]]  # nothing to probe: the values were redacted before they were stored
    import duckdb

    cells = str(duckdb.sql(f"SELECT * FROM read_parquet('{next(c.glob('*.parquet'))}')").fetchall())
    assert "hunter2" not in cells and FAKE_KEY not in cells  # nor are they stored in the cache file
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
    with pytest.raises(ValueError, match="too large"):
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
        assert list((tmp_path / "data" / "tables").glob("*.parquet"))  # the cache lives under the data folder
        assert "error" in t.describe_table("a.md") and "error" in t.describe_table("nope.csv")
        assert "error" not in Tools(app, groups=()).describe_table("orders.csv")  # no ACL rule: public like search
    finally:
        app.close()


# ------------------------------------------------------------------------------ several files at once
def test_files_can_be_joined_in_one_query(tmp_path: Path) -> None:
    from openpyxl import Workbook

    (tmp_path / "orders.csv").write_text("order_id,customer_id,amount\n1,10,5\n2,11,7\n3,10,9\n")
    (tmp_path / "customers.csv").write_text("customer_id,name,country\n10,Ann,UK\n11,Bob,DE\n")
    wb = Workbook()
    wb.active.title = "Rates"
    wb.active.append(["country", "vat"])
    wb.active.append(["UK", 0.2])
    wb.active.append(["DE", 0.19])
    wb.save(tmp_path / "tax.xlsx")
    refs = [tables.TableRef(tmp_path / "orders.csv"), tables.TableRef(tmp_path / "customers.csv"),
            tables.TableRef(tmp_path / "tax.xlsx", "Rates")]
    assert tables.table_names(refs) == ["orders", "customers", "tax_rates"]
    r = tables.query_many(refs, "SELECT c.name, sum(o.amount) AS total, max(x.vat) AS vat FROM orders o "
                                "JOIN customers c USING (customer_id) JOIN tax_rates x ON x.country = c.country "
                                "GROUP BY c.name ORDER BY c.name", cache_dir=tmp_path / "c")
    assert r["rows"] == [["Ann", 14, 0.2], ["Bob", 7, 0.19]] and r["tables"] == ["orders", "customers", "tax_rates"]


def test_two_files_with_the_same_name_get_distinct_tables(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "data.csv").write_text("x\n1\n")
    (tmp_path / "b" / "data.csv").write_text("x\n2\n")
    refs = [tables.TableRef(tmp_path / "a" / "data.csv"), tables.TableRef(tmp_path / "b" / "data.csv")]
    assert tables.table_names(refs) == ["data", "data_2"]
    r = tables.query_many(refs, "SELECT (SELECT x FROM data) + (SELECT x FROM data_2)", cache_dir=tmp_path / "c")
    assert r["rows"] == [[3]]


def test_a_join_cannot_reach_a_file_that_was_not_named(tmp_path: Path) -> None:
    (tmp_path / "pub.csv").write_text("x\n1\n")
    (tmp_path / "hr.csv").write_text("salary\n99999\n")
    c = tmp_path / "c"
    tables.query_many([tables.TableRef(tmp_path / "hr.csv")], "SELECT 1", cache_dir=c)  # its cache exists on disk
    cache = next(p for p in c.glob("*.parquet") if "hr" not in p.name)  # (names are hashes: just take any cache)
    for sql in (f"SELECT * FROM read_parquet('{cache}')", "SELECT * FROM hr", f"SELECT * FROM '{cache}'"):
        with pytest.raises(tables.QueryError):
            tables.query_many([tables.TableRef(tmp_path / "pub.csv")], sql, cache_dir=c)
    with pytest.raises(ValueError, match="between 1 and"):
        tables.query_many([], "SELECT 1", cache_dir=c)
    with pytest.raises(ValueError, match="between 1 and"):
        tables.query_many([tables.TableRef(orders_like(tmp_path, i)) for i in range(9)], "SELECT 1", cache_dir=c)


def orders_like(tmp_path: Path, i: int) -> Path:
    p = tmp_path / f"f{i}.csv"
    p.write_text("x\n1\n")
    return p


def test_query_tables_tool_checks_access_on_every_file(tmp_path: Path) -> None:
    from rag.app import build_app, index_paths
    from rag.config import Settings
    from rag.tools import Tools

    root = tmp_path / "kb"
    (root / "hr").mkdir(parents=True)
    (root / "orders.csv").write_text("order_id,customer_id,amount\n1,10,5\n2,11,7\n")
    (root / "customers.csv").write_text("customer_id,name\n10,Ann\n11,Bob\n")
    (root / "hr" / "pay.csv").write_text("customer_id,salary\n10,99999\n")
    app = build_app(Settings(_env_file=None, data_dir=tmp_path / "data", embedder="hashing",  # type: ignore[call-arg]
                             hashing_dimension=64, reranker="lexical", index_backend="memory",
                             doc_meta_rules={"*/hr/*": {"acl_groups": "hr"}}))
    try:
        index_paths(app, [root])
        sql = "SELECT c.name, sum(o.amount) AS total FROM orders o JOIN customers c USING (customer_id) GROUP BY 1 ORDER BY 1"
        member, anon = Tools(app, groups=("hr",)), Tools(app, groups=())
        ok = anon.query_tables(["orders.csv", "customers.csv"], sql)
        assert ok["rows"] == [["Ann", 5], ["Bob", 7]] and ok["tables"] == {"orders": "orders.csv", "customers": "customers.csv"}
        assert "error" in anon.query_tables(["orders.csv", "hr/pay.csv"], "SELECT * FROM pay")  # one hidden file blocks all
        assert member.query_tables(["orders.csv", "hr/pay.csv"], "SELECT sum(salary) FROM pay")["rows"] == [[99999]]
        assert "error" in anon.query_tables([], "SELECT 1") and "error" in anon.query_tables(["a.md"], "SELECT 1")
    finally:
        app.close()


# ------------------------------------------------------------------------------ big files (DuckDB conversion)
@pytest.fixture
def big(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(tables, "BIG_FILE_BYTES", 1000)  # treat anything over 1 KB as a big file
    p = tmp_path / "big.csv"
    rows = ["order_id,amount,status,zip,password,note"]
    for i in range(1, 3001):
        key = FAKE_KEY if i == 1500 else "fine"  # one credential hidden deep in the file
        rows.append(f"{i},{i % 50}.5,{'paid' if i % 4 else 'refunded'},0{1000 + i},pw{i}x,{key}")
    p.write_text("\n".join(rows) + "\n")
    return p


def test_big_files_are_converted_by_duckdb_and_typed(big: Path, tmp_path: Path) -> None:
    c = tmp_path / "c"
    assert tables.is_big(big)
    d = tables.describe(big, cache_dir=c)
    types = {col["name"]: col["type"] for col in d["columns"]}  # type: ignore[attr-defined]
    assert types["order_id"] == "BIGINT" and types["amount"] == "DOUBLE" and types["zip"] == "VARCHAR"
    assert d["rows"] == 3000 and d["secret_scan"] == "columns"
    r = tables.query(big, "SELECT status, count(*) AS n FROM t GROUP BY 1 ORDER BY 1", cache_dir=c)
    assert r["rows"] == [["paid", 2250], ["refunded", 750]]
    assert tables.query(big, "SELECT zip FROM t WHERE order_id = 1", cache_dir=c)["rows"] == [["01001"]]


def test_big_files_with_line_breaks_inside_cells_convert_and_keep_every_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Free-text columns often hold quoted line breaks. The stress file (3 GB) failed to convert on exactly this."""
    monkeypatch.setattr(tables, "BIG_FILE_BYTES", 1000)
    p = tmp_path / "notes.csv"
    rows = ["id,amount,note"]
    for i in range(1, 2001):
        rows.append(f'{i},{i}.5,"Fragile,\nhandle ""with"" care"' if i % 7 == 0 else f"{i},{i}.5,plain")
    p.write_text("\n".join(rows) + "\n")
    r = tables.query(p, "SELECT count(*), count(*) FILTER (WHERE note LIKE '%' || chr(10) || '%') FROM t", cache_dir=tmp_path / "c")
    assert r["rows"] == [[2000, 285]]
    assert tables.query(p, "SELECT note FROM t WHERE id = 7", cache_dir=tmp_path / "c")["rows"] == [['Fragile,\nhandle "with" care']]


def test_big_files_with_short_rows_still_convert(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A row with fewer cells than the header is padded with nulls (the tolerant, single-threaded read)."""
    monkeypatch.setattr(tables, "BIG_FILE_BYTES", 1000)
    p = tmp_path / "ragged.csv"
    rows = ["id,amount,note"] + [f"{i},{i}.5" if i % 10 == 0 else f"{i},{i}.5,x" for i in range(1, 1501)]
    p.write_text("\n".join(rows) + "\n")
    r = tables.query(p, "SELECT count(*), count(*) FILTER (WHERE note IS NULL) FROM t", cache_dir=tmp_path / "c")
    assert r["rows"] == [[1500, 150]]


def test_big_files_mask_secret_columns_and_say_so(big: Path, tmp_path: Path) -> None:
    c = tmp_path / "c"
    d = tables.describe(big, cache_dir=c)
    assert "password" in d["masked_columns"]  # type: ignore[operator]  # named like a secret
    everything = str(tables.query(big, "SELECT * FROM t", limit=200, cache_dir=c)["rows"])
    assert "pw1x" not in everything and "[REDACTED]" in everything
    r = tables.query_many([tables.TableRef(big, None, "t")], "SELECT count(*) FROM t", cache_dir=c)
    assert any("per column" in n for n in r["notes"])  # the caller is told the scan was column-level


def test_big_file_summary_comes_from_the_cache_and_flags_masked_columns(big: Path, tmp_path: Path) -> None:
    found: list[str] = []
    s = tables.summarize(big, found=found, cache_dir=tmp_path / "c")
    assert "Table with 3000 rows and 6 columns." in s and "`password`: masked" in s and "per column" in s
    assert "numeric, min 1, max 3000" in s and "pw1x" not in s
    assert "secret-named column" in found


def test_a_late_value_that_does_not_fit_the_type_falls_back_to_text_not_to_nulls(tmp_path: Path,
                                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tables, "BIG_FILE_BYTES", 100)
    monkeypatch.setattr(tables, "TYPE_SAMPLE_ROWS", 50)  # the sample sees only numbers...
    p = tmp_path / "late.csv"
    p.write_text("id,qty\n" + "".join(f"{i},{i}\n" for i in range(1, 2001)) + "2001,n/a\n")  # ...but a late row is text
    r = tables.query(p, "SELECT count(*), count(qty) FROM t", cache_dir=tmp_path / "c")
    assert r["rows"] == [[2001, 2001]]  # no value was silently turned into NULL


# ------------------------------------------------------------------------------ memory cap and one-at-a-time
def test_a_helper_process_that_exceeds_the_memory_cap_is_killed_not_the_server() -> None:
    import sys

    hog = "import sys, time; sys.stdin.read(); x = bytearray(300_000_000); time.sleep(30)"
    started = __import__("time").monotonic()
    with pytest.raises(tables.QueryError, match="conversion was stopped: it used more than 100 MB"):
        tables._run_watched([sys.executable, "-c", hog], {}, timeout=60, max_rss_mb=100, what="the conversion")
    assert __import__("time").monotonic() - started < 10  # killed promptly, not after its 30 s sleep


def test_a_failed_conversion_leaves_no_cache_behind(tmp_path: Path) -> None:
    p = tmp_path / "broken.xlsx"
    p.write_bytes(b"this is not a workbook")
    with pytest.raises(Exception):  # noqa: B017
        tables.describe(p, cache_dir=tmp_path / "c")
    c = tmp_path / "c"
    assert not c.exists() or not (list(c.glob("*.parquet")) + list(c.glob(".build-*")))


def test_only_one_heavy_job_runs_at_a_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tables, "HEAVY_LOCK_WAIT_SECONDS", 0.5)
    with tables._heavy_slot(tmp_path), pytest.raises(tables.QueryError, match="busy"):  # noqa: SIM117
        with tables._heavy_slot(tmp_path):
            pass
    with tables._heavy_slot(tmp_path):  # released afterwards
        pass


def test_a_conversion_reports_its_own_peak_memory(tmp_path: Path) -> None:
    p = tmp_path / "a.csv"
    p.write_text("x\n1\n2\n")
    tables.describe(p, cache_dir=tmp_path / "c")
    info = tables.cache_info(next((tmp_path / "c").glob("*.parquet")))
    assert 0 < info["peak_mb"] < tables.MAX_BUILD_RSS_MB


# ------------------------------------------------------------------------------ awkward real-world files
@pytest.fixture(params=["small", "big"])
def either(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """Every awkward file is checked on both paths: Python for small files, DuckDB for big ones."""
    monkeypatch.setattr(tables, "BIG_FILE_BYTES", 100 if request.param == "big" else 200_000_000)
    return request.param


def _count(p: Path, tmp_path: Path) -> int:
    return int(tables.query(p, "SELECT count(*) FROM t", cache_dir=tmp_path / "c")["rows"][0][0])  # type: ignore[index]


def test_a_semicolon_separated_file_has_its_columns(either: str, tmp_path: Path) -> None:
    p = tmp_path / "eu.csv"
    p.write_text("id;amount;city\n" + "\n".join(f"{i};{i},5;Köln" for i in range(1, 200)) + "\n")
    d = tables.describe(p, cache_dir=tmp_path / "c")
    assert [c["name"] for c in d["columns"]] == ["id", "amount", "city"]  # type: ignore[attr-defined]
    assert d["rows"] == 199


def test_an_older_windows_encoding_keeps_its_accents(either: str, tmp_path: Path) -> None:
    p = tmp_path / "old.csv"
    p.write_bytes(("id,name\n" + "\n".join(f"{i},José {i} Zürich" for i in range(1, 200)) + "\n").encode("latin-1"))
    r = tables.query(p, "SELECT name FROM t WHERE id = 7", cache_dir=tmp_path / "c")
    assert r["rows"] == [["José 7 Zürich"]]


def test_blank_lines_are_not_rows(either: str, tmp_path: Path) -> None:
    p = tmp_path / "gaps.csv"
    p.write_text("id,v\n\n" + "\n\n".join(f"{i},{i}" for i in range(1, 200)) + "\n\n\n")
    assert _count(p, tmp_path) == 199


def test_a_header_only_file_is_an_empty_table_not_an_error(either: str, tmp_path: Path) -> None:
    p = tmp_path / "head.csv"
    p.write_text("id,amount,status\n")
    d = tables.describe(p, cache_dir=tmp_path / "c")
    assert [c["name"] for c in d["columns"]] == ["id", "amount", "status"] and d["rows"] == 0  # type: ignore[attr-defined]
    assert _count(p, tmp_path) == 0


def test_rows_with_too_many_or_too_few_cells_are_kept(either: str, tmp_path: Path) -> None:
    p = tmp_path / "ragged.csv"
    rows = [f"{i},{i}" if i % 9 == 0 else f"{i},{i},x,extra,more" if i % 7 == 0 else f"{i},{i},x" for i in range(1, 200)]
    p.write_text("a,b,c\n" + "\n".join(rows) + "\n")
    assert _count(p, tmp_path) == 199


def test_a_broken_workbook_says_what_is_wrong(tmp_path: Path) -> None:
    p = tmp_path / "fake.xlsx"
    p.write_bytes(b"this is not a zip file")
    with pytest.raises(ValueError, match="not a valid .xlsx workbook"):
        tables.summarize(p, cache_dir=tmp_path / "c")


def test_a_failed_conversion_is_one_readable_line_not_a_traceback_tail() -> None:
    import duckdb

    try:
        duckdb.sql("SELECT * FROM read_csv('/nonexistent/nowhere.csv')").fetchall()
    except Exception as exc:
        text = tables.reason(exc)
    assert "\n" not in text and "Traceback" not in text and len(text) <= 300


def test_a_column_of_codes_with_an_underscore_stays_text(tmp_path: Path) -> None:
    """DuckDB and Python both read "2024_01" as the number 202401: such a column must stay text, unchanged."""
    from rag import tables

    f = tmp_path / "periods.csv"
    f.write_text("period,amount\n2024_01,10\n2024_02,20\n2024_03,30\n")
    out = tables.query(f, 'SELECT period, amount FROM t ORDER BY period', cache_dir=tmp_path / "c")
    assert [r[0] for r in out["rows"]] == ["2024_01", "2024_02", "2024_03"]
    assert sum(r[1] for r in out["rows"]) == 60, "the real numbers are still numbers"
    assert tables._number("2024_01") is None and tables._number("1,234") == 1234.0



def test_an_xlsx_first_sheet_has_one_copy_whether_it_is_named_or_not(tmp_path: Path) -> None:
    from openpyxl import Workbook

    from rag import tables

    wb = Workbook()
    ws = wb.active
    ws.title = "Sales"
    ws.append(["region", "amount"])
    ws.append(["north", 10])
    wb.create_sheet("Costs").append(["item", "cost"])
    f = tmp_path / "book.xlsx"
    wb.save(f)
    c = tmp_path / "c"
    assert tables._cache_file(f, "Sales", True, c) == tables._cache_file(f, None, True, c)
    assert tables._cache_file(f, "Costs", True, c) != tables._cache_file(f, None, True, c)
    made = tables.prepare(f, True, c)
    before = set(c.glob("*.parquet"))
    assert made == len(before) >= 1
    tables.query(f, "SELECT count(*) FROM t", cache_dir=c)  # the default path finds the copy the upload made
    tables.query(f, "SELECT count(*) FROM t", sheet="Sales", cache_dir=c)  # and so does naming the first sheet
    assert set(c.glob("*.parquet")) == before, "no second copy of the first sheet"
