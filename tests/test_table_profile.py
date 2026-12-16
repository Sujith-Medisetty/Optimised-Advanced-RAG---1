"""The data profile (tables_profile.py): what in a table a correct query must handle, measured over every row and
shown as data notes by describe_table and on the question writer's cards. A messy table through the real engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rag import tables

MESSY = ("order_id,order_date,amount,currency,status\n"
         "O1,2024-01-05,100.50,USD,completed\n"
         'O2,05/01/2024,"1,234.50",EUR,completed\n'
         "O3,Jan 07 2024,N/A,USD,refunded\n"
         "O3,2024-01-07,80,USD,refunded\n"
         "O4,2024-02-01,,EUR,completed\n"
         "O5,2024-02-02,20,USD,completed\n")


def messy(tmp: Path) -> Path:
    path = tmp / "orders.csv"
    path.write_text(MESSY)
    return path


def test_the_notes_say_what_a_query_must_clean_skip_or_decide(tmp_path: Path) -> None:
    info = tables.describe(messy(tmp_path), cache_dir=tmp_path / "cache")
    notes = "\n".join(info["data_notes"])
    assert 'amount: numbers stored as text; 1 are written with thousands separators or currency signs (e.g. ' \
           '"1,234.50")' in notes
    assert '1 are not numbers ("N/A" x1): treat them as missing' in notes and "empty in 1 rows" in notes
    assert "order_date: dates as text in 3 formats" in notes and '"05/01/2024"' in notes
    assert "order_id: 1 values appear on more than one row (2 rows): they differ in other columns, so say which row " \
           "counts" in notes  # O3 twice, with another date and amount
    assert "currency: 2 values: USD 4; EUR 2; amounts in different currencies cannot be added together" in notes
    assert "status: 2 values: completed 4; refunded 2" in notes


def test_the_profile_is_worked_out_once_and_kept_beside_the_tables_copy(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    path, cache = messy(tmp_path), tmp_path / "cache"
    first = tables.describe(path, cache_dir=cache)
    kept = [json.loads(m.read_text()) for m in cache.glob("*.json")]
    assert kept and kept[0]["profile"]["v"] == tables.PROFILE_VERSION and kept[0]["profile"]["rows"] == 6

    def never(cmd: list[str], *a: Any, **k: Any) -> dict[str, Any]:
        raise AssertionError(f"the profile ran again: {cmd}")

    monkeypatch.setattr(tables, "_run_watched", never)
    assert tables.describe(path, cache_dir=cache)["data_notes"] == first["data_notes"]


def test_a_table_that_cannot_be_profiled_is_still_described_and_not_profiled_again(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path, cache = messy(tmp_path), tmp_path / "cache"
    real = tables._run_watched
    calls = []

    def failing(cmd: list[str], *a: Any, **k: Any) -> dict[str, Any]:
        if str(tables.PROFILER) in cmd:
            calls.append(1)
            raise tables.QueryError("the data profile was stopped: it ran longer than 1 seconds")
        return real(cmd, *a, **k)

    monkeypatch.setattr(tables, "_run_watched", failing)
    for _ in range(2):
        info = tables.describe(path, cache_dir=cache)
        assert info["rows"] == 6 and "data_notes" not in info
    assert calls == [1], "a failed profile is kept with its reason, not tried on every call"


def test_upload_prepares_every_sheets_copy_and_profile(tmp_path: Path) -> None:
    from openpyxl import Workbook

    wb = Workbook()
    wb.active.title = "A"
    wb.active.append(["id", "v"])
    wb.active.append(["x", "1,000"])
    b = wb.create_sheet("B")
    b.append(["id", "w"])
    b.append(["y", 2])
    wb.save(tmp_path / "book.xlsx")
    assert tables.prepare(tmp_path / "book.xlsx", True, tmp_path / "cache") == 2
    assert sum("profile" in json.loads(m.read_text()) for m in (tmp_path / "cache").glob("*.json")) == 2


def test_the_data_notes_read_a_number_the_way_the_table_is_typed() -> None:
    """Commas that group digits are dropped; a decimal comma is not a number (it stays text in the table too)."""
    import duckdb

    from rag import tables_profile

    assert tables_profile.GROUPED is tables.GROUPED, "one rule, shared with the table's own typing"
    con = duckdb.connect()
    con.execute("CREATE TABLE t AS SELECT * FROM (VALUES ('12,50'), ('1.234,56'), ('$4,618.44'), ('1,00,000'), "
                "(' 7 '), ('-2,500.5'), ('N/A')) v(x)")
    got = dict(con.execute(f"SELECT x, {tables_profile.number('x')} FROM t").fetchall())
    assert got == {"12,50": None, "1.234,56": None, "$4,618.44": 4618.44, "1,00,000": 100000.0, " 7 ": 7.0,
                   "-2,500.5": -2500.5, "N/A": None}


def test_repeats_that_are_exact_copies_are_named_as_such_and_counted_once(tmp_path: Path) -> None:
    # the csv-stress orders table (2026-12-15): every repeated order id was the same row listed twice, and answers that
    # counted the copies were wrong; the notes only said "repeats may be duplicates"
    path = tmp_path / "orders.csv"
    path.write_text("order_id,amount,status\nA1,10,completed\nA1,10,completed\nA2,5,refunded\nA3,7,completed\n"
                    "A3,7,completed\nA3,7,completed\nB9,1,completed\nB9,2,completed\nB9,2,completed\n")
    notes = "\n".join(tables.describe(path, cache_dir=tmp_path / "cache")["data_notes"])
    assert ("order_id: 3 values appear on more than one row (8 rows): 4 of them are exact copies of another row "
            "(remove them with SELECT DISTINCT * FROM t); the others differ in other columns, so say which row counts"
            ) in notes
    copies = tmp_path / "copies.csv"
    copies.write_text("order_id,amount\nA1,10\nA1,10\nA2,5\n")
    notes = "\n".join(tables.describe(copies, cache_dir=tmp_path / "cache2")["data_notes"])
    assert ("order_id: 1 values appear on more than one row (2 rows), and those rows are exact copies (the same record "
            "listed more than once): count each once (SELECT DISTINCT * FROM t first)") in notes
