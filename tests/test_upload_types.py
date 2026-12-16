"""Files the web app cannot read are refused at upload, with a clear reason, instead of failing after upload. An old
Excel (.xls) workbook is converted to .xlsx on arrival (rag/xls.py)."""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import xlrd
from openpyxl import load_workbook

from rag.xls import to_xlsx
from test_api import as_user

D = xlrd  # cell types: EMPTY 0, TEXT 1, NUMBER 2, DATE 3, BOOLEAN 4, ERROR 5


def fake_book(sheets: dict[str, list[list[tuple[int, Any]]]]) -> Any:
    """What xlrd returns for a real .xls: no .xls writer is installed, so the workbook is built by hand."""
    def sheet(name: str, rows: list[list[tuple[int, Any]]]) -> Any:
        return SimpleNamespace(name=name, nrows=len(rows),
                               row=lambda r: [SimpleNamespace(ctype=t, value=v) for t, v in rows[r]])
    built = [sheet(n, rows) for n, rows in sheets.items()]
    return SimpleNamespace(nsheets=len(built), datemode=0, sheet_by_index=lambda i: built[i],
                           unload_sheet=lambda i: None, release_resources=lambda: None)


BOOK = {"Sales": [[(1, "region"), (1, "orders"), (1, "revenue"), (1, "day"), (1, "paid"), (1, "note")],
                  [(1, "North"), (2, 12.0), (2, 1520.5), (3, 45352.0), (4, 1), (0, "")],
                  [(1, "South"), (2, 7.0), (2, 880.0), (3, 45353.0), (4, 0), (5, 7)]],
        "Notes": [[(1, "Figures are in euros.")]]}


def test_an_old_excel_workbook_becomes_an_xlsx_with_every_sheet_and_its_values(tmp_path: Path,
                                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(xlrd, "open_workbook", lambda *a, **k: fake_book(BOOK))
    (tmp_path / "old.xls").write_bytes(b"stand-in")
    to_xlsx(tmp_path / "old.xls", tmp_path / "old.xlsx")
    wb = load_workbook(tmp_path / "old.xlsx")  # not read-only: rows are padded to the sheet's width
    assert wb.sheetnames == ["Sales", "Notes"]
    rows = [list(r) for r in wb["Sales"].iter_rows(values_only=True)]
    assert rows[1] == ["North", 12, 1520.5, datetime(2024, 3, 1), True, None]  # whole number, date, yes/no, empty
    assert rows[2][3] == datetime(2024, 3, 2) and rows[2][4] is False and rows[2][5] is None  # an error cell: empty
    assert [list(r) for r in wb["Notes"].iter_rows(values_only=True)] == [["Figures are in euros."]]


def test_email_is_refused_and_an_old_excel_file_is_converted_or_explained(stack: Any,
                                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    alice = as_user(stack, "alice")
    r = alice.post("/api/documents", files={"file": ("note.eml", io.BytesIO(b"x"))}, data={"space": "personal"})
    assert r.status_code == 415 and "not supported" in r.json()["detail"] and ".xls" in r.json()["detail"]
    bad = alice.post("/api/documents", files={"file": ("old.xls", io.BytesIO(b"not a workbook"))},
                     data={"space": "personal"})
    assert bad.status_code == 415, bad.text
    assert "could not be read as an old Excel (.xls) workbook" in bad.json()["detail"]
    monkeypatch.setattr(xlrd, "open_workbook", lambda *a, **k: fake_book(BOOK))
    ok = alice.post("/api/documents", files={"file": ("Old Sales.XLS", io.BytesIO(b"stand-in"))},
                    data={"space": "personal"})
    assert ok.status_code == 202, ok.text
    ctx = stack[1]
    ctx.uploads.wait_idle()
    rec = ctx.db.upload(ok.json()["document"]["id"])
    assert rec["filename"] == "Old Sales.xlsx"
    stored = Path(rec["stored_path"])
    assert stored.suffix == ".xlsx" and sorted(p.name for p in stored.parent.iterdir()) == ["Old Sales.xlsx"]
    assert load_workbook(stored, read_only=True).sheetnames == ["Sales", "Notes"]
