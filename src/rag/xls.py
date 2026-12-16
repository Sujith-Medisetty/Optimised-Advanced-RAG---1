"""Old Excel (.xls) workbooks are converted to .xlsx when they are uploaded: the table tools and the parsers read
.xlsx only. Every sheet, its name and its cell values are kept (dates as dates, whole numbers as whole numbers);
formatting, formulas (their last saved values are kept) and charts are not."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any


def _value(cell: Any, datemode: int) -> Any:
    import xlrd

    kind, value = cell.ctype, cell.value
    if kind in (xlrd.XL_CELL_EMPTY, xlrd.XL_CELL_BLANK, xlrd.XL_CELL_ERROR):
        return None
    if kind == xlrd.XL_CELL_DATE:
        try:
            moment: datetime = xlrd.xldate_as_datetime(value, datemode)
            return moment
        except (ValueError, OverflowError, xlrd.xldate.XLDateError):
            return value
    if kind == xlrd.XL_CELL_BOOLEAN:
        return bool(value)
    if kind == xlrd.XL_CELL_NUMBER and float(value).is_integer() and abs(value) < 2**53:
        return int(value)
    return value


def to_xlsx(src: Path, dest: Path) -> None:
    """Write the .xls workbook `src` as an .xlsx workbook at `dest`. Raises ValueError, in words for the person who
    uploaded it, when `src` is not a readable old Excel file."""
    import xlrd
    from openpyxl import Workbook

    try:
        book = xlrd.open_workbook(str(src), on_demand=True)
    except Exception:  # xlrd raises several types for a damaged or mislabelled file
        raise ValueError(f"{src.name} could not be read as an old Excel (.xls) workbook: it is damaged, or it is "
                         "another format saved with an .xls name. Save it as .xlsx and upload that.") from None
    try:
        if book.nsheets == 0:
            raise ValueError(f"{src.name} has no sheets.")
        out = Workbook(write_only=True)
        for index in range(book.nsheets):
            sheet = book.sheet_by_index(index)
            target = out.create_sheet(title=sheet.name[:31] or f"Sheet{index + 1}")
            for row in range(sheet.nrows):
                target.append([_value(c, book.datemode) for c in sheet.row(row)])
            book.unload_sheet(index)
        out.save(str(dest))
    finally:
        book.release_resources()
