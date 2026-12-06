"""Tabular data (CSV/TSV/XLSX): searchable summaries for retrieval, exact SQL for answers.

Embedding every row is wasteful and imprecise ("total refunds in March" needs arithmetic, not similarity).
So a data file is indexed as a short Markdown SUMMARY (name, size, columns with simple statistics, sample rows)
so search can find the right table, and `query_table` runs read-only SQL over the whole file for the answer.
"""

from __future__ import annotations

import csv
import math
import re
import sqlite3
import time
from collections.abc import Iterator, Sequence
from pathlib import Path

from rag.security import secrets

MAX_QUERY_ROWS = 200
QUERY_TIMEOUT_SECONDS = 10.0
MAX_VALUE_BYTES = 1_000_000  # the longest string/blob a query may build (checked by SQLite itself)
SAMPLE_ROWS = 5
_SUPPORTED = {".csv", ".tsv", ".xlsx"}


def supports(path: Path) -> bool:
    return path.suffix.lower() in _SUPPORTED


def sheet_names(path: Path) -> list[str]:
    """Worksheet names of an .xlsx file; empty for CSV/TSV, which hold a single table."""
    if path.suffix.lower() != ".xlsx":
        return []
    from openpyxl import load_workbook

    wb = load_workbook(path, read_only=True)
    try:
        return list(wb.sheetnames)
    finally:
        wb.close()


def _rows(path: Path, sheet: str | None = None) -> Iterator[list[str]]:
    ext = path.suffix.lower()
    if ext in (".csv", ".tsv"):
        with path.open(newline="", encoding="utf-8", errors="replace") as f:
            yield from csv.reader(f, delimiter="\t" if ext == ".tsv" else ",")
    else:
        from openpyxl import load_workbook

        wb = load_workbook(path, read_only=True, data_only=True)
        try:
            if sheet is not None and sheet not in wb.sheetnames:
                raise ValueError(f"no sheet {sheet!r}; sheets are: {', '.join(wb.sheetnames)}")
            ws = wb[sheet] if sheet is not None else wb.worksheets[0]
            for row in ws.iter_rows(values_only=True):
                yield ["" if v is None else str(v) for v in row]
        finally:
            wb.close()


def _clean_columns(header: list[str]) -> list[str]:
    """SQL-friendly column names: lowercase, runs of other characters become one underscore."""
    seen: dict[str, int] = {}
    out = []
    for i, h in enumerate(header):
        name = re.sub(r"[^a-z0-9]+", "_", h.strip().lower()).strip("_") or f"col{i}"
        if name[0].isdigit():
            name = "c_" + name
        seen[name] = seen.get(name, 0) + 1
        out.append(name if seen[name] == 1 else f"{name}_{seen[name]}")
    return out


def _number(v: str) -> float | None:
    if re.match(r"^\s*[+-]?0\d", v):  # "00501" is a code (zip, account), not a quantity
        return None
    try:
        n = float(v.replace(",", ""))
    except ValueError:
        return None
    return n if math.isfinite(n) else None


def _scrub(column: str, value: str, found: list[str] | None) -> str:
    """Redact a cell that is a credential by its own format, or because of the column it sits in."""
    if not value:
        return value
    cleaned, hits = secrets.redact(value)
    if not hits and (hits := secrets.scan(f'{column}="{value}"')):
        cleaned = secrets.REDACTED
    if hits and found is not None:
        found.extend(h.kind for h in hits)
    return cleaned


def _scrubbed(rows: Iterator[list[str]], cols: list[str], found: list[str] | None) -> Iterator[list[str]]:
    for row in rows:
        yield [_scrub(cols[i], v, found) if i < len(cols) else v for i, v in enumerate(row)]


def summarize(path: Path, scrub: bool = True, found: list[str] | None = None) -> str:
    """Markdown summary used for indexing. Only the first rows and per-column statistics are included."""
    names = sheet_names(path)
    if len(names) <= 1:
        return "\n".join([f"# {path.name}", "", *_describe(path, None, "##", scrub, found)])
    lines = [f"# {path.name}", "", f"Workbook with sheets: {', '.join(names)}."]
    for name in names:
        lines += ["", f"## Sheet: {name}", "", *_describe(path, name, "###", scrub, found)]
    return "\n".join(lines)


def _describe(path: Path, sheet: str | None, level: str, scrub: bool, found: list[str] | None) -> list[str]:
    it = _rows(path, sheet)
    header = next(it, None)
    if not header:
        return ["Empty table."]
    cols = _clean_columns(header)
    if scrub:
        it = _scrubbed(it, cols, found)
    n = 0
    numeric: dict[int, list[float]] = {i: [] for i in range(len(cols))}
    distinct: list[set[str]] = [set() for _ in cols]
    non_numeric = [False] * len(cols)
    sample: list[list[str]] = []
    for row in it:
        n += 1
        if len(sample) < SAMPLE_ROWS:
            sample.append(row[: len(cols)])
        for i in range(min(len(cols), len(row))):
            v = row[i].strip()
            if not v:
                continue
            if len(distinct[i]) < 50:
                distinct[i].add(v)
            num = _number(v)
            if num is None:
                non_numeric[i] = True
            else:
                numeric[i].append(num)
    lines = [f"Table with {n} rows and {len(cols)} columns.", "", f"{level} Columns", ""]
    for i, c in enumerate(cols):
        if numeric[i] and not non_numeric[i]:
            detail = f"numeric, min {min(numeric[i]):g}, max {max(numeric[i]):g}"
        else:
            vals = sorted(distinct[i])[:5]
            detail = (f"text, {len(distinct[i])}{'+' if len(distinct[i]) >= 50 else ''} distinct values"
                      + (f", e.g. {', '.join(vals)}" if vals else ""))
        lines.append(f"- `{c}` (original name: {header[i].strip() or '-'}): {detail}")
    lines += ["", f"{level} Sample rows", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(c.replace("|", "/") for c in r) + " |" for r in sample]
    return lines


def _authorizer(action: int, *_a: object) -> int:
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
    return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY


def query(
    path: Path, sql: str, limit: int = MAX_QUERY_ROWS, scrub: bool = True, sheet: str | None = None
) -> dict[str, object]:
    """Run a read-only SELECT over a whole file or worksheet (default: the first), exposed as a table `t`."""
    it = _rows(path, sheet)
    header = next(it, None)
    if not header:
        return {"columns": [], "rows": [], "truncated": False}
    cols = _clean_columns(header)
    if scrub:
        it = _scrubbed(it, cols, None)
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE TABLE t (" + ", ".join(f'"{c}"' for c in cols) + ")")
        batch: list[Sequence[object]] = []
        for row in it:
            vals = [(_number(v) if _number(v) is not None else v) if v != "" else None for v in row[: len(cols)]]
            batch.append(vals + [None] * (len(cols) - len(vals)))
            if len(batch) >= 5000:
                conn.executemany(f"INSERT INTO t VALUES ({','.join('?' * len(cols))})", batch)
                batch.clear()
        if batch:
            conn.executemany(f"INSERT INTO t VALUES ({','.join('?' * len(cols))})", batch)
        conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_VALUE_BYTES)  # zeroblob()/randomblob()/printf cannot balloon
        conn.set_authorizer(_authorizer)  # from here on: SELECT only, no writes, no ATTACH, no PRAGMA
        deadline = time.monotonic() + QUERY_TIMEOUT_SECONDS
        conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)  # stop runaway queries
        cur = conn.execute(sql)
        names = [d[0] for d in cur.description or []]
        rows = cur.fetchmany(limit + 1)
        return {"columns": names, "rows": [list(r) for r in rows[:limit]], "truncated": len(rows) > limit}
    finally:
        conn.close()
