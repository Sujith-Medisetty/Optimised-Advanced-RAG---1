"""Tabular data (CSV/TSV/XLSX): searchable summaries for retrieval, exact SQL for answers.

Embedding every row is wasteful and imprecise ("total refunds in March" needs arithmetic, not similarity).
So a data file is indexed as a short Markdown SUMMARY (name, size, columns with simple statistics, sample rows)
so search can find the right table, and `query_table` runs read-only SQL over the whole file for the answer.
"""

from __future__ import annotations

import csv
import re
import sqlite3
from collections.abc import Iterator, Sequence
from pathlib import Path

MAX_QUERY_ROWS = 200
SAMPLE_ROWS = 5
_SUPPORTED = {".csv", ".tsv", ".xlsx"}


def supports(path: Path) -> bool:
    return path.suffix.lower() in _SUPPORTED


def _rows(path: Path) -> Iterator[list[str]]:
    ext = path.suffix.lower()
    if ext in (".csv", ".tsv"):
        with path.open(newline="", encoding="utf-8", errors="replace") as f:
            yield from csv.reader(f, delimiter="\t" if ext == ".tsv" else ",")
    else:
        from openpyxl import load_workbook

        wb = load_workbook(path, read_only=True, data_only=True)
        try:
            ws = wb.worksheets[0]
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
    try:
        return float(v.replace(",", ""))
    except ValueError:
        return None


def summarize(path: Path) -> str:
    """Markdown summary used for indexing. Only the first rows and per-column statistics are included."""
    it = _rows(path)
    header = next(it, None)
    if not header:
        return f"# {path.name}\n\nEmpty table."
    cols = _clean_columns(header)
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
    lines = [f"# {path.name}", "", f"Table with {n} rows and {len(cols)} columns.", "", "## Columns", ""]
    for i, c in enumerate(cols):
        if numeric[i] and not non_numeric[i]:
            detail = f"numeric, min {min(numeric[i]):g}, max {max(numeric[i]):g}"
        else:
            vals = sorted(distinct[i])[:5]
            detail = (f"text, {len(distinct[i])}{'+' if len(distinct[i]) >= 50 else ''} distinct values"
                      + (f", e.g. {', '.join(vals)}" if vals else ""))
        lines.append(f"- `{c}` (original name: {header[i].strip() or '-'}): {detail}")
    lines += ["", "## Sample rows", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(c.replace("|", "/") for c in r) + " |" for r in sample]
    return "\n".join(lines)


def _authorizer(action: int, *_a: object) -> int:
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
    return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY


def query(path: Path, sql: str, limit: int = MAX_QUERY_ROWS) -> dict[str, object]:
    """Run a read-only SELECT over the whole file, exposed as a table named `t`."""
    it = _rows(path)
    header = next(it, None)
    if not header:
        return {"columns": [], "rows": [], "truncated": False}
    cols = _clean_columns(header)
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
        conn.set_authorizer(_authorizer)  # from here on: SELECT only, no writes, no ATTACH, no PRAGMA
        cur = conn.execute(sql)
        names = [d[0] for d in cur.description or []]
        rows = cur.fetchmany(limit + 1)
        return {"columns": names, "rows": [list(r) for r in rows[:limit]], "truncated": len(rows) > limit}
    finally:
        conn.close()
