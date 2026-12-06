"""Tabular data (CSV/TSV/XLSX): searchable summaries for retrieval, exact SQL for answers.

Embedding every row is wasteful and imprecise ("total refunds in March" needs arithmetic, not similarity).
So a data file is indexed as a short Markdown SUMMARY (name, size, columns with simple statistics, sample rows)
so search can find the right table, and `query_table` runs read-only SQL over the whole file for the answer.

Answers come from DuckDB. The file stays the source of truth; what DuckDB reads is a DISPOSABLE cache of it:
the file is streamed once through the secret redactor (so no credential ever reaches the SQL engine), typed, and
stored as a columnar .duckdb file named after the file's size and modification time. Edit the file and the next
query rebuilds the cache; delete the cache folder and nothing is lost. Queries open the cache read-only with all
file and network access switched off, a memory limit, and a deadline.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb

from rag.security import secrets

MAX_QUERY_ROWS = 200
QUERY_TIMEOUT_SECONDS = 10.0
MEMORY_LIMIT = "512MB"  # DuckDB's own limit (it does NOT cover everything: see tables_worker.py)
MAX_QUERY_RSS_MB = 2000  # the query process is killed if it grows beyond this
MAX_CELL_CHARS = 5000
WORKER = Path(__file__).with_name("tables_worker.py")
QUERY_THREADS = 2
MAX_TABLE_BYTES = 500_000_000  # larger files are refused (convert or split them first)
CACHE_VERSION = "1"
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


# ---------------------------------------------------------------------------------- the cache
def _cache_file(path: Path, sheet: str | None, scrub: bool, cache_dir: Path) -> Path:
    st = path.stat()
    who = hashlib.sha256(f"{path.resolve()}|{sheet or ''}".encode()).hexdigest()[:16]
    state = hashlib.sha256(f"{CACHE_VERSION}|{int(scrub)}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:12]
    return cache_dir / f"{who}-{state}.duckdb"


def _typed_select(con: duckdb.DuckDBPyConnection, cols: list[str]) -> str:
    """A column is numeric only if EVERY value is (leading zeros mean a code such as a zip, so it stays text);
    whole numbers become BIGINT, the rest DOUBLE."""
    parts = []
    for c in cols:
        q = f'"{c}"'
        num = f"TRY_CAST(replace({q}, ',', '') AS DOUBLE)"
        ok = f"{num} IS NOT NULL AND isfinite({num}) AND NOT regexp_matches({q}, '^\\s*[+-]?0\\d')"
        parts.append(f"count({q}), count(CASE WHEN {ok} THEN 1 END), "
                     f"count(CASE WHEN {ok} AND {num} = floor({num}) AND abs({num}) < 9e15 THEN 1 END)")
    row = con.execute("SELECT " + ", ".join(parts) + " FROM raw").fetchone() or ()
    select = []
    for i, c in enumerate(cols):
        n, numeric, whole = row[3 * i: 3 * i + 3]
        q = f'"{c}"'
        if n and numeric == n:
            kind = "BIGINT" if whole == n else "DOUBLE"
            select.append(f"CAST(replace({q}, ',', '') AS {kind}) AS {q}")
        else:
            select.append(q)
    return ", ".join(select)


def _build_cache(path: Path, sheet: str | None, scrub: bool, dest: Path) -> None:
    it = _rows(path, sheet)
    header = next(it, None)
    if not header:
        raise ValueError("the table is empty")
    cols = _clean_columns(header)
    it = _scrubbed(it, cols, None) if scrub else it
    fd, tmp_db_name = tempfile.mkstemp(dir=dest.parent, suffix=".building")
    os.close(fd)
    os.unlink(tmp_db_name)  # DuckDB wants to create the file itself
    with tempfile.NamedTemporaryFile("w", dir=dest.parent, suffix=".csv", newline="", delete=False,
                                     encoding="utf-8") as raw_csv:
        os.chmod(raw_csv.name, 0o600)
        writer = csv.writer(raw_csv)
        width = len(cols)
        for row in it:
            writer.writerow((row + [""] * width)[:width])  # ragged rows: pad short ones, cut long ones
    con = duckdb.connect(tmp_db_name)
    try:
        spec = ", ".join(f"'{c}': 'VARCHAR'" for c in cols)
        con.execute(f"CREATE TABLE raw AS SELECT * FROM read_csv(?, header=false, columns={{{spec}}}, "
                    "quote='\"', escape='\"', nullstr='', all_varchar=true)", [raw_csv.name])
        con.execute(f"CREATE TABLE t AS SELECT {_typed_select(con, cols)} FROM raw")
        con.execute("DROP TABLE raw")
        con.execute("CHECKPOINT")
    finally:
        con.close()
        with contextlib.suppress(OSError):
            os.unlink(raw_csv.name)
    os.replace(tmp_db_name, dest)


def _ensure_cache(path: Path, sheet: str | None, scrub: bool, cache_dir: Path) -> Path:
    if path.stat().st_size > MAX_TABLE_BYTES:
        raise ValueError(f"{path.name} is larger than {MAX_TABLE_BYTES // 1_000_000} MB; split or convert it first")
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(cache_dir, 0o700)
    dest = _cache_file(path, sheet, scrub, cache_dir)
    if dest.exists():
        return dest
    _build_cache(path, sheet, scrub, dest)
    for old in cache_dir.glob(f"{dest.name.split('-')[0]}-*.duckdb"):  # the file changed: drop its older caches
        if old != dest:
            with contextlib.suppress(OSError):
                old.unlink()
    return dest


def _open(cache: Path) -> duckdb.DuckDBPyConnection:
    """The cache, read-only, with every outside door closed and the settings locked."""
    con = duckdb.connect(str(cache), read_only=True)
    con.execute(f"SET memory_limit='{MEMORY_LIMIT}'")
    con.execute(f"SET threads={QUERY_THREADS}")
    con.execute("SET enable_external_access=false")
    con.execute("SET lock_configuration=true")
    return con


def _plain(v: Any) -> Any:
    """JSON-friendly value."""
    if v is None or isinstance(v, bool | int | str):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else str(v)
    if isinstance(v, Decimal):
        return float(v)
    return str(v)


class QueryError(Exception):
    """The query was refused, failed, or was stopped for using too much time or memory."""


def _rss_mb(pid: int) -> float:
    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True,  # noqa: S603, S607
                             timeout=5, check=False).stdout.strip()
        return int(out) / 1024 if out else 0.0
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return 0.0


def _run_worker(request: dict[str, Any]) -> dict[str, Any]:
    """Run the query in its own process; kill it if it runs too long or grows too large."""
    proc = subprocess.Popen([sys.executable, "-I", str(WORKER)], stdin=subprocess.PIPE,  # noqa: S603
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    box: dict[str, tuple[str, str]] = {}
    thread = threading.Thread(target=lambda: box.update(out=proc.communicate(json.dumps(request))), daemon=True)
    thread.start()
    started = time.monotonic()
    stopped = ""
    while thread.is_alive():
        thread.join(0.1)
        if not thread.is_alive():
            break
        if time.monotonic() - started > QUERY_TIMEOUT_SECONDS:
            stopped = f"it ran longer than {QUERY_TIMEOUT_SECONDS:g} seconds"
        elif _rss_mb(proc.pid) > MAX_QUERY_RSS_MB:
            stopped = f"it used more than {MAX_QUERY_RSS_MB} MB of memory"
        if stopped:
            proc.kill()
            thread.join()
            raise QueryError(f"the query was stopped: {stopped}; aggregate or filter more")
    stdout, stderr = box.get("out", ("", ""))
    if proc.returncode != 0 or not stdout:
        raise QueryError(f"the query process failed: {stderr.strip()[-200:] or 'no output'}")
    result: dict[str, Any] = json.loads(stdout)
    if "error" in result:
        raise QueryError(result["error"])
    return result


def query(
    path: Path, sql: str, limit: int = MAX_QUERY_ROWS, scrub: bool = True, sheet: str | None = None,
    cache_dir: Path | None = None,
) -> dict[str, object]:
    """Run ONE read-only SELECT over a whole file or worksheet (default: the first), exposed as a table `t`."""
    if next(_rows(path, sheet), None) is None:
        return {"columns": [], "rows": [], "truncated": False}
    with contextlib.ExitStack() as stack:
        folder = cache_dir or Path(stack.enter_context(tempfile.TemporaryDirectory()))
        cache = _ensure_cache(path, sheet, scrub, folder)
        return _run_worker({"cache": str(cache), "sql": sql, "limit": limit, "memory_limit": MEMORY_LIMIT,
                            "threads": QUERY_THREADS, "max_cell_chars": MAX_CELL_CHARS})


def describe(
    path: Path, scrub: bool = True, sheet: str | None = None, cache_dir: Path | None = None
) -> dict[str, object]:
    """Column names and types, row count and the first rows: what an agent needs to write a correct query."""
    sheets = sheet_names(path)
    if next(_rows(path, sheet), None) is None:
        return {"sheets": sheets, "columns": [], "rows": 0, "sample": []}
    with contextlib.ExitStack() as stack:
        folder = cache_dir or Path(stack.enter_context(tempfile.TemporaryDirectory()))
        con = _open(_ensure_cache(path, sheet, scrub, folder))
        stack.callback(con.close)
        cols = [{"name": r[0], "type": r[1]} for r in con.execute("DESCRIBE t").fetchall()]
        count = con.execute("SELECT count(*) FROM t").fetchone()
        sample = con.execute(f"SELECT * FROM t LIMIT {SAMPLE_ROWS}").fetchall()
        return {"sheets": sheets, "sheet": sheet or (sheets[0] if sheets else None), "columns": cols,
                "rows": int(count[0]) if count else 0, "sample": [[_plain(v) for v in r] for r in sample]}
