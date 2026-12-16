"""Tabular data (CSV/TSV/XLSX): searchable summaries for retrieval, exact SQL for answers.

Embedding every row is wasteful and imprecise ("total refunds in March" needs arithmetic, not similarity).
So a data file is indexed as a short Markdown SUMMARY (name, size, columns with simple statistics, sample rows)
so search can find the right table, and `query_table` runs read-only SQL over the whole file for the answer.

Answers come from DuckDB. The file stays the source of truth; what DuckDB reads is a DISPOSABLE Parquet cache of it
(columnar, typed, compressed ~5x), named after the file's size and modification time. Edit the file and the next
query rebuilds the cache; delete the cache folder and nothing is lost. Several files can be queried together
(joins), each as its own table. Two ways to build the cache, chosen by size:
  * small files (up to BIG_FILE_BYTES, and every Excel file): streamed once through the secret redactor in Python,
    CELL BY CELL, so no credential ever reaches the SQL engine (about 3 MB/s);
  * big CSV/TSV files: converted by DuckDB itself at disk speed (about 1 GB/s on a laptop). Secrets are handled
    per COLUMN instead: columns named like a secret, and columns where a random sample of 20,000 rows shows a
    credential, are masked. That is weaker than the cell-by-cell scan and the results say so.
Queries run in a separate process (tables_worker.py) over read-only views of the Parquet files, with all other
file and network access switched off, a memory cap and a deadline.
"""

from __future__ import annotations

import codecs
import contextlib
import csv
import fcntl
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb

from rag.discovery.classify import TABLES
from rag.security import secrets
from rag.tables_profile import GROUPED

MAX_QUERY_ROWS = 200
QUERY_TIMEOUT_SECONDS = 10.0
MEMORY_LIMIT = "1GB"  # DuckDB's own limit (it does NOT cover everything: see tables_worker.py)
MAX_QUERY_RSS_MB = 1500  # a query process is killed if it grows beyond this
MAX_BUILD_RSS_MB = 1500  # so is a conversion process
BUILD_TIMEOUT_SECONDS = 86_400.0
HEAVY_LOCK_WAIT_SECONDS = 120.0  # only ONE query or conversion runs at a time (see _heavy_slot)
MAX_CELL_CHARS = 5000
WORKER = Path(__file__).with_name("tables_worker.py")
QUERY_THREADS = 2
BIG_FILE_BYTES = 200_000_000  # CSV/TSV above this are converted by DuckDB (column-level secret masking)
MAX_XLSX_BYTES = 100_000_000  # Excel is read with openpyxl at Python speed: larger workbooks are refused
MAX_TABLE_BYTES = 10_000_000_000_000  # sanity bound only
MAX_FILES_PER_QUERY = 8
SAMPLE_SCAN_ROWS = 20_000  # rows of the random sample that are scanned for credentials (big files)
TYPE_SAMPLE_ROWS = 100_000  # rows of the random sample used to choose column types (big files)
BUILD_MEMORY = "1GB"
BUILD_THREADS = 2
CACHE_VERSION = "4"
SECRET_COLUMN = re.compile(r"(pass(word|wd)?|pwd|secret|token|api_?key|private_?key|credential|ssn|cvv|iban|"
                           r"card_?(no|num))", re.IGNORECASE)
SAMPLE_ROWS = 5
PROFILER = Path(__file__).with_name("tables_profile.py")
PROFILE_VERSION = 4  # bump when tables_profile.py measures something new: profiles are then worked out again
PROFILE_MEMORY = "600MB"  # measured: 21M rows, 19 columns took 20 s and peaked at 0.9 GB with this limit
PROFILE_TIMEOUT_SECONDS = 1800.0
_SUPPORTED = set(TABLES)

# Python's csv refuses a cell over 131,072 characters by default: one long note must not stop an upload
csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


def _lit(text: str) -> str:
    """A SQL string literal."""
    return "'" + text.replace("'", "''") + "'"


def supports(path: Path) -> bool:
    return path.suffix.lower() in _SUPPORTED


def sheet_names(path: Path) -> list[str]:
    """Worksheet names of an .xlsx file; empty for CSV/TSV, which hold a single table."""
    if path.suffix.lower() != ".xlsx":
        return []
    from openpyxl import load_workbook

    try:
        wb = load_workbook(path, read_only=True)
    except zipfile.BadZipFile:
        raise ValueError(f"{path.name} is not a valid .xlsx workbook: it is damaged, or it is another format "
                         "saved with an .xlsx name") from None
    try:
        return list(wb.sheetnames)
    finally:
        wb.close()


SNIFF_BYTES = 8_000_000  # how much of a BIG file is read to tell its text encoding (DuckDB retries if it was wrong)
_DELIMITERS = (",", ";", "\t", "|")


def _encoding(path: Path) -> str:
    """utf-8 (a BOM is fine), or cp1252 for an older Windows export: the file is decoded as it really is, so an
    accented letter stays a letter instead of becoming a replacement character."""
    limit = None if path.stat().st_size <= BIG_FILE_BYTES else SNIFF_BYTES
    decoder = codecs.getincrementaldecoder("utf-8")()
    seen = 0
    try:
        with path.open("rb") as f:
            while chunk := f.read(1 << 20):
                seen += len(chunk)
                decoder.decode(chunk, final=False)
                if limit is not None and seen >= limit:
                    return "utf-8-sig"
        decoder.decode(b"", final=True)
    except UnicodeDecodeError:
        return "cp1252"
    return "utf-8-sig"


def _delimiter(path: Path, encoding: str) -> str:
    """Tab for .tsv. For .csv, the separator that splits the first rows into the same number (2 or more) of cells:
    a comma, or a semicolon (the usual in much of Europe), a tab or a bar."""
    if path.suffix.lower() == ".tsv":
        return "\t"
    with path.open("rb") as f:
        head = f.read(65_536).decode(encoding, errors="replace")
    best, width = ",", 1
    for d in _DELIMITERS:
        records: list[list[str]] = []
        for row in csv.reader(io.StringIO(head), delimiter=d):
            if any(c.strip() for c in row):
                records.append(row)
            if len(records) == 6:
                break
        counts = {len(r) for r in records[:5]}
        if len(counts) == 1 and (n := counts.pop()) > width:
            best, width = d, n
    return best


def _rows(path: Path, sheet: str | None = None) -> Iterator[list[str]]:
    """The rows of the file as text. A row with nothing in it is skipped (blank lines, empty spreadsheet rows)."""
    ext = path.suffix.lower()
    if ext in (".csv", ".tsv"):
        encoding = _encoding(path)  # read once: telling the encoding can mean decoding the whole file
        with path.open(newline="", encoding=encoding, errors="replace") as f:
            for row in csv.reader(f, delimiter=_delimiter(path, encoding)):
                if any(c.strip() for c in row):
                    yield row
    else:
        from openpyxl import load_workbook

        try:
            wb = load_workbook(path, read_only=True, data_only=True)
        except zipfile.BadZipFile:
            raise ValueError(f"{path.name} is not a valid .xlsx workbook: it is damaged, or it is another format "
                             "saved with an .xlsx name") from None
        try:
            if sheet is not None and sheet not in wb.sheetnames:
                raise ValueError(f"no sheet {sheet!r}; sheets are: {', '.join(wb.sheetnames)}")
            ws = wb[sheet] if sheet is not None else wb.worksheets[0]
            for row in ws.iter_rows(values_only=True):
                cells = ["" if v is None else str(v) for v in row]
                if any(c.strip() for c in cells):
                    yield cells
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


def _ungrouped(q: str) -> str:
    """SQL for column `q` with its digit-grouping commas removed."""
    return f"CASE WHEN regexp_matches({q}, '{GROUPED}') THEN replace({q}, ',', '') ELSE {q} END"


def _number(v: str) -> float | None:
    if re.match(r"^\s*[+-]?0\d", v) or "_" in v:  # "00501", "2024_01": codes (zip, period), not quantities
        return None
    try:
        n = float(v.replace(",", "") if re.match(GROUPED, v) else v)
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


def is_big(path: Path) -> bool:
    return path.suffix.lower() in (".csv", ".tsv") and path.stat().st_size > BIG_FILE_BYTES


def summarize(path: Path, scrub: bool = True, found: list[str] | None = None, cache_dir: Path | None = None) -> str:
    """Markdown summary used for indexing. Only the first rows and per-column statistics are included."""
    if is_big(path):
        return _summarize_big(path, scrub, found, cache_dir)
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
    low: list[float | None] = [None] * len(cols)  # each column's smallest and largest number, kept as read (a
    high: list[float | None] = [None] * len(cols)  # big file's numbers are never all held in memory)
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
                lo, hi = low[i], high[i]
                low[i] = num if lo is None or num < lo else lo
                high[i] = num if hi is None or num > hi else hi
    lines = [f"Table with {n} rows and {len(cols)} columns.", "", f"{level} Columns", ""]
    for i, c in enumerate(cols):
        if low[i] is not None and not non_numeric[i]:
            detail = f"numeric, min {low[i]:g}, max {high[i]:g}"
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
    if sheet is not None and sheet_names(path)[:1] == [sheet]:
        sheet = None  # the first sheet named or not is one table: one copy, not two (the upload builds it named)
    st = path.stat()
    who = hashlib.sha256(f"{path.resolve()}|{sheet or ''}".encode()).hexdigest()[:16]
    state = hashlib.sha256(f"{CACHE_VERSION}|{int(scrub)}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:12]
    return cache_dir / f"{who}-{state}.parquet"


def _meta_file(cache: Path) -> Path:
    return cache.with_suffix(".json")


def cache_info(cache: Path) -> dict[str, Any]:
    """How a cache was built: {"mode": "cells" | "columns", "masked_columns": [...], "secret_kinds": [...]}."""
    try:
        info: dict[str, Any] = json.loads(_meta_file(cache).read_text())
        return info
    except (OSError, ValueError):
        return {"mode": "cells", "masked_columns": [], "secret_kinds": []}


def _ensure_profile(cache: Path, folder: Path) -> dict[str, Any]:
    """What a correct query must handle in this table, measured over every row (tables_profile.py), worked out once
    per cache and kept in its info file. A profile that failed is kept too (with its reason), so a table that cannot
    be profiled is not read again on every call; it shows no notes."""
    info = cache_info(cache)
    found = info.get("profile")
    if isinstance(found, dict) and found.get("v") == PROFILE_VERSION:
        return found
    with _heavy_slot(folder):
        info = cache_info(cache)
        found = info.get("profile")
        if isinstance(found, dict) and found.get("v") == PROFILE_VERSION:  # another process made it while we waited
            return found
        scratch = Path(tempfile.mkdtemp(dir=folder, prefix=".profile-"))
        try:
            prof: dict[str, Any] = {"v": PROFILE_VERSION, **_run_watched(
                [sys.executable, "-I", str(PROFILER)],
                {"file": str(cache), "memory_limit": PROFILE_MEMORY, "threads": BUILD_THREADS,
                 "temp_dir": str(scratch)},
                timeout=PROFILE_TIMEOUT_SECONDS, max_rss_mb=MAX_BUILD_RSS_MB, what="the data profile")}
        except QueryError as exc:
            prof = {"v": PROFILE_VERSION, "error": str(exc)[:300]}
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        meta = _meta_file(cache)
        if meta.exists():  # the cache may have been deleted meanwhile (the file was replaced or removed)
            tmp = meta.with_name(f".{meta.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps({**info, "profile": prof}))
            os.replace(tmp, meta)
        return prof


def _n(v: Any) -> str:
    return f"{v:,}" if isinstance(v, int) else str(v)


def data_notes(prof: dict[str, Any]) -> list[str]:
    """The profile as short notes a person or a model reads before writing a query: values written as text that need
    cleaning, dates in several formats, missing values, repeated keys, and the values of short columns."""
    rows = int(prof.get("rows") or 0)
    out: list[str] = []
    for c in prof.get("columns") or []:
        name, filled = c["name"], int(c.get("filled") or 0)
        bits: list[str] = []
        if c.get("kind") == "number":
            bits.append("numbers stored as text")
            sep = int(c.get("numbers") or 0) - int(c.get("plain_numbers") or 0)
            if sep:
                ex = ", ".join(f'"{v}"' for v, _ in (c.get("written_with_separators") or [])[:2])
                bits.append(f"{_n(sep)} are written with thousands separators or currency signs (e.g. {ex}): remove "
                            "them before converting, or those values are lost")
            bad = filled - int(c.get("empty") or 0) - int(c.get("numbers") or 0)
            if bad > 0:
                ex = ", ".join(f'"{v}" x{_n(k)}' for v, k in (c.get("unreadable") or [])[:3])
                bits.append(f"{_n(bad)} are not numbers ({ex}): treat them as missing")
        elif c.get("kind") == "date":
            forms = c.get("formats") or []
            if len(forms) > 1:
                bits.append(f"dates as text in {len(forms)} formats: "
                            + "; ".join(f'{_n(k)} like "{v}"' for v, k in forms)
                            + ": read each format (e.g. strptime) before comparing or grouping dates")
            elif c.get("min") is not None:
                bits.append(f'dates as text, from {c["min"]} to {c["max"]}')
        if c.get("values"):
            vals = c["values"]
            more = " and more" if len(vals) > 30 else ""
            bits.append(f"{len(vals[:30])} values{more}: "
                        + "; ".join(f"{' '.join(str(v).split())[:40]} {_n(k)}" for v, k in vals[:30]))
            if re.search(r"curr|ccy", name, re.I) and len(vals) > 1:
                bits.append("amounts in different currencies cannot be added together without converting them")
        elif c.get("kind") is None and c.get("min") is not None:
            bits.append(f"from {_n(c['min'])} to {_n(c['max'])}")
        if c.get("repeated") and c["repeated"][0]:
            values, on_rows, *different = c["repeated"]
            said = f"{_n(values)} values appear on more than one row ({_n(on_rows)} rows)"
            if different and different[0] == values:  # every repeat is the same record again, column for column
                bits.append(f"{said}, and those rows are exact copies (the same record listed more than once): "
                            "count each once (SELECT DISTINCT * FROM t first)")
            elif different:
                copies = on_rows - different[0]
                bits.append(f"{said}: " + (f"{_n(copies)} of them are exact copies of another row (remove them with "
                                           "SELECT DISTINCT * FROM t); the others" if copies else "they")
                            + " differ in other columns, so say which row counts")
            else:
                bits.append(f"{said}: repeats may be duplicates; say whether each counts once")
        missing = rows - filled + int(c.get("empty") or 0)
        if missing > 0 and bits:
            bits.append(f"empty in {_n(missing)} rows")
        elif missing > 0:
            bits.append(f"empty in {_n(missing)} of {_n(rows)} rows")
        if bits:
            out.append(f"{name}: " + "; ".join(bits))
    return out


def prepare(path: Path, scrub: bool, cache_dir: Path) -> int:
    """Build a table's query copy and its data profile now (at upload), so the first question about it does not wait
    for them. Returns how many tables (sheets) were prepared."""
    sheets: list[str | None] = [*sheet_names(path)] or [None]
    done = 0
    for sheet in sheets:
        if _has_rows(path, sheet):
            _ensure_profile(_ensure_cache(path, sheet, scrub, cache_dir), cache_dir)
            done += 1
    return done


def _duck(scratch: Path) -> duckdb.DuckDBPyConnection:
    """An in-memory DuckDB with a memory cap, few threads, and disk spilling for the build process."""
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{BUILD_MEMORY}'")
    con.execute(f"SET threads={BUILD_THREADS}")
    con.execute("SET preserve_insertion_order=false")  # row order in the cache does not matter; saves a lot of memory
    con.execute(f"SET temp_directory={_lit(str(scratch / '.duck-tmp'))}")
    return con


def _typed_select(con: duckdb.DuckDBPyConnection, cols: list[str], table: str = "raw",
                  masked: frozenset[str] = frozenset(), typed: bool = True) -> str:
    """The SELECT list that types and masks the columns of `table` (all text, read as VARCHAR). A column is
    numeric only if EVERY value in `table` is (leading zeros mean a code such as a zip, so it stays text); whole
    numbers become BIGINT, the rest DOUBLE. Masked columns are replaced by a marker."""
    live = [c for c in cols if c not in masked]
    row: tuple[Any, ...] = ()
    if typed and live:
        parts = []
        for c in live:
            q = f'"{c}"'
            num = f"TRY_CAST({_ungrouped(q)} AS DOUBLE)"
            ok = (f"{num} IS NOT NULL AND isfinite({num}) AND NOT regexp_matches({q}, '^\\s*[+-]?0\\d')"
                  f" AND NOT contains({q}, '_')")  # leading zero or "_": a code (zip, "2024_01"), not a quantity
            parts.append(f"count({q}), count(CASE WHEN {ok} THEN 1 END), "
                         f"count(CASE WHEN {ok} AND {num} = floor({num}) AND abs({num}) < 9e15 THEN 1 END)")
        row = con.execute("SELECT " + ", ".join(parts) + f" FROM {table}").fetchone() or ()
    stats = {c: row[3 * i: 3 * i + 3] for i, c in enumerate(live)} if row else {}
    select = []
    for c in cols:
        q = f'"{c}"'
        if c in masked:
            select.append(f"'[REDACTED]' AS {q}")
            continue
        n, numeric, whole = stats.get(c, (0, 0, 0))
        if n and numeric == n:
            kind = "BIGINT" if whole == n else "DOUBLE"
            select.append(f"CAST({_ungrouped(q)} AS {kind}) AS {q}")
        else:
            select.append(q)
    return ", ".join(select)


def build_small(path: Path, sheet: str | None, scrub: bool, dest: Path) -> dict[str, Any]:
    """Stream the file through the Python redactor (cell by cell), then type it and write Parquet."""
    it = _rows(path, sheet)
    header = next(it, None)
    if not header:
        raise ValueError("the table is empty")
    cols = _clean_columns(header)
    found: list[str] = []
    it = _scrubbed(it, cols, found) if scrub else it
    with tempfile.NamedTemporaryFile("w", dir=dest.parent, suffix=".csv", newline="", delete=False,
                                     encoding="utf-8") as raw_csv:
        os.chmod(raw_csv.name, 0o600)
        writer = csv.writer(raw_csv)
        width = len(cols)
        for row in it:
            writer.writerow((row + [""] * width)[:width])  # ragged rows: pad short ones, cut long ones
    con = _duck(dest.parent)
    try:
        if Path(raw_csv.name).stat().st_size == 0:  # a header and no rows: a table with columns and nothing in them
            empty = ", ".join(f'CAST(NULL AS VARCHAR) AS "{c}"' for c in cols)
            con.execute(f"COPY (SELECT {empty} WHERE false) TO {_lit(str(dest))} (FORMAT parquet)")
            return {"mode": "cells", "masked_columns": [], "secret_kinds": sorted(set(found))}
        spec = ", ".join(f"'{c}': 'VARCHAR'" for c in cols)
        con.execute(f"CREATE VIEW raw AS SELECT * FROM read_csv({_lit(raw_csv.name)}, header=false, "
                    f"columns={{{spec}}}, quote='\"', escape='\"', nullstr='', all_varchar=true)")
        con.execute(f"COPY (SELECT {_typed_select(con, cols)} FROM raw) TO {_lit(str(dest))} (FORMAT parquet)")
    finally:
        con.close()
        with contextlib.suppress(OSError):
            os.unlink(raw_csv.name)
    return {"mode": "cells", "masked_columns": [], "secret_kinds": sorted(set(found))}


def _mask_plan(con: duckdb.DuckDBPyConnection, cols: list[str]) -> tuple[frozenset[str], list[str]]:
    """Which columns of a big file to mask: named like a secret, or showing a credential in a random sample."""
    masked: set[str] = set()
    kinds: list[str] = []
    for c in cols:
        if SECRET_COLUMN.search(c):
            masked.add(c)
            kinds.append("secret-named column")
    for row in con.execute(f"SELECT * FROM sample LIMIT {SAMPLE_SCAN_ROWS}").fetchall():
        for i, v in enumerate(row):
            if v and cols[i] not in masked:
                hits: list[str] = []
                _scrub(cols[i], v, hits)
                if hits:
                    masked.add(cols[i])
                    kinds.extend(hits)
    return frozenset(masked), kinds


def build_big(path: Path, scrub: bool, dest: Path) -> dict[str, Any]:
    """Convert a big CSV/TSV with DuckDB at disk speed. Secrets are masked per column (see the module doc)."""
    first = _rows(path)
    header = next(first, None)
    first.close()  # type: ignore[attr-defined]
    if not header:
        raise ValueError("the table is empty")
    cols = _clean_columns(header)
    delim = _delimiter(path, "latin-1")  # a big file is never decoded whole to tell its encoding
    names = "[" + ", ".join(_lit(c) for c in cols) + "]"
    named = ", ".join(f'"{c}"' for c in cols)  # a row with extra cells must not add columns to the sample
    # Attempts, cheapest first. The fast parallel strict reader handles quoted line breaks in cells. A file with ragged
    # rows needs null_padding, which DuckDB cannot combine with parallel reading, so that one runs on a single thread.
    # A file that is not UTF-8 (an older Windows export) is read again as latin-1.
    attempts = [(None, False), (None, True), ("latin-1", False), ("latin-1", True)]
    i = 0
    while i < len(attempts):
        encoding, padded = attempts[i]
        con = _duck(dest.parent)
        try:
            extra = ", null_padding=true, parallel=false" if padded else ""
            extra += f", encoding={_lit(encoding)}" if encoding else ""
            con.execute(f"CREATE VIEW raw AS SELECT * FROM read_csv({_lit(str(path))}, header=true, names={names}, "
                        f"all_varchar=true, delim={_lit(delim)}, quote='\"', escape='\"', nullstr=''{extra})")
            con.execute(f"CREATE TABLE sample AS SELECT {named} FROM raw USING SAMPLE {TYPE_SAMPLE_ROWS} ROWS")
            masked, kinds = _mask_plan(con, cols) if scrub else (frozenset(), [])
            out = f"TO {_lit(str(dest))} (FORMAT parquet, COMPRESSION zstd)"
            try:  # types come from the random sample; a later value that does not fit makes the cast fail loudly
                con.execute(f"COPY (SELECT {_typed_select(con, cols, 'sample', masked)} FROM raw) {out}")
            except duckdb.ConversionException:
                con.execute(f"COPY (SELECT {_typed_select(con, cols, 'sample', masked, typed=False)} FROM raw) {out}")
            break
        except duckdb.InvalidInputException as exc:  # a CSV structure or encoding error: read it again, tolerantly
            text = str(exc).lower()
            i = 2 if encoding is None and ("utf-8" in text or "unicode" in text) else i + 1
            if i >= len(attempts):
                raise
        finally:
            con.close()
    return {"mode": "columns", "masked_columns": sorted(masked), "secret_kinds": sorted(set(kinds))}


def _ensure_cache(path: Path, sheet: str | None, scrub: bool, cache_dir: Path) -> Path:
    size = path.stat().st_size
    big = is_big(path)
    if size > MAX_TABLE_BYTES or (path.suffix.lower() == ".xlsx" and size > MAX_XLSX_BYTES):
        raise ValueError(f"{path.name} is too large to query ({size // 1_000_000} MB); split or convert it first")
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(cache_dir, 0o700)
    dest = _cache_file(path, sheet, scrub, cache_dir)
    if dest.exists() and _meta_file(dest).exists():
        return dest
    with _heavy_slot(cache_dir):
        if dest.exists() and _meta_file(dest).exists():  # another process built it while we waited
            return dest
        tmp = Path(tempfile.mkdtemp(dir=cache_dir, prefix=".build-"))
        try:
            built = tmp / dest.name
            try:
                info = _run_watched(
                    [sys.executable, "-m", "rag.tables_build"],
                    {"path": str(path), "sheet": sheet, "scrub": scrub, "dest": str(built), "big": big},
                    timeout=BUILD_TIMEOUT_SECONDS, max_rss_mb=MAX_BUILD_RSS_MB, what="the conversion",
                    env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
            except QueryError as exc:
                if str(exc).startswith("the conversion"):
                    raise
                raise QueryError(f"{path.name} could not be read as a table: {exc}") from None
            os.replace(built, dest)
            _meta_file(dest).write_text(json.dumps({**info, "source": str(path.resolve())}))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.rmtree(cache_dir / ".duck-tmp", ignore_errors=True)
    for old in cache_dir.glob(f"{dest.name.split('-')[0]}-*"):  # the file changed: drop its older caches
        if old.stem != dest.stem:
            with contextlib.suppress(OSError):
                old.unlink()
    return dest


def forget(path: Path, cache_dir: Path) -> int:
    """Delete every cached copy (Parquet) of this file's data: the cache is a full copy of the table. Call it before the
    file itself is removed. Returns how many were deleted."""
    if not cache_dir.is_dir():
        return 0
    sheets: list[str | None] = [None]
    with contextlib.suppress(Exception):  # a damaged workbook has no sheets to name; the source check below still works
        sheets += sheet_names(path)
    prefixes = {hashlib.sha256(f"{path.resolve()}|{s or ''}".encode()).hexdigest()[:16] for s in sheets}
    gone = 0
    for parquet in cache_dir.glob("*.parquet"):
        try:
            source = json.loads(_meta_file(parquet).read_text()).get("source")
        except (OSError, ValueError):
            source = None
        if parquet.name.split("-")[0] in prefixes or source == str(path.resolve()):
            parquet.unlink(missing_ok=True)
            _meta_file(parquet).unlink(missing_ok=True)
            gone += 1
    return gone


def _plain(v: Any) -> Any:
    """JSON-friendly value."""
    if v is None or isinstance(v, bool | int | str):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else str(v)
    if isinstance(v, Decimal):
        return float(v)
    return str(v)


def _scan_note(name: str, info: dict[str, Any]) -> str | None:
    if info["mode"] != "columns":
        return None
    masked = ", ".join(info["masked_columns"]) or "none found"
    return (f"{name}: a large file, so secrets were masked per column, not cell by cell "
            f"(masked columns: {masked})")


# ---------------------------------------------------------------------------------- big-file summary
def _summarize_big(path: Path, scrub: bool, found: list[str] | None, cache_dir: Path | None) -> str:
    with contextlib.ExitStack() as stack:
        folder = cache_dir or Path(stack.enter_context(tempfile.TemporaryDirectory()))
        cache = _ensure_cache(path, None, scrub, folder)
        info = cache_info(cache)
        if found is not None:
            found.extend(info["secret_kinds"])
        con = _duck(folder)
        stack.callback(con.close)
        con.execute(f"CREATE VIEW t AS SELECT * FROM read_parquet({_lit(str(cache))})")
        cols = con.execute("DESCRIBE t").fetchall()
        n = (con.execute("SELECT count(*) FROM t").fetchone() or (0,))[0]
        lines = [f"# {path.name}", "", f"Table with {n} rows and {len(cols)} columns.", "", "## Columns", ""]
        masked = set(info["masked_columns"])
        for name, typ, *_ in cols:
            q = f'"{name}"'
            if name in masked:
                detail = "masked (looks like a secret)"
            elif typ in ("BIGINT", "DOUBLE"):
                lo, hi = con.execute(f"SELECT min({q}), max({q}) FROM t").fetchone() or (None, None)
                detail = f"numeric, min {lo:g}, max {hi:g}" if lo is not None else "numeric, no values"
            else:
                distinct = (con.execute(f"SELECT approx_count_distinct({q}) FROM t").fetchone() or (0,))[0]
                ex = [r[0] for r in con.execute(f"SELECT DISTINCT {q} FROM (SELECT {q} FROM t LIMIT 10000) "
                                                f"WHERE {q} IS NOT NULL ORDER BY 1 LIMIT 5").fetchall()]
                detail = f"text, about {distinct} distinct values" + (f", e.g. {', '.join(map(str, ex))}" if ex else "")
            lines.append(f"- `{name}`: {detail}")
        sample = con.execute(f"SELECT * FROM t LIMIT {SAMPLE_ROWS}").fetchall()
        names = [c[0] for c in cols]
        lines += ["", "## Sample rows", "", "| " + " | ".join(names) + " |", "|" + "---|" * len(names)]
        lines += ["| " + " | ".join(str(_plain(v)).replace("|", "/") for v in r) + " |" for r in sample]
        note = _scan_note(path.name, info)
        if note:
            lines += ["", f"Note: {note}."]
        return "\n".join(lines)


# ---------------------------------------------------------------------------------- querying
class QueryError(Exception):
    """The query was refused, failed, or was stopped for using too much time or memory."""


def _rss_mb(pid: int) -> float:
    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True,
                             timeout=5, check=False).stdout.strip()
        return int(out) / 1024 if out else 0.0
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return 0.0


def reason(exc: BaseException) -> str:
    """One short, readable line for a failure: the first line of the message, without file paths or SQL echoes."""
    text = str(exc).strip() or type(exc).__name__
    first = next((ln.strip() for ln in text.splitlines() if ln.strip()), text)
    first = re.sub(r"^(Invalid Input Error|Conversion Error|IO Error|Parser Error|Binder Error|Catalog Error):\s*",
                   "", first)
    if "CSV Error" in first:
        hints = ("not utf-8", "Expected Number of Columns", "Possible fixes")
        why = next((ln.strip() for ln in text.splitlines()[1:] if any(h in ln for h in hints)), "")
        first = "the file could not be read as a CSV" + (f" ({why[:140]})" if why else f" ({first[:100]})")
    return first[:300]


def _run_watched(cmd: list[str], request: dict[str, Any], *, timeout: float, max_rss_mb: float, what: str,
                 env: dict[str, str] | None = None) -> dict[str, Any]:
    """Run a helper process with a JSON request on stdin and a JSON reply on stdout; kill it if it runs too long
    or its memory grows past `max_rss_mb`."""
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, env=env)
    box: dict[str, tuple[str, str]] = {}
    thread = threading.Thread(target=lambda: box.update(out=proc.communicate(json.dumps(request))), daemon=True)
    thread.start()
    started = time.monotonic()
    stopped = ""
    while thread.is_alive():
        thread.join(0.1)
        if not thread.is_alive():
            break
        if time.monotonic() - started > timeout:
            stopped = f"it ran longer than {timeout:g} seconds"
        elif _rss_mb(proc.pid) > max_rss_mb:
            stopped = f"it used more than {max_rss_mb:g} MB of memory"
        if stopped:
            proc.kill()
            thread.join()
            raise QueryError(f"{what} was stopped: {stopped}")
    stdout, stderr = box.get("out", ("", ""))
    if proc.returncode != 0 or not stdout:
        error_line = re.compile(r"^\w+(\.\w+)*(Error|Exception)\b")
        last = next((ln for ln in reversed(stderr.strip().splitlines()) if error_line.match(ln)), "")
        raise QueryError(f"{what} failed: {last[:300] or 'the helper process stopped without a result'}")
    result: dict[str, Any] = json.loads(stdout)
    if "error" in result:
        raise QueryError(result["error"])
    return result


def _run_worker(request: dict[str, Any]) -> dict[str, Any]:
    try:
        return _run_watched([sys.executable, "-I", str(WORKER)], request, timeout=QUERY_TIMEOUT_SECONDS,
                            max_rss_mb=MAX_QUERY_RSS_MB, what="the query")
    except QueryError as exc:
        if "was stopped" in str(exc):
            raise QueryError(f"{exc}; aggregate or filter more") from exc
        raise


@contextlib.contextmanager
def _heavy_slot(folder: Path) -> Iterator[None]:
    """Only ONE conversion or query process runs at a time per cache folder (the app uses one, data/tables; the lock
    file works across processes), so the total memory the table engine can use is one cap, not several: that is what
    keeps a small VM alive."""
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / ".heavy.lock", "w") as fh:
        deadline = time.monotonic() + HEAVY_LOCK_WAIT_SECONDS
        while True:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise QueryError("the table engine is busy (another conversion or query is running); "
                                     "try again shortly") from None
                time.sleep(0.2)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


@dataclass(frozen=True)
class TableRef:
    """One file (and worksheet) exposed to a query as a table."""

    path: Path
    sheet: str | None = None
    name: str | None = None


def table_names(refs: Sequence[TableRef]) -> list[str]:
    """SQL-safe, unique table names: the given name, else the file name (`orders.csv` -> `orders`)."""
    names: list[str] = []
    for ref in refs:
        base = ref.name or _clean_columns([ref.path.stem])[0]
        if ref.name is None and ref.sheet:
            base = f"{base}_{_clean_columns([ref.sheet])[0]}"
        name, k = base, 1
        while name in names:
            k += 1
            name = f"{base}_{k}"
        names.append(name)
    return names


def query_many(refs: Sequence[TableRef], sql: str, limit: int = MAX_QUERY_ROWS, scrub: bool = True,
               cache_dir: Path | None = None) -> dict[str, Any]:
    """Run ONE read-only SELECT over several files at once (joins work); each file is a table (see table_names)."""
    if not refs or len(refs) > MAX_FILES_PER_QUERY:
        raise ValueError(f"give between 1 and {MAX_FILES_PER_QUERY} files")
    names = table_names(refs)
    with contextlib.ExitStack() as stack:
        folder = cache_dir or Path(stack.enter_context(tempfile.TemporaryDirectory()))
        caches = [_ensure_cache(r.path, r.sheet, scrub, folder) for r in refs]
        with _heavy_slot(folder):
            result = _run_worker({"tables": {n: str(c) for n, c in zip(names, caches, strict=True)}, "sql": sql,
                                  "limit": limit, "memory_limit": MEMORY_LIMIT, "threads": QUERY_THREADS,
                                  "max_cell_chars": MAX_CELL_CHARS})
    result["tables"] = names
    notes = [n for n in (_scan_note(nm, cache_info(c)) for nm, c in zip(names, caches, strict=True)) if n]
    if notes:
        result["notes"] = notes
    return result


_SEPARATORS = frozenset(" \t\r\n,;|\"'")


def _has_rows(path: Path, sheet: str | None) -> bool:
    """Whether the file (or sheet) holds any cell with text. For a CSV this stops at the first such line, without
    telling the encoding first (which can mean reading the whole file)."""
    if path.suffix.lower() in (".csv", ".tsv"):
        with path.open(encoding="latin-1") as f:  # latin-1 decodes any byte: only "is anything there" matters
            return any(not _SEPARATORS.issuperset(line) for line in f)
    return next(_rows(path, sheet), None) is not None


def query(
    path: Path, sql: str, limit: int = MAX_QUERY_ROWS, scrub: bool = True, sheet: str | None = None,
    cache_dir: Path | None = None,
) -> dict[str, object]:
    """Run ONE read-only SELECT over a whole file or worksheet (default: the first), exposed as a table `t`."""
    if not _has_rows(path, sheet):
        return {"columns": [], "rows": [], "truncated": False}
    result = query_many([TableRef(path, sheet, "t")], sql, limit, scrub, cache_dir)
    result.pop("tables", None)
    return result


def describe(
    path: Path, scrub: bool = True, sheet: str | None = None, cache_dir: Path | None = None
) -> dict[str, object]:
    """Column names and types, row count and the first rows: what an agent needs to write a correct query."""
    sheets = sheet_names(path)
    if not _has_rows(path, sheet):
        return {"sheets": sheets, "columns": [], "rows": 0, "sample": [],
                "note": "The file (or this sheet) has no header and no rows, so there is nothing to query."}
    with contextlib.ExitStack() as stack:
        folder = cache_dir or Path(stack.enter_context(tempfile.TemporaryDirectory()))
        cache = _ensure_cache(path, sheet, scrub, folder)
        info = cache_info(cache)
        con = _duck(folder)
        stack.callback(con.close)
        con.execute(f"CREATE VIEW t AS SELECT * FROM read_parquet({_lit(str(cache))})")
        cols = [{"name": r[0], "type": r[1]} for r in con.execute("DESCRIBE t").fetchall()]
        count = con.execute("SELECT count(*) FROM t").fetchone()
        sample = con.execute(f"SELECT * FROM t LIMIT {SAMPLE_ROWS}").fetchall()
        out: dict[str, object] = {
            "sheets": sheets, "sheet": sheet or (sheets[0] if sheets else None), "columns": cols,
            "rows": int(count[0]) if count else 0, "sample": [[_plain(v) for v in r] for r in sample],
            "secret_scan": info["mode"], "masked_columns": info["masked_columns"]}
        con.close()
        notes = data_notes(_ensure_profile(cache, folder))
        if notes:
            out["data_notes"] = notes  # measured over every row: what a correct query must handle
        return out
