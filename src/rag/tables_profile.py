"""Profiles ONE table cache (Parquet) as a SEPARATE PROCESS started by `rag.tables`: what in the data a correct query
must handle, measured over every row, not read off the first five.

Why: a person who opens a messy table sees at once that some amounts are written "4,618.44", that "N/A" means missing,
that ids repeat and that amounts come in several currencies. A model that sees the first rows does not, and either
spends its lookups finding out or writes a query that silently drops values. The profile is worked out once per file
(it reads every row) and kept beside the cache. Run as a process for the same reason as the query worker: its memory
and time are watched and it is killed past the caps. Started with `python -I`: standard library plus duckdb only.

stdin : {file, memory_limit, threads, temp_dir}
stdout: {rows, columns: [{name, type, filled, empty?, distinct, kind?, ...}]}  or  {error}
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections.abc import Sequence
from decimal import Decimal
from typing import Any

import duckdb

SAMPLE = 200_000  # rows read to decide what each text column holds; the counts are then made over every row
SHORT = 30  # a column with at most this many different values has its values listed
MOSTLY = 0.8  # share of a text column's filled values that must read as numbers to call it a number column
HALF = 0.5  # share that must read as dates (the rest are usually the same dates written another way)
FORMATS = 5
EXAMPLES = 3
SIGNS = r"[\s$€£¥₹]"  # spaces and currency signs, removed before reading a number
# commas that group digits (1,234 / 1,234.5 / 1,00,000): only these are removed before a number is read. A decimal
# comma ("12,50") is left alone, so that value is not a number here and the column stays text in the table
GROUPED = r"^\s*[+-]?\d{1,3}(,\d{2,3})*,\d{3}(\.\d+)?\s*$"


def number(c: str) -> str:
    """SQL: column `c` read as a number, or NULL (signs and spaces dropped, then digit-grouping commas)."""
    bare = f"regexp_replace({c}, {lit(SIGNS)}, '', 'g')"
    grouped = f"regexp_matches({bare}, {lit(GROUPED)})"
    # a value with "_" is a code ("2024_01"): the cast would read it as 202401
    return (f"CASE WHEN contains({c}, '_') THEN NULL ELSE "
            f"try_cast(CASE WHEN {grouped} THEN replace({bare}, ',', '') ELSE {bare} END AS DOUBLE) END")


def q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def lit(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def plain(v: Any) -> Any:
    if v is None or isinstance(v, bool | int):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else str(v)
    if isinstance(v, Decimal):
        return float(v)
    s = str(v)
    return s if len(s) <= 60 else s[:60] + "…"


def own_key(name: str) -> bool:
    """The first column named like an id: usually the row's own key, so a repeat is a duplicate row (a customer_id
    further along in an orders table repeats by design and is not checked)."""
    return bool(re.search(r"(^|_)(id|key|code|number|no)$", name.lower()))


def profile(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    cols = [(r[0], str(r[1])) for r in con.execute("DESCRIBE t").fetchall()]
    rows = int(con.execute("SELECT count(*) FROM t").fetchall()[0][0])
    text = [n for n, ty in cols if ty == "VARCHAR"]
    # 1. on a sample: which text columns hold numbers, which hold dates
    kind: dict[str, str] = {}
    if text and rows:
        parts = []
        for n in text:
            c = q(n)
            parts += [f"count(nullif(trim({c}), ''))",
                      f"count({number(c)})",
                      f"count(try_cast({c} AS TIMESTAMP))"]
        got = con.execute(f"SELECT {', '.join(parts)} FROM (SELECT * FROM t USING SAMPLE {SAMPLE} ROWS)").fetchall()[0]
        for i, n in enumerate(text):
            filled, num, date = got[3 * i: 3 * i + 3]
            if filled and num >= MOSTLY * filled:
                kind[n] = "number"
            elif filled and date >= HALF * filled:
                kind[n] = "date"
    # 2. one pass over every row
    parts, keys = [], []
    for n, ty in cols:
        c = q(n)
        parts += [f"count({c})", f"approx_count_distinct({c})"]
        keys += [(n, "filled"), (n, "distinct")]
        if ty == "VARCHAR":
            parts.append(f"count(*) FILTER (WHERE {c} IS NOT NULL AND trim({c}) = '')")
            keys.append((n, "empty"))
        if kind.get(n) == "number":
            parts += [f"count(try_cast({c} AS DOUBLE))",
                      f"count({number(c)})"]
            keys += [(n, "plain_numbers"), (n, "numbers")]
        elif kind.get(n) == "date":
            parts += [f"count(try_cast({c} AS TIMESTAMP))", f"min(try_cast({c} AS TIMESTAMP))",
                      f"max(try_cast({c} AS TIMESTAMP))"]
            keys += [(n, "dates"), (n, "min"), (n, "max")]
        elif ty != "VARCHAR" and not ty.startswith(("STRUCT", "LIST", "MAP")) and ty != "BOOLEAN":
            parts += [f"min({c})", f"max({c})"]
            keys += [(n, "min"), (n, "max")]
    whole: Sequence[Any] = con.execute(f"SELECT {', '.join(parts)} FROM t").fetchall()[0] if rows \
        else [None] * len(parts)
    out: dict[str, dict[str, Any]] = {n: {"name": n, "type": ty} for n, ty in cols}
    for (n, k), v in zip(keys, whole, strict=True):
        out[n][k] = plain(v)
    # 3. what needs a closer look, with examples
    for i, (n, _ty) in enumerate(cols):
        c, col = q(n), out[n]
        if n in kind:
            col["kind"] = kind[n]
        if kind.get(n) == "number":
            col["written_with_separators"] = [[plain(v), k] for v, k in con.execute(
                f"SELECT {c}, count(*) k FROM t WHERE try_cast({c} AS DOUBLE) IS NULL AND {number(c)} IS NOT NULL "
                f"GROUP BY 1 ORDER BY k DESC LIMIT {EXAMPLES}"
            ).fetchall()]
        if kind.get(n) == "number":
            col["unreadable"] = [[plain(v), k] for v, k in con.execute(
                f"SELECT {c}, count(*) k FROM t WHERE trim({c}) <> '' AND {number(c)} IS NULL "
                f"GROUP BY 1 ORDER BY k DESC LIMIT {EXAMPLES}").fetchall()]
        if kind.get(n) == "date":  # how the dates are written: digits as 9, words as a ("Jul 06, 2024" is "a 99, 9999")
            shape = f"regexp_replace(regexp_replace({c}, '[0-9]', '9', 'g'), '[A-Za-z]+', 'a', 'g')"
            col["formats"] = [[plain(v), k] for _, k, v in con.execute(
                f"SELECT {shape} s, count(*) k, max({c}) FROM t WHERE trim({c}) <> '' GROUP BY 1 ORDER BY k DESC "
                f"LIMIT {FORMATS}").fetchall()]
        if i == 0 and own_key(n) and col.get("filled"):
            dup = con.execute(f"SELECT count(*), sum(k) FROM (SELECT count(*) k FROM t WHERE {c} IS NOT NULL "
                              f"GROUP BY {c} HAVING count(*) > 1)").fetchall()[0]
            col["repeated"] = [int(dup[0] or 0), int(dup[1] or 0)]
            if dup[0]:  # how many different rows those repeats hold: as many as repeated values means exact copies
                col["repeated"].append(int(con.execute(
                    f"SELECT count(*) FROM (SELECT DISTINCT * FROM t WHERE {c} IN "
                    f"(SELECT {c} FROM t GROUP BY {c} HAVING count(*) > 1))").fetchall()[0][0]))
        elif n not in kind and (col.get("distinct") or 0) <= SHORT and col.get("filled"):
            col["values"] = [[plain(v), k] for v, k in con.execute(
                f"SELECT {c}, count(*) k FROM t WHERE {c} IS NOT NULL GROUP BY 1 ORDER BY k DESC, 1 "
                f"LIMIT {SHORT + 1}").fetchall()]
    return {"rows": rows, "columns": list(out.values())}


def main() -> int:
    req = json.load(sys.stdin)
    try:
        con = duckdb.connect()
        con.execute(f"SET memory_limit='{req['memory_limit']}'")
        con.execute(f"SET threads={int(req['threads'])}")
        con.execute(f"SET temp_directory={lit(req['temp_dir'])}")  # big GROUP BYs spill to disk, not to memory
        con.execute(f"CREATE VIEW t AS SELECT * FROM read_parquet({lit(req['file'])})")
        json.dump(profile(con), sys.stdout)
    except Exception as exc:
        json.dump({"error": f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"}, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
