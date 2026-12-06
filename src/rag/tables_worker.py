"""Runs ONE user-written SQL query against a table cache, as a SEPARATE PROCESS started by `rag.tables`.

Why a process: DuckDB's own memory limit does not cover everything (a single `range(100000000)` list grows the
process to ~10 GB), and a query cannot be interrupted from outside reliably. Run here, the parent watches this
process's memory and time and simply kills it when it goes over, so one bad query from a model cannot take the
server down. Started with `python -I`: standard library plus duckdb only.

stdin : {cache, sql, limit, memory_limit, threads, max_cell_chars}
stdout: {columns, rows, truncated}  or  {error}
"""

from __future__ import annotations

import json
import math
import sys
from decimal import Decimal
from typing import Any

import duckdb


def plain(v: Any, max_chars: int) -> Any:
    if v is None or isinstance(v, bool | int):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else str(v)
    if isinstance(v, Decimal):
        return float(v)
    s = v if isinstance(v, str) else str(v)
    return s if len(s) <= max_chars else s[:max_chars] + f"... [{len(s)} characters, cut]"


def main() -> int:
    req = json.load(sys.stdin)
    try:
        con = duckdb.connect(req["cache"], read_only=True)
        con.execute(f"SET memory_limit='{req['memory_limit']}'")
        con.execute(f"SET threads={int(req['threads'])}")
        con.execute("SET enable_external_access=false")  # no files, no network, no extensions
        con.execute("SET lock_configuration=true")  # and the query cannot switch that back on
        statements = con.extract_statements(req["sql"])
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            raise ValueError("only a single SELECT statement is allowed")
        cur = con.execute(req["sql"])
        names = [d[0] for d in cur.description or []]
        limit = int(req["limit"])
        rows = cur.fetchmany(limit + 1)
        cell = int(req["max_cell_chars"])
        json.dump({"columns": names, "rows": [[plain(v, cell) for v in r] for r in rows[:limit]],
                   "truncated": len(rows) > limit}, sys.stdout)
    except Exception as exc:
        json.dump({"error": f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"}, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
