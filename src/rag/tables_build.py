"""Builds ONE table cache (Parquet) as a SEPARATE PROCESS started by `rag.tables`.

Why a process: converting a big file is the heaviest thing the system does. Run here, the parent watches this
process's memory and kills it past a hard cap, so a conversion can never take down the server (or a small VM).
Reports its own peak memory so the number is measured, not assumed.

stdin : {path, sheet, scrub, dest, big}
stdout: {mode, masked_columns, secret_kinds, peak_mb}
"""

from __future__ import annotations

import json
import resource
import sys
from pathlib import Path

from rag import tables


def main() -> int:
    req = json.load(sys.stdin)
    path, dest = Path(req["path"]), Path(req["dest"])
    try:
        if req["big"]:
            info = tables.build_big(path, bool(req["scrub"]), dest)
        else:
            info = tables.build_small(path, req.get("sheet"), bool(req["scrub"]), dest)
    except Exception as exc:  # noqa: BLE001 - a short reason for the person, not the tail of a traceback
        json.dump({"error": tables.reason(exc)}, sys.stdout)
        return 0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    info["peak_mb"] = round(peak / (1e6 if sys.platform == "darwin" else 1e3))  # macOS reports bytes, Linux KiB
    json.dump(info, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
