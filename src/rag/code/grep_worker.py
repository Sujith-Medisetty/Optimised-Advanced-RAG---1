"""Text search over a list of files, run as a SEPARATE PROCESS by `rag.code.nav`.

Why a process: Python's `re` can take exponential time on a hostile pattern (ReDoS) and cannot be interrupted
from inside. Run here, the parent simply kills this process at the deadline, so one bad pattern from a model
can never hang the server. Standard library only (it is started with `python -I`, which ignores the
environment), so it works wherever Python does.

stdin : one JSON object {pattern, ignore_case, fixed, context, max_matches, max_file_bytes, files_only, files:[...]}
stdout: one JSON object {matches:[...], files_searched, files_with_matches, truncated, skipped}
"""

from __future__ import annotations

import json
import re
import sys

MAX_LINE_CHARS = 2000  # a longer line is shown cut; a line over 10x this (minified code) is not searched
SNIFF_BYTES = 8192


def main() -> int:
    req = json.load(sys.stdin)
    flags = re.IGNORECASE if req.get("ignore_case") else 0
    pattern = re.escape(req["pattern"]) if req.get("fixed") else req["pattern"]
    try:
        rx = re.compile(pattern, flags)
    except re.error as exc:
        json.dump({"error": f"invalid pattern: {exc}"}, sys.stdout)
        return 0
    context = max(0, min(int(req.get("context", 0)), 5))
    max_matches = int(req["max_matches"])
    max_bytes = int(req["max_file_bytes"])
    files_only = bool(req.get("files_only"))
    matches: list[dict[str, object]] = []
    with_matches: list[str] = []
    searched = 0
    skipped = 0
    truncated = False
    for path in req["files"]:
        try:
            with open(path, "rb") as fh:
                data = fh.read(max_bytes + 1)  # one byte over the limit is enough to know it is too big
        except OSError:
            skipped += 1
            continue
        if len(data) > max_bytes or b"\0" in data[:SNIFF_BYTES]:  # too large (generated?) or binary
            skipped += 1
            continue
        searched += 1
        lines = data.decode("utf-8", errors="replace").split("\n")
        hit_in_file = False
        for i, line in enumerate(lines):
            if len(line) > MAX_LINE_CHARS * 10 or not rx.search(line):
                continue
            hit_in_file = True
            if files_only:
                break
            if len(matches) >= max_matches:
                truncated = True
                break
            lo, hi = max(0, i - context), min(len(lines), i + context + 1)
            matches.append({
                "path": path, "line": i + 1, "text": line[:MAX_LINE_CHARS],
                "before": [x[:MAX_LINE_CHARS] for x in lines[lo:i]],
                "after": [x[:MAX_LINE_CHARS] for x in lines[i + 1:hi]],
            })
        if hit_in_file:
            with_matches.append(path)
        if truncated or (files_only and len(with_matches) >= max_matches):
            truncated = truncated or len(with_matches) >= max_matches
            break
    json.dump({"matches": matches, "files_searched": searched, "files_with_matches": with_matches,
               "truncated": truncated, "skipped": skipped}, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
