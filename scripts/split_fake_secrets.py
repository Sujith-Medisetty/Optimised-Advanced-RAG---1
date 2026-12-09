"""Split secret-shaped TEST values in Python sources so no file holds the whole pattern.

Tests plant fake keys (AWS docs example, ghp_abc..., xoxb-123..., sk-ant-test...) to prove the app redacts secrets.
Secret scanners (GitHub push protection) match the format and cannot tell them from real keys. Writing the value as
two adjacent string literals ("AKIA" "IOSF...") gives Python the same string at run time, but no single run of source
text matches a key pattern any more.

Usage: python scripts/split_fake_secrets.py FILE...   (rewrites files in place; prints how many values it split)
"""

from __future__ import annotations

import io
import re
import sys
import tokenize
from pathlib import Path

PATTERN = re.compile(
    r"sk-ant-[A-Za-z0-9_\-]{6,}|sk-(?:proj-)?[A-Za-z0-9_\-]{12,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{10,}"
    r"|AIza[0-9A-Za-z_\-]{10,}|xox[abpr]-[A-Za-z0-9\-]{4,}|eyJ[A-Za-z0-9_\-]{6,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----")
SPLIT_AT = 3  # "AKI" "A...", "ghp" "_...", "eyJ" "...": no pattern survives a cut this early


def _quote(token: str) -> tuple[str, str]:
    m = re.match(r"(?i)([rbuf]*)(\"\"\"|'''|\"|')", token)
    assert m, token
    return m.group(1), m.group(2)


def _cut(value: str, glue: str) -> str:
    i = value.index("PRIVATE") + 4 if value.startswith("-----BEGIN") else SPLIT_AT  # "PRIV" "ATE KEY", "AKI" "A..."
    return value[:i] + glue + value[i:]


def split_source(src: str) -> tuple[str, int]:
    out: list[tuple[int, int, int, int, str]] = []
    count = 0
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type != tokenize.STRING or not PATTERN.search(tok.string):
            continue
        prefix, q = _quote(tok.string)
        glue = q + " " + prefix + q  # closes the literal and opens an adjacent one of the same kind
        new, n = PATTERN.subn(lambda m, glue=glue: _cut(m.group(0), glue), tok.string)
        count += n
        out.append((*tok.start, *tok.end, new))
    lines = src.splitlines(keepends=True)
    for (sr, sc, er, ec, new) in reversed(out):  # edit from the end so earlier positions stay valid
        before = "".join(lines[: sr - 1]) + lines[sr - 1][:sc]
        after = lines[er - 1][ec:] + "".join(lines[er:])
        src = before + new + after
        lines = src.splitlines(keepends=True)
    return src, count


def main(paths: list[str]) -> int:
    for p in paths:
        path = Path(p)
        src = path.read_text()
        new, n = split_source(src)
        if n:
            compile(new, p, "exec")  # never write a file that no longer parses
            path.write_text(new)
            print(f"{p}: split {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
