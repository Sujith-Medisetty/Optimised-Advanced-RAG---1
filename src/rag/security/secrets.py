"""Secrets scanning: keep credentials out of the index (and out of any external embedding/parsing API).

Pattern-based, so it catches well-known token formats and obvious `key = "value"` assignments; it is a safety
net, not a guarantee. Modes (SECRETS_ACTION): `redact` replaces each match with a marker and indexes the rest,
`skip` refuses to index a file that contains a finding, `off` disables scanning. Redaction replaces text within a
line, so line numbers (and therefore citations) never shift.
"""

from __future__ import annotations

import html
import math
import re
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

REDACTED = "[REDACTED]"

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("private-key", re.compile(
        r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----.*?-----END (?:[A-Z]+ )?PRIVATE KEY-----", re.S)),
    ("aws-access-key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github-token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("slack-token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b")),
    ("google-api-key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b")),
    ("anthropic-or-openai-key", re.compile(r"\bsk-(?:ant-)?[A-Za-z0-9_\-]{20,}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b")),
    ("connection-string-password", re.compile(r"\b[a-z][a-z0-9+.\-]*://[^\s:/@]+:([^\s@/]{6,})@")),
]
_KEY_NAME = (r"\b(?:api[_-]?key|secret(?:[_-]?key)?|access[_-]?token|auth[_-]?token|token|passwd|password|"
             r"client[_-]?secret)\b[\"']?\s*[:=]\s*")
_QUOTED = re.compile(_KEY_NAME + r"""(["'])(?P<v>[^"'\s]{8,})\1""", re.IGNORECASE)
_UNQUOTED = re.compile(_KEY_NAME + r"(?P<v>[A-Za-z0-9/+_\-=.]{16,})", re.IGNORECASE)
_PLACEHOLDER = ("http", "your", "example", "changeme", "xxx", "<", "${", "{{", "env(", "os.environ")


_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z_]*(?:\.[A-Za-z_]\w*)*$")


def _looks_like_secret(value: str) -> bool:
    """A credential has randomness and, almost always, a digit or a symbol. A variable being passed
    (`s.qdrant_api_key`, `api_key_name`) has neither, and must never be redacted."""
    if _IDENTIFIER.match(value) or value.lower().startswith(_PLACEHOLDER):
        return False
    has_digit_or_symbol = any(ch.isdigit() or (not ch.isalnum() and ch not in "_-.") for ch in value)
    return has_digit_or_symbol and _entropy(value) >= 3.0


def _entropy(s: str) -> float:
    counts = Counter(s)
    return -sum(c / len(s) * math.log2(c / len(s)) for c in counts.values())


@dataclass(frozen=True)
class Finding:
    kind: str
    line: int  # 1-based
    preview: str  # masked, safe to log


def _mask(value: str) -> str:
    return value[:4] + "…" + f"({len(value)} chars)"


def _matches(text: str) -> list[tuple[str, int, int, str]]:
    found: list[tuple[str, int, int, str]] = []
    for kind, pattern in _PATTERNS:
        for m in pattern.finditer(text):
            span = m.span(1) if kind == "connection-string-password" else m.span()
            found.append((kind, span[0], span[1], text[span[0]:span[1]]))
    for pattern in (_QUOTED, _UNQUOTED):
        for m in pattern.finditer(text):
            value = m.group("v")
            if _looks_like_secret(value):
                found.append(("credential-assignment", m.start("v"), m.end("v"), value))
    found.sort(key=lambda t: t[1])
    merged: list[tuple[str, int, int, str]] = []
    for item in found:  # drop overlapping matches
        if not merged or item[1] >= merged[-1][2]:
            merged.append(item)
    return merged


def scan(text: str) -> list[Finding]:
    return [Finding(kind, text.count("\n", 0, start) + 1, _mask(raw)) for kind, start, _end, raw in _matches(text)]


def redact(text: str) -> tuple[str, list[Finding]]:
    """Replace every finding with a marker, keeping the number of lines unchanged."""
    matches = _matches(text)
    out: list[str] = []
    cursor = 0
    for _kind, start, end, raw in matches:
        out.append(text[cursor:start])
        out.append(REDACTED + "\n" * raw.count("\n"))  # a multi-line key keeps its line count
        cursor = end
    out.append(text[cursor:])
    return "".join(out), [Finding(k, text.count("\n", 0, s) + 1, _mask(r)) for k, s, _e, r in matches]


# what each kind is called in a message to a person
KIND_NAMES = {"private-key": "a private key", "aws-access-key": "an AWS access key", "github-token": "a GitHub token",
              "slack-token": "a Slack token", "google-api-key": "a Google API key",
              "anthropic-or-openai-key": "an Anthropic or OpenAI API key", "jwt": "a sign-in token (JWT)",
              "connection-string-password": "a password in a connection address",
              "credential-assignment": "a password or key written as a setting"}


def _pdf_pages(path: Path) -> list[str]:
    from pypdf import PdfReader

    return [page.extract_text() or "" for page in PdfReader(str(path)).pages]


def _readable_text(path: Path) -> str:
    """Best-effort local text of a file, without any external parser."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        return "\n".join(_pdf_pages(path))
    if ext in (".docx", ".pptx", ".xlsx"):
        with zipfile.ZipFile(path) as z:
            xml = "\n".join(z.read(n).decode("utf-8", errors="replace") for n in z.namelist() if n.endswith(".xml"))
        return html.unescape(re.sub(r"<[^>]+>", "", re.sub(r"</(?:w:p|a:p|row|si)>", "\n", xml)))
    return path.read_text(encoding="utf-8", errors="replace")


def _listed(words: list[str]) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def _where(unit: str, numbers: list[int]) -> str:
    shown = sorted(set(numbers))
    more = f" and {len(shown) - 5} more" if len(shown) > 5 else ""
    return f"{unit}{'s' if len(shown) > 1 else ''} {', '.join(map(str, shown[:5]))}{more}"


def upload_blocker(path: Path) -> str | None:
    """Why this file must not be sent to an external service, in words for the person who uploaded it, or None. If the
    file cannot be checked it is blocked. Where the secret is: pages for a PDF, lines for text files (a Word,
    PowerPoint or Excel file has no lines to point to). A scanned PDF has no local text, so nothing in its images can
    be detected."""
    try:
        if path.suffix.lower() == ".pdf":
            found = [(f.kind, n) for n, page in enumerate(_pdf_pages(path), 1) for f in scan(page)]
            where = _where("page", [n for _k, n in found])
        else:
            hits = scan(_readable_text(path))
            found = [(f.kind, f.line) for f in hits]
            where = "" if path.suffix.lower() in (".docx", ".pptx", ".xlsx") else _where("line", [f.line for f in hits])
    except Exception as exc:  # unreadable or malformed file
        return (f"This file could not be checked for secrets ({type(exc).__name__}), so it was not sent to the parser. "
                "Check that it opens, then upload it again.")
    if not found:
        return None
    kinds = _listed([KIND_NAMES.get(k, k) for k in sorted({k for k, _n in found})])
    return (f"This file contains {kinds}{f' ({where})' if where else ''}. It was not sent to the parser. Remove it "
            "and upload again.")
