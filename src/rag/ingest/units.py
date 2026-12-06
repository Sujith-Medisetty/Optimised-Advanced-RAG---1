"""Step 2 of ingestion: split canonical Markdown into units (heading, paragraph, list, table, code, ...).

Structure comes from a standard CommonMark parser (markdown-it-py), not from hand-written rules. We only
add: section-path tracking, original-text slicing (units keep the exact normalized text), page lookup,
and a safety net so that NO text is ever lost: any non-blank line the parser produced no token for
(for example a link reference definition) becomes its own unit.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from markdown_it import MarkdownIt

from rag.ingest.headings import clean_heading, effective_level
from rag.ingest.htmltable import looks_like_table, to_pipe_table
from rag.ingest.normalize import NormalizedDoc

_MD = MarkdownIt("commonmark", {"html": True}).enable("table")


@dataclass(frozen=True)
class Unit:
    kind: str  # heading | paragraph | list | table | code | quote | html
    text: str
    section_path: tuple[str, ...]
    page: int | None
    start_line: int  # 0-based, in the original (pre-normalization) text
    end_line: int  # exclusive
    language: str | None = None
    overlap_before: str = ""  # only set on fragments of an oversized unit (never hashed)
    meta: dict[str, object] = field(default_factory=dict, compare=False, hash=False)


def _slice(lines: list[str], start: int, end: int) -> str:
    chunk = lines[start:end]
    while chunk and not chunk[-1].strip():
        chunk.pop()
    return "\n".join(chunk)


def split_units(doc: NormalizedDoc) -> list[Unit]:
    lines = doc.text.split("\n") if doc.text else []
    tokens = _MD.parse(doc.text)

    spans: list[tuple[int, int, str, str | None, str]] = []  # start, end, kind, language, heading text
    for i, tok in enumerate(tokens):
        if tok.level != 0 or tok.map is None or tok.nesting == -1:
            continue
        start, end = tok.map
        if tok.type == "heading_open":
            spans.append((start, end, "heading", tok.tag, tokens[i + 1].content))
        elif tok.type == "paragraph_open":
            spans.append((start, end, "paragraph", None, ""))
        elif tok.type in ("bullet_list_open", "ordered_list_open"):
            spans.append((start, end, "list", None, ""))
        elif tok.type == "blockquote_open":
            spans.append((start, end, "quote", None, ""))
        elif tok.type == "table_open":
            spans.append((start, end, "table", None, ""))
        elif tok.type in ("fence", "code_block"):
            lang = tok.info.split()[0] if tok.type == "fence" and tok.info.strip() else None
            spans.append((start, end, "code", lang, ""))
        elif tok.type == "html_block":
            html = _slice(lines, start, end)
            spans.append((start, end, "table" if looks_like_table(html) else "html", None, ""))

    # Safety net: any non-blank line not covered by a token still becomes a unit.
    covered = [False] * len(lines)
    for s, e, *_ in spans:
        for ln in range(s, min(e, len(lines))):
            covered[ln] = True
    ln = 0
    while ln < len(lines):
        if not covered[ln] and lines[ln].strip():
            j = ln
            while j < len(lines) and not covered[j] and lines[j].strip():
                j += 1
            spans.append((ln, j, "paragraph", None, ""))
            ln = j
        else:
            ln += 1
    spans.sort(key=lambda t: (t[0], t[1]))

    units: list[Unit] = []
    stack: list[tuple[int, str]] = []
    numbers: dict[str, int] = {}  # section numbers seen so far -> the level they were placed at
    header: tuple[str, ...] | None = None  # header of the table just before, for one that continues on the next page
    for start, end, kind, extra, heading_text in spans:
        if kind == "heading":
            name = clean_heading(heading_text)
            level = effective_level(name, int(extra[1]) if extra else 1, numbers)  # extra holds the tag, e.g. "h2"
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, name))
        path = tuple(t for _, t in stack)
        text = _slice(lines, start, end)
        if not text.strip():
            continue
        language = extra if kind == "code" else None
        page = doc.line_pages[start] if start < len(doc.line_pages) else None
        last = start + len(text.split("\n")) - 1
        first_line, end_line = start, end
        if doc.line_src and last < len(doc.line_src):  # report lines of the original text, not the cleaned one
            first_line, end_line = doc.line_src[start][0], doc.line_src[last][1] + 1
        if kind == "table" and looks_like_table(text):
            table = to_pipe_table(text, header)  # rows on their own lines; a table cannot be cut mid-cell any more
            if table is not None:
                text = table.text
            header = table.header if table is not None else None
        elif kind != "heading":
            header = None
        units.append(Unit(kind, text, path, page, first_line, end_line, language))
    return units
