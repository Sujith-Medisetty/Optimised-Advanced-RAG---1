"""Step 1 of ingestion: turn parser output into a canonical Markdown form.

Goal: two Markdown files that differ only in *presentation* (line wrapping, page markers, headers and
footers, spacing, parser noise) normalize to exactly the same text, so they hash identically and the diff
sees no change. Everything is deterministic and idempotent: normalize(normalize(x)) == normalize(x).

What it does (each step can be switched off in NormalizeConfig):
  * unify line endings, unicode (NFC), invisible characters, tabs, and runs of spaces
  * drop page-break markers (Azure `<!-- PageBreak -->`, form feeds) but remember which page each line is on
  * drop HTML comments (parser noise such as Docling's `<!-- image -->`, Azure's page header/footer notes)
  * drop thematic breaks (`---`)
  * join hard-wrapped lines into paragraphs and repair words hyphenated across a line break
  * remove running headers/footers and bare page numbers (lines repeating many times)
  * re-join a paragraph that was split by a page break or a removed header/footer
Fenced code blocks and tables are never reflowed.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class NormalizeConfig:
    dehyphenate: bool = True
    join_wrapped_lines: bool = True
    drop_html_comments: bool = True
    drop_thematic_breaks: bool = True
    strip_repeated_lines: bool = True
    repeat_min_count: int = 8  # a running header/footer must repeat at least this many times
    repeat_max_len: int = 90  # ...and be a short standalone line
    repeat_min_len: int = 12  # shorter repeated lines ("Note", "Example") are kept
    merge_across_breaks: bool = True


@dataclass(frozen=True)
class NormalizedDoc:
    text: str
    line_pages: tuple[int, ...]  # 1-based page of each line of `text`
    pages: int  # number of pages seen (1 if the parser gave no page markers)


# ------------------------------------------------------------------------------------- patterns
_FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
_PAGE_BREAK = re.compile(r"^\s*<!--\s*PageBreak\s*-->\s*$", re.IGNORECASE)
_COMMENT_INLINE = re.compile(r"<!--.*?-->")
_HEADING = re.compile(r"^\s{0,3}#{1,6}(\s|$)")
_HR = re.compile(r"^\s{0,3}([-*_])(\s*\1){2,}\s*$")
_QUOTE = re.compile(r"^\s{0,3}>")
_LIST = re.compile(r"^\s*([-*+]|\d{1,9}[.)])\s+\S")
_HTML = re.compile(r"^\s*<[A-Za-z/!]")
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_INVISIBLE = dict.fromkeys(map(ord, "​‌‍⁠﻿­"), None)
_SENTENCE_END = re.compile(r"[.!?:;…][\"')\]”’»]*$")
_PAGE_NUMBER_KEYS = {"#", "- # -", "– # –", "page #", "page # of #", "# / #", "[#]", "(#)"}


@dataclass
class _Ln:
    text: str
    page: int
    fence_id: int | None = None  # set for every line inside (and including) a fenced block
    break_before: bool = False  # a page break was removed just before this line


@dataclass
class _Block:
    kind: str  # fence | heading | table | para | list_item | quote | html | indented
    lines: list[str]
    page: int
    blank_before: bool
    break_before: bool = False
    bridge: bool = False  # a header/footer was removed just before this block


def _clean_line(line: str) -> str:
    line = unicodedata.normalize("NFC", line).translate(_INVISIBLE).replace(" ", " ")
    expanded = line.expandtabs(4)
    indent = len(expanded) - len(expanded.lstrip(" "))
    body = re.sub(r" {2,}", " ", expanded.lstrip(" ")).rstrip()
    return " " * indent + body if body else ""


# ------------------------------------------------------------------- pass 1: lines, pages, noise
def _first_pass(raw: str, cfg: NormalizeConfig) -> tuple[list[_Ln], int]:
    text = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n\f\n")
    out: list[_Ln] = []
    page, pages_seen = 1, 1
    fence_id = 0
    open_fence: tuple[str, int] | None = None  # (char, length)
    in_comment = False
    pending_break = False
    for line in text.split("\n"):
        if open_fence is not None:
            m = _FENCE.match(line)
            closing = bool(
                m and m.group(1)[0] == open_fence[0] and len(m.group(1)) >= open_fence[1]
                and line.strip().strip(open_fence[0]) == ""
            )
            out.append(_Ln(line.rstrip(), page, fence_id))
            if closing:
                open_fence = None
            continue
        if in_comment:
            if "-->" in line:
                in_comment = False
                out.append(_Ln("", page))  # a removed comment still separates blocks
            continue
        if line == "\f" or _PAGE_BREAK.match(line):
            page += 1
            pages_seen = max(pages_seen, page)
            pending_break = True
            continue
        m = _FENCE.match(line)
        if m:
            fence_id += 1
            open_fence = (m.group(1)[0], len(m.group(1)))
            out.append(_Ln(line.rstrip(), page, fence_id, break_before=pending_break))
            pending_break = False
            continue
        if cfg.drop_html_comments:
            if "<!--" in line and "-->" not in line.split("<!--", 1)[1]:
                in_comment = True
                line = line.split("<!--", 1)[0]
            line = _COMMENT_INLINE.sub("", line)
        cleaned = _clean_line(line)
        out.append(_Ln(cleaned, page, None, break_before=pending_break and bool(cleaned)))
        if cleaned:
            pending_break = False
    return out, pages_seen


# ----------------------------------------------------------------------- pass 2: blocks
def _classify(text: str) -> str:
    if _HEADING.match(text):
        return "heading"
    if _HR.match(text):
        return "hr"
    if _QUOTE.match(text):
        return "quote"
    if _LIST.match(text):
        return "list_item"
    if _HTML.match(text):
        return "html"
    if text.lstrip().startswith("|"):
        return "table"
    return "para"


def _join(lines: list[str], cfg: NormalizeConfig) -> str:
    """Join wrapped lines into one, repairing hyphenation. First line keeps its indentation."""
    if not lines:
        return ""
    if not cfg.join_wrapped_lines:
        return "\n".join(lines)
    result = lines[0].rstrip()
    for nxt in lines[1:]:
        nxt = nxt.strip()
        if not nxt:
            continue
        result = _concat(result, nxt, cfg)
    return result


# Prefixes that form real hyphenated compounds ("self-service", "non-zero"). A wrapped soft hyphen and a
# wrapped compound look identical, so these keep their hyphen; ordinary long fragments are re-joined.
_COMPOUND_PREFIXES = {
    "self", "semi", "anti", "multi", "non", "post", "pre", "mid", "well", "high", "low", "long", "short",
    "cross", "inter", "intra", "ex", "co", "re", "de", "un", "x", "e", "cyber", "micro", "macro",
}


def _concat(prev: str, nxt: str, cfg: NormalizeConfig) -> str:
    m = re.search(r"([^\W\d_]+)-$", prev)
    if cfg.dehyphenate and m and nxt[:1].islower():
        fragment = m.group(1).lower()
        if len(fragment) >= 4 and fragment not in _COMPOUND_PREFIXES:
            return prev[:-1] + nxt  # soft hyphen at a line break: informa-/tion -> information
        return prev + nxt  # probable compound: keep the hyphen, drop only the line break
    return prev + " " + nxt


def _build_blocks(lines: list[_Ln], cfg: NormalizeConfig) -> list[_Block]:
    blocks: list[_Block] = []
    i, n = 0, len(lines)
    blank_pending = False

    def mk(k: str, text_lines: list[str], page: int, brk: bool) -> None:
        nonlocal blank_pending
        blocks.append(_Block(k, text_lines, page, blank_pending, brk))
        blank_pending = False

    while i < n:
        ln = lines[i]
        if ln.fence_id is not None:
            j = i
            while j < n and lines[j].fence_id == ln.fence_id:
                j += 1
            blocks.append(_Block("fence", [x.text for x in lines[i:j]], ln.page,
                                 blank_pending, ln.break_before))
            blank_pending = False
            i = j
            continue
        if not ln.text.strip():
            blank_pending = True
            i += 1
            continue
        kind = _classify(ln.text)
        # a table may start without a leading pipe: header line followed by a separator row
        if (
            kind == "para" and "|" in ln.text and i + 1 < n and lines[i + 1].fence_id is None
            and _TABLE_SEP.match(lines[i + 1].text) and "|" in lines[i + 1].text
        ):
            kind = "table"
        if kind == "para" and ln.text.startswith("    ") and (blank_pending or not blocks):
            kind = "indented"
        start, page = i, ln.page
        brk = ln.break_before

        if kind in ("heading", "hr"):
            mk(kind, [ln.text.strip()], page, brk)
            i += 1
        elif kind == "table":
            j = i
            while j < n and lines[j].fence_id is None and lines[j].text.strip() and (
                "|" in lines[j].text
            ):
                j += 1
            mk("table", [x.text.strip() for x in lines[start:j]], page, brk)
            i = j
        elif kind == "quote":
            j = i
            while j < n and lines[j].fence_id is None and _QUOTE.match(lines[j].text):
                j += 1
            mk("quote", [x.text.strip() for x in lines[start:j]], page, brk)
            i = j
        elif kind == "html":
            j = i
            while j < n and lines[j].fence_id is None and lines[j].text.strip():
                j += 1
            mk("html", [x.text.strip() for x in lines[start:j]], page, brk)
            i = j
        elif kind == "indented":
            j = i
            while j < n and lines[j].fence_id is None and (
                lines[j].text.startswith("    ") or not lines[j].text.strip()
            ):
                j += 1
            while j > i and not lines[j - 1].text.strip():
                j -= 1
            mk("indented", [x.text for x in lines[start:j]], page, brk)
            i = j
        elif kind == "list_item":
            j = i + 1
            while j < n and lines[j].fence_id is None and lines[j].text.strip() and (
                _classify(lines[j].text) == "para"
            ):
                j += 1
            mk("list_item", [_join([x.text for x in lines[start:j]], cfg)], page, brk)
            i = j
        else:  # para
            j = i + 1
            while j < n and lines[j].fence_id is None and lines[j].text.strip() and (
                _classify(lines[j].text) == "para" and not lines[j].break_before
            ):
                j += 1
            mk("para", [_join([x.text for x in lines[start:j]], cfg)], page, brk)
            i = j
    return blocks


# ------------------------------------------------------- pass 3: headers/footers, merging, render
def _repeat_key(text: str) -> str:
    return re.sub(r"\d+", "#", text.casefold().strip())


def _header_candidate(text: str) -> bool:
    """Could this standalone line be a running header/footer?

    Lines with no digits qualify. Lines with digits qualify only if there is a single run of digits at the
    very start or end (a page number), or the whole line is a recognised page-number form. Digits in the
    middle ("Step 3: open the file") mean real content, which must never be deleted.
    """
    runs = re.findall(r"\d+", text)
    if not runs:
        return True
    if _repeat_key(text) in _PAGE_NUMBER_KEYS:
        return True
    if len(runs) > 1:
        return False
    return bool(re.match(r"^\W*\d+(?!\w)", text) or re.search(r"(?<!\w)\d+\W*$", text))


def _strip_repeated(blocks: list[_Block], cfg: NormalizeConfig) -> list[_Block]:
    if not cfg.strip_repeated_lines:
        return blocks
    counts: dict[str, int] = {}
    for b in blocks:
        if (
            b.kind == "para" and len(b.lines) == 1 and len(b.lines[0]) <= cfg.repeat_max_len
            and _header_candidate(b.lines[0])
        ):
            key = _repeat_key(b.lines[0])
            counts[key] = counts.get(key, 0) + 1
    drop = {
        k for k, c in counts.items()
        if c >= cfg.repeat_min_count and (k in _PAGE_NUMBER_KEYS or len(k) >= cfg.repeat_min_len)
    }
    if not drop:
        return blocks
    kept: list[_Block] = []
    removed_before_next = False
    for b in blocks:
        if (
            b.kind == "para" and len(b.lines) == 1 and _header_candidate(b.lines[0])
            and _repeat_key(b.lines[0]) in drop
        ):
            removed_before_next = True
            continue
        if removed_before_next:
            b.bridge = True
            removed_before_next = False
        kept.append(b)
    return kept


def _merge_split_paragraphs(blocks: list[_Block], cfg: NormalizeConfig) -> list[_Block]:
    if not cfg.merge_across_breaks:
        return blocks
    merged: list[_Block] = []
    for b in blocks:
        prev = merged[-1] if merged else None
        if (
            prev is not None and prev.kind == "para" and b.kind == "para"
            and (b.break_before or b.bridge)
            and not _SENTENCE_END.search(prev.lines[0])
            and b.lines[0][:1].islower()
        ):
            prev.lines = [_concat(prev.lines[0], b.lines[0], cfg)]
            continue
        merged.append(b)
    return merged


def normalize_markdown(raw: str, cfg: NormalizeConfig | None = None) -> NormalizedDoc:
    cfg = cfg or NormalizeConfig()
    lines, pages = _first_pass(raw, cfg)
    blocks = _build_blocks(lines, cfg)
    if cfg.drop_thematic_breaks:
        blocks = [b for b in blocks if b.kind != "hr"]
    blocks = _strip_repeated(blocks, cfg)
    blocks = _merge_split_paragraphs(blocks, cfg)

    out_lines: list[str] = []
    out_pages: list[int] = []
    prev: _Block | None = None
    for b in blocks:
        if prev is not None:
            tight = prev.kind == "list_item" and b.kind == "list_item" and not b.blank_before
            if not tight:
                out_lines.append("")
                out_pages.append(prev.page)
        for text in b.lines:
            out_lines.append(text)
            out_pages.append(b.page)
        prev = b
    return NormalizedDoc("\n".join(out_lines), tuple(out_pages), pages)
