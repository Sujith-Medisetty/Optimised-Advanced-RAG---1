"""Step 1 of ingestion: turn parser output into a canonical Markdown form.

Goal: two Markdown files that differ only in *presentation* (line wrapping, page markers, headers and
footers, spacing, parser noise) normalize to exactly the same text, so they hash identically and the diff
sees no change. Everything is deterministic and idempotent: normalize(normalize(x)) == normalize(x).

What it does (each step can be switched off in NormalizeConfig):
  * unify line endings, unicode (NFC), invisible characters, tabs, and runs of spaces
  * drop page-break markers (Azure `<!-- PageBreak -->`, form feeds) but remember which page each line is on
  * drop HTML comments (parser noise such as `<!-- image -->` markers, Azure's page header/footer notes)
  * drop thematic breaks (`---`)
  * join hard-wrapped lines into paragraphs and repair words hyphenated across a line break
  * remove running headers/footers and bare page numbers (lines repeating many times)
  * re-join a paragraph that was split by a page break or a removed header/footer
  * join a raised ordinal the parser split off its number ("3 rd" -> "3rd"), only when the suffix fits the number
  * drop a parser's short description of a decorative icon standing alone ("icon: maple leaf"): it is not the
    document's text and is worded differently each time the file is read. An icon that is a label ("icon: Emergency
    shelter"), pictures, maps and logos are kept (they can name a thing, a company or a place), and so is an icon glued
    to a sentence (where it ends cannot be told)
Fenced code blocks and tables are never reflowed.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field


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
    join_ordinals: bool = True  # "3 rd March" (a raised ordinal the parser split off) -> "3rd March"
    # off for text people wrote (Markdown, plain text). Left out of the repr, which is part of the pipeline version:
    # adding it does not make every indexed file count as changed (a file gets it when it is next read)
    drop_icon_captions: bool = field(default=True, repr=False)


@dataclass(frozen=True)
class NormalizedDoc:
    text: str
    line_pages: tuple[int, ...]  # 1-based page of each line of `text`
    pages: int  # number of pages seen (1 if the parser gave no page markers)
    # (first, last) 0-based line of the INPUT text behind each line of `text`, so citations point at the real file
    line_src: tuple[tuple[int, int], ...] = ()
    # last page of each line of `text`: larger than line_pages[i] when a line was joined across a page break
    line_page_ends: tuple[int, ...] = ()

    def page_range(self, line: int) -> tuple[int, int]:
        """(first, last) page of one line of `text`."""
        first = self.line_pages[line]
        last = self.line_page_ends[line] if line < len(self.line_page_ends) else first
        return first, max(first, last)


# ------------------------------------------------------------------------------------- patterns
_FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
_DEEP_FENCE = re.compile(r"^\s{4,}(`{3,}|~{3,})")  # a fence nested inside a list item
_CODE_SPAN = re.compile(r"(`+)(?:(?!\1).)+\1")
_SETEXT = re.compile(r"^\s{0,3}(=+|-{2,})\s*$")
_YAML_KEY = re.compile(r"^[A-Za-z_][\w.-]*\s*:")
_PAGE_BREAK = re.compile(r"^\s*<!--\s*PageBreak\s*-->\s*$", re.IGNORECASE)
_PAGE_NUMBER = re.compile(r"^\s*<!--\s*Page (\d+)\s*-->\s*$")  # "page N starts here"
_COMMENT_INLINE = re.compile(r"<!--.*?-->")
_HEADING = re.compile(r"^\s{0,3}#{1,6}(\s|$)")
_HR = re.compile(r"^\s{0,3}([-*_])(\s*\1){2,}\s*$")
_QUOTE = re.compile(r"^\s{0,3}>")
_LIST = re.compile(r"^\s*([-*+]|\d{1,9}[.)])\s+\S")
_HTML = re.compile(r"^\s*<[A-Za-z/!]")
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_INVISIBLE = dict.fromkeys(map(ord, "​‌‍⁠﻿­"), None)
_SENTENCE_END = re.compile(r"[.!?:;…][\"')\]”’»]*$")
# a parser's lower-case words for a decorative icon, as a line of its own ("icon: hand holding a dollar coin"); a label
# drawn as an icon ("icon: Emergency shelter", "icon: 4 **UTILITY COMPANIES**") starts otherwise and is kept
_ICON_CAPTION = re.compile(r"^icon: [a-z][a-z ,'’-]{0,72}$")
_PAGE_NUMBER_KEYS = {"#", "- # -", "– # –", "page #", "page # of #", "# / #", "[#]", "(#)"}


@dataclass
class _Ln:
    text: str
    page: int
    fence_id: int | None = None  # set for every line inside (and including) a fenced block
    break_before: bool = False  # a page break was removed just before this line
    src: int = 0  # line number in the input text


@dataclass
class _Block:
    kind: str  # fence | heading | table | para | list_item | quote | html | indented
    lines: list[str]
    blank_before: bool
    break_before: bool = False
    bridge: bool = False  # a header/footer was removed just before this block
    srcs: list[tuple[int, int]] = field(default_factory=list)  # (first, last) input line behind each of `lines`
    pages: list[tuple[int, int]] = field(default_factory=list)  # (first, last) page of each of `lines`


def _clean_line(line: str, ordinals: bool = True) -> str:
    line = unicodedata.normalize("NFC", line).translate(_INVISIBLE).replace(" ", " ")
    expanded = line.expandtabs(4)
    indent = len(expanded) - len(expanded.lstrip(" "))
    body = re.sub(r" {2,}", " ", expanded.lstrip(" ")).rstrip()
    if ordinals and _SPLIT_ORDINAL.search(body):
        masked, spans = _mask_code_spans(body)
        body = _unmask(_SPLIT_ORDINAL.sub(_join_ordinal, masked), spans)
    return " " * indent + body if body else ""


_SPLIT_ORDINAL = re.compile(r"(?<![\w.,])(\d{1,4}) (st|nd|rd|th)\b(?![\w'’])")


def _ordinal_suffix(n: int) -> str:
    if n % 100 in (11, 12, 13):
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


def _join_ordinal(m: re.Match[str]) -> str:
    """Join "3 rd" back into "3rd" (a superscript the parser turned into a separate word), but only when the suffix
    is the right one for the number: "21 st" joins, "5 st" (an address, a unit) is left alone."""
    return m.group(1) + m.group(2) if _ordinal_suffix(int(m.group(1))) == m.group(2) else m.group(0)


# ------------------------------------------------------------------- pass 1: lines, pages, noise
def _fence_closes(line: str, fence: tuple[str, int]) -> bool:
    body = line.strip()
    return len(body) >= fence[1] and body.strip(fence[0]) == ""


def _front_matter(lines: list[str]) -> list[str]:
    """YAML front matter is data, not prose: keep its lines intact by treating it as a fenced block."""
    if len(lines) < 3 or lines[0].rstrip() != "---" or not _YAML_KEY.match(lines[1]):
        return lines
    for i in range(2, len(lines)):
        if lines[i].rstrip() in ("---", "..."):
            return ["```yaml", *lines[1:i], "```", *lines[i + 1:]]
    return lines


def _mask_code_spans(line: str) -> tuple[str, list[str]]:
    spans: list[str] = []

    def hide(m: re.Match[str]) -> str:
        spans.append(m.group(0))
        return f"\x00{len(spans) - 1}\x00"

    return _CODE_SPAN.sub(hide, line), spans


def _unmask(line: str, spans: list[str]) -> str:
    return re.sub("\x00(\\d+)\x00", lambda g: spans[int(g.group(1))], line)


def _alone(pieces: list[tuple[int, str]], index: int) -> bool:
    """A line with a blank line (or a page break, or the edge of the file) on both sides."""
    return all(not (0 <= k < len(pieces)) or not pieces[k][1].strip() or pieces[k][1] == "\f"
               for k in (index - 1, index + 1))


def _first_pass(raw: str, cfg: NormalizeConfig) -> tuple[list[_Ln], int]:
    source = _front_matter(raw.replace("\r\n", "\n").replace("\r", "\n").split("\n"))
    pieces: list[tuple[int, str]] = []
    padding: set[int] = set()  # blank pieces made only by cutting a line at a form feed
    for number, whole in enumerate(source):
        parts = whole.replace("\f", "\n\f\n").split("\n") if "\f" in whole else [whole]
        if len(parts) > 1:
            padding.update(len(pieces) + k for k, part in enumerate(parts) if not part)
        pieces.extend((number, part) for part in parts)
    last_comment_close = max((i for i, (_, t) in enumerate(pieces) if "-->" in t), default=-1)
    out: list[_Ln] = []
    page, pages_seen = 1, 1
    fence_id = 0
    open_fence: tuple[str, int] | None = None  # (char, length)
    deep = False
    in_comment = False
    pending_break = False
    closes_later: bool | None = None  # whether the open fence is closed somewhere after this point
    for index, (number, line) in enumerate(pieces):
        if open_fence is not None:
            if index in padding:
                continue  # not a blank line of the code
            numbered = _PAGE_NUMBER.match(line)
            if line == "\f" or numbered or _PAGE_BREAK.match(line):
                # A page break inside a fence still counts pages and is never copied into the code. A fence that
                # is never closed (a parser dropped the closing line) ends here, so the rest of the file is not
                # swallowed as code with every later page reported as this one.
                page = int(numbered.group(1)) if numbered else page + 1
                pages_seen = max(pages_seen, page)
                if closes_later is None:  # looked up once per fence
                    closes_later = any(_fence_closes(t, open_fence) and (deep or _FENCE.match(t) is not None)
                                       for _, t in pieces[index + 1:])
                if not closes_later:
                    out.append(_Ln(open_fence[0] * open_fence[1], out[-1].page, fence_id, src=out[-1].src))
                    open_fence = None
                    pending_break = True
                continue
            closing = _fence_closes(line, open_fence) and (deep or _FENCE.match(line) is not None)
            out.append(_Ln(line.rstrip(), page, fence_id, src=number))
            if closing:
                open_fence = None
            continue
        if in_comment:
            if "-->" not in line:
                continue
            in_comment = False
            line = line.split("-->", 1)[1]  # text after the closing marker is real content
            if not line.strip():
                out.append(_Ln("", page, src=number))  # a removed comment still separates blocks
                continue
        numbered = _PAGE_NUMBER.match(line)
        if line == "\f" or numbered or _PAGE_BREAK.match(line):
            page = int(numbered.group(1)) if numbered else page + 1
            pages_seen = max(pages_seen, page)
            pending_break = True
            continue
        m = _FENCE.match(line)
        deep = False
        if m is None and (nested := _DEEP_FENCE.match(line)):
            marker = (nested.group(1)[0], len(nested.group(1)))
            if any(_fence_closes(t, marker) for _, t in pieces[index + 1:]):
                m, deep = nested, True
        if m:
            fence_id += 1
            closes_later = None
            open_fence = (m.group(1)[0], len(m.group(1)))
            out.append(_Ln(line.rstrip(), page, fence_id, break_before=pending_break, src=number))
            pending_break = False
            continue
        if cfg.drop_html_comments and "<!--" in line:
            # `<!--` inside inline code is text. An unclosed marker is also text: never swallow the rest.
            masked, spans = _mask_code_spans(line)
            masked = _COMMENT_INLINE.sub("", masked)
            if "<!--" in masked and index < last_comment_close:
                in_comment = True
                masked = masked.split("<!--", 1)[0]
            line = _unmask(masked, spans)
        cleaned = _clean_line(line, cfg.join_ordinals)
        if cfg.drop_icon_captions and _ICON_CAPTION.match(cleaned) and _alone(pieces, index):
            cleaned = ""  # still a blank line: the blocks around it stay apart
        out.append(_Ln(cleaned, page, None, break_before=pending_break and bool(cleaned), src=number))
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

    def mk(k: str, text_lines: list[str], brk: bool, first: int, end: int) -> None:
        nonlocal blank_pending
        if len(text_lines) == end - first:  # kept line for line (not necessarily adjacent in the input)
            srcs = [(x.src, x.src) for x in lines[first:end]]
            pages = [(x.page, x.page) for x in lines[first:end]]
        else:  # joined into one line
            srcs = [(lines[first].src, lines[end - 1].src)]
            pages = [(lines[first].page, max(x.page for x in lines[first:end]))]
        blocks.append(_Block(k, text_lines, blank_pending, brk, srcs=srcs, pages=pages))
        blank_pending = False

    while i < n:
        ln = lines[i]
        if ln.fence_id is not None:
            j = i
            while j < n and lines[j].fence_id == ln.fence_id:
                j += 1
            mk("fence", [x.text for x in lines[i:j]], ln.break_before, i, j)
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
        after_list = bool(blocks) and blocks[-1].kind == "list_item" and not blank_pending
        if kind == "para" and ln.text.startswith("    ") and not after_list:
            kind = "indented"
        start = i
        brk = ln.break_before

        if kind in ("heading", "hr"):
            mk(kind, [ln.text.strip()], brk, i, i + 1)
            i += 1
        elif kind == "table":
            j = i
            while j < n and lines[j].fence_id is None and lines[j].text.strip() and (
                "|" in lines[j].text
            ):
                j += 1
            mk("table", [x.text.strip() for x in lines[start:j]], brk, start, j)
            i = j
        elif kind == "quote":
            j = i
            while j < n and lines[j].fence_id is None and _QUOTE.match(lines[j].text):
                j += 1
            mk("quote", [x.text.strip() for x in lines[start:j]], brk, start, j)
            i = j
        elif kind == "html":
            j = i
            while j < n and lines[j].fence_id is None and lines[j].text.strip():
                j += 1
            mk("html", [lines[start].text.strip(), *(x.text for x in lines[start + 1:j])], brk, start, j)
            i = j
        elif kind == "indented":
            j = i
            while j < n and lines[j].fence_id is None and (
                lines[j].text.startswith("    ") or not lines[j].text.strip()
            ):
                j += 1
            while j > i and not lines[j - 1].text.strip():
                j -= 1
            mk("indented", [x.text for x in lines[start:j]], brk, start, j)
            i = j
        elif kind == "list_item":
            j = i + 1
            while j < n and lines[j].fence_id is None and lines[j].text.strip() and (
                _classify(lines[j].text) == "para"
            ):
                j += 1
            mk("list_item", [_join([x.text for x in lines[start:j]], cfg)], brk, start, j)
            i = j
        else:  # para
            j = i + 1
            level = 0
            while j < n and lines[j].fence_id is None and lines[j].text.strip() and not lines[j].break_before:
                if underline := _SETEXT.match(lines[j].text):  # "Title" over "=====" or "-----" is a heading
                    level = 1 if underline.group(1)[0] == "=" else 2
                    break
                if _classify(lines[j].text) != "para":
                    break
                j += 1
            joined = _join([x.text for x in lines[start:j]], cfg)
            if level:
                mk("heading", [f"{'#' * level} {joined.strip()}"], brk, start, j + 1)
                j += 1
            else:
                mk("para", [joined], brk, start, j)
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
            prev.srcs = [(prev.srcs[0][0], b.srcs[-1][1])]
            prev.pages = [(prev.pages[0][0], max(prev.pages[0][1], b.pages[-1][1]))]
            continue
        merged.append(b)
    return merged


def normalize_markdown(raw: str, cfg: NormalizeConfig | None = None) -> NormalizedDoc:
    """Clean until nothing changes. One pass is enough for ordinary documents; in unusual ones, removing a
    line changes how its neighbours read, and a second pass settles it. Pages and source lines are carried through."""
    cfg = cfg or NormalizeConfig()
    doc = _normalize_once(raw, cfg)
    for _ in range(4):
        again = _normalize_once(doc.text, cfg)
        if again.text == doc.text:
            break
        doc = NormalizedDoc(
            again.text, tuple(doc.line_pages[first] for first, _ in again.line_src), doc.pages,
            tuple((doc.line_src[first][0], doc.line_src[last][1]) for first, last in again.line_src),
            tuple(max(doc.line_page_ends[first:last + 1]) for first, last in again.line_src))
    return doc


def _normalize_once(raw: str, cfg: NormalizeConfig) -> NormalizedDoc:
    lines, pages = _first_pass(raw, cfg)
    blocks = _build_blocks(lines, cfg)
    if cfg.drop_thematic_breaks:
        blocks = [b for b in blocks if b.kind != "hr"]
    blocks = _strip_repeated(blocks, cfg)
    blocks = _merge_split_paragraphs(blocks, cfg)

    out_lines: list[str] = []
    out_pages: list[int] = []
    out_ends: list[int] = []
    out_src: list[tuple[int, int]] = []
    prev: _Block | None = None
    for b in blocks:
        if prev is not None:
            tight = prev.kind == "list_item" and b.kind == "list_item" and not b.blank_before
            if not tight:
                out_lines.append("")
                out_pages.append(prev.pages[-1][1])
                out_ends.append(prev.pages[-1][1])
                out_src.append((prev.srcs[-1][1], prev.srcs[-1][1]))
        for text, src, (first, last) in zip(b.lines, b.srcs, b.pages, strict=True):
            out_lines.append(text)
            out_pages.append(first)
            out_ends.append(last)
            out_src.append(src)
        prev = b
    return NormalizedDoc("\n".join(out_lines), tuple(out_pages), pages, tuple(out_src), tuple(out_ends))
