"""Step 3 of ingestion: pack units into chunks.

Rules (all deterministic; the same Markdown always gives the same chunks):
  * A heading starts a new section. A chunk NEVER crosses a section boundary, so an edit cannot ripple
    into another section.
  * Units are packed into chunks of roughly `target_tokens` (never above `max_tokens`).
  * Cut points are CONTENT-DEFINED: after a chunk has reached `min_tokens`, we cut after a unit whose own
    hash says so (probability proportional to its size). Cuts depend on the text, not on a running offset,
    so after an edit the cut points downstream fall where they did before and unchanged chunks stay
    identical (the same idea backup tools use to survive insertions).
  * Oversized units are split first: paragraphs by sentence, pipe tables by row groups with the header
    repeated, code by line groups inside the same fence, lists by item.
  * Overlap is minimal and only for oversized paragraphs: the trailing whole sentence(s) of the previous
    fragment, about `overlap_ratio` of the target. It is stored separately and is never part of the text,
    the content hash, or the embedding, so editing one chunk can never change its neighbour's hash.
"""

from __future__ import annotations

import hashlib
import re
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass, field

from rag.ingest.units import Unit

TokenCounter = Callable[[str], int]


_WIDE = re.compile("[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]")


def approx_tokens(text: str) -> int:
    """An estimate: ~4 characters per token, but one per Chinese, Japanese or Korean character. Passage sizes are set
    and were tested in these units (500 chosen of 300, 500 and 800), so another counter would cut every file anew."""
    wide = 0 if text.isascii() else len(_WIDE.findall(text))
    return max(1, wide + (len(text) - wide + 3) // 4)


@dataclass(frozen=True)
class ChunkerConfig:
    target_tokens: int = 500
    max_tokens: int = 800
    min_tokens: int = 120
    overlap_ratio: float = 0.12
    merge_tail: bool = True
    version: str = "1"
    counter_name: str = "approx4cjk"
    count: TokenCounter = field(default=approx_tokens, compare=False, hash=False, repr=False)

    def __post_init__(self) -> None:
        if not 0 < self.min_tokens <= self.target_tokens <= self.max_tokens:
            raise ValueError("need 0 < min_tokens <= target_tokens <= max_tokens")

    @property
    def fingerprint(self) -> str:
        """Part of the pipeline version: changing any rule is a deliberate re-index."""
        return (
            f"chunker={self.version}|t={self.target_tokens}|m={self.max_tokens}|n={self.min_tokens}"
            f"|o={self.overlap_ratio}|tail={int(self.merge_tail)}|tok={self.counter_name}"
        )


@dataclass(frozen=True)
class Chunk:
    ordinal: int
    text: str
    kinds: tuple[str, ...]
    section_path: tuple[str, ...]
    content_hash: str
    tokens: int
    page_start: int | None
    page_end: int | None
    start_line: int
    end_line: int
    language: str | None = None
    overlap_before: str = ""  # context from the previous fragment; NOT hashed, NOT embedded


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# -------------------------------------------------------------------------------- sentences
_ABBREV = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "no", "fig",
    "inc", "ltd", "co", "approx", "cf", "al", "vol", "pp", "ch", "sec", "dept", "est",
}
_BOUNDARY = re.compile(r"(?<=[.!?])[\"')\]”’»]*\s+(?=[\"'(\[“‘«]?[A-Z0-9])")


def split_sentences(text: str) -> list[str]:
    """Heuristic sentence splitter (abbreviations and initials are protected). Used only as a fallback
    for paragraphs larger than the chunk limit."""
    sentences: list[str] = []
    start = 0
    for m in _BOUNDARY.finditer(text):
        before = text[start:m.start()]
        last_word = re.split(r"\s+", before.strip())[-1].rstrip(".").lower() if before.strip() else ""
        if last_word in _ABBREV or re.fullmatch(r"[a-z]", last_word):
            continue
        end = m.start() + len(m.group().rstrip())  # keep closing quotes/brackets with the sentence
        sentences.append(text[start:end].strip())
        start = m.end()
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return [s for s in sentences if s]


# --------------------------------------------------------------------- splitting oversized units
def _split_word(word: str, limit_tokens: int, cfg: ChunkerConfig) -> list[str]:
    """A run with no spaces at all (minified code, base64, Chinese or Japanese text): cut by characters."""
    parts: list[str] = []
    while cfg.count(word) > limit_tokens and len(word) > 1:
        cut = min(len(word) - 1, limit_tokens * 4)  # then shrink until it fits
        while cut > 1 and cfg.count(word[:cut]) > limit_tokens:
            cut = int(cut * 0.8) or 1
        parts.append(word[:cut])
        word = word[cut:]
    return [*parts, word]


def _hard_split(text: str, limit_tokens: int, cfg: ChunkerConfig) -> list[str]:
    """Last resort for a single run of text with no usable boundary: split on words."""
    words = text.split(" ")
    parts: list[str] = []
    cur: list[str] = []
    for w in (piece for word in words for piece in _split_word(word, limit_tokens, cfg)):
        trial = " ".join([*cur, w])
        if cur and cfg.count(trial) > limit_tokens:
            parts.append(" ".join(cur))
            cur = [w]
        else:
            cur.append(w)
    if cur:
        parts.append(" ".join(cur))
    return parts


def _line_of(text: str) -> Callable[[int], int]:
    """Map a character offset of `text` to its 0-based line."""
    starts = [0] + [i + 1 for i, ch in enumerate(text) if ch == "\n"]
    return lambda offset: bisect_right(starts, offset) - 1


def _split_paragraph(u: Unit, cfg: ChunkerConfig) -> list[Unit]:
    sentences: list[str] = []
    for s in split_sentences(u.text):
        sentences.extend(_hard_split(s, cfg.max_tokens, cfg) if cfg.count(s) > cfg.max_tokens else [s])
    # where each sentence sits in the unit, so every piece can report its own lines and pages
    line_of = _line_of(u.text)
    spans: list[tuple[int, int]] = []
    cursor = 0
    for s in sentences:
        at = u.text.find(s, cursor)
        if at < 0:  # rebuilt by the word splitter (never expected): fall back to the whole unit
            spans.append((0, len(u.text.split("\n")) - 1))
            continue
        spans.append((line_of(at), line_of(at + max(0, len(s) - 1))))
        cursor = at + len(s)
    groups: list[list[int]] = []
    cur: list[int] = []
    for k, s in enumerate(sentences):
        if cur and cfg.count(" ".join([*(sentences[x] for x in cur), s])) > cfg.target_tokens:
            groups.append(cur)
            cur = [k]
        else:
            cur.append(k)
    if cur:
        groups.append(cur)
    overlap_budget = int(cfg.target_tokens * cfg.overlap_ratio)
    out: list[Unit] = []
    for i, g in enumerate(groups):
        overlap = ""
        if i > 0 and overlap_budget > 0:
            taken: list[str] = []
            for k in reversed(groups[i - 1]):
                if cfg.count(" ".join([sentences[k], *taken])) > overlap_budget:
                    break
                taken.insert(0, sentences[k])
            overlap = " ".join(taken)
        first = min(spans[k][0] for k in g)
        last = max(spans[k][1] for k in g)
        out.append(u.piece(" ".join(sentences[k] for k in g), first, last, overlap_before=overlap))
    return out


def _split_by_lines(
    lines: list[str], header: list[str], footer: list[str], cfg: ChunkerConfig
) -> list[tuple[str, int, int]]:
    """Pack lines into pieces of about the target size. Each piece is (text, first line, last line)."""
    groups: list[tuple[list[str], int, int]] = []
    cur: list[str] = []
    cur_first = 0
    fixed = cfg.count("\n".join(header + footer)) if (header or footer) else 0
    for index, ln in enumerate(lines):
        if fixed + cfg.count(ln) > cfg.max_tokens:  # one line alone is too big: it must be cut
            if cur:
                groups.append((cur, cur_first, index - 1))
                cur = []
            groups.extend(([part], index, index) for part in _hard_split(ln, max(16, cfg.target_tokens - fixed), cfg))
            continue
        trial = "\n".join([*cur, ln])
        if cur and fixed + cfg.count(trial) > cfg.target_tokens:
            groups.append((cur, cur_first, index - 1))
            cur, cur_first = [ln], index
        else:
            if not cur:
                cur_first = index
            cur.append(ln)
    if cur:
        groups.append((cur, cur_first, len(lines) - 1))
    return [("\n".join([*header, *g, *footer]), first, last) for g, first, last in groups]


def _split_table(u: Unit, cfg: ChunkerConfig) -> list[Unit]:
    lines = u.text.split("\n")
    pipe = len(lines) > 2 and re.match(r"^\s*\|?\s*:?-{2,}", lines[1]) is not None
    header, rows = (lines[:2], lines[2:]) if pipe else ([], lines)
    skip = len(header)  # a piece is cited by its own rows, not by the header repeated from the first page
    return [u.piece(t, skip + a, skip + b) for t, a, b in _split_by_lines(rows, header, [], cfg)]


def _split_code(u: Unit, cfg: ChunkerConfig) -> list[Unit]:
    lines = u.text.split("\n")
    fence = re.match(r"^\s{0,3}(`{3,}|~{3,})", lines[0]) if len(lines) >= 2 else None
    if fence is None:
        return [u.piece(t, a, b) for t, a, b in _split_by_lines(lines, [], [], cfg)]
    mark = fence.group(1)
    # a block cut off at the end of the file has no closing fence: its last line is code, not a footer to repeat
    closed = re.match(rf"^\s{{0,3}}{re.escape(mark[0])}{{{len(mark)},}}\s*$", lines[-1]) is not None
    header, footer, body = [lines[0]], ([lines[-1]] if closed else []), lines[1:-1] if closed else lines[1:]
    return [u.piece(t, 1 + a, 1 + b) for t, a, b in _split_by_lines(body, header, footer, cfg)]


def _split_list(u: Unit, cfg: ChunkerConfig) -> list[Unit]:
    items: list[str] = []
    spans: list[list[int]] = []  # first and last line of each item
    for index, ln in enumerate(u.text.split("\n")):
        if re.match(r"^([-*+]|\d{1,9}[.)])\s+", ln) or not items:
            items.append(ln)
            spans.append([index, index])
        else:
            items[-1] += "\n" + ln
            spans[-1][1] = index
    return [u.piece(t, spans[a][0], spans[b][1]) for t, a, b in _split_by_lines(items, [], [], cfg)]


def explode(u: Unit, cfg: ChunkerConfig) -> list[Unit]:
    """Return the unit unchanged if it fits; otherwise split it into pieces that each fit. Every piece carries the
    pages and original lines of its own text, so a citation points at the right page."""
    if cfg.count(u.text) <= cfg.max_tokens:
        return [u]
    if u.kind == "table":
        return _split_table(u, cfg)
    if u.kind == "code":
        return _split_code(u, cfg)
    if u.kind == "list":
        return _split_list(u, cfg)
    if u.kind in ("paragraph", "quote", "html", "heading"):
        if "\n\n" in u.text:
            out: list[Unit] = []
            line = 0
            for p in u.text.split("\n\n"):
                height = p.count("\n") + 1
                if p.strip():
                    out.extend(explode(u.piece(p, line, line + height - 1, overlap_before=""), cfg))
                line += height + 1  # the blank line between pieces
            return out
        return _split_paragraph(u, cfg)
    return _split_paragraph(u, cfg)


# ---------------------------------------------------------------------------- content-defined cuts
def _cut_here(u: Unit, tokens: int, cfg: ChunkerConfig) -> bool:
    """Deterministic pseudo-random decision based only on the unit's own text."""
    span = max(1, cfg.target_tokens - cfg.min_tokens)
    probability = min(1.0, tokens / span)
    h = int.from_bytes(hashlib.sha256(u.text.encode("utf-8")).digest()[:8], "big")
    return (h % 1_000_000) < probability * 1_000_000


def _pack_section(units: list[Unit], cfg: ChunkerConfig) -> list[list[Unit]]:
    groups: list[list[Unit]] = []
    cur: list[Unit] = []
    cur_tokens = 0
    for u in units:
        t = cfg.count(u.text)
        only_headings = all(x.kind == "heading" for x in cur)
        if cur and cur_tokens + t > cfg.max_tokens and not only_headings:
            groups.append(cur)
            cur, cur_tokens = [], 0
        cur.append(u)
        cur_tokens += t
        if cur_tokens >= cfg.min_tokens and u.kind != "heading" and _cut_here(u, t, cfg):
            groups.append(cur)
            cur, cur_tokens = [], 0
    if cur:
        groups.append(cur)
    if cfg.merge_tail and len(groups) > 1:
        tail_tokens = sum(cfg.count(x.text) for x in groups[-1])
        prev_tokens = sum(cfg.count(x.text) for x in groups[-2])
        if tail_tokens < cfg.min_tokens and prev_tokens + tail_tokens <= cfg.max_tokens:
            groups[-2].extend(groups[-1])
            groups.pop()
    return groups


def _sections(units: list[Unit]) -> list[list[Unit]]:
    sections: list[list[Unit]] = []
    for u in units:
        if u.kind == "heading" or not sections:
            sections.append([u])
        else:
            sections[-1].append(u)
    return sections


def chunk_units(units: list[Unit], cfg: ChunkerConfig | None = None) -> list[Chunk]:
    cfg = cfg or ChunkerConfig()
    chunks: list[Chunk] = []
    sections = _sections(units)
    has_body = any(any(u.kind != "heading" for u in sec) for sec in sections)
    for index, section in enumerate(sections):
        path = section[-1].section_path
        below = sections[index + 1][0].section_path if index + 1 < len(sections) else ()
        has_children = len(below) > len(path) and below[: len(path)] == path
        if has_body and has_children and all(u.kind == "heading" for u in section):
            # A heading with no body of its own (e.g. a chapter title directly above a subsection) would
            # be a one-line chunk of pure noise. Its text lives on in the section path of every chunk below.
            continue
        pieces = [p for u in section for p in explode(u, cfg)]
        for group in _pack_section(pieces, cfg):
            text = "\n\n".join(u.text for u in group)
            pages = [u.page for u in group if u.page is not None]
            last_pages = [p for u in group if (p := u.last_page) is not None]
            langs = {u.language for u in group if u.language}
            chunks.append(
                Chunk(
                    ordinal=len(chunks),
                    text=text,
                    kinds=tuple(dict.fromkeys(u.kind for u in group)),
                    section_path=group[0].section_path,
                    content_hash=content_hash(text),
                    tokens=cfg.count(text),
                    page_start=min(pages) if pages else None,
                    page_end=max(last_pages) if last_pages else None,
                    start_line=min(u.start_line for u in group),
                    end_line=max(u.end_line for u in group),
                    language=next(iter(langs)) if len(langs) == 1 else None,
                    overlap_before=group[0].overlap_before,
                )
            )
    return chunks
