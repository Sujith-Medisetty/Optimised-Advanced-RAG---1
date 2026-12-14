"""An answer's sentences and the citations on each, by position, so citations can be judged one sentence at a time
(as in ALCE) and written back where they belong without changing a word.

- Code (fenced blocks and `inline`) is never read for citations or changed: a [1] there is an index. Inline code
  stays part of its sentence.
- A sentence ends at . ! or ? followed by a space and a new sentence; "Mr.", "U.S.", "e.g.", initials and decimals
  do not end one. A list item's marker is not a sentence; a table row is one unit.
- A citation group ([1] or [1][4]) belongs to the sentence it sits in or right after ("fact [1]." and "fact. [1]").
- A sentence without a group of its own is covered by the next group on its line: "A. B [1]." means [1] backs A and B
  (the first group after it, when the next sentence has several).

`place` writes the answer again with each sentence keeping only the numbers a test says it should: kept numbers stay
where they were, numbers a sentence takes from a later group are written at its own end ("A [1]. B [2]."), and a
group left empty goes with the space before it."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

_CITE = re.compile(r"\[(\d{1,3})\]")
# a run of references like [2] or [1][4]. One glued to a name (argv[1], items[0]) or to a bracket (a Markdown link
# label, matrix[0][1]) is code or a link, never a reference
CITE_RUN = re.compile(r"(?<![\w\]])(?:\[\d{1,3}\])+")
SPACED_RUN = re.compile(r"([ \t]*)((?<![\w\]])(?:\[\d{1,3}\])+)")
# code the answer shows, where [n] is never a reference: fenced blocks (an unclosed fence runs to the end) and `inline`
_CODE = re.compile(r"^[ \t]*(`{3,}|~{3,})[^\n]*(?:\n.*?(?:^[ \t]*\1[ \t]*$|\Z)|\Z)|`[^`\n]+`", re.S | re.M)
_FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})[^\n]*(?:\n.*?(?:^[ \t]*\1[ \t]*$|\Z)|\Z)", re.S | re.M)
_INLINE = re.compile(r"`[^`\n]+`")
_MARKER = re.compile(r"^[ \t]*(?:[-+*]|\d{1,3}[.)])[ \t]+")
_RULE = re.compile(r"^[\s|:\-]+$")  # the "| --- | --- |" line under a table header
_END = re.compile(r"[.!?][\"”’')*_]*(?=\s+[\"“‘'(*_\[]*[A-Z0-9]|\s*$)")
_ABBREV = frozenset(("mr", "mrs", "ms", "dr", "st", "jr", "sr", "no", "vs", "etc", "fig", "figs", "art", "arts", "p",
                     "pp", "para", "sec", "vol", "inc", "ltd", "co", "corp", "approx", "ca", "e.g", "i.e", "u.s",
                     "u.k", "u.n", "a.m", "p.m"))
_MARKUP = re.compile(r"[*_`#>|]+")


def prose_parts(text: str, inline: bool = True) -> list[tuple[bool, str]]:
    """The text cut into (is_code, piece) in order; joined again they give the text back unchanged. With
    inline=False only fenced blocks are cut out (`inline` code stays in its sentence, see units)."""
    parts: list[tuple[bool, str]] = []
    pos = 0
    for m in (_CODE if inline else _FENCE).finditer(text):
        parts += [(False, text[pos:m.start()]), (True, m.group(0))]
        pos = m.end()
    parts.append((False, text[pos:]))
    return parts


@dataclass
class Group:
    start: int  # where its spaces start (removing an emptied group takes them too)
    end: int
    refs: list[int]


@dataclass
class Unit:
    """One sentence (or list item, or table row): where its words are, its own citation groups, and the numbers that
    cover it (its own, or the next group's on its line)."""
    part: int  # which prose part of the answer it is in
    line: int  # which line of the answer it is on (sentences of one line share citation groups)
    start: int
    end: int  # after its closing punctuation and any group written right after it
    words_end: int  # after its last word, before its closing punctuation: where a citation is written
    text: str  # its words: no citations or Markdown marks
    groups: list[Group] = field(default_factory=list)
    refs: list[int] = field(default_factory=list)
    inherited: bool = False  # refs came from a later group on its line


def _ends(line: str, start: int) -> list[int]:
    """Where the sentences of a line end (after the punctuation), from `start`."""
    out = []
    for m in _END.finditer(line, start):
        before = line[start:m.start()].rsplit(None, 1)
        word = before[-1].lower().lstrip("(\"“") if before else ""
        initials = re.fullmatch(r"[a-z]", word) or re.fullmatch(r"(?:[a-z]\.)+[a-z]", word)
        if line[m.start()] == "." and (word in _ABBREV or initials):
            continue
        out.append(m.end())
    return out


def _plain(text: str) -> str:
    return re.sub(r" ([.,;:!?])", r"\1", " ".join(_MARKUP.sub(" ", _CITE.sub(" ", text)).split()))


def units(answer: str) -> list[Unit]:
    """The answer's sentences in reading order, with the citations covering each."""
    out: list[Unit] = []
    for pi, (code, part) in enumerate(prose_parts(answer, inline=False)):
        if code:
            continue
        pos = 0
        for li, line in enumerate(part.split("\n")):
            base, pos = pos, pos + len(line) + 1
            if not line.strip() or _RULE.match(line):
                continue
            # `inline code` reads as letters: its [1] is an index, and its dots do not end a sentence
            seen = _INLINE.sub(lambda m: "x" * len(m.group(0)), line)
            groups = [Group(base + m.start(), base + m.end(),
                            [int(n) for n in _CITE.findall(m.group(2))]) for m in SPACED_RUN.finditer(seen)]
            # a group reads as spaces when looking for sentence ends ("fact. [1] Next" ends after "fact.")
            masked = list(seen)
            for g in groups:
                masked[g.start - base:g.end - base] = " " * (g.end - g.start)
            flat = "".join(masked)
            body = _MARKER.match(flat)
            first = body.end() if body else len(flat) - len(flat.lstrip())
            cuts = [first] + ([] if flat.lstrip().startswith("|") else _ends(flat, first)) + [len(flat)]
            line_units: list[Unit] = []
            for a, b in zip(cuts, cuts[1:], strict=False):
                words = flat[a:b].strip()
                if not _plain(words):
                    continue
                lead = a + (len(flat[a:b]) - len(flat[a:b].lstrip()))
                close = lead + len(flat[lead:b].rstrip())
                words_end = close - (len(words) - len(words.rstrip(".!?\"”’')*_:;,")))
                line_units.append(Unit(pi, (pi << 20) + li, base + lead, base + close, base + words_end,
                                       _plain(line[lead:close])))
            for g in groups:  # a group belongs to the sentence it sits in, or to the one just before it
                owner = next((u for u in reversed(line_units) if u.start <= g.start + (g.end - g.start)), None)
                owner = owner or (line_units[0] if line_units else None)
                if owner is not None:
                    owner.groups.append(g)
                    owner.end = max(owner.end, g.end)
            for i, u in enumerate(line_units):
                u.refs = list(dict.fromkeys(n for g in u.groups for n in g.refs))
                if not u.refs:  # covered by the next group on its line
                    later = next((v for v in line_units[i + 1:] if v.groups), None)
                    if later is not None:  # the first group after it covers it (the text since the previous group)
                        u.refs, u.inherited = list(dict.fromkeys(later.groups[0].refs)), True
            out.extend(line_units)
    return out


def place(answer: str, keep: Callable[[int, int], bool]) -> tuple[str, int]:
    """The answer with sentence i keeping citation n only when keep(i, n). On each line, from the end: a sentence's own
    groups keep the numbers it keeps; a sentence covered by a later group gets its own group at its end only when it
    keeps a different set than that later group shows ("A. B [1][2]." with [1] backing A and [2] backing B becomes
    "A [1]. B [2]."; with both backing both it stays as written). A sentence that keeps nothing before a group that
    keeps something still reads as covered by it: a citation cannot be written as "none". Returns the text and how
    many citations no longer cover a sentence they covered (one citation taken from two sentences counts twice; a
    sentence that still reads as covered by a number counts nothing for it)."""
    found = units(answer)
    parts = prose_parts(answer, inline=False)
    edits: dict[int, list[tuple[int, int, str]]] = {}  # part -> (start, end, replacement)
    removed = 0
    lines: dict[int, list[int]] = {}
    for i, u in enumerate(found):
        lines.setdefault(u.line, []).append(i)
    for idx in lines.values():
        carry: list[int] = []  # what the next shown group to the right holds, as the text now stands
        for i in reversed(idx):
            u = found[i]
            kept = [n for n in u.refs if keep(i, n)]
            if u.groups:
                removed += len(u.refs) - len(kept)
                shown = []
                for g in u.groups:
                    mine = [n for n in g.refs if n in kept]
                    shown.append(mine)
                    space = parts[u.part][1][g.start:g.end].split("[", 1)[0]
                    edits.setdefault(u.part, []).append(
                        (g.start, g.end, space + "".join(f"[{n}]" for n in mine) if mine else ""))
                carry = next((m for m in shown if m), carry)  # an emptied group is gone: the next one covers more
            elif u.inherited and kept and set(kept) != set(carry):
                edits.setdefault(u.part, []).append((u.words_end, u.words_end, " " + "".join(f"[{n}]" for n in kept)))
                removed += len(u.refs) - len(kept)
                carry = kept
            elif u.inherited:
                removed += sum(n not in carry for n in u.refs)
    out = []
    for pi, (_, part) in enumerate(parts):
        for start, end, new in sorted(edits.get(pi, []), reverse=True):
            part = part[:start] + new + part[end:]
        out.append(part)
    return "".join(out), removed
