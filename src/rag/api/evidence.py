"""Which sentences of a cited passage support the claim that cites it.

A passage can be a page long; showing its first lines (as a snippet) does not show why it was cited. For each citation
we look at the part of the answer it supports and pick the sentence (or two) of the passage that shares the most
content words with it. Plain word overlap, no model call: cheap and deterministic. The reader judges the quote; we do
not score how well a passage supports a claim."""

from __future__ import annotations

import re
from typing import Any

MAX_QUOTE = 360
_GROUP = re.compile(r"((?:\[\d{1,3}\])+)")
_REF = re.compile(r"\[(\d{1,3})\]")
_WORD = re.compile(r"[a-z0-9]+")
_MARKUP = re.compile(r"</?[A-Za-z][^>]*>|[*_`#>]+|\[[^\]]*\]\([^)]*\)")
_STOP = frozenset((
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "could", "did", "do", "does",
    "for", "from", "had", "has", "have", "he", "her", "him", "his", "how", "i", "if", "in", "into", "is",
    "it", "its", "of", "on", "or", "our", "she", "so", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "those", "to", "was", "we", "were", "what", "when", "where", "which",
    "who", "whom", "why", "will", "with", "would", "you", "your", "also", "about", "after", "before",
    "because", "more", "most", "not", "only", "other", "some", "such", "very",
))


def _plain(text: str) -> str:
    return " ".join(_MARKUP.sub(" ", text).split())


def _words(text: str) -> set[str]:
    # a crude stem (first 5 letters) lets "killed"/"killing" and "tricked"/"tricks" meet
    return {w[:5] for w in _WORD.findall(text.lower()) if len(w) > 2 and w not in _STOP}


_RULE = re.compile(r"^[\s|:\-]+$")  # the "| --- | --- |" line under a table header
_HEADER_CHARS = 160


def _sentences(text: str) -> list[str]:
    out: list[str] = []
    for block in re.split(r"\n\s*\n|\n(?=\s*(?:[-*]|\d+[.)]|#|\|))", text):
        out.extend(s for s in re.split(r"(?<=[.!?”\"])\s+(?=[A-Z“\"(])", _plain(block)) if s and not _RULE.match(s))
    return out


def _table_header(passage: str) -> str:
    """The header line of the pipe table in a passage ("| | 2026 | 2027 |"), or "" when there is none."""
    lines = passage.split("\n")
    for a, b in zip(lines, lines[1:], strict=False):
        if a.lstrip().startswith("|") and _RULE.match(b) and "-" in b:
            return _plain(a)[:_HEADER_CHARS]
    return ""


def claims(answer: str) -> list[tuple[str, list[int]]]:
    """(the words a reference group supports, the reference numbers in it), in reading order. A group supports what
    was written since the previous group (or the start of the line)."""
    found: list[tuple[str, list[int]]] = []
    for line in answer.split("\n"):
        line = re.sub(r"^\s*(?:[-+*]|\d+[.)])\s+", "", line)  # a list marker is not part of the claim
        pos = 0
        for m in _GROUP.finditer(line):
            claim = _plain(_REF.sub(" ", line[pos:m.start()]))
            if claim:
                found.append((claim, [int(n) for n in _REF.findall(m.group(1))]))
            pos = m.end()
    return found


def best_quote(claim: str, passage: str) -> tuple[str, float] | None:
    hit = _best(claim, passage)
    return (hit[0], hit[1]) if hit else None


def _best(claim: str, passage: str) -> tuple[str, float, int] | None:
    """(quote, share of the claim's content words it holds, how many words that is)."""
    wanted = _words(claim)
    sentences = _sentences(passage)
    if not wanted or not sentences:
        return None
    best: tuple[float, int, str] | None = None
    for i in range(len(sentences)):
        for span in (1, 2):
            window = " ".join(sentences[i:i + span])
            if len(window) > MAX_QUOTE * 1.6:
                continue
            matched = len(wanted & _words(window))
            key = (round(matched / len(wanted), 3), -len(window))  # equal scores: the shorter quote wins
            if best is None or key > (round(best[0], 3), -len(best[2])):
                best = (matched / len(wanted), matched, window)
    if best is None or best[1] == 0:
        return None
    quote = best[2]
    quote = quote if len(quote) <= MAX_QUOTE else quote[:MAX_QUOTE].rstrip() + "…"
    header = _table_header(passage) if quote.startswith("|") else ""
    if header and header != quote[: len(header)]:
        quote = f"{header}\n{quote}"  # a row of figures means little without the columns they sit under
    return quote, round(best[0], 2), best[1]


def attach(answer: str, sources: list[dict[str, Any]], passages: dict[int, str]) -> None:
    """Add "evidence" (the sentence(s) of the passage that best match the claim citing it) to each cited source.
    `passages` maps the reference number to the full text the model was shown. Mutates `sources`."""
    best: dict[int, tuple[float, int, str]] = {}
    for claim, numbers in claims(answer):
        for n in numbers:
            hit = _best(claim, passages.get(n, "")) if n in passages else None
            if hit and (hit[1], hit[2]) > best.get(n, (-1.0, 0, ""))[:2]:
                best[n] = (hit[1], hit[2], hit[0])
    for s in sources:
        quote = best.get(s["n"], (0.0, 0, ""))[2]
        if quote:
            s["evidence"] = quote
