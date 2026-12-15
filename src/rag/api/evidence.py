"""Which sentences of a cited passage support each sentence that cites it.

A passage can be a page long; showing its first lines (as a snippet) does not show why it was cited. A citation covers
the text written since the previous citation on its line (its span: one `[n]` at the end of a paragraph from one source
covers the whole paragraph). For every sentence of that span and every source it cites, we pick the place(s) in the
passage that share the most content words and numbers with it: a second place is added when the fact is spread over
two parts of the passage. When nothing in the passage clearly matches, the sentence is shown with no quote ("no
matching text") rather than a weak one. Numbers of the sentence found in none of its cited passages are listed (they
may be calculated, or not from the documents). Plain word overlap, no model call: cheap and deterministic, in every
chat."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

from rag.api.sentences import _CITE as _REF
from rag.api.sentences import _INLINE, _ends, prose_parts

MAX_QUOTE = 360
MIN_SHARE = 0.34  # a quote holding less of the sentence's content words is not shown as its evidence
MAX_PLACES = 2  # places quoted for one sentence from one passage
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_GROUP = re.compile(r"((?:\[\d{1,3}\])+)")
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


@lru_cache(maxsize=4096)  # an answer asks for the same passage windows once per sentence
def _words(text: str) -> frozenset[str]:
    # a crude stem (first 5 letters) lets "killed"/"killing" and "tricked"/"tricks" meet
    return frozenset(w[:5] for w in _WORD.findall(text.lower()) if len(w) > 2 and w not in _STOP)


_RULE = re.compile(r"^[\s|:\-]+$")  # the "| --- | --- |" line under a table header
_HEADER_CHARS = 160


@lru_cache(maxsize=256)  # each cited passage is split once per answer, not once per sentence that cites it
def _sentences(text: str) -> tuple[str, ...]:
    out: list[str] = []
    for block in re.split(r"\n\s*\n|\n(?=\s*(?:[-*]|\d+[.)]|#|\|))", text):
        out.extend(s for s in re.split(r"(?<=[.!?”\"])\s+(?=[A-Z“\"(])", _plain(block)) if s and not _RULE.match(s))
    return tuple(out)


def _table_header(passage: str) -> str:
    """The header line of the pipe table in a passage ("| | 2026 | 2027 |"), or "" when there is none."""
    lines = passage.split("\n")
    for a, b in zip(lines, lines[1:], strict=False):
        if a.lstrip().startswith("|") and _RULE.match(b) and "-" in b:
            return _plain(a)[:_HEADER_CHARS]
    return ""


def _split(claim: str) -> list[str]:
    """A claim's sentences, cut where the shared splitter cuts (so "Dr." or "Fig. 2" does not end one)."""
    out, start = [], 0
    for end in [*_ends(claim, 0), len(claim)]:
        out.append(claim[start:end].strip())
        start = end
    return [x for x in out if x]


def claims(answer: str) -> list[tuple[str, list[int]]]:
    """(the words a reference group supports, the reference numbers in it), in reading order. A group supports what
    was written since the previous group (or the start of the line)."""
    found: list[tuple[str, list[int]]] = []
    lines = [ln for code, part in prose_parts(answer, inline=False) if not code for ln in part.split("\n")]
    for line in lines:
        line = re.sub(r"^\s*(?:[-+*]|\d+[.)])\s+", "", line)  # a list marker is not part of the claim
        code = [(c.start(), c.end()) for c in _INLINE.finditer(line)]  # `rows[1]` is code, not a citation
        pos = 0
        for m in _GROUP.finditer(line):
            if any(a <= m.start() < b for a, b in code):
                continue
            claim = _plain(_REF.sub(" ", line[pos:m.start()]))
            if claim:
                found.append((claim, [int(n) for n in _REF.findall(m.group(1))]))
            pos = m.end()
    return found


def numbers(text: str) -> set[str]:
    """Plain numbers of a text, written without thousands separators ("1,859" and "1859" are one number)."""
    out = set()
    for n in _NUMBER.findall(text):
        n = re.sub(r",(?=\d{3}\b)", "", n).rstrip(".,")
        out.add(n[:-2] if n.endswith(".0") else n)
    return out


def _places(sentence: str, passage: str) -> list[str]:
    """Up to MAX_PLACES quotes of the passage for one sentence: the best, then one more from elsewhere in the passage
    when it holds at least two of the sentence's words (or numbers) the first does not. Empty when the places together
    hold less than MIN_SHARE of the sentence's content words: a long sentence backed by two parts of a passage is
    judged by both, as the card shows both."""
    first = _best(sentence, passage)
    nums = numbers(sentence)
    if first is None or first[2] < 2:
        return []
    out = [first[0]]
    missing = (_words(sentence) - _words(first[0])) | {f"#{n}" for n in nums - numbers(first[0])}
    if len(missing) >= 2:
        rest = " ".join(_plain(passage).replace(first[0].split("\n")[-1].rstrip("…"), " ").split())
        second = _best(" ".join(w.lstrip("#") for w in missing), rest)
        if second and second[2] >= 2 and second[0] not in first[0]:
            out.append(second[0])
    wanted = _words(sentence)
    held = wanted & frozenset().union(*(_words(q) for q in out))
    return out[:MAX_PLACES] if wanted and len(held) / len(wanted) >= MIN_SHARE else []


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
    """Add to each cited source "quotes": one entry per sentence it backs, {"for": the sentence, "places": the
    passage's matching text (0 to 2 quotes), "numbers_not_found": the sentence's numbers in none of the passages it
    cites}; and "evidence", the best single quote (older pages show it). `passages` maps the reference number to the
    full text the model was shown. Mutates `sources`."""
    quotes: dict[int, list[dict[str, Any]]] = {}
    best: dict[int, tuple[float, str]] = {}
    for claim, refs in claims(answer):
        for sentence in _split(claim):
            if not re.search(r"[A-Za-z0-9]{2}", sentence):
                continue
            cited = " ".join(passages.get(n, "") for n in refs)
            lost = sorted(numbers(sentence) - numbers(cited)) if cited.strip() else []
            for n in refs:
                if n not in passages:
                    continue
                places = _places(sentence, passages[n])
                quotes.setdefault(n, []).append({"for": sentence, "places": places, "numbers_not_found": lost})
                if places:
                    share = (_best(sentence, passages[n]) or ("", 0.0, 0))[1]
                    if share > best.get(n, (-1.0, ""))[0]:
                        best[n] = (share, places[0])
    for s in sources:
        if s["n"] in quotes:
            s["quotes"] = quotes[s["n"]]
        if s["n"] in best:
            s["evidence"] = best[s["n"]][1]
