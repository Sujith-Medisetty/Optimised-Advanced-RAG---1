"""Heading text as people read it. PDF parsers often wrap headings in formatting (`<u>**1.3 Title**</u>`); that markup
is noise in section names, citations and embeddings, and so is a stray opening quote mark or bullet (amending legal
text quotes whole articles: "‘Article 5"). Their heading levels can also be inconsistent, so dotted numbering
("1.2", "2.4.1") places a numbered section directly below its numbered parent, and a labelled heading ("Article 7",
"Chapter II") sits at the level of the first heading with the same label (a parser had put "Article 7" inside
"Article 5"). The numbering rule applies only when that parent heading really exists in the document; for a document
whose levels are already right neither rule changes anything."""

from __future__ import annotations

import re

_TAGS = re.compile(r"</?[A-Za-z][^>]*>")
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_STARS = re.compile(r"\*+")
_BOLD_UNDERSCORE = re.compile(r"(?<!\w)__(.+?)__(?!\w)")
_NUMBER = re.compile(r"^(\d{1,3}(?:\.\d{1,3}){0,5})[.)]?\s+\S")
_LEAD = re.compile(r"^[‘’'\"“”«»•·▪◦]+\s*")  # a stray opening quote mark or bullet
_LABELLED = re.compile(r"^(article|section|chapter|part|title|annex|schedule|appendix)\s+(?:\d{1,4}[a-z]?|[IVXLC]{1,8})"
                       r"(?![\w.])", re.IGNORECASE)


def clean_heading(text: str) -> str:
    out = _LINK.sub(r"\1", _TAGS.sub("", text))
    out = _BOLD_UNDERSCORE.sub(r"\1", _STARS.sub("", out))
    out = _LEAD.sub("", " ".join(out.split()))
    return out or text.strip()


def effective_level(name: str, tag_level: int, seen: dict[str, int]) -> int:
    """The level to nest a heading at. `seen` maps the section numbers met so far in this document to their levels
    (and each heading label, as "label:article", to the level of its first heading). A dotted number ("1.3") goes one
    level below its nearest numbered ancestor ("1"); a labelled heading ("Article 7") takes the level of the first
    heading with its label; everything else keeps the level the parser gave it."""
    if label := _LABELLED.match(name):
        return seen.setdefault(f"label:{label.group(1).lower()}", tag_level)
    m = _NUMBER.match(name)
    if not m:
        return tag_level
    number, level = m.group(1), tag_level
    parts = number.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        parent = ".".join(parts[:cut])
        if parent in seen:
            level = seen[parent] + 1
            break
    level = min(level, 6)
    seen[number] = level
    return level
