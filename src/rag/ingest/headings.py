"""Heading text as people read it. PDF parsers often wrap headings in formatting (`<u>**1.3 Title**</u>`); that markup
is noise in section names, citations and embeddings. Their heading levels can also be inconsistent, so dotted numbering
("1.2", "2.4.1") places a numbered section directly below its numbered parent. This only applies when that parent
heading really exists in the document, and for a document whose levels are already right it changes nothing."""

from __future__ import annotations

import re

_TAGS = re.compile(r"</?[A-Za-z][^>]*>")
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_STARS = re.compile(r"\*+")
_BOLD_UNDERSCORE = re.compile(r"(?<!\w)__(.+?)__(?!\w)")
_NUMBER = re.compile(r"^(\d{1,3}(?:\.\d{1,3}){0,5})[.)]?\s+\S")


def clean_heading(text: str) -> str:
    out = _LINK.sub(r"\1", _TAGS.sub("", text))
    out = _BOLD_UNDERSCORE.sub(r"\1", _STARS.sub("", out))
    return " ".join(out.split()) or text.strip()


def effective_level(name: str, tag_level: int, seen: dict[str, int]) -> int:
    """The level to nest a heading at. `seen` maps the section numbers met so far in this document to their levels.
    A dotted number ("1.3") goes one level below its nearest numbered ancestor ("1"); everything else keeps the level
    the parser gave it."""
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
