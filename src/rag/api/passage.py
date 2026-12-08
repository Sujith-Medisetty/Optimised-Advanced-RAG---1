"""Make a cited passage readable. Parsed documents carry line numbers in front of every line and, for tables, raw HTML;
shown as-is they run together ("60 (Note) 61 This test ...", "<table><thead>..."). This returns clean markdown: the
numbers gone, one block per line (a table or list stays together), and every HTML table as a real table."""

from __future__ import annotations

import re
from html.parser import HTMLParser

_NUMBER = re.compile(r"^\s*\d+(?:  | \t|\t)")  # "   58  text": the number the reader tools put before each line
_TABLE = re.compile(r"<table\b.*?</table\s*>", re.I | re.S)
_TAG = re.compile(r"</?[a-z][^>]*>", re.I)
_ROW = re.compile(r"^\s*\|")
_LIST = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")


class _Cells(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[str]] = []
        self._cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th"):
            if not self.rows:
                self.rows.append([])
            self._cell = []
        elif tag == "br" and self._cell is not None:
            self._cell.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th") and self._cell is not None and self.rows:
            self.rows[-1].append(" ".join("".join(self._cell).split()))
            self._cell = None

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)


def table_markdown(html: str) -> str:
    """One HTML table as a markdown table (the first row is the header). Empty if it holds no cells."""
    parser = _Cells()
    parser.feed(html)
    rows = [r for r in parser.rows if any(c for c in r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [[c.replace("|", "\\|") for c in r] + [""] * (width - len(r)) for r in rows]
    def line(cells: list[str]) -> str:
        return "| " + " | ".join(cells) + " |"

    return "\n".join([line(rows[0]), line(["---"] * width), *[line(r) for r in rows[1:]]])


def readable(lines: list[str]) -> str:
    """Markdown for a cited passage given its raw lines (numbered, possibly with HTML tables)."""
    text = "\n".join(_NUMBER.sub("", ln) for ln in lines)
    text = _TABLE.sub(lambda m: "\n\n" + table_markdown(m.group(0)) + "\n\n", text)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"</t[dh]\s*>", " ", text, flags=re.I)  # cells of a cut table must not run together
    text = _TAG.sub("", text)  # a table cut in half by the passage's edge: keep its words, drop the tags
    blocks: list[str] = []
    prev = ""
    for raw in text.split("\n"):
        line = raw.rstrip()
        if not line.strip():
            prev = ""
            continue
        joined = bool(blocks) and ((_ROW.match(line) and _ROW.match(prev)) or (_LIST.match(line) and _LIST.match(prev)))
        if joined:
            blocks[-1] += "\n" + line
        else:
            blocks.append(line)
        prev = line
    return "\n\n".join(blocks)
