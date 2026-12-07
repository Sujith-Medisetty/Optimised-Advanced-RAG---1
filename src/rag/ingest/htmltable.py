"""HTML tables as compact pipe tables.

PDF parsers (LlamaParse, Azure) write tables as HTML, usually on ONE long line. Left like that a table is useless to
search and to read: a third of its characters are tags, and the chunker can only cut a single line by words, so big
tables were cut in the middle of a cell and later pieces lost their column headers (a number with no year above it).

Here a table becomes rows of a Markdown pipe table, one row per line:
  * the header row(s) are found (`<thead>`, or leading rows made of `<th>` cells) and merged into one header line;
  * `colspan` and `rowspan` are expanded so every row has the same columns and can be read on its own;
  * a table that continues on the next page (no header of its own, same number of columns) takes the header of the
    table before it.
The chunker already splits long pipe tables between rows and repeats the header in every piece."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from html.parser import HTMLParser

_MAX_SPAN = 50  # a hostile colspan must not blow up memory
_MAX_HEADER_ROWS = 3
_PLAIN_ATTRS = frozenset(("colspan", "rowspan", "style", "class", "align", "valign", "width", "height", "bgcolor",
                          "scope", "id"))
_TABLE_START = re.compile(r"^\s*<(?:table|thead|tbody|tr)\b", re.IGNORECASE)


@dataclass(frozen=True)
class PipeTable:
    text: str
    header: tuple[str, ...] | None  # the merged header cells, kept so a continuation table can reuse them
    columns: int  # width before empty columns were dropped: what a continuation table must match


class _Cell:
    __slots__ = ("text", "th", "colspan", "rowspan")

    def __init__(self, th: bool, colspan: int, rowspan: int) -> None:
        self.text: list[str] = []
        self.th, self.colspan, self.rowspan = th, colspan, rowspan


class _Rows(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[tuple[list[_Cell], bool]] = []  # cells, whether the row is inside <thead>
        self.outside: list[str] = []  # text that belongs to no cell (a caption, a stray sentence)
        self._row: list[_Cell] | None = None
        self._cell: _Cell | None = None
        self._in_head = False
        self._row_head = False
        # something was seen that the pipe table cannot carry (a comment, a declaration, an attribute with words)
        self.lossy = False

    def _close_cell(self) -> None:
        if self._cell is not None and self._row is not None:
            self._row.append(self._cell)
        self._cell = None

    def _close_row(self) -> None:
        self._close_cell()
        if self._row is not None:
            self.rows.append((self._row, self._row_head))
        self._row = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if any(k not in _PLAIN_ATTRS for k, _ in attrs):
            self.lossy = True
        if tag == "thead":
            self._in_head = True
        elif tag in ("tbody", "tfoot"):
            self._close_row()
            self._in_head = False
        elif tag == "tr":
            self._close_row()
            self._row, self._row_head = [], self._in_head
        elif tag in ("td", "th"):
            self._close_cell()
            if self._row is None:  # a cell with no <tr> around it: keep going with an implied row
                self._row, self._row_head = [], self._in_head
            a = {k: (v or "") for k, v in attrs}
            self._cell = _Cell(tag == "th", _span(a.get("colspan")), _span(a.get("rowspan")))
        elif tag in ("br", "p", "div", "li") and self._cell is not None:
            self._cell.text.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th"):
            self._close_cell()
        elif tag == "tr":
            self._close_row()
        elif tag == "thead":
            self._close_row()
            self._in_head = False

    def handle_comment(self, data: str) -> None:
        self.lossy = True

    def handle_decl(self, decl: str) -> None:
        self.lossy = True

    def handle_pi(self, data: str) -> None:
        self.lossy = True

    def unknown_decl(self, data: str) -> None:
        self.lossy = True

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.text.append(data)
        elif data.strip():
            self.outside.append(data.strip())

    def close(self) -> None:
        super().close()
        self._close_row()


def _span(value: str | None) -> int:
    try:
        return max(1, min(_MAX_SPAN, int(str(value).strip()))) if value else 1
    except ValueError:
        return 1


def _clean(cell: _Cell) -> str:
    return " ".join("".join(cell.text).split())


def looks_like_table(html: str) -> bool:
    return _TABLE_START.match(html) is not None


def _grid(rows: list[tuple[list[_Cell], bool]]) -> tuple[list[list[str]], list[bool]]:
    """Rows of equal width with spans expanded, and whether each row is a header row."""
    grid: list[list[str]] = []
    is_header: list[bool] = []
    carry: dict[int, tuple[str, int]] = {}  # column -> (text, rows still to fill) for rowspan
    for cells, in_head in rows:
        out: list[str] = []
        i = 0
        while True:
            col = len(out)
            if col in carry:
                text, left = carry[col]
                out.append(text)
                if left <= 1:
                    del carry[col]
                else:
                    carry[col] = (text, left - 1)
                continue
            if i >= len(cells):
                break
            cell = cells[i]
            i += 1
            text = _clean(cell)
            for k in range(cell.colspan):
                value = text if (k == 0 or cell.th) else ""  # a spanning heading repeats over its columns
                out.append(value)
                if cell.rowspan > 1:
                    carry[len(out) - 1] = (value, cell.rowspan - 1)
        filled = [c for c in cells if _clean(c)]
        head = in_head or (bool(filled) and any(c.th for c in cells) and all(c.th for c in filled))
        grid.append(out)
        is_header.append(head)
    width = max((len(r) for r in grid), default=0)
    return [r + [""] * (width - len(r)) for r in grid], is_header


def _attach_notes(rows: list[list[str]]) -> list[list[str]]:
    """Budget and report tables put a long description under a row, in a cell that spans the whole width. On its own
    line it is cut away from the figures it explains when the table is split, so it joins the row above."""
    out: list[list[str]] = []
    for r in rows:
        alone = len(r) > 1 and bool(r[0]) and not any(r[1:])
        if alone and len(r[0]) > 60 and out and any(out[-1][1:]):
            out[-1] = [f"{out[-1][0]} — {r[0]}", *out[-1][1:]]
        else:
            out.append(r)
    return out


def _escape(cell: str) -> str:
    return cell.replace("\\", "\\\\").replace("|", "\\|")


def _line(cells: list[str] | tuple[str, ...]) -> str:
    return "| " + " | ".join(_escape(c) for c in cells) + " |"


def to_pipe_table(html: str, inherit: tuple[str, ...] | None = None) -> PipeTable | None:
    """The table as a pipe table, or None when `html` is not a plain table (then it stays as it was).
    `inherit` is the header of the table just before, used when this one has none and has as many columns."""
    parser = _Rows()
    try:
        parser.feed(html)
        parser.close()
    except Exception:  # noqa: BLE001 - malformed markup: keep the original text rather than lose it
        return None
    if parser.outside or parser.lossy or not parser.rows:
        return None
    grid, is_header = _grid(parser.rows)
    if not grid or not grid[0]:
        return None
    head_rows = 0
    while head_rows < min(len(grid), _MAX_HEADER_ROWS) and is_header[head_rows]:
        head_rows += 1
    if head_rows == len(grid):  # nothing but headings: it is data, not a header over nothing
        head_rows = 0
    body = _attach_notes(grid[head_rows:])
    width = len(grid[0])
    header: tuple[str, ...] | None = None
    if head_rows:
        header = tuple(" ".join(dict.fromkeys(t for t in (r[c] for r in grid[:head_rows]) if t)) for c in range(width))
    elif inherit and len(inherit) == width:
        header = inherit
    if not any(cell for r in body for cell in r):
        return None
    keep = [c for c in range(width) if any(r[c] for r in grid) or (header is not None and header[c])]

    def pick(r: Sequence[str]) -> list[str]:
        return [r[c] for c in keep]

    lines: list[str] = []
    if header:
        lines += [_line(pick(list(header))), "| " + " | ".join("---" for _ in keep) + " |"]
    lines += [_line(pick(r)) for r in body]
    return PipeTable("\n".join(lines), header, width)
