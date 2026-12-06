"""HTML tables from PDF parsers become pipe tables the chunker can split between rows."""

from __future__ import annotations

from rag.ingest.chunker import ChunkerConfig, chunk_units
from rag.ingest.htmltable import to_pipe_table
from rag.ingest.normalize import NormalizeConfig, normalize_markdown
from rag.ingest.units import split_units


def chunks_of(md: str, **cfg: int):  # noqa: ANN202
    doc = normalize_markdown(md, NormalizeConfig())
    return chunk_units(split_units(doc), ChunkerConfig(**cfg) if cfg else None)


def test_header_row_and_body_become_a_pipe_table() -> None:
    t = to_pipe_table("<table><tr><td></td><th>2026</th><th>2027</th></tr><tr><td>Rent</td><td>5</td><td>7</td></tr></table>")
    assert t is not None
    assert t.text.split("\n") == ["|  | 2026 | 2027 |", "| --- | --- | --- |", "| Rent | 5 | 7 |"]
    assert t.header == ("", "2026", "2027")


def test_thead_is_the_header_and_cells_are_cleaned() -> None:
    t = to_pipe_table("<table><thead><tr><td>Item</td><td>Cost</td></tr></thead>"
                      "<tbody><tr><td>A<br>b &amp; c</td><td>1|2</td></tr></tbody></table>")
    assert t is not None and t.text.split("\n")[0] == "| Item | Cost |"
    assert t.text.split("\n")[2] == "| A b & c | 1\\|2 |"


def test_colspan_and_rowspan_are_expanded_so_each_row_stands_alone() -> None:
    t = to_pipe_table("<table><tr><th rowspan='2'>Region</th><th colspan='2'>Sales</th></tr>"
                      "<tr><th>Q1</th><th>Q2</th></tr>"
                      "<tr><td>North</td><td>1</td><td>2</td></tr></table>")
    assert t is not None
    rows = t.text.split("\n")
    assert rows[0] == "| Region | Sales Q1 | Sales Q2 |"  # two header rows merged, the spanning heading repeated
    assert rows[2] == "| North | 1 | 2 |"


def test_a_table_without_a_header_is_just_rows() -> None:
    t = to_pipe_table("<table><tr><td>a</td><td>b</td></tr><tr><td>c</td><td>d</td></tr></table>")
    assert t is not None and t.header is None
    assert t.text == "| a | b |\n| c | d |"


def test_a_continuation_without_header_takes_the_previous_header() -> None:
    first = to_pipe_table("<table><tr><th>Year</th><th>Amount</th></tr><tr><td>2026</td><td>5</td></tr></table>")
    assert first is not None
    more = to_pipe_table("<tr><td>2027</td><td>9</td></tr></table>", first.header)
    assert more is not None
    assert more.text.split("\n")[:2] == ["| Year | Amount |", "| --- | --- |"]
    other = to_pipe_table("<tr><td>x</td><td>y</td><td>z</td></tr>", first.header)  # different width: not the same table
    assert other is not None and other.header is None


def test_a_long_description_row_joins_the_row_above() -> None:
    note = "Funding proposed for the department to renew its programme of work over the next five years."
    t = to_pipe_table(f"<table><tr><th>Item</th><th>Total</th></tr><tr><td>Programme</td><td>5</td></tr>"
                      f"<tr><td colspan='2'>{note}</td></tr></table>")
    assert t is not None and len(t.text.split("\n")) == 3
    assert t.text.split("\n")[2] == f"| Programme — {note} | 5 |"


def test_text_outside_the_cells_keeps_the_original() -> None:
    assert to_pipe_table("<table><caption>Sales</caption><tr><td>a</td></tr></table>") is None
    assert to_pipe_table("not a table") is None


def test_a_hostile_colspan_is_capped() -> None:
    t = to_pipe_table("<table><tr><td colspan='999999999'>x</td></tr></table>")
    assert t is not None and t.text.count("|") < 200


def test_a_big_html_table_is_split_between_rows_and_every_piece_keeps_its_header() -> None:
    rows = "".join(f"<tr><td>Measure number {i} with a fairly long label</td><td>{i}</td><td>{i * 2}</td><td>{i * 3}</td></tr>"
                   for i in range(1, 160))
    html = ("<table><tr><td></td><th>2026-27</th><th>2027-28</th><th>Total</th></tr>" + rows + "</table>")  # ONE line
    cs = [c for c in chunks_of("## Budget\n\n" + html) if "table" in c.kinds]
    assert len(cs) > 2
    seen = 0
    for c in cs:
        lines = [ln for ln in c.text.split("\n") if ln.strip() and not ln.startswith("#")]
        assert lines[0].startswith("|  | 2026-27") and lines[1].startswith("| ---")  # header repeated
        assert all(ln.startswith("|") and ln.endswith("|") for ln in lines)  # never cut inside a row
        assert "<t" not in c.text
        seen += sum("Measure number" in ln for ln in lines)
    assert seen == 159  # nothing lost


def test_a_table_split_across_a_page_break_keeps_its_columns_labelled() -> None:
    top = "<table><tr><th>Year</th><th>Amount</th></tr><tr><td>2026</td><td>5</td></tr></table>"
    rest = "<tr><td>2027</td><td>9</td></tr></table>"
    cs = chunks_of(f"## Money\n\n{top}\n\n\f\n{rest}\n")
    text = "\n".join(c.text for c in cs)
    assert text.count("| Year | Amount |") == 2 and "| 2027 | 9 |" in text


def test_a_table_row_is_quoted_with_its_column_header() -> None:
    from rag.api.evidence import best_quote

    table = ("| | 2026-27 | 2027-28 | Total |\n| --- | --- | --- | --- |\n"
             "| Bringing Canadians together | 797 | 1,243 | 5,026 |\n| Connecting communities | 5 | 407 | 1,341 |")
    quote, _ = best_quote("Bringing Canadians together gets 1,243 in 2027-28", table)  # type: ignore[misc]
    assert quote.startswith("| | 2026-27 | 2027-28 | Total |")
    assert "Bringing Canadians together" in quote and "1,243" in quote and "---" not in quote


def test_anything_the_table_cannot_carry_keeps_the_original_text() -> None:
    assert to_pipe_table("<table><tr><td>a</td></tr></table>\n<!DOCTYPE note>") is None
    assert to_pipe_table("<table><tr><td>a</td></tr></table><!-- kept -->") is None
    assert to_pipe_table("<table><tr><td title='words in an attribute'>a</td></tr></table>") is None
    assert to_pipe_table("<table><tr><td>a</td></tr></table>\ntrailing words") is None
