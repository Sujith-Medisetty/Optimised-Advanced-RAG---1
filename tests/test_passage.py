"""A cited passage is shown readable: no line numbers, real tables, one block per line."""

from __future__ import annotations

from rag.api.passage import readable, table_markdown

SAMPLE = [
    '   58  <table><thead><tr><th>Test Name</th><th>In Range</th><th>Out Of Range</th><th>Reference Range</th></tr></thead>'
    '<tbody><tr><td>COPPER</td><td>81</td><td></td><td>70-175 mcg/dL</td></tr></tbody></table>',
    "   59  ",
    "   60  (Note)",
    "   61  This test was developed and its performance characteristics have been determined by the lab.",
    "   62  ",
    "   63  SELENIUM 127 63-160 mcg/L",
]


def test_line_numbers_go_and_each_line_stays_its_own_paragraph() -> None:
    out = readable(SAMPLE[2:])
    assert out == ("(Note)\n\nThis test was developed and its performance characteristics have been determined by the lab."
                   "\n\nSELENIUM 127 63-160 mcg/L")
    assert not out.startswith("60") and "61  " not in out and "61 This" not in out


def test_an_html_table_becomes_a_real_markdown_table_with_empty_cells_kept() -> None:
    out = readable(SAMPLE[:1])
    assert out.splitlines() == ["| Test Name | In Range | Out Of Range | Reference Range |",
                                "| --- | --- | --- | --- |",
                                "| COPPER | 81 |  | 70-175 mcg/dL |"]
    assert "<" not in out


def test_a_table_spread_over_several_lines_and_ragged_rows_still_line_up() -> None:
    lines = ["  10  <table>", "  11  <tr><th>A</th><th>B</th><th>C</th></tr>", "  12  <tr><td>1</td><td>x | y</td></tr>",
             "  13  </table>", "  14  after"]
    out = readable(lines).splitlines()
    assert out[0] == "| A | B | C |" and out[2] == "| 1 | x \\| y |  |"
    assert out[-1] == "after"


def test_a_table_cut_by_the_edge_of_the_passage_keeps_its_words_without_tags() -> None:
    out = readable(["  5  <table><tr><td>COPPER</td><td>81</td>"])
    assert out == "COPPER 81"


def test_markdown_tables_and_lists_are_kept_together() -> None:
    lines = ["  1  | a | b |", "  2  | - | - |", "  3  | 1 | 2 |", "  4  - one", "  5  - two", "  6  plain"]
    assert readable(lines) == "| a | b |\n| - | - |\n| 1 | 2 |\n\n- one\n- two\n\nplain"


def test_an_empty_table_gives_nothing() -> None:
    assert table_markdown("<table></table>") == ""
