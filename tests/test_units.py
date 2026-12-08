from __future__ import annotations

import re

from rag.ingest.normalize import normalize_markdown
from rag.ingest.units import split_units


def units(md: str):  # type: ignore[no-untyped-def]
    return split_units(normalize_markdown(md))


def test_kinds_and_section_paths() -> None:
    md = (
        "# Billing\n\nIntro text.\n\n## Refunds\n\nRefunds take 5 days.\n\n- one\n- two\n\n"
        "| a | b |\n|---|---|\n| 1 | 2 |\n\n```python\nx = 1\n```\n\n### Edge cases\n\nLast."
    )
    got = [(u.kind, u.section_path) for u in units(md)]
    assert got == [
        ("heading", ("Billing",)),
        ("paragraph", ("Billing",)),
        ("heading", ("Billing", "Refunds")),
        ("paragraph", ("Billing", "Refunds")),
        ("list", ("Billing", "Refunds")),
        ("table", ("Billing", "Refunds")),
        ("code", ("Billing", "Refunds")),
        ("heading", ("Billing", "Refunds", "Edge cases")),
        ("paragraph", ("Billing", "Refunds", "Edge cases")),
    ]


def test_sibling_heading_replaces_previous_at_same_level() -> None:
    got = [u.section_path for u in units("# A\n\n## B\n\nx\n\n## C\n\ny\n\n# D\n\nz") if u.kind == "paragraph"]
    assert got == [("A", "B"), ("A", "C"), ("D",)]


def test_skipped_heading_level_still_nests() -> None:
    got = [u.section_path for u in units("# A\n\n### C\n\nbody") if u.kind == "paragraph"]
    assert got == [("A", "C")]


def test_code_language_is_captured_and_code_is_one_unit() -> None:
    us = units("Call it:\n\n```python\ndef f():\n\n    return 1\n```\n")
    code = [u for u in us if u.kind == "code"]
    assert len(code) == 1 and code[0].language == "python" and "return 1" in code[0].text


def test_html_table_is_a_table_unit() -> None:
    us = units("<table><tr><td>x</td></tr></table>\n\ntext")
    assert [u.kind for u in us] == ["table", "paragraph"]


def test_nested_list_is_one_unit() -> None:
    us = units("- a\n  - b\n  - c\n- d")
    assert len(us) == 1 and us[0].kind == "list"


def test_link_reference_definitions_are_not_lost() -> None:
    us = units("See [the docs][1].\n\n[1]: https://example.com/docs\n")
    assert any("https://example.com/docs" in u.text for u in us)


def test_pages_come_from_page_markers() -> None:
    md = "First page text here.\n\n<!-- PageBreak -->\n\n# Two\n\nSecond page text.\n\n<!-- PageBreak -->\n\nThird page text."
    pages = [(u.kind, u.page) for u in units(md)]
    assert pages == [("paragraph", 1), ("heading", 2), ("paragraph", 2), ("paragraph", 3)]


def test_no_text_is_lost_or_duplicated() -> None:
    md = (
        "Preamble.\n\n# One\n\nPara a\ncontinued.\n\n> quote\n\n1. x\n2. y\n\n[ref]: http://x\n\n"
        "```\ncode\n```\n\n| h | i |\n|---|---|\n| 1 | 2 |\n\n## Two\n\n<div>html</div>\n\nEnd."
    )
    doc = normalize_markdown(md)
    strip = lambda s: re.sub(r"\s+", "", s)  # noqa: E731
    assert strip("".join(u.text for u in split_units(doc))) == strip(doc.text)


def test_empty_document() -> None:
    assert units("") == [] and units("\n\n  \n") == []


def test_a_headerless_table_in_a_new_section_does_not_take_the_old_header() -> None:
    first = "<table><tr><th>Year</th><th>Total</th></tr><tr><td>2026</td><td>5</td></tr></table>"
    other = "<table><tr><td>Alice</td><td>Paris</td></tr></table>"
    got = [u for u in units(f"# Budget\n\n{first}\n\n# Staff\n\n{other}") if u.kind == "table"]
    assert "Year" in got[0].text and "Year" not in got[1].text


def test_a_table_continued_under_the_same_heading_repeated_keeps_its_header() -> None:
    first = "<table><tr><th>Year</th><th>Total</th></tr><tr><td>2026</td><td>5</td></tr></table>"
    more = "<table><tr><td>2027</td><td>9</td></tr></table>"
    got = [u for u in units(f"# Budget\n\n{first}\n\n# Budget\n\n{more}") if u.kind == "table"]
    assert "Year" in got[1].text
