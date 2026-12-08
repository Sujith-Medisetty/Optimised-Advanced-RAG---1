from __future__ import annotations

import re

from rag.ingest.chunker import ChunkerConfig, split_sentences
from rag.ingest.normalize import normalize_markdown
from rag.ingest.pipeline import IngestConfig, chunk_markdown

SMALL = ChunkerConfig(target_tokens=60, max_tokens=120, min_tokens=20)
OVERLAP_CFG = ChunkerConfig(target_tokens=200, max_tokens=400, min_tokens=60)


def chunks(md: str, cfg: ChunkerConfig = SMALL):  # type: ignore[no-untyped-def]
    return chunk_markdown(md, IngestConfig(chunker=cfg))


def para(i: int) -> str:
    return f"Paragraph {i} explains topic number {i * 7} with a few extra words to give it some weight."


def test_sentence_splitter_protects_abbreviations_and_initials() -> None:
    text = "Dr. Smith met Mr. J. Jones at 5 p.m. today. They agreed. Then they left, e.g. by car."
    got = split_sentences(text)
    assert got[0].startswith("Dr. Smith met Mr. J. Jones")
    assert len(got) == 3


def test_sentence_splitter_keeps_closing_quotes() -> None:
    assert split_sentences('He said "stop." Then he left.') == ['He said "stop."', "Then he left."]


def test_chunking_is_deterministic() -> None:
    md = "# T\n\n" + "\n\n".join(para(i) for i in range(40))
    assert chunks(md) == chunks(md)


def test_chunks_respect_max_size_and_are_nonempty() -> None:
    md = "# T\n\n" + "\n\n".join(para(i) for i in range(60))
    for c in chunks(md):
        assert 0 < c.tokens <= SMALL.max_tokens + 10  # +10: a heading may ride along


def test_ordinals_are_sequential() -> None:
    md = "# T\n\n" + "\n\n".join(para(i) for i in range(30))
    assert [c.ordinal for c in chunks(md)] == list(range(len(chunks(md))))


def test_chunks_never_cross_a_section_boundary() -> None:
    cfg = ChunkerConfig(target_tokens=400, max_tokens=800, min_tokens=100)
    md = "# A\n\nShort text in A.\n\n# B\n\nShort text in B."
    cs = chunks(md, cfg)
    assert len(cs) == 2 and cs[0].section_path == ("A",) and cs[1].section_path == ("B",)
    assert "Short text in B" not in cs[0].text


def test_no_chunk_is_only_a_heading() -> None:
    md = "# T\n\n" + "\n\n".join(f"## S{i}\n\n{para(i)}\n\n{para(i + 100)}" for i in range(15))
    cs = chunks(md)
    assert cs
    for c in cs:
        body = [ln for ln in c.text.split("\n") if ln.strip() and not ln.startswith("#")]
        assert body, f"chunk is only a heading: {c.text!r}"
    assert all(c.section_path[0] == "T" for c in cs)  # the parent heading survives as context


def test_a_document_of_only_headings_is_still_indexed() -> None:
    cs = chunks("# One\n\n## Two\n\n## Three")
    assert [c.text for c in cs] == ["# One", "## Two", "## Three"]


def test_oversized_paragraph_is_split_by_sentence_with_overlap_kept_out_of_text() -> None:
    sentences = [f"This is sentence number {i} of a very long paragraph with filler words attached." for i in range(30)]
    md = "# T\n\n" + " ".join(sentences)
    cs = chunks(md, OVERLAP_CFG)
    assert len(cs) >= 3
    assert cs[0].overlap_before == ""
    for prev, cur in zip(cs, cs[1:], strict=False):
        assert cur.overlap_before, "later fragments carry overlap context"
        assert cur.overlap_before not in cur.text  # overlap is stored separately, never in the text
        assert prev.text.endswith(cur.overlap_before) or cur.overlap_before in prev.text


def test_overlap_is_a_small_whole_sentence_share() -> None:
    sentences = [f"Sentence {i} is here with some padding words to make it longer." for i in range(40)]
    cs = chunks("# T\n\n" + " ".join(sentences), OVERLAP_CFG)
    assert len(cs) > 3
    for c in cs[1:]:
        assert c.overlap_before.endswith(".")  # whole sentences only
        assert OVERLAP_CFG.count(c.overlap_before) <= OVERLAP_CFG.target_tokens * 0.12 + 1


def test_oversized_table_is_split_by_rows_with_header_repeated() -> None:
    rows = "\n".join(f"| row{i} | value number {i} with some text |" for i in range(60))
    md = f"# T\n\n| name | value |\n|---|---|\n{rows}"
    cs = chunks(md)
    tables = [c for c in cs if "table" in c.kinds]
    assert len(tables) > 1
    for c in tables:
        assert re.sub(r"^#[^\n]*\n\n", "", c.text).startswith("| name | value |\n|---|---|")
    body_rows = sum(c.text.count("| row") for c in tables)
    assert body_rows == 60  # no row lost or duplicated


def test_oversized_code_block_keeps_its_fences_in_every_piece() -> None:
    body = "\n".join(f"    value_{i} = compute({i}) + other_function_call({i * 2})" for i in range(60))
    cs = chunks(f"# T\n\n```python\n{body}\n```")
    code = [c for c in cs if "code" in c.kinds]
    assert len(code) > 1
    for c in code:
        stripped = re.sub(r"^#[^\n]*\n\n", "", c.text)
        assert stripped.startswith("```python") and stripped.rstrip().endswith("```")
    assert sum(c.text.count("value_") for c in code) == 60


def test_small_snippet_stays_whole_with_its_explanation() -> None:
    md = "# T\n\nTo retry a payment call the function below.\n\n```python\nretry_payment('p1')\n```"
    cs = chunks(md, ChunkerConfig(target_tokens=400, max_tokens=800, min_tokens=100))
    assert len(cs) == 1 and "retry_payment" in cs[0].text and "To retry a payment" in cs[0].text


def test_content_hash_ignores_overlap_and_changes_with_text() -> None:
    a = chunks("# T\n\n" + " ".join(f"Sentence {i} has padding padding padding." for i in range(40)))
    b = chunks("# T\n\n" + " ".join(f"Sentence {i} has padding padding padding." for i in range(40)))
    assert [c.content_hash for c in a] == [c.content_hash for c in b]
    c = chunks("# T\n\n" + " ".join(f"Sentence {i} has padding padding padding!" for i in range(40)))
    assert [x.content_hash for x in a] != [x.content_hash for x in c]


def test_tiny_tail_is_merged_into_previous_chunk() -> None:
    md = "# T\n\n" + "\n\n".join(para(i) for i in range(5))
    cs = chunks(md, ChunkerConfig(target_tokens=60, max_tokens=120, min_tokens=40))
    assert all(c.tokens >= 10 for c in cs)


def test_insertion_only_disturbs_chunks_near_the_edit() -> None:
    """Content-defined cut points: an inserted paragraph must not shift every chunk below it."""
    base = [para(i) for i in range(300)]
    old = chunks("# T\n\n" + "\n\n".join(base))
    new = chunks("# T\n\n" + "\n\n".join([*base[:150], "A brand new inserted paragraph about something else entirely.", *base[150:]]))
    old_hashes, new_hashes = {c.content_hash for c in old}, [c.content_hash for c in new]
    changed = [h for h in new_hashes if h not in old_hashes]
    assert len(old) > 30
    assert 1 <= len(changed) <= 4, f"{len(changed)} of {len(new)} chunks changed"


def test_editing_one_paragraph_changes_about_one_chunk() -> None:
    base = [para(i) for i in range(300)]
    edited = list(base)
    edited[200] = edited[200] + " An extra sentence was added here."
    old = chunks("# T\n\n" + "\n\n".join(base))
    new = chunks("# T\n\n" + "\n\n".join(edited))
    old_hashes = {c.content_hash for c in old}
    changed = [c for c in new if c.content_hash not in old_hashes]
    assert 1 <= len(changed) <= 3


def test_deleting_a_paragraph_changes_few_chunks() -> None:
    base = [para(i) for i in range(300)]
    old = chunks("# T\n\n" + "\n\n".join(base))
    new = chunks("# T\n\n" + "\n\n".join(base[:100] + base[101:]))
    old_hashes = {c.content_hash for c in old}
    assert 1 <= len([c for c in new if c.content_hash not in old_hashes]) <= 4


# ------------------------------------------------------------------ pages of split and cross-page units (P1, P5, P8)
PAGES_CFG = ChunkerConfig(target_tokens=200, max_tokens=300, min_tokens=50)


def _long_table_over_pages_3_to_6() -> str:
    md = ["# Rates", "", "<!-- Page 3 -->", "| name | value |", "| --- | --- |"]
    for page in range(3, 7):
        md += [f"| row {page}-{i} with some words in it | {i} |" for i in range(30)]
        if page < 6:
            md.append(f"<!-- Page {page + 1} -->")
    return "\n".join(md)


def test_a_table_split_over_pages_gives_each_piece_its_own_pages() -> None:
    got = chunks(_long_table_over_pages_3_to_6(), PAGES_CFG)
    assert len(got) >= 5
    for c in got:
        rows = re.findall(r"\| row (\d)-", c.text)
        assert rows, c.text
        assert (c.page_start, c.page_end) == (min(map(int, rows)) if c.ordinal else 1, max(map(int, rows)))
    starts = [c.start_line for c in got]
    assert starts == sorted(starts) and len(set(starts)) == len(starts)  # each piece has its own lines


def test_a_list_split_over_pages_gives_each_piece_its_own_pages() -> None:
    md = ["Intro line.", "", "<!-- Page 3 -->"]
    for page in range(3, 7):
        md += [f"- item {page}-{i} has a few words to weigh" for i in range(30)]
        if page < 6:
            md.append(f"<!-- Page {page + 1} -->")
    got = [c for c in chunks("\n".join(md), PAGES_CFG) if "- item" in c.text]
    assert len(got) >= 4
    for c in got:
        pages = [int(p) for p in re.findall(r"- item (\d)-", c.text)]
        assert (c.page_start, c.page_end) == (min(pages) if c.page_start != 1 else 1, max(pages))
    assert got[-1].page_end == 6 and any(c.page_start == 5 for c in got)


def test_a_paragraph_joined_across_a_page_break_spans_both_pages() -> None:
    md = "<!-- Page 4 -->\nThe payment is made once the invoice is\n<!-- Page 5 -->\nchecked by the finance team."
    (c,) = chunks(md)
    assert "invoice is checked" in c.text
    assert (c.page_start, c.page_end) == (4, 5)


def test_a_long_paragraph_joined_across_pages_is_split_within_its_pages() -> None:
    first = " ".join(f"Sentence {i} about the rules has several more words in it." for i in range(30))
    second = " ".join(f"sentence {i} about the rules has several more words in it." for i in range(30, 60))
    got = chunks(f"{first} And so\n<!-- Page 8 -->\n{second}", PAGES_CFG)
    assert len(got) > 1
    assert got[0].page_start == 1 and got[-1].page_end == 8
    assert all(1 <= c.page_start <= c.page_end <= 8 for c in got)


def test_page_breaks_inside_an_unclosed_fence_still_count_pages() -> None:
    md = "Start.\n\n```python\nx = 1\n\f\ny = 2\n<!-- Page 3 -->\n\nLater prose on page three."
    doc = normalize_markdown(md)
    assert "\f" not in doc.text and "<!-- Page" not in doc.text
    later = doc.text.split("\n").index("Later prose on page three.")
    assert doc.line_pages[later] == 3
    assert normalize_markdown(doc.text).text == doc.text  # still idempotent


def test_page_breaks_inside_a_closed_fence_are_dropped_and_counted() -> None:
    doc = normalize_markdown("```\na\n\f\nb\n```\n\nAfter.")
    assert doc.text == "```\na\nb\n```\n\nAfter."
    assert doc.line_pages[2] == 2 and doc.line_pages[-1] == 2


def test_a_docling_table_over_pages_is_cited_from_its_first_page() -> None:
    from types import SimpleNamespace as NS

    from rag.parsing.docling_parser import _mark_pages, _page_comments

    cells = [NS(text=t, start_row_offset_idx=r, start_col_offset_idx=c)
             for r in range(3) for c, t in enumerate((f"r{r}a", f"r{r}b"))]
    intro = NS(text="Intro.", prov=[NS(page_no=1, charspan=(0, 6))])
    table = NS(data=NS(table_cells=cells), prov=[NS(page_no=3), NS(page_no=4), NS(page_no=5)])
    _mark_pages(NS(iterate_items=lambda: [(intro, 0), (table, 0)]))
    rows = [f"| {cells[r * 2].text} | {cells[r * 2 + 1].text} |" for r in range(3)]
    doc = normalize_markdown(_page_comments("\n".join(["Intro.", "", rows[0], "| --- | --- |", *rows[1:]])))
    lines = doc.text.split("\n")
    assert doc.line_pages[lines.index("| r0a | r0b |")] == 3  # not the last page
    assert doc.line_pages[lines.index("| r2a | r2b |")] == 5
    (chunk,) = chunks(_page_comments("\n".join(["# T", "", rows[0], "| --- | --- |", *rows[1:]])))
    assert chunk.page_end == 5
