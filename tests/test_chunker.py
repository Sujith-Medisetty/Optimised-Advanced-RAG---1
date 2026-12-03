from __future__ import annotations

import re

from rag.ingest.chunker import ChunkerConfig, split_sentences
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
