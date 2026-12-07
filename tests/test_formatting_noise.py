"""A re-upload of the same pages must not look like an edit just because the parser dressed the text differently.

LlamaParse writes the same page a little differently each time (a bold marker after a full stop instead of before it,
`o` instead of `-` for a bullet, a line called a heading once and plain text the next). The diff compares passages by
their WORDS, so such a passage is kept: no model call, same id, but its stored text follows the newest parse. Anything
that changes meaning (a digit, a sign, a word, the section it sits under) is still an edit."""

from __future__ import annotations

import pytest

from rag.ingest.hashing import canonical, identity_hash
from stack import assert_consistent, make_stack

BACKENDS = ["memory", "qdrant"]


@pytest.fixture(params=BACKENDS)
def backend(request: pytest.FixtureRequest) -> str:
    return str(request.param)


def para(i: int) -> str:
    return f"Paragraph {i} explains topic number {i * 7} with a few extra words to give it some weight."


def doc(paras: list[str], heading: str = "Billing") -> str:
    """One section per paragraph: sections are hard walls, so bold marks cannot shift where passages are cut."""
    return f"# {heading}\n\n" + "\n\n".join(f"## Topic {i}\n\n{p}" for i, p in enumerate(paras))


# -------------------------------------------------------------------------------- what counts as the same
@pytest.mark.parametrize("a, b", [
    ("The **Canada Benefit.** It pays out.", "The **Canada Benefit**. It pays out."),
    ("Some **bold** and *italic* words", "Some bold and italic words"),
    ("- first item\n- second item", "o first item\no second item"),
    ("• first item", "- first item"),
    ("## **Heading** text under it", "# **Heading** text under it"),
    ("## Heading\n\ntext", "Heading\n\ntext"),
    ("two   spaces\nand\n\nbreaks", "two spaces and breaks"),
])
def test_presentation_only_differences_have_the_same_identity(a: str, b: str) -> None:
    assert canonical(a) == canonical(b) and identity_hash(a) == identity_hash(b)


@pytest.mark.parametrize("a, b", [
    ("cut by $1.8 billion", "cut by $1.9 billion"),
    ("a deficit of -871 million", "a deficit of 871 million"),
    ("a budget of $5 million", "a budget of 5 million"),
    ("1,234 homes", "1.234 homes"),
    ("the Minister approved it", "the minister approved it"),
    ("approved it", "did not approve it"),
    ("room 5 and 6", "room 56"),
    ("o", "x"),
])
def test_anything_that_changes_meaning_has_a_different_identity(a: str, b: str) -> None:
    assert identity_hash(a) != identity_hash(b)


# -------------------------------------------------------------------------------- through the real pipeline
def test_a_reupload_with_only_new_formatting_embeds_nothing_and_keeps_every_id(backend: str) -> None:
    base = [para(i) for i in range(60)]
    s = make_stack(backend)
    s.ingest(doc(base))
    ids = {c.ordinal: c.chunk_id for c in s.manifest.chunks("d1")}
    embedded = s.embedder.texts_embedded
    noisy = [p.replace("explains", "**explains**", 1) if i % 3 == 0 else p for i, p in enumerate(base)]
    noisy = [f"{p}  " if i % 5 == 0 else p for i, p in enumerate(noisy)]
    r = s.ingest(doc(noisy))
    assert (r.added, r.removed, r.embedded) == (0, 0, 0)
    assert s.embedder.texts_embedded == embedded, "formatting alone must not call the embedding model"
    assert {c.ordinal: c.chunk_id for c in s.manifest.chunks("d1")} == ids
    assert any("**explains**" in c.text for c in s.manifest.chunks("d1")), "the stored text should follow the new parse"
    assert_consistent(s)  # the index text, payload and vectors still match the manifest


def test_the_stored_text_follows_the_newest_parse_and_stays_that_way(backend: str) -> None:
    s = make_stack(backend)
    s.ingest(doc([para(1), para(2), para(3)]))
    s.ingest(doc([para(1).replace("explains", "**explains**"), para(2), para(3)]))
    embedded = s.embedder.texts_embedded
    r = s.ingest(doc([para(1).replace("explains", "**explains**"), para(2), para(3)]))  # same again
    assert (r.added, r.removed, r.embedded) == (0, 0, 0) and s.embedder.texts_embedded == embedded
    r = s.ingest(doc([para(1), para(2), para(3)]))  # and back to plain text: still not an edit
    assert (r.added, r.removed, r.embedded) == (0, 0, 0) and s.embedder.texts_embedded == embedded
    assert_consistent(s)


def test_a_real_edit_next_to_formatting_noise_is_still_caught(backend: str) -> None:
    base = [para(i) for i in range(40)]
    s = make_stack(backend)
    s.ingest(doc(base))
    changed = [p.replace("explains", "**explains**", 1) for p in base]
    changed[20] = changed[20].replace(str(20 * 7), str(20 * 7 + 1))  # one digit, the only real change
    r = s.ingest(doc(changed))
    assert 1 <= r.added <= 3 and 1 <= r.removed <= 3 and r.embedded == r.added
    assert any(str(20 * 7 + 1) in c.text for c in s.manifest.chunks("d1"))
    assert not any(str(20 * 7) + " " in c.text for c in s.manifest.chunks("d1") if "Paragraph 20 " in c.text)
    assert_consistent(s)


def test_a_passage_that_moves_under_another_heading_is_embedded_again(backend: str) -> None:
    body = [para(i) for i in range(6)]
    s = make_stack(backend)
    s.ingest(doc(body, heading="Billing"))
    embedded = s.embedder.texts_embedded
    r = s.ingest(doc(body, heading="Invoices"))  # same words, different section: the context is part of the meaning
    assert r.embedded >= 1 and s.embedder.texts_embedded > embedded
    assert_consistent(s)


def test_changing_the_pipeline_still_re_embeds_everything_even_for_reformatted_text(backend: str) -> None:
    base = [para(i) for i in range(30)]
    s = make_stack(backend)
    s.ingest(doc(base), pipeline_version="model-a")
    n_chunks = len(s.manifest.chunks("d1"))
    embedded = s.embedder.texts_embedded
    s.ingest(doc([p.replace("explains", "**explains**", 1) for p in base]), pipeline_version="model-b")
    assert s.embedder.texts_embedded - embedded >= n_chunks, "a new model/cleanup must not reuse the old model's vectors"
    assert_consistent(s)
