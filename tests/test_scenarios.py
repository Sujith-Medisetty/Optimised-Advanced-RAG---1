"""Readable, explicit scenarios: what an edit costs, and the rules the property tests cannot see
(they compare two paths that share the same definitions, so definitions need direct tests)."""

from __future__ import annotations

from helpers import FakeEmbedder
from rag.ingest.chunker import ChunkerConfig
from rag.ingest.hashing import embedding_key, embedding_text
from rag.ingest.pipeline import IngestConfig, chunk_markdown
from rag.ingest.sync import EmbeddingCache, InMemoryIndex, sync_document

CFG = IngestConfig(chunker=ChunkerConfig(target_tokens=60, max_tokens=120, min_tokens=20))


def para(i: int) -> str:
    return f"Paragraph {i} explains topic number {i * 7} with a few extra words to give it some weight."


def doc(paras: list[str], title: str = "Billing") -> str:
    return f"# {title}\n\n" + "\n\n".join(paras)


class World:
    """One index + cache + embedder, so we can watch what each update costs."""

    def __init__(self) -> None:
        self.index, self.cache, self.emb = InMemoryIndex(), EmbeddingCache(), FakeEmbedder()

    def ingest(self, md: str, doc_id: str = "d", **kw):  # type: ignore[no-untyped-def]
        before = self.emb.texts_embedded
        report = sync_document(self.index, self.cache, self.emb, doc_id, chunk_markdown(md, CFG),
                               title="Handbook", **kw)
        return report, self.emb.texts_embedded - before


def test_first_ingest_embeds_every_distinct_chunk() -> None:
    w = World()
    report, spent = w.ingest(doc([para(i) for i in range(40)]))
    assert report.kept == 0 and report.added == len(w.index.chunks("d")) and spent == report.embedded > 5


def test_inserting_one_paragraph_in_a_large_document_embeds_one_or_two_chunks() -> None:
    base = [para(i) for i in range(300)]
    w = World()
    w.ingest(doc(base))
    old_ids = {c.chunk_id for c in w.index.chunks("d")}
    report, spent = w.ingest(doc([*base[:150], "A completely new paragraph that was inserted in the middle.", *base[150:]]))
    assert 1 <= spent <= 4 and report.full_reindex is False
    assert report.removed <= 4
    assert len(old_ids & {c.chunk_id for c in w.index.chunks("d")}) >= len(old_ids) - 4


def test_editing_one_sentence_embeds_about_one_chunk() -> None:
    base = [para(i) for i in range(300)]
    w = World()
    w.ingest(doc(base))
    edited = list(base)
    edited[120] += " A sentence was added."
    _, spent = w.ingest(doc(edited))
    assert 1 <= spent <= 3


def test_deleting_a_paragraph_embeds_almost_nothing() -> None:
    base = [para(i) for i in range(300)]
    w = World()
    w.ingest(doc(base))
    report, spent = w.ingest(doc(base[:200] + base[201:]))
    assert spent <= 3 and report.removed >= 1


def test_reingesting_an_unchanged_document_costs_nothing() -> None:
    w = World()
    md = doc([para(i) for i in range(60)])
    w.ingest(md)
    report, spent = w.ingest(md)
    assert (spent, report.added, report.removed) == (0, 0, 0)


def test_page_shift_from_an_insert_only_updates_metadata() -> None:
    """Insert a paragraph so every later paragraph lands on a different page: nothing is re-embedded."""
    paras = [para(i) for i in range(60)]

    def paged(ps: list[str], per_page: int = 4) -> str:
        out: list[str] = ["# Billing"]
        for i, p in enumerate(ps):
            if i and i % per_page == 0:
                out.append("<!-- PageBreak -->")
            out.append(p)
        return "\n\n".join(out)

    w = World()
    w.ingest(paged(paras))
    pages_before = {c.content_hash: c.page_start for c in w.index.chunks("d")}
    ids_before = {c.content_hash: c.chunk_id for c in w.index.chunks("d")}
    _, spent = w.ingest(paged([*paras[:5], "A newly inserted paragraph near the start.", *paras[5:]]))
    assert spent <= 4
    moved = [c for c in w.index.chunks("d")
             if c.content_hash in pages_before and c.page_start != pages_before[c.content_hash]]
    assert moved, "later chunks should have moved to different pages"
    for c in moved:  # same chunk, same ID, same vector - only the page metadata changed
        assert c.chunk_id == ids_before[c.content_hash]


def test_running_headers_and_page_numbers_do_not_create_changes() -> None:
    body = [para(i) for i in range(48)]
    plain = doc(body)
    pages: list[str] = []
    for n in range(12):
        pages.append(f"ACME CONFIDENTIAL ANNUAL REPORT {n + 1}")
        pages.extend(body[n * 4:(n + 1) * 4])
        pages.append(str(n + 1))
    decorated = "# Billing\n\n" + "\n\n<!-- PageBreak -->\n\n".join(
        "\n\n".join(pages[i * 6:(i + 1) * 6]) for i in range(12)
    )
    a = [c.content_hash for c in chunk_markdown(plain, CFG)]
    b = [c.content_hash for c in chunk_markdown(decorated, CFG)]
    assert a == b


# ---------------------------------------------------------------- the embedding-key definition
def test_same_paragraph_under_different_headings_has_different_embedding_keys() -> None:
    cfg = IngestConfig(chunker=ChunkerConfig(target_tokens=30, max_tokens=120, min_tokens=20))
    md = (
        "# Billing\n\n## Refunds\n\n" + para(10) + "\n\n" + para(1)
        + "\n\n## Shipping\n\n" + para(20) + "\n\n" + para(1)
    )
    refunds, shipping = [c for c in chunk_markdown(md, cfg) if c.text == para(1)]
    assert refunds.content_hash == shipping.content_hash  # same text: same content hash
    assert refunds.section_path != shipping.section_path
    assert embedding_key(refunds, "H", "m") != embedding_key(shipping, "H", "m")  # different context
    assert "Refunds" in embedding_text(refunds, "H") and "Shipping" in embedding_text(shipping, "H")


def test_embedding_key_depends_on_model_version_and_title() -> None:
    c = chunk_markdown(doc([para(1)]), CFG)[0]
    keys = {
        embedding_key(c, "T", "m1"), embedding_key(c, "T", "m2"),
        embedding_key(c, "T", "m1", "v2"), embedding_key(c, "Other", "m1"),
    }
    assert len(keys) == 4
    assert embedding_key(c, "T", "m1") == embedding_key(c, "T", "m1")


def test_overlap_text_never_affects_either_fingerprint() -> None:
    big = " ".join(f"Sentence {i} has a good amount of padding words inside it." for i in range(60))
    cfg = IngestConfig(chunker=ChunkerConfig(target_tokens=200, max_tokens=400, min_tokens=60))
    chunks = chunk_markdown("# T\n\n" + big, cfg)
    with_overlap = next(c for c in chunks if c.overlap_before)
    from dataclasses import replace
    stripped = replace(with_overlap, overlap_before="")
    assert with_overlap.content_hash == stripped.content_hash
    assert embedding_key(with_overlap, "T", "m") == embedding_key(stripped, "T", "m")
    assert with_overlap.overlap_before not in embedding_text(with_overlap, "T").split("\n\n", 1)[1]


def test_renaming_a_heading_re_embeds_only_that_section_and_keeps_chunk_ids() -> None:
    sec = lambda name, off: f"## {name}\n\n" + "\n\n".join(para(off + i) for i in range(12))  # noqa: E731
    w = World()
    w.ingest(f"# Handbook\n\n{sec('Refunds', 0)}\n\n{sec('Shipping', 100)}\n\n{sec('Returns', 200)}")
    ids_before = {c.content_hash: c.chunk_id for c in w.index.chunks("d")}
    vectors_before = {c.content_hash: w.cache.get(c.embed_key) for c in w.index.chunks("d")}
    report, spent = w.ingest(f"# Handbook\n\n{sec('Refunds & Credits', 0)}\n\n{sec('Shipping', 100)}\n\n{sec('Returns', 200)}")
    assert report.reembedded_in_place >= 1 and spent >= report.reembedded_in_place
    kept_ids = 0
    for c in w.index.chunks("d"):
        if c.content_hash in ids_before:
            assert c.chunk_id == ids_before[c.content_hash]  # IDs survive: citations keep working
            kept_ids += 1
        if c.section_path[-1] in ("Shipping", "Returns"):
            assert w.cache.get(c.embed_key) == vectors_before[c.content_hash]  # untouched sections
        else:
            assert "Refunds & Credits" in c.section_path
    # only the renamed section's opening chunk (it contains the heading text) is genuinely new
    assert report.added == 1 and report.removed == 1 and kept_ids == len(w.index.chunks("d")) - 1


# --------------------------------------------------------------------- duplicates, moves, replace
def test_identical_paragraphs_are_separate_chunks_sharing_one_vector() -> None:
    cfg = IngestConfig(chunker=ChunkerConfig(target_tokens=30, max_tokens=120, min_tokens=20))
    md = "# T\n\n" + "\n\n".join([para(7), *([para(1)] * 3), para(2)])
    chunks = chunk_markdown(md, cfg)
    dupes = [c for c in chunks if para(1) in c.text and "Paragraph 2" not in c.text]
    assert len(dupes) >= 2 and len({c.content_hash for c in dupes}) == 1
    w = World()
    sync_document(w.index, w.cache, w.emb, "d", chunks, title="Handbook")
    stored = [c for c in w.index.chunks("d") if para(1) in c.text and "Paragraph 2" not in c.text]
    assert len({c.chunk_id for c in stored}) == len(stored) >= 2  # each copy has its own record...
    assert len({c.embed_key for c in stored}) == 1  # ...and they share a single paid vector
    assert w.emb.texts_embedded == len({c.embed_key for c in w.index.chunks("d")})


def test_editing_one_of_three_identical_paragraphs_touches_only_one() -> None:
    cfg = IngestConfig(chunker=ChunkerConfig(target_tokens=30, max_tokens=120, min_tokens=20))
    w = World()
    before = chunk_markdown("# T\n\n" + "\n\n".join([para(7), para(1), para(1), para(1), para(9)]), cfg)
    sync_document(w.index, w.cache, w.emb, "d", before, title="H")
    spent = w.emb.texts_embedded
    after = chunk_markdown("# T\n\n" + "\n\n".join([para(7), para(1), para(5), para(1), para(9)]), cfg)
    r = sync_document(w.index, w.cache, w.emb, "d", after, title="H")
    assert w.emb.texts_embedded - spent == 1 and r.added == 1 and r.removed == 1


def test_moving_a_paragraph_within_its_section_costs_at_most_a_couple_of_embeddings() -> None:
    base = [para(i) for i in range(200)]
    moved = list(base)
    moved.insert(150, moved.pop(20))
    w = World()
    w.ingest(doc(base))
    _, spent = w.ingest(doc(moved))
    assert spent <= 5


def test_replacing_the_whole_document_triggers_the_safety_valve_but_the_cache_still_helps() -> None:
    w = World()
    first = [para(i) for i in range(60)]
    w.ingest(doc(first))
    report, spent = w.ingest(doc([para(i + 1000) for i in range(60)]))
    assert report.full_reindex and spent > 0
    # going back to the original text is free: every vector is still in the cache
    report2, spent2 = w.ingest(doc(first))
    assert report2.full_reindex and spent2 == 0


def test_documents_are_independent() -> None:
    w = World()
    w.ingest(doc([para(i) for i in range(30)]), doc_id="a")
    _, spent = w.ingest(doc([para(i) for i in range(30)]), doc_id="b")  # identical text, other document
    assert spent == 0  # same embedding keys: nothing new to pay for
    assert len(w.index.chunks("a")) == len(w.index.chunks("b"))
    assert {c.chunk_id for c in w.index.chunks("a")}.isdisjoint({c.chunk_id for c in w.index.chunks("b")})
