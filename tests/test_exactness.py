"""The exactness guarantee.

For ANY edit, updating an index incrementally must give exactly the same observable result as deleting the
document and indexing the new version from scratch (same chunks, order, text, metadata, vectors). The diff
and the embedding cache may only skip WORK; they must never change the OUTCOME.
"""

from __future__ import annotations

import random
import textwrap
from dataclasses import dataclass, replace

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from helpers import FakeEmbedder, scale
from rag.ingest.chunker import ChunkerConfig
from rag.ingest.hashing import embedding_key, identity_hash
from rag.ingest.pipeline import IngestConfig, chunk_markdown
from rag.ingest.sync import EmbeddingCache, InMemoryIndex, rebuild_document, sync_document

CFG = IngestConfig(chunker=ChunkerConfig(target_tokens=60, max_tokens=120, min_tokens=20))
TITLE = "Doc"

SENTENCES = [
    "Refunds are processed within five business days of approval by the payments team.",
    "The reservation holds stock for fifteen minutes before it is released automatically.",
    "Every request must carry an idempotency key so retries can never create duplicates.",
    "Webhook signatures expire after five minutes to prevent replay of old messages.",
    "Orders above the review threshold are flagged for manual approval before fulfilment.",
    "Support responds to severity one incidents within fifteen minutes around the clock.",
    "The second provider is used only when the first one times out on a charge.",
    "Amounts are stored as integers in the smallest unit of the currency in question.",
    "Audit logs are retained for thirteen months while orders are kept for seven years.",
    "Low stock alerts fire once and re-arm only after the stock recovers above the line.",
    "Deployments happen on Tuesdays and Thursdays with a freeze in late December.",
    "Rate limits depend on the customer tier and are enforced separately for every key.",
]
TITLES = ["Overview", "Billing", "Refunds", "Setup", "Notes", "Limits", "Overview"]  # a duplicate title

# ------------------------------------------------------------------------------- document model
Block = tuple  # ("p", (sentence idx...)) | ("list", (idx...)) | ("code", n) | ("table", n)


@dataclass(frozen=True)
class Section:
    level: int
    title: str
    blocks: tuple[Block, ...]


@dataclass(frozen=True)
class Doc:
    preamble: tuple[Block, ...]
    sections: tuple[Section, ...]


def render_block(b: Block, width: int) -> str:
    kind = b[0]
    if kind == "p":
        return textwrap.fill(" ".join(SENTENCES[i] for i in b[1]), width=width)
    if kind == "list":
        return "\n".join(
            textwrap.fill(SENTENCES[i], width=width, initial_indent="- ", subsequent_indent="  ")
            for i in b[1]
        )
    if kind == "code":
        body = "\n".join(f"    value_{k} = compute({k})" for k in range(b[1]))
        return f"```python\n{body}\n```"
    rows = "\n".join(f"| row{k} | item {k} |" for k in range(b[1]))
    return f"| name | value |\n|---|---|\n{rows}"


def render(doc: Doc, width: int = 78, blocks_per_page: int | None = None, noise: bool = False) -> str:
    parts: list[str] = []
    for b in doc.preamble:
        parts.append(render_block(b, width))
    for s in doc.sections:
        parts.append("#" * s.level + " " + s.title)
        for b in s.blocks:
            parts.append(render_block(b, width))
    if blocks_per_page:
        paged: list[str] = []
        for i, p in enumerate(parts):
            if i and i % blocks_per_page == 0:
                paged.append("<!-- PageBreak -->")
            paged.append(p)
        parts = paged
    sep = "\n\n\n" if noise else "\n\n"
    text = sep.join(parts)
    if noise:
        text = text.replace("\n", "  \n", 1).replace("\n\n", "\r\n\r\n") + "\n\n"
    return text


# --------------------------------------------------------------------------------- strategies
sentence_idx = st.integers(0, len(SENTENCES) - 1)
block_st = st.one_of(
    st.tuples(st.just("p"), st.lists(sentence_idx, min_size=1, max_size=14).map(tuple)),
    st.tuples(st.just("list"), st.lists(sentence_idx, min_size=2, max_size=5).map(tuple)),
    st.tuples(st.just("code"), st.integers(1, 40)),
    st.tuples(st.just("table"), st.integers(1, 40)),
)
section_st = st.builds(
    Section, st.integers(1, 3), st.sampled_from(TITLES), st.lists(block_st, min_size=1, max_size=6).map(tuple)
)
doc_st = st.builds(
    Doc, st.lists(block_st, max_size=2).map(tuple), st.lists(section_st, min_size=1, max_size=5).map(tuple)
)
EDITS = ["insert", "delete", "edit", "move", "duplicate", "rename", "add_section", "drop_section"]


def _all_blocks(doc: Doc) -> list[tuple[int, int]]:
    """(section index or -1 for preamble, block index) for every block."""
    out = [(-1, i) for i in range(len(doc.preamble))]
    for si, s in enumerate(doc.sections):
        out += [(si, bi) for bi in range(len(s.blocks))]
    return out


def _get(doc: Doc, loc: tuple[int, int]) -> Block:
    si, bi = loc
    return doc.preamble[bi] if si < 0 else doc.sections[si].blocks[bi]


def _with_blocks(doc: Doc, si: int, blocks: tuple[Block, ...]) -> Doc:
    if si < 0:
        return replace(doc, preamble=blocks)
    secs = list(doc.sections)
    secs[si] = replace(secs[si], blocks=blocks)
    return replace(doc, sections=tuple(secs))


def _blocks_of(doc: Doc, si: int) -> tuple[Block, ...]:
    return doc.preamble if si < 0 else doc.sections[si].blocks


def apply_edit(doc: Doc, kind: str, seed: int) -> Doc:
    rnd = random.Random(seed)
    locs = _all_blocks(doc)
    new_block: Block = rnd.choice([
        ("p", tuple(rnd.randrange(len(SENTENCES)) for _ in range(rnd.randint(1, 8)))),
        ("code", rnd.randint(1, 30)), ("table", rnd.randint(1, 30)),
    ])
    if kind == "add_section":
        secs = list(doc.sections)
        secs.insert(rnd.randint(0, len(secs)), Section(rnd.randint(1, 3), rnd.choice(TITLES), (new_block,)))
        return replace(doc, sections=tuple(secs))
    if kind == "drop_section" and len(doc.sections) > 1:
        secs = list(doc.sections)
        secs.pop(rnd.randrange(len(secs)))
        return replace(doc, sections=tuple(secs))
    if kind == "rename":
        secs = list(doc.sections)
        i = rnd.randrange(len(secs))
        secs[i] = replace(secs[i], title=secs[i].title + " Updated")
        return replace(doc, sections=tuple(secs))
    if kind == "insert" or not locs:
        si = rnd.choice([-1, *range(len(doc.sections))])
        blocks = list(_blocks_of(doc, si))
        blocks.insert(rnd.randint(0, len(blocks)), new_block)
        return _with_blocks(doc, si, tuple(blocks))
    si, bi = rnd.choice(locs)
    blocks = list(_blocks_of(doc, si))
    if kind == "delete" and sum(len(_blocks_of(doc, s)) for s in range(-1, len(doc.sections))) > 1:
        blocks.pop(bi)
        if si >= 0 and not blocks:
            return doc
    elif kind == "edit":
        b = blocks[bi]
        if b[0] in ("p", "list"):
            idx = list(b[1])
            idx[rnd.randrange(len(idx))] = rnd.randrange(len(SENTENCES))
            if rnd.random() < 0.3:
                idx.append(rnd.randrange(len(SENTENCES)))
            blocks[bi] = (b[0], tuple(idx))
        else:
            blocks[bi] = (b[0], b[1] + rnd.randint(1, 5))
    elif kind == "duplicate":
        blocks.insert(bi, blocks[bi])
    elif kind == "move":
        item = blocks.pop(bi)
        dest = rnd.choice([-1, *range(len(doc.sections))])
        if dest == si:
            blocks.insert(rnd.randint(0, len(blocks)), item)
        else:
            other = list(_blocks_of(doc, dest))
            other.insert(rnd.randint(0, len(other)), item)
            doc = _with_blocks(doc, dest, tuple(other))
    return _with_blocks(doc, si, tuple(blocks))


# ------------------------------------------------------------------------------------- helpers
def fresh() -> tuple[InMemoryIndex, EmbeddingCache, FakeEmbedder]:
    return InMemoryIndex(), EmbeddingCache(), FakeEmbedder()


def ids_and_hashes(index: InMemoryIndex) -> dict[str, str]:
    """A kept passage must have the same WORDS (the diff ignores bold marks, bullet symbols, heading marks, spacing)."""
    return {c.chunk_id: identity_hash(c.text) for c in index.chunks("d")}


def run_update(old_md: str, new_md: str):  # type: ignore[no-untyped-def]
    old_chunks, new_chunks = chunk_markdown(old_md, CFG), chunk_markdown(new_md, CFG)
    index, cache, emb = fresh()
    sync_document(index, cache, emb, "d", old_chunks, title=TITLE)
    before = ids_and_hashes(index)
    embedded_before = emb.texts_embedded
    report = sync_document(index, cache, emb, "d", new_chunks, title=TITLE)
    rebuilt_index, rebuilt_cache, rebuilt_emb = fresh()
    rebuild_document(rebuilt_index, rebuilt_cache, rebuilt_emb, "d", new_chunks, title=TITLE)
    return index, cache, emb, before, embedded_before, report, rebuilt_index, rebuilt_cache, old_chunks, new_chunks


# --------------------------------------------------------------------------- THE core property
@settings(max_examples=scale(300), deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(doc_st, st.lists(st.tuples(st.sampled_from(EDITS), st.integers(0, 10**6)), min_size=1, max_size=4),
       st.integers(40, 100), st.integers(40, 100), st.sampled_from([None, 2, 3, 5]), st.sampled_from([None, 3, 4]))
def test_incremental_update_equals_full_rebuild(doc, edits, w1, w2, pages1, pages2) -> None:  # type: ignore[no-untyped-def]
    new_doc = doc
    for kind, seed in edits:
        new_doc = apply_edit(new_doc, kind, seed)
    old_md = render(doc, w1, pages1)
    new_md = render(new_doc, w2, pages2)
    index, cache, emb, before, embedded_before, report, rebuilt, rebuilt_cache, old_c, new_c = run_update(old_md, new_md)

    # 1. EXACTNESS: same chunks, order, text, metadata, vectors as a from-scratch rebuild
    assert index.snapshot("d", cache) == rebuilt.snapshot("d", rebuilt_cache)

    # 2. COST: never embed more than the genuinely new texts
    old_keys = {embedding_key(c, TITLE, emb.model) for c in old_c}
    new_keys = {embedding_key(c, TITLE, emb.model) for c in new_c}
    assert emb.texts_embedded - embedded_before <= len(new_keys - old_keys)

    # 3. IDENTITY: a chunk that keeps its ID must have the same words (formatting-only changes are not edits)
    after = ids_and_hashes(index)
    for cid, h in after.items():
        if cid in before:
            assert before[cid] == h

    # 4. the report adds up
    assert report.kept + report.added == len(new_c)


@settings(max_examples=scale(200), deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(doc_st, st.integers(30, 110), st.integers(30, 110), st.sampled_from([None, 2, 4]), st.sampled_from([None, 3, 5]))
def test_reflow_and_pagination_change_nothing(doc, w1, w2, p1, p2) -> None:  # type: ignore[no-untyped-def]
    a, b = render(doc, w1, p1), render(doc, w2, p2)
    ca, cb = chunk_markdown(a, CFG), chunk_markdown(b, CFG)
    assert [c.content_hash for c in ca] == [c.content_hash for c in cb]
    assert [c.text for c in ca] == [c.text for c in cb]


@settings(max_examples=scale(150), deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(doc_st)
def test_whitespace_noise_changes_nothing(doc) -> None:  # type: ignore[no-untyped-def]
    clean, noisy = render(doc), render(doc, noise=True)
    assert [c.content_hash for c in chunk_markdown(clean, CFG)] == [
        c.content_hash for c in chunk_markdown(noisy, CFG)
    ]


@settings(max_examples=scale(100), deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(doc_st)
def test_reingesting_the_same_document_is_a_no_op(doc) -> None:  # type: ignore[no-untyped-def]
    chunks = chunk_markdown(render(doc), CFG)
    index, cache, emb = fresh()
    sync_document(index, cache, emb, "d", chunks, title=TITLE)
    snapshot, spent = index.snapshot("d", cache), emb.texts_embedded
    r = sync_document(index, cache, emb, "d", chunks, title=TITLE)
    assert (r.added, r.removed, r.embedded) == (0, 0, 0) and r.kept == len(chunks)
    assert emb.texts_embedded == spent and index.snapshot("d", cache) == snapshot


@settings(max_examples=scale(150), deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(doc_st)
def test_chunker_invariants(doc) -> None:  # type: ignore[no-untyped-def]
    chunks = chunk_markdown(render(doc), CFG)
    assert chunks, "a non-empty document always produces chunks"
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))
    assert all(c.text.strip() and c.tokens > 0 for c in chunks)
    assert chunks == chunk_markdown(render(doc), CFG)  # deterministic
    for c in chunks:
        assert c.tokens <= CFG.chunker.max_tokens + 30  # a heading (and its path) may ride along
