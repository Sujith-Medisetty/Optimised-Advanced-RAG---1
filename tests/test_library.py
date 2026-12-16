"""The library test (eval item 26, B5): the extra articles, the old drafts, the copies and the counts. No network."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from rag.config import Settings
from rag.eval import chunk_exp, library


def test_an_old_draft_changes_every_number_and_nothing_else() -> None:
    text = "Refunds within 45 days (Article 27(2)(d)); sea level 0.63–1.01 m by 2100; 9 or 19 or 2023."
    draft = library.draft_of(text)
    assert draft == "Refunds within 46 days (Article 28(3)(d)); sea level 1.64–2.02 m by 2101; 0 or 10 or 2024."
    old, new = re.findall(r"\d+", text), re.findall(r"\d+", draft)
    assert len(old) == len(new) and all(a != b for a, b in zip(old, new, strict=True))
    assert re.sub(r"\d", "#", text) == re.sub(r"\d", "#", draft), "only digits differ, as many of them"


def test_drafts_are_written_from_the_indexed_text_of_each_file(tmp_path: Path) -> None:
    meta = SimpleNamespace(source_path="/up/report.pdf", title="Report 2026", doc_id="d1")
    chunks = [SimpleNamespace(text="Part one: 45 days."), SimpleNamespace(text="Part two: 3 people.")]
    manifest = SimpleNamespace(docs=lambda: [(meta, None)], chunks=lambda doc_id: chunks)
    out = library.write_drafts(manifest, [Path("/up/report.pdf"), Path("/up/not-indexed.pdf")], tmp_path)
    assert [p.name for p in out] == ["report (old draft).md"]
    assert out[0].read_text() == "# Old draft: Report 2026\n\nPart one: 46 days.\n\nPart two: 4 people.\n"


class FakeWiki:
    """Answers the two kinds of request: a subject search, and one page's text."""

    def __init__(self) -> None:
        self.calls: list[dict[str, str]] = []

    def __call__(self, params: dict[str, str]) -> dict[str, Any]:
        self.calls.append(params)
        if params.get("list") == "search":
            n = sum(1 for c in self.calls if c.get("list") == "search")
            titles = [f"Topic {n} page {i}" for i in range(3)] + ["Shared page", "../../etc/passwd", "Stub"]
            return {"query": {"search": [{"title": t} for t in titles]}}
        title = params["titles"]
        if title == "Stub":
            return {"query": {"pages": [{"title": title, "extract": "Too short."}]}}
        if title.endswith("page 2"):
            return {"query": {"pages": [{"title": title, "extract": "X may refer to: " + "a " * 2000}]}}
        body = "\n\n".join(f"Paragraph {i} about {title}. " + "words " * 400 for i in range(10))
        return {"query": {"pages": [{"title": title, "extract": body}]}}


def test_articles_cover_every_subject_first_skip_stubs_stay_inside_their_folder_and_are_fetched_once(
        tmp_path: Path) -> None:
    wiki = FakeWiki()
    got = library.fetch(tmp_path / "a", 12, get=wiki, pause=0)
    n_queries = sum(len(q) for q in library.TOPICS.values())
    assert len(got) == 12 and all(p.parent == tmp_path / "a" for p in got)
    assert [p.name for p in got[:3]] == ["topic-1-page-0.md", "topic-2-page-0.md", "topic-3-page-0.md"], (
        "the first of every subject's search comes first")
    names = [p.name for p in got]
    assert len(set(names)) == len(names) and "stub.md" not in names and "etc-passwd.md" not in names[:12]
    text = got[0].read_text()
    assert text.startswith("# Topic 1 page 0\n\n") and len(text) <= library.MAX_CHARS + 40
    assert text.count("Paragraph ") == 4 and text.endswith("words\n"), "cut after a whole paragraph"
    assert library.saved(tmp_path / "a") == got
    calls = len(wiki.calls)
    assert library.fetch(tmp_path / "a", 10, get=wiki, pause=0) == got[:10] and len(wiki.calls) == calls, (
        "nothing is fetched again")
    assert sum(1 for c in wiki.calls if c.get("list") == "search") == n_queries
    more = library.fetch(tmp_path / "a", 20, get=wiki, pause=0)
    assert more[:12] == got, "a bigger library holds the smaller one, in the same order"
    assert all(re.fullmatch(r"[a-z0-9-]+\.md", p.name) for p in more)


def test_the_test_copies_are_named_and_never_the_live_index(tmp_path: Path) -> None:
    s = Settings(data_dir=tmp_path, qdrant_collection="chunks", index_backend="memory")
    upd = chunk_exp.copy_settings(s, 500, "library")
    assert upd["data_dir"] == tmp_path / "eval" / "chunk-exp" / "library"
    assert upd["qdrant_collection"] == "evalchunks_library" and upd["chunk_target_tokens"] == 500
    for bad in ("../live", "Library", "a b", "x" * 40):
        with pytest.raises(ValueError):
            chunk_exp.copy_settings(s, 500, bad)
    with pytest.raises(ValueError):
        chunk_exp.copy_settings(Settings(data_dir=tmp_path, qdrant_collection="evalchunks_drafts"), 500, "drafts")
    d = chunk_exp.copy_dir(s, 500, "drafts")
    d.mkdir(parents=True)
    chunk_exp.clean(s, 500, "drafts")
    assert not d.exists() and (tmp_path / "eval" / "chunk-exp").is_dir()


def rec(verdict: str, first: int | None, chunks: list[str], ms: int = 100) -> Any:
    return SimpleNamespace(verdict=verdict, search={"ranks": {"returned": {"first": first}}} if first or verdict == "fail"
                           else {}, search_ms={"embed": ms}, sources=[{"n": i + 1, "chunk": c} for i, c in enumerate(chunks)])


def test_each_step_is_summed_up_and_drafts_counted() -> None:
    records = [rec("pass", 1, ["a1", "x"]), rec("pass", 2, ["d1", "a2"], 300), rec("fail", None, ["d2"]),
               rec("unscored", None, ["a3"])]
    assert library.summary(records) == {"scored": 3, "found": 2, "mrr": 0.5, "search_ms": 100}
    doc_of = {"a1": "orig", "a2": "orig", "a3": "orig", "x": "other", "d1": "draft", "d2": "draft"}
    assert library.from_drafts(records, doc_of, {"draft"}) == {"passages": 6, "from_drafts": 2, "draft_first": 2}
