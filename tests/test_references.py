"""References a person can use: tidy section names, real page numbers, numbering 1, 2, 3 in order of use, and a way to
open the page of the original PDF a passage came from."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rag.api.agent import renumber
from rag.api.prompts import system_prompt
from rag.ingest.headings import clean_heading
from rag.ingest.pipeline import chunk_markdown
from rag.interfaces import ParsedDocument
from rag.parsing.llamaparse import paged_markdown
from rag.tools import Tools
from test_api import POLICY, as_user, upload

# What a PDF parser really produces: formatting around headings, inconsistent heading levels, a bold sentence marked up
# as a heading, and no page information in the single markdown string.
PARSED = """# **SRI RAMA JAYAM**

## <u>**1 RAMAYANA FOR CHILDREN**</u>

## <u>**1.2 The Valiant Princes**</u>

Rama and Lakshmana go with the sage. They are brave and kind to everyone they meet on the road.

## <u>**1.3 SITA'S SWAYAMVAR**</u>

The hall was grand and the Siva bow was heavy. Many kings tried to lift it and none could.

## **Dushana. So did Lakshmana.**

A bold sentence the parser marked as a heading must not become a section of its own.
"""


def paths_of(markdown: str) -> list[tuple[str, ...]]:
    return [c.section_path for c in chunk_markdown(markdown)]


BODY = "Some body text that is long enough to be its own passage, written for this test. " * 3


def test_heading_formatting_is_removed() -> None:
    assert clean_heading("<u>**1.2 The Valiant Princes**</u>") == "1.2 The Valiant Princes"
    assert clean_heading("[Docs](http://x.io) and `get_chunk_context`") == "Docs and `get_chunk_context`"
    assert clean_heading("snake_case_name and __bold__") == "snake_case_name and bold"
    assert clean_heading("*‘Article 5*") == "Article 5", "a stray opening quote mark is not part of the name"
    assert clean_heading("• Scope") == "Scope" and clean_heading("“”") == "“”"


def test_quoted_articles_sit_side_by_side_whatever_level_the_parser_gave_them() -> None:
    # the EBA draft standards as LlamaParse returned them (2026-12): Articles 7, 8 and 18a one level deeper than 5
    parsed = ("# COMMISSION DELEGATED REGULATION\n\n## *Article 1*\n\nAmendments.\n\n## *‘Article 5*\n\nText five."
              "\n\n### ‘Article 7\n\nText seven.\n\n### ‘Article 18a\n\nText eighteen.\n\n## ‘Article 24\n\nText.\n")
    paths = set(paths_of(parsed))
    seven = next(p for p in paths if p and p[-1] == "Article 7")
    assert "Article 5" not in seven and seven[0] == "COMMISSION DELEGATED REGULATION"
    assert any(p and p[-1] == "Article 18a" and "Article 5" not in p for p in paths)
    assert not any(part.startswith("‘") for p in paths for part in p)


def test_sections_come_out_readable_and_a_numbered_section_stays_below_its_parent() -> None:
    paths = set(paths_of(PARSED))
    for path in paths:
        assert not any("<u>" in part or "*" in part for part in path)  # no markup in section names
    third = next(p for p in paths if p and p[-1].startswith("1.3"))
    second = next(p for p in paths if p and p[-1].startswith("1.2"))
    assert "1 RAMAYANA FOR CHILDREN" in third and "1 RAMAYANA FOR CHILDREN" in second  # both under section 1
    assert "1.2 The Valiant Princes" not in third  # and 1.3 sits beside 1.2, not inside it


def test_inconsistent_parser_levels_are_repaired_in_both_directions() -> None:
    flattened = f"# Guide\n\n## 1 Intro\n\n{BODY}\n\n## 1.1 Setup\n\n{BODY}\n\n## 1.2 Usage\n\n{BODY}\n"
    assert {p[-2:] for p in paths_of(flattened)} >= {("1 Intro", "1.1 Setup"), ("1 Intro", "1.2 Usage")}
    inverted = f"# Guide\n\n## 1 Intro\n\n### 1.1 Setup\n\n{BODY}\n\n#### 1.2 Usage\n\n{BODY}\n"
    assert ("Guide", "1 Intro", "1.2 Usage") in paths_of(inverted)  # 1.2 is not a child of 1.1


def test_documents_with_correct_levels_or_ordinary_headings_are_left_exactly_as_they_are() -> None:
    doc = (f"# Handbook\n\n## How do I reset my password?\n\n{BODY}\n\n## Step 1. Install the package.\n\n{BODY}\n\n"
           f"## 2024 results\n\n{BODY}\n\n### 3 Steps to success\n\n{BODY}\n\n## Why we built get_chunk_context\n\n{BODY}\n")
    assert set(paths_of(doc)) == {("Handbook", "How do I reset my password?"), ("Handbook", "Step 1. Install the package."),
                                  ("Handbook", "2024 results"), ("Handbook", "2024 results", "3 Steps to success"),
                                  ("Handbook", "Why we built get_chunk_context")}
    good = f"# Spec\n\n## 1 Scope\n\n### 1.1 Goals\n\n{BODY}\n\n### 1.2 Limits\n\n{BODY}\n\n## 2 Design\n\n{BODY}\n"
    assert set(paths_of(good)) == {("Spec", "1 Scope", "1.1 Goals"), ("Spec", "1 Scope", "1.2 Limits"), ("Spec", "2 Design")}


def test_per_page_markdown_gives_every_passage_its_page() -> None:
    pages = [{"page_number": 1, "markdown": "# One\n\n" + "Alpha " * 40}, {"page_number": 2, "markdown": "## Two\n\n" + "Beta " * 40},
             {"page_number": 4, "markdown": "## Four\n\n" + "Delta " * 40}]  # page 3 failed to parse
    text = paged_markdown(pages)
    found = {c.text.split()[-1]: (c.page_start, c.page_end) for c in chunk_markdown(text)}
    assert found["Alpha"] == (1, 1) and found["Beta"] == (2, 2) and found["Delta"] == (4, 4)  # the gap keeps numbers right
    assert paged_markdown(None) == "" and paged_markdown([{"page_number": 1}]) == ""


def test_references_are_numbered_in_the_order_they_are_used_without_gaps_or_repeats() -> None:
    known = {n: {"n": n, "path": f"p{n}", "snippet": f"s{n}"} for n in (1, 2, 3, 6, 11)}
    text, cited, mapping = renumber("Rama did it. [11][6] Then he left. [3][3] Nothing backs this. [99] Again. [11]", known)
    assert text == "Rama did it. [1][2] Then he left. [3] Nothing backs this. Again. [1]"  # no gap where [99] was
    assert [(s["n"], s["path"]) for s in cited] == [(1, "p11"), (2, "p6"), (3, "p3")]
    assert renumber("No references here.", known) == ("No references here.", [], {})
    assert mapping == {11: 1, 6: 2, 3: 3}


def test_read_section_references_carry_pages_and_lines(stack: Any) -> None:
    from rag.api.agent import Refs, annotate

    _, ctx = stack
    alice = as_user(stack, "alice")
    upload(alice, ctx, "policy.md", POLICY)
    tools = Tools(ctx.rag, (), viewer=alice.get("/api/me").json()["user"]["id"])
    doc = next(m for m in (ctx.rag.manifest.get_doc(i)[0] for i in ctx.rag.manifest.doc_ids()) if m.source_path.endswith("policy.md"))
    section = " > ".join(ctx.rag.manifest.chunks(doc.doc_id)[0].section_path)
    result = tools.read_section(doc.source_path, section)
    assert result["start_line"] and result["end_line"] >= result["start_line"]
    refs = Refs()
    annotate("read_section", result, refs)
    assert refs.sources[1]["start_line"] == result["start_line"]  # so "show the passage" works for it too


def test_the_prompt_asks_for_short_grounded_answers_with_references_at_the_end_of_points() -> None:
    text, version = system_prompt()
    assert version == "answer.v19"
    assert "ONLY what your tools return" in text and "only answer from their documents" in text
    assert "END of the point" in text and "middle of a sentence" in text
    assert "Lead with the answer" in text and "Never reproduce a whole document" in text
    assert "SAME step" in text  # fewer, parallel rounds
    assert "do not call list_documents" in text.lower() or "Do not call list_documents" in text


# ------------------------------------------------------------- evidence: why was this passage cited?
PASSAGE = """**Indrajit once again used his magical powers and turned a Rakshasi to look exactly like Sita.** He took the fake \
Sita to the battlefield. Lakshmana beheaded Indrajit.

Ravana fought Rama for many days. Rama used Brahmastra, the mightiest of all mighty weapons. It tore the armor worn by \
Ravana and hit him in the chest. The mighty Ravana fell down and died. The evil was vanquished."""


def test_each_citation_shows_the_sentences_that_back_the_claim_not_the_start_of_the_passage() -> None:
    from rag.api.evidence import _best, attach, claims

    quote, score, _ = _best("Ravana was killed by Rama, who used the Brahmastra on his chest", PASSAGE) or ("", 0.0, 0)
    assert "Brahmastra" in quote and "Indrajit" not in quote and score > 0.4
    assert claims("**Ravana died.** [1][2]\n\n- Second point. [3]\nA mid-line note [1] and more words. [2]") == [
        ("Ravana died.", [1, 2]), ("Second point.", [3]), ("A mid-line note", [1]), ("and more words.", [2])]
    sources = [{"n": 1}, {"n": 2}]
    attach("Rama killed Ravana with the Brahmastra. [1]\nSita begged Rama to take her to the moon. [2]", sources,
           {1: PASSAGE, 2: PASSAGE})
    assert "Brahmastra" in sources[0]["evidence"]
    assert "weak" not in sources[0] and "weak" not in sources[1]  # we show the quote; the reader judges it


def test_a_final_answer_carries_the_evidence_quote(stack: Any) -> None:
    import json

    from rag.api.agent import ToolCall
    from test_api import Scripted, calls, events, says

    _, ctx = stack
    admin, alice = as_user(stack, "admin"), as_user(stack, "alice")
    upload(admin, ctx, "refunds.md", POLICY, "company")
    ctx.agent.llm = Scripted([calls(ToolCall("t1", "search_docs", {"query": "refund physical goods"})),
                              says("Physical goods can be returned within 45 days. [1]")])
    final = next(e for e in events(alice.post("/api/chat", json={"message": "refund window?"})) if e["type"] == "final")
    src = final["sources"][0]
    assert "45 days" in src["evidence"] and "weak" not in src
    assert "text" not in src and len(json.dumps(final["sources"])) < 3000  # the full passage is never stored


def test_read_section_finds_a_section_by_its_last_part_ignoring_case_and_formatting(stack: Any) -> None:
    from rag.tools import Tools

    _, ctx = stack
    alice = as_user(stack, "alice")
    doc = "# Guide\n\n## 1 Setup\n\n### 1.2 The Kidnapping of Sita\n\n" + BODY + "\n\n### 1.3 Other\n\n" + BODY + "\n"
    upload(alice, ctx, "guide.md", doc)
    tools = Tools(ctx.rag, (), viewer=alice.get("/api/me").json()["user"]["id"])
    path = next(m.source_path for m in (ctx.rag.manifest.get_doc(i)[0] for i in ctx.rag.manifest.doc_ids())
                if m.source_path.endswith("guide.md"))
    for name in ("1.2 The Kidnapping of Sita", "1.2 the kidnapping of sita", "<u>**1.2 The Kidnapping of Sita**</u>",
                 "1 Setup > 1.2 The Kidnapping of Sita"):
        assert "error" not in tools.read_section(path, name), name
    assert "error" in tools.read_section(path, "1.9 Nothing like this")


# ----------------------------------------------------------- re-reading files made by an older pipeline
def test_files_made_by_an_older_pipeline_are_flagged_and_can_be_read_again(
        stack: Any, monkeypatch: Any) -> None:
    import rag.app as app_module

    _, ctx = stack
    alice, bob = as_user(stack, "alice"), as_user(stack, "bob")
    rec = upload(alice, ctx, "notes.md", POLICY)
    listed = lambda c: {d["id"]: d for d in c.get("/api/documents").json()["documents"]}  # noqa: E731
    assert listed(alice)[rec["id"]]["stale"] is False

    monkeypatch.setattr(app_module, "PIPELINE_REVISION", "999")  # the code that reads files has changed
    assert listed(alice)[rec["id"]]["stale"] is True
    assert bob.post(f"/api/documents/{rec['id']}/reread").status_code == 404  # personal files stay personal

    r = alice.post(f"/api/documents/{rec['id']}/reread")
    assert r.status_code == 202
    ctx.uploads.wait_idle()
    after = listed(alice)[rec["id"]]
    assert after["status"] == "ready" and after["stale"] is False and after["chunks"] > 0
    assert alice.get("/api/search?q=refund window physical goods").json()["results"]
    run = alice.get("/api/pipeline/runs").json()["runs"][0]
    assert run["status"] == "success" and run["summary"].get("outcome") != "unchanged"  # it really was processed again

    monkeypatch.setattr(app_module, "PIPELINE_REVISION", "1000")
    assert alice.post("/api/documents/reread-stale").json() == {"started": 1}
    ctx.uploads.wait_idle()
    assert alice.post("/api/documents/reread-stale").json() == {"started": 0}  # nothing left that is out of date


def test_a_long_claim_is_quoted_with_the_sentences_that_back_it() -> None:
    """From a real answer: a long bullet backed by the right sentences gets the right quote."""
    from rag.api.evidence import attach

    passages = {
        1: "Janaki, don't worry about me. Please stay back in the palace and take care of my mothers. Rama tried his "
           "utmost to dissuade her. Wild beasts roam around in the forest. You will not have a soft bed to sleep on. "
           "Your tender feet will hurt on the thorny paths. Sita replied Lord, I will follow you like a shadow.",
        2: "Sita stood at the door not wanting to cross the line Lakshmana had drawn in front of the hut. So, to make her "
           "cross the line, Ravana pretended to be very weak with hunger and said My lady, please hand over the alms."}
    answer = ("When Rama was exiled, **Rama himself tried to prevent Sita from leaving the palace**: he asked her to stay "
              "back in the palace and take care of his mothers, warning that wild beasts roam the forest and her tender "
              "feet would hurt on the thorny paths. [1]\n"
              "Later Lakshmana drew a line with his arrow across the doorway, and Ravana, pretending to be weak with "
              "hunger, tricked her into crossing it to hand over alms. [2]")
    sources = [{"n": 1}, {"n": 2}]
    attach(answer, sources, passages)
    assert "stay back in the palace" in sources[0]["evidence"] and "line" in sources[1]["evidence"]
    # the bullet's words sit in several sentences of passage 1: both places are shown, judged together
    places = sources[0]["quotes"][0]["places"]
    assert len(places) == 2 and any("thorny" in p or "beasts" in p for p in places)


def test_a_search_shows_how_each_passage_ranked_and_the_model_never_sees_that(stack: Any) -> None:
    from rag.api.agent import ToolCall
    from test_api import Scripted, calls, events, says

    _, ctx = stack
    admin, alice = as_user(stack, "admin"), as_user(stack, "alice")
    upload(admin, ctx, "refunds.md", POLICY, "company")
    llm = Scripted([calls(ToolCall("t1", "search_docs", {"query": "refund physical goods"})),
                    says("Physical goods can be returned within 45 days. [1]")])
    ctx.agent.llm = llm
    evs = events(alice.post("/api/chat", json={"message": "refund window?"}))
    done = next(e for e in evs if e["type"] == "tool_result")
    trace = done["trace"]
    assert trace["keyword"] >= 1 and trace["merged"] >= 1 and trace["rows"]
    row = trace["rows"][0]
    assert {"page", "section", "keyword", "meaning", "rerank"} <= set(row) and row["keyword"] is not None
    cid = next(e["id"] for e in evs if e["type"] == "conversation")
    saved = alice.get(f"/api/conversations/{cid}").json()
    tool_row = next(m for m in saved["messages"] if m["role"] == "assistant")["tools"][0]
    assert tool_row["trace"]["rows"] == trace["rows"]  # kept with the answer, so it can be opened later
    assert "trace" not in str(llm.seen)  # what the model was sent has the passages, never the ranking details


def test_table_tool_results_become_sources_whatever_their_shape() -> None:
    """describe_table reports `rows` as a COUNT, query_table as a list of rows. Both must register a source: the stress
    test hit a TypeError (shown to the person as "The model call failed") on every describe_table call."""
    from rag.api.agent import Refs, annotate

    refs = Refs()
    described = {"path": "company/orders.csv", "rows": 21_070_859, "columns": [{"name": "order_id", "type": "VARCHAR"}],
                 "sample": [["ORD-000000001"]]}
    queried = {"path": "company/orders.csv", "columns": ["n"], "rows": [[21_000_000]]}
    annotate("describe_table", described, refs)
    annotate("query_table", queried, refs)
    assert described["ref"] != queried["ref"]
    assert refs.sources[described["ref"]]["path"] == "company/orders.csv"


# ------------------------------------------------------------------ skipping passages the model already read
def _hit(chunk_id: str, text: str) -> dict:  # type: ignore[type-arg]
    cite = {"source_path": "a.md", "doc_title": "A", "section": "S", "page_start": 1, "page_end": 1,
            "start_line": 1, "end_line": 2}
    return {"chunk_id": chunk_id, "citation": cite, "text": text}


def test_a_repeated_passage_is_sent_as_a_short_note_and_the_result_says_how_much_was_new() -> None:
    from rag.api.agent import Refs, annotate, mark_shown

    refs = Refs()
    first = annotate("search_docs", {"results": [_hit("c1", "alpha"), _hit("c2", "beta")]}, refs, skip_seen=True)
    assert [r["text"] for r in first["results"]] == ["alpha", "beta"] and first["new_passages"] == 2
    mark_shown("search_docs", first, refs)
    second = annotate("search_docs", {"results": [_hit("c2", "beta"), _hit("c3", "gamma")]}, refs, skip_seen=True)
    assert second["results"][0] == {"ref": 2, "already_shown": True}, "the repeat keeps its number, not its text"
    assert second["results"][1]["text"] == "gamma" and second["results"][1]["ref"] == 3
    assert second["new_passages"] == 1 and "note" not in second
    assert refs.texts[2] == "beta", "the text stays on record for citation checks"


def test_a_search_that_adds_nothing_tells_the_model_it_can_stop() -> None:
    from rag.api.agent import Refs, annotate, mark_shown

    refs = Refs()
    first = annotate("search_docs", {"results": [_hit("c1", "alpha")]}, refs, skip_seen=True)
    mark_shown("search_docs", first, refs)
    again = annotate("search_docs", {"results": [_hit("c1", "alpha")]}, refs, skip_seen=True)
    assert again["new_passages"] == 0 and "Nothing new" in again["note"]
    empty = annotate("search_docs", {"results": []}, refs, skip_seen=True)
    assert "note" not in empty and "new_passages" not in empty, "an empty search is not 'nothing new'"


def test_without_the_option_results_are_exactly_as_before() -> None:
    from rag.api.agent import Refs, annotate

    refs = Refs()
    annotate("search_docs", {"results": [_hit("c1", "alpha")]}, refs)
    again = annotate("search_docs", {"results": [_hit("c1", "alpha")]}, refs)
    assert again["results"][0]["text"] == "alpha" and "new_passages" not in again and "note" not in again


def test_a_passage_that_was_never_delivered_is_not_called_already_shown() -> None:
    from rag.api.agent import Refs, annotate

    refs = Refs()
    annotate("search_docs", {"results": [_hit("c1", "alpha")]}, refs, skip_seen=True)  # numbered, but cut off
    again = annotate("search_docs", {"results": [_hit("c1", "alpha")]}, refs, skip_seen=True)
    assert again["results"][0]["text"] == "alpha" and again["new_passages"] == 1, "sent in full: never read"


def test_a_passage_whose_words_changed_during_the_answer_is_sent_again_in_full() -> None:
    from rag.api.agent import Refs, annotate, mark_shown

    refs = Refs()
    first = annotate("search_docs", {"results": [_hit("c1", "Refunds close after 45 days.")]}, refs, skip_seen=True)
    mark_shown("search_docs", first, refs)
    again = annotate("search_docs", {"results": [_hit("c1", "Refunds close after 30 days.")]}, refs, skip_seen=True)
    assert again["results"][0]["text"] == "Refunds close after 30 days." and again["new_passages"] == 1
    assert refs.texts[1] == "Refunds close after 30 days.", "the citation check uses the newest text"


def test_a_stub_does_not_count_as_a_delivery() -> None:
    from rag.api.agent import Refs, annotate, mark_shown

    refs = Refs()
    first = annotate("search_docs", {"results": [_hit("c1", "alpha")]}, refs, skip_seen=True)
    mark_shown("search_docs", first, refs)
    second = annotate("search_docs", {"results": [_hit("c1", "alpha")]}, refs, skip_seen=True)
    assert second["results"][0].get("already_shown") and mark_shown("search_docs", second, refs) is None
    assert refs.shown == {1}


OLD_VERSION = "# Report\n\n## Scope\n\n" + BODY + "\n\n## Results\n\n" + BODY.replace("Some", "Other") + "\n"
# the next read of a new version: the parser put "Results" one level deeper, so it would sit inside "Scope"
NEW_VERSION = OLD_VERSION.replace("## Results", "### Results").replace("Other body", "Changed body", 1)


def test_a_new_version_keeps_the_last_versions_heading_levels() -> None:
    from rag.ingest.pipeline import heading_levels

    def path_of(chunks: list, word: str) -> tuple[str, ...]:  # type: ignore[type-arg]
        return next(c.section_path for c in chunks if word in c.text)

    assert path_of(chunk_markdown(NEW_VERSION), "Changed body") == ("Report", "Scope", "Results")  # the flip
    kept = chunk_markdown(NEW_VERSION, prior_levels=heading_levels(OLD_VERSION))
    assert path_of(kept, "Changed body") == ("Report", "Results")
    assert path_of(kept, "Some body") == ("Report", "Scope")


def test_indexing_a_new_version_keeps_section_names_so_unchanged_passages_are_not_embedded_again(
        tmp_path: Path) -> None:
    from rag.app import build_app, index_paths
    from rag.config import Settings
    from rag.parsing.router import ParserRouter, RouterConfig

    class Reader:  # stands in for a paid parser: the file's text is its "parse"
        name, version = "llamaparse", "1"

        def supports(self, path: Path) -> bool:
            return True

        def parse(self, path: Path) -> ParsedDocument:
            return ParsedDocument(path.read_text(), self.name, self.version)

    root = tmp_path / "kb"
    root.mkdir()
    app = build_app(Settings(_env_file=None, data_dir=tmp_path / "data", index_backend="memory",  # type: ignore[call-arg]
                             hashing_dimension=128))
    app.router = ParserRouter({"llamaparse": Reader()}, RouterConfig(default="llamaparse"))
    page = root / "report.html"
    page.write_text(OLD_VERSION)
    index_paths(app, [root])
    page.write_text(NEW_VERSION.replace("### Results", "### Results\n\nA new line.", 1))
    run = index_paths(app, [root])
    (meta, _), = app.manifest.docs()
    paths = {tuple(c.section_path) for c in app.manifest.chunks(meta.doc_id)}
    assert ("Report", "Results") in paths and ("Report", "Scope", "Results") not in paths
    assert run.embedded <= 2, run  # only the changed passage(s) under Results, not every passage below the flip
