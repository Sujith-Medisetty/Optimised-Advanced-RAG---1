"""The link graph (rag.links): reading facts, the store, the walk that reaches connected passages, search with links on
and off, access rules, and building links in the web app after an upload. No real model: a fake one answers from a
table of passage words -> facts."""

from __future__ import annotations

from typing import Any

import pytest

from rag import links
from rag.index.base import SearchFilter
from stack import make_stack

# A story in far-apart sections. The question names Rama and Indrajit; the passage that answers how the princes were
# freed shares no words with it ("the eagle loosened the bonds of the two princes"): only the facts connect them.
STORY = """# Book One

## The Trap

Indrajit trapped Rama and Lakshman with his magic darts during the night battle. They fell on the field.

## The Court

Bharata ruled Ayodhya from the throne while his brother was away, keeping the sandals on the seat.

## The Garden

Sita waited in the Asoka grove, guarded day and night, refusing every word Ravana spoke to her.

## The Rescue

The eagle Garuda came down from the sky and loosened the bonds of the two princes, who rose healed.
"""
FACTS = {
    "magic darts": [["Indrajit", "trapped", "Rama"], ["Indrajit", "trapped", "Lakshman"]],
    "sandals": [["Bharata", "ruled", "Ayodhya"]],
    "Asoka grove": [["Sita", "waited in", "Asoka grove"], ["Ravana", "spoke to", "Sita"]],
    "Garuda": [["Garuda", "freed", "Rama"], ["Garuda", "freed", "Lakshman"]],
}


class FakeModel:
    """Answers a reading request from FACTS by the passage's words; counts calls."""

    def __init__(self, fail_on: str = "") -> None:
        self.calls = 0
        self.fail_on = fail_on

    def __call__(self, system: str, user: str) -> tuple[str, int, int]:
        self.calls += 1
        if self.fail_on and self.fail_on in user:
            raise TimeoutError("the model took too long")
        facts = [f for k, fs in FACTS.items() if k in user for f in fs]
        return "\n".join(" | ".join(f) for f in facts) or "NONE", 100, 20


# ------------------------------------------------------------------------------------------------ reading facts
def test_facts_are_read_one_per_line_and_a_bad_line_costs_only_itself() -> None:
    raw = ('<think>names first</think>```\nRama | married | Sita\n- Rama | married | Sita\n'
           'Mr. Bennet | calls Lizzy "quicker" than | her sisters\n'  # a quote mark: broke a whole JSON reply
           'just some words\n | is | y\n2. Dasaratha | was king of | Ayodhya\n| Lanka | is ruled by | Ravana |\n```')
    assert links.parse_facts(raw) == [("Rama", "married", "Sita"), ("Mr. Bennet", 'calls Lizzy "quicker" than',
                                                                     "her sisters"),
                                      ("Dasaratha", "was king of", "Ayodhya"), ("Lanka", "is ruled by", "Ravana")]
    assert links.parse_facts("NONE") == [] and links.parse_facts("None.") == []
    for unreadable in ("sorry, I cannot help with that", "", "<think>cut off while thinking"):
        with pytest.raises(ValueError):  # counts as a failed read (read again later), never as "no facts"
            links.parse_facts(unreadable)
    assert links.read_passage(lambda s, u: ("sorry, no", 1, 1), "text").error
    many = "\n".join(f"A{i} | met | B{i}" for i in range(50))
    assert len(links.parse_facts(many)) == links.MAX_FACTS


def test_a_passage_the_model_cannot_read_is_reported_not_raised() -> None:
    r = links.read_passage(FakeModel(fail_on="x"), "x marks the spot")
    assert r.facts == [] and r.error and "TimeoutError" in r.error


def test_names_are_matched_across_small_spelling_differences() -> None:
    assert links.key("The Senate's") == "senate"
    def same(a: str, b: str) -> bool:
        return links.same_name(links.key(a), links.key(b))

    assert same("Lakshman", "Lakshmana") and same("Rama", "rama") and same("Ravan", "Ravana")
    assert not same("Article 1", "Article 12")  # numbers must match exactly
    assert not same("Rama", "Ravana")


def test_names_are_found_in_a_question_whatever_punctuation_is_around_them() -> None:
    gr = links.build_graph([("d", "c1", [("Garuda", "freed", "Rama"), ("U.S. Senate", "has", "Article 8(5)")])])
    assert links.names_in("Tell me about Garuda. Who freed Rama?", gr) == ["garuda", "rama"]
    assert links.names_in("the eagle (Garuda) and Rama", gr) == ["garuda", "rama"]
    assert links.names_in("Ask the U.S. Senate.", gr) == ["u.s. senate"]
    assert links.names_in("(see Article 8(5)), then", gr) == ["article 8(5)"]


# ------------------------------------------------------------------------------------------------ building
def _story_stack() -> Any:
    s = make_stack("memory")
    s.ingest(STORY, "story", title="Ramayana")
    return s


def test_building_reads_each_passage_once_and_reuses_saved_facts() -> None:
    s = _story_stack()
    store = links.LinkStore(":memory:")
    model = FakeModel()
    first = links.build_doc(store, s.manifest, "story", model, "fake")
    assert first.read == first.passages > 0 and first.from_saved == 0 and first.links == 7
    calls = model.calls
    again = links.build_doc(store, s.manifest, "story", model, "fake")
    assert model.calls == calls and again.read == 0 and again.from_saved == again.passages  # nothing paid twice


def test_a_failed_passage_does_not_stop_the_others() -> None:
    s = _story_stack()
    store = links.LinkStore(":memory:")
    report = links.build_doc(store, s.manifest, "story", FakeModel(fail_on="sandals"), "fake")
    assert report.failed == 1 and report.read == report.passages - 1 and report.errors


def test_forgetting_a_file_removes_its_facts_but_keeps_ones_another_file_shares() -> None:
    s = _story_stack()
    s.ingest(STORY, "copy", title="Ramayana copy", source_path="/data/copy.md")
    store = links.LinkStore(":memory:")
    for d in ("story", "copy"):
        links.build_doc(store, s.manifest, d, FakeModel(), "fake")
        store.set_status(d, "built", {})
    store.forget("story")
    assert store.status("story") is None and store.facts_of(["copy"])  # the copy still has every fact
    store.forget("copy")
    assert store.known(c.content_hash for c in s.manifest.chunks("copy")) == {}


# ------------------------------------------------------------------------------------------------ searching
def _linked_stack() -> tuple[Any, links.LinkStore]:
    s = _story_stack()
    store = links.LinkStore(":memory:")
    links.build_doc(store, s.manifest, "story", FakeModel(), "fake")
    store.set_status("story", "built", {})
    return s, store


def _searcher(s: Any, store: links.LinkStore, n: int, top_k: int = 1) -> Any:
    sr = s.searcher(top_k=top_k, links=n, expand=0)
    sr.linker = links.Linker(store, s.manifest)
    return sr


def test_the_walk_reaches_a_passage_that_shares_no_words_with_the_question() -> None:
    s, store = _linked_stack()
    q = "After Indrajit trapped Rama with magic darts, how did Rama get free?"
    plain = s.searcher(top_k=1, expand=0).search(q)
    assert "Garuda" not in " ".join(r.text for r in plain.results)  # normal search alone misses it
    resp = _searcher(s, store, 2).search(q)
    linked = [r for r in resp.results if r.signals.get("linked")]
    assert any("Garuda" in r.text for r in linked)
    garuda = next(r for r in linked if "Garuda" in r.text)
    assert "Rama" in garuda.signals["via"] or "Garuda" in garuda.signals["via"]
    assert resp.results[0].chunk_id == plain.results[0].chunk_id  # links only add after; they never reorder
    assert resp.debug["linked"] and resp.debug["returned"][-len(linked):] == [r.chunk_id for r in linked]


def test_links_off_gives_exactly_the_normal_results() -> None:
    s, store = _linked_stack()
    q = "After Indrajit trapped Rama with magic darts, how did Rama get free?"
    off = _searcher(s, store, 0, top_k=3).search(q)
    plain = s.searcher(top_k=3, expand=0).search(q)
    assert [r.chunk_id for r in off.results] == [r.chunk_id for r in plain.results]
    assert "linked" not in off.debug


def test_files_without_links_are_searched_as_today() -> None:
    s = _story_stack()
    store = links.LinkStore(":memory:")  # nothing built
    q = "Indrajit magic darts"
    on = _searcher(s, store, 3, top_k=3).search(q)
    assert [r.chunk_id for r in on.results] == [r.chunk_id for r in s.searcher(top_k=3, expand=0).search(q).results]


def test_links_never_reach_a_file_the_person_cannot_see() -> None:
    s = make_stack("memory")
    s.ingest(STORY, "private", title="Alice's notes", owner_id="alice")
    s.ingest("# Public\n\nIndrajit trapped Rama with magic darts during the night battle.\n", "public", title="Public",
             source_path="/data/public.md")
    store = links.LinkStore(":memory:")
    for d in ("private", "public"):
        links.build_doc(store, s.manifest, d, FakeModel(), "fake")
        store.set_status(d, "built", {})
    q = "After Indrajit trapped Rama with magic darts, how did Rama get free?"
    bob = SearchFilter(acl_groups=(), viewer="bob")
    resp = _searcher(s, store, 5, top_k=1).search(q, flt=bob)
    assert all(r.citation.doc_id == "public" for r in resp.results)
    alice = _searcher(s, store, 5, top_k=1).search(q, flt=SearchFilter(acl_groups=(), viewer="alice"))
    assert any("Garuda" in r.text for r in alice.results if r.signals.get("linked"))


def test_a_signed_in_member_gets_links_from_company_files() -> None:
    s, store = _linked_stack()  # the story is a company file (no owner, no groups)
    q = "After Indrajit trapped Rama with magic darts, how did Rama get free?"
    resp = _searcher(s, store, 2).search(q, flt=SearchFilter(acl_groups=(), viewer="bob"))
    assert any("Garuda" in r.text for r in resp.results if r.signals.get("linked"))


def test_a_broken_link_store_never_breaks_search() -> None:
    s, store = _linked_stack()

    class Broken:
        def __call__(self, *a: Any) -> Any:
            raise RuntimeError("disk gone")

    sr = s.searcher(top_k=2, links=3, expand=0)
    sr.linker = Broken()  # type: ignore[assignment]
    resp = sr.search("Indrajit magic darts")
    assert resp.results and "links_error" in resp.debug


# ------------------------------------------------------------------------------------------------ web app
def test_an_upload_builds_links_with_the_uploaders_model_and_delete_removes_them(
        stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from rag.api import linkbuild
    from rag.api.settings import ModelSetup
    from rag.app import doc_id_for
    from test_api import as_user, upload

    _, ctx = stack
    model = FakeModel()
    monkeypatch.setattr(linkbuild, "_asker", lambda setup: (model, "fake-model"))
    lb = ctx.links
    lb._models = lambda uid: ModelSetup("openai", "m", "k", "", price_in=1.0, price_out=2.0) if uid else None
    lb._policy = lambda: ctx.settings.model_copy(update={"links_build": "company"})
    admin = as_user(stack, "admin")
    rec = upload(admin, ctx, "story.md", STORY, space="company")
    lb.wait_idle()
    doc_id = doc_id_for(__import__("pathlib").Path(ctx.db.upload(rec["id"])["stored_path"]))
    st = ctx.rag.links.status(doc_id)
    assert st and st["status"] == "built" and st["links"] == 7 and st["model"] == "fake-model" and "cost_usd" in st
    run = next(r for r in ctx.db.runs() if r["upload_id"] == rec["id"])
    step = next(x for x in run["stages"] if x["key"] == "link")
    assert step["status"] == "ok" and step["detail"]["read"] > 0
    assert lb.current(doc_id) and lb.overview()["built"] == 1

    # a personal file is not linked under the "company" rule, and nothing is read for it
    calls = model.calls
    upload(as_user(stack, "alice"), ctx, "mine.md", STORY.replace("Garuda", "Jatayu"))
    lb.wait_idle()
    assert model.calls == calls

    r = admin.delete(f"/api/documents/{rec['id']}")
    assert r.status_code in (200, 204), r.text
    ctx.uploads.wait_idle()
    assert ctx.rag.links.status(doc_id) is None


def test_a_file_already_queued_gets_no_second_waiting_step_and_a_restart_leaves_none(stack: Any) -> None:
    from rag.api.linkbuild import LinkBuilder
    from test_api import as_user, upload

    _, ctx = stack
    rec = upload(as_user(stack, "admin"), ctx, "story.md", STORY, space="company")
    run = next(r for r in ctx.db.runs() if r["upload_id"] == rec["id"])
    lb = ctx.links
    lb._policy = lambda: ctx.settings.model_copy(update={"links_build": "company"})
    lb._pending.add(rec["id"])  # a build of this file is already queued
    lb.after_index(ctx.db.upload(rec["id"]), run["id"], "someone")
    assert all(x["key"] != "link" for x in ctx.db.run(run["id"])["stages"])
    lb._pending.discard(rec["id"])

    stages = [*run["stages"], {"key": "link", "label": "Build link graph", "status": "running", "ms": None, "detail": {}}]
    ctx.db.update_run(run["id"], stages=stages)  # as if the app stopped mid-build
    fresh = LinkBuilder(ctx.rag, ctx.db, lambda uid: None, lambda: ctx.settings)
    fresh.start()
    fresh.stop()
    step = next(x for x in ctx.db.run(run["id"])["stages"] if x["key"] == "link")
    assert step["status"] == "skipped" and "stopped" in step["detail"]["reason"]
    assert ctx.db.run(run["id"])["status"] == "success"  # the file itself was fine


def test_passages_the_model_could_not_read_count_as_failed(stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from rag.api import linkbuild
    from rag.api.settings import ModelSetup
    from test_api import as_user, upload

    _, ctx = stack
    monkeypatch.setattr(linkbuild, "_asker", lambda setup: (FakeModel(fail_on="sandals"), "fake-model"))
    ctx.links._models = lambda uid: ModelSetup("openai", "m", "k", "") if uid else None
    ctx.links._policy = lambda: ctx.settings.model_copy(update={"links_build": "company"})
    upload(as_user(stack, "admin"), ctx, "story.md", STORY, space="company")
    ctx.links.wait_idle()
    view = ctx.links.overview()
    assert view["failed"] == 1 and view["built"] == 0  # building again retries the passage
    assert ctx.links.estimate("company")["files"] == 1


def test_build_for_existing_files_estimates_first_and_needs_an_admin(
        stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from rag.api import linkbuild
    from rag.api.settings import ModelSetup
    from test_api import as_user, upload

    _, ctx = stack
    monkeypatch.setattr(linkbuild, "_asker", lambda setup: (FakeModel(), "fake-model"))
    ctx.links._models = lambda uid: ModelSetup("openai", "m", "k", "") if uid else None
    admin = as_user(stack, "admin")
    upload(admin, ctx, "story.md", STORY, space="company")  # links are off by default: nothing is built
    assert ctx.links.overview()["built"] == 0
    assert as_user(stack, "alice").get("/api/links").status_code == 403
    monkeypatch.setattr(ctx.prefs, "user_model", lambda user: ModelSetup("openai", "m", "k", ""))
    view = admin.get("/api/links").json()
    assert view["estimate"]["files"] == 1 and view["estimate"]["tokens"] > 0
    r = admin.post("/api/links/build", json={"scope": "company"})
    assert r.status_code == 200, r.text
    ctx.links.wait_idle()
    assert ctx.links.overview()["built"] == 1
    assert admin.get("/api/links").json()["estimate"]["files"] == 0  # nothing left to build
    own = [x for x in ctx.db.runs() if [s["key"] for s in x["stages"]] == ["link"]]
    assert own and own[0]["status"] == "success" and own[0]["summary"]["outcome"] == "links"


def test_only_proper_names_and_terms_start_a_walk_whatever_the_question_s_case() -> None:
    facts = [("Rama", "trusted", "reason"), ("He", "spoke to", "Sita"), ("her sister", "met", "Rama"),
             ("king", "ruled", "Ayodhya"), ("capital surcharge", "applies to", "banks")]
    text = ("Then Rama went to Ayodhya, and the king was glad. For this reason Sita stayed with Rama; the king of "
            "Ayodhya agreed. A capital surcharge applies to banks.")
    gr = links.build_graph([("d", "c1", facts)], [text])
    assert links.names_in("why did the king trust reason and what did he tell her sister about rama", gr) == ["rama"]
    assert links.names_in("Who rules AYODHYA? does the capital surcharge apply", gr) == ["ayodhya", "capital surcharge"]


def test_a_short_name_is_linked_to_its_longer_forms() -> None:
    rows = [("d", "c1", [("Darcy", "danced with", "Elizabeth")]),
            ("d", "c2", [("Mr. Darcy", "wrote", "a letter to Elizabeth Bennet")]),
            ("d", "c3", [("Mr Darcy", "owns", "Pemberley")])]
    text = "Darcy danced. Then Mr. Darcy wrote, and Elizabeth Bennet read it; Darcy owns Pemberley."
    gr = links.build_graph(rows, [text])
    assert [k for k in gr.mentions if k.startswith("mr")] == ["mr darcy"]  # Mr. Darcy and Mr Darcy are one name
    start = {"n:darcy": 1.0}
    scores = links.personalized_pagerank(gr, start)
    assert scores[gr.index["p:c3"]] > 0, "a passage naming only Mr. Darcy was not reached from Darcy"
    assert links._short_forms("article 8(5) of the regulation") == set()  # a description, not a name
    assert "8(5)" not in links._short_forms("article 8(5)")
