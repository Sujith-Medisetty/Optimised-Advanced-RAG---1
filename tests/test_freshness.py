"""An earlier answer must not be trusted as current when the files it used have changed."""

from __future__ import annotations

import time
from typing import Any

from rag.api.freshness import answer_tag, build_notice, stale_answers, used_files
from test_api import POLICY, Scripted, ToolCall, as_user, calls, events, replace, says, upload

ALWAYS = lambda r: True  # noqa: E731


def up(fid: str, name: str, content_at: float) -> dict[str, Any]:
    return {"id": fid, "filename": name, "content_at": content_at}


def ans(mid: int, files: list[tuple[str, str]], read_at: float, kind: str = "files") -> dict[str, Any]:
    return {"id": mid, "role": "assistant", "text": "a",
            "tag": {"kind": kind, "files": [{"id": i, "name": n} for i, n in files], "read_at": read_at}}


def ask(mid: int, text: str, **extra: Any) -> dict[str, Any]:
    return {"id": mid, "role": "user", "text": text, **extra}


F1, F2 = "f_" + "a" * 12, "f_" + "b" * 12


# ---------------------------------------------------------------------------------------------- what an answer used
def test_used_files_reads_upload_ids_from_any_kind_of_source_once_each() -> None:
    sources = {1: {"path": f"company/{F1}/refunds.md"}, 2: {"path": f"personal/{F1}/refunds.md"},
               3: {"path": f"company/{F2}/orders.csv"}, 4: {"path": "repo/src/app.py"}, 5: {"path": None}}
    assert used_files(sources) == [{"id": F1, "name": "refunds.md"}, {"id": F2, "name": "orders.csv"}]


def test_the_tag_says_which_files_were_used_or_that_nothing_was_found() -> None:
    assert answer_tag({1: {"path": f"company/{F1}/a.md"}}, 2, 100.0, [])["kind"] == "files"
    assert answer_tag({}, 2, 100.0, []) == {"kind": "empty", "files": [], "read_at": 100.0}
    assert answer_tag({}, 0, 100.0, [])["kind"] == "none"


def test_an_answer_from_the_chat_alone_is_only_as_fresh_as_the_answer_it_drew_on() -> None:
    earlier = [ans(1, [(F1, "a.md")], 50.0), ask(2, "double that")]
    tag = answer_tag({}, 0, 200.0, earlier)
    assert tag["kind"] == "files" and tag["read_at"] == 50.0 and tag["files"][0]["id"] == F1
    assert tag["from"] == 1, "remembers which answer it drew on"
    again = answer_tag({}, 0, 300.0, [*earlier, {"id": 3, "role": "assistant", "tag": tag}])
    assert again["from"] == 1, "a chain of such answers still points at the original"


def test_being_told_about_an_answer_also_covers_the_answers_that_repeated_it() -> None:
    uploads = {F1: up(F1, "refunds.md", 150.0)}
    origin = ans(2, [(F1, "refunds.md")], 100.0)
    derived = {"id": 4, "role": "assistant", "text": "a", "tag": {**origin["tag"], "from": 2}}
    msgs = [ask(1, "q"), origin, ask(3, "double that", notice="n", notice_for=[2], notice_at=200.0), derived]
    assert stale_answers(msgs, uploads, ALWAYS, only_unnotified=True) == []
    assert [s.message_id for s in stale_answers(msgs, uploads, ALWAYS, only_unnotified=False)] == [2, 4]


# ---------------------------------------------------------------------------------------------- what is out of date
def test_only_answers_that_used_a_file_changed_after_they_started_are_stale() -> None:
    uploads = {F1: up(F1, "refunds.md", 150.0), F2: up(F2, "shipping.md", 10.0)}
    msgs = [ask(1, "refund window?"), ans(2, [(F1, "refunds.md")], 100.0),
            ask(3, "shipping?"), ans(4, [(F2, "shipping.md")], 100.0)]
    stale = stale_answers(msgs, uploads, ALWAYS, only_unnotified=True)
    assert [(s.message_id, s.changed) for s in stale] == [(2, ["refunds.md"])], "the other file did not change"
    uploads[F1]["content_at"] = 50.0  # changed BEFORE the answer was written: that answer already read the new text
    assert stale_answers(msgs, uploads, ALWAYS, only_unnotified=True) == []


def test_a_removed_file_makes_its_answers_stale() -> None:
    msgs = [ask(1, "q"), ans(2, [(F1, "refunds.md")], 100.0)]
    (s,) = stale_answers(msgs, {}, ALWAYS, only_unnotified=True)
    assert s.removed == ["refunds.md"]


def test_an_answer_that_found_nothing_is_stale_when_a_visible_file_appears() -> None:
    msgs = [ask(1, "q"), ans(2, [], 100.0, kind="empty")]
    uploads = {F1: up(F1, "new.md", 150.0), F2: up(F2, "secret.md", 160.0)}
    (s,) = stale_answers(msgs, uploads, lambda r: r["id"] == F1, only_unnotified=True)
    assert s.added == ["new.md"], "a file this person cannot see is not mentioned"
    assert stale_answers(msgs, {F1: up(F1, "old.md", 50.0)}, ALWAYS, only_unnotified=True) == []


def test_the_notice_is_given_once_and_again_after_a_second_change() -> None:
    uploads = {F1: up(F1, "refunds.md", 150.0)}
    first = [ask(1, "q1"), ans(2, [(F1, "refunds.md")], 100.0)]
    notice = build_notice(stale_answers(first, uploads, ALWAYS, only_unnotified=True), first)
    assert notice is not None and notice.message_ids == [2]
    told = [*first, ask(3, "q2", notice="x", notice_for=[2], notice_at=200.0)]
    assert stale_answers(told, uploads, ALWAYS, only_unnotified=True) == [], "already told: no repeat"
    assert len(stale_answers(told, uploads, ALWAYS, only_unnotified=False)) == 1, "the screen label stays"
    uploads[F1]["content_at"] = 300.0  # replaced again
    assert len(stale_answers(told, uploads, ALWAYS, only_unnotified=True)) == 1


def test_the_notice_names_the_files_and_the_questions_and_the_summary() -> None:
    msgs = [ask(1, "What is the refund window?"), ans(2, [(F1, "refunds.md")], 100.0)]
    uploads = {F1: up(F1, "refunds.md", 150.0)}
    notice = build_notice(stale_answers(msgs, uploads, ALWAYS, only_unnotified=True), msgs, summarized_upto=5)
    assert notice is not None
    assert "refunds.md was replaced" in notice.text and '"What is the refund window?"' in notice.text
    assert "Search again" in notice.text and "still valid" in notice.text and "summary" in notice.text
    assert notice.ui == "refunds.md was updated"
    assert build_notice([], msgs) is None


def test_a_hundred_turns_over_a_few_files_is_checked_in_milliseconds() -> None:
    files = [(f"f_{i:012x}", f"f{i}.md") for i in range(5)]
    uploads = {fid: up(fid, name, 10.0) for fid, name in files}
    msgs: list[dict[str, Any]] = []
    for i in range(100):
        msgs += [ask(2 * i + 1, f"question {i}"), ans(2 * i + 2, [files[i % 5], files[(i + 1) % 5]], 100.0)]
    uploads[files[0][0]]["content_at"] = 500.0
    t0 = time.perf_counter()
    stale = stale_answers(msgs, uploads, ALWAYS, only_unnotified=True)
    assert time.perf_counter() - t0 < 0.05 and len(stale) == 40


# ---------------------------------------------------------------------------------------------- in the app
def test_a_replaced_file_gives_one_notice_the_model_sees_and_the_person_sees(stack: Any) -> None:
    _, ctx = stack
    admin = as_user(stack, "admin")
    doc = upload(admin, ctx, "refunds.md", POLICY, "company")
    fake = Scripted([calls(ToolCall("t1", "search_docs", {"query": "refund physical goods"})), says("45 days [1]."),
                     says("Let me check again: 30 days."), says("Same as before: 30 days.")])
    ctx.agent.llm = fake
    alice = as_user(stack, "alice")
    cid = events(alice.post("/api/chat", json={"message": "Physical refunds?"}))[0]["id"]
    saved = alice.get(f"/api/conversations/{cid}").json()["messages"]
    assert saved[1]["tag"]["kind"] == "files" and saved[1]["tag"]["files"][0]["name"] == "refunds.md"
    assert "changed_files" not in saved[1], "nothing changed yet: no label"

    assert replace(admin, ctx, doc["id"], "refunds.md", POLICY.replace("45 days", "30 days")).status_code == 202
    after = alice.get(f"/api/conversations/{cid}").json()["messages"]
    assert after[1]["changed_files"] == ["refunds.md"]

    events(alice.post("/api/chat", json={"message": "So can I return it on day 40?", "conversation_id": cid}))
    sent = str(fake.seen[-1][-1]["content"])
    assert "refunds.md was replaced" in sent and '"Physical refunds?"' in sent and "Search again" in sent
    stored = alice.get(f"/api/conversations/{cid}").json()["messages"]
    assert stored[2]["notice_ui"] == "refunds.md was updated" and stored[2]["notice_for"] == [stored[1]["id"]]

    events(alice.post("/api/chat", json={"message": "And digital?", "conversation_id": cid}))
    again = alice.get(f"/api/conversations/{cid}").json()["messages"]
    assert "notice" not in again[4], "the same change is not announced twice"
    earlier_turn = str(fake.seen[-1])
    assert earlier_turn.count("refunds.md was replaced") == 1, "the notice stays in the history, once, unchanged"


def test_replacing_a_file_with_identical_content_is_not_a_change(stack: Any) -> None:
    _, ctx = stack
    admin = as_user(stack, "admin")
    doc = upload(admin, ctx, "refunds.md", POLICY, "company")
    fake = Scripted([calls(ToolCall("t1", "search_docs", {"query": "refund physical goods"})), says("45 days [1]."),
                     says("Still 45 days.")])
    ctx.agent.llm = fake
    alice = as_user(stack, "alice")
    cid = events(alice.post("/api/chat", json={"message": "Physical refunds?"}))[0]["id"]
    assert replace(admin, ctx, doc["id"], "refunds.md", POLICY).status_code == 202
    events(alice.post("/api/chat", json={"message": "Sure?", "conversation_id": cid}))
    assert "Update:" not in str(fake.seen[-1][-1]["content"])
    assert "changed_files" not in alice.get(f"/api/conversations/{cid}").json()["messages"][1]


def test_a_new_file_makes_an_earlier_nothing_found_answer_stale(stack: Any) -> None:
    _, ctx = stack
    admin = as_user(stack, "admin")
    alice = as_user(stack, "alice")
    fake = Scripted([says("I could not find that in your files.")])
    ctx.agent.llm = fake
    cid = events(alice.post("/api/chat", json={"message": "What is the warranty period?"}))[0]["id"]
    ctx.db.add_message(cid, "assistant", {"text": "I could not find that in your files.", "sources": [],
                                          "tag": {"kind": "empty", "files": [], "read_at": time.time()}})
    upload(admin, ctx, "warranty.md", "# Warranty\n\nThe warranty lasts 24 months.\n", "company")
    fake.steps.append(says("Checking again: 24 months."))
    events(alice.post("/api/chat", json={"message": "Are you sure?", "conversation_id": cid}))
    sent = str(fake.seen[-1][-1]["content"])
    assert "warranty.md was added or changed" in sent and "found nothing" in sent


def test_the_notice_spells_out_what_to_search_again_and_what_to_reuse() -> None:
    """The model gets rules, not a hint: the out-of-date questions as a list, and that later answers can be reused."""
    msgs = [{"id": 1, "role": "user", "text": "What is the refund window?"},
            {"id": 2, "role": "assistant", "text": "45 days [1]", "tag": {"kind": "files", "read_at": 1.0,
                                                                          "files": [{"id": "f_aaaaaaaaaaaa",
                                                                                     "name": "refunds.md"}]}}]
    notice = build_notice(stale_answers(msgs, {"f_aaaaaaaaaaaa": {"id": "f_aaaaaaaaaaaa", "filename": "refunds.md",
                                                                  "content_at": 5.0}},
                                        lambda r: True, only_unnotified=True), msgs)
    assert notice is not None
    assert 'OUT OF DATE' in notice.text and '  - "What is the refund window?"' in notice.text
    assert "Do NOT reuse facts from those answers" in notice.text
    assert "every answer given AFTER this note, is still valid" in notice.text


def test_two_changes_in_one_chat_flag_exactly_the_answers_that_read_old_content() -> None:
    """q1 q2 | change | q3 q4 q5 | change | q6 q7 q8. At q6 the answers to q1-q5 are out of date (all read an older
    version); at q7 and q8 nothing is new, so no note, and q6's answer (read after the 2nd change) stays valid."""
    uploads = {F1: up(F1, "budget.pdf", 0.0)}
    msgs: list[dict[str, Any]] = [ask(1, "q1"), ans(2, [(F1, "budget.pdf")], 10.0),
                                  ask(3, "q2"), ans(4, [(F1, "budget.pdf")], 20.0)]
    uploads[F1]["content_at"] = 30.0  # first change
    first = build_notice(stale_answers(msgs, uploads, ALWAYS, only_unnotified=True), msgs)
    assert first is not None and first.message_ids == [2, 4]
    msgs += [ask(5, "q3", notice=first.text, notice_for=first.message_ids, notice_at=40.0),
             ans(6, [(F1, "budget.pdf")], 40.0), ask(7, "q4"), ans(8, [(F1, "budget.pdf")], 50.0),
             ask(9, "q5"), ans(10, [(F1, "budget.pdf")], 60.0)]
    assert stale_answers(msgs, uploads, ALWAYS, only_unnotified=True) == [], "q4 and q5 get no repeated note"
    uploads[F1]["content_at"] = 70.0  # second change
    second = build_notice(stale_answers(msgs, uploads, ALWAYS, only_unnotified=True), msgs)
    assert second is not None and second.message_ids == [2, 4, 6, 8, 10], "everything before the 2nd change"
    assert "the most recent one counts" in second.text
    msgs += [ask(11, "q6", notice=second.text, notice_for=second.message_ids, notice_at=80.0),
             ans(12, [(F1, "budget.pdf")], 80.0), ask(13, "q7"), ans(14, [(F1, "budget.pdf")], 90.0)]
    assert stale_answers(msgs, uploads, ALWAYS, only_unnotified=True) == [], "q7 and q8: no note, q6 is fresh"


def test_a_chat_across_two_replacements_flags_old_answers_and_keeps_the_newest_ones(stack: Any) -> None:
    """End to end through the chat route: q1 q2 | replace | q3 q4 q5 | replace | q6 q7 q8.
    q5 and q8 are answered from the chat (no search). At q6 the note names q1-q5 (q5 repeated q4's old figure); at q7
    and q8 there is no new note, q6's answer is not flagged, and the newest note tells the model the latest counts."""
    _, ctx = stack
    admin = as_user(stack, "admin")
    doc = upload(admin, ctx, "refunds.md", POLICY, "company")

    def search(text: str) -> list[Any]:
        return [calls(ToolCall("t", "search_docs", {"query": "refund physical goods"})), says(text)]

    fake = Scripted([*search("45 days [1]."), *search("Also 45 days [1]."),
                     *search("Now 30 days [1]."), *search("30 days for physical goods [1]."), says("As above: 30 days."),
                     *search("Now 60 days [1]."), *search("60 days [1]."), says("As in your earlier answer: 60 days.")])
    ctx.agent.llm = fake
    alice = as_user(stack, "alice")

    def chat(text: str, cid: str | None = None) -> str:
        body = {"message": text, **({"conversation_id": cid} if cid else {})}
        return str(events(alice.post("/api/chat", json=body))[0]["id"])

    def sent() -> str:  # the person's message as the model received it on the latest turn (not a tool result)
        for m in reversed(fake.seen[-1]):
            if m.get("role") == "user" and "tool_result" not in str(m["content"])[:40]:
                return str(m["content"])
        raise AssertionError("no message from the person was sent")

    cid = chat("q1 refund window?")
    chat("q2 physical goods?", cid)
    assert replace(admin, ctx, doc["id"], "refunds.md", POLICY.replace("45 days", "30 days")).status_code == 202
    chat("q3 refund window now?", cid)
    assert '"q1 refund window?"' in sent() and '"q2 physical goods?"' in sent() and "OUT OF DATE" in sent()
    chat("q4 and physical goods?", cid)
    assert "[Update: refunds.md" not in sent(), "nothing new since the first note"
    chat("q5 so 30 days?", cid)
    assert "[Update: refunds.md" not in sent()

    assert replace(admin, ctx, doc["id"], "refunds.md", POLICY.replace("45 days", "60 days")).status_code == 202
    chat("q6 refund window today?", cid)
    note = sent()
    for q in ("q1 refund window?", "q2 physical goods?", "q3 refund window now?", "q4 and physical goods?",
              "q5 so 30 days?"):
        assert f'"{q}"' in note, f"{q} read an older version and must be named"
    assert "q6" not in note.split("[Update:", 1)[1] and "the most recent one counts" in note

    chat("q7 physical goods today?", cid)
    assert "[Update: refunds.md" not in sent(), "q6 and q7 read the newest version: no new note"
    chat("q8 so 60 days, as you said?", cid)
    assert "[Update: refunds.md" not in sent()
    history = str(fake.seen[-1])
    assert history.count("[Update: refunds.md was replaced") == 2, "both notes stay in the history, once each"

    msgs = alice.get(f"/api/conversations/{cid}").json()["messages"]
    answers = [m for m in msgs if m["role"] == "assistant"]
    assert [bool(a.get("changed_files")) for a in answers] == [True] * 5 + [False] * 3, \
        "the screen marks q1-q5 as based on an older file, and q6-q8 as current"


def test_reading_a_file_again_with_the_same_words_does_not_flag_earlier_answers(stack: Any) -> None:
    """"Read again" (for example after a pipeline update that only fixes page numbers) keeps every passage's words,
    so earlier answers are still right and must not be flagged; a real replace still is."""
    _, ctx = stack
    admin = as_user(stack, "admin")
    doc = upload(admin, ctx, "refunds.md", POLICY, "company")
    fake = Scripted([calls(ToolCall("t1", "search_docs", {"query": "refund physical goods"})), says("45 days [1]."),
                     says("Still 45 days.")])
    ctx.agent.llm = fake
    alice = as_user(stack, "alice")
    cid = events(alice.post("/api/chat", json={"message": "Physical refunds?"}))[0]["id"]
    assert admin.post(f"/api/documents/{doc['id']}/reread").status_code == 202
    ctx.uploads.wait_idle()
    msgs = alice.get(f"/api/conversations/{cid}").json()["messages"]
    assert "changed_files" not in msgs[1], "same words after a re-read: the answer is still current"
    events(alice.post("/api/chat", json={"message": "Sure?", "conversation_id": cid}))
    assert "[Update:" not in str(fake.seen[-1][-1]["content"])
    assert replace(admin, ctx, doc["id"], "refunds.md", POLICY.replace("45 days", "30 days")).status_code == 202
    assert alice.get(f"/api/conversations/{cid}").json()["messages"][1]["changed_files"] == ["refunds.md"]


def test_a_second_notice_built_from_every_stale_answer_also_names_the_one_an_earlier_notice_named() -> None:
    """Two files change one after the other. The second notice says "every other earlier answer is still valid", so
    it has to be built from every stale answer (as the chat does), not only from the ones no notice has named."""
    f2 = "f2"
    uploads = {F1: up(F1, "refunds.md", 0.0), f2: up(f2, "budget.csv", 0.0)}
    msgs: list[dict[str, Any]] = [ask(1, "q1"), ans(2, [(F1, "refunds.md")], 10.0),
                                  ask(3, "q2"), ans(4, [(f2, "budget.csv")], 20.0)]
    uploads[F1]["content_at"] = 30.0
    first = build_notice(stale_answers(msgs, uploads, ALWAYS, only_unnotified=True), msgs)
    assert first is not None and first.message_ids == [2]
    msgs += [ask(5, "q3", notice=first.text, notice_for=first.message_ids, notice_at=40.0),
             ans(6, [(f2, "budget.csv")], 40.0)]
    uploads[f2]["content_at"] = 50.0
    fresh = stale_answers(msgs, uploads, ALWAYS, only_unnotified=True)
    assert [s.message_id for s in fresh] == [4, 6], "only the answers no notice has named"
    second = build_notice(stale_answers(msgs, uploads, ALWAYS, only_unnotified=False), msgs)
    assert second is not None and second.message_ids == [2, 4, 6]



def test_the_note_says_only_what_applies() -> None:
    """A removal cannot make an earlier "nothing found" wrong, and "the most recent note counts" needs an earlier one."""
    from rag.api.freshness import Stale

    msgs = [{"id": 1, "role": "user", "text": "What is the refund window?"}, {"id": 2, "role": "assistant", "text": "45"}]
    removed = build_notice([Stale(2, removed=["refunds.md"])], msgs)
    assert removed is not None and "found nothing" not in removed.text and "nothing was found" not in removed.text
    assert "most recent one counts" not in removed.text, "the first note in a chat"
    added = build_notice([Stale(2, added=["warranty.md"])], msgs)
    assert added is not None and "found nothing" in added.text and "nothing was found" in added.text
    later = [*msgs, {"id": 3, "role": "user", "text": "and now?", "notice_for": [2], "notice_at": time.time()}]
    again = build_notice([Stale(2, changed=["refunds.md"])], later)
    assert again is not None and "most recent one counts" in again.text
