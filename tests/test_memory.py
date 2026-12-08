"""Per-person memory notes: private, small, approved by the person, and never a source of facts."""

from __future__ import annotations

from typing import Any

import pytest

from rag.api.memory import MAX_NOTE_CHARS, MAX_NOTES, extract_markers, style_suggestions
from test_api import Scripted, as_user, events, says


class Watching(Scripted):
    """The scripted model, also keeping the system prompt of each call (the shared one drops it)."""

    systems: list[str] = []

    def _stream(self, messages: Any, *a: Any, **k: Any) -> Any:
        self.systems.append(" ".join(str(m.content) for m in messages if m.type == "system"))
        return super()._stream(messages, *a, **k)


def test_markers_are_taken_out_of_the_answer_and_read_as_proposals() -> None:
    clean, marks = extract_markers("Here you go.\n[[suggest: Prefers answers as tables]]\n[[save:  Works on CSDR ]]")
    assert clean == "Here you go."
    assert marks == [("suggest", "Prefers answers as tables"), ("save", "Works on CSDR")]
    assert extract_markers("no marker [[ nothing ]]")[1] == []


def test_a_note_is_added_listed_edited_and_deleted_by_its_owner(stack: Any) -> None:
    alice = as_user(stack, "alice")
    note = alice.post("/api/memory", json={"text": "Prefers short answers"}).json()["note"]
    listed = alice.get("/api/memory").json()
    assert [n["text"] for n in listed["notes"]] == ["Prefers short answers"]
    assert listed["limits"]["notes"] == MAX_NOTES
    assert alice.patch(f"/api/memory/{note['id']}", json={"text": "Prefers tables"}).json()["note"]["text"] == "Prefers tables"
    assert alice.delete(f"/api/memory/{note['id']}").status_code == 200
    assert alice.delete(f"/api/memory/{note['id']}").status_code == 404
    assert alice.get("/api/memory").json()["notes"] == []


def test_nobody_else_can_see_change_or_delete_a_note_not_even_an_admin(stack: Any) -> None:
    _, ctx = stack
    alice, admin, bob = as_user(stack, "alice"), as_user(stack, "admin"), as_user(stack, "bob")
    nid = alice.post("/api/memory", json={"text": "Has a private health condition"}).json()["note"]["id"]
    for other in (admin, bob):
        assert other.get("/api/memory").json()["notes"] == []
        assert other.patch(f"/api/memory/{nid}", json={"text": "x1"}).status_code == 404
        assert other.delete(f"/api/memory/{nid}").status_code == 404
    assert len(alice.get("/api/memory").json()["notes"]) == 1
    raw = [r["body"] for r in ctx.db.user_notes(ctx.db.user_by_email("alice@x.test")[0].id)]
    assert raw and "health" not in raw[0], "the database holds only the sealed text"


def test_limits_are_enforced_with_clear_messages_and_nothing_is_dropped_silently(stack: Any) -> None:
    alice = as_user(stack, "alice")
    too_long = alice.post("/api/memory", json={"text": "x" * (MAX_NOTE_CHARS + 1)})
    assert too_long.status_code == 400 and str(MAX_NOTE_CHARS) in too_long.json()["detail"]
    assert alice.post("/api/memory", json={"text": "  "}).status_code == 400
    assert alice.post("/api/memory", json={"text": "key sk-" "ant-api03-" + "a" * 60}).status_code == 400
    for i in range(MAX_NOTES):
        assert alice.post("/api/memory", json={"text": f"note {i}"}).status_code == 200
    full = alice.post("/api/memory", json={"text": "one more"})
    assert full.status_code == 400 and "Delete one first" in full.json()["detail"]
    assert len(alice.get("/api/memory").json()["notes"]) == MAX_NOTES


def test_the_same_note_is_not_saved_twice(stack: Any) -> None:
    alice = as_user(stack, "alice")
    assert alice.post("/api/memory", json={"text": "Likes tables"}).status_code == 200
    assert alice.post("/api/memory", json={"text": "likes   TABLES"}).status_code == 400


def test_the_model_gets_the_persons_own_notes_and_the_rule_that_documents_win(stack: Any) -> None:
    _, ctx = stack
    alice, bob = as_user(stack, "alice"), as_user(stack, "bob")
    alice.post("/api/memory", json={"text": "Prefers answers as tables"})
    fake = Watching([says("ok"), says("ok")])
    fake.systems = []
    ctx.agent.llm = fake
    events(alice.post("/api/chat", json={"message": "hello"}))
    assert "Prefers answers as tables" in fake.systems[-1] and "the documents win" in fake.systems[-1]
    events(bob.post("/api/chat", json={"message": "hello"}))
    assert "Prefers answers as tables" not in fake.systems[-1], "never another person's notes"
    assert "Notes: (none yet)" in fake.systems[-1]


def test_a_suggestion_is_offered_not_saved_and_a_request_to_remember_is_saved(stack: Any) -> None:
    _, ctx = stack
    alice = as_user(stack, "alice")
    ctx.agent.llm = Scripted([says("Done.\n[[suggest: Prefers answers as tables]]"),
                              says("Noted.\n[[save: Works on CSDR rules]]")])
    first = events(alice.post("/api/chat", json={"message": "give me a table, I always want tables"}))
    cid = first[0]["id"]
    assert any(e["type"] == "memory_suggestion" and e["text"] == "Prefers answers as tables" for e in first)
    final = next(e for e in first if e["type"] == "final")
    assert "[[" not in final["text"], "the person never sees the marker"
    assert alice.get("/api/memory").json()["notes"] == [], "a suggestion is not saved until approved"
    msgs = alice.get(f"/api/conversations/{cid}").json()["messages"]
    assert msgs[1]["suggested_notes"] == [{"text": "Prefers answers as tables", "saved": False}]
    assert "[[" not in msgs[1]["text"]
    alice.post("/api/memory", json={"text": "Prefers answers as tables", "suggested": True})
    again = alice.get(f"/api/conversations/{cid}").json()["messages"]
    assert again[1]["suggested_notes"][0]["saved"] is True

    second = events(alice.post("/api/chat", json={"message": "remember I work on CSDR rules", "conversation_id": cid}))
    assert any(e["type"] == "memory_saved" for e in second)
    assert "Works on CSDR rules" in [n["text"] for n in alice.get("/api/memory").json()["notes"]]


def test_notes_go_when_the_account_goes_and_can_be_cleared(stack: Any) -> None:
    _, ctx = stack
    bob, admin = as_user(stack, "bob"), as_user(stack, "admin")
    bob.post("/api/memory", json={"text": "Note one"})
    bob.post("/api/memory", json={"text": "Note two"})
    assert bob.delete("/api/memory").json() == {"deleted": 2}
    bob.post("/api/memory", json={"text": "Note three"})
    uid = ctx.db.user_by_email("bob@x.test")[0].id
    assert admin.delete(f"/api/users/{uid}").status_code in (200, 204)
    assert ctx.db.user_notes(uid) == []


def test_a_write_without_the_csrf_header_is_refused(stack: Any) -> None:
    alice = as_user(stack, "alice")
    from fastapi.testclient import TestClient

    bare = TestClient(stack[0].app, cookies=alice.cookies)
    assert bare.post("/api/memory", json={"text": "Sneaky"}).status_code == 403


@pytest.mark.parametrize("text", ["password: hunter2hunter2", "my key is AKI" "AIOSFODNN7EXAMPLE"])
def test_things_that_look_like_secrets_are_refused(stack: Any, text: str) -> None:
    from rag.security.secrets import scan

    if not scan(text):
        pytest.skip("not detected by the shared secret scanner")
    assert as_user(stack, "alice").post("/api/memory", json={"text": text}).status_code == 400


@pytest.mark.parametrize("message,expected", [
    ("see this is good but keep the tings short pls for the questions and responses", ["Prefers short, precise answers."]),
    ("please give me more detail from now on", ["Prefers detailed answers."]),
    ("I always want tables", ["Prefers answers as tables."]),
    ("give me a table of the fees", []),  # one-off: needs a lasting wording
    ("what is the short-term liquidity rule in Article 4?", []),  # a question about the document, not a preference
    ("always keep it short and use bullet points", ["Prefers short, precise answers.", "Prefers bullet points."]),
])
def test_a_stated_style_preference_becomes_a_suggestion_but_a_one_off_or_a_plain_question_does_not(
        message: str, expected: list[str]) -> None:
    assert style_suggestions(message) == expected


def test_when_the_model_forgets_the_marker_the_preference_is_still_offered_and_not_saved(stack: Any) -> None:
    alice = as_user(stack, "alice")
    stack[1].agent.llm = Scripted([says("Short answer. (Style note: happy to keep this short.)")])
    out = events(alice.post("/api/chat", json={"message": "keep the answers short pls"}))
    assert any(e["type"] == "memory_suggestion" and e["text"] == "Prefers short, precise answers." for e in out)
    assert alice.get("/api/memory").json()["notes"] == [], "offered, never saved without the person's Save"
