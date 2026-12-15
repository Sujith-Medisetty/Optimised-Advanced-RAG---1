"""A chat is named after what it is about, written WHILE the answer is written (so the name appears within a moment of
asking), a person can rename any chat, and a name they chose is never overwritten."""

from __future__ import annotations

from typing import Any

from rag.api.agent import tidy_title
from test_api import LLMTurn, Scripted, as_user, events


def ready(stack: Any, answers: list[str], titles: list[str]) -> Any:
    """A signed-in member whose model answers questions from `answers` and writes names from `titles` (in order). The
    naming call happens alongside the answer, so the fake model tells the two apart by what it is asked."""
    _, ctx = stack
    ctx.agent.cfg.auto_title = True
    answers, titles = list(answers), list(titles)

    def step(messages: Any, allow: bool) -> LLMTurn:
        if str(messages[-1]["content"]).startswith("Question: "):  # the naming request (system messages are not shown)
            if not titles:
                raise RuntimeError("the naming call failed")
            return LLMTurn(titles.pop(0), [], {"input_tokens": 30, "output_tokens": 5})
        return LLMTurn(answers.pop(0), [], {"input_tokens": 100, "output_tokens": 20})

    ctx.agent.factory = lambda setup, name: Scripted([step])
    bob = as_user(stack, "bob")
    assert bob.put("/api/settings/user", json={"values": {"api_key": "sk-" "ant-api03-FAKE-KEY-123456",
                                                         "model_name": "m"}}).status_code == 200
    return bob


def title_of(client: Any, cid: str) -> str:
    return next(c["title"] for c in client.get("/api/conversations").json()["conversations"] if c["id"] == cid)


def types(evs: list[dict[str, Any]]) -> list[str]:
    return [e["type"] for e in evs]


def test_a_new_chat_is_named_while_it_is_answered_and_the_browser_is_told(stack: Any) -> None:
    bob = ready(stack, ["Zebras have unique stripes."], ['"Zebra stripes explained."'])
    evs = events(bob.post("/api/chat", json={"message": "hey so i was wondering about zebras and their stripes?"}))
    cid = next(e["id"] for e in evs if e["type"] == "conversation")
    assert types(evs).index("naming") < types(evs).index("final")  # the name is being written before the answer is done
    assert next(e for e in evs if e["type"] == "title") == {"type": "title", "id": cid, "title": "Zebra stripes explained"}
    assert title_of(bob, cid) == "Zebra stripes explained"


def test_a_chat_that_still_has_its_first_line_as_its_name_is_named_on_its_next_turn(stack: Any) -> None:
    """Chats from before names were written: named after their next answer, from their FIRST exchange."""
    _, ctx = stack
    bob = ready(stack, ["Zebras have unique stripes.", "A second answer."], ["Zebra stripes explained"])
    ctx.agent.cfg.auto_title = False  # the first turn is not named (as it was before this feature existed)
    cid = next(e["id"] for e in events(bob.post("/api/chat", json={"message": "zebras and their stripes?"}))
               if e["type"] == "conversation")
    assert title_of(bob, cid) == "zebras and their stripes?"
    ctx.agent.cfg.auto_title = True
    evs = events(bob.post("/api/chat", json={"message": "and horses?", "conversation_id": cid}))
    assert next(e for e in evs if e["type"] == "title")["title"] == "Zebra stripes explained"
    assert title_of(bob, cid) == "Zebra stripes explained"


def test_a_failed_naming_keeps_the_first_line_and_tells_the_browser_there_is_no_name(stack: Any) -> None:
    bob = ready(stack, ["An answer."], [])  # the naming call fails
    evs = events(bob.post("/api/chat", json={"message": "first line\nsecond line"}))
    assert next(e for e in evs if e["type"] == "final")
    assert next(e for e in evs if e["type"] == "title")["title"] is None  # so the page stops showing "naming…"
    assert title_of(bob, next(e["id"] for e in evs if e["type"] == "conversation")) == "first line"


def test_a_name_the_person_chose_is_not_overwritten(stack: Any) -> None:
    _, ctx = stack
    bob = ready(stack, ["An answer."], ["Machine name"])
    real = ctx.agent.title

    def slow_title(q: str, a: str, setup: Any) -> tuple[str, int]:
        cid = bob.get("/api/conversations").json()["conversations"][0]["id"]
        bob.patch(f"/api/conversations/{cid}", json={"title": "Mine"})  # the person renames it while it is being named
        return real(q, a, setup)

    ctx.agent.title = slow_title
    evs = events(bob.post("/api/chat", json={"message": "hello there"}))
    assert next(e for e in evs if e["type"] == "title")["title"] is None
    assert title_of(bob, next(e["id"] for e in evs if e["type"] == "conversation")) == "Mine"


def test_a_later_message_does_not_rename_the_chat(stack: Any) -> None:
    bob = ready(stack, ["One.", "Two."], ["Topic name", "Another name"])
    cid = next(e["id"] for e in events(bob.post("/api/chat", json={"message": "first"})) if e["type"] == "conversation")
    evs = events(bob.post("/api/chat", json={"message": "second", "conversation_id": cid}))
    assert "naming" not in types(evs)
    assert title_of(bob, cid) == "Topic name"  # named once; later turns leave it alone


def test_nothing_is_written_when_there_is_no_model(stack: Any) -> None:
    _, ctx = stack
    ctx.agent.cfg.auto_title = True
    bob = as_user(stack, "bob")  # no key saved: the answer is the "no model connected" reply
    evs = events(bob.post("/api/chat", json={"message": "hello"}))
    assert "naming" not in types(evs) and "title" not in types(evs)


def test_renaming_works_and_only_for_the_owner(stack: Any) -> None:
    bob = ready(stack, ["One."], ["Topic name"])
    cid = next(e["id"] for e in events(bob.post("/api/chat", json={"message": "first"})) if e["type"] == "conversation")
    assert bob.patch(f"/api/conversations/{cid}", json={"title": "My own name"}).status_code == 200
    assert bob.get(f"/api/conversations/{cid}").json()["conversation"]["title"] == "My own name"
    alice = as_user(stack, "alice")
    alice.patch(f"/api/conversations/{cid}", json={"title": "Hijacked"})
    assert bob.get(f"/api/conversations/{cid}").json()["conversation"]["title"] == "My own name"
    assert bob.patch(f"/api/conversations/{cid}", json={"title": ""}).status_code == 422  # a name cannot be empty


def test_title_cleaning() -> None:
    assert tidy_title('  "Zebra stripes."  \nA second line') == "Zebra stripes"
    assert tidy_title("Title: **Quarterly sales**") == "Quarterly sales"
    assert tidy_title("x" * 200) == "x" * 60
    assert tidy_title("") == "" and tidy_title("  \n ") == ""
    assert tidy_title("<think>I should name this</think>\nZebra stripes") == "Zebra stripes"  # reasoning models


def test_the_naming_call_counts_in_the_persons_daily_tokens(stack: Any) -> None:
    """G9: the call that names a chat is the person's too; it was left out of their daily count."""
    import time

    _, ctx = stack
    bob = ready(stack, ["Zebras have unique stripes."], ["Zebra stripes explained"])
    events(bob.post("/api/chat", json={"message": "zebras and their stripes?"}))
    bob_id = next(u.id for u in ctx.db.users() if u.email.startswith("bob"))
    deadline = time.time() + 5  # both are added just after they end
    while ctx.db.chat_use(bob_id, 0)[1] < 120 + 35 and time.time() < deadline:
        time.sleep(0.05)
    assert ctx.db.chat_use(bob_id, 0)[1] == 120 + 35  # the answer (100 + 20) and the name (30 + 5)
