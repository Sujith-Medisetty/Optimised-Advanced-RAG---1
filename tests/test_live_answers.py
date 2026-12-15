"""An answer is written by the server, not by the open browser tab: refreshing (or leaving) does not lose it, the page
can join it again from its start, and only the Stop button, or deleting the chat, ends it."""

from __future__ import annotations

import threading
import time
from typing import Any

from rag.api.live import LiveRun, LiveRuns
from test_api import LLMTurn, Scripted, as_user, events


def slow_model(ctx: Any, gate: threading.Event, text: str = "The full answer.") -> None:
    """A model that waits for `gate` before it answers, so a test can do things while the answer is being written."""
    def step(messages: Any, allow: bool) -> LLMTurn:
        gate.wait(15)
        return LLMTurn(text, [], {"input_tokens": 10, "output_tokens": 5})
    ctx.agent.factory = lambda setup, name: Scripted([step])


def member(stack: Any) -> Any:
    bob = as_user(stack, "bob")
    assert bob.put("/api/settings/user", json={"values": {"api_key": "sk-" "ant-api03-FAKE-KEY-123456",
                                                         "model_name": "m"}}).status_code == 200
    return bob


def ask_in_background(client: Any, **body: Any) -> tuple[threading.Thread, dict[str, Any]]:
    out: dict[str, Any] = {}

    def go() -> None:
        out["response"] = client.post("/api/chat", json=body)

    t = threading.Thread(target=go, daemon=True)
    t.start()
    return t, out


def wait_for(check: Any, seconds: float = 10) -> Any:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if (got := check()):
            return got
        time.sleep(0.05)
    raise AssertionError("timed out waiting")


def running_chat(client: Any) -> dict[str, Any]:
    return wait_for(lambda: next((c for c in client.get("/api/conversations").json()["conversations"] if c["running"]), None))


def test_a_chat_that_is_being_answered_says_so_and_can_be_joined_from_the_start(stack: Any) -> None:
    _, ctx = stack
    gate = threading.Event()
    slow_model(ctx, gate)
    bob = member(stack)
    asked, out = ask_in_background(bob, message="what is a zebra?")
    chat = running_chat(bob)  # what the sidebar shows after a refresh
    assert bob.get(f"/api/conversations/{chat['id']}").json()["running"] is True
    # the question is already saved, so a refreshed page still shows it
    assert [m["role"] for m in bob.get(f"/api/conversations/{chat['id']}").json()["messages"]] == ["user"]
    joined: dict[str, Any] = {}
    late = threading.Thread(target=lambda: joined.update(r=bob.get(f"/api/conversations/{chat['id']}/stream")), daemon=True)
    late.start()
    time.sleep(0.3)
    gate.set()
    asked.join(15)
    late.join(15)
    first, second = events(out["response"]), events(joined["r"])
    assert [e["type"] for e in second] == [e["type"] for e in first], "the page that joined later missed events"
    assert next(e for e in second if e["type"] == "final")["text"] == "The full answer."
    after = bob.get(f"/api/conversations/{chat['id']}").json()
    assert after["running"] is False and after["messages"][-1]["text"] == "The full answer."


def test_a_chat_cannot_be_asked_again_while_it_is_still_answering(stack: Any) -> None:
    _, ctx = stack
    gate = threading.Event()
    slow_model(ctx, gate)
    bob = member(stack)
    asked, _ = ask_in_background(bob, message="first")
    chat = running_chat(bob)
    assert bob.post("/api/chat", json={"message": "second", "conversation_id": chat["id"]}).status_code == 409
    gate.set()
    asked.join(15)
    assert len(bob.get(f"/api/conversations/{chat['id']}").json()["messages"]) == 2  # the refused question left no trace


def test_nobody_else_can_join_or_stop_your_answer(stack: Any) -> None:
    _, ctx = stack
    gate = threading.Event()
    slow_model(ctx, gate)
    asked, _ = ask_in_background(member(stack), message="private")
    chat = running_chat(as_user(stack, "bob"))
    alice = as_user(stack, "alice")
    assert alice.get(f"/api/conversations/{chat['id']}/stream").status_code == 404
    alice.post(f"/api/conversations/{chat['id']}/stop")
    gate.set()
    asked.join(15)
    assert as_user(stack, "bob").get(f"/api/conversations/{chat['id']}").json()["messages"][-1]["text"] == "The full answer."


def test_stop_ends_the_answer_and_saves_nothing_more(stack: Any) -> None:
    _, ctx = stack
    gate = threading.Event()
    slow_model(ctx, gate)
    bob = member(stack)
    asked, _ = ask_in_background(bob, message="stop me")
    chat = running_chat(bob)
    assert bob.post(f"/api/conversations/{chat['id']}/stop").status_code == 200
    gate.set()
    asked.join(15)
    wait_for(lambda: bob.get(f"/api/conversations/{chat['id']}").json()["running"] is False)
    msgs = bob.get(f"/api/conversations/{chat['id']}").json()["messages"]
    # the only reply is the note that it was stopped (since 2026-12-14: a restart no longer calls it "interrupted")
    assert [(m["role"], m["text"], m.get("error")) for m in msgs] == [("user", "stop me", None),
                                                                      ("assistant", "", "You stopped this answer.")]
    assert ctx.chat_slots.acquire(blocking=False)  # the assistant slot was given back
    ctx.chat_slots.release()


def test_deleting_a_chat_while_it_answers_leaves_nothing_behind(stack: Any) -> None:
    _, ctx = stack
    gate = threading.Event()
    slow_model(ctx, gate)
    bob = member(stack)
    asked, _ = ask_in_background(bob, message="delete me")
    chat = running_chat(bob)
    assert bob.delete(f"/api/conversations/{chat['id']}").status_code == 200
    gate.set()
    asked.join(15)
    time.sleep(0.5)
    left = ctx.db._conn.execute("SELECT COUNT(*) FROM messages WHERE conversation_id = ?", (chat["id"],)).fetchone()[0]
    assert left == 0, "the answer was written into a chat that no longer exists"


def test_a_failed_answer_does_not_leave_the_chat_stuck_as_running(stack: Any) -> None:
    _, ctx = stack
    ctx.agent.factory = lambda setup, name: Scripted([lambda m, a: RuntimeError("the model is down")])
    bob = member(stack)
    evs = events(bob.post("/api/chat", json={"message": "hi"}))
    assert any(e["type"] == "error" for e in evs)
    cid = next(e["id"] for e in evs if e["type"] == "conversation")
    assert bob.get(f"/api/conversations/{cid}").json()["running"] is False
    assert bob.post("/api/chat", json={"message": "again", "conversation_id": cid}).status_code == 200


def test_a_live_run_replays_to_a_follower_that_arrives_late() -> None:
    run = LiveRun("u")
    run.push("a")
    run.push("b")
    seen: list[str] = []
    t = threading.Thread(target=lambda: seen.extend(x for x in run.follow() if not x.startswith(":")), daemon=True)
    t.start()
    run.push("c")
    run.finish()
    t.join(5)
    assert seen == ["a", "b", "c"]
    assert list(run.follow()) == ["a", "b", "c"]  # and again afterwards, until it is forgotten


def test_runs_belong_to_their_person_and_one_at_a_time() -> None:
    runs = LiveRuns()
    first = runs.start("c1", "u1")
    assert first is not None and runs.start("c1", "u1") is None  # still answering
    assert runs.get("c1", "u2") is None and runs.get("c1", "u1") is first
    assert runs.running("u1") == {"c1"} and runs.running("u2") == set()
    first.finish()
    assert runs.running("u1") == set() and runs.start("c1", "u1") is not None  # finished: a new question may start
    runs.drop("c1", "u2")  # another person cannot stop it
    assert runs.get("c1", "u1") is not None
    runs.drop("c1", "u1")
    assert runs.get("c1", "u1") is None

