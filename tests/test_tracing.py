"""Langfuse tracing of chat answers (to-do 23), offline: spans are kept in memory, scores are recorded, nothing is
sent. Checks what leaves the app (masked text, the person as an id, the chat as the session), that test answers and
tracing-off answers are not traced, the thumbs up/down route, and the Langfuse settings."""

from __future__ import annotations

import json
from typing import Any

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from rag.api.agent import ToolCall
from rag.api.tracing import NOT_SENT, SCORE_NAME, Tracer, TraceSettings, _connect, clean
from test_api import POLICY, Scripted, as_user, calls, events, says, upload

CARD = "4111 1111 1111 1111"  # a test card number (passes the card check)
FAKE_KEY = "AKIA" + "ABCDEFGHIJKLMNOP"
ON = TraceSettings(enabled=True, base_url="http://127.0.0.1:9", public_key="pk-lf-test", secret_key="sk-lf-test")


def memory_tracer(ctx: Any, conf: TraceSettings = ON) -> tuple[InMemorySpanExporter, list[dict[str, Any]]]:
    """Point the app's tracer at an in-memory Langfuse: spans kept here, scores recorded, no network."""
    exporter, scores = InMemorySpanExporter(), []

    def build(c: TraceSettings) -> Any:
        client = _connect(c, span_exporter=exporter)
        client.create_score = lambda **kw: scores.append(kw)  # type: ignore[method-assign]
        return client

    ctx.tracer.close()
    ctx.tracer = Tracer(build=build)
    ctx.tracer.configure(conf)
    return exporter, scores


def sent(ctx: Any, exporter: InMemorySpanExporter) -> list[dict[str, Any]]:
    ctx.tracer._client.flush()
    return [dict(s.attributes or {}) for s in exporter.get_finished_spans()]


def test_clean_masks_secrets_and_id_numbers_in_any_shape_and_can_send_no_text() -> None:
    from langchain_core.messages import HumanMessage

    data = {"q": f"card {CARD} key {FAKE_KEY}", "n": 3, "msgs": [HumanMessage(f"pay with {CARD}")], "ok": True}
    out = json.dumps(clean(data, send_text=True))
    assert CARD not in out and FAKE_KEY not in out and "1111" in out and "[REDACTED]" in out
    assert '"n": 3' in out and '"ok": true' in out
    assert "pay with" in out, "a LangChain message is sent as its fields, masked, never as the raw object"
    shape = clean(data, send_text=False)
    assert shape["q"] == NOT_SENT and shape["n"] == 3 and NOT_SENT in json.dumps(shape["msgs"])


def test_a_chat_answer_is_traced_with_masked_text_the_person_as_an_id_and_the_chat_as_the_session(stack: Any) -> None:
    _, ctx = stack
    exporter, scores = memory_tracer(ctx)
    ctx.agent.llm = Scripted([calls(ToolCall("t1", "search_docs", {"query": "refund window"})),
                              says("Physical goods can be returned within 45 days [1].")])
    upload(as_user(stack, "admin"), ctx, "refunds.md", POLICY, "company")
    alice = as_user(stack, "alice")
    evs = events(alice.post("/api/chat", json={"message": f"Refund window? My card is {CARD}, key {FAKE_KEY}"}))
    conv = evs[0]["id"]
    saved = next(e for e in evs if e["type"] == "saved")
    spans = sent(ctx, exporter)
    everything = json.dumps(spans)
    alice_id = ctx.db.user_by_email("alice@x.test")[0].id
    assert spans, "the answer was traced"
    assert CARD not in everything and FAKE_KEY not in everything, "nothing unmasked leaves the app"
    assert "Refund window?" in everything, "the question's words are sent (send text is on)"
    assert "alice@x.test" not in everything and "Alice" not in everything, "the person is sent as an id only"
    assert any(s.get("user.id") == alice_id and s.get("session.id") == conv for s in spans)
    assert sum(s.get("langfuse.observation.type") == "generation" for s in spans) == 2, "both model calls"
    trace_ids = {f"{s.context.trace_id:032x}" for s in exporter.get_finished_spans()}
    reply = ctx.db.messages(conv)[-1]
    assert reply["id"] == saved["id"] and reply["trace_id"]

    # thumbs down, then up: saved with the answer, one score on its trace (the same score id, so it is replaced)
    r = alice.post(f"/api/conversations/{conv}/messages/{saved['id']}/rating", json={"good": False})
    assert r.json() == {"rating": "bad", "sent_to_langfuse": True}
    alice.post(f"/api/conversations/{conv}/messages/{saved['id']}/rating", json={"good": True})
    assert [(s["name"], s["value"]) for s in scores] == [(SCORE_NAME, 0), (SCORE_NAME, 1)]
    assert {s["trace_id"] for s in scores} == {reply["trace_id"]} and len({s["score_id"] for s in scores}) == 1
    assert trace_ids == {reply["trace_id"]}, "the graph and its citation check land on the answer's one trace"
    assert ctx.db.messages(conv)[-1]["rating"] == "good"
    r = alice.post(f"/api/conversations/{conv}/messages/{saved['id']}/rating", json={"good": None})
    assert r.json() == {"rating": None, "sent_to_langfuse": False} and len(scores) == 2


def test_with_send_text_off_only_the_shape_of_the_answer_leaves(stack: Any) -> None:
    _, ctx = stack
    exporter, _ = memory_tracer(ctx, TraceSettings(**{**ON.__dict__, "send_text": False}))
    ctx.agent.llm = Scripted([says("Hello there, nothing to look up.")])
    alice = as_user(stack, "alice")
    events(alice.post("/api/chat", json={"message": "Tell me about the refund policy please"}))
    everything = json.dumps(sent(ctx, exporter))
    assert "refund policy" not in everything and "Hello there" not in everything and NOT_SENT in everything


def test_off_means_no_trace_and_a_rating_is_still_saved_and_another_persons_chat_cannot_be_rated(stack: Any) -> None:
    _, ctx = stack
    assert not ctx.tracer.on, "off unless an admin turns it on"
    ctx.agent.llm = Scripted([says("Nothing to look up here.")])
    alice = as_user(stack, "alice")
    evs = events(alice.post("/api/chat", json={"message": "Hello, how does this workspace work?"}))
    conv, mid = evs[0]["id"], next(e for e in evs if e["type"] == "saved")["id"]
    assert "trace_id" not in ctx.db.messages(conv)[-1]
    r = alice.post(f"/api/conversations/{conv}/messages/{mid}/rating", json={"good": True})
    assert r.json() == {"rating": "good", "sent_to_langfuse": False}
    bob = as_user(stack, "bob")
    assert bob.post(f"/api/conversations/{conv}/messages/{mid}/rating", json={"good": False}).status_code == 404
    assert alice.post(f"/api/conversations/{conv}/messages/{mid - 1}/rating",
                      json={"good": False}).status_code == 404, "only answers are rated, not questions"


def test_langfuse_settings_are_admin_only_checked_and_switch_the_tracer(stack: Any, monkeypatch: Any) -> None:
    _, ctx = stack
    built: list[TraceSettings] = []
    monkeypatch.setattr(ctx.tracer, "_build", lambda conf: built.append(conf) or object())
    admin, alice = as_user(stack, "admin"), as_user(stack, "alice")
    swapped = admin.put("/api/settings/workspace", json={"values": {"langfuse_public_key": "sk-lf-oops"}})
    assert swapped.status_code == 400 and "pk-lf-" in swapped.text
    bad_url = admin.put("/api/settings/workspace", json={"values": {"langfuse_base_url": "us.cloud.langfuse.com"}})
    assert bad_url.status_code == 400
    r = admin.put("/api/settings/workspace", json={"values": {
        "langfuse_enabled": True, "langfuse_base_url": "https://us.cloud.langfuse.com",
        "langfuse_public_key": "pk-lf-abc", "langfuse_secret_key": "sk-lf-xyz"}})
    assert r.status_code == 200, r.text
    assert ctx.tracer.on and built[-1].public_key == "pk-lf-abc" and built[-1].send_text
    shown = {i["key"]: i for i in r.json()["settings"]["workspace"]}
    assert shown["langfuse_secret_key"]["set"] and "sk-lf-xyz" not in r.text, "the secret is never sent back"
    assert alice.put("/api/settings/workspace", json={"values": {"langfuse_enabled": False}}).status_code == 400
    assert alice.post("/api/settings/reveal", json={"scope": "workspace", "key": "langfuse_secret_key"}).status_code \
        == 400, "a member never sees a workspace key"
    assert alice.post("/api/settings/langfuse/check").status_code == 403
    admin.put("/api/settings/workspace", json={"values": {"langfuse_enabled": False}})
    assert not ctx.tracer.on, "turning it off stops tracing at once"
