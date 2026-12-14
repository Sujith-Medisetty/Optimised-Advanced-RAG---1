"""Failure drills (to-do 20): break one thing on purpose and check that the app recovers cleanly, with a plain message
and nothing lost or half-done. No keys: hashing embeddings, a scripted model, a test collection on the local Qdrant.

Covered elsewhere: the reranker or the embedder down during a search (test_hardening), a rate-limited upload and its
retry (test_retry), a model that fails mid-chat (test_api), a test run left running by a restart (test_eval_fixes)."""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from qdrant_client.http.exceptions import ResponseHandlingException

from rag.api.models import explain_error
from rag.api.server import INTERRUPTED, create_app, tools_for
from test_api import POLICY, Scripted, as_user, events, login, says, upload


def refused() -> Exception:
    """What the Qdrant client raises when its server is down."""
    return ResponseHandlingException(httpx.ConnectError("[Errno 61] Connection refused"))


def restart(stack: Any) -> TestClient:
    """A second app over the same data folder and search index: the app as it comes back after a restart."""
    _, ctx = stack
    return TestClient(create_app(ctx.settings, rag=ctx.rag, llm=None))


def alice_id(ctx: Any) -> str:
    return str(ctx.db.user_by_email("alice@x.test")[0].id)


# ------------------------------------------------------------------------- the search database goes down
def test_the_search_database_going_down_mid_upload_fails_the_file_plainly_and_a_retry_finishes_it(
        stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _, ctx = stack
    index = ctx.rag.writer.index
    real = index.upsert

    def half_then_down(records: Any) -> None:
        records = list(records)
        real(records[: len(records) // 2])  # some passages reached the database before it went down
        raise refused()

    monkeypatch.setattr(index, "upsert", half_then_down)
    alice = as_user(stack, "alice")
    body = POLICY + "\n\n" + "\n\n".join(f"Section {i}: shipping rule {i} applies to region {i}." for i in range(40))
    r = alice.post("/api/documents", files={"file": ("policy.md", body.encode())}, data={"space": "personal"})
    ctx.uploads.wait_idle()
    rec = ctx.db.upload(r.json()["document"]["id"])
    assert rec["status"] == "failed"
    assert rec["note"].startswith("The search database could not be reached")  # plain words, no class names
    assert "ResponseHandlingException" not in rec["note"]
    assert not alice.get("/api/search?q=refund window physical goods").json()["results"]  # nothing half-saved shows

    monkeypatch.setattr(index, "upsert", real)  # the database is back
    assert alice.post(f"/api/documents/{rec['id']}/retry").status_code == 202
    ctx.uploads.wait_idle()
    done = ctx.db.upload(rec["id"])
    assert done["status"] == "ready"
    hits = alice.get("/api/search?q=refund window physical goods").json()["results"]
    assert hits and "45 days" in hits[0]["text"]
    doc_id = next(iter(ctx.rag.manifest.doc_ids()))
    stored = {c.chunk_id for c in ctx.rag.manifest.chunks(doc_id)}
    assert index.chunk_ids(doc_id) == stored and done["chunks"] == len(stored)  # no strays, none missing


def test_the_search_database_down_during_a_chat_is_said_plainly_and_not_read_as_no_results(
        stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _, ctx = stack
    alice = as_user(stack, "alice")
    upload(alice, ctx, "refunds.md", POLICY)

    def down(*a: Any, **k: Any) -> Any:
        raise refused()

    monkeypatch.setattr(ctx.rag.searcher, "search", down)
    r = alice.get("/api/search?q=refund window")
    assert r.status_code == 503 and "search database could not be reached" in r.json()["detail"]
    found = tools_for(ctx, ctx.db.user_by_email("alice@x.test")[0]).search_docs("refund window")
    assert found["error"].startswith("The search database could not be reached")  # the model is told it is down
    assert "results" not in found  # not an empty list, which reads as "the documents do not say"


# ---------------------------------------------------------------------------------- the app restarts
def test_files_waiting_or_being_read_when_the_app_stopped_are_finished_after_it_starts(
        stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _, ctx = stack
    alice = as_user(stack, "alice")
    monkeypatch.setattr(ctx.uploads._queue, "put", lambda item: None)  # the app stops before the worker gets to them
    ids = []
    for name in ("one.md", "two.md"):
        r = alice.post("/api/documents", files={"file": (name, POLICY.replace("45", name[:3]).encode())},
                       data={"space": "personal"})
        ids.append(r.json()["document"]["id"])
    ctx.db.set_upload(ids[1], "indexing", "Embedding 3 of 9 passages")  # this one was halfway
    monkeypatch.undo()
    with restart(stack) as again:
        again.app.state.ctx.uploads.wait_idle()
        db = again.app.state.ctx.db
        assert [db.upload(i)["status"] for i in ids] == ["ready", "ready"]
        assert not [r for r in db.runs(50) if r["status"] in ("queued", "running")]  # no run is left hanging


def test_an_answer_cut_off_by_a_restart_says_so_when_the_chat_is_reopened(stack: Any) -> None:
    _, ctx = stack
    alice = as_user(stack, "alice")
    ctx.agent.llm = Scripted([says("Hello [none]")])
    first = events(alice.post("/api/chat", json={"message": "hello"}))
    cid = first[0]["id"]
    ctx.db.add_message(cid, "user", {"text": "what is the refund window?", "attachments": []})  # its answer never came
    before = ctx.db.conversation(cid, alice_id(ctx))["updated"]
    with restart(stack) as again:
        back = login(again.app, "alice@x.test", "alice-pass-1")
        msgs = back.get(f"/api/conversations/{cid}").json()["messages"]
        assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
        assert msgs[-1]["error"] == INTERRUPTED and msgs[-1]["text"] == ""
        actx = again.app.state.ctx
        assert actx.db.conversation(cid, alice_id(actx))["updated"] == before  # it keeps its place in the list
        actx.agent.cfg.auto_title = False
        actx.agent.llm = Scripted([says("Within 45 days.")])
        evs = events(back.post("/api/chat", json={"message": "and now?", "conversation_id": cid}))
        assert next(e for e in evs if e["type"] == "final")["text"].startswith("Within 45 days")
    assert ctx.db.close_unanswered(INTERRUPTED) == 0  # a second start changes nothing


def test_an_answer_that_crashes_halfway_leaves_a_reason_in_the_chat(
        stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _, ctx = stack
    alice = as_user(stack, "alice")

    def broken(*a: Any, **k: Any) -> Any:
        yield {"type": "delta", "text": "Physical goods"}
        raise RuntimeError("worker died")

    monkeypatch.setattr(ctx.agent, "run", broken)
    evs = events(alice.post("/api/chat", json={"message": "refund window?"}))
    assert any(e["type"] == "error" for e in evs)
    msgs = alice.get(f"/api/conversations/{evs[0]['id']}").json()["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"] and "Ask again" in msgs[-1]["error"]


# ----------------------------------------------------------------------------- the model provider fails
@pytest.mark.parametrize(("exc", "says_"), [
    (httpx.ReadTimeout("read timed out"), "took too long"),
    (httpx.ConnectError("refused"), "Could not reach the model provider"),
    (type("RateLimitError", (Exception,), {"status_code": 429})(), "rate limited"),
    (type("InternalServerError", (Exception,), {"status_code": 529})(), "busy or having problems"),
    (type("APIStatusError", (Exception,), {"status_code": 503})(), "busy or having problems"),
])
def test_model_provider_failures_get_a_plain_message(exc: Exception, says_: str) -> None:
    assert says_ in explain_error(exc, "api.anthropic.com")


def test_the_admin_can_still_sign_in_while_the_search_database_is_down(
        stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _, ctx = stack
    monkeypatch.setattr(ctx.rag.searcher, "search", lambda *a, **k: (_ for _ in ()).throw(refused()))
    admin = as_user(stack, "admin")  # signing in, files and people need no search database
    assert admin.get("/api/documents").status_code == 200 and admin.get("/api/users").status_code == 200
