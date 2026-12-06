"""A file that failed (for example Voyage's rate limit) can be retried without uploading it again, and the chat says
what is not ready or failed instead of answering as if every file were searchable."""

from __future__ import annotations

from typing import Any

import pytest

from rag.interfaces import EmbeddingError
from test_api import POLICY, Scripted, as_user, events, says, upload

LIMIT = "Voyage is limiting your account (3 requests and 10K tokens a minute). Add a payment method."


@pytest.fixture
def flaky(stack: Any, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Embedding fails until `state["ok"]` is set, like an account that is over its rate limit."""
    _, ctx = stack
    emb = ctx.rag.writer.embedder
    real = emb.embed_documents
    state: dict[str, Any] = {"ok": False, "calls": 0}

    def maybe(texts: Any) -> Any:
        state["calls"] += 1
        if not state["ok"]:
            raise EmbeddingError(LIMIT)
        return real(texts)

    monkeypatch.setattr(emb, "embed_documents", maybe)
    return state


def failed_upload(c: Any, ctx: Any, name: str = "plan.md", space: str = "personal") -> dict[str, Any]:
    r = c.post("/api/documents", files={"file": (name, POLICY.encode())}, data={"space": space})
    assert r.status_code == 202, r.text
    ctx.uploads.wait_idle()
    return ctx.db.upload(r.json()["document"]["id"])  # type: ignore[no-any-return]


def test_a_rate_limited_file_fails_with_a_plain_reason_and_can_be_retried(stack: Any, flaky: dict[str, Any]) -> None:
    _, ctx = stack
    alice = as_user(stack, "alice")
    rec = failed_upload(alice, ctx)
    assert rec["status"] == "failed" and rec["note"].startswith("Voyage is limiting your account")  # no class names
    assert "EmbeddingError" not in rec["note"]

    flaky["ok"] = True  # the limit lifted (or a payment method was added)
    r = alice.post(f"/api/documents/{rec['id']}/retry")
    assert r.status_code == 202 and r.json()["document"]["status"] in ("queued", "indexing", "ready")
    ctx.uploads.wait_idle()
    done = ctx.db.upload(rec["id"])
    assert done["status"] == "ready" and done["chunks"] > 0  # processed from the stored file: nothing was uploaded again
    assert alice.post(f"/api/documents/{rec['id']}/retry").status_code == 409  # only failed files can be retried
    assert alice.get("/api/search?q=refund window physical goods").json()["results"]


def test_retry_is_limited_to_files_the_person_may_change(stack: Any, flaky: dict[str, Any]) -> None:
    _, ctx = stack
    alice, bob, admin = as_user(stack, "alice"), as_user(stack, "bob"), as_user(stack, "admin")
    mine = failed_upload(alice, ctx)
    shared = failed_upload(admin, ctx, "shared.md", "company")
    assert bob.post(f"/api/documents/{mine['id']}/retry").status_code == 404  # not even visible to Bob
    assert bob.post(f"/api/documents/{shared['id']}/retry").status_code == 403  # visible, but only admins change it
    assert admin.post(f"/api/documents/{mine['id']}/retry").status_code == 404  # personal files stay personal

    flaky["ok"] = True
    assert alice.post("/api/documents/retry-failed").json() == {"started": 1}  # only her own
    ctx.uploads.wait_idle()
    assert ctx.db.upload(mine["id"])["status"] == "ready" and ctx.db.upload(shared["id"])["status"] == "failed"
    assert admin.post("/api/documents/retry-failed").json() == {"started": 1}
    ctx.uploads.wait_idle()
    assert ctx.db.upload(shared["id"])["status"] == "ready"


def test_chat_says_which_files_are_not_ready_and_which_failed(stack: Any, flaky: dict[str, Any]) -> None:
    _, ctx = stack
    alice, admin = as_user(stack, "alice"), as_user(stack, "admin")
    broken = failed_upload(alice, ctx, "budget.md")
    flaky["ok"] = True
    ready = upload(admin, ctx, "refunds.md", POLICY, "company")
    ctx.db.set_upload(ready["id"], "indexing")  # shared file someone is still adding: Alice does not wait for it
    model = Scripted([says("Here is what I found.")])
    ctx.agent.llm = model

    evs = events(alice.post("/api/chat", json={"message": "what is the refund window?"}))
    processing = [e for e in evs if e["type"] == "processing" and not e["waiting"]]
    assert processing and processing[-1]["files"][0]["filename"] == "refunds.md"
    failed = next(e for e in evs if e["type"] == "failed_files")
    assert failed["files"][0]["id"] == broken["id"] and failed["files"][0]["can_retry"] is True
    sent = " ".join(str(m["content"]) for m in model.seen[0])
    assert "NOT searchable yet: refunds.md" in sent and "NOT searchable: budget.md" in sent
    assert next(e for e in evs if e["type"] == "final")["text"] == "Here is what I found."  # it still answers


def test_chat_waits_for_the_persons_own_files_that_are_still_being_read(stack: Any) -> None:
    import threading
    import time

    _, ctx = stack
    alice = as_user(stack, "alice")
    rec = upload(alice, ctx, "notes.md", POLICY)
    ctx.db.set_upload(rec["id"], "indexing")
    threading.Timer(1.0, lambda: ctx.db.set_upload(rec["id"], "ready", "", 3)).start()
    ctx.agent.llm = Scripted([says("done")])
    began = time.monotonic()
    evs = events(alice.post("/api/chat", json={"message": "hello"}))
    assert any(e["type"] == "processing" and e["waiting"] for e in evs)  # it said it was waiting
    assert 0.8 < time.monotonic() - began < 15  # and waited for the file, but not forever
    assert not [e for e in evs if e["type"] == "processing" and not e["waiting"]]  # nothing left unready
