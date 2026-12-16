"""The web API: login and sessions, permissions, uploads, streamed chat with citations, and failure handling.
Everything runs offline: the language model is a scripted fake."""

from __future__ import annotations

import io
import json
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel, generate_from_stream
from langchain_core.messages import AIMessageChunk, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult

from rag.api import auth
from rag.api.agent import LIMIT_NUDGE, Agent, AgentConfig, Refs, ToolCall, annotate, tool_specs
from rag.api.models import LLMError
from rag.api.server import upload_json

H = {"X-Requested-With": "rag-ui"}
POLICY = ("# Refund policy\n\nPhysical goods can be returned within 45 days of delivery for a full refund. "
          "Digital goods are refundable within 14 days.\n")
SALARY = "# Salary bands\n\nSenior engineers earn between 70,000 and 92,000 EUR.\n"


@dataclass
class LLMTurn:
    text: str
    tool_calls: list[ToolCall]
    usage: dict[str, int]
    content: Any = None
    meta: dict[str, Any] | None = None  # the reply's response_metadata, such as {"finish_reason": "length"}


def as_plain(m: BaseMessage) -> dict[str, Any] | None:
    """The shape the tests read: what the model was sent, without the system prompt."""
    if isinstance(m, SystemMessage):
        return None
    if isinstance(m, HumanMessage):
        return {"role": "user", "content": m.content}
    if isinstance(m, ToolMessage):
        return {"role": "user", "content": [{"type": "tool_result", "tool_use_id": m.tool_call_id,
                                             "content": m.content}]}
    return {"role": "assistant", "content": m.content or [{"type": "tool_use", "name": c["name"]}
                                                          for c in getattr(m, "tool_calls", [])]}


class Scripted(BaseChatModel):
    """A fake chat model: each call returns the next scripted step (a function of what the model was sent)."""

    steps: list[Any]
    seen: list[list[dict[str, Any]]] = []
    model: str = "fake-model"

    def __init__(self, steps: list[Callable[[list[dict[str, Any]], bool], LLMTurn | Exception]]) -> None:
        super().__init__(steps=list(steps), seen=[])  # type: ignore[call-arg]

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any) -> ChatResult:
        return generate_from_stream(self._stream(messages, stop, run_manager, **kw))

    def _stream(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None,
                **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        plain = [x for x in map(as_plain, messages) if x is not None]
        self.seen.append(json.loads(json.dumps(plain)))
        allow = not (plain and plain[-1]["content"] == LIMIT_NUDGE)
        out = self.steps.pop(0)(plain, allow)
        if isinstance(out, Exception):
            raise out
        half = len(out.text) // 2
        for piece in (out.text[:half], out.text[half:]):
            if piece:
                yield ChatGenerationChunk(message=AIMessageChunk(content=piece))
        u = out.usage
        read, write = u.get("cache_read_tokens", 0), u.get("cache_write_tokens", 0)
        meta = {"input_tokens": u["input_tokens"] + read + write, "output_tokens": u["output_tokens"],
                "total_tokens": 0, "input_token_details": {"cache_read": read, "cache_creation": write}}
        yield ChatGenerationChunk(message=AIMessageChunk(
            content="", usage_metadata=meta, response_metadata=out.meta or {},  # type: ignore[arg-type]
            tool_call_chunks=[{"name": c.name, "args": json.dumps(c.input), "id": c.id, "index": i,
                               "type": "tool_call_chunk"} for i, c in enumerate(out.tool_calls)]))


def calls(*tc: ToolCall) -> Callable[[list[dict[str, Any]], bool], LLMTurn]:
    return lambda m, a: LLMTurn("", list(tc), {"input_tokens": 100, "output_tokens": 20})


def says(text: str) -> Callable[[list[dict[str, Any]], bool], LLMTurn]:
    return lambda m, a: LLMTurn(text, [], {"input_tokens": 150, "output_tokens": 30, "cache_read_tokens": 90})


def events(resp: Any) -> list[dict[str, Any]]:
    return [json.loads(b[6:]) for b in resp.text.split("\n\n") if b.startswith("data: ")]


def login(api: Any, email: str, password: str) -> TestClient:
    c = TestClient(api, headers=H)
    r = c.post("/api/auth/login", json={"email": email, "password": password})
    assert r.status_code == 200, r.text
    return c


def as_user(stack: tuple[Any, Any], who: str) -> TestClient:
    pw = {"admin": "admin-pass-1", "alice": "alice-pass-1", "bob": "bob-pass-123"}[who]
    return login(stack[0].app, f"{who}@x.test", pw)


def upload(c: TestClient, ctx: Any, name: str, text: str, space: str = "personal") -> dict[str, Any]:
    """Adds a NEW file (a same-named file is never overwritten)."""
    r = c.post("/api/documents", files={"file": (name, io.BytesIO(text.encode()))}, data={"space": space})
    assert r.status_code == 202, r.text
    ctx.uploads.wait_idle()
    return upload_json(ctx.db.upload(r.json()["document"]["id"]))


def replace(c: TestClient, ctx: Any, doc_id: str, name: str, text: str) -> Any:
    """Explicitly replaces the content of an existing file."""
    r = c.post(f"/api/documents/{doc_id}/replace", files={"file": (name, io.BytesIO(text.encode()))})
    ctx.uploads.wait_idle()
    return r


# ------------------------------------------------------------------------------------------- auth
def test_login_sets_a_http_only_session_and_me_works(stack: Any) -> None:
    c = as_user(stack, "alice")
    me = c.get("/api/me").json()
    assert me["user"]["email"] == "alice@x.test"
    assert me["context_budget"] > 0, "the chat's context bar needs the person's context limit"
    cookie = c.cookies.jar._cookies["testserver.local"]["/"]["rag_session"]  # type: ignore[attr-defined]
    assert cookie.has_nonstandard_attr("HttpOnly")
    assert c.post("/api/auth/logout").status_code == 200
    assert c.get("/api/me").status_code == 401


def test_wrong_passwords_are_refused_and_rate_limited(stack: Any) -> None:
    c = TestClient(stack[0].app, headers=H)
    for _ in range(8):
        assert c.post("/api/auth/login", json={"email": "alice@x.test", "password": "nope"}).status_code == 401
    assert c.post("/api/auth/login", json={"email": "alice@x.test", "password": "alice-pass-1"}).status_code == 429
    assert c.post("/api/auth/login", json={"email": "ghost@x.test", "password": "x"}).status_code == 401  # no hint


def test_state_changing_requests_need_the_csrf_header(stack: Any) -> None:
    c = as_user(stack, "alice")
    bare = TestClient(stack[0].app)
    bare.cookies.update(c.cookies)
    assert bare.post("/api/conversations/x", json={}).status_code in (404, 405)
    r = bare.post("/api/chat", json={"message": "hi"})
    assert r.status_code == 403
    assert bare.post("/api/auth/login", json={"email": "a@b.c", "password": "x"}).status_code == 403


def test_everything_needs_a_session(stack: Any) -> None:
    anon = TestClient(stack[0].app, headers=H)
    for path in ("/api/me", "/api/documents", "/api/search?q=x", "/api/conversations", "/api/users"):
        assert anon.get(path).status_code == 401, path
    assert anon.get("/api/health").status_code == 200


def test_tokens_cannot_be_forged_or_reused_after_expiry() -> None:
    secret = b"s3cret"
    t = auth.make_token(secret, "u_1", 1, now=1000.0)
    assert auth.read_session(secret, t, now=1100.0) == ("u_1", 0)
    assert auth.read_session(secret, t, now=1000.0 + 3601) is None  # expired
    assert auth.read_session(b"other", t, now=1100.0) is None  # wrong secret
    body, sig = t.split(".")
    assert auth.read_session(secret, body + "x." + sig, now=1100.0) is None  # tampered
    assert auth.read_session(secret, None) is None and auth.read_session(secret, "garbage") is None


def test_only_admins_manage_users(stack: Any) -> None:
    alice, admin = as_user(stack, "alice"), as_user(stack, "admin")
    assert alice.get("/api/users").status_code == 403
    body = {"email": "new@x.test", "name": "New", "password": "long-enough-1", "role": "user"}
    assert alice.post("/api/users", json=body).status_code == 403
    assert admin.post("/api/users", json=body).status_code == 201
    assert admin.post("/api/users", json=body).status_code == 409
    assert admin.post("/api/users", json={**body, "email": "z@x.test", "password": "short"}).status_code == 422
    assert login(stack[0].app, "new@x.test", "long-enough-1")


# ---------------------------------------------------------------------------- uploads and access
def test_a_personal_upload_is_indexed_searchable_and_private(stack: Any) -> None:
    _, ctx = stack
    alice, bob = as_user(stack, "alice"), as_user(stack, "bob")
    doc = upload(alice, ctx, "notes.md", POLICY)
    assert doc["status"] == "ready" and doc["chunks"] >= 1 and doc["space"] == "personal"
    hit = alice.get("/api/search", params={"q": "refund within 45 days"}).json()
    assert hit["results"] and hit["results"][0]["citation"]["source_path"].startswith("personal/")  # no server path
    assert "/data/" not in json.dumps(hit)
    assert bob.get("/api/search", params={"q": "refund within 45 days"}).json()["results"] == []
    assert bob.get("/api/documents").json()["documents"] == []
    assert bob.get(f"/api/documents/{doc['id']}/file").status_code == 404
    assert bob.delete(f"/api/documents/{doc['id']}").status_code == 404
    assert alice.get(f"/api/documents/{doc['id']}/file").content.decode() == POLICY


def test_company_files_come_from_admins_and_every_member_can_read_them(stack: Any) -> None:
    _, ctx = stack
    alice, bob, admin = as_user(stack, "alice"), as_user(stack, "bob"), as_user(stack, "admin")
    r = alice.post("/api/documents", files={"file": ("x.md", io.BytesIO(b"# x\n\nhello there world\n"))},
                   data={"space": "company"})
    assert r.status_code == 403  # members add personal files only
    pub = upload(admin, ctx, "refunds.md", POLICY, "company")
    mine = upload(bob, ctx, "salaries.md", SALARY)  # personal: only Bob
    names = lambda c: {d["filename"] for d in c.get("/api/documents").json()["documents"]}  # noqa: E731
    assert names(alice) == {"refunds.md"} and names(bob) == {"refunds.md", "salaries.md"} and names(admin) == {"refunds.md"}
    q = {"q": "senior engineers salary"}
    assert all("salaries" not in r["citation"]["source_path"] for r in alice.get("/api/search", params=q).json()["results"])
    assert any("salaries" in r["citation"]["source_path"] for r in bob.get("/api/search", params=q).json()["results"])
    assert "groups" not in pub and "groups" not in as_user(stack, "alice").get("/api/me").json()["user"]
    assert alice.delete(f"/api/documents/{pub['id']}").status_code == 403  # only admins change company files
    assert admin.delete(f"/api/documents/{mine['id']}").status_code == 404  # nobody reads another person's file


def test_bad_uploads_are_refused_with_a_clear_reason(stack: Any) -> None:
    _, ctx = stack
    c = as_user(stack, "alice")

    def post(name: str, data: bytes) -> Any:
        return c.post("/api/documents", files={"file": (name, io.BytesIO(data))}, data={"space": "personal"})

    assert post("app.py", b"print(1)").status_code == 415 and "not accepted" in post("app.py", b"x").json()["detail"]
    assert post("movie.mp4", b"xx").status_code == 415
    assert post("empty.md", b"").status_code == 400
    assert post("big.md", b"a" * (1024 * 1024 + 10)).status_code == 413  # limit is 1 MB in this fixture
    r = post("../../evil.md", b"# Evil\n\ntext that is long enough to index properly\n")
    ctx.uploads.wait_idle()
    assert r.status_code == 202 and r.json()["document"]["filename"] == "evil.md"
    assert not (ctx.uploads.root.parent / "evil.md").exists()  # nothing written outside the uploads folder
    assert list((ctx.uploads.root / "personal").rglob("evil.md"))


def test_uploading_a_secret_never_makes_it_searchable(stack: Any) -> None:
    _, ctx = stack
    c = as_user(stack, "alice")
    key = "AKIA" + "ABCDEFGHIJKLMNOP"
    doc = upload(c, ctx, "deploy.md", f"# Deploy notes\n\nThe aws access key is {key} and the region is eu-west-1.\n")
    assert doc["status"] == "ready" and "redacted" in doc["note"]
    assert key not in json.dumps(c.get("/api/search", params={"q": "aws access key"}).json())


def test_a_file_with_the_same_name_is_a_new_file_never_an_overwrite(stack: Any) -> None:
    _, ctx = stack
    c = as_user(stack, "alice")
    first = upload(c, ctx, "orders.md", POLICY)
    second = upload(c, ctx, "orders.md", POLICY.replace("45 days", "30 days"))
    assert second["id"] != first["id"] and len(c.get("/api/documents").json()["documents"]) == 2
    texts = json.dumps(c.get("/api/search", params={"q": "returned within days of delivery"}).json())
    assert "30 days" in texts and "45 days" in texts  # both survive: names are not identities
    assert len(list(ctx.uploads.root.rglob("orders.md"))) == 2  # each lives in its own folder


def test_replace_changes_the_chosen_file_in_place_and_deleting_removes_it(stack: Any) -> None:
    _, ctx = stack
    c = as_user(stack, "alice")
    first = upload(c, ctx, "policy.md", POLICY)
    other = upload(c, ctx, "policy.md", POLICY)  # a look-alike that must stay untouched
    r = replace(c, ctx, first["id"], "whatever-name.md", POLICY.replace("45 days", "30 days"))
    assert r.status_code == 202 and r.json()["document"]["id"] == first["id"]
    docs = {d["id"]: d for d in c.get("/api/documents").json()["documents"]}
    assert len(docs) == 2 and docs[first["id"]]["filename"] == "policy.md" and docs[first["id"]]["status"] == "ready"
    assert c.get(f"/api/documents/{first['id']}/file").content.decode() == POLICY.replace("45 days", "30 days")
    assert c.get(f"/api/documents/{other['id']}/file").content.decode() == POLICY
    assert c.delete(f"/api/documents/{first['id']}").status_code == 200
    assert c.delete(f"/api/documents/{other['id']}").status_code == 200
    assert c.get("/api/search", params={"q": "returned within days of delivery"}).json()["results"] == []
    assert not list(ctx.uploads.root.rglob("policy.md"))


def test_replace_is_refused_for_the_wrong_type_the_wrong_person_or_a_member_on_company_files(stack: Any) -> None:
    _, ctx = stack
    admin, alice, bob = as_user(stack, "admin"), as_user(stack, "alice"), as_user(stack, "bob")
    mine = upload(alice, ctx, "t.csv", "a,b\n1,2\n")
    company = upload(admin, ctx, "refunds.md", POLICY, "company")
    bad = replace(alice, ctx, mine["id"], "t.md", "# not a table\n\nwords words words\n")
    assert bad.status_code == 400 and "Add it as a new file" in bad.json()["detail"]
    assert replace(bob, ctx, mine["id"], "t.csv", "a,b\n9,9\n").status_code == 404  # not his file
    assert replace(alice, ctx, company["id"], "refunds.md", "# x\n\nwords words words\n").status_code == 403
    assert replace(admin, ctx, company["id"], "refunds.md", "# x\n\nwords words words\n").status_code == 202


def test_tables_can_be_uploaded_and_joined_through_the_agent_tools(stack: Any) -> None:
    _, ctx = stack
    c = as_user(stack, "alice")
    o = upload(c, ctx, "orders.csv", "order_id,customer_id,amount\n1,10,5\n2,11,7\n3,10,9\n")
    cu = upload(c, ctx, "customers.csv", "customer_id,name\n10,Ann\n11,Bob\n")
    rel = lambda rec: Path(ctx.db.upload(rec["id"])["stored_path"]).relative_to(ctx.uploads.root).as_posix()  # noqa: E731
    from rag.api.server import tools_for

    alice = ctx.db.user_by_email("alice@x.test")[0]
    r = tools_for(ctx, alice).query_tables(
        [rel(o), rel(cu)],
        "SELECT c.name, sum(o.amount) AS total FROM orders o JOIN customers c USING (customer_id) "
        "GROUP BY 1 ORDER BY 1")
    assert r["rows"] == [["Ann", 14], ["Bob", 7]]


# --------------------------------------------------------------------------------------------- chat
def test_chat_streams_tool_steps_text_and_numbered_sources(stack: Any) -> None:
    _, ctx = stack
    fake = Scripted([calls(ToolCall("t1", "search_docs", {"query": "refund window for physical goods"})),
                     says("Physical goods can be returned within 45 days of delivery [1].")])
    ctx.agent.llm = fake
    admin = as_user(stack, "admin")
    upload(admin, ctx, "refunds.md", POLICY, "company")
    alice = as_user(stack, "alice")
    r = alice.post("/api/chat", json={"message": "What is the refund window?"})
    evs = events(r)
    kinds = [e["type"] for e in evs]
    assert kinds[0] == "conversation" and kinds[-1] == "done"
    assert kinds.index("tool") < kinds.index("tool_result") < kinds.index("delta") < kinds.index("final")
    final = next(e for e in evs if e["type"] == "final")
    assert final["sources"][0]["n"] == 1 and re.fullmatch(r"company/f_\w+/refunds\.md", final["sources"][0]["path"])
    assert "45 days" in final["sources"][0]["snippet"] and final["mode"] == "answer"
    assert final["usage"]["tool_calls"] == 1 and final["usage"]["input_tokens"] == 250
    assert final["usage"]["cache_read_tokens"] == 90 and final["usage"]["model"] == "fake-model"
    # the turn is laid out step by step: model call 1 (asks for the tool), the tool, model call 2 (answers)
    u = final["usage"]
    assert [(t["kind"], t.get("n") or t.get("name")) for t in u["timeline"]] == [("model", 1), ("tool", "search_docs"), ("model", 2)]
    first, tool, last = u["timeline"]
    assert first["action"] == "tools" and first["tools"] == ["search_docs"] and last["action"] == "answer"
    assert (first["input_tokens"], first["output_tokens"]) == (100, 20) and last["cache_read_tokens"] == 90
    assert tool["ok"] is True and tool["ms"] == next(e for e in evs if e["type"] == "tool_result")["ms"]
    assert tool["args"] == '{"query": "refund window for physical goods"}' and len(tool["key"]) == 12
    assert u["model_calls"] == 2 and u["model_ms"] == first["ms"] + last["ms"] and u["tool_ms"] == tool["ms"]
    assert u["total_ms"] >= u["model_ms"] + u["tool_ms"]  # the rest is our own overhead, never negative
    mc = [e for e in evs if e["type"] == "model_call"]  # also streamed live, before the answer is done
    assert [e["n"] for e in mc] == [1, 2] and kinds.index("model_call") < kinds.index("tool")
    # the model saw the refs and NO absolute server paths
    payload = json.loads(fake.seen[1][-1]["content"][0]["content"])
    assert payload["results"][0]["ref"] == 1 and str(ctx.uploads.root) not in json.dumps(payload)
    # saved and reloadable
    cid = evs[0]["id"]
    saved = alice.get(f"/api/conversations/{cid}").json()
    assert [m["role"] for m in saved["messages"]] == ["user", "assistant"]
    assert saved["messages"][1]["sources"][0]["path"] == final["sources"][0]["path"] and saved["messages"][1]["tools"][0]["ok"]
    assert saved["messages"][1]["usage"]["timeline"] == u["timeline"]  # reopening a chat shows the same breakdown
    assert as_user(stack, "bob").get(f"/api/conversations/{cid}").status_code == 404  # not someone else's chat


def test_the_agent_cannot_reach_documents_the_user_cannot_see(stack: Any) -> None:
    _, ctx = stack
    upload(as_user(stack, "bob"), ctx, "salaries.md", SALARY)  # Bob's private file
    fake = Scripted([calls(ToolCall("t1", "search_docs", {"query": "senior engineer salary"}),
                           ToolCall("t2", "read_section", {"path": "salaries.md", "section": "Salary bands"})),
                     says("I could not find that.")])
    ctx.agent.llm = fake
    alice = as_user(stack, "alice")
    evs = events(alice.post("/api/chat", json={"message": "What do senior engineers earn?"}))
    assert "70,000" not in json.dumps(fake.seen[1])  # nothing from the hidden document reached the model
    results = [e for e in evs if e["type"] == "tool_result"]
    assert results[1]["ok"] is False  # read_section refused exactly like an unknown document


def test_follow_up_questions_keep_the_history_and_show_their_own_numbering_from_one(stack: Any) -> None:
    _, ctx = stack
    admin = as_user(stack, "admin")
    upload(admin, ctx, "refunds.md", POLICY, "company")
    fake = Scripted([calls(ToolCall("t1", "search_docs", {"query": "refund physical goods"})), says("45 days [1]."),
                     calls(ToolCall("t2", "search_docs", {"query": "refund digital goods"})), says("14 days [2].")])
    ctx.agent.llm = fake
    alice = as_user(stack, "alice")
    cid = events(alice.post("/api/chat", json={"message": "Physical refunds?"}))[0]["id"]
    second = events(alice.post("/api/chat", json={"message": "And digital?", "conversation_id": cid}))
    assert fake.seen[2][0] == {"role": "user", "content": "Physical refunds?"}  # earlier turn is in the context
    assert fake.seen[2][1]["role"] == "assistant"
    final = next(e for e in second if e["type"] == "final")
    # while the model works, new sources get fresh numbers (so the earlier [1] cannot be confused with them); the answer
    # a person reads is then numbered from 1, and its own Sources panel matches
    assert [s["n"] for s in final["sources"]] == [1] and final["text"] == "14 days [1]."
    assert re.search(r'ref\\*": 2\b', json.dumps(fake.seen[3]))  # the model worked with number 2 for the new source


def test_the_agent_stops_calling_tools_after_the_limit_and_answers(stack: Any) -> None:
    _, ctx = stack
    ctx.agent.cfg.max_tool_calls = 2
    seen_allow: list[bool] = []

    def again(m: list[dict[str, Any]], allow: bool) -> LLMTurn:
        seen_allow.append(allow)
        return calls(ToolCall(f"t{len(seen_allow)}", "list_documents", {}))(m, allow) if allow else says("Best effort.")(m, allow)

    ctx.agent.llm = Scripted([again, again, again])
    alice = as_user(stack, "alice")
    evs = events(alice.post("/api/chat", json={"message": "list everything forever"}))
    assert seen_allow == [True, True, False]
    assert next(e for e in evs if e["type"] == "final")["usage"]["tool_calls"] == 2


def test_a_model_failure_is_reported_and_does_not_break_the_conversation(stack: Any) -> None:
    _, ctx = stack
    ctx.agent.llm = Scripted([lambda m, a: LLMError("The model is rate limited right now. Try again in a moment.")])
    alice = as_user(stack, "alice")
    evs = events(alice.post("/api/chat", json={"message": "hello"}))
    assert any(e["type"] == "error" and "rate limited" in e["message"] for e in evs) and evs[-1]["type"] == "done"
    cid = evs[0]["id"]
    ctx.agent.llm = Scripted([says("Hello! [none]")])
    again = events(alice.post("/api/chat", json={"message": "hello again", "conversation_id": cid}))
    assert next(e for e in again if e["type"] == "final")["sources"] == []  # an invented [none] cites nothing


def test_bad_tool_arguments_from_the_model_are_handled(stack: Any) -> None:
    _, ctx = stack
    ctx.agent.llm = Scripted([calls(ToolCall("t1", "search_docs", {"nonsense": 1}),
                                    ToolCall("t2", "delete_everything", {})), says("Sorry.")])
    alice = as_user(stack, "alice")
    evs = events(alice.post("/api/chat", json={"message": "x"}))
    res = [e for e in evs if e["type"] == "tool_result"]
    assert [r["ok"] for r in res] == [False, False] and evs[-1]["type"] == "done"


def test_without_a_language_model_chat_says_so_and_does_not_search_blindly(stack: Any) -> None:
    _, ctx = stack
    upload(as_user(stack, "admin"), ctx, "refunds.md", POLICY, "company")
    assert ctx.agent.llm is None
    alice = as_user(stack, "alice")
    for text in ("hi", "refund physical goods 45 days"):  # nothing is hardcoded: no model, no judgement, no search
        evs = events(alice.post("/api/chat", json={"message": text}))
        final = next(e for e in evs if e["type"] == "final")
        assert final["mode"] == "no_model" and "Settings" in final["text"] and final["sources"] == []
        assert not any(e["type"] in ("tool", "tool_result", "model_call") for e in evs)
        u = final["usage"]
        assert u["model_calls"] == 0 and u["input_tokens"] == 0 and u["timeline"] == [] and u["total_ms"] >= 0
    assert alice.get("/api/me").json()["llm"] is False


def test_invalid_chat_requests_are_rejected(stack: Any) -> None:
    alice = as_user(stack, "alice")
    assert alice.post("/api/chat", json={"message": ""}).status_code == 422
    assert alice.post("/api/chat", json={"message": "x" * 9000}).status_code == 422
    assert alice.post("/api/chat", json={"message": "x", "conversation_id": "c_nope"}).status_code == 404


def test_busy_server_says_so_instead_of_queueing_forever(stack: Any) -> None:
    _, ctx = stack
    held = [ctx.chat_slots.acquire() for _ in range(8)]
    try:
        assert as_user(stack, "alice").post("/api/chat", json={"message": "x"}).status_code == 429
    finally:
        for _ in held:
            ctx.chat_slots.release()


def test_conversations_can_be_renamed_listed_and_deleted(stack: Any) -> None:
    alice = as_user(stack, "alice")
    cid = events(alice.post("/api/chat", json={"message": "first question"}))[0]["id"]
    assert alice.get("/api/conversations").json()["conversations"][0]["title"] == "first question"
    alice.patch(f"/api/conversations/{cid}", json={"title": "Renamed"})
    assert alice.get(f"/api/conversations/{cid}").json()["conversation"]["title"] == "Renamed"
    assert alice.delete(f"/api/conversations/{cid}").status_code == 200
    assert alice.get(f"/api/conversations/{cid}").status_code == 404


def test_citation_viewer_returns_the_exact_lines_as_the_user(stack: Any) -> None:
    _, ctx = stack
    admin, bob = as_user(stack, "admin"), as_user(stack, "bob")
    pub = upload(admin, ctx, "refunds.md", POLICY, "company")
    private = upload(bob, ctx, "salaries.md", SALARY)
    where = lambda rec: Path(ctx.db.upload(rec["id"])["stored_path"]).relative_to(ctx.uploads.root).as_posix()  # noqa: E731
    alice = as_user(stack, "alice")
    got = alice.get("/api/source", params={"path": where(pub), "start": 3, "end": 3})
    assert got.status_code == 200 and "45 days" in got.json()["text"]
    passage = got.json()["passage"]
    assert "45 days" in passage and not passage.lstrip().startswith("3 "), "readable, without the line number"
    assert alice.get("/api/source", params={"path": where(private)}).status_code == 404  # not hers
    assert bob.get("/api/source", params={"path": where(private)}).status_code == 200


# ----------------------------------------------------------------------------------- agent pieces
def test_every_tool_has_a_valid_schema() -> None:
    from rag.api.agent import TOOL_NAMES

    specs = {s["name"]: s for s in tool_specs(TOOL_NAMES)}
    assert set(specs) == set(TOOL_NAMES)
    q = specs["query_tables"]["input_schema"]
    assert q["properties"]["files"] == {"type": "array", "items": {"type": "string"}} and q["required"] == ["files", "sql"]
    # the model does not choose how many passages (the adaptive cut does), nor filters no document has
    assert specs["search_docs"]["input_schema"] == {"type": "object", "required": ["query"], "properties": {
        "query": {"type": "string"}, "path_prefix": {"type": "string"}}}
    assert not {"glob_files", "grep_code", "read_code"} & set(specs)  # code search was removed
    assert all(s["description"] for s in specs.values())


def test_sources_are_numbered_once_per_distinct_citation() -> None:
    refs = Refs()
    cite = {"doc_title": "T", "source_path": "company/a.md", "section": "S", "page_start": None,
            "page_end": None, "start_line": 3, "end_line": 4}
    r1 = annotate("search_docs", {"results": [{"chunk_id": "c1", "citation": cite, "text": "alpha",
                                               "context_before": "x"}]}, refs)
    r2 = annotate("search_docs", {"results": [{"chunk_id": "c1", "citation": cite, "text": "alpha"}]}, refs)
    assert r1["results"][0]["ref"] == r2["results"][0]["ref"] == 1 and "context_before" not in r1["results"][0]
    f = annotate("read_file_range", {"path": "company/b.md", "start_line": 1, "end_line": 2, "text": "beta"}, refs)
    assert f["ref"] == 2 and refs.sources[2]["kind"] == "doc"
    assert annotate("search_docs", {"error": "boom"}, refs) == {"error": "boom"}


def test_the_agent_offers_no_code_tools(tmp_path: Path) -> None:
    names = Agent(None, AgentConfig())._names()
    assert "search_docs" in names and not {"glob_files", "grep_code", "read_code"} & set(names)


def test_slow_logins_do_not_leak_whether_an_email_exists(stack: Any) -> None:
    c = TestClient(stack[0].app, headers=H)
    t0 = time.perf_counter()
    c.post("/api/auth/login", json={"email": "ghost@x.test", "password": "x"})
    ghost = time.perf_counter() - t0
    t0 = time.perf_counter()
    c.post("/api/auth/login", json={"email": "alice@x.test", "password": "wrong-password"})
    real = time.perf_counter() - t0
    assert abs(ghost - real) < 0.25  # both do one password hash


def last_run(client: TestClient, name: str) -> dict[str, Any]:
    runs = client.get("/api/pipeline/runs").json()["runs"]
    return next(r for r in runs if r["filename"] == name)


def stage_map(run: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {s["key"]: s for s in run["stages"]}


def test_every_upload_gets_a_run_with_timed_stages_in_order(stack: Any) -> None:
    _, ctx = stack
    alice = as_user(stack, "alice")
    upload(alice, ctx, "notes.md", POLICY)
    run = last_run(alice, "notes.md")
    assert run["status"] == "success" and run["kind"] == "document" and run["space"] == "personal"
    assert [s["key"] for s in run["stages"]] == ["upload", "fingerprint", "parse", "redact", "chunk", "diff", "embed",
                                                 "index"]
    assert all(s["status"] == "ok" and s["ms"] is not None and s["ms"] >= 0 for s in run["stages"])
    st = stage_map(run)
    assert st["chunk"]["detail"]["chunks"] >= 1 and st["parse"]["detail"]["parser"]
    assert st["diff"]["detail"]["added"] == st["chunk"]["detail"]["chunks"] and st["diff"]["detail"]["kept"] == 0
    assert st["embed"]["detail"]["embedded"] == st["diff"]["detail"]["added"]
    assert run["summary"]["outcome"] == "indexed" and run["summary"]["chunks"] == st["chunk"]["detail"]["chunks"]


def test_replacing_a_file_with_an_edited_version_embeds_only_the_changed_chunks(stack: Any) -> None:
    _, ctx = stack
    alice = as_user(stack, "alice")
    body = "\n\n".join(f"## Topic {i}\n\n" + " ".join(f"fact{i}x{j}" for j in range(60)) for i in range(6))
    upload(alice, ctx, "big.md", "# Guide\n\n" + body + "\n")
    first = stage_map(last_run(alice, "big.md"))
    total = first["chunk"]["detail"]["chunks"]
    assert total >= 6
    edited = body.replace("fact3x10", "CHANGED")  # one word in one section
    doc = next(d for d in alice.get("/api/documents").json()["documents"] if d["filename"] == "big.md")
    assert replace(alice, ctx, doc["id"], "big.md", "# Guide\n\n" + edited + "\n").status_code == 202
    run = last_run(alice, "big.md")
    diff, emb = stage_map(run)["diff"]["detail"], stage_map(run)["embed"]["detail"]
    assert diff["added"] == 1 and diff["removed"] == 1 and diff["kept"] == total - 1
    assert emb["embedded"] == 1  # exactly one chunk was sent to the embedder
    assert run["summary"]["embedded"] == 1 and run["summary"]["kept"] == total - 1


def test_replacing_with_identical_content_skips_everything_after_the_fingerprint(stack: Any) -> None:
    _, ctx = stack
    alice = as_user(stack, "alice")
    doc = upload(alice, ctx, "same.md", POLICY)
    replace(alice, ctx, doc["id"], "same.md", POLICY)
    run = last_run(alice, "same.md")
    st = stage_map(run)
    assert run["status"] == "success" and run["summary"]["outcome"] == "unchanged"
    assert st["fingerprint"]["status"] in ("ok", "skipped") and st["embed"]["status"] == "skipped"
    assert st["embed"]["detail"]["reason"] and st["index"]["status"] == "skipped"
    assert run["summary"]["embedded"] == 0 and run["summary"]["added"] == 0


def test_a_table_run_has_its_own_stages_and_a_failed_run_stops_at_the_failing_step(stack: Any) -> None:
    _, ctx = stack
    alice = as_user(stack, "alice")
    upload(alice, ctx, "t.csv", "a,b\n1,2\n3,4\n")
    t = last_run(alice, "t.csv")
    assert t["kind"] == "table" and stage_map(t)["parse"]["label"] == "Profile the table" and t["status"] == "success"
    orig = ctx.rag.embedder.embed_documents
    ctx.rag.embedder.embed_documents = lambda texts: (_ for _ in ()).throw(RuntimeError("embedding service down"))  # type: ignore[method-assign]
    try:
        upload(alice, ctx, "boom.md", POLICY)
    finally:
        ctx.rag.embedder.embed_documents = orig  # type: ignore[method-assign]
    run = last_run(alice, "boom.md")
    st = stage_map(run)
    assert run["status"] == "failed" and st["chunk"]["status"] == "ok" and st["embed"]["status"] == "failed"
    assert "embedding service down" in st["embed"]["detail"]["error"] and st["index"]["status"] == "skipped"
    assert [d["status"] for d in alice.get("/api/documents").json()["documents"] if d["filename"] == "boom.md"] == ["failed"]


def test_runs_are_only_visible_to_people_who_can_see_the_file(stack: Any) -> None:
    _, ctx = stack
    admin, alice, bob = as_user(stack, "admin"), as_user(stack, "alice"), as_user(stack, "bob")
    upload(bob, ctx, "salaries.md", SALARY)
    upload(alice, ctx, "mine.md", POLICY)
    upload(admin, ctx, "shared.md", POLICY, "company")
    names = lambda c: {r["filename"] for r in c.get("/api/pipeline/runs").json()["runs"]}  # noqa: E731
    assert names(alice) == {"mine.md", "shared.md"} and names(bob) == {"salaries.md", "shared.md"}
    assert names(admin) == {"shared.md"}  # an admin does not see other people's personal files' runs


def test_runs_disappear_with_their_file_and_the_list_has_counts(stack: Any) -> None:
    _, ctx = stack
    alice = as_user(stack, "alice")
    doc = upload(alice, ctx, "gone.md", POLICY)
    body = alice.get("/api/pipeline/runs").json()
    assert body["counts"]["succeeded"] == 1 and body["counts"]["running"] == 0
    alice.delete(f"/api/documents/{doc['id']}")
    assert alice.get("/api/pipeline/runs").json()["runs"] == []


def test_overview_counts_what_the_user_can_ask_about(stack: Any, tmp_path: Path) -> None:
    _, ctx = stack
    admin, alice = as_user(stack, "admin"), as_user(stack, "alice")
    upload(admin, ctx, "refunds.md", POLICY, "company")
    upload(as_user(stack, "bob"), ctx, "salaries.md", SALARY)
    upload(alice, ctx, "t.csv", "a,b\n1,2\n")
    o = alice.get("/api/overview").json()
    assert (o["documents"], o["tables"], o["company"], o["personal"]) == (1, 1, 1, 1) and "repos" not in o


def test_blueprint_describes_documents_and_tables(stack: Any) -> None:
    lanes = as_user(stack, "alice").get("/api/pipeline/blueprint").json()["lanes"]
    assert [lane["kind"] for lane in lanes] == ["document", "table"]
    assert [s["key"] for s in lanes[0]["stages"]][-3:] == ["diff", "embed", "index"]


# ------------------------------------------------------------------------- chat attachments and replacing by chat
def attach_and_chat(c: TestClient, ctx: Any, name: str, text: str, message: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    att = upload(c, ctx, name, text)
    return att, events(c.post("/api/chat", json={"message": message, "attachments": [att["id"]]}))


def test_attached_files_are_announced_to_the_model_with_their_ids(stack: Any) -> None:
    _, ctx = stack
    alice = as_user(stack, "alice")
    ctx.agent.llm = fake = Scripted([says("Got it.")])
    att, evs = attach_and_chat(alice, ctx, "new.md", POLICY, "Summarise the attached file")
    note = fake.seen[0][-1]["content"]
    assert note.startswith("Summarise the attached file") and f"[Attached: new.md (id {att['id']})]" in note
    assert any(e["type"] == "attachments" and e["files"][0]["status"] == "ready" for e in evs)
    cid = evs[0]["id"]
    saved = alice.get(f"/api/conversations/{cid}").json()["messages"][0]
    assert saved["attachments"] == [{"id": att["id"], "filename": "new.md"}] and saved["text"] == "Summarise the attached file"


def test_chat_never_replaces_when_several_files_share_the_name_it_lists_them_to_ask(stack: Any) -> None:
    _, ctx = stack
    alice = as_user(stack, "alice")
    a, b = upload(alice, ctx, "orders.md", POLICY), upload(alice, ctx, "orders.md", POLICY.replace("45", "50"))
    att = upload(alice, ctx, "orders-new.md", POLICY.replace("45", "99"))
    ctx.agent.llm = Scripted([
        calls(ToolCall("t1", "find_uploaded_files", {"name_contains": "orders"})),
        says("Two files are named orders.md. Which one should I replace?")])
    evs = events(alice.post("/api/chat", json={"message": "replace the orders file with this", "attachments": [att["id"]]}))
    res = next(e for e in evs if e["type"] == "tool_result")
    assert res["ok"] and res["summary"] == "3 files found"
    assert {d["id"] for d in alice.get("/api/documents").json()["documents"]} == {a["id"], b["id"], att["id"]}
    for rec, text in ((a, POLICY), (b, POLICY.replace("45", "50"))):
        assert alice.get(f"/api/documents/{rec['id']}/file").content.decode() == text  # nothing was changed


def test_chat_can_replace_one_chosen_file_with_the_attachment(stack: Any) -> None:
    _, ctx = stack
    alice = as_user(stack, "alice")
    a, b = upload(alice, ctx, "orders.md", POLICY), upload(alice, ctx, "orders.md", POLICY)
    new_text = POLICY.replace("45 days", "30 days")
    att = upload(alice, ctx, "orders-v2.md", new_text)
    ctx.agent.llm = Scripted([
        calls(ToolCall("t1", "replace_uploaded_file", {"file_id": a["id"], "with_attachment_id": att["id"]})),
        says("Replaced orders.md.")])
    evs = events(alice.post("/api/chat", json={"message": "replace the first orders file", "attachments": [att["id"]]}))
    ctx.uploads.wait_idle()
    res = next(e for e in evs if e["type"] == "tool_result")
    assert res["ok"] and res["summary"] == "replaced orders.md"
    assert alice.get(f"/api/documents/{a['id']}/file").content.decode() == new_text
    assert alice.get(f"/api/documents/{b['id']}/file").content.decode() == POLICY  # the look-alike is untouched
    assert ctx.db.upload(att["id"]) is None  # the attached copy was merged into the chosen file
    assert {d["id"] for d in alice.get("/api/documents").json()["documents"]} == {a["id"], b["id"]}


def test_the_replace_tool_is_guarded(stack: Any) -> None:
    _, ctx = stack
    admin, alice, bob = as_user(stack, "admin"), as_user(stack, "alice"), as_user(stack, "bob")
    company = upload(admin, ctx, "refunds.md", POLICY, "company")
    mine = upload(alice, ctx, "mine.md", POLICY)
    att = upload(alice, ctx, "att.md", POLICY.replace("45", "10"))
    other = upload(bob, ctx, "bobs.md", POLICY)

    def attempt(tool_input: dict[str, str], attachments: list[str]) -> dict[str, Any]:
        ctx.agent.llm = Scripted([calls(ToolCall("t1", "replace_uploaded_file", tool_input)), says("ok")])
        evs = events(alice.post("/api/chat", json={"message": "replace it", "attachments": attachments}))
        return next(e for e in evs if e["type"] == "tool_result")

    # no attachment on this message: the tool is not even offered
    assert attempt({"file_id": mine["id"], "with_attachment_id": att["id"]}, [])["ok"] is False
    # a member cannot touch a company file, nor another person's file
    assert attempt({"file_id": company["id"], "with_attachment_id": att["id"]}, [att["id"]])["ok"] is False
    assert attempt({"file_id": other["id"], "with_attachment_id": att["id"]}, [att["id"]])["ok"] is False
    # an id that was not attached to this message cannot be used as the source
    assert attempt({"file_id": mine["id"], "with_attachment_id": other["id"]}, [att["id"]])["ok"] is False
    # a file cannot be replaced by itself, and a wrong type is refused
    assert attempt({"file_id": att["id"], "with_attachment_id": att["id"]}, [att["id"]])["ok"] is False
    csv = upload(alice, ctx, "t.csv", "a,b\n1,2\n")
    assert attempt({"file_id": csv["id"], "with_attachment_id": att["id"]}, [att["id"]])["ok"] is False
    assert alice.get(f"/api/documents/{company['id']}/file").content.decode() == POLICY
    assert alice.get(f"/api/documents/{mine['id']}/file").content.decode() == POLICY
    assert bob.get(f"/api/documents/{other['id']}/file").content.decode() == POLICY


def test_someone_elses_file_cannot_be_attached(stack: Any) -> None:
    _, ctx = stack
    bobs = upload(as_user(stack, "bob"), ctx, "bobs.md", POLICY)
    alice = as_user(stack, "alice")
    assert alice.post("/api/chat", json={"message": "hi", "attachments": [bobs["id"]]}).status_code == 400
    assert alice.post("/api/chat", json={"message": "hi", "attachments": ["f_nope"]}).status_code == 400


def test_the_prompt_lets_the_model_decide_whether_to_search() -> None:
    from rag.api.prompts import system_prompt

    text, version = system_prompt()
    assert "Deciding whether to search" in text and "greetings" in text and "clarifying question" in text
    assert version == "answer.v19"


def test_with_a_model_every_message_goes_to_it_and_it_decides_whether_to_use_tools(stack: Any) -> None:
    _, ctx = stack
    ctx.agent.llm = fake = Scripted([says("Hi! Ask me about your files."),
                                     calls(ToolCall("t1", "search_docs", {"query": "refund window"})), says("45 days.")])
    alice = as_user(stack, "alice")
    greet = events(alice.post("/api/chat", json={"message": "hi"}))
    assert fake.seen[0][-1] == {"role": "user", "content": "hi"}  # the model saw the raw message first
    assert not any(e["type"] == "tool" for e in greet)  # it chose not to search, so nothing was searched
    ask = events(alice.post("/api/chat", json={"message": "what is the refund window?"}))
    assert any(e["type"] == "tool" for e in ask)  # it chose to search


def test_clear_all_chats_removes_only_the_callers_conversations(stack: Any) -> None:
    _, ctx = stack
    ctx.agent.llm = Scripted([says("a"), says("b"), says("c")])
    alice, bob = as_user(stack, "alice"), as_user(stack, "bob")
    alice.post("/api/chat", json={"message": "one"})
    alice.post("/api/chat", json={"message": "two"})
    bobs = events(bob.post("/api/chat", json={"message": "mine"}))[0]["id"]
    assert len(alice.get("/api/conversations").json()["conversations"]) == 2
    assert alice.delete("/api/conversations").json() == {"deleted": 2}
    assert alice.get("/api/conversations").json()["conversations"] == []
    assert bob.get(f"/api/conversations/{bobs}").status_code == 200  # Bob's chat is untouched
    assert TestClient(stack[0].app).delete("/api/conversations").status_code in (401, 403)


def test_the_page_is_always_rechecked_so_a_new_version_shows_but_hashed_files_are_kept(stack: Any) -> None:
    c = as_user(stack, "alice")
    assert c.get("/api/me").headers["cache-control"] == "no-store"
    page = c.get("/")
    if page.status_code == 200 and "text/html" in page.headers["content-type"]:  # only when the web app is built
        assert page.headers["cache-control"] == "no-cache"


def test_one_files_pipeline_runs_are_found_however_old(stack: Any) -> None:
    """"See its pipeline" asks for one file's runs: they are found even when newer runs of other files fill the list."""
    _, ctx = stack
    alice = as_user(stack, "alice")
    old_id = upload(alice, ctx, "old.md", "# Old\n\nThe old file.\n")["id"]
    for i in range(3):
        upload(alice, ctx, f"new{i}.md", f"# New {i}\n\nFile {i}.\n")
    newest = alice.get("/api/pipeline/runs?limit=2").json()["runs"]
    assert old_id not in {r["upload_id"] for r in newest}
    own = alice.get(f"/api/pipeline/runs?limit=2&upload_id={old_id}").json()
    assert own["runs"] and {r["upload_id"] for r in own["runs"]} == {old_id}
    assert own["counts"]["running"] == 0, "the counts are still everyone's"
    assert as_user(stack, "bob").get(f"/api/pipeline/runs?upload_id={old_id}").json()["runs"] == [], "never another's"


def test_a_passage_count_the_model_was_not_offered_is_ignored(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """search_docs' `top_k` is for the app's own callers: a model that passes it anyway gets the adaptive cut."""
    import inspect

    from rag.tools import Tools

    seen: dict[str, object] = {}

    class Recording(Tools):
        def search_docs(self, query: str, path_prefix: str | None = None, *, top_k: int | None = None) -> dict:  # type: ignore[override]
            seen.update(query=query, top_k=top_k)
            return {"results": []}

    assert inspect.signature(Recording.search_docs).parameters["top_k"].kind is inspect.Parameter.KEYWORD_ONLY
    agent = Agent(None, AgentConfig())
    tools = Recording.__new__(Recording)
    result, failed = agent._fetch(tools, ToolCall("1", "search_docs", {"query": "refunds", "top_k": 8}))
    assert not failed and seen == {"query": "refunds", "top_k": None}
