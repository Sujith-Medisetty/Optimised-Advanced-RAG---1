"""Who may do what: the permission matrix (plan item 16), run against the real web app with no model.

Actors: anonymous, Alice, Bob (members), Admin. Things: Alice's personal file, a file shared with everyone, Alice's chat,
Alice's memory note. Every route is also swept automatically, so a route added later without a login check fails here.
"""

from __future__ import annotations

import io
import re
from typing import Any

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from test_api import POLICY, SALARY, H, as_user, upload

PUBLIC = {"/api/health", "/api/auth/login", "/api/auth/options", "/api/auth/signup", "/api/auth/forgot",
          "/api/auth/reset"}
SECRET = "ZEBRA-LEDGER-7731"


def anon(stack: Any) -> TestClient:
    return TestClient(stack[0].app, headers=H)


def routes(stack: Any) -> list[tuple[str, APIRoute]]:
    out = []
    for r in stack[0].app.routes:
        if isinstance(r, APIRoute) and r.path.startswith("/api/"):
            out.extend((m, r) for m in sorted(r.methods - {"HEAD", "OPTIONS"}))
    return out


def fill(path: str) -> str:
    return re.sub(r"\{[^}]+\}", "nope", path)


def needs_admin(r: APIRoute) -> bool:
    return any(getattr(d.call, "__name__", "") == "admin_only" for d in r.dependant.dependencies)


def call(c: TestClient, method: str, path: str) -> int:
    kw: dict[str, Any] = {"json": {}} if method in ("POST", "PUT", "PATCH") else {}
    if method == "GET" and path.startswith("/api/search"):
        kw["params"] = {"q": "x"}
    return c.request(method, fill(path), **kw).status_code


def test_every_route_needs_a_login_except_the_few_public_ones(stack: Any) -> None:
    c = anon(stack)
    bad = [f"{m} {r.path} -> {s}" for m, r in routes(stack) if r.path not in PUBLIC
           and r.path != "/api/auth/logout" and (s := call(c, m, r.path)) != 401]
    assert not bad, "reachable without signing in:\n" + "\n".join(bad)


def test_every_admin_route_refuses_members(stack: Any) -> None:
    bob = as_user(stack, "bob")
    admins = [(m, r) for m, r in routes(stack) if needs_admin(r)]
    assert len(admins) > 30, "the sweep found the admin routes (evals, users, requests, stats)"
    bad = [f"{m} {r.path} -> {s}" for m, r in admins if (s := call(bob, m, r.path)) != 403]
    assert not bad, "a member got through to an admin route:\n" + "\n".join(bad)


def test_the_public_routes_do_not_leak_anything_private(stack: Any) -> None:
    c = anon(stack)
    assert c.get("/api/auth/options").status_code == 200
    body = c.get("/api/health").text.lower()
    assert "key" not in body and "password" not in body and "admin@" not in body


# ------------------------------------------------------------------------------------------- files
@pytest.fixture
def files(stack: Any) -> dict[str, Any]:
    _, ctx = stack
    alice, admin = as_user(stack, "alice"), as_user(stack, "admin")
    mine = upload(alice, ctx, "alice-private.md", f"# Private\n\nThe vault code is {SECRET}.\n")
    shared = upload(admin, ctx, "policy.md", POLICY, space="company")
    return {"mine": mine["id"], "shared": shared["id"]}


def test_a_personal_file_is_invisible_to_everyone_but_its_owner(stack: Any, files: dict[str, Any]) -> None:
    for who in ("bob", "admin"):
        c = as_user(stack, who)
        ids = {d["id"] for d in c.get("/api/documents").json()["documents"]}
        assert files["mine"] not in ids, f"{who} lists another person's private file"
        assert c.get(f"/api/documents/{files['mine']}/file").status_code == 404
        assert c.delete(f"/api/documents/{files['mine']}").status_code == 404
        r = c.post(f"/api/documents/{files['mine']}/replace", files={"file": ("x.md", io.BytesIO(b"# x"))})
        assert r.status_code == 404
        assert c.post(f"/api/documents/{files['mine']}/reread").status_code == 404
        assert c.post(f"/api/documents/{files['mine']}/retry").status_code == 404
    alice = as_user(stack, "alice")
    assert files["mine"] in {d["id"] for d in alice.get("/api/documents").json()["documents"]}
    assert alice.get(f"/api/documents/{files['mine']}/file").status_code == 200


def test_search_and_citations_never_show_another_persons_private_text(stack: Any, files: dict[str, Any]) -> None:
    for who in ("bob", "admin"):
        c = as_user(stack, who)
        assert SECRET not in c.get("/api/search", params={"q": "vault code"}).text, f"{who} found it by search"
        assert SECRET not in c.get("/api/source", params={"path": "alice-private.md", "start": 1, "end": 5}).text
        found = c.get("/api/source", params={"path": f"personal/{files['mine']}/alice-private.md"})
        assert SECRET not in found.text
    assert SECRET in as_user(stack, "alice").get("/api/search", params={"q": "vault code"}).text


def test_a_shared_file_is_read_by_everyone_and_changed_only_by_admins(stack: Any, files: dict[str, Any]) -> None:
    for who in ("alice", "bob", "admin"):
        c = as_user(stack, who)
        assert files["shared"] in {d["id"] for d in c.get("/api/documents").json()["documents"]}
        assert c.get(f"/api/documents/{files['shared']}/file").status_code == 200
    for who in ("alice", "bob"):
        c = as_user(stack, who)
        assert c.delete(f"/api/documents/{files['shared']}").status_code == 403
        r = c.post(f"/api/documents/{files['shared']}/replace", files={"file": ("p.md", io.BytesIO(b"# hacked"))})
        assert r.status_code == 403
    assert as_user(stack, "admin").delete(f"/api/documents/{files['shared']}").status_code == 200


def test_a_member_cannot_put_a_file_into_the_shared_space(stack: Any) -> None:
    r = as_user(stack, "bob").post("/api/documents", files={"file": ("x.md", io.BytesIO(b"# x"))},
                                   data={"space": "company"})
    assert r.status_code == 403


def test_file_tools_used_by_the_assistant_follow_the_same_rule(stack: Any, files: dict[str, Any]) -> None:
    from rag.api.filetools import FileTools

    _, ctx = stack
    by = {u.email: u for u in ctx.db.users()}
    bob, alice, admin = (FileTools(ctx.db, ctx.uploads, by[f"{n}@x.test"], []) for n in ("bob", "alice", "admin"))
    assert "alice-private.md" not in str(bob.find_uploaded_files("alice")) and "alice-private.md" not in str(
        admin.find_uploaded_files(""))
    assert "alice-private.md" in str(alice.find_uploaded_files("alice"))
    assert "policy.md" in str(bob.find_uploaded_files("policy")), "a shared file is found by everyone"
    refused = bob.replace_uploaded_file(files["mine"], "none")
    assert "error" in refused and SECRET not in str(refused)


# ------------------------------------------------------------------------------------------- chats and memory
def test_a_chat_belongs_to_one_person_in_every_route(stack: Any) -> None:
    _, ctx = stack
    alice_id = next(u.id for u in ctx.db.users() if u.email == "alice@x.test")
    alice = as_user(stack, "alice")
    cid = ctx.db.new_conversation(alice_id, "Alice's private chat")
    ctx.db.add_message(cid, "user", {"text": f"my secret is {SECRET}"})
    assert any(x["id"] == cid for x in alice.get("/api/conversations").json()["conversations"])
    live = ctx.runs.start(cid, alice_id)
    assert live is not None
    for who in ("bob", "admin"):
        c = as_user(stack, who)
        assert all(x["id"] != cid for x in c.get("/api/conversations").json()["conversations"])
        assert c.get(f"/api/conversations/{cid}").status_code == 404
        assert c.get(f"/api/conversations/{cid}/stream").status_code == 404
        assert c.post(f"/api/conversations/{cid}/stop").status_code in (200, 403, 404)  # a no-op: runs are looked up per person
        c.patch(f"/api/conversations/{cid}", json={"title": "mine now"})
        c.delete(f"/api/conversations/{cid}")
        assert not live.cancelled and ctx.runs.get(cid, alice_id) is live, f"{who} stopped Alice's running answer"
        assert alice.get(f"/api/conversations/{cid}").json()["conversation"]["title"] == "Alice's private chat"
        r = c.post("/api/chat", json={"message": "hi", "conversation_id": cid})
        assert r.status_code in (400, 403, 404) and SECRET not in r.text
    assert alice.get(f"/api/conversations/{cid}").status_code == 200


def test_memory_notes_are_private_to_their_owner(stack: Any) -> None:
    alice, bob = as_user(stack, "alice"), as_user(stack, "bob")
    note = alice.post("/api/memory", json={"text": f"remember {SECRET}"}).json()["note"]
    assert SECRET not in bob.get("/api/memory").text
    assert bob.patch(f"/api/memory/{note['id']}", json={"text": "x"}).status_code == 404
    assert bob.delete(f"/api/memory/{note['id']}").status_code == 404
    bob.delete("/api/memory")  # clearing Bob's own notes leaves Alice's alone
    assert SECRET in alice.get("/api/memory").text


def test_settings_never_hand_back_a_saved_key(stack: Any) -> None:
    alice = as_user(stack, "alice")
    key = "sk-" "ant-api03-ALICE-SECRET-KEY-999"
    assert alice.put("/api/settings/user", json={"values": {"api_key": key, "model_name": "m"}}).status_code == 200
    for who in ("alice", "bob", "admin"):
        assert key not in as_user(stack, who).get("/api/settings").text, f"{who} sees the key in /api/settings"
        assert key not in as_user(stack, who).get("/api/me").text
    r = as_user(stack, "bob").put("/api/settings/workspace", json={"values": {"model_name": "x"}})
    assert r.status_code in (400, 403), "a member cannot change the workspace's settings"
    ws = as_user(stack, "admin").get("/api/settings").text
    assert '"model_name": "x"' not in ws and '"x"' not in ws.split("workspace")[-1][:400]


def test_one_persons_sessions_and_csrf_header_are_checked(stack: Any) -> None:
    alice = as_user(stack, "alice")
    bare = TestClient(stack[0].app)  # no X-Requested-With header
    bare.cookies.update(alice.cookies)
    assert bare.post("/api/memory", json={"text": "x"}).status_code in (400, 403), "a change needs the CSRF header"
    assert alice.post("/api/auth/logout-all").status_code == 200
    assert alice.get("/api/me").status_code == 401


def test_a_removed_user_loses_access_at_once(stack: Any) -> None:
    admin, bob = as_user(stack, "admin"), as_user(stack, "bob")
    uid = next(u["id"] for u in admin.get("/api/users").json()["users"] if u["email"] == "bob@x.test")
    assert bob.get("/api/me").status_code == 200
    assert admin.delete(f"/api/users/{uid}").status_code == 200
    assert bob.get("/api/me").status_code == 401 and bob.get("/api/documents").status_code == 401


def test_the_other_files_list_for_an_admin_never_includes_member_personal_files(stack: Any, files: dict[str, Any]) -> None:
    admin = as_user(stack, "admin")
    assert files["mine"] not in {d["id"] for d in admin.get("/api/documents").json()["documents"]}
    assert SALARY not in admin.get("/api/overview").text
