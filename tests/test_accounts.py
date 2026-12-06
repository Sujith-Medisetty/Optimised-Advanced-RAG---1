"""Who can get an account (invite only, approval needed, or open), and what an admin can do about people afterwards:
turn their access off, change their role, or delete everything of theirs."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from rag.api.server import SIGNUPS_PER_HOUR
from test_api import POLICY, H, as_user, login, upload

CSRF = {"x-requested-with": "rag-ui"}


def anonymous(stack: Any) -> TestClient:
    return TestClient(stack[0].app, headers=CSRF)


def attempt(stack: Any, email: str, password: str) -> Any:
    """A sign-in that is expected to fail: the raw response."""
    return TestClient(stack[0].app, headers=H).post("/api/auth/login", json={"email": email, "password": password})


def mode(stack: Any, value: str) -> None:
    r = as_user(stack, "admin").put("/api/settings/workspace", json={"values": {"signup_mode": value}})
    assert r.status_code == 200, r.text


def signup(c: TestClient, email: str = "new@x.test", name: str = "New Person", password: str = "new-pass-1234") -> Any:
    return c.post("/api/auth/signup", json={"email": email, "name": name, "password": password})


def test_accounts_are_invite_only_until_an_admin_opens_sign_up(stack: Any) -> None:
    anon = anonymous(stack)
    assert anon.get("/api/auth/options").json() == {"signup": "closed"}
    r = signup(anon)
    assert r.status_code == 403 and "admin" in r.json()["detail"]
    assert stack[1].db.user_by_email("new@x.test") is None


def test_open_mode_creates_the_account_and_signs_them_in(stack: Any) -> None:
    mode(stack, "open")
    anon = anonymous(stack)
    r = signup(anon)
    assert r.status_code == 201 and r.json()["status"] == "created" and r.json()["user"]["role"] == "user"
    me = anon.get("/api/me").json()
    assert me["user"]["email"] == "new@x.test" and me["llm"] is False  # in, but must still bring their own key
    assert signup(anonymous(stack)).status_code == 409  # that email is taken
    assert signup(anonymous(stack), email="not-an-email").status_code == 400
    assert signup(anonymous(stack), email="b@x.test", password="short").status_code == 422


def test_approval_mode_files_a_request_and_nothing_works_until_an_admin_approves(stack: Any) -> None:
    _, ctx = stack
    mode(stack, "approval")
    anon = anonymous(stack)
    r = signup(anon)
    assert r.status_code == 201 and r.json() == {"status": "pending"}
    assert anon.get("/api/me").status_code == 401  # no session, no account
    assert ctx.db.user_by_email("new@x.test") is None
    waiting = attempt(stack, "new@x.test", "new-pass-1234")
    assert "waiting" in waiting.json()["detail"]
    assert attempt(stack, "new@x.test", "wrong-password").json()["detail"].startswith("Wrong")
    assert signup(anonymous(stack)).status_code == 409  # a second request for the same email

    admin = as_user(stack, "admin")
    listing = admin.get("/api/users").json()
    assert [q["email"] for q in listing["requests"]] == ["new@x.test"] and "password_hash" not in str(listing)
    assert admin.get("/api/me").json()["pending_requests"] == 1
    assert as_user(stack, "alice").get("/api/users").status_code == 403
    assert as_user(stack, "alice").post(f"/api/requests/{listing['requests'][0]['id']}/approve").status_code == 403

    assert admin.post(f"/api/requests/{listing['requests'][0]['id']}/approve").status_code == 200
    person = login(stack[0].app, "new@x.test", "new-pass-1234")  # the password they chose when asking
    assert person.get("/api/me").json()["user"]["name"] == "New Person"
    assert admin.get("/api/users").json()["requests"] == []


def test_a_rejected_person_cannot_sign_in_and_has_to_ask_again(stack: Any) -> None:
    mode(stack, "approval")
    signup(anonymous(stack))
    admin = as_user(stack, "admin")
    rid = admin.get("/api/users").json()["requests"][0]["id"]
    assert admin.post(f"/api/requests/{rid}/reject").status_code == 200
    declined = attempt(stack, "new@x.test", "new-pass-1234")
    assert "declined" in declined.json()["detail"]
    assert [q["email"] for q in admin.get("/api/users").json()["declined"]] == ["new@x.test"]
    again = signup(anonymous(stack))  # they raise the request again
    assert again.status_code == 201 and again.json()["status"] == "pending"
    assert admin.get("/api/users").json()["declined"] == [] and len(admin.get("/api/users").json()["requests"]) == 1


def test_sign_ups_are_rate_limited_per_address(stack: Any) -> None:
    mode(stack, "approval")
    anon = anonymous(stack)
    codes = [signup(anon, email=f"p{i}@x.test").status_code for i in range(SIGNUPS_PER_HOUR + 1)]
    assert codes[:SIGNUPS_PER_HOUR] == [201] * SIGNUPS_PER_HOUR and codes[-1] == 429


def test_turning_a_person_off_stops_them_at_once_and_turning_on_restores_them(stack: Any) -> None:
    _, ctx = stack
    admin, alice = as_user(stack, "admin"), as_user(stack, "alice")
    uid = ctx.db.user_by_email("alice@x.test")[0].id
    assert alice.get("/api/me").status_code == 200
    assert admin.patch(f"/api/users/{uid}", json={"disabled": True}).json()["user"]["disabled"] is True
    assert alice.get("/api/me").status_code == 401  # their open session stops working immediately
    off = attempt(stack, "alice@x.test", "alice-pass-1")
    assert "turned off" in off.json()["detail"]
    admin.patch(f"/api/users/{uid}", json={"disabled": False})
    assert login(stack[0].app, "alice@x.test", "alice-pass-1").get("/api/me").status_code == 200


def test_roles_can_change_but_the_last_admin_and_yourself_are_protected(stack: Any) -> None:
    _, ctx = stack
    admin, alice = as_user(stack, "admin"), as_user(stack, "alice")
    me, aid = ctx.db.user_by_email("admin@x.test")[0].id, ctx.db.user_by_email("alice@x.test")[0].id
    assert alice.patch(f"/api/users/{aid}", json={"role": "admin"}).status_code == 403
    assert admin.patch(f"/api/users/{me}", json={"role": "user"}).status_code == 400  # not yourself
    assert admin.patch(f"/api/users/{me}", json={"disabled": True}).status_code == 400
    assert admin.delete(f"/api/users/{me}").status_code == 400
    assert admin.patch(f"/api/users/{aid}", json={"role": "admin"}).json()["user"]["role"] == "admin"
    assert alice.get("/api/users").status_code == 200  # a new admin can manage people
    assert alice.patch(f"/api/users/{me}", json={"role": "user"}).status_code == 200  # and now there is another
    assert alice.patch(f"/api/users/{aid}", json={"role": "user"}).status_code == 400  # but never zero admins
    assert alice.patch(f"/api/users/{aid}", json={"role": "boss"}).status_code == 400


def test_deleting_a_person_removes_everything_of_theirs_but_not_what_is_shared(stack: Any) -> None:
    _, ctx = stack
    admin, bob = as_user(stack, "admin"), as_user(stack, "bob")
    bid = ctx.db.user_by_email("bob@x.test")[0].id
    mine = upload(bob, ctx, "bobs-private.md", "# Private\n\nBob's pet is a heron called Quillon.\n")
    shared = upload(admin, ctx, "refunds.md", POLICY, "company")
    bob.put("/api/settings/user", json={"values": {"voyage_api_key": "bob-voyage-2222", "api_key": "bob-model-key-9"}})
    ctx.db.new_conversation(bid, "a chat")
    folder = ctx.uploads.root / "personal" / bid
    assert folder.exists() and ctx.db.person_stats(bid)["files"] == 1

    listed = {u["email"]: u for u in admin.get("/api/users").json()["users"]}["bob@x.test"]
    assert listed["files"] == 1 and listed["chats"] == 1 and "voyage_api_key" in listed["keys"]
    gone = admin.delete(f"/api/users/{bid}")
    assert gone.status_code == 200 and gone.json()["removed"]["files"] == 1

    assert ctx.db.user_by_id(bid) is None and bob.get("/api/me").status_code == 401
    assert not ctx.db.get_setting(bid, "voyage_api_key") and not ctx.db.get_setting(bid, "api_key")
    assert ctx.db.person_stats(bid) == {"files": 0, "bytes": 0, "chats": 0}
    assert ctx.db.upload(mine["id"]) is None and not folder.exists()
    hits = admin.get("/api/search?q=heron called Quillon").json()
    assert "Quillon" not in str(hits["results"])  # also gone from the search index
    assert ctx.db.upload(shared["id"]) is not None  # what they shared with everyone stays
    assert attempt(stack, "bob@x.test", "bob-pass-123").status_code == 401  # and the account no longer exists
