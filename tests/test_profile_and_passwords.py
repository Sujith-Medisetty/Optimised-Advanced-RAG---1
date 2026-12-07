"""A person's own account: profile, password, sessions; and an admin's way to help someone who is locked out.

What must hold: a password change or "sign out everywhere" ends every other session at once; a temporary password
forces a new one before anything else works; nobody learns whether an email has an account; and none of it can be
done without the current password (own account) or admin rights (someone else's)."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient
from test_api import H, as_user, login

from rag.api import auth


def client(stack: Any, email: str, password: str) -> TestClient:
    return login(stack[0].app, email, password)


# ------------------------------------------------------------------------------------------- profile
def test_you_can_see_and_change_your_name(stack: Any) -> None:
    c = as_user(stack, "alice")
    me = c.get("/api/me").json()["user"]
    assert me["email"] == "alice@x.test" and me["created"] > 0 and me["must_change"] is False
    r = c.patch("/api/me", json={"name": "  Alice Liddell  "})
    assert r.status_code == 200 and r.json()["user"]["name"] == "Alice Liddell"
    assert c.get("/api/me").json()["user"]["name"] == "Alice Liddell"
    assert c.patch("/api/me", json={"name": "   "}).status_code == 400


def test_changing_the_email_needs_the_current_password_and_a_free_address(stack: Any) -> None:
    c = as_user(stack, "alice")
    assert c.patch("/api/me", json={"email": "a2@x.test"}).status_code == 400  # no password given
    assert c.patch("/api/me", json={"email": "a2@x.test", "current_password": "wrong-pass"}).status_code == 400
    assert c.patch("/api/me", json={"email": "bob@x.test", "current_password": "alice-pass-1"}).status_code == 409
    assert c.patch("/api/me", json={"email": "not-an-email", "current_password": "alice-pass-1"}).status_code == 400
    assert c.patch("/api/me", json={"email": "A2@X.test", "current_password": "alice-pass-1"}).status_code == 200
    assert c.get("/api/me").json()["user"]["email"] == "a2@x.test"  # kept, lower-cased, still signed in
    client(stack, "a2@x.test", "alice-pass-1")  # and it is what they sign in with now


# ------------------------------------------------------------------------------------------- password
def test_changing_your_password_signs_out_your_other_devices_but_not_this_one(stack: Any) -> None:
    this_device = as_user(stack, "alice")
    other_device = as_user(stack, "alice")
    r = this_device.post("/api/auth/password", json={"current_password": "alice-pass-1", "new_password": "a-new-pass-77"})
    assert r.status_code == 200
    assert this_device.get("/api/me").status_code == 200  # got a fresh session
    assert other_device.get("/api/me").status_code == 401  # signed out
    assert TestClient(stack[0].app, headers=H).post(
        "/api/auth/login", json={"email": "alice@x.test", "password": "alice-pass-1"}).status_code == 401
    client(stack, "alice@x.test", "a-new-pass-77")


def test_a_password_change_checks_the_current_one_and_the_new_one(stack: Any) -> None:
    c = as_user(stack, "alice")
    post = lambda cur, new: c.post("/api/auth/password", json={"current_password": cur, "new_password": new})  # noqa: E731
    assert post("not-it", "a-new-pass-77").status_code == 400
    assert post("alice-pass-1", "short").status_code == 400
    assert post("alice-pass-1", "alice-pass-1").status_code == 400  # must differ
    assert post("alice-pass-1", "x" * 201).status_code in (400, 422)
    assert c.get("/api/me").status_code == 200  # nothing above changed anything


def test_guessing_the_current_password_is_rate_limited(stack: Any) -> None:
    c = as_user(stack, "alice")
    for _ in range(8):
        assert c.post("/api/auth/password", json={"current_password": "nope", "new_password": "a-new-pass-77"}).status_code == 400
    r = c.post("/api/auth/password", json={"current_password": "alice-pass-1", "new_password": "a-new-pass-77"})
    assert r.status_code == 429


def test_sign_out_everywhere_ends_every_session_including_this_one(stack: Any) -> None:
    a, b = as_user(stack, "alice"), as_user(stack, "alice")
    bob = as_user(stack, "bob")
    assert a.post("/api/auth/logout-all").status_code == 200
    assert a.get("/api/me").status_code == 401 and b.get("/api/me").status_code == 401
    assert bob.get("/api/me").status_code == 200  # someone else is untouched
    as_user(stack, "alice")  # signing in again works


def test_old_sessions_without_a_version_still_work_until_the_first_change(stack: Any) -> None:
    ctx = stack[1]
    alice = ctx.db.user_by_email("alice@x.test")[0]
    legacy = auth.make_token(ctx.secret, alice.id, 1)  # a cookie made before versions existed carries version 0
    c = TestClient(stack[0].app, headers=H)
    c.cookies.set("rag_session", legacy)
    assert c.get("/api/me").status_code == 200
    ctx.db.end_sessions(alice.id)
    assert c.get("/api/me").status_code == 401


# ------------------------------------------------------------------------------------------- forgot / admin reset
def test_forgot_password_answers_the_same_for_everyone_and_tells_the_admins(stack: Any) -> None:
    anon = TestClient(stack[0].app, headers=H)
    known = anon.post("/api/auth/forgot", json={"email": "alice@x.test"})
    unknown = anon.post("/api/auth/forgot", json={"email": "ghost@x.test"})
    assert known.status_code == unknown.status_code == 200 and known.json() == unknown.json() == {"ok": True}
    admin = as_user(stack, "admin")
    people = {p["email"]: p for p in admin.get("/api/users").json()["users"]}
    assert people["alice@x.test"]["reset_requested"] and not people["bob@x.test"]["reset_requested"]
    assert admin.get("/api/me").json()["pending_requests"] >= 1  # shows in the sidebar badge
    assert as_user(stack, "alice").get("/api/me").status_code == 200  # asking does not lock anyone out


def test_forgot_password_is_rate_limited_per_address(stack: Any) -> None:
    anon = TestClient(stack[0].app, headers=H)
    codes = [anon.post("/api/auth/forgot", json={"email": f"x{i}@x.test"}).status_code for i in range(8)]
    assert codes[:5] == [200] * 5 and 429 in codes


def test_an_admin_sets_a_temporary_password_and_the_person_must_replace_it(stack: Any) -> None:
    admin, alice = as_user(stack, "admin"), as_user(stack, "alice")
    alice_id = alice.get("/api/me").json()["user"]["id"]
    r = admin.post(f"/api/users/{alice_id}/password", json={})
    assert r.status_code == 200
    temporary = r.json()["temporary"]
    assert len(temporary) == 12 and r.json()["user"]["must_change"] is True
    assert alice.get("/api/me").status_code == 401  # signed out the moment it was set
    assert TestClient(stack[0].app, headers=H).post(
        "/api/auth/login", json={"email": "alice@x.test", "password": "alice-pass-1"}).status_code == 401

    again = client(stack, "alice@x.test", temporary)
    assert again.get("/api/me").json()["user"]["must_change"] is True  # allowed: she has to see who she is
    for path in ("/api/documents", "/api/conversations", "/api/overview", "/api/settings"):
        assert again.get(path).status_code == 403, path  # nothing else until she chooses her own
    assert again.post("/api/auth/password", json={"current_password": temporary, "new_password": "mine-now-1234"}).status_code == 200
    assert again.get("/api/documents").status_code == 200
    assert again.get("/api/me").json()["user"]["must_change"] is False
    client(stack, "alice@x.test", "mine-now-1234")


def test_an_admin_can_type_the_temporary_password_and_it_must_be_long_enough(stack: Any) -> None:
    admin = as_user(stack, "admin")
    bob_id = as_user(stack, "bob").get("/api/me").json()["user"]["id"]
    assert admin.post(f"/api/users/{bob_id}/password", json={"password": "short"}).status_code == 400
    r = admin.post(f"/api/users/{bob_id}/password", json={"password": "typed-by-admin-1"})
    assert r.status_code == 200 and r.json()["temporary"] is None  # they typed it: it is not echoed back
    assert client(stack, "bob@x.test", "typed-by-admin-1").get("/api/me").json()["user"]["must_change"] is True


def test_a_reset_clears_the_request_and_only_admins_can_reset(stack: Any) -> None:
    anon = TestClient(stack[0].app, headers=H)
    anon.post("/api/auth/forgot", json={"email": "alice@x.test"})
    admin, alice, bob = as_user(stack, "admin"), as_user(stack, "alice"), as_user(stack, "bob")
    alice_id = alice.get("/api/me").json()["user"]["id"]
    assert bob.post(f"/api/users/{alice_id}/password", json={}).status_code == 403
    admin_id = admin.get("/api/me").json()["user"]["id"]
    assert admin.post(f"/api/users/{admin_id}/password", json={}).status_code == 400  # own password: profile page
    assert admin.post("/api/users/u_nobody/password", json={}).status_code == 404
    admin.post(f"/api/users/{alice_id}/password", json={})
    people = {p["email"]: p for p in admin.get("/api/users").json()["users"]}
    assert not people["alice@x.test"]["reset_requested"]


def test_nothing_secret_leaks_in_the_account_responses(stack: Any) -> None:
    admin = as_user(stack, "admin")
    text = admin.get("/api/users").text + admin.get("/api/me").text
    assert "scrypt$" not in text and "password_hash" not in text


def test_the_command_line_can_set_a_password(stack: Any, monkeypatch: Any) -> None:
    from rag import cli

    ctx = stack[1]
    answers = iter(["cli-pass-9999", "cli-pass-9999"])
    monkeypatch.setattr("getpass.getpass", lambda *_: next(answers))
    monkeypatch.setattr(cli, "load_settings", lambda: ctx.settings)
    code = cli.main(["user-passwd", "alice@x.test"])
    assert code == 0
    assert TestClient(stack[0].app, headers=H).post(
        "/api/auth/login", json={"email": "alice@x.test", "password": "cli-pass-9999"}).status_code == 200
