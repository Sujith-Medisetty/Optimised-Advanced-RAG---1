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


# --------------------------------------------------- the full grid (plan item 16): person x file x action
# Four files, each holding a code word only it contains. A person may read a file when it is theirs or shared, and
# change it when it is theirs, or shared and they are an admin. Every action below is checked against that rule.
GRID = {
    "alice_doc": ("alice", "alice-plans.md", "# Plans\n\nThe falcon code is FALCON-ALICE-4410.\n", "FALCON-ALICE-4410"),
    "alice_csv": ("alice", "alice-bonus.csv", "name,bonus_code\nMara,OTTER-ALICE-5521\n", "OTTER-ALICE-5521"),
    "bob_doc": ("bob", "bob-plans.md", "# Plans\n\nThe heron code is HERON-BOB-8822.\n", "HERON-BOB-8822"),
    "company": ("admin", "lobby-handbook.md", "# Handbook\n\nThe lobby code is LOBBY-ALL-1199.\n", "LOBBY-ALL-1199"),
}
QUERY = {"alice_doc": "falcon code", "alice_csv": "bonus code Mara", "bob_doc": "heron code", "company": "lobby code"}
PEOPLE = ("alice", "bob", "admin")


def may_read(who: str, f: str) -> bool:
    return f == "company" or GRID[f][0] == who


def may_change(who: str, f: str) -> bool:
    return (who == "admin") if f == "company" else GRID[f][0] == who


@pytest.fixture
def grid(stack: Any) -> dict[str, dict[str, Any]]:
    """Each file's upload id, its path in the index and one of its passages, read by a trusted caller."""
    from rag.tools import Tools

    _, ctx = stack
    out: dict[str, dict[str, Any]] = {}
    for f, (owner, name, text, _) in GRID.items():
        rec = upload(as_user(stack, owner), ctx, name, text, space="company" if f == "company" else "personal")
        assert rec["status"] == "ready", rec
        out[f] = {"id": rec["id"]}
    trusted = Tools(ctx.rag, trusted=True)  # no restriction: only the test uses it, to learn the real paths and passages
    paths = {d["path"].rsplit("/", 1)[-1]: d["path"] for d in trusted.list_documents()["documents"]}
    for f, (_, name, _, _) in GRID.items():
        out[f]["path"] = paths[name]
        hits = [r for r in trusted.search_docs(QUERY[f], top_k=10)["results"] if r["citation"]["source_path"] == paths[name]]
        assert hits, f"the test needs a passage of {name}"
        out[f]["chunk"] = hits[0]["chunk_id"]
    return out


def test_grid_every_person_reads_exactly_their_own_and_the_shared_files(stack: Any, grid: dict[str, Any]) -> None:
    for who in PEOPLE:
        c = as_user(stack, who)
        listed = {d["id"] for d in c.get("/api/documents").json()["documents"]}
        runs = {r["upload_id"] for r in c.get("/api/pipeline/runs").json()["runs"]}
        for f, (_, name, _, secret) in GRID.items():
            ok, fid = may_read(who, f), grid[f]["id"]
            where = f"{who} / {name}"
            assert (fid in listed) == ok, f"files list: {where}"
            assert (fid in runs) == ok, f"Pipeline page: {where}"
            assert c.get(f"/api/documents/{fid}/file").status_code == (200 if ok else 404), f"download: {where}"
            assert (secret in c.get("/api/search", params={"q": QUERY[f]}).text) == ok, f"search: {where}"
            src = c.get("/api/source", params={"path": grid[f]["path"]})
            if f == "alice_csv":  # a table is never shown as text, to its owner either; only the owner learns it is one
                assert secret not in src.text and ("is a data file" in src.text) == ok, f"source view: {where}"
            else:
                assert (secret in src.text) == ok, f"source view with the real path: {where}"
            check = c.get(f"/api/pipeline/parse-check/{fid}")
            assert check.status_code == 404 and (("No such file" in check.text) != ok), f"parse check: {where}"
        mine = sum(1 for f in GRID if f != "company" and GRID[f][0] == who)
        counts = c.get("/api/overview").json()
        assert (counts["personal"], counts["company"]) == (mine, 1), f"overview counts for {who}"


def test_grid_only_the_owner_or_an_admin_for_shared_files_may_change_a_file(stack: Any, grid: dict[str, Any]) -> None:
    for who in PEOPLE:
        c = as_user(stack, who)
        for f, (_, name, _, _) in GRID.items():
            if may_change(who, f):
                continue  # allowed changes are made in the tests below, one at a time
            fid, want = grid[f]["id"], 403 if may_read(who, f) else 404
            where = f"{who} / {name}"
            assert c.delete(f"/api/documents/{fid}").status_code == want, f"delete: {where}"
            r = c.post(f"/api/documents/{fid}/replace", files={"file": (name, io.BytesIO(b"# taken over"))})
            assert r.status_code == want, f"replace: {where}"
            assert c.post(f"/api/documents/{fid}/reread").status_code == want, f"read again: {where}"
            assert c.post(f"/api/documents/{fid}/retry").status_code == want, f"retry: {where}"
            assert c.post(f"/api/pipeline/parse-check/{fid}").status_code == 404, f"re-run parse check: {where}"
    _, ctx = stack
    ctx.uploads.wait_idle()
    for f in GRID:
        assert ctx.db.upload(grid[f]["id"])["status"] == "ready", f"{f} was changed by someone not allowed to"
    assert "FALCON-ALICE-4410" in as_user(stack, "alice").get(f"/api/documents/{grid['alice_doc']['id']}/file").text


def test_grid_the_assistants_tools_follow_the_same_rule_with_the_real_paths(stack: Any, grid: dict[str, Any]) -> None:
    from rag.api.filetools import FileTools
    from rag.api.server import tools_for

    _, ctx = stack
    users = {u.email.split("@")[0]: u for u in ctx.db.users()}
    for who in PEOPLE:
        t = tools_for(ctx, users[who])
        files = FileTools(ctx.db, ctx.uploads, users[who], [])
        listed = {d["path"] for d in t.list_documents()["documents"]}
        found = str(files.find_uploaded_files(""))
        for f, (_, name, _, secret) in GRID.items():
            ok, path, where = may_read(who, f), grid[f]["path"], f"{who} / {name}"
            assert (path in listed) == ok, f"list_documents: {where}"
            assert (name in found) == ok, f"find_uploaded_files: {where}"
            assert (secret in str(t.search_docs(QUERY[f], top_k=10))) == ok, f"search_docs: {where}"
            assert (secret in str(t.get_chunk_context(grid[f]["chunk"], before=2, after=2))) == ok, f"chunk: {where}"
            if f == "alice_csv":
                assert (secret in str(t.query_table(path, "SELECT * FROM t"))) == ok, f"query_table: {where}"
                assert (secret in str(t.describe_table(path))) == ok, f"describe_table: {where}"
                assert (secret in str(t.query_tables([path], "SELECT * FROM alice_bonus"))) == ok, f"tables: {where}"
            else:
                assert (secret in str(t.read_file_range(path, 1, 50))) == ok, f"read_file_range: {where}"
                assert ("error" not in t.get_document_outline(path)) == ok, f"outline: {where}"
            if not may_change(who, f):
                refused = files.replace_uploaded_file(grid[f]["id"], "none")
                assert "error" in refused and secret not in str(refused), f"replace_uploaded_file: {where}"


def test_grid_a_table_query_cannot_open_another_persons_file_by_its_location(stack: Any, grid: dict[str, Any]) -> None:
    from rag.api.server import tools_for

    _, ctx = stack
    bob = next(u for u in ctx.db.users() if u.email == "bob@x.test")
    own = upload(as_user(stack, "bob"), ctx, "bob-sales.csv", "region,total\nNorth,10\n")
    assert own["status"] == "ready"
    t = tools_for(ctx, bob)
    bob_path = next(d["path"] for d in t.list_documents()["documents"] if d["path"].endswith("bob-sales.csv"))
    alice_file = next(r["stored_path"] for r in ctx.db.uploads() if r["id"] == grid["alice_csv"]["id"])
    for sql in (f"SELECT * FROM read_csv_auto('{alice_file}')", f"SELECT * FROM '{alice_file}'",
                f"SELECT * FROM read_text('{alice_file}')"):
        assert "OTTER-ALICE-5521" not in str(t.query_table(bob_path, sql)), sql


def test_grid_bulk_retry_and_read_again_touch_only_files_the_person_may_change(stack: Any, grid: dict[str, Any],
                                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    _, ctx = stack
    for f in GRID:
        ctx.db.set_upload(grid[f]["id"], "failed", "made to fail by the test")
    assert as_user(stack, "bob").post("/api/documents/retry-failed").json()["started"] == 1  # bob_doc only
    assert as_user(stack, "admin").post("/api/documents/retry-failed").json()["started"] == 1  # the shared file only
    ctx.uploads.wait_idle()
    still = {f for f in GRID if ctx.db.upload(grid[f]["id"])["status"] == "failed"}
    assert still == {"alice_doc", "alice_csv"}, "someone else's bulk retry touched Alice's files"
    assert as_user(stack, "alice").post("/api/documents/retry-failed").json()["started"] == 2
    ctx.uploads.wait_idle()
    monkeypatch.setattr(ctx.uploads, "stale_check", lambda: lambda rec: True)  # every file "made by an older pipeline"
    assert as_user(stack, "bob").post("/api/documents/reread-stale").json()["started"] == 1
    assert as_user(stack, "admin").post("/api/documents/reread-stale").json()["started"] == 1
    ctx.uploads.wait_idle()


def test_grid_deleting_a_file_leaves_another_persons_identical_copy(stack: Any, grid: dict[str, Any]) -> None:
    _, ctx = stack
    alice, bob, admin = as_user(stack, "alice"), as_user(stack, "bob"), as_user(stack, "admin")
    copy = upload(bob, ctx, "copied-plans.md", GRID["alice_doc"][2])  # the same bytes as Alice's file
    assert copy["status"] == "ready" and copy["id"] != grid["alice_doc"]["id"]
    assert alice.delete(f"/api/documents/{grid['alice_doc']['id']}").status_code == 200
    ctx.uploads.wait_idle()
    assert "FALCON-ALICE-4410" not in alice.get("/api/search", params={"q": "falcon code"}).text
    assert "FALCON-ALICE-4410" in bob.get("/api/search", params={"q": "falcon code"}).text, "Bob's copy went too"
    assert "FALCON-ALICE-4410" not in admin.get("/api/search", params={"q": "falcon code"}).text
    assert bob.delete(f"/api/documents/{copy['id']}").status_code == 200
    ctx.uploads.wait_idle()
    from rag.tools import Tools
    assert "FALCON-ALICE-4410" not in str(Tools(ctx.rag, trusted=True).search_docs("falcon code", top_k=20)), "left in the index"


def test_grid_deleting_a_person_removes_their_files_chats_and_notes_for_everyone(stack: Any,
                                                                                 grid: dict[str, Any]) -> None:
    from rag.tools import Tools

    _, ctx = stack
    alice_id = next(u.id for u in ctx.db.users() if u.email == "alice@x.test")
    cid = ctx.db.new_conversation(alice_id, "Alice's plans")
    ctx.db.add_message(cid, "assistant", {"text": "The falcon code is FALCON-ALICE-4410 [1].",
                                          "sources": [{"n": 1, "path": grid["alice_doc"]["path"]}]})
    as_user(stack, "alice").post("/api/memory", json={"text": "my bonus code is OTTER-ALICE-5521"})
    admin = as_user(stack, "admin")
    assert admin.delete(f"/api/users/{alice_id}").status_code == 200
    ctx.uploads.wait_idle()
    trusted = str(Tools(ctx.rag, trusted=True).list_documents()) + str(Tools(ctx.rag, trusted=True).search_docs("falcon code bonus Mara"))
    assert "alice-plans.md" not in trusted and "FALCON-ALICE-4410" not in trusted, "her file is still in the index"
    assert "alice-bonus.csv" not in trusted
    assert not [r for r in ctx.db.uploads() if r["owner_id"] == alice_id]
    assert ctx.db.conversations(alice_id) == [] and ctx.db.conversation(cid, alice_id) is None
    for who in ("bob", "admin"):
        c = as_user(stack, who)
        for q in ("falcon code", "bonus code Mara"):
            assert "ALICE" not in c.get("/api/search", params={"q": q}).text, f"{who} found Alice's text after removal"
        assert "ALICE" not in c.get("/api/memory").text
    assert "LOBBY-ALL-1199" in as_user(stack, "bob").get("/api/search", params={"q": "lobby code"}).text
