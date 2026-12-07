"""Deleting must delete: a removed file, chat or person leaves nothing of its content behind.

A file's content lives in many places: the search index (vectors), the manifest (chunk text), the cache of vectors, the
parsed text, a table's converted copy, the file on disk, and its records. Each is checked before and after."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from test_api import Scripted, as_user, events, says
from test_api import upload as _upload

from rag.app import doc_id_for

TEXT = "# Zebra handbook\n\n## Stripes\n\nA zebra's stripes are unique to each animal, like fingerprints.\n\n## Herds\n\nZebras live in herds."


def upload(c: Any, ctx: Any, name: str, text: str, space: str = "personal") -> dict[str, Any]:
    """The upload as the database holds it (with its stored path), which is what the checks need."""
    rec = dict(ctx.db.upload(_upload(c, ctx, name, text, space)["id"]))
    state = ctx.rag.manifest.get_doc(doc_id_for(Path(rec["stored_path"])))
    return {**rec, "hash": state[0].file_hash if state else ""}


def places(ctx: Any, rec: dict[str, Any]) -> dict[str, Any]:
    """Everything that currently holds this file's content."""
    path = Path(rec["stored_path"])
    doc_id = doc_id_for(path)
    keys = ctx.rag.writer.chunk_keys(doc_id)
    state = ctx.rag.manifest.get_doc(doc_id)
    cached = set(ctx.rag.cache.all_keys())
    parsed = [m for m in (ctx.rag.settings.data_dir / "parse_cache").glob("*/*.json")
              if rec.get("hash") and json.loads(m.read_text()).get("file_hash") == rec["hash"]]  # this file's, not others'

    return {"disk": path.exists(), "manifest": ctx.rag.manifest.chunks(doc_id), "index": ctx.rag.index.chunk_ids(doc_id),
            "vectors": keys & cached, "parsed": parsed, "record": ctx.db.upload(rec["id"]), "keys": keys}


def test_deleting_a_file_removes_it_from_every_place(stack: Any) -> None:
    _, ctx = stack
    alice = as_user(stack, "alice")
    rec = upload(alice, ctx, "zebra.md", TEXT)
    before = places(ctx, rec)
    assert before["disk"] and before["manifest"] and before["index"] and before["vectors"] and before["parsed"]
    assert before["record"] is not None and ctx.db.runs(50)

    assert alice.delete(f"/api/documents/{rec['id']}").status_code == 200

    after = places(ctx, rec)
    assert not after["disk"], "the file is still on disk"
    assert not after["manifest"] and not after["index"], "chunks are still stored or searchable"
    assert not {k for k in before["keys"] if k in set(ctx.rag.cache.all_keys())}, "cached vectors were left behind"
    assert not after["parsed"], "the parsed text (a copy of the file) was left behind"
    assert after["record"] is None and not [r for r in ctx.db.runs(500) if r["upload_id"] == rec["id"]]
    gone = alice.get("/api/search?q=zebra stripes").json()["results"]
    assert not [r for r in gone if "zebra" in r["text"].lower()], "the deleted file is still searchable"


def test_a_passage_another_file_also_has_keeps_its_vectors_and_parsed_text(stack: Any) -> None:
    _, ctx = stack
    alice = as_user(stack, "alice")
    first = upload(alice, ctx, "zebra-a.md", TEXT)
    second = upload(alice, ctx, "zebra-b.md", TEXT)  # byte-identical content
    assert alice.delete(f"/api/documents/{first['id']}").status_code == 200
    kept = places(ctx, second)
    assert kept["manifest"] and kept["index"] and kept["vectors"], "deleting one copy damaged the other"
    assert kept["parsed"], "the other copy lost its parsed text, so a re-read would pay for parsing again"
    assert alice.get("/api/search?q=zebra stripes").json()["results"]


def test_deleting_a_table_removes_its_converted_copy(stack: Any) -> None:
    _, ctx = stack
    alice = as_user(stack, "alice")
    csv_text = "id,amount\n" + "\n".join(f"{i},{i}.5" for i in range(1, 300)) + "\n"
    rec = upload(alice, ctx, "orders.csv", csv_text)
    cache = ctx.rag.settings.data_dir / "tables"
    from rag import tables
    tables.query(Path(rec["stored_path"]), "SELECT count(*) FROM t", cache_dir=cache)  # builds the Parquet copy
    assert list(cache.glob("*.parquet")), "the test needs a converted copy to start with"
    assert alice.delete(f"/api/documents/{rec['id']}").status_code == 200
    assert not list(cache.glob("*.parquet")) and not list(cache.glob("*.json")), "the data was left in the cache"
    assert not Path(rec["stored_path"]).exists()


def test_a_file_that_is_still_being_processed_cannot_be_deleted(stack: Any) -> None:
    _, ctx = stack
    alice = as_user(stack, "alice")
    rec = upload(alice, ctx, "zebra.md", TEXT)
    ctx.db.set_upload(rec["id"], "indexing")  # the worker would put its passages back after a delete
    assert alice.delete(f"/api/documents/{rec['id']}").status_code == 409
    assert Path(rec["stored_path"]).exists()
    ctx.db.set_upload(rec["id"], "ready")
    assert alice.delete(f"/api/documents/{rec['id']}").status_code == 200


def test_nobody_else_can_delete_your_file(stack: Any) -> None:
    _, ctx = stack
    rec = upload(as_user(stack, "alice"), ctx, "zebra.md", TEXT)
    assert as_user(stack, "bob").delete(f"/api/documents/{rec['id']}").status_code in (403, 404)
    assert Path(rec["stored_path"]).exists() and ctx.rag.index.chunk_ids(doc_id_for(Path(rec["stored_path"])))


def test_deleting_a_chat_removes_every_message_and_its_summary(stack: Any) -> None:
    _, ctx = stack
    ctx.agent.factory = lambda setup, name: Scripted([says("a secret answer about zebras")])
    bob = as_user(stack, "bob")
    bob.put("/api/settings/user", json={"values": {"api_key": "sk-" "ant-api03-FAKE-KEY-123456", "model_name": "m"}})
    cid = next(e["id"] for e in events(bob.post("/api/chat", json={"message": "tell me about zebras"})) if e["type"] == "conversation")
    db = ctx.db._conn  # noqa: SLF001 - looking at the raw tables is the point
    assert db.execute("SELECT COUNT(*) FROM messages WHERE conversation_id = ?", (cid,)).fetchone()[0] >= 2
    assert bob.delete(f"/api/conversations/{cid}").status_code == 200
    assert db.execute("SELECT COUNT(*) FROM messages WHERE conversation_id = ?", (cid,)).fetchone()[0] == 0
    assert db.execute("SELECT COUNT(*) FROM conversations WHERE id = ?", (cid,)).fetchone()[0] == 0
    assert bob.get(f"/api/conversations/{cid}").status_code == 404
    everything = json.dumps([list(r) for r in db.execute("SELECT body FROM messages")])
    assert "secret answer" not in everything


def test_clearing_all_chats_removes_them_all_and_only_yours(stack: Any) -> None:
    _, ctx = stack
    ctx.agent.factory = lambda setup, name: Scripted([says("one"), says("two"), says("three")])
    for who in ("alice", "bob"):
        c = as_user(stack, who)
        c.put("/api/settings/user", json={"values": {"api_key": "sk-" "ant-api03-FAKE-KEY-123456", "model_name": "m"}})
    a, b = as_user(stack, "alice"), as_user(stack, "bob")
    a.post("/api/chat", json={"message": "hello"})
    a.post("/api/chat", json={"message": "again"})
    b.post("/api/chat", json={"message": "mine"})
    assert a.delete("/api/conversations").json()["deleted"] == 2
    assert a.get("/api/conversations").json()["conversations"] == []
    assert len(b.get("/api/conversations").json()["conversations"]) == 1  # someone else's chats are untouched


def test_deleting_a_person_removes_their_files_chats_keys_and_everything_derived(stack: Any) -> None:
    _, ctx = stack
    ctx.agent.factory = lambda setup, name: Scripted([says("their private answer")])
    admin, bob = as_user(stack, "admin"), as_user(stack, "bob")
    bob.put("/api/settings/user", json={"values": {"api_key": "sk-" "ant-api03-FAKE-KEY-123456", "model_name": "m"}})
    bob_id = bob.get("/api/me").json()["user"]["id"]
    mine = upload(bob, ctx, "zebra.md", TEXT)
    shared = upload(admin, ctx, "company.md", "# Company\n\nOffice hours are nine to five.", space="company")
    bob.post("/api/chat", json={"message": "hello"})
    before = places(ctx, mine)
    assert before["manifest"] and before["vectors"]

    r = admin.delete(f"/api/users/{bob_id}")
    assert r.status_code == 200, r.text

    after = places(ctx, mine)
    assert not after["disk"] and not after["manifest"] and not after["index"] and not after["parsed"]
    assert not {k for k in before["keys"] if k in set(ctx.rag.cache.all_keys())}
    db = ctx.db._conn  # noqa: SLF001
    assert db.execute("SELECT COUNT(*) FROM users WHERE id = ?", (bob_id,)).fetchone()[0] == 0
    assert db.execute("SELECT COUNT(*) FROM conversations WHERE user_id = ?", (bob_id,)).fetchone()[0] == 0
    assert db.execute("SELECT COUNT(*) FROM app_settings WHERE scope = ?", (bob_id,)).fetchone()[0] == 0  # their keys
    assert db.execute("SELECT COUNT(*) FROM uploads WHERE owner_id = ? AND space = 'personal'", (bob_id,)).fetchone()[0] == 0
    assert not (Path(ctx.uploads.root) / "personal" / bob_id).exists()
    assert Path(shared["stored_path"]).exists() and ctx.rag.index.chunk_ids(doc_id_for(Path(shared["stored_path"])))  # theirs for everyone stays
    left = as_user(stack, "alice").get("/api/search?q=zebra").json()["results"]
    assert not [r for r in left if "zebra" in r["text"].lower()], "their file is still searchable"


def test_replacing_a_file_by_attaching_another_keeps_the_parsed_text_the_replacement_needs(stack: Any) -> None:
    """The temporary copy is deleted after its content moved into the target: its parsed text and vectors are paid
    for and must survive, or the replacement would be read (and billed) twice."""
    _, ctx = stack
    alice = as_user(stack, "alice")
    target = upload(alice, ctx, "target.md", "# Old\n\nOld words only.")
    source = upload(alice, ctx, "source.md", TEXT)
    ctx.uploads.replace_from(target["id"], source["id"])
    ctx.uploads.wait_idle()
    assert ctx.db.upload(source["id"]) is None and not Path(source["stored_path"]).exists()
    now = dict(ctx.db.upload(target["id"]))
    new = places(ctx, {**now, "hash": ctx.rag.manifest.get_doc(doc_id_for(Path(now["stored_path"])))[0].file_hash})
    assert new["manifest"] and new["vectors"] and new["parsed"]
    assert alice.get("/api/search?q=zebra stripes").json()["results"]
