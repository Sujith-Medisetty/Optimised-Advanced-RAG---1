"""Backup and restore drill (to-do 21): a working app with people, a chat, files and a saved key is backed up, then
the data folder AND the search index are wiped; the restore must bring every part back exactly, and search must work
again without paying for a single embedding. A damaged backup must be refused before anything changes."""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from qdrant_env import settings_for
from rag.api import auth
from rag.api.server import create_app
from rag.app import build_app
from rag.backup import backup, restore, verify
from rag.config import Settings
from rag.eval.results import ResultStore
from test_api import POLICY, Scripted, events, login, says

TABLE = "region,amount\nnorth,120\nsouth,80\n"


def settings(tmp_path: Path) -> Settings:
    return Settings(_env_file=None, data_dir=tmp_path / "data", embedder="hashing", hashing_dimension=128,  # type: ignore[call-arg]
                    reranker="lexical", upload_max_mb=1, **settings_for(tmp_path))


def running(s: Settings) -> Iterator[tuple[TestClient, Any]]:
    rag = build_app(s)
    with TestClient(create_app(s, rag=rag, llm=None)) as client:
        ctx = client.app.state.ctx  # type: ignore[attr-defined]
        ctx.agent.cfg.auto_title = False
        yield client, ctx
    rag.close()


def state_of(client: TestClient, ctx: Any) -> dict[str, Any]:
    """Everything a person would notice, read through the app."""
    alice = login(client.app, "alice@x.test", "alice-pass-1")
    docs = sorted(alice.get("/api/documents").json()["documents"], key=lambda d: d["filename"])
    cid = alice.get("/api/conversations").json()["conversations"][0]["id"]
    return {
        "people": sorted(u.email for u in ctx.db.users()),
        "docs": [(d["filename"], d["status"], d["chunks"]) for d in docs],
        "files": [alice.get(f"/api/documents/{d['id']}/file").content for d in docs],
        "chat": [(m["role"], m["text"]) for m in alice.get(f"/api/conversations/{cid}").json()["messages"]],
        "search": [r["text"] for r in alice.get("/api/search?q=refund window physical goods").json()["results"]],
        "key": ctx.prefs.service_credentials(ctx.db.user_by_email("alice@x.test")[0].id),
        "runs": runs_in(ctx.settings),
    }


def runs_in(s: Settings) -> list[str]:
    store = ResultStore(s.data_dir / "eval" / "results.sqlite")
    try:
        return [r["id"] for r in store.runs()]
    finally:
        store.close()


@pytest.fixture
def world(tmp_path: Path) -> dict[str, Any]:
    s = settings(tmp_path)
    for client, ctx in running(s):
        ctx.db.add_user("alice@x.test", "Alice", auth.hash_password("alice-pass-1"), "user")
        alice = login(client.app, "alice@x.test", "alice-pass-1")
        for name, body in (("policy.md", POLICY), ("sales.csv", TABLE)):
            r = alice.post("/api/documents", files={"file": (name, body.encode())}, data={"space": "personal"})
            assert r.status_code == 202, r.text
        ctx.uploads.wait_idle()
        ctx.agent.llm = Scripted([says("Physical goods: 45 days [none]")])
        events(alice.post("/api/chat", json={"message": "refund window?"}))
        assert alice.put("/api/settings/user", json={"values": {"voyage_api_key": "alice-voyage-1111"}}).status_code == 200
        store = ResultStore(ctx.settings.data_dir / "eval" / "results.sqlite")
        store.create_run("drill", "Golden-v1", 1, {})
        store.close()
        before = state_of(client, ctx)
    app = build_app(s)
    cached = len(app.cache)  # type: ignore[arg-type]
    app.close()
    return {"s": s, "before": before, "cached": cached, "tmp": tmp_path}


def test_a_full_restore_brings_back_people_chats_files_keys_results_and_search(world: dict[str, Any]) -> None:
    s, before, tmp = world["s"], world["before"], world["tmp"]
    assert before["docs"][0][1] == "ready" and before["search"] and before["key"] and before["runs"]
    info = backup(s, tmp / "bk")
    assert {"app.db", "store.sqlite", "eval/results.sqlite", "uploads/", ".settings_key",
            ".session_secret"} <= set(info["items"])  # tables/ too, once a table was queried (a cache)
    assert (tmp / "bk").stat().st_mode & 0o077 == 0  # readable by its owner only: it holds keys and files
    assert verify(tmp / "bk") == []

    shutil.rmtree(s.data_dir)  # disaster: the data folder and the search index are both gone
    httpx.delete(f"{s.qdrant_url}/collections/{s.qdrant_collection}", timeout=30)
    restore(s, tmp / "bk")
    app = build_app(s)
    report = app.writer.reconcile()  # rebuild the index from the restored records
    assert report.missing_restored >= 1
    app.close()

    for client, ctx in running(s):
        after = state_of(client, ctx)
    assert after == before  # people, files byte for byte, the chat, search results, the saved key, test results
    again = build_app(s)
    assert len(again.cache) == world["cached"]  # type: ignore[arg-type]  # every paid vector came back
    again.close()


def test_a_damaged_backup_is_refused_before_anything_changes(world: dict[str, Any]) -> None:
    s, tmp = world["s"], world["tmp"]
    backup(s, tmp / "bk")
    copy = next((tmp / "bk" / "uploads").rglob("policy.md"))
    copy.write_bytes(copy.read_bytes().replace(b"45 days", b"99 days"))  # a bit flipped on the backup disk
    assert verify(tmp / "bk") == [f"changed: {copy.relative_to(tmp / 'bk')}"]
    live = sorted(p.relative_to(s.data_dir) for p in s.data_dir.rglob("*"))
    with pytest.raises(ValueError, match="damaged, nothing was restored"):
        restore(s, tmp / "bk", force=True)
    assert sorted(p.relative_to(s.data_dir) for p in s.data_dir.rglob("*")) == live  # untouched


def test_restoring_over_existing_state_needs_force_and_keeps_the_old_state_aside(world: dict[str, Any]) -> None:
    s, tmp = world["s"], world["tmp"]
    backup(s, tmp / "bk")
    with pytest.raises(FileExistsError, match="use force"):
        restore(s, tmp / "bk")
    (s.data_dir / "uploads" / "after-the-backup.txt").write_text("made later")
    info = restore(s, tmp / "bk", force=True)
    aside = Path(info["replaced"])
    assert (aside / "uploads" / "after-the-backup.txt").read_text() == "made later"  # moved, not deleted
    assert (aside / "app.db").exists() and not (s.data_dir / "uploads" / "after-the-backup.txt").exists()
    assert verify(tmp / "bk") == []  # restoring never changes the backup
