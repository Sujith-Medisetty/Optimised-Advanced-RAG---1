"""Settings kept in the database: keys people bring (encrypted, masked, revealed only by their owner), the model each
person's chat runs on, workspace credentials and code folders, and long-conversation compaction."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from rag.api.vault import SecretBox, VaultError, load_box, mask
from test_api import (
    POLICY,
    Scripted,
    ToolCall,
    as_user,
    calls,
    events,
    says,
    upload,
)

SECRET = "sk-" "ant-api03-THIS-IS-A-FAKE-KEY-1234"


def put(c: Any, scope: str, **values: Any) -> Any:
    return c.put(f"/api/settings/{scope}", json={"values": values})


def items(view: dict[str, Any], group: str = "user") -> dict[str, Any]:
    return {i["key"]: i for i in view[group]}


# ------------------------------------------------------------------------------------------ vault
def test_the_vault_round_trips_and_a_wrong_key_cannot_open_it(tmp_path: Path) -> None:
    box = load_box("", tmp_path)
    sealed = box.seal(SECRET)
    assert SECRET not in sealed and box.open(sealed) == SECRET
    assert load_box("", tmp_path).open(sealed) == SECRET  # the generated key is kept
    assert oct((tmp_path / ".settings_key").stat().st_mode & 0o777) == "0o600"
    with pytest.raises(VaultError):
        SecretBox(b"another key").open(sealed)
    assert mask(SECRET) == "…1234" and mask("short") == "••••"


# ------------------------------------------------------------------------------- secrets at rest
def test_a_saved_key_is_encrypted_masked_and_only_the_owner_can_reveal_it(stack: Any) -> None:
    _, ctx = stack
    alice, bob = as_user(stack, "alice"), as_user(stack, "bob")
    r = put(alice, "user", api_key=SECRET, model_provider="anthropic", model_name="claude-test")
    assert r.status_code == 200 and SECRET not in r.text  # never echoed back
    view = alice.get("/api/settings").json()
    key = items(view)["api_key"]
    assert key["set"] and key["hint"] == "…1234" and "value" not in key and SECRET not in json.dumps(view)
    raw = sqlite3.connect(ctx.settings.data_dir / "app.db").execute("SELECT value FROM app_settings").fetchall()
    assert raw and not any(SECRET in v[0] for v in raw)  # on disk it is sealed
    assert alice.post("/api/settings/reveal", json={"scope": "user", "key": "api_key"}).json() == {"value": SECRET}
    # Bob has his own, separate settings: he sees nothing of Alice's and cannot reveal it
    assert not items(bob.get("/api/settings").json())["api_key"]["set"]
    assert bob.post("/api/settings/reveal", json={"scope": "user", "key": "api_key"}).status_code == 400
    assert put(alice, "user", api_key="").status_code == 200  # empty clears it
    assert not items(alice.get("/api/settings").json())["api_key"]["set"]


def test_settings_need_a_session_and_the_csrf_header_and_reject_bad_values(stack: Any) -> None:
    from fastapi.testclient import TestClient

    anon = TestClient(stack[0].app)
    assert anon.get("/api/settings").status_code == 401
    alice = as_user(stack, "alice")
    assert alice.put("/api/settings/user", json={"values": {}}, headers={"X-Requested-With": ""}).status_code == 403
    assert put(alice, "user", nonsense="x").status_code == 400
    assert put(alice, "user", max_tool_calls=999).status_code == 400
    assert put(alice, "user", answer_style="rude").status_code == 400
    assert put(alice, "user", model_provider="openai_compatible").status_code == 400  # admins only
    assert put(alice, "user", base_url="http://x.test").status_code == 400
    assert put(alice, "user", model_name="x\ny").status_code == 400
    assert put(alice, "user", max_tool_calls=5, answer_style="concise").status_code == 200
    assert items(alice.get("/api/settings").json())["max_tool_calls"]["value"] == 5


def test_members_cannot_see_or_change_workspace_settings(stack: Any) -> None:
    alice, admin = as_user(stack, "alice"), as_user(stack, "admin")
    assert alice.get("/api/settings").json()["workspace"] is None
    assert put(alice, "workspace", voyage_api_key=SECRET).status_code == 400
    assert alice.post("/api/settings/reveal", json={"scope": "workspace", "key": "voyage_api_key"}).status_code == 400
    assert put(admin, "workspace", voyage_api_key=SECRET).status_code == 200
    assert items(admin.get("/api/settings").json(), "workspace")["voyage_api_key"]["hint"] == "…1234"
    assert alice.post("/api/settings/models", json={"scope": "workspace"}).status_code == 403


# ---------------------------------------------------------------------------------- which model
def test_chat_uses_the_persons_own_model_then_the_workspace_one_then_says_so(stack: Any) -> None:
    _, ctx = stack
    built: list[tuple[str, str]] = []

    def factory(setup: Any, name: str | None) -> Scripted:
        built.append((setup.source, name or setup.model))
        return Scripted([says(f"answered by {setup.source}")])

    ctx.agent.factory = factory
    alice, bob, admin = as_user(stack, "alice"), as_user(stack, "bob"), as_user(stack, "admin")

    def final(c: Any) -> dict[str, Any]:
        return next(e for e in events(c.post("/api/chat", json={"message": "hello"})) if e["type"] == "final")

    assert final(alice)["mode"] == "no_model"  # nobody has a model yet
    assert "Settings" in alice.get("/api/me").json()["model_hint"]
    put(bob, "user", api_key=SECRET, model_name="bobs-model")
    me = bob.get("/api/me").json()
    assert me["llm"] and me["model"] == "bobs-model" and me["model_source"] == "you"
    assert final(bob)["text"] == "answered by you" and built[-1] == ("you", "bobs-model")
    assert final(alice)["mode"] == "no_model"  # Bob's key is not shared with Alice
    put(admin, "workspace", shared_api_key="shared-key-abcdefgh", shared_model="team-model")
    assert alice.get("/api/me").json()["model_source"] == "workspace"
    assert final(alice)["text"] == "answered by workspace" and built[-1] == ("workspace", "team-model")
    put(admin, "workspace", shared_enabled=False)
    assert final(alice)["mode"] == "no_model" and final(bob)["text"] == "answered by you"


def test_a_persons_preferences_reach_the_agent(stack: Any) -> None:
    _, ctx = stack
    seen: list[Any] = []
    ctx.agent.factory = lambda setup, name: (seen.append((setup, name)), Scripted([says("ok")]))[1]
    bob = as_user(stack, "bob")
    put(bob, "user", api_key=SECRET, model_name="main", compaction_model="small", max_tool_calls=3, answer_style="concise",
        price_in=3, price_out=15)
    final = next(e for e in events(bob.post("/api/chat", json={"message": "hi"})) if e["type"] == "final")
    setup = seen[0][0]
    assert (setup.max_tool_calls, setup.answer_style, setup.price_in) == (3, "concise", 3.0)
    assert [n for _, n in seen] == [None, "small"]  # a second, smaller model is built for summaries
    assert final["usage"]["cost_usd"] is not None


def test_a_rejected_key_is_reported_without_leaking_it(stack: Any) -> None:
    _, ctx = stack

    class Rejected(Exception):
        status_code = 401

    ctx.agent.factory = lambda setup, name: Scripted([lambda m, a: Rejected(f"bad key {setup.api_key}")])
    bob = as_user(stack, "bob")
    put(bob, "user", api_key=SECRET, model_name="m")
    r = bob.post("/api/chat", json={"message": "hi"})
    err = next(e for e in events(r) if e["type"] == "error")
    assert "API key" in err["message"] and SECRET not in r.text


# ------------------------------------------------------------------------------------ code folders
def test_admins_add_code_folders_from_the_ui_and_the_assistant_can_use_them(stack: Any, tmp_path: Path) -> None:
    _, ctx = stack
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "pay.py").write_text("def refund(order):\n    return order.total\n")
    admin, alice = as_user(stack, "admin"), as_user(stack, "alice")
    assert ctx.rag.code is None
    for bad in ("relative/path", "/definitely/not/here", str(repo / "pay.py"), "/", "/etc", "/private/etc",
                str(Path.home()), str(ctx.settings.data_dir), str(ctx.settings.data_dir.parent)):
        assert put(admin, "workspace", code_roots=[bad]).status_code == 400, bad
    assert put(alice, "workspace", code_roots=[str(repo)]).status_code == 400  # members cannot
    assert put(admin, "workspace", code_roots=[str(repo)]).status_code == 200
    assert ctx.rag.code is not None  # live, no restart
    assert admin.get("/api/overview").json()["repos"] and alice.get("/api/overview").json()["repos"] == []
    out = ctx.rag.code and ctx.agent.cfg.code_enabled
    assert out
    put(admin, "workspace", code_access="everyone")
    assert alice.get("/api/overview").json()["repos"]
    put(admin, "workspace", code_roots=[])
    assert ctx.rag.code is None and not ctx.agent.cfg.code_enabled


# --------------------------------------------------------------------------- environment import
def test_env_keys_can_be_moved_into_the_encrypted_settings(stack: Any) -> None:
    _, ctx = stack
    ctx.prefs.env = ctx.prefs.env.model_copy(update={"voyage_api_key": SECRET})
    admin, alice = as_user(stack, "admin"), as_user(stack, "alice")
    assert alice.post("/api/settings/import-environment").status_code == 403
    assert items(admin.get("/api/settings").json(), "workspace")["voyage_api_key"]["source"] == "environment"
    r = admin.post("/api/settings/import-environment")
    assert r.json()["moved"] == ["voyage_api_key"] and SECRET not in r.text
    assert items(admin.get("/api/settings").json(), "workspace")["voyage_api_key"]["source"] == "saved"


# ------------------------------------------------------------------ streaming and compaction
def test_the_answer_streams_in_several_pieces(stack: Any) -> None:
    _, ctx = stack
    ctx.agent.llm = Scripted([says("Physical goods can be returned within 45 days.")])
    evs = events(as_user(stack, "alice").post("/api/chat", json={"message": "refunds?"}))
    deltas = [e["text"] for e in evs if e["type"] == "delta"]
    assert len(deltas) > 1 and "".join(deltas) == "Physical goods can be returned within 45 days."


def test_long_conversations_are_summarised_and_the_summary_is_reused(stack: Any) -> None:
    _, ctx = stack
    ctx.agent.cfg.context_budget = 200  # tokens: tiny, so a few messages trigger it
    long = "x" * 600
    ctx.agent.llm = fake = Scripted([says("a1"), says("a2"), says("a3"),
                                     says("SUMMARY: refunds discussed"),  # the compaction call
                                     says("a4"), says("a5")])
    alice = as_user(stack, "alice")
    cid = None
    for i in range(1, 4):
        evs = events(alice.post("/api/chat", json={"message": f"q{i} {long}", "conversation_id": cid}))
        cid = evs[0]["id"]
        assert not any(e["type"] == "compacted" for e in evs[:-1]) or i > 1
    evs = events(alice.post("/api/chat", json={"message": "q4 now", "conversation_id": cid}))
    assert any(e["type"] == "compacted" and e["folded"] >= 1 for e in evs)
    assert [e["action"] for e in evs if e["type"] == "model_call"] == ["summary", "answer"]
    last = fake.seen[-1]  # what the answering model was sent: only the recent messages, not all of the long ones
    assert sum(1 for m in last if isinstance(m["content"], str) and long in m["content"]) < 3
    summary, upto = ctx.db.conversation_summary(cid)
    assert summary == "SUMMARY: refunds discussed" and upto > 0
    assert next(e for e in evs if e["type"] == "final")["usage"]["model_calls"] == 2
    ctx.agent.cfg.context_budget = 100_000  # roomy again: nothing more to fold, the saved summary is just reused
    again = events(alice.post("/api/chat", json={"message": "q5", "conversation_id": cid}))
    assert [e["action"] for e in again if e["type"] == "model_call"] == ["answer"]
    assert not any(isinstance(m["content"], str) and m["content"].startswith("q1 ") for m in fake.seen[-1])


def test_the_loop_is_a_langgraph_graph_over_langchain_models() -> None:
    import langgraph  # noqa: F401
    from langchain_core.language_models.chat_models import BaseChatModel

    from rag.api import agent

    assert agent.StateGraph.__module__.startswith("langgraph") and issubclass(agent.BaseChatModel, BaseChatModel)
    assert ToolCall and calls and upload and POLICY  # (helpers imported for the other tests)


def test_the_app_starts_without_a_saved_embedding_key_and_asks_for_it(tmp_path: Path) -> None:
    from rag.app import KeylessEmbedder, build_embedder, remember_dimension
    from rag.config import Settings
    from rag.interfaces import EmbeddingError

    s = Settings(_env_file=None, data_dir=tmp_path, embedder="voyage", voyage_embed_model="voyage-x",  # type: ignore[call-arg]
                 voyage_api_key="")
    with pytest.raises(ValueError, match="First start"):
        build_embedder(s)  # nothing known about the vector size yet
    (tmp_path / ".embed_dimension").write_text(json.dumps({"model": "voyage-x", "dimension": 1024}))
    emb = build_embedder(s)
    assert isinstance(emb, KeylessEmbedder) and emb.dimension == 1024
    with pytest.raises(EmbeddingError, match="Settings"):
        emb.embed_query("x")
    (tmp_path / ".embed_dimension").write_text(json.dumps({"model": "other-model", "dimension": 8}))
    with pytest.raises(ValueError):
        build_embedder(s)  # a size learned for another model is not trusted
    remember_dimension(s, emb)  # a keyless stand-in never overwrites what was learned
    assert json.loads((tmp_path / ".embed_dimension").read_text())["dimension"] == 8
