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
    assert put(alice, "user", max_tool_calls=5, answer_style="detailed").status_code == 200
    assert items(alice.get("/api/settings").json())["max_tool_calls"]["value"] == 5


def test_members_cannot_see_or_change_workspace_rules(stack: Any) -> None:
    alice, admin = as_user(stack, "alice"), as_user(stack, "admin")
    assert alice.get("/api/settings").json()["workspace"] is None
    assert put(alice, "workspace", signup_mode="open").status_code == 400
    assert put(admin, "workspace", signup_mode="open").status_code == 200
    assert items(admin.get("/api/settings").json(), "workspace")["signup_mode"]["value"] == "open"
    # no shared keys: whoever asks pays with their own. The one exception is Langfuse, the workspace's own monitoring
    # (one project for every answer, admins only): no answer is paid with it
    assert not any((k.endswith("_api_key") or k.endswith("_key")) and not k.startswith("langfuse_")
                   for k in items(admin.get("/api/settings").json(), "workspace"))
    assert put(admin, "workspace", voyage_api_key=SECRET).status_code == 400  # keys are personal, not workspace-wide


# ---------------------------------------------------------------------------------- which model
def test_chat_runs_only_on_the_askers_own_model_key_never_anyone_elses(stack: Any) -> None:
    _, ctx = stack
    built: list[tuple[str, str]] = []

    def factory(setup: Any, name: str | None) -> Scripted:
        built.append((setup.api_key, name or setup.model))
        return Scripted([says("answered")])

    ctx.agent.factory = factory
    alice, bob, admin = as_user(stack, "alice"), as_user(stack, "bob"), as_user(stack, "admin")

    def final(c: Any) -> dict[str, Any]:
        return next(e for e in events(c.post("/api/chat", json={"message": "hello"})) if e["type"] == "final")

    assert final(alice)["mode"] == "no_model"  # nobody has a model yet
    assert "Settings" in alice.get("/api/me").json()["model_hint"]
    put(bob, "user", api_key=SECRET, model_name="bobs-model")
    me = bob.get("/api/me").json()
    assert me["llm"] and me["model"] == "bobs-model"
    assert final(bob)["text"] == "answered" and built[-1] == (SECRET, "bobs-model")
    assert final(alice)["mode"] == "no_model"  # Bob's key is not shared with Alice ...
    assert final(admin)["mode"] == "no_model"  # ... nor with an admin: admins bring their own, too


def test_a_persons_preferences_reach_the_agent(stack: Any) -> None:
    _, ctx = stack
    seen: list[Any] = []
    ctx.agent.factory = lambda setup, name: (seen.append((setup, name)), Scripted([says("ok")]))[1]
    bob = as_user(stack, "bob")
    put(bob, "user", api_key=SECRET, model_name="main", compaction_model="small", max_tool_calls=3, answer_style="detailed",
        price_in=3, price_out=15)
    final = next(e for e in events(bob.post("/api/chat", json={"message": "hi"})) if e["type"] == "final")
    setup = seen[0][0]
    assert (setup.max_tool_calls, setup.answer_style, setup.price_in) == (3, "detailed", 3.0)
    assert [n for _, n in seen] == [None, "small"]  # a second, smaller model is built for summaries
    assert final["usage"]["cost_usd"] is not None


def test_a_summary_by_the_summary_model_makes_the_answers_cost_unknown(stack: Any) -> None:
    """G9: the prices set are the main model's; a summary written by the summary model was priced at them."""
    _, ctx = stack
    ctx.agent.factory = lambda setup, name: Scripted([says("the summary" if name == "small" else "an answer")])
    bob = as_user(stack, "bob")
    put(bob, "user", api_key=SECRET, model_name="main", compaction_model="small", context_budget=4000,
        price_in=3, price_out=15)
    cid, costs, folded = None, [], []
    for i in range(1, 5):
        evs = events(bob.post("/api/chat", json={"message": f"q{i} " + "x" * 7000, "conversation_id": cid}))
        cid = evs[0]["id"]
        costs.append(next(e for e in evs if e["type"] == "final")["usage"]["cost_usd"])
        folded.append(any(e["type"] == "compacted" for e in evs))
    first = folded.index(True)
    assert all(c is not None for c in costs[:first]), "answers without a summary keep their cost"
    assert costs[first] is None, "a summary by another model, whose price is not known, makes the cost unknown"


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


# ------------------------------------------------------------------------- no code folders any more
def test_code_folder_settings_were_removed(stack: Any) -> None:
    _, ctx = stack
    admin = as_user(stack, "admin")
    for key, value in (("code_roots", [str(ctx.settings.data_dir.parent)]), ("code_access", "everyone")):
        r = put(admin, "workspace", **{key: value})
        assert r.status_code == 400 and "Unknown setting" in r.text, key
    assert not hasattr(ctx.rag, "code") and not hasattr(ctx.settings, "code_roots")


# ------------------------------------------------------------------- everyone brings their own keys
def test_old_shared_keys_move_to_the_first_admin_and_are_no_longer_shared(stack: Any) -> None:
    _, ctx = stack
    admin, alice = as_user(stack, "admin"), as_user(stack, "alice")
    ctx.db.put_setting("workspace", "shared_api_key", ctx.prefs.box.seal(SECRET), True, "x")
    ctx.db.put_setting("workspace", "shared_model", "team-model", False, "x")
    ctx.db.put_setting("workspace", "voyage_api_key", ctx.prefs.box.seal("voyage-key-12345678"), True, "x")
    assert sorted(ctx.prefs.migrate_legacy()) == ["api_key", "model_name", "voyage_api_key"]
    assert ctx.db.get_setting("workspace", "shared_api_key") is None
    assert admin.get("/api/me").json()["model"] == "team-model"  # the person who entered them keeps them
    assert alice.get("/api/me").json()["model"] is None and not alice.get("/api/me").json()["llm"]
    assert items(admin.get("/api/settings").json())["voyage_api_key"]["set"]
    assert not items(alice.get("/api/settings").json())["voyage_api_key"]["set"]


def test_service_keys_are_personal_and_a_call_uses_the_callers_key(stack: Any) -> None:
    import httpx

    from rag import credentials
    from rag.embedding.voyage import VoyageEmbedder
    from rag.interfaces import EmbeddingError

    _, ctx = stack
    alice, bob = as_user(stack, "alice"), as_user(stack, "bob")
    put(alice, "user", voyage_api_key="alice-voyage-1111")
    put(bob, "user", voyage_api_key="bob-voyage-2222")
    assert ctx.prefs.service_credentials(ctx.db.user_by_email("alice@x.test")[0].id) == {
        "voyage_api_key": "alice-voyage-1111"}
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["authorization"])
        return httpx.Response(200, json={"data": [{"embedding": [0.1, 0.2]}], "usage": {"total_tokens": 1}})

    emb = VoyageEmbedder("", "voyage-x", dimension=2, defer_key=True,
                         client=httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(EmbeddingError, match="Settings"):
        emb.embed_query("hi")  # nobody's key: it says what to do and sends nothing
    assert seen == []
    with credentials.using(ctx.prefs.service_credentials(ctx.db.user_by_email("bob@x.test")[0].id)):
        emb.embed_query("hi")
    with credentials.using(ctx.prefs.service_credentials(ctx.db.user_by_email("alice@x.test")[0].id)):
        emb.embed_query("hi")
    assert seen == ["Bearer bob-voyage-2222", "Bearer alice-voyage-1111"]


def test_uploads_need_the_uploaders_own_key_when_the_workspace_uses_voyage(stack: Any) -> None:
    _, ctx = stack
    alice = as_user(stack, "alice")
    ctx.prefs.policy = ctx.prefs.policy.model_copy(update={"embedder": "voyage"})
    me = alice.get("/api/me").json()
    assert [m["key"] for m in me["missing_keys"]] == ["voyage_api_key", "llamaparse_api_key"]
    r = alice.post("/api/documents", files={"file": ("a.md", b"# hi\n\ntext here is long enough")},
                   data={"space": "personal"})
    assert r.status_code == 400 and "Voyage API key" in r.json()["detail"]
    put(alice, "user", voyage_api_key="alice-voyage-1111")
    # markdown needs no LlamaParse key, a PDF does (and says so)
    assert [m["key"] for m in alice.get("/api/me").json()["missing_keys"]] == ["llamaparse_api_key"]
    pdf = alice.post("/api/documents", files={"file": ("a.pdf", b"%PDF-1.4")}, data={"space": "personal"})
    assert pdf.status_code == 400 and "LlamaParse API key" in pdf.json()["detail"]
    put(alice, "user", llamaparse_api_key="alice-llama-3333")
    assert alice.get("/api/me").json()["missing_keys"] == []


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


def test_the_app_starts_with_no_service_key_at_all_and_learns_the_size_once(tmp_path: Path) -> None:
    from rag.app import build_embedder, known_dimension
    from rag.config import Settings
    from rag.interfaces import EmbeddingError

    s = Settings(_env_file=None, data_dir=tmp_path, embedder="voyage", voyage_embed_model="voyage-x",  # type: ignore[call-arg]
                 voyage_api_key="")
    emb = build_embedder(s, deferred=True)
    with pytest.raises(EmbeddingError, match="Settings"):
        emb.dimension  # noqa: B018 - nothing known yet and nobody's key to ask with
    (tmp_path / ".embed_dimension").write_text(json.dumps({"model": "voyage-x", "dimension": 1024}))
    assert build_embedder(s, deferred=True).dimension == 1024 and known_dimension(s) == 1024
    with pytest.raises(ValueError, match="needs an API key"):
        build_embedder(s)  # the command line still wants a key of its own


# ------------------------------------------------------------- parsing, embedding, reranking, search
def test_workspace_config_settings_apply_live_and_are_admin_only(stack: Any) -> None:
    _, ctx = stack
    admin, alice = as_user(stack, "admin"), as_user(stack, "alice")
    assert put(alice, "workspace", search_top_k=3).status_code == 400
    r = put(admin, "workspace", search_top_k=3, llamaparse_tier="agentic", secrets_action="skip",
            parser_managed_max_pages=40, search_dense_weight=1.5, chunk_target_tokens=300)
    assert r.status_code == 200, r.text
    s = ctx.rag.settings
    assert (s.search_top_k, s.llamaparse_tier, s.secrets_action) == (3, "agentic", "skip")
    assert s.parser_managed_max_pages == 40 and s.search_dense_weight == 1.5
    assert ctx.rag.searcher.config.top_k == 3 and ctx.rag.searcher.config.dense_weight == 1.5
    assert ctx.rag.ingest.chunker.target_tokens == 300 if hasattr(ctx.rag.ingest.chunker, "target_tokens") else True
    view = items(admin.get("/api/settings").json(), "workspace")
    assert view["search_top_k"]["value"] == 3 and view["llamaparse_tier"]["value"] == "agentic"
    assert set(view["llamaparse_tier"]["choices"]) == {"fast", "cost_effective", "agentic", "agentic_plus"}
    assert view["llamaparse_tier"]["labels"]["agentic_plus"] and view["embedder"]["reindex"] is True
    assert not any(k.startswith("azure_") or k in ("parser_default", "parser_hard") for k in view)
    assert s.parser_default == "llamaparse"  # the web app reads documents with LlamaParse only
    put(admin, "workspace", llamaparse_tier="", search_top_k="")  # clearing returns to the built-in defaults
    assert ctx.rag.settings.llamaparse_tier == "cost_effective" and ctx.rag.settings.search_top_k == 8


def test_bad_workspace_values_are_refused_and_nothing_is_left_half_saved(stack: Any) -> None:
    _, ctx = stack
    admin = as_user(stack, "admin")
    for bad in ({"search_top_k": 0}, {"search_top_k": 2.5}, {"llamaparse_tier": "turbo"},
                {"azure_docintel_endpoint": "ftp://x"}, {"parser_default": "azure"}, {"search_top_k": "nan"},
                {"search_min_rerank_score": "inf"}):
        assert put(admin, "workspace", **bad).status_code == 400, bad
    before = items(admin.get("/api/settings").json(), "workspace")["embedder"]["value"]
    r = admin.put("/api/settings/workspace", json={"values": {"embedder": "voyage"}, "confirm_reindex": True})
    # (voyage needs a model and a key, so it cannot be built)
    assert r.status_code == 400 and "Not saved" in r.json()["detail"]
    assert items(admin.get("/api/settings").json(), "workspace")["embedder"]["value"] == before
    assert ctx.rag.settings.embedder == "hashing" and not ctx.rag.reindex_pending  # the running app was not touched
    assert put(admin, "workspace", llamaparse_tier="fast").status_code == 200
    assert ctx.rag.settings.llamaparse_tier == "fast"
    # a tiny decimal is stored in exponent form ("5e-05"): it must come back as that number, not as 0
    assert put(admin, "workspace", search_min_rerank_score=0.00005).status_code == 200
    assert ctx.rag.settings.search_min_rerank_score == 0.00005


def test_changing_the_embedding_model_asks_first_then_re_embeds_every_file(stack: Any) -> None:
    _, ctx = stack
    admin, alice = as_user(stack, "admin"), as_user(stack, "alice")
    upload(admin, ctx, "refunds.md", POLICY, "company")
    upload(alice, ctx, "mine.md", SALARY_NOTE)
    old_collection, old_identity = ctx.rag.collection, ctx.rag.identity
    first = put(admin, "workspace", hashing_dimension=256)
    assert first.status_code == 409 and "2 file(s)" in first.json()["detail"]  # asks, spends nothing
    assert ctx.rag.identity == old_identity and ctx.rag.settings.hashing_dimension == 128
    assert items(admin.get("/api/settings").json(), "workspace")["hashing_dimension"]["value"] == 128  # not saved
    done = admin.put("/api/settings/workspace", json={"values": {"hashing_dimension": 256}, "confirm_reindex": True})
    assert done.status_code == 200 and done.json()["reindexed"] == 2
    ctx.uploads.wait_idle()
    assert ctx.rag.identity != old_identity and ctx.rag.collection != old_collection and not ctx.rag.reindex_pending
    assert all(d["status"] == "ready" and d["chunks"] > 0 for d in admin.get("/api/documents").json()["documents"])
    hits = admin.get("/api/search?q=refund window physical goods").json()
    assert hits["results"] and "45 days" in json.dumps(hits)  # search works again, on the new index
    assert ctx.rag.searcher._embedder.dimension == 256
    if ctx.rag.settings.index_backend == "qdrant":  # the old collection (a copy of every file) is deleted
        from qdrant_client import QdrantClient
        client = QdrantClient(url=str(ctx.rag.settings.qdrant_url))
        assert not client.collection_exists(old_collection)
        client.close()


def test_a_change_is_refused_while_files_are_still_being_processed(stack: Any) -> None:
    _, ctx = stack
    admin = as_user(stack, "admin")
    upload(admin, ctx, "refunds.md", POLICY, "company")
    ctx.uploads.busy = lambda: 1  # type: ignore[method-assign]
    r = admin.put("/api/settings/workspace", json={"values": {"hashing_dimension": 256}, "confirm_reindex": True})
    assert r.status_code == 400 and "still being processed" in r.json()["detail"]
    assert ctx.rag.settings.hashing_dimension == 128


SALARY_NOTE = "# My note\n\nSenior engineers earn between 70,000 and 92,000 EUR.\n"


def test_an_openai_compatible_key_without_a_server_url_is_never_sent_to_openai(stack: Any) -> None:
    from rag.api.models import LLMError, build_chat_model, endpoint_host, explain_error, list_models

    admin = as_user(stack, "admin")
    put(admin, "user", model_provider="openai_compatible", api_key=SECRET, model_name="MiniMax-M3.1-Flash")
    me = admin.get("/api/me").json()
    assert not me["llm"] and "server URL" in me["model_hint"]  # chat is not offered, and it says why
    assert admin.post("/api/settings/models", json={}).status_code == 400
    put(admin, "user", base_url="https://api.minimax.io/v1")
    assert admin.get("/api/me").json()["llm"]
    with pytest.raises(LLMError, match="server URL"):
        list_models("openai_compatible", SECRET, "")

    class Rejected(Exception):
        status_code = 401

    assert "api.minimax.io" in explain_error(Rejected(), endpoint_host("openai_compatible", "https://api.minimax.io/v1"))
    assert SECRET not in explain_error(Rejected(SECRET), "api.minimax.io")
    assert build_chat_model and endpoint_host("openai", "") == "api.openai.com"


def test_an_answer_cut_off_by_the_output_limit_says_so(stack: Any) -> None:
    from langchain_core.messages import AIMessageChunk

    from rag.api.agent import was_cut_off

    assert was_cut_off(AIMessageChunk(content="x", response_metadata={"finish_reason": "length"}))
    assert was_cut_off(AIMessageChunk(content="x", response_metadata={"stop_reason": "max_tokens"}))
    assert not was_cut_off(AIMessageChunk(content="x", response_metadata={"finish_reason": "stop"}))
    assert not was_cut_off(AIMessageChunk(content="x"))


def test_cohere_is_not_offered_in_the_web_app(stack: Any) -> None:
    admin = as_user(stack, "admin")
    view = admin.get("/api/settings").json()
    assert "cohere_api_key" not in items(view) and "cohere_rerank_model" not in items(view, "workspace")
    assert "cohere" not in items(view, "workspace")["reranker"]["choices"]
    assert put(admin, "workspace", reranker="cohere").status_code == 400


def test_thinking_effort_is_sent_only_to_minimax_and_only_when_chosen() -> None:
    from rag.api.models import build_chat_model, effort_body
    from rag.api.settings import ModelSetup

    mm = "https://api.minimax.io/v1"
    low = ModelSetup("openai_compatible", "MiniMax-M3.1-Flash", "sk-test-key", mm, thinking_effort="low")
    assert effort_body(low) == {"reasoning_effort": "low"}
    assert effort_body(ModelSetup("openai_compatible", "m", "k", mm)) is None, "default: the model keeps its own"
    other = ModelSetup("openai_compatible", "m", "k", "https://api.deepseek.com", thinking_effort="low")
    assert effort_body(other) is None, "another server might refuse a field it does not know"
    assert effort_body(ModelSetup("openai", "gpt", "k", "", thinking_effort="low")) is None
    chat = build_chat_model(low)
    assert chat.extra_body == {"reasoning_effort": "low"}  # type: ignore[attr-defined]
    off = ModelSetup("openai_compatible", "DeepSeek-Flash", "sk-test-key", mm, thinking_effort="none")
    assert effort_body(off) == {"reasoning_effort": "none"}, "off is sent as MiniMax's 'none'"
    assert build_chat_model(ModelSetup("openai_compatible", "m", "k", mm)).extra_body is None  # type: ignore[attr-defined]


def test_only_deepseek_flash_and_minimax_m3_through_minimax_may_skip_thinking() -> None:
    from rag.api.models import can_skip_thinking
    from rag.api.settings import ModelSetup

    mm = "https://api.minimax.io/v1"
    assert can_skip_thinking(ModelSetup("openai_compatible", "DeepSeek-Flash", "k", mm))
    assert can_skip_thinking(ModelSetup("openai_compatible", "MiniMax-M3", "k", mm))
    assert not can_skip_thinking(ModelSetup("openai_compatible", "MiniMax-M3.1-Flash", "k", mm)), "always thinks"
    assert not can_skip_thinking(ModelSetup("openai_compatible", "MiniMax-M4", "k", mm)), "always thinks"
    assert not can_skip_thinking(ModelSetup("openai_compatible", "DeepSeek-Flash", "k", "https://api.deepseek.com"))
    assert not can_skip_thinking(ModelSetup("anthropic", "claude-sonnet-5-5", "k", ""))


def test_thinking_off_is_offered_for_answers_but_never_for_the_judge() -> None:
    from rag.api.settings import SPECS
    from rag.eval import setups

    by_key = {s.key: s for s in SPECS}
    assert "none" in by_key["thinking_effort"].choices and "none" in setups.BY_KEY["thinking_effort"].choices
    assert "none" not in by_key["judge_thinking_effort"].choices


def test_the_judge_lists_models_with_its_own_key_or_else_the_answering_ones(stack: Any,
                                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    import rag.api.server as server

    seen: list[tuple[str, str, str]] = []
    monkeypatch.setattr(server, "list_models", lambda p, k, u: seen.append((p, k, u)) or [f"{p}-model"])
    admin = as_user(stack, "admin")
    put(admin, "user", model_provider="anthropic", api_key="answer-key-123456")
    assert admin.post("/api/settings/models", json={"judge": True}).json()["models"] == ["anthropic-model"]
    put(admin, "user", judge_provider="openai", judge_api_key="judge-key-123456")
    assert admin.post("/api/settings/models", json={"judge": True}).json()["models"] == ["openai-model"]
    assert admin.post("/api/settings/models", json={}).json()["models"] == ["anthropic-model"]
    assert [k for _, k, _ in seen] == ["answer-key-123456", "judge-key-123456", "answer-key-123456"]
