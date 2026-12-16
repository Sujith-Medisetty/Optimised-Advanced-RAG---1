"""Every setting in the web app does something. Each is set the way a person would (through the API), then the code that
USES it is looked at, not just the stored value: a setting that saves but changes nothing is a bug."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from rag.api.settings import SPECS
from rag.tools import Tools
from test_api import H, Scripted, as_user, events, says, upload

WORDS = ("zebra stripes herd savanna grass water river dusk dawn " * 12).strip()
LONG = "# Zebras\n\n" + "\n\n".join(f"## Part {i}\n\n{WORDS} part{i}." for i in range(8))


def put(c: Any, scope: str, **values: Any) -> Any:
    return c.put(f"/api/settings/{scope}", json={"values": values})


# What each workspace setting must change in the running app: (new value, how to see it was used).
WORKSPACE: dict[str, tuple[Any, Any]] = {
    "search_top_k": (3, lambda c: c.rag.searcher.config.top_k == 3),
    "search_keep_percent": (45, lambda c: c.rag.searcher.config.keep_share == 0.45),
    "search_min_results": (2, lambda c: c.rag.searcher.config.min_results == 2),
    "search_candidates": (45, lambda c: c.rag.searcher.config.candidates == 45),
    "search_rerank_candidates": (21, lambda c: c.rag.searcher.config.rerank_candidates == 21),
    "search_dense_weight": (1.7, lambda c: c.rag.searcher.config.dense_weight == 1.7),
    "search_sparse_weight": (0.4, lambda c: c.rag.searcher.config.sparse_weight == 0.4),
    "search_expand": (2, lambda c: c.rag.searcher.config.expand == 2),
    "search_group_duplicates": (False, lambda c: c.rag.searcher.config.group_duplicates is False),
    "search_min_rerank_score": (0.25, lambda c: c.rag.searcher.config.min_rerank_score == 0.25),
    "chunk_target_tokens": (200, lambda c: c.rag.ingest.chunker.target_tokens == 200),
    "chunk_max_tokens": (900, lambda c: c.rag.ingest.chunker.max_tokens == 900),
    "chunk_min_tokens": (50, lambda c: c.rag.ingest.chunker.min_tokens == 50),
    "secrets_action": ("skip", lambda c: c.rag.settings.secrets_action == "skip" and c.rag.router._upload_blocker is not None),
    "parser_managed_max_pages": (25, lambda c: c.rag.router._cfg.managed_max_pages == 25),
    "parser_price_per_page": (0.003, lambda c: c.rag.settings.parser_price_per_page == 0.003),
    "llamaparse_tier": ("agentic", lambda c: c.rag.settings.llamaparse_tier == "agentic"
                        and getattr(c.rag.router._parsers.get("llamaparse"), "_tier", "agentic") == "agentic"),
    "reranker": ("none", lambda c: c.rag.searcher._reranker is None),
    "voyage_rerank_model": ("rerank-2.5-lite", lambda c: c.rag.settings.voyage_rerank_model == "rerank-2.5-lite"),
    "embed_max_rpm": (90, lambda c: type(c.rag.embedder).__name__ == "RateLimitedEmbedder"),
    "agent_skip_seen_passages": (True, lambda c: c.agent.cfg.skip_seen_passages is True),
    "agent_first_search": (True, lambda c: c.agent.cfg.first_search is True),
    "agent_check_citations": (True, lambda c: c.agent.cfg.check_citations is True),
    "mask_personal_ids": (False, lambda c: c.agent.cfg.mask_ids is False),  # on by default: turning it off is the change
    "voyage_rerank_price_per_mtok": (0.05, lambda c: c.rag.settings.voyage_rerank_price_per_mtok == 0.05),
    "voyage_embed_price_per_mtok": (0.06, lambda c: c.rag.settings.voyage_embed_price_per_mtok == 0.06
                                    and c.rag.writer.embed_price_per_mtok == 0.06),  # uploads show their cost too
    "voyage_batch_size": (16, lambda c: c.rag.settings.voyage_batch_size == 16),  # used when the embedder is Voyage
    "member_storage_mb": (7, lambda c: c.uploads.quota_mb == 7),
    "signup_mode": ("open", lambda c: c.prefs.workspace_value("signup_mode") == "open"),
    "member_questions_per_day": (3, lambda c: c.prefs.workspace_value("member_questions_per_day") == 3),
    "member_tokens_per_day": (5000, lambda c: c.prefs.workspace_value("member_tokens_per_day") == 5000),
}
# changing these re-embeds every file: asked first, so tested apart (see test_the_embedding_settings_...)
REINDEX = {"embedder", "voyage_embed_model", "voyage_output_dimension", "hashing_dimension"}
# settings covered by their own tests instead: Langfuse (test_tracing.py: saving it switches the tracer on and off)
SEPARATE: set[str] = {"langfuse_enabled", "langfuse_base_url", "langfuse_public_key", "langfuse_secret_key",
                      "langfuse_send_text"}


def test_every_workspace_setting_has_a_check_here() -> None:
    """A new setting must come with proof that it works: add it to WORKSPACE (or one of the exceptions)."""
    keys = {s.key for s in SPECS if s.scope == "workspace"}
    assert keys == set(WORKSPACE) | REINDEX | SEPARATE, keys ^ (set(WORKSPACE) | REINDEX | SEPARATE)


@pytest.mark.parametrize("key", sorted(WORKSPACE))
def test_a_workspace_setting_saved_on_the_web_reaches_the_code_that_uses_it(stack: Any, key: str) -> None:
    _, ctx = stack
    admin = as_user(stack, "admin")
    value, took_effect = WORKSPACE[key]
    r = put(admin, "workspace", **{key: value})
    assert r.status_code == 200, r.text
    shown = next(i for i in admin.get("/api/settings").json()["workspace"] if i["key"] == key)
    assert shown["value"] == value, "the Settings page does not show what was saved"
    assert took_effect(ctx), f"{key} was saved but the running app does not use it"
    default = next(sp.default for sp in SPECS if sp.key == key)
    put(admin, "workspace", **{key: default if isinstance(default, bool) else ""})  # back to the default, also live
    assert not took_effect(ctx), f"going back to the default for {key} did not take effect"


def test_the_embedding_settings_ask_first_and_apply(stack: Any) -> None:
    _, ctx = stack
    admin = as_user(stack, "admin")
    r = put(admin, "workspace", hashing_dimension=96)
    assert r.status_code == 409  # asks before re-embedding every file
    r = admin.put("/api/settings/workspace", json={"values": {"hashing_dimension": 96}, "confirm_reindex": True})
    assert r.status_code == 200, r.text
    assert ctx.rag.embedder.dimension == 96 and ctx.rag.settings.hashing_dimension == 96


# ------------------------------------------------------------------------------------------------ behaviour
def test_search_top_k_decides_how_many_passages_the_assistant_gets(stack: Any) -> None:
    _, ctx = stack
    admin, alice = as_user(stack, "admin"), as_user(stack, "alice")
    upload(alice, ctx, "zebras.md", LONG)
    tools = Tools(ctx.rag, trusted=True)
    put(admin, "workspace", search_top_k=2, search_keep_percent=0)  # no cut on the scores: always the most
    assert len(tools.search_docs("zebra stripes herd")["results"]) == 2  # no top_k asked for: the setting decides
    put(admin, "workspace", search_top_k=6)
    assert len(tools.search_docs("zebra stripes herd")["results"]) == 6
    assert len(tools.search_docs("zebra stripes herd", top_k=1)["results"]) == 1  # the app's own callers may ask
    assert len(alice.get("/api/search?q=zebra stripes herd").json()["results"]) == 6  # and so does the search box


def test_passage_size_decides_how_files_are_split(stack: Any) -> None:
    _, ctx = stack
    admin, alice = as_user(stack, "admin"), as_user(stack, "alice")
    text = "# Long\n\n" + "\n\n".join(f"{WORDS} paragraph{i}." for i in range(30))
    wide = upload(alice, ctx, "wide.md", text)
    assert put(admin, "workspace", chunk_target_tokens=100, chunk_max_tokens=150, chunk_min_tokens=20).status_code == 200
    narrow = upload(alice, ctx, "narrow.md", text)  # the same words, indexed after the change
    assert narrow["chunks"] > wide["chunks"] * 2, (wide["chunks"], narrow["chunks"])


@pytest.mark.parametrize("action", ["redact", "skip", "off"])
def test_the_secrets_rule_decides_what_happens_to_a_key_in_a_file(stack: Any, action: str) -> None:
    from pathlib import Path

    from rag.app import doc_id_for

    _, ctx = stack
    admin, alice = as_user(stack, "admin"), as_user(stack, "alice")
    put(admin, "workspace", secrets_action=action)
    rec = upload(alice, ctx, "notes.md", "# Notes\n\nThe deploy key is AKI" "AIOSFODNN7EXAMPLE and the office is open.")
    stored = " ".join(c.text for c in ctx.rag.manifest.chunks(doc_id_for(Path(ctx.db.upload(rec["id"])["stored_path"]))))
    if action == "skip":
        assert rec["status"] == "skipped" and not stored
    elif action == "redact":
        assert rec["status"] == "ready" and "AKI" "AIOSFODNN7EXAMPLE" not in stored and "office is open" in stored
    else:
        assert rec["status"] == "ready" and "AKI" "AIOSFODNN7EXAMPLE" in stored


def test_the_not_found_threshold_makes_a_weak_search_say_so(stack: Any) -> None:
    _, ctx = stack
    admin, alice = as_user(stack, "admin"), as_user(stack, "alice")
    upload(alice, ctx, "zebras.md", LONG)
    tools = Tools(ctx.rag, trusted=True)
    assert tools.search_docs("zebra stripes")["results"]
    put(admin, "workspace", search_min_rerank_score=99)  # nothing can score that high
    out = tools.search_docs("zebra stripes")
    assert not out["results"] and (out.get("abstained") or out.get("reason") or out.get("note"))


def test_the_storage_limit_stops_a_member_who_is_over_it(stack: Any) -> None:
    _, ctx = stack
    admin, alice = as_user(stack, "admin"), as_user(stack, "alice")
    put(admin, "workspace", member_storage_mb=1)
    import io
    big = ("b word " * 100_000).encode()  # 0.7 MB
    upload(alice, ctx, "a.txt", "a word " * 100_000)
    r = alice.post("/api/documents", files={"file": ("b.txt", io.BytesIO(big))}, data={"space": "personal"})
    assert r.status_code == 413 and "does not fit" in r.json()["detail"]  # stopped before passing the limit
    assert alice.post("/api/documents", files={"file": ("more.txt", io.BytesIO(b"hello"))}, data={"space": "personal"}).status_code == 202
    put(admin, "workspace", member_storage_mb=0)  # 0 = no limit
    assert alice.post("/api/documents", files={"file": ("b.txt", io.BytesIO(big))}, data={"space": "personal"}).status_code == 202


def test_the_signup_rule_decides_who_can_create_an_account(stack: Any) -> None:
    admin = as_user(stack, "admin")
    anon = TestClient(stack[0].app, headers=H)
    body = {"email": "new@x.test", "name": "New", "password": "new-pass-1234"}
    assert anon.get("/api/auth/options").json()["signup"] == "closed"
    assert anon.post("/api/auth/signup", json=body).status_code == 403
    put(admin, "workspace", signup_mode="approval")
    assert anon.post("/api/auth/signup", json=body).json() == {"status": "pending"}
    put(admin, "workspace", signup_mode="open")
    assert anon.post("/api/auth/signup", json={**body, "email": "open@x.test"}).json()["status"] == "created"


def test_daily_limits_stop_a_member_and_deleting_chats_does_not_reset_them(stack: Any) -> None:
    """Scripted answers use 150 input and 30 output tokens per model call (test_api.says)."""
    import time

    _, ctx = stack
    ctx.agent.factory = lambda setup, name: Scripted([says("Physical goods: 45 days [none]")])
    ctx.agent.cfg.auto_title = False  # every model call here is an answer
    admin, bob = as_user(stack, "admin"), as_user(stack, "bob")
    for who in (admin, bob):
        put(who, "user", api_key="sk-" "ant-api03-FAKE-KEY-123456", model_name="m")
    assert put(admin, "workspace", member_questions_per_day=2).status_code == 200

    def ask(who: Any, text: str = "refund window?") -> Any:
        return who.post("/api/chat", json={"message": text})

    for _ in range(2):
        assert any(e["type"] == "final" for e in events(ask(bob)))
    refused = ask(bob)
    assert refused.status_code == 429 and "asked 2 questions in the last 24 hours" in refused.json()["detail"]
    assert "about 24 hours" in refused.json()["detail"] or "about 23 hours" in refused.json()["detail"]
    for conv in bob.get("/api/conversations").json()["conversations"]:  # deleting the chats gives nothing back
        assert bob.delete(f"/api/conversations/{conv['id']}").status_code == 200
    assert ask(bob).status_code == 429
    assert any(e["type"] == "final" for e in events(ask(admin)))  # admins have no limit
    bob_id = next(u.id for u in ctx.db.users() if u.email.startswith("bob"))
    deadline = time.time() + 5  # an answer's tokens are added just after it ends
    while ctx.db.chat_use(bob_id, 0)[1] < 2 * 180 and time.time() < deadline:
        time.sleep(0.05)
    asked, used, _ = ctx.db.chat_use(bob_id, time.time() - 86400)
    assert asked == 2 and used == 2 * 180  # tokens of both answers counted
    put(admin, "workspace", member_questions_per_day=0, member_tokens_per_day=300)  # now tokens decide
    assert ask(bob).status_code == 429 and "used 360 model tokens" in ask(bob).json()["detail"]
    put(admin, "workspace", member_tokens_per_day=0)
    assert any(e["type"] == "final" for e in events(ask(bob)))  # 0 = no limit
    ctx.db.delete_user(bob_id)
    assert ctx.db.chat_use(bob_id, 0) == (0, 0, None)  # deleting a person removes their count too


def test_only_admins_can_change_workspace_settings_and_members_cannot_see_them(stack: Any) -> None:
    alice = as_user(stack, "alice")
    assert put(alice, "workspace", search_top_k=3).status_code == 400
    assert alice.get("/api/settings").json().get("workspace") in (None, [])


# ------------------------------------------------------------------------------------------ personal settings
USER = {
    "model_provider": ("openai", lambda s: s.provider == "openai"),
    "model_name": ("my-model", lambda s: s.model == "my-model"),
    "compaction_model": ("small-model", lambda s: s.compaction_model == "small-model"),
    "answer_style": ("detailed", lambda s: s.answer_style == "detailed"),
    "thinking_effort": ("low", lambda s: s.thinking_effort == "low"),
    "max_tool_calls": (5, lambda s: s.max_tool_calls == 5),
    "max_output_tokens": (2048, lambda s: s.max_output_tokens == 2048),
    "context_budget": (9000, lambda s: s.context_budget == 9000),
    "price_in": (3.5, lambda s: s.price_in == 3.5),
    "price_out": (15.0, lambda s: s.price_out == 15.0),
    "cost_alert_usd": (0.05, lambda s: s.cost_alert_usd == 0.05),
}
NO_MODEL_SETUP_FIELD = {"api_key", "base_url", "voyage_api_key", "llamaparse_api_key",
                        "judge_provider", "judge_api_key", "judge_model_name", "judge_base_url",
                        "judge_thinking_effort"}  # judge: see test_cost_and_judge  # secrets / admin-only: below


def test_every_personal_setting_has_a_check_here() -> None:
    keys = {s.key for s in SPECS if s.scope == "user"}
    assert keys == set(USER) | NO_MODEL_SETUP_FIELD, keys ^ (set(USER) | NO_MODEL_SETUP_FIELD)


@pytest.mark.parametrize("key", sorted(USER))
def test_a_personal_setting_reaches_the_model_setup_the_agent_runs_on(stack: Any, key: str) -> None:
    _, ctx = stack
    bob = as_user(stack, "bob")
    assert put(bob, "user", api_key="sk-" "ant-api03-FAKE-KEY-123456", **{"model_name": "base-model"}).status_code == 200
    value, check = USER[key]
    assert put(bob, "user", **{key: value}).status_code == 200
    me = ctx.db.user_by_email("bob@x.test")[0]
    setup = ctx.prefs.user_model(me)
    assert setup is not None and check(setup), f"{key} was saved but the model setup ignores it"


def test_the_personal_limits_really_limit_the_conversation(stack: Any) -> None:
    """max_tool_calls and the answer style are not just stored: they decide how the agent runs."""
    _, ctx = stack
    seen: list[Any] = []
    ctx.agent.factory = lambda setup, name: (seen.append(setup), Scripted([says("ok")]))[1]
    bob = as_user(stack, "bob")
    put(bob, "user", api_key="sk-" "ant-api03-FAKE-KEY-123456", model_name="m", max_tool_calls=2, answer_style="detailed",
        max_output_tokens=777, context_budget=5000)
    assert next(e for e in events(bob.post("/api/chat", json={"message": "hi"})) if e["type"] == "final")
    setup = seen[0]
    assert (setup.max_tool_calls, setup.answer_style, setup.max_output_tokens, setup.context_budget) == (2, "detailed", 777, 5000)
    opts = ctx.agent._options(setup)
    assert (opts.max_tool_calls, opts.context_budget, opts.max_output_tokens) == (2, 5000, 777)


def test_an_answer_over_the_cost_limit_is_flagged_and_logged(stack: Any, caplog: pytest.LogCaptureFixture) -> None:
    """Scripted turns use 100 input and 20 output tokens per model call (see test_api.Scripted)."""
    _, ctx = stack
    ctx.agent.factory = lambda setup, name: Scripted([says("Physical goods: 45 days [none]")])
    bob = as_user(stack, "bob")
    put(bob, "user", api_key="sk-" "ant-api03-FAKE-KEY-123456", model_name="m", price_in=1000, price_out=1000)
    cheap = next(e for e in events(bob.post("/api/chat", json={"message": "hi"})) if e["type"] == "final")
    assert cheap["usage"]["cost_usd"] > 0 and "cost_alert" not in cheap["usage"]  # no limit set: never flagged
    limit = cheap["usage"]["cost_usd"] / 2
    assert put(bob, "user", cost_alert_usd=limit).status_code == 200
    with caplog.at_level("WARNING"):
        dear = next(e for e in events(bob.post("/api/chat", json={"message": "hi again"})) if e["type"] == "final")
    assert dear["usage"]["cost_alert"] == {"limit": limit, "cost": dear["usage"]["cost_usd"]}
    assert "over its $" in caplog.text
    cid = next(c for c in bob.get("/api/conversations").json()["conversations"])["id"]
    saved = bob.get(f"/api/conversations/{cid}").json()["messages"][-1]
    assert saved["usage"]["cost_alert"]["limit"] == limit  # reopening the chat shows it too
    assert put(bob, "user", cost_alert_usd=50).status_code == 200  # far above this answer's cost (at most 100)
    fine = next(e for e in events(bob.post("/api/chat", json={"message": "and again"})) if e["type"] == "final")
    assert "cost_alert" not in fine["usage"]


def test_bad_values_are_refused_and_the_old_value_stays(stack: Any) -> None:
    admin = as_user(stack, "admin")
    assert put(admin, "workspace", search_top_k=999).status_code == 400
    assert put(admin, "workspace", search_top_k=4).status_code == 200
    assert put(admin, "workspace", search_top_k="lots").status_code == 400
    shown = next(i for i in admin.get("/api/settings").json()["workspace"] if i["key"] == "search_top_k")
    assert shown["value"] == 4
    assert put(admin, "user", max_tool_calls=0).status_code == 400
    assert put(admin, "user", answer_style="rambling").status_code == 400
