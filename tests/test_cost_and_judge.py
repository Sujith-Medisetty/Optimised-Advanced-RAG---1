"""What a turn costs (model plus Voyage) and the separate judge model an admin can save in Settings."""

from __future__ import annotations

from typing import Any

import pytest

from rag import usage
from rag.tools import Tools
from test_api import POLICY, Scripted, ToolCall, as_user, calls, events, says, upload


def put(c: Any, scope: str, **values: Any) -> Any:
    return c.put(f"/api/settings/{scope}", json={"values": values})


def spend_at_voyage(monkeypatch: pytest.MonkeyPatch, rerank: int = 9000, embed: int = 40) -> None:
    """Stands in for Voyage reporting tokens during a search (the offline reranker reports none)."""
    real = Tools.search_docs

    def counted(self: Any, *a: Any, **k: Any) -> Any:
        usage.add("rerank_tokens", rerank)
        usage.add("embed_tokens", embed)
        return real(self, *a, **k)

    monkeypatch.setattr(Tools, "search_docs", counted)


def ask_once(stack: Any, who: str = "alice") -> dict[str, Any]:
    _, ctx = stack
    ctx.agent.llm = Scripted([calls(ToolCall("t1", "search_docs", {"query": "refund physical goods"})),
                              says("45 days [1].")])
    evs = events(as_user(stack, who).post("/api/chat", json={"message": "Physical refunds?"}))
    return next(e for e in evs if e["type"] == "final")["usage"]


def test_a_turn_counts_its_voyage_tokens_and_costs_them_when_the_admin_set_both_prices(
        stack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _, ctx = stack
    upload(as_user(stack, "admin"), ctx, "refunds.md", POLICY, "company")
    spend_at_voyage(monkeypatch)
    plain = ask_once(stack)
    assert (plain["rerank_tokens"], plain["embed_tokens"]) == (9000, 40) and plain["voyage_cost_usd"] is None, \
        "no prices: tokens are shown, dollars are not invented"
    admin = as_user(stack, "admin")
    assert put(admin, "workspace", voyage_rerank_price_per_mtok=0.05, voyage_embed_price_per_mtok=0.06).status_code == 200
    priced = ask_once(stack)
    assert priced["voyage_cost_usd"] == round((9000 * 0.05 + 40 * 0.06) / 1_000_000, 6)
    totals = ctx.db.usage_summary()
    assert totals["rerank_tokens"] == 18000 and totals["voyage_cost_usd"] == priced["voyage_cost_usd"]


def test_one_price_alone_gives_no_dollar_figure() -> None:
    assert usage.voyage_fields({"rerank_tokens": 1_000_000}, 0.05, None)["voyage_cost_usd"] is None
    assert usage.voyage_fields({"rerank_tokens": 1_000_000, "embed_tokens": 0}, 0.05, 0.06)["voyage_cost_usd"] == 0.05


def test_an_admin_can_save_a_separate_judge_model_and_members_cannot(stack: Any) -> None:
    _, ctx = stack
    admin, alice = as_user(stack, "admin"), as_user(stack, "alice")
    me = ctx.db.user_by_email("admin@x.test")[0]
    assert ctx.prefs.judge_model(me) is None, "nothing saved: the evaluation uses the answering model"
    assert put(admin, "user", judge_provider="anthropic", judge_api_key="sk-" "ant-api03-FAKE-JUDGE-123456",
               judge_model_name="claude-opus-5-5").status_code == 200
    judge = ctx.prefs.judge_model(me)
    assert judge is not None and (judge.provider, judge.model, judge.source) == ("anthropic", "claude-opus-5-5", "judge")
    assert put(alice, "user", judge_model_name="x").status_code == 400
    assert ctx.prefs.judge_effort(me) == "medium", "the judge thinks at medium unless changed"
    assert put(admin, "user", judge_thinking_effort="high").status_code == 200 and ctx.prefs.judge_effort(me) == "high"
    assert ctx.prefs.judge_model(ctx.db.user_by_email("alice@x.test")[0]) is None
    shown = {i["key"]: i for i in admin.get("/api/settings").json()["user"]}
    assert "FAKE-JUDGE" not in str(shown["judge_api_key"]), "a saved key is never sent back to the page"


def test_a_judge_without_its_server_url_or_model_is_not_used(stack: Any) -> None:
    _, ctx = stack
    admin = as_user(stack, "admin")
    me = ctx.db.user_by_email("admin@x.test")[0]
    put(admin, "user", judge_provider="openai_compatible", judge_api_key="sk-" "FAKE-JUDGE-KEY-123456", judge_model_name="m")
    assert ctx.prefs.judge_model(me) is None, "no server URL would send the key to the wrong company"
