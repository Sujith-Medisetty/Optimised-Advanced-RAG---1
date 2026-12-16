"""The noise test (eval item 45, B8): which passages each level gives, and that a level's run sees only those."""

from __future__ import annotations

import json
from typing import Any

import pytest

from rag.eval.noise import DISTRACTORS, holds_answer, plan, share, without_answer
from rag.eval.questions import EvalQuestion, parse_question, question_dict
from rag.eval.trace import Evidence

Q = EvalQuestion(id="r-1", group="g", question="How long is the refund window?", kind="facts",
                 expected="45 days", must_include=(("45 days", "forty-five days"),), must_not_include=("30 days",),
                 evidence=("refunds within 45 days",))
EV = Evidence("quote", groups=(frozenset({"e"}),), labels=("refunds within 45 days",))
RANKED = [("d1", "Returns of opened goods need a receipt.", 0.91), ("e", "We give refunds within 45 days.", 0.88),
          ("same", "Customers may ask for refunds within forty-five days.", 0.80),  # another way of saying it
          ("d2", "Refunds go back to the card used.", 0.75), ("d3", "Shipping costs are not refunded.", 0.6)]


def test_distractors_are_the_best_ranked_passages_that_do_not_hold_the_answer() -> None:
    p = plan(Q, EV, RANKED, need=3)
    assert p is not None and p.evidence == "e"
    assert p.distractors == ("d1", "d2", "d3"), "the evidence and the passage saying it another way are left out"
    assert p.passages(0) == ["e"]
    assert p.passages(1) == ["d1", "e"], "in the search's own order"
    assert p.passages(3) == ["d1", "e", "d2", "d3"]
    assert p.passages(3, evidence=False) == ["d1", "d2", "d3"]
    assert p.scores["e"] == 0.88
    assert holds_answer("Refunds within 45 DAYS.", Q, "") and not holds_answer("Refunds within 4 days.", Q, "")
    two = EvalQuestion(id="t", group="g", question="?", kind="facts", must_include=(("immediately",),
                                                                                   ("competent authority",)))
    assert holds_answer("They notify their national competent authorities.", two, ""), (
        "one fact of two, in the plural, is still part of the answer (found by the 2026-12-16 run)")


@pytest.mark.parametrize("q,ev,ranked", [
    (EvalQuestion(id="a", group="g", question="?", kind="abstain"), EV, RANKED),  # not a facts question
    (Q, Evidence("page", groups=(frozenset({"e"}),)), RANKED),  # found by page, not by its words
    (Q, Evidence("quote", groups=(frozenset({"e"}), frozenset({"d2"}))), RANKED),  # needs two passages
    (Q, Evidence("quote", groups=(frozenset({"e", "d2"}),)), RANKED),  # the quote split over two passages
    (Q, EV, [r for r in RANKED if r[0] != "e"]),  # the search never found the evidence
    (Q, EV, RANKED[:3]),  # too few passages without the answer
])
def test_a_question_that_does_not_fit_the_test_is_left_out(q: EvalQuestion, ev: Evidence, ranked: Any) -> None:
    assert plan(q, ev, ranked, need=3) is None


def test_the_levels_and_the_question_without_its_evidence() -> None:
    assert [share(n) for n in DISTRACTORS] + [share(max(DISTRACTORS), evidence=False)] == [0, 50, 75, 90, 100]
    none = without_answer(Q)
    assert (none.id, none.kind, none.must_include, none.must_not_include) == ("r-1-none", "abstain", (), ("45 days",))
    assert parse_question(json.loads(json.dumps(question_dict(none)))) == none, "it can be stored as a question set"


def test_a_noise_run_sees_only_its_passages_and_cannot_read_anything_else(stack: Any, monkeypatch: Any) -> None:
    import rag.api.agent as agent_mod
    from rag.eval import agent_eval
    from test_api import Scripted, ToolCall, as_user, calls, says, upload

    client, ctx = stack
    admin = as_user(stack, "admin")
    assert admin.put("/api/settings/user", json={"values": {"api_key": "sk-" "ant-api03-FAKE-KEY-123456",
                                                           "model_name": "m"}}).status_code == 200
    upload(admin, ctx, "policy.md", "# Refunds\n\nWe give refunds within 45 days.\n\n# Shipping\n\nShipping is free "
                                    "over 50 euros.\n\n# Returns\n\nReturns of opened goods need a receipt.\n", "company")
    chunks = [c for m, _ in ctx.rag.manifest.docs() for c in ctx.rag.manifest.chunks(m.doc_id)]
    given = [c.chunk_id for c in chunks if "45 days" in c.text or "receipt" in c.text]
    hidden = next(c for c in chunks if "Shipping is free" in c.text)
    assert len(given) == 2 and hidden.chunk_id not in given
    model = Scripted([calls(ToolCall("t1", "search_docs", {"query": "free shipping threshold"})),
                      calls(ToolCall("t2", "read_section", {"path": "company/policy.md", "section": "Shipping"})),
                      says("Refunds: within 45 days [1].")])
    real = agent_mod.Agent
    monkeypatch.setattr(agent_mod, "Agent", lambda llm, cfg: real(model, cfg))
    q = "How long is the refund window?"
    live = agent_eval.open_live(ctx.settings, email="admin@x.test", check_permission=False,
                                fixed={q: (given, {given[0]: 0.9, given[1]: 0.8})})
    try:
        got = live.answer(q)
        other = live.answer("A question the test did not plan for")
    finally:
        live.close()
    tool_text = [str(part["content"]) for seen in model.seen for m in seen if isinstance(m["content"], list)
                 for part in m["content"] if part.get("type") == "tool_result"]
    assert tool_text, "the model saw what its lookups returned"
    assert all("Shipping is free" not in t for t in tool_text), "a search for something else still gives only these"
    assert any("45 days" in t and "receipt" in t for t in tool_text)
    assert any(agent_eval.NO_READING in t for t in tool_text), "reading around the passages is switched off"
    assert got.text.startswith("Refunds: within 45 days"), got.error
    assert got.retrieval is not None and set(got.retrieval.searches[0]["returned"]) == set(given)
    assert other.error or other.text == "", "a question with no plan gets no passages (and the script ran out)"


def test_the_picker_finds_the_evidence_and_the_look_alike_passages_in_a_real_index(stack: Any) -> None:
    from rag.eval.noise import plans_for
    from test_api import as_user, upload

    _, ctx = stack
    admin = as_user(stack, "admin")
    topics = ["Refund window", "Refund method", "Refund fees", "Refund receipts", "Refund exceptions", "Refund timing",
              "Refund disputes", "Refund contacts", "Refund history", "Refund currency", "Refund limits"]
    body = {t: f"This part covers {t.lower()} for customer refunds and returns in the store. " * 6 for t in topics}
    body["Refund window"] += "Customers get refunds within 45 days of delivery."
    upload(admin, ctx, "refunds.md", "\n\n".join(f"# {t}\n\n{b}" for t, b in body.items()))  # admin's own
    q = EvalQuestion(id="r-1", group="g", question="How many days do customers have to get a refund?", kind="facts",
                     expected="45 days", must_include=(("45 days",),), evidence=("refunds within 45 days of delivery",))
    other = EvalQuestion(id="r-2", group="h", question="What is the refund currency?", kind="facts",
                         expected="euros", must_include=(("euros",),), evidence=("paid in euros",))  # not in the file
    plans = plans_for(ctx.settings, "admin@x.test", [other, q], want=5)
    assert [p.question.id for p in plans] == ["r-1"], "the question whose quote is nowhere is left out"
    p = plans[0]
    chunks = {c.chunk_id: c.text for m, _ in ctx.rag.manifest.docs() for c in ctx.rag.manifest.chunks(m.doc_id)}
    assert "45 days" in chunks[p.evidence]
    assert len(p.distractors) == max(DISTRACTORS) and not any("45 days" in chunks[c] for c in p.distractors)
    assert plans_for(ctx.settings, "bob@x.test", [q], want=5) == [], "another person cannot see it: nothing"
