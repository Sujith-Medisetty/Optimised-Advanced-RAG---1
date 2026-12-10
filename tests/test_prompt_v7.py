"""Prompt v7: v4 plus an explicit follow-up rule and v6's safety section. v4 stays the live prompt until the evals
compare the two, so this only checks that v7 is built as described and can be chosen."""

from __future__ import annotations

from rag.api.prompts import CURRENT, FOLLOW_UPS, PROMPTS, SAFETY, WRONG_PREMISE, system_prompt
from rag.eval import setups


def test_v7_is_v4_with_the_follow_up_rule_and_the_safety_section() -> None:
    v4, v7 = PROMPTS["answer"]["v4"], PROMPTS["answer"]["v7"]
    assert FOLLOW_UPS in v7 and SAFETY in v7 and FOLLOW_UPS not in v4
    assert "Security\n" not in v7, "the shorter v4 security section is replaced, not duplicated"
    assert v7.index("Follow-up questions") < v7.index("When you cannot answer")
    for kept in ("Deciding whether to search", "Citations (required)", "Files and attachments", "Style:"):
        assert kept in v7
    assert '"[Update:"' in v7 and "OUT OF DATE" in v7 and "AFTER the most recent" in v7


def test_v7_can_be_chosen_for_an_evaluation_and_v4_stays_live() -> None:
    assert CURRENT["answer"] == "v4"
    assert system_prompt(version="v7")[1] == "answer.v7"
    assert sorted(PROMPTS["answer"]) == ["v4", "v5", "v6", "v7", "v8"]
    assert "v7" in str(setups.validate({"prompt_version": "v7"}))


def test_v8_is_v4_plus_the_wrong_premise_rule() -> None:
    v4, v8 = PROMPTS["answer"]["v4"], PROMPTS["answer"]["v8"]
    assert v8.replace(WRONG_PREMISE, "") == v4 and v8.index("Questions built on a wrong assumption") < v8.index(
        "When you cannot answer")
    assert "v8" in str(setups.validate({"prompt_version": "v8"}))
