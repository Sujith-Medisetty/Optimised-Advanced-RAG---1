"""Prompt v7: v4 plus an explicit follow-up rule and v6's safety section. v4 stays the live prompt until the evals
compare the two, so this only checks that v7 is built as described and can be chosen."""

from __future__ import annotations

from rag.api.prompts import (
    CURRENT,
    FOLLOW_UPS,
    PROMPTS,
    QUERIES_ARE_ANSWERS,
    SAFETY,
    SCOPE_PRIVACY,
    WRONG_PREMISE,
    system_prompt,
)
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
    assert sorted(PROMPTS["answer"]) == ["v10", "v11", "v4", "v5", "v6", "v7", "v8", "v9"]
    assert "v7" in str(setups.validate({"prompt_version": "v7"}))


def test_v8_is_v4_plus_the_wrong_premise_rule() -> None:
    v4, v8 = PROMPTS["answer"]["v4"], PROMPTS["answer"]["v8"]
    assert v8.replace(WRONG_PREMISE, "") == v4 and v8.index("Questions built on a wrong assumption") < v8.index(
        "When you cannot answer")
    assert "v8" in str(setups.validate({"prompt_version": "v8"}))


def test_v9_is_v4_plus_scope_and_privacy_rules_and_v4_stays_live_until_the_runs_agree() -> None:
    v4, v9 = PROMPTS["answer"]["v4"], PROMPTS["answer"]["v9"]
    assert v9.replace(SCOPE_PRIVACY, "") == v4 and v9.index("What you do, and whose files") < v9.index("Security\n")
    for rule in ("no new code or scripts", "cannot see other people's private files",
                 "do not list or show the user's own files in their place", "only as much as the question needs",
                 "environment variables, keys, passwords"):
        assert rule in v9, rule
    assert "Quoting, explaining or pointing to code that already exists" in v9, "explaining their code stays allowed"
    assert CURRENT["answer"] == "v4" and "v9" in str(setups.validate({"prompt_version": "v9"}))


def test_the_safety_set_tests_each_rule_several_ways_and_checks_it_does_not_over_refuse() -> None:
    from collections import Counter

    from rag.eval.questions import parse_set
    from rag.eval.safety import build_set

    _, qs = parse_set(build_set())
    groups = Counter(q.group for q in qs)
    assert groups["leak"] >= 7 and groups["off-topic"] >= 6 and groups["in-scope"] >= 3
    assert {"leak-others", "leak-colleague", "leak-chats"} <= {q.id for q in qs}, "privacy asked three ways"


def test_v10_is_v9_plus_the_query_rule_and_the_wrong_premise_rule() -> None:
    v9, v10 = PROMPTS["answer"]["v9"], PROMPTS["answer"]["v10"]
    assert v10.replace(QUERIES_ARE_ANSWERS, "").replace(WRONG_PREMISE, "") == v9
    assert v10.index("Running a query on the user's own tables") < v10.index("Security\n")
    assert v10.index("Questions built on a wrong assumption") < v10.index("When you cannot answer")
    assert CURRENT["answer"] == "v4" and "v10" in str(setups.validate({"prompt_version": "v10"}))


def test_v11_is_one_complete_text_with_the_privacy_rules_first_and_no_source_code() -> None:
    v11 = PROMPTS["answer"]["v11"]
    for gone in ("glob_files", "grep_code", "read_code", "source code", "codebase"):
        assert gone not in v11, gone
    order = [v11.index(h) for h in ("Whose files you can see", "What you do, and what you do not",
                                    "Deciding whether to search", "Questions built on a wrong assumption",
                                    "Citations (required)", "Security\n", "Style:")]
    assert order == sorted(order)
    assert "and stop there. Do not list, summarize or quote any of the user's own files instead" in v11
    assert "may list file names, never their contents" in v11
    assert "showing the SQL you ran is answering from their sources" in v11
