"""The assistant's instructions: one live version (v12), and v15 next to it while it is tested. Whichever loses an
evaluation is deleted."""

from __future__ import annotations

from rag.api.prompts import CURRENT, PROMPTS, system_prompt
from rag.eval import setups


def test_v12_is_live_and_v15_can_be_chosen_for_a_test() -> None:
    assert list(PROMPTS["answer"]) == ["v12", "v15"] and CURRENT["answer"] == "v12"
    assert system_prompt()[1] == "answer.v12" and setups.BY_KEY["prompt_version"].choices == ("v12", "v15")
    assert system_prompt(version="v15")[1] == "answer.v15"


def test_v15_is_v12_with_only_the_four_citation_and_scope_changes() -> None:
    v12, v15 = PROMPTS["answer"]["v12"], PROMPTS["answer"]["v15"]
    old = [line for line in v12.splitlines() if line not in v15.splitlines()]
    assert len(old) == 4  # the two declining lines, the "several together" line, "say what you did look at"
    assert "say what you did look at" not in v15 and "say in a few words what you searched for, without citations" in v15
    assert v15.count("with no citations") == 2 and "Never cite a passage to show what you searched or found" in v15
    assert "Answer only what was asked" in v15 and "Add no commentary of your own" in v15
    assert "A point that combines facts from several passages cites each of them" in v15


def test_v12_puts_whose_files_first_and_has_every_section() -> None:
    v12 = system_prompt()[0]
    order = [v12.index(h) for h in ("Whose files you can see", "What you do, and what you do not",
                                    "Deciding whether to search", "Answer the question that was asked",
                                    "Calculations", "Questions built on a wrong assumption", "How to work", "Citations (required)",
                                    "When you cannot answer", "Security\n", "Files and attachments", "Style:")]
    assert order == sorted(order)
    assert "their own files and the shared company files" in v12 and "you cannot see them" in v12
    assert "list each number you use with its reference" in v12 and "Never give a computed number without" in v12
    assert "showing the SQL you ran is answering from their sources" in v12
    assert "say so in your first sentence and give what the sources actually say" in v12


def test_v12_has_no_source_code_tools_since_code_search_was_removed() -> None:
    v12 = system_prompt()[0]
    for gone in ("glob_files", "grep_code", "read_code", "source code", "codebase"):
        assert gone not in v12, gone
