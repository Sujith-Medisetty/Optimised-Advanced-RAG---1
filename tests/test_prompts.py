"""The assistant's instructions: one live version (v12). A new version is added next to it, compared in an
evaluation, made live, and the old one deleted."""

from __future__ import annotations

from rag.api.prompts import CURRENT, PROMPTS, system_prompt
from rag.eval import setups


def test_v12_is_live_and_v14_is_only_under_test() -> None:
    # v14 (the citation span rule) sits beside v12 until its test run decides; then only one version is kept again
    assert list(PROMPTS["answer"]) == ["v12", "v14"] and CURRENT["answer"] == "v12"
    assert system_prompt()[1] == "answer.v12" and setups.BY_KEY["prompt_version"].choices == ("v12", "v14")


def test_v14_is_v12_with_only_the_citation_rules_changed() -> None:
    v12, v14 = PROMPTS["answer"]["v12"], PROMPTS["answer"]["v14"]
    head, tail = v12.split("Citations (required)")[0], v12.split("When you cannot answer")[1]
    assert v14.startswith(head) and v14.endswith(tail)
    cites = v14.split("Citations (required)")[1].split("When you cannot answer")[0]
    assert "covers every sentence since the previous reference" in cites and "cite each" in cites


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
