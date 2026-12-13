"""The assistant's instructions: one live version (v11). A new version is added next to it, compared in an
evaluation, made live, and the old one deleted."""

from __future__ import annotations

from rag.api.prompts import CURRENT, PROMPTS, system_prompt
from rag.eval import setups


def test_there_is_one_version_and_it_is_live() -> None:
    assert list(PROMPTS["answer"]) == ["v11"] and CURRENT["answer"] == "v11"
    assert system_prompt()[1] == "answer.v11" and setups.BY_KEY["prompt_version"].choices == ("v11",)


def test_v11_puts_the_privacy_rules_first_and_has_every_section() -> None:
    v11 = system_prompt()[0]
    order = [v11.index(h) for h in ("Whose files you can see", "What you do, and what you do not",
                                    "Deciding whether to search", "Answer the question that was asked",
                                    "Questions built on a wrong assumption", "How to work", "Citations (required)",
                                    "When you cannot answer", "Security\n", "Files and attachments", "Style:")]
    assert order == sorted(order)
    assert "and stop there. Do not list, summarize or quote any of the user's own files instead" in v11
    assert "may list file names, never their contents" in v11
    assert "showing the SQL you ran is answering from their sources" in v11
    assert "say so in your first sentence and give what the sources actually say" in v11


def test_v11_has_no_source_code_tools_since_code_search_was_removed() -> None:
    v11 = system_prompt()[0]
    for gone in ("glob_files", "grep_code", "read_code", "source code", "codebase"):
        assert gone not in v11, gone
