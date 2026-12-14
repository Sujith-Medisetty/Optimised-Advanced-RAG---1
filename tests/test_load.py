"""Load test (to-do 19), no keys: ten people chat at once with the real server (stand-in model and embeddings).
The big one with a report is `scripts/load_test.py`; this small one is part of the regression check."""

from __future__ import annotations

from pathlib import Path

from qdrant_env import settings_for
from rag.eval import load


def settings(tmp_path: Path) -> load.Settings:
    q = settings_for(tmp_path)
    return load.load_settings_for(tmp_path / "data", str(q["qdrant_url"]), str(q["qdrant_collection"]))


def test_ten_people_chatting_at_once_all_get_their_own_answers_and_nobody_sees_another_persons_file(
        tmp_path: Path) -> None:
    report = load.run(settings(tmp_path), people=10, messages=2, model_seconds=0.2, think=(0.1, 0.4), library=20)
    print("\n".join(report.lines()))
    assert report.answered == report.expected == 20, report.errors
    assert not report.crossed and not report.leaked and report.stored_ok
    assert report.own_seen >= report.expected // 2, "each person's own private file is found for them"
    assert not report.errors and not report.server_errors
    assert report.passed


def test_the_leak_check_catches_a_private_file_that_others_can_see(tmp_path: Path) -> None:
    """The control: with the "private" files shared on purpose, the model is shown other people's files and the
    test must say so (a check that cannot fail proves nothing)."""
    report = load.run(settings(tmp_path), people=3, messages=1, model_seconds=0.05, think=(0, 0), library=3,
                      private_space="company")
    assert report.leaked >= 1 and not report.passed
