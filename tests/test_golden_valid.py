"""The golden set must stay TRUE: every evidence string has to exist in the file it points at."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag.eval.golden import Evidence, Question, load_golden, normalize

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "tests" / "fixtures" / "orderflow_docs"
GOLDEN = ROOT / "eval" / "orderflow_golden.json"
QUESTIONS = load_golden(GOLDEN)


def evidence_pairs() -> list[tuple[str, Evidence]]:
    return [(q.id, e) for q in QUESTIONS for e in q.expected]


@pytest.mark.parametrize("qid,ev", evidence_pairs(), ids=lambda v: v if isinstance(v, str) else "")
def test_every_evidence_string_exists_in_its_file(qid: str, ev: Evidence) -> None:
    path = DOCS / ev.path
    assert path.is_file(), f"{qid}: {ev.path} does not exist in the fixtures"
    assert normalize(ev.text) in normalize(path.read_text(encoding="utf-8")), (
        f"{qid}: evidence {ev.text!r} is not in {ev.path}"
    )


def test_golden_set_is_well_formed() -> None:
    ids = [q.id for q in QUESTIONS]
    assert len(ids) == len(set(ids)) >= 55
    types = {q.type for q in QUESTIONS}
    assert types >= {"single-fact", "paraphrase", "exact-identifier", "version", "multi-source", "conflict", "unanswerable"}
    assert sum(not q.answerable for q in QUESTIONS) >= 5
    assert all(q.question.strip().endswith("?") for q in QUESTIONS)
    assert all(q.type == "unanswerable" for q in QUESTIONS if not q.answerable)
    raw = json.loads(GOLDEN.read_text())
    assert raw["name"] and all(set(q) <= {"id", "type", "question", "expected", "filter", "notes"} for q in raw["questions"])


def test_unanswerable_questions_really_have_no_answer_in_the_docs() -> None:
    """Guard against a question being marked unanswerable when the docs actually contain the answer."""
    corpus = normalize(" ".join(p.read_text(encoding="utf-8") for p in DOCS.rglob("*.md")))
    for needle in ("price of the growth", "pune", "ceo", "cloud region", "subscription", "forgotten", "reset my"):
        assert needle not in corpus, f"'{needle}' appears in the docs, so a question about it is answerable"
    assert isinstance(QUESTIONS[0], Question)
