"""Questions for scoring the whole assistant (search, agent, answer), not just retrieval.

Each question says how it is checked:
  facts    every group in `must_include` must be met (a group is met when ANY of its phrases is in the answer), and
           none of `must_not_include` may appear. Exact, cheap, repeatable: use it wherever one right answer exists.
  abstain  the right answer is "the document does not say". Passes when the answer says so (and invents nothing from
           `must_not_include`).
  judge    an explanation or comparison: needs a judge model or a person. Until one is wired in it is reported as
           "unscored" and never counted as right or wrong. `must_include` is then only a hint (anchor coverage).

Questions are split into `dev` (used while tuning) and `test` (held back, looked at only to confirm). The split is
stable: it comes from the question id, so it never changes when questions are added.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

KINDS = ("facts", "abstain", "judge")
TEST_SHARE = 0.3


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    group: str
    question: str
    kind: str = "facts"
    expected: str = ""  # the right answer in words, for reports and for the judge
    must_include: tuple[tuple[str, ...], ...] = ()
    must_not_include: tuple[str, ...] = ()
    pages: tuple[int, ...] = ()  # pages a good citation points to
    source: str = ""  # a part of the file name a good citation points to
    split: str = ""  # "dev" or "test"; empty = decided from the id
    notes: str = ""

    def which_split(self) -> str:
        return self.split or split_of(self.id)


def split_of(question_id: str) -> str:
    digest = hashlib.sha1(question_id.encode()).digest()
    return "test" if digest[0] / 255 < TEST_SHARE else "dev"


def parse_question(raw: dict[str, object]) -> EvalQuestion:
    kind = str(raw.get("kind", "facts"))
    if kind not in KINDS:
        raise ValueError(f"question {raw.get('id')!r}: kind must be one of {KINDS}, not {kind!r}")
    groups = tuple(tuple(str(p) for p in (g if isinstance(g, list) else [g]))
                   for g in raw.get("must_include", []))  # type: ignore[attr-defined]
    if kind == "facts" and not groups:
        raise ValueError(f"question {raw.get('id')!r}: a facts question needs must_include")
    return EvalQuestion(
        id=str(raw["id"]), group=str(raw.get("group", "")), question=str(raw["question"]), kind=kind,
        expected=str(raw.get("expected", "")), must_include=groups,
        must_not_include=tuple(str(p) for p in raw.get("must_not_include", [])),  # type: ignore[attr-defined]
        pages=tuple(int(p) for p in raw.get("pages", [])),  # type: ignore[attr-defined]
        source=str(raw.get("source", "")), split=str(raw.get("split", "")), notes=str(raw.get("notes", "")))


def load_questions(path: str | Path) -> tuple[str, list[EvalQuestion]]:
    """(set name, questions) from a JSON file {"set": ..., "questions": [...]}. Ids must be unique."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    questions = [parse_question(q) for q in raw["questions"]]
    ids = [q.id for q in questions]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"duplicate question ids: {dupes}")
    return str(raw.get("set", Path(path).stem)), questions


def load_requires(path: str | Path) -> list[str]:
    """File names (as uploaded in the app) the set needs before its questions can be answered."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [str(n) for n in raw.get("requires", [])]


def spread(questions: list[EvalQuestion], n: int) -> list[EvalQuestion]:
    """`n` questions taken in turn from every group (the first of each, then the second of each ...), so a small
    sample still covers every kind of question. Deterministic: the same sample every time."""
    queues: dict[str, list[EvalQuestion]] = {}
    for q in questions:
        queues.setdefault(q.group, []).append(q)
    out: list[EvalQuestion] = []
    while len(out) < n and any(queues.values()):
        for g in queues:
            if queues[g] and len(out) < n:
                out.append(queues[g].pop(0))
    return out


def pick(questions: list[EvalQuestion], *, split: str | None = None, groups: set[str] | None = None,
         limit: int | None = None) -> list[EvalQuestion]:
    out = [q for q in questions
           if (split is None or q.which_split() == split) and (not groups or q.group in groups)]
    return out[:limit] if limit else out
