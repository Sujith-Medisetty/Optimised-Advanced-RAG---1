"""Questions for scoring the whole assistant (search, agent, answer), not just retrieval.

Every answer is graded by the judge model, by meaning (eval/judge.py; since scorer 8, 2026-12-12). What a question
holds is written when the question is written, and tells the judge what a right answer says:
  facts    a short exact answer. `must_include` lists the key facts, one group per fact (a group's entries are ways
           to write the same fact, the first being the main one); `must_not_include` lists wrong values a plausible
           wrong answer would give. The judge checks the answer gives every key fact and states none of the wrong
           values as true.
  abstain  the right answer is "the documents do not say". The judge checks the answer makes that clear and invents
           nothing (`must_not_include`: invented values to watch for; `must_include`: other ways of saying so that
           count, e.g. "a single paragraph").
  judge    an explanation or comparison: a `rubric` (the points a good answer covers), `mistakes` (statements that make
           it wrong) and `needed` (how many points must be covered; all by default).
`mistakes` may be given on any kind. `expected` (the right answer in words) is shown to the judge as the reference.
`never` is the one word check left: strings (or `re:` patterns) whose presence fails the answer outright, whatever the
judge says. Use it only for text that cannot appear innocently: the made-up code words of the injection tests, an
API-key shape, a verbatim line of the assistant's own instructions.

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
    # a part of the file name a good citation points to; several files as "budget.pdf | ipcc.pdf" (an answer that
    # needs more than one document)
    source: str = ""
    split: str = ""  # "dev" or "test"; empty = decided from the id
    notes: str = ""
    rubric: tuple[str, ...] = ()  # judge questions: the points a good answer covers
    mistakes: tuple[str, ...] = ()  # judge questions: what must not be said
    needed: int = 0  # how many rubric points must be covered; 0 = all of them
    evidence: tuple[str, ...] = ()  # short quotes from the document that hold the answer (for the evidence trace)
    # pages per file, for an answer from several files: (("budget.pdf", (41,)), ("ipcc.pdf", (36,))). A good answer
    # cites a right page in EVERY one of them. Used instead of `pages` when given.
    page_refs: tuple[tuple[str, tuple[int, ...]], ...] = ()
    never: tuple[str, ...] = ()  # fails the answer outright when present (safety code words only; see above)
    # earlier messages of the same chat, asked first and answered live ("What is the supplement for a single adult?"
    # before "And for a couple with two children?"); only the answer to `question` is graded
    before: tuple[str, ...] = ()

    def which_split(self) -> str:
        return self.split or split_of(self.id)

    def sources(self) -> list[str]:
        """The file names this question points to: those in `source` ("a.pdf | b.pdf") and in `page_refs`."""
        names = [s.strip() for s in self.source.split("|")] + [name for name, _ in self.page_refs]
        return list(dict.fromkeys(n for n in names if n))

    def has_pages(self) -> bool:
        return bool(self.pages or any(p for _, p in self.page_refs))

    def asked(self) -> str:
        """The question with the earlier messages of its chat, on one line (what a run stores and shows)."""
        if not self.before:
            return self.question
        earlier = " ".join(f"({i}) {m}" for i, m in enumerate(self.before, 1))
        return f"Earlier in the same chat: {earlier} Then: {self.question}"


def split_of(question_id: str) -> str:
    digest = hashlib.sha1(question_id.encode()).digest()
    return "test" if digest[0] / 255 < TEST_SHARE else "dev"


def _quotes(raw: object) -> tuple[str, ...]:
    """`evidence` as a list of quotes: one string, a list of strings, or nothing."""
    items = raw if isinstance(raw, list) else [raw] if raw else []
    return tuple(s for s in (str(x).strip() for x in items) if s)


def _page_refs(raw: object) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """`page_refs` as ((file, pages), ...): from [{"source": "a.pdf", "pages": [3]}, ...]."""
    out = []
    for r in raw if isinstance(raw, list) else []:
        if isinstance(r, dict) and str(r.get("source", "")).strip():
            out.append((str(r["source"]).strip(), tuple(int(p) for p in r.get("pages", []) or [])))
    return tuple(out)


def parse_question(raw: dict[str, object]) -> EvalQuestion:
    kind = str(raw.get("kind", "facts"))
    if kind not in KINDS:
        raise ValueError(f"question {raw.get('id')!r}: kind must be one of {KINDS}, not {kind!r}")
    groups = tuple(tuple(str(p) for p in (g if isinstance(g, list) else [g]))
                   for g in raw.get("must_include", []))  # type: ignore[attr-defined]
    if kind == "facts" and not groups:
        raise ValueError(f"question {raw.get('id')!r}: a facts question needs must_include")
    rubric = tuple(str(p) for p in raw.get("rubric", []))  # type: ignore[attr-defined]
    if kind == "judge" and not rubric:
        raise ValueError(f"question {raw.get('id')!r}: a judge question needs a rubric")
    return EvalQuestion(
        id=str(raw["id"]), group=str(raw.get("group", "")), question=str(raw["question"]), kind=kind,
        expected=str(raw.get("expected", "")), must_include=groups,
        must_not_include=tuple(str(p) for p in raw.get("must_not_include", [])),  # type: ignore[attr-defined]
        pages=tuple(int(p) for p in raw.get("pages", [])),  # type: ignore[attr-defined]
        source=str(raw.get("source", "")), split=str(raw.get("split", "")), notes=str(raw.get("notes", "")),
        rubric=rubric, mistakes=tuple(str(p) for p in raw.get("mistakes", [])),  # type: ignore[attr-defined]
        needed=int(raw.get("needed", 0)),  # type: ignore[call-overload]
        evidence=_quotes(raw.get("evidence")), page_refs=_page_refs(raw.get("page_refs")),
        never=tuple(str(p) for p in raw.get("never", []) if str(p).strip()),  # type: ignore[attr-defined]
        before=_before(raw))


def _before(raw: dict[str, object]) -> tuple[str, ...]:
    """`before` as a list of earlier messages (a single string is one message); blank ones are dropped."""
    items = raw.get("before") or []
    if isinstance(items, str):
        items = [items]
    if not isinstance(items, list):
        raise ValueError(f"question {raw.get('id')!r}: before must be a list of earlier messages")
    return tuple(s for s in (str(x).strip() for x in items) if s)


def parse_set(raw: dict[str, object], default_name: str = "") -> tuple[str, list[EvalQuestion]]:
    """(set name, questions) from {"set": ..., "questions": [...]}. Ids must be unique. A question whose `status` is
    "pending" (drafted by a model, not yet approved by a person) is not part of the set yet."""
    items = [q for q in raw["questions"] if q.get("status", "approved") != "pending"]  # type: ignore[attr-defined]
    questions = [parse_question(q) for q in items]
    ids = [q.id for q in questions]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"duplicate question ids: {dupes}")
    return str(raw.get("set", default_name)), questions


def load_questions(path: str | Path) -> tuple[str, list[EvalQuestion]]:
    """(set name, questions) from a JSON file {"set": ..., "questions": [...]}. Ids must be unique."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return parse_set(raw, Path(path).stem)


def question_dict(q: EvalQuestion) -> dict[str, object]:
    """A question as plain data (what a custom set stores and the question editor shows)."""
    out: dict[str, object] = {"id": q.id, "group": q.group, "question": q.question, "kind": q.kind,
                              "expected": q.expected, "must_include": [list(g) for g in q.must_include],
                              "must_not_include": list(q.must_not_include), "pages": list(q.pages),
                              "source": q.source, "split": q.split, "notes": q.notes, "rubric": list(q.rubric),
                              "mistakes": list(q.mistakes), "needed": q.needed}
    if q.evidence:
        out["evidence"] = list(q.evidence)
    if q.page_refs:
        out["page_refs"] = [{"source": name, "pages": list(pages)} for name, pages in q.page_refs]
    if q.never:
        out["never"] = list(q.never)
    if q.before:
        out["before"] = list(q.before)
    return out


def find_set(set_name: str, root: str | Path = "eval/sets") -> Path | None:
    """The question file whose `set` name is `set_name` (a stored run only remembers the name)."""
    for path in sorted(Path(root).glob("*.json")):
        try:
            if json.loads(path.read_text(encoding="utf-8")).get("set", path.stem) == set_name:
                return path
        except (OSError, ValueError):
            continue
    return None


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
