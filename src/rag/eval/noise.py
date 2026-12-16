"""Noise robustness (eval item 45, B8; the RGB benchmark's first ability): does the assistant still answer right when
most of the passages it is given are close to the question but no help?

For each question one real search (the app's own, reranked) ranks the candidate passages. The evidence is the one
passage that holds the answer (`trace.locate`: the question's quote, found whole in one passage). Distractors are the
best-ranked passages that hold none of the answer: neither a key fact (any way of writing it) nor the quote. They are
the hardest kind of noise: about the same thing, worded like the answer, no help. Each level gives the assistant the
evidence and 0, 1, 3 or 9 distractors (0%, 50%, 75%, 90% noise), in the search's own order with its own scores. The
last level gives 9 distractors and no evidence (100%): the right answer is then that the documents given do not say,
so the question is asked as an abstain question (`without_answer`) and stating the real value counts as wrong.

While a level runs, every search returns that level's passages and nothing else can be read (agent_eval.fixed_tools):
what is measured is how the assistant handles noise, not how well it searches (Golden-v1 and the retrieval tests
measure that)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from rag.config import Settings
from rag.eval.questions import EvalQuestion
from rag.eval.textnorm import loose
from rag.eval.trace import Evidence

DISTRACTORS = (0, 1, 3, 9)  # given with the evidence: 0%, 50%, 75%, 90% noise
NONE_SUFFIX = "-none"  # the id of a question asked without its evidence (100% noise)


@dataclass(frozen=True)
class Plan:
    question: EvalQuestion
    evidence: str  # the chunk id of the passage that holds the answer
    distractors: tuple[str, ...]  # best-ranked first
    order: tuple[str, ...]  # every candidate, in the search's order
    scores: Mapping[str, float]  # the search's score of each candidate, shown to the model as in the app

    def passages(self, n: int, evidence: bool = True) -> list[str]:
        """The level's passages: the evidence (or not) and the `n` best distractors, in the search's order."""
        chosen = set(self.distractors[:n]) | ({self.evidence} if evidence else set())
        return [c for c in self.order if c in chosen]


def _forms(fact: str) -> set[str]:
    """A fact as it may be written in a passage: as given, and in the plural ("competent authority" is also
    "competent authorities")."""
    n = loose(fact)
    if not n:
        return set()
    return {n, n + "s", n[:-1] + "ies"} if n.endswith("y") else {n, n + "s", n + "es"}


def holds_answer(text: str, q: EvalQuestion, quote: str) -> bool:
    """True when the passage states any key fact (any of its spellings, singular or plural) or holds the quote: a
    passage that states even one of two facts is no distractor."""
    t = loose(text)
    return any(form in t for fact in [v for group in q.must_include for v in group] + [quote] for form in _forms(fact))


def plan(q: EvalQuestion, ev: Evidence, ranked: Sequence[tuple[str, str, float]],
         need: int = max(DISTRACTORS)) -> Plan | None:
    """The question's passages for every level, or None when it does not fit the test: not a facts question, its
    evidence not one quote in one passage, that passage not among the candidates, or fewer than `need` passages that
    do not hold the answer. `ranked`: (chunk id, text, score) in the search's order."""
    if q.kind != "facts" or ev.method != "quote" or len(ev.groups) != 1 or len(ev.groups[0]) != 1:
        return None
    (evidence,) = ev.groups[0]
    if evidence not in [c for c, _, _ in ranked]:
        return None
    quote = ev.labels[0] if ev.labels else ""
    useless = tuple(c for c, text, _ in ranked if c != evidence and not holds_answer(text, q, quote))
    if len(useless) < need:
        return None
    return Plan(q, evidence, useless[:need], tuple(c for c, _, _ in ranked), {c: s for c, _, s in ranked})


def share(distractors: int, evidence: bool = True) -> int:
    """The level's noise, as a percentage of the passages given."""
    return round(100 * distractors / (distractors + (1 if evidence else 0)))


def without_answer(q: EvalQuestion) -> EvalQuestion:
    """The question as it must be answered when its evidence is taken away: the passages given do not say. Stating
    the real value then counts as wrong (it did not come from the documents)."""
    return replace(q, id=q.id + NONE_SUFFIX, kind="abstain", must_include=(),
                   must_not_include=tuple(dict.fromkeys(g[0] for g in q.must_include)),
                   expected="The documents given do not say: the passage with the answer was taken away for this test.",
                   rubric=(), mistakes=(), needed=0, evidence=(), page_refs=(), pages=())


def plans_for(settings: Settings, email: str | None, questions: Sequence[EvalQuestion], want: int,
              top_k: int = 30) -> list[Plan]:
    """Up to `want` questions that fit the test, taken in turn from every group, each with its passages: one real
    search per question tried, as the person's chat would make it (their permissions, their own Voyage key)."""
    from rag import credentials
    from rag.app import build_app
    from rag.eval.agent_eval import _open_as
    from rag.eval.questions import spread
    from rag.eval.trace import docs_from_manifest, locate
    from rag.tools import Tools

    db, prefs, effective, user = _open_as(settings, email, {}, None, None,
                                          "no such active account (use --user EMAIL)")
    try:
        rag = build_app(effective, deferred=True)
        try:
            docs = docs_from_manifest(rag.manifest, None)
            tools = Tools(rag, ("admin",) if user.is_admin else (), viewer=user.id)
            out: list[Plan] = []
            facts = [q for q in questions if q.kind == "facts" and q.evidence]
            with credentials.using(prefs.service_credentials(user.id)):
                for q in spread(facts, len(facts)):
                    ev = locate(q, docs)
                    if ev.method != "quote" or len(ev.groups) != 1 or len(ev.groups[0]) != 1:
                        continue  # decided without a search
                    got = tools.search_docs(q.question, top_k=top_k)
                    found = plan(q, ev, [(r["chunk_id"], r["text"], r["score"]) for r in got.get("results", [])])
                    if found:
                        out.append(found)
                    if len(out) >= want:
                        break
            return out
        finally:
            rag.close()
    finally:
        db.close()
