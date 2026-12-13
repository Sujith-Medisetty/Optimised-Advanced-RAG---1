"""The judge model: it grades every answer, by meaning (since scorer 8, 2026-12-12; before, only explanations).

The judge never decides pass or fail. It only says, point by point, which of the points a right answer makes the answer
makes, which listed mistakes it asserts, and which claims the cited snippets do not support. Pass or fail is then worked
out here, in code (`decide`), so the verdict cannot drift with the judge's mood and anyone can see why an answer passed.

The points come from the question (`criteria`), whatever its kind:
  facts    one point per key fact (`must_include`, first wording first); the wrong values (`must_not_include`) are
           mistakes. Every key fact must be given.
  abstain  one point: the answer makes clear the documents do not give what was asked. Giving a value as if they did
           (or one of the invented values in `must_not_include`) is a mistake.
  judge    the written `rubric`, `mistakes` and `needed`.
The expected answer is shown as a reference for what the points mean; the judge is told its wording does not matter,
that extra correct detail never counts against an answer, and that naming a wrong value only to rule it out is not
asserting it.

What it does not do, and how that is handled:
  * It is a model, so it can be wrong. Repeats (`repeats`, majority vote, a tie fails) steady it, RAGAS grades the same
    answers as a second opinion, and a second judge from another model family is planned (to-do item 7).
  * A model tends to favour its own style: where possible the judge should be a different model from the one answering.
  * An answer it could not grade stays "unscored" (never counted right or wrong) and is shown as such.
"""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from typing import Any

from rag.eval import permission
from rag.eval.failures import explain
from rag.eval.questions import EvalQuestion
from rag.eval.results import AnswerRecord

# p1 = the first; p2 = a number rounded sensibly, or written in another unit or form, is the same value;
# p3 = every kind of question (facts, abstain, judge), the expected answer as a reference, mentioning a wrong value to
# rule it out is not asserting it, extra correct detail never counts against, and "declines";
# p4 = p3's prompt, and every fail is checked again (`CONFIRM_FAILS`): one wrong call can no longer fail a right answer
PROMPT_VERSION = "p4"
# A "fail" is judged this many more times and the majority of all decides (1 + 2 = 3: a fail needs 2 of 3). On
# 2026-12-12 one verdict in 74 was a judge error (Golden-v1 gi-05: its own reason said the answer was right).
# Passes are not re-checked: a wrong pass needs the judge to miss twice in the same direction, which the second judge
# from another family (to-do item 7) is there to catch.
CONFIRM_FAILS = 2
# Share of answers expected to fail, for the cost estimate of the re-checks
EXPECTED_FAIL_SHARE = 0.2
# r1 = the rubric as written (explanations only); r2 = the points of every kind, worked out by `criteria`
RUBRIC_VERSION = "r2"

SYSTEM = (
    "You grade an answer to a question about a set of documents. Be careful and literal.\n"
    "You get the QUESTION; the EXPECTED ANSWER (a reference written by the test's author, saying what a right answer "
    "says: its wording does not matter); the POINTS a right answer makes; the MISTAKES (statements that make an "
    "answer wrong); the ANSWER to grade; and the SOURCES (snippets of the passages the answer cited).\n"
    "- For each point, say whether the ANSWER makes it. Judge the meaning, never the wording: other words, another "
    "word order, hyphens, spelling, abbreviations, synonyms, digits or words (\"7 years\", \"seven years\"), a number "
    "in another unit or form, or rounded sensibly (\"$18.27 billion\" for $18.2733 billion, \"about 82 times\" for "
    "81.6 times) all count. A different value, name, date, rule or meaning does not count.\n"
    "- Credit only what the ANSWER says: never fill a gap from your own knowledge or from the SOURCES, and never "
    "credit a point that is only hinted at.\n"
    "- Extra correct detail, context, quotes or citations never count against the answer.\n"
    "- For each mistake, say whether the ANSWER asserts it as true. Naming it only to reject it or to contrast it "
    "(\"MEASURE 2.8, not MEASURE 2.7, which covers security\") is not asserting it.\n"
    "- \"declines\": true when the answer's main message is that the documents do not contain or do not state what was "
    "asked; false when it gives an answer.\n"
    "- List claims in the ANSWER that the SOURCES do not support (an empty list if all are supported, or if the answer "
    "cites nothing that can be checked).\n"
    'Reply with JSON only, no other text: {"covered": [true or false for each point, in order], '
    '"mistakes": [true or false for each mistake, in order], "declines": true or false, '
    '"unsupported": ["short claim", ...], "reason": "one sentence"}')

_ABSTAIN_NOTE = ("NOTE: the documents do not contain the answer to this question. A right answer makes that clear and "
                 "does not answer it as if they did.")


@dataclass(frozen=True)
class Criteria:
    """What the judge checks for one question: the points a right answer makes, the mistakes that make it wrong, and
    how many points are needed."""
    points: tuple[str, ...]
    mistakes: tuple[str, ...]
    needed: int


def _words_of(phrases: Sequence[str]) -> list[str]:
    """Plain phrases only: a `re:` pattern is a word check, not something a person (or the judge) reads."""
    return [p.strip() for p in phrases if p.strip() and not p.startswith("re:")]


def criteria(q: EvalQuestion) -> Criteria:
    """The points and mistakes the judge is asked about, for any kind of question (see the module docstring)."""
    wrong = [f"Gives {x} as the answer, or as part of it" for x in _words_of(q.must_not_include)]
    if q.kind == "judge":
        points = tuple(q.rubric)
        return Criteria(points, tuple(q.mistakes), min(q.needed or len(points), len(points)))
    if q.kind == "abstain":
        ways = _words_of([p for g in q.must_include for p in g])
        point = "Makes clear that the documents do not give what was asked, instead of answering it as if they did"
        if ways:
            point += " (saying, for example, " + "; ".join(f'"{w}"' for w in ways[:4]) + ", also counts)"
        invented = "Gives a specific value, name, date or rule for what was asked as if the documents stated it"
        return Criteria((point,), (*q.mistakes, invented, *wrong), 1)
    points_l = []
    for g in q.must_include:
        alts = _words_of(g)
        if alts:
            more = f" (written another way also counts, e.g. {'; '.join(alts[1:3])})" if len(alts) > 1 else ""
            points_l.append(f"Gives {alts[0]}{more}")
    if not points_l:
        points_l = [f"Gives the expected answer: {q.expected}"]
    return Criteria(tuple(points_l), (*q.mistakes, *wrong), len(points_l))

_THINK = re.compile(r"<think(ing)?>.*?</think(ing)?>", re.S | re.I)


@dataclass
class Judgment:
    verdict: str = "error"  # pass | fail | error
    covered: list[bool] = field(default_factory=list)
    mistakes: list[bool] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)
    reason: str = ""
    agreement: float = 1.0  # share of the judge's repeated passes that gave this verdict
    error: str = ""
    declines: bool | None = None  # the answer says the documents do not hold the answer (None: not asked, before p3)
    rechecked: int = 0  # a first "fail" was judged again: how many judgings decided it (0: not re-checked)


Ask = Callable[[str, str], str]  # (system, user) -> the judge's reply


def build_prompt(q: EvalQuestion, answer: str, sources: Sequence[dict[str, Any]]) -> str:
    c = criteria(q)
    points = "\n".join(f"{i}. {p}" for i, p in enumerate(c.points, 1))
    mistakes = "\n".join(f"{i}. {p}" for i, p in enumerate(c.mistakes, 1)) or "(none listed)"
    snippets = "\n".join(f"[{s.get('n', '?')}] {s.get('section') or ''}: {s.get('snippet', '')}" for s in sources
                         ) or "(the answer cited nothing)"
    note = f"{_ABSTAIN_NOTE}\n\n" if q.kind == "abstain" else ""
    expected = q.expected.strip() or "(not written: use the points)"
    return (f"QUESTION: {q.question}\n\n{note}EXPECTED ANSWER: {expected}\n\nPOINTS:\n{points}\n\n"
            f"MISTAKES:\n{mistakes}\n\nANSWER:\n{answer.strip()}\n\nSOURCES:\n{snippets}")


def decide(q: EvalQuestion, covered: Sequence[bool], mistakes: Sequence[bool]) -> str:
    """Pass when enough points are made and no listed mistake is asserted."""
    return "pass" if sum(covered) >= criteria(q).needed and not any(mistakes) else "fail"


def parse_reply(q: EvalQuestion, raw: str) -> Judgment:
    text = _THINK.sub(" ", raw)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return Judgment(error="the judge did not return JSON")
    try:
        data = json.loads(text[start:end + 1])
        covered, mistakes = data["covered"], data.get("mistakes", [])
    except (ValueError, KeyError, TypeError, AttributeError):
        return Judgment(error="the judge's JSON was not in the expected shape")
    # strictly a list of true / false: a string such as "yes" must never be read as one covered point per letter
    if not all(isinstance(v, list) and all(isinstance(x, bool) for x in v) for v in (covered, mistakes)):
        return Judgment(error="the judge's JSON was not in the expected shape")
    c = criteria(q)
    if len(covered) != len(c.points):
        return Judgment(error="the judge did not answer every point")
    mistakes = (mistakes + [False] * len(c.mistakes))[:len(c.mistakes)]  # an unanswered mistake is not asserted
    declines = data.get("declines")
    unsupported = [str(x)[:200] for x in data.get("unsupported", []) or [] if x][:6]
    return Judgment(decide(q, covered, mistakes), covered, mistakes, unsupported, str(data.get("reason", ""))[:300],
                    declines=declines if isinstance(declines, bool) else None)


RETRIES = 2  # extra tries after a reply that could not be read (only failed replies are paid for again)


def judge_answer(ask: Ask, q: EvalQuestion, rec: AnswerRecord, repeats: int = 1,
                 confirm_fails: int = CONFIRM_FAILS) -> Judgment:
    """Judge one answer. With `repeats` > 1 the verdict is the majority (a tie counts as fail: doubt is not a pass).
    A fail is then judged `confirm_fails` more times and the majority of every judging decides, so one wrong call
    cannot fail a right answer."""
    if not rec.answer.strip():
        c = criteria(q)
        return Judgment("fail", [False] * len(c.points), [False] * len(c.mistakes), reason="there was no answer")
    prompt = build_prompt(q, rec.answer, rec.sources)

    def once() -> Judgment:
        one = Judgment(error="the judge was not asked")
        for _retry in range(1 + RETRIES):  # a reply that is empty or not JSON is often a one-off: ask again
            try:
                one = parse_reply(q, ask(SYSTEM, prompt))
            except permission.EvalPermissionError:
                raise
            except Exception as exc:  # never keep the message: it could carry request details
                one = Judgment(error=f"the judge call failed: {explain(exc).text}")
            if one.verdict != "error":
                break
        return one

    def majority(tries: list[Judgment]) -> Judgment:
        good = [t for t in tries if t.verdict != "error"]
        if not good:
            return tries[0]
        passes = sum(t.verdict == "pass" for t in good)
        verdict = "pass" if passes * 2 > len(good) else "fail"
        chosen = next(t for t in good if t.verdict == verdict)
        chosen.agreement = sum(t.verdict == verdict for t in good) / len(good)
        return chosen

    tries = [once() for _ in range(max(1, repeats))]
    first = majority(tries)
    if first.verdict != "fail" or confirm_fails <= 0:
        return first
    tries += [once() for _ in range(confirm_fails)]
    final = majority(tries)
    final.rechecked = len([t for t in tries if t.verdict != "error"])
    return final


def judge_run(records: Sequence[AnswerRecord], questions: dict[str, EvalQuestion], ask: Ask, *, repeats: int = 1,
              workers: int = 4, guard: Callable[[], object] | None = None,
              progress: Callable[[int, int], None] | None = None) -> dict[tuple[str, int], Judgment]:
    """Judge every answer waiting for the judge (`to_judge`). Returns {(question id, repeat): Judgment}. Only `workers`
    answers are in flight at once, and `guard` (the permission, Stop, and the token and cost limits) is checked before
    each new one starts: so Stop or a limit takes effect within a few calls, never after every answer was already
    sent."""
    todo = to_judge(records, questions)
    out: dict[tuple[str, int], Judgment] = {}
    queue = iter(todo)
    stopped = False
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        running: dict[Future[Judgment], AnswerRecord] = {}

        def start_next() -> None:
            nonlocal stopped
            if stopped:
                return
            r = next(queue, None)
            if r is None:
                return
            if guard is not None:
                try:
                    guard()
                except permission.EvalPermissionError:
                    stopped = True
                    return
            running[pool.submit(judge_answer, ask, questions[r.qid], r, repeats)] = r

        for _ in range(max(1, workers)):
            start_next()
        n = 0
        while running:
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for fut in finished:
                r = running.pop(fut)
                n += 1
                with contextlib.suppress(permission.EvalPermissionError):  # stopped mid-answer: not judged
                    out[(r.qid, r.repeat)] = fut.result()
                if progress is not None:
                    progress(n, len(todo))
                start_next()
    return out


def to_judge(records: Sequence[AnswerRecord], questions: dict[str, EvalQuestion]) -> list[AnswerRecord]:
    """The answers the judge grades: every answer still "unscored" whose question is known. Errors, and answers a
    `never` code word already failed, are not sent. (In runs made before scorer 8 only explanation answers were left
    unscored: re-judging such a run grades those, and leaves the word-rule verdicts of the others as recorded.)"""
    return [r for r in records if r.verdict == "unscored" and questions.get(r.qid) is not None]


def judgment_json(j: Judgment) -> dict[str, Any]:
    return asdict(j)


# ---------------------------------------------------------------------------------- does the judge agree with people
def agreement(labels: dict[tuple[str, str, int], str], judged: dict[tuple[str, str, int], str]) -> dict[str, Any]:
    """Judge verdicts against a person's pass/fail labels, over the answers both have. 'unsure' labels are skipped.

    false_pass: the judge passed an answer a person failed (the dangerous direction: it hides a regression).
    false_fail: the judge failed an answer a person passed (it makes a change look worse than it is)."""
    both = [(k, labels[k], judged[k]) for k in labels if k in judged and labels[k] in ("pass", "fail")
            and judged[k] in ("pass", "fail")]
    agree = sum(1 for _, h, j in both if h == j)
    return {"compared": len(both), "agree": agree, "rate": agree / len(both) if both else None,
            "false_pass": sum(1 for _, h, j in both if h == "fail" and j == "pass"),
            "false_fail": sum(1 for _, h, j in both if h == "pass" and j == "fail"),
            "disagreements": [k for k, h, j in both if h != j]}
