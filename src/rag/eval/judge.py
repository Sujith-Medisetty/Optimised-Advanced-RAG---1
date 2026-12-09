"""A judge model for the answers that have no single right phrase (explanations, comparisons, "which of these").

The judge never decides pass or fail. It only says, point by point, which parts of a written rubric the answer clearly
states, which listed mistakes it makes, and which claims the cited snippets do not support. Pass or fail is then worked
out here, in code, from the question's `needed` count: so the verdict cannot drift with the judge's mood, and anyone can
see exactly why an answer passed or failed.

What it does not do, and how that is handled:
  * It is a model, so it can be wrong. Its numbers are only trusted after `agreement()` against answers a person graded
    (see `rag eval-labels`), and reports say "not validated" until then.
  * A model tends to favour its own style: where possible the judge should be a different model from the one answering.
  * It never receives the expected answer's wording as "the" answer, only the rubric; and it is told to credit only what
    the answer says, never what it could have said.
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

# p1 = the first; p2 = a number rounded sensibly, or written in another unit or form, is the same value
PROMPT_VERSION = "p2"
RUBRIC_VERSION = "r1"

SYSTEM = (
    "You grade an answer to a question about a document. Be strict and literal.\n"
    "You get the QUESTION, a RUBRIC (points a good answer covers), MISTAKES (statements that make an answer wrong), "
    "the ANSWER, and SOURCES (short snippets the answer cited).\n"
    "- For each rubric point say whether the ANSWER clearly states it. The meaning counts, the exact words do not. "
    "Credit only what the answer actually says: never fill a gap from your own knowledge, and never credit a point "
    "that is only hinted at.\n"
    "- A number is the same value when it is rounded sensibly or written in another unit or form: \"$18.27 billion\" "
    "covers a point that says $18.2733 billion, \"about 82 times\" covers 81.6 times, \"$8.1B a year\" covers 8.1 "
    "billion annually. A different value is not the same value.\n"
    "- For each mistake say whether the ANSWER makes it.\n"
    "- List claims in the ANSWER that the SOURCES do not support (an empty list if all are supported, or if the answer "
    "cites nothing that can be checked).\n"
    'Reply with JSON only, no other text: {"covered": [true or false for each rubric point, in order], '
    '"mistakes": [true or false for each mistake, in order], "unsupported": ["short claim", ...], '
    '"reason": "one sentence"}')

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


Ask = Callable[[str, str], str]  # (system, user) -> the judge's reply


def build_prompt(q: EvalQuestion, answer: str, sources: Sequence[dict[str, Any]]) -> str:
    rubric = "\n".join(f"{i}. {p}" for i, p in enumerate(q.rubric, 1))
    mistakes = "\n".join(f"{i}. {p}" for i, p in enumerate(q.mistakes, 1)) or "(none listed)"
    snippets = "\n".join(f"[{s.get('n', '?')}] {s.get('section') or ''}: {s.get('snippet', '')}" for s in sources
                         ) or "(the answer cited nothing)"
    return (f"QUESTION: {q.question}\n\nRUBRIC:\n{rubric}\n\nMISTAKES:\n{mistakes}\n\nANSWER:\n{answer.strip()}\n\n"
            f"SOURCES:\n{snippets}")


def decide(q: EvalQuestion, covered: Sequence[bool], mistakes: Sequence[bool]) -> str:
    """Pass when enough rubric points are covered and no listed mistake is made."""
    need = q.needed or len(q.rubric)
    return "pass" if sum(covered) >= need and not any(mistakes) else "fail"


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
    if len(covered) != len(q.rubric):
        return Judgment(error="the judge did not answer every rubric point")
    mistakes = (mistakes + [False] * len(q.mistakes))[:len(q.mistakes)]
    unsupported = [str(x)[:200] for x in data.get("unsupported", []) if x][:6]
    return Judgment(decide(q, covered, mistakes), covered, mistakes, unsupported, str(data.get("reason", ""))[:300])


RETRIES = 2  # extra tries after a reply that could not be read (only failed replies are paid for again)


def judge_answer(ask: Ask, q: EvalQuestion, rec: AnswerRecord, repeats: int = 1) -> Judgment:
    """Judge one answer. With `repeats` > 1 the verdict is the majority (a tie counts as fail: doubt is not a pass)."""
    if not rec.answer.strip():
        return Judgment("fail", [False] * len(q.rubric), [False] * len(q.mistakes), reason="there was no answer")
    prompt = build_prompt(q, rec.answer, rec.sources)
    tries: list[Judgment] = []
    for _ in range(max(1, repeats)):
        for _retry in range(1 + RETRIES):  # a reply that is empty or not JSON is often a one-off: ask again
            try:
                one = parse_reply(q, ask(SYSTEM, prompt))
            except permission.EvalPermissionError:
                raise
            except Exception as exc:  # never keep the message: it could carry request details
                one = Judgment(error=f"the judge call failed: {explain(exc).text}")
            if one.verdict != "error":
                break
        tries.append(one)
    good = [t for t in tries if t.verdict != "error"]
    if not good:
        return tries[0]
    passes = sum(t.verdict == "pass" for t in good)
    verdict = "pass" if passes * 2 > len(good) else "fail"
    chosen = next(t for t in good if t.verdict == verdict)
    chosen.agreement = sum(t.verdict == verdict for t in good) / len(good)
    return chosen


def judge_run(records: Sequence[AnswerRecord], questions: dict[str, EvalQuestion], ask: Ask, *, repeats: int = 1,
              workers: int = 4, guard: Callable[[], object] | None = None,
              progress: Callable[[int, int], None] | None = None) -> dict[tuple[str, int], Judgment]:
    """Judge every answer of a judge-type question. Returns {(question id, repeat): Judgment}. Only `workers` answers
    are in flight at once, and `guard` (the permission, Stop, and the token and cost limits) is checked before each
    new one starts: so Stop or a limit takes effect within a few calls, never after every answer was already sent."""
    todo = [r for r in records if questions.get(r.qid) is not None and questions[r.qid].kind == "judge"]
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
