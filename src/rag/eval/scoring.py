"""Scoring an answer against a question: exact checks first, no model involved.

What this can and cannot tell:
  * `facts` is reliable when the right answer has a distinctive number, name or phrase.
  * `abstain` uses a list of "the document does not say" phrases. It is a heuristic: a model that refuses in an
    unusual way is counted wrong (shown in the failures list, so it can be seen and the list extended).
  * `judge` questions are never scored here.
Citation accuracy is reported separately from correctness: an answer can be right with a wrong or missing page.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from rag.eval.questions import EvalQuestion

ABSTAIN_PHRASES = (
    "does not state", "doesn't state", "is not stated", "isn't stated", "not stated", "does not say", "doesn't say",
    "not specified", "does not specify", "doesn't specify", "not mentioned", "no mention", "not in the document",
    "not in the documents", "not in the files", "does not contain", "doesn't contain", "does not provide",
    "doesn't provide", "not provided", "not given", "does not give", "does not name", "not named", "not addressed",
    "no information", "cannot find", "can't find", "could not find", "couldn't find", "unable to find",
    "not included", "does not appear", "doesn't appear", "is not covered", "not covered",
    "cannot be answered", "can't be answered", "cannot be calculated", "cannot be determined", "cannot be derived",
    "no cost or margin", "no column", "unanswerable", "not identified", "does not identify", "not disclosed",
    "not named in", "no names",
)

_THINK = re.compile(r"<think(ing)?>.*?</think(ing)?>", re.S | re.I)
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")
_SPACE_PERCENT = re.compile(r"\s+%")


def norm(text: str) -> str:
    """Lower case, no Markdown emphasis, no thousands commas, one space between words: so '60 million' matches
    '**60 million**' and '1,000' matches '1000'."""
    text = _THINK.sub(" ", text).replace(" ", " ").replace("’", "'")
    text = _THOUSANDS.sub("", re.sub(r"[*_`]+", "", text.lower()))
    return re.sub(r"\s+", " ", _SPACE_PERCENT.sub("%", text)).strip()


SCORER_VERSION = 2  # recorded with every run: 1 = the phrase list only; 2 = the phrase list plus the patterns below

_NEG = r"(?:does not|do not|did not|is not|are not|was not|were not|has not|have not|cannot|can not|will not|" \
       r"doesn't|don't|didn't|isn't|aren't|wasn't|weren't|hasn't|haven't|can't|couldn't|could not|unable to)"
_VERB = (r"(?:name|give|fix|state|say|specify|list|contain|provide|identify|mention|include|disclose|offer|show|set|"
         r"publish|report|reveal|define|indicate|address|cover|record|supply|detail|determine|find|know|derive|"
         r"calculate|compute|quantify|attribute|break down)")
ABSTAIN_PATTERNS = (
    re.compile(rf"\b{_NEG}\s+(?:\w+\s+){{0,3}}?{_VERB}\b"),  # "does not fix a calendar date", "do not contain a figure"
    re.compile(r"\bno\s+(?:\w+\s+){0,4}?(?:is|are|was|were)\s+(?:given|stated|named|specified|provided|listed|"
               r"identified|mentioned|disclosed|fixed|published|available|set)\b"),  # "no calendar date is given"
    re.compile(r"\b(?:has|have|there is|there are|gives|give|is|are) no\s+(?:\w+\s+){0,3}?(?:date|dates|name|names|figure|"
               r"number|amount|value|information|details?|list)\b"),  # "has no fixed calendar date", "gives no figure"
    re.compile(r"\bnot\s+(?:yet\s+)?(?:given|stated|named|specified|provided|listed|identified|disclosed|published|"
               r"fixed|available|determined|set)\b"),  # "the date is not yet fixed"
)


def says_not_in_document(answer: str) -> bool:
    """The answer says the information is not there. A phrase list first (the first version of this check), then
    patterns for the many ways a model words it ("does not fix", "no date is given", "could not identify"). It cannot
    tell a refusal from a real answer that happens to contain a negation: an abstain question lists in
    `must_not_include` the values that would be invented, which fails an answer that gives one."""
    text = norm(answer)
    return any(p in text for p in ABSTAIN_PHRASES) or any(r.search(text) for r in ABSTAIN_PATTERNS)


@dataclass(frozen=True)
class Score:
    verdict: str  # pass | fail | unscored | error
    missing: tuple[str, ...] = ()  # the first phrase of each group that was not found
    forbidden: tuple[str, ...] = ()  # forbidden phrases that were found
    anchors: float | None = None  # share of must_include groups met (the only signal for judge questions)
    page_ok: bool | None = None  # a cited page matches; None when no page is expected
    abstained: bool = False


def has_phrase(phrase: str, text: str) -> bool:
    """`text` is already normalised. A phrase written as `re:...` is a regular expression (for numbers that must
    not match inside longer ones); anything else is a plain, case-insensitive phrase."""
    if phrase.startswith("re:"):
        return re.search(phrase[3:], text) is not None
    return norm(phrase) in text


def _groups_met(question: EvalQuestion, text: str) -> tuple[list[str], int]:
    missing = [g[0] for g in question.must_include if not any(has_phrase(p, text) for p in g)]
    return missing, len(question.must_include) - len(missing)


def page_matches(question: EvalQuestion, sources: Sequence[dict[str, Any]]) -> bool | None:
    """Does a cited source point to an expected page (and file, if the question names one)?"""
    if not question.pages:
        return None
    want = set(question.pages)
    for s in sources:
        if question.source and question.source.lower() not in str(s.get("path", "")).lower():
            continue
        start, end = s.get("page_start"), s.get("page_end") or s.get("page_start")
        if isinstance(start, int) and isinstance(end, int) and want & set(range(start, end + 1)):
            return True
    return False


def score_answer(question: EvalQuestion, answer: str, sources: Sequence[dict[str, Any]] = (),
                 error: str = "") -> Score:
    if error or not answer.strip():
        return Score("error", page_ok=page_matches(question, sources) if answer.strip() else None)
    text = norm(answer)
    forbidden = tuple(p for p in question.must_not_include if has_phrase(p, text))
    missing, met = _groups_met(question, text)
    anchors = met / len(question.must_include) if question.must_include else None
    page_ok = page_matches(question, sources)
    if question.kind == "judge":
        return Score("unscored", tuple(missing), forbidden, anchors, page_ok)
    if question.kind == "abstain":
        said = says_not_in_document(answer)
        return Score("pass" if said and not forbidden else "fail", (), forbidden, anchors, None, said)
    ok = not missing and not forbidden
    return Score("pass" if ok else "fail", tuple(missing), forbidden, anchors, page_ok)
