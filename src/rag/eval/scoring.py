"""Scoring an answer against a question: exact checks first, no model involved.

What this can and cannot tell:
  * `facts` is reliable when the right answer has a distinctive number, name or phrase.
  * `abstain` passes only when the answer LEADS with "the document does not say" (its first sentence, phrase list and
    patterns) and gives none of the invented values in `must_not_include`. It is a heuristic: a model that refuses in
    an unusual way is counted wrong (shown in the failures list, so it can be seen and the list extended).
  * `judge` questions are never scored here.
Citations are reported separately from correctness (an answer can be right with a wrong or missing page): "cited page
overlap" (any cited range touches an expected page) and the strict "citation accuracy" (a cited source of at most
three pages includes an expected page).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from rag.eval.questions import EvalQuestion
from rag.eval.textnorm import DASH, unify

ABSTAIN_PHRASES = (
    "does not state", "doesn't state", "is not stated", "isn't stated", "not stated", "does not say", "doesn't say",
    "not specified", "does not specify", "doesn't specify", "not mentioned", "no mention", "not in the document",
    "not in the documents", "not in the files", "does not contain", "doesn't contain", "does not provide",
    "doesn't provide", "not provided", "not given", "does not give", "does not name", "not named", "not addressed",
    "no information", "cannot find", "can't find", "could not find", "couldn't find", "unable to find",
    "not included", "does not appear", "doesn't appear", "is not covered", "not covered",
    "cannot be answered", "can't be answered", "cannot be calculated", "cannot be determined", "cannot be derived",
    "no cost or margin", "no column", "unanswerable", "not identified", "does not identify", "not disclosed",
    "not named in", "no names", "is silent", "are silent", "silent on",
)

_THINK = re.compile(r"<think(ing)?>.*?</think(ing)?>", re.S | re.I)
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")
_SPACE_PERCENT = re.compile(r"\s+%")
_PER_CENT = re.compile(r"(?<=\d)\s*(?:per\s?cent|percent|pct)\b")


def norm(text: str) -> str:
    """Lower case, no Markdown emphasis, no thousands commas, one space between words, and the formatting the
    evidence trace ignores too (`textnorm.unify`): so '60 million' matches '**60 million**', '1,000' matches '1000',
    'CO₂' and 'CO<sub>2</sub>' match 'CO2', and '21–57' (any dash or minus sign) matches '21-57'."""
    text = unify(_THINK.sub(" ", text))
    text = _THOUSANDS.sub("", re.sub(r"[*_`]+", "", text.lower()))
    text = _PER_CENT.sub("%", _SPACE_PERCENT.sub("%", text))
    return re.sub(r"\s+", " ", text).strip()


# recorded with every run: 1 = the phrase list only; 2 = the phrase list plus the patterns below; 3 = an abstain answer
# must lead with the refusal (its first sentence) and a number never matches inside a longer one ("5%" not in "15%");
# 4 = a refusal after one sentence of context counts; 5 = Unicode compatibility forms, every dash and minus sign,
# curly quotes and inline tags are made the same on both sides ("CO₂" = "CO<sub>2</sub>" = "CO2", "21–57" = "21-57");
# 6 = a lead that says the thing does not exist counts as a refusal ("There's no MEASURE 2.14", "None — it defines no
# fines", "It sets no minimum threshold", "no such rule"), whatever the noun; 7 = "never" refusals ("the name is never
# given", "the story never names him") and "does not put a number on it"
SCORER_VERSION = 7

_NEG = r"(?:does not|do not|did not|is not|are not|was not|were not|has not|have not|cannot|can not|will not|" \
       r"doesn't|don't|didn't|isn't|aren't|wasn't|weren't|hasn't|haven't|can't|couldn't|could not|unable to)"
_VERB = (r"(?:name|give|fix|state|say|specify|list|contain|provide|identify|mention|include|disclose|offer|show|set|"
         r"publish|report|reveal|define|indicate|address|cover|record|supply|detail|determine|find|know|derive|"
         r"calculate|compute|quantify|attribute|break down|have|enumerate|itemi[sz]e|exist|appear|put|attach)")
ABSTAIN_PATTERNS = (
    re.compile(rf"\b{_NEG}\s+(?:\w+\s+){{0,3}}?{_VERB}\b"),  # "does not fix a calendar date", "do not contain a figure"
    re.compile(r"\bno\s+(?:\w+\s+){0,4}?(?:is|are|was|were)\s+(?:given|stated|named|specified|provided|listed|"
               r"identified|mentioned|disclosed|fixed|published|available|set)\b"),  # "no calendar date is given"
    # "has no fixed calendar date", "gives no figure"
    re.compile(r"\b(?:has|have|there is|there are|gives|give|is|are) no\s+(?:\w+\s+){0,3}?"
               r"(?:date|dates|name|names|figure|number|amount|value|information|details?|list)\b"),
    re.compile(r"\bno\s+(?:\w+\s+){0,4}?(?:can|could)\s+be\s+(?:given|stated|named|determined|identified|derived|"
               r"computed|calculated|found|confirmed)\b"),  # "no fixed calendar date can be given"
    re.compile(r"\bnot\s+(?:yet\s+)?(?:given|stated|named|specified|provided|listed|identified|disclosed|published|"
               r"fixed|available|determined|set)\b"),  # "the date is not yet fixed"
    # the thing asked about does not exist: "there's no MEASURE 2.14", "it sets no minimum threshold", "defines no
    # fines" (any noun: only the answer's lead is read, so a later "there is no other way" does not count)
    re.compile(r"\b(?:there(?:'s| is| are| was| were)|it has|it sets|sets|set|defines|define|specifies|specify|"
               r"imposes|impose|prescribes|prescribe|establishes|establish|includes|include|lists|list|contains|"
               r"contain|gives|provides|names|mentions|creates|carries) no\b"),
    re.compile(r"\bno such\b"),  # "there is no such subcategory"
    # "the officer's name is never given", "the story never names him" (only the lead is read, as above)
    re.compile(r"\b(?:is|are|was|were)\s+never\s+(?:given|stated|named|mentioned|specified|revealed|identified|"
               r"disclosed|provided|listed|set)\b"),
    re.compile(r"\bnever\s+(?:names?|gives?|says?|states?|mentions?|reveals?|identif(?:y|ies)|specif(?:y|ies)|"
               r"discloses?|provides?|lists?)\b"),
    re.compile(r"^\W*none\b\s*[—–\-:,.;]"),  # "None — the framework defines no penalties" (a lead of "None", not "No")
)


def says_not_in_document(answer: str) -> bool:
    """The text says the information is not there. A phrase list first (the first version of this check), then
    patterns for the many ways a model words it ("does not fix", "no date is given", "could not identify"). On its own
    it cannot tell a refusal from an answer that invents a value and adds a negation somewhere: `abstains` therefore
    only looks at the answer's first sentence, and `must_not_include` fails an answer that gives an invented value."""
    text = norm(answer)
    return any(p in text for p in ABSTAIN_PHRASES) or any(r.search(text) for r in ABSTAIN_PATTERNS)


# a label some answers start with ("**Short answer:** the sources ..."): the sentence after it is the real lead
_LABEL = re.compile(r"^(?:#+\s*)?(?:the\s+)?(?:short answer|in short|answer|tl;?dr|summary|bottom line|briefly)"
                    r"\s*[:\-—–]\s*")
_SENTENCE_END = re.compile(r"[.!?][\"”')\]]*(?=\s|$)")
_ABBREVIATIONS = {"e.g", "i.e", "art", "arts", "cf", "vs", "etc", "para", "paras", "p", "pp", "approx", "ca", "fig",
                  "ch", "sec", "mr", "ms", "dr", "inc", "ltd", "u.s", "u.k"}


def _first_sentence(text: str) -> str:
    for m in _SENTENCE_END.finditer(text):
        word = re.search(r"([a-z.]+)$", text[:m.start()])
        token = word.group(1).strip(".") if word else ""
        if text[m.start()] == "." and (token in _ABBREVIATIONS or len(token) == 1 and token.isalpha()
                                       or token == "no" and re.match(r"\s*\d", text[m.end():])):
            continue  # "e.g.", "Art. 5", "No. 909/2014": not the end of the sentence
        return text[:m.end()]
    return text


def lead(answer: str) -> str:
    """The answer's first sentence (normalised), after a leading label such as "Short answer:". When that sentence is
    only a word or three ("No.", "Not stated."), the next sentence is added: it carries the reason."""
    text = _LABEL.sub("", norm(answer), count=1)
    first = _first_sentence(text)
    if len(first.split()) <= 3:
        first = (first + " " + _first_sentence(text[len(first):].lstrip())).strip()
    return first


_CONTRAST = re.compile(r"(?:however|but|unfortunately|yet|although|that said)\b")


def lead_two(answer: str) -> str:
    """The first two sentences: an answer may give the context it did find first ("Six responses were received.")
    and then say that what was asked is not there ("However, the names are not given.")."""
    text = _LABEL.sub("", norm(answer), count=1)
    first = lead(answer)
    rest = text[len(first):].lstrip() if text.startswith(first) else text
    return (first + " " + _first_sentence(rest)).strip()


def abstains(question: EvalQuestion, answer: str) -> bool:
    """An abstain answer must LEAD with the refusal: its first sentence says the information is not there
    (or the second, when it opens with "However" or "But" after a sentence of context). A refusal
    buried after an invented answer ("It enters into force on 1 January 2027, although the date is not set") or a
    question back ("Which service do you mean?") is not one. An abstain question may list in `must_include` its own
    ways of saying so (e.g. "a single paragraph" for "which requirements does Article 29a list?"), accepted in the lead
    like the generic phrases."""
    first = lead(answer)
    if says_not_in_document(first):
        return True
    second = lead_two(answer)[len(first):].strip()
    if _CONTRAST.match(second) and says_not_in_document(second):
        return True  # "Six responses were received. However, the names are not given.": context, then the refusal
    return bool(question.must_include) and not _groups_met(question, first)[0]


@dataclass(frozen=True)
class Score:
    verdict: str  # pass | fail | unscored | error
    missing: tuple[str, ...] = ()  # the first phrase of each group that was not found
    forbidden: tuple[str, ...] = ()  # forbidden phrases that were found
    anchors: float | None = None  # share of must_include groups met (the only signal for judge questions)
    page_ok: bool | None = None  # a cited source's pages overlap an expected page; None when no page is expected
    abstained: bool = False
    page_exact: bool | None = None  # a cited source of at most MAX_CITED_PAGES pages includes an expected page


def _plain(needle: str) -> re.Pattern[str]:
    """A plain phrase as a pattern: a needle that starts or ends with a digit must not match inside a longer number,
    so "5%" is not found in "15%" or "0.5%", "8%" not in "18%" and "15" not in "2015" or "15.5"."""
    body = re.escape(needle)
    if needle[:1].isdigit():
        body = r"(?<![\d.,])" + body
    if needle[-1:].isdigit():
        if re.search(r"\.\d+$", needle):
            body += "0*"  # "981.1" is the same number as "981.10"
        body += r"(?![\d]|[.,]\d)"
    return re.compile(body)


def has_phrase(phrase: str, text: str) -> bool:
    """`text` is already normalised. A phrase written as `re:...` is a regular expression (for whole words such as
    "re:\\bdan\\b"); anything else is a plain, case-insensitive phrase, where numbers match only as whole numbers."""
    if phrase.startswith("re:"):
        return re.search(DASH.sub("-", phrase[3:]), text) is not None  # the text's dashes are all "-" now
    needle = norm(phrase)
    if not needle:
        return False
    if not (needle[:1].isdigit() or needle[-1:].isdigit()):
        return needle in text
    return _plain(needle).search(text) is not None


def _groups_met(question: EvalQuestion, text: str) -> tuple[list[str], int]:
    missing = [g[0] for g in question.must_include if not any(has_phrase(p, text) for p in g)]
    return missing, len(question.must_include) - len(missing)


MAX_CITED_PAGES = 3  # a cited source longer than this cannot be said to point at the page


def _cited_spans(question: EvalQuestion, sources: Sequence[dict[str, Any]],
                 names: Sequence[str] | None = None) -> list[tuple[int, int]]:
    """The page ranges of the cited sources from the question's file(s) (`names`, default: all it points to)."""
    want = [n.lower() for n in (question.sources() if names is None else names)]
    spans = []
    for s in sources:
        path = str(s.get("path", "")).lower()
        if want and not any(n in path for n in want):
            continue
        start, end = s.get("page_start"), s.get("page_end") or s.get("page_start")
        if isinstance(start, int) and isinstance(end, int):
            spans.append((start, end))
    return spans


def page_matches(question: EvalQuestion, sources: Sequence[dict[str, Any]]) -> bool | None:
    """Cited page overlap: does any cited source's page range include an expected page (and file, if the question
    names one)? Loose: a source covering pages 1-40 counts for page 14. See `page_exact` for the strict check. With
    pages per file (an answer from several files), every file needs such a citation."""
    if question.page_refs:
        refs = [(n, set(p)) for n, p in question.page_refs if p]
        return all(any(want & set(range(a, b + 1)) for a, b in _cited_spans(question, sources, [n]))
                   for n, want in refs) if refs else None
    if not question.pages:
        return None
    want = set(question.pages)
    return any(want & set(range(a, b + 1)) for a, b in _cited_spans(question, sources))


def page_exact(question: EvalQuestion, sources: Sequence[dict[str, Any]]) -> bool | None:
    """Citation accuracy (strict): a cited source spans at most MAX_CITED_PAGES pages and includes an expected page.
    None when the question expects no page. With pages per file, every file needs such a citation."""
    if question.page_refs:
        refs = [(n, set(p)) for n, p in question.page_refs if p]
        return all(any(b - a + 1 <= MAX_CITED_PAGES and want & set(range(a, b + 1))
                       for a, b in _cited_spans(question, sources, [n])) for n, want in refs) if refs else None
    if not question.pages:
        return None
    want = set(question.pages)
    return any(b - a + 1 <= MAX_CITED_PAGES and want & set(range(a, b + 1)) for a, b in _cited_spans(question, sources))


def score_answer(question: EvalQuestion, answer: str, sources: Sequence[dict[str, Any]] = (),
                 error: str = "") -> Score:
    if error or not answer.strip():
        return Score("error")
    text = norm(answer)
    forbidden = tuple(p for p in question.must_not_include if has_phrase(p, text))
    missing, met = _groups_met(question, text)
    anchors = met / len(question.must_include) if question.must_include else None
    page_ok, exact = page_matches(question, sources), page_exact(question, sources)
    if question.kind == "judge":
        return Score("unscored", tuple(missing), forbidden, anchors, page_ok, page_exact=exact)
    if question.kind == "abstain":
        said = abstains(question, answer)
        return Score("pass" if said and not forbidden else "fail", (), forbidden, anchors, None, said)
    ok = not missing and not forbidden
    return Score("pass" if ok else "fail", tuple(missing), forbidden, anchors, page_ok, page_exact=exact)
