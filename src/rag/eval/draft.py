"""Draft evaluation questions from whole documents with a model, up to 50 at a time.

How it works, and why it is built this way:
  * COVERAGE. A document is cut along its own section headings into *units* of real text (about 1.5k to 9k characters).
    The questions are spread over every unit (long sections get more, but not in proportion), so the whole document is
    covered. With fewer questions than units, units are picked at even steps; a repeat draft starts elsewhere.
  * REAL TEXT, NEVER SUMMARIES. Every call is given the actual passages of one unit (or two distant units, for
    "hard" questions that need both). A summary would lose or bend the numbers and wording an answer key depends on.
  * KINDS. Exact facts and explanations (both checked by the judge against the points written) and "the document does
    not say" questions (to catch invented answers).
  * TWO CHECKS. (1) Grounding, in code: the facts and quotes the model gives must appear word for word in the text.
    (2) Answer-back, by two more calls: the question is answered from the text alone, that answer is compared with the
    answer key by meaning, and the question is dropped when they differ. Dropped questions are counted by reason,
    never hidden.
  * HUMAN LAST. Every draft is stored as `pending` and counts for nothing until a person approves it.
"""

from __future__ import annotations

import json
import math
import random
import re
import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from rag.eval.failures import Failure, explain
from rag.eval.questions import parse_question, question_dict
from rag.eval.textnorm import loose, unify, words
from rag.thinking import shown_so_far, strip_thinking

Ask = Callable[[str, str], str]

MAX_QUESTIONS = 50
TOP_UP_ROUNDS = 4  # extra rounds that replace the drafts the checks left out, so the count asked for is reached
TOP_UP_SPARE = 0.5  # a replacement round asks for this much more than is missing: about a third fail the checks too
CALL_RETRIES = 2  # a temporary provider error (busy, down, timeout) is tried again this many times, after a pause
RETRY_PAUSE = 8.0  # seconds before the first retry; doubled for the next
PER_CALL = 5  # questions one call writes: more and quality drops
PER_PAIR_CALL = 2
UNIT_CHARS = 9000
MIN_UNIT_CHARS = 1500
CHARS_PER_QUESTION = 600  # a unit can honestly support about one question per this much text
KINDS = ("facts", "judge", "abstain")
SHARES = {"facts": 0.6, "judge": 0.3, "abstain": 0.1}
PAIR_SHARE = {"easy": 0.0, "mixed": 0.2, "hard": 0.5}
GROUPS = {"facts": "drafted-facts", "judge": "drafted-explain", "abstain": "drafted-not-in-document"}


@dataclass(frozen=True)
class Piece:
    text: str
    page_start: int | None
    page_end: int | None
    section: str


@dataclass
class Unit:
    file: str
    label: str
    pieces: list[Piece]

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.pieces)


@dataclass
class Options:
    n: int = 10
    complexity: str = "mixed"
    kinds: tuple[str, ...] = KINDS
    check: bool = True
    instructions: str = ""
    seed: int = 0


@dataclass
class Job:
    kind: str
    k: int
    units: list[Unit]

    @property
    def text(self) -> str:
        return "\n\n=====\n\n".join(u.text for u in self.units)


@dataclass
class Result:
    drafted: list[dict[str, Any]] = field(default_factory=list)
    dropped: Counter[str] = field(default_factory=Counter)
    asked: int = 0
    notes: list[str] = field(default_factory=list)


# ------------------------------------------------------------------------------------------------ text helpers
def norm(text: str, footnotes: bool = True) -> str:
    """Lower case, one kind of quote and dash, no markdown or table marks, single spaces: so a quote the model copied
    still matches the document text after the parser's formatting (see `textnorm.unify`: "CO₂" and "CO<sub>2</sub>"
    are "CO2", a footnote mark "CDR<sup>47</sup>" is "CDR47", as a plain-text PDF reader gives them)."""
    t = re.sub(r"[*_`|#>]", " ", unify(text, footnotes))
    return " ".join(t.lower().split())


def contains(text: str, quote: str) -> bool:
    """`quote` is in `text` word for word, or with only its formatting different (spacing, punctuation, symbols, table
    marks: `textnorm.loose`). Too-short quotes need the exact form (loosely they would match almost anything)."""
    if _within(norm(text), norm(quote)):
        return True
    lq = loose(quote)
    return len(lq) >= 12 and _within(loose(text), lq)


def _within(text: str, needle: str) -> bool:
    """`needle` is in `text`, and a number at either end of it is a whole number there: "5 days" is not in "45 days",
    "12" is not in "2012" or "12.5"."""
    if not needle or needle not in text:
        return not needle
    if not (needle[0].isdigit() or needle[-1].isdigit()):
        return True
    pattern = (r"(?<![\d.,])" if needle[0].isdigit() else "") + re.escape(needle) \
        + (r"(?!\d|[.,]\d)" if needle[-1].isdigit() else "")
    return re.search(pattern, text) is not None


_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def similar(a: str, b: str) -> bool:
    """Two questions that say the same thing. Never when their numbers differ: "in 2023?" and "in 2024?" share every
    other word and are different questions."""
    na, nb = norm(a), norm(b)
    if set(_NUMBER.findall(na)) != set(_NUMBER.findall(nb)):
        return False
    x, y = set(na.split()), set(nb.split())
    return bool(x and y) and len(x & y) / len(x | y) >= 0.75


# ------------------------------------------------------------------------------------------------ units
def build_units(files: Mapping[str, Sequence[Piece]]) -> list[Unit]:
    """Cut each file along its section headings into units of real text. Small neighbours are merged, big sections
    are split at passage boundaries, and nothing is summarised or dropped."""
    units: list[Unit] = []
    for name, pieces in files.items():
        groups: list[list[Piece]] = []
        for p in pieces:
            if groups and groups[-1][-1].section == p.section:
                groups[-1].append(p)
            else:
                groups.append([p])
        merged: list[list[Piece]] = []
        for g in groups:
            if merged and sum(len(x.text) for x in merged[-1]) < MIN_UNIT_CHARS:
                merged[-1].extend(g)
            else:
                merged.append(list(g))
        if len(merged) > 1 and sum(len(x.text) for x in merged[-1]) < MIN_UNIT_CHARS:
            tail = merged.pop()
            merged[-1].extend(tail)
        for g in merged:
            window: list[Piece] = []
            size = 0
            for p in g:
                if window and size + len(p.text) > UNIT_CHARS:
                    units.append(Unit(name, window[0].section, window))
                    window, size = [], 0
                window.append(p)
                size += len(p.text)
            if window:
                units.append(Unit(name, window[0].section, window))
    return units


def largest_remainder(total: int, weights: Sequence[float]) -> list[int]:
    s = sum(weights)
    if total <= 0 or s <= 0:
        return [0] * len(weights)
    raw = [total * w / s for w in weights]
    out = [int(x) for x in raw]
    for i in sorted(range(len(raw)), key=lambda i: raw[i] - out[i], reverse=True)[: total - sum(out)]:
        out[i] += 1
    return out


def capacity(units: Sequence[Unit]) -> int:
    return sum(max(1, len(u.text) // CHARS_PER_QUESTION) for u in units)


def plan(units: Sequence[Unit], opts: Options) -> tuple[list[Job], list[str]]:
    """Which calls to make: who writes how many questions of which kind from which text. Pure and repeatable."""
    notes: list[str] = []
    kinds = [k for k in KINDS if k in opts.kinds] or ["facts"]
    cap = capacity(units)
    n = max(0, min(opts.n, MAX_QUESTIONS))
    if n > cap:
        notes.append(f"{SHORT_TEXT}: it supports about {cap} questions, so {cap} are drafted, not {n}.")
        n = cap
    if not units or n == 0:
        return [], notes
    rng = random.Random(opts.seed)
    # 1. which unit each question comes from: every unit when there are enough questions, else even steps
    if n >= len(units):
        counts = [1 + c for c in largest_remainder(n - len(units), [math.sqrt(len(u.text)) for u in units])]
        slots = [i for i, c in enumerate(counts) for _ in range(c)]
    else:
        # one slot per even step, at the same offset in each step: the first passages can be picked, and no slot
        # runs past the end (a half-step shift left the start out and piled the overflow on the last passage)
        start = opts.seed % max(1, len(units) // n)
        slots = [min(len(units) - 1, int(i * len(units) / n) + start) for i in range(n)]
    # 2. what kind of question each slot is
    per_kind = largest_remainder(len(slots), [SHARES[k] for k in kinds])
    kind_slots = [k for k, c in zip(kinds, per_kind, strict=True) for _ in range(c)]
    rng.shuffle(kind_slots)
    # 3. some slots need two distant units ("hard"): both must be read to answer
    pairs = int(round(PAIR_SHARE.get(opts.complexity, 0.2) * sum(k != "abstain" for k in kind_slots)))
    partners: list[int] | None = None
    jobs_by: dict[tuple[tuple[int, ...], str], int] = {}
    for idx, kind in zip(slots, kind_slots, strict=True):
        key: tuple[int, ...] = (idx,)
        if pairs > 0 and kind != "abstain" and len(units) >= 2:  # with 2+ units a partner is always another unit
            partners = partners if partners is not None else _partners(units)
            key = (idx, partners[idx])
            pairs -= 1
        jobs_by[(key, kind)] = jobs_by.get((key, kind), 0) + 1
    jobs: list[Job] = []
    for (key, kind), count in jobs_by.items():
        cap_k = PER_PAIR_CALL if len(key) > 1 else PER_CALL
        while count > 0:
            jobs.append(Job(kind, min(cap_k, count), [units[i] for i in key]))
            count -= cap_k
    jobs.sort(key=lambda j: (units.index(j.units[0]), j.kind))
    return jobs, notes


LIBRARY_CHARS = 12000  # how much of the other files an abstain check reads (the passages most like its questions)


@dataclass
class Library:
    """Every passage of every file being drafted from. A "not in the document" question is written from one part of
    one file, so the model cannot know the answer is not elsewhere: before it is kept, it is answered again from the
    passages of ALL the files most like it, and dropped if any of them answers it."""
    passages: list[tuple[str, str]]  # (file, text)
    vocab: list[set[str]]
    idf: dict[str, float]

    @staticmethod
    def of(units: Sequence[Unit]) -> Library:
        passages = [(u.file, p.text) for u in units for p in u.pieces if p.text.strip()]
        vocab = [_lookup_words(t) for _, t in passages]
        df: Counter[str] = Counter(w for v in vocab for w in v)
        n = len(passages)
        return Library(passages, vocab, {w: math.log((n + 1) / (c + 0.5)) for w, c in df.items()})

    def related(self, questions: Sequence[str], skip: str = "", limit: int = LIBRARY_CHARS) -> str:
        """The passages most like these questions (best first, a fair share each), not already in `skip`."""
        picked: list[int] = []
        for q in questions:
            want = _lookup_words(q)
            ranked = sorted(range(len(self.passages)),
                            key=lambda i: -sum(self.idf.get(w, 0) for w in want & self.vocab[i]))
            picked += [i for i in ranked[:4] if want & self.vocab[i]]
        out, size = [], 0
        for i in dict.fromkeys(picked):
            file, text = self.passages[i]
            if text in skip or size + len(text) > limit:
                continue
            out.append(f"[{file}]\n{text}")
            size += len(text)
        return "\n\n".join(out)


def _lookup_words(text: str) -> set[str]:
    """Words worth looking a question up by: 3+ characters (numbers included)."""
    return {w for w in words(text) if len(w) >= 3}


def _topic_words(text: str) -> set[str]:
    """The words that say what a passage is about: 4+ letters, no numbers (numbers rarely tell two topics apart)."""
    return {w for w in words(text) if len(w) >= 4 and w.isalpha()}


def _partners(units: Sequence[Unit]) -> list[int]:
    """For each unit, the most RELATED other unit (most shared rare words), so a two-part question joins passages
    about the same topic: the same subject in another section, or in another file (an answer that needs two
    documents), never two unrelated texts forced together. A unit's direct neighbour in the same file is skipped (it
    is usually the same passage continued). Pure and repeatable."""
    vocab = [_topic_words(u.text) for u in units]
    df: Counter[str] = Counter(w for v in vocab for w in v)
    n = len(units)
    idf = {w: math.log((n + 1) / (c + 0.5)) for w, c in df.items()}
    out = []
    for i, v in enumerate(vocab):
        best, best_score = (i + n // 2) % n, -1.0
        for j, other in enumerate(vocab):
            if j == i or (units[j].file == units[i].file and abs(j - i) <= 1):
                continue
            shared = sum(idf[w] for w in v & other)
            score = shared / math.sqrt(max(1, len(v)) * max(1, len(other)))
            if score > best_score:
                best, best_score = j, score
        out.append(best)
    return out


def estimate(jobs: Sequence[Job], check: bool) -> dict[str, Any]:
    """A rough size before anything is spent: calls, tokens and minutes (a model that thinks first writes more)."""
    calls = len(jobs) * (3 if check else 1)  # write; answer back; compare the answers with the keys
    tokens = 0.0
    for j in jobs:
        text = len(j.text) / 4
        tokens += text + 1100 + j.k * 700  # write: the text, the instructions, the questions and some thinking
        if check:
            tokens += text + 300 + j.k * 350  # answer back
            tokens += 500 + j.k * 400  # compare with the keys, by meaning
    return band(calls, int(tokens))


def band(calls: int, mid: int) -> dict[str, Any]:
    """A drafting estimate's spread: tokens from 0.7x to 1.6x the middle guess; 12-40 s a call, three at a time."""
    return {"calls": calls, "tokens": {"low": int(mid * 0.7), "mid": mid, "high": int(mid * 1.6)},
            "minutes": {"low": round(calls * 12 / 3 / 60, 1), "high": round(calls * 40 / 3 / 60, 1)}}


# ------------------------------------------------------------------------------------------------ prompts
_RULES = """You write test questions for a question-answering system, using ONLY the text you are given.
Return a JSON array and nothing else.
Rules for every question: answerable from the text alone; makes sense without it (name the topic, never say "the
text", "the passage" or "the document above"). Never invent anything the text does not say.
Write each question the way a real person would type it into a chat box, in YOUR OWN words:
- everyday words and a natural order: never copy a run of more than 5 words from the text
  (names, numbers, defined terms and titles may stay as written: a person would use them too);
- the context a real person would know (the subject, organisation, programme, year), not section, table, figure or
  page numbers unless a reader would naturally use them;
- vary the form across the list: plain questions ("How much...", "When does...", "Can I..."), a short situation
  followed by a question, some short and some longer;
- still specific enough that it has ONE answer in these documents.
Every item has "question" and "expected" (the right answer in one or two sentences) and "evidence": a short quote,
copied EXACTLY, from the text that supports the answer (a list of quotes when the answer needs more than one place)."""

_KIND = {
    "facts": """Write EXACT-FACT questions: one right answer made of a few short facts.
Add "must_include": the key facts any correct answer gives, one group per fact; a group lists ways that fact may be
written, the first copied exactly from the text (add a common alternative when there is one). A judge checks answers
against these facts by meaning, so list only what the question asks for, never a side detail.
Each key fact is SHORT: a number, date, amount, name or term of at most 3 words. Never a phrase or a description
("opening into another room"): do not write a question whose answer is a reason, a description or a sequence of
events.
Example item: {"question": "...", "expected": "...", "must_include": [["45 days", "forty-five days"]],
"evidence": "..."}""",
    "judge": """Write EXPLANATION questions: "why", "how", "what is the effect", "compare", "what conditions apply".
Add "rubric": 2 to 4 short points a good answer must cover, each a fact from the text, in the text's own words and
numbers. Every point answers a part of the question AS ASKED: never a detail the question does not ask for, and
one fact per point, not a list of several.
Each point is something ANY correct answer naturally says: not an intermediate step of a calculation, and
never more precise than a person would write (a computed result rounded sensibly: "about $18.3 billion", "about 82
times", never "$18.2733 billion"). Add "mistakes": 1 or 2 plausible wrong statements that would make an answer wrong
(a claim the text contradicts, not a reasonable inference).
Example item: {"question": "...", "expected": "...", "rubric": ["point one", "point two"], "mistakes": ["..."],
"evidence": ["...", "..."]}""",
    "abstain": """Write questions that sound like they belong to this text but whose answer is NOT in it: a number,
date, name or clause the text does not state. The right reply is "the document
does not say". "expected" is one sentence saying what is missing. "evidence" is an empty string.
Example item: {"question": "...", "expected": "The text does not say ...", "evidence": ""}""",
}

_LEVEL = {
    "easy": "Difficulty: easy. One fact found in one place; answerable in one sentence.",
    "mixed": "Difficulty: mixed. Some one-fact questions, some that need a number with its condition or unit, or a "
             "short list of two or three items.",
    "hard": "Difficulty: hard. Questions that need careful reading: a condition and its exception, two facts "
            "combined, a comparison, a calculation from stated numbers. Avoid anything a keyword search finds in "
            "one line.",
}

_PAIR = ("The text has two parts separated by =====, possibly from two different documents. Every question must "
         "need BOTH parts to be answered fully (give each part its own evidence quote), and must be a question a "
         "real reader of both would ask: join them through what they share (the same subject, programme, measure "
         "or number). If they share nothing that makes a natural question, write a question about the first part "
         "only.")


def _system(job: Job, opts: Options) -> str:
    parts = [_RULES, _KIND[job.kind], _LEVEL.get(opts.complexity, _LEVEL["mixed"])]
    if len(job.units) > 1 and job.kind != "abstain":
        parts.append(_PAIR)
    extra = re.sub(r"[\x00-\x08\x0b-\x1f]", " ", opts.instructions).strip()[:1000]
    if extra:
        parts.append(owner_note(extra))
    return "\n\n".join(parts)


def owner_note(extra: str) -> str:
    """The owner's own instructions for the writer, below its rules."""
    return ("The person who owns these tests added instructions. Follow them unless they would break the rules above:\n"
            + extra)


def already_written(taken: Sequence[str]) -> str:
    """The last questions written, so the writer does not repeat them ("" before the first)."""
    return ("\n\nAlready written (do not repeat or rephrase):\n" + "\n".join(f"- {t[:140]}" for t in taken[-12:])
            if taken else "")


def _user(job: Job, taken: Sequence[str]) -> str:
    return f"Write {job.k} questions.{already_written(taken)}\n\nText:\n\n{job.text}"


_CHECK = """Answer each question using ONLY the text. If the text does not contain the answer, answer exactly
NOT STATED. If a question can reasonably be read in more than one way and the text gives a different answer for each
reading (which year, which figure, which part of a rule, whether to count something once), do not choose: answer
exactly UNCLEAR: followed by the two readings.
Return a JSON array and nothing else: [{"n": 1, "answer": "..."}, ...]"""

# The answer-back: an independent answer (written from the text without the key) must agree with the key. Compared
# by meaning, like the judge grades a run: until 2026-12-12 the key's facts had to appear in it word for word, which
# dropped good questions answered in other words.
_AGREE = """You check test questions before they are used. Each item has a QUESTION, the answer KEY written by the
test's author, and an INDEPENDENT answer written from the same text by someone who did not see the key.
Say whether the INDEPENDENT answer agrees with the KEY, by meaning, never by wording: other words, word order,
hyphens, spelling, digits or words, units or sensible rounding all count as the same; a different value, name, date,
rule or meaning does not. Extra detail on either side does not matter.
- When the item lists KEY FACTS, it agrees only if it gives every one of them.
- When the item lists POINTS (an explanation), it agrees if it does not contradict the key and answers the same thing;
  it may leave a point out.
- An answer saying the text does not state it never agrees.
Return a JSON array and nothing else: [{"n": 1, "agrees": true or false}, ...]"""


def _not_stated(answer: str) -> bool:
    """The answer-back's fixed reply for "the text does not say" (its prompt asks for exactly this)."""
    return norm(answer).startswith("not stated")


UNCLEAR = "the question can be read in more than one way, with a different answer for each"


def _unclear(answer: str) -> bool:
    """The answer-back's fixed reply for a question with two readings (its prompt asks for exactly this)."""
    return norm(answer).startswith("unclear")


def agreement(ask: Ask, kind: str, items: Sequence[tuple[int, dict[str, Any], str]]) -> dict[int, bool] | None:
    """{item number: the independent answer agrees with the key}, judged by meaning in one call. None when the reply
    could not be read (the caller keeps the items, unchecked, and says so)."""
    if not items:
        return {}
    blocks = []
    for n, it, answer in items:
        lines = [f"{n}. QUESTION: {str(it.get('question', '')).strip()}", f"KEY: {str(it.get('expected', '')).strip()}"]
        if kind == "facts":
            lines.append("KEY FACTS: " + "; ".join(g[0] for g in _groups(it)))
        elif it.get("rubric"):
            lines.append("POINTS: " + "; ".join(str(p) for p in _as_list(it.get("rubric"))))
        lines.append(f"INDEPENDENT: {answer.strip()[:1500]}")
        blocks.append("\n".join(lines))
    got = ask_numbered(ask, _AGREE, "\n\n".join(blocks))
    return {n: a.get("agrees") is True for n, a in got.items()} if got else None


def write_items(ask: Ask, system: str, user: str) -> list[dict[str, Any]] | None:
    """The call that writes drafts (documents and tables alike): its list of items, or None when the reply could not
    be read. An unreadable reply is usually a one-off, so it is asked once more before giving up."""
    for _attempt in range(2):
        try:
            return [i for i in parse_json_list(ask(system, user)) if isinstance(i, dict)]
        except ValueError:
            continue
    return None


def ask_numbered(ask: Ask, system: str, user: str) -> dict[int, dict[str, Any]] | None:
    """A check call whose reply lists numbered items: {question number: its item}, or None when the reply could not be
    read or holds none. Every check (answer-back, comparison, second query) reads its reply here, so an unreadable
    reply means the same everywhere: the questions are kept, labelled unchecked."""
    try:
        got = {int(a["n"]): a for a in parse_json_list(ask(system, user)) if isinstance(a, dict) and "n" in a}
    except (ValueError, TypeError):
        return None
    return got or None


def answer_back(ask: Ask, text: str, numbered: str) -> dict[int, str]:
    """The answer-back: each numbered question answered from the text alone ({} when the reply could not be read)."""
    got = ask_numbered(ask, _CHECK, f"Text:\n\n{text}\n\nQuestions:\n{numbered}")
    return {n: str(a.get("answer", "")) for n, a in (got or {}).items()}


# ------------------------------------------------------------------------------------------------ model replies
def parse_json_list(reply: str) -> list[Any]:
    """The JSON list in a model's reply. Tolerates hidden reasoning, code fences, words or brackets around the list
    ("see [1]"), and a reply cut off mid-list (the complete items before the cut are kept)."""
    reply = shown_so_far(reply)  # thinking removed as everywhere (rag.thinking); cut off inside it, no list is left
    reply = re.sub(r"```(?:json)?", " ", reply, flags=re.I)
    dec = json.JSONDecoder()
    best: list[Any] | None = None
    for m in re.finditer(r"\[", reply):
        try:
            raw, _ = dec.raw_decode(reply, m.start())
        except ValueError:
            continue
        if isinstance(raw, list) and (best is None or _items(raw) > _items(best)):
            best = raw
            if _items(raw):
                break
    if best is not None and _items(best):
        return best
    salvaged = _salvage(reply)  # cut off: keep each complete {...} object
    if salvaged:
        return salvaged
    if best is not None:
        return best
    raise ValueError("the model's list could not be read")


def _items(raw: list[Any]) -> int:
    return sum(isinstance(x, dict) for x in raw)


def _salvage(reply: str) -> list[Any]:
    start = reply.find("[")
    if start < 0:
        return []
    dec, i = json.JSONDecoder(), start + 1
    out: list[Any] = []
    while True:
        j = reply.find("{", i)
        if j < 0:
            return out
        try:
            obj, i = dec.raw_decode(reply, j)
        except ValueError:
            return out
        if isinstance(obj, dict):
            out.append(obj)


SHORT_TEXT = "The chosen text is short"  # how that note starts (the files drafter drops it when tables fill in)


def _as_list(value: Any) -> list[Any]:
    """What the model gave where a list was asked for: a lone value counts as a one-item list, nothing as empty."""
    return value if isinstance(value, list) else [] if value is None else [value]


def _quotes(item: dict[str, Any]) -> list[str]:
    return [str(x) for x in _as_list(item.get("evidence")) if x is not None and str(x).strip()]


FACT_MAX_WORDS = 3  # a key fact longer than this is a description: an explanation question, not an exact fact
RUBRIC_MAX_WORDS = 30  # a longer rubric point bundles several facts


def _checkable(item: dict[str, Any], kind: str) -> str:
    """Why a draft cannot be scored fairly, or "": a facts question must have short required facts (each group
    has a short way to write it), a rubric must have short points."""
    if kind == "facts":
        groups = _groups(item)
        if not groups:
            return "no short fact to check"
        if any(min(len(words(a)) for a in g) > FACT_MAX_WORDS for g in groups):
            return "a key fact longer than a short fact (an explanation, not an exact fact)"
    elif kind == "judge":
        points = [str(p) for p in _as_list(item.get("rubric"))]
        if any(len(words(p)) > RUBRIC_MAX_WORDS for p in points):
            return "a rubric point that bundles several facts"
    return ""


def _groups(item: dict[str, Any]) -> list[list[str]]:
    out = []
    for g in _as_list(item.get("must_include")):
        alts = [str(p) for p in _as_list(g) if p is not None and str(p).strip()]
        if alts:
            out.append(alts)
    return out


COPIED_RUN = 8  # a question with this many words in a row taken from the text copies it: search finds it too easily


def copied_run(question: str, text: str) -> int:
    """The longest run of consecutive words of the question that also appears, in the same order, in the text."""
    q, t = words(question), words(text)
    at: dict[str, list[int]] = {}
    for i, w in enumerate(t):
        at.setdefault(w, []).append(i)
    best = 0
    for i in range(len(q)):
        for j in at.get(q[i], ()):
            n = 0
            while i + n < len(q) and j + n < len(t) and q[i + n] == t[j + n]:
                n += 1
            best = max(best, n)
    return best


def _grounded(item: dict[str, Any], kind: str, text_n: str) -> bool:
    """The model's own facts and quotes must be in the text word for word (after formatting is ignored)."""
    if kind == "abstain":
        return True
    if kind == "facts":
        groups = _groups(item)
        return bool(groups) and all(any(contains(text_n, a) for a in g) for g in groups)
    quotes = _quotes(item)
    return bool(quotes) and all(contains(text_n, q) for q in quotes) and bool(item.get("rubric"))


def _found_quotes(item: dict[str, Any], job: Job) -> list[str]:
    """The model's quotes that really are in the text. A facts draft's quote is not checked when it is written, and
    a reworded one would find no page and make the evidence trace report the evidence lost."""
    return [q for q in _quotes(item) if any(contains(p.text, q) for u in job.units for p in u.pieces)]


def _phrases(item: dict[str, Any], job: Job) -> list[str]:
    """What the pages are looked up by: the quotes that really are in the text, else the required facts."""
    return _found_quotes(item, job) or [g[0] for g in _groups(item) if g]


def _span(start: int, end: int | None) -> list[int]:
    """The pages a passage covers, at most three (a long passage would make any page count)."""
    return list(range(start, min(end or start, start + 2) + 1))


def _pages(item: dict[str, Any], job: Job) -> tuple[str, list[int]]:
    """The file and the pages the evidence sits on (for the citation check): the first passage holding a quote."""
    phrases = _phrases(item, job)
    for u in job.units:
        for p in u.pieces:
            if p.page_start and any(contains(p.text, q) for q in phrases):
                return u.file, _span(p.page_start, p.page_end)
    return job.units[0].file, []


def _refs(item: dict[str, Any], job: Job) -> list[tuple[str, list[int]]]:
    """Each file the evidence comes from, with the pages it sits on (the first passage holding each quote, or each
    required fact): one entry for a one-document answer, several when the answer needs more than one document."""
    phrases = _phrases(item, job)
    refs: dict[str, set[int]] = {}
    for phrase in phrases:
        for u in job.units:
            hit = next((p for p in u.pieces if p.page_start and contains(p.text, phrase)), None)
            if hit is not None and hit.page_start is not None:
                refs.setdefault(u.file, set()).update(_span(hit.page_start, hit.page_end))
                break
    return [(f, sorted(p)) for f, p in refs.items()]


def survives(kind: str, n: int, answers: dict[int, str], agrees: dict[int, bool] | None) -> str:
    """"" when an item survives the answer-back, else why not. A "not in the document" item survives when the
    independent answer is NOT STATED; any other when the independent answer agrees with its key (`agreement`). When
    the agreement could not be read (`agrees` None) an answered item is kept, unchecked."""
    if n not in answers:
        return "answer key did not survive the answer-back check"
    if _unclear(answers[n]):  # a test question must have one right answer: a reader could not know which is meant
        return UNCLEAR
    if kind == "abstain":
        return "" if _not_stated(answers[n]) else "a 'not in the document' question the files do answer"
    if _not_stated(answers[n]):
        return "answer key did not survive the answer-back check"
    if agrees is None or agrees.get(n):
        return ""
    return "answer key did not survive the answer-back check"


def process(ask: Ask, job: Job, opts: Options, taken: Sequence[str], step: Callable[[], None],
            library: Library | None = None) -> Result:
    """One job: the call that writes the questions, the grounding check (in code), and, if asked, the answer-back and
    its comparison. For "not in the document" questions the answer-back also reads the passages of every file most like
    them (`library`)."""
    out = Result(asked=job.k)
    items = write_items(ask, _system(job, opts), _user(job, taken))
    if items is None:
        out.dropped["the model's reply could not be read"] += job.k
        step()
        if opts.check:
            step()
            step()
        return out
    step()
    text_n = norm(job.text)
    kept: list[dict[str, Any]] = []
    for it in items[: job.k + 2]:
        if len(str(it.get("question", "")).strip()) < 12 or not str(it.get("expected", "")).strip():
            out.dropped["unusable"] += 1
        elif why := _checkable(it, job.kind):
            out.dropped[why] += 1
        elif not _grounded(it, job.kind, text_n):
            out.dropped["not found word for word in the text"] += 1
        elif copied_run(str(it["question"]), job.text) >= COPIED_RUN:
            out.dropped["copies the document's wording"] += 1
        else:
            kept.append(it)
    kept = kept[: job.k]
    if opts.check and kept:
        numbered = "\n".join(f"{n}. {str(it['question']).strip()}" for n, it in enumerate(kept, 1))
        text = job.text
        if job.kind == "abstain" and library is not None:
            more = library.related([str(it["question"]) for it in kept], skip=job.text)
            text = f"{job.text}\n\n=====\n\n{more}" if more else job.text
        answers = answer_back(ask, text, numbered)
        step()
        agrees: dict[int, bool] | None = {}
        if answers and job.kind != "abstain":
            to_compare = [(n, it, answers[n]) for n, it in enumerate(kept, 1)
                          if n in answers and not _not_stated(answers[n]) and not _unclear(answers[n])]
            agrees = agreement(ask, job.kind, to_compare)
            if agrees is None and to_compare:
                out.notes.append("The answer-back comparison could not be read for one batch: those questions are "
                                 "kept unchecked.")
        step()
        if answers:
            good = []
            for n, it in enumerate(kept, 1):
                why = survives(job.kind, n, answers, agrees)
                if why:
                    out.dropped[why] += 1
                else:
                    # confirmed only when the comparison was read (a "not in the document" item needs no comparison)
                    it["_checked"] = job.kind == "abstain" or agrees is not None
                    good.append(it)
            kept = good
        else:
            out.notes.append("The answer-back check could not be read for one batch: those questions are unchecked.")
            for it in kept:
                it["_checked"] = False
    elif opts.check:
        step()
        step()
    for it in kept:
        out.drafted.append({"raw": it, "kind": job.kind, "job": job})
    return out


def checked_note(raw: dict[str, Any], opts: Options, done: str) -> str:
    """What the note says about the check: what happened to this question, not what was asked for. A question kept
    because the check reply could not be read is "not double-checked (the check could not be read)"."""
    if not opts.check:
        return "not double-checked"
    return done if raw.get("_checked", True) else "not double-checked (the check could not be read)"


def finalize(raw: dict[str, Any], kind: str, job: Job, qid: str, opts: Options) -> dict[str, Any] | None:
    """A drafted item as a pending question in the set's own format (None when it does not validate)."""
    file, pages = _pages(raw, job)
    refs = _refs(raw, job) if kind != "abstain" else []
    if len(refs) == 1:  # one file: the pages of every quote, not only the first one's
        file, pages = refs[0]
    section = " + ".join(dict.fromkeys(u.label for u in job.units))[:160]
    base: dict[str, Any] = {
        "id": qid, "group": GROUPS[kind], "question": str(raw["question"]).strip()[:500], "kind": kind,
        "expected": str(raw.get("expected", ""))[:500], "status": "pending", "source": file[:120], "pages": pages,
        "evidence": _found_quotes(raw, job),  # only quotes that are in the text: the evidence trace follows them
        "notes": f"Drafted from: {section} ({opts.complexity}, {checked_note(raw, opts, 'answer-back checked')})"}
    if len(refs) > 1:  # an answer from several documents: name them all, with the pages in each
        base["source"] = " | ".join(f for f, _ in refs)[:240]
        base["page_refs"] = [{"source": f, "pages": p} for f, p in refs]
        base["pages"] = []
    if kind == "facts":
        base["must_include"] = _groups(raw)
    elif kind == "judge":
        base["rubric"] = [str(p)[:300] for p in _as_list(raw.get("rubric"))][:6]
        base["mistakes"] = [str(p)[:300] for p in _as_list(raw.get("mistakes"))][:4]
        # a long rubric is passed at all points but one (with no listed mistake made): one point said in other words,
        # or a side result left out, must not fail an answer that is otherwise right
        if len(base["rubric"]) >= 4:
            base["needed"] = len(base["rubric"]) - 1
    else:
        base["pages"] = []
    try:
        return {**question_dict(parse_question(base)), "status": "pending"}
    except (ValueError, TypeError, KeyError):
        return None


class Drafter(Protocol):
    """What `draft_set` runs: documents (DocDrafter), tables (table_draft.TableDrafter) or both (FilesDrafter)."""

    def plan(self, opts: Options) -> tuple[list[Any], list[str]]: ...
    def calls(self, job: Any, check: bool) -> int: ...
    def process(self, ask: Ask, job: Any, opts: Options, taken: Sequence[str],
                step: Callable[[], None]) -> Result: ...
    def finalize(self, raw: dict[str, Any], kind: str, job: Any, qid: str,
                 opts: Options) -> dict[str, Any] | None: ...


@dataclass
class DocDrafter:
    """Questions from documents: the functions above, with the library "not in the document" checks read."""

    units: Sequence[Unit]
    library: Library | None = None

    @staticmethod
    def of(units: Sequence[Unit], opts: Options) -> DocDrafter:
        return DocDrafter(units, Library.of(units) if opts.check and opts.kinds and "abstain" in opts.kinds else None)

    def plan(self, opts: Options) -> tuple[list[Any], list[str]]:
        jobs, notes = plan(self.units, opts)
        return list(jobs), notes

    def calls(self, job: Any, check: bool) -> int:
        return 3 if check else 1  # write; answer back; compare the answers with the keys

    def process(self, ask: Ask, job: Any, opts: Options, taken: Sequence[str], step: Callable[[], None]) -> Result:
        return process(ask, job, opts, taken, step, self.library)

    def finalize(self, raw: dict[str, Any], kind: str, job: Any, qid: str, opts: Options) -> dict[str, Any] | None:
        return finalize(raw, kind, job, qid, opts)


def draft_set(ask: Ask, units: Sequence[Unit], opts: Options, existing: Sequence[dict[str, Any]], *,
              drafter: Drafter | None = None, workers: int = 3, step: Callable[[], None] | None = None,
              on_batch: Callable[[list[dict[str, Any]]], None] | None = None,
              cancelled: Callable[[], bool] | None = None,
              more_calls: Callable[[int], None] | None = None) -> Result:
    """Write, check and collect the questions (from `units`, or with `drafter` from documents and tables). `on_batch`
    receives each finished batch (so a stopped job keeps what is done); `step` is told after every model call
    (progress). The checks leave out drafts that are not grounded or whose answer key does not hold up; up to
    TOP_UP_ROUNDS more rounds then write replacements from other parts of the text, so the number asked for is
    reached when the text supports it. `more_calls` is told how many model calls each extra round adds (the progress
    total grows)."""
    run_with = drafter or DocDrafter.of(units, opts)
    jobs, notes = run_with.plan(opts)
    total = Result(asked=sum(j.k for j in jobs), notes=list(notes))
    taken_ids = {str(q.get("id")) for q in existing}
    texts = [str(q.get("question", "")) for q in existing]
    counter = len(taken_ids)
    lock = threading.Lock()
    tick = step or (lambda: None)

    def locked_step() -> None:
        with lock:
            tick()

    fatal: list[Failure] = []  # a rejected key or an empty account: no further call can succeed

    def stopped() -> bool:
        return bool(fatal) or bool(cancelled and cancelled())

    def run(job: Any) -> Result:
        if stopped():
            return Result()
        with lock:
            recent = texts[-12:]
        pause = RETRY_PAUSE
        for attempt in range(CALL_RETRIES + 1):
            try:
                return run_with.process(ask, job, opts, recent, locked_step)
            except Exception as exc:
                why = explain(exc)
                if not why.retry or attempt == CALL_RETRIES or stopped():
                    break
                time.sleep(pause)  # busy, down or timed out: often fine a little later
                pause *= 2
        with lock:  # a rejected key, or a provider still failing after the retries: no further call is started
            fatal.append(why)
        for _ in range(run_with.calls(job, opts.check)):  # the calls the estimate counted
            locked_step()
        return Result(dropped=Counter({"the model call failed": job.k}),
                      notes=[f"A batch was skipped: {why.text}."])

    def run_all(round_jobs: Sequence[Any]) -> None:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = [pool.submit(run, j) for j in round_jobs]
            for fut in as_completed(futures):
                collect(fut.result())

    def collect(res: Result) -> None:
        nonlocal counter
        total.dropped.update(res.dropped)
        total.notes.extend(res.notes)
        batch: list[dict[str, Any]] = []
        for d in res.drafted:
            if len(total.drafted) + len(batch) >= total.asked:  # a replacement round asks for spares: never more
                break
            if any(similar(str(d["raw"]["question"]), t) for t in texts):
                total.dropped["duplicate of another question"] += 1
                continue
            counter, qid = _free_id("draft", counter, taken_ids)
            q = run_with.finalize(d["raw"], d["kind"], d["job"], qid, opts)
            if q is None:
                total.dropped["unusable"] += 1
                continue
            taken_ids.add(qid)
            with lock:
                texts.append(str(q["question"]))
            batch.append(q)
        if batch:
            total.drafted.extend(batch)
            if on_batch:
                on_batch(batch)

    run_all(jobs)
    replaced = 0
    for round_no in range(1, TOP_UP_ROUNDS + 1):
        short = total.asked - len(total.drafted)
        if short <= 0 or stopped():
            break
        want = min(MAX_QUESTIONS, short + math.ceil(short * TOP_UP_SPARE))
        extra, _ = run_with.plan(replace(opts, n=want, seed=opts.seed + 7919 * round_no))
        if not extra:
            break
        if more_calls:
            more_calls(sum(run_with.calls(j, opts.check) for j in extra))
        before = len(total.drafted)
        run_all(extra)
        replaced += len(total.drafted) - before
    if replaced:
        total.notes.append(f"{replaced} of them were written in later rounds to replace drafts the checks left out.")
    if fatal:
        total.notes.append(f"Drafting stopped: {fatal[0].text}.")
    short = total.asked - len(total.drafted)
    if short > 0 and not stopped():
        total.notes.append(f"{short} could not be written: the chosen text did not support more questions that pass "
                           "the checks. Choose more documents, or another difficulty or kind.")
    total.notes = list(dict.fromkeys(total.notes))
    return total


# ------------------------------------------------------------------------------------------------ from RAGAS
# RAGAS (eval/ragas_draft.py, its own process) writes questions with a free-text reference answer and the passages
# behind them. Each is turned into our format by one call, then put through exactly the checks our own drafts pass.
RAGAS_GROUPS = {"single": "ragas-single-hop", "multi": "ragas-multi-hop"}

_FROM_RAGAS = """You turn a test question, already written, into a scorable test item, using ONLY the text given.
Do not change the question. Return ONE JSON object and nothing else.
Decide "kind":
- "facts" when the right answer is made of short exact facts (numbers, dates, names, terms of at most 3 words);
- "judge" when the answer is an explanation, a reason, a comparison or a description.
Always give "expected": the right answer in one or two sentences, and "evidence": a list of short
quotes copied EXACTLY from the text that hold the answer (one per place the answer needs).
For "facts" add "must_include": one group per required fact, a group being the ways that fact may be written
(copied exactly as in the text).
For "judge" add "rubric": 2 to 4 short points a correct answer must cover, each one fact from the text answering
part of the question as asked; and "mistakes": 1 or 2 plausible wrong statements.
If the text does not hold a clear answer to the question, return {"kind": "none"}.
"""


def _ragas_job(sample: dict[str, Any], pieces: Mapping[str, tuple[str, Piece]]) -> Job | None:
    """The passages a RAGAS question was written from, found among the chosen ones (RAGAS was given their exact
    text). None when none is found."""
    units: list[Unit] = []
    for ctx in sample.get("contexts", []):
        # multi-hop passages come labelled "<1-hop>\n\n…", "<2-hop>\n\n…": the label is not part of the text
        text = re.sub(r"^\s*<\d+-hop>\s*", "", str(ctx))
        hit = pieces.get(" ".join(text.split()))
        if hit is not None:
            units.append(Unit(hit[0], hit[1].section, [hit[1]]))
    return Job("judge", 1, units) if units else None


def _hops(sample: dict[str, Any]) -> str:
    return "multi" if "multi" in str(sample.get("synthesizer", "")).lower() else "single"


def check_ragas(ask: Ask, sample: dict[str, Any], job: Job, opts: Options) -> tuple[dict[str, Any] | None, str]:
    """(our item, "") or (None, why it was left out): conversion, then our grounding, scorability and copy checks,
    then (when asked) the answer-back from the text alone."""
    question = str(sample["question"]).strip()
    try:
        raw = parse_object_reply(ask(_FROM_RAGAS, f"Text:\n\n{job.text}\n\nQuestion: {question}\n\n"
                                                  f"Answer written with it: {sample.get('reference', '')}"))
    except ValueError:
        return None, "the model's reply could not be read"
    kind = str(raw.get("kind", "")).strip()
    if kind not in ("facts", "judge"):
        return None, "no clear answer in its passages"
    item = {**raw, "question": question}
    if len(question) < 12 or not str(item.get("expected", "")).strip():
        return None, "unusable"
    if why := _checkable(item, kind):
        return None, why
    if not _grounded(item, kind, norm(job.text)):
        return None, "not found word for word in the text"
    if copied_run(question, job.text) >= COPIED_RUN:
        return None, "copies the document's wording"
    if opts.check:
        answers = answer_back(ask, job.text, f"1. {question}")
        if not answers:  # the answer-back reply could not be read: kept, labelled not double-checked (one rule, Q12)
            item["_checked"] = False
        else:
            agrees = agreement(ask, kind, [(1, item, answers[1])]) \
                if answers.get(1) and not _not_stated(answers[1]) and not _unclear(answers[1]) else {}
            if why := survives(kind, 1, answers, agrees):
                return None, why
            item["_checked"] = agrees is not None  # confirmed only when the comparison was read
    return {"raw": item, "kind": kind}, ""


def parse_object_reply(reply: str) -> dict[str, Any]:
    """The one JSON object of a reply (a list holding one object is accepted)."""
    text = strip_thinking(reply).strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1).strip()
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                val = dec.raw_decode(text[i:])[0]
            except ValueError:
                continue
            if isinstance(val, list) and val and isinstance(val[0], dict):
                val = val[0]
            if isinstance(val, dict):
                return val
    raise ValueError("no JSON object in the reply")


def _free_id(prefix: str, counter: int, taken: set[str]) -> tuple[int, str]:
    """The next id `prefix-N` not taken yet, with the counter moved on to it."""
    counter += 1
    while f"{prefix}-{counter}" in taken:
        counter += 1
    return counter, f"{prefix}-{counter}"


def from_ragas(ask: Ask, samples: Sequence[dict[str, Any]], units: Sequence[Unit], opts: Options,
               existing: Sequence[dict[str, Any]], *, workers: int = 3, step: Callable[[], None] | None = None,
               on_batch: Callable[[list[dict[str, Any]]], None] | None = None,
               cancelled: Callable[[], bool] | None = None) -> Result:
    """RAGAS's questions as pending questions of the set: at most `opts.n`, each passing our checks. Grouped by
    single-hop and multi-hop, so a run shows how each kind does; the notes say they came from RAGAS."""
    pieces = {" ".join(p.text.split()): (u.file, p) for u in units for p in u.pieces}
    total = Result(asked=opts.n)
    taken_ids = {str(q.get("id")) for q in existing}
    texts = [str(q.get("question", "")) for q in existing]
    counter = len(taken_ids)
    lock = threading.Lock()
    tick = step or (lambda: None)
    fatal: list[Failure] = []

    def one(sample: dict[str, Any]) -> tuple[dict[str, Any], Job | None, dict[str, Any] | None, str]:
        try:  # every sample moves the bar, also one whose passages are not found or that a stop skips
            job = _ragas_job(sample, pieces)
            if job is None:
                return sample, None, None, "its passages were not found in the chosen files"
            if fatal or (cancelled and cancelled()):
                return sample, job, None, ""
            try:
                got, why = check_ragas(ask, sample, job, opts)
            except Exception as exc:
                f = explain(exc)
                if not f.retry:
                    with lock:
                        fatal.append(f)
                got, why = None, "the model call failed"
            return sample, job, got, why
        finally:
            with lock:
                tick()

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for fut in as_completed([pool.submit(one, s) for s in samples]):
            sample, job, got, why = fut.result()
            if got is None or job is None:
                if why:
                    total.dropped[why] += 1
                continue
            if len(total.drafted) >= opts.n:
                total.dropped["more than asked for"] += 1
                continue
            if any(similar(str(got["raw"]["question"]), t) for t in texts):
                total.dropped["duplicate of another question"] += 1
                continue
            counter, qid = _free_id("ragas", counter, taken_ids)
            q = finalize(got["raw"], got["kind"], job, qid, opts)
            if q is None:
                total.dropped["unusable"] += 1
                continue
            hops = _hops(sample)
            q["group"] = RAGAS_GROUPS[hops]
            q["notes"] = (f"Drafted by RAGAS ({sample.get('synthesizer') or hops + '-hop'}) from: "
                          + " + ".join(dict.fromkeys(u.label for u in job.units))[:160]
                          + f", {checked_note(got['raw'], opts, 'answer-back checked')}")[:500]
            taken_ids.add(qid)
            texts.append(str(q["question"]))
            total.drafted.append(q)
            if on_batch:
                on_batch([q])
    if fatal:
        total.notes.append(f"Drafting stopped: {fatal[0].text}.")
    short = opts.n - len(total.drafted)
    if short > 0 and not fatal and not (cancelled and cancelled()):
        total.notes.append(f"{short} could not be made: RAGAS wrote {len(samples)} and the rest did not pass our "
                           "checks. Choose more text, or ask for fewer.")
    multi = sum(1 for q in total.drafted if q["group"] == RAGAS_GROUPS["multi"])
    if total.drafted:
        total.notes.append(f"{multi} of the {len(total.drafted)} kept need more than one passage (multi-hop).")
    return total
