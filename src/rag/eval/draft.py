"""Draft evaluation questions from whole documents with a model, up to 50 at a time.

How it works, and why it is built this way:
  * COVERAGE. A document is cut along its own section headings into *units* of real text (about 1.5k to 9k characters).
    The questions are spread over every unit (long sections get more, but not in proportion), so the whole document is
    covered. With fewer questions than units, units are picked at even steps; a repeat draft starts elsewhere.
  * REAL TEXT, NEVER SUMMARIES. Every call is given the actual passages of one unit (or two distant units, for
    "hard" questions that need both). A summary would lose or bend the numbers and wording an answer key depends on.
  * KINDS. Exact facts (checked by rules), explanations (checked by a judge against a rubric) and "the document does
    not say" questions (to catch invented answers).
  * TWO CHECKS. (1) Grounding, in code: the facts and quotes the model gives must appear word for word in the text.
    (2) Answer-back, by a second model call: the question is answered from the text alone and dropped when that answer
    does not match the answer key. Dropped questions are counted by reason, never hidden.
  * HUMAN LAST. Every draft is stored as `pending` and counts for nothing until a person approves it.
"""

from __future__ import annotations

import json
import math
import random
import re
import threading
import unicodedata
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

from rag.eval.questions import parse_question, question_dict

Ask = Callable[[str, str], str]

MAX_QUESTIONS = 50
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
_DASH = re.compile("[‐-―−]")


_INLINE_TAG = re.compile(r"</?(?:sub|sup|b|i|em|strong|u|s|span|small|mark|code)(?:\s[^>]*)?>", re.IGNORECASE)


def norm(text: str) -> str:
    """Lower case, one kind of quote and dash, no markdown or table marks, single spaces: so a quote the model copied
    still matches the document text after the parser's formatting. Compatibility forms are unified (NFKC: "CO₂" is
    "CO2", ligatures are letters), and inline formatting tags vanish without a gap, so "CO<sub>2</sub>" is "CO2" and
    a footnote mark "CDR<sup>47</sup>" is "CDR47" (as a plain-text PDF reader gives them); other tags become a space."""
    t = unicodedata.normalize("NFKC", text)
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    t = _DASH.sub("-", t)
    t = _INLINE_TAG.sub("", t)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"[*_`|#>]", " ", t)
    return " ".join(t.lower().split())


def similar(a: str, b: str) -> bool:
    x, y = set(norm(a).split()), set(norm(b).split())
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
        notes.append(f"The chosen text is short: it supports about {cap} questions, so {cap} are drafted, not {n}.")
        n = cap
    if not units or n == 0:
        return [], notes
    rng = random.Random(opts.seed)
    # 1. which unit each question comes from: every unit when there are enough questions, else even steps
    if n >= len(units):
        counts = [1 + c for c in largest_remainder(n - len(units), [math.sqrt(len(u.text)) for u in units])]
        slots = [i for i, c in enumerate(counts) for _ in range(c)]
    else:
        start = opts.seed % max(1, len(units) // n)
        slots = [min(len(units) - 1, int((i + 0.5) * len(units) / n) + start) for i in range(n)]
    slots = [min(s, len(units) - 1) for s in slots]
    # 2. what kind of question each slot is
    per_kind = largest_remainder(len(slots), [SHARES[k] for k in kinds])
    kind_slots = [k for k, c in zip(kinds, per_kind, strict=True) for _ in range(c)]
    rng.shuffle(kind_slots)
    # 3. some slots need two distant units ("hard"): both must be read to answer
    pairs = int(round(PAIR_SHARE.get(opts.complexity, 0.2) * sum(k != "abstain" for k in kind_slots)))
    jobs_by: dict[tuple[tuple[int, ...], str], int] = {}
    for idx, kind in zip(slots, kind_slots, strict=True):
        key: tuple[int, ...] = (idx,)
        if pairs > 0 and kind != "abstain" and len(units) >= 2:
            other = (idx + len(units) // 2) % len(units)
            if other != idx:
                key = (idx, other)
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


def estimate(jobs: Sequence[Job], check: bool) -> dict[str, Any]:
    """A rough size before anything is spent: calls, tokens and minutes (a model that thinks first writes more)."""
    calls = len(jobs) * (2 if check else 1)
    tokens = 0.0
    for j in jobs:
        text = len(j.text) / 4
        tokens += text + 1100 + j.k * 700  # write: the text, the instructions, the questions and some thinking
        if check:
            tokens += text + 300 + j.k * 350  # answer back
    mid = int(tokens)
    return {"calls": calls, "tokens": {"low": int(mid * 0.7), "mid": mid, "high": int(mid * 1.6)},
            "minutes": {"low": round(calls * 12 / 3 / 60, 1), "high": round(calls * 40 / 3 / 60, 1)}}


# ------------------------------------------------------------------------------------------------ prompts
_RULES = """You write test questions for a question-answering system, using ONLY the text you are given.
Return a JSON array and nothing else.
Rules for every question: answerable from the text alone; makes sense without it (name the topic, never say "the
text", "the passage" or "the document above"); one clear answer; wording that differs from the sentence it comes from
(do not copy the sentence as the question). Never invent anything the text does not say.
Every item has "question" and "expected" (the right answer in one or two sentences) and "evidence": a short quote,
copied EXACTLY, from the text that supports the answer (a list of quotes when the answer needs more than one place)."""

_KIND = {
    "facts": """Write EXACT-FACT questions: one right answer made of facts that can be checked by rules.
Add "must_include": a list of groups, one group per required fact; a group is a list of ways that fact may be written
(numbers, names and terms copied exactly as in the text; add a common alternative spelling when there is one).
Example item: {"question": "...", "expected": "...", "must_include": [["45 days", "forty-five days"]],
"evidence": "..."}""",
    "judge": """Write EXPLANATION questions: "why", "how", "what is the effect", "compare", "what conditions apply".
Add "rubric": 2 to 4 short points a good answer must cover, each a fact from the text; add "mistakes": 1 or 2 plausible
wrong statements that would make an answer wrong.
Example item: {"question": "...", "expected": "...", "rubric": ["point one", "point two"], "mistakes": ["..."],
"evidence": ["...", "..."]}""",
    "abstain": """Write questions that sound like they belong to this text but whose answer is NOT in it: a number,
date, name or clause the text does not state (never something it does state). The right reply is "the document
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

_PAIR = ("The text has two parts separated by =====. Every question must need BOTH parts to be answered fully "
         "(give each part its own evidence quote).")


def _system(job: Job, opts: Options) -> str:
    parts = [_RULES, _KIND[job.kind], _LEVEL.get(opts.complexity, _LEVEL["mixed"])]
    if len(job.units) > 1 and job.kind != "abstain":
        parts.append(_PAIR)
    extra = re.sub(r"[\x00-\x08\x0b-\x1f]", " ", opts.instructions).strip()[:1000]
    if extra:
        parts.append("The person who owns these tests added instructions. Follow them unless they would break the "
                     f"rules above:\n{extra}")
    return "\n\n".join(parts)


def _user(job: Job, taken: Sequence[str]) -> str:
    avoid = ""
    if taken:
        avoid = "\n\nAlready written (do not repeat or rephrase):\n" + "\n".join(f"- {t[:140]}" for t in taken[-12:])
    return f"Write {job.k} questions.{avoid}\n\nText:\n\n{job.text}"


_CHECK = """Answer each question using ONLY the text. If the text does not contain the answer, answer exactly
NOT STATED.
Return a JSON array and nothing else: [{"n": 1, "answer": "..."}, ...]"""


# ------------------------------------------------------------------------------------------------ model replies
def parse_json_list(reply: str) -> list[Any]:
    reply = re.sub(r"<think(ing)?>.*?</think(ing)?>", " ", reply, flags=re.S | re.I)
    start, end = reply.find("["), reply.rfind("]")
    if start < 0 or end <= start:
        raise ValueError("the model did not return a list")
    try:
        raw = json.loads(reply[start:end + 1])
    except ValueError:
        raise ValueError("the model's list could not be read") from None
    return raw if isinstance(raw, list) else []


def _quotes(item: dict[str, Any]) -> list[str]:
    ev = item.get("evidence", "")
    return [str(x) for x in (ev if isinstance(ev, list) else [ev]) if str(x).strip()]


def _groups(item: dict[str, Any]) -> list[list[str]]:
    out = []
    for g in item.get("must_include", []) or []:
        alts = [str(p) for p in (g if isinstance(g, list) else [g]) if str(p).strip()]
        if alts:
            out.append(alts)
    return out


def _grounded(item: dict[str, Any], kind: str, text_n: str) -> bool:
    """The model's own facts and quotes must be in the text word for word (after formatting is ignored)."""
    if kind == "abstain":
        return True
    if kind == "facts":
        groups = _groups(item)
        return bool(groups) and all(any(norm(a) in text_n for a in g) for g in groups)
    quotes = _quotes(item)
    return bool(quotes) and all(norm(q) in text_n for q in quotes) and bool(item.get("rubric"))


def _pages(item: dict[str, Any], job: Job) -> tuple[str, list[int]]:
    """The file and the pages the evidence sits on (for the citation check): the first passage holding a quote."""
    phrases = _quotes(item) or [a for g in _groups(item) for a in g[:1]]
    for u in job.units:
        for p in u.pieces:
            if p.page_start and any(norm(q) in norm(p.text) for q in phrases):
                end = p.page_end or p.page_start
                return u.file, list(range(p.page_start, min(end, p.page_start + 2) + 1))
    return job.units[0].file, []


def _matches(item: dict[str, Any], kind: str, answer: str) -> bool:
    a = norm(answer)
    if kind == "abstain":
        return a.startswith("not stated")
    if a.startswith("not stated"):
        return False
    if kind == "facts":
        return all(any(norm(x) in a for x in g) for g in _groups(item))
    return True  # an explanation cannot be compared by rules: it only has to be answerable


def process(ask: Ask, job: Job, opts: Options, taken: Sequence[str], step: Callable[[], None]) -> Result:
    """One call that writes questions, the grounding check, and (if asked) the answer-back call."""
    out = Result(asked=job.k)
    try:
        items = [i for i in parse_json_list(ask(_system(job, opts), _user(job, taken))) if isinstance(i, dict)]
    except ValueError:
        out.dropped["the model's reply could not be read"] += job.k
        step()
        if opts.check:
            step()
        return out
    step()
    text_n = norm(job.text)
    kept: list[dict[str, Any]] = []
    for it in items[: job.k + 2]:
        if len(str(it.get("question", "")).strip()) < 12 or not str(it.get("expected", "")).strip():
            out.dropped["unusable"] += 1
        elif not _grounded(it, job.kind, text_n):
            out.dropped["not found word for word in the text"] += 1
        else:
            kept.append(it)
    kept = kept[: job.k]
    if opts.check and kept:
        numbered = "\n".join(f"{n}. {str(it['question']).strip()}" for n, it in enumerate(kept, 1))
        try:
            answers = {int(a["n"]): str(a.get("answer", "")) for a in parse_json_list(
                ask(_CHECK, f"Text:\n\n{job.text}\n\nQuestions:\n{numbered}")) if isinstance(a, dict) and "n" in a}
        except (ValueError, TypeError):
            answers = {}
        step()
        if answers:
            good = []
            for n, it in enumerate(kept, 1):
                if n in answers and _matches(it, job.kind, answers[n]):
                    good.append(it)
                else:
                    out.dropped["answer key did not survive the answer-back check"] += 1
            kept = good
        else:
            out.notes.append("The answer-back check could not be read for one batch: those questions are unchecked.")
    elif opts.check:
        step()
    for it in kept:
        out.drafted.append({"raw": it, "kind": job.kind, "job": job})
    return out


def finalize(raw: dict[str, Any], kind: str, job: Job, qid: str, opts: Options) -> dict[str, Any] | None:
    """A drafted item as a pending question in the set's own format (None when it does not validate)."""
    file, pages = _pages(raw, job)
    section = " + ".join(dict.fromkeys(u.label for u in job.units))[:160]
    base: dict[str, Any] = {
        "id": qid, "group": GROUPS[kind], "question": str(raw["question"]).strip()[:500], "kind": kind,
        "expected": str(raw.get("expected", ""))[:500], "status": "pending", "source": file[:120], "pages": pages,
        "evidence": raw.get("evidence", ""),  # the quote(s) the grounding check verified: the trace follows them
        "notes": f"Drafted from: {section} ({opts.complexity}"
                 + (", answer-back checked" if opts.check else ", not double-checked") + ")"}
    if kind == "facts":
        base["must_include"] = _groups(raw)
    elif kind == "judge":
        base["rubric"] = [str(p)[:300] for p in raw.get("rubric", [])][:6]
        base["mistakes"] = [str(p)[:300] for p in (raw.get("mistakes", []) or [])][:4]
        base["must_include"] = _groups(raw)
    else:
        base["pages"] = []
    try:
        return {**question_dict(parse_question(base)), "status": "pending"}
    except (ValueError, TypeError, KeyError):
        return None


def draft_set(ask: Ask, units: Sequence[Unit], opts: Options, existing: Sequence[dict[str, Any]], *,
              workers: int = 3, step: Callable[[], None] | None = None,
              on_batch: Callable[[list[dict[str, Any]]], None] | None = None,
              cancelled: Callable[[], bool] | None = None) -> Result:
    """Write, check and collect the questions. `on_batch` receives each finished batch (so a stopped job keeps what
    is done); `step` is told after every model call (progress)."""
    jobs, notes = plan(units, opts)
    total = Result(asked=sum(j.k for j in jobs), notes=list(notes))
    taken_ids = {str(q.get("id")) for q in existing}
    texts = [str(q.get("question", "")) for q in existing]
    counter = len(taken_ids)
    lock = threading.Lock()
    tick = step or (lambda: None)

    def locked_step() -> None:
        with lock:
            tick()

    def run(job: Job) -> Result:
        if cancelled and cancelled():
            return Result()
        with lock:
            recent = texts[-12:]
        try:
            return process(ask, job, opts, recent, locked_step)
        except Exception as exc:  # noqa: BLE001 - one failed call must not lose the rest (never keep its message: it may name a host)
            for _ in range(2 if opts.check else 1):
                locked_step()
            return Result(dropped=Counter({"the model call failed": job.k}),
                          notes=[f"A model call failed ({type(exc).__name__}); that batch was skipped."])

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(run, j) for j in jobs]
        for fut in as_completed(futures):
            res = fut.result()
            total.dropped.update(res.dropped)
            total.notes.extend(res.notes)
            batch: list[dict[str, Any]] = []
            for d in res.drafted:
                if any(similar(str(d["raw"]["question"]), t) for t in texts):
                    total.dropped["duplicate of another question"] += 1
                    continue
                counter += 1
                qid = f"draft-{counter}"
                while qid in taken_ids:
                    counter += 1
                    qid = f"draft-{counter}"
                q = finalize(d["raw"], d["kind"], d["job"], qid, opts)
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
    total.notes = list(dict.fromkeys(total.notes))
    return total
