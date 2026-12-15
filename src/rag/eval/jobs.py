"""Starting evaluations from the Evals page: limits, estimates, the spend ledger and the background job.

Everything that spends the owner's saved keys goes through here and is guarded two ways:
  1. limits the admin sets (per run and per day, in tokens and, when prices are known, in dollars), checked before a
     run starts AND before every answer and judge call it sends; the day's ledger counts answers, the judge and
     question drafting. Tokens are fresh input + cache writes + output (cache reads are counted apart),
  2. an explicit "I understand this costs money" from the person who starts the run.
The person pressing Start on the Evals page is the owner, so no separate time-limited permission is asked for there
(the command line still needs it: `permission.py`).
One job runs at a time. A run can be stopped; answers already started finish and are kept, since they were paid for."""

from __future__ import annotations

import contextlib
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from rag.config import Settings
from rag.eval import citations, permission, qsets, setups
from rag.eval.agent_eval import LiveAgent, LiveSearch, missing_files, open_live, open_search, run_eval
from rag.eval.agent_metrics import is_table_question
from rag.eval.judge import to_judge
from rag.eval.questions import EvalQuestion, spread
from rag.eval.results import AdminStore, AnswerRecord, tokens_of

# 0 = no limit (the owner's choice for tokens: runs are never stopped by a token count unless a limit is set)
DEFAULT_LIMITS: dict[str, float] = {"per_run_usd": 5.0, "per_day_usd": 20.0, "per_run_tokens": 0,
                                    "per_day_tokens": 0, "confirm_over_usd": 1.0}
LIMIT_LABELS = {"per_run_usd": "Most one run may cost (USD)", "per_day_usd": "Most all runs may cost in a day (USD)",
                "per_run_tokens": "Most model tokens one run may use (0 = no limit)",
                "per_day_tokens": "Most model tokens in a day (0 = no limit)",
                "confirm_over_usd": "Ask for a second confirmation above (USD)"}
ASSUMED_TOKENS_PER_ANSWER = 17_000.0  # model tokens, read + written, when no earlier run says otherwise
ASSUMED_RERANK_TOKENS_PER_ANSWER = 70_000.0  # Voyage rerank tokens: about 5 searches of 40 passages
ASSUMED_SECONDS_PER_ANSWER = 22.0
ASSUMED_RERANK_TOKENS_PER_SEARCH = 14_000.0  # search-only tests: one search of 40 passages
ASSUMED_SECONDS_PER_SEARCH = 1.5
JUDGE_TOKENS_PER_CALL = 2_500


class JobError(Exception):
    """A run cannot start (or an action cannot be done); the message is shown to the admin. `code` tells the page
    what to offer: "permission" shows the Allow button."""

    def __init__(self, message: str, code: str = "invalid") -> None:
        super().__init__(message)
        self.code = code


# ------------------------------------------------------------------------------------------------ limits and ledger
def limits(store: AdminStore) -> dict[str, float]:
    saved = store.cfg("limits", {}) or {}
    return {k: float(saved.get(k, v)) for k, v in DEFAULT_LIMITS.items()}


def over(limit: float, amount: float) -> bool:
    """`amount` goes over `limit`; a limit of 0 means there is none."""
    return limit > 0 and amount > limit


def set_limits(store: AdminStore, values: dict[str, Any]) -> dict[str, float]:
    cur = limits(store)
    for key, raw in values.items():
        if key not in DEFAULT_LIMITS:
            raise JobError(f"“{key}” is not a limit.")
        try:
            num = float(raw)
        except (TypeError, ValueError):
            raise JobError(f"{LIMIT_LABELS[key]}: give a number.") from None
        if num < 0 or num > 1_000_000_000:
            raise JobError(f"{LIMIT_LABELS[key]}: give a number from 0 up.")
        cur[key] = num
    store.set_cfg("limits", cur)
    return cur


MAX_JUDGE_REPEATS = 5
EFFORTS = ("low", "medium", "high", "xhigh", "max")


def judge_effort(judge: dict[str, Any]) -> str | None:
    """The judge's thinking effort chosen for this run, or None for the one saved in Settings."""
    raw = str(judge.get("effort") or "").strip()
    if not raw or raw == "default":
        return None
    if raw not in EFFORTS:
        raise JobError(f"Judge thinking effort: choose one of {', '.join(EFFORTS)}.")
    return raw


def judge_repeats(judge: dict[str, Any]) -> int:
    """How many times the judge grades each answer: a whole number from 1 to MAX_JUDGE_REPEATS (a clear message, not
    a server error, for anything else)."""
    raw = judge.get("repeats", 1)
    try:
        if isinstance(raw, bool) or not float(raw).is_integer():  # 2.5 is a typo: say so, never cut it to 2
            raise ValueError
        n = int(float(raw))
    except (TypeError, ValueError):
        raise JobError(f"Judge repeats: give a whole number from 1 to {MAX_JUDGE_REPEATS}.") from None
    if not 1 <= n <= MAX_JUDGE_REPEATS:
        raise JobError(f"Judge repeats: give a whole number from 1 to {MAX_JUDGE_REPEATS}.")
    return n


def priced(rec: AnswerRecord) -> bool:
    """Whether an answer's dollar cost is known: the model's price, and Voyage's when it used Voyage (a missing Voyage
    price is unknown, not $0). An answer that errored before the model replied costs nothing."""
    if rec.cost_usd is None and rec.verdict != "error":
        return False
    return rec.voyage_cost_usd is not None or not (rec.rerank_tokens or rec.embed_tokens)


def spend_of(records: list[AnswerRecord]) -> dict[str, Any]:
    """What one run's answers used: model tokens (fresh in + cache writes + out), Voyage rerank tokens, and dollars when
    every answer had a price."""
    tokens = sum(tokens_of(r) for r in records)
    priced_all = bool(records) and all(priced(r) for r in records)
    usd = sum((r.cost_usd or 0) + (r.voyage_cost_usd or 0) for r in records) if priced_all else None
    return {"tokens": tokens, "input_tokens": sum(r.input_tokens for r in records),
            "output_tokens": sum(r.output_tokens for r in records),
            "cache_read_tokens": sum(r.cache_read_tokens for r in records),
            "cache_write_tokens": sum(r.cache_write_tokens for r in records),
            "rerank_tokens": sum(r.rerank_tokens for r in records), "usd": usd, "answers": len(records)}


def forget_run(store: AdminStore, run_id: str) -> None:
    """Delete a run, keeping what its answers cost in the spend record (dated when the run was made): deleting
    today's run must not free today's limit."""
    run = store.run(run_id)
    if run is not None:
        spent = spend_of(store.answers(run_id))
        if spent["tokens"] or spent["usd"]:
            store.add_spend("deleted run", run_id, spent["tokens"], spent["usd"], {"label": run.get("label", "")},
                            at=run["created"])
    store.delete_run(run_id)


def ledger(store: AdminStore, now: float | None = None) -> dict[str, Any]:
    """Spend today, from the stored answers and the recorded judge and drafting calls (never an estimate). Only
    today's runs are read: this is asked before every job starts."""
    now = time.time() if now is None else now
    midnight = datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    today: dict[str, Any] = {"tokens": 0, "usd": 0.0, "runs": 0, "unpriced": 0}
    for run in store.runs():
        if run["created"] < midnight:
            continue
        spent = spend_of(store.answers(run["id"]))
        today["runs"] += 1
        today["tokens"] += spent["tokens"]
        if spent["usd"] is None:
            today["unpriced"] += 1
        else:
            today["usd"] += spent["usd"]
    for row in store.spends(midnight):  # the judge and question drafting
        today["tokens"] += row["tokens"]
        if row["usd"] is not None:
            today["usd"] += row["usd"]
    return {"today": today}


# ------------------------------------------------------------------------------------------------ estimate
def estimate(store: AdminStore, questions: list[EvalQuestion], repeats: int, *, set_name: str, workers: int,
             judge_repeats: int, price_in: float | None, price_out: float | None, voyage_rerank_price: float | None,
             voyage_embed_price: float | None, search_only: bool = False) -> dict[str, Any]:
    """What a run will roughly use, with a range, from what earlier runs of the same set used (or from assumptions,
    which it says so about). Dollars appear only when the prices needed are known."""
    if search_only:
        return estimate_search(store, len(questions) * repeats, workers, voyage_rerank_price, voyage_embed_price)
    answers = len(questions) * repeats
    history: list[AnswerRecord] = []
    same: list[AnswerRecord] = []
    for run in store.runs()[:12]:
        # a search-only run and a failed answer used no model tokens: averaging them in estimates a real run at ~0
        if run["status"] not in ("done", "stopped") or run["fingerprint"].get("mode") == "search":
            continue
        recs = [r for r in store.answers(run["id"]) if not r.error]
        history += recs
        if run["set"] == set_name:
            same += recs
    base = same or history
    assumed = not base
    per_tokens = statistics.fmean(tokens_of(r) for r in base) if base else ASSUMED_TOKENS_PER_ANSWER
    per_rerank = statistics.fmean(r.rerank_tokens for r in base) if base and any(r.rerank_tokens for r in base) \
        else ASSUMED_RERANK_TOKENS_PER_ANSWER
    per_seconds = statistics.median(r.seconds for r in base if r.seconds) if base and any(r.seconds for r in base) \
        else ASSUMED_SECONDS_PER_ANSWER
    # every answer is graded by the judge (scorer 8); the injection questions whose code word shows are not, but that is
    # not known before the run
    # every answer is judged; a fail is judged CONFIRM_FAILS more times (about a fifth of answers is assumed to fail)
    from rag.eval.judge import CONFIRM_FAILS, EXPECTED_FAIL_SHARE

    judged = (math.ceil(len(questions) * repeats * (max(1, judge_repeats) + CONFIRM_FAILS * EXPECTED_FAIL_SHARE))
              if judge_repeats else 0)
    tokens = answers * per_tokens + judged * JUDGE_TOKENS_PER_CALL
    in_share = (statistics.fmean(r.input_tokens + r.cache_write_tokens for r in base) / per_tokens
                if base and per_tokens else 0.9)
    per_cached = statistics.fmean(r.cache_read_tokens for r in base) if base else 0.0
    out: dict[str, Any] = {"answers": answers, "judge_calls": judged, "assumed": assumed,
                           "tokens_per_answer": per_tokens,
                           "tokens": {"low": int(tokens * 0.7), "mid": int(tokens), "high": int(tokens * 1.5)},
                           # the same total told apart: in, out, and what is re-read from cache (not in the total)
                           "split": {"input": int(tokens * in_share), "output": int(tokens * (1 - in_share)),
                                     "cached": int(answers * per_cached)},
                           "rerank_tokens": int(answers * per_rerank)}
    # the judge's calls run beside the answers (Alongside): the run takes the longer of the two, plus the last checks
    answering = answers * per_seconds / max(1, workers) / 60
    checking = judged * 6 / 60 / Alongside.WORKERS
    minutes = max(answering, checking) + (1.0 if judged else 0.0)
    out["minutes"] = {"low": round(minutes * 0.7, 1), "mid": round(minutes, 1), "high": round(minutes * 1.5, 1)}
    usd: float | None = None
    if price_in is not None and price_out is not None:
        model_usd = tokens * (in_share * price_in + (1 - in_share) * price_out) / 1_000_000
        usd = None  # without a Voyage price the figure would leave out a real cost: say nothing instead
        if voyage_rerank_price is not None:
            usd = model_usd + out["rerank_tokens"] * voyage_rerank_price / 1_000_000
            if voyage_embed_price is not None:
                usd += answers * 5 * 40 * voyage_embed_price / 1_000_000  # about five short question embeddings
    out["usd"] = None if usd is None else {"low": round(usd * 0.7, 4), "mid": round(usd, 4),
                                          "high": round(usd * 1.5, 4)}
    notes = []
    if assumed:
        notes.append("No earlier run to learn from: these figures are rough assumptions. Run a quick check first.")
    if out["usd"] is None:
        notes.append("Prices are not all set, so no dollar figure is shown. Tokens still tell you the size.")
    out["notes"] = notes
    return out


def check_ragas(opts: dict[str, Any]) -> None:
    """RAGAS was asked for: it must be installed, with known metrics."""
    from rag.eval import ragas_eval

    if not ragas_eval.available():
        raise JobError('RAGAS is not installed on this server. Install it with: pip install -e ".[ragas]"', "ragas")
    try:
        ragas_eval.check_metrics(opts.get("metrics") or [])
    except ValueError as exc:
        raise JobError(str(exc)) from exc


def ragas_answers(questions: list[EvalQuestion], repeats: int) -> int:
    """Answers a run will have that RAGAS scores (not-in-the-document ones are not)."""
    return sum(q.kind != "abstain" for q in questions) * repeats


def document_questions(plans: list[Plan]) -> list[EvalQuestion]:
    """The questions the citation check and RAGAS are for: all but those about spreadsheets."""
    return [q for p in plans for q in p.questions if not is_table_question(q, p.requires)]


TABLES_NOT_CITED = ("{n} answers to table questions were not citation-checked: their numbers are checked against the "
                    "computed answer instead.")
TABLES_ONLY = ("Every question is about a table, so the citation check and RAGAS were left out: each answer is checked "
               "against the answer its question's query computed.")


def citable_answers(store: AdminStore, run_id: str) -> tuple[list[AnswerRecord], int]:
    """The stored answers the citation check reads (answered, no error, not about a table), and how many answered
    ones were left out for being about a table. The one rule for the check, its start count and its skip note."""
    answered = [r for r in store.answers(run_id) if r.answer.strip() and r.verdict != "error"]
    run = store.run(run_id)
    tables = qsets.table_question_ids(store, run["set"]) if run else set()
    records = [r for r in answered if not citations.from_tables(r.qid, r.sources, tables)]
    return records, len(answered) - len(records)


def citation_answers(questions: list[EvalQuestion], repeats: int) -> int:
    """How many answers a new run's citation check will read: every answer to a document question (a declined one too:
    the check reads every answered question, as citable_answers does)."""
    return len(questions) * repeats


def ragas_count(store: AdminStore, run_id: str) -> int:
    """Stored answers of a run that RAGAS can score (answered, no error, not a not-in-the-document question, not
    about a table)."""
    run = store.run(run_id)
    tables = qsets.table_question_ids(store, run["set"]) if run else set()
    return sum(1 for r in store.answers(run_id) if r.verdict != "error" and r.answer.strip() and r.kind != "abstain"
               and not citations.from_tables(r.qid, r.sources, tables))


def ragas_tokens_per_answer(store: AdminStore) -> int:
    """From earlier RAGAS scoring (the spend ledger), or the assumed figure."""
    from rag.eval import ragas_eval

    rows = [(t, (d or {}).get("answers", 0)) for t, d in store.spend_rows("ragas")]
    answers = sum(n for _, n in rows)
    return int(sum(t for t, _ in rows) / answers) if answers else ragas_eval.TOKENS_PER_ANSWER


def add_ragas_estimate(est: dict[str, Any], store: AdminStore, answers: int) -> None:
    """Adds RAGAS's tokens to a run estimate (graded by the judge model: no dollar figure is known for it)."""
    tokens = answers * ragas_tokens_per_answer(store)
    est["ragas"] = {"answers": answers, "tokens": tokens}
    for k, f in (("low", 0.7), ("mid", 1.0), ("high", 1.5)):
        est["tokens"][k] = int(est["tokens"][k] + tokens * f)
    est["minutes"] = {k: round(v + answers * 20 / 3 / 60, 1) for k, v in est["minutes"].items()}
    est.setdefault("notes", []).append(f"RAGAS scores about {answers} answers with the judge model: about "
                                       f"{tokens:,} tokens more (included above).")


def citation_tokens_per_answer(store: AdminStore) -> int:
    """Measured from earlier citation checks (their spend), or a starting guess."""
    rows = [(t, (d or {}).get("answers", 0)) for t, d in store.spend_rows("citations")]
    answers = sum(a for _, a in rows)
    return int(sum(t for t, _ in rows) / answers) if answers else citations.TOKENS_PER_ANSWER


def add_citation_estimate(est: dict[str, Any], store: AdminStore, answers: int) -> None:
    """Adds the citation check's judge tokens to a run estimate."""
    tokens = answers * citation_tokens_per_answer(store)
    est["citations"] = {"answers": answers, "tokens": tokens}
    for k, f in (("low", 0.7), ("mid", 1.0), ("high", 1.5)):
        est["tokens"][k] = int(est["tokens"][k] + tokens * f)
    est.setdefault("notes", []).append(f"The citation check reads about {answers} answers with the judge model: "
                                       f"about {tokens:,} tokens more (included above).")


def estimate_search(store: AdminStore, searches: int, workers: int, voyage_rerank_price: float | None,
                    voyage_embed_price: float | None) -> dict[str, Any]:
    """A search-only test: no model tokens, one search (an embedding and a rerank) per question."""
    seen = [r for run in store.runs()[:30] if run["fingerprint"].get("mode") == "search"
            and run["status"] in ("done", "stopped") for r in store.answers(run["id"]) if r.rerank_tokens]
    per_rerank = statistics.fmean(r.rerank_tokens for r in seen) if seen else ASSUMED_RERANK_TOKENS_PER_SEARCH
    per_seconds = statistics.median(r.seconds for r in seen) if seen else ASSUMED_SECONDS_PER_SEARCH
    rerank = int(searches * per_rerank)
    minutes = searches * per_seconds / max(1, workers) / 60
    usd = None
    if voyage_rerank_price is not None:
        usd = rerank * voyage_rerank_price / 1_000_000 + searches * 40 * (voyage_embed_price or 0) / 1_000_000
    notes = ["Search only: no chat model is used. Only the embedding and the reranker (Voyage) cost anything."]
    if usd is None:
        notes.append("Set the Voyage prices under More options to see a dollar figure.")
    return {"answers": searches, "judge_calls": 0, "assumed": not seen, "tokens_per_answer": 0.0,
            "tokens": {"low": 0, "mid": 0, "high": 0}, "split": {"input": 0, "output": 0, "cached": 0},
            "rerank_tokens": rerank,
            "minutes": {"low": round(minutes * 0.7, 1), "mid": round(minutes, 1), "high": round(minutes * 1.5, 1)},
            "usd": None if usd is None else {"low": round(usd * 0.7, 4), "mid": round(usd, 4),
                                             "high": round(usd * 1.5, 4)},
            "notes": notes, "search_only": True}


# ------------------------------------------------------------------------------------------------ the job
@dataclass
class RunRequest:
    set_name: str = ""  # one question set, or ...
    set_names: list[str] = field(default_factory=list)  # ... several: each is run as its own stored run
    label: str = ""
    split: str | None = None  # dev | test | None = both
    groups: list[str] = field(default_factory=list)
    limit: int | None = None
    spread: int | None = None
    repeats: int = 1
    workers: int = 2
    overrides: dict[str, Any] = field(default_factory=dict)
    scope_files: list[str] = field(default_factory=list)
    judge: dict[str, Any] = field(default_factory=lambda: {"mode": "none", "model": "", "repeats": 1})
    answer_with: str = "chat"  # chat: the chat model in Settings; judge: the judge model saved in Settings
    mode: str = "answers"  # answers: the assistant answers; search: one search per question, no model (retrieval.py)
    # RAGAS scores after the run (eval/ragas_eval.py, an optional extra): {"metrics": [...]}; None = not wanted. Graded
    # by the run's judge choice (the saved judge model when the run has none)
    ragas: dict[str, Any] | None = None
    # ALCE citation recall and precision after the run (eval/citations.py): one judge call per answer
    citations: bool = True
    price_in: float | None = None
    price_out: float | None = None
    voyage_rerank_price: float | None = None
    voyage_embed_price: float | None = None
    max_tokens: int | None = None
    max_usd: float | None = None
    acknowledged: bool = False
    confirmed_high: bool = False
    check_permission: bool = False  # the web page is the owner; tests and tools may ask for the time-limited permission

    def names(self) -> list[str]:
        return list(dict.fromkeys(self.set_names or ([self.set_name] if self.set_name else [])))


@dataclass
class Plan:
    name: str
    questions: list[EvalQuestion]
    requires: list[str]
    version: int
    digest: str = ""  # the set's content hash: tells an edited built-in set apart


def _job_id() -> str:
    return "j_" + str(int(time.time() * 1000))


def _tokens(lj: Any) -> int:
    """What a judge connection has used so far (a test's stand-in has no counter)."""
    return int(getattr(lj, "tokens", 0) or 0)


@dataclass
class JobState:
    id: str
    kind: str  # run | judge
    label: str
    set_name: str
    status: str = "starting"  # starting | running | judging | grading (RAGAS) | done | stopped | aborted | failed
    run_id: str = ""
    run_ids: list[str] = field(default_factory=list)
    check_permission: bool = False
    closing_note: str = ""  # added to the message when the job ends (each step's own message replaces the last)
    total: int = 0
    done: int = 0
    errors: int = 0
    drafted: int = 0  # drafting: questions written and checked so far
    target: int = 0  # drafting: questions asked for
    tokens: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    usd: float | None = 0.0
    started: float = field(default_factory=time.time)
    finished: float = 0.0
    message: str = ""
    cap_tokens: int = 0
    cap_usd: float | None = None
    workers: int = 1
    day_tokens: int = 0  # what today's ledger held when the job started (one job runs at a time)
    day_usd: float = 0.0
    day_cap_tokens: int = 0  # 0 = no daily check (a job made outside `start`)
    day_cap_usd: float | None = None
    per_answer_tokens: float = 0.0  # the estimate, until real answers say otherwise
    cancel: threading.Event = field(default_factory=threading.Event, repr=False)

    def public(self) -> dict[str, Any]:
        elapsed = (self.finished or time.time()) - self.started
        eta = (elapsed / self.done * (self.total - self.done)) if self.done and self.status == "running" else None
        return {"id": self.id, "kind": self.kind, "label": self.label, "set": self.set_name, "status": self.status,
                "run_id": self.run_id, "run_ids": self.run_ids, "total": self.total, "done": self.done,
                "errors": self.errors, "drafted": self.drafted, "target": self.target,
                "tokens": self.tokens, "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "cache_read_tokens": self.cache_read_tokens, "cache_write_tokens": self.cache_write_tokens,
                "usd": self.usd, "started": self.started,
                "finished": self.finished,
                "message": self.message, "cap_tokens": self.cap_tokens, "cap_usd": self.cap_usd,
                "workers": self.workers, "eta_seconds": eta,
                "active": self.status in ("starting", "running", "judging", "grading", "citing", "checking")}


def select_questions(questions: list[EvalQuestion], req: RunRequest) -> list[EvalQuestion]:
    chosen = [q for q in questions if (req.split is None or q.which_split() == req.split)
              and (not req.groups or q.group in req.groups)]
    if req.spread:
        chosen = spread(chosen, req.spread)
    return chosen[:req.limit] if req.limit else chosen


class Alongside:
    """Judge and check the citations of each answer as soon as it is saved, while the next answers are written, so a
    run ends soon after its last answer instead of judging and checking everything afterwards. Only the model calls
    run in the background; every read and write of the stores stays on the job's own thread (`add`, `finish`)."""

    WORKERS = 2  # checks at once, beside the answers at once: about as many calls as the judging step alone made

    def __init__(self, jobs: EvalJobs, state: JobState, store: AdminStore, set_name: str, judge: dict[str, Any] | None,
                 cite: dict[str, Any] | None, email: str, check_permission: bool) -> None:
        self.state = state
        self.questions = qsets.questions_by_id(store, set_name) if judge else {}
        self.tables = qsets.table_question_ids(store, set_name)  # answers to these are not citation-checked
        self.repeats = judge_repeats(judge) if judge else 1
        # a check that cannot start says so in the run's final note (the run's own note replaces the job message)
        self.start_notes: list[str] = []
        self.lj = jobs._open_judge(state, judge, email, check_permission, "The judge could not start") if judge \
            else None
        if judge and self.lj is None:
            self.start_notes.append(state.message + " The answers are kept, unjudged.")
        self.lc = jobs._open_judge(state, cite, email, check_permission, "The citation check could not start") \
            if cite else None
        if cite and self.lc is None:
            self.start_notes.append(state.message + " The citations are not checked.")
        self.find: Callable[[str], list[tuple[int, int, str]]] | None = None
        self._close_find: Callable[[], None] | None = None
        if self.lc is not None:
            self.find, self._close_find = jobs._passage_finder()
        self.guard = jobs._guard(state, self.tokens)
        self.pool = ThreadPoolExecutor(max_workers=self.WORKERS)
        self.judged: dict[tuple[str, int], Any] = {}
        self.checked: dict[tuple[str, int], citations.CitationCheck] = {}
        self.futures: list[Future[None]] = []
        self.asked_judge = 0
        self.tables_only = 0  # answers to table questions: no sentence-by-sentence citation check (from_tables)
        self.stopped = ""
        self._lock = threading.Lock()

    def tokens(self) -> int:
        """What the judge and the citation check have spent so far (not yet in the job's count)."""
        return sum(int(getattr(x, "tokens", 0) or 0) for x in (self.lj, self.lc) if x is not None)

    def add(self, rec: AnswerRecord) -> None:
        """Queue the checks of an answer just saved."""
        if self.stopped:
            return
        if self.lj is not None and to_judge([rec], self.questions):
            self.asked_judge += 1
            self.futures.append(self.pool.submit(self._judge_one, rec))
        if self.lc is not None and citations.from_tables(rec.qid, rec.sources, self.tables):
            self.tables_only += 1
        elif self.lc is not None and self.find is not None and rec.answer.strip() and rec.verdict != "error":
            item = (rec.qid, rec.repeat, rec.question, rec.answer, citations.passages_of(rec.sources, self.find))
            self.futures.append(self.pool.submit(self._check_one, item))

    def _allowed(self) -> bool:
        """The permission, Stop and the token and cost limits, checked before each call is sent."""
        if self.stopped:
            return False
        try:
            self.guard()
        except permission.EvalPermissionError as exc:
            self.stopped = str(exc)
            return False
        return True

    def _judge_one(self, rec: AnswerRecord) -> None:
        from rag.eval.judge import judge_answer

        if self._allowed() and self.lj is not None:
            with contextlib.suppress(permission.EvalPermissionError):  # stopped mid-answer: not judged
                got = judge_answer(self.lj.ask, self.questions[rec.qid], rec, self.repeats)
                with self._lock:
                    self.judged[(rec.qid, rec.repeat)] = got

    def _check_one(self, item: tuple[str, int, str, str, dict[int, str]]) -> None:
        if self._allowed() and self.lc is not None:
            lc = self.lc
            got = citations.check_answer(lambda prompt: lc.ask(citations.SYSTEM, prompt), item[2], item[3], item[4])
            with self._lock:
                self.checked[(item[0], item[1])] = got

    def finish(self, jobs: EvalJobs, store: AdminStore, run_id: str) -> None:
        """Wait for the checks still running (the job shows how many), then store them and say what was found."""
        state = self.state
        try:
            pending = [f for f in self.futures if not f.done()]
            if pending:
                # both checks on: the count is checks (each answer judged AND its citations checked), not answers
                state.status = ("checking" if self.lc is not None else "judging") if self.lj is not None \
                    else "citing"
                saved = (state.total, state.done)
                state.total, state.done = len(self.futures), len(self.futures) - len(pending)
                for _ in as_completed(pending):
                    state.done += 1
                if state.kind == "run":
                    state.total, state.done = saved
        finally:
            self.close()
        notes = list(self.start_notes)
        if self.lj is not None:
            jobs._book(state, store, run_id, self.lj, "judge")
            if self.asked_judge:
                notes.append(jobs._keep_judgments(store, run_id, self.lj, self.judged, self.asked_judge))
        if self.lc is not None:
            jobs._book(state, store, run_id, self.lc, "citations", {"answers": len(self.checked)})
            if self.checked:
                notes.append(jobs._keep_citations(store, run_id, self.lc, self.checked))
            if self.tables_only:
                notes.append(TABLES_NOT_CITED.format(n=self.tables_only))
        if self.stopped:
            notes.append(f"Checks stopped: {self.stopped}")
        if notes:
            state.message = " ".join(notes)

    def close(self) -> None:
        """Stop the background checks (those not started are dropped) and close the judges."""
        self.pool.shutdown(wait=True, cancel_futures=True)
        for lj in (self.lj, self.lc):
            if lj is not None:
                lj.close()
        if self._close_find is not None:
            self._close_find()
            self._close_find = None


class EvalJobs:
    def __init__(self, settings: Settings, store_path: Path) -> None:
        self.settings = settings
        self.store_path = store_path
        self._lock = threading.Lock()
        self._job: JobState | None = None
        self._thread: threading.Thread | None = None
        self._close_interrupted()

    def _close_interrupted(self) -> None:
        """A run still marked running when the server starts was cut off by a restart or crash (no job survives
        one): mark it failed, so it does not show as running forever or block every comparison with it."""
        try:
            store = self.store()
        except Exception:
            return
        try:
            for run in store.runs():
                if run.get("status") == "running":
                    store.finish(run["id"], "failed", "interrupted: the server stopped while this run was going")
        finally:
            store.close()

    def store(self) -> AdminStore:
        return AdminStore(self.store_path)

    def status(self) -> dict[str, Any] | None:
        # checked first: a job whose worker has ended is never reported as running (the page would warn "a test is
        # already running" with nothing running, and keep polling)
        self.active()
        return self._job.public() if self._job else None

    def active(self) -> bool:
        job = self._job
        if job is None or not job.public()["active"]:
            return False
        t = self._thread
        if t is not None and t.ident is not None and not t.is_alive():
            # the worker ended without saying so (it should not happen): free the slot instead of blocking every run
            job.status, job.message = "failed", job.message or "The job stopped unexpectedly."
            job.finished = job.finished or time.time()
            return False
        return True

    def stop(self) -> bool:
        if self._job and self.active():
            self._job.cancel.set()
            self._job.message = "Stopping: answers already started will finish."
            return True
        return False

    def wait(self, timeout: float = 30.0) -> None:
        """For tests: wait until the job thread has ended."""
        if self._thread:
            self._thread.join(timeout)

    # ---------------------------------------------------------------------------------- validation
    def prepare(self, req: RunRequest, store: AdminStore) -> tuple[list[Plan], dict[str, Any]]:
        names = req.names()
        if not names:
            raise JobError("Choose at least one question set.")
        if not 1 <= req.repeats <= 10:
            raise JobError("Tries per question: choose from 1 to 10.")
        if not 1 <= req.workers <= 8:
            raise JobError("Answers at once: choose from 1 to 8.")
        try:
            overrides = setups.validate(req.overrides)
        except setups.OverrideError as exc:
            raise JobError(str(exc)) from exc
        plans: list[Plan] = []
        for name in names:
            try:
                all_q, requires, version = qsets.load(store, name)
            except ValueError as exc:
                raise JobError(str(exc)) from exc
            chosen = select_questions(all_q, req)
            if not chosen:
                raise JobError(f"No questions of “{name}” match those choices.")
            plans.append(Plan(name, chosen, requires, version, qsets.set_hash(store, name)))
        return plans, overrides

    def start(self, req: RunRequest, email: str, who: str) -> dict[str, Any]:
        with self._lock:
            if self.active():
                raise JobError("A run is already going. Wait for it or stop it first.", "busy")
            store = self.store()
            try:
                plans, overrides = self.prepare(req, store)
                if not req.acknowledged:
                    raise JobError("Tick the box that says you understand this uses your keys and costs money.")
                if req.check_permission:
                    try:
                        permission.require(self.settings.data_dir)
                    except permission.EvalPermissionError as exc:
                        raise JobError(str(exc), "permission") from exc
                needs = list(dict.fromkeys(n for p in plans for n in p.requires))
                absent = missing_files(self.settings.data_dir, needs, req.scope_files or None)
                if absent:
                    raise JobError("These files must be uploaded and ready first: " + ", ".join(absent) + ".",
                                   "files")
                lim = limits(store)
                questions = [q for p in plans for q in p.questions]
                judge_effort(req.judge)  # a wrong choice is refused before anything starts
                if req.mode not in ("answers", "search"):
                    raise JobError("What to test: choose the answers or the search only.")
                if req.mode == "search":  # no model answers, so nothing to judge and nothing to try twice
                    req.judge, req.repeats, req.ragas, req.citations = {"mode": "none"}, 1, None, False
                if req.ragas is not None:
                    check_ragas(req.ragas)
                documents = document_questions(plans)
                tables_only = not documents and bool(req.citations or req.ragas is not None)
                if not documents:  # nothing for them to read: never spend on them
                    req.citations, req.ragas = False, None
                if req.answer_with not in ("chat", "judge"):
                    raise JobError("Model to test: choose the chat model or the judge model.")
                est = estimate(store, questions, req.repeats, set_name=plans[0].name, workers=req.workers,
                               judge_repeats=(judge_repeats(req.judge)
                                              if req.judge.get("mode") != "none" else 0),
                               price_in=req.price_in, price_out=req.price_out,
                               voyage_rerank_price=req.voyage_rerank_price, voyage_embed_price=req.voyage_embed_price,
                               search_only=req.mode == "search")
                if req.ragas is not None:
                    add_ragas_estimate(est, store, ragas_answers(documents, req.repeats))
                if req.citations:
                    add_citation_estimate(est, store, citation_answers(documents, req.repeats))
                day = ledger(store)["today"]
                if over(lim["per_run_tokens"], est["tokens"]["mid"]):
                    raise JobError(f"This would use about {est['tokens']['mid']:,} model tokens, over your "
                                   f"limit of {int(lim['per_run_tokens']):,} per run. Choose fewer questions or "
                                   "raise the limit.", "limit")
                if over(lim["per_day_tokens"], day["tokens"] + est["tokens"]["mid"]):
                    raise JobError("This would go over today's token limit "
                                   f"({int(lim['per_day_tokens']):,}). Raise the limit or try tomorrow.", "limit")
                usd = est["usd"]["mid"] if est["usd"] else None
                if usd is not None:
                    if over(lim["per_run_usd"], usd):
                        raise JobError(f"This would cost about ${usd:.2f}, over your limit of "
                                       f"${lim['per_run_usd']:.2f} per run.", "limit")
                    if over(lim["per_day_usd"], day["usd"] + usd):
                        raise JobError(f"This would take today's spend over ${lim['per_day_usd']:.2f}.", "limit")
                    if over(lim["confirm_over_usd"], usd) and not req.confirmed_high:
                        raise JobError(f"This may cost about ${usd:.2f}. Confirm once more to start.", "confirm")
                names = [p.name for p in plans]
                state = JobState(id=_job_id(), kind="run",
                                 label=req.label.strip() or f"{', '.join(names)} {time.strftime('%d %b %H:%M')}",
                                 set_name=", ".join(names), check_permission=req.check_permission,
                                 total=len(questions) * req.repeats, workers=req.workers,
                                 cap_tokens=int(min([x for x in (req.max_tokens, lim["per_run_tokens"]) if x] or [0])),
                                 cap_usd=min([x for x in (req.max_usd, lim["per_run_usd"]) if x] or [0]) or None
                                 if (req.price_in is not None and req.price_out is not None) else None,
                                 day_tokens=int(day["tokens"]), day_usd=float(day["usd"]),
                                 day_cap_tokens=int(lim["per_day_tokens"]), day_cap_usd=lim["per_day_usd"],
                                 per_answer_tokens=float(est["tokens_per_answer"]))
                store.add_audit(who, "run started", {"sets": ", ".join(names), "label": state.label,
                                                      "answers": state.total, "estimate": est["tokens"]["mid"],
                                                      "overrides": overrides,
                                                      "judge": req.judge.get("mode"),
                                                      **({"left out": "citations and RAGAS (table questions only)"}
                                                         if tables_only else {})})
                if tables_only:
                    state.closing_note = TABLES_ONLY
            finally:
                store.close()
            self._thread = None  # the previous job's worker is not this job's
            self._job = state
            self._thread = threading.Thread(target=self._work, args=(state, req, plans, overrides, email, who),
                                            daemon=True, name=f"eval-{state.id}")
            self._thread.start()
            return state.public()

    # ---------------------------------------------------------------------------------- the work
    def _guard(self, state: JobState, live_tokens: Any = None) -> Any:
        """Checked before every answer or judge call is sent: stop, the time-limited permission (command line), the
        per-run token and dollar caps and today's limits. The token caps apply whether or not prices are known.
        `live_tokens` gives tokens not yet in `state.tokens` (the judge's, while it judges)."""
        def guard() -> None:
            if state.cancel.is_set():
                raise permission.EvalPermissionError("You stopped the run.")
            if state.check_permission:
                permission.require(self.settings.data_dir)
            used = state.tokens + (int(live_tokens()) if live_tokens is not None else 0)
            if state.cap_tokens and used >= state.cap_tokens:
                raise permission.EvalPermissionError(f"The token limit ({state.cap_tokens:,}) was reached.")
            if state.cap_usd is not None and state.usd is not None and state.usd >= state.cap_usd:
                raise permission.EvalPermissionError(f"The cost limit (${state.cap_usd:.2f}) was reached.")
            if state.day_cap_tokens and state.day_tokens + used >= state.day_cap_tokens:
                raise permission.EvalPermissionError(f"Today's token limit ({state.day_cap_tokens:,}) was reached.")
            if (state.day_cap_usd and state.usd is not None  # 0 = no limit, as for the other limits
                    and state.day_usd + state.usd >= state.day_cap_usd):
                raise permission.EvalPermissionError(f"Today's cost limit (${state.day_cap_usd:.2f}) was reached.")
        return guard

    def _work(self, state: JobState, req: RunRequest, plans: list[Plan], overrides: dict[str, Any], email: str,
              who: str) -> None:
        store = self.store()
        try:
            live: LiveAgent | LiveSearch
            if req.mode == "search":
                live = open_search(self.settings, email, overrides, req.scope_files or None, req.voyage_rerank_price,
                                   req.voyage_embed_price, check_permission=req.check_permission)
            else:
                live = open_live(self.settings, email, req.price_in, req.price_out, overrides,
                                 req.scope_files or None, req.voyage_rerank_price, req.voyage_embed_price,
                                 check_permission=req.check_permission, use_judge_model=req.answer_with == "judge")
        except (ValueError, permission.EvalPermissionError) as exc:
            state.status, state.message, state.finished = "failed", str(exc)[:300], time.time()
            store.close()
            return
        except Exception as exc:
            state.status, state.finished = "failed", time.time()
            state.message = f"could not start ({type(exc).__name__})"
            store.close()
            return
        try:
            state.status = "running"
            final = "done"
            judging = req.judge.get("mode", "none") != "none"
            for plan in plans:
                if state.cancel.is_set():
                    final = "stopped"
                    break
                before = state.done
                # in an answer test the judge and the citation check follow the answers (Alongside); a search test has
                # neither (`start` turns both off for it)
                along = Alongside(self, state, store, plan.name, req.judge if judging else None,
                                  (req.judge if judging else {"mode": "saved"}) if req.citations else None, email,
                                  req.check_permission) \
                    if req.mode != "search" and (judging or req.citations) else None

                def progress(done: int, total: int, rec: AnswerRecord, base: int = before,
                             follow: Alongside | None = along) -> None:
                    state.done = base + done
                    state.errors += rec.verdict == "error"
                    state.tokens += tokens_of(rec)
                    state.input_tokens += rec.input_tokens
                    state.output_tokens += rec.output_tokens
                    state.cache_read_tokens += rec.cache_read_tokens
                    state.cache_write_tokens += rec.cache_write_tokens
                    if state.usd is not None:
                        # an answer that errored before the model replied costs nothing and must not switch off
                        # the dollar limits; an unknown price (the model's, or Voyage's) does
                        if not priced(rec):
                            state.usd = None
                        else:
                            state.usd += (rec.cost_usd or 0) + (rec.voyage_cost_usd or 0)
                    if follow is not None:
                        follow.add(rec)

                def started(run_id: str) -> None:
                    state.run_id = run_id
                    state.run_ids.append(run_id)

                fingerprint = {**live.fingerprint, "set_version": plan.version, "set_hash": plan.digest, "run_params": {
                    "split": req.split, "groups": req.groups, "limit": req.limit, "spread": req.spread,
                    "repeats": req.repeats, "overrides": overrides,
                    "files": len(req.scope_files), "judge": req.judge.get("mode", "none"), "mode": req.mode}}
                label = state.label if len(plans) == 1 else f"{state.label} · {plan.name}"
                try:
                    run_id = run_eval(plan.questions, live.answer, store, label=label, set_name=plan.name,
                                      fingerprint=fingerprint, repeats=req.repeats,
                                      max_tokens=max(1, state.cap_tokens - state.tokens) if state.cap_tokens else None,
                                      guard=self._guard(state, along.tokens if along is not None else None),
                                      progress=progress, rerank_candidates=live.rerank_candidates,
                                      workers=req.workers, locate=live.locate if isinstance(live, LiveAgent) else None,
                                      record=live.record if isinstance(live, LiveSearch) else None,
                                      on_start=started, tokens_per_answer=state.per_answer_tokens)
                except BaseException:
                    if along is not None:
                        along.close()
                    raise
                run = store.run(run_id) or {}
                status = str(run.get("status", "done"))
                state.message = str(run.get("note", ""))
                if along is not None:  # answers already paid for are judged and checked, even if the run stopped
                    along.finish(self, store, run_id)
                    state.status = "running"
                    if state.cancel.is_set():
                        final = "stopped"
                        break
                if status == "done" and req.ragas is not None and not state.cancel.is_set():
                    graded_before = state.done
                    judge = req.judge if req.judge.get("mode", "none") != "none" else {"mode": "saved"}
                    self._ragas(state, store, run_id, {**req.ragas, "judge": judge}, email, req.check_permission)
                    state.done = graded_before
                    state.status = "running"
                    if state.cancel.is_set():
                        final = "stopped"
                        break
                if status != "done":
                    final = status
                    break
            if state.status != "failed":
                state.status = final
                state.message = " ".join(x for x in (state.message, state.closing_note) if x)
        except Exception as exc:
            state.status, state.message = "failed", f"the run stopped unexpectedly ({type(exc).__name__})"
        finally:
            live.close()
            state.finished = time.time()
            if state.status in ("running", "judging", "grading", "citing", "checking"):
                state.status = "done"
            try:
                store.add_audit(who, f"run {state.status}", {"run": state.run_id, "answers": state.done,
                                                             "tokens": state.tokens, "usd": state.usd})
            finally:
                store.close()

    def _judge(self, state: JobState, store: AdminStore, run_id: str, judge: dict[str, Any], email: str,
               set_name: str, check_permission: bool = False) -> None:
        from rag.eval.judge import judge_run

        questions = qsets.questions_by_id(store, set_name)
        todo = to_judge(store.answers(run_id), questions)
        if not todo:
            return
        state.status = "judging"
        saved = (state.total, state.done)
        state.total, state.done = len(todo), 0
        # the judge thinks at its own effort (Settings, medium by default), never at the run's
        lj = self._open_judge(state, judge, email, check_permission, "The judge could not start")
        if lj is None:
            state.total, state.done = saved if state.kind == "run" else (state.total, state.done)
            return

        def judge_tokens() -> int:
            return _tokens(lj)

        try:
            results = judge_run(todo, questions, lj.ask, repeats=judge_repeats(judge), workers=4,
                                guard=self._guard(state, judge_tokens),
                                progress=lambda n, total: setattr(state, "done", n))
        finally:
            lj.close()
            if state.kind == "run":
                state.total, state.done = saved
            self._book(state, store, run_id, lj, "judge")
        state.message = self._keep_judgments(store, run_id, lj, results, len(todo))

    def _open_judge(self, state: JobState, judge: dict[str, Any], email: str, check_permission: bool,
                    failed: str) -> Any:
        """The judge model for this job (Settings, or the model the run names), or None with `failed` and the reason
        in the job's message."""
        from rag.eval.live_judge import judge_choice, open_judge

        model, separate = judge_choice(judge)
        try:
            return open_judge(self.settings, email, model, use_separate=separate,
                              check_permission=check_permission, effort=judge_effort(judge))
        except (ValueError, permission.EvalPermissionError) as exc:
            state.message = f"{failed}: {str(exc)[:200]}"
            return None

    @staticmethod
    def _book(state: JobState, store: AdminStore, run_id: str, lj: Any, kind: str,
              extra: dict[str, Any] | None = None) -> None:
        """Count what a judge spent in the job and in the run's spend ledger."""
        spent = _tokens(lj)
        state.tokens += spent
        if spent:
            store.add_spend(kind, run_id, spent, None, {**dict(getattr(lj, "used", {}) or {}), **(extra or {})})

    @staticmethod
    def _keep_judgments(store: AdminStore, run_id: str, lj: Any, results: dict[tuple[str, int], Any],
                        asked: int) -> str:
        """Store the judge's verdicts and say what happened."""
        from rag.eval.judge import PROMPT_VERSION, RUBRIC_VERSION, judgment_json

        # the id names the model AND its effort: the same model judging at another effort is another judge
        name = getattr(lj, "judge_id_name", None) or f"{lj.name}@{getattr(lj, 'effort', 'medium')}"
        jid = f"{name}|{RUBRIC_VERSION}|{PROMPT_VERSION}"
        before = store.judgments(run_id, jid)
        for (qid, repeat), j in results.items():
            if j.verdict == "error" and before.get((qid, repeat), {}).get("verdict") in ("pass", "fail"):
                continue  # judging again with the same judge: a call that failed now keeps the earlier verdict
            store.add_judgment(run_id, qid, repeat, jid, judgment_json(j))
        errors = sum(j.verdict == "error" for j in results.values())
        missed = asked - len(results)
        return (f"Judged {len(results)} answers with {name}"
                + (f" ({errors} could not be scored)" if errors else "")
                + (f"; {missed} not judged (stopped)" if missed else "")
                + (". Answers the judge could not grade stay ungraded (never counted right or wrong): judge "
                   "the run again to grade them." if errors or missed else "."))

    def start_drafting(self, name: str, units: list[Any], opts: Any, email: str, who: str, calls: int,
                       versions: dict[str, str] | None = None, est_tokens: int = 0,
                       source: str = "ours", drafter: Any = None) -> dict[str, Any]:
        """Draft questions for a custom set in the background (it takes minutes): progress by model call, Stop keeps
        what is already written, every draft is stored pending. `drafter` (table_draft.drafter_for) writes from
        documents and tables; without it, from the documents in `units`."""
        from rag.eval import draft
        from rag.eval.live_judge import open_judge

        with self._lock:
            if self.active():
                raise JobError("A run is already going. Wait for it or stop it first.", "busy")
            store = self.store()
            try:
                # drafting is paid with the same key: it counts against the same per-run and daily token limits
                lim = limits(store)
                day = ledger(store)["today"]
                if est_tokens and over(lim["per_day_tokens"], day["tokens"] + est_tokens):
                    raise JobError("This would go over today's token limit "
                                   f"({int(lim['per_day_tokens']):,}). Ask for fewer questions or raise the limit.",
                                   "limit")
                state = JobState(id=_job_id(), kind="draft",
                                 label=f"Drafting questions for {name}", set_name=name, total=calls, workers=3,
                                 target=int(opts.n),
                                 cap_tokens=int(lim["per_run_tokens"]), day_tokens=int(day["tokens"]),
                                 day_cap_tokens=int(lim["per_day_tokens"]))
                store.add_audit(who, "drafting started", {"set": name, "questions": opts.n, "drafter": source,
                                                          "level": opts.complexity,
                                                          "kinds": list(opts.kinds), "checked": opts.check,
                                                          "own instructions": bool(opts.instructions.strip())})
            finally:
                store.close()
            self._thread = None  # the previous job's worker is not this job's
            self._job = state

            def work() -> None:
                st = self.store()
                try:
                    try:
                        # written and checked by the judge model when one is saved: the model being tested then
                        # does not answer its own questions (it would find them easier); else the chat model
                        lj = open_judge(self.settings, email, None, use_separate=True, check_permission=False)
                    except (ValueError, permission.EvalPermissionError) as exc:
                        state.status, state.message = "failed", f"The model could not start: {str(exc)[:200]}"
                        return
                    state.status = "running"
                    cur = st.qset(name)
                    existing = list(cur["questions"]) if cur else []

                    def on_batch(batch: list[dict[str, Any]]) -> None:
                        # added to the set as it is now (a question may have been saved meanwhile); the set now has
                        # questions written against these file versions
                        st.edit_qset(name, lambda now: (now["requires"], [*now["questions"], *batch],
                                                        {**now.get("checked", {}), **(versions or {})}))
                        state.drafted += len(batch)

                    extra = {"ragas": 0}  # tokens RAGAS's own process used while writing

                    def step() -> None:
                        state.done = min(state.total, state.done + 1)
                        # shown live: drafting has no price
                        state.tokens = _tokens(lj) + extra["ragas"]

                    def more_calls(n: int) -> None:  # a top-up round replaces drafts the checks left out
                        state.total += n

                    guard = self._guard(state)  # state.tokens already holds every token drafting has used
                    limit_hit: list[str] = []

                    def stop_now() -> bool:  # Stop, or a token limit reached: no further model call starts
                        try:
                            guard()
                        except permission.EvalPermissionError as exc:
                            if not state.cancel.is_set() and not limit_hit:
                                limit_hit.append(str(exc))
                            return True
                        return False

                    try:
                        if source == "ragas":
                            samples, why = self._ragas_write(state, units, int(opts.n), email, guard, extra)
                            if not samples:
                                state.status = "stopped" if state.cancel.is_set() else "failed"
                                state.message = why or "RAGAS wrote no questions from this text."
                                return
                            state.total, state.done = len(samples), 0  # one step per question, checks included
                            state.message = f"RAGAS wrote {len(samples)}; turning them into our format and checking."
                            res = draft.from_ragas(lj.ask, samples, units, opts, existing, workers=3, step=step,
                                                   on_batch=on_batch, cancelled=stop_now)
                            if why:
                                res.notes.append(why)
                        else:
                            res = draft.draft_set(lj.ask, units, opts, existing, drafter=drafter, workers=3,
                                                  step=step, on_batch=on_batch, cancelled=stop_now,
                                                  more_calls=more_calls)
                    finally:
                        lj.close()
                        spent = _tokens(lj) + extra["ragas"]
                        state.tokens = spent
                        if spent:  # drafting is paid for with the same key: the day's ledger counts it
                            st.add_spend("draft", "", spent, None, {"set": name, **(getattr(lj, "used", {}) or {}),
                                                                   "embed_tokens": extra.get("ragas_embed", 0)})
                    dropped = sum(res.dropped.values())
                    why = "; ".join(f"{n} {k}" for k, n in res.dropped.most_common())
                    state.message = (f"Drafted {len(res.drafted)} of {res.asked} asked ("
                                     + ("written by RAGAS, " if source == "ragas" else "")
                                     + f"written and checked by {lj.name})"
                                     + (f"; left out {dropped}: {why}" if dropped else "")
                                     + (". " + " ".join(res.notes) if res.notes else "")
                                     + (f". Stopped early: {limit_hit[0]}" if limit_hit else "")
                                     + ". They count only after you approve them.")
                    if not res.drafted and res.dropped.get("the model call failed"):
                        state.status = "failed"
                    else:
                        state.status = "stopped" if state.cancel.is_set() else "done"
                    st.add_audit(who, f"drafting {state.status}", {"set": name, "asked": res.asked,
                                                                 "drafted": len(res.drafted), "left out": dropped,
                                                                 "why": dict(res.dropped)})
                except Exception as exc:
                    state.status, state.message = "failed", f"drafting stopped unexpectedly ({type(exc).__name__})"
                finally:
                    state.finished = time.time()
                    st.close()

            self._thread = threading.Thread(target=work, daemon=True, name=f"draft-{state.id}")
            self._thread.start()
            return state.public()

    # ------------------------------------------------------------------------------------------- RAGAS
    def _spawn(self, args: dict[str, Any], module: str = "rag.eval.ragas_eval") -> subprocess.Popen[str]:
        """A RAGAS process (its own: the server never loads RAGAS). Its error output is dropped: it could carry
        request details; it reports failures on its own output as {"type": "error", ...}. The drafting process gets
        its arguments in a file (the chosen text is too long for a command line)."""
        src = str(Path(__file__).resolve().parents[2])  # the directory holding the `rag` package
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(x for x in (src, os.environ.get("PYTHONPATH", "")) if x)}
        arg = json.dumps(args)
        if module == "rag.eval.ragas_draft":
            tmp = Path(self.settings.data_dir) / "eval" / f"ragas-draft-{os.getpid()}-{time.time_ns()}.json"
            tmp.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(arg, encoding="utf-8")
            arg = str(tmp)
        return subprocess.Popen([sys.executable, "-m", module, arg], stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, text=True, env=env)

    def _ragas_write(self, state: JobState, units: list[Any], n: int, email: str, guard: Any,
                     used: dict[str, int]) -> tuple[list[dict[str, Any]], str]:
        """RAGAS writes questions from the chosen text in its own process: (samples, why it stopped or ""). The
        tokens it uses are kept in used["ragas"] as they come. Stop and the token limits end the process."""
        pieces = [{"text": p.text, "file": u.file, "section": p.section, "page_start": p.page_start,
                   "page_end": p.page_end} for u in units for p in u.pieces]
        proc = self._spawn({"data_dir": str(self.settings.data_dir), "email": email, "pieces": pieces, "n": n},
                           "rag.eval.ragas_draft")
        samples: list[dict[str, Any]] = []
        why = ""
        done = threading.Event()

        def watch() -> None:
            while not done.wait(0.5):
                if state.cancel.is_set() and proc.poll() is None:
                    proc.terminate()

        threading.Thread(target=watch, daemon=True, name=f"ragas-draft-watch-{state.id}").start()
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                kind = msg.get("type")
                if "tokens" in msg:
                    used["ragas"] = int(msg["tokens"])
                    state.tokens = used["ragas"]
                if "embed_tokens" in msg:  # Voyage tokens RAGAS used to build its map of the text
                    used["ragas_embed"] = int(msg["embed_tokens"])
                if kind == "start":
                    state.message = (f"RAGAS is reading {msg.get('passages')} passages and building its map of the "
                                     f"text, then writes about {msg.get('asked')} questions. This takes minutes.")
                elif kind == "sample":
                    samples.append({k: msg.get(k) for k in ("question", "reference", "contexts", "synthesizer")})
                elif kind == "error":
                    why = f"RAGAS stopped: {str(msg.get('text', ''))[:200]}"
                if kind in ("progress", "start", "sample"):
                    try:
                        guard()
                    except permission.EvalPermissionError as exc:
                        why = str(exc)
                        proc.terminate()
                        break
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        finally:
            done.set()
            if proc.poll() is None:
                proc.kill()
            for old in (Path(self.settings.data_dir) / "eval").glob("ragas-draft-*.json"):
                old.unlink(missing_ok=True)
        return samples, why

    def _ragas(self, state: JobState, store: AdminStore, run_id: str, opts: dict[str, Any], email: str,
               check_permission: bool = False) -> None:
        """RAGAS-score one stored run in its own process, inside the job's stop button and token limits."""
        from rag.eval import ragas_eval

        todo = ragas_count(store, run_id)
        if not todo:
            return
        saved = (state.total, state.done)
        state.status, state.total, state.done = "grading", todo, 0
        args = {"run_id": run_id, "data_dir": str(self.settings.data_dir), "email": email,
                "judge": {"mode": str((opts.get("judge") or {}).get("mode", "saved")),
                          "model": str((opts.get("judge") or {}).get("model", "")),
                          "effort": judge_effort(opts.get("judge") or {})},
                "metrics": ragas_eval.check_metrics(opts.get("metrics") or []), "workers": 3,
                "check_permission": check_permission}
        live = {"tokens": 0, "embed_tokens": 0}  # model tokens, and Voyage tokens (answer relevancy embeds)
        guard = self._guard(state, lambda: live["tokens"])
        proc = self._spawn(args)
        done = threading.Event()
        why = {"text": ""}

        def watch() -> None:  # Stop pressed while a grading call is under way: end the process at once
            while not done.wait(0.5):
                if state.cancel.is_set() and proc.poll() is None:
                    proc.terminate()

        threading.Thread(target=watch, daemon=True, name=f"ragas-watch-{state.id}").start()
        graded, finished = 0, False
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                kind = msg.get("type")
                live["embed_tokens"] = int(msg.get("embed_tokens", live["embed_tokens"]))
                if kind == "progress":
                    graded = int(msg.get("done", graded))
                    state.done = graded
                    live["tokens"] = int(msg.get("tokens", 0))
                    try:
                        guard()
                    except permission.EvalPermissionError as exc:
                        why["text"] = str(exc)
                        proc.terminate()
                        break
                elif kind == "done":
                    finished = True
                    live["tokens"] = int(msg.get("tokens", live["tokens"]))
                elif kind == "error":
                    why["text"] = f"RAGAS stopped: {str(msg.get('text', ''))[:200]}"
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        finally:
            done.set()
            if proc.poll() is None:
                proc.kill()
            spent = live["tokens"]
            state.tokens += spent
            if spent:
                store.add_spend("ragas", run_id, spent, None, {"answers": graded, "embed_tokens": live["embed_tokens"]})
            if state.kind == "run":
                state.total, state.done = saved
        stopped = state.cancel.is_set()
        if not finished and not stopped and not why["text"]:  # it died without a word (out of memory, killed)
            why["text"] = f"The RAGAS process ended before it finished (exit code {proc.returncode})."
        note = (f"RAGAS scored {graded} of {todo} answers" + ("; stopped" if stopped else "")
                + (f". {why['text']}" if why["text"] else "."))
        state.message = f"{state.message} {note}".strip() if state.kind == "run" else note

    def start_ragas(self, run_id: str, opts: dict[str, Any], email: str, who: str,
                    check_permission: bool = False) -> dict[str, Any]:
        """RAGAS-score an already stored run (again, or with other metrics or another grader)."""
        with self._lock:
            if self.active():
                raise JobError("A run is already going. Wait for it or stop it first.", "busy")
            store = self.store()
            try:
                run = store.run(run_id)
                if run is None:
                    raise JobError("Unknown run.")
                if (run["fingerprint"].get("mode") or "answers") == "search":
                    raise JobError("A search-only run has no answers to score.")
                check_ragas(opts)
                judge_effort(opts.get("judge") or {})
                n = ragas_count(store, run_id)
                if not n:
                    raise JobError("This run has no answers RAGAS can score.")
                lim = limits(store)
                tokens = n * ragas_tokens_per_answer(store)
                if over(lim["per_run_tokens"], tokens):
                    raise JobError(f"That is about {tokens:,} tokens, over the per-run token limit.", "limit")
                day = ledger(store)["today"]
                if over(lim["per_day_tokens"], day["tokens"] + tokens):
                    raise JobError("That would go over today's token limit.", "limit")
                state = JobState(id=_job_id(), kind="ragas", label=f"RAGAS {run['label']}",
                                 set_name=run["set"], run_id=run_id, run_ids=[run_id], total=n,
                                 check_permission=check_permission, cap_tokens=int(lim["per_run_tokens"]),
                                 day_tokens=int(day["tokens"]), day_usd=float(day["usd"]),
                                 day_cap_tokens=int(lim["per_day_tokens"]), day_cap_usd=lim["per_day_usd"])
                store.add_audit(who, "ragas started", {"run": run_id, "answers": n, "metrics": opts.get("metrics"),
                                                        "judge": opts.get("judge")})
            finally:
                store.close()
            self._thread = None
            self._job = state

            def work() -> None:
                st = self.store()
                try:
                    self._ragas(state, st, run_id, opts, email, check_permission)
                    state.status = "stopped" if state.cancel.is_set() else "done"
                except Exception as exc:
                    state.status, state.message = "failed", f"RAGAS stopped unexpectedly ({type(exc).__name__})"
                finally:
                    state.finished = time.time()
                    try:
                        st.add_audit(who, f"ragas {state.status}", {"run": run_id, "tokens": state.tokens})
                    finally:
                        st.close()

            self._thread = threading.Thread(target=work, daemon=True, name=f"ragas-{state.id}")
            self._thread.start()
            return state.public()

    def _citations(self, state: JobState, store: AdminStore, run_id: str, judge: dict[str, Any], email: str,
                   check_permission: bool = False) -> None:
        """ALCE citation recall and precision of each answer (eval/citations.py), one judge call per answer."""
        records, about_tables = citable_answers(store, run_id)
        if about_tables:
            state.message = f"{state.message} {TABLES_NOT_CITED.format(n=about_tables)}".strip()
        if not records:
            return
        find, close_find = self._passage_finder()
        try:
            todo = [(r.qid, r.repeat, r.question, r.answer, citations.passages_of(r.sources, find)) for r in records]
        finally:
            close_find()
        state.status = "citing"
        saved = (state.total, state.done)
        state.total, state.done = len(todo), 0
        lj = self._open_judge(state, judge, email, check_permission, "The citation check could not start")
        if lj is None:
            state.total, state.done = saved if state.kind == "run" else (state.total, state.done)
            return

        def used() -> int:
            return _tokens(lj)

        results: dict[Any, Any] = {}
        stopped: list[str] = []  # why the check stopped early (Stop, a limit), to say so at the end
        limits = self._guard(state, used)

        def guard() -> None:
            try:
                limits()
            except permission.EvalPermissionError as exc:
                stopped[:1] = stopped[:1] or [str(exc)]
                raise

        try:
            results = citations.check_run(todo, lambda prompt: lj.ask(citations.SYSTEM, prompt), workers=4,
                                          guard=guard, progress=lambda n, total: setattr(state, "done", n))
        finally:
            lj.close()
            if state.kind == "run":
                state.total, state.done = saved
            # what was checked, not what was planned: a stopped check must not make later estimates too low
            self._book(state, store, run_id, lj, "citations", {"answers": len(results)})
        state.message = self._keep_citations(store, run_id, lj, results)
        if len(results) < len(todo):  # a check ended by Stop or a limit must not read as complete
            state.message += (f" {len(todo) - len(results)} of {len(todo)} answers were not checked"
                              f"{': ' + stopped[0] if stopped else ''}")

    def _passage_finder(self) -> tuple[Callable[[str], list[tuple[int, int, str]]], Callable[[], None]]:
        """A file's indexed passages as (first page, last page, text), for answers stored without their passages'
        text (citations.passages_of), and a function that closes the store."""
        from rag.app import doc_id_for, open_store

        man = open_store(self.settings)  # SQLite or Postgres, as the app saves passages
        uploads = self.settings.data_dir / "uploads"
        cache: dict[str, list[tuple[int, int, str]]] = {}

        def find(path: str) -> list[tuple[int, int, str]]:
            if path not in cache:
                doc = doc_id_for(uploads / path if not Path(path).is_absolute() else Path(path))
                cache[path] = [(c.page_start or 0, c.page_end or c.page_start or 0, c.text)
                               for c in man.manifest.chunks(doc)]
            return cache[path]

        return find, man.close

    @staticmethod
    def _keep_citations(store: AdminStore, run_id: str, lj: Any,
                        results: dict[tuple[str, int], citations.CitationCheck]) -> str:
        """Store each answer's citation check and say what the run scored."""
        name = getattr(lj, "judge_id_name", None) or f"{lj.name}@{getattr(lj, 'effort', 'medium')}"
        grader = f"{name}|cite{citations.VERSION}"
        for (qid, repeat), check in results.items():
            store.put_citations(run_id, qid, repeat, grader, check.as_json())
        summary = citations.summarize({k: v.as_json() for k, v in results.items()})
        return (f"Checked the citations of {len(results)} answers: recall "
                f"{summary['recall'] if summary['recall'] is not None else '–'}, precision "
                f"{summary['precision'] if summary['precision'] is not None else '–'}"
                + (f" ({summary['errors']} could not be checked)" if summary["errors"] else "") + ".")

    def start_citations(self, run_id: str, judge: dict[str, Any], email: str, who: str,
                        check_permission: bool = False) -> dict[str, Any]:
        """Check the citations of an already stored run (again, or for a run made before the check existed)."""
        with self._lock:
            if self.active():
                raise JobError("A run is already going. Wait for it or stop it first.", "busy")
            store = self.store()
            try:
                run = store.run(run_id)
                if run is None:
                    raise JobError("Unknown run.")
                if (run.get("fingerprint") or {}).get("mode") == "search":
                    raise JobError("A search-only run has no answers to check.")
                if check_permission:
                    try:
                        permission.require(self.settings.data_dir, ("model",))
                    except permission.EvalPermissionError as exc:
                        raise JobError(str(exc), "permission") from exc
                n = len(citable_answers(store, run_id)[0])
                if not n:
                    raise JobError("This run has no answers to check (table answers are checked against their "
                                   "computed answer instead).")
                lim = limits(store)
                judge_effort(judge)
                tokens = n * citation_tokens_per_answer(store)
                if over(lim["per_run_tokens"], tokens):
                    raise JobError("That is over the per-run token limit.", "limit")
                day = ledger(store)["today"]
                if over(lim["per_day_tokens"], day["tokens"] + tokens):
                    raise JobError("That would go over today's token limit.", "limit")
                state = JobState(id=_job_id(), kind="citations",
                                 label=f"Citations {run['label']}", set_name=run["set"], run_id=run_id,
                                 run_ids=[run_id], total=n, check_permission=check_permission,
                                 cap_tokens=int(lim["per_run_tokens"]), day_tokens=int(day["tokens"]),
                                 day_usd=float(day["usd"]), day_cap_tokens=int(lim["per_day_tokens"]),
                                 day_cap_usd=lim["per_day_usd"])
                store.add_audit(who, "citation check started", {"run": run_id, "answers": n, "judge": judge})
            finally:
                store.close()
            self._thread = None
            self._job = state

            def work() -> None:
                st = self.store()
                try:
                    self._citations(state, st, run_id, judge, email, check_permission)
                    state.status = "stopped" if state.cancel.is_set() else "done"
                except Exception as exc:
                    state.status, state.message = "failed", f"the citation check stopped ({type(exc).__name__})"
                finally:
                    state.finished = time.time()
                    st.close()

            self._thread = threading.Thread(target=work, daemon=True, name=f"citations-{state.id}")
            self._thread.start()
            return state.public()

    def start_judging(self, run_id: str, judge: dict[str, Any], email: str, who: str,
                      check_permission: bool = False) -> dict[str, Any]:
        """Judge an already stored run (again, or with another judge)."""
        with self._lock:
            if self.active():
                raise JobError("A run is already going. Wait for it or stop it first.", "busy")
            store = self.store()
            try:
                run = store.run(run_id)
                if run is None:
                    raise JobError("Unknown run.")
                if check_permission:
                    try:
                        permission.require(self.settings.data_dir, ("model",))
                    except permission.EvalPermissionError as exc:
                        raise JobError(str(exc), "permission") from exc
                questions = qsets.questions_by_id(store, run["set"])
                todo = to_judge(store.answers(run_id), questions)
                if not todo:
                    raise JobError("This run has no answers waiting for the judge.")
                lim = limits(store)
                judge_effort(judge)
                tokens = len(todo) * judge_repeats(judge) * JUDGE_TOKENS_PER_CALL
                if over(lim["per_run_tokens"], tokens):
                    raise JobError("That is over the per-run token limit.", "limit")
                day = ledger(store)["today"]
                if over(lim["per_day_tokens"], day["tokens"] + tokens):
                    raise JobError("That would go over today's token limit.", "limit")
                state = JobState(id=_job_id(), kind="judge", label=f"Judge {run['label']}",
                                 set_name=run["set"], run_id=run_id, run_ids=[run_id], total=len(todo),
                                 check_permission=check_permission, cap_tokens=int(lim["per_run_tokens"]),
                                 day_tokens=int(day["tokens"]), day_usd=float(day["usd"]),
                                 day_cap_tokens=int(lim["per_day_tokens"]), day_cap_usd=lim["per_day_usd"])
                store.add_audit(who, "judge started", {"run": run_id, "answers": len(todo), "judge": judge})
            finally:
                store.close()
            self._thread = None  # the previous job's worker is not this job's
            self._job = state

            def work() -> None:
                st = self.store()
                try:
                    state.status = "judging"
                    self._judge(state, st, run_id, judge, email, run["set"], check_permission)
                    state.status = "stopped" if state.cancel.is_set() else "done"
                except Exception as exc:
                    state.status, state.message = "failed", f"the judge stopped unexpectedly ({type(exc).__name__})"
                finally:
                    state.finished = time.time()
                    st.close()

            self._thread = threading.Thread(target=work, daemon=True, name=f"judge-{state.id}")
            self._thread.start()
            return state.public()
