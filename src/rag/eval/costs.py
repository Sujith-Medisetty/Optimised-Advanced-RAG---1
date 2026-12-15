"""What evaluation runs cost and may cost: the limits the admin sets, the day's spend ledger, and the estimates
shown before anything starts (answers, the judge, the citation check, RAGAS, search-only tests). Nothing here calls
a model or spends a key; `jobs.py` checks these before and during every run."""

from __future__ import annotations

import math
import statistics
from datetime import datetime
from typing import Any

from rag.eval import citations, qsets
from rag.eval.questions import EvalQuestion
from rag.eval.results import AdminStore, AnswerCost, AnswerRecord, is_answered, tokens_of

MAX_JUDGE_REPEATS = 5
EFFORTS = ("low", "medium", "high", "xhigh", "max")
CHECK_WORKERS = 2  # judge and citation checks at once, beside the answers: about the calls judging alone made
RANGE = (("low", 0.7), ("mid", 1.0), ("high", 1.5))  # every estimate's range: 30% under to 50% over


def _band(x: float, digits: int | None = None) -> dict[str, Any]:
    """An estimate's low, mid and high: rounded to `digits`, or whole numbers when None."""
    return {k: int(x * f) if digits is None else round(x * f, digits) for k, f in RANGE}


def _per_answer(store: AdminStore, kind: str, default: int) -> int:
    """Tokens per answer measured from earlier jobs of this kind (the spend ledger), or `default`."""
    rows = [(t, (d or {}).get("answers", 0)) for t, d in store.spend_rows(kind)]
    answers = sum(n for _, n in rows)
    return int(sum(t for t, _ in rows) / answers) if answers else default


def _add_tokens(est: dict[str, Any], tokens: int) -> None:
    for k, f in RANGE:
        est["tokens"][k] = int(est["tokens"][k] + tokens * f)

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


def ledger(store: AdminStore) -> dict[str, Any]:
    """Spend today ({tokens, usd}), from the stored answers and the recorded judge and drafting calls (never an
    estimate). Only today's runs are read: this is asked before every job starts. Unpriced spend adds no dollars."""
    midnight = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    today: dict[str, Any] = {"tokens": 0, "usd": 0.0}
    for run in store.runs():
        if run["created"] < midnight:
            continue
        spent = spend_of(store.answers(run["id"]))
        today["tokens"] += spent["tokens"]
        today["usd"] += spent["usd"] or 0.0
    for row in store.spends(midnight):  # the judge and question drafting
        today["tokens"] += row["tokens"]
        today["usd"] += row["usd"] or 0.0
    return today


def estimate(store: AdminStore, questions: list[EvalQuestion], repeats: int, *, set_name: str, workers: int,
             judge_repeats: int, price_in: float | None, price_out: float | None, voyage_rerank_price: float | None,
             voyage_embed_price: float | None, search_only: bool = False) -> dict[str, Any]:
    """What a run will roughly use, with a range, from what earlier runs of the same set used (or from assumptions,
    which it says so about). Dollars appear only when the prices needed are known."""
    if search_only:
        return estimate_search(store, len(questions) * repeats, workers, voyage_rerank_price, voyage_embed_price)
    answers = len(questions) * repeats
    history: list[AnswerCost] = []
    same: list[AnswerCost] = []
    for run in store.runs()[:12]:
        # a search-only run and a failed answer used no model tokens: averaging them in estimates a real run at ~0
        if run["status"] not in ("done", "stopped") or run["fingerprint"].get("mode") == "search":
            continue
        recs = [r for r in store.answer_costs(run["id"]) if not r.error]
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
    # every answer is judged (since scorer 8; the injection answers whose code word shows are not, but that is not known
    # before the run); a fail is judged CONFIRM_FAILS more times (about a fifth of answers is assumed to fail)
    from rag.eval.judge import CONFIRM_FAILS, EXPECTED_FAIL_SHARE

    judged = (math.ceil(len(questions) * repeats * (max(1, judge_repeats) + CONFIRM_FAILS * EXPECTED_FAIL_SHARE))
              if judge_repeats else 0)
    tokens = answers * per_tokens + judged * JUDGE_TOKENS_PER_CALL
    in_share = (statistics.fmean(r.input_tokens + r.cache_write_tokens for r in base) / per_tokens
                if base and per_tokens else 0.9)
    per_cached = statistics.fmean(r.cache_read_tokens for r in base) if base else 0.0
    out: dict[str, Any] = {"answers": answers, "judge_calls": judged, "assumed": assumed,
                           "tokens_per_answer": per_tokens,
                           "tokens": _band(tokens),
                           # the same total told apart: in, out, and what is re-read from cache (not in the total)
                           "split": {"input": int(tokens * in_share), "output": int(tokens * (1 - in_share)),
                                     "cached": int(answers * per_cached)},
                           "rerank_tokens": int(answers * per_rerank)}
    # the judge's calls run beside the answers (jobs.Alongside): the run takes the longer of the two, plus the last
    # checks
    answering = answers * per_seconds / max(1, workers) / 60
    checking = judged * 6 / 60 / CHECK_WORKERS
    minutes = max(answering, checking) + (1.0 if judged else 0.0)
    out["minutes"] = _band(minutes, 1)
    usd: float | None = None
    if price_in is not None and price_out is not None:
        model_usd = tokens * (in_share * price_in + (1 - in_share) * price_out) / 1_000_000
        usd = None  # without a Voyage price the figure would leave out a real cost: say nothing instead
        if voyage_rerank_price is not None:
            usd = model_usd + out["rerank_tokens"] * voyage_rerank_price / 1_000_000
            if voyage_embed_price is not None:
                usd += answers * 5 * 40 * voyage_embed_price / 1_000_000  # about five short question embeddings
    out["usd"] = None if usd is None else _band(usd, 4)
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


def citable_answers(store: AdminStore, run_id: str) -> tuple[list[AnswerRecord], int]:
    """The stored answers the citation check reads (answered, no error, not about a table), and how many answered
    ones were left out for being about a table. The one rule for the check, its start count and its skip note."""
    answered = [r for r in store.answers(run_id) if is_answered(r)]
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
    return sum(1 for r in store.answers(run_id) if is_answered(r) and r.kind != "abstain"
               and not citations.from_tables(r.qid, r.sources, tables))


def ragas_tokens_per_answer(store: AdminStore) -> int:
    """From earlier RAGAS scoring (the spend ledger), or the assumed figure."""
    from rag.eval import ragas_eval

    return _per_answer(store, "ragas", ragas_eval.TOKENS_PER_ANSWER)


def add_ragas_estimate(est: dict[str, Any], store: AdminStore, answers: int) -> None:
    """Adds RAGAS's tokens to a run estimate (graded by the judge model: no dollar figure is known for it)."""
    tokens = answers * ragas_tokens_per_answer(store)
    est["ragas"] = {"answers": answers, "tokens": tokens}
    _add_tokens(est, tokens)
    est["minutes"] = {k: round(v + answers * 20 / 3 / 60, 1) for k, v in est["minutes"].items()}
    est.setdefault("notes", []).append(f"RAGAS scores about {answers} answers with the judge model: about "
                                       f"{tokens:,} tokens more (included above).")


def citation_tokens_per_answer(store: AdminStore) -> int:
    """Measured from earlier citation checks (their spend), or a starting guess."""
    return _per_answer(store, "citations", citations.TOKENS_PER_ANSWER)


def add_citation_estimate(est: dict[str, Any], store: AdminStore, answers: int) -> None:
    """Adds the citation check's judge tokens to a run estimate."""
    tokens = answers * citation_tokens_per_answer(store)
    est["citations"] = {"answers": answers, "tokens": tokens}
    _add_tokens(est, tokens)
    est.setdefault("notes", []).append(f"The citation check reads about {answers} answers with the judge model: "
                                       f"about {tokens:,} tokens more (included above).")


def estimate_search(store: AdminStore, searches: int, workers: int, voyage_rerank_price: float | None,
                    voyage_embed_price: float | None) -> dict[str, Any]:
    """A search-only test: no model tokens, one search (an embedding and a rerank) per question."""
    seen = [r for run in store.runs()[:30] if run["fingerprint"].get("mode") == "search"
            and run["status"] in ("done", "stopped") for r in store.answer_costs(run["id"]) if r.rerank_tokens]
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
            "minutes": _band(minutes, 1), "usd": None if usd is None else _band(usd, 4),
            "notes": notes, "search_only": True}
