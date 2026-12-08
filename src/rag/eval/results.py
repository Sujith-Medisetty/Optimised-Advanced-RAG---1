"""Results of evaluation runs: stored, summarised, and compared before/after.

One run = one configuration (its fingerprint) answering a question set, one or more times. The store keeps every
answer with its scores and its cost, so a run can always be read again; summaries and comparisons are computed from
the stored answers and never cached, so they cannot drift.

The comparison is what decides whether a change is kept. Accuracy is the gate: a change that is clearly worse is
rejected whatever it saves; one that is not worse and is cheaper or faster is kept; when the evidence is too thin to
tell (few questions, noisy answers) the answer is "inconclusive", never a guess.
"""

from __future__ import annotations

import json
import random
import sqlite3
import statistics
import time
import uuid
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

SCORED = ("pass", "fail", "error")  # unscored (judge) answers are left out of accuracy
SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY, created REAL NOT NULL, label TEXT NOT NULL, set_name TEXT NOT NULL, repeats INTEGER NOT NULL,
  fingerprint TEXT NOT NULL, status TEXT NOT NULL, note TEXT NOT NULL DEFAULT '');
CREATE TABLE IF NOT EXISTS answers (
  run_id TEXT NOT NULL, qid TEXT NOT NULL, repeat INTEGER NOT NULL, data TEXT NOT NULL,
  PRIMARY KEY (run_id, qid, repeat));
CREATE TABLE IF NOT EXISTS judgments (
  run_id TEXT NOT NULL, qid TEXT NOT NULL, repeat INTEGER NOT NULL, judge_id TEXT NOT NULL, created REAL NOT NULL,
  data TEXT NOT NULL, PRIMARY KEY (run_id, qid, repeat, judge_id));
CREATE TABLE IF NOT EXISTS eval_cfg (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS setups (
  id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE, overrides TEXT NOT NULL, note TEXT NOT NULL DEFAULT '',
  created REAL NOT NULL, created_by TEXT NOT NULL DEFAULT '');
CREATE TABLE IF NOT EXISTS qsets (
  name TEXT PRIMARY KEY, version INTEGER NOT NULL, requires TEXT NOT NULL, questions TEXT NOT NULL,
  updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS run_meta (
  run_id TEXT PRIMARY KEY, tags TEXT NOT NULL DEFAULT '[]', archived INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS audit (
  id INTEGER PRIMARY KEY AUTOINCREMENT, at REAL NOT NULL, who TEXT NOT NULL, action TEXT NOT NULL,
  detail TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS labels (
  run_id TEXT NOT NULL, qid TEXT NOT NULL, repeat INTEGER NOT NULL, label TEXT NOT NULL, note TEXT NOT NULL DEFAULT '',
  created REAL NOT NULL, PRIMARY KEY (run_id, qid, repeat));
"""


@dataclass
class AnswerRecord:
    qid: str
    group: str
    kind: str
    split: str
    repeat: int
    question: str
    answer: str
    sources: list[dict[str, Any]] = field(default_factory=list)
    verdict: str = "error"  # pass | fail | unscored | error
    missing: list[str] = field(default_factory=list)
    forbidden: list[str] = field(default_factory=list)
    anchors: float | None = None
    page_ok: bool | None = None
    seconds: float = 0.0
    model_calls: int = 0
    tool_calls: int = 0
    searches: int = 0
    rerank_passages: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cost_usd: float | None = None
    error: str = ""
    rerank_tokens: int = 0  # Voyage tokens this answer used for reranking
    embed_tokens: int = 0  # Voyage tokens for embedding the questions it searched
    voyage_cost_usd: float | None = None
    judged_by: str = ""  # the judge that gave this answer's verdict (empty: scored by exact checks)
    model_seconds: float = 0.0  # time spent waiting for the model (all calls added up)
    tool_seconds: float = 0.0  # time spent in tools: searching, reranking, reading


class ResultStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.executescript(SCHEMA)

    def close(self) -> None:
        self._db.close()

    def create_run(self, label: str, set_name: str, repeats: int, fingerprint: dict[str, Any]) -> str:
        run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
        self._db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?)",
                         (run_id, time.time(), label, set_name, repeats, json.dumps(fingerprint), "running", ""))
        self._db.commit()
        return run_id

    def add(self, run_id: str, rec: AnswerRecord) -> None:
        self._db.execute("INSERT OR REPLACE INTO answers VALUES (?,?,?,?)",
                         (run_id, rec.qid, rec.repeat, json.dumps(asdict(rec))))
        self._db.commit()

    def finish(self, run_id: str, status: str, note: str = "") -> None:
        self._db.execute("UPDATE runs SET status=?, note=? WHERE id=?", (status, note, run_id))
        self._db.commit()

    def runs(self) -> list[dict[str, Any]]:
        rows = self._db.execute(
            "SELECT id, created, label, set_name, repeats, fingerprint, status, note FROM runs ORDER BY created DESC")
        return [{"id": r[0], "created": r[1], "label": r[2], "set": r[3], "repeats": r[4],
                 "fingerprint": json.loads(r[5]), "status": r[6], "note": r[7]} for r in rows]

    def run(self, run_id: str) -> dict[str, Any] | None:
        return next((r for r in self.runs() if r["id"] == run_id), None)

    def answers(self, run_id: str) -> list[AnswerRecord]:
        rows = self._db.execute("SELECT data FROM answers WHERE run_id=? ORDER BY qid, repeat", (run_id,))
        return [AnswerRecord(**json.loads(r[0])) for r in rows]

    # ---- the judge's verdicts live beside the answers, never inside them: an old run can be judged (or judged again by
    # another judge) later without touching what was recorded when it was run
    def add_judgment(self, run_id: str, qid: str, repeat: int, judge_id: str, data: dict[str, Any]) -> None:
        self._db.execute("INSERT OR REPLACE INTO judgments VALUES (?,?,?,?,?,?)",
                         (run_id, qid, repeat, judge_id, time.time(), json.dumps(data)))
        self._db.commit()

    def judge_ids(self, run_id: str) -> list[str]:
        """Judges that scored this run, most recent first."""
        rows = self._db.execute("SELECT judge_id, MAX(created) c FROM judgments WHERE run_id=? GROUP BY judge_id "
                                "ORDER BY c DESC", (run_id,))
        return [r[0] for r in rows]

    def judgments(self, run_id: str, judge_id: str | None = None) -> dict[tuple[str, int], dict[str, Any]]:
        """{(question id, repeat): judgment} by one judge (the most recent one when not named)."""
        jid = judge_id or next(iter(self.judge_ids(run_id)), None)
        if jid is None:
            return {}
        rows = self._db.execute("SELECT qid, repeat, data FROM judgments WHERE run_id=? AND judge_id=?", (run_id, jid))
        return {(r[0], r[1]): json.loads(r[2]) for r in rows}

    def set_label(self, run_id: str, qid: str, repeat: int, label: str, note: str = "") -> None:
        self._db.execute("INSERT OR REPLACE INTO labels VALUES (?,?,?,?,?,?)",
                         (run_id, qid, repeat, label, note[:500], time.time()))
        self._db.commit()

    def labels(self) -> dict[tuple[str, str, int], str]:
        """A person's pass / fail / unsure per answer, across every run."""
        return {(r[0], r[1], r[2]): r[3] for r in self._db.execute("SELECT run_id, qid, repeat, label FROM labels")}


class AdminStore(ResultStore):
    """The results store plus what the Evals page keeps beside the runs: limits, named setups, custom question sets,
    run notes and tags, and an audit trail. Everything here is plain settings and text: never a key."""

    # ---- limits and the default setup
    def cfg(self, key: str, default: Any = None) -> Any:
        row = self._db.execute("SELECT value FROM eval_cfg WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set_cfg(self, key: str, value: Any) -> None:
        self._db.execute("INSERT OR REPLACE INTO eval_cfg VALUES (?,?)", (key, json.dumps(value)))
        self._db.commit()

    # ---- named setups (a name for a set of overrides)
    def setups(self) -> list[dict[str, Any]]:
        rows = self._db.execute("SELECT id, name, overrides, note, created, created_by FROM setups ORDER BY created")
        return [{"id": r[0], "name": r[1], "overrides": json.loads(r[2]), "note": r[3], "created": r[4],
                 "created_by": r[5]} for r in rows]

    def setup(self, setup_id: str) -> dict[str, Any] | None:
        return next((s for s in self.setups() if s["id"] == setup_id), None)

    def add_setup(self, name: str, overrides: dict[str, Any], note: str = "", by: str = "") -> str:
        setup_id = "s_" + uuid.uuid4().hex[:8]
        self._db.execute("INSERT INTO setups VALUES (?,?,?,?,?,?)",
                         (setup_id, name, json.dumps(overrides), note[:300], time.time(), by))
        self._db.commit()
        return setup_id

    def delete_setup(self, setup_id: str) -> bool:
        cur = self._db.execute("DELETE FROM setups WHERE id=?", (setup_id,))
        self._db.commit()
        return cur.rowcount > 0

    # ---- custom question sets
    def qsets(self) -> list[dict[str, Any]]:
        rows = self._db.execute("SELECT name, version, requires, questions, updated FROM qsets ORDER BY name")
        return [{"name": r[0], "version": r[1], "requires": json.loads(r[2]), "questions": json.loads(r[3]),
                 "updated": r[4]} for r in rows]

    def qset(self, name: str) -> dict[str, Any] | None:
        return next((s for s in self.qsets() if s["name"] == name), None)

    def put_qset(self, name: str, requires: list[str], questions: list[dict[str, Any]]) -> int:
        """Create or replace a custom set; every change raises its version (a run records the version it used)."""
        old = self.qset(name)
        version = (old["version"] if old else 0) + 1
        self._db.execute("INSERT OR REPLACE INTO qsets VALUES (?,?,?,?,?)",
                         (name, version, json.dumps(requires), json.dumps(questions), time.time()))
        self._db.commit()
        return version

    def delete_qset(self, name: str) -> bool:
        cur = self._db.execute("DELETE FROM qsets WHERE name=?", (name,))
        self._db.commit()
        return cur.rowcount > 0

    # ---- notes, tags, archive
    def meta(self, run_id: str) -> dict[str, Any]:
        row = self._db.execute("SELECT tags, archived FROM run_meta WHERE run_id=?", (run_id,)).fetchone()
        return {"tags": json.loads(row[0]), "archived": bool(row[1])} if row else {"tags": [], "archived": False}

    def set_meta(self, run_id: str, tags: list[str] | None = None, archived: bool | None = None) -> None:
        cur = self.meta(run_id)
        tags = cur["tags"] if tags is None else [t.strip()[:30] for t in tags if t.strip()][:8]
        arch = cur["archived"] if archived is None else archived
        self._db.execute("INSERT OR REPLACE INTO run_meta VALUES (?,?,?)", (run_id, json.dumps(tags), int(arch)))
        self._db.commit()

    def rename_run(self, run_id: str, label: str | None = None, note: str | None = None) -> None:
        if label is not None:
            self._db.execute("UPDATE runs SET label=? WHERE id=?", (label.strip()[:80] or "run", run_id))
        if note is not None:
            self._db.execute("UPDATE runs SET note=? WHERE id=?", (note.strip()[:500], run_id))
        self._db.commit()

    def delete_run(self, run_id: str) -> None:
        for table in ("answers", "judgments", "labels", "run_meta"):
            col = "run_id"
            self._db.execute(f"DELETE FROM {table} WHERE {col}=?", (run_id,))
        self._db.execute("DELETE FROM runs WHERE id=?", (run_id,))
        self._db.commit()

    # ---- audit trail
    def add_audit(self, who: str, action: str, detail: dict[str, Any] | None = None) -> None:
        self._db.execute("INSERT INTO audit (at, who, action, detail) VALUES (?,?,?,?)",
                         (time.time(), who, action, json.dumps(detail or {})))
        self._db.commit()

    def audits(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = self._db.execute("SELECT at, who, action, detail FROM audit ORDER BY id DESC LIMIT ?", (limit,))
        return [{"at": r[0], "who": r[1], "action": r[2], "detail": json.loads(r[3])} for r in rows]


def apply_judgments(records: Sequence[AnswerRecord], judged: dict[tuple[str, int], dict[str, Any]],
                    judge_id: str) -> list[AnswerRecord]:
    """The records with each judge-type answer's verdict taken from the judge (pass / fail), so that summaries and
    comparisons count them. An answer the judge could not score stays 'unscored'."""
    out = []
    for r in records:
        j = judged.get((r.qid, r.repeat))
        if r.kind == "judge" and j and j.get("verdict") in ("pass", "fail"):
            out.append(replace(r, verdict=j["verdict"], judged_by=judge_id))
        else:
            out.append(r)
    return out


# ------------------------------------------------------------------------------------------ summaries
def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def pass_rates(records: Sequence[AnswerRecord]) -> dict[str, float]:
    """Per question: the share of its (repeated) answers that were right. Errors count as wrong."""
    by_q: dict[str, list[bool]] = defaultdict(list)
    for r in records:
        if r.verdict in SCORED:
            by_q[r.qid].append(r.verdict == "pass")
    return {q: sum(v) / len(v) for q, v in by_q.items()}


def _mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def summarize(records: Sequence[AnswerRecord]) -> dict[str, Any]:
    rates = pass_rates(records)
    groups: dict[str, list[float]] = defaultdict(list)
    group_of = {r.qid: r.group for r in records}
    for q, rate in rates.items():
        groups[group_of[q]].append(rate)
    pages = [r.page_ok for r in records if r.page_ok is not None and r.verdict != "error"]
    costs = [r.cost_usd for r in records]
    by_q: dict[str, set[str]] = defaultdict(set)
    for r in records:
        if r.verdict in ("pass", "fail"):
            by_q[r.qid].add(r.verdict)
    secs = [r.seconds for r in records]
    return {
        "answers": len(records), "questions": len({r.qid for r in records}),
        "scored_questions": len(rates), "accuracy": _mean(list(rates.values())) if rates else None,
        "unscored": sum(r.verdict == "unscored" for r in records),
        "errors": sum(r.verdict == "error" for r in records),
        "flaky_questions": sum(len(v) > 1 for v in by_q.values()),  # right on one repeat, wrong on another
        "by_group": {g: {"questions": len(v), "accuracy": _mean(v)} for g, v in sorted(groups.items())},
        "citation_accuracy": (sum(pages) / len(pages)) if pages else None,
        "seconds_median": percentile(secs, 0.5), "seconds_p95": percentile(secs, 0.95), "seconds_mean": _mean(secs),
        "model_calls_mean": _mean([r.model_calls for r in records]),
        "model_seconds_mean": _mean([r.model_seconds for r in records]),
        "tool_seconds_mean": _mean([r.tool_seconds for r in records]),
        "searches_mean": _mean([r.searches for r in records]),
        "rerank_passages_mean": _mean([r.rerank_passages for r in records]),
        "input_tokens_mean": _mean([r.input_tokens for r in records]),
        "output_tokens_mean": _mean([r.output_tokens for r in records]),
        "cache_read_tokens_mean": _mean([r.cache_read_tokens for r in records]),
        "tokens_mean": _mean([r.input_tokens + r.output_tokens for r in records]),  # fresh in + out (cached apart)
        "cost_usd_mean": _mean([c for c in costs if c is not None]) if costs and None not in costs else None,
        "rerank_tokens_mean": _mean([r.rerank_tokens for r in records]),
        "embed_tokens_mean": _mean([r.embed_tokens for r in records]),
        "voyage_cost_usd_mean": (_mean([r.voyage_cost_usd for r in records if r.voyage_cost_usd is not None])
                                 if records and all(r.voyage_cost_usd is not None for r in records) else None),
    }


# ------------------------------------------------------------------------------------------ before / after
def _change_pct(before: float, after: float) -> float | None:
    return None if before == 0 else (after - before) / before * 100


def compare(before: Sequence[AnswerRecord], after: Sequence[AnswerRecord], *, seed: int = 0,
            resamples: int = 2000) -> dict[str, Any]:
    """Paired comparison over the questions both runs scored. The accuracy interval is a bootstrap over questions:
    it says how far the difference could be from chance with THESE questions."""
    a, b = pass_rates(before), pass_rates(after)
    common = sorted(set(a) & set(b))
    deltas = [b[q] - a[q] for q in common]
    rng = random.Random(seed)
    lo = hi = 0.0
    if deltas:
        means = sorted(_mean([deltas[rng.randrange(len(deltas))] for _ in deltas]) for _ in range(resamples))
        lo, hi = means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]
    sa, sb = summarize(before), summarize(after)
    out: dict[str, Any] = {"questions_compared": len(common), "accuracy_before": sa["accuracy"],
                           "accuracy_after": sb["accuracy"], "accuracy_delta": _mean(deltas) if deltas else None,
                           "accuracy_ci": (lo, hi) if deltas else None}
    for key in ("seconds_median", "seconds_p95", "input_tokens_mean", "output_tokens_mean", "cache_read_tokens_mean",
                "tokens_mean", "searches_mean", "model_calls_mean", "rerank_passages_mean"):
        out[f"{key}_change_pct"] = _change_pct(sa[key], sb[key])
    ca, cb = sa["cost_usd_mean"], sb["cost_usd_mean"]
    out["cost_usd_mean_change_pct"] = _change_pct(ca, cb) if ca is not None and cb is not None else None
    return out


def verdict(cmp: dict[str, Any], *, tolerance: float = 0.02, min_gain_pct: float = 5.0) -> tuple[str, str]:
    """keep | reject | inconclusive, with the reason in words.

    reject        accuracy is clearly worse (even the best case of the interval is below zero)
    keep          accuracy is not worse by more than `tolerance` (worst case of the interval) AND cost or time fell
                  by at least `min_gain_pct`
    inconclusive  anything else: the interval is too wide to rule out a loss, or nothing got cheaper or faster"""
    ci = cmp["accuracy_ci"]
    if ci is None:
        return "inconclusive", "no question was scored in both runs"
    lo, hi = ci
    if hi < 0:
        return "reject", f"accuracy is clearly lower (change between {lo:+.1%} and {hi:+.1%})"
    cmp = {**cmp, "tokens_mean_change_pct": cmp.get("tokens_mean_change_pct", cmp.get("input_tokens_mean_change_pct"))}
    gains = [(name, -cmp[k]) for name, k in (("time", "seconds_median_change_pct"),
                                              ("tokens", "tokens_mean_change_pct"),
                                              ("cost", "cost_usd_mean_change_pct")) if cmp.get(k) is not None]
    saved = [f"{name} {gain:.0f}% lower" for name, gain in gains if gain >= min_gain_pct]
    if lo >= -tolerance and saved:
        return "keep", f"accuracy held (worst case {lo:+.1%}); {', '.join(saved)}"
    if lo < -tolerance:
        return "inconclusive", f"accuracy could be lower by up to {-lo:.1%}; more questions or repeats are needed"
    return "inconclusive", "accuracy held but nothing got clearly cheaper or faster"
