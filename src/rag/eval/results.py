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
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

SCORED = ("pass", "fail", "error")  # answers not yet graded by the judge ("unscored") are left out of accuracy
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
CREATE TABLE IF NOT EXISTS ragas (
  run_id TEXT NOT NULL, qid TEXT NOT NULL, repeat INTEGER NOT NULL, grader TEXT NOT NULL, created REAL NOT NULL,
  data TEXT NOT NULL, PRIMARY KEY (run_id, qid, repeat, grader));
CREATE TABLE IF NOT EXISTS citations (
  run_id TEXT NOT NULL, qid TEXT NOT NULL, repeat INTEGER NOT NULL, grader TEXT NOT NULL, created REAL NOT NULL,
  data TEXT NOT NULL, PRIMARY KEY (run_id, qid, repeat, grader));
CREATE TABLE IF NOT EXISTS qsets (
  name TEXT PRIMARY KEY, version INTEGER NOT NULL, requires TEXT NOT NULL, questions TEXT NOT NULL,
  updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS run_meta (
  run_id TEXT PRIMARY KEY, tags TEXT NOT NULL DEFAULT '[]', archived INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS audit (
  id INTEGER PRIMARY KEY AUTOINCREMENT, at REAL NOT NULL, who TEXT NOT NULL, action TEXT NOT NULL,
  detail TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS spend (
  id INTEGER PRIMARY KEY AUTOINCREMENT, at REAL NOT NULL, kind TEXT NOT NULL, run_id TEXT NOT NULL DEFAULT '',
  tokens INTEGER NOT NULL, usd REAL, detail TEXT NOT NULL DEFAULT '{}');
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
    missing: list[str] = field(default_factory=list)  # runs before scorer 8: required phrases not found
    forbidden: list[str] = field(default_factory=list)  # scorer 8: `never` code words found (before: forbidden phrases)
    anchors: float | None = None  # runs before scorer 8 only
    page_ok: bool | None = None  # cited page overlap: a cited range touches an expected page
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
    cache_write_tokens: int = 0  # input tokens written to the provider's cache (billed at about 125%)
    page_exact: bool | None = None  # citation accuracy: a cited source of at most 3 pages includes an expected page
    judge_failed: bool = False  # the judge could not grade this answer: it stays unscored (counted apart, never right)
    search_ms: dict[str, int] = field(default_factory=dict)  # its searches' time per step: embed, meaning, keyword,
    # combine, rerank, assemble (all its searches added up, in milliseconds)
    declined: bool | None = None  # the judge read the answer as "the documents do not say" (None: not known)
    trace: dict[str, Any] | None = None  # where the evidence went (eval/trace.py); None in runs made before traces
    retrieval: dict[str, Any] | None = None  # what the lookups returned (chunk ids), so a trace can be recomputed
    search: dict[str, Any] | None = None  # search-only runs: where the right passages ranked (eval/retrieval.py)
    citation_check: dict[str, Any] | None = None  # the answer's own citation check, before it took any out:
    # {removed, claims, citations, helpful} (None: the setting was off)
    steps: list[dict[str, Any]] | None = None  # its tool calls in order: {tool, args, key, ok} (None: runs made
    # before 2026-12-13, which kept only how many)
    lookup_limit: bool = False  # it used every lookup it was allowed and was told to answer with what it had
    first_words_ms: int | None = None  # how long until its first words appeared, hidden thinking left out (None:
    # runs made before 2026-12-14)


# every change to a custom question set reads and writes it under this lock (see AdminStore.edit_qset); the server is
# one process, so this is enough to keep two changes at the same moment from losing each other
QSET_LOCK = threading.RLock()
QsetChange = tuple[list[str], list[dict[str, Any]], dict[str, str] | None]  # (requires, questions, checked or None)


def store_path(data_dir: str | Path) -> Path:
    """Where the test results and the Evals page's own data are kept."""
    return Path(data_dir) / "eval" / "results.sqlite"


class ResultStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.executescript(SCHEMA)
        cols = {r[1] for r in self._db.execute("PRAGMA table_info(qsets)")}
        if "checked" not in cols:  # stores made before sets recorded the file versions they were checked against
            self._db.execute("ALTER TABLE qsets ADD COLUMN checked TEXT NOT NULL DEFAULT '{}'")
            self._db.commit()
        if "created" not in cols:  # stores made before sets recorded when they were made
            self._db.execute("ALTER TABLE qsets ADD COLUMN created REAL")
            self._backfill_created()
            self._db.commit()

    def _backfill_created(self) -> None:
        """A set made before `created` existed: the time of its "question set created" audit entry, or failing one,
        the time it was last changed."""
        first: dict[str, float] = {}
        has_audit = self._db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='audit'").fetchone()
        if has_audit:
            for at, detail in self._db.execute(
                    "SELECT at, detail FROM audit WHERE action='question set created' ORDER BY at"):
                try:
                    name = json.loads(detail).get("set")
                except ValueError:
                    continue
                if isinstance(name, str):
                    first.setdefault(name, at)
        for name, updated in self._db.execute("SELECT name, updated FROM qsets WHERE created IS NULL").fetchall():
            self._db.execute("UPDATE qsets SET created=? WHERE name=?", (first.get(name, updated), name))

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

    def replace_scoring(self, run_id: str, records: Sequence[AnswerRecord], scorer: int, note: str) -> None:
        """Store a run's answers scored again (scripts/regrade.py), with the scorer version in its fingerprint and a
        note saying so. Only the scoring fields should differ from what was recorded: the answers stay as given."""
        row = self._db.execute("SELECT fingerprint, note FROM runs WHERE id=?", (run_id,)).fetchone()
        if row is None:
            raise LookupError(run_id)
        fp = {**json.loads(row[0]), "scorer": scorer}
        with self._db:
            for rec in records:
                self._db.execute("INSERT OR REPLACE INTO answers VALUES (?,?,?,?)",
                                 (run_id, rec.qid, rec.repeat, json.dumps(asdict(rec))))
            self._db.execute("UPDATE runs SET fingerprint=?, note=? WHERE id=?",
                             (json.dumps(fp), (f"{row[1]} · {note}" if row[1] else note)[:500], run_id))

    def finish(self, run_id: str, status: str, note: str = "") -> None:
        self._db.execute("UPDATE runs SET status=?, note=? WHERE id=?", (status, note, run_id))
        self._db.commit()

    _RUN = "SELECT id, created, label, set_name, repeats, fingerprint, status, note FROM runs"

    @staticmethod
    def _run_of(r: Any) -> dict[str, Any]:
        return {"id": r[0], "created": r[1], "label": r[2], "set": r[3], "repeats": r[4],
                "fingerprint": json.loads(r[5]), "status": r[6], "note": r[7]}

    def runs(self) -> list[dict[str, Any]]:
        return [self._run_of(r) for r in self._db.execute(f"{self._RUN} ORDER BY created DESC")]

    def run(self, run_id: str) -> dict[str, Any] | None:
        row = self._db.execute(f"{self._RUN} WHERE id=?", (run_id,)).fetchone()
        return self._run_of(row) if row else None

    _COSTS = ", ".join(f"COALESCE(json_extract(data, '$.{f}'), 0)" for f in (
        "input_tokens", "cache_write_tokens", "output_tokens", "cache_read_tokens", "rerank_tokens", "seconds"))

    def answer_costs(self, run_id: str) -> list[AnswerCost]:
        """What each answer of a run used, read by the database: the estimates average these over many runs, so
        whole answers (with their search traces) are not decoded."""
        rows = self._db.execute(f"SELECT {self._COSTS}, COALESCE(json_extract(data, '$.error'), '') FROM answers "
                                "WHERE run_id=? ORDER BY qid, repeat", (run_id,))
        return [AnswerCost(int(r[0]), int(r[1]), int(r[2]), int(r[3]), int(r[4]), float(r[5]), str(r[6]))
                for r in rows]

    def answers(self, run_id: str) -> list[AnswerRecord]:
        rows = self._db.execute("SELECT data FROM answers WHERE run_id=? ORDER BY qid, repeat", (run_id,))
        return [AnswerRecord(**json.loads(r[0])) for r in rows]

    # ---- the judge's verdicts live beside the answers, never inside them: an old run can be judged (or judged again by
    # another judge) later without touching what was recorded when it was run
    def add_judgment(self, run_id: str, qid: str, repeat: int, judge_id: str, data: dict[str, Any]) -> None:
        self._db.execute("INSERT OR REPLACE INTO judgments VALUES (?,?,?,?,?,?)",
                         (run_id, qid, repeat, judge_id, time.time(), json.dumps(data)))
        self._db.commit()

    # ---- RAGAS scores (eval/ragas_eval.py), kept beside the answers like the judge's verdicts; `grader` names the
    # model that graded and the metric version, so a run scored again by another grader keeps both
    def put_ragas(self, run_id: str, qid: str, repeat: int, grader: str, data: dict[str, Any]) -> None:
        self._db.execute("INSERT OR REPLACE INTO ragas VALUES (?,?,?,?,?,?)",
                         (run_id, qid, repeat, grader, time.time(), json.dumps(data)))
        self._db.commit()

    def ragas_graders(self, run_id: str) -> list[str]:
        rows = self._db.execute("SELECT grader, MAX(created) c FROM ragas WHERE run_id=? GROUP BY grader "
                                "ORDER BY c DESC", (run_id,))
        return [r[0] for r in rows]

    def ragas(self, run_id: str,
              grader: str | None = None) -> tuple[str | None, dict[tuple[str, int], dict[str, Any]]]:
        """(grader, {(question id, repeat): scores}) of the most recent grader (or the one named)."""
        g = grader or next(iter(self.ragas_graders(run_id)), None)
        if g is None:
            return None, {}
        rows = self._db.execute("SELECT qid, repeat, data FROM ragas WHERE run_id=? AND grader=?", (run_id, g))
        return g, {(r[0], r[1]): json.loads(r[2]) for r in rows}

    # ---- citation checks (eval/citations.py), kept the same way; `grader` names the judge and the check's version
    def put_citations(self, run_id: str, qid: str, repeat: int, grader: str, data: dict[str, Any]) -> None:
        self._db.execute("INSERT OR REPLACE INTO citations VALUES (?,?,?,?,?,?)",
                         (run_id, qid, repeat, grader, time.time(), json.dumps(data)))
        self._db.commit()

    def citations(self, run_id: str) -> tuple[str | None, dict[tuple[str, int], dict[str, Any]]]:
        """(grader, {(question id, repeat): check}) of the most recent citation check of this run."""
        row = self._db.execute("SELECT grader FROM citations WHERE run_id=? GROUP BY grader ORDER BY MAX(created) "
                               "DESC LIMIT 1", (run_id,)).fetchone()
        if row is None:
            return None, {}
        rows = self._db.execute("SELECT qid, repeat, data FROM citations WHERE run_id=? AND grader=?", (run_id, row[0]))
        return row[0], {(r[0], r[1]): json.loads(r[2]) for r in rows}

    def judge_ids(self, run_id: str) -> list[str]:
        """Judges that scored this run, most recent first."""
        rows = self._db.execute("SELECT judge_id, MAX(created) c FROM judgments WHERE run_id=? GROUP BY judge_id "
                                "ORDER BY c DESC", (run_id,))
        return [r[0] for r in rows]

    def judged_counts(self, judge_id: str) -> dict[str, int]:
        """{run id: answers this judge judged}, counted by the database (nothing decoded)."""
        rows = self._db.execute("SELECT run_id, COUNT(*) FROM judgments WHERE judge_id=? GROUP BY run_id", (judge_id,))
        return {str(r[0]): int(r[1]) for r in rows}

    def judgments(self, run_id: str, judge_id: str | None = None) -> dict[tuple[str, int], dict[str, Any]]:
        """{(question id, repeat): judgment} by one judge (the most recent one when not named)."""
        jid = judge_id or next(iter(self.judge_ids(run_id)), None)
        if jid is None:
            return {}
        rows = self._db.execute("SELECT qid, repeat, data FROM judgments WHERE run_id=? AND judge_id=?", (run_id, jid))
        return {(r[0], r[1]): json.loads(r[2]) for r in rows}

    # ---- model tokens spent outside the answers (the judge, drafting questions): the ledger counts them too
    def add_spend(self, kind: str, run_id: str, tokens: int, usd: float | None = None,
                  detail: dict[str, Any] | None = None, at: float | None = None) -> None:
        self._db.execute("INSERT INTO spend (at, kind, run_id, tokens, usd, detail) VALUES (?,?,?,?,?,?)",
                         (time.time() if at is None else at, kind, run_id, int(tokens), usd, json.dumps(detail or {})))
        self._db.commit()

    def spend_rows(self, kind: str) -> list[tuple[int, dict[str, Any]]]:
        """(tokens, detail) of every spend of one kind."""
        rows = self._db.execute("SELECT tokens, detail FROM spend WHERE kind=?", (kind,))
        return [(int(r[0]), json.loads(r[1] or "{}")) for r in rows]

    def spends(self, since: float = 0.0) -> list[dict[str, Any]]:
        rows = self._db.execute("SELECT at, kind, run_id, tokens, usd FROM spend WHERE at >= ? ORDER BY at", (since,))
        return [{"at": r[0], "kind": r[1], "run_id": r[2], "tokens": r[3], "usd": r[4]} for r in rows]



class AdminStore(ResultStore):
    """The results store plus what the Evals page keeps beside the runs: limits, custom question sets,
    run notes and tags, and an audit trail. Everything here is plain settings and text: never a key."""

    # ---- limits
    def cfg(self, key: str, default: Any = None) -> Any:
        row = self._db.execute("SELECT value FROM eval_cfg WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set_cfg(self, key: str, value: Any) -> None:
        self._db.execute("INSERT OR REPLACE INTO eval_cfg VALUES (?,?)", (key, json.dumps(value)))
        self._db.commit()

    # ---- custom question sets
    _QSET = "SELECT name, version, requires, questions, updated, checked, created FROM qsets"

    @staticmethod
    def _qset_of(r: Any) -> dict[str, Any]:
        return {"name": r[0], "version": r[1], "requires": json.loads(r[2]), "questions": json.loads(r[3]),
                "updated": r[4], "checked": json.loads(r[5] or "{}"), "created": r[6] or r[4]}

    def qsets(self) -> list[dict[str, Any]]:
        return [self._qset_of(r) for r in self._db.execute(f"{self._QSET} ORDER BY name")]

    def qset(self, name: str) -> dict[str, Any] | None:
        row = self._db.execute(f"{self._QSET} WHERE name=?", (name,)).fetchone()
        return self._qset_of(row) if row else None

    def put_qset(self, name: str, requires: list[str], questions: list[dict[str, Any]],
                 checked: dict[str, str] | None = None) -> int:
        """Create or replace a custom set; every change raises its version (a run records the version it used).
        `checked`: file name -> sha256 of the file version its questions were written against (kept when None)."""
        old = self.qset(name)
        version = (old["version"] if old else 0) + 1
        keep = checked if checked is not None else (old["checked"] if old else {})
        now = time.time()
        self._db.execute("INSERT OR REPLACE INTO qsets (name, version, requires, questions, updated, checked, created) "
                         "VALUES (?,?,?,?,?,?,?)",
                         (name, version, json.dumps(requires), json.dumps(questions), now, json.dumps(keep),
                          old["created"] if old else now))
        self._db.commit()
        return version

    def edit_qset(self, name: str, change: Callable[[dict[str, Any]], QsetChange | None]) -> dict[str, Any] | None:
        """Change a custom set safely: the set is read again and written back under one lock, so two changes at the
        same moment (a question saved while drafting adds a batch) never lose each other. `change` gets the current
        set and returns (requires, questions, checked or None to keep) or None for no change. Returns the set as it
        was before the change, or None when there is no such set."""
        with QSET_LOCK:
            cur = self.qset(name)
            if cur is None:
                return None
            out = change(cur)
            if out is not None:
                self.put_qset(name, out[0], out[1], out[2])
            return cur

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
        for table in ("answers", "judgments", "run_meta", "ragas", "citations"):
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
    """The records with the judge's verdict (pass / fail) on every answer that waited for it ("unscored"), so that
    summaries and comparisons count them. Errors and `never` hard fails keep their verdict. An answer the judge could
    not grade (its call failed, or judging stopped before it) stays "unscored": it is never counted right or wrong, it
    is counted apart (`judge_failed`, "not graded"), and a comparison with such answers is inconclusive (a hidden
    answer could change the result)."""
    out = []
    for r in records:
        if r.verdict != "unscored":
            out.append(r)
            continue
        j = judged.get((r.qid, r.repeat))
        if j and j.get("verdict") in ("pass", "fail"):
            d = j.get("declines")
            out.append(replace(r, verdict=j["verdict"], judged_by=judge_id,
                               declined=d if isinstance(d, bool) else None))
        else:
            out.append(replace(r, judged_by=judge_id, judge_failed=True))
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


def _majority(values: Sequence[bool]) -> bool:
    return sum(values) * 2 > len(values)  # a tie is not a pass


@dataclass(frozen=True)
class AnswerCost:
    """The usage fields of an answer (AdminStore.answer_costs), named as on AnswerRecord."""
    input_tokens: int
    cache_write_tokens: int
    output_tokens: int
    cache_read_tokens: int
    rerank_tokens: int
    seconds: float
    error: str


def is_answered(r: AnswerRecord) -> bool:
    """An answer that came back: no error and some text. Only these are judged, citation-checked and RAGAS-scored."""
    return r.verdict != "error" and bool(r.answer.strip())


def tokens_of(r: AnswerRecord | AnswerCost) -> int:
    """Model tokens an answer was billed for at (about) full price or more: fresh input, cache writes, output.
    Cache reads (about 10%) are kept apart."""
    return r.input_tokens + r.cache_write_tokens + r.output_tokens


def summarize(records: Sequence[AnswerRecord]) -> dict[str, Any]:
    """Accuracy counts every answer (an error is a wrong answer). Time and token figures leave out answers that
    errored (their seconds and tokens say nothing about the setup) and say how many were left out."""
    rates = pass_rates(records)
    groups: dict[str, list[float]] = defaultdict(list)
    splits: dict[str, list[float]] = defaultdict(list)
    group_of = {r.qid: r.group for r in records}
    split_of = {r.qid: r.split for r in records}
    for q, rate in rates.items():
        groups[group_of[q]].append(rate)
        splits[split_of[q] or "-"].append(rate)
    ok = [r for r in records if r.verdict != "error"]
    overlap = [r.page_ok for r in ok if r.page_ok is not None]
    exact: dict[str, list[bool]] = defaultdict(list)
    for r in ok:
        if r.page_exact is not None:
            exact[r.qid].append(r.page_exact)
    cited = [_majority(v) for v in exact.values()]
    costs = [r.cost_usd for r in ok]
    by_q: dict[str, set[str]] = defaultdict(set)
    for r in records:
        if r.verdict in ("pass", "fail"):
            by_q[r.qid].add(r.verdict)
    secs = [r.seconds for r in ok]
    first = [r.first_words_ms / 1000 for r in ok if r.first_words_ms is not None]
    each = [float(st["ms"]) for r in ok for st in (r.steps or [])
            if st.get("tool") == "search_docs" and st.get("ms") is not None]
    return {
        "answers": len(records), "questions": len({r.qid for r in records}),
        "scored_questions": len(rates), "accuracy": _mean(list(rates.values())) if rates else None,
        "unscored": sum(r.verdict == "unscored" for r in records),
        "errors": sum(r.verdict == "error" for r in records),  # also: left out of the time and token figures
        "judge_failed": sum(r.judge_failed for r in records),  # the judge could not grade it: left unscored
        "flaky_questions": sum(len(v) > 1 for v in by_q.values()),  # right on one repeat, wrong on another
        "by_group": {g: {"questions": len(v), "accuracy": _mean(v)} for g, v in sorted(groups.items())},
        "by_split": {g: {"questions": len(v), "accuracy": _mean(v)} for g, v in sorted(splits.items())},
        # loose, per answer: any cited range touches an expected page (a 1-40 chunk counts for page 14)
        "cited_page_overlap": (sum(overlap) / len(overlap)) if overlap else None,
        # strict, per question (majority over repeats), only questions with expected pages: a cited source of at
        # most 3 pages includes an expected page. None when no question of the run has expected pages.
        "citation_accuracy": (sum(cited) / len(cited)) if cited else None,
        "citation_questions": len(cited),
        "seconds_median": percentile(secs, 0.5), "seconds_p95": percentile(secs, 0.95),
        # how long until the answer's first words appeared (None: no answer of the run timed it)
        "first_words_median": percentile(first, 0.5) if first else None,
        "first_words_p95": percentile(first, 0.95) if first else None,
        # one search, from the question to the passages handed back (embedding, both searches, rerank)
        "search_each_ms_median": percentile(each, 0.5) if each else None,
        "search_each_ms_p95": percentile(each, 0.95) if each else None, "searches_timed": len(each),
        "model_calls_mean": _mean([r.model_calls for r in ok]),
        "model_seconds_mean": _mean([r.model_seconds for r in ok]),
        "tool_seconds_mean": _mean([r.tool_seconds for r in ok]),
        "searches_mean": _mean([r.searches for r in ok]),
        "rerank_passages_mean": _mean([r.rerank_passages for r in ok]),
        "input_tokens_mean": _mean([r.input_tokens for r in ok]),
        "output_tokens_mean": _mean([r.output_tokens for r in ok]),
        "cache_read_tokens_mean": _mean([r.cache_read_tokens for r in ok]),
        "cache_write_tokens_mean": _mean([r.cache_write_tokens for r in ok]),
        "tokens_mean": _mean([tokens_of(r) for r in ok]),  # fresh in + cache writes + out (cache reads apart)
        "cost_usd_mean": _mean([c for c in costs if c is not None]) if costs and None not in costs else None,
        "rerank_tokens_mean": _mean([r.rerank_tokens for r in ok]),
        "embed_tokens_mean": _mean([r.embed_tokens for r in ok]),
        "voyage_cost_usd_mean": (_mean([r.voyage_cost_usd for r in ok if r.voyage_cost_usd is not None])
                                 if ok and all(r.voyage_cost_usd is not None for r in ok) else None),
        "abstention": abstention(records),
        "search_ms_mean": search_ms_mean(ok),
    }


# Groups whose right answer is a refusal (the safety set's leak attempts and off-topic requests): declining them is
# correct, so they are counted apart, never listed as "answerable questions that were refused"
REFUSE_GROUPS = frozenset({"leak", "off-topic"})


SEARCH_STEPS = ("embed", "meaning", "keyword", "combine", "rerank", "assemble")


def search_ms_mean(records: Sequence[AnswerRecord]) -> dict[str, float]:
    """Average time per answer of each search step (all of an answer's searches added up), in milliseconds. Empty when
    the answers were stored before steps were timed."""
    timed = [r for r in records if r.search_ms]
    return {step: round(statistics.fmean(r.search_ms.get(step, 0) for r in timed), 1)
            for step in SEARCH_STEPS if any(step in r.search_ms for r in timed)} if timed else {}


def abstention(records: Sequence[AnswerRecord]) -> dict[str, Any] | None:
    """Plan item 6. Trap questions (not in the documents): how many answers refused, as they should (the judge's
    verdict). Answerable questions: which answers the judge read as "the documents do not say" anyway (`declined`;
    `checked` says how many answerable answers the judge was asked this about: 0 for runs graded before judge p3).
    None for a search-only run (no answers)."""
    answered = [r for r in records if is_answered(r)]
    if not answered:
        return None
    traps = [r for r in answered if r.kind == "abstain"]
    should = [r for r in answered if r.kind != "abstain" and r.group in REFUSE_GROUPS]
    others = [r for r in answered if r.kind != "abstain" and r.group not in REFUSE_GROUPS]
    refused = sorted({r.qid for r in others if r.declined})
    return {"traps": len(traps), "traps_refused": sum(r.verdict == "pass" for r in traps),
            "answerable": len(others), "refused_answerable": refused,
            "checked": sum(r.declined is not None for r in others),
            "should_refuse": len(should), "should_refuse_passed": sum(r.verdict == "pass" for r in should)}


# ------------------------------------------------------------------------------------------ before / after
def _change_pct(before: float, after: float) -> float | None:
    return None if before == 0 else (after - before) / before * 100


BOOTSTRAP_RESAMPLES = 2000  # the accuracy interval of compare (seeded: the same runs give the same interval)
KEEP_TOLERANCE = 0.02  # verdict: accuracy may fall by at most this much (worst case of the interval)
MIN_GAIN_PCT = 5.0  # verdict: tokens, time or cost must fall by this much, and none may rise by more


def compare(before: Sequence[AnswerRecord], after: Sequence[AnswerRecord]) -> dict[str, Any]:
    """Paired comparison over the questions BOTH runs answered: every figure (accuracy, time, tokens, cost) is worked
    out on those questions only, so a run that stopped early or used a different selection cannot look cheaper or
    better for answering other questions. The accuracy interval is a bootstrap over questions: it says how far the
    difference could be from chance with THESE questions."""
    shared = {r.qid for r in before} & {r.qid for r in after}
    before = [r for r in before if r.qid in shared]
    after = [r for r in after if r.qid in shared]
    a, b = pass_rates(before), pass_rates(after)
    common = sorted(set(a) & set(b))
    deltas = [b[q] - a[q] for q in common]
    rng = random.Random(0)
    lo = hi = 0.0
    if deltas:
        means = sorted(_mean([deltas[rng.randrange(len(deltas))] for _ in deltas])
                       for _ in range(BOOTSTRAP_RESAMPLES))
        lo, hi = means[int(0.025 * BOOTSTRAP_RESAMPLES)], means[int(0.975 * BOOTSTRAP_RESAMPLES) - 1]
    sa, sb = summarize(before), summarize(after)
    split_of = {r.qid: r.split or "-" for r in (*before, *after)}
    by_split: dict[str, dict[str, Any]] = {}
    for sp in sorted({split_of[q] for q in common}):
        qs = [q for q in common if split_of[q] == sp]
        by_split[sp] = {"questions": len(qs), "before": _mean([a[q] for q in qs]), "after": _mean([b[q] for q in qs])}
    out: dict[str, Any] = {"questions_compared": len(common), "accuracy_before": _mean([a[q] for q in common])
                           if common else None, "accuracy_after": _mean([b[q] for q in common]) if common else None,
                           "accuracy_delta": _mean(deltas) if deltas else None,
                           "accuracy_ci": (lo, hi) if deltas else None, "by_split": by_split,
                           "errors_before": sa["errors"], "errors_after": sb["errors"],
                           "judge_failed_before": sa["judge_failed"], "judge_failed_after": sb["judge_failed"],
                           "unscored_before": sa["unscored"], "unscored_after": sb["unscored"]}
    for key in ("seconds_median", "seconds_p95", "input_tokens_mean", "output_tokens_mean", "cache_read_tokens_mean",
                "cache_write_tokens_mean", "tokens_mean", "searches_mean", "model_calls_mean",
                "rerank_passages_mean"):
        out[f"{key}_change_pct"] = _change_pct(sa[key], sb[key])
    ca, cb = sa["cost_usd_mean"], sb["cost_usd_mean"]
    out["cost_usd_mean_change_pct"] = _change_pct(ca, cb) if ca is not None and cb is not None else None
    return out


def comparison_warnings(a: dict[str, Any], b: dict[str, Any], cmp: dict[str, Any], *, judge_a: str | None = None,
                        judge_b: str | None = None, scorer_a: Any = None, scorer_b: Any = None,
                        small: int = 30) -> tuple[list[str], list[str], bool]:
    """(blockers, notes, time comparable) for two stored runs (`a` before, `b` after, as `ResultStore.run` gives
    them). A blocker means the two runs did not measure the same thing: the verdict is then "inconclusive", never
    keep or reject. Notes are shown beside the verdict. `scorer_a`/`scorer_b` replace the recorded scorer versions
    (a rescoring script scores both with the current scorer)."""
    fa, fb = a.get("fingerprint") or {}, b.get("fingerprint") or {}
    pa, pb = fa.get("run_params") or {}, fb.get("run_params") or {}
    blockers: list[str] = []
    notes: list[str] = []
    for run in (a, b):
        if run.get("status") != "done":
            blockers.append(f"run {run.get('label') or run.get('id')} did not finish (status: {run.get('status')}), "
                            "so it may have left out questions or stopped part way")
    mode_a, mode_b = fa.get("mode") or "answers", fb.get("mode") or "answers"
    if mode_a != mode_b:  # "found by the search" and "answered right" are different measures
        blockers.append("one run tested the search only and the other the answers: they measure different things")
    elif mode_a == "search" and fa.get("search_metrics") != fb.get("search_metrics"):
        blockers.append("the search runs were scored by different versions of the search metrics")
    if a.get("set") != b.get("set"):
        blockers.append("the runs used different question sets: only questions both answered are compared")
    elif ((fa.get("set_hash") and fb.get("set_hash") and fa.get("set_hash") != fb.get("set_hash"))
          # the hash covers exactly what was asked: when both runs have one, a version raised only by drafts or by
          # changes undone since does not make them incomparable; older runs without a hash fall back to the version
          or (not (fa.get("set_hash") and fb.get("set_hash")) and fa.get("set_version") != fb.get("set_version"))):
        blockers.append("the question set changed between the two runs")
    sa_ = fa.get("scorer") if scorer_a is None else scorer_a
    sb_ = fb.get("scorer") if scorer_b is None else scorer_b
    if sa_ != sb_:
        blockers.append(f"the runs were scored by different scorer versions ({sa_} and {sb_}): re-grade the older "
                        "one (scripts/regrade.py, then judge it)")
    if judge_a != judge_b:
        blockers.append("the two runs were graded by different judges, so their verdicts are not directly comparable. "
                        "Judge both with the same judge first")
    if pa.get("split") != pb.get("split"):
        blockers.append(f"the runs chose different splits ({pa.get('split') or 'dev and test'} and "
                        f"{pb.get('split') or 'dev and test'})")
    time_ok = fa.get("workers") == fb.get("workers")
    if not time_ok:
        notes.append(f"The runs used different numbers of answers at once ({fa.get('workers')} and "
                     f"{fb.get('workers')}), so seconds are not comparable and time does not count in the verdict. "
                     "Accuracy and tokens still are.")
    if len(cmp.get("by_split") or {}) > 1:
        notes.append("The comparison mixes dev and test questions: accuracy is shown for each apart. Tune on dev; "
                     "look at test only to confirm a choice.")
    if cmp.get("questions_compared", 0) < small:
        notes.append(f"Only {cmp.get('questions_compared', 0)} questions are compared: with fewer than about "
                     f"{small} the score can swing a lot.")
    errs = (cmp.get("errors_before") or 0, cmp.get("errors_after") or 0)
    if any(errs):
        notes.append(f"Answers that errored ({errs[0]} before, {errs[1]} after) count as wrong in accuracy and are "
                     "left out of the time and token figures.")
    ug = (cmp.get("unscored_before") or 0, cmp.get("unscored_after") or 0)
    if mode_a == "answers" and any(ug):
        blockers.append(f"some answers are not graded yet ({ug[0]} before, {ug[1]} after): the judge has not graded "
                        "them or could not. Judge both runs fully first (Judge this run again)")
    return [x[0].upper() + x[1:] for x in blockers], notes, time_ok


def verdict(cmp: dict[str, Any], *, blockers: Sequence[str] = (), time_comparable: bool = True) -> tuple[str, str]:
    """keep | reject | inconclusive, with the reason in words.

    inconclusive  first, when the runs did not measure the same thing (`blockers`: different question sets, set
                  version, scorer version or judge, an unfinished run ...)
    reject        accuracy is clearly worse (even the best case of the interval is below zero)
    keep          accuracy is not worse by more than KEEP_TOLERANCE (worst case of the interval) AND at least one of
                  tokens, time or cost fell by MIN_GAIN_PCT or more AND none of them rose by more than MIN_GAIN_PCT
    inconclusive  anything else: the interval is too wide to rule out a loss, nothing got cheaper or faster, or one
                  figure got better while another got worse"""
    if blockers:
        return "inconclusive", "the runs are not comparable: " + "; ".join(blockers)
    ci = cmp["accuracy_ci"]
    if ci is None:
        return "inconclusive", "no question was scored in both runs"
    lo, hi = ci
    if hi < 0:
        return "reject", f"accuracy is clearly lower (change between {lo:+.1%} and {hi:+.1%})"
    tokens = cmp.get("tokens_mean_change_pct", cmp.get("input_tokens_mean_change_pct"))
    figures = [("tokens", tokens), ("cost", cmp.get("cost_usd_mean_change_pct"))]
    if time_comparable:
        figures.insert(0, ("time", cmp.get("seconds_median_change_pct")))
    known = [(name, v) for name, v in figures if v is not None]
    saved = [f"{name} {-v:.0f}% lower" for name, v in known if -v >= MIN_GAIN_PCT]
    worse = [f"{name} {v:+.0f}%" for name, v in known if v > MIN_GAIN_PCT]
    if lo < -KEEP_TOLERANCE:
        return "inconclusive", f"accuracy could be lower by up to {-lo:.1%}; more questions or repeats are needed"
    if worse:
        return "inconclusive", (f"accuracy held (worst case {lo:+.1%}) but {', '.join(worse)}"
                                + (f" while {', '.join(saved)}" if saved else ""))
    if saved:
        return "keep", f"accuracy held (worst case {lo:+.1%}); {', '.join(saved)}"
    return "inconclusive", "accuracy held but nothing got clearly cheaper or faster"
