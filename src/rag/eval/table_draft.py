"""Draft evaluation questions for spreadsheets (CSV, TSV, XLSX): one table, two tables joined, a document and a table
together, and questions the tables cannot answer (to-do Tb4). Runs inside `draft.draft_set`, next to the document
drafter, so both share one job, one progress bar, the same retries and the same top-up rounds.

How it works, and why:
  * THE MODEL SEES WHAT THE ASSISTANT SEES. Each table's columns, types, row count and first rows (describe_table),
    never the whole table. It writes each question with the ONE read-only SQL query that answers it.
  * THE ANSWER KEY IS COMPUTED, NOT WRITTEN. The query runs in the same read-only table engine the assistant uses
    (`tables.query_many`, credentials masked the same way), and the key is its result. A query that fails, finds
    nothing or returns more than a few values is dropped. So a key can be wrong only if the query asks something
    other than the question, which is what the check is for.
  * KINDS. "table": one table. "join": two tables that share a column, joined. "mixed": a document passage and a
    table; the query uses a number, period, category or rule the document states, quoted word for word and checked
    in code, and the question does not give that value away. "abstain": a question a reader might ask that needs a
    column or period no chosen table has.
  * CHECK (when "double-check" is on). One more call reads each question with the columns, the query and its result
    and keeps it only if the query computes exactly what the question asks (for "abstain": only if the tables truly
    cannot answer it). Dropped questions are counted by reason, never hidden.
  * HUMAN LAST. Like every draft: stored `pending`, counted only after a person approves it.
"""

from __future__ import annotations

import datetime as dt
import decimal
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from rag.eval import draft
from rag.eval.draft import (
    MAX_QUESTIONS,
    PER_CALL,
    PER_PAIR_CALL,
    Ask,
    DocDrafter,
    Options,
    Result,
    Unit,
    contains,
    largest_remainder,
    parse_json_list,
)
from rag.eval.questions import parse_question, question_dict

MAX_ROWS = 3  # a key longer than this is a list, not an answer that can be checked
MAX_COLS = 4
CARD_COLUMNS = 40  # columns shown per table
CELL_CHARS = 40
MAX_SQL_CHARS = 1500
GROUPS = {"table": "drafted-table", "join": "drafted-join", "mixed": "drafted-doc-and-table",
          "abstain": "drafted-not-in-table"}
JOIN_SHARE = {"easy": 0.1, "mixed": 0.25, "hard": 0.4}
MIXED_SHARE = 0.3
ABSTAIN_SHARE = 0.1


@dataclass(frozen=True)
class Table:
    """One table (a CSV/TSV file, or one worksheet of a workbook) as the drafter sees it."""

    file: str  # the file's name, e.g. "orders.csv"
    path: str  # where it is stored (never shown to the model)
    sheet: str | None
    name: str  # how SQL names it (`tables.table_names`)
    columns: tuple[tuple[str, str], ...]  # (name, type)
    rows: int
    sample: tuple[tuple[Any, ...], ...]
    notes: tuple[str, ...] = ()  # tables.data_notes: what a correct query must handle, measured over every row

    @property
    def label(self) -> str:
        return f"{self.file}#{self.sheet}" if self.sheet else self.file

    def card(self) -> str:
        cols = self.columns[:CARD_COLUMNS]
        more = f" (and {len(self.columns) - len(cols)} more)" if len(self.columns) > len(cols) else ""
        lines = [f"Table `{self.name}`: {self.label}, {self.rows:,} rows",
                 "Columns: " + ", ".join(f"{n} {t}" for n, t in cols) + more, "First rows:",
                 "| " + " | ".join(n for n, _ in cols) + " |"]
        for row in self.sample:
            lines.append("| " + " | ".join(_cell(v) for v in list(row)[: len(cols)]) + " |")
        if self.notes:
            lines += ["Data notes (measured over every row):", *(f"- {n}" for n in self.notes)]
        return "\n".join(lines)


RunSql = Callable[[Sequence[Table], str], dict[str, Any]]  # read-only, as the assistant's query_tables runs it


@dataclass
class TableJob:
    kind: str  # table | join | mixed | abstain
    k: int
    tables: list[Table]
    unit: Unit | None = None  # the document passage of a "mixed" job

    @property
    def text(self) -> str:
        return "\n\n".join(t.card() for t in self.tables) + (f"\n\n{self.unit.text}" if self.unit else "")


def _cell(v: Any) -> str:
    s = " ".join(str(v).split()) if v is not None else ""
    return s if len(s) <= CELL_CHARS else s[: CELL_CHARS - 1] + "…"


def fmt(v: Any) -> str:
    """A result value the way an answer would write it: thousands separators, at most 2 decimals (more for values
    under 1, which would otherwise round to 0), dates as ISO."""
    if v is None:
        return "none"
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, decimal.Decimal):
        v = float(v)
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float):
        if math.isfinite(v) and v.is_integer() and abs(v) < 1e15:
            return f"{int(v):,}"
        return f"{v:,.2f}" if abs(v) >= 1 else f"{v:.4g}"
    if isinstance(v, dt.date | dt.datetime):
        return v.isoformat()
    return " ".join(str(v).split())[:120]


def key_facts(rows: Sequence[Sequence[Any]]) -> list[list[str]]:
    """One group per distinct value of the result: its written form, and the plain digits as an alternative."""
    out: list[list[str]] = []
    for v in (v for row in rows for v in row):
        if v is None:
            continue
        shown = fmt(v)
        alts = [shown] + ([s] if (s := str(v)) != shown and len(s) <= 40 else [])
        if alts not in out:
            out.append(alts)
    return out[:8]


def answer_text(cols: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    if len(rows) == 1 and len(rows[0]) == 1:
        return fmt(rows[0][0])
    return "; ".join(", ".join(f"{c} {fmt(v)}" for c, v in zip(cols, row, strict=False)) for row in rows)[:500]


def join_pairs(tables: Sequence[Table]) -> list[tuple[Table, Table]]:
    """Pairs of tables (two files, or two sheets of one workbook) that share a column name, which a join goes
    through."""
    pairs = []
    for i, a in enumerate(tables):
        names_a = {n.lower() for n, _ in a.columns}
        for b in tables[i + 1:]:
            if names_a & {n.lower() for n, _ in b.columns}:
                pairs.append((a, b))
    return pairs


# ------------------------------------------------------------------------------------------------ prompts
_RULES = """You write test questions about spreadsheets for a question-answering system that can run SQL over them.
You see each table's SQL name, columns with types, row count, first rows and data notes: never the whole table.
The data notes are measured over every row; the first rows alone hide most of what makes a table hard.
Return a JSON array and nothing else. Each item has:
- "question": what a real person would type into a chat box, in everyday words, naming the file or its subject (not
  the SQL name unless it reads naturally), with ONE clear answer;
- "sql": ONE read-only DuckDB SELECT over the tables as named, computing that answer exactly. It returns at most 3
  rows and 4 columns: aggregate (COUNT, SUM, AVG, MIN, MAX, GROUP BY with ORDER BY and LIMIT) instead of listing.
  Text columns (VARCHAR) may hold numbers or dates as text: TRY_CAST them before computing. Break ties in ORDER BY so
  exactly one answer is right.
- The query counts every value a careful reader would count: where the notes say numbers are written with
  separators or signs, remove them before converting; read dates in every format the notes list; treat what the
  notes call missing as missing.
- Never add or average amounts in different currencies: keep to one currency, or convert with an exchange-rate
  table, and say which in the question.
- Put into the question every rule its answer depends on that a reader could choose differently: which exchange
  rate or date, whether a repeated id counts once. When repeated or conflicting rows make the answer depend on a
  choice the question would have to explain at length, ask something else.
Ask about what the rows hold: totals, counts, averages, the largest or smallest, a value for a given row or group,
a share or a difference; vary the kinds across the list. Never ask about column names, types or row order, and
never put the SQL or the answer in the question."""

_KIND = {
    "table": "Each question uses ONE table.",
    "join": "Each question needs BOTH tables, joined on a column they share (an id, a code, a month): its SQL joins "
            "them. If the two tables share nothing that makes a natural question, use one table.",
    "mixed": "You also get a passage from a document. Each question needs BOTH: a number, period, category or rule "
             "the passage states, used as a condition or input of the SQL (a threshold, a date range, a rate, a "
             "group), and the table's rows. The question refers to that value the way a reader would (\"the limit "
             "in the policy\") and does NOT state it: the reader must look it up. Add \"evidence\": the passage's "
             "words that state the value, copied EXACTLY (short). If the passage and the table share nothing that "
             "makes a natural question, write a question about the table only and leave out \"evidence\".",
    "abstain": "Write questions a reader of these tables might ask that they CANNOT answer: a needed column, measure "
               "or period is not in any of them (for example profit when there is no cost column, or a year the "
               "dates do not cover). Plausible and on the tables' subject. Each item has \"question\" and "
               "\"missing\" (what is not in the tables), no \"sql\".",
}

_LEVEL = {  # what difficulty means for a table (the document drafter's wording is about reading text)
    "easy": "Difficulty: easy. One number over the whole table or one obvious group: a count, total, average, "
            "smallest or largest.",
    "mixed": "Difficulty: mixed. Some one-number questions, some with a condition or grouping (a year, a category, "
             "a status) or the top one by a measure.",
    "hard": "Difficulty: hard. Questions that need careful work: several conditions together, a ranking, a share or "
            "a difference between two groups, a period over dates stored as text, or values that need cleaning "
            "(blanks, numbers written as text). Never a question answered by reading one cell.",
}

_SECOND = """You answer test questions about spreadsheets with SQL, to check them before they are used. You get the
tables (SQL name, columns, row count, first rows and data notes measured over every row), for some questions a document
passage, then numbered questions.
For each question write ONE read-only DuckDB SELECT over the tables as named that computes exactly what it asks:
every condition it states and none it does not, counting every value a careful reader would count (the data notes say
which values need cleaning or are missing), using the passage's value when the question needs it. Return just the
answer: at most 3 rows and 4 columns, ties broken in ORDER BY. When these tables cannot answer a question, say so.
When a question can reasonably be read in more than one way and the readings give different answers (whether repeated
rows count once, which date, country or amount column it means, whether amounts are converted to one currency), do not
choose: say so with the two readings.
Return a JSON array and nothing else: [{"n": 1, "sql": "SELECT ..."}, {"n": 2, "cannot": "what is missing"},
{"n": 3, "unclear": "reading one / reading two"}, ...]"""


def _decimals(x: float) -> int:
    text = f"{x:.10f}".rstrip("0")
    return len(text.split(".")[1]) if "." in text else 0


def _number(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int | float):
        return float(v)
    try:
        return float(str(v).replace(",", "").strip())
    except ValueError:
        return None


def same_value(a: Any, b: Any) -> bool:
    """Two cells are the same answer: numbers equal up to the rounding of the less precise one (705.55 and 705.5523),
    text equal ignoring case and spaces."""
    x, y = _number(a), _number(b)
    if x is not None and y is not None:
        return bool(abs(x - y) <= 0.5 * 10 ** -min(_decimals(x), _decimals(y)) + 1e-9 * max(abs(x), abs(y)))
    return " ".join(str(a).split()).casefold() == " ".join(str(b).split()).casefold()


def same_result(key: Sequence[Sequence[Any]], other: Sequence[Sequence[Any]]) -> bool:
    """A second query got the same answer as the key: its first rows, in order, hold every value of the key's rows
    (column names, column order and extra columns do not matter)."""
    if len(other) < len(key):
        return False
    return all(all(any(same_value(k, o) for o in orow) for k in krow if k is not None)
               for krow, orow in zip(key, other, strict=False))


# ------------------------------------------------------------------------------------------------ the drafter
@dataclass
class TableDrafter:
    tables: list[Table]
    run_sql: RunSql
    units: Sequence[Unit] = ()  # document passages, for "mixed" questions

    def plan(self, opts: Options) -> tuple[list[TableJob], list[str]]:
        """Who writes how many questions of which kind from which tables. Every table gets its share."""
        notes: list[str] = []
        n = max(0, min(opts.n, MAX_QUESTIONS))
        if not self.tables or n == 0:
            return [], notes
        answered = bool({"facts", "judge"} & set(opts.kinds)) or "abstain" not in opts.kinds
        if "judge" in opts.kinds and "facts" not in opts.kinds:
            notes.append("Questions on tables are exact facts (their answer is computed): explanations are written "
                         "from documents only.")
        pairs = join_pairs(self.tables)
        if len(self.tables) > 1 and not pairs:
            notes.append("The chosen tables share no column, so no question joins them.")
        weights: dict[str, float] = {}
        if answered:
            weights["table"] = 1.0 - (JOIN_SHARE.get(opts.complexity, 0.25) if pairs else 0) - \
                (MIXED_SHARE if self.units else 0)
            if pairs:
                weights["join"] = JOIN_SHARE.get(opts.complexity, 0.25)
            if self.units:
                weights["mixed"] = MIXED_SHARE
        if "abstain" in opts.kinds:
            weights["abstain"] = ABSTAIN_SHARE if answered else 1.0
        jobs: list[TableJob] = []
        seed = opts.seed
        for kind, count in zip(weights, largest_remainder(n, list(weights.values())), strict=True):
            if kind == "abstain":  # every table at once: a question one table cannot answer, another may
                jobs += [TableJob(kind, k, list(self.tables)) for k in _chunks(count, PER_CALL)]
            elif kind == "join":
                for i, k in enumerate(_chunks(count, PER_PAIR_CALL)):
                    jobs.append(TableJob(kind, k, list(pairs[(seed + i) % len(pairs)])))
            else:  # table, mixed: shared evenly over the tables, starting from a different one each draft
                order = self.tables[seed % len(self.tables):] + self.tables[: seed % len(self.tables)]
                cap = PER_PAIR_CALL if kind == "mixed" else PER_CALL
                i = 0
                for table, share in zip(order, largest_remainder(count, [1.0] * len(order)), strict=True):
                    for k in _chunks(share, cap):
                        unit = self.units[(seed * 7 + i * 5) % len(self.units)] if kind == "mixed" else None
                        jobs.append(TableJob(kind, k, [table], unit))
                        i += 1
        return jobs, notes

    def calls(self, job: TableJob, check: bool) -> int:
        return 2 if check else 1  # write; answer again with a second query written separately

    def process(self, ask: Ask, job: TableJob, opts: Options, taken: Sequence[str],
                step: Callable[[], None]) -> Result:
        out = Result(asked=job.k)
        items: list[dict[str, Any]] | None = None
        for _attempt in range(2):  # an unreadable reply is usually a one-off
            try:
                items = [i for i in parse_json_list(ask(self._system(job, opts), self._user(job, taken)))
                         if isinstance(i, dict)]
                break
            except ValueError:
                continue
        if items is None:
            out.dropped["the model's reply could not be read"] += job.k
            for _ in range(self.calls(job, opts.check)):
                step()
            return out
        step()
        kept: list[dict[str, Any]] = []
        for it in items[: job.k + 2]:
            why = self._keep(it, job)
            if why:
                out.dropped[why] += 1
            else:
                kept.append(it)
        kept = kept[: job.k]
        if opts.check and kept:
            seconds = self._second(ask, job, kept)
            step()
            if seconds is None:
                out.notes.append("The second query could not be read for one batch: those questions are kept "
                                 "unchecked.")
                for it in kept:
                    it["_checked"] = False
            else:
                good = []
                for n, it in enumerate(kept, 1):
                    why = self._agrees(job, it, seconds.get(n))
                    if why:
                        out.dropped[why] += 1
                    else:
                        good.append(it)
                kept = good
        elif opts.check:
            step()
        out.drafted += [{"raw": it, "kind": it.get("_kind", job.kind), "job": job} for it in kept]
        return out

    def _keep(self, it: dict[str, Any], job: TableJob) -> str:
        """Why a draft is left out, or "" (and then its computed result is added to it)."""
        if len(str(it.get("question", "")).strip()) < 12:
            return "unusable"
        if job.kind == "abstain":
            return "" if str(it.get("missing", "")).strip() else "unusable"
        sql = str(it.get("sql", "")).strip()
        if not sql or len(sql) > MAX_SQL_CHARS:
            return "unusable"
        if job.kind == "mixed":
            quotes = draft._quotes(it)
            if not quotes:  # the passage and the table had nothing natural in common: a question on the table
                it["_kind"] = "table"
            elif not job.unit or not all(contains(job.unit.text, q) for q in quotes):
                return "not found word for word in the text"
        try:
            res = self.run_sql(job.tables, sql)
        except Exception:
            return "the query did not run"
        rows = [list(r) for r in res.get("rows") or []]
        cols = [str(c.get("name") if isinstance(c, dict) else c) for c in res.get("columns") or []]
        if not rows or all(v is None for r in rows for v in r):
            return "the query found nothing"
        if len(rows) > MAX_ROWS or len(cols) > MAX_COLS or res.get("truncated"):
            return "the answer has too many values to check"
        it.update(_sql=sql, _rows=rows, _cols=cols)
        if job.kind == "join":  # a join question whose query reads one table is a one-table question on that table
            used = [t for t in job.tables if re.search(rf"(?<!\w){re.escape(t.name)}(?!\w)", sql, re.IGNORECASE)]
            if len(used) == 1:
                it.update(_kind="table", _tables=used)
        return ""

    def _system(self, job: TableJob, opts: Options) -> str:
        parts = [_RULES, _KIND[job.kind], _LEVEL.get(opts.complexity, _LEVEL["mixed"])]
        extra = " ".join(opts.instructions.split())[:1000]
        if extra:
            parts.append("The person who owns these tests added instructions. Follow them unless they would break "
                         f"the rules above:\n{extra}")
        return "\n\n".join(parts)

    def _user(self, job: TableJob, taken: Sequence[str]) -> str:
        avoid = ("\n\nAlready written (do not repeat or rephrase):\n" + "\n".join(f"- {t[:140]}" for t in taken[-12:])
                 if taken else "")
        doc = f"\n\nDocument passage ({job.unit.file}, {job.unit.label}):\n\n{job.unit.text}" if job.unit else ""
        return (f"Write {job.k} questions.{avoid}\n\nTables:\n\n" + "\n\n".join(t.card() for t in job.tables) + doc)

    def _second(self, ask: Ask, job: TableJob, kept: Sequence[dict[str, Any]]) -> dict[int, dict[str, Any]] | None:
        """Self-consistency, as text-to-SQL test sets are checked: the questions alone (never the first query) go to a
        second call that writes its own query for each; `_agrees` then runs it and compares the results."""
        doc = f"\n\nDocument passage ({job.unit.file}, {job.unit.label}):\n\n{job.unit.text}" if job.unit else ""
        listed = "\n".join(f"{n}. {' '.join(str(it['question']).split())}" for n, it in enumerate(kept, 1))
        cards = "\n\n".join(t.card() for t in job.tables)
        try:
            got = {int(a["n"]): a for a in parse_json_list(ask(_SECOND, f"Tables:\n\n{cards}{doc}\n\nQuestions:\n\n"
                                                                         + listed))
                   if isinstance(a, dict) and "n" in a}
        except (ValueError, TypeError):
            return None
        return got or None

    def _agrees(self, job: TableJob, it: dict[str, Any], second: dict[str, Any] | None) -> str:
        """Why the second query does not confirm a draft, or "" when it does."""
        if second is None:  # the check reply was cut short and left this one out: unchecked is not confirmed
            return "the second query's reply left it out"
        sql = str((second or {}).get("sql", "")).strip()
        if str((second or {}).get("unclear", "")).strip():  # one right answer only: a reader could not know which
            return draft.UNCLEAR
        if job.kind == "abstain":
            return "the tables can answer it" if sql else ""
        if not sql:
            return "a second query found the tables cannot answer it"
        try:
            rows = [list(r) for r in self.run_sql(job.tables, sql).get("rows") or []]
        except Exception:
            return "the second query did not run"
        if not same_result(it["_rows"], rows):
            return "a second query, written separately, got a different answer (the question is unclear or a query " \
                   "is wrong)"
        return ""

    def finalize(self, raw: dict[str, Any], kind: str, job: TableJob, qid: str,
                 opts: Options) -> dict[str, Any] | None:
        used: list[Table] = raw.get("_tables") or list(job.tables)
        files = list(dict.fromkeys(t.file for t in used))
        if kind == "mixed" and job.unit:  # (a "mixed" job's question on the table alone arrives as kind "table")
            files = [job.unit.file, *files]
        labels = ", ".join(t.label for t in used) + (f" + {job.unit.file} ({job.unit.label})"
                                                         if kind == "mixed" and job.unit else "")
        base: dict[str, Any] = {"id": qid, "group": GROUPS[kind], "question": str(raw["question"]).strip()[:500],
                                "source": " | ".join(files)[:240], "pages": [], "status": "pending"}
        if kind == "abstain":
            base |= {"kind": "abstain", "expected": ("The tables cannot answer this: "
                                                     + str(raw.get("missing", "")).strip())[:500],
                     "notes": f"Drafted from: {labels} ({opts.complexity}"
                              + f", {draft.checked_note(raw, opts, 'checked')})"}
        else:
            base |= {"kind": "facts", "expected": answer_text(raw["_cols"], raw["_rows"]),
                     "must_include": key_facts(raw["_rows"]),
                     "notes": (f"Drafted from: {labels} ({opts.complexity}; the answer was computed by running "
                               + f"this query, {draft.checked_note(raw, opts, 'checked')}"
                               + f"): {raw['_sql']}")[:2000]}
            if kind == "mixed":
                base["evidence"] = draft._quotes(raw)
        try:
            return {**question_dict(parse_question(base)), "status": "pending"}
        except (ValueError, TypeError, KeyError):
            return None


def _chunks(count: int, cap: int) -> list[int]:
    return [min(cap, count - i) for i in range(0, max(0, count), cap)]


@dataclass
class FilesDrafter:
    """Documents and tables chosen together: the questions are shared out by number of files, the table drafter's
    "mixed" questions need a document and a table at once. Either part may be missing."""

    docs: DocDrafter | None
    tables: TableDrafter | None

    def _part(self, job: Any) -> Any:
        return self.tables if isinstance(job, TableJob) else self.docs

    def plan(self, opts: Options) -> tuple[list[Any], list[str]]:
        if self.tables is None or self.docs is None:
            only = self.tables or self.docs
            return only.plan(opts) if only else ([], [])
        n = max(0, min(opts.n, MAX_QUESTIONS))
        doc_files = len({u.file for u in self.docs.units})
        table_files = len({t.file for t in self.tables.tables})
        n_tab = min(n, max(1, round(n * table_files / (doc_files + table_files))))
        if n - n_tab == 0 and n > 1:
            n_tab -= 1
        doc_jobs, doc_notes = self.docs.plan(replace(opts, n=n - n_tab))
        n_tab = n - sum(j.k for j in doc_jobs)  # what the documents' text cannot support goes to the tables
        tab_jobs, tab_notes = self.tables.plan(replace(opts, n=n_tab))
        if tab_jobs:  # the tables took what the text could not support: "so N are drafted" would be wrong here
            doc_notes = [x for x in doc_notes if not x.startswith(draft.SHORT_TEXT)]
        return [*doc_jobs, *tab_jobs], [*doc_notes, *tab_notes]

    def calls(self, job: Any, check: bool) -> int:
        return int(self._part(job).calls(job, check))

    def process(self, ask: Ask, job: Any, opts: Options, taken: Sequence[str], step: Callable[[], None]) -> Result:
        res: Result = self._part(job).process(ask, job, opts, taken, step)
        return res

    def finalize(self, raw: dict[str, Any], kind: str, job: Any, qid: str, opts: Options) -> dict[str, Any] | None:
        out: dict[str, Any] | None = self._part(job).finalize(raw, kind, job, qid, opts)
        return out


def drafter_for(units: Sequence[Unit], tables: Sequence[Table], run_sql: RunSql, opts: Options) -> FilesDrafter:
    docs = DocDrafter.of(units, opts) if units else None
    tabs = TableDrafter(list(tables), run_sql, units) if tables else None
    return FilesDrafter(docs, tabs)


def estimate(jobs: Sequence[Any], check: bool) -> dict[str, Any]:
    """The document drafter's estimate for its jobs plus this drafter's for the table jobs."""
    doc = draft.estimate([j for j in jobs if not isinstance(j, TableJob)], check)
    tab = [j for j in jobs if isinstance(j, TableJob)]
    calls = doc["calls"] + len(tab) * (2 if check else 1)
    tokens = float(doc["tokens"]["mid"])
    for j in tab:
        text = len(j.text) / 4
        tokens += text + 1300 + j.k * 450  # write: the tables, the instructions, the questions and their queries
        if check:
            tokens += text + 400 + j.k * 300  # check the queries
    mid = int(tokens)
    return {"calls": calls, "tokens": {"low": int(mid * 0.7), "mid": mid, "high": int(mid * 1.6)},
            "minutes": {"low": round(calls * 12 / 3 / 60, 1), "high": round(calls * 40 / 3 / 60, 1)}}
