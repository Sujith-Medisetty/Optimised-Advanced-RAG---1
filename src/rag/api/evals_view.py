"""What the Evals page reads and the small actions it offers (administrators only).

Starting runs (which spends the owner's saved keys) is `rag.eval.jobs`; this module only reads the stored results of
`data/eval/results.sqlite` and the page's own settings kept beside them, and shapes them for the page. Every answer
is graded by the most recent judge that graded the run (eval/judge.py), and that judge is named next to every number
it produced."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rag.config import Settings
from rag.eval import agent_metrics, citations, qsets, ragas_eval, retrieval, targets
from rag.eval.jobs import DEFAULT_LIMITS, LIMIT_LABELS, limits, spend_of
from rag.eval.judge import criteria
from rag.eval.questions import EvalQuestion, question_dict
from rag.eval.results import (
    AdminStore,
    AnswerRecord,
    apply_judgments,
    compare,
    comparison_warnings,
    pass_rates,
    summarize,
    verdict,
)
from rag.eval.results import store_path as store_path  # also imported from here by the server and scripts
from rag.eval.trace import (
    MIN_QUOTE,
    DocView,
    closest_passage,
    lost_at,
    matching_docs,
    missing_quotes,
    scorecard,
)


def open_store(data_dir: Path) -> AdminStore:
    """The results store (made empty if nothing has run yet): the Evals page keeps its own settings in it too."""
    return AdminStore(store_path(data_dir))


def ready_files(data_dir: Path) -> set[str]:
    """Lower-case names of the uploaded files that are ready to be searched (read-only: never touches the keys)."""
    db = Path(data_dir) / "app.db"
    if not db.exists():
        return set()
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return {str(r[0]).lower() for r in con.execute("SELECT filename FROM uploads WHERE status = 'ready'")}
    except sqlite3.Error:
        return set()
    finally:
        con.close()


# ------------------------------------------------------------------------------------------------ judges
def judge_status(store: AdminStore, judge_id: str | None) -> dict[str, Any] | None:
    """Who judged, and whether it is the model that wrote the answers (it may favour its own)."""
    if not judge_id:
        return None
    models: set[str] = set()
    judged = 0
    for run in store.runs():
        n = len(store.judgments(run["id"], judge_id))
        if n:
            judged += n
            models.add(str(run["fingerprint"].get("model", "")))
    model, _, effort = judge_id.split("|")[0].partition("@")  # "model@effort" (older ids: just "model")
    return {"id": judge_id, "model": model, "effort": effort, "same_as_answerer": model in models,
            "answers_judged": judged}


def judge_model_of(judge_id: str | None) -> str:
    return (judge_id or "").split("|")[0].partition("@")[0]


def independence(run: dict[str, Any], judge_id: str | None) -> str | None:
    """A warning when the judge is the same model that wrote the run's answers: its verdicts are not independent."""
    model = judge_model_of(judge_id)
    if model and model == str(run["fingerprint"].get("model", "")):
        return (f"The judge ({model}) is the same model that wrote these answers: its verdicts are not independent "
                "(a model tends to favour its own answers).")
    return None


def scored(store: AdminStore, run_id: str, judge: str | None = None) -> tuple[list[AnswerRecord], str | None]:
    """The run's answers with the judge's verdicts applied (an answer the judge could not score counts as wrong)."""
    records = store.answers(run_id)
    jid = judge or next(iter(store.judge_ids(run_id)), None)
    return (apply_judgments(records, store.judgments(run_id, jid), jid), jid) if jid else (records, None)


def questions_of(store: AdminStore, set_name: str) -> dict[str, EvalQuestion]:
    return qsets.questions_by_id(store, set_name)


def required_of(store: AdminStore, set_name: str) -> list[str]:
    """The files a question set needs (none when the set was deleted since the run)."""
    try:
        return qsets.load(store, set_name)[1]
    except ValueError:
        return []


# ------------------------------------------------------------------------------------------------ runs
SUMMARY_KEYS = ("answers", "questions", "scored_questions", "accuracy", "unscored", "errors", "judge_failed",
                "by_split", "cited_page_overlap", "citation_accuracy", "citation_questions", "seconds_median",
                "seconds_p95", "model_seconds_mean", "tool_seconds_mean", "input_tokens_mean", "output_tokens_mean",
                "cache_read_tokens_mean", "cache_write_tokens_mean", "tokens_mean", "searches_mean", "model_calls_mean",
                "cost_usd_mean",
                "voyage_cost_usd_mean", "rerank_tokens_mean", "rerank_passages_mean", "flaky_questions")


def _params(run: dict[str, Any]) -> dict[str, Any]:
    fp = run["fingerprint"]
    rp = fp.get("run_params") or {}
    return {"model": fp.get("model"), "prompt": fp.get("prompt"), "reranker": fp.get("reranker"),
            "rerank_candidates": fp.get("rerank_candidates"), "skip_seen": fp.get("skip_seen"),
            "first_search": fp.get("first_search"), "thinking_effort": fp.get("thinking_effort", "default"),
            "workers": fp.get("workers"), "commit": fp.get("commit"), "set_version": fp.get("set_version"),
            "split": rp.get("split"), "setup": rp.get("setup", ""), "overrides": rp.get("overrides", {}),
            "files": rp.get("files", 0), "groups": rp.get("groups", []), "repeats": run["repeats"],
            # answers: the assistant answered; search: one search per question, no model (search-only test)
            "mode": fp.get("mode") or rp.get("mode") or "answers", "top_k": fp.get("top_k"),
            "index": fp.get("index")}  # which index the run measured (agent_eval.index_state); None before 2026-12-14


def list_runs(store: AdminStore, include_archived: bool = False) -> list[dict[str, Any]]:
    out = []
    for run in store.runs():
        meta = store.meta(run["id"])
        if meta["archived"] and not include_archived:
            continue
        records, jid = scored(store, run["id"])
        s = summarize(records)
        found = retrieval.summarize(records)
        out.append({"id": run["id"], "created": run["created"], "label": run["label"], "set": run["set"],
                    "repeats": run["repeats"], "status": run["status"], "note": run["note"], "judge": jid,
                    "tags": meta["tags"], "archived": meta["archived"], "params": _params(run),
                    "spend": spend_of(records), "summary": {k: s[k] for k in SUMMARY_KEYS},
                    # search-only runs: the headline search numbers (what the assistant gets)
                    "search": {k: found["lists"]["returned"].get(k) for k in ("hit@1", "hit@5", "mrr")}
                    if found and found["lists"]["returned"].get("n") else None})
    return out


PIN = "scorecard"  # a run with this tag is the one its set shows on the scorecard
NOT_PIPELINE = {"thinking_effort"}  # a model setting of the person who ran the test, not how the app works


def as_live(params: dict[str, Any], live: Settings) -> bool:
    """True when a run used the app as it works now: every setting it changed for the test is today's value. A
    setting that no longer exists counts only when it was off (the feature it turned on was removed)."""
    from rag.api.prompts import CURRENT

    for key, value in (params.get("overrides") or {}).items():
        if key in NOT_PIPELINE:
            continue
        if key == "prompt_version":
            now: Any = CURRENT["answer"]
        elif key in type(live).model_fields:
            now = getattr(live, key)
        else:
            now = False
        if value != now:
            return False
    return True


IndexNow = Callable[[list[str]], str]  # the index state of these files today (agent_eval.index_state)


Checked = dict[tuple[str, int], dict[str, Any]]


def document_checks(store: AdminStore, run_id: str) -> tuple[tuple[str | None, Checked], tuple[str | None, Checked]]:
    """A run's stored RAGAS scores and citation checks, (grader, by answer) each, without its table questions'
    (qsets.table_question_ids): those are checked against their computed answer, and results stored before
    2026-12-14, when a refusal to a table question was still citation-checked, are not shown or counted anywhere."""
    run = store.run(run_id)
    tables = qsets.table_question_ids(store, run["set"]) if run else set()

    def keep(found: tuple[str | None, Checked]) -> tuple[str | None, Checked]:
        grader, rows = found
        kept = {k: v for k, v in rows.items() if k[0] not in tables}
        return (grader if kept else None), kept

    return keep(store.ragas(run_id)), keep(store.citations(run_id))


def score_row(store: AdminStore, row: dict[str, Any], index_now: IndexNow | None = None) -> dict[str, Any]:
    """One run's line on the scorecard (`row` from list_runs): its search numbers for a search-only run, else its
    answer numbers. The regression check (eval/gate.py) compares two of these. `index_changed`: its files were read
    again, cut differently or embedded with another model since the run (None: not recorded, runs before 2026-12-14)."""
    idx = row["params"].get("index")
    changed = (idx["state"] != index_now(idx["docs"])) if idx and index_now else None
    base = {"set": row["set"], "run": row["id"], "label": row["label"], "created": row["created"],
            "model": row["params"].get("model"), "prompt": row["params"].get("prompt"), "judge": row["judge"],
            "pinned": PIN in row["tags"], "index_changed": changed}
    if row["search"]:
        return {**base, "kind": "search", **row["search"]}
    s = row["summary"]
    (_, scored), (_, cites) = document_checks(store, row["id"])
    c = citations.summarize(cites) if cites else None
    faithful = ((ragas_eval.summarize(scored) or {}).get("metrics", {}).get("faithfulness") or {}).get("mean")
    qids = {r.qid for r in store.answers(row["id"])}
    priced = [v for v in (s.get("cost_usd_mean"), s.get("voyage_cost_usd_mean")) if v is not None]
    out = {**base, "kind": "answers", "questions": s["questions"], "graded": s["scored_questions"],
           "accuracy": s["accuracy"], "not_graded": s["unscored"], "errors": s["errors"],
           "seconds_median": s["seconds_median"], "seconds_p95": s.get("seconds_p95"),
           "cost_per_answer": round(sum(priced), 5) if priced else None,
           "citation_precision": c["precision"] if c else None, "citation_recall": c["recall"] if c else None,
           "faithfulness": faithful,
           "tables_only": bool(qids) and qids <= qsets.table_question_ids(store, row["set"])}
    return {**out, "targets": targets.check(out)}


def latest_scores(store: AdminStore, live: Settings, exclude: frozenset[str] = frozenset(),
                  index_now: IndexNow | None = None) -> dict[str, Any]:
    """The scorecard: for each question set, the answer run and the search-only run to show (archived runs left out):
    the newest one tagged `scorecard`, else the newest finished run made with the app as it works now (experiments
    that changed a setting are skipped). With the numbers asked about first and the run each comes from. `exclude`:
    runs left out (the regression check's own new runs, so they are never their own baseline)."""
    picked: dict[tuple[str, str], dict[str, Any]] = {}
    rows = [r for r in list_runs(store) if r["status"] == "done" and r["id"] not in exclude]  # newest first
    pinned = [r for r in rows if PIN in r["tags"]]
    for row in pinned + [r for r in rows if PIN not in r["tags"] and as_live(r["params"], live)]:
        key = (row["set"], "search" if row["search"] else "answers")
        if key not in picked:
            picked[key] = score_row(store, row, index_now)
    card = {kind: [picked[k] for k in sorted(picked) if k[1] == want]
            for kind, want in (("answers", "answers"), ("search", "search"))}
    return {**card, "release": targets.release(card["answers"])}


def _shown(c: dict[str, Any]) -> str:
    """A target check's value as people read it."""
    v = c["value"]
    if v is None:
        return "not measured"
    if c["key"] == "seconds_p95":
        return f"{v:.1f} s"
    return f"{v:.2f}" if c["key"] == "faithfulness" else f"{v * 100:.0f}%"


def scores_markdown(card: dict[str, Any]) -> str:
    """The scorecard as a page to share."""
    def pct(v: Any) -> str:
        return "–" if v is None else f"{v * 100:.0f}%"

    def day(t: float) -> str:
        return time.strftime("%Y-%m-%d", time.localtime(t))

    lines = [f"# Scorecard ({time.strftime('%Y-%m-%d')})", "", "## Answers", "",
             "| Question set | Right | Citations correct | Statements cited | Median time | Cost per answer "
             "| Model · instructions | Run (date) |", "|---|---|---|---|---|---|---|---|"]
    for a in card["answers"]:
        right = f"{pct(a['accuracy'])} of {a['graded']}" + (f" ({a['not_graded']} not graded)" if a["not_graded"]
                                                            else "")
        cost = "–" if a["cost_per_answer"] is None else f"${a['cost_per_answer']:.4f}"
        lines.append(f"| {a['set']} | {right} | {pct(a['citation_precision'])} | {pct(a['citation_recall'])} "
                     f"| {a['seconds_median']:.1f} s | {cost} | {a['model']} · {a['prompt']} "
                     f"| {a['label']} ({day(a['created'])}) |")
    lines += ["", "## Search (the right passage among what the assistant is given)", "",
              "| Question set | First result right | In the top 5 | MRR | Run (date) |", "|---|---|---|---|---|"]
    for x in card["search"]:
        mrr = "–" if x.get("mrr") is None else f"{x['mrr']:.2f}"
        lines.append(f"| {x['set']} | {pct(x.get('hit@1'))} | {pct(x.get('hit@5'))} | {mrr} "
                     f"| {x['label']} ({day(x['created'])}) |")
    stale = [r["set"] for k in ("answers", "search") for r in card[k] if r.get("index_changed")]
    if stale:
        lines += ["", f"**Made on an older index:** {', '.join(sorted(set(stale)))}. Their files were read again, cut "
                  "differently or embedded with another model since: run the regression check to measure the change."]
    rel = card.get("release")
    if rel:
        verdict = "ready" if rel["ready"] else "not ready"
        lines += ["", f"## Release targets (set {rel['set_on']}): {verdict}", "",
                  f"{rel['passed']} of {rel['sets']} question sets meet every target"
                  + (f"; {rel['failed']} miss one" if rel["failed"] else "")
                  + (f"; {rel['not_measured']} not fully measured" if rel["not_measured"] else "") + ".", "",
                  "| Question set | Result | Below target or not measured |", "|---|---|---|"]
        for a in card["answers"]:
            t = a.get("targets") or {}
            short = [f"{c['label']}: {_shown(c)} (target {c['target']})" for c in t.get("checks", [])
                     if c["ok"] is not True]
            lines.append(f"| {a['set']} | {t.get('result', '–')} | {'; '.join(short) or '–'} |")
    lines += ["", "Also proven on every code change, without a model: the permission matrix (nobody reaches another "
              "person's private files), the failure drills, backup and restore, and the dependency scan."]
    return "\n".join(lines) + "\n"


def _answer_json(r: AnswerRecord, j: dict[str, Any] | None, q: EvalQuestion | None) -> dict[str, Any]:
    return {"qid": r.qid, "group": r.group, "kind": r.kind, "repeat": r.repeat, "split": r.split,
            "question": r.question, "answer": r.answer, "verdict": r.verdict, "judged_by": r.judged_by,
            "missing": r.missing, "forbidden": r.forbidden, "page_ok": r.page_ok, "seconds": round(r.seconds, 1),
            "model_calls": r.model_calls, "searches": r.searches, "input_tokens": r.input_tokens,
            "output_tokens": r.output_tokens, "cache_read_tokens": r.cache_read_tokens,
            "cache_write_tokens": r.cache_write_tokens, "cost_usd": r.cost_usd, "page_exact": r.page_exact,
            "judge_failed": r.judge_failed,
            "lost_at": lost_at(r.trace["stages"], r.verdict, r.page_ok) if r.trace and "stages" in r.trace else None,
            "pieces": (r.trace or {}).get("pieces"),
            # the whole path, with the verdict as it is now (a judge may have scored the answer since)
            "path": ({"method": r.trace.get("method"), "note": r.trace.get("note", ""),
                      "matches": r.trace.get("matches", []), "closest": r.trace.get("closest", []),
                      "stages": {**r.trace.get("stages", {}), "correct": r.verdict == "pass"
                                 if r.verdict in ("pass", "fail") else None}} if r.trace else None),
            "rerank_tokens": r.rerank_tokens, "error": r.error, "search_ms": r.search_ms,
            # a failed step's error and a long step's whole input (its SQL), since 2026-12-14
            "steps": [{"tool": x["tool"], "args": x["args"], "ok": x["ok"],
                       **{k: x[k] for k in ("input", "error") if x.get(k)}} for x in r.steps] if r.steps else None,
            # search-only runs: the first right rank in each list, and how the right passages were placed
            "search": ({"ranks": {k: v["first"] for k, v in r.search["ranks"].items()},
                        "pieces": {k: v["pieces"] for k, v in r.search["ranks"].items()},
                        "method": r.search.get("method"), "labels": r.search.get("labels", []),
                        "best_score": r.search.get("best_score"), "note": r.search.get("note", ""),
                        "warning": r.search.get("warning", "")}
                       if r.search and r.search.get("ranks") else
                       {"best_score": r.search.get("best_score"), "note": r.search.get("note", ""),
                        "abstain": bool(r.search.get("abstain"))} if r.search else None),
            "sources": [{"n": s.get("n"), "section": s.get("section"), "path": s.get("path"),
                         "snippet": str(s.get("snippet", ""))[:200]} for s in r.sources[:12]],
            # the free number check (api/evidence.py): sentences with a number found in none of their cited passages
            "numbers_not_found": list({q["for"]: q["numbers_not_found"] for s in r.sources
                                       for q in s.get("quotes", []) if q.get("numbers_not_found")}.items()),
            # what the judge checks, in the order of its `covered` and `mistakes` lists (eval/judge.py, `criteria`)
            "expected": q.expected if q else "", "rubric": list(criteria(q).points) if q else [],
            "mistake_list": list(criteria(q).mistakes) if q else [], "declined": r.declined,
            "judgment": ({"verdict": j.get("verdict"), "covered": j.get("covered", []),
                          "mistakes": j.get("mistakes", []), "unsupported": j.get("unsupported", []),
                          "reason": j.get("reason", ""), "agreement": j.get("agreement"),
                          "error": j.get("error", "")} if j else None)}


def run_detail(store: AdminStore, run_id: str, judge: str | None = None) -> dict[str, Any] | None:
    run = store.run(run_id)
    if run is None:
        return None
    records, jid = scored(store, run_id, judge)
    judged = store.judgments(run_id, jid) if jid else {}
    qs = questions_of(store, run["set"])
    meta = store.meta(run_id)
    (grader, rg), (cgrader, cites) = document_checks(store, run_id)
    tables = qsets.table_question_ids(store, run["set"])
    return {"run": {**run, "tags": meta["tags"], "archived": meta["archived"], "params": _params(run)},
            "ragas": ragas_view(grader, rg, store.ragas_graders(run_id)),
            "citations": {"grader": cgrader, "summary": citations.summarize(cites) if cites else None},
            "judge": judge_status(store, jid), "summary": summarize(records),
            # questions about spreadsheets: checked against their computed answer, not citation-checked or RAGAS-scored
            "tables": {"questions": len({r.qid for r in records}),
                       "table_questions": len({r.qid for r in records} & tables)},
            "judge_warning": independence(run, jid),
            "spend": spend_of(records), "evidence": scorecard(records), "retrieval": retrieval.summarize(records),
            "agent": agent_metrics.summarize(records, qs, required_of(store, run["set"])),
            "answers": [{**_answer_json(r, judged.get((r.qid, r.repeat)), qs.get(r.qid)),
                         "ragas": rg.get((r.qid, r.repeat)), "citations": cites.get((r.qid, r.repeat)),
                         # the number check reads cited passages; a table answer's numbers are checked by the judge
                         **({"numbers_not_found": []} if r.qid in tables else {})}
                        for r in records]}


def ragas_options() -> dict[str, Any]:
    """What the Run tab offers for RAGAS: whether it is installed, its metrics and the default ones."""
    from rag.eval.ragas_eval import DEFAULT_METRICS, LABELS, METRICS, available

    return {"available": available(), "metrics": list(METRICS), "defaults": list(DEFAULT_METRICS), "labels": LABELS}


def ragas_view(grader: str | None, scored: dict[tuple[str, int], dict[str, Any]],
               graders: list[str]) -> dict[str, Any]:
    """The run's RAGAS scores for the Results panel (the averages; each answer carries its own)."""
    from rag.eval.ragas_eval import DEFAULT_METRICS, LABELS, METRICS, available, summarize

    return {"available": available(), "grader": grader, "graders": graders, "summary": summarize(scored),
            "metrics": list(METRICS), "defaults": list(DEFAULT_METRICS), "labels": LABELS}


def export_run(store: AdminStore, run_id: str, fmt: str) -> tuple[str, str, str] | None:
    """(content, media type, file name) of a run's answers, as CSV or JSON."""
    detail = run_detail(store, run_id)
    if detail is None:
        return None
    stem = f"eval-{run_id}"
    if fmt == "json":
        return json.dumps(detail, indent=1, default=str), "application/json", f"{stem}.json"
    cols = ["qid", "group", "kind", "repeat", "split", "verdict", "judged_by", "seconds", "model_calls", "searches",
            "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "cost_usd", "rerank_tokens",
            "page_ok", "page_exact", "judge_failed", "error", "question",
            "answer"]
    from rag.eval.ragas_eval import METRICS

    has_ragas = any(a.get("ragas") for a in detail["answers"])
    if has_ragas:  # each answer's RAGAS scores beside ours, before the long text columns
        cols[-2:-2] = [f"ragas_{m}" for m in METRICS]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    writer.writeheader()
    for a in detail["answers"]:
        row = {k: (str(v).replace("\r", " ") if isinstance(v, str) else v) for k, v in a.items()}
        if has_ragas:
            scores = (a.get("ragas") or {}).get("scores", {})
            row.update({f"ragas_{m}": scores.get(m) for m in METRICS})
        writer.writerow(row)
    return buf.getvalue(), "text/csv", f"{stem}.csv"


def compare_runs(store: AdminStore, before: str, after: str) -> dict[str, Any] | None:
    """Before/after over the questions both runs answered. Anything that makes the two runs measure different things
    (another question set or version, scorer, judge or split, an unfinished run) is a blocking warning: the verdict
    is then "inconclusive", so a default can never be promoted on such evidence."""
    a, b = store.run(before), store.run(after)
    if a is None or b is None:
        return None
    ra, ja = scored(store, before)
    rb, jb = scored(store, after)
    cmp = compare(ra, rb)
    blockers, notes, time_ok = comparison_warnings(a, b, cmp, judge_a=ja, judge_b=jb, small=qsets.SMALL_SET)
    for run, jid in ((a, ja), (b, jb)):
        warn = independence(run, jid)
        if warn and warn not in notes:
            notes.append(warn)
    kind, why = verdict(cmp, blockers=blockers, time_comparable=time_ok)
    search = retrieval.compare_search(ra, rb)
    if search is not None:
        # search-only runs: answer scorers, judges, chat-model tokens and time say nothing here (time is mostly the
        # network); the search metrics' own version is still checked
        blockers = [b for b in blockers if not any(w in b.lower() for w in ("judge", "graded", "scorer"))]
        notes = [n for n in notes if "judge" not in n.lower()]
        kind, why = (search["verdict"]["kind"], search["verdict"]["why"]) if not blockers else ("inconclusive",
                                                                                            blockers[0])
    pa, pb = pass_rates(ra), pass_rates(rb)
    text = {r.qid: r.question for r in (*ra, *rb)}
    changed = [{"qid": q, "question": text[q], "before": pa[q], "after": pb[q]}
               for q in sorted(set(pa) & set(pb)) if pa[q] != pb[q]]
    by_group: dict[str, list[tuple[float, float]]] = defaultdict(list)
    group_of = {r.qid: r.group for r in (*ra, *rb)}
    for q in set(pa) & set(pb):
        by_group[group_of[q]].append((pa[q], pb[q]))
    groups = [{"group": g, "questions": len(v), "before": sum(x for x, _ in v) / len(v),
               "after": sum(y for _, y in v) / len(v)} for g, v in sorted(by_group.items())]
    pb_, pa_ = _params(b), _params(a)
    diff = {k: [pa_[k], pb_[k]] for k in ("model", "prompt", "reranker", "rerank_candidates", "skip_seen",
                                          "first_search", "thinking_effort", "files", "split") if pa_[k] != pb_[k]}
    return {"before": {"run": a, "summary": summarize(ra), "judge": judge_status(store, ja), "params": pa_,
                       "spend": spend_of(ra)},
            "after": {"run": b, "summary": summarize(rb), "judge": judge_status(store, jb), "params": pb_,
                      "spend": spend_of(rb)},
            "comparison": cmp, "verdict": {"kind": kind, "why": why}, "changed": changed, "groups": groups,
            "same_judge": ja == jb, "warnings": [*blockers, *notes], "blockers": blockers, "notes": notes,
            "setup_differences": diff, "ragas": compare_ragas(store, before, after), "search": search}


def compare_ragas(store: AdminStore, before: str, after: str) -> dict[str, Any] | None:
    """RAGAS averages of two runs over the questions both have RAGAS scores for (None when either has none). A
    different grader (another model, effort or RAGAS version) is said, not blocked: RAGAS is a second opinion."""
    from rag.eval.ragas_eval import LABELS, METRICS

    (ga, sa), _ = document_checks(store, before)
    (gb, sb), _ = document_checks(store, after)
    if not sa or not sb:
        return None

    def per_question(scored: dict[tuple[str, int], dict[str, Any]], metric: str) -> dict[str, float]:
        vals: dict[str, list[float]] = defaultdict(list)
        for (qid, _), d in scored.items():
            v = d.get("scores", {}).get(metric)
            if v is not None:
                vals[qid].append(float(v))
        return {q: sum(v) / len(v) for q, v in vals.items()}

    rows = []
    for m in METRICS:
        qa, qb = per_question(sa, m), per_question(sb, m)
        both = sorted(set(qa) & set(qb))
        if not both:
            continue
        rows.append({"metric": m, "label": LABELS[m], "questions": len(both),
                     "before": round(sum(qa[q] for q in both) / len(both), 4),
                     "after": round(sum(qb[q] for q in both) / len(both), 4)})
    return {"before_grader": ga, "after_grader": gb, "same_grader": ga == gb, "metrics": rows}


# ------------------------------------------------------------------------------------------------ sets
def indexed_versions(manifest: Any) -> dict[str, str]:
    """Lower-case file name -> sha256 of the version in the index (to warn when a set's file was replaced)."""
    out: dict[str, str] = {}
    for doc_id in manifest.doc_ids():
        state = manifest.get_doc(doc_id)
        if state and state[0].file_hash:
            out[Path(state[0].source_path).name.lower()] = state[0].file_hash
    return out


def sets_overview(store: AdminStore, data_dir: Path, indexed: dict[str, str] | None = None) -> list[dict[str, Any]]:
    ready = ready_files(data_dir)
    test_runs: dict[str, int] = defaultdict(int)
    for run in store.runs():
        if (run["fingerprint"].get("run_params") or {}).get("split") == "test":
            test_runs[run["set"]] += 1
    out = [qsets.describe(store, name, ready, test_runs[name], indexed) for name in sorted(qsets.all_sets(store))]
    # newest first; built-in sets (no creation time) after your own
    return sorted(out, key=lambda d: (d.get("created") is None, -(d.get("created") or 0)))


def set_detail(store: AdminStore, name: str, data_dir: Path,
               indexed: dict[str, str] | None = None) -> dict[str, Any] | None:
    found = qsets.all_sets(store).get(name)
    if found is None:
        return None
    ready = ready_files(data_dir)
    tables = qsets.table_question_ids(store, name)
    return {**qsets.describe(store, name, ready, indexed=indexed), "editable": found["source"] == "custom",
            "items": [{**q, "status": q.get("status", "approved"), "table": q.get("id") in tables}
                      if isinstance(q, dict) else q for q in found["questions"]]}


def save_question(store: AdminStore, name: str, raw: dict[str, Any], approve: bool = True,
                  docs: list[DocView] | None = None) -> dict[str, Any]:
    """Add or replace one question in a custom set (validated like a shipped one). Returns the stored question.
    With `docs` (the indexed documents), every evidence quote must be in the set's documents word for word."""
    from rag.eval.questions import parse_question, parse_set

    cur = store.qset(name)
    if cur is None:
        raise ValueError("no such custom set")
    status = "approved" if approve else "pending"
    q = parse_question({**raw, "status": status})
    if docs is not None and q.evidence:
        check_quotes(q, cur["requires"], docs)
    item = {**question_dict(q), "status": status}

    def change(now: dict[str, Any]) -> Any:  # against the set as it is NOW (drafting may have added to it meanwhile)
        items = [x for x in now["questions"] if x.get("id") != q.id] + [item]
        parse_set({"questions": items}, name)  # the whole set must stay valid (unique ids)
        return now["requires"], items, None

    if store.edit_qset(name, change) is None:
        raise ValueError("no such custom set")
    return item


def check_quotes(q: EvalQuestion, requires: list[str], docs: list[DocView]) -> None:
    """Refuse evidence quotes that are not in the set's documents (word for word, with only the formatting different,
    or as the same words in a different order for a table or figure: the trace's three steps). Not checked when none
    of those documents is indexed yet (nothing to check against: the run's trace will say so)."""
    names = {n.casefold() for n in requires}
    whole = [d for d in docs if Path(d.source_path).name.casefold() in names] if names else docs
    scope = (matching_docs(" | ".join(q.sources()), whole) or whole) if q.sources() else whole
    if not scope or any(d.kind == "data" for d in scope):  # spreadsheet rows are not in the passages: not checkable
        return
    # a quote may come from another of the set's files (an answer built from several documents)
    bad = missing_quotes(missing_quotes(q.evidence, scope), [d for d in whole if d.kind != "data"])
    if bad:
        shown = "; ".join(f"\u201c{x[:80]}{'…' if len(x) > 80 else ''}\u201d{_nearest(x, scope)}" for x in bad[:3])
        raise ValueError(f"{len(bad)} evidence quote(s) are not in the document's indexed text (or are under "
                         f"{MIN_QUOTE} characters): {shown}. Copy the sentence straight from the document; if it is "
                         "there, the parser lost it (check the file's indexed text on the Sources page).")


def _nearest(quote: str, docs: list[DocView]) -> str:
    """ " (closest passage, page 27: 9 of 10 words; missing 58)": what the author should look at."""
    near = closest_passage(quote, docs) if len(quote) >= MIN_QUOTE else None
    if not near or not near.get("score"):
        return " (no passage has its words)"
    where = f", page {near['pages'][0]}" if near.get("pages") else ""
    miss = f"; missing {', '.join(near['missing'][:5])}" if near.get("missing") else ""
    return f" (closest passage{where}: {round(near['score'] * 100)}% of its words{miss})"


def approve_all(store: AdminStore, name: str) -> dict[str, Any]:
    """Approve every drafted (pending) question of a custom set at once. A draft that is no longer valid is left
    pending and named, so one bad draft never blocks the rest. One change to the set, so one new version."""
    from rag.eval.questions import parse_question, parse_set

    counts: dict[str, Any] = {"approved": 0, "skipped": []}

    def change(cur: dict[str, Any]) -> Any:
        items: list[dict[str, Any]] = []
        for raw in cur["questions"]:
            if isinstance(raw, dict) and raw.get("status", "approved") == "pending":
                try:
                    items.append({**question_dict(parse_question({**raw, "status": "approved"})),
                                  "status": "approved"})
                    counts["approved"] += 1
                except (ValueError, KeyError, TypeError):
                    items.append(raw)
                    counts["skipped"].append(str(raw.get("id", "?")))
            else:
                items.append(raw)
        if not counts["approved"]:
            return None
        parse_set({"questions": items}, name)  # a duplicate id is a ValueError: told to the person, not a 404
        return cur["requires"], items, None

    if store.edit_qset(name, change) is None:
        raise LookupError("no such custom set")
    return counts


# ------------------------------------------------------------------------------------------------ grading
def limits_view(store: AdminStore) -> dict[str, Any]:
    cur = limits(store)
    return {"values": cur, "defaults": DEFAULT_LIMITS, "labels": LIMIT_LABELS}


def audit_view(store: AdminStore) -> list[dict[str, Any]]:
    return store.audits(100)
