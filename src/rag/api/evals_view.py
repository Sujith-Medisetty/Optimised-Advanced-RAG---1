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
from collections import defaultdict
from pathlib import Path
from typing import Any

from rag.eval import qsets, retrieval
from rag.eval.jobs import DEFAULT_LIMITS, LIMIT_LABELS, limits, spend_of
from rag.eval.judge import agreement, criteria
from rag.eval.labels import pick_for_labelling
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
from rag.eval.trace import (
    MIN_QUOTE,
    DocView,
    closest_passage,
    lost_at,
    matching_docs,
    missing_quotes,
    scorecard,
)

VALIDATED_AFTER = 25  # graded answers needed before a judge can be called validated
VALIDATED_RATE = 0.9


def store_path(data_dir: Path) -> Path:
    return Path(data_dir) / "eval" / "results.sqlite"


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
    """Who judged, and whether that judge has been checked against a person's grades (same rule as the report)."""
    if not judge_id:
        return None
    labels = store.labels()
    verdicts: dict[tuple[str, str, int], str] = {}
    models: set[str] = set()
    for run in store.runs():
        for (q, rep), j in store.judgments(run["id"], judge_id).items():
            verdicts[(run["id"], q, rep)] = j.get("verdict", "error")
            models.add(str(run["fingerprint"].get("model", "")))
    ag = agreement(labels, verdicts)
    enough = ag["compared"] >= VALIDATED_AFTER and (ag["rate"] or 0) >= VALIDATED_RATE
    validated = bool(enough and ag["false_pass"] <= 1)
    name = judge_id.split("|")[0]
    model, _, effort = name.partition("@")  # "model@effort" (ids made before the effort was recorded: just "model")
    # effort is "" for judges recorded before the effort was: then none is shown
    return {"id": judge_id, "model": model, "effort": effort, "compared": ag["compared"], "agree": ag["agree"],
            "rate": ag["rate"], "false_pass": ag["false_pass"], "false_fail": ag["false_fail"],
            "validated": validated, "same_as_answerer": model in models, "answers_judged": len(verdicts),
            "disagreements": [{"run": r, "qid": q, "repeat": n} for r, q, n in ag["disagreements"][:20]]}


def judges(store: AdminStore) -> list[dict[str, Any]]:
    ids: dict[str, float] = {}
    for run in store.runs():
        for jid in store.judge_ids(run["id"]):
            ids.setdefault(jid, run["created"])
    out = [judge_status(store, jid) for jid in ids]
    return [j for j in out if j is not None]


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
            "mode": fp.get("mode") or rp.get("mode") or "answers", "top_k": fp.get("top_k")}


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


def _answer_json(r: AnswerRecord, j: dict[str, Any] | None, q: EvalQuestion | None,
                 label: str | None) -> dict[str, Any]:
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
            # what the judge checks, in the order of its `covered` and `mistakes` lists (eval/judge.py, `criteria`)
            "expected": q.expected if q else "", "rubric": list(criteria(q).points) if q else [],
            "mistake_list": list(criteria(q).mistakes) if q else [], "declined": r.declined,
            "judgment": ({"verdict": j.get("verdict"), "covered": j.get("covered", []),
                          "mistakes": j.get("mistakes", []), "unsupported": j.get("unsupported", []),
                          "reason": j.get("reason", ""), "agreement": j.get("agreement"),
                          "error": j.get("error", "")} if j else None),
            "human": label}


def run_detail(store: AdminStore, run_id: str, judge: str | None = None) -> dict[str, Any] | None:
    run = store.run(run_id)
    if run is None:
        return None
    records, jid = scored(store, run_id, judge)
    judged = store.judgments(run_id, jid) if jid else {}
    labels = store.labels()
    qs = questions_of(store, run["set"])
    meta = store.meta(run_id)
    grader, rg = store.ragas(run_id)
    return {"run": {**run, "tags": meta["tags"], "archived": meta["archived"], "params": _params(run)},
            "ragas": ragas_view(grader, rg, store.ragas_graders(run_id)),
            "judge": judge_status(store, jid), "judges": store.judge_ids(run_id), "summary": summarize(records),
            "judge_warning": independence(run, jid),
            "spend": spend_of(records), "evidence": scorecard(records), "retrieval": retrieval.summarize(records),
            "answers": [{**_answer_json(r, judged.get((r.qid, r.repeat)), qs.get(r.qid),
                                        labels.get((run_id, r.qid, r.repeat))),
                         "ragas": rg.get((r.qid, r.repeat))} for r in records]}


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

    ga, sa = store.ragas(before)
    gb, sb = store.ragas(after)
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
    return {**qsets.describe(store, name, ready, indexed=indexed), "editable": found["source"] == "custom",
            "items": [{**q, "status": q.get("status", "approved")} if isinstance(q, dict) else q
                      for q in found["questions"]]}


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
def grading_batch(store: AdminStore, run_ids: list[str] | None, n: int) -> dict[str, Any]:
    """A blind batch of answers for a person to grade: no verdict, no judge reason, only what a grader needs."""
    labels = store.labels()
    cands: list[tuple[str, AnswerRecord]] = []
    total = 0
    qcache: dict[str, dict[str, EvalQuestion]] = {}
    for run in store.runs():
        if run_ids and run["id"] not in run_ids:
            continue
        qs = qcache.setdefault(run["set"], questions_of(store, run["set"]))
        for r in store.answers(run["id"]):
            if qs.get(r.qid) is not None and qs[r.qid].kind == "judge" and r.answer.strip():
                total += 1
                if (run["id"], r.qid, r.repeat) not in labels:
                    cands.append((run["id"], r))
    picked = pick_for_labelling(cands, max(1, min(n, 100)))
    items = []
    for run_id, r in picked:
        q = qcache[next(x["set"] for x in store.runs() if x["id"] == run_id)][r.qid]
        items.append({"run": run_id, "qid": r.qid, "repeat": r.repeat, "question": q.question,
                      "rubric": list(q.rubric), "mistakes": list(q.mistakes), "needed": q.needed or len(q.rubric),
                      "answer": r.answer, "sources": [f"[{s.get('n', '?')}] {s.get('snippet', '')}"
                                                      for s in r.sources[:8]]})
    graded = sum(1 for k in labels if k[0] in {x["id"] for x in store.runs()})
    return {"items": items, "graded": graded, "available": total, "left": len(cands)}


def save_label(store: AdminStore, run_id: str, qid: str, repeat: int, label: str, note: str = "") -> None:
    if label not in ("pass", "fail", "unsure"):
        raise ValueError("a grade is pass, fail or unsure")
    if not any(r.qid == qid and r.repeat == repeat for r in store.answers(run_id)):
        raise ValueError("no such answer")
    store.set_label(run_id, qid, repeat, label, note)


# ------------------------------------------------------------------------------------------------ overview
def limits_view(store: AdminStore) -> dict[str, Any]:
    cur = limits(store)
    return {"values": cur, "defaults": DEFAULT_LIMITS, "labels": LIMIT_LABELS}


def audit_view(store: AdminStore) -> list[dict[str, Any]]:
    return store.audits(100)
