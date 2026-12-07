"""Read-only views of stored evaluation runs, for the Evals page (administrators only).

Nothing here runs a model or Voyage, and nothing here writes: it reads `data/eval/results.sqlite`, the same store the
`rag eval-*` commands fill, and shapes it for the page. Explanation answers are scored by the most recent judge that
scored the run, and the judge's own check against a person's grades is shown next to every number it produced."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from rag.eval.judge import agreement
from rag.eval.questions import EvalQuestion, find_set, load_questions
from rag.eval.results import AnswerRecord, ResultStore, apply_judgments, compare, pass_rates, summarize, verdict

REPO_SETS = Path(__file__).resolve().parents[3] / "eval" / "sets"


def store_path(data_dir: Path) -> Path:
    return Path(data_dir) / "eval" / "results.sqlite"


def open_store(data_dir: Path) -> ResultStore | None:
    path = store_path(data_dir)
    return ResultStore(path) if path.exists() else None


def judge_status(store: ResultStore, judge_id: str | None) -> dict[str, Any] | None:
    """Who judged, and whether that judge has been checked against a person's grades (same rule as the report)."""
    if not judge_id:
        return None
    labels = store.labels()
    verdicts = {(run["id"], q, rep): j.get("verdict", "error")
                for run in store.runs() for (q, rep), j in store.judgments(run["id"], judge_id).items()}
    ag = agreement(labels, verdicts)
    validated = bool(ag["compared"] >= 25 and (ag["rate"] or 0) >= 0.9 and ag["false_pass"] <= 1)
    return {"id": judge_id, "compared": ag["compared"], "agree": ag["agree"], "false_pass": ag["false_pass"],
            "false_fail": ag["false_fail"], "validated": validated}


def scored(store: ResultStore, run_id: str, judge: str | None = None) -> tuple[list[AnswerRecord], str | None]:
    records = store.answers(run_id)
    jid = judge or next(iter(store.judge_ids(run_id)), None)
    return (apply_judgments(records, store.judgments(run_id, jid), jid), jid) if jid else (records, None)


def questions_of(set_name: str) -> dict[str, EvalQuestion]:
    path = find_set(set_name, REPO_SETS)
    return {q.id: q for q in load_questions(path)[1]} if path else {}


def list_runs(store: ResultStore) -> list[dict[str, Any]]:
    out = []
    for run in store.runs():
        records, jid = scored(store, run["id"])
        s = summarize(records)
        out.append({"id": run["id"], "created": run["created"], "label": run["label"], "set": run["set"],
                    "repeats": run["repeats"], "status": run["status"], "note": run["note"], "judge": jid,
                    "summary": {k: s[k] for k in ("answers", "questions", "scored_questions", "accuracy", "unscored",
                                                  "errors", "seconds_median", "input_tokens_mean",
                                                  "output_tokens_mean", "cache_read_tokens_mean", "searches_mean",
                                                  "model_calls_mean", "cost_usd_mean", "voyage_cost_usd_mean",
                                                  "rerank_tokens_mean", "rerank_passages_mean")}})
    return out


def _answer_json(r: AnswerRecord, j: dict[str, Any] | None, q: EvalQuestion | None,
                 label: str | None) -> dict[str, Any]:
    return {"qid": r.qid, "group": r.group, "kind": r.kind, "repeat": r.repeat, "split": r.split,
            "question": r.question, "answer": r.answer, "verdict": r.verdict, "judged_by": r.judged_by,
            "missing": r.missing, "forbidden": r.forbidden, "page_ok": r.page_ok, "seconds": round(r.seconds, 1),
            "model_calls": r.model_calls, "searches": r.searches, "input_tokens": r.input_tokens,
            "output_tokens": r.output_tokens, "cache_read_tokens": r.cache_read_tokens, "cost_usd": r.cost_usd,
            "error": r.error, "sources": [{"n": s.get("n"), "section": s.get("section"), "path": s.get("path")}
                                          for s in r.sources[:12]],
            "expected": q.expected if q else "", "rubric": list(q.rubric) if q else [],
            "judgment": ({"verdict": j.get("verdict"), "covered": j.get("covered", []),
                          "mistakes": j.get("mistakes", []), "unsupported": j.get("unsupported", []),
                          "reason": j.get("reason", ""), "agreement": j.get("agreement"),
                          "error": j.get("error", "")} if j else None),
            "human": label}


def run_detail(store: ResultStore, run_id: str, judge: str | None = None) -> dict[str, Any] | None:
    run = store.run(run_id)
    if run is None:
        return None
    records, jid = scored(store, run_id, judge)
    judged = store.judgments(run_id, jid) if jid else {}
    labels = store.labels()
    qs = questions_of(run["set"])
    s = summarize(records)
    return {"run": run, "judge": judge_status(store, jid), "judges": store.judge_ids(run_id), "summary": s,
            "answers": [_answer_json(r, judged.get((r.qid, r.repeat)), qs.get(r.qid),
                                     labels.get((run_id, r.qid, r.repeat))) for r in records]}


def compare_runs(store: ResultStore, before: str, after: str) -> dict[str, Any] | None:
    a, b = store.run(before), store.run(after)
    if a is None or b is None:
        return None
    ra, ja = scored(store, before)
    rb, jb = scored(store, after)
    cmp = compare(ra, rb)
    kind, why = verdict(cmp)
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
    return {"before": {"run": a, "summary": summarize(ra), "judge": judge_status(store, ja)},
            "after": {"run": b, "summary": summarize(rb), "judge": judge_status(store, jb)},
            "comparison": cmp, "verdict": {"kind": kind, "why": why}, "changed": changed, "groups": groups,
            "same_judge": ja == jb}
