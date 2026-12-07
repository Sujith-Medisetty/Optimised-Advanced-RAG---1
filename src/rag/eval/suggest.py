"""Plain-rule suggestions for what to check next, from the stored results only. A suggestion recommends and shows
its evidence; it never runs anything and never changes a setting."""

from __future__ import annotations

from typing import Any

from rag.eval import qsets
from rag.eval.results import AdminStore, apply_judgments, compare, summarize, verdict


def scored(store: AdminStore, run_id: str) -> list[Any]:
    records = store.answers(run_id)
    jids = store.judge_ids(run_id)
    return apply_judgments(records, store.judgments(run_id, jids[0]), jids[0]) if jids else records


def suggestions(store: AdminStore, info: dict[str, Any]) -> list[dict[str, Any]]:
    """`info`: permission (bool), skip_seen (bool), prices_set (bool), judge_saved (bool), ready_files (set of names),
    judge (dict | None: the newest judge's status as evals_view.judge_status gives it)."""
    out: list[dict[str, Any]] = []

    def add(key: str, title: str, why: str, tab: str, label: str, level: str = "info") -> None:
        out.append({"id": key, "title": title, "why": why, "tab": tab, "action": label, "level": level})

    runs = [r for r in store.runs() if r["status"] in ("done", "stopped")]
    sets = qsets.all_sets(store)
    if not runs:
        add("first-run", "Make a first run to get a baseline",
            "There are no results yet. Start with a Quick check: about 20 questions, one repeat.", "new", "New run",
            "action")
        return out
    latest = runs[0]
    s = summarize(scored(store, latest["id"]))
    judge = info.get("judge")
    if not info.get("prices_set"):
        add("prices", "Set prices so costs show in dollars",
            "Runs show tokens only. Add your model's price in Settings, and the Voyage prices under Reranking.",
            "limits", "Set prices", "warn")
    if s["unscored"]:
        add("run-judge", f"{s['unscored']} explanation answers in the latest run have no score",
            "Explanation questions need a judge. Until one scores them they are left out of accuracy.", "runs",
            "Judge the run", "warn")
    if judge is None or not judge.get("validated"):
        have = (judge or {}).get("compared", 0)
        add("validate-judge", "The judge is not validated yet",
            f"A person has graded {have} of the 25 needed. Until the judge agrees with a person on at least 90%, "
            "its scores are provisional.", "judge", "Grade answers", "warn")
    if judge is not None and judge.get("same_as_answerer") and not info.get("judge_saved"):
        add("other-judge", "The judge is the same model that writes the answers",
            "A model tends to favour its own style. Save a different model under Settings, Judge model.", "judge",
            "Choose a judge")
    if s["searches_mean"] >= 4:
        add("searches", f"About {s['searches_mean']:.1f} searches per answer",
            "Each search reranks passages at Voyage and adds a model call. Trying fewer reranked candidates"
            + ("" if info.get("skip_seen") else " or skipping passages already read") + " could cut cost and time.",
            "new", "Try a setup")
    if s["flaky_questions"] and s["scored_questions"] and s["flaky_questions"] / s["scored_questions"] > 0.05:
        add("flaky", f"{s['flaky_questions']} questions flip between right and wrong",
            "The same question passed once and failed another time. More repeats make the number steadier.", "new",
            "Run with more repeats")
    for name, found in sets.items():
        mine = [r for r in runs if r["set"] == name]
        if not mine:
            files = [n for n in found["requires"] if n.lower() not in info.get("ready_files", set())]
            add(f"never-{name}", f"The “{name}” set has never been run",
                ("Upload " + ", ".join(files) + " first." if files else "Its files are uploaded; run a quick check."),
                "new" if not files else "sets", "Open", "info")
            continue
        n_q = len([q for q in found["questions"] if q.get("status") != "pending"])
        if n_q < qsets.SMALL_SET:
            add(f"small-{name}", f"“{name}” has only {n_q} questions",
                "With fewer than about 30 questions one wrong answer moves the score by several points. Add more.",
                "sets", "Add questions")
        if not any((r["fingerprint"].get("run_params") or {}).get("split") == "test" for r in mine) and len(mine) >= 2:
            add(f"test-{name}", f"No held-back (test) run yet on “{name}”",
                "You have tuned on the dev questions. Run the test split once before trusting a result.", "new",
                "Run the test split")
        if len(mine) >= 2:
            cmp = compare(scored(store, mine[1]["id"]), scored(store, mine[0]["id"]))
            kind, why = verdict(cmp)
            if kind == "keep":
                add(f"keep-{name}", f"The newest “{name}” run beat the one before it",
                    f"{mine[0]['label']} vs {mine[1]['label']}: {why}.", "compare", "Open the comparison")
    return out
