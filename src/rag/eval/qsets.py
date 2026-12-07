"""Question sets for evaluations: the ones that ship with the project (`eval/sets/*.json`, read-only) and custom ones
an admin writes in the Evals page (kept in the results store, versioned: every change raises the version and a run
records the version it used, so an old result can always be read against the questions it was given)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rag.eval.questions import EvalQuestion, parse_set, split_of
from rag.eval.results import AdminStore

BUILT_IN_DIR = Path(__file__).resolve().parents[3] / "eval" / "sets"
SMALL_SET = 30  # below this a score swings too much to trust (one wrong answer is more than 3 points)


def built_in() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for path in sorted(BUILT_IN_DIR.glob("*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        out[str(raw.get("set", path.stem))] = {"requires": [str(n) for n in raw.get("requires", [])],
                                              "questions": raw["questions"], "version": 1, "source": "built-in"}
    return out


def all_sets(store: AdminStore) -> dict[str, dict[str, Any]]:
    sets = built_in()
    for s in store.qsets():
        sets[s["name"]] = {"requires": s["requires"], "questions": s["questions"], "version": s["version"],
                           "source": "custom"}
    return sets


def load(store: AdminStore, name: str) -> tuple[list[EvalQuestion], list[str], int]:
    """(approved questions, files the set needs, version). ValueError when there is no such set."""
    found = all_sets(store).get(name)
    if found is None:
        raise ValueError(f"there is no question set called {name!r}")
    _, questions = parse_set({"questions": found["questions"]}, name)
    return questions, found["requires"], int(found["version"])


def questions_by_id(store: AdminStore, name: str) -> dict[str, EvalQuestion]:
    try:
        return {q.id: q for q in load(store, name)[0]}
    except ValueError:
        return {}


def describe(store: AdminStore, name: str, ready_files: set[str], test_runs: int = 0) -> dict[str, Any]:
    found = all_sets(store)[name]
    pending = [q for q in found["questions"] if q.get("status") == "pending"]
    questions, requires, version = load(store, name)
    kinds: dict[str, int] = {}
    groups: dict[str, int] = {}
    for q in questions:
        kinds[q.kind] = kinds.get(q.kind, 0) + 1
        groups[q.group] = groups.get(q.group, 0) + 1
    dev = sum(q.which_split() == "dev" for q in questions)
    return {"name": name, "source": found["source"], "version": version, "questions": len(questions),
            "pending": len(pending), "kinds": kinds, "groups": groups, "dev": dev, "test": len(questions) - dev,
            "requires": [{"name": n, "ready": n.lower() in ready_files} for n in requires],
            "small": len(questions) < SMALL_SET, "test_runs": test_runs}


__all__ = ["all_sets", "built_in", "describe", "load", "questions_by_id", "split_of", "SMALL_SET"]
