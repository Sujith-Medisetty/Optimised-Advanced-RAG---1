"""Question sets for evaluations: the ones that ship with the project (`eval/sets/*.json`, read-only) and custom ones
an admin writes in the Evals page (kept in the results store, versioned: every change raises the version and a run
records the version it used, so an old result can always be read against the questions it was given)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from rag.eval.agent_metrics import is_table_question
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
                                              "questions": raw["questions"], "version": 1, "source": "built-in",
                                              "created": None, "updated": None,
                                              "checked": {str(k).lower(): str(v) for k, v in
                                                          (raw.get("checked_against") or {}).items()}}
    return out


def content_hash(questions: list[Any], requires: list[str]) -> str:
    """A short hash of what a set asks and needs. Built-in sets are files without a version number: a run records this
    hash, so a comparison can tell when the questions (or their checks) were edited between two runs. Drafts waiting
    for approval are left out: they are not asked, so drafting between two runs does not make them incomparable."""
    asked = [q for q in questions if not (isinstance(q, dict) and q.get("status") == "pending")]
    raw = json.dumps({"questions": asked, "requires": requires}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def set_hash(store: AdminStore, name: str) -> str:
    found = all_sets(store).get(name)
    return content_hash(found["questions"], found["requires"]) if found else ""


def all_sets(store: AdminStore) -> dict[str, dict[str, Any]]:
    sets = built_in()
    for s in store.qsets():
        sets[s["name"]] = {"requires": s["requires"], "questions": s["questions"], "version": s["version"],
                           "source": "custom", "created": s.get("created"), "updated": s.get("updated"),
                           "checked": {k.lower(): v for k, v in s.get("checked", {}).items()}}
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


def table_question_ids(store: AdminStore, name: str) -> set[str]:
    """The set's questions about spreadsheets: answered from query results and checked against their computed answer.
    The citation check and RAGAS are for documents, so they leave these out."""
    try:
        questions, requires, _ = load(store, name)
    except ValueError:
        return set()
    return {q.id for q in questions if is_table_question(q, requires)}


def changed_files(checked: dict[str, str], indexed: dict[str, str] | None) -> list[str]:
    """Files whose indexed version is not the one the set's questions were checked against (both known only)."""
    if not indexed:
        return []
    return sorted(n for n, h in checked.items() if indexed.get(n) and indexed[n] != h)


def describe(store: AdminStore, name: str, ready_files: set[str], test_runs: int = 0,
             indexed: dict[str, str] | None = None) -> dict[str, Any]:
    """`indexed`: lower-case file name -> sha256 of the version in the index, to warn about a replaced file."""
    found = all_sets(store)[name]
    pending = [q for q in found["questions"] if q.get("status") == "pending"]
    questions, requires, version = load(store, name)
    kinds: dict[str, int] = {}
    groups: dict[str, int] = {}
    for q in questions:
        kinds[q.kind] = kinds.get(q.kind, 0) + 1
        groups[q.group] = groups.get(q.group, 0) + 1
    dev = sum(q.which_split() == "dev" for q in questions)
    tables = sum(bool(is_table_question(q, requires)) for q in questions)
    with_pages = sum(q.has_pages() for q in questions)
    changed = set(changed_files(found.get("checked", {}), indexed))
    return {"name": name, "source": found["source"], "version": version, "questions": len(questions),
            "hash": content_hash(found["questions"], found["requires"]),
            # citation accuracy needs questions with expected pages: a set without any has no citation figure
            "with_pages": with_pages,
            # questions about spreadsheets: no citation check or RAGAS (their answers are computed by a query)
            "tables": tables,
            "pending": len(pending), "kinds": kinds, "groups": groups, "dev": dev, "test": len(questions) - dev,
            "requires": [{"name": n, "ready": n.lower() in ready_files,
                          "changed": n.lower() in changed} for n in requires],
            "small": len(questions) < SMALL_SET, "test_runs": test_runs,
            "created": found.get("created"), "updated": found.get("updated")}


__all__ = ["all_sets", "built_in", "changed_files", "content_hash", "describe", "load", "questions_by_id", "set_hash",
           "split_of", "table_question_ids",
           "SMALL_SET"]
