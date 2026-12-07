"""Draft evaluation questions from a document's own passages with a model. Drafts are only proposals: each one is
stored as `pending` and counts for nothing until a person has read and approved it, because a model that writes both
the question and the expected answer can write them wrong."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from typing import Any

from rag.eval.questions import parse_question, question_dict

SYSTEM = """You write test questions for a question-answering system, using ONLY the passages you are given.
Return a JSON array and nothing else. Each item: {"question": "...", "expected": "the correct answer in one sentence",
"must_include": [["a phrase that must appear in a correct answer", "an accepted alternative spelling"], ...]}.
Rules: every question must be answerable from the passages alone, must make sense without them (name the document
topic, never say "the passage"), and have one clear answer. Prefer questions with a distinctive number, name, date or
term. Each inner list of must_include holds alternative spellings of ONE required fact, copied exactly from the
passages.
Do not invent anything that is not in the passages."""

Ask = Callable[[str, str], str]


def draft_questions(ask: Ask, passages: Sequence[str], n: int, taken_ids: set[str], group: str = "drafted"
                    ) -> list[dict[str, Any]]:
    text = "\n\n---\n\n".join(p[:2500] for p in passages)[:14000]
    reply = ask(SYSTEM, f"Write {n} questions.\n\nPassages:\n\n{text}")
    reply = re.sub(r"<think(ing)?>.*?</think(ing)?>", " ", reply, flags=re.S | re.I)
    start, end = reply.find("["), reply.rfind("]")
    if start < 0 or end <= start:
        raise ValueError("the model did not return a list of questions")
    try:
        raw = json.loads(reply[start:end + 1])
    except ValueError:
        raise ValueError("the model's list could not be read") from None
    out: list[dict[str, Any]] = []
    counter = len(taken_ids)
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict) or not item.get("question") or not item.get("must_include"):
            continue
        counter += 1
        qid = f"draft-{counter}"
        while qid in taken_ids:
            counter += 1
            qid = f"draft-{counter}"
        try:
            q = parse_question({"id": qid, "group": group, "question": str(item["question"])[:500], "kind": "facts",
                                "expected": str(item.get("expected", ""))[:500],
                                "must_include": item["must_include"], "status": "pending"})
        except (ValueError, TypeError):
            continue
        taken_ids.add(qid)
        out.append({**question_dict(q), "status": "pending"})
        if len(out) >= n:
            break
    if not out:
        raise ValueError("the model wrote no usable questions")
    return out
