"""Citation quality of an answer: ALCE's citation recall and precision (Gao et al., 2023, "Enabling Large Language
Models to Generate Text with Citations", arxiv.org/abs/2305.14627), judged by the judge model in one call per answer.

As in ALCE, the answer is split into sentences in code (api/sentences.py: list items and table rows are one unit each;
code is skipped), and each sentence is judged with the citations covering it: its own, or, for a sentence without
one, the next group on its line ("A. B [1]." means [1] covers A too). The judge reads the numbered sentences with the
full text of every passage they cite and labels each:

- **supported**: the covering passages, together, state it (wording may differ);
- **derived**: it calculates or concludes from facts the answer's cited passages state ("3 + 4 = 7 years", "so the
  premise does not hold"), every input is there and the reasoning is right. ALCE was built for copied facts and would
  count these as unsupported; they are counted as backed, and shown as their own number so nothing is hidden;
- **partly**: only part of it is stated;
- **unsupported**: not stated, wrong, or a claim with no citation (and not derived);
- **not a claim**: framing, "I could not find this", anything the answer says about the assistant itself (what it
  can see or do, what it searched or ran, that it declines), an offer or question to the reader. Not scored: these
  cannot be backed by a document, so counting them would mark every correct refusal "not backed".

For each citation on a sentence it also says whether that passage **helps** (states all or part of it). Then plain
counting:

- **citation recall** = (supported + derived) / claims;
- **citation precision** = citations that help / citations on claims.

A sentence the judge's reply leaves out is "unchecked": not scored, and its citations are kept. The same check runs
before an answer is shown when *Check citations before showing an answer* is on (api/agent.py): there, each sentence
keeps only the citations that help it. In test runs, the cited passages are the ones the answer was given (stored with
the answer; for older runs found again in the index by file, page and snippet)."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Collection, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

from rag.api.sentences import Unit, units
from rag.discovery.classify import TABLES
from rag.eval import permission
from rag.thinking import strip_thinking

# the grader id carries it (other versions' scores are kept apart); 3: the judge splits and labels itself; 4: what the
# answer says about the assistant itself (what it can see or do, searched, declines) is not a claim; 5: sentences are
# split in code and judged by number, as in ALCE
VERSION = 5
PASSAGE_CHARS = 6000  # a cited passage longer than this is cut for the judge (passages are ~500 tokens)
TOKENS_PER_ANSWER = 2500  # estimate before any run has measured it (version 2 measured about 1,600-2,400)
LABELS = ("supported", "derived", "partly", "unsupported", "not_claim")
UNSCORED = ("not_claim", "unchecked")
_MARK = re.compile(r"[*_`#>]+")

Ask = Callable[[str], str]
SYSTEM = "You check whether an answer's citations support its statements. Reply with JSON only."


def build_prompt(question: str, found: list[Unit], passages: dict[int, str]) -> str:
    cited = sorted({n for u in found for n in u.refs} & set(passages))
    shown = "\n\n".join(f"[{n}]\n{passages[n][:PASSAGE_CHARS]}" for n in cited) or "(none)"
    lines = "\n".join(f"S{i}: {u.text}" + (f"  (cites {''.join(f'[{n}]' for n in u.refs)})" if u.refs else
                                            "  (no citation)") for i, u in enumerate(found, start=1))
    return f"""You check the citations of an answer, as in the ALCE benchmark. Judge only from the passages shown.

Question: {question}

Passages the answer cites:
{shown}

The answer, one sentence per line, each with the citations that cover it:
{lines}

For every sentence give a "label":
- "supported": the passages it cites, together, state it. Wording may differ: judge meaning.
- "derived": it calculates or concludes from facts that its cited passages state (a sum, a difference, "so the
  premise does not hold"), every input is there and the reasoning is right.
- "partly": its cited passages state only part of it.
- "unsupported": they do not state it, it is wrong, or it has no citation and is not derived.
- "not_claim": framing ("Here is what the documents say"), a heading; saying something was not found or is not in the
  documents; anything about the assistant itself: what it can or cannot see or do, what it searched or ran, that it
  declines ("I can only see your own files", "I searched for X", "I can't write code"); an offer or a question to the
  reader. A sentence that also states a fact about the documents' content is a claim.
And "helps": for each citation it has, true if that passage states all or part of the sentence, else false.

Reply with JSON only, one entry per sentence:
{{"sentences": [{{"s": 1, "label": "supported", "helps": {{"1": true}}}}]}}"""


@dataclass
class CitationCheck:
    statements: list[dict[str, Any]] = field(default_factory=list)  # {text, refs, label, helps}, one per sentence
    error: str = ""

    def scores(self) -> dict[str, Any]:
        claims = [s for s in self.statements if s.get("label") not in UNSCORED]
        count = {k: sum(s.get("label") == k for s in claims) for k in LABELS[:-1]}
        cites = [(s, n) for s in claims for n in s["refs"]]
        helped = sum(bool((s.get("helps") or {}).get(str(n))) for s, n in cites)
        backed = count["supported"] + count["derived"]
        return {"claims": len(claims), **count, "uncited": sum(not s["refs"] for s in claims),
                "citations": len(cites), "helpful": helped,
                "recall": round(backed / len(claims), 4) if claims else None,
                "precision": round(helped / len(cites), 4) if cites else None}

    def as_json(self) -> dict[str, Any]:
        return {"version": VERSION, "statements": self.statements, "scores": self.scores(), "error": self.error}


def parse_reply(raw: str, found: list[Unit], known: set[int]) -> CitationCheck:
    """One statement per sentence, in order; a sentence the reply leaves out is "unchecked"."""
    text = strip_thinking(raw).strip()
    start, end = text.find("{"), text.rfind("}")
    try:
        data = json.loads(text[start:end + 1]) if start >= 0 else None
    except ValueError:
        data = None
    if not isinstance(data, dict) or not isinstance(data.get("sentences"), list):
        return CitationCheck(error="the judge's reply was not the expected JSON")
    got: dict[int, dict[str, Any]] = {}
    for item in data["sentences"]:
        if isinstance(item, dict) and str(item.get("s", "")).lstrip("S").isdigit():
            got.setdefault(int(str(item["s"]).lstrip("S")), item)
    out = []
    for i, u in enumerate(found, start=1):
        item = got.get(i)
        label = str((item or {}).get("label", "unchecked")).lower()
        label = label if label in LABELS or label == "unchecked" else "unsupported"
        if not u.refs and label in ("supported", "partly"):
            label = "unsupported"  # a claim with no citation is never backed by one
        helps = {str(n): bool(((item or {}).get("helps") or {}).get(str(n))) and n in known for n in u.refs}
        out.append({"text": u.text, "refs": list(u.refs), "label": label, "helps": helps,
                    **({"inherited": True} if u.inherited else {})})
    return CitationCheck(out)


def check_answer(ask: Ask, question: str, answer: str, passages: dict[int, str]) -> CitationCheck:
    found = units(answer)
    if not found:
        return CitationCheck()
    try:
        raw = ask(build_prompt(question, found, passages))
    except Exception as exc:
        return CitationCheck(error=f"the judge call failed: {type(exc).__name__}")
    return parse_reply(raw, found, set(passages))


def check_run(todo: Sequence[tuple[str, int, str, str, dict[int, str]]], ask: Ask, *, workers: int = 4,
              guard: Callable[[], None] | None = None,
              progress: Callable[[int, int], None] | None = None) -> dict[tuple[str, int], CitationCheck]:
    """Check many answers: (qid, repeat, question, answer, passages by reference number). `guard` raises
    EvalPermissionError once the job must stop (Stop, the permission, a limit): answers not started by then stay
    unchecked."""
    def one(question: str, answer: str, passages: dict[int, str]) -> CitationCheck | None:
        # asked here, just before the call, not when the answer is queued: everything is queued in the first
        # milliseconds, before a token is spent or Stop can be pressed
        try:
            if guard:
                guard()
        except permission.EvalPermissionError:
            return None
        return check_answer(ask, question, answer, passages)

    out: dict[tuple[str, int], CitationCheck] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(one, question, answer, passages): (qid, repeat)
                   for qid, repeat, question, answer, passages in todo}
        for fut in as_completed(futures):
            if (got := fut.result()) is not None:
                out[futures[fut]] = got
            if progress:
                progress(len(out), len(futures))
    return out


def summarize(checked: dict[tuple[str, int], dict[str, Any]]) -> dict[str, Any]:
    """A run's citation recall and precision: counted over all its claims and citations (not averaged per answer)."""
    scores = [d.get("scores") or {} for d in checked.values()]
    claims = sum(s.get("claims", 0) for s in scores)
    cites = sum(s.get("citations", 0) for s in scores)
    backed = sum(s.get("supported", 0) + s.get("derived", 0) for s in scores)
    helpful = sum(s.get("helpful", 0) for s in scores)
    return {"answers": len(checked), "claims": claims, "backed": backed,
            "supported": sum(s.get("supported", 0) for s in scores),
            "derived": sum(s.get("derived", 0) for s in scores), "partly": sum(s.get("partly", 0) for s in scores),
            "unsupported": sum(s.get("unsupported", 0) for s in scores),
            "uncited": sum(s.get("uncited", 0) for s in scores),
            "citations": cites, "helpful": helpful,
            "recall": round(backed / claims, 4) if claims else None,
            "precision": round(helpful / cites, 4) if cites else None,
            "errors": sum(bool(d.get("error")) for d in checked.values())}


# ----------------------------------------------------------------------- the cited passages of a stored answer
def _norm(text: str) -> str:
    return " ".join(_MARK.sub(" ", text).split()).lower()


TABLE_FILES = TABLES


def is_table_source(s: dict[str, Any]) -> bool:
    """A cited query result over spreadsheets (not a search hit on a spreadsheet's indexed summary). Runs stored before
    2026-12-14 kept no "kind": their table sources are known by the file they name."""
    if s.get("kind") is not None:
        return s.get("kind") == "table"
    return bool(s.get("paths")) or str(s.get("path") or "").lower().split("#")[0].endswith(TABLE_FILES)


def table_only(sources: Sequence[dict[str, Any]]) -> bool:
    """An answer drawn only from spreadsheet queries. Its sentences cite query results, not passages: whether its
    numbers are right is checked against the question's computed answer (the judge), whether it cites the right files
    by code (agent_metrics); the sentence-by-sentence citation check and RAGAS's passage metrics are for text."""
    return bool(sources) and all(is_table_source(s) for s in sources)


def from_tables(qid: str, sources: Sequence[dict[str, Any]], tables: Collection[str]) -> bool:
    """Left out of the citation check and RAGAS: an answer to a question about spreadsheets (`tables`: their ids, see
    qsets.table_question_ids), refusals included, or an answer drawn only from query results."""
    return qid in tables or table_only(sources)


def passages_of(sources: Sequence[dict[str, Any]], find: Callable[[str], list[tuple[int, int, str]]]) -> dict[int, str]:
    """Each cited source's full passage. Stored with the answer since citation version 1 ("passage"); for older runs,
    `find(path)` gives the indexed passages of that file as (first page, last page, text), and the one holding the
    source's snippet on its pages is taken."""
    out: dict[int, str] = {}
    for s in sources:
        n = s.get("n")
        if not isinstance(n, int):
            continue
        if s.get("passage"):
            out[n] = str(s["passage"])
            continue
        snippet = _norm(str(s.get("snippet", "")).rstrip("…"))[:120]
        if not snippet or not s.get("path"):
            continue
        lo, hi = s.get("page_start"), s.get("page_end") or s.get("page_start")
        for first, last, text in find(str(s["path"])):
            on_pages = lo is None or (first <= int(hi or lo) and last >= int(lo))
            if on_pages and snippet[:80] in _norm(text):
                out[n] = text
                break
    return out
