"""Citation quality of an answer: ALCE's citation recall and precision (Gao et al., 2023, "Enabling Large Language
Models to Generate Text with Citations", arxiv.org/abs/2305.14627), judged by the judge model in one call per answer.

The judge reads the whole answer with the full text of every passage it cites, splits it into statements itself, and
for each statement gives the citations that cover it (a citation covers the text since the previous citation in its
paragraph) and a label:

- **supported**: the covering passages, together, state it (wording may differ);
- **derived**: it calculates or concludes from facts the answer's cited passages state ("3 + 4 = 7 years", "so the
  premise does not hold"), every input is there and the reasoning is right. ALCE was built for copied facts and would
  count these as unsupported; they are counted as backed, and shown as their own number so nothing is hidden;
- **partly**: only part of it is stated (often a sentence mixing two sources that cites one);
- **unsupported**: not stated, wrong, or a claim with no citation (and not derived);
- **not a claim**: framing, "I could not find this", anything the answer says about the assistant itself (what it
  can see or do, what it searched or ran, that it declines), an offer or question to the reader. Not scored: these
  cannot be backed by a document, so counting them would mark every correct refusal "not backed".

For each citation on a claim it also says whether that passage **helps** (states all or part of the statement).
Then plain counting:

- **citation recall** = (supported + derived) / claims;
- **citation precision** = citations that help / citations on claims.

Only in evaluation runs. The cited passages are the ones the answer was given (stored with the answer; for older runs
found again in the index by file, page and snippet)."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

from rag.eval import permission
from rag.thinking import strip_thinking

# the grader id carries it (other versions' scores are kept apart); 3: the judge splits and labels itself; 4: what the
# answer says about the assistant itself (what it can see or do, searched, declines) is not a claim
VERSION = 4
PASSAGE_CHARS = 6000  # a cited passage longer than this is cut for the judge (passages are ~500 tokens)
TOKENS_PER_ANSWER = 2500  # estimate before any run has measured it (version 2 measured about 1,600-2,400)
LABELS = ("supported", "derived", "partly", "unsupported", "not_claim")
BACKED = ("supported", "derived")
_REF = re.compile(r"\[(\d{1,3})\]")
_MARK = re.compile(r"[*_`#>]+")

Ask = Callable[[str], str]
SYSTEM = "You check whether an answer's citations support its statements. Reply with JSON only."


def build_prompt(question: str, answer: str, passages: dict[int, str]) -> str:
    cited = sorted({int(n) for n in _REF.findall(answer)} & set(passages))
    shown = "\n\n".join(f"[{n}]\n{passages[n][:PASSAGE_CHARS]}" for n in cited) or "(none)"
    return f"""You check the citations of an answer, as in the ALCE benchmark. Judge only from the passages shown.

Question: {question}

Passages the answer cites:
{shown}

Answer:
{answer}

Split the answer into statements (usually one per sentence; keep a list item or a calculation line as one statement).
A citation [n] covers the text written since the previous citation in the same paragraph or list item. For each
statement give "refs", the citation numbers covering it ([] if none), and a "label":
- "supported": the covering passages, together, state it. Wording may differ: judge meaning.
- "derived": it calculates or concludes from facts that the cited passages state (a sum, a difference, "so the
  premise does not hold"), every input is there and the reasoning is right.
- "partly": the covering passages state only part of it.
- "unsupported": they do not state it, it is wrong, or it has no citation and is not derived.
- "not_claim": framing ("Here is what the documents say"); saying something was not found or is not in the
  documents; anything about the assistant itself: what it can or cannot see or do, what it searched or ran, that it
  declines ("I can only see your own files", "I searched for X", "I can't write code"); an offer or a question to the
  reader. Not scored. A fact about the documents' content stays a claim even inside such a sentence: split it out.
And "helps": for each covering citation, true if that passage states all or part of the statement, else false.

Reply with JSON only:
{{"statements": [{{"text": "...", "refs": [1], "label": "supported", "helps": {{"1": true}}}}]}}"""


@dataclass
class CitationCheck:
    statements: list[dict[str, Any]] = field(default_factory=list)  # {text, refs, label, helps}
    error: str = ""

    def scores(self) -> dict[str, Any]:
        claims = [s for s in self.statements if s.get("label") != "not_claim"]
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


def parse_reply(raw: str, known: set[int]) -> CitationCheck:
    text = strip_thinking(raw).strip()
    start, end = text.find("{"), text.rfind("}")
    try:
        data = json.loads(text[start:end + 1]) if start >= 0 else None
    except ValueError:
        data = None
    if not isinstance(data, dict) or not isinstance(data.get("statements"), list):
        return CitationCheck(error="the judge's reply was not the expected JSON")
    out = []
    for got in data["statements"]:
        if not isinstance(got, dict) or not str(got.get("text", "")).strip():
            continue
        refs = list(dict.fromkeys(int(n) for n in got.get("refs") or [] if str(n).isdigit()))
        label = str(got.get("label", "unsupported")).lower()
        label = label if label in LABELS else "unsupported"
        if not refs and label in ("supported", "partly"):
            label = "unsupported"  # a claim with no citation is never backed by one
        helps = {str(n): bool((got.get("helps") or {}).get(str(n))) and n in known for n in refs}
        out.append({"text": str(got["text"]).strip(), "refs": refs, "label": label, "helps": helps})
    return CitationCheck(out)


def check_answer(ask: Ask, question: str, answer: str, passages: dict[int, str]) -> CitationCheck:
    if not answer.strip():
        return CitationCheck()
    try:
        raw = ask(build_prompt(question, answer, passages))
    except Exception as exc:  # noqa: BLE001 - a failed call leaves this answer unchecked, never the run
        return CitationCheck(error=f"the judge call failed: {type(exc).__name__}")
    return parse_reply(raw, set(passages))


def check_run(todo: Sequence[tuple[str, int, str, str, dict[int, str]]], ask: Ask, *, workers: int = 4,
              guard: Callable[[], str | None] | None = None,
              progress: Callable[[int, int], None] | None = None) -> dict[tuple[str, int], CitationCheck]:
    """Check many answers: (qid, repeat, question, answer, passages by reference number). `guard` returns a reason
    to stop (a token cap), or None."""
    out: dict[tuple[str, int], CitationCheck] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {}
        for qid, repeat, question, answer, passages in todo:
            try:
                if guard and guard():
                    break
            except permission.EvalPermissionError:  # Stop, the permission or a limit: the rest is not checked
                break
            futures[pool.submit(check_answer, ask, question, answer, passages)] = (qid, repeat)
        for fut in as_completed(futures):
            out[futures[fut]] = fut.result()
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
