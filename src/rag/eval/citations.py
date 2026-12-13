"""Citation quality of an answer: ALCE's citation recall and precision (Gao et al., 2023, "Enabling Large Language
Models to Generate Text with Citations", arxiv.org/abs/2305.14627), judged by the judge model.

The answer is split into statements (sentences). The judge reads each statement with the passages it cites and says:

- whether the statement states something taken from the documents (a **claim**), or is only framing ("Here is what
  the documents say", "I could not find this in the documents"). Only claims are scored;
- whether the cited passages, together, **support** the claim (yes / partly / no). A claim with no citation is not
  supported;
- for each citation, whether the passage **helps**: it supports the claim on its own, or gives part of the support.

Then plain counting:

- **citation recall** = supported claims / claims (ALCE: the cited passages together entail the statement; "partly"
  does not count);
- **citation precision** = citations that help / citations on claims (ALCE: a citation is irrelevant when it neither
  supports the statement alone nor is needed with the others).

ALCE judged with an NLI model; an LLM judge is used here, as newer work does (NLI misses partial support). One judge
call per answer, only in evaluation runs. The cited passages are the ones the answer was given (stored with the answer
since citation version 1; for older runs they are found again in the index by file, page and snippet)."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

from rag.thinking import strip_thinking

VERSION = 2  # the grader id carries it (scores of another version are kept apart); 2: a citation covers its span
PASSAGE_CHARS = 6000  # a cited passage longer than this is cut for the judge (passages are ~500 tokens)
TOKENS_PER_ANSWER = 9000  # estimate before any run has measured it
_REF = re.compile(r"\[(\d{1,3})\]")
_SENT = re.compile(r"(?<![A-Z]\.[A-Z]\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<=[.!?])\s+(?=[A-Z0-9\"'“(])")
_FENCE = re.compile(r"```.*?```", re.S)
_MARK = re.compile(r"[*_`#>]+")

Ask = Callable[[str], str]
SYSTEM = "You check whether an answer's citations support its statements. Reply with JSON only."


def statements(answer: str) -> list[tuple[str, list[int]]]:
    """The answer's sentences with the reference numbers that cover each. A citation covers its span: the sentences
    since the previous citation on its line (one `[n]` closing a paragraph from one source covers the paragraph). A
    citation at the start of the next line or after the full stop ("... 2028. [3]") belongs to the sentence before it.
    Headings, code and empty lines are skipped; a sentence after the line's last citation stays uncited."""
    text = _FENCE.sub(" ", answer)
    out: list[tuple[str, list[int]]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or set(line) <= set("-|: "):
            continue
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line)
        start = len(out)
        for piece in _SENT.split(line):
            refs = [int(n) for n in _REF.findall(piece)]
            plain = " ".join(_MARK.sub(" ", _REF.sub(" ", piece)).split())
            if not re.search(r"[A-Za-z0-9]{2}", plain):
                if refs and out:  # a lone "[3]": it cites the sentence before
                    out[-1][1].extend(n for n in refs if n not in out[-1][1])
                continue
            out.append((plain, list(dict.fromkeys(refs))))
        span: list[int] = []  # the span rule, read from the line's end: an uncited sentence takes the next citation
        for i in range(len(out) - 1, start - 1, -1):
            if out[i][1]:
                span = out[i][1]
            elif span:
                out[i] = (out[i][0], list(span))
    return out


def build_prompt(question: str, items: Sequence[tuple[str, list[int]]], passages: dict[int, str]) -> str:
    cited = sorted({n for _, refs in items for n in refs if n in passages})
    shown = "\n\n".join(f"[{n}]\n{passages[n][:PASSAGE_CHARS]}" for n in cited) or "(none)"
    lines = "\n".join(f"{i}. {text}  (cites: {', '.join(f'[{n}]' for n in refs) or 'nothing'})"
                      for i, (text, refs) in enumerate(items, start=1))
    return f"""You check the citations of an answer, as in the ALCE benchmark. Judge only from the passages shown.

Question: {question}

Passages the answer cites:
{shown}

Statements of the answer, each with what it cites:
{lines}

For each statement decide:
- "claim": true if it states something taken from the documents (a fact, number, rule, date, name or description);
  false if it only frames the answer ("Here is what the documents say"), says something was not found, asks the
  reader something, or only repeats the question.
- "supported" (claims only): "yes" if the passages it cites, taken together, fully support it; "partly" if they
  support only part of it; "no" if they do not support it or it cites nothing. Wording may differ: judge meaning.
- "helps": for each passage it cites, true if that passage supports the statement on its own or provides part of the
  support; false if it is irrelevant to the statement.

Reply with JSON only:
{{"statements": [{{"i": 1, "claim": true, "supported": "yes", "helps": {{"2": true}}}}]}}"""


@dataclass
class CitationCheck:
    statements: list[dict[str, Any]] = field(default_factory=list)  # {text, refs, claim, supported, helps}
    error: str = ""

    def scores(self) -> dict[str, Any]:
        claims = [s for s in self.statements if s.get("claim")]
        cites = [(s, n) for s in claims for n in s["refs"]]
        helped = sum(bool((s.get("helps") or {}).get(str(n))) for s, n in cites)
        return {
            "claims": len(claims), "supported": sum(s.get("supported") == "yes" for s in claims),
            "partly": sum(s.get("supported") == "partly" for s in claims),
            "uncited": sum(not s["refs"] for s in claims),
            "citations": len(cites), "helpful": helped,
            "recall": round(sum(s.get("supported") == "yes" for s in claims) / len(claims), 4) if claims else None,
            "precision": round(helped / len(cites), 4) if cites else None,
        }

    def as_json(self) -> dict[str, Any]:
        return {"version": VERSION, "statements": self.statements, "scores": self.scores(), "error": self.error}


def parse_reply(raw: str, items: Sequence[tuple[str, list[int]]], known: set[int]) -> CitationCheck:
    text = strip_thinking(raw).strip()
    start, end = text.find("{"), text.rfind("}")
    try:
        data = json.loads(text[start:end + 1]) if start >= 0 else None
    except ValueError:
        data = None
    if not isinstance(data, dict) or not isinstance(data.get("statements"), list):
        return CitationCheck(error="the judge's reply was not the expected JSON")
    by_i = {int(s.get("i", 0)): s for s in data.get("statements", []) if isinstance(s, dict)}
    out = []
    for i, (sentence, refs) in enumerate(items, start=1):
        got = by_i.get(i, {})
        claim = bool(got.get("claim", True))
        supported = str(got.get("supported", "no")).lower() if refs else "no"
        if supported not in ("yes", "partly", "no"):
            supported = "no"
        helps = {str(n): bool((got.get("helps") or {}).get(str(n))) for n in refs}
        # a number the answer cites that it was never given cannot help (renumbering normally drops these)
        for n in refs:
            if n not in known:
                helps[str(n)] = False
        out.append({"text": sentence, "refs": refs, "claim": claim, "supported": supported if claim else None,
                    "helps": helps})
    missing = sum(i not in by_i for i in range(1, len(items) + 1))
    return CitationCheck(out, f"the judge skipped {missing} statement(s)" if missing else "")


def check_answer(ask: Ask, question: str, answer: str, passages: dict[int, str]) -> CitationCheck:
    items = statements(answer)
    if not items:
        return CitationCheck()
    try:
        raw = ask(build_prompt(question, items, passages))
    except Exception as exc:  # noqa: BLE001 - a failed call leaves this answer unchecked, never the run
        return CitationCheck(error=f"the judge call failed: {type(exc).__name__}")
    return parse_reply(raw, items, set(passages))


def check_run(todo: Sequence[tuple[str, int, str, str, dict[int, str]]], ask: Ask, *, workers: int = 4,
              guard: Callable[[], str | None] | None = None,
              progress: Callable[[int, int], None] | None = None) -> dict[tuple[str, int], CitationCheck]:
    """Check many answers: (qid, repeat, question, answer, passages by reference number). `guard` returns a reason
    to stop (a token cap), or None."""
    out: dict[tuple[str, int], CitationCheck] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {}
        for qid, repeat, question, answer, passages in todo:
            if guard and guard():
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
    supported = sum(s.get("supported", 0) for s in scores)
    helpful = sum(s.get("helpful", 0) for s in scores)
    return {"answers": len(checked), "claims": claims, "supported": supported,
            "partly": sum(s.get("partly", 0) for s in scores), "uncited": sum(s.get("uncited", 0) for s in scores),
            "citations": cites, "helpful": helpful,
            "recall": round(supported / claims, 4) if claims else None,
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
