"""RAGAS scores for a stored run (an optional extra: `pip install -e ".[ragas]"`).

RAGAS (github.com/explodinggradients/ragas) grades RAG answers with a model. We use it for what our own scoring does
not measure, beside it, never instead of it:

  faithfulness         share of the answer's claims that the passages it was given support (made-up content)
  answer_relevancy     does the answer address the question (questions generated back from the answer, compared with
                       the real one by embedding similarity)
  factual_correctness  share of the expected answer's facts that the answer states (RAGAS's claim splitting and
                       checking prompts; the question is given with the expected answer, see `expected_facts`)
  context_recall       share of the expected answer's claims found in the passages given (optional)
  context_precision    were the passages given useful, ranked (optional: one model call per passage, so it costs most)

Our measured search scores (eval/retrieval.py) stay the main retrieval numbers: RAGAS's context scores are a model's
opinion, shown as a second one. Not-in-the-document questions are not RAGAS-scored (a refusal has no claims to check).

This module runs in its OWN process, started by the Evals page (`python -m rag.eval.ragas_eval '<json>'`), so the
server never loads RAGAS (about 175 MB and 5 s). It reads the run's answers, rebuilds the passages each answer was
given from the chunk ids its lookups recorded, grades through the saved judge model with the app's own provider code
(its tokens are counted, the run's limits apply) and the app's embedder, and stores the scores beside the answers.
Progress goes to stdout, one JSON object per line; the parent stops the process to cancel.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import math
import re
import sys
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag.eval import citations
from rag.thinking import strip_thinking

METRICS = ("faithfulness", "answer_relevancy", "factual_correctness", "context_recall", "context_precision")
DEFAULT_METRICS = METRICS[:3]
LABELS = {
    "faithfulness": "Faithfulness (no made-up content)",
    "answer_relevancy": "Answer relevancy",
    "factual_correctness": "Factual correctness (expected facts given)",
    "context_recall": "Context recall (RAGAS)",
    "context_precision": "Context precision (RAGAS)",
}
# part of the grader id: scores of another version are kept apart. 2: passages carry their document, section and
# pages (as the assistant saw them); factual correctness = expected facts covered, judged with the question
# 3: citation markers ("[1]", "[2, 3]") are taken out of the answer, and bracketed asides out of the expected answer
# 4: an answer is graded against every passage it was given, with no cap (the answer's own lookup and size limits
#    bound them): a cap of 30 cut off the last parts of a many-part message and made true claims look unsupported
#    (Multi-Questions mq-08), and context precision looked at only the first 10 passages
VERSION = 4
SKIP_KINDS = ("abstain",)
TOKENS_PER_ANSWER = 25_000  # estimate for the default metrics until scored runs give a real average


def available() -> bool:
    """RAGAS is installed (checked without importing it)."""
    return importlib.util.find_spec("ragas") is not None


def check_metrics(names: Sequence[str]) -> list[str]:
    wrong = [n for n in names if n not in METRICS]
    if wrong:
        raise ValueError(f"unknown RAGAS metric(s): {', '.join(wrong)}")
    return list(dict.fromkeys(names)) or list(DEFAULT_METRICS)


def grader_id(judge_name: str) -> str:
    return f"{judge_name}|ragas{VERSION}"


def contexts_of(retrieval: dict[str, Any] | None, text_of: dict[str, str]) -> list[str]:
    """The passages one answer was given, in order, without repeats: every search's returned passages, then what the
    read tools returned."""
    if not retrieval:
        return []
    ids: list[str] = []
    for s in retrieval.get("searches", []):
        ids.extend(s.get("returned", []))
    ids.extend(retrieval.get("read", []))
    seen: set[str] = set()
    out: list[str] = []
    for cid in ids:
        if cid in seen or cid not in text_of:
            continue
        seen.add(cid)
        out.append(text_of[cid])
    return out


# ------------------------------------------------------------------------------------------------ the model
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def parse_object(reply: str) -> Any:
    """The JSON object (or list) in a model's reply: thinking and code fences are dropped, the first value that
    parses is taken."""
    text = strip_thinking(reply).strip()
    fenced = _FENCE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                return dec.raw_decode(text[i:])[0]
            except ValueError:
                continue
    raise ValueError("no JSON in the reply")


SYSTEM = ("You are a careful, strict evaluator. Reply with ONE JSON object that matches this JSON schema, and nothing "
          "else (no explanation, no code fence):\n{schema}")


def make_llm(ask: Callable[[str, str], str]) -> Any:
    """A RAGAS model that answers through `ask(system, user)`: our judge, with its tokens counted."""
    from pydantic import BaseModel, ValidationError
    from ragas.llms.base import InstructorBaseRagasLLM

    class JudgeLLM(InstructorBaseRagasLLM):
        def generate(self, prompt: str, response_model: type[Any]) -> Any:
            assert issubclass(response_model, BaseModel)
            system = SYSTEM.format(schema=json.dumps(response_model.model_json_schema()))
            reply = ask(system, prompt)
            try:
                return response_model.model_validate(parse_object(reply))
            except (ValueError, ValidationError) as exc:  # once more, saying what was wrong
                again = ask(system, f"{prompt}\n\nYour previous reply could not be used ({type(exc).__name__}: "
                                    f"{str(exc)[:300]}). Reply again with only the JSON object.")
                return response_model.model_validate(parse_object(again))

        async def agenerate(self, prompt: str, response_model: type[Any]) -> Any:
            return await asyncio.to_thread(self.generate, prompt, response_model)

    return JudgeLLM()


def make_embeddings(embed: Callable[[list[str]], list[list[float]]]) -> Any:
    """RAGAS embeddings through the app's embedder (`embed` takes texts, returns vectors)."""
    from ragas.embeddings.base import BaseRagasEmbedding

    class AppEmbeddings(BaseRagasEmbedding):
        def embed_text(self, text: str, **kwargs: Any) -> list[float]:
            return embed([text])[0]

        async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
            return await asyncio.to_thread(self.embed_text, text)

        def embed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
            return embed(list(texts))

        async def aembed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
            return await asyncio.to_thread(self.embed_texts, texts)

    return AppEmbeddings()


# ------------------------------------------------------------------------------------------------ scoring
@dataclass
class Sample:
    question: str
    answer: str
    contexts: list[str]
    reference: str  # the expected answer ("" when the question has none)


class Fatal(Exception):
    """A failure every further call would repeat (wrong key, no credit): the scoring stops."""


def _num(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else round(f, 4)


async def score_sample(s: Sample, metrics: Sequence[str], llm: Any, embeddings: Any = None) -> dict[str, Any]:
    """RAGAS scores of one answer. A metric that cannot be computed (no passages, no expected answer) is left out
    with the reason; one that fails is recorded as failed, and a failure that would repeat stops everything."""
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecisionWithReference,
        ContextRecall,
        FactualCorrectness,
        Faithfulness,
    )

    from rag.eval.failures import explain

    out: dict[str, Any] = {"version": VERSION, "scores": {}, "skipped": {}, "failed": {}, "contexts": len(s.contexts)}
    for name in metrics:
        if name in ("faithfulness", "context_recall", "context_precision") and not s.contexts:
            out["skipped"][name] = "the answer was given no passages"
            continue
        if name in ("factual_correctness", "context_recall", "context_precision") and not s.reference.strip():
            out["skipped"][name] = "the question has no expected answer"
            continue
        if name == "answer_relevancy" and embeddings is None:
            out["skipped"][name] = "no embedder"
            continue
        try:
            if name == "faithfulness":
                # the steps of RAGAS's own metric, kept apart so the unsupported claims can be shown
                m = Faithfulness(llm=llm)
                statements = await m._create_statements(s.question, s.answer)
                if not statements:
                    out["skipped"][name] = "no claims found in the answer"
                    continue
                verdicts = await m._create_verdicts(statements, "\n".join(s.contexts))
                out["scores"][name] = _num(m._compute_score(verdicts))
                out["claims"] = len(verdicts.statements)
                out["unsupported"] = [{"claim": v.statement[:400], "why": v.reason[:300]}
                                      for v in verdicts.statements if not v.verdict][:12]
            elif name == "answer_relevancy":
                r = await AnswerRelevancy(llm=llm, embeddings=embeddings).ascore(user_input=s.question,
                                                                                 response=s.answer)
                out["scores"][name] = _num(r.value)
            elif name == "factual_correctness":
                score, missing, total = await expected_facts(FactualCorrectness(llm=llm), s)
                if score is None:
                    out["skipped"][name] = "no facts found in the expected answer"
                    continue
                out["scores"][name] = score
                out["expected_facts"] = total
                out["missing"] = missing
            elif name == "context_recall":
                r = await ContextRecall(llm=llm).ascore(user_input=s.question, retrieved_contexts=s.contexts,
                                                        reference=s.reference)
                out["scores"][name] = _num(r.value)
            elif name == "context_precision":
                r = await ContextPrecisionWithReference(llm=llm).ascore(
                    user_input=s.question, reference=s.reference,
                    retrieved_contexts=s.contexts)
                out["scores"][name] = _num(r.value)
        except Exception as exc:
            f = explain(exc)
            if f.kind in ("key", "quota"):
                raise Fatal(f.text) from exc
            out["failed"][name] = f.kind
    return out


async def expected_facts(m: Any, s: Sample) -> tuple[float | None, list[dict[str, str]], int]:
    """(share of the expected answer's facts that the answer states, the missing ones, how many facts).

    RAGAS's own factual correctness (F1 of the answer's claims against the expected answer's) does not fit our sets:
    1. our expected answers are short ("No later than 2028.", "MEASURE 2.8"): split alone they lose their subject,
       and the metric never sees the question, so a correct answer's claims are judged "not in the reference" (an
       answer starting with the exact expected words scored 0);
    2. its precision half marks every correct, sourced detail the answer adds as a false claim (made-up detail is
       what faithfulness measures, against the passages).
    So: the expected answer is split into facts WITH the question, and each fact is checked against the answer
    (with the question), using RAGAS's prompts. Only coverage is measured."""
    claims = await m._decompose_claims(f"Question: {s.question}\nAnswer: {s.reference}")
    if not claims:
        return None, [], 0
    verdicts = await m._verify_claims(claims, f"Question: {s.question}\nAnswer: {s.answer}")
    got = verdicts.statements
    if not got:
        return None, [], 0
    missing = [{"claim": v.statement[:400], "why": v.reason[:300]} for v in got if not v.verdict][:12]
    return round(sum(1 for v in got if v.verdict) / len(got), 4), missing, len(got)


def passage_text(title: str, section: tuple[str, ...], page_start: int | None, page_end: int | None,
                 text: str) -> str:
    """A passage as the assistant saw it: with its document, section and pages, so an answer that names them
    ("§1.2.3 Framing Risk", "page 12") is not marked unsupported."""
    head = [f"Document: {title}"] if title else []
    if section:
        head.append("Section: " + " > ".join(section))
    if page_start:
        head.append(f"Page {page_start}" if not page_end or page_end == page_start
                    else f"Pages {page_start}-{page_end}")
    return ("\n".join(head) + "\n\n" + text) if head else text


_CITE = re.compile(r"\s*\[\d+(?:\s*[,;–-]\s*\d+)*\](?:\s*\[\d+(?:\s*[,;–-]\s*\d+)*\])*")
_ASIDE = re.compile(r"\s*\([^()]*\)")


def clean_answer(text: str) -> str:
    """The answer without its citation markers: RAGAS's checker reads "[1]" as a claim about a source it cannot see
    ("the context does not identify a citation [1]") and marks a correct sentence unsupported."""
    return _CITE.sub("", text).strip()


def core_expected(text: str) -> str:
    """The expected answer without bracketed asides. In our sets a bracket holds a side note ("MEASURE 2.8 (not
    MEASURE 2.7, which is security)"), another wording ("Robustness (or generalizability)") or an expansion; a good
    answer need not repeat it, so it is not a fact to find. The judge and the reports still see it whole."""
    core = _ASIDE.sub("", text)
    core = re.sub(r"\s+([.,;:])", r"\1", core).strip()
    return core or text.strip()


def summarize(scored: dict[tuple[str, int], dict[str, Any]]) -> dict[str, Any] | None:
    """Mean of each metric over the answers that have it."""
    if not scored:
        return None
    means: dict[str, Any] = {}
    for name in METRICS:
        vals = [d["scores"][name] for d in scored.values() if d.get("scores", {}).get(name) is not None]
        failed = sum(1 for d in scored.values() if name in d.get("failed", {}))
        if vals or failed:
            means[name] = {"mean": round(sum(vals) / len(vals), 4) if vals else None, "n": len(vals),
                           "failed": failed, "label": LABELS[name]}
    return {"metrics": means, "answers": len(scored), "order": [m for m in METRICS if m in means]}


# ------------------------------------------------------------------------------------------------ the process
def emit(**fields: Any) -> None:
    print(json.dumps(fields), flush=True)


class CountingEmbed:
    """The app's embedder as texts -> vectors, with the person's own saved Voyage key, counting the Voyage tokens it
    uses (`tokens`): they are reported with the process's model tokens and booked in the spend ledger's detail."""

    def __init__(self, embed: Callable[[list[str]], list[list[float]]]) -> None:
        self._embed, self._lock, self.tokens = embed, threading.Lock(), 0

    def __call__(self, texts: list[str]) -> list[list[float]]:
        from rag import usage

        with self._lock, usage.collecting() as used:
            out = self._embed(texts)
        self.tokens += int(used.get("embed_tokens", 0))
        return out


def open_embedder(settings: Any, email: str | None) -> tuple[CountingEmbed, Any]:
    """(the app's embedder, counting its tokens, with the person's own saved Voyage key; the database to close)."""
    from rag import credentials
    from rag.api.db import AppDB
    from rag.api.settings import SettingsService
    from rag.api.vault import load_box
    from rag.app import build_embedder

    db = AppDB(settings.data_dir / "app.db")
    prefs = SettingsService(db, load_box(settings.settings_key, settings.data_dir), settings)
    effective = settings.model_copy(update=prefs.workspace_overrides())
    user = db.run_as(email)
    if user is None or user.disabled:
        db.close()
        raise ValueError("no such active account to embed as")
    creds = prefs.service_credentials(user.id)
    embedder = build_embedder(effective, deferred=True)

    def embed_texts(texts: list[str]) -> list[list[float]]:
        with credentials.using(creds):
            return [list(v) for v in embedder.embed_documents(texts)]
    return CountingEmbed(embed_texts), db


def run(args: dict[str, Any]) -> int:
    """Score one stored run. `args`: run_id, data_dir, email, judge {mode, effort}, metrics, workers,
    check_permission. Writes progress lines; returns the exit code."""
    from rag.app import open_store
    from rag.config import Settings
    from rag.eval import qsets
    from rag.eval.failures import explain
    from rag.eval.live_judge import judge_choice, open_judge
    from rag.eval.results import AdminStore, store_path

    data_dir = Path(args["data_dir"])
    settings = Settings(data_dir=data_dir)
    metrics = check_metrics(args.get("metrics") or [])
    store = AdminStore(store_path(data_dir))
    run_id = str(args["run_id"])
    meta = store.run(run_id)
    if meta is None:
        emit(type="error", kind="other", text="there is no such run")
        return 2
    questions = qsets.questions_by_id(store, meta["set"])
    tables = qsets.table_question_ids(store, meta["set"])  # RAGAS's metrics read passages; table answers query rows
    todo = [r for r in store.answers(run_id)
            if r.verdict != "error" and r.answer.strip() and r.kind not in SKIP_KINDS
            and not citations.from_tables(r.qid, r.sources, tables)]
    man_store = open_store(settings)  # SQLite or Postgres, as the app saves passages
    manifest = man_store.manifest
    text_of: dict[str, str] = {}
    try:
        for doc_id in manifest.doc_ids():
            found_doc = manifest.get_doc(doc_id)
            if not found_doc:
                continue
            for c in manifest.chunks(doc_id):
                text_of[c.chunk_id] = passage_text(found_doc[0].title, tuple(c.section_path), c.page_start,
                                                   c.page_end, c.text)
    finally:
        man_store.close()
    judge = args.get("judge") or {}
    try:
        model, separate = judge_choice(judge)  # the run's own judge choice, a named model included
        lj = open_judge(settings, args.get("email") or None, model, use_separate=separate,
                        check_permission=bool(args.get("check_permission")), effort=judge.get("effort") or None)
    except Exception as exc:
        emit(type="error", kind="other", text=f"the grader could not start: {str(exc)[:200]}")
        return 2
    try:
        embed_fn, db = open_embedder(settings, args.get("email")) if "answer_relevancy" in metrics else (None, None)
    except ValueError as exc:
        lj.close()
        emit(type="error", kind="other", text=f"the grader could not start: {str(exc)[:200]}")
        return 2

    llm = make_llm(lj.ask)
    emb = make_embeddings(embed_fn) if embed_fn else None
    grader = grader_id(lj.judge_id_name)
    emit(type="start", total=len(todo), grader=grader, metrics=metrics)
    state: dict[str, Any] = {"done": 0, "stop": ""}

    async def one(sem: asyncio.Semaphore, rec: Any) -> None:
        async with sem:
            if state["stop"]:
                return
            q = questions.get(rec.qid)
            sample = Sample(rec.question, clean_answer(rec.answer), contexts_of(rec.retrieval, text_of),
                            core_expected(q.expected) if q and q.expected else "")
            try:
                data = await score_sample(sample, metrics, llm, emb)
            except Fatal as exc:
                state["stop"] = str(exc)
                return
            store.put_ragas(run_id, rec.qid, rec.repeat, grader, data)
            state["done"] += 1
            emit(type="progress", done=state["done"], total=len(todo), tokens=lj.tokens,
                 embed_tokens=embed_fn.tokens if embed_fn else 0,
                 input_tokens=lj.used["input_tokens"], output_tokens=lj.used["output_tokens"])

    async def main() -> None:
        sem = asyncio.Semaphore(max(1, min(8, int(args.get("workers") or 3))))
        await asyncio.gather(*(one(sem, r) for r in todo))

    code = 0
    try:
        asyncio.run(main())
        if state["stop"]:
            emit(type="error", kind="key", text=state["stop"])
            code = 1
        else:
            emit(type="done", done=state["done"], total=len(todo), tokens=lj.tokens, grader=grader,
                 embed_tokens=embed_fn.tokens if embed_fn else 0)
    except Exception as exc:
        emit(type="error", kind=explain(exc).kind, text=explain(exc).text)
        code = 1
    finally:
        lj.close()
        store.close()
        if db is not None:
            db.close()
    return code


if __name__ == "__main__":
    raise SystemExit(run(json.loads(sys.argv[1])))
