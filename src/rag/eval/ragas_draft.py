"""RAGAS as a second question writer (an optional extra: `pip install -e ".[ragas]"`).

RAGAS's test-set generator builds a "knowledge graph" of the chosen passages (a summary, themes and named things for
each, then links between passages that share them) and writes questions from it: single-hop (one passage) and
multi-hop (several linked passages, which our own drafter rarely writes). Each comes with a free-text reference answer
and the passages it was written from.

This module runs in its OWN process (`python -m rag.eval.ragas_draft ARGS_FILE`), started by the drafting job, so the
server never loads RAGAS. It only WRITES: every question it prints goes back to the job, which turns it into our
format and puts it through exactly our checks (draft.from_ragas): grounded word for word, fair to score, not copied
from the text, answered back from the text, and then the owner's approval. The model is the drafter's (the saved
judge model when there is one), through the app's own provider code; its tokens are counted and printed.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from rag.eval.ragas_eval import emit, open_embedder

MAX_PASSAGES = 40  # the graph asks the model about every passage (about 4 calls each): the cost is mostly here
MIN_PASSAGE_CHARS = 300  # shorter passages (headings, captions) make poor questions
SPARE = 1.6  # RAGAS writes this many times the questions asked: some will not pass our checks
CALLS_PER_PASSAGE = 4
TOKENS_PER_GRAPH_CALL = 1_800
CALLS_PER_QUESTION = 3  # persona and scenario steps, then the question and its answer
TOKENS_PER_QUESTION_CALL = 2_500
SYSTEM = "Follow the instructions exactly. Reply with only what they ask for, in the format they ask for."


def pick(pieces: Sequence[dict[str, Any]], limit: int = MAX_PASSAGES) -> list[dict[str, Any]]:
    """Passages for the graph: long enough to hold a question, spread evenly over the chosen text (so a long document
    is not drafted only from its first pages)."""
    usable = [p for p in pieces if len(str(p.get("text", "")).strip()) >= MIN_PASSAGE_CHARS]
    if len(usable) <= limit:
        return usable
    step = len(usable) / limit
    return [usable[int(i * step)] for i in range(limit)]


def written(n: int) -> int:
    """How many questions RAGAS is asked for, to end with about `n` after our checks."""
    return max(1, math.ceil(n * SPARE))


def estimate(passages: int, n: int, check: bool) -> dict[str, Any]:
    """Model calls and tokens: the graph, RAGAS's writing, then our conversion and answer-back of each question."""
    asked = written(n)
    graph = passages * CALLS_PER_PASSAGE
    writing = asked * CALLS_PER_QUESTION
    ours = asked * (3 if check else 1)  # convert to our format; answer back from the text; compare with the key
    tokens = graph * TOKENS_PER_GRAPH_CALL + writing * TOKENS_PER_QUESTION_CALL + ours * 6_000
    calls = graph + writing + ours
    return {"calls": calls, "passages": passages, "written": asked,
            "tokens": {"low": int(tokens * 0.6), "mid": int(tokens), "high": int(tokens * 1.6)},
            "minutes": {"low": round(calls * 8 / 3 / 60, 1), "high": round(calls * 30 / 3 / 60, 1)}}


_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)


def make_llm(ask: Callable[[str, str], str]) -> Any:
    """RAGAS's older model interface (the one its test-set generator uses), answering through `ask`."""
    from langchain_core.outputs import Generation, LLMResult
    from ragas.llms.base import BaseRagasLLM

    class JudgeLLM(BaseRagasLLM):
        def generate_text(self, prompt: Any, n: int = 1, temperature: float = 0.01, stop: Any = None,
                          callbacks: Any = None) -> LLMResult:
            text = prompt.to_string() if hasattr(prompt, "to_string") else str(prompt)
            # a thinking model may put its reasoning in <think> tags: RAGAS's reader expects only the answer
            return LLMResult(generations=[[Generation(text=_THINK.sub("", ask(SYSTEM, text)).strip())
                                           for _ in range(max(1, n))]])

        async def agenerate_text(self, prompt: Any, n: int = 1, temperature: float | None = 0.01, stop: Any = None,
                                 callbacks: Any = None) -> LLMResult:
            return await asyncio.to_thread(self.generate_text, prompt, n, temperature or 0.01, stop, callbacks)

        def is_finished(self, response: LLMResult) -> bool:
            return True

    return JudgeLLM()


def make_embeddings(embed: Callable[[list[str]], list[list[float]]]) -> Any:
    """RAGAS's older embeddings interface, through the app's embedder."""
    from ragas.embeddings.base import BaseRagasEmbeddings
    from ragas.run_config import RunConfig

    class AppEmbeddings(BaseRagasEmbeddings):
        def __init__(self) -> None:
            super().__init__()
            self.set_run_config(RunConfig())  # RAGAS's own wrappers set this; its retry helper reads it

        def embed_query(self, text: str) -> list[float]:
            return embed([text])[0]

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return embed(list(texts))

        async def aembed_query(self, text: str) -> list[float]:
            return await asyncio.to_thread(self.embed_query, text)

        async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
            return await asyncio.to_thread(self.embed_documents, texts)

    return AppEmbeddings()


def where(exc: BaseException) -> str:
    """Where an error was raised (file:line of the last frames and the error's class), never its message."""
    import traceback

    frames = traceback.extract_tb(exc.__traceback__)[-3:]
    return " <- ".join(f"{f.filename.split('site-packages/')[-1].split('/src/')[-1]}:{f.lineno}"
                       for f in reversed(frames)) + f" ({type(exc).__name__})"


def cached(ask: Callable[[str, str], str], path: str | None) -> Callable[[str, str], str]:
    """With a cache file (for repeated test runs only): the same prompt gets the stored reply, no model call."""
    if not path:
        return ask
    import hashlib
    import threading

    file = Path(path)
    store: dict[str, str] = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    lock = threading.Lock()

    def ask_cached(system: str, user: str) -> str:
        key = hashlib.sha256(f"{system}\n\n{user}".encode()).hexdigest()
        with lock:
            if key in store:
                return store[key]
        reply = ask(system, user)
        with lock:
            store[key] = reply
            file.write_text(json.dumps(store), encoding="utf-8")
        return reply
    return ask_cached


def samples_of(testset: Any) -> list[dict[str, Any]]:
    """RAGAS's samples as plain records: question, reference answer, the passages it was written from, and which
    writer made it (single_hop_specific…, multi_hop_abstract…, multi_hop_specific…)."""
    out = []
    for s in getattr(testset, "samples", []):
        e = s.eval_sample
        q, ref = str(getattr(e, "user_input", "") or "").strip(), str(getattr(e, "reference", "") or "").strip()
        if q and ref:
            out.append({"question": q, "reference": ref, "contexts": [str(c) for c in (e.reference_contexts or [])],
                        "synthesizer": str(getattr(s, "synthesizer_name", "") or "")})
    return out


def run(args: dict[str, Any]) -> int:
    """`args`: data_dir, email, pieces [{text, file, section, page_start, page_end}], n, max_passages,
    check_permission. Prints {"type": "sample", ...} for each question written, progress with tokens, then done."""
    from langchain_core.documents import Document
    from ragas.run_config import RunConfig
    from ragas.testset import TestsetGenerator

    from rag.config import Settings
    from rag.eval.failures import explain
    from rag.eval.live_judge import open_judge

    settings = Settings(data_dir=Path(args["data_dir"]))
    chosen = pick(args.get("pieces") or [], int(args.get("max_passages") or MAX_PASSAGES))
    if len(chosen) < 2:
        emit(type="error", kind="other", text="the chosen files have too little text for RAGAS (it needs at least "
                                              "two passages of a few sentences)")
        return 2
    try:
        lj = open_judge(settings, args.get("email") or None, None, use_separate=True,
                        check_permission=bool(args.get("check_permission")))
    except Exception as exc:  # noqa: BLE001
        emit(type="error", kind="other", text=f"the model could not start: {str(exc)[:200]}")
        return 2
    embed, db = open_embedder(settings, args.get("email"))
    calls = {"n": 0}

    model = cached(lj.ask, args.get("cache"))

    def ask(system: str, user: str) -> str:
        reply = model(system, user)
        calls["n"] += 1
        if calls["n"] % 5 == 0:
            emit(type="progress", calls=calls["n"], tokens=lj.tokens)
        return reply

    docs = [Document(page_content=str(p["text"]), metadata={"file": p.get("file", ""), "section": p.get("section", ""),
                                                             "page_start": p.get("page_start")}) for p in chosen]
    emit(type="start", passages=len(chosen), asked=written(int(args["n"])), model=lj.name)
    code = 0
    try:
        gen = TestsetGenerator(llm=make_llm(ask), embedding_model=make_embeddings(embed))
        testset = gen.generate_with_chunks(docs, testset_size=written(int(args["n"])),
                                           run_config=RunConfig(max_workers=3, max_retries=2, timeout=300),
                                           raise_exceptions=False)
        samples = samples_of(testset)
        for s in samples:
            emit(type="sample", **s)
        emit(type="done", written=len(samples), tokens=lj.tokens, calls=calls["n"])
    except Exception as exc:  # noqa: BLE001 - never print the message: it could carry request details
        f = explain(exc)
        emit(type="error", kind=f.kind, text=f.text, tokens=lj.tokens, where=where(exc))
        code = 1
    finally:
        lj.close()
        db.close()
    return code


if __name__ == "__main__":
    raise SystemExit(run(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))))
