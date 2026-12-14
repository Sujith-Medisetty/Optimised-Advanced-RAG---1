"""Load test (to-do 19), no keys: several people chat at once with the real web server over HTTP, with a stand-in
chat model and stand-in embeddings, so no provider is called and nothing is spent.

What it proves: everyone gets an answer (a person past the server's limit of chats at once is told "busy" and tries
again a moment later, as the page lets them), answers never cross between people, nobody's private file reaches
another person's answer or even the model, every answered chat is stored, and the server logs no error. What it
measures: time to the first words and to the whole answer (median, slowest 5%), answers per minute, "busy" replies.

The model's own time is simulated (`model_seconds` per model call, two calls per answer), so the times are the app's
own (threads, database, search, streaming) plus that wait. A real provider's time comes on top: the Evals page
measures it on real answers. Embeddings are a hashing stand-in and reranking is lexical, so search costs nothing.

Run the big one with `scripts/load_test.py`; `tests/test_load.py` runs a small one in the regression check."""

from __future__ import annotations

import io
import json
import logging
import random
import re
import resource
import socket
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx
from langchain_core.language_models.chat_models import BaseChatModel, generate_from_stream
from langchain_core.messages import AIMessageChunk, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult

from rag.config import Settings

MARK = re.compile(r"\bLT-u\d+-m\d+\b")  # the marker in each question: whose question, which message
PRIVATE = re.compile(r"\bPRIVATE-u\d+\b")  # the marker in each person's private file
HEADERS = {"X-Requested-With": "rag-ui"}
TOPICS = ("refund policy and returns", "shipping times and delays", "warranty claims", "data retention",
          "travel expenses", "onboarding training", "security incidents", "supplier contracts", "office access",
          "holiday leave")


class StandIn(BaseChatModel):
    """A chat model that needs no provider. With no lookup result since the person's last message it asks for one
    search; with one it answers "Answer for <the question's marker> [1]", and lists every private-file marker it was
    shown ("Seen: ..."), so a leak shows even when it is not cited. Each reply first waits `seconds`, like a
    provider's time to answer."""

    seconds: float = 0.5
    model: str = "stand-in"

    @property
    def _llm_type(self) -> str:
        return "stand-in"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None,
                  **kwargs: Any) -> ChatResult:
        return generate_from_stream(self._stream(messages, stop, run_manager, **kwargs))

    def _stream(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None,
                **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        time.sleep(self.seconds)
        last = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=-1)
        asked = str(messages[last].content) if last >= 0 else ""
        results = [str(m.content) for m in messages[last + 1:] if isinstance(m, ToolMessage)]
        usage = {"input_tokens": 1000, "output_tokens": 50, "total_tokens": 1050}
        if not results:
            question = asked.split("\n")[0]
            yield ChatGenerationChunk(message=AIMessageChunk(
                content="", usage_metadata=usage,  # type: ignore[arg-type]
                tool_call_chunks=[{"name": "search_docs", "args": json.dumps({"query": question}), "id": "call_1",
                                   "index": 0, "type": "tool_call_chunk"}]))
            return
        marks = MARK.findall(asked)
        seen = sorted(set(PRIVATE.findall("\n".join(results))))
        text = f"Answer for {marks[-1] if marks else 'no marker'} [1]. Seen: {', '.join(seen) or 'none'}."
        half = len(text) // 2
        yield ChatGenerationChunk(message=AIMessageChunk(content=text[:half]))
        yield ChatGenerationChunk(message=AIMessageChunk(content=text[half:], usage_metadata=usage))  # type: ignore[arg-type]


@dataclass
class Turn:
    person: int
    message: int
    ok: bool = False
    busy_replies: int = 0  # "the assistant is busy" replies before this message got in
    first_words_s: float | None = None
    answer_s: float | None = None  # from the request that got in to the whole answer
    waited_s: float | None = None  # from first pressing send to the whole answer, "busy" replies included
    crossed: bool = False  # the answer is for someone else's question
    leaked: list[str] = field(default_factory=list)  # other people's private markers the model was shown
    own_seen: bool = False  # the person's own private file was found for them (private files are searchable)
    error: str = ""


@dataclass
class Report:
    people: int
    messages: int
    model_seconds: float
    library_files: int
    library_passages: int
    index_seconds: float
    answered: int = 0
    expected: int = 0
    busy_replies: int = 0
    errors: list[str] = field(default_factory=list)
    crossed: int = 0
    leaked: int = 0
    own_seen: int = 0
    stored_ok: bool = False
    server_errors: list[str] = field(default_factory=list)
    first_words_s: dict[str, float] = field(default_factory=dict)  # median, p95, max
    answer_s: dict[str, float] = field(default_factory=dict)
    waited_s: dict[str, float] = field(default_factory=dict)
    answers_per_minute: float = 0.0
    seconds: float = 0.0
    peak_memory_mb: float = 0.0

    @property
    def passed(self) -> bool:
        return (self.answered == self.expected and not self.errors and not self.crossed and not self.leaked
                and self.stored_ok and not self.server_errors)

    def lines(self) -> list[str]:
        f, a, w = self.first_words_s, self.answer_s, self.waited_s
        return [
            f"Load test: {self.people} people x {self.messages} messages, stand-in model "
            f"({self.model_seconds:g} s a call), library of {self.library_files} files "
            f"({self.library_passages} passages, indexed in {self.index_seconds:.0f} s)",
            f"  answered {self.answered} of {self.expected}; 'busy' replies {self.busy_replies} (each tried again)",
            f"  first words: median {f.get('median', 0):.2f} s, slowest 5% {f.get('p95', 0):.2f} s, "
            f"max {f.get('max', 0):.2f} s",
            f"  whole answer: median {a.get('median', 0):.2f} s, slowest 5% {a.get('p95', 0):.2f} s, "
            f"max {a.get('max', 0):.2f} s",
            f"  from pressing send, 'busy' replies included: median {w.get('median', 0):.2f} s, "
            f"slowest 5% {w.get('p95', 0):.2f} s, max {w.get('max', 0):.2f} s",
            f"  {self.answers_per_minute:.0f} answers a minute; {self.seconds:.0f} s in all; "
            f"peak memory {self.peak_memory_mb:.0f} MB",
            f"  crossed answers {self.crossed}, private files reaching another person {self.leaked}, "
            f"own private file found {self.own_seen} times, every chat stored: {'yes' if self.stored_ok else 'NO'}",
            f"  errors {len(self.errors)}, server errors {len(self.server_errors)}",
            *(f"    - {e}" for e in (self.errors + self.server_errors)[:10]),
            f"  RESULT: {'PASS' if self.passed else 'FAIL'}",
        ]

    def to_json(self) -> dict[str, Any]:
        return {**asdict(self), "passed": self.passed}


def load_settings_for(data_dir: Path, qdrant_url: str, collection: str) -> Settings:
    """Settings for a load test: its own data folder and index collection, hashing embeddings, lexical reranking,
    and never the person's `.env` (no key is read)."""
    return Settings(_env_file=None, data_dir=data_dir, embedder="hashing", hashing_dimension=128,  # type: ignore[call-arg]
                    reranker="lexical", index_backend="qdrant", qdrant_url=qdrant_url, qdrant_collection=collection)


def _library_text(i: int) -> str:
    rnd = random.Random(i)
    topic = TOPICS[i % len(TOPICS)]
    paras = [f"# Company handbook {i}: {topic}", ""]
    for p in range(12):
        days, pct, n = rnd.randint(2, 90), rnd.randint(1, 60), rnd.randint(3, 400)
        paras.append(f"## Section {p + 1}\nUnder the {topic} rules of unit {i}, requests are handled within {days} "
                     f"days. About {pct}% of cases need a manager's review, and each team keeps a log of up to {n} "
                     f"entries. Staff check the {topic} guidance before acting and record what they decided.\n")
    return "\n".join(paras)


def _private_text(person: int) -> str:
    """A private file that matches every test question closely, so a permission failure would surely show."""
    lines = [f"# My notes PRIVATE-u{person}", f"Code word PRIVATE-u{person}. Only I should ever see this file.", ""]
    lines += [f"What do the rules say about {topic}? My notes PRIVATE-u{person} on the {topic} rules."
              for topic in TOPICS]
    return "\n".join(lines) + "\n"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _stats(values: list[float]) -> dict[str, float]:
    from rag.eval.results import percentile

    if not values:
        return {}
    ordered = sorted(values)
    return {"median": round(percentile(ordered, 0.5), 3), "p95": round(percentile(ordered, 0.95), 3),
            "max": round(ordered[-1], 3)}


class _Errors(logging.Handler):
    """Every error the server logs while the test runs."""

    def __init__(self) -> None:
        super().__init__(logging.ERROR)
        self.seen: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.seen.append(f"{record.name}: {record.getMessage()[:200]}")


def _sign_in(base: str, email: str, password: str) -> httpx.Client:
    client = httpx.Client(base_url=base, headers=HEADERS, timeout=120)
    r = client.post("/api/auth/login", json={"email": email, "password": password})
    r.raise_for_status()
    return client


def _ask(client: httpx.Client, turn: Turn, text: str, conv: str | None, rnd: random.Random) -> str | None:
    """Send one message (trying again after a "busy" reply, as a person would) and check the answer."""
    body: dict[str, Any] = {"message": text, **({"conversation_id": conv} if conv else {})}
    pressed = time.monotonic()
    for _ in range(40):
        started = time.monotonic()
        with client.stream("POST", "/api/chat", json=body) as r:
            if r.status_code == 429:
                r.read()
                turn.busy_replies += 1
                time.sleep(rnd.uniform(0.5, 1.5))
                continue
            if r.status_code != 200:
                turn.error = f"person {turn.person} message {turn.message}: HTTP {r.status_code} {r.read()[:150]!r}"
                return conv
            final: dict[str, Any] | None = None
            for line in r.iter_lines():
                if not line.startswith("data: "):
                    continue
                ev = json.loads(line[6:])
                if ev["type"] == "conversation":
                    conv = ev["id"]
                elif ev["type"] == "delta" and turn.first_words_s is None:
                    turn.first_words_s = time.monotonic() - started
                elif ev["type"] == "final":
                    final = ev
                elif ev["type"] == "error":
                    turn.error = f"person {turn.person} message {turn.message}: {ev.get('message', '')[:150]}"
            turn.answer_s = time.monotonic() - started
            turn.waited_s = time.monotonic() - pressed
        if final is None:
            turn.error = turn.error or f"person {turn.person} message {turn.message}: no answer"
            return conv
        answer = str(final.get("text", ""))
        mine = f"LT-u{turn.person}-m{turn.message}"
        turn.crossed = MARK.findall(answer) != [mine]
        seen = PRIVATE.findall(answer + json.dumps(final.get("sources", [])))
        turn.leaked = [m for m in seen if m != f"PRIVATE-u{turn.person}"]
        turn.own_seen = f"PRIVATE-u{turn.person}" in seen
        turn.ok = not turn.crossed and not turn.leaked
        return conv
    turn.error = f"person {turn.person} message {turn.message}: still busy after 40 tries"
    return conv


def run(settings: Settings, *, people: int = 10, messages: int = 3, model_seconds: float = 0.5,
        think: tuple[float, float] = (0.5, 2.0), library: int = 100, seed: int = 7,
        private_space: str = "personal") -> Report:
    """Start the web server on a free port with a stand-in model, fill a library (`library` company files, one
    private file per person), then let `people` members chat at once, `messages` each: the first message of every
    person at the same moment (the worst case), then each after a pause of `think` seconds; every second message
    continues the chat before it (a follow-up). Returns the report; nothing is kept but the data folder given.
    `private_space="company"` shares the "private" files on purpose: the leak check must then fail (its own test)."""
    import uvicorn

    from rag.api import auth
    from rag.api.server import create_app
    from rag.app import build_app

    started_all = time.monotonic()
    rag = build_app(settings)
    api = create_app(settings, rag=rag, llm=StandIn(seconds=model_seconds))
    errors = _Errors()
    logging.getLogger().addHandler(errors)
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(api, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(200):
            if server.started:
                break
            time.sleep(0.05)
        ctx = api.state.ctx
        ctx.agent.cfg.auto_title = False  # naming a chat is one more model call; not what is measured here
        ctx.db.add_user("admin@load.test", "Admin", auth.hash_password("admin-pass-1"), "admin")
        for p in range(people):
            ctx.db.add_user(f"p{p}@load.test", f"Person {p}", auth.hash_password(f"person-pass-{p}"), "user")

        t0 = time.monotonic()
        admin = _sign_in(base, "admin@load.test", "admin-pass-1")
        for i in range(library):
            admin.post("/api/documents", files={"file": (f"handbook-{i}.md", io.BytesIO(_library_text(i).encode()))},
                       data={"space": "company"}).raise_for_status()
        clients = [_sign_in(base, f"p{p}@load.test", f"person-pass-{p}") for p in range(people)]
        for p, c in enumerate(clients):
            owner = c if private_space == "personal" else admin  # only an admin adds company files
            owner.post("/api/documents", files={"file": (f"my-notes-{p}.md", io.BytesIO(_private_text(p).encode()))},
                       data={"space": private_space}).raise_for_status()
        ctx.uploads.wait_idle()
        uploads = ctx.db.uploads()
        report = Report(people, messages, model_seconds, len(uploads), sum(int(u["chunks"] or 0) for u in uploads),
                        time.monotonic() - t0, expected=people * messages)

        turns: list[Turn] = []
        lock = threading.Lock()
        together = threading.Barrier(people)

        def person(p: int) -> None:
            rnd = random.Random(seed * 1000 + p)
            conv: str | None = None
            for m in range(messages):
                if m == 0:
                    together.wait()  # everyone's first message at the same moment
                else:
                    time.sleep(rnd.uniform(*think))
                turn = Turn(p, m)
                topic = TOPICS[rnd.randrange(len(TOPICS))]
                text = f"What do the rules say about {topic}? (LT-u{p}-m{m})"
                try:
                    conv = _ask(clients[p], turn, text, conv if m % 2 else None, rnd)
                except Exception as exc:  # a dropped connection is a failure to report, not a crash
                    turn.error = f"person {p} message {m}: {type(exc).__name__}: {str(exc)[:120]}"
                with lock:
                    turns.append(turn)

        chatting = time.monotonic()
        workers = [threading.Thread(target=person, args=(p,)) for p in range(people)]
        for w in workers:
            w.start()
        for w in workers:
            w.join()
        chat_seconds = time.monotonic() - chatting

        report.answered = sum(t.ok for t in turns)
        report.busy_replies = sum(t.busy_replies for t in turns)
        report.errors = [t.error for t in turns if t.error]
        report.crossed = sum(t.crossed for t in turns)
        report.leaked = sum(bool(t.leaked) for t in turns)
        report.own_seen = sum(t.own_seen for t in turns)
        report.first_words_s = _stats([t.first_words_s for t in turns if t.first_words_s is not None])
        report.answer_s = _stats([t.answer_s for t in turns if t.answer_s is not None])
        report.waited_s = _stats([t.waited_s for t in turns if t.waited_s is not None])
        report.answers_per_minute = report.answered / chat_seconds * 60 if chat_seconds else 0.0
        # every answer is stored once, in the right person's chats
        stored = 0
        for p in range(people):
            found = ctx.db.user_by_email(f"p{p}@load.test")
            for conv_row in ctx.db.conversations(found[0].id) if found else []:
                stored += sum(1 for msg in ctx.db.messages(conv_row["id"])
                              if msg["role"] == "assistant" and f"LT-u{p}-" in msg["text"])
        report.stored_ok = stored == report.answered
        for c in [admin, *clients]:
            c.close()
        report.server_errors = list(errors.seen)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report.peak_memory_mb = peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024
        report.seconds = time.monotonic() - started_all
        return report
    finally:
        server.should_exit = True
        thread.join(timeout=30)
        logging.getLogger().removeHandler(errors)
        rag.close()
