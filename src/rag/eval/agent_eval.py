"""Run the whole assistant (the same agent, tools and settings the chat uses) over a question set and record how
well, how fast and how cheaply it answered.

Two parts:
  run_eval   the loop: question by question (and repeat by repeat) it asks, scores, and stores. It knows nothing about
             models or keys: it is given a function `answer(question) -> Answer`, so the loop is tested with a fake.
  open_live  builds that function from the app's own saved settings. It opens the owner's saved model key and Voyage
             key (as the judge, RAGAS and the chunk-size test do, each behind the same check), and it refuses unless the
             owner's time-limited permission is valid (and the run re-checks it before every question). Keys stay
             inside the process: nothing here prints, logs or stores them, and the fingerprint of a run is built
             from an allow-list of settings that has no secrets in it.
"""

from __future__ import annotations

import hashlib
import sqlite3
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rag.config import Settings
from rag.eval import permission
from rag.eval.failures import explain
from rag.eval.questions import EvalQuestion
from rag.eval.results import AnswerRecord, ResultStore, tokens_of
from rag.eval.scoring import SCORER_VERSION, score_answer
from rag.eval.trace import DocView, Evidence, Retrieval, chunks_in_lines, docs_from_manifest, locate, trace

if TYPE_CHECKING:
    from rag.api.agent import Refs
    from rag.api.db import AppDB, User
    from rag.api.settings import SettingsService

MAX_CONSECUTIVE_ERRORS = 5  # stop a run that is plainly broken (wrong key, provider down) instead of paying for it


@dataclass
class Answer:
    text: str = ""
    sources: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    retrieval: Retrieval | None = None  # what the lookups returned, for the evidence trace


# answer(question) or, for a message later in a chat, answer(question, history): history items are the chat's
# earlier messages as the app keeps them, {id, role, text}, an answer's also with its numbered `sources`
AnswerFn = Callable[..., Answer]
# what the earlier answers of a chat add to the graded one: every token and dollar they cost
SPENT_KEYS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "rerank_tokens",
              "embed_tokens", "cost_usd", "voyage_cost_usd")
LocateFn = Callable[[EvalQuestion], Evidence]  # where a question's evidence is in the index (eval/trace.py)
# turns one answer into the record stored: (question, repeat, answer, seconds) -> record
RecordFn = Callable[[EvalQuestion, int, Answer, float], AnswerRecord]



def search_ms(spent: dict[str, int]) -> dict[str, int]:
    """The time per search step from an answer's usage counts (search_<step>_ms), e.g. {"rerank": 420}."""
    return {k[len("search_"):-len("_ms")]: int(v) for k, v in spent.items()
            if k.startswith("search_") and k.endswith("_ms")}

def count_searches(usage: dict[str, Any]) -> int:
    return sum(1 for e in usage.get("timeline", []) if e.get("kind") == "tool" and e.get("name") == "search_docs")


def keep_source(src: dict[str, Any]) -> dict[str, Any]:
    """What a test answer keeps of each cited source; "passage" (the full text the model was shown) lets the citation
    check (citations.py) judge the citation later."""
    return {k: src.get(k) for k in ("n", "kind", "path", "paths", "section", "page_start", "page_end", "passage",
                                    "quotes")
            if src.get(k) is not None} | {"snippet": str(src.get("snippet", ""))[:300]}


def with_passages(sources: list[dict[str, Any]], refs: Refs) -> list[dict[str, Any]]:
    """The answer's cited sources, each with the full text the model saw for it. The answer's sources were numbered
    again (1, 2, 3 in order of use) and given their quotes afterwards; each is matched back to the reference it came
    from by everything that reference was registered with (what was added later, such as quotes, does not count)."""
    out = []
    for s in sources:
        old = next((o for o, info in refs.sources.items()
                    if all(s.get(k) == v for k, v in info.items() if k != "n")), None)
        out.append({**s, "passage": refs.texts[old]} if old is not None and old in refs.texts else s)
    return out


def split_seconds(usage: dict[str, Any]) -> tuple[float, float]:
    """(model seconds, tool seconds) from an answer's timeline: where the time went."""
    tl = usage.get("timeline", [])
    model = sum(e.get("ms", 0) for e in tl if e.get("kind") == "model")
    tool = sum(e.get("ms", 0) for e in tl if e.get("kind") == "tool")
    return round(model / 1000, 2), round(tool / 1000, 2)


def record_of(q: EvalQuestion, repeat: int, ans: Answer, seconds: float, rerank_candidates: int,
              locate: LocateFn | None = None) -> AnswerRecord:
    score = score_answer(q, ans.text, ans.sources, ans.error)
    traced = None
    if locate is not None and ans.retrieval is not None and not ans.error:
        try:
            traced = trace(locate(q), ans.retrieval, score.verdict, score.page_ok,
                           out_of_lookups=bool(ans.usage.get("lookup_limit_reached")))
        except Exception as exc:  # a trace is a diagnosis: it must never cost the answer
            traced = {"method": "none", "note": f"the trace failed ({type(exc).__name__})"}
    u = ans.usage
    searches = count_searches(u)
    model_s, tool_s = split_seconds(u)
    return AnswerRecord(
        qid=q.id, group=q.group, kind=q.kind, split=q.which_split(), repeat=repeat, question=q.asked(),
        answer=ans.text, sources=[keep_source(s) for s in ans.sources], verdict=score.verdict,
        forbidden=list(score.forbidden), page_ok=score.page_ok,
        page_exact=score.page_exact, cache_write_tokens=int(u.get("cache_write_tokens", 0)),
        seconds=round(seconds, 2), model_calls=int(u.get("model_calls", 0)), tool_calls=int(u.get("tool_calls", 0)),
        searches=searches, rerank_passages=searches * rerank_candidates, input_tokens=int(u.get("input_tokens", 0)),
        output_tokens=int(u.get("output_tokens", 0)), cache_read_tokens=int(u.get("cache_read_tokens", 0)),
        cost_usd=u.get("cost_usd"), error=ans.error[:300], model_seconds=model_s, tool_seconds=tool_s,
        rerank_tokens=int(u.get("rerank_tokens", 0)), embed_tokens=int(u.get("embed_tokens", 0)),
        search_ms=search_ms(u),
        voyage_cost_usd=u.get("voyage_cost_usd"), trace=traced,
        citation_check=u.get("citation_check"),
        steps=[{"tool": e.get("name", ""), "args": e.get("args", ""), "key": e.get("key", ""), "ok": e.get("ok", True),
                "ms": e.get("ms"), **{k: e[k] for k in ("input", "error") if e.get(k)}}
               for e in u.get("timeline", []) if e.get("kind") == "tool"],
        lookup_limit=bool(u.get("lookup_limit_reached")), first_words_ms=u.get("first_words_ms"),
        retrieval=ans.retrieval.to_json() if ans.retrieval is not None else None)


def run_eval(questions: list[EvalQuestion], answer: AnswerFn, store: ResultStore, *, label: str, set_name: str,
             fingerprint: dict[str, Any], repeats: int = 1, max_tokens: int | None = None,
             guard: Callable[[], object] | None = None,
             progress: Callable[[int, int, AnswerRecord], None] | None = None,
             rerank_candidates: int = 0, workers: int = 1,
             on_start: Callable[[str], None] | None = None, tokens_per_answer: float = 0.0,
             locate: LocateFn | None = None, record: RecordFn | None = None) -> str:
    """Ask every question `repeats` times, `workers` at a time. Returns the run id. Stops early (and says why in the
    run's status) when the permission runs out (`guard` raises), the token budget is used up, or answers keep failing.

    The token budget (fresh input + cache writes + output) is checked before each answer is SENT, counting the answers
    still running at their expected size (`tokens_per_answer` until real answers give an average): no new answer is
    started once the budget would be passed, so a run overshoots by at most what the answers in flight use beyond
    their expected size. A crash marks the run "failed" (it is never left "running").

    Accuracy, tokens and searches do not depend on how many answers run at once, so a run may use several workers. The
    seconds of each answer then include some waiting caused by the others (the model provider's limits, the machine):
    compare seconds only between runs made with the same number of workers, and time a final choice with one worker.
    Only this thread stores results and checks the permission, so the stop rules work the same with any number."""
    run_id = store.create_run(label, set_name, repeats, {**fingerprint, "workers": workers})
    try:
        return _run(run_id, questions, answer, store, repeats=repeats, max_tokens=max_tokens, guard=guard,
                    progress=progress, rerank_candidates=rerank_candidates, workers=workers, on_start=on_start,
                    tokens_per_answer=tokens_per_answer, locate=locate, record=record)
    except BaseException as exc:
        store.finish(run_id, "failed", f"the run stopped unexpectedly ({type(exc).__name__})")
        raise


def in_chat(answer: AnswerFn, q: EvalQuestion) -> tuple[Answer, float]:
    """Ask `q` as a person in the chat would: its earlier messages first (`q.before`), each answered live with the
    conversation so far, then the question itself. Returns the last answer, the only one graded, and its own time
    (what the person waits for); the tokens and dollars of the earlier answers are added to it, since the run spent
    them. An earlier message that gets no answer ends the chat with an error: the question would be asked out of
    context."""
    history: list[dict[str, Any]] = []
    earlier: list[dict[str, Any]] = []
    for i, message in enumerate(q.before, 1):
        got = answer(message, list(history))
        if got.error or not got.text.strip():
            return Answer(error=f"earlier message {i} of the chat got no answer: {got.error or 'empty'}"), 0.0
        history += [{"id": 2 * i - 1, "role": "user", "text": message},
                    {"id": 2 * i, "role": "assistant", "text": got.text, "sources": got.sources}]
        earlier.append(got.usage)
    started = time.monotonic()
    ans = answer(q.question, history) if history else answer(q.question)
    seconds = time.monotonic() - started
    for used in earlier:
        for key in SPENT_KEYS:
            mine, theirs = ans.usage.get(key), used.get(key)
            if isinstance(theirs, (int, float)) and (mine is None or isinstance(mine, (int, float))):
                # a dollar figure that is unknown for the last answer (no price saved) stays unknown
                ans.usage[key] = None if mine is None and key.endswith("usd") else (mine or 0) + theirs
    return ans, seconds


def _run(run_id: str, questions: list[EvalQuestion], answer: AnswerFn, store: ResultStore, *, repeats: int,
         max_tokens: int | None, guard: Callable[[], object] | None,
         progress: Callable[[int, int, AnswerRecord], None] | None, rerank_candidates: int, workers: int,
         on_start: Callable[[str], None] | None, tokens_per_answer: float,
         locate: LocateFn | None = None, record: RecordFn | None = None) -> str:
    if on_start is not None:
        on_start(run_id)
    jobs = [(repeat, q) for repeat in range(1, repeats + 1) for q in questions]
    total, done, spent, failures = len(jobs), 0, 0, 0
    status, note = "done", ""

    def work(repeat: int, q: EvalQuestion) -> tuple[AnswerRecord | None, str]:
        started = time.monotonic()
        try:
            # a search-only test searches the last message as written; an answer test asks the whole chat
            ans, seconds = (answer(q.question), None) if record is not None else in_chat(answer, q)
        except permission.EvalPermissionError as exc:
            return None, str(exc)
        except Exception as exc:  # never keep the message: it could carry request details
            ans, seconds = Answer(error=f"the answer failed: {explain(exc).text}"), None
        seconds = time.monotonic() - started if seconds is None else seconds
        if record is not None:
            return record(q, repeat, ans, seconds), ""
        return record_of(q, repeat, ans, seconds, rerank_candidates, locate), ""

    stop = ""  # why no more questions are started
    pending: set[Future[tuple[AnswerRecord | None, str]]] = set()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        queue = iter(jobs)
        while True:
            while not stop and len(pending) < max(1, workers):
                job = next(queue, None)
                if job is None:
                    break
                try:
                    if guard is not None:
                        guard()
                except permission.EvalPermissionError as exc:
                    status, note, stop = "stopped", str(exc), "permission"
                    break
                per = spent / done if done else tokens_per_answer  # what one answer is expected to use
                if max_tokens is not None and (spent >= max_tokens or spent + per * (len(pending) + 1) > max_tokens):
                    status, note, stop = "stopped", f"the token budget ({max_tokens:,}) was used up", "budget"
                    break
                pending.add(pool.submit(work, *job))
            if not pending:
                break
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in finished:  # answers already started are kept and stored: they have been paid for
                rec, why = fut.result()
                if rec is None:
                    status, note, stop = "stopped", why, stop or "permission"
                    continue
                store.add(run_id, rec)
                done += 1
                spent += tokens_of(rec)
                failures = failures + 1 if rec.verdict == "error" else 0
                if progress is not None:
                    progress(done, total, rec)
                if failures >= MAX_CONSECUTIVE_ERRORS and not stop:
                    status, stop = "aborted", "errors"
                    note = f"{failures} answers in a row failed: check the model and the keys"
    store.finish(run_id, status, note)
    return run_id


def missing_files(data_dir: Path, names: Sequence[str], only_ids: Sequence[str] | None = None) -> list[str]:
    """Which of the files a question set needs are not uploaded and ready in the app. Reads the app's database
    read-only and never touches the sealed keys in it. A run on missing files would only pay for wrong answers."""
    ready: set[str] = set()
    db = Path(data_dir) / "app.db"
    if db.exists():
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            if only_ids is None:
                rows = con.execute("SELECT filename FROM uploads WHERE status = 'ready'")
                ready = {str(r[0]).lower() for r in rows}
            else:
                rows = con.execute("SELECT filename, id FROM uploads WHERE status = 'ready'")
                ready = {str(r[0]).lower() for r in rows if r[1] in only_ids}
        except sqlite3.Error:
            ready = set()
        finally:
            con.close()
    return [n for n in names if n.lower() not in ready]


def estimate(n_questions: int, repeats: int, avg_tokens: float | None) -> dict[str, Any]:
    """What a run will roughly use. `avg_tokens` comes from an earlier run; without one, a rough assumption is used
    and said so."""
    answers = n_questions * repeats
    per = avg_tokens if avg_tokens else 17_000.0
    return {"answers": answers, "tokens": int(answers * per), "assumed": avg_tokens is None}


# ------------------------------------------------------------------------------------------ the live path
def index_state(manifest: Any, only_docs: frozenset[str] | None, identity: str) -> dict[str, Any]:
    """Which index a run measured (to-do 30): for each file in its scope, the saved version and how it was read and cut
    (`pipeline_version`: normalizer, passage sizes, tokenizer, embedding model, pipeline revision), plus the embedding
    setup. The same files read again with a new passage size, a new parser or a new embedding model give another
    `state`, so the scorecard and the regression check can tell a run made on an older index."""
    docs = sorted(only_docs if only_docs is not None else manifest.doc_ids())
    parts = [identity]
    for doc_id in docs:
        found = manifest.get_doc(doc_id)
        if found:
            meta, version = found
            parts.append(f"{doc_id}:{version}:{meta.file_hash}:{meta.parser}:{meta.parser_version}:"
                         f"{meta.pipeline_version}")
    return {"docs": docs, "state": hashlib.sha1("\n".join(parts).encode()).hexdigest()[:12]}


def make_fingerprint(setup: Any, settings: Settings, prompt_version: str, commit: str) -> dict[str, Any]:
    """What this run measured, from an allow-list: model and search settings, never a key or a URL with a password."""
    return {
        "model": getattr(setup, "model", ""), "provider": getattr(setup, "provider", ""),
        "answer_style": getattr(setup, "answer_style", ""), "max_tool_calls": getattr(setup, "max_tool_calls", None),
        "max_output_tokens": getattr(setup, "max_output_tokens", None),
        "thinking_effort": getattr(setup, "thinking_effort", "default"),
        "context_budget": getattr(setup, "context_budget", None), "prompt": prompt_version,
        "embedder": settings.embedder, "embed_model": settings.voyage_embed_model, "reranker": settings.reranker,
        "rerank_model": settings.voyage_rerank_model, "rerank_candidates": settings.search_rerank_candidates,
        "search_candidates": settings.search_candidates, "skip_seen": settings.agent_skip_seen_passages,
        "check_citations": settings.agent_check_citations,
        "first_search": settings.agent_first_search, "scorer": SCORER_VERSION,
        "price_in": getattr(setup, "price_in", None), "price_out": getattr(setup, "price_out", None),
        "voyage_rerank_price": settings.voyage_rerank_price_per_mtok,
        "voyage_embed_price": settings.voyage_embed_price_per_mtok, "commit": commit}


def git_commit(root: Path) -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True,
                             timeout=5, check=False)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def recording_tools(base: type) -> type:
    """A toolbox that also notes what each lookup returned (chunk ids) into a `Retrieval`, for the evidence trace.
    The results given to the model are unchanged."""

    class Recording(base):  # type: ignore[misc]
        def __init__(self, *args: Any, got: Retrieval, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.got = got

        def search_docs(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            out: dict[str, Any] = super().search_docs(*args, **kwargs)
            resp = self.last_search
            if resp is not None:
                self.got.searches.append({"candidates": list(resp.debug.get("fused", [])),
                                          "returned": [r.chunk_id for r in resp.results],
                                          # which search kind found what: meaning (vectors) and keywords (BM25)
                                          "dense": list(resp.debug.get("dense", [])),
                                          "sparse": list(resp.debug.get("sparse", []))})
            return out

        def read_section(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            out: dict[str, Any] = super().read_section(*args, **kwargs)
            self.got.read.extend(out.get("chunk_ids", []))
            return out

        def get_chunk_context(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            out: dict[str, Any] = super().get_chunk_context(*args, **kwargs)
            self.got.read.extend(c["chunk_id"] for c in out.get("chunks", []) if c.get("chunk_id"))
            return out

        def query_table(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            out: dict[str, Any] = super().query_table(*args, **kwargs)
            if "error" not in out and out.get("path"):
                self.got.tables.append(str(out["path"]))
            return out

        def query_tables(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            out: dict[str, Any] = super().query_tables(*args, **kwargs)
            if "error" not in out:
                self.got.tables.extend(str(p) for p in out.get("source_paths", []))
            return out

        def read_file_range(self, path: str, start_line: int = 1, end_line: int = 200) -> dict[str, Any]:
            out: dict[str, Any] = super().read_file_range(path, start_line, end_line)
            found = None if "error" in out else self._doc_by_path(path)
            if found:
                from rag.tools import MAX_READ_LINES

                start = max(1, start_line)
                view = docs_from_manifest(self.app.manifest, [found[0].doc_id])
                if view:
                    self.got.read.extend(chunks_in_lines(view[0], start, min(end_line, start + MAX_READ_LINES - 1)))
            return out

    return Recording


NO_READING = "reading is switched off in this test: answer from the passages the search gave"


def fixed_tools(base: type) -> type:
    """A toolbox whose every search returns the given passages (chunk ids, in order, with the given scores) and
    nothing else, and which reads nothing else: the noise test (eval/noise.py) decides what the assistant sees."""
    from rag.search.searcher import Citation, SearchResponse, SearchResult
    from rag.tools import READ_TOOLS

    class Fixed(base):  # type: ignore[misc]
        def __init__(self, *args: Any, fixed: Sequence[str] = (), scores: Mapping[str, float] | None = None,
                     **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.fixed, self.scores = list(fixed), dict(scores or {})

        def search_docs(self, query: str, path_prefix: str | None = None, *,
                        top_k: int | None = None) -> dict[str, Any]:
            hits = {h.chunk_id: h for h in self.app.index.get(self.fixed)}
            results = tuple(SearchResult(c, hits[c].text, self.scores.get(c, 0.0), Citation.from_hit(hits[c]))
                            for c in self.fixed if c in hits)
            resp = SearchResponse(query, results, debug={"fused": [r.chunk_id for r in results]})
            self._local.search = resp
            out: dict[str, Any] = self._response(resp)
            return out

    def refuse(self: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"error": NO_READING}

    for name in READ_TOOLS:
        if name != "search_docs":
            setattr(Fixed, name, refuse)
    return Fixed


@dataclass
class LiveAgent:
    answer: AnswerFn
    fingerprint: dict[str, Any]
    rerank_candidates: int
    close: Callable[[], None]
    locate: LocateFn | None = None  # where each question's evidence is: answers then carry an evidence trace


def _open_as(settings: Settings, email: str | None, over_settings: dict[str, Any], voyage_rerank_price: float | None,
             voyage_embed_price: float | None, refused: str) -> tuple[AppDB, SettingsService, Settings, User]:
    """The app database, its settings, the workspace's settings for this run (its options and the Voyage prices on
    top, set as the policy) and the active account to run as. A missing or disabled account closes the database and
    raises `refused`. The caller closes the database."""
    from rag.api.db import AppDB
    from rag.api.settings import SettingsService
    from rag.api.vault import load_box

    db = AppDB(settings.data_dir / "app.db")
    prefs = SettingsService(db, load_box(settings.settings_key, settings.data_dir), settings)
    prices = {k: v for k, v in (("voyage_rerank_price_per_mtok", voyage_rerank_price),
                                ("voyage_embed_price_per_mtok", voyage_embed_price)) if v is not None}
    effective = settings.model_copy(update={**prefs.workspace_overrides(), **over_settings, **prices})
    prefs.set_policy(effective)
    user = db.run_as(email)
    if user is None or user.disabled:
        db.close()
        raise ValueError(refused)
    return db, prefs, effective, user


def open_live(settings: Settings, email: str | None = None, price_in: float | None = None,
              price_out: float | None = None, overrides: dict[str, Any] | None = None,
              scope_files: Sequence[str] | None = None, voyage_rerank_price: float | None = None,
              voyage_embed_price: float | None = None, check_permission: bool = True,
              use_judge_model: bool = False,
              fixed: Mapping[str, tuple[Sequence[str], Mapping[str, float]]] | None = None) -> LiveAgent:
    """Build the answering function from the app's saved settings. Needs the owner's valid permission.
    `price_in` / `price_out` (USD per million model tokens) override the saved prices, to show cost in dollars.
    `overrides` (validated, see setups.py) change the assistant for this run only; `scope_files` (upload ids) limit
    which files may be searched and read. `use_judge_model` tests the judge model saved in Settings (its own provider
    and key) instead of the chat model; everything else about the assistant stays the person's own. `fixed` (question
    text -> passage ids and their scores) gives each question exactly those passages and nothing else to read: the
    noise test (eval/noise.py)."""
    if check_permission:  # the command line needs the owner's time-limited permission; the Evals page is the owner
        permission.require(settings.data_dir)
    from dataclasses import replace

    from rag import usage as usage_count
    from rag.api.agent import Agent, AgentConfig, Refs
    from rag.api.filetools import FileTools
    from rag.api.memory import block, extract_markers
    from rag.api.prompts import system_prompt
    from rag.app import build_app
    from rag.eval import setups
    from rag.tools import Tools

    # checked before the database is opened: a refused option leaves nothing open
    over_settings, over_setup, prompt_version = setups.split(setups.validate(overrides or {}))
    db, prefs, effective, user = _open_as(settings, email, over_settings, voyage_rerank_price, voyage_embed_price,
                                          "no such active account to run the questions as (use --user EMAIL)")
    setup = prefs.user_model(user)
    if setup is None:
        db.close()
        raise ValueError("that account has no chat model saved (Settings page)")
    if use_judge_model:
        other = prefs.judge_model(user)
        if other is None:
            db.close()
            raise ValueError("no judge model is saved in Settings: choose the chat model to test, or save a judge")
        # the judge's provider, model and key; its prices are not known (the run's own prices may be given)
        setup = replace(setup, provider=other.provider, model=other.model, api_key=other.api_key,
                        base_url=other.base_url, compaction_model="", price_in=None, price_out=None)
    if price_in is not None or price_out is not None:
        setup = replace(setup, price_in=price_in if price_in is not None else setup.price_in,
                        price_out=price_out if price_out is not None else setup.price_out)
    if over_setup:
        setup = replace(setup, **over_setup)
    try:
        rag = build_app(effective, deferred=True)
    except BaseException:
        db.close()
        raise
    only_docs: frozenset[str] | None = None
    if scope_files:
        wanted = [f"/{fid}/" for fid in scope_files]
        scoped = {m.doc_id for m, _ in rag.manifest.docs() if any(w in m.source_path for w in wanted)}
        if not scoped:
            rag.close()
            db.close()
            raise ValueError("none of the chosen files is searchable yet")
        only_docs = frozenset(scoped)
    creds = prefs.service_credentials(user.id)
    # as a chat of a person with no saved notes, nothing attached: the memory rules and the file finder (read-only)
    files, memory = FileTools(db, None, user, []), block()
    uploads_root = str((settings.data_dir / "uploads").resolve()) + "/"
    agent = Agent(None, AgentConfig(settings.llm_max_tool_calls, settings.llm_price_in_per_mtok,
                                    settings.llm_price_out_per_mtok, uploads_root,
                                    skip_seen_passages=effective.agent_skip_seen_passages,
                                    first_search=effective.agent_first_search,
                                    check_citations=effective.agent_check_citations,
                                    mask_ids=effective.mask_personal_ids, prompt_version=prompt_version))
    groups = ("admin",) if user.is_admin else ()

    recording = recording_tools(fixed_tools(Tools) if fixed is not None else Tools)

    def answer(question: str, history: Sequence[dict[str, Any]] = ()) -> Answer:
        got = Retrieval()
        # one toolbox per answer: answers may run side by side
        given: dict[str, Any] = {}
        if fixed is not None:  # the noise test: this question's passages, nothing else (a question not given: none)
            ids, scores = fixed.get(question, ((), {}))
            given = {"fixed": ids, "scores": scores}
        tools = recording(rag, groups, viewer=user.id, only_docs=only_docs, got=got, **given)
        final: dict[str, Any] | None = None
        error = ""
        failed_usage: dict[str, Any] = {}
        # as in the chat: citation numbers go on from the chat's earlier answers, which the model is sent word for word
        refs = Refs(next_n=1 + max([s["n"] for m in history for s in m.get("sources", []) if "n" in s] or [0]))
        sent = [{"id": m["id"], "role": m["role"], "text": m["text"]} for m in history]
        with usage_count.collecting() as spent:  # this answer's own Voyage tokens, even with answers side by side
            for ev in agent.run(question, sent, tools, refs, files, "", setup=setup, creds=creds, memory=memory):
                if ev["type"] == "final":
                    final = ev
                elif ev["type"] == "error":
                    error = str(ev["message"])
                    failed_usage = dict(ev.get("usage") or {})
        voyage = usage_count.voyage_fields(
            spent, effective.voyage_rerank_price_per_mtok, effective.voyage_embed_price_per_mtok)
        if final is None:  # what it used before failing still counts against the limits and in the spend record
            return Answer(error=error or "no answer", usage={**failed_usage, **voyage}, retrieval=got)
        used = {**final["usage"], **voyage}
        text, _ = extract_markers(final["text"])  # proposed memory notes leave the text, as in the chat
        return Answer(text, with_passages(list(final["sources"]), refs), used, error, got)

    def close() -> None:
        rag.close()
        db.close()

    docs = docs_from_manifest(rag.manifest, only_docs)  # read once: the index does not change during a run

    def locate_evidence(q: EvalQuestion) -> Evidence:
        return locate(q, docs)

    root = Path(__file__).resolve().parents[3]
    fp = {**make_fingerprint(setup, effective, system_prompt(version=prompt_version)[1], git_commit(root)),
          "index": index_state(rag.manifest, only_docs, rag.identity)}
    return LiveAgent(answer, fp,
                     effective.search_rerank_candidates, close, locate_evidence)


# ------------------------------------------------------------------------------------------- search-only tests
@dataclass
class LiveSearch:
    answer: AnswerFn  # one search for the question as asked; the "answer" carries the ranked lists, no text
    record: RecordFn
    fingerprint: dict[str, Any]
    rerank_candidates: int
    close: Callable[[], None]


def search_record_of(q: EvalQuestion, repeat: int, ans: Answer, seconds: float, docs: Sequence[DocView],
                     rerank_candidates: int) -> AnswerRecord:
    """The stored record of one search-only "answer": where the right passages ranked in each list. A "pass" means the
    assistant would have been given a right passage; questions that cannot be placed (no quote or page) and
    not-in-the-document questions are not scored."""
    from rag.eval import retrieval

    u = ans.usage
    base: dict[str, Any] = dict(
        qid=q.id, group=q.group, kind=q.kind, split=q.which_split(), repeat=repeat, question=q.asked(), answer="",
        seconds=round(seconds, 2), tool_seconds=round(seconds, 2), searches=1, rerank_passages=rerank_candidates,
        rerank_tokens=int(u.get("rerank_tokens", 0)), embed_tokens=int(u.get("embed_tokens", 0)),
        search_ms=search_ms(u),
        voyage_cost_usd=u.get("voyage_cost_usd"), cost_usd=0.0)
    got = u.get("search")
    if ans.error or not got:
        return AnswerRecord(**base, verdict="error", error=(ans.error or "the search did not run")[:300])
    lists: dict[str, list[str]] = got["lists"]
    ev = locate(q, docs) if q.kind != "abstain" else Evidence("none", note="not-in-the-document question")
    rec = retrieval.search_record(ev, lists, got.get("best"), q.kind == "abstain", got.get("scores") or ())
    if u.get("warning"):
        rec["warning"] = u["warning"]
    ranks = rec.get("ranks")
    verdict = "unscored" if not ranks else ("pass" if ranks["returned"]["first"] is not None else "fail")
    return AnswerRecord(**base, verdict=verdict, search=rec,
                        sources=[{"n": i + 1, "chunk": c} for i, c in enumerate(lists.get("returned", [])[:10])])


def _scoped_docs(rag: Any, scope_files: Sequence[str] | None) -> frozenset[str] | None:
    """The doc ids of the chosen uploads (None: every file the account can see)."""
    if not scope_files:
        return None
    wanted = [f"/{fid}/" for fid in scope_files]
    scoped = {m.doc_id for m, _ in rag.manifest.docs() if any(w in m.source_path for w in wanted)}
    if not scoped:
        raise ValueError("none of the chosen files is searchable yet")
    return frozenset(scoped)


def open_search(settings: Settings, email: str | None = None, overrides: dict[str, Any] | None = None,
                scope_files: Sequence[str] | None = None, voyage_rerank_price: float | None = None,
                voyage_embed_price: float | None = None, check_permission: bool = True,
                index_copy: dict[str, Any] | None = None) -> LiveSearch:
    """Search-only tests (eval/retrieval.py): the app's own search with the saved settings and the person's own
    access, one search per question, no chat model. Only the embedding and the reranker (Voyage) are paid for.
    `overrides` (search settings, see setups.py) change the search for this run only. `index_copy` (chunk_exp.py)
    searches an experiment copy of the index (its own folder and collection) instead of the live one."""
    if check_permission:
        permission.require(settings.data_dir)
    from rag import credentials
    from rag import usage as usage_count
    from rag.app import build_app
    from rag.eval import retrieval, setups
    from rag.tools import Tools

    over_settings, _, _ = setups.split(setups.validate(overrides or {}))  # before the database is opened
    if index_copy and index_copy.get("qdrant_collection") == settings.qdrant_collection:
        raise ValueError("an index copy cannot use the live collection")
    db, prefs, effective, user = _open_as(settings, email, over_settings, voyage_rerank_price, voyage_embed_price,
                                          "no such active account to search as")
    if index_copy:
        effective = effective.model_copy(update=index_copy)
    try:
        rag = build_app(effective, deferred=True)
    except BaseException:
        db.close()
        raise
    try:
        only_docs = _scoped_docs(rag, scope_files)
    except ValueError:
        rag.close()
        db.close()
        raise
    creds = prefs.service_credentials(user.id)
    groups = ("admin",) if user.is_admin else ()
    docs = docs_from_manifest(rag.manifest, only_docs)  # read once: the index does not change during a run

    def answer(question: str) -> Answer:
        tools = Tools(rag, groups, viewer=user.id, only_docs=only_docs)
        started = time.monotonic()
        with usage_count.collecting() as spent, credentials.using(creds):
            tools.search_docs(question)
        resp = tools.last_search
        if resp is None:
            return Answer(error="the search did not run")
        debug = dict(resp.debug)
        best = debug.get("best_rerank_score")
        if best is None and debug.get("reranked"):
            best = max(float(s) for _, s in debug["reranked"])
        ms = round((time.monotonic() - started) * 1000)
        used: dict[str, Any] = {"timeline": [{"kind": "tool", "name": "search_docs", "ms": ms}],
                **usage_count.voyage_fields(spent, effective.voyage_rerank_price_per_mtok,
                                            effective.voyage_embed_price_per_mtok)}
        error = "; ".join(f"{k.split('_')[0]} failed, the search went on without it"
                          for k in ("embed_error", "rerank_error") if k in debug)
        # the ranked lists travel in the usage record: they are what this "answer" is
        used["search"] = {"lists": retrieval.lists_of(debug), "best": best, "scores": retrieval.scores_of(debug)}
        if error:
            used["warning"] = error
        return Answer("", [], used, "")

    def record(q: EvalQuestion, repeat: int, ans: Answer, seconds: float) -> AnswerRecord:
        return search_record_of(q, repeat, ans, seconds, docs, effective.search_rerank_candidates)

    def close() -> None:
        rag.close()
        db.close()

    root = Path(__file__).resolve().parents[3]
    # what this run measured (an allow-list: no key, no URL): the search settings and the index's chunking
    fp = {"mode": "search", "search_metrics": retrieval.METRICS_VERSION, "commit": git_commit(root),
          "model": "", "embedder": effective.embedder, "embed_model": effective.voyage_embed_model,
          "reranker": effective.reranker, "rerank_model": effective.voyage_rerank_model,
          "rerank_candidates": effective.search_rerank_candidates, "search_candidates": effective.search_candidates,
          "top_k": effective.search_top_k, "fuse_k": effective.search_fuse_k,
          "chunk": {k: getattr(effective, k) for k in ("chunk_target_tokens", "chunk_max_tokens", "chunk_min_tokens",
                                                       "chunk_overlap_ratio", "chunker_version")},
          "voyage_rerank_price": effective.voyage_rerank_price_per_mtok,
          "voyage_embed_price": effective.voyage_embed_price_per_mtok,
          **({"index_copy": effective.qdrant_collection} if index_copy else
             {"index": index_state(rag.manifest, only_docs, rag.identity)})}
    return LiveSearch(answer, record, fp, effective.search_rerank_candidates, close)
