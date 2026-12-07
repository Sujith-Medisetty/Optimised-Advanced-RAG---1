"""Run the whole assistant (the same agent, tools and settings the chat uses) over a question set and record how
well, how fast and how cheaply it answered.

Two parts:
  run_eval   the loop: question by question (and repeat by repeat) it asks, scores, and stores. It knows nothing about
             models or keys: it is given a function `answer(question) -> Answer`, so the loop is tested with a fake.
  open_live  builds that function from the app's own saved settings. It is the ONLY place that opens the owner's saved
             model key and Voyage key, and it refuses unless the owner's time-limited permission is valid (and the run
             re-checks it before every question). Keys stay inside the process: nothing here prints, logs or stores
             them, and the fingerprint of a run is built from an allow-list of settings that has no secrets in it.
"""

from __future__ import annotations

import sqlite3
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rag.config import Settings
from rag.eval import permission
from rag.eval.questions import EvalQuestion
from rag.eval.results import AnswerRecord, ResultStore
from rag.eval.scoring import score_answer

MAX_CONSECUTIVE_ERRORS = 5  # stop a run that is plainly broken (wrong key, provider down) instead of paying for it


@dataclass
class Answer:
    text: str = ""
    sources: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    error: str = ""


AnswerFn = Callable[[str], Answer]


def count_searches(usage: dict[str, Any]) -> int:
    return sum(1 for e in usage.get("timeline", []) if e.get("kind") == "tool" and e.get("name") == "search_docs")


def keep_source(src: dict[str, Any]) -> dict[str, Any]:
    return {k: src.get(k) for k in ("n", "path", "section", "page_start", "page_end") if src.get(k) is not None} | {
        "snippet": str(src.get("snippet", ""))[:300]}


def record_of(q: EvalQuestion, repeat: int, ans: Answer, seconds: float, rerank_candidates: int) -> AnswerRecord:
    score = score_answer(q, ans.text, ans.sources, ans.error)
    u = ans.usage
    searches = count_searches(u)
    return AnswerRecord(
        qid=q.id, group=q.group, kind=q.kind, split=q.which_split(), repeat=repeat, question=q.question,
        answer=ans.text, sources=[keep_source(s) for s in ans.sources], verdict=score.verdict,
        missing=list(score.missing), forbidden=list(score.forbidden), anchors=score.anchors, page_ok=score.page_ok,
        seconds=round(seconds, 2), model_calls=int(u.get("model_calls", 0)), tool_calls=int(u.get("tool_calls", 0)),
        searches=searches, rerank_passages=searches * rerank_candidates, input_tokens=int(u.get("input_tokens", 0)),
        output_tokens=int(u.get("output_tokens", 0)), cache_read_tokens=int(u.get("cache_read_tokens", 0)),
        cost_usd=u.get("cost_usd"), error=ans.error[:300])


def run_eval(questions: list[EvalQuestion], answer: AnswerFn, store: ResultStore, *, label: str, set_name: str,
             fingerprint: dict[str, Any], repeats: int = 1, max_tokens: int | None = None,
             guard: Callable[[], object] | None = None,
             progress: Callable[[int, int, AnswerRecord], None] | None = None,
             rerank_candidates: int = 0) -> str:
    """Ask every question `repeats` times. Returns the run id. Stops early (and says why in the run's status) when
    the permission runs out (`guard` raises), the token budget is used up, or answers keep failing."""
    run_id = store.create_run(label, set_name, repeats, fingerprint)
    total, done, spent, failures = len(questions) * repeats, 0, 0, 0
    status, note = "done", ""
    try:
        for repeat in range(1, repeats + 1):
            for q in questions:
                if guard is not None:
                    guard()
                if max_tokens is not None and spent >= max_tokens:
                    status, note = "stopped", f"the token budget ({max_tokens:,}) was used up"
                    raise StopIteration
                started = time.monotonic()
                try:
                    ans = answer(q.question)
                except permission.EvalPermissionError:
                    raise
                except Exception as exc:  # never keep the message: it could carry request details
                    ans = Answer(error=f"the answer failed ({type(exc).__name__})")
                rec = record_of(q, repeat, ans, time.monotonic() - started, rerank_candidates)
                store.add(run_id, rec)
                done += 1
                spent += rec.input_tokens + rec.output_tokens
                failures = failures + 1 if rec.verdict == "error" else 0
                if progress is not None:
                    progress(done, total, rec)
                if failures >= MAX_CONSECUTIVE_ERRORS:
                    status, note = "aborted", f"{failures} answers in a row failed: check the model and the keys"
                    raise StopIteration
    except StopIteration:
        pass
    except permission.EvalPermissionError as exc:
        status, note = "stopped", str(exc)
    store.finish(run_id, status, note)
    return run_id


def missing_files(data_dir: Path, names: Sequence[str]) -> list[str]:
    """Which of the files a question set needs are not uploaded and ready in the app. Reads the app's database
    read-only and never touches the sealed keys in it. A run on missing files would only pay for wrong answers."""
    ready: set[str] = set()
    db = Path(data_dir) / "app.db"
    if db.exists():
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            ready = {str(r[0]).lower() for r in con.execute("SELECT filename FROM uploads WHERE status = 'ready'")}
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
def make_fingerprint(setup: Any, settings: Settings, prompt_version: str, commit: str) -> dict[str, Any]:
    """What this run measured, from an allow-list: model and search settings, never a key or a URL with a password."""
    return {
        "model": getattr(setup, "model", ""), "provider": getattr(setup, "provider", ""),
        "answer_style": getattr(setup, "answer_style", ""), "max_tool_calls": getattr(setup, "max_tool_calls", None),
        "max_output_tokens": getattr(setup, "max_output_tokens", None),
        "context_budget": getattr(setup, "context_budget", None), "prompt": prompt_version,
        "embedder": settings.embedder, "embed_model": settings.voyage_embed_model, "reranker": settings.reranker,
        "rerank_model": settings.voyage_rerank_model, "rerank_candidates": settings.search_rerank_candidates,
        "search_candidates": settings.search_candidates, "commit": commit}


def git_commit(root: Path) -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True,
                             timeout=5, check=False)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


@dataclass
class LiveAgent:
    answer: AnswerFn
    fingerprint: dict[str, Any]
    rerank_candidates: int
    close: Callable[[], None]


def open_live(settings: Settings, email: str | None = None) -> LiveAgent:
    """Build the answering function from the app's saved settings. Needs the owner's valid permission."""
    permission.require(settings.data_dir)
    from rag.api.agent import Agent, AgentConfig, Refs
    from rag.api.db import AppDB
    from rag.api.prompts import system_prompt
    from rag.api.settings import SettingsService
    from rag.api.vault import load_box
    from rag.app import build_app
    from rag.tools import Tools

    db = AppDB(settings.data_dir / "app.db")
    prefs = SettingsService(db, load_box(settings.settings_key, settings.data_dir), settings)
    effective = settings.model_copy(update=prefs.workspace_overrides())
    prefs.set_policy(effective)
    user = None
    if email:
        found = db.user_by_email(email)
        user = found[0] if found else None
    else:
        user = next((u for u in db.users() if u.is_admin and not u.disabled), None)
    if user is None or user.disabled:
        db.close()
        raise ValueError("no such active account to run the questions as (use --user EMAIL)")
    setup = prefs.user_model(user)
    if setup is None:
        db.close()
        raise ValueError("that account has no chat model saved (Settings page)")
    rag = build_app(effective, deferred=True)
    creds = prefs.service_credentials(user.id)
    uploads_root = str((settings.data_dir / "uploads").resolve()) + "/"
    agent = Agent(None, AgentConfig(settings.llm_max_tool_calls, settings.llm_price_in_per_mtok,
                                    settings.llm_price_out_per_mtok, uploads_root, rag.code is not None))
    tools = Tools(rag, ("admin",) if user.is_admin else (), viewer=user.id)

    def answer(question: str) -> Answer:
        final: dict[str, Any] | None = None
        error = ""
        for ev in agent.run(question, [], tools, Refs(next_n=1), None, "", setup=setup, creds=creds):
            if ev["type"] == "final":
                final = ev
            elif ev["type"] == "error":
                error = str(ev["message"])
        if final is None:
            return Answer(error=error or "no answer")
        return Answer(final["text"], list(final["sources"]), dict(final["usage"]), error)

    def close() -> None:
        rag.close()
        db.close()

    root = Path(__file__).resolve().parents[3]
    return LiveAgent(answer, make_fingerprint(setup, effective, system_prompt()[1], git_commit(root)),
                     effective.search_rerank_candidates, close)
