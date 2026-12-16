"""The HTTP API (FastAPI). Every route except health and the sign-in ones (options, login, sign-up, forgot password,
logout) needs a session; state-changing routes also need the `X-Requested-With: rag-ui` header, which a web page on
another site cannot send (CSRF protection on top of SameSite cookies). What the assistant may read is enforced by the
same Tools the MCP server uses, as the signed-in person; the routes check who may change a file themselves."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, Field, field_validator

from rag import credentials, tables, usage
from rag.api import auth, evals_view, prompts
from rag.api.agent import Agent, AgentConfig, Refs, annotate
from rag.api.db import AppDB, User
from rag.api.filetools import FileTools, can_change, can_see
from rag.api.freshness import answer_tag, build_notice, stale_answers
from rag.api.live import LiveRuns
from rag.api.memory import MemoryError_, MemoryService, extract_markers, honour_saves, style_suggestions
from rag.api.models import LLMError, list_models
from rag.api.overview import BLUEPRINT
from rag.api.passage import readable
from rag.api.prompts import safe_name
from rag.api.settings import ModelSetup, SettingsError, SettingsService
from rag.api.tracing import Tracer
from rag.api.uploads import BUSY, UploadError, UploadManager
from rag.api.vault import load_box
from rag.app import App, build_app, doc_id_for, embedding_identity
from rag.config import Settings
from rag.discovery.classify import TABLES
from rag.eval import parse_check, qsets, setups
from rag.eval.agent_eval import index_state, missing_files
from rag.eval.costs import (
    JobError,
    add_citation_estimate,
    add_ragas_estimate,
    citation_answers,
    judge_repeats,
    ledger,
    over,
    ragas_answers,
    set_limits,
)
from rag.eval.costs import estimate as estimate_run
from rag.eval.jobs import EvalJobs, RunRequest, document_questions, forget_run
from rag.eval.questions import parse_question, question_dict
from rag.eval.results import store_path as eval_store_path
from rag.interfaces import EmbeddingError
from rag.store.manifest import DocMeta
from rag.tools import Tools, relativize
from rag.usage import voyage_fields

log = logging.getLogger(__name__)

COOKIE = "rag_session"
CSRF_HEADER = ("x-requested-with", "rag-ui")
MAX_CHATS_AT_ONCE = 8
DAY = 86400.0
INTERRUPTED = "The answer was interrupted because the app restarted. Ask again."
STOPPED = "You stopped this answer."
SIGNUPS_PER_HOUR = 5  # per network address, so nobody can flood the approval list or fill the disk
# The page loads nothing from anywhere else, so a hostile document cannot make the browser send data out through an
# image, script, style or font address (the usual way a prompt injection leaks what it read).
CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
       "font-src 'self' data:; connect-src 'self'; manifest-src 'self'; object-src 'none'; base-uri 'self'; "
       "form-action 'self'; frame-ancestors 'none'")
WEB_DIST = Path(__file__).resolve().parents[3] / "web" / "dist"


@dataclass
class Ctx:
    settings: Settings
    rag: App
    db: AppDB
    uploads: UploadManager
    agent: Agent
    secret: bytes
    prefs: SettingsService
    base_settings: Settings  # what the server environment says; saved workspace settings are layered on top
    limiter: auth.LoginLimiter
    chat_slots: threading.BoundedSemaphore
    signup_limiter: auth.LoginLimiter
    memory: MemoryService
    evals: EvalJobs
    runs: LiveRuns = field(default_factory=LiveRuns)  # answers being written now (they outlive the browser tab)
    tracer: Tracer = field(default_factory=Tracer)  # Langfuse, when an admin turned it on (tracing.py)


class RunBody(BaseModel):
    set_name: str = Field("", max_length=80)
    set_names: list[str] = Field(default_factory=list, max_length=20)
    label: str = Field("", max_length=80)
    split: str | None = Field(None, pattern="^(dev|test)$")
    groups: list[str] = Field(default_factory=list, max_length=50)
    limit: int | None = Field(None, ge=1, le=2000)
    spread: int | None = Field(None, ge=1, le=2000)
    repeats: int = Field(1, ge=1, le=10)
    workers: int = Field(2, ge=1, le=8)
    overrides: dict[str, Any] = Field(default_factory=dict)
    scope_files: list[str] = Field(default_factory=list, max_length=200)
    judge: dict[str, Any] = Field(default_factory=lambda: {"mode": "none"})
    answer_with: str = Field("chat", pattern="^(chat|judge)$")
    mode: str = Field("answers", pattern="^(answers|search)$")
    ragas: dict[str, Any] | None = None  # {"metrics": [...]}: RAGAS scores after the run (optional extra)
    citations: bool = True  # ALCE citation recall and precision after the run (one judge call per answer)
    price_in: float | None = Field(None, ge=0, le=100000)
    price_out: float | None = Field(None, ge=0, le=100000)
    voyage_rerank_price: float | None = Field(None, ge=0, le=100000)
    voyage_embed_price: float | None = Field(None, ge=0, le=100000)
    max_tokens: int | None = Field(None, ge=1000)
    max_usd: float | None = Field(None, ge=0)
    acknowledged: bool = False
    confirmed_high: bool = False


class DeleteRunsBody(BaseModel):
    ids: list[str] = Field(min_length=1, max_length=500)


class LimitsBody(BaseModel):
    values: dict[str, Any]


class NewSetBody(BaseModel):
    name: str = Field(max_length=80)
    requires: list[str] = Field(default_factory=list, max_length=20)


class SetDocsBody(BaseModel):
    requires: list[str] = Field(max_length=50)


class QuestionBody(BaseModel):
    question: dict[str, Any]
    approve: bool = True


class ImportBody(BaseModel):
    questions: list[dict[str, Any]] = Field(max_length=500)


class DraftBody(BaseModel):
    file_ids: list[str] = Field(min_length=1, max_length=20)
    n: int = Field(10, ge=1, le=50)
    complexity: str = Field("mixed", pattern="^(easy|mixed|hard)$")
    kinds: list[str] = Field(default_factory=lambda: ["facts", "judge", "abstain"], min_length=1, max_length=3)
    check: bool = True  # a second pass answers each question from the text alone and drops the ones that disagree
    instructions: str = Field("", max_length=1000)  # the owner's own guidance for the question writer
    acknowledged: bool = False
    source: str = Field("ours", pattern="^(ours|ragas)$")  # who writes: our drafter, or RAGAS (optional extra)


class JudgeBody(BaseModel):
    judge: dict[str, Any]


class RagasBody(BaseModel):
    metrics: list[str] = []
    judge: dict[str, Any] = {"mode": "saved"}


class RunMetaBody(BaseModel):
    label: str | None = Field(None, max_length=80)
    note: str | None = Field(None, max_length=500)
    tags: list[str] | None = Field(None, max_length=10)
    archived: bool | None = None


class LoginBody(BaseModel):
    email: str = Field(max_length=200)
    password: str = Field(max_length=200)


class NoteBody(BaseModel):
    text: str
    suggested: bool = False  # saved from the assistant's suggestion (rather than typed by the person)


class ChatBody(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    conversation_id: str | None = None
    attachments: list[str] = Field(default_factory=list, max_length=5)  # ids of files uploaded for this message

    @field_validator("message")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("The message is empty.")
        return value


class SettingsBody(BaseModel):
    values: dict[str, Any] = Field(max_length=60)
    confirm_reindex: bool = False  # the person agreed that every file will be embedded again


class RatingBody(BaseModel):
    good: bool | None = None  # True = thumbs up, False = thumbs down, None = take the rating back


class RevealBody(BaseModel):
    scope: str
    key: str = Field(max_length=60)


class ModelsBody(BaseModel):
    provider: str | None = None
    api_key: str | None = Field(default=None, max_length=600)
    base_url: str | None = Field(default=None, max_length=300)
    judge: bool = False  # list for the judge's saved connection (its own key, or the answering one when it has none)


class RenameBody(BaseModel):
    title: str = Field(min_length=1, max_length=80)


class SignupBody(BaseModel):
    email: str = Field(max_length=200)
    name: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=auth.MIN_PASSWORD, max_length=200)


class ProfileBody(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=100)
    email: str | None = Field(default=None, max_length=200)
    current_password: str | None = Field(default=None, max_length=auth.MAX_PASSWORD)  # needed to change the email


class PasswordBody(BaseModel):
    current_password: str = Field(max_length=auth.MAX_PASSWORD)
    new_password: str = Field(max_length=auth.MAX_PASSWORD)


class ForgotBody(BaseModel):
    email: str = Field(max_length=200)


class ResetBody(BaseModel):
    password: str | None = Field(default=None, max_length=auth.MAX_PASSWORD)  # empty: made up for them


class PersonBody(BaseModel):
    role: str | None = None
    disabled: bool | None = None


class NewUserBody(BaseModel):
    email: str = Field(max_length=200)
    name: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=auth.MIN_PASSWORD, max_length=200)
    role: str = "user"


def create_app(settings: Settings, *, rag: App | None = None, llm: BaseChatModel | None = None) -> FastAPI:
    """`rag` and `llm` can be given (tests); otherwise they are built from the settings at startup. `llm` forces one
    chat model for everybody; normally each person's own model (Settings page) is used."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> Any:
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        db = AppDB(settings.data_dir / "app.db")
        db.close_unanswered(INTERRUPTED)  # answers being written when the app last stopped will never arrive
        prefs = SettingsService(db, load_box(settings.settings_key, settings.data_dir), settings)
        prefs.migrate_legacy()
        effective = settings if rag else settings.model_copy(update=prefs.workspace_overrides())
        prefs.set_policy(effective)
        built = rag or build_app(effective, deferred=True)  # no shared service keys: each person's own are used
        root = settings.data_dir / "uploads"
        mgr = UploadManager(built, db, root, settings.upload_max_mb, prefs.service_credentials)
        mgr.quota_mb = int(prefs.workspace_value("member_storage_mb"))
        model = llm
        cfg = AgentConfig(settings.llm_max_tool_calls, settings.llm_price_in_per_mtok, settings.llm_price_out_per_mtok,
                          str(mgr.root) + "/",
                          skip_seen_passages=effective.agent_skip_seen_passages,
                          first_search=effective.agent_first_search,
                          check_citations=effective.agent_check_citations, mask_ids=effective.mask_personal_ids)
        app.state.ctx = Ctx(effective, built, db, mgr, Agent(model, cfg), auth.load_secret(settings.session_secret,
                            settings.data_dir), prefs, settings, auth.LoginLimiter(),
                            threading.BoundedSemaphore(MAX_CHATS_AT_ONCE),
                            auth.LoginLimiter(limit=SIGNUPS_PER_HOUR, window=3600.0),
                            MemoryService(db, load_box(settings.settings_key, settings.data_dir)),
                            EvalJobs(settings, eval_store_path(settings.data_dir)))
        app.state.ctx.tracer.configure(prefs.trace_settings())
        mgr.start()
        try:
            yield
        finally:
            app.state.ctx.tracer.close()  # sends the traces still waiting
            mgr.stop()
            db.close()
            if rag is None:
                built.close()

    api = FastAPI(title="Knowledge workspace", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    register(api)
    return api


# ------------------------------------------------------------------------------------ dependencies
def ctx_of(request: Request) -> Ctx:
    c: Ctx = request.app.state.ctx
    return c


# what a person with a temporary password may still do: see who they are, choose a new password, leave
MUST_CHANGE_OK = ("/api/me", "/api/auth/password", "/api/auth/logout", "/api/auth/logout-all")


def current_user(request: Request) -> User:
    c = ctx_of(request)
    session = auth.read_session(c.secret, request.cookies.get(COOKIE))
    user = c.db.user_by_id(session[0]) if session else None
    if user is None or user.disabled or session is None or session[1] != user.session_version:
        raise HTTPException(401, "Please sign in.")  # also: signed out everywhere, or the password changed since
    if user.must_change and request.url.path not in MUST_CHANGE_OK:
        raise HTTPException(403, "Choose a new password first.")
    return user


def start_session(c: Ctx, response: Response, user: User) -> None:
    token = auth.make_token(c.secret, user.id, c.settings.session_hours, version=user.session_version)
    response.set_cookie(COOKIE, token, max_age=c.settings.session_hours * 3600, httponly=True, samesite="lax",
                        secure=c.settings.cookie_secure, path="/")


def valid_email(email: str) -> bool:
    return "@" in email and "." in email.rsplit("@", 1)[-1] and len(email) >= 5


def csrf(request: Request) -> None:
    if request.method not in ("GET", "HEAD", "OPTIONS") and request.headers.get(CSRF_HEADER[0]) != CSRF_HEADER[1]:
        raise HTTPException(403, "Missing X-Requested-With header.")


def admin_only(user: User = Depends(current_user)) -> User:
    if not user.is_admin:
        raise HTTPException(403, "Only admins can do this.")
    return user


def tools_for(c: Ctx, user: User) -> Tools:
    # two roles only: shared files are readable by everyone, personal files by their owner; the "admin" group is
    # what lets an administrator use the code tools when CODE_ACL_GROUPS says so
    return Tools(c.rag, ("admin",) if user.is_admin else (), viewer=user.id)


def user_json(u: User) -> dict[str, Any]:
    return {"id": u.id, "email": u.email, "name": u.name, "role": u.role, "disabled": u.disabled, "created": u.created,
            "must_change": u.must_change}


def upload_json(rec: dict[str, Any]) -> dict[str, Any]:
    return {"id": rec["id"], "filename": rec["filename"], "space": rec["space"], "size": rec["size"],
            "status": rec["status"], "note": rec["note"], "chunks": rec["chunks"], "updated": rec["updated"],
            "created": rec["created"],
            "kind": "table" if rec["filename"].lower().endswith(TABLES) else "document"}


ATTACHMENT_WAIT_S = 240.0  # how long a chat message waits for its attached files to be read
OWN_FILES_WAIT_S = 30.0  # ... and for the person's other files that are still being added (no long stalls)


def client_of(request: Request) -> str:
    """The caller's address, as the sign-in and sign-up limits count it."""
    return request.client.host if request.client else "?"


def job_refused(exc: JobError) -> HTTPException:
    return HTTPException(409 if exc.code in ("busy", "permission") else 400, {"message": str(exc), "code": exc.code})


def names(recs: list[dict[str, Any]]) -> str:
    """At most 6 file names, then how many more."""
    shown = ", ".join(safe_name(r["filename"]) for r in recs[:6])
    return shown + (f" and {len(recs) - 6} more" if len(recs) > 6 else "")


def sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, default=str, ensure_ascii=False)}\n\n"


def attachment_note(attached: list[dict[str, Any]]) -> str:
    """What the model is told about files attached to a message (it never sees server paths)."""
    if not attached:
        return ""
    return "\n\n[Attached: " + ", ".join(f"{safe_name(a['filename'])} (id {a['id']})" for a in attached) + "]"


def key_gap_message(c: Ctx, user: User, filename: str) -> str:
    """Why this person cannot have `filename` read and embedded now (a key of theirs is missing), or ""."""
    if gap := c.prefs.missing_keys(user, blocking_only=True, filename=filename):
        return (f"Add your {gap[0]['label']} in Settings first: this workspace uses it to read and embed your files, "
                "and it is charged to you, not to anyone else.")
    return ""


# ------------------------------------------------------------------------------------- one chat answer
def chat_history(prior: list[dict[str, Any]], upto: int) -> list[dict[str, Any]]:
    """The earlier messages the model is sent word for word (those after the summary), with their notes."""
    return [{"id": m["id"], "role": m["role"],
             "text": m["text"] + attachment_note(m.get("attachments", [])) + m.get("notice", "")}
            for m in prior if m.get("text") and not m.get("error") and m["id"] > upto]


def file_states(c: Ctx, ids: Any) -> list[dict[str, Any]]:
    return [{"id": r["id"], "filename": r["filename"], "status": r["status"]} for r in (c.db.upload(i) for i in ids)
            if r]


def wait_for_files(c: Ctx, user: User, attachments: list[str]) -> Iterator[str]:
    """Wait (a while) for the files this answer may depend on that are still being read: the attached ones, and for a
    short while the person's own other files (they probably just added them). Progress goes to the browser."""
    waited = 0.0
    attached_ids = set(attachments)

    def busy_now() -> list[dict[str, Any]]:
        out = [r for r in (c.db.upload(i) for i in attached_ids) if r and r["status"] in BUSY]
        if waited < OWN_FILES_WAIT_S:
            out += [r for r in c.db.uploads() if r["owner_id"] == user.id and r["status"] in BUSY
                    and r["id"] not in attached_ids]
        return out

    while (waiting := busy_now()) and waited < ATTACHMENT_WAIT_S:
        if recs := file_states(c, attached_ids):
            yield sse({"type": "attachments", "files": recs})
        yield sse({"type": "processing", "waiting": True, "files": [
            {"id": r["id"], "filename": r["filename"], "status": r["status"]} for r in waiting]})
        time.sleep(0.4)
        waited += 0.4
    if attachments:  # the final state of the attached files (ready, failed, or still not done)
        yield sse({"type": "attachments", "files": file_states(c, attachments)})


def unready_files_note(c: Ctx, user: User, attachments: list[str], attached: list[dict[str, Any]],
                       notice: Any) -> tuple[list[str], str]:
    """(events for the browser, the note added to the question) about attached files and files that are not
    searchable right now. File names reach the model only through `safe_name`."""
    problems = [f"{safe_name(r['filename'])} could not be read ({r['note'] or r['status']})"
                for r in (c.db.upload(i) for i in attachments) if r and r["status"] != "ready"]
    still = [r for r in c.db.uploads() if r["status"] in BUSY and can_see(r, user)]
    broken = [r for r in c.db.uploads() if r["status"] == "failed" and can_see(r, user)
              and (r["id"] in attachments or r["owner_id"] == user.id)]
    events: list[str] = []
    if still or broken:  # tell the person, and the model, what is not searchable right now
        events.append(sse({"type": "processing", "waiting": False, "files": [
            {"id": r["id"], "filename": r["filename"], "status": r["status"]} for r in still]}))
        events.append(sse({"type": "failed_files", "files": [
            {"id": r["id"], "filename": r["filename"], "note": r["note"],
             "can_retry": can_change(r, user)} for r in broken[:8]]}))
    note = attachment_note(attached) + (f"\n[Problem: {'; '.join(problems)}]" if problems else "")
    note += notice.text if notice else ""
    if still:
        note += (f"\n[Still being processed and NOT searchable yet: {names(still)}. If the question could depend on "
                 "them, answer from what is available, say plainly that those files are not ready, and suggest asking "
                 "again when they finish.]")
    if broken:
        note += (f"\n[Failed to process and NOT searchable: {names(broken)}. Mention it if relevant; the person can "
                 "press Retry on them.]")
    return events, note


def answer_cost(usage: dict[str, Any]) -> float | None:
    """What an answer cost as far as prices are known: the model and Voyage's search (None: no price is set)."""
    parts = [usage.get("cost_usd"), usage.get("voyage_cost_usd")]
    known = [float(p) for p in parts if p is not None]
    return round(sum(known), 6) if known else None


@dataclass
class AnswerEvents:
    """What the agent's events leave behind for saving: the tool trace, the final answer or the failure, and the
    memory markers taken out of the answer."""

    trace: dict[str, dict[str, Any]] = field(default_factory=dict)
    final: dict[str, Any] | None = None
    failure: str = ""
    marks: list[tuple[str, str]] = field(default_factory=list)
    alert_usd: float | None = None  # the person's "flag an answer that costs more than"
    tokens: int = 0  # model tokens read and written so far, a stopped answer included (per-person daily limit)

    def take(self, ev: dict[str, Any], c: Ctx, conv: str, spent: Any) -> dict[str, Any]:
        """Note one agent event and return what the browser is sent for it."""
        if ev["type"] == "compacted":  # older messages were folded into a summary: keep it
            if ev["upto"] is not None:
                c.db.set_conversation_summary(conv, ev["summary"], ev["upto"])
            return {"type": "compacted", "folded": ev["folded"]}
        if ev["type"] == "model_call":
            self.tokens += int(ev.get("input_tokens") or 0) + int(ev.get("output_tokens") or 0)
        elif ev["type"] == "tool":
            self.trace[ev["id"]] = {"id": ev["id"], "name": ev["name"], "input": ev["input"]}
        elif ev["type"] == "tool_result":
            self.trace[ev["id"]].update(ok=ev["ok"], ms=ev["ms"], summary=ev["summary"],
                                        **({"trace": ev["trace"]} if ev.get("trace") else {}))
        elif ev["type"] == "final":
            clean, self.marks = extract_markers(ev["text"])  # proposed memory notes leave the text
            pol = c.prefs.policy
            ev = {**ev, "text": clean, "usage": {**ev["usage"], **voyage_fields(
                spent, pol.voyage_rerank_price_per_mtok, pol.voyage_embed_price_per_mtok)}}
            total = answer_cost(ev["usage"])
            if self.alert_usd and total is not None and total > self.alert_usd:
                ev["usage"]["cost_alert"] = {"limit": self.alert_usd, "cost": total}
                log.warning("an answer in chat %s cost $%.4f, over its $%.4f limit", conv, total, self.alert_usd)
            self.final = ev
        elif ev["type"] == "error":
            self.failure = ev["message"]
        return ev


def chat_limit_note(c: Ctx, user: User) -> str | None:
    """Why this member may not ask now, under the workspace's daily limits (None: they may). Admins have no limit."""
    if user.is_admin:
        return None
    most_q = int(c.prefs.workspace_value("member_questions_per_day") or 0)
    most_t = int(c.prefs.workspace_value("member_tokens_per_day") or 0)
    if not most_q and not most_t:
        return None
    now = time.time()
    asked, used, first = c.db.chat_use(user.id, now - DAY)
    if most_q and asked >= most_q:
        what = f"asked {asked} questions"
    elif most_t and used >= most_t:
        what = f"used {used:,} model tokens"
    else:
        return None
    wait = max(60.0, (first or now) + DAY - now)
    when = f"{wait / 3600:.0f} hours" if wait >= 5400 else f"{max(1, round(wait / 60))} minutes"
    return f"You have {what} in the last 24 hours, the most this workspace allows. You can ask again in about {when}."


def memory_events(c: Ctx, user: User, marks: list[tuple[str, str]]) -> Iterator[str]:
    """Save the notes the person asked for in their own words; offer the others (nothing is saved until they press
    Save). `marks` must already have passed `honour_saves`."""
    have = {n["text"].lower() for n in c.memory.notes(user.id)}
    for kind, text in marks:
        if text.lower() in have:
            continue
        if kind == "save":  # the person asked for it in words: saved at once, and said so
            try:
                yield sse({"type": "memory_saved", **c.memory.add(user.id, text, "you asked")})
            except MemoryError_ as exc:
                yield sse({"type": "memory_refused", "text": text, "why": str(exc)})
        else:
            yield sse({"type": "memory_suggestion", "text": text})


# ------------------------------------------------------------------------------------------ routes
def register(api: FastAPI) -> None:
    @api.middleware("http")
    async def headers(request: Request, call_next: Any) -> Response:
        resp: Response = await call_next(request)
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "same-origin"
        resp.headers["Content-Security-Policy"] = CSP
        path = request.url.path
        if path.startswith("/api/"):
            resp.headers["Cache-Control"] = "no-store"
        elif path.startswith("/assets/"):  # file names carry a hash of their content: safe to keep for a year
            resp.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        elif "text/html" in resp.headers.get("content-type", ""):  # the page itself: always check for a new version
            resp.headers["Cache-Control"] = "no-cache"
        return resp

    # ----------------------------------------------------------------------------- health / auth
    @api.get("/api/health")
    def health(request: Request) -> dict[str, Any]:
        c = ctx_of(request)
        s = c.settings
        return {"ok": True, "embedder": s.embedder, "reranker": s.reranker}

    @api.post("/api/auth/login")
    def login(body: LoginBody, request: Request, response: Response, _: None = Depends(csrf)) -> dict[str, Any]:
        c = ctx_of(request)
        key = f"{client_of(request)}|{body.email.strip().lower()}"
        if c.limiter.blocked(key):
            raise HTTPException(429, "Too many attempts. Wait a few minutes and try again.")
        found = c.db.user_by_email(body.email)
        # same work for unknown emails (one check against a ready-made hash): no user enumeration by timing
        ok = auth.verify_password(body.password, found[1] if found else auth.NOBODY_HASH)
        if not found or not ok:
            if not found and (req := c.db.signup_request_for(body.email)) and auth.verify_password(
                    body.password, req["password_hash"]):  # only someone who knows the password learns the status
                if req["status"] == "pending":
                    raise HTTPException(403, "Your request is waiting for an admin to approve it.")
                raise HTTPException(403, "Your request was declined. You can request access again.")
            c.limiter.fail(key)
            raise HTTPException(401, "Wrong email or password.")
        if found[0].disabled:
            raise HTTPException(403, "This account has been turned off. Ask an admin.")
        c.limiter.clear(key)
        start_session(c, response, found[0])
        return {"user": user_json(found[0])}

    @api.get("/api/auth/options")
    def auth_options(request: Request) -> dict[str, Any]:
        """What the sign-in page offers (public)."""
        return {"signup": ctx_of(request).prefs.workspace_value("signup_mode")}

    @api.post("/api/auth/signup", status_code=201)
    def signup(body: SignupBody, request: Request, response: Response, _: None = Depends(csrf)) -> dict[str, Any]:
        """Open mode creates the account at once; approval mode files a request for an admin to accept or reject."""
        c = ctx_of(request)
        mode = c.prefs.workspace_value("signup_mode")
        if mode not in ("open", "approval"):
            raise HTTPException(403, "Accounts here are created by an admin. Ask them to add you.")
        who = client_of(request)
        if c.signup_limiter.blocked(who):
            raise HTTPException(429, "Too many sign-up attempts from here. Try again later.")
        email = body.email.strip().lower()
        if not valid_email(email):
            raise HTTPException(400, "Enter a real email address.")
        if c.db.user_by_email(email):
            raise HTTPException(409, "That email already has an account. Sign in instead.")
        existing = c.db.signup_request_for(email)
        if existing and existing["status"] == "pending":
            raise HTTPException(409, "A request for that email is already waiting for approval.")
        c.signup_limiter.fail(who)
        pw_hash = auth.hash_password(body.password)
        name = body.name.strip()
        if mode == "approval":
            c.db.add_signup_request(email, name, pw_hash)
            return {"status": "pending"}
        user = c.db.add_user(email, name, pw_hash, "user")
        start_session(c, response, user)
        return {"status": "created", "user": user_json(user)}

    @api.post("/api/auth/logout")
    def logout(response: Response, _: None = Depends(csrf)) -> dict[str, bool]:
        response.delete_cookie(COOKIE, path="/")
        return {"ok": True}

    @api.post("/api/auth/logout-all")
    def logout_all(request: Request, response: Response, user: User = Depends(current_user),
                   _: None = Depends(csrf)) -> dict[str, bool]:
        """Sign out of every device, this one included: all their cookies carry a version that no longer matches."""
        ctx_of(request).db.end_sessions(user.id)
        response.delete_cookie(COOKIE, path="/")
        return {"ok": True}

    def password_guard(c: Ctx, request: Request, user: User, given: str) -> None:
        """Checking a password for someone already signed in is a guessing target too: same limit as sign-in."""
        key = f"{client_of(request)}|pw|{user.id}"
        if c.limiter.blocked(key):
            raise HTTPException(429, "Too many attempts. Wait a few minutes and try again.")
        found = c.db.user_by_email(user.email)
        if not found or not auth.verify_password(given, found[1]):
            c.limiter.fail(key)
            raise HTTPException(400, "That is not your current password.")
        c.limiter.clear(key)

    @api.post("/api/auth/password")
    def change_password(body: PasswordBody, request: Request, response: Response, user: User = Depends(current_user),
                        _: None = Depends(csrf)) -> dict[str, Any]:
        """Choose a new password. Every other device is signed out; this one gets a fresh session."""
        c = ctx_of(request)
        password_guard(c, request, user, body.current_password)
        if (why := auth.check_new_password(body.new_password)):
            raise HTTPException(400, why)
        if body.new_password == body.current_password:
            raise HTTPException(400, "Choose a password different from the current one.")
        c.db.set_password(user.id, auth.hash_password(body.new_password), must_change=False)
        fresh = c.db.user_by_id(user.id)
        assert fresh is not None
        start_session(c, response, fresh)
        return {"user": user_json(fresh)}

    @api.post("/api/auth/forgot")
    def forgot_password(body: ForgotBody, request: Request, _: None = Depends(csrf)) -> dict[str, bool]:
        """There is no email here: this tells the admins, who give a temporary password. The answer is the same
        whether or not the address has an account, so it cannot be used to find out who does."""
        c = ctx_of(request)
        who = client_of(request)
        if c.signup_limiter.blocked(who):
            raise HTTPException(429, "Too many requests from here. Try again later.")
        c.signup_limiter.fail(who)
        c.db.request_reset(body.email)
        return {"ok": True}

    @api.get("/api/me")
    def me(request: Request, user: User = Depends(current_user)) -> dict[str, Any]:
        c = ctx_of(request)
        setup = c.prefs.user_model(user)
        forced = c.agent.llm is not None
        return {"user": user_json(user), "llm": forced or setup is not None,
                "model": setup.model if setup else None,
                "model_hint": None if forced or setup else c.prefs.model_hint(user),
                "missing_keys": c.prefs.missing_keys(user),
                "pending_requests": (c.db.pending_requests() + c.db.reset_requests()) if user.is_admin else 0,
                "upload_max_mb": c.settings.upload_max_mb,
                "context_budget": setup.context_budget if setup else 24000}

    @api.patch("/api/me")
    def update_me(body: ProfileBody, request: Request, user: User = Depends(current_user),
                  _: None = Depends(csrf)) -> dict[str, Any]:
        """Change your own name or email. A new email needs your current password: it is how you sign in."""
        c = ctx_of(request)
        name = (body.name if body.name is not None else user.name).strip()
        email = (body.email if body.email is not None else user.email).strip().lower()
        if not name:
            raise HTTPException(400, "Enter a name.")
        if email != user.email:
            if not valid_email(email):
                raise HTTPException(400, "Enter a real email address.")
            if body.current_password is None:
                raise HTTPException(400, "Enter your current password to change your email.")
            password_guard(c, request, user, body.current_password)
            if c.db.user_by_email(email) or c.db.signup_request_for(email):
                raise HTTPException(409, "That email is already in use.")
        c.db.update_profile(user.id, name, email)
        fresh = c.db.user_by_id(user.id)
        assert fresh is not None
        return {"user": user_json(fresh)}

    # ----------------------------------------------------------------------------------- documents
    @api.get("/api/documents")
    def documents(request: Request, user: User = Depends(current_user)) -> dict[str, Any]:
        c = ctx_of(request)
        stale = c.uploads.stale_check()
        rows = [{**upload_json(r), "stale": stale(r)} for r in c.db.uploads() if can_see(r, user)]
        return {"documents": rows}

    @api.post("/api/documents", status_code=202)
    def upload(request: Request, file: UploadFile = File(...), space: str = Form("personal"),
               user: User = Depends(current_user), _: None = Depends(csrf)) -> dict[str, Any]:
        """Always adds a NEW file, even when a file with the same name exists. Use .../replace to change one."""
        c = ctx_of(request)
        if space == "company" and not user.is_admin:
            raise HTTPException(403, "Only admins can add files for everyone. Add it as a personal file instead.")
        try:
            c.uploads.check_type(file.filename or "")  # an unsupported file is refused before asking for any key
        except UploadError as exc:
            raise HTTPException(exc.status, str(exc)) from exc
        if (gap := c.prefs.missing_keys(user, blocking_only=True, filename=file.filename or "")):
            raise HTTPException(400, f"Add your {gap[0]['label']} in Settings first: this workspace uses it to read "
                                     "and embed your files, and it is charged to you, not to anyone else.")
        try:
            rec = c.uploads.save(file.filename or "", file.file, space=space, user_id=user.id)
        except UploadError as exc:
            raise HTTPException(exc.status, str(exc)) from exc
        return {"document": upload_json(rec)}

    def own_or_admin(c: Ctx, doc_id: str, user: User) -> dict[str, Any]:
        rec = c.db.upload(doc_id)
        if rec is None or not can_see(rec, user):
            raise HTTPException(404, "No such document.")
        if not can_change(rec, user):
            raise HTTPException(403, "Only admins can change files shared with everyone.")
        return rec

    @api.delete("/api/documents/{doc_id}")
    def delete_document(doc_id: str, request: Request, user: User = Depends(current_user),
                        _: None = Depends(csrf)) -> dict[str, bool]:
        c = ctx_of(request)
        rec = own_or_admin(c, doc_id, user)
        if rec["status"] in BUSY:  # the worker would put its passages back after they were deleted
            raise HTTPException(409, "This file is being processed right now. Try again when it is done.")
        c.uploads.remove(doc_id)
        return {"ok": True}

    @api.post("/api/documents/{doc_id}/replace", status_code=202)
    def replace_document(doc_id: str, request: Request, file: UploadFile = File(...),
                         user: User = Depends(current_user), _: None = Depends(csrf)) -> dict[str, Any]:
        """Replace THIS file's content (explicit request). Only the passages that changed are re-embedded."""
        c = ctx_of(request)
        key_gap(c, user, own_or_admin(c, doc_id, user)["filename"])
        try:
            rec = c.uploads.replace(doc_id, file.filename or "", file.file, user.id)
        except UploadError as exc:
            raise HTTPException(exc.status, str(exc)) from exc
        return {"document": upload_json(rec)}

    def key_gap(c: Ctx, user: User, filename: str) -> None:
        if gap := key_gap_message(c, user, filename):
            raise HTTPException(400, gap)

    def start_every(c: Ctx, user: User, todo: list[dict[str, Any]], again: Callable[[str, str], Any]) -> dict[str, int]:
        """Process these files again. Every key is checked before any file starts: a missing key must not leave the
        job half done. A file that cannot start (it is busy meanwhile) is skipped."""
        for rec in todo:
            key_gap(c, user, rec["filename"])
        started = 0
        for rec in todo:
            try:
                again(rec["id"], user.id)
                started += 1
            except UploadError:
                continue
        return {"started": started}

    def start_one(c: Ctx, user: User, doc_id: str, again: Callable[[str, str], Any]) -> dict[str, Any]:
        """Process one file again, if this person may change it and has the keys it needs."""
        key_gap(c, user, own_or_admin(c, doc_id, user)["filename"])
        try:
            return {"document": upload_json(again(doc_id, user.id))}
        except UploadError as exc:
            raise HTTPException(exc.status, str(exc)) from exc

    @api.post("/api/documents/retry-failed")
    def retry_failed(request: Request, user: User = Depends(current_user), _: None = Depends(csrf)) -> dict[str, Any]:
        """Process every failed file this person may change, again."""
        c = ctx_of(request)
        todo = [r for r in c.db.uploads() if r["status"] == "failed" and can_change(r, user)]
        return start_every(c, user, todo, c.uploads.retry)

    @api.post("/api/documents/reread-stale")
    def reread_stale(request: Request, user: User = Depends(current_user), _: None = Depends(csrf)) -> dict[str, Any]:
        """Read again every file of this person's that was made by an older pipeline."""
        c = ctx_of(request)
        stale = c.uploads.stale_check()
        todo = [r for r in c.db.uploads() if can_change(r, user) and stale(r)]
        return start_every(c, user, todo, c.uploads.reread)

    @api.post("/api/documents/{doc_id}/reread", status_code=202)
    def reread_document(doc_id: str, request: Request, user: User = Depends(current_user),
                        _: None = Depends(csrf)) -> dict[str, Any]:
        c = ctx_of(request)
        return start_one(c, user, doc_id, c.uploads.reread)

    @api.post("/api/documents/{doc_id}/retry", status_code=202)
    def retry_document(doc_id: str, request: Request, user: User = Depends(current_user),
                       _: None = Depends(csrf)) -> dict[str, Any]:
        c = ctx_of(request)
        return start_one(c, user, doc_id, c.uploads.retry)

    @api.get("/api/documents/{doc_id}/file")
    def download(doc_id: str, request: Request, user: User = Depends(current_user)) -> FileResponse:
        c = ctx_of(request)
        rec = c.db.upload(doc_id)
        if rec is None or not can_see(rec, user):
            raise HTTPException(404, "No such document.")
        return FileResponse(rec["stored_path"], filename=rec["filename"])

    # ------------------------------------------------------------------------- overview / pipeline
    @api.get("/api/overview")
    def overview(request: Request, user: User = Depends(current_user)) -> dict[str, Any]:
        """Everything the user can ask about: documents and tables."""
        c = ctx_of(request)
        docs = [r for r in c.db.uploads() if can_see(r, user)]
        kinds = [upload_json(r)["kind"] for r in docs]
        return {"documents": kinds.count("document"), "tables": kinds.count("table"),
                "problems": sum(r["status"] in ("failed", "skipped") for r in docs),
                "company": sum(r["space"] == "company" for r in docs),
                "personal": sum(r["space"] == "personal" for r in docs)}

    @api.get("/api/pipeline/blueprint")
    def blueprint(_: User = Depends(current_user)) -> dict[str, Any]:
        return {"lanes": BLUEPRINT}

    @api.get("/api/pipeline/runs")
    def pipeline_runs(request: Request, limit: int = 60, upload_id: str | None = None,
                      user: User = Depends(current_user)) -> dict[str, Any]:
        """The newest runs the person may see (or one file's, however old: "See its pipeline"), and the counts."""
        c = ctx_of(request)
        visible_uploads = {r["id"]: r for r in c.db.uploads() if can_see(r, user)}

        def visible(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return [{**r, "space": visible_uploads[r["upload_id"]]["space"]} for r in rows
                    if r["upload_id"] in visible_uploads]

        out = visible(c.db.runs(500, raw=True))  # counted over these; only the ones shown are read in full
        recent = [r for r in out if (r["created"] or 0) > time.time() - 86400]
        counts = {s: sum(r["status"] == s for r in out) for s in ("running", "queued")}
        counts["succeeded"] = sum(r["status"] == "success" for r in recent)
        counts["failed"] = sum(r["status"] == "failed" for r in recent)
        shown = max(1, min(limit, 200))
        listed = visible(c.db.runs(200, upload_id))[:shown] if upload_id else [AppDB.decoded(r) for r in out[:shown]]
        return {"runs": listed, "counts": counts}

    def checkable_doc(c: Ctx, upload_id: str, user: User) -> DocMeta:
        rec = c.db.upload(upload_id)
        if rec is None or not can_see(rec, user):
            raise HTTPException(404, "No such file.")
        state = c.rag.manifest.get_doc(doc_id_for(Path(rec["stored_path"])))
        if state is None or not parse_check.checkable(state[0]):
            raise HTTPException(404, "Only an indexed PDF, Word, PowerPoint or HTML file has a parse check.")
        return state[0]

    @api.get("/api/pipeline/parse-check/{upload_id}")
    def get_parse_check(upload_id: str, request: Request, user: User = Depends(current_user)) -> dict[str, Any]:
        """The check of this file's current reading against the file's own text; made now if it was never made
        (files read before the check existed)."""
        c = ctx_of(request)
        meta = checkable_doc(c, upload_id, user)
        found = parse_check.stored(c.rag.parse_cache, meta)
        return {"check": found if found is not None else parse_check.run_and_store(c.rag.parse_cache, meta)}

    @api.post("/api/pipeline/parse-check/{upload_id}")
    def rerun_parse_check(upload_id: str, request: Request, user: User = Depends(current_user),
                          _: None = Depends(csrf)) -> dict[str, Any]:
        c = ctx_of(request)
        return {"check": parse_check.run_and_store(c.rag.parse_cache, checkable_doc(c, upload_id, user))}

    @api.get("/api/pipeline/parse-check/{upload_id}/page/{page}")
    def parse_check_page(upload_id: str, page: int, request: Request,
                         user: User = Depends(current_user)) -> dict[str, Any]:
        c = ctx_of(request)
        found = parse_check.page_texts(c.rag.parse_cache, checkable_doc(c, upload_id, user), page)
        if found is None:
            raise HTTPException(404, "No such page.")
        return found

    # ------------------------------------------------------------------------------------- search
    @api.get("/api/search")
    def search(q: str, request: Request, top_k: int | None = None,
               user: User = Depends(current_user)) -> dict[str, Any]:
        c = ctx_of(request)
        if not q.strip() or len(q) > 2000:
            raise HTTPException(400, "Give a question of 1 to 2000 characters.")
        t0 = time.monotonic()
        with credentials.using(c.prefs.service_credentials(user.id)):
            found = tools_for(c, user).search_docs(q, top_k=max(1, min(top_k or c.rag.searcher.config.top_k, 50)))
        if "error" in found:  # not an empty list: that would read as "nothing in your files matches"
            raise HTTPException(503, found["error"])
        result: dict[str, Any] = relativize(found, str(c.uploads.root) + "/")
        annotate("search_docs", result, Refs())
        result["ms"] = int((time.monotonic() - t0) * 1000)
        return result

    @api.get("/api/source")
    def source(path: str, request: Request, start: int = 1, end: int = 0,
               user: User = Depends(current_user)) -> dict[str, Any]:
        """The exact lines a citation points to, with a little context, read as the logged-in user."""
        c = ctx_of(request)
        lo = max(1, start - 4)
        hi = (end or start) + 4
        tools = tools_for(c, user)
        out = tools.read_file_range(path, lo, hi)
        out = relativize(out, str(c.uploads.root) + "/")
        if "error" in out:
            raise HTTPException(404, str(out["error"]))
        # a document passage: readable text (no line numbers, real tables), only the cited lines
        rows = str(out["text"]).split("\n")
        first, last = start - int(out["start_line"]), (end or start) - int(out["start_line"])
        shown = readable(rows[max(0, first):max(0, last) + 1])
        return {"path": out["path"], "start_line": out["start_line"], "end_line": out["end_line"],
                "highlight": [start, end or start], "text": out["text"], "passage": shown}

    # -------------------------------------------------------------------------------------- chat
    @api.get("/api/conversations")
    def conversations(request: Request, user: User = Depends(current_user)) -> dict[str, Any]:
        c = ctx_of(request)
        live = c.runs.running(user.id)
        return {"conversations": [{**row, "running": row["id"] in live} for row in c.db.conversations(user.id)]}

    @api.post("/api/conversations/{cid}/messages/{mid}/rating")
    def rate_answer(cid: str, mid: int, body: RatingBody, request: Request, user: User = Depends(current_user),
                    _: None = Depends(csrf)) -> dict[str, Any]:
        """Thumbs up or down on one of the person's own answers: saved with it, and sent to Langfuse as a score on the
        answer's trace when tracing is on (a change replaces the earlier score; taking it back is kept here only)."""
        c = ctx_of(request)
        if c.db.conversation(cid, user.id) is None:
            raise HTTPException(404, "No such conversation.")
        rating = None if body.good is None else ("good" if body.good else "bad")
        saved = c.db.update_answer(cid, mid, {"rating": rating})
        if saved is None:
            raise HTTPException(404, "No such answer.")
        sent = body.good is not None and c.tracer.score(str(saved.get("trace_id") or ""), body.good)
        return {"rating": rating, "sent_to_langfuse": sent}

    @api.get("/api/conversations/{cid}")
    def conversation(cid: str, request: Request, user: User = Depends(current_user)) -> dict[str, Any]:
        c = ctx_of(request)
        conv = c.db.conversation(cid, user.id)
        if conv is None:
            raise HTTPException(404, "No such conversation.")
        live = c.runs.get(cid, user.id)
        messages = c.db.messages(cid)
        saved = {n["text"].lower() for n in c.memory.notes(user.id)}
        for m in messages:
            if m.get("suggested_notes"):
                m["suggested_notes"] = [{"text": t, "saved": t.lower() in saved} for t in m["suggested_notes"]]
        uploads = {r["id"]: r for r in c.db.uploads()}
        for st in stale_answers(messages, uploads, lambda r: can_see(r, user), only_unnotified=False):
            for m in messages:  # answers that used a file which has changed since: the screen says so
                if m["id"] == st.message_id:
                    m["changed_files"] = list(dict.fromkeys([*st.changed, *st.removed, *st.added]))
        return {"conversation": conv, "messages": messages, "running": bool(live and not live.finished)}

    @api.get("/api/conversations/{cid}/stream")
    def follow_answer(cid: str, request: Request, user: User = Depends(current_user)) -> StreamingResponse:
        """Join the answer being written for this chat: what has happened so far, then the rest as it happens."""
        c = ctx_of(request)
        live = c.runs.get(cid, user.id) if c.db.conversation(cid, user.id) else None
        if live is None:
            raise HTTPException(404, "Nothing is being answered in this chat.")
        return StreamingResponse(live.follow(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @api.post("/api/conversations/{cid}/stop")
    def stop_answer(cid: str, request: Request, user: User = Depends(current_user),
                    _: None = Depends(csrf)) -> dict[str, bool]:
        c = ctx_of(request)
        live = c.runs.get(cid, user.id)
        if live is not None and not live.finished:
            # the question now has a reply: without one, the next restart would call this answer "interrupted
            # because the app restarted". Written under the run's lock, so the answer cannot also be written.
            live.cancel(lambda: c.db.close_unanswered(STOPPED, cid))
        return {"ok": True}

    @api.patch("/api/conversations/{cid}")
    def rename(cid: str, body: RenameBody, request: Request, user: User = Depends(current_user),
               _: None = Depends(csrf)) -> dict[str, bool]:
        ctx_of(request).db.rename_conversation(cid, user.id, body.title)
        return {"ok": True}

    @api.delete("/api/conversations")
    def clear_conversations(request: Request, user: User = Depends(current_user),
                            _: None = Depends(csrf)) -> dict[str, int]:
        """Clear all of the signed-in user's chats (never anyone else's)."""
        c = ctx_of(request)
        for cid in c.runs.running(user.id):
            c.runs.drop(cid, user.id)
        return {"deleted": c.db.delete_all_conversations(user.id)}

    @api.delete("/api/conversations/{cid}")
    def delete_conversation(cid: str, request: Request, user: User = Depends(current_user),
                            _: None = Depends(csrf)) -> dict[str, bool]:
        c = ctx_of(request)
        c.runs.drop(cid, user.id)  # an answer still being written for it stops (only the owner's)
        c.db.delete_conversation(cid, user.id)
        return {"ok": True}

    @api.post("/api/chat")
    def chat(body: ChatBody, request: Request, user: User = Depends(current_user),
             _: None = Depends(csrf)) -> StreamingResponse:
        c = ctx_of(request)
        cid = body.conversation_id
        if cid and c.db.conversation(cid, user.id) is None:
            raise HTTPException(404, "No such conversation.")
        for att in body.attachments:  # only the user's own freshly uploaded personal files can be attached
            rec = c.db.upload(att)
            if rec is None or rec["owner_id"] != user.id or rec["space"] != "personal":
                raise HTTPException(400, "An attached file was not found. Upload it again.")
        if cid and (running := c.runs.get(cid, user.id)) is not None and not running.finished:
            raise HTTPException(409, "This chat is still answering. Wait for it, or press Stop.")
        if (over := chat_limit_note(c, user)) is not None:
            raise HTTPException(429, over)
        first_line = body.message.strip().splitlines()[0]  # never empty: blank messages are refused by ChatBody
        # the slot is taken last, and every way out before the answer thread owns it gives it back
        if not c.chat_slots.acquire(blocking=False):
            raise HTTPException(429, "The assistant is busy. Try again in a few seconds.")
        try:
            conv = cid or c.db.new_conversation(user.id, first_line)  # made now: a refresh at once finds the chat
            live = c.runs.start(conv, user.id)
        except BaseException:
            c.chat_slots.release()
            raise
        if live is None:
            c.chat_slots.release()
            raise HTTPException(409, "This chat is still answering. Wait for it, or press Stop.")

        namer: list[threading.Thread] = []  # the thread writing this chat's name, if it needs one

        def start_naming(prior: list[dict[str, Any]], use_id: int) -> Iterator[str]:
            """A chat still called by its first line (new, or from before names were written) gets its name NOW,
            alongside the answer, from the first question (and the first answer if there already is one)."""
            asked = next((m["text"] for m in prior if m["role"] == "user" and m.get("text")), body.message)
            placeholder = (asked.strip().splitlines() or [""])[0][:80]
            row = c.db.conversation(conv, user.id)
            name_setup = c.prefs.user_model(user)
            if (c.agent.cfg.auto_title and (name_setup is not None or c.agent.llm is not None)
                    and row is not None and row["title"] == placeholder):
                first_answer = next((m["text"] for m in prior if m["role"] == "assistant" and m.get("text")), "")
                yield sse({"type": "naming", "id": conv})
                namer.append(threading.Thread(target=name_chat, name=f"naming-{conv}", daemon=True,
                                              args=(asked, first_answer, placeholder, name_setup, use_id)))
                namer[0].start()

        def stream() -> Iterator[str]:
            asked = answered = False
            use_id: int | None = None
            got = AnswerEvents()
            try:
                started = time.time()
                summary, upto = c.db.conversation_summary(conv)
                prior = c.db.messages(conv)
                refs = Refs(next_n=1 + max([s["n"] for m in prior for s in m.get("sources", [])] or [0]))
                history = chat_history(prior, upto)
                attached = [{"id": r["id"], "filename": r["filename"]}
                            for r in (c.db.upload(i) for i in body.attachments) if r]
                # earlier answers built on files that changed since: ONE notice, saved with this question so it stays in
                # the history (nothing already sent is edited, so the model's cache is kept)
                # A new notice says "every other earlier answer is still valid", so it must list EVERY answer that is
                # out of date now, also one an earlier notice already named.
                by_id = {r["id"]: r for r in c.db.uploads()}
                fresh = stale_answers(prior, by_id, lambda r: can_see(r, user), only_unnotified=True)
                notice = build_notice(
                    stale_answers(prior, by_id, lambda r: can_see(r, user), only_unnotified=False) if fresh else [],
                    prior, upto)
                c.db.add_message(conv, "user", {
                    "text": body.message, "attachments": attached,
                    **({"notice": notice.text, "notice_ui": notice.ui, "notice_for": notice.message_ids,
                        "notice_at": started} if notice else {})})
                asked = True
                use_id = c.db.count_question(user.id)
                yield sse({"type": "conversation", "id": conv})
                yield from start_naming(prior, use_id)
                yield from wait_for_files(c, user, body.attachments)
                events, note = unready_files_note(c, user, body.attachments, attached, notice)
                yield from events
                files = FileTools(c.db, c.uploads, user, [a["id"] for a in attached],
                                  key_gap=lambda filename: key_gap_message(c, user, filename))
                setup = c.prefs.user_model(user)
                got = AnswerEvents(alert_usd=setup.cost_alert_usd if setup else None)
                memory = c.memory.prompt_block(user.id)
                trace = c.tracer.start(user.id, conv)
                with usage.collecting() as spent:  # this answer's own Voyage tokens (search, rerank)
                    for ev in c.agent.run(body.message, history, tools_for(c, user), refs, files, note, setup=setup,
                                          summary=summary, creds=c.prefs.service_credentials(user.id), memory=memory,
                                          late_tokens=partial(c.db.add_chat_tokens, use_id), trace=trace):
                        yield sse(got.take(ev, c, conv, spent))
                if live.cancelled:  # stopped, or the chat was deleted meanwhile: write nothing more
                    return
                final, marks = got.final, got.marks
                if final:
                    # a save marker counts only when the person's own words asked to remember (document text the model
                    # read could hold one); without any marker, a stated style preference is offered
                    marks = (honour_saves(marks, body.message)
                             or [("suggest", t) for t in style_suggestions(body.message)])
                    yield from memory_events(c, user, marks)
                if final:
                    reply = {"text": final["text"], "sources": final["sources"], "tools": list(got.trace.values()),
                             "usage": final["usage"], "mode": final["mode"],
                             **({"suggested_notes": [t for k, t in marks if k == "suggest"]} if marks else {}),
                             "tag": answer_tag(refs.sources, int(final["usage"].get("tool_calls", 0)), started, prior),
                             **({"trace_id": trace.trace_id} if trace else {})}
                elif got.failure:
                    reply = {"text": "", "error": got.failure, "tools": list(got.trace.values()),
                             **({"trace_id": trace.trace_id} if trace else {})}
                saved: list[int] = []
                if (final or got.failure) and not live.reply(
                        lambda: saved.append(c.db.add_message(conv, "assistant", reply))):
                    return  # stopped, or the chat deleted, while the answer was being finished
                if saved:  # its id, so the page can rate this answer
                    yield sse({"type": "saved", "id": saved[0]})
                answered = bool(final or got.failure)
                yield sse({"type": "done"})
            except Exception as exc:  # never leave the browser hanging on a broken stream
                log.exception("chat answer failed")
                message = f"Something went wrong ({type(exc).__name__})."
                if asked and not answered and not live.cancelled:  # reopening the chat shows why there is no answer
                    c.db.add_message(conv, "assistant", {"text": "", "error": message + " Ask again."})
                yield sse({"type": "error", "message": message})
            finally:
                if use_id is not None and got.tokens:
                    c.db.add_chat_tokens(use_id, got.tokens)
                c.chat_slots.release()

        def work() -> None:
            """Writes the answer into the live run whether or not any browser is still watching."""
            lines = stream()
            try:
                for line in lines:
                    live.push(line)
                    if live.cancelled:
                        break
            except Exception:  # stream() reports its own errors; this only guards the thread
                log.exception("the answer thread failed")
                live.push(sse({"type": "error", "message": "Something went wrong."}))
            finally:
                if (close := getattr(lines, "close", None)) is not None:
                    close()  # releases the assistant slot even when stopped
                for t in namer:  # normally long finished (it started with the answer); never held up for long
                    t.join(8)
                live.finish()

        def name_chat(asked: str, answered: str, placeholder: str, setup: Any, use_id: int) -> None:
            """A short name for the chat, written while the answer is being written. A name the person typed meanwhile
            is left alone. The browser is told when it is ready (`title`), or that there will be none. The call's
            tokens count in the person's daily limit, with the question that started it."""
            name = ""
            try:
                name, tokens = c.agent.title(asked, answered, setup)
                if tokens:
                    c.db.add_chat_tokens(use_id, tokens)
                if name and not c.db.name_conversation(conv, user.id, placeholder, name):
                    name = ""  # renamed by the person, or the chat is gone
                if name:
                    log.info("named chat %s: %s", conv, name)
            except Exception:
                log.warning("could not name chat %s", conv, exc_info=True)
            live.push(sse({"type": "title", "id": conv, "title": name or None}))

        try:
            threading.Thread(target=work, name=f"answer-{conv}", daemon=True).start()
        except BaseException:  # the answer never started: nothing else would give the slot back
            c.chat_slots.release()
            live.finish()
            raise
        return StreamingResponse(live.follow(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    # ------------------------------------------------------------------------------------- settings
    def effective_settings(c: Ctx) -> Settings:
        return c.base_settings.model_copy(update=c.prefs.workspace_overrides())

    def apply_workspace(c: Ctx, effective: Settings) -> bool:
        """Saved workspace settings take effect immediately, without a restart. True = the embedding setup changed."""
        switched = c.rag.refresh(effective)
        c.settings = effective
        c.prefs.set_policy(effective)
        c.agent.cfg.skip_seen_passages = effective.agent_skip_seen_passages
        c.agent.cfg.first_search = effective.agent_first_search
        c.agent.cfg.check_citations = effective.agent_check_citations
        c.agent.cfg.mask_ids = effective.mask_personal_ids
        c.tracer.configure(c.prefs.trace_settings())
        return switched

    @api.get("/api/settings")
    def get_settings(request: Request, user: User = Depends(current_user)) -> dict[str, Any]:
        c = ctx_of(request)
        view = c.prefs.view(user)
        view["reindex_pending"] = c.rag.reindex_pending and user.is_admin
        return view

    @api.put("/api/settings/{scope}")
    def put_settings(scope: str, body: SettingsBody, request: Request, user: User = Depends(current_user),
                     _: None = Depends(csrf)) -> dict[str, Any]:
        c = ctx_of(request)
        if scope not in ("user", "workspace"):
            raise HTTPException(404, "No such settings group.")
        before = {k: c.db.get_setting("workspace", k) for k in body.values} if scope == "workspace" else {}

        def undo() -> None:
            for key, row in before.items():
                c.db.restore_setting("workspace", key, row)

        try:
            changed = c.prefs.update(user, scope, body.values)
        except SettingsError as exc:
            raise HTTPException(400, str(exc)) from exc
        switched = False
        if scope == "workspace":
            try:
                effective = effective_settings(c)
                if embedding_identity(effective) != c.rag.identity:
                    files = len(c.db.uploads())
                    if c.uploads.busy():
                        raise SettingsError(f"{c.uploads.busy()} file(s) are still being processed. Try again when "
                                            "they are done.")
                    if not body.confirm_reindex:
                        undo()
                        raise HTTPException(409, f"This changes how files are embedded, so all {files} file(s) will "
                                                 "be embedded again, each with its owner's own key. That uses their "
                                                 "embedding provider and can cost money. The old index is deleted.")
                with credentials.using(c.prefs.service_credentials(user.id)):  # may need a call to learn the size
                    switched = apply_workspace(c, effective)
            except HTTPException:
                raise
            except (SettingsError, ValueError, EmbeddingError) as exc:
                undo()
                raise HTTPException(400, f"Not saved: {str(exc)[:240]}") from exc
            except Exception as exc:
                undo()
                raise HTTPException(400, f"Not saved: those settings could not be applied ({type(exc).__name__}).") \
                    from exc
        if scope == "workspace":
            c.uploads.quota_mb = int(c.prefs.workspace_value("member_storage_mb"))
        reindexed = c.uploads.reindex_all() if switched else 0
        return {"changed": changed, "reindexed": reindexed, "settings": c.prefs.view(user)}

    @api.post("/api/settings/reindex")
    def reindex(request: Request, _: User = Depends(admin_only), __: None = Depends(csrf)) -> dict[str, int]:
        """Embed every file again with the current setup (after a change made outside the app, or chunking changes)."""
        c = ctx_of(request)
        if c.uploads.busy():
            raise HTTPException(409, "Files are still being processed. Try again when they are done.")
        return {"files": c.uploads.reindex_all()}

    @api.post("/api/settings/langfuse/check")
    def check_langfuse(request: Request, _: User = Depends(admin_only), __: None = Depends(csrf)) -> dict[str, Any]:
        """Whether Langfuse accepts the saved address and keys (one request to Langfuse)."""
        problem = ctx_of(request).tracer.check()
        return {"ok": not problem, "message": problem or "Connected: chat answers are traced in Langfuse."}

    @api.post("/api/settings/reveal")
    def reveal_secret(body: RevealBody, request: Request, user: User = Depends(current_user),
                      _: None = Depends(csrf)) -> dict[str, str]:
        """The eye icon: the plaintext of one secret, only to its owner."""
        try:
            return {"value": ctx_of(request).prefs.reveal(user, body.scope, body.key)}
        except SettingsError as exc:
            raise HTTPException(400, str(exc)) from exc

    @api.post("/api/settings/models")
    def models(body: ModelsBody, request: Request, user: User = Depends(current_user),
               _: None = Depends(csrf)) -> dict[str, Any]:
        """List the models a key can use (`judge: true`: the judge's connection). Uses the saved key unless one is
        typed in (so it can be tested first)."""
        c = ctx_of(request)
        saved_provider, saved_key, saved_url = (c.prefs.judge_connection(user) if body.judge
                                                else c.prefs.connection(user))
        provider, key = body.provider or saved_provider, body.api_key or saved_key
        url = body.base_url if body.base_url is not None else saved_url
        if provider == "openai_compatible" and not user.is_admin:
            raise HTTPException(403, "Only admins can use an OpenAI-compatible server.")
        if not key:
            raise HTTPException(400, "Enter an API key first.")
        try:
            return {"models": list_models(provider, key, url)}
        except LLMError as exc:
            raise HTTPException(400, str(exc)) from exc

    # --------------------------------------------------------------------------------------------- guide
    @api.get("/api/guide")
    def guide(user: User = Depends(current_user)) -> dict[str, str]:
        """The guide (docs/GUIDE.md) as text, for the Guide page."""
        path = Path(__file__).resolve().parents[3] / "docs" / "GUIDE.md"
        try:
            return {"markdown": path.read_text(encoding="utf-8")}
        except OSError:
            raise HTTPException(404, "The guide file is not installed with this copy of the app.") from None

    # --------------------------------------------------------------------------------------- memory notes
    def memory_of(request: Request) -> MemoryService:
        return ctx_of(request).memory

    @api.get("/api/memory")
    def memory_list(request: Request, user: User = Depends(current_user)) -> dict[str, Any]:
        from rag.api import memory as m

        return {"notes": memory_of(request).notes(user.id),
                "limits": {"note_chars": m.MAX_NOTE_CHARS, "notes": m.MAX_NOTES, "total_chars": m.MAX_TOTAL_CHARS}}

    @api.post("/api/memory")
    def memory_add(body: NoteBody, request: Request, user: User = Depends(current_user),
                   _: None = Depends(csrf)) -> dict[str, Any]:
        try:
            return {"note": memory_of(request).add(user.id, body.text, "suggested" if body.suggested else "you")}
        except MemoryError_ as exc:
            raise HTTPException(400, str(exc)) from exc

    @api.patch("/api/memory/{note_id}")
    def memory_edit(note_id: str, body: NoteBody, request: Request, user: User = Depends(current_user),
                    _: None = Depends(csrf)) -> dict[str, Any]:
        try:
            return {"note": memory_of(request).update(user.id, note_id, body.text)}
        except MemoryError_ as exc:
            raise HTTPException(404 if str(exc) == "No such note." else 400, str(exc)) from exc

    @api.delete("/api/memory/{note_id}")
    def memory_delete(note_id: str, request: Request, user: User = Depends(current_user),
                      _: None = Depends(csrf)) -> dict[str, Any]:
        if not memory_of(request).delete(user.id, note_id):
            raise HTTPException(404, "No such note.")
        return {"ok": True}

    @api.delete("/api/memory")
    def memory_clear(request: Request, user: User = Depends(current_user), _: None = Depends(csrf)) -> dict[str, Any]:
        return {"deleted": memory_of(request).clear(user.id)}

    # ---------------------------------------------------------------------------------- evaluations (admin)
    def store_of(request: Request) -> closing[Any]:
        """The evals database, closed when the `with` block ends."""
        return closing(evals_view.open_store(ctx_of(request).settings.data_dir))

    def jobs_of(request: Request) -> EvalJobs:
        return ctx_of(request).evals

    def bad(exc: Exception) -> HTTPException:
        return HTTPException(400, str(exc))

    def run_request(body: RunBody) -> RunRequest:
        return RunRequest(
            set_name=body.set_name, set_names=body.set_names, label=body.label, split=body.split,
            groups=body.groups, limit=body.limit, spread=body.spread, repeats=body.repeats, workers=body.workers,
            overrides=body.overrides, answer_with=body.answer_with, mode=body.mode, ragas=body.ragas,
            citations=body.citations, scope_files=body.scope_files, judge=body.judge, price_in=body.price_in,
            price_out=body.price_out, voyage_rerank_price=body.voyage_rerank_price,
            voyage_embed_price=body.voyage_embed_price, max_tokens=body.max_tokens, max_usd=body.max_usd,
            acknowledged=body.acknowledged, confirmed_high=body.confirmed_high)

    @api.get("/api/evals")
    def evals_list(request: Request, archived: bool = False, _: User = Depends(admin_only)) -> dict[str, Any]:
        with store_of(request) as store:
            return {"runs": evals_view.list_runs(store, archived)}

    @api.get("/api/evals/options")
    def evals_options(request: Request, user: User = Depends(admin_only)) -> dict[str, Any]:
        c = ctx_of(request)
        with store_of(request) as store:
            model = c.prefs.user_model(user)
            judge = c.prefs.judge_model(user)
            current: dict[str, Any] = {o.key: getattr(c.settings, o.key, None) for o in setups.OPTIONS if o.workspace}
            m = model or ModelSetup("", "", "", "")  # none set up: the defaults a new setup gets
            current.update(model_name=m.model, max_tool_calls=m.max_tool_calls, answer_style=m.answer_style,
                           thinking_effort=m.thinking_effort, max_output_tokens=m.max_output_tokens,
                           context_budget=m.context_budget, prompt_version=prompts.CURRENT["answer"])
            files = [{"id": u["id"], "filename": u["filename"], "space": u["space"], "size": u["size"]}
                     for u in c.db.uploads() if u["status"] == "ready"]
            return {
                "sets": evals_view.sets_overview(store, c.settings.data_dir,
                                                 evals_view.indexed_versions(c.rag.manifest)),
                "fields": setups.fields(),
                "current": current, "files": files,
                "judge": {"answering_model": model.model if model else "", "saved_model": judge.model if judge else "",
                          "saved_provider": judge.provider if judge else "", "effort": c.prefs.judge_effort(user)},
                "prices": {"price_in": model.price_in if model else None,
                           "price_out": model.price_out if model else None,
                           "voyage_rerank": c.settings.voyage_rerank_price_per_mtok,
                           "voyage_embed": c.settings.voyage_embed_price_per_mtok},
                "limits": evals_view.limits_view(store), "job": jobs_of(request).status(),
                "ragas": evals_view.ragas_options()}

    @api.post("/api/evals/estimate")
    def evals_estimate(body: RunBody, request: Request, _: User = Depends(admin_only),
                       __: None = Depends(csrf)) -> dict[str, Any]:
        jobs = jobs_of(request)
        with store_of(request) as store:
            try:
                plans, overrides = jobs.prepare(run_request(body), store)
                chosen = [q for p in plans for q in p.questions]
                requires = list(dict.fromkeys(n for p in plans for n in p.requires))
                search = body.mode == "search"
                est = estimate_run(store, chosen, 1 if search else body.repeats, set_name=plans[0].name,
                                   workers=body.workers,
                                   judge_repeats=judge_repeats(body.judge) if body.judge.get("mode") != "none"
                                   and not search else 0, price_in=body.price_in, price_out=body.price_out,
                                   voyage_rerank_price=body.voyage_rerank_price,
                                   voyage_embed_price=body.voyage_embed_price,
                                   search_only=search)
                documents = document_questions(plans)  # the citation check and RAGAS leave table questions out
                if body.ragas is not None and not search and documents:
                    add_ragas_estimate(est, store, ragas_answers(documents, body.repeats))
                if body.citations and not search and documents:
                    add_citation_estimate(est, store, citation_answers(documents, body.repeats))
                lim = evals_view.limits_view(store)["values"]
                day = ledger(store)
                blocked = []
                if over(lim["per_run_tokens"], est["tokens"]["mid"]):
                    blocked.append("over the per-run token limit")
                if over(lim["per_day_tokens"], day["tokens"] + est["tokens"]["mid"]):
                    blocked.append("over today's token limit")
                if est["usd"] and over(lim["per_run_usd"], est["usd"]["mid"]):
                    blocked.append("over the per-run cost limit")
                if est["usd"] and over(lim["per_day_usd"], day["usd"] + est["usd"]["mid"]):
                    blocked.append("over today's cost limit")
                files = missing_files(ctx_of(request).settings.data_dir, requires, body.scope_files or None)
                return {**est, "questions": len(chosen), "table_questions": len(chosen) - len(documents),
                        "sets": {p.name: len(p.questions) for p in plans},
                        "overrides": overrides, "blocked": blocked, "missing_files": files, "limits": lim,
                        "needs_confirm": bool(est["usd"] and over(lim["confirm_over_usd"], est["usd"]["mid"]))}
            except JobError as exc:
                raise bad(exc) from exc

    @api.post("/api/evals/start")
    def evals_start(body: RunBody, request: Request, user: User = Depends(admin_only),
                    _: None = Depends(csrf)) -> dict[str, Any]:
        try:
            return jobs_of(request).start(run_request(body), user.email, user.name)
        except JobError as exc:
            raise job_refused(exc) from exc

    @api.get("/api/evals/job")
    def evals_job(request: Request, _: User = Depends(admin_only)) -> dict[str, Any]:
        return {"job": jobs_of(request).status()}

    @api.post("/api/evals/job/stop")
    def evals_stop(request: Request, user: User = Depends(admin_only), _: None = Depends(csrf)) -> dict[str, Any]:
        stopped = jobs_of(request).stop()
        if stopped:
            with store_of(request) as store:
                store.add_audit(user.name, "run stop requested", {})
        return {"stopped": stopped}

    @api.get("/api/evals/limits")
    def evals_limits(request: Request, _: User = Depends(admin_only)) -> dict[str, Any]:
        with store_of(request) as store:
            return evals_view.limits_view(store)

    @api.put("/api/evals/limits")
    def evals_set_limits(body: LimitsBody, request: Request, user: User = Depends(admin_only),
                         _: None = Depends(csrf)) -> dict[str, Any]:
        with store_of(request) as store:
            try:
                set_limits(store, body.values)
            except JobError as exc:
                raise bad(exc) from exc
            store.add_audit(user.name, "limits changed", body.values)
            return evals_view.limits_view(store)

    @api.get("/api/evals/sets")
    def evals_sets(request: Request, _: User = Depends(admin_only)) -> dict[str, Any]:
        with store_of(request) as store:
            c = ctx_of(request)
            versions = evals_view.indexed_versions(c.rag.manifest)
            return {"sets": evals_view.sets_overview(store, c.settings.data_dir, versions)}

    @api.post("/api/evals/sets")
    def evals_new_set(body: NewSetBody, request: Request, user: User = Depends(admin_only),
                      _: None = Depends(csrf)) -> dict[str, Any]:
        name = body.name.strip()
        with store_of(request) as store:
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._-]{1,59}", name):
                raise HTTPException(400, "Give the set a name of 2 to 60 letters, numbers, spaces, dots or dashes.")
            if name in qsets.all_sets(store):
                raise HTTPException(400, "A set with that name already exists.")
            store.put_qset(name, [r.strip() for r in body.requires if r.strip()], [])
            store.add_audit(user.name, "question set created", {"set": name})
            return {"name": name}

    @api.get("/api/evals/sets/{name}")
    def evals_set(name: str, request: Request, _: User = Depends(admin_only)) -> dict[str, Any]:
        with store_of(request) as store:
            c = ctx_of(request)
            versions = evals_view.indexed_versions(c.rag.manifest)
            out = evals_view.set_detail(store, name, c.settings.data_dir, versions)
        if out is None:
            raise HTTPException(404, "No such set.")
        return out

    @api.delete("/api/evals/sets/{name}")
    def evals_delete_set(name: str, request: Request, user: User = Depends(admin_only),
                         _: None = Depends(csrf)) -> dict[str, Any]:
        with store_of(request) as store:
            if not store.delete_qset(name):
                raise HTTPException(404, "No such custom set (the built-in sets cannot be deleted).")
            store.add_audit(user.name, "question set deleted", {"set": name})
            return {"ok": True}

    @api.patch("/api/evals/sets/{name}")
    def evals_set_documents(name: str, body: SetDocsBody, request: Request, user: User = Depends(admin_only),
                            _: None = Depends(csrf)) -> dict[str, Any]:
        with store_of(request) as store:
            requires = list(dict.fromkeys(r.strip() for r in body.requires if r.strip()))
            if store.edit_qset(name, lambda cur: (requires, cur["questions"], None)) is None:
                raise HTTPException(404, "No such custom set (the built-in sets cannot be changed).")
            store.add_audit(user.name, "question set documents changed", {"set": name, "documents": len(requires)})
            return {"requires": requires}

    @api.put("/api/evals/sets/{name}/questions")
    def evals_save_question(name: str, body: QuestionBody, request: Request, user: User = Depends(admin_only),
                            _: None = Depends(csrf)) -> dict[str, Any]:
        with store_of(request) as store:
            try:
                from rag.eval.trace import docs_from_manifest

                docs = docs_from_manifest(ctx_of(request).rag.manifest) if body.question.get("evidence") else None
                item = evals_view.save_question(store, name, body.question, body.approve, docs)
            except (ValueError, KeyError, TypeError) as exc:
                raise bad(ValueError(f"That question is not valid: {exc}")) from exc
            store.add_audit(user.name, "question saved", {"set": name, "id": item["id"]})
            return {"question": item}

    @api.delete("/api/evals/sets/{name}/questions/{qid}")
    def evals_delete_question(name: str, qid: str, request: Request, user: User = Depends(admin_only),
                              _: None = Depends(csrf)) -> dict[str, Any]:
        with store_of(request) as store:
            found = {"q": False}

            def drop(cur: dict[str, Any]) -> Any:
                items = [q for q in cur["questions"] if q.get("id") != qid]
                found["q"] = len(items) != len(cur["questions"])
                return (cur["requires"], items, None) if found["q"] else None

            if store.edit_qset(name, drop) is None:
                raise HTTPException(404, "No such custom set.")
            if not found["q"]:
                raise HTTPException(404, "No such question.")
            store.add_audit(user.name, "question deleted", {"set": name, "id": qid})
            return {"ok": True}

    @api.post("/api/evals/sets/{name}/questions/{qid}/approve")
    def evals_approve_question(name: str, qid: str, request: Request, user: User = Depends(admin_only),
                               _: None = Depends(csrf)) -> dict[str, Any]:
        with store_of(request) as store:
            cur = store.qset(name)
            found = next((q for q in cur["questions"] if q.get("id") == qid), None) if cur else None
            if cur is None or found is None:
                raise HTTPException(404, "No such question.")
            try:
                evals_view.save_question(store, name, {**found, "status": "approved"}, True)
            except (ValueError, KeyError, TypeError) as exc:
                raise bad(exc) from exc
            store.add_audit(user.name, "question approved", {"set": name, "id": qid})
            return {"ok": True}

    @api.post("/api/evals/sets/{name}/approve-all")
    def evals_approve_all(name: str, request: Request, user: User = Depends(admin_only),
                          _: None = Depends(csrf)) -> dict[str, Any]:
        with store_of(request) as store:
            try:
                result = evals_view.approve_all(store, name)
            except LookupError as exc:
                raise HTTPException(404, "No such custom set (the built-in sets cannot be changed).") from exc
            except ValueError as exc:  # e.g. two questions with one id: say so, it is not a missing set
                raise HTTPException(400, str(exc)[:300]) from exc
            store.add_audit(user.name, "all drafted questions approved", {"set": name, **result})
            return result

    @api.post("/api/evals/sets/{name}/import")
    def evals_import(name: str, body: ImportBody, request: Request, user: User = Depends(admin_only),
                     _: None = Depends(csrf)) -> dict[str, Any]:
        with store_of(request) as store:
            parsed = []
            for raw in body.questions:  # at most 500 (ImportBody)
                try:
                    q = parse_question({**raw, "status": "approved"})
                except (ValueError, KeyError, TypeError) as exc:
                    raise bad(ValueError(f"Question {raw.get('id', '?')}: {exc}")) from exc
                parsed.append(q)
            out = {"added": 0, "total": 0}

            def merge(cur: dict[str, Any]) -> Any:
                items = {q["id"]: q for q in cur["questions"]}
                for q in parsed:
                    out["added"] += q.id not in items
                    items[q.id] = {**question_dict(q), "status": "approved"}
                out["total"] = len(items)
                return cur["requires"], list(items.values()), None

            if store.edit_qset(name, merge) is None:
                raise HTTPException(404, "No such custom set.")
            store.add_audit(user.name, "questions imported", {"set": name, "count": len(body.questions)})
            return out

    def draft_units(c: Ctx, file_ids: list[str]) -> tuple[list[Any], list[str], dict[str, str], list[Any]]:
        """The chosen documents as units of real text cut along their section headings (see eval/draft.py), and the
        chosen spreadsheets as tables, one per worksheet with rows (see eval/table_draft.py)."""
        from rag.eval.draft import Piece, build_units
        from rag.eval.table_draft import Table

        notes: list[str] = []
        files: dict[str, list[Piece]] = {}
        found: list[tuple[str, Path, str | None, dict[str, Any]]] = []  # spreadsheets: (name, path, sheet, describe)
        versions: dict[str, str] = {}  # the file versions the questions are drafted from (warned about if replaced)
        records = {u["id"]: u for u in c.db.uploads()}
        scrub = c.rag.settings.secrets_action != "off"  # the drafter sees the tables as the assistant does
        for fid in file_ids:
            rec = records.get(fid)
            if rec is None:
                raise HTTPException(400, "One of the chosen files does not exist.")
            name = str(rec["filename"])
            for state in c.rag.manifest.docs():
                if f"/{fid}/" not in state[0].source_path:
                    continue
                versions[name.lower()] = state[0].file_hash
                if state[0].source_kind == "data":
                    path = Path(state[0].source_path)
                    sheets: list[str | None] = [*tables.sheet_names(path)] or [None]  # a CSV is one table
                    for sheet in sheets:
                        try:
                            info = tables.describe(path, scrub=scrub, sheet=sheet,
                                                   cache_dir=c.rag.settings.data_dir / "tables")
                        except Exception as exc:
                            notes.append(f"{name}{'#' + sheet if sheet else ''} could not be read "
                                         f"({type(exc).__name__}).")
                            continue
                        if info.get("rows"):
                            found.append((name, path, sheet, info))
                else:
                    files[name] = [
                        Piece(ch.text, ch.page_start, ch.page_end, " > ".join(ch.section_path[:2]) or "(whole file)")
                        for ch in c.rag.manifest.chunks(state[0].doc_id)]
            if name.lower() not in versions:
                notes.append(f"{name} is not searchable yet.")
        units = build_units(files)
        names = tables.table_names([tables.TableRef(p, s) for _, p, s, _ in found])
        tabs = [Table(n, str(p), s, sql_name, tuple((str(col["name"]), str(col["type"])) for col in info["columns"]),
                      int(info["rows"]), tuple(tuple(r) for r in info.get("sample") or []),
                      tuple(info.get("data_notes") or ()))
                for (n, p, s, info), sql_name in zip(found, names, strict=True)]
        if not units and not tabs:
            raise HTTPException(400, " ".join(["None of the chosen files has readable text or rows yet.", *notes]))
        return units, notes, versions, tabs

    def table_sql(c: Ctx) -> Callable[[Any, str], dict[str, Any]]:
        """How the drafter runs a query: read-only, with credentials masked, as the assistant's query_tables does."""
        scrub = c.rag.settings.secrets_action != "off"

        def run(tabs: Any, sql: str) -> dict[str, Any]:
            return tables.query_many([tables.TableRef(Path(t.path), t.sheet, t.name) for t in tabs], sql, limit=20,
                                     scrub=scrub, cache_dir=c.rag.settings.data_dir / "tables")
        return run

    def drafting_plan(c: Ctx, body: DraftBody, units: list[Any], tabs: list[Any], opts: Any,
                      notes: list[str]) -> tuple[Any, dict[str, Any], int]:
        """The drafter for the chosen files, its estimate and the number of questions it will write."""
        from rag.eval import table_draft

        if body.source == "ragas":
            if not units:
                raise HTTPException(400, "RAGAS writes from documents only: choose at least one document, or use "
                                         "our drafter for tables.")
            if tabs:
                notes.append("RAGAS writes from documents only: the tables are left out.")
            est, rnotes = ragas_draft_estimate(units, opts)
            notes += rnotes
            return None, est, opts.n
        drafter = table_draft.drafter_for(units, tabs, table_sql(c), opts)
        jobs, pnotes = drafter.plan(opts)
        notes += pnotes
        return drafter, table_draft.estimate(jobs, opts.check), sum(j.k for j in jobs)

    def ragas_draft_estimate(units: list[Any], opts: Any) -> tuple[dict[str, Any], list[str]]:
        """Calls and tokens of drafting with RAGAS (refused when it is not installed)."""
        from rag.eval import ragas_draft, ragas_eval

        if not ragas_eval.available():
            raise HTTPException(400, {"message": 'RAGAS is not installed on this server. Install it with: '
                                                 'pip install -e ".[ragas]"', "code": "ragas"})
        pieces = [{"text": p.text} for u in units for p in u.pieces]
        est = ragas_draft.estimate(len(ragas_draft.pick(pieces)), opts.n, opts.check)
        notes = [f"RAGAS reads {est['passages']} passages spread over the chosen text (about 4 model calls each: "
                 "most of the cost), then writes about "
                 f"{est['written']} questions; each is turned into our format and checked like our own drafts.",
                 "RAGAS writes exact-fact and explanation questions, single-hop and multi-hop; it does not write "
                 "'not in the document' questions, and difficulty, kinds and your own instructions do not apply."]
        return est, notes

    def draft_options(body: DraftBody, existing: int) -> Any:
        from rag.eval.draft import KINDS, Options

        kinds = tuple(k for k in body.kinds if k in KINDS)
        if not kinds:
            raise HTTPException(400, "Choose at least one kind of question.")
        return Options(n=body.n, complexity=body.complexity, kinds=kinds, check=body.check,
                       instructions=body.instructions, seed=existing)

    @api.post("/api/evals/sets/{name}/draft/estimate")
    def evals_draft_estimate(name: str, body: DraftBody, request: Request, _: User = Depends(admin_only),
                             __: None = Depends(csrf)) -> dict[str, Any]:

        c = ctx_of(request)
        with store_of(request) as store:
            cur = store.qset(name)
            if cur is None:
                raise HTTPException(404, "No such custom set.")
            units, notes, _versions, tabs = draft_units(c, body.file_ids)
            opts = draft_options(body, len(cur["questions"]))
            _drafter, est, questions = drafting_plan(c, body, units, tabs, opts, notes)
            return {**est, "questions": questions, "sections": len(units),
                    "tables": 0 if body.source == "ragas" else len(tabs), "notes": notes,
                    "limits": evals_view.limits_view(store)["values"]}

    @api.post("/api/evals/sets/{name}/draft")
    def evals_draft(name: str, body: DraftBody, request: Request, user: User = Depends(admin_only),
                    _: None = Depends(csrf)) -> dict[str, Any]:

        c = ctx_of(request)
        with store_of(request) as store:
            cur = store.qset(name)
            if cur is None:
                raise HTTPException(404, "No such custom set.")
            if not body.acknowledged:
                raise HTTPException(400, {"message": "Tick the box that says you understand this uses your model key "
                                                     "and costs money.", "code": "invalid"})
            units, notes, versions, tabs = draft_units(c, body.file_ids)
            opts = draft_options(body, len(cur["questions"]))
            drafter, est, _questions = drafting_plan(c, body, units, tabs, opts, notes)
            lim = evals_view.limits_view(store)["values"]
            if over(lim["per_run_tokens"], est["tokens"]["mid"]):
                raise HTTPException(400, {"message": f"This would use about {est['tokens']['mid']:,} tokens, over your "
                                                     f"per-run limit of {int(lim['per_run_tokens']):,}. Ask for fewer "
                                                     "questions or raise the limit.", "code": "limit"})
        try:
            return jobs_of(request).start_drafting(name, units, opts, user.email, user.name, est["calls"], versions,
                                                   int(est["tokens"]["mid"]), source=body.source, drafter=drafter)
        except JobError as exc:
            raise job_refused(exc) from exc

    @api.get("/api/evals/audit")
    def evals_audit(request: Request, _: User = Depends(admin_only)) -> dict[str, Any]:
        with store_of(request) as store:
            return {"audit": evals_view.audit_view(store)}

    @api.get("/api/evals/scorecard")
    def evals_scorecard(request: Request, format: str = "json", _: User = Depends(admin_only)) -> Any:
        """The newest finished run of each question set, answers and search: the numbers to show someone."""
        with store_of(request) as store:
            rag = ctx_of(request).rag
            card = evals_view.latest_scores(
                store, ctx_of(request).settings,
                index_now=lambda docs: index_state(rag.manifest, frozenset(docs), rag.identity)["state"])
        if format == "md":
            return Response(evals_view.scores_markdown(card), media_type="text/markdown",
                            headers={"Content-Disposition": 'attachment; filename="scorecard.md"'})
        return card

    @api.get("/api/evals/compare")
    def evals_compare(a: str, b: str, request: Request, _: User = Depends(admin_only)) -> dict[str, Any]:
        with store_of(request) as store:
            out = evals_view.compare_runs(store, a, b)
        if out is None:
            raise HTTPException(404, "Unknown run.")
        return out

    @api.post("/api/evals/{run_id}/judge")
    def evals_rejudge(run_id: str, body: JudgeBody, request: Request, user: User = Depends(admin_only),
                      _: None = Depends(csrf)) -> dict[str, Any]:
        try:
            return jobs_of(request).start_judging(run_id, body.judge, user.email, user.name)
        except JobError as exc:
            raise job_refused(exc) from exc

    @api.post("/api/evals/{run_id}/ragas")
    def evals_ragas(run_id: str, body: RagasBody, request: Request, user: User = Depends(admin_only),
                    _: None = Depends(csrf)) -> dict[str, Any]:
        try:
            return jobs_of(request).start_ragas(run_id, {"metrics": body.metrics, "judge": body.judge},
                                                user.email, user.name)
        except JobError as exc:
            raise job_refused(exc) from exc

    @api.post("/api/evals/{run_id}/citations")
    def evals_citations(run_id: str, body: RagasBody, request: Request, user: User = Depends(admin_only),
                        _: None = Depends(csrf)) -> dict[str, Any]:
        """Check the citations of a stored run (ALCE recall and precision, one judge call per answer)."""
        try:
            return jobs_of(request).start_citations(run_id, body.judge, user.email, user.name)
        except JobError as exc:
            raise job_refused(exc) from exc

    @api.get("/api/evals/{run_id}/export")
    def evals_export(run_id: str, request: Request, format: str = "csv", _: User = Depends(admin_only)) -> Response:
        with store_of(request) as store:
            out = evals_view.export_run(store, run_id, "json" if format == "json" else "csv")
        if out is None:
            raise HTTPException(404, "Unknown run.")
        content, media, filename = out
        disposition = f'attachment; filename="{filename}"'
        return Response(content, media_type=media, headers={"Content-Disposition": disposition})

    @api.patch("/api/evals/{run_id}")
    def evals_edit(run_id: str, body: RunMetaBody, request: Request, user: User = Depends(admin_only),
                   _: None = Depends(csrf)) -> dict[str, Any]:
        with store_of(request) as store:
            if store.run(run_id) is None:
                raise HTTPException(404, "Unknown run.")
            store.rename_run(run_id, body.label, body.note)
            if body.tags is not None or body.archived is not None:
                store.set_meta(run_id, body.tags, body.archived)
            return {"ok": True, **store.meta(run_id)}

    def delete_runs(request: Request, user: User, ids: list[str]) -> dict[str, Any]:
        """Delete stored runs for good (answers, judgments, RAGAS scores, notes), each one audited. A run the live job
        is still writing is refused, and so is an unknown id: nothing is deleted unless every id can be."""
        status = jobs_of(request).status()
        live = set(status.get("run_ids") or [status.get("run_id")]) if status and status["active"] else set()
        if busy := [i for i in ids if i in live]:
            raise HTTPException(409, f"{len(busy)} of these runs {'is' if len(busy) == 1 else 'are'} still going. "
                                     "Stop it first.")
        with store_of(request) as store:
            runs = {i: store.run(i) for i in dict.fromkeys(ids)}
            if missing := [i for i, r in runs.items() if r is None]:
                raise HTTPException(404, f"Unknown run: {missing[0]}.")
            for i, r in runs.items():
                forget_run(store, i)
                store.add_audit(user.name, "run deleted", {"run": i, "label": r["label"] if r else ""})
            return {"ok": True, "deleted": len(runs)}

    @api.delete("/api/evals/{run_id}")
    def evals_delete(run_id: str, request: Request, user: User = Depends(admin_only),
                     _: None = Depends(csrf)) -> dict[str, Any]:
        return {"ok": delete_runs(request, user, [run_id])["ok"]}

    @api.post("/api/evals/delete")
    def evals_delete_many(body: DeleteRunsBody, request: Request, user: User = Depends(admin_only),
                          _: None = Depends(csrf)) -> dict[str, Any]:
        return delete_runs(request, user, body.ids)

    @api.get("/api/evals/{run_id}")
    def evals_run(run_id: str, request: Request, judge: str | None = None,
                  _: User = Depends(admin_only)) -> dict[str, Any]:
        with store_of(request) as store:
            out = evals_view.run_detail(store, run_id, judge)
        if out is None:
            raise HTTPException(404, "Unknown run.")
        return out

    def person_json(c: Ctx, u: User) -> dict[str, Any]:
        return {**user_json(u), "reset_requested": u.reset_requested,
                **c.db.person_stats(u.id),
                "keys": sorted(c.prefs.service_credentials(u.id)) + (["model"] if c.prefs.user_model(u) else [])}

    @api.get("/api/users")
    def users(request: Request, _: User = Depends(admin_only)) -> dict[str, Any]:
        c = ctx_of(request)
        return {"users": [person_json(c, u) for u in c.db.users()], "requests": c.db.signup_requests("pending"),
                "declined": c.db.signup_requests("rejected"), "signup": c.prefs.workspace_value("signup_mode")}

    @api.post("/api/users", status_code=201)
    def add_user(body: NewUserBody, request: Request, _: User = Depends(admin_only),
                 __: None = Depends(csrf)) -> dict[str, Any]:
        c = ctx_of(request)
        if body.role not in ("admin", "user"):
            raise HTTPException(400, "Role must be admin or user.")
        if not valid_email(body.email.strip()) or not body.name.strip():
            raise HTTPException(400, "Enter a real email address and a name.")
        if c.db.user_by_email(body.email):
            raise HTTPException(409, "That email already has an account.")
        if (req := c.db.signup_request_for(body.email)):
            c.db.delete_signup_request(req["id"])
        return {"user": user_json(c.db.add_user(body.email, body.name, auth.hash_password(body.password),
                                                body.role))}

    def target_person(c: Ctx, uid: str) -> User:
        person = c.db.user_by_id(uid)
        if person is None:
            raise HTTPException(404, "No such person.")
        return person

    def keep_one_admin(c: Ctx, person: User) -> None:
        if person.is_admin and not person.disabled and c.db.active_admins() <= 1:
            raise HTTPException(400, "This is the only active admin. Make someone else an admin first.")

    @api.patch("/api/users/{uid}")
    def change_person(uid: str, body: PersonBody, request: Request, admin: User = Depends(admin_only),
                      _: None = Depends(csrf)) -> dict[str, Any]:
        """Turn someone's access off or on, or change their role. Nothing of theirs is deleted."""
        c = ctx_of(request)
        person = target_person(c, uid)
        if body.role is not None and body.role not in ("admin", "user"):
            raise HTTPException(400, "Role must be admin or user.")
        if person.id == admin.id and (body.disabled or (body.role and body.role != "admin")):
            raise HTTPException(400, "You cannot remove your own access or admin role. Ask another admin.")
        if (body.disabled or (body.role == "user")) and person.is_admin:
            keep_one_admin(c, person)
        if body.disabled is not None:
            c.db.set_disabled(uid, body.disabled)
        if body.role is not None:
            c.db.set_role(uid, body.role)
        return {"user": person_json(c, target_person(c, uid))}

    @api.post("/api/users/{uid}/password")
    def reset_person_password(uid: str, body: ResetBody, request: Request, admin: User = Depends(admin_only),
                              _: None = Depends(csrf)) -> dict[str, Any]:
        """Give someone a temporary password (made up, or typed). They are signed out everywhere and must choose their
        own at next sign-in. The made-up one is returned once and not stored anywhere readable."""
        c = ctx_of(request)
        person = target_person(c, uid)
        if person.id == admin.id:
            raise HTTPException(400, "Change your own password on your profile page.")
        typed = (body.password or "").strip()
        if typed and (why := auth.check_new_password(typed)):
            raise HTTPException(400, why)
        password = typed or auth.generate_password()
        c.db.set_password(uid, auth.hash_password(password), must_change=True)
        return {"temporary": None if typed else password, "user": person_json(c, target_person(c, uid))}

    @api.delete("/api/users/{uid}")
    def delete_person(uid: str, request: Request, admin: User = Depends(admin_only),
                      _: None = Depends(csrf)) -> dict[str, Any]:
        """Remove a person and everything that is theirs: account, keys, chats, personal files (also from the search
        index and disk). Files they added for everyone stay."""
        c = ctx_of(request)
        person = target_person(c, uid)
        if person.id == admin.id:
            raise HTTPException(400, "You cannot delete your own account. Ask another admin.")
        keep_one_admin(c, person)
        if any(r["owner_id"] == uid and r["status"] in BUSY for r in c.db.uploads()):
            raise HTTPException(409, "Their files are still being processed. Try again in a moment.")
        stats = c.db.person_stats(uid)
        for cid in c.runs.running(uid):  # an answer still being written for them stops
            c.runs.drop(cid, uid)
        keys: set[str] = set()
        for rec in [r for r in c.db.uploads() if r["owner_id"] == uid and r["space"] == "personal"]:
            keys |= c.uploads.remove(rec["id"], forget_vectors=False)
        c.db.delete_user(uid)
        c.uploads.remove_person_files(uid)
        c.rag.writer.forget_vectors(keys)  # once for all of their files, not once per file
        return {"ok": True, "removed": stats}

    @api.post("/api/requests/{rid}/approve")
    def approve_request(rid: str, request: Request, _: User = Depends(admin_only),
                        __: None = Depends(csrf)) -> dict[str, Any]:
        c = ctx_of(request)
        req = c.db.signup_request(rid)
        if req is None or req["status"] != "pending":
            raise HTTPException(404, "No such request.")
        if c.db.user_by_email(req["email"]):
            c.db.delete_signup_request(rid)
            raise HTTPException(409, "That email already has an account.")
        user = c.db.add_user(req["email"], req["name"], req["password_hash"], "user")
        c.db.delete_signup_request(rid)
        return {"user": user_json(user)}

    @api.post("/api/requests/{rid}/reject")
    def reject_request(rid: str, request: Request, admin: User = Depends(admin_only),
                       _: None = Depends(csrf)) -> dict[str, bool]:
        c = ctx_of(request)
        req = c.db.signup_request(rid)
        if req is None or req["status"] != "pending":
            raise HTTPException(404, "No such request.")
        c.db.reject_signup_request(rid, admin.id)
        return {"ok": True}

    @api.delete("/api/requests/{rid}")
    def forget_request(rid: str, request: Request, _: User = Depends(admin_only),
                       __: None = Depends(csrf)) -> dict[str, bool]:
        ctx_of(request).db.delete_signup_request(rid)
        return {"ok": True}

    # ----------------------------------------------------------------------------- web app files
    @api.exception_handler(404)
    async def not_found(request: Request, exc: Any) -> Response:
        path = request.url.path
        if not path.startswith("/api/") and WEB_DIST.exists():
            asset = (WEB_DIST / path.lstrip("/")).resolve()
            if path != "/" and WEB_DIST in asset.parents and asset.is_file():
                return FileResponse(asset)
            return FileResponse(WEB_DIST / "index.html")
        detail = getattr(exc, "detail", "Not found")
        return JSONResponse({"detail": detail}, status_code=404)
