"""The HTTP API (FastAPI). Every route except login and health needs a session; state-changing routes also need the
`X-Requested-With: rag-ui` header, which a web page on another site cannot send (CSRF protection on top of
SameSite cookies). Permissions are enforced by the same Tools the MCP server uses, as the logged-in user."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, Field

from rag.api import auth
from rag.api.agent import Agent, AgentConfig, Refs, annotate, relativize
from rag.api.db import AppDB, User
from rag.api.filetools import FileTools, can_change, can_see
from rag.api.models import LLMError, list_models
from rag.api.overview import BLUEPRINT, CodeOverview
from rag.api.settings import SettingsError, SettingsService
from rag.api.uploads import UploadError, UploadManager
from rag.api.vault import load_box
from rag.app import App, build_app
from rag.config import Settings
from rag.tools import Tools

COOKIE = "rag_session"
CSRF_HEADER = ("x-requested-with", "rag-ui")
MAX_CHATS_AT_ONCE = 8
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
    owns_rag: bool
    demo: bool = False
    code_overview: CodeOverview | None = None


class LoginBody(BaseModel):
    email: str = Field(max_length=200)
    password: str = Field(max_length=200)


class ChatBody(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    conversation_id: str | None = None
    attachments: list[str] = Field(default_factory=list, max_length=5)  # ids of files uploaded for this message


class SettingsBody(BaseModel):
    values: dict[str, Any] = Field(max_length=40)


class RevealBody(BaseModel):
    scope: str
    key: str = Field(max_length=60)


class ModelsBody(BaseModel):
    scope: str = "user"
    provider: str | None = None
    api_key: str | None = Field(default=None, max_length=600)
    base_url: str | None = Field(default=None, max_length=300)


class RenameBody(BaseModel):
    title: str = Field(min_length=1, max_length=80)


class NewUserBody(BaseModel):
    email: str = Field(max_length=200)
    name: str = Field(max_length=100)
    password: str = Field(min_length=auth.MIN_PASSWORD, max_length=200)
    role: str = "user"


def create_app(settings: Settings, *, rag: App | None = None, llm: BaseChatModel | None | str = "auto",
               demo: bool = False) -> FastAPI:
    """`rag` and `llm` can be given (tests); otherwise they are built from the settings at startup. `llm` forces one
    chat model for everybody; normally each person's own model (Settings page) is used."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> Any:
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        db = AppDB(settings.data_dir / "app.db")
        prefs = SettingsService(db, load_box(settings.settings_key, settings.data_dir), settings)
        effective = settings if rag else settings.model_copy(update=prefs.workspace_overrides())
        built = rag or build_app(effective)
        root = settings.data_dir / "uploads"
        mgr = UploadManager(built, db, root, settings.upload_max_mb)
        model = None if isinstance(llm, str) else llm
        cfg = AgentConfig(settings.llm_max_tool_calls, settings.llm_price_in_per_mtok, settings.llm_price_out_per_mtok,
                          str(mgr.root) + "/", built.code is not None)
        app.state.ctx = Ctx(effective, built, db, mgr, Agent(model, cfg), auth.load_secret(settings.session_secret,
                            settings.data_dir), prefs, settings, auth.LoginLimiter(),
                            threading.BoundedSemaphore(MAX_CHATS_AT_ONCE), rag is None, demo, CodeOverview())
        mgr.start()
        if demo:
            from rag.api.demo import seed

            seed(db, mgr)
        try:
            yield
        finally:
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


def current_user(request: Request) -> User:
    c = ctx_of(request)
    uid = auth.read_token(c.secret, request.cookies.get(COOKIE))
    user = c.db.user_by_id(uid) if uid else None
    if user is None:
        raise HTTPException(401, "Please sign in.")
    return user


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
    return {"id": u.id, "email": u.email, "name": u.name, "role": u.role}


def upload_json(rec: dict[str, Any]) -> dict[str, Any]:
    return {"id": rec["id"], "filename": rec["filename"], "space": rec["space"], "size": rec["size"],
            "status": rec["status"], "note": rec["note"], "chunks": rec["chunks"], "updated": rec["updated"],
            "created": rec["created"],
            "kind": "table" if rec["filename"].lower().endswith((".csv", ".tsv", ".xlsx")) else "document"}


ATTACHMENT_WAIT_S = 240.0  # how long a chat message waits for its attached files to be read


def sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, default=str, ensure_ascii=False)}\n\n"


def attachment_note(attached: list[dict[str, Any]]) -> str:
    """What the model is told about files attached to a message (it never sees server paths)."""
    if not attached:
        return ""
    return "\n\n[Attached: " + ", ".join(f"{a['filename']} (id {a['id']})" for a in attached) + "]"


# ------------------------------------------------------------------------------------------ routes
def register(api: FastAPI) -> None:  # noqa: C901 - one flat list of routes reads better than many files
    @api.middleware("http")
    async def headers(request: Request, call_next: Any) -> Response:
        resp: Response = await call_next(request)
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "same-origin"
        if request.url.path.startswith("/api/"):
            resp.headers["Cache-Control"] = "no-store"
        return resp

    # ----------------------------------------------------------------------------- health / auth
    @api.get("/api/health")
    def health(request: Request) -> dict[str, Any]:
        c = ctx_of(request)
        s = c.settings
        shared = c.prefs.shared_ready()
        return {"ok": True, "llm": c.agent.llm is not None or shared is not None, "model": shared,
                "embedder": s.embedder, "reranker": s.reranker, "code": c.rag.code is not None, "demo": c.demo}

    @api.post("/api/auth/login")
    def login(body: LoginBody, request: Request, response: Response, _: None = Depends(csrf)) -> dict[str, Any]:
        c = ctx_of(request)
        key = f"{request.client.host if request.client else '?'}|{body.email.strip().lower()}"
        if c.limiter.blocked(key):
            raise HTTPException(429, "Too many attempts. Wait a few minutes and try again.")
        found = c.db.user_by_email(body.email)
        ok = auth.verify_password(body.password, found[1]) if found else auth.verify_password(
            body.password, auth.hash_password("x"))  # same work for unknown emails: no user enumeration by timing
        if not found or not ok:
            c.limiter.fail(key)
            raise HTTPException(401, "Wrong email or password.")
        c.limiter.clear(key)
        token = auth.make_token(c.secret, found[0].id, c.settings.session_hours)
        response.set_cookie(COOKIE, token, max_age=c.settings.session_hours * 3600, httponly=True, samesite="lax",
                            secure=c.settings.cookie_secure, path="/")
        return {"user": user_json(found[0])}

    @api.post("/api/auth/logout")
    def logout(response: Response, _: None = Depends(csrf)) -> dict[str, bool]:
        response.delete_cookie(COOKIE, path="/")
        return {"ok": True}

    @api.get("/api/me")
    def me(request: Request, user: User = Depends(current_user)) -> dict[str, Any]:
        c = ctx_of(request)
        setup = c.prefs.user_model(user)
        forced = c.agent.llm is not None
        return {"user": user_json(user), "llm": forced or setup is not None,
                "model": setup.model if setup else None, "model_source": setup.source if setup else None,
                "model_hint": None if forced or setup else c.prefs.model_hint(user),
                "code": c.rag.code is not None, "upload_max_mb": c.settings.upload_max_mb}

    # ----------------------------------------------------------------------------------- documents
    @api.get("/api/documents")
    def documents(request: Request, user: User = Depends(current_user)) -> dict[str, Any]:
        c = ctx_of(request)
        rows = [upload_json(r) for r in c.db.uploads() if can_see(r, user)]
        return {"documents": rows}

    @api.post("/api/documents", status_code=202)
    def upload(request: Request, file: UploadFile = File(...), space: str = Form("personal"),
               user: User = Depends(current_user), _: None = Depends(csrf)) -> dict[str, Any]:
        """Always adds a NEW file, even when a file with the same name exists. Use .../replace to change one."""
        c = ctx_of(request)
        if space == "company" and not user.is_admin:
            raise HTTPException(403, "Only admins can add files for everyone. Add it as a personal file instead.")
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
        own_or_admin(c, doc_id, user)
        c.uploads.remove(doc_id)
        return {"ok": True}

    @api.post("/api/documents/{doc_id}/replace", status_code=202)
    def replace_document(doc_id: str, request: Request, file: UploadFile = File(...),
                         user: User = Depends(current_user), _: None = Depends(csrf)) -> dict[str, Any]:
        """Replace THIS file's content (explicit request). Only the passages that changed are re-embedded."""
        c = ctx_of(request)
        own_or_admin(c, doc_id, user)
        try:
            rec = c.uploads.replace(doc_id, file.filename or "", file.file)
        except UploadError as exc:
            raise HTTPException(exc.status, str(exc)) from exc
        return {"document": upload_json(rec)}

    @api.get("/api/documents/{doc_id}/file")
    def download(doc_id: str, request: Request, user: User = Depends(current_user)) -> FileResponse:
        c = ctx_of(request)
        rec = c.db.upload(doc_id)
        if rec is None or not can_see(rec, user):
            raise HTTPException(404, "No such document.")
        return FileResponse(rec["stored_path"], filename=rec["filename"])

    # ------------------------------------------------------------------------- overview / pipeline
    def code_allowed(c: Ctx, user: User) -> bool:
        allowed = set(c.settings.code_acl_groups)
        return c.rag.code is not None and ("*" in allowed or (user.is_admin and bool(allowed)))

    @api.get("/api/overview")
    def overview(request: Request, user: User = Depends(current_user)) -> dict[str, Any]:
        """Everything the user can ask about: documents, tables and code repositories."""
        c = ctx_of(request)
        docs = [r for r in c.db.uploads() if can_see(r, user)]
        kinds = [upload_json(r)["kind"] for r in docs]
        repos: list[dict[str, Any]] = []
        if code_allowed(c, user) and c.rag.code is not None and c.code_overview is not None:
            repos = c.code_overview.repos(c.rag.code)
        return {"documents": kinds.count("document"), "tables": kinds.count("table"), "repos": repos,
                "problems": sum(r["status"] in ("failed", "skipped") for r in docs),
                "company": sum(r["space"] == "company" for r in docs),
                "personal": sum(r["space"] == "personal" for r in docs)}

    @api.get("/api/pipeline/blueprint")
    def blueprint(_: User = Depends(current_user)) -> dict[str, Any]:
        return {"lanes": BLUEPRINT}

    @api.get("/api/pipeline/runs")
    def pipeline_runs(request: Request, limit: int = 60, user: User = Depends(current_user)) -> dict[str, Any]:
        c = ctx_of(request)
        visible_uploads = {r["id"]: r for r in c.db.uploads() if can_see(r, user)}
        out = []
        for r in c.db.runs(500):
            up = visible_uploads.get(r["upload_id"])
            if up is None:
                continue
            out.append({**r, "space": up["space"]})
        recent = [r for r in out if (r["created"] or 0) > time.time() - 86400]
        counts = {s: sum(r["status"] == s for r in out) for s in ("running", "queued")}
        counts["succeeded"] = sum(r["status"] == "success" for r in recent)
        counts["failed"] = sum(r["status"] == "failed" for r in recent)
        return {"runs": out[: max(1, min(limit, 200))], "counts": counts}

    # ------------------------------------------------------------------------------------- search
    @api.get("/api/search")
    def search(q: str, request: Request, top_k: int = 8, user: User = Depends(current_user)) -> dict[str, Any]:
        c = ctx_of(request)
        if not q.strip() or len(q) > 2000:
            raise HTTPException(400, "Give a question of 1 to 2000 characters.")
        t0 = time.monotonic()
        found = tools_for(c, user).search_docs(q, top_k=max(1, min(top_k, 20)))
        result: dict[str, Any] = relativize(found, str(c.uploads.root) + "/")
        annotate("search_docs", result, Refs())
        result["ms"] = int((time.monotonic() - t0) * 1000)
        return result

    @api.get("/api/source")
    def source(path: str, request: Request, start: int = 1, end: int = 0, kind: str = "doc",
               user: User = Depends(current_user)) -> dict[str, Any]:
        """The exact lines a citation points to, with a little context, read as the logged-in user."""
        c = ctx_of(request)
        lo = max(1, start - 4)
        hi = (end or start) + 4
        tools = tools_for(c, user)
        out = tools.read_code(path, lo, hi) if kind == "code" else tools.read_file_range(path, lo, hi)
        out = relativize(out, str(c.uploads.root) + "/")
        if "error" in out:
            raise HTTPException(404, str(out["error"]))
        return {"path": out["path"], "start_line": out["start_line"], "end_line": out["end_line"],
                "highlight": [start, end or start], "text": out["text"]}

    # -------------------------------------------------------------------------------------- chat
    @api.get("/api/conversations")
    def conversations(request: Request, user: User = Depends(current_user)) -> dict[str, Any]:
        return {"conversations": ctx_of(request).db.conversations(user.id)}

    @api.get("/api/conversations/{cid}")
    def conversation(cid: str, request: Request, user: User = Depends(current_user)) -> dict[str, Any]:
        c = ctx_of(request)
        conv = c.db.conversation(cid, user.id)
        if conv is None:
            raise HTTPException(404, "No such conversation.")
        return {"conversation": conv, "messages": c.db.messages(cid)}

    @api.patch("/api/conversations/{cid}")
    def rename(cid: str, body: RenameBody, request: Request, user: User = Depends(current_user),
               _: None = Depends(csrf)) -> dict[str, bool]:
        ctx_of(request).db.rename_conversation(cid, user.id, body.title)
        return {"ok": True}

    @api.delete("/api/conversations")
    def clear_conversations(request: Request, user: User = Depends(current_user),
                            _: None = Depends(csrf)) -> dict[str, int]:
        """Clear all of the signed-in user's chats (never anyone else's)."""
        return {"deleted": ctx_of(request).db.delete_all_conversations(user.id)}

    @api.delete("/api/conversations/{cid}")
    def delete_conversation(cid: str, request: Request, user: User = Depends(current_user),
                            _: None = Depends(csrf)) -> dict[str, bool]:
        ctx_of(request).db.delete_conversation(cid, user.id)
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
        if not c.chat_slots.acquire(blocking=False):
            raise HTTPException(429, "The assistant is busy. Try again in a few seconds.")

        def stream() -> Iterator[str]:
            try:
                conv = cid or c.db.new_conversation(user.id, body.message.strip().splitlines()[0])
                summary, upto = c.db.conversation_summary(conv)
                prior = c.db.messages(conv)
                refs = Refs(next_n=1 + max([s["n"] for m in prior for s in m.get("sources", [])] or [0]))
                history = [{"id": m["id"], "role": m["role"],
                            "text": m["text"] + attachment_note(m.get("attachments", []))}
                           for m in prior if m.get("text") and not m.get("error") and m["id"] > upto]
                attached = [{"id": r["id"], "filename": r["filename"]}
                            for r in (c.db.upload(i) for i in body.attachments) if r]
                c.db.add_message(conv, "user", {"text": body.message, "attachments": attached})
                yield sse({"type": "conversation", "id": conv})
                waited = 0.0
                while body.attachments and waited < ATTACHMENT_WAIT_S:  # let attached files finish being read
                    recs = [r for r in (c.db.upload(i) for i in body.attachments) if r]
                    yield sse({"type": "attachments", "files": [{"id": r["id"], "filename": r["filename"],
                                                                 "status": r["status"]} for r in recs]})
                    if not any(r["status"] in ("queued", "indexing") for r in recs):
                        break
                    time.sleep(0.4)
                    waited += 0.4
                problems = [f"{r['filename']} could not be read ({r['note'] or r['status']})"
                            for r in (c.db.upload(i) for i in body.attachments) if r and r["status"] != "ready"]
                note = attachment_note(attached) + (f"\n[Problem: {'; '.join(problems)}]" if problems else "")
                files = FileTools(c.db, c.uploads, user, [a["id"] for a in attached])
                trace: dict[str, dict[str, Any]] = {}
                final: dict[str, Any] | None = None
                failure = ""
                setup = c.prefs.user_model(user)
                for ev in c.agent.run(body.message, history, tools_for(c, user), refs, files, note, setup=setup,
                                      summary=summary):
                    if ev["type"] == "compacted":  # older messages were folded into a summary: keep it for next time
                        if ev["upto"] is not None:
                            c.db.set_conversation_summary(conv, ev["summary"], ev["upto"])
                        yield sse({"type": "compacted", "folded": ev["folded"]})
                        continue
                    if ev["type"] == "tool":
                        trace[ev["id"]] = {"id": ev["id"], "name": ev["name"], "input": ev["input"]}
                    elif ev["type"] == "tool_result":
                        trace[ev["id"]].update(ok=ev["ok"], ms=ev["ms"], summary=ev["summary"])
                    elif ev["type"] == "final":
                        final = ev
                    elif ev["type"] == "error":
                        failure = ev["message"]
                    yield sse(ev)
                if final:
                    c.db.add_message(conv, "assistant", {"text": final["text"], "sources": final["sources"],
                                                          "tools": list(trace.values()), "usage": final["usage"],
                                                          "mode": final["mode"]})
                elif failure:
                    c.db.add_message(conv, "assistant", {"text": "", "error": failure, "tools": list(trace.values())})
                yield sse({"type": "done"})
            except Exception as exc:  # never leave the browser hanging on a broken stream
                yield sse({"type": "error", "message": f"Something went wrong ({type(exc).__name__})."})
            finally:
                c.chat_slots.release()

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    # ------------------------------------------------------------------------------------- settings
    def apply_workspace(c: Ctx) -> None:
        """Saved workspace settings (keys, code folders) take effect immediately, without a restart."""
        effective = c.base_settings.model_copy(update=c.prefs.workspace_overrides())
        c.rag.refresh(effective)
        c.settings = effective
        c.agent.cfg.code_enabled = c.rag.code is not None
        c.code_overview = CodeOverview()

    @api.get("/api/settings")
    def get_settings(request: Request, user: User = Depends(current_user)) -> dict[str, Any]:
        return ctx_of(request).prefs.view(user)

    @api.put("/api/settings/{scope}")
    def put_settings(scope: str, body: SettingsBody, request: Request, user: User = Depends(current_user),
                     _: None = Depends(csrf)) -> dict[str, Any]:
        c = ctx_of(request)
        if scope not in ("user", "workspace"):
            raise HTTPException(404, "No such settings group.")
        try:
            changed = c.prefs.update(user, scope, body.values)
        except SettingsError as exc:
            raise HTTPException(400, str(exc)) from exc
        if scope == "workspace":
            apply_workspace(c)
        return {"changed": changed, "settings": c.prefs.view(user)}

    @api.post("/api/settings/reveal")
    def reveal_secret(body: RevealBody, request: Request, user: User = Depends(current_user),
                      _: None = Depends(csrf)) -> dict[str, str]:
        """The eye icon: the plaintext of one secret, only to its owner (workspace secrets: admins)."""
        try:
            return {"value": ctx_of(request).prefs.reveal(user, body.scope, body.key)}
        except SettingsError as exc:
            raise HTTPException(400, str(exc)) from exc

    @api.post("/api/settings/models")
    def models(body: ModelsBody, request: Request, user: User = Depends(current_user),
               _: None = Depends(csrf)) -> dict[str, Any]:
        """List the models the key can use. Uses the saved key unless one is typed in (so it can be tested first)."""
        c = ctx_of(request)
        if body.scope == "workspace" and not user.is_admin:
            raise HTTPException(403, "Only admins can do this.")
        saved_provider, saved_key, saved_url = c.prefs.connection(user, body.scope)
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

    @api.post("/api/settings/import-environment")
    def import_environment(request: Request, user: User = Depends(admin_only),
                           _: None = Depends(csrf)) -> dict[str, Any]:
        """Move keys that still sit in the server's .env into the encrypted settings (they never reach the browser)."""
        c = ctx_of(request)
        moved = c.prefs.import_environment(user)
        apply_workspace(c)
        return {"moved": moved}

    # ------------------------------------------------------------------------------- stats / admin
    @api.get("/api/stats")
    def stats(request: Request, user: User = Depends(current_user)) -> dict[str, Any]:
        c = ctx_of(request)
        docs = [r for r in c.db.uploads() if can_see(r, user)]
        out: dict[str, Any] = {
            "documents": len(docs), "ready": sum(r["status"] == "ready" for r in docs),
            "chunks": sum(r["chunks"] for r in docs), "mine": c.db.usage_summary(user.id)}
        if user.is_admin:
            out["everyone"] = c.db.usage_summary(None)
            out["users"] = len(c.db.users())
        return out

    @api.get("/api/users")
    def users(request: Request, _: User = Depends(admin_only)) -> dict[str, Any]:
        return {"users": [user_json(u) for u in ctx_of(request).db.users()]}

    @api.post("/api/users", status_code=201)
    def add_user(body: NewUserBody, request: Request, _: User = Depends(admin_only),
                 __: None = Depends(csrf)) -> dict[str, Any]:
        c = ctx_of(request)
        if body.role not in ("admin", "user"):
            raise HTTPException(400, "Role must be admin or user.")
        if c.db.user_by_email(body.email):
            raise HTTPException(409, "That email already has an account.")
        return {"user": user_json(c.db.add_user(body.email, body.name, auth.hash_password(body.password),
                                                body.role))}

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
