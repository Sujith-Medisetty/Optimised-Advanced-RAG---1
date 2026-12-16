"""Langfuse tracing of chat answers (to-do 23). Off until an admin turns it on in Settings → Monitoring (Langfuse).

What is sent: one trace per chat answer, made by Langfuse's own LangChain plug-in (its callback handler, given to the
agent's graph when it runs): every step of the graph, every model call with its tokens and time, and the citation
check. The person is sent as their account id (never a name or an email) and the chat as the session, so traces can be
filtered by either. A thumbs up or down on an answer is sent as a score on its trace.

Before anything leaves the app, every text goes through the app's own maskers: secrets (keys, passwords) and card,
national ID and bank numbers are hidden, as they are for the assistant. With "send text" off, every text is replaced by
"[not sent]": Langfuse then sees only the shape of each answer (steps, timings, tokens, models).

Langfuse runs on its own OpenTelemetry tracer, so it never replaces or reads the process's global one. Test answers
(the Evals page and its commands) are never traced: only chat answers are."""

from __future__ import annotations

import dataclasses
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from rag.security import personal, secrets

if TYPE_CHECKING:
    from langchain_core.runnables import RunnableConfig
    from langfuse import Langfuse
    from langfuse.langchain import CallbackHandler

log = logging.getLogger(__name__)

NOT_SENT = "[not sent]"
SCORE_NAME = "user-feedback"  # the thumbs: 1 = good answer, 0 = bad answer


@dataclass(frozen=True)
class TraceSettings:
    enabled: bool = False
    base_url: str = ""
    public_key: str = ""
    secret_key: str = field(default="", repr=False)
    send_text: bool = True

    @property
    def ready(self) -> bool:
        return self.enabled and bool(self.base_url and self.public_key and self.secret_key)


def clean(value: Any, send_text: bool) -> Any:
    """`value` as it may leave the app: each text masked (or replaced), whatever object it sits in."""
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, str):
        if not send_text:
            return NOT_SENT
        text, _ = secrets.redact(value)
        return personal.mask_text(text)
    if isinstance(value, dict):
        return {str(k): clean(v, send_text) for k, v in value.items()}
    if isinstance(value, list | tuple | set):
        return [clean(v, send_text) for v in value]
    if hasattr(value, "model_dump"):  # LangChain messages and other pydantic objects
        try:
            return clean(value.model_dump(), send_text)
        except Exception:  # noqa: BLE001 - an object that cannot dump itself is sent as its text, masked
            pass
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return clean(dataclasses.asdict(value), send_text)
    return clean(str(value), send_text)  # anything else: its text, never the raw object


@dataclass
class TraceRun:
    """One chat answer's trace: the handler Langfuse's plug-in records with, and the trace's id (saved with the answer,
    so a thumbs up or down later lands on it). Every root run given `config` joins the same trace."""

    handler: Any
    trace_id: str
    user_id: str
    session_id: str

    def config(self, name: str) -> RunnableConfig:
        return {"callbacks": [self.handler], "run_name": name,
                "metadata": {"langfuse_user_id": self.user_id, "langfuse_session_id": self.session_id,
                             "langfuse_tags": ["chat"]}}


def masker(send_text: bool) -> Callable[..., Any]:
    def mask(*, data: Any, **_: Any) -> Any:
        return clean(data, send_text)

    return mask


class Tracer:
    """The app's one Langfuse connection, rebuilt when the Settings change. Every method is safe to call when tracing
    is off, and a Langfuse failure never stops an answer: it is logged and the answer goes on untraced."""

    def __init__(self, build: Callable[[TraceSettings], Langfuse] | None = None) -> None:
        self._lock = threading.Lock()
        self._conf = TraceSettings()
        self._client: Langfuse | None = None
        self._build = build or _connect

    @property
    def on(self) -> bool:
        return self._client is not None

    def configure(self, conf: TraceSettings) -> None:
        with self._lock:
            if conf == self._conf:
                return
            old, old_key = self._client, self._conf.public_key
            self._conf, self._client = conf, None
            if old is not None:
                _close(old, old_key)
            if conf.ready:
                try:
                    self._client = self._build(conf)
                except Exception:  # noqa: BLE001 - a bad address or package problem leaves tracing off
                    log.exception("Langfuse could not be set up; chat answers are not traced")

    def start(self, user_id: str, session_id: str) -> TraceRun | None:
        """A new trace for one chat answer, or None when tracing is off (or Langfuse fails: the answer goes on)."""
        if self._client is None:
            return None
        try:
            from langfuse import Langfuse
            from langfuse.langchain import CallbackHandler

            trace_id = Langfuse.create_trace_id()
            handler: CallbackHandler = CallbackHandler(public_key=self._conf.public_key,
                                                       trace_context={"trace_id": trace_id})
            return TraceRun(handler, trace_id, user_id, session_id)
        except Exception:  # noqa: BLE001
            log.exception("Langfuse handler failed; this answer is not traced")
            return None

    def score(self, trace_id: str, good: bool, comment: str = "") -> bool:
        """Send a thumbs up (1) or down (0) for the answer traced as `trace_id`. False when not sent."""
        client = self._client
        if client is None or not trace_id:
            return False
        try:
            # one score per answer: a changed rating replaces the earlier one (same score id)
            client.create_score(name=SCORE_NAME, value=1 if good else 0, trace_id=trace_id, data_type="BOOLEAN",
                                score_id=f"{trace_id}-rating", comment=clean(comment, self._conf.send_text) or None)
            return True
        except Exception:  # noqa: BLE001
            log.exception("Langfuse score not sent")
            return False

    def check(self) -> str:
        """Whether Langfuse accepts the saved keys, in words. Makes one request to Langfuse."""
        client = self._client
        if client is None:
            return "Tracing is off, or the address or a key is missing."
        try:
            client.auth_check()
            return ""
        except Exception as exc:  # noqa: BLE001
            return f"Langfuse refused the connection: {str(exc)[:200]}"

    def close(self) -> None:
        """Send what is waiting and stop (on server shutdown)."""
        with self._lock:
            if self._client is not None:
                _close(self._client, self._conf.public_key)
            self._client, self._conf = None, TraceSettings()


def _connect(conf: TraceSettings, **extra: Any) -> Langfuse:
    """`extra`: more Langfuse options (tests keep spans in memory with `span_exporter`)."""
    from langfuse import Langfuse
    from opentelemetry.sdk.trace import TracerProvider

    return Langfuse(public_key=conf.public_key, secret_key=conf.secret_key, base_url=conf.base_url,
                    mask=masker(conf.send_text), tracer_provider=TracerProvider(), environment="chat", **extra)


def _close(client: Langfuse, public_key: str) -> None:
    try:
        client.shutdown()
    except Exception:  # noqa: BLE001
        log.exception("Langfuse did not shut down cleanly")
    # Langfuse keeps one connection per public key for the life of the process, even after shutdown; forget it, or
    # saving new settings with the same public key (a new secret, address or "send text") would reuse the old one
    try:
        from langfuse._client.resource_manager import LangfuseResourceManager

        with LangfuseResourceManager._lock:
            LangfuseResourceManager._instances.pop(public_key, None)
    except Exception:  # noqa: BLE001
        log.exception("Langfuse's connection list could not be cleared; restart the server after changing its keys")
