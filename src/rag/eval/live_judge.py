"""Opens the owner's chat model for judging. Like `open_live`, this is a place that opens the saved model key, so it
refuses unless the owner's time-limited permission is valid; the key stays inside the process."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

from rag.config import Settings
from rag.eval import permission
from rag.eval.failures import explain
from rag.eval.judge import Ask

JUDGE_TIMEOUT = 300.0  # seconds for one judge call


@dataclass
class LiveJudge:
    ask: Ask
    name: str  # the model that judges, for the record
    close: Any
    from_settings: bool = False  # a separate judge saved in Settings
    same_as_answerer: bool = False  # the judge is the model that wrote the answers: less independent
    effort: str = "medium"  # the judge's own thinking effort (part of its id: a judge at another effort is another)
    used: dict[str, int] = field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0,
                                                          "cache_write_tokens": 0, "cache_read_tokens": 0,
                                                          "calls": 0})

    @property
    def judge_id_name(self) -> str:
        return f"{self.name}@{self.effort}"

    @property
    def tokens(self) -> int:
        return self.used["input_tokens"] + self.used["cache_write_tokens"] + self.used["output_tokens"]


def usage_of(message: Any) -> dict[str, int]:
    """Tokens one reply used, from LangChain's usage metadata (0 when the provider does not say). Cache reads are kept
    apart, as for answers (`results.tokens_of`): recorded, not in the judge's token total."""
    meta = getattr(message, "usage_metadata", None) or {}
    details = meta.get("input_token_details") or {}
    read, write = int(details.get("cache_read") or 0), int(details.get("cache_creation") or 0)
    return {"input_tokens": max(int(meta.get("input_tokens") or 0) - read - write, 0),
            "output_tokens": int(meta.get("output_tokens") or 0), "cache_write_tokens": write,
            "cache_read_tokens": read}


def judge_choice(judge: dict[str, Any]) -> tuple[str | None, bool]:
    """A run's judge choice as (model, use_separate): "saved" grades with the separate judge saved in Settings,
    "model" with the named model on the answering connection, anything else with the answering model itself. The
    judge step and the RAGAS process both read it here, so they grade with the same model."""
    mode = str(judge.get("mode", "saved"))
    model = str(judge.get("model", "")).strip() or None if mode == "model" else None
    return model, mode == "saved"


def open_judge(settings: Settings, email: str | None = None, model: str | None = None,
               use_separate: bool = True, check_permission: bool = True, effort: str | None = None) -> LiveJudge:
    """`use_separate=False` grades with the answering model's own key even when a separate judge is saved.
    The judge thinks at its OWN effort (the admin's "judge thinking effort" setting, medium by default; `effort`
    overrides it), never at the effort of the run it grades: a run at low effort must not get a lenient judge."""
    if check_permission:
        permission.require(settings.data_dir, ("model",))
    from langchain_core.messages import HumanMessage, SystemMessage

    from rag.api.db import AppDB
    from rag.api.models import ROOM_TO_THINK, build_chat_model
    from rag.api.settings import SettingsService
    from rag.api.vault import load_box

    db = AppDB(settings.data_dir / "app.db")
    try:
        prefs = SettingsService(db, load_box(settings.settings_key, settings.data_dir), settings)
        prefs.set_policy(settings.model_copy(update=prefs.workspace_overrides()))
        user = db.run_as(email)
        active = user is not None and not user.disabled
        own = prefs.user_model(user) if active and user is not None else None
        separate = prefs.judge_model(user) if active and user is not None and model is None and use_separate else None
        setup = separate or own
        if setup is None:
            raise ValueError("no active account with a chat model saved (Settings page; or use --user EMAIL)")
        assert user is not None
        effort = effort or prefs.judge_effort(user)
        setup = replace(setup, thinking_effort=effort)
        # a reasoning model can spend a small output limit thinking and return nothing: the judge gets room to finish
        chat = build_chat_model(replace(setup, max_output_tokens=max(setup.max_output_tokens, ROOM_TO_THINK)), model)
    except BaseException:  # no account, or the model could not be built: the database is not left open
        db.close()
        raise
    patient = chat.bind(timeout=JUDGE_TIMEOUT)  # a reasoning model may think for minutes before it answers
    cold = patient.bind(temperature=0)  # the same answer for the same input, where the provider allows it
    state = {"fixed": True}
    used = {"input_tokens": 0, "output_tokens": 0, "cache_write_tokens": 0, "cache_read_tokens": 0, "calls": 0}
    lock = threading.Lock()

    def count(message: Any) -> str:
        with lock:  # judge calls run side by side
            for k, v in usage_of(message).items():
                used[k] += v
            used["calls"] += 1
        return str(message.text)

    def ask(system: str, user_text: str) -> str:
        return count(invoke_patiently(cold, patient, state, [SystemMessage(system), HumanMessage(user_text)]))

    return LiveJudge(ask, model or setup.model, db.close, separate is not None,
                     own is not None and (model or setup.model) == own.model and setup.provider == own.provider,
                     effort, used)


RETRIES = 3  # a busy, down or timed-out provider is asked again this many times
RETRY_PAUSE = 8.0  # seconds before the first retry; doubled for each next one (8, 16, 32)
PASSING = ("busy", "down", "timeout")  # failures that pass with time (failures.explain)


def invoke_patiently(cold: Any, patient: Any, state: dict[str, bool], messages: list[Any], *,
                     retries: int = RETRIES, pause: float = RETRY_PAUSE,
                     sleep: Callable[[float], None] = time.sleep) -> Any:
    """One judge call. A provider that is rate-limiting, down or slow is asked again after a pause, so a burst of
    judge calls is not lost. Temperature 0 (`cold`, the same grade for the same input) is tried first and dropped for
    good only when the provider refuses it: the same call then works without it. A busy provider, or an error the
    call without temperature 0 also gets, keeps it for the rest of the job."""
    for attempt in range(retries + 1):
        try:
            if state["fixed"]:
                try:
                    return cold.invoke(messages)
                except Exception as exc:
                    if explain(exc).kind in PASSING:
                        raise
                    out = patient.invoke(messages)  # failing too, the error was not about the temperature
                    state["fixed"] = False  # this provider refuses a fixed temperature: judge without it
                    return out
            return patient.invoke(messages)
        except Exception as exc:
            if explain(exc).kind not in PASSING or attempt == retries:
                raise
            sleep(pause)
            pause *= 2
    raise AssertionError("unreachable")
