"""Opens the owner's chat model for judging. Like `open_live`, this is a place that opens the saved model key, so it
refuses unless the owner's time-limited permission is valid; the key stays inside the process."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rag.config import Settings
from rag.eval import permission
from rag.eval.judge import Ask


@dataclass
class LiveJudge:
    ask: Ask
    name: str  # the model that judges, for the record
    close: Any
    from_settings: bool = False  # a separate judge saved in Settings
    same_as_answerer: bool = False  # the judge is the model that wrote the answers: less independent


def open_judge(settings: Settings, email: str | None = None, model: str | None = None,
               use_separate: bool = True) -> LiveJudge:
    """`use_separate=False` grades with the answering model's own key even when a separate judge is saved."""
    permission.require(settings.data_dir, ("model",))
    from langchain_core.messages import HumanMessage, SystemMessage

    from rag.api.db import AppDB
    from rag.api.models import build_chat_model
    from rag.api.settings import SettingsService
    from rag.api.vault import load_box

    db = AppDB(settings.data_dir / "app.db")
    prefs = SettingsService(db, load_box(settings.settings_key, settings.data_dir), settings)
    prefs.set_policy(settings.model_copy(update=prefs.workspace_overrides()))
    if email:
        found = db.user_by_email(email)
        user = found[0] if found else None
    else:
        user = next((u for u in db.users() if u.is_admin and not u.disabled), None)
    active = user is not None and not user.disabled
    own = prefs.user_model(user) if active and user is not None else None
    separate = prefs.judge_model(user) if active and user is not None and model is None and use_separate else None
    setup = separate or own
    if setup is None:
        db.close()
        raise ValueError("no active account with a chat model saved (Settings page; or use --user EMAIL)")
    chat = build_chat_model(setup, model)
    cold = chat.bind(temperature=0)  # the same answer for the same input, where the provider allows it
    state = {"fixed": True}

    def ask(system: str, user_text: str) -> str:
        messages = [SystemMessage(system), HumanMessage(user_text)]
        if state["fixed"]:
            try:
                return str(cold.invoke(messages).text)
            except Exception:  # noqa: BLE001 - some providers refuse a fixed temperature: judge without it
                state["fixed"] = False
        return str(chat.invoke(messages).text)

    return LiveJudge(ask, model or setup.model, db.close, separate is not None,
                     own is not None and (model or setup.model) == own.model and setup.provider == own.provider)
