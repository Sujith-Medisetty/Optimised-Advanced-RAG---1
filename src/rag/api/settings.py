"""Settings kept in the database: what each person brings (their model, key, preferences) and what an admin sets for
the whole workspace (shared model, parser and reranker credentials, code folders).

The server's environment file keeps only infrastructure (where the data and the index live, session secrets). Anything
a person or admin should be able to change in the UI lives here, so nobody edits files or restarts a server to
change a key. Secrets are encrypted at rest (see vault.py), are never sent to the browser, and are only revealed when
their owner clicks the eye icon (`reveal`).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from rag.api.db import AppDB, User
from rag.api.vault import SecretBox, VaultError, mask
from rag.config import Settings

PROVIDERS = ["anthropic", "openai", "google", "openai_compatible"]
PROVIDER_LABELS = {"anthropic": "Anthropic (Claude)", "openai": "OpenAI", "google": "Google (Gemini)",
                   "openai_compatible": "OpenAI-compatible server (admins)"}
DEFAULT_MODELS = {"anthropic": "claude-sonnet-5-5"}  # nothing is guessed for other providers: pick from the list
STYLES = ["concise", "balanced", "detailed"]
MAX_ROOTS = 20
WORKSPACE = "workspace"


@dataclass(frozen=True)
class Spec:
    key: str
    scope: str  # "user" | "workspace"
    kind: str  # text | secret | number | choice | bool | list
    label: str
    help: str = ""
    group: str = ""
    choices: tuple[str, ...] = ()
    default: Any = None
    lo: float | None = None
    hi: float | None = None
    admin_only: bool = False  # on a user-scope field: only admins may set it


SPECS: list[Spec] = [
    # ---- personal: the model people bring
    Spec("model_provider", "user", "choice", "Provider", "Who runs the model.", "Your model",
         tuple(PROVIDERS), "anthropic"),
    Spec("api_key", "user", "secret", "API key", "Your own key. Stored encrypted; only you can reveal it.",
         "Your model"),
    Spec("model_name", "user", "text", "Model", "The exact model id. Use “Load models” to pick from your account.",
         "Your model"),
    Spec("base_url", "user", "text", "Server URL", "Only for an OpenAI-compatible server (admins only).",
         "Your model", admin_only=True),
    Spec("compaction_model", "user", "text", "Model for summaries",
         "Optional, usually a smaller and cheaper model. It shortens old messages when a chat gets long. Empty = the "
         "model above.", "Your model"),
    # ---- personal: behaviour
    Spec("answer_style", "user", "choice", "Answer style", "How long answers should be.", "Preferences",
         tuple(STYLES), "balanced"),
    Spec("max_tool_calls", "user", "number", "Most lookups per question",
         "After this many searches or reads the assistant must answer.", "Preferences", default=12, lo=1, hi=30),
    Spec("max_output_tokens", "user", "number", "Longest answer (tokens)", "", "Preferences", default=2048, lo=256,
         hi=32000),
    Spec("context_budget", "user", "number", "Shorten the chat after (tokens)",
         "When a conversation grows past this, older messages are summarised so it stays fast and cheap.",
         "Preferences", default=24000, lo=4000, hi=200000),
    Spec("price_in", "user", "number", "Price per million input tokens (USD)",
         "Optional. With both prices set, each answer shows its estimated cost.", "Cost display", lo=0, hi=10000),
    Spec("price_out", "user", "number", "Price per million output tokens (USD)", "", "Cost display", lo=0, hi=10000),
    # ---- workspace (admins)
    Spec("shared_enabled", "workspace", "bool", "Let members use the workspace model",
         "Members who did not add their own key use the model below.", "Shared model", default=True),
    Spec("shared_provider", "workspace", "choice", "Provider", "", "Shared model", tuple(PROVIDERS), "anthropic"),
    Spec("shared_api_key", "workspace", "secret", "API key", "", "Shared model"),
    Spec("shared_model", "workspace", "text", "Model", "", "Shared model"),
    Spec("shared_base_url", "workspace", "text", "Server URL", "Only for an OpenAI-compatible server.",
         "Shared model"),
    Spec("voyage_api_key", "workspace", "secret", "Voyage API key",
         "Embeds files and questions, and reranks results. One embedding setup serves the whole workspace.",
         "Search and parsing"),
    Spec("cohere_api_key", "workspace", "secret", "Cohere API key", "Only if reranking is set to Cohere.",
         "Search and parsing"),
    Spec("azure_docintel_endpoint", "workspace", "text", "Azure Document Intelligence endpoint",
         "For hard-to-read scanned documents.", "Search and parsing"),
    Spec("azure_docintel_key", "workspace", "secret", "Azure Document Intelligence key", "", "Search and parsing"),
    Spec("llamaparse_api_key", "workspace", "secret", "LlamaParse API key", "", "Search and parsing"),
    Spec("code_access", "workspace", "choice", "Who may explore code", "Code is read live, never copied.",
         "Code folders", ("admins", "everyone"), "admins"),
    Spec("code_roots", "workspace", "list", "Code folders",
         "Folders on the server that hold your repositories. The assistant can search and read files in them.",
         "Code folders"),
]
BY_KEY = {(s.scope, s.key): s for s in SPECS}
# workspace secrets that may still come from the server environment (older setups), and what they map to
ENV_FALLBACK = {"voyage_api_key": "voyage_api_key", "cohere_api_key": "cohere_api_key",
                "azure_docintel_key": "azure_docintel_key", "azure_docintel_endpoint": "azure_docintel_endpoint",
                "llamaparse_api_key": "llamaparse_api_key", "shared_api_key": "anthropic_api_key"}
_URL_OK = {"http", "https"}
_DENIED_ROOTS = {"/", "/etc", "/var", "/usr", "/bin", "/sbin", "/System", "/Library", "/private", "/dev", "/proc",
                 "/sys", "/root", "/home", "/Users", "/Volumes", "/tmp", "/opt", "/boot", "/lib", "/run",
                 "/private/var", "/private/tmp", "/private/etc"}  # whole-system folders: too broad to choose
_DENIED_PREFIXES = ("/etc", "/private/etc", "/proc", "/sys", "/dev", "/boot", "/root")  # nothing inside these either


class SettingsError(Exception):
    """The change was refused; the message is meant for the person who made it."""


@dataclass
class ModelSetup:
    provider: str
    model: str
    api_key: str = field(repr=False)
    base_url: str
    source: str  # "you" | "workspace"
    compaction_model: str = ""
    max_tool_calls: int = 12
    max_output_tokens: int = 2048
    context_budget: int = 24000
    answer_style: str = "balanced"
    price_in: float | None = None
    price_out: float | None = None


def validate_code_root(raw: str, data_dir: Path | None = None) -> str:
    """An absolute, existing folder that is not a system location, a hidden folder in the home directory (.ssh, .aws)
    or where this app keeps its own data and keys. Returns its resolved path."""
    text = raw.strip()
    if not text or "\0" in text or "\n" in text:
        raise SettingsError("Give a folder path.")
    path = Path(text).expanduser()
    if not path.is_absolute():
        raise SettingsError(f"{text!r} is not an absolute path (it should start with / or ~).")
    try:
        real = path.resolve(strict=True)
    except OSError as exc:
        raise SettingsError(f"{text!r} does not exist on the server.") from exc
    if not real.is_dir():
        raise SettingsError(f"{text!r} is a file, not a folder.")
    home = Path.home().resolve()
    name = str(real)
    if name in _DENIED_ROOTS or real == home or name.startswith(tuple(p + "/" for p in _DENIED_PREFIXES)):
        raise SettingsError(f"{real} is too broad or private. Choose the folder of one project or repository.")
    if home in real.parents and any(part.startswith(".") for part in real.relative_to(home).parts):
        raise SettingsError(f"{real} is a hidden folder in your home directory (it may hold keys). Choose a project.")
    if data_dir is not None:
        mine = data_dir.resolve()
        if real == mine or mine in real.parents or real in mine.parents:
            raise SettingsError("That folder holds this app's own data and keys. Choose a project folder.")
    return name


class SettingsService:
    def __init__(self, db: AppDB, box: SecretBox, env: Settings) -> None:
        self.db, self.box, self.env = db, box, env

    # ------------------------------------------------------------------------------------ reading
    def _scope(self, spec: Spec, user: User) -> str:
        return WORKSPACE if spec.scope == "workspace" else user.id

    def _raw(self, scope: str, key: str) -> str | None:
        row = self.db.get_setting(scope, key)
        if row is None:
            return None
        return self.box.open(row["value"]) if row["secret"] else str(row["value"])

    def _env_value(self, key: str) -> str:
        name = ENV_FALLBACK.get(key)
        value = getattr(self.env, name, "") if name else ""
        return value.get_secret_value() if hasattr(value, "get_secret_value") else str(value or "")

    def value(self, user: User, key: str, scope: str | None = None) -> Any:
        """The effective value: what was saved, else the built-in default."""
        spec = BY_KEY[(scope or ("workspace" if (WORKSPACE, key) in BY_KEY else "user"), key)]
        raw = self._raw(self._scope(spec, user), key)
        if raw is None:
            return spec.default
        return self._parse(spec, raw)

    def _parse(self, spec: Spec, raw: str) -> Any:
        if spec.kind == "number":
            return float(raw) if "." in raw else int(raw)
        if spec.kind == "bool":
            return raw == "true"
        if spec.kind == "list":
            return list(json.loads(raw))
        return raw

    def _env_default(self, key: str) -> Any:
        return {"max_tool_calls": self.env.llm_max_tool_calls, "max_output_tokens": self.env.llm_max_tokens,
                "price_in": self.env.llm_price_in_per_mtok, "price_out": self.env.llm_price_out_per_mtok,
                "shared_model": self.env.llm_model}.get(key)

    def view(self, user: User) -> dict[str, Any]:
        """Everything the person may see and change. Secrets show only whether they are set and their last 4 chars."""
        out: dict[str, Any] = {"user": [], "workspace": [] if user.is_admin else None}
        for spec in SPECS:
            if spec.scope == "workspace" and not user.is_admin:
                continue
            scope = self._scope(spec, user)
            row = self.db.get_setting(scope, spec.key)
            item: dict[str, Any] = {"key": spec.key, "label": spec.label, "help": spec.help, "kind": spec.kind,
                                    "group": spec.group, "choices": list(spec.choices), "default": spec.default,
                                    "editable": not (spec.admin_only and not user.is_admin), "lo": spec.lo,
                                    "hi": spec.hi}
            if spec.kind == "secret":
                env_set = bool(self._env_value(spec.key)) if spec.scope == "workspace" else False
                if row is not None:
                    hint = mask(self.box.open(row["value"]))
                    item.update(set=True, hint=hint, source="saved")
                else:
                    item.update(set=env_set, hint="", source="environment" if env_set else "none")
            else:
                raw = self._raw(scope, spec.key) if row is not None else None
                shown = self._parse(spec, raw) if raw is not None else self._env_default(spec.key)
                if spec.key == "code_roots" and raw is None:
                    shown = [str(p) for p in self.env.code_roots]
                item.update(value=shown if shown is not None else spec.default, set=row is not None)
            if spec.key == "model_provider" and not user.is_admin:
                item["choices"] = [c for c in spec.choices if c != "openai_compatible"]
            (out["workspace"] if spec.scope == "workspace" else out["user"]).append(item)
        return out

    def reveal(self, user: User, scope: str, key: str) -> str:
        """The plaintext of ONE secret, for its owner (the eye icon). Workspace secrets: admins only."""
        spec = BY_KEY.get((scope, key))
        if spec is None or spec.kind != "secret":
            raise SettingsError("That is not a secret setting.")
        if spec.scope == "workspace" and not user.is_admin:
            raise SettingsError("Only admins can see workspace secrets.")
        raw = self._raw(self._scope(spec, user), key)
        if raw is None:
            raise SettingsError("Nothing is saved here. Keys that come from the server environment are not shown.")
        return raw

    # ----------------------------------------------------------------------------------- writing
    def _validate(self, spec: Spec, value: Any, user: User) -> str:
        if spec.admin_only and not user.is_admin:
            raise SettingsError(f"Only admins can change “{spec.label}”.")
        label = spec.label
        if spec.kind == "choice":
            if value not in spec.choices:
                raise SettingsError(f"{label}: choose one of {', '.join(spec.choices)}.")
            if value == "openai_compatible" and not user.is_admin:
                raise SettingsError("Only admins can use an OpenAI-compatible server.")
            return str(value)
        if spec.kind == "bool":
            return "true" if bool(value) else "false"
        if spec.kind == "number":
            try:
                num = float(value)
            except (TypeError, ValueError) as exc:
                raise SettingsError(f"{label} must be a number.") from exc
            if (spec.lo is not None and num < spec.lo) or (spec.hi is not None and num > spec.hi):
                raise SettingsError(f"{label} must be between {spec.lo:g} and {spec.hi:g}.")
            return str(int(num)) if num == int(num) else str(num)
        if spec.kind == "list":
            if not isinstance(value, list):
                raise SettingsError(f"{label} must be a list.")
            roots = list(dict.fromkeys(validate_code_root(str(v), self.env.data_dir) for v in value))
            if len(roots) > MAX_ROOTS:
                raise SettingsError(f"At most {MAX_ROOTS} folders.")
            return json.dumps(roots)
        text = str(value).strip()
        if len(text) > 600 or re.search(r"[\r\n\0]", text):
            raise SettingsError(f"{label}: that value is not valid.")
        if spec.key.endswith("base_url") or spec.key.endswith("endpoint"):
            parts = urlsplit(text)
            if text and (parts.scheme not in _URL_OK or not parts.hostname):
                raise SettingsError(f"{label} must be a full http(s) address.")
        return text

    def update(self, user: User, scope: str, changes: dict[str, Any]) -> list[str]:
        """Save several settings at once (all or none). An empty string clears a setting. Returns the keys changed."""
        if scope == "workspace" and not user.is_admin:
            raise SettingsError("Only admins can change workspace settings.")
        staged: list[tuple[Spec, str | None]] = []
        for key, value in changes.items():
            spec = BY_KEY.get((scope, key))
            if spec is None:
                raise SettingsError(f"Unknown setting {key!r}.")
            empty = value is None or (isinstance(value, str) and not value.strip()) or value == []
            staged.append((spec, None if empty and spec.kind != "bool" else self._validate(spec, value, user)))
        for spec, text in staged:
            where = self._scope(spec, user)
            if text is None:
                self.db.delete_setting(where, spec.key)
            else:
                stored = self.box.seal(text) if spec.kind == "secret" else text
                self.db.put_setting(where, spec.key, stored, spec.kind == "secret", user.id)
        return [s.key for s, _ in staged]

    def import_environment(self, user: User) -> list[str]:
        """Copy workspace secrets that still live in the server environment into the encrypted database (server-side:
        the values never reach the browser). Only fills what is not already saved."""
        if not user.is_admin:
            raise SettingsError("Only admins can do this.")
        moved = []
        for key in ENV_FALLBACK:
            if self.db.get_setting(WORKSPACE, key) is None and (value := self._env_value(key)):
                spec = BY_KEY[(WORKSPACE, key)]
                self.db.put_setting(WORKSPACE, key, self.box.seal(value) if spec.kind == "secret" else value,
                                    spec.kind == "secret", user.id)
                moved.append(key)
        return moved

    def delete_person(self, user_id: str) -> None:
        self.db.delete_user_settings(user_id)

    # -------------------------------------------------------------------------------- resolution
    def _saved(self, scope: str, key: str) -> str:
        try:
            return self._raw(scope, key) or ""
        except VaultError:
            return ""  # an unreadable secret counts as "not set"; the settings page tells the person to enter it again

    def user_model(self, user: User) -> ModelSetup | None:
        """Which model answers this person's questions: their own key first, then the shared workspace model."""
        prefs: dict[str, Any] = {
            "compaction_model": self._saved(user.id, "compaction_model"),
            "max_tool_calls": int(self._saved(user.id, "max_tool_calls") or self.env.llm_max_tool_calls),
            "max_output_tokens": int(self._saved(user.id, "max_output_tokens") or self.env.llm_max_tokens),
            "context_budget": int(self._saved(user.id, "context_budget") or 24000),
            "answer_style": self._saved(user.id, "answer_style") or "balanced",
        }
        for k in ("price_in", "price_out"):
            raw = self._saved(user.id, k)
            prefs[k] = float(raw) if raw else self._env_default(k)
        own_key = self._saved(user.id, "api_key")
        if own_key:
            provider = self._saved(user.id, "model_provider") or "anthropic"
            model = self._saved(user.id, "model_name") or DEFAULT_MODELS.get(provider, "")
            if not model:
                return None
            return ModelSetup(provider, model, own_key, self._saved(user.id, "base_url"), "you", **prefs)
        if self._saved(WORKSPACE, "shared_enabled") != "false":
            key = self._saved(WORKSPACE, "shared_api_key") or self._env_value("shared_api_key")
            if key:
                provider = self._saved(WORKSPACE, "shared_provider") or "anthropic"
                env_model = self.env.llm_model if provider == "anthropic" else ""
                model = self._saved(WORKSPACE, "shared_model") or env_model or DEFAULT_MODELS.get(provider, "")
                if model:
                    return ModelSetup(provider, model, key, self._saved(WORKSPACE, "shared_base_url"), "workspace",
                                      **prefs)
        return None

    def model_hint(self, user: User) -> str:
        """Why chat cannot run for this person, in words (shown in the UI)."""
        provider = self._saved(user.id, "model_provider") or "anthropic"
        if self._saved(user.id, "api_key") and not (self._saved(user.id, "model_name") or DEFAULT_MODELS.get(provider)):
            return "Choose a model in Settings."
        return "Add your API key in Settings to start chatting."

    def workspace_overrides(self) -> dict[str, Any]:
        """Values that replace the server-environment ones when the workspace Settings were used."""
        out: dict[str, Any] = {}
        for key in ("voyage_api_key", "cohere_api_key", "azure_docintel_key", "azure_docintel_endpoint",
                    "llamaparse_api_key"):
            if value := self._saved(WORKSPACE, key):
                out[key] = value
        if (raw := self.db.get_setting(WORKSPACE, "code_roots")) is not None:
            out["code_roots"] = [Path(p) for p in json.loads(raw["value"])]
        access = self._saved(WORKSPACE, "code_access")
        if access:
            out["code_acl_groups"] = ["*"] if access == "everyone" else ["admin"]
        elif not self.env.code_acl_groups:
            out["code_acl_groups"] = ["admin"]  # nothing chosen anywhere: admins may use the folders they add
        return out

    def connection(self, user: User, scope: str) -> tuple[str, str, str]:
        """(provider, key, server url) as saved, for listing models without sending the key back to the browser."""
        if scope == WORKSPACE:
            return (self._saved(WORKSPACE, "shared_provider") or "anthropic",
                    self._saved(WORKSPACE, "shared_api_key") or self._env_value("shared_api_key"),
                    self._saved(WORKSPACE, "shared_base_url"))
        return (self._saved(user.id, "model_provider") or "anthropic", self._saved(user.id, "api_key"),
                self._saved(user.id, "base_url"))

    def shared_ready(self) -> str | None:
        """The workspace model's name when members can use it, else None."""
        if self._saved(WORKSPACE, "shared_enabled") == "false":
            return None
        if not (self._saved(WORKSPACE, "shared_api_key") or self._env_value("shared_api_key")):
            return None
        provider = self._saved(WORKSPACE, "shared_provider") or "anthropic"
        env_model = self.env.llm_model if provider == "anthropic" else ""
        return self._saved(WORKSPACE, "shared_model") or env_model or DEFAULT_MODELS.get(provider) or None
