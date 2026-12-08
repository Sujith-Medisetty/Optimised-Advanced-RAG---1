"""Settings kept in the database: what each person brings (their model, key, preferences) and what an admin sets for
the whole workspace (rules only: embedding model, parsers, search tuning, who may sign up, code folders).

Nobody shares credentials: every person, members and admins alike, brings their own model key and their own Voyage
and LlamaParse keys. The workspace only decides WHICH services are used, never pays for them.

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

from rag import credentials
from rag.api.db import AppDB, User
from rag.api.vault import SecretBox, VaultError, mask
from rag.config import Settings
from rag.discovery.classify import classify
from rag.parsing.plain import PlainTextParser

PROVIDERS = ["anthropic", "openai", "google", "openai_compatible"]
PROVIDER_LABELS = {"anthropic": "Anthropic (Claude)", "openai": "OpenAI", "google": "Google (Gemini)",
                   "openai_compatible": "OpenAI-compatible server (admins)"}
DEFAULT_MODELS = {"anthropic": "claude-sonnet-5-5"}  # nothing is guessed for other providers: pick from the list
STYLES = ["concise", "balanced", "detailed"]
EFFORTS = ["default", "low", "medium", "high", "xhigh", "max"]  # how hard the model thinks (MiniMax `reasoning_effort`)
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
    labels: tuple[tuple[str, str], ...] = ()  # (value, label) for choices that need a friendlier name
    integer: bool = False
    reindex: bool = False  # changing it makes every file be embedded again (embedding model / size)
    config: bool = False  # the key is also the name of a field of the server Settings: it overrides that field


SPECS: list[Spec] = [
    # ---- personal: the model people bring
    Spec("model_provider", "user", "choice", "Provider", "Who runs the model.", "Your model",
         tuple(PROVIDERS), "anthropic"),
    Spec("api_key", "user", "secret", "API key", "Your own key. Stored encrypted; only you can reveal it.",
         "Your model"),
    Spec("model_name", "user", "text", "Model", "The exact model id. Use “Load models” to pick from your account.",
         "Your model"),
    Spec("base_url", "user", "text", "Server URL",
         "Required for these servers. Use the address from your provider's docs, for example "
         "https://api.minimax.io/v1 (keys only work in the region they were made in).",
         "Your model", admin_only=True),
    Spec("compaction_model", "user", "text", "Model for summaries",
         "Optional, usually a smaller and cheaper model. It shortens old messages when a chat gets long and writes "
         "each chat's name. Empty = the model above.", "Your model"),
    # ---- personal: behaviour
    Spec("answer_style", "user", "choice", "Answer style", "How long answers should be.", "Preferences",
         tuple(STYLES), "balanced"),
    Spec("thinking_effort", "user", "choice", "Thinking effort",
         "How long the model thinks before answering. Lower is faster and uses fewer tokens; higher is more careful. "
         "Used with MiniMax models (MiniMax-M3 ignores it); other providers are not sent it.", "Preferences",
         tuple(EFFORTS), "default", labels=(("default", "The model's own default (max)"), ("low", "Low: fastest"),
                                            ("medium", "Medium"), ("high", "High"), ("xhigh", "Extra high"),
                                            ("max", "Max: slowest, most thorough"))),
    Spec("max_tool_calls", "user", "number", "Most lookups per question",
         "After this many searches or reads the assistant must answer.", "Preferences", default=12, lo=1, hi=30),
    Spec("max_output_tokens", "user", "number", "Longest answer (tokens)",
         "Includes the hidden thinking some models do, so keep it generous.", "Preferences", default=4096, lo=256,
         hi=32000),
    Spec("context_budget", "user", "number", "Shorten the chat after (tokens)",
         "When a conversation grows past this, older messages are summarised so it stays fast and cheap.",
         "Preferences", default=24000, lo=4000, hi=200000),
    Spec("price_in", "user", "number", "Price per million input tokens (USD)",
         "Optional. With both prices set, each answer shows its estimated cost.", "Cost display", lo=0, hi=10000),
    Spec("price_out", "user", "number", "Price per million output tokens (USD)", "", "Cost display", lo=0, hi=10000),
    # ---- personal (admins): the model that grades answers in evaluations. Better a different model than the one that
    # answers, because a model tends to favour its own style. Empty = the evaluation uses your answering model.
    Spec("judge_provider", "user", "choice", "Provider",
         "Who runs the judge. A different company than your answering model is best.", "Judge model (evaluations)",
         tuple(PROVIDERS), "anthropic", admin_only=True),
    Spec("judge_api_key", "user", "secret", "API key",
         "Optional. The key for the judge, stored encrypted. Empty = the judge uses your answering model.",
         "Judge model (evaluations)", admin_only=True),
    Spec("judge_model_name", "user", "text", "Model", "The exact model id of the judge.", "Judge model (evaluations)",
         admin_only=True),
    Spec("judge_base_url", "user", "text", "Server URL", "Only for OpenAI-compatible servers.",
         "Judge model (evaluations)", admin_only=True),
    Spec("judge_thinking_effort", "user", "choice", "Thinking effort",
         "How long the judge thinks. It stays the same whatever effort a run's answering model uses, so verdicts stay "
         "comparable between runs. Medium unless you change it.", "Judge model (evaluations)", tuple(EFFORTS), "medium",
         admin_only=True),
    # ---- workspace (admins)
    # ---- personal: keys for the services this workspace uses (used only for your own files and questions)
    Spec("voyage_api_key", "user", "secret", "Voyage API key",
         "Embeds your files and questions, and reranks results, when the workspace uses Voyage.", "Your service keys"),
    Spec("llamaparse_api_key", "user", "secret", "LlamaParse API key",
         "Reads your PDF, Word, PowerPoint and HTML files. Cost is charged to your LlamaParse account.",
         "Your service keys"),
    # ---- workspace: embeddings
    Spec("embedder", "workspace", "choice", "Embedding model provider",
         "Turns text into vectors for search. Voyage is far better than the offline stand-in. Changing this (or the "
         "model or size) re-embeds every file; the old index is kept aside.", "Embeddings", ("hashing", "voyage"),
         "hashing", labels=(("hashing", "Offline stand-in (no key, lower quality)"), ("voyage", "Voyage AI")),
         reindex=True, config=True),
    Spec("voyage_embed_model", "workspace", "text", "Voyage embedding model",
         "For example voyage-3.5 or voyage-3-large.", "Embeddings", reindex=True, config=True),
    Spec("voyage_output_dimension", "workspace", "number", "Vector size (Voyage)",
         "Optional. Smaller vectors are cheaper to store and search; empty = the model's default.", "Embeddings",
         lo=64, hi=4096, integer=True, reindex=True, config=True),
    Spec("hashing_dimension", "workspace", "number", "Vector size (offline stand-in)", "", "Embeddings", lo=64, hi=4096,
         integer=True, reindex=True, config=True),
    Spec("voyage_batch_size", "workspace", "number", "Texts per embedding request", "", "Embeddings", lo=1, hi=1000,
         integer=True, config=True),
    Spec("embed_max_rpm", "workspace", "number", "Embedding requests per minute",
         "A cap that protects your plan's rate limit. 0 = no cap.", "Embeddings", lo=0, hi=100000, integer=True,
         config=True),
    # ---- workspace: reranking
    Spec("reranker", "workspace", "choice", "Reranker",
         "Re-orders the best matches before the assistant reads them. “None” skips it.", "Reranking",
         ("lexical", "voyage", "none"), "lexical",
         labels=(("lexical", "Offline stand-in"), ("voyage", "Voyage AI"), ("none", "None")),
         config=True),
    Spec("voyage_rerank_model", "workspace", "text", "Voyage rerank model", "For example rerank-2.5.", "Reranking",
         config=True),
    Spec("voyage_rerank_price_per_mtok", "workspace", "number", "Rerank price per million tokens (USD)",
         "Optional. With this and the embedding price set, the cost shown for each answer includes Voyage.",
         "Reranking", lo=0, hi=10000, config=True),
    Spec("voyage_embed_price_per_mtok", "workspace", "number", "Embedding price per million tokens (USD)",
         "Optional. Used for the question's own embedding in the cost of an answer.", "Reranking", lo=0, hi=10000,
         config=True),
    # ---- workspace: parsing
    Spec("llamaparse_tier", "workspace", "choice", "LlamaParse mode",
         "How hard LlamaParse works on each page. More capable modes cost more credits per page, charged to whoever "
         "adds the file, on their own LlamaParse key (check LlamaIndex's pricing page). Applies to files added from "
         "now on.", "Parsing", ("fast", "cost_effective", "agentic", "agentic_plus"), "cost_effective",
         labels=(("fast", "Fast: no AI, for plain text documents"),
                 ("cost_effective", "Cost effective: balanced, good for most documents"),
                 ("agentic", "Agentic: complex layouts, tables and charts"),
                 ("agentic_plus", "Agentic Plus: most accurate, most expensive")), config=True),
    Spec("parser_managed_max_pages", "workspace", "number", "Largest PDF sent to LlamaParse (pages)",
         "A cost guard: a PDF with more pages is refused with a clear message instead of being sent. 0 = no limit.",
         "Parsing", lo=0, hi=100000, integer=True, config=True),
    # ---- workspace: search tuning
    Spec("search_top_k", "workspace", "number", "Passages given to the assistant", "", "Search tuning", lo=1, hi=50,
         integer=True, config=True),
    Spec("search_candidates", "workspace", "number", "Candidates fetched per question", "", "Search tuning", lo=10,
         hi=500, integer=True, config=True),
    Spec("search_rerank_candidates", "workspace", "number", "Candidates that get reranked", "", "Search tuning", lo=5,
         hi=300, integer=True, config=True),
    Spec("search_dense_weight", "workspace", "number", "Weight of meaning-based matching", "", "Search tuning", lo=0,
         hi=10, config=True),
    Spec("search_sparse_weight", "workspace", "number", "Weight of exact-word matching", "", "Search tuning", lo=0,
         hi=10, config=True),
    Spec("search_expand", "workspace", "number", "Neighbouring passages to include", "", "Search tuning", lo=0, hi=5,
         integer=True, config=True),
    Spec("search_group_duplicates", "workspace", "bool", "Merge duplicate passages", "", "Search tuning", default=True,
         config=True),
    Spec("search_min_rerank_score", "workspace", "number", "Say “not found” below this score",
         "Empty = never refuse. Scores depend on the reranker; tune with the evaluation sweep.", "Search tuning",
         lo=-100, hi=100, config=True),
    Spec("agent_skip_seen_passages", "workspace", "bool", "Do not resend passages already read",
         "Later searches in one answer replace passages the assistant already read with a short note. Saves input "
         "tokens; turn it on only after an evaluation shows accuracy holds.", "Search tuning", default=False,
         config=True),
    Spec("agent_first_search", "workspace", "bool", "Search for the first question automatically",
         "The system makes the first search itself, so the assistant answers one step sooner. Only the first message "
         "of a chat, and only for questions of four words or more. Turn it on only after an evaluation shows "
         "accuracy holds.", "Search tuning", default=False, config=True),
    # ---- workspace: indexing and safety
    Spec("secrets_action", "workspace", "choice", "When a file contains a password or key",
         "The assistant must never see credentials that were left in a document.", "Indexing and safety",
         ("redact", "skip", "off"), "redact",
         labels=(("redact", "Hide the secret and index the rest"), ("skip", "Do not index the file"),
                 ("off", "Do nothing")), config=True),
    Spec("chunk_target_tokens", "workspace", "number", "Passage size (tokens)",
         "Applies to files indexed from now on. Use “Re-index everything” to apply it to existing files.",
         "Indexing and safety", lo=100, hi=2000, integer=True, config=True),
    Spec("chunk_max_tokens", "workspace", "number", "Largest passage (tokens)", "", "Indexing and safety", lo=150,
         hi=4000, integer=True, config=True),
    Spec("chunk_min_tokens", "workspace", "number", "Smallest passage (tokens)", "", "Indexing and safety", lo=20,
         hi=1000, integer=True, config=True),
    Spec("signup_mode", "workspace", "choice", "Who can create an account",
         "Admins can always add people themselves from the People page.", "Accounts",
         ("closed", "approval", "open"), "closed",
         labels=(("closed", "Invite only (admins add people)"), ("approval", "Approval needed (you accept or reject)"),
                 ("open", "Open (anyone can sign up and use it)"))),
    Spec("member_storage_mb", "workspace", "number", "Storage for each member's own files (MB)",
         "Protects the server on a public deployment. 0 = no limit.", "Accounts", lo=0, hi=1000000, integer=True,
         default=500),
    Spec("code_access", "workspace", "choice", "Who may explore code", "Code is read live, never copied.",
         "Code folders", ("admins", "everyone"), "admins"),
    Spec("code_roots", "workspace", "list", "Code folders",
         "Folders on the server that hold your repositories. The assistant can search and read files in them.",
         "Code folders"),
]
BY_KEY = {(s.scope, s.key): s for s in SPECS}
# workspace secrets that may still come from the server environment (older setups), and what they map to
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
    source: str = "you"
    compaction_model: str = ""
    max_tool_calls: int = 12
    max_output_tokens: int = 4096
    context_budget: int = 24000
    answer_style: str = "balanced"
    price_in: float | None = None
    price_out: float | None = None
    thinking_effort: str = "default"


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
        if real == mine or mine in real.parents:  # a project that contains the data folder is fine: it is hidden
            raise SettingsError("That folder is this app's own data and keys. Choose a project folder.")
    return name


class SettingsService:
    def __init__(self, db: AppDB, box: SecretBox, env: Settings) -> None:
        self.db, self.box, self.env = db, box, env
        self.policy = env  # the workspace's current rules (server defaults plus what admins saved)

    def set_policy(self, policy: Settings) -> None:
        self.policy = policy

    # ------------------------------------------------------------------------------------ reading
    def _scope(self, spec: Spec, user: User) -> str:
        return WORKSPACE if spec.scope == "workspace" else user.id

    def _raw(self, scope: str, key: str) -> str | None:
        row = self.db.get_setting(scope, key)
        if row is None:
            return None
        return self.box.open(row["value"]) if row["secret"] else str(row["value"])

    def value(self, user: User, key: str, scope: str | None = None) -> Any:
        """The effective value: what was saved, else the built-in default."""
        spec = BY_KEY[(scope or ("workspace" if (WORKSPACE, key) in BY_KEY else "user"), key)]
        raw = self._raw(self._scope(spec, user), key)
        if raw is None:
            return spec.default
        return self._parse(spec, raw)

    def workspace_value(self, key: str) -> Any:
        spec = BY_KEY[(WORKSPACE, key)]
        raw = self._saved(WORKSPACE, key)
        return self._parse(spec, raw) if raw else spec.default

    def _parse(self, spec: Spec, raw: str) -> Any:
        if spec.kind == "number":
            return float(raw) if "." in raw and not spec.integer else int(float(raw))
        if spec.kind == "bool":
            return raw == "true"
        if spec.kind == "list":
            return list(json.loads(raw))
        if spec.kind == "map":
            return dict(json.loads(raw))
        return raw

    def _env_default(self, key: str, spec: Spec | None = None) -> Any:
        """What applies when nothing is saved: the server's own default (from its environment or built in)."""
        if spec is not None and spec.config:
            value = getattr(self.env, key)
            return value
        return {"max_tool_calls": self.env.llm_max_tool_calls, "max_output_tokens": self.env.llm_max_tokens,
                "price_in": self.env.llm_price_in_per_mtok, "price_out": self.env.llm_price_out_per_mtok}.get(key)

    def view(self, user: User) -> dict[str, Any]:
        """Everything the person may see and change. Secrets show only whether they are set and their last 4 chars."""
        out: dict[str, Any] = {"user": [], "workspace": [] if user.is_admin else None}
        needed = self.services_needed()
        for spec in SPECS:
            if spec.scope == "workspace" and not user.is_admin:
                continue
            scope = self._scope(spec, user)
            row = self.db.get_setting(scope, spec.key)
            item: dict[str, Any] = {"key": spec.key, "label": spec.label, "help": spec.help, "kind": spec.kind,
                                    "group": spec.group, "choices": list(spec.choices), "default": spec.default,
                                    "editable": not (spec.admin_only and not user.is_admin), "lo": spec.lo,
                                    "hi": spec.hi, "labels": dict(spec.labels), "integer": spec.integer,
                                    "reindex": spec.reindex}
            if spec.kind == "secret":
                try:
                    hint = mask(self.box.open(row["value"])) if row is not None else ""
                except VaultError:
                    hint = "unreadable: enter it again"
                item.update(set=row is not None, hint=hint, source="saved" if row is not None else "none")
            else:
                raw = self._raw(scope, spec.key) if row is not None else None
                shown = self._parse(spec, raw) if raw is not None else self._env_default(spec.key, spec)
                if spec.key == "code_roots" and raw is None:
                    shown = [str(p) for p in self.env.code_roots]
                item.update(value=shown if shown is not None else spec.default, set=row is not None)
            if spec.key == "model_provider" and not user.is_admin:
                item["choices"] = [c for c in spec.choices if c != "openai_compatible"]
            if spec.group == "Your service keys":
                reason = needed.get(spec.key)
                item["group"] = "Keys this workspace needs" if reason else "Other services (optional)"
                item["needed_for"] = reason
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
            if spec.integer and num != int(num):
                raise SettingsError(f"{label} must be a whole number.")
            return str(int(num)) if num == int(num) else str(num)
        if spec.kind == "map":
            if not isinstance(value, dict) or len(value) > 40:
                raise SettingsError(f"{label} must be a list of pairs (at most 40).")
            pairs = {str(k).strip(): str(v).strip() for k, v in value.items() if str(k).strip()}
            if any(len(k) > 200 or re.search(r"[\r\n\0]", k) for k in pairs):
                raise SettingsError(f"{label}: that pattern is not valid.")
            return json.dumps(pairs)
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
            empty = value is None or (isinstance(value, str) and not value.strip()) or value in ([], {})
            staged.append((spec, None if empty and spec.kind != "bool" else self._validate(spec, value, user)))
        for spec, text in staged:
            where = self._scope(spec, user)
            if text is None:
                self.db.delete_setting(where, spec.key)
            else:
                stored = self.box.seal(text) if spec.kind == "secret" else text
                self.db.put_setting(where, spec.key, stored, spec.kind == "secret", user.id)
        return [s.key for s, _ in staged]

    def delete_person(self, user_id: str) -> None:
        self.db.delete_user_settings(user_id)

    # -------------------------------------------------------------------------------- resolution
    def _saved(self, scope: str, key: str) -> str:
        try:
            return self._raw(scope, key) or ""
        except VaultError:
            return ""  # an unreadable secret counts as "not set"; the settings page tells the person to enter it again

    def user_model(self, user: User) -> ModelSetup | None:
        """The model that answers this person's questions: always their own key, never anyone else's."""
        prefs: dict[str, Any] = {
            "compaction_model": self._saved(user.id, "compaction_model"),
            "max_tool_calls": int(self._saved(user.id, "max_tool_calls") or self.env.llm_max_tool_calls),
            "max_output_tokens": int(self._saved(user.id, "max_output_tokens") or self.env.llm_max_tokens),
            "context_budget": int(self._saved(user.id, "context_budget") or 24000),
            "answer_style": self._saved(user.id, "answer_style") or "balanced",
            "thinking_effort": self._saved(user.id, "thinking_effort") or "default",
        }
        for k in ("price_in", "price_out"):
            raw = self._saved(user.id, k)
            prefs[k] = float(raw) if raw else self._env_default(k)
        own_key = self._saved(user.id, "api_key")
        if own_key:
            provider = self._saved(user.id, "model_provider") or "anthropic"
            model = self._saved(user.id, "model_name") or DEFAULT_MODELS.get(provider, "")
            if not model or (provider == "openai_compatible" and not self._saved(user.id, "base_url")):
                return None  # (no server URL would send the key to OpenAI)
            return ModelSetup(provider, model, own_key, self._saved(user.id, "base_url"), "you", **prefs)
        return None

    def judge_model(self, user: User) -> ModelSetup | None:
        """The model that grades answers in evaluations, when an admin saved a separate one; else None (the caller then
        uses the answering model). Its key is only opened by the evaluation commands, after the owner's permission."""
        key = self._saved(user.id, "judge_api_key")
        if not key:
            return None
        provider = self._saved(user.id, "judge_provider") or "anthropic"
        model = self._saved(user.id, "judge_model_name") or DEFAULT_MODELS.get(provider, "")
        base = self._saved(user.id, "judge_base_url")
        if not model or (provider == "openai_compatible" and not base):
            return None
        return ModelSetup(provider, model, key, base, "judge")

    def judge_effort(self, user: User) -> str:
        """The judge's own thinking effort (medium unless an admin changed it), never the run's own effort."""
        return self._saved(user.id, "judge_thinking_effort") or "medium"

    def model_hint(self, user: User) -> str:
        """Why chat cannot run for this person, in words (shown in the UI)."""
        provider = self._saved(user.id, "model_provider") or "anthropic"
        if self._saved(user.id, "api_key") and provider == "openai_compatible" and not self._saved(user.id, "base_url"):
            return "Add your provider's server URL in Settings."
        if self._saved(user.id, "api_key") and not (self._saved(user.id, "model_name") or DEFAULT_MODELS.get(provider)):
            return "Choose a model in Settings."
        return "Add your API key in Settings to start chatting."

    def workspace_overrides(self) -> dict[str, Any]:
        """Values that replace the server-environment ones when the workspace Settings were used."""
        out: dict[str, Any] = {}
        for spec in SPECS:  # every setting that maps onto a server setting of the same name
            if spec.scope == WORKSPACE and spec.config and self.db.get_setting(WORKSPACE, spec.key) is not None:
                value = self._parse(spec, self._saved(WORKSPACE, spec.key))
                out[spec.key] = value
        if out.get("reranker", self.env.reranker) == "cohere":  # not offered in the web app
            out["reranker"] = "lexical"
        # the web app reads documents with LlamaParse only (Docling and Azure are command-line options)
        out.update(parser_default="llamaparse", parser_hard="", parser_fallback=[], parser_by_ext={}, parser_force={},
                   parser_hard_if_scanned=False)
        if (raw := self.db.get_setting(WORKSPACE, "code_roots")) is not None:
            out["code_roots"] = [Path(p) for p in json.loads(raw["value"])]
        access = self._saved(WORKSPACE, "code_access")
        if access:
            out["code_acl_groups"] = ["*"] if access == "everyone" else ["admin"]
        elif not self.env.code_acl_groups:
            out["code_acl_groups"] = ["admin"]  # nothing chosen anywhere: admins may use the folders they add
        return out

    def connection(self, user: User) -> tuple[str, str, str]:
        """(provider, key, server url) as saved, for listing models without sending the key back to the browser."""
        return (self._saved(user.id, "model_provider") or "anthropic", self._saved(user.id, "api_key"),
                self._saved(user.id, "base_url"))

    # ---------------------------------------------------------------------- the person's service keys
    def service_credentials(self, user_id: str) -> dict[str, str]:
        """The Voyage / LlamaParse credentials THIS person saved (used only for their own calls)."""
        return {k: v for k in credentials.NAMES if (v := self._saved(user_id, k))}

    def services_needed(self) -> dict[str, str]:
        """Which service keys this workspace's rules call for, and why."""
        p, out = self.policy, {}
        if p.embedder == "voyage":
            out["voyage_api_key"] = "embeds your files and questions"
        if p.reranker == "voyage":
            out.setdefault("voyage_api_key", "reranks search results")
        out["llamaparse_api_key"] = "reads your PDF, Word, PowerPoint and HTML files"
        return out

    def missing_keys(self, user: User, blocking_only: bool = False, filename: str = "") -> list[dict[str, str]]:
        """Keys the workspace needs that this person has not added. `blocking_only`: only those without which this
        file cannot be read and embedded at all (checked before accepting an upload of `filename`)."""
        p = self.policy
        blocking = set()
        if p.embedder == "voyage":
            blocking.add("voyage_api_key")
        name = Path(filename or "x.pdf")
        if classify(name)[0] == "doc" and not PlainTextParser().supports(name):
            blocking.add("llamaparse_api_key")  # PDF, Word, PowerPoint, HTML: markdown and text need no key
        out = []
        for key, why in self.services_needed().items():
            if (not blocking_only or key in blocking) and not self._saved(user.id, key):
                out.append({"key": key, "label": BY_KEY[("user", key)].label, "why": why})
        return out

    def migrate_legacy(self) -> list[str]:
        """Older versions kept one shared model key and service keys for the whole workspace. Nothing is shared any
        more: move them to the first admin's own settings (the person who entered them), then delete the shared copy."""
        admin = next((u for u in self.db.users() if u.is_admin), None)
        moved: list[str] = []
        rename = {"shared_api_key": "api_key", "shared_provider": "model_provider", "shared_model": "model_name",
                  "shared_base_url": "base_url"}
        for key in ("voyage_api_key", "llamaparse_api_key", *rename):
            row = self.db.get_setting(WORKSPACE, key)
            if row is None:
                continue
            target = rename.get(key, key)
            if admin is not None and self.db.get_setting(admin.id, target) is None:
                self.db.put_setting(admin.id, target, row["value"], bool(row["secret"]), admin.id)
                moved.append(target)
            self.db.delete_setting(WORKSPACE, key)
        self.db.delete_setting(WORKSPACE, "shared_enabled")
        return moved
