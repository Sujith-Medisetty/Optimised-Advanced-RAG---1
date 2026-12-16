"""Settings kept in the database: what each person brings (their model, key, preferences) and what an admin sets for
the whole workspace (rules only: embedding model, parsers, search tuning, who may sign up, members' limits).

Nobody shares credentials: every person, members and admins alike, brings their own model key and their own Voyage
and LlamaParse keys. The workspace only decides WHICH services are used, never pays for them.

The server's environment file keeps only infrastructure (where the data and the index live, session secrets). Anything
a person or admin should be able to change in the UI lives here, so nobody edits files or restarts a server to
change a key. Secrets are encrypted at rest (see vault.py), are never sent to the browser, and are only revealed when
their owner clicks the eye icon (`reveal`).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from rag import credentials
from rag.api.db import AppDB, User
from rag.api.tracing import TraceSettings
from rag.api.vault import SecretBox, VaultError, mask
from rag.config import Settings
from rag.discovery.classify import classify
from rag.parsing.plain import PlainTextParser

PROVIDERS = ["anthropic", "openai", "google", "openai_compatible"]
DEFAULT_MODELS = {"anthropic": "claude-sonnet-5-5"}  # nothing is guessed for other providers: pick from the list
STYLES = ["balanced", "detailed"]  # "concise" was the instructions' own style: no different from balanced
LEVELS = ("low", "medium", "high", "xhigh", "max")  # how hard the model thinks (MiniMax `reasoning_effort`)
EFFORTS = ["default", *LEVELS]  # the judge's choices: a judge always thinks
# the answering model may also think not at all: MiniMax takes "none" for DeepSeek-Flash and MiniMax-M3, and refuses it
# for MiniMax-M4 and M3.1-Flash, which always think (platform.minimax.io docs, 2026-12-15)
ANSWER_EFFORTS = ["default", "none", *LEVELS]
WORKSPACE = "workspace"


@dataclass(frozen=True)
class Spec:
    key: str
    scope: str  # "user" | "workspace"
    kind: str  # text | secret | number | choice | bool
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
    Spec("model_name", "user", "text", "Model",
         "Pick from the models your key can use (listed once the key is saved), or type an id that is not listed.",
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
         tuple(STYLES), "balanced", labels=(("balanced", "Short and direct (default)"),
                                            ("detailed", "Detailed: the reasoning and supporting details"))),
    Spec("thinking_effort", "user", "choice", "Thinking effort",
         "How long the model thinks before answering. Lower is faster and uses fewer tokens; higher is more careful. "
         "Used with MiniMax models (MiniMax-M3 ignores the levels); other providers are not sent it. Off works only "
         "with DeepSeek-Flash and MiniMax-M3: MiniMax-M4 and M3.1-Flash always think.", "Preferences",
         tuple(ANSWER_EFFORTS), "default", labels=(("default", "The model's own default"),
                                                   ("none", "Off: no thinking (DeepSeek-Flash, MiniMax-M3)"),
                                                   ("low", "Low: fastest that still thinks"),
                                            ("medium", "Medium"), ("high", "High"), ("xhigh", "Extra high"),
                                            ("max", "Max: slowest, most thorough"))),
    Spec("max_tool_calls", "user", "number", "Most lookups per question",
         "After this many searches or reads the assistant must answer.", "Preferences", default=12, lo=1, hi=30,
         integer=True),
    Spec("max_output_tokens", "user", "number", "Longest answer (tokens)",
         "Includes the hidden thinking some models do, so keep it generous.", "Preferences", default=4096, lo=256,
         hi=32000, integer=True),
    Spec("context_budget", "user", "number", "Shorten the chat after (tokens)",
         "When a conversation grows past this, older messages are summarised so it stays fast and cheap.",
         "Preferences", default=24000, lo=4000, hi=200000, integer=True),
    Spec("price_in", "user", "number", "Price per million input tokens (USD)",
         "Optional. With both prices set, each answer shows its estimated cost.", "Cost display", lo=0, hi=10000),
    Spec("price_out", "user", "number", "Price per million output tokens (USD)",
         "Your model's price for what it writes (the answer and any thinking). Check your provider's pricing page.",
         "Cost display", lo=0, hi=10000),
    Spec("cost_alert_usd", "user", "number", "Flag an answer that costs more than (USD)",
         "Optional. Needs the prices above. An answer over this shows a warning under it, and the server log records "
         "it, so an unusually expensive answer (a long file read in full, a search loop) stands out.", "Cost display",
         lo=0.0001, hi=100),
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
    # ---- personal: keys for the services this workspace uses (used only for your own files and questions)
    Spec("voyage_api_key", "user", "secret", "Voyage API key",
         "Embeds your files and questions, and reranks results, when the workspace uses Voyage.", "Your service keys"),
    Spec("llamaparse_api_key", "user", "secret", "LlamaParse API key",
         "Reads your PDF, Word, PowerPoint and HTML files. Cost is charged to your LlamaParse account.",
         "Your service keys"),
    # ---- workspace: embeddings
    Spec("embedder", "workspace", "choice", "Embedding model provider",
         "Turns text into vectors for search. Voyage is far better than the offline stand-in. Changing this (or the "
         "model or size) re-embeds every file; the old index is deleted.", "Embeddings", ("hashing", "voyage"),
         "hashing", labels=(("hashing", "Offline stand-in (no key, lower quality)"), ("voyage", "Voyage AI")),
         reindex=True, config=True),
    Spec("voyage_embed_model", "workspace", "text", "Voyage embedding model",
         "For example voyage-3.5 or voyage-3-large.", "Embeddings", reindex=True, config=True),
    Spec("voyage_output_dimension", "workspace", "number", "Vector size (Voyage)",
         "Optional. Smaller vectors are cheaper to store and search; empty = the model's default.", "Embeddings",
         lo=64, hi=4096, integer=True, reindex=True, config=True),
    Spec("hashing_dimension", "workspace", "number", "Vector size (offline stand-in)",
         "Only used when the provider above is the offline stand-in (for tests without a key).", "Embeddings", lo=64,
         hi=4096, integer=True, reindex=True, config=True),
    Spec("voyage_batch_size", "workspace", "number", "Passages per embedding request",
         "How many passages go to Voyage in one request while a file is added (up to 128); the vectors are saved "
         "after each request, so a failure loses little. Lower it if your plan's limits refuse large requests.",
         "Embeddings", lo=1, hi=128, integer=True, config=True),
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
         "Optional. Voyage's price for reranking. With it and the embedding price set, each answer's cost includes "
         "Voyage.", "Prices", lo=0, hi=10000, config=True),
    Spec("voyage_embed_price_per_mtok", "workspace", "number", "Embedding price per million tokens (USD)",
         "Optional. Voyage's price for embeddings: used for each answer's question and for each file added (shown "
         "on the Pipeline page).", "Prices", lo=0, hi=10000, config=True),
    # ---- workspace: parsing
    Spec("llamaparse_tier", "workspace", "choice", "LlamaParse mode",
         "How hard LlamaParse works on each page. More capable modes cost more credits per page, charged to whoever "
         "adds the file, on their own LlamaParse key (check LlamaIndex's pricing page). Applies to files added from "
         "now on.", "Reading files", ("fast", "cost_effective", "agentic", "agentic_plus"), "cost_effective",
         labels=(("fast", "Fast: no AI, for plain text documents"),
                 ("cost_effective", "Cost effective: balanced, good for most documents"),
                 ("agentic", "Agentic: complex layouts, tables and charts"),
                 ("agentic_plus", "Agentic Plus: most accurate, most expensive")), config=True),
    Spec("parser_managed_max_pages", "workspace", "number", "Largest PDF sent to LlamaParse (pages)",
         "A cost guard: a PDF with more pages is refused with a clear message instead of being sent. 0 = no limit.",
         "Reading files", lo=0, hi=100000, integer=True, config=True),
    Spec("parser_price_per_page", "workspace", "number", "LlamaParse price per page (USD)",
         "Optional. What one page costs at the LlamaParse mode you chose. Each file added then shows its reading cost "
         "on the Pipeline page; text files, spreadsheets and re-reads of an unchanged file cost nothing.", "Prices",
         lo=0, hi=100, config=True),
    # ---- workspace: search tuning
    Spec("search_top_k", "workspace", "number", "Most passages per search",
         "The most passages, after reranking, that one search hands to the assistant. How many it gets up to this "
         "depends on how clearly they match (the next two settings). More gives it more to read, and costs more "
         "input tokens.", "Search tuning", lo=1, hi=50, integer=True, config=True),
    Spec("search_keep_percent", "workspace", "number", "Keep passages scoring at least this % of the best",
         "After reranking, a passage is given only if its score is at least this share of the best one: one clear "
         "match gives few passages, many close matches give more. 60 tested best on 156 searches; 0 = always give "
         "the most.", "Search tuning", lo=0, hi=100, integer=True, config=True),
    Spec("search_min_results", "workspace", "number", "Fewest passages per search",
         "Given even when the best match stands far above the rest, so the assistant always has some context.",
         "Search tuning", lo=1, hi=20, integer=True, config=True),
    Spec("search_candidates", "workspace", "number", "Candidates fetched per question",
         "How many passages meaning search and keyword search each bring back before they are combined.",
         "Search tuning", lo=10, hi=500, integer=True, config=True),
    Spec("search_rerank_candidates", "workspace", "number", "Candidates that get reranked",
         "How many of the combined results the reranker re-orders. More finds more, and reranking costs more.",
         "Search tuning", lo=5, hi=300, integer=True, config=True),
    Spec("search_dense_weight", "workspace", "number", "Weight of meaning-based matching",
         "How much meaning search counts when the two lists are combined (2 by default: measured better on questions "
         "worded differently from the document).", "Search tuning", lo=0, hi=10, config=True),
    Spec("search_sparse_weight", "workspace", "number", "Weight of exact-word matching",
         "How much keyword search counts when the two lists are combined. It finds exact names, IDs and numbers.",
         "Search tuning", lo=0, hi=10, config=True),
    Spec("search_expand", "workspace", "number", "Neighbouring passages to include",
         "Adds the passages just before and after each result, so a fact split across two passages is not cut off.",
         "Search tuning", lo=0, hi=5, integer=True, config=True),
    Spec("search_group_duplicates", "workspace", "bool", "Merge duplicate passages",
         "The same text in several files is shown once, with the other files listed as also found in.",
         "Search tuning", default=True, config=True),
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
    Spec("agent_check_citations", "workspace", "bool", "Check citations before showing an answer",
         "One more call to the chat model checks each sentence against the passages it cites: a citation that does "
         "not back its sentence is taken out, and a citation at the end of a paragraph moves to the sentence it "
         "backs. No word changes. About 2,000 to 6,000 tokens and a few seconds per answer.", "Search tuning",
         default=False, config=True),
    # ---- workspace: indexing and safety
    Spec("secrets_action", "workspace", "choice", "When a file contains a password or key",
         "The assistant must never see credentials that were left in a document.", "Safety",
         ("redact", "skip", "off"), "redact",
         labels=(("redact", "Hide the secret and index the rest"), ("skip", "Do not index the file"),
                 ("off", "Do nothing")), config=True),
    Spec("mask_personal_ids", "workspace", "bool", "Hide card, ID and bank numbers from the assistant",
         "Card numbers, national ID and social security numbers, and IBAN or bank account numbers in search and "
         "table results reach the assistant as •••• and their last 4 characters, so no answer repeats them. Names, "
         "emails and phone numbers stay visible. The files still open in full for whoever may see them.", "Safety",
         default=True,
         config=True),
    Spec("chunk_target_tokens", "workspace", "number", "Passage size (tokens)",
         "Applies to files indexed from now on. Existing files then show in the Sources page’s “Read again” bar.",
         "Passages", lo=100, hi=2000, integer=True, config=True),
    Spec("chunk_max_tokens", "workspace", "number", "Largest passage (tokens)",
         "A long section is split so that no passage is bigger than this.", "Passages", lo=150, hi=4000, integer=True,
         config=True),
    Spec("chunk_min_tokens", "workspace", "number", "Smallest passage (tokens)",
         "A very short piece is joined to its neighbour instead of standing alone.", "Passages", lo=20, hi=1000,
         integer=True, config=True),
    Spec("signup_mode", "workspace", "choice", "Who can create an account",
         "Admins can always add people themselves from the People page.", "Accounts",
         ("closed", "approval", "open"), "closed",
         labels=(("closed", "Invite only (admins add people)"), ("approval", "Approval needed (you accept or reject)"),
                 ("open", "Open (anyone can sign up and use it)"))),
    Spec("member_storage_mb", "workspace", "number", "Storage for each member's own files (MB)",
         "Counts personal files only (chat attachments included); company files, which only admins add, have no "
         "limit. A file that does not fit what is left is refused with how much is left, and a replaced file's old "
         "size is given back. Lowering it keeps files already stored but stops new ones. 0 = no limit.", "Accounts",
         lo=0, hi=1000000, integer=True, default=500),
    Spec("member_questions_per_day", "workspace", "number", "Questions each member may ask a day",
         "Counted over the last 24 hours, per person; deleting a chat does not give its questions back. A question "
         "past it is refused with when the next one is allowed. Admins have no limit. 0 = no limit.", "Accounts",
         lo=0, hi=100000, integer=True, default=0),
    Spec("member_tokens_per_day", "workspace", "number", "Model tokens each member may use a day",
         "What the model reads and writes for the member's answers over the last 24 hours (a stopped answer counts "
         "what it used). Once reached, new questions wait until older ones are a day old. Admins have no limit. "
         "0 = no limit.", "Accounts", lo=0, hi=1000000000, integer=True, default=0),
    # ---- workspace: monitoring (Langfuse, to-do 23). One Langfuse project for the whole workspace; only chat answers
    # are traced (tracing.py), never test runs.
    Spec("langfuse_enabled", "workspace", "bool", "Trace chat answers in Langfuse",
         "Sends a timeline of every chat answer (steps, model calls, tokens, time) to your Langfuse project, with the "
         "person as their account id and the chat as the session. Off by default. Use Langfuse's hosted service only "
         "for documents that may leave this server; host Langfuse yourself before private documents are traced.",
         "Monitoring (Langfuse)", default=False),
    Spec("langfuse_base_url", "workspace", "text", "Langfuse address",
         "From your Langfuse project's API keys page, for example https://us.cloud.langfuse.com (US) or "
         "https://cloud.langfuse.com (EU), or your own server's address.", "Monitoring (Langfuse)"),
    Spec("langfuse_public_key", "workspace", "text", "Public key", "Starts with pk-lf-.", "Monitoring (Langfuse)"),
    Spec("langfuse_secret_key", "workspace", "secret", "Secret key", "Starts with sk-lf-. Stored encrypted.",
         "Monitoring (Langfuse)"),
    Spec("langfuse_send_text", "workspace", "bool", "Send the question, passages and answer",
         "Card, national ID and bank numbers and any secret are masked first, as they are for the assistant. Off: "
         "Langfuse gets only the steps, timings, tokens and models, no text.", "Monitoring (Langfuse)",
         default=True),
]
BY_KEY = {(s.scope, s.key): s for s in SPECS}
_URL_OK = {"http", "https"}


class SettingsError(Exception):
    """The change was refused; the message is meant for the person who made it."""


@dataclass
class ModelSetup:
    provider: str
    model: str
    api_key: str = field(repr=False)
    base_url: str
    compaction_model: str = ""
    max_tool_calls: int = 12
    max_output_tokens: int = 4096
    context_budget: int = 24000
    answer_style: str = "balanced"
    price_in: float | None = None
    price_out: float | None = None
    thinking_effort: str = "default"
    cost_alert_usd: float | None = None  # flag an answer whose known cost (model + search) is above this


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

    def workspace_value(self, key: str) -> Any:
        spec = BY_KEY[(WORKSPACE, key)]
        raw = self._saved(WORKSPACE, key)
        return self._parse(spec, raw) if raw else spec.default

    def _parse(self, spec: Spec, raw: str) -> Any:
        if spec.kind == "number":
            # a tiny value is stored in exponent form ("5e-05"), with no "." in it: still a decimal, not 0
            return float(raw) if ("." in raw or "e" in raw.lower()) and not spec.integer else int(float(raw))
        if spec.kind == "bool":
            return raw == "true"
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
        """The plaintext of ONE of the person's own secrets (the eye icon)."""
        spec = BY_KEY.get((scope, key))
        if spec is None or spec.kind != "secret":
            raise SettingsError("That is not a secret setting.")
        if spec.scope == WORKSPACE and not user.is_admin:
            raise SettingsError("Only admins can see workspace keys.")
        raw = self._raw(self._scope(spec, user), key)
        if raw is None:
            raise SettingsError("Nothing is saved here.")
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
            if not math.isfinite(num):  # "NaN" and "Infinity" parse as numbers and pass every range check
                raise SettingsError(f"{label} must be a number.")
            if (spec.lo is not None and num < spec.lo) or (spec.hi is not None and num > spec.hi):
                raise SettingsError(f"{label} must be between {spec.lo:g} and {spec.hi:g}.")
            if spec.integer and num != int(num):
                raise SettingsError(f"{label} must be a whole number.")
            return str(int(num)) if num == int(num) else str(num)
        text = str(value).strip()
        if len(text) > 600 or re.search(r"[\r\n\0]", text):
            raise SettingsError(f"{label}: that value is not valid.")
        prefix = {"langfuse_public_key": "pk-lf-", "langfuse_secret_key": "sk-lf-"}.get(spec.key)
        if prefix and text and not text.startswith(prefix):
            raise SettingsError(f"{label}: a Langfuse {label.lower()} starts with {prefix}.")
        if spec.key.endswith("base_url"):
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
            "max_tool_calls": int(float(self._saved(user.id, "max_tool_calls") or self.env.llm_max_tool_calls)),
            "max_output_tokens": int(float(self._saved(user.id, "max_output_tokens") or self.env.llm_max_tokens)),
            "context_budget": int(float(self._saved(user.id, "context_budget") or 24000)),
            "answer_style": self._saved(user.id, "answer_style") or "balanced",
            "thinking_effort": self._saved(user.id, "thinking_effort") or "default",
        }
        for k in ("price_in", "price_out"):
            raw = self._saved(user.id, k)
            prefs[k] = float(raw) if raw else self._env_default(k)
        alert = self._saved(user.id, "cost_alert_usd")
        prefs["cost_alert_usd"] = float(alert) if alert else None
        own_key = self._saved(user.id, "api_key")
        if own_key:
            provider = self._saved(user.id, "model_provider") or "anthropic"
            model = self._saved(user.id, "model_name") or DEFAULT_MODELS.get(provider, "")
            if not model or (provider == "openai_compatible" and not self._saved(user.id, "base_url")):
                return None  # (no server URL would send the key to OpenAI)
            return ModelSetup(provider, model, own_key, self._saved(user.id, "base_url"), **prefs)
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
        return ModelSetup(provider, model, key, base)

    def judge_connection(self, user: User) -> tuple[str, str, str]:
        """(provider, key, server url) the judge uses, for listing its models: its own when an admin saved a judge
        key, otherwise the answering model's (the judge then runs on it)."""
        key = self._saved(user.id, "judge_api_key")
        if not key:
            return self.connection(user)
        return (self._saved(user.id, "judge_provider") or "anthropic", key, self._saved(user.id, "judge_base_url"))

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
        # the web app reads documents with LlamaParse only (Azure is a command-line option)
        out.update(parser_default="llamaparse", parser_hard="", parser_fallback=[], parser_by_ext={}, parser_force={},
                   parser_hard_if_scanned=False)
        return out

    def trace_settings(self) -> TraceSettings:
        """The Langfuse connection as saved (tracing.py); not ready unless it is on and complete."""
        return TraceSettings(enabled=bool(self.workspace_value("langfuse_enabled")),
                             base_url=self._saved(WORKSPACE, "langfuse_base_url"),
                             public_key=self._saved(WORKSPACE, "langfuse_public_key"),
                             secret_key=self._saved(WORKSPACE, "langfuse_secret_key"),
                             send_text=bool(self.workspace_value("langfuse_send_text")))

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
