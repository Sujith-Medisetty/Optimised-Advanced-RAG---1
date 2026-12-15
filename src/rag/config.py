"""Configuration loaded from environment / .env. Secrets live only in .env."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


def _split_csv_str(v: str) -> list[str]:
    return [p.strip() for p in v.split(",") if p.strip()]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- sources / storage -------------------------------------------------------------------
    source_paths: Annotated[list[Path], NoDecode] = []
    data_dir: Path = Path("./data")
    ragignore_path: Path | None = None

    database_url: str = Field(default="postgresql://rag:rag@localhost:5432/rag", repr=False)
    qdrant_url: str = "http://127.0.0.1:6333"  # the Qdrant server (there is no embedded mode)

    # --- chunking ---------------------------------------------------------------------------
    chunk_target_tokens: int = 500
    chunk_max_tokens: int = 800
    chunk_min_tokens: int = 120
    chunk_overlap_ratio: float = 0.12  # only used when a single oversized paragraph must be split
    chunk_merge_tail: bool = True
    chunker_version: str = "1"  # bump to force a deliberate re-index after changing chunking rules

    # --- normalization (turning parser output into canonical Markdown) -----------------------
    normalize_dehyphenate: bool = True
    normalize_join_wrapped_lines: bool = True
    normalize_drop_html_comments: bool = True
    normalize_strip_repeated_lines: bool = True  # running headers/footers and page numbers
    normalize_repeat_min_count: int = 8
    normalize_merge_across_breaks: bool = True

    # --- diff / safety valve -----------------------------------------------------------------
    diff_max_changed_ratio: float = 1.0  # below 1.0: rebuild a document when more than this share changed
    diff_max_edit_distance: int = 3000

    embed_price_per_mtok: float = 0.12

    # --- embeddings --------------------------------------------------------------------------
    # "hashing" = offline lexical stand-in (no network); "voyage" = Voyage AI.
    embedder: str = "hashing"
    hashing_dimension: int = 512
    voyage_api_key: str = Field(default="", repr=False)
    voyage_embed_model: str = ""
    voyage_output_dimension: int | None = None
    voyage_base_url: str = "https://api.voyageai.com/v1"
    voyage_batch_size: int = 32  # passages per embedding request and per saved round (up to 128)

    # --- reranking ---------------------------------------------------------------------------
    # "lexical" = offline stand-in; "voyage" | "cohere" = managed cross-encoders; "none" = skip reranking.
    reranker: str = "lexical"
    voyage_rerank_model: str = ""
    voyage_rerank_price_per_mtok: float | None = None  # USD per million tokens: only used to show cost in evaluations
    voyage_embed_price_per_mtok: float | None = None
    cohere_api_key: str = Field(default="", repr=False)
    cohere_rerank_model: str = ""

    # --- vector index ------------------------------------------------------------------------
    # "qdrant" talks to the server at QDRANT_URL. "memory" keeps everything in RAM (tests / experiments).
    index_backend: str = "qdrant"
    qdrant_api_key: str = Field(default="", repr=False)
    # Development convenience: when QDRANT_URL is a local address and nothing answers there, the app starts this
    # Qdrant binary (with this config) at launch, and stops it again on exit if it started it. Leave unset in
    # production (a managed service or container), where nothing is ever started from the app.
    qdrant_bin: Path | None = None
    qdrant_config: Path | None = None
    qdrant_collection: str = "chunks"
    store_path: Path | None = None  # manifest + embedding cache; default: <DATA_DIR>/store.sqlite

    # --- search ------------------------------------------------------------------------------
    sparse_avg_len: float = 110.0  # average keyword tokens per chunk (BM25); `rag status` shows yours
    search_candidates: int = 60
    search_fuse_k: int = 60
    # 2.0 since 2026-12-09 (docs/EXPERIMENT-LOG.md): at 1.0, everyday-worded questions lost passages the meaning search
    # ranked first, pushed below the rerank pool by unrelated keyword matches; 2.0 kept them at the same cost
    search_dense_weight: float = 2.0
    search_sparse_weight: float = 1.0
    search_rerank_candidates: int = 40
    search_top_k: int = 8  # the most passages per search (see SearchConfig for the adaptive cut below it)
    search_keep_percent: int = 60  # keep passages scoring at least this % of the best; 0 = always search_top_k
    search_min_results: int = 3
    search_expand: int = 1
    search_group_duplicates: bool = True
    # Abstain when the best rerank score is below this. Scores are model-specific: tune on the golden set.
    search_min_rerank_score: float | None = None

    # --- indexing behaviour ------------------------------------------------------------------
    index_workers: int = 1  # parallel preparation (hash/parse/chunk); writes stay serialized
    embed_max_rpm: int = 0  # cap on embedding API requests per minute (0 = unlimited)
    secrets_action: str = "redact"  # redact | skip | off  (what to do when a credential is found)
    watch_interval_seconds: float = 30.0
    trace_path: Path | None = None  # append every search (query, results, latency) here as JSON lines
    # Who the agent tools act as. Deny by default: unset or "" = anonymous (public shared documents only);
    # "a,b" = member of groups a, b; tool_user = the caller's user id (sees their own private documents);
    # tool_trusted = true disables permission filtering (a local single-user setup only).
    tool_acl_groups: str | None = None
    tool_user: str | None = None
    tool_trusted: bool = False
    manifest_backend: str = "sqlite"  # sqlite | postgres (postgres uses DATABASE_URL)

    # --- LLM answers (the chat agent) -------------------------------------------------------
    llm_max_tokens: int = 4096  # hidden reasoning of some models counts toward this
    llm_max_tool_calls: int = 12  # the agent must answer after this many tool calls
    agent_skip_seen_passages: bool = False  # later searches do not resend passages the model already read
    agent_first_search: bool = False  # the system makes the first search itself instead of waiting for the model to ask
    agent_check_citations: bool = False  # one more model call per answer leaves out citations that back nothing
    mask_personal_ids: bool = True  # card, national ID and bank numbers reach the model as •••• 1234
    llm_price_in_per_mtok: float | None = None  # USD per million input tokens (cost shown only if both are set)
    llm_price_out_per_mtok: float | None = None
    # --- web app / API ------------------------------------------------------------------------
    settings_key: str = Field(default="", repr=False)  # seals keys saved in the UI; empty = generated in data_dir
    session_secret: str = Field(default="", repr=False)  # empty = generated once and kept in data_dir
    session_hours: int = 12
    upload_max_mb: int = 200
    cookie_secure: bool = False  # set true behind HTTPS

    # --- per-document metadata rules ---------------------------------------------------------
    # JSON: path glob -> metadata. First match wins. e.g.
    #   {"*/api-guide-v1.md": {"doc_version": "v1", "product": "orderflow"}, "*/hr/*": {"acl_groups": "hr,admin"}}
    doc_meta_rules: dict[str, dict[str, str]] = {}

    # --- parsing: routing --------------------------------------------------------------------
    # Which parser handles a file by default: "llamaparse" (paid per page) or "azure". Text files are read directly.
    parser_default: str = "llamaparse"
    # Parser used for "hard" documents (e.g. scanned PDFs). Empty = none; "azure" or "llamaparse".
    parser_hard: str = ""
    # Tried in order if the chosen parser fails. e.g. PARSER_FALLBACK=azure
    parser_fallback: Annotated[list[str], NoDecode] = []
    # Force a parser by file extension. JSON, e.g. {".docx": "azure", ".html": "llamaparse"}
    parser_by_ext: dict[str, str] = {}
    # Force a parser by path glob. JSON, e.g. {"*/finance/*": "azure"}
    parser_force: dict[str, str] = {}
    # Send PDFs that have no text layer to PARSER_HARD (if set).
    parser_hard_if_scanned: bool = True
    # Cost guard: documents with more pages than this are NOT sent to a managed parser. 0 = no limit.
    parser_managed_max_pages: int = 0
    # USD per page charged by the paid parser (LlamaParse at its mode, or Azure). Only used to show each upload's cost.
    parser_price_per_page: float | None = None

    # --- parsing: shared behaviour -----------------------------------------------------------
    parser_timeout_seconds: float = 900.0
    parser_poll_interval_seconds: float = 3.0
    parser_max_retries: int = 3

    # --- parsing: Azure Document Intelligence (managed) --------------------------------------
    azure_docintel_endpoint: str = ""
    azure_docintel_key: str = Field(default="", repr=False)
    azure_docintel_model: str = "prebuilt-layout"
    azure_docintel_api_version: str = "2024-11-30"
    azure_docintel_query_params: dict[str, str] = {}  # extra query params, e.g. {"features": "..."}

    # --- parsing: LlamaParse (managed) -------------------------------------------------------
    llamaparse_api_key: str = Field(default="", repr=False)
    llamaparse_base_url: str = "https://api.cloud.llamaindex.ai"
    # fast | cost_effective | agentic | agentic_plus (more capable = more credits per page)
    llamaparse_tier: str = "cost_effective"
    llamaparse_version: str = "latest"
    llamaparse_options: dict[str, str] = {}  # form fields passed on upload, e.g. the parse mode

    @model_validator(mode="before")
    @classmethod
    def _blank_means_default(cls, data: object) -> object:
        """`NAME=` in .env means "not set". The exception is TOOL_ACL_GROUPS, where empty means anonymous:
        treating it as unset would silently remove all permission filtering."""
        if not isinstance(data, dict):
            return data
        return {k: v for k, v in data.items() if v != "" or k.lower() == "tool_acl_groups"}

    @field_validator("source_paths", mode="before")
    @classmethod
    def _split_paths(cls, v: object) -> object:
        if isinstance(v, str):
            return [Path(p).expanduser() for p in _split_csv_str(v)]
        return v

    @field_validator("parser_fallback", mode="before")
    @classmethod
    def _split_fallback(cls, v: object) -> object:
        return _split_csv_str(v) if isinstance(v, str) else v

def store_file(s: Settings) -> Path:
    """The manifest and embedding cache: STORE_PATH, else <DATA_DIR>/store.sqlite."""
    return s.store_path or s.data_dir / "store.sqlite"


def parse_cache_dir(s: Settings) -> Path:
    """Parsed Markdown per file (a re-read or a retry skips the paid parser)."""
    return s.data_dir / "parse_cache"


def load_settings() -> Settings:
    return Settings()
