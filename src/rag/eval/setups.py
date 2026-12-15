"""What a run may change about the assistant, for that run only: a short, fixed list with bounds, so a typo cannot
send a key somewhere or ask for something unreasonable. Used by the Evals page's run form and the command line.

Two kinds: `workspace` options exist as workspace settings too (so a good result can be made the default), while the
others belong to a person or to the code (the answering model, the prompt version) and are only ever recommended."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rag.api.prompts import PROMPTS


@dataclass(frozen=True)
class Option:
    key: str
    label: str
    kind: str  # int | float | bool | choice | text
    help: str = ""
    lo: float | None = None
    hi: float | None = None
    choices: tuple[str, ...] = ()
    workspace: bool = False  # also a workspace setting: can be made the default
    nullable: bool = False


OPTIONS: tuple[Option, ...] = (
    Option("search_top_k", "Most passages per search", "int", "The most passages each search returns.", 1, 50,
           workspace=True),
    Option("search_keep_percent", "Keep passages scoring at least this % of the best", "int",
           "0 = always give the most.", 0, 100, workspace=True),
    Option("search_min_results", "Fewest passages per search", "int", "", 1, 20, workspace=True),
    Option("search_candidates", "Candidates fetched per question", "int", "Fetched before fusing and reranking.", 10,
           500, workspace=True),
    Option("search_rerank_candidates", "Candidates that get reranked", "int",
           "Each one is sent to Voyage's reranker: fewer = cheaper and faster.", 5, 300, workspace=True),
    Option("search_expand", "Neighbouring passages to include", "int", "", 0, 5, workspace=True),
    Option("search_dense_weight", "Weight of meaning-based matching", "float", "", 0, 10, workspace=True),
    Option("search_sparse_weight", "Weight of exact-word matching", "float", "", 0, 10, workspace=True),
    Option("search_group_duplicates", "Merge duplicate passages", "bool", "", workspace=True),
    Option("search_min_rerank_score", "Say not found below this score", "float", "Empty = never refuse.", -100, 100,
           workspace=True, nullable=True),
    Option("reranker", "Reranker", "choice", "Re-orders the best matches before the assistant reads them.",
           choices=("voyage", "lexical", "none"), workspace=True),
    Option("agent_skip_seen_passages", "Do not resend passages already read", "bool",
           "Saves input tokens inside one answer.", workspace=True),
    Option("agent_first_search", "Search for the first question automatically", "bool",
           "The system makes the first search itself: one model round trip less.", workspace=True),
    Option("agent_check_citations", "Check citations before showing an answer", "bool",
           "One more model call per answer leaves out citations that back nothing.", workspace=True),
    Option("model_name", "Answering model", "text", "A model name from the same provider and key as your own setup."),
    Option("max_tool_calls", "Most lookups per question", "int", "", 1, 30),
    Option("answer_style", "Answer style", "choice", "", choices=("concise", "balanced", "detailed")),
    Option("thinking_effort", "Thinking effort", "choice", "How long the model thinks: lower is faster and cheaper.",
           choices=("default", "low", "medium", "high", "xhigh", "max")),
    Option("max_output_tokens", "Longest answer (tokens)", "int", "", 256, 32000),
    Option("context_budget", "Shorten the chat after (tokens)", "int", "", 4000, 200000),
    Option("prompt_version", "Instructions version", "choice", "Which version of the assistant's instructions.",
           choices=tuple(PROMPTS["answer"])),
)
BY_KEY = {o.key: o for o in OPTIONS}
SETUP_FIELDS = {"model_name": "model", "max_tool_calls": "max_tool_calls", "answer_style": "answer_style",
                "thinking_effort": "thinking_effort", "max_output_tokens": "max_output_tokens",
                "context_budget": "context_budget"}


class OverrideError(ValueError):
    """An override that is unknown or out of bounds; the message says which."""


def validate(raw: dict[str, Any]) -> dict[str, Any]:
    """The overrides as clean values, or OverrideError. Unknown keys are refused, never ignored."""
    out: dict[str, Any] = {}
    for key, value in raw.items():
        opt = BY_KEY.get(key)
        if opt is None:
            raise OverrideError(f"“{key}” is not something a run can change.")
        if value is None or value == "":
            if opt.nullable:
                out[key] = None
            continue  # an empty field means "leave it as it is"
        try:
            if opt.kind == "bool":
                if not isinstance(value, bool):
                    raise ValueError
                out[key] = value
            elif opt.kind in ("int", "float"):
                if isinstance(value, bool):
                    raise ValueError
                num = float(value)
                if opt.kind == "int" and not num.is_integer():  # 2.5 passages is a typo: say so, never cut it to 2
                    raise OverrideError(f"{opt.label}: give a whole number.")
                if (opt.lo is not None and num < opt.lo) or (opt.hi is not None and num > opt.hi):
                    raise OverrideError(f"{opt.label}: choose a value from {opt.lo:g} to {opt.hi:g}.")
                out[key] = int(num) if opt.kind == "int" else num
            elif opt.kind == "choice":
                if value not in opt.choices:
                    raise OverrideError(f"{opt.label}: choose one of {', '.join(opt.choices)}.")
                out[key] = value
            else:
                text = str(value).strip()
                if len(text) > 120 or any(ch in text for ch in "\n\r\0"):
                    raise ValueError
                out[key] = text
        except OverrideError:
            raise  # it already says what to choose
        except (TypeError, ValueError):
            raise OverrideError(f"{opt.label}: that value is not valid.") from None
    return out


def split(overrides: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], str]:
    """(settings updates, answering-setup updates, prompt version) from validated overrides."""
    settings = {k: v for k, v in overrides.items() if BY_KEY[k].workspace}
    setup = {SETUP_FIELDS[k]: v for k, v in overrides.items() if k in SETUP_FIELDS}
    return settings, setup, str(overrides.get("prompt_version", ""))


def fields() -> list[dict[str, Any]]:
    return [{"key": o.key, "label": o.label, "kind": o.kind, "help": o.help, "lo": o.lo, "hi": o.hi,
             "choices": list(o.choices), "workspace": o.workspace, "nullable": o.nullable} for o in OPTIONS]
