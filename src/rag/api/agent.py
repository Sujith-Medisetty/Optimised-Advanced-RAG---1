"""The chat agent, built on LangChain (chat models, messages, tools) and LangGraph (the loop).

The graph has four nodes:

    compact  ->  (seed ->)  model  <->  tools  ->  (end)

* `compact` folds the older part of a long conversation into a short running summary (made by a smaller model if the
  person chose one), so context stays small and cheap however long the chat gets.
* `seed` (when the first-search setting is on) makes the first search itself, saving the model one round trip.
* `model` streams the answer token by token. It may ask for tools (search, read, query tables, find or replace files).
* `tools` runs each requested tool AS THE CALLER (permissions apply exactly as everywhere else); results come back
  numbered ("ref"), and the model answers with [n] markers that the UI turns into source cards.

The loop is bounded: after `max_tool_calls` the model is told to answer with what it has. Which model runs (provider,
key, model id) is each person's own choice; without any model chat says so plainly instead of guessing.
"""

from __future__ import annotations

import contextvars
import hashlib
import inspect
import json
import logging
import re
import time
import types
import typing
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Annotated, Any, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from rag import credentials
from rag.api.evidence import attach as attach_evidence
from rag.api.filetools import FileTools
from rag.api.models import ROOM_TO_THINK, LLMError, build_chat_model, can_skip_thinking, endpoint_host, explain_error
from rag.api.prompts import system_prompt
from rag.api.sentences import _CITE
from rag.api.sentences import CITE_RUN as _CITE_RUN
from rag.api.sentences import SPACED_RUN as _SPACED_RUN
from rag.api.sentences import place as place_citations
from rag.api.sentences import prose_parts as _prose_parts
from rag.api.settings import ModelSetup
from rag.api.tracing import TraceRun
from rag.security import personal
from rag.thinking import shown_so_far, strip_thinking
from rag.tools import LOOKUP_KEYS, READ_TOOLS, Tools, masked_note, relativize, with_root

log = logging.getLogger(__name__)

TOOL_NAMES = list(READ_TOOLS)
FILE_TOOLS = ["find_uploaded_files", "replace_uploaded_file"]
MAX_PARALLEL_LOOKUPS = 4  # lookups of one step run at once, at most this many (provider rate limits)
# what the next lookup is addressed by: masked, a file called "Account 2024-2025.xlsx" could not be opened again
BULKY_KEYS = ("text", "rows", "results", "chunks", "sample")  # the long part of a tool result
MAX_TOOL_RESULT_CHARS = 14_000
MAX_TURN_TOOL_CHARS = 120_000  # all tool output one answer may add to the model's input (about 30,000 tokens)
SNIPPET_CHARS = 320
CITATION_CHECK_SECONDS = 60  # a citation check still running after this keeps every citation (the answer is not held)

KEEP_RECENT = 4  # messages kept word for word when a long chat is summarised
LIMIT_NUDGE = ("You have used all the lookups you are allowed for this question. Do not call any more tools: answer "
               "now with what you already have, and say plainly what you could not find.")
LIMIT_REACHED = "Not run: the limit of lookups for this question was reached."  # LIMIT_NUDGE follows: answer now
BUDGET_SPENT = "Not run: the results of earlier lookups already fill the space allowed for this question."
ANSWER_NUDGE = ("Answer the question now in plain text, from the conversation and the lookup results above. Do not "
                "ask for tools. If they do not hold the answer, say so plainly.")
EMPTY_ANSWER = "The model gave no answer. Try again, or ask the question in other words."
STYLE_NOTES = {"detailed": "\n\nAnswer style: the person asked for detail. Instead of keeping it short, explain the "
                           "reasoning and give the supporting details from the documents."}  # balanced: none
SUMMARY_PROMPT = ("Summarise this conversation so far for the assistant's own later use. Keep every fact, file name, "
                  "file id, number, decision and open question that a follow-up could depend on. Under 250 words. "
                  "Say that figures and claims come from earlier answers and may be out of date if a file has "
                  "changed since. Write only the summary.")

TITLE_PROMPT = ("Write a short title for this conversation, 3 to 6 words, in the language the person wrote in. "
                "Name the "
                "topic, not the act of asking (not \"Question about...\"). Reply with the title only: no quotes, no "
                "full stop.")

NO_MODEL_REPLY = (
    "No language model is connected, so I can't work out what you're asking. Open Settings, add your API key and "
    "choose a model, then ask again. Meanwhile the Sources page can search inside your files."
)


# ------------------------------------------------------------------------------------ tool schemas
def _json_type(tp: Any) -> dict[str, Any]:
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        return _json_type(args[0]) if args else {"type": "string"}
    if origin is list:
        (inner,) = typing.get_args(tp) or (str,)
        return {"type": "array", "items": _json_type(inner)}
    return {"type": {int: "integer", float: "number", bool: "boolean"}.get(tp, "string")}


def tool_specs(names: list[str]) -> list[dict[str, Any]]:
    specs = []
    for name in names:
        fn = getattr(Tools, name, None) or getattr(FileTools, name)
        hints = typing.get_type_hints(fn)
        props: dict[str, Any] = {}
        required: list[str] = []
        for pname, param in inspect.signature(fn).parameters.items():
            if pname == "self" or param.kind is inspect.Parameter.KEYWORD_ONLY:  # keyword-only: the app's own callers
                continue
            props[pname] = _json_type(hints.get(pname, str))
            if param.default is inspect.Parameter.empty:
                required.append(pname)
        doc = " ".join((fn.__doc__ or "").split())
        specs.append({"name": name, "description": doc,
                      "input_schema": {"type": "object", "properties": props, "required": required}})
    return specs


# --------------------------------------------------------------------------------------- sources
@dataclass
class Refs:
    """Numbers every distinct source a tool result shows to the model, so the answer can cite [n]."""

    next_n: int = 1
    by_key: dict[tuple[Any, ...], int] = field(default_factory=dict)
    sources: dict[int, dict[str, Any]] = field(default_factory=dict)
    texts: dict[int, str] = field(default_factory=dict)  # the full text the model saw for each ref (never stored)
    shown: set[int] = field(default_factory=set)  # refs whose full text was really delivered to the model

    def ref(self, key: tuple[Any, ...], **info: Any) -> int:
        text = info.pop("text", None)
        if key not in self.by_key:
            self.by_key[key] = self.next_n
            self.sources[self.next_n] = {"n": self.next_n, **info}
            self.next_n += 1
        if isinstance(text, str):
            self.texts[self.by_key[key]] = text
        return self.by_key[key]



def renumber(text: str, known: dict[int, dict[str, Any]]) -> tuple[str, list[dict[str, Any]], dict[int, int]]:
    """Number the references the answer actually uses 1, 2, 3 in the order they first appear (the model's own numbers
    follow search order and have gaps), drop numbers that match no source, and merge accidental repeats like [2][2].
    Code in the answer (fenced, `inline`, or an index such as argv[1]) is left exactly as written."""
    parts = _prose_parts(text)
    order: list[int] = []
    for code, part in parts:
        for run in ([] if code else _CITE_RUN.finditer(part)):
            for m in _CITE.finditer(run.group(0)):
                n = int(m.group(1))
                if n in known and n not in order:
                    order.append(n)
    mapping = {old: new for new, old in enumerate(order, start=1)}

    def fix(run: re.Match[str]) -> str:
        space, refs = run.group(1), run.group(2)
        out = _CITE.sub(lambda m: f"[{mapping[int(m.group(1))]}]" if int(m.group(1)) in mapping else "", refs)
        # a run whose every number was dropped goes with the space before it ("fact [9]." -> "fact.")
        return space + re.sub(r"(\[\d+\])(?:\1)+", r"\1", out) if out else ""

    text = "".join(part if code else _SPACED_RUN.sub(fix, part) for code, part in parts)
    return text, [{**known[old], "n": new} for old, new in mapping.items()], mapping


def _snip(text: str | None) -> str:
    t = " ".join((text or "").split())
    return t if len(t) <= SNIPPET_CHARS else t[:SNIPPET_CHARS].rstrip() + "…"


def _table_text(result: dict[str, Any], sql: str) -> str:
    """What a table result says, as the SQL then a Markdown table: the text a citation's evidence quote is taken from
    (a quoted row then comes with its column names)."""
    cols = [str(c.get("name") if isinstance(c, dict) else c) for c in result.get("columns") or []]
    rows = result.get("rows")
    rows = rows if isinstance(rows, list) else result.get("sample")
    lines = [f"SQL: {sql}", ""] if sql else []
    if cols:
        lines += ["| " + " | ".join(cols) + " |", "|" + " --- |" * len(cols)]
    for row in (rows if isinstance(rows, list) else [])[:50]:
        cells = list(row) if isinstance(row, list | tuple) else [row]
        lines.append("| " + " | ".join(str(v) for v in cells) + " |")
    return "\n".join(lines)


def annotate(tool: str, result: dict[str, Any], refs: Refs, skip_seen: bool = False,
             args: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Add "ref" numbers to the citable items of a tool result and register them as sources. Mutates `result`.

    `skip_seen`: a search passage the model has already read in this answer is replaced by a short "already shown"
    note (its ref number only), and the result says how many passages were new. Later searches then cost fewer tokens,
    and "nothing new" tells the model it can stop searching. The passage text stays in `refs` for citation checks.
    A passage counts as read only if (1) its text was really delivered (see `mark_shown`: a result that was cut short
    delivers nothing) and (2) the text now is exactly the text then, so a passage that was re-indexed with new words
    during the answer is sent again in full.
    `args`: what the tool was asked (a table query's SQL and sheet tell two queries over one file apart)."""
    if "error" in result:
        return result
    if tool == "search_docs":
        items = result.get("results", [])
        for i, r in enumerate(items):
            c = r["citation"]
            prior = refs.by_key.get(("c", r["chunk_id"]))
            seen = prior is not None and prior in refs.shown and refs.texts.get(prior) == r["text"]
            r.pop("context_before", None)  # keeps the model's input small; get_chunk_context gives neighbours
            r.pop("context_after", None)
            r["ref"] = refs.ref(("c", r["chunk_id"]), kind="doc", path=c["source_path"], title=c["doc_title"],
                                section=c["section"], page_start=c["page_start"], page_end=c["page_end"],
                                start_line=c["start_line"], end_line=c["end_line"], snippet=_snip(r["text"]),
                                chunk_id=r["chunk_id"], text=r["text"])
            if skip_seen and seen:
                items[i] = {"ref": r["ref"], "already_shown": True}
        if skip_seen and items:
            fresh = sum(1 for r in items if not r.get("already_shown"))
            result["new_passages"] = fresh
            if not fresh:
                result["note"] = ("Nothing new: every passage here was already shown to you. Answer from what you "
                                  "have, unless one specific fact is still missing.")
    elif tool == "get_chunk_context":
        for c in result.get("chunks", []):
            c["ref"] = refs.ref(("c", c["chunk_id"]), kind="doc", path=result.get("source_path"),
                                title=None, section=c.get("section"), page_start=c.get("page_start"),
                                page_end=c.get("page_end"), snippet=_snip(c["text"]), chunk_id=c["chunk_id"],
                                text=c["text"])
    elif tool == "read_section":
        result["ref"] = refs.ref(("s", result["path"], result["section"]), kind="doc", path=result["path"],
                                 title=None, section=result["section"], page_start=result.get("page_start"),
                                 page_end=result.get("page_end"), start_line=result.get("start_line"),
                                 end_line=result.get("end_line"), snippet=_snip(result["text"]), text=result["text"])
    elif tool == "read_file_range":
        result["ref"] = refs.ref(("r", result["path"], result["start_line"], result["end_line"]), kind="doc",
                                 path=result["path"], title=None, section=None, start_line=result["start_line"],
                                 end_line=result["end_line"], snippet=_snip(result.get("text")),
                                 text=result.get("text"))
    elif tool in ("query_table", "query_tables", "describe_table"):
        label = "tables" if tool == "query_tables" else "path"
        rows = result.get("rows")  # a list of result rows for a query; describe_table's is the row COUNT (an int)
        shown = rows if isinstance(rows, list) and rows else result.get("sample")
        sql, sheet = str((args or {}).get("sql") or ""), (args or {}).get("sheet")
        paths = [str(p) for p in result.pop("source_paths", None) or []]  # query_tables: the real files, not shown
        names = ", ".join(str(v) for v in (result.get("tables") or {}).values())
        result["ref"] = refs.ref(("t", tool, json.dumps(result.get(label), sort_keys=True, default=str), sql,
                                  str(sheet or ""), len(rows) if isinstance(rows, list) else rows), kind="table",
                                 path=result.get("path") or (paths[0] if paths else names),
                                 **({"paths": paths} if paths else {}), title=None, section=None,
                                 snippet=_snip(json.dumps(shown, default=str)), text=_table_text(result, sql))
    return result


def mark_shown(tool: str, result: dict[str, Any], refs: Refs) -> None:
    """Record that the passages in this (already numbered) search result reached the model in full. Called only when
    the result was sent without being cut short; a stub is not a delivery, so it adds nothing."""
    if tool == "search_docs":
        refs.shown.update(r["ref"] for r in result.get("results", []) if "ref" in r and not r.get("already_shown"))


def search_trace(resp: Any) -> dict[str, Any] | None:
    """How one search found its passages, for the activity view: what each of the two searches returned, and where each
    returned passage ranked in them and with the reranker. None when there is nothing to show."""
    if resp is None:
        return None
    d = resp.debug
    notes = []
    if d.get("embed_error"):
        notes.append("The meaning search was unavailable, so only the keyword search was used.")
    if d.get("rerank_error"):
        notes.append("The reranker was unavailable, so the merged order was kept.")
    if resp.abstained and resp.reason:
        notes.append(resp.reason[:200])
    rows = []
    for r in resp.results:
        sig = r.signals or {}
        ranks = sig.get("ranks") or {}
        rows.append({"page": r.citation.page_start, "section": r.citation.section or "",
                     "keyword": ranks.get("sparse"), "meaning": ranks.get("dense"),
                     "rerank": round(sig["rerank"], 3) if isinstance(sig.get("rerank"), int | float) else None})
    return {"keyword": len(d.get("sparse", [])), "meaning": len(d.get("dense", [])), "merged": len(d.get("fused", [])),
            "reranked": "reranked" in d, "notes": notes, "rows": rows}


def summarize_result(tool: str, result: dict[str, Any]) -> str:
    """One line for the UI's activity timeline."""
    if "error" in result:
        return str(result["error"])[:160]
    if tool == "search_docs":
        n = len(result.get("results", []))
        return "no relevant passages (abstained)" if result.get("abstained") or not n else f"{n} passages"
    if tool == "find_uploaded_files":
        n = result.get("total", 0)
        return f"{n} file{'' if n == 1 else 's'} found"
    if tool == "replace_uploaded_file":
        return f"replaced {result['replaced']['name']}" if "replaced" in result else "not replaced"
    if tool in ("query_table", "query_tables"):
        return f"{len(result.get('rows', []))} rows" + (" (truncated)" if result.get("truncated") else "")
    if tool == "describe_table":
        return f"{result.get('rows', '?')} rows, {len(result.get('columns', []))} columns"
    if tool == "list_documents":
        return f"{len(result.get('documents', []))} documents"
    return "ok"


# ------------------------------------------------------------------------------------------ agent
@dataclass
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


STEP_INPUT_CHARS = 4000  # a step keeps its whole input up to this (a long SQL query), to be read and run again
STEP_ERROR_CHARS = 500


def call_input(call: ToolCall) -> tuple[str, str, str]:
    """A tool call's input shortened for the activity log, a fingerprint of the whole of it with the tool's name (two
    calls with the same fingerprint asked exactly the same: eval/agent_metrics.py counts them as repeats), and the
    whole input when the short one leaves part of it out ("" otherwise)."""
    full = json.dumps(call.input, sort_keys=True, ensure_ascii=False, default=str)
    whole = full[:STEP_INPUT_CHARS] if len(full) > 160 else ""
    return full[:160], hashlib.sha1(f"{call.name}\n{full}".encode()).hexdigest()[:12], whole


@dataclass
class AgentConfig:
    max_tool_calls: int = 12
    price_in: float | None = None
    price_out: float | None = None
    uploads_root: str = ""  # absolute prefix that is hidden from the model and the user (see relativize)
    context_budget: int = 24000
    auto_title: bool = True  # name a new chat from its first exchange
    skip_seen_passages: bool = False  # a passage already shown in this answer is not sent again (see annotate)
    prompt_version: str = ""  # empty = the current prompt; an evaluation can try another version
    first_search: bool = False  # the system makes the first search itself: one model round trip less
    check_citations: bool = False  # one more model call leaves out citations that back nothing (unbacked_citations)
    mask_ids: bool = True  # card, national ID and bank numbers in lookups reach the model masked (security/personal.py)


def tidy_title(raw: str) -> str:
    """A model's title cleaned up: one line, no quotes or label, no full stop, at most 60 characters."""
    raw = strip_thinking(raw)  # reasoning models show their thinking
    line = next((ln.strip() for ln in raw.strip().splitlines() if ln.strip()), "")
    line = re.sub(r"^(title|name)\s*:\s*", "", line, flags=re.I).strip(" \"'`*#“”‘’.")
    return line[:60].rstrip() if len(line) >= 2 else ""


def cost_usd(usage: dict[str, int], price_in: float | None, price_out: float | None) -> float | None:
    if price_in is None or price_out is None:
        return None
    billed_in = (usage["input_tokens"] + usage.get("cache_write_tokens", 0) * 1.25
                 + usage.get("cache_read_tokens", 0) * 0.1)  # cached reads are billed at ~10%, writes at ~125%
    return round((billed_in * price_in + usage["output_tokens"] * price_out) / 1_000_000, 6)


def normalize_usage(message: AIMessage | AIMessageChunk | None) -> dict[str, int]:
    """LangChain reports input tokens INCLUDING cached ones; the UI and cost want them apart."""
    meta = getattr(message, "usage_metadata", None) or {}
    details = meta.get("input_token_details") or {}
    cache_read, cache_write = int(details.get("cache_read") or 0), int(details.get("cache_creation") or 0)
    total_in = int(meta.get("input_tokens") or 0)
    return {"input_tokens": max(total_in - cache_read - cache_write, 0),
            "output_tokens": int(meta.get("output_tokens") or 0), "cache_read_tokens": cache_read,
            "cache_write_tokens": cache_write}


def to_message(m: dict[str, Any]) -> BaseMessage:
    return HumanMessage(m["text"]) if m["role"] == "user" else AIMessage(m["text"])


def estimate_tokens(messages: list[BaseMessage]) -> int:
    return sum(len(str(m.content)) for m in messages) // 4


class GraphState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]  # history, then this question, then the turn's work
    history_len: int  # messages[:history_len] are earlier turns (candidates for summarising)
    summary: str  # running summary of what came before `keep_from`
    keep_from: int  # messages[keep_from:] are sent word for word
    calls_made: int
    tool_chars: int  # size of all tool output sent in this turn (see MAX_TURN_TOOL_CHARS)


@dataclass
class RunOptions:
    max_tool_calls: int
    context_budget: int
    answer_style: str = "balanced"
    price_in: float | None = None
    price_out: float | None = None
    compaction_model: BaseChatModel | None = None
    max_output_tokens: int = 4096
    checker: BaseChatModel | None = None  # the chat model with room to think, for the citation check


def was_cut_off(message: AIMessageChunk) -> bool:
    """True when the model stopped because it ran out of output tokens (every provider names this differently)."""
    meta = message.response_metadata or {}
    reason = str(meta.get("finish_reason") or meta.get("stop_reason") or "").lower()
    return reason in ("length", "max_tokens", "max_output_tokens")


FIRST_MIN_WORDS = 4  # shorter messages are never searched for the person
SMALL_TALK = re.compile(r"^\W*(hi|hello|hey|thanks?|thank you|good (morning|afternoon|evening))\b"
                        r"|\b(what can you do|what are you|who are you|how do you work|what do you do)\b", re.I)


class Agent:
    def __init__(self, llm: BaseChatModel | None, cfg: AgentConfig,
                 factory: Callable[[ModelSetup, str | None], BaseChatModel] = build_chat_model) -> None:
        self.llm, self.cfg, self.factory = llm, cfg, factory  # `llm` forces one model for everyone (tests)

    def _names(self, files: FileTools | None = None) -> list[str]:
        names = list(TOOL_NAMES)
        if files is not None:  # replacing is only offered when a file is attached to this very message
            names += FILE_TOOLS if files.attachments else FILE_TOOLS[:1]
        return names

    def _fetch(self, tools: Tools, call: ToolCall, files: FileTools | None = None) -> tuple[dict[str, Any], bool]:
        """Do the lookup itself (search, read, query): (result, whether it failed before producing anything). Safe to
        run for several calls of one answer at once: it touches nothing the answer shares."""
        if call.name not in self._names(files):
            return {"error": f"unknown tool {call.name!r}"}, True
        fn = getattr(files, call.name) if call.name in FILE_TOOLS else getattr(tools, call.name)
        # an option the model was not offered (keyword-only: the app's own, such as search_docs' top_k) is dropped
        hidden = {n for n, p in inspect.signature(fn).parameters.items() if p.kind is inspect.Parameter.KEYWORD_ONLY}
        args = with_root({k: v for k, v in call.input.items() if k not in hidden}, self.cfg.uploads_root)
        try:
            return fn(**args), False
        except TypeError as exc:  # the model sent wrong arguments
            return {"error": f"bad arguments: {exc}"}, True
        except Exception as exc:  # a disk or database failure in a file tool: the answer goes on and says so
            log.exception("tool %s failed", call.name)
            return {"error": f"{call.name} failed ({type(exc).__name__}). Nothing more was changed."}, True

    def _finish(self, call: ToolCall, result: dict[str, Any], refs: Refs, room: int) -> tuple[dict[str, Any], str]:
        """Number the passages, mark what was shown and cut the text to `room`. Runs one call at a time, in the order
        the model asked, so citation numbers and the size limit come out the same however the lookups ran."""
        result = relativize(result, self.cfg.uploads_root) if self.cfg.uploads_root else result
        found: Counter[str] = Counter()
        if self.cfg.mask_ids:  # before the passages are numbered: the source cards show the masked text too
            result = personal.mask(result, found, keep=LOOKUP_KEYS)
        annotate(call.name, result, refs, self.cfg.skip_seen_passages, call.input)
        if found:
            result["masked"] = masked_note(found)
        text = json.dumps(result, default=str, ensure_ascii=False)
        limit = max(0, min(MAX_TOOL_RESULT_CHARS, room))
        if len(text) > limit:
            # the short keys first (the reference number, the quoted-content notice, notes): the cut then takes the
            # end of the long text, never what the model needs to cite it and to treat it as content
            short = {k: v for k, v in result.items() if k not in BULKY_KEYS}
            text = json.dumps({**short, **{k: result[k] for k in result if k in BULKY_KEYS}}, default=str,
                              ensure_ascii=False)
            text = text[:limit] + ('… [result cut: narrow the request]' if limit == MAX_TOOL_RESULT_CHARS else
                                   '… [result cut: the lookups for this question have filled the space allowed; '
                                   'answer with what you have]')
        else:
            mark_shown(call.name, result, refs)  # a cut result may not have delivered everything: mark nothing
        return result, text

    def _options(self, setup: ModelSetup | None) -> RunOptions:
        if setup is None:
            return RunOptions(self.cfg.max_tool_calls, self.cfg.context_budget, "balanced", self.cfg.price_in,
                              self.cfg.price_out)
        small = None
        if setup.compaction_model and setup.compaction_model != setup.model:
            small = self.factory(setup, setup.compaction_model)
        # the citation check writes a verdict per sentence after hidden reasoning: given the answer's own limit, a
        # reasoning model can think it away and return nothing (the judge gets the same room). A model that may skip
        # thinking does: on DeepSeek-Flash the same verdicts on 65 of 66 citations, 1.3 s instead of 23 s (2026-12-15)
        checker = None
        if self.cfg.check_citations and self.llm is None:
            effort = "none" if can_skip_thinking(setup) else setup.thinking_effort
            checker = self.factory(replace(setup, max_output_tokens=max(setup.max_output_tokens, ROOM_TO_THINK),
                                           thinking_effort=effort), None)
        return RunOptions(setup.max_tool_calls, setup.context_budget, setup.answer_style, setup.price_in,
                          setup.price_out, small, setup.max_output_tokens, checker)

    def title(self, question: str, answer: str, setup: ModelSetup | None) -> tuple[str, int]:
        """A short name for a new conversation, written by the person's small model (or their main one), and the model
        tokens the call used (they count in the person's daily limit). The name is empty when no model is available
        or the call fails: the caller keeps the first line of the question as the name."""
        if not self.cfg.auto_title or (setup is None and self.llm is None):
            return "", 0
        try:
            if self.llm is not None:
                model = self.llm
            else:  # setup is set (checked above)
                assert setup is not None
                model = self.factory(setup, setup.compaction_model or None)
            asked = f"Question: {question[:600]}" + (f"\n\nAnswer: {answer[:900]}" if answer else "")
            out = model.invoke([SystemMessage(TITLE_PROMPT), HumanMessage(asked)])
        except Exception:
            log.warning("could not name the chat", exc_info=True)
            return "", 0
        used = normalize_usage(out)
        name = tidy_title(str(out.text))
        if not name:
            log.warning("the model returned no usable chat name: %r", str(out.text)[:120])
        return name, used["input_tokens"] + used["output_tokens"]

    def run(self, question: str, history: list[dict[str, Any]], tools: Tools, refs: Refs,
            files: FileTools | None = None, note: str = "", *, setup: ModelSetup | None = None,
            summary: str = "", creds: Mapping[str, str] | None = None, memory: str = "",
            late_tokens: Callable[[int], None] | None = None,
            trace: TraceRun | None = None) -> Iterator[dict[str, Any]]:
        """`creds`: the asking person's own service keys (Voyage ...), used only while their tools run.
        `trace`: the chat answer's Langfuse trace (tracing.py), given to the graph and the citation check; None = not
        traced (tracing off, and every test answer).
        `history` items are {id, role, text}; `summary` covers everything before them (see the `compacted` event).
        `late_tokens` is told the model tokens of a call that ended after the answer (a citation check past its time
        limit), so the person's daily count still has them."""
        started = time.monotonic()
        try:
            host = endpoint_host(setup.provider, setup.base_url) if setup else ""
            model = self.llm or (self.factory(setup, None) if setup else None)
            opts = self._options(setup) if model is not None else None
        except LLMError as exc:
            yield {"type": "error", "message": str(exc)}
            return
        if model is None or opts is None:
            yield from self._no_model(started)
            return
        turn = Turn(self, model, opts, host, question=question, history=history, tools=tools, refs=refs, files=files,
                    creds=creds, memory=memory, started=started)
        turn.late_tokens = late_tokens
        turn.trace = trace
        past = [to_message(m) for m in history if m.get("text")]
        initial: GraphState = {"messages": [*past, HumanMessage(question + note)], "history_len": len(past),
                               "summary": summary, "keep_from": 0, "calls_made": 0, "tool_chars": 0}
        try:
            config = {"recursion_limit": 2 * opts.max_tool_calls + 12, **(trace.config("chat answer") if trace else {})}
            yield from turn.graph().stream(initial, config, stream_mode="custom")
        except LLMError as exc:
            yield {"type": "error", "message": str(exc), "usage": turn.spent()}
            return
        except Exception as exc:
            log.exception("the agent run failed")  # the person sees a short message; the traceback stays in the log
            yield {"type": "error", "message": explain_error(exc, host), "usage": turn.spent()}
            return
        yield turn.final_event()

    def _no_model(self, started: float) -> Iterator[dict[str, Any]]:
        """Without a language model there is no agent to decide anything, so nothing is searched or guessed."""
        total_ms = int((time.monotonic() - started) * 1000)
        yield {"type": "delta", "text": NO_MODEL_REPLY}
        yield {"type": "final", "text": NO_MODEL_REPLY, "sources": [], "mode": "no_model",
               "usage": {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0,
                         "tool_calls": 0, "seconds": round(total_ms / 1000, 2), "total_ms": total_ms, "model_ms": 0,
                         "tool_ms": 0, "model_calls": 0, "timeline": [], "model": None, "prompt": None,
                         "cost_usd": None}}


def without_tools(model: BaseChatModel, specs: list[dict[str, Any]]) -> Any:
    """The model with the tools still described (the conversation holds tool calls, which some providers refuse
    without them) but forbidden to call one, where the provider can say so. Elsewhere the nudge has to do."""
    kind = getattr(model, "_llm_type", "")
    try:
        if kind == "anthropic-chat":
            return model.bind_tools(specs, tool_choice={"type": "none"})  # type: ignore[arg-type]
        if kind == "openai-chat":  # OpenAI and every OpenAI-compatible server
            return model.bind_tools(specs, tool_choice="none")
    except Exception:
        log.warning("could not forbid tool calls for %s", kind, exc_info=True)
    return model.bind_tools(specs)


def as_plain_text(messages: list[BaseMessage]) -> list[BaseMessage]:
    """The conversation with every tool call and result written out as ordinary text, so a model called with no tools
    at all can still read what the lookups found."""
    names: dict[str, str] = {}
    out: list[BaseMessage] = []
    for m in messages:
        if isinstance(m, AIMessage) and m.tool_calls:
            names.update({str(c.get("id")): c["name"] for c in m.tool_calls})
            said = str(m.text).strip()
            looked = "(looked up: " + ", ".join(c["name"] for c in m.tool_calls) + ")"
            out.append(AIMessage(f"{said}\n{looked}" if said else looked))
        elif isinstance(m, ToolMessage):
            out.append(HumanMessage(f"[Result of {names.get(m.tool_call_id, 'a lookup')}]\n{m.content}"))
        else:
            out.append(m)
    return out


class Turn:
    """One answer being written: the graph's nodes and the state they share (the timeline of calls, token totals, the
    answer text). Made fresh for every question by `Agent.run`."""

    def __init__(self, agent: Agent, model: BaseChatModel, opts: RunOptions, host: str, *, question: str,
                 history: list[dict[str, Any]], tools: Tools, refs: Refs, files: FileTools | None,
                 creds: Mapping[str, str] | None, memory: str, started: float) -> None:
        self.agent, self.cfg, self.model, self.opts, self.host = agent, agent.cfg, model, opts, host
        self.started = started
        self.first_words_ms: int | None = None  # when the first words a reader sees appeared (not hidden thinking)
        self.lookups_closed = False  # the model was told to answer with what it had (either limit was reached)
        self.question, self.history, self.tools, self.refs, self.files = question, history, tools, refs, files
        self.creds, self.memory = creds or {}, memory
        self.system_text, self.prompt_version = system_prompt(version=self.cfg.prompt_version)
        self.system_text += STYLE_NOTES.get(opts.answer_style, "")
        self.names = agent._names(files)
        specs = [{"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}
                 for t in tool_specs(self.names)]
        self.bound = model.bind_tools(specs)
        self.no_tools = without_tools(model, specs)  # the last call, once the lookups are used up
        self.small = opts.compaction_model or model
        self.unpriced = False  # a summary was written by the summary model, whose price is not known: cost unknown
        self.late_tokens: Callable[[int], None] | None = None  # see Agent.run
        self.trace: TraceRun | None = None  # see Agent.run
        self.cacheable = getattr(model, "_llm_type", "") == "anthropic-chat"
        self.timeline: list[dict[str, Any]] = []
        self.totals = {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0}
        self.text = ""
        self.citation_check: dict[str, Any] = {}

    # ------------------------------------------------------------------------------ helpers
    def record(self, step: dict[str, Any]) -> dict[str, Any]:
        step["n"] = sum(1 for e in self.timeline if e["kind"] == "model") + 1
        for k in self.totals:
            self.totals[k] += step.get(k, 0)
        self.timeline.append(step)
        return {"type": "model_call", **step}

    def system_message(self, extra: str) -> SystemMessage:
        text = self.system_text + extra
        if self.cacheable:  # the prompt is the same on every call of a conversation: let the provider cache it
            return SystemMessage([{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}])
        return SystemMessage(text)

    def stream(self, runnable: Any, prompt: list[BaseMessage], write: Callable[[Any], None]) -> AIMessageChunk:
        """One model call, its words passed on as they come. For Claude the request also asks for automatic caching:
        Claude caches the conversation up to its last block, so the next call of this answer (and the next message
        of the chat, within 5 minutes) reads it back at a tenth of the price or less (Sonnet 5.5: a twentieth). With the
        marker on the instructions (`system_message`) that is two of Claude's four cache points."""
        acc: AIMessageChunk | None = None
        seen = ""  # this call's words so far, until the first ones a reader sees have come
        cache = {"cache_control": {"type": "ephemeral"}} if self.cacheable else {}
        try:
            for chunk in runnable.stream(prompt, **cache):
                if piece := str(chunk.text):
                    write({"type": "delta", "text": piece})
                    if self.first_words_ms is None:
                        seen += piece
                        if shown_so_far(seen).strip():
                            self.first_words_ms = int((time.monotonic() - self.started) * 1000)
                acc = chunk if acc is None else acc + chunk
        except Exception as exc:
            raise LLMError(explain_error(exc, self.host)) from exc
        if acc is None:
            raise LLMError("The model returned nothing. Try again.")
        return acc

    def drop_to_fit(self, state: GraphState) -> int:
        """Where the words-for-word part must start when no summary could be made: the oldest messages are left out
        until the rest fits the budget (the last KEEP_RECENT always stay), starting on a question."""
        msgs, n_hist = state["messages"], state["history_len"]
        budget = self.opts.context_budget - len(state["summary"]) // 4
        cut = state["keep_from"]
        while cut < n_hist - KEEP_RECENT and estimate_tokens(msgs[cut:n_hist]) > budget:
            cut += 1
        while 0 < cut < n_hist and not isinstance(msgs[cut], HumanMessage):
            cut += 1
        return cut

    # -------------------------------------------------------------------------------- nodes
    def compact(self, state: GraphState) -> dict[str, Any]:
        msgs, n_hist = state["messages"], state["history_len"]
        live = msgs[state["keep_from"]:n_hist]
        if estimate_tokens(live) + len(state["summary"]) // 4 <= self.opts.context_budget or len(live) <= KEEP_RECENT:
            return {}
        upto = n_hist - KEEP_RECENT
        while upto < n_hist and not isinstance(msgs[upto], HumanMessage):
            upto += 1  # what is kept word for word starts on a question, as in drop_to_fit: some providers require it
        old = msgs[state["keep_from"]:upto]
        transcript = "\n".join(f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
                               for m in old)
        prior = f"Earlier summary:\n{state['summary']}\n\n" if state["summary"] else ""
        t0 = time.monotonic()
        try:
            out = self.small.invoke([SystemMessage(SUMMARY_PROMPT), HumanMessage(prior + transcript)])
            text = strip_thinking(str(out.text))
        except Exception as exc:
            out, text = None, ""
            log.warning("the chat summary failed (%s): older messages are left out instead",
                        explain_error(exc, self.host))
        if out is None or not text:  # the question is still answered, from the recent part of the chat
            if out is not None:
                log.warning("the chat summary came back empty: older messages are left out instead")
            return {"keep_from": self.drop_to_fit(state)}
        write = get_stream_writer()
        self.unpriced = self.unpriced or self.small is not self.model  # the prices set are the main model's
        write(self.record({"kind": "model", "ms": int((time.monotonic() - t0) * 1000), **normalize_usage(out),
                           "action": "summary", "tools": []}))
        last_id = self.history[upto - 1].get("id") if 0 < upto <= len(self.history) else None
        write({"type": "compacted", "summary": text, "upto": last_id, "folded": len(old)})
        return {"summary": text, "keep_from": upto}

    def call_model(self, state: GraphState) -> dict[str, Any]:
        write = get_stream_writer()
        # no more lookups once either limit is reached: with the size budget spent every call would be refused, and
        # a model that kept asking would loop until the graph gave up without an answer
        allow = state["calls_made"] < self.opts.max_tool_calls and state["tool_chars"] < MAX_TURN_TOOL_CHARS
        self.lookups_closed = self.lookups_closed or not allow
        extra = f"\n\n{self.memory}" if self.memory else ""  # the person's own notes: the same on every call
        extra += f"\n\nEarlier in this conversation (summary):\n{state['summary']}" if state["summary"] else ""
        prompt = [self.system_message(extra), *state["messages"][state["keep_from"]:]]
        if not allow:
            prompt.append(HumanMessage(LIMIT_NUDGE))
        t0 = time.monotonic()
        acc = self.stream(self.bound if allow else self.no_tools, prompt, write)
        wants = bool(acc.tool_calls) and allow
        write(self.record({"kind": "model", "ms": int((time.monotonic() - t0) * 1000), **normalize_usage(acc),
                           "action": "tools" if wants else "answer",
                           "tools": [c["name"] for c in acc.tool_calls] if wants else []}))
        if wants:
            return {"messages": [AIMessage(content=acc.content, tool_calls=acc.tool_calls, id=acc.id)]}
        text = strip_thinking(str(acc.text))
        if not text.strip() and not was_cut_off(acc):
            # no words: the model asked for tools past the limit, sent tool calls that could not be read, or wrote
            # nothing. Once more with no tools at all; an empty answer is never saved
            plain = [prompt[0], *as_plain_text(prompt[1:]), HumanMessage(ANSWER_NUDGE)]
            t0 = time.monotonic()
            acc = self.stream(self.model, plain, write)
            write(self.record({"kind": "model", "ms": int((time.monotonic() - t0) * 1000), **normalize_usage(acc),
                               "action": "answer", "tools": []}))
            text = strip_thinking(str(acc.text))
            if not text.strip() and not was_cut_off(acc):
                raise LLMError(EMPTY_ANSWER)
        self.text = text
        if was_cut_off(acc):  # hidden reasoning also counts toward the limit
            self.text += (f"\n\n*The answer was cut off: it reached the limit of {self.opts.max_output_tokens} tokens. "
                          "Raise “Longest answer” in Settings, or ask for a shorter answer.*")
        return {"messages": []}

    def seed(self, state: GraphState) -> dict[str, Any]:
        """The first search, made by the system instead of the model: it is almost always what the model would
        ask for, so the model's first (tool-asking) round trip is saved. The model then sees the results as if it
        had asked, and decides for itself whether it needs more."""
        call = {"id": "call_first", "name": "search_docs", "args": {"query": self.question.strip()},
                "type": "tool_call"}
        return {"messages": [AIMessage(content="", tool_calls=[call])]}

    def after_compact(self, state: GraphState) -> str:
        fresh = state["history_len"] == 0 and not state["summary"]  # only the first message of a chat
        ok = self.cfg.first_search and fresh and "search_docs" in self.names
        ask = len(self.question.split()) >= FIRST_MIN_WORDS and not SMALL_TALK.search(self.question)
        return "seed" if ok and ask else "model"

    def run_tools(self, state: GraphState) -> dict[str, Any]:
        """Run the calls the model asked for within the turn's two limits: the number of lookups and the total size of
        what they return. A call past either limit is not run; the model is told so. Several read-only lookups asked
        in one step run at the same time (a question about several documents waits for the slowest lookup, not for
        all of them in turn); their results are then taken in the model's order, so the answer is the same."""
        write = get_stream_writer()
        made, used = state["calls_made"], state["tool_chars"]
        asked = list(getattr(state["messages"][-1], "tool_calls", []))
        # the model is offered tools only while both limits allow (call_model), so this step starts within them
        calls: list[ToolCall | None] = []  # None: over the number of lookups, not run
        for tc in asked:
            if made + sum(c is not None for c in calls) >= self.opts.max_tool_calls:
                calls.append(None)
                continue
            calls.append(ToolCall(tc["id"] or f"call_{made + len(calls) + 1}", tc["name"], dict(tc["args"])))
        run = [c for c in calls if c is not None]
        for call in run:
            write({"type": "tool", "id": call.id, "name": call.name, "input": call.input})

        def fetch(call: ToolCall) -> tuple[dict[str, Any], bool, int, Any]:
            t0 = time.monotonic()
            with credentials.using(self.creds):
                result, failed = self.agent._fetch(self.tools, call, self.files)
            trace = getattr(self.tools, "last_search", None) if call.name == "search_docs" else None
            return result, failed, int((time.monotonic() - t0) * 1000), trace

        together = len(run) > 1 and not any(c.name in FILE_TOOLS for c in run)  # never two file changes at once
        if together:
            # each lookup runs in a copy of THIS thread's context (made here, not in the pool's thread, whose context
            # is empty): what the answer counts, its Voyage tokens and search times, is seen by every lookup
            copies = [contextvars.copy_context() for _ in run]
            with ThreadPoolExecutor(max_workers=min(len(run), MAX_PARALLEL_LOOKUPS)) as pool:
                fetched = list(pool.map(lambda pair: pair[0].run(fetch, pair[1]), zip(copies, run, strict=True)))
        else:
            # in turn, in the loop below: a later call sees what an earlier one changed, and a call the size budget
            # refuses is really not run (a file must never be replaced and then reported as "not run")
            fetched = []

        out: list[BaseMessage] = []
        got = iter(fetched)
        for i, planned in enumerate(calls):
            ms, spent = 0, used >= MAX_TURN_TOOL_CHARS
            if planned is not None and (together or not spent):
                result, failed, ms, trace = next(got) if together else fetch(planned)
            if planned is None or spent:
                # every call still needs a reply, or the provider refuses the next request
                refused = BUDGET_SPENT if planned is not None else LIMIT_REACHED
                out.append(ToolMessage(json.dumps({"error": refused}),
                                       tool_call_id=(planned.id if planned else asked[i]["id"]) or f"call_skip_{i}",
                                       status="error"))
                if planned is not None:  # it was shown as started: close it in the activity view
                    write({"type": "tool_result", "id": planned.id, "name": planned.name, "ok": False, "ms": ms,
                           "summary": "not used: earlier lookups filled the space allowed"})
                continue
            call = planned
            made += 1
            result, payload = (result, "") if failed else self.agent._finish(call, result, self.refs,
                                                                               MAX_TURN_TOOL_CHARS - used)
            ok = "error" not in result
            asked_for, key, whole = call_input(call)
            self.timeline.append({"kind": "tool", "id": call.id, "name": call.name, "ms": ms, "ok": ok,
                                  "args": asked_for, "key": key,
                                  # what a test answer needs to see why a lookup failed, and to run it again
                                  **({"input": whole} if whole else {}),
                                  **({} if ok else {"error": str(result["error"])[:STEP_ERROR_CHARS]})})
            event = {"type": "tool_result", "id": call.id, "name": call.name, "ok": ok, "ms": ms,
                     "summary": summarize_result(call.name, result)}
            if call.name == "search_docs" and ok and (shown := search_trace(trace)):
                event["trace"] = shown
            write(event)
            content = payload or json.dumps(result)
            used += len(content)
            out.append(ToolMessage(content, tool_call_id=call.id, status="success" if ok else "error"))
        return {"messages": out, "calls_made": made, "tool_chars": used}

    def after_model(self, state: GraphState) -> str:
        last = state["messages"][-1]
        asks = isinstance(last, AIMessage) and bool(last.tool_calls)
        return "tools" if asks else END  # tool calls are kept only while the limits allow them (call_model)

    # -------------------------------------------------------------------------------- graph
    def graph(self) -> Any:
        graph = StateGraph(GraphState)
        graph.add_node("compact", self.compact)
        graph.add_node("model", self.call_model)
        graph.add_node("seed", self.seed)
        graph.add_node("tools", self.run_tools)
        graph.add_edge(START, "compact")
        graph.add_conditional_edges("compact", self.after_compact, {"seed": "seed", "model": "model"})
        graph.add_edge("seed", "tools")
        graph.add_conditional_edges("model", self.after_model, {"tools": "tools", END: END})
        graph.add_edge("tools", "model")
        return graph.compile()

    def checked_text(self) -> str:
        """The answer with each sentence keeping only the citations that back it (sentences.place: kept numbers stay
        where they were, a number a sentence took from a later group is written at its own end), from one call to the
        chat model that reads the numbered sentences with the passages they cite: the ALCE check of eval/citations.py,
        the same one that scores test runs. No word changes. A check that fails or takes longer than
        CITATION_CHECK_SECONDS changes nothing."""
        from concurrent.futures import TimeoutError as Late

        from rag.eval import citations

        used = set(renumber(self.text, self.refs.sources)[2]) & set(self.refs.texts)
        if not used:
            return self.text
        replies: list[Any] = []

        checker = self.opts.checker or self.model

        traced = self.trace.config("citation check") if self.trace else None  # outside the graph: given its trace

        def ask(prompt: str) -> str:
            out = checker.invoke([SystemMessage(citations.SYSTEM), HumanMessage(prompt)], traced)
            replies.append(out)
            return str(out.text)

        t0 = time.monotonic()
        pool = ThreadPoolExecutor(max_workers=1)
        job = pool.submit(citations.check_answer, ask, self.question, self.text, {n: self.refs.texts[n] for n in used})
        try:
            check = job.result(timeout=CITATION_CHECK_SECONDS)
        except Late:
            check = citations.CitationCheck(error=f"no reply within {CITATION_CHECK_SECONDS} s")
            counted, late = len(replies), self.late_tokens
            if late is not None:  # not waited for, but its tokens are still the person's when it ends
                job.add_done_callback(lambda _: late(sum(
                    u["input_tokens"] + u["output_tokens"] for u in map(normalize_usage, replies[counted:]))))
        finally:
            pool.shutdown(wait=False)  # a late reply is not waited for
        for out in list(replies):
            self.record({"kind": "model", "ms": int((time.monotonic() - t0) * 1000), **normalize_usage(out),
                         "action": "citation check", "tools": []})
        if check.error and replies and was_cut_off(replies[-1]):
            check.error += " (the reply was cut off at the output limit)"
        if check.error:
            log.warning("the citation check failed (%s): every citation is kept", check.error)
            self.citation_check = {"removed": 0, "error": check.error}
            return self.text
        said = check.statements

        def keep(i: int, n: int) -> bool:
            st: dict[str, Any] = said[i] if i < len(said) else {"label": "unchecked", "helps": {}}
            if n not in used or st["label"] == "unchecked":
                return True  # no passage text to judge it by, or the judge left the sentence out
            return st["label"] != "not_claim" and bool(st["helps"].get(str(n)))

        text, removed = place_citations(self.text, keep)
        self.citation_check = {"removed": removed, **{k: v for k, v in check.scores().items()
                                                      if k in ("claims", "citations", "helpful")}}
        return text

    def cost(self) -> float | None:
        """The turn's model cost in dollars at the main model's prices; unknown (None) without prices, or when a call
        was made by the summary model, which has no price of its own."""
        return None if self.unpriced else cost_usd(self.totals, self.opts.price_in, self.opts.price_out)

    def spent(self) -> dict[str, Any]:
        """What the turn used before it failed: a failed answer still costs what its calls used."""
        return {**self.totals, "cost_usd": self.cost(),
                "model_calls": sum(1 for e in self.timeline if e["kind"] == "model"),
                "tool_calls": sum(1 for e in self.timeline if e["kind"] == "tool")}

    def final_event(self) -> dict[str, Any]:
        """The answer with its references numbered 1, 2, 3, the evidence for each, and what the turn cost. With
        check_citations, each sentence first keeps only the citations that back it (checked_text)."""
        raw = self.checked_text() if self.cfg.check_citations else self.text
        text, cited, mapping = renumber(raw, self.refs.sources)
        try:
            attach_evidence(text, cited,
                            {new: self.refs.texts[old] for old, new in mapping.items() if old in self.refs.texts})
        except Exception:  # extras of the source cards only: a failure there must not lose an answer already written
            log.exception("could not attach the evidence to the source cards")
        timeline = self.timeline
        total_ms = int((time.monotonic() - self.started) * 1000)
        usage: dict[str, Any] = {**self.totals, "tool_calls": sum(1 for e in timeline if e["kind"] == "tool"),
                                 "seconds": round(total_ms / 1000, 2), "total_ms": total_ms,
                                 "model_ms": sum(e["ms"] for e in timeline if e["kind"] == "model"),
                                 "tool_ms": sum(e["ms"] for e in timeline if e["kind"] == "tool"),
                                 "model_calls": sum(1 for e in timeline if e["kind"] == "model"), "timeline": timeline,
                                 "model": getattr(self.model, "model_name", None) or getattr(self.model, "model", "?"),
                                 "prompt": self.prompt_version}
        usage["cost_usd"] = self.cost()
        usage["first_words_ms"] = self.first_words_ms
        # it used every lookup it was allowed (their number, or the space for what they return) and was told to answer
        # with what it had (the evaluation's evidence trace tells "ran out of lookups" apart from "found nothing")
        usage["lookup_limit_reached"] = self.lookups_closed or usage["tool_calls"] >= self.opts.max_tool_calls
        if self.citation_check:
            usage["citation_check"] = self.citation_check
        return {"type": "final", "text": text, "sources": cited, "usage": usage, "mode": "answer"}
