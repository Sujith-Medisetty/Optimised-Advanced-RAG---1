"""The chat agent, built on LangChain (chat models, messages, tools) and LangGraph (the loop).

The graph has three nodes:

    compact  ->  model  <->  tools  ->  (end)

* `compact` folds the older part of a long conversation into a short running summary (made by a smaller model if the
  person chose one), so context stays small and cheap however long the chat gets.
* `model` streams the answer token by token. It may ask for tools (search, read, query, grep, files).
* `tools` runs each requested tool AS THE CALLER (permissions apply exactly as everywhere else); results come back
  numbered ("ref"), and the model answers with [n] markers that the UI turns into source cards.

The loop is bounded: after `max_tool_calls` the model is told to answer with what it has. Which model runs (provider,
key, model id) is each person's own choice; without any model chat says so plainly instead of guessing.
"""

from __future__ import annotations

import inspect
import json
import logging
import re
import time
import types
import typing
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from rag import credentials
from rag.api.evidence import attach as attach_evidence
from rag.api.filetools import FileTools
from rag.api.models import LLMError, build_chat_model, endpoint_host, explain_error
from rag.api.prompts import system_prompt
from rag.api.settings import ModelSetup
from rag.tools import Tools

log = logging.getLogger(__name__)

TOOL_NAMES = ["search_docs", "get_chunk_context", "read_section", "get_document_outline", "read_file_range",
              "list_documents", "describe_table", "query_table", "query_tables", "glob_files", "grep_code",
              "read_code"]
CODE_TOOLS = {"glob_files", "grep_code", "read_code"}
FILE_TOOLS = ["find_uploaded_files", "replace_uploaded_file"]
MAX_TOOL_RESULT_CHARS = 14_000
MAX_HISTORY_TURNS = 16
SNIPPET_CHARS = 320

KEEP_RECENT = 4  # messages kept word for word when a long chat is summarised
LIMIT_NUDGE = ("You have used all the lookups you are allowed for this question. Do not call any more tools: answer "
               "now with what you already have, and say plainly what you could not find.")
STYLE_NOTES = {"concise": "\n\nAnswer style: be brief. Lead with the answer; skip preamble.",
               "balanced": "",
               "detailed": "\n\nAnswer style: be thorough. Explain the reasoning and give the supporting details."}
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
            if pname == "self":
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


_CITE = re.compile(r"\[(\d{1,3})\]")


def renumber(text: str, known: dict[int, dict[str, Any]]) -> tuple[str, list[dict[str, Any]], dict[int, int]]:
    """Number the references the answer actually uses 1, 2, 3 in the order they first appear (the model's own numbers
    follow search order and have gaps), drop numbers that match no source, and merge accidental repeats like [2][2]."""
    order: list[int] = []
    for m in _CITE.finditer(text):
        n = int(m.group(1))
        if n in known and n not in order:
            order.append(n)
    mapping = {old: new for new, old in enumerate(order, start=1)}
    text = _CITE.sub(lambda m: f"[{mapping[int(m.group(1))]}]" if int(m.group(1)) in mapping else "", text)
    text = re.sub(r"(\[\d+\])(?:\1)+", r"\1", text)
    return text, [{**known[old], "n": new} for old, new in mapping.items()], mapping


def _snip(text: str | None) -> str:
    t = " ".join((text or "").split())
    return t if len(t) <= SNIPPET_CHARS else t[:SNIPPET_CHARS].rstrip() + "…"


def annotate(tool: str, result: dict[str, Any], refs: Refs, skip_seen: bool = False) -> dict[str, Any]:
    """Add "ref" numbers to the citable items of a tool result and register them as sources. Mutates `result`.

    `skip_seen`: a search passage the model has already read in this answer is replaced by a short "already shown"
    note (its ref number only), and the result says how many passages were new. Later searches then cost fewer tokens,
    and "nothing new" tells the model it can stop searching. The passage text stays in `refs` for citation checks.
    A passage counts as read only if (1) its text was really delivered (see `mark_shown`: a result that was cut short
    delivers nothing) and (2) the text now is exactly the text then, so a passage that was re-indexed with new words
    during the answer is sent again in full."""
    if "error" in result:
        return result
    if tool == "search_docs":
        items = result.get("results", [])
        for i, r in enumerate(items):
            c = r["citation"]
            prior = refs.by_key.get(("c", c["chunk_id"]))
            seen = prior is not None and prior in refs.shown and refs.texts.get(prior) == r["text"]
            r.pop("context_before", None)  # keeps the model's input small; get_chunk_context gives neighbours
            r.pop("context_after", None)
            r["ref"] = refs.ref(("c", c["chunk_id"]), kind="doc", path=c["source_path"], title=c["doc_title"],
                                section=c["section"], page_start=c["page_start"], page_end=c["page_end"],
                                start_line=c["start_line"], end_line=c["end_line"], snippet=_snip(r["text"]),
                                chunk_id=c["chunk_id"], text=r["text"])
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
                                title=None, section=c.get("section"), snippet=_snip(c["text"]),
                                chunk_id=c["chunk_id"], text=c["text"])
    elif tool == "read_section":
        result["ref"] = refs.ref(("s", result["path"], result["section"]), kind="doc", path=result["path"],
                                 title=None, section=result["section"], page_start=result.get("page_start"),
                                 page_end=result.get("page_end"), start_line=result.get("start_line"),
                                 end_line=result.get("end_line"), snippet=_snip(result["text"]), text=result["text"])
    elif tool in ("read_file_range", "read_code"):
        kind = "code" if tool == "read_code" else "doc"
        result["ref"] = refs.ref(("r", result["path"], result["start_line"], result["end_line"]), kind=kind,
                                 path=result["path"], title=None, section=None, start_line=result["start_line"],
                                 end_line=result["end_line"], snippet=_snip(result.get("text")),
                                 text=result.get("text"))
    elif tool == "grep_code":
        for m in result.get("matches", []):
            m["ref"] = refs.ref(("g", m["path"], m["line"]), kind="code", path=m["path"], title=None, section=None,
                                start_line=m["line"], end_line=m["line"], snippet=_snip(m["text"]))
    elif tool in ("query_table", "query_tables", "describe_table"):
        label = "tables" if tool == "query_tables" else "path"
        rows = result.get("rows")  # a list of result rows for a query; describe_table's is the row COUNT (an int)
        shown = rows if isinstance(rows, list) and rows else result.get("sample")
        result["ref"] = refs.ref(("t", tool, json.dumps(result.get(label), sort_keys=True, default=str),
                                  len(rows) if isinstance(rows, list) else rows), kind="table",
                                 path=result.get("path") or ", ".join((result.get("tables") or {}).values()),
                                 title=None, section=None,
                                 snippet=_snip(json.dumps(shown, default=str)))
    return result


def mark_shown(tool: str, result: dict[str, Any], refs: Refs) -> None:
    """Record that the passages in this (already numbered) search result reached the model in full. Called only when
    the result was sent without being cut short; a stub is not a delivery, so it adds nothing."""
    if tool == "search_docs":
        refs.shown.update(r["ref"] for r in result.get("results", []) if "ref" in r and not r.get("already_shown"))


def relativize(value: Any, root: str) -> Any:
    """Show uploads as `company/handbook.pdf`, not an absolute server path: shorter for the model, nothing leaked."""
    if isinstance(value, str):
        return value.replace(root, "")
    if isinstance(value, list):
        return [relativize(v, root) for v in value]
    if isinstance(value, dict):
        return {k: relativize(v, root) for k, v in value.items()}
    return value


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
    if tool == "grep_code":
        found = len(result.get("matches") or result.get("files") or [])
        return f"{found} match{'' if found == 1 else 'es'} in {result.get('files_searched', '?')} files"
    if tool == "glob_files":
        return f"{len(result.get('files', []))} files"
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


@dataclass
class AgentConfig:
    max_tool_calls: int = 12
    price_in: float | None = None
    price_out: float | None = None
    uploads_root: str = ""  # absolute prefix that is hidden from the model and the user (see relativize)
    code_enabled: bool = False
    context_budget: int = 24000
    auto_title: bool = True  # name a new chat from its first exchange
    skip_seen_passages: bool = False  # a passage already shown in this answer is not sent again (see annotate)
    prompt_version: str = ""  # empty = the current prompt; an evaluation can try another version
    first_search: bool = False  # the system makes the first search itself: one model round trip less


def tidy_title(raw: str) -> str:
    """A model's title cleaned up: one line, no quotes or label, no full stop, at most 60 characters."""
    raw = re.sub(r"<think(ing)?>.*?</think(ing)?>", "", raw, flags=re.S | re.I)  # reasoning models show their thinking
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


@dataclass
class RunOptions:
    max_tool_calls: int
    context_budget: int
    answer_style: str = "balanced"
    price_in: float | None = None
    price_out: float | None = None
    compaction_model: BaseChatModel | None = None
    max_output_tokens: int = 4096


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
        names = [n for n in TOOL_NAMES if self.cfg.code_enabled or n not in CODE_TOOLS]
        if files is not None:  # replacing is only offered when a file is attached to this very message
            names += FILE_TOOLS if files.attachments else FILE_TOOLS[:1]
        return names

    def _run_tool(self, tools: Tools, call: ToolCall, refs: Refs,
                  files: FileTools | None = None) -> tuple[dict[str, Any], str]:
        if call.name not in self._names(files):
            return {"error": f"unknown tool {call.name!r}"}, ""
        fn = getattr(files, call.name) if call.name in FILE_TOOLS else getattr(tools, call.name)
        try:
            result = fn(**call.input)
        except TypeError as exc:  # the model sent wrong arguments
            return {"error": f"bad arguments: {exc}"}, ""
        result = relativize(result, self.cfg.uploads_root) if self.cfg.uploads_root else result
        annotate(call.name, result, refs, self.cfg.skip_seen_passages)
        text = json.dumps(result, default=str, ensure_ascii=False)
        if len(text) > MAX_TOOL_RESULT_CHARS:
            text = text[:MAX_TOOL_RESULT_CHARS] + '… [result cut: narrow the request]'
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
        return RunOptions(setup.max_tool_calls, setup.context_budget, setup.answer_style, setup.price_in,
                          setup.price_out, small, setup.max_output_tokens)

    def title(self, question: str, answer: str, setup: ModelSetup | None) -> str:
        """A short name for a new conversation, written by the person's small model (or their main one). Empty when
        no model is available or the call fails: the caller keeps the first line of the question as the name."""
        if not self.cfg.auto_title or (setup is None and self.llm is None):
            return ""
        try:
            if self.llm is not None:
                model = self.llm
            elif setup is not None:
                model = self.factory(setup, setup.compaction_model or None)
            else:
                return ""
            asked = f"Question: {question[:600]}" + (f"\n\nAnswer: {answer[:900]}" if answer else "")
            out = model.invoke([SystemMessage(TITLE_PROMPT), HumanMessage(asked)])
        except Exception:
            log.warning("could not name the chat", exc_info=True)
            return ""
        name = tidy_title(str(out.text))
        if not name:
            log.warning("the model returned no usable chat name: %r", str(out.text)[:120])
        return name

    def run(self, question: str, history: list[dict[str, Any]], tools: Tools, refs: Refs,
            files: FileTools | None = None, note: str = "", *, setup: ModelSetup | None = None,
            summary: str = "", creds: Mapping[str, str] | None = None, memory: str = "") -> Iterator[dict[str, Any]]:
        """`creds`: the asking person's own service keys (Voyage ...), used only while their tools run.
        `history` items are {id, role, text}; `summary` covers everything before them (see the `compacted` event)."""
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
        system_text, prompt_version = system_prompt(version=self.cfg.prompt_version)
        system_text += STYLE_NOTES.get(opts.answer_style, "")
        specs = [{"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}
                 for t in tool_specs(self._names(files))]
        bound = model.bind_tools(specs)
        small = opts.compaction_model or model
        cacheable = getattr(model, "_llm_type", "") == "anthropic-chat"
        timeline: list[dict[str, Any]] = []
        totals = {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0}
        outcome: dict[str, Any] = {"text": ""}

        def record(step: dict[str, Any]) -> dict[str, Any]:
            step["n"] = sum(1 for e in timeline if e["kind"] == "model") + 1
            for k in totals:
                totals[k] += step.get(k, 0)
            timeline.append(step)
            return {"type": "model_call", **step}

        def system_message(extra: str) -> SystemMessage:
            text = system_text + extra
            if cacheable:  # the prompt is the same on every call of a conversation: let the provider cache it
                return SystemMessage([{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}])
            return SystemMessage(text)

        # ---------------------------------------------------------------------------- nodes
        def compact(state: GraphState) -> dict[str, Any]:
            msgs, n_hist = state["messages"], state["history_len"]
            live = msgs[state["keep_from"]:n_hist]
            if estimate_tokens(live) + len(state["summary"]) // 4 <= opts.context_budget or len(live) <= KEEP_RECENT:
                return {}
            old, upto = live[:-KEEP_RECENT], n_hist - KEEP_RECENT
            transcript = "\n".join(f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
                                   for m in old)
            prior = f"Earlier summary:\n{state['summary']}\n\n" if state["summary"] else ""
            t0 = time.monotonic()
            try:
                out = small.invoke([SystemMessage(SUMMARY_PROMPT), HumanMessage(prior + transcript)])
            except Exception as exc:
                raise LLMError(explain_error(exc, host)) from exc
            usage = normalize_usage(out)
            write = get_stream_writer()
            write(record({"kind": "model", "ms": int((time.monotonic() - t0) * 1000), **usage, "action": "summary",
                          "tools": []}))
            last_id = history[upto - 1].get("id") if 0 < upto <= len(history) else None
            write({"type": "compacted", "summary": str(out.text), "upto": last_id, "folded": len(old)})
            return {"summary": str(out.text), "keep_from": upto}

        def call_model(state: GraphState) -> dict[str, Any]:
            write = get_stream_writer()
            allow = state["calls_made"] < opts.max_tool_calls
            extra = f"\n\n{memory}" if memory else ""  # the person's own notes: the same on every call, so cacheable
            extra += f"\n\nEarlier in this conversation (summary):\n{state['summary']}" if state["summary"] else ""
            prompt = [system_message(extra), *state["messages"][state["keep_from"]:]]
            if not allow:
                prompt.append(HumanMessage(LIMIT_NUDGE))
            t0 = time.monotonic()
            acc: AIMessageChunk | None = None
            try:
                for chunk in bound.stream(prompt):
                    if piece := str(chunk.text):
                        write({"type": "delta", "text": piece})
                    acc = chunk if acc is None else acc + chunk  # type: ignore[assignment]
            except Exception as exc:
                raise LLMError(explain_error(exc, host)) from exc
            if acc is None:
                raise LLMError("The model returned nothing. Try again.")
            wants = bool(acc.tool_calls) and allow
            write(record({"kind": "model", "ms": int((time.monotonic() - t0) * 1000), **normalize_usage(acc),
                          "action": "tools" if wants else "answer",
                          "tools": [c["name"] for c in acc.tool_calls] if wants else []}))
            if not wants:
                outcome["text"] = str(acc.text)
                if was_cut_off(acc):  # hidden reasoning also counts toward the limit
                    outcome["text"] += (
                        f"\n\n*The answer was cut off: it reached the limit of {opts.max_output_tokens} tokens. "
                        "Raise “Longest answer” in Settings, or ask for a shorter answer.*")
            return {"messages": [AIMessage(content=acc.content, tool_calls=acc.tool_calls, id=acc.id)]
                    if wants else []}

        def seed(state: GraphState) -> dict[str, Any]:
            """The first search, made by the system instead of the model: it is almost always what the model would
            ask for, so the model's first (tool-asking) round trip is saved. The model then sees the results as if it
            had asked, and decides for itself whether it needs more."""
            call = {"id": "call_first", "name": "search_docs", "args": {"query": question.strip()}, "type": "tool_call"}
            return {"messages": [AIMessage(content="", tool_calls=[call])]}

        def after_compact(state: GraphState) -> str:
            fresh = state["history_len"] == 0 and not state["summary"]  # only the first message of a chat
            ok = self.cfg.first_search and fresh and "search_docs" in self._names(files)
            ask = len(question.split()) >= FIRST_MIN_WORDS and not SMALL_TALK.search(question)
            return "seed" if ok and ask else "model"

        def run_tools(state: GraphState) -> dict[str, Any]:
            write = get_stream_writer()
            last = state["messages"][-1]
            out: list[BaseMessage] = []
            made = state["calls_made"]
            for tc in getattr(last, "tool_calls", []):
                made += 1
                call = ToolCall(tc["id"] or f"call_{made}", tc["name"], dict(tc["args"]))
                write({"type": "tool", "id": call.id, "name": call.name, "input": call.input})
                t0 = time.monotonic()
                with credentials.using(creds or {}):
                    result, payload = self._run_tool(tools, call, refs, files)
                ms = int((time.monotonic() - t0) * 1000)
                ok = "error" not in result
                timeline.append({"kind": "tool", "id": call.id, "name": call.name, "ms": ms, "ok": ok})
                event = {"type": "tool_result", "id": call.id, "name": call.name, "ok": ok, "ms": ms,
                         "summary": summarize_result(call.name, result)}
                if call.name == "search_docs" and ok:
                    trace = search_trace(getattr(tools, "last_search", None))
                    if trace:
                        event["trace"] = trace
                write(event)
                out.append(ToolMessage(payload or json.dumps(result), tool_call_id=call.id,
                                       status="success" if ok else "error"))
            return {"messages": out, "calls_made": made}

        def after_model(state: GraphState) -> str:
            last = state["messages"][-1]
            asks = isinstance(last, AIMessage) and bool(last.tool_calls)
            return "tools" if asks and state["calls_made"] < opts.max_tool_calls else END

        graph = StateGraph(GraphState)
        graph.add_node("compact", compact)
        graph.add_node("model", call_model)
        graph.add_node("seed", seed)
        graph.add_node("tools", run_tools)
        graph.add_edge(START, "compact")
        graph.add_conditional_edges("compact", after_compact, {"seed": "seed", "model": "model"})
        graph.add_edge("seed", "tools")
        graph.add_conditional_edges("model", after_model, {"tools": "tools", END: END})
        graph.add_edge("tools", "model")
        app = graph.compile()

        past = [to_message(m) for m in history if m.get("text")]
        initial: GraphState = {"messages": [*past, HumanMessage(question + note)], "history_len": len(past),
                               "summary": summary, "keep_from": 0, "calls_made": 0}
        try:
            yield from app.stream(initial, {"recursion_limit": 2 * opts.max_tool_calls + 12}, stream_mode="custom")
        except LLMError as exc:
            yield {"type": "error", "message": str(exc)}
            return
        except Exception as exc:
            log.exception("the agent run failed")  # the person sees a short message; the traceback stays in the log
            yield {"type": "error", "message": explain_error(exc, host)}
            return
        text = outcome["text"]
        text, cited, mapping = renumber(text, refs.sources)
        attach_evidence(text, cited, {new: refs.texts[old] for old, new in mapping.items() if old in refs.texts})
        total_ms = int((time.monotonic() - started) * 1000)
        model_total = sum(e["ms"] for e in timeline if e["kind"] == "model")
        tool_total = sum(e["ms"] for e in timeline if e["kind"] == "tool")
        calls_made = sum(1 for e in timeline if e["kind"] == "tool")
        usage: dict[str, Any] = {**totals, "tool_calls": calls_made, "seconds": round(total_ms / 1000, 2),
                                 "total_ms": total_ms, "model_ms": model_total, "tool_ms": tool_total,
                                 "model_calls": sum(1 for e in timeline if e["kind"] == "model"), "timeline": timeline,
                                 "model": getattr(model, "model_name", None) or getattr(model, "model", "?"),
                                 "prompt": prompt_version}
        usage["cost_usd"] = cost_usd(totals, opts.price_in, opts.price_out)
        yield {"type": "final", "text": text, "sources": cited, "usage": usage,
               "mode": "answer"}

    def _no_model(self, started: float) -> Iterator[dict[str, Any]]:
        """Without a language model there is no agent to decide anything, so nothing is searched or guessed."""
        total_ms = int((time.monotonic() - started) * 1000)
        yield {"type": "delta", "text": NO_MODEL_REPLY}
        yield {"type": "final", "text": NO_MODEL_REPLY, "sources": [], "mode": "no_model",
               "usage": {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0,
                         "tool_calls": 0, "seconds": round(total_ms / 1000, 2), "total_ms": total_ms, "model_ms": 0,
                         "tool_ms": 0, "model_calls": 0, "timeline": [], "model": None, "prompt": None,
                         "cost_usd": None}}
