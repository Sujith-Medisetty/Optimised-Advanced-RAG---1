"""The chat agent: a bounded tool-use loop over the same Tools the MCP server exposes.

One question runs like this: the model may call tools (search, read, query, grep), each call runs as the CALLER
(so permissions apply exactly as everywhere else), the results come back numbered ("ref"), and the model answers
with [n] markers that the UI turns into source cards. The loop stops after `max_tool_calls` and forces an answer.

`LLM` is a small interface so the loop is tested with a scripted model and no network. Without an API key the
agent still works in search-only mode: it shows the best passages with their citations, and says it is not an answer.
"""

from __future__ import annotations

import inspect
import json
import re
import time
import types
import typing
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, Protocol

from rag.api.prompts import system_prompt
from rag.tools import Tools

TOOL_NAMES = ["search_docs", "get_chunk_context", "read_section", "get_document_outline", "read_file_range",
              "list_documents", "describe_table", "query_table", "query_tables", "glob_files", "grep_code",
              "read_code"]
CODE_TOOLS = {"glob_files", "grep_code", "read_code"}
MAX_TOOL_RESULT_CHARS = 14_000
MAX_HISTORY_TURNS = 16
SNIPPET_CHARS = 320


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
        fn = getattr(Tools, name)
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

    def ref(self, key: tuple[Any, ...], **info: Any) -> int:
        if key not in self.by_key:
            self.by_key[key] = self.next_n
            self.sources[self.next_n] = {"n": self.next_n, **info}
            self.next_n += 1
        return self.by_key[key]


def _snip(text: str | None) -> str:
    t = " ".join((text or "").split())
    return t if len(t) <= SNIPPET_CHARS else t[:SNIPPET_CHARS].rstrip() + "…"


def plain_passage(text: str) -> str:
    """A passage as readable prose: no heading markers, no table rules (used when there is no language model)."""
    keep = [ln.strip() for ln in text.splitlines()
            if ln.strip() and not ln.lstrip().startswith("#") and not re.fullmatch(r"\|[-| :]+\|", ln.strip())]
    return _snip(" ".join(keep).replace("|", " · "))


def annotate(tool: str, result: dict[str, Any], refs: Refs) -> dict[str, Any]:
    """Add "ref" numbers to the citable items of a tool result and register them as sources. Mutates `result`."""
    if "error" in result:
        return result
    if tool == "search_docs":
        for r in result.get("results", []):
            c = r["citation"]
            r.pop("context_before", None)  # keeps the model's input small; get_chunk_context gives neighbours
            r.pop("context_after", None)
            r["ref"] = refs.ref(("c", c["chunk_id"]), kind="doc", path=c["source_path"], title=c["doc_title"],
                                section=c["section"], page_start=c["page_start"], page_end=c["page_end"],
                                start_line=c["start_line"], end_line=c["end_line"], snippet=_snip(r["text"]),
                                chunk_id=c["chunk_id"])
    elif tool == "get_chunk_context":
        for c in result.get("chunks", []):
            c["ref"] = refs.ref(("c", c["chunk_id"]), kind="doc", path=result.get("source_path"),
                                title=None, section=c.get("section"), snippet=_snip(c["text"]),
                                chunk_id=c["chunk_id"])
    elif tool == "read_section":
        result["ref"] = refs.ref(("s", result["path"], result["section"]), kind="doc", path=result["path"],
                                 title=None, section=result["section"], snippet=_snip(result["text"]))
    elif tool in ("read_file_range", "read_code"):
        kind = "code" if tool == "read_code" else "doc"
        result["ref"] = refs.ref(("r", result["path"], result["start_line"], result["end_line"]), kind=kind,
                                 path=result["path"], title=None, section=None, start_line=result["start_line"],
                                 end_line=result["end_line"], snippet=_snip(result.get("text")))
    elif tool == "grep_code":
        for m in result.get("matches", []):
            m["ref"] = refs.ref(("g", m["path"], m["line"]), kind="code", path=m["path"], title=None, section=None,
                                start_line=m["line"], end_line=m["line"], snippet=_snip(m["text"]))
    elif tool in ("query_table", "query_tables", "describe_table"):
        label = "tables" if tool == "query_tables" else "path"
        result["ref"] = refs.ref(("t", tool, json.dumps(result.get(label), sort_keys=True, default=str),
                                  len(result.get("rows", []) or [])), kind="table",
                                 path=result.get("path") or ", ".join((result.get("tables") or {}).values()),
                                 title=None, section=None,
                                 snippet=_snip(json.dumps(result.get("rows") or result.get("sample"), default=str)))
    return result


def relativize(value: Any, root: str) -> Any:
    """Show uploads as `company/handbook.pdf`, not an absolute server path: shorter for the model, nothing leaked."""
    if isinstance(value, str):
        return value.replace(root, "")
    if isinstance(value, list):
        return [relativize(v, root) for v in value]
    if isinstance(value, dict):
        return {k: relativize(v, root) for k, v in value.items()}
    return value


def summarize_result(tool: str, result: dict[str, Any]) -> str:
    """One line for the UI's activity timeline."""
    if "error" in result:
        return str(result["error"])[:160]
    if tool == "search_docs":
        n = len(result.get("results", []))
        return "no relevant passages (abstained)" if result.get("abstained") or not n else f"{n} passages"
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


# ------------------------------------------------------------------------------------------ LLM
@dataclass
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class LLMTurn:
    text: str
    tool_calls: list[ToolCall]
    usage: dict[str, int]
    content: list[dict[str, Any]]  # what to send back as the assistant message


class LLMError(Exception):
    """A model call failed in a way worth showing the user (never contains a key)."""


class LLM(Protocol):
    def turn(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
             on_text: Callable[[str], None], allow_tools: bool) -> LLMTurn: ...


class AnthropicLLM:
    def __init__(self, api_key: str, model: str, max_tokens: int) -> None:
        import anthropic

        self._anthropic = anthropic
        self._client = anthropic.Anthropic(api_key=api_key, max_retries=2, timeout=90.0)
        self.model, self.max_tokens = model, max_tokens

    def turn(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
             on_text: Callable[[str], None], allow_tools: bool) -> LLMTurn:
        a = self._anthropic
        cached = [dict(t) for t in tools]
        if cached:
            cached[-1]["cache_control"] = {"type": "ephemeral"}  # tools + system are the same every turn: cache them
        kwargs: dict[str, Any] = {"tools": cached} if cached else {}
        if cached and not allow_tools:
            kwargs["tool_choice"] = {"type": "none"}
        try:
            with self._client.messages.stream(
                    model=self.model, max_tokens=self.max_tokens,
                    system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                    messages=messages, **kwargs) as stream:  # type: ignore[arg-type]
                for piece in stream.text_stream:
                    on_text(piece)
                final = stream.get_final_message()
        except a.AuthenticationError as exc:
            raise LLMError("The Anthropic API key was rejected. Check ANTHROPIC_API_KEY.") from exc
        except a.RateLimitError as exc:
            raise LLMError("The model is rate limited right now. Try again in a moment.") from exc
        except a.APIConnectionError as exc:
            raise LLMError("Could not reach the Anthropic API.") from exc
        except a.APIStatusError as exc:
            raise LLMError(f"The model API returned an error ({exc.status_code}).") from exc
        text = ""
        calls: list[ToolCall] = []
        content: list[dict[str, Any]] = []
        for b in final.content:
            if b.type == "text":
                text += b.text
                content.append({"type": "text", "text": b.text})
            elif b.type == "tool_use":
                calls.append(ToolCall(b.id, b.name, dict(b.input)))
                content.append({"type": "tool_use", "id": b.id, "name": b.name, "input": dict(b.input)})
        u = final.usage
        usage: dict[str, int] = {"input_tokens": u.input_tokens or 0, "output_tokens": u.output_tokens or 0,
                 "cache_read_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
                 "cache_write_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0}
        return LLMTurn(text, calls, usage, content)


# ------------------------------------------------------------------------------------------ agent
@dataclass
class AgentConfig:
    max_tool_calls: int = 12
    price_in: float | None = None
    price_out: float | None = None
    uploads_root: str = ""  # absolute prefix that is hidden from the model and the user (see relativize)
    code_enabled: bool = False


def cost_usd(usage: dict[str, int], price_in: float | None, price_out: float | None) -> float | None:
    if price_in is None or price_out is None:
        return None
    billed_in = (usage["input_tokens"] + usage.get("cache_write_tokens", 0) * 1.25
                 + usage.get("cache_read_tokens", 0) * 0.1)  # cached reads are billed at ~10%, writes at ~125%
    return round((billed_in * price_in + usage["output_tokens"] * price_out) / 1_000_000, 6)


class Agent:
    def __init__(self, llm: LLM | None, cfg: AgentConfig) -> None:
        self.llm, self.cfg = llm, cfg

    def _names(self) -> list[str]:
        return [n for n in TOOL_NAMES if self.cfg.code_enabled or n not in CODE_TOOLS]

    def _run_tool(self, tools: Tools, call: ToolCall, refs: Refs) -> tuple[dict[str, Any], str]:
        if call.name not in self._names():
            return {"error": f"unknown tool {call.name!r}"}, ""
        fn = getattr(tools, call.name)
        try:
            result = fn(**call.input)
        except TypeError as exc:  # the model sent wrong arguments
            return {"error": f"bad arguments: {exc}"}, ""
        result = relativize(result, self.cfg.uploads_root) if self.cfg.uploads_root else result
        annotate(call.name, result, refs)
        text = json.dumps(result, default=str, ensure_ascii=False)
        if len(text) > MAX_TOOL_RESULT_CHARS:
            text = text[:MAX_TOOL_RESULT_CHARS] + '… [result cut: narrow the request]'
        return result, text

    def run(self, question: str, history: list[dict[str, str]], tools: Tools, refs: Refs) -> Iterator[dict[str, Any]]:
        started = time.monotonic()
        if self.llm is None:
            yield from self._search_only(question, tools, refs, started)
            return
        system, prompt_version = system_prompt()
        messages: list[dict[str, Any]] = [{"role": m["role"], "content": m["text"]}
                                          for m in history[-MAX_HISTORY_TURNS * 2:]]
        messages.append({"role": "user", "content": question})
        totals = {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0}
        specs = tool_specs(self._names())
        calls_made = 0
        text = ""
        timeline: list[dict[str, Any]] = []  # every model call and tool call of this turn, in order, with its time
        try:
            while True:
                buffer: list[str] = []
                allow = calls_made < self.cfg.max_tool_calls
                t_model = time.monotonic()
                turn = self.llm.turn(system, messages, specs, buffer.append, allow)
                model_ms = int((time.monotonic() - t_model) * 1000)
                for k in totals:
                    totals[k] += turn.usage.get(k, 0)
                wants_tools = bool(turn.tool_calls) and allow
                step = {"kind": "model", "n": sum(1 for e in timeline if e["kind"] == "model") + 1, "ms": model_ms,
                        **{k: turn.usage.get(k, 0) for k in totals},
                        "action": "tools" if wants_tools else "answer",
                        "tools": [c.name for c in turn.tool_calls] if wants_tools else []}
                timeline.append(step)
                yield {"type": "model_call", **step}
                for piece in buffer:
                    yield {"type": "delta", "text": piece}
                if not turn.tool_calls or not allow:
                    text = turn.text
                    break
                messages.append({"role": "assistant", "content": turn.content})
                results = []
                for call in turn.tool_calls:
                    calls_made += 1
                    yield {"type": "tool", "id": call.id, "name": call.name, "input": call.input}
                    t0 = time.monotonic()
                    result, payload = self._run_tool(tools, call, refs)
                    ms = int((time.monotonic() - t0) * 1000)
                    ok = "error" not in result
                    timeline.append({"kind": "tool", "id": call.id, "name": call.name, "ms": ms, "ok": ok})
                    yield {"type": "tool_result", "id": call.id, "name": call.name, "ok": ok, "ms": ms,
                           "summary": summarize_result(call.name, result)}
                    results.append({"type": "tool_result", "tool_use_id": call.id, "is_error": not ok,
                                    "content": payload or json.dumps(result)})
                messages.append({"role": "user", "content": results})
        except LLMError as exc:
            yield {"type": "error", "message": str(exc)}
            return
        used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)} & set(refs.sources))
        total_ms = int((time.monotonic() - started) * 1000)
        model_total = sum(e["ms"] for e in timeline if e["kind"] == "model")
        tool_total = sum(e["ms"] for e in timeline if e["kind"] == "tool")
        usage: dict[str, Any] = {**totals, "tool_calls": calls_made, "seconds": round(total_ms / 1000, 2),
                                 "total_ms": total_ms, "model_ms": model_total, "tool_ms": tool_total,
                                 "model_calls": sum(1 for e in timeline if e["kind"] == "model"), "timeline": timeline,
                                 "model": getattr(self.llm, "model", "?"), "prompt": prompt_version}
        usage["cost_usd"] = cost_usd(totals, self.cfg.price_in, self.cfg.price_out)
        yield {"type": "final", "text": text, "sources": [refs.sources[n] for n in used], "usage": usage,
               "mode": "answer"}

    def _search_only(self, question: str, tools: Tools, refs: Refs, started: float) -> Iterator[dict[str, Any]]:
        call = ToolCall("local-1", "search_docs", {"query": question, "top_k": 5})
        yield {"type": "tool", "id": call.id, "name": call.name, "input": call.input}
        t0 = time.monotonic()
        result, _ = self._run_tool(tools, call, refs)
        t_end = time.monotonic()
        yield {"type": "tool_result", "id": call.id, "name": call.name, "ok": "error" not in result,
               "ms": int((t_end - t0) * 1000), "summary": summarize_result(call.name, result)}
        hits = result.get("results", [])
        if "error" in result:
            yield {"type": "error", "message": str(result["error"])}
            return
        if not hits:
            text = "I could not find anything relevant in the documents you can access."
        else:
            lines = ["No language model is configured, so these are the best matching passages, not an answer:", ""]
            for h in hits:
                c = h["citation"]
                last = c["section"].split(" > ")[-1] if c["section"] else ""
                where = " › ".join(x for x in (c["doc_title"], last) if x)
                lines.append(f"- **{where}**: {plain_passage(h['text'])} [{h['ref']}]")
            text = "\n".join(lines)
        used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)} & set(refs.sources))
        yield {"type": "delta", "text": text}
        total_ms = int((time.monotonic() - started) * 1000)
        tool_ms = int((t_end - t0) * 1000)
        yield {"type": "final", "text": text, "sources": [refs.sources[n] for n in used], "mode": "search_only",
               "usage": {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0,
                         "tool_calls": 1, "seconds": round(total_ms / 1000, 2), "total_ms": total_ms, "model_ms": 0,
                         "tool_ms": tool_ms, "model_calls": 0,
                         "timeline": [{"kind": "tool", "id": call.id, "name": call.name, "ms": tool_ms, "ok": True}],
                         "model": None, "prompt": None, "cost_usd": None}}
