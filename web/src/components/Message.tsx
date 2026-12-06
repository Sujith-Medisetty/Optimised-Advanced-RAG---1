import { AlertTriangle, Check, ChevronRight, RefreshCw, Code2, FileText, Paperclip, FolderSearch, ListTree, Search, Sparkles, Table2, Wrench } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { memo, useMemo, useState, type ReactNode } from "react";
import Markdown, { defaultUrlTransform } from "react-markdown";
import remarkGfm from "remark-gfm";
import type { ChatMsg, FailedFile, Step, TimelineItem } from "../types";
import { Badge, Button, Spinner, cx, ease, fmtCost, fmtMs, fmtNum } from "../ui";

/** `[3]` becomes a link with our own scheme, which the renderer turns into a citation chip. Code is left alone. */
function withCitations(text: string) {
  return text.split(/(```[\s\S]*?```|`[^`\n]*`)/g).map((part, i) => (i % 2 ? part : part.replace(/\[(\d{1,3})\]/g, "[$1](cite:$1)"))).join("");
}

function stepInfo(s: Step): { icon: ReactNode; label: string; detail?: string } {
  const i = s.input as Record<string, string | number | string[] | undefined>;
  const q = (v: unknown) => (typeof v === "string" ? `“${v.length > 60 ? v.slice(0, 60) + "…" : v}”` : "");
  const lines = i.start_line ? ` lines ${i.start_line}–${i.end_line ?? ""}` : "";
  const ic = "size-3.5";
  switch (s.name) {
    case "search_docs": return { icon: <Search className={ic} />, label: `Searched documents for ${q(i.query)}` };
    case "get_chunk_context": return { icon: <FileText className={ic} />, label: "Read the text around a passage" };
    case "read_section": return { icon: <FileText className={ic} />, label: `Read section ${q(i.section)}`, detail: String(i.path ?? "") };
    case "get_document_outline": return { icon: <ListTree className={ic} />, label: "Looked at a document’s outline", detail: String(i.path ?? "") };
    case "read_file_range": return { icon: <FileText className={ic} />, label: `Read${lines || " a file"}`, detail: String(i.path ?? "") };
    case "list_documents": return { icon: <ListTree className={ic} />, label: "Listed documents" };
    case "describe_table": return { icon: <Table2 className={ic} />, label: "Inspected a table", detail: String(i.path ?? "") };
    case "query_table": return { icon: <Table2 className={ic} />, label: "Ran a query on a table", detail: String(i.sql ?? "") };
    case "query_tables": return { icon: <Table2 className={ic} />, label: `Joined ${(i.files as string[] | undefined)?.length ?? "several"} tables`, detail: String(i.sql ?? "") };
    case "glob_files": return { icon: <FolderSearch className={ic} />, label: `Found files matching ${q(i.pattern)}` };
    case "grep_code": return { icon: <Code2 className={ic} />, label: `Searched code for ${q(i.pattern)}` };
    case "read_code": return { icon: <Code2 className={ic} />, label: `Read code${lines}`, detail: String(i.path ?? "") };
    default: return { icon: <Wrench className={ic} />, label: s.name };
  }
}

const tok = (n: number) => fmtNum(n);
/** What the model read for one call: new text plus anything served from the prompt cache. */
const promptTokens = (x: { input_tokens: number; cache_read_tokens?: number; cache_write_tokens?: number }) =>
  x.input_tokens + (x.cache_read_tokens ?? 0) + (x.cache_write_tokens ?? 0);

/** The turn laid out in the order it happened: each model call and each tool call, with its time and tokens. */
function Timeline({ m, open, live }: { m: ChatMsg; open: boolean; live: boolean }) {
  const items: TimelineItem[] = m.usage?.timeline ?? m.timeline ?? (m.tools ?? []).map((t) => ({ kind: "tool" as const, id: t.id, name: t.name, ms: t.ms, ok: t.ok }));
  const tools = new Map((m.tools ?? []).map((t) => [t.id, t]));
  const total = m.usage?.total_ms ?? items.reduce((a, t) => a + (t.ms ?? 0), 0);
  if (!items.length) return null;
  const barItems = items.filter((t) => (t.ms ?? 0) > 0);
  return (
    <AnimatePresence initial={false}>
      {open && (
        <motion.div initial={{ height: 0, opacity: 0 }} animate={{ height: "auto", opacity: 1 }} exit={{ height: 0, opacity: 0 }} transition={ease} className="overflow-hidden">
          <div className="mt-2.5 mb-3 rounded-xl border border-line bg-surface p-3.5">
            {!live && total > 0 && (
              <div className="mb-3.5">
                <div className="flex h-2 rounded-full overflow-hidden bg-surface2 gap-px" role="img" aria-label="Share of time: model calls and tool calls">
                  {barItems.map((t, i) => <motion.div key={i} initial={{ flexGrow: 0 }} animate={{ flexGrow: t.ms }} transition={{ duration: 0.5, delay: i * 0.04 }} className={cx("min-w-[3px]", t.kind === "model" ? "bg-accent" : "bg-ok")} title={`${t.kind === "model" ? `Model call ${t.n}` : t.name}: ${fmtMs(t.ms)}`} />)}
                </div>
                <div className="flex gap-4 mt-1.5 text-[11px] text-muted"><span className="inline-flex items-center gap-1.5"><i className="size-2 rounded-sm bg-accent" />Model {fmtMs(m.usage?.model_ms)}</span><span className="inline-flex items-center gap-1.5"><i className="size-2 rounded-sm bg-ok" />Tools {fmtMs(m.usage?.tool_ms)}</span></div>
              </div>
            )}
            <ol className="space-y-2.5">
              {items.map((t, i) => {
                if (t.kind === "model") {
                  return (
                    <motion.li key={`m${t.n}`} initial={{ opacity: 0, x: -6 }} animate={{ opacity: 1, x: 0 }} transition={ease} className="text-[13px]">
                      <div className="flex items-start gap-2.5">
                        <span className="size-5 rounded-md bg-accentsoft text-accent grid place-items-center shrink-0 mt-px"><Sparkles className="size-3" /></span>
                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-x-2"><span className="font-medium">Model call {t.n}</span><span className="text-muted">{t.action === "answer" ? "wrote the answer" : t.action === "summary" ? "summarised the earlier chat" : `chose ${t.tools.length > 1 ? `${t.tools.length} tools` : "a tool"}`}</span><span className="tabular text-muted ml-auto">{fmtMs(t.ms)}</span></div>
                          <div className="text-[11.5px] text-muted tabular mt-0.5">
                            read {tok(promptTokens(t))} tokens{t.cache_read_tokens ? ` (${tok(t.cache_read_tokens)} from cache)` : ""} · wrote {tok(t.output_tokens)}
                          </div>
                        </div>
                      </div>
                    </motion.li>
                  );
                }
                const info = tools.get(t.id);
                const meta = info ? stepInfo(info) : { icon: <Wrench className="size-3.5" />, label: t.name, detail: undefined };
                return (
                  <motion.li key={`t${t.id}${i}`} initial={{ opacity: 0, x: -6 }} animate={{ opacity: 1, x: 0 }} transition={ease} className="text-[13px] ml-[30px] pl-3 border-l border-line">
                    <div className="flex items-center gap-2"><span className="text-muted">{meta.icon}</span><span className="min-w-0 truncate">{meta.label}</span>
                      {t.ok === undefined ? <Spinner className="size-3.5 text-muted" /> : t.ok ? <Check className="size-3.5 text-ok shrink-0" /> : <AlertTriangle className="size-3.5 text-warn shrink-0" />}
                      {t.ms !== undefined && <span className="tabular text-muted text-xs ml-auto shrink-0">{fmtMs(t.ms)}</span>}</div>
                    {info?.summary && <div className="text-xs text-muted mt-0.5 ml-5.5">{info.summary}</div>}
                    {meta.detail && <div className="mt-1 ml-5.5 font-mono text-[11.5px] text-muted bg-surface2 rounded-md px-2 py-1 overflow-x-auto whitespace-pre">{meta.detail}</div>}
                  </motion.li>
                );
              })}
            </ol>
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}

function Stat({ label, value, sub, i }: { label: string; value: string; sub?: string; i: number }) {
  return (
    <motion.div initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ ...ease, delay: i * 0.05 }} className="rounded-xl border border-line bg-surface px-3 py-2 min-w-[104px] flex-1 first:flex-[1.5] first:min-w-[170px]">
      <div className="text-[11px] text-muted">{label}</div>
      <div className="text-[15px] font-semibold tabular leading-tight mt-0.5">{value}</div>
      {sub && <div className="text-[11px] text-muted tabular mt-0.5 leading-snug">{sub}</div>}
    </motion.div>
  );
}

/** One glance at what the turn cost: time, tokens read and written, money. Works for single answers and long agent runs alike. */
function TurnSummary({ m, open, toggle }: { m: ChatMsg; open: boolean; toggle: () => void }) {
  const u = m.usage;
  if (!u || m.streaming) return null;
  const total = u.total_ms ?? Math.round(u.seconds * 1000);
  const read = promptTokens(u);
  const cached = u.cache_read_tokens ?? 0;
  const calls = u.model_calls ?? 0;
  const cost = fmtCost(u.cost_usd);
  const steps = u.timeline?.length ?? 0;
  return (
    <div className="mt-4">
      <div className="flex flex-wrap gap-2">
        <Stat i={0} label="Time" value={fmtMs(total)} sub={u.model_ms !== undefined ? `model ${fmtMs(u.model_ms)} · tools ${fmtMs(u.tool_ms)}` : undefined} />
        {calls > 0 ? (
          <>
            <Stat i={1} label="Input tokens" value={tok(read)} sub={cached ? `${tok(cached)} from cache` : "read by the model"} />
            <Stat i={2} label="Output tokens" value={tok(u.output_tokens)} sub="written by the model" />
          </>
        ) : <Stat i={1} label="Tokens" value="0" sub="no model was used" />}
        {cost && <Stat i={3} label="Cost" value={cost} sub={calls > 1 ? `over ${calls} model calls` : undefined} />}
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11.5px] text-muted">
        {steps > 0 && <button onClick={toggle} aria-expanded={open} className="inline-flex items-center gap-1 hover:text-fg cursor-pointer transition-colors"><ChevronRight className={cx("size-3.5 transition-transform duration-200", open && "rotate-90")} />{open ? "Hide" : "Show"} every step ({calls ? `${calls} model call${calls > 1 ? "s" : ""}, ` : ""}{u.tool_calls} tool call{u.tool_calls === 1 ? "" : "s"})</button>}
        {u.model && <span>{u.model}</span>}{u.prompt && <span>prompt {u.prompt}</span>}
      </div>
    </div>
  );
}

export const Message = memo(function Message({ m, onCite, onRetry }: { m: ChatMsg; onCite: (m: ChatMsg, n: number) => void; onRetry: (f: FailedFile) => void }) {
  const text = useMemo(() => withCitations(m.text), [m.text]);
  const [openSteps, setOpenSteps] = useState(false);
  const live = !!m.streaming;
  const modelCalls = (m.timeline ?? []).filter((t) => t.kind === "model").length;
  if (m.role === "user") {
    return (
      <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={ease} className="flex justify-end">
        <div className="max-w-[85%]">
          {!!m.attachments?.length && <div className="flex flex-wrap justify-end gap-1.5 mb-1.5">{m.attachments.map((a, i) => <span key={a.id || i} className="inline-flex items-center gap-1.5 rounded-lg border border-line bg-surface px-2 h-6 text-xs max-w-[220px]"><Paperclip className="size-3 text-muted shrink-0" /><span className="truncate">{a.filename}</span></span>)}</div>}
          <div className="rounded-2xl rounded-br-md bg-surface2 px-4 py-2.5 text-[0.94rem] leading-relaxed whitespace-pre-wrap break-words w-fit ml-auto">{m.text}</div>
        </div>
      </motion.div>
    );
  }
  const cited = new Set((m.sources ?? []).map((s) => s.n));
  return (
    <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={ease} className="flex gap-3.5">
      <div className="size-7 rounded-lg bg-accent text-accentfg grid place-items-center shrink-0 mt-0.5"><Sparkles className="size-3.5" /></div>
      <div className="min-w-0 flex-1">
        {live && m.note && !m.text && (m.timeline?.length ?? 0) === 0 && <div className="mb-1 inline-flex items-center gap-1.5 text-xs text-muted"><Spinner className="size-3.5" />{m.note}</div>}
        {live && (m.timeline?.length ?? 0) > 0 && (
          <div className="mb-1 inline-flex items-center gap-1.5 text-xs text-muted"><Spinner className="size-3.5" />Working…{modelCalls > 0 && <span className="tabular">{modelCalls} model call{modelCalls > 1 ? "s" : ""} so far</span>}</div>
        )}
        <Timeline m={m} open={live ? (m.timeline?.length ?? 0) > 0 : openSteps} live={live} />
        {m.mode === "no_model" && <div className="mb-2"><Badge tone="warn">No language model connected</Badge></div>}
        {!m.streaming && (m.pending?.length ?? 0) > 0 && <div className="mb-2 flex gap-2 items-start rounded-xl bg-warnsoft text-warn px-3.5 py-2.5 text-sm"><Spinner className="size-3.5 mt-1 shrink-0" /><span><span className="font-medium">Still being read: </span>{m.pending!.map((f) => f.filename).join(", ")}. This answer does not include {m.pending!.length > 1 ? "them" : "it"} yet. Ask again when {m.pending!.length > 1 ? "they are" : "it is"} ready.</span></div>}
        {(m.failedFiles?.length ?? 0) > 0 && <div className="mb-2 space-y-1.5">{m.failedFiles!.map((f) => (
          <div key={f.id} role="alert" className="flex flex-wrap gap-2 items-start rounded-xl bg-badsoft text-bad px-3.5 py-2.5 text-sm"><AlertTriangle className="size-4 mt-0.5 shrink-0" />
            <span className="min-w-0 flex-1"><span className="font-medium">{f.filename} could not be read.</span> {f.note}</span>
            {f.can_retry && (f.retried ? <Badge tone="accent">Trying again…</Badge> : <Button size="sm" onClick={() => onRetry(f)}><RefreshCw className="size-3.5" /> Retry</Button>)}
          </div>))}</div>}
        {m.error && <div role="alert" className="flex gap-2 items-start rounded-xl bg-badsoft text-bad px-3.5 py-2.5 text-sm"><AlertTriangle className="size-4 mt-0.5 shrink-0" />{m.error}</div>}
        {m.text ? (
          <div className="prose-answer">
            <Markdown remarkPlugins={[remarkGfm]} urlTransform={(u) => (u.startsWith("cite:") ? u : defaultUrlTransform(u))}
              components={{
                a: ({ href, children }) => {
                  if (href?.startsWith("cite:")) {
                    const n = Number(href.slice(5));
                    const known = cited.has(n) || m.streaming;
                    return (
                      <button onClick={() => onCite(m, n)} disabled={!known} title={`Source ${n}`}
                        className={cx("align-baseline mx-0.5 inline-grid place-items-center min-w-[1.3rem] h-[1.3rem] px-1 rounded-md text-[11px] font-semibold no-underline cursor-pointer transition-all duration-150",
                          known ? "bg-accentsoft text-accent hover:bg-accent hover:text-accentfg hover:-translate-y-px" : "bg-surface2 text-muted cursor-default")}>{children}</button>
                    );
                  }
                  return <a href={href} target="_blank" rel="noreferrer noopener">{children}</a>;
                },
              }}>{text}</Markdown>
          </div>
        ) : m.streaming && !m.error ? (
          <div className="flex gap-1 py-2" aria-label="Thinking"><span className="dot" /><span className="dot" /><span className="dot" /></div>
        ) : null}
        {!!m.sources?.length && !m.streaming && (
          <div className="mt-3.5 flex flex-wrap gap-1.5">
            {m.sources.map((s, i) => (
              <motion.button key={s.n} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ ...ease, delay: i * 0.04 }} onClick={() => onCite(m, s.n)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-line bg-surface hover:bg-surface2 hover:border-linestrong px-2 py-1 text-xs cursor-pointer max-w-full transition-colors">
                <span className="grid place-items-center size-4 rounded bg-accentsoft text-accent text-[10px] font-semibold">{s.n}</span>
                <span className="truncate max-w-[220px]">{s.path.split("/").pop()}</span>
                {s.start_line ? <span className="text-muted">:{s.start_line}</span> : s.page_start ? <span className="text-muted">p.{s.page_start}</span> : null}
              </motion.button>
            ))}
          </div>
        )}
        <TurnSummary m={m} open={openSteps} toggle={() => setOpenSteps((o) => !o)} />
      </div>
    </motion.div>
  );
});
