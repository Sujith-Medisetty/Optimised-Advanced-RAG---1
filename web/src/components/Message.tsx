import { AlertTriangle, Check, ChevronRight, Code2, FileText, FolderSearch, ListTree, Search, Sparkles, Table2, Wrench } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { memo, useMemo, useState, type ReactNode } from "react";
import Markdown, { defaultUrlTransform } from "react-markdown";
import remarkGfm from "remark-gfm";
import type { ChatMsg, Step } from "../types";
import { Badge, Spinner, cx, ease, fmtCost, fmtMs, fmtNum } from "../ui";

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

function Activity({ steps, live }: { steps: Step[]; live: boolean }) {
  const [open, setOpen] = useState(false);
  const show = open || live;
  if (!steps.length) return null;
  const total = steps.reduce((a, s) => a + (s.ms ?? 0), 0);
  return (
    <div className="mb-3">
      <button onClick={() => setOpen((o) => !o)} aria-expanded={show} className="flex items-center gap-1.5 text-xs text-muted hover:text-fg cursor-pointer transition-colors">
        <ChevronRight className={cx("size-3.5 transition-transform duration-200", show && "rotate-90")} />
        {live ? "Working…" : `${steps.length} step${steps.length > 1 ? "s" : ""}`}
        {!live && <span className="text-muted/70">· {fmtMs(total)}</span>}
      </button>
      <AnimatePresence initial={false}>
        {show && (
          <motion.ol initial={{ height: 0, opacity: 0 }} animate={{ height: "auto", opacity: 1 }} exit={{ height: 0, opacity: 0 }} transition={ease} className="overflow-hidden ml-1.5 border-l border-line pl-4 mt-2 space-y-2.5">
            {steps.map((s) => {
              const info = stepInfo(s);
              return (
                <motion.li key={s.id} initial={{ opacity: 0, x: -6 }} animate={{ opacity: 1, x: 0 }} transition={ease} className="text-[13px]">
                  <div className="flex items-center gap-2">
                    <span className="text-muted">{info.icon}</span><span>{info.label}</span>
                    {s.ok === undefined ? <Spinner className="size-3.5 text-muted" /> : s.ok ? <Check className="size-3.5 text-ok" /> : <AlertTriangle className="size-3.5 text-warn" />}
                    {s.ms !== undefined && <span className="text-muted text-xs tabular">{fmtMs(s.ms)}</span>}
                  </div>
                  {s.summary && <div className="text-xs text-muted mt-0.5 ml-5.5">{s.summary}</div>}
                  {info.detail && <div className="mt-1 ml-5.5 font-mono text-[11.5px] text-muted bg-surface2 rounded-md px-2 py-1 overflow-x-auto whitespace-pre">{info.detail}</div>}
                </motion.li>
              );
            })}
          </motion.ol>
        )}
      </AnimatePresence>
    </div>
  );
}

function UsageLine({ m }: { m: ChatMsg }) {
  const u = m.usage;
  if (!u || m.streaming) return null;
  const cost = fmtCost(u.cost_usd);
  const parts = [
    u.tool_calls ? `${u.tool_calls} tool call${u.tool_calls > 1 ? "s" : ""}` : null,
    u.input_tokens || u.output_tokens ? `${fmtNum(u.input_tokens)} in · ${fmtNum(u.output_tokens)} out tokens${u.cache_read_tokens ? ` (${fmtNum(u.cache_read_tokens)} cached)` : ""}` : null,
    `${u.seconds}s`, cost, u.model,
  ].filter(Boolean);
  return <div className="mt-3 text-[11.5px] text-muted flex flex-wrap gap-x-2 gap-y-1">{parts.map((p, i) => <span key={i}>{i > 0 && "· "}{p}</span>)}</div>;
}

export const Message = memo(function Message({ m, onCite }: { m: ChatMsg; onCite: (m: ChatMsg, n: number) => void }) {
  const text = useMemo(() => withCitations(m.text), [m.text]);
  if (m.role === "user") {
    return (
      <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={ease} className="flex justify-end">
        <div className="max-w-[85%] rounded-2xl rounded-br-md bg-surface2 px-4 py-2.5 text-[0.94rem] leading-relaxed whitespace-pre-wrap break-words">{m.text}</div>
      </motion.div>
    );
  }
  const cited = new Set((m.sources ?? []).map((s) => s.n));
  return (
    <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={ease} className="flex gap-3.5">
      <div className="size-7 rounded-lg bg-accent text-accentfg grid place-items-center shrink-0 mt-0.5"><Sparkles className="size-3.5" /></div>
      <div className="min-w-0 flex-1">
        <Activity steps={m.tools ?? []} live={!!m.streaming && !m.text} />
        {m.mode === "search_only" && <div className="mb-2"><Badge tone="warn">Search only · no language model configured</Badge></div>}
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
        <UsageLine m={m} />
      </div>
    </motion.div>
  );
});
