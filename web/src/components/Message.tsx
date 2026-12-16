import { AlertTriangle, BookMarked, Check, ChevronRight, RefreshCw, FileText, Paperclip, ListTree, Search, Sparkles, Table2, ThumbsDown, ThumbsUp, Wrench } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { memo, useEffect, useMemo, useState, type ReactNode } from "react";
import Markdown, { defaultUrlTransform } from "react-markdown";
import remarkGfm from "remark-gfm";
import { api, errText } from "../api";
import type { ChatMsg, FailedFile, SearchTrace, Step, TimelineItem, Usage } from "../types";
import { Badge, Button, Spinner, cx, ease, fmtCost, fmtMs, fmtNum, replacing, useToast } from "../ui";

/** `[3]` becomes a link with our own scheme, which the renderer turns into a citation chip. Code is left alone. */
function withCitations(text: string) {
  return text.split(/(```[\s\S]*?```|`[^`\n]*`)/g).map((part, i) => (i % 2 ? part : part.replace(/\[(\d{1,3})\]/g, "[$1](cite:$1)"))).join("");
}

function stepInfo(s: Step): { icon: ReactNode; label: string } {
  const i = s.input as Record<string, string | number | string[] | undefined>;
  const q = (v: unknown) => (typeof v === "string" ? `“${v.length > 60 ? v.slice(0, 60) + "…" : v}”` : "");
  const lines = i.start_line ? ` lines ${i.start_line}–${i.end_line ?? ""}` : "";
  const ic = "size-3.5";
  switch (s.name) {
    case "search_docs": return { icon: <Search className={ic} />, label: `Searched documents for ${q(i.query)}` };
    case "get_chunk_context": return { icon: <FileText className={ic} />, label: "Read the text around a passage" };
    case "read_section": return { icon: <FileText className={ic} />, label: `Read section ${q(i.section)}` };
    case "get_document_outline": return { icon: <ListTree className={ic} />, label: "Looked at a document’s outline" };
    case "read_file_range": return { icon: <FileText className={ic} />, label: `Read${lines || " a file"}` };
    case "list_documents": return { icon: <ListTree className={ic} />, label: "Listed documents" };
    case "describe_table": return { icon: <Table2 className={ic} />, label: "Inspected a table" };
    case "query_table": return { icon: <Table2 className={ic} />, label: "Ran a query on a table" };
    case "query_tables": return { icon: <Table2 className={ic} />, label: `Joined ${(i.files as string[] | undefined)?.length ?? "several"} tables` };
    default: return { icon: <Wrench className={ic} />, label: s.name };
  }
}

const tok = (n: number) => fmtNum(n);
/** What the model read for one call: new text plus anything served from the prompt cache. */
const promptTokens = (x: { input_tokens: number; cache_read_tokens?: number; cache_write_tokens?: number }) =>
  x.input_tokens + (x.cache_read_tokens ?? 0) + (x.cache_write_tokens ?? 0);

/** The call as the model wrote it, with every input: search_docs(query="…", top_k=6). */
const callText = (s: Step) => `${s.name}(${Object.entries(s.input).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(", ")})`;

const rank = (n?: number | null) => (n ? `#${n}` : "–");

/** Where each passage ranked in the two searches that run side by side, and what the reranker made of it. */
function SearchTraceView({ t }: { t: SearchTrace }) {
  return (
    <div className="mt-1.5 ml-5.5 rounded-lg border border-line bg-surface2/50 p-2.5 text-xs">
      <div className="text-muted leading-relaxed">
        <span className="text-fg">Keyword search</span> (BM25, exact words) found {t.keyword} · <span className="text-fg">Meaning search</span> (vector similarity) found {t.meaning} · merged into {t.merged} by rank · {t.reranked ? "reranked by a model that reads each passage with the question" : "not reranked"}
      </div>
      {t.notes?.map((n, i) => <div key={i} className="mt-1 text-warn">{n}</div>)}
      <div className="mt-2 overflow-x-auto">
        <table className="w-full tabular text-left">
          <thead className="text-muted"><tr><th className="font-normal pr-3">Passage returned</th><th className="font-normal pr-3">Keyword rank</th><th className="font-normal pr-3">Meaning rank</th><th className="font-normal">Reranker</th></tr></thead>
          <tbody>
            {t.rows.map((r, i) => (
              <tr key={i} className="border-t border-line align-top">
                <td className="py-1 pr-3 max-w-[300px] truncate" title={r.section}>{r.page ? `p.${r.page} · ` : ""}{r.section || "(no section)"}</td>
                <td className="py-1 pr-3">{rank(r.keyword)}</td><td className="py-1 pr-3">{rank(r.meaning)}</td>
                <td className="py-1">{r.rerank != null ? r.rerank.toFixed(2) : "–"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="mt-1.5 text-muted">#1 is the best match in that search; “–” means the passage was not among its top candidates. The reranker score (0 to 1) decides the final order.</div>
    </div>
  );
}

/** One tool call: what it is, its exact input, and for searches how the passages were found. */
function ToolRow({ info, ms, ok, meta }: { info?: Step; ms?: number; ok?: boolean; meta: { icon: ReactNode; label: string } }) {
  const [open, setOpen] = useState(false);
  const trace = info?.trace;
  return (
    <>
      <div className="flex items-center gap-2"><span className="text-muted">{meta.icon}</span><span className="min-w-0 truncate">{meta.label}</span>
        {ok === undefined ? <Spinner className="size-3.5 text-muted" /> : ok ? <Check className="size-3.5 text-ok shrink-0" /> : <AlertTriangle className="size-3.5 text-warn shrink-0" />}
        {ms !== undefined && <span className="tabular text-muted text-xs ml-auto shrink-0">{fmtMs(ms)}</span>}</div>
      {info?.summary && <div className="text-xs text-muted mt-0.5 ml-5.5">{info.summary}</div>}
      {info && <div className="mt-1 ml-5.5 font-mono text-xs text-muted bg-surface2 rounded-md px-2 py-1 overflow-x-auto whitespace-pre-wrap break-all">{callText(info)}</div>}
      {trace && (
        <>
          <button onClick={() => setOpen((o) => !o)} aria-expanded={open} className="mt-1 ml-5.5 inline-flex items-center gap-1 text-xs text-muted hover:text-fg cursor-pointer transition-colors">
            <ChevronRight className={cx("size-3 transition-transform duration-200", open && "rotate-90")} />{open ? "Hide" : "Show"} how these passages were found
          </button>
          {open && <SearchTraceView t={trace} />}
        </>
      )}
    </>
  );
}

/** The turn laid out in the order it happened: each model call and each tool call, with its time and tokens. */
function checkedCitations(c: Usage["citation_check"]): string {
  if (!c || c.error) return "checked the citations (no change)";
  return c.removed ? `checked the citations: took out ${c.removed} that did not back their sentence` : "checked the citations: all back their sentence";
}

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
                          <div className="flex flex-wrap items-center gap-x-2"><span className="font-medium">Model call {t.n}</span><span className="text-muted">{t.action === "answer" ? "wrote the answer" : t.action === "summary" ? "summarised the earlier chat" : t.action === "citation check" ? checkedCitations(m.usage?.citation_check) : `chose ${t.tools.length > 1 ? `${t.tools.length} tools` : "a tool"}`}</span><span className="tabular text-muted ml-auto">{fmtMs(t.ms)}</span></div>
                          <div className="text-xs text-muted tabular mt-0.5">
                            in view {tok(promptTokens(t))}{t.cache_read_tokens ? ` (${tok(t.cache_read_tokens)} cached)` : ""} · new {tok(t.input_tokens + (t.cache_write_tokens ?? 0))} · wrote {tok(t.output_tokens)}
                          </div>
                        </div>
                      </div>
                    </motion.li>
                  );
                }
                const info = tools.get(t.id);
                const meta = info ? stepInfo(info) : { icon: <Wrench className="size-3.5" />, label: t.name };
                return (
                  <motion.li key={`t${t.id}${i}`} initial={{ opacity: 0, x: -6 }} animate={{ opacity: 1, x: 0 }} transition={ease} className="text-[13px] ml-[30px] pl-3 border-l border-line">
                    <ToolRow info={info} ms={t.ms} ok={t.ok} meta={meta} />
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
  const calls = u.model_calls ?? 0;
  const models = (u.timeline ?? []).filter((t): t is Extract<TimelineItem, { kind: "model" }> => t.kind === "model");
  // New text the model read for the first time this turn (the question's own searches and passages)...
  const fresh = u.input_tokens + (u.cache_write_tokens ?? 0);
  // ...while every later step re-reads what came before it. Those repeats come from the cache and are not new reading.
  const cached = u.cache_read_tokens ?? 0;
  const peak = models.length ? Math.max(...models.map(promptTokens)) : fresh + cached;
  const started = models.length ? promptTokens(models[0]) : 0;
  // what the turn cost: the model's price plus Voyage (search and rerank), each shown only when its price is known
  const modelCost = u.cost_usd ?? null, voyageCost = u.voyage_cost_usd ?? null;
  const cost = modelCost == null && voyageCost == null ? null : fmtCost((modelCost ?? 0) + (voyageCost ?? 0));
  const costParts = [modelCost != null ? `model ${fmtCost(modelCost)}` : null, voyageCost != null ? `search ${fmtCost(voyageCost)}` : null].filter(Boolean).join(" + ");
  const steps = u.timeline?.length ?? 0;
  return (
    <div className="mt-4">
      <div className="flex flex-wrap gap-2">
        <Stat i={0} label="Time" value={fmtMs(total)} sub={u.model_ms !== undefined ? `model ${fmtMs(u.model_ms)} · tools ${fmtMs(u.tool_ms)}` : undefined} />
        {calls > 0 ? (
          <>
            <Stat i={1} label="Tokens in" value={tok(fresh)} sub={cached ? `+ ${tok(cached)} re-read from cache` : "new tokens read"} />
            <Stat i={2} label="Tokens out" value={tok(u.output_tokens)} sub="written by the model" />
            {models.length > 0 && <Stat i={3} label="Context" value={tok(peak)} sub={`started at ${tok(started)} (instructions + earlier chat)`} />}
          </>
        ) : <Stat i={1} label="Tokens" value="0" sub="no model was used" />}
        {cost && <Stat i={4} label="Cost" value={cost} sub={costParts + (calls > 1 ? ` · ${calls} model calls` : "")} />}
      </div>
      {u.cost_alert && <div role="status" className="mt-2 text-xs text-warn">This answer cost {fmtCost(u.cost_alert.cost)}, more than your {fmtCost(u.cost_alert.limit)} limit (Settings → Cost display). The activity below shows which steps used the most.</div>}
      <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted">
        {steps > 0 && <button onClick={toggle} aria-expanded={open} className="inline-flex items-center gap-1 hover:text-fg cursor-pointer transition-colors"><ChevronRight className={cx("size-3.5 transition-transform duration-200", open && "rotate-90")} />{open ? "Hide" : "Show"} every step ({calls ? `${calls} model call${calls > 1 ? "s" : ""}, ` : ""}{u.tool_calls} tool call{u.tool_calls === 1 ? "" : "s"})</button>}
        {u.model && <span>{u.model}</span>}{u.prompt && <span>prompt {u.prompt}</span>}
      </div>
    </div>
  );
}

/** Seconds since a live answer last moved (new words, a step started or finished), once that reaches 20; else 0. A
 *  slow model reply showed only the three dots for minutes and looked like a hang (the app waits up to 90 s for each
 *  try and tries twice more), so the person is told what is happening and that Stop works. */
function useSilence(live: boolean, activity: string) {
  const [quiet, setQuiet] = useState(0);
  useEffect(() => {
    setQuiet(0);
    if (!live) return;
    const since = Date.now();
    const t = setInterval(() => { const s = Math.floor((Date.now() - since) / 1000); setQuiet(s >= 20 ? s : 0); }, 5000);
    return () => clearInterval(t);
  }, [live, activity]);
  return quiet;
}

// memo: typing in the composer redraws no message, as long as onCite and onRetry stay the same functions (Chat)
export const Message = memo(function Message({ m, onCite, onRetry, onRate }: { m: ChatMsg; onCite: (m: ChatMsg, n: number) => void; onRetry: (msgId: string, f: FailedFile) => void; onRate: (msgId: string, savedId: number, good: boolean | null) => void }) {
  const text = useMemo(() => withCitations(m.text), [m.text]);
  const [openSteps, setOpenSteps] = useState(false);
  const live = !!m.streaming;
  const modelCalls = (m.timeline ?? []).filter((t) => t.kind === "model").length;
  const lastStep = m.timeline?.[m.timeline.length - 1];
  const quiet = useSilence(live && !m.error, `${m.text.length}|${m.timeline?.length ?? 0}|${(m.tools ?? []).filter((s) => s.ok !== undefined).length}`);
  if (m.role === "user") {
    return (
      <>
      {m.notice_ui && <div className="flex items-center gap-3 my-3 text-xs text-warn"><span className="h-px flex-1 bg-line" /><span className="inline-flex items-center gap-1.5"><AlertTriangle className="size-3.5" />{m.notice_ui}: earlier answers that used it may be out of date</span><span className="h-px flex-1 bg-line" /></div>}
      <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={ease} className="flex justify-end">
        <div className="max-w-[85%]">
          {!!m.attachments?.length && <div className="flex flex-wrap justify-end gap-1.5 mb-1.5">{m.attachments.map((a, i) => <span key={a.id || i} className="inline-flex items-center gap-1.5 rounded-lg border border-line bg-surface px-2 h-6 text-xs max-w-[220px]"><Paperclip className="size-3 text-muted shrink-0" /><span className="truncate">{a.filename}</span></span>)}</div>}
          <div className="rounded-2xl rounded-br-md bg-surface2 px-4 py-2.5 text-[0.94rem] leading-relaxed whitespace-pre-wrap break-words w-fit ml-auto">{m.text}</div>
        </div>
      </motion.div>
      </>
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
        {!m.streaming && <NoteOffers m={m} />}
        {!m.streaming && (m.changed_files?.length ?? 0) > 0 && <div className="mb-2 flex gap-2 items-start rounded-xl bg-warnsoft text-warn px-3.5 py-2.5 text-sm"><AlertTriangle className="size-4 mt-0.5 shrink-0" /><span><span className="font-medium">This answer used an older version of: </span>{m.changed_files!.map((f) => f.split("/").pop()).join(", ")}. The file has changed since, so ask again to get an answer from the current version.</span></div>}
        {(m.failedFiles?.length ?? 0) > 0 && <div className="mb-2 space-y-1.5">{m.failedFiles!.map((f) => (
          <div key={f.id} role="alert" className="flex flex-wrap gap-2 items-start rounded-xl bg-badsoft text-bad px-3.5 py-2.5 text-sm"><AlertTriangle className="size-4 mt-0.5 shrink-0" />
            <span className="min-w-0 flex-1"><span className="font-medium">{f.filename} could not be read.</span> {f.note}</span>
            {f.can_retry && (f.retried ? <Badge tone="accent">Trying again…</Badge> : <Button size="sm" onClick={() => onRetry(m.id, f)}><RefreshCw className="size-3.5" /> Retry</Button>)}
          </div>))}</div>}
        {m.error && <div role="alert" className="flex gap-2 items-start rounded-xl bg-badsoft text-bad px-3.5 py-2.5 text-sm"><AlertTriangle className="size-4 mt-0.5 shrink-0" />{m.error}</div>}
        {m.text ? (
          <div className="prose-answer">
            <Markdown remarkPlugins={[remarkGfm]} urlTransform={(u) => (u.startsWith("cite:") ? u : defaultUrlTransform(u))}
              components={{
                // a remote picture in an answer would be fetched at once, with whatever a hostile document put in its address: show the description instead
                img: ({ alt }) => <span className="text-muted">[image{alt ? `: ${alt}` : ""} not shown]</span>,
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
        {quiet > 0 && <p className="text-xs text-muted mt-1" role="status">Still working: nothing new for {quiet} s. {lastStep?.kind === "tool" && lastStep.ok === undefined
          ? "A lookup is taking a while."
          : "The model is slow to reply; the app waits up to 90 s for each try and tries twice more."} You can keep waiting or press Stop.</p>}
        {!live && m.text && <Rating m={m} onRate={onRate} />}
        <TurnSummary m={m} open={openSteps} toggle={() => setOpenSteps((o) => !o)} />
      </div>
    </motion.div>
  );
});

/** Thumbs up or down on a saved answer; pressing the chosen one again takes it back. Sent to Langfuse when it is on. */
function Rating({ m, onRate }: { m: ChatMsg; onRate: (msgId: string, savedId: number, good: boolean | null) => void }) {
  const savedId = m.saved_id ?? (/^\d+$/.test(m.id) ? Number(m.id) : undefined);
  if (savedId === undefined) return null;
  const good = m.rating === "good", bad = m.rating === "bad";
  return (
    <div className="mt-2 flex gap-0.5">
      <Button size="icon" variant="ghost" aria-pressed={good} className={cx(good && "!text-accent")} title={good ? "You rated this a good answer (click to take it back)" : "Good answer"}
        aria-label="Good answer" onClick={() => onRate(m.id, savedId, good ? null : true)}><ThumbsUp className="size-4" /></Button>
      <Button size="icon" variant="ghost" aria-pressed={bad} className={cx(bad && "!text-bad")} title={bad ? "You rated this a bad answer (click to take it back)" : "Bad answer"}
        aria-label="Bad answer" onClick={() => onRate(m.id, savedId, bad ? null : false)}><ThumbsDown className="size-4" /></Button>
    </div>
  );
}

/** Notes the assistant suggests keeping about the person: nothing is saved until they press Save. */
function NoteOffers({ m }: { m: ChatMsg }) {
  const toast = useToast();
  const [done, setDone] = useState<Record<string, "saved" | "dismissed">>({});
  const [saving, setSaving] = useState<string | null>(null);  // a double click saves the note once
  const offers = (m.suggested_notes ?? []).filter((n) => !n.saved && !done[n.text]);
  async function save(text: string) {
    if (saving) return;
    setSaving(text);
    try {
      const r = await api<{ note: { replaced?: string[] } }>("/api/memory", { method: "POST", json: { text, suggested: true } });
      setDone((d) => ({ ...d, [text]: "saved" })); toast("ok", "Saved to your notes" + replacing(r.note.replaced));
    }
    catch (e) { toast("bad", errText(e, "Could not save")); }
    finally { setSaving(null); }
  }
  return (
    <>
      {(m.saved_notes ?? []).map((t) => <div key={t} className="mb-2 flex gap-2 items-center rounded-xl bg-surface2 px-3.5 py-2 text-sm text-muted"><BookMarked className="size-4 shrink-0" />Saved to your notes: {t}</div>)}
      {offers.map((n) => (
        <div key={n.text} className="mb-2 flex flex-wrap gap-2 items-center rounded-xl border border-line bg-surface px-3.5 py-2.5 text-sm">
          <BookMarked className="size-4 text-accent shrink-0" /><span className="min-w-0 flex-1">Remember this about you? <span className="font-medium">{n.text}</span></span>
          <Button size="sm" variant="primary" disabled={saving !== null} onClick={() => void save(n.text)}>Save</Button>
          <Button size="sm" variant="ghost" onClick={() => setDone((d) => ({ ...d, [n.text]: "dismissed" }))}>Not now</Button>
        </div>
      ))}
    </>
  );
}
