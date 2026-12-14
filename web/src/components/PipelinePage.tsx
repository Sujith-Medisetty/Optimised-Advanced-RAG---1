import { AlertTriangle, Boxes, Check, ChevronDown, CircleDashed, CircleHelp, Cpu, Database, Equal, FileSpreadsheet, FileText, Fingerprint, Hash, History, Info, Layers, Link2, Loader2, Minus, Plus, RefreshCw, Scissors, ShieldCheck, Sparkles, Type, X, Zap } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { api } from "../api";
import { AS_IS, CHECKED, NothingToCheck, ParseQuality } from "./ParseQuality";
import type { Lane, Run, RunsResponse, Stage } from "../types";
import { Badge, Button, Card, Dialog, Empty, PageHeader, Segmented, Skeleton, cx, ease, fmtAgo, fmtMs, fmtNum, spring, usePoll, useToast } from "../ui";

const KIND: Record<Run["kind"], { label: string; icon: typeof FileText }> = {
  document: { label: "Document", icon: FileText }, table: { label: "Table", icon: FileSpreadsheet },
};
const STATUS_TONE = { queued: "neutral", running: "accent", success: "ok", failed: "bad", skipped: "warn" } as const;
const STATUS_LABEL = { queued: "Queued", running: "Running", success: "Succeeded", failed: "Failed", skipped: "Not indexed" } as const;

function totalMs(run: Run) {
  return run.stages.reduce((a, s) => a + (s.ms ?? 0), 0);
}

function outcome(run: Run): string {
  const s = run.summary;
  if (run.status === "failed") return s.error ?? "A step failed";
  if (run.status === "skipped") return `Not indexed: ${s.reason ?? "nothing to index"}`;
  if (run.status === "queued") return "Waiting for its turn";
  if (run.status === "running") {
    const live = run.stages.find((x) => x.status === "running");
    const d = live?.detail ?? {};
    if (live && typeof d.total === "number") return `${live.label}: ${fmtNum(Number(d.done ?? 0))} of ${fmtNum(d.total)} passages${d.waiting ? ` · ${d.waiting}` : ""}`;
    if (live && (d.now || d.waiting)) return `${live.label}: ${d.now ?? d.waiting}`;
    return live ? `${live.label}…` : "In progress";
  }
  if (s.outcome === "unchanged") return "Nothing changed, so nothing was re-processed";
  if (s.outcome === "links") return `${fmtNum(s.links ?? 0)} links from ${fmtNum(s.passages ?? 0)} passages · ${fmtNum(s.read ?? 0)} read by the model, ${fmtNum(s.from_saved ?? 0)} already known`;
  const total = s.chunks ?? 0;
  if ((s.kept ?? 0) > 0 || (s.removed ?? 0) > 0) return `${fmtNum(s.kept ?? 0)} of ${fmtNum(total)} passages reused · ${fmtNum(s.embedded ?? 0)} re-embedded${s.removed ? ` · ${s.removed} removed` : ""}`;
  return `${fmtNum(total)} passages created and embedded`;
}

function NodeIcon({ status }: { status: Stage["status"] }) {
  if (status === "ok") return <Check className="size-3.5" strokeWidth={3} />;
  if (status === "running") return <Loader2 className="size-3.5 spin" />;
  if (status === "failed") return <X className="size-3.5" strokeWidth={3} />;
  if (status === "skipped") return <Minus className="size-3.5" />;
  return <CircleDashed className="size-3.5" />;
}
const NODE_STYLE: Record<Stage["status"], string> = {
  ok: "bg-oksoft text-ok border-ok/30", running: "bg-accentsoft text-accent border-accent ring-pulse", failed: "bg-badsoft text-bad border-bad/40",
  skipped: "bg-surface text-muted border-dashed border-linestrong", pending: "bg-surface text-muted/60 border-line",
};

// a ring that fills as the step really progresses (passages embedded so far); only drawn when the step reports done and total
function ProgressRing({ pct }: { pct: number }) {
  const r = 16.5, c = 2 * Math.PI * r;
  return (
    <svg viewBox="0 0 36 36" className="absolute inset-0 size-full -rotate-90 pointer-events-none" aria-hidden>
      <circle cx="18" cy="18" r={r} fill="none" stroke="currentColor" strokeOpacity={0.15} strokeWidth="3" />
      <circle cx="18" cy="18" r={r} fill="none" stroke="var(--accent)" strokeWidth="3" strokeLinecap="round" strokeDasharray={c} strokeDashoffset={c * (1 - pct)} style={{ transition: "stroke-dashoffset 0.5s ease" }} />
    </svg>
  );
}

function liveProgress(s: Stage): { done: number; total: number; pct: number } | null {
  const total = typeof s.detail?.total === "number" ? s.detail.total : 0;
  if (s.status !== "running" || total <= 0) return null;
  const done = Math.min(total, Math.max(0, Number(s.detail?.done ?? 0)));
  return { done, total, pct: done / total };
}

function prettyKey(k: string) { return k.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase()); }
function prettyVal(v: unknown): string {
  if (v === null || v === undefined) return "–";
  if (typeof v === "boolean") return v ? "yes" : "no";
  if (typeof v === "number") return fmtNum(v);
  return String(v);
}

function StageGraph({ run, selected, onSelect }: { run: Run; selected: string; onSelect: (k: string) => void }) {
  return (
    // overflow-x:auto also clips vertically, so the glow, the 10px pulse, hover grow and focus ring of a circle need room on every side
    <div className="overflow-x-auto -mx-3 px-3 -mt-3 pt-3 -mb-1 pb-3">
      <ol className="flex items-start w-full min-w-[620px]">
        {run.stages.map((s, i) => {
          const prev = run.stages[i - 1];
          const filled = prev && (prev.status === "ok" || prev.status === "skipped") && s.status !== "pending";
          const flowing = prev && prev.status === "ok" && s.status === "running";
          const prog = liveProgress(s);
          return (
            <li key={s.key} className={cx("flex items-start", i > 0 ? "flex-1" : "")}>
              {i > 0 && (
                <div className="relative flex-1 min-w-3 h-0.5 mt-[17px] rounded-full bg-line overflow-hidden">
                  <motion.div className={cx("absolute inset-0", flowing ? "flow-line" : "bg-ok/60")} initial={false} animate={{ scaleX: filled ? 1 : 0 }} style={{ transformOrigin: "left" }} transition={{ duration: 0.4 }} />
                </div>
              )}
              <button onClick={() => onSelect(s.key)} aria-pressed={selected === s.key} className="group flex flex-col items-center w-[72px] shrink-0 cursor-pointer outline-none focus-visible:[&>span]:shadow-[0_0_0_3px_color-mix(in_srgb,var(--accent)_45%,transparent)]" title={s.label}>
                <motion.span layout whileHover={{ scale: 1.08 }} transition={spring} className={cx("relative size-9 rounded-full border-2 grid place-items-center transition-shadow", prog ? "bg-accentsoft text-accent border-accent/20" : NODE_STYLE[s.status], selected === s.key && "shadow-[0_0_0_3px_color-mix(in_srgb,var(--accent)_28%,transparent)]")}>{prog ? (<><ProgressRing pct={prog.pct} /><span className="relative text-[11px] font-semibold tabular leading-none">{Math.round(prog.pct * 100)}%</span></>) : <NodeIcon status={s.status} />}</motion.span>
                <span className={cx("mt-2 text-xs leading-tight text-center font-medium", s.status === "pending" || s.status === "skipped" ? "text-muted" : "text-fg")}>{s.label}</span>
                <span className="text-[11px] text-muted tabular mt-0.5">{s.status === "skipped" ? "skipped" : s.status === "pending" ? "" : s.status === "running" ? (prog ? `${fmtNum(prog.done)} / ${fmtNum(prog.total)}` : "running…") : fmtMs(s.ms)}</span>
              </button>
            </li>
          );
        })}
      </ol>
    </div>
  );
}

function Waterfall({ run }: { run: Run }) {
  const total = totalMs(run);
  const done = run.stages.filter((s) => s.ms);
  if (!total || !done.length) return null;
  return (
    <div className="mt-4">
      <div className="flex justify-between text-xs text-muted mb-1.5"><span>Where the time went</span><span className="tabular">{fmtMs(total)} total</span></div>
      <div className="flex h-2.5 rounded-full overflow-hidden bg-surface2 gap-px" role="img" aria-label="Time spent per step">
        {done.map((s, i) => <motion.div key={s.key} initial={{ flexGrow: 0 }} animate={{ flexGrow: Math.max(s.ms ?? 0, total * 0.015) }} transition={{ duration: 0.5, delay: i * 0.04 }} className="bg-accent min-w-[3px]" style={{ opacity: 0.35 + 0.65 * ((s.ms ?? 0) / total) }} title={`${s.label}: ${fmtMs(s.ms)}`} />)}
      </div>
    </div>
  );
}

// What each detail field means, shown as a small icon with an instant tooltip. A stage-specific entry ("embed.reason")
// wins over a general one ("reason").
type Help = { icon: typeof Info; tip: string };
const FIELD_HELP: Record<string, Help> = {
  kept: { icon: Equal, tip: "Passages that are in both versions with the same words. They keep their id and their saved vector, so they cost nothing." },
  added: { icon: Plus, tip: "Passages in the new version that were not in the old one: new text, and the new side of every edit. They are embedded unless an identical one is already saved." },
  removed: { icon: Minus, tip: "Passages in the old version that are not in the new one: deleted text, and the old side of every edit. They are taken out of search." },
  before: { icon: History, tip: "Passages this file had in the index before this run." },
  after: { icon: Layers, tip: "Passages this file has in the index now." },
  full_reindex: { icon: RefreshCw, tip: "Whether the whole file was rebuilt. 'no' means only the differences were applied." },
  formatting_only: { icon: Type, tip: "Kept passages whose words did not change, only their formatting (bold marks, bullet symbols, heading marks, spacing). They count as unchanged: the text is refreshed and the saved vector is reused." },
  reason: { icon: CircleHelp, tip: "Why this step did what it did." },
  "diff.reason": { icon: CircleHelp, tip: "'incremental' means only the differences were applied. 'first ingest' means there was no earlier version to compare with." },
  embedded: { icon: Sparkles, tip: "Passages sent to the embedding model in this run. This is the part that costs money. It can be larger than 'added' because a kept passage whose section changed is embedded again." },
  cache_hits: { icon: Zap, tip: "Passages whose vector was already saved (from this or another file), so nothing was paid for." },
  model: { icon: Cpu, tip: "The embedding model that turned the passages into vectors." },
  pages: { icon: FileText, tip: "Pages in the file, as the reader counted them." },
  from_cache: { icon: Zap, tip: "Whether the text came from the saved copy of an earlier read of this exact file. A saved copy costs nothing." },
  paid_pages: { icon: Hash, tip: "Pages sent to the paid reader (LlamaParse or Azure) in this run. 0 when the text came from the saved copy." },
  "parse.cost_usd": { icon: Sparkles, tip: "What reading this file cost: paid pages times the price per page set in Settings. Hidden when no price is set." },
  tokens: { icon: Hash, tip: "Embedding tokens this upload used, as the provider reported them. Passages already saved cost nothing." },
  cost_usd: { icon: Sparkles, tip: "What this upload's embedding cost: tokens times the embedding price set in Settings. Hidden when no price is set." },
  written: { icon: Database, tip: "Passages written to the search index in this run." },
  "index.removed": { icon: Minus, tip: "Passages deleted from the search index in this run." },
  metadata_updates: { icon: Link2, tip: "Kept passages whose details (for example page numbers) were updated in the index without embedding them again." },
  total_chunks: { icon: Hash, tip: "Passages this file has in the index after this run." },
  chunks: { icon: Scissors, tip: "How many passages the text was cut into." },
  strategy: { icon: Scissors, tip: "How the text was cut: sections are hard walls, and passages aim for about 500 tokens." },
  characters: { icon: FileText, tip: "How much text the reader returned." },
  parser: { icon: FileText, tip: "The reader that turned the file into text." },
  engine: { icon: Cpu, tip: "The engine the reader used." },
  rows_indexed: { icon: Hash, tip: "Rows of the table loaded so exact questions can be answered with SQL." },
  secrets_masked: { icon: ShieldCheck, tip: "Cells where a password or key was hidden before the data was loaded." },
  bytes: { icon: Boxes, tip: "Size of the file." },
  sha256: { icon: Fingerprint, tip: "A short fingerprint of the file's exact bytes. If it matches the previous version, nothing is read again." },
  previous: { icon: Fingerprint, tip: "The fingerprint of the previous version. Empty on a first upload." },
  found: { icon: ShieldCheck, tip: "How many passwords or keys were found in the text." },
  action: { icon: ShieldCheck, tip: "What the workspace rule did about them: redact (hide them), skip (refuse the file) or off." },
  error: { icon: AlertTriangle, tip: "Why this step failed." },
  "link.passages": { icon: Layers, tip: "Passages in this file. Each one is read once; its facts become links." },
  "link.read": { icon: Sparkles, tip: "Passages the model read in this run. This is the part that costs tokens." },
  "link.from_saved": { icon: Zap, tip: "Passages whose facts were already saved (the same words, in this or another file), so nothing was paid for." },
  "link.links": { icon: Link2, tip: "Facts written down as links between names (who did what to whom). Search follows them to reach connected passages anywhere in the file." },
  "link.names": { icon: Hash, tip: "Different names (people, places, laws, amounts…) the links connect." },
  "link.failed": { icon: AlertTriangle, tip: "Passages the model could not read (for example a timeout). The file stays searchable; build links again to retry them." },
  "link.tokens_in": { icon: Hash, tip: "Tokens sent to the model to read the passages." },
  "link.tokens_out": { icon: Hash, tip: "Tokens the model wrote (the facts)." },
  "link.model": { icon: Cpu, tip: "The model that read the passages: the 'model for links' of whoever added the file, else their answering model." },
  "link.cost_usd": { icon: Sparkles, tip: "What reading the passages cost, at that person's model prices set in Settings. Hidden when no price is set." },
};
const helpFor = (stage: string, key: string): Help | undefined => FIELD_HELP[`${stage}.${key}`] ?? FIELD_HELP[key];

function Detail({ stage }: { stage: Stage | undefined }) {
  if (!stage) return null;
  const detail = stage.detail ?? {};
  const total = typeof detail.total === "number" ? detail.total : 0;
  const done = Number(detail.done ?? 0);
  const entries = Object.entries(detail).filter(([k]) => !["done", "total", "waiting", "now"].includes(k));
  const live = stage.status === "running";
  return (
    <motion.div key={stage.key} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={ease} className="mt-4 rounded-xl bg-surface2/70 border border-line px-4 py-3">
      <div className="flex items-center gap-2 text-sm font-medium">{stage.label}<Badge tone={stage.status === "ok" ? "ok" : stage.status === "failed" ? "bad" : stage.status === "running" ? "accent" : "neutral"}>{stage.status === "ok" ? "done" : stage.status}</Badge>{stage.ms != null && <span className="text-xs text-muted tabular font-normal">{fmtMs(stage.ms)}</span>}</div>
      {live && total > 0 && (
        <div className="mt-2.5" role="progressbar" aria-valuemin={0} aria-valuemax={total} aria-valuenow={done} aria-label={`${stage.label} progress`}>
          <div className="flex justify-between text-xs text-muted mb-1"><span>{fmtNum(done)} of {fmtNum(total)} passages</span><span className="tabular">{Math.round((done / total) * 100)}%</span></div>
          <div className="h-2 rounded-full bg-line overflow-hidden"><div className="h-full rounded-full bg-accent transition-all duration-500" style={{ width: `${Math.max(3, (done / total) * 100)}%` }} /></div>
        </div>
      )}
      {live && Boolean(detail.now || detail.waiting) && <p className="mt-2 text-[13px] text-muted flex items-center gap-1.5"><Loader2 className="size-3.5 spin shrink-0" />{String(detail.waiting ?? detail.now)}</p>}
      {entries.length === 0 ? <p className="text-xs text-muted mt-1.5">{live ? "Working on it…" : stage.status === "pending" ? "Has not run yet." : "No extra detail for this step."}</p> : (
        <dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-5 gap-y-1 text-[13px]">
          {entries.map(([k, v]) => {
            const help = helpFor(stage.key, k);
            return (
              <div key={k} className="contents">
                <dt className="text-muted">
                  {help ? <span tabIndex={0} data-tip={help.tip} className="inline-flex items-center gap-1.5 cursor-help rounded outline-none focus-visible:ring-2 focus-visible:ring-accent/40"><help.icon className="size-3.5 shrink-0 opacity-80" aria-hidden />{prettyKey(k)}</span> : prettyKey(k)}
                </dt>
                <dd className={cx("tabular break-words", k === "error" && "text-bad")}>{prettyVal(v)}</dd>
              </div>
            );
          })}
        </dl>
      )}
    </motion.div>
  );
}

function RunCard({ run, open, onToggle, onRetry }: { run: Run; open: boolean; onToggle: () => void; onRetry: (run: Run) => void }) {
  const K = KIND[run.kind];
  const failedKey = run.stages.find((s) => s.status === "failed")?.key;
  const [sel, setSel] = useState<string>(failedKey ?? (run.stages.find((s) => s.key === "diff") ? "diff" : run.stages[0]?.key) ?? "");
  useEffect(() => { if (failedKey) setSel(failedKey); }, [failedKey]);
  const live = run.status === "running" || run.status === "queued";
  return (
    <motion.li layout="position" initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, scale: 0.98 }} transition={spring}>
      <Card className={cx("overflow-hidden transition-colors", live && "border-accent/50")}>
        <button onClick={onToggle} aria-expanded={open} className="w-full text-left px-4 py-3.5 flex items-center gap-3.5 cursor-pointer hover:bg-surface2/50 transition-colors">
          <span className="size-9 rounded-lg bg-surface2 text-muted grid place-items-center shrink-0"><K.icon className="size-4" /></span>
          <span className="min-w-0 flex-1">
            <span className="flex items-center gap-2 flex-wrap"><span className="font-medium text-sm truncate max-w-[260px]">{run.filename}</span><Badge tone={STATUS_TONE[run.status]}>{run.status === "running" && <Loader2 className="size-3 spin" />}{STATUS_LABEL[run.status]}</Badge><Badge>{K.label}</Badge><Badge>{run.space === "company" ? "Everyone" : "Mine"}</Badge></span>
            <span className={cx("block text-[13px] mt-0.5 truncate", run.status === "failed" ? "text-bad" : "text-muted")}>{outcome(run)}</span>
          </span>
          <span className="hidden sm:block text-right text-xs text-muted shrink-0"><span className="block tabular text-fg font-medium">{run.status === "queued" ? "" : fmtMs(totalMs(run))}</span>{fmtAgo(run.created)}</span>
          <ChevronDown className={cx("size-4 text-muted shrink-0 transition-transform duration-200", open && "rotate-180")} />
        </button>
        <AnimatePresence initial={false}>
          {open && (
            <motion.div initial={{ height: 0, opacity: 0 }} animate={{ height: "auto", opacity: 1 }} exit={{ height: 0, opacity: 0 }} transition={ease} className="overflow-hidden">
              <div className="px-4 pb-4 pt-1 border-t border-line">
                {run.status === "failed" && <div className="pt-3 flex flex-wrap items-center gap-3 text-sm"><span className="text-bad flex-1 min-w-48">{outcome(run)}</span><Button size="sm" variant="primary" onClick={() => onRetry(run)}><RefreshCw className="size-3.5" /> Retry this file</Button></div>}
                <div className="pt-4"><StageGraph run={run} selected={sel} onSelect={setSel} /></div>
                <Waterfall run={run} />
                <AnimatePresence mode="wait"><Detail stage={run.stages.find((s) => s.key === sel)} /></AnimatePresence>
                {run.status === "success" && (run.kind === "table" ? <NothingToCheck kind="table" /> : CHECKED.test(run.filename) ? <ParseQuality uploadId={run.upload_id} /> : AS_IS.test(run.filename) ? <NothingToCheck kind="text" /> : null)}
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </Card>
    </motion.li>
  );
}

function Blueprint({ lanes }: { lanes: Lane[] }) {
  const icons = { document: FileText, table: FileSpreadsheet };
  return (
    <div className="space-y-5">
      <p className="text-sm text-muted max-w-3xl">Each kind of content has its own flow. Documents are split into passages and every passage is embedded. Tables only get a short summary embedded, and their numbers come from SQL over the whole file at question time.</p>
      {lanes.map((lane, li) => {
        const Icon = icons[lane.kind];
        return (
          <motion.div key={lane.kind} initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ ...ease, delay: li * 0.07 }}>
            <Card className="p-5">
              <div className="flex items-center gap-3"><span className="size-9 rounded-lg bg-accentsoft text-accent grid place-items-center"><Icon className="size-4" /></span>
                <div><div className="font-semibold text-sm flex items-center gap-2">{lane.title}{!lane.indexed && <Badge tone="warn">Not indexed</Badge>}</div><div className="text-xs text-muted">{lane.subtitle}</div></div></div>
              {lane.summary && <p className="mt-3 text-[13px] text-muted leading-relaxed max-w-3xl">{lane.summary}</p>}
              {lane.indexed && <div className="mt-4 text-[11px] uppercase tracking-wide text-muted font-medium">When you upload</div>}
              <ol className="mt-2 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                {lane.stages.map((s, i) => (
                  <li key={s.key} className="rounded-xl border border-line bg-surface2/40 p-3.5 relative">
                    <div className="flex items-center gap-2 text-[13px] font-medium"><span className="size-5 rounded-full bg-surface border border-line grid place-items-center text-[11px] text-muted tabular">{i + 1}</span>{s.label}</div>
                    <p className="text-xs text-muted leading-relaxed mt-2">{s.what}</p>
                  </li>
                ))}
              </ol>
              {lane.ask && lane.ask.length > 0 && (
                <>
                  <div className="mt-5 text-[11px] uppercase tracking-wide text-muted font-medium">When you ask a question</div>
                  <ol className="mt-2 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                    {lane.ask.map((s, i) => (
                      <li key={s.key} className="rounded-xl border border-accent/30 bg-accentsoft/40 p-3.5">
                        <div className="flex items-center gap-2 text-[13px] font-medium"><span className="size-5 rounded-full bg-surface border border-line grid place-items-center text-[11px] text-muted tabular">{i + 1}</span>{s.label}</div>
                        <p className="text-xs text-muted leading-relaxed mt-2">{s.what}</p>
                      </li>
                    ))}
                  </ol>
                </>
              )}
            </Card>
          </motion.div>
        );
      })}
    </div>
  );
}

type LinksView = { available: boolean; files: number; built: number; stale?: number; failed?: number; building?: number; build?: string; use?: boolean;
  estimate?: { files: number; passages: number; new_passages: number; tokens: number; scope: string } };

/** The link graph: how many files have links, and building them for files that have none (admins). */
function LinksBar({ live }: { live: boolean }) {
  const [v, setV] = useState<LinksView | null>(null);
  const [scope, setScope] = useState<"company" | "all">("company");
  const [ask, setAsk] = useState(false);
  const [busy, setBusy] = useState(false);
  const toast = useToast();
  const load = useCallback((sc?: string) => api<LinksView>(`/api/links${sc ? `?scope=${sc}` : ""}`).then((r) => { setV(r); if (!sc && r.estimate) setScope(r.estimate.scope as "company" | "all"); }).catch(() => setV(null)), []);
  useEffect(() => { void load(); }, [load]);
  usePoll(() => void load(scope), live ? 3000 : 15000, true);
  if (!v?.available) return null;
  const e = v.estimate;
  async function build() {
    setBusy(true);
    try { const r = await api<{ files: number }>("/api/links/build", { method: "POST", json: { scope } }); toast("ok", `Building links for ${r.files} file${r.files === 1 ? "" : "s"}`); setAsk(false); void load(scope); }
    catch (err) { toast("bad", err instanceof Error ? err.message : "Could not start"); }
    finally { setBusy(false); }
  }
  return (
    <Card className="mt-5 px-4 py-3 flex flex-wrap items-center gap-3 text-sm">
      <Link2 className="size-4 text-accent shrink-0" />
      <div className="flex-1 min-w-60">
        <div className="font-medium">Link graph: {v.built} of {v.files} file{v.files === 1 ? "" : "s"} have links{v.building ? ` · ${v.building} being built` : ""}</div>
        <div className="text-xs text-muted mt-0.5">{v.use ? "Search uses them" : "Search ignores them (Settings → Link graph)"} · built on upload: {v.build === "all" ? "company and personal files" : v.build === "company" ? "company files" : "off"}{v.stale ? ` · ${v.stale} out of date` : ""}{v.failed ? ` · ${v.failed} failed` : ""}</div>
      </div>
      <Button size="sm" onClick={() => { setAsk(true); void load(scope); }} disabled={!e} data-tip="Read the passages of files without up-to-date links, once (you see the estimate first)">Build links for existing files</Button>
      <Dialog open={ask} onClose={() => setAsk(false)} title="Build links for existing files">
        <div className="space-y-3 text-sm">
          <Segmented label="Files" value={scope} onChange={(x) => { setScope(x); void load(x); }} items={[{ id: "company", label: "Company files" }, { id: "all", label: "Company and personal" }]} />
          {e && e.files === 0 && <div className="text-sm text-muted">Every file here already has up-to-date links.</div>}
          {e && e.files > 0 && <div className="rounded-lg border border-line bg-surface2/50 p-3 tabular space-y-1">
            <div>{fmtNum(e.files)} file{e.files === 1 ? "" : "s"} · {fmtNum(e.passages)} passages</div>
            <div>{fmtNum(e.new_passages)} passages to read (the rest are already known) · about <span className="font-medium">{fmtNum(e.tokens)} tokens</span></div>
          </div>}
          <div className="text-xs text-muted leading-relaxed">Company files are read with your model (your “model for links” in Settings, if you set one) and billed to your key. A member's personal files are read with their own model and key. Each passage is read once; files stay searchable the whole time, and a failure never affects them.</div>
          <div className="flex justify-end gap-2"><Button onClick={() => setAsk(false)}>Cancel</Button><Button variant="primary" disabled={busy || !e || e.files === 0} onClick={() => void build()}>{busy ? <Loader2 className="size-3.5 spin" /> : <Link2 className="size-3.5" />} Build</Button></div>
        </div>
      </Dialog>
    </Card>
  );
}

export function PipelinePage({ focus, clearFocus, isAdmin }: { focus: string | null; clearFocus: () => void; isAdmin: boolean }) {
  const [data, setData] = useState<RunsResponse | null>(null);
  const [lanes, setLanes] = useState<Lane[]>([]);
  const [tab, setTab] = useState<"runs" | "how">("runs");
  const [filter, setFilter] = useState<"all" | "document" | "table">("all");
  const [openId, setOpenId] = useState<string | null>(null);
  const [first, setFirst] = useState(true);

  const toast = useToast();
  async function retryRun(run: Run) {
    try { await api(`/api/documents/${run.upload_id}/retry`, { method: "POST" }); toast("ok", `Trying ${run.filename} again`); void load(); }
    catch (e) { toast("bad", e instanceof Error ? e.message : "Could not retry"); }
  }
  const load = useCallback(() => api<RunsResponse>("/api/pipeline/runs?limit=80").then((r) => { setData(r); setFirst(false); }).catch(() => {}), []);
  useEffect(() => { void load(); api<{ lanes: Lane[] }>("/api/pipeline/blueprint").then((r) => setLanes(r.lanes)).catch(() => {}); }, [load]);
  const live = !!data && (data.counts.running > 0 || data.counts.queued > 0);
  usePoll(load, live ? 800 : 4000, tab === "runs");

  const runs = useMemo(() => (data?.runs ?? []).filter((r) => (filter === "all" || r.kind === filter) && (!focus || r.upload_id === focus)), [data, filter, focus]);
  // open the run that is moving, otherwise the newest
  useEffect(() => {
    if (!data) return;
    const running = data.runs.find((r) => r.status === "running");
    if (running) setOpenId(running.id);
    else if (openId === null && runs[0]) setOpenId(runs[0].id);
  }, [data]); // eslint-disable-line react-hooks/exhaustive-deps

  const c = data?.counts;
  const stats = [
    { label: "Running", value: c?.running ?? 0, tone: "text-accent" }, { label: "Waiting", value: c?.queued ?? 0, tone: "text-fg" },
    { label: "Succeeded today", value: c?.succeeded ?? 0, tone: "text-ok" }, { label: "Failed today", value: c?.failed ?? 0, tone: (c?.failed ?? 0) > 0 ? "text-bad" : "text-fg" },
  ];

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-4xl px-4 sm:px-8 py-8">
        <PageHeader title="Pipeline" subtitle="Each file from upload to searchable, step by step." actions={<Segmented label="View" value={tab} onChange={setTab} items={[{ id: "runs", label: "Runs" }, { id: "how", label: "How it works" }]} />} />
        <AnimatePresence mode="wait" initial={false}>
          {tab === "how" ? (
            <motion.div key="how" initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={ease}><Blueprint lanes={lanes} /></motion.div>
          ) : (
            <motion.div key="runs" initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={ease}>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                {stats.map((s) => <Card key={s.label} className="px-4 py-3"><div className="text-xs text-muted">{s.label}</div><div className={cx("text-2xl font-semibold tabular mt-0.5", s.tone)}>{s.value}</div></Card>)}
              </div>
              {isAdmin && <LinksBar live={live} />}
              <div className="mt-5 flex flex-wrap items-center gap-3">
                <Segmented label="Kind" value={filter} onChange={setFilter} items={[{ id: "all", label: "All" }, { id: "document", label: "Documents" }, { id: "table", label: "Tables" }]} />
                {focus && <button onClick={clearFocus} className="inline-flex items-center gap-1.5 text-xs rounded-full bg-accentsoft text-accent px-2.5 h-7 cursor-pointer">One file only <X className="size-3" /></button>}
                {live && <span className="text-xs text-accent inline-flex items-center gap-1.5"><Loader2 className="size-3 spin" /> Live</span>}
              </div>
              {first ? <div className="mt-5 space-y-3">{[0, 1, 2].map((i) => <Skeleton key={i} className="h-[68px]" />)}</div> : runs.length === 0 ? (
                <Card className="mt-5"><Empty icon={<AlertTriangle className="size-5" />} title="No runs yet" hint="Add a file on the Sources page and its steps will appear here as they happen." /></Card>
              ) : (
                <ul className="mt-5 space-y-3"><AnimatePresence initial={false}>{runs.map((r) => <RunCard key={r.id} run={r} open={openId === r.id} onToggle={() => setOpenId(openId === r.id ? null : r.id)} onRetry={(run) => void retryRun(run)} />)}</AnimatePresence></ul>
              )}
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </div>
  );
}
