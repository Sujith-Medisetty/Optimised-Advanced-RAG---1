import { Search, X } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { api } from "../../api";
import { Card, fmtCost, usePoll } from "../../ui";

let optionsAsked: Promise<unknown> | null = null;
/** The Evals page's options (files, models, judge, limits): parts of the page that ask at the same moment share one
 *  request; each later ask gets a fresh answer. */
export function evalOptions<T>(): Promise<T> {
  if (!optionsAsked) optionsAsked = api<unknown>("/api/evals/options").finally(() => { optionsAsked = null; });
  return optionsAsked as Promise<T>;
}

export type Summary = Record<string, number | null | Record<string, { questions: number; accuracy: number }>>;
export type Judge = { id: string; model: string; effort?: string; same_as_answerer: boolean } | null;
export type Params = { model?: string; prompt?: string; reranker?: string; rerank_candidates?: number; thinking_effort?: string; workers?: number; split?: string | null; setup?: string; overrides?: Record<string, unknown>; files?: number; repeats?: number; mode?: "answers" | "search"; top_k?: number };
export type Spend = { tokens: number; input_tokens: number; output_tokens: number; cache_read_tokens: number; cache_write_tokens?: number; rerank_tokens: number; usd: number | null; answers: number };
export type RunRow = { id: string; created: number; label: string; set: string; repeats: number; status: string; note: string; judge: string | null; tags: string[]; archived: boolean; params: Params; spend: Spend; summary: Summary; search?: { "hit@1": number; "hit@5": number; mrr: number } | null };
export type Job = { id: string; kind: string; label: string; set: string; status: string; run_ids: string[]; total: number; done: number; errors: number; drafted?: number; target?: number; tokens: number; input_tokens: number; output_tokens: number; cache_read_tokens: number; cache_write_tokens?: number; usd: number | null; started: number; finished: number; message: string; cap_tokens: number; cap_usd: number | null; workers: number; eta_seconds: number | null; active: boolean };
export type Limits = { values: Record<string, number>; defaults: Record<string, number>; labels: Record<string, string> };
export type SetInfo = { name: string; source: string; version: number; hash?: string; with_pages?: number; tables?: number; questions: number; pending: number; kinds: Record<string, number>; groups: Record<string, number>; dev: number; test: number; requires: { name: string; ready: boolean; changed?: boolean }[]; small: boolean; created?: number | null; updated?: number | null };
export type Field = { key: string; label: string; kind: "int" | "float" | "bool" | "choice" | "text"; help: string; lo: number | null; hi: number | null; choices: string[]; workspace: boolean };

/** "09 Dec, 09:13" from a Unix time in seconds. */
export const fmtWhen = (t: number) => new Date(t * 1000).toLocaleString(undefined, { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" });

/** True when every word typed appears somewhere in the given texts (case ignored). */
export const matches = (query: string, ...texts: (string | null | undefined)[]) => {
  const hay = texts.filter(Boolean).join(" ").toLowerCase();
  return query.toLowerCase().split(/\s+/).filter(Boolean).every((w) => hay.includes(w));
};

/** A search box that filters a list as you type. */
export function SearchBox({ value, onChange, placeholder, className }: { value: string; onChange: (v: string) => void; placeholder: string; className?: string }) {
  return (
    <div className={"relative " + (className ?? "")}>
      <Search className="size-4 absolute left-2.5 top-1/2 -translate-y-1/2 text-muted pointer-events-none" />
      <input type="search" aria-label={placeholder} placeholder={placeholder} value={value} onChange={(e) => onChange(e.target.value)} className="h-9 w-full rounded-lg border border-line bg-surface pl-8 pr-8 text-sm focus:outline-none focus:border-linestrong" />
      {value && <button type="button" aria-label="Clear the search" onClick={() => onChange("")} className="absolute right-2 top-1/2 -translate-y-1/2 text-muted hover:text-fg cursor-pointer"><X className="size-4" /></button>}
    </div>
  );
}

/** The small grey heading over a block of a run's details. */
export function SectionLabel({ children }: { children: React.ReactNode }) {
  return <div className="text-xs uppercase tracking-wide text-muted mb-1">{children}</div>;
}

export const num = (v: unknown) => (typeof v === "number" ? v : null);
export const pct = (v: unknown) => (num(v) == null ? "–" : `${(num(v)! * 100).toFixed(1)}%`);
export const secs = (v: unknown) => (num(v) == null ? "–" : `${num(v)!.toFixed(1)} s`);
export const usd = (v: number | null | undefined) => fmtCost(v) ?? "–";
export const tone = (v: string) => (v === "pass" ? "ok" : v === "fail" || v === "error" ? "bad" : "neutral") as "ok" | "bad" | "neutral";
export const mins = (m: number) => (m < 1 ? "under a minute" : m < 90 ? `${Math.round(m)} min` : `${(m / 60).toFixed(1)} h`);
export const hms = (s: number) => (s >= 3600 ? `${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min` : s >= 60 ? `${Math.floor(s / 60)} min` : `${Math.max(0, Math.floor(s))} s`);
/** Where a right passage ranked: "#3", or "not found". */
export const rankText = (r: number | null | undefined) => (r == null ? "not found" : `#${r}`);

export function Stat({ label, value, note }: { label: string; value: string; note?: string }) {
  return <Card className="p-4"><div className="text-[13px] text-muted">{label}</div><div className="text-2xl font-semibold tabular mt-1.5">{value}</div>{note && <div className="text-xs text-muted mt-1">{note}</div>}</Card>;
}

export function JudgeNote({ j }: { j: Judge }) {
  if (!j) return <span className="text-muted">The answers are not graded yet (no judge has run).</span>;
  return <span className="text-muted">Graded by the judge {j.model}{j.effort ? ` (${j.effort} effort)` : ""}, by meaning{j.same_as_answerer ? <span className="text-warn"> · the same model that wrote the answers (it may favour its own)</span> : ""}</span>;
}

/** The job that is running (or the last one), refreshed every two seconds while it is active. */
export function useJob() {
  const [job, setJob] = useState<Job | null>(null);
  const refresh = useCallback(() => api<{ job: Job | null }>("/api/evals/job").then((r) => setJob(r.job)).catch(() => {}), []);
  useEffect(() => { refresh(); }, [refresh]);
  usePoll(refresh, 2000, !!job?.active);
  return { job, refresh };
}

/** A labelled field. `group` is for several controls (a list of checkboxes, a row of buttons): a <label> around
 * them would make a click on the title or hint toggle the first control, so it is a <div> with a heading instead. */
export function Field2({ label, hint, children, group = false }: { label: string; hint?: string; children: React.ReactNode; group?: boolean }) {
  const inner = <><span className="font-medium">{label}</span>{hint && <span className="block text-xs text-muted mt-0.5">{hint}</span>}<span className="block mt-1.5">{children}</span></>;
  return group ? <div role="group" aria-label={label} className="block text-sm">{inner}</div> : <label className="block text-sm">{inner}</label>;
}

/** A whole-number box that can be cleared and retyped ("2" → "" → "5" gives 5, not 15): what you type is kept as
 * typed, a valid number is passed on at once, and leaving the box puts it back within min..max. */
export function NumberBox({ value, onChange, min, max, className, label }: { value: number; onChange: (n: number) => void; min: number; max: number; className?: string; label?: string }) {
  const [raw, setRaw] = useState(String(value));
  useEffect(() => { setRaw((r) => (Number(r) === value ? r : String(value))); }, [value]);
  const clamp = (n: number) => Math.max(min, Math.min(max, Math.round(n)));
  return <input type="number" inputMode="numeric" min={min} max={max} aria-label={label} className={className} value={raw}
    onChange={(e) => { setRaw(e.target.value); const n = Number(e.target.value); if (e.target.value !== "" && Number.isFinite(n)) onChange(clamp(n)); }}
    onBlur={() => { const n = Number(raw); const v = raw === "" || !Number.isFinite(n) ? value : clamp(n); setRaw(String(v)); onChange(v); }} />;
}
export { inputCls } from "../../ui";

export function Progress({ done, total }: { done: number; total: number }) {
  const w = total ? Math.min(100, (done / total) * 100) : 0;
  return <div className="h-2 rounded-full bg-surface2 overflow-hidden" role="progressbar" aria-valuenow={done} aria-valuemax={total}><div className="h-full bg-accent transition-all" style={{ width: `${w}%` }} /></div>;
}

export type JudgeChoice = { mode: "none" | "saved" | "answering" | "model"; model: string; repeats: number; effort?: string };
export type JudgeInfo = { answering_model: string; saved_model: string; saved_provider: string; effort?: string };

export function JudgePicker({ value, onChange, info, allowNone }: { value: JudgeChoice; onChange: (v: JudgeChoice) => void; info: JudgeInfo; allowNone: boolean }) {
  const opts: { id: JudgeChoice["mode"]; label: string; hint: string; off?: boolean }[] = [
    ...(allowNone ? [{ id: "none" as const, label: "Do not judge now", hint: "Answers stay ungraded until you judge the run." }] : []),
    { id: "saved", label: info.saved_model ? `Your saved judge: ${info.saved_model}` : "Your saved judge", hint: info.saved_model ? "A separate model you chose in Settings. The most independent choice." : "None saved. Choose one under Settings, Judge model.", off: !info.saved_model },
    { id: "answering", label: `Chat model: ${info.answering_model || "not set"}`, hint: "The chat model saved in Settings. Less independent when it also wrote the answers." },
  ];
  return (
    <div className="space-y-2">
      {opts.map((o) => (
        <label key={o.id} className={`flex items-start gap-2.5 text-sm ${o.off ? "opacity-50" : "cursor-pointer"}`}>
          <input type="radio" className="mt-1" name="judge-mode" disabled={o.off} checked={value.mode === o.id} onChange={() => onChange({ ...value, mode: o.id })} />
          <span><span className="font-medium">{o.label}</span><span className="block text-xs text-muted">{o.hint}</span></span>
        </label>
      ))}
      {value.mode !== "none" && (
        <label className="flex items-center gap-2 text-sm">Thinking effort of the judge <select aria-label="Thinking effort of the judge" value={value.effort || info.effort || "medium"} onChange={(e) => onChange({ ...value, effort: e.target.value })} className="h-8 rounded-lg border border-line bg-surface px-2">{[["low", "Low"], ["medium", "Medium"], ["high", "High"], ["xhigh", "Extra high"], ["max", "Max"]].map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select></label>
      )}
      {value.mode !== "none" && (
        <label className="flex items-center gap-2 text-sm">Judge each answer <NumberBox min={1} max={5} value={value.repeats} onChange={(n) => onChange({ ...value, repeats: n })} className="h-8 w-14 rounded-lg border border-line bg-surface px-2 text-sm" /> time(s) <span className="text-xs text-muted">· more is steadier and costs more</span></label>
      )}
    </div>
  );
}
