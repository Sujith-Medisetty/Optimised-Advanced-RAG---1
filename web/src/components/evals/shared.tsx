import { useCallback, useEffect, useState } from "react";
import { api } from "../../api";
import { Card, fmtCost, fmtNum, usePoll } from "../../ui";

export type Summary = Record<string, number | null | Record<string, { questions: number; accuracy: number }>>;
export type Judge = { id: string; model: string; compared: number; agree: number; rate: number | null; false_pass: number; false_fail: number; validated: boolean; same_as_answerer: boolean; answers_judged: number } | null;
export type Params = { model?: string; prompt?: string; reranker?: string; rerank_candidates?: number; skip_seen?: boolean; workers?: number; set_version?: number; split?: string | null; setup?: string; overrides?: Record<string, unknown>; files?: number; repeats?: number };
export type Spend = { tokens: number; rerank_tokens: number; usd: number | null; answers: number };
export type RunRow = { id: string; created: number; label: string; set: string; repeats: number; status: string; note: string; judge: string | null; tags: string[]; archived: boolean; params: Params; spend: Spend; summary: Summary };
export type Job = { id: string; kind: string; label: string; set: string; status: string; run_id: string; total: number; done: number; errors: number; tokens: number; usd: number | null; started: number; finished: number; message: string; cap_tokens: number; cap_usd: number | null; workers: number; eta_seconds: number | null; active: boolean };
export type Permission = { valid: boolean; remaining_seconds: number; scope: string[]; text: string; max_hours: number; default_hours: number };
export type Limits = { values: Record<string, number>; defaults: Record<string, number>; labels: Record<string, string> };
export type Ledger = Record<"today" | "week", { tokens: number; usd: number; runs: number; unpriced: number }>;
export type SetInfo = { name: string; source: string; version: number; questions: number; pending: number; kinds: Record<string, number>; groups: Record<string, number>; dev: number; test: number; requires: { name: string; ready: boolean }[]; small: boolean; test_runs: number };
export type Suggestion = { id: string; title: string; why: string; tab: string; action: string; level: string };
export type Field = { key: string; label: string; kind: "int" | "float" | "bool" | "choice" | "text"; help: string; lo: number | null; hi: number | null; choices: string[]; workspace: boolean; nullable: boolean };
export type Setup = { id: string; name: string; overrides: Record<string, unknown>; note: string; created: number; created_by: string; default?: boolean; promotable?: Record<string, unknown> };

export const num = (v: unknown) => (typeof v === "number" ? v : null);
export const pct = (v: unknown) => (num(v) == null ? "–" : `${(num(v)! * 100).toFixed(1)}%`);
export const secs = (v: unknown) => (num(v) == null ? "–" : `${num(v)!.toFixed(1)} s`);
export const usd = (v: number | null | undefined) => fmtCost(v) ?? "–";
export const tone = (v: string) => (v === "pass" ? "ok" : v === "fail" || v === "error" ? "bad" : "neutral") as "ok" | "bad" | "neutral";
export const mins = (m: number) => (m < 1 ? "under a minute" : m < 90 ? `${Math.round(m)} min` : `${(m / 60).toFixed(1)} h`);
export const hms = (s: number) => (s >= 3600 ? `${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min` : s >= 60 ? `${Math.floor(s / 60)} min` : `${Math.max(0, Math.floor(s))} s`);
export const tokens = (n: number) => (n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${Math.round(n / 1e3)}k` : String(n));

export function Stat({ label, value, note }: { label: string; value: string; note?: string }) {
  return <Card className="p-4"><div className="text-[13px] text-muted">{label}</div><div className="text-2xl font-semibold tabular mt-1.5">{value}</div>{note && <div className="text-xs text-muted mt-1">{note}</div>}</Card>;
}

export function JudgeNote({ j }: { j: Judge }) {
  if (!j) return <span className="text-muted">Explanation answers are not scored yet (no judge has run).</span>;
  return <span className={j.validated ? "text-ok" : "text-warn"}>Judge {j.model}: {j.validated ? "checked against a person" : "not yet trusted"}{j.compared ? ` (agrees on ${j.agree} of ${j.compared}; ${j.false_pass} wrongly passed, ${j.false_fail} wrongly failed)` : " (no answers graded by a person yet)"}{j.same_as_answerer ? " · same model that wrote the answers" : ""}</span>;
}

/** The job that is running (or the last one), refreshed every two seconds while it is active. */
export function useJob(initial?: Job | null) {
  const [job, setJob] = useState<Job | null>(initial ?? null);
  const refresh = useCallback(() => api<{ job: Job | null }>("/api/evals/job").then((r) => setJob(r.job)).catch(() => {}), []);
  useEffect(() => { refresh(); }, [refresh]);
  usePoll(refresh, 2000, !!job?.active);
  return { job, refresh, setJob };
}

export function Field2({ label, hint, children }: { label: string; hint?: string; children: React.ReactNode }) {
  return <label className="block text-sm"><span className="font-medium">{label}</span>{hint && <span className="block text-xs text-muted mt-0.5">{hint}</span>}<span className="block mt-1.5">{children}</span></label>;
}
export const inputCls = "h-9 w-full rounded-lg border border-line bg-surface px-2.5 text-sm focus:outline-none focus:border-linestrong";

export function Progress({ done, total }: { done: number; total: number }) {
  const w = total ? Math.min(100, (done / total) * 100) : 0;
  return <div className="h-2 rounded-full bg-surface2 overflow-hidden" role="progressbar" aria-valuenow={done} aria-valuemax={total}><div className="h-full bg-accent transition-all" style={{ width: `${w}%` }} /></div>;
}

export const countTokens = (n: number) => fmtNum(Math.round(n));

export type JudgeChoice = { mode: "none" | "saved" | "answering" | "model"; model: string; repeats: number };
export type JudgeInfo = { answering_model: string; saved_model: string; saved_provider: string };

export function JudgePicker({ value, onChange, info, allowNone }: { value: JudgeChoice; onChange: (v: JudgeChoice) => void; info: JudgeInfo; allowNone: boolean }) {
  const opts: { id: JudgeChoice["mode"]; label: string; hint: string; off?: boolean }[] = [
    ...(allowNone ? [{ id: "none" as const, label: "Do not judge now", hint: "Explanation answers stay unscored until you judge the run." }] : []),
    { id: "saved", label: info.saved_model ? `Your saved judge: ${info.saved_model}` : "Your saved judge", hint: info.saved_model ? "A separate model you chose in Settings. The most independent choice." : "None saved. Choose one under Settings, Judge model.", off: !info.saved_model },
    { id: "answering", label: `The answering model: ${info.answering_model || "not set"}`, hint: "Cheapest, but a model tends to favour its own style of answer." },
    { id: "model", label: "Another model name", hint: "A different model from the same provider and key as your answering model." },
  ];
  return (
    <div className="space-y-2">
      {opts.map((o) => (
        <label key={o.id} className={`flex items-start gap-2.5 text-sm ${o.off ? "opacity-50" : "cursor-pointer"}`}>
          <input type="radio" className="mt-1" name="judge-mode" disabled={o.off} checked={value.mode === o.id} onChange={() => onChange({ ...value, mode: o.id })} />
          <span><span className="font-medium">{o.label}</span><span className="block text-xs text-muted">{o.hint}</span></span>
        </label>
      ))}
      {value.mode === "model" && <input aria-label="Judge model name" placeholder="model name" value={value.model} onChange={(e) => onChange({ ...value, model: e.target.value })} className={inputCls} />}
      {value.mode !== "none" && (
        <label className="flex items-center gap-2 text-sm">Judge each answer <input type="number" min={1} max={5} value={value.repeats} onChange={(e) => onChange({ ...value, repeats: Math.max(1, Math.min(5, Number(e.target.value) || 1)) })} className="h-8 w-14 rounded-lg border border-line bg-surface px-2 text-sm" /> time(s) <span className="text-xs text-muted">· more is steadier and costs more</span></label>
      )}
    </div>
  );
}
