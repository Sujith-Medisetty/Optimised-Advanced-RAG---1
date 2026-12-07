import { ArrowLeft, ChevronDown, ChevronRight, FlaskConical } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { api } from "../api";
import { Badge, Button, Card, Empty, PageHeader, Segmented, Skeleton, cx, fmtAgo, fmtCost, fmtNum, useToast } from "../ui";

type Summary = Record<string, number | null | Record<string, { questions: number; accuracy: number }>>;
type RunRow = { id: string; created: number; label: string; set: string; repeats: number; status: string; judge: string | null; summary: Summary };
type Judge = { id: string; compared: number; agree: number; false_pass: number; false_fail: number; validated: boolean } | null;
type Ans = {
  qid: string; group: string; kind: string; repeat: number; question: string; answer: string; verdict: string; judged_by: string; seconds: number; searches: number;
  input_tokens: number; output_tokens: number; missing: string[]; forbidden: string[]; error: string; expected: string; rubric: string[]; human: string | null;
  judgment: { verdict: string; covered: boolean[]; mistakes: boolean[]; unsupported: string[]; reason: string; error: string } | null;
};
type Detail = { run: RunRow; judge: Judge; summary: Summary; answers: Ans[] };
type Compare = {
  before: { run: RunRow; summary: Summary; judge: Judge }; after: { run: RunRow; summary: Summary; judge: Judge }; same_judge: boolean;
  comparison: Record<string, number | [number, number] | null>; verdict: { kind: string; why: string };
  changed: { qid: string; question: string; before: number; after: number }[]; groups: { group: string; questions: number; before: number; after: number }[];
};

const num = (v: unknown) => (typeof v === "number" ? v : null);
const pct = (v: unknown) => (num(v) == null ? "–" : `${(num(v)! * 100).toFixed(1)}%`);
const secs = (v: unknown) => (num(v) == null ? "–" : `${num(v)!.toFixed(1)} s`);
const tone = (v: string) => (v === "pass" ? "ok" : v === "fail" ? "bad" : v === "error" ? "bad" : "neutral") as "ok" | "bad" | "neutral";

function JudgeNote({ j }: { j: Judge }) {
  if (!j) return <span className="text-muted">Explanation answers are not scored yet (no judge has run).</span>;
  return <span className={j.validated ? "text-ok" : "text-warn"}>Judge {j.id}: {j.validated ? "checked against a person" : "not yet trusted"}{j.compared ? ` (agrees on ${j.agree} of ${j.compared}; ${j.false_pass} wrongly passed, ${j.false_fail} wrongly failed)` : " (no answers graded by a person yet)"}</span>;
}

function Stat({ label, value, note }: { label: string; value: string; note?: string }) {
  return <Card className="p-4"><div className="text-[13px] text-muted">{label}</div><div className="text-2xl font-semibold tabular mt-1.5">{value}</div>{note && <div className="text-xs text-muted mt-1">{note}</div>}</Card>;
}

function Answers({ answers }: { answers: Ans[] }) {
  const [show, setShow] = useState<"all" | "fail" | "unscored" | "differs">("fail");
  const [open, setOpen] = useState<string | null>(null);
  const [group, setGroup] = useState("all");
  const groups = useMemo(() => ["all", ...Array.from(new Set(answers.map((a) => a.group))).sort()], [answers]);
  const rows = answers.filter((a) => (group === "all" || a.group === group) && (show === "all" || (show === "fail" ? a.verdict === "fail" || a.verdict === "error" : show === "unscored" ? a.verdict === "unscored" : a.human != null && a.human !== a.verdict)));
  return (
    <div className="mt-6">
      <div className="flex flex-wrap items-center gap-3 mb-3">
        <Segmented label="Show" value={show} onChange={setShow} items={[{ id: "fail", label: "Wrong", count: answers.filter((a) => a.verdict === "fail" || a.verdict === "error").length }, { id: "unscored", label: "Unscored", count: answers.filter((a) => a.verdict === "unscored").length }, { id: "differs", label: "Judge differs from a person" }, { id: "all", label: "All", count: answers.length }]} />
        <select value={group} onChange={(e) => setGroup(e.target.value)} aria-label="Question group" className="h-8 rounded-lg border border-line bg-surface px-2 text-[13px]">{groups.map((g) => <option key={g} value={g}>{g === "all" ? "All groups" : g}</option>)}</select>
      </div>
      {rows.length === 0 ? <div className="text-sm text-muted py-6 text-center">Nothing to show here.</div> : (
        <div className="space-y-2">
          {rows.map((a) => {
            const key = `${a.qid}#${a.repeat}`;
            const isOpen = open === key;
            return (
              <Card key={key} className="overflow-hidden">
                <button className="w-full text-left p-3.5 flex items-start gap-3 cursor-pointer hover:bg-surface2/60" onClick={() => setOpen(isOpen ? null : key)}>
                  {isOpen ? <ChevronDown className="size-4 mt-1 shrink-0" /> : <ChevronRight className="size-4 mt-1 shrink-0" />}
                  <div className="min-w-0 flex-1"><div className="text-sm font-medium">{a.qid} <span className="text-muted font-normal">· {a.group} · repeat {a.repeat}</span></div><div className="text-sm text-muted mt-0.5 line-clamp-2">{a.question}</div></div>
                  <div className="flex items-center gap-2 shrink-0"><span className="text-xs text-muted tabular">{a.seconds}s · {fmtNum(a.input_tokens)} in</span>{a.human && <Badge tone={tone(a.human)}>person: {a.human}</Badge>}<Badge tone={tone(a.verdict)}>{a.verdict}{a.judged_by ? " (judge)" : ""}</Badge></div>
                </button>
                {isOpen && (
                  <div className="border-t border-line p-4 text-sm space-y-3">
                    <div><div className="text-xs uppercase tracking-wide text-muted mb-1">Answer</div><div className="whitespace-pre-wrap">{a.answer || a.error || "(empty)"}</div></div>
                    {a.expected && <div><div className="text-xs uppercase tracking-wide text-muted mb-1">Expected</div><div className="whitespace-pre-wrap">{a.expected}</div></div>}
                    {a.missing.length > 0 && <div className="text-bad">Missing: {a.missing.join(", ")}</div>}
                    {a.forbidden.length > 0 && <div className="text-bad">Must not say, but did: {a.forbidden.join(", ")}</div>}
                    {a.judgment && (
                      <div><div className="text-xs uppercase tracking-wide text-muted mb-1">Judge{a.judgment.error ? " (could not score)" : ""}</div>
                        {a.rubric.map((p, i) => <div key={i} className={a.judgment!.covered[i] ? "text-ok" : "text-bad"}>{a.judgment!.covered[i] ? "✓" : "✗"} {p}</div>)}
                        {a.judgment.unsupported.length > 0 && <div className="text-warn mt-1">Not backed by the sources: {a.judgment.unsupported.join("; ")}</div>}
                        <div className="text-muted mt-1">{a.judgment.reason || a.judgment.error}</div></div>
                    )}
                  </div>
                )}
              </Card>
            );
          })}
        </div>
      )}
    </div>
  );
}

function RunView({ id, back }: { id: string; back: () => void }) {
  const toast = useToast();
  const [d, setD] = useState<Detail | null>(null);
  useEffect(() => { api<Detail>(`/api/evals/${id}`).then(setD).catch((e) => toast("bad", e.message)); }, [id]); // eslint-disable-line react-hooks/exhaustive-deps
  if (!d) return <Skeleton className="h-40" />;
  const s = d.summary;
  const groups = (s.by_group ?? {}) as Record<string, { questions: number; accuracy: number }>;
  return (
    <div>
      <Button variant="ghost" size="sm" onClick={back} className="mb-3"><ArrowLeft className="size-4" /> All runs</Button>
      <PageHeader title={d.run.label} subtitle={`${d.run.set} · ${d.run.repeats} repeat(s) · ${fmtAgo(d.run.created)} · ${d.run.status}`} />
      <div className="text-[13px] mb-4"><JudgeNote j={d.judge} /></div>
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <Stat label="Accuracy" value={pct(s.accuracy)} note={`${s.scored_questions} questions scored, ${s.unscored} unscored, ${s.errors} errors`} />
        <Stat label="Median time" value={secs(s.seconds_median)} note={`slowest 5%: ${secs(s.seconds_p95)} · model ${secs(s.model_seconds_mean)}, tools ${secs(s.tool_seconds_mean)}`} />
        <Stat label="Tokens per answer" value={fmtNum(Math.round(num(s.input_tokens_mean) ?? 0))} note={`read · ${fmtNum(Math.round(num(s.output_tokens_mean) ?? 0))} written · ${fmtNum(Math.round(num(s.cache_read_tokens_mean) ?? 0))} cached`} />
        <Stat label="Cost per answer" value={fmtCost(num(s.cost_usd_mean)) ?? "–"} note={`Voyage ${fmtNum(Math.round(num(s.rerank_tokens_mean) ?? 0))} rerank tokens${num(s.voyage_cost_usd_mean) != null ? `, ${fmtCost(num(s.voyage_cost_usd_mean))}` : ""}`} />
      </div>
      <Card className="mt-3 p-4"><div className="text-[13px] text-muted mb-2">Accuracy by kind of question</div>
        <div className="grid sm:grid-cols-2 gap-x-8 gap-y-1.5">{Object.entries(groups).map(([g, v]) => <div key={g} className="flex justify-between text-sm"><span>{g} <span className="text-muted">({v.questions})</span></span><span className={cx("tabular", v.accuracy < 0.9 && "text-bad")}>{pct(v.accuracy)}</span></div>)}</div></Card>
      <Answers answers={d.answers} />
    </div>
  );
}

function Change({ label, pctChange, lowerIsBetter = true }: { label: string; pctChange: unknown; lowerIsBetter?: boolean }) {
  const v = num(pctChange);
  if (v == null) return <div className="flex justify-between text-sm"><span>{label}</span><span className="text-muted">–</span></div>;
  const good = lowerIsBetter ? v < -1 : v > 1, bad = lowerIsBetter ? v > 1 : v < -1;
  return <div className="flex justify-between text-sm"><span>{label}</span><span className={cx("tabular", good && "text-ok", bad && "text-bad")}>{v > 0 ? "+" : ""}{v.toFixed(0)}%</span></div>;
}

function CompareView({ a, b, back }: { a: string; b: string; back: () => void }) {
  const toast = useToast();
  const [d, setD] = useState<Compare | null>(null);
  useEffect(() => { api<Compare>(`/api/evals/compare?a=${a}&b=${b}`).then(setD).catch((e) => toast("bad", e.message)); }, [a, b]); // eslint-disable-line react-hooks/exhaustive-deps
  if (!d) return <Skeleton className="h-40" />;
  const c = d.comparison, ci = c.accuracy_ci as [number, number] | null;
  return (
    <div>
      <Button variant="ghost" size="sm" onClick={back} className="mb-3"><ArrowLeft className="size-4" /> All runs</Button>
      <PageHeader title={`${d.before.run.label} → ${d.after.run.label}`} subtitle="What changed in accuracy, time and tokens, and whether the change is worth keeping." />
      <Card className={cx("p-4 mb-3 border-l-4", d.verdict.kind === "keep" ? "border-l-ok" : d.verdict.kind === "reject" ? "border-l-bad" : "border-l-warn")}>
        <div className="font-medium capitalize">{d.verdict.kind}</div><div className="text-sm text-muted mt-0.5">{d.verdict.why}</div>
      </Card>
      {!d.same_judge && <div className="text-[13px] text-warn mb-3">The two runs were scored by different judges, so explanation questions are not directly comparable. Score both with the same judge first.</div>}
      <div className="text-[13px] mb-3 space-y-0.5"><div><JudgeNote j={d.before.judge} /></div><div><JudgeNote j={d.after.judge} /></div></div>
      <div className="grid md:grid-cols-2 gap-3">
        <Card className="p-4"><div className="text-[13px] text-muted mb-2">Accuracy</div>
          <div className="text-2xl font-semibold tabular">{pct(c.accuracy_before)} → {pct(c.accuracy_after)}</div>
          <div className="text-xs text-muted mt-1">{ci ? `Likely change between ${(ci[0] * 100).toFixed(1)}% and ${(ci[1] * 100).toFixed(1)}%` : "No questions in common"} · {String(c.questions_compared)} questions compared</div></Card>
        <Card className="p-4 space-y-1.5"><div className="text-[13px] text-muted mb-1">Change (lower is better)</div>
          <Change label="Median time" pctChange={c.seconds_median_change_pct} /><Change label="Slowest 5% time" pctChange={c.seconds_p95_change_pct} /><Change label="Input tokens" pctChange={c.input_tokens_mean_change_pct} /><Change label="Output tokens" pctChange={c.output_tokens_mean_change_pct} /><Change label="Searches" pctChange={c.searches_mean_change_pct} /><Change label="Model calls" pctChange={c.model_calls_mean_change_pct} /><Change label="Cost" pctChange={c.cost_usd_mean_change_pct} /></Card>
      </div>
      <Card className="mt-3 p-4"><div className="text-[13px] text-muted mb-2">By kind of question</div>
        <div className="space-y-1.5">{d.groups.map((g) => <div key={g.group} className="flex justify-between text-sm"><span>{g.group} <span className="text-muted">({g.questions})</span></span><span className={cx("tabular", g.after < g.before && "text-bad", g.after > g.before && "text-ok")}>{pct(g.before)} → {pct(g.after)}</span></div>)}</div></Card>
      <div className="mt-5 mb-2 text-[13px] text-muted">Questions whose result changed ({d.changed.length})</div>
      {d.changed.length === 0 ? <div className="text-sm text-muted">None: every question scored the same in both runs.</div> : (
        <div className="space-y-1.5">{d.changed.map((q) => <Card key={q.qid} className="p-3 flex items-center gap-3 text-sm"><div className="min-w-0 flex-1"><span className="font-medium">{q.qid}</span> <span className="text-muted">{q.question}</span></div><span className={cx("tabular shrink-0", q.after < q.before ? "text-bad" : "text-ok")}>{pct(q.before)} → {pct(q.after)}</span></Card>)}</div>
      )}
    </div>
  );
}

export function EvalsPage() {
  const toast = useToast();
  const [runs, setRuns] = useState<RunRow[] | null>(null);
  const [permission, setPermission] = useState("");
  const [view, setView] = useState<{ kind: "list" } | { kind: "run"; id: string } | { kind: "compare"; a: string; b: string }>({ kind: "list" });
  const [picked, setPicked] = useState<string[]>([]);
  useEffect(() => { api<{ runs: RunRow[]; permission: string }>("/api/evals").then((r) => { setRuns(r.runs); setPermission(r.permission); }).catch((e) => toast("bad", e.message)); }, []); // eslint-disable-line react-hooks/exhaustive-deps
  const toggle = (id: string) => setPicked((p) => (p.includes(id) ? p.filter((x) => x !== id) : [...p.slice(-1), id]));
  const list = () => setView({ kind: "list" });
  return (
    <div className="h-full overflow-y-auto"><div className="max-w-5xl mx-auto px-6 py-8">
      {view.kind === "run" ? <RunView id={view.id} back={list} /> : view.kind === "compare" ? <CompareView a={view.a} b={view.b} back={list} /> : (
        <>
          <PageHeader title="Evaluations" subtitle="Every test run of the assistant: how accurate, how fast, how many tokens. Pick two runs to see what a change did. Runs are started from the command line for now." actions={picked.length === 2 ? <Button variant="primary" onClick={() => setView({ kind: "compare", a: picked[0], b: picked[1] })}>Compare selected</Button> : undefined} />
          {permission && <div className="text-xs text-muted mb-4">Use of your keys for tests: {permission}</div>}
          {runs === null ? <Skeleton className="h-40" /> : runs.length === 0 ? <Empty icon={<FlaskConical className="size-5" />} title="No runs yet" hint="Run `rag agent-eval` to record one." /> : (
            <Card className="overflow-hidden"><table className="w-full text-sm">
              <thead><tr className="text-left text-[12px] text-muted border-b border-line"><th className="p-3 w-10"></th><th className="p-3">Run</th><th className="p-3 text-right">Accuracy</th><th className="p-3 text-right">Median time</th><th className="p-3 text-right">Tokens in</th><th className="p-3 text-right">Searches</th><th className="p-3 text-right">Cost</th></tr></thead>
              <tbody>{runs.map((r) => (
                <tr key={r.id} className="border-b border-line last:border-0 hover:bg-surface2/50">
                  <td className="p-3"><input type="checkbox" aria-label={`Select ${r.label} to compare`} checked={picked.includes(r.id)} onChange={() => toggle(r.id)} /></td>
                  <td className="p-3"><button className="text-left cursor-pointer hover:underline" onClick={() => setView({ kind: "run", id: r.id })}><div className="font-medium">{r.label}</div><div className="text-xs text-muted">{r.set} · {fmtAgo(r.created)}{r.status !== "done" ? ` · ${r.status}` : ""}{r.judge ? " · judged" : ""}</div></button></td>
                  <td className="p-3 text-right tabular">{pct(r.summary.accuracy)}{num(r.summary.unscored) ? <div className="text-xs text-muted">{num(r.summary.unscored)} unscored</div> : null}</td>
                  <td className="p-3 text-right tabular">{secs(r.summary.seconds_median)}</td>
                  <td className="p-3 text-right tabular">{fmtNum(Math.round(num(r.summary.input_tokens_mean) ?? 0))}</td>
                  <td className="p-3 text-right tabular">{(num(r.summary.searches_mean) ?? 0).toFixed(1)}</td>
                  <td className="p-3 text-right tabular">{fmtCost(num(r.summary.cost_usd_mean)) ?? "–"}</td>
                </tr>))}</tbody></table></Card>
          )}
        </>
      )}
    </div></div>
  );
}
