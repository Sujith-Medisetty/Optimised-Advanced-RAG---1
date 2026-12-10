import { Check, CircleHelp, RefreshCw, X } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { api } from "../../api";
import { Badge, Button, Card, Empty, Skeleton, useToast } from "../../ui";
import { pct } from "./shared";

// Grading by hand: a person grades answers blind (no verdict, no judge reason shown), and each judge is then compared
// with those grades. A judge counts as checked after NEEDED grades with 90% agreement and at most one wrong pass.
type Item = { run: string; qid: string; repeat: number; question: string; rubric: string[]; mistakes: string[]; needed: number; answer: string; sources: string[] };
type Batch = { items: Item[]; graded: number; available: number; left: number };
type JudgeRow = { id: string; model: string; effort?: string; compared: number; agree: number; rate: number | null; false_pass: number; false_fail: number; validated: boolean; answers_judged: number };
const NEEDED = 25;

export function Grading() {
  const toast = useToast();
  const [batch, setBatch] = useState<Batch | null>(null), [judges, setJudges] = useState<JudgeRow[]>([]);
  const [done, setDone] = useState<Record<string, string>>({}), [busy, setBusy] = useState("");
  const load = useCallback(() => {
    api<Batch>("/api/evals/grading?n=10").then((b) => { setBatch(b); setDone({}); }).catch((e) => toast("bad", e.message));
    api<{ judges: JudgeRow[] }>("/api/evals/judges").then((j) => setJudges(j.judges ?? [])).catch(() => setJudges([]));
  }, [toast]);
  useEffect(() => { load(); }, [load]);

  const grade = async (it: Item, label: "pass" | "fail" | "unsure") => {
    const key = `${it.run}|${it.qid}|${it.repeat}`;
    setBusy(key);
    try {
      const r = await api<{ graded: number }>("/api/evals/grading", { method: "POST", json: { run: it.run, qid: it.qid, repeat: it.repeat, label } });
      setDone((d) => ({ ...d, [key]: label }));
      setBatch((b) => (b ? { ...b, graded: r.graded } : b));
    } catch (e) { toast("bad", (e as Error).message); } finally { setBusy(""); }
  };

  if (!batch) return <div className="space-y-3"><Skeleton className="h-24" /><Skeleton className="h-64" /></div>;
  const graded = batch.graded;
  return (
    <div className="space-y-4">
      <Card className="p-4">
        <div className="flex items-start justify-between gap-3">
          <div>
            <div className="font-medium">Check the judge against your own grades</div>
            <p className="text-sm text-muted mt-1">Read each answer and decide yourself whether it is right, using the points below it. You do not see the judge's verdict. When you have graded {NEEDED}, each judge is compared with you: a judge you agree with 90% of the time (and that passed at most one answer you failed) counts as checked.</p>
          </div>
          <Button size="icon" variant="ghost" title="Load other answers" aria-label="Load other answers" onClick={load}><RefreshCw className="size-4" /></Button>
        </div>
        <div className="mt-3 flex items-center gap-3">
          <div className="h-2 flex-1 rounded-full bg-line overflow-hidden"><div className="h-full bg-accent transition-all" style={{ width: `${Math.min(100, (graded / NEEDED) * 100)}%` }} /></div>
          <span className="text-sm tabular shrink-0">{graded} of {NEEDED} graded</span>
        </div>
        {judges.filter((j) => j.answers_judged > 0).length > 0 && <div className="mt-3 space-y-1">
          {judges.filter((j) => j.answers_judged > 0).map((j) => <div key={j.id} className="flex flex-wrap items-center gap-2 text-sm">
            <span className="font-medium">{j.model}{j.effort ? ` @${j.effort}` : ""}</span>
            {j.compared === 0 ? <span className="text-muted">no answer graded by both of you yet</span>
              : <span className="text-muted">agrees with you on {j.agree} of {j.compared} ({pct(j.rate)}) · passed {j.false_pass} you failed · failed {j.false_fail} you passed</span>}
            {j.validated ? <Badge tone="ok">checked</Badge> : <Badge tone="warn">not checked yet</Badge>}
          </div>)}
        </div>}
      </Card>

      {batch.items.length === 0
        ? <Empty icon={<Check className="size-5" />} title="Nothing left to grade" hint="Every explanation answer from your runs has a grade. Run more tests with explanation questions to grade more." />
        : batch.items.map((it) => {
          const key = `${it.run}|${it.qid}|${it.repeat}`, mine = done[key];
          return <Card key={key} className={mine ? "p-4 opacity-60" : "p-4"}>
            <div className="text-xs text-muted">{it.qid}</div>
            <div className="font-medium mt-1">{it.question}</div>
            <div className="mt-3 grid gap-3 sm:grid-cols-2 text-sm">
              <div><div className="text-xs font-medium text-muted mb-1">A right answer covers at least {it.needed} of these</div><ul className="list-disc pl-5 space-y-0.5">{it.rubric.map((p, i) => <li key={i}>{p}</li>)}</ul></div>
              {it.mistakes.length > 0 && <div><div className="text-xs font-medium text-muted mb-1">Wrong if it says</div><ul className="list-disc pl-5 space-y-0.5">{it.mistakes.map((p, i) => <li key={i}>{p}</li>)}</ul></div>}
            </div>
            <div className="mt-3 text-xs font-medium text-muted">The answer</div>
            <div className="mt-1 max-h-72 overflow-y-auto rounded-md border border-line p-3 text-sm whitespace-pre-wrap">{it.answer}</div>
            {it.sources.length > 0 && <details className="mt-2 text-sm"><summary className="cursor-pointer text-muted text-xs">Passages it was given ({it.sources.length})</summary><ul className="mt-1 space-y-1 max-h-56 overflow-y-auto">{it.sources.map((s, i) => <li key={i} className="text-muted">{s}</li>)}</ul></details>}
            <div className="mt-3 flex items-center gap-1">
              {mine ? <Badge tone={mine === "pass" ? "ok" : mine === "fail" ? "bad" : "neutral"}>you graded: {mine}</Badge> : <>
                <span className="text-sm text-muted mr-2">Your grade:</span>
                <Button size="icon" variant="ghost" title="Right (pass)" aria-label="Right (pass)" disabled={busy === key} onClick={() => grade(it, "pass")}><Check className="size-4 text-ok" /></Button>
                <Button size="icon" variant="ghost" title="Wrong (fail)" aria-label="Wrong (fail)" disabled={busy === key} onClick={() => grade(it, "fail")}><X className="size-4 text-bad" /></Button>
                <Button size="icon" variant="ghost" title="Not sure (not counted)" aria-label="Not sure (not counted)" disabled={busy === key} onClick={() => grade(it, "unsure")}><CircleHelp className="size-4" /></Button>
              </>}
            </div>
          </Card>;
        })}
      {batch.items.length > 0 && Object.keys(done).length === batch.items.length && <div className="text-center"><Button onClick={load}><RefreshCw className="size-4" /> Next answers</Button></div>}
    </div>
  );
}
