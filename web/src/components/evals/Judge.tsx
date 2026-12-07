import { Check, HelpCircle, X } from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../../api";
import { Badge, Button, Card, Skeleton, cx, useToast } from "../../ui";
import { Progress, pct } from "./shared";

type JudgeRow = { id: string; model: string; compared: number; agree: number; rate: number | null; false_pass: number; false_fail: number; validated: boolean; same_as_answerer: boolean; answers_judged: number };
type Item = { run: string; qid: string; repeat: number; question: string; rubric: string[]; mistakes: string[]; needed: number; answer: string; sources: string[] };
type Batch = { items: Item[]; graded: number; available: number; left: number };

export function JudgeTab() {
  const toast = useToast();
  const [j, setJ] = useState<{ judges: JudgeRow[]; answering_model: string; saved_judge: string; labels: number; needed: number } | null>(null);
  const [batch, setBatch] = useState<Batch | null>(null);
  const [grading, setGrading] = useState(false);
  const load = () => { api<typeof j>("/api/evals/judges").then(setJ).catch((e) => toast("bad", e.message)); api<Batch>("/api/evals/grading?n=10").then(setBatch).catch(() => {}); };
  useEffect(load, []); // eslint-disable-line react-hooks/exhaustive-deps
  const grade = async (item: Item, label: "pass" | "fail" | "unsure") => {
    try { await api("/api/evals/grading", { method: "POST", json: { run: item.run, qid: item.qid, repeat: item.repeat, label } }); setBatch((b) => (b ? { ...b, items: b.items.filter((x) => x !== item), graded: b.graded + 1, left: b.left - 1 } : b)); } catch (e) { toast("bad", (e as Error).message); }
  };
  if (!j) return <Skeleton className="h-60" />;
  const item = batch?.items[0];
  return (
    <div className="space-y-4">
      <Card className="p-5">
        <div className="font-semibold">Can the judge be trusted?</div>
        <p className="text-sm text-muted mt-1">A judge model scores explanation answers. Until a person has graded about {j.needed} answers and the judge agrees on at least 90% (and wrongly passes at most one), its scores are provisional. Grade blind below: you do not see what the judge said.</p>
        <div className="mt-3 text-sm">Answering model: <b>{j.answering_model || "not set"}</b> · Saved judge: <b>{j.saved_judge || "none (the answering model judges)"}</b> · Your grades: <b>{j.labels}</b></div>
        <div className="mt-3 max-w-md"><Progress done={Math.min(j.labels, j.needed)} total={j.needed} /></div>
      </Card>
      {j.judges.length > 0 && (
        <Card className="overflow-x-auto"><table className="w-full text-sm"><thead><tr className="text-left text-[12px] text-muted border-b border-line"><th className="p-3">Judge</th><th className="p-3 text-right">Answers judged</th><th className="p-3 text-right">Compared with you</th><th className="p-3 text-right">Agreement</th><th className="p-3 text-right">Wrongly passed</th><th className="p-3 text-right">Wrongly failed</th><th className="p-3">Status</th></tr></thead>
          <tbody>{j.judges.map((r) => <tr key={r.id} className="border-b border-line last:border-0"><td className="p-3 font-medium">{r.model}{r.same_as_answerer && <div className="text-xs text-warn font-normal">same model as the answers</div>}</td><td className="p-3 text-right tabular">{r.answers_judged}</td><td className="p-3 text-right tabular">{r.compared}</td><td className="p-3 text-right tabular">{r.rate == null ? "–" : pct(r.rate)}</td><td className={cx("p-3 text-right tabular", r.false_pass > 1 && "text-bad")}>{r.false_pass}</td><td className="p-3 text-right tabular">{r.false_fail}</td><td className="p-3">{r.validated ? <Badge tone="ok">validated</Badge> : <Badge tone="warn">not yet</Badge>}</td></tr>)}</tbody></table></Card>
      )}
      <Card className="p-5">
        <div className="flex items-center justify-between"><div className="font-semibold">Grade answers</div><div className="text-xs text-muted">{batch ? `${batch.left} left to grade · ${batch.graded} graded` : ""}</div></div>
        {!grading ? (
          <div className="mt-2"><p className="text-sm text-muted">Read each answer against the checklist, then mark it right or wrong. Mark “unsure” if you cannot tell; those are skipped.</p>
            <Button className="mt-3" variant="primary" disabled={!batch || batch.left === 0} onClick={() => setGrading(true)}>{batch && batch.left ? "Start grading" : "No explanation answers to grade yet"}</Button></div>
        ) : !item ? (
          <div className="mt-3 text-sm">That is the batch. <Button size="sm" className="ml-2" onClick={() => { setGrading(false); load(); }}>Finish</Button></div>
        ) : (
          <div className="mt-3 space-y-3 text-sm">
            <div className="text-xs text-muted">{item.qid} · repeat {item.repeat}</div>
            <div className="font-medium">{item.question}</div>
            <div><div className="text-xs uppercase tracking-wide text-muted mb-1">A good answer covers (at least {item.needed})</div>{item.rubric.map((r, i) => <div key={i}>• {r}</div>)}</div>
            {item.mistakes.length > 0 && <div><div className="text-xs uppercase tracking-wide text-muted mb-1">It must not say</div>{item.mistakes.map((r, i) => <div key={i} className="text-bad">• {r}</div>)}</div>}
            <div><div className="text-xs uppercase tracking-wide text-muted mb-1">The answer</div><div className="whitespace-pre-wrap rounded-lg bg-surface2 p-3">{item.answer}</div></div>
            {item.sources.length > 0 && <details><summary className="cursor-pointer text-muted">Sources it used</summary><div className="mt-1 space-y-1 text-[13px] text-muted">{item.sources.map((s, i) => <div key={i}>{s}</div>)}</div></details>}
            <div className="flex gap-2 pt-1">
              <Button variant="primary" onClick={() => grade(item, "pass")}><Check className="size-4" /> Right</Button>
              <Button variant="danger" onClick={() => grade(item, "fail")}><X className="size-4" /> Wrong</Button>
              <Button onClick={() => grade(item, "unsure")}><HelpCircle className="size-4" /> Not sure</Button>
            </div>
          </div>
        )}
      </Card>
    </div>
  );
}
