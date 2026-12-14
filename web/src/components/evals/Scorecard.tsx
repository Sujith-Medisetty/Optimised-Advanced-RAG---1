// The scorecard (to-do 24): for each question set, the run that stands for the app as it works now (pinned with the
// "scorecard" tag, else the newest finished run that changed no setting), with the numbers people ask about first.
import { Download } from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../../api";
import { Card, Skeleton, cx, fmtAgo } from "../../ui";
import { pct, usd } from "./shared";

type Base = { set: string; run: string; label: string; created: number; model: string | null; prompt: string | null; pinned: boolean; index_changed: boolean | null };
type AnswerRow = Base & { questions: number; graded: number; accuracy: number; not_graded: number; errors: number; seconds_median: number; cost_per_answer: number | null; citation_precision: number | null; citation_recall: number | null };
type SearchRow = Base & { "hit@1"?: number | null; "hit@5"?: number | null; mrr?: number | null };
type Card_ = { answers: AnswerRow[]; search: SearchRow[] };

const th = "text-left font-normal text-muted text-xs py-1.5 pr-4 whitespace-nowrap";
const td = "py-2 pr-4 tabular align-top";

function From({ r, open }: { r: Base; open: (id: string) => void }) {
  return (
    <button className="text-left hover:underline cursor-pointer" onClick={() => open(r.run)} data-tip={`${r.label}${r.pinned ? " (pinned with the scorecard tag)" : ""}`}>
      {fmtAgo(r.created)}{r.pinned ? " · pinned" : ""}{r.index_changed ? <span className="text-warn"> · older index</span> : null}
    </button>
  );
}

export function Scorecard({ open, reloadKey }: { open: (id: string) => void; reloadKey: number }) {
  const [card, setCard] = useState<Card_ | null>(null);
  const [failed, setFailed] = useState("");
  useEffect(() => { api<Card_>("/api/evals/scorecard").then(setCard).catch((e) => setFailed(e.message)); }, [reloadKey]);
  if (failed) return <Card className="p-4 text-sm text-bad">The scorecard could not be loaded: {failed}</Card>;
  if (!card) return <Skeleton className="h-40" />;
  const stale = [...new Set([...card.answers, ...card.search].filter((r) => r.index_changed).map((r) => r.set))];
  return (
    <div className="space-y-4">
      {stale.length > 0 && <Card className="p-3 text-[13px] text-warn">Made on an older index: {stale.join(", ")}. Their files were read again, cut differently or embedded with another model since: run these sets again (or the regression check) to measure the change.</Card>}
      <div className="flex items-start justify-between gap-4">
        <div className="text-[13px] text-muted">For each question set: the run tagged <span className="text-fg">scorecard</span>, else its newest finished run that changed no setting (experiments are left out). Click a date to open the run.</div>
        <a href="/api/evals/scorecard?format=md" aria-label="Download the scorecard to share (Markdown)" className="inline-flex size-8 shrink-0 items-center justify-center rounded-lg border border-line bg-surface hover:bg-surface2"><Download className="size-4" /></a>
      </div>
      <Card className="p-4 overflow-x-auto">
        <div className="text-[13px] text-muted mb-2">Answers</div>
        {card.answers.length === 0 ? <div className="text-sm text-muted">No finished answer run yet.</div> : (
          <table className="w-full text-sm">
            <thead><tr><th className={th}>Question set</th><th className={th}>Right</th><th className={th} data-tip="Citations that back the sentence they sit on (ALCE precision)">Citations correct</th><th className={th} data-tip="Statements from the documents that a citation backs (ALCE recall)">Statements cited</th><th className={th}>Median time</th><th className={th}>Cost / answer</th><th className={th}>Model · instructions</th><th className={th}>Run</th></tr></thead>
            <tbody>{card.answers.map((a) => (
              <tr key={a.set} className="border-t border-line">
                <td className={cx(td, "font-medium")}>{a.set}</td>
                <td className={cx(td, a.accuracy < 0.9 && "text-warn")}>{pct(a.accuracy)} <span className="text-muted">of {a.graded}{a.not_graded ? `, ${a.not_graded} not graded` : ""}</span></td>
                <td className={td}>{a.citation_precision == null ? "–" : pct(a.citation_precision)}</td>
                <td className={td}>{a.citation_recall == null ? "–" : pct(a.citation_recall)}</td>
                <td className={td}>{a.seconds_median.toFixed(1)} s</td>
                <td className={td}>{a.cost_per_answer == null ? "–" : usd(a.cost_per_answer)}</td>
                <td className={cx(td, "text-muted")}>{a.model} · {a.prompt?.replace("answer.", "")}</td>
                <td className={td}><From r={a} open={open} /></td>
              </tr>))}</tbody>
          </table>)}
        <div className="text-xs text-muted mt-2">"–" for citations: the run was not checked. "–" for cost: set the prices in Settings.</div>
      </Card>
      <Card className="p-4 overflow-x-auto">
        <div className="text-[13px] text-muted mb-2">Search: the right passage among what the assistant is given</div>
        {card.search.length === 0 ? <div className="text-sm text-muted">No finished search-only run yet.</div> : (
          <table className="w-full text-sm">
            <thead><tr><th className={th}>Question set</th><th className={th}>First result right</th><th className={th}>In the top 5</th><th className={th} data-tip="Mean reciprocal rank: 1.00 when the right passage is always first">MRR</th><th className={th}>Run</th></tr></thead>
            <tbody>{card.search.map((x) => (
              <tr key={x.set} className="border-t border-line">
                <td className={cx(td, "font-medium")}>{x.set}</td>
                <td className={td}>{x["hit@1"] == null ? "–" : pct(x["hit@1"])}</td>
                <td className={td}>{x["hit@5"] == null ? "–" : pct(x["hit@5"])}</td>
                <td className={td}>{x.mrr == null ? "–" : x.mrr.toFixed(2)}</td>
                <td className={td}><From r={x} open={open} /></td>
              </tr>))}</tbody>
          </table>)}
      </Card>
      <div className="text-xs text-muted">Also proven on every code change, without a model: the permission matrix (nobody reaches another person's private files), the failure drills, backup and restore, and the dependency scan.</div>
    </div>
  );
}
