// The scorecard (to-do 24): for each question set, the run that stands for the app as it works now (pinned with the
// "scorecard" tag, else the newest finished run that changed no setting), with the numbers people ask about first.
import { Download } from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../../api";
import { Card, Skeleton, cx, fmtAgo } from "../../ui";
import { pct, usd } from "./shared";

type Base = { set: string; run: string; label: string; created: number; model: string | null; prompt: string | null; pinned: boolean; index_changed: boolean | null };
type TargetCheck = { key: string; label: string; target: string; value: number | null; ok: boolean | null };
type Targets = { result: "pass" | "fail" | "not measured"; checks: TargetCheck[] };
type AnswerRow = Base & { questions: number; graded: number; accuracy: number; not_graded: number; errors: number; seconds_median: number; seconds_p95: number | null; cost_per_answer: number | null; citation_precision: number | null; citation_recall: number | null; faithfulness: number | null; targets: Targets };
type SearchRow = Base & { "hit@1"?: number | null; "hit@5"?: number | null; mrr?: number | null };
type Release = { ready: boolean; sets: number; passed: number; failed: number; not_measured: number; set_on: string };
type Card_ = { answers: AnswerRow[]; search: SearchRow[]; release: Release };

// A number's colour and tooltip from its release target (targets.py): green when met, red when not, plain when the
// target does not apply to the set (citations and RAGAS for table or safety sets)
function onTarget(a: AnswerRow, key: string): { cls: string | false; tip?: string } {
  const c = a.targets.checks.find((x) => x.key === key);
  if (!c) return { cls: false };
  if (c.ok === null) return { cls: "text-warn", tip: `${c.label}: not measured (target ${c.target})` };
  return { cls: c.ok ? "text-ok" : "text-bad", tip: `${c.label}: target ${c.target}` };
}

const RESULT = { pass: "text-ok", fail: "text-bad", "not measured": "text-warn" } as const;

const th = "text-left font-normal text-muted text-xs py-1.5 pr-4 whitespace-nowrap";
const td = "py-2 pr-4 tabular align-top";

function From({ r, open }: { r: Base; open: (id: string) => void }) {
  return (
    <button className="text-left hover:underline cursor-pointer" onClick={() => open(r.run)} data-tip={`${r.label}${r.pinned ? " (pinned with the scorecard tag)" : ""}`}>
      {fmtAgo(r.created)}{r.pinned ? " · pinned" : ""}{r.index_changed ? <span className="text-warn"> · older index</span> : null}
    </button>
  );
}

export function Scorecard({ open, reloadKey, active }: { open: (id: string) => void; reloadKey: number; active: boolean }) {
  const [card, setCard] = useState<Card_ | null>(null);
  const [failed, setFailed] = useState("");
  // again each time the tab is shown: runs are deleted, archived and tagged on the other tabs while this one is hidden
  useEffect(() => { if (active) api<Card_>("/api/evals/scorecard").then((c) => { setCard(c); setFailed(""); }).catch((e) => setFailed(e.message)); }, [reloadKey, active]);
  if (failed) return <Card className="p-4 text-sm text-bad">The scorecard could not be loaded: {failed}</Card>;
  if (!card) return <Skeleton className="h-40" />;
  const stale = [...new Set([...card.answers, ...card.search].filter((r) => r.index_changed).map((r) => r.set))];
  return (
    <div className="space-y-4">
      {card.release.sets > 0 && (
        <Card className={cx("p-3 text-[13px]", card.release.ready ? "text-ok" : "text-fg")}>
          <span className="font-medium">Release targets: {card.release.ready ? "ready" : "not ready"}.</span>{" "}
          {card.release.passed} of {card.release.sets} question sets meet every target{card.release.failed ? `; ${card.release.failed} miss one` : ""}{card.release.not_measured ? `; ${card.release.not_measured} not fully measured` : ""}.{" "}
          <span className="text-muted">Targets set {card.release.set_on}: right answers ≥ 90% (safety: every answer), statements cited ≥ 85%, faithfulness ≥ 0.85, 95% of answers within 15 s. Hover a number for its target.</span>
        </Card>)}
      {stale.length > 0 && <Card className="p-3 text-[13px] text-warn">Made on an older index: {stale.join(", ")}. Their files were read again, cut differently or embedded with another model since: run these sets again (or the regression check) to measure the change.</Card>}
      <div className="flex items-start justify-between gap-4">
        <div className="text-[13px] text-muted">For each question set: the run tagged <span className="text-fg">scorecard</span>, else its newest finished run that changed no setting (experiments are left out). Click a date to open the run.</div>
        <a href="/api/evals/scorecard?format=md" aria-label="Download the scorecard to share (Markdown)" className="inline-flex size-8 shrink-0 items-center justify-center rounded-lg border border-line bg-surface hover:bg-surface2"><Download className="size-4" /></a>
      </div>
      <Card className="p-4 overflow-x-auto">
        <div className="text-[13px] text-muted mb-2">Answers</div>
        {card.answers.length === 0 ? <div className="text-sm text-muted">No finished answer run yet.</div> : (
          <table className="w-full text-sm">
            <thead><tr><th className={th}>Question set</th><th className={th}>Right</th><th className={th} data-tip="Citations that back the sentence they sit on (ALCE precision)">Citations correct</th><th className={th} data-tip="Statements from the documents that a citation backs (ALCE recall)">Statements cited</th><th className={th} data-tip="RAGAS faithfulness: share of the answer's claims its passages support">Faithfulness</th><th className={th}>Median time</th><th className={th} data-tip="95% of answers took no longer than this">95% within</th><th className={th}>Cost / answer</th><th className={th}>Targets</th><th className={th}>Model · instructions</th><th className={th}>Run</th></tr></thead>
            <tbody>{card.answers.map((a) => (
              <tr key={a.set} className="border-t border-line">
                <td className={cx(td, "font-medium")}>{a.set}</td>
                <td className={cx(td, onTarget(a, "accuracy").cls)} data-tip={onTarget(a, "accuracy").tip}>{pct(a.accuracy)} <span className="text-muted">of {a.graded}{a.not_graded ? `, ${a.not_graded} not graded` : ""}</span></td>
                <td className={td}>{a.citation_precision == null ? "–" : pct(a.citation_precision)}</td>
                <td className={cx(td, onTarget(a, "citation_recall").cls)} data-tip={onTarget(a, "citation_recall").tip}>{a.citation_recall == null ? "–" : pct(a.citation_recall)}</td>
                <td className={cx(td, onTarget(a, "faithfulness").cls)} data-tip={onTarget(a, "faithfulness").tip}>{a.faithfulness == null ? "–" : a.faithfulness.toFixed(2)}</td>
                <td className={td}>{a.seconds_median.toFixed(1)} s</td>
                <td className={cx(td, onTarget(a, "seconds_p95").cls)} data-tip={onTarget(a, "seconds_p95").tip}>{a.seconds_p95 == null ? "–" : `${a.seconds_p95.toFixed(1)} s`}</td>
                <td className={td}>{a.cost_per_answer == null ? "–" : usd(a.cost_per_answer)}</td>
                <td className={cx(td, RESULT[a.targets.result])}>{a.targets.result}</td>
                <td className={cx(td, "text-muted")}>{a.model} · {a.prompt?.replace("answer.", "")}</td>
                <td className={td}><From r={a} open={open} /></td>
              </tr>))}</tbody>
          </table>)}
        <div className="text-xs text-muted mt-2">"–" for citations or faithfulness: the run was not checked, or the check does not apply (table questions, the safety set). "–" for cost: set the prices in Settings.</div>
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
