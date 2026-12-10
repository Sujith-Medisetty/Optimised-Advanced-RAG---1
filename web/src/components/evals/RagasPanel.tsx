import { useState } from "react";
import { Card, cx } from "../../ui";

// RAGAS scores of a run (eval/ragas_eval.py): a second opinion from an outside library, beside our own scores.
export type RagasScores = { version: number; scores: Record<string, number | null>; skipped: Record<string, string>; failed: Record<string, string>; contexts?: number; claims?: number; unsupported?: { claim: string; why: string }[]; missing?: { claim: string; why: string }[]; expected_facts?: number };
export type RagasRun = {
  available: boolean; grader: string | null; graders: string[]; metrics: string[]; defaults: string[]; labels: Record<string, string>;
  summary: { answers: number; order: string[]; metrics: Record<string, { mean: number | null; n: number; failed: number; label: string }> } | null;
};
type RagasAns = { qid: string; repeat: number; question: string; verdict: string; ragas?: RagasScores | null };

const HELP: Record<string, string> = {
  faithfulness: "Share of each answer's claims that the passages it was given back up. Below 1 = something in the answer is not in the sources (made up, or from the model's own knowledge).",
  answer_relevancy: "Does the answer address the question asked. Low = it drifts or dodges.",
  factual_correctness: "Share of the expected answer's facts that the answer gives (judged with the question). Extra correct detail does not lower it.",
  context_recall: "Share of the expected answer that the passages given contain. A model's opinion: the search scores are measured.",
  context_precision: "Were the passages given useful, the best first. A model's opinion.",
};
const pct = (v: number | null | undefined) => (v == null ? "–" : `${Math.round(v * 100)}%`);
const tone = (v: number | null | undefined) => (v == null ? "" : v >= 0.9 ? "text-ok" : v >= 0.7 ? "" : "text-bad");

export function RagasPanel({ r, answers }: { r: RagasRun | undefined; answers: RagasAns[] }) {
  const [open, setOpen] = useState(false), [openMiss, setOpenMiss] = useState(false);
  if (!r?.summary) return null;
  const s = r.summary;
  const version = Number((r.grader ?? "").split("|ragas")[1] ?? "0");
  const old = version === 1;  // scored before the 10 Dec fixes
  const missed = answers.filter((a) => (a.ragas?.missing?.length ?? 0) > 0)
    .sort((a, b) => (a.ragas?.scores.factual_correctness ?? 1) - (b.ragas?.scores.factual_correctness ?? 1));
  const flagged = answers.filter((a) => (a.ragas?.unsupported?.length ?? 0) > 0)
    .sort((a, b) => (a.ragas?.scores.faithfulness ?? 1) - (b.ragas?.scores.faithfulness ?? 1));
  return (
    <Card className="mt-3 p-4">
      <div className="flex items-baseline justify-between gap-3">
        <div className="text-[13px] text-muted">RAGAS scores <span className="text-xs">(a second opinion from the RAGAS library · {s.answers} answers · graded by {r.grader?.split("|")[0]})</span></div>
      </div>
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-3 mt-2">
        {s.order.map((m) => { const v = s.metrics[m]; return (
          <div key={m} title={HELP[m]} className="rounded-lg border border-line p-3">
            <div className="text-xs text-muted">{v.label}</div>
            <div className={cx("text-xl font-semibold tabular", tone(v.mean))}>{pct(v.mean)}</div>
            <div className="text-xs text-muted">{v.n} scored{v.failed ? `, ${v.failed} failed` : ""}</div>
          </div>
        ); })}
      </div>
      {version === 2 && <div className="text-xs text-muted mt-2">Scored with version 2: citation markers like [1] and bracketed asides in expected answers could still cause a few false flags (fixed in version 3). Score again to update.</div>}
      {old && <div className="text-sm text-warn mt-2">Scored with the first version (before 10 Dec): its factual correctness is wrong (short expected answers were checked without their question, and correct extra detail counted against the answer), and passages lacked their section names. Score this run with RAGAS again.</div>}
      {missed.length > 0 && <div className="mt-3">
        <button className="text-sm text-accent cursor-pointer" onClick={() => setOpenMiss(!openMiss)}>{openMiss ? "Hide" : "Show"} the {missed.length} answer{missed.length === 1 ? "" : "s"} missing part of the expected answer</button>
        {openMiss && <div className="mt-2 space-y-3">{missed.map((a) => (
          <div key={`${a.qid}-${a.repeat}`} className="text-sm border-l-2 border-warn pl-3">
            <div><span className="text-muted">{a.qid}</span> · factual correctness {pct(a.ragas?.scores.factual_correctness)} · our verdict: {a.verdict}</div>
            <div className="text-muted">{a.question}</div>
            <ul className="mt-1 list-disc pl-5">{a.ragas?.missing?.map((u, i) => <li key={i}>{u.claim}<span className="block text-xs text-muted">{u.why}</span></li>)}</ul>
          </div>
        ))}</div>}
      </div>}
      {flagged.length > 0 && <div className="mt-3">
        <button className="text-sm text-accent cursor-pointer" onClick={() => setOpen(!open)}>{open ? "Hide" : "Show"} the {flagged.length} answer{flagged.length === 1 ? "" : "s"} with claims the passages do not back up</button>
        {open && <div className="mt-2 space-y-3">{flagged.map((a) => (
          <div key={`${a.qid}-${a.repeat}`} className="text-sm border-l-2 border-warn pl-3">
            <div><span className="text-muted">{a.qid}</span> · faithfulness {pct(a.ragas?.scores.faithfulness)} · our verdict: {a.verdict}</div>
            <div className="text-muted">{a.question}</div>
            <ul className="mt-1 list-disc pl-5">{a.ragas?.unsupported?.map((u, i) => <li key={i}>{u.claim}<span className="block text-xs text-muted">{u.why}</span></li>)}</ul>
          </div>
        ))}</div>}
      </div>}
      <div className="text-xs text-muted mt-3">RAGAS grades with a model, so its scores move a little between gradings. Not-in-the-document questions are not RAGAS-scored. A claim flagged here can still be true (the model may know it); it means the sources given did not say it.</div>
    </Card>
  );
}

// Per answer: the RAGAS scores beside our verdict (collapsed row) and their details (opened answer).
export const RAGAS_SHORT: Record<string, string> = { faithfulness: "Faithful", answer_relevancy: "Relevant", factual_correctness: "Facts", context_recall: "Ctx recall", context_precision: "Ctx precision" };
const ORDER = ["faithfulness", "answer_relevancy", "factual_correctness", "context_recall", "context_precision"];
export const RAGAS_LOW = 0.7;  // below this a score is shown red and the answer counts as "RAGAS flags"
export const ragasFlagged = (r: RagasScores | null | undefined) => !!r && Object.values(r.scores).some((v) => v != null && v < RAGAS_LOW);

export function RagasChips({ r }: { r: RagasScores | null | undefined }) {
  if (!r) return null;
  return <span className="flex flex-wrap items-center gap-1">{ORDER.filter((m) => m in r.scores).map((m) => { const v = r.scores[m];
    return <span key={m} title={`RAGAS ${RAGAS_SHORT[m]}: ${pct(v)}. ${HELP[m]}`} className={cx("rounded border border-line px-1.5 py-0.5 text-[11px] tabular", v != null && v < RAGAS_LOW ? "text-bad border-bad/40" : v != null && v >= 0.9 ? "text-ok" : "text-muted")}>{RAGAS_SHORT[m]} {pct(v)}</span>; })}</span>;
}

export function RagasDetail({ r }: { r: RagasScores | null | undefined }) {
  if (!r) return null;
  const skipped = Object.entries(r.skipped ?? {}), failed = Object.entries(r.failed ?? {});
  return (
    <div><div className="text-xs uppercase tracking-wide text-muted mb-1">RAGAS (second opinion)</div>
      <div className="grid sm:grid-cols-2 gap-x-6 gap-y-0.5">{ORDER.filter((m) => m in r.scores).map((m) => (
        <div key={m} className="flex justify-between" title={HELP[m]}><span>{RAGAS_SHORT[m]}</span><span className={cx("tabular", tone(r.scores[m]))}>{pct(r.scores[m])}</span></div>
      ))}</div>
      <div className="text-xs text-muted mt-1">{r.claims != null ? `${r.claims} claims checked against ${r.contexts ?? 0} passages` : ""}{r.expected_facts != null ? `${r.claims != null ? " · " : ""}${r.expected_facts} expected facts` : ""}</div>
      {(r.unsupported?.length ?? 0) > 0 && <div className="mt-1.5"><div className="text-warn">Not backed by its passages:</div><ul className="list-disc pl-5">{r.unsupported!.map((u, i) => <li key={i}>{u.claim}<span className="block text-xs text-muted">{u.why}</span></li>)}</ul></div>}
      {(r.missing?.length ?? 0) > 0 && <div className="mt-1.5"><div className="text-warn">Expected, but not in the answer:</div><ul className="list-disc pl-5">{r.missing!.map((u, i) => <li key={i}>{u.claim}<span className="block text-xs text-muted">{u.why}</span></li>)}</ul></div>}
      {skipped.length > 0 && <div className="text-xs text-muted mt-1">Not scored: {skipped.map(([m, why]) => `${RAGAS_SHORT[m] ?? m} (${why})`).join("; ")}</div>}
      {failed.length > 0 && <div className="text-xs text-bad mt-1">Failed: {failed.map(([m, why]) => `${RAGAS_SHORT[m] ?? m} (${why})`).join("; ")}</div>}
    </div>
  );
}
