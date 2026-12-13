// Citation quality (ALCE citation recall and precision, eval/citations.py): the run's two scores, and per answer the
// claims its sources do not back and the citations that do not help.
import { Card } from "../../ui";
import { pct } from "./shared";

export type CiteStatement = { text: string; refs: number[]; label?: string; claim?: boolean; supported?: "yes" | "partly" | "no" | null; helps: Record<string, boolean> };
export type CiteCheck = { statements: CiteStatement[]; scores: { claims: number; citations: number; helpful: number; recall: number | null; precision: number | null; derived?: number }; error: string };
export type CiteRun = { grader: string | null; summary: { answers: number; claims: number; backed?: number; supported: number; derived?: number; partly: number; unsupported?: number; uncited: number; citations: number; helpful: number; recall: number | null; precision: number | null; errors: number } | null };

// checks made before version 3 stored claim + supported instead of one label
const labelOf = (s: CiteStatement) => s.label ?? (s.claim === false ? "not_claim" : s.supported === "yes" ? "supported" : s.supported === "partly" ? "partly" : "unsupported");

export function CitationsPanel({ c }: { c: CiteRun | undefined }) {
  const s = c?.summary;
  if (!s) return null;
  const backed = s.backed ?? s.supported;
  return (
    <Card className="mt-3 p-4">
      <div className="text-[13px] text-muted mb-2">Citations (ALCE): checked by {c!.grader?.split("|")[0]} over {s.answers} answers</div>
      <div className="grid sm:grid-cols-2 gap-x-8 gap-y-1.5 text-sm">
        <div className="flex justify-between" data-tip="Statements from the documents that their citations back: stated in the cited passages, or calculated or concluded correctly from facts they state. An uncited statement counts as not backed."><span>Citation recall <span className="text-muted">({backed} of {s.claims} statements)</span></span><span className={s.recall != null && s.recall < 0.9 ? "tabular text-bad" : "tabular"}>{s.recall == null ? "–" : pct(s.recall)}</span></div>
        <div className="flex justify-between" data-tip="Citations that state all or part of the statement they sit on. The rest point to a source that does not help."><span>Citation precision <span className="text-muted">({s.helpful} of {s.citations} citations)</span></span><span className={s.precision != null && s.precision < 0.9 ? "tabular text-bad" : "tabular"}>{s.precision == null ? "–" : pct(s.precision)}</span></div>
      </div>
      <div className="text-xs text-muted mt-2">{s.derived != null ? `${s.derived} backed by a correct calculation or conclusion from cited facts · ` : ""}{s.partly} only partly backed · {s.unsupported ?? "–"} not backed ({s.uncited} with no citation){s.errors ? ` · ${s.errors} answer(s) could not be checked` : ""}. Graded by a model: a change of a few points can be noise.</div>
    </Card>
  );
}

const SAY: Record<string, string> = { partly: "Only partly backed", unsupported: "Not backed" };

export function CitationsDetail({ c }: { c: CiteCheck | null | undefined }) {
  if (!c) return null;
  const bad = c.statements.filter((s) => labelOf(s) === "partly" || labelOf(s) === "unsupported");
  const derived = c.statements.filter((s) => labelOf(s) === "derived").length;
  const useless = c.statements.flatMap((s) => (labelOf(s) !== "not_claim" ? s.refs.filter((n) => !s.helps[String(n)]).map((n) => ({ n, text: s.text })) : []));
  const sc = c.scores;
  return (
    <div><div className="text-xs uppercase tracking-wide text-muted mb-1">Citations</div>
      {c.error && <div className="text-warn">{c.error}</div>}
      <div className="text-muted">Recall {sc.recall == null ? "–" : pct(sc.recall)} · precision {sc.precision == null ? "–" : pct(sc.precision)} ({sc.helpful} of {sc.citations} citations help){derived ? ` · ${derived} derived from cited facts` : ""}</div>
      {bad.map((s, i) => <div key={i} className="text-bad">✗ {s.refs.length ? `${SAY[labelOf(s)]} by ${s.refs.map((n) => `[${n}]`).join("")}` : "No citation"}: {s.text}</div>)}
      {useless.map((u, i) => <div key={`u${i}`} className="text-warn">[{u.n}] does not help: {u.text}</div>)}
    </div>
  );
}
