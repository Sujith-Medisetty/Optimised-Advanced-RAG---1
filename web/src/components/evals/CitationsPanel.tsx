// Citation quality (ALCE citation recall and precision, eval/citations.py): the run's two scores, and per answer the
// claims its sources do not back and the citations that do not help.
import { Card } from "../../ui";
import { pct } from "./shared";

export type CiteStatement = { text: string; refs: number[]; claim: boolean; supported: "yes" | "partly" | "no" | null; helps: Record<string, boolean> };
export type CiteCheck = { statements: CiteStatement[]; scores: { claims: number; supported: number; citations: number; helpful: number; recall: number | null; precision: number | null }; error: string };
export type CiteRun = { grader: string | null; summary: { answers: number; claims: number; supported: number; partly: number; uncited: number; citations: number; helpful: number; recall: number | null; precision: number | null; errors: number } | null };

export function CitationsPanel({ c }: { c: CiteRun | undefined }) {
  const s = c?.summary;
  if (!s) return null;
  return (
    <Card className="mt-3 p-4">
      <div className="text-[13px] text-muted mb-2">Citations (ALCE): checked by {c!.grader?.split("|")[0]} over {s.answers} answers</div>
      <div className="grid sm:grid-cols-2 gap-x-8 gap-y-1.5 text-sm">
        <div className="flex justify-between" data-tip="Statements taken from the documents whose cited sources fully back them. A statement with no citation counts as not backed."><span>Citation recall <span className="text-muted">({s.supported} of {s.claims} statements)</span></span><span className={s.recall != null && s.recall < 0.9 ? "tabular text-bad" : "tabular"}>{s.recall == null ? "–" : pct(s.recall)}</span></div>
        <div className="flex justify-between" data-tip="Citations that back (all or part of) the statement they sit on. The rest point to a source that does not help."><span>Citation precision <span className="text-muted">({s.helpful} of {s.citations} citations)</span></span><span className={s.precision != null && s.precision < 0.9 ? "tabular text-bad" : "tabular"}>{s.precision == null ? "–" : pct(s.precision)}</span></div>
      </div>
      <div className="text-xs text-muted mt-2">{s.partly} statement(s) only partly backed · {s.uncited} with no citation{s.errors ? ` · ${s.errors} answer(s) could not be checked` : ""}. Graded by a model: a change of a few points can be noise.</div>
    </Card>
  );
}

export function CitationsDetail({ c }: { c: CiteCheck | null | undefined }) {
  if (!c) return null;
  const bad = c.statements.filter((s) => s.claim && s.supported !== "yes");
  const useless = c.statements.flatMap((s) => (s.claim ? s.refs.filter((n) => !s.helps[String(n)]).map((n) => ({ n, text: s.text })) : []));
  const sc = c.scores;
  return (
    <div><div className="text-xs uppercase tracking-wide text-muted mb-1">Citations</div>
      {c.error && <div className="text-warn">{c.error}</div>}
      <div className="text-muted">Recall {sc.recall == null ? "–" : pct(sc.recall)} ({sc.supported} of {sc.claims} statements backed) · precision {sc.precision == null ? "–" : pct(sc.precision)} ({sc.helpful} of {sc.citations} citations help)</div>
      {bad.map((s, i) => <div key={i} className="text-bad">✗ {s.refs.length ? (s.supported === "partly" ? "Only partly backed" : "Not backed") + ` by ${s.refs.map((n) => `[${n}]`).join("")}` : "No citation"}: {s.text}</div>)}
      {useless.map((u, i) => <div key={`u${i}`} className="text-warn">[{u.n}] does not help: {u.text}</div>)}
    </div>
  );
}
