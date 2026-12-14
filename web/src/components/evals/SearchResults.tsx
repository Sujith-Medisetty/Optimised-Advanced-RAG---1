import { useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import { Badge, Card, Segmented, cx } from "../../ui";
import { pct, rankText } from "./shared";

/** Search-only runs (eval/retrieval.py): did the search find the passage holding the answer, and how high? */
type ListMetrics = { n: number; "hit@1"?: number; "hit@3"?: number; "hit@5"?: number; "hit@10"?: number; "recall@5"?: number; "recall@10"?: number; mrr?: number; "ndcg@10"?: number; "precision@5"?: number; "recall@all"?: number; complete?: number; not_found?: number };
export type SearchSummary = {
  questions: number; scored: number; abstain: number; unplaced: { qid: string; why: string }[]; not_parsed: string[];
  lists: Record<string, ListMetrics>; labels: Record<string, string>; order: string[];
  by_group: Record<string, ListMetrics>; misses: { qid: string; question: string; group: string; ranks: Record<string, number | null> }[];
  rerank_lift: Record<string, number> | null;
  sweep: { threshold: number; wrongly_refused: number | null; rightly_refused: number | null }[] | null;
  best_score: { answerable_median: number | null; absent_median: number | null };
};
export type SearchAns = {
  qid: string; group: string; question: string; verdict: string; seconds: number; error: string;
  search: { ranks?: Record<string, number | null>; pieces?: Record<string, (number | null)[]>; method?: string; labels?: string[]; best_score: number | null; note: string; warning?: string; abstain?: boolean } | null;
};

const SHORT: Record<string, string> = { returned: "Given to the assistant", reranked: "Hybrid + rerank", fused: "Hybrid, no rerank", dense: "Meaning only", sparse: "Keywords only" };
const COLS: [keyof ListMetrics, string, string][] = [
  ["hit@1", "Hit@1", "The first result holds the answer"],
  ["hit@3", "Hit@3", "A right passage is in the top 3"],
  ["hit@5", "Hit@5", "A right passage is in the top 5"],
  ["hit@10", "Hit@10", "A right passage is in the top 10"],
  ["recall@5", "Recall@5", "Share of the needed passages found in the top 5 (questions needing several quotes)"],
  ["mrr", "MRR", "Average of 1/rank of the first right passage: 1.0 = always first, 0.5 = second on average"],
  ["ndcg@10", "nDCG@10", "Rank quality of the top 10: 1.0 = every needed passage at the very top"],
  ["precision@5", "Precision@5", "Share of the top 5 that are right passages (low by nature when one passage is needed)"],
  ["complete", "All needed", "Questions with every passage they need somewhere in this list (for questions whose pieces sit far apart)"],
];
const f2 = (v?: number | null) => (v == null ? "–" : v.toFixed(2));
const cell = (k: keyof ListMetrics, v?: number) => (k === "mrr" || k === "ndcg@10" ? f2(v) : pct(v));
const shade = (k: keyof ListMetrics, v?: number) => (v == null || k === "precision@5" ? "" : v >= 0.9 ? "text-ok" : v >= 0.7 ? "" : "text-bad");

export function SearchResults({ s, answers }: { s: SearchSummary; answers: SearchAns[] }) {
  const main = s.lists.returned ?? { n: 0 };
  const lift = s.rerank_lift;
  return (
    <div className="space-y-3">
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <Big label="Found in what the assistant gets" value={main.n ? pct(1 - (main.not_found ?? 0) / main.n) : "–"} note={`a right passage among the results given (${main.n} questions)`} />
        <Big label="Ranked first" value={pct(main["hit@1"])} note="the top result holds the answer" />
        <Big label="Every needed passage given" value={pct(main.complete)} note="all the passages a question needs reached the assistant" />
        <Big label="Reranking adds" value={lift ? `${lift["hit@1"] >= 0 ? "+" : ""}${(lift["hit@1"] * 100).toFixed(1)} pts` : "–"} note={lift ? `to Hit@1 · MRR ${lift.mrr >= 0 ? "+" : ""}${lift.mrr.toFixed(2)}` : "no reranker in this run"} />
      </div>

      <Card className="p-4 overflow-x-auto">
        <div className="text-[13px] text-muted mb-2">Every stage of the search, from the same searches · hover a column for what it means</div>
        <table className="w-full text-sm tabular">
          <thead><tr className="text-left text-xs text-muted"><th className="py-1.5 pr-3 font-medium">Stage</th>{COLS.map(([k, l, tip]) => <th key={k} title={tip} className="py-1.5 px-2 font-medium text-right cursor-help">{l}</th>)}<th className="py-1.5 pl-2 font-medium text-right">Missed</th></tr></thead>
          <tbody>{s.order.map((name) => {
            const m = s.lists[name] ?? { n: 0 };
            return (
              <tr key={name} className={cx("border-t border-line", name === "returned" && "font-medium")}>
                <td className="py-1.5 pr-3" title={s.labels[name]}>{SHORT[name] ?? name}</td>
                {COLS.map(([k]) => <td key={k} className={cx("py-1.5 px-2 text-right", shade(k, m[k] as number | undefined))}>{name === "returned" && k === "hit@10" ? "–" : cell(k, m[k] as number | undefined)}</td>)}
                <td className="py-1.5 pl-2 text-right text-muted">{m.not_found ?? 0}</td>
              </tr>);
          })}</tbody>
        </table>
        <div className="text-xs text-muted mt-2">“Given to the assistant” is cut at the workspace's number of results (plus the passages links add, when links are on), so its Hit@10 is not shown. “Missed” = no right passage in that whole list. Compare “Meaning only” and “Keywords only” with “Hybrid” to see what combining them buys, and “Hybrid” with “Hybrid + rerank” to see what the reranker buys.</div>
      </Card>

      {Object.keys(s.by_group).length > 1 && (
        <Card className="p-4"><div className="text-[13px] text-muted mb-2">By kind of question (what the assistant gets)</div>
          <div className="grid sm:grid-cols-2 gap-x-8 gap-y-1.5">{Object.entries(s.by_group).map(([g, m]) => <div key={g} className="flex justify-between text-sm"><span>{g} <span className="text-muted">({m.n})</span></span><span className="tabular"><span className={shade("hit@5", m["hit@5"])}>{pct(m["hit@5"])} in top 5</span><span className="text-muted"> · MRR {f2(m.mrr)}</span></span></div>)}</div>
        </Card>
      )}

      {s.sweep && (
        <Card className="p-4"><div className="text-[13px] text-muted mb-2">Refusing when the best rerank score is low: what each threshold would do (median score: answerable {f2(s.best_score.answerable_median)}, not in the document {f2(s.best_score.absent_median)})</div>
          <table className="text-sm tabular"><thead><tr className="text-xs text-muted text-left"><th className="pr-6 py-1 font-medium">Threshold</th><th className="pr-6 py-1 font-medium">Answerable wrongly refused</th><th className="py-1 font-medium">Not-in-document rightly refused</th></tr></thead>
            <tbody>{s.sweep.map((r) => <tr key={r.threshold} className="border-t border-line"><td className="pr-6 py-1">{r.threshold.toFixed(1)}</td><td className={cx("pr-6 py-1", (r.wrongly_refused ?? 0) > 0.05 && "text-bad")}>{pct(r.wrongly_refused)}</td><td className="py-1">{pct(r.rightly_refused)}</td></tr>)}</tbody></table>
          <div className="text-xs text-muted mt-2">A good threshold refuses most not-in-document questions while wrongly refusing almost no answerable ones. Scores belong to this reranker: pick again if it changes.</div>
        </Card>
      )}

      {(s.unplaced.length > 0 || s.not_parsed.length > 0) && (
        <Card className="p-4 text-sm space-y-1">
          {s.unplaced.length > 0 && <div className="text-warn">{s.unplaced.length} question(s) could not be scored: no evidence quote or page to find · <span className="text-xs">{s.unplaced.slice(0, 10).map((u) => u.qid).join(", ")}{s.unplaced.length > 10 ? " …" : ""}</span></div>}
          {s.not_parsed.length > 0 && <div className="text-warn">{s.not_parsed.length} question(s) have a quote that is not in the indexed text (lost in parsing, or the quote is wrong): {s.not_parsed.slice(0, 10).join(", ")}</div>}
        </Card>
      )}

      <SearchAnswers answers={answers} order={s.order} />
    </div>
  );
}

function Big({ label, value, note }: { label: string; value: string; note: string }) {
  return <Card className="p-4"><div className="text-xs text-muted">{label}</div><div className="text-2xl font-semibold tabular mt-1">{value}</div><div className="text-xs text-muted mt-1">{note}</div></Card>;
}

function SearchAnswers({ answers, order }: { answers: SearchAns[]; order: string[] }) {
  const [show, setShow] = useState<"miss" | "low" | "all">("miss");
  const [open, setOpen] = useState<string | null>(null);
  const placed = answers.filter((a) => a.search?.ranks);
  const low = (a: SearchAns) => { const r = a.search?.ranks?.returned; return r != null && r > 1; };
  const rows = answers.filter((a) => show === "all" || (show === "miss" ? a.verdict === "fail" || a.verdict === "error" : low(a)));
  return (
    <div className="mt-6">
      <div className="mb-3"><Segmented label="Show" value={show} onChange={setShow} items={[{ id: "miss", label: "Not found", count: answers.filter((a) => a.verdict === "fail" || a.verdict === "error").length }, { id: "low", label: "Found, not first", count: placed.filter(low).length }, { id: "all", label: "All", count: answers.length }]} /></div>
      {rows.length === 0 ? <div className="text-sm text-muted py-6 text-center">Nothing to show here.</div> : (
        <div className="space-y-2">{rows.map((a) => {
          const isOpen = open === a.qid;
          const r = a.search?.ranks;
          return (
            <Card key={a.qid} className="overflow-hidden">
              <button className="w-full text-left p-3.5 flex items-start gap-3 cursor-pointer hover:bg-surface2/60" onClick={() => setOpen(isOpen ? null : a.qid)}>
                {isOpen ? <ChevronDown className="size-4 mt-1 shrink-0" /> : <ChevronRight className="size-4 mt-1 shrink-0" />}
                <div className="min-w-0 flex-1"><div className="text-sm font-medium">{a.qid} <span className="text-muted font-normal">· {a.group}</span></div><div className="text-sm text-muted mt-0.5 line-clamp-2">{a.question}</div></div>
                <div className="flex items-center gap-2 shrink-0"><span className="text-xs text-muted tabular">{r ? rankText(r.returned) : a.search?.abstain ? `best score ${f2(a.search.best_score)}` : ""}</span><Badge tone={a.verdict === "pass" ? "ok" : a.verdict === "unscored" ? "neutral" : "bad"}>{a.verdict === "pass" ? "found" : a.verdict === "fail" ? "not found" : a.verdict === "unscored" ? (a.search?.abstain ? "not in document" : "unscored") : "error"}</Badge></div>
              </button>
              {isOpen && (
                <div className="border-t border-line p-4 text-sm space-y-2">
                  {a.error && <div className="text-bad">{a.error}</div>}
                  {a.search?.warning && <div className="text-warn">{a.search.warning}</div>}
                  {r ? (
                    <>
                      <div className="text-xs text-muted">Right passages placed by {a.search?.method === "quote" ? "the evidence quote" : "the expected page"}{a.search?.labels?.length ? `: ${a.search.labels.map((l) => `“${l.length > 90 ? l.slice(0, 90) + "…" : l}”`).join(" · ")}` : ""}</div>
                      <div className="grid sm:grid-cols-5 gap-2">{order.map((n) => <div key={n} className="rounded-lg border border-line p-2"><div className="text-xs text-muted">{SHORT[n]}</div><div className={cx("font-medium tabular", r[n] == null ? "text-bad" : r[n] === 1 ? "text-ok" : "")}>{rankText(r[n])}</div>{(a.search?.pieces?.[n]?.length ?? 0) > 1 && <div className="text-xs text-muted">each quote: {a.search!.pieces![n].map(rankText).join(", ")}</div>}</div>)}</div>
                      <div className="text-xs text-muted">Best rerank score {f2(a.search?.best_score)} · {a.seconds}s</div>
                    </>
                  ) : <div className="text-muted">{a.search?.note || "Not scored."}{a.search?.abstain ? ` Best rerank score ${f2(a.search.best_score)}: a low score lets the assistant say it is not in the documents.` : ""}</div>}
                </div>
              )}
            </Card>);
        })}</div>
      )}
    </div>
  );
}
