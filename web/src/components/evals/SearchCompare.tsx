import { Card, cx, fmtTok } from "../../ui";
import { pct } from "./shared";

// Compare for two search-only runs: where the right passage ranked, before -> after. No answers, judges, chat-model
// tokens or time: a search-only run uses none of them (its time is mostly the network).
export type SearchCompareData = {
  questions: number; only_before: string[]; only_after: string[]; order: string[]; labels: Record<string, string>;
  metrics: string[]; lists: Record<string, Record<string, [number | null, number | null]>>;
  moved: { qid: string; question: string; group: string; before: number | null; after: number | null; better: boolean }[];
  better: number; worse: number; p: number; rerank_tokens: [number, number];
};

const NAMES: Record<string, string> = {
  "hit@1": "Right passage ranked 1st", "hit@3": "In the top 3", "hit@5": "In the top 5", "hit@10": "In the top 10",
  mrr: "MRR (1 ÷ rank, averaged)", "ndcg@10": "nDCG@10", "recall@5": "Recall@5 (all pieces in the top 5)", not_found: "Not found at all",
};

function rank(r: number | null): string { return r == null ? "not found" : `#${r}`; }

export function SearchCompare({ s }: { s: SearchCompareData }) {
  const main = s.lists.returned ?? {};
  const [ta, tb] = s.rerank_tokens;
  const tokPct = ta > 0 ? ((tb - ta) / ta) * 100 : null;
  return (
    <div>
      <div className="grid md:grid-cols-2 gap-3">
        <Card className="p-4"><div className="text-[13px] text-muted mb-2">What the assistant is given ({s.questions} questions in common)</div>
          <div className="space-y-1.5">{s.metrics.map((m) => {
            const [a, b] = main[m] ?? [null, null];
            if (a == null || b == null) return null;
            const isCount = m === "not_found", isRatio = m === "mrr" || m.startsWith("ndcg");
            const up = isCount ? b < a : b > a, down = isCount ? b > a : b < a;
            const show = (v: number) => isCount ? String(v) : isRatio ? v.toFixed(2) : pct(v);
            return <div key={m} className="flex justify-between text-sm"><span>{NAMES[m] ?? m}</span><span className={cx("tabular", up && "text-ok", down && "text-bad")}>{show(a)} → {show(b)}</span></div>;
          })}</div></Card>
        <Card className="p-4"><div className="text-[13px] text-muted mb-2">Questions that moved</div>
          <div className="text-2xl font-semibold tabular"><span className="text-ok">{s.better} higher</span> · <span className={cx(s.worse > 0 && "text-bad")}>{s.worse} lower</span></div>
          <div className="text-xs text-muted mt-1">{s.questions - s.better - s.worse} ranked the same. Chance of a split this lopsided with no real change: {s.p >= 0.995 ? "100%" : `${(s.p * 100).toFixed(0)}%`} (under 5% counts as real).</div>
          <div className="text-[13px] text-muted mt-4 mb-1">Reranking cost (Voyage tokens)</div>
          <div className="text-sm tabular">{fmtTok(ta)} → {fmtTok(tb)}{tokPct != null && <span className={cx("ml-1", tokPct < -1 && "text-ok", tokPct > 1 && "text-bad")}>({tokPct > 0 ? "+" : ""}{tokPct.toFixed(0)}%)</span>}</div>
          {(s.only_before.length > 0 || s.only_after.length > 0) && <div className="text-xs text-warn mt-2">Left out, asked in one run only: {[...s.only_before, ...s.only_after].join(", ")}</div>}
        </Card>
      </div>
      <Card className="mt-3 p-4"><div className="text-[13px] text-muted mb-2">Ranked 1st at each search step</div>
        <div className="space-y-1.5">{s.order.map((name) => {
          const [a, b] = s.lists[name]?.["hit@1"] ?? [null, null];
          if (a == null || b == null) return null;
          return <div key={name} className="flex justify-between text-sm"><span>{s.labels[name] ?? name}</span><span className={cx("tabular", b > a && "text-ok", b < a && "text-bad")}>{pct(a)} → {pct(b)}</span></div>;
        })}</div></Card>
      <div className="mt-5 mb-2 text-[13px] text-muted">Questions whose right passage moved ({s.moved.length})</div>
      {s.moved.length === 0 ? <div className="text-sm text-muted">None: every right passage ranked the same in both runs.</div> : (
        <div className="space-y-1.5">{s.moved.map((q) => <Card key={q.qid} className="p-3 flex items-center gap-3 text-sm"><div className="min-w-0 flex-1"><span className="font-medium">{q.qid}</span> <span className="text-muted">{q.question}</span></div><span className={cx("tabular shrink-0", q.better ? "text-ok" : "text-bad")}>{rank(q.before)} → {rank(q.after)}</span></Card>)}</div>
      )}
    </div>
  );
}
