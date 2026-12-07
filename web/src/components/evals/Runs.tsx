import { Download, FlaskConical } from "lucide-react";
import { useMemo, useState } from "react";
import { Badge, Button, Card, Empty, cx, fmtAgo, fmtNum } from "../../ui";
import { type RunRow, num, pct, secs, usd } from "./shared";

function Scatter({ runs, open }: { runs: RunRow[]; open: (id: string) => void }) {
  const pts = runs.filter((r) => num(r.summary.accuracy) != null && num(r.summary.input_tokens_mean) != null);
  if (pts.length < 2) return null;
  const xs = pts.map((r) => num(r.summary.input_tokens_mean)!), ys = pts.map((r) => num(r.summary.accuracy)!);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const W = 560, H = 170, P = 34;
  const sx = (x: number) => P + (x1 === x0 ? 0.5 : (x - x0) / (x1 - x0)) * (W - 2 * P), sy = (y: number) => H - P - (y1 === y0 ? 0.5 : (y - y0) / (y1 - y0)) * (H - 2 * P);
  return (
    <Card className="p-4 mb-4"><div className="text-[13px] text-muted mb-1">Accuracy against tokens read per answer: up and to the left is better. Click a point to open the run.</div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full max-w-2xl" role="img" aria-label="Accuracy against tokens per answer for each run">
        <line x1={P} y1={H - P} x2={W - P / 2} y2={H - P} stroke="currentColor" opacity={0.2} /><line x1={P} y1={P / 2} x2={P} y2={H - P} stroke="currentColor" opacity={0.2} />
        <text x={W - P / 2} y={H - 8} textAnchor="end" fontSize="10" fill="currentColor" opacity={0.6}>tokens read per answer ({fmtNum(Math.round(x0))} – {fmtNum(Math.round(x1))})</text>
        <text x={4} y={14} fontSize="10" fill="currentColor" opacity={0.6}>accuracy {pct(y1)}</text><text x={4} y={H - P} fontSize="10" fill="currentColor" opacity={0.6}>{pct(y0)}</text>
        {pts.map((r) => <g key={r.id} className="cursor-pointer" onClick={() => open(r.id)}><circle cx={sx(num(r.summary.input_tokens_mean)!)} cy={sy(num(r.summary.accuracy)!)} r={6} className="fill-accent" opacity={0.85} /><title>{`${r.label}: ${pct(r.summary.accuracy)}, ${fmtNum(Math.round(num(r.summary.input_tokens_mean)!))} tokens`}</title></g>)}
      </svg>
    </Card>
  );
}

export function Runs({ runs, open, compare, showArchived, setShowArchived }: { runs: RunRow[]; open: (id: string) => void; compare: (a: string, b: string) => void; showArchived: boolean; setShowArchived: (v: boolean) => void }) {
  const [picked, setPicked] = useState<string[]>([]);
  const [set, setSet] = useState("all"), [tag, setTag] = useState("all"), [text, setText] = useState("");
  const sets = useMemo(() => ["all", ...Array.from(new Set(runs.map((r) => r.set)))], [runs]);
  const tags = useMemo(() => ["all", ...Array.from(new Set(runs.flatMap((r) => r.tags)))], [runs]);
  const rows = runs.filter((r) => (set === "all" || r.set === set) && (tag === "all" || r.tags.includes(tag)) && r.label.toLowerCase().includes(text.toLowerCase()));
  const toggle = (id: string) => setPicked((p) => (p.includes(id) ? p.filter((x) => x !== id) : [...p.slice(-1), id]));
  if (runs.length === 0 && !showArchived) return <Empty icon={<FlaskConical className="size-5" />} title="No runs yet" hint="Start one from the New run tab. A Quick check is a cheap way to begin." />;
  return (
    <div>
      <div className="flex flex-wrap items-center gap-2 mb-3">
        <input aria-label="Search runs by name" placeholder="Search runs…" value={text} onChange={(e) => setText(e.target.value)} className="h-8 rounded-lg border border-line bg-surface px-2.5 text-[13px] w-44" />
        <select aria-label="Question set" value={set} onChange={(e) => setSet(e.target.value)} className="h-8 rounded-lg border border-line bg-surface px-2 text-[13px]">{sets.map((s) => <option key={s} value={s}>{s === "all" ? "All sets" : s}</option>)}</select>
        <select aria-label="Tag" value={tag} onChange={(e) => setTag(e.target.value)} className="h-8 rounded-lg border border-line bg-surface px-2 text-[13px]">{tags.map((s) => <option key={s} value={s}>{s === "all" ? "All tags" : s}</option>)}</select>
        <label className="text-[13px] text-muted flex items-center gap-1.5 cursor-pointer"><input type="checkbox" checked={showArchived} onChange={(e) => setShowArchived(e.target.checked)} /> Show archived</label>
        <div className="flex-1" />
        <Button variant="primary" size="sm" disabled={picked.length !== 2} onClick={() => compare(picked[0], picked[1])}>{picked.length === 2 ? "Compare the two selected" : "Tick two runs to compare"}</Button>
      </div>
      <Scatter runs={rows} open={open} />
      <Card className="overflow-x-auto"><table className="w-full text-sm">
        <thead><tr className="text-left text-[12px] text-muted border-b border-line"><th className="p-3 w-10"></th><th className="p-3">Run</th><th className="p-3 text-right">Accuracy</th><th className="p-3 text-right">Median time</th><th className="p-3 text-right">Tokens in</th><th className="p-3 text-right">Searches</th><th className="p-3 text-right">Run cost</th><th className="p-3 w-10"></th></tr></thead>
        <tbody>{rows.map((r) => (
          <tr key={r.id} className={cx("border-b border-line last:border-0 hover:bg-surface2/50", r.archived && "opacity-60")}>
            <td className="p-3"><input type="checkbox" aria-label={`Select ${r.label} to compare`} checked={picked.includes(r.id)} onChange={() => toggle(r.id)} /></td>
            <td className="p-3"><button className="text-left cursor-pointer hover:underline" onClick={() => open(r.id)}><div className="font-medium">{r.label} {r.tags.map((t) => <Badge key={t} tone="accent" className="ml-1">{t}</Badge>)}</div><div className="text-xs text-muted">{r.set} · {r.repeats}× · {fmtAgo(r.created)}{r.status !== "done" ? ` · ${r.status}` : ""}{r.judge ? " · judged" : ""}{r.params.setup ? ` · ${r.params.setup}` : ""}</div></button></td>
            <td className="p-3 text-right tabular">{pct(r.summary.accuracy)}{num(r.summary.unscored) ? <div className="text-xs text-muted">{num(r.summary.unscored)} unscored</div> : null}</td>
            <td className="p-3 text-right tabular">{secs(r.summary.seconds_median)}</td>
            <td className="p-3 text-right tabular">{fmtNum(Math.round(num(r.summary.input_tokens_mean) ?? 0))}</td>
            <td className="p-3 text-right tabular">{(num(r.summary.searches_mean) ?? 0).toFixed(1)}</td>
            <td className="p-3 text-right tabular">{r.spend.usd == null ? <span className="text-muted">{fmtNum(r.spend.tokens)} tok</span> : usd(r.spend.usd)}</td>
            <td className="p-3"><a href={`/api/evals/${r.id}/export?format=csv`} aria-label={`Download ${r.label} as a spreadsheet`} className="inline-flex size-7 items-center justify-center rounded-lg text-muted hover:bg-surface2"><Download className="size-4" /></a></td>
          </tr>))}</tbody></table></Card>
    </div>
  );
}
