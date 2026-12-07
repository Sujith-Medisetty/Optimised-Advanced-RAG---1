import { ArrowRight, Lightbulb, Play } from "lucide-react";
import { Badge, Button, Card, fmtAgo } from "../../ui";
import { type Job, type Judge, JudgeNote, type Ledger, type Limits, type Permission, type RunRow, type Setup, type Suggestion, pct, secs, tokens } from "./shared";
import { PermissionCard, SpendCard } from "./Safety";

export type OverviewData = {
  permission: Permission; ledger: Ledger; limits: Limits; job: Job | null; latest: RunRow[]; best: RunRow | null; judge: Judge; default: Setup | null; runs: number; suggestions: Suggestion[];
  trend: { id: string; label: string; accuracy: number | null; seconds: number | null; tokens: number; created: number }[]; reference: RunRow | null;
};

function Trend({ d, open }: { d: OverviewData["trend"]; open: (id: string) => void }) {
  const pts = d.filter((p) => p.accuracy != null);
  if (pts.length < 2) return <div className="text-sm text-muted">Two or more runs are needed for a trend.</div>;
  const W = 420, H = 90, P = 8;
  const ys = pts.map((p) => p.accuracy!), lo = Math.min(...ys), hi = Math.max(...ys);
  const sx = (i: number) => P + (i / (pts.length - 1)) * (W - 2 * P), sy = (y: number) => H - P - (hi === lo ? 0.5 : (y - lo) / (hi - lo)) * (H - 2 * P);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="Accuracy of each run over time">
      <polyline fill="none" stroke="currentColor" strokeOpacity={0.35} strokeWidth={1.5} points={pts.map((p, i) => `${sx(i)},${sy(p.accuracy!)}`).join(" ")} />
      {pts.map((p, i) => <g key={p.id} className="cursor-pointer" onClick={() => open(p.id)}><circle cx={sx(i)} cy={sy(p.accuracy!)} r={4.5} className="fill-accent" /><title>{`${p.label}: ${pct(p.accuracy)}`}</title></g>)}
    </svg>
  );
}

export function Overview({ d, goto, open, setD }: { d: OverviewData; goto: (tab: string) => void; open: (id: string) => void; setD: (d: OverviewData) => void }) {
  return (
    <div className="space-y-4">
      <div className="grid lg:grid-cols-2 gap-4"><PermissionCard perm={d.permission} onChange={(p) => setD({ ...d, permission: p })} /><SpendCard ledger={d.ledger} limits={d.limits} /></div>
      {d.suggestions.length > 0 && (
        <Card className="p-5"><div className="flex items-center gap-2 font-semibold mb-3"><Lightbulb className="size-4 text-muted" /> What to do next</div>
          <div className="space-y-2.5">{d.suggestions.slice(0, 6).map((s) => (
            <div key={s.id} className="flex items-start gap-3 text-sm"><Badge tone={s.level === "warn" ? "warn" : s.level === "action" ? "accent" : "neutral"} className="mt-0.5">{s.level === "warn" ? "check" : s.level === "action" ? "start here" : "idea"}</Badge>
              <div className="flex-1"><div className="font-medium">{s.title}</div><div className="text-muted text-[13px]">{s.why}</div></div>
              <Button size="sm" variant="ghost" onClick={() => goto(s.tab)}>{s.action} <ArrowRight className="size-3.5" /></Button></div>))}</div>
        </Card>
      )}
      <div className="grid lg:grid-cols-2 gap-4">
        <Card className="p-5"><div className="font-semibold mb-2">Accuracy over time</div><Trend d={d.trend} open={open} />
          <div className="text-[13px] mt-2"><JudgeNote j={d.judge} /></div></Card>
        <Card className="p-5"><div className="font-semibold mb-2">Where things stand</div>
          <div className="text-sm space-y-1.5">
            <div>Runs recorded: <b>{d.runs}</b></div>
            {d.best && <div>Best accuracy: <b>{pct(d.best.summary.accuracy)}</b> · <button className="underline cursor-pointer" onClick={() => open(d.best!.id)}>{d.best.label}</button></div>}
            {d.reference && <div>Reference run (tagged baseline): <button className="underline cursor-pointer" onClick={() => open(d.reference!.id)}>{d.reference.label}</button></div>}
            <div>Default setup: {d.default ? <b>{d.default.name}</b> : <span className="text-muted">none chosen; the assistant uses its Settings</span>}</div>
          </div>
          <div className="mt-4"><Button variant="primary" onClick={() => goto("new")}><Play className="size-4" /> New run</Button></div>
        </Card>
      </div>
      <Card className="overflow-hidden"><div className="p-4 pb-2 font-semibold">Latest runs</div>
        {d.latest.length === 0 ? <div className="px-4 pb-4 text-sm text-muted">None yet.</div> : (
          <table className="w-full text-sm"><tbody>{d.latest.map((r) => (
            <tr key={r.id} className="border-t border-line hover:bg-surface2/50 cursor-pointer" onClick={() => open(r.id)}>
              <td className="p-3"><div className="font-medium">{r.label}</div><div className="text-xs text-muted">{r.set} · {fmtAgo(r.created)}</div></td>
              <td className="p-3 text-right tabular">{pct(r.summary.accuracy)}</td><td className="p-3 text-right tabular text-muted">{secs(r.summary.seconds_median)}</td><td className="p-3 text-right tabular text-muted">{tokens(Math.round(Number(r.summary.input_tokens_mean ?? 0)))} in</td></tr>))}</tbody></table>
        )}
      </Card>
    </div>
  );
}
