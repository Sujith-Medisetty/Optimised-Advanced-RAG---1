import { KeyRound, ShieldCheck } from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../../api";
import { Badge, Button, Card, Skeleton, fmtAgo, useToast } from "../../ui";
import { type Ledger, type Limits, type Permission, hms, inputCls, tokens, usd } from "./shared";

type Audit = { at: number; who: string; action: string; detail: Record<string, unknown> };

export function PermissionCard({ perm, onChange }: { perm: Permission; onChange: (p: Permission) => void }) {
  const toast = useToast();
  const [hours, setHours] = useState(perm.default_hours);
  const allow = async () => { try { onChange(await api<Permission>("/api/evals/permission", { method: "POST", json: { hours } })); toast("ok", "Allowed"); } catch (e) { toast("bad", (e as Error).message); } };
  const revoke = async () => { try { onChange(await api<Permission>("/api/evals/permission", { method: "DELETE" })); toast("ok", "Withdrawn"); } catch (e) { toast("bad", (e as Error).message); } };
  return (
    <Card className="p-5">
      <div className="flex items-start gap-3"><KeyRound className="size-5 text-muted mt-0.5" />
        <div className="flex-1"><div className="font-semibold">Use my keys for tests</div>
          <p className="text-sm text-muted mt-0.5">Tests use the keys saved in your Settings (the model and Voyage). They are only opened while this permission is active, and every run checks it before each question.</p>
          <div className="mt-2 text-sm">{perm.valid ? <Badge tone="ok">Allowed · {hms(perm.remaining_seconds)} left</Badge> : <Badge tone="neutral">Not allowed</Badge>}</div>
          <div className="flex flex-wrap items-center gap-2 mt-3">
            <label className="text-sm flex items-center gap-2">For <input type="number" min={0.5} max={perm.max_hours} step={0.5} value={hours} onChange={(e) => setHours(Number(e.target.value) || perm.default_hours)} className="h-8 w-16 rounded-lg border border-line bg-surface px-2 text-sm" /> hours (at most {perm.max_hours})</label>
            <Button size="sm" onClick={allow}>{perm.valid ? "Extend" : "Allow"}</Button>
            {perm.valid && <Button size="sm" variant="danger" onClick={revoke}>Withdraw now</Button>}
          </div>
        </div>
      </div>
    </Card>
  );
}

export function SpendCard({ ledger, limits }: { ledger: Ledger; limits: Limits }) {
  const rows = [["Today", ledger.today], ["Last 7 days", ledger.week]] as const;
  return (
    <Card className="p-5"><div className="font-semibold mb-2">What tests have cost</div>
      <div className="grid grid-cols-2 gap-4">
        {rows.map(([name, v]) => <div key={name}><div className="text-xs text-muted">{name}</div><div className="text-xl font-semibold tabular">{v.unpriced && !v.usd ? "–" : usd(v.usd)}</div><div className="text-xs text-muted">{tokens(v.tokens)} tokens · {v.runs} run(s){v.unpriced ? ` · ${v.unpriced} without prices` : ""}</div></div>)}
      </div>
      <div className="text-xs text-muted mt-3">Limits: {usd(limits.values.per_run_usd)} per run, {usd(limits.values.per_day_usd)} per day. Counted from stored answers, not estimates.</div>
    </Card>
  );
}

export function LimitsCard({ limits, onChange }: { limits: Limits; onChange: (l: Limits) => void }) {
  const toast = useToast();
  const [v, setV] = useState<Record<string, string>>(Object.fromEntries(Object.entries(limits.values).map(([k, x]) => [k, String(x)])));
  const save = async () => { try { onChange(await api<Limits>("/api/evals/limits", { method: "PUT", json: { values: Object.fromEntries(Object.entries(v).map(([k, x]) => [k, Number(x)])) } })); toast("ok", "Limits saved"); } catch (e) { toast("bad", (e as Error).message); } };
  return (
    <Card className="p-5"><div className="flex items-center gap-2 font-semibold mb-1"><ShieldCheck className="size-4 text-muted" /> Safety limits</div>
      <p className="text-sm text-muted mb-3">A run that would break a limit is refused before anything is spent, and a running job stops itself at its own cap. Dollar limits apply once prices are set.</p>
      <div className="grid sm:grid-cols-2 gap-3">
        {Object.keys(limits.labels).map((k) => <label key={k} className="text-sm"><span className="block mb-1">{limits.labels[k]}</span><input type="number" min={0} step="any" className={inputCls} value={v[k] ?? ""} onChange={(e) => setV({ ...v, [k]: e.target.value })} /></label>)}
      </div>
      <div className="flex justify-between items-center mt-3"><button className="text-xs text-muted underline cursor-pointer" onClick={() => setV(Object.fromEntries(Object.entries(limits.defaults).map(([k, x]) => [k, String(x)])))}>Use the suggested values</button><Button size="sm" variant="primary" onClick={save}>Save limits</Button></div>
    </Card>
  );
}

export function AuditCard() {
  const [rows, setRows] = useState<Audit[] | null>(null);
  useEffect(() => { api<{ audit: Audit[] }>("/api/evals/audit").then((r) => setRows(r.audit)).catch(() => setRows([])); }, []);
  if (!rows) return <Skeleton className="h-24" />;
  return (
    <Card className="p-5"><div className="font-semibold mb-2">Activity</div>
      {rows.length === 0 ? <div className="text-sm text-muted">Nothing yet.</div> : <div className="space-y-1.5 max-h-72 overflow-y-auto">{rows.map((r, i) => <div key={i} className="text-sm flex gap-3"><span className="text-xs text-muted w-20 shrink-0 pt-0.5">{fmtAgo(r.at)}</span><span><b className="font-medium">{r.who}</b> · {r.action}<span className="text-xs text-muted">{r.detail && Object.keys(r.detail).length ? ` · ${Object.entries(r.detail).filter(([, x]) => typeof x !== "object").map(([k, x]) => `${k}: ${String(x)}`).join(", ")}` : ""}</span></span></div>)}</div>}
    </Card>
  );
}

export function Safety() {
  const toast = useToast();
  const [d, setD] = useState<{ permission: Permission; ledger: Ledger; limits: Limits } | null>(null);
  useEffect(() => { api<{ permission: Permission; ledger: Ledger; limits: Limits }>("/api/evals/overview").then(setD).catch((e) => toast("bad", e.message)); }, []); // eslint-disable-line react-hooks/exhaustive-deps
  if (!d) return <Skeleton className="h-60" />;
  return <div className="space-y-4"><PermissionCard perm={d.permission} onChange={(p) => setD({ ...d, permission: p })} /><SpendCard ledger={d.ledger} limits={d.limits} /><LimitsCard limits={d.limits} onChange={(l) => setD({ ...d, limits: l })} /><AuditCard /></div>;
}
