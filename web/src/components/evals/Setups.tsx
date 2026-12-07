import { Play, RotateCcw, Star, Trash2 } from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../../api";
import { Badge, Button, Card, Dialog, Skeleton, fmtAgo, useToast } from "../../ui";
import { type RunRow, type Setup, inputCls } from "./shared";

type History = { at: number; who: string; setup: string; before: Record<string, unknown>; reason: string };
type Preview = { changes: { key: string; label: string; from: unknown; to: unknown }[]; recommended_only: Record<string, unknown>; evidence: { kind: string; why: string } | null; needs_reason: boolean };

export function Setups({ use }: { use: (id: string) => void }) {
  const toast = useToast();
  const [d, setD] = useState<{ setups: Setup[]; history: History[] } | null>(null);
  const [runs, setRuns] = useState<RunRow[]>([]);
  const [target, setTarget] = useState<Setup | null>(null);
  const [prev, setPrev] = useState<Preview | null>(null);
  const [run, setRun] = useState(""), [against, setAgainst] = useState(""), [reason, setReason] = useState("");
  const [del, setDel] = useState<Setup | null>(null);
  const load = () => { api<{ setups: Setup[]; history: History[] }>("/api/evals/setups").then(setD).catch((e) => toast("bad", e.message)); api<{ runs: RunRow[] }>("/api/evals").then((r) => setRuns(r.runs.filter((x) => x.status === "done"))).catch(() => {}); };
  useEffect(load, []); // eslint-disable-line react-hooks/exhaustive-deps
  const post = (s: Setup, extra: Record<string, unknown>) => api<Preview & { applied: boolean }>(`/api/evals/setups/${s.id}/default`, { method: "POST", json: { run_id: run, against, reason, ...extra } });
  const open = async (s: Setup) => { setTarget(s); setRun(""); setAgainst(""); setReason(""); setPrev(null); try { setPrev(await post(s, { preview: true })); } catch (e) { toast("bad", (e as Error).message); } };
  useEffect(() => { if (target) post(target, { preview: true }).then(setPrev).catch(() => {}); }, [run, against]); // eslint-disable-line react-hooks/exhaustive-deps
  const apply = async () => { if (!target) return; try { await post(target, { preview: false }); toast("ok", `“${target.name}” is now the default`); setTarget(null); load(); } catch (e) { toast("bad", (e as Error).message); } };
  const rollback = async () => { try { await api("/api/evals/default/rollback", { method: "POST" }); toast("ok", "Went back to the previous settings"); load(); } catch (e) { toast("bad", (e as Error).message); } };
  const remove = async () => { if (!del) return; try { await api(`/api/evals/setups/${del.id}`, { method: "DELETE" }); setDel(null); load(); } catch (e) { toast("bad", (e as Error).message); setDel(null); } };
  if (!d) return <Skeleton className="h-60" />;
  return (
    <div className="space-y-4">
      <Card className="p-5"><div className="font-semibold">Setups</div><p className="text-sm text-muted mt-1">A setup is a named set of changes (for example “fewer reranked passages”). Build one in the New run tab and save it. A setup you have tested can be made the workspace default: only the workspace-level options (search and reranking) change for everyone; per-person options (model, answer style) stay a recommendation.</p></Card>
      {d.setups.length === 0 ? <div className="text-sm text-muted text-center py-6">No setups yet. In New run, change an option and save it as a setup.</div> : d.setups.map((s) => (
        <Card key={s.id} className="p-4">
          <div className="flex flex-wrap items-start gap-3">
            <div className="min-w-0 flex-1"><div className="font-medium">{s.name} {s.default && <Badge tone="ok" className="ml-1">current default</Badge>}</div>
              <div className="text-xs text-muted mt-0.5">{fmtAgo(s.created)} · {s.created_by}</div>
              <div className="text-[13px] mt-1.5">{Object.entries(s.overrides).map(([k, v]) => <Badge key={k} className="mr-1.5 mb-1">{k} = {String(v)}</Badge>)}</div>
              {Object.keys(s.overrides).length > Object.keys(s.promotable ?? {}).length && <div className="text-xs text-muted">Per-person options are only a recommendation when this becomes the default.</div>}</div>
            <div className="flex gap-1.5"><Button size="icon" aria-label={`Start a run with ${s.name}`} onClick={() => use(s.id)}><Play className="size-4" /></Button><Button size="icon" aria-label={`Make ${s.name} the default`} disabled={s.default || Object.keys(s.promotable ?? {}).length === 0} onClick={() => open(s)}><Star className="size-4" /></Button><Button size="icon" variant="danger" aria-label={`Delete ${s.name}`} disabled={s.default} onClick={() => setDel(s)}><Trash2 className="size-4" /></Button></div>
          </div>
        </Card>))}
      {d.history.length > 0 && (
        <Card className="p-5"><div className="flex items-center justify-between"><div className="font-semibold">History of defaults</div><Button size="sm" onClick={rollback}><RotateCcw className="size-4" /> Go back one step</Button></div>
          <div className="mt-2 space-y-1.5">{[...d.history].reverse().map((h, i) => <div key={i} className="text-sm"><b className="font-medium">{h.setup}</b> <span className="text-muted">by {h.who}, {fmtAgo(h.at)}{h.reason ? ` · “${h.reason}”` : ""}</span><div className="text-xs text-muted">Before: {Object.entries(h.before).map(([k, v]) => `${k} = ${String(v)}`).join(", ")}</div></div>)}</div></Card>
      )}
      <Dialog open={!!target} onClose={() => setTarget(null)} title={`Make “${target?.name ?? ""}” the default`} wide>
        {!prev ? <Skeleton className="h-24" /> : (
          <div className="space-y-3 text-sm">
            <div><div className="text-xs uppercase tracking-wide text-muted mb-1">What would change for everyone</div>{prev.changes.length === 0 ? <div className="text-muted">Nothing: the workspace already uses these values.</div> : prev.changes.map((c) => <div key={c.key}>{c.label}: <span className="text-muted">{String(c.from ?? "–")}</span> → <b>{String(c.to)}</b></div>)}</div>
            {Object.keys(prev.recommended_only).length > 0 && <div className="text-xs text-muted">Not changed for anyone (per-person): {Object.entries(prev.recommended_only).map(([k, v]) => `${k} = ${String(v)}`).join(", ")}</div>}
            <div className="grid sm:grid-cols-2 gap-2"><label className="block"><span className="text-xs text-muted">Evidence: the run with this setup</span><select className={inputCls} aria-label="Run with this setup" value={run} onChange={(e) => setRun(e.target.value)}><option value="">(none)</option>{runs.map((r) => <option key={r.id} value={r.id}>{r.label}</option>)}</select></label><label className="block"><span className="text-xs text-muted">…compared with</span><select className={inputCls} aria-label="Compared with" value={against} onChange={(e) => setAgainst(e.target.value)}><option value="">(none)</option>{runs.map((r) => <option key={r.id} value={r.id}>{r.label}</option>)}</select></label></div>
            {prev.evidence ? <div className={prev.evidence.kind === "keep" ? "text-ok" : "text-warn"}>Comparison says <b>{prev.evidence.kind}</b>: {prev.evidence.why}</div> : <div className="text-warn">No comparison chosen. You can still continue with a written reason.</div>}
            {prev.needs_reason && <label className="block"><span className="text-xs text-muted">Reason (at least 10 characters; kept in the activity log)</span><textarea className="mt-1 w-full rounded-lg border border-line bg-surface p-2.5" rows={2} value={reason} maxLength={300} onChange={(e) => setReason(e.target.value)} /></label>}
            <div className="text-xs text-muted">Applied the same way as saving it in Settings, and recorded in the activity log. You can go back one step at any time.</div>
            <div className="flex justify-end gap-2"><Button onClick={() => setTarget(null)}>Cancel</Button><Button variant="primary" disabled={prev.changes.length === 0 || (prev.needs_reason && reason.trim().length < 10)} onClick={apply}>Make default</Button></div>
          </div>
        )}
      </Dialog>
      <Dialog open={!!del} onClose={() => setDel(null)} title="Delete this setup?"><p className="text-sm text-muted">“{del?.name}” is removed. Runs that used it keep their record.</p><div className="flex justify-end gap-2 mt-4"><Button onClick={() => setDel(null)}>Keep it</Button><Button variant="danger" onClick={remove}>Delete</Button></div></Dialog>
    </div>
  );
}
