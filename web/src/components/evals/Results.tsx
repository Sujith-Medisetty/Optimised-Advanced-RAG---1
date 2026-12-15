import { Archive, GitCompare, Trash2, X } from "lucide-react";
import { useEffect, useState } from "react";
import { api, errText } from "../../api";
import { Badge, Button, Card, Dialog, Empty, fmtNum, tokenLine, useToast } from "../../ui";
import { type RunRow, SearchBox, fmtWhen, matches, pct, secs, usd } from "./shared";

export function Results({ runs, open, compare, showArchived, setShowArchived, goRun, changed }: { runs: RunRow[]; open: (id: string) => void; compare: (a: string, b: string) => void; showArchived: boolean; setShowArchived: (v: boolean) => void; goRun: () => void; changed: () => void }) {
  const [pick, setPick] = useState<string[]>([]);
  const [query, setQuery] = useState("");  // (a hook: above the early return below)
  const [del, setDel] = useState(false);
  const [busy, setBusy] = useState(false);
  const toast = useToast();
  const toggle = (id: string) => setPick((p) => (p.includes(id) ? p.filter((x) => x !== id) : [...p, id]));
  // a ticked run that was deleted or archived since is no longer offered for comparing
  useEffect(() => { setPick((p) => p.filter((id) => runs.some((r) => r.id === id))); }, [runs]);
  // the checkbox stays reachable here: with every test archived the list is empty, and it is the only way back
  if (runs.length === 0) return <div><Empty icon={<Archive className="size-5" />} title={showArchived ? "No archived tests" : "No tests yet"} hint="Run your first test and its results appear here." action={<Button variant="primary" size="sm" onClick={goRun}>Run a test</Button>} /><label className="mt-3 flex items-center justify-center gap-1.5 text-sm cursor-pointer"><input type="checkbox" checked={showArchived} onChange={(e) => setShowArchived(e.target.checked)} /> Show archived</label></div>;
  const shown = runs.filter((r) => matches(query, r.label, r.set, r.params.model, r.params.mode === "search" ? "search only" : "", ...r.tags));
  const allShown = shown.length > 0 && shown.every((r) => pick.includes(r.id));
  const toggleAll = () => setPick((p) => (allShown ? p.filter((id) => !shown.some((r) => r.id === id)) : [...new Set([...p, ...shown.map((r) => r.id)])]));
  const remove = async () => {
    setBusy(true);
    try { const r = await api<{ deleted: number }>("/api/evals/delete", { method: "POST", json: { ids: pick } }); toast("ok", `${r.deleted} ${r.deleted === 1 ? "test" : "tests"} deleted.`); setPick([]); setDel(false); changed(); }
    catch (e) { toast("bad", errText(e, "That did not work")); } finally { setBusy(false); }
  };
  const [older, newer] = pick.length === 2 ? [...pick].sort((x, y) => runs.findIndex((r) => r.id === y) - runs.findIndex((r) => r.id === x)) : ["", ""];
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-3 text-sm text-muted">
        <label className="flex items-center gap-1.5 cursor-pointer"><input type="checkbox" aria-label="Select every test shown" checked={allShown} onChange={toggleAll} /> {pick.length ? `${pick.length} selected` : "Select"}</label>
        <Button size="sm" disabled={pick.length !== 2} data-tip="Tick exactly two tests to compare them" onClick={() => compare(older, newer)}><GitCompare className="size-4" /> Compare</Button>
        <Button size="icon" variant="danger" disabled={!pick.length} aria-label="Delete the selected tests" onClick={() => setDel(true)}><Trash2 className="size-4" /></Button>
        {pick.length > 0 && <Button size="icon" variant="ghost" aria-label="Clear the selection" onClick={() => setPick([])}><X className="size-4" /></Button>}
        <SearchBox value={query} onChange={setQuery} placeholder="Search tests by name, set, model or tag" className="w-72" />
        <label className="ml-auto flex items-center gap-1.5 cursor-pointer"><input type="checkbox" checked={showArchived} onChange={(e) => setShowArchived(e.target.checked)} /> Show archived</label>
      </div>
      {shown.length === 0 && <div className="text-sm text-muted py-6 text-center">No test matches “{query}”.</div>}
      {shown.map((r) => (
        <Card key={r.id} className="p-3.5 flex items-center gap-3">
          <input type="checkbox" aria-label={`Select ${r.label}`} checked={pick.includes(r.id)} onChange={() => toggle(r.id)} />
          <button className="min-w-0 flex-1 text-left cursor-pointer" onClick={() => open(r.id)}>
            <div className="font-medium truncate">{r.label} {r.params.mode === "search" && <Badge tone="accent" className="ml-1">search only</Badge>} {r.status !== "done" && <Badge tone="warn" className="ml-1">{r.status}</Badge>}</div>
            <div className="text-xs text-muted mt-0.5">{fmtWhen(r.created)} · {r.set} · {r.params.mode === "search" ? "no chat model" : r.params.model ?? "model unknown"} · {fmtNum(Number(r.summary.answers ?? 0))} {r.params.mode === "search" ? "searches" : "answers"} · {usd(r.spend.usd)}</div>
            {r.params.mode !== "search" && <div className="text-xs text-muted">{tokenLine({ input: r.spend.input_tokens, cached: r.spend.cache_read_tokens, written: r.spend.cache_write_tokens, output: r.spend.output_tokens })}</div>}
          </button>
          {r.search ? <div className="text-right shrink-0"><div className="text-lg font-semibold tabular">{pct(r.search["hit@1"])}</div><div className="text-xs text-muted">ranked first · MRR {r.search.mrr.toFixed(2)}</div></div>
            : <div className="text-right shrink-0"><div className="text-lg font-semibold tabular">{pct(r.summary.accuracy)}</div><div className="text-xs text-muted">correct · {secs(r.summary.seconds_median)} typical</div></div>}
        </Card>
      ))}
      <Dialog open={del} onClose={() => !busy && setDel(false)} title={`Delete ${pick.length} ${pick.length === 1 ? "test" : "tests"}?`}>
        <p className="text-sm text-muted">Their answers, judgments and RAGAS scores are removed for good. A test that is still running is refused.</p>
        <ul className="mt-2 max-h-48 overflow-y-auto text-sm list-disc pl-5">{runs.filter((r) => pick.includes(r.id)).map((r) => <li key={r.id} className="truncate">{r.label}</li>)}</ul>
        <div className="flex justify-end gap-2 mt-4"><Button disabled={busy} onClick={() => setDel(false)}>Keep them</Button><Button variant="danger" disabled={busy} onClick={remove}>Delete</Button></div>
      </Dialog>
    </div>
  );
}
