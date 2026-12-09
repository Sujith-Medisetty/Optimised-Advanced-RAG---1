import { Archive, GitCompare } from "lucide-react";
import { useEffect, useState } from "react";
import { Badge, Button, Card, Empty, fmtNum, tokenLine } from "../../ui";
import { type RunRow, SearchBox, matches, pct, secs, usd } from "./shared";

const when = (t: number) => new Date(t * 1000).toLocaleString(undefined, { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });

export function Results({ runs, open, compare, showArchived, setShowArchived, goRun }: { runs: RunRow[]; open: (id: string) => void; compare: (a: string, b: string) => void; showArchived: boolean; setShowArchived: (v: boolean) => void; goRun: () => void }) {
  const [pick, setPick] = useState<string[]>([]);
  const [query, setQuery] = useState("");  // (a hook: above the early return below)
  const toggle = (id: string) => setPick((p) => (p.includes(id) ? p.filter((x) => x !== id) : [...p, id].slice(-2)));
  // a ticked run that was deleted or archived since is no longer offered for comparing
  useEffect(() => { setPick((p) => p.filter((id) => runs.some((r) => r.id === id))); }, [runs]);
  if (runs.length === 0) return <Empty icon={<Archive className="size-5" />} title={showArchived ? "No archived tests" : "No tests yet"} hint="Run your first test and its results appear here." action={<Button variant="primary" size="sm" onClick={goRun}>Run a test</Button>} />;
  const [older, newer] = pick.length === 2 ? [...pick].sort((x, y) => runs.findIndex((r) => r.id === y) - runs.findIndex((r) => r.id === x)) : ["", ""];
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-3 text-sm text-muted">
        <span>Tick two tests to compare them.</span>
        <Button size="sm" disabled={pick.length !== 2} onClick={() => compare(older, newer)}><GitCompare className="size-4" /> Compare</Button>
        <SearchBox value={query} onChange={setQuery} placeholder="Search tests by name, set, model or tag" className="w-72" />
        <label className="ml-auto flex items-center gap-1.5 cursor-pointer"><input type="checkbox" checked={showArchived} onChange={(e) => setShowArchived(e.target.checked)} /> Show archived</label>
      </div>
      {runs.filter((r) => matches(query, r.label, r.set, r.params.model, r.params.mode === "search" ? "search only" : "", ...r.tags)).length === 0 && <div className="text-sm text-muted py-6 text-center">No test matches “{query}”.</div>}
      {runs.filter((r) => matches(query, r.label, r.set, r.params.model, r.params.mode === "search" ? "search only" : "", ...r.tags)).map((r) => (
        <Card key={r.id} className="p-3.5 flex items-center gap-3">
          <input type="checkbox" aria-label={`Compare ${r.label}`} checked={pick.includes(r.id)} onChange={() => toggle(r.id)} />
          <button className="min-w-0 flex-1 text-left cursor-pointer" onClick={() => open(r.id)}>
            <div className="font-medium truncate">{r.label} {r.params.mode === "search" && <Badge tone="accent" className="ml-1">search only</Badge>} {r.status !== "done" && <Badge tone="warn" className="ml-1">{r.status}</Badge>}</div>
            <div className="text-xs text-muted mt-0.5">{when(r.created)} · {r.set} · {r.params.mode === "search" ? "no chat model" : r.params.model ?? "model unknown"} · {fmtNum(Number(r.summary.answers ?? 0))} {r.params.mode === "search" ? "searches" : "answers"} · {usd(r.spend.usd)}</div>
            {r.params.mode !== "search" && <div className="text-xs text-muted">{tokenLine({ input: r.spend.input_tokens, cached: r.spend.cache_read_tokens, written: r.spend.cache_write_tokens, output: r.spend.output_tokens })}</div>}
          </button>
          {r.search ? <div className="text-right shrink-0"><div className="text-lg font-semibold tabular">{pct(r.search["hit@1"])}</div><div className="text-xs text-muted">ranked first · MRR {r.search.mrr.toFixed(2)}</div></div>
            : <div className="text-right shrink-0"><div className="text-lg font-semibold tabular">{pct(r.summary.accuracy)}</div><div className="text-xs text-muted">correct · {secs(r.summary.seconds_median)} typical</div></div>}
        </Card>
      ))}
    </div>
  );
}
