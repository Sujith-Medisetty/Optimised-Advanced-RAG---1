import { Square } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api";
import { Badge, Button, Card, PageHeader, Segmented, Skeleton, fmtTok, tokenLine, useToast } from "../ui";
import { Results } from "./evals/Results";
import { CompareView, RunView } from "./evals/RunViews";
import { RunPage } from "./evals/RunPage";
import { Sets } from "./evals/Sets";
import { type Job, type RunRow, type SetInfo, Progress, hms, useJob, usd } from "./evals/shared";

type Tab = "run" | "results" | "sets";
const TABS: { id: Tab; label: string }[] = [{ id: "run", label: "Run a test" }, { id: "results", label: "Results" }, { id: "sets", label: "Question sets" }];

function JobPanel({ job, stop, open }: { job: Job; stop: () => void; open: (id: string) => void }) {
  const failed = job.status === "failed" || job.status === "aborted";
  const label = { starting: "Starting", running: "Running", judging: "Judging", done: "Finished", stopped: "Stopped", aborted: "Stopped", failed: "Failed" }[job.status] ?? job.status;
  return (
    <Card className="p-4 mb-5 border-l-4 border-l-accent">
      <div className="flex flex-wrap items-center gap-3">
        <div className="min-w-0 flex-1"><div className="font-medium">{job.label} <Badge tone={job.active ? "accent" : failed ? "bad" : job.status === "stopped" ? "warn" : "ok"} className="ml-1">{label}</Badge></div>
          <div className="text-xs text-muted mt-0.5">{job.done} of {job.total} {job.kind === "draft" ? "model calls" : job.status === "judging" ? "judged" : "answers"}{job.kind === "draft" ? " · drafts appear in the set as they are written" : <> · {tokenLine({ input: job.input_tokens, cached: job.cache_read_tokens, output: job.output_tokens })}{job.cap_tokens ? ` (cap ${fmtTok(job.cap_tokens)} in + out)` : ""}</>} · {job.usd == null ? "cost unknown" : `${usd(job.usd)}${job.cap_usd ? ` of ${usd(job.cap_usd)}` : ""}`}{job.errors ? ` · ${job.errors} error(s)` : ""}{job.eta_seconds != null ? ` · about ${hms(job.eta_seconds)} left` : ""}</div></div>
        {job.active ? <Button size="sm" variant="danger" onClick={stop}><Square className="size-3.5" /> Stop</Button> : job.run_ids?.length === 1 ? <Button size="sm" onClick={() => open(job.run_ids[0])}>Open the result</Button> : job.run_ids?.length > 1 ? <Button size="sm" onClick={() => open("results")}>See the results</Button> : null}
      </div>
      {(job.active || job.total > 0) && <div className="mt-3"><Progress done={job.done} total={job.total} /></div>}
      {job.message && <div className={`text-sm mt-2 ${failed ? "text-bad" : "text-muted"}`}>{job.message}</div>}
    </Card>
  );
}

export function EvalsPage() {
  const toast = useToast();
  const [tab, setTab] = useState<Tab>("run");
  const [view, setView] = useState<{ kind: "tabs" } | { kind: "run"; id: string } | { kind: "compare"; a: string; b: string }>({ kind: "tabs" });
  const { job, refresh, setJob } = useJob();
  const [seen, setSeen] = useState("");
  const [runs, setRuns] = useState<RunRow[] | null>(null);
  const [archived, setArchived] = useState(false);
  const [sets, setSets] = useState<SetInfo[] | null>(null);
  const [startNew, setStartNew] = useState<string[] | null>(null);
  const [openSet, setOpenSet] = useState<string | null>(null);  // open this set's page when the Question sets tab shows
  const [prefill, setPrefill] = useState<string | null>(null);  // a set whose Run button was pressed: the Run tab opens with it filled in

  const loadRuns = useCallback(() => api<{ runs: RunRow[] }>(`/api/evals?archived=${archived}`).then((r) => setRuns(r.runs)).catch((e) => toast("bad", e.message)), [archived]); // eslint-disable-line react-hooks/exhaustive-deps
  const loadSets = useCallback(() => api<{ sets: SetInfo[] }>("/api/evals/sets").then((r) => setSets(r.sets)).catch((e) => toast("bad", e.message)), []); // eslint-disable-line react-hooks/exhaustive-deps
  const reloadAll = () => { loadRuns(); loadSets(); };

  useEffect(() => { if (tab === "results") loadRuns(); }, [tab, archived, loadRuns]);
  useEffect(() => { if (tab === "sets") loadSets(); }, [tab, loadSets]);

  // when a job ends, refresh what it changed (once per job)
  const wasActive = useRef(false);
  useEffect(() => {
    if (job?.active) wasActive.current = true;
    else if (wasActive.current && job) { wasActive.current = false; reloadAll(); }
  }, [job?.active]); // eslint-disable-line react-hooks/exhaustive-deps

  const stop = async () => { try { await api("/api/evals/job/stop", { method: "POST" }); refresh(); } catch (e) { toast("bad", (e as Error).message); } };
  const openRun = (id: string) => { if (id === "results") { setView({ kind: "tabs" }); setTab("results"); } else setView({ kind: "run", id }); };
  const back = () => setView({ kind: "tabs" });
  const started = () => { refresh(); setSeen(""); };
  const showJob = job && (job.active || (job.run_ids?.length && seen !== job.id));

  return (
    <div className="h-full overflow-y-auto"><div className="max-w-4xl mx-auto px-6 py-8">
      {view.kind === "run" ? <RunView id={view.id} back={back} onChanged={reloadAll} /> : view.kind === "compare" ? <CompareView a={view.a} b={view.b} back={back} /> : (
        <>
          <PageHeader title="Evaluations" subtitle="Check how well the assistant answers questions about your documents. Make a question set for your documents, then run it." />
          {showJob && <div><JobPanel job={job!} stop={stop} open={openRun} />{!job!.active && <button className="text-xs text-muted underline cursor-pointer -mt-3 mb-4" onClick={() => { setSeen(job!.id); setJob(job); }}>Dismiss</button>}</div>}
          <div className="mb-5 overflow-x-auto"><Segmented label="Evaluations section" value={tab} onChange={(t) => setTab(t)} items={TABS.map((t) => ({ id: t.id, label: t.label }))} /></div>
          {tab === "run" && <RunPage job={job} refreshJob={refresh} goSets={(name) => { setOpenSet(name); setTab("sets"); }} prefill={prefill} onPrefillUsed={() => setPrefill(null)} onStarted={started} createSetFor={(names) => { setStartNew(names); setTab("sets"); }} />}
          {tab === "results" && (runs ? <Results runs={runs} open={openRun} compare={(a, b) => setView({ kind: "compare", a, b })} showArchived={archived} setShowArchived={setArchived} goRun={() => setTab("run")} /> : <Skeleton className="h-40" />)}
          {tab === "sets" && (sets ? <Sets sets={sets} reload={loadSets} runSet={(name) => { setPrefill(name); setTab("run"); }} startNew={startNew} clearStartNew={() => setStartNew(null)} openName={openSet} clearOpen={() => setOpenSet(null)} onDrafting={refresh} jobKey={job?.kind === "draft" ? `${job.id}:${job.done}:${job.status}` : ""} /> : <Skeleton className="h-40" />)}
        </>
      )}
    </div></div>
  );
}
