import { Square } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api";
import { Badge, Button, Card, PageHeader, Segmented, Skeleton, fmtNum, useToast } from "../ui";
import { JudgeTab } from "./evals/Judge";
import { NewRun } from "./evals/NewRun";
import { Overview, type OverviewData } from "./evals/Overview";
import { CompareView, RunView } from "./evals/RunViews";
import { Runs } from "./evals/Runs";
import { Safety } from "./evals/Safety";
import { Sets } from "./evals/Sets";
import { Setups } from "./evals/Setups";
import { type Job, type RunRow, type SetInfo, Progress, hms, useJob, usd } from "./evals/shared";

type Tab = "overview" | "new" | "runs" | "sets" | "judge" | "setups" | "safety";
const TABS: { id: Tab; label: string }[] = [{ id: "overview", label: "Overview" }, { id: "new", label: "New run" }, { id: "runs", label: "Runs" }, { id: "sets", label: "Question sets" }, { id: "judge", label: "Judge & grades" }, { id: "setups", label: "Setups" }, { id: "safety", label: "Safety" }];

function JobPanel({ job, stop, open }: { job: Job; stop: () => void; open: (id: string) => void }) {
  const failed = job.status === "failed" || job.status === "aborted";
  const label = { starting: "Starting", running: "Running", judging: "Judging", done: "Finished", stopped: "Stopped", aborted: "Stopped", failed: "Failed" }[job.status] ?? job.status;
  return (
    <Card className="p-4 mb-5 border-l-4 border-l-accent">
      <div className="flex flex-wrap items-center gap-3">
        <div className="min-w-0 flex-1"><div className="font-medium">{job.label} <Badge tone={job.active ? "accent" : failed ? "bad" : job.status === "stopped" ? "warn" : "ok"} className="ml-1">{label}</Badge></div>
          <div className="text-xs text-muted mt-0.5">{job.done} of {job.total} {job.status === "judging" ? "judged" : "answers"} · {fmtNum(job.tokens)} tokens{job.cap_tokens ? ` (cap ${fmtNum(job.cap_tokens)})` : ""} · {job.usd == null ? "cost unknown" : `${usd(job.usd)}${job.cap_usd ? ` of ${usd(job.cap_usd)}` : ""}`}{job.errors ? ` · ${job.errors} error(s)` : ""}{job.eta_seconds != null ? ` · about ${hms(job.eta_seconds)} left` : ""}</div></div>
        {job.active ? <Button size="sm" variant="danger" onClick={stop}><Square className="size-3.5" /> Stop</Button> : job.run_id ? <Button size="sm" onClick={() => open(job.run_id)}>Open the run</Button> : null}
      </div>
      {(job.active || job.total > 0) && <div className="mt-3"><Progress done={job.done} total={job.total} /></div>}
      {job.message && <div className={`text-sm mt-2 ${failed ? "text-bad" : "text-muted"}`}>{job.message}</div>}
    </Card>
  );
}

export function EvalsPage() {
  const toast = useToast();
  const [tab, setTab] = useState<Tab>("overview");
  const [view, setView] = useState<{ kind: "tabs" } | { kind: "run"; id: string } | { kind: "compare"; a: string; b: string }>({ kind: "tabs" });
  const { job, refresh, setJob } = useJob();
  const [seen, setSeen] = useState("");
  const [ov, setOv] = useState<OverviewData | null>(null);
  const [runs, setRuns] = useState<RunRow[] | null>(null);
  const [archived, setArchived] = useState(false);
  const [sets, setSets] = useState<SetInfo[] | null>(null);
  const [useSetup, setUseSetup] = useState("");
  const [tick, setTick] = useState(0);

  const loadOverview = useCallback(() => api<OverviewData>("/api/evals/overview").then(setOv).catch((e) => toast("bad", e.message)), []); // eslint-disable-line react-hooks/exhaustive-deps
  const loadRuns = useCallback(() => api<{ runs: RunRow[] }>(`/api/evals?archived=${archived}`).then((r) => setRuns(r.runs)).catch((e) => toast("bad", e.message)), [archived]); // eslint-disable-line react-hooks/exhaustive-deps
  const loadSets = useCallback(() => api<{ sets: SetInfo[] }>("/api/evals/sets").then((r) => setSets(r.sets)).catch((e) => toast("bad", e.message)), []); // eslint-disable-line react-hooks/exhaustive-deps
  const reloadAll = () => { loadOverview(); loadRuns(); loadSets(); setTick((t) => t + 1); };

  useEffect(() => { if (tab === "overview") loadOverview(); }, [tab, loadOverview]);
  useEffect(() => { if (tab === "runs" || view.kind === "tabs") loadRuns(); }, [tab, archived, loadRuns]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { if (tab === "sets") loadSets(); }, [tab, loadSets]);

  // when a job ends, refresh what it changed (once per job)
  const wasActive = useRef(false);
  useEffect(() => {
    if (job?.active) wasActive.current = true;
    else if (wasActive.current && job) { wasActive.current = false; reloadAll(); }
  }, [job?.active]); // eslint-disable-line react-hooks/exhaustive-deps

  const stop = async () => { try { await api("/api/evals/job/stop", { method: "POST" }); refresh(); } catch (e) { toast("bad", (e as Error).message); } };
  const openRun = (id: string) => setView({ kind: "run", id });
  const back = () => setView({ kind: "tabs" });
  const goto = (t: string) => { setView({ kind: "tabs" }); setTab((TABS.find((x) => x.id === t)?.id ?? "overview") as Tab); };
  const started = () => { refresh(); setTab("overview"); loadOverview(); };
  const showJob = job && (job.active || (job.run_id && seen !== job.id));

  return (
    <div className="h-full overflow-y-auto"><div className="max-w-5xl mx-auto px-6 py-8">
      {view.kind === "run" ? <RunView id={view.id} back={back} onChanged={reloadAll} /> : view.kind === "compare" ? <CompareView a={view.a} b={view.b} back={back} /> : (
        <>
          <PageHeader title="Evaluations" subtitle="Test how accurate, fast and cheap the assistant is, compare changes, and decide what to keep. Tests spend your own API keys, so every run shows its cost first." />
          {showJob && <div><JobPanel job={job!} stop={stop} open={openRun} />{!job!.active && <button className="text-xs text-muted underline cursor-pointer -mt-3 mb-4" onClick={() => { setSeen(job!.id); setJob(job); }}>Dismiss</button>}</div>}
          <div className="mb-5 overflow-x-auto"><Segmented label="Evaluations section" value={tab} onChange={(t) => setTab(t)} items={TABS.map((t) => ({ id: t.id, label: t.label }))} /></div>
          {tab === "overview" && (ov ? <Overview d={ov} goto={goto} open={openRun} setD={setOv} /> : <Skeleton className="h-60" />)}
          {tab === "new" && <NewRun key={`${useSetup}-${tick}`} onStarted={started} goto={goto} preset={{ setup: useSetup }} />}
          {tab === "runs" && (runs ? <Runs runs={runs} open={openRun} compare={(a, b) => setView({ kind: "compare", a, b })} showArchived={archived} setShowArchived={setArchived} /> : <Skeleton className="h-40" />)}
          {tab === "sets" && (sets ? <Sets sets={sets} reload={loadSets} goto={goto} /> : <Skeleton className="h-40" />)}
          {tab === "judge" && <JudgeTab />}
          {tab === "setups" && <Setups use={(id) => { setUseSetup(id); setTab("new"); }} />}
          {tab === "safety" && <Safety key={tick} />}
        </>
      )}
    </div></div>
  );
}

