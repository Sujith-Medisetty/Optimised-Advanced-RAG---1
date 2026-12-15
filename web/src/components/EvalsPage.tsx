import { Square } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { api, errText } from "../api";
import { Badge, Button, Card, PageHeader, Segmented, Skeleton, fmtTok, tokenLine, useToast } from "../ui";
import { Results } from "./evals/Results";
import { CompareView, RunView } from "./evals/RunViews";
import { RunPage } from "./evals/RunPage";
import { Scorecard } from "./evals/Scorecard";
import { Sets } from "./evals/Sets";
import { type Job, type RunRow, type SetInfo, Progress, hms, useJob, usd } from "./evals/shared";

type Tab = "run" | "results" | "scorecard" | "sets";
const TABS: { id: Tab; label: string }[] = [{ id: "run", label: "Run a test" }, { id: "results", label: "Results" }, { id: "scorecard", label: "Scorecard" }, { id: "sets", label: "Question sets" }];

function JobPanel({ job, stop, open }: { job: Job; stop: () => void; open: (id: string) => void }) {
  const failed = job.status === "failed" || job.status === "aborted";
  const label = { starting: "Starting", running: "Running", judging: "Judging", grading: "Scoring with RAGAS", citing: "Checking citations", checking: "Checking answers", done: "Finished", stopped: "Stopped", aborted: "Stopped", failed: "Failed" }[job.status] ?? job.status;
  return (
    <Card className="p-4 mb-5 border-l-4 border-l-accent">
      <div className="flex flex-wrap items-center gap-3">
        <div className="min-w-0 flex-1"><div className="font-medium">{job.label} <Badge tone={job.active ? "accent" : failed ? "bad" : job.status === "stopped" ? "warn" : "ok"} className="ml-1">{label}</Badge></div>
          <div className="text-xs text-muted mt-0.5">{job.kind === "draft"
            ? <>{job.drafted ?? 0} of {job.target || job.total} questions ready{job.active ? " · they appear in the set as they pass the checks" : ""} · {fmtTok(job.tokens)} tokens used</>
            : <>{job.done} of {job.total} {job.status === "judging" ? "judged" : job.status === "grading" ? "scored by RAGAS" : job.status === "citing" ? "citations checked" : job.status === "checking" ? "checks done (each answer is judged and its citations checked: 2 checks an answer)" : "answers"} · {tokenLine({ input: job.input_tokens, cached: job.cache_read_tokens, output: job.output_tokens })}{job.cap_tokens ? ` (cap ${fmtTok(job.cap_tokens)} in + out)` : ""} · {job.usd == null ? "cost unknown" : `${usd(job.usd)}${job.cap_usd ? ` of ${usd(job.cap_usd)}` : ""}`}</>}{job.errors ? ` · ${job.errors} error(s)` : ""}{job.eta_seconds != null ? ` · about ${hms(job.eta_seconds)} left` : ""}</div></div>
        {job.active ? <Button size="sm" variant="danger" onClick={stop}><Square className="size-3.5" /> Stop</Button> : job.run_ids?.length === 1 ? <Button size="sm" onClick={() => open(job.run_ids[0])}>Open the result</Button> : job.run_ids?.length > 1 ? <Button size="sm" onClick={() => open("results")}>See the results</Button> : null}
      </div>
      {/* drafting fills by questions ready (what was asked for), not by model calls */}
      {(job.active || job.total > 0) && <div className="mt-3">{job.kind === "draft" ? <Progress done={Math.min(job.drafted ?? 0, job.target || 0)} total={job.target || job.total} /> : <Progress done={job.done} total={job.total} />}</div>}
      {job.message && <div className={`text-sm mt-2 ${failed ? "text-bad" : "text-muted"}`}>{job.message}</div>}
    </Card>
  );
}

export function EvalsPage() {
  const toast = useToast();
  const [tab, setTab] = useState<Tab>("run");
  const [view, setView] = useState<{ kind: "tabs" } | { kind: "run"; id: string } | { kind: "compare"; a: string; b: string }>({ kind: "tabs" });
  const { job, refresh } = useJob();
  // the last finished job whose result was shown: remembered in the browser, so a reload does not bring it back
  const [seen, setSeenState] = useState(() => { try { return localStorage.getItem("evals.seenJob") ?? ""; } catch { return ""; } });
  const setSeen = (id: string) => { setSeenState(id); try { localStorage.setItem("evals.seenJob", id); } catch { /* private mode */ } };
  const [runs, setRuns] = useState<RunRow[] | null>(null);
  const [archived, setArchived] = useState(false);
  const [sets, setSets] = useState<SetInfo[] | null>(null);
  const [startNew, setStartNew] = useState<string[] | null>(null);
  const [openSet, setOpenSet] = useState<string | null>(null);  // open this set's page when the Question sets tab shows
  const [prefill, setPrefill] = useState<string | null>(null);  // a set whose Run button was pressed: the Run tab opens with it filled in
  const [visited, setVisited] = useState<Set<Tab>>(() => new Set(["run"]));  // a tab stays mounted once shown, so switching back is instant
  useEffect(() => { setVisited((v) => (v.has(tab) ? v : new Set(v).add(tab))); }, [tab]);

  const runsAsked = useRef(0);  // the newest request for the list wins: an older reply that comes late is dropped
  const loadRuns = useCallback(() => {
    const n = ++runsAsked.current;
    return api<{ runs: RunRow[] }>(`/api/evals?archived=${archived}`).then((r) => { if (n === runsAsked.current) setRuns(r.runs); }).catch((e) => toast("bad", e.message));
  }, [archived]);
  const loadSets = useCallback(() => api<{ sets: SetInfo[] }>("/api/evals/sets").then((r) => setSets(r.sets)).catch((e) => toast("bad", e.message)), []);
  const reloadAll = () => { loadRuns(); loadSets(); };

  useEffect(() => { if (tab === "results") loadRuns(); }, [tab, archived, loadRuns]);
  useEffect(() => { if (tab === "sets") loadSets(); }, [tab, loadSets]);

  // when a job ends, refresh what it changed: once per job, also for a job that ended before the first poll saw it
  // running (a quick failure). `finished` counts the ends, so an open run's page reloads after it was re-judged.
  const ended = useRef<string | null>(null);
  const [finished, setFinished] = useState(0);
  useEffect(() => {
    if (!job || job.active || ended.current === job.id) return;
    ended.current = job.id;
    reloadAll();
    setFinished((n) => n + 1);
  }, [job?.id, job?.active]);

  const stop = async () => { try { await api("/api/evals/job/stop", { method: "POST" }); refresh(); } catch (e) { toast("bad", errText(e, "That did not work")); } };
  // Opening a result starts at its top; going back returns to where the list was.
  const scroller = useRef<HTMLDivElement>(null);
  const listTop = useRef(0);
  const show = (next: typeof view) => {
    if (view.kind === "tabs" && next.kind !== "tabs") listTop.current = scroller.current?.scrollTop ?? 0;
    setView(next);
    requestAnimationFrame(() => scroller.current?.scrollTo({ top: next.kind === "tabs" ? listTop.current : 0 }));
  };
  const openRun = (id: string) => { if (id === "results") { show({ kind: "tabs" }); setTab("results"); } else show({ kind: "run", id }); };
  const back = () => show({ kind: "tabs" });
  const started = () => { refresh(); setSeen(""); };
  // a running job, or a finished one not yet dismissed: a test with its runs, or a drafting job with its result
  // ("Drafted 28 of 30 …"), a re-judge, or one that failed before its first run (its reason must be seen). Always a
  // true/false: a bare count of 0 would be printed on the page.
  const showJob = !!job && (job.active || (seen !== job.id && ((job.run_ids?.length ?? 0) > 0 || job.kind !== "run"
    || job.status === "failed" || job.status === "aborted" || !!job.message)));
  // a finished result is shown in the page where it was seen finishing; once shown it counts as seen for later loads
  useEffect(() => {
    if (showJob && job && !job.active && seen !== job.id) { try { localStorage.setItem("evals.seenJob", job.id); } catch { /* private mode */ } }
  }, [showJob, job?.id, job?.active]);
  const jobPanel = showJob && <div><JobPanel job={job!} stop={stop} open={openRun} />{!job!.active && <button className="text-xs text-muted underline cursor-pointer -mt-3 mb-4" onClick={() => setSeen(job!.id)}>Dismiss</button>}</div>;

  return (
    <div ref={scroller} className="h-full overflow-y-auto"><div className="mx-auto max-w-4xl px-4 sm:px-8 py-8">
      {view.kind !== "tabs" && jobPanel /* a re-judge started from a run's page is followed there too */}
      {view.kind === "run" && <div className="fade-in"><RunView key={view.id} id={view.id} back={back} onChanged={reloadAll} refreshJob={refresh} reloadKey={finished} busy={!!job?.active} /></div>}
      {view.kind === "compare" && <div className="fade-in"><CompareView a={view.a} b={view.b} back={back} /></div>}
      <div hidden={view.kind !== "tabs"}>
          <PageHeader title="Evaluations" subtitle="Measure answer quality on question sets for your documents." />
          {jobPanel}
          <div className="mb-5 overflow-x-auto"><Segmented label="Evaluations section" value={tab} onChange={setTab} items={TABS} /></div>
          <div hidden={tab !== "run"} className={tab === "run" ? "fade-in" : undefined}><RunPage job={job} refreshJob={refresh} goSets={(name) => { setOpenSet(name); setTab("sets"); }} prefill={prefill} onPrefillUsed={() => setPrefill(null)} onStarted={started} createSetFor={(names) => { setStartNew(names); setTab("sets"); }} active={tab === "run" && view.kind === "tabs"} /></div>
          {visited.has("results") && <div hidden={tab !== "results"} className={tab === "results" ? "fade-in" : undefined}>{runs ? <Results runs={runs} open={openRun} compare={(a, b) => show({ kind: "compare", a, b })} showArchived={archived} setShowArchived={setArchived} goRun={() => setTab("run")} changed={loadRuns} /> : <Skeleton className="h-40" />}</div>}
          {visited.has("scorecard") && <div hidden={tab !== "scorecard"} className={tab === "scorecard" ? "fade-in" : undefined}><Scorecard open={openRun} reloadKey={finished} active={tab === "scorecard"} /></div>}
          {visited.has("sets") && <div hidden={tab !== "sets"} className={tab === "sets" ? "fade-in" : undefined}>{sets ? <Sets sets={sets} reload={loadSets} runSet={(name) => { setPrefill(name); setTab("run"); }} startNew={startNew} clearStartNew={() => setStartNew(null)} openName={openSet} clearOpen={() => setOpenSet(null)} onDrafting={refresh} jobKey={job?.kind === "draft" ? `${job.id}:${job.done}:${job.status}` : ""} /> : <Skeleton className="h-40" />}</div>}
      </div>
    </div></div>
  );
}
