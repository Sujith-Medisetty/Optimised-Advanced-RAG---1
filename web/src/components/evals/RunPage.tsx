import { AlertTriangle, Play } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ApiError, api } from "../../api";
import { Badge, Button, Card, Empty, Skeleton, cx, fmtNum, fmtTok, useToast } from "../../ui";
import { type Field, Field2, NumberBox, SearchBox, fmtWhen, matches, type JudgeChoice, type JudgeInfo, type Job, type Limits, type SetInfo, inputCls, mins, usd } from "./shared";

type Doc = { id: string; filename: string; space: string; size: number };
type Options = { sets: SetInfo[]; fields: Field[]; current: Record<string, unknown>; files: Doc[]; judge: JudgeInfo; prices: { price_in: number | null; price_out: number | null; voyage_rerank: number | null; voyage_embed: number | null }; limits: Limits; job: Job | null; ragas?: RagasOptions };
type RagasOptions = { available: boolean; metrics: string[]; defaults: string[]; labels: Record<string, string> };
type Estimate = {
  answers: number; judge_calls: number; assumed: boolean; questions: number; sets: Record<string, number>; tokens: { low: number; mid: number; high: number }; split: { input: number; output: number; cached: number }; minutes: { low: number; mid: number; high: number };
  usd: { low: number; mid: number; high: number } | null; notes: string[]; blocked: string[]; missing_files: string[]; needs_confirm: boolean; limits: Record<string, number>; rerank_tokens?: number; search_only?: boolean;
};

const numOrNull = (v: string) => (v.trim() === "" || Number.isNaN(Number(v)) ? null : Number(v));
const low = (s: string) => s.toLowerCase();

function Step({ n, title, hint, children }: { n: number; title: string; hint?: string; children: React.ReactNode }) {
  return <Card className="p-5"><div className="flex items-center gap-2.5"><span className="size-6 rounded-full bg-accentsoft text-accent text-[13px] font-semibold grid place-items-center">{n}</span><h3 className="font-semibold">{title}</h3></div>{hint && <p className="text-sm text-muted mt-1 ml-8">{hint}</p>}<div className="mt-3 sm:ml-8">{children}</div></Card>;
}

const EFFORTS = [["low", "Low (fastest)"], ["medium", "Medium"], ["high", "High"], ["xhigh", "Extra high"], ["max", "Max (slowest)"]];

export function RunPage({ job, refreshJob, onStarted, createSetFor, goSets, prefill, onPrefillUsed, active }: { job: Job | null; refreshJob: () => void; onStarted: () => void; createSetFor: (names: string[]) => void; goSets: (name: string) => void; prefill: string | null; onPrefillUsed: () => void; active: boolean }) {
  const toast = useToast();
  const [o, setO] = useState<Options | null>(null);
  const [docs, setDocs] = useState<string[]>([]);          // chosen upload ids
  const [pickedRaw, setPicked] = useState<string[]>([]);  // ticked question sets (see `picked` for those that count)
  const [size, setSize] = useState<"quick" | "all">("quick");
  const [tries, setTries] = useState(1);
  const [setQuery, setSetQuery] = useState("");  // filters the question sets of step 2
  const [mode, setMode] = useState<"answers" | "search">("answers");  // search: one search per question, no model
  const [answerWith, setAnswerWith] = useState<"chat" | "judge">("chat");  // which saved model answers the questions
  const [effort, setEffort] = useState("default");  // "default" = use what Settings says, change nothing
  const [judge, setJudge] = useState<JudgeChoice>({ mode: "answering", model: "", repeats: 1 });
  const [more, setMore] = useState(false);
  const [ragasOn, setRagasOn] = useState(false);  // also score the answers with RAGAS after the run
  const [citesOn, setCitesOn] = useState(true);  // check each answer's citations after the run (on by default)
  const [ragasMetrics, setRagasMetrics] = useState<string[] | null>(null);  // null = the defaults
  const [prices, setPrices] = useState({ price_in: "", price_out: "", voyage_rerank: "", voyage_embed: "" });
  const [workers, setWorkers] = useState(2);
  const [over, setOver] = useState<Record<string, unknown>>({});
  const [ack, setAck] = useState(false);
  const [confirmHigh, setConfirmHigh] = useState(false);
  const [est, setEst] = useState<Estimate | null>(null);
  const [estStale, setEstStale] = useState(false);  // options changed: the shown estimate is being recomputed
  const [estErr, setEstErr] = useState("");
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState("");

  const loaded = useRef(false);
  // The tab stays mounted while hidden, so its sets and files are fetched again each time it is opened: a set made
  // or drafted on the Sets tab, or a file uploaded since, is offered at once. Your choices here are kept.
  const load = useCallback(() => api<Options>("/api/evals/options").then((r) => {
    setO(r);
    if (!loaded.current) {  // the first time only: later reloads must not undo what you changed
      loaded.current = true;
      // by default the chat model is tested and the judge model (when one is saved) grades
      setJudge((j) => ({ ...j, mode: r.judge.saved_model ? "saved" : "answering", effort: r.judge.effort || "medium" }));
      setPrices({ price_in: r.prices.price_in?.toString() ?? "", price_out: r.prices.price_out?.toString() ?? "", voyage_rerank: r.prices.voyage_rerank?.toString() ?? "", voyage_embed: r.prices.voyage_embed?.toString() ?? "" });
    }
    return r;
  }).catch((e) => { toast("bad", e.message); return null; }), []); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { if (active) void load(); }, [active, load]);

  // "Run" was pressed on a question set: tick that set and the documents it is made for (a set for any documents: all of them)
  const [wanted, setWanted] = useState<string | null>(null);
  const retried = useRef<string | null>(null);
  useEffect(() => { if (prefill) { setWanted(prefill); onPrefillUsed(); } }, [prefill]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (!o || !wanted) return;
    const s = o.sets.find((x) => x.name === wanted);
    if (!s) {
      // a set this page has not seen yet (just made or drafted): fetch once more, then fill it in
      if (retried.current !== wanted) { retried.current = wanted; void load(); return; }
      toast("bad", `“${wanted}” was not found: it may have been deleted or renamed.`);
      setWanted(null);
      return;
    }
    setWanted(null);
    retried.current = null;
    const want = new Set(s.requires.map((r) => low(r.name)));
    const ids = s.requires.length ? o.files.filter((f) => want.has(low(f.filename))).map((f) => f.id) : o.files.map((f) => f.id);
    const have = new Set(o.files.filter((f) => ids.includes(f.id)).map((f) => low(f.filename)));
    const missing = s.requires.filter((r) => !have.has(low(r.name))).map((r) => r.name);
    setDocs(ids);
    if (s.questions === 0) toast("bad", `“${s.name}” has no approved questions yet${s.pending ? `: ${s.pending} drafts are waiting for your approval` : ""}.`);
    else if (missing.length === 0 && ids.length > 0) setPicked([s.name]);
    else toast("bad", missing.length ? `“${s.name}” needs ${missing.join(", ")}, which is not uploaded. Add it on the Sources page.` : "There are no documents yet. Add some on the Sources page.");
  }, [o, wanted]); // eslint-disable-line react-hooks/exhaustive-deps

  const chosenNames = useMemo(() => new Set((o?.files ?? []).filter((f) => docs.includes(f.id)).map((f) => low(f.filename))), [o, docs]);
  // a set is offered when at least one of its documents is ticked (or it is for any documents)
  const fits = (s: SetInfo) => s.requires.length === 0 || s.requires.some((r) => chosenNames.has(low(r.name)));
  const shown = (o?.sets ?? []).filter((s) => docs.length > 0 && fits(s));
  const missingOf = (s: SetInfo) => s.requires.filter((r) => !(o?.files ?? []).some((f) => low(f.filename) === low(r.name))).map((r) => r.name);
  const runnable = (s: SetInfo) => s.questions > 0 && missingOf(s).length === 0;
  const extraDocs = (s: SetInfo) => s.requires.filter((r) => !chosenNames.has(low(r.name)) && !missingOf(s).includes(r.name)).map((r) => r.name);
  const hidden = (o?.sets ?? []).filter((s) => !shown.includes(s));
  // The sets that count: ticked AND still fitting the ticked documents (and not deleted, nor missing a file). Worked
  // out on every draw from the current choices, never by an effect that edits the ticks: such an effect could run in
  // the same moment as "Run this set" fills them in, see the documents from before, and untick the set just filled in.
  const picked = pickedRaw.filter((n) => shown.some((s) => s.name === n && runnable(s)));
  // questions about spreadsheets are checked against the answer their query computed: the citation check and RAGAS
  // read passages, so they are offered only for the document questions (and not at all when every question is a table)
  const chosenSets = shown.filter((s) => picked.includes(s.name));
  const tableQs = chosenSets.reduce((n, s) => n + (s.tables ?? 0), 0);
  const onlyTables = chosenSets.length > 0 && tableQs === chosenSets.reduce((n, s) => n + s.questions, 0);
  const tablesNote = tableQs > 0 && !onlyTables ? ` Not for the ${tableQs} table questions: they are checked against the answer their query computed.` : "";
  // a document deleted since is unticked
  useEffect(() => { if (o) setDocs((d) => { const keep = d.filter((id) => o.files.some((f) => f.id === id)); return keep.length === d.length ? d : keep; }); }, [o]);

  const overrides = useMemo(() => {
    const out = { ...over } as Record<string, unknown>;
    if (effort !== "default") out.thinking_effort = effort;
    return out;
  }, [over, effort]);
  const body = () => ({
    set_names: picked, label: "", split: null, groups: [], spread: size === "quick" ? 20 : null, repeats: mode === "search" ? 1 : tries, workers, overrides, answer_with: answerWith, mode, setup_name: "", scope_files: docs,
    judge: mode === "search" ? { mode: "none" } : judge, price_in: numOrNull(prices.price_in), price_out: numOrNull(prices.price_out), voyage_rerank_price: numOrNull(prices.voyage_rerank), voyage_embed_price: numOrNull(prices.voyage_embed),
    acknowledged: ack, confirmed_high: confirmHigh,
    ragas: mode === "answers" && ragasOn && !onlyTables ? { metrics: ragasMetrics ?? o?.ragas?.defaults ?? [] } : null,
    citations: mode === "answers" && citesOn && !onlyTables,
  });
  const key = JSON.stringify([picked, size, tries, workers, overrides, answerWith, docs, judge, prices, mode, ragasOn, ragasMetrics, citesOn, onlyTables]);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const asked = useRef(0);  // only the reply to the latest request counts: an older one may arrive last
  useEffect(() => {
    const mine = ++asked.current;
    setEstStale(true); setEstErr("");
    if (picked.length === 0) { setEst(null); return; }
    clearTimeout(timer.current);
    timer.current = setTimeout(() => {
      api<Estimate>("/api/evals/estimate", { method: "POST", json: body() })
        .then((r) => { if (mine === asked.current) { setEst(r); setEstStale(false); setEstErr(""); } })
        .catch((e) => { if (mine === asked.current) setEstErr(e.message); });
    }, 350);
    return () => clearTimeout(timer.current);
  }, [key]); // eslint-disable-line react-hooks/exhaustive-deps

  // (above the early return: every hook runs on every render)
  // the job running now was started from this page: say so, instead of warning about "another" test
  const [mine, setMine] = useState(false);
  useEffect(() => { if (job && !job.active) setMine(false); }, [job?.id, job?.active]); // eslint-disable-line react-hooks/exhaustive-deps
  if (!o) return <Skeleton className="h-60" />;
  const toggle = (list: string[], set: (v: string[]) => void, v: string) => set(list.includes(v) ? list.filter((x) => x !== v) : [...list, v]);
  const togglePick = (s: SetInfo) => {
    if (picked.includes(s.name)) { setPicked(pickedRaw.filter((x) => x !== s.name)); return; }
    const want = new Set(s.requires.map((r) => low(r.name)));  // the set needs all its documents: add the ones not ticked yet
    setDocs((d) => [...new Set([...d, ...o.files.filter((f) => want.has(low(f.filename))).map((f) => f.id)])]);
    setPicked([...picked.filter((x) => x !== s.name), s.name]);
  };
  const start = async () => {
    setBusy(true); setMsg("");
    try { await api("/api/evals/start", { method: "POST", json: body() }); toast("ok", "Started"); setAck(false); setConfirmHigh(false); setMine(true); onStarted(); }
    catch (e) { const err = e as ApiError; setMsg(err.message); if (err.code === "confirm") setConfirmHigh(true); if (err.code === "busy") refreshJob(); }  // your choices stay as they are
    finally { setBusy(false); }
  };
  const raiseLimit = async () => {
    if (!est) return;
    const raise = (cur: number, need: number) => (cur === 0 ? 0 : Math.max(cur, need));  // 0 = no limit: stays none
    const lim = est.limits, needTok = Math.ceil(est.tokens.mid * 1.5), needUsd = est.usd ? Math.ceil(est.usd.mid * 1.5 * 100) / 100 : lim.per_run_usd;
    try {
      await api("/api/evals/limits", { method: "PUT", json: { values: { per_run_tokens: raise(lim.per_run_tokens, needTok), per_day_tokens: raise(lim.per_day_tokens, needTok * 3), per_run_usd: raise(lim.per_run_usd, needUsd), per_day_usd: raise(lim.per_day_usd, needUsd * 3) } } });
      setEstStale(true); const r = await api<Estimate>("/api/evals/estimate", { method: "POST", json: body() }); setEst(r); setEstStale(false);
    } catch (e) { toast("bad", (e as Error).message); }
  };
  const dollars = est?.usd;
  const canStart = picked.length > 0 && !!est && !estStale && !busy && ack && est.blocked.length === 0 && est.missing_files.length === 0 && !(est.needs_confirm && !confirmHigh) && !job?.active;
  const noSetsFor = docs.length > 0 && shown.length === 0;

  return (
    <div className="space-y-4">
      <Step n={1} title="Choose the documents" hint="The assistant will answer using only these.">
        {o.files.length === 0 ? <div className="text-sm text-muted">No documents are uploaded yet. Add some on the Sources page.</div> : (
          <>
            <div className="max-h-56 overflow-y-auto rounded-lg border border-line p-2 space-y-1">
              {o.files.map((f) => <label key={f.id} className="flex items-center gap-2 text-sm cursor-pointer rounded px-1.5 py-1 hover:bg-surface2/60"><input type="checkbox" checked={docs.includes(f.id)} onChange={() => toggle(docs, setDocs, f.id)} /><span className="min-w-0 flex-1 truncate">{f.filename}</span><span className="text-xs text-muted">{f.space}</span></label>)}
            </div>
            <div className="flex gap-3 mt-2 text-xs"><button className="underline text-muted cursor-pointer" onClick={() => setDocs(o.files.map((f) => f.id))}>Select all</button><button className="underline text-muted cursor-pointer" onClick={() => setDocs([])}>Clear</button><span className="text-muted">{docs.length} selected</span></div>
          </>
        )}
      </Step>

      <Step n={2} title="Choose the question sets" hint="Sets that use at least one of your chosen documents are shown. Pick one or several: a set brings along the rest of its documents.">
        {docs.length === 0 ? <div className="text-sm text-muted">Choose a document first.</div> : noSetsFor ? (
          <Empty icon={<AlertTriangle className="size-5" />} title="No question set for these documents yet" hint="Make one: add your own questions, or let the AI draft them from the documents." action={<Button variant="primary" size="sm" onClick={() => createSetFor(o.files.filter((f) => docs.includes(f.id)).map((f) => f.filename))}>Create a question set</Button>} />
        ) : (
          <div className="space-y-2">
            {shown.length > 4 && <SearchBox value={setQuery} onChange={setSetQuery} placeholder="Search sets by name or document" className="max-w-md" />}
            <div className="max-h-80 overflow-y-auto space-y-1.5 pr-1">
            {shown.filter((s) => picked.includes(s.name) || matches(setQuery, s.name, ...s.requires.map((r) => r.name))).map((s) => {
              const ok = runnable(s), miss = missingOf(s), extra = extraDocs(s);
              return (
                <label key={s.name} className={cx("flex items-start gap-2.5 rounded-lg border border-line p-3", ok ? "cursor-pointer hover:bg-surface2/50" : "opacity-70")}>
                  <input type="checkbox" className="mt-1" disabled={!ok} checked={picked.includes(s.name)} onChange={() => togglePick(s)} />
                  <span className="min-w-0 flex-1 text-sm"><span className="font-medium">{s.name}</span> <Badge tone={s.source === "custom" ? "accent" : "neutral"}>{s.source === "custom" ? "yours" : "built in"}</Badge>
                    <span className="block text-xs text-muted mt-0.5">{s.questions} questions{s.created ? ` · created ${fmtWhen(s.created)}` : ""}{s.requires.length ? ` · documents: ${s.requires.map((r) => r.name).join(", ")}` : " · works on any documents"}{s.small && s.questions > 0 ? " · few questions, so scores can swing" : ""}</span>
                    {s.requires.some((r) => r.changed) && <span className="block text-xs text-warn mt-0.5">⚠ {s.requires.filter((r) => r.changed).map((r) => r.name).join(", ")} was replaced since these questions were checked: expected answers and pages may be out of date</span>}
                    {s.questions === 0 && <span className="block text-xs text-warn mt-0.5">No approved questions yet{s.pending ? `: ${s.pending} AI-drafted ones are waiting for your approval.` : "."} <button type="button" className="underline cursor-pointer" onClick={(e) => { e.preventDefault(); goSets(s.name); }}>Open the set</button></span>}
                    {miss.length > 0 && <span className="block text-xs text-bad mt-0.5">Needs {miss.join(", ")}, which is not uploaded. Add it on the Sources page.</span>}
                    {ok && extra.length > 0 && !picked.includes(s.name) && <span className="block text-xs text-muted mt-0.5">Also uses {extra.join(", ")}: it is added when you tick this set.</span>}</span>
                </label>
              );
            })}
            </div>
            {hidden.length > 0 && <div className="text-xs text-muted pt-1">{hidden.length} other set(s) are for documents you have not chosen.</div>}
          </div>
        )}
      </Step>

      <Step n={3} title="How to run it">
        <Field2 group label="What to test" hint="Search only checks whether the right passage is found and how high it ranks, for keyword, meaning and combined search, before and after reranking. No chat model is used, so it costs only a few cents.">
          <div className="flex gap-2 mb-4">{([["answers", "The assistant's answers"], ["search", "Search only (no chat model)"]] as const).map(([id, label]) => <button key={id} onClick={() => setMode(id)} className={cx("flex-1 rounded-lg border px-3 py-2 text-sm text-left cursor-pointer", mode === id ? "border-accent bg-accentsoft/40" : "border-line")}>{label}</button>)}</div>
        </Field2>
        <div className="grid sm:grid-cols-2 gap-4">
          {mode === "answers" && <>
          <Field2 label="Model to test" hint="The model that answers the questions. Both are the ones saved in Settings, with their own keys.">
            <select className={inputCls} aria-label="Model to test" value={answerWith} onChange={(e) => {
              const v = e.target.value as "chat" | "judge";
              setAnswerWith(v);
              // the saved prices belong to the chat model: another model's are not known
              setPrices((p) => ({ ...p, price_in: v === "chat" ? o.prices.price_in?.toString() ?? "" : "", price_out: v === "chat" ? o.prices.price_out?.toString() ?? "" : "" }));
            }}>
              <option value="chat">Chat model: {o.judge.answering_model || "not set"}</option>
              {o.judge.saved_model && <option value="judge">Judge model: {o.judge.saved_model}</option>}
            </select>
          </Field2>
          <Field2 label="Thinking effort of the model to test" hint="Lower = faster and fewer tokens, maybe less careful. Run once at each and compare in Results.">
            <select className={inputCls} aria-label="Thinking effort of the model to test" value={effort} onChange={(e) => setEffort(e.target.value)}>
              {[["default", "Same as my Settings"], ...EFFORTS].map(([v, l]) => <option key={v} value={v}>{l}</option>)}
            </select>
          </Field2>
          <Field2 label="Judge" hint="The judge model grades every answer by meaning: facts, explanations and “not in the document” answers alike.">
            <select className={inputCls} aria-label="Judge" value={judge.mode} onChange={(e) => setJudge({ ...judge, mode: e.target.value as JudgeChoice["mode"] })}>
              {o.judge.saved_model && <option value="saved">Judge model: {o.judge.saved_model}</option>}
              <option value="answering">Chat model: {o.judge.answering_model || "not set"}</option>
              <option value="none">Nothing for now (answers stay ungraded until you judge the run)</option>
            </select>
            {judge.mode !== "none" && ((judge.mode === "saved" && answerWith === "judge") || (judge.mode === "answering" && answerWith === "chat")) && <span className="block text-xs text-warn mt-1">The judge is the model being tested: it tends to favour its own answers.</span>}
          </Field2>
          <Field2 label="Thinking effort of the judge" hint="The judge's own effort, whatever the tested model uses. Medium is a good balance.">
            <select className={inputCls} aria-label="Thinking effort of the judge" disabled={judge.mode === "none"} value={judge.effort || "medium"} onChange={(e) => setJudge({ ...judge, effort: e.target.value })}>
              {EFFORTS.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
            </select>
          </Field2>
          {mode === "answers" && onlyTables && <Field2 label="Citations and RAGAS"><span className="text-sm text-muted">Not used: every chosen question is about a table. Each answer is checked against the answer its question's query computed, and for citing the right files.</span></Field2>}
          {mode === "answers" && !onlyTables && <Field2 label="Citations" hint={`ALCE citation recall and precision: does each cited sentence say what its sources say, and does each citation help? Graded by ${judge.mode === "none" ? "the saved judge model" : "the judge chosen above"}, one call per answer (in the estimate).${tablesNote}`}>
            <label className="flex items-center gap-2 text-sm cursor-pointer"><input type="checkbox" checked={citesOn} onChange={(e) => setCitesOn(e.target.checked)} />Also check citations</label>
          </Field2>}
          {o.ragas && !onlyTables && <RagasChoice opts={o.ragas} on={ragasOn} setOn={setRagasOn} metrics={ragasMetrics ?? o.ragas.defaults} setMetrics={setRagasMetrics} judgeNone={judge.mode === "none"} note={tablesNote} />}
          </>}
          <Field2 group label="How many questions"><div className="flex gap-2">{([["quick", "A quick sample (about 20 per set)"], ["all", "All questions"]] as const).map(([id, label]) => <button key={id} onClick={() => setSize(id)} className={cx("flex-1 rounded-lg border px-3 py-2 text-sm text-left cursor-pointer", size === id ? "border-accent bg-accentsoft/40" : "border-line")}>{label}</button>)}</div></Field2>
          {mode === "answers" && <Field2 label="Tries per question" hint="More tries make the score steadier, and cost more."><select className={inputCls} aria-label="Tries per question" value={tries} onChange={(e) => setTries(Number(e.target.value))}>{[1, 2, 3].map((n) => <option key={n} value={n}>{n}</option>)}</select></Field2>}
        </div>
        <button className="text-sm text-muted underline mt-4 cursor-pointer" onClick={() => setMore(!more)}>{more ? "Hide" : "Show"} more options</button>
        {more && (
          <div className="mt-3 space-y-4">
            <div className="grid sm:grid-cols-4 gap-3">
              <Field2 label="Model input $/M tokens"><input type="number" step="any" className={inputCls} value={prices.price_in} onChange={(e) => setPrices({ ...prices, price_in: e.target.value })} /></Field2>
              <Field2 label="Model output $/M"><input type="number" step="any" className={inputCls} value={prices.price_out} onChange={(e) => setPrices({ ...prices, price_out: e.target.value })} /></Field2>
              <Field2 label="Voyage rerank $/M"><input type="number" step="any" className={inputCls} value={prices.voyage_rerank} onChange={(e) => setPrices({ ...prices, voyage_rerank: e.target.value })} /></Field2>
              <Field2 label="Voyage embed $/M"><input type="number" step="any" className={inputCls} value={prices.voyage_embed} onChange={(e) => setPrices({ ...prices, voyage_embed: e.target.value })} /></Field2>
            </div>
            <div className="text-xs text-muted -mt-2">With all four prices the estimate shows dollars. Without them it shows tokens only.</div>
            <Field2 label="Answers at once" hint="More is faster; the seconds then include some waiting."><NumberBox min={1} max={8} label="Answers at once" className={cx(inputCls, "max-w-24")} value={workers} onChange={setWorkers} /></Field2>
            <div><div className="text-sm font-medium mb-1">Change search settings for this test only</div>
              <div className="grid sm:grid-cols-2 gap-x-6 gap-y-2">
                {o.fields.filter((f) => f.workspace).map((f) => {
                  const on = f.key in over;
                  return (
                    <div key={f.key} className="text-sm"><label className="flex items-center gap-2 cursor-pointer"><input type="checkbox" checked={on} onChange={(e) => setOver((c) => { const n = { ...c }; if (e.target.checked) n[f.key] = o.current[f.key] ?? (f.kind === "bool" ? true : f.choices[0] ?? 0); else delete n[f.key]; return n; })} /> {f.label} <span className="text-xs text-muted">(now {String(o.current[f.key] ?? "–")})</span></label>
                      {on && (f.kind === "bool" ? <select aria-label={f.label} className={cx(inputCls, "mt-1 ml-6 w-auto")} value={String(over[f.key])} onChange={(e) => setOver((c) => ({ ...c, [f.key]: e.target.value === "true" }))}><option value="true">On</option><option value="false">Off</option></select>
                        : f.kind === "choice" ? <select aria-label={f.label} className={cx(inputCls, "mt-1 ml-6 w-auto")} value={String(over[f.key])} onChange={(e) => setOver((c) => ({ ...c, [f.key]: e.target.value }))}>{f.choices.map((c) => <option key={c}>{c}</option>)}</select>
                        : <input aria-label={f.label} type="number" step="any" className={cx(inputCls, "mt-1 ml-6 w-32")} value={String(over[f.key] ?? "")} onChange={(e) => setOver((c) => ({ ...c, [f.key]: numOrNull(e.target.value) }))} />)}
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        )}
      </Step>

      <Card className={cx("p-5 border-2", dollars && dollars.mid > (o.limits.values.confirm_over_usd ?? 1) ? "border-bad/60" : "border-warn/60")}>
        <div className="flex items-start gap-3">
          <AlertTriangle className="size-5 shrink-0 mt-0.5 text-warn" />
          <div className="min-w-0 flex-1 space-y-3">
            <div><h3 className="font-semibold">This costs real money</h3><p className="text-sm text-muted mt-0.5">{mode === "search" ? <>Every question is one search with <b>your saved Voyage key</b> (an embedding and a rerank). No chat model is called. Check the estimate, then start.</> : <>Every question is a normal paid request with <b>your saved keys</b>: to the model{judge.mode !== "none" ? " (and the judge)" : ""} and to Voyage for searching. Check the estimate, then start.</>}</p></div>
            {picked.length === 0 ? <div className="text-sm text-muted">Choose documents and at least one question set to see the estimate.</div> : estErr ? <div className="text-sm text-bad">{estErr}</div> : !est ? <Skeleton className="h-14" /> : (
              <div className={cx("grid sm:grid-cols-4 gap-3 text-sm transition-opacity duration-200", estStale && "opacity-50")} aria-busy={estStale}>
                <div><div className="text-xs text-muted">{mode === "search" ? "Searches" : "Answers"}</div><div className="text-lg font-semibold tabular">{est.answers}</div><div className="text-xs text-muted">{mode === "search" ? `${est.questions} questions, one search each` : `${est.questions} questions × ${tries}`}{est.judge_calls ? ` + ${est.judge_calls} judge calls` : ""}</div></div>
                {mode === "search" ? <div><div className="text-xs text-muted">Rerank tokens (Voyage)</div><div className="text-lg font-semibold tabular">{fmtTok(est.rerank_tokens ?? 0)}</div><div className="text-xs text-muted">no model tokens</div></div> : <div><div className="text-xs text-muted">Model tokens</div><div className="text-lg font-semibold tabular">{fmtTok(est.split.input)} in</div><div className="text-lg font-semibold tabular -mt-0.5">{fmtTok(est.split.output)} out</div><div className="text-xs text-muted">{est.split.cached ? `${fmtTok(est.split.cached)} more re-read from cache · ` : ""}range {fmtTok(est.tokens.low)}–{fmtTok(est.tokens.high)} in + out</div></div>}
                <div><div className="text-xs text-muted">Cost</div><div className="text-lg font-semibold tabular">{dollars ? `${usd(dollars.low)}–${usd(dollars.high)}` : "unknown"}</div><div className="text-xs text-muted">{dollars ? `about ${usd(dollars.mid)}` : "add prices under More options"}</div></div>
                <div><div className="text-xs text-muted">Time</div><div className="text-lg font-semibold tabular">{mins(est.minutes.low)}–{mins(est.minutes.high)}</div><div className="text-xs text-muted">{workers} at once</div></div>
              </div>
            )}
            {est?.notes.map((n) => <div key={n} className="text-xs text-muted">{n}</div>)}
            {est && est.blocked.length > 0 && <div className="text-sm text-bad">This is {est.blocked.join(" and ")}. <button className="underline cursor-pointer" onClick={raiseLimit}>Raise my limit and continue</button></div>}
            {est && est.missing_files.length > 0 && <div className="text-sm text-bad">These documents are needed by the chosen sets: {est.missing_files.join(", ")}. Select them in step 1.</div>}
            <label className="flex items-start gap-2 text-sm cursor-pointer"><input type="checkbox" className="mt-1" checked={ack} onChange={(e) => setAck(e.target.checked)} /> I understand this uses my keys and costs money{dollars ? ` (about ${usd(dollars.mid)})` : ""}.</label>
            {est?.needs_confirm && <label className="flex items-start gap-2 text-sm cursor-pointer text-bad"><input type="checkbox" className="mt-1" checked={confirmHigh} onChange={(e) => setConfirmHigh(e.target.checked)} /> This is above ${o.limits.values.confirm_over_usd}. I confirm that I want to spend it.</label>}
            {msg && <div className="text-sm text-bad">{msg}</div>}
            {job?.active && mine && <div className="text-sm text-ok">Your test is running. Follow it at the top of the page; its result opens from there when it finishes.</div>}
            {job?.active && !mine && <div className="text-sm text-warn">{job.kind === "draft" ? "Questions are being drafted" : job.status === "judging" ? "Answers are being judged" : job.status === "grading" ? "RAGAS is scoring answers" : job.status === "citing" ? "Citations are being checked" : job.status === "checking" ? "Answers are being judged and their citations checked" : "A test is already running"} (see the top of the page). Your choices here are kept: start when it has finished, or stop it first.</div>}
            <Button variant="primary" disabled={!canStart} onClick={start}><Play className="size-4" /> Start the test</Button>
            {est && <div className="text-xs text-muted">{fmtNum(est.answers)} {mode === "search" ? "searches" : "answers"}. You can stop it any time; {mode === "search" ? "searches" : "answers"} already started are kept.</div>}
          </div>
        </div>
      </Card>
    </div>
  );
}


// "Also score with RAGAS": RAGAS (an outside, well-known scoring library) grades the stored answers after the run, as a
// second opinion beside our own scores. Faithfulness is the one we have nowhere else: are the answer's claims backed
// by the passages it was given?
const RAGAS_HINTS: Record<string, string> = {
  faithfulness: "Share of the answer's claims that its passages back up. Low = made-up content.",
  answer_relevancy: "Does the answer address the question that was asked.",
  factual_correctness: "The answer's claims against the question's expected answer.",
  context_recall: "Share of the expected answer found in the passages given (a model's opinion; our search scores are measured).",
  context_precision: "Were the passages given useful, best first. Costs most: one call per passage.",
};
function RagasChoice({ opts, on, setOn, metrics, setMetrics, judgeNone, note }: { opts: RagasOptions; on: boolean; setOn: (v: boolean) => void; metrics: string[]; setMetrics: (m: string[]) => void; judgeNone: boolean; note: string }) {
  if (!opts.available) return <Field2 label="RAGAS scores"><span className="text-xs text-muted">RAGAS is not installed on this server (it is optional): <code>pip install -e ".[ragas]"</code></span></Field2>;
  const flip = (m: string) => setMetrics(metrics.includes(m) ? metrics.filter((x) => x !== m) : [...metrics, m]);
  return (
    <Field2 group label="RAGAS scores" hint={`A second opinion from RAGAS, graded by ${judgeNone ? "the saved judge model" : "the judge chosen above"} after the answers are in. Adds model tokens (in the estimate).${note}`}>
      <label className="flex items-center gap-2 text-sm cursor-pointer"><input type="checkbox" checked={on} onChange={(e) => setOn(e.target.checked)} />Also score with RAGAS</label>
      {on && <div className="mt-2 grid gap-1">{opts.metrics.map((m) => (
        <label key={m} className="flex items-start gap-2 text-sm cursor-pointer"><input type="checkbox" className="mt-1" checked={metrics.includes(m)} onChange={() => flip(m)} /><span>{opts.labels[m] ?? m}<span className="block text-xs text-muted">{RAGAS_HINTS[m]}</span></span></label>
      ))}{!metrics.length && <span className="text-xs text-warn">Tick at least one score.</span>}</div>}
    </Field2>
  );
}
