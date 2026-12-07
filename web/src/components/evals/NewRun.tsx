import { AlertTriangle, KeyRound, Play } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { ApiError, api } from "../../api";
import { Badge, Button, Card, Skeleton, cx, fmtNum, useToast } from "../../ui";
import { type Field, Field2, type JudgeChoice, type JudgeInfo, JudgePicker, type Job, type Ledger, type Limits, type Permission, type SetInfo, type Setup, inputCls, mins, tokens, usd } from "./shared";

type Preset = { id: string; label: string; text: string; spread: number | null; repeats: number; split: string | null };
type Options = {
  sets: SetInfo[]; fields: Field[]; current: Record<string, unknown>; setups: Setup[]; default_setup: string | null; files: { id: string; filename: string; space: string; size: number }[];
  judge: JudgeInfo; prices: { price_in: number | null; price_out: number | null; voyage_rerank: number | null; voyage_embed: number | null }; limits: Limits; permission: Permission; ledger: Ledger; job: Job | null; presets: Preset[];
};
type Estimate = {
  answers: number; judge_calls: number; assumed: boolean; questions: number; tokens: { low: number; mid: number; high: number }; rerank_tokens: number; minutes: { low: number; mid: number; high: number };
  usd: { low: number; mid: number; high: number } | null; notes: string[]; blocked: string[]; missing_files: string[]; needs_confirm: boolean; permission: Permission; overrides: Record<string, unknown>;
};

const numOrNull = (v: string) => (v.trim() === "" || Number.isNaN(Number(v)) ? null : Number(v));

function Step({ n, title, children, hint }: { n: number; title: string; children: React.ReactNode; hint?: string }) {
  return <Card className="p-5"><div className="flex items-center gap-2.5 mb-1"><span className="size-6 rounded-full bg-accentsoft text-accent text-[13px] font-semibold grid place-items-center">{n}</span><h3 className="font-semibold">{title}</h3></div>{hint && <p className="text-sm text-muted mb-3 ml-8">{hint}</p>}<div className="ml-0 sm:ml-8 mt-3">{children}</div></Card>;
}

export function OverrideInput({ f, value, onChange }: { f: Field; value: unknown; onChange: (v: unknown) => void }) {
  if (f.kind === "bool") return <select aria-label={f.label} className={inputCls} value={String(value)} onChange={(e) => onChange(e.target.value === "true")}><option value="true">On</option><option value="false">Off</option></select>;
  if (f.kind === "choice") return <select aria-label={f.label} className={inputCls} value={String(value ?? "")} onChange={(e) => onChange(e.target.value)}>{f.choices.map((c) => <option key={c}>{c}</option>)}</select>;
  if (f.kind === "text") return <input aria-label={f.label} className={inputCls} value={String(value ?? "")} onChange={(e) => onChange(e.target.value)} />;
  return <input aria-label={f.label} type="number" step={f.kind === "float" ? "any" : 1} min={f.lo ?? undefined} max={f.hi ?? undefined} className={inputCls} value={value == null ? "" : String(value)} onChange={(e) => onChange(f.nullable && e.target.value === "" ? null : numOrNull(e.target.value))} />;
}

export function NewRun({ onStarted, goto, preset }: { onStarted: () => void; goto: (tab: string) => void; preset?: { setup?: string } }) {
  const toast = useToast();
  const [o, setO] = useState<Options | null>(null);
  const [setName, setSetName] = useState("");
  const [presetId, setPresetId] = useState("quick");
  const [split, setSplit] = useState<string>("");
  const [groups, setGroups] = useState<string[]>([]);
  const [spread, setSpread] = useState<number | null>(20);
  const [repeats, setRepeats] = useState(1);
  const [label, setLabel] = useState("");
  const [scope, setScope] = useState<"set" | "chosen">("set");
  const [chosen, setChosen] = useState<string[]>([]);
  const [setupId, setSetupId] = useState("");
  const [over, setOver] = useState<Record<string, unknown>>({});
  const [judge, setJudge] = useState<JudgeChoice>({ mode: "none", model: "", repeats: 1 });
  const [prices, setPrices] = useState({ price_in: "", price_out: "", voyage_rerank: "", voyage_embed: "" });
  const [workers, setWorkers] = useState(2);
  const [maxUsd, setMaxUsd] = useState("");
  const [maxTokens, setMaxTokens] = useState("");
  const [ack, setAck] = useState(false);
  const [confirmHigh, setConfirmHigh] = useState(false);
  const [est, setEst] = useState<Estimate | null>(null);
  const [estErr, setEstErr] = useState("");
  const [perm, setPerm] = useState<Permission | null>(null);
  const [busy, setBusy] = useState(false);
  const [serverMsg, setServerMsg] = useState<{ text: string; code: string } | null>(null);
  const [saveName, setSaveName] = useState("");

  useEffect(() => {
    api<Options>("/api/evals/options").then((r) => {
      setO(r); setPerm(r.permission);
      setSetName((r.sets.find((s) => s.source === "built-in") ?? r.sets[0])?.name ?? "");
      setPrices({ price_in: r.prices.price_in?.toString() ?? "", price_out: r.prices.price_out?.toString() ?? "", voyage_rerank: r.prices.voyage_rerank?.toString() ?? "", voyage_embed: r.prices.voyage_embed?.toString() ?? "" });
      const want = preset?.setup ?? "";
      if (want) setSetupId(want);
    }).catch((e) => toast("bad", e.message));
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const set = o?.sets.find((s) => s.name === setName);
  const setup = o?.setups.find((s) => s.id === setupId);
  const overrides = useMemo(() => ({ ...(setup?.overrides ?? {}), ...over }), [setup, over]);
  const body = () => ({
    set_name: setName, label, split: split || null, groups, limit: null, spread, repeats, workers, overrides, setup_name: setup?.name ?? "", scope_files: scope === "chosen" ? chosen : [],
    judge, price_in: numOrNull(prices.price_in), price_out: numOrNull(prices.price_out), voyage_rerank_price: numOrNull(prices.voyage_rerank), voyage_embed_price: numOrNull(prices.voyage_embed),
    max_tokens: numOrNull(maxTokens), max_usd: numOrNull(maxUsd), acknowledged: ack, confirmed_high: confirmHigh,
  });
  const key = JSON.stringify([setName, split, groups, spread, repeats, workers, overrides, scope, chosen, judge, prices]);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  useEffect(() => {
    if (!setName) return;
    clearTimeout(timer.current);
    timer.current = setTimeout(() => {
      api<Estimate>("/api/evals/estimate", { method: "POST", json: body() }).then((r) => { setEst(r); setEstErr(""); setPerm(r.permission); }).catch((e) => { setEst(null); setEstErr(e.message); });
    }, 350);
    return () => clearTimeout(timer.current);
  }, [key]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!o) return <Skeleton className="h-60" />;
  const applyPreset = (p: Preset) => { setPresetId(p.id); setSpread(p.spread); setRepeats(p.repeats); setSplit(p.split ?? ""); setGroups([]); };
  const allowKeys = async () => {
    try { setPerm(await api<Permission>("/api/evals/permission", { method: "POST", json: { hours: o.permission.default_hours } })); toast("ok", `Allowed for ${o.permission.default_hours} hours`); } catch (e) { toast("bad", (e as Error).message); }
  };
  const start = async () => {
    setBusy(true); setServerMsg(null);
    try { await api("/api/evals/start", { method: "POST", json: body() }); toast("ok", "Run started"); setAck(false); setConfirmHigh(false); onStarted(); }
    catch (e) {
      const err = e as ApiError;
      setServerMsg({ text: err.message, code: err.code });
      if (err.code === "confirm") setConfirmHigh(true);
    } finally { setBusy(false); }
  };
  const saveSetup = async () => {
    try { await api("/api/evals/setups", { method: "POST", json: { name: saveName.trim(), overrides } }); toast("ok", `Saved the setup “${saveName.trim()}”`); setSaveName(""); const r = await api<Options>("/api/evals/options"); setO(r); } catch (e) { toast("bad", (e as Error).message); }
  };
  const changed = Object.keys(over);
  const dollars = est?.usd;
  const high = (dollars?.mid ?? 0) > (o.limits.values.confirm_over_usd ?? 1);
  const canStart = !!est && !busy && ack && est.blocked.length === 0 && est.missing_files.length === 0 && !(est.needs_confirm && !confirmHigh);
  const active = o.job?.active;

  return (
    <div className="space-y-4">
      <Step n={1} title="What to test" hint="Pick a size. Smaller is cheaper; bigger is more trustworthy. You can adjust everything below.">
        <div className="grid sm:grid-cols-2 gap-2.5">
          {o.presets.map((p) => <button key={p.id} onClick={() => applyPreset(p)} className={cx("text-left rounded-xl border p-3 cursor-pointer hover:bg-surface2/60", presetId === p.id ? "border-accent bg-accentsoft/40" : "border-line")}><div className="font-medium text-sm">{p.label}</div><div className="text-xs text-muted mt-0.5">{p.text}</div></button>)}
        </div>
        <div className="grid sm:grid-cols-2 gap-3 mt-4">
          <Field2 label="Question set"><select aria-label="Question set" className={inputCls} value={setName} onChange={(e) => { setSetName(e.target.value); setGroups([]); }}>{o.sets.map((s) => <option key={s.name} value={s.name}>{s.name} ({s.questions} questions{s.source === "custom" ? ", yours" : ""})</option>)}</select></Field2>
          <Field2 label="Name this run" hint="Optional. A date is used otherwise."><input className={inputCls} value={label} maxLength={80} onChange={(e) => setLabel(e.target.value)} placeholder="e.g. fewer reranked passages" /></Field2>
        </div>
        {set && (
          <div className="mt-3 text-sm space-y-1.5">
            <div className="text-muted">{set.questions} questions · {set.dev} for tuning (dev) · {set.test} held back (test) · version {set.version}</div>
            {set.small && <div className="text-warn flex gap-1.5"><AlertTriangle className="size-4 shrink-0 mt-0.5" /> Fewer than 30 questions: one wrong answer moves the score by several points. Treat small differences as noise.</div>}
            {set.requires.length > 0 && <div>Needs: {set.requires.map((r) => <Badge key={r.name} tone={r.ready ? "ok" : "bad"} className="mr-1">{r.name} {r.ready ? "ready" : "not uploaded"}</Badge>)}</div>}
            {set.pending > 0 && <div className="text-muted">{set.pending} drafted question(s) are waiting for your approval and are not used.</div>}
          </div>
        )}
        <div className="grid sm:grid-cols-4 gap-3 mt-4">
          <Field2 label="Which questions"><select className={inputCls} aria-label="Which questions" value={split} onChange={(e) => { setSplit(e.target.value); setPresetId(""); }}><option value="">All</option><option value="dev">Tuning (dev) only</option><option value="test">Held-back (test) only</option></select></Field2>
          <Field2 label="At most (spread over groups)" hint="Empty = all"><input type="number" min={1} className={inputCls} value={spread ?? ""} onChange={(e) => { setSpread(numOrNull(e.target.value)); setPresetId(""); }} /></Field2>
          <Field2 label="Tries per question" hint="More is steadier, and costs more"><input type="number" min={1} max={10} className={inputCls} value={repeats} onChange={(e) => { setRepeats(Math.max(1, Math.min(10, Number(e.target.value) || 1))); setPresetId(""); }} /></Field2>
          <Field2 label="Only these groups" hint="Empty = every group"><div className="flex flex-wrap gap-1.5">{Object.keys(set?.groups ?? {}).map((g) => <button key={g} onClick={() => setGroups((x) => (x.includes(g) ? x.filter((y) => y !== g) : [...x, g]))} className={cx("rounded-md border px-1.5 py-0.5 text-xs cursor-pointer", groups.includes(g) ? "border-accent bg-accentsoft text-accent" : "border-line text-muted")}>{g}</button>)}</div></Field2>
        </div>
      </Step>

      <Step n={2} title="Which documents" hint="Questions are answered only from the files you allow, so you can test one document alone.">
        <div className="space-y-2 text-sm">
          <label className="flex items-center gap-2 cursor-pointer"><input type="radio" checked={scope === "set"} onChange={() => setScope("set")} /> Everything that is uploaded (normal)</label>
          <label className="flex items-center gap-2 cursor-pointer"><input type="radio" checked={scope === "chosen"} onChange={() => setScope("chosen")} /> Only the files I tick</label>
          {scope === "chosen" && <div className="max-h-44 overflow-y-auto rounded-lg border border-line p-2 space-y-1">{o.files.length === 0 ? <div className="text-muted">No ready files.</div> : o.files.map((f) => <label key={f.id} className="flex items-center gap-2"><input type="checkbox" checked={chosen.includes(f.id)} onChange={() => setChosen((c) => (c.includes(f.id) ? c.filter((x) => x !== f.id) : [...c, f.id]))} /> {f.filename} <span className="text-xs text-muted">({f.space})</span></label>)}</div>}
        </div>
      </Step>

      <Step n={3} title="What to change for this run" hint="Nothing here touches the live assistant: the change applies to this run only. Leave it all alone to measure how things are now.">
        <Field2 label="Start from a saved setup"><select className={inputCls} aria-label="Saved setup" value={setupId} onChange={(e) => setSetupId(e.target.value)}><option value="">Current settings (no change)</option>{o.setups.map((s) => <option key={s.id} value={s.id}>{s.name}{s.default ? " (current default)" : ""}</option>)}</select></Field2>
        {setup && <div className="text-xs text-muted mt-1.5">{Object.entries(setup.overrides).map(([k, v]) => `${k} = ${String(v)}`).join(" · ")}</div>}
        <details className="mt-3"><summary className="text-sm cursor-pointer font-medium">Change individual options{changed.length ? ` (${changed.length} changed)` : ""}</summary>
          <div className="mt-3 grid sm:grid-cols-2 gap-x-6 gap-y-3">
            {o.fields.map((f) => {
              const on = f.key in over;
              return (
                <div key={f.key} className="text-sm">
                  <label className="flex items-center gap-2 cursor-pointer font-medium"><input type="checkbox" checked={on} onChange={(e) => setOver((c) => { const n = { ...c }; if (e.target.checked) n[f.key] = o.current[f.key] ?? (f.kind === "bool" ? true : f.choices[0] ?? ""); else delete n[f.key]; return n; })} /> {f.label}</label>
                  <div className="text-xs text-muted ml-6">{f.help} Now: {String(o.current[f.key] ?? "–")}{f.workspace ? "" : " (per person)"}</div>
                  {on && <div className="ml-6 mt-1"><OverrideInput f={f} value={over[f.key]} onChange={(v) => setOver((c) => ({ ...c, [f.key]: v }))} /></div>}
                </div>
              );
            })}
          </div>
        </details>
      </Step>

      <Step n={4} title="Who judges explanation answers" hint="Short factual answers are checked by exact rules. Explanations need a judge model, which makes extra calls on your key.">
        <JudgePicker value={judge} onChange={setJudge} info={o.judge} allowNone />
      </Step>

      <Step n={5} title="Prices and speed" hint="Prices turn tokens into dollars (per million tokens). Taken from your Settings; you can change them for this run.">
        <div className="grid sm:grid-cols-4 gap-3">
          <Field2 label="Model, input $/M"><input type="number" step="any" className={inputCls} value={prices.price_in} onChange={(e) => setPrices({ ...prices, price_in: e.target.value })} /></Field2>
          <Field2 label="Model, output $/M"><input type="number" step="any" className={inputCls} value={prices.price_out} onChange={(e) => setPrices({ ...prices, price_out: e.target.value })} /></Field2>
          <Field2 label="Voyage rerank $/M"><input type="number" step="any" className={inputCls} value={prices.voyage_rerank} onChange={(e) => setPrices({ ...prices, voyage_rerank: e.target.value })} /></Field2>
          <Field2 label="Voyage embed $/M"><input type="number" step="any" className={inputCls} value={prices.voyage_embed} onChange={(e) => setPrices({ ...prices, voyage_embed: e.target.value })} /></Field2>
        </div>
        <div className="grid sm:grid-cols-3 gap-3 mt-3">
          <Field2 label="Answers at once" hint="More is faster but seconds then include waiting. Use 1 for final timing."><input type="number" min={1} max={8} className={inputCls} value={workers} onChange={(e) => setWorkers(Math.max(1, Math.min(8, Number(e.target.value) || 1)))} /></Field2>
          <Field2 label="Stop this run at $" hint="Needs prices. Never above your limit."><input type="number" step="any" className={inputCls} value={maxUsd} placeholder={String(o.limits.values.per_run_usd)} onChange={(e) => setMaxUsd(e.target.value)} /></Field2>
          <Field2 label="Stop this run at tokens"><input type="number" className={inputCls} value={maxTokens} placeholder={fmtNum(o.limits.values.per_run_tokens)} onChange={(e) => setMaxTokens(e.target.value)} /></Field2>
        </div>
      </Step>

      <Card className={cx("p-5 border-2", high || est?.blocked.length ? "border-bad/60" : "border-warn/60")}>
        <div className="flex items-start gap-3">
          <AlertTriangle className={cx("size-5 shrink-0 mt-0.5", high ? "text-bad" : "text-warn")} />
          <div className="min-w-0 flex-1 space-y-3">
            <div><h3 className="font-semibold">Review before you start</h3><p className="text-sm text-muted mt-0.5">This sends real requests with <b>your saved keys</b> to your answering model{judge.mode !== "none" ? ", the judge model" : ""} and to Voyage (search and reranking). Each answer is a normal paid request. Nothing here is free.</p></div>
            {estErr && <div className="text-sm text-bad">{estErr}</div>}
            {!est && !estErr && <Skeleton className="h-16" />}
            {est && (
              <div className="grid sm:grid-cols-4 gap-3 text-sm">
                <div><div className="text-xs text-muted">Answers</div><div className="text-lg font-semibold tabular">{est.answers}</div><div className="text-xs text-muted">{est.questions} questions × {repeats}{est.judge_calls ? ` + ${est.judge_calls} judge calls` : ""}</div></div>
                <div><div className="text-xs text-muted">Model tokens</div><div className="text-lg font-semibold tabular">{tokens(est.tokens.low)}–{tokens(est.tokens.high)}</div><div className="text-xs text-muted">about {tokens(est.tokens.mid)}</div></div>
                <div><div className="text-xs text-muted">Cost</div><div className={cx("text-lg font-semibold tabular", high && "text-bad")}>{dollars ? `${usd(dollars.low)}–${usd(dollars.high)}` : "unknown"}</div><div className="text-xs text-muted">{dollars ? `about ${usd(dollars.mid)}` : "fill in all four prices"}</div></div>
                <div><div className="text-xs text-muted">Time</div><div className="text-lg font-semibold tabular">{mins(est.minutes.low)}–{mins(est.minutes.high)}</div><div className="text-xs text-muted">{workers} at once</div></div>
              </div>
            )}
            {est?.notes.map((n) => <div key={n} className="text-xs text-muted">{n}</div>)}
            {est?.blocked.map((b) => <div key={b} className="text-sm text-bad">Blocked: {b}. Choose fewer questions, or raise the limit in Safety.</div>)}
            {est && est.missing_files.length > 0 && <div className="text-sm text-bad">Upload these files first: {est.missing_files.join(", ")}.</div>}
            {perm && !perm.valid ? (
              <div className="flex flex-wrap items-center gap-3 rounded-lg bg-warnsoft p-3 text-sm"><KeyRound className="size-4 text-warn" /><span className="flex-1">Your keys are not allowed for tests right now. Allowing is a deliberate step and lasts {o.permission.default_hours} hours.</span><Button size="sm" onClick={allowKeys}>Allow for {o.permission.default_hours} hours</Button></div>
            ) : perm && <div className="text-xs text-muted">Keys allowed for tests: {perm.text}</div>}
            <label className="flex items-start gap-2 text-sm cursor-pointer"><input type="checkbox" className="mt-1" checked={ack} onChange={(e) => setAck(e.target.checked)} /> I understand this uses my API keys and will cost money{dollars ? ` (about ${usd(dollars.mid)})` : ""}.</label>
            {est?.needs_confirm && <label className="flex items-start gap-2 text-sm cursor-pointer text-bad"><input type="checkbox" className="mt-1" checked={confirmHigh} onChange={(e) => setConfirmHigh(e.target.checked)} /> This is above ${o.limits.values.confirm_over_usd}. I confirm that I want to spend it.</label>}
            {serverMsg && <div className="text-sm text-bad">{serverMsg.text}{serverMsg.code === "permission" && <> <button className="underline cursor-pointer" onClick={allowKeys}>Allow now</button></>}</div>}
            {active && <div className="text-sm text-warn">A run is already going. Wait for it or stop it first.</div>}
            <div className="flex items-center gap-2"><Button variant="primary" disabled={!canStart || !!active || !perm?.valid} onClick={start}><Play className="size-4" /> Start run</Button></div>
            {Object.keys(overrides).length > 0 && <div className="flex flex-wrap items-center gap-2 text-sm"><input aria-label="Name for a new setup" className={cx(inputCls, "max-w-56")} placeholder="Save the changes as a setup…" value={saveName} onChange={(e) => setSaveName(e.target.value)} /><Button size="sm" disabled={saveName.trim().length < 2} onClick={saveSetup}>Save setup</Button><button className="text-xs text-muted underline cursor-pointer" onClick={() => goto("setups")}>Open setups</button></div>}
          </div>
        </div>
      </Card>
    </div>
  );
}
