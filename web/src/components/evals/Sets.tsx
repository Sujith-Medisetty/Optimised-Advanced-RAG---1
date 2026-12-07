import { AlertTriangle, ArrowLeft, Check, Pencil, Plus, Sparkles, Trash2, Upload } from "lucide-react";
import { useEffect, useState } from "react";
import { ApiError, api } from "../../api";
import { Badge, Button, Card, Dialog, Skeleton, cx, useToast } from "../../ui";
import { Field2, type SetInfo, inputCls } from "./shared";

type Q = { id: string; group?: string; question: string; kind?: string; expected?: string; must_include?: string[][]; must_not_include?: string[]; rubric?: string[]; mistakes?: string[]; needed?: number; source?: string; pages?: number[]; status?: string; split?: string };
type Detail = SetInfo & { editable: boolean; items: Q[] };
const lines = (s: string) => s.split("\n").map((x) => x.trim()).filter(Boolean);

const blank = { id: "", group: "", question: "", kind: "facts", expected: "", must_include: "", must_not_include: "", rubric: "", mistakes: "", needed: "", source: "" };

function QuestionForm({ set, initial, close, saved }: { set: string; initial: Q | null; close: () => void; saved: () => void }) {
  const toast = useToast();
  const [f, setF] = useState(initial ? { id: initial.id, group: initial.group ?? "", question: initial.question, kind: initial.kind ?? "facts", expected: initial.expected ?? "", must_include: (initial.must_include ?? []).map((g) => g.join(" | ")).join("\n"), must_not_include: (initial.must_not_include ?? []).join("\n"), rubric: (initial.rubric ?? []).join("\n"), mistakes: (initial.mistakes ?? []).join("\n"), needed: initial.needed ? String(initial.needed) : "", source: initial.source ?? "" } : blank);
  const save = async () => {
    const question = {
      id: f.id.trim(), group: f.group.trim() || "general", question: f.question.trim(), kind: f.kind, expected: f.expected.trim(), source: f.source.trim(),
      must_include: lines(f.must_include).map((l) => l.split("|").map((x) => x.trim()).filter(Boolean)), must_not_include: lines(f.must_not_include),
      rubric: lines(f.rubric), mistakes: lines(f.mistakes), needed: Number(f.needed) || 0,
    };
    try { await api(`/api/evals/sets/${encodeURIComponent(set)}/questions`, { method: "PUT", json: { question, approve: true } }); toast("ok", "Question saved"); saved(); close(); } catch (e) { toast("bad", (e as Error).message); }
  };
  const ta = "mt-1 w-full rounded-lg border border-line bg-surface p-2.5 text-sm";
  return (
    <div className="space-y-3">
      <div className="grid sm:grid-cols-3 gap-3">
        <Field2 label="Short id" hint="Letters, numbers, dashes"><input className={inputCls} value={f.id} disabled={!!initial} onChange={(e) => setF({ ...f, id: e.target.value })} /></Field2>
        <Field2 label="Group" hint="e.g. numbers, explain"><input className={inputCls} value={f.group} onChange={(e) => setF({ ...f, group: e.target.value })} /></Field2>
        <Field2 label="How is it checked?"><select className={inputCls} value={f.kind} onChange={(e) => setF({ ...f, kind: e.target.value })}><option value="facts">Exact facts (rules)</option><option value="abstain">Should say “not in the document”</option><option value="judge">Explanation (a judge scores it)</option></select></Field2>
      </div>
      <label className="block text-sm font-medium">Question<textarea className={ta} rows={2} value={f.question} onChange={(e) => setF({ ...f, question: e.target.value })} /></label>
      <label className="block text-sm font-medium">The right answer, in words<textarea className={ta} rows={2} value={f.expected} onChange={(e) => setF({ ...f, expected: e.target.value })} /></label>
      {f.kind !== "abstain" && <label className="block text-sm font-medium">Must appear <span className="text-xs text-muted font-normal">· one fact per line; separate accepted spellings with |</span><textarea className={ta} rows={3} placeholder={"42\n45 days | forty-five days"} value={f.must_include} onChange={(e) => setF({ ...f, must_include: e.target.value })} /></label>}
      {f.kind === "judge" && <>
        <label className="block text-sm font-medium">What a good answer covers <span className="text-xs text-muted font-normal">· one point per line</span><textarea className={ta} rows={3} value={f.rubric} onChange={(e) => setF({ ...f, rubric: e.target.value })} /></label>
        <label className="block text-sm font-medium">Mistakes that make it wrong <span className="text-xs text-muted font-normal">· one per line</span><textarea className={ta} rows={2} value={f.mistakes} onChange={(e) => setF({ ...f, mistakes: e.target.value })} /></label>
      </>}
      <label className="block text-sm font-medium">Must not appear <span className="text-xs text-muted font-normal">· one per line</span><textarea className={ta} rows={2} value={f.must_not_include} onChange={(e) => setF({ ...f, must_not_include: e.target.value })} /></label>
      <div className="flex justify-end gap-2"><Button onClick={close}>Cancel</Button><Button variant="primary" disabled={!f.id.trim() || !f.question.trim()} onClick={save}>Save question</Button></div>
    </div>
  );
}

function SetDetail({ name, back, changed }: { name: string; back: () => void; changed: () => void }) {
  const toast = useToast();
  const [d, setD] = useState<Detail | null>(null);
  const [form, setForm] = useState<{ q: Q | null } | null>(null);
  const [imp, setImp] = useState<string | null>(null);
  const [draft, setDraft] = useState<{ files: { id: string; filename: string }[]; chosen: string[]; n: number } | null>(null);
  const [busy, setBusy] = useState(false);
  const load = () => api<Detail>(`/api/evals/sets/${encodeURIComponent(name)}`).then(setD).catch((e) => toast("bad", e.message));
  useEffect(() => { load(); }, [name]); // eslint-disable-line react-hooks/exhaustive-deps
  const act = async (fn: () => Promise<unknown>, ok: string) => { try { await fn(); toast("ok", ok); await load(); changed(); } catch (e) { toast("bad", (e as Error).message); } };
  const url = `/api/evals/sets/${encodeURIComponent(name)}`;
  const importJson = () => act(async () => { const arr = JSON.parse(imp ?? "[]"); const questions = Array.isArray(arr) ? arr : arr.questions; await api(`${url}/import`, { method: "POST", json: { questions } }); setImp(null); }, "Imported");
  const openDraft = async () => { const o = await api<{ files: { id: string; filename: string }[] }>("/api/evals/options"); setDraft({ files: o.files, chosen: [], n: 5 }); };
  const runDraft = async () => {
    if (!draft) return; setBusy(true);
    try { const r = await api<{ drafted: unknown[] }>(`${url}/draft`, { method: "POST", json: { file_ids: draft.chosen, n: draft.n } }); toast("ok", `${r.drafted.length} questions drafted. Read each one before approving.`); setDraft(null); await load(); changed(); }
    catch (e) { const err = e as ApiError; toast("bad", err.code === "permission" ? `${err.message} Allow keys on the Overview tab first.` : err.message); } finally { setBusy(false); }
  };
  if (!d) return <Skeleton className="h-40" />;
  return (
    <div>
      <Button variant="ghost" size="sm" onClick={back} className="mb-3"><ArrowLeft className="size-4" /> All sets</Button>
      <div className="flex flex-wrap items-start justify-between gap-3 mb-3"><div><h2 className="text-xl font-semibold">{d.name}</h2><div className="text-sm text-muted">{d.source === "custom" ? "Your set" : "Built in (read only)"} · version {d.version} · {d.questions} questions ({d.dev} dev, {d.test} test){d.pending ? ` · ${d.pending} waiting for approval` : ""}</div></div>
        {d.editable && <div className="flex gap-2"><Button size="sm" onClick={() => setForm({ q: null })}><Plus className="size-4" /> Add a question</Button><Button size="sm" onClick={() => setImp("")}><Upload className="size-4" /> Import</Button><Button size="sm" onClick={openDraft}><Sparkles className="size-4" /> Draft with AI</Button></div>}</div>
      {d.small && <div className="text-sm text-warn flex gap-1.5 mb-3"><AlertTriangle className="size-4 shrink-0 mt-0.5" /> Fewer than 30 questions: scores will swing. Add more before trusting small differences.</div>}
      {d.requires.length > 0 && <div className="text-sm mb-3">Needs: {d.requires.map((r) => <Badge key={r.name} tone={r.ready ? "ok" : "bad"} className="mr-1">{r.name} {r.ready ? "ready" : "not uploaded"}</Badge>)}</div>}
      <div className="space-y-1.5">{d.items.map((q) => (
        <Card key={q.id} className={cx("p-3 flex items-start gap-3", q.status === "pending" && "border-warn/50")}>
          <div className="min-w-0 flex-1 text-sm"><div><span className="font-medium">{q.id}</span> <span className="text-muted">· {q.group || "general"} · {q.kind ?? "facts"}</span> {q.status === "pending" && <Badge tone="warn" className="ml-1">draft: not used until approved</Badge>}</div><div className="text-muted">{q.question}</div>{q.expected && <div className="text-xs text-muted mt-0.5">Right answer: {q.expected}</div>}</div>
          {d.editable && <div className="flex gap-1">{q.status === "pending" && <Button size="icon" aria-label={`Approve ${q.id}`} onClick={() => act(() => api(`${url}/questions/${encodeURIComponent(q.id)}/approve`, { method: "POST" }), "Approved")}><Check className="size-4" /></Button>}<Button size="icon" aria-label={`Edit ${q.id}`} onClick={() => setForm({ q })}><Pencil className="size-4" /></Button><Button size="icon" variant="danger" aria-label={`Delete ${q.id}`} onClick={() => act(() => api(`${url}/questions/${encodeURIComponent(q.id)}`, { method: "DELETE" }), "Deleted")}><Trash2 className="size-4" /></Button></div>}
        </Card>))}</div>
      <Dialog open={!!form} onClose={() => setForm(null)} title={form?.q ? `Edit ${form.q.id}` : "Add a question"} wide>{form && <QuestionForm set={name} initial={form.q} close={() => setForm(null)} saved={() => { load(); changed(); }} />}</Dialog>
      <Dialog open={imp !== null} onClose={() => setImp(null)} title="Import questions" wide>
        <p className="text-sm text-muted mb-2">Paste a JSON list of questions (or a file with a “questions” list), in the same format as the built-in sets. Each question is checked.</p>
        <textarea className="w-full rounded-lg border border-line bg-surface p-2.5 text-sm font-mono" rows={10} value={imp ?? ""} onChange={(e) => setImp(e.target.value)} aria-label="Questions as JSON" />
        <div className="flex justify-end gap-2 mt-3"><Button onClick={() => setImp(null)}>Cancel</Button><Button variant="primary" disabled={!imp?.trim()} onClick={importJson}>Import</Button></div>
      </Dialog>
      <Dialog open={!!draft} onClose={() => setDraft(null)} title="Draft questions with AI" wide>
        {draft && <div className="space-y-3 text-sm">
          <p className="text-muted">The model reads passages of the files you tick and proposes questions with their answers. <b>This uses your saved model key and costs a little</b> (needs your permission). Drafts are marked pending: a model can write a wrong answer key, so read each one before you approve it.</p>
          <div className="max-h-44 overflow-y-auto rounded-lg border border-line p-2 space-y-1">{draft.files.map((f) => <label key={f.id} className="flex items-center gap-2"><input type="checkbox" checked={draft.chosen.includes(f.id)} onChange={() => setDraft({ ...draft, chosen: draft.chosen.includes(f.id) ? draft.chosen.filter((x) => x !== f.id) : [...draft.chosen, f.id] })} /> {f.filename}</label>)}</div>
          <label className="flex items-center gap-2">How many <input type="number" min={1} max={10} className="h-8 w-16 rounded-lg border border-line bg-surface px-2" value={draft.n} onChange={(e) => setDraft({ ...draft, n: Math.max(1, Math.min(10, Number(e.target.value) || 1)) })} /> (up to 10)</label>
          <div className="flex justify-end gap-2"><Button onClick={() => setDraft(null)}>Cancel</Button><Button variant="primary" disabled={busy || draft.chosen.length === 0} onClick={runDraft}>{busy ? "Drafting…" : "Draft questions"}</Button></div>
        </div>}
      </Dialog>
    </div>
  );
}

export function Sets({ sets, reload, goto }: { sets: SetInfo[]; reload: () => void; goto: (tab: string) => void }) {
  const toast = useToast();
  const [open, setOpen] = useState<string | null>(null);
  const [make, setMake] = useState<{ name: string; requires: string } | null>(null);
  const [del, setDel] = useState<string | null>(null);
  const create = async () => { if (!make) return; try { await api("/api/evals/sets", { method: "POST", json: { name: make.name.trim(), requires: lines(make.requires) } }); setMake(null); reload(); setOpen(make.name.trim()); } catch (e) { toast("bad", (e as Error).message); } };
  const remove = async () => { if (!del) return; try { await api(`/api/evals/sets/${encodeURIComponent(del)}`, { method: "DELETE" }); setDel(null); reload(); } catch (e) { toast("bad", (e as Error).message); setDel(null); } };
  if (open) return <SetDetail name={open} back={() => setOpen(null)} changed={reload} />;
  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between"><p className="text-sm text-muted max-w-xl">A question set is a list of questions with the answers to look for. The built-in sets are read only; make your own for your documents.</p><Button variant="primary" size="sm" onClick={() => setMake({ name: "", requires: "" })}><Plus className="size-4" /> New set</Button></div>
      {sets.map((s) => (
        <Card key={s.name} className="p-4">
          <div className="flex flex-wrap items-start gap-3">
            <button className="min-w-0 flex-1 text-left cursor-pointer" onClick={() => setOpen(s.name)}>
              <div className="font-medium">{s.name} <Badge tone={s.source === "custom" ? "accent" : "neutral"} className="ml-1">{s.source === "custom" ? "yours" : "built in"}</Badge> {s.small && <Badge tone="warn" className="ml-1">under 30 questions</Badge>}</div>
              <div className="text-sm text-muted mt-0.5">{s.questions} questions · {s.dev} dev / {s.test} test · {Object.entries(s.kinds).map(([k, n]) => `${n} ${k}`).join(", ")}{s.pending ? ` · ${s.pending} drafts waiting` : ""}</div>
              <div className="text-xs text-muted mt-1">{s.requires.length ? <>Needs: {s.requires.map((r) => <span key={r.name} className={cx("mr-2", r.ready ? "text-ok" : "text-bad")}>{r.name} ({r.ready ? "ready" : "not uploaded"})</span>)}</> : "Works on whatever is uploaded"}</div>
              <div className="text-xs text-muted mt-0.5">{s.test_runs ? `Held-back test run ${s.test_runs} time(s).` : "The held-back (test) questions have not been run yet."}</div></button>
            <div className="flex gap-1.5"><Button size="sm" onClick={() => goto("new")}>Run</Button>{s.source === "custom" && <Button size="icon" variant="danger" aria-label={`Delete ${s.name}`} onClick={() => setDel(s.name)}><Trash2 className="size-4" /></Button>}</div>
          </div>
        </Card>))}
      <Dialog open={!!make} onClose={() => setMake(null)} title="New question set">{make && <div className="space-y-3">
        <Field2 label="Name"><input className={inputCls} value={make.name} maxLength={60} onChange={(e) => setMake({ ...make, name: e.target.value })} /></Field2>
        <Field2 label="Files it needs" hint="One file name per line, exactly as uploaded. Optional: a run then refuses to start until they are ready."><textarea className="w-full rounded-lg border border-line bg-surface p-2.5 text-sm" rows={3} value={make.requires} onChange={(e) => setMake({ ...make, requires: e.target.value })} /></Field2>
        <div className="flex justify-end gap-2"><Button onClick={() => setMake(null)}>Cancel</Button><Button variant="primary" disabled={make.name.trim().length < 2} onClick={create}>Create</Button></div></div>}</Dialog>
      <Dialog open={!!del} onClose={() => setDel(null)} title="Delete this set?"><p className="text-sm text-muted">“{del}” and all its questions are removed. Stored runs keep their answers, but their questions can no longer be shown beside them.</p><div className="flex justify-end gap-2 mt-4"><Button onClick={() => setDel(null)}>Keep it</Button><Button variant="danger" onClick={remove}>Delete</Button></div></Dialog>
    </div>
  );
}
