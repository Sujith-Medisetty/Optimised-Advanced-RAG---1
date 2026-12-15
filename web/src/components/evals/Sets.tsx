import { AlertTriangle, ArrowLeft, Check, CheckCheck, Pencil, Plus, Sparkles, Trash2, Upload } from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../../api";
import { Badge, Button, Card, Dialog, Skeleton, cx, fmtTok, useToast } from "../../ui";
import { Field2, NumberBox, SearchBox, type SetInfo, fmtWhen, inputCls, matches } from "./shared";

type Q = { id: string; group?: string; question: string; kind?: string; expected?: string; must_include?: string[][]; must_not_include?: string[]; rubric?: string[]; mistakes?: string[]; needed?: number; source?: string; pages?: number[]; evidence?: string[]; before?: string[]; status?: string; split?: string; notes?: string; table?: boolean };
type Detail = SetInfo & { editable: boolean; items: Q[] };
type Draft = { files: { id: string; filename: string }[]; chosen: string[]; n: number; complexity: "easy" | "mixed" | "hard"; kinds: string[]; check: boolean; instructions: string; ack: boolean; source: "ours" | "ragas" };
type DraftEstimate = { calls: number; questions: number; sections: number; tables?: number; tokens: { low: number; mid: number; high: number }; minutes: { low: number; high: number }; notes: string[] };
const lines = (s: string) => s.split("\n").map((x) => x.trim()).filter(Boolean);

const blank = { id: "", group: "", question: "", kind: "facts", expected: "", must_include: "", must_not_include: "", rubric: "", mistakes: "", needed: "", source: "", evidence: "", before: "" };

function QuestionForm({ set, initial, taken, close, saved }: { set: string; initial: Q | null; taken: string[]; close: () => void; saved: () => void }) {
  const toast = useToast();
  const [f, setF] = useState(initial ? { id: initial.id, group: initial.group ?? "", question: initial.question, kind: initial.kind ?? "facts", expected: initial.expected ?? "", must_include: (initial.must_include ?? []).map((g) => g.join(" | ")).join("\n"), must_not_include: (initial.must_not_include ?? []).join("\n"), rubric: (initial.rubric ?? []).join("\n"), mistakes: (initial.mistakes ?? []).join("\n"), needed: initial.needed ? String(initial.needed) : "", source: initial.source ?? "", evidence: (initial.evidence ?? []).join("\n"), before: (initial.before ?? []).join("\n") } : blank);
  const save = async () => {
    // a new question must not reuse an id: saving would silently replace the question that has it
    if (!initial && taken.includes(f.id.trim())) { toast("bad", `“${f.id.trim()}” is already used in this set. Choose another short id.`); return; }
    // fields the form does not show (expected pages, notes) are kept as they were
    const { status: _s, split: _sp, ...kept } = initial ?? ({} as Partial<Q>);
    const question = {
      ...kept,
      id: f.id.trim(), group: f.group.trim() || "general", question: f.question.trim(), kind: f.kind, expected: f.expected.trim(), source: f.source.trim(),
      must_include: lines(f.must_include).map((l) => l.split("|").map((x) => x.trim()).filter(Boolean)), must_not_include: lines(f.must_not_include),
      rubric: lines(f.rubric), mistakes: lines(f.mistakes), needed: Number(f.needed) || 0,
      evidence: f.kind === "abstain" ? [] : lines(f.evidence), before: lines(f.before),
    };
    try { await api(`/api/evals/sets/${encodeURIComponent(set)}/questions`, { method: "PUT", json: { question, approve: true } }); toast("ok", "Question saved"); saved(); close(); } catch (e) { toast("bad", (e as Error).message); }
  };
  const ta = "mt-1 w-full rounded-lg border border-line bg-surface p-2.5 text-sm";
  return (
    <div className="space-y-3">
      <div className="grid sm:grid-cols-3 gap-3">
        <Field2 label="Short id" hint="Letters, numbers, dashes"><input className={inputCls} value={f.id} disabled={!!initial} onChange={(e) => setF({ ...f, id: e.target.value })} /></Field2>
        <Field2 label="Group" hint="e.g. numbers, explain"><input className={inputCls} value={f.group} onChange={(e) => setF({ ...f, group: e.target.value })} /></Field2>
        <Field2 label="Kind of question" hint="The judge model grades every answer by meaning, against what you write below."><select className={inputCls} value={f.kind} onChange={(e) => setF({ ...f, kind: e.target.value })}><option value="facts">Short exact answer</option><option value="abstain">Should say “not in the document”</option><option value="judge">Explanation</option></select></Field2>
      </div>
      <label className="block text-sm font-medium">Earlier messages in the same chat <span className="text-xs text-muted font-normal">· optional; one message per line. They are asked first and answered live, then the question below; only its answer is graded (for follow-ups like “and for a couple?”)</span><textarea className={ta} rows={2} placeholder="What is the grocery supplement for a single adult?" value={f.before} onChange={(e) => setF({ ...f, before: e.target.value })} /></label>
      <label className="block text-sm font-medium">Question<textarea className={ta} rows={2} value={f.question} onChange={(e) => setF({ ...f, question: e.target.value })} /></label>
      <label className="block text-sm font-medium">The right answer, in words<textarea className={ta} rows={2} value={f.expected} onChange={(e) => setF({ ...f, expected: e.target.value })} /></label>
      {f.kind === "facts" && <label className="block text-sm font-medium">Key facts a right answer gives <span className="text-xs text-muted font-normal">· one fact per line; other ways to write it after |. The judge checks the meaning, not the exact words</span><textarea className={ta} rows={3} placeholder={"42 days\nin instalments\ncredit insurance | credit-insurance charges"} value={f.must_include} onChange={(e) => setF({ ...f, must_include: e.target.value })} /></label>}
      {f.kind === "judge" && <label className="block text-sm font-medium">What a good answer covers <span className="text-xs text-muted font-normal">· one point per line</span><textarea className={ta} rows={3} value={f.rubric} onChange={(e) => setF({ ...f, rubric: e.target.value })} /></label>}
      {<label className="block text-sm font-medium">{f.kind === "abstain" ? "Invented answers to watch for" : "Wrong answers to watch for"} <span className="text-xs text-muted font-normal">· optional; one per line; giving one fails the answer</span><textarea className={ta} rows={2} value={f.must_not_include} onChange={(e) => setF({ ...f, must_not_include: e.target.value })} /></label>}
      <label className="block text-sm font-medium">Mistakes that make it wrong <span className="text-xs text-muted font-normal">· optional; one statement per line</span><textarea className={ta} rows={2} value={f.mistakes} onChange={(e) => setF({ ...f, mistakes: e.target.value })} /></label>
      {f.kind !== "abstain" && !initial?.table && <label className="block text-sm font-medium">Evidence quotes <span className="text-xs text-muted font-normal">· optional; one per line, copied word for word from the document (the sentence that holds the answer): the run then shows where a wrong answer lost it</span><textarea className={ta} rows={2} placeholder="Physical goods can be returned within 45 days of delivery" value={f.evidence} onChange={(e) => setF({ ...f, evidence: e.target.value })} /></label>}
      <div className="flex justify-end gap-2"><Button onClick={close}>Cancel</Button><Button variant="primary" disabled={!f.id.trim() || !f.question.trim()} onClick={save}>Save question</Button></div>
    </div>
  );
}

/** The query that computed a table question's answer, as its notes record it ("…running this query: SELECT …"). */
const queryOf = (notes?: string) => /query:\s*((?:SELECT|WITH)\b[\s\S]*)$/i.exec(notes ?? "")?.[1]?.trim() ?? "";

type DocFile = { id: string; filename: string };
/** Tick documents by file name (the set stores names, so it still matches after a re-upload). */
export function DocPicker({ files, chosen, onChange, max }: { files: DocFile[]; chosen: string[]; onChange: (names: string[]) => void; max?: number }) {
  const names = [...new Set(files.map((f) => f.filename))];
  const missing = chosen.filter((c) => !names.includes(c));
  if (names.length === 0 && missing.length === 0) return <div className="text-sm text-muted">No documents are uploaded yet. Add some on the Sources page.</div>;
  const all = [...names, ...missing];
  return (
    <div>
      <div className="max-h-52 overflow-y-auto rounded-lg border border-line p-2 space-y-1">{all.map((n) => <label key={n} className="flex items-center gap-2 text-sm cursor-pointer"><input type="checkbox" checked={chosen.includes(n)} onChange={() => onChange(chosen.includes(n) ? chosen.filter((x) => x !== n) : [...chosen, n])} /> <span className="truncate">{n}</span>{missing.includes(n) && <span className="text-xs text-bad">not uploaded</span>}</label>)}</div>
      <div className="flex items-center gap-3 mt-1.5 text-xs">
        <button type="button" className="underline text-muted hover:text-fg cursor-pointer disabled:opacity-50 disabled:no-underline disabled:cursor-default" disabled={names.every((n) => chosen.includes(n))} onClick={() => onChange([...new Set([...chosen, ...names])])}>Select all</button>
        <button type="button" className="underline text-muted hover:text-fg cursor-pointer disabled:opacity-50 disabled:no-underline disabled:cursor-default" disabled={chosen.length === 0} onClick={() => onChange([])}>Clear</button>
        <span className="text-muted">{chosen.length} of {all.length} selected</span>
      </div>
      {max !== undefined && chosen.length > max && <div className="text-xs text-bad mt-1">At most {max} documents here: untick {chosen.length - max}.</div>}
    </div>
  );
}

function SetDetail({ name, back, changed, runSet, onDrafting, jobKey }: { name: string; back: () => void; changed: () => void; runSet: (name: string) => void; onDrafting: () => void; jobKey: string }) {
  const toast = useToast();
  const [d, setD] = useState<Detail | null>(null);
  const [form, setForm] = useState<{ q: Q | null } | null>(null);
  const [imp, setImp] = useState<string | null>(null);
  const [draft, setDraft] = useState<Draft | null>(null);
  const [est, setEst] = useState<DraftEstimate | null>(null);
  const [estErr, setEstErr] = useState("");
  const [busy, setBusy] = useState(false);
  const [approveAll, setApproveAll] = useState(false);
  const [delQ, setDelQ] = useState<string | null>(null);  // a question waiting for "Delete" to be confirmed
  const load = () => api<Detail>(`/api/evals/sets/${encodeURIComponent(name)}`).then(setD).catch((e) => toast("bad", e.message));
  useEffect(() => { load(); }, [name, jobKey]); // eslint-disable-line react-hooks/exhaustive-deps  (a drafting job writes batches while it runs)
  const act = async (fn: () => Promise<unknown>, ok: string) => { try { await fn(); toast("ok", ok); await load(); changed(); } catch (e) { toast("bad", (e as Error).message); } };
  const url = `/api/evals/sets/${encodeURIComponent(name)}`;
  const importJson = () => act(async () => {
    let arr: unknown;
    try { arr = JSON.parse(imp ?? "[]"); } catch { throw new Error("That is not valid JSON. Paste a list of questions, or a file with a “questions” list."); }
    const questions = Array.isArray(arr) ? arr : arr && typeof arr === "object" && Array.isArray((arr as { questions?: unknown }).questions) ? (arr as { questions: unknown[] }).questions : null;
    if (!questions) throw new Error("No questions found: paste a list of questions, or a file with a “questions” list.");
    await api(`${url}/import`, { method: "POST", json: { questions } }); setImp(null); }, "Imported");
  const openDraft = async () => {
    const o = await api<{ files: { id: string; filename: string }[] }>("/api/evals/options").catch((e) => { toast("bad", (e as Error).message); return null; });
    if (!o) return;
    setEst(null); setEstErr(""); setDraft({ files: o.files, chosen: d?.requires.length ? o.files.filter((f) => d.requires.some((r) => r.name.toLowerCase() === f.filename.toLowerCase())).map((f) => f.id) : [], n: 20, complexity: "mixed", kinds: ["facts", "judge", "abstain"], check: true, instructions: "", ack: false, source: "ours" });
  };
  const [docs, setDocs] = useState<{ files: { id: string; filename: string }[]; chosen: string[] } | null>(null);
  const openDocs = async () => { const o = await api<{ files: { id: string; filename: string }[] }>("/api/evals/options").catch((e) => { toast("bad", (e as Error).message); return null; }); if (!o) return; setDocs({ files: o.files, chosen: d?.requires.map((r) => r.name) ?? [] }); };
  const saveDocs = () => act(async () => { await api(url, { method: "PATCH", json: { requires: docs?.chosen ?? [] } }); setDocs(null); }, "Documents saved");
  const draftBody = (x: Draft) => ({ file_ids: x.chosen, n: x.n, complexity: x.complexity, kinds: x.kinds, check: x.check, instructions: x.instructions, acknowledged: x.ack, source: x.source });
  const draftKey = draft ? JSON.stringify([draft.chosen, draft.n, draft.complexity, draft.kinds, draft.check, draft.source]) : "";
  useEffect(() => {
    if (!draft || draft.chosen.length === 0 || (draft.source === "ours" && draft.kinds.length === 0)) { setEst(null); setEstErr(""); return; }
    setEst(null); setEstErr("");
    let live = true;  // only the reply to the latest choices counts: an older one may arrive last
    const t = setTimeout(() => {
      api<DraftEstimate>(`${url}/draft/estimate`, { method: "POST", json: draftBody(draft) })
        .then((r) => { if (live) setEst(r); }).catch((e) => { if (live) setEstErr(e.message); });
    }, 350);
    return () => { live = false; clearTimeout(t); };
  }, [draftKey]); // eslint-disable-line react-hooks/exhaustive-deps
  const runDraft = async () => {
    if (!draft) return; setBusy(true);
    try { await api(`${url}/draft`, { method: "POST", json: draftBody(draft) }); toast("ok", "Drafting started. Follow it at the top of the page; drafts appear here as they are written."); setDraft(null); onDrafting(); }
    catch (e) { toast("bad", (e as Error).message); } finally { setBusy(false); }
  };
  if (!d) return <Skeleton className="h-40" />;
  return (
    <div>
      <Button variant="ghost" size="sm" onClick={back} className="mb-3"><ArrowLeft className="size-4" /> All sets</Button>
      <div className="flex flex-wrap items-start justify-between gap-3 mb-3"><div><h2 className="text-xl font-semibold">{d.name}</h2><div className="text-sm text-muted">{d.source === "custom" ? "Your set" : "Built in (read only)"} · {d.questions} questions{d.pending ? ` · ${d.pending} waiting for approval` : ""}</div></div>
        <div className="flex flex-wrap gap-2"><Button size="sm" variant="primary" disabled={d.questions === 0} onClick={() => runSet(name)}>Run this set</Button>{d.editable && d.pending > 0 && <Button size="sm" onClick={() => setApproveAll(true)}><CheckCheck className="size-4" /> Approve all {d.pending}</Button>}{d.editable && <><Button size="sm" onClick={() => setForm({ q: null })}><Plus className="size-4" /> Add a question</Button><Button size="sm" onClick={() => setImp("")}><Upload className="size-4" /> Import</Button><Button size="sm" onClick={openDraft}><Sparkles className="size-4" /> Draft with AI</Button></>}</div></div>
      {d.small && <div className="text-sm text-warn flex gap-1.5 mb-3"><AlertTriangle className="size-4 shrink-0 mt-0.5" /> Fewer than 30 questions: scores can swing a lot. Add more before trusting small differences.</div>}
      <div className="text-sm mb-3 flex flex-wrap items-center gap-1.5"><span className="text-muted">Documents:</span>{d.requires.length === 0 ? <span className="text-muted">none chosen (works on any documents)</span> : d.requires.map((r) => <Badge key={r.name} tone={!r.ready ? "bad" : r.changed ? "warn" : "ok"}>{r.name}{!r.ready ? " · not uploaded" : r.changed ? " · replaced since the questions were checked" : ""}</Badge>)}{d.editable && <Button size="sm" variant="ghost" onClick={openDocs}><Pencil className="size-3.5" /> Change</Button>}</div>
      <div className="space-y-1.5">{d.items.map((q) => (
        <Card key={q.id} className={cx("p-3 flex items-start gap-3", q.status === "pending" && "border-warn/50")}>
          <div className="min-w-0 flex-1 text-sm"><div><span className="font-medium">{q.id}</span> <span className="text-muted">· {q.group || "general"} · {q.kind ?? "facts"}</span> {q.table && <Badge tone="neutral" className="ml-1">table</Badge>} {q.status === "pending" && <Badge tone="warn" className="ml-1">draft: not used until approved</Badge>}</div>{q.before?.length ? <div className="text-xs text-muted mt-0.5">Earlier in the chat: {q.before.map((m, i) => <span key={i}>{i ? " → " : ""}“{m}”</span>)}</div> : null}<div className="text-muted">{q.before?.length ? "Then: " : ""}{q.question}</div>{q.expected && <div className="text-xs text-muted mt-0.5">Right answer: {q.expected}</div>}{q.table && queryOf(q.notes) && <div className="text-xs text-muted mt-0.5 font-mono line-clamp-2" title={queryOf(q.notes)}>Computed by: {queryOf(q.notes)}</div>}</div>
          {d.editable && <div className="flex gap-1">{q.status === "pending" && <Button size="icon" aria-label={`Approve ${q.id}`} onClick={() => act(() => api(`${url}/questions/${encodeURIComponent(q.id)}/approve`, { method: "POST" }), "Approved")}><Check className="size-4" /></Button>}<Button size="icon" aria-label={`Edit ${q.id}`} onClick={() => setForm({ q })}><Pencil className="size-4" /></Button><Button size="icon" variant="danger" aria-label={`Delete ${q.id}`} onClick={() => setDelQ(q.id)}><Trash2 className="size-4" /></Button></div>}
        </Card>))}</div>
      <Dialog open={!!form} onClose={() => setForm(null)} title={form?.q ? `Edit ${form.q.id}` : "Add a question"} wide>{form && <QuestionForm set={name} initial={form.q} taken={d.items.map((q) => q.id)} close={() => setForm(null)} saved={() => { load(); changed(); }} />}</Dialog>
      <Dialog open={imp !== null} onClose={() => setImp(null)} title="Import questions" wide>
        <p className="text-sm text-muted mb-2">Paste a JSON list of questions (or a file with a “questions” list), in the same format as the built-in sets. Each question is checked.</p>
        <textarea className="w-full rounded-lg border border-line bg-surface p-2.5 text-sm font-mono" rows={10} value={imp ?? ""} onChange={(e) => setImp(e.target.value)} aria-label="Questions as JSON" />
        <div className="flex justify-end gap-2 mt-3"><Button onClick={() => setImp(null)}>Cancel</Button><Button variant="primary" disabled={!imp?.trim()} onClick={importJson}>Import</Button></div>
      </Dialog>
      <Dialog open={delQ !== null} onClose={() => setDelQ(null)} title={`Delete ${delQ ?? ""}?`}>
        <p className="text-sm text-muted">The question is removed from this set. Runs made before keep their answers to it.</p>
        <div className="flex justify-end gap-2 mt-4"><Button onClick={() => setDelQ(null)}>Keep it</Button><Button variant="danger" onClick={() => { const id = delQ!; setDelQ(null); act(() => api(`${url}/questions/${encodeURIComponent(id)}`, { method: "DELETE" }), "Deleted"); }}>Delete</Button></div>
      </Dialog>
      <Dialog open={approveAll} onClose={() => setApproveAll(false)} title={`Approve all ${d.pending} drafts?`}>
        <p className="text-sm text-muted">The model wrote both the questions and their answers, and it can get an answer wrong. A wrong answer key makes a good answer look bad. Skim them first if you can. Approved questions count in every run from now on.</p>
        <div className="flex justify-end gap-2 mt-4"><Button onClick={() => setApproveAll(false)}>Not yet</Button><Button variant="primary" onClick={() => act(async () => { const r = await api<{ approved: number; skipped: string[] }>(`${url}/approve-all`, { method: "POST" }); setApproveAll(false); if (r.skipped.length) toast("bad", `Left pending (not valid): ${r.skipped.join(", ")}`); }, "Approved")}>Approve all</Button></div>
      </Dialog>
      <Dialog open={!!docs} onClose={() => setDocs(null)} title="Documents for this set">
        {docs && <div className="space-y-3 text-sm"><p className="text-muted">This set is offered on the Run page when these documents are chosen.</p>
          <DocPicker files={docs.files} chosen={docs.chosen} max={50} onChange={(chosen) => setDocs({ ...docs, chosen })} />
          <div className="flex justify-end gap-2"><Button onClick={() => setDocs(null)}>Cancel</Button><Button variant="primary" onClick={saveDocs}>Save</Button></div></div>}
      </Dialog>
      <Dialog open={!!draft} onClose={() => setDraft(null)} title="Draft questions with AI" wide>
        {draft && <div className="space-y-4 text-sm">
          <p className="text-muted">The model reads the <b>real text</b> of the documents you tick, section by section, so the whole document is covered. It never works from summaries. For a <b>spreadsheet</b> it sees the columns and first rows (what the assistant sees) and writes the query behind each question; the <b>answer is computed by running that query</b>. Some questions join two spreadsheets, and with documents and spreadsheets chosen together some need both. Every draft is checked, and none counts until you approve it.</p>
          <div><div className="font-medium mb-1.5">Drafted by</div>
            <div className="flex gap-2">{([["ours", "Our drafter", "Writes from each section; facts, explanations and not-in-the-document traps; you choose difficulty."], ["ragas", "RAGAS", "An outside library: maps how passages connect, then writes single-hop and multi-hop questions (needing two or more places). Costs more."]] as const).map(([id, label, hint]) => <button key={id} onClick={() => setDraft({ ...draft, source: id })} className={cx("flex-1 rounded-lg border px-3 py-2 text-left cursor-pointer", draft.source === id ? "border-accent bg-accentsoft/40" : "border-line")}><div className="font-medium">{label}</div><div className="text-xs text-muted">{hint}</div></button>)}</div>
            {draft.source === "ragas" && <div className="text-xs text-muted mt-1">Every RAGAS question is turned into our format and passes the same checks as ours (found word for word in the text, fair to score, not copied, answered back), and counts only after you approve it.</div>}</div>
          <div><div className="font-medium mb-1.5">Documents and spreadsheets</div><DocPicker files={draft.files} max={20} chosen={draft.chosen.map((id) => draft.files.find((f) => f.id === id)?.filename ?? "")} onChange={(names) => setDraft({ ...draft, chosen: draft.files.filter((f) => names.includes(f.filename)).map((f) => f.id) })} /></div>
          <div className="grid sm:grid-cols-2 gap-4">
            <div><div className="font-medium mb-1.5">How many questions <span className="text-muted font-normal">(up to 50)</span></div>
              <div className="flex flex-wrap items-center gap-1.5">{[10, 20, 30, 50].map((n) => <button key={n} onClick={() => setDraft({ ...draft, n })} className={cx("h-8 px-3 rounded-lg border text-sm cursor-pointer", draft.n === n ? "border-accent bg-accentsoft/40" : "border-line")}>{n}</button>)}
                <NumberBox min={1} max={50} label="Number of questions" className="h-8 w-16 rounded-lg border border-line bg-surface px-2" value={draft.n} onChange={(n) => setDraft((d) => (d ? { ...d, n } : d))} /></div></div>
            {draft.source === "ours" && <div><div className="font-medium mb-1.5">How hard</div>
              <div className="flex gap-1.5">{([["easy", "Easy", "one fact, one place"], ["mixed", "Mixed", "some need a condition"], ["hard", "Hard", "combine parts, exceptions"]] as const).map(([id, label, hint]) => <button key={id} onClick={() => setDraft({ ...draft, complexity: id })} className={cx("flex-1 rounded-lg border px-2.5 py-1.5 text-left cursor-pointer", draft.complexity === id ? "border-accent bg-accentsoft/40" : "border-line")}><span className="block text-sm font-medium">{label}</span><span className="block text-[11px] text-muted">{hint}</span></button>)}</div></div>}
          </div>
          {draft.source === "ours" && <div><div className="font-medium mb-1.5">Kinds of question</div>
            <div className="space-y-1">{([["facts", "Exact facts", "a short answer: numbers, names, terms"], ["judge", "Explanations", "why / how / compare, with a checklist of points"], ["abstain", "Not in the document", "checks that it says so instead of inventing an answer"]] as const).map(([id, label, hint]) => <label key={id} className="flex items-start gap-2 cursor-pointer"><input type="checkbox" className="mt-1" checked={draft.kinds.includes(id)} onChange={() => setDraft({ ...draft, kinds: draft.kinds.includes(id) ? draft.kinds.filter((k) => k !== id) : [...draft.kinds, id] })} /><span><span className="font-medium">{label}</span> <span className="text-muted">· {hint}</span></span></label>)}</div></div>}
          <label className="flex items-start gap-2 cursor-pointer"><input type="checkbox" className="mt-1" checked={draft.check} onChange={(e) => setDraft({ ...draft, check: e.target.checked })} /><span><span className="font-medium">Double-check every question</span> <span className="text-muted">· a second pass answers each question from the text alone and drops the ones whose answer does not match the key (for a spreadsheet: checks that the query computes exactly what the question asks). Costs about twice as much; far fewer wrong keys. Recommended.</span></span></label>
          {draft.source === "ours" && <div><div className="font-medium mb-1">Your own instructions <span className="text-muted font-normal">(optional)</span></div>
            <textarea className="w-full rounded-lg border border-line bg-surface p-2.5 text-sm" rows={3} maxLength={1000} placeholder="For example: focus on capital requirements; ask the way a compliance officer would; skip the consultation history." value={draft.instructions} onChange={(e) => setDraft({ ...draft, instructions: e.target.value })} aria-label="Your own instructions" />
            <div className="text-xs text-muted mt-0.5">The rules above still apply: questions must come from the text.</div></div>}
          <div className="rounded-lg border border-line p-3 space-y-1.5">
            {draft.chosen.length === 0 ? <div className="text-muted">Choose at least one document or spreadsheet.</div> : draft.kinds.length === 0 && draft.source === "ours" ? <div className="text-muted">Choose at least one kind of question.</div> : estErr ? <div className="text-bad">{estErr}</div> : !est ? <Skeleton className="h-10" /> : (
              <>
                <div><b>{est.questions}</b> questions {draft.source === "ragas" ? "written by RAGAS" : <>from {est.sections > 0 && <><b>{est.sections}</b> sections</>}{est.sections > 0 && (est.tables ?? 0) > 0 && " and "}{(est.tables ?? 0) > 0 && <><b>{est.tables}</b> {est.tables === 1 ? "table" : "tables"}</>}</>} · about <b>{est.calls}</b> model calls · roughly <b>{fmtTok(est.tokens.mid)}</b> tokens (up to {fmtTok(est.tokens.high)}) · {est.minutes.low}–{est.minutes.high} min</div>
                {est.notes.map((n) => <div key={n} className="text-xs text-warn">{n}</div>)}
              </>)}
            <label className="flex items-start gap-2 cursor-pointer pt-1"><input type="checkbox" className="mt-1" checked={draft.ack} onChange={(e) => setDraft({ ...draft, ack: e.target.checked })} /> I understand this uses my saved model key and costs money.</label>
          </div>
          <div className="flex justify-end gap-2"><Button onClick={() => setDraft(null)}>Cancel</Button><Button variant="primary" disabled={busy || !draft.ack || !est || draft.chosen.length === 0 || (draft.kinds.length === 0 && draft.source === "ours")} onClick={runDraft}>{busy ? "Starting…" : "Draft questions"}</Button></div>
        </div>}
      </Dialog>
    </div>
  );
}

export function Sets({ sets, reload, runSet, startNew, clearStartNew, openName, clearOpen, onDrafting, jobKey }: { sets: SetInfo[]; reload: () => void; runSet: (name: string) => void; startNew: string[] | null; clearStartNew: () => void; openName: string | null; clearOpen: () => void; onDrafting: () => void; jobKey: string }) {
  const toast = useToast();
  const [open, setOpen] = useState<string | null>(null);
  const [make, setMake] = useState<{ name: string; docs: string[]; files: DocFile[] } | null>(null);
  const [del, setDel] = useState<string | null>(null);
  const [query, setQuery] = useState("");  // (a hook: above the early return below)
  const begin = async (docs: string[]) => { const o = await api<{ files: DocFile[] }>("/api/evals/options").catch((e) => { toast("bad", `The file list could not be loaded: ${e instanceof Error ? e.message : "no reply"}`); return { files: [] as DocFile[] }; }); setMake({ name: "", docs, files: o.files }); };
  useEffect(() => { if (openName) { setOpen(openName); clearOpen(); } }, [openName]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { if (startNew) { setOpen(null); begin(startNew); clearStartNew(); } }, [startNew]); // eslint-disable-line react-hooks/exhaustive-deps
  const create = async () => { if (!make) return; try { await api("/api/evals/sets", { method: "POST", json: { name: make.name.trim(), requires: make.docs } }); const n = make.name.trim(); setMake(null); reload(); setOpen(n); } catch (e) { toast("bad", (e as Error).message); } };
  const remove = async () => { if (!del) return; try { await api(`/api/evals/sets/${encodeURIComponent(del)}`, { method: "DELETE" }); setDel(null); reload(); } catch (e) { toast("bad", (e as Error).message); setDel(null); } };
  if (open) return <SetDetail key={open} name={open} back={() => setOpen(null)} changed={reload} runSet={runSet} onDrafting={onDrafting} jobKey={jobKey} />;
  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between gap-3"><p className="text-sm text-muted max-w-xl">A question set is a list of questions with the answers to look for, made for certain documents. Make one for your documents, add questions (or let the AI draft them), then run it.</p><Button variant="primary" size="sm" onClick={() => begin([])}><Plus className="size-4" /> New set</Button></div>
      <SearchBox value={query} onChange={setQuery} placeholder="Search sets by name or document" className="max-w-md" />
      {sets.filter((s) => matches(query, s.name, ...s.requires.map((r) => r.name))).length === 0 && <div className="text-sm text-muted py-6 text-center">No set matches “{query}”.</div>}
      {sets.filter((s) => matches(query, s.name, ...s.requires.map((r) => r.name))).map((s) => (
        <Card key={s.name} className="p-4">
          <div className="flex flex-wrap items-start gap-3">
            <button className="min-w-0 flex-1 text-left cursor-pointer" onClick={() => setOpen(s.name)}>
              <div className="font-medium">{s.name} <Badge tone={s.source === "custom" ? "accent" : "neutral"} className="ml-1">{s.source === "custom" ? "yours" : "built in"}</Badge> {s.small && <Badge tone="warn" className="ml-1">under 30 questions</Badge>} {s.questions > 0 && s.tables === s.questions ? <Badge tone="neutral" className="ml-1">tables: answers computed by a query</Badge> : s.with_pages === 0 && <Badge tone="neutral" className="ml-1">no expected pages: no citation accuracy</Badge>}</div>
              <div className="text-sm text-muted mt-0.5">{s.questions} questions{s.pending ? ` · ${s.pending} drafts waiting for your approval` : ""}{s.created ? ` · created ${fmtWhen(s.created)}` : ""}{s.updated && s.created && s.updated - s.created > 60 ? ` · changed ${fmtWhen(s.updated)}` : ""}</div>
              <div className="text-xs text-muted mt-1">{s.requires.length ? <>Documents: {s.requires.map((r) => <span key={r.name} className={cx("mr-2", !r.ready ? "text-bad" : r.changed ? "text-warn" : "text-ok")}>{r.name}{!r.ready ? " (not uploaded)" : r.changed ? " (replaced since checked)" : ""}</span>)}</> : "Works on any documents"}</div></button>
            <div className="flex gap-1.5"><Button size="sm" variant="primary" onClick={() => runSet(s.name)}>Run</Button>{s.source === "custom" && <Button size="icon" variant="danger" aria-label={`Delete ${s.name}`} onClick={() => setDel(s.name)}><Trash2 className="size-4" /></Button>}</div>
          </div>
        </Card>))}
      <Dialog open={!!make} onClose={() => setMake(null)} title="New question set">{make && <div className="space-y-3">
        <Field2 label="Name"><input className={inputCls} value={make.name} maxLength={60} onChange={(e) => setMake({ ...make, name: e.target.value })} aria-label="Set name" /></Field2>
        <Field2 group label="Documents it is for" hint="The Run page offers this set when these documents are chosen."><DocPicker files={make.files} chosen={make.docs} max={20} onChange={(docs) => setMake({ ...make, docs })} /></Field2>
        <div className="flex justify-end gap-2"><Button onClick={() => setMake(null)}>Cancel</Button><Button variant="primary" disabled={make.name.trim().length < 2} onClick={create}>Create and add questions</Button></div></div>}</Dialog>
      <Dialog open={!!del} onClose={() => setDel(null)} title="Delete this set?"><p className="text-sm text-muted">“{del}” and all its questions are removed. Earlier results keep their answers, but their questions can no longer be shown beside them.</p><div className="flex justify-end gap-2 mt-4"><Button onClick={() => setDel(null)}>Keep it</Button><Button variant="danger" onClick={remove}>Delete</Button></div></Dialog>
    </div>
  );
}
