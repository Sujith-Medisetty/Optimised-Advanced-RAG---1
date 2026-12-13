import { AlertTriangle, Check, ChevronDown, Eye, EyeOff, FolderPlus, KeyRound, Loader2, RefreshCw, Trash2, X } from "lucide-react";
import { motion } from "motion/react";
import { Fragment, useCallback, useEffect, useMemo, useState } from "react";
import { ApiError, api } from "../api";
import type { Me, SettingItem, SettingsView } from "../types";
import { Badge, Button, Card, Dialog, PageHeader, Skeleton, ease, useToast } from "../ui";

type Scope = "user" | "workspace";
const PROVIDER_NAMES: Record<string, string> = { anthropic: "Anthropic (Claude)", openai: "OpenAI", google: "Google (Gemini)", openai_compatible: "OpenAI-compatible server" };
const SERVERS: [string, string][] = [["MiniMax (global)", "https://api.minimax.io/v1"], ["MiniMax (China)", "https://api.minimaxi.com/v1"], ["OpenRouter", "https://openrouter.ai/api/v1"], ["DeepSeek", "https://api.deepseek.com"], ["Groq", "https://api.groq.com/openai/v1"], ["Together", "https://api.together.xyz/v1"]];
const field = "field block w-full h-9 rounded-lg border border-line bg-surface px-3 text-sm";

export function SettingsPage({ me, onSaved }: { me: Me; onSaved: () => void }) {
  const toast = useToast();
  const isAdmin = me.user.role === "admin";
  const [view, setView] = useState<SettingsView | null>(null);
  const [draft, setDraft] = useState<Record<string, unknown>>({});
  const [shown, setShown] = useState<Record<string, string>>({}); // secrets the person chose to reveal (plaintext, only in memory)
  const [saving, setSaving] = useState(false);
  const [models, setModels] = useState<Record<string, string[]>>({});
  const [loadingModels, setLoadingModels] = useState(false);
  const [confirm, setConfirm] = useState<string | null>(null); // the server asked before re-embedding every file

  const load = useCallback(() => api<SettingsView>("/api/settings").then(setView).catch((e) => toast("bad", e.message)), [toast]);
  useEffect(() => { void load(); }, [load]);

  const scopeOf = useMemo(() => {
    const m: Record<string, Scope> = {};
    for (const i of view?.user ?? []) m[i.key] = "user";
    for (const i of view?.workspace ?? []) m[i.key] = "workspace";
    return m;
  }, [view]);
  const get = (i: SettingItem) => (i.key in draft ? draft[i.key] : i.value ?? i.default ?? "");
  const providerItem = view?.user.find((i) => i.key === "model_provider");
  const provider = String(providerItem ? get(providerItem) : "anthropic");
  const dirty = Object.keys(draft).length > 0;
  const sections = useMemo(() => {
    type Sec = { id: string; title: string; hint: string; scope: Scope; open: boolean; rows: SettingItem[] };
    const defs: { id: string; title: string; hint: string; scope: Scope; open: boolean; has: (i: SettingItem) => boolean }[] = [
      { id: "model", title: "Your model", hint: "The model that answers your questions, and what it costs per million tokens.", scope: "user", open: true, has: (i) => ["Your model", "Cost display"].includes(i.group) && i.key !== "compaction_model" },
      { id: "answers", title: "Answers", hint: "How the assistant answers.", scope: "user", open: true, has: (i) => i.group === "Preferences" },
      { id: "keys", title: "Your service keys", hint: "Voyage and LlamaParse keys, used only for your own files and questions.", scope: "user", open: true, has: (i) => i.group === "Your service keys" },
      { id: "more", title: "Summaries and tests", hint: "A cheaper model for summarising long chats, and the judge model that grades evaluations.", scope: "user", open: false, has: () => true },
      { id: "reading", title: "Reading files (LlamaParse)", hint: "How PDF, Word, PowerPoint and HTML files are read, and the largest PDF allowed.", scope: "workspace", open: false, has: (i) => i.group === "Reading files" },
      { id: "embed", title: "Embeddings", hint: "The model that turns passages and questions into vectors for meaning search.", scope: "workspace", open: false, has: (i) => i.group === "Embeddings" },
      { id: "search", title: "Search", hint: "The reranker, and how passages are found, combined and handed to the assistant.", scope: "workspace", open: false, has: (i) => ["Reranking", "Search tuning"].includes(i.group) },
      { id: "passages", title: "Passages and safety", hint: "How files are cut into passages, and what happens to passwords found in them.", scope: "workspace", open: false, has: (i) => ["Passages", "Safety"].includes(i.group) },
      { id: "prices", title: "Prices (for cost display)", hint: "Voyage and LlamaParse prices, so answers and file uploads show what they cost. Empty = tokens only, never a guessed price.", scope: "workspace", open: false, has: (i) => i.group === "Prices" },
      { id: "people", title: "People and storage", hint: "Who can sign up, and how much each member may store.", scope: "workspace", open: false, has: () => true },
    ];
    const secs: Sec[] = defs.map((d) => ({ id: d.id, title: d.title, hint: d.hint, scope: d.scope, open: d.open, rows: [] }));
    for (const i of [...(view?.user ?? []), ...(view?.workspace ?? [])]) {
      const sc = scopeOf[i.key];
      const k = defs.findIndex((d) => d.scope === sc && d.has(i) && d.id !== "more" && d.id !== "people");
      const at = k >= 0 ? k : defs.findIndex((d) => d.scope === sc && (sc === "user" ? d.id === "more" : d.id === "people"));
      secs[at].rows.push(i);
    }
    return secs.filter((x) => x.rows.length > 0).map((x) => ({ ...x, open: x.open || x.rows.some((r) => r.needed_for && !r.set) }));
  }, [view, scopeOf]);

  async function save(confirmReindex = false) {
    setSaving(true);
    try {
      let reindexed = 0;
      for (const sc of ["user", "workspace"] as Scope[]) {
        const values = Object.fromEntries(Object.entries(draft).filter(([k]) => scopeOf[k] === sc));
        if (Object.keys(values).length === 0) continue;
        const r = await api<{ settings: SettingsView; reindexed: number }>(`/api/settings/${sc}`, { method: "PUT", json: { values, confirm_reindex: confirmReindex } });
        setView(r.settings); reindexed += r.reindexed;
        setDraft((d) => Object.fromEntries(Object.entries(d).filter(([k]) => !(k in values))));  // saved: keep only what is still unsaved
      }
      setShown({}); setConfirm(null);
      toast("ok", reindexed ? `Saved. Embedding ${reindexed} file${reindexed > 1 ? "s" : ""} again: watch the Pipeline page.` : "Saved"); onSaved();
    } catch (e) {
      if (e instanceof ApiError && e.status === 409) setConfirm(e.message);
      else toast("bad", e instanceof Error ? e.message : "Could not save");
    } finally { setSaving(false); }
  }
  async function reindexNow() {
    try { const r = await api<{ files: number }>("/api/settings/reindex", { method: "POST" }); toast("ok", `Embedding ${r.files} file${r.files === 1 ? "" : "s"} again`); void load(); }
    catch (e) { toast("bad", e instanceof Error ? e.message : "Could not start"); }
  }
  async function reveal(i: SettingItem) {
    if (i.key in shown) { setShown(({ [i.key]: _, ...rest }) => rest); return; }
    try { const r = await api<{ value: string }>("/api/settings/reveal", { method: "POST", json: { scope: scopeOf[i.key], key: i.key } }); setShown((s) => ({ ...s, [i.key]: r.value })); }
    catch (e) { toast("bad", e instanceof Error ? e.message : "Could not show it"); }
  }
  async function loadModels() {
    setLoadingModels(true);
    try {
      const r = await api<{ models: string[] }>("/api/settings/models", { method: "POST", json: { provider, api_key: typeof draft.api_key === "string" ? draft.api_key : undefined, base_url: draft.base_url as string | undefined } });
      setModels((m) => ({ ...m, user: r.models })); toast("ok", `${r.models.length} models available`);
    } catch (e) { toast("bad", e instanceof Error ? e.message : "Could not load models"); }
    finally { setLoadingModels(false); }
  }
  const modelKey = "model_name";

  // a plain function, not a component: a component defined here would be rebuilt on every keystroke and lose focus
  function renderRow(i: SettingItem) {
    if (i.key === "base_url") { if (provider !== "openai_compatible") return null; }
    const v = get(i);
    const label = <div className="sm:w-56 shrink-0"><div className="text-sm font-medium">{i.label}{i.needed_for && !i.set && <span className="ml-1.5 align-middle inline-flex"><Badge tone="warn" className="!px-1.5 !py-0 text-[11px]">needed</Badge></span>}{i.reindex && <span title="Changing this embeds every file again" className="ml-1.5 align-middle inline-flex"><Badge tone="warn" className="!px-1.5 !py-0 text-[11px]">re-embeds files</Badge></span>}</div>{i.help && <div className="text-xs text-muted mt-0.5 leading-snug">{i.help}</div>}</div>;
    let control: React.ReactNode;
    if (i.kind === "secret") {
      const typed = typeof draft[i.key] === "string" ? (draft[i.key] as string) : null;
      const plain = i.key in shown;
      const display = typed ?? (plain ? shown[i.key] : "");
      control = (
        <div className="flex items-center gap-2 w-full">
          <div className="relative flex-1">
            <input type={typed !== null || plain ? "text" : "password"} autoComplete="off" spellCheck={false} data-1p-ignore className={`${field} pr-10 font-mono`} value={display}
              placeholder={i.set ? `•••••••• saved ${i.hint ?? ""}` : "Paste your key"}
              onChange={(e) => setDraft({ ...draft, [i.key]: e.target.value })} />
            {i.set && typed === null && (
              <button type="button" onClick={() => void reveal(i)} className="absolute right-1.5 top-1/2 -translate-y-1/2 size-7 grid place-items-center rounded-md text-muted hover:text-fg hover:bg-surface2 cursor-pointer" aria-label={plain ? `Hide ${i.label}` : `Show ${i.label}`} title={plain ? "Hide" : "Show"}>
                {plain ? <EyeOff className="size-4" /> : <Eye className="size-4" />}
              </button>)}
          </div>
          {i.set && i.source === "saved" && <Button size="sm" variant="ghost" className="hover:!text-bad" onClick={() => setDraft({ ...draft, [i.key]: "" })} aria-label={`Remove ${i.label}`}><Trash2 className="size-4" /></Button>}
          {typed === "" && <Badge tone="bad">will be removed</Badge>}
        </div>);
    } else if (i.kind === "choice") {
      control = <select className={field} value={String(v)} disabled={!i.editable} onChange={(e) => setDraft({ ...draft, [i.key]: e.target.value })}>{i.choices.map((c) => <option key={c} value={c}>{i.labels[c] ?? PROVIDER_NAMES[c] ?? c[0].toUpperCase() + c.slice(1)}</option>)}</select>;
    } else if (i.kind === "bool") {
      control = <label className="inline-flex items-center gap-2 text-sm cursor-pointer"><input type="checkbox" className="size-4 accent-[var(--accent)]" checked={Boolean(v)} onChange={(e) => setDraft({ ...draft, [i.key]: e.target.checked })} />{Boolean(v) ? "On" : "Off"}</label>;
    } else if (i.kind === "number") {
      control = <input type="number" className={`${field} max-w-40 tabular`} min={i.lo ?? undefined} max={i.hi ?? undefined} step={i.integer ? 1 : "any"} placeholder={i.default == null ? "default" : String(i.default)} value={String(v ?? "")} onChange={(e) => setDraft({ ...draft, [i.key]: e.target.value })} />;
    } else if (i.kind === "list") {
      control = <RootList value={(v as string[]) ?? []} onChange={(list) => setDraft({ ...draft, [i.key]: list })} />;
    } else if (i.kind === "map") {
      control = <PairList value={(v as Record<string, string>) ?? {}} keyHint={i.key === "parser_by_ext" ? ".docx" : "*/finance/*"} options={["llamaparse", "plain"]} onChange={(m) => setDraft({ ...draft, [i.key]: m })} />;
    } else {
      const isModel = i.key === modelKey;
      const list = "models-list";
      control = (
        <div className="flex items-center gap-2 w-full">
          <input className={field} list={isModel ? list : undefined} value={String(v ?? "")} disabled={!i.editable} placeholder={isModel ? (provider === "openai_compatible" ? "The model id from your provider's docs" : "e.g. claude-sonnet-5-5") : i.key === "base_url" ? "https://…/v1" : ""} spellCheck={false} onChange={(e) => setDraft({ ...draft, [i.key]: e.target.value })} />
          {isModel && <><datalist id={list}>{(models.user ?? []).map((m) => <option key={m} value={m} />)}</datalist>
            <Button size="sm" onClick={() => void loadModels()} disabled={loadingModels}>{loadingModels ? <Loader2 className="size-4 animate-spin" /> : <RefreshCw className="size-4" />} Load models</Button></>}
        </div>);
    }
    if (i.key === "base_url") {
      const url = String(v ?? "").trim();
      control = (
        <div className="w-full space-y-2">
          {control}
          <div className="flex flex-wrap gap-1.5 items-center">
            <span className="text-[11px] text-muted">Fill in:</span>
            {SERVERS.map(([name, address]) => <button key={name} type="button" onClick={() => setDraft({ ...draft, base_url: address })} className={`h-6 px-2 rounded-full border text-[11px] cursor-pointer transition-colors ${url === address ? "border-accent text-accent" : "border-line text-muted hover:text-fg hover:border-linestrong"}`}>{name}</button>)}
          </div>
          {!url && <p className="text-xs text-warn flex items-center gap-1.5"><AlertTriangle className="size-3.5 shrink-0" /> Required: without it chat stays off (the key would otherwise go to OpenAI and be rejected).</p>}
        </div>);
    }
    return <div className="flex flex-col sm:flex-row sm:items-start gap-2 sm:gap-6 py-3.5">{label}<div className="flex-1 min-w-0">{control}</div></div>;
  }

  const sectionCard = (sec: (typeof sections)[number], gi: number) => (
    <motion.div key={sec.id} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ ...ease, delay: gi * 0.03 }}>
      {sec.open ? (
        <>
          <h2 className="text-[11px] uppercase tracking-wider text-muted font-medium mb-2 px-1">{sec.title}</h2>
          <Card className="px-4 sm:px-5 divide-y divide-line">{sec.rows.map((i) => <Fragment key={i.key}>{renderRow(i)}</Fragment>)}</Card>
        </>
      ) : (
        <Card className="px-4 sm:px-5">
          <details className="group" open={sec.rows.some((r) => r.key in draft)}>
            <summary className="flex items-center gap-3 py-3.5 cursor-pointer list-none"><span className="flex-1 min-w-0"><span className="text-sm font-medium">{sec.title}</span><span className="block text-xs text-muted">{sec.hint}</span></span><span className="text-xs text-muted">{sec.rows.length} setting{sec.rows.length > 1 ? "s" : ""}</span><ChevronDown className="size-4 text-muted transition-transform group-open:rotate-180" /></summary>
            <div className="divide-y divide-line border-t border-line">{sec.rows.map((i) => <Fragment key={i.key}>{renderRow(i)}</Fragment>)}</div>
          </details>
        </Card>
      )}
    </motion.div>
  );
  const mine = sections.filter((x) => x.scope === "user");
  const shared = sections.filter((x) => x.scope === "workspace");

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-4xl px-4 sm:px-8 py-8 pb-28">
        <PageHeader title="Settings" subtitle="Your keys are encrypted and private to you, even from admins." />
        {!view ? <div className="space-y-3">{[0, 1, 2].map((i) => <Skeleton key={i} className="h-32" />)}</div> : (
          <div className="space-y-5">
            <Card className="p-4 flex items-start gap-3 text-sm"><span className="size-8 rounded-lg bg-accentsoft text-accent grid place-items-center shrink-0"><KeyRound className="size-4" /></span>
              <div><div className="font-medium">{me.llm ? <>Chat is using <span className="font-mono">{me.model}</span> (your own key)</> : "No model yet"}</div>
                <div className="text-muted text-xs mt-0.5">{me.llm ? "Change the key or model below at any time." : me.model_hint}</div></div></Card>
            {me.missing_keys.length > 0 && <Card className="p-4 flex items-start gap-3 text-sm border-warn/50"><AlertTriangle className="size-5 text-warn shrink-0 mt-0.5" />
              <div><div className="font-medium">This workspace needs {me.missing_keys.length === 1 ? "a key" : "keys"} from you</div>
                <div className="text-xs text-muted mt-0.5">{me.missing_keys.map((k) => `${k.label} (${k.why})`).join(" · ")}. They are used only for your own files and questions, and billed to you.</div></div></Card>}
            {isAdmin && view.reindex_pending && <Card className="p-4 flex flex-wrap items-center gap-3 text-sm border-warn/50"><AlertTriangle className="size-5 text-warn shrink-0" /><div className="flex-1 min-w-60"><div className="font-medium">Files need to be embedded again</div><div className="text-xs text-muted mt-0.5">The embedding setup changed, so search finds nothing until files are processed with the new one. This uses your embedding provider.</div></div><Button variant="primary" onClick={() => void reindexNow()}>Re-index everything</Button></Card>}
            {mine.map((x, gi) => sectionCard(x, gi))}
            {isAdmin && shared.length > 0 && <div className="pt-3"><h2 className="text-base font-semibold">Workspace</h2><p className="text-sm text-muted mt-0.5 mb-3">Rules for everyone. Only admins see these; changes apply at once. Keys are never shared.</p><div className="space-y-3">{shared.map((x, gi) => sectionCard(x, gi))}</div></div>}
          </div>)}
      </div>
      <Dialog open={confirm !== null} onClose={() => setConfirm(null)} title="Embed every file again?">
        <p className="text-sm text-muted">{confirm}</p>
        <div className="mt-5 flex justify-end gap-2"><Button onClick={() => setConfirm(null)}>Cancel</Button><Button variant="primary" onClick={() => void save(true)} disabled={saving}>{saving ? <Loader2 className="size-4 animate-spin" /> : null} Save and re-embed</Button></div>
      </Dialog>
      <motion.div initial={false} animate={{ y: dirty ? 0 : 90, opacity: dirty ? 1 : 0 }} transition={ease} className="fixed bottom-5 left-1/2 -translate-x-1/2 z-30 pointer-events-none" aria-hidden={!dirty}>
        <div className="pointer-events-auto flex items-center gap-3 rounded-2xl border border-line bg-surface shadow-lg px-4 py-2.5 text-sm">
          <span className="text-muted">{Object.keys(draft).length} unsaved change{Object.keys(draft).length > 1 ? "s" : ""}</span>
          <Button size="sm" variant="ghost" onClick={() => { setDraft({}); setShown({}); }} disabled={!dirty}><X className="size-4" /> Discard</Button>
          <Button size="sm" variant="primary" onClick={() => void save()} disabled={saving || !dirty}>{saving ? <Loader2 className="size-4 animate-spin" /> : <Check className="size-4" />} Save</Button>
        </div>
      </motion.div>
    </div>
  );
}

function RootList({ value, onChange }: { value: string[]; onChange: (v: string[]) => void }) {
  const [text, setText] = useState("");
  const add = () => { const t = text.trim(); if (t && !value.includes(t)) onChange([...value, t]); setText(""); };
  return (
    <div className="space-y-2">
      {value.length === 0 && <div className="text-xs text-muted">No folders yet. Add the folder of a repository, for example <span className="font-mono">/Users/you/code/my-app</span>.</div>}
      {value.map((p) => (
        <div key={p} className="flex items-center gap-2 rounded-lg border border-line bg-surface2/40 pl-3 pr-1 h-9 text-sm">
          <span className="font-mono truncate flex-1" title={p}>{p}</span>
          <Button size="sm" variant="ghost" className="hover:!text-bad" onClick={() => onChange(value.filter((x) => x !== p))} aria-label={`Remove ${p}`}><X className="size-4" /></Button>
        </div>))}
      <div className="flex items-center gap-2">
        <input className={`${field} font-mono`} value={text} placeholder="/absolute/path/to/a/repository" spellCheck={false} onChange={(e) => setText(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter") { e.preventDefault(); add(); } }} />
        <Button size="sm" onClick={add} disabled={!text.trim()}><FolderPlus className="size-4" /> Add</Button>
      </div>
      <div className="text-xs text-muted">Folders are checked when you save. Code is read live, never copied or indexed.</div>
    </div>);
}

function PairList({ value, onChange, keyHint, options }: { value: Record<string, string>; onChange: (v: Record<string, string>) => void; keyHint: string; options: string[] }) {
  const [k, setK] = useState("");
  const [p, setP] = useState(options[0]);
  const add = () => { const key = k.trim(); if (key) onChange({ ...value, [key]: p }); setK(""); };
  const entries = Object.entries(value);
  return (
    <div className="space-y-2">
      {entries.length === 0 && <div className="text-xs text-muted">None. Files use the default parser.</div>}
      {entries.map(([key, parser]) => (
        <div key={key} className="flex items-center gap-2 rounded-lg border border-line bg-surface2/40 pl-3 pr-1 h-9 text-sm">
          <span className="font-mono truncate flex-1" title={key}>{key}</span><span className="text-muted">→</span><span className="w-24">{parser}</span>
          <Button size="sm" variant="ghost" className="hover:!text-bad" onClick={() => { const { [key]: _, ...rest } = value; onChange(rest); }} aria-label={`Remove ${key}`}><X className="size-4" /></Button>
        </div>))}
      <div className="flex items-center gap-2">
        <input className={`${field} font-mono`} value={k} placeholder={keyHint} spellCheck={false} onChange={(e) => setK(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter") { e.preventDefault(); add(); } }} />
        <select className={`${field} max-w-36`} value={p} onChange={(e) => setP(e.target.value)}>{options.map((o) => <option key={o}>{o}</option>)}</select>
        <Button size="sm" onClick={add} disabled={!k.trim()}>Add</Button>
      </div>
    </div>);
}
