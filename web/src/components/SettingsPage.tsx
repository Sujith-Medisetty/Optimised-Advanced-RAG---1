import { Check, Eye, EyeOff, FolderPlus, KeyRound, Loader2, RefreshCw, Trash2, X } from "lucide-react";
import { motion } from "motion/react";
import { Fragment, useCallback, useEffect, useMemo, useState } from "react";
import { api } from "../api";
import type { Me, SettingItem, SettingsView } from "../types";
import { Badge, Button, Card, PageHeader, Segmented, Skeleton, ease, useToast } from "../ui";

type Scope = "user" | "workspace";
const PROVIDER_NAMES: Record<string, string> = { anthropic: "Anthropic (Claude)", openai: "OpenAI", google: "Google (Gemini)", openai_compatible: "OpenAI-compatible server" };
const field = "field block w-full h-9 rounded-lg border border-line bg-surface px-3 text-sm";

export function SettingsPage({ me, onSaved }: { me: Me; onSaved: () => void }) {
  const toast = useToast();
  const isAdmin = me.user.role === "admin";
  const [view, setView] = useState<SettingsView | null>(null);
  const [scope, setScope] = useState<Scope>("user");
  const [draft, setDraft] = useState<Record<string, unknown>>({});
  const [shown, setShown] = useState<Record<string, string>>({}); // secrets the person chose to reveal (plaintext, only in memory)
  const [saving, setSaving] = useState(false);
  const [models, setModels] = useState<Record<string, string[]>>({});
  const [loadingModels, setLoadingModels] = useState(false);

  const load = useCallback(() => api<SettingsView>("/api/settings").then(setView).catch((e) => toast("bad", e.message)), [toast]);
  useEffect(() => { void load(); }, [load]);
  useEffect(() => { setDraft({}); setShown({}); }, [scope]);

  const items = scope === "user" ? view?.user : view?.workspace;
  const get = (i: SettingItem) => (i.key in draft ? draft[i.key] : i.value ?? i.default ?? "");
  const provider = String(items?.find((i) => i.key === (scope === "user" ? "model_provider" : "shared_provider")) ? get(items!.find((i) => i.key === (scope === "user" ? "model_provider" : "shared_provider"))!) : "anthropic");
  const dirty = Object.keys(draft).length > 0;
  const groups = useMemo(() => {
    const out: [string, SettingItem[]][] = [];
    for (const i of items ?? []) { const g = out.find(([n]) => n === i.group); if (g) g[1].push(i); else out.push([i.group, [i]]); }
    return out;
  }, [items]);

  async function save() {
    setSaving(true);
    try {
      const r = await api<{ settings: SettingsView }>(`/api/settings/${scope}`, { method: "PUT", json: { values: draft } });
      setView(r.settings); setDraft({}); setShown({}); toast("ok", "Saved"); onSaved();
    } catch (e) { toast("bad", e instanceof Error ? e.message : "Could not save"); }
    finally { setSaving(false); }
  }
  async function reveal(i: SettingItem) {
    if (i.key in shown) { setShown(({ [i.key]: _, ...rest }) => rest); return; }
    try { const r = await api<{ value: string }>("/api/settings/reveal", { method: "POST", json: { scope, key: i.key } }); setShown((s) => ({ ...s, [i.key]: r.value })); }
    catch (e) { toast("bad", e instanceof Error ? e.message : "Could not show it"); }
  }
  async function loadModels() {
    setLoadingModels(true);
    const keyItem = items?.find((i) => i.kind === "secret" && /api_key$/.test(i.key) && i.key.includes(scope === "user" ? "api_key" : "shared"));
    try {
      const r = await api<{ models: string[] }>("/api/settings/models", { method: "POST", json: { scope, provider, api_key: keyItem && typeof draft[keyItem.key] === "string" ? draft[keyItem.key] : undefined, base_url: draft[scope === "user" ? "base_url" : "shared_base_url"] as string | undefined } });
      setModels((m) => ({ ...m, [scope]: r.models })); toast("ok", `${r.models.length} models available`);
    } catch (e) { toast("bad", e instanceof Error ? e.message : "Could not load models"); }
    finally { setLoadingModels(false); }
  }
  async function importEnv() {
    try { const r = await api<{ moved: string[] }>("/api/settings/import-environment", { method: "POST" }); toast("ok", r.moved.length ? `Moved ${r.moved.length} key${r.moved.length > 1 ? "s" : ""} into encrypted settings. You can now delete them from .env.` : "Nothing to move"); void load(); onSaved(); }
    catch (e) { toast("bad", e instanceof Error ? e.message : "Could not move keys"); }
  }

  const modelKey = scope === "user" ? "model_name" : "shared_model";
  const envLeft = view?.workspace?.filter((i) => i.source === "environment") ?? [];

  // a plain function, not a component: a component defined here would be rebuilt on every keystroke and lose focus
  function renderRow(i: SettingItem) {
    if (i.key === "base_url" || i.key === "shared_base_url") { if (provider !== "openai_compatible") return null; }
    const v = get(i);
    const label = <div className="sm:w-56 shrink-0"><div className="text-sm font-medium">{i.label}</div>{i.help && <div className="text-xs text-muted mt-0.5 leading-snug">{i.help}</div>}</div>;
    let control: React.ReactNode;
    if (i.kind === "secret") {
      const typed = typeof draft[i.key] === "string" ? (draft[i.key] as string) : null;
      const plain = i.key in shown;
      const display = typed ?? (plain ? shown[i.key] : "");
      control = (
        <div className="flex items-center gap-2 w-full">
          <div className="relative flex-1">
            <input type={typed !== null || plain ? "text" : "password"} autoComplete="off" spellCheck={false} data-1p-ignore className={`${field} pr-10 font-mono`} value={display}
              placeholder={i.set ? (i.source === "environment" ? "Set in the server's .env" : `•••••••• saved ${i.hint ?? ""}`) : "Paste your key"}
              onChange={(e) => setDraft({ ...draft, [i.key]: e.target.value })} />
            {i.set && i.source !== "environment" && typed === null && (
              <button type="button" onClick={() => void reveal(i)} className="absolute right-1.5 top-1/2 -translate-y-1/2 size-7 grid place-items-center rounded-md text-muted hover:text-fg hover:bg-surface2 cursor-pointer" aria-label={plain ? `Hide ${i.label}` : `Show ${i.label}`} title={plain ? "Hide" : "Show"}>
                {plain ? <EyeOff className="size-4" /> : <Eye className="size-4" />}
              </button>)}
          </div>
          {i.set && i.source === "saved" && <Button size="sm" variant="ghost" className="hover:!text-bad" onClick={() => setDraft({ ...draft, [i.key]: "" })} aria-label={`Remove ${i.label}`}><Trash2 className="size-4" /></Button>}
          {i.source === "environment" && <Badge tone="warn">from .env</Badge>}
          {typed === "" && <Badge tone="bad">will be removed</Badge>}
        </div>);
    } else if (i.kind === "choice") {
      control = <select className={field} value={String(v)} disabled={!i.editable} onChange={(e) => setDraft({ ...draft, [i.key]: e.target.value })}>{i.choices.map((c) => <option key={c} value={c}>{PROVIDER_NAMES[c] ?? c[0].toUpperCase() + c.slice(1)}</option>)}</select>;
    } else if (i.kind === "bool") {
      control = <label className="inline-flex items-center gap-2 text-sm cursor-pointer"><input type="checkbox" className="size-4 accent-[var(--accent)]" checked={Boolean(v)} onChange={(e) => setDraft({ ...draft, [i.key]: e.target.checked })} />{Boolean(v) ? "On" : "Off"}</label>;
    } else if (i.kind === "number") {
      control = <input type="number" className={`${field} max-w-40 tabular`} min={i.lo ?? undefined} max={i.hi ?? undefined} step="any" value={String(v ?? "")} onChange={(e) => setDraft({ ...draft, [i.key]: e.target.value })} />;
    } else if (i.kind === "list") {
      control = <RootList value={(v as string[]) ?? []} onChange={(list) => setDraft({ ...draft, [i.key]: list })} />;
    } else {
      const isModel = i.key === modelKey;
      const list = `models-${scope}`;
      control = (
        <div className="flex items-center gap-2 w-full">
          <input className={field} list={isModel ? list : undefined} value={String(v ?? "")} disabled={!i.editable} placeholder={isModel ? "e.g. claude-sonnet-5-5" : ""} spellCheck={false} onChange={(e) => setDraft({ ...draft, [i.key]: e.target.value })} />
          {isModel && <><datalist id={list}>{(models[scope] ?? []).map((m) => <option key={m} value={m} />)}</datalist>
            <Button size="sm" onClick={() => void loadModels()} disabled={loadingModels}>{loadingModels ? <Loader2 className="size-4 animate-spin" /> : <RefreshCw className="size-4" />} Load models</Button></>}
        </div>);
    }
    return <div className="flex flex-col sm:flex-row sm:items-start gap-2 sm:gap-6 py-3.5">{label}<div className="flex-1 min-w-0">{control}</div></div>;
  }

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-4xl px-4 sm:px-8 py-8 pb-28">
        <PageHeader title="Settings" subtitle={scope === "user" ? "Bring your own model and set how the assistant behaves for you. Your keys are encrypted and only you can reveal them." : "Shared by the whole workspace. Only admins can see or change these."}
          actions={isAdmin ? <Segmented label="Settings group" value={scope} onChange={setScope} items={[{ id: "user", label: "Mine" }, { id: "workspace", label: "Workspace" }]} /> : undefined} />
        {!view ? <div className="space-y-3">{[0, 1, 2].map((i) => <Skeleton key={i} className="h-32" />)}</div> : (
          <div className="space-y-5">
            {scope === "user" && <Card className="p-4 flex items-start gap-3 text-sm"><span className="size-8 rounded-lg bg-accentsoft text-accent grid place-items-center shrink-0"><KeyRound className="size-4" /></span>
              <div><div className="font-medium">{me.llm ? <>Chat is using <span className="font-mono">{me.model}</span> {me.model_source === "workspace" ? "(the workspace's shared model)" : "(your own key)"}</> : "No model yet"}</div>
                <div className="text-muted text-xs mt-0.5">{me.llm ? "Add your own key below to use a different model for yourself." : me.model_hint}</div></div></Card>}
            {scope === "workspace" && envLeft.length > 0 && <Card className="p-4 flex flex-wrap items-center gap-3 text-sm"><div className="flex-1 min-w-60"><div className="font-medium">{envLeft.length} key{envLeft.length > 1 ? "s are" : " is"} still in the server's .env file</div><div className="text-xs text-muted mt-0.5">Move {envLeft.length > 1 ? "them" : "it"} into the encrypted settings here (the values never reach your browser), then delete {envLeft.length > 1 ? "them" : "it"} from .env.</div></div><Button onClick={() => void importEnv()}>Move into settings</Button></Card>}
            {groups.map(([name, rows], gi) => (
              <motion.div key={`${scope}-${name}`} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ ...ease, delay: gi * 0.04 }}>
                <h2 className="text-[11px] uppercase tracking-wider text-muted font-medium mb-2 px-1">{name}</h2>
                <Card className="px-4 sm:px-5 divide-y divide-line">{rows.map((i) => <Fragment key={i.key}>{renderRow(i)}</Fragment>)}</Card>
              </motion.div>))}
          </div>)}
      </div>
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
