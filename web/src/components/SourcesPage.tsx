import { AlertTriangle, Code2, Download, FileSpreadsheet, FileText, FolderGit2, FolderOpen, Globe, Lock, Plus, Search, SearchX, ShieldCheck, Trash2, UploadCloud, Users, Workflow, X } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useCallback, useEffect, useMemo, useRef, useState, type DragEvent } from "react";
import { ApiError, api, uploadFile } from "../api";
import type { Doc, Me, Overview, SearchResult } from "../types";
import { Badge, Button, Card, Dialog, Empty, PageHeader, Segmented, Skeleton, Spinner, cx, ease, fmtAgo, fmtBytes, fmtNum, spring, usePoll, useToast } from "../ui";

type Tab = "all" | "documents" | "tables" | "code";
type Pending = { name: string; pct: number; error?: string; done?: boolean };

const STATUS: Record<Doc["status"], { tone: "ok" | "warn" | "bad" | "accent" | "neutral"; label: string; help: string }> = {
  queued: { tone: "neutral", label: "Queued", help: "Waiting its turn" },
  indexing: { tone: "accent", label: "Indexing", help: "Being processed now" },
  ready: { tone: "ok", label: "Searchable", help: "Indexed and ready to answer questions" },
  skipped: { tone: "warn", label: "Not searchable", help: "It was read but nothing was indexed" },
  failed: { tone: "bad", label: "Failed", help: "Something went wrong while processing" },
};

function GroupPicker({ all, value, onChange }: { all: string[]; value: string[]; onChange: (v: string[]) => void }) {
  const chip = (on: boolean) => cx("px-2.5 h-7 rounded-full text-xs border cursor-pointer transition-colors", on ? "bg-accent text-accentfg border-accent" : "border-line bg-surface hover:bg-surface2");
  return (
    <div className="flex flex-wrap gap-1.5" role="group" aria-label="Who can see this">
      <button type="button" onClick={() => onChange([])} aria-pressed={value.length === 0} className={chip(value.length === 0)}>Everyone</button>
      {all.map((g) => { const on = value.includes(g); return <button key={g} type="button" aria-pressed={on} onClick={() => onChange(on ? value.filter((x) => x !== g) : [...value, g])} className={chip(on)}>{g}</button>; })}
    </div>
  );
}

function highlight(text: string, q: string) {
  const words = Array.from(new Set(q.toLowerCase().split(/\W+/).filter((w) => w.length >= 3)));
  if (!words.length) return text;
  const re = new RegExp(`(${words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")})`, "gi");
  return text.split(re).map((part, i) => (i % 2 ? <mark key={i} className="bg-accentsoft text-fg rounded px-0.5">{part}</mark> : part));
}

function AddFiles({ open, onClose, me, initial, onDone }: { open: boolean; onClose: () => void; me: Me; initial: File[]; onDone: () => void }) {
  const toast = useToast();
  const isAdmin = me.user.role === "admin";
  const [space, setSpace] = useState<"company" | "personal">("personal");
  const [groups, setGroups] = useState<string[]>([]);
  const [files, setFiles] = useState<File[]>([]);
  const [pending, setPending] = useState<Pending[]>([]);
  const [over, setOver] = useState(false);
  const [busy, setBusy] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => { if (open) { setFiles(initial); setPending([]); setBusy(false); setSpace(isAdmin ? "company" : "personal"); } }, [open]); // eslint-disable-line react-hooks/exhaustive-deps
  const add = (list: FileList | File[]) => setFiles((f) => [...f, ...Array.from(list)]);

  async function start() {
    setBusy(true);
    setPending(files.map((f) => ({ name: f.name, pct: 0 })));
    let failed = 0;
    await Promise.all(files.map(async (f, i) => {
      try {
        await uploadFile(f, space, space === "company" ? groups : [], (pct) => setPending((p) => p.map((x, j) => (j === i ? { ...x, pct } : x))));
        setPending((p) => p.map((x, j) => (j === i ? { ...x, pct: 100, done: true } : x)));
      } catch (e) {
        failed++;
        const msg = e instanceof ApiError ? e.message : "Upload failed";
        setPending((p) => p.map((x, j) => (j === i ? { ...x, error: msg } : x)));
      }
    }));
    setBusy(false);
    onDone();
    if (!failed) { toast("ok", `${files.length} file${files.length > 1 ? "s" : ""} added. Follow the steps on the Pipeline page.`); onClose(); }
  }

  return (
    <Dialog open={open} onClose={() => !busy && onClose()} title="Add files" wide>
      {isAdmin && (
        <div className="mb-4">
          <Segmented label="Where" value={space} onChange={setSpace} items={[{ id: "company", label: <><Users className="size-3.5" />Company</> }, { id: "personal", label: <><Lock className="size-3.5" />Only me</> }]} />
          <p className="text-xs text-muted mt-2">{space === "company" ? "Shared with the groups you choose below." : "Private: nobody else can see or search these."}</p>
        </div>
      )}
      {!isAdmin && <p className="text-xs text-muted mb-3 flex items-center gap-1.5"><Lock className="size-3.5" /> These files are private to you.</p>}
      {space === "company" && isAdmin && <div className="mb-4"><div className="text-xs text-muted mb-1.5 flex items-center gap-1"><ShieldCheck className="size-3.5" /> Who can see them</div><GroupPicker all={me.groups} value={groups} onChange={setGroups} /></div>}
      <div onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)} onDrop={(e: DragEvent) => { e.preventDefault(); setOver(false); add(e.dataTransfer.files); }}
        className={cx("rounded-xl border-2 border-dashed px-4 py-7 text-center transition-colors", over ? "border-accent bg-accentsoft" : "border-line bg-surface2/50")}>
        <UploadCloud className="size-7 mx-auto text-muted" />
        <p className="mt-2 text-sm"><button className="text-accent font-medium hover:underline cursor-pointer" onClick={() => input.current?.click()}>Choose files</button> or drop them here</p>
        <p className="text-xs text-muted mt-1">PDF, Word, PowerPoint, Markdown, text, HTML, CSV, Excel · up to {me.upload_max_mb} MB each</p>
        <input ref={input} type="file" multiple hidden onChange={(e) => { if (e.target.files) add(e.target.files); e.target.value = ""; }} />
      </div>
      <AnimatePresence initial={false}>
        {(pending.length ? pending : files.map((f): Pending => ({ name: f.name, pct: 0 }))).map((p, i) => (
          <motion.div key={p.name + i} layout initial={{ opacity: 0, height: 0 }} animate={{ opacity: 1, height: "auto" }} exit={{ opacity: 0, height: 0 }} transition={ease} className="overflow-hidden">
            <div className="mt-2 rounded-lg border border-line px-3 py-2 text-sm">
              <div className="flex justify-between gap-3 items-center"><span className="truncate">{p.name}</span>
                {pending.length === 0 ? <button onClick={() => setFiles((f) => f.filter((_, j) => j !== i))} className="text-muted hover:text-fg cursor-pointer" aria-label={`Remove ${p.name}`}><X className="size-3.5" /></button>
                  : <span className={cx("text-xs", p.error ? "text-bad" : "text-muted")}>{p.error ?? (p.done ? "Uploaded" : `${p.pct}%`)}</span>}</div>
              {pending.length > 0 && !p.error && <div className="mt-1.5 h-1 rounded-full bg-surface2 overflow-hidden"><motion.div className="h-full bg-accent" animate={{ width: `${p.pct}%` }} transition={{ duration: 0.2 }} /></div>}
            </div>
          </motion.div>
        ))}
      </AnimatePresence>
      <div className="mt-5 flex justify-end gap-2"><Button onClick={onClose} disabled={busy}>Close</Button><Button variant="primary" onClick={start} disabled={busy || files.length === 0}>{busy ? <Spinner /> : `Upload ${files.length || ""} file${files.length === 1 ? "" : "s"}`.trim()}</Button></div>
    </Dialog>
  );
}

export function SourcesPage({ me, overview, reloadOverview, go }: { me: Me; overview: Overview | null; reloadOverview: () => void; go: (view: "pipeline", arg?: string) => void }) {
  const toast = useToast();
  const isAdmin = me.user.role === "admin";
  const [docs, setDocs] = useState<Doc[] | null>(null);
  const [tab, setTab] = useState<Tab>("all");
  const [space, setSpace] = useState<"all" | "company" | "personal">("all");
  const [q, setQ] = useState("");
  const [hits, setHits] = useState<SearchResult | null>(null);
  const [searching, setSearching] = useState(false);
  const [adding, setAdding] = useState<{ open: boolean; files: File[] }>({ open: false, files: [] });
  const [dragging, setDragging] = useState(false);
  const [del, setDel] = useState<Doc | null>(null);
  const [acl, setAcl] = useState<{ doc: Doc; groups: string[] } | null>(null);
  const drag = useRef(0);

  const load = useCallback(() => api<{ documents: Doc[] }>("/api/documents").then((r) => setDocs(r.documents)).catch(() => {}), []);
  useEffect(() => { void load(); }, [load]);
  usePoll(load, 1500, !!docs?.some((d) => d.status === "queued" || d.status === "indexing"));

  // search inside files: wait for a pause in typing, ignore answers to older questions
  useEffect(() => {
    const query = q.trim();
    if (query.length < 3) { setHits(null); setSearching(false); return; }
    setSearching(true);
    let stale = false;
    const t = setTimeout(() => {
      api<SearchResult>(`/api/search?${new URLSearchParams({ q: query, top_k: "6" })}`)
        .then((r) => !stale && setHits(r)).catch(() => !stale && setHits(null)).finally(() => !stale && setSearching(false));
    }, 350);
    return () => { stale = true; clearTimeout(t); };
  }, [q]);

  // drop files anywhere on the page
  useEffect(() => {
    const has = (e: globalThis.DragEvent) => Array.from(e.dataTransfer?.types ?? []).includes("Files");
    const enter = (e: globalThis.DragEvent) => { if (has(e)) { drag.current++; setDragging(true); } };
    const leave = (e: globalThis.DragEvent) => { if (has(e) && --drag.current <= 0) { drag.current = 0; setDragging(false); } };
    const over = (e: globalThis.DragEvent) => has(e) && e.preventDefault();
    const drop = (e: globalThis.DragEvent) => { if (!has(e)) return; e.preventDefault(); drag.current = 0; setDragging(false); setAdding({ open: true, files: Array.from(e.dataTransfer?.files ?? []) }); };
    window.addEventListener("dragenter", enter); window.addEventListener("dragleave", leave); window.addEventListener("dragover", over); window.addEventListener("drop", drop);
    return () => { window.removeEventListener("dragenter", enter); window.removeEventListener("dragleave", leave); window.removeEventListener("dragover", over); window.removeEventListener("drop", drop); };
  }, []);

  const shown = useMemo(() => (docs ?? []).filter((d) =>
    (tab === "all" || (tab === "documents" && d.kind === "document") || (tab === "tables" && d.kind === "table")) &&
    (space === "all" || d.space === space) && (!q.trim() || d.filename.toLowerCase().includes(q.trim().toLowerCase()))), [docs, tab, space, q]);
  const repos = (overview?.repos ?? []).filter((r) => !q.trim() || r.name.toLowerCase().includes(q.trim().toLowerCase()));
  const nameMatches = q.trim() ? shown.length : 0;
  const grouped = useMemo(() => {
    const m = new Map<string, NonNullable<SearchResult["results"]>>();
    for (const h of hits?.results ?? []) m.set(h.citation.source_path, [...(m.get(h.citation.source_path) ?? []), h]);
    return Array.from(m.entries());
  }, [hits]);

  async function remove() {
    if (!del) return;
    try { await api(`/api/documents/${del.id}`, { method: "DELETE" }); toast("ok", `Removed ${del.filename}`); setDel(null); void load(); reloadOverview(); }
    catch (e) { toast("bad", e instanceof Error ? e.message : "Could not remove"); }
  }
  async function saveAcl() {
    if (!acl) return;
    try { await api(`/api/documents/${acl.doc.id}`, { method: "PATCH", json: { groups: acl.groups.join(",") } }); toast("ok", "Access updated. Nothing was re-processed."); setAcl(null); void load(); }
    catch (e) { toast("bad", e instanceof Error ? e.message : "Could not update"); }
  }

  const nDocs = overview?.documents ?? 0, nTables = overview?.tables ?? 0, nRepos = overview?.repos.length ?? 0;
  const showFiles = tab !== "code";
  const showCode = (tab === "code" || tab === "all") && nRepos > 0;

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-4xl px-4 sm:px-8 py-8">
        <PageHeader title="Sources" subtitle="Everything the assistant can answer from, in one place: your documents, tables and code. Search by file name or by what is inside."
          actions={<Button variant="primary" onClick={() => setAdding({ open: true, files: [] })}><Plus className="size-4" /> Add files</Button>} />

        <div className="relative">
          <Search className="size-4 absolute left-3.5 top-3 text-muted pointer-events-none" />
          <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search file names and what’s inside them…" aria-label="Search sources" className="field w-full h-10 rounded-xl border border-line bg-surface pl-10 pr-10 text-sm" />
          {searching ? <Spinner className="absolute right-3.5 top-3 text-muted" /> : q && <button onClick={() => setQ("")} className="absolute right-3 top-2.5 text-muted hover:text-fg cursor-pointer" aria-label="Clear search"><X className="size-4" /></button>}
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
          <Segmented label="Type" value={tab} onChange={setTab} items={[{ id: "all", label: "All", count: nDocs + nTables + nRepos }, { id: "documents", label: "Documents", count: nDocs }, { id: "tables", label: "Tables", count: nTables }, ...(nRepos ? [{ id: "code" as const, label: "Code", count: nRepos }] : [])]} />
          {showFiles && <Segmented label="Space" value={space} onChange={setSpace} items={[{ id: "all", label: "Everyone’s" }, { id: "company", label: "Company" }, { id: "personal", label: "Mine" }]} />}
        </div>
        {!!overview?.problems && <motion.button initial={{ opacity: 0 }} animate={{ opacity: 1 }} onClick={() => go("pipeline")} className="mt-3 inline-flex items-center gap-2 text-[13px] text-warn bg-warnsoft rounded-lg px-3 py-1.5 cursor-pointer"><AlertTriangle className="size-3.5" />{overview.problems} file{overview.problems > 1 ? "s are" : " is"} not searchable. See why on the Pipeline page.</motion.button>}

        {q.trim().length >= 3 && (
          <motion.section initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={ease} className="mt-6" aria-label="Matches inside files">
            <h2 className="text-sm font-semibold mb-2.5 flex items-center gap-2">Inside files {searching && <Spinner className="size-3.5 text-muted" />}{hits && <span className="text-muted font-normal text-xs">{hits.results.length} passage{hits.results.length === 1 ? "" : "s"} · {hits.ms} ms</span>}</h2>
            {hits && hits.results.length === 0 && !searching && (
              <Card className="px-4 py-3.5 text-sm text-muted flex gap-3"><SearchX className="size-4 mt-0.5 shrink-0" /><div>No passage matches these words closely enough.{nameMatches > 0 && <> A file named like this <b className="text-fg">does exist</b> below. Search finds meaning inside files, so try different words, or ask in chat.</>}{overview && overview.problems > 0 && <> Files that are not searchable cannot match.</>}</div></Card>
            )}
            <div className="space-y-2.5">
              {grouped.map(([path, list]) => (
                <Card key={path} className="p-3.5">
                  <div className="flex items-center gap-2 text-sm font-medium"><FileText className="size-3.5 text-muted" /><span className="truncate">{path.split("/").pop()}</span><span className="text-xs text-muted font-normal truncate">{path.startsWith("company/") ? "Company" : "Mine"}</span></div>
                  {list.slice(0, 2).map((h) => (
                    <p key={h.chunk_id} className="text-[13px] leading-relaxed text-fg/90 mt-2 border-l-2 border-line pl-3 line-clamp-3">
                      {h.citation.section && <span className="text-muted">{h.citation.section.split(" > ").slice(-1)[0]} · </span>}{highlight(h.text.replace(/^#+\s.*\n+/, ""), q)}
                    </p>
                  ))}
                </Card>
              ))}
            </div>
          </motion.section>
        )}

        {showFiles && (
          <section className="mt-6" aria-label="Files">
            <h2 className="text-sm font-semibold mb-2.5 flex items-center gap-2">{q.trim() ? "File names" : "Files"} <span className="text-muted font-normal text-xs">{docs ? shown.length : ""}</span></h2>
            <Card className="overflow-hidden">
              {docs === null ? <div className="p-4 space-y-3">{[0, 1, 2].map((i) => <Skeleton key={i} className="h-12" />)}</div> : shown.length === 0 ? (
                <Empty icon={<FolderOpen className="size-5" />} title={q.trim() ? "No file has that name" : "No files here yet"} hint={q.trim() ? "The text above searches inside files too." : "Add a document or a table to start asking questions about it."} action={!q.trim() && <Button variant="primary" onClick={() => setAdding({ open: true, files: [] })}><Plus className="size-4" /> Add files</Button>} />
              ) : (
                <ul className="divide-y divide-line">
                  <AnimatePresence initial={false}>
                    {shown.map((d) => {
                      const st = STATUS[d.status];
                      return (
                        <motion.li key={d.id} layout="position" initial={{ opacity: 0, height: 0 }} animate={{ opacity: 1, height: "auto" }} exit={{ opacity: 0, height: 0 }} transition={spring} className="group overflow-hidden">
                          <div className="flex flex-wrap items-center gap-x-3.5 gap-y-1.5 px-4 py-3 hover:bg-surface2/60 transition-colors">
                            <div className="size-9 rounded-lg bg-surface2 text-muted grid place-items-center shrink-0">{d.kind === "table" ? <FileSpreadsheet className="size-4" /> : <FileText className="size-4" />}</div>
                            <div className="min-w-0 flex-1 basis-52">
                              <div className="text-sm font-medium truncate" title={d.filename}>{d.filename}</div>
                              <div className="text-xs text-muted flex flex-wrap items-center gap-x-1.5">
                                <span>{d.kind === "table" ? "Table" : "Document"}</span><span>·</span><span>{fmtBytes(d.size)}</span>{d.status === "ready" && <><span>·</span><span>{fmtNum(d.chunks)} {d.kind === "table" ? "summary " : ""}passage{d.chunks === 1 ? "" : "s"}</span></>}<span>·</span><span>{fmtAgo(d.updated)}</span>
                              </div>
                              {d.note && <div className={cx("text-xs mt-0.5", d.status === "failed" ? "text-bad" : "text-muted")}>{d.note}</div>}
                            </div>
                            {d.space === "company" ? (d.groups.length ? <Badge tone="accent"><Lock className="size-3" />{d.groups.join(", ")}</Badge> : <Badge><Globe className="size-3" />Company</Badge>) : <Badge><Lock className="size-3" />Only me</Badge>}
                            <span title={st.help}><Badge tone={st.tone}>{(d.status === "indexing" || d.status === "queued") && <Spinner className="size-3" />}{st.label}</Badge></span>
                            <div className="flex items-center gap-0.5 sm:opacity-0 sm:group-hover:opacity-100 focus-within:opacity-100 transition-opacity">
                              <Button size="icon" variant="ghost" onClick={() => go("pipeline", d.id)} aria-label={`Pipeline for ${d.filename}`} title="See its pipeline"><Workflow className="size-4" /></Button>
                              <a href={`/api/documents/${d.id}/file`} className="inline-flex size-8 items-center justify-center rounded-lg text-muted hover:bg-surface2 hover:text-fg transition-colors" aria-label={`Download ${d.filename}`} title="Download"><Download className="size-4" /></a>
                              {isAdmin && d.space === "company" && <Button size="icon" variant="ghost" onClick={() => setAcl({ doc: d, groups: d.groups })} aria-label={`Change access for ${d.filename}`} title="Who can see it"><ShieldCheck className="size-4" /></Button>}
                              {(d.space === "personal" || isAdmin) && <Button size="icon" variant="ghost" onClick={() => setDel(d)} aria-label={`Delete ${d.filename}`} title="Delete"><Trash2 className="size-4" /></Button>}
                            </div>
                          </div>
                        </motion.li>
                      );
                    })}
                  </AnimatePresence>
                </ul>
              )}
            </Card>
          </section>
        )}

        {showCode && (
          <section className="mt-8" aria-label="Code repositories">
            <h2 className="text-sm font-semibold mb-1 flex items-center gap-2"><FolderGit2 className="size-4 text-muted" /> Code repositories</h2>
            <p className="text-xs text-muted mb-3">Code is never copied or embedded. The assistant reads it live, so answers always match the files as they are right now.</p>
            <div className="grid sm:grid-cols-2 gap-3">
              {repos.map((r) => (
                <motion.div key={r.name} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={ease}><Card className="p-4">
                  <div className="flex items-center gap-2.5"><div className="size-9 rounded-lg bg-surface2 text-muted grid place-items-center"><Code2 className="size-4" /></div><div className="min-w-0"><div className="font-medium text-sm truncate">{r.name}</div><div className="text-xs text-muted tabular">{fmtNum(r.files)}{r.truncated ? "+" : ""} files</div></div></div>
                  <div className="mt-3 flex h-1.5 rounded-full overflow-hidden bg-surface2" aria-hidden>{r.languages.map((l, i) => <div key={l.name} style={{ width: `${(l.files / Math.max(1, r.files)) * 100}%`, opacity: 1 - i * 0.14 }} className="bg-accent" />)}</div>
                  <div className="mt-2 flex flex-wrap gap-x-3 gap-y-0.5 text-[11.5px] text-muted">{r.languages.slice(0, 4).map((l) => <span key={l.name}>{l.name} <span className="tabular">{fmtNum(l.files)}</span></span>)}</div>
                </Card></motion.div>
              ))}
            </div>
          </section>
        )}
        {tab === "code" && nRepos === 0 && <Card className="mt-6"><Empty icon={<Code2 className="size-5" />} title="No code repositories" hint="Set CODE_ROOTS to the folders that hold your repositories." /></Card>}
      </div>

      <AnimatePresence>{dragging && <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="fixed inset-0 z-40 grid place-items-center bg-accent/10 backdrop-blur-[2px] pointer-events-none"><div className="rounded-2xl border-2 border-dashed border-accent bg-surface px-10 py-8 text-center"><UploadCloud className="size-8 mx-auto text-accent" /><p className="mt-2 font-medium">Drop to add files</p></div></motion.div>}</AnimatePresence>
      <AddFiles open={adding.open} initial={adding.files} onClose={() => setAdding({ open: false, files: [] })} me={me} onDone={() => { void load(); reloadOverview(); }} />
      <Dialog open={!!del} onClose={() => setDel(null)} title="Remove this file?">
        <p className="text-sm text-muted">“{del?.filename}” is deleted and its passages are removed from search. This cannot be undone.</p>
        <div className="mt-5 flex justify-end gap-2"><Button onClick={() => setDel(null)}>Cancel</Button><Button variant="primary" className="!bg-bad" onClick={remove}>Remove</Button></div>
      </Dialog>
      <Dialog open={!!acl} onClose={() => setAcl(null)} title={`Who can see ${acl?.doc.filename ?? ""}`}>
        {acl && <GroupPicker all={me.groups} value={acl.groups} onChange={(g) => setAcl({ ...acl, groups: g })} />}
        <p className="text-xs text-muted mt-3">Takes effect immediately. The file is not parsed or embedded again.</p>
        <div className="mt-5 flex justify-end gap-2"><Button onClick={() => setAcl(null)}>Cancel</Button><Button variant="primary" onClick={saveAcl}>Save</Button></div>
      </Dialog>
    </div>
  );
}
