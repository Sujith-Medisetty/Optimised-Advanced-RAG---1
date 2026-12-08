import { AlertTriangle, Code2, Download, FileSpreadsheet, FileText, FolderGit2, FolderOpen, Globe, Lock, Plus, RefreshCw, Replace, Search, SearchX, Trash2, UploadCloud, Users, Workflow, X } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useCallback, useEffect, useMemo, useRef, useState, type DragEvent } from "react";
import { ApiError, api, replaceFile, uploadFile } from "../api";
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

function highlight(text: string, q: string) {
  const words = Array.from(new Set(q.toLowerCase().split(/\W+/).filter((w) => w.length >= 3)));
  if (!words.length) return text;
  const re = new RegExp(`(${words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")})`, "gi");
  return text.split(re).map((part, i) => (i % 2 ? <mark key={i} className="bg-accentsoft text-fg rounded px-0.5">{part}</mark> : part));
}

/** Files with the same name already in the target space (names are not identities, so these are only a heads-up). */
function sameName(docs: Doc[], name: string, space: "company" | "personal") {
  return docs.filter((d) => d.space === space && d.filename.toLowerCase() === name.toLowerCase());
}

function ReplaceDialog({ doc, onClose, onDone }: { doc: Doc | null; onClose: () => void; onDone: () => void }) {
  const toast = useToast();
  const [file, setFile] = useState<File | null>(null);
  const [pct, setPct] = useState<number | null>(null);
  const [error, setError] = useState("");
  const input = useRef<HTMLInputElement>(null);
  const ext = doc ? doc.filename.slice(doc.filename.lastIndexOf(".")).toLowerCase() : "";
  useEffect(() => { if (doc) { setFile(null); setPct(null); setError(""); } }, [doc]);
  async function go() {
    if (!doc || !file) return;
    setPct(0); setError("");
    try {
      await replaceFile(doc.id, file, setPct);
      toast("ok", `${doc.filename} is being updated. Only the changed passages are re-processed.`);
      onDone(); onClose();
    } catch (e) { setPct(null); setError(e instanceof ApiError ? e.message : "Could not replace the file"); }
  }
  return (
    <Dialog open={!!doc} onClose={() => pct === null && onClose()} title={`Replace ${doc?.filename ?? ""}`}>
      <p className="text-sm text-muted leading-relaxed">The new file takes this file’s place and keeps its name. Passages that did not change are reused, so only what changed is processed again.</p>
      <div className="mt-4 rounded-xl border border-dashed border-linestrong bg-surface2/50 px-4 py-5 text-center">
        {file ? <p className="text-sm font-medium truncate">{file.name} <span className="text-muted font-normal">· {fmtBytes(file.size)}</span></p> : <p className="text-sm text-muted">No file chosen yet</p>}
        <Button className="mt-3" onClick={() => input.current?.click()} disabled={pct !== null}>{file ? "Choose a different file" : `Choose a ${ext} file`}</Button>
        <input ref={input} type="file" accept={ext} hidden onChange={(e) => { setFile(e.target.files?.[0] ?? null); setError(""); e.target.value = ""; }} />
      </div>
      {pct !== null && <div className="mt-3 h-1 rounded-full bg-surface2 overflow-hidden"><motion.div className="h-full bg-accent" animate={{ width: `${pct}%` }} transition={{ duration: 0.2 }} /></div>}
      {error && <p role="alert" className="mt-3 text-sm text-bad">{error}</p>}
      <div className="mt-5 flex justify-end gap-2"><Button onClick={onClose} disabled={pct !== null}>Cancel</Button><Button variant="primary" onClick={go} disabled={!file || pct !== null}>{pct !== null ? <Spinner /> : "Replace file"}</Button></div>
    </Dialog>
  );
}

function AddFiles({ open, onClose, me, initial, existing, onDone }: { open: boolean; onClose: () => void; me: Me; initial: File[]; existing: Doc[]; onDone: () => void }) {
  const toast = useToast();
  const isAdmin = me.user.role === "admin";
  const [space, setSpace] = useState<"company" | "personal">("personal");
  const [files, setFiles] = useState<File[]>([]);
  const [pending, setPending] = useState<Pending[]>([]);
  const [over, setOver] = useState(false);
  const [busy, setBusy] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => { if (open) { setFiles(initial); setPending([]); setBusy(false); setSpace(isAdmin ? "company" : "personal"); } }, [open]); // eslint-disable-line react-hooks/exhaustive-deps
  const add = (list: FileList | File[]) => {
    const picked = Array.from(list);  // copy now: the input is cleared right after, which empties a live FileList
    setFiles((f) => [...f, ...picked]);
  };

  async function start() {
    setBusy(true);
    setPending(files.map((f) => ({ name: f.name, pct: 0 })));
    let failed = 0;
    await Promise.all(files.map(async (f, i) => {
      try {
        await uploadFile(f, space, (pct) => setPending((p) => p.map((x, j) => (j === i ? { ...x, pct } : x))));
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
          <Segmented label="Where" value={space} onChange={setSpace} items={[{ id: "company", label: <><Users className="size-3.5" />Everyone</> }, { id: "personal", label: <><Lock className="size-3.5" />Only me</> }]} />
          <p className="text-xs text-muted mt-2">{space === "company" ? "Everyone who signs in can read and search these." : "Private: nobody else can see or search these."}</p>
        </div>
      )}
      {!isAdmin && <p className="text-xs text-muted mb-3 flex items-center gap-1.5"><Lock className="size-3.5" /> These files are private to you.</p>}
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
              {pending.length === 0 && sameName(existing, p.name, space).length > 0 && (
                <p className="mt-1 text-xs text-warn">You already have a file with this name. This one is added as a separate file. To change the existing one, use Replace on it instead.</p>
              )}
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
  const [repl, setRepl] = useState<Doc | null>(null);
  const drag = useRef(0);

  const load = useCallback(() => api<{ documents: Doc[] }>("/api/documents").then((r) => setDocs(r.documents)).catch(() => {}), []);
  useEffect(() => { void load(); }, [load]);
  usePoll(load, 1500, !!docs?.some((d) => d.status === "queued" || d.status === "indexing"));
  const failedCount = (docs ?? []).filter((d) => d.status === "failed" && (d.space === "personal" || isAdmin)).length;
  async function retry(d: Doc) {
    try { await api(`/api/documents/${d.id}/retry`, { method: "POST" }); toast("ok", `Trying ${d.filename} again`); void load(); }
    catch (e) { toast("bad", e instanceof Error ? e.message : "Could not retry"); }
  }
  async function reread(d: Doc) {
    try { await api(`/api/documents/${d.id}/reread`, { method: "POST" }); toast("ok", `Reading ${d.filename} again. It stays searchable meanwhile.`); void load(); }
    catch (e) { toast("bad", e instanceof Error ? e.message : "Could not read it again"); }
  }
  const staleCount = (docs ?? []).filter((d) => d.stale && (d.space === "personal" || isAdmin) && (d.status === "ready" || d.status === "skipped")).length;
  async function rereadStale() {
    try { const r = await api<{ started: number }>("/api/documents/reread-stale", { method: "POST" }); toast("ok", `Reading ${r.started} file${r.started === 1 ? "" : "s"} again. They stay searchable meanwhile.`); void load(); }
    catch (e) { toast("bad", e instanceof Error ? e.message : "Could not read them again"); }
  }
  async function retryAll() {
    try { const r = await api<{ started: number }>("/api/documents/retry-failed", { method: "POST" }); toast("ok", `Trying ${r.started} file${r.started === 1 ? "" : "s"} again`); void load(); }
    catch (e) { toast("bad", e instanceof Error ? e.message : "Could not retry"); }
  }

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
  const dupes = useMemo(() => {
    const n = new Map<string, number>();
    for (const d of docs ?? []) n.set(`${d.space}|${d.filename.toLowerCase()}`, (n.get(`${d.space}|${d.filename.toLowerCase()}`) ?? 0) + 1);
    return n;
  }, [docs]);

  const nDocs = overview?.documents ?? 0, nTables = overview?.tables ?? 0, nRepos = overview?.repos.length ?? 0;
  const showFiles = tab !== "code";
  const showCode = (tab === "code" || tab === "all") && nRepos > 0;

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-4xl px-4 sm:px-8 py-8">
        <PageHeader title="Sources" subtitle="Documents, tables and code the assistant answers from."
          actions={<div className="flex gap-2">{failedCount > 0 && <Button onClick={() => void retryAll()}><RefreshCw className="size-4" /> Retry {failedCount} failed</Button>}<Button variant="primary" onClick={() => setAdding({ open: true, files: [] })}><Plus className="size-4" /> Add files</Button></div>} />

        <div className="relative">
          <Search className="size-4 absolute left-3.5 top-3 text-muted pointer-events-none" />
          <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search file names and what’s inside them…" aria-label="Search sources" className="field w-full h-10 rounded-xl border border-line bg-surface pl-10 pr-10 text-sm" />
          {searching ? <Spinner className="absolute right-3.5 top-3 text-muted" /> : q && <button onClick={() => setQ("")} className="absolute right-3 top-2.5 text-muted hover:text-fg cursor-pointer" aria-label="Clear search"><X className="size-4" /></button>}
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
          <Segmented label="Type" value={tab} onChange={setTab} items={[{ id: "all", label: "All", count: nDocs + nTables + nRepos }, { id: "documents", label: "Documents", count: nDocs }, { id: "tables", label: "Tables", count: nTables }, ...(nRepos ? [{ id: "code" as const, label: "Code", count: nRepos }] : [])]} />
          {showFiles && <Segmented label="Space" value={space} onChange={setSpace} items={[{ id: "all", label: "All" }, { id: "company", label: "Everyone" }, { id: "personal", label: "Mine" }]} />}
        </div>
        {!!overview?.problems && <motion.button initial={{ opacity: 0 }} animate={{ opacity: 1 }} onClick={() => go("pipeline")} className="mt-3 mr-2 inline-flex items-center gap-2 text-[13px] text-warn bg-warnsoft rounded-lg px-3 py-1.5 cursor-pointer"><AlertTriangle className="size-3.5" />{overview.problems} file{overview.problems > 1 ? "s are" : " is"} not searchable. See why on the Pipeline page.</motion.button>}

        {staleCount > 0 && <motion.button initial={{ opacity: 0 }} animate={{ opacity: 1 }} onClick={() => void rereadStale()} className="mt-3 inline-flex items-center gap-2 text-[13px] text-accent bg-accentsoft rounded-lg px-3 py-1.5 cursor-pointer" title="Applies the latest fixes, such as page numbers. Uses the saved text and pays only for passages that changed."><RefreshCw className="size-3.5" />{staleCount} file{staleCount > 1 ? "s were" : " was"} read by an older version. Read again</motion.button>}

        {q.trim().length >= 3 && (
          <motion.section initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={ease} className="mt-6" aria-label="Matches inside files">
            <h2 className="text-sm font-semibold mb-2.5 flex items-center gap-2">Inside files {searching && <Spinner className="size-3.5 text-muted" />}{hits && <span className="text-muted font-normal text-xs">{hits.results.length} passage{hits.results.length === 1 ? "" : "s"} · {hits.ms} ms</span>}</h2>
            {hits && hits.results.length === 0 && !searching && (
              <Card className="px-4 py-3.5 text-sm text-muted flex gap-3"><SearchX className="size-4 mt-0.5 shrink-0" /><div>No passage matches these words closely enough.{nameMatches > 0 && <> A file named like this <b className="text-fg">does exist</b> below. Search finds meaning inside files, so try different words, or ask in chat.</>}{overview && overview.problems > 0 && <> Files that are not searchable cannot match.</>}</div></Card>
            )}
            <div className="space-y-2.5">
              {grouped.map(([path, list]) => (
                <Card key={path} className="p-3.5">
                  <div className="flex items-center gap-2 text-sm font-medium"><FileText className="size-3.5 text-muted" /><span className="truncate">{path.split("/").pop()}</span><span className="text-xs text-muted font-normal truncate">{path.startsWith("company/") ? "Everyone" : "Mine"}</span></div>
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
                                <span>{d.kind === "table" ? "Table" : "Document"}</span><span>·</span><span>{fmtBytes(d.size)}</span>{d.status === "ready" && <><span>·</span><span>{fmtNum(d.chunks)} {d.kind === "table" ? "summary " : ""}passage{d.chunks === 1 ? "" : "s"}</span></>}<span>·</span><span>{fmtAgo(d.updated)}</span>{(dupes.get(`${d.space}|${d.filename.toLowerCase()}`) ?? 0) > 1 && <><span>·</span><span className="text-warn" title="Another file has this name. They are separate files: tell them apart by this id.">same name · #{d.id.slice(2, 6)}</span></>}
                              </div>
                              {d.note && <div className={cx("text-xs mt-0.5", d.status === "failed" ? "text-bad" : "text-muted")}>{d.note}</div>}
                            </div>
                            {d.space === "company" ? <Badge><Globe className="size-3" />Everyone</Badge> : <Badge><Lock className="size-3" />Only me</Badge>}
                            <span title={st.help}><Badge tone={st.tone}>{(d.status === "indexing" || d.status === "queued") && <Spinner className="size-3" />}{st.label}</Badge></span>
                            <div className={cx("flex items-center gap-0.5 focus-within:opacity-100 transition-opacity", d.status !== "failed" && "sm:opacity-0 sm:group-hover:opacity-100")}>
                              <Button size="icon" variant="ghost" onClick={() => go("pipeline", d.id)} aria-label={`Pipeline for ${d.filename}`} title="See its pipeline"><Workflow className="size-4" /></Button>
                              <a href={`/api/documents/${d.id}/file`} className="inline-flex size-8 items-center justify-center rounded-lg text-muted hover:bg-surface2 hover:text-fg transition-colors" aria-label={`Download ${d.filename}`} title="Download"><Download className="size-4" /></a>
                              {(d.space === "personal" || isAdmin) && (d.status === "ready" || d.status === "skipped") && <Button size="icon" variant="ghost" onClick={() => void reread(d)} aria-label={`Re-read ${d.filename}`} title="Re-read: process this file again with the latest pipeline. It stays searchable meanwhile."><RefreshCw className="size-4" /></Button>}
                              {(d.space === "personal" || isAdmin) && d.status === "failed" && <Button size="icon" variant="primary" onClick={() => void retry(d)} aria-label={`Try ${d.filename} again`} title="Try again: process this file again (nothing is uploaded again)"><RefreshCw className="size-4" /></Button>}
                              {(d.space === "personal" || isAdmin) && d.status !== "queued" && d.status !== "indexing" && <Button size="icon" variant="ghost" onClick={() => setRepl(d)} aria-label={`Replace ${d.filename}`} title="Replace with a new version"><Replace className="size-4" /></Button>}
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
                  <div className="mt-2 flex flex-wrap gap-x-3 gap-y-0.5 text-xs text-muted">{r.languages.slice(0, 4).map((l) => <span key={l.name}>{l.name} <span className="tabular">{fmtNum(l.files)}</span></span>)}</div>
                </Card></motion.div>
              ))}
            </div>
          </section>
        )}
        {tab === "code" && nRepos === 0 && <Card className="mt-6"><Empty icon={<Code2 className="size-5" />} title="No code repositories" hint="Set CODE_ROOTS to the folders that hold your repositories." /></Card>}
      </div>

      <AnimatePresence>{dragging && <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="fixed inset-0 z-40 grid place-items-center bg-accent/10 backdrop-blur-[2px] pointer-events-none"><div className="rounded-2xl border-2 border-dashed border-accent bg-surface px-10 py-8 text-center"><UploadCloud className="size-8 mx-auto text-accent" /><p className="mt-2 font-medium">Drop to add files</p></div></motion.div>}</AnimatePresence>
      <AddFiles open={adding.open} initial={adding.files} existing={docs ?? []} onClose={() => setAdding({ open: false, files: [] })} me={me} onDone={() => { void load(); reloadOverview(); }} />
      <Dialog open={!!del} onClose={() => setDel(null)} title="Remove this file?">
        <p className="text-sm text-muted">“{del?.filename}” is deleted and its passages are removed from search. This cannot be undone.</p>
        <div className="mt-5 flex justify-end gap-2"><Button onClick={() => setDel(null)}>Cancel</Button><Button variant="primary" className="!bg-bad" onClick={remove}>Remove</Button></div>
      </Dialog>
      <ReplaceDialog doc={repl} onClose={() => setRepl(null)} onDone={() => { void load(); reloadOverview(); }} />
    </div>
  );
}
