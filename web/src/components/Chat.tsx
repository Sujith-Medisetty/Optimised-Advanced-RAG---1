import { ArrowUp, FileText, KeyRound, Paperclip, Plus, Square, Table2, Trash2, X } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useCallback, useEffect, useRef, useState, type KeyboardEvent } from "react";
import { api, streamChat, followChat, uploadFile, type ChatEvent, errText } from "../api";
import type { ChatMsg, FailedFile, Me, Overview } from "../types";
import { Badge, Button, cx, ease, fmtBytes, fmtCost, fmtNum, replacing, spring, tokenLine, useToast } from "../ui";
import { Message } from "./Message";
import { Sources } from "./Sources";

let seq = 0;
const uid = () => `m${Date.now()}-${seq++}`;

/** Tokens used so far in this chat, and how full the conversation is against the context limit (older messages are summarised past 100%). */
function SessionMeter({ msgs, budget }: { msgs: ChatMsg[]; budget: number }) {
  const sum = (f: (u: NonNullable<ChatMsg["usage"]>) => number) => msgs.reduce((n, m) => n + (m.usage ? f(m.usage) : 0), 0);
  const tin = sum((u) => (u.input_tokens ?? 0) + (u.cache_write_tokens ?? 0)), cached = sum((u) => u.cache_read_tokens ?? 0), tout = sum((u) => u.output_tokens ?? 0);
  const cost = msgs.reduce((n, m) => n + (m.usage?.cost_usd ?? 0), 0);
  const history = Math.round(msgs.reduce((n, m) => n + (m.text?.length ?? 0), 0) / 4);
  const pct = budget > 0 ? Math.min(100, Math.round((history / budget) * 100)) : 0;
  if (msgs.length === 0) return null;
  const tip = `Used in this chat: ${fmtNum(tin)} tokens in, ${fmtNum(cached)} re-read from cache, ${fmtNum(tout)} out${cost ? ` (about ${fmtCost(cost) ?? ""})` : ""}. The conversation fills about ${pct}% of the ${fmtNum(budget)}-token context you set. Past 100%, older messages are summarised so the assistant keeps going.`;
  return (
    <div className="hidden sm:flex items-center gap-2.5 mr-2 text-xs text-muted tabular cursor-default" title={tip} aria-label={tip}>
      <span>{tokenLine({ input: tin, cached, output: tout })}</span>
      <span className="flex items-center gap-1.5">Context {pct}%<span className="inline-block h-1.5 w-16 rounded-full bg-surface2 overflow-hidden"><span className={cx("block h-full rounded-full", pct >= 90 ? "bg-bad" : pct >= 70 ? "bg-warn" : "bg-accent")} style={{ width: `${pct}%` }} /></span></span>
    </div>
  );
}

export function Chat({ me, overview, convId, title, onConv, onConvsChanged, onNaming, onTitle, onNew, onDelete, go }: { me: Me; overview: Overview | null; convId: string | null; title: string | null; onConv: (id: string | null) => void; onConvsChanged: () => void; onNaming: (id: string) => void; onTitle: (id: string, title: string | null) => void; onNew: () => void; onDelete: () => void; go: (view: "sources" | "settings") => void }) {
  const toast = useToast();
  const [msgs, setMsgs] = useState<ChatMsg[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [panel, setPanel] = useState<{ id: string; active: number | null } | null>(null);  // sources read live from the message
  const abort = useRef<AbortController | null>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const stick = useRef(true);
  const skipLoad = useRef<string | null>(null);
  const area = useRef<HTMLTextAreaElement>(null);
  const picker = useRef<HTMLInputElement>(null);
  const [files, setFiles] = useState<File[]>([]);
  const [over, setOver] = useState(false);

  const addFiles = (list: FileList | File[]) => {
    const ok: File[] = [];
    for (const f of Array.from(list)) {
      if (f.size > me.upload_max_mb * 1024 * 1024) toast("bad", `${f.name} is larger than ${me.upload_max_mb} MB`);
      else ok.push(f);
    }
    setFiles((cur) => {
      if (cur.length + ok.length > 5) toast("bad", "Attach up to 5 files per message");
      return [...cur, ...ok].slice(0, 5);
    });
  };

  const [shown, setShown] = useState(0);  // bumped each time a chat's saved messages are loaded
  useEffect(() => {
    setPanel(null);
    // a new chat opened from the sidebar while an answer was streaming: stop watching it, or Send stays replaced by Stop
    if (!convId) { abort.current?.abort(); setBusy(false); setMsgs([]); return; }
    if (skipLoad.current === convId) { skipLoad.current = null; return; }
    abort.current?.abort();  // another chat was opened: stop watching the old one (its answer keeps being written)
    setBusy(false);
    let current = true;  // a slower reply for a chat left since must not replace the one now open
    api<{ messages: (Omit<ChatMsg, "id"> & { id: number })[]; running: boolean }>(`/api/conversations/${convId}`)
      .then((r) => {
        if (!current) return;
        let loaded: ChatMsg[] = r.messages.map((m) => ({ ...m, id: String(m.id) }));
        stick.current = true;
        setShown((n) => n + 1);  // another chat's messages: ease them in instead of swapping in place
        if (!r.running) { setMsgs(loaded); return; }
        // an answer is still being written (the page was refreshed, or the chat was opened elsewhere): show the
        // question it belongs to, then join the answer from its start and follow it live
        const lastAsked = loaded.map((m) => m.role).lastIndexOf("user");
        loaded = loaded.slice(0, lastAsked + 1);
        const aid = uid();
        setMsgs([...loaded, { id: aid, role: "assistant", text: "", tools: [], streaming: true }]);
        setBusy(true);
        const ctl = new AbortController();
        abort.current = ctl;
        followChat(convId, eventHandler(aid), ctl.signal)
          .catch((err) => {
            if ((err as Error).name === "AbortError") patch(aid, (m) => ({ ...m, streaming: false, text: m.text || "Stopped.", error: undefined }));
            else patch(aid, (m) => ({ ...m, streaming: false, error: errText(err, "Lost the connection") }));
          })
          .finally(() => { if (abort.current === ctl) { abort.current = null; setBusy(false); onConvsChanged(); } });
      })
      .catch((e) => { if (current) { setMsgs([]); toast("bad", `This chat could not be opened: ${e.message}`); } });  // never the last chat's messages under this one's name
    return () => { current = false; };
  }, [convId]);

  // follow the answer while it streams (instant, so it never fights the text), glide when a new message starts
  const last = msgs[msgs.length - 1];
  useEffect(() => {
    const el = scroller.current;
    if (el && stick.current) el.scrollTo({ top: el.scrollHeight, behavior: last?.streaming && last.text ? "auto" : "smooth" });
  }, [msgs.length, last?.text, last?.tools?.length]);
  useEffect(() => { const el = area.current; if (el) { el.style.height = "auto"; el.style.height = Math.min(el.scrollHeight, 200) + "px"; } }, [input]);
  useEffect(() => () => abort.current?.abort(), []);

  const patch = useCallback((id: string, fn: (m: ChatMsg) => ChatMsg) => setMsgs((all) => all.map((m) => (m.id === id ? fn(m) : m))), []);

  // thumbs up or down on a saved answer (null takes it back); stable, like retryFile below
  const chatRef = useRef(convId);
  chatRef.current = convId;
  const rate = useCallback(async (msgId: string, savedId: number, good: boolean | null) => {
    const cid = chatRef.current;
    if (!cid) return;
    try {
      await api(`/api/conversations/${cid}/messages/${savedId}/rating`, { method: "POST", json: { good } });
      patch(msgId, (m) => ({ ...m, rating: good === null ? null : good ? "good" : "bad" }));
    } catch (err) { toast("bad", errText(err, "Could not save the rating")); }
  }, [patch, toast]);

  // stable (patch and toast never change), so every message's memo holds while the person types
  const retryFile = useCallback(async (msgId: string, f: FailedFile) => {
    const fileId = f.id;
    try {
      await api(`/api/documents/${fileId}/retry`, { method: "POST" });
      patch(msgId, (m) => ({ ...m, failedFiles: m.failedFiles?.map((f) => (f.id === fileId ? { ...f, retried: true } : f)) }));
      toast("ok", "Trying again. Follow it on the Sources page, then ask your question again.");
    } catch (err) { toast("bad", errText(err, "Could not retry")); }
  }, [patch, toast]);

  const eventHandler = (aid: string) => (e: ChatEvent) => {
      switch (e.type) {
        case "conversation": if (!convId) { skipLoad.current = e.id; onConv(e.id); onConvsChanged(); } break;
        case "attachments": { const waiting = e.files.filter((f) => f.status === "queued" || f.status === "indexing"); patch(aid, (m) => ({ ...m, note: waiting.length ? `Reading ${waiting.map((f) => f.filename).join(", ")}…` : undefined })); break; }
        case "processing": patch(aid, (m) => ({ ...m, pending: e.files, note: e.waiting && e.files.length ? `Waiting for ${e.files.map((f) => f.filename).join(", ")} to finish being read…` : m.note })); break;
        case "failed_files": patch(aid, (m) => ({ ...m, failedFiles: e.files })); break;
        case "model_call": { const { type: _t, ...rest } = e; patch(aid, (m) => ({ ...m, text: e.action === "tools" ? "" : m.text, timeline: [...(m.timeline ?? []), { kind: "model", ...rest }] })); break; }
        case "compacted": toast("ok", "Older messages were summarised to keep this chat fast."); break;
        case "tool": patch(aid, (m) => ({ ...m, tools: [...(m.tools ?? []), { id: e.id, name: e.name, input: e.input }], timeline: [...(m.timeline ?? []), { kind: "tool", id: e.id, name: e.name }] })); break;
        case "tool_result": patch(aid, (m) => ({ ...m,
          tools: (m.tools ?? []).map((s) => (s.id === e.id ? { ...s, ok: e.ok, ms: e.ms, summary: e.summary, trace: e.trace } : s)),
          timeline: (m.timeline ?? []).map((t) => (t.kind === "tool" && t.id === e.id ? { ...t, ok: e.ok, ms: e.ms } : t)) })); break;
        case "delta": patch(aid, (m) => ({ ...m, text: m.text + e.text })); break;
        case "final": patch(aid, (m) => ({ ...m, text: e.text, sources: e.sources, usage: e.usage, mode: e.mode, streaming: false })); break;
        case "memory_suggestion": patch(aid, (m) => ({ ...m, suggested_notes: [...(m.suggested_notes ?? []), { text: e.text, saved: false }] })); break;
        case "memory_saved": patch(aid, (m) => ({ ...m, saved_notes: [...(m.saved_notes ?? []), e.text + replacing(e.replaced)] })); break;
        // arrives after the answer, when a message's note is no longer drawn: shown as a toast
        case "memory_refused": toast("bad", `Not saved as a note: ${e.why}`); break;
        case "error": patch(aid, (m) => ({ ...m, error: e.message, streaming: false })); break;
        case "naming": onNaming(e.id); break;
        case "title": onTitle(e.id, e.title); break;
        case "saved": patch(aid, (m) => ({ ...m, saved_id: e.id })); break;
        case "done": patch(aid, (m) => ({ ...m, streaming: false })); break;
      }
    };

  async function send(text: string) {
    const question = text.trim();
    if (!question || busy) return;
    const aid = uid(), uidMsg = uid();
    const picked = files;
    setFiles([]);
    setInput("");
    setBusy(true);
    stick.current = true;
    setMsgs((all) => [...all, { id: uidMsg, role: "user", text: question, attachments: picked.map((f) => ({ id: "", filename: f.name })) }, { id: aid, role: "assistant", text: "", tools: [], streaming: true }]);
    const ctl = new AbortController();
    abort.current = ctl;
    const onEvent = eventHandler(aid);
    try {
      let ids: string[] = [];
      if (picked.length) {  // attached files are added to the person's own files first, then the question is asked
        patch(aid, (m) => ({ ...m, note: `Uploading ${picked.length > 1 ? `${picked.length} files` : picked[0].name}…` }));
        const got = await Promise.allSettled(picked.map((f) => uploadFile(f, "personal", () => {})));
        const docs = got.flatMap((g) => (g.status === "fulfilled" ? [g.value] : []));
        const failed = got.findIndex((g) => g.status === "rejected");
        if (failed >= 0) {  // nothing is asked: the question and its files come back, so trying again makes no copies
          await Promise.allSettled(docs.map((d) => api(`/api/documents/${d.id}`, { method: "DELETE" })));
          setMsgs((all) => all.filter((m) => m.id !== uidMsg && m.id !== aid));
          setInput(question);
          setFiles(picked);
          const why = (got[failed] as PromiseRejectedResult).reason;
          toast("bad", `${picked[failed].name} could not be uploaded${why instanceof Error ? `: ${why.message}` : ""}. Nothing was asked.`);
          return;
        }
        ids = docs.map((d) => d.id);
        setMsgs((all) => all.map((m) => (m.id === uidMsg ? { ...m, attachments: docs.map((d) => ({ id: d.id, filename: d.filename })) } : m)));
      }
      await streamChat({ message: question, conversation_id: convId, attachments: ids }, onEvent, ctl.signal);
    } catch (err) {
      if ((err as Error).name === "AbortError") patch(aid, (m) => ({ ...m, streaming: false, text: m.text || "Stopped.", error: undefined }));
      else patch(aid, (m) => ({ ...m, streaming: false, error: errText(err, "Something went wrong") }));
    } finally {
      setBusy(false);
      abort.current = null;
      onConvsChanged();
    }
  }

  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); void send(input); }
  };
  const stop = () => { if (convId) void api(`/api/conversations/${convId}/stop`, { method: "POST" }).catch(() => {}); abort.current?.abort(); };
  const cite = useCallback((m: ChatMsg, n: number) => setPanel({ id: m.id, active: n }), []);
  const panelSources = panel ? (msgs.find((m) => m.id === panel.id)?.sources ?? []) : [];  // fills in as the answer streams
  const empty = msgs.length === 0;

  return (
    <div className="flex h-full min-h-0">
      <section className="flex-1 min-w-0 flex flex-col">
        <AnimatePresence initial={false}>
          {!empty && (
            <motion.div initial={{ height: 0, opacity: 0 }} animate={{ height: 48, opacity: 1 }} exit={{ height: 0, opacity: 0 }} transition={ease} className="shrink-0 overflow-hidden border-b border-line/70">
              <div className="h-12 px-4 sm:px-6 flex items-center justify-between gap-3">
                <span className="text-sm text-muted truncate">{title ?? "New chat"}</span>
                <div className="flex items-center gap-1 shrink-0">
                  <SessionMeter msgs={msgs} budget={me.context_budget} />
                  <Button size="sm" variant="ghost" onClick={() => { abort.current?.abort(); if (!convId) { setMsgs([]); setBusy(false); setPanel(null); } onNew(); }}><Plus className="size-4" /> New chat</Button>
                  {convId && <Button size="sm" variant="ghost" className="hover:!text-bad" onClick={() => { abort.current?.abort(); onDelete(); }} aria-label="Delete this chat"><Trash2 className="size-4" /> Delete chat</Button>}
                </div>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
        <div ref={scroller} onScroll={(e) => { const el = e.currentTarget; stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 90; }} className="flex-1 overflow-y-auto" style={{ scrollbarGutter: "stable" }}>
          {empty ? (
            <div className="min-h-full grid place-items-center px-6 py-10">
              <motion.div initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={ease} className="w-full max-w-2xl">
                <h1 className="text-3xl font-semibold tracking-tight">What do you want to know?</h1>
                <p className="text-muted mt-2">Ask in plain words. Every answer cites the exact page, section or line.</p>
                {overview && (
                  <button onClick={() => go("sources")} className="mt-5 group inline-flex items-center gap-3 rounded-xl border border-line bg-surface hover:border-linestrong px-3.5 py-2 text-[13px] text-muted hover:text-fg transition-colors cursor-pointer">
                    <span className="inline-flex items-center gap-1.5"><FileText className="size-3.5" /><b className="text-fg font-semibold tabular">{overview.documents}</b> documents</span>
                    <span className="inline-flex items-center gap-1.5"><Table2 className="size-3.5" /><b className="text-fg font-semibold tabular">{overview.tables}</b> tables</span>
                  </button>
                )}
                {!me.llm && <div className="mt-4 flex flex-wrap items-center justify-center gap-2"><Badge tone="warn">{me.model_hint ?? "Add your API key in Settings to start chatting."}</Badge><Button size="sm" variant="primary" onClick={() => go("settings")}><KeyRound className="size-3.5" /> Open Settings</Button></div>}
              </motion.div>
            </div>
          ) : (
            <div key={shown} className="mx-auto w-full max-w-3xl px-4 sm:px-6 py-8 space-y-8 fade-in">{msgs.map((m) => <Message key={m.id} m={m} onCite={cite} onRetry={retryFile} onRate={rate} />)}</div>
          )}
        </div>

        <div className="shrink-0 px-4 sm:px-6 pb-5 pt-2">
          <div className="mx-auto max-w-3xl">
            <div className={cx("composer rounded-2xl border bg-surface transition-[border-color,box-shadow] duration-150", over ? "border-accent" : "border-line")} style={{ boxShadow: "var(--shadow)" }}
              onDragOver={(e) => { if (Array.from(e.dataTransfer.types).includes("Files")) { e.preventDefault(); setOver(true); } }} onDragLeave={() => setOver(false)}
              onDrop={(e) => { if (e.dataTransfer.files.length) { e.preventDefault(); addFiles(e.dataTransfer.files); } setOver(false); }}>
              <AnimatePresence initial={false}>
                {files.length > 0 && (
                  <motion.div initial={{ height: 0, opacity: 0 }} animate={{ height: "auto", opacity: 1 }} exit={{ height: 0, opacity: 0 }} transition={ease} className="overflow-hidden">
                    <div className="flex flex-wrap gap-1.5 px-3 pt-3">
                      {files.map((f, i) => (
                        <motion.span key={f.name + i} layout initial={{ opacity: 0, scale: 0.9 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0, scale: 0.9 }} className="inline-flex items-center gap-1.5 rounded-lg bg-surface2 pl-2.5 pr-1 h-7 text-xs max-w-[240px]">
                          <FileText className="size-3.5 text-muted shrink-0" /><span className="truncate">{f.name}</span><span className="text-muted tabular shrink-0">{fmtBytes(f.size)}</span>
                          <button onClick={() => setFiles((cur) => cur.filter((_, j) => j !== i))} className="size-5 grid place-items-center rounded text-muted hover:text-fg hover:bg-surface3 cursor-pointer" aria-label={`Remove ${f.name}`}><X className="size-3" /></button>
                        </motion.span>
                      ))}
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
              <div className="flex items-end gap-1.5 p-2 pl-2">
                <button onClick={() => picker.current?.click()} disabled={busy} className="size-10 grid place-items-center rounded-xl text-muted hover:text-fg hover:bg-surface2 cursor-pointer transition-colors disabled:opacity-40" aria-label="Attach files" title="Attach files (added to your own files)"><Paperclip className="size-[18px]" /></button>
                <input ref={picker} type="file" multiple hidden onChange={(e) => { if (e.target.files) addFiles(e.target.files); e.target.value = ""; }} />
                <textarea ref={area} rows={1} value={input} onChange={(e) => setInput(e.target.value)} onKeyDown={onKey} aria-label="Message" placeholder={files.length ? "Ask something about these files…" : "Ask a question…"} maxLength={8000}
                  onPaste={(e) => { if (e.clipboardData.files.length) { e.preventDefault(); addFiles(e.clipboardData.files); } }}
                  className="flex-1 resize-none bg-transparent py-2 text-[0.94rem] placeholder:text-muted max-h-[200px] border-0" />
                <AnimatePresence mode="wait" initial={false}>
                  {busy ? (
                    <motion.div key="stop" initial={{ scale: 0.6, opacity: 0 }} animate={{ scale: 1, opacity: 1 }} exit={{ scale: 0.6, opacity: 0 }} transition={spring}>
                      <Button variant="outline" className="size-10 !p-0 rounded-xl" onClick={stop} aria-label="Stop"><Square className="size-3.5 fill-current" /></Button>
                    </motion.div>
                  ) : (
                    <motion.div key="send" initial={{ scale: 0.6, opacity: 0 }} animate={{ scale: 1, opacity: 1 }} exit={{ scale: 0.6, opacity: 0 }} transition={spring}>
                      <Button variant="primary" className="size-10 !p-0 rounded-xl" disabled={!input.trim()} onClick={() => void send(input)} aria-label="Send"><ArrowUp className="size-[18px]" /></Button>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>
            </div>
            <p className="text-xs text-muted text-center mt-2">Enter to send · Shift+Enter for a new line · Attached files are added to your own files · Answers use only files you can access</p>
          </div>
        </div>
      </section>
      <AnimatePresence initial={false}>
        {panel && (
          <motion.div key="panel" initial={{ width: 0, opacity: 0 }} animate={{ width: "min(420px, 100vw)", opacity: 1 }} exit={{ width: 0, opacity: 0 }} transition={spring} className="shrink-0 overflow-hidden max-lg:absolute max-lg:right-0 max-lg:inset-y-0 max-lg:z-20 max-lg:bg-bg">
            <div className="w-[min(420px,100vw)] h-full"><Sources key={panel.id} sources={panelSources} active={panel.active} onClose={() => setPanel(null)} /></div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
