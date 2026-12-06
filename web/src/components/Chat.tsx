import { ArrowUp, BookOpen, Code2, FileText, FolderGit2, Square, Table2 } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useCallback, useEffect, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { api, streamChat, type ChatEvent } from "../api";
import type { ChatMsg, Health, Me, Overview, Source } from "../types";
import { Badge, Button, cx, ease, spring, useToast } from "../ui";
import { Message } from "./Message";
import { Sources } from "./Sources";

type Suggestion = { icon: ReactNode; text: string };
const DEMO_SUGGESTIONS: Suggestion[] = [
  { icon: <BookOpen className="size-4" />, text: "What is the refund window for physical goods?" },
  { icon: <Table2 className="size-4" />, text: "Join orders and products: how much revenue did each product category make, excluding refunded and cancelled orders?" },
  { icon: <FileText className="size-4" />, text: "How many days of paid leave do employees get, and what carries over?" },
];
const CODE_SUGGESTION: Suggestion = { icon: <Code2 className="size-4" />, text: "Where in the code are secrets redacted before indexing?" };

let seq = 0;
const uid = () => `m${Date.now()}-${seq++}`;

export function Chat({ me, health, overview, convId, onConv, onConvsChanged, go }: { me: Me; health: Health | null; overview: Overview | null; convId: string | null; onConv: (id: string | null) => void; onConvsChanged: () => void; go: (view: "sources") => void }) {
  const toast = useToast();
  const [msgs, setMsgs] = useState<ChatMsg[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [panel, setPanel] = useState<{ sources: Source[]; active: number | null } | null>(null);
  const abort = useRef<AbortController | null>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const stick = useRef(true);
  const skipLoad = useRef<string | null>(null);
  const area = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    setPanel(null);
    if (!convId) { setMsgs([]); return; }
    if (skipLoad.current === convId) { skipLoad.current = null; return; }
    api<{ messages: (Omit<ChatMsg, "id"> & { id: number })[] }>(`/api/conversations/${convId}`)
      .then((r) => { setMsgs(r.messages.map((m) => ({ ...m, id: String(m.id) }))); stick.current = true; })
      .catch((e) => toast("bad", e.message));
  }, [convId]); // eslint-disable-line react-hooks/exhaustive-deps

  // follow the answer while it streams (instant, so it never fights the text), glide when a new message starts
  const last = msgs[msgs.length - 1];
  useEffect(() => {
    const el = scroller.current;
    if (el && stick.current) el.scrollTo({ top: el.scrollHeight, behavior: last?.streaming && last.text ? "auto" : "smooth" });
  }, [msgs.length, last?.text, last?.tools?.length]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { const el = area.current; if (el) { el.style.height = "auto"; el.style.height = Math.min(el.scrollHeight, 200) + "px"; } }, [input]);
  useEffect(() => () => abort.current?.abort(), []);

  const patch = useCallback((id: string, fn: (m: ChatMsg) => ChatMsg) => setMsgs((all) => all.map((m) => (m.id === id ? fn(m) : m))), []);

  async function send(text: string) {
    const question = text.trim();
    if (!question || busy) return;
    const aid = uid();
    setInput("");
    setBusy(true);
    stick.current = true;
    setMsgs((all) => [...all, { id: uid(), role: "user", text: question }, { id: aid, role: "assistant", text: "", tools: [], streaming: true }]);
    const ctl = new AbortController();
    abort.current = ctl;
    const onEvent = (e: ChatEvent) => {
      switch (e.type) {
        case "conversation": if (!convId) { skipLoad.current = e.id; onConv(e.id); onConvsChanged(); } break;
        case "model_call": { const { type: _t, ...rest } = e; patch(aid, (m) => ({ ...m, timeline: [...(m.timeline ?? []), { kind: "model", ...rest }] })); break; }
        case "tool": patch(aid, (m) => ({ ...m, tools: [...(m.tools ?? []), { id: e.id, name: e.name, input: e.input }], timeline: [...(m.timeline ?? []), { kind: "tool", id: e.id, name: e.name }] })); break;
        case "tool_result": patch(aid, (m) => ({ ...m,
          tools: (m.tools ?? []).map((s) => (s.id === e.id ? { ...s, ok: e.ok, ms: e.ms, summary: e.summary } : s)),
          timeline: (m.timeline ?? []).map((t) => (t.kind === "tool" && t.id === e.id ? { ...t, ok: e.ok, ms: e.ms } : t)) })); break;
        case "delta": patch(aid, (m) => ({ ...m, text: m.text + e.text })); break;
        case "final": patch(aid, (m) => ({ ...m, text: e.text, sources: e.sources, usage: e.usage, mode: e.mode, streaming: false })); break;
        case "error": patch(aid, (m) => ({ ...m, error: e.message, streaming: false })); break;
        case "done": patch(aid, (m) => ({ ...m, streaming: false })); break;
      }
    };
    try {
      await streamChat({ message: question, conversation_id: convId }, onEvent, ctl.signal);
    } catch (err) {
      if ((err as Error).name === "AbortError") patch(aid, (m) => ({ ...m, streaming: false, text: m.text || "Stopped.", error: undefined }));
      else patch(aid, (m) => ({ ...m, streaming: false, error: err instanceof Error ? err.message : "Something went wrong" }));
    } finally {
      setBusy(false);
      abort.current = null;
      onConvsChanged();
    }
  }

  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); void send(input); }
  };
  const cite = (m: ChatMsg, n: number) => setPanel({ sources: m.sources ?? [], active: n });
  const suggestions = health?.demo ? (overview?.repos.length ? [...DEMO_SUGGESTIONS, CODE_SUGGESTION] : DEMO_SUGGESTIONS) : [];
  const empty = msgs.length === 0;

  return (
    <div className="flex h-full min-h-0">
      <section className="flex-1 min-w-0 flex flex-col">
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
                    {overview.repos.length > 0 && <span className="inline-flex items-center gap-1.5"><FolderGit2 className="size-3.5" /><b className="text-fg font-semibold tabular">{overview.repos.length}</b> code {overview.repos.length === 1 ? "repo" : "repos"}</span>}
                  </button>
                )}
                {!me.llm && <div className="mt-4"><Badge tone="warn">No language model configured. Chat shows the best matching passages instead of written answers.</Badge></div>}
                {suggestions.length > 0 && (
                  <div className="mt-8 grid gap-2.5">
                    {suggestions.map((s, i) => (
                      <motion.button key={s.text} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ ...ease, delay: 0.08 + i * 0.05 }} whileHover={{ y: -2 }} whileTap={{ scale: 0.99 }}
                        onClick={() => void send(s.text)} className="text-left flex items-start gap-3 rounded-xl border border-line bg-surface hover:border-linestrong px-4 py-3 text-sm cursor-pointer" style={{ boxShadow: "var(--shadow-sm)" }}>
                        <span className="text-accent mt-0.5">{s.icon}</span><span>{s.text}</span>
                      </motion.button>
                    ))}
                  </div>
                )}
              </motion.div>
            </div>
          ) : (
            <div className="mx-auto w-full max-w-3xl px-4 sm:px-6 py-8 space-y-8">{msgs.map((m) => <Message key={m.id} m={m} onCite={cite} />)}</div>
          )}
        </div>

        <div className="shrink-0 px-4 sm:px-6 pb-5 pt-2">
          <div className="mx-auto max-w-3xl">
            <div className="composer flex items-end gap-2 rounded-2xl border border-line bg-surface p-2 pl-4 transition-[border-color,box-shadow] duration-150" style={{ boxShadow: "var(--shadow)" }}>
              <textarea ref={area} rows={1} value={input} onChange={(e) => setInput(e.target.value)} onKeyDown={onKey} aria-label="Message" placeholder="Ask a question…" maxLength={8000}
                className="flex-1 resize-none bg-transparent py-2 text-[0.94rem] placeholder:text-muted max-h-[200px] border-0" />
              <AnimatePresence mode="wait" initial={false}>
                {busy ? (
                  <motion.div key="stop" initial={{ scale: 0.6, opacity: 0 }} animate={{ scale: 1, opacity: 1 }} exit={{ scale: 0.6, opacity: 0 }} transition={spring}>
                    <Button variant="outline" className="size-10 !p-0 rounded-xl" onClick={() => abort.current?.abort()} aria-label="Stop"><Square className="size-3.5 fill-current" /></Button>
                  </motion.div>
                ) : (
                  <motion.div key="send" initial={{ scale: 0.6, opacity: 0 }} animate={{ scale: 1, opacity: 1 }} exit={{ scale: 0.6, opacity: 0 }} transition={spring}>
                    <Button variant="primary" className={cx("size-10 !p-0 rounded-xl")} disabled={!input.trim()} onClick={() => void send(input)} aria-label="Send"><ArrowUp className="size-[18px]" /></Button>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
            <p className="text-[11.5px] text-muted text-center mt-2">Enter to send · Shift+Enter for a new line · Answers use only files you can access</p>
          </div>
        </div>
      </section>
      <AnimatePresence initial={false}>
        {panel && (
          <motion.div key="panel" initial={{ width: 0, opacity: 0 }} animate={{ width: "min(420px, 100vw)", opacity: 1 }} exit={{ width: 0, opacity: 0 }} transition={spring} className="shrink-0 overflow-hidden max-lg:absolute max-lg:right-0 max-lg:inset-y-0 max-lg:z-20 max-lg:bg-bg">
            <div className="w-[min(420px,100vw)] h-full"><Sources sources={panel.sources} active={panel.active} onClose={() => setPanel(null)} /></div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
