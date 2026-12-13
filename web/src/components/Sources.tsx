import { ChevronDown, Code2, FileText, Table2, X } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { api } from "../api";
import type { Source } from "../types";
import { prettyPath, tidy } from "../types";
import { Spinner, cx, ease } from "../ui";

type View = { text: string; start_line: number; end_line: number; highlight: [number, number]; passage?: string };
const MAX_LINES = 40;

function pages(s: Source) {
  if (!s.page_start) return "";
  return s.page_end && s.page_end !== s.page_start ? `pages ${s.page_start}–${s.page_end}` : `page ${s.page_start}`;
}

/** For each sentence this source backs: where the passage says it (one or two places), or that nothing matches. */
function Quotes({ q }: { q: NonNullable<Source["quotes"]> }) {
  return (
    <div className="mt-1.5 space-y-2.5">
      {q.map((x, i) => (
        <figure key={i}>
          <figcaption className="text-[11px] text-muted mb-0.5 line-clamp-2" title={x.for}><span className="uppercase tracking-wide">For</span> “{tidy(x.for)}”</figcaption>
          {x.places.length
            ? x.places.map((p, j) => <blockquote key={j} className="text-[13px] leading-relaxed text-fg/90 border-l-2 border-accent/60 pl-2.5 mt-1">“{tidy(p)}”</blockquote>)
            : <div className="text-[12px] text-muted border-l-2 border-line pl-2.5">No matching text in this source: check it in the full passage.</div>}
          {x.numbers_not_found.length > 0 && <div className="text-[12px] text-warn mt-0.5" data-tip="A number of this sentence that is in none of the passages it cites, as written. It may be spelled out in the source, calculated from other figures, or not from the documents.">Not found as written in the cited text: {x.numbers_not_found.join(", ")}</div>}
        </figure>
      ))}
    </div>
  );
}

/** One cited passage. The file it comes from is shown once, by the group around it. */
function Passage({ s, active }: { s: Source; active: boolean }) {
  const [view, setView] = useState<View | null>(null);
  const [state, setState] = useState<"idle" | "loading" | "error">("idle");
  const canText = !!s.start_line && s.kind === "doc";  // older chats may hold code citations: shown, not loaded
  const where = [tidy(s.section), pages(s)].filter(Boolean).join(" · ");

  async function load() {
    setState("loading");
    try {
      const end = Math.min(s.end_line ?? s.start_line!, s.start_line! + MAX_LINES - 1);
      const q = new URLSearchParams({ path: s.path, start: String(s.start_line), end: String(end) });
      setView(await api<View>(`/api/source?${q}`));
      setState("idle");
    } catch { setState("error"); }
  }
  const hit = view ? (view.passage ?? view.text.split("\n").slice(view.highlight[0] - view.start_line, view.highlight[1] - view.start_line + 1).join("\n")) : "";

  return (
    <motion.div layout initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={ease} id={`source-${s.n}`}
      className={cx("rounded-lg border bg-surface p-3 transition-[border-color,box-shadow] duration-200", active ? "border-accent shadow-sm" : "border-line")}>
      <div className="flex items-start gap-2.5">
        <span className="grid place-items-center size-5 rounded bg-accentsoft text-accent text-[11px] font-semibold shrink-0 mt-0.5">{s.n}</span>
        <div className="min-w-0 flex-1">
          {where ? <div className="text-[13px] font-medium leading-snug">{where}</div> : <div className="text-[13px] font-medium">Passage</div>}
          {!view && s.quotes?.length ? <Quotes q={s.quotes} /> : !view && (s.evidence || s.snippet) && (
            <figure className="mt-1.5">
              {s.evidence && <figcaption className="text-[11px] uppercase tracking-wide text-muted mb-0.5">Where it says this</figcaption>}
              <blockquote className="text-[13px] leading-relaxed text-fg/90 border-l-2 border-accent/60 pl-2.5">“{tidy(s.evidence || s.snippet)}”</blockquote>
            </figure>
          )}
        </div>
      </div>
      {state === "loading" && <div className="mt-2 text-xs text-muted flex items-center gap-1.5"><Spinner className="size-3.5" /> Loading</div>}
      {view && (<div className="mt-2.5 prose-answer text-[13px] rounded-lg bg-surface2/70 p-3 max-h-72 overflow-y-auto"><Markdown remarkPlugins={[remarkGfm]} components={{ img: ({ alt }) => <span className="text-muted">[image{alt ? `: ${alt}` : ""} not shown]</span> }}>{hit}</Markdown></div>)}
      <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1">
        {canText && !view && state !== "loading" && <button onClick={load} className="text-xs text-accent hover:underline cursor-pointer">{state === "error" ? "Could not load. Try again" : "Show the full passage"}</button>}
        {view && <button onClick={() => setView(null)} className="text-xs text-muted hover:text-fg cursor-pointer">Hide passage</button>}
      </div>
    </motion.div>
  );
}

function Group({ name, space, kind, items, active }: { name: string; space: string; kind: Source["kind"]; items: Source[]; active: number | null }) {
  const Icon = kind === "code" ? Code2 : kind === "table" ? Table2 : FileText;
  const hasActive = items.some((s) => s.n === active);
  const [open, setOpen] = useState(true);
  useEffect(() => { if (hasActive) setOpen(true); }, [hasActive]);
  return (
    <section className="rounded-xl border border-line bg-bg">
      <button onClick={() => setOpen((v) => !v)} aria-expanded={open} className="w-full flex items-center gap-2.5 px-3.5 py-2.5 text-left cursor-pointer">
        <span className="size-8 rounded-lg bg-surface2 text-muted grid place-items-center shrink-0"><Icon className="size-4" /></span>
        <span className="min-w-0 flex-1">
          <span className="block text-sm font-medium truncate" title={name}>{name}</span>
          <span className="block text-xs text-muted">{space} · {items.length} passage{items.length === 1 ? "" : "s"} cited</span>
        </span>
        <ChevronDown className={cx("size-4 text-muted shrink-0 transition-transform duration-200", open && "rotate-180")} />
      </button>
      <AnimatePresence initial={false}>
        {open && (
          <motion.div initial={{ height: 0, opacity: 0 }} animate={{ height: "auto", opacity: 1 }} exit={{ height: 0, opacity: 0 }} transition={ease} className="overflow-hidden">
            <div className="px-2.5 pb-2.5 space-y-2">{items.map((s) => <Passage key={s.n} s={s} active={s.n === active} />)}</div>
          </motion.div>
        )}
      </AnimatePresence>
    </section>
  );
}

export function Sources({ sources, active, onClose }: { sources: Source[]; active: number | null; onClose: () => void }) {
  useEffect(() => { if (active) document.getElementById(`source-${active}`)?.scrollIntoView({ block: "nearest", behavior: "smooth" }); }, [active, sources]);
  const groups = useMemo(() => {
    const by = new Map<string, Source[]>();
    for (const s of sources) by.set(s.path, [...(by.get(s.path) ?? []), s]);
    return [...by.entries()].map(([path, items]) => ({ path, items, ...prettyPath(path) }));
  }, [sources]);
  return (
    <aside className="w-full lg:w-[440px] h-full border-l border-line bg-surface2/30 flex flex-col min-h-0" aria-label="Sources">
      <header className="h-14 px-4 flex items-center justify-between border-b border-line shrink-0 bg-bg">
        <h2 className="font-semibold text-sm">Sources <span className="text-muted font-normal">· {sources.length} cited from {groups.length} file{groups.length === 1 ? "" : "s"}</span></h2>
        <button onClick={onClose} className="text-muted hover:text-fg cursor-pointer" aria-label="Close sources"><X className="size-4" /></button>
      </header>
      <div className="flex-1 overflow-y-auto p-3 space-y-3">{groups.map((g) => <Group key={g.path} name={g.name} space={g.space} kind={g.items[0].kind} items={g.items} active={active} />)}</div>
    </aside>
  );
}
