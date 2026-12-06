import { Code2, FileText, Table2, X } from "lucide-react";
import { motion } from "motion/react";
import { useEffect, useState } from "react";
import { api } from "../api";
import type { Source } from "../types";
import { Spinner, cx, ease } from "../ui";
import { prettyPath } from "../types";

type View = { text: string; start_line: number; end_line: number; highlight: [number, number] };

function where(s: Source) {
  const bits = [];
  if (s.section) bits.push(s.section);
  if (s.page_start) bits.push(s.page_end && s.page_end !== s.page_start ? `pages ${s.page_start}–${s.page_end}` : `page ${s.page_start}`);
  if (s.start_line) bits.push(s.end_line && s.end_line !== s.start_line ? `lines ${s.start_line}–${s.end_line}` : `line ${s.start_line}`);
  return bits.join(" · ");
}

function SourceCard({ s, active }: { s: Source; active: boolean }) {
  const [view, setView] = useState<View | null>(null);
  const [state, setState] = useState<"idle" | "loading" | "error">("idle");
  const Icon = s.kind === "code" ? Code2 : s.kind === "table" ? Table2 : FileText;
  const canView = !!s.start_line && s.kind !== "table";

  async function load() {
    setState("loading");
    try {
      const q = new URLSearchParams({ path: s.path, start: String(s.start_line), end: String(s.end_line ?? s.start_line), kind: s.kind === "code" ? "code" : "doc" });
      setView(await api<View>(`/api/source?${q}`));
      setState("idle");
    } catch { setState("error"); }
  }
  useEffect(() => { if (active && canView && !view && state === "idle") void load(); }, [active]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <motion.div layout initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={ease} id={`source-${s.n}`} className={cx("rounded-xl border bg-surface p-3.5 transition-[border-color,box-shadow] duration-200", active ? "border-accent" : "border-line")} style={active ? { boxShadow: "0 0 0 3px color-mix(in srgb, var(--accent) 18%, transparent)" } : undefined}>
      <div className="flex items-start gap-2.5">
        <span className="grid place-items-center size-5 rounded bg-accentsoft text-accent text-[11px] font-semibold shrink-0 mt-0.5">{s.n}</span>
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-1.5 text-sm font-medium"><Icon className="size-3.5 text-muted shrink-0" /><span className="truncate" title={prettyPath(s.path).full}>{s.title || prettyPath(s.path).name}</span></div>
          <div className="text-xs text-muted truncate" title={prettyPath(s.path).full}>{prettyPath(s.path).space} · {prettyPath(s.path).name}</div>
          {where(s) && <div className="text-xs text-muted mt-0.5">{where(s)}</div>}
        </div>
      </div>
      {!view && s.snippet && <blockquote className="mt-2.5 text-[13px] leading-relaxed text-fg/90 border-l-2 border-line pl-3">{s.snippet}</blockquote>}
      {canView && !view && state !== "loading" && <button onClick={load} className="mt-2 text-xs text-accent hover:underline cursor-pointer">{state === "error" ? "Could not load. Try again" : "Show exact lines"}</button>}
      {state === "loading" && <div className="mt-2 text-xs text-muted flex items-center gap-1.5"><Spinner className="size-3.5" /> Loading</div>}
      {view && (
        <pre className="mt-2.5 text-[12px] leading-5 font-mono bg-surface2 rounded-lg p-2.5 overflow-x-auto">
          {view.text.split("\n").map((line, i) => {
            const no = view.start_line + i;
            const hit = no >= view.highlight[0] && no <= view.highlight[1];
            return <div key={i} className={cx("whitespace-pre", hit && "bg-accentsoft -mx-2.5 px-2.5")}>{line}</div>;
          })}
        </pre>
      )}
    </motion.div>
  );
}

export function Sources({ sources, active, onClose }: { sources: Source[]; active: number | null; onClose: () => void }) {
  useEffect(() => { if (active) document.getElementById(`source-${active}`)?.scrollIntoView({ block: "nearest", behavior: "smooth" }); }, [active, sources]);
  return (
    <aside className="w-full lg:w-[420px] h-full border-l border-line bg-bg flex flex-col min-h-0" aria-label="Sources">
      <header className="h-14 px-4 flex items-center justify-between border-b border-line shrink-0">
        <h2 className="font-semibold text-sm">Sources <span className="text-muted font-normal">· {sources.length}</span></h2>
        <button onClick={onClose} className="text-muted hover:text-fg cursor-pointer" aria-label="Close sources"><X className="size-4" /></button>
      </header>
      <div className="flex-1 overflow-y-auto p-3.5 space-y-3">{sources.map((s) => <SourceCard key={s.n} s={s} active={s.n === active} />)}</div>
    </aside>
  );
}
