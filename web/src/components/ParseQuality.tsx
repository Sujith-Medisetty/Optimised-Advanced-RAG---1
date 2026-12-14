import { AlertTriangle, Columns2, RefreshCw, ScanText } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useEffect, useState } from "react";
import { api } from "../api";
import type { ParseCheck, ParsePage } from "../types";
import { Badge, Button, Skeleton, cx, ease, fmtAgo, fmtNum } from "../ui";

type Finding = { page: number; tone: "bad" | "warn" | "neutral"; text: string; marks: string[] };
type Unit = ParseCheck["summary"]["unit"];

const pct = (v: number | null) => (v == null ? "–" : `${(v * 100).toFixed(1)}%`);
const UNIT = { page: "Page", slide: "Slide", document: "Text" } as const;
const where = (unit: ParseCheck["summary"]["unit"], n: number) => (unit === "document" ? "Text" : `${UNIT[unit]} ${n}`);

/** Which files the check covers: what the parser converts. Markdown, text and tables are read as they are. */
export const CHECKED = /\.(pdf|docx|pptx|html?)$/i;
export const AS_IS = /\.(md|markdown|rst|txt)$/i;

// by content: the list of findings is rebuilt on every render, so its arrays are never the same objects twice
const sameMarks = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

export function NothingToCheck({ kind }: { kind: "text" | "table" }) {
  return (
    <p className="mt-4 rounded-xl border border-line px-4 py-2.5 text-xs text-muted flex items-center gap-2">
      <ScanText className="size-4 shrink-0" />
      <span><span className="font-medium text-fg">Parse quality:</span> {kind === "text" ? "read as it is, with no parser in between, so nothing can be lost or misread." : "read locally, cell by cell, with no parser in between; answers come from SQL over the whole file, so there is nothing to check."}</span>
    </p>
  );
}

function findings(s: ParseCheck["summary"]): Finding[] {
  const out: Finding[] = [];
  for (const m of s.possible_misreads) out.push({ page: m.page, tone: s.reference_weak ? "neutral" : "bad", text: `Possible misread: the file says ${m.file}, the parse says ${m.parse}`, marks: [m.file, m.parse] });
  for (const p of s.pages_losing_numbers) out.push({ page: p.page, tone: "warn", text: `${p.numbers.length === 12 ? "12+" : p.numbers.length} number${p.numbers.length === 1 ? "" : "s"} not in the parse: ${p.numbers.slice(0, 6).join(", ")}`, marks: p.numbers });
  for (const p of s.low_recall_pages) out.push({ page: p.page, tone: "warn", text: `Only ${Math.round(p.recall * 100)}% of the ${s.unit === "document" ? "text's" : `${s.unit}'s`} words kept`, marks: p.lost });
  for (const n of s.order_low_pages) out.push({ page: n, tone: "neutral", text: "The words come in a different order than in the file (columns, a chart or a sidebar read differently)", marks: [] });
  for (const h of s.headings_not_on_page) out.push({ page: h.page, tone: "neutral", text: `Heading not in the file's own text (often read from a picture): ${h.headings.slice(0, 2).join(" · ")}`, marks: [] });
  const seen = new Set<string>();
  return out.filter((f) => { const k = `${f.page}|${f.text}`; if (seen.has(k)) return false; seen.add(k); return true; })
    .sort((a, b) => ({ bad: 0, warn: 1, neutral: 2 }[a.tone] - { bad: 0, warn: 1, neutral: 2 }[b.tone]) || a.page - b.page);
}

function verdict(s: ParseCheck["summary"]): { tone: "ok" | "warn" | "bad" | "neutral"; label: string } {
  if (s.reference_weak) return { tone: "neutral", label: "File's own text is unreliable" };
  if (s.possible_misreads.length) return { tone: "bad", label: "Possible misread" };
  if (s.pages_losing_numbers.length || s.low_recall_pages.length || (s.word_recall ?? 1) < 0.97) return { tone: "warn", label: "Check flagged pages" };
  return { tone: "ok", label: "Faithful" };
}

function Highlight({ text, marks }: { text: string; marks: string[] }) {
  const words = marks.filter((m) => m.length > 0);
  if (!words.length) return <>{text}</>;
  const esc = words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&").replace(/(\d)(?=(\d{3})+$)/g, "$1,?"));
  const re = new RegExp(`(?<![\\w.])(${esc.join("|")})(?![\\w])`, "gi");
  const parts = text.split(re);
  return <>{parts.map((p, i) => (i % 2 === 1 ? <mark key={i} className="bg-warnsoft text-fg rounded px-0.5">{p}</mark> : p))}</>;
}

function SideBySide({ uploadId, page, marks, pages, unit, onPage }: { uploadId: string; page: number; marks: string[]; pages: number; unit: Unit; onPage: (n: number) => void }) {
  const [data, setData] = useState<ParsePage | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    let live = true;  // a slow reply for an earlier page must not land under the page shown now
    setData(null); setError("");
    api<ParsePage>(`/api/pipeline/parse-check/${uploadId}/page/${page}`)
      .then((d) => { if (live) setData(d); })
      .catch((e) => { if (live) setError(e instanceof Error ? e.message : "Could not load the page"); });
    return () => { live = false; };
  }, [uploadId, page]);
  return (
    <motion.div initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={ease} className="mt-3">
      <div className="flex items-center gap-2 text-xs text-muted">
        <Columns2 className="size-3.5" />
        {unit === "document" ? "The whole text" : <>{UNIT[unit]}
          <select aria-label={`${UNIT[unit]} to compare`} value={page} onChange={(e) => onPage(Number(e.target.value))} className="h-7 rounded-md text-xs px-1.5">
            {Array.from({ length: pages }, (_, i) => i + 1).map((n) => <option key={n} value={n}>{n}</option>)}
          </select>
          of {pages}</>}: the file's own text beside what the parser made of it
      </div>
      {error ? <p className="mt-2 text-xs text-bad">{error}</p> : !data ? <Skeleton className="mt-2 h-40" /> : (
        <div className="mt-2 grid gap-2 sm:grid-cols-2">
          {([["The file's own text", data.file], ["Parse (what search and answers use)", data.parse]] as const).map(([label, text]) => (
            <div key={label} className="rounded-lg border border-line bg-surface min-w-0">
              <div className="px-2.5 py-1.5 border-b border-line text-[11px] uppercase tracking-wide text-muted font-medium">{label}</div>
              <pre className="px-2.5 py-2 text-[12px] leading-relaxed whitespace-pre-wrap break-words max-h-80 overflow-auto font-mono">{text.trim() ? <Highlight text={text} marks={marks} /> : <span className="text-muted">(empty)</span>}</pre>
            </div>
          ))}
        </div>
      )}
    </motion.div>
  );
}

export function ParseQuality({ uploadId }: { uploadId: string }) {
  const [check, setCheck] = useState<ParseCheck | null>(null);
  const [state, setState] = useState<"loading" | "ready" | "none" | "error">("loading");
  const [busy, setBusy] = useState(false);
  const [open, setOpen] = useState<{ page: number; marks: string[] } | null>(null);
  const [all, setAll] = useState(false);

  useEffect(() => {
    let live = true;
    setState("loading");
    api<{ check: ParseCheck | null }>(`/api/pipeline/parse-check/${uploadId}`)
      .then((r) => { if (live) { setCheck(r.check); setState(r.check ? "ready" : "none"); } })
      .catch(() => { if (live) setState("error"); });
    return () => { live = false; };
  }, [uploadId]);

  async function recheck() {
    setBusy(true);
    try { const r = await api<{ check: ParseCheck | null }>(`/api/pipeline/parse-check/${uploadId}`, { method: "POST" }); setCheck(r.check); setState(r.check ? "ready" : "none"); }
    catch { setState("error"); }
    finally { setBusy(false); }
  }

  if (state === "none") return null;
  const s = check?.summary;
  const v = s ? verdict(s) : null;
  const list = s ? findings(s) : [];
  const stats = s ? [
    { label: "Words kept", value: pct(s.word_recall), tip: "Share of the words in the file's own text that the parse kept" },
    { label: "Numbers kept", value: pct(s.number_recall), sub: `of ${fmtNum(s.numbers)}`, tip: "Share of the file's numbers that the parse kept" },
    { label: "Possible misreads", value: String(s.possible_misreads.length), tip: "A number replaced by a different one with the same words around it" },
    s.unit === "document"
      ? { label: "Checked", value: "Whole text", tip: "Word and HTML files have no fixed pages, so the whole text is compared at once" }
      : { label: `${UNIT[s.unit]}s not checkable`, value: String(s.no_text_layer.length), sub: `of ${s.pages_in_file}`, tip: `Blank ${s.unit}s, pictures and scans: the file has no text there to compare with` },
  ] : [];
  const more = s ? [
    { label: "Reading order", value: s.order_median == null ? "–" : s.order_median.toFixed(2), tip: "How closely the parse keeps the file's word order (1.00 = the same order). Middle value over the checked pages" },
    { label: "Words added", value: pct(s.word_precision == null ? null : 1 - s.word_precision), tip: "Share of the parse's words that are not in the file: descriptions of pictures, or text read from charts and images" },
    { label: "Words moved", value: fmtNum(s.words_moved), tip: `Words the parse put on the ${s.unit === "document" ? "text" : `${s.unit} before or after`}: counted as kept` },
    { label: "Check took", value: `${check?.seconds ?? 0}s`, tip: `Checked against the file's own text; parser: ${check?.parser ?? ""}` },
  ] : [];

  return (
    <div className="mt-4 rounded-xl border border-line px-4 py-3">
      <div className="flex items-center gap-2 text-sm font-medium">
        <ScanText className="size-4 text-muted" />Parse quality
        {v && <Badge tone={v.tone}>{v.label}</Badge>}
        <span className="flex-1" />
        {check && <span className="text-xs text-muted font-normal">checked {fmtAgo(check.checked)}</span>}
        <Button size="icon" variant="ghost" aria-label="Check the parse again" data-tip="Check again" disabled={busy || state === "loading"} onClick={() => void recheck()}><RefreshCw className={cx("size-4", busy && "spin")} /></Button>
      </div>
      {state === "loading" ? <Skeleton className="mt-3 h-16" /> : state === "error" ? <p className="mt-2 text-xs text-bad">Could not check this file.</p> : s && (
        <>
          <div className="mt-3 grid grid-cols-2 sm:grid-cols-4 gap-2">
            {stats.map((x) => (
              <div key={x.label} tabIndex={0} data-tip={x.tip} className="rounded-lg bg-surface2/60 px-3 py-2 cursor-help outline-none focus-visible:ring-2 focus-visible:ring-accent/40">
                <div className="text-[11px] text-muted">{x.label}</div>
                <div className="text-lg font-semibold tabular">{x.value}{x.sub && <span className="text-xs text-muted font-normal ml-1">{x.sub}</span>}</div>
              </div>
            ))}
          </div>
          <div className="mt-2 grid grid-cols-2 sm:grid-cols-4 gap-2">
            {more.map((x) => (
              <div key={x.label} tabIndex={0} data-tip={x.tip} className="rounded-lg px-3 py-1.5 border border-line cursor-help outline-none focus-visible:ring-2 focus-visible:ring-accent/40">
                <div className="text-[11px] text-muted">{x.label}</div>
                <div className="text-sm font-medium tabular">{x.value}</div>
              </div>
            ))}
          </div>
          {s.reference_weak && <p className="mt-2.5 text-xs text-muted flex gap-1.5"><AlertTriangle className="size-3.5 shrink-0 mt-px" />The file's own text is out of order or a poor scan reading, so these numbers say more about the file than about the parse. Compare a page to see.</p>}
          {s.unit !== "document" && s.no_text_layer.length > 0 && <p className="mt-2 text-xs text-muted">Not checkable (no text of their own): {s.unit}{s.no_text_layer.length > 1 ? "s" : ""} {s.no_text_layer.join(", ")}.</p>}
          {list.length === 0 ? <p className="mt-2.5 text-xs text-muted">Nothing flagged: {s.unit === "document" ? "the parse kept the text's words and numbers" : `every checked ${s.unit} kept its words and numbers`}.</p> : (
            <ul className="mt-2.5 space-y-1">
              {(all ? list : list.slice(0, 12)).map((f, i) => (
                <li key={i}>
                  <button onClick={() => setOpen(open?.page === f.page && sameMarks(open.marks, f.marks) ? null : { page: f.page, marks: f.marks })} className={cx("w-full text-left flex items-start gap-2 text-[13px] rounded-md px-2 py-1 cursor-pointer hover:bg-surface2", open?.page === f.page && sameMarks(open.marks, f.marks) && "bg-surface2")}>
                    <Badge tone={f.tone} className="mt-px">{where(s.unit, f.page)}</Badge><span className="min-w-0 break-words">{f.text}</span>
                  </button>
                </li>
              ))}
              {list.length > 12 && <li><button onClick={() => setAll(!all)} className="text-xs text-accent px-2 cursor-pointer hover:underline">{all ? "Show fewer" : `Show all ${list.length}`}</button></li>}
            </ul>
          )}
          {!open && <button onClick={() => setOpen({ page: list[0]?.page ?? 1, marks: list[0]?.marks ?? [] })} className="mt-2 text-xs text-accent inline-flex items-center gap-1 cursor-pointer hover:underline"><Columns2 className="size-3.5" />{s.unit === "document" ? "Compare the text" : `Compare a ${s.unit}`}</button>}
          <AnimatePresence>{open && <SideBySide uploadId={uploadId} page={open.page} marks={open.marks} pages={s.pages_in_file} unit={s.unit} onPage={(n) => setOpen({ page: n, marks: [] })} />}</AnimatePresence>
        </>
      )}
    </div>
  );
}
