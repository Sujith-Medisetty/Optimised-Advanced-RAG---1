import { ArrowLeft, BookCheck, ChevronDown, ChevronRight, Download, Gavel, Pencil, Sparkles, Trash2 } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { api } from "../../api";
import { Badge, Button, Card, Dialog, PageHeader, Segmented, Skeleton, cx, fmtAgo, fmtTok, tokenLine, useToast } from "../../ui";
import { type AgentRun, type AgentStep, AgentPanel, AgentSteps } from "./AgentPanel";
import { type CiteCheck, type CiteRun, CitationsDetail, CitationsPanel } from "./CitationsPanel";
import { RagasChips, RagasDetail, type RagasRun, RagasPanel, type RagasScores, ragasFlagged } from "./RagasPanel";
import { SearchCompare, type SearchCompareData } from "./SearchCompare";
import { type SearchAns, SearchResults, type SearchSummary } from "./SearchResults";
import { type Judge, type JudgeChoice, type JudgeInfo, JudgeNote, JudgePicker, type Params, type RunRow, type Spend, Stat, type Summary, inputCls, num, pct, secs, tone, usd } from "./shared";

type Ans = {
  qid: string; group: string; kind: string; repeat: number; question: string; answer: string; verdict: string; judged_by: string; seconds: number; searches: number;
  input_tokens: number; output_tokens: number; cache_read_tokens: number; search_ms?: Record<string, number>; missing: string[]; forbidden: string[]; error: string; expected: string; rubric: string[]; mistake_list?: string[]; declined?: boolean | null;
  judgment: { verdict: string; covered: boolean[]; mistakes: boolean[]; unsupported: string[]; reason: string; error: string; agreement?: number; rechecked?: number } | null;
  lost_at?: string | null;
  ragas?: RagasScores | null;
  citations?: CiteCheck | null;
  numbers_not_found?: [string, string[]][];
  pieces?: { total: number; found: number; given: number; not_given: string[] } | null;
  path?: { method: string; stages: Record<string, boolean | null>; note?: string; matches?: string[]; closest?: Closest[] } | null;
  steps?: AgentStep[] | null;
};
type Rate = { passed: number; of: number } | null;
type EvidenceCard = { traced: number; by_quote: number; by_table?: number; wrong: number; right_without_evidence?: string[]; stages: Record<string, Rate>; losses: { stage: string; label: string; count: number; questions: string[] }[] };
type Detail = { run: RunRow; judge: Judge; judge_warning?: string | null; summary: Summary; spend: Spend; evidence?: EvidenceCard | null; retrieval?: SearchSummary | null; ragas?: RagasRun; citations?: CiteRun; agent?: AgentRun | null; tables?: { questions: number; table_questions: number }; answers: Ans[] };

// Where a wrong answer lost its evidence (eval/trace.py), in the order the evidence travels.
const LOST: Record<string, string> = { parse: "lost in parsing", no_search: "answered without searching", out_of_lookups: "used every lookup before reaching it", retrieve: "not found by any search", rank: "found, not given (ranking)", answer: "had the evidence, answered wrong", citation: "wrong page cited" };
const STAGES: [string, string][] = [["parsed", "In the indexed text"], ["intact", "Whole inside one passage"], ["searched", "Searched at all"], ["found", "Found by a search"], ["by_meaning", "· by meaning search"], ["by_keyword", "· by keyword search"], ["given", "Given to the assistant"], ["correct", "Answered right"], ["cited", "Right page cited"]];

const METHOD: Record<string, string> = { quote: "by exact quote", page: "by expected page", table: "by table query" };
const PATH: [string, string][] = [["parsed", "in the text"], ["intact", "one passage"], ["searched", "searched"], ["found", "found"], ["given", "given"], ["correct", "right"], ["cited", "page"]];
const mark = (v: boolean | null | undefined) => (v == null ? "–" : v ? "✓" : "✗");

/** One answer's evidence, stage by stage (right answers too: they should have been given the evidence, not guessed). */
type Closest = { quote: string; score: number; file?: string; pages?: number[]; missing: string[]; snippet?: string };

/** A quote no step found, with the passage most like it: a high score with a word or number missing points at the
 * parser (or a typo in the quote); a low score means the text is really not in the index. */
function ClosestPassage({ c }: { c: Closest }) {
  const pct = Math.round(c.score * 100);
  const verdict = pct >= 80 ? "nearly all there: the parser changed a word, or the quote has a typo" : pct >= 50 ? "partly there: check the passage" : "nothing similar: the text is really not in the index";
  return (
    <div className="mt-1.5 text-xs border-l-2 border-line pl-2">
      <div className="text-muted">Not found: “{c.quote}”</div>
      <div><span className={pct >= 80 ? "text-warn" : pct >= 50 ? "text-muted" : "text-bad"}>Closest passage: {pct}% of its words</span>{c.file ? <span className="text-muted"> · {c.file}{c.pages?.length ? `, p. ${[...new Set(c.pages)].join("–")}` : ""}</span> : null} <span className="text-muted">· {verdict}</span></div>
      {c.missing.length > 0 && <div className="text-muted">Missing: {c.missing.join(", ")}</div>}
      {c.snippet && <div className="text-muted italic mt-0.5">{c.snippet}</div>}
    </div>
  );
}

// " · dev 80.0% (20), test 75.0% (8)": only real splits, and nothing (no dangling " · ") when there are none
function splitNote(by?: SplitRow): string {
  const parts = Object.entries(by ?? {}).filter(([k]) => k && k !== "-").map(([k, v]) => `${k} ${pct(v.accuracy)} (${v.questions})`);
  return parts.length ? ` · ${parts.join(", ")}` : "";
}

// how the trace found each quote in the indexed text (see the Guide, 13.5)
const MATCH: Record<string, string> = {
  exact: "word for word", formatting: "with different formatting", layout: "with the words in a different order (table, chart or diagram)",
  missing: "not in the indexed text", table: "as a spreadsheet row",
};
function matchSummary(ms: string[]): string {
  const n: Record<string, number> = {};
  ms.forEach((m) => { n[m] = (n[m] ?? 0) + 1; });
  return Object.entries(n).map(([m, k]) => `${k} ${MATCH[m] ?? m}`).join(" · ");
}

function EvidencePath({ a }: { a: Ans }) {
  const p = a.path;
  if (!p) return null;
  if (p.method === "none") return <div><div className="text-xs uppercase tracking-wide text-muted mb-1">Evidence path</div><div className="text-muted">Not traced{p.note ? `: ${p.note}` : ""}</div></div>;
  const st = p.stages;
  return (
    <div>
      <div className="text-xs uppercase tracking-wide text-muted mb-1">Evidence path · {METHOD[p.method] ?? p.method}</div>
      <div className="flex flex-wrap gap-x-3 gap-y-1">{PATH.map(([k, label]) => st[k] === undefined ? null : (
        <span key={k} className={cx("tabular", st[k] === false ? "text-bad" : st[k] ? "text-ok" : "text-muted")}>{mark(st[k])} {label}{k === "found" && (st.by_meaning != null || st.by_keyword != null) ? <span className="text-muted"> (meaning {mark(st.by_meaning)} · keyword {mark(st.by_keyword)})</span> : null}</span>))}
        {st.out_of_lookups ? <span className="text-warn">used every lookup allowed</span> : null}
      </div>
      {p.matches?.length ? <div className="text-muted text-xs mt-1">Quotes found: {matchSummary(p.matches)}</div> : null}
      {p.closest?.map((c, i) => <ClosestPassage key={i} c={c} />)}
      {a.lost_at ? <div className="text-warn mt-1">→ lost at: {LOST[a.lost_at] ?? a.lost_at}</div> : a.verdict === "pass" && st.given === false ? <div className="text-warn mt-1">Right, but never given the evidence: check it is not a guess</div> : null}
    </div>
  );
}

/** How far each question's evidence got, and where the wrong answers lost it. */
function EvidenceTrace({ card }: { card: EvidenceCard | null }) {
  if (!card) return <Card className="mt-3 p-4 text-[13px] text-muted">Evidence trace: not available for this run (it was made before answers recorded what their searches returned).</Card>;
  return (
    <Card className="mt-3 p-4">
      <div className="text-[13px] text-muted mb-3">Where the evidence went · {card.traced} answers traced ({card.by_quote} by quote, {card.traced - card.by_quote - (card.by_table ?? 0)} by page, {card.by_table ?? 0} by table query)</div>
      <div className="space-y-1.5">{STAGES.map(([key, label]) => {
        const r = card.stages[key];
        if (!r) return null;
        const share = r.of ? r.passed / r.of : 0;
        return (
          <div key={key} className="grid grid-cols-[11rem_1fr_4.5rem] items-center gap-3 text-sm">
            <span className={label.startsWith("·") ? "pl-3 text-muted" : undefined}>{label}</span>
            <div className="h-2 rounded-full bg-surface2 overflow-hidden"><div className={cx("h-full rounded-full", share >= 0.9 ? "bg-ok" : share >= 0.7 ? "bg-warn" : "bg-bad")} style={{ width: `${share * 100}%` }} /></div>
            <span className="tabular text-right text-muted">{r.passed}/{r.of}</span>
          </div>);
      })}</div>
      {(card.right_without_evidence?.length ?? 0) > 0 && <div className="mt-3 text-sm text-warn">Right but never given the evidence (a guess or the model's own knowledge?): {card.right_without_evidence!.length} · <span className="text-xs">{card.right_without_evidence!.slice(0, 10).join(", ")}{card.right_without_evidence!.length > 10 ? " …" : ""}</span></div>}
      {card.losses.length > 0 ? (
        <div className="mt-4 pt-3 border-t border-line">
          <div className="text-[13px] text-muted mb-2">Where the {card.wrong} wrong answers (and wrong citations) were lost: fix the stage that loses the most first</div>
          <div className="space-y-1.5">{card.losses.map((x) => (
            <div key={x.stage} className="flex items-baseline gap-3 text-sm">
              <span className="tabular w-8 text-right font-medium">{x.count}</span>
              <span className="flex-1">{x.label}<span className="text-muted text-xs"> · {x.questions.slice(0, 10).join(", ")}{x.questions.length > 10 ? " …" : ""}</span></span>
            </div>))}</div>
        </div>
      ) : <div className="mt-3 text-sm text-ok">No answer was lost: every traced answer was right and cited the right page.</div>}
    </Card>
  );
}
type SplitRow = Record<string, { questions: number; accuracy?: number; before?: number; after?: number }>;
type Compare = {
  before: { run: RunRow; summary: Summary; judge: Judge; params: Params; spend: Spend }; after: { run: RunRow; summary: Summary; judge: Judge; params: Params; spend: Spend }; same_judge: boolean;
  comparison: Record<string, number | [number, number] | null | SplitRow>; verdict: { kind: string; why: string }; warnings: string[]; setup_differences: Record<string, unknown[]>;
  changed: { qid: string; question: string; before: number; after: number }[]; groups: { group: string; questions: number; before: number; after: number }[];
  ragas?: { before_grader: string; after_grader: string; same_grader: boolean; metrics: { metric: string; label: string; questions: number; before: number; after: number }[] } | null;
  search?: SearchCompareData | null;
};

function Answers({ answers }: { answers: Ans[] }) {
  const hasRagas = answers.some((a) => a.ragas);
  const [show, setShow] = useState<"all" | "fail" | "unscored" | "ragas">("fail");
  const [open, setOpen] = useState<string | null>(null);
  const [group, setGroup] = useState("all");
  const groups = useMemo(() => ["all", ...Array.from(new Set(answers.map((a) => a.group))).sort()], [answers]);
  const rows = answers.filter((a) => (group === "all" || a.group === group) && (show === "all" || (show === "fail" ? a.verdict === "fail" || a.verdict === "error" : show === "unscored" ? a.verdict === "unscored" : ragasFlagged(a.ragas))));
  return (
    <div className="mt-6">
      <div className="flex flex-wrap items-center gap-3 mb-3">
        <Segmented label="Show" value={show} onChange={setShow} items={[{ id: "fail", label: "Wrong", count: answers.filter((a) => a.verdict === "fail" || a.verdict === "error").length }, { id: "unscored", label: "Not graded", count: answers.filter((a) => a.verdict === "unscored").length }, ...(hasRagas ? [{ id: "ragas" as const, label: "RAGAS below 70%", count: answers.filter((a) => ragasFlagged(a.ragas)).length }] : []), { id: "all", label: "All", count: answers.length }]} />
        <select value={group} onChange={(e) => setGroup(e.target.value)} aria-label="Question group" className="h-8 rounded-lg border border-line bg-surface px-2 text-[13px]">{groups.map((g) => <option key={g} value={g}>{g === "all" ? "All groups" : g}</option>)}</select>
      </div>
      {rows.length === 0 ? <div className="text-sm text-muted py-6 text-center">Nothing to show here.</div> : (
        <div className="space-y-2">
          {rows.map((a) => {
            const key = `${a.qid}#${a.repeat}`;
            const isOpen = open === key;
            return (
              <Card key={key} className="overflow-hidden">
                <button className="w-full text-left p-3.5 flex items-start gap-3 cursor-pointer hover:bg-surface2/60" onClick={() => setOpen(isOpen ? null : key)}>
                  {isOpen ? <ChevronDown className="size-4 mt-1 shrink-0" /> : <ChevronRight className="size-4 mt-1 shrink-0" />}
                  <div className="min-w-0 flex-1"><div className="text-sm font-medium">{a.qid} <span className="text-muted font-normal">· {a.group} · repeat {a.repeat}</span>{a.lost_at && <span className="text-warn font-normal"> · {LOST[a.lost_at] ?? a.lost_at}</span>}{a.pieces && a.pieces.given < a.pieces.total && <span className="text-muted font-normal"> · evidence given {a.pieces.given}/{a.pieces.total}</span>}</div><div className="text-sm text-muted mt-0.5 line-clamp-2">{a.question}</div>{a.ragas && <div className="mt-1.5"><RagasChips r={a.ragas} /></div>}</div>
                  <div className="flex items-center gap-2 shrink-0"><span className="text-xs text-muted tabular">{a.seconds}s · {tokenLine({ input: a.input_tokens, cached: a.cache_read_tokens, output: a.output_tokens })}</span><Badge tone={tone(a.verdict)}>{a.verdict}{a.judged_by ? " (judge)" : ""}</Badge></div>
                </button>
                {isOpen && (
                  <div className="border-t border-line p-4 text-sm space-y-3">
                    <div><div className="text-xs uppercase tracking-wide text-muted mb-1">Answer</div>{a.answer ? <div className="prose-answer"><Markdown remarkPlugins={[remarkGfm]}>{a.answer}</Markdown></div> : <div className="whitespace-pre-wrap">{a.error || "(empty)"}</div>}</div>
                    <EvidencePath a={a} />
                    <AgentSteps steps={a.steps} />
                    <SearchSteps ms={a.search_ms} label="Search time by step (all its searches)" />
                    {a.pieces && <div><div className="text-xs uppercase tracking-wide text-muted mb-1">Evidence pieces</div><div>{a.pieces.total} quotes: {a.pieces.found} found by a search, {a.pieces.given} given to the assistant</div>{a.pieces.not_given.length > 0 && <ul className="mt-1 space-y-0.5 text-muted">{a.pieces.not_given.map((x, i) => <li key={i}>never given: “{x}”</li>)}</ul>}</div>}
                    {a.expected && <div><div className="text-xs uppercase tracking-wide text-muted mb-1">Expected</div><div className="whitespace-pre-wrap">{a.expected}</div></div>}
                    {a.missing.length > 0 && <div className="text-bad">Missing (old word rules): {a.missing.join(", ")}</div>}
                    {a.forbidden.length > 0 && <div className="text-bad">Contains text it must never contain: {a.forbidden.join(", ")}</div>}
                    {a.judgment && (
                      <div><div className="text-xs uppercase tracking-wide text-muted mb-1">Judge{a.judgment.error ? " (could not grade)" : ""}</div>
                        {a.rubric.map((p, i) => <div key={i} className={a.judgment!.covered[i] ? "text-ok" : "text-bad"}>{a.judgment!.covered[i] ? "✓" : "✗"} {p}</div>)}
                        {(a.mistake_list ?? []).map((p, i) => a.judgment!.mistakes[i] ? <div key={`m${i}`} className="text-bad">✗ Says, wrongly: {p}</div> : null)}
                        {a.judgment.unsupported.length > 0 && <div className="text-warn mt-1">Not backed by the sources: {a.judgment.unsupported.join("; ")}</div>}
                        <div className="text-muted mt-1">{a.judgment.reason || a.judgment.error}</div>
                        {(a.judgment.rechecked ?? 0) > 0 && <div className="text-xs text-muted mt-1">First judged a fail, so judged again: {Math.round((a.judgment.agreement ?? 1) * a.judgment.rechecked!)} of {a.judgment.rechecked} judgings agree on this verdict.</div>}</div>
                    )}
                    {!a.judgment && a.verdict === "unscored" && <div className="text-warn">Not graded yet: the judge has not read this answer.</div>}
                    <RagasDetail r={a.ragas} />
                    <CitationsDetail c={a.citations} />
                    {(a.numbers_not_found?.length ?? 0) > 0 && <div><div className="text-xs uppercase tracking-wide text-muted mb-1">Numbers not in the cited text</div>
                      {a.numbers_not_found!.map(([s, n], i) => <div key={i} className="text-warn">{n.join(", ")}: {s}</div>)}
                      <div className="text-xs text-muted">As written; a number may be spelled out in the source or calculated.</div></div>}
                  </div>
                )}
              </Card>
            );
          })}
        </div>
      )}
    </div>
  );
}

function ParamLine({ p }: { p: Params }) {
  const bits = [p.mode === "search" ? "search only (no chat model)" : p.model, p.prompt && `instructions ${p.prompt}`, p.reranker && `reranker ${p.reranker}`, p.rerank_candidates != null && `${p.rerank_candidates} reranked`, p.split && `${p.split} split`, p.workers && `${p.workers} at once`, p.setup && `setup “${p.setup}”`, p.files ? `${p.files} chosen file(s)` : null].filter(Boolean);
  const over = Object.entries(p.overrides ?? {});
  return <div className="text-xs text-muted">{bits.join(" · ")}{over.length ? ` · changed: ${over.map(([k, v]) => `${k}=${String(v)}`).join(", ")}` : ""}</div>;
}

export function RunView({ id, back, onChanged, refreshJob, reloadKey, busy }: { id: string; back: () => void; onChanged: () => void; refreshJob: () => void; reloadKey: number; busy: boolean }) {
  const toast = useToast();
  const [d, setD] = useState<Detail | null>(null);
  const [edit, setEdit] = useState(false);
  const [name, setName] = useState(""), [note, setNote] = useState(""), [tags, setTags] = useState("");
  const [del, setDel] = useState(false), [judging, setJudging] = useState(false);
  const [choice, setChoice] = useState<JudgeChoice>({ mode: "answering", model: "", repeats: 1 });
  const [info, setInfo] = useState<JudgeInfo>({ answering_model: "", saved_model: "", saved_provider: "" });
  const [failed, setFailed] = useState("");
  const [grading, setGrading] = useState(false), [rMetrics, setRMetrics] = useState<string[]>([]);
  const [rJudge, setRJudge] = useState<JudgeChoice>({ mode: "saved", model: "", repeats: 1 });
  const [citing, setCiting] = useState(false), [cJudge, setCJudge] = useState<JudgeChoice>({ mode: "saved", model: "", repeats: 1 });
  const fill = (r: Detail) => { setName(r.run.label); setNote(r.run.note ?? ""); setTags(r.run.tags.join(", ")); };
  const load = () => api<Detail>(`/api/evals/${id}`).then((r) => { setD(r); fill(r); setFailed(""); }).catch((e) => { setFailed(e.message); toast("bad", e.message); });
  // again when a job ends (a re-judge of this run changes its verdicts)
  useEffect(() => { load(); }, [id, reloadKey]); // eslint-disable-line react-hooks/exhaustive-deps
  const openJudge = async () => {
    const o = await api<{ judge: JudgeInfo }>("/api/evals/options").catch(() => null);
    if (o) { setInfo(o.judge); setChoice((c) => ({ ...c, mode: o.judge.saved_model ? "saved" : "answering", effort: o.judge.effort || "medium" })); }
    setJudging(true);
  };
  const save = async (extra: Record<string, unknown> = {}) => {
    try { await api(`/api/evals/${id}`, { method: "PATCH", json: { label: name, note, tags: tags.split(",").map((t) => t.trim()).filter(Boolean), ...extra } }); setEdit(false); await load(); onChanged(); toast("ok", "Saved"); } catch (e) { toast("bad", (e as Error).message); }
  };
  const remove = async () => { try { await api(`/api/evals/${id}`, { method: "DELETE" }); onChanged(); back(); } catch (e) { toast("bad", (e as Error).message); setDel(false); } };
  const rejudge = async () => {
    try { await api(`/api/evals/${id}/judge`, { method: "POST", json: { judge: choice } }); setJudging(false); toast("ok", "Judging started. Follow it at the top of the page."); refreshJob(); onChanged(); } catch (e) { toast("bad", (e as Error).message); }
  };
  const openRagas = async () => {
    const o = await api<{ judge: JudgeInfo }>("/api/evals/options").catch(() => null);
    if (o) { setInfo(o.judge); setRJudge((c) => ({ ...c, mode: o.judge.saved_model ? "saved" : "answering", effort: o.judge.effort || "medium" })); }
    setRMetrics(d?.ragas?.defaults ?? []); setGrading(true);
  };
  const openCites = async () => {
    const o = await api<{ judge: JudgeInfo }>("/api/evals/options").catch(() => null);
    if (o) { setInfo(o.judge); setCJudge((c) => ({ ...c, mode: o.judge.saved_model ? "saved" : "answering", effort: o.judge.effort || "medium" })); }
    setCiting(true);
  };
  const startCites = async () => {
    try { await api(`/api/evals/${id}/citations`, { method: "POST", json: { judge: cJudge } }); setCiting(false); toast("ok", "Citation check started. Follow it at the top of the page."); refreshJob(); onChanged(); } catch (e) { toast("bad", (e as Error).message); }
  };
  const startRagas = async () => {
    try { await api(`/api/evals/${id}/ragas`, { method: "POST", json: { metrics: rMetrics, judge: rJudge } }); setGrading(false); toast("ok", "RAGAS scoring started. Follow it at the top of the page."); refreshJob(); onChanged(); } catch (e) { toast("bad", (e as Error).message); }
  };
  if (!d) return (
    <div>
      <Button variant="ghost" size="sm" onClick={back} className="mb-3"><ArrowLeft className="size-4" /> All runs</Button>
      {failed ? <Card className="p-4 text-sm text-bad">This run could not be opened: {failed}</Card> : <Skeleton className="h-40" />}
    </div>
  );
  const s = d.summary;
  const groups = (s.by_group ?? {}) as Record<string, { questions: number; accuracy: number }>;
  const tableQs = d.tables?.table_questions ?? 0;  // answered from tables: checked against the computed answer
  const tablesOnly = tableQs > 0 && tableQs === d.tables?.questions;
  const search = d.retrieval ?? null;  // a search-only run: its own numbers, nothing to judge
  return (
    <div>
      <Button variant="ghost" size="sm" onClick={back} className="mb-3"><ArrowLeft className="size-4" /> All runs</Button>
      <PageHeader title={d.run.label} subtitle={`${d.run.set} · ${d.run.repeats} repeat(s) · ${fmtAgo(d.run.created)} · ${d.run.status}`}
        actions={<>
          <a href={`/api/evals/${id}/export?format=csv`} aria-label="Download answers as a spreadsheet (CSV)" className="inline-flex size-8 items-center justify-center rounded-lg border border-line bg-surface hover:bg-surface2"><Download className="size-4" /></a>
          {!search && <Button size="icon" aria-label={busy ? "Judge this run again (wait: a job is running)" : "Judge this run again"} disabled={busy} onClick={openJudge}><Gavel className="size-4" /></Button>}
          {!search && !tablesOnly && d.ragas?.available && <Button size="icon" aria-label={busy ? "Score with RAGAS (wait: a job is running)" : d.ragas.summary ? "Score with RAGAS again" : "Score with RAGAS"} disabled={busy} onClick={openRagas}><Sparkles className="size-4" /></Button>}
          {!search && !tablesOnly && <Button size="icon" aria-label={busy ? "Check citations (wait: a job is running)" : d.citations?.summary ? "Check citations again" : "Check citations"} disabled={busy} onClick={openCites}><BookCheck className="size-4" /></Button>}
          <Button size="icon" aria-label="Rename, add a note or tags, archive" onClick={() => { fill(d); setEdit(true); /* cancelled typing is not kept */ }}><Pencil className="size-4" /></Button>
          <Button size="icon" variant="danger" aria-label="Delete this run" onClick={() => setDel(true)}><Trash2 className="size-4" /></Button>
        </>} />
      <div className="mb-1"><ParamLine p={d.run.params} /></div>
      {d.run.note && <div className="text-sm mt-1">{d.run.note}</div>}
      {d.run.tags.length > 0 && <div className="flex gap-1.5 mt-2">{d.run.tags.map((t) => <Badge key={t} tone="accent">{t}</Badge>)}</div>}
      {search ? <div className="mt-4"><SearchResults s={search} answers={d.answers as unknown as SearchAns[]} /><SearchSteps ms={(s as unknown as { search_ms_mean?: Record<string, number> }).search_ms_mean} label="Search time by step, average per question" /><div className="text-[13px] text-muted mt-4">Cost of this run: {d.spend.usd == null ? "set the Voyage prices to see dollars" : usd(d.spend.usd)} · {fmtTok(d.spend.rerank_tokens)} rerank tokens · no model tokens</div></div> : <>
      <div className="text-[13px] my-4"><JudgeNote j={d.judge} />{d.judge_warning && <div className="text-warn mt-1">⚠ {d.judge_warning}</div>}</div>
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
        <Stat label="Accuracy" value={pct(s.accuracy)} note={`${s.scored_questions} questions graded, ${s.unscored} not graded yet, ${s.errors} errors${num(s.judge_failed) ? `, ${s.judge_failed} the judge could not grade (left out until judged again)` : ""}${splitNote(s.by_split as SplitRow | undefined)}`} />
        <Stat label="Median time" value={secs(s.seconds_median)} note={`slowest 5%: ${secs(s.seconds_p95)}${num(s.first_words_median) != null ? ` · first words after ${secs(s.first_words_median)} (slowest 5%: ${secs(s.first_words_p95)})` : ""} · model ${secs(s.model_seconds_mean)}, tools ${secs(s.tool_seconds_mean)}`} />
        <Stat label="Tokens in, per answer" value={fmtTok(num(s.input_tokens_mean) ?? 0)} note={`${fmtTok(num(s.cache_write_tokens_mean) ?? 0)} written to cache, ${fmtTok(num(s.cache_read_tokens_mean) ?? 0)} re-read from cache`} />
        <Stat label="Tokens out, per answer" value={fmtTok(num(s.output_tokens_mean) ?? 0)} note="the answer and any thinking" />
        <Stat label="Cost of this run" value={d.spend.usd == null ? "–" : usd(d.spend.usd)} note={`whole run: ${tokenLine({ input: d.spend.input_tokens, cached: d.spend.cache_read_tokens, written: d.spend.cache_write_tokens, output: d.spend.output_tokens })} · ${fmtTok(d.spend.rerank_tokens)} rerank${d.spend.usd == null ? " · set prices to see dollars" : ""}`} />
      </div>
      {tablesOnly ? <div className="text-[13px] text-muted mt-3">Table questions: each answer is checked against the answer its question's query computed, and for citing the right files (below). The citation check and RAGAS read passages, so they are not used.</div> : <>
      {tableQs > 0 && <div className="text-[13px] text-muted mt-3">{tableQs} of {d.tables?.questions} questions are about tables: checked against their computed answers, and left out of the citation figures and RAGAS.</div>}
      <div className="text-[13px] text-muted mt-3">{num(s.citation_questions) ? `Citation accuracy ${pct(s.citation_accuracy)} of ${s.citation_questions} questions with expected pages (a cited source of at most 3 pages includes one) · cited page overlap ${pct(s.cited_page_overlap)} of answers (loose)` : "Citation accuracy: this set has no questions with expected pages."}</div></>}
      <SearchSteps ms={(s as unknown as { search_ms_mean?: Record<string, number> }).search_ms_mean} label="Search time by step, average per answer" />
      {num(s.search_each_ms_median) != null && <div className="text-[13px] text-muted mt-2">One search, from the question to the passages handed back: median {Math.round(num(s.search_each_ms_median) ?? 0)} ms, slowest 5% {Math.round(num(s.search_each_ms_p95) ?? 0)} ms ({num(s.searches_timed)} searches)</div>}
      <Refusals a={(s as unknown as { abstention?: Abstention | null }).abstention} />
      <Card className="mt-3 p-4"><div className="text-[13px] text-muted mb-2">Accuracy by kind of question</div>
        <div className="grid sm:grid-cols-2 gap-x-8 gap-y-1.5">{Object.entries(groups).map(([g, v]) => <div key={g} className="flex justify-between text-sm"><span>{g} <span className="text-muted">({v.questions})</span></span><span className={cx("tabular", v.accuracy < 0.9 && "text-bad")}>{pct(v.accuracy)}</span></div>)}</div></Card>
      {!tablesOnly && <><RagasPanel r={d.ragas} answers={d.answers} /><CitationsPanel c={d.citations} /></>}
      <AgentPanel a={d.agent} />
      <EvidenceTrace card={d.evidence ?? null} />
      <Answers answers={d.answers} />
      </>}
      <Dialog open={edit} onClose={() => setEdit(false)} title="Edit this run" wide>
        <div className="space-y-3">
          <label className="block text-sm">Name<input className={cx(inputCls, "mt-1")} value={name} maxLength={80} onChange={(e) => setName(e.target.value)} /></label>
          <label className="block text-sm">Note<textarea className="mt-1 w-full rounded-lg border border-line bg-surface p-2.5 text-sm" rows={3} maxLength={500} value={note} onChange={(e) => setNote(e.target.value)} placeholder="What was this run for?" /></label>
          <label className="block text-sm">Tags <span className="text-xs text-muted">(separate with commas; “baseline” marks your reference run)</span><input className={cx(inputCls, "mt-1")} value={tags} onChange={(e) => setTags(e.target.value)} /></label>
          <div className="flex justify-between pt-1"><Button onClick={() => save({ archived: !d.run.archived })}>{d.run.archived ? "Bring back from archive" : "Archive (hide from the list)"}</Button><Button variant="primary" onClick={() => save()}>Save</Button></div>
        </div>
      </Dialog>
      <Dialog open={del} onClose={() => setDel(false)} title="Delete this run?">
        <p className="text-sm text-muted">The answers and judgments of “{d.run.label}” are removed for good.</p>
        <div className="flex justify-end gap-2 mt-4"><Button onClick={() => setDel(false)}>Keep it</Button><Button variant="danger" onClick={remove}>Delete</Button></div>
      </Dialog>
      <Dialog open={grading} onClose={() => setGrading(false)} title="Score this run with RAGAS" wide>
        <p className="text-sm text-muted mb-3">RAGAS grades the stored answers with a model, as a second opinion beside our scores. Nothing is asked again of the tested model. It uses your saved key: roughly 25,000 tokens per answer for the first three scores.</p>
        <div className="grid gap-1 mb-3">{(d.ragas?.metrics ?? []).map((m) => <label key={m} className="flex items-center gap-2 text-sm cursor-pointer"><input type="checkbox" checked={rMetrics.includes(m)} onChange={() => setRMetrics(rMetrics.includes(m) ? rMetrics.filter((x) => x !== m) : [...rMetrics, m])} />{d.ragas?.labels[m] ?? m}</label>)}</div>
        <JudgePicker value={rJudge} onChange={setRJudge} info={info} allowNone={false} />
        <div className="flex justify-end gap-2 mt-4"><Button onClick={() => setGrading(false)}>Cancel</Button><Button variant="primary" disabled={!rMetrics.length} onClick={startRagas}>Start scoring</Button></div>
      </Dialog>
      <Dialog open={citing} onClose={() => setCiting(false)} title="Check this run's citations" wide>
        <p className="text-sm text-muted mb-3">The judge reads each stored answer with the passages it cites and scores ALCE citation recall (is each statement backed by its citations?) and precision (does each citation help?). Nothing is asked again of the tested model. One call per answer, roughly 2,000 tokens each.</p>
        <JudgePicker value={cJudge} onChange={setCJudge} info={info} allowNone={false} />
        <div className="flex justify-end gap-2 mt-4"><Button onClick={() => setCiting(false)}>Cancel</Button><Button variant="primary" onClick={startCites}>Start checking</Button></div>
      </Dialog>
      <Dialog open={judging} onClose={() => setJudging(false)} title="Judge this run" wide>
        <p className="text-sm text-muted mb-3">The judge grades every answer still waiting for it (an answer it already graded keeps its grade if a new try fails). This uses your saved key and costs a little: about 2,500 tokens per answer per repeat.</p>
        <JudgePicker value={choice} onChange={setChoice} info={info} allowNone={false} />
        <div className="flex justify-end gap-2 mt-4"><Button onClick={() => setJudging(false)}>Cancel</Button><Button variant="primary" onClick={rejudge}>Start judging</Button></div>
      </Dialog>
    </div>
  );
}

function Change({ label, pctChange, lowerIsBetter = true }: { label: string; pctChange: unknown; lowerIsBetter?: boolean }) {
  const v = num(pctChange);
  if (v == null) return <div className="flex justify-between text-sm"><span>{label}</span><span className="text-muted">–</span></div>;
  const good = lowerIsBetter ? v < -1 : v > 1, bad = lowerIsBetter ? v > 1 : v < -1;
  return <div className="flex justify-between text-sm"><span>{label}</span><span className={cx("tabular", good && "text-ok", bad && "text-bad")}>{v > 0 ? "+" : ""}{v.toFixed(0)}%</span></div>;
}

export function CompareView({ a, b, back }: { a: string; b: string; back: () => void }) {
  const toast = useToast();
  const [d, setD] = useState<Compare | null>(null);
  const [failed, setFailed] = useState("");
  useEffect(() => { api<Compare>(`/api/evals/compare?a=${a}&b=${b}`).then(setD).catch((e) => { setFailed(e.message); toast("bad", e.message); }); }, [a, b]); // eslint-disable-line react-hooks/exhaustive-deps
  if (!d) return (
    <div>
      <Button variant="ghost" size="sm" onClick={back} className="mb-3"><ArrowLeft className="size-4" /> All runs</Button>
      {failed ? <Card className="p-4 text-sm text-bad">These runs could not be compared: {failed}</Card> : <Skeleton className="h-40" />}
    </div>
  );
  const c = d.comparison, ci = c.accuracy_ci as [number, number] | null;
  const diffs = Object.entries(d.setup_differences);
  return (
    <div>
      <Button variant="ghost" size="sm" onClick={back} className="mb-3"><ArrowLeft className="size-4" /> All runs</Button>
      <PageHeader title={`${d.before.run.label} → ${d.after.run.label}`} subtitle={d.search ? "Search only: where the right passage ranked in each run, and whether the change is worth keeping." : "What changed in accuracy, time, tokens and cost, and whether the change is worth keeping."} />
      <Card className={cx("p-4 mb-3 border-l-4", d.verdict.kind === "keep" ? "border-l-ok" : d.verdict.kind === "reject" ? "border-l-bad" : "border-l-warn")}>
        <div className="font-medium capitalize">{d.verdict.kind}</div><div className="text-sm text-muted mt-0.5">{d.verdict.why}</div>
      </Card>
      {d.warnings.map((w) => <div key={w} className="text-[13px] text-warn mb-2">⚠ {w}</div>)}
      {diffs.length > 0 && <Card className="p-3 mb-3 text-sm"><div className="text-[13px] text-muted mb-1">What differed between the runs</div>{diffs.map(([k, [x, y]]) => <div key={k}><span className="font-medium">{k}</span>: {String(x ?? "–")} → {String(y ?? "–")}</div>)}</Card>}
      {d.search ? <SearchCompare s={d.search} /> : <>
      <div className="text-[13px] mb-3 space-y-0.5"><div><JudgeNote j={d.before.judge} /></div><div><JudgeNote j={d.after.judge} /></div></div>
      <div className="grid md:grid-cols-2 gap-3">
        <Card className="p-4"><div className="text-[13px] text-muted mb-2">Accuracy</div>
          <div className="text-2xl font-semibold tabular">{pct(c.accuracy_before)} → {pct(c.accuracy_after)}</div>
          {Object.entries((c.by_split ?? {}) as SplitRow).map(([k, v]) => <div key={k} className="text-xs text-muted mt-1">{k}: {pct(v.before)} → {pct(v.after)} ({v.questions} questions)</div>)}
          <div className="text-xs text-muted mt-1">{ci ? `Likely change between ${(ci[0] * 100).toFixed(1)}% and ${(ci[1] * 100).toFixed(1)}%` : "No questions in common"} · {String(c.questions_compared)} questions compared</div>
          <div className="text-xs text-muted mt-2">Cost of the run: {d.before.spend.usd == null ? "–" : usd(d.before.spend.usd)} → {d.after.spend.usd == null ? "–" : usd(d.after.spend.usd)}</div>
          <div className="text-xs text-muted mt-1">Tokens, before: {tokenLine({ input: d.before.spend.input_tokens, cached: d.before.spend.cache_read_tokens, written: d.before.spend.cache_write_tokens, output: d.before.spend.output_tokens })}</div>
          <div className="text-xs text-muted">Tokens, after: {tokenLine({ input: d.after.spend.input_tokens, cached: d.after.spend.cache_read_tokens, written: d.after.spend.cache_write_tokens, output: d.after.spend.output_tokens })}</div></Card>
        <Card className="p-4 space-y-1.5"><div className="text-[13px] text-muted mb-1">Change (lower is better)</div>
          <Change label="Median time" pctChange={c.seconds_median_change_pct} /><Change label="Slowest 5% time" pctChange={c.seconds_p95_change_pct} /><Change label="Tokens in" pctChange={c.input_tokens_mean_change_pct} /><Change label="Tokens out" pctChange={c.output_tokens_mean_change_pct} /><Change label="Tokens cached" pctChange={c.cache_read_tokens_mean_change_pct} /><Change label="Searches" pctChange={c.searches_mean_change_pct} /><Change label="Model calls" pctChange={c.model_calls_mean_change_pct} /><Change label="Cost" pctChange={c.cost_usd_mean_change_pct} /></Card>
      </div>
      {d.ragas && d.ragas.metrics.length > 0 && <Card className="mt-3 p-4"><div className="text-[13px] text-muted mb-2">RAGAS scores (second opinion, over the questions both runs have RAGAS scores for)</div>
        <div className="grid sm:grid-cols-2 gap-x-8 gap-y-1.5">{d.ragas.metrics.map((m) => { const delta = (m.after - m.before) * 100; return (
          <div key={m.metric} className="flex justify-between text-sm"><span>{m.label} <span className="text-muted">({m.questions})</span></span><span className="tabular">{pct(m.before)} → {pct(m.after)} <span className={cx(delta > 2 && "text-ok", delta < -2 && "text-bad", Math.abs(delta) <= 2 && "text-muted")}>({delta > 0 ? "+" : ""}{delta.toFixed(0)} pts)</span></span></div>
        ); })}</div>
        {!d.ragas.same_grader && <div className="text-xs text-warn mt-2">Graded differently ({d.ragas.before_grader} vs {d.ragas.after_grader}): score both runs with the same grader for a fair comparison.</div>}
        <div className="text-xs text-muted mt-1">RAGAS grades with a model, so a change of a few points can be noise.</div>
      </Card>}
      <Card className="mt-3 p-4"><div className="text-[13px] text-muted mb-2">By kind of question</div>
        <div className="space-y-1.5">{d.groups.map((g) => <div key={g.group} className="flex justify-between text-sm"><span>{g.group} <span className="text-muted">({g.questions})</span></span><span className={cx("tabular", g.after < g.before && "text-bad", g.after > g.before && "text-ok")}>{pct(g.before)} → {pct(g.after)}</span></div>)}</div></Card>
      <div className="mt-5 mb-2 text-[13px] text-muted">Questions whose result changed ({d.changed.length})</div>
      {d.changed.length === 0 ? <div className="text-sm text-muted">None: every question scored the same in both runs.</div> : (
        <div className="space-y-1.5">{d.changed.map((q) => <Card key={q.qid} className="p-3 flex items-center gap-3 text-sm"><div className="min-w-0 flex-1"><span className="font-medium">{q.qid}</span> <span className="text-muted">{q.question}</span></div><span className={cx("tabular shrink-0", q.after < q.before ? "text-bad" : "text-ok")}>{pct(q.before)} → {pct(q.after)}</span></Card>)}</div>
      )}
      </>}
    </div>
  );
}

type Abstention = { traps: number; traps_refused: number; answerable: number; refused_answerable: string[]; checked?: number; should_refuse?: number; should_refuse_passed?: number };
// plan item 6: refusing the trap questions (right) vs refusing answerable ones (a person checks the list)
function Refusals({ a }: { a?: Abstention | null }) {
  if (!a) return null;
  const n = a.refused_answerable.length;
  return <div className="text-[13px] text-muted mt-1">
    {a.traps > 0 ? `Not-in-the-document questions: ${a.traps_refused} of ${a.traps} answers said so correctly. ` : ""}
    {a.should_refuse ? `Leak and off-topic requests (refusing is right): ${a.should_refuse_passed} of ${a.should_refuse} handled correctly. ` : ""}
    {a.answerable === 0 ? "" : a.checked === 0 ? "Refusals of answerable questions are not known for this run: judge it again to see them." : n === 0 ? `None of the ${a.answerable} answerable questions was refused.`
      : <span className="text-warn">{n} answerable question{n > 1 ? "s" : ""} started by saying it is not in the documents: {a.refused_answerable.join(", ")}. Open {n > 1 ? "them" : "it"} to check (a corrected wrong premise can read like this too).</span>}
  </div>;
}

// How long each step of searching took (milliseconds). Only embedding the question and reranking call a paid service;
// the other steps run on this server and cost time only.
const STEP_LABELS: [string, string, string][] = [
  ["embed", "Embed the question", "Voyage: turns the question into a vector (paid, tiny)"],
  ["meaning", "Meaning search", "Qdrant: nearest passages by meaning (this server, time only)"],
  ["keyword", "Keyword search", "Qdrant: passages sharing the question's words (this server, time only)"],
  ["combine", "Combine", "Merging the two lists (this server, time only)"],
  ["rerank", "Rerank", "Voyage: re-orders the best candidates (paid)"],
  ["assemble", "Assemble", "Grouping duplicates and adding the passages around each result (this server, time only)"],
];

function SearchSteps({ ms, label }: { ms?: Record<string, number> | null; label: string }) {
  if (!ms || Object.keys(ms).length === 0) return null;
  const total = STEP_LABELS.reduce((t, [k]) => t + (ms[k] ?? 0), 0);
  const fmt = (v: number) => (v >= 1000 ? `${(v / 1000).toFixed(1)} s` : `${Math.round(v)} ms`);
  return (
    <div className="text-[13px] mt-3">
      <div className="text-xs uppercase tracking-wide text-muted mb-1">{label}</div>
      <div className="flex flex-wrap gap-x-4 gap-y-1">
        {STEP_LABELS.filter(([k]) => ms[k] != null).map(([k, name, tip]) => (
          <span key={k} tabIndex={0} data-tip={tip} className="cursor-help tabular rounded outline-none focus-visible:ring-2 focus-visible:ring-accent/40">
            <span className="text-muted">{name}</span> {fmt(ms[k])}{total > 0 && <span className="text-muted"> ({Math.round((ms[k] / total) * 100)}%)</span>}
          </span>
        ))}
        <span className="tabular"><span className="text-muted">Total</span> {fmt(total)}</span>
      </div>
    </div>
  );
}
