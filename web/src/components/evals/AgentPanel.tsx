// How the assistant worked (eval/agent_metrics.py): steps per answer, repeated calls, searches that brought nothing
// new, failed calls, the lookup limit, answers given without looking anything up, and the right tool on table
// questions. Per answer: its tool calls in order.
import { Card } from "../../ui";
import { usd } from "./shared";

export type AgentRun = {
  answers: number; steps: { median: number; p95: number; max: number }; tools: Record<string, number> | null; inputs_kept: number;
  repeated: { answers: number; calls: number; qids: string[] } | null; failed: { calls: number; qids: string[] } | null;
  nothing_new: { searches: number; of: number }; lookup_limit: string[]; no_lookup: string[];
  right_tool: { used: number; of: number; missed: string[] } | null; right_files: { cited: number; of: number; wrong: string[] } | null; cost_per_answer: number | null;
};
export type AgentStep = { tool: string; args: string; ok: boolean; input?: string; error?: string };

/** A step's whole input for reading: a query's SQL as written, anything else as indented JSON. */
function wholeInput(input: string): string {
  try {
    const v = JSON.parse(input) as Record<string, unknown>;
    if (typeof v.sql === "string") {
      const on = v.files ?? v.path;
      return `${on ? `-- ${Array.isArray(on) ? on.join(", ") : String(on)}\n` : ""}${v.sql}`;
    }
    return JSON.stringify(v, null, 2);
  } catch { return input; }  // cut at its size limit: shown as kept
}

const NOT_KEPT = "not recorded: this run was made before each call's input was kept (13 Dec 2026)";

function Row({ label, value, tip, bad }: { label: string; value: string; tip: string; bad?: boolean }) {
  return <div className="flex justify-between gap-4" data-tip={tip}><span>{label}</span><span className={bad ? "tabular text-warn" : "tabular"}>{value}</span></div>;
}

function which(qids: string[]): string {
  return qids.length ? `: ${qids.slice(0, 8).join(", ")}${qids.length > 8 ? ` and ${qids.length - 8} more` : ""}` : "";
}

export function AgentPanel({ a }: { a: AgentRun | null | undefined }) {
  if (!a) return null;
  return (
    <Card className="mt-3 p-4">
      <div className="text-[13px] text-muted mb-2">How the assistant worked, over {a.answers} answers</div>
      <div className="grid sm:grid-cols-2 gap-x-8 gap-y-1.5 text-sm">
        <Row label="Steps per answer" value={`${a.steps.median} middle · ${a.steps.p95} slowest 5% · ${a.steps.max} most`} tip="Tool calls per answer: searches, reads and table queries." />
        <Row label="Searches that brought nothing new" value={`${a.nothing_new.searches} of ${a.nothing_new.of}`} bad={a.nothing_new.of > 0 && a.nothing_new.searches / a.nothing_new.of > 0.1} tip="Searches whose passages had all come back from an earlier search in the same answer: wasted steps." />
        <Row label="Repeated identical calls" value={a.repeated ? `${a.repeated.calls} in ${a.repeated.answers} answers` : "–"} bad={(a.repeated?.calls ?? 0) > 0} tip={a.repeated ? "Calls that asked exactly what an earlier call in the same answer asked: a sign of a loop." : NOT_KEPT} />
        <Row label="Failed tool calls" value={a.failed ? String(a.failed.calls) : "–"} bad={(a.failed?.calls ?? 0) > 0} tip={a.failed ? "Calls that returned an error, such as bad SQL or a file it cannot open." : NOT_KEPT} />
        <Row label="Used every lookup allowed" value={String(a.lookup_limit.length)} bad={a.lookup_limit.length > 0} tip="Answers that reached the lookup limit and were told to answer with what they had." />
        <Row label="Answered without looking anything up" value={String(a.no_lookup.length)} tip="Right for refusals and off-topic requests. For a question about the documents, the answer did not come from them." />
        {a.right_tool && <Row label="Table questions answered with a table tool" value={`${a.right_tool.used} of ${a.right_tool.of}`} bad={a.right_tool.used < a.right_tool.of} tip="A table question should be answered by a query over the table, not from passages about it." />}
        {a.right_files && <Row label="Table answers citing the right file" value={`${a.right_files.cited} of ${a.right_files.of}`} bad={a.right_files.cited < a.right_files.of} tip="The answer's sources include every spreadsheet its question names (a worksheet counts as its workbook). Counted for questions that name their files and expect an answer." />}
        <Row label="Cost per answer" value={a.cost_per_answer == null ? "–" : usd(a.cost_per_answer)} tip="The model's cost per answer (set the model's prices in Settings to see dollars)." />
      </div>
      <div className="text-xs text-muted mt-2 space-y-0.5">
        {a.tools && <div>Tools used: {Object.entries(a.tools).map(([t, n]) => `${t} ${n}`).join(" · ")}</div>}
        {!a.tools && <div>Tools used and repeated or failed calls: {NOT_KEPT}.</div>}
        {(a.repeated?.qids.length ?? 0) > 0 && <div className="text-warn">Repeated a call{which(a.repeated!.qids)}</div>}
        {(a.failed?.qids.length ?? 0) > 0 && <div className="text-warn">A call failed{which(a.failed!.qids)}</div>}
        {a.lookup_limit.length > 0 && <div className="text-warn">Used every lookup{which(a.lookup_limit)}</div>}
        {a.no_lookup.length > 0 && <div>Without looking anything up{which(a.no_lookup)}</div>}
        {(a.right_tool?.missed.length ?? 0) > 0 && <div className="text-warn">Table question without a table tool{which(a.right_tool!.missed)}</div>}
        {(a.right_files?.wrong.length ?? 0) > 0 && <div className="text-warn">Table answer not citing a file its question needs{which(a.right_files!.wrong)}</div>}
      </div>
    </Card>
  );
}

export function AgentSteps({ steps }: { steps: AgentStep[] | null | undefined }) {
  if (!steps?.length) return null;
  return (
    <div><div className="text-xs uppercase tracking-wide text-muted mb-1">Steps</div>
      <ol className="space-y-0.5">{steps.map((s, i) => (
        <li key={i} className={s.ok ? "" : "text-warn"}><span className="text-muted tabular">{i + 1}.</span> {s.tool} <span className="text-muted break-all">{s.args}</span>{s.ok ? "" : " (failed)"}
          {s.error && <div className="ml-5 break-all">Error: {s.error}</div>}
          {s.input && <details className="ml-5 text-fg"><summary className="text-muted cursor-pointer text-xs">Whole {s.tool.startsWith("query_") ? "query" : "input"}</summary><pre className="mt-1 whitespace-pre-wrap break-all text-xs bg-surface2 rounded-lg p-2">{wholeInput(s.input)}</pre></details>}
        </li>
      ))}</ol>
    </div>
  );
}
