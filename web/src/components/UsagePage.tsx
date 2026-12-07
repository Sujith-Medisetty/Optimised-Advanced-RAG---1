import { motion } from "motion/react";
import { useEffect, useState } from "react";
import { api } from "../api";
import type { Me, Stats, UsageTotals } from "../types";
import { Card, PageHeader, Segmented, Skeleton, cx, ease, fmtCost, fmtNum, useToast } from "../ui";

function Big({ label, value, note, i }: { label: string; value: string; note?: string; i: number }) {
  return (
    <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ ...ease, delay: i * 0.05 }}>
      <Card className="p-5 h-full"><div className="text-[13px] text-muted">{label}</div><div className="text-[2rem] leading-none font-semibold tracking-tight tabular mt-2.5">{value}</div>{note && <div className="text-xs text-muted mt-2.5 leading-snug">{note}</div>}</Card>
    </motion.div>
  );
}

function Numbers({ u }: { u: UsageTotals }) {
  const tokens = u.input_tokens + u.output_tokens;
  const avg = u.answers ? `${(u.seconds / u.answers).toFixed(1)} s` : "–";
  return (
    <>
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <Big i={0} label="Questions answered" value={fmtNum(u.answers)} />
        <Big i={1} label="Typical answer time" value={avg} note={u.answers ? `${(u.tool_calls / u.answers).toFixed(1)} lookups per answer` : "Ask something in chat"} />
        <Big i={2} label="Tokens used" value={fmtNum(tokens)} note={u.cache_read_tokens ? `${fmtNum(u.cache_read_tokens)} were served from cache, which is cheaper` : "Text the model read and wrote"} />
        <Big i={3} label="Estimated cost" value={u.cost_usd || u.voyage_cost_usd ? (fmtCost(u.cost_usd + (u.voyage_cost_usd ?? 0)) ?? "–") : "–"} note={u.cost_usd || u.voyage_cost_usd ? (u.voyage_cost_usd ? `model ${fmtCost(u.cost_usd) ?? "–"} + Voyage ${fmtCost(u.voyage_cost_usd)}` : "The model only. Set the Voyage prices (admin, Settings) to include search.") : "Set your model prices in Settings to see cost"} />
      </div>
      {tokens > 0 && (
        <Card className="mt-3 p-5">
          <div className="flex justify-between text-[13px]"><span className="text-muted">Tokens: read vs written</span><span className="tabular text-muted">{fmtNum(u.input_tokens)} read · {fmtNum(u.output_tokens)} written</span></div>
          <div className="mt-3 flex h-2.5 rounded-full overflow-hidden bg-surface2 gap-px"><motion.div className="bg-accent" initial={{ width: 0 }} animate={{ width: `${(u.input_tokens / tokens) * 100}%` }} transition={{ duration: 0.6 }} /><motion.div className="bg-ok" initial={{ width: 0 }} animate={{ width: `${(u.output_tokens / tokens) * 100}%` }} transition={{ duration: 0.6 }} /></div>
        </Card>
      )}
    </>
  );
}

export function UsagePage({ me }: { me: Me }) {
  const toast = useToast();
  const [s, setS] = useState<Stats | null>(null);
  const [who, setWho] = useState<"me" | "all">("me");
  useEffect(() => { api<Stats>("/api/stats").then(setS).catch((e) => toast("bad", e.message)); }, []); // eslint-disable-line react-hooks/exhaustive-deps
  const admin = me.user.role === "admin";
  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-4xl px-4 sm:px-8 py-8">
        <PageHeader title="Usage" subtitle={me.llm ? `How much the assistant has been used. Answers are written by ${me.model}.` : "No language model is connected yet, so chat cannot answer and nothing is counted."}
          actions={admin ? <Segmented label="Whose usage" value={who} onChange={setWho} items={[{ id: "me", label: "Mine" }, { id: "all", label: "Everyone" }]} /> : undefined} />
        {!s ? <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">{[0, 1, 2, 3].map((i) => <Skeleton key={i} className={cx("h-[116px]")} />)}</div> : <Numbers u={who === "all" && s.everyone ? s.everyone : s.mine} />}
      </div>
    </div>
  );
}
