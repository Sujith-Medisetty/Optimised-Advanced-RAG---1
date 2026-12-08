"""Plain-text reports of evaluation runs (the dashboard reads the same summaries)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from rag.eval.results import AnswerRecord, summarize, verdict


def pct(x: float | None) -> str:
    return "-" if x is None else f"{x:.1%}"


def change(x: float | None) -> str:
    return "n/a" if x is None else f"{x:+.0f}%"


def voyage_cost_text(s: dict[str, Any]) -> str:
    if s["voyage_cost_usd_mean"] is None:
        return " (give --voyage-rerank-price / --voyage-embed-price to see $)"
    return f", ${s['voyage_cost_usd_mean']:.5f}"


def format_summary(run: dict[str, Any], records: Sequence[AnswerRecord], show_failures: int = 10,
                   judge: str = "") -> str:
    s = summarize(records)
    voyage_cost = voyage_cost_text(s)
    fp = run["fingerprint"]
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(run["created"]))
    lines = [f"run {run['id']}  [{run['label']}]  {when}  status: {run['status']}"
             + (f" ({run['note']})" if run["note"] else ""),
             f"  set: {run['set']}  repeats: {run['repeats']}  model: {fp.get('model')}  prompt: {fp.get('prompt')}  "
             f"reranker: {fp.get('reranker')} x{fp.get('rerank_candidates')}  commit: {fp.get('commit')}",
             f"  accuracy: {pct(s['accuracy'])} on {s['scored_questions']} scored questions "
             f"({s['unscored']} unscored need a judge, {s['errors']} errors, {s['flaky_questions']} flaky)",
             f"  citation accuracy: {pct(s['citation_accuracy'])}",
             *([f"  {judge}"] if judge else []),
             f"  time: median {s['seconds_median']:.1f}s  slowest 5%: {s['seconds_p95']:.1f}s",
             f"  where the time goes: model {s['model_seconds_mean']:.1f}s, tools {s['tool_seconds_mean']:.1f}s "
             "(per answer, on average; 0 for runs made before this was recorded)",
             f"  per answer: {s['model_calls_mean']:.1f} model calls, {s['searches_mean']:.1f} searches, "
             f"{s['rerank_passages_mean']:.0f} passages reranked, {s['input_tokens_mean']:.0f} in / "
             f"{s['output_tokens_mean']:.0f} out tokens ({s['cache_read_tokens_mean']:.0f} read from cache)"
             + (f", model ${s['cost_usd_mean']:.4f}" if s["cost_usd_mean"] is not None
                else ", model cost: give --price-in / --price-out to see $"),
             f"  Voyage per answer: {s['rerank_tokens_mean']:.0f} rerank tokens, "
             f"{s['embed_tokens_mean']:.0f} embedding tokens" + voyage_cost]
    for g, v in s["by_group"].items():
        lines.append(f"    {g or '-':<14} {pct(v['accuracy']):>7}  ({v['questions']} questions)")
    bad = [r for r in records if r.verdict in ("fail", "error")][:show_failures]
    for r in bad:
        why = r.error or (f"missing {r.missing}" if r.missing else "") or (f"forbidden {r.forbidden}" if r.forbidden
                                                                            else "did not say it is absent")
        lines.append(f"  x {r.qid} (repeat {r.repeat}): {r.question[:70]}  -> {why}")
    return "\n".join(lines)


def format_compare(before: dict[str, Any], after: dict[str, Any], cmp: dict[str, Any]) -> str:
    kind, reason = verdict(cmp)
    ci = cmp["accuracy_ci"]
    rows = [f"before: {before['id']} [{before['label']}]    after: {after['id']} [{after['label']}]",
            f"  questions compared: {cmp['questions_compared']}",
            f"  accuracy: {pct(cmp['accuracy_before'])} -> {pct(cmp['accuracy_after'])}"
            + (f"  (change {cmp['accuracy_delta']:+.1%}, 95% range {ci[0]:+.1%} to {ci[1]:+.1%})" if ci else ""),
            f"  median time {change(cmp['seconds_median_change_pct'])}"
            f"   slowest 5% {change(cmp['seconds_p95_change_pct'])}",
            f"  tokens in {change(cmp['input_tokens_mean_change_pct'])}"
            f"   out {change(cmp['output_tokens_mean_change_pct'])}"
            f"   cached {change(cmp['cache_read_tokens_mean_change_pct'])}"
            f"   searches {change(cmp['searches_mean_change_pct'])}"
            f"   model calls {change(cmp['model_calls_mean_change_pct'])}   reranked passages "
            f"{change(cmp['rerank_passages_mean_change_pct'])}   cost {change(cmp['cost_usd_mean_change_pct'])}",
            f"  verdict: {kind.upper()}: {reason}"]
    return "\n".join(rows)
