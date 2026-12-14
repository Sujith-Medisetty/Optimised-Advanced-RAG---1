"""Plain-text reports of evaluation runs (the dashboard reads the same summaries)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from rag.eval.results import AnswerRecord, comparison_warnings, summarize, verdict
from rag.eval.trace import scorecard


def pct(x: float | None) -> str:
    return "-" if x is None else f"{x:.1%}"


def change(x: float | None) -> str:
    return "n/a" if x is None else f"{x:+.0f}%"


def voyage_cost_text(s: dict[str, Any]) -> str:
    if s["voyage_cost_usd_mean"] is None:
        return " (give --voyage-rerank-price / --voyage-embed-price to see $)"
    return f", ${s['voyage_cost_usd_mean']:.5f}"


def _judge_model(line: str) -> str:
    """The model in a judge line ("judge: model@effort|r1|p1 (...)")."""
    return line.removeprefix("judge: ").split("|")[0].split(" ")[0].partition("@")[0]


def format_evidence(card: dict[str, Any] | None) -> list[str]:
    """The evidence trace of a run as report lines: how far the evidence got, and where wrong answers lost it."""
    if card is None:
        return ["  evidence trace: - (this run was made before answers recorded what their searches returned)"]
    names = {"parsed": "in the indexed text", "intact": "whole inside one passage", "searched": "searched at all",
             "found": "found by a search", "by_meaning": "  of which by meaning search",
             "by_keyword": "  of which by keyword search", "given": "given to the assistant",
             "correct": "answered right", "cited": "right page cited"}
    by_page = card["traced"] - card["by_quote"] - card.get("by_table", 0)
    lines = [f"  evidence trace: {card['traced']} answers traced ({card['by_quote']} by exact quote, {by_page} by "
             f"page, {card.get('by_table', 0)} by table query)"]
    for key, label in names.items():
        r = card["stages"].get(key)
        if r:
            lines.append(f"    {label:<26} {r['passed']}/{r['of']}")
    if card.get("right_without_evidence"):
        qs = card["right_without_evidence"]
        lines.append(f"  right but never given the evidence (a guess or own knowledge?): {len(qs)} questions "
                     f"({', '.join(qs[:8])}{' ...' if len(qs) > 8 else ''})")
    if card["losses"]:
        lines.append(f"  where the {card['wrong']} wrong answers (and wrong citations) were lost:")
        for x in card["losses"]:
            qs = ", ".join(x["questions"][:8]) + (" ..." if len(x["questions"]) > 8 else "")
            lines.append(f"    {x['label']:<48} {x['count']:>3}  ({qs})")
    return lines


def format_summary(run: dict[str, Any], records: Sequence[AnswerRecord], show_failures: int = 10,
                   judge: str = "", tables: frozenset[str] | set[str] = frozenset()) -> str:
    """`tables`: the set's table questions (qsets.table_question_ids). A run of only those has no citation lines:
    its answers are checked against the answers their queries computed."""
    s = summarize(records)
    voyage_cost = voyage_cost_text(s)
    fp = run["fingerprint"]
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(run["created"]))
    lines = [f"run {run['id']}  [{run['label']}]  {when}  status: {run['status']}"
             + (f" ({run['note']})" if run["note"] else ""),
             f"  set: {run['set']}  repeats: {run['repeats']}  model: {fp.get('model')}  prompt: {fp.get('prompt')}  "
             f"reranker: {fp.get('reranker')} x{fp.get('rerank_candidates')}  commit: {fp.get('commit')}",
             f"  accuracy: {pct(s['accuracy'])} on {s['scored_questions']} scored questions "
             f"({s['unscored']} not graded yet: `rag eval-judge RUN`, {s['errors']} errors, {s['judge_failed']} the "
             f"judge could not grade, {s['flaky_questions']} flaky)",
             "  by split: " + ", ".join(f"{k} {pct(v['accuracy'])} ({v['questions']} questions)"
                                        for k, v in s["by_split"].items()),
             *(["  table questions only: each answer is checked against the answer its query computed; no citation "
                "check or RAGAS"] if records and {r.qid for r in records} <= tables else [
               f"  citation accuracy: {pct(s['citation_accuracy'])} of {s['citation_questions']} questions with "
               f"expected pages (a cited source of at most 3 pages includes one)" if s["citation_questions"] else
               "  citation accuracy: - (no question of this run has expected pages)",
               f"  cited page overlap: {pct(s['cited_page_overlap'])} of answers (any cited range touches an "
               "expected page; loose)"]),
             *([f"  {judge}"] if judge else []),
             *(["  the judge is the same model that wrote these answers: NOT independent (it may favour its own "
                "answers)"] if judge and _judge_model(judge) == str(fp.get("model", "")) else []),
             f"  time: median {s['seconds_median']:.1f}s  slowest 5%: {s['seconds_p95']:.1f}s"
             + (f"  first words: median {s['first_words_median']:.1f}s, slowest 5% {s['first_words_p95']:.1f}s"
                if s["first_words_median"] is not None else "")
             + (f"  one search: median {s['search_each_ms_median']:.0f} ms, slowest 5% "
                f"{s['search_each_ms_p95']:.0f} ms ({s['searches_timed']} searches)"
                if s["search_each_ms_median"] is not None else ""),
             f"  where the time goes: model {s['model_seconds_mean']:.1f}s, tools {s['tool_seconds_mean']:.1f}s "
             "(per answer, on average; 0 for runs made before this was recorded)",
             f"  per answer: {s['model_calls_mean']:.1f} model calls, {s['searches_mean']:.1f} searches, "
             f"{s['rerank_passages_mean']:.0f} passages reranked, {s['input_tokens_mean']:.0f} in / "
             f"{s['output_tokens_mean']:.0f} out tokens ({s['cache_write_tokens_mean']:.0f} written to and "
             f"{s['cache_read_tokens_mean']:.0f} read from cache; errored answers left out)"
             + (f", model ${s['cost_usd_mean']:.4f}" if s["cost_usd_mean"] is not None
                else ", model cost: give --price-in / --price-out to see $"),
             f"  Voyage per answer: {s['rerank_tokens_mean']:.0f} rerank tokens, "
             f"{s['embed_tokens_mean']:.0f} embedding tokens" + voyage_cost]
    for g, v in s["by_group"].items():
        lines.append(f"    {g or '-':<14} {pct(v['accuracy']):>7}  ({v['questions']} questions)")
    lines.extend(format_evidence(scorecard(records)))
    bad = [r for r in records if r.verdict in ("fail", "error")][:show_failures]
    for r in bad:
        # missing / forbidden: only runs scored before every answer was judged (scorer 8)
        why = r.error or (f"missing {r.missing}" if r.missing else "") or (
            f"forbidden {r.forbidden}" if r.forbidden else "the judge marked it wrong")
        lines.append(f"  x {r.qid} (repeat {r.repeat}): {r.question[:70]}  -> {why}")
    return "\n".join(lines)


def format_compare(before: dict[str, Any], after: dict[str, Any], cmp: dict[str, Any], *,
                   judge_a: str | None = None, judge_b: str | None = None) -> str:
    blockers, notes, time_ok = comparison_warnings(before, after, cmp, judge_a=judge_a, judge_b=judge_b)
    kind, reason = verdict(cmp, blockers=blockers, time_comparable=time_ok)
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
            *[f"  {sp}: {pct(v['before'])} -> {pct(v['after'])} ({v['questions']} questions)"
              for sp, v in (cmp.get("by_split") or {}).items()],
            f"  verdict: {kind.upper()}: {reason}",
            *[f"  note: {n}" for n in notes]]
    return "\n".join(rows)
