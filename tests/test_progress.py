"""Slow steps (parsing, embedding) report how far they are, so a run on the Pipeline page and the file's row on the
Sources page move while the work happens instead of sitting at "running" with nothing to show."""

from __future__ import annotations

import json
from typing import Any

import httpx

from rag import progress
from rag.embedding.voyage import VoyageEmbedder
from rag.ingest.trace import StageTrace
from test_embedders import FREE_TIER, FreeTierVoyage


def test_a_running_stage_shows_what_it_has_done_so_far_and_clears_it_when_finished() -> None:
    seen: list[list[dict[str, Any]]] = []
    trace = StageTrace([("parse", "Parsing"), ("embed", "Embed")], seen.append)
    with trace.stage("embed") as step:
        trace.progress("embed", done=12, total=62, waiting="slow down")
        live = next(s for s in seen[-1] if s["key"] == "embed")
        assert live["status"] == "running" and live["detail"] == {"done": 12, "total": 62, "waiting": "slow down"}
        trace.progress("embed", waiting=None)  # None removes a key
        for k in ("done", "total"):
            step.pop(k)
        step["embedded"] = 62
    done = next(s for s in trace.snapshot() if s["key"] == "embed")
    assert done["status"] == "ok" and done["detail"] == {"embedded": 62}


def test_report_is_silent_without_a_listener_and_never_breaks_work() -> None:
    progress.report("embed", done=1)  # nobody listening: nothing happens

    def broken(stage: str, **detail: Any) -> None:
        raise RuntimeError("display crashed")

    with progress.using(broken):
        progress.report("embed", done=1)  # a failing display must not fail the ingest


def test_embedding_reports_each_round_and_why_it_is_waiting() -> None:
    fake = FreeTierVoyage()
    e = VoyageEmbedder("k", "m", dimension=2, batch_size=64, sleep=fake.sleep,
                       client=httpx.Client(transport=httpx.MockTransport(fake.handler)))
    reports: list[dict[str, Any]] = []
    with progress.using(lambda stage, **d: reports.append({"stage": stage, **d})):
        e.embed_documents(["word " * 400] * 40)
    waits = [r["waiting"] for r in reports if r.get("waiting")]
    assert any("rate limit" in w for w in waits)  # the person can see it is waiting on Voyage, and why
    assert all(r["stage"] == "embed" for r in reports)


def test_the_writer_reports_embedding_progress_per_round(stack: Any) -> None:
    from test_api import POLICY, as_user

    _, ctx = stack
    alice = as_user(stack, "alice")
    seen: list[dict[str, Any]] = []
    real = ctx.uploads._watch

    def watch(trace: StageTrace, upload_id: str) -> Any:
        sink = real(trace, upload_id)

        def spy(stage: str, **detail: Any) -> None:
            seen.append({"stage": stage, **detail})
            sink(stage, **detail)
        return spy

    ctx.uploads._watch = watch
    r = alice.post("/api/documents", files={"file": ("plan.md", (POLICY * 6).encode())}, data={"space": "personal"})
    assert r.status_code == 202, r.text
    ctx.uploads.wait_idle()
    totals = [s for s in seen if s["stage"] == "embed" and "total" in s]
    assert totals and totals[-1]["done"] == totals[-1]["total"] > 0
    run = alice.get("/api/pipeline/runs").json()["runs"][0]
    embed = next(s for s in run["stages"] if s["key"] == "embed")
    assert embed["status"] == "ok" and "done" not in embed["detail"] and embed["detail"]["embedded"] > 0
    assert json.dumps(run).count("Embedding ") == 0  # the live note is gone once the file is ready
    assert FREE_TIER  # (imported for the rate-limit test above)
