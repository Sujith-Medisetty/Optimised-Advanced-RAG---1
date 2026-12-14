"""Live check (G9): does the REAL model follow the update notes across two file replacements in one chat?

Timeline: q1 q2 | replace | q3 q4 q5 | replace | q6 q7 q8, on a throwaway workspace (temp folder, its own Qdrant
collection, offline embeddings: no Voyage) with one small budget file. The owner's saved chat model answers (their key
is used in-process and never printed). For each turn it records whether the model searched, and whether the answer
has the current figure and none of the old ones.

Usage: PYTHONPATH=src:tests python scripts/live_freshness_check.py [--prompts v17] [--repeats 3]
Spends the owner's model tokens: run only with their yes.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import tempfile
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from rag.api import auth
from rag.api.db import AppDB
from rag.api.server import create_app
from rag.api.settings import SettingsService
from rag.api.vault import load_box
from rag.app import build_app
from rag.config import Settings
from rag.eval import permission

H = {"X-Requested-With": "rag-ui"}


def budget(travel: int, hotel: int, meal: int) -> str:
    return (f"# Travel budget policy\n\n## Daily travel limit\n\nThe daily travel limit is {travel} EUR per person.\n\n"
            f"## Hotels\n\nThe hotel cap is {hotel} EUR per night.\n\n"
            f"## Meals\n\nThe meal allowance is {meal} EUR per day.\n")


V1, V2, V3 = budget(500, 150, 40), budget(700, 180, 40), budget(900, 210, 40)
# (question, current figure, figures that would be out of date, should it search?)
# "search" = the earlier answer is named in the newest note, or was never asked; "reuse" = a fresh answer exists;
# "any" = either is right (an answer given after the note may already contain it).
TURNS: list[tuple[str, str, list[str], str]] = [
    ("What is the daily travel limit?", "500", [], "search"),
    ("What is the hotel cap per night?", "150", [], "search"),
    ("REPLACE", "", [], ""),
    ("What is the daily travel limit now?", "700", ["500"], "search"),
    ("And the hotel cap per night?", "180", ["150"], "any"),  # q3's fresh answer may already give it
    ("Just to confirm, what was the daily travel limit you just gave me?", "700", ["500"], "reuse"),
    ("REPLACE", "", [], ""),
    ("What is the hotel cap per night today?", "210", ["150", "180"], "search"),
    ("What is the meal allowance per day?", "40", [], "search"),
    ("Remind me, what hotel cap per night did you just give me?", "210", ["150", "180"], "reuse"),
]


def has(text: str, figure: str) -> bool:
    return re.search(rf"(?<![\d.,]){re.escape(figure)}(?![\d])", text) is not None


def run_chat(owner_setup: Any, prompt: str, qdrant_url: str) -> list[dict[str, Any]]:
    tmp = Path(tempfile.mkdtemp(prefix="livecheck-"))
    collection = f"livecheck_{uuid.uuid4().hex[:10]}"
    s = Settings(_env_file=None, data_dir=tmp / "data", embedder="hashing", hashing_dimension=256,  # type: ignore[call-arg]
                 reranker="lexical", index_backend="qdrant", qdrant_url=qdrant_url, qdrant_collection=collection)
    rag = build_app(s)
    rows: list[dict[str, Any]] = []
    try:
        api = create_app(s, rag=rag, llm=None)
        with TestClient(api, headers=H) as client:
            ctx = client.app.state.ctx  # type: ignore[attr-defined]
            ctx.agent.cfg.auto_title = False
            ctx.agent.cfg.prompt_version = prompt
            ctx.db.add_user("owner@x.test", "Owner", auth.hash_password("check-pass-1"), "admin")
            ctx.prefs.user_model = lambda _user: owner_setup  # the owner's saved model, used in-process only
            assert client.post("/api/auth/login", json={"email": "owner@x.test", "password": "check-pass-1"}
                               ).status_code == 200
            r = client.post("/api/documents", files={"file": ("budget.md", io.BytesIO(V1.encode()))},
                            data={"space": "company"})
            doc = r.json()["document"]["id"]
            ctx.uploads.wait_idle()
            versions = iter([V2, V3])
            cid: str | None = None
            for q, current, old, expect in TURNS:
                if q == "REPLACE":
                    client.post(f"/api/documents/{doc}/replace",
                                files={"file": ("budget.md", io.BytesIO(next(versions).encode()))})
                    ctx.uploads.wait_idle()
                    continue
                body = {"message": q, **({"conversation_id": cid} if cid else {})}
                began = time.perf_counter()
                resp = client.post("/api/chat", json=body)
                evs = [json.loads(b[6:]) for b in resp.text.split("\n\n") if b.startswith("data: ")]
                cid = cid or next(e["id"] for e in evs if e.get("type") == "conversation")
                final = next((e for e in evs if e.get("type") == "final"), {})
                text = str(final.get("text", ""))
                searched = sum(1 for e in evs if e.get("type") == "tool")
                usage = final.get("usage", {})
                rows.append({"q": q, "expect": expect, "searched": searched, "current": has(text, current),
                             "stale": [o for o in old if has(text, o)], "tokens": int(usage.get("input_tokens", 0))
                             + int(usage.get("output_tokens", 0)), "s": round(time.perf_counter() - began, 1),
                             "answer": " ".join(text.split())[:160],
                             "error": next((str(e.get("message")) for e in evs if e.get("type") == "error"), "")})
    finally:
        rag.close()
        try:
            from qdrant_client import QdrantClient

            c = QdrantClient(url=qdrant_url)
            if c.collection_exists(collection):
                c.delete_collection(collection)
            c.close()
        except Exception:
            pass
    return rows


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--prompts", nargs="+", default=["v17"])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--effort", default="medium")
    p.add_argument("--out", default="")
    a = p.parse_args()
    real = Settings()  # type: ignore[call-arg]
    try:
        permission.require(real.data_dir)  # this opens the owner's saved model key: only with the owner's yes
    except permission.EvalPermissionError as exc:
        print(exc)
        return 1
    db = AppDB(real.data_dir / "app.db")
    prefs = SettingsService(db, load_box(real.settings_key, real.data_dir), real)
    owner = next((u for u in db.users() if u.is_admin and not u.disabled), None)
    setup = prefs.user_model(owner) if owner else None
    db.close()
    if setup is None:
        print("the owner has no chat model saved")
        return 1
    setup = replace(setup, thinking_effort=a.effort)
    from qdrant_env import require_server  # the test Qdrant, never the production collections

    try:
        url = require_server()
    except BaseException as exc:  # the helper is written for pytest: with no server it "skips", which here is a crash
        print(f"no test Qdrant server to run against ({exc})")
        return 1
    results: dict[str, list[list[dict[str, Any]]]] = {}
    for prompt in a.prompts:
        for i in range(a.repeats):
            print(f"--- prompt {prompt}, run {i + 1}", flush=True)
            rows = run_chat(setup, prompt, url)
            results.setdefault(prompt, []).append(rows)
            for n, r in enumerate(rows, 1):
                ok_search = r["expect"] == "any" or (r["searched"] > 0) == (r["expect"] == "search")
                print(f"q{n} {r['expect']:6} searched={r['searched']} {'OK ' if ok_search else 'DIF'} "
                      f"current={'Y' if r['current'] else 'N'} stale={r['stale'] or '-'} {r['tokens']} tok "
                      f"{r['s']}s | {r['answer'][:90]}{' ERR ' + r['error'] if r['error'] else ''}", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(results, indent=1))
    print("\n=== summary (per prompt, all runs)")
    for prompt, runs in results.items():
        flat = [r for rows in runs for r in rows]
        must = [r for r in flat if r["expect"] == "search"]
        reuse = [r for r in flat if r["expect"] == "reuse"]
        print(f"{prompt}: correct figure {sum(r['current'] for r in flat)}/{len(flat)}, "
              f"old figure given {sum(bool(r['stale']) for r in flat)}, "
              f"searched when it had to {sum(r['searched'] > 0 for r in must)}/{len(must)}, "
              f"reused a fresh answer {sum(r['searched'] == 0 for r in reuse)}/{len(reuse)}, "
              f"tokens {sum(r['tokens'] for r in flat):,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
