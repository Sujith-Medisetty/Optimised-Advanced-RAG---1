"""Prints Appendix A (every setting) and Appendix B (every web route) of docs/GUIDE.md, built from the code itself.

Run it after adding a setting or a route, and paste the output over the appendices:

    PYTHONPATH=src python scripts/guide_appendix.py

`tests/test_guide.py` fails when the guide is missing a setting or a route, so the guide cannot drift from the app."""

from __future__ import annotations

import re
from pathlib import Path

from rag.api.settings import SPECS
from rag.config import Settings

ROUTES = {  # "METHOD path": what it does
    "GET /api/health": "Is the server up (and which embedder/reranker it uses).",
    "POST /api/auth/login": "Sign in. Rate limited.",
    "GET /api/auth/options": "What the sign-in page offers (sign-up mode).",
    "POST /api/auth/signup": "Create an account or file a request, depending on the sign-up mode. Rate limited.",
    "POST /api/auth/logout": "Sign out this device.",
    "POST /api/auth/logout-all": "Sign out every device, this one included.",
    "POST /api/auth/password": "Change your password (needs the current one). Signs out your other devices.",
    "POST /api/auth/forgot": "Tell the admins you need a new password. Gives the same answer for any email.",
    "GET /api/me": "Who you are, your role, whether a model is set up, pending requests (admins).",
    "PATCH /api/me": "Change your name or email (a new email needs your current password).",
    "GET /api/documents": "The files you may see.",
    "POST /api/documents": "Add a new file (personal, or for everyone if you are an admin). Queued for reading.",
    "DELETE /api/documents/{doc_id}": "Delete a file completely. Refused while it is being processed.",
    "POST /api/documents/{doc_id}/replace": "Put new content into an existing file (same type).",
    "POST /api/documents/retry-failed": "Process every failed file you may change, again.",
    "POST /api/documents/reread-stale": "Read again every file of yours made by an older pipeline (the "
                                        "Read again bar on Sources).",
    "POST /api/documents/{doc_id}/reread": "Read one file again with the current pipeline.",
    "POST /api/documents/{doc_id}/retry": "Process one failed file again.",
    "GET /api/documents/{doc_id}/file": "Download the original file.",
    "GET /api/overview": "Everything you can ask about, by kind, with counts and readiness.",
    "GET /api/pipeline/blueprint": "The lanes and steps the Pipeline page draws.",
    "GET /api/pipeline/runs": "Recent and live processing runs, with per-step timings.",
    "GET /api/pipeline/parse-check/{upload_id}":
        "A document's parse checked against its own text (made when first asked).",
    "POST /api/pipeline/parse-check/{upload_id}": "Check a document's parse again.",
    "GET /api/pipeline/parse-check/{upload_id}/page/{page}": "One page or slide: the file's own text beside the parse.",
    "GET /api/search": "Search your files without the assistant.",
    "GET /api/source": "The exact lines a citation points to, with a little context.",
    "GET /api/conversations": "Your chats (with which ones are answering right now).",
    "GET /api/conversations/{cid}": "One chat's messages, and whether an answer is being written.",
    "POST /api/conversations/{cid}/messages/{mid}/rating":
        "Thumbs up or down on one of your answers (or take it back); sent to Langfuse when tracing is on.",
    "GET /api/conversations/{cid}/stream": "Join the answer being written for a chat: replay from the start, "
                                           "then follow live.",
    "POST /api/conversations/{cid}/stop": "Stop the answer being written for a chat.",
    "PATCH /api/conversations/{cid}": "Rename a chat.",
    "DELETE /api/conversations": "Delete all of your chats.",
    "DELETE /api/conversations/{cid}": "Delete one chat (stops an answer in progress).",
    "POST /api/chat": "Ask a question. Streams events; the answer is written on the server and survives a refresh.",
    "GET /api/settings": "The settings you may see, with current values (secrets are never included).",
    "PUT /api/settings/{scope}": "Save settings (`user` or `workspace`; workspace is admin only). All or nothing; "
                                 "applied live.",
    "POST /api/settings/reindex": "Embed every file again with the current setup.",
    "POST /api/settings/reveal": "Show one of your own saved secrets.",
    "POST /api/settings/langfuse/check": "Admin: does Langfuse accept the saved address and keys (one request).",
    "POST /api/settings/models": "List the models a key can use.",
    "GET /api/guide": "This guide, as text.",
    "GET /api/memory": "Your memory notes, and the limits (notes, characters). Only you can read them.",
    "POST /api/memory": "Save a note about you (typed, or from the assistant's suggestion). Refused when too long, "
                        "too many, "
                        "a duplicate, or when it looks like a key or password.",
    "PATCH /api/memory/{note_id}": "Change the text of one of your notes.",
    "DELETE /api/memory/{note_id}": "Delete one of your notes.",
    "DELETE /api/memory": "Delete all of your notes.",
    "GET /api/evals": "Every stored evaluation run with its accuracy, time, tokens, cost, tags and settings used "
                      "(archived ones only on request).",
    "GET /api/evals/options": "Everything the New run wizard offers: question sets with their files, presets, "
                              "tunable options, uploaded files, prices, limits and the judge choices.",
    "POST /api/evals/estimate": "What a run would roughly use (tokens, minutes, dollars when prices are known) and "
                                "whether it would break a limit or lacks files. Spends nothing.",
    "POST /api/evals/start": "Start a run in the background (one at a time). Needs a ticked "
                             "cost acknowledgement, the files uploaded, and to be within the limits.",
    "GET /api/evals/job": "The running (or last) job: progress, tokens and cost so far.",
    "POST /api/evals/job/stop": "Stop the running job; answers already started finish and are kept.",
    "GET /api/evals/limits": "The spend limits (per run and per day, in dollars and tokens).",
    "PUT /api/evals/limits": "Change the spend limits.",
    "GET /api/evals/sets": "Question sets (built-in and custom) with counts, split sizes, files needed and warnings.",
    "POST /api/evals/sets": "Create an empty custom question set.",
    "GET /api/evals/sets/{name}": "One set with every question, including drafts waiting for approval.",
    "PATCH /api/evals/sets/{name}": "Change which documents a custom question set belongs to.",
    "DELETE /api/evals/sets/{name}": "Delete a custom set (built-in sets cannot be deleted).",
    "PUT /api/evals/sets/{name}/questions": "Add or replace one question of a custom set (validated).",
    "DELETE /api/evals/sets/{name}/questions/{qid}": "Remove a question from a custom set.",
    "POST /api/evals/sets/{name}/questions/{qid}/approve": "Approve a drafted question so it counts.",
    "POST /api/evals/sets/{name}/approve-all": "Approve every drafted question of a custom set at once.",
    "POST /api/evals/sets/{name}/import": "Add many questions to a custom set at once.",
    "POST /api/evals/sets/{name}/draft/estimate": "Size and cost of drafting questions, before anything is spent.",
    "POST /api/evals/sets/{name}/draft": "Start drafting up to 50 questions from chosen files in the background "
                                         "(count, difficulty, kinds, double-check, own instructions); drafts stay "
                                         "pending until approved.",
    "GET /api/evals/audit": "Who started, stopped, changed or deleted what on the Evals page.",
    "GET /api/evals/scorecard": "The scorecard: each question set's run for the app as it works now "
                                "(`?format=md` to share).",
    "GET /api/evals/compare": "Two runs side by side: accuracy with its likely range, time and token change, the "
                              "questions whose result changed, a keep / reject / inconclusive verdict and warnings.",
    "POST /api/evals/{run_id}/judge": "Judge (or re-judge) a stored run with the saved, answering or a named model.",
    "POST /api/evals/{run_id}/ragas": "Score a stored run with RAGAS (optional extra), as a second opinion.",
    "POST /api/evals/{run_id}/citations": "Check a stored run's citations: ALCE citation recall and precision.",
    "GET /api/evals/{run_id}/export": "Download a run's answers as CSV or JSON.",
    "PATCH /api/evals/{run_id}": "Rename a run, add a note or tags, archive or restore it.",
    "DELETE /api/evals/{run_id}": "Delete a stored run.",
    "POST /api/evals/delete": "Delete several stored runs at once: all or none (an unknown or still-running run "
                              "stops it); each is audited.",
    "GET /api/evals/{run_id}": "One run: its numbers, accuracy by kind of question, and every answer with the judge's "
                               "checklist and reason.",
    "GET /api/users": "All people, with usage and what they hold.",
    "POST /api/users": "Add a person.",
    "PATCH /api/users/{uid}": "Turn access on or off, or change a role (not your own).",
    "POST /api/users/{uid}/password": "Give someone a temporary password (typed or generated).",
    "DELETE /api/users/{uid}": "Delete a person and everything of theirs.",
    "POST /api/requests/{rid}/approve": "Approve a sign-up request.",
    "POST /api/requests/{rid}/reject": "Reject a sign-up request.",
    "DELETE /api/requests/{rid}": "Remove a request.",
}
# the whole signature, up to its return arrow: a default such as File(...) has a ")" of its own
PATTERN = re.compile(r'    @api\.(get|post|put|patch|delete)\("([^"]+)"[^\n]*\)\n    def (\w+)\((.*?)\) ->', re.S)


def settings_table() -> str:
    env = Settings(_env_file=None)  # type: ignore[call-arg]
    out = ["| Setting | Key | Who | Default | What it does |", "|---|---|---|---|---|"]
    group = None
    for s in SPECS:
        if (s.scope, s.group) != group:
            group = (s.scope, s.group)
            same_group = [x for x in SPECS if (x.scope, x.group) == (s.scope, s.group)]
            admins_only = s.scope == "workspace" or all(x.admin_only for x in same_group)
            who = "admins" if admins_only else "each person"
            out.append(f"| **{s.group}** ({who}) | | | | |")
        default = s.default if s.default is not None else getattr(env, s.key, None)
        shown = "none" if default in (None, "") else str(default)
        who = "admin" if s.scope == "workspace" or s.admin_only else "person"
        help_ = (s.help or "").replace("|", "/").replace("\n", " ")
        out.append(f"| {s.label} | `{s.key}` | {who} | {shown} | {help_} |")
    return "\n".join(out)


def routes_table() -> str:
    src = Path("src/rag/api/server.py").read_text(encoding="utf-8")
    out = ["| Route | Who | What it does |", "|---|---|---|"]
    for meth, path, _fn, args in (m.groups() for m in PATTERN.finditer(src)):
        who = "admin" if "admin_only" in args else ("signed in" if "current_user" in args else "anyone")
        out.append(f"| `{meth.upper()} {path}` | {who} | {ROUTES.get(f'{meth.upper()} {path}', '')} |")
    return "\n".join(out)


if __name__ == "__main__":
    print("## Appendix A · Every setting\n")
    print("Each person's settings are theirs alone. Admin settings apply to the whole workspace and take effect "
          "immediately (embedding changes ask first). An empty value means the built-in default.\n")
    print(settings_table())
    print("\n## Appendix B · Web routes\n")
    print("All write routes (everything except GET) also need the `X-Requested-With: rag-ui` header.\n")
    print(routes_table())
