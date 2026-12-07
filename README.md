# Optimised Advanced RAG

Local-first, production-standard RAG: git-style incremental sync, hybrid retrieval,
code-aware search, agent tools. Sources are read from `SOURCE_PATHS` in `.env`.

**New here? Read the [Guide](docs/GUIDE.md)** (also the *Guide* page inside the app): Part 1 explains every page for users
and admins, Part 2 explains how it works inside, with every setting and web route listed in the appendices.

## Status
- [x] Phase 0: corpus discovery scanner (`rag scan`)
- [x] Phase 1: skeleton, config, swappable interfaces, Postgres schema, local services
- [x] Phase 2a: configurable parser router (Docling / Azure Document Intelligence / LlamaParse) + parse cache
- [x] Phase 2b: normalizer, unit splitter, deterministic chunker, git-style diff, sync engine, exactness tests
- [x] Phase 2c: embeddings (Voyage + offline), Qdrant hybrid index (+ in-memory reference), manifest (SQLite),
      crash-safe index writer, hybrid search with RRF fusion, reranking (Voyage/Cohere/offline), abstention
- [x] Phase 3: evaluation harness + 60 golden questions (retrieval metrics, abstain-threshold sweep)
- [x] Phase 4: live code navigation (glob / grep / read; code is not indexed), table data,
      secrets scanning, agent tools + MCP server, watch mode, parallel indexing, backups, tracing, Postgres manifest
- [ ] Planned in `docs/PIPELINE.md` but not built: see "Not built" at the end of that file
- [x] Checked against real software: Docling 2.156 (small digital PDF, Word, HTML) and a real Postgres server
- [ ] Not verified: Voyage/Azure/LlamaParse (now the v2 API with modes)/Cohere adapters (tested with mocked HTTP only), OCR of scanned pages,
      Qdrant server mode

## Quick start
```bash
uv venv --python 3.11 .venv && uv pip install -e ".[dev]"
cp .env.example .env                       # then edit SOURCE_PATHS
.venv/bin/python scripts/make_sample_corpus.py   # optional synthetic corpus
.venv/bin/rag scan                         # Phase 0 report (no API calls, no cost)
.venv/bin/rag route                        # which parser would handle each file (dry run)
.venv/bin/rag parse FILE                   # convert one file to Markdown (cached)
.venv/bin/rag chunks FILE                  # see exactly how a file is chunked
.venv/bin/rag diff OLD NEW                 # what an update would change (kept/added/removed)
.venv/bin/rag index PATH [--no-prune]      # parse -> chunk -> diff -> embed only what changed -> write (deleted files are pruned)
.venv/bin/rag reconcile                    # repair drift between the manifest and the search index
.venv/bin/rag search "your question"       # hybrid search with citations (--debug shows why)
.venv/bin/rag status                       # what is indexed
.venv/bin/rag gc                           # delete cached vectors nothing uses any more
.venv/bin/rag eval eval/orderflow_golden.json --docs tests/fixtures/orderflow_docs   # measure retrieval quality
.venv/bin/rag watch                        # keep the index fresh (polls; cheap when nothing changed)
.venv/bin/rag mcp                          # serve the knowledge base over MCP (stdio); deny-by-default: set TOOL_TRUSTED=true for local full access
.venv/bin/rag tool grep_code '{"pattern": "def refund"}'   # call one agent tool by hand (needs CODE_ROOTS + TOOL_TRUSTED)
.venv/bin/rag backup ./bk && .venv/bin/rag restore ./bk --force
RAG_PROP_SCALE=8 .venv/bin/pytest          # long soak run of the randomized tests
.venv/bin/pytest && .venv/bin/ruff check src tests && .venv/bin/mypy
docker compose up -d                       # Postgres + Qdrant on localhost only (needs Docker Desktop running)
# or without Docker: Postgres via `brew install postgresql@16`; Qdrant from its official release. Set QDRANT_URL,
# QDRANT_BIN and QDRANT_CONFIG in .env: the app then starts that local Qdrant when it launches (if none answers)
# and stops it on exit if it started it. There is no embedded mode: tests that need Qdrant use a running server.
uv pip install -e ".[dev]"                 # the web app reads PDF/Word/PowerPoint/HTML with LlamaParse (your own key);
                                           # add ,docling for the free local reader used by command-line tools
```

## Web app (chat, library, search, insights)

```bash
# once: build the UI (Node 20+)
cd web && npm install && npm run build && cd ..

# your .env (storage and index locations), your own accounts; keys are added in the app (Settings)
rag user-add you@company.com --role admin --name "You"      # asks for a password
rag serve                   # http://127.0.0.1:8000

# locked out (nobody left who can reset passwords)? set one from the server's command line
rag user-passwd you@company.com
```

**Accounts.** Sign-in is email and password (scrypt-hashed) with a 12-hour signed session cookie. Everyone has a
profile page (name, email, password, "sign out everywhere"). There is no email service, so "Forgot your password?" tells
the admins, who give a temporary password from the People page; the person must choose their own at next sign-in.
Changing a password or resetting it signs out every other device.

* **Chat** streams the answer token by token, with the agent's steps (searches, table queries, code lookups) and
  numbered citations; click a number to see the exact lines. The agent is a LangGraph graph over LangChain chat
  models (`src/rag/api/agent.py`): `compact -> model <-> tools`. Every message goes to the model, which decides what to
  search, read or query; the loop is bounded (a limit on lookups per question, then it must answer). Long chats are
  compacted: older messages are folded into a running summary (by a smaller model if you pick one), so context and
  cost stay small. Tokens and time are shown per model call and per tool.
* **Settings** is where models, keys and configuration live, not `.env`. You do not need a `.env` to run the web
  app locally: defaults work (offline embeddings and reranking, no model until someone adds a key).
  * **Nobody shares keys.** Members and admins alike bring their own, so on a public deployment no one pays for
    anyone else. **Mine** (everyone): provider (Anthropic, OpenAI, Google; admins can also use any OpenAI-compatible
    server), your own API key, model ("Load models" lists what the key can use), a cheaper model for summaries, answer
    style, lookup limit, answer length, when to summarise a long chat, optional prices for cost display, and **your
    service keys** (Voyage and LlamaParse; the page marks the ones this workspace needs). Keys are encrypted in the database, shown only as the last four characters, and revealed only by their
    owner (eye icon). The embedder, reranker and parsers hold no key; each call uses the key of the person it is for
    (you while you search, the uploader while their file is read and embedded). An upload is refused, with a clear
    message, until you have added the key the workspace needs. Re-embedding after a model change uses each file
    owner's own key.
  * **Workspace** (admins) holds rules only: **embeddings** (provider, model, vector size, batch size, rate cap);
    **reranking** (provider and model); **parsing** (the LlamaParse mode: Fast, Cost effective, Agentic or Agentic
    Plus, and a page limit that keeps huge PDFs off the paid parser); **search tuning**; **indexing and safety** (what to do with passwords found in files, passage
    sizes); **accounts** (who can sign up, storage per member); and **code folders** (checked when saved, applied
    immediately, never copied or indexed).
  * Changes apply immediately. A bad value is refused and nothing is left half-saved. Changing the embedding model
    or size is the one expensive change: vectors from different models cannot share an index, so the app asks first,
    keeps the old index aside, builds a new one and embeds every file again (parsed text is reused, so only the
    embedding step is repeated). Progress shows on the Pipeline page.
  * `.env` is only for what a file must hold (where data and the index live: `DATA_DIR`, `QDRANT_*`,
    `DATABASE_URL`, session settings) and for starting defaults / command-line tools. `SETTINGS_KEY` optionally seals
    saved keys, otherwise a key is generated once in `DATA_DIR/.settings_key` (keep it out of git and
    database-only backups). On the very first start with Voyage the vector size must be learnable: set
    `VOYAGE_OUTPUT_DIMENSION` once (or start offline and switch to Voyage in Settings, where the admin's own key
    learns it). An older install that kept one shared model or service key for the whole workspace moves those keys
    to the first admin's own settings on start-up and stops sharing them.
* **People** (admins). Who can create an account is an admin's choice: **Invite only** (default; admins add people),
  **Approval needed** (anyone can ask; each request lands in People for you to approve or reject; a rejected person
  has to ask again) or **Open** (anyone signs up and starts, bringing their own keys). Sign-ups are limited to 5 per
  hour per address and the page can cap each member's storage. From People an admin can turn someone's access off
  (they are signed out at once and their data is kept), change their role, or **delete the person and everything of
  theirs**: account, saved keys, chats, personal files (also from the search index and disk); files they added for
  everyone stay. You cannot remove yourself or the last active admin. Email verification is not built in: in Open
  mode put the app behind something that checks emails if that matters to you.
* **Failed files and rate limits.** A file that fails (a rate limit, a rejected key, a service outage) shows the reason
  in plain words and a **Retry** button on Sources, on its Pipeline run, and inside the chat; **Retry failed** does
  them all. Nothing is uploaded again: the stored file is used, and text and vectors already paid for are reused. Voyage
  accounts without a payment method are limited to a few requests and tokens a minute (HTTP 429); the embedder reads
  those limits from the error, spaces its calls out, sends smaller rounds and waits patiently instead of failing, and
  says so in plain words if it still cannot get through. Search stays quick: a rate-limited rerank is skipped.
* **References you can use.** Answers put the references at the end of each point, numbered 1, 2, 3 in the order they
  appear (no gaps, no repeats). The Sources panel groups cited passages by file, so a file name appears once. For PDFs the
  parser's per-page text keeps real page numbers, shown on each citation, and each citation quotes the sentences that
  back it (a weak match is flagged). Section
  names are cleaned of parser formatting and numbered headings (1, 1.2, 1.10) nest by their numbers. Files read before
  this change keep their old page numbers until they are replaced or re-read.
* **Answers stay in your sources.** The prompt (answer.v3) answers only from documents, tables and code, leads with the
  direct answer, and does not retell whole documents or walk through chapters unless asked.
* **Live progress.** Slow steps report as they go: parsing shows what LlamaParse is doing (queued, reading, how many
  seconds so far) and embedding shows "12 of 62 passages" with a bar, plus why it is waiting when Voyage's rate limit
  slows it. The Pipeline page and the file's row on Sources update by themselves, with no refresh. Vectors are saved
  every few passages, so a restart or a failure keeps what was already embedded.
* **Chat knows what is searchable.** Before answering it waits (a few minutes at most) for files attached to the
  message and (up to 30 seconds) for the person's own files still being read, saying what it waits for. Files from
  others that are still being read, or that failed, are never ignored silently: the answer says they are not ready,
  and the chat shows them (with Retry for failed ones).
* **Sources** is one page for everything the assistant can answer from: files shared with everyone (added by admins), personal files (private to one person) and code repositories. Two roles only: admin and member.
* **Same name is a new file.** Every upload is kept separately, even when another file has the same name. A file is
  only replaced on request: the Replace button on that file, or in chat by attaching the new version and asking
  ("replace the orders file with this"). If several files match, the assistant lists them and asks which one. A
  replacement keeps the file's name and re-embeds only the passages that changed.
* **Attach files in chat** with the paperclip (or drop or paste them). They are added to your own files and are
  searchable immediately.
* **Pipeline** shows every file's steps and times (upload, fingerprint, parse, chunk, diff, embed, index).
* Development: `npm run dev` in `web/` serves the UI on :5173 and proxies `/api` to the Python server on :8000.
* Sessions are signed HttpOnly cookies, state-changing requests need an `X-Requested-With` header, logins are
  rate-limited. Set `COOKIE_SECURE=true` behind HTTPS.

## Layout
- `src/rag/interfaces.py`: Parser / Chunker / Embedder / Reranker / VectorIndex contracts
- `src/rag/discovery/`: file classification, scanning, duplicate and scanned-PDF detection
- `src/rag/parsing/`: parser interface, adapters (LlamaParse for the web app; Docling and Azure for command-line tools; plain text), router, cache
- `src/rag/ingest/`: normalize -> units -> chunker -> hashing -> diff -> sync -> writer (see `docs/PIPELINE.md`)
  - Tables from PDF parsers (HTML, often one long line) become pipe tables, one row per line (`htmltable.py`): spans are expanded, a table that continues on the next page keeps its column header, and a long table splits between rows with the header repeated, so a number is never separated from its columns.
- `src/rag/index/`: code-aware tokenizer + BM25 sparse encoder, in-memory and Qdrant indexes (same contract tests)
- `src/rag/embedding/`: Voyage and an offline hashing embedder; `src/rag/search/`: fusion, rerankers, searcher
- `src/rag/store/`: manifest + embedding cache (in-memory and SQLite); `src/rag/eval/`: golden-set metrics
- `src/rag/code/`: live code navigation (glob, sandboxed grep, bounded read); `src/rag/security/`: secrets scanning; `src/rag/tables.py`
- `src/rag/tools.py` + `src/rag/mcp_server.py`: the agent toolbox and its MCP server
- `src/rag/app.py`: builds the whole stack from `.env` and runs indexing/watching
- `src/rag/api/`: the web API; `agent.py` (LangGraph agent), `models.py` (LangChain chat models per provider), `settings.py` + `vault.py` (per-user and workspace settings, encrypted keys)
- `eval/`: golden questions; `tests/fixtures/`: sample docs; `.github/workflows/ci.yml`: lint, types, tests
- `migrations/001_init.sql`: manifest schema (hash-partitioned chunk table)
- `scripts/make_sample_corpus.py`: synthetic pilot data
