# Optimised Advanced RAG

Local-first, production-standard RAG: git-style incremental sync, hybrid retrieval,
agent tools. Sources are read from `SOURCE_PATHS` in `.env`.

**New here? Read the [Guide](docs/GUIDE.md)** (also the *Guide* page inside the app): the technical reference for developers, covering
ingestion, parsing, chunking, the diff, retrieval, the agent, freshness, the server, security and evaluation, with flow
diagrams, the design decisions, and every setting and web route in the appendices.

## Status
- [x] Phase 0: corpus discovery scanner (`rag scan`)
- [x] Phase 1: skeleton, config, swappable interfaces, Postgres schema, local services
- [x] Phase 2a: configurable parser router (LlamaParse / Azure Document Intelligence / plain text; Docling removed 2026-12-12) + parse cache
- [x] Phase 2b: normalizer, unit splitter, deterministic chunker, git-style diff, sync engine, exactness tests
- [x] Phase 2c: embeddings (Voyage + offline), Qdrant hybrid index (+ in-memory reference), manifest (SQLite),
      crash-safe index writer, hybrid search with RRF fusion, reranking (Voyage/Cohere/offline), abstention
- [x] Phase 3: evaluation harness + 60 golden questions (retrieval metrics, abstain-threshold sweep)
- [x] Phase 4: table data (live code navigation was removed 2026-12-12; the last commit with it is tagged `code-search-last`),
      secrets scanning, agent tools + MCP server, watch mode, parallel indexing, backups, tracing, Postgres manifest
- [x] Web app: accounts, chat with a cited agent, shared and personal files, settings with keys sealed in the app,
      live progress, stale-answer protection, per-person memory notes
- [x] Answer evaluation runner (accuracy, speed, tokens, cost), a model judge that grades every answer by meaning
      (each fail re-judged, RAGAS as a second opinion), Evals page where admins start, watch, judge and compare runs
      (results and decisions in `docs/EXPERIMENT-LOG.md`, the plan in `docs/TODO-FUTURE.md`)
- [x] AI-drafted question sets (coverage-planned, grounded, double-checked, approved by a person), spreadsheets
      included (the answer key is computed by running the question's query, and a second query written from the
      question alone must get the same answer; joins and document-and-table questions), and a safety set of 33 prompt-injection, leak and off-topic questions
- [x] Scorecard (Evals → Scorecard: each question set's latest numbers for the app as it works now, checked against
      the release targets set on 2026-12-14: ready / not ready) and a regression
      check (`scripts/regression_gate.py`: security tests, failure and backup drills, a load test, dependency scan; with the
      owner's yes, Golden-v1 and safety re-run and compared with the scorecard)
- [x] Failure drills (search database down mid-upload or mid-chat, restarts, model outages) and a full backup and
      restore of `data/`, checked on the live data
- [x] Every assistant tool proven to change nothing (SQL write attempts included); daily question and token limits per
      member; `rag index-check` (embedding cost, and the fast search finds 99.97% of what exact search finds); every
      test run records which index it measured, so runs made before a re-index are marked
- [x] Keyword search in every script (Chinese, Japanese and Korean as character pairs); `rag rebuild-keywords`
      rewrites existing keyword vectors without parsing or API calls
- [x] Stale-answer protection with an explicit update note (live check passed with prompt v4, at medium and low
      effort); answer prompt v19 is the only version (a new one sits beside it only for its test run)
- [ ] Not built yet: see "Known limits and what is next" at the end of the Guide
- [x] Checked against real software: a real Postgres server, a real
      Qdrant server (the whole test suite, about 1,290 tests, and CI) and a live model check of two file replacements
      in one chat (`scripts/live_freshness_check.py`)
- [ ] Not verified: Azure and Cohere adapters (mocked HTTP only), OCR of scanned pages. Voyage and LlamaParse (the v2
      API with modes) are used with real keys in the app and evaluation runs, but the automated suite mocks their HTTP
- [x] Langfuse tracing of chat answers, off by default (Settings → Monitoring; masked before anything leaves) and
      thumbs up/down under answers: built, tested, and checked with real answers in Langfuse Cloud on 2026-12-15 (`docs/GUIDE.md` 10.8)

## Quick start
```bash
uv venv --python 3.11 .venv && uv pip install -e ".[dev]"
cp .env.example .env                       # then edit SOURCE_PATHS
.venv/bin/python scripts/make_sample_corpus.py   # optional synthetic corpus
.venv/bin/rag scan                         # Phase 0 report (no API calls, no cost)
.venv/bin/rag route                        # which parser would handle each file (dry run)
.venv/bin/rag parse FILE                   # convert one file to Markdown (cached)
.venv/bin/rag chunks FILE                  # see exactly how a file is chunked
.venv/bin/rag parse-check [NAME]           # check indexed documents' parses against their own text (no API calls)
.venv/bin/rag parse-twice [NAME]           # read documents again: do the passages come out the same? (--paid: LlamaParse)
.venv/bin/rag diff OLD NEW                 # what an update would change (kept/added/removed)
.venv/bin/rag index PATH [--no-prune]      # parse -> chunk -> diff -> embed only what changed -> write (deleted files are pruned)
.venv/bin/rag reconcile                    # repair drift between the manifest and the search index (no key)
.venv/bin/rag index-check --graph          # embedding cost; fast vs exact search on a temporary copy (no key)
.venv/bin/rag search "your question"       # hybrid search with citations (--debug shows why)
.venv/bin/rag status                       # what is indexed
.venv/bin/rag gc                           # delete cached vectors nothing uses any more
.venv/bin/rag eval eval/orderflow_golden.json --docs tests/fixtures/orderflow_docs   # measure retrieval quality
.venv/bin/rag rebuild-keywords                # rewrite keyword vectors with the current tokenizer (no API calls)
# Answer evaluation (uses your saved model and Voyage keys, so it needs your fresh yes first; see below)
.venv/bin/rag eval-allow --hours 6         # your time-limited permission (--status, --revoke; --llamaparse adds it)
.venv/bin/rag agent-eval eval/sets/eba.json --label baseline --workers 4 --price-in USD --price-out USD   # prices per million tokens
.venv/bin/rag eval-judge RUN_ID            # grade every answer with the judge model
.venv/bin/rag eval-report RUN_ID           # or: --compare BEFORE AFTER
.venv/bin/rag watch                        # keep the index fresh (polls; cheap when nothing changed)
.venv/bin/rag mcp                          # serve the knowledge base over MCP (stdio); deny-by-default: set TOOL_TRUSTED=true for local full access
.venv/bin/rag tool search_docs '{"query": "refund window"}'   # call one agent tool by hand (TOOL_TRUSTED=true or TOOL_USER)
.venv/bin/rag backup ./bk --verify          # everything in data/ (databases, files, parse cache, keys); keep it private
.venv/bin/rag restore ./bk --force && .venv/bin/rag reconcile   # restore, then rebuild Qdrant with no embedding call
.venv/bin/python scripts/regression_gate.py  # before a change goes live: security tests, drills, load, dependency scan (no keys)
.venv/bin/python scripts/load_test.py        # 10 people chatting at once, stand-in model (no keys; --people 30)
RAG_PROP_SCALE=8 .venv/bin/pytest          # long soak run of the randomized tests
.venv/bin/pytest && .venv/bin/ruff check src tests && .venv/bin/mypy
docker compose up -d                       # Postgres + Qdrant on localhost only (needs Docker Desktop running)
# or without Docker: Postgres via `brew install postgresql@16`; Qdrant from its official release. Set QDRANT_URL,
# QDRANT_BIN and QDRANT_CONFIG in .env: the app then starts that local Qdrant when it launches (if none answers)
# and stops it on exit if it started it. There is no embedded mode: tests that need Qdrant use a running server.
# the web app reads PDF/Word/PowerPoint/HTML with LlamaParse (your own key, saved in Settings)
```

## Web app (chat, sources, pipeline, memory, evals, people, settings, guide)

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

* **Chat** streams the answer token by token, with the agent's steps (searches, table queries) and
  numbered citations; click a number to see the exact lines. A check before the answer is shown (*Check citations
  before showing an answer*) keeps on each sentence only the citations that back it; no word changes. The agent is a LangGraph graph over LangChain chat
  models (`src/rag/api/agent.py`): `compact -> (seed ->) model <-> tools`. Every message goes to the model, which decides what to
  search, read or query; the loop is bounded (a limit on lookups per question, then it must answer). Long chats are
  compacted: older messages are folded into a running summary (by a smaller model if you pick one), so context and
  cost stay small. Tokens and time are shown per model call and per tool.
* **Settings** is where models, keys and configuration live, not `.env`. You do not need a `.env` to run the web
  app locally: defaults work (offline embeddings and reranking, no model until someone adds a key), as long as a
  Qdrant server is running (see below).
  * **Nobody shares keys.** Members and admins alike bring their own, so on a public deployment no one pays for
    anyone else. **Your own settings** (everyone): provider (Anthropic, OpenAI, Google; admins can also use any OpenAI-compatible
    server), your own API key, model (the page lists the models your key can use), a cheaper model for summaries, thinking
    effort (MiniMax models only), answer style, lookup limit, answer length, the judge model for evaluations (admins), when to summarise a long chat, optional prices for cost display, and **your
    service keys** (Voyage and LlamaParse; the page marks the ones this workspace needs). Keys are encrypted in the database, shown only as the last four characters, and revealed only by their
    owner (eye icon). The embedder, reranker and parsers hold no key; each call uses the key of the person it is for
    (you while you search, the uploader while their file is read and embedded). An upload is refused, with a clear
    message, until you have added the key the workspace needs. Re-embedding after a model change uses each file
    owner's own key.
  * **Workspace** (admins) holds rules only: **embeddings** (provider, model, vector size, batch size, rate cap);
    **reranking** (provider and model); **parsing** (the LlamaParse mode: Fast, Cost effective, Agentic or Agentic
    Plus, and a page limit that keeps huge PDFs off the paid parser); **search tuning**; **indexing and safety** (what to do with passwords found in files, passage
    sizes); and **accounts** (who can sign up; storage, questions and model tokens per member).
  * Changes apply immediately. A bad value is refused and nothing is left half-saved. Changing the embedding model
    or size is the one expensive change: vectors from different models cannot share an index, so the app asks first
    (not while files are still being processed), deletes the old index and its cached vectors, builds a new one and
    embeds every file again with each owner's key (parsed text is reused, so only the embedding step is repeated). Progress shows on the Pipeline page.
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
  hour per address. Settings (People, storage and limits) caps each member's own storage (500 MB by default) and,
  if you set them, the questions and model tokens each member may use a day (admins have no limit; deleting a chat
  gives nothing back). From People an admin can turn someone's access off
  (they are signed out at once and their data is kept), change their role, or **delete the person and everything of
  theirs**: account, saved keys, chats, personal files (also from the search index and disk); files they added for
  everyone stay. You cannot remove yourself or the last active admin. Email verification is not built in: in Open
  mode put the app behind something that checks emails if that matters to you.
* **Failed files and rate limits.** A file that fails (a rate limit, a rejected key, a service outage) shows the reason
  in plain words and a way to try again: **Try again** on Sources, **Retry this file** on its Pipeline run and **Retry** inside the
  chat; **Retry N failed** does them all. Nothing is uploaded again: the stored file is used, and text and vectors already paid for are reused. Voyage
  accounts without a payment method are limited to a few requests and tokens a minute (HTTP 429); the embedder reads
  those limits from the error, spaces its calls out, sends smaller rounds and waits patiently instead of failing, and
  says so in plain words if it still cannot get through. Search stays quick: a rate-limited rerank is skipped.
* **References you can use.** Answers put the references at the end of each point, numbered 1, 2, 3 in the order they
  appear (no gaps, no repeats). The Sources panel groups cited passages by file, so a file name appears once. For PDFs the
  parser's per-page text keeps real page numbers, shown on each citation, and each citation quotes the sentences that
  back it (picked by word overlap, no model call). Section
  names are cleaned of parser formatting and numbered headings (1, 1.2, 1.10) nest by their numbers. Files read by an older
  version of the pipeline are listed in a blue **Read again** bar on Sources: one press reads them all again (they stay
  searchable meanwhile, and only passages that changed are embedded again).
* **Answers stay in your sources.** The prompt (answer.v19) answers only from documents and tables, leads with the
  direct answer, and does not retell whole documents or walk through chapters unless asked.
* **Live progress.** Slow steps report as they go: parsing shows what LlamaParse is doing (queued, reading, how many
  seconds so far) and embedding shows "12 of 62 passages" with a bar, plus why it is waiting when Voyage's rate limit
  slows it. The Pipeline page and the file's row on Sources update by themselves, with no refresh. Vectors are saved
  after every embedding batch, so a restart or a failure keeps what was already embedded.
* **Chat knows what is searchable.** Before answering it waits (up to 4 minutes) for files attached to the
  message and (up to 30 seconds) for the person's own files still being read, saying what it waits for. Files from
  others that are still being read, or that failed, are never ignored silently: the answer says they are not ready,
  and the chat shows them (with Retry for failed ones).
* **Stale answers.** Each file records when its words last really changed, and each answer records which files it used.
  If a file is replaced, removed or read again with different words while a chat continues, the old answer shows "This
  answer used an older version of ...", and the next message carries one explicit note for the model: "[Update: X was
  replaced since earlier answers in this chat.]", the earlier questions whose answers are now OUT OF DATE (do not reuse
  them; search again), and the rule that every other answer, and every answer given after the note, is still valid; with
  several notes the newest counts. Answers that found nothing are flagged when a file is added. Messages are never
  edited, so the provider's prompt cache keeps working. A replacement with identical content, or a re-read that keeps
  the same words, is not a change.
* **Memory.** A page of short notes the assistant keeps about you (preferences and context). The assistant may suggest a
  note; nothing is saved until you press Save. Limits (25 notes, 200 characters each, 3,000 in all) keep chats cheap;
  notes are sealed in the app database, visible only to their owner (not to admins), and removed with the account.
  Documents always win over a note.
* **Cost of an answer** = the model's price (your own, in Settings) plus Voyage search (rerank and question embedding,
  prices set by an admin under Prices). A part is shown only when its price is known.
* **Evals** (admins): tests of the assistant, started from the page in four tabs. *Run a test*: tick the documents, pick
  from the question sets made for them (built in or your own, with AI-drafted questions a person approves), choose the
  model, its thinking effort and the judge, then see an estimate in tokens, minutes and dollars and a clear cost warning before anything is
  spent; limits per run and per day apply, one test at a time, with a live progress panel and a stop button. *Results*:
  every answer with the judge's checklist, export, and before/after comparison (keep / reject / inconclusive; runs that
  did not measure the same thing, such as different sets, scorer versions or judges, are always inconclusive). *Scorecard*:
  each question set's latest numbers for the app as it works now, each green or red against its release target
  (right answers ≥ 90%, statements cited ≥ 85%, faithfulness ≥ 0.85, 95% of answers within 15 s, safety without a
  failure), downloadable as one page. *Question sets*: your own sets tied to documents. The command line still needs
  the owner's time-limited permission (`rag eval-allow`).
* **Sources** is one page for everything the assistant can answer from: files shared with everyone (added by admins), personal files (private to one person). Two roles only: admin and member.
* **Same name is a new file.** Every upload is kept separately, even when another file has the same name. A file is
  only replaced on request: the Replace button on that file, or in chat by attaching the new version and asking
  ("replace the orders file with this"). If several files match, the assistant lists them and asks which one. A
  replacement must be the same file type; it keeps the file's name, re-embeds only the passages that changed, and
  keeps only the new version (old text and vectors no passage uses any more are deleted).
* **What can be added.** PDF, Word (.docx), PowerPoint (.pptx), HTML, Markdown, reStructuredText and text are read
  as documents; CSV, TSV and Excel (.xlsx) as tables (answered with exact SQL; each table's data notes, measured
  over every row at upload, tell the assistant which values need cleaning, such as "4,618.44" or "N/A"). An old Excel
  (.xls) file is converted to .xlsx on upload. Email (.eml) is refused at upload, before any key check: save it as PDF
  or text.
* **Attach files in chat** with the paperclip (or drop or paste them; up to 5 per message). They are added to your own
  files, and the question waits (up to 4 minutes) until they have been read.
* **Pipeline** shows every file's steps and times (upload, fingerprint, parse, scan for secrets, chunk, diff, embed,
  index).
* Development: `npm run dev` in `web/` serves the UI on :5173 and proxies `/api` to the Python server on :8000. Pages other
  than Chat load only when opened.
* Sessions are signed HttpOnly cookies, state-changing requests need an `X-Requested-With` header, logins are
  rate-limited. Set `COOKIE_SECURE=true` behind HTTPS. Every response sends nosniff, frame-deny, same-origin
  referrer and a strict Content-Security-Policy. Test fake keys are written as two joined strings
  (`scripts/split_fake_secrets.py`) so secret scanners never see a whole key.
* Card, national ID and bank numbers in search and table results reach the assistant as `•••• 1234` (Settings →
  Safety, on by default), so no answer or model provider sees them; names, emails and phones stay visible.

## Evaluating the assistant (admins; the command line needs the owner's yes)

`rag agent-eval` asks real questions through the real assistant and stores every answer in `data/eval/results.sqlite`:

* **Question sets** in `eval/sets/` (EBA 49, budget 18, CSV stress 21, unseen 15, two readings 6, privacy 6,
  multi-turn 6, versions 6, poisoned document 4, injection memo 4, safety 33); each answer is graded by the judge model, by meaning,
  against the points written with its question (a "the document does not say" question must be declined). A set lists the files it needs
  and the runner refuses to start without them. A stable dev / test split (from the question id) keeps tuning honest. Tests from the Evals page are capped (by
  default $5 per run and $20 per day, no token limit unless one is set, a second confirmation above $1), checked before the run
  and before every answer.
* **Your keys are used only after your fresh yes:** `rag eval-allow --hours 6` (24 at most) writes
  `data/eval-permission.json`; without a valid one every command that would open a saved key refuses. The command shows
  an estimate first, can cap tokens (`--max-tokens`) and stops after five errors in a row. Keys are never printed or stored in results.
* **Measured per answer:** correct or not, citation accuracy and cited page overlap, seconds (model time and tool time), model calls, searches, passages
  reranked, tokens read / written / cached, model cost, Voyage rerank and embedding tokens (dollars when prices are given).
  `--workers N` runs N answers at once; seconds are comparable only between equal worker counts.
* **The judge** (`eval-judge`) answers only "which rubric points are covered, and is a listed mistake made"; pass or
  fail is decided in code, by majority over repeats. An admin can save a separate judge model in Settings (a different
  model from the answerer is better). Each fail is judged twice more and the majority decides; RAGAS grades the same
  answers as a second opinion. The judge thinks at its own effort (Settings, medium by default), never at the effort of the run it grades.
* **Verdict** (`eval-report --compare A B`, or the Results tab): a paired bootstrap over the shared questions.
  *Inconclusive* first when the runs are not comparable (different sets, scorer versions, judges or splits, or an
  unfinished run); *reject* if accuracy is clearly lower; *keep* only if accuracy's worst case is within 2 points AND
  time, tokens or cost fell at least 5% AND none of them rose more than 5%; else *inconclusive*. Accuracy is the gate;
  speed and cost are optimised inside it. Runs scored by an older scorer are re-marked with
  `scripts/regrade.py`.
* **Scripts:** `scripts/live_freshness_check.py` checks a file replaced twice in one chat with the real model
  (it uses the owner's saved model key, so it needs the owner's permission first: `rag eval-allow`);
  `scripts/chunk_experiment.py` compares passage sizes on copies of the index; `scripts/noise_test.py` checks answers
  when look-alike passages crowd out the answer (0-100%); `scripts/library_test.py` checks search as the library grows
  to 500 extra files and with old drafts. They spend the owner's keys and need their yes. Results and
  decisions are in `docs/EXPERIMENT-LOG.md`; the rest of the plan is in `docs/TODO-FUTURE.md`.

## Layout
- `src/rag/interfaces.py`: Parser and Embedder contracts (VectorIndex in `index/base.py`, Reranker in `search/rerank.py`)
- `src/rag/discovery/`: file classification, scanning, duplicate and scanned-PDF detection
- `src/rag/parsing/`: parser interface, adapters (LlamaParse for the web app; Azure for the command line only; plain text), router, cache
- `src/rag/ingest/`: normalize -> units -> chunker -> hashing -> diff -> sync -> writer (see the Guide, section 4)
  - Tables from PDF parsers (HTML, often one long line) become pipe tables, one row per line (`htmltable.py`): spans are expanded, a table that continues on the next page keeps its column header, and a long table splits between rows with the header repeated, so a number is never separated from its columns.
- `src/rag/index/`: every-script tokenizer + BM25 sparse encoder, in-memory and Qdrant indexes (same contract tests)
- `src/rag/embedding/`: Voyage and an offline hashing embedder; `src/rag/search/`: fusion, rerankers, searcher
- `src/rag/store/`: manifest + embedding cache (SQLite or Postgres; in-memory for tests) and per-document locks
- `src/rag/eval/`: golden-set metrics (`golden.py`), the answer-evaluation runner (`agent_eval.py`, `questions.py`,
  `scoring.py`, `judge.py`, `live_judge.py`, `results.py`, `report.py`, `permission.py`), RAGAS scoring and drafting (`ragas_eval.py`, `ragas_draft.py`), runs from the
  Evals page (`jobs.py`, its limits, ledger and estimates in `costs.py`, `setups.py`), question sets and AI drafting (`qsets.py`, `draft.py`), injection tests (`safety.py`), release targets (`targets.py`), the load test (`load.py`), the parse check against each document's own text (`parse_check.py`), ALCE citation recall and precision (`citations.py`)
- `src/rag/usage.py`: counts what one answer spends at Voyage; `src/rag/api/freshness.py`: stale-answer protection;
  `src/rag/api/memory.py`: per-person notes; `src/rag/api/evals_view.py`: what the Evals page reads
- `src/rag/security/`: secrets scanning and personal-number masking; `src/rag/tables.py`
- `src/rag/tools.py` + `src/rag/mcp_server.py`: the agent toolbox and its MCP server
- `src/rag/app.py`: builds the whole stack from `.env` and runs indexing/watching
- `src/rag/api/`: the web API; `agent.py` (LangGraph agent), `models.py` (LangChain chat models per provider), `settings.py` + `vault.py` (per-user and workspace settings, encrypted keys)
- `eval/`: golden questions, `sets/` (answer-evaluation sets), `unseen/` (files they need), `safety/` (hostile documents),
  `diff_test/` (diff test scripts), `stress/` (large-table generator); `tests/fixtures/`: sample docs;
  `.github/workflows/ci.yml`: lint, types, tests against real Postgres and Qdrant
- `migrations/001_init.sql`: manifest schema (hash-partitioned chunk table)
- `scripts/`: `make_sample_corpus.py` (synthetic pilot data), `guide_appendix.py` (the Guide's settings and routes
  appendices), `regrade.py`, `live_freshness_check.py`, `chunk_experiment.py`, `noise_test.py`, `library_test.py` (see above),
  `split_fake_secrets.py` (writes test fake keys as two joined strings)
