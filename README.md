# Optimised Advanced RAG

Local-first, production-standard RAG: git-style incremental sync, hybrid retrieval,
code-aware search, agent tools. Sources are read from `SOURCE_PATHS` in `.env`.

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
- [ ] Not verified: Voyage/Azure/LlamaParse/Cohere adapters (tested with mocked HTTP only), OCR of scanned pages,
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
uv pip install -e ".[dev,docling]"         # needed to read PDF / Word / PowerPoint / HTML
```

## Web app (chat, library, search, insights)

```bash
# once: build the UI (Node 20+)
cd web && npm install && npm run build && cd ..

# try it now: offline, free, fictional data, localhost only (demo logins are shown on the sign-in page)
rag serve --demo            # http://127.0.0.1:8000

# for real use: your .env settings (Voyage, Qdrant, ...), your own accounts
rag user-add you@company.com --role admin --name "You"      # asks for a password
rag serve
```

* **Chat** streams the agent's steps (searches, table queries, code lookups), then the answer with numbered
  citations; click a number to see the exact lines. Needs `ANTHROPIC_API_KEY` in `.env`: every message goes to the model, which
  decides what to search, read or query. Without a key chat says so instead of guessing; the Sources page can still
  search inside files. `LLM_MODEL`, `LLM_MAX_TOOL_CALLS` and
  `LLM_PRICE_IN_PER_MTOK` / `LLM_PRICE_OUT_PER_MTOK` (to show cost) are optional.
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
- `src/rag/parsing/`: parser interface, adapters (Docling, Azure, LlamaParse, plain text), router, cache
- `src/rag/ingest/`: normalize -> units -> chunker -> hashing -> diff -> sync -> writer (see `docs/PIPELINE.md`)
- `src/rag/index/`: code-aware tokenizer + BM25 sparse encoder, in-memory and Qdrant indexes (same contract tests)
- `src/rag/embedding/`: Voyage and an offline hashing embedder; `src/rag/search/`: fusion, rerankers, searcher
- `src/rag/store/`: manifest + embedding cache (in-memory and SQLite); `src/rag/eval/`: golden-set metrics
- `src/rag/code/`: live code navigation (glob, sandboxed grep, bounded read); `src/rag/security/`: secrets scanning; `src/rag/tables.py`
- `src/rag/tools.py` + `src/rag/mcp_server.py`: the agent toolbox and its MCP server
- `src/rag/app.py`: builds the whole stack from `.env` and runs indexing/watching
- `eval/`: golden questions; `tests/fixtures/`: sample docs; `.github/workflows/ci.yml`: lint, types, tests
- `migrations/001_init.sql`: manifest schema (hash-partitioned chunk table)
- `scripts/make_sample_corpus.py`: synthetic pilot data
