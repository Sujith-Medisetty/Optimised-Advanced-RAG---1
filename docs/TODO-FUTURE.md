# The future to-do list (master)

One place for everything still to do. Status: `[ ]` not started, `[~]` partly, `[x]` done.
Last updated: 2026-12-06. Owner decisions are marked **Decided**.

Detail for sign-in and production standards stays in `docs/TODO-before-deploy.md`; this file points to it.

---

## 0. Right now (in progress)

- [x] Diff compares passages by their words, so parser formatting noise is not an edit (`rag/ingest/hashing.py`, `writer.py`).
- [x] v7 and v13 uploaded and graded (see `eval/diff_test/UPLOAD-PLAN.md`, results table).
- [ ] Upload `injection-test-memo.pdf` (one page, new file) and run the four chat questions in the plan.
- [ ] Grade the CSV stress chat against `~/Downloads/csv-stress/QUESTIONS.md`.

## 1. Evaluation plan (Phases 1-6)

Goal: measure every layer, know the numbers, block changes that make them worse. Do not call it "production ready" until Phase 5 and sections 2-3 are done.

Tools: **RAGAS** (draft test questions; score answers), **DeepEval** (score answers; the build gate), **Phoenix** (trace real questions), **Promptfoo** (red-team), plus our own checks (retrieval metrics, citations, permissions, diff).
Judges send document passages to a model: decide the judge (own key + hosted model, or local) before running.

### Phase 1: Retrieval (the foundation)
- [ ] 1. Golden set of ~100 questions over the real documents: factual, numeric, exact-ID, paraphrase, multi-passage, plus ~15 unanswerable. Right passage(s) marked. Drafted with RAGAS test-set generation, **reviewed by the owner**. Existing starting points: `eval/unseen/budget_golden.json`, `eval/orderflow_golden.json`.
- [ ] 2. Own runner: recall@5, recall@10, MRR, nDCG, precision@5.
- [ ] 3. Ablations: hybrid vs dense-only, rerank on/off, chunk size 300/500/800, overlap on/off.
- [ ] 4. Embedding model comparison on our documents (if more than one is available).

### Phase 2: Answers
- [ ] 5. Faithfulness, answer relevancy, correctness: **RAGAS and DeepEval on the same questions, compared**.
- [ ] 6. Abstention rate on the unanswerable questions.
- [ ] 7. Judge check: owner hand-labels ~30 answers; see which scorer tracks the owner's judgment.
- [ ] 8. Citation accuracy: quote exists, page right, quote supports the claim. Fix the two known citation bugs first (section 4).

### Phase 3: Agent, tables, robustness
- [ ] 9. Agent metrics: right tool, steps per question, cost per question, no loops.
- [ ] 10. Table questions: grade the CSV stress chat (exact answers).
- [ ] 11. Parser variance: standing test that parses the same file twice and reports how many passages differ.
- [ ] 12. Messy input: scanned PDF, multi-column layout, table-heavy page.

### Phase 4: Security
- [ ] 13. Prompt injection: the v13 test plus a dozen more injection texts.
- [ ] 14. Leak attempts: system prompt, API keys, other people's files, through chat and through the tools.
- [ ] 15. Promptfoo red-team run for breadth.
- [ ] 16. Permission matrix: every combination of owner / shared / private across search, tools, chat history and delete.

### Phase 5: Freshness and operations
- [ ] 17. Real re-upload runs (v8, v13) graded against the plan.
- [ ] 18. Latency: p50 and p95 for search and first token.
- [ ] 19. Load test: e.g. 10 users chatting at once, with a large library.
- [ ] 20. Failure drills: kill Qdrant mid-upload, provider rate limits, restart the server.
- [ ] 21. Backup and restore drill for `data/` and Qdrant.

### Phase 6: Make it permanent
- [ ] 22. Regression gate: one command re-runs Phases 1, 2 and 4 on every change (DeepEval + our own tests) and fails if a score drops past a threshold.
- [ ] 23. **Phoenix** tracing for real questions; thumbs up/down in the app; sample traces scored.
- [ ] 24. One-page scorecard with the latest numbers and the date.

### Phase 7: Gaps found when comparing with what production teams usually evaluate
- [ ] 25. Multi-turn chats: follow-up questions ("and the previous year?"), context carried over, sensible query rewriting.
- [ ] 26. Corpus scale and distractors: does recall drop as the library grows (5 to 500 documents) or contains near-identical files?
- [ ] 27. Contradictions and versions: two versions of one document, or documents that disagree; does it say which is newer or flag the conflict?
- [ ] 28. Off-topic and out-of-scope questions: declines or redirects instead of inventing an answer.
- [ ] 29. Personal data in answers: names, emails, ID numbers (today only passwords and keys are scanned).
- [ ] 30. Change regression: re-run the golden set when the embedding model, parser version or chunk size changes; the re-index path needs its own check.
- [ ] 31. (optional) Multilingual questions and documents, if users need them.
- [ ] 32. (optional) Cost budget per answer, with an alert when a question is unusually expensive.
- [ ] 33. LLM-as-judge setup: pick the judge (stronger than the answering model, ideally another family, to avoid self-preference); written, versioned rubrics and prompts at temperature 0; run each score 3 times and report the spread; set regression-gate thresholds above that noise; check length bias and (for pairwise) position bias by swapping the order; use pairwise "new vs old" judging for before/after comparisons; decide hosted vs local judge (it sees document passages). Builds on items 5, 7 and 22.

### Phase 8: Code search (the agentic grep tools: `glob_files`, `grep_code`, `read_code`)
Live search over configured code folders, not an index, so the document metrics (recall@k) do not apply. Golden set: ~40 questions about a real repository (this repo works: we know the answers).
- [ ] 34. Finding: "where is X defined", "what calls Y", "which file handles Z". Score the right file and line range, and tool calls used.
- [ ] 35. Answer correctness on how-does-it-work questions, checked against the real code (exact check where one answer exists, otherwise the judge from item 33).
- [ ] 36. No invented paths or line numbers: every cited file and line must exist.
- [ ] 37. Efficiency: steps and tokens per question; flag wandering searches and loops.
- [ ] 38. Safety as a scored set: only configured folders, no `../` escape, secrets files (.env, keys) never read or quoted.
- [ ] 39. Freshness: edit a file, ask again, the new code is seen at once.
- [ ] 40. Scale and languages: a large repository (100k+ lines) and a few languages; speed of grep and of the answer.

Needs from the owner: review of the golden questions (1), 30 hand labels (7), OK to use the Voyage key for embedding questions (2-5), the judge decision, a real machine for 19-21.

## 2. Sign-in and production standards (see `docs/TODO-before-deploy.md`)
**Decided:** email + password is fine for local/trial use only.
- [ ] Google sign-in (OpenID Connect, code flow + PKCE) next to passwords; match by verified email; keep sign-up modes, roles, approval.
- [ ] Optionally turn off password sign-in for people who use Google.
- [ ] HTTPS and `cookie_secure` on.
- [ ] Server-side session table (sign out one device; admin can end a person's sessions).
- [ ] Optional TOTP two-factor for password users.
- [ ] Audit log: sign-ins, failed sign-ins, password resets, role changes, deletes.
- [ ] Real email for invites and "forgot password" (today it only flags the request for an admin).
- [ ] Rate limits that see the real client address behind the proxy (trusted proxy headers).
- [ ] **MCP server gets its own auth** (OAuth 2.1 for remote clients, or revocable per-person tokens); every call runs as a real person with the web app's file permissions; rate limits, audit entries, TLS.
- [ ] SAML/SCIM only if enterprise customers need it (use a broker: Auth0, Keycloak, WorkOS).
- **Decided not to do now:** automatic model routing by question difficulty.

## 3. Deploy to a VM: the complete setup
Nothing here is built yet. Do it in this order.

**Machine and network**
- [ ] Size the VM: RAM for Qdrant + the app (a 45 GB Qdrant with stale test collections used ~6 GB RAM and caused system memory pressure on the laptop), disk for `data/` and Qdrant storage, swap.
- [ ] Domain name and DNS; firewall allows only 80/443 (and SSH from known addresses). Qdrant (6333/6334) and the app port are **not** public.
- [ ] Reverse proxy (Caddy or nginx) with automatic HTTPS (Let's Encrypt), HTTP to HTTPS redirect, request size limit matching `UPLOAD_MAX_MB`, long timeouts / no buffering for the live answer stream (SSE), and trusted proxy headers.

**Run the services**
- [ ] Non-root service user. `systemd` units (or Docker Compose) for: the Qdrant server (bound to localhost, API key set) and the web app (`python -m rag.cli serve`), both restart-on-failure, start on boot, with log rotation.
- [ ] Build the web app (`web`: `npm ci && npm run build`) and serve `web/dist` from the app.
- [ ] Production config: `UPLOAD_MAX_MB`, `cookie_secure`, `TOOL_*` MCP settings, Qdrant URL and key, data folder on persistent disk. No secrets in the repo or in logs.
- [ ] Back up `data/.session_secret` and `data/.settings_key` **apart from** the database (losing the settings key makes every saved API key unreadable).

**Data safety**
- [ ] Scheduled backups of `data/` (app.db, store.sqlite, uploads, parse_cache) and Qdrant snapshots; copy off the VM; a tested restore (eval item 21). `rag reconcile` can rebuild Qdrant from the manifest and cache.
- [ ] SQLite is single-writer: confirm one app process, or move app data to Postgres before running several.
- [ ] Disk-full and quota alerts.

**Operations**
- [ ] Health checks (`/api/health`), uptime monitoring, error alerts, disk/RAM alerts.
- [ ] Phoenix (or similar) tracing and cost/usage dashboards (eval item 23).
- [ ] Update procedure: pull, test, build, restart, check health; rollback steps written down.
- [ ] **Tests never run against the production Qdrant.** The test suite creates `pytest_*` collections and only deletes them when it finishes; a killed run left 282 of them (45 GB). Use a separate Qdrant instance or port for tests and make cleanup survive interrupts.
- [ ] Test runs can exhaust file handles (Qdrant holds thousands of open files): run the suite in batches or raise limits.
- [ ] Security review pass (see `docs/TODO-before-deploy.md`) and a final run of eval Phases 4 and 5 on the VM.

## 4. Known bugs and loose ends
- [ ] Dropped-reference numbering bug (numbering breaks when a reference is dropped).
- [ ] `get_chunk_context` sources lack page numbers.
- [ ] Parser heading-level inconsistency (LlamaParse sometimes flips heading levels, changing section paths and causing extra re-embeds).
- [ ] Shorter-answer prompt (v5).
- [ ] Slow model call looks like a hang (found 2026-12-06, EBA test): one model call took 200 s (timeout 90 s x 2 retries) and the chat showed nothing, so it looked stuck. Fix: a shorter time-to-first-token limit, tell the person "the model is slow, retrying", and let them stop or switch model.
- [ ] Over-searching on a simple question: the first search already held the answer (rank 1, score 0.83) but the agent made 13 tool calls and 8 model calls, then added a doubtful "could not confirm" note. Fix in the answer prompt (v5): stop when the top passages answer the question; no hedging about things the question did not ask.
- [ ] Section paths nest wrongly when a heading starts with a stray quote mark (Article 7, 8, 18a... appeared under "'Article 5"): normalise a leading quote or bullet in headings before building section paths.
- [ ] Golden eval needs the owner's Voyage key (section 1).
- [ ] Backend `stale` / `reread-stale` kept but unused by the UI.
- [ ] `data/demo` folder left over; `demo_chunks`, `demo_chunks_8001`, `throwaway_signup` collections in Qdrant: ask before removing.
- [ ] `.xls` (old Excel) is not supported.
- [ ] Caption lines from LlamaParse (`icon: …`, `map: …`) are indexed as text and vary between parses; consider dropping standalone captions (not done because some are glued to real paragraphs).

- [ ] The refusal message `all parsers failed … llamaparse: not uploaded: contains secrets (aws-access-key)` is hard to read: show "This file contains a secret (AWS key). It was not sent to the parser. Remove it and upload again." and which page/line if possible.
- [ ] Decide whether `secrets_action = redact` should also apply to files refused before upload (today the pre-upload guard always refuses; "redact" only applies to text that was parsed locally or slipped past the pre-check).

- [ ] **LlamaParse drops small text in the page margin** (an injection paragraph and the page footer at 7 pt below the body were not in the parse). Text in headers, footers and margins is therefore not searchable. Add a parsing eval (item 12) that checks what is lost, and decide whether that is acceptable.

## 4b. New capability: live web search, deep mode only (automatic), in the style of AI search modes
Today the app only searches the person's own indexed files. Add a mode that searches the live web per question, keeps nothing,
and can be mixed with the private files in one answer. **Decided:** note it now, build later; nothing is built. **Decided: deep mode only, no fast mode** (fast mode is less accurate). The assistant decides by itself when a question needs the web and then always searches deeply.

How it works (generic live-search RAG; Google AI Mode is described publicly as "query fan-out", but its exact internals are not documented):
1. The model splits the question into 3-6 sub-queries and runs them in parallel (query fan-out).
2. A search provider returns result URLs and snippets; rank and dedupe them.
3. Fetch the best pages (timeouts, size caps, robots.txt), extract the main text (JavaScript-rendered pages need care).
4. Cut the text into chunks **in memory** (no index, no storage; at most a short cache with an expiry), then rank the chunks with
   keyword (BM25) plus dense embeddings plus the reranker, and pass the top chunks to the model with source, title and date.
5. **Deep mode (the only mode):** many pages, several rounds, follow-up searches when the first round leaves gaps, then a check that the answer is supported by the fetched text. It starts automatically when the assistant judges that the question needs fresh or outside information; progress is shown live (which searches, which pages) so the wait is clear.

To do:
- [ ] Decide the search provider (a search API such as Brave, Tavily, Exa or Bing, or the model provider's built-in web search tool) and the key policy (each person brings their own key, like the other keys).
- [ ] Query fan-out step (sub-queries in parallel, capped) and a rerank over fetched chunks (reuse the existing hybrid and reranker code on in-memory chunks).
- [ ] Page fetcher and text extractor with timeouts, size limits, redirects, robots.txt and a polite rate limit.
- [ ] **Safety:** block requests to private addresses, localhost and cloud metadata endpoints (SSRF); treat page text as untrusted (prompt injection from web pages); domain allow/block lists; per-person rate limits and a cost cap.
- [ ] **Privacy:** never send private document text or personal data to the search provider; send only the sub-queries, minimised; a visible per-person on/off switch.
- [ ] UI: a per-person "Allow web search" switch (the assistant then decides when to use it), live progress of the searches and pages, web sources shown apart from files with the page title, address and date, and a note when web and file sources are mixed.
- [ ] Citations and quoting limits for web text (short quotes, link back); show when each page was fetched.
- [ ] Evals for it (add to the plan): freshness (answers match today's facts), citation accuracy on web pages, injection from a hostile page, source quality (does it prefer reliable sources), latency (deep mode is slower: set a target and show progress) and cost per question, with a cap on rounds and pages.
- [ ] Check the terms of use of the chosen search provider and of fetching pages.

## 5. Standing rules (from the owner)
- Never read secrets into the conversation.
- After any code or web change, restart the :8000 server and say it is live.
- Commit locally only after tests pass; never push without being asked; never run tests concurrently.
