# Pipeline Plan: how documents get in, stay fresh, and get found

> This is the original **design plan** and the reasons behind it. For how the app works today (including tables, the web app, accounts, deletes, live answers, stale-answer protection, memory notes and the evaluation runner), read [GUIDE.md](GUIDE.md), which is also the *Guide* page in the app. Where this plan and the Guide differ, the Guide is right; the status table at the end says what exists.

Plain-language plan for the RAG system. Part A covers how content is **ingested and kept in sync**.
Part B covers how it is **searched**. Part C covers how we **prove it is accurate**.
Everything here reflects decisions made during planning. Items marked **(verify)** depend on facts
I could not check live (vendor model names, prices); confirm them before relying on them.

---

## 0. Vocabulary (the five words everything depends on)

| Word | Plain meaning |
|---|---|
| **Parser** | An external tool (Docling, Azure Document Intelligence, LlamaParse) that turns a PDF/Word/etc. into Markdown text. We do not write our own PDF reader. |
| **Unit** | One paragraph, table, code block, or list inside the Markdown. |
| **Chunk** | A search-sized card made of one or more consecutive units, about 300-800 tokens, always inside one section. This is what we embed and retrieve. |
| **Hash** | A fingerprint of some text. Same text always gives the same fingerprint. |
| **Embedding** | The list of "meaning numbers" the embedding model returns for a text. It costs money to get. |

---

# PART A: Ingestion and keeping things up to date

## A1. The big picture

```
file changed? -> parse to Markdown -> clean up -> chunk the whole doc -> fingerprint every chunk
   -> compare with last version (git-style diff) -> embed ONLY new text -> write only the differences
   -> swap in the new version all at once
```

Design rule: **the final set of chunks is always exactly what the chunker produces from the new
Markdown.** The diff and the cache only decide which work and writes can be skipped. They never change
the result. That is what makes the system exact.

## A2. Step by step

### Step 1. Find files and detect change
1. Walk the folders listed in `SOURCE_PATHS` (later: connectors feed the same pipeline).
2. Hash each file's bytes. **If it is identical to last time, stop.** No parser cost, no work.
3. For Git repos, use `git diff` between the last indexed commit and the current one to list exactly
   which files changed. Record the commit SHA for citations.
4. Respect ignore rules (`.git`, `.venv`, `node_modules`, build output, media). Ignored files still get
   a metadata-only record so they remain findable by name.
5. Run a secrets scan before anything is sent to an external API.

### Step 2. Parse to Markdown (external parser only)
1. A configurable **router** picks the parser for each file, then falls back down a chain if it fails.
   Order of decisions: path rule (`PARSER_FORCE`), extension rule (`PARSER_BY_EXT`), plain text formats
   (md/rst/txt are read directly, never sent anywhere), scanned PDFs to `PARSER_HARD` (if set), otherwise
   `PARSER_DEFAULT`. A cost guard (`PARSER_MANAGED_MAX_PAGES`) keeps very large documents off paid parsers.
   Everything is set in `.env`; a parser whose credentials are missing is simply not registered and shows
   up as a warning. `rag route` shows the decision for every file without parsing or spending anything.
2. Parsers available: **Docling** (local, free), **Azure Document Intelligence** and **LlamaParse**
   (managed, paid per page), all behind one interface. Adding another is one small class.
3. Store the returned Markdown as `version N` of that document. The previous Markdown is kept, like a
   git blob, so we can always compare.
4. **Cache the parser output by file hash + parser version** (the version includes every setting that
   changes the output, such as OCR on/off or the Azure model). The same bytes are never parsed twice
   with the same configuration, which also stops LLM-based parsers from producing different text for an
   unchanged file.
5. Changing the parser or its settings is a deliberate re-index, never silent.

### Step 3. Clean up (normalize) the Markdown
Remove fake differences before comparing: normalize whitespace and line endings, unicode quotes, stray
page markers, repeated headers and footers, and hyphenation from line wraps. Join text that runs across
page breaks. Page numbers are kept as **metadata**, never as part of the content.

### Step 4. Split into units and track structure
1. Split the Markdown into units: paragraphs, tables, code blocks, lists.
2. Track each unit's **section path** (for example `Billing > Refunds`) from the headings.
3. If a document has no headings (a novel, a scanned book), use hints where they exist (a PDF outline,
   "Chapter N" patterns, numbered headings) and fall back to content-based boundaries (Step 5).

### Step 5. Chunk the **whole** new document
Chunking is cheap CPU work (seconds even for a huge document), so we always redo the whole document and
avoid trying to guess an "affected region". Rules:
1. **Sections are hard boundaries.** A chunk never crosses a heading. This also stops edits from
   rippling across sections.
2. Pack consecutive units into chunks of about **300-800 tokens**. Merge tiny units and split oversized
   ones at sentence boundaries.
3. **Tables** stay whole (or split by row groups with the header repeated). **Code blocks** stay whole
   and attached to the paragraph that explains them.
4. **Cut points depend on content, not on running offsets** (content-defined chunking): after an edit, the
   cut points downstream land in the same places as before, so unchanged text produces identical chunks.
5. **Overlap is dynamic and minimal.** Normal chunks sit on paragraph boundaries and need none. Only when a
   single unit is too large and must be split do we repeat the trailing whole sentence(s), about 10-15% of
   the chunk, never cutting mid-sentence. Overlap text is stored in its own field and is **never part of
   the hash**, so editing one chunk cannot change its neighbour's fingerprint.
6. The chunker is **deterministic and versioned** (`CHUNKER_VERSION`). Same input, same output, always.

### Step 6. Fingerprint every chunk (two different hashes)
| Hash | Computed from | Used for |
|---|---|---|
| **Content hash** | The chunk's own normalized text only | The diff: "is this chunk unchanged?" |
| **Embedding key** | The exact string sent to the embedding model (context prefix + text) + model name + model version | The embedding cache: "have we already paid for this vector?" |

The context prefix is the document title plus section path. So the same paragraph under two different
headings gets two embedding keys (different context, different vector), and renaming a heading
correctly re-embeds just that section.

### Step 7. Compare with the previous version (git-style diff)
1. Take the old ordered list of content hashes and the new ordered list (per document).
2. Run the Myers diff (the algorithm git uses). It finds the smallest set of changes:
   **kept / added / removed**.
3. It compares **ordered lists, not sets**, so repeated paragraphs are normal. If one paragraph is pasted
   three times, there are three chunk records with the same hash, each with its own ID and position.
   When identical copies are added or removed, a fixed tie-break rule (match earliest copies first) keeps
   the result deterministic.
4. **Matching is exact on the words.** There is no fuzzy "almost the same" pairing: a reworded unit counts as
   removed plus added. Only presentation is ignored when comparing (bold marks, bullet symbols, heading marks,
   spacing), because a parser does not write the same page identically twice. Digits, signs, currency, letter
   case and every word still count. A kept passage with new formatting keeps its ID and vector and has its
   stored text refreshed. (The cost is small, and the stored text is always exactly the new text.)
5. **No rebuild on big edits:** unchanged chunks keep their IDs however much else changed. Only an extremely
   large diff falls back to a full re-index of that document.

### Step 8. Embed only what is new
For every **added** chunk:
1. Compute its embedding key and look it up in the **embedding cache**.
2. **Found:** reuse the stored vector. Zero API cost. (This covers moved paragraphs, duplicate paragraphs,
   and identical text in other documents.)
3. **Not found:** call the embedding API, then save the vector under that key.
4. Batch calls and respect rate limits; make every call retryable and idempotent.
5. The cache entry points to a vector already stored in the vector database, so we never keep two full
   copies of every vector.

### Step 9. Write only the differences
| Result of the diff | Action |
|---|---|
| Chunk **kept** | Do nothing to its vector or ID. Update only its metadata (position, page number, previous/next links). |
| Chunk **added** | Insert it into the vector database and the manifest (new ID). |
| Chunk **removed** | Delete it from the vector database and the manifest. |

An unchanged chunk keeps its ID, so citations to it keep working after edits.

### Step 10. Swap the new version in all at once
1. Write everything under a new version number.
2. Flip the document's `active_version` pointer in a single transaction.
3. Searches use only the active version, so nobody ever sees a half-updated document.
4. Keep the previous version briefly for rollback, then garbage-collect it and any unused cache entries.

## A3. What happens for each kind of edit

| Edit | Result |
|---|---|
| Add a paragraph | One new unit; usually 1-2 chunks embedded; the rest untouched |
| Delete a paragraph | The affected chunk(s) rebuilt; stale chunks removed |
| Edit a sentence | That chunk is re-embedded; neighbours untouched |
| Move a paragraph | Old chunk removed and new one added, but its vector comes from the cache, so no embedding cost |
| Insert pages (everything shifts down) | After normalization the later paragraphs are identical, so they are kept; only page-number metadata changes |
| Reformat only (font, margins) | After cleanup the text is identical, so no changes |
| Rename a heading | That section's embedding keys change, so that section is re-embedded (correct, the context changed) |
| Same paragraph pasted several times | Several chunk records, one shared vector, each with its own citation |
| Replace the whole document | Treated as an update of the same path; every old chunk is removed and every new one added |

## A4. How we prove the diff is exact

1. **The key test:** after any edit, the incremental update must produce **exactly the same chunk set** as
   deleting the document and re-indexing it from scratch. Property tests generate random edits (insert,
   delete, edit, move, duplicate, reflow, whitespace-only) and compare both paths. A mismatch fails the
   build.
2. Concrete tests on real data: edit one paragraph of *Pride and Prejudice* and assert exactly one chunk
   changed; insert paragraphs mid-document and assert later chunks keep their IDs and vectors.
3. Idempotency tests: running the same ingest twice changes nothing.
4. Crash tests: kill the job mid-ingest; it must resume cleanly with no half-written version visible.

## A5. Other content types

| Type | Handling |
|---|---|
| **Prose** | Steps above |
| **Code snippets inside documents** | Kept whole, attached to the paragraph that explains them; tagged `code_snippet` + language; exact identifiers are matched by keyword search |
| **Source code files** | Not indexed. Explored live with glob / grep / read tools (see B7) |
| **Tables** | One unit, kept whole; embedded as text with a short description |
| **Spreadsheets/CSV** | A query tool (DuckDB) rather than embedding every row |
| **Images, scans, video** | Out of scope for now; recorded as metadata-only, scanned PDFs flagged "needs OCR" |

## A6. Storage: three different things

| Store | Holds | Technology |
|---|---|---|
| **Manifest** | Documents, versions, sections, chunk records (ID, content hash, position, metadata), job state | PostgreSQL (chunk table partitioned) |
| **Vector index** | Each chunk's dense vector and a sparse (keyword) vector plus filterable metadata | Qdrant |
| **Embedding cache** | Embedding key -> pointer to an existing vector | PostgreSQL table |

---

# PART B: Searching

## B1. The big picture: who does what

| Actor | Job | Chat LLM? |
|---|---|---|
| **Agent (your LLM)** | Decides what to search for, writes the query and filters, reads the chunks, answers, and cites | **Yes** |
| **Embedding model (Voyage)** | Turns the query (and chunks, at index time) into meaning-numbers | No |
| **Vector database (Qdrant)** | Does the similarity math and keyword matching | No |
| **Reranker** | Reads the question and each candidate chunk together and scores how well it answers | No |

The agent calls the search as a **tool**, so it writes the query itself, already knowing the conversation
("what about digital goods?" becomes `refund window digital goods`). No separate query-rewriting model is
required. An optional small rewriter can be added later for non-agent callers if testing shows a benefit.

## B2. Step by step

1. **Agent query.** The agent calls `search_docs(query, filters, top_k)` with optional filters (product,
   version, document type, path).
2. **Filter first.** Access rights, product, version, and type are applied inside the search, not afterward.
   Latest version is preferred by default.
3. **Embed the query.** One call to the same embedding model and version used at index time (marked as a
   "query" input).
4. **Semantic search.** Qdrant compares the query vector with chunk vectors (dot product / cosine
   similarity on normalized vectors) using an approximate nearest-neighbour index (HNSW) for speed. It
   returns the top ~50-100.
5. **Keyword search (BM25).** In parallel, an exact-word search with code-aware tokenization (`retry_payment`
   also matches "retry payment") returns its own top ~50-100. This catches error codes, names, and numbers
   that embeddings blur.
6. **Fuse the two lists (Reciprocal Rank Fusion).** Each chunk gets a score from its rank in each list, so
   a chunk ranked high by either search rises. Fusing by rank avoids comparing incompatible scores.
7. **Rerank.** A cross-encoder reads the question and each of the top fused candidates together and
   re-scores them; keep the best ~5-10. This usually brings the biggest accuracy gain.
8. **Expand context.** For each winner, also fetch the previous/next chunk or the parent section if needed,
   so the agent sees complete context.
9. **Group duplicates.** Chunks with the same content hash collapse into one result that lists every
   citation ("found in 3 places"), so duplicates do not crowd out other answers.
10. **Abstain when weak.** If the best rerank score is below a tuned threshold, return "no sufficient
    evidence" rather than weak chunks.
11. **Return chunks with citations:** document, section, page, line range, version, commit SHA.

## B3. The agent loop (second line of defence)
The first search does not have to be perfect. The agent can: search again with different words, widen or
narrow filters, open a whole section (`read_section`), fetch neighbours (`get_chunk_context`), or switch to
code tools. The loop is capped (12 lookups by default, set per person) and can skip passages already seen
(an option, off until evaluations show it keeps accuracy). If evidence stays weak, the agent says so instead of guessing.

## B4. Why both kinds of search
| | Keyword (BM25) | Semantic (embeddings) |
|---|---|---|
| Good at | Exact names, codes, numbers | Paraphrase ("how long to return an item" finds "45-day refund window") |
| Weak at | Different wording for the same idea | Exact identifiers, fine distinctions (45 days vs 14 days) |

## B5. Known failure modes and our answer
| Failure | Mitigation |
|---|---|
| Question wording differs from the document | Semantic search; the agent rephrases and retries |
| Exact code, ID or number | Keyword search; exact-match code tools |
| Chunk lost its context ("it", "the above") | Title and section path prefix on every chunk; optional cached LLM-written context line |
| Wrong version (v1 vs v2) | Version metadata and filters; latest preferred; cite the version |
| Answer spread over several chunks | Neighbour expansion; the agent loop |
| Tables and numbers | Tables kept whole; query tool for calculations |
| Conflicting or near-duplicate documents | Group duplicates; show all citations; surface conflicts |
| Nothing relevant exists | Abstain |

## B6. Agent tools
`search_docs`, `get_chunk_context`, `get_document_outline`, `read_section`, `list_documents`,
`query_table`, plus code tools below. Exposed through an MCP server and plain function schemas.

## B7. Code: explored live, not indexed
**Decision:** source code is NOT chunked, embedded or stored in the vector index. An agent explores it the way a
developer (or Claude Code) does, with tools that read the files as they are right now:
1. `glob_files`: find files by path pattern (`*.py`, `src/**/test_*.py`, `Dockerfile`).
2. `grep_code`: search file text with a regular expression or plain string (path, line, matching line, optional
   context). Runs in a separate process with a hard deadline, so a hostile pattern cannot hang the server.
3. `read_code`: read only the lines needed (at most 400 per call), usually around a grep hit.
These three work for every language, because they only look at text (no per-language parser to maintain).
Why: code changes constantly, so an index is always slightly wrong and costs money to refresh; exact names and
error strings are what grep is best at; a small repository fits an agent's step budget. Trade-off: vague
"where do we handle X?" questions need the agent to guess good search words, and a very large repository makes
each question slower and more token-hungry. If measurements show that, an embedding index for code can be
added later behind the same tools (it would need its own collection and its own model).
Safety: only files under `CODE_ROOTS`; `..`, outside absolute paths and symlinks that leave a root are refused;
symlinks are never followed; `.env`, private keys and credential files are invisible; secrets inside code are
redacted from results; tools are deny-by-default (trusted callers or `CODE_ACL_GROUPS`).

---

# PART C: Proving accuracy

1. **Golden question set:** 100-300 questions with the correct source chunk(s), covering single facts,
   multi-document questions, version traps, exact-identifier lookups, doc-vs-code conflicts, and
   unanswerable questions (the right answer is "not found"). Written separately from the system and never
   tuned after seeing how it behaves.
2. **Retrieval metrics:** recall@k (is the right chunk in the top k?), MRR, nDCG. Measured on retrieval
   alone, separate from how the LLM answers (the two novels are famous, so answer quality there cannot
   prove retrieval; measure the retrieval directly).
3. **Answer metrics:** faithfulness to retrieved text, citation correctness, and correct abstention. (Built as the answer-evaluation runner: exact checks for facts and abstention, a rubric-based judge for explanations, per-answer time, tokens and cost; see GUIDE.md 2.14.)
4. **Debug view:** for any question, show the query, both candidate lists, scores before and after
   reranking, and what the agent received.
5. **One change at a time:** chunk size, embedding model, reranker, thresholds. Keep only what the numbers
   support. A CI gate blocks regressions.
6. **Bake-offs on real data:** embedding models, rerankers, and parsers (Docling vs Azure vs LlamaParse).
7. **Online feedback:** thumbs, reformulations, and no-answer rates feed back into the golden set.
8. Target agreed up front (for example recall@10 above 90% on the golden set); failures are reported, not
   hidden. No accuracy number is promised before it is measured on this data.

---

# PART D: Decisions already made

- External parsers only (Docling first; Azure Document Intelligence and LlamaParse adapters).
- Exact diff, no fuzzy matching.
- Re-chunk the whole changed document; hash every chunk; diff the hashes; embed only new text; write only
  differences; swap versions atomically.
- Two hashes: content hash (diff) and embedding key (cache).
- Every occurrence keeps its own record and citation; duplicates share one vector.
- Hybrid search (dense + BM25) fused with RRF, then cross-encoder rerank.
- The agent writes the queries and iterates; abstain on weak evidence.
- Code gets its own index and tools; images, OCR and video are out of scope for now.
- Everything vendor-specific sits behind an interface and is configured in `.env`.

## Things to verify before building on them
- Exact Voyage embedding and rerank model names, dimensions, and prices.
- Azure Document Intelligence and LlamaParse current pricing and data-handling terms.
- Whether the sandbox allowlist permits the parser and embedding endpoints.

## Build order
1. Parser adapter (Docling) and the clean-up step.
2. Deterministic chunker.
3. Chunk hashing, diff, and the "incremental equals full rebuild" tests.
4. Manifest tables and the atomic version swap.
5. Embedding cache and the Voyage embedder.
6. Qdrant dense + keyword index.
7. Golden question set and the retrieval metrics.
8. Search pipeline: filter, hybrid, fuse, rerank, expand, group, abstain.
9. Agent tools and the MCP server.
10. Python code track.
11. Scale and hardening: resumable jobs, load tests, backups, dashboards.


---

# Implementation status (what exists in code today)

| Area | State |
|---|---|
| Parser router + cache; Docling/Azure/LlamaParse adapters | Built. Docling checked on small digital PDF, Word and HTML files; Azure/LlamaParse tested with mocked HTTP only. |
| Normalize, units, chunker, hashing, Myers diff | Built; randomized property tests (incremental update equals full rebuild). |
| Index writer (kept/added/removed, metadata patching, atomic manifest commit, dirty-marker auto-repair) | Built; crash-injected at every step on both index backends. |
| Hybrid search: dense + BM25, RRF fusion, rerank (with section context), duplicate grouping, neighbour context, abstention | Built and tested on both backends. |
| Evaluation: 60 golden questions, hit@k / MRR / recall, abstain-threshold sweep, regression floor | Built. Offline stand-ins score hit@5 = 0.91. Measure again with real embeddings and a real reranker. |
| Live code navigation: `glob_files`, `grep_code` (sandboxed process, deadline), `read_code` | Built; no code is chunked or embedded; language-agnostic. No symbol tools: grep patterns such as `def name` cover them. |
| CSV/TSV/XLSX: a searchable summary in the index; exact answers from DuckDB (`describe_table`, `query_table`, `query_tables` to join several files) over a disposable Parquet cache, queried in a separate process that is killed on a time or memory breach. Small files: cell-by-cell secret redaction (about 3 MB/s). Big CSV/TSV (over 200 MB): converted by DuckDB at disk speed with per-column secret masking | Built. Conversions and queries each run in their own watched process (killed at 1.5 GB or on timeout), one at a time, so a 4 GB VM stays up; measured 6.3 GB CSV (45M rows): converted in 18 s with a 395 MB peak, queries 0.1-0.9 s. Excel above 100 MB is refused. The 1 TB case is not measured (estimated ~50 min to convert, ~350 GB of cache). Not built: database/warehouse connector, partitioned Parquet for incremental appends. |
| Secrets scanning (redact / skip / off): before chunking, on file and table reads, and as a local pre-check that keeps files with findings off paid parsers | Built; pattern-based safety net, not a guarantee. Images and scanned pages cannot be checked. |
| Agent toolbox (12 tools: `search_docs`, `get_chunk_context`, `read_section`, `get_document_outline`, `read_file_range`, `list_documents`, `describe_table`, `query_table`, `query_tables`, `glob_files`, `grep_code`, `read_code`; the web app adds `find_uploaded_files` and `replace_uploaded_file`) and MCP server (stdio) with permission groups | Built; verified with a real MCP client over stdio. |
| Indexing: change check without hashing, parallel preparation, watch mode, resumable runs, per-file failure isolation, request rate limit, search tracing | Built. |
| Local backup/restore; Postgres manifest | Backup built and tested. Postgres written to the same contract; needs a live database to run its test. |
| Web app: accounts, chat agent with cited answers, shared and personal files, sealed keys, live progress | Built (see GUIDE.md). Answers whose files later changed are flagged and the model is told once (per-file `content_at`, answer tags, an appended notice). Per-person memory notes. |
| Answer evaluation: question sets (EBA 49, budget 18, CSV 21, unseen 15), runner with the owner's key permission, exact checks, model judge with rubric, a person's grades to validate it, results store, before/after verdict, full Evals page (start runs with estimate, limits and stop; custom questions; setups and make-default; blind grading) | Built (Part C, point 3). The judge is unvalidated until a person has graded at least 25 answers. |

Not built: distributed ingestion workers / queue (Temporal), OCR and vision, a type-resolved code index (SCIP or
tree-sitter), trigram exact search, RAGAS/DeepEval/Langfuse on top of the evaluation runner (the Evals page itself is built), authentication for the MCP server beyond the
configured group list, `git diff` change detection and commit SHAs in citations (file hashes are used instead),
metadata records for ignored files, rollback to an earlier version and a version history of uploads,
"latest version preferred" ranking, automatic escalation between docs and code search,
surfacing doc-versus-code conflicts, faithfulness scoring with a validated judge (the judge exists, validation is pending),
and a 100-300 question retrieval golden set (there are 60; the answer sets have 103 questions in all).
Spreadsheets are queried with DuckDB over a Parquet cache. `rag gc` removes unused cached vectors.

Known limits: the app and the tests use a Qdrant **server** (there is no embedded mode); the offline embedder is
lexical, not semantic. Measured on an in-memory index earlier, brute-force search slowed with size (p50 about 140 ms at
2.7k chunks); a Qdrant server with HNSW is the path for size.
