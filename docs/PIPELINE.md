# Pipeline Plan: how documents get in, stay fresh, and get found

> This is the original **design plan** and the reasons behind it. For how the app works today (including tables, the web app, accounts, deletes, live answers, stale-answer protection, memory notes and the evaluation runner), read [GUIDE.md](GUIDE.md), which is also the *Guide* page in the app. Where this plan and the Guide differ, the Guide is right; the status table at the end says what exists.

Plain-language plan for the RAG system. Part A covers how content is **ingested and kept in sync**.
Part B covers how it is **searched**. Part C covers how we **prove it is accurate**.
Everything here reflects decisions made during planning, corrected (2026-12-08) to describe what the code does.
Facts that depend on vendors (model names, prices) are listed under **Things to verify** at the end of Part D.

---

## 0. Vocabulary (the five words everything depends on)

| Word | Plain meaning |
|---|---|
| **Parser** | An external tool (Docling, Azure Document Intelligence, LlamaParse) that turns a PDF/Word/etc. into Markdown text. The web app uses LlamaParse only; Markdown and text files are read directly. We do not write our own PDF reader. |
| **Unit** | One heading, paragraph, list, table, code block, quote or HTML block inside the Markdown. |
| **Chunk** | A search-sized card made of one or more consecutive units, about 500 tokens by default (never above 800, not cut before 120), always inside one section. This is what we embed and retrieve. |
| **Hash** | A fingerprint of some text. Same text always gives the same fingerprint. |
| **Embedding** | The list of "meaning numbers" the embedding model returns for a text. It costs money to get. |

---

# PART A: Ingestion and keeping things up to date

## A1. The big picture

```
file changed? (size + modified time, then sha256) -> parse to Markdown (cached) -> scan for secrets
   -> clean up -> chunk the whole doc -> fingerprint every chunk -> compare with last version (git-style diff, by words)
   -> embed ONLY new text -> write only the differences (document marked dirty first)
   -> commit the manifest in one transaction
```

Design rule: **the final set of chunks is always exactly what the chunker produces from the new
Markdown.** The diff and the cache only decide which work and writes can be skipped. They never change
the result. That is what makes the system exact.

## A2. Step by step

### Step 1. Find files and detect change
1. Walk the folders listed in `SOURCE_PATHS` (later: connectors feed the same pipeline).
2. Compare size and modified time with what is stored; if both match, stop without even hashing. Otherwise hash
   the bytes (sha256): **the same hash and settings means no work** (only the new size and time are recorded). If
   only access, owner, product or version changed, one bulk metadata update is made, with no parsing or embedding.
3. Git repositories are treated like any folder: change is detected by size, modified time and hash. (`git diff`
   change detection and commit SHAs in citations are not built.)
4. Respect ignore rules (`.git`, `.venv`, `node_modules`, caches, `build`, `dist`, and a `.ragignore` file).
   Unsupported types (images, media, binaries) are skipped as *excluded*; no record is kept for them. Source code
   is never indexed (see B7).
5. Secrets: before a file is sent to a paid parser, a local scan refuses it if it contains a detectable secret (or
   cannot be checked); the previous version stays searchable. After parsing, the text is scanned again before
   anything is embedded: *redact* (default) masks each match, *skip* refuses the file, *off* disables it. Text
   inside images cannot be checked.

### Step 2. Parse to Markdown (external parser only)
1. A configurable **router** picks the parser for each file, then falls back down a chain if it fails.
   Order of decisions: path rule (`PARSER_FORCE`), extension rule (`PARSER_BY_EXT`), plain text formats
   (md/rst/txt are read directly, never sent anywhere), scanned PDFs to `PARSER_HARD` (if set), otherwise
   `PARSER_DEFAULT`. A cost guard (`PARSER_MANAGED_MAX_PAGES`, 0 = off) keeps PDFs with more pages than the
   limit off paid parsers. On the command line everything is set in `.env` (the web app always uses LlamaParse,
   and admins set its mode and page limit in Settings); a parser whose credentials are missing is simply not registered and shows
   up as a warning. `rag route` shows the decision for every file without parsing or spending anything.
2. Parsers available: **Docling** (local, free), **Azure Document Intelligence** and **LlamaParse**
   (managed, paid per page), all behind one interface. Adding another is one small class.
3. The returned Markdown is kept in the parse cache. The diff never compares Markdown: it compares the new chunk
   list with the chunk list stored in the manifest. After a replace or a re-read, the old version's parsed text is
   deleted (unless another indexed file has the same content).
4. **Cache the parser output by file hash + parser version** (the version includes every setting that
   changes the output, such as OCR on/off or the Azure model). The same bytes are never parsed twice
   with the same configuration, which also stops LLM-based parsers from producing different text for an
   unchanged file.
5. A parser change (or a change to its settings) applies to files read from then on: their cache key changes, so
   they are parsed again. Files already indexed keep their earlier reading until they are replaced or read again.

### Step 3. Clean up (normalize) the Markdown
Remove fake differences before comparing: line endings, Unicode form (NFC), invisible characters, tabs and runs of
spaces, page-break markers, parser comments, running headers and footers and bare page numbers (short lines repeating
8 or more times), and hyphenation from line wraps. Join text that runs across page breaks. Fenced code and tables are
never reflowed. For Markdown/text files and table summaries, header stripping and de-hyphenation are off (their text
is authored, not printed). Curly and straight quotes are not unified. Page numbers are kept as **metadata**, never as
part of the content.

### Step 4. Split into units and track structure
1. Split the Markdown into units with a standard CommonMark parser: headings, paragraphs, lists, tables, code
   blocks, quotes, HTML. Any line the parser gives no unit becomes its own unit, so no text is lost. HTML tables
   become pipe tables, one row per line.
2. Track each unit's **section path** (for example `Billing > Refunds`) from the headings.
3. Heading text is cleaned of formatting, and dotted numbering ("1.2", "2.4.1") puts a numbered section under its
   numbered parent when the parser's levels are inconsistent. A document with no headings is a single section, cut
   only by the content-defined rule in Step 5 (PDF-outline and "Chapter N" detection are not built).

### Step 5. Chunk the **whole** new document
Chunking is cheap CPU work (seconds even for a huge document), so we always redo the whole document and
avoid trying to guess an "affected region". Rules:
1. **Sections are hard boundaries.** A chunk never crosses a heading. This also stops edits from
   rippling across sections.
2. Pack consecutive units into chunks of about **500 tokens** (never above 800; no cut before 120). A too-short
   last chunk of a section joins the one before. Oversized units are split first: paragraphs at blank lines, then
   by sentence.
3. **Tables** stay whole when they fit (otherwise split by row groups with the header repeated). **Code blocks**
   stay whole when they fit (otherwise split by line groups inside the same fence); **lists** split by item. A code
   block is packed with its neighbours like any other unit.
4. **Cut points depend on content, not on running offsets** (content-defined chunking): after an edit, the
   cut points downstream land in the same places as before, so unchanged text produces identical chunks.
5. **Overlap is dynamic and minimal.** Normal chunks sit on paragraph boundaries and need none. Only when a
   single unit is too large and must be split do we repeat the trailing whole sentence(s) of the previous
   piece, at most 12% of the target size (about 60 tokens), never cutting mid-sentence. Overlap text is stored in
   its own field and is **never part of the hash or the embedding**, so editing one chunk cannot change its
   neighbour's fingerprint.
6. The chunker is **deterministic and versioned**: the pipeline version combines the code revision
   (`PIPELINE_REVISION`, now 6), `CHUNKER_VERSION`, every chunk size and cleanup setting, the keyword-tokenizer
   version and the embedding model. Changing any of them marks existing files as read by an older version; **Read
   again** on Sources (or `rag index`) brings them up to date. Same input, same output, always.
7. Every chunk records its own first and last page and its lines in the original file, also when a block is split
   or runs across a page break (page breaks inside code fences are counted). A table split by rows is cited by its
   own rows; a Docling table is cited from the page it starts on. A table that continues on the next page with no
   header takes the header of the table before it, but never across a new section heading. A heading with no text
   of its own directly above a sub-heading is not a chunk; it lives on in the section path.

### Step 6. Fingerprint every chunk (three fingerprints)
| Hash | Computed from | Used for |
|---|---|---|
| **Word fingerprint** | The chunk's words only (emphasis, bullet and heading marks, spacing ignored) | The diff: "is this chunk unchanged?" |
| **Content hash** | The chunk's exact text | Stored with the chunk; groups identical results in search |
| **Embedding key** | Model name + model version + the exact string sent to the model (`Title > Section`, a blank line, the text) | The embedding cache: "have we already paid for this vector?" |

The context prefix is the document title plus section path. So the same paragraph under two different
headings gets two embedding keys (different context, different vector), and renaming a heading
correctly re-embeds just that section.

### Step 7. Compare with the previous version (git-style diff)
1. Take the old ordered list of word fingerprints (from the manifest) and the new one (per document).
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
   stored text refreshed. (The cost is small, and the stored text is always exactly the new text.) A pipeline change (revision, cleanup,
   chunking, keyword tokenizer, model) rewrites all kept chunks, with vectors served from the cache where the key is
   unchanged.
5. **No rebuild on big edits:** unchanged chunks keep their IDs however much else changed. Only an edit distance
   above 3,000 chunks (`DIFF_MAX_EDIT_DISTANCE`) falls back to a full re-index of that document; the vector cache
   still prevents paying twice.

### Step 8. Embed only what is new
For every **added** chunk, and every kept chunk whose title or section changed:
1. Compute its embedding key and look it up in the **embedding cache**.
2. **Found:** reuse the stored vector. Zero API cost. (This covers moved and duplicated paragraphs that stay under
   the same heading, and identical text in another file with the same title and section path; the same text under a
   different title or heading gets its own vector.)
3. **Not found:** call the embedding API, then save the vector under that key.
4. Embed in rounds of up to 128 texts (Voyage requests of 64 texts by default, `VOYAGE_BATCH_SIZE`), saving vectors
   after every round so a failure loses nothing already paid for; an optional requests-per-minute cap
   (`EMBED_MAX_RPM`) protects the plan's rate limit; failed calls are retried.
5. The cache stores the full vector (a table in SQLite or Postgres), separate from Qdrant. Vectors no chunk uses any
   more are deleted when a file is deleted, replaced or read again, and by `rag gc`.
6. Changing the embedding provider, model or vector size starts a new Qdrant collection, deletes the old collection
   and every cached vector, and re-embeds every file with its owner's key (admins must confirm; refused while files
   are processing). Parsed text is reused, so nothing is parsed again.

### Step 9. Write only the differences
| Result of the diff | Action |
|---|---|
| Chunk **kept** | Same ID and vector. Only the payload fields that changed (position, pages, lines, section) are updated, in batches of up to 256 operations per call. If only its formatting changed, its text is refreshed and its vector reused; if its section or title changed, it is re-embedded under the same ID. |
| Chunk **added** | Upserted into Qdrant (256 points per call) under a new ID derived from (document, version, position, content hash), so a retry computes the same IDs. |
| Chunk **removed** | Deleted from Qdrant. |

The manifest's chunk list is replaced as a whole at the commit (Step 10). An unchanged chunk keeps its ID, so
citations to it keep working after edits.

### Step 10. Write in a crash-safe order, then commit in one step
1. Mark the document *dirty* → upsert new and re-embedded chunks → update kept chunks' payloads → delete removed
   chunks → **commit the manifest in one transaction** (new version number; clears the dirty mark). Each document is
   locked (an OS file lock) while it is synced, updated or removed, so the upload worker and a watcher never write
   the same document at once.
2. If anything fails before the commit, the manifest still describes the previous version; the next update of that
   document (or `rag reconcile`) first rewrites the index from the manifest.
3. While the writes run, a search can briefly see the old and new forms of an edited chunk side by side, but never a
   missing chunk.
4. Nothing is kept for rollback: after a replace or a re-read, the old version's parsed text and the cached vectors
   no chunk uses any more are deleted; `rag gc` removes any unused vectors left.
5. A file's `content_at` (used to warn chats that quoted it) moves only when chunks were added or removed; a re-read
   that only fixes pages, lines or splitting does not, so chats are not warned for nothing.

### Step 11. Removing a document
Removal marks the document dirty first, deletes its points (and any strays) from Qdrant, then its manifest rows; an
interrupted removal is repaired on the next sync or `rag reconcile`. Deleting an uploaded file also deletes its
parsed text (unless another file has the same content), a table's Parquet copy, the file, its record and run
history, and its cached vectors unless another chunk still uses the same embedding key. A file that is queued or
being indexed cannot be deleted (409).

## A3. What happens for each kind of edit

| Edit | Result |
|---|---|
| Add a paragraph | One new unit; usually 1-2 chunks embedded; the rest untouched |
| Delete a paragraph | The affected chunk(s) rebuilt; stale chunks removed |
| Edit a sentence | That chunk is re-embedded; neighbours are usually untouched (a cut point next to the edit can move) |
| Move a paragraph | Old chunk removed and new one added; if it lands in an identical chunk under the same heading, its vector comes from the cache (no embedding cost), otherwise it is embedded |
| Insert pages (everything shifts down) | After normalization the later paragraphs are identical, so they are kept; only page-number metadata changes |
| Reformat only (font, margins, or a parser moving bold marks and bullets) | After cleanup and word matching nothing is re-embedded; a kept chunk whose formatting changed has its stored text refreshed |
| Rename a heading | That section's embedding keys change, so that section is re-embedded (correct, the context changed) |
| Same paragraph pasted several times (same section) | Several chunk records, one shared vector, each with its own citation; search shows them as one result with every place listed |
| Replace a file (Sources, or attached in chat) | Same file ID and path; the new text is diffed against the old, so unchanged chunks keep their IDs and vectors. The new file must have the same extension, counts against the person's storage quota (the old size is given back) and is refused while the file is processing. Afterwards the old version's parsed text and unused vectors are deleted. Earlier chat answers are flagged only if chunks were added or removed. |

## A4. How we prove the diff is exact

1. **The key test:** after any edit, the incremental update must produce **exactly the same chunk set** as
   deleting the document and re-indexing it from scratch. Property tests generate random edits (insert,
   delete, edit, move, duplicate, reflow, whitespace-only) and compare both paths. A mismatch fails the
   build.
2. Concrete tests: inserting in the middle is one add; deleting one of identical copies removes the last one; a
   move is a remove plus an add; later chunks keep their IDs (`tests/test_diff.py`, `tests/test_exactness.py`).
3. Idempotency tests: running the same ingest twice changes nothing.
4. Crash tests: a crash is injected at every write step on both index backends; a retry, or a different later
   update, must converge with no half-written version visible.

## A5. Other content types

| Type | Handling |
|---|---|
| **Prose** | Steps above |
| **Code snippets inside documents** | A unit of kind `code` with its language; kept whole when it fits; exact identifiers (`retry_payment`, `ERR_3010`) are matched by keyword search |
| **Source code files** | Not indexed. Explored live with glob / grep / read tools (see B7) |
| **Tables in documents** | One unit, kept whole when it fits (800 tokens), otherwise split by row groups with the header repeated; HTML tables become pipe tables; embedded as their own text under the title and section path (no generated description) |
| **Spreadsheets/CSV** (.csv, .tsv, .xlsx) | One searchable Markdown summary per file (per sheet for Excel); exact answers from DuckDB SQL over a Parquet copy (see the status table). `.xls` is refused at upload |
| **Images, scans, video** | Out of scope for now: images and media are skipped. `rag scan` lists PDFs with no text layer as needing OCR; their contents cannot be checked for secrets before they are sent to a parser |

## A6. Storage: three different things

| Store | Holds | Technology |
|---|---|---|
| **Manifest** | Documents (metadata and version number), chunk records (ID, hashes, position, pages, lines, section path), dirty marks | SQLite (`store.sqlite`) by default; PostgreSQL optional (chunk table hash-partitioned) |
| **Vector index** | Each chunk's dense vector, sparse (keyword) vector, text and filterable metadata | Qdrant server |
| **Embedding cache** | Embedding key -> the full vector | A table in the same SQLite or Postgres store |

Also on disk: the parse cache (parsed Markdown per file hash) and the tables' Parquet copies. Job state and
everything about accounts and chats live in the web app's own database (`app.db`).

---

# PART B: Searching

## B1. The big picture: who does what

| Actor | Job | Chat LLM? |
|---|---|---|
| **Agent (your LLM)** | Decides what to search for, writes the query and filters, reads the chunks, answers, and cites | **Yes** |
| **Embedding model (Voyage, or an offline stand-in)** | Turns the query (and chunks, at index time) into meaning-numbers | No |
| **Vector database (Qdrant)** | Does the similarity math and keyword matching | No |
| **Reranker (Voyage cross-encoder, or a lexical stand-in)** | Reads the question and each candidate chunk together and scores how well it answers | No |

The agent calls the search as a **tool**, so it writes the query itself, already knowing the conversation
("what about digital goods?" becomes `refund window digital goods`). No separate query-rewriting model is
required. An optional small rewriter can be added later for non-agent callers if testing shows a benefit.

## B2. Step by step

1. **Agent query.** The agent calls `search_docs(query, top_k, product, doc_version, path_prefix)`; every filter
   is optional.
2. **Filter first.** Permissions (personal versus everyone's files), source kind, product, version, folder and the
   files attached in a chat are applied inside the index, before ranking. (A "latest version preferred" ranking is
   not built.)
3. **Embed the query.** One call to the same embedding model and version used at index time (marked as a
   "query" input).
4. **Semantic search.** Qdrant compares the query vector with chunk vectors (dot product / cosine
   similarity on normalized vectors) using an approximate nearest-neighbour index (HNSW) for speed. It
   returns the top 60 by default (`SEARCH_CANDIDATES`). If the question cannot be embedded, keyword search alone is
   used.
5. **Keyword search (BM25-style).** Then (one after the other, not in parallel) a sparse search with code-aware
   tokens (`retry_payment` also matches "retry payment"; letters of every script count; Chinese, Japanese and Korean
   are indexed as character pairs; IDF applied by Qdrant) returns its own top 60. Tokenizer version 2 gives exactly
   the version-1 tokens for plain English, so older keyword vectors stay valid; `rag rebuild-keywords` rewrites them
   from stored chunks with no parsing and no API call. This catches error codes, names, and numbers
   that embeddings blur.
6. **Fuse the two lists (Reciprocal Rank Fusion).** Each chunk gets a score from its rank in each list, so
   a chunk ranked high by either search rises. Fusing by rank avoids comparing incompatible scores (k = 60, with a weight per retriever, 1.0 each by default).
7. **Rerank.** A cross-encoder reads the question (with each passage's title and section) and the best 40 fused
   candidates together and re-scores them. Candidates past those 40 follow in fused order; if the reranker fails,
   the fused order is kept. This usually brings the biggest accuracy gain.
8. **Abstain when weak.** If nothing matched the query and filters, or the best rerank score is below the optional
   threshold (`SEARCH_MIN_RERANK_SCORE`, off by default), return "no sufficient evidence" rather than weak chunks.
9. **Group duplicates and take the top K.** Chunks with the same content hash collapse into one result that lists
   every place it was found ("found in 3 places"); the first 8 results (`SEARCH_TOP_K`; the agent may ask for
   another number) are kept.
10. **Expand context.** Each result gets its neighbouring chunks (1 on each side by default, at most 1,200
    characters per side). Whole sections are opened with the `read_section` tool, not automatically.
11. **Return chunks with citations:** document title and path, section, page range, line range, the document's
    version label, and the chunk ID.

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
| Chunk lost its context ("it", "the above") | Title and section path prefix on every chunk; neighbouring chunks attached to every result |
| Wrong version (v1 vs v2) | Version metadata and filters; cite the version (a "latest preferred" ranking is not built) |
| Answer spread over several chunks | Neighbour expansion; the agent loop |
| Tables and numbers | Tables kept whole; query tool for calculations |
| Conflicting or near-duplicate documents | Group duplicates; show all citations (automatic conflict detection is not built) |
| Nothing relevant exists | Abstain |

## B6. Agent tools
`search_docs`, `get_chunk_context`, `get_document_outline`, `read_section`, `read_file_range`, `list_documents`,
`describe_table`, `query_table`, `query_tables`, plus the code tools below; the web app adds `find_uploaded_files`
and `replace_uploaded_file`. Exposed through an MCP server (stdio), `rag tool` and plain function schemas.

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

- External parsers only (Docling by default on the command line; LlamaParse only in the web app; Azure Document
  Intelligence as an adapter).
- Exact diff, no fuzzy matching.
- Re-chunk the whole changed document; fingerprint every chunk; diff the fingerprints; embed only new text; write
  only differences in a crash-safe order; commit the manifest in one transaction.
- Fingerprints: a word fingerprint (diff), a content hash (exact text, duplicate grouping) and an embedding key (cache).
- Every occurrence keeps its own record and citation; duplicates share one vector.
- Hybrid search (dense + BM25) fused with RRF, then cross-encoder rerank.
- The agent writes the queries and iterates; abstain on weak evidence.
- Code is not indexed: it is explored live with its own tools (B7); images, OCR and video are out of scope for now.
- Everything vendor-specific sits behind an interface and is configured in `.env` (and, in the web app, by admins
  in Settings, applied live).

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
10. Code track (built as live, language-agnostic code tools; see B7).
11. Scale and hardening: resumable jobs, load tests, backups, dashboards.


---

# Implementation status (what exists in code today)

| Area | State |
|---|---|
| Parser router + cache; Docling/Azure/LlamaParse adapters | Built. Docling checked on small digital PDF, Word and HTML files; Azure/LlamaParse tested with mocked HTTP only in the suite (LlamaParse is used with real keys in the app). The web app reads PDF, Word, PowerPoint and HTML with LlamaParse only. |
| Normalize, units, chunker, hashing, Myers diff | Built; randomized property tests (incremental update equals full rebuild). |
| Index writer (kept/added/removed, metadata patching, atomic manifest commit, dirty-marker auto-repair) | Built; crash-injected at every step on both index backends. |
| Hybrid search: dense + BM25, RRF fusion, rerank (with section context), duplicate grouping, neighbour context, abstention | Built and tested on both backends. |
| Evaluation: retrieval golden sets (OrderFlow 60, budget 18), hit@k / MRR / recall, abstain-threshold sweep, regression floor (hit@5 at least 0.88 in the test suite) | Built. Offline stand-ins score hit@5 = 0.91. Measure again with real embeddings and a real reranker. |
| Live code navigation: `glob_files`, `grep_code` (sandboxed process, deadline), `read_code` | Built; no code is chunked or embedded; language-agnostic. No symbol tools: grep patterns such as `def name` cover them. |
| CSV/TSV/XLSX: a searchable summary in the index; exact answers from DuckDB (`describe_table`, `query_table`, `query_tables` to join several files) over a disposable Parquet cache, queried in a separate process that is killed on a time or memory breach. Small files: cell-by-cell secret redaction (about 3 MB/s). Big CSV/TSV (over 200 MB): converted by DuckDB at disk speed with per-column secret masking | Built. Conversions and queries each run in their own watched process (killed at 1.5 GB or on timeout), one at a time, so a 4 GB VM stays up; measured 6.3 GB CSV (45M rows): converted in 18 s with a 395 MB peak, queries 0.1-0.9 s. Excel above 100 MB is refused. A query returns at most 200 rows, joins at most 8 files and is stopped after 10 s. `.xls` and `.eml` are refused at upload. The 1 TB case is not measured (estimated ~50 min to convert, ~350 GB of cache). Not built: database/warehouse connector, partitioned Parquet for incremental appends. |
| Secrets scanning (redact / skip / off): before chunking, on file and table reads, and as a local pre-check that keeps files with findings off paid parsers | Built; pattern-based safety net, not a guarantee. Images and scanned pages cannot be checked. |
| Agent toolbox (12 tools: `search_docs`, `get_chunk_context`, `read_section`, `get_document_outline`, `read_file_range`, `list_documents`, `describe_table`, `query_table`, `query_tables`, `glob_files`, `grep_code`, `read_code`; the web app adds `find_uploaded_files` and `replace_uploaded_file`) and MCP server (stdio) with permission groups | Built; verified with a real MCP client over stdio. |
| Indexing: change check without hashing, parallel preparation, watch mode, resumable runs, per-file failure isolation, request rate limit, search tracing | Built. |
| Local backup/restore; Postgres manifest | Backup built and tested. Postgres written to the same contract; needs a live database to run its test. |
| Web app: accounts, chat agent with cited answers, shared and personal files, sealed keys, live progress | Built (see GUIDE.md). Answers whose files later changed are flagged and the model is told once (per-file `content_at`, answer tags, an explicit `[Update: ...]` note naming the out-of-date answers; the newest note counts). Per-person memory notes. |
| Answer evaluation: question sets (EBA 49, budget 18, CSV 21, unseen 15, safety 24), runner with the owner's key permission, exact checks, model judge with rubric, a person's grades to validate it, results store, before/after verdict, full Evals page (start runs with estimate, limits and stop; custom questions; setups and make-default; blind grading) | Built (Part C, point 3). The judge is unvalidated until a person has graded at least 25 answers. |

Not built: distributed ingestion workers / queue (Temporal), OCR and vision, a type-resolved code index (SCIP or
tree-sitter), trigram exact search, RAGAS/DeepEval/Langfuse on top of the evaluation runner (the Evals page itself is built), authentication for the MCP server beyond the
configured group list, `git diff` change detection and commit SHAs in citations (file hashes are used instead),
metadata records for ignored files, rollback to an earlier version and a version history of uploads,
"latest version preferred" ranking, automatic escalation between docs and code search,
surfacing doc-versus-code conflicts, faithfulness scoring with a validated judge (the judge exists, validation is pending),
and a 100-300 question retrieval golden set (there are 78: 60 OrderFlow and 18 budget; the answer sets have 127 questions in all).
Spreadsheets are queried with DuckDB over a Parquet cache. `rag gc` removes unused cached vectors.

Known limits: the app and the tests use a Qdrant **server** (there is no embedded mode); the offline embedder is
lexical, not semantic. Measured on an in-memory index earlier, brute-force search slowed with size (p50 about 140 ms at
2.7k chunks); a Qdrant server with HNSW is the path for size.
