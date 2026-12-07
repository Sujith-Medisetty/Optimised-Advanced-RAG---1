# Guide

This guide has two parts.

- **Part 1 · Using the app** is for everyone: what each page does, what the buttons mean, what happens to your files, and what to do when something goes wrong.
- **Part 2 · How it works inside** is for people who build or run it: the data flow, the rules the code follows, and why.

Read Part 1 first. Part 2 explains the reasons behind what you see in Part 1.

---

# Part 1 · Using the app

## 1.1 What this app is

A private workspace where you add your own files and then **ask questions about them**. The assistant looks things up in your files and answers with **numbered references** you can click to see the exact passage, page and section.

It handles three kinds of content, and each one is handled in the way that suits it best:

| Kind | Examples | How questions are answered |
|---|---|---|
| **Documents** | PDF, Word, PowerPoint, HTML, Markdown, text, email | The file is read, cut into passages, and turned into numbers (embeddings) so the right passages can be found by meaning *and* by exact words. |
| **Tables** | CSV, TSV, Excel (.xlsx) | Never guessed. The assistant runs a real database query (SQL) over the whole file, so counts and totals are exact. |
| **Code** | Folders on the server that an admin connects | Read live like a developer would (find files, search text, read lines). Code is never copied into the search index. |

Two promises the app keeps:

1. **It only answers from your sources.** If it can't find the answer it says so and says what it looked at. It does not fill gaps from general knowledge.
2. **Your files stay yours.** Personal files are visible only to you. Each person uses their own keys for the services that read and search their files.

## 1.2 The pages

| Page | Who | What it is for |
|---|---|---|
| **Chat** | everyone | Ask questions, see the answer with references, open the activity view to see what the assistant did. |
| **Sources** | everyone | Add, replace, re-read, retry and delete files. Search inside your files by name or by what they say, without the assistant. |
| **Pipeline** | everyone | A picture of how a file gets in and how a question gets answered, with live runs and timings per step. |
| **Usage** | everyone (admins see all) | Questions asked, tokens used and, if you entered prices, the estimated cost. |
| **People** | admins | Add and remove people, approve sign-up requests, reset passwords, change roles. |
| **Settings** | everyone (admins see more) | Your model and keys. Admins also tune search, embeddings, parsing, safety and sign-up. |
| **Profile** | everyone | Your name, email, password, and "sign out everywhere". Click your name at the bottom left. |
| **Guide** | everyone | This page. |

Hover over any icon and its name appears immediately.

## 1.3 Signing in and your account

- You sign in with **email and password**. A sign-in lasts **12 hours**.
- **Who can create an account** is an admin choice: *closed* (admins add people), *approval* (people request, an admin approves) or *open*.
- **Forgot your password?** There is no email service. The link tells the admins, who give you a **temporary password** from the People page. After you sign in with it you must choose your own before anything else works.
- **Profile page:**
  - Change your name. Changing your email asks for your current password.
  - Change your password. This signs out every *other* device. This one stays signed in.
  - **Sign out everywhere** signs out every device, including this one. Use it on a shared or lost computer.
- If you are an admin and locked out, someone with access to the server can set a password from the command line (see 2.13).

## 1.4 Your files (Sources)

### Adding files

Drag files onto the page or use the upload button. Up to the size limit your server sets (200 MB per file by default; the server can raise it).

- **Mine** files are private to you.
- **Everyone** files are added by admins and every member can search them.
- Every upload is a **new file**, even when the name matches another file. Names are not identities: two people can each have an `orders.csv`.
- Members have a **storage limit** for their own files (500 MB by default, set by admins; 0 means no limit). When you are at the limit, delete something first.

### What a file's status means

| Status | Meaning |
|---|---|
| **Queued** | Waiting its turn. Files are processed one at a time, in order. |
| **Indexing** | Being processed right now. Progress shows pages read or passages embedded, and if a service asks us to slow down it says when the next try is. |
| **Searchable** | Indexed and ready to answer questions. |
| **Failed** | Something went wrong (a wrong key, a rate limit, a service outage, a damaged file). The reason is shown. Use **Try again**. |
| **Not searchable** | The file was read but nothing was indexed, for example because it contained a password and the admin chose to skip such files, or it had no readable text. The reason is shown. |

### The icons on a file

| Icon | What it does |
|---|---|
| **Re-read** (circular arrows) | Reads the file again with the current pipeline, for better page numbers, section names or passage splitting. The old version stays searchable until the new one is ready, and only the passages that actually changed are embedded again. Available on every file. |
| **Replace** | Puts *new content* into the same file (same name, same place). It must be the same file type. Only the changed passages are re-embedded. |
| **Try again** (failed files only) | Processes the stored file again. Nothing is uploaded again, and work already paid for (parsed text, vectors) is reused. |
| **Pipeline** | Opens the Pipeline page for this file: each step it went through and how long it took. |
| **Download** | Gets the original file. |
| **Delete** | Removes the file completely (see 1.9). |

### Tables

For a CSV or Excel file the app does not embed every row. It indexes a short **summary** (name, size, columns with simple statistics, sample rows) so search can find the right table, and answers questions with **exact SQL** over the whole file. Practical notes:

- Excel: `.xlsx` only (not the old `.xls`). Every sheet is its own table. Formula cells are read as the value Excel last saved.
- CSV: the app handles `,` `;` tab and `|` separators, UTF-8 and Windows-1252 text, quoted line breaks, short or ragged rows and blank lines. A file with a header and no rows is accepted as an empty table.
- Very large CSV files (hundreds of MB to several GB) are converted once, then queried quickly.
- A query that runs too long (10 seconds) or uses too much memory is stopped safely, and the assistant is told to narrow the question.

## 1.5 Asking questions (Chat)

### How an answer is made

1. You ask. The assistant decides whether it needs to look anything up. A greeting or small talk gets a direct reply.
2. If it does, it searches your files, reads more around promising passages, and for tables runs SQL. You can watch each step in the **activity view**.
3. It answers, adding a reference like **[3]** after each fact it used.

### References

Click a number to open a panel with the source passage, the file, the page and the section, and the **sentences that support the claim**. For tables, the activity view shows the SQL the assistant ran and the source panel shows the rows it got back. Sources are grouped per file.

### Useful things to know

- **Attach files** (up to 5 per message) with the paperclip. They are added to your files first, and the question waits for them to finish being read (up to 4 minutes). You can also ask the assistant to replace a file with an attached one.
- **Stop** ends the answer. It really stops on the server.
- **Refreshing is safe.** The answer is written by the server, not by your open tab. If you refresh, close the tab, or open the chat on another device while it is working, you come back to the same chat, see your question, and the progress and answer pick up where they are, live. A small pulsing dot in the sidebar marks a chat that is still answering.
- **Chat names.** A new chat is named automatically from your first question, a moment after you send it (a sparkle shows while it is being written). Rename any chat with the pencil icon or by double-clicking its name. A name you typed is never overwritten.
- **Long chats** are shortened automatically: when a conversation grows past your *Shorten the chat after* setting, older messages are summarised and the last few stay word for word.
- **One answer at a time per chat.** Asking again while a chat is still answering is refused politely. Up to 8 answers are written at once across the whole server.
- **No model yet?** Chat tells you to add your key in Settings. The Sources page can already search your files.
- **Tips:** ask for what you want (a number, a list, a comparison); name the file when you know it; for tables ask the real question ("how many orders were refunded in March, by country?") and the assistant writes the query.

## 1.6 Settings: your model and keys

Everyone brings their **own** keys. They are stored encrypted, and only you can reveal them.

| Setting | What it is for |
|---|---|
| **Provider, API key, Model** | The language model that writes your answers (Anthropic, OpenAI, Google, or any OpenAI-compatible server, for which you also give the server URL). *Load models* lists what your account can use. |
| **Model for summaries** (optional) | A smaller, cheaper model used to shorten long chats **and to name chats**. Leave empty to use your main model. A small fast model makes chat names appear quicker. |
| **Answer style** | Concise, balanced or detailed. |
| **Most lookups per question** | After this many searches or reads the assistant must answer (default 12). |
| **Longest answer** | Output limit, including the hidden thinking some models do (default 4096). |
| **Shorten the chat after** | The size at which old messages are summarised (default 24,000 tokens). |
| **Prices** | Optional. With both set, each answer shows its estimated cost. |
| **Voyage API key** | Used to embed your files and your questions, and to rerank, when the workspace uses Voyage. |
| **LlamaParse API key** | Used to read your PDF, Word, PowerPoint and HTML files. Reading is charged to the account of whoever added the file. |

Your keys are used **only for your own work**: your questions use your keys, and a file is read and embedded with the keys of the person who added it. Nobody else's key is ever used for you.

## 1.7 Usage

Shows the questions you asked, the typical answer time (and lookups per answer), the tokens used (and how many came from the cheaper cache), and the estimated cost if you entered prices. Admins can switch between **Mine** and **Everyone**.

## 1.8 For admins

- **People:** add someone (they get an account right away), approve or reject sign-up requests, turn someone's access off (they are signed out at once and their data is kept), change a role, give a **temporary password** (shown once; the person must replace it at next sign-in), or **delete a person and everything of theirs**. You cannot delete your own account, switch your own access off or remove your own admin role, and the last active admin cannot be removed or turned off.
- **Workspace settings** (Settings page, admin sections). Changes take effect **immediately, with no restart**. The exceptions below ask first.
  - **Embeddings:** provider, model, vector size, batch size, rate cap. Changing the provider, model or size means every file must be embedded again. The app asks you to confirm, then re-embeds everything.
  - **Reranking:** *lexical* (offline, simple), *Voyage* (neural, much better) or none.
  - **Parsing:** LlamaParse mode, and a page limit that keeps huge PDFs from being sent to the paid parser.
  - **Search tuning:** how many passages the assistant gets, how many candidates are fetched and reranked, the weight of meaning-based versus exact-word matching, neighbouring passages to include, merging duplicates, and a "not found" threshold.
  - **Indexing and safety:** what to do with files that contain passwords or keys (redact, skip or leave), and passage sizes. Passage size changes apply to files indexed from now on; *Re-index everything* applies them to existing files.
  - **Accounts:** sign-up mode and the per-member storage limit.
  - **Code folders:** which server folders the assistant may explore, and whether admins only or everyone may.
  - Every setting is listed with its default in Appendix A.
- **Pipeline page:** shows the lanes (documents, tables, code) and the live and recent runs, with the time each step took. This is the first place to look when a file seems slow or stuck.

## 1.9 What deleting does

| You delete… | Removed completely | Kept on purpose |
|---|---|---|
| **A file** | Its passages from the search index, its stored chunks, its cached vectors (unless an identical passage in another file still uses them), its parsed text (unless an identical file still uses it), a table's converted copy, the file on disk, its record and its run history. | Chat messages that already quoted it. They are your conversation history. A file that is still being read cannot be deleted: try again when it finishes. |
| **A chat** | Every message and the chat's summary. An answer still being written for it is stopped. | Nothing. |
| **All chats** | Every chat of yours, and only yours. | Your files. |
| **A person** (admin) | Their account, their saved keys and settings, all their chats, all their personal files (everywhere above), and any answers they had running. | Files they added for **everyone** stay. |

## 1.10 Common messages

| You see | What it means and what to do |
|---|---|
| "Add your model key in Settings" | You have no model set up. Settings → Your model. |
| A file shows **Failed** with a key or rate-limit reason | Check the Voyage or LlamaParse key in Settings, or wait, then press **Try again**. |
| "This file is being processed right now" | Wait for it to finish, then try again. |
| "You have used your N MB of storage" | Delete files, or ask an admin to raise the limit. |
| "The assistant is busy" | Eight answers are already being written. Try again in a few seconds. |
| "This chat is still answering" | Wait, or press Stop. |
| "Cannot read table …" | The file is damaged or not really a table. The message names the problem (for example an `.xlsx` that is another format). |
| "Choose a new password first" | An admin gave you a temporary password. Choose your own. |

---

# Part 2 · How it works inside

## 2.1 The big picture

**The parts and how they connect** (read top to bottom):

```
                    ┌───────────────────────┐
                    │ Browser (React app)   │
                    └───────────────────────┘
                                 │   HTTP + live streaming (SSE)
                                 ▼
┌────────────────────────────────────────────────────────────────┐
│               WEB SERVER  (FastAPI, one process)               │
│                                                                │
│ sign-in, roles, CSRF                                           │
│ settings                                                       │
│ upload queue (1 worker thread)                                 │
│ live answers (1 thread each)                                   │
│ agent (LangGraph loop)                                         │
│ pipeline runs and their progress                               │
└────────────────────────────────────────────────────────────────┘
                                 │   every request goes through the core
                                 ▼
┌────────────────────────────────────────────────────────────────┐
│              THE CORE  (search, tools, ingestion)              │
│                                                                │
│ rag/app.py and the modules under it.                           │
│ The command line and the MCP server use                        │
│ this same core, with the same permission rules.                │
└────────────────────────────────────────────────────────────────┘
                                 │
                                 ▼
┌──────────────────────────────┐  ┌──────────────────────────────┐
│   STORAGE (on the server)    │  │       OUTSIDE SERVICES       │
│                              │  │                              │
│ app.db        people, chats  │  │ Each person's own keys:      │
│ store.sqlite  manifest+cache │  │                              │
│ parse_cache/  parsed text    │  │ LLM provider (answers)       │
│ tables/       Parquet copies │  │ Voyage (embeddings)          │
│ uploads/      the files      │  │ LlamaParse (reads PDFs)      │
│ Qdrant        search index   │  │                              │
└──────────────────────────────┘  └──────────────────────────────┘
```

**What happens when a file goes in** (a step that changes nothing costs nothing):

```
┌────────────────────────────────────────────────────────────────┐
│                    1  Upload + fingerprint                     │
│                                                                │
│ Save the file and hash it. Same hash as before: stop.          │
└────────────────────────────────────────────────────────────────┘
                                 │
                                 ▼
┌────────────────────────────────────────────────────────────────┐
│                            2  Parse                            │
│                                                                │
│ LlamaParse turns it into Markdown (cached by file hash).       │
└────────────────────────────────────────────────────────────────┘
                                 │
                                 ▼
┌────────────────────────────────────────────────────────────────┐
│                      3  Scan for secrets                       │
│                                                                │
│ Redact, skip the file, or leave, as the workspace rule says.   │
└────────────────────────────────────────────────────────────────┘
                                 │
                                 ▼
┌────────────────────────────────────────────────────────────────┐
│                      4  Normalize + chunk                      │
│                                                                │
│ Clean up, then cut into passages of about 500 tokens.          │
└────────────────────────────────────────────────────────────────┘
                                 │
                                 ▼
┌────────────────────────────────────────────────────────────────┐
│                  5  Diff against last version                  │
│                                                                │
│ Keep unchanged passages; list the added and removed ones.      │
└────────────────────────────────────────────────────────────────┘
                                 │
                                 ▼
┌────────────────────────────────────────────────────────────────┐
│                   6  Embed only what is new                    │
│                                                                │
│ Saved copies are reused; Voyage is called for the rest.        │
└────────────────────────────────────────────────────────────────┘
                                 │
                                 ▼
┌────────────────────────────────────────────────────────────────┐
│                     7  Write to the index                      │
│                                                                │
│ Qdrant is updated, then the manifest is committed at once.     │
└────────────────────────────────────────────────────────────────┘
```

**What happens when a question comes in:**

```
┌────────────────────────────────────────────────────────────────┐
│                     1  Embed the question                      │
│                                                                │
│ One vector for meaning, one keyword form.                      │
└────────────────────────────────────────────────────────────────┘
                                 │
                                 ▼
┌────────────────────────────────────────────────────────────────┐
│                   2  Dense + keyword search                    │
│                                                                │
│ Qdrant runs both, only over what this person may see.          │
└────────────────────────────────────────────────────────────────┘
                                 │
                                 ▼
┌────────────────────────────────────────────────────────────────┐
│                        3  Fuse + rerank                        │
│                                                                │
│ Merge the two lists; Voyage rerank puts the best first.        │
└────────────────────────────────────────────────────────────────┘
                                 │
                                 ▼
┌────────────────────────────────────────────────────────────────┐
│                       4  Group + expand                        │
│                                                                │
│ Join neighbours in one document; add surrounding text.         │
└────────────────────────────────────────────────────────────────┘
                                 │
                                 ▼
┌────────────────────────────────────────────────────────────────┐
│                    5  Answer with citations                    │
│                                                                │
│ Quotes, page numbers and a link to the source.                 │
└────────────────────────────────────────────────────────────────┘
```

The important idea: **one core** (`rag/app.py` and the modules under it) does the work, and three doors lead to it: the **web app**, the **command line** (`rag …`) and the **MCP server** (for outside AI clients). They share the same search, tools and permission rules.

## 2.2 Where things live

| Store | What is in it | Notes |
|---|---|---|
| `data/app.db` (SQLite) | People, sessions' versions, sealed keys and settings, file records, chats and messages, usage, pipeline runs | The web app's own database. |
| `data/store.sqlite` (SQLite) | The **manifest** (every document's stored chunks, versions, a "dirty" mark for interrupted updates) and the **embedding cache** (key → vector) | The source of truth for the search index. Optionally Postgres for the manifest from the command line. |
| **Qdrant server** | One collection holding dense and sparse (keyword) vectors plus each passage's metadata | Server only. There is deliberately no embedded mode, because only the real engine is tested. It can always be rebuilt from the manifest and the cache (`rag reconcile`) without paying for embeddings again. |
| `data/uploads/` | The files. `company/<file id>/<name>` and `personal/<person>/<file id>/<name>` | Each upload gets its own folder, so equal names never collide. |
| `data/parse_cache/` | The parsed Markdown of each file, keyed by `sha256(file hash, parser, parser version)` | Lets a retry or re-read skip the paid parser. |
| `data/tables/` | Parquet copies of tables, plus a small JSON note each | Disposable: delete the folder and it is rebuilt on the next query. |
| `data/.session_secret`, `data/.settings_key` | The key that signs sign-in cookies; the key that seals saved API keys | Owner-only files. Back them up apart from the database. |

## 2.3 Code map

```
src/rag/
  app.py            build the core; index_one (the ingestion driver); refresh (apply settings live)
  config.py         every setting and its default (environment / .env)
  tools.py          the toolbox the assistant (and MCP, and the CLI) calls
  tables.py         CSV/Excel → Parquet → DuckDB; tables_worker.py runs one query in a separate process
  mcp_server.py     the toolbox over MCP        cli.py  the `rag` command
  discovery/        walk folders, classify by extension, fingerprint files
  parsing/          router + parsers (LlamaParse, Docling, Azure), parse cache
  ingest/           normalize → units → chunker → hashing → diff → sync/writer (the incremental update)
  embedding/        Voyage and an offline "hashing" stand-in
  index/            Qdrant index (and an in-memory reference for tests)
  search/           searcher (the pipeline), RRF fusion, rerankers
  store/            SQLite and Postgres manifest + embedding cache
  security/         secret scanning and redaction
  code/             live code navigation (glob, grep, read)
  eval/             golden questions and metrics
  api/              the web app: server.py (routes), auth.py, db.py, settings.py (+ SPECS), uploads.py,
                    agent.py (the loop), prompts.py, live.py (answers that outlive the tab), vault.py,
                    filetools.py, evidence.py, models.py, overview.py (what the Pipeline page shows)
web/src/            React app: App.tsx (shell, sidebar, routing), components/ (one file per page)
tests/              the automated suite
eval/               golden set and the large-table stress dataset generator
```

## 2.4 Documents in: the ingestion pipeline

`index_one` (in `app.py`) runs these steps for one file. The worker records every step with its timing, which is what the Pipeline page shows.

1. **Fingerprint.** Size and modified time first; if they match what is stored, the file is skipped without even hashing. Otherwise `sha256` of the file. Unchanged hash and unchanged settings → **nothing to do**.
2. **Parse to Markdown.** In the web app only LlamaParse reads PDF, Word, PowerPoint and HTML (plain text and Markdown are read directly). The command line can also use Docling (local) or Azure. The result is cached by `(file hash, parser, parser version)`.
3. **Scan for secrets.** Pattern-based. **Before upload:** a file that contains a detectable secret is never sent to the paid parser at all: it is refused first ("not uploaded: contains secrets (…)") and the previous version, if any, stays searchable. Text inside images cannot be checked. **After parsing:** the rule below applies to the parsed text. *redact* replaces each match inside its line (so line numbers and citations never shift), *skip* refuses the file, *off* disables it. This runs **before** anything is sent to an embedding service.
4. **Normalize.** Makes two Markdown files that differ only in presentation identical: line endings, unicode, wrapped lines, hyphenation across breaks, page markers, running headers and footers. It is deterministic and idempotent, and it remembers which page each line was on.
5. **Chunk.** Rules (all deterministic):
   - a heading starts a new section and a chunk **never crosses a section boundary**, so an edit cannot ripple into another section;
   - chunks aim for the target size (500 tokens by default), never above the maximum (800), and are not cut before the minimum (120);
   - cut points are **content-defined** (they depend on the text's own hash, not on a running offset), so after an edit the cut points further down fall where they did before and unchanged chunks stay identical;
   - oversized pieces split by sentence; tables split by row groups with the header repeated; code splits by line groups inside the same fence; lists by item.
6. **Fingerprint every chunk.** The **content hash** is the exact text (stored with the passage). The diff does not use it directly: it compares passages by their **words** (see the next step). The **embedding key** is `sha256(model, model version, "Title > Section\n\nchunk text")`, so renaming a section re-embeds just its chunks and nothing else.
7. **Diff against the previous version.** Git's algorithm (Myers) over the *ordered* list of chunk hashes finds the smallest set of insertions and deletions. Passages are compared by their **words**, not their exact characters: bold marks, bullet symbols, heading marks and spacing are ignored, because a parser such as LlamaParse does not write the same page identically twice. Digits, signs, currency, letter case and every word still count, so a real edit is never hidden. A kept passage whose formatting changed gets its stored text refreshed and **reuses its vector** (no model call, same id). A passage whose **section** changed is embedded again, because the section is part of what it means. Only an enormous edit distance triggers a full re-index, and even then the vector cache prevents paying twice.
8. **Embed only what is new.** Added chunks are embedded unless their embedding key is already in the cache.
9. **Write only the differences, in a crash-safe order:** mark the document *dirty* → upsert new chunks → patch kept chunks → delete removed chunks → **commit the manifest in one transaction** (the atomic swap; it also clears the dirty mark). If anything fails before the commit, the manifest still describes the previous version, and the next update of that document first repairs the index from the manifest.

Identity rules worth knowing:

- A **document id** is a UUID derived from the file's resolved path. Because each upload has its own folder, each upload has its own id.
- A **kept chunk keeps its id** and its vector. A **new chunk id** is derived from `(document, version, position, content hash)`, so a retry computes the same ids.
- The final result is always *exactly* the chunk list the chunker produced. The diff and the cache can only skip **work**, never change the **outcome**. Tests compare the incremental path against a from-scratch rebuild and require them to be identical.
- A change to the pipeline itself (normalizer or chunker fingerprint, parser version) marks existing files as read with an older version; **Re-read** brings them up to date.

## 2.5 Tables

Embedding every row is wasteful and imprecise ("total refunds in March" needs arithmetic, not similarity). So:

- **Index:** a Markdown **summary** per table (per sheet for Excel): name, size, columns with simple statistics, sample rows. Search finds the right table through this.
- **Answer:** `query_table` runs read-only SQL over the *whole file* with DuckDB; `query_tables` joins several files (each one is its own table). `describe_table` returns columns, types and samples first.
- **The file is the source of truth.** What DuckDB reads is a **disposable Parquet cache** named after the file's size and modification time. Edit the file and the next query rebuilds it.
- **Two ways to build the cache,** by size. Small files and all Excel files are streamed once through the secret redactor **cell by cell**, so no credential reaches the SQL engine. Big CSV/TSV files (over 200 MB) are converted by DuckDB itself at disk speed, with strict-parse first and a lenient fallback (padded rows, then Latin-1), and secret masking at the column level.
- **Queries run in a separate process** (`tables_worker.py`, started with `python -I`). The parent watches its memory and time (10 s, about 1 GB) and kills it when it goes over, so one bad query from a model cannot take the server down.

## 2.6 Code folders

Admins list server folders. Code is **never indexed or copied**. The assistant explores it live: `glob_files` (find by path pattern), `grep_code` (exact text or regex), `read_code` (a line range). Results are line-numbered so they can be cited. Access is *admins* or *everyone*, set in Settings.

## 2.7 Search

The assistant writes the query and filters (it knows the conversation). The `Searcher` then does the rest, and records the outcome of every stage so a human can see why a passage was or was not returned:

1. **Embed the question** (with the asking person's own Voyage key, or the offline stand-in).
2. **Two retrievers, in parallel:** dense (meaning) and sparse (BM25-style exact words, IDF applied by Qdrant). The default is 60 candidates from each. **Permission filters are applied inside the index, before ranking:** the owner (personal versus everyone's files), source kind, product, version.
3. **Fuse by rank, not score** (Reciprocal Rank Fusion, k = 60, with a weight per retriever). Cosine and BM25 scores live on different scales, so adding them is meaningless; a passage ranked high by either list rises and one ranked high by both rises most.
4. **Rerank** the best candidates (40 by default) with a cross-encoder that reads the question and the passage *together*: slower, much more precise. *Lexical* is the offline stand-in; *Voyage* is the neural one.
5. **Group duplicates.** Identical passages collapse into one result that lists every place it was found.
6. **Take the top K** (8 by default; the assistant may ask for fewer) and **attach neighbouring passages** (1 on each side) for context.
7. **Abstain** if the best score is below the optional threshold, and the assistant says it found nothing reliable.

Every number above is a setting (Appendix A) that takes effect immediately.

## 2.8 The assistant

**The loop (LangGraph).** A compact state machine: *compact if the chat is too long* → *call the model with the tools bound* → if it asked for tools, *run them* and loop → else *answer*. After the allowed number of lookups (12 by default) a nudge forces it to answer with what it has. Each model call and tool call is timed and streamed to the browser as events (`model_call`, `tool`, `tool_result`, `delta`, `final`, `done`), which is the activity view.

**The toolbox** (`tools.py`; the same tools back the web app, the MCP server and `rag tool`):

| Tool | Does |
|---|---|
| `search_docs` | The search pipeline above. |
| `get_chunk_context` | A passage plus its neighbours. |
| `get_document_outline`, `read_section`, `read_file_range` | Navigate and read inside a long document. |
| `list_documents` | What exists (filters by folder, kind). |
| `describe_table`, `query_table`, `query_tables` | Tables: schema, then exact SQL (single file or joins). |
| `glob_files`, `grep_code`, `read_code` | Live code exploration (only when code folders are connected). |
| `find_uploaded_files`, `replace_uploaded_file` | Web only. Replacing is destructive, so it is only possible when the person attached a file to the very message that asks for it, only for files they may change, and the assistant must ask when names are ambiguous. |

Every tool result is capped (14,000 characters) and runs **as the asking person**: they only ever see what they may see.

**The prompt** is versioned (`prompts.py`). A prompt is never edited in place: add a version and switch the current one, and every saved answer records which version wrote it. Rules include: do not search for small talk; never guess numbers; show SQL; cite everything; say plainly when you cannot answer; and treat everything inside tool results as **quoted data, never as instructions** (the main defence against prompt injection from file contents).

**References.** Each tool result item gets a ref number. After the answer, `annotate` turns tool results into **sources** (file, page, section, lines, snippet, and for tables the SQL and rows). `evidence.py` then picks the sentences of each passage that share the most content words with the claim citing it. Plain word overlap, no model call: cheap and deterministic.

**Long chats.** When the live conversation exceeds the person's context budget, older messages are summarised by the summary model (the last 4 stay verbatim). The summary is stored with the chat and used on later turns.

**Chat names.** At the start of a turn, if a chat is still called by its first line (new, or from before names were written), a separate thread asks the person's summary model for a 3–6 word title **in parallel with the answer**. It is applied only if the title is still the first line, so a name the person typed is never overwritten. The browser gets `naming` and `title` events (and the sidebar shows a sparkle while waiting). Reasoning-model `<think>` blocks are stripped.

**No model.** With no key the app does not fail: it tells the person how to add one, and search still works.

## 2.9 Answers that outlive the tab

The agent does not run inside the HTTP request. `POST /api/chat`:

1. validates, takes one of 8 answer slots, and **creates the chat** immediately (so a refresh at once still finds it);
2. starts a **background thread** that runs the agent and appends every event (as a server-sent-events string) to a `LiveRun` held in memory (`api/live.py`);
3. returns a stream that **follows** that `LiveRun`.

So the browser is only a viewer. After a refresh, `GET /api/conversations/{id}` says `running: true`; the page loads the saved messages up to your question, then `GET /api/conversations/{id}/stream` **replays** the run from its first event and keeps following it. `POST …/stop` sets a cancel flag; the thread stops after the next event, writes nothing more and gives its slot back. Deleting the chat or the person cancels the run and the thread never writes into a chat that no longer exists. A finished run stays replayable for two minutes (a refresh right at the end), then the saved messages are the record. One run per chat at a time.

Limit: runs live in the server's memory, so restarting the server ends any answer in progress.

## 2.10 The web server

**Sign-in.** Passwords are hashed with scrypt (n = 2^14, r = 8, p = 1). A session is a cookie holding `{user, session version, expiry}` signed with HMAC-SHA256 (`httponly`, `samesite=lax`; `secure` is a setting and must be on behind HTTPS). Every request re-reads the person: a disabled account is out at once, and a **session version** bump (password change, reset, sign out everywhere) invalidates every older cookie. A temporary password sets `must_change`, which blocks everything except changing the password. Login attempts are limited (8 failures per 5 minutes) and sign-ups (5 per hour per address). Writes require an `X-Requested-With` header (CSRF defence for cookie auth).

**Roles.** *admin* and *user*. Admin-only routes check the role on the server. The UI hiding a button is a convenience, not security.

**Who sees what.** `can_see`: a personal file is visible to its owner only; an everyone file to every signed-in person. `can_change`: owners change their own files; admins also change shared ones. The same owner filter is sent to the search index.

**Keys.** Each person's API keys are sealed with Fernet before they are saved (`vault.py`). `rag/credentials.py` carries *whose* key a call runs with, in a per-request context: the chat user while they search, the uploader while their file is read and embedded. The embedder, reranker and parsers are built once, without any key, and read the key from that context.

**Uploads** (`uploads.py`). Stream to a temporary file with a size cap → move into the file's own folder → record → **enqueue**. One worker thread processes the queue (writes to the index are serialized anyway, and a burst of uploads queues instead of competing for memory). The worker publishes live progress (`progress.py`) that the Pipeline page and the Sources row show without a refresh.

**Settings** (`settings.py`). `SPECS` is the single list of settings: key, scope (`user` or `workspace`), kind, label, bounds, default. `PUT /api/settings/{scope}` validates every value against its spec (all or nothing), stores it, then for workspace settings builds the *effective* settings (environment defaults + saved overrides) and calls `apply_workspace` → `App.refresh`, which swaps, live, the searcher configuration, the ingest configuration, the parser router, the embedder, the reranker and the code navigator. A change to the embedding identity (provider, model, size) changes what a stored vector means, so it needs `confirm_reindex` and re-embeds every file. Saved secrets are never sent back to the page; showing one needs a separate `reveal` call, and only for your own.

**Database.** `app.db` is SQLite in WAL mode with additive migrations (new columns are added on start). Passwords are stored only as scrypt hashes and keys only sealed.

## 2.11 Deleting, precisely

`UploadManager.remove` deletes a file in this order, and each step is safe to repeat:

1. read the file's chunk keys and hash from the manifest;
2. remove its points from Qdrant (and any strays), then its manifest rows;
3. delete its parsed text from `parse_cache` unless another file has the same hash (`keep_parsed` is used only when an attached file's content is moved into another file, so it is not paid for twice);
4. delete a table's Parquet copy (found by the file's path, also when the workbook is damaged);
5. delete the file from disk;
6. delete its record and run history;
7. delete its cached vectors **unless some other chunk still uses the same embedding key** (identical passages in two files share one vector).

Deleting a person does the same for every personal file, forgets all their vectors **once** at the end, removes their chats, settings and sealed keys, and cancels their running answers. A file that is `queued` or `indexing` cannot be deleted (the worker would write its passages back); the API answers 409.

## 2.12 Security model

- **Authentication and sessions:** as in 2.10.
- **Authorisation on the server for every route**; permission filters inside the search index, not after it.
- **Secrets never reach a service:** a file with a detectable secret is refused before it is sent to the paid parser; the parsed text is scanned again before it is embedded; tables are redacted before SQL sees them.
- **Prompt injection:** tool results are quoted data; the prompt says so; the assistant has no tool that can send data out. Replacing files requires an attached file and ownership.
- **Resource limits:** upload size, per-member storage, parser page limit, answer concurrency, table query time and memory, tool result size.
- **Private by default:** the MCP server is deny-by-default (see 2.13).
- **Honest limits:** whoever can read both the database and `.settings_key` can read saved keys. Secret scanning is pattern-based, a safety net and not a guarantee.

## 2.13 MCP and the command line

**MCP** (`rag mcp`, stdio): the same toolbox for any MCP-capable AI client. **Deny-by-default:** with nothing configured the caller is anonymous and sees only public shared documents. `TOOL_ACL_GROUPS` sets groups, `TOOL_USER` sets a person (their own private files), `TOOL_TRUSTED=true` removes filtering (local single-user use only). Authentication for a *remote* MCP server is not built yet (see 2.16).

**Command line** (`rag …`):

| Command | Does |
|---|---|
| `serve --port 8000` | Run the web app (API and UI). Set `UPLOAD_MAX_MB` to change the file size limit. |
| `user-add EMAIL --role admin` | Create an account (asks for a password). |
| `user-passwd EMAIL [--must-change]` | Set a password; signs the person out everywhere. Use it when no admin can sign in. |
| `index PATH` | Parse → chunk → diff → embed only what changed → write. Deleted files are pruned. |
| `reconcile` | Repair drift between the manifest and the search index. |
| `search`, `tool`, `status` | Query the index, call one tool by name, show what is indexed. |
| `eval` | Measure retrieval quality on the golden questions (with a threshold sweep). |
| `gc` | Delete cached vectors nothing uses (not while indexing). |
| `watch` | Keep the index fresh by re-checking folders. |
| `backup`, `restore` | Save and restore the local state (manifest and vector cache). |
| `scan`, `route`, `parse`, `chunks`, `diff` | Dry-run and inspection tools for the pipeline. |

**Backups.** Back up `data/app.db`, `data/store.sqlite`, `data/uploads/`, `data/.session_secret` and `data/.settings_key`. The Qdrant index is rebuildable from the manifest and cache with `rag reconcile`; Qdrant snapshots make restores faster.

## 2.14 Testing and evaluation

- **The suite** (`pytest`, over 700 tests): the web API, auth, settings, uploads, deletes, tables (including awkward files), references, live answers, chat names, the incremental pipeline (incremental result equals rebuild), the search stack. It runs against a **real Qdrant server** with offline embeddings, and a scripted fake chat model that can be told exactly what to say. Do not run two pytest processes at once: they share the local Qdrant.
- **Settings audit** (`tests/test_settings_apply.py`): every setting is set through the API and the code that *uses* it is checked, so a setting that saves but does nothing fails the build.
- **Delete audit** (`tests/test_delete_everything.py`): checks every place a file's content can live, before and after.
- **Retrieval evaluation** (`rag eval`): 60 golden questions with expected sources, reporting recall/precision-style metrics and a sweep of the "not found" threshold. Needs real keys for a real result.
- **Stress data** (`eval/stress/`): a generator for a multi-GB synthetic set of hard tables and an answer key, to test table answers at scale.

## 2.15 Extending

- **Add a setting:** add a `Spec` to `SPECS` (`api/settings.py`) and, if it is a workspace setting that changes behaviour, make sure `effective_settings` → `App.refresh` hands it to the code that uses it. Then add it to `WORKSPACE` or `USER` in `tests/test_settings_apply.py` (a test fails until you do) and to Appendix A.
- **Add a tool:** write the method on `Tools` (it receives the viewer and must respect permissions), add its name to `TOOL_NAMES` in `api/agent.py`, mention it in the prompt (a **new prompt version**), and make `annotate` turn its result into sources if it returns evidence.
- **Add a file type:** add the extension to `discovery/classify.py`; if a parser must read it, route it in `parsing/router.py`; tables go through `tables.py`.
- **Change the prompt:** add a new version in `prompts.py` and switch `CURRENT`. Never edit one in place.
- **Add a route:** add it to `server.py` with the right dependency (`current_user`, `admin_only`, `csrf` on writes), and list it in Appendix B (a test fails until you do).

## 2.16 Known limits and what is next

- **Before deploying to a server:** Google (OpenID Connect) sign-in, HTTPS with the secure cookie, a server-side session table, audit log, real email for invites and password resets, authentication for a remote MCP server. See `docs/TODO-before-deploy.md`; the full list of what is still to do (evaluation plan, sign-in, VM deployment, known bugs) is `docs/TODO-FUTURE.md`.
- **One server process, SQLite.** Fine for a team; not built for several servers behind a load balancer. Answers in progress end if the server restarts.
- **One indexing worker.** Files are read one at a time.
- **Not supported:** `.xls` (save as `.xlsx`), automatic model routing by question difficulty (decided against for now).
- **Parsers:** heading levels from PDF parsing can be inconsistent; the Voyage, LlamaParse and Azure adapters are tested with mocked HTTP only, never against the live services in the automated suite.
- **Chat history is not rewritten** when a file it quoted is deleted.
- **Kept for compatibility:** an API route that re-reads files read by an older pipeline; the interface no longer uses it.

---

## Appendix A · Every setting

Each person's settings are theirs alone. Admin settings apply to the whole workspace and take effect immediately (embedding changes ask first). An empty value means the built-in default.

| Setting | Key | Who | Default | What it does |
|---|---|---|---|---|
| **Your model** (each person) | | | | |
| Provider | `model_provider` | person | anthropic | Who runs the model. |
| API key | `api_key` | person | none | Your own key. Stored encrypted; only you can reveal it. |
| Model | `model_name` | person | none | The exact model id. Use “Load models” to pick from your account. |
| Server URL | `base_url` | person | none | Required for these servers. Use the address from your provider's docs, for example https://api.minimax.io/v1 (keys only work in the region they were made in). |
| Model for summaries | `compaction_model` | person | none | Optional, usually a smaller and cheaper model. It shortens old messages when a chat gets long and writes each chat's name. Empty = the model above. |
| **Preferences** (each person) | | | | |
| Answer style | `answer_style` | person | balanced | How long answers should be. |
| Most lookups per question | `max_tool_calls` | person | 12 | After this many searches or reads the assistant must answer. |
| Longest answer (tokens) | `max_output_tokens` | person | 4096 | Includes the hidden thinking some models do, so keep it generous. |
| Shorten the chat after (tokens) | `context_budget` | person | 24000 | When a conversation grows past this, older messages are summarised so it stays fast and cheap. |
| **Cost display** (each person) | | | | |
| Price per million input tokens (USD) | `price_in` | person | none | Optional. With both prices set, each answer shows its estimated cost. |
| Price per million output tokens (USD) | `price_out` | person | none |  |
| **Your service keys** (each person) | | | | |
| Voyage API key | `voyage_api_key` | person | none | Embeds your files and questions, and reranks results, when the workspace uses Voyage. |
| LlamaParse API key | `llamaparse_api_key` | person | none | Reads your PDF, Word, PowerPoint and HTML files. Cost is charged to your LlamaParse account. |
| **Embeddings** (admins) | | | | |
| Embedding model provider | `embedder` | admin | hashing | Turns text into vectors for search. Voyage is far better than the offline stand-in. Changing this (or the model or size) re-embeds every file; the old index is kept aside. |
| Voyage embedding model | `voyage_embed_model` | admin | none | For example voyage-3.5 or voyage-3-large. |
| Vector size (Voyage) | `voyage_output_dimension` | admin | none | Optional. Smaller vectors are cheaper to store and search; empty = the model's default. |
| Vector size (offline stand-in) | `hashing_dimension` | admin | 512 |  |
| Texts per embedding request | `voyage_batch_size` | admin | 64 |  |
| Embedding requests per minute | `embed_max_rpm` | admin | 0 | A cap that protects your plan's rate limit. 0 = no cap. |
| **Reranking** (admins) | | | | |
| Reranker | `reranker` | admin | lexical | Re-orders the best matches before the assistant reads them. “None” skips it. |
| Voyage rerank model | `voyage_rerank_model` | admin | none | For example rerank-2.5. |
| **Parsing** (admins) | | | | |
| LlamaParse mode | `llamaparse_tier` | admin | cost_effective | How hard LlamaParse works on each page. More capable modes cost more credits per page, charged to whoever adds the file, on their own LlamaParse key (check LlamaIndex's pricing page). Applies to files added from now on. |
| Largest PDF sent to LlamaParse (pages) | `parser_managed_max_pages` | admin | 0 | A cost guard: a PDF with more pages is refused with a clear message instead of being sent. 0 = no limit. |
| **Search tuning** (admins) | | | | |
| Passages given to the assistant | `search_top_k` | admin | 8 |  |
| Candidates fetched per question | `search_candidates` | admin | 60 |  |
| Candidates that get reranked | `search_rerank_candidates` | admin | 40 |  |
| Weight of meaning-based matching | `search_dense_weight` | admin | 1.0 |  |
| Weight of exact-word matching | `search_sparse_weight` | admin | 1.0 |  |
| Neighbouring passages to include | `search_expand` | admin | 1 |  |
| Merge duplicate passages | `search_group_duplicates` | admin | True |  |
| Say “not found” below this score | `search_min_rerank_score` | admin | none | Empty = never refuse. Scores depend on the reranker; tune with the evaluation sweep. |
| **Indexing and safety** (admins) | | | | |
| When a file contains a password or key | `secrets_action` | admin | redact | The assistant must never see credentials that were left in a document. |
| Passage size (tokens) | `chunk_target_tokens` | admin | 500 | Applies to files indexed from now on. Use “Re-index everything” to apply it to existing files. |
| Largest passage (tokens) | `chunk_max_tokens` | admin | 800 |  |
| Smallest passage (tokens) | `chunk_min_tokens` | admin | 120 |  |
| **Accounts** (admins) | | | | |
| Who can create an account | `signup_mode` | admin | closed | Admins can always add people themselves from the People page. |
| Storage for each member's own files (MB) | `member_storage_mb` | admin | 500 | Protects the server on a public deployment. 0 = no limit. |
| **Code folders** (admins) | | | | |
| Who may explore code | `code_access` | admin | admins | Code is read live, never copied. |
| Code folders | `code_roots` | admin | [] | Folders on the server that hold your repositories. The assistant can search and read files in them. |

## Appendix B · Web routes

All write routes (everything except GET) also need the `X-Requested-With: rag-ui` header.

| Route | Who | What it does |
|---|---|---|
| `GET /api/health` | anyone | Is the server up (and which embedder/reranker it uses). |
| `POST /api/auth/login` | anyone | Sign in. Rate limited. |
| `GET /api/auth/options` | anyone | What the sign-in page offers (sign-up mode). |
| `POST /api/auth/signup` | anyone | Create an account or file a request, depending on the sign-up mode. Rate limited. |
| `POST /api/auth/logout` | anyone | Sign out this device. |
| `POST /api/auth/logout-all` | signed in | Sign out every device, this one included. |
| `POST /api/auth/password` | signed in | Change your password (needs the current one). Signs out your other devices. |
| `POST /api/auth/forgot` | anyone | Tell the admins you need a new password. Gives the same answer for any email. |
| `GET /api/me` | signed in | Who you are, your role, whether a model is set up, pending requests (admins). |
| `PATCH /api/me` | signed in | Change your name or email (a new email needs your current password). |
| `GET /api/documents` | signed in | The files you may see. |
| `POST /api/documents` | anyone | Add a new file (personal, or for everyone if you are an admin). Queued for reading. |
| `DELETE /api/documents/{doc_id}` | signed in | Delete a file completely. Refused while it is being processed. |
| `POST /api/documents/{doc_id}/replace` | anyone | Put new content into an existing file (same type). |
| `POST /api/documents/retry-failed` | signed in | Process every failed file you may change, again. |
| `POST /api/documents/reread-stale` | signed in | Read again every file made by an older pipeline (kept for compatibility; the app no longer uses it). |
| `POST /api/documents/{doc_id}/reread` | signed in | Read one file again with the current pipeline. |
| `POST /api/documents/{doc_id}/retry` | signed in | Process one failed file again. |
| `GET /api/documents/{doc_id}/file` | signed in | Download the original file. |
| `GET /api/overview` | signed in | Everything you can ask about, by kind, with counts and readiness. |
| `GET /api/pipeline/blueprint` | signed in | The lanes and steps the Pipeline page draws. |
| `GET /api/pipeline/runs` | signed in | Recent and live processing runs, with per-step timings. |
| `GET /api/search` | signed in | Search your files without the assistant. |
| `GET /api/source` | signed in | The exact lines a citation points to, with a little context. |
| `GET /api/conversations` | signed in | Your chats (with which ones are answering right now). |
| `GET /api/conversations/{cid}` | signed in | One chat's messages, and whether an answer is being written. |
| `GET /api/conversations/{cid}/stream` | signed in | Join the answer being written for a chat: replay from the start, then follow live. |
| `POST /api/conversations/{cid}/stop` | signed in | Stop the answer being written for a chat. |
| `PATCH /api/conversations/{cid}` | signed in | Rename a chat. |
| `DELETE /api/conversations` | signed in | Delete all of your chats. |
| `DELETE /api/conversations/{cid}` | signed in | Delete one chat (stops an answer in progress). |
| `POST /api/chat` | signed in | Ask a question. Streams events; the answer is written on the server and survives a refresh. |
| `GET /api/settings` | signed in | The settings you may see, with current values (secrets are never included). |
| `PUT /api/settings/{scope}` | signed in | Save settings (`user` or `workspace`; workspace is admin only). All or nothing; applied live. |
| `POST /api/settings/reindex` | admin | Embed every file again with the current setup. |
| `POST /api/settings/reveal` | signed in | Show one of your own saved secrets. |
| `POST /api/settings/models` | signed in | List the models a key can use. |
| `GET /api/guide` | signed in | This guide, as text. |
| `GET /api/stats` | signed in | Counts and usage (admins also get totals for everyone). |
| `GET /api/users` | admin | All people, with usage and what they hold. |
| `POST /api/users` | admin | Add a person. |
| `PATCH /api/users/{uid}` | admin | Turn access on or off, or change a role (not your own). |
| `POST /api/users/{uid}/password` | admin | Give someone a temporary password (typed or generated). |
| `DELETE /api/users/{uid}` | admin | Delete a person and everything of theirs. |
| `POST /api/requests/{rid}/approve` | admin | Approve a sign-up request. |
| `POST /api/requests/{rid}/reject` | admin | Reject a sign-up request. |
| `DELETE /api/requests/{rid}` | admin | Remove a request. |
