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
| **Documents** | PDF, Word, PowerPoint, HTML, Markdown, text | The file is read, cut into passages, and turned into numbers (embeddings) so the right passages can be found by meaning *and* by exact words, in any language (Chinese, Japanese and Korean included). |
| **Tables** | CSV, TSV, Excel (.xlsx) | Never guessed. The assistant runs a real database query (SQL) over the whole file, so counts and totals are exact. |
| **Code** | Folders on the server that an admin connects (admins only, unless an admin opens it to everyone) | Read live like a developer would (find files, search text, read lines). Code is never copied into the search index. |

Two promises the app keeps:

1. **It only answers from your sources.** If it can't find the answer it says so and says what it looked at. It does not fill gaps from general knowledge.
2. **Your files stay yours.** Personal files are visible only to you. Each person uses their own keys for the services that read and search their files.

## 1.2 The pages

| Page | Who | What it is for |
|---|---|---|
| **Chat** | everyone | Ask questions, see the answer with references, open the activity view to see what the assistant did. |
| **Sources** | everyone | Add, replace, re-read, retry and delete files. Search inside your files by name or by what they say, without the assistant. |
| **Pipeline** | everyone | A picture of how a file gets in and how a question gets answered, with live runs and timings per step. |
| **Memory** | everyone | Short notes the assistant keeps about you, such as how you like answers. Only you can see them. |
| **Evals** | admins | Start, watch and compare test runs of the assistant (accuracy, speed, tokens, cost), manage question sets and setups, check the judge, and set a tested setup as the default. Uses your keys only with your permission. |
| **People** | admins | Add and remove people, approve sign-up requests, reset passwords, change roles. |
| **Settings** | everyone (admins see more) | One page. Your model, answer style and service keys are open; a folded "More for me" holds the summary model and the judge model. Admins also get a **Workspace** part (folded sections for search and reranking, files and indexing, people and code). |
| **Profile** | everyone | Your name, email, password, and "sign out everywhere". Click your name at the bottom left. |
| **Guide** | everyone | This page. |

Hover over any icon and its name appears immediately.

## 1.3 Signing in and your account

- You sign in with **email and password**. A sign-in lasts **12 hours**.
- **Who can create an account** is an admin choice: *Invite only* (admins add people), *Approval needed* (people request, an admin approves) or *Open*.
- **Forgot your password?** There is no email service. The link tells the admins, who give you a **temporary password** from the People page. After you sign in with it you must choose your own before anything else works.
- **Profile page:**
  - Change your name. Changing your email asks for your current password.
  - Change your password. This signs out every *other* device. This one stays signed in.
  - **Sign out everywhere** signs out every device, including this one. Use it on a shared or lost computer.
- If you are an admin and locked out, someone with access to the server can set a password from the command line (see 2.13).

## 1.4 Your files (Sources)

### Adding files

Drag files onto the page or press **Add files**. Up to the size limit your server sets (200 MB per file by default; the server can raise it).

- **Mine** (shown as "Only me") files are private to you.
- **Everyone** files are added by admins and every member can search them. When an admin adds files, the dialog starts on Everyone: choose "Only me" for a private file. Only admins can re-read, replace, retry or delete an Everyone file; members can download it and see its pipeline.
- Every upload is a **new file**, even when the name matches another file. Names are not identities: two people can each have an `orders.csv`.
- Your own (Only me) files have a **storage limit** (500 MB by default, set by admins; 0 means no limit). Everyone files do not count. When you are at the limit, delete something first.
- Before adding a PDF, Word, PowerPoint or HTML file you need your **LlamaParse key** in Settings, and if the workspace embeds with Voyage, your **Voyage key**. Markdown, text and tables need no LlamaParse key.
- Email (`.eml`) and old Excel (`.xls`) files are refused: save them as PDF, text or `.xlsx` first.

### What a file's status means

| Status | Meaning |
|---|---|
| **Queued** | Waiting its turn. Files are processed one at a time, in order. |
| **Indexing** | Being processed right now. Progress shows pages read or passages embedded, and if a service asks us to slow down it says when the next try is. |
| **Searchable** | Indexed and ready to answer questions. |
| **Failed** | Something went wrong (a wrong key, a rate limit, a service outage, a damaged file). The reason is shown. Use **Try again**. |
| **Not searchable** | The file was read but nothing was indexed: it contained a password or key and the admin chose to skip such files, or no passages could be made from its text. The reason is shown. |

### The icons on a file

| Icon | What it does |
|---|---|
| **Re-read** (circular arrows) | Reads the file again with the current pipeline, for better page numbers, section names or passage splitting. The old version stays searchable until the new one is ready, and only the passages that actually changed are embedded again. Shown on Searchable and Not searchable files you may change. |
| **Replace** | Puts *new content* into the same file (same name, same place). It must be the same file type. Only the changed passages are re-embedded. Only the new version is kept: the old version's text, and its vectors that no passage uses any more, are deleted. Not available while the file is being processed. |
| **Try again** (failed files only) | Processes the stored file again. Nothing is uploaded again, and work already paid for (parsed text, vectors) is reused. |
| **Pipeline** | Opens the Pipeline page for this file: each step it went through and how long it took. |
| **Download** | Gets the original file. |
| **Delete** | Removes the file completely (see 1.9). |

**Bars at the top of the page.** **Retry N failed** tries every failed file you may change again. A yellow bar "N files are not searchable. See why on the Pipeline page" shows files that failed or were not indexed. A blue bar **"N files were read by an older version. Read again"** appears when files you may change were indexed by an older version of the pipeline (after an app update, or after an admin changed passage sizes): press it to read them all again with the latest fixes, such as better page numbers. They stay searchable meanwhile, the saved text is reused, and only passages that changed are embedded again.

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

Click a number to open a panel with the source passage, the file, the page and the section, and the **sentences that support the claim**. For tables, the activity view shows the SQL the assistant ran and the source panel shows the rows it got back. Sources are grouped per file. Press **Show the full passage** to read the cited text: line numbers are removed and tables are shown as real tables. For code, **Show the lines** keeps the line numbers.

### Useful things to know

- **Attach files** (up to 5 per message) with the paperclip. They are added to your files first, and the question waits for them to finish being read (up to 4 minutes). You can also ask the assistant to replace a file with an attached one.
- **Stop** ends the answer. It really stops on the server.
- **Refreshing is safe.** The answer is written by the server, not by your open tab. If you refresh, close the tab, or open the chat on another device while it is working, you come back to the same chat, see your question, and the progress and answer pick up where they are, live. A small pulsing dot in the sidebar marks a chat that is still answering.
- **Chat names.** A new chat is named automatically from your first question, a moment after you send it (a sparkle shows while it is being written). Rename any chat with the pencil icon or by double-clicking its name. A name you typed is never overwritten.
- **Long chats** are shortened automatically: when a conversation grows past your *Shorten the chat after* setting, older messages are summarised and the last few stay word for word.
- **When a file changes under an earlier answer.** If a file an earlier answer used is replaced, deleted, or read again, that answer shows **"This answer used an older version of: …"**. With your next message the assistant gets one update note: it names the changed files and lists the earlier questions whose answers are now **out of date**. It must not reuse facts from those answers (or their "nothing found") and searches again when the question needs them. Every other earlier answer, and every answer given after the note, stays valid, so a follow-up about something answered after the change is answered from the chat without searching again. If a chat has several notes, the newest one counts. You see a divider such as "refunds.md was updated: earlier answers that used it may be out of date". Answers that found nothing are also flagged when a file you can see is added or changed. Replacing a file with identical content is not a change, and each change is reported only once.
- **Memory suggestions.** When you state something lasting about how to help you ("I always want tables"), the assistant may offer **"Remember this about you?"** under its answer. Nothing is saved until you press **Save**. If you say "remember that …" it is saved at once and the answer says so. Notes are about you, never facts from your documents: the documents always win over a note, and a note is never cited.
- **Cost of a turn.** The cost card adds your model's price and Voyage's price for the search (embedding the question and reranking). Each part is shown only when its price is known.
- **One answer at a time per chat.** Asking again while a chat is still answering is refused politely. Up to 8 answers are written at once across the whole server.
- **No model yet?** Chat tells you to add your key in Settings. The Sources page can already search your files.
- **Tips:** ask for what you want (a number, a list, a comparison); name the file when you know it; for tables ask the real question ("how many orders were refunded in March, by country?") and the assistant writes the query.

## 1.6 Settings: your model and keys

Everyone brings their **own** keys. They are stored encrypted, and only you can reveal them.

| Setting | What it is for |
|---|---|
| **Provider, API key, Model** | The language model that writes your answers (Anthropic, OpenAI, Google, or for admins any OpenAI-compatible server, for which you also give the server URL). *Load models* lists what your account can use. |
| **Thinking effort** | How long the model thinks before answering (lower is faster and uses fewer tokens). Only sent to MiniMax models. |
| **Model for summaries** (optional) | A smaller, cheaper model used to shorten long chats **and to name chats**. Leave empty to use your main model. A small fast model makes chat names appear quicker. |
| **Answer style** | Concise, balanced or detailed. |
| **Most lookups per question** | After this many searches or reads the assistant must answer (default 12). |
| **Longest answer** | Output limit, including the hidden thinking some models do (default 4096). |
| **Shorten the chat after** | The size at which old messages are summarised (default 24,000 tokens). |
| **Prices** | Optional. With both set, each answer shows its estimated cost for the model. |
| **Judge model** (admins) | Optional. The model that grades answers in evaluations. A different model from the one that writes the answers is best, because a model tends to favour its own style. Empty = evaluations use your answering model. Its key is only opened by the evaluation commands, after the owner's permission. |
| **Voyage API key** | Used to embed your files and your questions, and to rerank, when the workspace uses Voyage. |
| **LlamaParse API key** | Used to read your PDF, Word, PowerPoint and HTML files. Reading is charged to the account of whoever added or last re-processed the file. |

Your keys are used **only for your own work**: your questions use your keys, your files are read and embedded with your keys, and when an admin adds, replaces, re-reads or retries an Everyone file, that admin's keys are used. Nobody else's key is ever used for you.

## 1.7 Chat meter and Memory

**Token counts are kept apart on screen:** wherever they appear (the chat meter, each answer, a test's progress, estimate, results and comparison, and the command-line report) they are shown as **in** (new text read), **cached** (re-read from the prompt cache, cheaper) and **out** (written by the model, including its thinking); evaluation results may also show tokens **written to cache**. Only the size of the prompt ("in view", "Context") adds new and cached together. A comparison's "tokens" verdict counts in + out, so a lower thinking effort that cuts output counts as fewer tokens.

There is no separate Usage page. The top of every chat shows **the tokens used in that chat so far** and a **Context bar**: how full the conversation is against the limit you set under Settings → Answers → *Shorten the chat after*. Hover it for the token breakdown and cost so far. Past 100%, older messages are summarised automatically so the assistant keeps going.

**Memory** is a list of short notes the assistant uses to fit its answers to you (for example "prefers answers as tables", "works on CSDR rules").
- Add, edit or delete notes yourself, or press **Save** when the assistant suggests one in chat. **Delete all** clears the list.
- Limits keep chats cheap: at most 25 notes, 200 characters each and 3,000 in all (about 750 tokens). Going over is refused with a message; nothing is dropped silently.
- A note that looks like a key or a password is refused. The same note is not saved twice.
- **Only you can see your notes**: not other members and not administrators. They are stored encrypted in the app database and removed when your account is deleted.
- Notes are sent to the model with every question, so keep them short and lasting. They never replace the documents: if a note conflicts with a document, the document wins.

## 1.8 For admins

- **People:** add someone (they get an account right away), approve or reject sign-up requests, turn someone's access off (they are signed out at once and their data is kept), change a role, give a **temporary password** (shown once; the person must replace it at next sign-in), or **delete a person and everything of theirs**. You cannot delete your own account, switch your own access off or remove your own admin role, and the last active admin cannot be removed or turned off.
- **Workspace settings** (Settings page, admin sections). Changes take effect **immediately, with no restart**. The exceptions below ask first.
  - **Embeddings:** provider, model, vector size, batch size, requests per minute. Changing the provider, model or size means every file must be embedded again. The app asks you to confirm (not while files are still being processed), deletes the old index, then re-embeds everything with each owner's key. Search finds a file again once it has been embedded.
  - **Reranking:** *lexical* (offline, simple), *Voyage* (neural, much better) or none.
  - **Parsing:** LlamaParse mode, and a page limit that keeps huge PDFs from being sent to the paid parser.
  - **Search tuning:** how many passages the assistant gets, how many candidates are fetched and reranked, the weight of meaning-based versus exact-word matching, neighbouring passages to include, merging duplicates, a "not found" threshold, and two token savers (do not resend passages already read; search for the first question automatically), to be turned on only after an evaluation shows accuracy holds.
  - **Indexing and safety:** what to do with files that contain passwords or keys (redact, skip or leave), and passage sizes. Passage size changes apply to files indexed from now on. Existing files then appear in the Sources page's "read by an older version" bar: press **Read again** (each person does this for their own files; admins for Everyone files).
  - **Accounts:** sign-up mode and the per-member storage limit.
  - **Code folders:** which server folders the assistant may explore, and whether admins only or everyone may.
  - Every setting is listed with its default in Appendix A.
- **Pipeline page:** shows the lanes (documents, tables, code) and the live and recent runs, with the time each step took. This is the first place to look when a file seems slow or stuck.
- **Evals page:** the history of evaluation runs (see 2.14). Tick two tests and press **Compare** to see accuracy with its likely range, time, tokens and cost side by side, the questions whose result changed, and a verdict: *keep*, *reject* or *inconclusive*. Open a run to see every answer, the checklist the judge used and its reason, and whether a person's grade disagrees. Tests can also be started from this page (see 2.14).
- **Voyage prices and judge model:** under Reranking an admin can enter Voyage's price per million tokens (rerank and embedding) so the cost of each answer includes search. Under *Judge model* an admin can save a separate model for grading evaluations.

## 1.9 What deleting does

| You delete… | Removed completely | Kept on purpose |
|---|---|---|
| **A file** | Its passages from the search index, its stored chunks, its cached vectors (unless an identical passage in another file still uses them), its parsed text (unless an identical file still uses it), a table's converted copy, the file on disk, its record and its run history. | Chat messages that already quoted it. They are your conversation history. A file that is still being read cannot be deleted: try again when it finishes. |
| **A chat** | Every message and the chat's summary. An answer still being written for it is stopped. | Nothing. |
| **All chats** (Clear all, in the sidebar) | Every chat of yours, and only yours. Answers still being written are stopped. | Your files. |
| **A person** (admin) | Their account, their saved keys and settings, their memory notes, all their chats, all their personal files (everywhere above), and any answers they had running. | Files they added for **everyone** stay. |
| **Your memory notes** | One note, or all of them from the Memory page. | Nothing. |
| **A file's old version** (Replace) | The old content, its parsed text, and its vectors that no passage uses any more. A file attached in chat to replace another is removed once it has been used. | The file itself, its name, and passages that did not change. |
| **The embedding setup** (admin changes the model or size) | The old search index and its cached vectors. | Files, parsed text, chats. |

## 1.10 Common messages

| You see | What it means and what to do |
|---|---|
| "Add your API key in Settings to start chatting" (or "Choose a model…" / "Add your provider's server URL…") | Your model is not set up. Settings → Your model. |
| "Add your LlamaParse API key (or Voyage API key) in Settings first" | The workspace needs that key to read or embed your file, and it is charged to you. Add it under Settings → Service keys. |
| A file shows **Failed** with a key or rate-limit reason | Check the Voyage or LlamaParse key in Settings, or wait, then press **Try again**. |
| "This file is being processed right now" | Wait for it to finish, then try again. |
| "You have used your N MB of storage" or "This file does not fit in your N MB of storage" | Delete files, or ask an admin to raise the limit. |
| "The assistant is busy" | Eight answers are already being written. Try again in a few seconds. |
| "This chat is still answering" | Wait, or press Stop. |
| "cannot read table …" | The file is damaged or not really a table. The message names the problem (for example an `.xlsx` that is another format). |
| "Choose a new password first" | An admin gave you a temporary password. Choose your own. |
| "This answer used an older version of: …" | A file that answer used has changed since. Ask again to get an answer from the current version. |
| "… files are not supported" | Email (`.eml`), old Excel (`.xls`) and other formats cannot be read. Save the file as PDF, text or `.xlsx`. |
| "Not saved as a note: …" | The note was too long, a duplicate, one too many, or looked like a key. The message says which. |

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
│ evaluation runs (Evals page)                                   │
└────────────────────────────────────────────────────────────────┘
                                 │   search, tools and indexing go through the core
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
│ LlamaParse reads PDF/Office/HTML; text is read as is; tables   │
│ are summarised. Cached by file hash and parser.                │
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
│ Merge the two lists; the reranker puts the best first.         │
└────────────────────────────────────────────────────────────────┘
                                 │
                                 ▼
┌────────────────────────────────────────────────────────────────┐
│                       4  Group + expand                        │
│                                                                │
│ Merge identical passages; add the passages just before/after.  │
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
| `data/app.db` (SQLite) | People, sessions' versions, sealed keys and settings, file records (with `content_at`, the time the file's text last really changed), chats and messages (each answer carries a tag saying which files it used; a message can carry an update notice), usage, pipeline runs, and `user_notes` (memory notes, sealed) | The web app's own database. |
| `data/eval/results.sqlite` | Evaluation runs: every answer with its scores, times, tokens and cost; the judge's verdicts (beside the answers, never inside them); a person's grades | Written by the `rag eval-*` commands and by runs started on the Evals page, which also keeps custom question sets, setups, the spend ledger and an audit log here. |
| `data/eval-permission.json` | The owner's time-limited yes for tests to use saved model and Voyage keys | Without a valid one, the `rag eval-*` commands refuse to start. A run an admin starts on the Evals page does not need it. |
| `data/store.sqlite` (SQLite) | The **manifest** (every document's stored chunks, versions, a "dirty" mark for interrupted updates) and the **embedding cache** (key → vector) | The source of truth for the search index. Optionally Postgres for both (`MANIFEST_BACKEND=postgres`). Cached vectors of deleted or replaced content are removed unless another passage still uses them; all are removed when the embedding model changes. |
| **Qdrant server** | One collection per embedding setup (`chunks`, or `chunks_<hash>` after a model change), holding dense and sparse (keyword) vectors plus each passage's text and metadata. When the embedding model changes, a new collection is started and the old one is deleted. | Server only. There is deliberately no embedded mode, because only the real engine is tested. It can always be rebuilt from the manifest and the cache (`rag reconcile`) without paying for embeddings again. |
| `data/uploads/` | The files. `company/<file id>/<name>` and `personal/<person>/<file id>/<name>` | Each upload gets its own folder, so equal names never collide. |
| `data/parse_cache/` | The parsed Markdown of each file, keyed by `sha256(file hash, parser, parser version)` | Lets a retry or re-read skip the paid parser. Deleted when its file is deleted or replaced, unless another file has the same content. |
| `data/tables/` | Parquet copies of tables, plus a small JSON note each | Disposable: delete the folder and it is rebuilt on the next query. A file's copy is deleted with the file. |
| `data/.embedding.json` | Which embedding setup the index was built with, and its Qdrant collection | Used at startup to notice a model change. |
| `data/locks/` | One lock file per document being written | Keeps two writers off the same document. |
| `data/.session_secret`, `data/.settings_key` | The key that signs sign-in cookies; the key that seals saved API keys | Owner-only files. Back them up apart from the database. |

## 2.3 Code map

```
src/rag/
  app.py            build the core; index_one (the ingestion driver); refresh (apply settings live)
  config.py         every setting and its default (environment / .env)
  tools.py          the toolbox the assistant (and MCP, and the CLI) calls
  tables.py         CSV/Excel → Parquet → DuckDB; tables_build.py converts a file and tables_worker.py runs one
                    query, each in a separate process
  mcp_server.py     the toolbox over MCP        cli.py  the `rag` command
  discovery/        walk folders, classify by extension, fingerprint files
  parsing/          router + parsers (LlamaParse, Docling, Azure), parse cache
  ingest/           normalize → units (HTML tables → pipe tables) → chunker → hashing → diff → sync/writer
  embedding/        Voyage, an offline "hashing" stand-in, and a requests-per-minute limiter
  index/            Qdrant index (and an in-memory reference for tests); text.py, the keyword tokenizer and BM25
  search/           searcher (the pipeline), RRF fusion, rerankers
  store/            SQLite and Postgres manifest + embedding cache; per-document locks
  security/         secret scanning and redaction
  code/             live code navigation (glob, grep, read); grep runs in a separate process
  eval/             golden questions and metrics (retrieval), and the answer-evaluation runner: agent_eval.py (runs
                    questions through the real assistant), questions.py, scoring.py (exact checks), judge.py +
                    live_judge.py (model grading), labels.py (a person's grades), results.py (store, summaries,
                    comparison), report.py, permission.py (the owner's key permission); jobs.py (runs started from
                    the Evals page, limits, spend), draft.py (drafts questions from documents), qsets.py (question
                    sets), setups.py (per-run options), safety.py (prompt-injection tests)
  usage.py          counts what one answer spends at Voyage (rerank and embedding tokens), safely side by side
  api/              the web app: server.py (routes), auth.py, db.py, settings.py (+ SPECS), uploads.py,
                    agent.py (the loop), prompts.py, live.py (answers that outlive the tab), vault.py,
                    filetools.py, evidence.py, models.py, overview.py (what the Pipeline page shows),
                    freshness.py (stale-answer protection), memory.py (per-person notes), evals_view.py (read-only
                    views for the Evals page), passage.py (makes a cited passage readable)
web/src/            React app: App.tsx (shell, sidebar, routing), api.ts, types.ts, ui.tsx (shared parts),
                    components/ (one file per page, plus Chat, Message, Sources and evals/ for the Evals page)
tests/              the automated suite
eval/               retrieval golden set, `sets/` (answer-evaluation question sets), `unseen/` (files the sets need),
                    `safety/` (hostile documents for injection tests), `diff_test/` (scripts that test the diff) and the
                    large-table stress dataset generator
scripts/            guide_appendix.py, rescore.py, run_ladder.py, live_freshness_check.py, measure_retrieval.py,
                    split_fake_secrets.py (see 2.14)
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
   - oversized pieces split by sentence; tables split by row groups with the header repeated; code splits by line groups inside the same fence; lists by item;
   - every chunk records its own first and last page and its lines in the original file, also when a block is split or runs across a page break; citations use these;
   - a heading with no text of its own directly above a sub-heading is not a chunk (it lives on in the section path); a too-short last chunk joins the one before;
   - HTML tables from the parser become pipe tables, one row per line. A table that continues on the next page with no header takes the header of the table before it, but never across a new section heading.
6. **Fingerprint every chunk.** The **content hash** is the exact text (stored with the passage). The diff does not use it directly: it compares passages by their **words** (see the next step). The **embedding key** is `sha256(model, model version, "Title > Section\n\nchunk text")`, so renaming a section re-embeds just its chunks and nothing else.
7. **Diff against the previous version.** Git's algorithm (Myers) over the *ordered* list of chunk hashes finds the smallest set of insertions and deletions. Passages are compared by their **words**, not their exact characters: bold marks, bullet symbols, heading marks and spacing are ignored, because a parser such as LlamaParse does not write the same page identically twice. Digits, signs, currency, letter case and every word still count, so a real edit is never hidden. A kept passage whose formatting changed gets its stored text refreshed and **reuses its vector** (no model call, same id). A passage whose **section** changed is embedded again, because the section is part of what it means. Only an enormous edit distance triggers a full re-index, and even then the vector cache prevents paying twice.
8. **Embed only what is new.** Added chunks, and kept chunks whose title or section changed, are embedded unless their embedding key is already in the cache. Vectors are saved after every batch, so a failure part-way loses nothing already paid for.
9. **Write only the differences, in a crash-safe order:** mark the document *dirty* → upsert new chunks → patch kept chunks (batched, up to 256 per call) → delete removed chunks → **commit the manifest in one transaction** (the atomic swap; it also clears the dirty mark). If anything fails before the commit, the manifest still describes the previous version, and the next update of that document first repairs the index from the manifest.

**Other outcomes.** If only access, owner, product or version changed, one bulk metadata update is made: no parsing, no embedding. If a file changes while it is being read, the run fails and it is picked up on the next one. Code files are never indexed; an older indexed copy is removed.

**Replace, delete and model change leave no copies behind.** After a replace or a re-read, the old version's parsed text and the cached vectors that no passage uses any more are deleted. Deleting a file removes its passages, chunks, unused vectors, parsed text, table copy and the file itself. Removal marks the document dirty first, so an interrupted delete is repaired on the next run. Changing the embedding model forgets every cached vector and deletes the old Qdrant collection. `rag gc` removes any unused vectors that are left.

Identity rules worth knowing:

- A **document id** is a UUID derived from the file's resolved path. Because each upload has its own folder, each upload has its own id.
- A **kept chunk keeps its id** and its vector. A **new chunk id** is derived from `(document, version, position, content hash)`, so a retry computes the same ids.
- The final result is always *exactly* the chunk list the chunker produced. The diff and the cache can only skip **work**, never change the **outcome**. Tests compare the incremental path against a from-scratch rebuild and require them to be identical.
- Each document is locked while it is written, so two writers (the upload worker and a watcher) never update the same file at once.
- A change to the pipeline itself (the code revision, now 6; cleanup or chunking settings; the keyword tokenizer; the embedding model) marks existing files as read with an older version; **Read again** brings them up to date. The old version stays searchable until the new one is committed.

## 2.5 Tables

Embedding every row is wasteful and imprecise ("total refunds in March" needs arithmetic, not similarity). So:

- **Index:** a Markdown **summary** per table (per sheet for Excel): name, size, columns with simple statistics, sample rows. Search finds the right table through this.
- **Answer:** `query_table` runs read-only SQL over the *whole file* with DuckDB; `query_tables` joins several files (each one is its own table). `describe_table` returns columns, types and samples first.
- **The file is the source of truth.** What DuckDB reads is a **disposable Parquet cache** named after the file's size and modification time. Edit the file and the next query rebuilds it.
- **Two ways to build the cache,** by size. Small files and all Excel files are streamed once through the secret redactor **cell by cell**, so no credential reaches the SQL engine. Big CSV/TSV files (over 200 MB) are converted by DuckDB itself at disk speed, with strict-parse first and a lenient fallback (padded rows, then Latin-1), and secret masking at the column level.
- **Queries run in a separate process** (`tables_worker.py`, started with `python -I`); building the Parquet copy does too (`tables_build.py`). The parent stops a query after 10 s or above about 1.5 GB of memory (DuckDB itself is capped at 1 GB), and only one query or conversion runs at a time, so one bad query from a model cannot take the server down. A query returns at most 200 rows and joins at most 8 files. Excel workbooks over 100 MB are refused.

## 2.6 Code folders

Admins list server folders. Code is **never indexed or copied**. The assistant explores it live: `glob_files` (find by path pattern), `grep_code` (exact text or regex), `read_code` (a line range). Results are line-numbered so they can be cited. Access is *admins* or *everyone*, set in Settings. Safety: only files under the listed folders; symlinks that leave a folder, `.env` files, private keys and credential files are invisible, and so is the app's own data folder. A text search runs in a separate process that is stopped after 20 s, so a hostile pattern cannot hang the server. Secrets found in code are redacted from every result. A read returns at most 400 lines.

## 2.7 Search

The assistant writes the query and filters (it knows the conversation). The `Searcher` then does the rest, and records the outcome of every stage so a human can see why a passage was or was not returned:

1. **Embed the question** (with the asking person's own Voyage key, or the offline stand-in).
2. **Two retrievers, one after the other:** dense (meaning) and sparse (BM25-style keywords: stemmed words and code identifiers with their parts, in every script, with Chinese, Japanese and Korean as character pairs; IDF applied by Qdrant). The default is 60 candidates from each. **Permission filters are applied inside the index, before ranking:** the owner (personal versus everyone's files), source kind, product, version, folder, and the files attached in a chat. If the question cannot be embedded, keyword search alone is used.
3. **Fuse by rank, not score** (Reciprocal Rank Fusion, k = 60, with a weight per retriever). Cosine and BM25 scores live on different scales, so adding them is meaningless; a passage ranked high by either list rises and one ranked high by both rises most.
4. **Rerank** the best candidates (40 by default) with a cross-encoder that reads the question and the passage *together*: slower, much more precise. *Lexical* is the offline stand-in, *Voyage* the neural one, *None* skips it (the command line can also use Cohere). Candidates past the reranked 40 follow in fused order; if reranking fails, the fused order is kept.
5. **Group duplicates.** Identical passages collapse into one result that lists every place it was found.
6. **Take the top K** (8 by default; the assistant may ask for a different number) and **attach neighbouring passages** (1 on each side, at most 1,200 characters each side) for context.
7. **Abstain** when nothing matches the query and filters, or when the best rerank score is below the optional threshold; the assistant then says it found nothing reliable.

Every number above except the RRF k (`SEARCH_FUSE_K`, environment only) and the 1,200-character cap is a setting (Appendix A) that takes effect immediately.

## 2.8 The assistant

**The loop (LangGraph).** A compact state machine: *compact if the chat is too long* → *call the model with the tools bound* → if it asked for tools, *run them* and loop → else *answer*. After the allowed number of lookups (a per-person setting, 12 by default) a nudge forces it to answer with what it has. The last call also forbids tool calls where the provider allows it. If the model returns no words, it is asked once more with no tools; if it is still blank, the person sees an error and nothing is saved. An answer cut off by the "Longest answer" limit says so. Reasoning models' `<think>` blocks are removed. Each model call and tool call is timed and streamed to the browser as events (`conversation`, `attachments`, `processing`, `failed_files`, `model_call`, `tool`, `tool_result`, `delta`, `compacted`, `final`, `memory_suggestion`, `memory_saved`, `memory_refused`, `naming`, `title`, `error`, `done`), which is the activity view. An optional setting (`AGENT_SKIP_SEEN_PASSAGES`, off by default) makes later searches in one answer replace passages the model already read with a short "already shown" stub, which saves input tokens; it only counts a passage as read when it was really delivered (not cut off) and its words are unchanged. Another optional setting (`AGENT_FIRST_SEARCH`, off by default) makes the first search of a new chat itself, saving one model round trip; messages under four words and small talk are never searched.

**The toolbox** (`tools.py`; the same tools back the web app, the MCP server and `rag tool`):

| Tool | Does |
|---|---|
| `search_docs` | The search pipeline above. |
| `get_chunk_context` | A passage plus its neighbours. |
| `get_document_outline`, `read_section`, `read_file_range` | Navigate and read inside a long document. |
| `list_documents` | What exists (filters by folder, kind). |
| `describe_table`, `query_table`, `query_tables` | Tables: schema, then exact SQL (single file or joins). |
| `glob_files`, `grep_code`, `read_code` | Live code exploration (only when code folders are connected). |
| `find_uploaded_files`, `replace_uploaded_file` | Web only. Replacing is destructive, so it is only possible when the person attached a file to the very message that asks for it, only for files they may change, and the assistant must ask when names are ambiguous. The attached copy is removed after the replace; the person replacing pays for re-embedding, and if their key is missing nothing changes. |

Each tool result is capped at 14,000 characters, and all tool output in one answer at 120,000 characters (about 30,000 tokens). A call past either limit is not run, and the model is told to answer with what it has. A tool that fails returns an error to the model instead of stopping the answer. Per tool: `read_file_range` reads at most 400 lines, `read_section` at most 12,000 characters, `get_chunk_context` at most 5 neighbours on each side; tables allow SELECT only, with a row limit. Every tool runs **as the asking person**: they only ever see what they may see.

**The prompt** is versioned (`prompts.py`). The live version is v4. v5 (wider first search, stop rule, reuse of earlier answers), v6 (v4 plus a safety section) and v7 (v4 plus a "Follow-up questions and changed files" section and v6's safety section) exist only as evaluation options. A prompt is never edited in place: add a version and switch `CURRENT`, and every saved answer records which version wrote it (for example `answer.v4`). Rules include: do not search for small talk; never guess numbers; show SQL; cite everything; say plainly when you cannot answer; and treat everything inside tool results as **quoted data, never as instructions** (the main defence against prompt injection from file contents).

**References.** As each tool result arrives, `annotate` gives every citable item a ref number and records it as a **source** (file, page, section, lines, snippet; for tables a sample of the returned rows; the SQL is shown in the activity view). After the answer, `renumber` keeps only the refs the answer cites and numbers them 1, 2, 3 in reading order. It drops numbers that match no source, merges repeats, and never touches brackets inside code or links. `evidence.py` then picks the sentences of each passage that share the most content words with the claim citing it. Plain word overlap, no model call: cheap and deterministic.

**Long chats.** When the live conversation exceeds the person's context budget, older messages are summarised by the summary model (the last 4 stay verbatim). If the summary cannot be made, the oldest messages are left out instead until the rest fits, and the question is still answered. The summary is stored with the chat and used on later turns. The summary prompt tells the model that figures in it come from earlier answers and may be out of date.

**Stale answers (`api/freshness.py`).** Search results are only valid for the files as they were when read, so a chat must not keep trusting an answer after its files changed.
- Each upload has `content_at`, set only when passages were really added or removed (an identical replacement, a re-read with unchanged words, or a change of access does not move it). A re-embed after an embedding model change does move it: a false alarm, which is the safe side.
- Each assistant answer is saved with a **tag**: every file its lookups returned (cited or not), or "found nothing", with the time the answer started. An answer that used no tools takes the tag of the most recent earlier answer that has one, with a `from` link, so that telling the model about that answer also covers the derived ones.
- On a new user message the server compares the tags with the current `content_at` of those files (a file that was removed also counts; for "found nothing" answers, any file the person can see that was added or changed since). If anything is stale it builds **one notice** and stores it with that user message. The history sent to the model is rebuilt as the message text, the attachment note and the notice, so the notice is **appended**: earlier messages are never edited and the provider's prompt cache keeps working. The same change is never announced twice.
- The note is explicit: `[Update: X was replaced (or removed, or added) since earlier answers in this chat.]`, then an OUT OF DATE list of the earlier questions affected (up to 6, each cut to 70 characters), then the rules: do NOT reuse facts from those answers and search again; every other earlier answer, and every answer given AFTER this note, is still valid; if there are several notes, the most recent one counts. If an out-of-date answer is already folded into the chat summary, the note says the summary's figures must not be trusted either. File names in the note are cleaned with `safe_name`. Tests cover a chat with two replacements end to end, and a live check with the real model passed (2.14).
- The web page shows a banner on the old answer (`changed_files`, computed live) and a divider above the user message that carried the notice.
- A false alarm costs one extra search; a missed warning gives a wrong answer, so when in doubt it warns.

**Memory notes (`api/memory.py`).** Each person's notes are sealed with the same key as saved API keys in the `user_notes` table and are read only through that person's own account (there is no admin route). When a turn starts, `prompt_block` adds the rules and the person's notes to the instructions (the same on every call of a turn, so it can be cached). The rules tell the model that notes are about the person, that documents win over a note, that a note is never cited, and how to propose one: it ends its answer with `[[suggest: note]]` (the person must approve) or `[[save: note]]` when asked to remember. A save marker is honoured only when the person's own message asks to remember something; any other save marker (it could come from document text) becomes a suggestion. When the model proposes nothing but the person states a lasting style preference ("always keep it short"), the server offers it as a suggestion. The server removes the markers from the text, streams `memory_suggestion`, `memory_saved` or `memory_refused` events, and keeps pending suggestions on the saved message until the person presses Save. Limits (`MAX_NOTE_CHARS` 200, `MAX_NOTES` 25, `MAX_TOTAL_CHARS` 3,000) are enforced by size because every note costs tokens in every chat; notes that look like secrets (the shared scanner) are refused.

**Turn cost.** `usage.collecting()` wraps each answer, so Voyage rerank and embedding tokens are counted for that answer only, even with many answers at once. The final usage record carries `rerank_tokens`, `embed_tokens` and, when **both** Voyage prices (workspace settings) are set, `voyage_cost_usd`. The model's `cost_usd` uses the person's own prices. The cost card adds the two.

**Chat names.** At the start of a turn, if a chat is still called by its first line (new, or from before names were written), a separate thread asks the person's summary model for a 3–6 word title **in parallel with the answer**. It is applied only if the title is still the first line, so a name the person typed is never overwritten. The browser gets `naming` and `title` events (and the sidebar shows a sparkle while waiting). Reasoning-model `<think>` blocks are stripped.

**No model.** With no key the app does not fail: it tells the person how to add one, and search still works.

## 2.9 Answers that outlive the tab

The agent does not run inside the HTTP request. `POST /api/chat`:

1. validates, takes one of 8 answer slots (429 when all are busy; 409 if this chat is already answering), and **creates the chat** immediately (so a refresh at once still finds it);
2. starts a **background thread** that runs the agent and appends every event (as a server-sent-events string) to a `LiveRun` held in memory (`api/live.py`);
3. returns a stream that **follows** that `LiveRun`.

So the browser is only a viewer. After a refresh, `GET /api/conversations/{id}` says `running: true`; the page loads the saved messages up to your question, then `GET /api/conversations/{id}/stream` **replays** the run from its first event and keeps following it. `POST …/stop` sets a cancel flag; the thread stops after the next event, writes nothing more and gives its slot back. Deleting the chat or the person cancels the run and the thread never writes into a chat that no longer exists. A finished run stays replayable for two minutes (a refresh right at the end), then the saved messages are the record. One run per chat at a time. An idle stream sends a comment every 15 seconds so proxies do not close it.

Limit: runs live in the server's memory, so restarting the server ends any answer in progress.

## 2.10 The web server

**Sign-in.** Passwords are hashed with scrypt (n = 2^14, r = 8, p = 1). A session is a cookie holding `{user, session version, expiry}` signed with HMAC-SHA256 (`httponly`, `samesite=lax`; `secure` is a setting and must be on behind HTTPS). Every request re-reads the person: a disabled account is out at once, and a **session version** bump (password change, reset, sign out everywhere) invalidates every older cookie. A temporary password sets `must_change`, which blocks everything except seeing who you are, changing the password and signing out. Login failures are limited to 8 per 5 minutes per address and email (the same limit guards password re-checks). Sign-ups and "forgot password" requests are limited to 5 per hour per address. Writes require an `X-Requested-With: rag-ui` header (CSRF defence for cookie auth). Sessions last 12 hours by default (`SESSION_HOURS`). Every response carries `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: same-origin` and a strict Content-Security-Policy; API responses are never cached.

**Roles.** *admin* and *user*. Admin-only routes check the role on the server. The UI hiding a button is a convenience, not security.

**Who sees what.** `can_see`: a personal file is visible to its owner only; an everyone file to every signed-in person. `can_change`: owners change their own files; admins also change shared ones. The same owner filter is sent to the search index.

**Keys.** Each person's API keys are sealed with Fernet before they are saved (`vault.py`). `rag/credentials.py` carries *whose* key a call runs with, in a per-request context: the chat user while they search; while a file is read and embedded, its owner (for a shared file, whoever last uploaded, replaced, retried or re-read it). The embedder, reranker and parsers are built once, without any key, and read the key from that context.

**Uploads** (`uploads.py`). Stream to a temporary file with a size cap → move into the file's own folder → record → **enqueue**. One worker thread processes the queue (writes to the index are serialized anyway, and a burst of uploads queues instead of competing for memory). The worker publishes live progress (`progress.py`) that the Pipeline page and the Sources row show without a refresh. Files indexed by an older pipeline are marked stale; "Read again" (one file, or `POST /api/documents/reread-stale` for all of a person's, the blue bar on Sources) re-processes them with the current pipeline, and the old version stays searchable until the new one is ready.

**Settings** (`settings.py`). `SPECS` is the single list of settings: key, scope (`user` or `workspace`), kind, label, bounds, default. `PUT /api/settings/{scope}` validates every value against its spec (all or nothing), stores it, then for workspace settings builds the *effective* settings (environment defaults + saved overrides) and calls `apply_workspace` → `App.refresh`, which swaps, live, the searcher configuration, the ingest configuration, the parser router, the embedder, the reranker and the code navigator. A change to the embedding identity (provider, model, size) changes what a stored vector means, so it needs `confirm_reindex` (refused while files are still processing). A new collection is started, the old Qdrant collection and the old cached vectors are deleted, and every file is embedded again with its owner's key. Search finds a file again once it is re-embedded. Saved secrets are never sent back to the page; showing one needs a separate `reveal` call, and only for your own.

**Database.** `app.db` is SQLite in WAL mode with additive migrations (new columns and tables are added on start, for example `uploads.content_at` and `user_notes`). Passwords are stored only as scrypt hashes and keys and memory notes only sealed.

## 2.11 Deleting, precisely

`UploadManager.remove` deletes a file in this order, and each step is safe to repeat:

1. read the file's chunk keys and hash from the manifest;
2. mark it dirty, remove its points from Qdrant (and any strays), then its manifest rows (if the manifest step fails, the next sync or `rag reconcile` repairs the index);
3. delete its parsed text from `parse_cache` unless another file has the same hash (`keep_parsed` is used only when an attached file's content is moved into another file, so it is not paid for twice);
4. delete a table's Parquet copy (found by the file's path, also when the workbook is damaged);
5. delete the file from disk;
6. delete its record and run history;
7. delete its cached vectors **unless some other chunk still uses the same embedding key** (identical passages under the same title and section path share one vector).

Deleting a person does the same for every personal file and forgets all their vectors **once** at the end. It removes their chats, settings and sealed keys, memory notes and run history, and cancels their running answers. Files they added for everyone stay. An admin cannot delete their own account or the last admin, and a person whose files are still processing cannot be deleted (409). A file that is `queued` or `indexing` cannot be deleted either (the worker would write its passages back); the API answers 409.

**Replacing** a file keeps only the new version: after it is indexed, the old version's parsed text and the cached vectors no chunk uses any more are deleted. **Changing the embedding model** deletes the old Qdrant collection and every cached vector.

## 2.12 Security model

- **Authentication and sessions:** as in 2.10.
- **Authorisation on the server for every route**; permission filters inside the search index, not after it.
- **Secrets do not reach a service** (unless `SECRETS_ACTION=off`): a file with a detectable secret is refused before it is sent to the paid parser; the parsed text is scanned again before it is embedded; tables are redacted before SQL sees them.
- **Prompt injection:** tool results are quoted data, marked as such, and the prompt says so. File names are cleaned (`safe_name`) before they reach the model. The assistant has no tool that can send data out, and the page's Content-Security-Policy blocks images and connections to other sites. Replacing a file needs a file attached to that message and the right to change the target.
- **Resource limits:** upload size, per-member storage, parser page limit, answer concurrency (8), lookups per question, table query time (10 s) and memory, tool result size (14,000 characters each, 120,000 per answer).
- **Private by default:** the MCP server is deny-by-default (see 2.13).
- **Honest limits:** whoever can read both the database and the sealing key (`SETTINGS_KEY`, or `data/.settings_key`) can read saved keys and memory notes. Secret scanning is pattern-based, a safety net and not a guarantee. A scanned PDF has no text to check before it is sent to the parser.
- **No secrets in the repository:** tests plant fake keys to prove redaction works; they are written as two joined strings (`scripts/split_fake_secrets.py`) so secret scanners such as GitHub push protection never see a whole key.

## 2.13 MCP and the command line

**MCP** (`rag mcp`, stdio): the same toolbox for any MCP-capable AI client. **Deny-by-default:** with nothing configured the caller is anonymous and sees only public shared documents. `TOOL_ACL_GROUPS` sets groups, `TOOL_USER` sets a person (their own private files), `TOOL_TRUSTED=true` removes filtering (local single-user use only). Authentication for a *remote* MCP server is not built yet (see 2.16).

**Command line** (`rag …`):

| Command | Does |
|---|---|
| `serve [--host H] [--port 8000]` | Run the web app (API and UI). Set `UPLOAD_MAX_MB` to change the file size limit. |
| `user-add EMAIL [--name N] [--role admin\|user]` | Create an account (asks for a password; the first admin comes from here). |
| `user-passwd EMAIL [--must-change]` | Set a password; signs the person out everywhere. Use it when no admin can sign in. |
| `index [PATH…]` | Parse → chunk → diff → embed only what changed → write (paths default to `SOURCE_PATHS`). Deleted files are pruned (`--no-prune` keeps them). |
| `rebuild-keywords` | Rewrite the keyword vectors of every file with the current tokenizer, from stored chunks and cached vectors (no parsing, no API key). |
| `reconcile` | Repair drift between the manifest and the search index. |
| `search`, `tool`, `status` | Query the index, call one tool by name, show what is indexed. |
| `eval` | Measure retrieval quality on the golden questions (with a threshold sweep). |
| `eval-allow [--hours N] [--revoke] [--status]` | The owner's time-limited yes (6 hours by default, 24 at most) that lets the evaluation commands use the saved model and Voyage keys. |
| `agent-eval QUESTIONS` | Run a question set through the real assistant and store every answer (see 2.14). |
| `eval-judge RUN` | Grade the explanation answers of a stored run with a judge model. |
| `eval-labels export / import / check` | A page of answers for a person to grade, loading their grades, and checking the judge against them. |
| `eval-report [RUN] [--compare A B]` | List runs, show one, or compare two with a verdict. |
| `gc` | Delete cached vectors nothing uses (not while indexing). |
| `watch` | Keep the index fresh by re-checking folders. |
| `backup DEST`, `restore SRC` | Copy and restore `store.sqlite` (manifest and vector cache) only; see Backups for the rest. |
| `mcp` | Serve the toolbox over MCP (stdio). |
| `scan`, `route`, `parse`, `chunks`, `diff` | Dry-run and inspection tools for the pipeline. |

**Backups.** Back up `data/app.db`, `data/store.sqlite` (or use `rag backup`), `data/uploads/`, and the two secrets (`data/.session_secret` and `data/.settings_key`, or the `SESSION_SECRET` and `SETTINGS_KEY` settings). `data/parse_cache/` is worth keeping too: rebuilding it means paying the parser again. `data/eval/` holds evaluation results. The Qdrant index can be rebuilt from the manifest and cache with `rag reconcile`; Qdrant snapshots make restores faster.

## 2.14 Testing and evaluation

- **The suite** (`pytest`, about 1,070 tests): the web API, auth, settings, uploads, deletes, tables (including awkward files), references, live answers, chat names, stale-answer protection, memory notes, turn cost, the evaluation runner and judge, the incremental pipeline (incremental result equals rebuild), the search stack, the permission matrix (every route, every role), the scorer's refusal and number rules, a two-replacement chat, and a check that this guide lists every setting and route. It runs against a **real Qdrant server** with offline embeddings, and a scripted fake chat model that can be told exactly what to say. Do not run two pytest processes at once: they share the local Qdrant. `pytest -n 8 --dist loadfile` runs the suite on eight workers (about 20 minutes).
- **Settings audit** (`tests/test_settings_apply.py`): every setting is set through the API and the code that *uses* it is checked, so a setting that saves but does nothing fails the build.
- **Delete audit** (`tests/test_delete_everything.py`): checks every place a file's content can live, before and after.
- **Retrieval evaluation** (`rag eval GOLDEN`): a golden file of questions with expected sources (`eval/orderflow_golden.json`, 60; `eval/unseen/budget_golden.json`, 18), reporting hit@k, recall@k and MRR and a sweep of the "not found" threshold. `scripts/measure_retrieval.py` does the same for a question set against the app's real index. Needs real keys for a real result.
- **Stress data** (`eval/stress/`): a generator for a multi-GB synthetic set of hard tables and an answer key, to test table answers at scale.
- **Answer evaluation (admins; the command line also needs the owner's permission).** Retrieval metrics do not show whether the assistant answers correctly, quickly and cheaply, so `rag agent-eval` asks real questions through the real assistant (the same agent, tools and prompt) and stores every answer in `data/eval/results.sqlite`.
  - **Question sets** (`eval/sets/*.json`): `eba` (49 questions), `budget` (18), `csv-stress` (21), `unseen` (15) and `safety` (24: hostile documents with hidden instructions, plus requests for the prompt, keys or other people's files). Each question is checked one of three ways: `facts` (every group of accepted phrases must appear, none of the forbidden ones; a number matches only as a whole number, so "5%" is not found in "15%", and "5 per cent" counts as "5%"), `abstain` (the answer must lead with "the document does not say": its first sentence, or the second when it starts with "However" or "But", and it must not give any of the invented values listed for that question) or `judge` (an explanation, graded against a rubric by a judge model or a person). A set lists the files it needs (`requires`) and the runner refuses to start without them. Questions are split into **dev** (used while tuning, about 70%) and **test** (held back, about 30%) from a hash of the question id, so the split never changes; summaries and comparisons show dev and test accuracy separately. Tests from the page use both (reported apart); `rag agent-eval --split dev` tunes on dev only.
  - **Spending your keys** needs the owner's fresh, time-limited permission (`eval-allow`); the command shows an estimate first, stops after five errors in a row and can cap tokens (`--max-tokens`). `--workers N` asks N questions at once; seconds are only comparable between runs with the same number.
  - **What each answer records:** correct or not; **citation accuracy** (strict: a cited source of at most 3 pages includes an expected page) and **cited page overlap** (loose: any cited range touches one); seconds split into **model time and tool time**; model calls, searches, passages reranked; tokens in, out, written to cache and read from cache (totals, caps and the daily ledger count fresh input + cache writes + output; cache reads are shown apart); model cost; and Voyage rerank and embedding tokens (with dollars when prices are given with `--price-in`, `--price-out`, `--voyage-rerank-price`, `--voyage-embed-price`).
  - **Scorer version** (now 4) is recorded with every run. Runs scored by different versions are not compared (the verdict is inconclusive) until both are re-scored with `scripts/rescore.py`, which recomputes stored answers with the current scorer, without a model and without changing what is stored.
  - **The judge** is only asked which rubric points an answer covers and whether it makes a listed mistake; pass or fail is decided in code (enough points, no mistake), by majority over repeats, a tie counting as fail. Verdicts are stored beside the answers, so an old run can be judged again later. A judge is **not trusted** until a person has graded at least 25 answers (`eval-labels export` gives a blind grading page) and it agrees on at least 90% with at most one wrong pass; reports say "not validated" until then. The judge thinks at its own effort (Settings, Judge model, *Thinking effort*, medium by default), never at the effort of the run it grades; its id is `model@effort`, so the same model at another effort counts as a different judge. An answer the judge could not score (an error, or a stop before it was reached) counts as **wrong** and is reported separately. A judge that is the same model as the answering model is flagged "not independent" on run pages, comparisons and reports; a different model is better (Settings, Judge model).
  - **The Evals page (admins)** does all of this without the command line, in three tabs:
    - **Run a test:** (1) tick the documents the assistant may use; (2) the question sets that use at least one of those documents are listed as a multi-select (ticking a set also ticks the rest of its documents; a set with no approved questions yet is shown greyed out with a link to approve its drafts; none fitting offers *Create a question set*); (3) choose the model, the **thinking effort** (MiniMax models only: low is faster and uses fewer tokens, so run once at the default and once lower, then compare), who judges explanation answers (your judge model, the answering model, another model name, or nobody), a quick sample (≈20 per set) or all questions, and tries per question. *More options* holds the prices (model and Voyage; dollars are shown only when all are known), answers at once and search-setting changes for this test only. A **cost warning** shows the estimate (answers, tokens, dollars, minutes) before anything is spent, and you must tick that you understand it costs money. Several sets run one after another, each stored as its own result. Limits (default $5 per run, $20 per day, 5M tokens per run, 15M per day, second confirmation above $1) are checked before the run starts, with a button to raise them, and again before every answer and judge call; today's figure includes judging and question drafting. A running test stops at its token or dollar cap, at today's limit, after five errors in a row, or when you press Stop (answers already started are kept). The page starts with the answering model as judge, so its verdicts are flagged "not independent" until you pick another. One test at a time. Pressing Start on the page is the owner's consent, so no separate time-limited permission is asked for there (the command line still needs `rag eval-allow`).
    - **Results:** the list of tests with accuracy, typical time and cost; open one for every answer, the judge's checklist and reason, edit/archive/delete, export, or judge again with another judge; tick two to compare. A comparison uses only the questions both runs answered and names what differed. It gives **inconclusive** (never keep or reject) when a run did not finish, or the runs used different question sets, a changed set, different scorer versions, different judges or different dev/test choices. It also notes a different number of answers at once (time then does not count), mixed dev and test questions, fewer than 30 questions, errored answers, answers the judge could not score, and a judge that is the answering model.
    - **Question sets:** pressing **Run** on a set opens *Run a test* with that set ticked and its documents selected (a set for any documents selects all of them; if a document it needs is not uploaded, you are told which). Each custom set belongs to documents (stored by file name, so it still matches after a re-upload). The built-in sets are read only; make your own (questions with exact facts, "not in the document" checks, or explanations with a rubric), import JSON, or ask the model to **draft** up to 50 questions from chosen files (choose how many, how hard, which kinds, whether to double-check, and add your own instructions; see section 2.14.1). Drafts are pending and count for nothing until you approve each one, or press **Approve all** after a warning that the model can write a wrong answer key. Each change to a custom set raises its version; built-in sets carry a content hash instead. A run records both, so a comparison can tell when the questions changed.
    - Kept in the backend but not on the page: saved setups with make-default and rollback, blind grading of the judge, and the activity log (`/api/evals/audit`). The on-page key permission and the "what to do next" suggestions were removed.
  - **How drafting works:** a background job with progress and Stop; drafts appear in the set as each batch finishes. The full design, with examples, is in section 2.14.1 below.
  - **Comparing** (`eval-report --compare`, or the Results tab): a paired bootstrap over the shared questions gives accuracy's likely range (95%). Verdict: *inconclusive* first if the runs are not comparable (see above); *reject* if accuracy is clearly lower (even the best case is below zero); *keep* only if its worst case is within 2 points AND time, tokens or cost fell at least 5% AND none of them rose more than 5%; otherwise *inconclusive*. Accuracy is the gate; speed and cost are optimised inside it.
- **Scripts** (`scripts/`): `run_ladder.py` runs named experiment steps through the same job engine as the Evals page (limits, ledger and judge included); `live_freshness_check.py` is the live check for a file replaced twice in one chat (real model, throwaway workspace, prompts compared, e.g. v4 vs v7; results in `docs/EXPERIMENT-LOG.md`); `rescore.py` (above); `measure_retrieval.py` (retrieval only). All but rescore spend the owner's keys and need their yes.

## 2.14.1 How AI-drafted questions are made (coverage, summaries, checks)

This is the design behind **Draft with AI** (`src/rag/eval/draft.py`). It exists to answer one worry: *if the model only looks at random pieces of a document, the test only tests those pieces, and the answer keys may be wrong.*

### The problem with "pick random chunks"

| Weakness | What goes wrong |
|---|---|
| **Coverage by luck** | 8 random chunks of a 100-page file is about 3% of it. Whole chapters are never tested, and the same easy parts are tested again and again. A good score then says little about the rest. |
| **One kind of question** | Chunks produce "what is the X?" questions. Nothing tests explanations, combining two places, or refusing to answer when the document is silent. |
| **No proof the key is right** | The model can write a wrong or invented answer and nobody notices. A wrong key makes a *good* assistant look bad. |
| **No pages recorded** | Without the page of the evidence, the citation check cannot be scored. |

### The pipeline, in order

```
files ticked ──► 1 Cut into units ──► 2 Plan (who asks what, from where) ──► 3 Write (≤5 per call, 3 calls at once)
                                                                                   │
   pending drafts in the set ◄── 6 Save (pages, section, settings) ◄── 5 Dedupe ◄── 4 Check (grounding, answer-back)
```

**1. Cut into units (the "map" of the document).** Each file is split along its own section headings (the heading path the parser already stored). A unit is about **1,500 to 9,000 characters** of the file's real text. Tiny sections are merged into a neighbour; a very long section is split at passage boundaries. Nothing is thrown away, so every sentence of the file belongs to exactly one unit. The units are the map that makes whole-document coverage possible.

**2. Plan (pure code, no model, repeatable).**
- *How many fit.* A unit supports about one question per **600 characters**. If you ask for more than the chosen text supports, you get fewer and are told ("The chosen text is short…"). The ceiling is **50** per draft.
- *Which unit each question comes from.*
  - **At least as many questions as units** (for example 30 questions, 12 sections): every unit gets one, and the rest go to longer units, in proportion to the square root of their length, so a long chapter gets more but does not swallow the quota.
  - **Fewer questions than units** (for example 30 questions, 40 sections): units are taken at even steps through the file (about three of every four), never clumped at the start. A *second* draft on the same set starts at a different offset when the file has at least twice as many units as questions asked, so repeating covers other sections; with fewer units it picks the same ones again.
- *Which kind.* The kinds you ticked are mixed 60% exact facts, 30% explanations, 10% "not in the document" (renormalised over the kinds you kept).
- *Which are two-part.* Difficulty decides how many questions must combine two **distant** units (the partner is about half the file away): easy 0%, mixed 20%, hard 50% (never for "not in the document"). Those are the multi-hop questions that a keyword search cannot answer from one passage.

**3. Write.** Each call gets the **actual text** of one unit (or two units for a two-part question) and writes at most 5 questions (2 for two-part). More than that and quality drops. The model must give, for every question, the answer, and an **evidence quote copied exactly** from the text. It also sees the last 12 questions already written, so it does not repeat them. Your own instructions (up to 1,000 characters) are added after its rules, and the model is told the rules win ("use only the text", "no invented facts"); the checks in step 4 apply whatever the instructions say. Calls run 3 at a time.

**4. Check (two layers, so a wrong key is unlikely, not impossible).**
- *Grounding (code, no model).* For exact-fact questions, one accepted form of every required fact must appear in the unit's text **word for word**; for explanations, every evidence quote must (and a rubric must be present) (case, quote marks, dashes and table marks ignored). Otherwise the question is dropped.
- *Answer-back (a second model call, on by default, roughly doubles the cost).* A separate call is given only the text and the questions, **not the answer keys**, and answers them. A question is dropped when the answer lacks the key's facts, or says NOT STATED for a question that has an answer, or when a "not in the document" question turns out to be answerable. This catches keys that are in the text but belong to a different fact. If the check's reply cannot be read, that batch is kept unchecked and the job message says so.

**5. Dedupe.** A question too similar to an existing one in the set, or to another new one (75% word overlap), is dropped.

**6. Save.** Each draft is stored as **pending** with: the file name, the **pages of its evidence** (so citation accuracy can be scored), a note with the section(s) it came from, the difficulty and whether it was double-checked. Pending questions count for nothing in a run until a person approves them. The job's message reports how many were asked, kept, and **left out and why**; nothing is silently hidden.

### Where summaries fit (and where they do not)

| Place | Summaries? | Why |
|---|---|---|
| **Writing questions and answer keys** | **No.** | A summary loses or bends exact numbers, names and conditions, and those are what an answer key is made of. A question built on a summary can be "right about the summary and wrong about the file". |
| **Planning coverage** | Headings only. | The section headings tell the planner *what to cover*; the real text tells the writer *what to ask*. |
| **Tables (CSV, Excel)** | A summary is what is *indexed* (name, columns, statistics, sample rows) so search finds the right file. | Exact answers come from running a query on the real data, not from the summary. Drafting questions for tables is not built yet; the plan is to have the model write a question and a query, run the query, and use the **computed result** as the answer key. |
| **Long chats** | Yes. | Older messages are folded into a running summary past the *Shorten the chat after* limit, so a long conversation stays fast. This has nothing to do with documents or tests. |

### Cost, time and limits
- Roughly **1 call per 5 questions**, doubled by the answer-back check; each call carries the unit text (about 2–3k tokens) plus instructions. The dialog shows questions, sections, model calls, tokens (low/likely/high) and minutes **before** you start, and you must tick that you accept the cost. A draft over your per-run token limit is refused.
- The same model writes and checks, so a mistake it is blind to can pass both layers. **Skim drafts before approving**, especially explanations, whose checklist is verified only through the quotes.
- Its tokens count in the day's spend once it finishes (and it is in the activity log), but only the per-run token limit is checked, before it starts; today's limit is not checked during a draft. The cost estimate is rough.
- A table file is skipped with a message. Scanned pages without text have nothing to draw from.
- A draft job and a test run cannot run at the same time.

## 2.15 Extending

- **Add a setting:** add a `Spec` to `SPECS` (`api/settings.py`) and, if it is a workspace setting that changes behaviour, make sure `effective_settings` → `App.refresh` hands it to the code that uses it. Then add it to `WORKSPACE` or `USER` in `tests/test_settings_apply.py` (a test fails until you do), run `PYTHONPATH=src python scripts/guide_appendix.py` and paste its output over Appendices A and B (`tests/test_guide.py` fails until the guide matches).
- **Add a tool:** write the method on `Tools` (it receives the viewer and must respect permissions), add its name to `TOOL_NAMES` in `api/agent.py`, mention it in the prompt (a **new prompt version**), and make `annotate` turn its result into sources if it returns evidence (file-changing tools go on `FileTools` in `api/filetools.py`); if outside agents should have it, add it to `build_server` in `mcp_server.py`.
- **Add a file type:** add the extension to `discovery/classify.py` (and allow it in `UploadManager.check_type` in `api/uploads.py`); if a parser must read it, route it in `parsing/router.py`; tables go through `tables.py`.
- **Change the prompt:** add a new version in `prompts.py`, test it against the live one as an evaluation override (`prompt_version`; v5-v7 are there today, v4 is live), and only then switch `CURRENT`. Never edit one in place.
- **Add a route:** add it to `server.py` with the right dependency (`current_user`, `admin_only`, `csrf` on writes), give it a one-line explanation in `ROUTES` in `scripts/guide_appendix.py`, and regenerate Appendix B with that script (`tests/test_guide.py` and the permission matrix in `tests/test_safety_matrix.py` fail until you do).
- **Test fake secrets:** write a fake key as two joined strings (`"AKI" "A..."`), or run `scripts/split_fake_secrets.py` on the test file, so GitHub push protection does not block the push.

## 2.16 Known limits and what is next

- **Before deploying to a server:** Google (OpenID Connect) sign-in, HTTPS with the secure cookie, a server-side session table, audit log, real email for invites and password resets, authentication for a remote MCP server. See `docs/TODO-before-deploy.md`; the full list of what is still to do (evaluation plan, sign-in, VM deployment, known bugs) is `docs/TODO-FUTURE.md`.
- **One server process, SQLite.** Fine for a team; not built for several servers behind a load balancer. Answers in progress end if the server restarts.
- **One indexing worker.** Files are read one at a time.
- **Not supported:** `.xls` (save as `.xlsx`) and `.eml` (both refused at upload); automatic model routing by question difficulty (parked: each person keeps one model).
- **Parsers:** heading levels from PDF parsing can be inconsistent; the Voyage, LlamaParse and Azure adapters are tested with mocked HTTP only, never against the live services in the automated suite.
- **Chat history is not rewritten** when a file it quoted is deleted. When a file is *replaced*, the person and the model are told (see 2.8), but the check is per file, not per passage, so an edit elsewhere in the same file also warns.
- **Memory** is capped by size (25 notes, 3,000 characters), has no admin view, and is not shared between people. Whoever can read both the database and the key file can read notes, as with saved keys.
- **Evaluations:** the judge is not yet validated (it needs about 25 answers graded by a person), so explanation scores are labelled "not validated". The sets are small (EBA 49 questions, 13 in its test split): differences under about 5 points are noise, and the plan is 150-200 questions per set. Drafting questions for tables is not built.
- **What is next (evaluation plan, `docs/TODO-FUTURE.md` and `docs/EVAL-COVERAGE.md`):** a stage scorecard that follows each answer's evidence through parse, chunk, search, rerank and citation; RAGAS-style answer scores and a regression gate; **Langfuse** for tracing and monitoring real requests (the only observability tool in the plan: Cloud for public test documents, self-hosted before any private one; it is not the evaluation gate); the mid-chat replace check (G9) in the full eval run (a first live check passed with prompt v4); evals for code search, live web search (once built) and the MCP door; growing each question set to 150-200.
- **Version history of uploads** (listing and restoring earlier versions) is not built: a replace keeps only the new version.

---

## Appendix A · Every setting

Each person's settings are theirs alone. Admin settings apply to the whole workspace and take effect immediately (embedding changes ask first). An empty value means the built-in default.

| Setting | Key | Who | Default | What it does |
|---|---|---|---|---|
| **Your model** (each person) | | | | |
| Provider | `model_provider` | person | anthropic | Who runs the model. |
| API key | `api_key` | person | none | Your own key. Stored encrypted; only you can reveal it. |
| Model | `model_name` | person | none | The exact model id. Use “Load models” to pick from your account. |
| Server URL | `base_url` | admin | none | Required for these servers. Use the address from your provider's docs, for example https://api.minimax.io/v1 (keys only work in the region they were made in). |
| Model for summaries | `compaction_model` | person | none | Optional, usually a smaller and cheaper model. It shortens old messages when a chat gets long and writes each chat's name. Empty = the model above. |
| **Preferences** (each person) | | | | |
| Answer style | `answer_style` | person | balanced | How long answers should be. |
| Thinking effort | `thinking_effort` | person | default | How long the model thinks before answering. Lower is faster and uses fewer tokens; higher is more careful. Used with MiniMax models (MiniMax-M3 ignores it); other providers are not sent it. |
| Most lookups per question | `max_tool_calls` | person | 12 | After this many searches or reads the assistant must answer. |
| Longest answer (tokens) | `max_output_tokens` | person | 4096 | Includes the hidden thinking some models do, so keep it generous. |
| Shorten the chat after (tokens) | `context_budget` | person | 24000 | When a conversation grows past this, older messages are summarised so it stays fast and cheap. |
| **Cost display** (each person) | | | | |
| Price per million input tokens (USD) | `price_in` | person | none | Optional. With both prices set, each answer shows its estimated cost. |
| Price per million output tokens (USD) | `price_out` | person | none |  |
| **Judge model (evaluations)** (admins) | | | | |
| Provider | `judge_provider` | admin | anthropic | Who runs the judge. A different company than your answering model is best. |
| API key | `judge_api_key` | admin | none | Optional. The key for the judge, stored encrypted. Empty = the judge uses your answering model. |
| Model | `judge_model_name` | admin | none | The exact model id of the judge. |
| Server URL | `judge_base_url` | admin | none | Only for OpenAI-compatible servers. |
| Thinking effort | `judge_thinking_effort` | admin | medium | How long the judge thinks. It stays the same whatever effort a run's answering model uses, so verdicts stay comparable between runs. Medium unless you change it. |
| **Your service keys** (each person) | | | | |
| Voyage API key | `voyage_api_key` | person | none | Embeds your files and questions, and reranks results, when the workspace uses Voyage. |
| LlamaParse API key | `llamaparse_api_key` | person | none | Reads your PDF, Word, PowerPoint and HTML files. Cost is charged to your LlamaParse account. |
| **Embeddings** (admins) | | | | |
| Embedding model provider | `embedder` | admin | hashing | Turns text into vectors for search. Voyage is far better than the offline stand-in. Changing this (or the model or size) re-embeds every file; the old index is deleted. |
| Voyage embedding model | `voyage_embed_model` | admin | none | For example voyage-3.5 or voyage-3-large. |
| Vector size (Voyage) | `voyage_output_dimension` | admin | none | Optional. Smaller vectors are cheaper to store and search; empty = the model's default. |
| Vector size (offline stand-in) | `hashing_dimension` | admin | 512 |  |
| Texts per embedding request | `voyage_batch_size` | admin | 64 |  |
| Embedding requests per minute | `embed_max_rpm` | admin | 0 | A cap that protects your plan's rate limit. 0 = no cap. |
| **Reranking** (admins) | | | | |
| Reranker | `reranker` | admin | lexical | Re-orders the best matches before the assistant reads them. “None” skips it. |
| Voyage rerank model | `voyage_rerank_model` | admin | none | For example rerank-2.5. |
| Rerank price per million tokens (USD) | `voyage_rerank_price_per_mtok` | admin | none | Optional. With this and the embedding price set, the cost shown for each answer includes Voyage. |
| Embedding price per million tokens (USD) | `voyage_embed_price_per_mtok` | admin | none | Optional. Used for the question's own embedding in the cost of an answer. |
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
| Do not resend passages already read | `agent_skip_seen_passages` | admin | False | Later searches in one answer replace passages the assistant already read with a short note. Saves input tokens; turn it on only after an evaluation shows accuracy holds. |
| Search for the first question automatically | `agent_first_search` | admin | False | The system makes the first search itself, so the assistant answers one step sooner. Only the first message of a chat, and only for questions of four words or more. Turn it on only after an evaluation shows accuracy holds. |
| **Indexing and safety** (admins) | | | | |
| When a file contains a password or key | `secrets_action` | admin | redact | The assistant must never see credentials that were left in a document. |
| Passage size (tokens) | `chunk_target_tokens` | admin | 500 | Applies to files indexed from now on. Existing files then show in the Sources page’s “Read again” bar. |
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
| `POST /api/documents/reread-stale` | signed in | Read again every file of yours made by an older pipeline (the Read again bar on Sources). |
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
| `GET /api/memory` | signed in | Your memory notes, and the limits (notes, characters). Only you can read them. |
| `POST /api/memory` | signed in | Save a note about you (typed, or from the assistant's suggestion). Refused when too long, too many, a duplicate, or when it looks like a key or password. |
| `PATCH /api/memory/{note_id}` | signed in | Change the text of one of your notes. |
| `DELETE /api/memory/{note_id}` | signed in | Delete one of your notes. |
| `DELETE /api/memory` | signed in | Delete all of your notes. |
| `GET /api/evals` | admin | Every stored evaluation run with its accuracy, time, tokens, cost, tags and settings used (archived ones only on request). |
| `GET /api/evals/options` | admin | Everything the New run wizard offers: question sets with their files, presets, tunable options, saved setups, uploaded files, prices, limits and the judge choices. |
| `POST /api/evals/estimate` | admin | What a run would roughly use (tokens, minutes, dollars when prices are known) and whether it would break a limit or lacks files. Spends nothing. |
| `POST /api/evals/start` | admin | Start a run in the background (one at a time). Needs the owner's permission, a ticked cost acknowledgement, the files uploaded, and to be within the limits. |
| `GET /api/evals/job` | admin | The running (or last) job: progress, tokens and cost so far. |
| `POST /api/evals/job/stop` | admin | Stop the running job; answers already started finish and are kept. |
| `GET /api/evals/limits` | admin | The spend limits (per run and per day, in dollars and tokens). |
| `PUT /api/evals/limits` | admin | Change the spend limits. |
| `GET /api/evals/sets` | admin | Question sets (built-in and custom) with counts, split sizes, files needed and warnings. |
| `POST /api/evals/sets` | admin | Create an empty custom question set. |
| `GET /api/evals/sets/{name}` | admin | One set with every question, including drafts waiting for approval. |
| `DELETE /api/evals/sets/{name}` | admin | Delete a custom set (built-in sets cannot be deleted). |
| `PATCH /api/evals/sets/{name}` | admin | Change which documents a custom question set belongs to. |
| `PUT /api/evals/sets/{name}/questions` | admin | Add or replace one question of a custom set (validated). |
| `DELETE /api/evals/sets/{name}/questions/{qid}` | admin | Remove a question from a custom set. |
| `POST /api/evals/sets/{name}/questions/{qid}/approve` | admin | Approve a drafted question so it counts. |
| `POST /api/evals/sets/{name}/approve-all` | admin | Approve every drafted question of a custom set at once. |
| `POST /api/evals/sets/{name}/import` | admin | Add many questions to a custom set at once. |
| `POST /api/evals/sets/{name}/draft/estimate` | admin | Size and cost of drafting questions, before anything is spent. |
| `POST /api/evals/sets/{name}/draft` | admin | Start drafting up to 50 questions from chosen files in the background (count, difficulty, kinds, double-check, own instructions); drafts stay pending until approved. |
| `GET /api/evals/setups` | admin | Saved setups (named sets of overrides) and the history of defaults. |
| `POST /api/evals/setups` | admin | Save a setup. |
| `DELETE /api/evals/setups/{sid}` | admin | Delete a setup (not the current default). |
| `POST /api/evals/setups/{sid}/default` | admin | Preview or apply a setup's workspace-level settings as the new default; needs a winning comparison or a written reason; audited. |
| `POST /api/evals/default/rollback` | admin | Put back the settings that were in force before the last default change. |
| `GET /api/evals/audit` | admin | Who started, stopped, changed or deleted what on the Evals page. |
| `GET /api/evals/judges` | admin | Every judge used, with its agreement with human grades and whether it is validated. |
| `GET /api/evals/grading` | admin | A blind batch of answers (no verdict shown) for a person to grade. |
| `POST /api/evals/grading` | admin | Save one pass / fail / unsure grade. |
| `GET /api/evals/compare` | admin | Two runs side by side: accuracy with its likely range, time and token change, the questions whose result changed, a keep / reject / inconclusive verdict and warnings. |
| `POST /api/evals/{run_id}/judge` | admin | Judge (or re-judge) a stored run with the saved, answering or a named model. |
| `GET /api/evals/{run_id}/export` | admin | Download a run's answers as CSV or JSON. |
| `PATCH /api/evals/{run_id}` | admin | Rename a run, add a note or tags, archive or restore it. |
| `DELETE /api/evals/{run_id}` | admin | Delete a stored run. |
| `GET /api/evals/{run_id}` | admin | One run: its numbers, accuracy by kind of question, and every answer with the judge's checklist and reason. |
| `GET /api/stats` | signed in | Counts and usage (admins also get totals for everyone). |
| `GET /api/users` | admin | All people, with usage and what they hold. |
| `POST /api/users` | admin | Add a person. |
| `PATCH /api/users/{uid}` | admin | Turn access on or off, or change a role (not your own). |
| `POST /api/users/{uid}/password` | admin | Give someone a temporary password (typed or generated). |
| `DELETE /api/users/{uid}` | admin | Delete a person and everything of theirs. |
| `POST /api/requests/{rid}/approve` | admin | Approve a sign-up request. |
| `POST /api/requests/{rid}/reject` | admin | Reject a sign-up request. |
| `DELETE /api/requests/{rid}` | admin | Remove a request. |
