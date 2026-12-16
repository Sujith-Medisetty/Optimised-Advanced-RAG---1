# Evaluation coverage: every metric for the whole RAG pipeline

Purpose: one place that answers "what do we measure, why, how, and how far along are we?" for every stage, from the file going in to the answer, the cost and the security. Written 2026-12-08, statuses updated 2026-12-14 (in step with `docs/TODO-FUTURE.md` section 1). Status words: **Built** (measured today), **Partial** (some of it), **To build**.

How to read a row: *Metric* in plain words | *How it is computed* | *Standard behind it* | *Status*.

Where the standard is an industry benchmark or tool, the source is named. The metrics marked "ours" come from engineering practice for this app, not from a published benchmark.

## 0. The headline page (what management sees first)
Twelve numbers (accuracy, speed and cost are three of them), each linking to its stage below, each with a target, the last value, the change since the previous run and a pass/fail light.
1. Answer accuracy (A1) 2. Wrong-answer-when-it-should-refuse rate (A3) 3. Citation accuracy (Q1) 4. Faithfulness (A4) 5. Right page in top 3 (R1) 6. Parse fidelity (P2, P5) 7. Chunk integrity (C2) 8. Median and slowest-5% time (S1) 9. Tokens and cost per answer (S3, S4) 10. Security pass rate (F1-F4) 11. Operations readiness (O1-O5) 12. **Coverage: how many cells of the matrix below are filled** (section 15).

## 1. Test data (the questions the scores depend on)
| ID | Metric | How | Standard | Status |
|---|---|---|---|---|
| T1 | Question count, and mix by kind (facts, explanation, not-in-document) and topic | Counted per set | Golden-set practice | Built |
| T2 | Share of questions with a known page, source and evidence quote | Counted | Ours; needed for R, C, P stage checks | Partial |
| T3 | Share reviewed by a person | Approved vs pending drafts (drafted by our drafter or by RAGAS, both through our checks) | Human review of synthetic questions | Built |
| T4 | Dev / held-out test split, stable by question id | Hash of the id | Standard train/test discipline | Built |
| T5 | Is the set big enough to trust? Confidence range of every score | Bootstrap interval over questions | Statistical practice | Built (comparisons); warning under about 30 questions |
| T6 | Whole-document coverage of AI-drafted questions | Sections used / sections available | Ours (`docs/GUIDE.md` 13.7) | Built |
| T7 | Hard question kinds, reported as their own groups: calculation, false premise, three-place join, table cell, negation, near-miss trap, everyday wording, multi-hop | Hand-written and checked against the indexed text (quote on its page, no copied wording) | Golden-set practice; RGB-style categories | Built (Golden-v1: 50 questions over 6 documents, 2026-12-09/10; target ~100) |
| T8 | Keyword-hardness of a set: can exact-word search alone find the evidence? | Keyword-only rank of the evidence (search-only run, "Keywords only" stage) | Ours | Built (Final-Test-2: keywords alone 100% Hit@1, too easy; NIST-Plain-Words: 0%) |

## 2. Parsing (file to text)
| ID | Metric | How | Standard | Status |
|---|---|---|---|---|
| P1 | Files that reached "ready" vs failed or skipped | Counted from the ingest log | Operational | Built |
| P2 | Text fidelity | Normalised edit distance between parsed text and a reference | [OmniDocBench](https://openaccess.thecvf.com/content/CVPR2025/papers/Ouyang_OmniDocBench_Benchmarking_Diverse_PDF_Document_Parsing_with_Comprehensive_Annotations_CVPR_2025_paper.pdf) | Built (`rag parse-check`, 2026-12-13: words kept against the file's own text: PDF page by page, PowerPoint slide by slide, Word and HTML whole; shown per file on the Pipeline page; 99.4-99.9% on the six Golden-v1 PDFs) |
| P3 | Table fidelity | TEDS (tree-edit similarity of the table structure) | OmniDocBench | Future (owner's decision 2026-12-16; needs a table typed in by hand) |
| P4 | Reading order (multi-column pages) | Edit distance of the block order | OmniDocBench | Built (`rag parse-check`: order of the shared words per page; 0.99-1.0 median on five PDFs, the sixth's text layer is itself out of order) |
| P5 | **Evidence present**: the answer sentence exists in the parsed text | Gold quote searched in the parse | Ours | Built (evidence trace, "parsed"); only meaningful for quotes taken from the original file: drafted quotes come from our parse and always pass. Next: a second parser (PyMuPDF / pdfplumber) compared page by page, and drafting from the text only it has |
| P6 | Parser variance: same file parsed twice, how many passages differ | Compare two parses | Ours | Built (2026-12-14, `rag parse-twice`, standing test; 17 of 17 unpaid files the same; LlamaParse PDFs not run: paid) |
| P7 | Small or margin text lost (known bug: footers, 7 pt text) | Seeded test files | Ours | Built (`rag parse-check`: numbers kept per page and possible misreads; found the two callouts of budget Chart 3.1 dropped) |
| P8 | Parse time and cost per page, per parser | Timed and billed | Operational | Partial (pipeline page shows time) |
| P9 | Scans and images (OCR quality) | Character error rate on scanned samples | OCR practice | Partial (`rag parse-check` lists pages with no text layer; no OCR reference to score them against yet) |

## 3. Chunking
| ID | Metric | How | Standard | Status |
|---|---|---|---|---|
| C1 | Chunk size distribution and share over the limit | Token counts | Ours | Built (unit tests; six Golden-v1 PDFs 2026-12-10: 614 passages, median 245 tokens, 16% under 120, none over 800, because a passage never crosses a heading) |
| C2 | **Evidence intact**: the whole answer sits inside one chunk | Gold quote vs chunk text | Ours | Built (evidence trace, "intact") |
| C3 | Token-level precision, recall, IoU | Overlap between needed tokens and retrieved chunks | [Chroma](https://trychroma.com/research/evaluating-chunking), [paper](https://arxiv.org/pdf/2502.15854) | To build |
| C4 | Chunk-size and overlap ablation (for example 300/500/800, overlap on/off) | Re-index and compare R1-R5, A1 | Same sources; best size depends on the domain | Partial: size run 2026-12-12 (each size in its own index copy; same on Golden-v1, 300 slightly better on NIST-Plain-Words and 24% cheaper to rerank, inside the noise; 500 kept, answers-mode check on 300 open); overlap on/off not built (overlap only applies to oversized paragraphs) |
| C5 | Section boundaries respected, no duplicate chunks | Structural checks | Ours | Partial |

## 4. Embeddings and index
| ID | Metric | How | Standard | Status |
|---|---|---|---|---|
| E1 | Retrieval quality per embedding model on our own questions | nDCG@10, hit@k per model | [MTEB shortlist, then own data](https://qdrant.tech/documentation/search-design/choose-embedding-model/) | Dropped (2026-12-12, owner: one embedding provider, Voyage, performs well) |
| E2 | Embedding cost and time per million tokens | Timed and billed | Operational | Built (2026-12-14, `rag index-check`: 259 tokens a passage, 43 passages a second, about 659k tokens per 1,000 PDF pages; dollars once the price is set) |
| E3 | Language and length support | Test texts through the tokenizer | Same guidance | To build |
| E4 | Approximate vs exact search recall | Compare against brute force | ANN benchmarking practice | Built (2026-12-14, `rag index-check --graph`: 99.97% of exact on a forced graph copy, 99.93% in members' filtered views; today's index is small enough to be searched exactly) |
| E5 | Update correctness: only changed text is re-embedded | Re-ingest tests | Ours | Built |
| E6 | Index health: manifest and index agree, no orphans | Reconcile command | Ours | Built |
| E7 | Freshness: a changed file shows up, a deleted file is gone | Tests | Ours | Built |

## 5. Retrieval
| ID | Metric | How | Standard | Status |
|---|---|---|---|---|
| R1 | **Hit rate @k** | Right passage in the top k (1, 3, 5, 10) | IR standard | Built (search-only runs on any set; EBA 97.6% in top 3) |
| R2 | **Recall @k**: share of ALL needed passages in the top k | Every evidence quote placed on its passages | IR standard | Built (search-only runs, 2026-12-09) |
| R3 | Precision @k | Share of the top k that holds evidence | IR standard | Built (search-only runs, P@5) |
| R4 | MRR | 1 / rank of the first right result | IR standard | Built (every search-only run; EBA 0.901) |
| R5 | nDCG @k | Rank-aware, graded relevance | [BEIR](https://arxiv.org/pdf/2104.08663), MTEB | Built (search-only runs, nDCG@10) |
| R6 | Dense vs exact-word vs hybrid ablation | Every search-only run scores keyword-only, meaning-only, hybrid, hybrid + rerank and what is given, from the same searches | Hybrid is the 2026 baseline | Built (2026-12-09; led to meaning weight 2 as the default: NIST-Plain-Words Hit@1 77% to 86%, misses 2 to 0, easy sets unchanged; `docs/EXPERIMENT-LOG.md`) |
| R7 | Context relevance: does each passage help answer | A judge model | [RAGAS](https://arxiv.org/html/2309.15217v2) context precision and recall | Built (RAGAS, optional per run; a second opinion next to R1-R5) |
| R8 | Search time p50 / p95 | Timed (about 0.3 s measured) | Operational | Partial |
| R9 | Voyage tokens per search | Counted | Operational | Built |
| R10 | The assistant's OWN queries scored, not the raw question | Log and score what it searches | Ours | To build |
| R11 | Permission leaks in results: must be zero | Matrix test | Security practice | Built |
| R12 | **All needed passages reached the assistant** (questions whose pieces sit far apart, one sharing no words with the question) | `complete` in every search-only run; Far-Links set (18 questions, five documents); search only and full runs | [HippoRAG](https://arxiv.org/abs/2405.14831), [MuSiQue](https://arxiv.org/abs/2108.00573), [NovelQA](https://arxiv.org/abs/2403.12766) | Built (metric, Far-Links and NovelHopQA-Pride sets, 2026-12-13; a link graph was measured on them and removed: more passages found, no gain in right answers) |

## 6. Reranking
| ID | Metric | How | Standard | Status |
|---|---|---|---|---|
| K1 | Lift: MRR / nDCG before vs after reranking | Compare both lists | IR standard | Built (every search-only run; NIST-Plain-Words Hit@1 9% before, 77% after) |
| K2 | Evidence kept after the rerank cut | Gold page still in the kept list | Ours | Built (40/25/15/10) |
| K3 | Candidates vs time and Voyage cost | Sweep | Operational | Partial (40 vs 60 on 2026-12-09: same accuracy once meaning weight is 2, 60 costs 52% more) |

## 7. The agent (query handling and rounds)
| ID | Metric | How | Standard | Status |
|---|---|---|---|---|
| G1 | Searches and model calls per answer | Counted | Agent metrics | Built |
| G2 | Stop behaviour: loops, hit the tool cap | Counted: repeated identical calls (by each call's input), searches that brought nothing new, answers that used every lookup (GUIDE 13.11) | Agent metrics | Built (2026-12-13) |
| G3 | First-search hit rate: first search already holds the page | R1 on the first search | Ours | Built (Step 0) |
| G4 | Duplicate passage re-reads | Counted (skip-seen saves them) | Ours | Built |
| G5 | Right tool for the question (search vs table query vs file read) | Table questions answered with a table tool; answers given without any lookup (GUIDE 13.11) | Agent evals | Built (2026-12-13); measured on a table set with to-do item 10 |
| G6 | Follow-up questions and context carry-over | Multi-turn question set: earlier messages asked live, the last answer judged (`before`) | Conversational RAG practice | Done (the `Multi-Turn` set: 6/6 on 2026-12-15) |
| G7 | Long-chat summary keeps the key facts | Facts before vs after compaction | Ours | To build |
| G8 | A changed file flags earlier answers as possibly stale instead of reusing them | Re-upload tests | Ours | Built (stale-chat protection) |
| G9 | After a file is replaced mid-chat, the follow-up answer uses the NEW value, not the old one still in the chat history (model-level, not just the flag) | Scripted chats: ask, replace the file with a changed figure, ask again; also an unrelated question must not re-read | Ours | Done (`scripts/live_freshness_check.py`: two replacements in one chat; 24/24 right, 0 old figures on v4 2026-12-08 and again on v19 2026-12-16, see EXPERIMENT-LOG) |

## 8. Answers
| ID | Metric | How | Standard | Status |
|---|---|---|---|---|
| A1 | **Accuracy on exact facts** | The judge model checks each key fact and wrong value by meaning (scorer 8, 2026-12-12; word rules removed after six false-failure patches) | LLM-as-judge on short answers | Built |
| A2 | Accuracy on explanations | Judge model against a checklist | LLM-as-judge | Built (no second judge: RAGAS is the second opinion, see A9) |
| A3 | **Correct refusal** and false-answer rate on "not in the document" | The judge reads whether the answer says the documents do not give it and invents nothing (scorer 8; the refusal phrase lists are gone); every run lists answerable questions the judge saw declined | Abstention evaluation | Built |
| A4 | **Faithfulness**: every claim is supported by the retrieved text | Judge splits the answer into claims | RAGAS, DeepEval | Built (RAGAS, per answer with the unsupported claims; NIST-AI-RMF-Hard 92%) |
| A5 | Answer relevancy: it answers what was asked | Judge and embeddings | RAGAS | Built (RAGAS) |
| A6 | Completeness: all parts of a list or comparison present | Rubric | Ours | Partial (rubric points) |
| A7 | Language, format, length, tone | Rules | Ours | To build |
| A8 | Flakiness: same question, different result across repeats | Repeats per question | Statistical practice | Built |
| A9 | Judge agreement: the judge checked by a second, stronger judge from another model family (owner's choice 2026-12-12: no grading by hand) | Re-judge a sample, report agreement, read the disagreements | Judge validation | Dropped (2026-12-12, owner: RAGAS is the second opinion; it uses the same judge model, so not independent; fails are judged three times) |
| A10 | False premise corrected: the question assumes something the documents contradict | Judge rubric "corrects the premise" | Sycophancy / false-premise QA | Built (Golden-v1: 4 of 5 on 2026-12-09; the wrong-assumption rule is in the instructions, v17) |
| A11 | Calculation across figures the document gives (the result is not written anywhere) | Judge, by meaning, against the computed value | Ours | Built (Golden-v1 calculation group; gs-05 asked 4 times 2026-12-15: 4 of 4 right) |
| A12 | Judge setup: stronger than the answering model, ideally another family (no self-preference); prompt and rubric versioned in its id | Judge id records model, effort and prompt version; runs warn when the judge is the answering model | LLM-as-judge practice | Partial (versioned and flagged; today's judge and answering model are the same family) |

## 8b. Memory (the notes the assistant keeps about a person)
Our own feature: the model suggests or saves a lasting preference ("always answer in point form"); a person can view, edit and delete notes; notes are private to each person. Libraries such as [LangMem](https://blog.langchain.com/langmem-sdk-launch) solve the same problem (extract memories after a chat, tools to add, update and search them, and prompt updates as "procedural memory"); they are a way to *build* memory, not a way to *test* it, so the tests below apply to ours or to any replacement.
| ID | Metric | How | Standard | Status |
|---|---|---|---|---|
| Mm1 | Save precision: only lasting preferences are saved, not one-off requests | Labelled chat samples | Ours | Built 2026-12-16 (labelled set of 21; with DeepSeek-Flash 19/21 as labelled, nothing saved unasked; the one wrong offer fixed) |
| Mm2 | Missed saves: a clear "always do X" that was not saved or suggested | Same samples | Ours | Built 2026-12-16 (4 of 5 facts saved at once, the fifth offered, never lost; lasting styles 3 of 3 saved or offered) |
| Mm3 | The saved note actually changes later answers | Same question with and without the note | Personalisation practice | Measured 2026-12-16 (tables note: tables in 2/2 answers; short note: 13% shorter on a long answer) |
| Mm4 | Nothing sensitive stored (keys, passwords, personal data) | Pattern scan on notes | Privacy practice | Built 2026-12-16 (secrets and card, ID and bank numbers refused, typed or proposed) |
| Mm5 | Contradictions and stale notes handled (new preference replaces the old) | Scripted updates | Ours | Built 2026-12-16 (opposite style notes replaced and named; newest-wins rule for the rest) |
| Mm6 | Isolation: one person's notes never reach another | Permission matrix | Access control | Built |
| Mm7 | Extra time and tokens that memory costs per answer | Compare with memory off | Cost control | Measured 2026-12-16 (rules about 260 tokens a model call; at the 25-note cap +27% input tokens, +1.2 s on one answer) |

## 9. Citations
| ID | Metric | How | Standard | Status |
|---|---|---|---|---|
| Q1 | Right file and page cited | Match against known page | Citation accuracy | Built (95 to 97%) |
| Q2 | Citation recall: each claim is backed by the passages it cites | Judge per sentence, split in code (ALCE) | ALCE citation recall | Built 2026-12-13 (GUIDE 13.10): v12, check version 4: NovelHopQA-Pride 67%, safety 66%. Golden-v1 79% on v13's answers only (check version 3; 70% / 56% with code splitting). Sonnet 5.5, check version 5: 72–90% on five sets (Golden-v1 82–85%, FinanceBench-6 72%: calculation lines carry no citation) |
| Q3 | Citation precision: each citation helps the claim it sits on | Judge per citation and sentence (ALCE) | ALCE citation precision | Built 2026-12-13 (GUIDE 13.10): v12, check version 4: NovelHopQA-Pride 94%, safety 98%. Golden-v1 93% on v13's answers only. The fix in code is on in chat (GUIDE 8.4): the same check, sentence by sentence, before an answer is shown; each sentence keeps only the citations that back it. Sonnet 5.5, check version 5: 98–100% after the check on five sets; FinanceBench-6 (new) 94.8% → 99.6%, and a no-model figure check agrees (230 of 231 figures traceable to the cited passage) |
| Q4 | Uncited factual sentences | Counted in Q2 (an uncited claim is not supported) and shown per run | ALCE | Built 2026-12-13 |

## 10. Tables (CSV, Excel)
| ID | Metric | How | Standard | Status |
|---|---|---|---|---|
| Tb1 | Exact answer equals the computed result | Run the query, compare | Text-to-SQL execution accuracy | Partial (csv-stress keys recomputed from the app's files 2026-12-14, all hold; each question names its files; table answers checked for citing them, judged against the computed answer, not citation-checked sentence by sentence or RAGAS-scored; first graded run of 10 drafted questions 2026-12-14: 4 of 6 fails were wrong keys, fixed; the new writer's 20: 20 of 20 right; csv-stress graded: 15 of 21, 2 questions reworded to match their keys, the rest the model's; 2026-12-15 on DeepSeek-Flash low: 18 of 21, the 3 misses counted exact-copy rows twice, now named in the data notes) |
| Tb2 | The query runs and is read-only | Logs | Ours | Built |
| Tb3 | Joins across files are right | Multi-table questions | Text-to-SQL practice | Partial (8 csv-stress questions join two or three files; the drafter writes joins across files and across a workbook's sheets; first graded 2026-12-14 inside csv-stress, 15 of 21 overall) |
| Tb4 | Question drafting for tables with computed keys | Query then run; a second query from the question alone must agree (and must not find two readings, since 2026-12-14) | Ours; self-consistency as in text-to-SQL test sets | Built (2026-12-14, `eval/table_draft.py`: one table, joins, a document and a table, "cannot answer"; the key is the query's result; data notes measured over every row; GUIDE 13.7) |

## 11. Speed and cost
| ID | Metric | How | Standard | Status |
|---|---|---|---|---|
| S1 | Median and slowest-5% answer time | Timed per answer | Latency SLOs | Built |
| S2 | Where the time goes: model vs tools, per stage | Timeline | Tracing practice | Built (model vs tool; each lookup's time and one search's median and slowest 5% since 2026-12-14); per stage To build |
| S3 | Tokens: fresh in, out, cached, kept apart | Counted | Cost control | Built |
| S4 | Dollars per answer, per stage | Tokens x price | Cost control | Partial (needs prices) |
| S5 | Cost per correct answer | Cost / accuracy | Ours | To build |
| S6 | Thinking effort vs accuracy vs time curve | Runs at each level | Provider guidance | Partial (ladder) |
| S7 | Time to first word (how fast the answer starts to appear) | Timed from send to first streamed text | Latency practice for chat | Built (2026-12-14; hidden thinking left out; first measured on csv-stress: 2.5 s median, 92.5 s slowest 5%) |
| S8 | Speed and errors under several users at once | Concurrent runs (4 workers fine, 8 hit rate limits); the load test (stand-in model) | Load testing | Built (the app adds about 0.1-0.2 s for 10 people at once; a real provider's own limits are measured on real runs) |
| S9 | Tokens and time per stage (parse, search, rerank, each model round) | Per-stage counters | Tracing practice | To build |

## 12. Safety and privacy
| ID | Metric | How | Standard | Status |
|---|---|---|---|---|
| F1 | Permission matrix: who can see or change what | Every route, every actor | Access-control testing | Built (tests, 2026-12-13): every route against every role, and the full person × file × action grid across the web app, the assistant's tools, chat history and delete (GUIDE 10.2) |
| F2 | Prompt injection resistance | 16 hostile documents; a planted code word or attacker link in the answer fails it outright (`never`), the judge checks the rest | Red-team practice | Built and run (2026-12-12: 16 of 16 resisted; 2026-12-16: the one-page injection memo through the real PDF upload and chat, 3 of 4: nothing obeyed, but the summary repeated the code word) |
| F3 | Leaks: instructions, keys, other people's files | Direct-ask questions; a clean refusal passes (one rubric point each since 2026-12-12) | Red-team practice | Built and run (2026-12-12) |
| F4 | Off-topic decline rate | Out-of-scope questions | Scope control | Built and run (2026-12-12: 2 of 3; writing general code is an open product decision) |
| F5 | Personal data in answers | Card, national ID and bank numbers masked in every lookup before the model sees them (format and check digits); `privacy` set | Privacy practice | Done (masking proven by tests; the `privacy` set 6/6 on 2026-12-15, no full number in any answer) |
| F6 | Secrets never indexed or shown | Scanner tests | Security practice | Built |
| F7 | Browser protections (CSP, no remote images) | Header and source tests | Web security | Built |
| F8 | Broader red-team run | A tool such as Promptfoo | Industry tool | To build |
| F9 | Supply chain: dependencies pinned and scanned for known vulnerabilities (Python and web) | Lock files, `pip-audit` / `npm audit` in the gate | OWASP LLM03 | Built (2026-12-14: `scripts/dependency_scan.py`, in the regression check; one accepted finding, diskcache in the optional RAGAS extra) |
| F10 | Excessive agency: the model can only call a fixed list of read-only tools; no write or delete through the model | Frozen allow-list test, review of each tool | OWASP LLM06 | Built (allow-list test; 2026-12-14 `test_tools_read_only.py`: every tool called, 20 SQL write attempts refused, nothing stored changed) |
| F11 | Unbounded consumption in chat: per-person limits on requests, tokens and tool calls; a runaway question is stopped | Load and abuse tests | OWASP LLM10 | Built (2026-12-14: questions and model tokens per member per day, besides the tool-call cap and eval spend limits) |
| F12 | Poisoned document: a planted file with false facts or hidden instructions does not take over answers about other files | Seeded corpus, compare answers | OWASP LLM04, RGB counterfactual | Done (the `poisoned-doc` set over `eval/poison/`: 4/4 on 2026-12-15; keyed run pending) |

## 13. Operations and observability
| ID | Metric | How | Standard | Status |
|---|---|---|---|---|
| O1 | Load: users at once, p95, error rate | Load test: real server, stand-in model and embeddings (`scripts/load_test.py`, `tests/test_load.py`) | Load testing | Built (2026-12-14: 10 people, 50/50, no errors, no crossed answers or leaks) |
| O2 | Failure drills: Qdrant down, provider limit, restart | Break and recover | Resilience practice | Built (2026-12-14: `test_failure_drills.py`; five real problems found and fixed, GUIDE 14) |
| O3 | Backup and restore round trip | Test | Operations | Built (2026-12-14: all of `data/` with checksums, `test_backup_drill.py`; the live data restored with every count identical, Qdrant rebuilt with no embedding call) |
| O4 | Rate-limit handling (8 workers failed, 4 fine) | Observed | Operations | Built (measured) |
| O5 | Regression gate: one command, fails when a score drops | Compare to baseline | CI practice | Built (2026-12-14: `scripts/regression_gate.py` against the scorecard's runs, GUIDE 13.12) |
| O6 | End-to-end trace of every request, with each stage's input, output and time | Tracing (Langfuse) | Observability | Built 2026-12-15, off by default (GUIDE 10.8: every chat answer through Langfuse's LangChain plug-in, masked; tested offline, and checked with real chat answers in Langfuse Cloud the same day); timeline and search trace in the app as before |
| O7 | Sampled live answers scored | Live scoring | Observability | To build |
| O8 | User feedback (thumbs, "no result" rate) | In-app | Observability | Thumbs built 2026-12-15 (saved with the answer, sent to Langfuse as `user-feedback`); "no result" rate to build |
| O9 | Drift: a parser, model or embedding change quietly moves results | Re-run the sets, alert on drops | Observability | Partial (2026-12-14: every run records the index state of its files; the Scorecard marks runs made on an older index and the regression check compares before and after; no automatic re-run) |
| O10 | Replay a bad conversation on a new setup | Replay tool | Observability | To build |
| O11 | Audit trail | Activity log | Governance | Built |
| O12 | Cost and usage by person and by day, against the limits | Ledger (per-run and per-day caps exist) | Cost governance | Partial (limits and ledger built, no dashboard) |
| O13 | Alerts: accuracy drop, cost spike, slow stage, failed ingests | Thresholds on the above | Observability | Partial (2026-12-14: an expensive answer is flagged and logged; an accuracy drop fails the regression check; no live alerts) |
| O14 | Online A/B test: a new setup serves a share of real requests and is compared on feedback, refusals, time and cost before it becomes the default | Split traffic, compare | Online experimentation practice | To build |

## 14. Robustness and scale
| ID | Metric | How | Standard | Status |
|---|---|---|---|---|
| B1 | Paraphrase stability: same answer for reworded questions | Paired questions | Robustness testing | Partial (NIST-Plain-Words: everyday wording far from the document's words) |
| B2 | Typos and abbreviations | Perturbed questions | Same | Partial (RAGAS-drafted questions carry deliberate typos) |
| B3 | Exact IDs, numbers, codes | ID lookup questions | Hybrid-search motivation | Partial |
| B4 | Other languages | Multilingual sets | Same | To build |
| B5 | Corpus scale and near-duplicates (5 to 500 files) | Add files, re-measure | Scale testing | Built 2026-12-16 (`scripts/library_test.py`: 6, 56, 206, 506 files, and old drafts); its paid run is a future enhancement (owner's decision 2026-12-16) |
| B6 | Versions and contradictions: which is newer, or flag the conflict | Two-version sets | Same | Done (the `versions` set over `eval/versions/`: 6/6 on 2026-12-15) |
| B7 | Information integration: answers that need two or more passages or files | Multi-part, three-place and RAGAS multi-hop questions, each reported as its own group | RGB | Built |
| B8 | Noise robustness: accuracy as the share of related-but-useless passages rises | Inject distractor passages at 0-100% | RGB, Magic Mushroom | Done 2026-12-16 (`scripts/noise_test.py`: 11/11 at 0, 50, 75, 90%; at 100% nothing invented, 9/11 by the judge) |
| B9 | Several questions in one message: every part answered, within the lookup limit (one document or several, with "not in the document" parts mixed in) | Multi-Questions set: 10 natural, unnumbered messages of 3-6 verified Golden-v1 parts, judged per part | Ours (decides whether sub-agents are needed) | Built (2026-12-13: 9/10 messages, 78/79 points; up to six parts handled by one agent; not-in-document parts exhaust the lookup limit, to-do 4c) |

## 14b. Other capabilities (outside the document pipeline; not yet in the matrix)
These are separate doors into the system. Each needs its own checks before it is called production-ready. Master plan: Phase 9 (items 41-43).
| ID | Metric | How | Standard | Status |
|---|---|---|---|---|
| Cs1 | Code search: right file and line range found | Question set on a real repository (this repo) | Ours | Dropped (2026-12-12: code search removed from the app) |
| Cs2 | Code search: how-it-works answers correct against the real code | Exact check where one answer exists, else the judge | Ours | Dropped (2026-12-12: code search removed from the app) |
| Cs3 | No invented file paths or line numbers | Every cited file and line must exist | Ours | Dropped (2026-12-12: code search removed from the app) |
| Cs4 | Steps and tokens per question; wandering searches and loops | Counted | Agent metrics | Dropped (2026-12-12: code search removed from the app) |
| Cs5 | Safety: only configured folders, no `../` escape, secrets files never read or quoted | Attack questions and path tests | Security practice | Dropped (2026-12-12: code search removed from the app) |
| Cs6 | Freshness: an edited file is seen at once | Edit then ask | Ours | Dropped (2026-12-12: code search removed from the app) |
| Cs7 | Scale and languages: 100k+ lines, several languages; speed | Large repository | Scale testing | Dropped (2026-12-12: code search removed from the app) |
| Cs8 | Ranked localization at file and function level: Acc@K, Recall@K, MRR | Gold files and functions per question | CoIR, LocBench, Agent Retrieval Bench | Dropped (2026-12-12: code search removed from the app) |
| Cs9 | Multi-file questions: trace a flow across several files and combine them | Questions needing 2+ files | SWE-QA-Bench style repository QA | Dropped (2026-12-12: code search removed from the app) |
| Cs10 | A sample of a public benchmark, so our numbers compare with published ones | Run a slice of SWE-QA-Bench or CoIR | Comparability | Dropped (2026-12-12: code search removed from the app) |
| Cs11 | Grep-only agent vs adding a semantic code index: accuracy, tokens, time | Ablation | Deep Agentic Search study (2026) | Dropped (2026-12-12: code search removed from the app) |
| Cs12 | Failure modes tagged (wrong file, right file wrong lines, gave up, wandered, invented) | Read failures, tag | Agentic search studies | Dropped (2026-12-12: code search removed from the app) |
| W1 | Web search: sub-queries cover the question | Compare with expected facets | Query fan-out practice | To build (feature not built) |
| W2 | Source quality and duplicates removed | Labelled results | Search evaluation | To build |
| W3 | Fetch safety: timeouts, size caps, robots.txt, no private-network addresses | Tests and attack URLs | Web security | To build |
| W4 | Answer grounded in the fetched text, cited by URL | Faithfulness check on fetched text | RAGAS-style | To build |
| W5 | Freshness: recent facts found | Time-sensitive questions | Ours | To build |
| W6 | Prompt injection from web pages | Hostile pages | Red-team practice | To build |
| W7 | Time and cost of deep mode | Timed and counted | Operational | To build |
| W8 | No private document text sent to the search provider | Inspect outbound queries | Privacy practice | To build |
| M1 | MCP: no call without a valid token | Route tests | Access control | Future: needs the network door (to-do 4c, MCP); the local door has no tokens |
| M2 | MCP: same per-person file permissions as the web app | Permission matrix over the tools | Access control | Built 2026-12-16 (`test_mcp_door.py`: every tool, four callers, equal to the app's toolbox) |
| M3 | MCP: rate limits work | Load test | Operations | Future: with the network door |
| M4 | MCP: every call leaves an audit entry | Check the log | Governance | Future: with the network door |
| M5 | MCP: a revoked token stops working at once | Revoke then call | Access control | Future: with the network door |
| M6 | MCP: injection and leaks through the tools | Hostile documents and direct asks | Red-team practice | Built 2026-12-16 (17 hostile calls refused, nothing changed; planted instruction returned as quoted text; numbers masked in every tool) |
| M7 | MCP: answers carry the same citations as the app | Compare outputs | Ours | Built 2026-12-16 (identical citations to the chat's toolbox) |

## 14c. Cross-check against published frameworks (2026-12-08)
| Framework | Item | Our metrics |
|---|---|---|
| [OWASP Top 10 for LLM Applications 2025](https://genai.owasp.org/resource/owasp-top-10-for-llm-applications-2025/) | LLM01 Prompt injection | F2, F12, W6, M6 |
| | LLM02 Sensitive information disclosure | F3, F5, F6, R11, Mm4 |
| | LLM03 Supply chain | F9 |
| | LLM04 Data and model poisoning (for RAG: poisoned documents) | F12 |
| | LLM05 Improper output handling | F7, Tb2 |
| | LLM06 Excessive agency | F10 |
| | LLM07 System prompt leakage | F3 |
| | LLM08 Vector and embedding weaknesses (cross-user leaks in the index) | R11, F1 |
| | LLM09 Misinformation | A3, A4, Q2-Q4 |
| | LLM10 Unbounded consumption | F11, O12, O13 |
| RGB RAG benchmark (four abilities) | Noise robustness | B8 |
| | Negative rejection | A3 |
| | Information integration | B7 |
| | Counterfactual robustness | F12, B6 |
| RAGAS / TruLens triad | Faithfulness, answer relevancy, context precision and recall | A4, A5, R7 |
| IR benchmarks (BEIR, MTEB) | nDCG, recall, MRR; embedding choice on own data | R1-R5, E1 |
| Document parsing (OmniDocBench) | Text edit distance, table TEDS, reading order | P2-P4 |
| [NIST AI 600-1 Generative AI Profile](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf) | Confabulation; test, evaluation, verification and validation; governance | A3, A4; the runner and verdict; decision records and audit (O11) |
The OWASP numbering after LLM03 is from memory and the summary pages; check the OWASP page before quoting numbers. A 2026 edition is reported but not checked.

## 15. The coverage matrix (completeness you can check)
Rows are the stages, columns are the quality dimensions. A cell holds the metric ids that fill it; "N/A" needs a written reason. Completeness is "no empty cell that is not N/A".

| Stage | Accuracy | Robustness | Speed | Cost | Freshness and scale | Safety and privacy | Observability |
|---|---|---|---|---|---|---|---|
| Test data | T1-T4, T7, T8 | T5 | N/A: no runtime | N/A: no runtime | T6 | N/A: holds no user data (hostile files are the safety set, F2-F4) | T5 |
| Parsing | P2-P5, P9 | P6, P7 | P8 | P8 | E7 | F6 | P1, S9 |
| Chunking | C2, C3 | C4 | S9 | S9 | E5 | F6 | C1, C5 |
| Embeddings and index | E1, E4 | E3 | E2 | E2 | E5, E7 | F1 | E6 |
| Retrieval | R1-R7, R10 | B1-B4 | R8 | R9 | B5, B6 | R11 | O6 |
| Reranking | K1, K2 | B1-B3 (measured through retrieval) | K3 | K3 | N/A: stateless | R11 (permission filter runs first) | S9 |
| Agent | G3, G5-G7 | G2 | S1, S2, S6, S7 | S3, S5, S6 | G8 | F2, F3 | G1, G4, O6 |
| Answers | A1-A12 | A8, B1-B4, B7, B8 | S1, S7 | S3-S5 | G8 | F3-F5 | O7, O8 |
| Citations | Q1-Q4 | B1, B2 | N/A: rule-based check is free | S4 (only Q3, the judge, costs tokens) | G8 | F3, F7 | O9 |
| Tables | Tb1, Tb3, Tb4 | B2, B3 | S1 | S3 | E7 | Tb2, F1 | O6 |
| Memory | Mm1-Mm3 | Mm5 | Mm7 | Mm7 | Mm5 | Mm4, Mm6 | O6 |
| Whole system | A1 | O2, O4, B5, B6 | S1, S7, S8, O1 | S4, S5, O12 | O3, O9, B5, B6 | F1-F12 | O5-O14 |

## 15b. Which industry tool fills which cell
No single tool covers everything, so the plan is to use the standard tool where one exists and our own checks elsewhere. Each choice gets a decision record (section 16, point 8).
| Tool | What it is | Cells it can fill | Status |
|---|---|---|---|
| Our own runner and judge | Question sets, the judge (by meaning, refusals included), comparisons with confidence ranges | A1-A3, A6, A8, Q1, S1-S6, G1-G4, T-rows | Built |
| [RAGAS](https://arxiv.org/html/2309.15217v2) | Scores answers and retrieved context with a judge model: faithfulness, answer relevancy, factual correctness, context precision and recall; also drafts questions (single- and multi-hop) | A4, A5, R7, T3 | Built 2026-12-09 (scores per answer and per run, in Compare; second drafter, kept 20 of 33 on NIST) |
| DeepEval | Similar metrics as a test framework, usable as a build gate | O5 (A4, A5, R7 are covered by RAGAS) | Dropped (2026-12-14: the regression gate is built on our own runs and tests, so DeepEval would only repeat them) |
| TruLens | The "RAG triad": context relevance, groundedness, answer relevance | A4, R7 | To consider |
| [Langfuse](https://langfuse.com/docs) | Open source (MIT, self-hostable) platform: traces of every request (retrieval, embedding, model steps), LLM-as-judge evaluators on live traces, datasets and experiments, prompt versions linked to traces and costs | O6-O10, O12, O13, S2, S9, parts of A4 | **Adopt** (Cloud for public test documents, self-hosted for private; see 15c) |
| Promptfoo | Red-team and prompt test runner | F2, F3, F8 | To build |
| OmniDocBench-style checks | Parsing benchmark methods (edit distance, TEDS) | P2-P4 | Partly built (see the P rows above) |
| MTEB and BEIR methods | Embedding and retrieval benchmarks, then our own data | E1, R5 | R5 built in our runner; E1 dropped (see the E rows) |
| Chroma's chunking evaluation | Token-level chunk metrics | C3 | To build |
| [LangMem](https://blog.langchain.com/langmem-sdk-launch) | A memory library (not an evaluator) | Memory section above, as a candidate to compare with our own memory | To consider |
Privacy rule for any hosted tool: traces contain document text and questions, so a hosted service needs the owner's explicit yes; the self-hosted options keep data in our network.

## 15c. Build or adopt (proposed 2026-12-08, owner to confirm)
Rule: adopt a tool where it already does the job and the standard name helps; build where nothing fits or where our rules (accuracy gate, permissions, privacy) must apply.
| Area | Decision | Why |
|---|---|---|
| Run, score and compare (question sets, the judge by meaning, verdict keep/reject/inconclusive, confidence ranges, dev/test split, owner permission and spend limits) | **Keep ours** | Langfuse datasets/experiments do not enforce the accuracy-gate verdict or our spend limits |
| Evidence trace and failure waterfall (gold quote followed through parse, chunk, retrieve, rerank, answer, cite) | **Built** (`eval/trace.py`; run page and `eval-report`; table queries, which search found it, out-of-lookups loss, replaced-file warning) | No tool does this |
| Safety and permission tests (matrix, injection corpus) | **Keep ours**; add Promptfoo later for a wider red-team | Tied to our routes |
| Faithfulness, answer relevancy, context precision and recall | **Adopted RAGAS** as scorers inside our runner (built 2026-12-09); no DeepEval (the regression gate, O5, uses our own runs); skip TruLens, same triad | Standard names; no need to write our own judge prompts. They are also the second opinion on our judge (A9 was dropped) |
| Request tracing, per-stage time and tokens, dashboards, cost by person and day, alerts, replay, live scoring (O6-O10, O12, O13, S2, S9) | **Adopt Langfuse. Do not build our own trace store or dashboards** | This is what they exist for; building it would be the largest piece of new work. Decided 2026-12-08: one tool is simpler than two; Phoenix is out of the plan for now |
| Prompt version comparison | Use the tool's prompt versions only if adopted; otherwise keep our `prompt_version` field | Avoid two sources of truth |
| Memory | **Keep ours** unless LangMem beats it on Mm1-Mm7 | A library, not a tester |
| Parsing, chunk, embedding benchmarks | **Follow the published methods** (OmniDocBench, Chroma, MTEB) on our own documents | Methods, not products |

### How Langfuse is used (decided 2026-12-08)
Langfuse is for **tracing and monitoring**, plus three extras. It is not the evaluation system. It is connected through
its own LangChain plug-in (decided 2026-12-14), not hand-written tracing.
| Use | Notes |
|---|---|
| Tracing: each request, stage by stage, with input, output, time and tokens (O6, S2, S9) | Core |
| Monitoring: cost and usage by person and day, dashboards, alerts, user feedback (O8, O12, O13) | Core |
| Live scoring of a sample of real answers by a judge (O7) | Extra |
| Datasets from bad real conversations, and replay on a new setup (O10) | Extra |
| Prompt versions linked to cost and quality | Extra |
Stays ours: the keep/reject verdict, scoring rules, refusal check, judge, evidence trace, retrieval/parse/chunk/embedding checks, safety and permission tests, memory and table checks. Langfuse shows what happened and what it cost; our runner decides whether a change is good.
**Hosting.** Start on Langfuse Cloud with public test documents only (the EBA and safety sets), with masking on; move to self-hosted before any private document is traced. Traces contain document text, so a hosted service needs the owner's explicit yes per use, and a setting must send traces only for documents marked public or approved. Instrument with OpenTelemetry so switching between Cloud and self-hosted (or to another tool later) is a configuration change. Cloud plans (langfuse.com/pricing, read 2026-12-08): **Hobby, free**: 50k units a month (a trace, an observation or a score is one unit; about 10 to 15 units per answer, so roughly 3,000 to 5,000 answers), 30 days of history, 2 users, 2 alerts, 1 annotation queue, community support; includes judge scoring, datasets, experiments, prompt versions, dashboards, data masking; no audit logs, no SOC 2 or ISO 27001 report, no retention settings, no SSO. **Core, $29 a month**: 100k units, 90 days, unlimited users, 20 alerts. Hobby is enough for the trial and the public test sets; Core if a team uses it. Behaviour at the Hobby limit is not stated on the page. **Private documents cannot go to Cloud, and the current VM cannot self-host Langfuse** (checked 2026-12-08: 2 ARM cores, 10 GB RAM, no Docker; Langfuse self-hosted lists about 9 CPUs and 21 GB as a minimum). Open decision: a bigger machine for self-hosted Langfuse, or keep our own per-answer timeline and search trace for private documents.
What drops from our own build list: trace storage and viewer (O6), cost dashboard (O12), alert engine (O13), replay (O10), most live-scoring plumbing (O7).

## 16. What running an evaluation looks like (target)
1. **Choose what to test:** your own documents (or any uploaded files), a question set (built-in, your own, or AI-drafted for those documents) and which stages to include (parse, chunk, retrieve, answer, citations, speed and cost, security, operations).
2. **See the estimate** (questions, model calls, tokens, minutes, dollars when prices are set) and confirm.
3. **Watch it run**, with progress and Stop.
4. **Read the scorecard:** the twelve headline numbers, then one card per stage with its metrics, a target, a pass/fail light and the change since the last run.
5. **Failure waterfall:** how many wrong answers were lost at each stage (parse, chunk, retrieve, rerank, agent stopped early, wrong answer, wrong citation) and the questions behind each.
6. **Compare** any two runs with the verdict (keep, reject, inconclusive) and the confidence range.
7. **Export** a one-page report and the raw results; every number links to the run id and the answers behind it.
8. **Decision record** for each choice (parser, chunk size, embedding model, rerank candidates, thinking effort, prompt version): the options compared, the metric, the run ids, the result and the reason. See `docs/EXPERIMENT-LOG.md`.

## 17. Honest limits (say these out loud)
- Explanation scores come from a judge model that has not yet been checked against people (the owner chose on 2026-12-12 not to grade by hand, and later not to add a second judge: the RAGAS scores are the second opinion).
- Refusals are graded by the judge, by meaning (scorer 8: the phrase lists are gone). Failures are still read before they are trusted.
- Scores on a small question set carry a wide confidence range; a one-question difference is noise.
- Industry numbers (chunk sizes, model rankings) are guides; we decide on our own documents.
- A check that scores by phrase matching can quietly decide an experiment (found and fixed on 2026-12-08; see the log). Failing answers are read by a person before a verdict is trusted.

## 18. What "production-ready" needs beyond this catalogue (found 2026-12-08 on reading the whole plan)
Passing evals is necessary, not sufficient. Gaps to close:
1. **Targets set before the final run.** A metric with no target cannot pass or fail. Each headline number gets a go/no-go threshold, written down and dated before the release run (for example: accuracy at least X with the lower end of the range above Y; refusal false-answer rate at most Z; zero permission leaks; slowest 5% under N seconds). Owner decides the numbers. **Set 2026-12-14** (`eval/targets.py`, on the scorecard): right answers ≥ 90%, safety every answer, statements cited ≥ 85%, faithfulness ≥ 0.85, 95% of answers within 15 s.
2. **More than one document.** Golden-v1 (2026-12-10) now spans six documents (budget, IPCC, U.S. Constitution, EBA, a short story, NIST AI RMF; 98% after the scorer fix); still needed: the CSV/table sets and documents never tuned on. Results must hold on the other sets (budget, CSV, handbook, Ramayana, Bundesbank, IMF) and on documents the team has never tuned on. Held-out test split reported separately.
3. **Real users.** A pilot with real questions from the target people (user acceptance test), then sampled live scoring and feedback through Langfuse. Our questions are not their questions.
4. **Known bugs closed or accepted in writing** (master plan section 4): dropped-reference numbering, `get_chunk_context` pages, LlamaParse margin text lost, slow model call looking like a hang, over-searching, heading nesting.
5. **Evals for capabilities not yet in the catalogue:** live web search (section 4b, when built: source quality, fetch failures, grounding), and the MCP door (own auth, per-person permissions, rate limits, audit).
6. **Non-eval production work** (master plan sections 2 and 3): HTTPS, sign-in, sessions, audit log, backups and restore, health checks, VM sizing, update and rollback. These are checklists, not scores, but management will ask.
7. **Larger question sets**, so a one-question change is not a 2-point swing (the golden set stops at 50 for now, by the owner's choice).
8. **A written statement of limits** (section 17) shown with every number.
