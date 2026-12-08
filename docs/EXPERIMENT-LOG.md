# Experiment log: what was tried, the evidence, and the decision

The rule for every entry: **accuracy is the gate**. A change is only a candidate if accuracy held; then fewer tokens, then speed. Each entry says what was measured, with run ids you can open in the Evals page (Results tab) or with `rag eval-report RUN`.

Setup for the 2026-12-08 series: MiniMax-M3.1-Flash, thinking effort **medium** for the answering agent and the judge (the model that answers also judges, at the same effort), question set `eba-rts-2026-08` dev split (36 questions: 20 exact facts, 11 explanations, 5 not-in-document), 2 repeats, 4 workers. Explanations are scored by the judge, which is **not yet validated** against a person (needs 25 graded answers): treat explanation scores as provisional; exact-fact and not-in-document scores are by rule.

## Earlier evidence (2026-12-07, prompt v4, 49 questions x 3, 4 workers)
| Run | Change | Accuracy | Median s | Fresh in + out | Decision |
|---|---|---|---|---|---|
| `20261207-103139-7919` baseline | none | 93.2% | 19.5 | 21,030 | reference |
| `20261207-101731-d405` baseline-v4-w4 | same settings (noise check) | 90.9% | 18.6 | 21,400 | run-to-run noise is about 2 to 3 points |
| `20261207-104700-09dc` skip-seen | do not resend passages already read | 95.2% | 19.0 | 14,090 | kept as a candidate: about 33% fewer tokens, accuracy held |
| `20261207-110650-790c` skip-seen-v2 | the same again | 94.6% | 17.5 | 14,200 | confirms the token saving |
| `20261207-101634-1b54` baseline-v4-w8 | 8 workers | 46.7% | n/a | n/a | rejected: provider rate limits; at most 4 workers |
| `20261207-182823-3ab9` | thinking effort low (20 answers, 1 repeat) | 95% | 6.3 | 15,900 (output 430) | promising only: small sample, different questions |

## Step 0: is retrieval the problem? (2026-12-08, Voyage only, no answering model)
`scripts/measure_retrieval.py eval/sets/eba.json`: the raw question is the query; counts whether a cited page holds the answer. 42 questions with a known page.
| Rerank candidates | hit@1 | hit@3 | hit@5 | MRR | median search |
|---|---|---|---|---|---|
| 40 (today's default) | 83.3% | 97.6% | 97.6% | 0.901 | 319 ms |
| **25** | 83.3% | 97.6% | 97.6% | 0.901 | 298 ms |
| 15 | 81.0% | 92.9% | 95.2% | 0.870 | 289 ms |
| 10 | 81.0% | 95.2% | 95.2% | 0.877 | 272 ms |

What this proves, and what it means:
1. **Retrieval is not the weak point on this document.** With no rewriting at all, the right page is in the top 3 for 97.6% of questions. So techniques that improve retrieval (contextual retrieval, ColBERT, SPLADE, query rewriting) are **not** where the gain is; they would cost indexing or latency for a problem we do not have here.
2. **The agent searches about 5 times per answer although the first search almost always already holds the page.** The waste is round trips, not recall. This is the evidence for "the system does the first search" and a firm stop rule.
3. **Reranking 25 instead of 40 changes nothing measurable** (identical hit rates) and saves 37% of Voyage rerank tokens. 15 or 10 loses 2 to 5 points of hit@3: rejected.
4. Search itself takes about 0.3 s. A 19 s answer is therefore almost all model time, which is why the thinking effort and the number of model calls are the levers.
5. **Caveat found on the budget set:** hit@12 is only 20%, but every miss returns page 67 when the expected page is 65 or 66 (a summary table near page 66). Likely a table split across pages or a page-numbering difference in the question file. It is **not** counted as a retrieval failure until checked.

## Step 1: ladder (dev split, 72 answers per run, medium effort for agent and judge)
| Step | Run id | Change on top of the previous step | Accuracy | Median s | Slowest 5% | Model calls | Searches | Fresh in / out / cached per answer | Verdict vs A |
|---|---|---|---|---|---|---|---|---|---|
| **A** | `20261208-064804-3864` | baseline: prompt v4, rerank 40, medium thinking effort | **93.1%** | **8.1** | 39.4 | 3.4 | 3.2 | 12,231 / 668 / 25,607 | reference |

**What A already shows.** The same system that took a median of 19.5 s on 2026-12-07 (thinking effort at the provider's default, which is the maximum) takes **8.1 s at medium**, with 3.4 model calls instead of about 5 and 668 output tokens instead of about 1,740, at the same accuracy (93.1% vs 93.2%). The two runs used different question samples (dev split only, vs all 49), so this is strong but not yet a controlled comparison; step E (low) and the full-set release-candidate run will settle it.
Misses in A: `eba-E2` (the Refit regulation number, both repeats), `eba-F5` (should say the document does not say), `eba-E4` (one repeat; also the one question retrieval misses in step 0). Time: model 13.4 s of work per answer, tools 1.1 s.
