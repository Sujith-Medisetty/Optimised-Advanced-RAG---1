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

## Finding: the scorer for "not in the document" questions was too strict (found 2026-12-08, fixed)
**What happened.** Steps C and C1 looked less accurate (88.9% and 90.3%), almost entirely on the 5 "the document does not say" questions (60%). Reading every failed answer showed they were correct refusals in wording the scorer's phrase list did not know: "The report doesn't name them", "No calendar date is given", "The Regulation does not fix a calendar date", "do not contain a euro figure", "I could not identify...". Only one failure in all four runs was real (A's `eba-F5#1` asked a clarifying question instead of answering).
**Fix.** `says_not_in_document` now uses the phrase list plus patterns for negation + verb ("does not fix"), "no X is given", "has no fixed date" and "not yet fixed" (`SCORER_VERSION = 2`, recorded in each run's fingerprint). Guard against false passes: an abstain question lists in `must_not_include` the values that would be invented; the unit test checks that real answers ("The surcharge is 12 million euros.", a clarifying question) do not pass. Stored runs are **not** edited. `scripts/rescore.py` recomputes any run with the current scorer so old and new runs compare fairly.
**Lesson for the evidence.** A phrase-matching check can quietly decide an experiment. Every rejected or kept change from now on is read from the rescored numbers, and the failing answers are read by a person before a verdict is trusted. (Judge validation, plan item 7, matters for the same reason.)

### Ladder, re-scored with the fixed scorer (dev split, 36 questions x 2 repeats)
| Step | Run | Accuracy as scored then | Accuracy rescored | Median s | Fresh in + out per answer | Verdict (rescored) |
|---|---|---|---|---|---|---|
| A baseline | `20261208-064804-3864` | 93.1% | **94.4%** | 8.1 | 12,900 | reference |
| B skip-seen | `20261208-065346-2c90` | 98.6% | **98.6%** | 8.6 (+6%) | 10,000 (-22%) | **KEEP** vs A (accuracy held, tokens 22% lower). Slowest 5% doubled: to be checked against the repeat baseline |
| C first search + prompt v5 | `20261208-070225-d9fc` | 88.9% | **94.4%** | 4.3 (-48%) | 10,500 (-19%) | inconclusive vs A (range -4.2 to +4.2); vs B -4 points (range -11 to 0) |
| C1 first search only (on B) | `20261208-070718-a1b9` | 90.3% | **95.8%** | 4.5 (-45%) | 9,400 (-27%) | **KEEP** vs A (time 45% lower, tokens 27% lower); vs B inconclusive (range -6.9 to 0) |
| C2 prompt v5 only (on B) | `20261208-071237-c52b` | 93.1% | **97.2%** | 7.2 (-16% vs B) | 13,100 (+31% vs B) | inconclusive vs B (range -4.2 to 0); more tokens: not adopted |
| D1 rerank 25 only (on B) | `20261208-071737-b15a` | 95.8% | **95.8%** | 9.1 (+6% vs B) | 9,900 (-1% vs B) | inconclusive vs B (range -6.9 to 0); no model saving, about 35% fewer Voyage rerank tokens |
| E1 low effort (on B) | `20261208-072338-3701` | 91.7% | **95.8%** | 6.5 (-24% vs B) | 7,900 (-21% vs B) | inconclusive vs B (range -6.9 to 0); extra misses were all "not in the document" questions |
| A2 baseline repeat (noise check) | `20261208-072738-f775` | 97.2% | **97.2%** | 9.4 | 12,900 | same settings as A: 94.4% then 97.2%, **noise is about 3 points** on this set |
Reading so far: the **system-run first search** is the large speed win (about -45% median time, 2.6 searches and 2.7 model calls per answer instead of 3.2 and 3.4) with accuracy not clearly lower than the baseline. Whether it loses anything relative to B alone is not settled with 36 questions: it needs the repeat runs and the full-set release-candidate run. Remaining real misses in C1: `eba-E2` (both repeats) and `eba-E4` (one repeat), the same questions the baseline misses.

### Reading of the whole ladder (2026-12-08)
1. **Noise first.** Identical settings (A and A2) scored 94.4% and 97.2% (range of the difference -2.8 to +8.3). With 36 questions x 2 repeats, differences under about 3 points are noise, so no step above is proven worse or better on accuracy.
2. **B skip-seen: keep.** Against the repeat baseline: accuracy 98.6% vs 97.2% (worst case 0), tokens -23%, time -9%. Verdict KEEP, and it matches the 2026-12-07 result (-33% tokens).
3. **C1 system first search: the speed win, candidate.** Median time -52% and tokens -27% vs A2, model calls -24%; accuracy 95.8% vs 97.2% (range -5.6 to +2.8): inconclusive, not proven safe. Needs the release-candidate run (49 questions x 3 including held-out test split).
4. **C2 prompt v5: not adopted.** +31% fresh tokens for -16% time, accuracy unproven.
5. **D1 rerank 25: cost only.** Same retrieval hit rates (step 0), 35% fewer Voyage tokens, no model saving. Neutral on accuracy within noise; decide on cost alone after the release-candidate run.
6. **E1 low effort: not now.** -24% time, -21% tokens, but accuracy 95.8% (worst case -6.9) with the extra misses on refusal questions. Medium stays.
7. **Every step misses `eba-E2`** (the Refit regulation number, `2024/2845`) in both repeats whatever the effort: a parse, chunk or retrieval problem, not a model one. First target of the evidence trace.
Next: release-candidate run, B + C1 (+ D1 as a separate cost decision) vs baseline, all 49 questions x 3, medium effort, 4 workers.
