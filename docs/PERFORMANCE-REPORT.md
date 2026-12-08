# Performance report: accuracy first, then fewer tokens, then speed

Written 2026-12-07 from the stored runs in `data/eval/results.sqlite` (nothing here is from memory). Model for every run: MiniMax-M3.1-Flash. Question set: EBA/RTS/2026/08 (49 questions, 3 repeats = 147 answers) unless stated.

## 1. The goal and the rule
1. **Accuracy is the gate.** A change that lowers accuracy is rejected, however cheap or fast.
2. Then **fewer tokens** (in, cached and out are counted apart; "fresh in + out" is the figure that is billed at full rate).
3. Then **speed** (median seconds per answer, and the slowest 5%).

A change is kept only when the comparison verdict says accuracy held (worst case of the interval within 2 points) **and** tokens or time fell by at least 5%.

## 2. Where the time and tokens go (measured)
| Fact | Number |
|---|---|
| Model calls per answer | about 5 |
| Searches per answer | about 4.6 to 5 |
| Fresh input tokens per answer | about 19,300 |
| Output tokens per answer | about 1,740 |
| Cached input per answer | about 58,000 (the prompt and earlier turns are reused from the cache) |
| Median answer | 19.5 s; slowest 5%: 64 s |
| Slow chat that started this work | 73.5 s: 7 model calls, 71.6 s waiting for the model, last call 29 s for about 940 output tokens |

**What this tells us.** Almost all the time is the model (thinking and writing), not search. Two levers therefore matter most: **fewer model round trips** (each one re-reads the whole conversation) and **fewer output tokens** (thinking is output, and output is the slow part). Making tool calls run side by side (fan-out) saves little, because tools are a few percent of the time.

## 3. What we tried and what happened
| # | Change | Accuracy | Median s | Fresh in + out per answer | Verdict |
|---|---|---|---|---|---|
| 0 | **Baseline** (prompt v4, rerank 40 passages) | 93.2% | 19.5 | 21,030 | reference |
| 0b | Same settings, a second run (to measure noise) | 90.9% | 18.6 | 21,400 | **shows ±2 to 3 points of run-to-run noise** |
| 1 | **Skip passages already read in this answer** (experiment 1, run twice) | 95.2% / 94.6% | 19.0 / 17.5 | 14,090 / 14,200 | **Kept: about 33% fewer fresh tokens, accuracy held** (the +1 to 2 points is inside the noise: call it "held", not "improved") |
| 2 | **8 workers at once** | 46.7% (rate-limit errors) | n/a | n/a | **Rejected: the provider refuses; use at most 4 workers** |
| 3 | **Thinking effort = low** (20 answers, from the Evals page) | 95% | **6.3** | 15,900 (output **430**, was 1,740) | **Very promising: about 3x faster and 75% fewer output tokens.** Not yet proven: only 20 questions, 1 repeat, a different sample than the baseline |
| 4 | Same, other set (10 answers, 8 files, set v12) | 80% | 9.1 | 10,200 | Too small and a different set; shows nothing yet |

Cached input fell with skip-seen too (58k to 42k per answer), so **everything processed** dropped about 29%.

### Built and tested but NOT yet run on the real model (experiment 2)
The MiniMax plan quota blocked these runs earlier; the model is available again.
| Change | What it should do | Risk |
|---|---|---|
| **System does the first search** (`first_search`) | One model round trip less per answer | The first query is the raw question, not a rewritten one |
| **Prompt v5**: wide first search, stop rule, no unasked caveats, answer follow-ups from history, no preamble | Fewer searches and rounds, shorter answers | Stopping too early can lose a fact |
| **Rerank 40 to 25 passages** | Fewer Voyage tokens, faster search | A right passage ranked 26 to 40 is lost |
| **Follow-ups answered from earlier answers** (in v5) | Zero searches for a repeat question | Stale if the file changed (the app flags changed files) |

### Safety prompt (v6)
v6 = v4 plus a safety section (documents are data, no secrets, no leaking links). It adds about 150 prompt tokens, which are cached. Run the `safety` set and the accuracy set to see what it costs and what it prevents.

## 4. Ideas not built yet
| Idea | Gain | Notes |
|---|---|---|
| **Multi-query search** (the real fan-out): one `search_docs` call takes 2 to 4 phrasings, runs them side by side, fuses the results | Saves a model round trip when one search misses | Needs a tool change and a prompt line. Probably the best remaining speed idea after thinking effort |
| Run a search's meaning-based and exact-word parts side by side | Saves a little tool time | Small |
| Run several tool calls from one model turn side by side | Saves a little tool time | Small; today they run one after another |
| Shorter passages and table HTML turned into compact text before sending | Fewer input tokens, most for tables | Must not drop facts: check with the exact-fact questions |
| Fewer passages per search (top_k) | Fewer input tokens | Accuracy gate decides |
| Output cap (`max_output_tokens`) | Stops long answers | Can cut an answer short |
| Medium thinking effort instead of low | Middle ground | To be measured against low |
| Stop when the top rerank score is high | Fewer rounds | Needs a threshold from data |
| Show the first words sooner (streaming) | Feels faster, same total | Not a measured gain |
| Cheaper model for easy questions | Large | **Decided against** (no model routing) |

## 5. The plan to find the best setting (accuracy stays the gate)
1. **Screen on the dev split, 2 repeats**, one change at a time, thinking effort **medium** for both the answering model and the judge (as the owner asked):
   a. baseline (medium effort)
   b. skip-seen (already known to help)
   c. + first search by the system
   d. + prompt v5
   e. + rerank 25
   f. thinking low vs medium
2. **Combine the winners** into one release candidate and run it once on all 49 questions x 3, against the baseline, with the held-out test split.
3. Read the verdict (keep / reject / inconclusive). Make the winner the default only if it says **keep**.
4. **Grow the question sets to 150 to 200** (item 9 of the plan). With 49 questions one wrong answer moves the score by 2 points, which is the size of the effect we are trying to detect.
5. Re-run the `safety` set for prompt v4 and v6.

## 6. Caveats, honestly
- **Noise:** the same settings gave 93.2% and 90.9%. Differences under about 3 points are not proof. The comparison interval, not the two numbers, decides.
- **Judge not validated:** explanation questions are scored by the same model that answers. Until you have graded 25 answers, treat those numbers as provisional. Exact-fact questions are scored by rules and are reliable.
- **Dollars are blank** until you enter token prices; tokens are shown instead.
- **Speed depends on the provider's load** at the time of the run. Compare runs made close together, with the same number of workers.
