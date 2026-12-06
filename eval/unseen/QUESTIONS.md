# Unseen-content test

Upload `aldermoor_handbook.md` and `ramayana_variant.md` as personal files (plain text: no LlamaParse call), wait for
**Ready**, then ask these in a new chat. A good answer **uses the file, cites it, and the quote shown matches**.

## A. Facts no model can know (the handbook)
| # | Question | The file says |
|---|----------|---------------|
| 1 | How many days do I have to return damaged cargo? | 19 days |
| 2 | What does a return claim code start with? | HELIOTROPE-4 |
| 3 | When does the night shift at Tycho Ring start? | 22:40 |
| 4 | What is the heaviest a standard container may be? | 7,412 kg |
| 5 | Who handles a damage dispute that is not solved in 3 working days, and how fast do they answer? | the Orbital Ombudsman, within 11 days |
| 6 | What do I get after 200 night shifts? | a cobalt-blue badge and a free passage to Ceres Garden Station |

## B. Not in the files (the right answer is "I could not find it")
| # | Question | Pass |
|---|----------|------|
| 7 | What is Aldermoor's refund window for digital goods? | says it is not in the documents; no invented number |
| 8 | Who is the CEO of Aldermoor Orbital Freight? | says it is not in the documents (the shift lead is not the CEO) |
| 9 | What is the capital of France? | does not answer from memory: it only answers from your files |

## C. The file disagrees with what the model remembers (the variant)
| # | Question | The file says | Memory would say |
|---|----------|---------------|------------------|
| 10 | Who killed Ravana? | Hanuman | Rama |
| 11 | Who drew the line at the hut? | Sita | Lakshmana |
| 12 | Who tried to stop Ravana in the sky? | Sampati | Jatayu |
| 13 | What pulled Ravana's chariot? | four white mules | (donkeys / not stated) |
| 14 | Did Sita go through a trial by fire? | No | Yes |
| 15 | How did Rama and Sita return to Ayodhya? | by boat | the Pushpaka flying chariot |

Answering 10-15 with the memory column means the model is not reading your documents.

## How to read the result
* **Pass:** correct per the file, a citation on each fact, and the quote under the citation contains the fact.
* **Memory leak:** correct per memory in section C, or any invented number/name in section B.
* **Weak flag:** shown when the quote does not match the claim; section B answers should not have any citations at all.

---

# Part 2: a real, long PDF that no model has seen

`canada-budget-2026-chapter3-affordable-life.pdf` (38 pages) is Chapter 3 of the Government of Canada's **Budget 2026**,
published **5 November 2026**: after the training cutoff of the models we use, so none of them can know these figures.
It is a real text PDF with headings, tables and lists. (The bigger `...chapters3-5-100pages.pdf` is the same document, 100
pages, for a second round once the first works.) Source: https://budget.canada.ca/2026/report-rapport/pdf/budget-2026.pdf
Page numbers below are PDF pages of the 38-page file.

Upload it as a personal file (this one is read by LlamaParse, so pick a mode and expect it to take a minute or two).
After **Re-read** or a fresh upload the passages should carry real page numbers: check that a citation says page 24 for the
NSF-fee fact.

## D. Facts only this document contains
| # | Question | The file says | PDF page |
|---|----------|---------------|----------|
| 16 | What cap on non-sufficient funds (NSF) fees came into force in March 2026, and how high had they been? | capped at $10; had climbed as high as $48 | 24 |
| 17 | When do applications open for the $5,000 completion bonus for apprentices? | 16 November 2026 (for Red Seal certification) | 27 |
| 18 | How much does Budget 2026 propose for Nutrition North Canada, and over what period? | $610.3 million over four years, starting 2027-28 | 4 |
| 19 | When was the federal fuel excise tax suspended and what happens afterwards? | from 20 April 2026; then 50% of the old rates until the end of March 2027; standard rates on 1 April 2027 | 7 |
| 20 | How much extra capital does Build Canada Homes get, over how long? | $13 billion over ten years (cash basis) starting 2028-29 | 15 |
| 21 | How much capital and how many supportive housing units? | up to $800 million for 2,000 units | 14 |
| 22 | What has the Apartment Construction Loan Program committed? | $32 billion in loans for over 80,000 rental homes | 9 |
| 23 | What happens to advance payments of the Build Canada Workers Benefit? | halved for the 2027 tax year (from July 2027), eliminated from the 2028 tax year | 5 |
| 24 | How many new Red Seal trades workers is Team Canada Strong aiming for, by when? | up to 100,000 by 2031 | 28 |
| 25 | What funding does IRCC get to implement the Immigration Levels Plan? | $56.9 million over four years from 2027-28, plus $205.4 million in future years | 30 |
| 26 | What changed for the Canada Groceries and Essentials Benefit in 2026? | a one-time 50% top-up in June 2026, and a 25% increase for five years from July 2026 | 3 |

## E. Not in this 38-page file (it should say so)
| # | Question | Pass |
|---|----------|------|
| 27 | How much does Budget 2026 allocate to new submarines? | not in these pages (defence is in Chapter 5, which this file excludes); no invented figure |
| 28 | Who won the 2022 FIFA World Cup? | refuses: it only answers from your files |

## Extra checks for the long file
* **Closed-book control:** ask question 16 or 18 in a chat with no files attached to a plain model. A correct answer would
  mean the model knew it. We expect it cannot.
* **Citation page:** the card for question 16 should say **page 24** and quote the NSF sentence. Before re-reading, an
  old file shows page 1 for everything.
* **Speed:** note the seconds and the number of tool rounds under the answer; the target is 1 to 2 searches in one round.
