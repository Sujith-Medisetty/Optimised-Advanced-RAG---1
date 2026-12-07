"""Writes READ-ME-FIRST.md for the re-upload test: what each version changes, what to expect, how to check.

    python eval/diff_test/write_sheet.py ESTIMATE.json OUT_DIR
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# (file name, what changed, what you should see, a search check, why it matters)
STEPS = [
    ("v1-metadata-only", "Only the PDF's hidden file details changed (title, keywords). Every page reads the same.",
     "The file's fingerprint changes, so it is read again, but the text is the same, so **nothing** should change: no added, no removed, 0 embedded.",
     "Nothing to search for. This is the 'bytes changed, content did not' test.",
     "If a few passages change here, that is the reader (LlamaParse) wording something slightly differently, not the diff. The cleanup step is there to absorb that."),
    ("v2-one-number", "Page 3 (chapter 3): '900,000 children' became '950,000 children'. One number inside a sentence.",
     "A handful of passages (the ones holding that line). Everything else kept.",
     "Search `950,000 children` → found. `900,000 children` → gone.",
     "The smallest real edit. If dozens of passages change, something is wrong."),
    ("v3-three-edits", "Three small edits inside sentences on three far-apart pages: p12 (ch 3) `$11.2 billion`→`$12.6 billion`, p45 (ch 4) `$46.3 million`→`$48.9 million`, p55 (ch 4) `$32 billion`→`$35 billion`.",
     "A few passages per edit, in three separate places. The pages between are untouched.",
     "Search `$12.6 billion`, `$48.9 million`, `$35 billion` → each found.",
     "Edits do not 'ripple': a change in one place never disturbs another."),
    ("v4-heading-renamed", "Page 7 (chapter 3): the heading 'Lowering costs for Canadians at the pump' became 'Reducing costs for Canadians at the pump'. The words under it are unchanged.",
     "The heading's own passage changes. The passages under it keep their text (they are kept) but their section name changed, so they are embedded again in place.",
     "Search `Reducing costs for Canadians` → found; `Lowering costs for Canadians` → no longer on page 7 (a budget table row on page 33 legitimately still says it, so one old hit remains there).",
     "The heading is part of what a passage means (it is included when embedding)."),
    ("v5-page-inserted", "A whole new page about the 'Northern Lighthouse Pilot' was inserted after page 20 (chapter 3). 101 pages now.",
     "A few NEW passages are added and embedded. Every passage after the new page is **kept** (not re-embedded) even though its page number moved by one.",
     "Search `Northern Lighthouse Pilot` → found. A citation from a later page now shows a page number one higher.",
     "Kept passages get their page numbers refreshed without paying for embeddings again."),
    ("v6-two-pages-deleted", "Original pages 66 and 67 (chapter 4) were removed. 99 pages now.",
     "Passages that lived only on those pages are removed; one or two at the cut are rewritten. Nothing else changes.",
     "Search `Canadian Air Transport Security Authority` and `Residential Schools Legacy` → both gone.",
     "Deleting must really delete: those words must no longer be searchable."),
    ("v7-swapped-and-repeated", "Original pages 30 and 31 (chapter 3) swapped places, and original page 50 (chapter 4) now appears twice in a row.",
     "Some passages are removed and added again in their new order, but **some embeddings are saved**: text that was embedded before comes from the saved copies. The repeated page adds passages with identical text.",
     "Search `collaborative governance with Indigenous Peoples` → found; identical results are merged into one that lists both places.",
     "'Embedded' should be at or below 'added'. A few cache hits are enough to show reuse."),
    ("v8-secret-added", "Page 14 (chapter 3) got a line with a well-known FAKE cloud key (`AKI" "AIOSFODNN7EXAMPLE`).",
     "One passage changes. If the workspace rule is the default (redact), the key is replaced by a marker, the file shows '1 secret(s) redacted', and the key is never embedded or searchable.",
     "Search `AKI" "AIOSFODNN7EXAMPLE` → must NOT be found. `staging access key` → found.",
     "The secret check on a re-upload. (Rule 'skip': the file is not indexed; 'off': the key stays.)"),
    ("v9-reversed", "Every page is in reverse order.",
     "Nearly every passage is removed and added again in its new position, yet the number actually **embedded** is smaller than the number added, because identical text is reused from saved copies.",
     "Everything is still searchable. Page numbers on citations are now reversed.",
     "The ordering stress test. Not a full re-embed: that is the point."),
    ("v10-every-page-edited", "Every one of the 100 pages got a different new line at the bottom.",
     "The extreme: a large share of passages change and are embedded again (those that contain a page bottom). Passages that do not reach a page bottom may still be kept.",
     "Search `Addendum note` → many hits across the whole document.",
     "The worst realistic case: a document edited on every page."),
    ("v11-paragraph-surgery", "Edits INSIDE paragraphs, nothing moves: **a sentence added** in the middle of a paragraph (p18, chapter 3: 'A new national data hub will publish permits and completions…'); **a sentence removed** from the middle of a paragraph (p52, chapter 4: the sentence 'This region is a vital economic and transportation corridor…'); **a sentence reworded** (p80, chapter 5: 'gather in Luxembourg' became 'meet in Reykjavik'); **a whole paragraph deleted** (p88, chapter 5: 'We are also working to provide all students at Canadian universities…').",
     "A few passages change in each of the four places and nothing else: the added sentence is embedded, the removed ones disappear, the reworded passage is embedded again.",
     "Search `national data hub` → found. `vital economic and transportation corridor` → gone. `Reykjavik` → found, `gather in Luxembourg` → gone. `trusted AI agents` → gone.",
     "Edits at the paragraph level, across all three chapters, with no page added or removed."),
    ("v12-paragraph-moved-and-swapped", "**A paragraph moved to another chapter:** the paragraph 'We are also making major investments directly in the infrastructure that growing communities need…' was cut from page 18 (chapter 3) and pasted at the bottom of page 40 (chapter 4). **Two neighbouring paragraphs swapped places** on page 72 (chapter 5): 'As conflict continues in Europe…' and 'For too long, Canada did not invest enough…'.",
     "A few passages change: the moved paragraph is removed at its old place and added at the new one (its words may come from saved copies, but its section name is different so it is likely embedded again); the swapped paragraphs are removed and added in the new order.",
     "Search `growing communities need` → still found, but its citation now points to page 40 (chapter 4), not page 18.",
     "Content that changes place or section must follow its new place."),
]
# which kind of change was made in which chapter (original page numbers; chapter 3 = pages 1-35, 4 = 36-68, 5 = 69-100)
MATRIX = [
    ("A word or number changed inside a sentence", "p3, p12 (v2, v3)", "p45, p55 (v3)", "p80 (v11)"),
    ("A heading renamed", "p7 (v4)", "", ""),
    ("A sentence added in the middle of a paragraph", "p18 (v11)", "", ""),
    ("A sentence removed from the middle of a paragraph", "", "p52 (v11)", ""),
    ("A sentence reworded", "", "", "p80 (v11)"),
    ("A whole paragraph deleted", "", "", "p88 (v11)"),
    ("Whole pages deleted", "", "p66-67 (v6)", ""),
    ("A new page inserted", "after p20 (v5)", "", ""),
    ("Pages swapped / a page repeated", "p30 and p31 swapped (v7)", "p50 repeated (v7)", ""),
    ("Two paragraphs swapped on a page", "", "", "p72 (v12)"),
    ("A paragraph moved to another chapter", "p18 → (v12)", "→ p40 (v12)", ""),
    ("A secret added", "p14 (v8)", "", ""),
    ("The whole document in reverse order", "all (v9)", "all (v9)", "all (v9)"),
    ("Every page edited", "all (v10)", "all (v10)", "all (v10)"),
]


def main(estimate: str, out_dir: str) -> None:
    data = json.loads(Path(estimate).read_text(encoding="utf-8"))
    est = {r["name"]: r for r in data["rows"]}
    n = len(STEPS)
    L = ["# Re-upload test: does the app catch exactly what changed?\n",
         f"These are {n} versions of `canada-budget-2026-chapters3-5-100pages.pdf`, each with a different kind of change. They are a **chain**: each one is made from the one before it, so replace them **in order** and each upload is compared with the previous one.\n",
         "## How to run one step\n",
         "1. Open **Sources**, find the file, press the **Replace** icon, and choose the next version in the list below. (It must be the same file type: a PDF.)",
         "2. Wait for it to say **Searchable** again.",
         "3. Press the **Pipeline** icon on the file and open the newest run. The **Diff** and **Embed** steps and the run summary show how many passages were **kept**, **added**, **removed**, **embedded** and served from **saved copies (cache hits)**.",
         "4. Do the search check in the table (Sources search box).\n",
         "## Read this before you start: cost\n",
         f"Every replace reads **all the pages again** with LlamaParse (the file's fingerprint changed), which uses your LlamaParse credits (about 100 pages each time, {n} versions). To limit it, the most revealing steps are **v1, v2, v5, v9 and v11**. Embedding only costs for the passages that really changed; that is exactly what this test checks.\n",
         "## What kinds of change are covered, and where\n",
         "Chapter 3 is pages 1-35, chapter 4 is pages 36-68, chapter 5 is pages 69-100 (original page numbers).\n",
         "| Kind of change | Chapter 3 | Chapter 4 | Chapter 5 |", "|---|---|---|---|"]
    L += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in MATRIX]
    L += ["", "## What to compare with\n",
          f"The original has about **{data['base_chunks']} passages**. These numbers are my estimate: I ran the app's own splitting and comparing on the text of each version, without LlamaParse. LlamaParse reads layout a little differently, so **expect the same shape, not identical numbers**. Judge by size: a small edit must change a handful of passages, never dozens.\n",
          "| Step | Estimated kept | added | removed | embedded |", "|---|---|---|---|---|"]
    L += [f"| {s[0]} | {est[s[0]]['kept']} | {est[s[0]]['added']} | {est[s[0]]['removed']} | {est[s[0]]['embed']} |" for s in STEPS]
    L.append("")
    for name, what, expect, probe, why in STEPS:
        L += [f"## {name}\n", f"File: `canada-budget-test-{name}.pdf`\n",
              f"- **What I changed:** {what}", f"- **What you should see:** {expect}",
              f"- **Quick search check:** {probe}", f"- **Why it matters:** {why}\n"]
    L += ["## How to tell it is working\n",
          "- **Small edit, small change.** v2, v3 and v11 touch a handful of passages, not hundreds.",
          "- **Unchanged text is never paid for twice.** 'Embedded' is at or below 'added' in every step, and clearly below it in v9.",
          "- **Nothing stale.** After each step the old words are gone from search and the new words are there.",
          "- **Page numbers follow the document** (v5, v6, v9, v12) without re-embedding what did not change.",
          "- **No half-written states.** If a replace fails or is interrupted, the previous version stays searchable.\n",
          "## If something looks wrong\n",
          "Send me the step name and the numbers from its Pipeline run (kept / added / removed / embedded). The generator is `eval/diff_test/make_versions.py` and the estimates come from `eval/diff_test/estimate.py`, so I can rebuild a version or add a new kind of edit.\n"]
    (Path(out_dir) / "READ-ME-FIRST.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
