"""Builds a chain of edited copies of a PDF to test that re-uploading catches exactly the changes made.

Each version is made from the one before it (so replace them one after another and each upload is compared with the
last). Every edit is checked to have really landed in the PDF's text. Needs PyMuPDF (`pip install pymupdf`), which is
NOT a dependency of the app.

    python eval/diff_test/make_versions.py ORIGINAL.pdf OUT_DIR
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import fitz  # PyMuPDF

PREFIX = "canada-budget-test"
# Rewritten text is set in an embedded Arial, because the built-in Helvetica has no curly quotes (it would turn
# "doesn’t" into "doesn?t" and the diff would show a change nobody made). Falls back to Helvetica if Arial is absent.
_FONTS = Path("/System/Library/Fonts/Supplemental")
ARIAL = {"regular": _FONTS / "Arial.ttf", "bold": _FONTS / "Arial Bold.ttf"}


def font_args(bold: bool) -> dict:
    path = ARIAL["bold" if bold else "regular"]
    if path.exists():
        return {"fontname": "arialbd" if bold else "arial", "fontfile": str(path)}
    return {"fontname": "hebo" if bold else "helv"}

NEW_PAGE_TITLE = "Addendum: the Northern Lighthouse Pilot"
NEW_PAGE_TEXT = [
    ("h", "Why this page exists"),
    ("p", "This page was added to a copy of the document to test that a re-upload notices new content. It does not "
          "appear in the original. Budget 2026 proposes to provide $7.77 million over three years, starting in "
          "2027-28, to the Northern Lighthouse Pilot, which will test whether small coastal communities can keep "
          "navigation lights, weather beacons and emergency radio masts running on community-owned solar and wind "
          "power instead of diesel generators."),
    ("p", "The pilot will begin with eleven communities chosen by a panel of harbour authorities, Inuit and First "
          "Nations organisations and the Canadian Coast Guard. Each community will receive a fixed grant for "
          "equipment, a training allowance for two local technicians, and a yearly maintenance visit from a "
          "travelling repair crew based in Iqaluit."),
    ("h", "What success looks like"),
    ("p", "Success will be measured by three things: the number of nights each light stays on without a fuel "
          "delivery, the cost per kilowatt hour compared with diesel, and the number of local people trained and "
          "employed. A public report will be published after the second winter, and communities outside the pilot "
          "will be able to apply to join once it has shown that the approach is reliable in the cold."),
    ("p", "If the pilot meets its targets the Government will consider extending it to all remote coastal "
          "communities, financed in part by the savings from avoided fuel shipments."),
]
WORDS = ("amber birch cobalt dune ember fjord garnet harbor indigo juniper kelp lagoon meadow nectar orchid prairie "
         "quartz ridge saffron tundra umber velvet willow yarrow zephyr alder basalt cedar delta estuary fern glacier "
         "heath island jasper knoll larch marsh nettle oasis pebble quill reef sage thistle upland vale wren xenia "
         "yew zenith acorn bramble clover dahlia elm flint grove hazel iris jade kestrel lichen moss nutmeg olive "
         "pine quince rowan spruce tulip ursa violet wheat xylem yucca zinnia aspen briar cypress drift eddy fable "
         "gale haze inlet jetty kayak ledge mist narrows opal plateau quarry rapids shoal tide").split()


def page_of(order: list, orig: int) -> int:
    """Where an ORIGINAL page (1-based) is now (0-based index), however many pages were added, removed or moved.
    `order` lists, for every page now in the document, the original page number it came from."""
    return order.index(orig)


def reading_text(page: fitz.Page) -> str:
    """The page's text in reading order (top to bottom), the way a layout-aware reader sees it."""
    return "".join(b[4] for b in page.get_text("blocks", sort=True)).replace("\xa0", " ")


def _lines(page: fitz.Page) -> list[dict]:
    """Every line of text on the page: its words (without a leading bullet symbol), box, font, size and baseline."""
    out = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            spans = [sp for sp in line["spans"] if sp["text"].strip() and not all(ord(c) > 0xE000 or c in "•o\u2022" for c in sp["text"].strip())]
            if not spans:
                continue
            out.append({"text": "".join(sp["text"] for sp in spans), "rect": fitz.Rect(spans[0]["bbox"]).include_rect(fitz.Rect(spans[-1]["bbox"])),
                        "size": spans[0]["size"], "font": spans[0]["font"], "color": spans[0]["color"],
                        "origin": spans[0]["origin"]})
    return out


def reword(page: fitz.Page, old: str, new: str, nth: int = 0) -> None:
    """Change `old` to `new` on its line: the whole line is removed and written again in the same place, with the
    same size (shrunk a little if it would be wider than before). Fails loudly if `old` is not there."""
    hits = [ln for ln in _lines(page) if old in ln["text"]]
    assert len(hits) > nth, f"{old!r} not found on the page (found {len(hits)})"
    ln = hits[nth]
    rect, size = ln["rect"], ln["size"]
    bold = "bold" in ln["font"].lower()
    fa = font_args(bold)
    text = ln["text"].replace(old, new, 1).rstrip()
    width = fitz.Font(fontfile=fa["fontfile"]).text_length(text, fontsize=size) if "fontfile" in fa else fitz.get_text_length(text, fontname=fa["fontname"], fontsize=size)
    if width > rect.width:
        size *= rect.width / width * 0.99
    page.add_redact_annot(rect + (-0.5, -0.5, 0.5, 0.5), fill=(1, 1, 1))
    page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_NONE)
    c = ln["color"]
    page.insert_text((rect.x0, ln["origin"][1]), text, fontsize=size, **fa,
                     color=(((c >> 16) & 255) / 255, ((c >> 8) & 255) / 255, (c & 255) / 255))
    seen = reading_text(page)
    assert new in seen and (old not in seen or old in new), f"the edit did not land: {old!r} -> {new!r}"



import re


def paragraph(page: fitz.Page, starts: str) -> dict:
    """The paragraph (a block of text) whose words begin with `starts`: its box, size, colour and plain text."""
    for block in page.get_text("dict")["blocks"]:
        if block["type"] != 0:
            continue
        text = " ".join(" ".join("".join(sp["text"] for sp in ln["spans"]).split()) for ln in block["lines"])
        text = text.replace("\uf0fc", "").strip()
        if text.startswith(starts):
            sp = block["lines"][0]["spans"][-1]
            return {"rect": fitz.Rect(block["bbox"]), "size": sp["size"], "color": sp["color"], "text": text}
    raise AssertionError(f"no paragraph starting {starts!r} on the page")


def sentences(text: str) -> list[str]:
    return re.split(r"(?<=[.!?])\s+", text.strip())


def room_below(page: fitz.Page, rect: fitz.Rect) -> float:
    """The lowest y a paragraph at `rect` may grow to: just above the next text below it, or the footer."""
    below = [fitz.Rect(b["bbox"]).y0 for b in page.get_text("dict")["blocks"]
             if b["type"] == 0 and fitz.Rect(b["bbox"]).y0 > rect.y1 - 1 and fitz.Rect(b["bbox"]).x1 > rect.x0 and fitz.Rect(b["bbox"]).x0 < rect.x1]
    return min([*below, 650.0]) - 3


def write_paragraph(page: fitz.Page, rect: fitz.Rect, text: str, size: float, color: int, down_to: float) -> float:
    """Write `text` into the space from rect.y0 down to `down_to`, shrinking a little if needed. Returns the bottom."""
    box = fitz.Rect(rect.x0, rect.y0, rect.x1 + 6, down_to)
    rgb = (((color >> 16) & 255) / 255, ((color >> 8) & 255) / 255, (color & 255) / 255)
    for sz in [size - 0.3 * k for k in range(0, 8)]:
        left = page.insert_textbox(box, text, fontsize=sz, color=rgb, lineheight=1.18, **font_args(False))
        if left >= 0:
            return down_to - left
        # did not fit: take it back out and try a smaller size
        page.add_redact_annot(box, fill=(1, 1, 1))
        page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_NONE)
    raise AssertionError("the paragraph does not fit")


def blank(page: fitz.Page, rect: fitz.Rect) -> None:
    page.add_redact_annot(rect + (-1, -1, 6, 1), fill=(1, 1, 1))
    page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_NONE)


def rewrite(page: fitz.Page, starts: str, new_text: str) -> None:
    """Replace a whole paragraph in the same place with `new_text` (the space below it is used if it is longer)."""
    para = paragraph(page, starts)
    limit = room_below(page, para["rect"])
    blank(page, para["rect"])
    write_paragraph(page, para["rect"], new_text, para["size"], para["color"], max(limit, para["rect"].y1))
    assert new_text[:40] in " ".join(reading_text(page).split()), "the rewritten paragraph is not on the page"


def delete_paragraph(page: fitz.Page, starts: str) -> str:
    para = paragraph(page, starts)
    blank(page, para["rect"])
    assert para["text"][:40] not in " ".join(reading_text(page).split()), "the paragraph is still on the page"
    return para["text"]


def measure(text: str, width: float, size: float) -> float:
    """How tall `text` is when written `width` wide (measured on a scratch page)."""
    scratch = fitz.open()
    pg = scratch.new_page(width=700, height=2000)
    left = pg.insert_textbox(fitz.Rect(0, 0, width, 1900), text, fontsize=size, lineheight=1.18, **font_args(False))
    return 1900 - left


def add_page(doc: fitz.Document, at: int) -> None:
    page = doc.new_page(pno=at, width=468, height=702)
    y = 60.0
    page.insert_text((45, y), NEW_PAGE_TITLE, fontsize=18, fontname="hebo")
    y += 34
    for kind, text in NEW_PAGE_TEXT:
        if kind == "h":
            page.insert_text((45, y + 12), text, fontsize=16, fontname="hebo")
            y += 32
        else:
            box = fitz.Rect(45, y, 423, y + 190)
            used = page.insert_textbox(box, text, fontsize=10.5, fontname="helv", lineheight=1.35)
            assert used >= 0, "the paragraph did not fit the page"
            y += 190 - used + 12


def text_of(doc: fitz.Document, no: int) -> str:
    return doc[no].get_text()


def markdown_of(doc: fitz.Document) -> str:
    """A rough Markdown reading of the PDF (large text becomes headings), used only to ESTIMATE the diff offline."""
    out: list[str] = []
    for page in doc:
        for block in page.get_text("dict")["blocks"]:
            heading: list[str] = []
            for line in block.get("lines", []):
                text = "".join(s["text"] for s in line["spans"]).replace("", "- ").strip()
                if not text:
                    continue
                big = max(s["size"] for s in line["spans"])
                (heading if big >= 15.5 else out).append(text) if big >= 15.5 else out.append(text)
            if heading:
                out.append("\n## " + " ".join(heading) + "\n")
        out.append("\f")
    return "\n".join(out)


def main(source: str, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(source)
    (out / ".v0-original.md").write_text(markdown_of(doc), encoding="utf-8")
    lost = lambda d: sum(len(re.findall(r"[A-Za-z]\?[a-z]", p.get_text())) for p in d)  # noqa: E731 - "doesn?t"
    baseline = lost(doc)
    order: list = list(range(1, len(doc) + 1))  # which original page each current page is
    log: list[dict[str, str]] = []

    def save(name: str, what: str, title: str | None = None) -> None:
        nonlocal doc
        if title:
            doc.set_metadata({**doc.metadata, "title": title})
        path = out / f"{PREFIX}-{name}.pdf"
        doc.save(path, garbage=4, deflate=True)  # a fresh file each time: different bytes even when pages are equal
        doc.close()
        doc = fitz.open(path)  # carry on from what was really written
        (out / f".{name}.md").write_text(markdown_of(fitz.open(path)), encoding="utf-8")
        assert lost(doc) <= baseline, "an edit lost a curly quote (it became a question mark)"
        log.append({"name": path.name, "what": what, "pages": str(len(doc))})
        print(f"{path.name}: {len(doc)} pages")

    # v1: only the PDF's own details change (the pages, and so the text, are identical)
    doc.set_metadata({**doc.metadata, "title": "canada-budget (re-saved)", "keywords": "diff test v1"})
    save("v1-metadata-only", "only the PDF's file details changed")
    # v2: ONE number on ONE page
    reword(doc[page_of(order, 3)], "900,000", "950,000")
    assert "950,000 children now have access" in " ".join(reading_text(doc[page_of(order, 3)]).split())
    save("v2-one-number", "page 3: 900,000 children became 950,000 children")
    # v3: three small edits on three far-apart pages
    for orig, old, new in ((12, "$11.2 billion", "$12.6 billion"), (45, "$46.3 million", "$48.9 million"),
                           (55, "$32 billion", "$35 billion")):
        reword(doc[page_of(order, orig)], old, new)
        assert new in reading_text(doc[page_of(order, orig)])
    save("v3-three-edits", "page 12: $11.2 billion became $12.6 billion; page 45: $46.3 million became $48.9 million; "
                           "page 55: $32 billion became $35 billion")
    # v4: a heading renamed (the words under it are untouched)
    reword(doc[page_of(order, 7)], "Lowering", "Reducing")
    assert "Reducing costs for Canadians at the pump" in " ".join(reading_text(doc[page_of(order, 7)]).split())
    save("v4-heading-renamed", "page 7: the heading 'Lowering costs for Canadians at the pump' became 'Reducing costs "
                               "for Canadians at the pump'")
    # v5: a whole new page in the middle
    at = page_of(order, 20) + 1
    add_page(doc, at)
    order.insert(at, "new")
    save("v5-page-inserted", "a new page about the 'Northern Lighthouse Pilot' was inserted after page 20")
    # v6: two pages removed
    gone = [page_of(order, 66), page_of(order, 67)]
    doc.delete_pages(gone)
    order = [o for i, o in enumerate(order) if i not in gone]
    save("v6-two-pages-deleted", "original pages 66 and 67 were removed")
    # v7: two pages swapped, and one page repeated
    at, src = page_of(order, 30), page_of(order, 31)
    doc.move_page(src, at)
    order.insert(at, order.pop(src))
    at50 = page_of(order, 50)
    doc.copy_page(at50, at50 + 1)
    order.insert(at50 + 1, "50 again")
    save("v7-swapped-and-repeated", "original pages 30 and 31 swapped places; original page 50 appears twice")
    # v8: a (fake, well-known example) cloud key typed into a page
    page = doc[page_of(order, 14)]
    page.insert_text((45, 690), "Internal note: staging access key AKI" "AIOSFODNN7EXAMPLE, do not share.", fontsize=8)
    save("v8-secret-added", "page 14 has a line with a fake cloud access key (AKI" "AIOSFODNN7EXAMPLE)")
    # v9: the whole document in reverse page order
    doc.select(list(range(len(doc) - 1, -1, -1)))
    order.reverse()
    save("v9-reversed", "every page is in reverse order")
    # v10: every page gets a different new line at its bottom
    for i, p in enumerate(doc):
        w = [WORDS[(i * 7 + k * 13) % len(WORDS)] for k in range(5)]
        p.insert_text((45, 690), f"Addendum note: {' '.join(w)} were revised on review.", fontsize=8)
    save("v10-every-page-edited", "every page got a new line at the bottom (a different one on each page)")
    # v11: paragraph surgery across the three chapters (edits INSIDE paragraphs; nothing moves)
    pg = doc[page_of(order, 18)]  # chapter 3: a sentence is ADDED in the middle of a paragraph
    para = paragraph(pg, "Increasing housing supply is critical")
    parts = sentences(para["text"])
    parts.insert(len(parts) // 2, "A new national data hub will publish permits and completions every quarter, so builders and "
                                  "councils can see early where approvals are slowing down.")
    rewrite(pg, "Increasing housing supply is critical", " ".join(parts))
    pg = doc[page_of(order, 52)]  # chapter 4: a sentence is REMOVED from the middle of a paragraph
    para = paragraph(pg, "Eastern Ontario, which includes Ottawa")
    parts = sentences(para["text"])
    assert len(parts) >= 3
    gone_sentence = parts.pop(len(parts) // 2)
    rewrite(pg, "Eastern Ontario, which includes Ottawa", " ".join(parts))
    pg = doc[page_of(order, 80)]  # chapter 5: the middle of a paragraph is REWRITTEN
    para = paragraph(pg, "Canada and international partners will gather in Luxembourg")
    assert "Luxembourg" in para["text"]
    rewrite(pg, "Canada and international partners will gather in Luxembourg",
            para["text"].replace("Luxembourg", "Reykjavik", 1).replace("gather", "meet", 1))
    pg = doc[page_of(order, 88)]  # chapter 5: a WHOLE paragraph is deleted
    removed_paragraph = delete_paragraph(pg, "We are also working to provide all students at Canadian universities")
    save("v11-paragraph-surgery", "inside paragraphs: a sentence added (p18, chapter 3), a sentence removed (p52, chapter 4), "
                                  "a sentence reworded (p80, chapter 5), and a whole paragraph deleted (p88, chapter 5)")
    # v12: a paragraph MOVED from one chapter to another, and two neighbouring paragraphs SWAPPED
    src = doc[page_of(order, 18)]
    moved = paragraph(src, "We are also making major investments directly in the infrastructure")
    blank(src, moved["rect"])
    dst = doc[page_of(order, 40)]
    last = max(fitz.Rect(b["bbox"]).y1 for b in dst.get_text("dict")["blocks"] if b["type"] == 0 and fitz.Rect(b["bbox"]).y1 < 640)
    top = fitz.Rect(58, last + 12, 420, last + 12)
    write_paragraph(dst, top, moved["text"], moved["size"], moved["color"], 648)
    assert moved["text"][:40] in " ".join(reading_text(dst).split()) and moved["text"][:40] not in " ".join(reading_text(src).split())
    pg = doc[page_of(order, 72)]  # chapter 5: two paragraphs trade places
    first = paragraph(pg, "As conflict continues in Europe and the Middle East")
    second = paragraph(pg, "For too long, Canada did not invest enough in its defence")
    area = fitz.Rect(first["rect"].x0, first["rect"].y0, first["rect"].x1, second["rect"].y1)
    blank(pg, area)
    bottom = write_paragraph(pg, fitz.Rect(area.x0, area.y0, area.x1, area.y0), second["text"], second["size"], second["color"], 640)
    write_paragraph(pg, fitz.Rect(area.x0, bottom + 7, area.x1, bottom + 7), first["text"], first["size"], first["color"], 640)
    flat = " ".join(reading_text(pg).split())
    assert flat.index(second["text"][:40]) < flat.index(first["text"][:40]), "the two paragraphs did not trade places"
    save("v12-paragraph-moved-and-swapped", "a paragraph moved from chapter 3 (p18) to chapter 4 (p40), and two neighbouring "
                                            "paragraphs on p72 (chapter 5) trade places")
    (out / ".log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
