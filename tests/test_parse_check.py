"""The parse-quality check: each measure on small made-up pages (no PDF, no model)."""

from __future__ import annotations

import json
from typing import Any

from rag.eval.parse_check import check_page, clean_markdown, misreads, strip_running_lines, tokens

PAGE = ("Wind power costs fell by 55 percent and solar power costs fell by 85 percent between 2010 and 2019, "
        "according to the summary for policymakers of the synthesis report.")


def test_tokens_fold_thousands_commas_and_keep_decimals() -> None:
    assert tokens("Up to $1,859 or 0.63 m") == ["up", "to", "1859", "or", "0.63", "m"]


def test_markdown_markup_is_removed_but_its_words_are_kept() -> None:
    md = "## **Heading** with <sup>2</sup> and a [link](http://x) | 42 |"
    assert tokens(clean_markdown(md)) == ["heading", "with", "2", "and", "a", "link", "42"]


def test_a_faithful_parse_keeps_every_word_and_number() -> None:
    page = check_page(1, PAGE, "# Costs\n\n" + PAGE)
    assert page.recall == 1.0 and page.numbers_kept == page.numbers == 4
    assert page.misreads == [] and page.order is not None and page.order > 0.95  # the heading repeats one word


def test_a_changed_number_with_the_same_words_around_it_is_a_possible_misread() -> None:
    page = check_page(1, PAGE, PAGE.replace("55", "65"))
    assert page.misreads == [("55", "65")]
    assert page.lost_numbers == ["55"]


def test_numbers_only_listed_in_another_order_are_not_misreads() -> None:
    ref = tokens("chart labels 10 20 40 60 80 then the text goes on")
    got = tokens("chart labels 20 10 40 80 60 then the text goes on")
    assert misreads(ref, got) == []


def test_a_word_with_a_footnote_mark_glued_on_is_not_a_misread() -> None:
    ref = tokens("the regime of csdr1 applies to every institution")
    got = tokens("the regime of 1 applies to every institution")
    assert misreads(ref, got) == []


def test_a_dropped_sentence_lowers_recall_and_its_numbers_are_listed() -> None:
    page = check_page(1, PAGE + " About 602,000 fewer arrivals than in 2023.", PAGE)
    assert page.recall < 0.9
    assert "602000" in page.lost_numbers


def test_text_the_parse_put_on_the_next_page_counts_as_moved_not_lost() -> None:
    cut = PAGE.index(" and solar")
    first, second = PAGE[:cut], PAGE[cut:]
    page = check_page(1, PAGE, first, neighbours=second)
    assert page.recall == 1.0 and page.moved > 0 and page.lost_numbers == []


def test_a_page_without_a_text_layer_is_not_checked() -> None:
    page = check_page(3, "  ", "# A chart\n\nThe world at 1.5°C")
    assert not page.checkable


def test_a_heading_whose_words_are_not_on_the_page_is_listed() -> None:
    page = check_page(1, PAGE, "# Invented title\n\n" + PAGE)
    assert page.headings_not_on_page == ["Invented title"]


def test_running_headers_and_page_numbers_are_taken_out_of_the_reference() -> None:
    bodies = ["Wind costs fell", "Solar costs fell", "Sea levels rose", "Ice sheets melted", "Rain fell harder",
              "Heat waves grew", "Crops failed", "Forests burned", "Rivers dried"]
    pages = [f"Summary for Policymakers\n{n}\n{body}" for n, body in enumerate(bodies, start=1)]
    assert strip_running_lines(pages) == bodies


# ----------------------------------------------------------------------------------------- the stored check
def tiny_pdf(pages: list[str]) -> bytes:
    """A real PDF with one line of text per page (no PDF library needed)."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", ""]
    kids = []
    for text in pages:
        content = f"BT /F1 12 Tf 40 700 Td ({text}) Tj ET".encode()
        page_no, content_no = len(objs) + 1, len(objs) + 2
        kids.append(f"{page_no} 0 R")
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content_no} 0 R "
                    f"/Resources << /Font << /F1 {len(pages) * 2 + 3} 0 R >> >> >>")
        objs.append(f"<< /Length {len(content)} >>\nstream\n{content.decode()}\nendstream")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(pages)} >>"
    objs.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out, offsets = b"%PDF-1.4\n", []
    for n, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return out


LINE1 = "Wind power costs fell by 55 percent and solar power costs fell by 85 percent over the decade studied here"
LINE2 = "The minimum age for a senator is thirty years and nine years a citizen of the United States of America"


def stored_setup(tmp_path: Any, parse_md: str) -> tuple[Any, Any]:
    from rag.interfaces import ParsedDocument
    from rag.parsing.cache import ParseCache
    from rag.store.manifest import DocMeta

    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(tiny_pdf([LINE1, LINE2]))
    cache = ParseCache(tmp_path / "parse_cache")
    cache.put("h1", ParsedDocument(markdown=parse_md, parser="llamaparse", parser_version="v2"))
    meta = DocMeta(doc_id="d1", source_path=str(pdf), title="report", doc_type="pdf", file_hash="h1",
                   parser="llamaparse", parser_version="v2")
    return cache, meta


def test_a_pdfs_check_is_stored_beside_its_reading_and_finds_a_misread(tmp_path: Any) -> None:
    from rag.eval import parse_check

    cache, meta = stored_setup(tmp_path, LINE1.replace("55", "65") + "\f" + LINE2)
    assert parse_check.stored(cache, meta) is None
    made = parse_check.run_and_store(cache, meta)
    assert made is not None and made["summary"]["possible_misreads"] == [{"page": 1, "pdf": "55", "parse": "65"}]
    assert parse_check.stored(cache, meta) == json.loads(json.dumps(made, default=str))
    page = parse_check.page_texts(cache, meta, 2)
    assert page is not None and "senator" in page["pdf"] and page["parse"] == LINE2 and page["pages"] == 2
    assert parse_check.page_texts(cache, meta, 3) is None


def test_forgetting_a_reading_deletes_its_check_too(tmp_path: Any) -> None:
    from rag.eval import parse_check

    cache, meta = stored_setup(tmp_path, LINE1 + "\f" + LINE2)
    parse_check.run_and_store(cache, meta)
    check = cache.check_path(meta.file_hash, meta.parser, meta.parser_version)
    assert check.is_file()
    cache.forget(meta.file_hash, meta.parser, meta.parser_version)
    assert not check.exists() and parse_check.stored(cache, meta) is None


def test_only_a_pdf_with_a_reading_is_checked(tmp_path: Any) -> None:
    from dataclasses import replace

    from rag.eval import parse_check

    cache, meta = stored_setup(tmp_path, LINE1 + "\f" + LINE2)
    assert parse_check.run_and_store(cache, replace(meta, doc_type="md")) is None
    assert parse_check.run_and_store(cache, replace(meta, file_hash="no-such-reading")) is None


def test_the_parse_check_of_a_file_is_only_for_people_who_can_see_it(stack: Any) -> None:
    from test_api import as_user
    from test_api import upload as _upload

    _, ctx = stack
    alice, bob = as_user(stack, "alice"), as_user(stack, "bob")
    rec = _upload(alice, ctx, "notes.md", "# Notes\n\nPrivate notes of alice about zebras and their stripes.")
    assert bob.get(f"/api/pipeline/parse-check/{rec['id']}").status_code == 404  # not hers to see
    assert alice.get(f"/api/pipeline/parse-check/{rec['id']}").status_code == 404  # not a PDF: nothing to check
    assert bob.get(f"/api/pipeline/parse-check/{rec['id']}/page/1").status_code == 404
    assert bob.post(f"/api/pipeline/parse-check/{rec['id']}", headers={"X-Requested-With": "rag-ui"}).status_code == 404
