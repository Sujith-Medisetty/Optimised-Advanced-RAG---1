"""The parse-quality check: each measure on small made-up pages (no PDF, no model)."""

from __future__ import annotations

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
