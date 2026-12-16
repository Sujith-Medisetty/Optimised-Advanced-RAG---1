"""Tests for the normalizer: reflow-invariance, noise removal, idempotence."""

from __future__ import annotations

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from helpers import scale
from rag.ingest.normalize import NormalizeConfig, normalize_markdown


def norm(text: str, **kw: object) -> str:
    return normalize_markdown(text, NormalizeConfig(**kw)).text  # type: ignore[arg-type]


def test_whitespace_and_line_endings_are_canonical() -> None:
    assert norm("a  b\t c  \r\n\r\n\r\n\r\nd\r\n") == "a b c\n\nd"


def test_invisible_and_nbsp_characters_removed() -> None:
    assert norm("co​op here­x") == "coop herex"


def test_wrapped_lines_join_into_one_paragraph() -> None:
    assert norm("The quick brown\nfox jumps over\nthe lazy dog.") == (
        "The quick brown fox jumps over the lazy dog."
    )


def test_same_text_wrapped_differently_normalizes_identically() -> None:
    a = "Refunds are processed within five\nbusiness days of approval and\nare paid to the original method."
    b = "Refunds are processed within five business days of approval and are paid to the original method."
    assert norm(a) == norm(b)


def test_hyphenation_across_lines_is_repaired() -> None:
    assert norm("the informa-\ntion was avail-\nable") == "the information was available"


def test_wrapped_compound_words_keep_their_hyphen() -> None:
    assert norm("a re-\narm step and a self-\nservice kiosk, plus x-\nray") == (
        "a re-arm step and a self-service kiosk, plus x-ray"
    )


def test_real_hyphen_before_capital_or_digit_is_kept() -> None:
    assert norm("see section 3-\n4 and Anglo-\nSaxon") == "see section 3- 4 and Anglo- Saxon"


def test_dehyphenation_can_be_switched_off() -> None:
    assert norm("informa-\ntion", dehyphenate=False) == "informa- tion"


def test_blank_line_still_separates_paragraphs() -> None:
    assert norm("one\ntwo\n\nthree") == "one two\n\nthree"


def test_azure_page_markers_and_comments_removed() -> None:
    raw = (
        "Intro paragraph.\n\n<!-- PageNumber=\"1\" -->\n<!-- PageFooter=\"Acme Corp\" -->\n"
        "<!-- PageBreak -->\n\nSecond page paragraph.\n<!-- image -->"
    )
    assert norm(raw) == "Intro paragraph.\n\nSecond page paragraph."


def test_multiline_html_comment_removed() -> None:
    assert norm("before\n\n<!-- a long\nmulti line\ncomment -->\n\nafter") == "before\n\nafter"


def test_page_numbers_are_tracked_per_line() -> None:
    doc = normalize_markdown("One.\n\n<!-- PageBreak -->\n\nTwo.\n\n<!-- PageBreak -->\n\nThree.")
    assert doc.text == "One.\n\nTwo.\n\nThree."
    assert doc.pages == 3
    assert [doc.line_pages[i] for i in (0, 2, 4)] == [1, 2, 3]


def test_paragraph_split_by_page_break_is_rejoined() -> None:
    raw = "The committee reviewed the\n\n<!-- PageBreak -->\n\nproposal in detail."
    assert norm(raw) == "The committee reviewed the proposal in detail."


def test_sentence_ending_before_page_break_is_not_joined() -> None:
    raw = "The committee agreed.\n\n<!-- PageBreak -->\n\nnext topic begins here."
    assert norm(raw) == "The committee agreed.\n\nnext topic begins here."


def test_repeated_running_header_and_page_numbers_removed() -> None:
    pages = []
    for i in range(1, 11):
        pages.append(f"THE COUNT OF MONTE CRISTO. {i}\n\nBody paragraph number {i} has its own text.\n\n{i}")
    out = norm("\n\n".join(pages))
    assert "MONTE CRISTO" not in out
    assert out.count("Body paragraph number") == 10
    assert "\n\n1\n\n" not in out


def test_header_removed_mid_sentence_rejoins_the_paragraph() -> None:
    words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet"]
    parts = [
        f"The {w} sentence that continues\n\nChapter running header text\n\nacross page {i} here."
        for i, w in enumerate(words)
    ]
    out = norm("\n\n".join(parts))
    assert "running header" not in out
    for i, w in enumerate(words):
        assert f"The {w} sentence that continues across page {i} here." in out


def test_short_repeated_labels_are_kept() -> None:
    raw = "\n\n".join([f"Note\n\nSomething important number {i}." for i in range(12)])
    assert norm(raw).count("Note") == 12


def test_few_repeats_are_not_treated_as_headers() -> None:
    raw = "\n\n".join([f"Quarterly Report Title\n\nBody {i} text." for i in range(3)])
    assert norm(raw).count("Quarterly Report Title") == 3


def test_fenced_code_is_untouched() -> None:
    raw = "text\n\n```python\ndef f():\n    x  =  1   \n\n\n    return x\n```\n\nafter"
    out = norm(raw)
    assert "def f():\n    x  =  1\n\n\n    return x" in out


def test_tables_are_not_reflowed() -> None:
    raw = "| a | b |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |"
    assert norm(raw) == raw.replace("|---|---|", "|---|---|")


def test_table_without_leading_pipe_survives() -> None:
    raw = "a | b\n--|--\n1 | 2"
    assert norm(raw) == "a | b\n--|--\n1 | 2"


def test_list_items_stay_on_their_own_lines_and_wrapped_items_join() -> None:
    raw = "- first item that wraps\n  onto a second line\n- second item\n  - nested item"
    assert norm(raw) == "- first item that wraps onto a second line\n- second item\n  - nested item"


def test_thematic_breaks_dropped() -> None:
    assert norm("above\n\n---\n\nbelow") == "above\n\nbelow"


def test_a_raised_ordinal_the_parser_split_off_is_joined_back() -> None:
    # PDFs set "3rd" with a raised "rd"; parsers often emit it as a separate word, so "3rd March" was never found
    assert norm("The consultation ended on 3 rd March 2026.") == "The consultation ended on 3rd March 2026."
    assert norm("the 21 st century, the 2 nd and 11 th and 112 th items") == \
        "the 21st century, the 2nd and 11th and 112th items"


def test_a_number_and_a_word_that_only_look_like_an_ordinal_are_left_alone() -> None:
    assert norm("Meet at 5 st Main.") == "Meet at 5 st Main."  # wrong suffix for 5: an address, not "5th"
    assert norm("version 1.3 rd release") == "version 1.3 rd release"  # part of a decimal
    assert norm("run `echo 3 rd` here") == "run `echo 3 rd` here"  # inline code is never touched
    assert norm("on 3 rd May", join_ordinals=False) == "on 3 rd May"


def test_headings_and_quotes_kept_separate() -> None:
    raw = "# Title\nbody line one\nbody line two\n\n> quoted\n> text"
    assert norm(raw) == "# Title\n\nbody line one body line two\n\n> quoted\n> text"


@settings(max_examples=scale(150), suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(
    st.lists(
        st.one_of(
            st.text(alphabet="abc def.\n-|#>`*", min_size=0, max_size=60),
            st.sampled_from(["# Head", "- item", "| a | b |\n|---|---|\n| 1 | 2 |", "```\ncode\n```"]),
        ),
        max_size=12,
    )
)
def test_normalization_is_idempotent(parts: list[str]) -> None:
    once = norm("\n\n".join(parts))
    assert norm(once) == once


def test_a_parsers_icon_description_standing_alone_is_dropped_and_other_captions_are_kept() -> None:
    # LlamaParse on the Canada budget (2026-12): 198 such lines, worded differently on each read
    md = ("# Benefits\n\nicon: row of seven person figures, the last three highlighted in light blue\n\n"
          "icon: maple leaf Budget 2026 proposes to enhance this benefit.\n\nlogo: PEPSICO\n\n"
          "map: Map of Canada showing Build Canada Homes investments by province\n\nicon: Emergency shelter\n\n"
          "icon: house\n")
    text = normalize_markdown(md).text
    assert "person figures" not in text and "icon: house" not in text
    assert "icon: maple leaf Budget 2026 proposes" in text  # glued to a sentence: kept whole
    assert "logo: PEPSICO" in text and "map: Map of Canada" in text and "icon: Emergency shelter" in text  # a label
    assert "icon: house" in normalize_markdown(md, NormalizeConfig(drop_icon_captions=False)).text
    assert repr(NormalizeConfig()) == repr(NormalizeConfig(drop_icon_captions=False))  # not part of the version
