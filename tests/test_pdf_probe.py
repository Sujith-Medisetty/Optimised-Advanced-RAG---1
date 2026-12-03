from __future__ import annotations

from pathlib import Path

from pypdf import PdfWriter

from rag.discovery.scanner import PdfProbe, probe_pdf


def _blank_pdf(path: Path, pages: int) -> Path:
    w = PdfWriter()
    for _ in range(pages):
        w.add_blank_page(width=200, height=200)
    with path.open("wb") as f:
        w.write(f)
    return path


def test_all_blank_pdf_is_flagged_as_no_text_layer(tmp_path: Path) -> None:
    probe = probe_pdf(_blank_pdf(tmp_path / "scan.pdf", 12))
    assert probe is not None
    assert probe.sampled == 7 and probe.pages_with_text == 0
    assert not probe.has_text_layer


def test_probe_samples_across_the_document_not_just_the_front() -> None:
    # A book with blank front matter (3 blanks of 7 samples) must still count as having text.
    probe = PdfProbe(pages=1300, sampled=7, pages_with_text=4, avg_chars_per_page=1007.0)
    assert probe.has_text_layer
    assert probe.est_tokens == int(1007.0 * 1300 / 4)


def test_minority_text_pages_is_treated_as_scanned() -> None:
    probe = PdfProbe(pages=100, sampled=7, pages_with_text=3, avg_chars_per_page=400.0)
    assert not probe.has_text_layer


def test_unreadable_pdf_returns_none(tmp_path: Path) -> None:
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf")
    assert probe_pdf(bad) is None
