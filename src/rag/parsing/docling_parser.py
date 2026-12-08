"""Docling adapter (local, free). Heavy dependencies are imported lazily, so the rest of the system
works without Docling installed. Install with:  uv pip install -e ".[docling]"

Checked with Docling 2.156 on small digital PDF, Word and HTML files. OCR of scanned pages and large or
complex layouts have not been checked: look at `rag chunks FILE` on your own documents.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import re
import threading
from pathlib import Path
from typing import Any

from rag.interfaces import ParsedDocument, ParserError

SUPPORTED = {".pdf", ".docx", ".pptx", ".xlsx", ".html", ".htm"}


def _accelerator_class() -> Any:
    """AcceleratorOptions lives in different modules across Docling releases."""
    for module in ("docling.datamodel.accelerator_options", "docling.datamodel.pipeline_options"):
        try:
            found = getattr(importlib.import_module(module), "AcceleratorOptions", None)
        except ImportError:
            continue
        if found is not None:
            return found
    return None


_MARK = re.compile("\ue000(\\d+)\ue001")
_SENTENCE_GAP = re.compile(r"[.!?][\"')\]”’]*\s+")
_LINE_PREFIX = re.compile(r"^(\s*(?:#{1,6}\s+|[-*+]\s+|\d+\.\s+|>\s*)?)$")


def _mark_pages(document: Any) -> None:
    """Write a marker into the document wherever a new page starts. Docling can merge many pages of text into one
    item, but records which characters came from which page. A marker inside running text is moved forward to the
    next sentence end, so no sentence is cut: a sentence belongs to the page it starts on."""
    current = 1
    for item, _level in document.iterate_items():
        provs = getattr(item, "prov", None)
        if not provs:
            continue
        cells = getattr(getattr(item, "data", None), "table_cells", None)
        holder = item if isinstance(getattr(item, "text", None), str) else (cells[0] if cells else None)
        if holder is None:
            continue
        if holder is not item:
            current = _mark_table(cells, provs, current)
            continue
        text: str = holder.text
        inserts: list[tuple[int, int]] = []
        floor = 0
        for prov in provs:
            if prov.page_no <= current:
                continue
            current = prov.page_no
            start = prov.charspan[0] if holder is item else 0
            if start > 0:
                gap = _SENTENCE_GAP.search(text, max(floor, start - 1))
                start = gap.end() if gap else min(start, len(text))
            floor = max(floor, min(start, len(text)))
            inserts.append((floor, current))
        for position, page in reversed(inserts):
            text = f"{text[:position]}\ue000{page}\ue001{text[position:]}"
        if inserts:
            holder.text = text


def _mark_table(cells: Any, provs: Any, current: int) -> int:
    """A table is cited from the page it starts on: its first page goes before the table, and the later pages
    before its last row (Docling does not say which row is on which page), so the table reaches its last page
    without moving its first rows there. Returns the last page seen."""
    pages: list[int] = sorted({int(p.page_no) for p in provs if p.page_no > current})
    if not pages:
        return current
    def row(cell: Any) -> int:
        return getattr(cell, "start_row_offset_idx", 0) or 0

    first = cells[0]
    first.text = f"\ue000{pages[0]}\ue001{first.text}"
    last_row = max(row(c) for c in cells)
    if len(pages) == 1 or last_row <= row(first):
        return pages[0]  # a one-row table stays on its first page; the next item marks its own page
    cell = min((c for c in cells if row(c) == last_row), key=lambda c: getattr(c, "start_col_offset_idx", 0) or 0)
    cell.text = "".join(f"\ue000{p}\ue001" for p in pages[1:]) + cell.text
    return pages[-1]


def _page_comments(markdown: str) -> str:
    """Turn the markers into `<!-- Page N -->` lines, which the normalizer reads."""
    out: list[str] = []
    for line in markdown.split("\n"):
        pieces = _MARK.split(line)
        head = pieces[0]
        for page, rest in zip(pieces[1::2], pieces[2::2], strict=True):
            if _LINE_PREFIX.match(head) or head.lstrip().startswith("|"):  # keep headings and tables whole
                out.append(f"<!-- Page {page} -->")
                head += rest
            else:
                out.extend([head.rstrip(), "", f"<!-- Page {page} -->", ""])
                head = rest
        out.append(head)
    return "\n".join(out)


class DoclingParser:
    name = "docling"

    def __init__(
        self,
        do_ocr: bool = False,
        do_table_structure: bool = True,
        device: str = "auto",
        num_threads: int = 4,
        force_full_ocr: bool = False,
    ) -> None:
        self._full_ocr = force_full_ocr
        self._do_ocr = do_ocr
        self._do_tables = do_table_structure
        self._device = device
        self._threads = num_threads
        self._converter: Any = None
        self._lock = threading.Lock()  # one conversion at a time per process (the models are not thread-safe)
        try:
            lib = importlib.metadata.version("docling")
        except importlib.metadata.PackageNotFoundError:
            lib = "not-installed"
        # Every setting that changes output is part of the version, so changing config re-parses.
        self.version = f"{lib}|ocr={int(do_ocr)}|full={int(force_full_ocr)}|tables={int(do_table_structure)}|pages=2"

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in SUPPORTED

    def _get_converter(self) -> Any:
        if self._converter is not None:
            return self._converter
        try:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.document_converter import DocumentConverter, PdfFormatOption
        except ImportError as exc:
            raise ParserError(
                "Docling is not installed. Run: uv pip install -e '.[docling]'"
            ) from exc

        opts = PdfPipelineOptions()
        opts.do_ocr = self._do_ocr or self._full_ocr
        if self._full_ocr:  # read every page as an image: for PDFs whose text layer is damaged (slow)
            opts.ocr_options.force_full_page_ocr = True
        opts.do_table_structure = self._do_tables
        accelerator_cls = _accelerator_class()
        if accelerator_cls is not None:
            opts.accelerator_options = accelerator_cls(num_threads=self._threads, device=self._device)
        self._converter = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
        )
        return self._converter

    def parse(self, path: Path) -> ParsedDocument:
        try:
            with self._lock:
                converter = self._get_converter()
                result = converter.convert(str(path))
            _mark_pages(result.document)
            markdown = _page_comments(result.document.export_to_markdown())
            pages = len(getattr(result.document, "pages", {}) or {}) or None
        except ParserError:
            raise
        except Exception as exc:  # Docling raises many exception types
            raise ParserError(f"docling failed on {path.name}: {exc}") from exc
        return ParsedDocument(markdown, self.name, self.version, pages=pages)
