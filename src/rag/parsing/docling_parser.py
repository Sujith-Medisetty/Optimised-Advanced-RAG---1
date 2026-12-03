"""Docling adapter (local, free). Heavy dependencies are imported lazily, so the rest of the system
works without Docling installed. Install with:  uv pip install -e ".[docling]"

NOTE: written against Docling's documented public API but NOT yet exercised against the real library
in this repo. The first run on real files (see docs/PIPELINE.md, build step 1) should confirm the
option names below for the installed Docling version.
"""

from __future__ import annotations

import importlib
import importlib.metadata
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


class DoclingParser:
    name = "docling"

    def __init__(
        self,
        do_ocr: bool = False,
        do_table_structure: bool = True,
        device: str = "auto",
        num_threads: int = 4,
    ) -> None:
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
        self.version = f"{lib}|ocr={int(do_ocr)}|tables={int(do_table_structure)}"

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
        opts.do_ocr = self._do_ocr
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
            markdown = result.document.export_to_markdown()
            pages = len(getattr(result.document, "pages", {}) or {}) or None
        except ParserError:
            raise
        except Exception as exc:  # Docling raises many exception types
            raise ParserError(f"docling failed on {path.name}: {exc}") from exc
        return ParsedDocument(markdown, self.name, self.version, pages=pages)
