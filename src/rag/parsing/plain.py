"""Reads text formats that are already text (Markdown, reStructuredText, plain text).

This is not a "conversion": there is nothing to extract. It exists so the pipeline has one shape
(file -> Markdown) for every input. It is free, instant, and never sent to an external service.
"""

from __future__ import annotations

from pathlib import Path

from rag.interfaces import ParsedDocument, ParserError

SUPPORTED = {".md", ".markdown", ".rst", ".txt"}


class PlainTextParser:
    name = "plain"
    version = "1"

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in SUPPORTED

    def parse(self, path: Path) -> ParsedDocument:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise ParserError(f"cannot read {path}: {exc}") from exc
        return ParsedDocument(text, self.name, self.version, pages=None)
