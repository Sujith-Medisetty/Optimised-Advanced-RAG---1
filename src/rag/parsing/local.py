"""The free reader for a file that holds a secret, when the workspace rule is *redact*: the file is not sent to the paid
parser (security/secrets.py refuses that), so its own text is read here instead and the secrets are then masked like
in any other text. Plainer than the paid parser: a PDF gives its text layer page by page (no table structure, no
headings from layout, nothing from scanned pages), Word, PowerPoint and Excel give their words, HTML its text. Never
sent anywhere. The secret check before a paid parser reads files the same way (`readable_text`)."""

from __future__ import annotations

import html
import re
import zipfile
from pathlib import Path

from rag.interfaces import ParsedDocument, ParserError

SUPPORTED = {".pdf", ".docx", ".pptx", ".xlsx", ".html", ".htm"}
_BLOCK_END = re.compile(r"</(?:w:p|a:p|row|si)>")  # paragraph ends in Word / PowerPoint, rows and strings in Excel
_HTML_SKIP = re.compile(r"<(script|style)\b.*?</\1>", re.S | re.I)
_HTML_BREAK = re.compile(r"<(?:br|/p|/div|/li|/tr|/h[1-6]|/table)\b[^>]*>", re.I)
_TAG = re.compile(r"<[^>]+>")


def pdf_pages(path: Path) -> list[str]:
    from pypdf import PdfReader

    return [page.extract_text() or "" for page in PdfReader(str(path)).pages]


def readable_text(path: Path) -> str:
    """Best-effort local text of a file, without any external parser."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        return "\n".join(pdf_pages(path))
    if ext in (".docx", ".pptx", ".xlsx"):
        with zipfile.ZipFile(path) as z:
            xml = "\n".join(z.read(n).decode("utf-8", errors="replace") for n in z.namelist() if n.endswith(".xml"))
        return html.unescape(_TAG.sub("", _BLOCK_END.sub("\n", xml)))
    return path.read_text(encoding="utf-8", errors="replace")


def _html_text(raw: str) -> str:
    text = html.unescape(_TAG.sub("", _HTML_BREAK.sub("\n", _HTML_SKIP.sub("", raw))))
    return "\n".join(line.strip() for line in text.split("\n"))


class LocalTextParser:
    name = "local"
    version = "1"

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in SUPPORTED

    def parse(self, path: Path) -> ParsedDocument:
        try:
            if path.suffix.lower() == ".pdf":
                pages = pdf_pages(path)  # form-feed lines between pages: the pipeline reads them as page breaks
                return ParsedDocument("\n\f\n".join(p.strip("\n") for p in pages), self.name, self.version,
                                      pages=len(pages))
            text = readable_text(path)
            if path.suffix.lower() in (".html", ".htm"):
                text = _html_text(text)
            return ParsedDocument(text, self.name, self.version)
        except Exception as exc:  # pypdf and zipfile raise many types for a damaged file
            raise ParserError(f"{path.name} could not be read on this machine ({type(exc).__name__})") from exc
