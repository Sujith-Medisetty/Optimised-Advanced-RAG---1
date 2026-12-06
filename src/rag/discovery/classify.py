"""File classification by extension. Excluded media/binaries still get a metadata-only record."""

from __future__ import annotations

from pathlib import Path

CODE_PYTHON = {".py", ".pyi"}
DOC = {".pdf", ".docx", ".pptx", ".html", ".htm", ".md", ".markdown", ".rst", ".txt", ".eml"}
DATA = {".csv", ".tsv", ".xlsx", ".xls"}
CONFIG = {".json", ".yaml", ".yml", ".toml", ".ini", ".cfg"}
# Other source code: searchable, split by lines (no symbol index; only Python has one).
CODE_OTHER = {
    ".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".java", ".kt", ".scala", ".go", ".rs", ".c", ".h", ".cc",
    ".cpp", ".hpp", ".cs", ".rb", ".php", ".swift", ".sql", ".sh", ".bash", ".zsh", ".tf", ".proto", ".vue",
}
# Text files identified by name (no useful extension).
CONFIG_NAMES = {
    "makefile", "dockerfile", ".gitignore", ".dockerignore", ".gitattributes", ".editorconfig",
    ".env.example", "license", "licence", "notice", "codeowners", "procfile",
}
EXCLUDED_MEDIA = {
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff", ".webp", ".svg", ".heic", ".ico",
    ".mp4", ".mov", ".avi", ".mkv", ".webm", ".mp3", ".wav", ".m4a", ".flac",
}

# Rough extractable-text yield (tokens per byte) for the discovery estimate.
# Plain text ~ 1 token / 4 bytes. Binary containers hold far less text per byte.
TOKENS_PER_BYTE = {
    "code_python": 0.25,
    "config": 0.25,
    "code_other": 0.25,
    "doc_text": 0.25,   # md, rst, txt, html, eml
    "doc_pdf": 0.05,
    "doc_office": 0.04,
    "data": 0.10,
}


def classify(path: Path) -> tuple[str, str]:
    """Return (kind, estimate_class). kind in code_python|code_other|doc|data|config|excluded."""
    ext = path.suffix.lower()
    if path.name.lower() in CONFIG_NAMES:
        return "config", "config"
    if ext in CODE_PYTHON:
        return "code_python", "code_python"
    if ext in CODE_OTHER:
        return "code_other", "code_other"
    if ext == ".pdf":
        return "doc", "doc_pdf"
    if ext in {".docx", ".pptx"}:
        return "doc", "doc_office"
    if ext in DOC:
        return "doc", "doc_text"
    if ext in DATA:
        return "data", "data"
    if ext in CONFIG:
        return "config", "config"
    return "excluded", "excluded"
