"""File classification by extension. Only doc and data kinds are indexed; the rest get a metadata-only record."""

from __future__ import annotations

from pathlib import Path

CODE_PYTHON = {".py", ".pyi"}
DOC = {".pdf", ".docx", ".pptx", ".html", ".htm", ".md", ".markdown", ".rst", ".txt"}
DATA = {".csv", ".tsv", ".xlsx", ".xls"}
TABLES = (".csv", ".tsv", ".xlsx")  # the data files the table tools read (an old .xls is converted to .xlsx at upload)
CONFIG = {".json", ".yaml", ".yml", ".toml", ".ini", ".cfg"}
# Other source code: recognised so it can be left out (code files are never indexed).
CODE_OTHER = {
    ".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".java", ".kt", ".scala", ".go", ".rs", ".c", ".h", ".cc",
    ".cpp", ".hpp", ".cs", ".rb", ".php", ".swift", ".sql", ".sh", ".bash", ".zsh", ".tf", ".proto", ".vue",
}
# Text files identified by name (no useful extension).
CONFIG_NAMES = {
    "makefile", "dockerfile", ".gitignore", ".dockerignore", ".gitattributes", ".editorconfig",
    ".env.example", "license", "licence", "notice", "codeowners", "procfile",
}

# Rough extractable-text yield (tokens per byte) for the discovery estimate.
# Plain text ~ 1 token / 4 bytes. Binary containers hold far less text per byte.
TOKENS_PER_BYTE = {  # only documents and tables are estimated: code and config files are never indexed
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
