"""What the workspace contains and how each kind of content is processed (shown on the Sources and Pipeline pages)."""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path
from typing import Any

from rag.code.nav import CodeError, CodeNavigator

LANGUAGES = {
    ".py": "Python", ".ts": "TypeScript", ".tsx": "TypeScript", ".js": "JavaScript", ".jsx": "JavaScript",
    ".java": "Java", ".kt": "Kotlin", ".go": "Go", ".rs": "Rust", ".rb": "Ruby", ".php": "PHP", ".cs": "C#",
    ".c": "C", ".h": "C", ".cpp": "C++", ".swift": "Swift", ".sql": "SQL", ".sh": "Shell", ".md": "Markdown",
    ".json": "JSON", ".yml": "YAML", ".yaml": "YAML", ".toml": "TOML", ".html": "HTML", ".css": "CSS",
}
CACHE_SECONDS = 120.0


class CodeOverview:
    """File counts per code repository, cached because walking a big repository takes a moment."""

    def __init__(self) -> None:
        self._cache: tuple[float, list[dict[str, Any]]] | None = None

    def repos(self, nav: CodeNavigator) -> list[dict[str, Any]]:
        if self._cache and time.monotonic() - self._cache[0] < CACHE_SECONDS:
            return self._cache[1]
        out = [scan_repo(nav, root) for root in nav.roots]
        self._cache = (time.monotonic(), out)
        return out


def scan_repo(nav: CodeNavigator, root: Path) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    files = 0
    truncated = False
    try:
        for p in nav.walk(root):
            files += 1
            counts[LANGUAGES.get(p.suffix.lower(), "Other")] += 1
    except CodeError:
        truncated = True
    langs = [{"name": n, "files": c} for n, c in counts.most_common(6)]
    return {"name": root.name, "files": files, "truncated": truncated, "languages": langs}


# What happens to each kind of content. The Pipeline page shows this next to the real runs.
BLUEPRINT: list[dict[str, Any]] = [
    {"kind": "document", "title": "Documents", "subtitle": "PDF, Word, PowerPoint, Markdown, text, HTML",
     "indexed": True, "stages": [
         {"key": "upload", "label": "Upload", "what": "The file is saved under your account's folder with a safe name and a size limit."},
         {"key": "fingerprint", "label": "Fingerprint", "what": "A SHA-256 hash of the bytes. If it matches the last version, nothing else runs."},
         {"key": "parse", "label": "Parse to Markdown", "what": "LlamaParse (on the uploader's own key) turns PDF, Word, PowerPoint and HTML files into Markdown with headings and pages. Markdown and text files are read directly."},
         {"key": "redact", "label": "Scan for secrets", "what": "Keys, passwords and tokens are found and replaced before anything is stored or embedded."},
         {"key": "chunk", "label": "Split into chunks", "what": "Plain code, no model: sections are hard walls, chunks are 300-800 tokens, tables and code blocks stay whole."},
         {"key": "diff", "label": "Diff against last version", "what": "Each chunk's hash is compared with the old version: kept, added or removed. Only added chunks cost anything."},
         {"key": "embed", "label": "Embed changed chunks", "what": "Only new or changed chunks go to the embedding model. Unchanged ones reuse the cached vector."},
         {"key": "index", "label": "Write to index", "what": "Vectors and keyword data are written to Qdrant, chunk text and hashes to the manifest."},
     ]},
    {"kind": "table", "title": "Tables", "subtitle": "CSV, TSV, Excel",
     "indexed": True, "stages": [
         {"key": "upload", "label": "Upload", "what": "Saved like any file."},
         {"key": "fingerprint", "label": "Fingerprint", "what": "Hash of the file; unchanged files are skipped."},
         {"key": "parse", "label": "Profile the table", "what": "Columns, types, ranges and sample rows are read (small files streamed; big CSVs converted to Parquet by DuckDB)."},
         {"key": "redact", "label": "Scan for secrets", "what": "Cell by cell for small files, per column for big ones."},
         {"key": "chunk", "label": "Summarise into chunks", "what": "Only a summary is indexed (columns, stats, sample rows), never every row."},
         {"key": "diff", "label": "Diff against last version", "what": "Same diff as documents."},
         {"key": "embed", "label": "Embed changed chunks", "what": "Only the summary chunks that changed."},
         {"key": "index", "label": "Write to index", "what": "The summary becomes searchable. Exact answers come from SQL over the file at question time."},
     ]},
    {"kind": "code", "title": "Source code", "subtitle": "Any language, any repository",
     "indexed": False, "stages": [
         {"key": "discover", "label": "Find files", "what": "glob_files walks the repository live, skipping build folders, symlinks and secret files."},
         {"key": "search", "label": "Search text", "what": "grep_code runs a regular-expression search in a separate process with a deadline."},
         {"key": "read", "label": "Read lines", "what": "read_code returns only the lines needed, with secrets redacted."},
     ]},
]
