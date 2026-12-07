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
     "indexed": True, "summary": "Every passage of the text is indexed, so a question is answered by finding and quoting passages.",
     "stages": [
         {"key": "upload", "label": "Upload", "what": "The file is saved under your account's folder with a safe name and a size limit."},
         {"key": "fingerprint", "label": "Fingerprint", "what": "A SHA-256 hash of the bytes. If it matches the last version, nothing else runs."},
         {"key": "parse", "label": "Parse to Markdown", "what": "LlamaParse (on the uploader's own key) turns PDF, Word, PowerPoint and HTML files into Markdown with headings and page numbers; the result is cached by file hash, so a re-read costs nothing. Markdown and text files are read directly."},
         {"key": "redact", "label": "Scan for secrets", "what": "Keys, passwords and tokens are found and replaced before anything is stored or embedded."},
         {"key": "chunk", "label": "Split into chunks", "what": "Plain code, no model: sections are hard walls, chunks aim for 500 tokens (120-800). Tables from PDFs become row-per-line tables and are split between rows with their header repeated."},
         {"key": "diff", "label": "Diff against last version", "what": "Each chunk's hash is compared with the old version: kept, added or removed. Only added chunks cost anything."},
         {"key": "embed", "label": "Embed changed chunks", "what": "Only new or changed chunks go to the embedding model. Unchanged ones reuse the cached vector."},
         {"key": "index", "label": "Write to index", "what": "Vectors and keyword data are written to Qdrant, chunk text and hashes to the manifest."},
     ],
     "ask": [
         {"key": "search", "label": "Search", "what": "search_docs runs a keyword search and a meaning search together, merges them, and a reranker orders the result."},
         {"key": "read", "label": "Read the passages", "what": "The assistant reads the best passages (read_section or get_chunk_context for more around one)."},
         {"key": "cite", "label": "Answer with quotes", "what": "Each claim cites a passage; the page and the matching sentences are shown."},
     ]},
    {"kind": "table", "title": "Tables", "subtitle": "CSV, TSV, Excel",
     "indexed": True, "summary": "The rows are never indexed or embedded. Only a short summary is, so a question finds the right file; the numbers come from SQL over the whole file.",
     "stages": [
         {"key": "upload", "label": "Upload", "what": "Saved like any file. No parser and no LlamaParse: a table is read locally and for free."},
         {"key": "fingerprint", "label": "Fingerprint", "what": "Hash of the file; unchanged files are skipped."},
         {"key": "parse", "label": "Profile the table", "what": "Columns, types, ranges and sample rows are read. CSV/TSV over 200 MB are converted to a Parquet cache by DuckDB; Excel is read with openpyxl, one summary per sheet (workbooks over 100 MB are refused)."},
         {"key": "redact", "label": "Scan for secrets", "what": "Cell by cell for small files, whole columns (named or looking like secrets) for big ones."},
         {"key": "chunk", "label": "Summarise into chunks", "what": "One short summary per file (per sheet for Excel): name, row count, columns with statistics and 5 sample rows. A few chunks even for 20 million rows."},
         {"key": "diff", "label": "Diff against last version", "what": "Same diff as documents: only a changed summary is embedded."},
         {"key": "embed", "label": "Embed changed chunks", "what": "Only the summary chunks that changed. The rows themselves are not embedded."},
         {"key": "index", "label": "Write to index", "what": "The summary becomes searchable, so a question can find the file."},
     ],
     "ask": [
         {"key": "search", "label": "Find the file", "what": "A search over the summaries tells the assistant which file and columns matter."},
         {"key": "describe", "label": "describe_table", "what": "Reads the exact column names and types from the file before any query is written."},
         {"key": "query", "label": "query_table / query_tables", "what": "Read-only SQL (DuckDB) over the whole file, or a join of several files. Own process, 10 s limit, 1.5 GB memory, at most 200 rows back."},
         {"key": "answer", "label": "Answer from the result", "what": "The numbers in the answer are the query's result, and the SQL is shown in the activity view."},
     ]},
    {"kind": "code", "title": "Source code", "subtitle": "Any language, any repository",
     "indexed": False, "stages": [
         {"key": "discover", "label": "Find files", "what": "glob_files walks the repository live, skipping build folders, symlinks and secret files."},
         {"key": "search", "label": "Search text", "what": "grep_code runs a regular-expression search in a separate process with a deadline."},
         {"key": "read", "label": "Read lines", "what": "read_code returns only the lines needed, with secrets redacted."},
     ]},
]
