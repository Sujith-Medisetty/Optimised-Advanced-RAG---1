"""Phase 0 discovery: walk SOURCE_PATHS, classify, hash, detect duplicates and scanned PDFs,
estimate tokens and embedding cost. Streaming and memory-bounded (works for 1 TB trees)."""

from __future__ import annotations

import hashlib
import os
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pathspec

from rag.discovery.classify import TOKENS_PER_BYTE, classify

# Directory names never descended into. Files inside are not indexed, but this is a
# deliberate, documented default (overridable via .ragignore negation is future work).
DEFAULT_IGNORE_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "env", "site-packages", "node_modules",
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", ".idea",
    ".vscode", "build", "dist", ".eggs", ".cache",
}
DEFAULT_IGNORE_FILES = {".DS_Store"}
CHUNK = 1 << 20


@dataclass
class FileRecord:
    path: str
    kind: str
    ext: str
    size: int
    mtime_ns: int
    content_hash: str | None = None
    repo_root: str | None = None
    status: str = "discovered"  # discovered | metadata_only | needs_ocr
    status_detail: str | None = None
    est_tokens: int = 0


@dataclass
class Report:
    roots: list[str]
    total_files: int = 0
    total_bytes: int = 0
    by_kind: dict[str, dict[str, int]] = field(default_factory=dict)
    by_ext: dict[str, int] = field(default_factory=dict)
    repos: list[str] = field(default_factory=list)
    duplicate_groups: int = 0
    duplicate_files: int = 0
    duplicate_bytes: int = 0
    needs_ocr: list[str] = field(default_factory=list)
    unreadable: list[str] = field(default_factory=list)
    largest: list[tuple[str, int]] = field(default_factory=list)
    est_tokens: int = 0
    est_tokens_deduped: int = 0
    est_embed_cost_usd: float = 0.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class PdfProbe:
    pages: int
    sampled: int
    pages_with_text: int
    avg_chars_per_page: float  # over ALL sampled pages, blanks included

    @property
    def has_text_layer(self) -> bool:
        # Majority of sampled pages carry text. Blank covers/plates must not condemn a book.
        return self.sampled > 0 and self.pages_with_text / self.sampled >= 0.5

    @property
    def est_tokens(self) -> int:
        return int(self.avg_chars_per_page * self.pages / 4)


def probe_pdf(path: Path, sample_pages: int = 7) -> PdfProbe | None:
    """Sample pages spread across the whole document (not just the first few)."""
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        n = len(reader.pages)
        if n == 0:
            return PdfProbe(0, 0, 0, 0.0)
        k = min(n, sample_pages)
        idx = sorted({round(i * (n - 1) / max(k - 1, 1)) for i in range(k)})
        lengths = [len((reader.pages[i].extract_text() or "").strip()) for i in idx]
        return PdfProbe(n, len(idx), sum(1 for c in lengths if c >= 50), sum(lengths) / len(idx))
    except Exception:
        return None


def _load_ignore(ragignore: Path | None) -> pathspec.GitIgnoreSpec | None:
    if ragignore and ragignore.is_file():
        return pathspec.GitIgnoreSpec.from_lines(ragignore.read_text().splitlines())
    return None


def walk(
    roots: list[Path], ragignore: Path | None = None, errors: list[Path] | None = None
) -> Iterator[FileRecord]:
    """Every file under each root (a root may also be a single file). Paths that could not be read are added
    to `errors`, so callers never mistake "unreadable" for "deleted"."""
    spec = _load_ignore(ragignore)
    for root in roots:
        root = root.expanduser().resolve()
        if root.is_file():
            repo = next((str(p) for p in root.parents if (p / ".git").exists()), None)
            yield _record(root, root.stat(), repo)
        elif root.is_dir():
            yield from _walk_dir(root, root, spec, None, errors)


def _record(path: Path, st: os.stat_result, repo_root: str | None) -> FileRecord:
    kind, _ = classify(path)
    return FileRecord(
        path=str(path), kind=kind, ext=path.suffix.lower(), size=st.st_size, mtime_ns=st.st_mtime_ns,
        repo_root=repo_root, status="metadata_only" if kind == "excluded" else "discovered",
    )


def _walk_dir(
    root: Path, current: Path, spec: pathspec.GitIgnoreSpec | None, repo_root: str | None,
    errors: list[Path] | None,
) -> Iterator[FileRecord]:
    if repo_root is None and (current / ".git").exists():
        repo_root = str(current)
    try:
        entries = sorted(os.scandir(current), key=lambda e: e.name)
    except OSError:
        if errors is not None:
            errors.append(current)
        return
    for e in entries:
        p = Path(e.path)
        rel = p.relative_to(root).as_posix()
        try:
            if e.is_symlink():
                continue  # avoid loops and double counting
            if e.is_dir(follow_symlinks=False):
                if e.name in DEFAULT_IGNORE_DIRS or (spec and spec.match_file(rel + "/")):
                    continue
                yield from _walk_dir(root, p, spec, repo_root, errors)
            elif e.is_file(follow_symlinks=False):
                if e.name in DEFAULT_IGNORE_FILES or (spec and spec.match_file(rel)):
                    continue
                yield _record(p, e.stat(follow_symlinks=False), repo_root)
        except OSError:
            if errors is not None:
                errors.append(p)
            continue


def build_report(
    roots: list[Path],
    price_per_mtok: float = 0.12,
    ragignore: Path | None = None,
    do_hash: bool = True,
    probe_pdfs: bool = True,
) -> tuple[Report, list[FileRecord]]:
    report = Report(roots=[str(r) for r in roots])
    records: list[FileRecord] = []
    kind_files: Counter[str] = Counter()
    kind_bytes: Counter[str] = Counter()
    ext_count: Counter[str] = Counter()
    repos: set[str] = set()
    by_size: dict[int, list[FileRecord]] = defaultdict(list)

    for rec in walk(roots, ragignore):
        _, est_class = classify(Path(rec.path))
        if rec.kind != "excluded":
            rec.est_tokens = int(rec.size * TOKENS_PER_BYTE.get(est_class, 0.1))
            if rec.ext == ".pdf" and probe_pdfs:
                probe = probe_pdf(Path(rec.path))
                if probe is None:
                    report.unreadable.append(rec.path)
                elif not probe.has_text_layer:
                    rec.status, rec.est_tokens = "needs_ocr", 0
                    rec.status_detail = (
                        f"{probe.pages_with_text}/{probe.sampled} sampled pages have text"
                    )
                    report.needs_ocr.append(rec.path)
                else:
                    # Page-count based estimate beats a bytes heuristic (scans are mostly images).
                    rec.est_tokens = probe.est_tokens
        records.append(rec)
        kind_files[rec.kind] += 1
        kind_bytes[rec.kind] += rec.size
        ext_count[rec.ext or "(none)"] += 1
        if rec.repo_root:
            repos.add(rec.repo_root)
        by_size[rec.size].append(rec)
        report.total_files += 1
        report.total_bytes += rec.size

    # Exact duplicates: hash only files that share a size (cheap pre-filter).
    hash_counts: Counter[str] = Counter()
    dup_tokens = 0
    if do_hash:
        for size, group in by_size.items():
            if len(group) < 2 or size == 0:
                continue
            for rec in group:
                try:
                    rec.content_hash = sha256_file(Path(rec.path))
                except OSError:
                    report.unreadable.append(rec.path)
                    continue
                hash_counts[rec.content_hash] += 1
                if hash_counts[rec.content_hash] > 1:  # every copy after the first
                    report.duplicate_files += 1
                    report.duplicate_bytes += rec.size
                    dup_tokens += rec.est_tokens
        report.duplicate_groups = sum(1 for c in hash_counts.values() if c > 1)

    report.by_kind = {k: {"files": kind_files[k], "bytes": kind_bytes[k]} for k in kind_files}
    report.by_ext = dict(ext_count.most_common(25))
    report.repos = sorted(repos)
    report.largest = sorted(((r.path, r.size) for r in records), key=lambda t: -t[1])[:10]
    report.est_tokens = sum(r.est_tokens for r in records)
    report.est_tokens_deduped = report.est_tokens - dup_tokens
    report.est_embed_cost_usd = round(report.est_tokens_deduped / 1e6 * price_per_mtok, 2)
    return report, records


def report_to_dict(report: Report) -> dict[str, Any]:
    return asdict(report)
