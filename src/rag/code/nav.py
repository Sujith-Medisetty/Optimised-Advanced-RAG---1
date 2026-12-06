"""Live code navigation, the way a coding agent explores a repository: find files by pattern, search their text,
read only the lines needed, and ask where a Python symbol is defined or used. Nothing is chunked, embedded or
indexed, so the answers always reflect the files as they are right now (no re-indexing when code changes).

Safety rules enforced here:
  * confinement: only files under the configured code roots; `..`, absolute paths elsewhere and symlinks that
    leave a root are refused; symlinks are never followed while walking
  * sensitive files (.env, private keys, credential files) are invisible to every operation
  * bounded work: file count, file size, result counts, lines per read, and a hard deadline per text search
  * text search runs in a separate process (see grep_worker.py) so a hostile pattern cannot hang the server
  * secrets that still appear inside code are redacted from everything returned
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pathspec

from rag.code.pysymbols import FileSymbols, extract_symbols

IGNORE_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "env", "site-packages", "node_modules", "__pycache__", ".pytest_cache",
    ".mypy_cache", ".ruff_cache", ".tox", ".idea", ".vscode", "build", "dist", ".eggs", ".cache",
}
SENSITIVE_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".jks", ".keystore", ".kdbx", ".gpg", ".asc"}
SENSITIVE_NAMES = {".npmrc", ".pypirc", ".netrc", ".htpasswd", "credentials", "credentials.json", "secrets.json",
                   "secrets.yaml", "secrets.yml", "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519"}
SAFE_ENV_SUFFIXES = (".example", ".sample", ".template", ".dist")

MAX_FILE_BYTES = 2_000_000
MAX_READ_LINES = 400
MAX_PATTERN_CHARS = 500
MAX_WALK_FILES = 100_000
MAX_RESULTS = 500
SEARCH_TIMEOUT_S = 20.0
SYMBOL_BUDGET_S = 15.0
SYMBOL_CACHE_FILES = 5000
WORKER = Path(__file__).with_name("grep_worker.py")


def is_sensitive(path: Path) -> bool:
    name = path.name.lower()
    if name == ".env" or (name.startswith(".env.") and not name.endswith(SAFE_ENV_SUFFIXES)):
        return True
    return name in SENSITIVE_NAMES or path.suffix.lower() in SENSITIVE_SUFFIXES


@dataclass(frozen=True)
class DefHit:
    path: str
    name: str
    qualname: str
    kind: str
    start_line: int
    end_line: int
    signature: str
    doc: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RefHit:
    path: str
    name: str
    line: int
    context: str
    kind: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CodeError(Exception):
    """A refusal or limit the caller should see as a plain message."""


class CodeNavigator:
    def __init__(self, roots: Sequence[Path], redact: Callable[[str], str] | None = None,
                 search_timeout: float = SEARCH_TIMEOUT_S) -> None:
        self.roots = [Path(r).expanduser().resolve() for r in roots]
        self._redact = redact or (lambda s: s)
        self._timeout = search_timeout
        self._cache: OrderedDict[tuple[str, int, int], FileSymbols] = OrderedDict()
        self._lock = threading.Lock()

    # ---------------------------------------------------------------------------------- paths
    def _root_of(self, p: Path) -> Path | None:
        return next((r for r in self.roots if r == p or r in p.parents), None)

    def display(self, p: Path) -> str:
        root = self._root_of(p)
        if root is None:
            return str(p)
        return root.name if p == root else f"{root.name}/{p.relative_to(root).as_posix()}"

    def resolve(self, path: str) -> Path:
        """A file or folder under a code root, from an absolute path, `<root name>/<path>` or a path relative to
        a root. Raises CodeError for anything outside the roots or sensitive."""
        if not path or "\0" in path:
            raise CodeError("a path is required")
        raw = Path(path.replace("\\", "/"))
        candidates: list[Path] = []
        if raw.is_absolute():
            candidates.append(raw)
        else:
            for r in self.roots:
                if raw.parts and raw.parts[0] == r.name:
                    candidates.append(r.parent / raw)
                candidates.append(r / raw)
        for c in candidates:
            try:
                real = c.resolve(strict=True)  # follows symlinks: a link out of the root resolves outside it
            except (OSError, RuntimeError):
                continue
            if self._root_of(real) is None:
                continue
            if any(part in IGNORE_DIRS for part in real.relative_to(self._root_of(real) or real).parts[:-1]):
                continue
            if is_sensitive(real):
                continue
            return real
        raise CodeError(f"{path!r} is not a file or folder under the code roots")

    def walk(self, under: Path | None = None) -> Iterator[Path]:
        """Every regular, non-sensitive file under the roots (or under one folder), without following links."""
        starts = [under] if under is not None else self.roots
        count = 0
        for start in starts:
            if start.is_file():
                yield start
                continue
            for dirpath, dirnames, filenames in os.walk(start, followlinks=False):
                dirnames[:] = sorted(d for d in dirnames if d not in IGNORE_DIRS)
                for fn in sorted(filenames):
                    p = Path(dirpath, fn)
                    if p.is_symlink() or is_sensitive(p):
                        continue
                    count += 1
                    if count > MAX_WALK_FILES:
                        raise CodeError(f"more than {MAX_WALK_FILES} files: narrow the search with path_prefix")
                    yield p

    def _scope(self, path_prefix: str | None) -> Path | None:
        return self.resolve(path_prefix) if path_prefix else None

    # ---------------------------------------------------------------------------------- glob
    def glob(self, pattern: str, path_prefix: str | None = None, limit: int = 200) -> dict[str, Any]:
        """Files whose path matches a gitignore-style pattern (`*.py`, `src/**/test_*.py`, `Dockerfile`)."""
        if not pattern or len(pattern) > MAX_PATTERN_CHARS:
            raise CodeError("a pattern of at most 500 characters is required")
        limit = max(1, min(int(limit), MAX_RESULTS))
        spec = pathspec.GitIgnoreSpec.from_lines([pattern])
        base = self._scope(path_prefix)
        found: list[str] = []
        truncated = False
        for p in self.walk(base):
            root = self._root_of(p)
            if root is not None and spec.match_file(p.relative_to(base if base and base.is_dir() else root).as_posix()):
                if len(found) >= limit:
                    truncated = True
                    break
                found.append(self.display(p))
        return {"pattern": pattern, "files": found, "truncated": truncated}

    # ---------------------------------------------------------------------------------- grep
    def grep(self, pattern: str, path_prefix: str | None = None, glob: str | None = None, ignore_case: bool = False,
             fixed_string: bool = False, context_lines: int = 0, limit: int = 50,
             files_only: bool = False) -> dict[str, Any]:
        """Search file TEXT with a regular expression (or a plain string). Returns file, line and the line."""
        if not pattern or len(pattern) > MAX_PATTERN_CHARS:
            raise CodeError("a pattern of at most 500 characters is required")
        limit = max(1, min(int(limit), MAX_RESULTS))
        spec = pathspec.GitIgnoreSpec.from_lines([glob]) if glob else None
        base = self._scope(path_prefix)
        files: list[str] = []
        for p in self.walk(base):
            root = self._root_of(p)
            if root is None:
                continue
            rel_base = base if base and base.is_dir() else root
            if spec and not spec.match_file(p.relative_to(rel_base).as_posix()):
                continue
            files.append(str(p))
        request = {"pattern": pattern, "ignore_case": ignore_case, "fixed": fixed_string, "context": context_lines,
                   "max_matches": limit, "max_file_bytes": MAX_FILE_BYTES, "files_only": files_only, "files": files}
        try:
            proc = subprocess.run([sys.executable, "-I", str(WORKER)], input=json.dumps(request),  # noqa: S603
                                  capture_output=True, text=True, timeout=self._timeout, check=False)
        except subprocess.TimeoutExpired as exc:
            raise CodeError(f"the search took longer than {self._timeout:g}s and was stopped; use a simpler pattern "
                            "or narrow it with path_prefix / glob") from exc
        if proc.returncode != 0:
            raise CodeError(f"the search failed: {proc.stderr.strip()[-300:]}")
        out = json.loads(proc.stdout)
        if "error" in out:
            raise CodeError(out["error"])
        if files_only:
            return {"pattern": pattern, "files": [self.display(Path(p)) for p in out["files_with_matches"]],
                    "files_searched": out["files_searched"], "truncated": out["truncated"]}
        return {"pattern": pattern, "files_searched": out["files_searched"], "truncated": out["truncated"],
                "matches": [{"path": self.display(Path(m["path"])), "line": m["line"],
                             "text": self._redact(m["text"]),
                             "before": [self._redact(x) for x in m["before"]],
                             "after": [self._redact(x) for x in m["after"]]} for m in out["matches"]]}

    # ---------------------------------------------------------------------------------- read
    def read(self, path: str, start_line: int = 1, end_line: int = 200) -> dict[str, Any]:
        """Lines of a file (1-based, inclusive, at most 400), read live."""
        p = self.resolve(path)
        if not p.is_file():
            raise CodeError(f"{path!r} is a folder; use glob_files to list files")
        if p.stat().st_size > MAX_FILE_BYTES:
            raise CodeError(f"{path!r} is larger than {MAX_FILE_BYTES // 1_000_000} MB; use grep_code")
        raw = p.read_bytes()
        if b"\0" in raw[:8192]:
            raise CodeError(f"{path!r} is a binary file")
        lines = raw.decode("utf-8", errors="replace").split("\n")
        start = max(1, int(start_line))
        end = min(int(end_line), start + MAX_READ_LINES - 1)
        window = lines[start - 1:end]
        text = self._redact("\n".join(window))
        return {"path": self.display(p), "start_line": start, "end_line": start + len(window) - 1,
                "total_lines": len(lines), "truncated": end < min(int(end_line), len(lines)) or int(end_line) > end,
                "text": "\n".join(f"{start + i:>5}  {ln}" for i, ln in enumerate(text.split("\n")))}

    # ---------------------------------------------------------------------------------- symbols
    def _symbols(self, p: Path) -> FileSymbols | None:
        try:
            st = p.stat()
        except OSError:
            return None
        if st.st_size > MAX_FILE_BYTES:
            return None
        key = (str(p), st.st_mtime_ns, st.st_size)  # an edited file has a new key: never stale
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit
        try:
            fs = extract_symbols(p.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            return None
        with self._lock:
            self._cache[key] = fs
            while len(self._cache) > SYMBOL_CACHE_FILES:
                self._cache.popitem(last=False)
        return fs

    def _python_files(self, path_prefix: str | None) -> Iterator[Path]:
        for p in self.walk(self._scope(path_prefix)):
            if p.suffix == ".py":
                yield p

    def find_symbol(self, name: str, exact: bool = True, limit: int = 50,
                    path_prefix: str | None = None) -> tuple[list[DefHit], bool]:
        """Definitions of a Python function/class/method. `name` may be qualified ("PaymentService.refund")."""
        if not name or len(name) > 200:
            raise CodeError("a symbol name is required")
        limit = max(1, min(int(limit), MAX_RESULTS))
        needle = name.lower()
        hits: list[DefHit] = []
        deadline = time.monotonic() + SYMBOL_BUDGET_S
        for p in self._python_files(path_prefix):
            if time.monotonic() > deadline:
                return hits, True
            fs = self._symbols(p)
            for d in fs.defs if fs else ():
                ok = (d.name == name or d.qualname == name or d.qualname.endswith("." + name)) if exact else (
                    needle in d.name.lower() or needle in d.qualname.lower())
                if ok:
                    hits.append(DefHit(self.display(p), d.name, d.qualname, d.kind, d.start_line, d.end_line,
                                       self._redact(d.signature), self._redact(d.doc)))
                    if len(hits) >= limit:
                        return hits, True
        return hits, False

    def find_references(self, name: str, limit: int = 50, path_prefix: str | None = None) -> tuple[list[RefHit], bool]:
        """Where a name is called, read or imported in Python files. Matched by name, not by type."""
        if not name or len(name) > 200:
            raise CodeError("a symbol name is required")
        limit = max(1, min(int(limit), MAX_RESULTS))
        bare = name.rsplit(".", 1)[-1]
        hits: list[RefHit] = []
        deadline = time.monotonic() + SYMBOL_BUDGET_S
        for p in self._python_files(path_prefix):
            if time.monotonic() > deadline:
                return hits, True
            fs = self._symbols(p)
            for r in fs.refs if fs else ():
                if r.name == bare:
                    hits.append(RefHit(self.display(p), r.name, r.line, r.context, r.kind))
                    if len(hits) >= limit:
                        return hits, True
        return hits, False

    def outline(self, path: str) -> dict[str, Any]:
        p = self.resolve(path)
        if p.suffix != ".py" or not p.is_file():
            raise CodeError(f"{path!r} is not a Python file (use grep_code for other languages)")
        fs = self._symbols(p)
        if fs is None:
            raise CodeError(f"{path!r} could not be read")
        return {"path": self.display(p), "parsed": fs.parsed,
                "symbols": [DefHit(self.display(p), d.name, d.qualname, d.kind, d.start_line, d.end_line,
                                   self._redact(d.signature), self._redact(d.doc)).to_dict() for d in fs.defs]}
