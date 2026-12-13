"""Parse cache: the same bytes are never parsed twice by the same parser configuration.

Key = sha256(file content hash | parser name | parser version). The parser version includes every
setting that changes its output, so changing config (OCR on, a different Azure model, ...) produces a new
key and a deliberate re-parse. Writes are atomic (temp file + rename).

Known limitation: lookup is by the *primary* parser for the file. If that parser failed last time and a
fallback produced the result, the primary is tried again next time (so quality can recover).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

from rag.discovery.scanner import sha256_file
from rag.interfaces import ParsedDocument
from rag.parsing.router import ParserRouter


class ParseCache:
    def __init__(self, root: Path) -> None:
        self._root = root
        root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(file_hash: str, parser: str, version: str) -> str:
        return hashlib.sha256(f"{file_hash}|{parser}|{version}".encode()).hexdigest()

    def _paths(self, key: str) -> tuple[Path, Path]:
        sub = self._root / key[:2]
        return sub / f"{key}.md", sub / f"{key}.json"

    def get(self, file_hash: str, parser: str, version: str) -> ParsedDocument | None:
        md_path, meta_path = self._paths(self.key(file_hash, parser, version))
        if not (md_path.is_file() and meta_path.is_file()):
            return None
        meta = json.loads(meta_path.read_text())
        return ParsedDocument(
            markdown=md_path.read_text(encoding="utf-8"),
            parser=meta["parser"],
            parser_version=meta["parser_version"],
            pages=meta.get("pages"),
            meta=meta.get("meta", {}),
        )

    def check_path(self, file_hash: str, parser: str, version: str) -> Path:
        """Where the parse-quality check of this reading is kept (rag.eval.parse_check): beside the reading, so it is
        deleted with it."""
        return self._paths(self.key(file_hash, parser, version))[0].with_suffix(".check")

    def write(self, target: Path, text: str) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        self._atomic_write(target, text)

    def put(self, file_hash: str, doc: ParsedDocument) -> None:
        md_path, meta_path = self._paths(self.key(file_hash, doc.parser, doc.parser_version))
        md_path.parent.mkdir(parents=True, exist_ok=True)
        self._atomic_write(md_path, doc.markdown)
        self._atomic_write(
            meta_path,
            json.dumps({"parser": doc.parser, "parser_version": doc.parser_version,
                        "pages": doc.pages, "meta": doc.meta, "file_hash": file_hash}),
        )

    def forget(self, file_hash: str, parser: str = "", version: str = "") -> int:
        """Delete every cached reading of this file (the parsed text is a copy of its content). Returns how many."""
        paths = {self._paths(self.key(file_hash, parser, version))} if parser else set()
        for meta_path in self._root.glob("*/*.json"):  # readings made by other parser versions name their file
            try:
                if json.loads(meta_path.read_text()).get("file_hash") == file_hash:
                    paths.add((meta_path.with_suffix(".md"), meta_path))
            except (OSError, ValueError):
                continue
        gone = 0
        for md_path, meta_path in paths:
            for p in (md_path, meta_path, md_path.with_suffix(".check")):
                if p.exists():
                    p.unlink(missing_ok=True)
                    gone += p is md_path
        return gone

    @staticmethod
    def _atomic_write(target: Path, text: str) -> None:
        fd, tmp = tempfile.mkstemp(dir=target.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
            os.replace(tmp, target)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise


def parse_with_cache(
    router: ParserRouter, cache: ParseCache, path: Path, file_hash: str | None = None
) -> tuple[ParsedDocument, bool]:
    """Return (document, cache_hit). Parses via the router only on a cache miss."""
    file_hash = file_hash or sha256_file(path)
    decision = router.decide(path)
    if decision.chain:
        primary = decision.chain[0]
        hit = cache.get(file_hash, primary, router.parser_version(primary))
        if hit is not None:
            return hit, True
    doc = router.parse(path, decision)
    if doc.markdown.strip() or doc.parser == "plain":  # an empty conversion is retried, not remembered
        cache.put(file_hash, doc)
    return doc, False
