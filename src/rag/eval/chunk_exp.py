"""Chunk-size experiment (eval plan item 3): the same documents cut into smaller or bigger passages, each size in
its OWN copy of the index, then the same search-only test on each copy.

Each copy has its own folder (data/eval/chunk-exp/<size>/: passages database, embedding record, locks) and its own
Qdrant collection (evalchunks_<size>), so the live index, its collection and its records are never read for writing
or changed. Parsing is reused from the live parse cache (the parse does not depend on chunk size), so only the
embedding of the new passages is paid for. `clean` deletes a copy and its collection.

Sizes are the chunker's target in tokens; max and min keep the live ratios (800/500 and 120/500). A copy may also
carry a `name` instead of its size (the library test, eval/library.py: "library", "drafts"), for copies at the live
size that hold other files."""

from __future__ import annotations

import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag.config import Settings

PREFIX = "evalchunks_"
NAME = re.compile(r"[a-z][a-z0-9-]{0,30}")


def _label(size: int, name: str) -> str:
    if name and not NAME.fullmatch(name):
        raise ValueError("a copy's name: lower-case letters, digits and dashes")
    return name or str(size)


def copy_dir(settings: Settings, size: int, name: str = "") -> Path:
    return settings.data_dir / "eval" / "chunk-exp" / _label(size, name)


def collection(size: int, name: str = "") -> str:
    return f"{PREFIX}{_label(size, name)}"


def copy_settings(settings: Settings, size: int, name: str = "") -> dict[str, Any]:
    """The settings of one copy: its own folder and collection, and the chunk size (min/max at the live ratios)."""
    if not 100 <= size <= 2000:
        raise ValueError("chunk size: choose from 100 to 2000 tokens")
    if collection(size, name) == settings.qdrant_collection:
        raise ValueError("the copy's collection would be the live one")
    d = copy_dir(settings, size, name)
    return {"data_dir": d, "store_path": d / "store.sqlite", "qdrant_collection": collection(size, name),
            "trace_path": None, "chunk_target_tokens": size, "chunk_max_tokens": round(size * 1.6),
            "chunk_min_tokens": round(size * 0.24)}


def _share_parse_cache(settings: Settings, d: Path) -> None:
    """The copy reads the live parse cache (same files, same parser): no PDF is parsed again."""
    d.mkdir(parents=True, exist_ok=True)
    link = d / "parse_cache"
    if not link.exists() and (settings.data_dir / "parse_cache").is_dir():
        link.symlink_to((settings.data_dir / "parse_cache").resolve(), target_is_directory=True)
    # the vector size the live app learned at its first start (model and size only, no key): the copy uses the same
    # embedding model, and without it a deferred (keyless) start refuses
    dim = settings.data_dir / ".embed_dimension"
    if dim.is_file() and not (d / ".embed_dimension").exists():
        shutil.copyfile(dim, d / ".embed_dimension")


@dataclass
class Built:
    size: int
    files: int
    passages: int
    embed_tokens: int
    seconds: float
    failed: list[str]


def build(settings: Settings, size: int, paths: list[Path], name: str = "") -> Built:
    """Index `paths` (the uploaded files, at their real paths so a test can scope to them) into the copy, with the
    first admin's keys. Building again with more paths adds only the new files (unchanged ones are skipped). Needs
    the key permission (rag eval-allow)."""
    from rag import credentials
    from rag import usage as usage_count
    from rag.api.db import AppDB
    from rag.api.settings import SettingsService
    from rag.api.vault import load_box
    from rag.app import build_app, index_paths
    from rag.eval import permission

    permission.require(settings.data_dir)
    db = AppDB(settings.data_dir / "app.db")
    try:
        prefs = SettingsService(db, load_box(settings.settings_key, settings.data_dir), settings)
        user = db.run_as(None)
        if user is None or user.disabled:
            raise ValueError("no such active account to index as")
        creds = prefs.service_credentials(user.id)
        effective = settings.model_copy(update={**prefs.workspace_overrides(), **copy_settings(settings, size, name)})
    finally:
        db.close()
    _share_parse_cache(settings, effective.data_dir)
    started = time.monotonic()
    app = build_app(effective, deferred=True)
    try:
        with usage_count.collecting() as spent, credentials.using(creds):
            run = index_paths(app, paths, workers=1)
        passages = sum(len(app.manifest.chunks(d)) for d in app.manifest.doc_ids())
        files = len(app.manifest.doc_ids())
    finally:
        app.close()
    tokens = int(spent.get("embed_tokens", 0))
    failed = [Path(path).name for path, _ in run.failed][:10]  # names only: an error text could carry details
    return Built(size, files, passages, tokens, round(time.monotonic() - started, 1), failed)


def uploaded_files(settings: Settings, names: set[str]) -> dict[str, Path]:
    """File name (lower case) -> its uploaded path, from the live passages database (read only)."""
    from rag.store.manifest import SqliteManifest, SqliteStore

    m = SqliteManifest(SqliteStore(settings.store_path or settings.data_dir / "store.sqlite"))
    out: dict[str, Path] = {}
    for doc_id in m.doc_ids():
        state = m.get_doc(doc_id)
        if state and Path(state[0].source_path).name.lower() in names:
            out[Path(state[0].source_path).name.lower()] = Path(state[0].source_path)
    return out


def clean(settings: Settings, size: int, name: str = "") -> None:
    """Delete one copy: its Qdrant collection and its folder (never the live ones)."""
    coll = collection(size, name)
    if not coll.startswith(PREFIX) or coll == settings.qdrant_collection:
        raise ValueError("refusing to delete a collection that is not an experiment copy")
    if settings.index_backend == "qdrant" and settings.qdrant_url:
        from qdrant_client import QdrantClient

        client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None, timeout=30)
        try:
            if client.collection_exists(coll):
                client.delete_collection(coll)
        finally:
            client.close()
    d = copy_dir(settings, size, name)
    if d.is_dir() and d.parent.name == "chunk-exp":
        shutil.rmtree(d)
