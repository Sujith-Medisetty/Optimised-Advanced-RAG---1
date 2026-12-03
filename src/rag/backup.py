"""Backup and restore of the LOCAL state: the SQLite store (manifest, embedding cache, symbol index) and the
embedded Qdrant folder. The embedding cache is the expensive part to lose (it holds every paid vector), so it is
always included. A Qdrant SERVER or a Postgres database is backed up with their own snapshot tools; this module
says so instead of pretending otherwise.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Any

from rag.config import Settings


def _paths(s: Settings) -> tuple[Path, Path]:
    return (s.store_path or s.data_dir / "store.sqlite"), (s.qdrant_path or s.data_dir / "qdrant")


def backup(s: Settings, dest: Path) -> dict[str, Any]:
    """Copy local state into `dest` (must not already exist). Close any running indexer/search first: the
    embedded Qdrant folder is locked by the process that has it open."""
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(f"{dest} already exists; choose a new folder")
    store, qdrant = _paths(s)
    dest.mkdir(parents=True)
    notes: list[str] = []
    files: list[str] = []
    if store.exists():
        src = sqlite3.connect(str(store))
        out = sqlite3.connect(str(dest / "store.sqlite"))
        try:
            src.backup(out)  # a consistent snapshot even if another process writes meanwhile
        finally:
            out.close()
            src.close()
        files.append("store.sqlite")
    else:
        notes.append("no local SQLite store found")
    if s.index_backend == "qdrant" and s.qdrant_url:
        notes.append("Qdrant runs as a server: back it up with Qdrant snapshots (not included here)")
    elif qdrant.exists():
        shutil.copytree(qdrant, dest / "qdrant")
        files.append("qdrant/")
    if s.manifest_backend == "postgres":
        notes.append("the manifest lives in Postgres: back it up with pg_dump (not included here)")
    info = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "files": files, "notes": notes, "format": 1}
    (dest / "BACKUP.json").write_text(json.dumps(info, indent=2))
    return info


def restore(s: Settings, src: Path, force: bool = False) -> dict[str, Any]:
    """Restore a backup made by `backup`. Refuses to overwrite existing state unless force=True."""
    src = Path(src)
    info: dict[str, Any] = json.loads((src / "BACKUP.json").read_text())
    store, qdrant = _paths(s)
    targets = [t for t in (store, qdrant) if t.exists()]
    if targets and not force:
        found = ", ".join(str(t) for t in targets)
        raise FileExistsError(f"existing state found ({found}); use force to overwrite")
    for t in targets:
        shutil.rmtree(t) if t.is_dir() else t.unlink()
        for ext in ("-wal", "-shm"):
            Path(str(t) + ext).unlink(missing_ok=True)
    store.parent.mkdir(parents=True, exist_ok=True)
    if (src / "store.sqlite").exists():
        shutil.copy2(src / "store.sqlite", store)
    if (src / "qdrant").exists():
        shutil.copytree(src / "qdrant", qdrant)
    return info
