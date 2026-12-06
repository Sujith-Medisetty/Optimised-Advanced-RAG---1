"""Backup and restore of the LOCAL state: the SQLite store (manifest, embedding cache, symbol index). The embedding
cache is the expensive part to lose (it holds every paid vector). The search index lives on the Qdrant SERVER and
is rebuilt from the manifest and the cache by `rag reconcile`, without paying for embeddings again, so it needs no
copy here (use Qdrant snapshots if you want a faster restore). A Postgres database is backed up with pg_dump.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Any

from rag.config import Settings


def _store_path(s: Settings) -> Path:
    return s.store_path or s.data_dir / "store.sqlite"


def backup(s: Settings, dest: Path) -> dict[str, Any]:
    """Copy local state into `dest` (must not already exist)."""
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(f"{dest} already exists; choose a new folder")
    store = _store_path(s)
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
    if s.index_backend == "qdrant":
        notes.append("the Qdrant server is not copied: after a restore run `rag reconcile` to rebuild the index "
                     "from the manifest and the cache (no embedding cost), or use Qdrant snapshots")
    if s.manifest_backend == "postgres":
        notes.append("the manifest lives in Postgres: back it up with pg_dump (not included here)")
    info = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "files": files, "notes": notes, "format": 2}
    (dest / "BACKUP.json").write_text(json.dumps(info, indent=2))
    return info


def restore(s: Settings, src: Path, force: bool = False) -> dict[str, Any]:
    """Restore a backup made by `backup`. Refuses to overwrite existing state unless force=True. Afterwards run
    `rag reconcile` to rebuild the search index on the Qdrant server."""
    src = Path(src)
    info: dict[str, Any] = json.loads((src / "BACKUP.json").read_text())
    store = _store_path(s)
    if store.exists() and not force:
        raise FileExistsError(f"existing state found ({store}); use force to overwrite")
    if store.exists():
        store.unlink()
        for ext in ("-wal", "-shm"):
            Path(str(store) + ext).unlink(missing_ok=True)
    store.parent.mkdir(parents=True, exist_ok=True)
    if (src / "store.sqlite").exists():
        shutil.copy2(src / "store.sqlite", store)
    return info
