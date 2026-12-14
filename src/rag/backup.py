"""Backup and restore of everything the app keeps on disk (to-do 21).

A backup holds:
  - the three SQLite databases, copied with SQLite's own backup (a consistent snapshot while the app runs):
    app.db (people, chats, notes, saved settings and keys), store.sqlite (the manifest and the paid embedding cache)
    and eval/results.sqlite (question sets and test results);
  - the folders: uploads (the files people uploaded), tables (data files ready for queries), parse_cache (paid parser
    output) and reports;
  - the small files: the settings key (without it the keys saved in Settings cannot be read), the session secret
    (people stay signed in) and the embedding records.
Every file is listed in BACKUP.json with its size and SHA-256, and a restore checks them all before it changes
anything. The search index on the Qdrant server is not copied: after a restore, `rag reconcile` rebuilds it from the
manifest and the cache without paying for embeddings again (Qdrant snapshots would only make that faster).

A backup holds the settings key and the saved keys it opens, and people's files: it is created readable by its owner
only, and must be kept as private as the data folder itself.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Any

from rag.config import Settings

FORMAT = 3
DATABASES = ("app.db", "store.sqlite", "eval/results.sqlite")
FOLDERS = ("uploads", "tables", "parse_cache", "reports")
SMALL_FILES = (".settings_key", ".session_secret", ".embed_dimension", ".embedding.json")
SKIP = {".incoming"}  # uploads still arriving: never part of a saved state


def _live(s: Settings, name: str) -> Path:
    """Where an item of the backup lives in this app."""
    if name == "store.sqlite" and s.store_path:
        return Path(s.store_path)
    return s.data_dir / name


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _copy_db(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    a, b = sqlite3.connect(str(src)), sqlite3.connect(str(dest))
    try:
        a.backup(b)  # consistent even while the app writes
    finally:
        b.close()
        a.close()


def _files_under(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and p.name != "BACKUP.json")


def backup(s: Settings, dest: Path) -> dict[str, Any]:
    """Copy everything the app keeps into `dest`, a new folder. Returns what BACKUP.json says."""
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(f"{dest} already exists; choose a new folder")
    dest.mkdir(parents=True, mode=0o700)
    os.chmod(dest, 0o700)
    notes: list[str] = []
    items: list[str] = []
    for name in DATABASES:
        if _live(s, name).exists():
            _copy_db(_live(s, name), dest / name)
            items.append(name)
    for name in FOLDERS:
        src = _live(s, name)
        if src.is_dir():
            shutil.copytree(src, dest / name, ignore=lambda _d, names: [n for n in names if n in SKIP])
            items.append(name + "/")
    for name in SMALL_FILES:
        if _live(s, name).is_file():
            shutil.copy2(_live(s, name), dest / name)
            items.append(name)
    if s.settings_key:
        notes.append("the settings key comes from SETTINGS_KEY, not a file: keep it, or the keys saved in Settings "
                     "cannot be read after a restore")
    if s.session_secret:
        notes.append("the session secret comes from SESSION_SECRET, not a file: keep it, or everybody signs in again")
    if s.index_backend == "qdrant":
        notes.append("the Qdrant server is not copied: after a restore run `rag reconcile` to rebuild the index "
                     "from the manifest and the cache (no embedding cost), or use Qdrant snapshots")
    if s.manifest_backend == "postgres":
        notes.append("the manifest lives in Postgres: back it up with pg_dump (not included here)")
    files: dict[str, dict[str, Any]] = {str(p.relative_to(dest)): {"size": p.stat().st_size, "sha256": _sha256(p)}
                                         for p in _files_under(dest)}
    info = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "format": FORMAT, "items": items, "files": files,
            "bytes": sum(int(f["size"]) for f in files.values()), "notes": notes}
    (dest / "BACKUP.json").write_text(json.dumps(info, indent=2))
    return info


def verify(src: Path) -> list[str]:
    """What is wrong with a backup: files missing, changed or added since it was made. Empty when it is intact."""
    src = Path(src)
    info = json.loads((src / "BACKUP.json").read_text())
    if int(info.get("format", 0)) < FORMAT:
        return []  # older backups listed no checksums
    want: dict[str, dict[str, Any]] = info["files"]
    have = {str(p.relative_to(src)) for p in _files_under(src)}
    problems = [f"missing: {n}" for n in sorted(set(want) - have)]
    problems += [f"not in the backup's list: {n}" for n in sorted(have - set(want))]
    for n in sorted(set(want) & have):
        p = src / n
        if p.stat().st_size != want[n]["size"] or _sha256(p) != want[n]["sha256"]:
            problems.append(f"changed: {n}")
    return problems


def restore(s: Settings, src: Path, force: bool = False) -> dict[str, Any]:
    """Put a backup back. Checks every file first and changes nothing if one is missing or changed. Refuses to
    replace existing state unless force=True; then the state it replaces is moved, not deleted, into
    `data/.replaced-<time>/`, so a mistaken restore can be undone. Stop the app first. Afterwards run `rag reconcile`
    to rebuild the search index on the Qdrant server."""
    src = Path(src)
    info: dict[str, Any] = json.loads((src / "BACKUP.json").read_text())
    if problems := verify(src):
        raise ValueError("the backup is damaged, nothing was restored: " + "; ".join(problems[:5])
                         + (f" and {len(problems) - 5} more" if len(problems) > 5 else ""))
    names = [n.rstrip("/") for n in info.get("items", [])] or [f for f in info.get("files", []) if f in DATABASES]
    existing = [n for n in names if _live(s, n).exists()]
    if existing and not force:
        raise FileExistsError(f"existing state found ({', '.join(existing)}); use force to replace it")
    aside = s.data_dir / f".replaced-{time.strftime('%Y%m%d-%H%M%S')}"
    for n in existing:
        live = _live(s, n)
        for extra in (Path(f"{live}-wal"), Path(f"{live}-shm")):  # SQLite's side files belong to the old database
            if extra.exists():
                (aside / n).parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(extra), str(aside / (n + extra.name[len(live.name):])))
        (aside / n).parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(live), str(aside / n))
    for n in names:
        live = _live(s, n)
        live.parent.mkdir(parents=True, exist_ok=True)
        if (src / n).is_dir():
            shutil.copytree(src / n, live)
        else:
            shutil.copy2(src / n, live)
    return {**info, "replaced": str(aside) if existing else ""}
