"""The two file-management tools the assistant may use, and the rules that keep them safe.

Names are not identities: several files can be called `orders.csv`. So the assistant finds files by name, gets back
their ids, and acts on ONE id. Replacing is destructive, so it is only offered when the user attached a file to the
very message that asks for it, only for files the user may change, and never guesses between look-alikes (the
prompt tells the assistant to ask; the checks below make sure it cannot do harm when it does not).
"""

from __future__ import annotations

import logging
import sqlite3
import time
from collections.abc import Callable
from typing import Any

from rag.api.db import AppDB, User
from rag.api.uploads import BUSY, UploadError, UploadManager
from rag.security.personal import mask_text

log = logging.getLogger(__name__)

MAX_FOUND = 25


def can_see(rec: dict[str, Any], user: User) -> bool:
    """Personal files belong to their owner; shared files are readable by every signed-in member."""
    return bool(rec["owner_id"] == user.id) if rec["space"] == "personal" else True


def can_change(rec: dict[str, Any], user: User) -> bool:
    """Members change their own personal files; admins also change shared files."""
    return can_see(rec, user) and (rec["space"] == "personal" or user.is_admin)


def describe(rec: dict[str, Any]) -> dict[str, Any]:
    return {"id": rec["id"], "name": rec["filename"], "space": "everyone" if rec["space"] == "company" else "mine",
            "size_bytes": rec["size"],
            "status": rec["status"], "added": time.strftime("%Y-%m-%d %H:%M", time.localtime(rec["created"])),
            "last_changed": time.strftime("%Y-%m-%d %H:%M", time.localtime(rec["updated"]))}


class FileTools:
    def __init__(self, db: AppDB, uploads: UploadManager | None, user: User, attachments: list[str],
                 key_gap: Callable[[str], str] | None = None) -> None:
        """`key_gap(filename)`: why this person cannot have the file read and embedded now (a missing key of theirs),
        or "" when nothing is missing: the same check the file pages make before a replace. `uploads` may be None
        where nothing can be attached (a test run): replacing is then never offered (Agent.run)."""
        self.db, self.uploads, self.user, self.attachments = db, uploads, user, attachments
        self.key_gap = key_gap

    def find_uploaded_files(self, name_contains: str = "") -> dict[str, Any]:
        """List the uploaded files the user can see whose NAME contains the given text (all of them when empty), with
        each file's id, space, size and dates. Several files may share a name: tell them apart by id and date."""
        needle = name_contains.strip().lower()
        rows = [describe(r) for r in self.db.uploads() if can_see(r, self.user)
                and (needle in r["filename"].lower() or needle in mask_text(r["filename"]).lower())]  # as shown masked
        return {"files": rows[:MAX_FOUND], "total": len(rows), "truncated": len(rows) > MAX_FOUND}

    def replace_uploaded_file(self, file_id: str, with_attachment_id: str) -> dict[str, Any]:
        """Replace the content of the existing file `file_id` with the file the user attached to this message
        (`with_attachment_id`). Only call this when the user clearly asked to replace/update a file and exactly one
        file matches. Chunks that did not change are reused. The attached copy is then removed."""
        if with_attachment_id not in self.attachments:
            return {"error": "That is not a file attached to this message. Nothing was changed."}
        if file_id == with_attachment_id:
            return {"error": "A file cannot replace itself."}
        target = self.db.upload(file_id)
        if target is None or not can_see(target, self.user):
            return {"error": f"No file with id {file_id}. Use find_uploaded_files to get the right id."}
        if not can_change(target, self.user):
            return {"error": "Only an admin can replace a file shared with everyone. Nothing was changed."}
        source = self.db.upload(with_attachment_id)
        if source is None or source["owner_id"] != self.user.id:
            return {"error": "The attached file is not available."}
        if source["status"] in BUSY:
            return {"error": "The attached file is still being read. Try again in a moment."}
        if self.key_gap is not None and (gap := self.key_gap(str(target["filename"]))):
            return {"error": f"{gap} Nothing was changed."}
        assert self.uploads is not None  # an attachment exists only where uploads do
        try:  # the person replacing pays for the re-embedding, not the file's owner or the admin who added it
            rec = self.uploads.replace_from(file_id, with_attachment_id, user_id=self.user.id)
        except UploadError as exc:
            return {"error": str(exc)}
        except (OSError, sqlite3.Error) as exc:  # a disk or database failure: the turn goes on and says so
            log.exception("replacing %s failed", file_id)
            return {"error": f"The file could not be replaced ({type(exc).__name__}). Nothing more was changed."}
        return {"replaced": describe(rec), "note": "Re-indexing now: only passages that changed are processed."}
