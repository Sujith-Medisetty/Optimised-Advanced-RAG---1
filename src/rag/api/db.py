"""The web app's own database (SQLite): users, uploads, conversations and messages.

It is separate from the retrieval manifest on purpose: that one describes documents and chunks, this one describes
people and what they did. Everything is parameterised SQL behind one lock.
"""

from __future__ import annotations

import json
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
  id TEXT PRIMARY KEY, email TEXT UNIQUE NOT NULL, name TEXT NOT NULL, password_hash TEXT NOT NULL,
  role TEXT NOT NULL CHECK (role IN ('admin','user')), groups TEXT NOT NULL DEFAULT '', created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS signup_requests (
  id TEXT PRIMARY KEY, email TEXT UNIQUE NOT NULL, name TEXT NOT NULL, password_hash TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('pending','rejected')), created REAL NOT NULL, decided REAL, decided_by TEXT);
CREATE TABLE IF NOT EXISTS uploads (
  id TEXT PRIMARY KEY, filename TEXT NOT NULL, stored_path TEXT UNIQUE NOT NULL, space TEXT NOT NULL,
  owner_id TEXT NOT NULL DEFAULT '', acl_groups TEXT NOT NULL DEFAULT '', size INTEGER NOT NULL,
  status TEXT NOT NULL, note TEXT NOT NULL DEFAULT '', chunks INTEGER NOT NULL DEFAULT 0,
  created REAL NOT NULL, updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY, upload_id TEXT NOT NULL, filename TEXT NOT NULL, kind TEXT NOT NULL, status TEXT NOT NULL,
  stages TEXT NOT NULL, summary TEXT NOT NULL DEFAULT '{}', created REAL NOT NULL, started REAL, finished REAL);
CREATE INDEX IF NOT EXISTS run_upload ON runs(upload_id, created DESC);
CREATE INDEX IF NOT EXISTS run_time ON runs(created DESC);
CREATE TABLE IF NOT EXISTS app_settings (
  scope TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL, secret INTEGER NOT NULL DEFAULT 0,
  updated REAL NOT NULL, updated_by TEXT NOT NULL DEFAULT '', PRIMARY KEY (scope, key));
CREATE TABLE IF NOT EXISTS user_notes (
  id TEXT PRIMARY KEY, user_id TEXT NOT NULL, body TEXT NOT NULL, source TEXT NOT NULL DEFAULT 'you',
  created REAL NOT NULL, updated REAL NOT NULL);
CREATE INDEX IF NOT EXISTS user_notes_user ON user_notes(user_id, created);
CREATE TABLE IF NOT EXISTS conversations (
  id TEXT PRIMARY KEY, user_id TEXT NOT NULL, title TEXT NOT NULL, created REAL NOT NULL, updated REAL NOT NULL);
CREATE INDEX IF NOT EXISTS conv_user ON conversations(user_id, updated DESC);
CREATE TABLE IF NOT EXISTS messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id TEXT NOT NULL, role TEXT NOT NULL,
  body TEXT NOT NULL, created REAL NOT NULL);
CREATE INDEX IF NOT EXISTS msg_conv ON messages(conversation_id, id);
CREATE TABLE IF NOT EXISTS chat_use (
  id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, at REAL NOT NULL, tokens INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS chat_use_user ON chat_use(user_id, at);
"""


def new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(6)}"


@dataclass(frozen=True)
class User:
    id: str
    email: str
    name: str
    role: str
    disabled: bool = False
    created: float = 0.0
    must_change: bool = False  # an admin set a temporary password: nothing works until the person chooses their own
    session_version: int = 0  # raised to end every signed-in session of this person
    reset_requested: float | None = None  # when they asked an admin for a new password (no email here)
    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


class AppDB:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(SCHEMA)
            cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(conversations)")}
            if "summary" not in cols:  # running summary of the older part of a long chat (context compaction)
                self._conn.execute("ALTER TABLE conversations ADD COLUMN summary TEXT NOT NULL DEFAULT ''")
                self._conn.execute("ALTER TABLE conversations ADD COLUMN summarized_upto INTEGER NOT NULL DEFAULT 0")
            if "disabled" not in {r["name"] for r in self._conn.execute("PRAGMA table_info(users)")}:
                self._conn.execute("ALTER TABLE users ADD COLUMN disabled INTEGER NOT NULL DEFAULT 0")
            have = {r["name"] for r in self._conn.execute("PRAGMA table_info(users)")}
            for col, ddl in (("session_version", "INTEGER NOT NULL DEFAULT 0"),
                             ("must_change", "INTEGER NOT NULL DEFAULT 0"),
                             ("reset_requested", "REAL")):
                if col not in have:
                    self._conn.execute(f"ALTER TABLE users ADD COLUMN {col} {ddl}")
            if "content_at" not in {r["name"] for r in self._conn.execute("PRAGMA table_info(uploads)")}:
                # when the file's CONTENT last changed in the index (new file ready, or new text indexed): chats compare
                # it with the time an answer was written to know whether that answer used an older version
                self._conn.execute("ALTER TABLE uploads ADD COLUMN content_at REAL NOT NULL DEFAULT 0")
                self._conn.execute("UPDATE uploads SET content_at = updated")
            if "force_read" not in {r["name"] for r in self._conn.execute("PRAGMA table_info(uploads)")}:
                # "Read again" asked for this file: kept in the database, so a restart before it is read keeps it
                self._conn.execute("ALTER TABLE uploads ADD COLUMN force_read INTEGER NOT NULL DEFAULT 0")
            if "user_id" not in {r["name"] for r in self._conn.execute("PRAGMA table_info(runs)")}:
                self._conn.execute("ALTER TABLE runs ADD COLUMN user_id TEXT NOT NULL DEFAULT ''")  # whose keys it uses
        path.chmod(0o600)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _all(self, sql: str, args: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, args).fetchall()

    def _one(self, sql: str, args: tuple[Any, ...] = ()) -> sqlite3.Row | None:
        with self._lock:
            row: sqlite3.Row | None = self._conn.execute(sql, args).fetchone()
            return row

    def _run(self, sql: str, args: tuple[Any, ...] = ()) -> None:
        with self._lock:
            self._conn.execute(sql, args)

    # ------------------------------------------------------------------------------------ users
    @staticmethod
    def _user(r: sqlite3.Row) -> User:
        return User(r["id"], r["email"], r["name"], r["role"], bool(r["disabled"]), float(r["created"] or 0),
                    bool(r["must_change"]), int(r["session_version"]), r["reset_requested"])

    def add_user(self, email: str, name: str, password_hash: str, role: str = "user") -> User:
        """A new account. The table's `groups` column is kept for older databases and always written empty: access
        is by space (company or personal) and role, not by group."""
        uid = new_id("u")
        now = time.time()
        self._run("INSERT INTO users (id, email, name, password_hash, role, groups, created) VALUES (?,?,?,?,?,?,?)",
                  (uid, email.strip().lower(), name, password_hash, role, "", now))
        return User(uid, email.strip().lower(), name, role, created=now)

    def user_by_email(self, email: str) -> tuple[User, str] | None:
        r = self._one("SELECT * FROM users WHERE email = ?", (email.strip().lower(),))
        return (self._user(r), r["password_hash"]) if r else None

    def user_by_id(self, uid: str) -> User | None:
        r = self._one("SELECT * FROM users WHERE id = ?", (uid,))
        return self._user(r) if r else None

    def users(self) -> list[User]:
        return [self._user(r) for r in self._all("SELECT * FROM users ORDER BY created")]

    def run_as(self, email: str | None) -> User | None:
        """The account a command or a test acts as: the one `email` names (None when there is no such account: an
        unknown address is never swapped for another account), or the first active admin when none is named."""
        if email:
            found = self.user_by_email(email)
            return found[0] if found else None
        return next((u for u in self.users() if u.is_admin and not u.disabled), None)

    def active_admins(self) -> int:
        return int(self._all("SELECT COUNT(*) AS n FROM users WHERE role = 'admin' AND disabled = 0")[0]["n"])

    def set_disabled(self, uid: str, disabled: bool) -> None:
        self._run("UPDATE users SET disabled = ? WHERE id = ?", (int(disabled), uid))

    def set_role(self, uid: str, role: str) -> None:
        self._run("UPDATE users SET role = ? WHERE id = ?", (role, uid))

    def set_password(self, uid: str, password_hash: str, must_change: bool = False) -> None:
        """New password. Every session they had is ended (their cookies carry the old version) and a pending
        "forgot password" request is closed."""
        self._run("UPDATE users SET password_hash = ?, must_change = ?, session_version = session_version + 1, "
                  "reset_requested = NULL WHERE id = ?", (password_hash, int(must_change), uid))

    def end_sessions(self, uid: str) -> None:
        self._run("UPDATE users SET session_version = session_version + 1 WHERE id = ?", (uid,))

    def update_profile(self, uid: str, name: str, email: str) -> None:
        self._run("UPDATE users SET name = ?, email = ? WHERE id = ?", (name, email.strip().lower(), uid))

    def request_reset(self, email: str) -> bool:
        """Mark that this person asked for a new password. False when there is no such active account."""
        with self._lock:
            cur = self._conn.execute("UPDATE users SET reset_requested = ? WHERE email = ? AND disabled = 0",
                                     (time.time(), email.strip().lower()))
            return cur.rowcount > 0

    def reset_requests(self) -> int:
        rows = self._all("SELECT COUNT(*) AS n FROM users WHERE reset_requested IS NOT NULL AND disabled = 0")
        return int(rows[0]["n"])

    def person_stats(self, uid: str) -> dict[str, int]:
        """What a person has stored (shown before an admin removes them)."""
        files = self._all("SELECT COUNT(*) AS n, COALESCE(SUM(size), 0) AS b FROM uploads WHERE owner_id = ? "
                          "AND space = 'personal'", (uid,))[0]
        chats = self._all("SELECT COUNT(*) AS n FROM conversations WHERE user_id = ?", (uid,))[0]
        return {"files": int(files["n"]), "bytes": int(files["b"]), "chats": int(chats["n"])}

    def personal_bytes(self, uid: str) -> int:
        return self.person_stats(uid)["bytes"]

    def delete_user(self, uid: str) -> None:
        """Remove a person and everything that is theirs except files they uploaded for everyone. Their personal
        uploads are removed first by the caller (from the search index and disk, UploadManager.remove)."""
        for cid in [r["id"] for r in self._all("SELECT id FROM conversations WHERE user_id = ?", (uid,))]:
            self._run("DELETE FROM messages WHERE conversation_id = ?", (cid,))
        self._run("DELETE FROM conversations WHERE user_id = ?", (uid,))
        self._run("DELETE FROM app_settings WHERE scope = ?", (uid,))
        self._run("DELETE FROM user_notes WHERE user_id = ?", (uid,))
        self._run("DELETE FROM chat_use WHERE user_id = ?", (uid,))
        self._run("DELETE FROM runs WHERE user_id = ? AND upload_id IN (SELECT id FROM uploads WHERE owner_id = ?)",
                  (uid, uid))
        self._run("DELETE FROM users WHERE id = ?", (uid,))

    # ---------------------------------------------------------------------------- sign-up requests
    def add_signup_request(self, email: str, name: str, password_hash: str) -> str:
        """A new request replaces an earlier rejected one for the same email."""
        email = email.strip().lower()
        self._run("DELETE FROM signup_requests WHERE email = ? AND status = 'rejected'", (email,))
        rid = new_id("q")
        self._run("INSERT INTO signup_requests (id, email, name, password_hash, status, created) "
                  "VALUES (?,?,?,?,'pending',?)", (rid, email, name, password_hash, time.time()))
        return rid

    def signup_request(self, rid: str) -> dict[str, Any] | None:
        r = self._one("SELECT * FROM signup_requests WHERE id = ?", (rid,))
        return dict(r) if r else None

    def signup_request_for(self, email: str) -> dict[str, Any] | None:
        r = self._one("SELECT * FROM signup_requests WHERE email = ?", (email.strip().lower(),))
        return dict(r) if r else None

    def signup_requests(self, status: str = "pending") -> list[dict[str, Any]]:
        return [{k: v for k, v in dict(r).items() if k != "password_hash"} for r in self._all(
            "SELECT * FROM signup_requests WHERE status = ? ORDER BY created", (status,))]

    def pending_requests(self) -> int:
        return int(self._all("SELECT COUNT(*) AS n FROM signup_requests WHERE status = 'pending'")[0]["n"])

    def reject_signup_request(self, rid: str, by: str) -> None:
        self._run("UPDATE signup_requests SET status = 'rejected', decided = ?, decided_by = ? WHERE id = ?",
                  (time.time(), by, rid))

    def delete_signup_request(self, rid: str) -> None:
        self._run("DELETE FROM signup_requests WHERE id = ?", (rid,))

    # ---------------------------------------------------------------------------------- uploads
    def add_upload(self, upload_id: str, filename: str, stored_path: str, space: str, owner_id: str,
                   size: int) -> dict[str, Any]:
        """Every upload is a NEW file, even when another file has the same name. Replacing is `replace_upload`."""
        now = time.time()
        self._run("INSERT INTO uploads (id, filename, stored_path, space, owner_id, acl_groups, size, status, note, "
                  "chunks, created, updated) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                  (upload_id, filename, stored_path, space, owner_id, "", size, "queued", "", 0, now, now))
        return self.upload(upload_id) or {}

    def replace_upload(self, upload_id: str, size: int) -> dict[str, Any]:
        """The file's content changed (on explicit request): same record, same stored path, indexed again."""
        self._run("UPDATE uploads SET size=?, status='queued', note='', updated=? WHERE id=?",
                  (size, time.time(), upload_id))
        return self.upload(upload_id) or {}

    def upload(self, upload_id: str) -> dict[str, Any] | None:
        r = self._one("SELECT * FROM uploads WHERE id = ?", (upload_id,))
        return dict(r) if r else None

    def set_force_read(self, upload_id: str, on: bool) -> None:
        self._run("UPDATE uploads SET force_read=? WHERE id=?", (int(on), upload_id))

    def set_upload(self, upload_id: str, status: str, note: str = "", chunks: int | None = None) -> None:
        self._run("UPDATE uploads SET status=?, note=?, chunks=COALESCE(?, chunks), updated=? WHERE id=?",
                  (status, note[:500], chunks, time.time(), upload_id))

    # ------------------------------------------------------------------------------- notes (sealed by MemoryService)
    def user_notes(self, user_id: str) -> list[dict[str, Any]]:
        return [dict(r) for r in self._all("SELECT * FROM user_notes WHERE user_id = ? ORDER BY created, id",
                                           (user_id,))]

    def add_user_note(self, note_id: str, user_id: str, body: str, source: str, now: float) -> None:
        self._run("INSERT INTO user_notes (id, user_id, body, source, created, updated) VALUES (?,?,?,?,?,?)",
                  (note_id, user_id, body, source, now, now))

    def update_user_note(self, note_id: str, user_id: str, body: str, now: float) -> bool:
        with self._lock:
            cur = self._conn.execute("UPDATE user_notes SET body=?, updated=? WHERE id=? AND user_id=?",
                                     (body, now, note_id, user_id))
            return cur.rowcount > 0

    def delete_user_note(self, note_id: str, user_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM user_notes WHERE id=? AND user_id=?", (note_id, user_id))
            return cur.rowcount > 0

    def delete_user_notes(self, user_id: str) -> int:
        with self._lock:
            return self._conn.execute("DELETE FROM user_notes WHERE user_id=?", (user_id,)).rowcount

    def mark_content_changed(self, upload_id: str) -> None:
        self._run("UPDATE uploads SET content_at=? WHERE id=?", (time.time(), upload_id))

    def uploads(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._all("SELECT * FROM uploads ORDER BY updated DESC")]

    def delete_upload(self, upload_id: str) -> None:
        self._run("DELETE FROM uploads WHERE id = ?", (upload_id,))
        self.delete_runs_of(upload_id)

    # --------------------------------------------------------------------------------------- runs
    def new_run(self, upload_id: str, filename: str, kind: str, stages: list[dict[str, Any]],
                user_id: str = "") -> str:
        rid = new_id("r")
        self._run("INSERT INTO runs (id, upload_id, filename, kind, status, stages, created, user_id) "
                  "VALUES (?,?,?,?,?,?,?,?)",
                  (rid, upload_id, filename, kind, "queued", json.dumps(stages), time.time(), user_id))
        # only finished runs are pruned: a queued one that lost its row would never be processed
        self._run("DELETE FROM runs WHERE id IN (SELECT id FROM runs WHERE status NOT IN ('queued', 'running') "
                  "ORDER BY created DESC LIMIT -1 OFFSET 500)")
        return rid

    def last_run_user(self, upload_id: str) -> str:
        """Whose keys this file was last processed with (a re-index uses the same person's keys)."""
        r = self._one("SELECT user_id FROM runs WHERE upload_id = ? AND user_id != '' ORDER BY created DESC LIMIT 1",
                      (upload_id,))
        return str(r["user_id"]) if r else ""

    def update_run(self, rid: str, *, status: str | None = None, stages: list[dict[str, Any]] | None = None,
                   summary: dict[str, Any] | None = None) -> None:
        now = time.time()
        sets: list[str] = []
        args: list[Any] = []
        if status:
            sets.append("status=?")
            args.append(status)
            if status == "running":
                sets.append("started=?")
                args.append(now)
            if status in ("success", "failed", "skipped"):
                sets.append("finished=?")
                args.append(now)
        if stages is not None:
            sets.append("stages=?")
            args.append(json.dumps(stages))
        if summary is not None:
            sets.append("summary=?")
            args.append(json.dumps(summary))
        if sets:
            self._run(f"UPDATE runs SET {', '.join(sets)} WHERE id=?", (*args, rid))

    def fail_unfinished_runs(self) -> None:
        """Every pipeline run still queued or running, however old: the app stopped before it finished."""
        self._run("UPDATE runs SET status='failed', finished=? WHERE status IN ('queued', 'running')", (time.time(),))

    @staticmethod
    def _run_row(r: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
        d = dict(r)
        if isinstance(d["stages"], str):
            d["stages"] = json.loads(d["stages"])
            d["summary"] = json.loads(d["summary"])
        return d

    decoded = _run_row  # a row from runs(raw=True), with its stages and summary read

    def runs(self, limit: int = 100, upload_id: str | None = None, *, raw: bool = False) -> list[dict[str, Any]]:
        """The newest runs, or the newest runs of one file. `raw`: stages and summary left as stored text (counting
        does not need them; see `decoded`)."""
        if upload_id is not None:
            rows = self._all("SELECT * FROM runs WHERE upload_id = ? ORDER BY created DESC LIMIT ?", (upload_id, limit))
        else:
            rows = self._all("SELECT * FROM runs ORDER BY created DESC LIMIT ?", (limit,))
        return [dict(r) if raw else self._run_row(r) for r in rows]

    def run(self, rid: str) -> dict[str, Any] | None:
        r = self._one("SELECT * FROM runs WHERE id = ?", (rid,))
        return self._run_row(r) if r else None

    def delete_runs_of(self, upload_id: str) -> None:
        self._run("DELETE FROM runs WHERE upload_id = ?", (upload_id,))

    # ------------------------------------------------------------------------------ conversations
    def new_conversation(self, user_id: str, title: str) -> str:
        cid, now = new_id("c"), time.time()
        self._run("INSERT INTO conversations (id, user_id, title, created, updated) VALUES (?,?,?,?,?)",
                  (cid, user_id, title[:80], now, now))
        return cid

    def conversation(self, cid: str, user_id: str) -> dict[str, Any] | None:
        r = self._one("SELECT * FROM conversations WHERE id = ? AND user_id = ?", (cid, user_id))
        return dict(r) if r else None

    def conversations(self, user_id: str) -> list[dict[str, Any]]:
        return [dict(r) for r in self._all(
            "SELECT * FROM conversations WHERE user_id = ? ORDER BY updated DESC LIMIT 200", (user_id,))]

    def rename_conversation(self, cid: str, user_id: str, title: str) -> None:
        self._run("UPDATE conversations SET title=? WHERE id=? AND user_id=?", (title[:80], cid, user_id))

    def name_conversation(self, cid: str, user_id: str, old: str, new: str) -> bool:
        """Give a chat its written name, unless the person already renamed it meanwhile (the title is still `old`)."""
        with self._lock:
            cur = self._conn.execute("UPDATE conversations SET title=? WHERE id=? AND user_id=? AND title=?",
                                     (new[:80], cid, user_id, old[:80]))
            return cur.rowcount > 0

    def delete_conversation(self, cid: str, user_id: str) -> None:
        if self.conversation(cid, user_id):
            self._run("DELETE FROM messages WHERE conversation_id = ?", (cid,))
            self._run("DELETE FROM conversations WHERE id = ?", (cid,))

    def conversation_summary(self, cid: str) -> tuple[str, int]:
        r = self._one("SELECT summary, summarized_upto FROM conversations WHERE id = ?", (cid,))
        return (r["summary"], r["summarized_upto"]) if r else ("", 0)

    def set_conversation_summary(self, cid: str, summary: str, upto_message_id: int) -> None:
        self._run("UPDATE conversations SET summary = ?, summarized_upto = ? WHERE id = ?",
                  (summary, upto_message_id, cid))

    # --------------------------------------------------------------------------------- settings
    def get_setting(self, scope: str, key: str) -> sqlite3.Row | None:
        return self._one("SELECT * FROM app_settings WHERE scope = ? AND key = ?", (scope, key))

    def put_setting(self, scope: str, key: str, value: str, secret: bool, by: str) -> None:
        self._run("INSERT INTO app_settings VALUES (?,?,?,?,?,?) ON CONFLICT(scope, key) DO UPDATE SET "
                  "value=excluded.value, secret=excluded.secret, updated=excluded.updated, "
                  "updated_by=excluded.updated_by", (scope, key, value, int(secret), time.time(), by))

    def restore_setting(self, scope: str, key: str, row: sqlite3.Row | None) -> None:
        """Put a setting back exactly as it was (used when a change is refused after it was saved)."""
        if row is None:
            self.delete_setting(scope, key)
        else:
            self._run("INSERT OR REPLACE INTO app_settings VALUES (?,?,?,?,?,?)",
                      (scope, key, row["value"], row["secret"], row["updated"], row["updated_by"]))

    def delete_setting(self, scope: str, key: str) -> None:
        self._run("DELETE FROM app_settings WHERE scope = ? AND key = ?", (scope, key))

    def delete_all_conversations(self, user_id: str) -> int:
        """Remove every conversation (and its messages) of one user. Returns how many there were."""
        ids = [r["id"] for r in self._all("SELECT id FROM conversations WHERE user_id = ?", (user_id,))]
        for cid in ids:
            self._run("DELETE FROM messages WHERE conversation_id = ?", (cid,))
        self._run("DELETE FROM conversations WHERE user_id = ?", (user_id,))
        return len(ids)

    def add_message(self, cid: str, role: str, body: dict[str, Any]) -> int:
        now = time.time()
        with self._lock:
            mid = self._conn.execute("INSERT INTO messages (conversation_id, role, body, created) VALUES (?,?,?,?)",
                                     (cid, role, json.dumps(body, default=str), now)).lastrowid
            self._conn.execute("UPDATE conversations SET updated=? WHERE id=?", (now, cid))
        return int(mid or 0)

    def update_answer(self, cid: str, mid: int, changes: dict[str, Any]) -> dict[str, Any] | None:
        """Merge `changes` into one saved answer of chat `cid` (its rating); None when there is no such answer."""
        with self._lock:
            row = self._conn.execute("SELECT body FROM messages WHERE id = ? AND conversation_id = ? AND "
                                     "role = 'assistant'", (mid, cid)).fetchone()
            if row is None:
                return None
            body = {**json.loads(row["body"]), **changes}
            self._conn.execute("UPDATE messages SET body = ? WHERE id = ?", (json.dumps(body, default=str), mid))
        return body

    # ------------------------------------------------------------------- chat use (per-person daily limits)
    # One row per question, kept apart from the chats so deleting a chat does not give its questions back. Only the
    # last day counts; rows older than two days are removed as new ones come in.
    def count_question(self, user_id: str) -> int:
        now = time.time()
        with self._lock:
            row_id = self._conn.execute("INSERT INTO chat_use (user_id, at) VALUES (?, ?)", (user_id, now)).lastrowid
            self._conn.execute("DELETE FROM chat_use WHERE at < ?", (now - 2 * 86400,))
        return int(row_id or 0)

    def add_chat_tokens(self, row_id: int, tokens: int) -> None:
        self._run("UPDATE chat_use SET tokens = tokens + ? WHERE id = ?", (tokens, row_id))

    def chat_use(self, user_id: str, since: float) -> tuple[int, int, float | None]:
        """Questions asked and model tokens used since `since`, and when the oldest of those questions was asked."""
        r = self._one("SELECT COUNT(*) AS n, COALESCE(SUM(tokens), 0) AS t, MIN(at) AS first FROM chat_use "
                      "WHERE user_id = ? AND at >= ?", (user_id, since))
        return (int(r["n"]), int(r["t"]), r["first"]) if r else (0, 0, None)

    def close_unanswered(self, error: str, conversation_id: str | None = None) -> int:
        """Give every chat whose last message is a question an error reply: its answer was being written when the
        app stopped, so it will never come. The chat keeps its place in the list (its `updated` time is unchanged).
        With `conversation_id`, only that chat (an answer the person stopped)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT m.conversation_id FROM messages m WHERE m.role = 'user' AND m.id = "
                "(SELECT MAX(id) FROM messages WHERE conversation_id = m.conversation_id)"
                + (" AND m.conversation_id = ?" if conversation_id else ""),
                (conversation_id,) if conversation_id else ()).fetchall()
            now = time.time()
            for r in rows:
                self._conn.execute("INSERT INTO messages (conversation_id, role, body, created) VALUES (?,?,?,?)",
                                   (r["conversation_id"], "assistant", json.dumps({"text": "", "error": error}), now))
        return len(rows)

    def messages(self, cid: str) -> list[dict[str, Any]]:
        return [{"id": r["id"], "role": r["role"], "created": r["created"], **json.loads(r["body"])}
                for r in self._all("SELECT * FROM messages WHERE conversation_id = ? ORDER BY id", (cid,))]
