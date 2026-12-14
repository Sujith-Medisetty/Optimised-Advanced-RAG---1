"""Passwords and sessions. Standard library only: scrypt for passwords, an HMAC-signed cookie for sessions.

Why a signed cookie and not a server-side table: nothing to look up or clean up, it expires by itself, and it
cannot be forged without the secret. Logging out clears the cookie; to revoke every session, change the secret.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from pathlib import Path

SCRYPT_N, SCRYPT_R, SCRYPT_P = 2**14, 8, 1
MIN_PASSWORD = 8
MAX_PASSWORD = 200


def check_new_password(password: str) -> str | None:
    """Why a password cannot be used, or None when it can."""
    if len(password) < MIN_PASSWORD:
        return f"Use at least {MIN_PASSWORD} characters."
    if len(password) > MAX_PASSWORD:
        return f"Use at most {MAX_PASSWORD} characters."
    return None


def generate_password() -> str:
    """A temporary password an admin can read out: 12 characters, no look-alikes, never reused."""
    alphabet = "abcdefghjkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    return "".join(secrets.choice(alphabet) for _ in range(12))


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, dklen=32)
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${salt.hex()}${digest.hex()}"


NOBODY_HASH = hash_password("x")  # what a sign-in with an unknown email is checked against


def verify_password(password: str, stored: str) -> bool:
    try:
        _, n, r, p, salt, digest = stored.split("$")
        got = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=int(n), r=int(r), p=int(p), dklen=32)
        return hmac.compare_digest(got, bytes.fromhex(digest))
    except (ValueError, TypeError):
        return False


def load_secret(configured: str, data_dir: Path) -> bytes:
    """The signing secret: from settings, else generated once and kept (owner-only) in the data folder."""
    if configured:
        return configured.encode()
    path = data_dir / ".session_secret"
    if not path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_hex(32))
        path.chmod(0o600)
    return path.read_text().strip().encode()


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def make_token(secret: bytes, user_id: str, hours: int, now: float | None = None, version: int = 0) -> str:
    """`version` is the person's session version: raising it (new password, "sign out everywhere") ends every older
    session at once, because their cookies carry the old number."""
    body = _b64(json.dumps({"u": user_id, "v": version, "exp": int((now or time.time()) + hours * 3600)}).encode())
    sig = _b64(hmac.new(secret, body.encode(), hashlib.sha256).digest())
    return f"{body}.{sig}"


def read_session(secret: bytes, token: str | None, now: float | None = None) -> tuple[str, int] | None:
    """(user id, session version) of a valid, unexpired token, else None. A token from before versions has 0."""
    if not token or "." not in token:
        return None
    body, _, sig = token.partition(".")
    want = _b64(hmac.new(secret, body.encode(), hashlib.sha256).digest())
    if not hmac.compare_digest(sig.encode(), want.encode()):  # str form rejects non-ASCII
        return None
    try:
        data = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        if data["exp"] < (now or time.time()):
            return None
        return str(data["u"]), int(data.get("v", 0))
    except (ValueError, KeyError, TypeError):
        return None


class LoginLimiter:
    """At most `limit` failed logins per key (client + email) in `window` seconds."""

    def __init__(self, limit: int = 8, window: float = 300.0) -> None:
        self.limit, self.window = limit, window
        self._fails: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def _recent(self, key: str, now: float) -> list[float]:
        fresh = [t for t in self._fails.get(key, []) if now - t < self.window]
        if fresh:
            self._fails[key] = fresh
        else:
            self._fails.pop(key, None)  # nothing recent: the address is forgotten, not kept with an empty list
        return fresh

    def blocked(self, key: str, now: float | None = None) -> bool:
        with self._lock:
            return len(self._recent(key, now or time.time())) >= self.limit

    def fail(self, key: str, now: float | None = None) -> None:
        t = now or time.time()
        with self._lock:
            if len(self._fails) > 10_000:  # many addresses tried once and never again: drop those past the window
                self._fails = {k: v for k, v in self._fails.items() if t - v[-1] < self.window}
            self._fails[key] = [*self._recent(key, t), t]

    def clear(self, key: str) -> None:
        with self._lock:
            self._fails.pop(key, None)
