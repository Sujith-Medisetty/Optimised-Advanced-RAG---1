"""Encryption for secrets kept in the database (API keys people bring).

Keys are sealed with Fernet (AES-128-CBC + HMAC) before they are written, so a copy of the database file alone does
not reveal them. The sealing key comes from SETTINGS_KEY in the server's environment, or is generated once and kept
(owner-only) next to the data, the same way the session secret is. Be honest about the limit: whoever can read BOTH
the database and the key file (or the running server) can read the secrets, which is why the key is kept apart from
anything that is committed or backed up with the database.
"""

from __future__ import annotations

import base64
import hashlib
import secrets
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken


class VaultError(Exception):
    """A stored secret could not be opened (wrong or lost key)."""


class SecretBox:
    def __init__(self, key: bytes) -> None:
        self._fernet = Fernet(base64.urlsafe_b64encode(hashlib.sha256(key).digest()))

    def seal(self, plaintext: str) -> str:
        return self._fernet.encrypt(plaintext.encode()).decode()

    def open(self, token: str) -> str:
        try:
            return self._fernet.decrypt(token.encode()).decode()
        except InvalidToken as exc:
            raise VaultError("the stored secret cannot be decrypted: the settings key changed or was lost") from exc


def load_box(configured: str, data_dir: Path) -> SecretBox:
    """The sealing key: from settings, else generated once and kept (owner-only) in the data folder."""
    if configured:
        return SecretBox(configured.encode())
    return SecretBox(kept_secret(data_dir / ".settings_key"))


def kept_secret(path: Path) -> bytes:
    """A random secret made once and kept in `path`, readable by the owner only."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_hex(32))
        path.chmod(0o600)
    return path.read_text().strip().encode()


def mask(value: str) -> str:
    """A hint that identifies a key without revealing it: the last four characters."""
    return f"…{value[-4:]}" if len(value) >= 12 else "••••"
