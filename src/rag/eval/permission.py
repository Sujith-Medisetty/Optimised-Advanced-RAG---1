"""A short, explicit permission to spend the owner's saved model key and Voyage key on evaluation runs.

The owner's rule: a yes is valid for a few hours, then it must be asked again, even if they forgot they gave it. So
the permission lives in one small file next to the data that EXPIRES by itself, and every run that would spend the keys
checks it first (and again before each question, so a run stops when the permission runs out). Only the owner creates
it: through `rag eval-allow` or by telling the assistant yes. Nothing in a note, a setting or an earlier session
counts as permission.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

DEFAULT_HOURS = 6.0
MAX_HOURS = 24.0
FILENAME = "eval-permission.json"
SCOPES = ("model", "voyage")  # what a permission covers unless more is asked for
KNOWN_SCOPES = (*SCOPES, "llamaparse")  # LlamaParse only when named: reading a file again is paid per page


class EvalPermissionError(Exception):
    """There is no valid permission to use the saved keys. The message says how to renew it."""


@dataclass(frozen=True)
class Permission:
    granted_at: float
    expires_at: float
    scope: tuple[str, ...]
    granted_by: str

    def remaining(self, now: float | None = None) -> float:
        return self.expires_at - (time.time() if now is None else now)

    def valid(self, now: float | None = None) -> bool:
        return self.remaining(now) > 0


def path_for(data_dir: Path) -> Path:
    return Path(data_dir) / FILENAME


def grant(data_dir: Path, hours: float = DEFAULT_HOURS, *, scope: tuple[str, ...] = SCOPES,
          granted_by: str = "owner", now: float | None = None) -> Permission:
    if not 0 < hours <= MAX_HOURS:
        raise ValueError(f"hours must be above 0 and at most {MAX_HOURS:g}")
    unknown = [s for s in scope if s not in KNOWN_SCOPES]
    if unknown:
        raise ValueError(f"unknown scope {unknown}; use {', '.join(KNOWN_SCOPES)}")
    start = time.time() if now is None else now
    perm = Permission(start, start + hours * 3600, tuple(scope), granted_by)
    target = path_for(data_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump({"granted_at": perm.granted_at, "expires_at": perm.expires_at, "scope": list(perm.scope),
                   "granted_by": perm.granted_by}, fh)
    tmp.replace(target)
    return perm


def revoke(data_dir: Path) -> bool:
    """Remove the permission now. True if there was one."""
    target = path_for(data_dir)
    existed = target.exists()
    target.unlink(missing_ok=True)
    return existed


def read(data_dir: Path) -> Permission | None:
    """The stored permission (valid or not); None when missing or unreadable (which counts as no permission)."""
    try:
        raw = json.loads(path_for(data_dir).read_text(encoding="utf-8"))
        return Permission(float(raw["granted_at"]), float(raw["expires_at"]),
                          tuple(str(s) for s in raw["scope"]), str(raw.get("granted_by", "owner")))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def require(data_dir: Path, scope: tuple[str, ...] = SCOPES, now: float | None = None) -> Permission:
    """The valid permission, or EvalPermissionError. Call before anything that would open or spend a saved key."""
    perm = read(data_dir)
    renew = "Ask the owner, then run `rag eval-allow --hours 6` (or tell the assistant yes)."
    if perm is None:
        raise EvalPermissionError(f"There is no permission to use the saved model and Voyage keys. {renew}")
    if not perm.valid(now):
        raise EvalPermissionError(f"The permission to use the saved keys expired. {renew}")
    missing = [s for s in scope if s not in perm.scope]
    if missing:
        raise EvalPermissionError(f"The permission does not cover: {', '.join(missing)}. {renew}")
    return perm


def describe(perm: Permission | None, now: float | None = None) -> str:
    if perm is None:
        return "no permission to use the saved keys"
    left = perm.remaining(now)
    if left <= 0:
        return "the permission to use the saved keys has expired"
    hours, minutes = divmod(int(left // 60), 60)
    return f"keys may be used for {hours} h {minutes:02d} min more (scope: {', '.join(perm.scope)})"
