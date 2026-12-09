"""Files the web app cannot read are refused at upload, with a clear reason, instead of failing after upload."""

from __future__ import annotations

import io
from typing import Any

from test_api import as_user


def test_email_and_old_excel_files_are_refused_at_upload(stack: Any) -> None:
    alice = as_user(stack, "alice")
    for name in ("note.eml", "old.xls"):
        r = alice.post("/api/documents", files={"file": (name, io.BytesIO(b"x"))}, data={"space": "personal"})
        assert r.status_code == 415, (name, r.text)
        assert "not supported" in r.json()["detail"] and ".xlsx" in r.json()["detail"]
    ok = alice.post("/api/documents", files={"file": ("a.md", io.BytesIO(b"# A\n\nText.\n"))},
                    data={"space": "personal"})
    assert ok.status_code == 202
