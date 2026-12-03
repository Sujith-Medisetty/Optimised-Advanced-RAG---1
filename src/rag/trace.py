"""Search tracing: every search can be logged as one JSON line, so a bad answer can be explained afterwards."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any


class JsonlTracer:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, default=str, ensure_ascii=False)
        with self._lock, self._path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
