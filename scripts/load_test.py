"""Load test (to-do 19), no keys: people chatting at once with the real web server, a stand-in model and stand-in
embeddings, so nothing is spent and no provider is called (see src/rag/eval/load.py for what it proves).

    .venv/bin/python scripts/load_test.py                       # 10 people, 5 messages each, 300-file library
    .venv/bin/python scripts/load_test.py --people 30 --model-seconds 3 --out data/logs/load-test.json

It needs the local Qdrant server (the app's own, http://127.0.0.1:6333 by default). It works in a folder and an index
collection of its own, both deleted at the end: the app's data and index are never touched. The exit code is 1 when
the test fails."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import uuid
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rag.eval import load  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--people", type=int, default=10)
    ap.add_argument("--messages", type=int, default=5, help="messages each person sends")
    ap.add_argument("--model-seconds", type=float, default=1.5,
                    help="the stand-in model's wait per call, like a provider's time (two calls per answer)")
    ap.add_argument("--think", type=float, nargs=2, default=(1.0, 4.0), metavar=("MIN", "MAX"),
                    help="seconds a person pauses between messages")
    ap.add_argument("--library", type=int, default=300, help="company files in the library")
    ap.add_argument("--qdrant-url", default="http://127.0.0.1:6333")
    ap.add_argument("--out", help="also write the report as JSON here")
    a = ap.parse_args()

    collection = f"loadtest_{uuid.uuid4().hex[:10]}"
    with tempfile.TemporaryDirectory(prefix="rag-load-") as folder:
        settings = load.load_settings_for(Path(folder) / "data", a.qdrant_url, collection)
        try:
            report = load.run(settings, people=a.people, messages=a.messages, model_seconds=a.model_seconds,
                              think=(a.think[0], a.think[1]), library=a.library)
        finally:
            httpx.delete(f"{a.qdrant_url}/collections/{collection}", timeout=60)
    print("\n".join(report.lines()))
    if a.out:
        Path(a.out).write_text(json.dumps(report.to_json(), indent=1), encoding="utf-8")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
