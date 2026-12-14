"""Plan item 11, parser variance: reading the same file again must give the same passages, or say how many changed.
Our own steps after reading (cleaning, cutting into passages, describing a table) are checked in two fresh processes
with different hash seeds; `rag parse-twice` reads indexed files again and compares them with the first reading."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from rag.eval.parse_variance import compare
from rag.interfaces import ParsedDocument

ROOT = Path(__file__).resolve().parents[1]
DOCS = sorted((ROOT / "tests/fixtures/orderflow_docs/docs").rglob("*.md"))


@dataclass
class Passage:
    content_hash: str


def by_paragraph(md: str) -> list[Passage]:
    return [Passage(p) for p in md.split("\n\n") if p]


def test_the_comparison_counts_new_gone_and_changed_passages() -> None:
    v = compare("a.md", "plain", "one\n\ntwo\n\nthree", "one\n\ntwo!\n\nthree\n\nfour", by_paragraph)
    assert (v.before, v.after, v.same, v.changed, v.text_same) == (3, 4, 2, 2, False)
    same = compare("a.md", "plain", "x\n\ny\n\ny", "x\n\ny\n\ny", by_paragraph)
    assert same.text_same and same.changed == 0 and same.same == 3, "a repeated passage counts each time"


PROBE = """
import json, sys
from pathlib import Path
from rag import tables
from rag.config import Settings
from rag.ingest.pipeline import chunk_markdown, for_parser, ingest_config
from rag.parsing.plain import PlainTextParser

cfg = ingest_config(Settings(_env_file=None))
out = {}
for p in sys.argv[3:]:
    md = PlainTextParser().parse(Path(p)).markdown
    out[p] = [[c.content_hash, c.section_path, c.page_start] for reader in ("plain", "llamaparse")
              for c in chunk_markdown(md, for_parser(cfg, reader))]
out["table"] = tables.summarize(Path(sys.argv[1]), cache_dir=Path(sys.argv[2]))
print(json.dumps(out))
"""


def test_our_steps_after_reading_give_the_same_passages_in_every_process(tmp_path: Path) -> None:
    csv = tmp_path / "orders.csv"
    csv.write_text("order_id,amount,currency,ship_date\n" + "\n".join(
        f"O{i % 7},{'1,234.50' if i % 5 == 0 else i},{'EUR' if i % 2 else 'USD'},"
        f"{'2025-01-0' + str(i % 9 + 1) if i % 3 else 'Mar 3, 2025'}" for i in range(60)) + "\n")
    assert len(DOCS) >= 5

    def run(seed: str) -> dict[str, Any]:
        cache = tmp_path / f"cache-{seed}"
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(ROOT / "src")}
        done = subprocess.run([sys.executable, "-c", PROBE, str(csv), str(cache), *map(str, DOCS)], env=env,
                              capture_output=True, text=True, timeout=120, check=True)
        return dict(json.loads(done.stdout))

    first, second = run("1"), run("2")
    assert sum(len(v) for k, v in first.items() if k != "table") > 20 and "orders" in first["table"]
    assert first == second, "the same text gave different passages or a different table description"


def test_parse_twice_reads_a_file_again_and_reports_what_changed(stack: Any, monkeypatch: pytest.MonkeyPatch,
                                                                 capsys: pytest.CaptureFixture[str]) -> None:
    from rag import cli
    from rag.parsing.router import ParserRouter
    from test_api import POLICY, as_user, upload

    _, ctx = stack
    upload(as_user(stack, "admin"), ctx, "policy.md", POLICY, space="company")
    upload(as_user(stack, "alice"), ctx, "mine.md", "# Mine\n\nA personal note.")
    monkeypatch.setattr(cli, "workspace_settings", lambda: ctx.settings)
    assert cli.main(["parse-twice"]) == 0, "a shared file read again the same way"
    out = capsys.readouterr().out
    assert "policy.md [plain]: the same text both times" in out and "1 read again: 1 the same, 0 different" in out
    assert "mine.md" not in out, "personal files only with --private"
    assert cli.main(["parse-twice", "--private"]) == 0 and "2 read again" in capsys.readouterr().out

    def drifting(self: ParserRouter, path: Path, decision: Any = None) -> ParsedDocument:
        return ParsedDocument(POLICY + "\n\nA paragraph the second reading added.", "plain", "1")
    monkeypatch.setattr(ParserRouter, "parse", drifting)
    assert cli.main(["parse-twice", "policy"]) == 1, "a difference is a failure"
    out = capsys.readouterr().out
    assert "policy.md [plain]: the text differs" in out and "0 the same, 1 different" in out
