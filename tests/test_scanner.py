from __future__ import annotations

from pathlib import Path

from rag.discovery.classify import classify
from rag.discovery.scanner import build_report


def _make(tmp: Path) -> Path:
    (tmp / "docs").mkdir()
    (tmp / "docs" / "a.md").write_text("# A\nhello world\n" * 20)
    (tmp / "docs" / "a_copy.md").write_text("# A\nhello world\n" * 20)  # duplicate
    (tmp / "docs" / "b.txt").write_text("different\n" * 30)
    (tmp / "img.png").write_bytes(b"\x89PNG" + b"0" * 100)
    repo = tmp / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (repo / "m.py").write_text("def f():\n    return 1\n")
    (repo / ".venv").mkdir()
    (repo / ".venv" / "x.py").write_text("ignored = True\n")
    (repo / "node_modules").mkdir()
    (repo / "node_modules" / "y.js").write_text("ignored\n")
    return tmp


def test_classify() -> None:
    assert classify(Path("a.py"))[0] == "code_python"
    assert classify(Path("a.pdf"))[0] == "doc"
    assert classify(Path("a.xlsx"))[0] == "data"
    assert classify(Path("a.png"))[0] == "excluded"
    assert classify(Path("a.mp4"))[0] == "excluded"


def test_extensionless_text_files_are_classified_by_name() -> None:
    for name in ("Makefile", "Dockerfile", ".gitignore", ".env.example", "LICENSE"):
        assert classify(Path(name))[0] == "config", name


def test_scan_counts_and_ignores(tmp_path: Path) -> None:
    root = _make(tmp_path)
    report, records = build_report([root])
    paths = {Path(r.path).name for r in records}
    assert "x.py" not in paths and "y.js" not in paths and "HEAD" not in paths
    assert report.by_kind["code_python"]["files"] == 1
    assert report.by_kind["excluded"]["files"] == 1
    assert len(report.repos) == 1


def test_duplicates_detected_but_all_records_kept(tmp_path: Path) -> None:
    root = _make(tmp_path)
    report, records = build_report([root])
    assert report.duplicate_files == 1 and report.duplicate_groups == 1
    names = [Path(r.path).name for r in records]
    assert "a.md" in names and "a_copy.md" in names  # nothing dropped: both keep citations
    assert report.est_tokens_deduped < report.est_tokens


def test_excluded_media_is_metadata_only(tmp_path: Path) -> None:
    root = _make(tmp_path)
    _, records = build_report([root])
    png = next(r for r in records if r.ext == ".png")
    assert png.status == "metadata_only" and png.est_tokens == 0


def test_ragignore_respected(tmp_path: Path) -> None:
    root = _make(tmp_path)
    ignore = tmp_path.parent / (tmp_path.name + ".ragignore")
    ignore.write_text("docs/b.txt\n")
    _, records = build_report([root], ragignore=ignore)
    assert "b.txt" not in {Path(r.path).name for r in records}
