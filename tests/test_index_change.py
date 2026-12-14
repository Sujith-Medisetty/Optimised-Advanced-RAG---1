"""Change regression (to-do 30): every test run records which index it measured (agent_eval.index_state), so after
files are read again, cut into a new passage size or embedded with another model, the scorecard marks the older runs
and the regression check says it is comparing before and after the change. No keys: offline embeddings."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rag.app import build_app, index_paths
from rag.config import Settings
from rag.eval.agent_eval import index_state

TEXT = "# Policy\n\n" + "\n\n".join(f"## Part {i}\n\n" + " ".join(f"word{i}x{j}" for j in range(120))
                                    for i in range(6))


def settings(tmp_path: Path, **kw: Any) -> Settings:
    base: dict[str, Any] = {"data_dir": tmp_path / "data", "embedder": "hashing", "hashing_dimension": 64,
                            "reranker": "lexical", "index_backend": "memory", "store_path": tmp_path / "store.sqlite"}
    return Settings(_env_file=None, **{**base, **kw})  # type: ignore[arg-type]


def state_after(tmp_path: Path, root: Path, **kw: Any) -> tuple[str, list[str]]:
    app = build_app(settings(tmp_path, **kw))
    try:
        index_paths(app, [root])
        st = index_state(app.manifest, None, app.identity)
        return st["state"], st["docs"]
    finally:
        app.close()


def test_the_index_state_changes_only_when_the_files_index_changes(tmp_path: Path) -> None:
    root = tmp_path / "kb"
    root.mkdir()
    (root / "policy.md").write_text(TEXT)
    (root / "other.md").write_text("# Other\n\nNothing to see.\n")
    first, docs = state_after(tmp_path, root)
    assert len(docs) == 2
    assert state_after(tmp_path, root)[0] == first  # indexed again, nothing changed: the same index
    cut, _ = state_after(tmp_path, root, chunk_target_tokens=150, chunk_max_tokens=200, chunk_min_tokens=40)
    assert cut != first  # a new passage size, once the files are read again
    (root / "policy.md").write_text(TEXT + "\n\nA new closing line.\n")
    edited, _ = state_after(tmp_path, root, chunk_target_tokens=150, chunk_max_tokens=200, chunk_min_tokens=40)
    assert edited != cut  # an edited file
    # another embedding model is another index, even for unchanged files (a new collection, every file embedded again)
    embedded, _ = state_after(tmp_path, root, chunk_target_tokens=150, chunk_max_tokens=200, chunk_min_tokens=40,
                              hashing_dimension=128)
    assert embedded not in (first, cut, edited)


def test_a_run_scoped_to_one_file_is_not_marked_when_another_file_changes(tmp_path: Path) -> None:
    root = tmp_path / "kb"
    root.mkdir()
    (root / "policy.md").write_text(TEXT)
    (root / "other.md").write_text("# Other\n\nNothing to see.\n")
    app = build_app(settings(tmp_path))
    try:
        index_paths(app, [root])
        other = frozenset(d for d in app.manifest.doc_ids() if "other" in app.manifest.get_doc(d)[0].source_path)
        before = index_state(app.manifest, other, app.identity)
        (root / "policy.md").write_text(TEXT + "\n\nChanged.\n")
        index_paths(app, [root])
        assert index_state(app.manifest, frozenset(before["docs"]), app.identity) == before
    finally:
        app.close()
