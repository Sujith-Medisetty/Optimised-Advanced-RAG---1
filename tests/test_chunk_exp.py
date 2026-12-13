"""The chunk-size experiment's copies never touch the live index (eval/chunk_exp.py)."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag.config import Settings
from rag.eval import chunk_exp


def settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path, qdrant_collection="chunks", index_backend="memory")


def test_a_copy_has_its_own_folder_collection_and_sizes(tmp_path: Path) -> None:
    upd = chunk_exp.copy_settings(settings(tmp_path), 300)
    assert upd["data_dir"] == tmp_path / "eval" / "chunk-exp" / "300"
    assert upd["store_path"] == upd["data_dir"] / "store.sqlite"
    assert upd["qdrant_collection"] == "evalchunks_300" and upd["trace_path"] is None
    assert (upd["chunk_target_tokens"], upd["chunk_max_tokens"], upd["chunk_min_tokens"]) == (300, 480, 72)
    live = chunk_exp.copy_settings(settings(tmp_path), 500)
    assert (live["chunk_max_tokens"], live["chunk_min_tokens"]) == (800, 120), "500 keeps the live settings"


def test_a_copy_never_uses_the_live_collection(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        chunk_exp.copy_settings(Settings(data_dir=tmp_path, qdrant_collection="evalchunks_300"), 300)
    with pytest.raises(ValueError):
        chunk_exp.copy_settings(settings(tmp_path), 50)


def test_clean_deletes_only_the_copy_folder(tmp_path: Path) -> None:
    s = settings(tmp_path)
    d = chunk_exp.copy_dir(s, 300)
    d.mkdir(parents=True)
    (d / "store.sqlite").write_text("x")
    (tmp_path / "store.sqlite").write_text("live")
    chunk_exp.clean(s, 300)
    assert not d.exists() and (tmp_path / "store.sqlite").read_text() == "live"


def test_the_copy_reads_the_live_parse_cache(tmp_path: Path) -> None:
    s = settings(tmp_path)
    (tmp_path / "parse_cache").mkdir()
    (tmp_path / ".embed_dimension").write_text('{"model": "m", "dimension": 1024}')
    d = chunk_exp.copy_dir(s, 800)
    chunk_exp._share_parse_cache(s, d)
    assert (d / "parse_cache").is_symlink() and (d / "parse_cache").resolve() == (tmp_path / "parse_cache").resolve()
    assert (d / ".embed_dimension").read_text() == (tmp_path / ".embed_dimension").read_text()
