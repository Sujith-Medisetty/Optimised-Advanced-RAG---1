"""Per-owner isolation: one user's private documents never reach another user, through search or any tool.

Rules under test (the single visibility rule lives in rag.index.base.visible):
  * a chunk with an owner is visible only to that owner
  * a chunk without an owner is shared: visible if its acl_groups is empty/"*" or overlaps the caller's groups
  * a caller with no stated identity sees shared public documents only (deny by default)
  * only an explicitly trusted caller is unrestricted
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from qdrant_env import settings_for
from rag.app import build_app, index_one, index_paths, meta_rules_for
from rag.config import Settings
from rag.tools import Tools


def cfg(tmp_path: Path, **kw: object) -> Settings:
    base: dict[str, object] = {"data_dir": tmp_path / "data", "embedder": "hashing", "hashing_dimension": 128,
                               "reranker": "lexical", **settings_for(tmp_path),
                               "doc_meta_rules": {"*/hr/*": {"acl_groups": "hr"}, "*/pub/*": {"acl_groups": "*"}}}
    return Settings(_env_file=None, **{**base, **kw})  # type: ignore[arg-type]


def _build_world(tmp_path: Path):  # type: ignore[no-untyped-def]
    root = tmp_path / "kb"
    for d in ("shared", "hr", "pub", "alice", "bob"):
        (root / d).mkdir(parents=True)
    (root / "shared" / "policy.md").write_text("# Policy\n\nEveryone may read the returns policy: 30 days.\n")
    (root / "hr" / "salaries.md").write_text("# Salaries\n\nThe confidential salary band is 50000.\n")
    (root / "pub" / "faq.md").write_text("# Public FAQ\n\nOur office hours are nine to five.\n")
    (root / "alice" / "notes.md").write_text("# Notes\n\nAlice private story about a zebra named Zed.\n")
    (root / "bob" / "notes.md").write_text("# Notes\n\nBob private story about a giraffe named Gil.\n")
    app = build_app(cfg(tmp_path))
    index_paths(app, [root / "shared", root / "hr", root / "pub"])
    index_paths(app, [root / "alice"], owner_id="alice")
    index_paths(app, [root / "bob"], owner_id="bob")
    yield app, root
    app.close()


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    """One indexed app for the tests of this file that only read it (building it once saves an app per test)."""
    yield from _build_world(tmp_path_factory.mktemp("world"))


@pytest.fixture
def fresh_world(tmp_path: Path):  # type: ignore[no-untyped-def]
    """Its own app, for a test that changes the files or the index."""
    yield from _build_world(tmp_path)


def names(res: dict[str, Any]) -> set[str]:
    return {Path(r["citation"]["source_path"]).parent.name + "/" + Path(r["citation"]["source_path"]).name
            for r in res["results"]}


def test_search_shows_only_own_private_documents(world) -> None:  # type: ignore[no-untyped-def]
    app, _ = world
    alice = Tools(app, groups=(), viewer="alice")
    assert "alice/notes.md" in names(alice.search_docs("private story zebra", top_k=10))
    assert not any(n.startswith("bob/") for n in names(alice.search_docs("private story giraffe Gil", top_k=10)))
    bob = Tools(app, groups=(), viewer="bob")
    assert not any(n.startswith("alice/") for n in names(bob.search_docs("private story zebra Zed", top_k=10)))


def test_same_filename_for_two_owners_resolves_to_own_copy(world) -> None:  # type: ignore[no-untyped-def]
    app, root = world
    a = Tools(app, groups=(), viewer="alice").get_document_outline("notes.md")
    b = Tools(app, groups=(), viewer="bob").get_document_outline("notes.md")
    assert Path(a["path"]) == (root / "alice" / "notes.md").resolve()
    assert Path(b["path"]) == (root / "bob" / "notes.md").resolve()


def test_tools_deny_by_default_and_only_trusted_is_unrestricted(world) -> None:  # type: ignore[no-untyped-def]
    app, _ = world
    anon = Tools(app)  # no identity stated
    listed = {Path(d["path"]).parent.name for d in anon.list_documents()["documents"]}
    assert listed == {"shared", "pub"}  # public shared documents only: no hr, no owned documents
    assert "error" in anon.get_document_outline("alice/notes.md")
    trusted = Tools(app, trusted=True)
    assert {Path(d["path"]).parent.name for d in trusted.list_documents()["documents"]} == {
        "shared", "hr", "pub", "alice", "bob"}


def test_group_members_see_group_documents_but_not_private_ones(world) -> None:  # type: ignore[no-untyped-def]
    app, _ = world
    hr = Tools(app, groups=("hr",), viewer="alice")
    listed = {Path(d["path"]).parent.name for d in hr.list_documents()["documents"]}
    assert listed == {"shared", "hr", "pub", "alice"}


def test_explicit_public_acl_is_public_in_every_tool(world) -> None:  # type: ignore[no-untyped-def]
    app, _ = world
    anon = Tools(app, groups=())
    assert "error" not in anon.get_document_outline("pub/faq.md")
    assert "pub/faq.md" in names(anon.search_docs("office hours", top_k=10))


def test_chunk_context_cannot_cross_owners(world) -> None:  # type: ignore[no-untyped-def]
    app, _ = world
    bob_hit = Tools(app, groups=(), viewer="bob").search_docs("giraffe Gil", top_k=3)["results"][0]
    alice = Tools(app, groups=(), viewer="alice")
    assert "error" in alice.get_chunk_context(bob_hit["chunk_id"])
    assert "error" not in Tools(app, groups=(), viewer="bob").get_chunk_context(bob_hit["chunk_id"])


def test_chunk_without_a_manifest_entry_is_not_served(fresh_world) -> None:  # type: ignore[no-untyped-def]
    app, root = fresh_world
    hit = Tools(app, groups=()).search_docs("returns policy", top_k=3)["results"][0]
    doc_id = app.index.get([hit["chunk_id"]])[0].doc_id
    app.manifest.remove(doc_id)  # an orphan: still in the index, unknown to the manifest
    assert "error" in Tools(app, groups=()).get_chunk_context(hit["chunk_id"])


def test_restricted_callers_never_see_chunks_that_lack_an_owner_field(world) -> None:  # type: ignore[no-untyped-def]
    app, _ = world
    from rag.index.base import SearchFilter

    flt = SearchFilter(acl_groups=(), viewer="x")
    vector = [0.1] * 128
    shared = next(h for h in app.index.search_dense(vector, flt, 200) if h.payload["owner_id"] == "")
    # an old point written before owners existed has no owner: a restricted caller must not get it
    app.index.update_payload({shared.chunk_id: {"owner_id": None}})
    assert shared.chunk_id not in {h.chunk_id for h in app.index.search_dense(vector, flt, 200)}
    assert shared.chunk_id in {h.chunk_id for h in app.index.search_dense(vector, None, 200)}  # trusted still can


def test_a_personal_upload_of_source_code_is_not_indexed(tmp_path: Path) -> None:
    up = tmp_path / "up"
    up.mkdir()
    (up / "script.py").write_text("def helper():\n    return 1\n")
    app = build_app(cfg(tmp_path))
    run = index_one(app, up / "script.py", owner_id="alice")
    app.close()
    assert run.indexed == 0 and sum(run.skipped.values()) == 1  # source code is never indexed


def test_overlapping_rules_cannot_make_a_restricted_document_public() -> None:
    rules = {"*/team/*": {"product": "x"}, "*/team/hr/*": {"acl_groups": "hr"}}
    meta = meta_rules_for(Path("/data/team/hr/pay.md"), rules)
    assert meta.get("acl_groups") == "hr" and meta.get("product") == "x"


def test_index_one_takes_an_owner_and_rejects_symlinks(tmp_path: Path) -> None:
    (tmp_path / "up").mkdir()
    real = tmp_path / "secret.md"
    real.write_text("# Secret\n\nNot for upload.\n")
    link = tmp_path / "up" / "link.md"
    link.symlink_to(real)
    app = build_app(cfg(tmp_path))
    run = index_one(app, link, owner_id="alice")
    assert run.indexed == 0 and run.skipped.get("symlink") == 1
    own = tmp_path / "up" / "mine.md"
    own.write_text("# Mine\n\nMy own zebra story.\n")
    assert index_one(app, own, owner_id="alice").indexed == 1
    assert Tools(app, groups=(), viewer="alice").search_docs("zebra story")["results"]
    assert not Tools(app, groups=(), viewer="bob").search_docs("zebra story")["results"]
    app.close()


def test_the_model_cannot_choose_whose_files_it_sees() -> None:
    """Who the tools run as is set by the server from the logged-in person; no tool takes an owner, user or group."""
    from rag.api.agent import TOOL_NAMES, tool_specs

    for spec in tool_specs(TOOL_NAMES):
        params = set(spec["input_schema"]["properties"])
        assert not params & {"viewer", "owner", "owner_id", "user", "user_id", "groups", "acl_groups", "trusted",
                             "all_users"}, spec["name"]
