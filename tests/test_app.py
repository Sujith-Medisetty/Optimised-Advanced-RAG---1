"""End-to-end tests of the application layer: indexing a folder, searching, evaluating, and the CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from qdrant_env import require_server, settings_for
from rag.app import build_app, doc_id_for, index_paths, meta_rules_for, title_of
from rag.cli import main
from rag.config import Settings
from rag.eval.golden import evaluate, load_golden
from rag.index.base import SearchFilter

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures" / "orderflow_docs"
GOLDEN = ROOT / "eval" / "orderflow_golden.json"


def settings(tmp_path: Path, **kw: object) -> Settings:
    base: dict[str, object] = {"data_dir": tmp_path / "data", "embedder": "hashing", "hashing_dimension": 128,
                               "reranker": "lexical", **settings_for(tmp_path)}
    return Settings(_env_file=None, **{**base, **kw})  # type: ignore[arg-type]


def write(root: Path, rel: str, text: str) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


DOC_A = "# Refund Policy\n\nPhysical goods can be refunded within 45 days of delivery.\n\n" + "\n\n".join(
    f"Detail paragraph {i} explains topic number {i * 7} in some depth." for i in range(30))
DOC_B = "# Shipping\n\nOrders ship within two business days from the nearest warehouse.\n"


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "docs"
    write(root, "refunds.md", DOC_A)
    write(root, "sub/shipping.md", DOC_B)
    write(root, "sub/image.png", "not really an image")
    return root


# ------------------------------------------------------------------------------------ helpers
def test_title_and_doc_id_helpers(tmp_path: Path) -> None:
    assert title_of("intro\n\n# The Title #\n\nbody", Path("x.md")) == "The Title"
    assert title_of("no heading", Path("my_cool-doc.md")) == "my cool doc"
    p = write(tmp_path, "a.md", "x")
    assert doc_id_for(p) == doc_id_for(p) and len(doc_id_for(p)) == 32 and doc_id_for(p) != doc_id_for(tmp_path / "b.md")


def test_meta_rules_merge_with_the_first_rule_winning_per_key() -> None:
    rules = {"*/legacy/*": {"doc_version": "v1"}, "*/docs/*": {"doc_version": "v2", "product": "p"}}
    assert meta_rules_for(Path("/x/docs/legacy/a.md"), rules) == {"doc_version": "v1", "product": "p"}
    assert meta_rules_for(Path("/x/docs/a.md"), rules) == {"doc_version": "v2", "product": "p"}
    assert meta_rules_for(Path("/x/other/a.md"), rules) == {}


# --------------------------------------------------------------------------------- indexing
def test_indexing_a_folder_end_to_end(tmp_path: Path, corpus: Path) -> None:
    app = build_app(settings(tmp_path))
    try:
        run = index_paths(app, [corpus])
        assert (run.seen, run.indexed, run.unchanged, run.failed) == (2, 2, 0, [])
        assert run.skipped == {"excluded": 1}
        assert run.added == app.index.count() >= 2 and run.embedded > 0
        resp = app.searcher.search("how long can physical goods be refunded")
        assert "45 days" in resp.results[0].text and resp.results[0].citation.doc_title == "Refund Policy"
    finally:
        app.close()


def test_reindexing_an_unchanged_folder_does_nothing(tmp_path: Path, corpus: Path) -> None:
    app = build_app(settings(tmp_path))
    try:
        index_paths(app, [corpus])
        again = index_paths(app, [corpus])
        assert (again.indexed, again.unchanged, again.embedded, again.added, again.removed) == (0, 2, 0, 0, 0)
    finally:
        app.close()


def test_state_persists_across_restarts(tmp_path: Path, corpus: Path) -> None:
    cfg = settings(tmp_path)
    app = build_app(cfg)
    index_paths(app, [corpus])
    n = app.index.count()
    app.close()
    app2 = build_app(cfg)  # a new process: reads the SQLite manifest and the on-disk Qdrant store
    try:
        assert app2.index.count() == n and len(app2.manifest.doc_ids()) == 2
        again = index_paths(app2, [corpus])
        assert again.unchanged == 2 and again.embedded == 0
        assert "45 days" in app2.searcher.search("refund physical goods days").results[0].text
    finally:
        app2.close()


def test_editing_one_file_embeds_only_what_changed(tmp_path: Path, corpus: Path) -> None:
    app = build_app(settings(tmp_path))
    try:
        index_paths(app, [corpus])
        write(corpus, "refunds.md", DOC_A.replace("45 days", "60 days"))
        run = index_paths(app, [corpus])
        assert (run.indexed, run.unchanged) == (1, 1)
        assert 1 <= run.added <= 3 and run.embedded <= 3 and run.kept >= 1
        top = app.searcher.search("how long can physical goods be refunded").results[0].text
        assert "60 days" in top and "45 days" not in top
    finally:
        app.close()


def test_deleting_a_file_is_only_noticed_with_prune(tmp_path: Path, corpus: Path) -> None:
    app = build_app(settings(tmp_path))
    try:
        index_paths(app, [corpus])
        (corpus / "sub" / "shipping.md").unlink()
        assert index_paths(app, [corpus]).pruned == 0 and len(app.manifest.doc_ids()) == 2
        run = index_paths(app, [corpus], prune=True)
        assert run.pruned == 1 and len(app.manifest.doc_ids()) == 1
        assert app.index.count() == len(app.manifest.chunks(app.manifest.doc_ids()[0]))
    finally:
        app.close()


def test_prune_never_touches_documents_outside_the_indexed_roots(tmp_path: Path, corpus: Path) -> None:
    other = tmp_path / "elsewhere"
    write(other, "keep.md", "# Keep\n\nThis document lives in another root and must survive pruning.\n")
    app = build_app(settings(tmp_path))
    try:
        index_paths(app, [corpus, other])
        run = index_paths(app, [corpus], prune=True)
        assert run.pruned == 0 and len(app.manifest.doc_ids()) == 3
    finally:
        app.close()


def test_metadata_rules_drive_filters(tmp_path: Path, corpus: Path) -> None:
    cfg = settings(tmp_path, doc_meta_rules={"*/sub/*": {"doc_version": "v1", "product": "ship", "acl_groups": "ops"}})
    app = build_app(cfg)
    try:
        index_paths(app, [corpus])
        s = app.searcher
        assert {r.citation.doc_title for r in s.search("orders ship warehouse", SearchFilter(products=("ship",))).results} == {"Shipping"}
        assert s.search("orders ship", SearchFilter(acl_groups=())).results and all(
            r.citation.doc_title != "Shipping" for r in s.search("orders ship", SearchFilter(acl_groups=())).results)
        assert s.search("orders ship", SearchFilter(acl_groups=("ops",), doc_versions=("v1",))).results[0].citation.doc_title == "Shipping"
        write(corpus, "sub/shipping.md", DOC_B)  # same text...
        cfg2 = settings(tmp_path, doc_meta_rules={"*/sub/*": {"doc_version": "v2", "product": "ship"}})
        app.close()
        app = build_app(cfg2)  # ...but the rules changed: metadata is patched, nothing is re-embedded
        run = index_paths(app, [corpus])
        assert run.meta_updated == 1 and run.indexed == 0 and run.embedded == 0
        assert app.searcher.search("orders ship", SearchFilter(doc_versions=("v2",))).results[0].citation.doc_title == "Shipping"
    finally:
        app.close()


def test_an_unreadable_file_is_reported_not_fatal(tmp_path: Path, corpus: Path) -> None:
    bad = write(corpus, "broken.pdf", "this is not a pdf")
    app = build_app(settings(tmp_path, parser_default="llamaparse"))
    try:
        run = index_paths(app, [corpus])
        assert run.indexed == 2 and len(run.failed) == 1 and run.failed[0][0] == str(bad)
    finally:
        app.close()


def test_an_interrupted_update_is_repaired_by_the_next_index_run(tmp_path: Path, corpus: Path) -> None:
    app = build_app(settings(tmp_path))
    try:
        index_paths(app, [corpus])
        doc_id = doc_id_for(corpus / "refunds.md")
        app.manifest.mark_dirty(doc_id)  # as if the process died mid-update
        victim = app.manifest.chunks(doc_id)[0].chunk_id
        app.index.delete([victim])
        run = index_paths(app, [corpus])
        assert run.indexed == 1 and not app.manifest.is_dirty(doc_id)
        assert victim in app.index.chunk_ids(doc_id)
    finally:
        app.close()


def test_unknown_component_names_fail_with_a_helpful_message(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="EMBEDDER"):
        build_app(settings(tmp_path, embedder="gpt"))
    with pytest.raises(ValueError, match="RERANKER"):
        build_app(settings(tmp_path, reranker="magic"))
    with pytest.raises(ValueError, match="INDEX_BACKEND"):
        build_app(settings(tmp_path, index_backend="pinecone"))
    with pytest.raises(ValueError, match="API key"):
        build_app(settings(tmp_path, embedder="voyage", voyage_embed_model="m"))


def test_changing_the_embedding_setup_uses_a_new_index_and_asks_for_a_re_index(tmp_path: Path, corpus: Path) -> None:
    app = build_app(settings(tmp_path, hashing_dimension=128))
    index_paths(app, [corpus])
    old_collection = app.collection
    assert not app.reindex_pending
    app.close()
    other = build_app(settings(tmp_path, hashing_dimension=256))  # the old vectors are not reused or corrupted
    assert other.collection != old_collection and other.reindex_pending
    # the old collection held a copy of every file and can never be searched again: it is deleted
    from qdrant_client import QdrantClient
    client = QdrantClient(url=str(settings(tmp_path).qdrant_url))
    assert not client.collection_exists(old_collection)
    client.close()
    assert other.manifest.doc_ids() == []  # nothing is claimed to be indexed in the new, empty index
    other.close()
    again = build_app(settings(tmp_path, hashing_dimension=256))  # the same setup again is not "pending"
    assert again.collection == other.collection and not again.reindex_pending
    again.close()


# ------------------------------------------------------------------------------ evaluation gate
def test_retrieval_quality_does_not_regress_on_the_golden_set(tmp_path: Path) -> None:
    """A floor under the offline stack. Real components (Voyage + a managed reranker) should beat it clearly.
    If a change to chunking, tokenization, fusion or reranking drops these numbers, this test fails."""
    app = build_app(settings(tmp_path), ephemeral=True)
    index_paths(app, [FIXTURES])
    report = evaluate(lambda q, f: app.searcher.search(q, f), load_golden(GOLDEN))
    s = report.summary()
    assert s["questions"] == 60 and s["answerable"] == 54
    assert s["hit@5"] >= 0.88 and s["hit@8"] >= 0.90 and s["mrr"] >= 0.70, s
    types = report.by_type()
    assert types["exact-identifier"]["hit@3"] == 1.0 and types["multi-source"]["hit@5"] == 1.0


def test_evaluation_is_reproducible(tmp_path: Path) -> None:
    def run() -> dict[str, object]:
        app = build_app(settings(tmp_path), ephemeral=True)
        index_paths(app, [FIXTURES])
        return evaluate(lambda q, f: app.searcher.search(q, f), load_golden(GOLDEN)).summary()

    assert run() == run()


def test_threshold_sweep_is_monotonic(tmp_path: Path) -> None:
    app = build_app(settings(tmp_path), ephemeral=True)
    index_paths(app, [FIXTURES])
    rows = evaluate(lambda q, f: app.searcher.search(q, f), load_golden(GOLDEN)).threshold_sweep([0.1, 0.3, 0.5, 0.9])
    wrong = [r[1] for r in rows]
    right = [r[2] for r in rows]
    assert wrong == sorted(wrong) and right == sorted(right)  # stricter threshold: more refusals of both kinds
    assert rows[0][1] == 0.0


def test_abstaining_works_end_to_end_on_the_golden_set(tmp_path: Path) -> None:
    app = build_app(settings(tmp_path, search_min_rerank_score=0.2), ephemeral=True)
    index_paths(app, [FIXTURES])
    report = evaluate(lambda q, f: app.searcher.search(q, f), load_golden(GOLDEN))
    assert report.false_abstain_rate() <= 0.05
    assert (report.abstain_rate_unanswerable() or 0) >= 0.3


# ------------------------------------------------------------------------------------------ CLI
@pytest.fixture
def cli_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for k, v in {"DATA_DIR": str(tmp_path / "data"), "EMBEDDER": "hashing", "HASHING_DIMENSION": "128",
                 "RERANKER": "lexical", "INDEX_BACKEND": "qdrant", "QDRANT_URL": require_server(),
                 "QDRANT_COLLECTION": str(settings_for(tmp_path)["qdrant_collection"])}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_cli_index_search_status_roundtrip(cli_env: Path, corpus: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["index", str(corpus)]) == 0
    out = capsys.readouterr().out
    assert "2 indexed" in out and "skipped 1 x excluded" in out
    assert main(["index", str(corpus)]) == 0
    assert "2 unchanged" in capsys.readouterr().out
    assert main(["search", "how long can physical goods be refunded", "--lines", "5"]) == 0
    out = capsys.readouterr().out
    assert "Refund Policy" in out and "refunds.md" in out and "45 days" in out
    assert main(["search", "refund", "--json", "--top-k", "2"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["results"]) == 2 and payload["results"][0]["citation"]["doc_title"]
    assert main(["status"]) == 0
    assert "documents=2" in capsys.readouterr().out


def test_cli_search_filters_and_abstention(cli_env: Path, corpus: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["index", str(corpus)])
    capsys.readouterr()
    assert main(["search", "refund", "--path-prefix", str(corpus / "sub")]) == 0
    out = capsys.readouterr().out
    assert "shipping.md" in out and "refunds.md" not in out
    assert main(["search", "refund", "--doc-version", "v99"]) == 0
    assert "NO ANSWER" in capsys.readouterr().out


def test_cli_eval_prints_a_report(cli_env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["eval", str(GOLDEN), "--docs", str(FIXTURES), "--misses", "2", "--json", str(cli_env / "r.json")]) == 0
    out = capsys.readouterr().out
    assert "Questions: 60 (54 answerable)" in out and "By type:" in out and "threshold sweep" in out
    assert json.loads((cli_env / "r.json").read_text())["answerable"] == 54


def test_cli_index_requires_paths(cli_env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["index"]) == 2
    assert "No paths" in capsys.readouterr().err


def test_commands_use_the_workspace_settings_and_gc_needs_no_key(cli_env: Path, corpus: Path,
                                                                 capsys: pytest.CaptureFixture[str]) -> None:
    """A setting saved on the Settings page applies to commands too, so a command can never see a different
    embedding setup than the server (that would start the index over); `rag gc` embeds nothing and needs no key."""
    from rag.api.db import AppDB
    from rag.cli import workspace_settings
    from rag.config import load_settings

    assert main(["index", str(corpus)]) == 0
    capsys.readouterr()
    data = load_settings().data_dir
    db = AppDB(data / "app.db")
    try:
        db.put_setting("workspace", "search_top_k", "3", False, "test")
    finally:
        db.close()
    assert workspace_settings().search_top_k == 3 and load_settings().search_top_k != 3
    assert main(["gc"]) == 0 and "removed 0" in capsys.readouterr().out
    assert main(["status"]) == 0 and "documents=2" in capsys.readouterr().out  # nothing was started over
