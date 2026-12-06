"""One test per defect found in review. Each of these failed before its fix."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag import tables
from rag.app import build_app, index_paths, title_of
from rag.config import Settings
from rag.ingest.chunker import ChunkerConfig
from rag.ingest.pipeline import IngestConfig, chunk_markdown, for_parser
from rag.parsing.router import ParserRouter, RouterConfig
from rag.security.secrets import upload_blocker
from rag.tools import Tools

ROOT = Path(__file__).resolve().parent.parent
FAKE_KEY = "AKIA" + "ABCDEFGHIJKLMNOP"
SMALL = IngestConfig(chunker=ChunkerConfig(target_tokens=60, max_tokens=120, min_tokens=20))


def settings(tmp_path: Path, **kw: object) -> Settings:
    base: dict[str, object] = {"data_dir": tmp_path / "data", "index_backend": "memory", "hashing_dimension": 128}
    return Settings(_env_file=None, **{**base, **kw})  # type: ignore[arg-type]


def authored(md: str) -> str:
    return "\n".join(c.text for c in chunk_markdown(md, for_parser(IngestConfig(), "plain")))


def paths(app) -> list[str]:  # type: ignore[no-untyped-def]
    return sorted(Path(d["path"]).name for d in Tools(app, trusted=True).list_documents()["documents"])


# ------------------------------------------------------------------------------- configuration
def test_env_example_loads_as_written(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    s = Settings(_env_file=ROOT / ".env.example")
    assert s.store_path is None and s.trace_path is None
    assert s.voyage_output_dimension is None and s.tool_acl_groups is None


def test_empty_acl_setting_still_means_anonymous(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TOOL_ACL_GROUPS", "")
    assert Settings(_env_file=None).tool_acl_groups == ""


# ------------------------------------------------------------------------------------- secrets
def test_file_and_table_tools_never_return_secrets(tmp_path: Path) -> None:
    root = tmp_path / "kb"
    root.mkdir()
    (root / "conf.py").write_text(f'AWS = "{FAKE_KEY}"\n')
    (root / "users.csv").write_text(f"name,password,note\nbob,hunter2-Zq9!x,{FAKE_KEY}\n")
    app = build_app(settings(tmp_path, code_roots=[root], code_acl_groups=["*"]))
    index_paths(app, [root])
    tools = Tools(app, ())
    seen = json.dumps([
        tools.read_code("conf.py"), tools.grep_code("AWS"), tools.query_table("users.csv", "select * from t"),
        tools.search_docs("users bob password"),
    ])
    assert FAKE_KEY not in seen and "hunter2" not in seen
    assert "use query_table" in tools.read_file_range("users.csv")["error"]


def test_files_with_secrets_are_not_uploaded_to_managed_parsers(tmp_path: Path) -> None:
    class Managed:
        name, version, calls = "azure", "1", 0

        def supports(self, path: Path) -> bool:
            return True

        def parse(self, path: Path):  # type: ignore[no-untyped-def]
            Managed.calls += 1
            raise AssertionError("must not be called")

    page = tmp_path / "page.html"
    page.write_text(f"<p>key {FAKE_KEY}</p>")
    router = ParserRouter({"azure": Managed()}, RouterConfig(default="azure"), upload_blocker=upload_blocker)
    with pytest.raises(Exception, match="not uploaded"):
        router.parse(page)
    assert Managed.calls == 0


# ------------------------------------------------------------------------- pruning and removal
def test_prune_does_not_touch_a_sibling_folder_with_a_shared_prefix(tmp_path: Path) -> None:
    for folder, name in (("docs", "a.md"), ("docs-old", "b.md")):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / name).write_text("# T\n\nsome text\n")
    app = build_app(settings(tmp_path))
    index_paths(app, [tmp_path / "docs", tmp_path / "docs-old"])
    assert index_paths(app, [tmp_path / "docs"], prune=True).pruned == 0
    assert paths(app) == ["a.md", "b.md"]


@pytest.mark.parametrize("leave_empty_folder", [False, True])
def test_prune_keeps_documents_when_a_folder_is_missing_or_empty(tmp_path: Path, leave_empty_folder: bool) -> None:
    root = tmp_path / "kb"
    root.mkdir()
    (root / "a.md").write_text("# T\n\nsome text\n")
    app = build_app(settings(tmp_path))
    index_paths(app, [root])
    root.rename(tmp_path / "moved")
    if leave_empty_folder:
        root.mkdir()
    run = index_paths(app, [root], prune=True)
    assert run.pruned == 0 and run.warnings and paths(app) == ["a.md"]


def test_prune_still_removes_deleted_files(tmp_path: Path) -> None:
    root = tmp_path / "kb"
    root.mkdir()
    for name in ("a.md", "b.md"):
        (root / name).write_text("# T\n\nsome text\n")
    app = build_app(settings(tmp_path))
    index_paths(app, [root])
    (root / "b.md").unlink()
    assert index_paths(app, [root], prune=True).pruned == 1 and paths(app) == ["a.md"]


def test_an_emptied_file_stops_being_searchable(tmp_path: Path) -> None:
    root = tmp_path / "kb"
    root.mkdir()
    (root / "a.md").write_text("# Walrus\n\nThe walrus has tusks.\n")
    app = build_app(settings(tmp_path))
    index_paths(app, [root])
    assert app.index.count() == 1
    (root / "a.md").write_text("")
    index_paths(app, [root])
    assert app.index.count() == 0 and not Tools(app, trusted=True).search_docs("walrus tusks")["results"]


def test_a_single_file_can_be_indexed_and_pruned(tmp_path: Path) -> None:
    f = tmp_path / "a.md"
    f.write_text("# T\n\nsome text\n")
    app = build_app(settings(tmp_path))
    assert index_paths(app, [f]).indexed == 1
    assert index_paths(app, [f], prune=True).pruned == 0 and paths(app) == ["a.md"]


# --------------------------------------------------------------------------- cleanup, chunking
def test_repeated_lines_in_authored_text_are_content() -> None:
    md = "".join(f"## v{i}\n\nChange {i}.\n\nNo breaking changes here.\n\n" for i in range(9))
    assert authored(md).count("No breaking changes here.") == 9


@pytest.mark.parametrize("md,needle", [
    ("# T\n\nStart comments with `<!--` in HTML.\n\nIMPORTANT text after.\n\nEnd `-->` here.\n", "IMPORTANT"),
    ("# T\n\nAn unclosed <!-- marker.\n\nIMPORTANT text after.\n", "IMPORTANT"),
    ("# T\n\n<!-- hidden\nstill hidden --> IMPORTANT tail\n", "IMPORTANT"),
    ("# A\n\nbody\n\n## TODO remove v1\n", "TODO remove v1"),
    ("- step one\n    ```\n    alpha\n    beta\n    ```\n", "alpha\n"),
    ("---\ntitle: X\nowner: Y\n---\n\n# H\n\nbody\n", "title: X\nowner: Y"),
])
def test_cleanup_loses_no_content(md: str, needle: str) -> None:
    assert needle in authored(md)


def test_underlined_headings_start_sections() -> None:
    chunks = chunk_markdown("Billing\n=======\n\nBody.\n\nRefunds\n-------\n\nMore.\n")
    assert [c.section_path for c in chunks] == [("Billing",), ("Billing", "Refunds")]


@pytest.mark.parametrize("md", ["```\n" + "x=1; " * 600 + "\n```\n", "字" * 3000])
def test_no_chunk_exceeds_the_limit(md: str) -> None:
    assert max(c.tokens for c in chunk_markdown(md, SMALL)) <= 150


def test_line_numbers_point_into_the_original_file() -> None:
    src = "# Title\n\n<!-- note\n-->\nline one\nline two\n\n\n\n## Sec\n\nTarget sentence\nwrapped here.\n"
    hit = next(c for c in chunk_markdown(src) if "Target" in c.text)
    cited = src.split("\n")[hit.start_line:hit.end_line]
    assert cited[0] == "## Sec" and cited[-1] == "wrapped here."


def test_title_ignores_comments_inside_code() -> None:
    assert title_of("```bash\n# install\n```\n\ntext\n", Path("setup_guide.md")) == "setup guide"
    assert title_of("Real Title\n==========\n", Path("x.md")) == "Real Title"


# -------------------------------------------------------------------------------------- tables
def test_leading_zeros_survive_and_runaway_queries_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = tmp_path / "z.csv"
    f.write_text("zip,n\n" + "00501,1\n" * 300)
    assert tables.query(f, "select zip from t limit 1")["rows"] == [["00501"]]
    monkeypatch.setattr(tables, "QUERY_TIMEOUT_SECONDS", 0.05)
    with pytest.raises(tables.QueryError, match="stopped"):
        tables.query(f, "select count(*) from t a, t b, t c, t d")


# ------------------------------------------------------------------------- design issues fixed
def test_unchanged_chunks_keep_their_ids_even_when_most_of_a_document_changes(tmp_path: Path) -> None:
    f = tmp_path / "a.md"
    f.write_text("".join(f"## S{i}\n\nOriginal text {i}.\n\n" for i in range(5)))
    app = build_app(settings(tmp_path))
    index_paths(app, [f])
    doc = app.manifest.doc_ids()[0]
    before = [c.chunk_id for c in app.manifest.chunks(doc)]
    f.write_text("".join(f"## S{i}\n\n{'Original' if i < 2 else 'Rewritten'} text {i}.\n\n" for i in range(5)))
    run = index_paths(app, [f])
    assert (run.kept, run.added) == (2, 3) and [c.chunk_id for c in app.manifest.chunks(doc)][:2] == before[:2]


def test_changing_keyword_settings_rewrites_vectors_without_new_ids(tmp_path: Path) -> None:
    f = tmp_path / "a.md"
    f.write_text("# T\n\nwalrus facts\n")
    app = build_app(settings(tmp_path))
    index_paths(app, [f])
    chunk = app.manifest.chunks(app.manifest.doc_ids()[0])[0].chunk_id
    old = app.index._records[chunk].sparse  # type: ignore[attr-defined]
    app.writer.encoder.avg_len = app.settings.sparse_avg_len = 20.0
    run = index_paths(app, [f])
    assert run.embedded == 0 and app.index._records[chunk].sparse != old  # type: ignore[attr-defined]


def test_unused_cached_vectors_can_be_removed(tmp_path: Path) -> None:
    f = tmp_path / "a.md"
    f.write_text("# T\n\nfirst\n")
    app = build_app(settings(tmp_path))
    index_paths(app, [f])
    f.write_text("# T\n\nsecond\n")
    index_paths(app, [f])
    assert app.writer.collect_garbage() == 1 and app.writer.collect_garbage() == 0
    assert app.searcher.search("second").results


def test_read_section_includes_subsections(tmp_path: Path) -> None:
    f = tmp_path / "a.md"
    f.write_text("# Billing\n\nintro\n\n## Refunds\n\ndetail\n\n# Other\n\nnope\n")
    app = build_app(settings(tmp_path))
    index_paths(app, [f])
    text = Tools(app, trusted=True).read_section("a.md", "Billing")["text"]
    assert "intro" in text and "detail" in text and "nope" not in text
    assert "error" in Tools(app, trusted=True).read_section("a.md", "Missing")


def test_every_worksheet_is_searchable_and_queryable(tmp_path: Path) -> None:
    from openpyxl import Workbook

    root = tmp_path / "kb"
    root.mkdir()
    wb = Workbook()
    first = wb.active
    first.title = "Orders"
    first.append(["id", "total"])
    first.append([1, 5])
    second = wb.create_sheet("Walruses")
    second.append(["name"])
    second.append(["tusker"])
    wb.save(root / "book.xlsx")
    app = build_app(settings(tmp_path))
    index_paths(app, [root])
    tools = Tools(app, trusted=True)
    assert any("tusker" in r["text"] for r in tools.search_docs("walruses tusker")["results"])
    assert tools.query_table("book.xlsx", "select name from t", sheet="Walruses")["rows"] == [["tusker"]]
    assert "sheets are" in tools.query_table("book.xlsx", "select 1", sheet="Nope")["error"]


def test_other_languages_are_searchable_as_code(tmp_path: Path) -> None:
    root = tmp_path / "kb"
    root.mkdir()
    (root / "pay.ts").write_text("export function retryPayment(id: string) { return id }\n")
    app = build_app(settings(tmp_path, code_roots=[root], code_acl_groups=["*"]))
    index_paths(app, [root])
    hit = Tools(app, trusted=True).grep_code("retryPayment")["matches"][0]
    assert hit["path"].endswith("pay.ts") and hit["line"] == 1


def test_page_numbers_survive_text_merged_across_pages() -> None:
    from types import SimpleNamespace as NS

    from rag.parsing.docling_parser import _mark_pages, _page_comments

    text = "First page sentence. This one runs over the page end. Second page text. Fourth page text."
    item = NS(text=text, prov=[NS(page_no=1, charspan=(0, 35)), NS(page_no=2, charspan=(35, 70)),
                               NS(page_no=4, charspan=(text.index("Fourth"), len(text)))])
    _mark_pages(NS(iterate_items=lambda: [(item, 0)]))
    chunks = chunk_markdown(_page_comments(item.text), SMALL)
    assert (chunks[0].page_start, chunks[-1].page_end) == (1, 4)
    joined = " ".join(c.text for c in chunks)
    assert "runs over the page end." in joined  # the sentence is not cut
