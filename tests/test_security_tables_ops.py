"""Secrets scanning, table handling, rate limiting, tracing and backup."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag import tables
from rag.app import build_app, index_paths
from rag.backup import backup, restore
from rag.config import Settings
from rag.embedding.hashing import HashingEmbedder
from rag.embedding.ratelimit import RateLimitedEmbedder
from rag.security.secrets import REDACTED, redact, scan

ROOT = Path(__file__).resolve().parent.parent


def cfg(tmp_path: Path, **kw: object) -> Settings:
    base: dict[str, object] = {"data_dir": tmp_path / "data", "embedder": "hashing", "hashing_dimension": 128,
                               "reranker": "lexical", "index_backend": "memory"}
    return Settings(_env_file=None, **{**base, **kw})  # type: ignore[arg-type]


# ----------------------------------------------------------------------------------- secrets
SECRETS = {
    "aws-access-key": "key = AKI" "AIOSFODNN7EXAMPLE",
    "github-token": "GH=ghp" "_abcdefghijklmnopqrstuvwxyz0123456789",
    "slack-token": "SLACK=xox" "b-123456789012-abcdefghijkl",
    "google-api-key": "k = AIz" "aSyA1234567890abcdefghijklmnopqrstuv",
    "anthropic-or-openai-key": "OPENAI=sk-" "abcdefghijklmnopqrstuvwx",
    "jwt": "t=eyJ" "hbGciOiJIUzI1NiJ9.eyJ" "zdWIiOiIxMjM0NTY3ODkwIn0.abcdefghijklmnop",
    "connection-string-password": "DB=postgres://admin:s3cretPassw0rd@db.example.com/app",
    "credential-assignment": 'password = "Tr0ub4dor&3xK9qLmZ!"',
    "private-key": "-----BEGIN RSA PRIV" "ATE KEY-----\nMIIEowIBAAKCAQEA1234\n-----END RSA PRIVATE KEY-----",
}


@pytest.mark.parametrize("kind,text", sorted(SECRETS.items()))
def test_each_secret_type_is_found_and_redacted(kind: str, text: str) -> None:
    found = scan(text)
    assert kind in {f.kind for f in found}, found
    red, _ = redact(text)
    assert REDACTED in red
    assert red.count("\n") == text.count("\n")  # citations never shift
    for needle in ("AKIAIOSFODNN7", "ghp_abcdef", "xox" "b-1234", "AIzaSyA1234", "sk-abcdef", "eyJhbGci", "s3cretPassw0rd",
                   "Tr0ub4dor", "MIIEowIB"):
        assert needle not in red


def test_previews_never_contain_the_secret() -> None:
    for text in SECRETS.values():
        for f in scan(text):
            assert len(f.preview) < 30 and "…" in f.preview


def test_normal_text_and_placeholders_are_not_flagged() -> None:
    clean = """
    # Configuration
    api_key = "your-api-key-here"
    password: ${DB_PASSWORD}
    token = os.environ["TOKEN"]
    secret = "changeme-please"
    The password must be at least twelve characters long.
    url = https://example.com/path?x=1
    def reset_password(user): ...
    """
    assert scan(clean) == []


def test_this_repositorys_own_source_and_docs_have_no_false_positives() -> None:
    for f in [*(ROOT / "src").rglob("*.py"), *(ROOT / "tests" / "fixtures").rglob("*.md"), ROOT / "README.md"]:
        assert scan(f.read_text(encoding="utf-8")) == [], f


def test_redaction_is_idempotent_and_finds_line_numbers() -> None:
    text = "a\nb\nkey = AKI" "AIOSFODNN7EXAMPLE\nd"
    once, found = redact(text)
    assert found[0].line == 3 and redact(once)[0] == once and scan(once) == []


def test_redact_mode_indexes_the_document_without_the_secret(tmp_path: Path) -> None:
    root = tmp_path / "docs"
    root.mkdir()
    (root / "ops.md").write_text("# Ops\n\nThe deployment token is ghp" "_abcdefghijklmnopqrstuvwxyz0123456789 and "
                                 "the retry limit is 3 attempts.\n")
    app = build_app(cfg(tmp_path))
    run = index_paths(app, [root])
    assert run.indexed == 1 and run.secrets_redacted == 1
    stored = " ".join(c.text for d in app.manifest.doc_ids() for c in app.manifest.chunks(d))
    assert "ghp_abcdef" not in stored and "retry limit is 3 attempts" in stored
    assert all("ghp_abcdef" not in r.text for r in app.searcher.search("deployment token ghp" "_abcdefghijklmnop").results)
    app.close()


def test_skip_mode_refuses_the_file_and_removes_it_if_it_was_indexed_before(tmp_path: Path) -> None:
    root = tmp_path / "docs"
    root.mkdir()
    f = root / "ops.md"
    f.write_text("# Ops\n\nThe retry limit is 3 attempts.\n")
    app = build_app(cfg(tmp_path, secrets_action="skip"))
    assert index_paths(app, [root]).indexed == 1
    f.write_text("# Ops\n\nThe retry limit is 3 attempts. key = AKI" "AIOSFODNN7EXAMPLE\n")
    run = index_paths(app, [root])
    assert run.indexed == 0 and run.secrets_skipped == 1 and any("secrets" in k for k in run.skipped)
    assert app.manifest.doc_ids() == [] and app.index.count() == 0  # the old, now-unsafe version is gone
    app.close()


def test_off_mode_leaves_text_untouched(tmp_path: Path) -> None:
    root = tmp_path / "docs"
    root.mkdir()
    (root / "a.md").write_text("# A\n\nkey = AKI" "AIOSFODNN7EXAMPLE\n")
    app = build_app(cfg(tmp_path, secrets_action="off"))
    assert index_paths(app, [root]).secrets_redacted == 0
    assert "AKIAIOSFODNN7" in " ".join(c.text for c in app.manifest.chunks(app.manifest.doc_ids()[0]))
    app.close()


# ------------------------------------------------------------------------------------- tables
@pytest.fixture
def csv_file(tmp_path: Path) -> Path:
    p = tmp_path / "refunds.csv"
    rows = ["Order ID,Amount (GBP),Status,Region"] + [
        f"A{i},{10 + i},{'paid' if i % 3 else 'refunded'},{'UK' if i % 2 else 'EU'}" for i in range(1, 101)]
    p.write_text("\n".join(rows))
    return p


def test_summary_describes_columns_statistics_and_samples(csv_file: Path) -> None:
    s = tables.summarize(csv_file)
    assert s.startswith("# refunds.csv") and "100 rows and 4 columns" in s
    assert "`amount_gbp`" in s and "numeric, min 11, max 110" in s
    assert "`status` (original name: Status): text, 2 distinct values, e.g. paid, refunded" in s
    assert s.count("| A") == tables.SAMPLE_ROWS


def test_query_runs_real_sql_over_the_whole_file(csv_file: Path) -> None:
    r = tables.query(csv_file, "SELECT status, COUNT(*) AS n, SUM(amount_gbp) AS total FROM t GROUP BY status "
                               "ORDER BY status")
    assert r["columns"] == ["status", "n", "total"]
    assert r["rows"] == [["paid", 67, sum(10 + i for i in range(1, 101) if i % 3)],
                         ["refunded", 33, sum(10 + i for i in range(1, 101) if not i % 3)]]
    assert tables.query(csv_file, "SELECT * FROM t", limit=10)["truncated"] is True


@pytest.mark.parametrize("sql", ["DROP TABLE t", "DELETE FROM t", "INSERT INTO t VALUES (1,2,3,4)",
                                 "UPDATE t SET status='x'", "ATTACH DATABASE '/tmp/x.db' AS x",
                                 "PRAGMA table_info(t)", "CREATE TABLE u (a INT)", "SELECT 1; SELECT 2",
                                 "COPY t TO '/tmp/stolen.csv'", "SET enable_external_access=true", "INSTALL httpfs"])
def test_only_select_is_allowed(csv_file: Path, sql: str) -> None:
    with pytest.raises(tables.QueryError, match="only a single SELECT"):
        tables.query(csv_file, sql)
    assert tables.query(csv_file, "SELECT COUNT(*) FROM t")["rows"] == [[100]]  # still intact


def test_xlsx_and_tsv_are_supported_and_headers_are_cleaned(tmp_path: Path) -> None:
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.append(["Order #", "Total", "Total", None])
    ws.append(["A1", 5, 6, "x"])
    ws.append(["A2", 7, 8, "y"])
    p = tmp_path / "book.xlsx"
    wb.save(p)
    assert tables.query(p, 'SELECT "order", total, total_2 FROM t ORDER BY "order"')["rows"] == [["A1", 5, 6], ["A2", 7, 8]]
    t = tmp_path / "x.tsv"
    t.write_text("a\tb\n1\t2\n3\t4\n")
    assert tables.query(t, "SELECT SUM(b) FROM t")["rows"] == [[6]]
    assert tables.supports(p) and tables.supports(t) and not tables.supports(tmp_path / "x.parquet")


def test_empty_and_ragged_tables(tmp_path: Path) -> None:
    empty = tmp_path / "e.csv"
    empty.write_text("")
    assert "Empty table" in tables.summarize(empty) and tables.query(empty, "SELECT 1")["rows"] == []
    ragged = tmp_path / "r.csv"
    ragged.write_text("a,b,c\n1,2\n3,4,5,6\n")
    assert tables.query(ragged, "SELECT a, b, c FROM t")["rows"] == [[1, 2, None], [3, 4, 5]]


def test_a_data_file_is_searchable_by_its_column_names_and_updates_cheaply(tmp_path: Path, csv_file: Path) -> None:
    app = build_app(cfg(tmp_path))
    run = index_paths(app, [csv_file.parent])
    assert run.indexed == 1
    top = app.searcher.search("which table has region and refunded status columns").results[0]
    assert top.citation.source_path.endswith("refunds.csv") and "`region`" in top.text and "`status`" in top.text
    csv_file.write_text(csv_file.read_text() + "\nA101,500,paid,UK")
    again = index_paths(app, [csv_file.parent])
    assert again.indexed == 1 and again.embedded <= 2
    app.close()


# -------------------------------------------------------------------------------- rate limiting
def test_rate_limiter_spaces_document_batches_but_never_delays_queries() -> None:
    clock = {"t": 0.0}
    sleeps: list[float] = []

    def sleep(s: float) -> None:
        sleeps.append(s)
        clock["t"] += s

    e = RateLimitedEmbedder(HashingEmbedder(dimension=16), max_rpm=60, clock=lambda: clock["t"], sleep=sleep)
    e.embed_documents(["a"])  # first call is free
    e.embed_documents(["b"])
    e.embed_documents(["c"])
    assert sleeps == [pytest.approx(1.0), pytest.approx(1.0)]
    e.embed_query("q")
    assert len(sleeps) == 2  # queries are interactive and never throttled
    clock["t"] += 10  # idle time earns the budget back
    e.embed_documents(["d"])
    assert len(sleeps) == 2
    assert e.dimension == 16 and e.model == "hashing" and e.version
    with pytest.raises(ValueError):
        RateLimitedEmbedder(HashingEmbedder(), 0)


def test_the_embedder_is_wrapped_when_a_limit_is_configured(tmp_path: Path) -> None:
    app = build_app(cfg(tmp_path, embed_max_rpm=600))
    assert isinstance(app.embedder, RateLimitedEmbedder)
    app.close()


# ----------------------------------------------------------------------------------- tracing
def test_every_search_can_be_traced_as_one_json_line(tmp_path: Path) -> None:
    root = tmp_path / "docs"
    root.mkdir()
    (root / "a.md").write_text("# A\n\nRefunds take 45 days.\n")
    trace = tmp_path / "logs" / "trace.jsonl"
    app = build_app(cfg(tmp_path, trace_path=trace))
    index_paths(app, [root])
    app.searcher.search("how long are refunds")
    app.searcher.search("")
    lines = [json.loads(x) for x in trace.read_text().splitlines()]
    assert len(lines) == 2
    assert lines[0]["query"] == "how long are refunds" and lines[0]["results"][0]["path"].endswith("a.md")
    assert lines[0]["latency_ms"] >= 0 and lines[0]["candidates"]["fused"] >= 1
    assert lines[1]["abstained"] is True and lines[1]["reason"] == "empty query"
    app.close()


# ------------------------------------------------------------------------------------ backup
def test_backup_and_restore_round_trip_preserves_search_and_the_paid_cache(tmp_path: Path) -> None:
    import httpx

    from qdrant_env import settings_for

    root = tmp_path / "docs"
    root.mkdir()
    (root / "a.md").write_text("# A\n\nPhysical goods can be refunded within 45 days.\n\n" + "More detail here. " * 40)
    settings = cfg(tmp_path, **settings_for(tmp_path))
    app = build_app(settings)
    index_paths(app, [root])
    before = [r.text for r in app.searcher.search("refunded within 45 days").results]
    cached = len(app.cache)  # type: ignore[arg-type]
    app.close()

    info = backup(settings, tmp_path / "bk")
    assert "store.sqlite" in info["files"] and any("reconcile" in n for n in info["notes"])
    with pytest.raises(FileExistsError):
        backup(settings, tmp_path / "bk")  # never overwrite a backup

    import shutil
    shutil.rmtree(settings.data_dir)  # disaster: the local state AND the search index are gone
    httpx.delete(f"{settings.qdrant_url}/collections/{settings.qdrant_collection}", timeout=30)
    restore(settings, tmp_path / "bk")
    app2 = build_app(settings)
    assert not app2.searcher.search("refunded within 45 days").results  # the index is empty until reconciled
    report = app2.writer.reconcile()
    assert report.missing_restored >= 1
    assert [r.text for r in app2.searcher.search("refunded within 45 days").results] == before
    assert len(app2.cache) == cached  # type: ignore[arg-type]
    again = index_paths(app2, [root])
    assert again.unchanged == 1 and again.embedded == 0  # and nothing was paid for again
    app2.close()
    with pytest.raises(FileExistsError):
        restore(settings, tmp_path / "bk")  # refuses to clobber live state unless forced
    restore(settings, tmp_path / "bk", force=True)


def test_backup_says_what_it_cannot_cover(tmp_path: Path) -> None:
    info = backup(cfg(tmp_path, qdrant_url="http://qdrant:6333", manifest_backend="postgres", index_backend="qdrant"),
                  tmp_path / "bk2")
    assert any("Qdrant" in n for n in info["notes"]) and any("Postgres" in n for n in info["notes"])


@pytest.mark.parametrize("form", ["read_csv('{p}')", "'{p}'", "read_text('{p}')", "glob('{d}/*')"])
def test_a_query_cannot_read_any_file_but_the_one_the_tool_opened(csv_file: Path, tmp_path: Path, form: str) -> None:
    other = tmp_path / "someone-elses.csv"
    other.write_text("secret\nTOPSECRET\n")
    with pytest.raises(tables.QueryError, match="Permission"):
        tables.query(csv_file, "SELECT * FROM " + form.format(p=other, d=tmp_path))


def test_a_csv_of_only_blank_lines_and_separators_is_empty_and_text_after_them_is_not(tmp_path: Path) -> None:
    blank = tmp_path / "b.csv"
    blank.write_text("\n , ,\n;;\n\"\",\"\"\n")
    assert tables.query(blank, "SELECT 1")["rows"] == []
    late = tmp_path / "l.csv"
    late.write_bytes(b"\n\n,,\nname,city\nZo\xe9,Paris\n")  # cp1252 text after blank lines
    assert tables.query(late, "SELECT name FROM t")["rows"] == [["Zoé"]]
