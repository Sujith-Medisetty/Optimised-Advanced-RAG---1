"""Source code is explored LIVE (glob / grep / read / symbols), never chunked or embedded.

What must hold: answers reflect the files as they are right now; nothing outside the code roots is reachable;
sensitive files are invisible; a hostile pattern cannot hang the server; only permitted callers can use the
tools; and code files are not added to the search index.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest

from rag.app import build_app, index_paths
from rag.code.nav import CodeError, CodeNavigator
from rag.code.pysymbols import extract_symbols
from rag.config import Settings
from rag.tools import Tools

SAMPLE = '''"""Payments module."""
import os
from datetime import datetime

MAX_ATTEMPTS = 3


# Retries a failed payment.
@retry_decorator
def retry_payment(order_id, attempts=3):
    """Retry a failed payment."""
    return next_retry_delay(attempts)


class PaymentService:
    """Charges and refunds."""
    limit = 5

    def refund(self, order):
        """Issue a refund."""
        return check_refund_eligibility(order)

    async def charge(self, order):
        return self.refund(order)


if __name__ == "__main__":
    retry_payment(1)
'''
FAKE_KEY = "AKI" "AIOSFODNN7EXAMPLE"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "shop"
    (root / "orders").mkdir(parents=True)
    (root / "orders" / "payments.py").write_text(SAMPLE)
    (root / "orders" / "ledger.py").write_text("def refund(x):\n    return charge_card(x)\n")
    (root / "web").mkdir()
    (root / "web" / "app.js").write_text("function retryPayment() {\n  return fetch('/pay');\n}\n")
    (root / "Dockerfile").write_text("FROM python:3.11\n")
    (root / ".env").write_text(f"AWS_KEY={FAKE_KEY}\n")
    (root / "server.pem").write_text("-----BEGIN PRIV" "ATE KEY-----\nabc\n")
    (root / "node_modules" / "dep").mkdir(parents=True)
    (root / "node_modules" / "dep" / "index.js").write_text("function retryPayment() {}\n")
    (root / "orders" / "conf.py").write_text(f'AWS = "{FAKE_KEY}"\n')
    return root


@pytest.fixture
def nav(repo: Path) -> CodeNavigator:
    from rag.security import secrets
    return CodeNavigator([repo], redact=lambda t: secrets.redact(t)[0])


# ------------------------------------------------------------------------------------------ glob
def test_glob_finds_files_by_pattern_and_skips_ignored_and_sensitive(nav: CodeNavigator) -> None:
    assert nav.glob("*.py")["files"] == ["shop/orders/conf.py", "shop/orders/ledger.py", "shop/orders/payments.py"]
    assert nav.glob("Dockerfile")["files"] == ["shop/Dockerfile"]
    assert nav.glob("**/*.js")["files"] == ["shop/web/app.js"]  # node_modules is never searched
    everything = nav.glob("*")["files"]
    assert not any(f.endswith((".env", ".pem")) for f in everything)
    assert nav.glob("*.py", path_prefix="shop/web")["files"] == []
    assert nav.glob("*", limit=2)["truncated"] is True


# ------------------------------------------------------------------------------------------ grep
def test_grep_returns_path_line_and_text_with_context(nav: CodeNavigator) -> None:
    res = nav.grep("def refund", context_lines=1)
    got = {(m["path"], m["line"]) for m in res["matches"]}
    assert got == {("shop/orders/payments.py", 19), ("shop/orders/ledger.py", 1)}
    m = next(x for x in res["matches"] if x["path"].endswith("ledger.py"))
    assert m["after"] == ["    return charge_card(x)"] and m["before"] == []


def test_grep_options_regex_case_fixed_glob_and_files_only(nav: CodeNavigator) -> None:
    assert nav.grep(r"retry_\w+\(", glob="*.py")["matches"]
    assert not nav.grep("RETRYPAYMENT")["matches"]
    assert nav.grep("RETRYPAYMENT", ignore_case=True)["matches"]
    assert nav.grep("fetch('/pay')", fixed_string=True)["matches"][0]["path"] == "shop/web/app.js"
    assert nav.grep("a.b(", fixed_string=True)["matches"] == []  # "(" is literal, not a regex error
    only = nav.grep("refund", files_only=True)
    assert only["files"] == ["shop/orders/ledger.py", "shop/orders/payments.py"] and "matches" not in only
    assert nav.grep("retryPayment", path_prefix="shop/web")["matches"]
    assert not any("node_modules" in m["path"] for m in nav.grep("retryPayment")["matches"])


def test_grep_limits_results_and_reports_truncation(nav: CodeNavigator, repo: Path) -> None:
    (repo / "many.py").write_text("\n".join(f"x{i} = 'needle'" for i in range(100)))
    res = nav.grep("needle", limit=10)
    assert len(res["matches"]) == 10 and res["truncated"] is True


def test_an_invalid_regex_is_a_clear_error_not_a_crash(nav: CodeNavigator) -> None:
    with pytest.raises(CodeError, match="invalid pattern"):
        nav.grep("(unclosed")


def test_a_catastrophic_pattern_is_stopped_at_the_deadline(repo: Path) -> None:
    (repo / "evil.txt").write_text("a" * 40 + "!\n")
    quick = CodeNavigator([repo], search_timeout=2.0)
    started = time.monotonic()
    with pytest.raises(CodeError, match="longer than"):
        quick.grep(r"^(a+)+$", glob="evil.txt")
    assert time.monotonic() - started < 10  # the search process was killed; the server is fine
    assert quick.grep("FROM python")["matches"]  # and the next search works


def test_binary_and_oversized_files_are_skipped(nav: CodeNavigator, repo: Path) -> None:
    (repo / "blob.bin").write_bytes(b"needle\0\0\0")
    assert not nav.grep("needle")["matches"]
    with pytest.raises(CodeError, match="binary"):
        nav.read("blob.bin")


def test_secrets_inside_code_are_redacted_in_results(nav: CodeNavigator) -> None:
    hit = nav.grep("AWS")["matches"][0]
    assert FAKE_KEY not in hit["text"] and FAKE_KEY not in nav.read("orders/conf.py")["text"]


# ------------------------------------------------------------------------------------------ read
def test_read_returns_only_the_requested_lines_with_numbers(nav: CodeNavigator) -> None:
    r = nav.read("shop/orders/payments.py", 10, 12)
    assert (r["start_line"], r["end_line"]) == (10, 12)
    assert r["text"].splitlines()[0] == "   10  def retry_payment(order_id, attempts=3):"
    assert nav.read("orders/payments.py", 1, 2)["path"] == "shop/orders/payments.py"  # relative to the root works


def test_read_is_capped_and_handles_ranges_past_the_end(nav: CodeNavigator, repo: Path) -> None:
    (repo / "long.py").write_text("\n".join(f"line{i}" for i in range(2000)))
    assert nav.read("long.py", 1, 5000)["end_line"] == 400
    tail = nav.read("long.py", 1990, 2100)
    assert tail["end_line"] == 2000 and tail["total_lines"] == 2000


def test_reading_always_reflects_the_file_right_now(nav: CodeNavigator, repo: Path) -> None:
    assert "charge_card" in nav.read("orders/ledger.py")["text"]
    (repo / "orders" / "ledger.py").write_text("def refund(x):\n    return 'edited just now'\n")
    assert "edited just now" in nav.read("orders/ledger.py")["text"]  # no re-indexing step exists or is needed
    assert nav.grep("edited just now")["matches"]


def test_huge_generated_files_are_skipped_by_search_and_refused_by_read(nav: CodeNavigator, repo: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    import rag.code.nav as navmod

    (repo / "bundle.min.js").write_text("needle " * 200)
    monkeypatch.setattr(navmod, "MAX_FILE_BYTES", 500)
    assert not any(m["path"].endswith("bundle.min.js") for m in nav.grep("needle")["matches"])
    with pytest.raises(CodeError, match="larger than"):
        nav.read("bundle.min.js")


# -------------------------------------------------------------------------------- confinement
@pytest.mark.parametrize("hostile", ["/etc/passwd", "../../../etc/passwd", "shop/../../etc/hosts", "", "a\0b",
                                     "shop/.env", "shop/server.pem", "shop/node_modules/dep/index.js"])
def test_paths_outside_the_roots_or_sensitive_are_refused(nav: CodeNavigator, hostile: str) -> None:
    with pytest.raises(CodeError):
        nav.read(hostile)


def test_symlinks_cannot_lead_out_of_a_root(nav: CodeNavigator, repo: Path, tmp_path: Path) -> None:
    secret = tmp_path / "outside.txt"
    secret.write_text("top secret outside the root\n")
    (repo / "link.txt").symlink_to(secret)
    (repo / "linkdir").symlink_to(tmp_path)
    with pytest.raises(CodeError):
        nav.read("link.txt")
    with pytest.raises(CodeError):
        nav.read("linkdir/outside.txt")
    assert not nav.grep("top secret")["matches"]  # walking never follows links
    assert "shop/link.txt" not in nav.glob("*")["files"]


def test_a_scope_outside_the_roots_is_refused(nav: CodeNavigator) -> None:
    with pytest.raises(CodeError):
        nav.grep("x", path_prefix="/etc")
    with pytest.raises(CodeError):
        nav.glob("*", path_prefix="../")


# -------------------------------------------------------------------------------------- symbols
def test_symbols_are_found_live_by_bare_qualified_and_partial_name(nav: CodeNavigator) -> None:
    hits, _ = nav.find_symbol("refund")
    assert {(h.path, h.qualname) for h in hits} == {("shop/orders/payments.py", "PaymentService.refund"),
                                                    ("shop/orders/ledger.py", "refund")}
    one, _ = nav.find_symbol("PaymentService.refund")
    assert [(h.kind, h.signature, h.doc) for h in one] == [("method", "def refund(self, order):", "Issue a refund.")]
    assert {h.name for h in nav.find_symbol("pay", exact=False)[0]} >= {"retry_payment", "PaymentService"}
    assert nav.find_symbol("nonexistent")[0] == []


def test_references_and_outline(nav: CodeNavigator) -> None:
    refs, _ = nav.find_references("retry_payment")
    assert ("shop/orders/payments.py", "call", "(module)") in {(r.path, r.kind, r.context) for r in refs}
    out = nav.outline("orders/payments.py")
    assert [s["qualname"] for s in out["symbols"]] == [
        "retry_payment", "PaymentService", "PaymentService.refund", "PaymentService.charge"]
    with pytest.raises(CodeError):
        nav.outline("web/app.js")  # structure is Python-only; grep_code covers other languages


def test_symbols_follow_edits_without_any_indexing(nav: CodeNavigator, repo: Path) -> None:
    assert nav.find_symbol("brand_new")[0] == []
    time.sleep(0.01)
    (repo / "orders" / "ledger.py").write_text("def brand_new():\n    return 1\n")
    hits, _ = nav.find_symbol("brand_new")
    assert [(h.path, h.start_line) for h in hits] == [("shop/orders/ledger.py", 1)]
    assert nav.find_symbol("refund")[0][0].path.endswith("payments.py")  # the old definition is gone from ledger


def test_a_file_that_does_not_parse_has_no_symbols_but_is_still_searchable(nav: CodeNavigator, repo: Path) -> None:
    (repo / "broken.py").write_text("def oops(:\n    pass\n")
    assert extract_symbols("def oops(:\n").parsed is False
    assert nav.find_symbol("oops")[0] == []
    assert nav.grep("def oops")["matches"]


def test_reference_extraction_records_calls_attributes_and_imports_with_context() -> None:
    got = {(r.name, r.kind, r.context) for r in extract_symbols(SAMPLE).refs}
    assert ("check_refund_eligibility", "call", "PaymentService.refund") in got
    assert ("next_retry_delay", "call", "retry_payment") in got
    assert ("refund", "call", "PaymentService.charge") in got
    assert ("datetime", "import", "(module)") in got
    assert all(name not in ("print", "len", "self") for name, _, _ in got)  # builtins are noise


# ------------------------------------------------------------------------------- tools + access
def settings_for(tmp_path: Path, repo: Path, **kw: Any) -> Settings:
    return Settings(_env_file=None, data_dir=tmp_path / "data", embedder="hashing", hashing_dimension=64,  # type: ignore[call-arg]
                    reranker="lexical", index_backend="memory", code_roots=[repo], **kw)


def test_code_tools_are_deny_by_default_and_group_gated(tmp_path: Path, repo: Path) -> None:
    app = build_app(settings_for(tmp_path, repo, code_acl_groups=["dev"]))
    try:
        assert "error" in Tools(app).grep_code("refund")  # no identity
        assert "error" in Tools(app, groups=("hr",)).glob_files("*.py")
        assert Tools(app, groups=("dev",)).glob_files("*.py")["files"]
        assert Tools(app, trusted=True).read_code("orders/ledger.py")["untrusted_content"] is True
    finally:
        app.close()
    open_app = build_app(settings_for(tmp_path, repo, code_acl_groups=["*"]))
    try:
        assert Tools(open_app, groups=()).grep_code("refund")["matches"]
    finally:
        open_app.close()


def test_tools_say_so_when_no_code_roots_are_configured(tmp_path: Path) -> None:
    app = build_app(Settings(_env_file=None, data_dir=tmp_path / "data", embedder="hashing",  # type: ignore[call-arg]
                             hashing_dimension=64, reranker="lexical", index_backend="memory"))
    try:
        assert "CODE_ROOTS" in Tools(app, trusted=True).grep_code("x")["error"]
    finally:
        app.close()


def test_every_code_tool_returns_json_errors_instead_of_raising(tmp_path: Path, repo: Path) -> None:
    app = build_app(settings_for(tmp_path, repo))
    t = Tools(app, trusted=True)
    try:
        for res in (t.read_code("/etc/passwd"), t.grep_code("(bad"), t.glob_files(""), t.get_code_outline("nope.py"),
                    t.find_symbol(""), t.grep_code("x", path_prefix="/etc")):
            assert "error" in res
    finally:
        app.close()


# ------------------------------------------------------------------- code is not in the index
def test_code_files_are_not_chunked_embedded_or_indexed(tmp_path: Path, repo: Path) -> None:
    (repo / "README.md").write_text("# Shop\n\nRefunds are allowed within 45 days.\n")
    app = build_app(settings_for(tmp_path, repo))
    try:
        run = index_paths(app, [repo])
        assert run.indexed == 1  # only the README
        assert sum(v for k, v in run.skipped.items() if "not indexed" in k) >= 3
        paths = {d["path"] for d in Tools(app, trusted=True).list_documents()["documents"]}
        assert paths == {str((repo / "README.md").resolve())}
        from rag.app import doc_id_for
        assert app.index.doc_ids() == {doc_id_for(repo / "README.md")}  # no code chunk exists in the index
    finally:
        app.close()


def test_a_file_that_was_indexed_as_code_before_is_removed_on_the_next_run(tmp_path: Path, repo: Path) -> None:
    from dataclasses import replace

    from rag.app import doc_id_for
    from rag.store.manifest import DocMeta

    app = build_app(settings_for(tmp_path, repo))
    try:
        p = repo / "orders" / "ledger.py"
        meta = DocMeta(doc_id_for(p), str(p.resolve()), "ledger", "py", source_kind="code")
        app.manifest.commit(meta, [])
        assert app.manifest.get_doc(meta.doc_id) is not None
        index_paths(app, [repo], prune=True)
        assert app.manifest.get_doc(replace(meta).doc_id) is None  # the old copy is gone
    finally:
        app.close()
