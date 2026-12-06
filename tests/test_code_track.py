"""Python code track: symbol-aware chunking, the symbol index, and code search end to end."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from helpers import scale
from rag.app import build_app, index_paths
from rag.code.pychunk import analyze_python, chunk_plain_code
from rag.code.symbols import SymbolIndex
from rag.config import Settings
from rag.ingest.chunker import ChunkerConfig
from rag.store.manifest import DocMeta, SqliteStore
from stack import make_stack, observable

SMALL = ChunkerConfig(target_tokens=60, max_tokens=120, min_tokens=20)
TINY = ChunkerConfig(target_tokens=30, max_tokens=45, min_tokens=10)
ROOT = Path(__file__).resolve().parent.parent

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


def symbols_of(chunks):  # type: ignore[no-untyped-def]
    return [(c.symbol, c.symbol_kind) for c in chunks]


# ------------------------------------------------------------------------------------ chunking
def test_one_chunk_per_symbol_with_decorators_and_leading_comments() -> None:
    chunks, _ = analyze_python(SAMPLE, "pkg/payments.py", ChunkerConfig())
    assert symbols_of(chunks) == [("(module)", "module"), ("retry_payment", "function"),
                                  ("PaymentService", "class"), ("(module)", "module")]
    fn = chunks[1]
    assert fn.text.startswith("# Retries a failed payment.\n@retry_decorator\ndef retry_payment")
    assert fn.section_path == ("pkg/payments.py", "retry_payment") and fn.language == "python"
    assert chunks[0].text.splitlines()[0] == '"""Payments module."""'  # imports + constants stay together
    assert 'if __name__ == "__main__"' in chunks[3].text


def test_a_large_class_becomes_a_header_chunk_plus_one_chunk_per_method() -> None:
    chunks, symbols = analyze_python(SAMPLE, "pkg/payments.py", TINY)
    named = [c.symbol for c in chunks]
    assert "PaymentService (header)" in named and "PaymentService.refund" in named and "PaymentService.charge" in named
    header = next(c for c in chunks if c.symbol == "PaymentService (header)")
    assert "limit = 5" in header.text and "def refund" not in header.text
    assert [d.qualname for d in symbols.defs] == ["retry_payment", "PaymentService", "PaymentService.refund",
                                                  "PaymentService.charge"]
    assert {d.kind for d in symbols.defs if "." in d.qualname} == {"method"}


def test_an_oversized_function_is_split_into_contiguous_parts() -> None:
    body = "\n".join(f"    value_{i} = compute({i}) + other_function_call({i * 2}, extra_argument_{i})" for i in range(80))
    src = f"def big():\n{body}\n    return value_0\n"
    chunks, _ = analyze_python(src, "m.py", SMALL)
    assert len(chunks) > 2 and all("big (part" in (c.symbol or "") for c in chunks)
    assert chunks[0].start_line == 0 and chunks[-1].end_line == len(src.rstrip("\n").split("\n"))
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert a.end_line == b.start_line  # no gap, no overlap
    assert "".join(c.text for c in chunks).count("value_") == sum(
        line.count("value_") for line in src.split("\n"))  # nothing lost or duplicated


def test_nested_classes_and_functions_get_qualified_names() -> None:
    src = "class Outer:\n    class Inner:\n        def deep(self):\n            def local():\n                pass\n"
    _, syms = analyze_python(src, "n.py", ChunkerConfig())
    assert [d.qualname for d in syms.defs] == ["Outer", "Outer.Inner", "Outer.Inner.deep", "Outer.Inner.deep.local"]


def test_a_file_that_does_not_parse_is_still_indexed_line_by_line() -> None:
    chunks, syms = analyze_python("def broken(:\n    pass\nprint('still searchable')\n", "bad.py", ChunkerConfig())
    assert chunks and "still searchable" in chunks[0].text and syms.defs == []
    assert chunks[0].symbol == "(unparsed)"


def test_empty_and_whitespace_files() -> None:
    assert analyze_python("", "e.py")[0] == [] and analyze_python("\n\n  \n", "e.py")[0] == []


def test_plain_code_files_chunk_by_lines_with_their_language() -> None:
    yaml = "services:\n" + "\n".join(f"  svc{i}:\n    image: app:{i}\n    ports: ['{8000 + i}:80']" for i in range(60))
    chunks = chunk_plain_code(yaml, "deploy/compose.yml", SMALL, "yml")
    assert len(chunks) > 3 and {c.language for c in chunks} == {"yml"}
    assert "\n".join(c.text for c in chunks).count("image: app:") == 60


def test_references_record_calls_attributes_and_imports_with_their_context() -> None:
    _, syms = analyze_python(SAMPLE, "p.py", ChunkerConfig())
    got = {(r.name, r.kind, r.context) for r in syms.refs}
    assert ("check_refund_eligibility", "call", "PaymentService.refund") in got
    assert ("next_retry_delay", "call", "retry_payment") in got
    assert ("refund", "call", "PaymentService.charge") in got
    assert ("datetime", "import", "(module)") in got and ("retry_payment", "call", "(module)") in got
    assert all(r.name not in ("print", "len", "self") for r in syms.refs)  # builtins are noise


def test_the_chunker_handles_every_python_file_in_this_repository_without_losing_a_line() -> None:
    """Real-world check: all of our own source and tests. Every non-blank line must land in some chunk."""
    files = sorted((ROOT / "src").rglob("*.py")) + sorted((ROOT / "tests").glob("*.py"))
    assert len(files) > 50
    for f in files:
        src = f.read_text(encoding="utf-8")
        chunks, syms = analyze_python(src, f.name, ChunkerConfig())
        if not src.strip():
            continue
        assert chunks, f
        joined = "\n".join(c.text for c in chunks)
        for line in src.split("\n"):
            assert not line.strip() or line in joined, f"{f.name}: lost line {line!r}"
        assert [c.ordinal for c in chunks] == list(range(len(chunks)))
        assert all(d.start_line <= d.end_line for d in syms.defs)


# ------------------------------------------------------------------------------- symbol index
@pytest.fixture
def symbol_index(tmp_path: Path) -> SymbolIndex:
    idx = SymbolIndex(SqliteStore(":memory:"))
    _, syms = analyze_python(SAMPLE, "/src/payments.py", ChunkerConfig())
    idx.replace_file(syms)
    _, other = analyze_python("def refund(x):\n    return charge_card(x)\n\nclass Ledger:\n    def refund(self):\n"
                              "        pass\n", "/src/ledger.py", ChunkerConfig())
    idx.replace_file(other)
    return idx


def test_find_symbol_by_bare_name_qualified_name_and_substring(symbol_index: SymbolIndex) -> None:
    bare = {(h.path, h.qualname) for h in symbol_index.find_symbol("refund")}
    assert bare == {("/src/payments.py", "PaymentService.refund"), ("/src/ledger.py", "refund"),
                    ("/src/ledger.py", "Ledger.refund")}
    qualified = symbol_index.find_symbol("PaymentService.refund")
    assert [(h.path, h.kind, h.signature) for h in qualified] == [
        ("/src/payments.py", "method", "def refund(self, order):")]
    assert qualified[0].doc == "Issue a refund."
    assert {h.name for h in symbol_index.find_symbol("pay", exact=False)} >= {"retry_payment", "PaymentService"}
    assert symbol_index.find_symbol("nonexistent") == []


def test_find_references_and_outline(symbol_index: SymbolIndex) -> None:
    refs = symbol_index.find_references("retry_payment")
    assert {(r.path, r.kind, r.context) for r in refs} >= {("/src/payments.py", "call", "(module)")}
    assert symbol_index.find_references("PaymentService.refund", kinds=("call",))
    assert [h.qualname for h in symbol_index.outline("/src/payments.py")][0] == "retry_payment"
    assert symbol_index.outline("/nope.py") == []


def test_replacing_and_removing_a_file_leaves_no_stale_symbols(symbol_index: SymbolIndex) -> None:
    _, new = analyze_python("def only_one():\n    pass\n", "/src/payments.py", ChunkerConfig())
    symbol_index.replace_file(new)
    assert [h.qualname for h in symbol_index.outline("/src/payments.py")] == ["only_one"]
    assert symbol_index.find_references("check_refund_eligibility") == []
    symbol_index.remove_file("/src/payments.py")
    assert symbol_index.outline("/src/payments.py") == [] and symbol_index.find_symbol("only_one") == []
    assert symbol_index.find_symbol("Ledger.refund")  # the other file is untouched


# ------------------------------------------------------------------------------- end to end
def make_repo(root: Path) -> None:
    (root / ".git").mkdir(parents=True)
    pkg = root / "orders"
    pkg.mkdir()
    (pkg / "refunds.py").write_text(textwrap.dedent('''
        """Refund rules."""
        PHYSICAL_WINDOW_DAYS = 45


        def check_refund_eligibility(order, now):
            """Return how much of the order is still refundable."""
            return order.total if (now - order.delivered).days <= PHYSICAL_WINDOW_DAYS else 0


        def authorise_refund(order, amount, now):
            """Validate a refund request or raise."""
            if amount > check_refund_eligibility(order, now):
                raise ValueError("refund window expired")
            return amount
    ''').lstrip())
    (pkg / "retries.py").write_text("RETRY_DELAYS = (60, 300, 1800)\n\n\ndef next_retry_delay(n):\n    return RETRY_DELAYS[n]\n")
    (root / "docker-compose.yml").write_text("services:\n  api:\n    image: orderflow:latest\n    ports: ['8000:8000']\n")
    (root / "README.md").write_text("# Orders\n\nRefund policy documentation lives here.\n")


@pytest.fixture
def repo_app(tmp_path: Path):  # type: ignore[no-untyped-def]
    repo = tmp_path / "shop"
    make_repo(repo)
    cfg = Settings(_env_file=None, data_dir=tmp_path / "data", embedder="hashing", hashing_dimension=128,
                   reranker="lexical", index_backend="memory")
    app = build_app(cfg)
    yield app, repo
    app.close()


def test_a_repository_is_indexed_with_code_docs_and_config(repo_app) -> None:  # type: ignore[no-untyped-def]
    app, repo = repo_app
    run = index_paths(app, [repo])
    assert run.indexed == 4 and not run.failed
    kinds = {app.manifest.get_doc(d)[0].source_kind for d in app.manifest.doc_ids()}  # type: ignore[index]
    assert kinds == {"doc", "code"}
    names = {app.manifest.get_doc(d)[0].title for d in app.manifest.doc_ids()}  # type: ignore[index]
    assert "shop/orders/refunds.py" in names and "shop/docker-compose.yml" in names  # repo-relative citations


def test_code_search_finds_functions_by_identifier_and_by_description(repo_app) -> None:  # type: ignore[no-untyped-def]
    from rag.index.base import SearchFilter

    app, repo = repo_app
    index_paths(app, [repo])
    code_only = SearchFilter(source_kinds=("code",))
    top = app.searcher.search("authorise_refund", code_only).results[0]
    assert top.citation.section.endswith("authorise_refund") and "raise ValueError" in top.text
    top = app.searcher.search("validate a refund request or raise", code_only).results[0]
    assert "authorise_refund" in top.text
    cfg = app.searcher.search("api image ports", code_only).results[0]
    assert "docker-compose.yml" in cfg.citation.source_path
    docs_only = app.searcher.search("refund", SearchFilter(source_kinds=("doc",)))
    assert all(r.citation.source_path.endswith("README.md") for r in docs_only.results)


def test_editing_one_function_re_embeds_one_chunk_and_refreshes_symbols(repo_app) -> None:  # type: ignore[no-untyped-def]
    app, repo = repo_app
    index_paths(app, [repo])
    f = repo / "orders" / "refunds.py"
    f.write_text(f.read_text().replace("PHYSICAL_WINDOW_DAYS = 45", "PHYSICAL_WINDOW_DAYS = 60"))
    run = index_paths(app, [repo])
    assert run.indexed == 1 and run.embedded <= 2 and run.kept >= 1
    assert app.symbols.find_symbol("authorise_refund")
    f.write_text(f.read_text() + "\n\ndef brand_new_helper():\n    return 1\n")
    index_paths(app, [repo])
    assert app.symbols.find_symbol("brand_new_helper")


def test_deleting_a_code_file_removes_its_chunks_and_symbols(repo_app) -> None:  # type: ignore[no-untyped-def]
    app, repo = repo_app
    index_paths(app, [repo])
    (repo / "orders" / "retries.py").unlink()
    run = index_paths(app, [repo], prune=True)
    assert run.pruned == 1
    assert app.symbols.find_symbol("next_retry_delay") == []
    assert app.index.count() == sum(len(app.manifest.chunks(d)) for d in app.manifest.doc_ids())


def test_python_files_that_do_not_parse_are_indexed_not_dropped(repo_app) -> None:  # type: ignore[no-untyped-def]
    app, repo = repo_app
    (repo / "orders" / "broken.py").write_text("def oops(:\n    pass\nSECRET_FEATURE_FLAG = 'enabled'\n")
    run = index_paths(app, [repo])
    assert not run.failed
    assert any("SECRET_FEATURE_FLAG" in r.text for r in app.searcher.search("SECRET_FEATURE_FLAG").results)


# ---------------------------------------------------------- the exactness guarantee for code
FUNCS = [f"def func_{i}(x):\n    \"\"\"Function number {i}.\"\"\"\n    total = x + {i}\n    return total * {i + 2}\n"
         for i in range(10)]


@settings(max_examples=scale(40), deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.lists(st.integers(0, 9), min_size=2, max_size=8), st.lists(st.integers(0, 9), min_size=2, max_size=8),
       st.sampled_from(["memory"] * 7 + ["qdrant"]))  # 1 in 8 on the server: each example creates a collection
def test_incremental_code_update_equals_fresh_index(before: list[int], after: list[int], backend: str) -> None:
    def source(ids: list[int]) -> str:
        return "import os\n\n\n" + "\n\n".join(FUNCS[i] for i in ids)

    def chunks_for(ids: list[int]):  # type: ignore[no-untyped-def]
        return analyze_python(source(ids), "pkg/mod.py", SMALL)[0]

    meta = DocMeta("d1", "/data/pkg/mod.py", "pkg/mod.py", "py", source_kind="code")
    inc = make_stack(backend)
    inc.writer.sync(meta, chunks_for(before))
    inc.writer.sync(meta, chunks_for(after))
    fresh = make_stack(backend)
    fresh.writer.sync(meta, chunks_for(after))
    assert observable(inc) == observable(fresh)
    assert inc.raw_index.count() == fresh.raw_index.count()
