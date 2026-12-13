from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from rag.config import Settings
from rag.discovery.scanner import PdfProbe
from rag.interfaces import ParsedDocument, ParserError
from rag.net import request_with_retries
from rag.parsing.azure_di import AzureDocIntelParser
from rag.parsing.cache import ParseCache, parse_with_cache
from rag.parsing.factory import build_router
from rag.parsing.llamaparse import LlamaParseParser
from rag.parsing.plain import PlainTextParser
from rag.parsing.router import ParserRouter, RouterConfig


class FakeParser:
    def __init__(self, name: str, exts: set[str], fail: bool = False, version: str = "1") -> None:
        self.name, self.version, self._exts, self._fail = name, version, exts, fail
        self.calls = 0

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in self._exts

    def parse(self, path: Path) -> ParsedDocument:
        self.calls += 1
        if self._fail:
            raise ParserError(f"{self.name} exploded")
        return ParsedDocument(f"# parsed by {self.name}", self.name, self.version, pages=3)


def _probe(has_text: bool, pages: int = 10):  # type: ignore[no-untyped-def]
    return lambda _p: PdfProbe(pages, 7, 7 if has_text else 0, 1000.0 if has_text else 0.0)


def _router(cfg: RouterConfig, probe=None, **parsers: FakeParser) -> ParserRouter:  # type: ignore[no-untyped-def]
    reg = {"plain": PlainTextParser(), **parsers}
    return ParserRouter(reg, cfg, probe=probe or _probe(True))


PDF = Path("/data/report.pdf")


# --------------------------------------------------------------------------------------- routing
def test_default_parser_is_used_for_normal_pdf() -> None:
    r = _router(RouterConfig(default="local"), local=FakeParser("local", {".pdf"}))
    d = r.decide(PDF)
    assert d.parser == "local" and d.chain == ("local",)


def test_text_formats_never_leave_the_machine() -> None:
    r = _router(
        RouterConfig(default="azure", by_ext={}),
        azure=FakeParser("azure", {".pdf", ".md"}),
    )
    assert r.decide(Path("/data/notes.md")).parser == "plain"


def test_scanned_pdf_goes_to_hard_parser() -> None:
    r = _router(
        RouterConfig(default="local", hard="azure"), probe=_probe(False),
        local=FakeParser("local", {".pdf"}), azure=FakeParser("azure", {".pdf"}),
    )
    d = r.decide(PDF)
    assert d.parser == "azure" and "no text layer" in d.reason


def test_scanned_pdf_stays_local_when_hard_routing_is_off() -> None:
    r = _router(
        RouterConfig(default="local", hard="azure", hard_if_scanned=False), probe=_probe(False),
        local=FakeParser("local", {".pdf"}), azure=FakeParser("azure", {".pdf"}),
    )
    assert r.decide(PDF).parser == "local"


def test_cost_guard_keeps_huge_scans_off_the_paid_parser() -> None:
    r = _router(
        RouterConfig(default="local", hard="azure", managed_max_pages=500),
        probe=_probe(False, pages=1300),
        local=FakeParser("local", {".pdf"}), azure=FakeParser("azure", {".pdf"}),
    )
    d = r.decide(PDF)
    assert d.parser == "local" and "exceeds managed limit" in d.reason


def test_extension_rule_overrides_default() -> None:
    r = _router(
        RouterConfig(default="local", by_ext={".docx": "azure"}),
        local=FakeParser("local", {".docx"}), azure=FakeParser("azure", {".docx"}),
    )
    assert r.decide(Path("/x/a.docx")).parser == "azure"


def test_path_rule_beats_extension_rule() -> None:
    r = _router(
        RouterConfig(default="local", by_ext={".pdf": "llamaparse"}, force={"*/finance/*": "azure"}),
        local=FakeParser("local", {".pdf"}), azure=FakeParser("azure", {".pdf"}),
        llamaparse=FakeParser("llamaparse", {".pdf"}),
    )
    assert r.decide(Path("/data/finance/q3.pdf")).parser == "azure"
    assert r.decide(Path("/data/hr/policy.pdf")).parser == "llamaparse"


def test_unavailable_parser_in_config_is_skipped_and_warned() -> None:
    r = _router(
        RouterConfig(default="local", hard="azure"), probe=_probe(False),
        local=FakeParser("local", {".pdf"}),  # azure not registered (no credentials)
    )
    assert r.decide(PDF).parser == "local"
    assert any("azure" in w for w in r.config_warnings())


def test_unsupported_file_type_reports_no_parser() -> None:
    r = _router(RouterConfig(default="local"), local=FakeParser("local", {".pdf"}))
    d = r.decide(Path("/x/archive.zip"))
    assert d.chain == () and "NO parser" in d.reason
    with pytest.raises(ParserError):
        r.parse(Path("/x/archive.zip"))


# -------------------------------------------------------------------------------------- fallback
def test_falls_back_when_chosen_parser_fails() -> None:
    bad, good = FakeParser("azure", {".pdf"}, fail=True), FakeParser("local", {".pdf"})
    r = _router(
        RouterConfig(default="azure", fallback=("local",)), azure=bad, local=good
    )
    doc = r.parse(PDF)
    assert doc.parser == "local" and bad.calls == 1 and good.calls == 1


def test_all_parsers_failing_raises_with_every_reason() -> None:
    r = _router(
        RouterConfig(default="azure", fallback=("local",)),
        azure=FakeParser("azure", {".pdf"}, fail=True),
        local=FakeParser("local", {".pdf"}, fail=True),
    )
    with pytest.raises(ParserError) as exc:
        r.parse(PDF)
    assert "azure" in str(exc.value) and "local" in str(exc.value)


# ---------------------------------------------------------------------------------------- cache
def test_cache_hit_skips_the_parser(tmp_path: Path) -> None:
    f = tmp_path / "a.pdf"
    f.write_bytes(b"%PDF fake")
    p = FakeParser("local", {".pdf"})
    r = _router(RouterConfig(default="local"), local=p)
    cache = ParseCache(tmp_path / "cache")
    doc1, hit1 = parse_with_cache(r, cache, f)
    doc2, hit2 = parse_with_cache(r, cache, f)
    assert (hit1, hit2) == (False, True) and p.calls == 1
    assert doc1.markdown == doc2.markdown


def test_changed_file_bytes_miss_the_cache(tmp_path: Path) -> None:
    f = tmp_path / "a.pdf"
    p = FakeParser("local", {".pdf"})
    r = _router(RouterConfig(default="local"), local=p)
    cache = ParseCache(tmp_path / "cache")
    f.write_bytes(b"one")
    parse_with_cache(r, cache, f)
    f.write_bytes(b"two")
    _, hit = parse_with_cache(r, cache, f)
    assert not hit and p.calls == 2


def test_parser_version_change_busts_the_cache(tmp_path: Path) -> None:
    f = tmp_path / "a.pdf"
    f.write_bytes(b"same bytes")
    cache = ParseCache(tmp_path / "cache")
    v1 = FakeParser("local", {".pdf"}, version="ocr=0")
    parse_with_cache(_router(RouterConfig(default="local"), local=v1), cache, f)
    v2 = FakeParser("local", {".pdf"}, version="ocr=1")
    _, hit = parse_with_cache(_router(RouterConfig(default="local"), local=v2), cache, f)
    assert not hit and v2.calls == 1


# ------------------------------------------------------------------------- retries (HTTP helper)
def test_request_with_retries_recovers_from_transient_errors() -> None:
    codes = iter([503, 429, 200])

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(next(codes))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    sleeps: list[float] = []
    resp = request_with_retries(client, "GET", "http://x", sleep=sleeps.append)
    assert resp.status_code == 200 and len(sleeps) == 2


def test_request_with_retries_gives_up_and_returns_last_response() -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(503)))
    resp = request_with_retries(client, "GET", "http://x", max_retries=2, sleep=lambda _: None)
    assert resp.status_code == 503


# -------------------------------------------------------------------------- Azure (mocked HTTP)
def _azure_client(final: dict[str, object]) -> tuple[httpx.Client, list[httpx.Request]]:
    seen: list[httpx.Request] = []
    polls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        if req.method == "POST":
            return httpx.Response(202, headers={"Operation-Location": "https://az.test/op/1"})
        polls["n"] += 1
        if polls["n"] < 2:
            return httpx.Response(200, json={"status": "running"})
        return httpx.Response(200, json=final)

    return httpx.Client(transport=httpx.MockTransport(handler)), seen


def test_azure_returns_markdown_and_page_count(tmp_path: Path) -> None:
    f = tmp_path / "a.pdf"
    f.write_bytes(b"%PDF")
    client, seen = _azure_client(
        {"status": "succeeded", "analyzeResult": {"content": "# Hello", "pages": [{}, {}]}}
    )
    p = AzureDocIntelParser(
        "https://az.test", "secret", client=client, sleep=lambda _: None,
        query_params={"features": "ocrHighResolution"},
    )
    doc = p.parse(f)
    assert doc.markdown == "# Hello" and doc.pages == 2 and doc.parser == "azure"
    post = seen[0]
    assert post.url.params["outputContentFormat"] == "markdown"
    assert post.url.params["features"] == "ocrHighResolution"
    assert post.headers["Ocp-Apim-Subscription-Key"] == "secret"
    assert "features=ocrHighResolution" in p.version  # config change busts the cache


def test_azure_failure_becomes_parser_error(tmp_path: Path) -> None:
    f = tmp_path / "a.pdf"
    f.write_bytes(b"%PDF")
    client, _ = _azure_client({"status": "failed", "error": {"code": "InvalidContent"}})
    p = AzureDocIntelParser("https://az.test", "k", client=client, sleep=lambda _: None)
    with pytest.raises(ParserError, match="failed"):
        p.parse(f)


def test_azure_requires_credentials() -> None:
    with pytest.raises(ValueError):
        AzureDocIntelParser("", "")


# --------------------------------------------------------------------- LlamaParse (mocked HTTP)
def test_llamaparse_v2_upload_poll_and_result(tmp_path: Path) -> None:
    f = tmp_path / "a.pdf"
    f.write_bytes(b"%PDF")
    state = {"polls": 0}
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        if req.method == "POST":
            assert req.url.path == "/api/v2/parse/upload"
            return httpx.Response(200, json={"id": "job-1", "status": "PENDING"})
        if "markdown_full" in req.url.params.get("expand", ""):  # (no per-page text offered: the full text is used)
            return httpx.Response(200, json={"job": {"status": "COMPLETED"}, "markdown_full": "# Parsed"})
        state["polls"] += 1
        return httpx.Response(200, json={"job": {"status": "RUNNING" if state["polls"] < 2 else "COMPLETED"}})

    p = LlamaParseParser("key", tier="agentic_plus", client=httpx.Client(transport=httpx.MockTransport(handler)),
                         sleep=lambda _: None)
    doc = p.parse(f)
    assert doc.markdown == "# Parsed" and doc.parser == "llamaparse" and "agentic_plus" in doc.parser_version
    assert b'"tier": "agentic_plus"' in seen[0].content and b'"version": "latest"' in seen[0].content
    assert seen[0].headers["Authorization"] == "Bearer key" and state["polls"] == 2
    assert doc.pages is None  # no per-page text: the page count is unknown


def test_llamaparse_reports_its_page_count_so_the_read_step_can_be_priced(tmp_path: Path) -> None:
    from rag.app import read_cost

    f = tmp_path / "a.pdf"
    f.write_bytes(b"%PDF")
    pages = [{"page_number": n, "markdown": f"page {n}"} for n in (1, 2, 3)]

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(200, json={"id": "job-1"})
        return httpx.Response(200, json={"job": {"status": "COMPLETED"}, "markdown": {"pages": pages}})

    p = LlamaParseParser("key", client=httpx.Client(transport=httpx.MockTransport(handler)), sleep=lambda _: None)
    doc = p.parse(f)
    assert doc.pages == 3
    assert read_cost(doc, False, 0.003) == {"from_cache": False, "pages": 3, "paid_pages": 3, "cost_usd": 0.009}


def test_each_llamaparse_mode_is_a_separate_parse_and_unknown_modes_are_refused() -> None:
    versions = {t: LlamaParseParser("k", tier=t).version for t in ("fast", "cost_effective", "agentic", "agentic_plus")}
    assert len(set(versions.values())) == 4  # changing the mode never reuses a cached parse made with another
    with pytest.raises(ValueError):
        LlamaParseParser("k", tier="turbo")


def test_llamaparse_uses_per_page_markdown_so_pages_survive_and_reports_failures(tmp_path: Path) -> None:
    f = tmp_path / "a.pdf"
    f.write_bytes(b"%PDF")

    def pages(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(200, json={"id": "j"})
        if req.url.params.get("expand"):
            return httpx.Response(200, json={"markdown": {"pages": [{"markdown": "one"}, {"markdown": "two"}]}})
        return httpx.Response(200, json={"job": {"status": "COMPLETED"}})

    ok = LlamaParseParser("k", client=httpx.Client(transport=httpx.MockTransport(pages)), sleep=lambda _: None)
    assert ok.parse(f).markdown == "one\n\f\ntwo"  # form-feed lines are the page breaks the ingest pipeline reads

    def failed(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(200, json={"id": "j"})
        return httpx.Response(200, json={"job": {"status": "FAILED", "error_message": "unsupported file"}})

    bad = LlamaParseParser("k", client=httpx.Client(transport=httpx.MockTransport(failed)), sleep=lambda _: None)
    with pytest.raises(ParserError, match="unsupported file"):
        bad.parse(f)

    def rejected(req: httpx.Request) -> httpx.Response:
        return httpx.Response(401)

    denied = LlamaParseParser("k", client=httpx.Client(transport=httpx.MockTransport(rejected)), sleep=lambda _: None)
    with pytest.raises(ParserError, match="rejected your API key"):
        denied.parse(f)


def test_the_page_limit_keeps_big_pdfs_off_paid_parsers(tmp_path: Path) -> None:
    from rag.discovery.scanner import PdfProbe

    f = tmp_path / "big.pdf"
    f.write_bytes(b"%PDF")
    r = ParserRouter({"llamaparse": FakeParser("llamaparse", {".pdf"})}, RouterConfig(default="llamaparse",
                     managed_max_pages=100), probe=lambda _p: PdfProbe(2000, 7, 7, 1000.0))
    with pytest.raises(ParserError, match="2000 pages is over the 100-page limit"):
        r.parse(f)
    ok = ParserRouter({"llamaparse": FakeParser("llamaparse", {".pdf"})}, RouterConfig(default="llamaparse",
                      managed_max_pages=5000), probe=lambda _p: PdfProbe(2000, 7, 7, 1000.0))
    assert ok.parse(f).parser == "llamaparse"


# ----------------------------------------------------------------- settings -> router (the .env)
def test_env_configures_router_and_registers_only_usable_parsers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for k, v in {
        "PARSER_DEFAULT": "llamaparse",
        "PARSER_HARD": "azure",
        "PARSER_FALLBACK": "azure, llamaparse",
        "PARSER_BY_EXT": '{".docx": "azure"}',
        "PARSER_FORCE": '{"*/finance/*": "azure"}',
        "PARSER_MANAGED_MAX_PAGES": "500",
        "AZURE_DOCINTEL_ENDPOINT": "https://az.test",
        "AZURE_DOCINTEL_KEY": "k",
        "AZURE_DOCINTEL_QUERY_PARAMS": '{"features": "ocrHighResolution"}',
        "SOURCE_PATHS": "/a/b, /c/d",
    }.items():
        monkeypatch.setenv(k, v)
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.parser_fallback == ["azure", "llamaparse"]
    assert [str(p) for p in s.source_paths] == ["/a/b", "/c/d"]
    router = build_router(s)
    assert set(router._parsers) == {"plain", "azure"}  # no llamaparse key set
    assert router.decide(Path("/x/finance/a.pdf")).parser == "azure"
    assert any("llamaparse" in w for w in router.config_warnings())
