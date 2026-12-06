"""Build the configured parsers and router from Settings. A parser is only registered if it is usable:
Docling always (it errors clearly at use time if not installed), Azure/LlamaParse only when their
credentials are set. This is how a missing key is surfaced as a config warning, not a crash."""

from __future__ import annotations

from rag.config import Settings
from rag.interfaces import Parser
from rag.parsing.azure_di import AzureDocIntelParser
from rag.parsing.docling_parser import DoclingParser
from rag.parsing.llamaparse import LlamaParseParser
from rag.parsing.plain import PlainTextParser
from rag.parsing.router import ParserRouter, RouterConfig
from rag.security.secrets import upload_blocker


def build_parsers(s: Settings, deferred: bool = False) -> dict[str, Parser]:
    """`deferred` (the web app): only LlamaParse (plus plain text, which is read directly) is offered, and it uses the
    key of the person each file belongs to. The command line also has Docling (local) and Azure."""
    if deferred:
        return {"plain": PlainTextParser(), "llamaparse": _llamaparse(s, True)}
    parsers: dict[str, Parser] = {
        "plain": PlainTextParser(),
        "docling": DoclingParser(
            do_ocr=s.docling_do_ocr,
            force_full_ocr=s.docling_force_full_ocr,
            do_table_structure=s.docling_do_table_structure,
            device=s.docling_device,
            num_threads=s.docling_num_threads,
        ),
    }
    if s.azure_docintel_endpoint and s.azure_docintel_key:
        parsers["azure"] = AzureDocIntelParser(
            endpoint=s.azure_docintel_endpoint,
            api_key=s.azure_docintel_key,
            model=s.azure_docintel_model,
            api_version=s.azure_docintel_api_version,
            query_params=s.azure_docintel_query_params,
            timeout_seconds=s.parser_timeout_seconds,
            poll_interval_seconds=s.parser_poll_interval_seconds,
            max_retries=s.parser_max_retries,
        )
    if s.llamaparse_api_key:
        parsers["llamaparse"] = _llamaparse(s, False)
    return parsers


def _llamaparse(s: Settings, deferred: bool) -> LlamaParseParser:
    return LlamaParseParser(
        api_key=s.llamaparse_api_key,
        base_url=s.llamaparse_base_url,
        options=s.llamaparse_options,
        timeout_seconds=s.parser_timeout_seconds,
        poll_interval_seconds=s.parser_poll_interval_seconds,
        max_retries=s.parser_max_retries,
        defer_key=deferred,
        tier=s.llamaparse_tier,
        api_version=s.llamaparse_version,
    )


def build_router(s: Settings, deferred: bool = False) -> ParserRouter:
    cfg = RouterConfig(
        default=s.parser_default,
        hard=s.parser_hard,
        fallback=tuple(s.parser_fallback),
        by_ext={k.lower(): v for k, v in s.parser_by_ext.items()},
        force=dict(s.parser_force),
        hard_if_scanned=s.parser_hard_if_scanned,
        managed_max_pages=s.parser_managed_max_pages,
    )
    blocker = upload_blocker if s.secrets_action != "off" else None
    return ParserRouter(build_parsers(s, deferred), cfg, upload_blocker=blocker)
