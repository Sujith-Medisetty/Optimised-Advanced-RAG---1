"""The parser router: decides which parser handles each file, and falls back if it fails.

Everything here is driven by configuration (see Settings / .env). Order of decisions:
  1. PARSER_FORCE   path-glob rules          (most specific; wins over everything)
  2. PARSER_BY_EXT  extension rules
  3. Plain-text formats (md/rst/txt) go to the free "plain" reader
  4. PDFs with no text layer go to PARSER_HARD, if set and PARSER_HARD_IF_SCANNED is on
  5. Otherwise PARSER_DEFAULT
A cost guard (PARSER_MANAGED_MAX_PAGES) keeps very large documents off paid parsers.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path

from rag.discovery.scanner import PdfProbe, probe_pdf
from rag.interfaces import ParsedDocument, Parser, ParserError

MANAGED = {"azure", "llamaparse"}


@dataclass(frozen=True)
class RouterConfig:
    default: str = "llamaparse"
    hard: str = ""
    fallback: tuple[str, ...] = ()
    by_ext: dict[str, str] = field(default_factory=dict)
    force: dict[str, str] = field(default_factory=dict)
    hard_if_scanned: bool = True
    managed_max_pages: int = 0


@dataclass(frozen=True)
class RouteDecision:
    parser: str
    reason: str
    chain: tuple[str, ...]  # chosen parser first, then fallbacks


class ParserRouter:
    def __init__(
        self,
        parsers: dict[str, Parser],
        config: RouterConfig,
        probe: Callable[[Path], PdfProbe | None] = probe_pdf,
        upload_blocker: Callable[[Path], str | None] | None = None,
        secret_reader: Parser | None = None,
    ) -> None:
        self._upload_blocker = upload_blocker
        # reads a file the blocker kept from the paid parsers, when secrets are to be masked rather than refused
        self._secret_reader = secret_reader
        self._parsers = parsers
        self._cfg = config
        self._probe = probe

    # ------------------------------------------------------------------ configuration checks
    def config_warnings(self) -> list[str]:
        """Names referenced in config that have no registered parser (e.g. missing API key)."""
        cfg = self._cfg
        referenced = {cfg.default, *cfg.fallback, *cfg.by_ext.values(), *cfg.force.values()}
        if cfg.hard:
            referenced.add(cfg.hard)
        return [
            f"parser '{name}' is referenced in config but not available "
            f"(missing install or credentials)"
            for name in sorted(referenced - set(self._parsers))
        ]

    # ------------------------------------------------------------------------------- deciding
    def _available(self, name: str, path: Path) -> bool:
        parser = self._parsers.get(name)
        return parser is not None and parser.supports(path)

    def _choose(self, path: Path) -> tuple[str, str]:
        cfg = self._cfg
        posix = path.as_posix()
        for pattern, name in cfg.force.items():
            if (fnmatch(posix, pattern) or fnmatch(posix, "*/" + pattern)) and self._available(
                name, path
            ):
                return name, f"forced by path rule '{pattern}'"
        ext = path.suffix.lower()
        by_ext = cfg.by_ext.get(ext)
        if by_ext and self._available(by_ext, path):
            return by_ext, f"extension rule for {ext}"
        if self._available("plain", path):
            return "plain", "text format, read directly"
        if ext == ".pdf" and cfg.hard and cfg.hard_if_scanned and self._available(cfg.hard, path):
            probe = self._probe(path)
            if probe is not None and not probe.has_text_layer:
                if cfg.managed_max_pages and probe.pages > cfg.managed_max_pages:
                    return cfg.default, (
                        f"scanned, but {probe.pages} pages exceeds managed limit "
                        f"{cfg.managed_max_pages}"
                    )
                return cfg.hard, "PDF has no text layer"
        return cfg.default, "default parser"

    def decide(self, path: Path) -> RouteDecision:
        chosen, reason = self._choose(path)
        chain: list[str] = []
        for name in (chosen, *self._cfg.fallback):
            if name not in chain and self._available(name, path):
                chain.append(name)
        if not chain:
            return RouteDecision(chosen, f"{reason}; NO parser available for {path.suffix}", ())
        return RouteDecision(chain[0], reason, tuple(chain))

    # --------------------------------------------------------------------------------- parsing
    def parse(self, path: Path, decision: RouteDecision | None = None) -> ParsedDocument:
        decision = decision or self.decide(path)
        if not decision.chain:
            raise ParserError(f"no parser available for {path.name}: {decision.reason}")
        errors: list[str] = []
        blocked = ""  # the plain-words reason a paid parser was not used (a secret in the file): said first
        for name in decision.chain:
            if name in MANAGED and self._upload_blocker and (why := self._upload_blocker(path)):
                blocked = blocked or why
                continue
            if name in MANAGED and (why := self._too_big(path)):
                errors.append(f"{name}: {why}")
                continue
            try:
                return self._parsers[name].parse(path)
            except ParserError as exc:
                errors.append(f"{name}: {exc}")
        if blocked and self._secret_reader and self._secret_reader.supports(path):
            return self._secret_reader.parse(path)  # its secrets are masked after parsing, like any other text
        if blocked:
            raise ParserError(blocked + (f" (Other readers failed too: {' | '.join(errors)}.)" if errors else ""))
        raise ParserError(f"all parsers failed for {path.name}: " + " | ".join(errors))

    def _too_big(self, path: Path) -> str | None:
        """The cost guard: a PDF with more pages than the limit is never sent to a paid parser."""
        limit = self._cfg.managed_max_pages
        if not limit or path.suffix.lower() != ".pdf":
            return None
        probe = self._probe(path)
        if probe is not None and probe.pages > limit:
            return f"{probe.pages} pages is over the {limit}-page limit set for paid parsers"
        return None

    def parser_version(self, name: str) -> str:
        return self._parsers[name].version
