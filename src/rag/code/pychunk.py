"""Python code track, part 1: symbol-aware chunking and symbol extraction from the real syntax tree (`ast`).

Chunks follow the code's own structure, so a search hit is a whole function, not a random 500-token window:
  * every top-level function and every method is one chunk (decorators and the comment block above it included)
  * a class small enough to fit is one chunk; a large class becomes a header chunk (signature, docstring,
    class-level statements) plus one chunk per method
  * module-level statements (imports, constants, `if __name__ == ...`) become "(module)" chunks
  * a function bigger than the chunk limit is split on line boundaries
  * a file that does not parse still gets indexed (line-based), so broken files are never invisible
The same pass records definitions and references, feeding the symbol index (find_symbol / find_references).
References are matched by NAME, not resolved through types: a real language server (SCIP) would be more precise.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field, replace

from rag.ingest.chunker import Chunk, ChunkerConfig, content_hash, explode
from rag.ingest.units import Unit

_BUILTINS = frozenset(dir(__builtins__) if not isinstance(__builtins__, dict) else __builtins__) | {"self", "cls"}


@dataclass(frozen=True)
class SymbolDef:
    name: str
    qualname: str
    kind: str  # function | method | class
    start_line: int  # 1-based, inclusive
    end_line: int
    signature: str
    doc: str


@dataclass(frozen=True)
class SymbolRef:
    name: str
    line: int  # 1-based
    context: str  # qualified name of the enclosing function/class ("(module)" at top level)
    kind: str  # call | attr | name | import


@dataclass
class FileSymbols:
    path: str
    defs: list[SymbolDef] = field(default_factory=list)
    refs: list[SymbolRef] = field(default_factory=list)


@dataclass
class _Seg:
    start: int  # 0-based line index
    end: int  # exclusive
    qualname: str
    kind: str


def _start_with_decorators(node: ast.AST, lines: list[str]) -> int:
    first: int = node.lineno  # type: ignore[attr-defined]
    decorators = getattr(node, "decorator_list", [])
    if decorators:
        first = min(first, *(d.lineno for d in decorators))
    start = first - 1
    while start > 0 and lines[start - 1].lstrip().startswith("#"):  # comment block directly above
        start -= 1
    return start


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef, lines: list[str]) -> str:
    end = node.body[0].lineno - 1 if node.body else node.lineno
    end = max(end, node.lineno)
    return " ".join(ln.strip() for ln in lines[node.lineno - 1:end]).strip()[:300]


class _Collector(ast.NodeVisitor):
    def __init__(self, lines: list[str]) -> None:
        self.lines = lines
        self.scope: list[str] = []
        self.defs: list[SymbolDef] = []
        self.refs: list[SymbolRef] = []

    @property
    def context(self) -> str:
        return ".".join(self.scope) or "(module)"

    def _def(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
        in_class = bool(self.scope) and self.defs and any(
            d.qualname == ".".join(self.scope) and d.kind == "class" for d in self.defs)
        kind = "class" if isinstance(node, ast.ClassDef) else ("method" if in_class else "function")
        qual = ".".join([*self.scope, node.name])
        doc = (ast.get_docstring(node) or "").strip().splitlines()
        self.defs.append(SymbolDef(node.name, qual, kind, node.lineno, node.end_lineno or node.lineno,
                                   _signature(node, self.lines), doc[0] if doc else ""))
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    visit_FunctionDef = _def  # noqa: N815
    visit_AsyncFunctionDef = _def  # noqa: N815
    visit_ClassDef = _def  # noqa: N815

    def visit_Call(self, node: ast.Call) -> None:  # noqa: N802
        f = node.func
        name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
        if name and name not in _BUILTINS:
            self.refs.append(SymbolRef(name, node.lineno, self.context, "call"))
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:  # noqa: N802
        if isinstance(node.ctx, ast.Load) and node.attr not in _BUILTINS:
            self.refs.append(SymbolRef(node.attr, node.lineno, self.context, "attr"))
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:  # noqa: N802
        if isinstance(node.ctx, ast.Load) and node.id not in _BUILTINS and len(node.id) > 1:
            self.refs.append(SymbolRef(node.id, node.lineno, self.context, "name"))

    def visit_Import(self, node: ast.Import) -> None:  # noqa: N802
        for a in node.names:
            self.refs.append(SymbolRef(a.name.split(".")[-1], node.lineno, self.context, "import"))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:  # noqa: N802
        for a in node.names:
            self.refs.append(SymbolRef(a.name, node.lineno, self.context, "import"))


def _class_segments(node: ast.ClassDef, prefix: str, lines: list[str], cfg: ChunkerConfig) -> list[_Seg]:
    qual = f"{prefix}{node.name}"
    start, end = _start_with_decorators(node, lines), node.end_lineno or node.lineno
    if cfg.count("\n".join(lines[start:end])) <= cfg.max_tokens:
        return [_Seg(start, end, qual, "class")]
    segs: list[_Seg] = []
    pending: list[ast.stmt] = []

    def flush_header() -> None:
        if pending or not segs:
            lo = start if not segs else _start_with_decorators(pending[0], lines)
            hi = (pending[-1].end_lineno or pending[-1].lineno) if pending else node.body[0].lineno - 1
            if hi > lo:
                segs.append(_Seg(lo, hi, f"{qual} (header)", "class"))
        pending.clear()

    for stmt in node.body:
        if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
            flush_header()
            segs.append(_Seg(_start_with_decorators(stmt, lines), stmt.end_lineno or stmt.lineno,
                             f"{qual}.{stmt.name}", "method"))
        elif isinstance(stmt, ast.ClassDef):
            flush_header()
            segs.extend(_class_segments(stmt, f"{qual}.", lines, cfg))
        else:
            pending.append(stmt)
    flush_header()
    return segs


def _segments(tree: ast.Module, lines: list[str], cfg: ChunkerConfig) -> list[_Seg]:
    segs: list[_Seg] = []
    module_run: list[ast.stmt] = []

    def flush() -> None:
        if module_run:
            lo = _start_with_decorators(module_run[0], lines)
            hi = module_run[-1].end_lineno or module_run[-1].lineno
            segs.append(_Seg(lo, hi, "(module)", "module"))
            module_run.clear()

    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
            flush()
            segs.append(_Seg(_start_with_decorators(stmt, lines), stmt.end_lineno or stmt.lineno, stmt.name,
                             "function"))
        elif isinstance(stmt, ast.ClassDef):
            flush()
            segs.extend(_class_segments(stmt, "", lines, cfg))
        else:
            module_run.append(stmt)
    flush()
    return segs


def _cover_gaps(segs: list[_Seg], lines: list[str]) -> list[_Seg]:
    """The syntax tree has no node for comments, so comment lines after the last statement of a block (or
    standing alone between symbols) would belong to no chunk. Attach each such run to the preceding segment so
    that EVERY non-blank line of the file is searchable."""
    segs = sorted(segs, key=lambda x: (x.start, x.end))
    covered = [False] * len(lines)
    for sg in segs:
        for i in range(sg.start, min(sg.end, len(lines))):
            covered[i] = True
    i = 0
    while i < len(lines):
        if covered[i] or not lines[i].strip():
            i += 1
            continue
        j = i
        while j < len(lines) and not covered[j]:
            j += 1
        end = j
        while end > i and not lines[end - 1].strip():
            end -= 1
        prev = max((x for x in segs if x.end <= i), key=lambda x: x.end, default=None)
        if prev is not None:
            prev.end = end
        else:
            segs.append(_Seg(i, end, "(module)", "module"))
        for k in range(i, end):
            covered[k] = True
        i = end
    return sorted(segs, key=lambda x: (x.start, x.end))


def _emit(seg: _Seg, lines: list[str], rel_path: str, cfg: ChunkerConfig, ordinal: int) -> list[Chunk]:
    text = "\n".join(lines[seg.start:seg.end]).rstrip()
    if not text.strip():
        return []
    unit = Unit("code", text, (rel_path, seg.qualname), None, seg.start, seg.end, "python")
    pieces = explode(unit, cfg)
    out: list[Chunk] = []
    cursor, searched = seg.start, 0
    for n, piece in enumerate(pieces):
        found = text.find(piece.text, searched)  # pieces may be several lines, or part of one long line
        if found >= 0:
            cursor = seg.start + text.count("\n", 0, found)
            searched = found + len(piece.text)
        span = piece.text.count("\n") + 1
        symbol = seg.qualname if len(pieces) == 1 else f"{seg.qualname} (part {n + 1}/{len(pieces)})"
        out.append(Chunk(
            ordinal=ordinal + n, text=piece.text, kinds=("code",), section_path=(rel_path, symbol),
            content_hash=content_hash(piece.text), tokens=cfg.count(piece.text), page_start=None, page_end=None,
            start_line=cursor, end_line=cursor + span, language="python", symbol=symbol, symbol_kind=seg.kind,
        ))
        cursor += span
    return out


def _fallback_lines(source: str, rel_path: str, cfg: ChunkerConfig) -> list[Chunk]:
    lines = source.split("\n")
    seg = _Seg(0, len(lines), "(unparsed)", "module")
    return _emit(seg, lines, rel_path, cfg, 0)


def chunk_plain_code(
    source: str, rel_path: str, cfg: ChunkerConfig | None = None, language: str = "text"
) -> list[Chunk]:
    """Line-based chunks for files with no usable syntax tree (YAML, JSON, Dockerfile, shell, broken Python)."""
    cfg = cfg or ChunkerConfig()
    if not source.strip():
        return []
    lines = source.split("\n")
    chunks = _emit(_Seg(0, len(lines), "(file)", "module"), lines, rel_path, cfg, 0)
    return [replace(c, language=language) for c in chunks]


def analyze_python(source: str, rel_path: str, cfg: ChunkerConfig | None = None) -> tuple[list[Chunk], FileSymbols]:
    """Chunk a Python file by symbol and extract its definitions and references."""
    cfg = cfg or ChunkerConfig()
    symbols = FileSymbols(rel_path)
    if not source.strip():
        return [], symbols
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return _fallback_lines(source, rel_path, cfg), symbols  # still searchable, just not symbol-aware
    lines = source.split("\n")
    collector = _Collector(lines)
    collector.visit(tree)
    symbols.defs, symbols.refs = collector.defs, collector.refs
    chunks: list[Chunk] = []
    for seg in _cover_gaps(_segments(tree, lines, cfg), lines):
        chunks.extend(_emit(seg, lines, rel_path, cfg, len(chunks)))
    return chunks, symbols
