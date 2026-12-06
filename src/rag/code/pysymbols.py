"""Python symbols from the real syntax tree (`ast`): where things are defined and where names are used.

References are matched by NAME, not resolved through types (a language server such as SCIP would be more
precise), so a result can include a same-named symbol from another module. Each hit carries its file and the
enclosing symbol so the caller can judge.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field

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
    defs: list[SymbolDef] = field(default_factory=list)
    refs: list[SymbolRef] = field(default_factory=list)
    parsed: bool = True  # False: the file has a syntax error, so it has no symbols (grep still finds its text)


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef, lines: list[str]) -> str:
    end = node.body[0].lineno - 1 if node.body else node.lineno
    end = max(end, node.lineno)
    return " ".join(ln.strip() for ln in lines[node.lineno - 1:end]).strip()[:300]


class _Collector(ast.NodeVisitor):
    def __init__(self, lines: list[str]) -> None:
        self.lines = lines
        self.scope: list[str] = []
        self.classes: set[str] = set()
        self.defs: list[SymbolDef] = []
        self.refs: list[SymbolRef] = []

    @property
    def context(self) -> str:
        return ".".join(self.scope) or "(module)"

    def _def(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
        qual = ".".join([*self.scope, node.name])
        is_class = isinstance(node, ast.ClassDef)
        kind = "class" if is_class else ("method" if ".".join(self.scope) in self.classes else "function")
        doc = (ast.get_docstring(node) or "").strip().splitlines()
        self.defs.append(SymbolDef(node.name, qual, kind, node.lineno, node.end_lineno or node.lineno,
                                   _signature(node, self.lines), doc[0] if doc else ""))
        if is_class:
            self.classes.add(qual)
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


def extract_symbols(source: str) -> FileSymbols:
    """Definitions and references of one Python file. A file that does not parse yields `parsed=False`."""
    if not source.strip():
        return FileSymbols()
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return FileSymbols(parsed=False)
    collector = _Collector(source.split("\n"))
    collector.visit(tree)
    seen: set[tuple[str, int, str, str]] = set()
    refs: list[SymbolRef] = []
    for r in collector.refs:  # one entry per (name, line, context, kind)
        key = (r.name, r.line, r.context, r.kind)
        if key not in seen:
            seen.add(key)
            refs.append(r)
    return FileSymbols(collector.defs, refs)
