"""Python code track, part 2: the symbol index (definitions and references), stored in the same SQLite file as
the manifest. Answers "where is X defined?", "what calls X?" and "what is in this file?" exactly, without
embeddings. References are name-based (see pychunk.py), so results can include same-named symbols from other
modules; each hit carries its file and enclosing symbol so the caller can judge."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from rag.code.pychunk import FileSymbols
from rag.store.manifest import SqliteStore


@dataclass(frozen=True)
class DefHit:
    path: str
    name: str
    qualname: str
    kind: str
    start_line: int
    end_line: int
    signature: str
    doc: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RefHit:
    path: str
    name: str
    line: int
    context: str
    kind: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SymbolIndex:
    def __init__(self, store: SqliteStore) -> None:
        self._s = store

    def replace_file(self, fs: FileSymbols) -> None:
        stmts: list[tuple[str, tuple[object, ...]]] = [
            ("DELETE FROM symbols WHERE path=?", (fs.path,)),
            ("DELETE FROM refs WHERE path=?", (fs.path,)),
        ]
        stmts += [("INSERT INTO symbols VALUES (?,?,?,?,?,?,?,?)",
                   (fs.path, d.name, d.qualname, d.kind, d.start_line, d.end_line, d.signature, d.doc))
                  for d in fs.defs]
        seen: set[tuple[str, int, str, str]] = set()
        for r in fs.refs:
            key = (r.name, r.line, r.context, r.kind)
            if key not in seen:
                seen.add(key)
                stmts.append(("INSERT INTO refs VALUES (?,?,?,?,?)", (fs.path, r.name, r.line, r.context, r.kind)))
        self._s.transaction(stmts)

    def remove_file(self, path: str) -> None:
        self._s.transaction([("DELETE FROM symbols WHERE path=?", (path,)), ("DELETE FROM refs WHERE path=?", (path,))])

    def find_symbol(self, name: str, exact: bool = True, limit: int = 50, offset: int = 0) -> list[DefHit]:
        """`name` may be a bare name ("refund") or qualified ("PaymentService.refund")."""
        if exact:
            rows = self._s.run(
                "SELECT * FROM symbols WHERE name=? OR qualname=? OR qualname LIKE ? ORDER BY path, start_line "
                "LIMIT ? OFFSET ?", (name, name, f"%.{name}", limit, offset))
        else:
            rows = self._s.run("SELECT * FROM symbols WHERE name LIKE ? OR qualname LIKE ? ORDER BY path, start_line "
                               "LIMIT ? OFFSET ?", (f"%{name}%", f"%{name}%", limit, offset))
        return [DefHit(*r) for r in rows]

    def find_references(self, name: str, limit: int = 100, kinds: tuple[str, ...] | None = None,
                        offset: int = 0) -> list[RefHit]:
        bare = name.rsplit(".", 1)[-1]
        rows = self._s.run("SELECT path, name, line, context, kind FROM refs WHERE name=? ORDER BY path, line "
                           "LIMIT ? OFFSET ?", (bare, limit * 3 if kinds else limit, offset))
        hits = [RefHit(*r) for r in rows if kinds is None or r[4] in kinds]
        return hits[:limit]

    def outline(self, path: str) -> list[DefHit]:
        return [DefHit(*r) for r in self._s.run("SELECT * FROM symbols WHERE path=? ORDER BY start_line", (path,))]

    def count(self) -> int:
        return int(self._s.run("SELECT COUNT(*) FROM symbols")[0][0])
