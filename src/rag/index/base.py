"""The search-index contract: what a chunk looks like in the index, how to filter, and what an index can do.

Two implementations satisfy it and run the SAME contract tests: an in-memory reference (always available,
used by tests and small deployments) and Qdrant (always a server: local or hosted).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from rag.index.text import SparseVector

SEARCH_DB_DOWN = "The search database could not be reached. Check that it is running, then try again."


def unreachable(exc: BaseException) -> bool:
    """True when `exc`, or an error that caused it, means the search database server did not answer (it is stopped,
    restarting or out of reach), so people get SEARCH_DB_DOWN instead of a client library's error."""
    import httpx

    seen: set[int] = set()
    e: BaseException | None = exc
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if isinstance(e, (ConnectionError, httpx.ConnectError, httpx.RemoteProtocolError, httpx.TimeoutException)):
            return True
        source = getattr(e, "source", None)  # the Qdrant client wraps the network error it got in `source`
        e = source if isinstance(source, BaseException) else (e.__cause__ or e.__context__)
    return False

PUBLIC = "*"  # an acl_groups entry meaning "visible to everyone"
SHARED = ""  # owner_id of a shared (company) document; a private document carries its owner's id


def visible(owner_id: str | None, acl_groups: Sequence[str] | None, groups: Sequence[str] | None,
            viewer: str | None) -> bool:
    """THE visibility rule, used by the index, the in-memory index and every tool.

    groups=None is a trusted internal caller (no restriction). Otherwise: a private document (it has an owner)
    is visible only to that owner; a shared document is visible if its acl_groups is empty, contains "*", or
    overlaps the caller's groups. A stored owner_id of None (a point written before owners existed) is never
    visible to a restricted caller.
    """
    if groups is None:
        return True
    if owner_id is None:
        return False
    if owner_id != SHARED:
        return bool(viewer) and owner_id == viewer
    return not acl_groups or bool({PUBLIC, *groups} & set(acl_groups))


@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: str  # 32-char hex (a UUID); stable for the life of the chunk
    doc_id: str
    ordinal: int
    text: str
    dense: Sequence[float]
    sparse: SparseVector
    payload: Mapping[str, Any] = field(default_factory=dict)
    # Standard payload keys (writer.chunk_payload): doc_title, source_path, path_prefixes, product, doc_version,
    # doc_type, acl_groups, owner_id, section_path, section, kinds, language, page_start, page_end, start_line,
    # end_line, content_hash, overlap_before, ordinal, source_kind


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    doc_id: str
    ordinal: int
    text: str
    score: float
    payload: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchFilter:
    """Every field that is set must match (AND); within a field any listed value matches (OR).

    `acl_groups` is the CALLER's groups and `viewer` the caller's user id (see `visible`). Leave `acl_groups`
    None only for trusted internal callers: it disables the access check.
    """

    doc_ids: tuple[str, ...] | None = None
    products: tuple[str, ...] | None = None
    doc_versions: tuple[str, ...] | None = None
    doc_types: tuple[str, ...] | None = None
    kinds: tuple[str, ...] | None = None
    source_kinds: tuple[str, ...] | None = None  # doc | data
    path_prefix: str | None = None
    acl_groups: tuple[str, ...] | None = None
    viewer: str | None = None

    def is_empty(self) -> bool:
        return all(getattr(self, f) is None for f in self.__dataclass_fields__)


def path_prefixes(path: str) -> list[str]:
    """`/a/b/c.md` -> ['/a', '/a/b', '/a/b/c.md']: lets a prefix filter be an exact keyword match."""
    parts = [p for p in path.split("/") if p]
    current = "/" if path.startswith("/") else ""
    out: list[str] = []
    for i, part in enumerate(parts):
        current = f"{current}{part}" if i == 0 else f"{current}/{part}"
        out.append(current)
    return out


def matches(payload: Mapping[str, Any], doc_id: str, f: SearchFilter | None) -> bool:
    """Reference implementation of the filter semantics (used by the in-memory index and by tests)."""
    if f is None:
        return True

    def one_of(values: tuple[str, ...] | None, actual: Any) -> bool:
        return values is None or actual in values

    def any_of(values: tuple[str, ...] | None, actual: Any) -> bool:
        return values is None or bool(set(values) & set(actual or ()))

    if f.doc_ids is not None and doc_id not in f.doc_ids:
        return False
    return (
        one_of(f.products, payload.get("product"))
        and one_of(f.doc_versions, payload.get("doc_version"))
        and one_of(f.doc_types, payload.get("doc_type"))
        and any_of(f.kinds, payload.get("kinds"))
        and one_of(f.source_kinds, payload.get("source_kind"))
        and (f.path_prefix is None or f.path_prefix.rstrip("/") in (payload.get("path_prefixes") or ()))
        and visible(payload.get("owner_id"), payload.get("acl_groups"), f.acl_groups, f.viewer)
    )


class VectorIndex(Protocol):
    dimension: int

    def upsert(self, records: Sequence[ChunkRecord]) -> None: ...
    def update_payload(self, updates: Mapping[str, Mapping[str, Any]]) -> None:
        """chunk_id -> partial payload to merge (used for kept chunks whose position/page changed)."""
        ...

    def set_doc_payload(self, doc_id: str, payload: Mapping[str, Any]) -> None:
        """Merge `payload` into EVERY chunk of the document in one operation (access, product, version changes)."""
        ...

    def doc_ids(self) -> set[str]:
        """Every doc_id that has at least one chunk in the index (used to find orphans)."""
        ...

    def delete(self, chunk_ids: Sequence[str]) -> None: ...
    def search_dense(self, vector: Sequence[float], flt: SearchFilter | None, limit: int) -> list[Hit]: ...
    def search_sparse(self, vector: SparseVector, flt: SearchFilter | None, limit: int) -> list[Hit]: ...
    def get(self, chunk_ids: Sequence[str]) -> list[Hit]: ...
    def neighbors(self, doc_id: str, ordinals: Sequence[int]) -> list[Hit]: ...
    def chunk_ids(self, doc_id: str) -> set[str]: ...
    def count(self) -> int: ...
