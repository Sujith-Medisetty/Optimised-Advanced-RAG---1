"""Step 4b: the git-style diff over chunk fingerprints.

Myers' O(ND) algorithm (the one git uses) finds the SMALLEST set of insertions and deletions turning the
old ordered list of chunk hashes into the new one. It compares ordered lists, not sets, so repeated chunks
are ordinary: three identical paragraphs are three entries, and ties are broken the same way every time
(earliest copies are matched first).

Matching is exact. There is no "almost the same" pairing.

Unchanged chunks are kept however much of the document changed. Only a very large edit distance (which would
make the diff itself expensive) gives `full_reindex=True`; the embedding cache still prevents paying twice.
`max_changed_ratio` below 1.0 adds a stricter limit for anyone who wants it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


class TooDifferent(Exception):
    """Raised internally when the edit distance exceeds the configured limit."""


@dataclass(frozen=True)
class DiffPolicy:
    # 1.0 = never: rebuilding gives unchanged chunks new IDs (breaking citations) and saves nothing
    max_changed_ratio: float = 1.0
    max_edit_distance: int = 3000


@dataclass(frozen=True)
class UpdatePlan:
    keep: tuple[tuple[int, int], ...]  # (old_index, new_index): unchanged, keeps its ID and vector
    add: tuple[int, ...]  # new indices that must be created (and embedded unless cached)
    remove: tuple[int, ...]  # old indices to delete
    full_reindex: bool = False
    reason: str = ""


def _shortest_edit(a: Sequence[str], b: Sequence[str], max_d: int) -> list[dict[int, int]]:
    n, m = len(a), len(b)
    v: dict[int, int] = {1: 0}
    trace: list[dict[int, int]] = []
    for d in range(max_d + 1):
        trace.append(dict(v))
        for k in range(-d, d + 1, 2):
            if k == -d or (k != d and v.get(k - 1, -1) < v.get(k + 1, -1)):  # noqa: SIM108
                x = v[k + 1]
            else:
                x = v[k - 1] + 1
            y = x - k
            while x < n and y < m and a[x] == b[y]:
                x += 1
                y += 1
            v[k] = x
            if x >= n and y >= m:
                return trace
    raise TooDifferent(f"edit distance exceeds {max_d}")


def _backtrack(
    a: Sequence[str], b: Sequence[str], trace: list[dict[int, int]]
) -> list[tuple[str, int, int]]:
    x, y = len(a), len(b)
    ops: list[tuple[str, int, int]] = []
    for d in range(len(trace) - 1, -1, -1):
        v = trace[d]
        k = x - y
        if k == -d or (k != d and v.get(k - 1, -1) < v.get(k + 1, -1)):  # noqa: SIM108
            prev_k = k + 1
        else:
            prev_k = k - 1
        prev_x = v[prev_k]
        prev_y = prev_x - prev_k
        while x > prev_x and y > prev_y:
            ops.append(("keep", x - 1, y - 1))
            x -= 1
            y -= 1
        if d > 0:
            if x == prev_x:
                ops.append(("add", -1, y - 1))
            else:
                ops.append(("remove", x - 1, -1))
        x, y = prev_x, prev_y
    ops.reverse()
    return ops


def myers_diff(
    old: Sequence[str], new: Sequence[str], max_edit_distance: int | None = None
) -> list[tuple[str, int, int]]:
    """Return operations ("keep"|"add"|"remove", old_index, new_index) in document order.

    Common prefix and suffix are matched first (earliest copies win), then Myers runs on the middle.
    Raises TooDifferent when the edit distance would exceed `max_edit_distance`.
    """
    n, m = len(old), len(new)
    p = 0
    while p < n and p < m and old[p] == new[p]:
        p += 1
    s = 0
    while s < n - p and s < m - p and old[n - 1 - s] == new[m - 1 - s]:
        s += 1
    mid_old, mid_new = old[p:n - s], new[p:m - s]
    ops: list[tuple[str, int, int]] = [("keep", i, i) for i in range(p)]
    if mid_old or mid_new:
        limit = len(mid_old) + len(mid_new)
        if max_edit_distance is not None:
            limit = min(limit, max_edit_distance)
        trace = _shortest_edit(mid_old, mid_new, limit)
        for kind, i, j in _backtrack(mid_old, mid_new, trace):
            ops.append((kind, i + p if i >= 0 else -1, j + p if j >= 0 else -1))
    ops.extend(("keep", n - s + t, m - s + t) for t in range(s))
    return ops


def plan_update(
    old_hashes: Sequence[str], new_hashes: Sequence[str], policy: DiffPolicy | None = None
) -> UpdatePlan:
    policy = policy or DiffPolicy()
    n, m = len(old_hashes), len(new_hashes)
    if n == 0:
        return UpdatePlan((), tuple(range(m)), (), False, "first ingest")
    try:
        ops = myers_diff(old_hashes, new_hashes, policy.max_edit_distance)
    except TooDifferent:
        return UpdatePlan((), tuple(range(m)), tuple(range(n)), True, "edit distance too large")
    keep = tuple((i, j) for kind, i, j in ops if kind == "keep")
    add = tuple(j for kind, _, j in ops if kind == "add")
    remove = tuple(i for kind, i, _ in ops if kind == "remove")
    changed = max(len(add), len(remove))  # a replaced chunk is one change, not two
    if changed / max(n, m, 1) > policy.max_changed_ratio:
        return UpdatePlan(
            (), tuple(range(m)), tuple(range(n)), True,
            f"{changed} of {max(n, m)} chunks changed (> {policy.max_changed_ratio:.0%})",
        )
    return UpdatePlan(keep, add, remove, False, "incremental")
