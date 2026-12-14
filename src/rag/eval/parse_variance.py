"""Parser variance (plan item 11): read the same file again and count the passages that come out different.

A file is read again whenever its cached reading cannot be used (a new reader version, a cleared or restored cache).
If the reader does not give the same text every time, the passages change, so do their vectors and the search
results, although the file did not. The first reading is the cached one the index was built from; the second is made
now and never cached. Both are cut into passages with today's settings, so only the reading can differ."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Variance:
    name: str
    parser: str
    before: int  # passages from the first reading
    after: int  # passages from the second
    same: int  # passages found, word for word, in both
    text_same: bool  # the two readings are the same text

    @property
    def changed(self) -> int:
        """Passages that are new, gone or different: what a re-read would embed again and move in search."""
        return max(self.before, self.after) - self.same

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "changed": self.changed}


def compare(name: str, parser: str, first: str, second: str, cut: Callable[[str], Sequence[Any]]) -> Variance:
    """`cut` turns a reading into passages (each with a `content_hash`)."""
    a = Counter(c.content_hash for c in cut(first))
    b = Counter(c.content_hash for c in cut(second))
    return Variance(name, parser, sum(a.values()), sum(b.values()), sum((a & b).values()), first == second)


def line(v: Variance) -> str:
    if v.text_same:
        return f"{v.name} [{v.parser}]: the same text both times, {v.before} passages"
    return (f"{v.name} [{v.parser}]: the text differs; {v.changed} of {max(v.before, v.after)} passages changed "
            f"({v.before} first, {v.after} second, {v.same} the same)")
