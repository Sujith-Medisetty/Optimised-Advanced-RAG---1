"""Text analysis for keyword (sparse) search: a code-aware tokenizer and a BM25-style sparse encoder.

Why code-aware: people search for `retry_payment`, `ERR_3010`, `validateRefund`, `--dry-run`. We index the
whole identifier AND its parts, so "retry payment" finds `retry_payment` and `retry_payment` finds
"retry_payment", camelCase and snake_case alike.

The sparse vector for a chunk maps hashed term ids to saturated term-frequency weights. The search engine
(Qdrant with the IDF modifier, or our in-memory reference) multiplies by inverse document frequency at query
time, which together gives BM25 scoring. Term ids are stable hashes, so vectors computed today stay
compatible with vectors computed next year.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass

_WORD = re.compile(r"[A-Za-z0-9_]+(?:[-.][A-Za-z0-9_]+)*")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")

STOPWORDS = frozenset(
    "a an and are as at be but by for from has have he her his i if in into is it its of on or she "  # noqa: SIM905
    "that the their them then there these they this to was we were what when where which who will with "
    "you your do does did not no can could should would may might about how why".split()
)


def stem(token: str) -> str:
    """A deliberately small English suffix-stripper (plural/-ing/-ed). Conservative: never shortens a
    token below 4 characters, and leaves anything containing digits alone."""
    if len(token) < 5 or any(ch.isdigit() for ch in token):
        return token
    if token.endswith(("ss", "us", "is")):  # glass, status, analysis: the final s is part of the word
        return token
    for suffix, minimum in (("ies", 4), ("ing", 4), ("ed", 4), ("es", 4), ("s", 4)):
        if token.endswith(suffix) and len(token) - len(suffix) >= minimum:
            base = token[: -len(suffix)]
            if suffix == "ies":
                return base + "y"
            if suffix in ("ing", "ed") and len(base) > 2 and base[-1] == base[-2] and base[-1] not in "lsz":
                base = base[:-1]
            return base
    return token


@dataclass(frozen=True)
class AnalyzerConfig:
    stemming: bool = True
    drop_stopwords: bool = True
    min_token_len: int = 2
    max_token_len: int = 64


def _identifier_parts(word: str) -> list[str]:
    """`retry_payment` -> [retry, payment]; `validateRefund` -> [validate, refund]; `ERR_3010` -> [err, 3010]."""
    parts: list[str] = []
    for chunk in re.split(r"[_\-.]+", word):
        parts.extend(m.group(0) for m in _CAMEL.finditer(chunk))
    return [p.lower() for p in parts if p]


def tokenize(text: str, cfg: AnalyzerConfig | None = None) -> list[str]:
    """Lowercased tokens: each whole identifier (if it has parts) plus every part, stemmed."""
    cfg = cfg or AnalyzerConfig()
    out: list[str] = []
    for m in _WORD.finditer(text):
        word = m.group(0)
        parts = _identifier_parts(word)
        candidates = [word.lower()] if len(parts) > 1 or any(c in word for c in "_-.") else []
        candidates.extend(parts)
        if not candidates:
            candidates = [word.lower()]
        for tok in candidates:
            if not (cfg.min_token_len <= len(tok) <= cfg.max_token_len):
                continue
            if cfg.drop_stopwords and tok in STOPWORDS:
                continue
            out.append(stem(tok) if cfg.stemming else tok)
    return out


def term_id(token: str) -> int:
    """Stable 31-bit id for a token (identical across processes and releases)."""
    return int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest(), "big") & 0x7FFFFFFF


@dataclass(frozen=True)
class SparseVector:
    indices: tuple[int, ...]
    values: tuple[float, ...]

    def as_dict(self) -> dict[int, float]:
        return dict(zip(self.indices, self.values, strict=True))


class SparseEncoder:
    """BM25-style term weights. Document side: tf saturation with length normalization. Query side: one
    unit weight per distinct term. IDF is applied by the search engine."""

    def __init__(self, cfg: AnalyzerConfig | None = None, k1: float = 1.2, b: float = 0.75,
                 avg_len: float = 110.0) -> None:
        self.cfg, self.k1, self.b, self.avg_len = cfg or AnalyzerConfig(), k1, b, avg_len

    def encode_document(self, text: str) -> SparseVector:
        tokens = tokenize(text, self.cfg)
        if not tokens:
            return SparseVector((), ())
        length_norm = 1 - self.b + self.b * len(tokens) / self.avg_len
        weights: dict[int, float] = {}
        for tok, tf in Counter(tokens).items():
            tid = term_id(tok)
            weights[tid] = weights.get(tid, 0.0) + tf * (self.k1 + 1) / (tf + self.k1 * length_norm)
        items = sorted(weights.items())
        return SparseVector(tuple(i for i, _ in items), tuple(round(v, 6) for _, v in items))

    def encode_query(self, text: str) -> SparseVector:
        ids = sorted({term_id(t) for t in tokenize(text, self.cfg)})
        return SparseVector(tuple(ids), tuple(1.0 for _ in ids))
