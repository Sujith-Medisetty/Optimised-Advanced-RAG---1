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
import unicodedata
from collections import Counter
from dataclasses import dataclass


def _mark_class() -> str:
    """Combining marks (accents written apart, Indic vowel signs) belong to the word they sit in, but `\\w` does not
    match them. Built once from the Unicode tables (Basic Multilingual Plane; marks outside it are rare)."""
    ranges: list[tuple[int, int]] = []
    for cp in range(0x300, 0x10000):
        if unicodedata.category(chr(cp)).startswith("M"):
            if ranges and ranges[-1][1] == cp - 1:
                ranges[-1] = (ranges[-1][0], cp)
            else:
                ranges.append((cp, cp))
    return "".join(re.escape(chr(a)) if a == b else f"{re.escape(chr(a))}-{re.escape(chr(b))}" for a, b in ranges)


_W = rf"[\w{_mark_class()}]"  # a letter or digit in any script, an underscore, or a combining mark
_WORD = re.compile(rf"{_W}+(?:[-.]{_W}+)*")
# Chinese, Japanese and Korean are written without spaces between words. A run of these characters is indexed as
# overlapping pairs of characters (bigrams), the usual choice of search engines without a dictionary: "东京大学" gives
# 东京 京大 大学, so a query for 大学 or 东京 matches. A single character on its own (one-character words are common)
# is kept as it is.
_CJK = re.compile("([\u1100-\u11ff\u2e80-\u2fdf\u3040-\u30ff\u3100-\u31ff\u3400-\u4dbf\u4e00-\u9fff"
                  "\ua960-\ua97f\uac00-\ud7af\uf900-\ufaff\uff66-\uff9f]+)")
_LEGACY_WORD = re.compile(r"[A-Za-z0-9_]+(?:[-.][A-Za-z0-9_]+)*")  # the ASCII-only tokenizer before version 2
TOKENIZER_VERSION = "2"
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
    """`retry_payment` -> [retry, payment]; `validateRefund` -> [validate, refund]; `ERR_3010` -> [err, 3010].
    camelCase is only split in ASCII words; a word in another script is kept whole ("Müller" stays one word)."""
    parts: list[str] = []
    for chunk in re.split(r"[_\-.]+", word):
        if chunk.isascii():
            parts.extend(m.group(0) for m in _CAMEL.finditer(chunk))
        elif chunk:
            parts.append(chunk)
    return [p.casefold() for p in parts if p]


def _cjk_tokens(run: str) -> list[str]:
    return [run] if len(run) == 1 else [run[i:i + 2] for i in range(len(run) - 1)]


def _word_tokens(word: str, cfg: AnalyzerConfig) -> list[str]:
    parts = _identifier_parts(word)
    candidates = [word.casefold()] if len(parts) > 1 or any(c in word for c in "_-.") else []
    candidates.extend(parts)
    if not candidates:
        candidates = [word.casefold()]
    out: list[str] = []
    for tok in candidates:
        if not (cfg.min_token_len <= len(tok) <= cfg.max_token_len):
            continue
        if cfg.drop_stopwords and tok in STOPWORDS:
            continue
        out.append(stem(tok) if cfg.stemming else tok)
    return out


def tokenize(text: str, cfg: AnalyzerConfig | None = None) -> list[str]:
    """Lowercased tokens: each whole identifier (if it has parts) plus every part, stemmed. Letters and digits of every
    script count ("Müller", "Αθήνα", "Москва"); Chinese, Japanese and Korean runs give character bigrams. For ASCII
    text the tokens are exactly those of version 1, so stored English keyword vectors stay valid."""
    cfg = cfg or AnalyzerConfig()
    if text.isascii():
        return legacy_tokenize(text, cfg)
    out: list[str] = []
    for m in _WORD.finditer(text):
        word = m.group(0)
        if not _CJK.search(word):
            out.extend(_word_tokens(word, cfg))
            continue
        for k, piece in enumerate(_CJK.split(word)):  # odd pieces are CJK runs, even pieces the text around them
            if k % 2:
                out.extend(_cjk_tokens(piece))
            elif piece.strip("_-."):
                out.extend(t for p in re.findall(rf"{_W}+(?:[-.]{_W}+)*", piece) for t in _word_tokens(p, cfg))
    return out


def legacy_tokenize(text: str, cfg: AnalyzerConfig | None = None) -> list[str]:
    """The version 1 tokenizer (ASCII letters and digits only). Queries also use its tokens, so documents indexed
    before version 2 still match until they are rebuilt (`rag rebuild-keywords`)."""
    cfg = cfg or AnalyzerConfig()
    out: list[str] = []
    for m in _LEGACY_WORD.finditer(text):
        word = m.group(0)
        parts = [x.group(0).lower() for chunk in re.split(r"[_\-.]+", word) for x in _CAMEL.finditer(chunk)]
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
        tokens = set(tokenize(text, self.cfg))
        if not text.isascii():  # also match documents whose keywords were stored by the version 1 tokenizer
            tokens |= set(legacy_tokenize(text, self.cfg))
        ids = sorted({term_id(t) for t in tokens})
        return SparseVector(tuple(ids), tuple(1.0 for _ in ids))
