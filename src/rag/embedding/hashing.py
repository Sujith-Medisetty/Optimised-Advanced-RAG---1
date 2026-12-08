"""Offline embedder: hashed bag-of-words (+ bigrams) vectors. No network, no model download, deterministic.

It is NOT a semantic model: similarity reflects shared vocabulary (a smoothed lexical match). It exists so the
whole pipeline (indexing, search, evaluation, tests) runs anywhere. An optional synonym map lets tests
simulate the one thing real embeddings add (matching different words with the same meaning), so the
hybrid-fusion path can be exercised in a controlled way.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

from rag.index.text import TOKENIZER_VERSION, AnalyzerConfig, tokenize


class HashingEmbedder:
    def __init__(
        self,
        dimension: int = 512,
        synonyms: dict[str, str] | None = None,
        bigrams: bool = True,
        analyzer: AnalyzerConfig | None = None,
    ) -> None:
        self.dimension = dimension
        self.model = "hashing"
        self._syn = {k.lower(): v.lower() for k, v in (synonyms or {}).items()}
        self._bigrams = bigrams
        self._cfg = analyzer or AnalyzerConfig(stemming=True, drop_stopwords=True)
        self.version = f"d{dimension}|bi{int(bigrams)}|syn{len(self._syn)}|tok{TOKENIZER_VERSION}"

    def _features(self, text: str) -> list[str]:
        toks = [self._syn.get(t, t) for t in tokenize(text, self._cfg)]
        feats = list(toks)
        if self._bigrams:
            feats.extend(f"{a} {b}" for a, b in zip(toks, toks[1:], strict=False))
        return feats

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        counts: dict[str, int] = {}
        for f in self._features(text):
            counts[f] = counts.get(f, 0) + 1
        for feat, c in counts.items():
            h = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "big") % self.dimension
            sign = 1.0 if h[4] & 1 else -1.0
            vec[idx] += sign * (1.0 + math.log(c))
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)
