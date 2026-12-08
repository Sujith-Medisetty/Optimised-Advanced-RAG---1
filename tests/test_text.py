"""Keyword tokenizer: letters and digits of every script, CJK bigrams, and compatibility with keyword vectors stored by
the ASCII-only version 1 tokenizer."""

from __future__ import annotations

from rag.index.base import ChunkRecord
from rag.index.memory import InMemoryIndex
from rag.index.text import SparseEncoder, legacy_tokenize, tokenize


def test_ascii_text_gives_exactly_the_version_1_tokens() -> None:
    text = "retry_payment validateRefund ERR_3010 --dry-run v2.1 The refunds were processed"
    assert tokenize(text) == legacy_tokenize(text)


def test_letters_of_every_script_are_words() -> None:
    assert tokenize("Herr Müller zahlt") == ["herr", "müller", "zahlt"]
    assert tokenize("Straße") == ["strasse"]  # case-folded, so STRASSE finds it too
    assert tokenize("Αθήνα") == ["αθήνα"]
    assert tokenize("Москва платежи") == ["москва", "платежи"]
    assert tokenize("हिन्दी") == ["हिन्दी"]  # vowel signs (combining marks) stay inside the word
    assert tokenize("café-au-lait") == ["café-au-lait", "café", "au", "lait"]


def test_chinese_japanese_korean_runs_give_character_bigrams() -> None:
    assert tokenize("东京大学") == ["东京", "京大", "大学"]
    assert tokenize("中") == ["中"]  # a single character is kept
    assert tokenize("한국어 검색") == ["한국", "국어", "검색"]
    assert tokenize("ABC東京2024年") == ["abc", "東京", "2024", "年"]


def _index_with(sparse_of: dict[str, object]) -> InMemoryIndex:
    idx = InMemoryIndex(2)
    for i, (key, vec) in enumerate(sparse_of.items()):
        idx.upsert([ChunkRecord(f"{i:032x}", key, 0, key, [1.0, 0.0], vec)])  # type: ignore[arg-type]
    return idx


def test_a_query_matches_documents_stored_by_either_tokenizer() -> None:
    enc = SparseEncoder()
    text = "Herr Müller zahlt die Rechnung"
    old = enc.encode_document(" ".join(legacy_tokenize(text)))  # as version 1 stored it: "ller", "zahlt", ...
    new = enc.encode_document(text)
    idx = _index_with({"old": old, "new": new, "other": enc.encode_document("nothing related here")})
    hits = {h.doc_id for h in idx.search_sparse(enc.encode_query("Müller"), None, 10)}
    assert hits == {"old", "new"}
    cjk = _index_with({"zh": enc.encode_document("东京大学的学生"), "other": enc.encode_document("大阪")})
    assert [h.doc_id for h in cjk.search_sparse(enc.encode_query("大学"), None, 10)] == ["zh"]
