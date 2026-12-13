"""Step 4a: the two fingerprints.

  content hash   fingerprint of the chunk's OWN text only. Used for point ids and duplicate grouping (the diff
                 compares identity_hash below, which ignores formatting).
                 Computed in chunker.content_hash.
  embedding key  fingerprint of the exact string sent to the embedding model + model name + version.
                 Used by the embedding cache ("have we already paid for this vector?").

The embedded string is  "<document title> > <section path>\\n\\n<chunk text>".  The context prefix means the
same paragraph under two different headings is embedded (and cached) separately, and renaming a heading
re-embeds only that section. Overlap text is deliberately excluded from both fingerprints.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol


class HasContext(Protocol):
    """Anything with chunk text and a section path: a fresh Chunk or a StoredChunk from the manifest."""

    @property
    def text(self) -> str: ...

    @property
    def section_path(self) -> tuple[str, ...]: ...

_SEP = "\x1f"


def context_prefix(title: str, section_path: tuple[str, ...]) -> str:
    return " > ".join(p for p in (title, *section_path) if p)


def embedding_text(chunk: HasContext, title: str = "") -> str:
    prefix = context_prefix(title, chunk.section_path)
    return f"{prefix}\n\n{chunk.text}" if prefix else chunk.text


def embedding_key(chunk: HasContext, title: str, model: str, model_version: str = "") -> str:
    payload = _SEP.join([model, model_version, embedding_text(chunk, title)])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------------------------ same words, new look
# A parser (LlamaParse especially) does not write the same page identically twice: it moves a bold marker past a
# full stop, swaps a bullet symbol, or calls a line a heading one time and not the next. Words are what matter, so
# the diff compares passages by their WORDS ("identity") rather than their exact characters. Only presentation is
# ignored: emphasis marks, bullet symbols, heading marks, runs of whitespace. Everything that can change meaning
# (digits, signs, currency, punctuation inside the text, letter case) is kept, so a real edit is never hidden.
_EMPHASIS = re.compile(r"\*+|__")
_HEADING_MARK = re.compile(r"^[ \t]{0,3}#{1,6}[ \t]+", re.M)
_BULLET = re.compile(r"^[ \t]*[-*+\u2022\u00b7\u25aao][ \t]+", re.M)


def canonical(text: str) -> str:
    text = _HEADING_MARK.sub("", text)
    text = _BULLET.sub("- ", text)
    text = _EMPHASIS.sub("", text)
    return " ".join(text.split())


def identity_hash(text: str) -> str:
    """Fingerprint of a passage's words. The diff uses this; the stored `content_hash` stays the exact text."""
    return hashlib.sha256(canonical(text).encode("utf-8")).hexdigest()
