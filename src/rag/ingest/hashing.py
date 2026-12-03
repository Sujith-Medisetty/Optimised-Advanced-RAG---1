"""Step 4a: the two fingerprints.

  content hash   fingerprint of the chunk's OWN text only. Used by the diff ("is this chunk unchanged?").
                 Computed in chunker.content_hash.
  embedding key  fingerprint of the exact string sent to the embedding model + model name + version.
                 Used by the embedding cache ("have we already paid for this vector?").

The embedded string is  "<document title> > <section path>\\n\\n<chunk text>".  The context prefix means the
same paragraph under two different headings is embedded (and cached) separately, and renaming a heading
re-embeds only that section. Overlap text is deliberately excluded from both fingerprints.
"""

from __future__ import annotations

import hashlib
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
