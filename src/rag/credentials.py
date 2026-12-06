"""Whose service keys a call runs with.

In the web app nobody shares keys: each person brings their own Voyage, Cohere, Azure and LlamaParse keys (saved
encrypted in their settings). The embedder, reranker and parsers are built once without any key and read the key of the
person a call is made for, from this per-request context: the chat user while they search, the uploader while their file
is being read and embedded. Command-line tools set no context and use the keys passed when the component was built.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar

NAMES = ("voyage_api_key", "cohere_api_key", "azure_docintel_key", "azure_docintel_endpoint", "llamaparse_api_key")
_current: ContextVar[Mapping[str, str] | None] = ContextVar("rag_credentials", default=None)


@contextmanager
def using(creds: Mapping[str, str]) -> Iterator[None]:
    token = _current.set({k: v for k, v in creds.items() if k in NAMES and v})
    try:
        yield
    finally:
        _current.reset(token)


def get(name: str) -> str:
    return (_current.get() or {}).get(name, "")
