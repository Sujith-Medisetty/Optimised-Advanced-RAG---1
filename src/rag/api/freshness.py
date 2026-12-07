"""Are the sources of an earlier answer still what they were?

An answer cites passages by id. When a file is replaced or deleted, the passages whose words changed get new ids and
the old ones leave the index (passages that did not change keep theirs). So "this cited passage is no longer in the
index" means exactly "the text this answer relied on has changed or is gone". The check is one batched lookup, with no
model call. It never raises: if the index cannot be asked, nothing is reported and the chat carries on.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

log = logging.getLogger(__name__)

MAX_PASSAGES = 300  # the most recent cited passages looked at (a long chat must stay cheap)


def changed_files(index: Any, messages: Sequence[dict[str, Any]]) -> dict[int, list[str]]:
    """{message id: file names} for assistant messages that cited a passage which has since changed or been removed."""
    cited: list[tuple[int, str, str]] = []  # (message id, passage id, file)
    for m in messages:
        if m.get("role") != "assistant":
            continue
        for s in m.get("sources") or []:
            if s.get("chunk_id") and s.get("path"):
                cited.append((int(m["id"]), str(s["chunk_id"]), str(s["path"])))
    cited = cited[-MAX_PASSAGES:]
    if not cited:
        return {}
    try:
        present = {h.chunk_id for h in index.get(sorted({c for _, c, _ in cited}))}
    except Exception:  # noqa: BLE001 - a freshness label must never break a chat
        log.warning("could not check whether earlier sources changed", exc_info=True)
        return {}
    out: dict[int, list[str]] = {}
    for mid, chunk, path in cited:
        if chunk not in present and path not in out.setdefault(mid, []):
            out[mid].append(path)
    return {mid: files for mid, files in out.items() if files}


def stale_note(changed: dict[int, list[str]]) -> str:
    """The line added to the next question, so the model does not lean on an answer built on old text."""
    files = sorted({f for fs in changed.values() for f in fs})
    if not files:
        return ""
    names = ", ".join(files[:6]) + (f" and {len(files) - 6} more" if len(files) > 6 else "")
    return (f"\n[Files used in earlier answers of this chat have changed or been removed since: {names}. Those earlier "
            "answers may be out of date: do not repeat their figures or claims as current. Search again and answer "
            "from what the search returns now.]")
