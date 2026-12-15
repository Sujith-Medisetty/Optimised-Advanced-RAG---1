"""Is an earlier answer in a chat still based on the current files?

Every file has `content_at`: when its content last changed in the index. Every saved answer carries a small tag: the
files it used (cited or not) and when it started reading. At each new question the chat is checked: an answer is out
of date if a file it used changed after it started (or was removed), and an answer that found nothing is out of date
if a file the person can see was added or changed after it. That is a few small lookups: no model call, no tokens.

What the person and the model are told:
  * one update notice, saved with the next question, so it stays in the history once (old messages are never edited,
    which keeps the model's prompt cache intact). It names the changed files and the earlier questions affected.
  * answers that used nothing (answered from the chat itself) inherit the tag of the answer before them, so a figure
    repeated from an out-of-date answer stays out of date.
A false alarm costs one extra search; a missed warning costs a wrong answer, so every doubt resolves to warn.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from rag.api.prompts import safe_name

_UPLOAD_ID = re.compile(r"(?:^|/)(f_[0-9a-f]{12})(?:/|$)")
QUESTION_CHARS = 70
MAX_NAMED = 6


def used_files(sources: Mapping[int, dict[str, Any]] | Sequence[dict[str, Any]]) -> list[dict[str, str]]:
    """The uploaded files behind a set of sources: [{id, name}], in order, once each. Other paths are skipped."""
    items = sources.values() if isinstance(sources, Mapping) else sources
    out: list[dict[str, str]] = []
    for s in items:
        for path in [str(s.get("path") or ""), *map(str, s.get("paths") or [])]:  # a joined query names several files
            m = _UPLOAD_ID.search(path)
            if m and all(o["id"] != m.group(1) for o in out):
                out.append({"id": m.group(1), "name": path.rsplit("/", 1)[-1]})
    return out


def answer_tag(consulted: Mapping[int, dict[str, Any]], tool_calls: int, started: float,
               earlier: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """What to save with an answer. `earlier`: the chat's messages so far (to inherit from when no tools were used)."""
    files = used_files(consulted)
    if files:
        return {"kind": "files", "files": files, "read_at": started}
    if tool_calls > 0:
        return {"kind": "empty", "files": [], "read_at": started}  # searched and found nothing
    for m in reversed(earlier):  # answered from the chat alone: only as fresh as the answers it drew on
        if m.get("role") == "assistant" and isinstance(m.get("tag"), dict) and m["tag"].get("kind") != "none":
            # `from` names the answer whose files this one really depends on, so being told about that answer covers
            # this one too (otherwise the same notice would repeat on every later turn)
            return {**m["tag"], "from": m["tag"].get("from", m["id"])}
    return {"kind": "none", "files": [], "read_at": started}


@dataclass
class Stale:
    message_id: int
    changed: list[str] = field(default_factory=list)  # file names replaced since
    removed: list[str] = field(default_factory=list)
    added: list[str] = field(default_factory=list)  # for answers that found nothing: files that appeared since


def _notified_at(messages: Sequence[Mapping[str, Any]]) -> dict[int, float]:
    seen: dict[int, float] = {}
    for m in messages:
        if m.get("role") == "user" and m.get("notice_for"):
            for mid in m["notice_for"]:
                seen[int(mid)] = max(seen.get(int(mid), 0.0), float(m.get("notice_at", 0.0)))
    return seen


def stale_answers(messages: Sequence[Mapping[str, Any]], uploads: Mapping[str, dict[str, Any]],
                  visible: Callable[[dict[str, Any]], bool], *, only_unnotified: bool) -> list[Stale]:
    """`uploads`: every upload by id (to see what changed or was removed). `visible`: may this person see that file."""
    told = _notified_at(messages) if only_unnotified else {}
    seen_files = [u for u in uploads.values() if visible(u)]
    out: list[Stale] = []
    for m in messages:
        tag = m.get("tag")
        if m.get("role") != "assistant" or not isinstance(tag, dict) or tag.get("kind") in (None, "none"):
            continue
        since = max(float(tag.get("read_at", 0.0)), told.get(int(m["id"]), 0.0), told.get(int(tag.get("from", 0)), 0.0))
        st = Stale(int(m["id"]))
        if tag["kind"] == "files":
            for f in tag.get("files", []):
                row = uploads.get(f["id"])
                if row is None:
                    st.removed.append(f["name"])
                elif float(row.get("content_at", 0.0)) > since:
                    st.changed.append(str(row.get("filename") or f["name"]))
        else:  # found nothing: a file that appeared or changed since could now hold the answer
            st.added = [str(u["filename"]) for u in seen_files if float(u.get("content_at", 0.0)) > since]
        if st.changed or st.removed or st.added:
            out.append(st)
    return out


def _question_before(messages: Sequence[Mapping[str, Any]], message_id: int) -> str:
    asked = ""
    for m in messages:
        if int(m["id"]) == message_id:
            break
        if m.get("role") == "user" and m.get("text"):
            asked = " ".join(str(m["text"]).split())
    return asked if len(asked) <= QUESTION_CHARS else asked[:QUESTION_CHARS].rstrip() + "…"


def _names(files: list[str]) -> str:
    uniq = list(dict.fromkeys(files))
    return ", ".join(uniq[:MAX_NAMED]) + (f" and {len(uniq) - MAX_NAMED} more" if len(uniq) > MAX_NAMED else "")


@dataclass
class Notice:
    text: str  # for the model, saved with the person's next question
    ui: str  # one line for the chat screen
    message_ids: list[int]


def build_notice(stale: Sequence[Stale], messages: Sequence[Mapping[str, Any]],
                 summarized_upto: int = 0) -> Notice | None:
    if not stale:
        return None
    changed = [f for s in stale for f in s.changed]
    removed = [f for s in stale for f in s.removed]
    added = [f for s in stale for f in s.added]
    parts: list[str] = []  # for the model: names cleaned like everywhere else a file name reaches the prompt
    ui: list[str] = []  # for the screen: the names as the person wrote them

    def verb(files: list[str]) -> str:
        return "was" if len(set(files)) == 1 else "were"

    def said(files: list[str]) -> str:
        return f"{_names([safe_name(f) for f in files])} {verb(files)}"

    if changed or removed:
        both = []
        if changed:
            both.append(f"{said(changed)} replaced")
            ui.append(f"{_names(changed)} {verb(changed)} updated")
        if removed:
            both.append(f"{said(removed)} removed")
            ui.append(f"{_names(removed)} {verb(removed)} removed")
        parts.append(" and ".join(both))
    if added:
        parts.append(f"{said(added)} added or changed")
        ui.append(f"{_names(added)} {verb(added)} added or changed")
    asked = [q for s in stale if (q := _question_before(messages, s.message_id))]
    listed = "\n".join(f'  - "{q}"' for q in asked[:MAX_NAMED])
    listed += f"\n  - and {len(asked) - MAX_NAMED} more earlier questions" if len(asked) > MAX_NAMED else ""
    # only new or changed text can turn an earlier "found nothing" wrong; a removal cannot
    nothing = bool(added or changed)
    # Spelled out rule by rule: a model follows "do X for these, Y for the rest" far more reliably than a hint.
    text = (f"\n[Update: {', and '.join(parts)} since earlier answers in this chat.\n"
            "OUT OF DATE: the answers to these earlier questions used the old content"
            + (" (or found nothing, which may no longer be true)" if nothing else "") + f":\n{listed}\n"
            "- Do NOT reuse facts from those answers"
            + (", and do not repeat that nothing was found" if nothing else "")
            + ". If the question needs them, Search again.\n"
            "- Every other earlier answer, and every answer given AFTER this note, is still valid: reuse it without "
            "searching when it already contains what is asked.")
    if _notified_at(messages):  # only when an earlier note is still in the chat
        text += ("\n- If there are several [Update: ...] notes in this chat, the most recent one counts: it lists "
                 "every answer that is out of date now.")
    if any(s.message_id <= summarized_upto for s in stale):
        text += "\n- The conversation summary may also contain figures from the out-of-date answers: do not trust them."
    return Notice(text + "]", "; ".join(ui), [s.message_id for s in stale])
