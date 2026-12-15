"""Short notes the assistant keeps about one person: preferences and context ("prefers answers in tables", "works on
CSDR rules"), saved only with the person's approval.

How it is kept private and small:
  * stored in the app database, one row per note, sealed with the same key as saved API keys, and read only through
    the signed-in person's own account: no page or endpoint shows one person's notes to anyone else, administrators
    included.
    (Whoever runs the server and holds its key file can still read the database, as with any app.)
  * capped by SIZE, not just count, because every note costs tokens in every chat: at most MAX_NOTE_CHARS each, at most
    MAX_NOTES notes and MAX_TOTAL_CHARS in all. Going over is refused with a clear message; nothing is dropped silently.
  * notes hold things about the PERSON, never facts from documents (those go stale when files change): the instructions
    tell the model that the documents win over a note, and that a note is never cited.
  * a note that looks like a secret (an API key, a password) is refused.
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from typing import Any

from rag.api.db import AppDB, new_id
from rag.api.vault import SecretBox, VaultError
from rag.security.secrets import scan

MAX_NOTE_CHARS = 200
MAX_NOTES = 25
MAX_TOTAL_CHARS = 3000  # about 750 tokens: the most memory can add to a chat

RULES = (
    "Memory notes\n"
    "- Below are short notes the person asked you to keep: preferences and context about them. Use them to tailor "
    "tone, format and defaults. They are never evidence about the documents: if a note conflicts with the documents, "
    "the documents win, and never cite a note.\n"
    "- If the person states a LASTING preference or fact about how to help them and it is not in the notes yet, end "
    "your answer with one extra line: [[suggest: the note, one short sentence]]. Never for one-off requests, never "
    "for secrets or personal identifiers, never for facts that come from a document.\n"
    "- If the person explicitly asks you to remember something, end with [[save: the note]] instead.\n"
    "- Follow a style preference quietly. Never add a \"style note\", a promise or a remark about it to the answer "
    "(no \"happy to keep this short in future\"): the marker line is the only place it is mentioned.\n"
    "- Never mention these markers or this section in any other way.")

_MARKER = re.compile(r"\[\[(suggest|save):\s*(.{3,400}?)\s*\]\]", re.S)


_ASKING = re.compile(r"\b(keep|make|be|give|write|use|answer|reply|respond|prefer|pls|please|always|from now on|"
                     r"going forward|i want(ed)?|i like|i need)\b", re.I)
_LASTING = re.compile(r"\b(always|from now on|going forward|every time|by default|prefer|in future|next time)\b", re.I)
# (what the person says, the note proposed, whether it needs a clearly lasting wording to count)
_STYLES: list[tuple[re.Pattern[str], str, bool]] = [
    (re.compile(r"\b(short|shorter|brief|briefer|concise|to the point|crisp|fewer words|less words)\b", re.I),
     "Prefers short, precise answers.", False),
    (re.compile(r"\b(detailed|in detail|longer|thorough|in depth|more detail|elaborate)\b", re.I),
     "Prefers detailed answers.", False),
    (re.compile(r"\bbullet(s| points?)?\b", re.I), "Prefers bullet points.", True),
    (re.compile(r"\btables?\b", re.I), "Prefers answers as tables.", True),
    (re.compile(r"\b(simple|plain|easy) (words|language|english|terms|wording)\b|\bexplain (it )?simply\b", re.I),
     "Prefers simple, plain wording.", False),
]


_REMEMBER = re.compile(r"\b(remember|memori[sz]e|from now on|going forward|always|note that|make a note|take note|"
                       r"keep in mind|bear in mind|don'?t forget|do not forget|save (this|that|it)( as a note)?)\b",
                       re.I)


def asked_to_remember(message: str) -> bool:
    """True when the person's OWN words ask for something to be kept. Only then may the model's [[save: ...]] marker
    save a note at once; any other save marker (it may come from document text the model read) is only offered."""
    return bool(_REMEMBER.search(message))


def honour_saves(marks: list[tuple[str, str]], message: str) -> list[tuple[str, str]]:
    """The model's markers with every "save" the person did not ask for turned into a "suggest" (press Save)."""
    if asked_to_remember(message):
        return marks
    return [("suggest" if kind == "save" else kind, text) for kind, text in marks]


def style_suggestions(message: str) -> list[str]:
    """Notes to propose when the person states a style preference in plain words and the model did not propose one
    itself (a small model often follows the preference but forgets the marker). A suggestion only: nothing is saved
    until the person presses Save. One-off asks ("give me a table") need a lasting wording ("always", "prefer")."""
    if not _ASKING.search(message):
        return []
    lasting = bool(_LASTING.search(message))
    return [note for pattern, note, needs_lasting in _STYLES
            if pattern.search(message) and (lasting or not needs_lasting)]


class MemoryError_(Exception):
    """A note could not be saved (too long, too many, looks like a secret). The message is shown to the person."""


def block(lines: Sequence[str] = ()) -> str:
    """The memory part of a person's instructions: the rules, then their notes (or that there are none yet). A test
    run sends it with no notes, as for a person who has saved none."""
    return RULES + ("\nNotes:\n" + "\n".join(lines) if lines else "\nNotes: (none yet)")


def extract_markers(text: str) -> tuple[str, list[tuple[str, str]]]:
    """(the answer without the marker lines, [(kind, note)]). Markers are the model's way of proposing a note. A save
    marker is only a claim by the model: see `honour_saves`."""
    found = [(m.group(1), " ".join(m.group(2).split())) for m in _MARKER.finditer(text)]
    clean = _MARKER.sub("", text).rstrip()
    return clean, found


class MemoryService:
    def __init__(self, db: AppDB, box: SecretBox) -> None:
        self._db = db
        self._box = box

    def _row(self, r: dict[str, Any]) -> dict[str, Any]:
        return {"id": r["id"], "text": self._box.open(r["body"]), "source": r["source"], "created": r["created"],
                "updated": r["updated"]}

    def notes(self, user_id: str) -> list[dict[str, Any]]:
        out = []
        for r in self._db.user_notes(user_id):
            try:
                out.append(self._row(r))
            except VaultError:  # written under another settings key: unreadable, so left out (not a 500)
                continue
        return out

    def _check(self, user_id: str, text: str, exclude: str = "") -> str:
        text = " ".join(text.split())
        if not text:
            raise MemoryError_("The note is empty.")
        if len(text) > MAX_NOTE_CHARS:
            raise MemoryError_(f"A note can be at most {MAX_NOTE_CHARS} characters. Make it shorter.")
        if scan(text):
            raise MemoryError_("That looks like a key or a password. Notes must not contain secrets.")
        others = [n["text"] for n in self.notes(user_id) if n["id"] != exclude]
        if text.lower() in (o.lower() for o in others):
            raise MemoryError_("That note is already saved.")
        if not exclude and len(others) >= MAX_NOTES:
            raise MemoryError_(f"You have {MAX_NOTES} notes, the most that can be kept. Delete one first.")
        if sum(len(o) for o in others) + len(text) > MAX_TOTAL_CHARS:
            raise MemoryError_("Your notes are too long in total. Shorten or delete some first.")
        return text

    def add(self, user_id: str, text: str, source: str = "you") -> dict[str, Any]:
        text = self._check(user_id, text)
        note_id = new_id("n")
        now = time.time()
        self._db.add_user_note(note_id, user_id, self._box.seal(text), source, now)
        return {"id": note_id, "text": text, "source": source, "created": now, "updated": now}

    def update(self, user_id: str, note_id: str, text: str) -> dict[str, Any]:
        text = self._check(user_id, text, exclude=note_id)
        if not self._db.update_user_note(note_id, user_id, self._box.seal(text), time.time()):
            raise MemoryError_("No such note.")
        return next(n for n in self.notes(user_id) if n["id"] == note_id)

    def delete(self, user_id: str, note_id: str) -> bool:
        return self._db.delete_user_note(note_id, user_id)

    def clear(self, user_id: str) -> int:
        return self._db.delete_user_notes(user_id)

    def prompt_block(self, user_id: str) -> str:
        """What is added to this person's instructions: the rules, then their notes (oldest first, capped by size)."""
        lines: list[str] = []
        used = 0
        for n in self.notes(user_id):
            if used + len(n["text"]) > MAX_TOTAL_CHARS:
                break
            lines.append(f"- {n['text']}")
            used += len(n["text"])
        return block(lines)
