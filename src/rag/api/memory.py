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
  * a note that looks like a secret (an API key, a password) or holds a card, national ID or bank number is refused.
  * a new style preference replaces an older note that says the opposite (short vs detailed, bullet points vs
    tables), and the person is told which note it replaced; for anything else the newer note wins (the rules say so).
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from typing import Any

from rag.api.db import AppDB, new_id
from rag.api.vault import SecretBox, VaultError
from rag.security import personal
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
    "- The notes are oldest first: when two disagree, the later one is the person's current wish.\n"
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


_RECALL = re.compile(r"\b(do|did|can|could|would|will) you (still |even )?(remember|recall)\b", re.I)  # a question
_WORD = re.compile(r"[a-z0-9]{3,}")
_ONE_OFF = re.compile(r"\b(this|that) (one|time|answer|reply|question)\b|\bfor now\b|\bjust (this|now)\b", re.I)
_FILLER = frozenset({"the", "and", "that", "this", "with", "for", "from", "now", "always", "remember", "please",
    "pls", "note", "keep", "mind", "you", "your", "are", "was", "can", "will", "should", "would", "want", "wants",
    "like", "likes", "use", "make", "take", "going", "forward", "don", "not", "forget", "save", "bear", "also",
    "just", "them", "they", "then", "than", "about", "into", "prefer", "prefers", "preferred", "answer", "answers",
    "reply", "replies", "give"})  # words that say nothing about the note itself


def asked_to_remember(message: str) -> bool:
    """True when the person's OWN words ask for something to be kept ("do you remember...?" is a question, not a
    request). Only then may the model's [[save: ...]] marker save a note at once; see `honour_saves`."""
    return bool(_REMEMBER.search(_RECALL.sub(" ", message)))


def _stems(text: str) -> set[str]:
    """The words that carry meaning, cut to 4 letters so "tables"/"table" and "works"/"work" meet."""
    return {w[:4] for w in _WORD.findall(text.lower()) if w not in _FILLER}


def honour_saves(marks: list[tuple[str, str]], message: str) -> list[tuple[str, str]]:
    """The model's markers, with a "save" kept only when the person asked to remember AND the note restates their
    own words; every other save becomes a "suggest" (they press Save). Document text the model read can hold a
    planted [[save: ...]]: it must not ride along when the person happens to ask to remember something else."""
    asked, said = asked_to_remember(message), _stems(message)
    once = not asked and bool(_ONE_OFF.search(message))
    out = []
    for kind, text in marks:
        if kind == "save" and not (asked and _stems(text) & said):
            kind = "suggest"
        if once and kind == "suggest" and _style(text):  # "bullets for this one" is not a lasting preference
            continue
        out.append((kind, text))
    return out


def style_suggestions(message: str) -> list[str]:
    """Notes to propose when the person states a style preference in plain words and the model did not propose one
    itself (a small model often follows the preference but forgets the marker). A suggestion only: nothing is saved
    until the person presses Save. One-off asks ("give me a table") need a lasting wording ("always", "prefer")."""
    if not _ASKING.search(message):
        return []
    lasting = bool(_LASTING.search(message))
    return [note for pattern, note, needs_lasting in _STYLES
            if pattern.search(message) and (lasting or not needs_lasting)]


# Preferences that cannot both hold: (one side, the other side). A note that states only one side of one pair is
# replaced by a new note that states only the other side; a note about anything else, or about two pairs at once
# ("short answers in tables"), is never replaced automatically.
_OPPOSITES: list[tuple[re.Pattern[str], re.Pattern[str]]] = [
    (re.compile(r"\b(short|shorter|brief|concise|to the point|crisp)\b", re.I),
     re.compile(r"\b(detailed|in detail|longer|long|thorough|in depth|more detail|elaborate)\b", re.I)),
    (re.compile(r"\bbullet", re.I), re.compile(r"\btables?\b", re.I)),
]


def _style(text: str) -> tuple[int, int] | None:
    """(pair, side) when the note states exactly one side of exactly one pair, else None."""
    hits = [(i, side) for i, pair in enumerate(_OPPOSITES) for side, p in enumerate(pair) if p.search(text)]
    return hits[0] if len(hits) == 1 else None


def contradicted(new: str, older: Sequence[str]) -> list[str]:
    """The older notes the new one says the opposite of."""
    mine = _style(new)
    if mine is None:
        return []
    return [o for o in older if (s := _style(o)) is not None and s[0] == mine[0] and s[1] != mine[1]]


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
        if personal.mask_text(text) != text:
            raise MemoryError_("That looks like a card, ID or bank number. Notes must not hold them.")
        others = [n["text"] for n in self.notes(user_id) if n["id"] != exclude]
        if text.lower() in (o.lower() for o in others):
            raise MemoryError_("That note is already saved.")
        if not exclude and len(others) >= MAX_NOTES:
            raise MemoryError_(f"You have {MAX_NOTES} notes, the most that can be kept. Delete one first.")
        if sum(len(o) for o in others) + len(text) > MAX_TOTAL_CHARS:
            raise MemoryError_("Your notes are too long in total. Shorten or delete some first.")
        return text

    def add(self, user_id: str, text: str, source: str = "you") -> dict[str, Any]:
        """Save a note; an older note it says the opposite of is deleted, and named in `replaced` so the person is
        told (nothing goes silently)."""
        text = " ".join(text.split())
        gone = [n for n in self.notes(user_id) if n["text"] in contradicted(text, [n["text"]])]
        text = self._check(user_id, text, exclude=gone[0]["id"] if gone else "")  # its room is given back
        for n in gone:
            self._db.delete_user_note(n["id"], user_id)
        note_id = new_id("n")
        now = time.time()
        self._db.add_user_note(note_id, user_id, self._box.seal(text), source, now)
        return {"id": note_id, "text": text, "source": source, "created": now, "updated": now,
                "replaced": [n["text"] for n in gone]}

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
