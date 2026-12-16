"""Card, national ID and bank numbers hidden from the assistant (to-do 29, decided with the owner on 2026-12-14).

They are masked in what a lookup returns (search, reading and table results) before the model sees it, so no answer,
citation card or model provider ever gets the full number; the last 4 characters stay ("•••• 1111") so a person can
still tell two cards apart. Names, emails and phone numbers stay visible: people need them at work. The files
themselves still open in full for whoever may see them.

Each kind is matched by its format and, where it has one, its check digit, so ordinary figures are left alone:
- card numbers: 13 to 19 digits starting 2-6, written together or in groups of 4 (or 4-6-5), with a valid Luhn digit;
- US social security numbers, written 123-45-6789 (the number ranges never issued are left alone);
- Canadian social insurance numbers, written 123 456 789 or 123-456-789, with a valid Luhn digit;
- UK National Insurance numbers (AB 12 34 56 C);
- IBANs (GB82 WEST 1234 5698 7654 32), with a valid mod-97 check;
- other bank account numbers only next to the words "account", "acct" or "a/c": 6 to 17 digits, which have no
  check digit of their own."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

MASK = "•••• "

_CARD = re.compile(r"(?<![\w-])(?:\d{4}([ -])\d{4}\1\d{4}\1\d{4}(?:\1\d{3})?|\d{4}([ -])\d{6}\2\d{5}|\d{13,19})"
                   r"(?![\w-])")
_SSN = re.compile(r"(?<![\w-])(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?![\w-])")
_SIN = re.compile(r"(?<![\w-])[1-79]\d{2}([ -])\d{3}\1\d{3}(?![\w-])")
_NINO = re.compile(r"(?<![\w])(?!BG|GB|KN|NK|NT|TN|ZZ)[A-CEGHJ-PR-TW-Z][A-CEGHJ-NPR-TW-Z]"
                   r" ?\d{2} ?\d{2} ?\d{2} ?[A-D](?!\w)")
_IBAN = re.compile(r"(?<![\w])[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?(?!\w)")
_ACCOUNT = re.compile(r"(?i)\b(?:account|acct|a/c)(?:\s+(?:no|number|num|#))?\.?\s*(?:(?:is|was|=)\s+)?[:#]?\s*"
                      r"(\d[\d -]{4,22}\d)(?![\w-])")  # "account no. 12345678", "account number is 12345678"


def _luhn(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch) * (2 if i % 2 else 1)
        total += d - 9 if d > 9 else d
    return total % 10 == 0


def _iban(s: str) -> bool:
    s = s.replace(" ", "")
    if not 15 <= len(s) <= 34:
        return False
    moved = s[4:] + s[:4]
    return int("".join(str(int(ch, 36)) for ch in moved)) % 97 == 1


def _tail(s: str) -> str:
    return MASK + re.sub(r"[^A-Za-z0-9]", "", s)[-4:]


def mask_text(text: str, found: Counter[str] | None = None) -> str:
    """`text` with every card, national ID and bank number masked; `found` counts them by kind."""
    def sub(kind: str, valid: Any = None, group: int = 0) -> Any:
        def repl(m: re.Match[str]) -> str:
            s = m.group(group)
            if valid is not None and not valid(s):
                return m.group(0)
            if found is not None:
                found[kind] += 1
            return m.group(0).replace(s, _tail(s)) if group else _tail(s)
        return repl

    if not any(ch.isdigit() for ch in text):
        return text
    text = _IBAN.sub(sub("bank account", _iban), text)
    text = _CARD.sub(sub("card", lambda s: s[0] in "23456" and _luhn(re.sub(r"\D", "", s))), text)
    text = _SSN.sub(sub("national ID"), text)
    text = _SIN.sub(sub("national ID", lambda s: _luhn(re.sub(r"\D", "", s))), text)
    text = _NINO.sub(sub("national ID"), text)
    return _ACCOUNT.sub(sub("bank account", lambda s: 6 <= len(re.sub(r"\D", "", s)) <= 17, group=1), text)


def mask(value: Any, found: Counter[str] | None = None, keep: frozenset[str] = frozenset()) -> Any:
    """A lookup's result with every string masked (keys kept). A whole number of 13 to 19 digits that passes the
    card check (a card number a table stored as a number) is masked too. Values under a key in `keep` are left as
    they are: the names a later lookup is addressed by."""
    if isinstance(value, str):
        return mask_text(value, found)
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and 13 <= len(str(abs(value))) <= 19:
        return mask_text(str(value), found) if _luhn(str(abs(value))) and str(abs(value))[0] in "23456" else value
    if isinstance(value, dict):
        return {k: v if k in keep else mask(v, found, keep) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [mask(v, found, keep) for v in value]
    return value
