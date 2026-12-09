"""One text clean-up for every place the evals compare text: quotes against the index, an answer against the expected
facts, a drafted question against its passage.

Different readers write the same words differently: a parser gives "CO<sub>2</sub>", a PDF gives "CO₂", another reader
"CO2"; one dash is "–", another "-"; a table row is "| CO2 | 48 [36-69] |" in one and "CO2 48 [36-69]" in another; a
chart's labels come out in a different order from each reader. The comparisons here are built in three strengths, so
no new document, parser or language needs a new rule:

    unify   the text itself, with only its formatting made the same (Unicode compatibility forms, quotes, dashes and
            minus signs, inline tags). The base of every comparison.
    loose   letters and digits only (decimal points kept, thousands separators dropped): spacing, punctuation, symbols,
            table marks and tags no longer matter, the words and their order still do.
    words   the set of words and numbers: the order no longer matters either (a chart, diagram, flowchart or table
            that a reader walked in a different order). Used only for a long enough quote, inside one or two passages.
"""

from __future__ import annotations

import re
import unicodedata

# every dash and minus: hyphen, non-breaking hyphen, figure dash, en and em dash, horizontal bar, minus sign
DASH = re.compile("[‐-―−﹘﹣－]")
# formatting that sits inside a word: removed with no gap ("CO<sub>2</sub>" is "CO2", "CDR<sup>47</sup>" is "CDR47")
INLINE_TAG = re.compile(r"</?(?:sub|sup|b|i|em|strong|u|s|span|small|mark|code|font|ins|del)(?:\s[^>]*)?>",
                        re.IGNORECASE)
_OTHER_TAG = re.compile(r"</?[a-zA-Z][^<>]{0,200}>")  # <br>, <td>, <p ...>: a break between words
_QUOTES = str.maketrans({"‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
                         "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"',
                         "«": '"', "»": '"'})
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_DECIMAL = re.compile(r"(?<=\d)\.(?=\d)")
_NOT_WORD = re.compile(r"[^\w\x00]|_")
_WORD = re.compile(r"[^\W_]+(?:\.\d+)*")  # "gtco2", "1.5", "2019": letters and digits together


def unify(text: str) -> str:
    """The same text with its formatting made the same: NFKC (CO₂ is CO2, "ﬁ" is "fi", full-width digits are digits,
    a no-break space is a space), one kind of quote and dash, inline tags gone without a gap, other tags a space."""
    t = unicodedata.normalize("NFKC", text).translate(_QUOTES)
    t = DASH.sub("-", t)
    t = INLINE_TAG.sub("", t)
    return _OTHER_TAG.sub(" ", t)


def loose(text: str) -> str:
    """Letters and digits only, lower case: "| CO2 | 48 [36–69] |" and "CO₂ 48 (36-69)" are both "co2483669".
    A decimal point is kept (1.5 is not 15); a thousands comma is dropped (1,000 is 1000)."""
    t = _THOUSANDS.sub("", unify(text).lower())
    t = _DECIMAL.sub("\x00", t)
    return _NOT_WORD.sub("", t).replace("\x00", ".")


def words(text: str) -> list[str]:
    """The words and numbers, lower case, in order (numbers keep their decimal point, lose thousands commas)."""
    return _WORD.findall(_THOUSANDS.sub("", unify(text).lower()))
