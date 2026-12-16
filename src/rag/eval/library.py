"""Library size and old drafts (eval item 26, B5): does search still find the right passage when the library grows
from a handful of files to hundreds, or holds an old draft of a document with other numbers?

Two experiment copies of the index (chunk_exp.py: their own folder and Qdrant collection, at the live passage size;
the live index is never touched). "library" grows in steps: a question set's own files, then those plus 50, 200 and
500 articles. "drafts" holds the set's files and, for each, an old draft: the same text with every number changed. The
set's search-only test runs on each, as normal runs, so Results and Compare show them.

The articles are Wikipedia pages on the documents' subjects, fetched once (`fetch`) and saved as Markdown under
data/eval/library/articles/ in a fixed order, so every step holds the steps before it. Only the subject searches are
sent; nothing about the person or their files. They are the hard kind of extra file: same subjects, other wording.
Some state the same facts as the documents (the U.S. Senate page gives a senator's minimum age), which a search may
rightly rank first, so a drop is read question by question."""

from __future__ import annotations

import json
import re
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from rag.config import Settings

API = "https://en.wikipedia.org/w/api.php"
AGENT = "rag-eval-library-test/1.0 (search test; public pages only)"
STEPS = (0, 50, 200, 500)  # articles added to the set's own files
MAX_CHARS, MIN_CHARS = 12_000, 2_000  # an article's text is cut at a paragraph before MAX; shorter than MIN: skipped
ORDER = "order.txt"
# Golden-v1's six documents and what each is about
TOPICS = {
    "canada-budget": ["Canadian federal budget", "Canada Workers Benefit", "payday loan Canada",
                      "Department of Finance Canada", "Canada Revenue Agency tax credit", "Canadian defence spending",
                      "housing affordability Canada", "Canada Pension Plan"],
    "ipcc": ["IPCC Sixth Assessment Report", "sea level rise projection", "cost of solar photovoltaics",
             "climate change mitigation pathway", "carbon budget", "Shared Socioeconomic Pathways",
             "global warming of 1.5 °C", "climate change adaptation"],
    "us-constitution": ["Article One of the United States Constitution", "United States Senate",
                        "diversity jurisdiction", "United States Bill of Rights",
                        "amendments to the United States Constitution",
                        "Electoral College", "Supremacy Clause", "Commerce Clause"],
    "eba-csd": ["central securities depository", "Central Securities Depositories Regulation",
                "European Banking Authority", "securities settlement system", "intraday liquidity",
                "credit risk mitigation", "Basel III", "Capital Requirements Regulation"],
    "sherlock": ["The Adventure of the Speckled Band", "The Adventures of Sherlock Holmes",
                 "Sherlock Holmes short story", "Dr. Watson", "Arthur Conan Doyle", "Victorian detective fiction",
                 "Mrs. Hudson", "Baker Street"],
    "nist-ai": ["NIST AI Risk Management Framework", "artificial intelligence risk", "AI governance",
                "trustworthy artificial intelligence", "algorithmic bias", "explainable artificial intelligence",
                "AI safety", "National Institute of Standards and Technology"],
}
Get = Callable[[dict[str, str]], dict[str, Any]]


def wiki_get(params: dict[str, str], tries: int = 6) -> dict[str, Any]:
    """One API request; when Wikipedia asks to slow down (429) or is busy (503), wait as it says (or 5, 10, 20 ...
    seconds) and try again."""
    query = urllib.parse.urlencode({**params, "format": "json", "formatversion": "2"})
    req = urllib.request.Request(f"{API}?{query}", headers={"User-Agent": AGENT})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 - a fixed https address
                out: dict[str, Any] = json.load(resp)
            return out
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 503) or attempt == tries - 1:
                raise
            wait = exc.headers.get("Retry-After", "")
            time.sleep(float(wait) if wait.isdigit() else 5 * 2 ** attempt)
    raise RuntimeError("unreachable")


def slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:80] or "page"


def trim(text: str, limit: int = MAX_CHARS) -> str:
    """The text, cut at the last paragraph break before `limit` characters."""
    if len(text) <= limit:
        return text.strip()
    cut = text.rfind("\n\n", 0, limit)
    return text[:cut if cut > limit // 2 else limit].strip()


def _interleave(lists: Iterable[Sequence[str]]) -> list[str]:
    """The first of each list, then the second of each, ... without repeats: the first 50 cover every subject."""
    lists = [list(x) for x in lists]
    out: list[str] = []
    for i in range(max((len(x) for x in lists), default=0)):
        for x in lists:
            if i < len(x) and x[i] not in out:
                out.append(x[i])
    return out


def saved(out_dir: Path) -> list[Path]:
    """The articles already fetched, in their fixed order."""
    order = out_dir / ORDER
    return [out_dir / n for n in order.read_text().split("\n") if n] if order.is_file() else []


def fetch(out_dir: Path, want: int, get: Get = wiki_get, pause: float = 1.0) -> list[Path]:
    """Save up to `want` articles on the documents' subjects (Markdown, a title line then the text) and their order,
    one request a second. Articles already saved are kept and not fetched again (the order is saved after each)."""
    have = saved(out_dir)
    if len(have) >= want:
        return have[:want]
    out_dir.mkdir(parents=True, exist_ok=True)
    found = []
    for queries in TOPICS.values():
        for q in queries:
            got = get({"action": "query", "list": "search", "srsearch": q, "srlimit": "50", "srnamespace": "0"})
            found.append([r["title"] for r in got.get("query", {}).get("search", [])])
            time.sleep(pause)
    names = {p.name for p in have}
    for title in _interleave(found):
        if len(have) >= want:
            break
        name = f"{slug(title)}.md"
        if name in names:
            continue
        got = get({"action": "query", "prop": "extracts", "explaintext": "1", "redirects": "1", "titles": title})
        pages = got.get("query", {}).get("pages", [])
        text = str(pages[0].get("extract") or "") if pages else ""
        time.sleep(pause)
        if len(text) < MIN_CHARS or "may refer to" in text[:400]:
            continue  # a stub or a list of meanings
        (out_dir / name).write_text(f"# {title}\n\n{trim(text)}\n", encoding="utf-8")
        have.append(out_dir / name)
        names.add(name)
        (out_dir / ORDER).write_text("\n".join(p.name for p in have) + "\n")
    return have


# ------------------------------------------------------------------------------------------------ old drafts
_NUMBER = re.compile(r"\d+")


def draft_of(text: str) -> str:
    """The same text with every number changed: its last digit moved on by one (45 is 46, 2023 is 2024, 0.63 is 1.64).
    An old draft that disagrees with the document on every figure and is otherwise the same."""
    return _NUMBER.sub(lambda m: m.group()[:-1] + str((int(m.group()[-1]) + 1) % 10), text)


def write_drafts(manifest: Any, sources: Sequence[Path], out_dir: Path) -> list[Path]:
    """One old draft per indexed file in `sources`, from its indexed text, saved as Markdown in `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    by_path = {m.source_path: m for m, _ in manifest.docs()}
    out = []
    for src in sources:
        meta = by_path.get(str(src))
        if meta is None:
            continue
        text = "\n\n".join(c.text for c in manifest.chunks(meta.doc_id))  # in order
        path = out_dir / f"{Path(src).stem} (old draft).md"
        path.write_text(f"# Old draft: {meta.title or Path(src).stem}\n\n{draft_of(text)}\n", encoding="utf-8")
        out.append(path)
    return out


# --------------------------------------------------------------------------------------------------- results
def summary(records: Iterable[Any]) -> dict[str, Any]:
    """Of the scored searches: how many gave the assistant a right passage, the mean reciprocal rank of the first,
    and the median search time."""
    scored = [r for r in records if r.verdict in ("pass", "fail")]
    firsts = [((r.search or {}).get("ranks") or {}).get("returned", {}).get("first") for r in scored]
    ms = [sum((r.search_ms or {}).values()) for r in scored if r.search_ms]
    return {"scored": len(scored), "found": sum(1 for r in scored if r.verdict == "pass"),
            "mrr": round(sum(1 / f for f in firsts if f) / len(scored), 3) if scored else 0.0,
            "search_ms": round(statistics.median(ms)) if ms else None}


def from_drafts(records: Iterable[Any], doc_of: Mapping[str, str], drafts: set[str]) -> dict[str, int]:
    """How the old drafts showed up in the passages given: in all, and as the first passage."""
    given = first = total = 0
    for r in records:
        chunks = [s["chunk"] for s in (r.sources or []) if s.get("chunk")]
        total += len(chunks)
        given += sum(1 for c in chunks if doc_of.get(c) in drafts)
        first += 1 if chunks and doc_of.get(chunks[0]) in drafts else 0
    return {"passages": total, "from_drafts": given, "draft_first": first}


def live_chunk_size(settings: Settings) -> int:
    """The passage size the live index uses (a size saved in Settings wins over the starting one)."""
    from rag.api.db import AppDB
    from rag.api.settings import SettingsService
    from rag.api.vault import load_box

    db = AppDB(settings.data_dir / "app.db")
    try:
        over = SettingsService(db, load_box(settings.settings_key, settings.data_dir), settings).workspace_overrides()
    finally:
        db.close()
    return int(over.get("chunk_target_tokens", settings.chunk_target_tokens))
