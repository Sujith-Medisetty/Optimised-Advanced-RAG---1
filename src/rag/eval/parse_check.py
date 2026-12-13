"""Parse quality: what the PDF reader produced, checked page by page against the PDF's own text layer.

The reference is the text embedded in the PDF (read with pypdf). It has no layout, so it says which words and numbers
are on a page, not how they are arranged. Running headers, footers and page numbers are taken out of it first (a
line found on a tenth of the pages and on three or more, or a line that is only a number): a good parse drops them. Each page of
the parse (LlamaParse marks pages with form feeds) is then compared with the same page of the PDF:

- **words:** the share of the page's words the parse kept (recall; a word the parse put on the page before or after
  counts as kept, and is reported as moved) and the share of the parse's words that are on the page (precision;
  descriptions of pictures and text read out of charts lower it without being wrong);
- **numbers:** the share of the page's numbers the parse kept;
- **possible misreads:** the two texts are aligned word by word, and a number replaced by a different number with
  the same words on both sides ("wind fell by 55 %" / "by 65 %") is reported. This is the error that becomes a wrong
  answer, and the alignment keeps unrelated numbers (a page number beside a footnote mark) from being confused;
- **headings:** a parse heading whose words are not on the page;
- **reading order:** how similar the order of the shared words is. Low on a page whose text layer reads straight
  across two columns, or is an OCR layer: then the reference, not the parse, is the weak side (`reference_weak`);
- **no text layer:** a page with almost no embedded text (a scan, or a full-page figure) cannot be checked this way.

Nothing here calls a model or a paid service; it reads the PDF and the cached parse."""

from __future__ import annotations

import html
import json
import re
import time
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rapidfuzz.distance import Indel, Levenshtein

if TYPE_CHECKING:
    from rag.parsing.cache import ParseCache
    from rag.store.manifest import DocMeta

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
_TAG = re.compile(r"<[^>]{0,200}>")
_SCRIPT = re.compile(r"</?su[bp]>", re.I)  # CO<sub>2</sub>, CSDR<sup>1</sup>: joined, as the PDF's text layer has them
_PLAIN_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_HEADING = re.compile(r"^#{1,6}\s+(.*)$", re.M)
MIN_LAYER_WORDS = 15  # fewer embedded words than this: the page is a scan or a figure, not checkable here
LOW_RECALL = 0.9  # a page that keeps less than this share of its words is listed
WEAK_ORDER = 0.8  # median order below this: the text layer itself is out of order (columns, OCR)
REPEATED_SHARE = 0.1  # a line on this share of the pages or more (and on 3 or more) is a running header or footer


def clean_markdown(md: str) -> str:
    """The parse as plain text: tags, link and image syntax, emphasis and table pipes removed (their words kept)."""
    text = _LINK.sub(r"\1", md)
    text = _SCRIPT.sub("", text)
    text = _TAG.sub(" ", text)
    text = html.unescape(text)
    return re.sub(r"[#*_`|>]+", " ", text)


def clean_layer(text: str) -> str:
    """The PDF's text layer as plain text: words split across a line end are joined again (letters only: "2028-29"
    across a line end stays two numbers)."""
    return re.sub(r"([^\W\d])[-\xad]\n([^\W\d])", r"\1\2", text)


def tokens(text: str) -> list[str]:
    """Lower-case words and numbers, in order. Ligatures and full-width forms are folded (NFKC); a number keeps its
    decimal point and loses its thousands commas ("1,859" -> "1859", "0.63" stays)."""
    folded = unicodedata.normalize("NFKC", text).lower().replace("’", "'")
    out = []
    for t in _TOKEN.findall(folded):
        if any(c.isdigit() for c in t):
            t = re.sub(r",(?=\d{3}\b)", "", t)
        out.append(t)
    return out


def is_number(t: str) -> bool:
    """A plain number ("42", "0.63", "13,23"); not a word with digits in it ("CO2", "AR6", a footnote mark glued on)."""
    return _PLAIN_NUMBER.fullmatch(t) is not None


def _shape(line: str) -> str:
    return re.sub(r"\d+", "#", " ".join(line.split()).lower())


def strip_running_lines(pages: list[str]) -> list[str]:
    """Each page's text without its running headers and footers (a line, digits ignored, that is on a tenth of the
    pages and on three or more) and without lines that are only a number (page numbers)."""
    seen = Counter(s for p in pages for s in {_shape(line) for line in p.splitlines() if line.strip()})
    limit = max(3, int(len(pages) * REPEATED_SHARE))
    out = []
    for p in pages:
        keep = [line for line in p.splitlines()
                if line.strip() and seen[_shape(line)] < limit and not re.fullmatch(r"\s*[\d\W]{1,6}\s*", line)]
        out.append("\n".join(keep))
    return out


def misreads(ref: list[str], got: list[str]) -> list[tuple[str, str]]:
    """Numbers replaced by a different number with the same words on both sides, in an alignment of the two texts,
    where the PDF's number is nowhere in the parse of the page and the parse's number nowhere on the PDF page (when
    both are on both sides, the two texts only list them in another order: chart labels, a list in two columns)."""
    in_ref, in_got = set(ref), set(got)
    out = []
    for op in Levenshtein.opcodes(ref, got):
        if op.tag != "replace" or op.src_end - op.src_start != 1 or op.dest_end - op.dest_start != 1:
            continue
        a, b = ref[op.src_start], got[op.dest_start]
        if is_number(a) and is_number(b) and a != b and op.src_start > 0 and op.src_end < len(ref) and a not in in_got and b not in in_ref:
            out.append((a, b))
    return out


@dataclass
class PageCheck:
    page: int
    layer_words: int
    parse_words: int
    kept: int = 0  # page words found on this page of the parse
    moved: int = 0  # page words found only on the page before or after
    right: int = 0  # parse words that are on the page
    numbers: int = 0
    numbers_kept: int = 0
    lost_numbers: list[str] = field(default_factory=list)
    misreads: list[tuple[str, str]] = field(default_factory=list)  # (in the PDF, in the parse)
    headings_not_on_page: list[str] = field(default_factory=list)
    order: float | None = None  # 1.0: the shared words come in the same order
    lost_words: list[str] = field(default_factory=list)

    @property
    def checkable(self) -> bool:
        return self.layer_words >= MIN_LAYER_WORDS

    @property
    def recall(self) -> float:
        return (self.kept + self.moved) / self.layer_words if self.layer_words else 0.0


def check_page(page: int, layer_text: str, parse_md: str, neighbours: str = "", neighbour_layer: str = "") -> PageCheck:
    """One page. `neighbours`: the parse of the pages just before and after, where a moved word is looked for;
    `neighbour_layer`: the PDF's text of those pages, where a moved heading is looked for."""
    ref = tokens(clean_layer(layer_text))
    got = tokens(clean_markdown(parse_md))
    if len(ref) < MIN_LAYER_WORDS:
        return PageCheck(page, len(ref), len(got))
    ref_c, got_c = Counter(ref), Counter(got)
    kept = sum((ref_c & got_c).values())
    lost = ref_c - got_c
    moved_c = lost & Counter(tokens(clean_markdown(neighbours)))
    lost -= moved_c
    nums = [t for t in ref if is_number(t)]
    lost_nums = sorted(t for t in lost.elements() if is_number(t))
    on_page = set(ref) | set(tokens(clean_layer(neighbour_layer)))
    heads = [h.strip() for h in _HEADING.findall(parse_md)]
    common = set(ref) & set(got)
    order = 1 - Indel.normalized_distance([t for t in ref if t in common], [t for t in got if t in common])
    order = round(order, 3)
    return PageCheck(
        page, len(ref), len(got), kept, sum(moved_c.values()), sum((got_c & ref_c).values()),
        len(nums), len(nums) - len(lost_nums), lost_nums,
        misreads(ref, got) if order >= WEAK_ORDER else [],  # a scrambled page (charts) cannot be aligned
        [h for h in heads if (w := tokens(clean_markdown(h))) and not set(w) <= on_page],
        order, sorted(t for t in lost.elements() if not is_number(t))[:40])


@dataclass
class DocCheck:
    name: str
    pages_in_pdf: int
    pages_in_parse: int
    pages: list[PageCheck]

    def summary(self) -> dict[str, Any]:
        checked = [p for p in self.pages if p.checkable]
        ref = sum(p.layer_words for p in checked)
        got = sum(p.parse_words for p in checked)
        nums = sum(p.numbers for p in checked)
        orders = sorted(p.order for p in checked if p.order is not None)
        order_median = orders[len(orders) // 2] if orders else None
        return {
            "file": self.name, "pages_in_pdf": self.pages_in_pdf, "pages_in_parse": self.pages_in_parse,
            "pages_checked": len(checked),
            "no_text_layer": [p.page for p in self.pages if not p.checkable],
            "word_recall": round(sum(p.kept + p.moved for p in checked) / ref, 4) if ref else None,
            "words_moved": sum(p.moved for p in checked),
            "word_precision": round(sum(p.right for p in checked) / got, 4) if got else None,
            "numbers": nums,
            "number_recall": round(sum(p.numbers_kept for p in checked) / nums, 4) if nums else None,
            "possible_misreads": [{"page": p.page, "pdf": a, "parse": b} for p in checked for a, b in p.misreads],
            "headings_not_on_page": [{"page": p.page, "headings": p.headings_not_on_page}
                                     for p in checked if p.headings_not_on_page],
            "low_recall_pages": [{"page": p.page, "recall": round(p.recall, 3), "lost": p.lost_words[:12],
                                  "lost_numbers": p.lost_numbers[:12]}
                                 for p in checked if p.recall < LOW_RECALL],
            "pages_losing_numbers": sorted(({"page": p.page, "numbers": p.lost_numbers[:12]}
                                            for p in checked if p.lost_numbers), key=lambda x: -len(x["numbers"])),
            "order_median": order_median,
            "order_low_pages": [p.page for p in checked if p.order is not None and p.order < WEAK_ORDER],
            # the text layer itself is out of order (two columns read across, or an OCR layer): the comparison
            # says more about the PDF than about the parse
            "reference_weak": order_median is not None and order_median < WEAK_ORDER,
        }


def check_document(name: str, pdf: Path, parsed_markdown: str) -> DocCheck:
    from pypdf import PdfReader  # a dependency of the app already (page counts)

    layer = strip_running_lines([(pg.extract_text() or "") for pg in PdfReader(str(pdf)).pages])
    parsed = parsed_markdown.split("\f")

    def at(texts: list[str], i: int) -> str:
        return texts[i] if 0 <= i < len(texts) else ""

    pages = [check_page(i + 1, layer[i], at(parsed, i), at(parsed, i - 1) + "\n" + at(parsed, i + 1),
                        at(layer, i - 1) + "\n" + at(layer, i + 1)) for i in range(len(layer))]
    return DocCheck(name, len(layer), len(parsed), pages)


def as_dict(doc: DocCheck) -> dict[str, Any]:
    return {"summary": doc.summary(), "pages": [asdict(p) for p in doc.pages]}


# ------------------------------------------------------------------------------- stored checks (the Pipeline page)
def checkable(meta: DocMeta) -> bool:
    return meta.doc_type == "pdf" and Path(meta.source_path).suffix.lower() == ".pdf"


def stored(cache: ParseCache, meta: DocMeta) -> dict[str, Any] | None:
    """The saved check of this file's current reading, or None."""
    path = cache.check_path(meta.file_hash, meta.parser, meta.parser_version)
    try:
        return json.loads(path.read_text()) if path.is_file() else None
    except (OSError, ValueError):
        return None


def run_and_store(cache: ParseCache, meta: DocMeta) -> dict[str, Any] | None:
    """Check this PDF's current reading and save the result beside the reading. None: not a PDF, or no reading."""
    parsed = cache.get(meta.file_hash, meta.parser, meta.parser_version)
    pdf = Path(meta.source_path)
    if not checkable(meta) or parsed is None or not pdf.is_file():
        return None
    began = time.perf_counter()
    doc = check_document(pdf.name, pdf, parsed.markdown)
    result = {**as_dict(doc), "checked": time.time(), "seconds": round(time.perf_counter() - began, 2),
              "parser": meta.parser}
    target = cache.check_path(meta.file_hash, meta.parser, meta.parser_version)
    cache.write(target, json.dumps(result, default=str))
    if cache.get(meta.file_hash, meta.parser, meta.parser_version) is None:  # deleted meanwhile: keep no copy
        target.unlink(missing_ok=True)
        return None
    return result


def page_texts(cache: ParseCache, meta: DocMeta, page: int) -> dict[str, Any] | None:
    """One page as the PDF's text layer has it and as the parse has it, for a side-by-side view."""
    from pypdf import PdfReader

    parsed = cache.get(meta.file_hash, meta.parser, meta.parser_version)
    pdf = Path(meta.source_path)
    if not checkable(meta) or parsed is None or not pdf.is_file():
        return None
    pages = PdfReader(str(pdf)).pages
    if not 1 <= page <= len(pages):
        return None
    parts = parsed.markdown.split("\f")
    return {"page": page, "pages": len(pages), "pdf": pages[page - 1].extract_text() or "",
            "parse": parts[page - 1] if page <= len(parts) else ""}
