"""Parse quality: what the parser (LlamaParse) made of a file, checked against the file's own text.

PDF, Word, PowerPoint and HTML files go through the parser; Markdown and text files are read as they are, and tables
cell by cell, so those have nothing to check. The reference is the text the file itself holds: a PDF's embedded text
layer (pypdf), the words of a Word document or of each PowerPoint slide (read from the file's XML), an HTML page's
text. PDFs are compared page by page and PowerPoint files slide by slide (when the parse has one part per slide); Word
and HTML have no fixed pages, so the whole text is compared at once. For a PDF:

The reference is the text embedded in the PDF (read with pypdf). It has no layout, so it says which words and numbers
are on a page, not how they are arranged. Running headers, footers and page numbers are taken out of it first (a
line found on a tenth of the pages and on three or more, or a line that is only a number): a good parse drops them.
Each page of the parse (LlamaParse marks pages with form feeds) is then compared with the same page of the PDF:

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
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from html.parser import HTMLParser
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
CHECK_VERSION = 3  # a stored check made by another version is made again (fields or reference rules differ)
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


PAGE_NUMBER_LINES = 1  # with running headers and footers gone, a page number is the first or last line
NUMBER_ONLY = re.compile(r"\s*[\d\W]{1,6}\s*")


def strip_running_lines(pages: list[str]) -> list[str]:
    """Each page's text without its running headers and footers (a line, digits ignored, that is on a tenth of the
    pages and on three or more) and without a line that is only a number at the top or bottom of the page (a page
    number). A number-only line inside the page is content (a column of figures) and is kept: such lines are not
    "running" either, since with digits ignored every two-digit figure looks the same."""
    seen = Counter(s for p in pages for s in {_shape(line) for line in p.splitlines() if line.strip()})
    limit = max(3, int(len(pages) * REPEATED_SHARE))
    out = []
    for p in pages:
        keep = [line for line in p.splitlines()
                if line.strip() and (seen[_shape(line)] < limit or NUMBER_ONLY.fullmatch(line))]
        edge = set(range(PAGE_NUMBER_LINES)) | set(range(len(keep) - PAGE_NUMBER_LINES, len(keep)))
        keep = [line for i, line in enumerate(keep) if not (i in edge and NUMBER_ONLY.fullmatch(line))]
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
        inside = op.src_start > 0 and op.src_end < len(ref)  # words on both sides
        if inside and is_number(a) and is_number(b) and a != b and a not in in_got and b not in in_ref:
            out.append((a, b))
    return out


@dataclass
class PageCheck:
    page: int
    layer_words: int
    parse_words: int
    kept: int = 0  # page words found on this page of the parse
    moved: int = 0  # page words found only on the page before or after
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
        page, len(ref), len(got), kept, sum(moved_c.values()),
        len(nums), len(nums) - len(lost_nums), lost_nums,
        misreads(ref, got) if order >= WEAK_ORDER else [],  # a scrambled page (charts) cannot be aligned
        [h for h in heads if (w := tokens(clean_markdown(h))) and not set(w) <= on_page],
        order, sorted(t for t in lost.elements() if not is_number(t))[:40])


@dataclass
class DocCheck:
    name: str
    pages_in_file: int
    pages_in_parse: int
    pages: list[PageCheck]
    unit: str = "page"  # page | slide | document (Word, HTML: compared whole)

    def summary(self) -> dict[str, Any]:
        checked = [p for p in self.pages if p.checkable]
        ref = sum(p.layer_words for p in checked)
        got = sum(p.parse_words for p in checked)
        nums = sum(p.numbers for p in checked)
        orders = sorted(p.order for p in checked if p.order is not None)
        order_median = orders[len(orders) // 2] if orders else None
        return {
            "file": self.name, "unit": self.unit, "pages_in_file": self.pages_in_file,
            "pages_in_parse": self.pages_in_parse,
            "pages_checked": len(checked),
            "no_text_layer": [p.page for p in self.pages if not p.checkable],
            "word_recall": round(sum(p.kept + p.moved for p in checked) / ref, 4) if ref else None,
            "words_moved": sum(p.moved for p in checked),
            # parse words that are on the page: the same overlap as `kept`, seen from the parse's side
            "word_precision": round(sum(p.kept for p in checked) / got, 4) if got else None,
            "numbers": nums,
            "number_recall": round(sum(p.numbers_kept for p in checked) / nums, 4) if nums else None,
            "possible_misreads": [{"page": p.page, "file": a, "parse": b} for p in checked for a, b in p.misreads],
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


# ------------------------------------------------------------------------- the file's own text, per format
CHECKED = {".pdf", ".docx", ".pptx", ".html", ".htm"}  # what the parser converts; Markdown and text are read as-is


def _xml_paragraphs(xml: str, para: str, text: str) -> str:
    """The text runs of an Office XML part, one line per paragraph."""
    xml = re.sub(r"<w:tab\s*/>|<a:tab\s*/>|<w:br\s*/>|<a:br\s*/>", " ", xml)
    run = re.compile(rf"<{text}(?:\s[^>]*)?>([^<]*)</{text}>")
    lines = ("".join(run.findall(p)) for p in xml.split(f"</{para}>"))
    return html.unescape("\n".join(line for line in lines if line.strip()))


def _docx_text(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        parts = ["word/document.xml"] + [n for n in ("word/footnotes.xml", "word/endnotes.xml") if n in z.namelist()]
        return "\n".join(_xml_paragraphs(z.read(n).decode("utf-8", "replace"), "w:p", "w:t") for n in parts)


def _pptx_slides(path: Path) -> list[str]:
    """Each slide's text, in the order the presentation shows them."""
    with zipfile.ZipFile(path) as z:
        rels = z.read("ppt/_rels/presentation.xml.rels").decode("utf-8", "replace")
        target = {m.group(1): m.group(2) for m in re.finditer(r'Id="([^"]+)"[^>]*Target="([^"]+)"', rels)}
        target.update({m.group(2): m.group(1) for m in re.finditer(r'Target="([^"]+)"[^>]*Id="([^"]+)"', rels)})
        order = re.findall(r'<p:sldId\b[^>]*r:id="([^"]+)"', z.read("ppt/presentation.xml").decode("utf-8", "replace"))
        names = ["ppt/" + target[r].lstrip("/").removeprefix("ppt/") for r in order if r in target]
        return [_xml_paragraphs(z.read(n).decode("utf-8", "replace"), "a:p", "a:t") for n in names if n in z.namelist()]


class _HTMLText(HTMLParser):
    BLOCK = {"p", "div", "br", "li", "tr", "td", "th", "table", "section", "article",
             "h1", "h2", "h3", "h4", "h5", "h6"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("script", "style", "noscript", "template"):
            self.skip += 1
        elif tag in self.BLOCK:
            self.out.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "noscript", "template"):
            self.skip = max(0, self.skip - 1)

    def handle_data(self, data: str) -> None:
        if not self.skip:
            self.out.append(data)


def _html_text(path: Path) -> str:
    reader = _HTMLText()
    reader.feed(path.read_text(encoding="utf-8", errors="replace"))
    return "".join(reader.out)


def file_text(path: Path) -> tuple[str, list[str]]:
    """The file's own text: (unit, one text per page or slide). Word and HTML give one text: unit "document"."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader  # a dependency of the app already (page counts)

        return "page", strip_running_lines([(pg.extract_text() or "") for pg in PdfReader(str(path)).pages])
    if suffix == ".pptx":
        return "slide", _pptx_slides(path)
    if suffix == ".docx":
        return "document", [_docx_text(path)]
    if suffix in (".html", ".htm"):
        return "document", [_html_text(path)]
    raise ValueError(f"no own-text reader for {suffix} files")


def paired(path: Path, parsed_markdown: str) -> tuple[str, list[str], list[str]]:
    """(unit, the file's text per unit, the parse per unit). Slides whose parse is not one part per slide, and every
    Word and HTML file, are compared as one whole text."""
    unit, ref = file_text(path)
    parsed = parsed_markdown.split("\f")
    if unit == "slide" and len(parsed) != len(ref):
        unit = "document"
    if unit == "document":
        return unit, ["\n".join(ref)], [parsed_markdown.replace("\f", "\n")]
    return unit, ref, parsed


def check_document(name: str, path: Path, parsed_markdown: str) -> DocCheck:
    unit, ref, parsed = paired(path, parsed_markdown)

    def at(texts: list[str], i: int) -> str:
        return texts[i] if 0 <= i < len(texts) else ""

    pages = [check_page(i + 1, ref[i], at(parsed, i), at(parsed, i - 1) + "\n" + at(parsed, i + 1),
                        at(ref, i - 1) + "\n" + at(ref, i + 1)) for i in range(len(ref))]
    return DocCheck(name, len(ref), len(parsed), pages, unit)


def as_dict(doc: DocCheck) -> dict[str, Any]:
    return {"summary": doc.summary(), "pages": [asdict(p) for p in doc.pages]}


# ------------------------------------------------------------------------------- stored checks (the Pipeline page)
def checkable(meta: DocMeta) -> bool:
    """A document the parser converted (not a table, not Markdown or text, which are read as they are)."""
    return meta.source_kind == "doc" and Path(meta.source_path).suffix.lower() in CHECKED


def stored(cache: ParseCache, meta: DocMeta) -> dict[str, Any] | None:
    """The saved check of this file's current reading, or None."""
    path = cache.check_path(meta.file_hash, meta.parser, meta.parser_version)
    try:
        found = json.loads(path.read_text()) if path.is_file() else None
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) and found.get("version") == CHECK_VERSION else None


def run_and_store(cache: ParseCache, meta: DocMeta) -> dict[str, Any] | None:
    """Check this file's current reading and save the result beside the reading. None: not a converted document, or no
    reading."""
    parsed = cache.get(meta.file_hash, meta.parser, meta.parser_version)
    path = Path(meta.source_path)
    if not checkable(meta) or parsed is None or not path.is_file():
        return None
    began = time.perf_counter()
    doc = check_document(path.name, path, parsed.markdown)
    result = {"summary": doc.summary(), "version": CHECK_VERSION, "checked": time.time(),  # the panel reads the summary
              "seconds": round(time.perf_counter() - began, 2),
              "parser": meta.parser}
    target = cache.check_path(meta.file_hash, meta.parser, meta.parser_version)
    cache.write(target, json.dumps(result, default=str))
    if cache.get(meta.file_hash, meta.parser, meta.parser_version) is None:  # deleted meanwhile: keep no copy
        target.unlink(missing_ok=True)
        return None
    return result


def page_texts(cache: ParseCache, meta: DocMeta, page: int) -> dict[str, Any] | None:
    """One page (slide, or the whole Word or HTML text) as the file has it and as the parse has it, side by side."""
    parsed = cache.get(meta.file_hash, meta.parser, meta.parser_version)
    path = Path(meta.source_path)
    if not checkable(meta) or parsed is None or not path.is_file():
        return None
    unit, ref, parts = paired(path, parsed.markdown)
    if not 1 <= page <= len(ref):
        return None
    return {"page": page, "pages": len(ref), "unit": unit, "file": ref[page - 1],
            "parse": parts[page - 1] if page <= len(parts) else ""}
