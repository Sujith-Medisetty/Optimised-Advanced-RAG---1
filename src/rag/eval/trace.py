"""Evidence trace: follow each question's evidence through the pipeline, and say where a wrong answer lost it.

Accuracy alone says THAT an answer was wrong, not WHY. A wrong answer has one of a few causes, and each points at a
different part of the system to fix:

    parse      the evidence is not in the indexed text at all (the parser lost or garbled it)
    no_search  the assistant answered without looking anything up
    out_of_lookups  it kept looking but used every lookup it is allowed (max_tool_calls) before reaching the evidence
    retrieve   no search found the evidence (not in the dense or keyword candidates)
    rank       a search found it, but it did not make the top passages the assistant was given
    answer     the assistant was given the evidence and still answered wrongly
    citation   the answer is right but cites the wrong page

How the evidence is located, per question (best first):
    quote      the question lists `evidence` quotes: each is searched (normalized) in the document's indexed text.
               This also tells whether the parse kept it (P5) and whether one chunk holds it whole (C2).
    page       no quotes, but `source` and `pages`: the chunks of that file on those pages are the evidence. Coarser
               (a page holds several chunks), and the parse and chunk stages cannot be checked.
    table      the evidence is in a spreadsheet (CSV/TSV/XLSX): its passages are only a summary (columns, a few sample
               rows), so the evidence counts as found and given only when a table query ran on the file.
    none       neither: the question is not traced (it still counts for accuracy).

A question with several quotes needs every one of them: a group of chunks per quote, and a stage passes only when
every group has a chunk that reached it. Abstain questions have no evidence and are not traced.

What each answer must record for this (see `Retrieval`): every search's candidates (the fused list) and returned
passages, and every chunk a read tool returned. The trace is computed when the answer is stored, against the index as
it is then, and stored with the answer, so later changes to the index do not rewrite history.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rag.eval.draft import norm
from rag.eval.questions import EvalQuestion

# The order a piece of evidence passes through; a wrong answer is lost at the first stage it fails.
LOSSES = ("parse", "no_search", "out_of_lookups", "retrieve", "rank", "answer", "citation")
LOSS_LABELS = {
    "parse": "Not in the indexed text (parsing)",
    "no_search": "Answered without searching",
    "out_of_lookups": "Used every lookup allowed before reaching it",
    "retrieve": "No search found it (retrieval)",
    "rank": "Found, but not in the passages given (ranking)",
    "answer": "Given the evidence, answered wrongly",
    "citation": "Right answer, wrong page cited",
}
MIN_QUOTE = 12  # shorter quotes match too much to mean anything


@dataclass(frozen=True)
class ChunkView:
    chunk_id: str
    text: str
    page_start: int | None
    page_end: int | None
    start_line: int
    end_line: int


@dataclass(frozen=True)
class DocView:
    doc_id: str
    source_path: str
    title: str
    chunks: tuple[ChunkView, ...]
    kind: str = "doc"  # "data" for a CSV/TSV/XLSX file: its passages are only a summary, its rows are reached by SQL


@dataclass(frozen=True)
class Evidence:
    method: str  # quote | page | none
    groups: tuple[frozenset[str], ...] = ()  # one set of chunk ids per quote (or one for the pages)
    parsed: bool | None = None  # every quote is in the indexed text (quote method only)
    intact: bool | None = None  # every quote sits whole inside one chunk (quote method only)
    note: str = ""
    labels: tuple[str, ...] = ()  # what each group is, for people: the quote itself, or "pages 3, 4"
    files: tuple[frozenset[str], ...] = ()  # the file(s) each group's chunks belong to (a table query reaches a file)


@dataclass
class Retrieval:
    """What one answer's lookups returned, recorded while it runs."""
    # {"candidates": [...], "returned": [...], "dense": [...], "sparse": [...]}: fused list, passages given, and what
    # the meaning (vector) and keyword (BM25) searches found on their own
    searches: list[dict[str, list[str]]] = field(default_factory=list)
    read: list[str] = field(default_factory=list)  # chunk ids a read tool returned (sections, neighbours, line ranges)
    tables: list[str] = field(default_factory=list)  # files a table query (SQL over a CSV/XLSX) ran on successfully

    def to_json(self) -> dict[str, Any]:
        return {"searches": self.searches, "read": self.read, "tables": self.tables}

    @staticmethod
    def from_json(d: dict[str, Any] | None) -> Retrieval:
        d = d or {}
        return Retrieval([{k: list(s.get(k, [])) for k in ("candidates", "returned", "dense", "sparse")
                           if k in s or k in ("candidates", "returned")}
                          for s in d.get("searches", [])], list(d.get("read", [])), list(d.get("tables", [])))


# ------------------------------------------------------------------------------------------- locating evidence
def matching_docs(source: str, docs: Iterable[DocView]) -> list[DocView]:
    want = source.casefold().strip()
    if not want:
        return []
    return [d for d in docs if want in d.source_path.casefold() or want in d.title.casefold()]


def locate(q: EvalQuestion, docs: Sequence[DocView]) -> Evidence:
    """Where this question's evidence lives in the index (see the module notes)."""
    if q.kind == "abstain":
        return Evidence("none", note="abstain question: nothing to trace")
    found = matching_docs(q.source, docs) if q.source else list(docs)
    if q.source and not found:
        return Evidence("none", note=f"no indexed file matches {q.source!r}")
    text = [d for d in found if d.kind != "data"]
    data = frozenset(d.source_path for d in found if d.kind == "data")
    quotes = [x for x in q.evidence if len(norm(x)) >= MIN_QUOTE]
    if quotes:
        return _by_quotes(quotes, text, data)
    if data and not text:  # only spreadsheets (named, or all the run has): only a table query reaches their rows
        return Evidence("table", (frozenset(),), labels=("a table query on " + ", ".join(sorted(
            Path(x).name for x in data)),), files=(data,))
    if q.pages and q.source and text:
        return _by_pages(q.pages, text)
    return Evidence("none", note="no evidence quote or page to follow")


def _by_quotes(quotes: Sequence[str], docs: Sequence[DocView], data: frozenset[str] = frozenset()) -> Evidence:
    """Each quote is looked for in each document's indexed text (its chunks, normalized and joined in order). Where it
    is found, every chunk its span touches is its evidence: one chunk when it sits whole inside one (intact), several
    when chunking split it. A quote not in any document's text, when the question also covers spreadsheets (`data`),
    is taken to be a spreadsheet row: their passages are only a summary, so it is reached by a table query on them,
    and it is not a parse loss."""
    joined = [_joined(d) for d in docs]
    owner = {c.chunk_id: d.source_path for d in docs for c in d.chunks}
    groups: list[frozenset[str]] = []
    files: list[frozenset[str]] = []
    parsed = intact = True
    in_text = 0
    for quote in quotes:
        nq = norm(quote)
        hit: set[str] = set()
        whole = False
        for text, spans in joined:
            at = text.find(nq)
            while at >= 0:
                touched = [cid for cid, a, b in spans if a < at + len(nq) and b > at]
                hit.update(touched)
                whole = whole or len(touched) == 1
                at = text.find(nq, at + 1)
        if not hit and data:
            groups.append(frozenset())
            files.append(data)
            continue
        in_text += 1
        if not hit:
            parsed = intact = False
        elif not whole:
            intact = False
        groups.append(frozenset(hit))
        files.append(frozenset(owner[c] for c in hit))
    if not in_text:  # every quote is a spreadsheet row: nothing to check about parsing or chunking
        return Evidence("table", tuple(groups), None, None, "", tuple(quotes), tuple(files))
    return Evidence("quote", tuple(groups), parsed, intact,
                    "" if parsed else "a quote is not in the indexed text", tuple(quotes), tuple(files))


def missing_quotes(quotes: Sequence[str], docs: Sequence[DocView]) -> list[str]:
    """The quotes that are too short or not in these documents' indexed text, word for word (after the same clean-up
    the trace uses). Used to refuse a bad quote when a question is saved, so it never shows up as a parse loss."""
    joined = [_joined(d)[0] for d in docs]
    return [x for x in quotes if len(norm(x)) < MIN_QUOTE or not any(norm(x) in t for t in joined)]


def _joined(doc: DocView) -> tuple[str, list[tuple[str, int, int]]]:
    """A document's chunks normalized and joined with single spaces, with each chunk's character span."""
    parts, spans, pos = [], [], 0
    for c in doc.chunks:
        t = norm(c.text)
        if not t:
            continue
        spans.append((c.chunk_id, pos, pos + len(t)))
        parts.append(t)
        pos += len(t) + 1
    return " ".join(parts), spans


def _by_pages(pages: Sequence[int], docs: Sequence[DocView]) -> Evidence:
    wanted = set(pages)
    ids = frozenset(c.chunk_id for d in docs for c in d.chunks
                    if c.page_start is not None and wanted & set(range(c.page_start, (c.page_end or c.page_start) + 1)))
    if not ids:
        return Evidence("none", note=f"no indexed passage is on page(s) {sorted(wanted)}")
    files = frozenset(d.source_path for d in docs for c in d.chunks if c.chunk_id in ids)
    return Evidence("page", (ids,), labels=("pages " + ", ".join(map(str, sorted(wanted))),), files=(files,))


# ----------------------------------------------------------------------------------------------- one answer
def _reached(ev: Evidence, i: int, chunks: set[str], tables: set[str]) -> bool:
    """Group i reached this point: one of its chunks is in `chunks`, or a table query ran over its file (SQL reads the
    whole table, so the rows it needed were within reach; which rows it picked is the answer's job)."""
    files = ev.files[i] if i < len(ev.files) else frozenset()
    return bool(ev.groups[i] & chunks) or bool(files & tables)


def _all_reached(ev: Evidence, chunks: set[str], tables: set[str]) -> bool:
    return bool(ev.groups) and all(_reached(ev, i, chunks, tables) for i in range(len(ev.groups)))


def trace(ev: Evidence, got: Retrieval, verdict: str, page_ok: bool | None,
          out_of_lookups: bool = False) -> dict[str, Any]:
    """The stages this answer's evidence passed, and (for a wrong answer) the first one it failed."""
    if ev.method == "none":
        return {"method": "none", "note": ev.note}
    candidates = {c for s in got.searches for c in s.get("candidates", [])} | {
        c for s in got.searches for c in s.get("returned", [])}
    returned = {c for s in got.searches for c in s.get("returned", [])}
    given = returned | set(got.read)
    tables = set(got.tables)
    dense = {c for s in got.searches for c in s.get("dense", [])}
    sparse = {c for s in got.searches for c in s.get("sparse", [])}
    stages: dict[str, bool | None] = {
        "parsed": ev.parsed, "intact": ev.intact,
        "searched": bool(got.searches or got.read or got.tables),
        "found": _all_reached(ev, candidates, tables),
        # which kind of search found it on its own (None for spreadsheets: SQL, not search)
        "by_meaning": None if ev.method == "table" else _all_reached(ev, dense, set()),
        "by_keyword": None if ev.method == "table" else _all_reached(ev, sparse, set()),
        "given": _all_reached(ev, given, tables),
        "correct": verdict == "pass" if verdict in ("pass", "fail") else None,
        "cited": page_ok,
        "out_of_lookups": out_of_lookups,
    }
    lost = lost_at(stages, verdict, page_ok)
    out: dict[str, Any] = {"method": ev.method, "stages": stages, "lost_at": lost}
    if len(ev.groups) > 1:  # several pieces: how many got how far, and which never reached the assistant
        reached = [_reached(ev, i, given, tables) for i in range(len(ev.groups))]
        out["pieces"] = {"total": len(ev.groups),
                         "found": sum(1 for i in range(len(ev.groups)) if _reached(ev, i, candidates, tables)),
                         "given": sum(reached),
                         "not_given": [lab[:160] for ok, lab in zip(reached, ev.labels, strict=False) if not ok]}
    if ev.note:
        out["note"] = ev.note
    return out


def lost_at(stages: dict[str, Any], verdict: str, page_ok: bool | None) -> str:
    """The first stage a wrong answer failed ("" for a right answer with a right or unchecked citation). The verdict
    is passed in, not read from the stages, so a judge's later verdict on an explanation is used."""
    if verdict == "fail":
        if stages.get("parsed") is False:
            return "parse"
        if not stages.get("searched"):
            return "no_search"
        if not stages.get("given") and stages.get("out_of_lookups"):
            return "out_of_lookups"
        if not stages.get("given"):
            return "rank" if stages.get("found") else "retrieve"
        return "answer"
    return "citation" if verdict == "pass" and page_ok is False else ""


# ---------------------------------------------------------------------------------------------- a whole run
def scorecard(records: Iterable[Any]) -> dict[str, Any] | None:
    """Stage pass rates over the traced answers, and where the wrong answers were lost (with the questions behind
    each). None when no answer of the run carries a trace (runs made before traces were recorded)."""
    traced = [r for r in records if getattr(r, "trace", None) and r.trace.get("method") in ("quote", "page", "table")
              and r.verdict in ("pass", "fail")]
    if not traced:
        return None

    # the verdict may have changed since the answer was stored (a judge scored an explanation): use the current one
    rows = [({**r.trace["stages"], "correct": r.verdict == "pass"}, lost_at(r.trace["stages"], r.verdict, r.page_ok),
             r.qid) for r in traced]

    def rate(stage: str) -> dict[str, Any] | None:
        vals = [st[stage] for st, _, _ in rows if st.get(stage) is not None]
        return {"passed": sum(1 for v in vals if v), "of": len(vals)} if vals else None

    losses = Counter(lost for _, lost, _ in rows if lost)
    questions: dict[str, list[str]] = {}
    for _, lost, qid in rows:
        if lost and qid not in questions.setdefault(lost, []):
            questions[lost].append(qid)
    return {
        "traced": len(traced),
        "by_quote": sum(1 for r in traced if r.trace["method"] == "quote"),
        "by_table": sum(1 for r in traced if r.trace["method"] == "table"),
        "stages": {s: rate(s) for s in ("parsed", "intact", "searched", "found", "by_meaning", "by_keyword", "given",
                                         "correct", "cited")},
        "losses": [{"stage": s, "label": LOSS_LABELS[s], "count": losses[s], "questions": questions.get(s, [])}
                   for s in LOSSES if losses[s]],
        "wrong": sum(1 for r in traced if r.verdict == "fail"),
        # right answers whose evidence never reached the assistant: a guess, the model's own knowledge, or evidence
        # found some other way the trace cannot see. Worth a look before trusting the accuracy figure
        "right_without_evidence": sorted({qid for st, _, qid in rows
                                          if st.get("correct") and st.get("given") is False}),
    }


def docs_from_manifest(manifest: Any, doc_ids: Iterable[str] | None = None) -> list[DocView]:
    """The documents of an index as the trace reads them (doc and data files; code is never indexed)."""
    out = []
    for doc_id in (doc_ids if doc_ids is not None else manifest.doc_ids()):
        state = manifest.get_doc(doc_id)
        if not state or state[0].source_kind == "code":
            continue
        meta = state[0]
        out.append(DocView(meta.doc_id, meta.source_path, meta.title, tuple(
            ChunkView(c.chunk_id, c.text, c.page_start, c.page_end, c.start_line, c.end_line)
            for c in manifest.chunks(doc_id)), "data" if meta.source_kind == "data" else "doc"))
    return out


def chunks_in_lines(doc: DocView, start: int, end: int) -> list[str]:
    """Chunks whose lines overlap a 1-based inclusive line range (what read_file_range showed). A chunk's own lines
    are 0-based with an exclusive end, so it covers 1-based lines start_line + 1 .. end_line."""
    return [c.chunk_id for c in doc.chunks if c.start_line + 1 <= end and c.end_line >= start]
