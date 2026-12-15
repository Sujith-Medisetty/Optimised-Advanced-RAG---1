"""Command line entry point: `rag <command>` (scan, index, search, serve, evaluations and maintenance)."""

from __future__ import annotations

import argparse
import json
import secrets
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from rag import credentials
from rag.config import load_settings
from rag.discovery.scanner import Report, build_report, report_to_dict
from rag.eval.results import store_path
from rag.parsing.router import MANAGED


def _gb(n: int) -> str:
    for unit, div in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if n >= div:
            return f"{n / div:,.2f} {unit}"
    return f"{n} B"


def print_report(r: Report) -> None:
    print("=" * 64)
    print("CORPUS DISCOVERY REPORT")
    print("=" * 64)
    print("Roots:", ", ".join(r.roots))
    print(f"Files: {r.total_files:,}   Size on disk: {_gb(r.total_bytes)}")
    print("\nBy kind:")
    for k, v in sorted(r.by_kind.items(), key=lambda kv: -kv[1]["bytes"]):
        print(f"  {k:<14}{v['files']:>9,} files {_gb(v['bytes']):>14}")
    print("\nTop extensions:", ", ".join(f"{e}:{n}" for e, n in list(r.by_ext.items())[:12]))
    print(f"\nExact duplicates: {r.duplicate_files:,} files in {r.duplicate_groups:,} groups "
          f"({_gb(r.duplicate_bytes)} reclaimable compute; every copy keeps its own citation)")
    print(f"PDFs with no text layer (need LlamaParse): {len(r.needs_ocr)}")
    for p in r.needs_ocr[:5]:
        print("  ", p)
    print(f"Unreadable: {len(r.unreadable)}")
    print("\nLargest files:")
    for p, s in r.largest[:5]:
        print(f"  {_gb(s):>10}  {p}")
    print("\nEstimates (rough: tokens/byte heuristics; calibrate in Phase 2):")
    print(f"  Extractable tokens:           {r.est_tokens / 1e6:,.1f}M")
    print(f"  After sharing duplicate work: {r.est_tokens_deduped / 1e6:,.1f}M")
    print(f"  Est. embedding cost:          ${r.est_embed_cost_usd:,.2f}")


def cmd_scan(args: argparse.Namespace) -> int:
    s = load_settings()
    roots = [Path(p).expanduser() for p in args.paths] if args.paths else s.source_paths
    if not roots:
        print("No paths: pass them or set SOURCE_PATHS in .env", file=sys.stderr)
        return 2
    report, _ = build_report(
        roots, price_per_mtok=s.embed_price_per_mtok, ragignore=s.ragignore_path,
        do_hash=not args.no_hash, probe_pdfs=not args.no_pdf_probe,
    )
    print_report(report)
    out_dir = s.data_dir / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"discovery-{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps(report_to_dict(report), indent=2))
    print(f"\nSaved: {out}")
    return 0


def cmd_parse_check(args: argparse.Namespace) -> int:
    """Check each indexed document's parse (PDF, Word, PowerPoint, HTML) against the file's own text. No model, no
    paid call."""
    from rag.eval.parse_check import as_dict, check_document, checkable
    from rag.parsing.cache import ParseCache

    s = load_settings()
    cache = ParseCache(s.data_dir / "parse_cache")
    want = [w.lower() for w in args.names]
    results = []
    for meta in _saved_docs(s):
        name = Path(meta.source_path).name
        if not checkable(meta) or (want and not any(w in name.lower() for w in want)):
            continue
        if meta.owner_id and not args.private:
            continue
        parsed = cache.get(meta.file_hash, meta.parser, meta.parser_version)
        if parsed is None or not Path(meta.source_path).is_file():
            print(f"{name}: skipped (no cached parse or no original file)")
            continue
        doc = check_document(name, Path(meta.source_path), parsed.markdown)
        results.append(as_dict(doc))
        sm = doc.summary()
        weak = "  (the file's own text is out of order or a poor scan reading: the numbers say more about the file)"
        weak = weak if sm["reference_weak"] else ""
        unit = (f"{sm['pages_checked']} of {sm['pages_in_file']} {sm['unit']}s" if sm["unit"] != "document"
                else "whole text")
        print(f"\n{name}: {unit} checked{weak}")
        print(f"  words kept {sm['word_recall']:.1%} · words really on the page {sm['word_precision']:.1%}"
              f" · numbers kept {sm['number_recall']:.1%} of {sm['numbers']} · reading order {sm['order_median']}")
        if sm["no_text_layer"]:
            print(f"  no text of its own (not checkable): {sm['unit']}s {sm['no_text_layer']}")
        for m in sm["possible_misreads"]:
            print(f"  possible misread, {sm['unit']} {m['page']}: file {m['file']} -> parse {m['parse']}")
        for h in sm["headings_not_on_page"]:
            print(f"  heading not in the PDF's text, page {h['page']}: {h['headings'][:3]}")
        for lost in sm["pages_losing_numbers"][:5]:
            print(f"  page {lost['page']}: numbers not in the parse {lost['numbers'][:8]}")
        for low in sm["low_recall_pages"]:
            print(f"  page {low['page']} kept {low['recall']:.0%}; lost {low['lost'][:8]} {low['lost_numbers'][:8]}")
    out_dir = s.data_dir / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"parse-check-{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps(results, indent=1, default=str))
    print(f"\nSaved: {out}")
    return 0


def cmd_route(args: argparse.Namespace) -> int:
    """Dry run: show which parser each file would use. No parsing, no API calls, no cost."""
    from collections import Counter

    from rag.discovery.scanner import walk
    from rag.parsing.factory import build_router

    s = workspace_settings()  # as `rag index` does: the workspace's parser choice, not only the file's
    roots = [Path(p).expanduser() for p in args.paths] if args.paths else s.source_paths
    if not roots:
        print("No paths: pass them or set SOURCE_PATHS in .env", file=sys.stderr)
        return 2
    router = build_router(s)
    for warning in router.config_warnings():
        print(f"WARNING: {warning}")
    counts: Counter[str] = Counter()
    managed_pages = 0
    shown = 0
    for rec in walk(roots, s.ragignore_path):
        if rec.kind != "doc":
            continue  # only documents go to a parser: tables are read directly, the rest is never indexed
        decision = router.decide(Path(rec.path))
        counts[decision.parser if decision.chain else "(none)"] += 1
        if decision.parser in MANAGED:
            from rag.discovery.scanner import probe_pdf

            probe = probe_pdf(Path(rec.path)) if rec.ext == ".pdf" else None
            managed_pages += probe.pages if probe else 0
        if shown < args.limit:
            print(f"{decision.parser:<11}{rec.path}  [{decision.reason}]")
            shown += 1
    print("\nRouting summary:", dict(counts))
    if managed_pages:
        print(f"Pages that would go to managed parsers: {managed_pages:,} (check pricing before running)")
    return 0


def cmd_parse_twice(args: argparse.Namespace) -> int:
    """Read indexed documents again and count the passages that differ from the first reading (plan item 11). Files
    read with a paid reader (LlamaParse) are skipped unless --paid is given, with the owner's permission to use it."""
    import functools

    from rag.eval import permission
    from rag.eval.parse_variance import compare, line
    from rag.ingest.pipeline import chunk_markdown, for_parser, ingest_config
    from rag.interfaces import ParserError
    from rag.parsing.cache import ParseCache
    from rag.parsing.factory import build_router
    from rag.parsing.router import RouteDecision

    s = workspace_settings()
    cache, router, cfg = ParseCache(s.data_dir / "parse_cache"), build_router(s), ingest_config(s)
    creds: dict[str, str] = {}
    if args.paid:
        permission.require(s.data_dir, ("llamaparse",))
        creds = _owner_service_keys(s)
    want = [w.lower() for w in args.names]
    results, skipped = [], 0

    def cut_with(chunker: Any, markdown: str) -> list[Any]:
        return list(chunk_markdown(markdown, chunker))

    for meta in _saved_docs(s):
        if meta.source_kind != "doc":  # tables are not read by a parser
            continue
        name, path = Path(meta.source_path).name, Path(meta.source_path)
        if (want and not any(w in name.lower() for w in want)) or (meta.owner_id and not args.private):
            continue
        first = cache.get(meta.file_hash, meta.parser, meta.parser_version)
        if first is None or not path.is_file():
            print(f"{name}: skipped (no cached reading or no original file)")
            skipped += 1
            continue
        if meta.parser in MANAGED and not args.paid:
            print(f"{name}: skipped (read by {meta.parser}, a paid reader: add --paid after `rag eval-allow "
                  "--llamaparse`)")
            skipped += 1
            continue
        try:
            with credentials.using(creds):  # never cached: the first reading stays the one the index was built from
                second = router.parse(path, RouteDecision(meta.parser, "the reader it was read with",
                                                          (meta.parser,)))
        except ParserError as exc:
            print(f"{name}: could not be read again ({exc})")
            skipped += 1
            continue
        v = compare(name, meta.parser, first.markdown, second.markdown,
                    functools.partial(cut_with, for_parser(cfg, meta.parser)))
        results.append(v)
        print(line(v))
    differ = [v for v in results if not v.text_same]
    print(f"\n{len(results)} read again: {len(results) - len(differ)} the same, {len(differ)} different"
          + (f" ({sum(v.changed for v in differ)} passages changed)" if differ else "")
          + (f"; {skipped} skipped" if skipped else ""))
    if args.json:
        Path(args.json).write_text(json.dumps([v.as_dict() for v in results], indent=1), encoding="utf-8")
    return 1 if differ else 0


def _owner_service_keys(s: Any) -> dict[str, str]:
    """The Voyage / LlamaParse keys the first active admin saved in the app (used only for this command's calls)."""
    from rag.api.db import AppDB
    from rag.api.settings import SettingsService
    from rag.api.vault import load_box

    db = AppDB(s.data_dir / "app.db")
    try:
        owner = db.run_as(None)
        if owner is None:
            raise SystemExit("no active admin account whose saved keys could be used")
        return SettingsService(db, load_box(s.settings_key, s.data_dir), s).service_credentials(owner.id)
    finally:
        db.close()


def cmd_parse(args: argparse.Namespace) -> int:
    """Convert one file to Markdown using the configured router (cached by file hash)."""
    from rag.interfaces import ParserError
    from rag.parsing.cache import ParseCache, parse_with_cache
    from rag.parsing.factory import build_router

    s = workspace_settings()  # as `rag index` does: the workspace's parser choice, not only the file's
    path = Path(args.file).expanduser()
    router = build_router(s)
    decision = router.decide(path)
    print(f"Route: {decision.parser} ({decision.reason}); fallback chain: {list(decision.chain)}")
    cache = ParseCache(s.data_dir / "parse_cache")
    try:
        doc, hit = parse_with_cache(router, cache, path)
    except ParserError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    out_dir = s.data_dir / "parsed"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{path.stem}.{doc.parser}.md"
    out.write_text(doc.markdown, encoding="utf-8")
    print(f"{'Cache hit' if hit else 'Parsed'} with {doc.parser} [{doc.parser_version}]: "
          f"{len(doc.markdown):,} chars, pages={doc.pages}")
    print(f"Saved: {out}")
    return 0


def _markdown_for(path: Path) -> tuple[str, str]:
    """Markdown for any supported file: text formats directly, others via the configured parser."""
    from rag.parsing.cache import ParseCache, parse_with_cache
    from rag.parsing.factory import build_router

    s = workspace_settings()
    doc, _ = parse_with_cache(build_router(s), ParseCache(s.data_dir / "parse_cache"), path)
    return doc.markdown, doc.parser


def cmd_chunks(args: argparse.Namespace) -> int:
    """Show exactly how a document is normalized and chunked (the inspection view)."""
    from rag.ingest.pipeline import chunk_markdown, for_parser, ingest_config
    from rag.interfaces import ParserError

    cfg = ingest_config(workspace_settings())
    try:
        markdown, parser = _markdown_for(Path(args.file).expanduser())
    except ParserError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    chunks = chunk_markdown(markdown, for_parser(cfg, parser))
    print(f"{len(chunks)} chunks  [{cfg.chunker.fingerprint}]")
    for c in chunks[: args.limit]:
        path = " > ".join(c.section_path) or "(preamble)"
        first = c.text.replace("\n", " ")[:70]
        print(f"#{c.ordinal:<4}{c.tokens:>5} tok  {','.join(c.kinds):<16}p{c.page_start or '-'}  "
              f"{c.content_hash[:8]}  {path[:34]:<34} | {first}")
    if len(chunks) > args.limit:
        print(f"... {len(chunks) - args.limit} more (use --limit)")
    sizes = sorted(c.tokens for c in chunks) or [0]
    print(f"tokens: min={sizes[0]} median={sizes[len(sizes) // 2]} max={sizes[-1]} total={sum(sizes):,}")
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    """Show what updating from OLD to NEW would do: kept / added / removed chunks and embeddings needed."""
    from rag.ingest.diff import plan_update
    from rag.ingest.hashing import embedding_key
    from rag.ingest.pipeline import chunk_markdown, diff_policy, for_parser, ingest_config
    from rag.interfaces import ParserError

    s = workspace_settings()
    cfg = ingest_config(s)
    try:
        old_md, old_parser = _markdown_for(Path(args.old).expanduser())
        new_md, new_parser = _markdown_for(Path(args.new).expanduser())
    except ParserError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    old = chunk_markdown(old_md, for_parser(cfg, old_parser))
    new = chunk_markdown(new_md, for_parser(cfg, new_parser))
    from rag.ingest.hashing import identity_hash  # the writer's diff: formatting-only changes keep their chunks

    plan = plan_update([identity_hash(c.text) for c in old], [identity_hash(c.text) for c in new], diff_policy(s))
    old_keys = {embedding_key(c, args.title, "m") for c in old}
    to_embed = {embedding_key(new[j], args.title, "m") for j in plan.add} - old_keys
    print(f"old: {len(old)} chunks | new: {len(new)} chunks | {plan.reason}")
    print(f"kept={len(plan.keep)}  added={len(plan.add)}  removed={len(plan.remove)}  "
          f"embeddings needed={len(to_embed)}  full_reindex={plan.full_reindex}")
    for j in plan.add[: args.limit]:
        print(f"  + #{new[j].ordinal} {new[j].text.replace(chr(10), ' ')[:90]}")
    for i in plan.remove[: args.limit]:
        print(f"  - #{old[i].ordinal} {old[i].text.replace(chr(10), ' ')[:90]}")
    return 0


def _filter_from_args(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    from rag.index.base import SearchFilter

    def tup(v: str | None) -> tuple[str, ...] | None:
        return tuple(x.strip() for x in v.split(",") if x.strip()) if v else None

    flt = SearchFilter(products=tup(args.product), doc_versions=tup(args.doc_version), doc_types=tup(args.doc_type),
                       path_prefix=args.path_prefix,
                       # --groups '' = nobody's groups (anonymous), never "no restriction"
                       acl_groups=(tup(args.groups) or ()) if args.groups is not None else None)
    return None if flt.is_empty() else flt



def _saved_docs(s: Any) -> list[Any]:
    """Every indexed document's saved record, from the store the settings name (SQLite or Postgres)."""
    from rag.app import open_store

    store = open_store(s)
    try:
        return [found[0] for doc_id in store.manifest.doc_ids() if (found := store.manifest.get_doc(doc_id))]
    finally:
        store.close()


def workspace_settings() -> Any:
    """The settings a command uses on the stored index: the .env file plus the workspace settings saved on the Settings
    page, exactly as the server applies them. With the .env alone, a model chosen in the app would look like an
    embedding-model change to the command, which then starts the index over (and drops every stored vector)."""
    s = load_settings()
    if not (s.data_dir / "app.db").exists():
        return s
    from rag.api.db import AppDB
    from rag.api.settings import SettingsService
    from rag.api.vault import load_box

    db = AppDB(s.data_dir / "app.db")
    try:
        return s.model_copy(update=SettingsService(db, load_box(s.settings_key, s.data_dir), s).workspace_overrides())
    finally:
        db.close()

def cmd_index(args: argparse.Namespace) -> int:
    """Index documents: parse (cached) -> normalize -> chunk -> diff -> embed only what changed -> write."""
    from rag.app import build_app, index_paths

    s = workspace_settings()
    roots = [Path(p).expanduser() for p in args.paths] if args.paths else s.source_paths
    if not roots:
        print("No paths: pass them or set SOURCE_PATHS in .env", file=sys.stderr)
        return 2
    app = build_app(s)
    try:
        for w in app.router.config_warnings():
            print(f"WARNING: {w}")
        print(f"embedder={app.embedder.model} ({app.embedder.dimension}d)  index={s.index_backend}  "
              f"reranker={s.reranker}")
        run = index_paths(app, roots, prune=args.prune, workers=args.workers,
                          on_file=(lambda p, _w: print(f"  indexed {p}")) if args.verbose else None)
    finally:
        app.close()
    print(f"documents: {run.seen} seen, {run.indexed} indexed, {run.unchanged} unchanged, "
          f"{len(run.failed)} failed, {run.pruned} pruned, "
          f"{run.meta_updated} metadata-only updates  ({run.seconds:.1f}s)")
    print(f"chunks: kept={run.kept} added={run.added} removed={run.removed}  "
          f"embedded={run.embedded} (cache hits {run.cache_hits})")
    if run.secrets_redacted or run.secrets_skipped:
        print(f"  secrets: {run.secrets_redacted} value(s) redacted, {run.secrets_skipped} file(s) skipped")
    for kind, n in sorted(run.skipped.items()):
        print(f"  skipped {n} x {kind}")
    for warning in run.warnings[:10]:
        print(f"  WARNING: {warning}")
    for path, err in run.failed[:10]:
        print(f"  FAILED {path}: {err}")
    return 1 if run.failed else 0


def cmd_reconcile(args: argparse.Namespace) -> int:
    """Compare the manifest and the search index in both directions and repair any drift."""
    from rag.app import build_app

    # no key is held, as in the web app: rebuilding the index reuses the cached vectors; a vector missing from the
    # cache would need a person's Voyage key and stops with that message instead of paying from the command line
    app = build_app(workspace_settings(), deferred=True)
    try:
        r = app.writer.reconcile()
    finally:
        app.close()
    print(f"documents checked: {r.docs_checked}; stray chunks deleted: {r.strays_deleted}; "
          f"missing chunks restored: {r.missing_restored}; orphan documents removed: {r.orphan_docs_removed}")
    return 0


def cmd_index_check(args: argparse.Namespace) -> int:
    """Embedding cost and time from the uploads, and how much Qdrant's fast approximate search misses compared with an
    exact search, under each person's permission filter (to-do 1b.4). No model, no paid call."""
    from rag.api.db import AppDB
    from rag.app import build_app
    from rag.eval.index_check import ann_recall, embedding_cost
    from rag.index.base import SearchFilter
    from rag.index.qdrant_index import QdrantIndex

    s = workspace_settings()
    db = AppDB(s.data_dir / "app.db")
    try:
        runs, people = db.runs(100_000), [u for u in db.users() if not u.disabled]
    finally:
        db.close()
    cost = embedding_cost(runs, s.voyage_embed_price_per_mtok)
    print(f"Embedding ({cost['files']} uploads that embedded something): {cost['passages']:,} passages, "
          f"{cost['tokens']:,} tokens, {cost['seconds']} s; {cost['reused_from_cache']:,} vectors reused free")
    if cost["passages"]:
        print(f"  {cost['tokens_per_passage']} tokens per passage; {cost['passages_per_second']} passages per second")
    if cost.get("tokens_per_1000_pages"):
        print(f"  {cost['tokens_per_1000_pages']:,} tokens per 1,000 PDF pages ({cost['pages']:,} pages measured)")
    if "usd" in cost:
        print(f"  ${cost['usd']:.4f} in all; ${cost.get('usd_per_1000_pages', 0):.4f} per 1,000 PDF pages")
    else:
        print("  dollars: set the Voyage embedding price in Settings (no price is guessed)")
    app = build_app(s, deferred=True)  # no key: nothing is embedded
    try:
        index = app.index
        if not isinstance(index, QdrantIndex):
            print("Approximate search: only the Qdrant index is approximate")
            return 0
        queries = index.sample_vectors(args.sample, seed=args.seed)
        views: list[tuple[str, SearchFilter | None]] = [("the whole index (no filter)", None)]
        views += [(f"{'admin' if u.is_admin else 'member'} {i}'s view",
                   SearchFilter(acl_groups=("admin",) if u.is_admin else (), viewer=u.id))
                  for i, u in enumerate(people, 1)]
        def report(idx: QdrantIndex, title: str) -> None:
            print(title)
            for label, flt in views:
                r = ann_recall(idx, queries, flt, k=args.k, label=label)
                print(f"  {label}: {r.recall * 100:.2f}% of the exact results found (worst query "
                      f"{r.worst * 100:.0f}%, {r.perfect} of {r.queries} identical); {r.ms_fast} ms fast vs "
                      f"{r.ms_exact} ms exact")

        n = f"top {args.k}, {len(queries)} stored passages as stand-in questions"
        report(index, f"Approximate search as Qdrant runs it today ({n}):")
        if args.graph:
            copy = index.graph_copy(f"index_check_{secrets.token_hex(4)}")
            try:
                report(copy, "With the shortcut always on (a temporary copy, as a much bigger library would be):")
            finally:
                copy.drop()
    finally:
        app.close()
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    """Run a search and show every result with its citation (and, with --debug, why it ranked)."""
    from rag.app import build_app

    s = workspace_settings()
    app = build_app(s)
    try:
        resp = app.searcher.search(args.query, _filter_from_args(args), top_k=args.top_k,
                                   rerank=not args.no_rerank)
    finally:
        app.close()
    if args.json:
        import dataclasses
        print(json.dumps(dataclasses.asdict(resp), indent=2, default=str))
        return 0
    if resp.abstained:
        print(f"NO ANSWER: {resp.reason}")
        return 0
    for i, r in enumerate(resp.results, 1):
        c = r.citation
        where = f"{c.source_path}  [{c.section or '-'}]  lines {(c.start_line or 0) + 1}-{c.end_line}"
        print(f"\n#{i}  score={r.score:.3f}  {c.doc_title}  v={c.doc_version or '-'}\n    {where}")
        for line in r.text.strip().splitlines()[: args.lines]:
            print(f"    | {line[:140]}")
        for other in r.also_found_in:
            print(f"    (same text also in {other.source_path})")
        if args.debug:
            print(f"    signals: {r.signals}")
    if args.debug:
        print(f"\ndebug: dense={len(resp.debug['dense'])} sparse={len(resp.debug['sparse'])} "
              f"fused={len(resp.debug['fused'])}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    """Measure retrieval quality against a golden question set. With --docs, builds a throwaway in-memory
    index from that folder (nothing is written to disk); otherwise evaluates the persistent index."""
    from rag.app import build_app, index_paths
    from rag.eval.golden import evaluate, format_report, load_golden

    s = workspace_settings()
    app = build_app(s, ephemeral=bool(args.docs))
    try:
        if args.docs:
            run = index_paths(app, [Path(args.docs).expanduser()])
            print(f"indexed {run.indexed} docs, {run.added} chunks "
                  f"(embedder={app.embedder.model}, reranker={s.reranker}, "
                  f"min_rerank_score={s.search_min_rerank_score})")
        questions = load_golden(args.golden)
        report = evaluate(lambda q, f: app.searcher.search(q, f), questions, tuple(args.k))
    finally:
        app.close()
    print(format_report(report, show_misses=args.misses, k=max(args.k)))
    if args.json:
        Path(args.json).write_text(json.dumps(report.summary(), indent=2))
    return 0


def cmd_eval_allow(args: argparse.Namespace) -> int:
    """The owner's time-limited yes to spending the saved model and Voyage keys on evaluation runs."""
    from rag.eval import permission

    s = load_settings()
    if args.revoke:
        print("permission removed" if permission.revoke(s.data_dir) else "there was no permission")
        return 0
    if args.status:
        print(permission.describe(permission.read(s.data_dir)))
        return 0
    scope = (*permission.SCOPES, "llamaparse") if args.llamaparse else permission.SCOPES
    perm = permission.grant(s.data_dir, args.hours, scope=scope, granted_by="owner")
    print(f"granted: {permission.describe(perm)}. It expires by itself; renew it when asked.")
    return 0


def cmd_agent_eval(args: argparse.Namespace) -> int:
    """Run the whole assistant over a question set and store accuracy, time and cost per question."""
    from rag.eval import permission
    from rag.eval.agent_eval import estimate, missing_files, open_live, run_eval
    from rag.eval.agent_metrics import is_table_question
    from rag.eval.questions import load_questions, load_requires, pick, spread
    from rag.eval.report import format_summary
    from rag.eval.results import ResultStore, summarize

    s = load_settings()
    if args.voyage_rerank_price is not None or args.voyage_embed_price is not None:
        s = s.model_copy(update={k: v for k, v in (("voyage_rerank_price_per_mtok", args.voyage_rerank_price),
                                                   ("voyage_embed_price_per_mtok", args.voyage_embed_price))
                                 if v is not None})
    set_name, questions = load_questions(args.questions)
    chosen = pick(questions, split=args.split, groups=set(args.group) if args.group else None, limit=args.limit)
    if args.spread:
        chosen = spread(chosen, args.spread)
    if not chosen:
        print("no questions match", file=sys.stderr)
        return 2
    absent = missing_files(s.data_dir, load_requires(args.questions))
    if absent:
        print(f"not started: upload these files first (they must show as ready): {', '.join(absent)}", file=sys.stderr)
        return 4
    store = ResultStore(store_path(s.data_dir))
    try:
        past = [r for r in store.runs() if r["status"] == "done"]
        avg = None
        if past:
            sm = summarize(store.answers(past[0]["id"]))
            avg = sm["input_tokens_mean"] + sm["output_tokens_mean"] or None
        est = estimate(len(chosen), args.repeats, avg)
        print(f"{len(chosen)} questions x {args.repeats} = {est['answers']} answers, about {est['tokens']:,} tokens "
              f"({'a rough assumption: no earlier run to measure' if est['assumed'] else 'from the last run'}), plus "
              f"Voyage searches and reranking (about 40 passages per search).")
        try:
            print(permission.describe(permission.require(s.data_dir)))
        except permission.EvalPermissionError as exc:
            print(f"not started: {exc}", file=sys.stderr)
            return 3
        if not args.yes and input("Start? [y/N] ").strip().lower() != "y":
            print("not started")
            return 0
        overrides = None
        if args.prompt:
            from rag.eval import setups

            overrides = setups.validate({"prompt_version": args.prompt})
        live = open_live(s, args.user, args.price_in, args.price_out, overrides=overrides)
        try:
            def progress(done: int, total: int, rec: Any) -> None:
                print(f"  {done}/{total} {rec.qid}: {rec.verdict}  {rec.seconds:.1f}s", flush=True)

            run_id = run_eval(chosen, live.answer, store, label=args.label, set_name=set_name,
                              fingerprint=live.fingerprint, repeats=args.repeats, max_tokens=args.max_tokens,
                              guard=lambda: permission.require(s.data_dir), progress=progress,
                              rerank_candidates=live.rerank_candidates, workers=args.workers, locate=live.locate)
        finally:
            live.close()
        run = store.run(run_id)
        if run is not None:
            requires = load_requires(args.questions)
            print(format_summary(run, store.answers(run_id),
                                 tables={q.id for q in chosen if is_table_question(q, requires)}))
            print(f"every answer is graded by the judge model: rag eval-judge {run_id}")
        return 0
    finally:
        store.close()


def cmd_eval_report(args: argparse.Namespace) -> int:
    """List stored evaluation runs, show one, or compare two (before, after)."""
    from rag.eval import qsets
    from rag.eval.report import format_compare, format_summary
    from rag.eval.results import AdminStore, apply_judgments, compare

    store = AdminStore(store_path(load_settings().data_dir))  # the Evals page's sets say which questions are tables

    def scored(run_id: str) -> tuple[list[Any], str | None]:
        """The run's answers, with judge-type answers scored by the judge when one has scored the run."""
        records = store.answers(run_id)
        if args.no_judge:
            return records, None
        jid = args.judge or next(iter(store.judge_ids(run_id)), None)
        return (apply_judgments(records, store.judgments(run_id, jid), jid), jid) if jid else (records, None)

    try:
        if args.compare:
            a, b = (store.run(r) for r in args.compare)
            if a is None or b is None:
                print("unknown run id", file=sys.stderr)
                return 2
            (ra, ja), (rb, jb) = scored(a["id"]), scored(b["id"])
            print(format_compare(a, b, compare(ra, rb), judge_a=ja, judge_b=jb))
        elif args.run:
            run = store.run(args.run)
            if run is None:
                print("unknown run id", file=sys.stderr)
                return 2
            records, jid = scored(run["id"])
            print(format_summary(run, records, args.failures, judge=judge_line(store, jid),
                                 tables=qsets.table_question_ids(store, run["set"])))
        else:
            for r in store.runs():
                print(f"{r['id']}  {r['label']:<24} {r['status']:<8} {r['set']}  model {r['fingerprint'].get('model')}")
        return 0
    finally:
        store.close()


def judge_line(store: Any, judge_id: str | None) -> str:
    """One line for reports: who judged."""
    return f"judge: {judge_id}" if judge_id else ""


def cmd_eval_judge(args: argparse.Namespace) -> int:
    """Grade a stored run's answers with the judge model, every answer waiting for it (needs the key permission)."""
    from rag.eval import permission, qsets
    from rag.eval.judge import PROMPT_VERSION, RUBRIC_VERSION, judge_run, judgment_json, to_judge
    from rag.eval.live_judge import open_judge
    from rag.eval.questions import load_questions
    from rag.eval.results import AdminStore

    s = load_settings()
    store = AdminStore(store_path(s.data_dir))
    try:
        run = store.run(args.run)
        if run is None:
            print("unknown run id", file=sys.stderr)
            return 2
        if args.questions:
            questions = {q.id: q for q in load_questions(Path(args.questions))[1]}
        else:
            questions = qsets.questions_by_id(store, run["set"])  # built-in files or a set made in the Evals page
        if not questions:
            print(f"no questions for set {run['set']!r}: pass --questions", file=sys.stderr)
            return 2
        records = store.answers(run["id"])
        todo = to_judge(records, questions)
        if not todo:
            print("this run has no answers waiting for the judge")
            return 0
        from rag.eval.judge import CONFIRM_FAILS, EXPECTED_FAIL_SHARE

        calls = len(todo) * (args.repeats + CONFIRM_FAILS * EXPECTED_FAIL_SHARE)
        print(f"{len(todo)} answers to judge, {args.repeats} time(s) each, and every fail {CONFIRM_FAILS} more times: "
              f"about {int(calls * 2500):,} tokens of the chat model (no Voyage).")
        try:
            print(permission.describe(permission.require(s.data_dir, ("model",))))
        except permission.EvalPermissionError as exc:
            print(f"not started: {exc}", file=sys.stderr)
            return 3
        if not args.yes and input("Start? [y/N] ").strip().lower() != "y":
            print("not started")
            return 0
        judge = open_judge(s, args.user, args.judge_model)
        print(f"judge: {judge.name} ("
              + ("the separate judge saved in Settings" if judge.from_settings else "your answering model's key")
              + ")" + (": the same model that writes the answers, so it may favour its own style; a different judge "
                       "is better (Settings, Judge model)" if judge.same_as_answerer else ""))
        try:
            results = judge_run(todo, questions, judge.ask, repeats=args.repeats, workers=args.workers,
                                guard=lambda: permission.require(s.data_dir, ("model",)),
                                progress=lambda n, total: print(f"  {n}/{total}", flush=True))
        finally:
            judge.close()
        jid = f"{judge.judge_id_name}|{RUBRIC_VERSION}|{PROMPT_VERSION}"  # model@effort: another effort, another judge
        if judge.tokens:
            store.add_spend("judge", run["id"], judge.tokens, None, dict(judge.used))
        before = store.judgments(run["id"], jid)
        for (qid, repeat), j in results.items():
            if j.verdict == "error" and before.get((qid, repeat), {}).get("verdict") in ("pass", "fail"):
                continue  # judging again with the same judge: a call that failed now keeps the earlier verdict
            store.add_judgment(run["id"], qid, repeat, jid, judgment_json(j))
        counts: dict[str, int] = {}
        for j in results.values():
            counts[j.verdict] = counts.get(j.verdict, 0) + 1
        print(f"judge {jid}: {counts} ({len(todo) - len(results)} not judged; an answer the judge could not grade "
              "stays ungraded, never right or wrong)")
        return 0
    finally:
        store.close()



def cmd_status(args: argparse.Namespace) -> int:
    from rag.app import build_app
    from rag.index.text import tokenize
    from rag.ingest.hashing import embedding_text

    s = workspace_settings()
    app = build_app(s, deferred=True)  # counts only: no service key is needed
    try:
        ids = app.manifest.doc_ids()
        lengths: list[int] = []
        for d in ids:
            state = app.manifest.get_doc(d)
            title = state[0].title if state else ""
            lengths += [len(tokenize(embedding_text(c, title))) for c in app.manifest.chunks(d)]
        chunks = len(lengths)
        print(f"documents={len(ids)} chunks(manifest)={chunks} points(index)={app.index.count()}")
        if chunks:
            print(f"average keyword tokens per chunk={sum(lengths) / chunks:.0f} (SPARSE_AVG_LEN={s.sparse_avg_len:g})")
        dirty = [d for d in ids if app.manifest.is_dirty(d)]
        if dirty:
            print(f"WARNING: {len(dirty)} document(s) have an interrupted update; the next index run repairs them")
        if chunks != app.index.count():
            print("WARNING: manifest and index disagree on chunk count; run `rag index` to repair")
    finally:
        app.close()
    return 0


def cmd_rebuild_keywords(args: argparse.Namespace) -> int:
    """Rewrite the keyword (sparse) vectors of every indexed document with the current tokenizer. Uses the stored
    chunks and the cached vectors only: no parsing, no embedding, no API key."""
    from rag.app import build_app

    app = build_app(workspace_settings(), deferred=True)  # deferred: holds no key, so nothing can call a paid service
    rewritten = unchanged = 0
    skipped: list[str] = []
    try:
        for doc_id in app.manifest.doc_ids():
            n = app.writer.rebuild_keywords(doc_id)
            if n is None:
                state = app.manifest.get_doc(doc_id)
                skipped.append(state[0].source_path if state else doc_id)
            elif n:
                rewritten += 1
            else:
                unchanged += 1
    finally:
        app.close()
    print(f"documents: {rewritten} rewritten, {unchanged} unchanged (plain ASCII text), {len(skipped)} skipped")
    for path in skipped[:20]:
        print(f"  skipped {path}: a vector is not cached or an update was interrupted; read the file again instead")
    return 0


def cmd_gc(args: argparse.Namespace) -> int:
    """Delete cached vectors that no indexed chunk uses any more."""
    from rag.app import build_app

    app = build_app(workspace_settings(), deferred=True)  # it embeds nothing, so it needs no key
    try:
        print(f"removed {app.writer.collect_garbage()} unused cached vector(s)")
    finally:
        app.close()
    return 0


def cmd_watch(args: argparse.Namespace) -> int:
    """Keep the index fresh: re-check the folders every N seconds and update only what changed."""
    import signal

    from rag.app import build_app, watch

    s = workspace_settings()
    roots = [Path(p).expanduser() for p in args.paths] if args.paths else s.source_paths
    if not roots:
        print("No paths: pass them or set SOURCE_PATHS in .env", file=sys.stderr)
        return 2
    app = build_app(s)
    stopping = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stopping.update(flag=True))
    signal.signal(signal.SIGTERM, lambda *_: stopping.update(flag=True))

    def report(run) -> None:  # type: ignore[no-untyped-def]
        for warning in run.warnings[:5]:
            print(f"   WARNING: {warning}", flush=True)
        if run.indexed or run.pruned or run.failed:
            print(f"[{time.strftime('%H:%M:%S')}] indexed={run.indexed} pruned={run.pruned} "
                  f"embedded={run.embedded} failed={len(run.failed)}", flush=True)
            for path, err in run.failed[:5]:
                print(f"   FAILED {path}: {err}", flush=True)

    print(f"watching {len(roots)} folder(s) every {args.interval or s.watch_interval_seconds:g}s (Ctrl-C to stop)")
    try:
        watch(app, roots, args.interval or s.watch_interval_seconds, lambda: stopping["flag"] or args.once, report,
              prune=not args.keep_deleted)
    finally:
        app.close()
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    """Serve the knowledge base to an agent over MCP (stdio)."""
    from rag.app import build_app
    from rag.mcp_server import build_server, groups_from_setting

    s = workspace_settings()
    app = build_app(s)
    try:
        build_server(app, groups_from_setting(s.tool_acl_groups), viewer=s.tool_user,
                     trusted=s.tool_trusted).run("stdio")
    finally:
        app.close()
    return 0


def cmd_tool(args: argparse.Namespace) -> int:
    """Call one agent tool by name (what an agent would see). Example: rag tool search_docs '{"query": "refund"}'"""
    from rag.app import build_app
    from rag.mcp_server import groups_from_setting, uploads_root
    from rag.tools import Tools, as_shown

    s = workspace_settings()
    try:
        app = build_app(s)
    except ValueError as exc:  # the workspace searches with Voyage and the command line has no VOYAGE_API_KEY
        print(f"cannot start: {exc}", file=sys.stderr)
        return 2
    try:
        tools = Tools(app, groups_from_setting(s.tool_acl_groups), viewer=s.tool_user, trusted=s.tool_trusted)
        fn = getattr(tools, args.name, None)
        if not callable(fn) or args.name.startswith("_"):
            print(f"unknown tool {args.name!r}", file=sys.stderr)
            return 2
        try:
            given = json.loads(args.args)
            result = as_shown(fn, uploads_root(app), s.mask_personal_ids)(**given)
        except (ValueError, TypeError) as exc:  # not JSON, not an object, or an argument the tool does not take
            print(f"bad arguments for {args.name}: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2, default=str))
    finally:
        app.close()
    return 0


def cmd_backup(args: argparse.Namespace) -> int:
    from rag.backup import backup, verify

    try:
        if args.verify:
            problems = verify(Path(args.dest))
            print("\n".join(problems) if problems else "the backup is intact: every file matches its checksum")
            return 1 if problems else 0
        info = backup(load_settings(), Path(args.dest))
    except (FileExistsError, ValueError, OSError) as exc:  # an existing folder, no backup there, a full disk
        print(f"not done: {exc}", file=sys.stderr)
        return 1
    print(f"backed up {len(info['files'])} files ({info['bytes'] / 1e6:.1f} MB): {', '.join(info['items'])}")
    print("  it holds your saved keys and people's files: keep it as private as the data folder")
    for n in info["notes"]:
        print(f"  note: {n}")
    return 0


def cmd_restore(args: argparse.Namespace) -> int:
    from rag.backup import restore

    try:
        info = restore(load_settings(), Path(args.src), force=args.force)
    except (FileExistsError, ValueError, OSError) as exc:  # state already here, a damaged or missing backup
        hint = "" if args.force else " (to replace what is here, add --force)"
        print(f"not restored: {exc}{hint}", file=sys.stderr)
        return 1
    print(f"restored the backup from {info['created']}: {', '.join(info.get('items') or info['files'])}")
    if info.get("replaced"):
        print(f"  the state it replaced was moved to {info['replaced']} (delete it once all is well)")
    print("  next: run `rag reconcile` to rebuild the search index from the restored records (no embedding cost)")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    """Run the web app (API + UI)."""
    import uvicorn

    from rag.api.server import create_app

    s = load_settings()
    uvicorn.run(create_app(s), host=args.host, port=args.port, log_level="info")
    return 0


def cmd_user_add(args: argparse.Namespace) -> int:
    """Create an account (the first admin has to come from here)."""
    import getpass

    from rag.api import auth
    from rag.api.db import AppDB

    s = load_settings()
    password = getpass.getpass("Password (min 8 characters): ")
    if auth.check_new_password(password) or password != getpass.getpass("Repeat: "):
        print("Passwords differ, or are too short or too long.")
        return 2
    db = AppDB(s.data_dir / "app.db")
    if db.user_by_email(args.email):
        print("That email already has an account.")
        return 2
    db.add_user(args.email, args.name or args.email.split("@")[0], auth.hash_password(password), args.role)
    print(f"created {args.role} {args.email}")
    return 0


def cmd_user_passwd(args: argparse.Namespace) -> int:
    """Set someone's password from the server's command line: the way back in when the only admin is locked out."""
    import getpass

    from rag.api import auth
    from rag.api.db import AppDB

    s = load_settings()
    db = AppDB(s.data_dir / "app.db")
    found = db.user_by_email(args.email)
    if not found:
        print("No account with that email.")
        return 2
    password = getpass.getpass("New password (min 8 characters): ")
    if auth.check_new_password(password) or password != getpass.getpass("Repeat: "):
        print("Passwords differ, or are too short or too long.")
        return 2
    db.set_password(found[0].id, auth.hash_password(password), must_change=args.must_change)
    print(f"password set for {args.email}; every device they were signed in on is signed out")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag")
    sub = parser.add_subparsers(dest="cmd", required=True)
    serve = sub.add_parser("serve", help="run the web app (API + UI)")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(func=cmd_serve)
    user_add = sub.add_parser("user-add", help="create an account")
    user_add.add_argument("email")
    user_add.add_argument("--name", default="")
    user_add.add_argument("--role", choices=["admin", "user"], default="user")
    user_add.set_defaults(func=cmd_user_add)
    user_passwd = sub.add_parser("user-passwd", help="set an account's password (signs them out everywhere)")
    user_passwd.add_argument("email")
    user_passwd.add_argument("--must-change", action="store_true", help="make them choose their own at next sign-in")
    user_passwd.set_defaults(func=cmd_user_passwd)
    scan = sub.add_parser("scan", help="Phase 0: discover and size the corpus (no API calls)")
    scan.add_argument("paths", nargs="*", help="override SOURCE_PATHS")
    scan.add_argument("--no-hash", action="store_true", help="skip duplicate hashing")
    scan.add_argument("--no-pdf-probe", action="store_true", help="skip scanned-PDF detection")
    scan.set_defaults(func=cmd_scan)
    route = sub.add_parser("route", help="dry run: which parser would handle each file (no cost)")
    route.add_argument("paths", nargs="*", help="override SOURCE_PATHS")
    route.add_argument("--limit", type=int, default=40, help="max files to list")
    route.set_defaults(func=cmd_route)
    parse = sub.add_parser("parse", help="convert one file to Markdown with the configured router")
    parse.add_argument("file")
    parse.set_defaults(func=cmd_parse)
    pc = sub.add_parser("parse-check", help="check indexed documents' parses against their own text (no API calls)")
    pc.add_argument("names", nargs="*", help="only files whose name contains one of these")
    pc.add_argument("--private", action="store_true", help="also personal files (shared files only by default)")
    pc.set_defaults(func=cmd_parse_check)
    pt = sub.add_parser("parse-twice", help="read indexed documents again and count the passages that differ")
    pt.add_argument("names", nargs="*", help="only files whose name contains one of these")
    pt.add_argument("--private", action="store_true", help="also personal files (shared files only by default)")
    pt.add_argument("--paid", action="store_true", help="also files read by a paid reader (LlamaParse: paid per page)")
    pt.add_argument("--json", help="also write the results to this file")
    pt.set_defaults(func=cmd_parse_twice)
    chunks = sub.add_parser("chunks", help="show how a file is normalized and chunked")
    chunks.add_argument("file")
    chunks.add_argument("--limit", type=int, default=30)
    chunks.set_defaults(func=cmd_chunks)
    diff = sub.add_parser("diff", help="show what updating OLD -> NEW would change (no API calls)")
    diff.add_argument("old")
    diff.add_argument("new")
    diff.add_argument("--title", default="", help="document title used in the embedding context")
    diff.add_argument("--limit", type=int, default=8)
    diff.set_defaults(func=cmd_diff)
    index = sub.add_parser("index", help="index documents (only changed text is embedded)")
    index.add_argument("paths", nargs="*", help="override SOURCE_PATHS")
    index.add_argument("--prune", action=argparse.BooleanOptionalAction, default=True,
                       help="remove documents that no longer exist on disk (default: on; --no-prune keeps them)")
    index.add_argument("-v", "--verbose", action="store_true")
    index.add_argument("--workers", type=int, default=None, help="parallel preparation workers (default INDEX_WORKERS)")
    index.set_defaults(func=cmd_index)
    reconcile = sub.add_parser("reconcile", help="repair drift between the manifest and the search index")
    reconcile.set_defaults(func=cmd_reconcile)
    ic = sub.add_parser("index-check", help="embedding cost and time, and approximate-search recall (no API calls)")
    ic.add_argument("--sample", type=int, default=300, help="stored passages used as stand-in questions")
    ic.add_argument("--k", type=int, default=10, help="how many results to compare")
    ic.add_argument("--seed", type=int, default=0)
    ic.add_argument("--graph", action="store_true",
                    help="also measure on a temporary copy that always uses the approximate graph (then deleted)")
    ic.set_defaults(func=cmd_index_check)
    search = sub.add_parser("search", help="search the index")
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=None)
    search.add_argument("--no-rerank", action="store_true")
    search.add_argument("--product")
    search.add_argument("--doc-version")
    search.add_argument("--doc-type")
    search.add_argument("--path-prefix")
    search.add_argument("--groups", help="caller's access groups, comma separated ('' = anonymous)")
    search.add_argument("--lines", type=int, default=4, help="lines of text to show per result")
    search.add_argument("--debug", action="store_true")
    search.add_argument("--json", action="store_true")
    search.set_defaults(func=cmd_search)
    ev = sub.add_parser("eval", help="measure retrieval quality on a golden question set")
    ev.add_argument("golden")
    ev.add_argument("--docs", help="build a throwaway index from this folder and evaluate against it")
    ev.add_argument("-k", type=int, nargs="+", default=[1, 3, 5, 8])
    ev.add_argument("--misses", type=int, default=8)
    ev.add_argument("--json", help="write the summary to this file")
    ev.set_defaults(func=cmd_eval)
    ea = sub.add_parser("eval-allow", help="give or take back the time-limited yes to spend the saved keys")
    ea.add_argument("--hours", type=float, default=6.0)
    ea.add_argument("--revoke", action="store_true")
    ea.add_argument("--llamaparse", action="store_true", help="also the LlamaParse key (rag parse-twice --paid)")
    ea.add_argument("--status", action="store_true")
    ea.set_defaults(func=cmd_eval_allow)
    ae = sub.add_parser("agent-eval", help="run the whole assistant over a question set (spends the saved keys)")
    ae.add_argument("questions", help="a question set (JSON)")
    ae.add_argument("--label", default="run", help="a short name for this run, for example baseline")
    ae.add_argument("--repeats", type=int, default=1)
    ae.add_argument("--split", choices=["dev", "test"], help="only the tuning questions or only the held-back ones")
    ae.add_argument("--group", action="append", help="only this question group (repeatable)")
    ae.add_argument("--limit", type=int, help="only the first N questions")
    ej = sub.add_parser("eval-judge", help="grade a stored run's answers with the judge model (every waiting answer)")
    ej.add_argument("run")
    ej.add_argument("--questions", help="the question file (default: found from the run's set name)")
    ej.add_argument("--judge-model", help="a different model name from the same provider (a different judge is better)")
    ej.add_argument("--repeats", type=int, default=1, help="judge each answer this many times; the majority counts")
    ej.add_argument("--workers", type=int, default=4)
    ej.add_argument("--user")
    ej.add_argument("--yes", action="store_true")
    ej.set_defaults(func=cmd_eval_judge)
    ae.add_argument("--voyage-rerank-price", type=float, help="USD per million Voyage rerank tokens")
    ae.add_argument("--voyage-embed-price", type=float, help="USD per million Voyage embedding tokens")
    ae.add_argument("--price-in", type=float, help="USD per million INPUT tokens of the chat model (shows cost in $)")
    ae.add_argument("--price-out", type=float, help="USD per million OUTPUT tokens of the chat model")
    ae.add_argument("--workers", type=int, default=1,
                    help="answers asked at the same time (accuracy and tokens are unaffected; seconds are only "
                         "comparable between runs with the same number)")
    ae.add_argument("--spread", type=int, help="N questions taken in turn from every group (a small, even sample)")
    ae.add_argument("--max-tokens", type=int, help="stop when this many model tokens were used")
    ae.add_argument("--user", help="run as this account (default: the first admin)")
    ae.add_argument("--prompt", help="the assistant's instructions version for this run only, for example v17")
    ae.add_argument("--yes", action="store_true", help="do not ask before starting")
    ae.set_defaults(func=cmd_agent_eval)
    er = sub.add_parser("eval-report", help="list, show or compare stored evaluation runs")
    er.add_argument("run", nargs="?")
    er.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"))
    er.add_argument("--failures", type=int, default=10)
    er.add_argument("--judge", help="use this judge's verdicts (default: the most recent judge of the run)")
    er.add_argument("--no-judge", action="store_true", help="leave explanation answers unscored")
    er.set_defaults(func=cmd_eval_report)
    status = sub.add_parser("status", help="show what is indexed")
    status.set_defaults(func=cmd_status)
    rk = sub.add_parser("rebuild-keywords", help="rewrite keyword vectors with the current tokenizer (no API calls)")
    rk.set_defaults(func=cmd_rebuild_keywords)
    gc = sub.add_parser("gc", help="delete cached vectors no chunk uses (do not run while indexing)")
    gc.set_defaults(func=cmd_gc)
    watch = sub.add_parser("watch", help="keep the index fresh by re-checking folders periodically")
    watch.add_argument("paths", nargs="*")
    watch.add_argument("--interval", type=float, default=0.0, help="seconds between passes")
    watch.add_argument("--once", action="store_true", help="do a single pass and exit")
    watch.add_argument("--keep-deleted", action="store_true", help="keep documents deleted from disk")
    watch.set_defaults(func=cmd_watch)
    mcp = sub.add_parser("mcp", help="serve the knowledge base to an agent over MCP (stdio)")
    mcp.set_defaults(func=cmd_mcp)
    tool = sub.add_parser("tool", help="call one agent tool by name with JSON arguments")
    tool.add_argument("name")
    tool.add_argument("args", nargs="?", default="{}")
    tool.set_defaults(func=cmd_tool)
    bk = sub.add_parser("backup", help="back up everything the app keeps (databases, files, keys) into a new folder")
    bk.add_argument("dest")
    bk.add_argument("--verify", action="store_true", help="check an existing backup against its checksums")
    bk.set_defaults(func=cmd_backup)
    rs = sub.add_parser("restore", help="restore a backup (stop the app first; then run `rag reconcile`)")
    rs.add_argument("src")
    rs.add_argument("--force", action="store_true")
    rs.set_defaults(func=cmd_restore)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
