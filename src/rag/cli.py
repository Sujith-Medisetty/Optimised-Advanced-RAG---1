"""Command line entry point: `rag scan` (Phase 0 discovery)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from rag.config import load_settings
from rag.discovery.scanner import Report, build_report, report_to_dict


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
    print(f"\nGit repos detected: {len(r.repos)}")
    for repo in r.repos[:10]:
        print("  ", repo)
    print(f"\nExact duplicates: {r.duplicate_files:,} files in {r.duplicate_groups:,} groups "
          f"({_gb(r.duplicate_bytes)} reclaimable compute; every copy keeps its own citation)")
    print(f"PDFs needing OCR (no text layer, skipped for now): {len(r.needs_ocr)}")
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


def cmd_route(args: argparse.Namespace) -> int:
    """Dry run: show which parser each file would use. No parsing, no API calls, no cost."""
    from collections import Counter

    from rag.discovery.scanner import walk
    from rag.parsing.factory import build_router

    s = load_settings()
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
        if rec.kind not in ("doc", "data"):
            continue  # code goes to the code track; excluded files are metadata-only
        decision = router.decide(Path(rec.path))
        counts[decision.parser if decision.chain else "(none)"] += 1
        if decision.parser in ("azure", "llamaparse"):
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


def cmd_parse(args: argparse.Namespace) -> int:
    """Convert one file to Markdown using the configured router (cached by file hash)."""
    from rag.interfaces import ParserError
    from rag.parsing.cache import ParseCache, parse_with_cache
    from rag.parsing.factory import build_router

    s = load_settings()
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

    s = load_settings()
    doc, _ = parse_with_cache(build_router(s), ParseCache(s.data_dir / "parse_cache"), path)
    return doc.markdown, doc.parser


def cmd_chunks(args: argparse.Namespace) -> int:
    """Show exactly how a document is normalized and chunked (the inspection view)."""
    from rag.ingest.pipeline import chunk_markdown, for_parser, ingest_config

    s = load_settings()
    cfg = ingest_config(s)
    markdown, parser = _markdown_for(Path(args.file).expanduser())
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

    s = load_settings()
    cfg = ingest_config(s)
    old_md, old_parser = _markdown_for(Path(args.old).expanduser())
    new_md, new_parser = _markdown_for(Path(args.new).expanduser())
    old = chunk_markdown(old_md, for_parser(cfg, old_parser))
    new = chunk_markdown(new_md, for_parser(cfg, new_parser))
    plan = plan_update([c.content_hash for c in old], [c.content_hash for c in new], diff_policy(s))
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
                       path_prefix=args.path_prefix, acl_groups=tup(args.groups) if args.groups is not None else None)
    return None if flt.is_empty() else flt


def cmd_index(args: argparse.Namespace) -> int:
    """Index documents: parse (cached) -> normalize -> chunk -> diff -> embed only what changed -> write."""
    from rag.app import build_app, index_paths

    s = load_settings()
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

    app = build_app(load_settings())
    try:
        r = app.writer.reconcile()
    finally:
        app.close()
    print(f"documents checked: {r.docs_checked}; stray chunks deleted: {r.strays_deleted}; "
          f"missing chunks restored: {r.missing_restored}; orphan documents removed: {r.orphan_docs_removed}")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    """Run a search and show every result with its citation (and, with --debug, why it ranked)."""
    from rag.app import build_app

    s = load_settings()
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

    s = load_settings()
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


def cmd_status(args: argparse.Namespace) -> int:
    from rag.app import build_app
    from rag.index.text import tokenize
    from rag.ingest.hashing import embedding_text

    s = load_settings()
    app = build_app(s)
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


def cmd_gc(args: argparse.Namespace) -> int:
    """Delete cached vectors that no indexed chunk uses any more."""
    from rag.app import build_app

    app = build_app(load_settings())
    try:
        print(f"removed {app.writer.collect_garbage()} unused cached vector(s)")
    finally:
        app.close()
    return 0


def cmd_watch(args: argparse.Namespace) -> int:
    """Keep the index fresh: re-check the folders every N seconds and update only what changed."""
    import signal

    from rag.app import build_app, watch

    s = load_settings()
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

    s = load_settings()
    app = build_app(s)
    try:
        build_server(app, groups_from_setting(s.tool_acl_groups), viewer=s.tool_user,
                     trusted=s.tool_trusted).run("stdio")
    finally:
        app.close()
    return 0


def cmd_tool(args: argparse.Namespace) -> int:
    """Call one agent tool by name (what an agent would see). Example: rag tool grep_code '{"pattern": "refund"}'"""
    from rag.app import build_app
    from rag.mcp_server import groups_from_setting
    from rag.tools import Tools

    s = load_settings()
    app = build_app(s)
    try:
        tools = Tools(app, groups_from_setting(s.tool_acl_groups), viewer=s.tool_user, trusted=s.tool_trusted)
        fn = getattr(tools, args.name, None)
        if fn is None or args.name.startswith("_"):
            print(f"unknown tool {args.name!r}", file=sys.stderr)
            return 2
        print(json.dumps(fn(**json.loads(args.args)), indent=2, default=str))
    finally:
        app.close()
    return 0


def cmd_backup(args: argparse.Namespace) -> int:
    from rag.backup import backup

    info = backup(load_settings(), Path(args.dest))
    print(f"backed up: {', '.join(info['files']) or 'nothing'}")
    for n in info["notes"]:
        print(f"  note: {n}")
    return 0


def cmd_restore(args: argparse.Namespace) -> int:
    from rag.backup import restore

    info = restore(load_settings(), Path(args.src), force=args.force)
    print(f"restored backup from {info['created']}: {', '.join(info['files'])}")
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
    if len(password) < auth.MIN_PASSWORD or password != getpass.getpass("Repeat: "):
        print("Passwords differ or are too short.")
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
    status = sub.add_parser("status", help="show what is indexed")
    status.set_defaults(func=cmd_status)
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
    bk = sub.add_parser("backup", help="back up the local index state into a new folder")
    bk.add_argument("dest")
    bk.set_defaults(func=cmd_backup)
    rs = sub.add_parser("restore", help="restore a backup")
    rs.add_argument("src")
    rs.add_argument("--force", action="store_true")
    rs.set_defaults(func=cmd_restore)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
