import { BookOpen, ChevronRight } from "lucide-react";
import { Children, isValidElement, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import Markdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import { api } from "../api";
import { Card, PageHeader, Skeleton, cx, useToast } from "../ui";

type Heading = { level: 1 | 2 | 3; text: string; id: string; parent: string };

const slug = (s: string) => s.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");

/** The plain text of a rendered heading (it may hold links or code). */
function textOf(node: ReactNode): string {
  return Children.toArray(node).map((c) => (typeof c === "string" || typeof c === "number" ? String(c) : isValidElement(c) ? textOf((c.props as { children?: ReactNode }).children) : "")).join("");
}

/** Headings for the table of contents: "# " parts, "## " sections and their "### " subsections, skipping code blocks.
 *  `parent` is the section a subsection belongs to (the sidebar opens it under that section). */
function headingsOf(md: string): Heading[] {
  const out: Heading[] = [];
  let fenced = false;
  let section = "";
  for (const line of md.split("\n")) {
    if (line.startsWith("```")) { fenced = !fenced; continue; }
    if (fenced) continue;
    const m = /^(#{1,3}) (.+)$/.exec(line);
    if (!m) continue;
    const text = m[2].replace(/[`*]/g, "");
    const level = m[1].length as 1 | 2 | 3;
    const id = slug(text);
    if (level < 3) section = level === 2 ? id : "";
    out.push({ level, text, id, parent: level === 3 ? section : "" });
  }
  return out.slice(1); // the first "# Guide" is the page title
}

// Built once, outside the page: new component types on every render would remount the whole guide while scrolling.
const heading = (Tag: "h1" | "h2" | "h3" | "h4") => ({ children }: { children?: ReactNode }) => <Tag id={slug(textOf(children))} className="scroll-mt-4">{children}</Tag>;
const MD_PARTS: Components = { h1: heading("h1"), h2: heading("h2"), h3: heading("h3"), h4: heading("h4"),
  a: ({ href, children }) => <a href={href} target="_blank" rel="noreferrer noopener">{children}</a> };

export function GuidePage() {
  const toast = useToast();
  const [md, setMd] = useState<string | null>(null);
  const [active, setActive] = useState("");
  const [toggled, setToggled] = useState<Record<string, boolean>>({}); // sections opened or closed by hand
  const scroller = useRef<HTMLDivElement>(null);
  const jumping = useRef(0); // while a jump lands, the scroll position does not move the highlight
  useEffect(() => { api<{ markdown: string }>("/api/guide").then((r) => setMd(r.markdown)).catch((e) => { toast("bad", e.message); setMd(""); }); }, []);
  const toc = useMemo(() => (md ? headingsOf(md) : []), [md]);

  // highlight the section being read
  useEffect(() => {
    const root = scroller.current;
    if (!root || !md) return;
    // the headings are found once, measured at most once a frame, and only until the first one below the line
    const heads = toc.flatMap((h) => { const el = root.querySelector<HTMLElement>(`[id="${h.id}"]`); return el ? [[h.id, el] as const] : []; });
    let frame = 0;
    const measure = () => {
      frame = 0;
      if (Date.now() < jumping.current) return;
      const top = root.getBoundingClientRect().top;
      let current = "";
      for (const [id, el] of heads) {
        if (el.getBoundingClientRect().top - top >= 120) break;  // in reading order: the rest are lower still
        current = id;
      }
      setActive(current);
    };
    const onScroll = () => { if (!frame) frame = requestAnimationFrame(measure); };
    measure();
    root.addEventListener("scroll", onScroll, { passive: true });
    return () => { root.removeEventListener("scroll", onScroll); cancelAnimationFrame(frame); };
  }, [md, toc]);

  // the section being read: subsections show only under it, so the list stays short
  const openSection = useMemo(() => {
    const h = toc.find((x) => x.id === active);
    return h ? (h.level === 3 ? h.parent : h.level === 2 ? h.id : "") : "";
  }, [toc, active]);
  const body = useMemo(() => md ? <Markdown remarkPlugins={[remarkGfm]} components={MD_PARTS}>{md.replace(/^# Guide\n/, "")}</Markdown> : null, [md]);
  const hasSubs = useMemo(() => new Set(toc.filter((h) => h.level === 3).map((h) => h.parent)), [toc]);
  const isOpen = (id: string) => toggled[id] ?? id === openSection;
  // straight to the heading, no scrolling through the sections in between
  const go = (h: Heading) => {
    jumping.current = Date.now() + 400;
    setActive(h.id);
    if (h.level === 2) setToggled((t) => { const n = { ...t }; delete n[h.id]; return n; }); // follow the reader again
    scroller.current?.querySelector<HTMLElement>(`[id="${h.id}"]`)?.scrollIntoView({ behavior: "auto", block: "start" });
  };

  return (
    <div ref={scroller} className="h-full overflow-y-auto">
      <div className="mx-auto max-w-6xl px-4 sm:px-8 py-8 lg:flex lg:gap-10">
        <nav aria-label="Contents" className="hidden lg:block w-60 shrink-0">
          <div className="sticky top-4 max-h-[calc(100vh-3rem)] overflow-y-auto pr-2">
            <div className="text-[11px] uppercase tracking-wider text-muted font-medium mb-2 flex items-center gap-1.5"><BookOpen className="size-3.5" />Contents</div>
            <ul className="space-y-0.5">
              {toc.filter((h) => h.level < 3 || isOpen(h.parent)).map((h) => {
                const subs = h.level === 2 && hasSubs.has(h.id);
                const open = subs && isOpen(h.id);
                return (
                  <li key={h.id} className={cx(h.level === 3 && "ml-[13px] border-l border-line", "flex items-center")}>
                    {h.level === 2 && (subs
                      ? <button type="button" onClick={() => setToggled((t) => ({ ...t, [h.id]: !open }))} aria-label={open ? `Close ${h.text}` : `Open ${h.text}`} aria-expanded={open}
                          className="size-5 shrink-0 grid place-items-center rounded text-muted hover:text-fg hover:bg-surface2 cursor-pointer">
                          <ChevronRight className={cx("size-3.5 transition-transform duration-150", open && "rotate-90")} />
                        </button>
                      : <span className="size-5 shrink-0" />)}
                    <button onClick={() => go(h)} className={cx("flex-1 min-w-0 text-left rounded-md px-2 py-1 cursor-pointer transition-colors",
                      h.level === 1 ? "mt-3 text-[13px] font-semibold text-fg"
                        : h.level === 2 ? cx("text-[13px] hover:text-fg hover:bg-surface2", openSection === h.id ? "text-fg font-medium" : "text-muted")
                        : "ml-1 py-0.5 text-[12.5px] text-muted hover:text-fg hover:bg-surface2",
                      active === h.id && "bg-accentsoft !text-accent")}>{h.text}</button>
                  </li>);
              })}
            </ul>
          </div>
        </nav>
        <div className="min-w-0 flex-1 max-w-3xl">
          <PageHeader title="Guide" subtitle="How to use the app, and how it works inside." />
          {md === null ? <div className="mt-6 space-y-3"><Skeleton className="h-6 w-1/2" /><Skeleton className="h-24" /><Skeleton className="h-24" /></div>
            : md === "" ? null
            : <Card className="mt-6 p-5 sm:p-8"><article className="prose-answer guide">
                {body}
              </article></Card>}
        </div>
      </div>
    </div>
  );
}
