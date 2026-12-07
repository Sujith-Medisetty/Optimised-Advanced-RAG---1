import { BookOpen } from "lucide-react";
import { Children, isValidElement, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { api } from "../api";
import { Card, PageHeader, Skeleton, cx, useToast } from "../ui";

type Heading = { level: 1 | 2; text: string; id: string };

const slug = (s: string) => s.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");

/** The plain text of a rendered heading (it may hold links or code). */
function textOf(node: ReactNode): string {
  return Children.toArray(node).map((c) => (typeof c === "string" || typeof c === "number" ? String(c) : isValidElement(c) ? textOf((c.props as { children?: ReactNode }).children) : "")).join("");
}

/** Headings for the table of contents: "# " parts and "## " sections, skipping code blocks. */
function headingsOf(md: string): Heading[] {
  const out: Heading[] = [];
  let fenced = false;
  for (const line of md.split("\n")) {
    if (line.startsWith("```")) { fenced = !fenced; continue; }
    if (fenced) continue;
    const m = /^(#{1,2}) (.+)$/.exec(line);
    if (m) out.push({ level: m[1].length as 1 | 2, text: m[2].replace(/[`*]/g, ""), id: slug(m[2].replace(/[`*]/g, "")) });
  }
  return out.slice(1); // the first "# Guide" is the page title
}

export function GuidePage() {
  const toast = useToast();
  const [md, setMd] = useState<string | null>(null);
  const [active, setActive] = useState("");
  const scroller = useRef<HTMLDivElement>(null);
  useEffect(() => { api<{ markdown: string }>("/api/guide").then((r) => setMd(r.markdown)).catch((e) => { toast("bad", e.message); setMd(""); }); }, []); // eslint-disable-line react-hooks/exhaustive-deps
  const toc = useMemo(() => (md ? headingsOf(md) : []), [md]);

  // highlight the section being read
  useEffect(() => {
    const root = scroller.current;
    if (!root || !md) return;
    const onScroll = () => {
      let current = "";
      for (const h of toc) {
        const el = root.querySelector<HTMLElement>(`[id="${h.id}"]`);
        if (el && el.getBoundingClientRect().top - root.getBoundingClientRect().top < 120) current = h.id;
      }
      setActive(current);
    };
    onScroll();
    root.addEventListener("scroll", onScroll, { passive: true });
    return () => root.removeEventListener("scroll", onScroll);
  }, [md, toc]);

  const jump = (id: string) => scroller.current?.querySelector<HTMLElement>(`[id="${id}"]`)?.scrollIntoView({ behavior: "smooth", block: "start" });
  const heading = (Tag: "h1" | "h2" | "h3") => ({ children }: { children?: ReactNode }) => <Tag id={slug(textOf(children))} className="scroll-mt-4">{children}</Tag>;

  return (
    <div ref={scroller} className="h-full overflow-y-auto">
      <div className="mx-auto max-w-6xl px-4 sm:px-8 py-8 lg:flex lg:gap-10">
        <nav aria-label="Contents" className="hidden lg:block w-60 shrink-0">
          <div className="sticky top-4 max-h-[calc(100vh-3rem)] overflow-y-auto pr-2">
            <div className="text-[11px] uppercase tracking-wider text-muted font-medium mb-2 flex items-center gap-1.5"><BookOpen className="size-3.5" />Contents</div>
            <ul className="space-y-0.5">
              {toc.map((h) => (
                <li key={h.id}>
                  <button onClick={() => jump(h.id)} className={cx("w-full text-left rounded-md px-2 py-1 cursor-pointer transition-colors", h.level === 1 ? "mt-3 text-[12.5px] font-semibold text-fg" : "text-[12.5px] text-muted hover:text-fg hover:bg-surface2", active === h.id && "bg-accentsoft !text-accent")}>{h.text}</button>
                </li>
              ))}
            </ul>
          </div>
        </nav>
        <div className="min-w-0 flex-1 max-w-3xl">
          <PageHeader title="Guide" subtitle="How to use the app, and how it works inside. Part 1 is for everyone; Part 2 is for people who build or run it." />
          {md === null ? <div className="mt-6 space-y-3"><Skeleton className="h-6 w-1/2" /><Skeleton className="h-24" /><Skeleton className="h-24" /></div>
            : md === "" ? null
            : <Card className="mt-6 p-5 sm:p-8"><article className="prose-answer guide">
                <Markdown remarkPlugins={[remarkGfm]} components={{ h1: heading("h1"), h2: heading("h2"), h3: heading("h3"), a: ({ href, children }) => <a href={href} target="_blank" rel="noreferrer noopener">{children}</a> }}>{md.replace(/^# Guide\n/, "")}</Markdown>
              </article></Card>}
        </div>
      </div>
    </div>
  );
}
