import { AlertCircle, CheckCircle2, Info, Loader2, X } from "lucide-react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import { Component, createContext, useCallback, useContext, useEffect, useId, useRef, useState, type ButtonHTMLAttributes, type ReactNode } from "react";
import { errText } from "./api";

export const cx = (...c: (string | false | null | undefined)[]) => c.filter(Boolean).join(" ");
export const spring = { type: "spring", stiffness: 420, damping: 36, mass: 0.8 } as const;
export const ease = { duration: 0.2, ease: [0.22, 1, 0.36, 1] } as const;

export function fmtBytes(n: number) {
  if (n < 1024) return `${n} B`;
  if (n < 1024 ** 2) return `${(n / 1024).toFixed(0)} KB`;
  if (n < 1024 ** 3) return `${(n / 1024 ** 2).toFixed(1)} MB`;
  return `${(n / 1024 ** 3).toFixed(1)} GB`;
}
/** The one look of a text box or dropdown; focus is shown by the border colour (styles.css). Add size or margin. */
export const fieldCls = "block w-full rounded-lg border border-line bg-surface px-3 text-sm";
export const inputCls = `${fieldCls} h-9`;  // the usual height on settings and evals forms

/** A form's error, in the red box every form uses (nothing when there is none). */
export function FormError({ text }: { text: string | null | undefined }) {
  return text ? <p role="alert" className="text-sm text-bad bg-badsoft rounded-lg px-3 py-2">{text}</p> : null;
}
export const fmtNum = (n: number) => n.toLocaleString("en-US");
/** " (replaces: …)" when a saved memory note took the place of an older one that said the opposite. */
export const replacing = (old?: string[]) => (old?.length ? ` (replaces: ${old.join("; ")})` : "");
/** Compact token count: 950, 1.2k, 31k, 2.4M. */
export const fmtTok = (n: number) => (n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e4 ? `${Math.round(n / 1e3)}k` : n >= 1e3 ? `${(n / 1e3).toFixed(1)}k` : String(Math.round(n)));
/** Tokens told apart everywhere, never added together: what went in, what was re-read from cache, what came out. */
export const tokenLine = (t: { input: number; cached?: number; written?: number; output: number }) => `${fmtTok(t.input)} in · ${t.written ? `${fmtTok(t.written)} written to cache · ` : ""}${t.cached ? `${fmtTok(t.cached)} cached · ` : ""}${fmtTok(t.output)} out`;
export function fmtAgo(ts: number) {
  const s = Math.max(0, Date.now() / 1000 - ts);
  if (s < 10) return "just now";
  if (s < 60) return `${Math.floor(s)}s ago`;
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return new Date(ts * 1000).toLocaleDateString(undefined, { month: "short", day: "numeric" });
}
export function fmtMs(ms: number | null | undefined) {
  if (ms == null) return "–";
  if (ms < 1) return "<1 ms";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  if (ms < 60000) return `${(ms / 1000).toFixed(ms < 10000 ? 2 : 1)} s`;
  return `${Math.floor(ms / 60000)}m ${Math.round((ms % 60000) / 1000)}s`;
}
export const fmtCost = (c: number | null | undefined) => (c == null ? null : c < 0.01 ? `$${c.toFixed(4)}` : `$${c.toFixed(2)}`);

type BtnProps = Omit<ButtonHTMLAttributes<HTMLButtonElement>, "onDrag" | "onDragStart" | "onDragEnd" | "onAnimationStart"> & { variant?: "primary" | "ghost" | "outline" | "danger"; size?: "sm" | "md" | "icon" };
export function Button({ variant = "outline", size = "md", className, ...p }: BtnProps) {
  const base = "inline-flex items-center justify-center gap-2 rounded-lg font-medium transition-colors duration-150 disabled:opacity-45 cursor-pointer disabled:cursor-not-allowed select-none whitespace-nowrap";
  const sizes = { sm: "h-8 px-3 text-[13px]", md: "h-9 px-3.5 text-sm", icon: "size-8 text-sm" }[size];
  const v = {
    // hover only when enabled: a disabled button still gets the pointer, so its tooltip can say why it is off
    primary: "bg-accent text-accentfg enabled:hover:brightness-110 shadow-sm",
    outline: "border border-line bg-surface enabled:hover:bg-surface2 enabled:hover:border-linestrong",
    ghost: "text-muted enabled:hover:bg-surface2 enabled:hover:text-fg",
    danger: "border border-line bg-surface text-bad enabled:hover:bg-badsoft",
  }[variant];
  return <motion.button whileTap={p.disabled ? undefined : { scale: 0.97 }} transition={{ duration: 0.1 }} className={cx(base, sizes, v, className)} {...p} />;
}

/** Catches an error while drawing one page, so the rest of the app (menu, other pages) keeps working. Keyed by the
 * page: moving to another page, or "Try again", draws it afresh. */
export class PageGuard extends Component<{ children: ReactNode }, { failed: string | null }> {
  state = { failed: null as string | null };
  static getDerivedStateFromError(err: unknown) { return { failed: errText(err, String(err)) }; }
  componentDidCatch(err: unknown) { console.error("this page could not be shown", err); }
  render() {
    if (this.state.failed === null) return this.props.children;
    return (
      <div className="h-full grid place-items-center p-6">
        <div className="max-w-md text-center space-y-3">
          <AlertCircle className="size-6 text-bad mx-auto" />
          <p className="text-sm">This page could not be shown. The rest of the app still works.</p>
          <p className="text-xs text-muted break-words">{this.state.failed}</p>
          <Button size="sm" onClick={() => this.setState({ failed: null })}>Try again</Button>
        </div>
      </div>
    );
  }
}

export function Spinner({ className }: { className?: string }) {
  return <Loader2 className={cx("spin size-4", className)} aria-label="Loading" />;
}
export const Skeleton = ({ className }: { className?: string }) => <div className={cx("skeleton", className)} aria-hidden />;

export function Badge({ tone = "neutral", children, className }: { tone?: "neutral" | "ok" | "warn" | "bad" | "accent"; children: ReactNode; className?: string }) {
  const t = { neutral: "bg-surface2 text-muted", ok: "bg-oksoft text-ok", warn: "bg-warnsoft text-warn", bad: "bg-badsoft text-bad", accent: "bg-accentsoft text-accent" }[tone];
  return <span className={cx("inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[11px] font-medium whitespace-nowrap leading-4", t, className)}>{children}</span>;
}

export function Card({ className, children }: { className?: string; children: ReactNode }) {
  return <div className={cx("rounded-2xl border border-line bg-surface", className)} style={{ boxShadow: "var(--shadow-sm)" }}>{children}</div>;
}

export function PageHeader({ title, subtitle, actions }: { title: string; subtitle?: string; actions?: ReactNode }) {
  return (
    <div className="flex flex-wrap items-end justify-between gap-4 mb-6">
      <div className="min-w-0"><h1 className="text-[1.65rem] font-semibold tracking-tight leading-tight">{title}</h1>{subtitle && <p className="text-sm text-muted mt-1.5 max-w-2xl">{subtitle}</p>}</div>
      {actions && <div className="flex items-center gap-2">{actions}</div>}
    </div>
  );
}

export function Empty({ icon, title, hint, action }: { icon: ReactNode; title: string; hint?: string; action?: ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center text-center gap-2 py-14 px-6">
      <div className="size-11 rounded-2xl bg-surface2 text-muted grid place-items-center">{icon}</div>
      <h3 className="font-semibold text-[15px]">{title}</h3>
      {hint && <p className="text-sm text-muted max-w-sm">{hint}</p>}
      {action && <div className="mt-2">{action}</div>}
    </div>
  );
}

/** A tab strip whose highlight slides to the chosen item. */
export function Segmented<T extends string>({ value, onChange, items, label }: { value: T; onChange: (v: T) => void; items: { id: T; label: ReactNode; count?: number }[]; label: string }) {
  const id = useId();
  return (
    <div role="tablist" aria-label={label} className="relative inline-flex rounded-xl bg-surface2 p-1 gap-0.5">
      {items.map((it) => (
        <button key={it.id} role="tab" aria-selected={value === it.id} onClick={() => onChange(it.id)}
          className={cx("relative h-7 px-3 rounded-lg text-[13px] font-medium inline-flex items-center gap-1.5 cursor-pointer transition-colors", value === it.id ? "text-fg" : "text-muted hover:text-fg")}>
          {value === it.id && <motion.span layoutId={`seg-${id}`} className="absolute inset-0 rounded-lg bg-surface" style={{ boxShadow: "var(--shadow-sm)" }} transition={spring} />}
          <span className="relative inline-flex items-center gap-1.5">{it.label}{it.count !== undefined && <span className="text-[11px] text-muted tabular">{it.count}</span>}</span>
        </button>
      ))}
    </div>
  );
}

type Toast = { id: number; tone: "ok" | "bad" | "info"; text: string };
type Say = (tone: Toast["tone"], text: string) => void;
const ToastCtx = createContext<Say>(() => {});
export const useToast = () => useContext(ToastCtx);

/** A change a page makes: when it works, say `ok` (if given) and run `after` (usually: reload the list); when it
 * fails, say why. True when it worked. */
export async function runChange(toast: Say, fn: () => Promise<unknown>, ok: string | undefined, after: () => unknown,
                                failed = "That did not work"): Promise<boolean> {
  try { await fn(); if (ok) toast("ok", ok); await after(); return true; }
  catch (e) { toast("bad", errText(e, failed)); return false; }
}
export function ToastProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<Toast[]>([]);
  const next = useRef(1);
  const push = useCallback((tone: Toast["tone"], text: string) => {
    const id = next.current++;
    setItems((x) => [...x, { id, tone, text }]);
    setTimeout(() => setItems((x) => x.filter((t) => t.id !== id)), tone === "bad" ? 7000 : 3500);
  }, []);
  return (
    <ToastCtx.Provider value={push}>
      {children}
      <div className="fixed bottom-4 right-4 z-[60] flex flex-col gap-2 w-[min(92vw,380px)]" role="status" aria-live="polite">
        <AnimatePresence initial={false}>
          {items.map((t) => (
            <motion.div key={t.id} layout initial={{ opacity: 0, y: 16, scale: 0.97 }} animate={{ opacity: 1, y: 0, scale: 1 }} exit={{ opacity: 0, x: 40, scale: 0.97 }} transition={spring}
              className="flex items-start gap-2.5 rounded-xl border border-line bg-surface px-3.5 py-3 text-sm" style={{ boxShadow: "var(--shadow)" }}>
              {t.tone === "ok" ? <CheckCircle2 className="size-4 mt-0.5 text-ok shrink-0" /> : t.tone === "bad" ? <AlertCircle className="size-4 mt-0.5 text-bad shrink-0" /> : <Info className="size-4 mt-0.5 text-accent shrink-0" />}
              <span className="flex-1">{t.text}</span>
              <button className="text-muted hover:text-fg cursor-pointer" onClick={() => setItems((x) => x.filter((i) => i.id !== t.id))} aria-label="Dismiss"><X className="size-4" /></button>
            </motion.div>
          ))}
        </AnimatePresence>
      </div>
    </ToastCtx.Provider>
  );
}

export function usePoll(fn: () => void, ms: number, active: boolean) {
  const ref = useRef(fn);
  ref.current = fn;
  useEffect(() => {
    if (!active) return;
    // nothing is asked while the tab is hidden; it catches up at once when the tab is shown again
    const tick = () => { if (!document.hidden) ref.current(); };
    const t = setInterval(tick, ms);
    document.addEventListener("visibilitychange", tick);
    return () => { clearInterval(t); document.removeEventListener("visibilitychange", tick); };
  }, [ms, active]);
}

export function Dialog({ open, onClose, title, children, wide }: { open: boolean; onClose: () => void; title: string; children: ReactNode; wide?: boolean }) {
  useEffect(() => {
    if (!open) return;
    const k = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [open, onClose]);
  return (
    <AnimatePresence>
      {open && (
        <motion.div className="fixed inset-0 z-50 grid place-items-center p-4 bg-black/45 backdrop-blur-[2px]" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.15 }} onMouseDown={onClose} role="presentation">
          <motion.div role="dialog" aria-modal="true" aria-label={title} initial={{ opacity: 0, scale: 0.96, y: 8 }} animate={{ opacity: 1, scale: 1, y: 0 }} exit={{ opacity: 0, scale: 0.97, y: 4 }} transition={spring}
            className={cx("w-full rounded-2xl border border-line bg-surface p-5 max-h-[90vh] overflow-y-auto", wide ? "max-w-xl" : "max-w-md")} style={{ boxShadow: "var(--shadow-lg)" }} onMouseDown={(e) => e.stopPropagation()}>
            <div className="flex items-center justify-between mb-4"><h2 className="font-semibold text-[15px]">{title}</h2><button onClick={onClose} className="text-muted hover:text-fg cursor-pointer" aria-label="Close"><X className="size-4" /></button></div>
            {children}
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}

/** An instant tooltip for the whole app. Any element with a `title` (or `data-tip`) shows its text the moment the
 * pointer is over it or it has keyboard focus, with no browser delay. The `title` is moved to `data-tip` so the browser's
 * own slow tooltip never appears; an icon-only element keeps its accessible name through `aria-label`. */
export function TooltipLayer() {
  const [tip, setTip] = useState<{ text: string; x: number; y: number; below: boolean; cx: number } | null>(null);
  useEffect(() => {
    let current: HTMLElement | null = null;
    const hide = () => { current = null; setTip(null); };
    const show = (target: EventTarget | null) => {
      const el = (target as HTMLElement | null)?.closest?.("[title],[data-tip],button[aria-label],a[aria-label]") as HTMLElement | null;
      if (!el || el === current) return;
      const title = el.getAttribute("title");
      if (title) {
        el.setAttribute("data-tip", title);
        el.removeAttribute("title");
        if (!el.hasAttribute("aria-label") && !el.textContent?.trim()) el.setAttribute("aria-label", title);
      }
      // an icon-only button or link with no title of its own: its accessible name is its tooltip
      const iconOnly = !el.getAttribute("data-tip") && !el.textContent?.trim();
      const text = el.getAttribute("data-tip") ?? (iconOnly ? el.getAttribute("aria-label") : null);
      if (!text) return;
      const r = el.getBoundingClientRect();
      const below = r.top < 56;
      current = el;
      const cx = r.left + r.width / 2;  // where the notch points: the middle of the element, even if the tooltip is pushed off-centre
      setTip({ text, x: Math.min(Math.max(cx, 150), window.innerWidth - 150), y: below ? r.bottom + 9 : r.top - 9, below, cx });
    };
    const over = (e: Event) => show(e.target);
    const out = (e: Event) => { if (current && !current.contains((e as PointerEvent).relatedTarget as Node | null)) hide(); };
    const key = (e: KeyboardEvent) => { if (e.key === "Escape") hide(); };
    document.addEventListener("pointerover", over);
    document.addEventListener("pointerout", out);
    document.addEventListener("focusin", over);
    document.addEventListener("focusout", hide);
    document.addEventListener("pointerdown", hide);
    document.addEventListener("keydown", key);
    window.addEventListener("scroll", hide, true);
    return () => {
      document.removeEventListener("pointerover", over); document.removeEventListener("pointerout", out);
      document.removeEventListener("focusin", over); document.removeEventListener("focusout", hide);
      document.removeEventListener("pointerdown", hide); document.removeEventListener("keydown", key);
      window.removeEventListener("scroll", hide, true);
    };
  }, []);
  const still = useReducedMotion();
  // One tooltip element, so moving from one icon to the next makes it glide there instead of blinking out and in. It
  // grows in from its anchor like a Material tooltip (a quick fade and scale) and fades out faster than it came in.
  return (
    <AnimatePresence>
      {tip && (
        <motion.div
          key="tooltip" role="tooltip"
          style={{ position: "fixed", zIndex: 100000, transformOrigin: tip.below ? "50% 0%" : "50% 100%" }}
          initial={{ left: tip.x, top: tip.y, x: "-50%", y: tip.below ? "0%" : "-100%", opacity: 0, scale: still ? 1 : 0.88 }}
          animate={{ left: tip.x, top: tip.y, x: "-50%", y: tip.below ? "0%" : "-100%", opacity: 1, scale: 1 }}
          exit={{ opacity: 0, scale: still ? 1 : 0.94, transition: { duration: still ? 0 : 0.09, ease: "easeIn" } }}
          transition={still ? { duration: 0 } : {
            left: { type: "spring", stiffness: 520, damping: 38, mass: 0.7 }, top: { type: "spring", stiffness: 520, damping: 38, mass: 0.7 },
            opacity: { duration: 0.12, ease: "easeOut" }, scale: { type: "spring", stiffness: 600, damping: 30 },
          }}
          className="pointer-events-none max-w-[280px] rounded-md bg-fg text-bg px-2.5 py-1.5 text-xs font-medium leading-snug shadow-[0_6px_18px_-4px_rgba(0,0,0,0.35)]"
        >
          {tip.text}
          {/* the notch: a small diamond on the edge facing the element, kept inside the rounded ends */}
          <span aria-hidden className="absolute block size-2 bg-fg rounded-[1px]"
            style={{ left: `clamp(12px, calc(50% + ${tip.cx - tip.x}px), calc(100% - 12px))`, [tip.below ? "top" : "bottom"]: -3, transform: "translateX(-50%) rotate(45deg)", transition: "left 160ms ease-out" }} />
        </motion.div>
      )}
    </AnimatePresence>
  );
}
