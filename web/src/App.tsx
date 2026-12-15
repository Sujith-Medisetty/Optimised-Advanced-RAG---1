import { BookMarked, BookOpen, FlaskConical, FolderOpen, LogOut, Menu, MessageSquare, Moon, Pencil, Plus, Sparkles, Settings, Sun, Trash2, Users, Workflow, X } from "lucide-react";
import { AnimatePresence, MotionConfig, motion } from "motion/react";
import { Suspense, lazy, useCallback, useEffect, useState, type ReactNode } from "react";
import { ApiError, api, setUnauthorizedHandler } from "./api";
import { Chat } from "./components/Chat";
import { Login } from "./components/Login";
import { ForcedPassword, ProfilePage } from "./components/ProfilePage";
import type { Conversation, Me, Overview } from "./types";
import { Button, Dialog, PageGuard, Spinner, cx, ease, spring, useToast } from "./ui";

// Pages other than the chat are separate bundles, so the first screen arrives sooner. Once it is up, every page's code
// is fetched in the background (preloadPages), so opening a page never waits for its code.
const PAGES = {
  people: () => import("./components/PeoplePage"), evals: () => import("./components/EvalsPage"),
  memory: () => import("./components/MemoryPage"), settings: () => import("./components/SettingsPage"),
  pipeline: () => import("./components/PipelinePage"), sources: () => import("./components/SourcesPage"),
  guide: () => import("./components/GuidePage"),
};
const preloadPages = () => { for (const load of Object.values(PAGES)) void load(); };
const PeoplePage = lazy(() => PAGES.people().then((m) => ({ default: m.PeoplePage })));
const EvalsPage = lazy(() => PAGES.evals().then((m) => ({ default: m.EvalsPage })));
const MemoryPage = lazy(() => PAGES.memory().then((m) => ({ default: m.MemoryPage })));
const SettingsPage = lazy(() => PAGES.settings().then((m) => ({ default: m.SettingsPage })));
const PipelinePage = lazy(() => PAGES.pipeline().then((m) => ({ default: m.PipelinePage })));
const SourcesPage = lazy(() => PAGES.sources().then((m) => ({ default: m.SourcesPage })));
const GuidePage = lazy(() => PAGES.guide().then((m) => ({ default: m.GuidePage })));

type View = "chat" | "sources" | "pipeline" | "memory" | "evals" | "people" | "settings" | "profile" | "guide";
const VIEWS: View[] = ["chat", "sources", "pipeline", "memory", "evals", "people", "settings", "profile", "guide"];
const parse = (): { view: View; arg: string | null } => {
  const [, v, arg] = location.hash.split("/");
  return { view: (VIEWS.includes(v as View) ? v : "chat") as View, arg: arg || null };
};

function useTheme() {
  const [dark, setDark] = useState(() => document.documentElement.classList.contains("dark"));
  const toggle = () => {
    const next = !dark;
    document.documentElement.classList.toggle("dark", next);
    try { localStorage.setItem("theme", next ? "dark" : "light"); } catch { /* private mode */ }
    setDark(next);
  };
  return { dark, toggle };
}

export default function App() {
  const toast = useToast();
  const theme = useTheme();
  const [me, setMe] = useState<Me | null | undefined>(undefined);
  const [overview, setOverview] = useState<Overview | null>(null);
  const [route, setRoute] = useState(parse);
  const [convs, setConvs] = useState<Conversation[]>([]);
  const [menu, setMenu] = useState(false);
  const [clearing, setClearing] = useState(false);

  const loadMe = useCallback(() => api<Me>("/api/me").then(setMe).catch((e) => { if (e instanceof ApiError && e.status === 401) setMe(null); else toast("bad", e.message); }), [toast]);
  useEffect(() => {
    setUnauthorizedHandler(() => setMe(null));
    void loadMe();
    const h = () => { setRoute(parse()); setMenu(false); };
    window.addEventListener("hashchange", h);
    return () => window.removeEventListener("hashchange", h);
  }, [loadMe]);
  useEffect(() => { document.body.style.overflow = menu ? "hidden" : ""; const k = (e: KeyboardEvent) => e.key === "Escape" && setMenu(false); window.addEventListener("keydown", k); return () => window.removeEventListener("keydown", k); }, [menu]);

  const loadConvs = useCallback(() => api<{ conversations: Conversation[] }>("/api/conversations").then((r) => setConvs(r.conversations)).catch(() => {}), []);
  const loadOverview = useCallback(() => api<Overview>("/api/overview").then(setOverview).catch(() => {}), []);
  useEffect(() => { if (me) { void loadConvs(); void loadOverview(); } }, [me, loadConvs, loadOverview]);
  useEffect(() => { if (!me) return; const t = setTimeout(preloadPages, 800); return () => clearTimeout(t); }, [me]);
  useEffect(() => { if (me && (route.view === "chat" || route.view === "sources")) void loadOverview(); }, [route.view]); // eslint-disable-line react-hooks/exhaustive-deps

  const go = (view: View, arg?: string | null) => { location.hash = arg ? `#/${view}/${arg}` : `#/${view}`; };
  async function logout() { await api("/api/auth/logout", { method: "POST" }).catch(() => {}); setMe(null); setConvs([]); setOverview(null); location.hash = ""; }
  const [naming, setNaming] = useState<string[]>([]);  // chats whose name is being written right now
  const startNaming = useCallback((id: string) => {
    setNaming((cur) => (cur.includes(id) ? cur : [...cur, id]));
    window.setTimeout(() => setNaming((cur) => cur.filter((x) => x !== id)), 20000);  // never stay "naming…" for ever
  }, []);
  const gotTitle = useCallback((id: string, title: string | null) => {
    setNaming((cur) => cur.filter((x) => x !== id));
    if (title) setConvs((all) => all.map((x) => (x.id === id ? { ...x, title } : x)));
    void loadConvs();
  }, [loadConvs]);
  const [renaming, setRenaming] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  async function saveName(c: Conversation) {
    const title = draft.trim();
    setRenaming(null);
    if (!title || title === c.title) return;
    setConvs((all) => all.map((x) => (x.id === c.id ? { ...x, title } : x)));
    await api(`/api/conversations/${c.id}`, { method: "PATCH", json: { title } }).catch((e) => toast("bad", e.message));
    void loadConvs();
  }
  async function removeConv(c: Conversation) {
    try { await api(`/api/conversations/${c.id}`, { method: "DELETE" }); }
    catch (e) { toast("bad", `The chat was not deleted: ${e instanceof Error ? e.message : "try again"}`); return; }
    if (route.view === "chat" && route.arg === c.id) go("chat");
    void loadConvs();
  }

  async function clearAll() {
    setClearing(false);
    try { await api("/api/conversations", { method: "DELETE" }); } catch (e) { toast("bad", (e as Error).message); return; }
    setConvs([]);
    go("chat");
    toast("ok", "All chats cleared");
  }

  if (me === undefined) return <div className="h-full grid place-items-center"><Spinner className="size-6 text-muted" /></div>;
  if (me === null) return <Login onLogin={() => void loadMe()} />;

  if (me.user.must_change) return <ForcedPassword me={me} onDone={() => void loadMe()} onSignOut={() => void logout()} />;

  const isAdmin = me.user.role === "admin";
  const nav: { id: View; label: string; icon: ReactNode; badge?: number }[] = [
    { id: "chat", label: "Chat", icon: <MessageSquare className="size-4" /> },
    { id: "sources", label: "Sources", icon: <FolderOpen className="size-4" />, badge: overview?.problems || undefined },
    { id: "pipeline", label: "Pipeline", icon: <Workflow className="size-4" /> },
    { id: "memory", label: "Memory", icon: <BookMarked className="size-4" /> },
    ...(isAdmin ? [{ id: "evals" as const, label: "Evals", icon: <FlaskConical className="size-4" /> }] : []),
    ...(isAdmin ? [{ id: "people" as const, label: "People", icon: <Users className="size-4" />, badge: me.pending_requests || undefined }] : []),
    { id: "settings", label: "Settings", icon: <Settings className="size-4" /> },
    { id: "guide", label: "Guide", icon: <BookOpen className="size-4" /> },
  ];

  const sidebar = (
    <div className="h-full flex flex-col bg-surface border-r border-line">
      <div className="h-14 px-4 flex items-center justify-between shrink-0">
        <div className="flex items-center gap-2.5 font-semibold tracking-tight"><span className="size-7 rounded-lg bg-accent text-accentfg grid place-items-center"><BookMarked className="size-4" /></span>Knowledge</div>
        <button onClick={() => setMenu(false)} className="md:hidden size-8 grid place-items-center rounded-lg text-muted hover:bg-surface2 cursor-pointer" aria-label="Close menu"><X className="size-4" /></button>
      </div>
      <div className="px-3"><motion.button whileTap={{ scale: 0.98 }} onClick={() => go("chat")} className="w-full h-9 rounded-lg border border-line hover:border-linestrong hover:bg-surface2 text-sm font-medium inline-flex items-center justify-center gap-2 cursor-pointer transition-colors"><Plus className="size-4" /> New chat</motion.button></div>
      <nav className="px-3 mt-3 space-y-0.5" aria-label="Main">
        {nav.map((n) => {
          const active = route.view === n.id;
          return (
            <button key={n.id} onClick={() => go(n.id)} aria-current={active ? "page" : undefined} className={cx("relative w-full h-9 px-2.5 rounded-lg text-sm inline-flex items-center gap-2.5 cursor-pointer transition-colors duration-150", active ? "text-accent font-medium" : "text-muted hover:text-fg hover:bg-surface2")}>
              {active && <motion.span layoutId="nav-pill" className="absolute inset-0 rounded-lg bg-accentsoft" transition={spring} />}
              <span className="relative">{n.icon}</span><span className="relative">{n.label}</span>
              {n.badge ? <span className="relative ml-auto text-[11px] font-semibold bg-warnsoft text-warn rounded-full px-1.5 py-px tabular">{n.badge}</span> : null}
            </button>
          );
        })}
      </nav>
      <div className="px-4 mt-5 mb-1.5 flex items-center justify-between"><span className="text-[11px] uppercase tracking-wider text-muted font-medium">Recent chats</span>{convs.length > 0 && <button onClick={() => setClearing(true)} className="text-[11px] text-muted hover:text-bad cursor-pointer transition-colors">Clear all</button>}</div>
      <div className="flex-1 overflow-y-auto px-3 pb-3 space-y-0.5">
        {convs.length === 0 && <p className="text-xs text-muted px-2.5 py-2">Your conversations appear here.</p>}
        <AnimatePresence initial={false}>
          {convs.map((c) => (
            <motion.div key={c.id} layout="position" initial={{ opacity: 0, x: -8 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0, height: 0 }} transition={ease} className={cx("group flex items-center rounded-lg transition-colors", route.view === "chat" && route.arg === c.id ? "bg-surface2" : "hover:bg-surface2/70")}>
              {renaming === c.id
                ? <input autoFocus maxLength={80} value={draft} aria-label="Chat name" onChange={(e) => setDraft(e.target.value)} onBlur={() => void saveName(c)} onKeyDown={(e) => { if (e.key === "Enter") void saveName(c); if (e.key === "Escape") setRenaming(null); }} className="flex-1 min-w-0 h-8 mx-1 px-2 rounded-md border border-line bg-surface text-[13px] outline-none focus:border-accent" />
                : <>
                    <button onClick={() => go("chat", c.id)} onDoubleClick={() => { setDraft(c.title); setRenaming(c.id); }} className="flex-1 min-w-0 text-left h-9 px-2.5 text-[13px] truncate cursor-pointer" title={c.title}><span className={cx("transition-opacity duration-500", naming.includes(c.id) && "animate-pulse text-muted")}>{c.title}</span></button>
                    {naming.includes(c.id) && <span className="mr-1 shrink-0 text-accent" title="Naming this chat…" aria-label="Naming this chat"><Sparkles className="size-3.5 animate-pulse" /></span>}
                    {c.running && <span className="size-1.5 mr-1 rounded-full bg-accent animate-pulse shrink-0" title="Answering…" aria-label="Answering" />}
                    <button onClick={() => { setDraft(c.title); setRenaming(c.id); }} className="opacity-100 md:opacity-0 md:group-hover:opacity-100 focus-visible:opacity-100 size-7 grid place-items-center text-muted hover:text-fg cursor-pointer transition-opacity" title="Rename" aria-label={`Rename chat ${c.title}`}><Pencil className="size-3.5" /></button>
                  </>}
              <button onClick={() => void removeConv(c)} className="opacity-100 md:opacity-0 md:group-hover:opacity-100 focus-visible:opacity-100 size-7 mr-1 grid place-items-center text-muted hover:text-bad cursor-pointer transition-opacity" aria-label={`Delete chat ${c.title}`}><Trash2 className="size-3.5" /></button>
            </motion.div>
          ))}
        </AnimatePresence>
      </div>
      <div className="border-t border-line p-3 space-y-2.5">
        <div className="flex items-center gap-1.5 px-1 text-xs text-muted" title={me.llm ? `Answers are written by ${me.model} (your own key)` : "No language model yet: add your API key in Settings"}>
          <span className={cx("size-1.5 rounded-full", me.llm ? "bg-ok" : "bg-warn")} />{me.llm ? me.model : <button onClick={() => go("settings")} className="hover:text-fg underline-offset-2 hover:underline cursor-pointer">Add your API key</button>}
        </div>
        <div className="flex items-center gap-2.5">
          <button onClick={() => go("profile")} title="Your profile, password and sessions" aria-label="Your profile" className={cx("flex items-center gap-2.5 min-w-0 flex-1 rounded-lg -m-1 p-1 text-left cursor-pointer transition-colors hover:bg-surface2", route.view === "profile" && "bg-accentsoft")}>
            <span className="size-8 rounded-full bg-accentsoft text-accent grid place-items-center text-sm font-semibold shrink-0">{me.user.name[0]?.toUpperCase()}</span>
            <span className="min-w-0 flex-1"><span className="block text-sm font-medium truncate">{me.user.name}</span><span className="block text-xs text-muted truncate">{isAdmin ? "Admin" : "Member"}</span></span>
          </button>
          <button onClick={theme.toggle} className="size-8 grid place-items-center rounded-lg text-muted hover:bg-surface2 hover:text-fg cursor-pointer transition-colors" aria-label={theme.dark ? "Switch to light mode" : "Switch to dark mode"}>
            <AnimatePresence mode="wait" initial={false}><motion.span key={theme.dark ? "s" : "m"} initial={{ rotate: -80, opacity: 0 }} animate={{ rotate: 0, opacity: 1 }} exit={{ rotate: 80, opacity: 0 }} transition={{ duration: 0.15 }}>{theme.dark ? <Sun className="size-4" /> : <Moon className="size-4" />}</motion.span></AnimatePresence>
          </button>
          <button onClick={logout} className="size-8 grid place-items-center rounded-lg text-muted hover:bg-surface2 hover:text-fg cursor-pointer transition-colors" title="Sign out" aria-label="Sign out"><LogOut className="size-4" /></button>
        </div>
      </div>
    </div>
  );

  return (
    <MotionConfig reducedMotion="user">
      <div className="h-full flex">
        <div className="hidden md:block w-[264px] shrink-0">{sidebar}</div>
        <AnimatePresence>
          {menu && (
            <div className="md:hidden fixed inset-0 z-40">
              <motion.div className="absolute inset-0 bg-black/45 backdrop-blur-[2px]" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.2 }} onClick={() => setMenu(false)} />
              <motion.div className="absolute inset-y-0 left-0 w-[280px] max-w-[85vw]" initial={{ x: "-100%" }} animate={{ x: 0 }} exit={{ x: "-100%" }} transition={{ type: "spring", stiffness: 380, damping: 38 }} drag="x" dragConstraints={{ left: 0, right: 0 }} dragElastic={{ left: 0.4, right: 0 }} onDragEnd={(_, i) => i.offset.x < -70 && setMenu(false)}>{sidebar}</motion.div>
            </div>
          )}
        </AnimatePresence>
        <main className="flex-1 min-w-0 flex flex-col relative">
          <header className="h-14 shrink-0 border-b border-line px-3 flex items-center gap-2 md:hidden bg-surface">
            <button onClick={() => setMenu(true)} className="size-9 grid place-items-center rounded-lg hover:bg-surface2 cursor-pointer transition-colors" aria-label="Open menu"><Menu className="size-5" /></button>
            <span className="font-semibold tracking-tight">Knowledge</span>
          </header>
          <div className="flex-1 min-h-0 relative">
            <AnimatePresence initial={false}>
              <motion.div key={route.view} className="absolute inset-0" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0, transition: { duration: 0 } }} transition={{ duration: 0.14, ease: "easeOut" }}>
                <PageGuard key={route.view /* not the chat id: a new chat gets its id while its first answer streams */}>
                <Suspense fallback={<div className="h-full grid place-items-center appear-late"><Spinner /></div>}>
                {route.view === "chat" && <Chat me={me} overview={overview} convId={route.arg} title={convs.find((c) => c.id === route.arg)?.title ?? null} onConv={(id) => go("chat", id)} onNew={() => go("chat")} onDelete={() => { const c = convs.find((x) => x.id === route.arg); if (c) void removeConv(c); else go("chat"); }} onConvsChanged={() => void loadConvs()} onNaming={startNaming} onTitle={gotTitle} go={(v) => go(v)} />}
                {route.view === "sources" && <SourcesPage me={me} overview={overview} reloadOverview={() => void loadOverview()} go={(v, a) => go(v, a)} />}
                {route.view === "pipeline" && <PipelinePage focus={route.arg} clearFocus={() => go("pipeline")} />}
                {route.view === "memory" && <MemoryPage />}
                {route.view === "evals" && isAdmin && <EvalsPage />}
                {route.view === "guide" && <GuidePage />}
                {route.view === "people" && isAdmin && <PeoplePage me={me} onChanged={() => void loadMe()} />}
                {route.view === "profile" && <ProfilePage me={me} onChanged={() => void loadMe()} onSignedOut={() => { setMe(null); setConvs([]); setOverview(null); location.hash = ""; }} />}
                {route.view === "settings" && <SettingsPage me={me} onSaved={() => { void loadMe(); void loadOverview(); }} />}
                </Suspense>
                </PageGuard>
              </motion.div>
            </AnimatePresence>
          </div>
        </main>
      </div>
      <Dialog open={clearing} onClose={() => setClearing(false)} title="Clear all chats?">
        <p className="text-sm text-muted">This deletes all {convs.length} of your conversations. Your files are not touched. This cannot be undone.</p>
        <div className="mt-5 flex justify-end gap-2"><Button onClick={() => setClearing(false)}>Cancel</Button><Button variant="primary" className="!bg-bad" onClick={() => void clearAll()}>Clear all</Button></div>
      </Dialog>
    </MotionConfig>
  );
}
