import { Check, Copy, KeyRound, Plus, ShieldCheck, ShieldOff, Trash2, UserCheck, UserRound, UserX, X } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useEffect, useState, type FormEvent } from "react";
import { api } from "../api";
import type { Me, Person, SignupMode, SignupRequest } from "../types";
import { fieldCls, Badge, Button, Card, Dialog, PageHeader, Skeleton, ease, fmtAgo, fmtBytes, useToast } from "../ui";

type Listing = { users: Person[]; requests: SignupRequest[]; declined: SignupRequest[]; signup: SignupMode };

const MODES: { id: SignupMode; title: string; text: string }[] = [
  { id: "closed", title: "Invite only", text: "Nobody can sign up. You add people yourself." },
  { id: "approval", title: "Approval needed", text: "Anyone can ask. You accept or reject each request, and only accepted people get an account." },
  { id: "open", title: "Open", text: "Anyone can create an account and start using it. They bring their own keys." },
];

export function PeoplePage({ me, onChanged }: { me: Me; onChanged: () => void }) {
  const toast = useToast();
  const [data, setData] = useState<Listing | null>(null);
  const [adding, setAdding] = useState(false);
  const [removing, setRemoving] = useState<Person | null>(null);
  const [busy, setBusy] = useState(false);
  const [resetting, setResetting] = useState<Person | null>(null);
  const [typed, setTyped] = useState("");
  const [given, setGiven] = useState<string | null>(null); // the temporary password, shown once
  const [form, setForm] = useState({ email: "", name: "", password: "", role: "user" });
  const load = () => api<Listing>("/api/users").then(setData).catch((e) => toast("bad", e.message));
  useEffect(() => { void load(); }, []);

  async function act(fn: () => Promise<unknown>, done: string): Promise<boolean> {
    try { await fn(); toast("ok", done); await load(); onChanged(); return true; }
    catch (err) { toast("bad", err instanceof Error ? err.message : "That did not work"); return false; }
  }
  const call = (method: string, url: string, json?: unknown) => api(url, { method, json });

  async function add(e: FormEvent) {
    e.preventDefault();
    if (busy) return;  // a second click while the first is on its way adds nothing twice
    setBusy(true);
    try {
      if (!await act(() => call("POST", "/api/users", form), `Added ${form.name}`)) return;  // the form stays to be corrected
      setAdding(false); setForm({ email: "", name: "", password: "", role: "user" });
    } finally { setBusy(false); }
  }
  async function setMode(mode: SignupMode) {
    await act(() => call("PUT", "/api/settings/workspace", { values: { signup_mode: mode } }), "Sign-up rule saved");
  }
  async function resetPassword(e: FormEvent) {
    e.preventDefault();
    if (!resetting) return;
    setBusy(true);
    try {
      const r = await api<{ temporary: string | null }>(`/api/users/${resetting.id}/password`, { method: "POST", json: typed ? { password: typed } : {} });
      setGiven(r.temporary ?? typed);
      await load(); onChanged();
    } catch (err) { toast("bad", err instanceof Error ? err.message : "Could not set the password"); }
    finally { setBusy(false); }
  }
  function closeReset() { if (busy) return; setResetting(null); setTyped(""); setGiven(null); }
  async function remove() {
    if (!removing) return;
    setBusy(true);
    await act(() => call("DELETE", `/api/users/${removing.id}`), `Removed ${removing.name} and everything of theirs`);
    setBusy(false); setRemoving(null);
  }

  const field = `${fieldCls} mt-1 h-9`;
  const you = (p: Person) => p.id === me.user.id;
  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-4xl px-4 sm:px-8 py-8 space-y-6">
        <PageHeader title="People" subtitle="Who can sign in, and their roles." actions={<Button variant="primary" onClick={() => setAdding(true)}><Plus className="size-4" /> Add person</Button>} />

        <section aria-label="Who can create an account">
          <h2 className="text-[11px] uppercase tracking-wider text-muted font-medium mb-2 px-1">Who can create an account</h2>
          <div className="grid gap-2 sm:grid-cols-3" role="radiogroup">
            {MODES.map((m) => {
              const on = data?.signup === m.id;
              return (
                <button key={m.id} role="radio" aria-checked={on} disabled={!data} onClick={() => !on && void setMode(m.id)} className={`text-left rounded-xl border px-3.5 py-3 transition-colors cursor-pointer ${on ? "border-accent bg-accentsoft" : "border-line bg-surface hover:bg-surface2"}`}>
                  <div className="flex items-center gap-2 text-sm font-medium">{m.title}{on && <Check className="size-4 text-accent ml-auto" />}</div>
                  <div className="text-xs text-muted mt-1 leading-snug">{m.text}</div>
                </button>);
            })}
          </div>
        </section>

        <AnimatePresence initial={false}>
          {data && data.requests.length > 0 && (
            <motion.section key="requests" initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={ease} aria-label="Waiting for approval">
              <h2 className="text-[11px] uppercase tracking-wider text-warn font-medium mb-2 px-1">Waiting for you ({data.requests.length})</h2>
              <Card className="overflow-hidden border-warn/40"><ul className="divide-y divide-line">
                {data.requests.map((q) => (
                  <li key={q.id} className="px-4 py-3 flex flex-wrap items-center gap-3 text-sm">
                    <span className="min-w-0 flex-1"><span className="font-medium block truncate">{q.name}</span><span className="text-xs text-muted block truncate">{q.email} · asked {fmtAgo(q.created)}</span></span>
                    <Button size="sm" variant="primary" onClick={() => void act(() => call("POST", `/api/requests/${q.id}/approve`), `Approved ${q.name}`)}><UserCheck className="size-4" /> Approve</Button>
                    <Button size="sm" onClick={() => void act(() => call("POST", `/api/requests/${q.id}/reject`), `Declined ${q.name}`)}><UserX className="size-4" /> Reject</Button>
                  </li>))}
              </ul></Card>
            </motion.section>)}
        </AnimatePresence>

        <section aria-label="People">
          <h2 className="text-[11px] uppercase tracking-wider text-muted font-medium mb-2 px-1">People{data ? ` (${data.users.length})` : ""}</h2>
          <Card className="overflow-hidden">
            {!data ? <div className="p-4 space-y-3">{[0, 1, 2].map((i) => <Skeleton key={i} className="h-11" />)}</div> : (
              <ul className="divide-y divide-line"><AnimatePresence initial={false}>{data.users.map((u, i) => (
                <motion.li key={u.id} layout initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, height: 0 }} transition={{ ...ease, delay: i * 0.03 }} className={`px-4 py-3 flex flex-wrap items-center gap-3 text-sm hover:bg-surface2/50 transition-colors ${u.disabled ? "opacity-60" : ""}`}>
                  <span className="size-9 rounded-full bg-accentsoft text-accent grid place-items-center font-semibold">{u.name[0]?.toUpperCase() ?? <UserRound className="size-4" />}</span>
                  <span className="min-w-0 flex-1">
                    <span className="font-medium block truncate">{u.name}{you(u) && <span className="text-muted font-normal"> (you)</span>}</span>
                    <span className="text-xs text-muted block truncate">{u.email}</span>
                    <span className="text-[11px] text-muted block mt-0.5">{u.files} file{u.files === 1 ? "" : "s"} ({fmtBytes(u.bytes)}) · {u.chats} chat{u.chats === 1 ? "" : "s"} · {u.keys.includes("model") ? "has a model key" : "no model key yet"}</span>
                  </span>
                  <span className="flex gap-1.5">
                    {u.role === "admin" ? <Badge tone="accent"><ShieldCheck className="size-3" />Admin</Badge> : <Badge>Member</Badge>}
                    {u.disabled && <Badge tone="bad">Access off</Badge>}
                    {u.reset_requested && <Badge tone="warn"><KeyRound className="size-3" />Asked for a new password</Badge>}
                  </span>
                  {!you(u) && (
                    <span className="flex gap-1">
                      <Button size="sm" variant="ghost" title={u.role === "admin" ? "Make a member" : "Make an admin"} aria-label={u.role === "admin" ? `Make ${u.name} a member` : `Make ${u.name} an admin`} onClick={() => void act(() => call("PATCH", `/api/users/${u.id}`, { role: u.role === "admin" ? "user" : "admin" }), u.role === "admin" ? `${u.name} is now a member` : `${u.name} is now an admin`)}>{u.role === "admin" ? <ShieldOff className="size-4" /> : <ShieldCheck className="size-4" />}</Button>
                      <Button size="sm" variant="ghost" title={u.disabled ? "Give access back" : "Turn access off (keeps their data)"} aria-label={u.disabled ? `Give ${u.name} access back` : `Turn off access for ${u.name}`} onClick={() => void act(() => call("PATCH", `/api/users/${u.id}`, { disabled: !u.disabled }), u.disabled ? `${u.name} can sign in again` : `${u.name} is signed out and blocked`)}>{u.disabled ? <UserCheck className="size-4" /> : <UserX className="size-4" />}</Button>
                      <Button size="sm" variant="ghost" title="Set a temporary password" aria-label={`Set a temporary password for ${u.name}`} onClick={() => setResetting(u)}><KeyRound className="size-4" /></Button>
                      <Button size="sm" variant="ghost" className="hover:!text-bad" title="Delete this person and all their data" aria-label={`Delete ${u.name} and all their data`} onClick={() => setRemoving(u)}><Trash2 className="size-4" /></Button>
                    </span>)}
                </motion.li>))}</AnimatePresence></ul>
            )}
          </Card>
        </section>

        {data && data.declined.length > 0 && (
          <section aria-label="Declined requests">
            <h2 className="text-[11px] uppercase tracking-wider text-muted font-medium mb-2 px-1">Declined</h2>
            <Card className="overflow-hidden"><ul className="divide-y divide-line">
              {data.declined.map((q) => (
                <li key={q.id} className="px-4 py-2.5 flex items-center gap-3 text-sm"><span className="min-w-0 flex-1 truncate">{q.name} <span className="text-xs text-muted">{q.email}</span></span>
                  <Button size="sm" variant="ghost" aria-label={`Forget request from ${q.name}`} onClick={() => void act(() => call("DELETE", `/api/requests/${q.id}`), "Request forgotten")}><X className="size-4" /></Button></li>))}
            </ul></Card>
          </section>)}
      </div>

      <Dialog open={adding} onClose={() => setAdding(false)} title="Add a person">
        <form onSubmit={add} className="space-y-3">
          <label className="block text-xs text-muted">Name<input required className={field} value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} /></label>
          <label className="block text-xs text-muted">Email<input required type="email" className={field} value={form.email} onChange={(e) => setForm({ ...form, email: e.target.value })} /></label>
          <label className="block text-xs text-muted">Password (8+ characters)<input required minLength={8} type="password" autoComplete="new-password" className={field} value={form.password} onChange={(e) => setForm({ ...form, password: e.target.value })} /></label>
          <label className="block text-xs text-muted">Role<select className={field} value={form.role} onChange={(e) => setForm({ ...form, role: e.target.value })}><option value="user">Member: asks questions, keeps private files</option><option value="admin">Admin: also adds files for everyone and manages people</option></select></label>
          <p className="text-xs text-muted">They add their own model and service keys in Settings after signing in.</p>
          <div className="pt-2 flex justify-end gap-2"><Button type="button" disabled={busy} onClick={() => setAdding(false)}>Cancel</Button><Button type="submit" variant="primary" disabled={busy}>Add person</Button></div>
        </form>
      </Dialog>

      <Dialog open={resetting !== null} onClose={closeReset} title={`New password for ${resetting?.name ?? ""}`}>
        {resetting && (given ? (
          <div className="space-y-3">
            <p className="text-sm text-muted">Give this to <span className="text-fg font-medium">{resetting.name}</span> in person or over a channel you trust. It is shown only now. They must choose their own password when they sign in, and every device they were signed in on is signed out.</p>
            <div className="flex items-center gap-2"><code className="flex-1 rounded-lg border border-line bg-surface2 px-3 py-2 text-sm font-mono select-all break-all">{given}</code>
              <Button size="icon" variant="outline" title="Copy" aria-label="Copy the password" onClick={() => { const fail = () => toast("bad", "Could not copy here: select the password and copy it."); if (!navigator.clipboard) fail(); else navigator.clipboard.writeText(given).then(() => toast("ok", "Copied"), fail); }}><Copy className="size-4" /></Button></div>
            <div className="pt-1 flex justify-end"><Button variant="primary" onClick={closeReset}>Done</Button></div>
          </div>
        ) : (
          <form onSubmit={resetPassword} className="space-y-3">
            <p className="text-sm text-muted">Leave the box empty to have one made up, or type one (8+ characters). {resetting.name} has to choose their own at next sign-in, and is signed out everywhere now.</p>
            <label className="block text-xs text-muted">Temporary password (optional)<input minLength={8} type="text" autoComplete="off" spellCheck={false} className={field} value={typed} onChange={(e) => setTyped(e.target.value)} placeholder="Make one up for me" /></label>
            <div className="pt-1 flex justify-end gap-2"><Button type="button" disabled={busy} onClick={closeReset}>Cancel</Button><Button type="submit" variant="primary" disabled={busy}>Set password</Button></div>
          </form>
        ))}
      </Dialog>

      <Dialog open={removing !== null} onClose={() => !busy && setRemoving(null)} title={`Delete ${removing?.name ?? ""}?`}>
        {removing && (<>
          <p className="text-sm text-muted">This permanently removes <span className="text-fg font-medium">{removing.email}</span>: their account, their saved keys, {removing.chats} chat{removing.chats === 1 ? "" : "s"} and {removing.files} personal file{removing.files === 1 ? "" : "s"} ({fmtBytes(removing.bytes)}), including from the search index. Files they added for everyone stay. It cannot be undone.</p>
          <p className="text-sm text-muted mt-2">To keep their data but stop them signing in, turn their access off instead.</p>
          <div className="mt-5 flex justify-end gap-2"><Button disabled={busy} onClick={() => setRemoving(null)}>Cancel</Button><Button variant="primary" className="!bg-bad" disabled={busy} onClick={() => void remove()}>Delete everything</Button></div>
        </>)}
      </Dialog>
    </div>
  );
}
