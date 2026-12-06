import { Plus, ShieldCheck, UserRound } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useEffect, useState, type FormEvent } from "react";
import { api } from "../api";
import type { User } from "../types";
import { Badge, Button, Card, Dialog, PageHeader, Skeleton, ease, useToast } from "../ui";

export function PeoplePage() {
  const toast = useToast();
  const [users, setUsers] = useState<User[] | null>(null);
  const [open, setOpen] = useState(false);
  const [form, setForm] = useState({ email: "", name: "", password: "", role: "user", groups: "" });
  const load = () => api<{ users: User[] }>("/api/users").then((r) => setUsers(r.users)).catch((e) => toast("bad", e.message));
  useEffect(() => { void load(); }, []); // eslint-disable-line react-hooks/exhaustive-deps

  async function add(e: FormEvent) {
    e.preventDefault();
    try { await api("/api/users", { method: "POST", json: form }); toast("ok", `Added ${form.name}`); setOpen(false); setForm({ email: "", name: "", password: "", role: "user", groups: "" }); void load(); }
    catch (err) { toast("bad", err instanceof Error ? err.message : "Could not add"); }
  }
  const field = "field mt-1 block w-full h-9 rounded-lg border border-line bg-surface px-3 text-sm";
  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-4xl px-4 sm:px-8 py-8">
        <PageHeader title="People" subtitle="Who can sign in. Groups decide which company files each person can see." actions={<Button variant="primary" onClick={() => setOpen(true)}><Plus className="size-4" /> Add person</Button>} />
        <Card className="overflow-hidden">
          {!users ? <div className="p-4 space-y-3">{[0, 1, 2].map((i) => <Skeleton key={i} className="h-11" />)}</div> : (
            <ul className="divide-y divide-line"><AnimatePresence initial={false}>{users.map((u, i) => (
              <motion.li key={u.id} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ ...ease, delay: i * 0.03 }} className="px-4 py-3 flex flex-wrap items-center gap-3 text-sm hover:bg-surface2/50 transition-colors">
                <span className="size-9 rounded-full bg-accentsoft text-accent grid place-items-center font-semibold">{u.name[0]?.toUpperCase() ?? <UserRound className="size-4" />}</span>
                <span className="min-w-0 flex-1"><span className="font-medium block truncate">{u.name}</span><span className="text-xs text-muted block truncate">{u.email}</span></span>
                <span className="flex gap-1.5">{u.role === "admin" && <Badge tone="accent"><ShieldCheck className="size-3" />Admin</Badge>}{u.groups.filter((g) => !(u.role === "admin" && g === "admin")).map((g) => <Badge key={g}>{g}</Badge>)}</span>
              </motion.li>))}</AnimatePresence></ul>
          )}
        </Card>
      </div>
      <Dialog open={open} onClose={() => setOpen(false)} title="Add a person">
        <form onSubmit={add} className="space-y-3">
          <label className="block text-xs text-muted">Name<input required className={field} value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} /></label>
          <label className="block text-xs text-muted">Email<input required type="email" className={field} value={form.email} onChange={(e) => setForm({ ...form, email: e.target.value })} /></label>
          <label className="block text-xs text-muted">Password (8+ characters)<input required minLength={8} type="password" autoComplete="new-password" className={field} value={form.password} onChange={(e) => setForm({ ...form, password: e.target.value })} /></label>
          <div className="grid grid-cols-2 gap-3">
            <label className="block text-xs text-muted">Groups<input placeholder="eng, hr" className={field} value={form.groups} onChange={(e) => setForm({ ...form, groups: e.target.value })} /></label>
            <label className="block text-xs text-muted">Role<select className={field} value={form.role} onChange={(e) => setForm({ ...form, role: e.target.value })}><option value="user">Member</option><option value="admin">Admin</option></select></label>
          </div>
          <div className="pt-2 flex justify-end gap-2"><Button type="button" onClick={() => setOpen(false)}>Cancel</Button><Button type="submit" variant="primary">Add person</Button></div>
        </form>
      </Dialog>
    </div>
  );
}
