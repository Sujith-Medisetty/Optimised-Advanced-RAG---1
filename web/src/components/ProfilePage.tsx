import { CheckCircle2, KeyRound, LogOut, ShieldCheck, UserRound } from "lucide-react";
import { useState, type FormEvent } from "react";
import { api } from "../api";
import type { Me, User } from "../types";
import { fieldCls, Badge, Button, Card, Dialog, PageHeader, Spinner, useToast } from "../ui";

const field = `${fieldCls} mt-1 h-10`;

/** Current password, new password twice. Used on the profile page and on the screen that forces a new password. */
export function PasswordForm({ onDone, submitLabel = "Change password" }: { onDone: (u: User) => void; submitLabel?: string }) {
  const toast = useToast();
  const [current, setCurrent] = useState("");
  const [next, setNext] = useState("");
  const [again, setAgain] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  async function submit(e: FormEvent) {
    e.preventDefault();
    setError("");
    if (next !== again) { setError("The two new passwords are not the same."); return; }
    setBusy(true);
    try {
      const r = await api<{ user: User }>("/api/auth/password", { method: "POST", json: { current_password: current, new_password: next } });
      setCurrent(""); setNext(""); setAgain("");
      toast("ok", "Password changed. Your other devices were signed out.");
      onDone(r.user);
    } catch (err) { setError(err instanceof Error ? err.message : "Could not change the password"); }
    finally { setBusy(false); }
  }
  return (
    <form onSubmit={submit} className="space-y-3">
      <label className="block text-xs text-muted">Current password<input required type="password" autoComplete="current-password" className={field} value={current} onChange={(e) => setCurrent(e.target.value)} /></label>
      <label className="block text-xs text-muted">New password (8 or more characters)<input required minLength={8} type="password" autoComplete="new-password" className={field} value={next} onChange={(e) => setNext(e.target.value)} /></label>
      <label className="block text-xs text-muted">New password again<input required minLength={8} type="password" autoComplete="new-password" className={field} value={again} onChange={(e) => setAgain(e.target.value)} /></label>
      {error && <p role="alert" className="text-sm text-bad bg-badsoft rounded-lg px-3 py-2">{error}</p>}
      <div className="pt-1"><Button type="submit" variant="primary" disabled={busy}>{busy ? <Spinner /> : submitLabel}</Button></div>
    </form>
  );
}

/** Shown instead of the app after an admin set a temporary password: nothing else works until a new one is chosen. */
export function ForcedPassword({ me, onDone, onSignOut }: { me: Me; onDone: () => void; onSignOut: () => void }) {
  return (
    <div className="h-full grid place-items-center p-6">
      <Card className="w-full max-w-sm p-6">
        <div className="size-10 rounded-xl bg-warnsoft text-warn grid place-items-center"><KeyRound className="size-5" /></div>
        <h1 className="text-xl font-semibold tracking-tight mt-4">Choose a new password</h1>
        <p className="text-sm text-muted mt-1.5">Hello {me.user.name}. An admin gave you a temporary password. Pick your own before you continue: type the temporary one below as the current password.</p>
        <div className="mt-5"><PasswordForm submitLabel="Save and continue" onDone={() => onDone()} /></div>
        <p className="text-sm text-center mt-4"><button type="button" className="text-muted hover:text-fg hover:underline cursor-pointer" onClick={onSignOut}>Sign out</button></p>
      </Card>
    </div>
  );
}

export function ProfilePage({ me, onChanged, onSignedOut }: { me: Me; onChanged: () => void; onSignedOut: () => void }) {
  const toast = useToast();
  const u = me.user;
  const [name, setName] = useState(u.name);
  const [email, setEmail] = useState(u.email);
  const [confirmPw, setConfirmPw] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [leaving, setLeaving] = useState(false);
  const emailChanged = email.trim().toLowerCase() !== u.email;
  const dirty = name.trim() !== u.name || emailChanged;

  async function save(e: FormEvent) {
    e.preventDefault();
    setError("");
    setSaving(true);
    try {
      await api("/api/me", { method: "PATCH", json: { name: name.trim(), email: email.trim(), ...(emailChanged ? { current_password: confirmPw } : {}) } });
      setConfirmPw("");
      toast("ok", "Profile saved");
      onChanged();
    } catch (err) { setError(err instanceof Error ? err.message : "Could not save"); }
    finally { setSaving(false); }
  }
  async function signOutEverywhere() {
    try { await api("/api/auth/logout-all", { method: "POST" }); }
    catch (err) {  // not signed out anywhere: say so and stay here, instead of showing the sign-in page as if it worked
      setLeaving(false);
      setError(err instanceof Error ? err.message : "Could not sign out everywhere. Try again.");
      return;
    }
    setLeaving(false);
    onSignedOut();
  }

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-2xl px-4 sm:px-8 py-8 space-y-6">
        <PageHeader title="Your profile" subtitle="Your account, password and sign-ins." />

        <Card className="p-5">
          <div className="flex items-center gap-3.5">
            <span className="size-12 rounded-full bg-accentsoft text-accent grid place-items-center text-lg font-semibold">{u.name[0]?.toUpperCase() ?? <UserRound className="size-5" />}</span>
            <div className="min-w-0 flex-1">
              <div className="font-medium truncate">{u.name}</div>
              <div className="text-sm text-muted truncate">{u.email}</div>
            </div>
            {u.role === "admin" ? <Badge tone="accent"><ShieldCheck className="size-3" />Admin</Badge> : <Badge>Member</Badge>}
          </div>
          {u.created ? <p className="text-xs text-muted mt-3">Member since {new Date(u.created * 1000).toLocaleDateString(undefined, { year: "numeric", month: "long", day: "numeric" })}</p> : null}
          <form onSubmit={save} className="mt-5 space-y-3 border-t border-line pt-5">
            <label className="block text-xs text-muted">Name<input required maxLength={100} className={field} value={name} onChange={(e) => setName(e.target.value)} /></label>
            <label className="block text-xs text-muted">Email<input required type="email" className={field} value={email} onChange={(e) => setEmail(e.target.value)} /></label>
            {emailChanged && <label className="block text-xs text-muted">Your current password, to confirm the new email<input required type="password" autoComplete="current-password" className={field} value={confirmPw} onChange={(e) => setConfirmPw(e.target.value)} /></label>}
            {error && <p role="alert" className="text-sm text-bad bg-badsoft rounded-lg px-3 py-2">{error}</p>}
            <div className="pt-1"><Button type="submit" variant="primary" disabled={!dirty || saving}>{saving ? <Spinner /> : "Save changes"}</Button></div>
          </form>
        </Card>

        <Card className="p-5">
          <h2 className="font-medium flex items-center gap-2"><KeyRound className="size-4 text-muted" />Password</h2>
          <p className="text-sm text-muted mt-1 mb-4">Changing it signs out every other device you are signed in on. This one stays signed in.</p>
          <PasswordForm onDone={() => onChanged()} />
        </Card>

        <Card className="p-5">
          <h2 className="font-medium flex items-center gap-2"><LogOut className="size-4 text-muted" />Sessions</h2>
          <p className="text-sm text-muted mt-1">A sign-in lasts 12 hours. If you used a shared or lost computer, sign out everywhere: every device, including this one, has to sign in again.</p>
          <div className="mt-4"><Button onClick={() => setLeaving(true)}><LogOut className="size-4" /> Sign out everywhere</Button></div>
        </Card>
      </div>

      <Dialog open={leaving} onClose={() => setLeaving(false)} title="Sign out everywhere?">
        <p className="text-sm text-muted">Every device you are signed in on, including this one, will need your password again. Your files and chats are not touched.</p>
        <div className="mt-5 flex justify-end gap-2"><Button onClick={() => setLeaving(false)}>Cancel</Button><Button variant="primary" onClick={() => void signOutEverywhere()}><CheckCircle2 className="size-4" /> Sign out everywhere</Button></div>
      </Dialog>
    </div>
  );
}
