import { BookMarked, CheckCircle2, Lock, ShieldCheck, Sparkles } from "lucide-react";
import { motion } from "motion/react";
import { useEffect, useState, type FormEvent } from "react";
import { api } from "../api";
import type { SignupMode, User } from "../types";
import { Button, Spinner } from "../ui";

export function Login({ onLogin }: { onLogin: (u: User) => void }) {
  const [mode, setMode] = useState<SignupMode>("closed");
  const [creating, setCreating] = useState(false);
  const [name, setName] = useState("");
  const [sent, setSent] = useState(false); // approval mode: the request is with the admins
  const [forgot, setForgot] = useState(false); // asking an admin for a new password
  useEffect(() => { api<{ signup: SignupMode }>("/api/auth/options").then((o) => setMode(o.signup)).catch(() => {}); }, []);
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function create(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      const r = await api<{ status: "created" | "pending"; user?: User }>("/api/auth/signup", { method: "POST", json: { email, name, password } });
      if (r.status === "created" && r.user) onLogin(r.user); else setSent(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not create the account");
    } finally {
      setBusy(false);
    }
  }

  async function submit(e?: FormEvent, creds?: { email: string; password: string }) {
    e?.preventDefault();
    setBusy(true);
    setError("");
    try {
      const r = await api<{ user: User }>("/api/auth/login", { method: "POST", json: creds ?? { email, password } });
      onLogin(r.user);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not sign in");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="min-h-full grid lg:grid-cols-[1.1fr_1fr]">
      <aside className="hidden lg:flex flex-col justify-between p-12 text-white relative overflow-hidden" style={{ background: "linear-gradient(140deg,#312e81 0%,#4f46e5 55%,#7c3aed 100%)" }}>
        <div className="absolute inset-0 opacity-20" style={{ backgroundImage: "radial-gradient(circle at 20% 20%, white 0, transparent 40%), radial-gradient(circle at 80% 80%, white 0, transparent 35%)" }} />
        <div className="relative flex items-center gap-2.5 text-lg font-semibold"><BookMarked className="size-6" /> Knowledge workspace</div>
        <div className="relative max-w-md">
          <h1 className="text-4xl font-semibold leading-tight tracking-tight">Ask your documents, tables and code. Get answers you can verify.</h1>
          <ul className="mt-8 space-y-4 text-white/90 text-[15px]">
            <li className="flex gap-3"><Sparkles className="size-5 shrink-0 mt-0.5" /> Every claim links to the exact page, section or line it came from.</li>
            <li className="flex gap-3"><ShieldCheck className="size-5 shrink-0 mt-0.5" /> Files shared with everyone, and personal files only you can see.</li>
            <li className="flex gap-3"><Lock className="size-5 shrink-0 mt-0.5" /> Secrets are redacted before anything is stored or sent to a model.</li>
          </ul>
        </div>
        <p className="relative text-sm text-white/70">Hybrid search · incremental updates · exact table queries · live code search</p>
      </aside>

      <main className="flex items-center justify-center p-6">
        <div className="w-full max-w-sm">
          <div className="lg:hidden flex items-center gap-2 font-semibold mb-8"><BookMarked className="size-5 text-accent" /> Knowledge workspace</div>
          {sent ? (
            <motion.div initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} className="rounded-2xl border border-line bg-surface p-5">
              <CheckCircle2 className="size-6 text-ok" />
              <h2 className="text-xl font-semibold tracking-tight mt-3">Request sent</h2>
              <p className="text-sm text-muted mt-1.5">An admin will look at it. Once it is approved, sign in with the email and password you just chose. If it is declined you can ask again.</p>
              <Button className="mt-4" onClick={() => { setSent(false); setCreating(false); setPassword(""); }}>Back to sign in</Button>
            </motion.div>
          ) : forgot ? (
            <Forgot email={email} setEmail={setEmail} onBack={() => setForgot(false)} />
          ) : (<>
            <h2 className="text-2xl font-semibold tracking-tight">{creating ? "Create your account" : "Sign in"}</h2>
            <p className="text-sm text-muted mt-1">{creating ? (mode === "approval" ? "An admin approves new accounts. You will be able to sign in once they do." : "You can start right away. You will add your own API keys in Settings: nothing here is shared.") : "Use your workspace account."}</p>
            <form onSubmit={creating ? create : submit} className="mt-6 space-y-4">
              {creating && <label className="block text-sm font-medium">Your name
                <input required maxLength={100} autoComplete="name" value={name} onChange={(e) => setName(e.target.value)} className="field mt-1.5 block w-full h-10 rounded-lg border border-line bg-surface px-3 text-sm" />
              </label>}
              <label className="block text-sm font-medium">Email
                <input type="email" required autoComplete="username" value={email} onChange={(e) => setEmail(e.target.value)} className="field mt-1.5 block w-full h-10 rounded-lg border border-line bg-surface px-3 text-sm" placeholder="you@company.com" />
              </label>
              <label className="block text-sm font-medium">Password{creating && <span className="text-muted font-normal"> (8 or more characters)</span>}
                <input type="password" required minLength={creating ? 8 : undefined} autoComplete={creating ? "new-password" : "current-password"} value={password} onChange={(e) => setPassword(e.target.value)} className="field mt-1.5 block w-full h-10 rounded-lg border border-line bg-surface px-3 text-sm" />
              </label>
              {error && <motion.p initial={{ opacity: 0, y: -4 }} animate={{ opacity: 1, y: 0 }} role="alert" className="text-sm text-bad bg-badsoft rounded-lg px-3 py-2">{error}</motion.p>}
              <Button variant="primary" className="w-full" disabled={busy} type="submit">{busy ? <Spinner /> : creating ? (mode === "approval" ? "Request access" : "Create account") : "Sign in"}</Button>
            </form>
            {!creating && <p className="text-sm text-center mt-4"><button type="button" className="text-muted hover:text-fg hover:underline cursor-pointer" onClick={() => { setForgot(true); setError(""); }}>Forgot your password?</button></p>}
            {mode !== "closed" && (
              <p className="text-sm text-muted mt-4 text-center">
                {creating ? "Already have an account? " : mode === "approval" ? "No account yet? " : "New here? "}
                <button type="button" className="text-accent font-medium hover:underline cursor-pointer" onClick={() => { setCreating(!creating); setError(""); }}>{creating ? "Sign in" : mode === "approval" ? "Request access" : "Create an account"}</button>
              </p>)}
          </>)}

        </div>
      </main>
    </div>
  );
}

/** There is no email here, so "forgot password" tells the admins, who then give a temporary password. */
function Forgot({ email, setEmail, onBack }: { email: string; setEmail: (v: string) => void; onBack: () => void }) {
  const [busy, setBusy] = useState(false);
  const [done, setDone] = useState(false);
  const [error, setError] = useState("");
  async function send(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError("");
    try { await api("/api/auth/forgot", { method: "POST", json: { email } }); setDone(true); }
    catch (err) { setError(err instanceof Error ? err.message : "Could not send the request"); }
    finally { setBusy(false); }
  }
  if (done) return (
    <motion.div initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} className="rounded-2xl border border-line bg-surface p-5">
      <CheckCircle2 className="size-6 text-ok" />
      <h2 className="text-xl font-semibold tracking-tight mt-3">Request sent</h2>
      <p className="text-sm text-muted mt-1.5">If that email has an account, the admins can now see that you asked. They will give you a temporary password, and you choose your own when you sign in with it.</p>
      <Button className="mt-4" onClick={onBack}>Back to sign in</Button>
    </motion.div>
  );
  return (<>
    <h2 className="text-2xl font-semibold tracking-tight">Forgot your password?</h2>
    <p className="text-sm text-muted mt-1">This workspace does not send email. Tell the admins instead: they will give you a temporary password.</p>
    <form onSubmit={send} className="mt-6 space-y-4">
      <label className="block text-sm font-medium">Email
        <input type="email" required autoComplete="username" value={email} onChange={(e) => setEmail(e.target.value)} className="field mt-1.5 block w-full h-10 rounded-lg border border-line bg-surface px-3 text-sm" placeholder="you@company.com" />
      </label>
      {error && <p role="alert" className="text-sm text-bad bg-badsoft rounded-lg px-3 py-2">{error}</p>}
      <Button variant="primary" className="w-full" disabled={busy} type="submit">{busy ? <Spinner /> : "Ask the admins"}</Button>
    </form>
    <p className="text-sm text-center mt-4"><button type="button" className="text-muted hover:text-fg hover:underline cursor-pointer" onClick={onBack}>Back to sign in</button></p>
  </>);
}
