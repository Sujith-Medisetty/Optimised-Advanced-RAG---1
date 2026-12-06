import { BookMarked, Lock, ShieldCheck, Sparkles } from "lucide-react";
import { motion } from "motion/react";
import { useState, type FormEvent } from "react";
import { api } from "../api";
import type { Health, User } from "../types";
import { Button, Spinner } from "../ui";

const DEMO = [
  { email: "admin@demo.local", password: "demo-admin-2026", label: "Dana", role: "Admin · adds files for everyone" },
  { email: "alice@demo.local", password: "demo-pass-2026", label: "Alice", role: "Engineer · group eng" },
  { email: "bob@demo.local", password: "demo-pass-2026", label: "Bob", role: "HR · group hr, sees restricted files" },
];

export function Login({ health, onLogin }: { health: Health | null; onLogin: (u: User) => void }) {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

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
          <h2 className="text-2xl font-semibold tracking-tight">Sign in</h2>
          <p className="text-sm text-muted mt-1">Use your workspace account.</p>
          <form onSubmit={submit} className="mt-6 space-y-4">
            <label className="block text-sm font-medium">Email
              <input type="email" required autoComplete="username" value={email} onChange={(e) => setEmail(e.target.value)} className="field mt-1.5 block w-full h-10 rounded-lg border border-line bg-surface px-3 text-sm" placeholder="you@company.com" />
            </label>
            <label className="block text-sm font-medium">Password
              <input type="password" required autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)} className="field mt-1.5 block w-full h-10 rounded-lg border border-line bg-surface px-3 text-sm" />
            </label>
            {error && <motion.p initial={{ opacity: 0, y: -4 }} animate={{ opacity: 1, y: 0 }} role="alert" className="text-sm text-bad bg-badsoft rounded-lg px-3 py-2">{error}</motion.p>}
            <Button variant="primary" className="w-full" disabled={busy} type="submit">{busy ? <Spinner /> : "Sign in"}</Button>
          </form>

          {health?.demo && (
            <div className="mt-8">
              <div className="flex items-center gap-3 text-xs text-muted"><span className="h-px flex-1 bg-line" /> Demo accounts <span className="h-px flex-1 bg-line" /></div>
              <div className="mt-3 space-y-2">
                {DEMO.map((d) => (
                  <motion.button key={d.email} whileTap={{ scale: 0.985 }} disabled={busy} onClick={() => submit(undefined, d)} className="w-full text-left rounded-xl border border-line bg-surface hover:bg-surface2 px-3.5 py-2.5 transition-colors cursor-pointer disabled:opacity-50">
                    <div className="text-sm font-medium">Continue as {d.label}</div>
                    <div className="text-xs text-muted">{d.role}</div>
                  </motion.button>
                ))}
              </div>
              <p className="text-xs text-muted mt-3">Demo mode runs offline with fictional data. Nothing here is a real account.</p>
            </div>
          )}
        </div>
      </main>
    </div>
  );
}
