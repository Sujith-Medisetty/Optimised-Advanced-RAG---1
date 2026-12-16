import { BookMarked, Pencil, Trash2 } from "lucide-react";
import { useEffect, useState } from "react";
import { api, errText } from "../api";
import { Button, Card, Empty, PageHeader, Skeleton, fmtAgo, replacing, runChange, useToast } from "../ui";

type Note = { id: string; text: string; source: string; created: number; updated: number };
type Limits = { note_chars: number; notes: number; total_chars: number };

export function MemoryPage() {
  const toast = useToast();
  const [notes, setNotes] = useState<Note[] | null>(null);
  const [limits, setLimits] = useState<Limits | null>(null);
  const [draft, setDraft] = useState("");
  const [editing, setEditing] = useState<{ id: string; text: string } | null>(null);

  async function load() {
    try { const r = await api<{ notes: Note[]; limits: Limits }>("/api/memory"); setNotes(r.notes); setLimits(r.limits); }
    catch (e) { toast("bad", errText(e, "Could not load notes")); }
  }
  useEffect(() => { void load(); }, []);

  const [busy, setBusy] = useState(false);  // one change at a time: a double click saves or deletes once
  async function run(fn: () => Promise<unknown>, ok?: string) {
    if (busy) return;
    setBusy(true);
    try { await runChange(toast, fn, ok, load, "Something went wrong"); }
    finally { setBusy(false); }
  }
  const add = () => run(async () => {
    const r = await api<{ note: { replaced?: string[] } }>("/api/memory", { method: "POST", json: { text: draft } });
    setDraft(""); toast("ok", "Note saved" + replacing(r.note.replaced));
  });
  const save = () => editing && run(async () => { await api(`/api/memory/${editing.id}`, { method: "PATCH", json: { text: editing.text } }); setEditing(null); }, "Note updated");
  const remove = (n: Note) => run(() => api(`/api/memory/${n.id}`, { method: "DELETE" }), "Note deleted");
  const clear = () => { if (confirm("Delete all your notes?")) void run(() => api("/api/memory", { method: "DELETE" }), "All notes deleted"); };
  const used = notes?.reduce((a, n) => a + n.text.length, 0) ?? 0;

  return (
    <div className="h-full overflow-y-auto"><div className="mx-auto max-w-4xl px-4 sm:px-8 py-8">
      <PageHeader title="Memory" subtitle="Notes on how you like answers. Private to you, and never used as facts." actions={notes && notes.length > 0 ? <Button variant="ghost" size="sm" disabled={busy} onClick={clear}>Delete all</Button> : undefined} />
      <Card className="p-4 mb-5">
        <div className="flex gap-2">
          <input value={draft} onChange={(e) => setDraft(e.target.value)} maxLength={limits?.note_chars} onKeyDown={(e) => { if (e.key === "Enter" && draft.trim()) void add(); }} placeholder="e.g. I prefer short answers with a table when comparing" className="flex-1 h-9 rounded-lg border border-line bg-surface px-3 text-sm outline-none focus:border-accent" />
          <Button variant="primary" onClick={() => void add()} disabled={!draft.trim() || busy}>Add</Button>
        </div>
        {limits && <div className="text-xs text-muted mt-2">{notes?.length ?? 0} of {limits.notes} notes · {used} of {limits.total_chars} characters · up to {limits.note_chars} characters each. The assistant may also suggest notes in chat; nothing is saved until you press Save.</div>}
      </Card>
      {notes === null ? <Skeleton className="h-24" /> : notes.length === 0 ? (
        <Empty icon={<BookMarked className="size-5" />} title="No notes yet" hint="Tell the assistant something lasting about how to help you, or add a note above." />
      ) : (
        <div className="space-y-2">
          {notes.map((n) => (
            <Card key={n.id} className="p-3.5 flex items-center gap-3">
              {editing?.id === n.id ? (
                <>
                  <input autoFocus value={editing.text} maxLength={limits?.note_chars} onChange={(e) => setEditing({ id: n.id, text: e.target.value })} onKeyDown={(e) => { if (e.key === "Enter") void save(); if (e.key === "Escape") setEditing(null); }} className="flex-1 h-9 rounded-lg border border-line bg-surface px-3 text-sm outline-none focus:border-accent" />
                  <Button size="sm" variant="primary" disabled={busy} onClick={() => void save()}>Save</Button><Button size="sm" variant="ghost" onClick={() => setEditing(null)}>Cancel</Button>
                </>
              ) : (
                <>
                  <div className="min-w-0 flex-1"><div className="text-sm">{n.text}</div><div className="text-xs text-muted mt-0.5">{n.source === "you" ? "Added by you" : n.source === "suggested" ? "Suggested by the assistant, approved by you" : "Saved because you asked"} · {fmtAgo(n.created)}</div></div>
                  <Button size="icon" variant="ghost" aria-label="Edit note" data-tip="Edit" onClick={() => setEditing({ id: n.id, text: n.text })}><Pencil className="size-4" /></Button>
                  <Button size="icon" variant="ghost" aria-label="Delete note" data-tip="Delete" disabled={busy} onClick={() => void remove(n)}><Trash2 className="size-4" /></Button>
                </>
              )}
            </Card>
          ))}
        </div>
      )}
    </div></div>
  );
}
