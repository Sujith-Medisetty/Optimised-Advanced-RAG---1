import type { ChatMsg, Doc, ModelCall } from "./types";

/** What a failed request says, or `fallback` when what was thrown is not an error. */
export const errText = (e: unknown, fallback: string) => (e instanceof Error ? e.message : fallback);

export class ApiError extends Error {
  constructor(public status: number, message: string, public code = "") { super(message); }
}
let onUnauthorized: () => void = () => {};
export const setUnauthorizedHandler = (fn: () => void) => { onUnauthorized = fn; };

const HEADERS = { "X-Requested-With": "rag-ui" };

/** The message and code of a server error reply: a text, a {message, code} object, or a list of field errors (422). */
function readError(text: string, fallback: string): { detail: string; code: string } {
  try {
    const d = JSON.parse(text)?.detail;
    if (d && typeof d === "object" && !Array.isArray(d) && typeof d.message === "string") return { detail: d.message, code: String(d.code ?? "") };
    if (typeof d === "string" && d) return { detail: d, code: "" };
    if (Array.isArray(d) && d.length) return { detail: d.map((x: { msg?: string }) => x.msg ?? "").filter(Boolean).join("; ") || fallback, code: "" };
  } catch { /* not JSON */ }
  return { detail: fallback, code: "" };
}

async function fail(r: Response): Promise<never> {
  const { detail, code } = readError(await r.text().catch(() => ""), r.statusText || `Request failed (${r.status})`);
  if (r.status === 401 && !r.url.endsWith("/api/auth/login") && !r.url.endsWith("/api/me")) onUnauthorized();
  throw new ApiError(r.status, detail, code);
}

export async function api<T>(path: string, init: RequestInit & { json?: unknown } = {}): Promise<T> {
  const { json, ...rest } = init;
  const r = await fetch(path, {
    ...rest, credentials: "same-origin",
    headers: { ...HEADERS, ...(json !== undefined ? { "Content-Type": "application/json" } : {}), ...(rest.headers ?? {}) },
    body: json !== undefined ? JSON.stringify(json) : rest.body,
  });
  if (!r.ok) return fail(r);
  return (await r.json()) as T;
}

export type ChatEvent =
  | { type: "conversation"; id: string }
  | ({ type: "model_call" } & Omit<ModelCall, "kind">)
  | { type: "attachments"; files: { id: string; filename: string; status: string }[] }
  | { type: "processing"; waiting: boolean; files: { id: string; filename: string; status: string }[] }
  | { type: "failed_files"; files: { id: string; filename: string; note: string; can_retry: boolean }[] }
  | { type: "tool"; id: string; name: string; input: Record<string, unknown> }
  | { type: "tool_result"; id: string; name: string; ok: boolean; ms: number; summary: string; trace?: import("./types").SearchTrace }
  | { type: "delta"; text: string }
  | { type: "compacted"; folded: number }
  | { type: "final"; text: string; sources: NonNullable<ChatMsg["sources"]>; usage: NonNullable<ChatMsg["usage"]>; mode: "answer" | "no_model" }
  | { type: "memory_suggestion"; text: string }
  | { type: "memory_saved"; text: string; replaced?: string[] }
  | { type: "memory_refused"; text: string; why: string }
  | { type: "error"; message: string }
  | { type: "naming"; id: string }
  | { type: "title"; id: string; title: string | null }
  | { type: "saved"; id: number }
  | { type: "done" };

/** Streams a chat answer as server-sent events. */
export async function streamChat(body: { message: string; conversation_id?: string | null; attachments?: string[] }, onEvent: (e: ChatEvent) => void, signal: AbortSignal) {
  const r = await fetch("/api/chat", {
    method: "POST", credentials: "same-origin", signal,
    headers: { ...HEADERS, "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (!r.ok || !r.body) return fail(r);
  await readEvents(r.body, onEvent);
}

/** Joins the answer being written for a chat (after a refresh): what happened so far, then the rest live. */
export async function followChat(conversationId: string, onEvent: (e: ChatEvent) => void, signal: AbortSignal) {
  const r = await fetch(`/api/conversations/${conversationId}/stream`, { credentials: "same-origin", signal, headers: HEADERS });
  if (!r.ok || !r.body) return fail(r);
  await readEvents(r.body, onEvent);
}

async function readEvents(body: ReadableStream<Uint8Array>, onEvent: (e: ChatEvent) => void) {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let cut: number;
    while ((cut = buffer.indexOf("\n\n")) >= 0) {
      const block = buffer.slice(0, cut);
      buffer = buffer.slice(cut + 2);
      if (block.startsWith("data: ")) onEvent(JSON.parse(block.slice(6)) as ChatEvent);
    }
  }
}

/** Sends one file with progress (fetch cannot report upload progress). Resolves to the file's record. */
function sendFile(url: string, file: File, fields: Record<string, string>, onProgress: (pct: number) => void): Promise<Doc> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url);
    xhr.setRequestHeader("X-Requested-With", "rag-ui");
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(Math.round((e.loaded / e.total) * 100));
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try { return resolve(JSON.parse(xhr.responseText).document as Doc); } catch { return reject(new ApiError(xhr.status, "Unexpected reply from the server")); }
      }
      const { detail, code } = readError(xhr.responseText, `Upload failed (${xhr.status})`);
      if (xhr.status === 401) onUnauthorized();
      reject(new ApiError(xhr.status, detail, code));
    };
    xhr.onerror = () => reject(new ApiError(0, "Network error during upload"));
    const form = new FormData();
    form.append("file", file);
    for (const [k, v] of Object.entries(fields)) form.append(k, v);
    xhr.send(form);
  });
}

/** Adds a NEW file. A file with the same name is kept separately, never overwritten. */
export const uploadFile = (file: File, space: "company" | "personal", onProgress: (pct: number) => void) => sendFile("/api/documents", file, { space }, onProgress);

/** Replaces the content of one existing file (only on explicit request). */
export const replaceFile = (id: string, file: File, onProgress: (pct: number) => void) => sendFile(`/api/documents/${id}/replace`, file, {}, onProgress);
