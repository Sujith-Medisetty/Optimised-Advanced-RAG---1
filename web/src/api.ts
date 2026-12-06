import type { ChatMsg, ModelCall } from "./types";

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}
let onUnauthorized: () => void = () => {};
export const setUnauthorizedHandler = (fn: () => void) => { onUnauthorized = fn; };

const HEADERS = { "X-Requested-With": "rag-ui" };

async function fail(r: Response): Promise<never> {
  let detail = r.statusText;
  try {
    const j = await r.json();
    detail = typeof j.detail === "string" ? j.detail : Array.isArray(j.detail) ? j.detail.map((d: { msg: string }) => d.msg).join("; ") : detail;
  } catch { /* not JSON */ }
  if (r.status === 401 && !r.url.endsWith("/api/auth/login") && !r.url.endsWith("/api/me")) onUnauthorized();
  throw new ApiError(r.status, detail || `Request failed (${r.status})`);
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
  | { type: "tool"; id: string; name: string; input: Record<string, unknown> }
  | { type: "tool_result"; id: string; name: string; ok: boolean; ms: number; summary: string }
  | { type: "delta"; text: string }
  | { type: "final"; text: string; sources: NonNullable<ChatMsg["sources"]>; usage: NonNullable<ChatMsg["usage"]>; mode: "answer" | "search_only" }
  | { type: "error"; message: string }
  | { type: "done" };

/** Streams a chat answer as server-sent events. */
export async function streamChat(body: { message: string; conversation_id?: string | null }, onEvent: (e: ChatEvent) => void, signal: AbortSignal) {
  const r = await fetch("/api/chat", {
    method: "POST", credentials: "same-origin", signal,
    headers: { ...HEADERS, "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (!r.ok || !r.body) return fail(r);
  const reader = r.body.getReader();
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

/** Uploads one file with progress (fetch cannot report upload progress). */
export function uploadFile(file: File, space: string, groups: string[], onProgress: (pct: number) => void): Promise<void> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/documents");
    xhr.setRequestHeader("X-Requested-With", "rag-ui");
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(Math.round((e.loaded / e.total) * 100));
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) return resolve();
      let msg = `Upload failed (${xhr.status})`;
      try { const j = JSON.parse(xhr.responseText); if (typeof j.detail === "string") msg = j.detail; } catch { /* keep default */ }
      if (xhr.status === 401) onUnauthorized();
      reject(new ApiError(xhr.status, msg));
    };
    xhr.onerror = () => reject(new ApiError(0, "Network error during upload"));
    const form = new FormData();
    form.append("file", file);
    form.append("space", space);
    form.append("groups", groups.join(","));
    xhr.send(form);
  });
}
