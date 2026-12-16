export type User = { id: string; email: string; name: string; role: "admin" | "user"; disabled?: boolean; created?: number; must_change?: boolean };
export type SignupMode = "closed" | "approval" | "open";
export type MissingKey = { key: string; label: string; why: string };
export type Person = User & { disabled: boolean; reset_requested?: number | null; files: number; bytes: number; chats: number; keys: string[] };
export type SignupRequest = { id: string; email: string; name: string; status: "pending" | "rejected"; created: number };
export type Me = { user: User; llm: boolean; model: string | null; model_hint: string | null; missing_keys: MissingKey[]; pending_requests: number; upload_max_mb: number; context_budget: number };
export type Doc = {
  id: string; filename: string; space: "company" | "personal"; size: number; kind: "table" | "document";
  status: "queued" | "indexing" | "ready" | "skipped" | "failed"; note: string; chunks: number;
  created: number; updated: number;
  stale?: boolean; // read by an older pipeline: reading it again applies later fixes
};
export type Overview = { documents: number; tables: number; problems: number; company: number; personal: number };

export type StageStatus = "pending" | "running" | "ok" | "failed" | "skipped";
export type Stage = { key: string; label: string; status: StageStatus; ms: number | null; detail: Record<string, unknown> };
export type Run = {
  id: string; upload_id: string; filename: string; kind: "document" | "table";
  status: "queued" | "running" | "success" | "failed" | "skipped"; stages: Stage[];
  summary: { outcome?: string; kept?: number; added?: number; removed?: number; embedded?: number; cache_hits?: number; chunks?: number; seconds?: number; error?: string; reason?: string; secrets_redacted?: number };
  created: number; started: number | null; finished: number | null; space: "company" | "personal";
};
export type ParseCheckSummary = {
  file: string; unit: "page" | "slide" | "document"; pages_in_file: number; no_text_layer: number[];
  word_recall: number | null; word_precision: number | null; words_moved: number; numbers: number; number_recall: number | null;
  possible_misreads: { page: number; file: string; parse: string }[];
  headings_not_on_page: { page: number; headings: string[] }[];
  low_recall_pages: { page: number; recall: number; lost: string[]; lost_numbers: string[] }[];
  pages_losing_numbers: { page: number; numbers: string[] }[];
  order_median: number | null; order_low_pages: number[]; reference_weak: boolean;
};
export type ParseCheck = { summary: ParseCheckSummary; checked: number; seconds: number; parser: string };
export type ParsePage = { page: number; pages: number; unit: "page" | "slide" | "document"; file: string; parse: string };
export type RunsResponse = { runs: Run[]; counts: { running: number; queued: number; succeeded: number; failed: number } };
export type LaneStage = { key: string; label: string; what: string };
export type Lane = { kind: "document" | "table"; title: string; subtitle: string; indexed: boolean; summary?: string; stages: LaneStage[]; ask?: LaneStage[] };

export type Source = {
  n: number; kind: "doc" | "code" | "table"; path: string; title: string | null; section: string | null;
  page_start?: number | null; page_end?: number | null; start_line?: number | null; end_line?: number | null; snippet: string;
  /** the sentence(s) of the passage that best match the claim citing it */
  evidence?: string;
  /** one entry per sentence this source backs: the passage's matching places (none: no matching text), and the
   * sentence's numbers found in none of the passages it cites */
  quotes?: { for: string; places: string[]; numbers_not_found: string[] }[];
};
/** How one search found its passages: what each of the two searches returned, and where each passage ranked. */
export type SearchTrace = {
  keyword: number; meaning: number; merged: number; reranked: boolean; notes?: string[];
  rows: { page?: number | null; section: string; keyword?: number | null; meaning?: number | null; rerank?: number | null }[];
};
export type Step = { id: string; name: string; input: Record<string, unknown>; ok?: boolean; ms?: number; summary?: string; trace?: SearchTrace };
/** One model call of a turn. `input_tokens` excludes cached tokens, which are reported separately. */
export type ModelCall = {
  kind: "model"; n: number; ms: number; input_tokens: number; output_tokens: number; cache_read_tokens: number; cache_write_tokens: number;
  action: "tools" | "answer" | "summary" | "citation check"; tools: string[];
};
export type ToolCallRow = { kind: "tool"; id: string; name: string; ms?: number; ok?: boolean };
export type TimelineItem = ModelCall | ToolCallRow;
export type Usage = {
  input_tokens: number; output_tokens: number; cache_read_tokens: number; cache_write_tokens?: number; tool_calls: number; seconds: number;
  total_ms?: number; model_ms?: number; tool_ms?: number; model_calls?: number; timeline?: TimelineItem[];
  model: string | null; prompt: string | null; cost_usd: number | null;
  rerank_tokens?: number; voyage_cost_usd?: number | null; cost_alert?: { limit: number; cost: number } | null;
  /** the answer's own citation check (Settings: Check citations before showing an answer) */
  citation_check?: { removed: number; error?: string };
};
export type ChatMsg = {
  id: string; role: "user" | "assistant"; text: string; attachments?: { id: string; filename: string }[]; notice_ui?: string; note?: string; sources?: Source[]; changed_files?: string[]; suggested_notes?: { text: string; saved: boolean }[]; saved_notes?: string[]; tools?: Step[]; timeline?: TimelineItem[]; usage?: Usage;
  mode?: "answer" | "no_model"; error?: string; streaming?: boolean;
  /** the saved answer's id (sent once a live answer is saved; a loaded answer's `id` is it) and the person's thumbs */
  saved_id?: number; rating?: "good" | "bad" | null;
  /** files that were still being read, or had failed, when this answer was written */
  pending?: { id: string; filename: string; status: string }[]; failedFiles?: FailedFile[];
};
export type FailedFile = { id: string; filename: string; note: string; can_retry: boolean; retried?: boolean };
export type Conversation = { id: string; title: string; updated: number; running?: boolean };

export type SearchHit = {
  chunk_id: string; score: number; text: string; ref: number;
  citation: { source_path: string; doc_title: string; section: string; page_start: number | null; start_line: number | null; end_line: number | null };
};
export type SearchResult = { results: SearchHit[]; ms: number; abstained?: boolean; reason?: string };
/** Server paths look like `company/f_ab12cd34ef56/orders.csv`; people only need the space and the name. */
/** Section names from older chats can carry formatting from the parser (`<u>**1.2 Title**</u>`): show them as text. */
export function tidy(text: string | null | undefined): string {
  // table cells and rows become separators, so "<td>COPPER</td><td>81</td>" reads "COPPER | 81", not "COPPER81"
  return (text ?? "").replace(/<\/t[dh]\s*>/gi, " | ").replace(/<\/?[a-z][^>]*>/gi, " ").replace(/\*+/g, "").replace(/\s+/g, " ").replace(/(\|\s*)+$/, "").replace(/\s+\|(\s*\|)+/g, " |").trim();
}
export function prettyPath(path: string) {
  const clean = path.replace(/\/f_[0-9a-f]{12}\//, "/").replace(/^personal\/u_[0-9a-f]+\//, "personal/");
  const [space, ...rest] = clean.split("/");
  const name = rest.join("/") || clean;
  return { name, space: space === "company" ? "Everyone" : space === "personal" ? "My files" : "Code", full: clean };
}

export type SettingItem = {
  key: string; label: string; help: string; group: string; editable: boolean;
  kind: "text" | "secret" | "number" | "choice" | "bool";
  choices: string[]; labels: Record<string, string>; integer: boolean; reindex: boolean;
  default: unknown; lo: number | null; hi: number | null;
  set: boolean; hint?: string; source?: "saved" | "none"; value?: unknown; needed_for?: string | null;
};
export type SettingsView = { user: SettingItem[]; workspace: SettingItem[] | null; reindex_pending?: boolean };
