import type { Region } from "./passage";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

const DEVICE_ID_KEY = "device_id";
const DEVICE_TOKEN_KEY = "device_token";

export interface DeviceSession {
  deviceId: string;
  deviceToken: string;
}

export interface Source {
  id: number;
  text: string;
  score: number | null;
  file_name: string | null;
  page: number | null;
  doc_id?: string | null;
  /** The whole excerpt, when text is a shortened preview. */
  passage?: string | null;
  figure_id?: string | null;
  kind?: "text" | "figure";
  /** Thumbnail data URL when the source is an image or chart. */
  image?: string | null;
}

export interface HistoryTurn {
  role: "user" | "assistant";
  content: string;
}

export interface Comparison {
  /** Names of the two documents, in the order of the table's columns. */
  documents: string[];
  /** What the comparison leaves out, if anything. */
  note: string | null;
}

export interface ChatResponse {
  text: string;
  thought_process?: string | null;
  sources?: Source[];
  /** The model that wrote the answer. Null for fixed replies, missing on older servers. */
  model_id?: string | null;
  comparison?: Comparison;
  tokens_used_this_turn: number;
  tokens_used_total?: number;
  token_limit?: number;
}

export interface IndexedDocument {
  doc_id: string;
  file_name: string;
  chunks: number;
  created_at: number;
  /** Set when something was left out, such as images that couldn't be read. */
  note?: string | null;
  /** Written after the upload. Missing when the free allowance was used up. */
  summary?: string | null;
  /** Questions the document can answer, in its own language. */
  questions?: string[];
}

export interface UploadJob {
  job_id: string;
  status: "queued" | "processing" | "done" | "failed";
  filename: string;
  detail: string | null;
  document: IndexedDocument | null;
}

export interface UploadResult {
  status: "done" | "duplicate";
  document: IndexedDocument;
}

export interface ClearResponse {
  status: string;
}

export interface UsageResponse {
  tokens_used: number;
  token_limit: number;
}

export class ApiError extends Error {
  status: number;
  requestId?: string;
  /** Seconds to wait, when the server sent Retry-After. */
  retryAfter?: number;

  constructor(message: string, status: number, requestId?: string, retryAfter?: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.requestId = requestId;
    this.retryAfter = retryAfter;
  }
}

/** Read an error body safely; proxies can return HTML or nothing at all. */
async function toApiError(response: Response): Promise<ApiError> {
  let detail = "";
  let requestId = response.headers.get("X-Request-ID") ?? undefined;
  try {
    const body = await response.json();
    if (typeof body?.detail === "string") detail = body.detail;
    if (typeof body?.request_id === "string") requestId = body.request_id;
  } catch {
    // Non-JSON error body.
  }
  if (!detail) {
    detail =
      response.status === 429
        ? "You're sending requests too quickly. Please wait a moment and try again."
        : `Request failed (HTTP ${response.status}).`;
  }
  const retryAfter = Number(response.headers.get("Retry-After")) || undefined;
  return new ApiError(detail, response.status, requestId, retryAfter);
}

// ---------------------------------------------------------------------------
// Device session: the server issues a device id plus a signed token. Both are
// sent on every request so nobody can use another device's documents.
// ---------------------------------------------------------------------------

let sessionPromise: Promise<DeviceSession> | null = null;

function readStoredSession(): DeviceSession | null {
  if (typeof window === "undefined") return null;
  const deviceId = localStorage.getItem(DEVICE_ID_KEY);
  const deviceToken = localStorage.getItem(DEVICE_TOKEN_KEY);
  return deviceId && deviceToken ? { deviceId, deviceToken } : null;
}

async function createSession(): Promise<DeviceSession> {
  const response = await fetch(`${API_BASE}/api/session`, { method: "POST" });
  if (!response.ok) throw await toApiError(response);
  const body = await response.json();
  const session = { deviceId: body.device_id as string, deviceToken: body.device_token as string };
  localStorage.setItem(DEVICE_ID_KEY, session.deviceId);
  localStorage.setItem(DEVICE_TOKEN_KEY, session.deviceToken);
  return session;
}

export function getDeviceSession(): Promise<DeviceSession> {
  const stored = readStoredSession();
  if (stored) return Promise.resolve(stored);
  if (!sessionPromise) {
    sessionPromise = createSession().finally(() => {
      sessionPromise = null;
    });
  }
  return sessionPromise;
}

function forgetSession() {
  localStorage.removeItem(DEVICE_ID_KEY);
  localStorage.removeItem(DEVICE_TOKEN_KEY);
}

/** fetch with device headers; renews the session once if the server rejects it. */
async function deviceFetch(path: string, init: RequestInit = {}, retry = true): Promise<Response> {
  const session = await getDeviceSession();
  const headers = new Headers(init.headers);
  headers.set("X-Device-Id", session.deviceId);
  headers.set("X-Device-Token", session.deviceToken);

  const response = await fetch(`${API_BASE}${path}`, { ...init, headers });
  if (response.status === 401 && retry) {
    // Old unsigned id, or the server's secret changed. Get a new session.
    forgetSession();
    return deviceFetch(path, init, false);
  }
  if (!response.ok) throw await toApiError(response);
  return response;
}

export async function sendChatMessage(
  message: string,
  modelId: string,
  useRag: boolean,
  history: HistoryTurn[] = []
): Promise<ChatResponse> {
  const response = await deviceFetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, model_id: modelId, use_rag: useRag, history }),
  });
  return response.json();
}

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

/**
 * Upload a file and wait until it's parsed and indexed. The server answers
 * right away with a job id; parsing runs in the background and we poll it.
 */
export interface StreamHandlers {
  onSources?: (sources: Source[]) => void;
  onThought?: (text: string) => void;
  onDelta?: (text: string) => void;
}

/**
 * Stream a chat answer over server-sent events. Calls the handlers as text
 * arrives and resolves with the final answer (same shape as sendChatMessage).
 */
export async function streamChatMessage(
  message: string,
  modelId: string,
  useRag: boolean,
  history: HistoryTurn[],
  handlers: StreamHandlers = {},
  signal?: AbortSignal,
  /** Ids of two documents to compare. */
  compare?: [string, string]
): Promise<ChatResponse> {
  const response = await deviceFetch("/api/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify({ message, model_id: modelId, use_rag: useRag, history, compare }),
    signal,
  });
  if (!response.body) throw new ApiError("Streaming isn't supported by this browser.", 0);

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let final: ChatResponse | null = null;

  const handle = (block: string) => {
    let event = "message";
    const data: string[] = [];
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
    }
    if (!data.length) return;
    const payload = JSON.parse(data.join("\n"));
    if (event === "sources") handlers.onSources?.(payload);
    else if (event === "thought") handlers.onThought?.(payload.text);
    else if (event === "delta") handlers.onDelta?.(payload.text);
    else if (event === "done") final = payload;
    else if (event === "error") throw new ApiError(payload.detail, payload.status, payload.request_id);
  };

  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let index: number;
    while ((index = buffer.indexOf("\n\n")) !== -1) {
      handle(buffer.slice(0, index));
      buffer = buffer.slice(index + 2);
    }
  }
  if (buffer.trim()) handle(buffer);
  if (!final) throw new ApiError("The answer was cut off. Please try again.", 0);
  return final;
}

export interface ModelsResponse {
  models: string[];
  default: string;
  /** Longest voice question in seconds. Null (or missing on older servers) hides the mic. */
  voice_max_seconds?: number | null;
}

export async function getModels(): Promise<ModelsResponse> {
  const response = await fetch(`${API_BASE}/api/models`);
  if (!response.ok) throw await toApiError(response);
  return response.json();
}

/** Turn a short recording into text. Resolves with "" when no speech was heard. */
export async function transcribeAudio(audio: Blob): Promise<string> {
  const formData = new FormData();
  formData.append("file", audio, "voice");
  const response = await deviceFetch("/api/transcribe", { method: "POST", body: formData });
  return (await response.json()).text;
}

/** True when the API is up and ready to answer. */
export async function checkReady(): Promise<boolean> {
  try {
    const response = await fetch(`${API_BASE}/ready`, { cache: "no-store" });
    return response.ok;
  } catch {
    return false;
  }
}

export async function uploadDocument(
  file: File,
  onStatus?: (status: UploadJob["status"], detail?: string | null) => void
): Promise<UploadResult> {
  const formData = new FormData();
  formData.append("file", file);
  const response = await deviceFetch("/api/upload", { method: "POST", body: formData });
  const body = await response.json();
  if (body.status === "duplicate") return { status: "duplicate", document: body.document };

  const jobId: string = body.job_id;
  onStatus?.("queued");
  const deadline = Date.now() + 10 * 60 * 1000;
  let delay = 1000;
  while (Date.now() < deadline) {
    await sleep(delay);
    delay = Math.min(delay * 1.5, 5000);
    const job: UploadJob = await (await deviceFetch(`/api/upload/${jobId}`, { method: "GET" })).json();
    onStatus?.(job.status, job.detail);
    if (job.status === "done" && job.document) return { status: "done", document: job.document };
    if (job.status === "failed") throw new ApiError(job.detail ?? "Upload failed.", 422);
  }
  throw new ApiError("Processing is taking too long. Please try again later.", 504);
}

export async function listDocuments(): Promise<IndexedDocument[]> {
  const response = await deviceFetch("/api/documents", { method: "GET" });
  return (await response.json()).documents;
}

/** The original PDF. Fails with status 404 if the server doesn't have it. */
export async function getDocumentFile(docId: string): Promise<ArrayBuffer> {
  const response = await deviceFetch(`/api/documents/${encodeURIComponent(docId)}/file`, { method: "GET" });
  return response.arrayBuffer();
}

export async function getPageRegions(docId: string, page: number): Promise<Region[]> {
  const response = await deviceFetch(`/api/documents/${encodeURIComponent(docId)}/pages/${page}/regions`, { method: "GET" });
  return (await response.json()).regions;
}

export async function deleteDocument(docId: string): Promise<void> {
  await deviceFetch(`/api/documents/${encodeURIComponent(docId)}`, { method: "DELETE" });
}

export async function clearKnowledgeBase(): Promise<ClearResponse> {
  const response = await deviceFetch("/api/clear", { method: "POST" });
  return response.json();
}

export async function getUsage(): Promise<UsageResponse> {
  const response = await deviceFetch("/api/usage", { method: "GET" });
  return response.json();
}
