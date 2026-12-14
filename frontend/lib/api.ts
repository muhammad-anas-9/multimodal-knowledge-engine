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
}

export interface HistoryTurn {
  role: "user" | "assistant";
  content: string;
}

export interface ChatResponse {
  text: string;
  thought_process?: string | null;
  sources?: Source[];
  tokens_used_this_turn: number;
  tokens_used_total?: number;
  token_limit?: number;
}

export interface UploadResponse {
  status: string;
  filename: string;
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

  constructor(message: string, status: number, requestId?: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.requestId = requestId;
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
  return new ApiError(detail, response.status, requestId);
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

export async function uploadDocument(file: File): Promise<UploadResponse> {
  const formData = new FormData();
  formData.append("file", file);
  const response = await deviceFetch("/api/upload", { method: "POST", body: formData });
  return response.json();
}

export async function clearKnowledgeBase(): Promise<ClearResponse> {
  const response = await deviceFetch("/api/clear", { method: "POST" });
  return response.json();
}

export async function getUsage(): Promise<UsageResponse> {
  const response = await deviceFetch("/api/usage", { method: "GET" });
  return response.json();
}
