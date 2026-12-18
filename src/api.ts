export type Json = Record<string, any>;

let apiBase = '';
let baseResolved = false;

export function getApiBase(): string {
  return apiBase;
}

export function setApiBase(base: string) {
  apiBase = (base || '').replace(/\/+$/, '');
  baseResolved = true;
}

/** Resolve the backend URL (Tauri sidecar port or same origin behind Vite proxy). */
export async function resolveApiBase(): Promise<string> {
  if (baseResolved) return apiBase;
  try {
    const w = window as any;
    if (w.__TAURI_INTERNALS__) {
      const core = await import('@tauri-apps/api/core');
      const info: any = await core.invoke('backend_info');
      if (info?.url) {
        setApiBase(info.url);
        return apiBase;
      }
      if (info?.port) {
        setApiBase(`http://127.0.0.1:${info.port}`);
        return apiBase;
      }
    }
  } catch {
    // Not running inside Tauri or command unavailable.
  }
  const params = new URLSearchParams(window.location.search);
  const fromQuery = params.get('api');
  if (fromQuery) {
    setApiBase(fromQuery);
    return apiBase;
  }
  // Dev server (Vite) proxies /api and /files; production is served by FastAPI.
  setApiBase('');
  return apiBase;
}

export function apiUrl(path: string): string {
  if (!path.startsWith('/')) path = '/' + path;
  return apiBase + path;
}

export function fileUrl(path: string | null | undefined): string {
  if (!path) return '';
  if (/^https?:\/\//.test(path)) return path;
  return apiUrl(path);
}

export function wsUrl(path: string): string {
  if (apiBase) {
    return apiBase.replace(/^http/, 'ws') + path;
  }
  const proto = window.location.protocol === 'https:' ? 'wss' : 'ws';
  return `${proto}://${window.location.host}${path}`;
}

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function parseResponse(res: Response): Promise<any> {
  const text = await res.text();
  let data: any = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = { detail: text };
    }
  }
  if (!res.ok) {
    const msg =
      data?.error ||
      data?.detail ||
      (Array.isArray(data?.detail) ? data.detail.map((d: any) => d.msg || JSON.stringify(d)).join(', ') : '') ||
      `Erreur HTTP ${res.status}`;
    throw new ApiError(typeof msg === 'string' ? msg : JSON.stringify(msg), res.status);
  }
  return data;
}

export async function apiGet<T = any>(path: string): Promise<T> {
  const res = await fetch(apiUrl(path), { headers: { Accept: 'application/json' } });
  return parseResponse(res);
}

export async function apiPost<T = any>(path: string, body?: any): Promise<T> {
  const res = await fetch(apiUrl(path), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
    body: JSON.stringify(body ?? {}),
  });
  return parseResponse(res);
}

export async function apiPatch<T = any>(path: string, body?: any): Promise<T> {
  const res = await fetch(apiUrl(path), {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
    body: JSON.stringify(body ?? {}),
  });
  return parseResponse(res);
}

export async function apiDelete<T = any>(path: string): Promise<T> {
  const res = await fetch(apiUrl(path), { method: 'DELETE', headers: { Accept: 'application/json' } });
  return parseResponse(res);
}

export async function apiPostForm<T = any>(path: string, form: FormData, method = 'POST'): Promise<T> {
  const res = await fetch(apiUrl(path), { method, body: form, headers: { Accept: 'application/json' } });
  return parseResponse(res);
}

export async function apiUpload<T = any>(path: string, file: File, field = 'file', extra?: Record<string, string>): Promise<T> {
  const form = new FormData();
  form.append(field, file);
  if (extra) {
    for (const [k, v] of Object.entries(extra)) form.append(k, v);
  }
  return apiPostForm<T>(path, form);
}

export interface Job {
  id: string;
  type: string;
  title: string;
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
  progress: number;
  message: string;
  result: Json | null;
  error: string | null;
  logs?: string[];
  logs_count?: number;
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  meta?: Json;
}

export function isJobActive(job: Job | null | undefined): boolean {
  return !!job && (job.status === 'queued' || job.status === 'running');
}

export async function getJob(jobId: string, logs = 400): Promise<Job> {
  const data = await apiGet(`/api/jobs/${jobId}?logs=${logs}`);
  return data.job as Job;
}

export async function cancelJob(jobId: string): Promise<void> {
  await apiPost(`/api/jobs/${jobId}/cancel`);
}

/** Poll a job until completion, calling onUpdate at each tick. */
export async function watchJob(
  jobId: string,
  onUpdate?: (job: Job) => void,
  options?: { interval?: number; logs?: number; signal?: { aborted: boolean } },
): Promise<Job> {
  const interval = options?.interval ?? 700;
  const logs = options?.logs ?? 300;
  let job = await getJob(jobId, logs);
  onUpdate?.(job);
  while (isJobActive(job) && !options?.signal?.aborted) {
    await new Promise((r) => setTimeout(r, interval));
    if (options?.signal?.aborted) break;
    job = await getJob(jobId, logs);
    onUpdate?.(job);
  }
  return job;
}

export function errorMessage(err: any): string {
  if (!err) return 'Erreur inconnue';
  if (typeof err === 'string') return err;
  if (err instanceof ApiError) return err.message;
  if (err.message) return err.message;
  return String(err);
}

export const AUDIO_ACCEPT = '.wav,.mp3,.flac,.ogg,.m4a,.aac,.opus,.wma,.webm,video/*,audio/*';
