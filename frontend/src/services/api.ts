import type { ModelInfo, PredictionResponse, RagRequest, RagResponse, SampleReading, Telemetry } from '@/features/diagnostics/model';
export function resolveBaseUrl(stored: string | null, env: string | undefined, isDevelopment = import.meta.env.DEV): string {
 const saved = stored?.trim();
 const configured = env?.trim();
 const normalized = configured?.replace(/\/+$/, '');
 const savedUrl = saved?.replace(/\/+$/, '');
 const localBackendUrls = ['http://localhost:8000', 'http://127.0.0.1:8000'];
 if (isDevelopment && (!savedUrl || localBackendUrls.includes(savedUrl)) && (!normalized || localBackendUrls.includes(normalized))) return '';
 if (savedUrl) return savedUrl;
 return normalized || 'http://localhost:8000';
}
export function getBaseUrl(): string { return resolveBaseUrl(typeof window === 'undefined' ? null : localStorage.getItem('API_BASE_URL'), import.meta.env['VITE_API_BASE_URL']); }
export function saveBaseUrl(value: string) {
 const trimmed = value.trim();
 if (!trimmed) { localStorage.removeItem('API_BASE_URL'); return; }
 const url = new URL(trimmed);
 if (!['http:', 'https:'].includes(url.protocol)) throw new Error('URL');
 localStorage.setItem('API_BASE_URL', trimmed.replace(/\/+$/, ''));
}
export class ApiError extends Error { constructor(public kind: 'http' | 'network' | 'timeout' | 'format', message: string) { super(message); } }
export function parseDetail(detail: unknown): string {
 if (typeof detail === 'string') return detail;
 if (Array.isArray(detail)) return detail.map(item => { if (!item || typeof item !== 'object') return String(item); const row = item as Record<string, unknown>; const field = Array.isArray(row['loc']) ? row['loc'].filter(x => x !== 'body').join('.') : ''; return `${field ? field + ': ' : ''}${String(row['msg'] ?? 'Invalid value')}`; }).join('\n');
 return '';
}
async function request(path: string, body?: unknown, timeout = 30000, expectedStatus?: number): Promise<unknown> {
 const controller = new AbortController(); const timer = setTimeout(() => controller.abort(), timeout);
 try {
  const response = await fetch(getBaseUrl() + path, { signal: controller.signal, ...(body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }) });
  const raw = await response.text(); let data: unknown;
  try { data = JSON.parse(raw); } catch { throw new ApiError(response.ok ? 'format' : 'http', `HTTP ${response.status}`); }
  if (!response.ok || (expectedStatus !== undefined && response.status !== expectedStatus)) { const detail = data && typeof data === 'object' ? parseDetail((data as Record<string, unknown>)['detail']) : ''; throw new ApiError('http', `HTTP ${response.status}${detail ? '\n' + detail : ''}`); }
  return data;
 } catch (error) { if (error instanceof ApiError) throw error; if (controller.signal.aborted) throw new ApiError('timeout', 'Timeout'); throw new ApiError('network', 'Network'); }
 finally { clearTimeout(timer); }
}
export async function testHealth(): Promise<void> { const data = await request('/api/health', undefined, 5000, 200); if (!data || typeof data !== 'object' || (data as Record<string, unknown>)['status'] !== 'ok') throw new ApiError('format', 'Health'); }
export async function predict(body: Telemetry): Promise<PredictionResponse> {
 const data = await request('/api/predict', body) as Partial<PredictionResponse> | null;
 if (!data || typeof data.predicted_class !== 'string' || !Number.isFinite(data.confidence) || !data.probabilities || typeof data.probabilities !== 'object' || Array.isArray(data.probabilities) || !Object.values(data.probabilities).every(x => typeof x === 'number' && Number.isFinite(x)) || !Array.isArray(data.anomalous_features) || !data.anomalous_features.every(x => typeof x === 'string') || (data.warnings !== undefined && (!Array.isArray(data.warnings) || !data.warnings.every(x => typeof x === 'string')))) throw new ApiError('format', 'Prediction');
 return data as PredictionResponse;
}
export async function getModelInfo(): Promise<ModelInfo> {
 const data = await request('/api/model', undefined, 5000) as Partial<ModelInfo> | null;
 if (!data || typeof data.model_name !== 'string' || typeof data.version !== 'string' || !Array.isArray(data.features) || !data.metrics || typeof data.metrics !== 'object' || !data.ignored_inputs || typeof data.ignored_inputs !== 'object') throw new ApiError('format', 'Model');
 return data as ModelInfo;
}
export async function getRandomSample(label?: string): Promise<SampleReading> {
 const data = await request('/api/samples/random' + (label ? `?label=${encodeURIComponent(label)}` : ''), undefined, 5000) as Partial<SampleReading> | null;
 if (!data || typeof data.label !== 'string' || !data.reading || typeof data.reading !== 'object' || Array.isArray(data.reading)) throw new ApiError('format', 'Sample');
 return data as SampleReading;
}
export async function queryRag(body: RagRequest): Promise<RagResponse> {
 const data = await request('/api/rag/query', body) as Partial<RagResponse> | null;
 if (!data || typeof data.answer !== 'string' || !Array.isArray(data.sources) || !data.sources.every(x => x && typeof x.document === 'string' && typeof x.section === 'string' && typeof x.excerpt === 'string')) throw new ApiError('format', 'RAG');
 return data as RagResponse;
}
