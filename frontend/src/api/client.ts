/**
 * FastAPI REST client for AeroTwin PINN inference and workspace endpoints.
 * Preserves existing scaffold while exposing typed inference helpers for
 * /health, /model/info, /experiments, /predict, /predict/grid, and /simulate.
 */

const DEFAULT_API_BASE = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000';

export class ApiClientError extends Error {
  status: number;
  code?: string;

  constructor(message: string, status: number, code?: string) {
    super(message);
    this.name = 'ApiClientError';
    this.status = status;
    this.code = code;
  }
}

export interface PredictPointsPayload {
  x: number[];
  y: number[];
  t: number[];
  experiment_id?: string;
}

export interface PredictPointsResponse {
  experiment_id: string;
  units: 'K';
  count: number;
  temperature_k: number[];
  inference_ms: number;
  device: string;
}

export interface PredictGridPayload {
  nx: number;
  ny: number;
  time_sec: number;
  x_min?: number;
  x_max?: number;
  y_min?: number;
  y_max?: number;
  experiment_id?: string;
}

export interface PredictGridResponse {
  experiment_id: string;
  units: 'K';
  time_sec: number;
  nx: number;
  ny: number;
  x_coords: number[];
  y_coords: number[];
  temperature_k: number[][];
  t_min_k: number;
  t_max_k: number;
  t_mean_k: number;
  inference_ms: number;
}

export interface SimulatePayload {
  time_steps: number[];
  nx: number;
  ny: number;
  experiment_id?: string;
}

export interface SimulateResponse {
  experiment_id: string;
  units: 'K';
  nx: number;
  ny: number;
  total_inference_ms: number;
  frames: Array<{
    time_sec: number;
    t_min_k: number;
    t_max_k: number;
    t_mean_k: number;
    temperature_k: number[][];
  }>;
}

export async function apiRequest<T>(
  path: string,
  options: RequestInit = {},
  baseUrl = DEFAULT_API_BASE,
  timeoutMs = 10000,
): Promise<T> {
  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => controller.abort(), timeoutMs);

  let response: Response;
  try {
    response = await fetch(`${baseUrl}${path}`, {
      ...options,
      signal: options.signal ?? controller.signal,
      headers: {
        'Content-Type': 'application/json',
        ...options.headers,
      },
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new ApiClientError(`Request timed out after ${timeoutMs}ms (${path})`, 408, 'TIMEOUT');
    }
    throw err;
  } finally {
    window.clearTimeout(timeoutId);
  }

  if (!response.ok) {
    let errorMsg = `Request failed (${response.status})`;
    let errorCode: string | undefined;
    try {
      const body = await response.json();
      if (body?.error?.message) {
        errorMsg = body.error.message;
        errorCode = body.error.code;
      } else if (body?.detail) {
        errorMsg = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
      }
    } catch {
      // Ignore JSON parse error on non-JSON error responses
    }
    throw new ApiClientError(errorMsg, response.status, errorCode);
  }

  return response.json() as Promise<T>;
}

export const aeroApi = {
  getHealth: () => apiRequest<{ status: string; device: string; model_loaded: boolean; active_experiment_id: string | null }>('/health'),
  getModelInfo: (experimentId?: string) =>
    apiRequest<Record<string, unknown>>(experimentId ? `/model/info?experiment_id=${encodeURIComponent(experimentId)}` : '/model/info'),
  listExperiments: () => apiRequest<{ active_experiment_id: string | null; count: number; experiments: unknown[] }>('/experiments'),
  listGeometries: () => apiRequest<{ count: number; geometries: unknown[] }>('/geometries'),
  predictPoints: (payload: PredictPointsPayload) =>
    apiRequest<PredictPointsResponse>('/predict', { method: 'POST', body: JSON.stringify(payload) }),
  predictGrid: (payload: PredictGridPayload) =>
    apiRequest<PredictGridResponse>('/predict/grid', { method: 'POST', body: JSON.stringify(payload) }),
  simulateSequence: (payload: SimulatePayload) =>
    apiRequest<SimulateResponse>('/simulate', { method: 'POST', body: JSON.stringify(payload) }),
};
