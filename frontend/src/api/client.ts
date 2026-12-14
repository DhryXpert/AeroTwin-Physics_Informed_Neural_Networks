/**
 * FastAPI REST client scaffold aligned with docs/API_SPECIFICATION.md.
 * Currently unused in live mode until backend/ is implemented; UI pages consume
 * demo services while keeping this typed client ready for integration.
 */

const DEFAULT_API_BASE = import.meta.env.VITE_API_BASE_URL ?? '/api/v1';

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

export async function apiRequest<T>(
  path: string,
  options: RequestInit = {},
  baseUrl = DEFAULT_API_BASE,
): Promise<T> {
  const response = await fetch(`${baseUrl}${path}`, {
    headers: {
      'Content-Type': 'application/json',
      ...options.headers,
    },
    ...options,
  });

  if (!response.ok) {
    let errorMsg = `Request failed (${response.status})`;
    let errorCode: string | undefined;
    try {
      const body = await response.json();
      if (body?.error?.message) {
        errorMsg = body.error.message;
        errorCode = body.error.code;
      }
    } catch {
      // Ignore JSON parse error on non-JSON error responses
    }
    throw new ApiClientError(errorMsg, response.status, errorCode);
  }

  return response.json() as Promise<T>;
}

export const aeroApi = {
  listProjects: () => apiRequest<unknown[]>('/projects'),
  createSimulation: (payload: unknown) =>
    apiRequest<unknown>('/simulations', { method: 'POST', body: JSON.stringify(payload) }),
  launchTrainingRun: (payload: unknown) =>
    apiRequest<unknown>('/training-runs', { method: 'POST', body: JSON.stringify(payload) }),
  getTrainingStatus: (runId: string) =>
    apiRequest<unknown>(`/training-runs/${runId}/status`),
  predictField: (payload: unknown) =>
    apiRequest<unknown>('/inference/predict', { method: 'POST', body: JSON.stringify(payload) }),
};
