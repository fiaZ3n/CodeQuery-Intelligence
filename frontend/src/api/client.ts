import type {
  AnalyzeCodeRequest,
  AnalyzeCodeResponse,
  FeedbackRequest,
  FeedbackResponse,
  HealthResponse,
  MetricsResponse,
} from '../types/api';

const API_BASE =
  (globalThis as { __CODEQUERY_API_BASE__?: string }).__CODEQUERY_API_BASE__ ?? '/api/v1';

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
  });

  if (!response.ok) {
    let detail = `Request failed with status ${response.status}`;
    try {
      const payload = (await response.json()) as { detail?: string; message?: string };
      if (typeof payload.detail === 'string' && payload.detail.trim()) {
        detail = payload.detail;
      } else if (typeof payload.message === 'string' && payload.message.trim()) {
        detail = payload.message;
      }
    } catch {
      // Keep default status error message if body is not JSON
    }
    throw new ApiError(response.status, detail);
  }

  return (await response.json()) as T;
}

export const apiClient = {
  getHealth: () => requestJson<HealthResponse>('/health'),

  analyzeCode: (payload: AnalyzeCodeRequest) =>
    requestJson<AnalyzeCodeResponse>('/analyze-code', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getMetrics: () => requestJson<MetricsResponse>('/metrics'),

  submitFeedback: (payload: FeedbackRequest) =>
    requestJson<FeedbackResponse>('/feedback', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
};
