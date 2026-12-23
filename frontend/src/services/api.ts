import axios, { AxiosError } from "axios";
import type {
  AnalysisListResponse,
  AnalysisResponse,
  HealthResponse,
  ModelsStatusResponse,
} from "../types/api";

const rawApiBase = (import.meta.env.VITE_API_BASE_URL as string | undefined)
  ?.trim()
  .replace(/\/+$/, "");

if (import.meta.env.PROD && !rawApiBase) {
  console.warn(
    "VITE_API_BASE_URL is not configured for production; defaulting to http://127.0.0.1:8000."
  );
}

export const API_BASE_URL = rawApiBase || "http://127.0.0.1:8000";

const client = axios.create({
  baseURL: API_BASE_URL,
  timeout: 60000,
});

export function extractApiError(err: unknown): string {
  if (axios.isAxiosError(err)) {
    const axiosErr = err as AxiosError<{ error?: { message?: string }; detail?: string }>;
    if (axiosErr.response?.data?.error?.message) {
      return axiosErr.response.data.error.message;
    }
    if (typeof axiosErr.response?.data?.detail === "string") {
      return axiosErr.response.data.detail;
    }
    if (axiosErr.code === "ERR_NETWORK" || !axiosErr.response) {
      return `Unable to reach PIXELTRACE backend at ${API_BASE_URL}. Ensure the FastAPI server is running.`;
    }
    return `Server error (${axiosErr.response.status}): ${axiosErr.message}`;
  }
  if (err instanceof Error) return err.message;
  return "An unexpected error occurred.";
}

export async function getHealth(): Promise<HealthResponse> {
  const { data } = await client.get<HealthResponse>("/api/health");
  return data;
}

export async function getModelsStatus(): Promise<ModelsStatusResponse> {
  const { data } = await client.get<ModelsStatusResponse>("/api/models/status");
  return data;
}

export async function analyzeImage(
  file: File,
  onUploadProgress?: (percent: number) => void
): Promise<AnalysisResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const { data } = await client.post<AnalysisResponse>("/api/analyze", formData, {
    headers: { "Content-Type": "multipart/form-data" },
    onUploadProgress: (evt) => {
      if (onUploadProgress && evt.total) {
        onUploadProgress(Math.round((evt.loaded * 100) / evt.total));
      }
    },
  });
  return data;
}

export async function getAnalysis(analysisId: string): Promise<AnalysisResponse> {
  const { data } = await client.get<AnalysisResponse>(`/api/analysis/${analysisId}`);
  return data;
}

export async function listAnalyses(limit = 10, offset = 0): Promise<AnalysisListResponse> {
  const { data } = await client.get<AnalysisListResponse>("/api/analysis", {
    params: { limit, offset },
  });
  return data;
}

export function getArtifactUrl(analysisId: string, artifactName: string): string {
  return `${API_BASE_URL}/api/analysis/${encodeURIComponent(analysisId)}/artifacts/${encodeURIComponent(artifactName)}`;
}

export function getReportUrl(analysisId: string): string {
  return `${API_BASE_URL}/api/analysis/${encodeURIComponent(analysisId)}/report`;
}

export async function fetchReportBlob(analysisId: string): Promise<Blob> {
  try {
    const { data } = await client.get<Blob>(`/api/analysis/${encodeURIComponent(analysisId)}/report`, {
      responseType: "blob",
    });
    return data;
  } catch (err) {
    if (axios.isAxiosError(err) && err.response?.data instanceof Blob) {
      try {
        const text = await err.response.data.text();
        const parsed = JSON.parse(text) as { error?: { message?: string } };
        if (parsed.error?.message) {
          throw new Error(parsed.error.message);
        }
      } catch (parseErr) {
        if (parseErr instanceof Error && !(parseErr instanceof SyntaxError)) {
          throw parseErr;
        }
      }
    }
    throw err;
  }
}
