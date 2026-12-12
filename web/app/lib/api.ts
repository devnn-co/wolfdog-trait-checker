// Talks to the Python API in api/main.py.

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export type ClassName = "wolf" | "northern_breed" | "other_dog";

export interface Probability {
  class: ClassName;
  label: string;
  probability: number;
}

export interface Prediction {
  top: ClassName;
  label: string;
  confidence: number;
  unsure: boolean;
  unsure_threshold: number;
  probabilities: Probability[];
  summary: string;
  disclaimer: string;
}

export interface Health {
  status: "ok" | "no_model";
  model_loaded: boolean;
  error: string | null;
  device: string;
  classes: ClassName[];
  model: { epoch: number | null; val_accuracy: number | null };
}

/** Thrown when the API can't be reached at all (not running, wrong URL). */
export class ApiUnreachableError extends Error {}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, init);
  } catch {
    throw new ApiUnreachableError(`Can't reach the model server at ${API_URL}.`);
  }
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    const detail = body && typeof body.detail === "string" ? body.detail : `Request failed (${res.status}).`;
    throw new Error(detail);
  }
  return body as T;
}

export function getHealth(): Promise<Health> {
  return request<Health>("/api/health");
}

export function predictPhoto(file: File): Promise<Prediction> {
  const form = new FormData();
  form.append("file", file);
  return request<Prediction>("/api/predict", { method: "POST", body: form });
}
