import { API_URL } from "@/lib/types";

export async function apiRequest<T>(path: string, method = "GET", body?: unknown): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, {
    method,
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
    cache: "no-store",
  });
  if (!response.ok) {
    const detail = await response.json().catch(() => null);
    const errors: unknown = detail?.detail;
    const message = typeof errors === "string" ? errors
      : Array.isArray(errors) ? errors.map((error: unknown) =>
        typeof error === "object" && error !== null && "msg" in error
          && typeof error.msg === "string" ? error.msg : "Invalid configuration value",
      ).join("; ") : `Backend returned ${response.status}`;
    throw new Error(message);
  }
  return response.json() as Promise<T>;
}
