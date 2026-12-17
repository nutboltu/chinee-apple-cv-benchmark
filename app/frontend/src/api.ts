// Typed client for the detection API. Same origin only: no CORS, no hard-coded host.

export type Season = "wet" | "dry";

export interface ModelCard {
  thresh: number;
  tiles: number;
  paper_held_out: string;
  trained: string;
}

export interface ModelsResponse {
  device: string;
  backbone: string;
  models: Record<Season, ModelCard>;
}

export interface Plant {
  id: number;
  cells: number;
  area_px: number;
  area_pct: number;
  centre_x: number;
  centre_y: number;
  bbox: [number, number, number, number];
  mean_score: number;
}

export interface Detection {
  season: Season;
  threshold: number;
  min_size: number;
  width: number;
  height: number;
  tiles: number;
  seconds: number;
  coverage_pct: number;
  count: number;
  plants: Plant[];
  overlay: string;
  probability: string;
}

export interface Me {
  email: string | null;
  auth: "api_key" | "easyauth";
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

const KEY_STORE = "chinee-key";
export const getKey = () => sessionStorage.getItem(KEY_STORE) ?? "";
export const setKey = (k: string) => sessionStorage.setItem(KEY_STORE, k.trim());

async function call<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  const key = getKey();
  if (key) headers.set("X-API-Key", key);
  const r = await fetch(path, { ...init, headers, credentials: "same-origin" });
  const body = await r.json().catch(() => ({}));
  if (!r.ok) {
    const detail = typeof body.detail === "string" ? body.detail : `request failed (${r.status})`;
    throw new ApiError(r.status, detail);
  }
  return body as T;
}

export const health = () => call<{ status: string }>("/v1/health");
export const me = () => call<Me>("/v1/me");
export const models = () => call<ModelsResponse>("/v1/models");

export function detect(file: File, season: Season, threshold: number, minSize: number) {
  const fd = new FormData();
  fd.append("image", file);
  fd.append("season", season);
  fd.append("threshold", String(threshold));
  fd.append("min_size", String(minSize));
  return call<Detection>("/v1/detect", { method: "POST", body: fd });
}

/** Wait until the model is loaded. On a scaled-to-zero GPU this covers the cold start. */
export async function waitUntilReady(onTick: (secs: number) => void, timeoutS = 300) {
  const t0 = Date.now();
  for (;;) {
    try {
      if ((await health()).status === "ok") return;
    } catch {
      /* replica still starting: the platform answers with an error until it is up */
    }
    const secs = Math.round((Date.now() - t0) / 1000);
    if (secs > timeoutS) throw new ApiError(503, "The detection service did not start. Try again in a minute.");
    onTick(secs);
    await new Promise((r) => setTimeout(r, 3000));
  }
}
