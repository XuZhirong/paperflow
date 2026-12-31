import type { Env } from "./types";

export const privateHeaders = {
  "Cache-Control": "private, no-store",
  "X-Content-Type-Options": "nosniff",
};

function originHeaders(request: Request, env: Env): Headers {
  const headers = new Headers({ ...privateHeaders, Vary: "Origin" });
  const origin = request.headers.get("Origin");
  const configured = env.ALLOWED_ORIGINS ?? env.ALLOWED_PUBLIC_ORIGIN ?? "";
  if (origin && origin !== "*" && origin !== "null" &&
      configured.split(",").some((entry) => entry.trim() === origin)) {
    headers.set("Access-Control-Allow-Origin", origin);
  }
  return headers;
}

export function previewHeaders(request: Request, env: Env): Headers {
  const headers = originHeaders(request, env);
  headers.set("Access-Control-Expose-Headers", "Accept-Ranges, Content-Range, Content-Length, ETag");
  headers.set("Referrer-Policy", "no-referrer");
  if (request.method === "OPTIONS") {
    headers.set("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS");
    headers.set("Access-Control-Allow-Headers", "Range, If-None-Match");
  }
  return headers;
}

export function submissionHeaders(request: Request, env: Env): Headers {
  const headers = originHeaders(request, env);
  if (request.method === "OPTIONS") {
    headers.set("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    headers.set("Access-Control-Allow-Headers", "Authorization, Content-Type, X-Submission-Token");
    headers.set("Access-Control-Max-Age", "86400");
  }
  return headers;
}
