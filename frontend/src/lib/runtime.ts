const SAFE_HTTP_URL_RE = /^https?:\/\/[^\s<>"{}|\\^`[\]]+$/i;
const CONTROL_OR_SPACE_RE = /[\x00-\x1f\x7f\s]/;
const NUMERIC_HOST_LABEL_RE = /^(?:0[xX][0-9a-fA-F]+|\d+)$/;
const LOCAL_HOST_SUFFIXES = [
  ".localhost",
  ".local",
  ".internal",
  ".lan",
  ".home",
  ".corp",
  ".arpa",
] as const;

function isPrivateOrReservedIpv4(hostname: string): boolean {
  const parts = hostname.split(".");
  if (parts.length !== 4) return false;
  const nums: number[] = [];
  for (const part of parts) {
    if (!/^\d+$/.test(part) || (part.length > 1 && part.startsWith("0"))) {
      return true;
    }
    const val = Number(part);
    if (!Number.isInteger(val) || val < 0 || val > 255) return true;
    nums.push(val);
  }
  const [a, b, c] = nums as [number, number, number, number];
  if (a === 0 || a === 10 || a === 127 || a >= 224) return true;
  if (a === 100 && b >= 64 && b <= 127) return true;
  if (a === 169 && b === 254) return true;
  if (a === 172 && b >= 16 && b <= 31) return true;
  if (a === 192 && b === 168) return true;
  if (a === 192 && b === 0 && (c === 0 || c === 2)) return true;
  if (a === 198 && (b === 18 || b === 19)) return true;
  if (a === 198 && b === 51 && c === 100) return true;
  if (a === 203 && b === 0 && c === 113) return true;
  return false;
}

function isPublicHostname(rawHost: string): boolean {
  const hostname = rawHost.trim().replace(/\.+$/, "").toLowerCase();
  if (!hostname) return false;
  if (
    hostname === "localhost" ||
    hostname === "ip6-localhost" ||
    hostname === "ip6-loopback" ||
    LOCAL_HOST_SUFFIXES.some((suffix) => hostname.endsWith(suffix))
  ) {
    return false;
  }
  // Reject IPv6 literals (not used by any public academic/code links)
  if (hostname.startsWith("[") || hostname.includes(":")) return false;

  const labels = hostname.split(".");
  if (labels.length < 2) return false;

  if (labels.every((lbl) => NUMERIC_HOST_LABEL_RE.test(lbl))) {
    // Only allow strict canonical 4-octet decimal public IPv4
    if (labels.length !== 4) return false;
    return !isPrivateOrReservedIpv4(hostname);
  }
  return true;
}

export function isSafeHttpUrl(raw: string | null | undefined): raw is string {
  if (!raw) return false;
  const trimmed = raw.trim();
  if (
    !trimmed ||
    trimmed.length > 2048 ||
    CONTROL_OR_SPACE_RE.test(trimmed) ||
    !SAFE_HTTP_URL_RE.test(trimmed)
  ) {
    return false;
  }
  try {
    const parsed = new URL(trimmed);
    return (
      (parsed.protocol === "https:" || parsed.protocol === "http:") &&
      !parsed.username &&
      !parsed.password &&
      isPublicHostname(parsed.hostname)
    );
  } catch {
    return false;
  }
}

export const appMode = (): "local" | "public" =>
  import.meta.env.VITE_APP_MODE === "public" ? "public" : "local";

export const isPublicMode = () => appMode() === "public";

export function readLocalValue(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

export function writeLocalValue(key: string, value: string | null): boolean {
  try {
    if (value === null) localStorage.removeItem(key);
    else localStorage.setItem(key, value);
    return true;
  } catch {
    return false;
  }
}

export function normalizePublicSource(raw: string | null | undefined): string | null {
  if (!isSafeHttpUrl(raw) || /[?#]/.test(raw) || /%(?:25|2e|2f|5c)/i.test(raw) ||
      /\/(?:\.{1,2})(?:\/|$)/.test(raw)) return null;
  const url = new URL(raw.trim());
  return url.protocol === "https:" ? url.href.replace(/\/+$/, "") : null;
}

const CUSTOM_SOURCE_KEY = "pf_custom_source_url";
let sessionSource: string | null | undefined;

export const getOfficialDataUrl = () =>
  normalizePublicSource(import.meta.env.VITE_PUBLIC_DATA_URL ?? "https://paperflow-cdn.nowlab.app/published") ?? "";
export const getGatewayUrl = () =>
  normalizePublicSource(import.meta.env.VITE_SUBMIT_GATEWAY_URL ?? "https://paperflow-api.nowlab.app") ?? "";
export const getCustomSource = () => sessionSource !== undefined
  ? sessionSource
  : normalizePublicSource(readLocalValue(CUSTOM_SOURCE_KEY));
export const getDataBaseUrl = () => getCustomSource() ?? getOfficialDataUrl();

export function setCustomSource(raw: string | null): void {
  const url = raw?.trim() ? normalizePublicSource(raw) : null;
  if (raw?.trim() && !url) throw new Error("请输入公网 HTTPS 数据源地址");
  sessionSource = writeLocalValue(CUSTOM_SOURCE_KEY, url) ? undefined : url;
}

export function isGithubLogin(value: unknown): value is string {
  return typeof value === "string" && value.length <= 39 && /^[a-z0-9]+(?:-[a-z0-9]+)*$/i.test(value);
}

function repoSlug(value: unknown): string | null {
  if (typeof value !== "string") return null;
  const slug = value.trim().replace(/^https:\/\/github\.com\//i, "").replace(/\/+$/, "").replace(/\.git$/i, "");
  const [owner, repo, ...rest] = slug.split("/");
  if (!isGithubLogin(owner) || !repo || rest.length || !/^[\w.-]+$/.test(repo) || repo === "." || repo === "..") return null;
  return slug;
}

export const getGithubRepo = () => repoSlug(import.meta.env.VITE_GITHUB_REPO) ?? "chiron-xu/paperflow";

export function getPreviewParams(search = globalThis.location?.search ?? "") {
  const params = new URLSearchParams(search);
  const pr = params.get("preview_pr");
  const token = params.get("preview_token");
  return params.getAll("preview_pr").length === 1 && params.getAll("preview_token").length === 1 &&
    pr && /^[1-9]\d{0,14}$/.test(pr) && token && /^[a-zA-Z0-9._~-]{1,256}$/.test(token)
    ? { pr, token }
    : null;
}

export function getPreviewBaseUrl(preview = getPreviewParams()): string {
  const gateway = getGatewayUrl();
  return preview && gateway ? `${gateway}/preview/pr/${preview.pr}` : "";
}
