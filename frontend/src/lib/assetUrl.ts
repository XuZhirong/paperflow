import { getDataBaseUrl, getPreviewBaseUrl, getPreviewParams, isPublicMode } from "./runtime";

export const PAPER_ASSET_URL_RE =
  /^\/api\/papers\/[\w-]+\/assets\/(?:[\w-][\w.-]*\/)*[\w-][\w.-]*(?:\?v=[\w-]+)?$/;

export function isAllowedPaperAssetUrl(url: string | null | undefined): url is string {
  if (!url || /[\s\\\x00-\x1f\x7f]/.test(url)) return false;
  const path = url.split(/[?#]/, 1)[0] ?? "";
  if (path.includes("..") || /\/\.(?:\/|$)/.test(path) || /%(?:25|2e|2f|5c|00)/i.test(path)) return false;
  if (!isPublicMode()) return PAPER_ASSET_URL_RE.test(url);

  const preview = getPreviewParams();
  const base = preview ? getPreviewBaseUrl(preview) : getDataBaseUrl();
  if (!base || !path.startsWith(`${base}/`) || path === `${base}/` || url.includes("#")) return false;

  const query = new URL(url).searchParams;
  return !preview || (query.getAll("preview_token").length === 1 && query.get("preview_token") === preview.token);
}

const SRCSET_DESCRIPTOR = /^\d+w$|^(?:\d+(?:\.\d+)?|\.\d+)x$/;

// Community asset paths contain no commas. Reject malformed lists as a unit.
export function mapPaperSrcset(value: string, mapUrl: (url: string) => string | null): string | null {
  const candidates = value.split(",").map((candidate) => {
    const [url, descriptor, ...rest] = candidate.trim().split(/\s+/);
    const safe = url ? mapUrl(url) : null;
    if (!safe || rest.length || (descriptor && !SRCSET_DESCRIPTOR.test(descriptor))) return null;
    return descriptor ? `${safe} ${descriptor}` : safe;
  });
  return candidates.every(Boolean) ? candidates.join(", ") : null;
}
