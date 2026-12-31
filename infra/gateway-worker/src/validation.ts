import { HttpError } from "./types";
import type { PreviewIndex, SubmissionManifest, UploadFile } from "./types";

export const SLUG = /^(?:arxiv_[a-z0-9._-]+|doi_[a-f0-9]{16})$/;
export const REVISION = /^[a-f0-9]{12}$/;
export const LOGIN = /^[a-z\d]+(?:-[a-z\d]+)*$/i;
const ARXIV = /^arxiv:(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Za-z]{2})?\/\d{7})$/;
const DOI = /^doi:10\.\d{4,9}\/[^\s<>"{}|\\^\x60\u0000-\u001f\u007f-\u009f]+$/u;
const SHA256 = /^[a-f0-9]{64}$/;
const STAGING_ID = /^(?:_anon|[a-z\d]+(?:-[a-z\d]+)*)\/[a-f\d]{8}-[a-f\d]{4}-4[a-f\d]{3}-[89ab][a-f\d]{3}-[a-f\d]{12}$/;
const ASSET = /^assets\/[A-Za-z0-9_][A-Za-z0-9._-]*\.(webp|png|jpg|jpeg|svg)$/;
const MAX_FILE_BYTES = 150 * 1024 * 1024;
const MAX_BUNDLE_BYTES = 250 * 1024 * 1024;
const MAX_JSON_BYTES = 256 * 1024;

const MEDIA_TYPES: Readonly<Record<string, string>> = {
  webp: "image/webp",
  png: "image/png",
  jpg: "image/jpeg",
  jpeg: "image/jpeg",
  svg: "image/svg+xml",
};

export function record(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function isLogin(value: unknown): value is string {
  return typeof value === "string" && value.length <= 39 && LOGIN.test(value);
}

export function isSlug(value: unknown): value is string {
  return typeof value === "string" && value.length <= 200 && SLUG.test(value) && !value.includes("..");
}

function isStagingId(value: unknown): value is string {
  return typeof value === "string" && value.length <= 76 && STAGING_ID.test(value);
}

export function fileType(path: string): string | undefined {
  if (path === "bundle.json") return "application/json";
  if (path === "origin.pdf" || path === "dual.pdf") return "application/pdf";
  if (path.length > 262 || path.includes("..")) return undefined;
  const match = ASSET.exec(path);
  return match?.[1] ? MEDIA_TYPES[match[1]] : undefined;
}

export function isInternalKey(key: string): boolean {
  const segments = key.split("/");
  return segments.length > 1 && (segments[0] === "staging" || segments[0] === "preview-index") &&
    !key.includes("..") && !/[\\%\u0000-\u001f\u007f-\u009f]/u.test(key) &&
    segments.every((segment) => segment !== "" && segment !== ".");
}

export function hex(bytes: ArrayBuffer): string {
  return Array.from(new Uint8Array(bytes), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

async function matchesSlug(canonicalKey: unknown, slug: string): Promise<boolean> {
  if (typeof canonicalKey !== "string" || canonicalKey.length > 2048) return false;
  if (ARXIV.test(canonicalKey)) {
    const id = canonicalKey.slice(6).toLowerCase();
    return slug === `arxiv_${id.replace("/", "__")}`;
  }
  if (!DOI.test(canonicalKey)) return false;
  const doi = canonicalKey.slice(4).toLowerCase();
  const hash = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(doi));
  return slug === `doi_${hex(hash).slice(0, 16)}`;
}

function validateFiles(value: unknown) {
  if (!Array.isArray(value) || value.length === 0 || value.length > 300) {
    throw new HttpError(400, "files must contain 1 to 300 entries");
  }
  const lowerPaths = new Set<string>();
  const files: UploadFile[] = [];
  let totalBytes = 0;
  for (const file of value) {
    if (!record(file) || typeof file.path !== "string" || typeof file.size !== "number" ||
        typeof file.content_type !== "string" || typeof file.sha256 !== "string" ||
        fileType(file.path) !== file.content_type || !SHA256.test(file.sha256) ||
        !Number.isSafeInteger(file.size) || file.size <= 0 || file.size > MAX_FILE_BYTES) {
      throw new HttpError(400, "invalid or duplicate file entry");
    }
    const lowerPath = file.path.toLowerCase();
    if (lowerPaths.has(lowerPath)) {
      throw new HttpError(400, "invalid or duplicate file entry");
    }
    lowerPaths.add(lowerPath);
    totalBytes += file.size;
    files.push({ path: file.path, size: file.size, sha256: file.sha256, content_type: file.content_type });
  }
  const [first, ...remaining] = files;
  if (!first || !lowerPaths.has("bundle.json") || totalBytes > MAX_BUNDLE_BYTES) {
    throw new HttpError(400, "bundle.json is required and total size must be at most 250 MiB");
  }
  const validated: [UploadFile, ...UploadFile[]] = [first, ...remaining];
  return { files: validated, totalBytes };
}

export async function validatePresign(value: unknown) {
  if (!record(value) || !isSlug(value.slug) || !await matchesSlug(value.canonical_key, value.slug)) {
    throw new HttpError(400, "invalid canonical_key or slug");
  }
  return { ...validateFiles(value.files), slug: value.slug, pow: value.pow };
}

export async function validateSubmission(value: unknown): Promise<SubmissionManifest> {
  if (!record(value) || !isStagingId(value.staging_id) || !record(value.manifest)) {
    throw new HttpError(400, "invalid submission");
  }
  const manifest = value.manifest;
  if (manifest.staging_id !== value.staging_id || !isSlug(manifest.slug) ||
      typeof manifest.revision !== "string" || !REVISION.test(manifest.revision) ||
      !record(manifest.contributor) ||
      (manifest.contributor.github_login !== null && !isLogin(manifest.contributor.github_login))) {
    throw new HttpError(400, "invalid manifest");
  }
  if (typeof manifest.canonical_key !== "string" || !await matchesSlug(manifest.canonical_key, manifest.slug)) {
    throw new HttpError(400, "invalid manifest canonical_key");
  }
  const { files } = validateFiles(manifest.files);
  return {
    ...manifest,
    staging_id: value.staging_id,
    slug: manifest.slug,
    revision: manifest.revision,
    canonical_key: manifest.canonical_key,
    files,
    contributor: { ...manifest.contributor, github_login: manifest.contributor.github_login },
  };
}

export function validatePreviewIndex(value: unknown): PreviewIndex {
  if (!record(value) || !isStagingId(value.staging_id) || !record(value.files) ||
      !isSlug(value.slug) || typeof value.head_sha !== "string" || !/^[a-f0-9]{40}$/.test(value.head_sha)) {
    throw new HttpError(502, "invalid preview index");
  }
  const paths = Object.keys(value.files);
  const lowerPaths = new Set(paths.map((path) => path.toLowerCase()));
  if (paths.length > 300 || lowerPaths.size !== paths.length || paths.some((path) => !fileType(path))) {
    throw new HttpError(502, "invalid preview file list");
  }
  return { head_sha: value.head_sha, slug: value.slug, staging_id: value.staging_id, files: value.files };
}

export function configInteger(value: string | undefined, fallback: number, min = 1): number {
  if (value === undefined) return fallback;
  const number = Number(value);
  if (!/^\d+$/.test(value) || !Number.isSafeInteger(number) || number < min) {
    throw new HttpError(503, "invalid gateway configuration");
  }
  return number;
}

export async function readJson(message: Request | Response, status: number): Promise<unknown> {
  const error = (detail: string) => new HttpError(status === 400 && detail === "JSON body is too large" ? 413 : status, detail);
  const length = message.headers.get("Content-Length");
  if (length !== null && Number(length) > MAX_JSON_BYTES) throw error("JSON body is too large");
  if (message.body === null) throw error("missing JSON body");
  const reader = message.body.getReader();
  const decoder = new TextDecoder("utf-8", { fatal: true, ignoreBOM: false });
  let json = "";
  let bytes = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      bytes += value.byteLength;
      if (bytes > MAX_JSON_BYTES) {
        await reader.cancel();
        throw error("JSON body is too large");
      }
      json += decoder.decode(value, { stream: true });
    }
    return JSON.parse(json + decoder.decode());
  } catch (cause) {
    if (cause instanceof HttpError) throw cause;
    throw error("invalid JSON body");
  } finally {
    reader.releaseLock();
  }
}
