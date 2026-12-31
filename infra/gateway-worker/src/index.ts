import { hashJson, issueChallenge, issueSubmissionToken, requireAnonymous, verifyChallenge, verifySubmissionToken } from "./anonymous";
import { previewHeaders, privateHeaders, submissionHeaders } from "./cors";
import { bearerToken, githubUser, openSubmission } from "./githubApp";
import { matchesSecret, verifyPreviewToken } from "./hmac";
import { StagingBucket, UPLOAD_EXPIRY, streamObject } from "./s3";
import { HttpError } from "./types";
import type { Env, PreviewIndex, UploadFile } from "./types";
import {
  REVISION, configInteger, fileType, hex, isInternalKey, isSlug, readJson,
  validatePresign, validatePreviewIndex, validateSubmission,
} from "./validation";

const DAY = 86400;
const PREVIEW_INDEX_TTL = 30;
const nowSeconds = () => Math.floor(Date.now() / 1000);

function json(data: unknown, status = 200, headers: HeadersInit = privateHeaders) {
  return Response.json(data, { status, headers });
}

function requireMethod(request: Request, methods: readonly string[], headers: HeadersInit = privateHeaders) {
  if (methods.includes(request.method)) return;
  const responseHeaders = new Headers(headers);
  responseHeaders.set("Allow", methods.join(", "));
  return new Response(null, { status: 405, headers: responseHeaders });
}

async function download(slug: string, revision: string, variant: string, env: Env) {
  if (!isSlug(slug) || !REVISION.test(revision) || (variant !== "origin" && variant !== "dual")) {
    throw new HttpError(400, "invalid download path");
  }
  const base = new URL(env.PUBLIC_BUCKET_BASE_URL);
  if (base.protocol !== "https:" || base.username || base.password || base.search || base.hash) {
    throw new HttpError(503, "invalid public bucket configuration");
  }
  const upstream = await fetch(
    `${base.href.replace(/\/$/, "")}/published/${slug}/${revision}/${variant}.pdf`,
    { redirect: "manual" },
  );
  if (upstream.status === 404) throw new HttpError(404, "PDF not found");
  if (upstream.status !== 200) throw new HttpError(502, "public storage request failed");
  return streamObject(upstream, "GET", new Headers({
    "Content-Disposition": `attachment; filename="${slug}_${variant}.pdf"`,
    "Cache-Control": "public, max-age=86400",
    "X-Content-Type-Options": "nosniff",
  }), "application/pdf");
}

async function loadPreviewIndex(pr: string, url: URL, env: Env, ctx: ExecutionContext): Promise<PreviewIndex> {
  // Use the same synthetic key for every verified token for this PR.
  const key = new Request(new URL(`/__paperflow_preview_index/pr-${pr}.json`, url.origin));
  const cache = typeof caches === "undefined" ? undefined : caches.default;
  const cached = await cache?.match(key).catch(() => undefined);
  if (cached) return validatePreviewIndex(await readJson(cached, 502));

  const upstream = await new StagingBucket(env).read(`preview-index/pr-${pr}.json`, "GET");
  if (upstream.status === 404) throw new HttpError(404, "preview not found");
  if (upstream.status !== 200) throw new HttpError(502, "preview index request failed");
  const index = validatePreviewIndex(await readJson(upstream, 502));
  if (cache) {
    const entry = json(index, 200, { "Cache-Control": `public, max-age=${PREVIEW_INDEX_TTL}` });
    ctx.waitUntil(cache.put(key, entry).catch(() => undefined));
  }
  return index;
}

function objectStatus(response: Response, conditional: boolean) {
  if (response.status === 404) throw new HttpError(404, "object not found");
  if (response.status === 200 || response.status === 206 || response.status === 416 ||
      (conditional && response.status === 304)) return;
  throw new HttpError(502, "private storage request failed");
}

async function preview(request: Request, url: URL, pr: string, path: string, env: Env, ctx: ExecutionContext) {
  const headers = previewHeaders(request, env);
  const methodError = requireMethod(request, ["GET", "HEAD", "OPTIONS"], headers);
  if (methodError) return methodError;
  const tokens = url.searchParams.getAll("preview_token");
  if (!/^[1-9]\d{0,14}$/.test(pr) || tokens.length !== 1 ||
      !await verifyPreviewToken(env.PREVIEW_HMAC_SECRET, pr, tokens[0] ?? "")) {
    throw new HttpError(403, "invalid or expired preview token");
  }
  const type = path === "manifest.json" ? "application/json" : fileType(path);
  if (!type) throw new HttpError(404, "preview asset not found");
  if (request.method === "OPTIONS") {
    return new Response(null, { status: 204, headers });
  }

  const index = await loadPreviewIndex(pr, url, env, ctx);
  if (path === "manifest.json") {
    const body = JSON.stringify({
      pr_number: Number(pr),
      head_sha: index.head_sha,
      slug: index.slug,
      manifest_path: `papers/${index.slug}/manifest.json`,
      files: index.files,
    });
    headers.set("Content-Type", type);
    headers.set("Content-Length", String(new TextEncoder().encode(body).byteLength));
    return new Response(request.method === "HEAD" ? null : body, { headers });
  }
  if (!Object.hasOwn(index.files, path)) throw new HttpError(404, "preview asset not found");
  if (type === "image/svg+xml") headers.set("Content-Security-Policy", "default-src 'none'; sandbox");
  const method = request.method === "HEAD" ? "HEAD" : "GET";
  const upstream = await new StagingBucket(env).read(`staging/${index.staging_id}/${path}`, method, request, true);
  objectStatus(upstream, true);
  if (upstream.status === 416) {
    const range = upstream.headers.get("Content-Range");
    if (range) headers.set("Content-Range", range);
    return new Response(null, { status: 416, headers });
  }
  return streamObject(upstream, method, headers, type);
}

async function internal(request: Request, rawKey: string, env: Env) {
  const methodError = requireMethod(request, ["GET", "HEAD"]);
  if (methodError) return methodError;
  if (!await matchesSecret(env.INTERNAL_CI_SECRET, request.headers.get("X-Internal-Secret"))) {
    throw new HttpError(403, "invalid internal secret");
  }
  let key: string;
  try {
    if (/%2f/i.test(rawKey)) throw new Error("encoded separator");
    key = decodeURIComponent(rawKey);
  } catch {
    throw new HttpError(400, "invalid staging key");
  }
  if (!isInternalKey(key)) throw new HttpError(400, "invalid staging key");
  const method = request.method === "HEAD" ? "HEAD" : "GET";
  const upstream = await new StagingBucket(env).read(key, method, request);
  objectStatus(upstream, false);
  if (upstream.status === 416) {
    const headers = new Headers(privateHeaders);
    const range = upstream.headers.get("Content-Range");
    if (range) headers.set("Content-Range", range);
    return new Response(null, { status: 416, headers });
  }
  return streamObject(upstream, method, new Headers(privateHeaders));
}

async function readCounter(kv: KVNamespace, key: string): Promise<number> {
  const value = await kv.get(key);
  if (value === null) return 0;
  if (!/^\d+$/.test(value) || !Number.isSafeInteger(Number(value))) {
    throw new HttpError(503, "submission limit unavailable");
  }
  return Number(value);
}

async function clientIpHash(request: Request) {
  const ip = request.headers.get("CF-Connecting-IP");
  if (!ip || !/^[a-f0-9:.]{2,45}$/i.test(ip) || !/[.:]/.test(ip)) {
    throw new HttpError(503, "client IP unavailable");
  }
  return hex(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(ip)));
}

async function presignUploads(env: Env, stagingId: string, [first, ...remaining]: [UploadFile, ...UploadFile[]]) {
  const bucket = new StagingBucket(env);
  // Prime aws4fetch's date/region key cache before signing the remaining files in parallel.
  const firstUpload = await bucket.presign(stagingId, first);
  return [firstUpload, ...await Promise.all(remaining.map((file) => bucket.presign(stagingId, file)))];
}

async function presignWithGitHub(request: Request, env: Env, headers: Headers) {
  const token = bearerToken(request);
  const { files, totalBytes } = await validatePresign(await readJson(request, 400));
  const minAge = configInteger(env.MIN_ACCOUNT_AGE_DAYS, 7, 0);
  const userLimit = configInteger(env.MAX_SUBMISSIONS_PER_USER_DAY, 30);
  const ipLimit = configInteger(env.MAX_SUBMISSIONS_PER_IP_DAY, 60);
  const globalLimit = configInteger(env.MAX_GLOBAL_DAILY_BYTES, 1610612736);

  const user = await githubUser(token);
  if ((Date.now() - user.createdAt) / (DAY * 1000) < minAge) {
    throw new HttpError(403, "GitHub account is too new");
  }
  const ipHash = await clientIpHash(request);
  const date = new Date().toISOString().slice(0, 10);
  const userKey = `submissions:${date}:user:${user.id}`;
  const ipKey = `submissions:${date}:ip:${ipHash}`;
  const globalKey = `submissions:${date}:bytes`;
  const kv = env.SUBMISSION_LIMITS;
  const [userCount, ipCount, globalBytes] = await Promise.all([
    readCounter(kv, userKey),
    readCounter(kv, ipKey),
    readCounter(kv, globalKey),
  ]);
  if (userCount >= userLimit) throw new HttpError(429, "daily user submission limit reached");
  if (ipCount >= ipLimit) throw new HttpError(429, "daily IP submission limit reached");
  if (totalBytes > globalLimit - globalBytes) throw new HttpError(429, "daily global staging limit reached");

  const stagingId = `${user.login.toLowerCase()}/${crypto.randomUUID()}`;
  const uploads = await presignUploads(env, stagingId, files);
  try {
    // KV has no transactions. Write the shared budget first and only release
    // signed URLs after all writes succeed.
    await kv.put(globalKey, String(globalBytes + totalBytes), { expirationTtl: DAY });
    await kv.put(userKey, String(userCount + 1), { expirationTtl: DAY });
    await kv.put(ipKey, String(ipCount + 1), { expirationTtl: DAY });
  } catch {
    throw new HttpError(503, "submission limit temporarily unavailable");
  }
  return json({ staging_id: stagingId, github_login: user.login, expires_in: UPLOAD_EXPIRY, uploads }, 200, headers);
}

async function presignAnonymously(request: Request, env: Env, headers: Headers) {
  requireAnonymous(env);
  const { files, totalBytes, slug, pow } = await validatePresign(await readJson(request, 400));
  const { replayKey, ttl } = await verifyChallenge(env, pow, nowSeconds());
  const kv = env.SUBMISSION_LIMITS;
  if (await kv.get(replayKey) !== null) throw new HttpError(409, "challenge already used");

  const anonIpLimit = configInteger(env.MAX_ANON_SUBMISSIONS_PER_IP_DAY, 20);
  const globalLimit = configInteger(env.MAX_GLOBAL_DAILY_BYTES, 1610612736);
  const ipHash = await clientIpHash(request);
  const date = new Date().toISOString().slice(0, 10);
  const anonIpKey = `submissions:${date}:anon-ip:${ipHash}`;
  const globalKey = `submissions:${date}:bytes`;
  const [anonIpCount, globalBytes] = await Promise.all([readCounter(kv, anonIpKey), readCounter(kv, globalKey)]);
  if (anonIpCount >= anonIpLimit) throw new HttpError(429, "daily anonymous IP submission limit reached");
  if (totalBytes > globalLimit - globalBytes) throw new HttpError(429, "daily global staging limit reached");

  const stagingId = `_anon/${crypto.randomUUID()}`;
  const filesDigest = await hashJson(files);
  const submissionToken = await issueSubmissionToken(env, stagingId, slug, filesDigest, nowSeconds() + UPLOAD_EXPIRY);
  const uploads = await presignUploads(env, stagingId, files);
  try {
    await kv.put(replayKey, "1", { expirationTtl: ttl });
    await kv.put(globalKey, String(globalBytes + totalBytes), { expirationTtl: DAY });
    await kv.put(anonIpKey, String(anonIpCount + 1), { expirationTtl: DAY });
  } catch {
    throw new HttpError(503, "submission limit temporarily unavailable");
  }
  return json({
    staging_id: stagingId, github_login: null, submission_token: submissionToken, expires_in: UPLOAD_EXPIRY, uploads,
  }, 200, headers);
}

async function submit(request: Request, env: Env, headers: Headers) {
  const bearer = request.headers.has("Authorization") ? bearerToken(request) : null;
  const submissionToken = request.headers.get("X-Submission-Token");
  if (bearer === null) {
    if (submissionToken === null) {
      throw new HttpError(401, "GitHub bearer token or anonymous submission token required");
    }
    requireAnonymous(env);
  }
  const manifest = await validateSubmission(await readJson(request, 400));
  let login: string | null = null;
  if (bearer !== null) {
    ({ login } = await githubUser(bearer));
    const owner = login.toLowerCase();
    if (!manifest.staging_id.startsWith(`${owner}/`) || manifest.contributor.github_login?.toLowerCase() !== owner) {
      throw new HttpError(403, "staging owner mismatch");
    }
  } else {
    const filesDigest = await hashJson(manifest.files);
    await verifySubmissionToken(env, manifest.staging_id, manifest.slug, filesDigest, submissionToken ?? "", nowSeconds());
    if (!manifest.staging_id.startsWith("_anon/") || manifest.contributor.github_login !== null) {
      throw new HttpError(403, "anonymous submission cannot claim a GitHub login");
    }
    const prKey = `anon-pr:${manifest.staging_id}`;
    const manifestHash = await hashJson(manifest);
    const kv = env.SUBMISSION_LIMITS;
    const existing = await kv.get(prKey);
    if (existing !== null && existing !== manifestHash) {
      throw new HttpError(409, "submission already bound to another manifest");
    }
    if (existing === null) {
      try {
        await kv.put(prKey, manifestHash, { expirationTtl: DAY });
      } catch {
        throw new HttpError(503, "submission limit temporarily unavailable");
      }
    }
  }
  const object = await new StagingBucket(env).read(`staging/${manifest.staging_id}/bundle.json`, "HEAD");
  if (object.status === 404) throw new HttpError(404, "staging bundle not found");
  if (object.status !== 200) throw new HttpError(502, "staging bundle check failed");
  return json(await openSubmission(env, manifest, login), 201, headers);
}

export default {
  async fetch(request: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
    const url = new URL(request.url);
    // Validate the path as received where the runtime retains its original form.
    const path = /^https?:\/\/[^/?#]+(\/[^?#]*)/i.exec(request.url)?.[1] ?? url.pathname;
    const isChallenge = path === "/api/submit/challenge";
    const isSubmission = isChallenge || path === "/api/submit/presign" || path === "/api/submit/pr";
    const submitCors = isSubmission ? submissionHeaders(request, env) : undefined;
    try {
      if (path === "/health") {
        return requireMethod(request, ["GET"]) ?? json({ ok: true, service: "paperflow-gateway" });
      }
      const pdf = /^\/download\/([^/]+)\/([^/]+)\/([^/]+)$/.exec(path);
      if (pdf?.[1] && pdf[2] && pdf[3]) {
        return requireMethod(request, ["GET"]) ?? await download(pdf[1], pdf[2], pdf[3], env);
      }
      const previewRoute = /^\/preview\/pr\/([^/]+)\/(.+)$/.exec(path);
      if (previewRoute?.[1] && previewRoute[2]) {
        return await preview(request, url, previewRoute[1], previewRoute[2], env, ctx);
      }
      if (path.startsWith("/internal/staging/")) {
        return await internal(request, path.slice("/internal/staging/".length), env);
      }
      if (submitCors) {
        if (request.method === "OPTIONS") return new Response(null, { status: 204, headers: submitCors });
        const methodError = requireMethod(request, [isChallenge ? "GET" : "POST", "OPTIONS"], submitCors);
        if (methodError) return methodError;
        if (isChallenge) return json(await issueChallenge(env, nowSeconds()), 200, submitCors);
        if (path === "/api/submit/pr") return await submit(request, env, submitCors);
        return await (request.headers.has("Authorization")
          ? presignWithGitHub(request, env, submitCors)
          : presignAnonymously(request, env, submitCors));
      }
      throw new HttpError(404, "route not found");
    } catch (error) {
      const status = error instanceof HttpError ? error.status : 502;
      const detail = error instanceof HttpError ? error.message : "gateway request failed";
      const headers = path.startsWith("/preview/pr/") ? previewHeaders(request, env) : submitCors ?? privateHeaders;
      return request.method === "HEAD" ? new Response(null, { status, headers }) : json({ error: detail }, status, headers);
    }
  },
} satisfies ExportedHandler<Env>;
