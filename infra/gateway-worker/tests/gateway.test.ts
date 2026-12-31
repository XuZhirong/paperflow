import { createHash, createHmac, generateKeyPairSync, timingSafeEqual, verify } from "node:crypto";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import worker from "../src/index";
import type { Env } from "../src/types";

const NOW = "2026-12-30T10:00:00Z";
const ORIGIN = "https://paperflow.nowlab.app";
const DEV_ORIGIN = "https://paperflow-dev.nowlab.app";
const GATEWAY = "https://paperflow-api.nowlab.app";
const S3 = "https://0123456789abcdef0123456789abcdef.r2.cloudflarestorage.com/nowlab-paperflow-staging";
const PUBLIC_BUCKET_URL = "https://paperflow-cdn.nowlab.app";
const CLIENT_IP = "198.51.100.42";
const REV = "012345abcdef";
const SLUG = "arxiv_2512.12345";
const LEGACY_ARXIV_KEY = "arxiv:math.AG/0601001";
const LEGACY_ARXIV_SLUG = "arxiv_math.ag__0601001";
const STAGING_ID = "alice/1b9e8273-c222-4e28-984c-e7c7964c905a";
const ANON_STAGING_ID = STAGING_ID.replace("alice/", "_anon/");
const SHA = "a".repeat(64);
const BUNDLE = { path: "bundle.json", size: 10, sha256: SHA, content_type: "application/json" };
const PDF = { path: "origin.pdf", size: 20, sha256: SHA, content_type: "application/pdf" };
const SVG = { path: "assets/figure.svg", size: 30, sha256: SHA, content_type: "image/svg+xml" };
const SUBMISSION = { canonical_key: "arxiv:2512.12345", slug: SLUG, files: [BUNDLE, PDF, SVG] };
const USER = { login: "Alice", id: 42, created_at: "2020-01-01T00:00:00Z" };
const USER_KEY = "submissions:2026-12-30:user:42";
const IP_KEY = "submissions:2026-12-30:ip:" + createHash("sha256").update(CLIENT_IP).digest("hex");
const ANON_IP_KEY = IP_KEY.replace(":ip:", ":anon-ip:");
const GLOBAL_KEY = "submissions:2026-12-30:bytes";
const INDEX = {
  head_sha: "b".repeat(40),
  slug: SLUG,
  staging_id: STAGING_ID,
  files: { "bundle.json": BUNDLE, "origin.pdf": PDF, [SVG.path]: SVG },
};
const env = (get: unknown, put: unknown): Env => ({
  ALLOWED_ORIGINS: ORIGIN,
  PUBLIC_BUCKET_BASE_URL: PUBLIC_BUCKET_URL,
  S3_ENDPOINT: new URL(S3).origin,
  S3_REGION: "auto",
  STAGING_BUCKET: "nowlab-paperflow-staging",
  STAGING_S3_ACCESS_KEY_ID: "example-key-id",
  STAGING_S3_SECRET_ACCESS_KEY: "example-signing-key",
  PREVIEW_HMAC_SECRET: "preview-secret-for-tests",
  INTERNAL_CI_SECRET: "internal-secret-for-tests",
  SUBMISSION_LIMITS: { get, put } as KVNamespace,
  GITHUB_APP_ID: "12345",
  GITHUB_APP_INSTALLATION_ID: "54321",
  GITHUB_APP_PRIVATE_KEY: "",
  LIBRARY_REPO_OWNER: "example",
  LIBRARY_REPO_NAME: "paperflow-library",
});

let fetchMock: ReturnType<typeof vi.fn<typeof fetch>>;
let settings: Env;
let get: ReturnType<typeof vi.fn<(key: string) => Promise<string | null>>>;
let put: ReturnType<typeof vi.fn<(key: string, value: string, options?: KVNamespacePutOptions) => Promise<void>>>;
let cache: Map<string, Response>;
let cachePut: ReturnType<typeof vi.fn<(key: Request, response: Response) => Promise<void>>>;
let waits: Promise<unknown>[];
let safeCompare: ReturnType<typeof vi.fn<typeof timingSafeEqual>>;

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"] });
  vi.setSystemTime(new Date(NOW));
  fetchMock = vi.fn<typeof fetch>();
  vi.stubGlobal("fetch", fetchMock);
  get = vi.fn<(key: string) => Promise<string | null>>().mockResolvedValue(null);
  put = vi.fn<(key: string, value: string, options?: KVNamespacePutOptions) => Promise<void>>().mockResolvedValue(undefined);
  settings = env(get, put);
  cache = new Map();
  cachePut = vi.fn(async (key: Request, response: Response) => {
    cache.set(key.url, response.clone());
  });
  vi.stubGlobal("caches", {
    default: {
      match: vi.fn(async (key: Request) => cache.get(key.url)?.clone()),
      put: cachePut,
    },
  });
  waits = [];
  safeCompare = vi.fn(timingSafeEqual);
  Object.defineProperty(crypto.subtle, "timingSafeEqual", { configurable: true, value: safeCompare });
});

afterEach(() => {
  Reflect.deleteProperty(crypto.subtle, "timingSafeEqual");
  vi.useRealTimers();
});

function request(path: string, init?: RequestInit) {
  const ctx = {
    waitUntil: (work: Promise<unknown>) => { waits.push(work); },
  } as unknown as ExecutionContext;
  return worker.fetch(new Request(GATEWAY + path, init), settings, ctx);
}

function post(path: string, body: unknown, token = "test-user-token") {
  return request(path, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${token}`,
      "Content-Type": "application/json",
      Origin: ORIGIN,
      "CF-Connecting-IP": CLIENT_IP,
    },
    body: JSON.stringify(body),
  });
}

function anonymousPost(path: string, body: unknown, submissionToken?: string) {
  return request(path, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Origin: ORIGIN,
      "CF-Connecting-IP": CLIENT_IP,
      ...(submissionToken === undefined ? {} : { "X-Submission-Token": submissionToken }),
    },
    body: JSON.stringify(body),
  });
}

function sign(message: string) {
  return createHmac("sha256", settings.PREVIEW_HMAC_SECRET).update(message).digest("hex");
}

const epoch = () => Math.floor(Date.now() / 1000);

function proof(exp = epoch() + 300, difficulty = 12) {
  const nonce = "ab".repeat(16);
  const challenge = `${exp}.${difficulty}.${nonce}.${sign(`pow-v1:${exp}:${difficulty}:${nonce}`)}`;
  let solution = 0;
  while (createHash("sha256").update(`${challenge}:${solution}`).digest().readUInt16BE() >> (16 - difficulty)) {
    solution++;
  }
  return { challenge, solution: String(solution) };
}

function hashJson(value: object) {
  return createHash("sha256").update(JSON.stringify(value)).digest("hex");
}

function anonymousToken(stagingId = ANON_STAGING_ID, slug = SLUG, exp = epoch() + 600, files = SUBMISSION.files) {
  return `${exp}.${sign(`anon-submit-v1:${stagingId}:${slug}:${hashJson(files)}:${exp}`)}`;
}

function readyGitHub() {
  fetchMock.mockResolvedValueOnce(Response.json(USER));
}

function token(pr = "42", expiry = Math.floor(Date.now() / 1000) + 60) {
  return `${expiry}.${createHmac("sha256", settings.PREVIEW_HMAC_SECRET).update(`pr:${pr}:${expiry}`).digest("hex")}`;
}

function preview(path: string, init?: RequestInit, signature = token()) {
  const headers = new Headers(init?.headers);
  if (!headers.has("Origin")) headers.set("Origin", ORIGIN);
  return request(`/preview/pr/42/${path}?preview_token=${signature}`, { ...init, headers });
}

function calledRequest(index: number): Request {
  const [input, init] = fetchMock.mock.calls[index]!;
  return input instanceof Request ? input : new Request(input, init);
}

function prBody(stagingId = STAGING_ID, contributor: string | null = "ALICE") {
  return {
    staging_id: stagingId,
    manifest: {
      ...SUBMISSION,
      staging_id: stagingId,
      revision: REV,
      contributor: { github_login: contributor },
      title: "A paper with a 中文 title",
    },
  };
}

describe("route boundaries and PDF downloads", () => {
  test("serves health and rejects public-read routes", async () => {
    const health = await request("/health");
    expect(health.status).toBe(200);
    expect(await health.json()).toEqual({ ok: true, service: "paperflow-gateway" });
    expect((await request("/published/catalog.json")).status).toBe(404);
    expect((await request("/__paperflow_preview_index/pr-42.json")).status).toBe(404);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  test.each([
    ["/health", "POST", "GET"],
    [`/download/${SLUG}/${REV}/origin`, "HEAD", "GET"],
    ["/preview/pr/42/bundle.json", "POST", "GET, HEAD, OPTIONS"],
    ["/internal/staging/preview-index/pr-42.json", "OPTIONS", "GET, HEAD"],
    ["/api/submit/presign", "GET", "POST, OPTIONS"],
    ["/api/submit/challenge", "POST", "GET, OPTIONS"],
    ["/api/submit/pr", "GET", "POST, OPTIONS"],
  ])("rejects unsupported methods on %s", async (path, method, allow) => {
    const result = await request(path, { method });
    expect(result.status).toBe(405);
    expect(result.headers.get("Allow")).toBe(allow);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  test.each(["origin", "dual"])("streams %s without upstream auth and forces attachment", async (variant) => {
    fetchMock.mockResolvedValueOnce(new Response("%PDF", { headers: {
      "Content-Length": "4", "Content-Type": "text/html", "Set-Cookie": "upstream=unsafe",
    } }));
    const result = await request(`/download/${SLUG}/${REV}/${variant}`);
    expect(result.status).toBe(200);
    expect(calledRequest(0).url).toBe(`${PUBLIC_BUCKET_URL}/published/${SLUG}/${REV}/${variant}.pdf`);
    expect(calledRequest(0).headers.get("Authorization")).toBeNull();
    expect(calledRequest(0).redirect).toBe("manual");
    expect(result.headers.get("Content-Disposition")).toBe(`attachment; filename="${SLUG}_${variant}.pdf"`);
    expect(result.headers.get("Content-Type")).toBe("application/pdf");
    expect(result.headers.get("Content-Length")).toBe("4");
    expect(result.headers.get("X-Content-Type-Options")).toBe("nosniff");
    expect(result.headers.get("Cache-Control")).toBe("public, max-age=86400");
    expect(result.headers.has("Set-Cookie")).toBe(false);
    expect(await result.text()).toBe("%PDF");
  });

  test.each([
    ["arxiv_a..b", REV, "origin"], ["doi_1234", REV, "origin"],
    [SLUG, "deadbeef", "origin"], [SLUG, REV, "raw"], ["arxiv_a%2fb", REV, "origin"],
  ])("rejects malformed download segments %s %s %s", async (slug, rev, variant) => {
    expect((await request(`/download/${slug}/${rev}/${variant}`)).status).toBe(400);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  test.each([[404, 404], [302, 502], [403, 502], [503, 502]])("maps a public bucket response of %i", async (status, code) => {
    fetchMock.mockResolvedValueOnce(new Response("upstream details", { status }));
    const result = await request(`/download/${SLUG}/${REV}/origin`);
    expect(result.status).toBe(code);
    expect(await result.text()).not.toContain("upstream details");
  });
});

describe("submission CORS", () => {
  test.each(["/api/submit/challenge", "/api/submit/presign", "/api/submit/pr"])("preflights %s for both configured origins without auth or KV", async (path) => {
    settings.ALLOWED_ORIGINS = ` ${ORIGIN}, ${DEV_ORIGIN} `;
    for (const origin of [ORIGIN, DEV_ORIGIN]) {
      const result = await request(path, {
        method: "OPTIONS",
        headers: {
          Origin: origin,
          "Access-Control-Request-Method": path.endsWith("challenge") ? "GET" : "POST",
          "Access-Control-Request-Headers": "authorization,content-type,x-submission-token",
        },
      });
      expect(result.status).toBe(204);
      expect(result.headers.get("Access-Control-Allow-Origin")).toBe(origin);
      expect(result.headers.get("Access-Control-Allow-Methods")).toBe("GET, POST, OPTIONS");
      expect(result.headers.get("Access-Control-Allow-Headers")).toBe("Authorization, Content-Type, X-Submission-Token");
      expect(result.headers.get("Access-Control-Max-Age")).toBe("86400");
      expect(result.headers.get("Vary")).toBe("Origin");
      expect(await result.text()).toBe("");
    }
    expect(fetchMock).not.toHaveBeenCalled();
    expect(get).not.toHaveBeenCalled();
    expect(put).not.toHaveBeenCalled();
  });

  test.each([undefined, `${ORIGIN}.example`, "null", "https://unlisted.nowlab.app"])(
    "omits the allow-origin header for absent or unlisted origin %s", async (origin) => {
      settings.ALLOWED_ORIGINS = `${ORIGIN},${DEV_ORIGIN}`;
      const result = await request("/api/submit/pr", {
        method: "OPTIONS", headers: origin ? { Origin: origin } : {},
      });
      expect(result.headers.get("Access-Control-Allow-Origin")).toBeNull();
      expect(result.headers.get("Vary")).toBe("Origin");
    },
  );

  test("adds origin headers to POST errors and supports the legacy single-origin binding", async () => {
    delete settings.ALLOWED_ORIGINS;
    settings.ALLOWED_PUBLIC_ORIGIN = ORIGIN;
    for (const path of ["/api/submit/presign", "/api/submit/pr"]) {
      const result = await request(path, { method: "POST", headers: { Origin: ORIGIN } });
      expect(result.status).toBe(path.endsWith("pr") ? 401 : 400);
      expect(result.headers.get("Access-Control-Allow-Origin")).toBe(ORIGIN);
      expect(result.headers.get("Vary")).toBe("Origin");
    }
  });
});

describe("preview", () => {
  test("authorizes at the exact expiry second and preflights with the site origin", async () => {
    const result = await preview("origin.pdf", {
      method: "OPTIONS",
      headers: { Origin: ORIGIN, "Access-Control-Request-Headers": "range,if-none-match" },
    }, token("42", Math.floor(Date.now() / 1000)));
    expect(result.status).toBe(204);
    expect(result.headers.get("Access-Control-Allow-Origin")).toBe(ORIGIN);
    expect(result.headers.get("Access-Control-Allow-Methods")).toBe("GET, HEAD, OPTIONS");
    expect(result.headers.get("Access-Control-Allow-Headers")).toBe("Range, If-None-Match");
    expect(fetchMock).not.toHaveBeenCalled();
    expect(put).not.toHaveBeenCalled();
  });

  test("matches exact preview origins without reflecting an untrusted origin", async () => {
    settings.ALLOWED_ORIGINS = `${ORIGIN}, ${DEV_ORIGIN}`;
    const allowed = await preview("manifest.json", { method: "OPTIONS", headers: { Origin: DEV_ORIGIN } });
    const untrusted = await preview("manifest.json", { method: "OPTIONS", headers: { Origin: `${DEV_ORIGIN}.example` } });
    expect(allowed.headers.get("Access-Control-Allow-Origin")).toBe(DEV_ORIGIN);
    expect(untrusted.headers.get("Access-Control-Allow-Origin")).toBeNull();
    expect(untrusted.headers.get("Vary")).toBe("Origin");
    expect(fetchMock).not.toHaveBeenCalled();
  });

  test("rejects expired, wrong-PR, tampered, duplicate, malformed and missing tokens before cache/storage", async () => {
    const valid = token();
    const tampered = valid.slice(0, -1) + (valid.endsWith("a") ? "b" : "a");
    const signatures = ["", "broken", token("41"), token("42", Date.now() / 1000 - 1), tampered, `${valid}&preview_token=${valid}`];
    for (const signature of signatures) {
      const result = await preview("manifest.json", { method: "OPTIONS" }, signature);
      expect(result.status).toBe(403);
      expect(result.headers.get("Access-Control-Allow-Origin")).toBe(ORIGIN);
    }
    expect((await request("/preview/pr/42/manifest.json")).status).toBe(403);
    expect((await request(`/preview/pr/042/manifest.json?preview_token=${valid}`)).status).toBe(403);
    expect(fetchMock).not.toHaveBeenCalled();
    expect(caches.default.match).not.toHaveBeenCalled();
    expect(put).not.toHaveBeenCalled();
  });

  test("serves only public manifest fields and caches the private index for 30 seconds", async () => {
    fetchMock.mockResolvedValueOnce(Response.json({ ...INDEX, internal_note: STAGING_ID }));
    const manifest = {
      pr_number: 42,
      head_sha: INDEX.head_sha,
      slug: SLUG,
      manifest_path: `papers/${SLUG}/manifest.json`,
      files: INDEX.files,
    };
    const result = await preview("manifest.json");
    expect(result.status).toBe(200);
    expect(result.headers.get("Cache-Control")).toBe("private, no-store");
    expect(await result.json()).toEqual(manifest);
    expect(calledRequest(0).url).toBe(`${S3}/preview-index/pr-42.json`);
    expect(calledRequest(0).headers.get("Authorization")).toMatch(/^AWS4-HMAC-SHA256 /);
    await Promise.all(waits);
    const [key, entry] = cachePut.mock.calls[0]!;
    expect(key.url).toBe(GATEWAY + "/__paperflow_preview_index/pr-42.json");
    expect(entry.headers.get("Cache-Control")).toBe("public, max-age=30");
    expect(await entry.json()).toEqual(INDEX);
    const cached = await preview("manifest.json");
    expect(await cached.json()).toEqual(manifest);
    const head = await preview("manifest.json", { method: "HEAD" }, token("42", Date.now() / 1000 + 10));
    expect(head.status).toBe(200);
    expect(head.headers.get("Content-Length")).toBe(String(Buffer.byteLength(JSON.stringify(manifest))));
    expect(await head.text()).toBe("");
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(get).not.toHaveBeenCalled();
    expect(put).not.toHaveBeenCalled();
  });

  test("forwards Range and validators for allowlisted files, exposing actual partial response headers", async () => {
    fetchMock.mockResolvedValueOnce(Response.json(INDEX)).mockResolvedValueOnce(new Response("svg!", {
      status: 206,
      headers: {
        "ETag": '"etag"', "Accept-Ranges": "bytes", "Content-Range": "bytes 0-3/30", "Content-Length": "4",
        "Content-Type": "text/html", "Set-Cookie": "unsafe=1",
      },
    }));
    const result = await preview(SVG.path, { headers: { Range: "bytes=0-3", "If-None-Match": '"old"' } });
    expect(result.status).toBe(206);
    const upstream = calledRequest(1);
    expect(upstream.url).toBe(`${S3}/staging/${STAGING_ID}/${SVG.path}`);
    expect(upstream.headers.get("Range")).toBe("bytes=0-3");
    expect(upstream.headers.get("If-None-Match")).toBe('"old"');
    expect(result.headers.get("Access-Control-Expose-Headers")).toBe("Accept-Ranges, Content-Range, Content-Length, ETag");
    expect(result.headers.get("Access-Control-Allow-Origin")).toBe(ORIGIN);
    expect(result.headers.get("Content-Security-Policy")).toBe("default-src 'none'; sandbox");
    expect(result.headers.get("X-Content-Type-Options")).toBe("nosniff");
    expect(result.headers.get("Content-Type")).toBe("image/svg+xml");
    expect(result.headers.get("ETag")).toBe('"etag"');
    expect(result.headers.get("Content-Range")).toBe("bytes 0-3/30");
    expect(result.headers.has("Set-Cookie")).toBe(false);
    expect(await result.text()).toBe("svg!");
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  test.each([200, 304, 416])("handles HEAD returning %i without a body", async (status) => {
    fetchMock.mockResolvedValueOnce(Response.json(INDEX)).mockResolvedValueOnce(new Response(null, {
      status, headers: { ETag: '"same"', "Content-Range": "bytes */20" },
    }));
    const result = await preview("origin.pdf", { method: "HEAD", headers: { "If-None-Match": '"same"' } });
    expect(calledRequest(1).method).toBe("HEAD");
    expect(result.status).toBe(status);
    expect(await result.text()).toBe("");
  });

  test.each(["assets/other.svg", "constructor", "__proto__", "assets/a..b.svg", "assets%2Ffigure.svg",
    "assets/%2e%2e%2Fbundle.json", "assets/nested/figure.svg", "assets/evil.html", "assets/a%00.svg"])(
    "denies arbitrary or unsafe path %s", async (path) => {
      fetchMock.mockResolvedValueOnce(Response.json(INDEX));
      expect((await preview(path)).status).toBe(404);
      expect(fetchMock.mock.calls.length).toBe(path === "assets/other.svg" ? 1 : 0);
    },
  );

  test.each([
    [new Response(null, { status: 404 }), 404],
    [new Response(null, { status: 403 }), 502],
    [new Response("{"), 502],
    [Response.json({ ...INDEX, staging_id: "../victim/uuid" }), 502],
    [Response.json({ ...INDEX, slug: "arxiv_bad..slug" }), 502],
    [Response.json({ ...INDEX, head_sha: "bad-sha" }), 502],
    [Response.json({ ...INDEX, files: ["origin.pdf"] }), 502],
    [Response.json({ ...INDEX, files: { "../origin.pdf": {} } }), 502],
  ])("does not cache a missing or malformed index %#", async (upstream, status) => {
    fetchMock.mockResolvedValueOnce(upstream);
    expect((await preview("manifest.json")).status).toBe(status);
    expect(cachePut).not.toHaveBeenCalled();
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  test.each([[404, 404], [403, 502], [500, 502]])("maps private asset status %i", async (status, expected) => {
    fetchMock.mockResolvedValueOnce(Response.json(INDEX)).mockResolvedValueOnce(new Response("private error", { status }));
    const result = await preview("bundle.json");
    expect(result.status).toBe(expected);
    expect(await result.text()).not.toContain("private error");
  });
});

describe("internal staging", () => {
  const path = `/internal/staging/staging/${STAGING_ID}/origin.pdf`;

  test("requires the secret and compares equal-length digests even for different-length inputs", async () => {
    expect((await request(path)).status).toBe(403);
    for (const supplied of ["short", settings.INTERNAL_CI_SECRET.slice(0, -1) + "z"]) {
      expect((await request(path, { headers: { "X-Internal-Secret": supplied } })).status).toBe(403);
    }
    expect(safeCompare).toHaveBeenCalledTimes(2);
    for (const args of safeCompare.mock.calls) {
      expect(args.map((buffer) => buffer.byteLength)).toEqual([32, 32]);
    }
    expect(fetchMock).not.toHaveBeenCalled();
  });

  test.each(["GET", "HEAD"])("signs %s and only forwards Range", async (method) => {
    fetchMock.mockResolvedValueOnce(new Response(method === "HEAD" ? null : "part", { status: 206, headers: {
      "Content-Range": "bytes 0-3/20", "Content-Length": "4",
    } }));
    const result = await request(path, { method, headers: {
      "X-Internal-Secret": settings.INTERNAL_CI_SECRET, Range: "bytes=0-3", "If-None-Match": '"old"',
    } });
    expect(result.status).toBe(206);
    const sent = calledRequest(0);
    expect(sent.url).toBe(`${S3}/staging/${STAGING_ID}/origin.pdf`);
    expect(sent.method).toBe(method);
    expect(sent.headers.get("Authorization")).toMatch(/^AWS4-HMAC-SHA256 /);
    expect(sent.redirect).toBe("manual");
    expect(sent.headers.get("Range")).toBe("bytes=0-3");
    expect(sent.headers.has("X-Internal-Secret")).toBe(false);
    expect(sent.headers.has("If-None-Match")).toBe(false);
    expect(result.headers.get("Cache-Control")).toBe("private, no-store");
    expect(await result.text()).toBe(method === "GET" ? "part" : "");
  });

  test.each(["file/foo", "staging/", "/staging/bundle.json", "staging//bundle.json", "staging/a..b",
    "staging/a%2Fb", "staging/%5Cbundle.json", "staging/a%00b", "staging/%00x", "staging/%252e%252e/bundle.json",
    "staging/%E0%A4%A", "staging/../public/bundle.json"])("rejects unsafe key %s", async (key) => {
    const result = await request(`/internal/staging/${key}`, {
      headers: { "X-Internal-Secret": settings.INTERNAL_CI_SECRET },
    });
    expect(result.status).toBe(400);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  test.each([[404, 404], [401, 502], [416, 416]])("allows preview-index keys and maps status %i", async (status, expected) => {
    fetchMock.mockResolvedValueOnce(new Response(null, { status, headers: { "Content-Range": "bytes */8" } }));
    const result = await request("/internal/staging/preview-index/pr-42.json", {
      headers: { "X-Internal-Secret": settings.INTERNAL_CI_SECRET },
    });
    expect(result.status).toBe(expected);
    expect(calledRequest(0).url).toBe(`${S3}/preview-index/pr-42.json`);
    if (status === 416) expect(result.headers.get("Content-Range")).toBe("bytes */8");
  });
});

function independentlySign(url: URL, headers: Record<string, string>) {
  const timestamp = url.searchParams.get("X-Amz-Date")!;
  const [, scope] = url.searchParams.get("X-Amz-Credential")!.split(/\/(.+)/);
  const names = url.searchParams.get("X-Amz-SignedHeaders")!;
  const values = new Headers(headers);
  values.set("host", url.host);
  const canonical = names.split(";").map((name) => `${name}:${values.get(name)}\n`).join("");
  const query = Array.from(url.searchParams.entries())
    .filter(([key]) => key !== "X-Amz-Signature")
    .sort(([a], [b]) => a < b ? -1 : 1)
    .map(([key, value]) => `${encodeURIComponent(key)}=${encodeURIComponent(value)}`).join("&");
  const wire = ["PUT", url.pathname, query, canonical, names, "UNSIGNED-PAYLOAD"].join("\n");
  const toSign = ["AWS4-HMAC-SHA256", timestamp, scope, createHash("sha256").update(wire).digest("hex")].join("\n");
  const key = scope!.split("/").reduce((key, part) => createHmac("sha256", key).update(part).digest(),
    Buffer.from(`AWS4${settings.STAGING_S3_SECRET_ACCESS_KEY}`));
  return createHmac("sha256", key).update(toSign).digest("hex");
}

describe("presign", () => {
  const path = "/api/submit/presign";

  test("uses GitHub identity and signs the exact upload size, digest and media type", async () => {
    readyGitHub();
    const response = await post(path, SUBMISSION);
    expect(response.status).toBe(200);
    expect(response.headers.get("Access-Control-Allow-Origin")).toBe(ORIGIN);
    expect(response.headers.get("Vary")).toBe("Origin");
    const result = await response.json<{
      github_login: string;
      staging_id: string;
      expires_in: number;
      uploads: { path: string; url: string; headers: Record<string, string> }[];
    }>();
    expect(result.github_login).toBe("Alice");
    expect(result.staging_id).toMatch(/^alice\/[a-f0-9-]{36}$/);
    expect(result.expires_in).toBe(900);
    expect(result.uploads.map((upload) => upload.path)).toEqual(SUBMISSION.files.map((file) => file.path));
    expect(calledRequest(0).url).toBe("https://api.github.com/user");
    expect(calledRequest(0).headers.get("Authorization")).toBe("Bearer test-user-token");
    expect(calledRequest(0).headers.get("User-Agent")).toBe("PaperFlow-Gateway");
    for (const [index, file] of SUBMISSION.files.entries()) {
      const upload = result.uploads[index]!;
      expect(upload.headers).toEqual({
        "Content-Type": file.content_type,
        "Content-Length": String(file.size),
        "x-amz-checksum-sha256": Buffer.from(file.sha256, "hex").toString("base64"),
      });
      const url = new URL(upload.url);
      expect(url.origin + url.pathname).toBe(`${S3}/staging/${result.staging_id}/${file.path}`);
      expect(url.searchParams.get("X-Amz-Credential")).toMatch(/\/auto\/s3\/aws4_request$/);
      expect(url.searchParams.get("X-Amz-Expires")).toBe("900");
      const signature = url.searchParams.get("X-Amz-Signature");
      expect(url.searchParams.get("X-Amz-SignedHeaders")).toBe("content-length;content-type;host;x-amz-checksum-sha256");
      expect(independentlySign(url, upload.headers)).toBe(signature);
      for (const [name, value] of Object.entries(upload.headers)) {
        expect(independentlySign(url, { ...upload.headers, [name]: value + "0" })).not.toBe(signature);
      }
    }
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(put.mock.calls).toEqual([
      [GLOBAL_KEY, "60", { expirationTtl: 86400 }],
      [USER_KEY, "1", { expirationTtl: 86400 }],
      [IP_KEY, "1", { expirationTtl: 86400 }],
    ]);
  });

  test.each([
    [LEGACY_ARXIV_KEY, LEGACY_ARXIV_SLUG],
    ["doi:10.1234/Example/Suffix", "doi_" + createHash("sha256").update("10.1234/example/suffix").digest("hex").slice(0, 16)],
  ])("derives the canonical slug for %s", async (canonical_key, slug) => {
    readyGitHub();
    expect((await post(path, { ...SUBMISSION, canonical_key, slug })).status).toBe(200);
  });

  test.each([
    { slug: "arxiv_other" }, { canonical_key: "arxiv:2512.12345v2" }, { canonical_key: "doi:10.123/a" },
    { canonical_key: LEGACY_ARXIV_KEY, slug: "arxiv_math-ag__0601001" },
    { canonical_key: "doi:10.1234/a\x00b" }, { files: [] }, { files: Array(301).fill(BUNDLE) }, { files: [PDF] },
    { files: [BUNDLE, BUNDLE] }, { files: [{ ...BUNDLE, size: 0 }] }, { files: [{ ...BUNDLE, size: 1.5 }] },
    { files: [{ ...BUNDLE, size: 150 * 1024 ** 2 + 1 }] }, { files: [{ ...BUNDLE, size: "10" }] },
    { files: [{ ...BUNDLE, sha256: "B".repeat(64) }] },
    { files: [{ ...BUNDLE, size: 150 * 1024 ** 2 }, { ...PDF, size: 100 * 1024 ** 2 + 1 }] },
    { files: [BUNDLE, { ...PDF, content_type: "application/octet-stream" }] },
    ...["assets/p.ico", "assets/p.html", "assets/p.js", "assets/a..b.svg", "assets/a/b.svg", "/origin.pdf"].map(
      (name) => ({ files: [BUNDLE, { ...SVG, path: name }] })),
  ])("rejects invalid data before contacting GitHub or writing KV %#", async (patch) => {
    expect((await post(path, { ...SUBMISSION, ...patch })).status).toBe(400);
    expect(fetchMock).not.toHaveBeenCalled();
    expect(get).not.toHaveBeenCalled();
    expect(put).not.toHaveBeenCalled();
  });

  test("rejects requests without proof or with malformed bearer auth, invalid JSON and oversized bodies", async () => {
    expect((await anonymousPost(path, SUBMISSION)).status).toBe(400);
    expect((await post(path, SUBMISSION, "two tokens")).status).toBe(401);
    const options = { method: "POST", headers: { Authorization: "Bearer token" } };
    expect((await request(path, { ...options, body: "{..." })).status).toBe(400);
    expect((await request(path, { ...options, body: " ".repeat(262145) })).status).toBe(413);
    expect(fetchMock).not.toHaveBeenCalled();
    expect(put).not.toHaveBeenCalled();
  });

  test.each([
    [new Response(null, { status: 401 }), 401],
    [new Response(null, { status: 500 }), 502],
    [Response.json({ ...USER, login: "a/b" }), 502],
    [Response.json({ ...USER, id: "42" }), 502],
    [Response.json({ ...USER, created_at: "2026-02-30T00:00:00Z" }), 502],
    [Response.json({ ...USER, created_at: "2026-12-28T10:00:00Z" }), 403],
  ])("rejects unauthenticated, malformed or young identities without KV writes %#", async (upstream, status) => {
    fetchMock.mockResolvedValueOnce(upstream);
    expect((await post(path, SUBMISSION)).status).toBe(status);
    expect(get).not.toHaveBeenCalled();
    expect(put).not.toHaveBeenCalled();
  });

  test("supports configurable minimum age at the exact cutoff", async () => {
    settings.MIN_ACCOUNT_AGE_DAYS = "2";
    fetchMock.mockResolvedValueOnce(Response.json({ ...USER, created_at: "2026-12-28T10:00:00Z" }));
    expect((await post(path, SUBMISSION)).status).toBe(200);
    expect(put).toHaveBeenCalledTimes(3);
  });

  test.each([
    [USER_KEY, "30", 429],
    [IP_KEY, "60", 429],
    [GLOBAL_KEY, "1610612687", 429],
    [USER_KEY, "invalid", 503],
  ])("enforces the daily budget and rejects corrupt counters %#", async (key, value, status) => {
    readyGitHub();
    get.mockImplementation(async (name) => name === key ? value : null);
    expect((await post(path, SUBMISSION)).status).toBe(status);
    expect(put).not.toHaveBeenCalled();
  });

  test("enforces the configured IP allowance across GitHub accounts", async () => {
    settings.MAX_SUBMISSIONS_PER_IP_DAY = "2";
    get.mockImplementation(async (key) => key === IP_KEY ? "1" : null);
    readyGitHub();
    expect((await post(path, SUBMISSION)).status).toBe(200);
    expect(put).toHaveBeenCalledWith(IP_KEY, "2", { expirationTtl: 86400 });
    put.mockClear();

    get.mockImplementation(async (key) => key === IP_KEY ? "2" : null);
    fetchMock.mockResolvedValueOnce(Response.json({ ...USER, id: 43, login: "Bob" }));
    const result = await post(path, SUBMISSION);
    expect(result.status).toBe(429);
    expect(await result.json()).toEqual({ error: "daily IP submission limit reached" });
    expect(get).toHaveBeenCalledWith("submissions:2026-12-30:user:43");
    expect(put).not.toHaveBeenCalled();
  });

  test("allows the final submission within the default user and IP limits", async () => {
    const counts = new Map([[USER_KEY, "29"], [IP_KEY, "59"]]);
    get.mockImplementation(async (key) => counts.get(key) ?? null);
    readyGitHub();
    expect((await post(path, SUBMISSION)).status).toBe(200);
    expect(put).toHaveBeenCalledWith(USER_KEY, "30", { expirationTtl: 86400 });
    expect(put).toHaveBeenCalledWith(IP_KEY, "60", { expirationTtl: 86400 });
  });

  test("fails closed when the Cloudflare IP header is missing and ignores forwarded IPs", async () => {
    readyGitHub();
    const result = await request(path, {
      method: "POST",
      headers: { Authorization: "Bearer test-user-token", "X-Forwarded-For": CLIENT_IP },
      body: JSON.stringify(SUBMISSION),
    });
    expect(result.status).toBe(503);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(get).not.toHaveBeenCalled();
    expect(put).not.toHaveBeenCalled();
  });

  test("charges only after configuration and signing succeed, and fails closed on KV writes", async () => {
    readyGitHub();
    settings.S3_ENDPOINT = "http://invalid";
    expect((await post(path, SUBMISSION)).status).toBe(502);
    expect(put).not.toHaveBeenCalled();

    readyGitHub();
    settings.S3_ENDPOINT = new URL(S3).origin;
    put.mockRejectedValueOnce(new Error("KV write limit"));
    const result = await post(path, SUBMISSION);
    expect(result.status).toBe(503);
    expect(await result.json()).not.toHaveProperty("uploads");
    expect(put).toHaveBeenCalledTimes(1);
  });

  test("allows the exact configured daily byte limit", async () => {
    settings.MAX_GLOBAL_DAILY_BYTES = "100";
    get.mockImplementation(async (name) => name === GLOBAL_KEY ? "40" : null);
    readyGitHub();
    expect((await post(path, SUBMISSION)).status).toBe(200);
    expect(put).toHaveBeenCalledWith(GLOBAL_KEY, "100", { expirationTtl: 86400 });
  });
});

describe("anonymous submissions", () => {
  const challengePath = "/api/submit/challenge";
  const presignPath = "/api/submit/presign";
  const prPath = "/api/submit/pr";

  test("issues distinct five-minute HMAC challenges without contacting KV", async () => {
    const nonces = new Set<string>();
    for (const difficulty of [18, 18, 13]) {
      if (difficulty !== 18) settings.ANON_POW_DIFFICULTY = String(difficulty);
      const response = await request(challengePath, { headers: { Origin: ORIGIN } });
      expect(response.status).toBe(200);
      expect(response.headers.get("Access-Control-Allow-Origin")).toBe(ORIGIN);
      const body = await response.json<{ challenge: string; difficulty: number; expires_in: number }>();
      const [exp, bits, nonce, sig] = body.challenge.split(".");
      expect(body).toMatchObject({ difficulty, expires_in: 300 });
      expect([exp, bits]).toEqual([String(epoch() + 300), String(difficulty)]);
      expect(nonce).toMatch(/^[a-f0-9]{32}$/);
      nonces.add(nonce!);
      expect(sig).toBe(sign(`pow-v1:${exp}:${bits}:${nonce}`));
    }
    expect(nonces.size).toBe(3);
    expect(get).not.toHaveBeenCalled();
    expect(put).not.toHaveBeenCalled();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  test("can disable all three anonymous endpoints while retaining GitHub presign", async () => {
    settings.ALLOW_ANONYMOUS_SUBMISSIONS = "false";
    for (const response of [
      await request(challengePath),
      await anonymousPost(presignPath, SUBMISSION),
      await anonymousPost(prPath, prBody(ANON_STAGING_ID, null), anonymousToken()),
    ]) {
      expect(response.status).toBe(403);
      expect(await response.json()).toEqual({ error: "anonymous submissions are disabled" });
    }
    expect(get).not.toHaveBeenCalled();
    expect(put).not.toHaveBeenCalled();
    readyGitHub();
    expect((await post(presignPath, SUBMISSION)).status).toBe(200);
  });

  test.each([300, 0])("signs scoped uploads and enforces replay protection with %i seconds left", async (seconds) => {
    settings.ANON_POW_DIFFICULTY = "13";
    const pow = proof(epoch() + seconds, 13);
    const state = new Map([[ANON_IP_KEY, "19"], [GLOBAL_KEY, "40"]]);
    get.mockImplementation(async (key) => state.get(key) ?? null);
    put.mockImplementation(async (key, value) => { state.set(key, value); });
    const response = await anonymousPost(presignPath, { ...SUBMISSION, pow });
    expect(response.status).toBe(200);
    const body = await response.json<{
      staging_id: string; github_login: null; expires_in: number; submission_token: string; uploads: { url: string }[];
    }>();
    expect(body.staging_id).toMatch(/^_anon\/[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/);
    expect(body.github_login).toBeNull();
    expect(body.submission_token).toBe(anonymousToken(body.staging_id, SLUG, epoch() + body.expires_in));
    expect(body.uploads).toHaveLength(SUBMISSION.files.length);
    expect(body.uploads[0]?.url).toContain(`/staging/${body.staging_id}/bundle.json?`);
    const replayKey = `pow:${pow.challenge.split(".")[2]}`;
    expect(get.mock.calls.flat()).toEqual([replayKey, ANON_IP_KEY, GLOBAL_KEY]);
    expect(put.mock.calls).toEqual([
      [replayKey, "1", { expirationTtl: Math.max(60, seconds) }],
      [GLOBAL_KEY, "100", { expirationTtl: 86400 }],
      [ANON_IP_KEY, "20", { expirationTtl: 86400 }],
    ]);
    const repeated = await anonymousPost(presignPath, { ...SUBMISSION, pow });
    expect(repeated.status).toBe(409);
    expect(await repeated.json()).toEqual({ error: "challenge already used" });
    expect(put).toHaveBeenCalledTimes(3);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  test("rejects malformed, tampered, expired, weak, or unsolved challenges before accessing KV", async () => {
    settings.ANON_POW_DIFFICULTY = "13";
    const valid = proof(epoch() + 300, 13);
    const badSolution = "unsolved";
    expect(createHash("sha256").update(`${valid.challenge}:${badSolution}`).digest().readUInt16BE() >> 3).not.toBe(0);
    for (const pow of [
      undefined, { ...valid, solution: 42 }, { ...valid, solution: badSolution },
      { ...valid, challenge: valid.challenge.replace(".13.", ".14.") }, proof(epoch() - 1, 13), proof(),
    ]) {
      expect((await anonymousPost(presignPath, { ...SUBMISSION, pow })).status).toBe(400);
    }
    expect(get).not.toHaveBeenCalled();
    expect(put).not.toHaveBeenCalled();
  });

  test.each([
    [ANON_IP_KEY, "20", "daily anonymous IP submission limit reached"],
    [GLOBAL_KEY, "1610612700", "daily global staging limit reached"],
  ])("enforces the applicable anonymous quota before issuing uploads (%s)", async (key, count, error) => {
    settings.ANON_POW_DIFFICULTY = "12";
    get.mockImplementation(async (requested) => requested === key ? count : null);
    const response = await anonymousPost(presignPath, { ...SUBMISSION, pow: proof() });
    expect(response.status).toBe(429);
    expect(await response.json()).toEqual({ error });
    expect(put).not.toHaveBeenCalled();
  });

  test("rejects missing, expired, mismatched, and forged PR tokens and attribution claims before HEAD", async () => {
    const body = prBody(ANON_STAGING_ID, null);
    const missing = await anonymousPost(prPath, body);
    expect(missing.status).toBe(401);
    expect(await missing.json()).toEqual({ error: "GitHub bearer token or anonymous submission token required" });
    for (const token of [
      "", anonymousToken(ANON_STAGING_ID, SLUG, epoch() - 1),
      anonymousToken(STAGING_ID), anonymousToken(ANON_STAGING_ID, "arxiv_2501.12948"),
      `${epoch() + 60}.${"0".repeat(64)}`,
    ]) {
      const response = await anonymousPost(prPath, body, token);
      expect(response.status).toBe(401);
      expect(await response.json()).toEqual({ error: "invalid or expired submission token" });
    }
    for (const [stagingId, contributor] of [[ANON_STAGING_ID, "Alice"], [STAGING_ID, null]] as const) {
      const response = await anonymousPost(prPath, prBody(stagingId, contributor), anonymousToken(stagingId));
      expect(response.status).toBe(403);
      expect(await response.json()).toEqual({ error: "anonymous submission cannot claim a GitHub login" });
    }
    expect(fetchMock).not.toHaveBeenCalled();
  });

  test("an Authorization header takes precedence over a valid anonymous token", async () => {
    const response = await request(prPath, {
      method: "POST",
      headers: { Authorization: "", "X-Submission-Token": anonymousToken() },
      body: JSON.stringify(prBody(ANON_STAGING_ID, null)),
    });
    expect(response.status).toBe(401);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  test("rejects a valid token when the manifest files differ from the presigned list", async () => {
    const body = prBody(ANON_STAGING_ID, null);
    body.manifest.files = [BUNDLE, { ...PDF, sha256: "b".repeat(64) }, SVG];
    const response = await anonymousPost(prPath, body, anonymousToken());
    expect(response.status).toBe(401);
    expect(await response.json()).toEqual({ error: "invalid or expired submission token" });
    expect(get).not.toHaveBeenCalled();
    expect(put).not.toHaveBeenCalled();
    expect(fetchMock).not.toHaveBeenCalled();
  });
});

describe("submit PR", () => {
  const path = "/api/submit/pr";

  test("rejects invalid, mismatched and traversal ids, unsafe manifest slug or malformed file lists", async () => {
    const good = prBody();
    for (const payload of [
      prBody("alice/../victim"), prBody("Alice/" + STAGING_ID.split("/")[1]), prBody("alice/not-a-uuid"),
      { ...good, manifest: { ...good.manifest, staging_id: STAGING_ID + "x" } },
      { ...good, manifest: { ...good.manifest, slug: "../unsafe" } },
      { ...good, manifest: { ...good.manifest, revision: "not-a-revision" } },
      { ...good, manifest: { ...good.manifest, files: [] } },
    ]) {
      expect((await post(path, payload)).status).toBe(400);
    }
    expect(fetchMock).not.toHaveBeenCalled();
  });

  test.each([prBody(STAGING_ID.replace("alice", "victim")), prBody(STAGING_ID, "victim"), prBody(ANON_STAGING_ID, null)])(
    "rejects owner hijacks before S3 or GitHub App calls %#", async (body) => {
      readyGitHub();
      expect((await post(path, body)).status).toBe(403);
      expect(fetchMock).toHaveBeenCalledTimes(1);
      expect(put).not.toHaveBeenCalled();
    },
  );

  test.each([[404, 404], [401, 502]])("requires a present staging bundle before creating a branch %i", async (status, code) => {
    readyGitHub();
    fetchMock.mockResolvedValueOnce(new Response(null, { status }));
    expect((await post(path, prBody())).status).toBe(code);
    const head = calledRequest(1);
    expect(head.url).toBe(`${S3}/staging/${STAGING_ID}/bundle.json`);
    expect(head.method).toBe("HEAD");
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });
});

describe("GitHub App pull request flow", () => {
  const path = "/api/submit/pr";
  const branch = `submit/${SLUG}-${REV}`;
  const ref = "b".repeat(40);
  const fileSha = "c".repeat(40);
  const repo = "https://api.github.com/repos/example/paperflow-library";
  const pr = { number: 18, html_url: "https://github.com/example/paperflow-library/pull/18" };
  const key = generateKeyPairSync("rsa", { modulusLength: 2048 });

  function appFlow(keyFormat: "pkcs1" | "pkcs8" = "pkcs1", attributed = true) {
    settings.GITHUB_APP_PRIVATE_KEY = key.privateKey.export({ format: "pem", type: keyFormat }).toString();
    if (attributed) readyGitHub();
    fetchMock.mockResolvedValueOnce(new Response(null))
      .mockResolvedValueOnce(Response.json({ token: "installation-token" }))
      .mockResolvedValueOnce(Response.json({ object: { sha: ref } }));
  }

  test.each([
    ["pkcs1", SUBMISSION.canonical_key, SLUG],
    ["pkcs8", SUBMISSION.canonical_key, SLUG],
    ["pkcs1", LEGACY_ARXIV_KEY, LEGACY_ARXIV_SLUG],
  ] as const)("exchanges a verified RS256 JWT from %s and opens a single-file PR for %s", async (keyFormat, canonicalKey, slug) => {
    appFlow(keyFormat);
    fetchMock.mockResolvedValueOnce(new Response(null, { status: 201 }))
      .mockResolvedValueOnce(new Response(null, { status: 404 }))
      .mockResolvedValueOnce(new Response(null, { status: 201 }))
      .mockResolvedValueOnce(Response.json(pr, { status: 201 }));

    const body = prBody();
    body.manifest.canonical_key = canonicalKey;
    body.manifest.slug = slug;
    const branch = `submit/${slug}-${REV}`;
    const response = await post(path, body);
    expect(response.status).toBe(201);
    expect(response.headers.get("Access-Control-Allow-Origin")).toBe(ORIGIN);
    expect(response.headers.get("Vary")).toBe("Origin");
    expect(await response.json()).toEqual({ pr_number: 18, pr_url: pr.html_url, branch });

    const exchange = calledRequest(2);
    expect(exchange.url).toBe("https://api.github.com/app/installations/54321/access_tokens");
    expect(exchange.redirect).toBe("manual");
    const [heading, claims, signature] = exchange.headers.get("Authorization")!.slice(7).split(".");
    expect(JSON.parse(Buffer.from(heading!, "base64url").toString())).toEqual({ alg: "RS256", typ: "JWT" });
    expect(JSON.parse(Buffer.from(claims!, "base64url").toString())).toEqual({
      iss: "12345", iat: Date.now() / 1000 - 60, exp: Date.now() / 1000 + 540,
    });
    expect(verify("RSA-SHA256", Buffer.from(`${heading}.${claims}`), key.publicKey,
      Buffer.from(signature!, "base64url"))).toBe(true);
    expect(await exchange.json()).toEqual({
      repositories: ["paperflow-library"], permissions: { contents: "write", pull_requests: "write" },
    });
    expect(calledRequest(3).url).toBe(`${repo}/git/ref/heads/main`);
    const create = calledRequest(4);
    expect(create.url).toBe(`${repo}/git/refs`);
    expect(await create.json()).toEqual({ ref: `refs/heads/${branch}`, sha: ref });

    const write = calledRequest(6);
    expect(write.url).toBe(`${repo}/contents/papers/${slug}/manifest.json`);
    expect(write.method).toBe("PUT");
    expect(write.headers.get("Authorization")).toBe("Bearer installation-token");
    const payload = await write.json<{ content: string; branch: string; sha?: string }>();
    expect(payload.branch).toBe(branch);
    expect(payload.sha).toBeUndefined();
    expect(JSON.parse(Buffer.from(payload.content, "base64").toString())).toEqual(body.manifest);

    const open = calledRequest(7);
    expect(open.url).toBe(`${repo}/pulls`);
    expect(await open.json()).toMatchObject({
      head: branch, base: "main", title: `A paper with a 中文 title (${slug})`,
      body: "Submitted by @Alice through PaperFlow.",
    });
    expect(fetchMock).toHaveBeenCalledTimes(8);
    expect(put).not.toHaveBeenCalled();
  });

  test("binds an anonymous token to the first manifest and returns the same PR for an exact retry", async () => {
    const state = new Map<string, string>();
    get.mockImplementation(async (key) => state.get(key) ?? null);
    put.mockImplementation(async (key, value) => { state.set(key, value); });
    appFlow("pkcs1", false);
    fetchMock.mockResolvedValueOnce(new Response(null, { status: 201 }))
      .mockResolvedValueOnce(new Response(null, { status: 404 }))
      .mockResolvedValueOnce(new Response(null, { status: 201 }))
      .mockResolvedValueOnce(Response.json(pr, { status: 201 }));
    const body = prBody(ANON_STAGING_ID, null);
    const token = anonymousToken();
    const response = await anonymousPost(path, body, token);
    expect(response.status).toBe(201);
    expect(await response.json()).toEqual({ pr_number: 18, pr_url: pr.html_url, branch });
    expect(calledRequest(0).url).toBe(`${S3}/staging/${ANON_STAGING_ID}/bundle.json`);
    expect(calledRequest(0).method).toBe("HEAD");
    const payload = await calledRequest(5).json<{ content: string }>();
    expect(JSON.parse(Buffer.from(payload.content, "base64").toString())).toEqual(body.manifest);
    expect(await calledRequest(6).json()).toMatchObject({ body: "Submitted anonymously through PaperFlow." });
    expect(fetchMock).toHaveBeenCalledTimes(7);
    const prKey = `anon-pr:${ANON_STAGING_ID}`;
    expect(put).toHaveBeenCalledWith(prKey, hashJson(body.manifest), { expirationTtl: 86400 });
    expect(put.mock.invocationCallOrder[0]).toBeLessThan(fetchMock.mock.invocationCallOrder[1]!);

    for (const change of [{ revision: "112345abcdef" }, { title: "A different title" }]) {
      const replay = await anonymousPost(path, { ...body, manifest: { ...body.manifest, ...change } }, token);
      expect(replay.status).toBe(409);
      expect(await replay.json()).toEqual({ error: "submission already bound to another manifest" });
    }
    expect(fetchMock).toHaveBeenCalledTimes(7);

    appFlow("pkcs1", false);
    fetchMock.mockResolvedValueOnce(Response.json({ message: "Reference already exists" }, { status: 422 }))
      .mockResolvedValueOnce(Response.json({ encoding: "base64", content: payload.content }))
      .mockResolvedValueOnce(Response.json([pr]));
    const retry = await anonymousPost(path, body, token);
    expect(retry.status).toBe(201);
    expect(await retry.json()).toEqual({ pr_number: 18, pr_url: pr.html_url, branch });
    expect(calledRequest(12).url).toContain("/pulls?head=");
    expect(fetchMock).toHaveBeenCalledTimes(13);
    expect(put).toHaveBeenCalledTimes(1);
  });

  test("suffixes a branch collision and uses the existing manifest's SHA on update", async () => {
    appFlow();
    fetchMock.mockResolvedValueOnce(Response.json({ message: "Reference already exists" }, { status: 422 }))
      .mockResolvedValueOnce(new Response(null, { status: 404 }))
      .mockResolvedValueOnce(new Response(null, { status: 201 }))
      .mockResolvedValueOnce(Response.json({ type: "file", sha: fileSha }))
      .mockResolvedValueOnce(new Response(null))
      .mockResolvedValueOnce(Response.json(pr, { status: 201 }));
    const suffixed = `${branch}-${STAGING_ID.slice(-12)}`;
    const result = await post(path, prBody());
    expect(result.status).toBe(201);
    expect(await result.json()).toMatchObject({ branch: suffixed });
    expect(await calledRequest(6).json()).toEqual({ ref: `refs/heads/${suffixed}`, sha: ref });
    expect(await calledRequest(8).json()).toMatchObject({ sha: fileSha, branch: suffixed });
  });

  test("returns the existing PR for an exact submission retry", async () => {
    appFlow();
    const body = prBody();
    const content = Buffer.from(JSON.stringify(body.manifest, null, 2) + "\n").toString("base64");
    fetchMock.mockResolvedValueOnce(Response.json({ message: "Reference already exists" }, { status: 422 }))
      .mockResolvedValueOnce(Response.json({ encoding: "base64", content }))
      .mockResolvedValueOnce(Response.json([pr]));
    const result = await post(path, body);
    expect(result.status).toBe(201);
    expect(await result.json()).toMatchObject({ pr_number: 18, branch });
    expect(calledRequest(6).url).toContain("/pulls?head=example%3Asubmit%2F");
    expect(calledRequest(6).method).toBe("GET");
    expect(fetchMock).toHaveBeenCalledTimes(7);
  });

  test("aborts on a rejected ref that is not a name collision", async () => {
    appFlow();
    fetchMock.mockResolvedValueOnce(Response.json({ message: "Validation failed" }, { status: 422 }));
    expect((await post(path, prBody())).status).toBe(502);
    expect(fetchMock).toHaveBeenCalledTimes(5);
  });

  test("removes a newly created branch if the commit fails before opening the PR", async () => {
    appFlow();
    fetchMock.mockResolvedValueOnce(new Response(null, { status: 201 }))
      .mockResolvedValueOnce(new Response(null, { status: 404 }))
      .mockResolvedValueOnce(new Response(null, { status: 409 }))
      .mockResolvedValueOnce(new Response(null, { status: 204 }));
    expect((await post(path, prBody())).status).toBe(502);
    expect(calledRequest(7).url).toBe(`${repo}/git/refs/heads/${branch}`);
    expect(calledRequest(7).method).toBe("DELETE");
    expect(fetchMock).toHaveBeenCalledTimes(8);
  });

  test("stops at the token exchange if the App is denied", async () => {
    settings.GITHUB_APP_PRIVATE_KEY = key.privateKey.export({ type: "pkcs1", format: "pem" }).toString();
    readyGitHub();
    fetchMock.mockResolvedValueOnce(new Response(null)).mockResolvedValueOnce(new Response(null, { status: 403 }));
    expect((await post(path, prBody())).status).toBe(502);
    expect(fetchMock).toHaveBeenCalledTimes(3);
  });
});
