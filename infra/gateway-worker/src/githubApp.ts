import { HttpError } from "./types";
import type { Env, SubmissionManifest } from "./types";
import { isLogin, record } from "./validation";

const API = "https://api.github.com";
const encoder = new TextEncoder();
const GIT_SHA = /^[a-f0-9]{40}$/;

function githubRequest(path: string, token: string, method = "GET", body?: unknown) {
  return fetch(API + path, {
    method,
    redirect: "manual",
    headers: {
      Accept: "application/vnd.github+json",
      Authorization: `Bearer ${token}`,
      "User-Agent": "PaperFlow-Gateway",
      "X-GitHub-Api-Version": "2022-11-28",
      ...(body === undefined ? {} : { "Content-Type": "application/json" }),
    },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
}

async function githubJson(response: Response): Promise<unknown> {
  if (!response.ok) throw new HttpError(502, "GitHub request failed");
  try {
    return await response.json();
  } catch {
    throw new HttpError(502, "invalid GitHub response");
  }
}

export function bearerToken(request: Request): string {
  const match = /^Bearer ([a-z\d_-]{1,512})$/i.exec(request.headers.get("Authorization") ?? "");
  if (!match?.[1]) throw new HttpError(401, "GitHub bearer token required");
  return match[1];
}

export async function githubUser(token: string): Promise<{ login: string; id: number; createdAt: number }> {
  const response = await githubRequest("/user", token);
  if (response.status === 401) throw new HttpError(401, "invalid GitHub token");
  const data = await githubJson(response);
  if (!record(data) || !isLogin(data.login) || typeof data.id !== "number" ||
      !Number.isSafeInteger(data.id) || data.id <= 0 ||
      typeof data.created_at !== "string" || !/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$/.test(data.created_at)) {
    throw new HttpError(502, "invalid GitHub identity");
  }
  const createdAt = Date.parse(data.created_at);
  if (!Number.isFinite(createdAt) || new Date(createdAt).toISOString() !== data.created_at.replace("Z", ".000Z") ||
      createdAt > Date.now()) {
    throw new HttpError(502, "invalid GitHub account creation time");
  }
  return { login: data.login, id: data.id, createdAt };
}

function base64(bytes: Uint8Array): string {
  let binary = "";
  for (let i = 0; i < bytes.length; i += 8192) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 8192));
  }
  return btoa(binary);
}

function base64url(bytes: Uint8Array): string {
  return base64(bytes).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function der(tag: number, bytes: Uint8Array): Uint8Array<ArrayBuffer> {
  // RSA key material is far below the 64 KiB limit of this length encoding.
  if (bytes.length > 65535) throw new Error("RSA key is too large");
  const length = bytes.length < 128 ? [bytes.length] :
    bytes.length < 256 ? [0x81, bytes.length] : [0x82, bytes.length >>> 8, bytes.length & 0xff];
  const header = [tag, ...length];
  const result = new Uint8Array(header.length + bytes.length);
  result.set(header);
  result.set(bytes, header.length);
  return result;
}

function privateKeyBytes(pem: string): Uint8Array<ArrayBuffer> {
  const match = /^-----BEGIN (RSA PRIVATE KEY|PRIVATE KEY)-----\s+([A-Za-z0-9+/=\s]+)\s+-----END \1-----$/.exec(pem.trim());
  if (!match?.[2]) throw new Error("invalid GitHub App private key PEM");
  const bytes = Uint8Array.from(atob(match[2].replace(/\s/g, "")), (character) => character.charCodeAt(0));
  if (match[1] === "PRIVATE KEY") return bytes;

  // GitHub downloads PKCS#1 PEMs. WebCrypto imports PKCS#8.
  const versionAndRsaIdentifier = [0x02, 0x01, 0x00, 0x30, 0x0d, 0x06, 0x09,
    0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x01, 0x01, 0x05, 0x00];
  const key = der(0x04, bytes);
  const info = new Uint8Array(versionAndRsaIdentifier.length + key.length);
  info.set(versionAndRsaIdentifier);
  info.set(key, versionAndRsaIdentifier.length);
  return der(0x30, info);
}

async function appJwt(env: Env): Promise<string> {
  const algorithm = "RSASSA-PKCS1-v1_5";
  const key = await crypto.subtle.importKey("pkcs8", privateKeyBytes(env.GITHUB_APP_PRIVATE_KEY), {
    name: algorithm,
    hash: "SHA-256",
  }, false, ["sign"]);
  const now = Math.floor(Date.now() / 1000);
  const heading = base64url(encoder.encode(JSON.stringify({ alg: "RS256", typ: "JWT" })));
  const claims = base64url(encoder.encode(JSON.stringify({ iat: now - 60, exp: now + 540, iss: env.GITHUB_APP_ID })));
  const payload = `${heading}.${claims}`;
  const signature = await crypto.subtle.sign(algorithm, key, encoder.encode(payload));
  return `${payload}.${base64url(new Uint8Array(signature))}`;
}

export async function openSubmission(env: Env, manifest: SubmissionManifest, login: string | null) {
  const owner = env.LIBRARY_REPO_OWNER;
  const repo = env.LIBRARY_REPO_NAME;
  if (!isLogin(owner) || !/^[a-z\d_.-]{1,100}$/i.test(repo) || repo === "." || repo === ".." ||
      !/^\d+$/.test(env.GITHUB_APP_ID) || !/^\d+$/.test(env.GITHUB_APP_INSTALLATION_ID)) {
    throw new HttpError(503, "invalid GitHub App configuration");
  }
  const installation = await githubJson(await githubRequest(
    `/app/installations/${env.GITHUB_APP_INSTALLATION_ID}/access_tokens`, await appJwt(env), "POST", {
      repositories: [repo],
      permissions: { contents: "write", pull_requests: "write" },
    },
  ));
  if (!record(installation) || typeof installation.token !== "string" || !installation.token) {
    throw new HttpError(502, "invalid GitHub installation token");
  }

  const token = installation.token;
  const base = `/repos/${owner}/${repo}`;
  const path = `/contents/papers/${manifest.slug}/manifest.json`;
  const json = JSON.stringify(manifest, null, 2) + "\n";
  const content = base64(encoder.encode(json));
  const preferredBranch = `submit/${manifest.slug}-${manifest.revision}`;
  const suffix = manifest.staging_id.slice(-12);
  const main = await githubJson(await githubRequest(`${base}/git/ref/heads/main`, token));
  if (!record(main) || !record(main.object) || typeof main.object.sha !== "string" || !GIT_SHA.test(main.object.sha)) {
    throw new HttpError(502, "invalid GitHub main ref");
  }

  function result(value: unknown, branch: string) {
    if (!record(value) || typeof value.number !== "number" || !Number.isSafeInteger(value.number) ||
        value.number < 1 || typeof value.html_url !== "string" ||
        value.html_url.toLowerCase() !== `https://github.com/${owner}/${repo}/pull/${value.number}`.toLowerCase()) {
      throw new HttpError(502, "invalid GitHub pull request response");
    }
    return { pr_number: value.number, pr_url: value.html_url, branch };
  }

  for (const branch of [preferredBranch, `${preferredBranch}-${suffix}`]) {
    const create = await githubRequest(`${base}/git/refs`, token, "POST", {
      ref: `refs/heads/${branch}`,
      sha: main.object.sha,
    });
    if (!create.ok) {
      if (create.status !== 422) throw new HttpError(502, "GitHub branch creation failed");
      const conflict: unknown = await create.json().catch(() => null);
      if (!record(conflict) || conflict.message !== "Reference already exists") {
        throw new HttpError(502, "GitHub branch creation failed");
      }
      const existing = await githubRequest(`${base}${path}?ref=${encodeURIComponent(branch)}`, token);
      if (existing.status === 404) continue;
      const file = await githubJson(existing);
      if (record(file) && file.encoding === "base64" && typeof file.content === "string" &&
          file.content.replace(/\s/g, "") === content) {
        const query = new URLSearchParams({ head: `${owner}:${branch}`, base: "main", state: "all" });
        const pulls = await githubJson(await githubRequest(`${base}/pulls?${query}`, token));
        if (Array.isArray(pulls) && pulls.length > 0) return result(pulls[0], branch);
        // A prior request may still be opening this branch's PR.
        throw new HttpError(409, "submission branch already exists");
      }
      continue;
    }

    function pullRequestTitle(): string {
      const rawTitle = typeof manifest.title === "string" ? manifest.title : "";
      const cleanTitle = rawTitle.replace(/[\x00-\x1f\x7f]+/g, " ").replace(/\s+/g, " ").trim();
      if (!cleanTitle) return `Submit ${manifest.slug} (${manifest.revision})`;
      const shortTitle = cleanTitle.length > 96 ? `${cleanTitle.slice(0, 95).trimEnd()}…` : cleanTitle;
      const rawRef = (typeof manifest.arxiv_id === "string" && manifest.arxiv_id.trim()) ||
        (typeof manifest.doi === "string" && manifest.doi.trim()) || manifest.slug;
      const cleanRef = rawRef.replace(/[\x00-\x1f\x7f]+/g, "").trim();
      return `${shortTitle} (${cleanRef})`;
    }
    const prTitle = pullRequestTitle();

    try {
      const existing = await githubRequest(`${base}${path}?ref=${encodeURIComponent(branch)}`, token);
      let existingSha: string | undefined;
      if (existing.status !== 404) {
        const file = await githubJson(existing);
        if (!record(file) || file.type !== "file" || typeof file.sha !== "string" || !GIT_SHA.test(file.sha)) {
          throw new HttpError(502, "invalid GitHub manifest file");
        }
        existingSha = file.sha;
      }
      const commit = await githubRequest(base + path, token, "PUT", {
        message: `Add ${prTitle}`,
        content,
        branch,
        ...(existingSha ? { sha: existingSha } : {}),
      });
      if (!commit.ok) throw new HttpError(502, "GitHub manifest commit failed");
    } catch (cause) {
      // No PR request has been sent for this branch.
      await githubRequest(`${base}/git/refs/heads/${branch}`, token, "DELETE").catch(() => undefined);
      throw cause;
    }

    return result(await githubJson(await githubRequest(`${base}/pulls`, token, "POST", {
      title: prTitle,
      body: login === null ? "Submitted anonymously through PaperFlow." : `Submitted by @${login} through PaperFlow.`,
      head: branch,
      base: "main",
    })), branch);
  }
  throw new HttpError(409, "submission branches already exist");
}
