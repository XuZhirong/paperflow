import { AwsClient } from "aws4fetch";
import type { Env, UploadFile } from "./types";

export const UPLOAD_EXPIRY = 900;
const OBJECT_HEADERS = ["Accept-Ranges", "Content-Range", "Content-Length", "ETag", "Last-Modified", "Content-Type"];

function sha256HexToBase64(hex: string): string {
  const bytes = new Uint8Array(hex.length / 2);
  for (let i = 0; i < bytes.length; i++) {
    bytes[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  }
  return btoa(String.fromCharCode(...bytes));
}

export class StagingBucket {
  private readonly signer: AwsClient;
  private readonly base: string;

  constructor(env: Env) {
    if (!env.STAGING_S3_ACCESS_KEY_ID || !env.STAGING_S3_SECRET_ACCESS_KEY || !env.S3_REGION) {
      throw new Error("missing staging credentials or region");
    }
    this.signer = new AwsClient({
      accessKeyId: env.STAGING_S3_ACCESS_KEY_ID,
      secretAccessKey: env.STAGING_S3_SECRET_ACCESS_KEY,
      service: "s3",
      region: env.S3_REGION,
    });
    const endpoint = new URL(env.S3_ENDPOINT);
    if (endpoint.protocol !== "https:" || endpoint.username || endpoint.password ||
        endpoint.pathname !== "/" || endpoint.search || endpoint.hash ||
        !/^[a-z0-9-]{6,63}$/.test(env.STAGING_BUCKET)) {
      throw new Error("invalid staging endpoint");
    }
    this.base = `${endpoint.origin}/${env.STAGING_BUCKET}/`;
  }

  private url(key: string): URL {
    return new URL(this.base + key.split("/").map(encodeURIComponent).join("/"));
  }

  async read(key: string, method: "GET" | "HEAD", request?: Request, conditional = false) {
    const headers = new Headers();
    for (const name of conditional ? ["Range", "If-None-Match"] : ["Range"]) {
      const value = request?.headers.get(name);
      if (value !== undefined && value !== null) headers.set(name, value);
    }
    const init = { method, headers, redirect: "manual" as const, cache: "no-store" };
    const signed = await this.signer.sign(this.url(key).toString(), init);
    return fetch(signed);
  }

  async presign(stagingId: string, file: UploadFile) {
    const url = this.url(`staging/${stagingId}/${file.path}`);
    url.searchParams.set("X-Amz-Expires", String(UPLOAD_EXPIRY));
    const headers = {
      "Content-Type": file.content_type,
      "Content-Length": String(file.size),
      "x-amz-checksum-sha256": sha256HexToBase64(file.sha256),
    };
    const signed = await this.signer.sign(url.toString(), {
      method: "PUT",
      headers,
      aws: { signQuery: true, allHeaders: true },
    });
    return { path: file.path, url: signed.url, headers };
  }
}

export function streamObject(upstream: Response, method: string, headers: Headers, type?: string): Response {
  for (const name of OBJECT_HEADERS) {
    const value = upstream.headers.get(name);
    if (value !== null) headers.set(name, value);
  }
  if (type) headers.set("Content-Type", type);
  const body = method === "HEAD" || upstream.status === 304 ? null : upstream.body;
  return new Response(body, { status: upstream.status, headers });
}
