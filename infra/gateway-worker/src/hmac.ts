import { hex } from "./validation";

const encoder = new TextEncoder();
const hmac = { name: "HMAC", hash: "SHA-256" };

export async function signHmac(secret: string, message: string): Promise<string> {
  const key = await crypto.subtle.importKey("raw", encoder.encode(secret), hmac, false, ["sign"]);
  return hex(await crypto.subtle.sign("HMAC", key, encoder.encode(message)));
}

export async function verifyHmac(secret: string, message: string, signature: string): Promise<boolean> {
  if (!secret || !/^[a-f\d]{64}$/.test(signature)) return false;
  const key = await crypto.subtle.importKey("raw", encoder.encode(secret), hmac, false, ["verify"]);
  const bytes = new Uint8Array(32);
  for (let i = 0; i < bytes.length; i++) {
    bytes[i] = Number.parseInt(signature.slice(i * 2, i * 2 + 2), 16);
  }
  return crypto.subtle.verify("HMAC", key, bytes, encoder.encode(message));
}

export async function verifyPreviewToken(secret: string, pr: string, token: string): Promise<boolean> {
  const match = /^(\d{1,15})\.([a-f\d]{64})$/.exec(token);
  if (!match?.[1] || !match[2] || Math.floor(Date.now() / 1000) > Number(match[1])) {
    return false;
  }
  return verifyHmac(secret, `pr:${pr}:${match[1]}`, match[2]);
}

export async function matchesSecret(secret: string, supplied: string | null): Promise<boolean> {
  if (!secret || !supplied) return false;
  const [expected, actual] = await Promise.all([
    crypto.subtle.digest("SHA-256", encoder.encode(secret)),
    crypto.subtle.digest("SHA-256", encoder.encode(supplied)),
  ]);
  return crypto.subtle.timingSafeEqual(expected, actual);
}
