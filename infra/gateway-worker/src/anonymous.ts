import { signHmac, verifyHmac } from "./hmac";
import { HttpError, type Env } from "./types";
import { configInteger, hex, record } from "./validation";

const CHALLENGE_EXPIRY = 300;
const MAX_POW_DIFFICULTY = 24;
const encoder = new TextEncoder();

function difficultyFor(env: Env) {
  return Math.min(MAX_POW_DIFFICULTY, configInteger(env.ANON_POW_DIFFICULTY, 18, 12));
}

export function requireAnonymous(env: Env) {
  if (env.ALLOW_ANONYMOUS_SUBMISSIONS === "false") {
    throw new HttpError(403, "anonymous submissions are disabled");
  }
}

export async function issueChallenge(env: Env, now: number) {
  requireAnonymous(env);
  const exp = now + CHALLENGE_EXPIRY;
  const difficulty = difficultyFor(env);
  const nonce = hex(crypto.getRandomValues(new Uint8Array(16)).buffer);
  const sig = await signHmac(env.PREVIEW_HMAC_SECRET, `pow-v1:${exp}:${difficulty}:${nonce}`);
  return { challenge: `${exp}.${difficulty}.${nonce}.${sig}`, difficulty, expires_in: CHALLENGE_EXPIRY };
}

function leadingZeroBits(digest: ArrayBuffer): number {
  let bits = 0;
  for (const byte of new Uint8Array(digest)) {
    if (byte) return bits + Math.clz32(byte) - 24;
    bits += 8;
  }
  return bits;
}

export async function verifyChallenge(env: Env, pow: unknown, now: number) {
  if (!record(pow) || typeof pow.challenge !== "string" || typeof pow.solution !== "string" ||
      !pow.solution || pow.solution.length > 128) {
    throw new HttpError(400, "invalid proof of work");
  }
  const [, exp, difficulty, nonce, sig] =
    /^(\d{1,15})\.(\d{1,3})\.([a-f\d]{32})\.([a-f\d]{64})$/.exec(pow.challenge) ?? [];
  if (!exp || !difficulty || !nonce || !sig || Number(exp) < now || Number(difficulty) < difficultyFor(env) ||
      !await verifyHmac(env.PREVIEW_HMAC_SECRET, `pow-v1:${exp}:${difficulty}:${nonce}`, sig)) {
    throw new HttpError(400, "invalid or expired proof-of-work challenge");
  }
  const digest = await crypto.subtle.digest("SHA-256", encoder.encode(`${pow.challenge}:${pow.solution}`));
  if (leadingZeroBits(digest) < Number(difficulty)) throw new HttpError(400, "invalid proof-of-work solution");
  return { replayKey: `pow:${nonce}`, ttl: Math.max(60, Number(exp) - now) };
}

export async function hashJson(value: object) {
  return hex(await crypto.subtle.digest("SHA-256", encoder.encode(JSON.stringify(value))));
}

function submissionMessage(stagingId: string, slug: string, filesDigest: string, expires: string | number) {
  return `anon-submit-v1:${stagingId}:${slug}:${filesDigest}:${expires}`;
}

export async function issueSubmissionToken(env: Env, stagingId: string, slug: string, filesDigest: string, expires: number) {
  const sig = await signHmac(env.PREVIEW_HMAC_SECRET, submissionMessage(stagingId, slug, filesDigest, expires));
  return `${expires}.${sig}`;
}

export async function verifySubmissionToken(
  env: Env, stagingId: string, slug: string, filesDigest: string, token: string, now: number,
) {
  const [, exp, sig] = /^(\d{1,15})\.([a-f\d]{64})$/.exec(token) ?? [];
  if (!exp || !sig || Number(exp) < now ||
      !await verifyHmac(env.PREVIEW_HMAC_SECRET, submissionMessage(stagingId, slug, filesDigest, exp), sig)) {
    throw new HttpError(401, "invalid or expired submission token");
  }
}
