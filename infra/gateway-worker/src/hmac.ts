const encoder = new TextEncoder();

export async function verifyPreviewToken(secret: string, pr: string, token: string): Promise<boolean> {
  const match = /^(\d{1,15})\.([a-f\d]{64})$/.exec(token);
  if (!secret || !match?.[1] || !match[2] || Math.floor(Date.now() / 1000) > Number(match[1])) {
    return false;
  }
  const key = await crypto.subtle.importKey("raw", encoder.encode(secret), {
    name: "HMAC",
    hash: "SHA-256",
  }, false, ["verify"]);
  const signature = new Uint8Array(32);
  for (let i = 0; i < signature.length; i++) {
    signature[i] = Number.parseInt(match[2].slice(i * 2, i * 2 + 2), 16);
  }
  return crypto.subtle.verify("HMAC", key, signature, encoder.encode(`pr:${pr}:${match[1]}`));
}

export async function matchesSecret(secret: string, supplied: string | null): Promise<boolean> {
  if (!secret || !supplied) return false;
  const [expected, actual] = await Promise.all([
    crypto.subtle.digest("SHA-256", encoder.encode(secret)),
    crypto.subtle.digest("SHA-256", encoder.encode(supplied)),
  ]);
  return crypto.subtle.timingSafeEqual(expected, actual);
}
