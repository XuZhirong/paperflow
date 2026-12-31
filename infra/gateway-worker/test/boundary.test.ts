import { createHmac } from "node:crypto";
import { describe, expect, test } from "vitest";
import { issueChallenge, verifyChallenge } from "../src/anonymous";
import type { Env } from "../src/types";
import { HttpError } from "../src/types";
import { validatePresign, validatePreviewIndex, validateSubmission } from "../src/validation";

const SLUG = "arxiv_2512.12345";
const REV = "012345abcdef";
const STAGING_ID = "alice/1b9e8273-c222-4e28-984c-e7c7964c905a";
const SHA = "a".repeat(64);
const BUNDLE = { path: "bundle.json", size: 10, sha256: SHA, content_type: "application/json" };

function makeEnv(patch: Partial<Env> = {}): Env {
  return {
    ALLOWED_ORIGINS: "https://paperflow.nowlab.app",
    PUBLIC_BUCKET_BASE_URL: "https://paperflow-cdn.nowlab.app",
    S3_ENDPOINT: "https://0123456789abcdef0123456789abcdef.r2.cloudflarestorage.com",
    S3_REGION: "auto",
    STAGING_BUCKET: "nowlab-paperflow-staging",
    STAGING_S3_ACCESS_KEY_ID: "example-key-id",
    STAGING_S3_SECRET_ACCESS_KEY: "example-signing-key",
    PREVIEW_HMAC_SECRET: "preview-secret-for-boundary-tests",
    INTERNAL_CI_SECRET: "internal-secret-for-tests",
    SUBMISSION_LIMITS: {} as KVNamespace,
    GITHUB_APP_ID: "12345",
    GITHUB_APP_INSTALLATION_ID: "54321",
    GITHUB_APP_PRIVATE_KEY: "",
    LIBRARY_REPO_OWNER: "example",
    LIBRARY_REPO_NAME: "paperflow-library",
    ...patch,
  };
}

describe("case-insensitive file path deduplication", () => {
  const upperAsset = { path: "assets/Figure.svg", size: 30, sha256: SHA, content_type: "image/svg+xml" };
  const lowerAsset = { path: "assets/figure.svg", size: 30, sha256: SHA, content_type: "image/svg+xml" };
  const distinctAsset = { path: "assets/figure_2.svg", size: 30, sha256: SHA, content_type: "image/svg+xml" };

  test("rejects case-insensitive duplicate asset paths in validatePresign", async () => {
    await expect(
      validatePresign({
        canonical_key: "arxiv:2512.12345",
        slug: SLUG,
        files: [BUNDLE, upperAsset, lowerAsset],
      }),
    ).rejects.toMatchObject({ status: 400, message: "invalid or duplicate file entry" });

    const ok = await validatePresign({
      canonical_key: "arxiv:2512.12345",
      slug: SLUG,
      files: [BUNDLE, upperAsset, distinctAsset],
    });
    expect(ok.files).toHaveLength(3);
  });

  test("rejects case-insensitive duplicate asset paths in validateSubmission", async () => {
    await expect(
      validateSubmission({
        staging_id: STAGING_ID,
        manifest: {
          staging_id: STAGING_ID,
          slug: SLUG,
          revision: REV,
          canonical_key: "arxiv:2512.12345",
          contributor: { github_login: "alice" },
          files: [BUNDLE, upperAsset, lowerAsset],
        },
      }),
    ).rejects.toMatchObject({ status: 400, message: "invalid or duplicate file entry" });
  });

  test("rejects case-insensitive duplicate asset paths in validatePreviewIndex", () => {
    expect(() =>
      validatePreviewIndex({
        head_sha: "b".repeat(40),
        slug: SLUG,
        staging_id: STAGING_ID,
        files: {
          "bundle.json": BUNDLE,
          "assets/Figure.svg": upperAsset,
          "assets/figure.svg": lowerAsset,
        },
      }),
    ).toThrow(HttpError);
  });
});

describe("ANON_POW_DIFFICULTY upper bound cap", () => {
  const now = 1_767_000_000;

  test.each([
    [undefined, 18],
    ["12", 12],
    ["20", 20],
    ["24", 24],
    ["25", 24],
    ["32", 24],
    ["999", 24],
  ])("caps ANON_POW_DIFFICULTY=%s to %i in issueChallenge", async (raw, expected) => {
    const env = makeEnv(raw === undefined ? {} : { ANON_POW_DIFFICULTY: raw });
    const issued = await issueChallenge(env, now);
    expect(issued.difficulty).toBe(expected);
    const [, bits] = issued.challenge.split(".");
    expect(Number(bits)).toBe(expected);
  });

  test("still rejects values below min (12) or non-integers with 503", async () => {
    await expect(issueChallenge(makeEnv({ ANON_POW_DIFFICULTY: "11" }), now))
      .rejects.toMatchObject({ status: 503 });
    await expect(issueChallenge(makeEnv({ ANON_POW_DIFFICULTY: "abc" }), now))
      .rejects.toMatchObject({ status: 503 });
  });

  test("verifyChallenge enforces the capped difficulty (24) when env exceeds 24", async () => {
    const env = makeEnv({ ANON_POW_DIFFICULTY: "32" });
    const exp = now + 300;
    const nonce = "ab".repeat(16);
    const sig23 = createHmac("sha256", env.PREVIEW_HMAC_SECRET)
      .update(`pow-v1:${exp}:23:${nonce}`)
      .digest("hex");
    await expect(
      verifyChallenge(env, { challenge: `${exp}.23.${nonce}.${sig23}`, solution: "0" }, now),
    ).rejects.toMatchObject({ status: 400, message: "invalid or expired proof-of-work challenge" });
  });
});
