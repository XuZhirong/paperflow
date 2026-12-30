// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { base, data, gateway } from "../testFixtures/communityEdition";
import { isAllowedPaperAssetUrl } from "./assetUrl";
import { getPreviewParams, normalizePublicSource, setCustomSource } from "./runtime";

beforeEach(() => {
  vi.stubEnv("VITE_PUBLIC_DATA_URL", data);
  vi.stubEnv("VITE_SUBMIT_GATEWAY_URL", gateway);
});
afterEach(() => {
  localStorage.clear();
  window.history.replaceState(null, "", "/");
  vi.unstubAllEnvs();
});

it("allows only safe local paper asset routes", () => {
  vi.stubEnv("VITE_APP_MODE", "local");
  expect(isAllowedPaperAssetUrl("/api/papers/pap_123/assets/sub/fig-1.png?v=a12")).toBe(true);
  for (const bad of [
    "/api/papers/pap_123/assets/../private.png", "/api/papers/pap_123/assets/%2e%2e/private.png",
    "https://tracker.example/mark.png", "/api/papers/pap_123/state", "/api/papers/pap_123/assets/a.png?tracker=1",
  ]) expect(isAllowedPaperAssetUrl(bad), bad).toBe(false);
});

it("requires the exact active public URL prefix and rejects path bypasses", () => {
  vi.stubEnv("VITE_APP_MODE", "public");
  expect(isAllowedPaperAssetUrl(`${base}/assets/figure.webp`)).toBe(true);
  for (const bad of [
    `${data}extra/asset.webp`, `${base}/../asset.webp`, `${base}/%252e%252e/asset.webp`,
    `${base}/x%2fasset.webp`, `${base}/./asset.webp`, `${base}/x\\asset.webp`,
    "https://data.example.com.evil.example/published/asset.webp",
    "https://data.example.com@evil.example/published/asset.webp",
    "/api/papers/paper/assets/figure.webp", "//data.example.com/published/a.webp",
    "data:image/png;base64,AAAA",
  ]) expect(isAllowedPaperAssetUrl(bad), bad).toBe(false);
  setCustomSource(" https://library.example.org/mirror/ ");
  expect(isAllowedPaperAssetUrl("https://library.example.org/mirror/a.webp")).toBe(true);
  expect(isAllowedPaperAssetUrl(`${base}/assets/figure.webp`)).toBe(false);
  for (const bad of ["http://library.example.org", "https://127.0.0.1", "https://2130706433", "https://[::1]", "https://dev.local/x",
    "https://example.org/%2e%2e/data", "https://example.org/path?credential=value"]) expect(normalizePublicSource(bad)).toBeNull();
});

it("scopes preview assets to the active PR and signed request", () => {
  vi.stubEnv("VITE_APP_MODE", "public");
  window.history.replaceState(null, "", "/?preview_pr=42&preview_token=987.signature");
  expect(getPreviewParams()).toEqual({ pr: "42", token: "987.signature" });
  expect(getPreviewParams("?preview_pr=042&preview_token=x")).toBeNull();
  expect(getPreviewParams("?preview_pr=42&preview_token=x&preview_token=y")).toBeNull();
  const asset = `${gateway}/preview/pr/42/assets/figure.webp`;
  expect(isAllowedPaperAssetUrl(`${asset}?preview_token=987.signature`)).toBe(true);
  expect(isAllowedPaperAssetUrl(asset)).toBe(false);
  expect(isAllowedPaperAssetUrl(`${asset}?preview_token=x`)).toBe(false);
  expect(isAllowedPaperAssetUrl(`${asset.replace("/42/", "/43/")}?preview_token=987.signature`)).toBe(false);
  expect(isAllowedPaperAssetUrl(`${base}/assets/figure.webp`)).toBe(false);
});
