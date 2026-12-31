import { afterEach, expect, it, vi } from "vitest";
import { getGatewayUrl, getGithubRepo, getOfficialDataUrl } from "./runtime";

afterEach(() => vi.unstubAllEnvs());

it.each([
  [undefined, undefined, "https://paperflow-cdn.nowlab.app/published", "https://paperflow-api.nowlab.app"],
  ["", "", "", ""],
  ["https://data.example.com/published/", "https://gateway.example.com/", "https://data.example.com/published", "https://gateway.example.com"],
])("resolves community URLs with source %s and gateway %s", (source, gateway, expectedSource, expectedGateway) => {
  vi.stubEnv("VITE_PUBLIC_DATA_URL", source);
  vi.stubEnv("VITE_SUBMIT_GATEWAY_URL", gateway);
  expect(getOfficialDataUrl()).toBe(expectedSource);
  expect(getGatewayUrl()).toBe(expectedGateway);
});

it.each([
  "project-owner/Reader_App",
  "project-owner/Reader_App/",
  "project-owner/Reader_App.git",
  "https://github.com/project-owner/Reader_App",
  "https://github.com/project-owner/Reader_App.git/",
  " https://github.com/project-owner/Reader_App/ ",
])("normalizes repository %s", (value) => {
  vi.stubEnv("VITE_GITHUB_REPO", value);
  expect(getGithubRepo()).toBe("project-owner/Reader_App");
});

it("falls back when the repository is ambiguous or points outside GitHub", () => {
  for (const value of [
    "https://github.com.evil.invalid/owner/repo",
    "https://github.com@evil.invalid/owner/repo",
    "https://github.com/owner/repo?query=true",
    "https://github.com/owner/repo.git#ref",
    "owner/repo/issues",
    "owner/..",
    "owner/.git",
  ]) {
    vi.stubEnv("VITE_GITHUB_REPO", value);
    expect(getGithubRepo(), value).toBe("chiron-xu/paperflow");
  }
});

it("uses the PaperFlow repository when no override is set", () => {
  vi.stubEnv("VITE_GITHUB_REPO", undefined);
  expect(getGithubRepo()).toBe("chiron-xu/paperflow");
});
