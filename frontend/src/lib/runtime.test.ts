import { afterEach, expect, it, vi } from "vitest";
import { getGithubRepo } from "./runtime";

afterEach(() => vi.unstubAllEnvs());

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
    expect(getGithubRepo(), value).toBe("XuZhirong/paperflow");
  }
});

it("uses the PaperFlow repository when no override is set", () => {
  vi.stubEnv("VITE_GITHUB_REPO", undefined);
  expect(getGithubRepo()).toBe("XuZhirong/paperflow");
});
