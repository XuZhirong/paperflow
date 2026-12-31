// @vitest-environment jsdom
import { act, type ReactNode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { PaperSummary } from "../types/api";
import { CommunityAttribution, PaperOrgMark } from "./PaperCardParts";

let container: HTMLDivElement;
let root: Root;
beforeEach(() => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
});
afterEach(() => {
  act(() => root.unmount());
  container.remove();
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
});

const mount = (node: ReactNode) => act(() => root.render(node));
const paper = (fields: Partial<PaperSummary>) => ({ title: "The Transformer", input_raw: "", ...fields }) as PaperSummary;

it("uses significant organization words and preserves paper-title fallback", () => {
  mount(<>
    <PaperOrgMark paper={paper({ primary_org: "University of Waterloo" })} />
    <PaperOrgMark paper={paper({ primary_org: "Center for the Information Age" })} />
    <PaperOrgMark paper={paper({ primary_org: "University of California, Berkeley" })} />
    <PaperOrgMark paper={paper({ primary_org: "The Lab" })} />
    <PaperOrgMark paper={paper({ primary_org: "of the" })} />
    <PaperOrgMark paper={paper({})} />
  </>);
  expect([...container.querySelectorAll(".pf-library-org-mark")].map((mark) => mark.textContent))
    .toEqual(["UW", "CI", "UC", "TL", "OT", "TT"]);
});

it("renders valid GitHub attribution and suppresses ambiguous handles", () => {
  mount(<>
    <CommunityAttribution handle="Alice-2" />
    <CommunityAttribution handle="alice--bob" />
    <CommunityAttribution handle={"a".repeat(40)} />
  </>);
  const links = [...container.querySelectorAll("a")];
  expect(links.map((link) => link.href)).toEqual(["https://github.com/Alice-2"]);
  expect(links[0]?.textContent).toBe("由 @Alice-2 共享");
});

it.each([
  ["/api/papers/pap_23/assets/favicon.ico", 16, 16, true],
  ["/api/papers/pap_23/assets/favicon.ico", 32, 15, false],
  ["https://avatars.githubusercontent.com/example.png", 16, 16, false],
  ["https://avatars.githubusercontent.com/example.png", 32, 23, false],
  ["https://avatars.githubusercontent.com/example.png", 24, 24, true],
] as const)("validates %s at %d×%d (accepts: %s)", async (icon_url, naturalWidth, naturalHeight, valid) => {
  vi.stubEnv("VITE_APP_MODE", "local");
  mount(<PaperOrgMark paper={paper({ primary_org: "Tsinghua University", icon_url })} />);
  const image = container.querySelector("img")!;
  Object.defineProperties(image, { naturalWidth: { value: naturalWidth }, naturalHeight: { value: naturalHeight } });
  await act(async () => image.dispatchEvent(new Event("load")));

  const mark = container.querySelector(".pf-library-org-mark")!;
  expect(mark.classList.contains("is-loaded")).toBe(valid);
  expect(mark.querySelector("img")).toBe(valid ? image : null);
  expect(mark.textContent).toBe(valid ? "" : "TU");
});

it.each([
  { mode: "local", path: "/api/papers/pap_23/assets/seal.svg", credentials: "same-origin" },
  { mode: "public", path: "https://data.example.com/published/paper/rev/assets/seal.svg", credentials: "omit" },
])("probes SVG paint with guarded fetch in $mode mode", async ({ mode, path, credentials }) => {
  vi.stubEnv("VITE_APP_MODE", mode);
  vi.stubEnv("VITE_PUBLIC_DATA_URL", "https://data.example.com/published");
  const fetch = vi.fn().mockResolvedValue(new Response('<svg xmlns="http://www.w3.org/2000/svg" fill="red"></svg>'));
  vi.stubGlobal("fetch", fetch);
  mount(<PaperOrgMark paper={paper({ primary_org: "University of Waterloo", icon_url: path })} />);
  const image = container.querySelector("img")!;
  await act(async () => image.dispatchEvent(new Event("load")));
  expect(fetch).toHaveBeenCalledExactlyOnceWith(path, { credentials, redirect: "error", referrerPolicy: "no-referrer" });
  expect(container.querySelector(".pf-library-org-mark")?.classList.contains("is-loaded")).toBe(true);
});
