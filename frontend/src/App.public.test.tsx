// @vitest-environment jsdom
import { IDBFactory } from "fake-indexeddb";
import { domAnimation, LazyMotion } from "motion/react";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { App } from "./App";
import { api } from "./lib/api";
import { bundle, base, data, edition, gateway } from "./testFixtures/communityEdition";

let host: HTMLElement;
let root: ReturnType<typeof createRoot>;

beforeEach(() => {
  localStorage.clear();
  window.history.replaceState(null, "", "/");
  vi.stubEnv("VITE_APP_MODE", "public");
  vi.stubEnv("VITE_PUBLIC_DATA_URL", data);
  vi.stubEnv("VITE_SUBMIT_GATEWAY_URL", gateway);
  vi.stubEnv("VITE_GITHUB_REPO", "https://github.com/example/paperflow.git/");
  vi.stubGlobal("indexedDB", new IDBFactory());
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("matchMedia", (media: string) => ({ media, matches: false, addEventListener: () => {}, removeEventListener: () => {} }));
  vi.stubGlobal("CSS", { supports: () => true, escape: (value: string) => value });
  vi.stubGlobal("EventSource", vi.fn());
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  vi.stubGlobal("IntersectionObserver", class { observe() {} disconnect() {} });
  host = document.body.appendChild(document.createElement("div"));
  root = createRoot(host);
});

afterEach(() => {
  act(() => root.unmount());
  host.remove();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
});

function response(value: unknown) {
  return new Response(JSON.stringify(value), { headers: { "Content-Type": "application/json" } });
}
const mount = () => act(async () => root.render(<LazyMotion features={domAnimation}><App /></LazyMotion>));
async function settle(selector: string) {
  for (let retry = 0; retry < 40; retry += 1) {
    await act(async () => { await new Promise((resolve) => setTimeout(resolve, 10)); });
    if (host.querySelector(selector)) return;
  }
  expect(host.querySelector(selector), selector + ": " + host.textContent?.slice(0, 140)).not.toBeNull();
}

const press = (key: string) => act(async () => window.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true })));
async function click(selector: string) {
  const button = host.querySelector<HTMLButtonElement>(selector);
  expect(button, selector).not.toBeNull();
  await act(async () => button!.click());
}

it("gates local Home, reader and rail actions and makes zero backend calls in public mode", async () => {
  window.history.replaceState(null, "", "/?open=https%3A%2F%2Farxiv.org%2Fabs%2F2601.12345&token=private");
  const item = { ...edition, has_origin_pdf: false, has_dual_pdf: false, icon_rel_path: null, cover_rel_path: null };
  const snapshot = { ...bundle, focus_map: null, paper: { ...bundle.paper, has_origin_pdf: false, has_dual_pdf: false } };
  const fetch = vi.fn(async (path: string) => {
    if (path === `${data}/catalog.json`) return response({ papers: [item] });
    if (path === `${base}/bundle.json`) return response(snapshot);
    throw new Error(`Unexpected fetch: ${path}`);
  });
  vi.stubGlobal("fetch", fetch);
  const forbidden = [
    vi.spyOn(api, "applyPolish"), vi.spyOn(api, "refreshCardMeta"), vi.spyOn(api, "generateFocusMap"),
    vi.spyOn(api, "listChatThreads"), vi.spyOn(api, "generateBlog"), vi.spyOn(api, "generateDiagram"),
    vi.spyOn(api, "submitBookmarklet"), vi.spyOn(api, "getDiscoverFeed"), vi.spyOn(api, "fallbackPdf"),
  ];
  await mount();
  await settle(".pf-library-card");
  expect(host.querySelector('[role="tablist"][aria-label="首页导航"]')).toBeNull();
  expect(host.querySelector(".pf-library-counter")?.textContent).toBe("书库 1");
  expect(host.querySelector('#home-library-panel[role="region"]')?.getAttribute("aria-label")).toBe("书库");
  expect(host.querySelector('[aria-label="GitHub"]')?.getAttribute("href")).toBe("https://github.com/example/paperflow");
  expect(host.querySelector(".pf-library-drop-overlay, .pf-library-ingest-idle, .pf-library-action")).toBeNull();
  expect(host.querySelector(".pf-library-card .pf-library-credit")?.textContent).toBe("由 @alice 共享");
  await press("N");
  await press("G");
  expect(host.querySelector("dialog[open], [role=dialog]")).toBeNull();
  await click(".pf-library-title-open");
  await settle(".pf-masthead-meta");
  expect(host.querySelector(".paper-canvas")?.textContent).not.toContain("由 @alice 共享");
  expect(host.querySelector(".paper-canvas")?.querySelector(".pf-community-attribution")).toBeNull();
  await press("F");
  expect(host.querySelector('[aria-label="切换重点聚光灯"]')).toBeNull();
  await click('[aria-label="更多论文操作"]');
  const menu = host.querySelector(".pf-topbar-more")!;
  expect(menu.textContent).toContain("复制引用 (BibTeX)");
  expect(menu.textContent).not.toMatch(/翻译|删除|分享到社区/);
  await press("Escape");
  if (host.querySelector(".pf-right-rail.collapsed")) await press("]");
  expect([...host.querySelectorAll('.pf-right-tabs [role="tab"]')].map((tab) => tab.textContent)).toEqual(["解读", "笔记"]);
  expect(host.querySelector(".pf-right-rail")?.textContent).toContain("暂无解读");
  expect(host.querySelector('[aria-label="刷新解读"]')).toBeNull();
  expect(fetch.mock.calls.map(([path]) => path)).toEqual([`${data}/catalog.json`, `${base}/bundle.json`]);
  expect(EventSource).not.toHaveBeenCalled();
  for (const call of forbidden) expect(call).not.toHaveBeenCalled();
});

it("opens the signed preview paper automatically and retains credentials when returning to the library", async () => {
  window.history.replaceState(null, "", "/?preview_pr=18&preview_token=123.fake");
  const preview = `${gateway}/preview/pr/18`;
  const fetch = vi.fn(async (path: string) => {
    if (path.startsWith(`${preview}/manifest.json?`)) return response({ staging_id: "alice/staged", files: { "bundle.json": {} } });
    if (path.startsWith(`${preview}/bundle.json?`)) return response(bundle);
    throw new Error(`Unexpected fetch: ${path}`);
  });
  vi.stubGlobal("fetch", fetch);
  await mount();
  await settle(".pf-masthead-meta");
  expect(host.querySelector(".pf-community-preview-pill")?.textContent).toBe("PR #18 预览");
  expect(new URLSearchParams(location.search).get("paper")).toBe(edition.slug);
  expect(host.querySelector(".paper-canvas")?.textContent).not.toContain("由 @alice 共享");
  await click(".pf-library-back");
  await settle(".pf-library-card");
  expect(host.querySelector(".pf-library-card .pf-library-credit")?.textContent).toBe("由 @alice 共享");
  const params = new URLSearchParams(location.search);
  expect(params.get("paper")).toBeNull();
  expect(params.get("preview_pr")).toBe("18");
  expect(params.get("preview_token")).toBe("123.fake");
  expect(fetch).toHaveBeenCalledTimes(2);
});
