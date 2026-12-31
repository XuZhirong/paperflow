// @vitest-environment jsdom
import { domAnimation, LazyMotion } from "motion/react";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";
import { toast } from "sonner";
import { App } from "./App";
import * as accents from "./lib/adaptiveAccent";
import { api, PAPER_INGEST_LIMIT } from "./lib/api";
import type { PaperBlock, PaperDetail, PaperStateSnapshot, PaperSummary } from "./types/api";

const newer: PaperSummary = {
  id: "newer", canonical_key: "newer", input_raw: "newer", input_kind: "arxiv_id", title: "Newer paper",
  title_zh: null, authors: [], abstract_en: "", abstract_zh: null, year: null, venue: null, arxiv_id: null,
  arxiv_version: null, doi: null, source_url: null, original_url: null, source_kind: null,
  active_mode: "html", available_modes: ["html"], pipeline_state: "completed", stage_label: "",
  total_blocks: 0, translated_blocks: 0, polished_blocks: 0, failed_blocks: 0, polish_ready: false,
  polish_applied: false, reading_status: "unread", starred: false, reading_progress: 0, last_scroll_anchor: null,
  tags: [], icon_url: "/api/papers/newer/assets/org.svg", one_line_summary: null, collection_ids: [], has_origin_pdf: false, has_mono_pdf: false,
  has_dual_pdf: false, has_tex_source: false, error_message: null, created_at: "2026-01-02", updated_at: "2026-01-02",
};
const older = {
  ...newer, id: "older", title: "Older paper", icon_url: "/api/papers/older/assets/org.svg", created_at: "2026-01-01",
  reading_status: "reading" as const, reading_progress: 0.33,
};
const noHue = { ...newer, id: "no-hue", title: "No color", icon_url: "/api/papers/no-hue/assets/org.svg", created_at: "2025-12-31" };
const generic = { ...newer, id: "generic", title: "Generic emblem", icon_kind: "emblem" as const,
  icon_url: "/api/papers/generic/assets/org.svg", created_at: "2025-12-30" };
const unsafe = { ...newer, id: "unsafe", title: "Unsafe icon", icon_url: "https://untrusted.invalid/icon.png", created_at: "2025-12-29" };
const library = [newer, older, noHue, generic, unsafe];

it("applies the focal accent, refreshes Home after retranslation and tagging, and preserves opening and sorting", async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("matchMedia", (media: string) => ({ media, matches: false, addEventListener: () => {}, removeEventListener: () => {} }));
  vi.stubGlobal("EventSource", class {
    addEventListener() {}
    removeEventListener() {}
    close() {}
  });
  window.history.replaceState(null, "", "/");
  localStorage.clear();
  localStorage.setItem("pf_palette", JSON.stringify("adaptive"));
  vi.stubGlobal("CSS", { supports: () => true });
  let observeOmni: IntersectionObserverCallback | undefined;
  vi.stubGlobal("IntersectionObserver", class {
    constructor(callback: IntersectionObserverCallback) { observeOmni = callback; }
    observe() {}
    disconnect() {}
  });
  const setSearchBarVisible = (isIntersecting: boolean) => act(() => {
    observeOmni?.([
      { isIntersecting: !isIntersecting } as IntersectionObserverEntry,
      { isIntersecting } as IntersectionObserverEntry,
    ], {} as IntersectionObserver);
  });
  const scrollDescriptor = Object.getOwnPropertyDescriptor(Element.prototype, "scrollTo");
  const scrollTo = vi.fn(function (this: Element, { top }: ScrollToOptions) {
    this.scrollTop = top ?? 0;
    this.dispatchEvent(new Event("scroll"));
  });
  Object.defineProperty(Element.prototype, "scrollTo", { configurable: true, value: scrollTo });
  const modalProperties = Object.getOwnPropertyDescriptors(HTMLDialogElement.prototype);
  Object.defineProperty(HTMLDialogElement.prototype, "showModal", { configurable: true, value(this: HTMLDialogElement) { this.open = true; } });
  Object.defineProperty(HTMLDialogElement.prototype, "close", { configurable: true, value(this: HTMLDialogElement) { this.open = false; } });
  const sample = vi.spyOn(accents, "sampleEmblemHue").mockImplementation(async (url) =>
    url === newer.icon_url ? 205 : url === older.icon_url ? 332 : null);

  vi.spyOn(api, "bootstrap").mockResolvedValue({ client_token: "", version: "test", settings: {
    base_url: "", api_key_configured: false, api_key_preview: null, default_model: "", prescan_model: "", translate_model: "", polish_model: "",
    companion_model: "", fallback_model: "", paper_concurrency: 2, llm_concurrency: 6, theme: "light",
    enabled_glossary_categories: [],
  } });
  const listPapers = vi.spyOn(api, "listPapers").mockResolvedValue(library);
  const discoverFeed = {
    channel: "all" as const, items: [], interests: [], available_venues: [], available_tiers: [], profile_hash: "test", llm_available: false,
    fetched_at: null, stale: false, refreshing: false, source_warnings: [],
  };
  const getDiscoverFeed = vi.spyOn(api, "getDiscoverFeed").mockResolvedValue(discoverFeed);
  const searchDiscover = vi.spyOn(api, "searchDiscover").mockResolvedValue(discoverFeed);
  const getCommunityCatalog = vi.spyOn(api, "getCommunityCatalog")
    .mockResolvedValue({ configured: false, reachable: false, items: [], error: null });
  const ingest = vi.spyOn(api, "ingestPapers").mockResolvedValue({ items: [{
    input_raw: "2601.12345", paper_id: "newer", job_id: null, deduplicated: false, status: "queued", error: null,
  }] });
  const citation = { paper_id: newer.id, paper_title: newer.title, block_id: "b_0122", section_title: "2 Method", excerpt: "First excerpt" };
  const sharedBlock = { ...citation, block_id: "b_0185" };
  const ask = vi.spyOn(api, "askLibrary").mockResolvedValue({
    answer_md: "One paper [b_0122]. Multiple papers [b_0185].", followups: [], matched_paper_count: 2, model_used: "test",
    citations: [
      citation, { ...citation, excerpt: "Repeated excerpt" }, sharedBlock,
      { ...sharedBlock, paper_id: older.id, paper_title: older.title }, sharedBlock,
    ],
  });
  const toastInfo = vi.spyOn(toast, "info");
  const toastSuccess = vi.spyOn(toast, "success");
  vi.spyOn(api, "getPaperState").mockImplementation(() => new Promise(() => {}));
  let confirmFirstOpen: ((paper: PaperDetail) => void) | undefined;
  const markOpened = vi.spyOn(api, "updatePaper")
    .mockImplementationOnce(() => new Promise((resolve) => { confirmFirstOpen = resolve; }))
    .mockResolvedValue({ ...newer, last_opened_at: "2026-01-03T12:00:00.123456Z" } as PaperDetail);

  const host = document.createElement("div");
  document.body.append(host);
  const root = createRoot(host);
  const click = async (selector: string, scope: ParentNode = host) => {
    const button = scope.querySelector<HTMLElement>(selector);
    expect(button).not.toBeNull();
    await act(async () => button!.click());
  };
  const libraryIds = () => [...host.querySelectorAll<HTMLElement>(".pf-library-card")].map((row) => row.dataset.paperId);
  const press = (key: string, target: EventTarget = window, ctrlKey = false) => act(async () => {
    target.dispatchEvent(new KeyboardEvent("keydown", { key, ctrlKey, bubbles: true, cancelable: true }));
  });
  const omni = () => host.querySelector<HTMLTextAreaElement>(".pf-library-ingest-input")!;
  const cmdk = () => host.querySelector<HTMLDialogElement>(".pf-cmdk-dialog[open]:not([data-closing])");
  const island = () => host.querySelector<HTMLElement>(".pf-home-island");
  const expanded = () => island()?.hasAttribute("data-expanded");
  const selectOption = async (label: string, option: string) => {
    await click(`.pf-home-island [aria-label="${label}"]`);
    const choice = [...document.querySelectorAll<HTMLElement>('[role="listbox"]:not([inert]) [role="option"]')]
      .find((element) => element.textContent?.trim() === option);
    expect(choice).toBeDefined();
    await act(async () => choice!.click());
  };
  const changeText = (field: HTMLTextAreaElement | HTMLInputElement, text: string) => act(async () => {
    Object.getOwnPropertyDescriptor(Object.getPrototypeOf(field), "value")!.set!.call(field, text);
    field.dispatchEvent(new Event("input", { bubbles: true }));
  });
  const clickText = async (label: string, scope: ParentNode = host) => {
    const button = [...scope.querySelectorAll("button")].find((candidate) => candidate.textContent?.trim() === label);
    expect(button).toBeDefined();
    await act(async () => button!.click());
  };

  try {
    await Promise.all([import("./components/DiscoverCanvas"), import("./components/DiscoverPreviewDrawer")]);
    await act(async () => root.render(<LazyMotion features={domAnimation}><App /></LazyMotion>));
    expect(listPapers).toHaveBeenCalledWith({ sort: "recent" });
    expect(libraryIds()).toEqual(library.map(({ id }) => id));
    expect(document.documentElement.dataset.adaptiveHue).toBe("205");
    expect(sample).toHaveBeenCalledWith(newer.icon_url, expect.any(AbortSignal));
    await press("j");
    expect(document.documentElement.dataset.adaptiveHue).toBe("332");
    expect(sample).toHaveBeenCalledWith(older.icon_url, expect.any(AbortSignal));
    await press("k");
    expect(document.documentElement.dataset.adaptiveHue).toBe("205");
    expect(sample).toHaveBeenCalledTimes(2);
    await press("j");
    await press("j");
    await press("j");
    expect(document.documentElement.dataset.adaptiveHue).toBe(String(accents.fallbackAccentHue(generic.title)));
    await press("j");
    expect(document.documentElement.dataset.adaptiveHue).toBe(String(accents.fallbackAccentHue(unsafe.title)));
    await press("k");
    await press("k");
    expect(document.documentElement.dataset.adaptiveHue).toBe(String(accents.fallbackAccentHue(noHue.title)));
    expect(sample.mock.calls.map(([url]) => url)).toEqual([newer.icon_url, older.icon_url, noHue.icon_url]);

    const canvas = host.querySelector<HTMLElement>(".pf-library-canvas")!;
    const brandIsland = host.querySelector(".pf-topbar.is-home .pf-topbar-left")!;
    expect(brandIsland.hasAttribute("inert")).toBe(false);
    expect(brandIsland.querySelector(".pf-topbar-brand > .pf-wordmark")?.getAttribute("height")).toBe("30");
    expect(brandIsland.querySelector(".pf-brand-mark")).toBeNull();
    expect(expanded()).toBe(false);
    await press("k", window, true);
    expect(document.activeElement).toBe(omni());
    expect(cmdk()).toBeNull();
    await press("k", omni(), true);
    expect(cmdk()?.querySelector(".pf-cmdk-item")?.textContent).toContain("导入链接或 PDF");
    await press("k", window, true);
    expect(cmdk()).toBeNull();
    const question = "What does the newer paper show?";
    await changeText(omni(), question);
    await press("Enter", omni());
    expect(cmdk()?.textContent).toContain(question);
    expect(ask).toHaveBeenCalledExactlyOnceWith(
      { question, current_paper_id: null, history: [], limit_papers: 6 }, expect.any(AbortSignal),
    );
    const answerLinks = [...cmdk()!.querySelectorAll<HTMLButtonElement>("[data-pf-cite-block]")];
    expect(answerLinks.map((link) => [link.dataset.pfCiteBlock, link.title])).toEqual([["b_0122", "First excerpt"]]);
    await press("k", window, true);
    await changeText(omni(), "");
    await click(".pf-library-ingest button");
    const dialog = () => host.querySelector<HTMLDialogElement>("dialog.pf-import-dialog[open]");
    expect(dialog()?.querySelector('input[type="file"][multiple]')).not.toBeNull();
    expect(dialog()?.querySelector("#pf-ingest-lines")).not.toBeNull();
    expect(dialog()?.querySelector(".pf-import-head kbd")).toBeNull();
    expect(dialog()?.querySelector(".pf-import-submit kbd")?.textContent).toMatch(/⌘↵|Ctrl\+↵/);
    expect(dialog()?.querySelector(".pf-import-count")?.textContent).toBe("链接和 PDF 合计最多 50 篇");
    expect(dialog()?.querySelector(".pf-import-count")?.hasAttribute("data-near-limit")).toBe(false);
    await click('[aria-label="关闭"]', dialog()!);
    expect(dialog()).toBeNull();
    await act(async () => {
      canvas.scrollTop = 240;
      canvas.dispatchEvent(new Event("scroll"));
    });
    expect(brandIsland.hasAttribute("inert")).toBe(false);
    setSearchBarVisible(false);
    expect(expanded()).toBe(true);
    expect(island()!.querySelector('.pf-home-island-import, button[aria-label="导入论文"]')).toBeNull();
    expect(host.querySelectorAll(".pf-topbar-right button")).toHaveLength(2);
    await press("k", window, true);
    expect(cmdk()).not.toBeNull();
    await press("k", window, true);
    await click(".pf-home-island-search");
    const importAction = cmdk()?.querySelector<HTMLButtonElement>(".pf-cmdk-item");
    expect(importAction?.textContent).toContain("导入链接或 PDF");
    await act(async () => importAction!.click());
    expect(cmdk()).toBeNull();
    expect(dialog()?.querySelector('input[type="file"][multiple]')).toBeInstanceOf(HTMLInputElement);
    expect(canvas.scrollTop).toBe(240);
    await click('[aria-label="关闭"]', dialog()!);
    await press("n");
    expect(dialog()?.open).toBe(true);
    expect(canvas.scrollTop).toBe(240);
    const composer = dialog()!.querySelector<HTMLTextAreaElement>("#pf-ingest-lines")!;
    const changeComposer = (text: string) => act(async () => {
      Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")!.set!.call(composer, text);
      composer.dispatchEvent(new Event("input", { bubbles: true }));
    });
    for (const [count, nearLimit, disabled] of [[44, false, false], [45, true, false], [PAPER_INGEST_LIMIT + 1, true, true]] as const) {
      await changeComposer(Array.from({ length: count }, (_, index) => `2601.${10000 + index}`).join("\n"));
      expect(dialog()?.querySelector(".pf-import-count")?.hasAttribute("data-near-limit")).toBe(nearLimit);
      expect(dialog()?.querySelector<HTMLButtonElement>(".pf-import-submit")?.disabled).toBe(disabled);
    }
    await click(".pf-disclosure-trigger", dialog()!);
    await click('input[type="checkbox"]', dialog()!);
    await changeComposer("2601.12345");
    ingest.mockResolvedValueOnce({ items: [{
      input_raw: "2601.12345", paper_id: newer.id, job_id: "retranslate-job", deduplicated: true, status: "queued", error: null,
    }] });
    listPapers.mockClear();
    listPapers.mockResolvedValueOnce([{ ...newer, pipeline_state: "queued" }, ...library.slice(1)]);
    await act(async () => {
      composer.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", ctrlKey: true, bubbles: true, cancelable: true }));
    });
    expect(ingest).toHaveBeenLastCalledWith({ inputs: ["2601.12345"], tags: [], force_retranslate: true });
    expect(listPapers).toHaveBeenCalledExactlyOnceWith({ sort: "recent" });
    expect(host.querySelector('[data-paper-id="newer"] .pf-library-job')?.getAttribute("title")).toBe("排队中");
    expect(toastSuccess).toHaveBeenLastCalledWith("已加入重新翻译队列", expect.any(Object));
    expect(toastInfo).not.toHaveBeenCalledWith(expect.stringContaining("已在书库中"), expect.any(Object));
    expect(dialog()).toBeNull();
    expect(canvas.scrollTop).toBe(240);
    expect(markOpened).not.toHaveBeenCalled();

    await click('[aria-label="PaperFlow，返回书库顶部"]');
    expect(canvas.scrollTop).toBe(0);
    expect(scrollTo).toHaveBeenLastCalledWith({ top: 0, behavior: "smooth" });

    setSearchBarVisible(true);
    expect(expanded()).toBe(false);

    await act(async () => {
      canvas.scrollTop = 240;
      canvas.dispatchEvent(new Event("scroll"));
    });
    setSearchBarVisible(false);
    await selectOption("书库范围：全部", "在读");
    expect(libraryIds()).toEqual([older.id]);
    expect(host.querySelector('.pf-library-scopes [aria-pressed="true"]')?.textContent).toBe("在读");
    expect(canvas.scrollTop).toBe(0);
    await clickText("全部", host.querySelector(".pf-library-scopes")!);
    setSearchBarVisible(true);

    await click(".pf-library-ingest button");
    await click(".pf-disclosure-trigger", dialog()!);
    const tag = "refresh-tag";
    await changeText(dialog()!.querySelector<HTMLInputElement>("#pf-import-options input.pf-input")!, tag);
    const taggedInputs = ["2601.12345", "2601.12346"];
    await changeText(dialog()!.querySelector<HTMLTextAreaElement>("#pf-ingest-lines")!, taggedInputs.join("\n"));
    ingest.mockResolvedValueOnce({ items: [newer, older].map(({ id }, index) => ({
      input_raw: taggedInputs[index]!, paper_id: id, job_id: null, deduplicated: true, status: "existing", error: null,
    })) });
    listPapers.mockClear();
    listPapers.mockResolvedValueOnce([{ ...newer, tags: [tag] }, { ...older, tags: [tag] }, ...library.slice(2)]);
    await click(".pf-import-submit", dialog()!);
    expect(ingest).toHaveBeenLastCalledWith({ inputs: taggedInputs, tags: [tag], force_retranslate: false });
    expect(listPapers).toHaveBeenCalledExactlyOnceWith({ sort: "recent" });
    expect(toastSuccess).toHaveBeenLastCalledWith("已为 2 篇已有论文应用标签", expect.any(Object));
    await changeText(omni(), tag);
    expect(libraryIds()).toEqual([newer.id, older.id]);

    await changeText(omni(), "sparse latent reasoning");
    await clickText("去发现搜 arXiv");
    const discover = host.querySelector<HTMLElement>("#home-discover-panel");
    if (!discover) throw new Error("Discover canvas did not mount");
    expect(discover.querySelector<HTMLInputElement>(".pf-discover-search-input")?.value).toBe("sparse latent reasoning");
    expect(searchDiscover).toHaveBeenCalledWith("sparse latent reasoning", expect.any(Object));
    expect(expanded()).toBe(false);
    await act(async () => {
      discover.scrollTop = 180;
      discover.dispatchEvent(new Event("scroll"));
    });
    setSearchBarVisible(false);
    expect(expanded()).toBe(true);
    await click(".pf-home-island-search");
    expect(discover.scrollTop).toBe(0);
    expect(document.activeElement).toBe(discover.querySelector(".pf-discover-search-input"));
    await act(async () => {
      discover.scrollTop = 180;
      discover.dispatchEvent(new Event("scroll"));
    });
    await selectOption("发现频道：全网检索", "综合热榜");
    expect(discover.querySelector('.pf-discover-channel-btn[aria-current="page"]')?.textContent).toBe("综合热榜");
    const discoverSearch = discover.querySelector<HTMLInputElement>(".pf-discover-search-input")!;
    expect(discoverSearch.value).toBe("");
    await changeText(discoverSearch, "a different remote query");
    await press("Enter", discoverSearch);
    await act(async () => {
      discover.scrollTop = 180;
      discover.dispatchEvent(new Event("scroll"));
    });
    await selectOption("发现频道：全网检索", "alphaXiv");
    expect(discover.querySelector('.pf-discover-channel-btn[aria-current="page"]')?.textContent).toBe("alphaXiv");
    expect(getDiscoverFeed).toHaveBeenLastCalledWith(expect.objectContaining({ channel: "alphaxiv" }), expect.any(AbortSignal));
    expect(discover.querySelector<HTMLInputElement>(".pf-discover-search-input")?.value).toBe("");
    getDiscoverFeed.mockClear();
    await act(async () => {
      discover.scrollTop = 180;
      discover.dispatchEvent(new Event("scroll"));
    });
    await selectOption("发现频道：alphaXiv", "社区精读");
    expect(discover.querySelector('.pf-discover-channel-btn[aria-current="page"]')?.textContent).toBe("社区精读");
    expect(getCommunityCatalog).toHaveBeenCalledExactlyOnceWith(false);
    expect(getDiscoverFeed).not.toHaveBeenCalled();
    expect(discover.textContent).toContain("尚未连接社区精读库");
    await click('[aria-label="PaperFlow，返回发现顶部"]');
    expect(host.querySelector("#home-tab-discover")?.getAttribute("aria-selected")).toBe("true");
    await click("#home-tab-library");
    expect(host.querySelector("#home-tab-library")?.getAttribute("aria-selected")).toBe("true");
    await changeText(omni(), "");
    expect(host.querySelector(".pf-workspace-view:not(.is-exiting) .pf-library-card")).not.toBeNull();

    await click('[data-paper-id="older"] .pf-library-title-open');
    expect(markOpened).toHaveBeenNthCalledWith(1, "older", { mark_opened: true });
    expect(host.querySelector(".pf-topbar.is-reader .pf-topbar-left")?.hasAttribute("inert")).toBe(false);
    await click('[aria-label="展开右侧边栏"]');
    expect(host.querySelector(".pf-right-header")?.textContent).not.toContain("50%");
    const divider = host.querySelector<HTMLElement>('[role="separator"]')!;
    expect(divider.tabIndex).toBe(0);
    expect(divider.getAttribute("aria-valuemin")).toBe("320");
    expect(divider.getAttribute("aria-valuenow")).toBe("384");
    await act(async () => divider.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowLeft", bubbles: true })));
    expect(divider.getAttribute("aria-valuenow")).toBe("400");
    await click('[aria-label="返回书库"]');
    expect(libraryIds()).toEqual(library.map(({ id }) => id));
    expect(host.querySelector('[data-paper-id="older"] .pf-library-resume')?.textContent).toBe("正在精读");
    expect(host.querySelector('[data-paper-id="older"] .pf-library-reading')?.textContent).toBe("已读 33%");

    await click('[aria-label="排序：最近加入"]');
    const lastRead = [...document.querySelectorAll<HTMLElement>('[role="option"]')]
      .find((option) => option.textContent === "最近阅读");
    expect(lastRead).toBeDefined();
    await act(async () => lastRead!.click());
    expect(listPapers).toHaveBeenLastCalledWith({ sort: "last_read" });
    expect(libraryIds()).toEqual([older, newer, noHue, generic, unsafe].map(({ id }) => id));
    await act(async () => confirmFirstOpen?.({ ...older, last_opened_at: "2026-01-03T12:00:00.001001Z" } as PaperDetail));

    await act(async () => window.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", cancelable: true })));
    expect(markOpened).toHaveBeenNthCalledWith(2, "older", { mark_opened: true });
    await click('[aria-label="最近论文"]');
    await click('#recent-papers [title="Newer paper"]');
    expect(markOpened).toHaveBeenNthCalledWith(3, "newer", { mark_opened: true });

    await click('[aria-label="返回书库"]');
    await press("k", window, true);
    await press("k", omni(), true);
    const externalUrl = "https://publisher.example/articles/older";
    const paletteInput = cmdk()!.querySelector<HTMLTextAreaElement>(".pf-cmdk-input")!;
    await changeText(paletteInput, externalUrl);
    expect(cmdk()?.querySelector(".pf-cmdk-item")?.textContent).toContain("开始导入");
    ingest.mockResolvedValueOnce({ items: [{
      input_raw: externalUrl, paper_id: older.id, job_id: null, deduplicated: true, status: "existing", error: null,
    }] });
    listPapers.mockClear();
    await press("Enter", paletteInput);
    expect(ingest).toHaveBeenLastCalledWith({ inputs: [externalUrl] });
    expect(listPapers).not.toHaveBeenCalled();
    expect(cmdk()).toBeNull();
    expect(toastInfo).toHaveBeenCalledWith("《Older paper》已在书库中", expect.any(Object));
    expect(new URL(window.location.href).searchParams.get("paper")).toBe(older.id);

  } finally {
    await act(async () => root.unmount());
    host.remove();
    window.history.replaceState(null, "", "/");
    localStorage.clear();
    if (scrollDescriptor) Object.defineProperty(Element.prototype, "scrollTo", scrollDescriptor);
    else Reflect.deleteProperty(Element.prototype, "scrollTo");
    for (const name of ["showModal", "close"] as const) {
      if (modalProperties[name]) Object.defineProperty(HTMLDialogElement.prototype, name, modalProperties[name]);
      else Reflect.deleteProperty(HTMLDialogElement.prototype, name);
    }
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  }
});

it("keeps reading saves in order and updates the Home scopes from their responses", async () => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "requestAnimationFrame", "cancelAnimationFrame"] });
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("matchMedia", (media: string) => ({
    media, matches: media.includes("prefers-reduced-motion"), addEventListener() {}, removeEventListener() {},
  }));
  vi.stubGlobal("EventSource", class { addEventListener() {} removeEventListener() {} close() {} });
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  vi.stubGlobal("CSS", { escape: (id: string) => id, supports: () => true });
  vi.spyOn(Element.prototype, "clientHeight", "get").mockReturnValue(500);
  vi.spyOn(Element.prototype, "scrollHeight", "get").mockReturnValue(1500);
  window.history.replaceState(null, "", "/");
  localStorage.clear();
  sessionStorage.clear();

  const detail: PaperDetail = {
    ...newer,
    icon_url: null, tags: ["reasoning-rl", "基础设施"],
    origin_pdf_path: null, mono_pdf_path: null, dual_pdf_path: null, tex_source_path: null,
    scoped_css_url: null, quality_report: null, brief: null, overview: null, blog_md: null, toc: [], bibtex: null,
  };
  const block: PaperBlock = {
    paper_id: detail.id, block_id: "b_0001", order_index: 0, section_id: null, section_title: "", section_level: 1,
    kind: "paragraph", translatable: true, span_full_width: false, dom_tag: "p", dom_attrs: {},
    en_html: "<p>Paper content</p>", en_text: "Paper content", en_plain: "Paper content", placeholders: [],
    draft_zh: null, draft_zh_html: null, polished_zh: null, polished_zh_html: null, active_zh_version: "draft",
    status: "draft", qa_flags: [], retry_count: 0, version: 1, updated_at: detail.updated_at,
  };
  const snapshot: PaperStateSnapshot = {
    paper: detail, blocks: [block], active_job: null, annotations: [], server_time: detail.updated_at,
  };
  vi.spyOn(api, "bootstrap").mockResolvedValue({ client_token: "", version: "test", settings: {
    base_url: "", api_key_configured: false, api_key_preview: null, default_model: "", prescan_model: "", translate_model: "", polish_model: "",
    companion_model: "", fallback_model: "", paper_concurrency: 2, llm_concurrency: 6, theme: "light",
    enabled_glossary_categories: [],
  } });
  const listPapers = vi.spyOn(api, "listPapers").mockResolvedValueOnce([detail]);
  let resolveStaleList: ((papers: PaperSummary[]) => void) | undefined;
  listPapers.mockImplementation(() => new Promise((resolve) => { resolveStaleList = resolve; }));
  vi.spyOn(api, "getPaperState").mockResolvedValue(snapshot);
  const saves: Array<{ progress: number; resolve: (value: PaperDetail) => void }> = [];
  vi.spyOn(api, "updatePaper").mockImplementation(async (_id, patch) => {
    const progress = patch.reading_progress;
    if (progress === undefined) return { ...detail, last_opened_at: "2026-05-01" };
    return new Promise((resolve) => { saves.push({ progress, resolve }); });
  });

  const host = document.body.appendChild(document.createElement("div"));
  const root = createRoot(host);
  const click = (button: HTMLElement) => act(async () => button.click());
  const scope = (label: string) => click([...host.querySelectorAll<HTMLButtonElement>(".pf-library-scopes button")]
    .find((button) => button.textContent === label)!);
  const readingLabel = () => host.querySelector(".pf-library-card .pf-library-reading")?.textContent;
  const scroll = (top: number, elapsed: number) => act(async () => {
    const reader = host.querySelector<HTMLElement>(".pf-reader-scroll")!;
    reader.scrollTop = top;
    reader.dispatchEvent(new Event("scroll"));
    vi.advanceTimersByTime(elapsed);
  });
  const confirm = (index: number, status: PaperDetail["reading_status"], progress: number) => act(async () => {
    saves[index]!.resolve({ ...detail, reading_status: status, reading_progress: progress, last_scroll_anchor: block.block_id });
  });

  try {
    await act(async () => root.render(<LazyMotion features={domAnimation}><App /></LazyMotion>));
    await scope("未读");
    expect(readingLabel()).toBe("未读");
    expect(host.querySelector(".pf-library-domain-text")?.textContent).toBe("推理与强化学习 · 系统与基础设施");
    await click(host.querySelector<HTMLElement>(".pf-library-title-open")!);
    expect([...host.querySelectorAll(".pf-masthead-meta .pf-meta-pill")].map((tag) => tag.textContent))
      .toEqual(["推理与强化学习", "系统与基础设施"]);
    await scroll(50, 20);
    await scroll(920, 20);
    await scroll(250, 20);
    expect(saves.map(({ progress }) => progress)).toEqual([0.05]);

    await click(host.querySelector<HTMLElement>('[aria-label="返回书库"]')!);
    expect(host.querySelector(".pf-workspace-view.is-exiting .pf-reader-scroll")).not.toBeNull();
    await click(host.querySelector<HTMLElement>('[aria-label="排序：最近加入"]')!);
    await click([...document.querySelectorAll<HTMLElement>('[role="option"]')]
      .find((option) => option.textContent === "最近阅读")!);
    expect(listPapers).toHaveBeenCalledTimes(2);

    await confirm(0, "reading", 0.06);
    expect(saves.map(({ progress }) => progress)).toEqual([0.05, 0.92]);
    await scope("在读");
    expect(readingLabel()).toBe("已读 6%");

    await confirm(1, "read", 0.92);
    expect(saves.map(({ progress }) => progress)).toEqual([0.05, 0.92, 0.25]);
    expect(readingLabel()).toBeUndefined();
    await scope("已读");
    expect(readingLabel()).toBe("已读完");
    await act(async () => resolveStaleList?.([detail]));
    expect(readingLabel()).toBe("已读完");
    await confirm(2, "read", 0.25);
    expect(readingLabel()).toBe("已读完");
    expect(listPapers).toHaveBeenCalledTimes(2);
  } finally {
    await act(async () => root.unmount());
    host.remove();
    window.history.replaceState(null, "", "/");
    localStorage.clear();
    sessionStorage.clear();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    vi.useRealTimers();
  }
});

it("shows retrying feedback on bootError, blocks duplicate concurrent retries, and recovers", async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("matchMedia", (media: string) => ({ media, matches: false, addEventListener: () => {}, removeEventListener: () => {} }));
  vi.stubGlobal("CSS", { supports: () => true });
  vi.stubGlobal("IntersectionObserver", class { observe() {} disconnect() {} });
  window.history.replaceState(null, "", "/");
  localStorage.clear();

  let resolveRetry!: (value: Awaited<ReturnType<typeof api.bootstrap>>) => void;
  const bootstrap = vi.spyOn(api, "bootstrap")
    .mockRejectedValueOnce(new Error("服务正在启动"))
    .mockImplementationOnce(() => new Promise((resolve) => { resolveRetry = resolve; }));
  vi.spyOn(api, "listPapers").mockResolvedValue([newer]);

  const host = document.body.appendChild(document.createElement("div"));
  const root = createRoot(host);
  try {
    await act(async () => root.render(<LazyMotion features={domAnimation}><App /></LazyMotion>));
    expect(host.querySelector('[role="alert"]')?.textContent).toContain("服务正在启动");
    const retryBtn = host.querySelector<HTMLButtonElement>("button")!;
    expect(retryBtn.textContent).toBe("重试连接");

    await act(async () => {
      retryBtn.click();
      retryBtn.click();
    });
    expect(bootstrap).toHaveBeenCalledTimes(2);
    expect(retryBtn.disabled).toBe(true);
    expect(retryBtn.textContent).toContain("正在重试连接");

    await act(async () => {
      resolveRetry({
        client_token: "tok",
        version: "test",
        settings: {
          base_url: "https://api.openai.com/v1", api_key_configured: true, api_key_preview: "sk-••••1234",
          default_model: "gpt-4o", prescan_model: "", translate_model: "", polish_model: "",
          companion_model: "", fallback_model: "", paper_concurrency: 2, llm_concurrency: 6,
          theme: "light", enabled_glossary_categories: [],
        },
      });
    });
    expect(host.querySelector(".pf-library-card")).not.toBeNull();
  } finally {
    await act(async () => root.unmount());
    host.remove();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  }
});
