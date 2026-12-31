// @vitest-environment jsdom
import { LazyMotion, domAnimation } from "motion/react";
import { act, useState, type ComponentProps, type ReactNode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { api, PAPER_INGEST_LIMIT } from "../lib/api";
import { DISCOVER_FAN_STEP, FAN_MEDIA, FAN_STEP, fanPose, recedingCardReveal, STICKY_TOP } from "../lib/libraryFan";
import { LIBRARY_SCOPES, LIBRARY_SCOPES_WITH_ARCHIVED, type LibraryScope } from "../lib/homeNavigation";
import type { PaperDetail, PaperIngestResultItem, PaperSummary } from "../types/api";
import { HomeLibraryCanvas as ControlledLibraryCanvas } from "./HomeLibraryCanvas";
import { PaperOrgMark } from "./PaperCardParts";
import { TopBar } from "./TopBar";

function paper(id: string, title: string, overrides: Partial<PaperSummary> = {}): PaperSummary {
  return {
    id, canonical_key: id, input_raw: id, input_kind: "arxiv_id", title, title_zh: null, authors: [],
    abstract_en: "", abstract_zh: null, year: null, venue: null, arxiv_id: null, arxiv_version: null,
    doi: null, source_url: null, original_url: null, source_kind: null, active_mode: "html", available_modes: ["html"],
    pipeline_state: "completed", stage_label: "", total_blocks: 1, translated_blocks: 1, polished_blocks: 0,
    failed_blocks: 0, polish_ready: false, polish_applied: false, reading_status: "unread", starred: false,
    reading_progress: 0, last_scroll_anchor: null, tags: [], one_line_summary: null, collection_ids: [],
    has_origin_pdf: false, has_mono_pdf: false, has_dual_pdf: false, has_tex_source: false,
    error_message: null, created_at: "2026-01-01", updated_at: "2026-02-01", ...overrides,
  };
}

const draft = paper("draft", "Draft", { title_zh: "正在准备的论文", tags: ["foundation"], pipeline_state: "queued", year: 2025 });
const read = paper("read", "Already read", {
  title_zh: "已读的论文", reading_status: "read", starred: true, tags: ["RecSys"], collection_ids: ["rec"], year: 2026,
});
const archived = paper("archive", "Archived paper", { reading_status: "archived" });
const noop = () => {};
let host: HTMLDivElement;
let root: Root;
let restoreScrollTo: PropertyDescriptor | undefined;
let restoreHitTest: PropertyDescriptor | undefined;

beforeEach(() => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  restoreScrollTo = Object.getOwnPropertyDescriptor(Element.prototype, "scrollTo");
  restoreHitTest = Object.getOwnPropertyDescriptor(document, "elementFromPoint");
  Object.defineProperty(Element.prototype, "scrollTo", { configurable: true,
    value: vi.fn(function (this: Element, { top }: ScrollToOptions) {
      if (this.scrollTop === top) return;
      this.scrollTop = top ?? 0;
      this.dispatchEvent(new Event("scroll"));
    }),
  });
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});

afterEach(() => {
  act(() => root.unmount());
  host.remove();
  if (restoreScrollTo) Object.defineProperty(Element.prototype, "scrollTo", restoreScrollTo);
  else Reflect.deleteProperty(Element.prototype, "scrollTo");
  if (restoreHitTest) Object.defineProperty(document, "elementFromPoint", restoreHitTest);
  else Reflect.deleteProperty(document, "elementFromPoint");
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

const render = (node: ReactNode) => act(() => root.render(<LazyMotion features={domAnimation}>{node}</LazyMotion>));
const click = (target: HTMLElement) => act(() => target.click());
const control = (label: string) => host.querySelector<HTMLButtonElement>(`button[aria-label="${label}"]`)!;
const buttonText = (text: string) => [...host.querySelectorAll("button")].find((button) => button.textContent === text)!;
const rowTitles = () => [...host.querySelectorAll(".pf-library-title-open")].map((button) => button.textContent);
const libraryCanvas = () => host.querySelector<HTMLElement>(".pf-library-canvas")!;
const focalId = () => host.querySelector<HTMLElement>(".pf-library-slot[data-focal] .pf-library-card")?.dataset.paperId;
const scrollLibrary = (top: number) => act(() => libraryCanvas().scrollTo({ top }));
const pressLibraryKey = (key: string) => {
  const event = new KeyboardEvent("keydown", { key, cancelable: true });
  act(() => window.dispatchEvent(event));
  return event;
};

const CARD_HEIGHT = 238;
const FAN_STRIDE = CARD_HEIGHT + 62;
const LIST_TOP = 172;
const FIRST_DOCK = LIST_TOP - STICKY_TOP;

function mockLibraryGeometry({ fan = false, maxScroll = 1000 } = {}) {
  vi.stubGlobal("matchMedia", (media: string) => ({ media, matches: fan ? media === FAN_MEDIA : media === "(prefers-reduced-motion: reduce)",
    addEventListener: noop, removeEventListener: noop }));
  vi.spyOn(Element.prototype, "clientHeight", "get").mockReturnValue(600);
  vi.spyOn(Element.prototype, "scrollHeight", "get").mockReturnValue(600 + maxScroll);
  vi.spyOn(HTMLElement.prototype, "offsetHeight", "get").mockImplementation(function (this: HTMLElement) {
    return this.classList.contains("pf-library-list") ? 1500 : CARD_HEIGHT;
  });
  vi.spyOn(HTMLElement.prototype, "offsetTop", "get").mockImplementation(function (this: HTMLElement) {
    return this.parentElement ? [...this.parentElement.children].indexOf(this) * 270 : 0;
  });
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
    const scroll = this.closest(".pf-library-canvas")?.scrollTop ?? 0;
    return new DOMRect(0, this.classList.contains("pf-library-list") ? LIST_TOP - scroll : 0, 860, 600);
  });
  const computedStyle = window.getComputedStyle;
  vi.stubGlobal("getComputedStyle", (element: Element) => {
    const style = computedStyle(element);
    if (element.matches(".pf-library-list[data-fan] > .pf-library-slot:not(:last-child)")) style.marginBlockEnd = "62px";
    if (element.matches(".pf-library-card")) {
      style.borderTopWidth = "1px";
      style.paddingTop = "16px";
    }
    if (element.matches(".pf-library-rail")) style.minHeight = "30px";
    return style;
  });
}

type LibraryProps = Omit<ComponentProps<typeof ControlledLibraryCanvas>, "scope" | "scopeOptions" | "onScopeChange">;
function HomeLibraryCanvas(props: LibraryProps) {
  const [scope, setScope] = useState<LibraryScope>("all");
  const scopeOptions = props.papers.some((paper) => paper.reading_status === "archived")
    ? LIBRARY_SCOPES_WITH_ARCHIVED : LIBRARY_SCOPES;
  return <ControlledLibraryCanvas {...props} scope={scope} scopeOptions={scopeOptions} onScopeChange={setScope} />;
}

const libraryProps: LibraryProps = {
  papers: [draft, read, archived], sort: "recent", processingByPaper: { draft: 23 },
  pendingPaperActions: new Set(), justCompletedPaperIds: new Set(), savingRatings: {},
  scrollToTopRequest: 0, onSortChange: noop, onSelectPaper: noop, onToggleStar: noop, onDeletePaper: noop,
  onCancelPaperJob: noop, onRatePaper: noop,
  omniInputRef: { current: null }, onOmniVisibilityChange: noop, onAskLibrary: noop, onSearchDiscover: noop,
  onDropFiles: noop, onOpenBatchIngest: noop, onFocalPaperChange: noop, onIngested: async () => {}, onToast: noop, onScrollStateChange: noop,
};

describe("PaperOrgMark", () => {
  it("uses a two-letter monogram for missing, unsafe, and generic emblem icons", () => {
    for (const metadata of [
      {},
      { icon_kind: "emblem" as const, icon_url: "/api/papers/read/assets/icon.svg" },
      { icon_kind: "org" as const, icon_url: "javascript:alert(1)" },
    ]) {
      render(<PaperOrgMark paper={{ ...read, primary_org: "Example University", ...metadata }} />);
      expect(host.querySelector(".pf-library-org-mark")?.textContent).toBe("EU");
      expect(host.querySelector("img, svg")).toBeNull();
    }
  });

  it.each([
    { file: "favicon.ico", width: 16, height: 16, loaded: true },
    { file: "favicon.ico", width: 24, height: 24, loaded: true },
    { file: "favicon.ico", width: 32, height: 32, loaded: true },
    { file: "favicon.ico", width: 15, height: 32, loaded: false },
    { file: "emblem.SVG?v=1", width: 16, height: 16, loaded: true },
  ])("sets loaded=$loaded for $file at $width×$height", async ({ file, width, height, loaded }) => {
    const iconUrl = `/api/papers/${read.id}/assets/${file}`;
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response('<svg xmlns="http://www.w3.org/2000/svg"><path fill="black"/></svg>')));
    render(<PaperOrgMark paper={{ ...read, icon_url: iconUrl }} />);
    const mark = host.querySelector(".pf-library-org-mark")!;
    const img = mark.querySelector("img")!;
    expect(mark.textContent).toBe("AR");

    Object.defineProperties(img, { naturalWidth: { value: width }, naturalHeight: { value: height } });
    await act(async () => { img.dispatchEvent(new Event("load")); });
    expect(mark.classList.contains("is-loaded")).toBe(loaded);
    expect(mark.textContent).toBe(loaded ? "" : "AR");
    expect(mark.querySelector("img")).toBe(loaded ? img : null);
  });

  it("falls back when an otherwise valid SVG loses its paint outside its source page", async () => {
    const svg = '<svg xmlns="http://www.w3.org/2000/svg"><path class="field"/><path class="detail"/></svg>';
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(svg)));
    render(<PaperOrgMark paper={{ ...read, primary_org: "Example Lab", icon_kind: "org", icon_url: '/api/papers/read/assets/org.svg' }} />);
    const img = host.querySelector("img")!;
    Object.defineProperties(img, { naturalWidth: { value: 100 }, naturalHeight: { value: 100 } });
    await act(async () => { img.dispatchEvent(new Event("load")); });
    expect(host.querySelector("img")).toBeNull();
    expect(host.querySelector(".pf-library-org-mark")?.textContent).toBe("EL");
  });

  it("shares the paint check between rail and colophon marks and accepts viewBox-only SVGs", async () => {
    const iconUrl = "/api/papers/read/assets/viewbox.svg";
    const svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><path fill="black"/></svg>';
    const fetchSvg = vi.fn().mockResolvedValue(new Response(svg));
    vi.stubGlobal("fetch", fetchSvg);
    render(<HomeLibraryCanvas {...libraryProps} papers={[{ ...read, icon_url: iconUrl }]} />);
    const images = [...host.querySelectorAll<HTMLImageElement>(`.pf-library-org-mark img[src="${iconUrl}"]`)];
    expect(images).toHaveLength(2);
    await act(async () => {
      for (const image of images) {
        expect(image.naturalWidth).toBe(0);
        image.dispatchEvent(new Event("load"));
      }
    });
    expect(fetchSvg).toHaveBeenCalledExactlyOnceWith(iconUrl, { credentials: "same-origin", redirect: "error", referrerPolicy: "no-referrer" });
    expect(host.querySelectorAll(".pf-library-org-mark.is-loaded img")).toHaveLength(2);
  });
});

const setValue = (field: HTMLInputElement | HTMLTextAreaElement, value: string) => act(() => {
  Object.getOwnPropertyDescriptor(Object.getPrototypeOf(field), "value")?.set?.call(field, value);
  field.dispatchEvent(new Event("input", { bubbles: true }));
});
const importField = () => host.querySelector<HTMLTextAreaElement>('[aria-label="搜索书库、问 AI 或导入论文"]')!;
const submitOmni = () => act(async () => {
  importField().dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true }));
});
const imported = (input_raw: string): PaperIngestResultItem => ({
  input_raw, paper_id: "imported", job_id: null, deduplicated: false, status: "queued", error: null,
});

it("joins the fan poses with continuous first derivatives and leaves a 14px focal gap", () => {
  const pose = (distance: number) => fanPose(distance, CARD_HEIGHT);
  expect(pose(0)).toEqual({ y: 0, scale: 1, tilt: 0, opacity: 1, fold: 0 });
  expect(pose(1).y).toBe(252);
  expect(pose(2).y - pose(1).y).toBe(140);
  for (const [depth, top, scale] of [[1, 125, 0.968], [2, 94, 0.936], [3, 63, 0.904]] as const) {
    const spine = pose(-depth);
    expect(STICKY_TOP + spine.y).toBe(top);
    expect(spine.scale).toBeCloseTo(scale, 5);
    expect(spine.fold).toBe(1);
  }
  for (const distance of [0.25, 1, 1.5, 2, 3, 8]) {
    expect(pose(distance).scale).toBe(1);
    expect(pose(distance).tilt).toBeLessThanOrEqual(2.2);
  }
  expect(pose(-4).opacity).toBe(0);
  const epsilon = 0.000001;
  for (const point of [-4, -3.25, -3, -2.75, -1, -0.25, 0, 0.25, 1, 2, 3]) {
    const center = pose(point);
    for (const key of ["y", "scale", "tilt", "opacity", "fold"] as const) {
      const before = (center[key] - pose(point - epsilon)[key]) / epsilon;
      const after = (pose(point + epsilon)[key] - center[key]) / epsilon;
      expect(before, `${key} at ${point}`).toBeCloseTo(after, 2);
    }
  }
});

it.each([[CARD_HEIGHT, FAN_STEP], [198, DISCOVER_FAN_STEP]])(
  "keeps text visible on a %ipx card while it has space above the incoming card",
  (height, step) => {
    const reveal = (depth: number) => {
      const receding = fanPose(-depth, height, step);
      const incoming = fanPose(1 - depth, height, step);
      return recedingCardReveal((incoming.y - receding.y) / receding.scale);
    };
    expect(reveal(0.35)).toEqual({ body: 1, spine: 0 });
    expect(reveal(0.55).body).toBeGreaterThan(0.4);
    expect(reveal(0.55).spine).toBe(0);
    const midTuck = reveal(0.85);
    expect(midTuck.spine).toBeGreaterThan(0.65);
    expect(midTuck.body + midTuck.spine).toBe(1);
    expect(reveal(1)).toEqual({ body: 0, spine: 1 });
    expect(fanPose(2, height, step).y - fanPose(1, height, step).y).toBe(step);
  },
);

describe("HomeLibraryCanvas", () => {
  it("converts summary ratios when live job percentages are unavailable", () => {
    render(<HomeLibraryCanvas {...libraryProps} processingByPaper={undefined}
      papers={[{ ...draft, job_progress: 0.45 }, { ...read, pipeline_state: "partial", job_progress: 0.45 }]} />);
    for (const id of [draft.id, read.id]) {
      const status = host.querySelector(`[data-paper-id="${id}"] .pf-library-job`)!;
      expect(status.textContent).toBe("45%");
      expect(status.querySelector('[role="progressbar"]')?.getAttribute("aria-valuenow")).toBe("45");
    }
    expect(host.textContent).not.toContain("0.45%");
  });

  it("offers status for stopped jobs and progress for jobs in the queue or running", () => {
    render(<HomeLibraryCanvas {...libraryProps} papers={[
      { ...draft, pipeline_state: "failed", error_message: "模型请求失败" },
      { ...read, pipeline_state: "interrupted" },
      { ...archived, pipeline_state: "queued" },
      paper("active", "Running", { pipeline_state: "translating", job_progress: 0.45 }),
    ]} />);
    for (const [id, title] of [["draft", "翻译中断：模型请求失败"], ["read", "已暂停"]]) {
      const card = host.querySelector(`[data-paper-id="${id}"]`)!;
      expect(card.querySelector(".pf-library-job .pf-status-dot")).not.toBeNull();
      expect(card.querySelector(".pf-library-job")?.getAttribute("title")).toBe(title);
      expect(card.querySelector(".pf-library-track")).toBeNull();
      expect(card.querySelector(".pf-library-open-cue")?.textContent).toBe("查看状态");
    }
    for (const id of ["archive", "active"]) {
      const card = host.querySelector(`[data-paper-id="${id}"]`)!;
      expect(card.querySelector(".pf-library-track")).not.toBeNull();
      expect(card.querySelector(".pf-library-open-cue")?.textContent).toBe("查看进度");
    }
  });

  it("switches between mutually exclusive scopes and only counts filtered rows", () => {
    const reading = paper("reading", "Reading now", { reading_status: "reading", created_at: "2025-12-31" });
    render(<HomeLibraryCanvas {...libraryProps} papers={[draft, read, archived, reading]} />);
    const scopes = [...host.querySelectorAll<HTMLButtonElement>(".pf-library-scopes button")];
    expect(scopes.map((button) => button.textContent)).toEqual(["全部", "在读", "未读", "已读", "收藏", "已归档"]);
    expect(host.querySelector(".pf-library-count")).toBeNull();
    expect(host.querySelector('[data-paper-id="draft"] [role="progressbar"]')?.getAttribute("aria-valuenow")).toBe("23");

    for (const [label, title] of [
      ["在读", "Reading now"], ["未读", "正在准备的论文"], ["收藏", "已读的论文"],
      ["已读", "已读的论文"], ["已归档", "Archived paper"],
    ] as const) {
      const button = buttonText(label);
      click(button);
      expect(rowTitles()).toEqual([title]);
      expect(scopes.filter((scope) => scope.getAttribute("aria-pressed") === "true")).toEqual([button]);
      expect(button.querySelector(".pf-library-scope-active")).not.toBeNull();
      expect(host.querySelector(".pf-library-count")?.textContent).toBe("1 / 4");
    }

    click(buttonText("全部"));
    expect(rowTitles()).toHaveLength(4);
    expect(host.querySelector(".pf-library-count")).toBeNull();
    render(<HomeLibraryCanvas {...libraryProps} papers={[draft, read, reading]} />);
    expect(buttonText("已归档")).toBeUndefined();
  });

  it("uses the same reading state for scope, card label and continuation", () => {
    const cases = [
      ["unread", 0.01, "未读", "未读"],
      ["unread", 0.05, "在读", "已读 5%"],
      ["reading", 0, "在读", "在读"],
      ["reading", 0.02, "在读", "已读 2%"],
      ["reading", 0.9199, "在读", "已读 91%"],
      ["unread", 0.92, "已读", "已读完"],
      ["read", 0.25, "已读", "已读完"],
      ["archived", 1, "已归档", "已归档"],
    ] as const;
    const papers = cases.map(([reading_status, reading_progress], index) => paper(`position-${index}`, `Paper ${index}`, {
      reading_status, reading_progress, last_opened_at: `2026-05-0${index + 1}`,
    }));
    render(<HomeLibraryCanvas {...libraryProps} papers={papers} />);
    const labels = () => new Map([...host.querySelectorAll<HTMLElement>(".pf-library-card")].map((card) => [
      card.dataset.paperId, card.querySelector(".pf-library-reading")?.textContent,
    ]));
    for (const scope of ["未读", "在读", "已读", "已归档"] as const) {
      click(buttonText(scope));
      const matching = cases.flatMap(([, , expectedScope, label], index) =>
        expectedScope === scope ? [[papers[index]!.id, label] as const] : []);
      expect(labels()).toEqual(new Map(matching));
      const resume = host.querySelector(".pf-library-resume")?.closest<HTMLElement>(".pf-library-card");
      expect(resume?.dataset.paperId).toBe(scope === "在读" ? "position-4" : undefined);
    }
  });

  it("lists the eight domains by count, keeps the first two per paper and matches either label or key", () => {
    const tagged = { ...read, tags: ["RecSys", "基座与架构", "Foundation", "LLM", "冷启动", "多模态"] };
    const otherDomains = ["ReasoningRL", "智能体", "multimodal", "基础设施", "eval", "跨学科与前沿"];
    const papers = [draft, tagged, archived, ...otherDomains.map((tag, index) =>
      paper(`domain-${index}`, tag, { tags: [tag] }))];
    render(<HomeLibraryCanvas {...libraryProps} papers={papers} />);
    const list = host.querySelector(".pf-library-list");
    const retained = host.querySelector('.pf-library-card[data-paper-id="read"]');
    const filter = control("领域：全部领域");
    click(filter);
    const options = () => [...document.querySelectorAll<HTMLElement>('[role="listbox"][aria-label="领域"] [role="option"]')];
    expect(options().map((option) => option.textContent)).toEqual([
      "全部领域", "基座与架构2", "推理与强化学习1", "智能体1", "多模态1", "系统与基础设施1", "评测与基准1", "搜广推1", "跨学科与前沿1",
    ]);
    expect(retained?.querySelector(".pf-library-domain-text")?.textContent).toBe("搜广推 · 基座与架构");
    expect(host.textContent).not.toMatch(/专题|冷启动/);
    click(options()[1]!);
    expect(rowTitles()).toEqual(["已读的论文", "正在准备的论文"]);
    expect(host.querySelector(".pf-library-list")).toBe(list);
    expect(host.querySelector(".pf-library-card")).toBe(retained);
    expect(host.querySelector(".pf-library-count")?.textContent).toBe("2 / 9");

    click(buttonText("已归档"));
    expect(host.textContent).toContain("暂无符合条件的论文");
    expect(host.querySelector(".pf-library-count")?.textContent).toBe("0 / 9");
    click(filter);
    act(() => document.activeElement?.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true })));
    expect(document.querySelector('[role="listbox"][aria-label="领域"]:not([inert])')).toBeNull();
    expect(document.activeElement).toBe(filter);

    render(<HomeLibraryCanvas {...libraryProps} papers={[{ ...draft, tags: ["LLM"] }, archived]} />);
    expect(host.querySelector('[aria-label^="领域"]')).toBeNull();
    expect(rowTitles()).toEqual(["Archived paper"]);
  });

  it("opens the import modal when empty and submits a link with Enter", async () => {
    const url = "https://arxiv.org/abs/2601.12345";
    const ingest = vi.spyOn(api, "ingestPapers").mockResolvedValue({ items: [imported(url)] });
    const onIngested = vi.fn(async () => {});
    const onOpenBatchIngest = vi.fn();
    render(<HomeLibraryCanvas {...libraryProps} onIngested={onIngested} onOpenBatchIngest={onOpenBatchIngest} />);
    const quickIngest = importField().form!;
    expect(quickIngest.querySelectorAll("button")).toHaveLength(1);
    expect(quickIngest.querySelector('input[type="file"]')).toBeNull();
    expect(importField().placeholder).toBe("搜索书库、问 AI，或粘贴 arXiv / DOI 链接 / 拖入 PDF…");
    click(buttonText("导入论文"));
    expect(onOpenBatchIngest).toHaveBeenCalledOnce();
    expect(ingest).not.toHaveBeenCalled();
    setValue(importField(), url);
    expect(buttonText("开始导入").classList.contains("pf-btn-primary")).toBe(true);
    await act(async () => {
      importField().dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true }));
    });
    expect(ingest).toHaveBeenCalledExactlyOnceWith({ inputs: [url] });
    expect(onIngested).toHaveBeenCalledWith([imported(url)]);
    expect(importField().value).toBe("");
  });

  it("previews a batch, skips existing and repeated inputs, and enforces the shared limit", async () => {
    const inputs = ["2601.12345", "10.1000/182"];
    const withDoi = { ...read, doi: "10.1000/EXISTING" };
    const ingest = vi.spyOn(api, "ingestPapers").mockResolvedValue({ items: inputs.map(imported) });
    const onToast = vi.fn();
    const onIngested = vi.fn(async () => {});
    render(<HomeLibraryCanvas {...libraryProps} papers={[draft, withDoi]} onIngested={onIngested} onToast={onToast} />);
    setValue(importField(), `  ${inputs[0]}v1\n\n  ${inputs[1]}  \nhttps://doi.org/10.1000/existing\narXiv:${inputs[0]}v2`);
    expect(buttonText("导入 4 篇")).toBeDefined();
    expect(ingest).not.toHaveBeenCalled();
    ingest.mockResolvedValueOnce({ items: [imported(`${inputs[0]}v1`), imported(inputs[1]!)] });
    await submitOmni();
    expect(ingest).toHaveBeenCalledExactlyOnceWith({ inputs: [`${inputs[0]}v1`, inputs[1]] });
    expect(onIngested).toHaveBeenCalledExactlyOnceWith([
      imported(`${inputs[0]}v1`), imported(inputs[1]!),
      expect.objectContaining({ paper_id: withDoi.id, deduplicated: true, status: "existing" }),
      expect.objectContaining({ input_raw: `arXiv:${inputs[0]}v2`, deduplicated: true, status: "existing" }),
    ]);
    const tooMany = Array.from({ length: PAPER_INGEST_LIMIT + 1 }, (_, i) => `10.1234/${i}`).join("\n");
    setValue(importField(), tooMany);
    await submitOmni();
    expect(ingest).toHaveBeenCalledTimes(1);
    expect(onToast).toHaveBeenCalledWith("error", `每批最多导入 ${PAPER_INGEST_LIMIT} 篇论文`);
  });

  it("keeps only failed entries in the quick import field after partial success", async () => {
    const failed: PaperIngestResultItem = {
      ...imported("10.1000/unavailable"), status: "error", paper_id: null, error: "来源暂不可用",
    };
    const items = [imported("2601.12345"), failed];
    vi.spyOn(api, "ingestPapers").mockResolvedValue({ items });
    const onToast = vi.fn();
    render(<HomeLibraryCanvas {...libraryProps} onToast={onToast} />);
    setValue(importField(), items.map((item) => item.input_raw).join("\n"));
    await submitOmni();
    expect(importField().value).toBe(failed.input_raw);
    expect(onToast).toHaveBeenCalledWith("error", "1 篇导入失败：来源暂不可用");
  });

  it("filters indexed metadata live, composes with library scope, and sends exact queries to AI and Discover", async () => {
    const onAskLibrary = vi.fn();
    const onSearchDiscover = vi.fn();
    const paperWithMeta = { ...read, authors: ["Mina Chen"], primary_org: "Microsoft",
      venue: "NeurIPS", one_line_summary: "研究长上下文注意力" };
    render(<HomeLibraryCanvas {...libraryProps} papers={[draft, paperWithMeta, archived]}
      onAskLibrary={onAskLibrary} onSearchDiscover={onSearchDiscover} />);

    for (const query of ["mina MICROSOFT", "NeurIPS", "注意力", "RecSys", "Already", "已读的论文"]) {
      setValue(importField(), query);
      expect(rowTitles()).toEqual(["已读的论文"]);
    }
    click(buttonText("跨论文问 AI"));
    expect(onAskLibrary).toHaveBeenLastCalledWith("已读的论文");
    click(buttonText("未读"));
    expect(rowTitles()).toEqual([]);
    expect(buttonText("去发现搜 arXiv").classList.contains("pf-btn-primary")).toBe(true);
    await submitOmni();
    expect(onSearchDiscover).toHaveBeenCalledExactlyOnceWith("已读的论文");

    click(buttonText("全部"));
    setValue(importField(), "研究长上下文注意力？");
    expect(rowTitles()).toEqual(["已读的论文"]);
    expect(buttonText("问书库 AI").classList.contains("pf-btn-primary")).toBe(true);
    await submitOmni();
    expect(onAskLibrary).toHaveBeenLastCalledWith("研究长上下文注意力？");
    setValue(importField(), "注意力 论文有哪些？");
    expect(rowTitles()).toEqual(["已读的论文"]);
    click(control("清除书库搜索"));
    expect(rowTitles()).toHaveLength(3);
  });

  it.each(["arxiv:2501.12948v7", "https://arxiv.org/pdf/2501.12948v3.pdf", "https://doi.org/10.1000/test",
    "http://EXAMPLE.com/article/#abstract", "https://example.org/fulltext?version=2#citation"])(
    "opens the exact existing paper for %s without ingesting it",
    async (input) => {
      const existing = { ...read, arxiv_id: "2501.12948v1", doi: "10.1000/TEST",
        source_url: "https://example.com/article", original_url: "https://example.org/fulltext?version=2" };
      const onSelectPaper = vi.fn();
      const ingest = vi.spyOn(api, "ingestPapers");
      render(<HomeLibraryCanvas {...libraryProps} papers={[draft, existing, archived]} onSelectPaper={onSelectPaper} />);
      click(buttonText("未读"));
      setValue(importField(), input);
      expect(rowTitles()).toEqual(["已读的论文"]);
      expect(buttonText("已在书库 · 打开")).toBeDefined();
      await submitOmni();
      expect(onSelectPaper).toHaveBeenCalledExactlyOnceWith(existing.id);
      expect(ingest).not.toHaveBeenCalled();
    },
  );

  it("orders by creation and last open time with a creation tie-break", () => {
    const papers = [
      { ...draft, created_at: "2026-01-01", updated_at: "2026-05-01", last_opened_at: "2026-03-01T00:00:00Z", year: 2026, ai_rating: 4 },
      { ...read, created_at: "2026-01-02", updated_at: "2026-04-01", last_opened_at: "2026-03-01T00:00:00+00:00", user_rating: 4 },
      { ...archived, created_at: "2026-01-03", updated_at: "2026-02-01", last_opened_at: null, year: 2026, ai_rating: 4 },
    ];
    const createdOrder = ["Archived paper", "已读的论文", "正在准备的论文"];
    for (const sort of ["recent", "rating", "year"] as const) {
      render(<HomeLibraryCanvas {...libraryProps} papers={papers} sort={sort} />);
      expect(rowTitles()).toEqual(createdOrder);
    }
    render(<HomeLibraryCanvas {...libraryProps} papers={papers} sort="last_read" />);
    expect(rowTitles()).toEqual(["已读的论文", "正在准备的论文", "Archived paper"]);
  });

  it("breaks exact creation ties by descending ID and keeps timestamp precision for last-read ordering", () => {
    const created_at = "2026-01-01T00:00:00.123456+00:00";
    const first = { ...draft, created_at, last_opened_at: "2026-03-01T00:00:00.001002+00:00" };
    const second = { ...read, created_at, last_opened_at: "2026-03-01T00:00:00.001001Z" };
    render(<HomeLibraryCanvas {...libraryProps} papers={[first, second]} />);
    expect(rowTitles()).toEqual(["已读的论文", "正在准备的论文"]);
    render(<HomeLibraryCanvas {...libraryProps} papers={[second, first]} sort="last_read" />);
    expect(rowTitles()).toEqual(["正在准备的论文", "已读的论文"]);
  });

  it("reports the focal card and preserves keyboard navigation independently of the resume cue", () => {
    const papers = [
      { ...read, last_opened_at: "2026-04-01" },
      { ...draft, pipeline_state: "completed" as const, last_opened_at: "2026-03-01", reading_progress: 0.33 },
      { ...archived, last_opened_at: "2026-05-01", reading_progress: 0.4 },
    ];
    const onSelectPaper = vi.fn();
    const onFocalPaperChange = vi.fn();
    render(<HomeLibraryCanvas {...libraryProps} papers={papers}
      onSelectPaper={onSelectPaper} onFocalPaperChange={onFocalPaperChange} />);
    const active = () => host.querySelector<HTMLElement>(".pf-library-slot[data-focal] .pf-library-card")?.dataset.paperId;
    const press = (key: string) => act(() => window.dispatchEvent(new KeyboardEvent("keydown", { key, cancelable: true })));
    const resume = host.querySelector('[data-paper-id="draft"]')!;
    expect(resume.querySelector(".pf-library-resume")?.textContent).toBe("正在精读");
    expect(resume.querySelector(".pf-library-reading")?.textContent).toBe("已读 33%");
    expect(resume.querySelectorAll(".pf-library-reading, .pf-library-job")).toHaveLength(1);
    expect(active()).toBe("read");
    expect(onFocalPaperChange).toHaveBeenLastCalledWith(papers[0]);
    press("j");
    expect(active()).toBe("draft");
    expect(onFocalPaperChange).toHaveBeenLastCalledWith(papers[1]);
    press("ArrowDown");
    expect(active()).toBe("archive");
    press("k");
    press("ArrowUp");
    expect(active()).toBe("read");
    press("ArrowDown");
    expect(onSelectPaper).not.toHaveBeenCalled();
    press("Enter");
    expect(onSelectPaper).toHaveBeenCalledExactlyOnceWith("draft");
    click(buttonText("收藏"));
    expect(active()).toBe("read");
    expect(host.querySelector(".pf-library-resume")).toBeNull();
  });

  it("resets scroll and focal position for sort, scope and domain changes", () => {
    mockLibraryGeometry();
    const onScrollStateChange = vi.fn();
    const props = { ...libraryProps, onScrollStateChange };
    render(<HomeLibraryCanvas {...props} />);
    const beforeSort = rowTitles();
    scrollLibrary(600);
    expect(focalId()).toBe("archive");
    render(<HomeLibraryCanvas {...props} sort="year" />);
    expect(rowTitles()).toEqual(beforeSort);
    expect(libraryCanvas().scrollTop).toBe(0);
    expect(focalId()).toBe("read");
    expect(onScrollStateChange).toHaveBeenLastCalledWith("top");

    scrollLibrary(600);
    click(buttonText("未读"));
    expect(libraryCanvas().scrollTop).toBe(0);
    expect(focalId()).toBe("draft");
    expect(onScrollStateChange).toHaveBeenLastCalledWith("top");

    click(buttonText("全部"));
    scrollLibrary(600);
    click(control("领域：全部领域"));
    click([...document.querySelectorAll<HTMLElement>('[role="option"]')].find((option) => option.textContent?.includes("基座与架构"))!);
    expect(libraryCanvas().scrollTop).toBe(0);
    expect(focalId()).toBe("draft");
    expect(onScrollStateChange).toHaveBeenLastCalledWith("top");
  });

  it("returns card zero to the start of the canvas and leaves boundary arrows native", () => {
    mockLibraryGeometry();
    const onScrollStateChange = vi.fn();
    render(<HomeLibraryCanvas {...libraryProps} onScrollStateChange={onScrollStateChange} />);
    scrollLibrary(286);
    expect(focalId()).toBe("draft");
    expect(pressLibraryKey("ArrowUp").defaultPrevented).toBe(true);
    expect(libraryCanvas().scrollTop).toBe(0);
    expect(focalId()).toBe("read");
    expect(onScrollStateChange).toHaveBeenLastCalledWith("top");
    expect(pressLibraryKey("ArrowUp").defaultPrevented).toBe(false);
    scrollLibrary(600);
    expect(pressLibraryKey("ArrowDown").defaultPrevented).toBe(false);
  });

  it("resumes flat focal tracking after a clamped move that produces no scroll event", () => {
    mockLibraryGeometry({ maxScroll: 200 });
    render(<HomeLibraryCanvas {...libraryProps} />);
    scrollLibrary(200);
    expect(focalId()).toBe("archive");
    pressLibraryKey("ArrowUp");
    expect(libraryCanvas().scrollTop).toBe(200);
    expect(focalId()).toBe("draft");
    scrollLibrary(100);
    expect(focalId()).toBe("read");
  });

  it.each(["PageUp", "PageDown", "Home", "End", " "])("releases pending navigation on native scroll key %j", (key) => {
    mockLibraryGeometry();
    render(<HomeLibraryCanvas {...libraryProps} />);
    const canvas = libraryCanvas();
    vi.spyOn(canvas, "scrollTo").mockImplementationOnce(noop);
    pressLibraryKey("ArrowDown");
    expect(focalId()).toBe("draft");
    expect(pressLibraryKey(key).defaultPrevented).toBe(false);
    scrollLibrary(600);
    expect(focalId()).toBe("archive");
  });

  it("starts keyboard navigation from the actual focal card after an interrupted smooth scroll settles", () => {
    vi.useFakeTimers();
    mockLibraryGeometry({ fan: true });
    render(<HomeLibraryCanvas {...libraryProps} />);
    const canvas = libraryCanvas();
    const scrollTo = vi.spyOn(canvas, "scrollTo").mockImplementationOnce(() => {
      canvas.scrollTop = FIRST_DOCK + 30;
      canvas.dispatchEvent(new Event("scroll"));
    });
    pressLibraryKey("j");
    act(() => vi.advanceTimersByTime(160));
    expect(focalId()).toBe("read");
    pressLibraryKey("j");
    expect(scrollTo.mock.calls).toEqual([
      [{ top: FIRST_DOCK + FAN_STRIDE, behavior: "smooth" }],
      [{ top: FIRST_DOCK + FAN_STRIDE, behavior: "smooth" }],
    ]);
  });

  it("keeps parted cards steady across brief gaps and during the next card's hover intent", () => {
    vi.useFakeTimers();
    mockLibraryGeometry({ fan: true });
    const animation = vi.spyOn(window, "requestAnimationFrame");
    render(<HomeLibraryCanvas {...libraryProps} />);
    const canvas = libraryCanvas();
    const cards = [...canvas.querySelectorAll<HTMLElement>(".pf-library-card")];
    const hit = vi.fn();
    Object.defineProperty(document, "elementFromPoint", { configurable: true, value: hit });
    const move = (target: HTMLElement) => {
      hit.mockReturnValue(target);
      if (target === canvas) {
        act(() => canvas.querySelector(".pf-library-list")!.dispatchEvent(new Event("pointerleave")));
        return;
      }
      const event = new MouseEvent("pointermove", { bubbles: true });
      Object.defineProperty(event, "pointerType", { value: "mouse" });
      act(() => target.dispatchEvent(event));
    };
    const time = (ms: number) => act(() => vi.advanceTimersByTime(ms));
    const translate = (card: HTMLElement) => Number(card.style.transform.match(/, (-?[\d.]+)px/)?.[1]);
    const initial = cards.map(translate);
    const reveal = (name: string) => cards.map((card) => Number(card.querySelector<HTMLElement>(`[data-fan-${name}]`)!.style.opacity || "1"));
    expect(reveal("summary")).toEqual([1, 0, 1]);
    expect(reveal("colophon")).toEqual([1, 0, 1]);

    move(cards[1]!);
    time(84);
    expect(cards.map(translate)).toEqual(initial);
    move(canvas);
    time(200);
    expect(cards.map(translate)).toEqual(initial);
    move(cards[1]!);
    time(800);
    expect(translate(cards[0]!)).toBe(initial[0]);
    expect(translate(cards[1]!)).toBeCloseTo(initial[1]! - 2);
    expect(cards[1]!.style.transform).toContain("scale(1.0060)");
    const shiftBelow = translate(cards[2]!) - initial[2]!;
    const gap = FAN_STEP + shiftBelow + 2 - CARD_HEIGHT * 1.006;
    expect(gap).toBeGreaterThanOrEqual(12);
    expect(gap).toBeLessThan(14);
    expect(reveal("summary")[1]).toBe(1);
    expect(reveal("colophon")[1]).toBe(1);
    const frames = animation.mock.calls.length;
    time(1000);
    expect(animation).toHaveBeenCalledTimes(frames);

    const parted = () => cards.map((card) => card.parentElement?.hasAttribute("data-parted"));
    const beforeGap = translate(cards[2]!);
    move(canvas);
    time(100);
    expect(parted()).toEqual([false, true, false]);
    move(cards[2]!);
    time(84);
    expect(parted()).toEqual([false, true, false]);
    expect(translate(cards[2]!)).toBe(beforeGap);
    time(40);
    expect(parted()).toEqual([false, false, true]);
    expect(translate(cards[2]!)).toBeGreaterThan(initial[2]!);
    hit.mockReturnValue(canvas);
    time(1500);
    expect(parted()).toEqual([false, false, false]);

    move(cards[1]!);
    time(800);
    move(canvas);
    time(119);
    expect(parted()).toEqual([false, true, false]);
    time(40);
    expect(parted()).toEqual([false, false, false]);
  });

  it("preserves the focal paper on background insertion and transfers focus from a returning spine", () => {
    vi.useFakeTimers();
    mockLibraryGeometry({ fan: true });
    const onSelectPaper = vi.fn();
    render(<HomeLibraryCanvas {...libraryProps} onSelectPaper={onSelectPaper} />);
    const canvas = libraryCanvas();
    const first = canvas.querySelector<HTMLElement>(".pf-library-card")!;
    const time = (ms: number) => act(() => vi.advanceTimersByTime(ms));
    scrollLibrary(FIRST_DOCK + FAN_STRIDE);
    time(1500);
    const tucked = first.querySelector<HTMLButtonElement>(".pf-library-tucked-title")!;
    expect(first.parentElement?.hasAttribute("data-tucked")).toBe(true);
    expect(tucked.inert).toBe(false);
    expect(first.querySelector<HTMLElement>("[data-fan-actions]")?.inert).toBe(true);
    const byline = first.querySelector<HTMLElement>("[data-fan-byline]")!;
    const shift = Number(byline.style.transform.match(/translateY\((-?[\d.]+)px\)/)?.[1]);
    expect((32 + shift) * 0.968).toBeCloseTo(15.5, 1);

    const added = paper("new", "Newly imported", { created_at: "2026-01-02" });
    render(<HomeLibraryCanvas {...libraryProps} papers={[added, ...libraryProps.papers]} onSelectPaper={onSelectPaper} />);
    expect(canvas.scrollTop).toBe(FIRST_DOCK + 2 * FAN_STRIDE);
    expect(host.querySelector(".pf-library-slot[data-focal] .pf-library-card")?.getAttribute("data-paper-id")).toBe("draft");
    act(() => tucked.focus());
    expect(document.activeElement).toBe(tucked);
    const title = first.querySelector<HTMLButtonElement>(".pf-library-title-open")!;
    const focus = title.focus.bind(title);
    const transfer = vi.spyOn(title, "focus").mockImplementation((options) => {
      expect(tucked.inert).toBe(false);
      expect(title.closest<HTMLElement>(".pf-library-card-body")?.inert).toBe(false);
      focus(options);
    });
    click(tucked); // Native Enter dispatches a click on the focused button.
    expect(canvas.scrollTop).toBe(FIRST_DOCK + FAN_STRIDE);
    time(1500);
    expect(transfer).toHaveBeenCalledExactlyOnceWith({ preventScroll: true });
    expect(document.activeElement).toBe(title);
    expect(tucked.inert).toBe(true);
    expect(onSelectPaper).not.toHaveBeenCalled();
  });

  it("reveals the focal summary when the scroll position comes to rest just short of its dock", () => {
    vi.useFakeTimers();
    mockLibraryGeometry({ fan: true });
    render(<HomeLibraryCanvas {...libraryProps} />);
    scrollLibrary(FIRST_DOCK + FAN_STRIDE - 2);
    act(() => vi.advanceTimersByTime(1500));
    const card = host.querySelector<HTMLElement>(".pf-library-slot[data-focal] > .pf-library-card")!;
    expect(card.dataset.paperId).toBe("draft");
    expect(card.querySelector<HTMLElement>("[data-fan-summary]")!.style.opacity || "1").toBe("1");
    expect(card.querySelector<HTMLElement>("[data-fan-colophon]")!.style.opacity || "1").toBe("1");
  });

  it("tracks the ruler during a scroll and reports only the settled focal paper", () => {
    vi.useFakeTimers();
    mockLibraryGeometry({ fan: true, maxScroll: 2400 });
    const papers = Array.from({ length: 8 }, (_, index) => paper(`p-${index}`, `Paper ${index}`, {
      created_at: `2026-01-1${7 - index}`,
    }));
    const onFocalPaperChange = vi.fn();
    const onFocalScrollChange = vi.fn();
    render(<HomeLibraryCanvas {...libraryProps} papers={papers} onFocalPaperChange={onFocalPaperChange}
      onFocalScrollChange={onFocalScrollChange} />);
    const time = (ms: number) => act(() => vi.advanceTimersByTime(ms));
    expect(onFocalPaperChange).toHaveBeenCalledExactlyOnceWith(papers[0]);
    onFocalPaperChange.mockClear();

    for (let step = 1; step <= 5; step += 1) {
      scrollLibrary(FIRST_DOCK + step * FAN_STRIDE);
      time(100);
    }
    expect(focalId()).not.toBe(papers[0]!.id);
    expect(host.querySelector(".pf-fan-ruler [aria-current]")?.getAttribute("aria-label"))
      .toBe(`定位论文：${papers.find(({ id }) => id === focalId())!.title}`);
    expect(onFocalPaperChange).not.toHaveBeenCalled();
    expect(onFocalScrollChange.mock.calls).toEqual([[true]]);
    expect(host.querySelector(".pf-library-list")?.hasAttribute("data-fan-scrolling")).toBe(true);

    time(650);
    expect(focalId()).toBe(papers[5]!.id);
    expect(onFocalPaperChange).toHaveBeenCalledExactlyOnceWith(papers[5]);
    expect(onFocalScrollChange.mock.calls).toEqual([[true], [false]]);
    expect(host.querySelector(".pf-library-list")?.hasAttribute("data-fan-scrolling")).toBe(false);

    expect(pressLibraryKey("ArrowUp").defaultPrevented).toBe(true);
    time(700);
    expect(onFocalPaperChange.mock.calls).toEqual([[papers[5]], [papers[4]]]);
  });

  it("paints native scroll and reversals on the next frame and only promotes the fold zone", () => {
    vi.useFakeTimers();
    mockLibraryGeometry({ fan: true, maxScroll: 2400 });
    const papers = Array.from({ length: 8 }, (_, index) => paper(`p-${index}`, `Paper ${index}`, {
      created_at: `2026-01-1${7 - index}`,
    }));
    render(<HomeLibraryCanvas {...libraryProps} papers={papers} />);
    const frame = () => act(() => vi.advanceTimersToNextFrame());
    const morphing = () => [...host.querySelectorAll<HTMLElement>("[data-fan-morph] > [data-fan-card]")]
      .map(({ dataset }) => dataset.fanCard);

    expect(morphing()).toEqual(["p-0", "p-1"]);
    scrollLibrary(FIRST_DOCK + 2 * FAN_STRIDE + 6);
    frame();
    expect(focalId()).toBe("p-2");
    expect(morphing()).toEqual(["p-1", "p-2", "p-3"]);
    const next = host.querySelector<HTMLElement>('[data-fan-card="p-3"]')!;
    expect(next.style.transform).toContain(`translate3d(0, ${fanPose(0.98, CARD_HEIGHT).y.toFixed(2)}px, 0)`);

    scrollLibrary(FIRST_DOCK + 6);
    frame();
    expect(focalId()).toBe("p-0");
    expect(morphing()).toEqual(["p-0", "p-1"]);
    scrollLibrary(2400);
    frame();
    expect(focalId()).toBe("p-7");
    expect(morphing()).toEqual(["p-6", "p-7"]);
    expect(host.querySelector("[data-fan-hidden][data-fan-morph]")).toBeNull();
  });

  it("renders a single folio with figure fallback, thesis and independently clickable actions", () => {
    const specimen = { ...draft, primary_org: "Example Lab", arxiv_id: "2601.12345", venue: "ICLR 2027", tags: ["LLM", "RecSys", "Infra"],
      title_zh: "MiniMax-M4：扩展 LLM 至 2.74T", one_line_summary: "一句话概括论文的主要贡献。",
      cover_image_url: "/api/papers/draft/assets/figure.png", last_opened_at: "2026-03-01", reading_progress: 0.45 };
    const onSelectPaper = vi.fn();
    const onToggleStar = vi.fn();
    const onCancelPaperJob = vi.fn();
    render(<HomeLibraryCanvas {...libraryProps} papers={[specimen, { ...read, title_zh: read.title }]}
      onSelectPaper={onSelectPaper} onToggleStar={onToggleStar} onCancelPaperJob={onCancelPaperJob} />);
    const card = host.querySelector<HTMLElement>('.pf-library-card[data-paper-id="draft"]')!;
    expect(card.querySelector(".pf-library-org-name")?.textContent).toBe("Example Lab");
    expect(card.querySelector(".pf-library-year")?.textContent).toBe("·2025");
    expect(card.querySelector(".pf-library-venue")?.textContent).toBe("ICLR 2027");
    expect(card.textContent).not.toContain("2601.12345");
    expect(card.querySelector(".pf-library-colophon .pf-library-domain-text")?.textContent).toBe("搜广推 · 系统与基础设施");
    expect(card.querySelector(".pf-library-title-open")?.textContent).toBe(specimen.title_zh);
    expect(card.querySelector('.pf-library-original[lang="en"]')?.textContent).toBe("Draft");
    expect(card.querySelector(".pf-library-telemetry .pf-paper-rating")).not.toBeNull();
    expect(host.querySelectorAll(".pf-library-card .pf-library-original")).toHaveLength(1);
    expect(card.querySelector(".pf-library-summary")?.textContent).toBe(specimen.one_line_summary);
    expect(card.querySelector(".pf-library-reading")).toBeNull();
    expect(card.querySelector(".pf-library-status .pf-library-job")?.textContent).toBe("23%");
    expect(host.querySelector('[data-paper-id="read"] .pf-library-filament[data-complete]')).not.toBeNull();
    const figure = card.querySelector(".pf-specimen-plate.pf-specimen-mat > img")!;
    expect(figure.getAttribute("src")).toBe(specimen.cover_image_url);
    expect(figure.getAttribute("alt")).toBe("");
    act(() => figure.dispatchEvent(new Event("error")));
    expect(card.querySelector(".pf-specimen-year")?.textContent).toBe("2025");
    expect(card.querySelector(".pf-specimen-colophon .pf-library-org-mark")?.textContent).toBe("EL");
    expect(card.querySelector(".pf-specimen-imprint")?.textContent).toContain("Example Lab · 搜广推");
    click(card.querySelector('[aria-label="收藏论文"]')!);
    click(card.querySelector('[aria-label^="取消处理"]')!);
    expect(onToggleStar).toHaveBeenCalledExactlyOnceWith(specimen);
    expect(onCancelPaperJob).toHaveBeenCalledExactlyOnceWith("draft");
    expect(onSelectPaper).not.toHaveBeenCalled();
    click(card.querySelector(".pf-library-open-cue")!);
    click(card.querySelector(".pf-library-title-open")!);
    expect(onSelectPaper.mock.calls).toEqual([["draft"], ["draft"]]);
  });

  it("previews and clears a half-star score without opening the paper", () => {
    const onRatePaper = vi.fn();
    const onSelectPaper = vi.fn();
    render(<HomeLibraryCanvas {...libraryProps} papers={[{ ...read, ai_rating: 3.5, user_rating: 5 }, draft, archived]}
      savingRatings={{ draft: 3 }} onRatePaper={onRatePaper} onSelectPaper={onSelectPaper} />);
    const rated = host.querySelector('[data-paper-id="read"] .pf-library-telemetry')!;
    const unrated = host.querySelector('[data-paper-id="draft"] .pf-library-telemetry')!;
    const score = () => rated.querySelector(".pf-rating-score")?.textContent;
    expect(rated.hasAttribute("data-user-rated")).toBe(true);
    expect(score()).toBe("5.0");
    expect(unrated.querySelector(".pf-rating-score")?.textContent).toBe("—");
    expect(unrated.querySelector(".pf-paper-rating")?.getAttribute("aria-busy")).toBe("true");
    const press = (button: HTMLButtonElement, key: string) => act(() =>
      button.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true })));
    const current = rated.querySelector<HTMLButtonElement>('button[aria-pressed="true"]')!;
    press(current, "ArrowLeft");
    expect(score()).toBe("4.5");
    expect(document.activeElement?.getAttribute("aria-label")).toBe("4.5 分");
    press(document.activeElement as HTMLButtonElement, "Home");
    expect(score()).toBe("0.5");
    press(document.activeElement as HTMLButtonElement, "End");
    expect(score()).toBe("5.0");
    click(current);
    expect(onRatePaper).toHaveBeenCalledExactlyOnceWith(read.id, null);
    expect(onSelectPaper).not.toHaveBeenCalled();
  });

  it("omits separator dots when either the organization or year is missing", () => {
    render(<HomeLibraryCanvas {...libraryProps} papers={[
      { ...read, primary_org: "Example Lab", year: null }, { ...draft, primary_org: null },
    ]} />);
    expect(host.querySelector('[data-paper-id="read"] .pf-library-provenance')?.textContent).toBe("Example Lab");
    expect(host.querySelector('[data-paper-id="draft"] .pf-library-provenance')?.textContent).toBe("2025");
    expect(host.querySelector(".pf-library-year-dot")).toBeNull();
  });

  it("reuses the Omni-Bar on an empty library and ignores text drags on its form", () => {
    const onDropFiles = vi.fn();
    render(<HomeLibraryCanvas {...libraryProps} papers={[]} onDropFiles={onDropFiles} />);
    const welcome = importField().form!;
    expect(welcome).not.toBeNull();
    expect(buttonText("导入论文")).toBeDefined();
    expect(host.querySelectorAll("form")).toHaveLength(1);
    expect(host.querySelector(".pf-library-list")).toBeNull();

    const file = new File(["%PDF"], "paper.pdf", { type: "application/pdf" });
    const drag = (type: string, types: string[]) => {
      const event = new Event(type, { bubbles: true, cancelable: true });
      Object.defineProperty(event, "dataTransfer", { value: { files: [file], types } });
      act(() => welcome.dispatchEvent(event));
      return event;
    };

    expect(drag("dragenter", ["text/plain"]).defaultPrevented).toBe(false);
    expect(host.querySelector('[class$="drop-overlay"][data-active]')).toBeNull();
    drag("drop", ["text/plain"]);
    expect(onDropFiles).not.toHaveBeenCalled();

    expect(drag("dragenter", ["Files"]).defaultPrevented).toBe(true);
    expect(host.querySelector(".pf-library-drop-overlay[data-active]")).not.toBeNull();
    expect(drag("drop", ["Files"]).defaultPrevented).toBe(true);
    expect(onDropFiles).toHaveBeenCalledExactlyOnceWith([file]);
    expect(host.querySelector(".pf-library-drop-overlay[data-active]")).toBeNull();
  });

  it("reports scroll state and handles an explicit scroll-to-top request", () => {
    const onScrollStateChange = vi.fn();
    const props = { ...libraryProps, onScrollStateChange };
    render(<HomeLibraryCanvas {...props} />);
    const canvas = host.querySelector<HTMLElement>(".pf-library-canvas")!;
    for (const [top, state] of [[27, "top"], [28, "scrolled"], [83, "scrolled"], [76, "scrolled"]] as const) {
      canvas.scrollTop = top;
      act(() => canvas.dispatchEvent(new Event("scroll")));
      expect(onScrollStateChange).toHaveBeenLastCalledWith(state);
    }
    expect(onScrollStateChange.mock.calls).toEqual([["top"], ["scrolled"]]);
    render(<HomeLibraryCanvas {...props} scrollToTopRequest={1} />);
    expect(canvas.scrollTop).toBe(0);
    expect(onScrollStateChange).toHaveBeenLastCalledWith("top");
  });
});

const topBarProps: ComponentProps<typeof TopBar> = {
  home: null, paper: null, paperId: "read", recentPapers: [read, draft], primary: false,
  overlayOpen: false, tocOpen: false, tocDocked: false, canToggleToc: false, tocButtonRef: null,
  rightCollapsed: true, rightBadgeDot: false, viewMode: "interleaved", palette: "paper",
  themeMode: "system", fontSize: 16, readingProgress: 0, scrolled: false,
  activeHeadingTitle: "", activeHeadingNum: "", canUseFocus: false, focusActive: false, focusLoading: false,
  focusReady: false, paperActions: null, pdfModeSlotRef: noop,
  onSelectPaper: noop, onOpenLibrary: noop, onToggleToc: noop, onToggleRight: noop, onToggleFocus: noop,
  onViewModeChange: noop, onPaletteChange: noop, onThemeModeChange: noop, onFontSizeChange: noop,
  onResumeJob: noop, onRetranslateHtml: noop, onExport: noop,
};

describe("TopBar", () => {
  it("shows home navigation and keeps only color, appearance, and size in the popover", () => {
    const onHomeTabChange = vi.fn();
    const onOpenLibrary = vi.fn();
    const onFontSizeChange = vi.fn();
    render(<TopBar {...topBarProps} paperId={null} onOpenLibrary={onOpenLibrary} onFontSizeChange={onFontSizeChange}
      home={{ tab: "library", paperCount: 3, expanded: false, onTabChange: onHomeTabChange, onSearch: noop,
        onSettings: noop, onScrollToTop: onOpenLibrary, scope: "all", scopeOptions: LIBRARY_SCOPES, onScopeChange: noop }} />);
    expect(host.querySelector('[role="tab"][aria-selected="true"]')?.textContent).toBe("书库3");
    expect(control("展开右侧边栏")).toBeNull();
    expect(control("切换目录")).toBeNull();
    click(buttonText("发现"));
    expect(onHomeTabChange).toHaveBeenCalledWith("discover");
    click(control("PaperFlow，返回书库顶部"));
    expect(onOpenLibrary).toHaveBeenCalled();
    click(control("外观与主题"));
    expect([...host.querySelectorAll(".pf-appearance-heading")].map((heading) => heading.textContent)).toEqual(["色彩", "外观", "字号16px"]);
    expect(host.querySelector('[aria-label="字体"]')).toBeNull();
    expect(host.textContent).not.toMatch(/古典书卷|现代刊物/);
    click(control("增大字号"));
    expect(onFontSizeChange).toHaveBeenCalledWith(17);
  });

  it("expands the center island with filters and search while keeping the right chrome to appearance and settings", () => {
    const onSearch = vi.fn();
    const home: NonNullable<ComponentProps<typeof TopBar>["home"]> = {
      tab: "library", paperCount: 321, expanded: false, scope: "all", scopeOptions: LIBRARY_SCOPES,
      onTabChange: noop, onSearch, onSettings: noop, onScrollToTop: noop, onScopeChange: noop,
    };
    const rightControls = () => [...host.querySelectorAll(".pf-topbar-right > button")].map((button) => button.getAttribute("aria-label"));
    const extension = () => host.querySelector<HTMLElement>(".pf-home-island-extension");
    render(<TopBar {...topBarProps} home={home} />);
    expect(rightControls()).toEqual(["外观与主题", "打开设置"]);
    expect(extension()?.hasAttribute("inert")).toBe(true);
    render(<TopBar {...topBarProps} home={{ ...home, expanded: true }} scrolled />);
    expect(rightControls()).toEqual(["外观与主题", "打开设置"]);
    expect(extension()?.hasAttribute("inert")).toBe(false);
    expect(host.querySelector('[role="tab"][aria-selected="true"]')?.textContent).toBe("书库321");
    expect(control("书库范围：全部")).not.toBeNull();
    expect(host.querySelector('.pf-home-island :is(.pf-home-island-import, button[aria-label="导入论文"])')).toBeNull();
    click(control("搜索或全局提问"));
    render(<TopBar {...topBarProps} home={{ ...home, tab: "discover", expanded: true, channel: "all",
      remoteSearchActive: false, onChannelChange: noop }} />);
    expect(rightControls()).toEqual(["外观与主题", "打开设置"]);
    expect(control("发现频道：综合热榜")).not.toBeNull();
    expect(control("导入论文")).toBeNull();
    click(control("筛选榜单或全网检索"));
    expect(onSearch).toHaveBeenCalledTimes(2);
  });

  it("keeps the reader switcher mutually exclusive with appearance and closes it by Escape, outside click, and modal open", () => {
    const onSelectPaper = vi.fn();
    const onToggleRight = vi.fn();
    const detail: PaperDetail = {
      ...read, toc: [], origin_pdf_path: null, mono_pdf_path: null, dual_pdf_path: null,
      tex_source_path: null, scoped_css_url: null, quality_report: null, brief: null, overview: null,
      blog_md: null, bibtex: null,
    };
    function ReaderHeader({ overlayOpen }: { overlayOpen: boolean }) {
      return <TopBar {...topBarProps} paper={detail} canToggleToc
        overlayOpen={overlayOpen} onSelectPaper={onSelectPaper} onToggleRight={onToggleRight} activeHeadingTitle="方法" activeHeadingNum="2"
        scrolled readingProgress={0.46} />;
    }
    render(<ReaderHeader overlayOpen={false} />);
    const switcher = control("最近论文");
    const appearance = control("外观与主题");
    expect(control("返回书库")).not.toBeNull();
    expect(host.querySelector('[role="tab"][aria-selected="true"]')?.textContent).toBe("精读");
    expect(host.querySelector(".pf-chapter")?.textContent).toBe("2方法46%");
    expect(control("切换目录").getAttribute("aria-expanded")).toBe("false");

    click(switcher);
    expect(host.querySelector('#recent-papers [aria-current="page"]')?.textContent).toBe("已读的论文");
    click(appearance);
    expect(switcher.getAttribute("aria-expanded")).toBe("false");
    expect(appearance.getAttribute("aria-expanded")).toBe("true");

    const expandRail = control("展开右侧边栏");
    act(() => expandRail.dispatchEvent(new MouseEvent("pointerdown", { bubbles: true, cancelable: true })));
    act(() => expandRail.focus());
    click(expandRail);
    expect(appearance.getAttribute("aria-expanded")).toBe("false");
    expect(onToggleRight).toHaveBeenCalledOnce();

    click(switcher);
    act(() => window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", cancelable: true })));
    expect(switcher.getAttribute("aria-expanded")).toBe("false");
    expect(document.activeElement).toBe(switcher);

    click(switcher);
    act(() => document.body.dispatchEvent(new Event("pointerdown", { bubbles: true })));
    expect(switcher.getAttribute("aria-expanded")).toBe("false");

    click(switcher);
    render(<ReaderHeader overlayOpen />);
    expect(switcher.getAttribute("aria-expanded")).toBe("false");

    render(<ReaderHeader overlayOpen={false} />);
    click(switcher);
    click(buttonText("正在准备的论文"));
    expect(onSelectPaper).toHaveBeenCalledWith("draft");
  });
});
