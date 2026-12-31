// @vitest-environment jsdom
import { domAnimation, LazyMotion } from "motion/react";
import { act, type ComponentProps } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, assert, beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../lib/api";
import { displayDiscoverTitle } from "../lib/labels";
import { CARD_SHEEN_MEDIA, FAN_MEDIA, FOCAL_GAP, STICKY_TOP } from "../lib/libraryFan";
import { bundle, data, edition, prefix } from "../testFixtures/communityEdition";
import type { DiscoverFeedResponse, DiscoverPaperItem, PaperSummary } from "../types/api";
import type { CommunityCatalogItem, CommunityCatalogResponse, CommunityImportResult } from "../types/community";
import { DiscoverCanvas, DiscoverOrgMark } from "./DiscoverCanvas";

it.each([
  ["Discovery of radio emission from the exoplanet $β$ Pictoris b", "Discovery of radio emission from the exoplanet β Pictoris b"],
  ["$$ β $$ 与 $x + y$ 观测", "β 与 x + y 观测"],
  ["From $100 to $200 with $β$ simulations", "From $100 to $200 with β simulations"],
  ["Prices from $100–$200", "Prices from $100–$200"],
  ["Literal \\$m\\$ and an unpaired $", "Literal \\$m\\$ and an unpaired $"],
])("formats a display title (case %#)", (title, expected) => {
  expect(displayDiscoverTitle(title)).toBe(expected);
});

describe("DiscoverOrgMark", () => {
  const iconUrl = "https://assets.alphaxiv.org/avatar.png";
  let host: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
    host = document.createElement("div");
    root = createRoot(host);
  });

  afterEach(() => {
    act(() => root.unmount());
    vi.unstubAllGlobals();
  });

  const render = (url = iconUrl) => act(() => root.render(<DiscoverOrgMark org="Example Lab" iconUrl={url} />));
  const mark = () => host.querySelector(".pf-discover-org-mark")!;

  it("shows the monogram until the current image loads with positive dimensions", () => {
    render();
    expect(mark().textContent).toBe("EL");
    expect(mark().classList.contains("has-img")).toBe(false);

    const img = mark().querySelector("img")!;
    Object.defineProperties(img, { naturalWidth: { value: 48 }, naturalHeight: { value: 48 } });
    act(() => img.dispatchEvent(new Event("load")));
    expect(mark().classList.contains("has-img")).toBe(true);
    expect(mark().textContent).toBe("");
    expect(mark().querySelector("img")).toBe(img);

    render(`${iconUrl}?v=2`);
    expect(mark().textContent).toBe("EL");
    expect(mark().classList.contains("has-img")).toBe(false);
  });

  it.each(["error", "load"])("keeps the monogram after a %s event with no image dimensions", (event) => {
    render();
    const img = mark().querySelector("img")!;
    act(() => img.dispatchEvent(new Event(event)));
    expect(mark().textContent).toBe("EL");
    expect(mark().classList.contains("has-img")).toBe(false);
    expect(mark().querySelector("img")).toBeNull();
  });

  it.each([["University of California, Berkeley", "UC"], ["The Lab", "TL"]])(
    "uses the correct organization initials for %s", (org, expected) => {
      act(() => root.render(<DiscoverOrgMark org={org} iconUrl={null} />));
      expect(mark().textContent).toBe(expected);
    },
  );
});

describe("DiscoverCanvas", () => {
  const paper: DiscoverPaperItem = {
    canonical_key: "arxiv:2601.12345", item_kind: "paper", arxiv_id: "2601.12345",
    title: "Discovery of radio emission from the exoplanet $β$ Pictoris b",
    title_zh: "$$β$$ 绘架座 b 的射电辐射", tldr_zh: "测得该行星的射电辐射。", abstract: "",
    abstract_zh: null, authors: [], primary_org: "Example Lab", org_icon_url: null,
    published_at: null, year: 2026, venue_label: "ICLR 2026", venue_tier: null, topics: ["astronomy"],
    github_url: null, github_stars: null, pdf_url: null, paper_url: "https://arxiv.org/abs/2601.12345",
    sources: [{ source: "alphaxiv", label: "alphaXiv 1.8k", url: null, score: 1800, comments: null }],
    hot_score: 1, relevance_score: 85, relevance_reason: "与你的天文观测方向相关。",
    enriched: true, local_paper_id: null, local_state: "none", local_progress: null,
  };
  const article: DiscoverPaperItem = {
    ...paper, canonical_key: "article:example-lab", item_kind: "article", arxiv_id: null,
    title: "An external article", title_zh: null, paper_url: "https://example.org/article", hot_score: 0,
  };
  const feedResponse = (items: DiscoverPaperItem[], meta?: Partial<DiscoverFeedResponse>): DiscoverFeedResponse => ({
    channel: "all", items, available_venues: [], available_tiers: [],
    fetched_at: null, stale: false, refreshing: false, source_warnings: [],
    interests: [], profile_hash: "test", llm_available: false, ...meta,
  });
  const onSelectPreview = vi.fn();
  const onImportItem = vi.fn();
  const onOpenPaper = vi.fn();
  const onScrollStateChange = vi.fn();
  const onCommunityImported = vi.fn().mockResolvedValue(undefined);
  const onOpenCommunitySettings = vi.fn();
  let host: HTMLDivElement;
  let root: Root;
  type Props = ComponentProps<typeof DiscoverCanvas>;
  const props: Props = {
    channel: "all", communitySubsource: "all", windowRange: "7d", venue: "ICLR", venueYear: 2026, tier: "all",
    venues: [], activeInterest: null, interests: [], profileHash: "test", llmAvailable: false,
    enrichmentByKey: {}, selectedPreviewKey: null, papers: [], processingByPaper: {},
    communitySourceUrl: data, onCommunityImported, onOpenCommunitySettings,
    searchInputRef: { current: null }, onSearchVisibilityChange: vi.fn(),
    justCompletedPaperIds: new Set(), importingKeys: new Set(), importedKeyToPaperId: {}, deletedPaperIds: new Set(),
    savingInterests: false, onChannelChange: vi.fn(), onActiveInterestChange: vi.fn(),
    onAddInterest: vi.fn(), onRemoveInterest: vi.fn(), onCommunitySubsourceChange: vi.fn(),
    onWindowChange: vi.fn(), onVenueChange: vi.fn(), onVenueYearChange: vi.fn(), onTierChange: vi.fn(),
    onFeedMeta: vi.fn(), onEnrichmentsMerged: vi.fn(), onSelectPreview, onImportItem, onOpenPaper, onScrollStateChange,
  };
  const render = (patch?: Partial<Props>) => act(async () => root.render(
    <LazyMotion features={domAnimation}><DiscoverCanvas {...props} {...patch} /></LazyMotion>,
  ));
  const canvas = () => host.querySelector<HTMLElement>(".pf-discover-canvas")!;
  const list = () => host.querySelector<HTMLOListElement>(".pf-discover-list")!;
  const focalId = () => list().querySelector<HTMLElement>("[data-focal] > [data-fan-card]")?.dataset.fanCard;
  const emitScroll = (top: number) => {
    canvas().scrollTop = top;
    canvas().dispatchEvent(new Event("scroll"));
  };
  const scroll = (top: number) => act(() => emitScroll(top));
  const time = (ms: number) => act(() => vi.advanceTimersByTime(ms));
  const folio = (index: number) => list().querySelectorAll<HTMLElement>(".pf-discover-row")[index]!;
  const pointAt = (card: HTMLElement, x: number, y: number, type = "pointermove") => act(() => {
    const event = new MouseEvent(type, { bubbles: true, clientX: x, clientY: y });
    Object.defineProperty(event, "pointerType", { value: "mouse" });
    card.dispatchEvent(event);
  });
  const button = (label: string, scope: ParentNode = host) => [...scope.querySelectorAll<HTMLButtonElement>("button:not([inert])")]
    .find((candidate) => candidate.textContent?.trim() === label)!;
  const search = () => host.querySelector<HTMLInputElement>(".pf-discover-search-input")!;
  const changeSearch = (value: string) => act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(search(), value);
    search().dispatchEvent(new Event("input", { bubbles: true }));
  });
  const communityEdition: CommunityCatalogItem = { ...edition, published_prefix: prefix, icon_kind: "org",
    primary_org: "Example Lab", year: 2026, tags: ["reasoning_rl", "Transformer"],
    ai_rating: 4.5, one_line_summary: "用局部开窗改进长上下文注意力。", venue: "ICLR 2026", doi: "10.1234/attention" };
  const anotherEdition: CommunityCatalogItem = { ...communityEdition,
    canonical_key: "arxiv:2601.54321", arxiv_id: "2601.54321", slug: "arxiv_2601.54321",
    published_prefix: `arxiv_2601.54321/${edition.revision}`, icon_kind: "emblem", title: "Multimodal benchmarks",
    title_zh: "多模态评测", primary_org: "Another Lab", authors: ["Bob Reviewer"], contributor: null,
    tags: ["multimodal"], ai_rating: null, one_line_summary: "多模态任务评估。", venue: null, doi: null };
  const catalogResponse = (items = [communityEdition, anotherEdition]): CommunityCatalogResponse => ({
    configured: true, reachable: true, items, error: null,
  });
  const localEdition = (item: CommunityCatalogItem, id: string, version: string | null): PaperSummary => ({
    ...bundle.paper, id, input_raw: item.canonical_key, input_kind: "arxiv_id", canonical_key: item.canonical_key,
    arxiv_id: item.arxiv_id ?? null, arxiv_version: version, source_url: null, stage_label: "", starred: false,
    reading_status: "unread", reading_progress: 0, last_scroll_anchor: null, collection_ids: [],
    has_mono_pdf: false, has_tex_source: false, error_message: null,
  });

  beforeEach(() => {
    vi.clearAllMocks();
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
    host = document.body.appendChild(document.createElement("div"));
    root = createRoot(host);
  });

  afterEach(() => {
    act(() => root.unmount());
    host.remove();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it("switches to a cached community catalog, filters it live, and can still search arXiv / OpenAlex", async () => {
    mockFanGeometry();
    const getFeed = vi.spyOn(api, "getDiscoverFeed").mockResolvedValue(feedResponse([paper]));
    const getCatalog = vi.spyOn(api, "getCommunityCatalog").mockResolvedValue(catalogResponse());
    const remote = vi.spyOn(api, "searchDiscover").mockResolvedValue(feedResponse([paper]));
    const onChannelChange = vi.fn();
    await render({ onChannelChange });
    await act(async () => button("社区精读", host.querySelector(".pf-discover-channel-list")!).click());
    expect(onChannelChange).toHaveBeenCalledWith("community");
    getFeed.mockClear();
    await render({ channel: "community", activeInterest: "astronomy" });
    expect(getCatalog).toHaveBeenCalledExactlyOnceWith(false);
    expect(getFeed).not.toHaveBeenCalled();
    expect(host.querySelector('[aria-label^="榜单排序"], [aria-label^="时间窗"], .pf-discover-interests')).toBeNull();
    expect(list().hasAttribute("data-fan")).toBe(true);
    expect(list().children).toHaveLength(2);
    expect(folio(0).textContent).toContain(communityEdition.title);
    expect(folio(0).textContent).toContain(communityEdition.one_line_summary);
    const provenance = folio(0).querySelector("[data-fan-provenance]")!;
    expect([...provenance.children].map((node) => node.textContent)).toEqual(["Example Lab", "·", "2026", "·", "v2"]);
    expect(provenance.querySelector(".pf-discover-version-pill")?.textContent).toBe("v2");
    const colophon = folio(0).querySelector("[data-fan-colophon]")!;
    expect([...colophon.children].map((node) => node.className)).toEqual([
      "pf-discover-community-meta", "pf-discover-topics",
    ]);
    const rating = colophon.querySelector('[role="img"][aria-label="AI 推荐 4.5 / 5"]')!;
    expect(rating.querySelectorAll(".pf-rating-star")).toHaveLength(5);
    expect(rating.querySelectorAll(".pf-rating-empty, .pf-rating-fill")).toHaveLength(10);
    expect([...rating.querySelectorAll(".pf-rating-mask")].map((mask) => mask.getAttribute("width")))
      .toEqual(["24", "24", "24", "24", "12"]);
    expect(rating.querySelector(".pf-rating-score")?.textContent).toBe("4.5");
    expect(rating.querySelector("button, [tabindex]")).toBeNull();
    const divider = rating.nextElementSibling;
    expect(divider?.className).toBe("pf-discover-attribution-divider");
    expect(divider?.nextElementSibling?.textContent).toBe("由 @alice 共享");
    expect(colophon.querySelectorAll(".pf-discover-topic-tag")).toHaveLength(2);
    expect(colophon.querySelector(".pf-discover-topics")?.textContent).not.toContain("#");
    expect(folio(0).querySelector("img")?.src).toBe(`${data}/${prefix}/assets/icon.webp`);
    expect(folio(0).querySelector(".pf-community-attribution")?.textContent).toBe("由 @alice 共享");
    expect(folio(1).querySelector(".pf-community-attribution, img")).toBeNull();
    expect(folio(1).querySelector(".pf-discover-org-mark")?.textContent).toBe("AL");

    for (const value of ["arxiv:2601.12345", "alice", "Alice Example", "Example Lab", "Transformer", "transient attention", "瞬态注意力",
      "局部开窗", "ICLR 2026", "10.1234/attention"]) {
      await changeSearch(value);
      expect(list().children).toHaveLength(1);
      expect(folio(0).dataset.fanCard).toBe(communityEdition.slug);
    }
    await act(async () => button("全部主题").click());
    const multimodal = [...document.querySelectorAll<HTMLElement>("[role=option]")]
      .find((option) => option.textContent?.trim() === "多模态")!;
    await act(async () => multimodal.click());
    expect(host.textContent).toContain("没有匹配的社区精读");
    await changeSearch("");
    expect(list().children).toHaveLength(1);
    expect(folio(0).dataset.fanCard).toBe(anotherEdition.slug);
    expect(host.textContent).toContain("共 1 篇");

    await changeSearch("sparse attention");
    await act(async () => search().dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true })));
    expect(remote).toHaveBeenCalledWith("sparse attention", expect.any(Object));
    await act(async () => button("返回社区精读").click());
    expect(folio(0).dataset.fanCard).toBe(anotherEdition.slug);
    expect(getCatalog).toHaveBeenCalledTimes(1);
    expect(getFeed).not.toHaveBeenCalled();
    await act(async () => host.querySelector<HTMLButtonElement>('[aria-label="刷新社区精读"]')!.click());
    expect(getCatalog).toHaveBeenLastCalledWith(true);
  });

  it("can filter by arXiv ID when the catalog uses a DOI as the canonical key", async () => {
    const doiEdition = { ...communityEdition, canonical_key: "doi:10.1234/attention",
      slug: "doi_0000000000000001", published_prefix: null };
    vi.spyOn(api, "getCommunityCatalog").mockResolvedValue(catalogResponse([doiEdition, anotherEdition]));
    await render({ channel: "community" });
    await changeSearch("2601.12345");
    expect(list().children).toHaveLength(1);
    expect(folio(0).dataset.fanCard).toBe(doiEdition.slug);
  });

  it("imports, upgrades strictly newer arXiv editions and opens local papers", async () => {
    vi.spyOn(api, "getCommunityCatalog").mockResolvedValue(catalogResponse());
    const getFeed = vi.spyOn(api, "getDiscoverFeed");
    let finishImport!: (result: CommunityImportResult) => void;
    const imported = { status: "imported", paper_id: "local-new" } as const;
    const upgraded = { status: "upgraded", paper_id: "local-older" } as const;
    const importEdition = vi.spyOn(api, "importCommunity")
      .mockImplementationOnce(() => new Promise((resolve) => { finishImport = resolve; }))
      .mockRejectedValueOnce(new Error("网络暂不可用"))
      .mockResolvedValueOnce(upgraded);
    const older = localEdition(anotherEdition, upgraded.paper_id, "v1");
    const ready = localEdition(communityEdition, imported.paper_id, "v10");
    await render({ channel: "community", papers: [older] });
    await act(async () => button("1 秒导入", folio(0)).click());
    expect(button("导入中", folio(0)).disabled).toBe(true);
    expect(importEdition).toHaveBeenCalledExactlyOnceWith(communityEdition.slug);
    await act(async () => finishImport(imported));
    expect(onCommunityImported).toHaveBeenLastCalledWith(imported, false);
    expect(onOpenPaper).not.toHaveBeenCalled();
    expect(button("打开", folio(0))).toBeDefined();

    await render({ channel: "community", papers: [older, ready] });
    await act(async () => button("打开", folio(0)).click());
    expect(onOpenPaper).toHaveBeenCalledExactlyOnceWith(ready.id);
    await act(async () => button("升级至 v2", folio(1)).click());
    expect(host.querySelector('[role="alert"]')?.textContent).toContain("网络暂不可用");
    await act(async () => button("升级至 v2", folio(1)).click());
    expect(importEdition).toHaveBeenLastCalledWith(anotherEdition.slug, true);
    expect(onCommunityImported).toHaveBeenLastCalledWith(upgraded, false);
    await render({ channel: "community", papers: [{ ...older, arxiv_version: "v2" }, ready] });
    expect(button("打开", folio(1))).toBeDefined();
    expect(getFeed).not.toHaveBeenCalled();
  });

  it("opens community settings when unconfigured and reloads when the source changes", async () => {
    const getCatalog = vi.spyOn(api, "getCommunityCatalog")
      .mockResolvedValueOnce({ configured: false, reachable: false, items: [], error: null })
      .mockResolvedValueOnce(catalogResponse());
    await render({ channel: "community", communitySourceUrl: "" });
    expect(host.textContent).toContain("尚未连接社区精读库");
    await act(async () => button("前往设置").click());
    expect(onOpenCommunitySettings).toHaveBeenCalledOnce();
    await render({ channel: "community" });
    expect(getCatalog).toHaveBeenCalledTimes(2);
    expect(list().children).toHaveLength(2);
  });

  it("shows a loading state, error details, settings action, and retries an unreachable community catalog", async () => {
    let failCatalog!: (error: Error) => void;
    const getCatalog = vi.spyOn(api, "getCommunityCatalog")
      .mockImplementationOnce(() => new Promise((_, reject) => { failCatalog = reject; }))
      .mockResolvedValueOnce(catalogResponse([communityEdition]));
    await render({ channel: "community" });
    expect(host.querySelector('[aria-label="正在读取社区书库"]')).not.toBeNull();
    await act(async () => failCatalog(new Error("社区源 DNS 解析失败")));
    expect(host.textContent).toContain("暂时无法连接社区书库");
    expect(host.querySelector('.pf-discover-empty-desc[role="alert"]')?.textContent).toBe("社区源 DNS 解析失败");
    await act(async () => button("前往设置").click());
    expect(onOpenCommunitySettings).toHaveBeenCalledOnce();
    await act(async () => button("重试").click());
    expect(getCatalog).toHaveBeenLastCalledWith(true);
    expect(list().children).toHaveLength(1);
  });

  it("keeps the folio preview and the rail action independently accessible", async () => {
    vi.spyOn(api, "getDiscoverFeed").mockResolvedValue(feedResponse([paper, article]));
    await render();
    const [folio, articleFolio] = host.querySelectorAll(".pf-discover-row");
    assert(folio && articleFolio);
    const rail = folio.querySelector(".pf-discover-rail")!;
    expect(rail.querySelector(".pf-discover-org-name")?.textContent).toBe("Example Lab");
    expect(rail.querySelector(".pf-discover-date")?.textContent).toBe("2026");
    expect(rail.querySelector(".pf-discover-venue")?.textContent).toBe("ICLR 2026");
    expect(rail.querySelector(".pf-discover-relevance")?.textContent).toBe("贴合");
    expect(folio.querySelector(".pf-discover-title-zh")?.textContent).toBe("β 绘架座 b 的射电辐射");
    expect(folio.querySelector(".pf-discover-title-en")?.textContent).toContain("exoplanet β Pictoris b");
    expect(folio.querySelector(".pf-discover-colophon")?.textContent).toContain("alphaXiv 1.8k");
    expect(articleFolio.querySelector("a")?.href).toBe(article.paper_url);
    expect(articleFolio.querySelector(".pf-discover-article-label")?.textContent).toBe("外部文章");

    const preview = folio.querySelector('[role="button"]')!;
    const action = folio.querySelector<HTMLButtonElement>(".pf-discover-action-col button")!;
    expect(preview.contains(action)).toBe(false);
    await act(() => preview.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true })));
    expect(onSelectPreview).toHaveBeenCalledWith(paper, "test");
    await render({ selectedPreviewKey: paper.canonical_key });
    expect(folio.classList.contains("is-selected")).toBe(true);
    expect(preview.getAttribute("aria-pressed")).toBe("true");
    await act(() => action.click());
    expect(onImportItem).toHaveBeenCalledWith(paper);
    expect(onSelectPreview).toHaveBeenCalledTimes(1);

    await render({ importedKeyToPaperId: { [paper.canonical_key]: "local" }, processingByPaper: { local: 42 } });
    expect(action.getAttribute("aria-label")).toBe("准备中 42%");
    await act(() => action.click());
    expect(onOpenPaper).toHaveBeenCalledWith("local");

    scroll(40);
    expect(onScrollStateChange).toHaveBeenLastCalledWith("scrolled");
  });

  it("groups source metrics separately from up to three unprefixed topics", async () => {
    const withSignals: DiscoverPaperItem = {
      ...paper, github_url: "https://github.com/example/paper", github_stars: 86,
      topics: ["#agentic-frameworks", "agents", "cs.CV", "extra"],
      sources: [
        ...paper.sources,
        { source: "hf", label: "HF 258", url: null, score: 258, comments: null },
        { source: "hn", label: "HN 34", url: null, score: 34, comments: 3 },
        { source: "media", label: "Research Lab 2026", url: null, score: 1, comments: null },
      ],
    };
    const fromGitHub: DiscoverPaperItem = {
      ...withSignals, canonical_key: "arxiv:2601.12346", hot_score: 0,
      sources: [{ source: "github", label: "GitHub ★ 86", url: withSignals.github_url, score: 86, comments: null }],
    };
    vi.spyOn(api, "getDiscoverFeed").mockResolvedValue(feedResponse([withSignals, fromGitHub]));
    await render();
    const colophon = folio(0).querySelector("[data-fan-colophon]")!;
    expect([...colophon.children].map((node) => node.className)).toEqual(["pf-discover-signals", "pf-discover-topics"]);
    const signals = [...colophon.querySelectorAll(".pf-discover-signal")];
    expect(signals.map((signal) => signal.textContent)).toEqual([
      "alphaXiv 1.8k", "HF 258", "HN 34", "Research Lab 2026", "GitHub ★ 86",
    ]);
    expect(signals.map((signal) => signal.querySelector(".pf-discover-signal-label")?.textContent))
      .toEqual(["alphaXiv", "HF", "HN", undefined, "GitHub"]);
    expect(signals.map((signal) => signal.querySelector(".pf-discover-signal-value")?.textContent))
      .toEqual(["1.8k", "258", "34", undefined, "86"]);
    expect(signals[2]?.getAttribute("title")).toBe("3 条评论");
    expect(signals[4]?.querySelector(".pf-discover-signal-star")?.textContent).toBe("★");
    expect(folio(1).querySelector(".pf-discover-signals")?.textContent).toBe("GitHub ★ 86");
    expect([...colophon.querySelectorAll(".pf-discover-topic-tag")].map((tag) => tag.textContent))
      .toEqual(["agentic-frameworks", "agents", "cs.CV"]);
  });

  it("puts search above the channel ribbon and preserves conference and timeframe filters", async () => {
    const onWindowChange = vi.fn();
    const onVenueChange = vi.fn();
    vi.spyOn(api, "getDiscoverFeed").mockResolvedValue(feedResponse([paper]));
    await render({ onWindowChange });
    const header = host.querySelector(".pf-discover-header")!;
    expect([...header.children].map((row) => row.className)).toEqual([
      "pf-discover-search", "pf-discover-toolbar", "pf-discover-interests",
    ]);
    expect(header.querySelector("h1, h2")).toBeNull();
    expect(header.querySelector(".pf-discover-search kbd")?.textContent).toBe("回车全网搜");
    expect(header.querySelector('[aria-label="榜单排序：综合热度"]')).not.toBeNull();
    const choose = async (label: string, option: string) => {
      await act(() => host.querySelector<HTMLButtonElement>(`[aria-label="${label}"]`)!.click());
      const item = [...document.querySelectorAll<HTMLElement>('[role="listbox"]:not([inert]) [role="option"]')]
        .find((entry) => entry.textContent === option);
      assert(item);
      await act(() => item.click());
    };
    await choose("时间窗：本周", "本月");
    expect(onWindowChange).toHaveBeenCalledWith("30d");

    await render({ channel: "venue", onVenueChange, venues: [
      { venue: "ICLR", years: [2026], default_year: 2026 },
      { venue: "NeurIPS", years: [2026], default_year: 2026 },
    ] });
    expect(header.querySelector('[aria-label^="时间窗"]')).toBeNull();
    expect(header.querySelector('[aria-label^="收录级别"]')).toBeNull();
    await choose("会议选择：ICLR", "NeurIPS");
    expect(onVenueChange).toHaveBeenCalledWith("NeurIPS");
  });

  const LIST_TOP = 230;
  const CARD_HEIGHT = 180;
  const STRIDE = CARD_HEIGHT + 62;
  const firstDock = LIST_TOP - STICKY_TOP;

  function mockScrollTo() {
    const scrollTo = vi.fn((options?: ScrollToOptions | number, y?: number) => emitScroll(
      (typeof options === "number" ? y : options?.top) ?? 0,
    ));
    canvas().scrollTo = scrollTo;
    return scrollTo;
  }

  function mockFanGeometry(viewportHeight = 600, cardHeights: Record<string, number> = {}) {
    const media = Object.assign(new EventTarget(), { matches: true, media: FAN_MEDIA });
    const sheenMedia = Object.assign(new EventTarget(), { matches: true, media: CARD_SHEEN_MEDIA });
    vi.stubGlobal("matchMedia", (query: string) => query === FAN_MEDIA ? media :
      query === CARD_SHEEN_MEDIA ? sheenMedia : Object.assign(new EventTarget(), { matches: false, media: query }));
    vi.spyOn(Element.prototype, "clientHeight", "get").mockReturnValue(viewportHeight);
    vi.spyOn(Element.prototype, "scrollHeight", "get").mockReturnValue(4500);
    vi.spyOn(HTMLElement.prototype, "offsetHeight", "get").mockImplementation(function (this: HTMLElement) {
      if (this.matches(".pf-discover-list")) return (this.children.length - 1) * STRIDE + CARD_HEIGHT;
      return cardHeights[this.dataset.fanCard ?? ""] ?? CARD_HEIGHT;
    });
    vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
      const y = this.matches(".pf-discover-list") ? LIST_TOP - (this.closest(".pf-discover-canvas")?.scrollTop ?? 0) : 0;
      return new DOMRect(0, y, 860, viewportHeight);
    });
    const computedStyle = window.getComputedStyle;
    vi.stubGlobal("getComputedStyle", (element: Element) => {
      const style = computedStyle(element);
      if (element.matches(".pf-discover-list[data-fan] > .pf-discover-slot:not(:last-child)")) style.marginBlockEnd = "62px";
      return style;
    });
    return { media, sheenMedia };
  }

  it.each([
    ["empty", "hf", "当前频道暂无内容"],
    ["error", "alphaxiv", "暂时无法加载该榜单"],
  ] as const)("detaches the fan while an uncached slice loads and settles %s", async (outcome, channel, message) => {
    vi.useFakeTimers();
    const { media, sheenMedia } = mockFanGeometry();
    const added = vi.spyOn(EventTarget.prototype, "addEventListener");
    const removed = vi.spyOn(EventTarget.prototype, "removeEventListener");
    class TestResizeObserver {
      observe = vi.fn<(target: Element) => void>();
      disconnect = vi.fn();
      constructor() { observers.push(this); }
    }
    const observers: TestResizeObserver[] = [];
    vi.stubGlobal("ResizeObserver", TestResizeObserver);
    let settle: () => void;
    const pending = new Promise<DiscoverFeedResponse>((resolve, reject) => {
      settle = () => outcome === "empty" ? resolve(feedResponse([])) : reject(new Error("Feed unavailable"));
    });
    vi.spyOn(api, "getDiscoverFeed").mockImplementation(({ channel }) =>
      channel === "all" ? Promise.resolve(feedResponse([paper, article])) : pending);

    await render();
    const exitingList = list();
    const scrollCanvas = canvas();
    const viewportHeight = "--pf-fan-viewport-height";
    const watchingList = () => observers.filter((observer) =>
      observer.observe.mock.calls.some(([node]) => node === exitingList) && !observer.disconnect.mock.calls.length);
    const liveFanListeners = () => added.mock.calls.filter(([event, callback, options], index) => {
      const target = added.mock.contexts[index];
      const isCanvasListener = target === scrollCanvas &&
        (event === "pointerleave" || (typeof options === "object" && options.passive));
      const isFanListener = isCanvasListener || (target === exitingList && ["focusin", "pointerover", "pointermove", "pointerleave"].includes(event)) ||
        ((target === media || target === sheenMedia) && event === "change");
      return isFanListener && !removed.mock.calls.some(([name, listener], removedIndex) =>
        removed.mock.contexts[removedIndex] === target && name === event && listener === callback);
    });
    expect(exitingList.hasAttribute("data-fan")).toBe(true);
    expect(scrollCanvas.style.getPropertyValue(viewportHeight)).toBe("600px");
    expect(watchingList()).toHaveLength(1);
    expect(liveFanListeners()).toHaveLength(10);

    await render({ channel });
    expect(exitingList.isConnected).toBe(true);
    expect(exitingList.closest("[data-exiting][inert]")).not.toBeNull();
    expect(exitingList.hasAttribute("data-fan")).toBe(false);
    expect(scrollCanvas.style.getPropertyValue(viewportHeight)).toBe("");
    expect(watchingList()).toHaveLength(0);
    expect(liveFanListeners()).toHaveLength(0);

    await act(async () => settle());
    expect(host.textContent).toContain(message);
    expect(exitingList.isConnected).toBe(false);
    expect(scrollCanvas.style.getPropertyValue(viewportHeight)).toBe("");
    expect(watchingList()).toHaveLength(0);
    expect(liveFanListeners()).toHaveLength(0);

    await render({ channel: "all" });
    expect(list()).not.toBe(exitingList);
    expect(list().hasAttribute("data-fan")).toBe(true);
    expect(scrollCanvas.style.getPropertyValue(viewportHeight)).toBe("600px");
  });

  it("activates the fan, returns from a tucked spine, and clears physics for flat media", async () => {
    vi.useFakeTimers();
    const { media } = mockFanGeometry();
    vi.spyOn(api, "getDiscoverFeed").mockResolvedValue(feedResponse([paper, article]));
    await render();
    expect(list().hasAttribute("data-fan")).toBe(true);
    expect(folio(1).style.transform).toContain("rotateX");
    const first = folio(0);
    const spine = first.querySelector<HTMLButtonElement>(".pf-discover-tucked-title")!;
    const preview = first.querySelector<HTMLElement>(".pf-discover-row-main")!;
    const actions = first.querySelector<HTMLElement>(".pf-discover-action-col")!;
    expect(spine.inert).toBe(true);

    scroll(firstDock + STRIDE);
    time(1500);
    expect(focalId()).toBe(article.canonical_key);
    expect(first.parentElement?.hasAttribute("data-tucked")).toBe(true);
    expect(spine.inert).toBe(false);
    expect(spine.hasAttribute("aria-hidden")).toBe(false);
    expect([preview.inert, actions.inert]).toEqual([true, true]);
    const scrollTo = mockScrollTo();
    act(() => { spine.focus(); spine.click(); });
    expect(scrollTo).toHaveBeenCalledExactlyOnceWith({ top: 0, behavior: "smooth" });
    time(1500);
    expect(focalId()).toBe(paper.canonical_key);
    expect(document.activeElement).toBe(preview);
    expect(actions.inert).toBe(false);
    expect(onSelectPreview).not.toHaveBeenCalled();
    act(() => preview.click());
    expect(onSelectPreview).toHaveBeenCalledExactlyOnceWith(paper, "test");

    scroll(firstDock + STRIDE);
    time(1500);
    act(() => { media.matches = false; media.dispatchEvent(new Event("change")); });
    expect(list().hasAttribute("data-fan")).toBe(false);
    expect(first.style.transform).toBe("");
    for (const node of first.querySelectorAll<HTMLElement>("[data-fan-byline], [data-fan-org], [data-fan-provenance], [data-fan-spine], [data-fan-body], [data-fan-actions], [data-fan-summary], [data-fan-colophon]")) {
      expect(node.style.transform).toBe("");
      expect(node.style.opacity).toBe("");
    }
    expect(first.parentElement?.hasAttribute("data-tucked")).toBe(false);
    expect([spine.inert, preview.inert, actions.inert]).toEqual([true, false, false]);
  });

  it("places the next card below the actual focal card height at the same scroll stride", async () => {
    vi.useFakeTimers();
    const shortHeight = 162;
    const longHeight = 223;
    mockFanGeometry(600, { [paper.canonical_key]: shortHeight, [article.canonical_key]: longHeight });
    vi.spyOn(api, "getDiscoverFeed").mockResolvedValue(feedResponse([
      paper, article, { ...paper, canonical_key: "third", hot_score: -1 },
    ]));
    await render();
    const nextCardOffset = (height: number) => `translate3d(0, ${(height + FOCAL_GAP).toFixed(2)}px, 0)`;
    expect(folio(1).style.transform).toContain(nextCardOffset(shortHeight));

    scroll(firstDock + STRIDE);
    time(1500);
    expect(focalId()).toBe(article.canonical_key);
    expect(folio(2).style.transform).toContain(nextCardOffset(longHeight));
  });

  it("reserves overflow clearance for a tall final card so pagination does not overlap it", async () => {
    vi.useFakeTimers();
    const tallLastHeight = 223;
    const { media } = mockFanGeometry(600, { [article.canonical_key]: tallLastHeight });
    vi.spyOn(api, "getDiscoverFeed").mockResolvedValue(feedResponse([paper, article]));
    await render();
    expect(canvas().style.getPropertyValue("--pf-fan-last-overflow")).toBe(`${tallLastHeight - CARD_HEIGHT}px`);
    // Clearing fan mode removes the overflow property.
    act(() => { media.matches = false; media.dispatchEvent(new Event("change")); });
    expect(canvas().style.getPropertyValue("--pf-fan-last-overflow")).toBe("");
  });

  it("culls lower cards and writes nothing to culled or settled slots", async () => {
    vi.useFakeTimers();
    mockFanGeometry();
    const items = Array.from({ length: 40 }, (_, index) => ({
      ...paper, canonical_key: `fixture-${index}`, hot_score: 40 - index,
    }));
    vi.spyOn(api, "getDiscoverFeed").mockResolvedValue(feedResponse(items));
    await render();

    const cards = [...list().querySelectorAll<HTMLElement>("[data-fan-card]")];
    const isHidden = (card: HTMLElement) => card.parentElement?.hasAttribute("data-fan-hidden");
    expect(cards.filter((card) => !isHidden(card))).toHaveLength(4);
    expect(cards.slice(0, 4).map((card) => card.querySelector<HTMLElement>("[data-fan-summary]")!.style.opacity || "1"))
      .toEqual(["1", "0", "0", "0"]);
    expect(cards[6]!.inert).toBe(true);
    expect(cards[6]!.style.transform).toBe("");

    const farCard = cards[39]!;
    const farSlot = farCard.parentElement!;
    const inertWrite = vi.fn();
    Object.defineProperty(farCard, "inert", { get: () => true, set: inertWrite });
    const farAttributes = vi.spyOn(farSlot, "toggleAttribute");
    const styleWrites = vi.spyOn(CSSStyleDeclaration.prototype, "setProperty");

    scroll(firstDock + 6 * STRIDE);
    time(1600);
    expect(isHidden(cards[0]!)).toBe(true);
    expect(cards[6]!.inert).toBe(false);
    expect(cards[6]!.style.transform).toContain("translate3d");
    expect(focalId()).toBe("fixture-6");
    const animatedStyles = (card: HTMLElement) => [card, ...card.querySelectorAll<HTMLElement>(
      "[data-fan-byline], [data-fan-org], [data-fan-provenance], [data-fan-spine], [data-fan-body], [data-fan-actions], [data-fan-summary], [data-fan-colophon]",
    )].map((node) => node.style);
    const offscreenStyles = animatedStyles(farCard);
    expect(styleWrites.mock.contexts.some((style) => offscreenStyles.includes(style as CSSStyleDeclaration))).toBe(false);
    expect(styleWrites.mock.calls.every(([property]) => property === "opacity" || property === "transform")).toBe(true);
    expect(farAttributes).not.toHaveBeenCalled();
    expect(inertWrite).not.toHaveBeenCalled();

    styleWrites.mockClear();
    const attributeWrites = vi.spyOn(Element.prototype, "toggleAttribute");
    scroll(firstDock + 6 * STRIDE);
    time(48);
    const cardStyles = new Set(cards.flatMap(animatedStyles));
    expect(styleWrites.mock.contexts.some((style) => cardStyles.has(style as CSSStyleDeclaration))).toBe(false);
    expect(attributeWrites.mock.contexts.some((element) => cards.some((card) => card.parentElement === element))).toBe(false);
    expect(inertWrite).not.toHaveBeenCalled();
  });

  it("keeps the next card in the focus order of a short, wide fan while culling farther slots", async () => {
    mockFanGeometry(280);
    vi.spyOn(api, "getDiscoverFeed").mockResolvedValue(feedResponse([
      paper, article, { ...paper, canonical_key: "third-card", hot_score: -1 },
    ]));
    await render();
    expect(folio(1).inert).toBeFalsy();
    expect(folio(1).parentElement?.hasAttribute("data-fan-hidden")).toBe(false);
    expect(folio(1).querySelector<HTMLElement>("[data-fan-focus]")?.tabIndex).toBe(0);
    expect(folio(2).inert).toBe(true);
  });

  it("smoothly returns to the top without dropping the active interest or replacing the list", async () => {
    vi.useFakeTimers();
    mockFanGeometry();
    const other = { ...paper, canonical_key: "different-topic", topics: ["systems"] };
    const getFeed = vi.spyOn(api, "getDiscoverFeed").mockResolvedValue(feedResponse([paper, article, other]));
    const activeInterest = "astronomy";
    await render({ activeInterest });
    const originalList = list();
    const scrollTo = mockScrollTo();
    scroll(firstDock + STRIDE);
    time(1500);
    expect(focalId()).toBe(article.canonical_key);
    await render({ activeInterest, scrollToTopRequest: 1 });
    expect(scrollTo).toHaveBeenCalledExactlyOnceWith({ top: 0, behavior: "smooth" });
    time(1500);
    expect(focalId()).toBe(paper.canonical_key);
    expect(onScrollStateChange).toHaveBeenLastCalledWith("top");
    expect(list()).toBe(originalList);
    expect(list().children).toHaveLength(2);
    expect(getFeed).toHaveBeenCalledTimes(1);
  });

  it("keeps the focal card and pixel anchor when a page appends and that card is enriched", async () => {
    vi.useFakeTimers();
    mockFanGeometry();
    const tail = { ...paper, canonical_key: "third", title: "Third paper", title_zh: null, tldr_zh: null, hot_score: -1 };
    const next = { ...paper, canonical_key: "fourth", title: "Fourth paper", hot_score: -2 };
    const getFeed = vi.spyOn(api, "getDiscoverFeed")
      .mockResolvedValueOnce(feedResponse([paper, article, tail], { has_more: true, total_count: 4 }))
      .mockResolvedValueOnce(feedResponse([next], { offset: 3, total_count: 4 }));
    await render();
    const bottom = firstDock + STRIDE * 2;
    scroll(bottom);
    time(1500);
    expect(focalId()).toBe(tail.canonical_key);
    const originalFolio = folio(2);
    const pagination = host.querySelector<HTMLElement>(".pf-discover-load-more")!;
    expect(list().contains(pagination)).toBe(false);
    await act(async () => pagination.click());
    expect(getFeed).toHaveBeenLastCalledWith(expect.objectContaining({ offset: 3 }), expect.any(AbortSignal));
    expect(folio(3).dataset.fanCard).toBe(next.canonical_key);
    expect(focalId()).toBe(tail.canonical_key);
    expect(canvas().scrollTop).toBe(bottom);

    const transform = originalFolio.style.transform;
    await render({ enrichmentByKey: { [tail.canonical_key]: {
      title_zh: "实时富化的论文标题", tldr_zh: "实时富化的摘要", abstract_zh: null, tags: [],
      relevance_score: null, relevance_reason: null, profile_hash: "test",
    } } });
    expect(folio(2)).toBe(originalFolio);
    expect(originalFolio.querySelector("[data-live-enriched]")?.textContent).toBe("实时富化的论文标题");
    expect(originalFolio.querySelector(".pf-discover-tldr")?.textContent).toBe("实时富化的摘要");
    expect(originalFolio.style.transform).toBe(transform);
    expect(focalId()).toBe(tail.canonical_key);
    expect(canvas().scrollTop).toBe(bottom);

    await render({ activeInterest: "astronomy" });
    expect(canvas().scrollTop).toBe(0);
    expect(focalId()).toBe(paper.canonical_key);
  });

  it("cancels hover intent for the preview and blocks parting while an overlay is open", async () => {
    vi.useFakeTimers();
    mockFanGeometry();
    vi.spyOn(api, "getDiscoverFeed").mockResolvedValue(feedResponse([paper, article]));
    await render();
    const lower = folio(1);
    const pointAtLowerCard = () => pointAt(lower, 100, 500);
    const parted = () => lower.parentElement?.hasAttribute("data-parted");
    pointAtLowerCard();
    time(40);
    await render({ selectedPreviewKey: paper.canonical_key });
    time(500);
    expect(parted()).toBe(false);

    await render({ interactionPaused: true });
    pointAtLowerCard();
    time(500);
    expect(parted()).toBe(false);

    await render();
    pointAtLowerCard();
    time(500);
    expect(parted()).toBe(true);
  });

  it("coalesces pointer moves and reacquires sheen after scroll and motion preference changes", async () => {
    vi.useFakeTimers();
    const { sheenMedia } = mockFanGeometry();
    vi.spyOn(api, "getDiscoverFeed").mockResolvedValue(feedResponse([paper, article]));
    await render();
    const card = folio(0);
    const sheen = card.querySelector<HTMLElement>("[data-card-sheen]")!;
    const bounds = vi.fn(() => new DOMRect(0, 0, 860, 600));
    Object.defineProperty(card, "getBoundingClientRect", { value: bounds });
    pointAt(card, 100, 280, "pointerover");
    pointAt(card, 200, 280);
    pointAt(card, 250, 280);
    expect(bounds).not.toHaveBeenCalled();
    expect(sheen.hasAttribute("data-sheen-active")).toBe(false);
    act(() => vi.advanceTimersToNextFrame());
    expect(bounds).toHaveBeenCalledTimes(1);
    expect(sheen.hasAttribute("data-sheen-active")).toBe(true);
    expect(sheen.style.getPropertyValue("--pf-sheen-x")).toBe("-180px");
    expect(sheen.style.getPropertyValue("--pf-sheen-y")).toBe("-20px");

    pointAt(card, 275, 280);
    act(() => vi.advanceTimersToNextFrame());
    expect(sheen.style.getPropertyValue("--pf-sheen-x")).toBe("-155px");
    expect(bounds).toHaveBeenCalledTimes(1);

    scroll(firstDock + STRIDE);
    const next = folio(1);
    const nextSheen = next.querySelector<HTMLElement>("[data-card-sheen]")!;
    pointAt(next, 300, 280);
    time(160);
    expect(focalId()).toBe(article.canonical_key);
    expect(sheen.hasAttribute("data-sheen-active")).toBe(false);
    expect(nextSheen.hasAttribute("data-sheen-active")).toBe(false);
    expect(bounds).toHaveBeenCalledTimes(1);
    pointAt(next, 300, 280);
    act(() => vi.advanceTimersToNextFrame());
    expect(nextSheen.hasAttribute("data-sheen-active")).toBe(true);
    expect(nextSheen.style.getPropertyValue("--pf-sheen-x")).toBe("-130px");

    sheenMedia.matches = false;
    act(() => sheenMedia.dispatchEvent(new Event("change")));
    expect(nextSheen.hasAttribute("data-sheen-active")).toBe(false);
    sheenMedia.matches = true;
    act(() => sheenMedia.dispatchEvent(new Event("change")));
    pointAt(next, 350, 280);
    act(() => vi.advanceTimersToNextFrame());
    expect(nextSheen.style.getPropertyValue("--pf-sheen-x")).toBe("-80px");
  });

  it("measures the hovered card after resize and hover springs change its transform", async () => {
    vi.useFakeTimers();
    const heights = { [paper.canonical_key]: CARD_HEIGHT };
    mockFanGeometry(600, heights);
    const resize = new Map<Element, () => void>();
    vi.stubGlobal("ResizeObserver", class {
      constructor(private callback: (entries: { target: Element }[]) => void) {}
      observe(target: Element) { resize.set(target, () => this.callback([{ target }])); }
      disconnect() {}
    });
    vi.spyOn(api, "getDiscoverFeed").mockResolvedValue(feedResponse([paper, article]));
    await render();
    const card = folio(1);
    const sheen = card.querySelector<HTMLElement>("[data-card-sheen]")!;
    const rect = () => new DOMRect(0, Number(card.style.transform.match(/, (-?[\d.]+)px/)?.[1]), 860, CARD_HEIGHT);
    const bounds = vi.fn(rect);
    Object.defineProperty(card, "getBoundingClientRect", { value: bounds });
    const y = rect().top + CARD_HEIGHT / 2;
    const expectedY = () => Math.round(y - rect().top - CARD_HEIGHT / 2) + "px";

    pointAt(card, 300, y, "pointerover");
    act(() => vi.advanceTimersToNextFrame());
    expect(sheen.style.getPropertyValue("--pf-sheen-y")).toBe("0px");

    heights[paper.canonical_key] = CARD_HEIGHT + 60;
    act(() => resize.get(list())!());
    expect(bounds).toHaveBeenCalledTimes(1);
    act(() => vi.advanceTimersToNextFrame());
    expect(sheen.style.getPropertyValue("--pf-sheen-y")).toBe("-60px");
    expect(bounds).toHaveBeenCalledTimes(2);

    pointAt(card, 300, y);
    time(400);
    expect(card.parentElement?.hasAttribute("data-parted")).toBe(true);
    expect(expectedY()).not.toBe("-60px");
    expect(sheen.style.getPropertyValue("--pf-sheen-y")).toBe(expectedY());
  });
});
