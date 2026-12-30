// @vitest-environment jsdom
import { LazyMotion, domAnimation } from "motion/react";
import { act, type ReactNode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { api } from "../lib/api";
import type { DiagramResponse, PaperDetail, PaperInsight } from "../types/api";
import { InsightView } from "./InsightView";
import InteractiveVisual from "./InteractiveVisual";
import { RightRail } from "./RightRail";

const diagramHtml = `<div class="pf-vis"><svg viewBox="0 0 360 610"></svg>
  <svg viewBox="0 0 16 16"></svg><button type="button">选择路径</button><div class="detail">交互提示</div></div>`;
const insight: PaperInsight = {
  schema_version: 3,
  verdict: { headline: "2.74T 稠密参数", change: "共享缓存", result: "吞吐提升", cost: "额外同步", anchors: [] },
  visual: {
    mode: "mechanism_diagram", title: "同一张图", caption: "选择不同路径查看缓存变化。", metric_name: "Recall",
    unit: "%", higher_is_better: true, baseline_label: "", baseline_value: 58.3, ablation_data: [], diagram_brief: "",
  },
  insights: [{ id: "i", title: "共享缓存", body_md: "一次预填充，多次复用。", anchors: [] }],
  reality_check: [{ id: "r", kind: "caveat", point: "入口覆盖有限", detail: "三组样本。", verify: "核对表 2", anchors: [] }],
  action: { takeaway: "先读消融实验。", must_read: [] },
};
const diagram: DiagramResponse = {
  paper_id: "p", title: insight.visual.title, summary: "", mermaid_code: "", visual_kind: "interactive_html",
  visual_html: diagramHtml, nodes: [], generated_at: "", model_used: "",
};

let host: HTMLDivElement;
let root: Root;
const noop = () => {};
const render = async (node: ReactNode) => act(async () => root.render(<LazyMotion features={domAnimation}>{node}</LazyMotion>));

beforeEach(() => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});

afterEach(() => {
  act(() => root.unmount());
  host.remove();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

it("puts overview controls in the rail header and gives embedded figures one header and a caption below", async () => {
  vi.spyOn(api, "getDiagram").mockResolvedValue(diagram);
  vi.spyOn(api, "listChatThreads").mockResolvedValue([]);
  const paper = { id: "p", pipeline_state: "completed", blog_md: "共享缓存", insight, toc: [] } as unknown as PaperDetail;
  await render(<RightRail collapsed={false} activeTab="overview"
    onTabChange={noop} onCollapse={noop} paper={paper} primaryProcessing={false}
    activeSectionTitle={null} blocks={[]} annotations={[]} unanchoredIds={new Set()} chatSeed={null} formulaCards={[]}
    formulaLoading={false} onDismissFormulaCard={noop} diagramRefreshKey={0} onClearChatSeed={noop}
    onJumpToBlock={noop} onJumpToSection={() => true} onCreateAnnotation={async () => null}
    onUpdateAnnotation={async () => {}} onDeleteAnnotation={async () => {}} onExportNotes={noop}
    onBlogGenerated={noop} onModalOpenChange={noop} onToast={noop} />);
  const header = host.querySelector(".pf-right-header");
  for (const action of ["全宽阅读", "刷新解读", "复制解读"]) {
    expect(header?.querySelector(`button[aria-label="${action}"]`)?.textContent).toBe("");
  }
  expect(host.querySelector(".pf-right-subbar")).toBeNull();
  const figure = host.querySelector(".pf-method-diagram");
  expect(figure?.querySelector(".pf-editorial-exhibit-head")?.textContent).toBe("架构图 · 同一张图");
  expect(figure?.querySelector(".pf-editorial-exhibit")?.nextElementSibling?.tagName).toBe("FIGCAPTION");
  expect(figure?.querySelector("figcaption")?.textContent?.trim()).toBe(insight.visual.caption);
  expect(host.querySelector(".pf-insight")?.textContent?.match(/同一张图/g)).toHaveLength(1);
  expect(host.querySelector(".pf-ix-verify")?.textContent).toBe("验证 · 核对表 2");
  await act(async () => vi.waitFor(() => expect(figure?.querySelector("iframe")).not.toBeNull()));
});

it("lays out ablation data with one baseline coordinate, slim bars and working inline citations", async () => {
  const onJumpToBlock = vi.fn();
  const anchor = { label: "表 2", block_id: "b_table", section_id: null };
  const visual: PaperInsight["visual"] = {
    ...insight.visual, mode: "ablation_chart", title: "消融结果", ablation_data: [
      { ...anchor, component: "共享缓存", value: 59.1, delta: 0.8, role: "core_driver", delta_label: "" },
      { ...anchor, component: "移除路由", value: 57.5, delta: -0.8, role: "regression", delta_label: "" },
    ],
  };
  await render(<InsightView insight={{ ...insight, visual }} diagram={null} onAsk={noop} asking={false}
    onSave={noop} savingNote={false} onJumpToBlock={onJumpToBlock} resolveAnchorBlock={(anchor) => anchor.block_id} />);
  expect(host.querySelector(".pf-ix-chart-meta")?.textContent).toBe("Recall · % · 越高越好 · 基线 58.3");
  const bars = host.querySelector<HTMLElement>(".pf-ix-bars")!;
  expect(bars.style.getPropertyValue("--pf-ix-baseline-position")).toBe("50%");
  expect(bars.querySelectorAll('.pf-ix-bar-track[aria-hidden="true"]')).toHaveLength(2);
  const fills = [...bars.querySelectorAll<HTMLElement>(".pf-ix-bar-fill")];
  expect(fills.map(({ style }) => [style.left, style.width])).toEqual([["50%", "50%"], ["0%", "50%"]]);
  expect(fills[1]?.hasAttribute("data-negative")).toBe(true);
  expect(bars.querySelector(".pf-ix-bar-value")?.textContent).toBe("59.1+0.8");
  const anchorButton = bars.querySelector<HTMLButtonElement>('.pf-ix-bar-name button[aria-label="表 2"]')!;
  expect(anchorButton.textContent).toBe("§");
  act(() => anchorButton.click());
  expect(onJumpToBlock).toHaveBeenCalledExactlyOnceWith("b_table");
});

it.each([{ compact: true, frameCap: 540, svgCap: 360 }, { compact: false, frameCap: 1100, svgCap: 560 }])(
  "guards SVG scale and frame height in compact=$compact",
  async ({ compact, frameCap, svgCap }) => {
    const expand = vi.fn();
    await render(<InteractiveVisual html={diagramHtml + "<script>/* interactive edition */</script>"} title="交互图" compact={compact}
      onJumpToSection={noop} onExpand={expand} />);
    const iframe = host.querySelector("iframe")!;
    const doc = new DOMParser().parseFromString(iframe.srcdoc, "text/html");
    const content = doc.getElementById("pf-visual-content")!;
    const [svg, icon] = [...content.querySelectorAll("svg")];
    const setViewBox = (svg: SVGSVGElement, width: number, height: number) =>
      Object.defineProperty(svg, "viewBox", { value: { baseVal: { width, height } } });
    setViewBox(svg!, 360, 610);
    setViewBox(icon!, 16, 16);
    content.getBoundingClientRect = () => new DOMRect(0, 0, 400, 1300);
    const frameWindow: { pfMeasureVisual?: (content: Element) => void } = {};
    let onResize: () => void = noop;
    const receive = vi.fn();
    const handlers = new Map<string, () => void>();
    const hostScript = doc.head.querySelector("script")?.textContent ?? "";
    const start = new Function("window", "document", "parent", "ResizeObserver", "innerWidth", "innerHeight",
      "addEventListener", hostScript);
    start(frameWindow, doc, { postMessage: receive }, class {
      constructor(fn: () => void) { onResize = fn; }
      observe() {}
    }, 400, 200, (event: string, handler: () => void) => { handlers.set(event, handler); });
    frameWindow.pfMeasureVisual?.(content);
    handlers.get("DOMContentLoaded")?.();
    expect(svg?.style.maxWidth).toBe("min(100%, 389px)");
    expect(svg?.style.maxHeight).toBe(`${svgCap}px`);
    expect(svg?.style.width).toBe("auto");
    expect(svg?.style.marginInline).toBe("auto");
    expect(svg?.getAttribute("preserveAspectRatio")).toBe("xMidYMid meet");
    expect(icon?.style.maxHeight).toBe("");
    const extra = svg!.cloneNode() as SVGSVGElement;
    setViewBox(extra, 250, 320);
    content.append(extra);
    onResize();
    expect(extra.style.maxWidth).toBe("min(100%, 270px)");
    expect(doc.documentElement.style.overflowY).toBe("auto");

    const [data, targetOrigin] = receive.mock.calls[0]!;
    expect(targetOrigin).toBe(window.location.origin);
    expect(data).toMatchObject({ type: "pf-visual-height", height: frameCap, overflow: true });
    act(() => window.dispatchEvent(new MessageEvent("message", { source: iframe.contentWindow, origin: "null", data })));
    expect(iframe.style.height).toBe(`${frameCap}px`);
    const fullScreen = host.querySelector<HTMLButtonElement>(".pf-visual-overflow button");
    if (compact) {
      expect(iframe.srcdoc).toContain("font-size: 11.5px");
      expect(fullScreen?.textContent).toBe("全屏查看");
      act(() => fullScreen?.click());
      expect(expand).toHaveBeenCalledOnce();
    } else expect(fullScreen).toBeNull();
  },
);
