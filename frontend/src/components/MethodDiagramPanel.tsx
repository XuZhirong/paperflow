import { isPublicMode } from "../lib/runtime";
import { EASE_ENTER, MOTION, usePrefersReducedMotion } from "../lib/motion";
import { RefreshGlyph } from "./CopyFeedbackButton";
import { AnimatePresence } from "motion/react";
import {
  Download, Expand, Loader2, Minus, Plus, RefreshCw, X,
} from "lucide-react";
import { lazy, Suspense, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { observeAppearance } from "../lib/appearance";
import { triggerDownload } from "../lib/domUtils";
import { renderMarkdownWithMath, rewriteSvgIds, sanitizeDiagramSvg } from "../lib/markdown";
import type { DiagramResponse } from "../types/api";
import { ChromeButton } from "./MotionSurfaces";
import { RailDialog } from "./RailDialog";

// Mermaid configuration is shared by the engine, so initialize and render in the same queued job.
let diagramQueue: Promise<void> = Promise.resolve();
let diagramRenderSeq = 0;

const InteractiveVisual = lazy(() => import("./InteractiveVisual"));

const UNSAFE_DIAGRAM_RE =
  /(?:%%\s*\{|@\{\s*img\b|\bimg\s*:|\bicon\s*:|https?:\/\/|\/\/[^\s/]|\bdata\s*:|\bjavascript\s*:)/i;

function getInteractiveHtml(diagram: DiagramResponse | null): string {
  return diagram?.visual_kind === "interactive_html" ? diagram.visual_html?.trim() ?? "" : "";
}

export function hasPaperVisual(diagram: DiagramResponse): boolean {
  return Boolean(getInteractiveHtml(diagram) || diagram.mermaid_code?.trim());
}

function readDiagramTheme() {
  const root = document.documentElement;
  const style = getComputedStyle(root);
  const read = (name: string) => style.getPropertyValue(name).trim();
  // Mermaid's color parser expects concrete colors, not CSS variable references.
  const ctx = document.createElement("canvas").getContext("2d");
  const color = (name: string) => {
    const value = read(name);
    if (!ctx || !value) return value;
    ctx.fillStyle = "#000000";
    ctx.fillStyle = value;
    return ctx.fillStyle;
  };
  const ink = color("--pf-text-primary");
  return {
    darkMode: root.dataset.theme === "dark",
    background: color("--pf-bg-canvas"),
    primaryColor: color("--pf-bg-surface"),
    primaryTextColor: ink,
    primaryBorderColor: color("--pf-sem-method"),
    secondaryColor: color("--pf-bg-sheet"),
    secondaryTextColor: ink,
    secondaryBorderColor: color("--pf-accent"),
    tertiaryColor: color("--pf-bg-canvas"),
    tertiaryTextColor: ink,
    tertiaryBorderColor: color("--pf-sem-result"),
    lineColor: color("--pf-text-muted"),
    edgeLabelBackground: color("--pf-bg-canvas"),
    clusterBkg: color("--pf-bg-sheet"),
    clusterBorder: color("--pf-border-strong"),
    fontFamily: read("--pf-font-sans"),
    fontSize: "13px",
    textColor: ink,
  };
}

interface DiagramDrawing {
  svg: string;
  width: number;
  height: number;
}

function DiagramViewport({
  drawing,
  fullscreen = false,
}: {
  drawing: DiagramDrawing;
  fullscreen?: boolean;
}) {
  const canvasRef = useRef<HTMLDivElement>(null);
  const drawingRef = useRef<HTMLDivElement>(null);
  const zoomAnimation = useRef<Animation | null>(null);
  const currentScale = useRef<number | null>(null);
  const reduced = usePrefersReducedMotion();
  useEffect(() => {
    if (reduced) zoomAnimation.current?.cancel();
    return () => zoomAnimation.current?.cancel();
  }, [reduced]);
  const drag = useRef<{ x: number; y: number; left: number; top: number } | null>(null);
  const zoomCenter = useRef<{ x: number; y: number } | null>(null);
  const [panning, setPanning] = useState(false);
  const [viewport, setViewport] = useState({ width: 0, height: 0 });
  const [zoom, setZoom] = useState(0);

  useLayoutEffect(() => {
    const canvas = canvasRef.current!;
    const measure = () => {
      const width = canvas.clientWidth;
      const height = fullscreen ? canvas.clientHeight : 0;
      setViewport((prev) => prev.width === width && prev.height === height ? prev : { width, height });
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(canvas);
    return () => observer.disconnect();
  }, [fullscreen]);

  const widthFit = Math.max(1, viewport.width - 24) / drawing.width;
  const heightFit = fullscreen ? Math.max(1, viewport.height - 24) / drawing.height : Infinity;
  const fitScale = Math.min(widthFit, heightFit);
  const scale = fitScale * 1.25 ** zoom;

  const changeZoom = (next: number) => {
    const canvas = canvasRef.current;
    const drawingEl = drawingRef.current;
    if (!canvas || !drawingEl || next === zoom || drag.current) return;
    const transform = getComputedStyle(drawingEl).transform;
    currentScale.current = transform === "none" ? scale : scale * new DOMMatrixReadOnly(transform).a;
    zoomAnimation.current?.cancel();
    zoomCenter.current = next === 0 ? { x: 0.5, y: 0.5 } : {
      x: (canvas.scrollLeft + canvas.clientWidth / 2) / canvas.scrollWidth,
      y: (canvas.scrollTop + canvas.clientHeight / 2) / canvas.scrollHeight,
    };
    setZoom(next);
  };

  useLayoutEffect(() => {
    const canvas = canvasRef.current;
    const center = zoomCenter.current;
    if (!canvas || !center) return;
    canvas.scrollLeft = center.x * canvas.scrollWidth - canvas.clientWidth / 2;
    canvas.scrollTop = center.y * canvas.scrollHeight - canvas.clientHeight / 2;
    zoomCenter.current = null;
    const drawingEl = drawingRef.current;
    const previous = currentScale.current;
    if (reduced || !drawingEl || previous === null || !drawingEl.animate) return;

    const viewportRect = canvas.getBoundingClientRect();
    const drawingRect = drawingEl.getBoundingClientRect();
    const x = viewportRect.left + canvas.clientWidth / 2 - drawingRect.left;
    const y = viewportRect.top + canvas.clientHeight / 2 - drawingRect.top;
    const origin = `${x}px ${y}px`;
    zoomAnimation.current = drawingEl.animate([
      { transform: `scale(${previous / scale})`, transformOrigin: origin },
      { transform: "none", transformOrigin: origin },
    ], {
      duration: MOTION.viewEnter.duration * 1000,
      easing: `cubic-bezier(${EASE_ENTER.join(",")})`,
    });
  }, [zoom, scale, reduced]);

  return (
    <div className={`pf-diagram-stage ${fullscreen ? "is-fullscreen" : ""}`}>
      <div className="pf-diagram-stage-tools" aria-label="架构图缩放">
        <button type="button" className="pf-micro-action" title="缩小" aria-label="缩小架构图"
          disabled={panning || zoom <= -3} onClick={() => changeZoom(zoom - 1)}>
          <Minus size={14} />
        </button>
        <span className="pf-diagram-scale" aria-live="polite">{Math.round(scale * 100)}%</span>
        <button type="button" className="pf-micro-action" title="放大" aria-label="放大架构图"
          disabled={panning || zoom >= 8} onClick={() => changeZoom(zoom + 1)}>
          <Plus size={14} />
        </button>
        <button type="button" className="pf-micro-action" aria-pressed={zoom === 0} disabled={panning}
          onClick={() => changeZoom(0)}>
          适应
        </button>
      </div>
      <div
        className={`pf-diagram-canvas ${zoom > 0 ? "pannable" : ""} ${panning ? "panning" : ""}`}
        ref={canvasRef}
        style={fullscreen ? undefined : { height: Math.ceil(fitScale * drawing.height) + 24 }}
        tabIndex={zoom > 0 ? 0 : undefined}
        aria-label="架构图画布"
        onPointerDown={(event) => {
          const canvas = event.currentTarget;
          if (event.pointerType !== "mouse" || event.button !== 0 || zoom <= 0) return;
          zoomAnimation.current?.cancel();
          drag.current = { x: event.clientX, y: event.clientY, left: canvas.scrollLeft, top: canvas.scrollTop };
          canvas.setPointerCapture(event.pointerId);
          setPanning(true);
        }}
        onPointerMove={(event) => {
          if (!drag.current || !event.currentTarget.hasPointerCapture(event.pointerId)) return;
          event.currentTarget.scrollLeft = drag.current.left + drag.current.x - event.clientX;
          event.currentTarget.scrollTop = drag.current.top + drag.current.y - event.clientY;
        }}
        onLostPointerCapture={() => {
          drag.current = null;
          setPanning(false);
        }}
      >
        <div className="pf-diagram-plane">
          <div
            className="pf-diagram-drawing" ref={drawingRef}
            style={{ width: drawing.width * scale, height: drawing.height * scale }}
            dangerouslySetInnerHTML={{ __html: drawing.svg }}
          />
        </div>
      </div>
    </div>
  );
}

interface MethodDiagramPanelProps {
  diagram: DiagramResponse | null;
  embedded?: boolean;
  compact?: boolean;
  figureTitle?: string;
  caption?: string;
  diagramError: boolean;
  renderFailed: boolean;
  onRenderFailedChange: (failed: boolean) => void;
  loading: boolean;
  checkingCache: boolean;
  expanded: boolean;
  interactiveActive: boolean;
  onEscape?: () => void;
  onExpandedChange: (open: boolean) => void;
  onRefresh?: () => void;
  sourceOrigin?: "local" | "community";
  onJumpToSection: (section: string) => void;
  jumpToNode?: (node: DiagramResponse["nodes"][number]) => (() => void) | undefined;
  onToast: (kind: "info" | "success" | "error", text: string) => void;
}

export function MethodDiagramPanel({
  diagram, embedded = false, compact = true, figureTitle, caption,
  diagramError, renderFailed, onRenderFailedChange,
  loading, checkingCache, expanded, interactiveActive, onEscape, onExpandedChange, onRefresh, sourceOrigin,
  onJumpToSection, jumpToNode, onToast,
}: MethodDiagramPanelProps) {
  const [drawing, setDrawing] = useState<DiagramDrawing | null>(null);
  const html = getInteractiveHtml(diagram);
  const code = html ? "" : diagram?.mermaid_code?.trim();
  const title = diagram?.title?.trim() || figureTitle?.trim() || (html ? "交互可视化" : "方法架构图");
  const staticDiagram = isPublicMode() || sourceOrigin === "community" || !/<script[\s>]/i.test(html);
  const nodeLinks = staticDiagram ? (diagram?.nodes ?? []).flatMap((node) => {
    const jump = jumpToNode?.(node);
    return jump ? [{ node, jump }] : [];
  }) : [];
  const jumps = nodeLinks.length > 0 && <div className="pf-ix-anchors pf-diagram-jumps" aria-label="架构图正文定位">
    {nodeLinks.map(({ node, jump }) => <ChromeButton key={node.id} type="button" className="pf-ix-chip pf-ix-anchor"
      onClick={jump} title={node.detail || undefined}>§ {node.label}</ChromeButton>)}
  </div>;
  const captionHtml = useMemo(() => caption?.trim() ? renderMarkdownWithMath(caption) : "", [caption]);
  const expand = () => onExpandedChange(true);

  useEffect(() => {
    if (!code) {
      setDrawing(null);
      onRenderFailedChange(false);
      return;
    }
    if (!/^(?:flowchart|graph)\s/i.test(code) || UNSAFE_DIAGRAM_RE.test(code)) {
      setDrawing(null);
      onRenderFailedChange(true);
      return;
    }

    let version = 0;
    onRenderFailedChange(false);
    const draw = async (request: number) => {
      if (request !== version) return;
      try {
        const { default: engine } = await import("mermaid");
        await document.fonts.ready;
        if (request !== version) return;

        const theme = readDiagramTheme();
        engine.initialize({
          startOnLoad: false,
          securityLevel: "strict",
          htmlLabels: true,
          theme: "base",
          themeVariables: theme,
          themeCSS: `
            rect.basic, .node rect { rx: 8px; ry: 8px; }
            .edgeLabel .labelBkg { background-color: ${theme.edgeLabelBackground}; }
          `,
          flowchart: {
            curve: "basis", nodeSpacing: 36, rankSpacing: 46, padding: 14,
            htmlLabels: true, useMaxWidth: false,
          },
        });
        const { svg } = await engine.render(`pf_diag_${++diagramRenderSeq}`, code);
        if (request !== version) return;
        const element = new DOMParser()
          .parseFromString(sanitizeDiagramSvg(svg), "text/html")
          .querySelector("svg");
        if (!element) throw new Error("Missing diagram SVG");
        const box = element.viewBox.baseVal;
        const width = box.width || element.width.baseVal.value;
        const height = box.height || element.height.baseVal.value;
        if (!width || !height) throw new Error("Missing diagram dimensions");
        onRenderFailedChange(false);
        setDrawing({ svg: new XMLSerializer().serializeToString(element), width, height });
      } catch {
        if (request !== version) return;
        setDrawing(null);
        onRenderFailedChange(true);
      }
    };

    const schedule = () => {
      const request = ++version;
      const job = () => draw(request);
      diagramQueue = diagramQueue.then(job, job);
    };
    const stop = observeAppearance(schedule);
    schedule();
    return () => { version += 1; stop(); };
  }, [code, diagram, onRenderFailedChange]);

  const lightboxDrawing = useMemo(
    () => expanded && drawing ? { ...drawing, svg: rewriteSvgIds(drawing.svg, "lb") } : null,
    [expanded, drawing],
  );

  const downloadSvg = () => {
    if (!drawing) return;
    const name = (diagram?.title || "method-architecture").replace(/[^\w\u4e00-\u9fa5-]+/g, "_");
    triggerDownload(`${name}.svg`, drawing.svg, "image/svg+xml;charset=utf-8");
    onToast("success", "已下载方法架构图 (SVG)");
  };

  if (!loading && (renderFailed || (diagramError && !code && !html))) {
    return (
      <div className="pf-diagram-retry">
        <span role="status">{renderFailed ? "架构图未能显示" : "可视化生成失败"}</span>
        {onRefresh && <button type="button" className="pf-micro-action" onClick={onRefresh}>
          <RefreshCw size={13} aria-hidden="true" /> 重试
        </button>}
      </div>
    );
  }
  if (!code && !html && !loading && !checkingCache) return null;

  return (
    <figure className={`pf-method-diagram${embedded ? " is-embedded" : ""}`}>
      {(code || html) && (
        <div className="pf-editorial-exhibit-head">
          <span className="pf-exhibit-heading" title={title}>
            {html && !staticDiagram ? "交互图" : "架构图"} · {title}
          </span>
          <div className="pf-right-actions">
            {onRefresh && <button type="button" className="pf-micro-action" disabled={loading}
              onClick={onRefresh} title="刷新可视化" aria-label="刷新可视化">
              <RefreshGlyph loading={loading} size={13} />
            </button>}
            {(html || drawing) && (
              <button type="button" className="pf-micro-action" title="全屏查看" aria-label="全屏查看可视化" onClick={expand}>
                <Expand size={13} />
              </button>
            )}
          </div>
        </div>
      )}


      <div className="pf-editorial-exhibit">
        {html ? (
          interactiveActive && !expanded ? (
            <Suspense fallback={<div className="pf-visual-loading" role="status"><Loader2 size={16} className="pf-spin" aria-label="正在加载交互图" /></div>}>
              <InteractiveVisual sourceOrigin={sourceOrigin} html={html} title={title} compact={compact} onExpand={expand}
                onJumpToSection={onJumpToSection} onEscape={onEscape} />
            </Suspense>
          ) : null
        ) : drawing ? (
          <DiagramViewport drawing={drawing} />
        ) : (
          <div className="pf-rail-empty" role="status">
            {code ? <Loader2 size={15} className="pf-spin" aria-label="正在绘制架构图" /> :
              <span className="pf-thinking"><span className="pf-filament" />正在准备可视化…</span>}
          </div>
        )}
      </div>
      {captionHtml && <figcaption className="pf-ix-prose pf-exhibit-caption" dangerouslySetInnerHTML={{ __html: captionHtml }} />}
      {jumps}

      <AnimatePresence>{expanded && (html || lightboxDrawing) && (
        <RailDialog className={html ? "pf-interactive-dialog" : "pf-diagram-dialog"}
          label={html && !staticDiagram ? "全屏交互" : "方法架构图大图预览"}
          onDismiss={() => onExpandedChange(false)}>
          <div className="pf-modal-head">
            <h3 className="pf-modal-title">{title}</h3>
            <div className="pf-right-actions">
              {!html && (
                <button type="button" className="pf-micro-action" onClick={downloadSvg}
                  title="下载 SVG" aria-label="下载方法架构图 SVG">
                  <Download size={15} />
                </button>
              )}
              <button type="button" className="pf-micro-action" onClick={() => onExpandedChange(false)}
                title="关闭" aria-label="关闭大图预览" autoFocus>
                <X size={17} />
              </button>
            </div>
          </div>
          {html ? (
            <div className="pf-modal-body">
              <Suspense fallback={<div className="pf-visual-loading" role="status"><Loader2 size={16} className="pf-spin" aria-label="正在加载交互图" /></div>}>
                <InteractiveVisual sourceOrigin={sourceOrigin} html={html} title={title} compact={false} onJumpToSection={onJumpToSection}
                  onEscape={() => onExpandedChange(false)} />
              </Suspense>
              {jumps}
            </div>
          ) : lightboxDrawing && <DiagramViewport drawing={lightboxDrawing} fullscreen />}
        </RailDialog>
      )}</AnimatePresence>
    </figure>
  );
}
