import { ModalSurface } from "./MotionSurfaces";
import { AnimatePresence, m } from "motion/react";
import { MOTION, usePrefersReducedMotion } from "../lib/motion";
import { ChevronDown, CornerDownRight, Maximize2, Minus, Pin, Plus, X } from "lucide-react";
import { useEffect, useLayoutEffect, useState } from "react";
import { createPortal } from "react-dom";
import type { PinnedVisual } from "../types/ui";

interface PinnedVisualDockProps {
  visuals: PinnedVisual[];
  expanded: boolean;
  activeVisualId: string | null;
  onExpandedChange: (open: boolean) => void;
  onActiveVisualChange: (id: string) => void;
  onJumpToBlock: (blockId: string) => void;
  onUnpinVisual: (id: string) => void;
  onLightboxOpenChange: (open: boolean) => void;
}

export function PinnedVisualDock({
  visuals,
  expanded,
  activeVisualId,
  onExpandedChange,
  onActiveVisualChange,
  onJumpToBlock,
  onUnpinVisual,
  onLightboxOpenChange,
}: PinnedVisualDockProps) {
  const [lightboxId, setLightboxId] = useState<string | null>(null);
  const lightbox = visuals.find((visual) => visual.id === lightboxId);
  const lightboxOpen = Boolean(lightbox);
  const [zoomByVisual, setZoomByVisual] = useState<Record<string, number>>({});

  useEffect(() => {
    if (lightboxId && !lightboxOpen) setLightboxId(null);
  }, [lightboxId, lightboxOpen]);

  useLayoutEffect(() => {
    onLightboxOpenChange(lightboxOpen);
    return () => onLightboxOpenChange(false);
  }, [lightboxOpen, onLightboxOpenChange]);

  // Capture-phase single-layer ESC handler for lightbox
  useEffect(() => {
    if (!lightboxOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopImmediatePropagation();
        setLightboxId(null);
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [lightboxOpen]);

  const reduced = usePrefersReducedMotion();
  if (visuals.length === 0) return null;

  const activeVisual = visuals.find((v) => v.id === activeVisualId) ?? visuals[0];
  if (!activeVisual) return null;
  const zoom = zoomByVisual[activeVisual.id] ?? 100;
  const setZoom = (value: number) => setZoomByVisual((previous) => ({ ...previous, [activeVisual.id]: value }));

  return (
    <>
      <div className="pf-pinned-dock-wrap" aria-label="已钉图表浮窗">
        {!expanded ? (
          <m.button
            layoutId={reduced ? undefined : "pinned-visual-dock"}
            transition={MOTION.fluidSpring} style={{ transformOrigin: "bottom right" }}
            type="button"
            className="pf-pinned-pill"
            onClick={() => onExpandedChange(true)}
            aria-label={`展开已钉图表（${visuals.length} 个）`}
          >
            <Pin size={13} color="var(--pf-accent)" />
            <span>已钉图表 ({visuals.length})</span>
          </m.button>
        ) : (
          <m.div className="pf-pinned-dock" layoutId={reduced ? undefined : "pinned-visual-dock"}
            transition={MOTION.fluidSpring} style={{ transformOrigin: "bottom right" }}>
            <div className="pf-pinned-head">
              <span
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: 6,
                  minWidth: 0,
                }}
              >
                <Pin size={12.5} color="var(--pf-accent)" style={{ flexShrink: 0 }} />
                <span
                  style={{
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                    whiteSpace: "nowrap",
                  }}
                  title={activeVisual.label}
                >
                  {activeVisual.label}
                </span>
              </span>

              <div style={{ display: "inline-flex", alignItems: "center", gap: 2, flexShrink: 0 }}>
                <button
                  type="button"
                  className="pf-icon-btn"
                  style={{ height: 24, minWidth: 24, padding: 0 }}
                  title="放大查看"
                  aria-label="放大查看图表"
                  onClick={() => setLightboxId(activeVisual.id)}
                >
                  <Maximize2 size={12.5} />
                </button>
                {activeVisual.blockId && (
                  <button
                    type="button"
                    className="pf-icon-btn"
                    style={{ height: 24, minWidth: 24, padding: 0 }}
                    title="回到原文位置"
                    aria-label="跳转到图表所在位置"
                    onClick={() => onJumpToBlock(activeVisual.blockId!)}
                  >
                    <CornerDownRight size={13} />
                  </button>
                )}
                <button
                  type="button"
                  className="pf-icon-btn"
                  style={{ height: 24, minWidth: 24, padding: 0 }}
                  title="收起为浮标"
                  aria-label="收起已钉图表浮窗"
                  onClick={() => onExpandedChange(false)}
                >
                  <ChevronDown size={14} />
                </button>
                <button
                  type="button"
                  className="pf-icon-btn"
                  style={{ height: 24, minWidth: 24, padding: 0 }}
                  title="取消钉住"
                  aria-label="取消钉住当前图表"
                  onClick={() => onUnpinVisual(activeVisual.id)}
                >
                  <X size={13} />
                </button>
              </div>
            </div>

            {visuals.length > 1 && (
              <div className="pf-pinned-switcher">
                {visuals.map((v, idx) => (
                  <button
                    key={v.id}
                    type="button"
                    className={`pf-chip ${v.id === activeVisual.id ? "active" : ""}`}
                    aria-pressed={v.id === activeVisual.id}
                    onClick={() => onActiveVisualChange(v.id)}
                    title={v.label}
                  >
                    <span className="pf-pinned-tab-label">{idx + 1}. {v.label}</span>
                  </button>
                ))}
              </div>
            )}

            <div className="pf-pinned-zoom" role="group" aria-label="图表缩放">
              <button type="button" className="pf-icon-btn" title="缩小" aria-label="缩小钉住的图表" disabled={zoom <= 75}
                onClick={() => setZoom(zoom - 25)}><Minus size={13} /></button>
              <button type="button" className="pf-micro-action" title="恢复原始大小" aria-label={`当前 ${zoom}%，恢复原始大小`}
                onClick={() => setZoom(100)}>{zoom}%</button>
              <button type="button" className="pf-icon-btn" title="放大" aria-label="放大钉住的图表" disabled={zoom >= 225}
                onClick={() => setZoom(zoom + 25)}><Plus size={13} /></button>
            </div>
            <div className="pf-pinned-body"
              onClick={(e) => {
                const target = e.target as HTMLElement | null;
                if (target?.closest("img.pf-pdf-crop-img")) {
                  setLightboxId(activeVisual.id);
                }
              }}
            >
              <div className="pf-pinned-plate" style={{ width: `${zoom}%` }}
                dangerouslySetInnerHTML={{ __html: activeVisual.sanitizedHtml }} />
            </div>
          </m.div>
        )}
      </div>

      {/* Centered Frosted Lightbox */}
      {createPortal(
        <AnimatePresence>
        {lightbox && <ModalSurface
          className="pf-modal wide" panelStyle={{ height: "auto", maxHeight: "88vh" }}
          onClick={() => setLightboxId(null)} role="dialog" aria-modal="true" aria-label={lightbox.label}
        >
            <div className="pf-modal-head">
              <h3 className="pf-modal-title">{lightbox.label}</h3>
              <button
                type="button"
                className="pf-icon-btn"
                onClick={() => setLightboxId(null)}
                aria-label="关闭大图预览"
              >
                <X size={15} />
              </button>
            </div>
            <div
              className="pf-modal-body pf-pinned-body"
              style={{ maxHeight: "76vh" }}
              dangerouslySetInnerHTML={{ __html: lightbox.sanitizedHtml }}
            />
        </ModalSurface>}
        </AnimatePresence>,
        document.body,
      )}
    </>
  );
}
