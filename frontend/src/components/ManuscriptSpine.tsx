import { memo, useEffect, useLayoutEffect, useRef, useState, type PointerEvent, type RefObject } from "react";
import { scrollBehaviorPref } from "../lib/domUtils";
import { FOCUS_CATEGORY_LABELS } from "../lib/labels";
import type { Annotation, FocusBlockItem, PaperBlock, TocItem } from "../types/api";

interface Mark {
  key: string;
  blockId: string;
  type: "section" | "focus" | "exhibit" | "annotation";
  position: number;
  label: string;
  detail?: string;
  pigment?: string;
}

const clamp = (value: number) => Math.max(0, Math.min(1, value));
// Horizontal centers of the marks in the 34px track.
const MARK_LANES: Record<Mark["type"], number> = { section: 25.5, focus: 7.5, exhibit: 28.5, annotation: 12.5 };

export const ManuscriptSpine = memo(function ManuscriptSpine({ scrollRef, canvasRef, toc, blocks, focus, annotations, onFocusPick }: {
  scrollRef: RefObject<HTMLDivElement | null>;
  canvasRef: RefObject<HTMLElement | null>;
  toc: TocItem[];
  blocks: PaperBlock[];
  focus: Map<string, FocusBlockItem>;
  annotations: Annotation[];
  onFocusPick: (blockId: string) => void;
}) {
  const trackRef = useRef<HTMLDivElement>(null);
  const trackHeight = useRef(0);
  const scrollRange = useRef(1);
  const previewRef = useRef<HTMLDivElement>(null);
  const previewPct = useRef<HTMLElement>(null);
  const previewPosition = useRef(0);
  const previewKey = useRef<string | null>(null);
  const cursorRef = useRef<HTMLSpanElement>(null);
  const dragRef = useRef<{ id: number; start: number; moved: boolean } | null>(null);
  const blocksRef = useRef(blocks);
  const blockCount = blocks.length;
  const [marks, setMarks] = useState<Mark[]>([]);
  const [isDragging, setIsDragging] = useState(false);
  const [preview, setPreview] = useState<string | null>(null);

  useLayoutEffect(() => {
    blocksRef.current = blocks;
  }, [blocks]);

  useEffect(() => {
    const scroll = scrollRef.current;
    const canvas = canvasRef.current;
    const track = trackRef.current;
    if (!scroll || !canvas || !track) return;
    let measureFrame = 0;
    let cursorFrame = 0;
    const updateCursor = () => {
      cursorFrame = 0;
      const ratio = clamp(scroll.scrollTop / scrollRange.current);
      if (cursorRef.current) cursorRef.current.style.transform = `translate3d(-50%, ${ratio * trackHeight.current}px, 0)`;
      const value = String(Math.round(ratio * 100));
      if (track.getAttribute("aria-valuenow") !== value) track.setAttribute("aria-valuenow", value);
    };
    const measure = () => {
      measureFrame = 0;
      trackHeight.current = track.clientHeight;
      scrollRange.current = Math.max(1, scroll.scrollHeight - scroll.clientHeight);
      if (!trackHeight.current) { setMarks((previous) => previous.length ? [] : previous); return; }
      const origin = scroll.getBoundingClientRect().top - scroll.scrollTop + 68;
      const max = scrollRange.current;
      const nodes = new Map<string, HTMLElement>();
      for (const node of canvas.querySelectorAll<HTMLElement>(".pf-block[data-block-id], [data-toc-heading-id][data-block-id]")) {
        const id = node.dataset.blockId;
        if (id && !nodes.has(id)) nodes.set(id, node);
      }
      const next: Mark[] = [];
      const positionByBlock = new Map<string, number>();
      const add = (mark: Omit<Mark, "position">) => {
        const node = nodes.get(mark.blockId);
        if (!node) return;
        const position = positionByBlock.get(mark.blockId) ?? clamp((node.getBoundingClientRect().top - origin) / max);
        positionByBlock.set(mark.blockId, position);
        next.push({ ...mark, position });
      };
      for (const section of toc) {
        if (section.first_block_id) add({ key: section.section_id, blockId: section.first_block_id, type: "section",
          label: section.title_zh || section.title_en, detail: "章节" });
      }
      for (const item of focus.values()) {
        add({ key: item.block_id, blockId: item.block_id, type: "focus", label: FOCUS_CATEGORY_LABELS[item.category],
          detail: item.reason, pigment: `pf-pigment-${item.category}` });
      }
      for (const block of blocksRef.current) {
        if (!nodes.get(block.block_id)?.classList.contains("pf-block-visual")) continue;
        add({ key: block.block_id, blockId: block.block_id, type: "exhibit",
          label: block.section_title || "图表",
          detail: (block.en_plain || block.en_text).replace(/\s+/g, " ").trim().slice(0, 175) });
      }
      for (const ann of annotations) {
        add({ key: ann.id, blockId: ann.block_id, type: "annotation", label: "批注", detail: ann.selected_text,
          pigment: `pf-spine-note-${ann.color}` });
      }
      next.sort((a, b) => a.position - b.position);
      setMarks(next);
      updateCursor();
    };
    const scheduleMeasure = () => { if (!measureFrame) measureFrame = requestAnimationFrame(measure); };
    const scheduleCursor = () => { if (!cursorFrame) cursorFrame = requestAnimationFrame(updateCursor); };
    const observer = new ResizeObserver(scheduleMeasure);
    observer.observe(canvas);
    observer.observe(scroll);
    observer.observe(track);
    scroll.addEventListener("scroll", scheduleCursor, { passive: true });
    scheduleMeasure();
    return () => {
      observer.disconnect();
      scroll.removeEventListener("scroll", scheduleCursor);
      cancelAnimationFrame(measureFrame);
      cancelAnimationFrame(cursorFrame);
    };
  }, [annotations, blockCount, canvasRef, focus, scrollRef, toc]);

  const scrub = (y: number, smooth: boolean) => {
    const scroll = scrollRef.current;
    if (scroll) scroll.scrollTo({ top: clamp(y) * (scroll.scrollHeight - scroll.clientHeight), behavior: smooth ? scrollBehaviorPref() : "instant" });
  };

  const hitTest = (event: PointerEvent<HTMLDivElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    const offsetY = event.clientY - rect.top;
    const y = clamp(offsetY / rect.height);
    const x = event.clientX - rect.left;
    let closest: Mark | undefined;
    let nearest = 14 ** 2;
    for (const mark of marks) {
      const dy = mark.position * rect.height - offsetY;
      const dx = MARK_LANES[mark.type] - x;
      const distance = dx * dx + dy * dy;
      if (distance < nearest) { nearest = distance; closest = mark; }
    }
    const inside = x >= 0 && x <= rect.width && offsetY >= 0 && offsetY <= rect.height;
    return { y, closest, inside };
  };
  const mark = marks.find((item) => `${item.type}:${item.key}` === preview);
  const previewLabel = mark?.label || "文稿导航";
  function positionPreview() {
    const y = previewPosition.current;
    const offset = Math.max(0.1, Math.min(0.9, y)) * trackHeight.current;
    if (previewRef.current) previewRef.current.style.transform = `translate3d(0, ${offset}px, 0)`;
    if (previewPct.current) {
      const value = `${Math.round(y * 100)}%`;
      if (previewPct.current.textContent !== value) previewPct.current.textContent = value;
    }
  }
  useLayoutEffect(positionPreview, [preview, isDragging]);
  const showPreview = (key: string | null) => {
    if (previewKey.current === key) return;
    previewKey.current = key;
    setPreview(key);
  };
  const updatePreview = (item: Mark | undefined, y: number, dragging = false) => {
    previewPosition.current = clamp(y);
    positionPreview();
    let section: Mark | undefined;
    if (dragging && !item) {
      for (const candidate of marks) {
        if (candidate.position > y) break;
        if (candidate.type === "section") section = candidate;
      }
    }
    const target = item ?? section;
    showPreview(target ? `${target.type}:${target.key}` : dragging ? "track" : null);
  };
  const hideHoverPreview = () => {
    if (!dragRef.current?.moved) showPreview(null);
  };
  const endDrag = (event: PointerEvent<HTMLDivElement>) => {
    if (dragRef.current?.id !== event.pointerId) return;
    dragRef.current = null;
    setIsDragging(false);
    showPreview(null);
  };

  return (
    <div ref={trackRef} className={`pf-manuscript-spine${isDragging ? " is-dragging" : ""}`} role="slider" tabIndex={0} aria-label="文稿导航"
      aria-orientation="vertical" aria-valuemin={0} aria-valuemax={100} aria-valuenow={0}
      onPointerDown={(event) => {
        if (event.button !== 0 || dragRef.current) return;
        dragRef.current = { id: event.pointerId, start: event.clientY, moved: false };
        event.currentTarget.setPointerCapture(event.pointerId);
      }}
      onPointerMove={(event) => {
        const drag = dragRef.current;
        if (drag && drag.id !== event.pointerId) return;
        const { y, closest } = hitTest(event);
        if (drag && !drag.moved && Math.abs(event.clientY - drag.start) >= 3) {
          drag.moved = true;
          setIsDragging(true);
        }
        if (drag?.moved) scrub(y, false);
        updatePreview(closest, y, drag?.moved);
      }}
      onPointerUp={(event) => {
        const drag = dragRef.current;
        if (drag?.id !== event.pointerId) return;
        const { y, closest, inside } = hitTest(event);
        endDrag(event);
        if (!drag.moved && closest?.type === "focus") onFocusPick(closest.blockId);
        scrub(!drag.moved && closest ? closest.position : y, !drag.moved);
        if (inside && event.pointerType !== "touch") updatePreview(closest, y);
      }}
      onPointerCancel={endDrag}
      onLostPointerCapture={endDrag}
      onPointerLeave={hideHoverPreview}
      onBlur={hideHoverPreview}
      onKeyDown={(event) => {
        if (!["Home", "End", "ArrowUp", "ArrowDown", "PageUp", "PageDown"].includes(event.key)) return;
        event.preventDefault();
        event.stopPropagation();
        const scroll = scrollRef.current;
        if (!scroll) return;
        const ratio = scroll.scrollTop / Math.max(1, scroll.scrollHeight - scroll.clientHeight);
        if (event.key === "Home" || event.key === "End") {
          scrub(event.key === "Home" ? 0 : 1, false);
          showPreview(null);
          return;
        }
        const direction = event.key.endsWith("Down") ? 1 : -1;
        const next = (direction > 0 ? marks : [...marks].reverse()).find((item) => (item.position - ratio) * direction > 0.002);
        const target = event.key.startsWith("Page") ? ratio + 0.1 * direction : next?.position ?? ratio + 0.025 * direction;
        scrub(target, false);
        updatePreview(next, target);
      }}>
      {marks.map((item) => <span key={`${item.type}:${item.key}`} aria-hidden="true"
        className={`pf-spine-mark ${item.type}${item.pigment ? ` ${item.pigment}` : ""}`} style={{ top: `${item.position * 100}%` }} />)}
      <span className="pf-spine-cursor" aria-hidden="true" ref={cursorRef} />
      {preview && (mark || isDragging) && <div ref={previewRef} className="pf-spine-preview pf-optical-glass" aria-hidden="true">
        <div className="pf-spine-preview-heading">
          <b>{previewLabel}</b>
          {isDragging && <small ref={previewPct} />}
        </div>
        {mark?.detail && <span>{mark.detail}</span>}
      </div>}
    </div>
  );
});
