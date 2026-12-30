import { useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent as ReactKeyboardEvent, type PointerEvent as ReactPointerEvent } from "react";

const DEFAULT_RIGHT_WIDTH = 384;
export const MIN_RIGHT_WIDTH = 320;
const MIN_CENTER_WIDTH = 440;
export const MOBILE_RAIL_QUERY = "(max-width: 774px)";
const WIDTH_PREF = "pf_right_w";

function readWidthPref() {
  try {
    const width: unknown = JSON.parse(localStorage.getItem(WIDTH_PREF) ?? "null");
    if (typeof width === "number" && Number.isFinite(width) && width >= MIN_RIGHT_WIDTH) return width;
  } catch {
    // Storage is optional.
  }
  return DEFAULT_RIGHT_WIDTH;
}

function getMaxRightWidth() {
  const viewport = window.innerWidth;
  // Two shell insets and the gap between panes, using --pf-split-inset.
  const gutter = 3 * Math.min(8, Math.max(5, viewport * 0.0075));
  const desiredMax = Math.max(560, Math.round(viewport * 0.60));
  return Math.max(MIN_RIGHT_WIDTH, Math.min(desiredMax, Math.floor(viewport - MIN_CENTER_WIDTH - gutter)));
}

function clampWidth(width: number, max: number) {
  return Math.max(MIN_RIGHT_WIDTH, Math.min(max, Math.round(width)));
}

function applyWidth(width: number) {
  document.documentElement.style.setProperty("--pf-right-w", `${width}px`);
}

export function useRailResize(disabled: boolean) {
  const [preferredWidth, setPreferredWidth] = useState(readWidthPref);
  const [maxRightWidth, setMaxRightWidth] = useState(getMaxRightWidth);
  const rightWidth = clampWidth(preferredWidth, maxRightWidth);
  const finishResize = useRef<(() => void) | null>(null);

  useLayoutEffect(() => {
    applyWidth(rightWidth);
  }, [rightWidth]);

  useEffect(() => {
    const onResize = () => {
      finishResize.current?.();
      setMaxRightWidth(getMaxRightWidth());
    };
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem(WIDTH_PREF, JSON.stringify(preferredWidth));
    } catch {
      // Storage is optional.
    }
  }, [preferredWidth]);

  useLayoutEffect(() => {
    if (disabled) finishResize.current?.();
  }, [disabled]);

  useLayoutEffect(() => () => finishResize.current?.(), []);

  function commitWidth(width: number) {
    applyWidth(clampWidth(width, getMaxRightWidth()));
    setPreferredWidth(width);
  }

  function startRailResize(event: ReactPointerEvent<HTMLDivElement>) {
    if (disabled || event.button !== 0 || finishResize.current) return;
    event.preventDefault();

    const { clientX: startX, pointerId, currentTarget: target } = event;
    const startWidth = rightWidth;
    let nextWidth = startWidth;
    target.focus({ preventScroll: true });
    document.documentElement.dataset.railResizing = "true";

    function onMove(move: PointerEvent) {
      if (move.pointerId !== pointerId) return;
      nextWidth = clampWidth(startWidth + startX - move.clientX, maxRightWidth);
      applyWidth(nextWidth);
      target.setAttribute("aria-valuenow", String(nextWidth));
    }

    function onEnd(end: PointerEvent) {
      if (end.pointerId === pointerId) complete();
    }

    function complete() {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onEnd);
      window.removeEventListener("pointercancel", onEnd);
      window.removeEventListener("blur", complete);
      target.removeEventListener("lostpointercapture", onEnd);
      if (target.hasPointerCapture?.(pointerId)) target.releasePointerCapture(pointerId);
      finishResize.current = null;
      delete document.documentElement.dataset.railResizing;
      if (nextWidth !== startWidth) {
        commitWidth(nextWidth);
        target.setAttribute("aria-valuenow", String(clampWidth(nextWidth, getMaxRightWidth())));
      }
    }

    finishResize.current = complete;
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onEnd);
    window.addEventListener("pointercancel", onEnd);
    window.addEventListener("blur", complete);
    target.addEventListener("lostpointercapture", onEnd);
    try {
      target.setPointerCapture?.(pointerId);
    } catch {
      // Window listeners also handle pointers without capture.
    }
  }

  function resetRailWidth() {
    finishResize.current?.();
    commitWidth(DEFAULT_RIGHT_WIDTH);
  }

  function resizeRailWithKey(event: ReactKeyboardEvent<HTMLDivElement>) {
    const { key } = event;
    if (disabled || finishResize.current || (key !== "ArrowLeft" && key !== "ArrowRight")) return;
    event.preventDefault();
    event.stopPropagation();
    const width = clampWidth(rightWidth + (key === "ArrowLeft" ? 16 : -16), maxRightWidth);
    if (width !== rightWidth) commitWidth(width);
  }

  return { rightWidth, maxRightWidth, startRailResize, resetRailWidth, resizeRailWithKey };
}
