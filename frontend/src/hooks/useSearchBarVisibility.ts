import { useLayoutEffect, type RefObject } from "react";

export function useSearchBarVisibility(
  canvasRef: RefObject<HTMLElement | null>,
  searchRef: RefObject<HTMLElement | null>,
  onVisibilityChange: (visible: boolean) => void,
) {
  useLayoutEffect(() => {
    const canvas = canvasRef.current;
    const search = searchRef.current;
    onVisibilityChange(true);
    if (!canvas || !search || typeof IntersectionObserver === "undefined") return;
    const topbar = canvas.closest(".pf-center-pane")?.querySelector(".pf-topbar");
    let clearance = 0;
    let observer: IntersectionObserver | undefined;
    const observe = () => {
      const height = Math.round(topbar?.getBoundingClientRect().height ?? 0) || 48;
      if (observer && height === clearance) return;
      clearance = height;
      observer?.disconnect();
      observer = new IntersectionObserver((entries) => {
        const entry = entries[entries.length - 1];
        if (entry) onVisibilityChange(entry.isIntersecting);
      }, { root: canvas, rootMargin: `-${height}px 0px 0px` });
      observer.observe(search);
    };
    observe();
    const resize = topbar && typeof ResizeObserver !== "undefined" ? new ResizeObserver(observe) : null;
    if (resize && topbar) resize.observe(topbar);
    return () => {
      resize?.disconnect();
      observer?.disconnect();
    };
  }, [canvasRef, searchRef, onVisibilityChange]);
}
