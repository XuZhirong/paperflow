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
    const clearance = getComputedStyle(canvas).getPropertyValue("--pf-topbar-h").trim() || "48px";
    const observer = new IntersectionObserver((entries) => {
      const entry = entries[entries.length - 1];
      if (entry) onVisibilityChange(entry.isIntersecting);
    }, { root: canvas, rootMargin: `-${clearance} 0px 0px` });
    observer.observe(search);
    return () => observer.disconnect();
  }, [canvasRef, searchRef, onVisibilityChange]);
}
