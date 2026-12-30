import { useEffect, useLayoutEffect, useRef, type RefObject } from "react";
import {
  createFolioFallback, createFolioField, createFolioPaletteReader, folioSeed,
  type FolioFrame, type FolioPhase, type QuietRect,
} from "../lib/folioField";

type Reading = { progress: number; phase: FolioPhase; seedKey: string };

export function useFolioMotion(
  canvasRef: RefObject<HTMLCanvasElement | null>,
  titleRef: RefObject<HTMLHeadingElement | null>,
  indexRef: RefObject<HTMLDivElement | null>,
  colophonRef: RefObject<HTMLDivElement | null>,
  { progress, phase, seedKey }: Reading,
) {
  const reading = useRef({ progress, phase, seed: folioSeed(seedKey) });
  const wake = useRef<(() => void) | null>(null);
  useLayoutEffect(() => {
    reading.current = { progress, phase, seed: folioSeed(seedKey) };
    wake.current?.();
  }, [progress, phase, seedKey]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const section = canvas?.parentElement;
    const title = titleRef.current;
    const index = indexRef.current;
    const colophon = colophonRef.current;
    if (!canvas || !section || !title || !index || !colophon) return;
    const webglSheet = canvas;
    let sheet = canvas;
    const surface = section;
    const readPalette = createFolioPaletteReader();
    if (!readPalette) return;

    const reduced = matchMedia("(prefers-reduced-motion: reduce)");
    const forced = matchMedia("(forced-colors: active)");
    let gl: WebGL2RenderingContext | null | undefined;
    let field: ReturnType<typeof createFolioField> | null = null;
    let fallback: ReturnType<typeof createFolioFallback> | null = null;
    let geometry: Pick<FolioFrame, "width" | "height" | "dpr" | "palette" | "quiet"> | null = null;
    let dirty = true;
    let frame: number | null = null;
    let last: number | null = null;
    let time = 2;
    let finale: number | null = null;
    let shown = reading.current.progress;
    let shownSeed = reading.current.seed;
    const pointer = { x: 0.5, y: 0.47, amount: 0, at: 0 };

    function initialize() {
      if (forced.matches) return;
      if (gl === undefined) {
        gl = sheet.getContext("webgl2", { alpha: false, antialias: false, depth: false, stencil: false });
        if (gl === null) {
          const ctx = sheet.getContext("2d", { alpha: false });
          if (ctx) fallback = createFolioFallback(ctx);
        }
      }
      if (gl && !gl.isContextLost() && !field) {
        try {
          field = createFolioField(gl);
        } catch {
          if (gl.isContextLost()) return;
          gl = null;
          webglSheet.removeAttribute("data-ready");
          // A canvas with a WebGL context cannot be reused for 2D rendering.
          const replacement = document.createElement("canvas");
          const ctx = replacement.getContext("2d", { alpha: false });
          if (!ctx) return;
          replacement.className = webglSheet.className;
          replacement.setAttribute("aria-hidden", "true");
          fallback = createFolioFallback(ctx);
          webglSheet.after(replacement);
          sheet = replacement;
        }
      }
    }

    function schedule() {
      if (frame === null && (field || fallback) && !document.hidden && !forced.matches) {
        frame = requestAnimationFrame(tick);
      }
    }

    function refresh() {
      dirty = true;
      schedule();
    }

    function measure() {
      const bounds = sheet.getBoundingClientRect();
      const { width, height } = bounds;
      if (!width || !height) return null;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.round(width * dpr));
      const h = Math.max(1, Math.round(height * dpr));
      if (sheet.width !== w) sheet.width = w;
      if (sheet.height !== h) sheet.height = h;
      const rect = (element: Element): QuietRect => {
        const box = element.getBoundingClientRect();
        return [(box.left + box.width / 2 - bounds.left) / width,
          (box.top + box.height / 2 - bounds.top) / height,
          box.width / (2 * width), box.height / (2 * height)];
      };
      return {
        width, height, dpr, palette: readPalette!(surface),
        quiet: [rect(title!), rect(index!), rect(colophon!)] as const,
      };
    }

    function tick(now: number) {
      frame = null;
      if (document.hidden || forced.matches || gl?.isContextLost()) return;
      if (dirty) {
        geometry = measure();
        dirty = false;
      }
      if (!geometry) { last = null; return; }
      const still = reduced.matches || !field;
      const elapsed = still || last === null ? 0 : Math.max(0, (now - last) / 1000);
      const dt = Math.min(0.05, elapsed);
      last = still ? null : now;
      const { progress: target, phase: livePhase, seed } = reading.current;
      const completing = livePhase === "completing";
      finale = completing ? Math.min(0.9, (finale ?? 0) + elapsed) : null;
      const reveal = completing ? (still ? 0.3 : (finale ?? 0) / 0.9) : 0;
      if (completing || still || seed !== shownSeed) shown = target;
      else shown += (target - shown) * -Math.expm1(-dt * 6);
      shownSeed = seed;
      if (!completing) time += dt;
      const age = pointer.amount ? Math.max(0, (now - pointer.at) / 1000) : 0;
      const amount = completing || still || age > 2.6 ? 0 : pointer.amount;
      const draw = field?.draw ?? fallback;
      if (!draw) return;
      draw({ ...geometry, progress: shown / 100, seed, time, dt, still, reveal,
        pointer: [pointer.x, pointer.y, amount, age] });
      if (!sheet.hasAttribute("data-ready")) sheet.setAttribute("data-ready", "");
      if (!still && (finale === null || finale < 0.9)) schedule();
    }

    function pointerMove(event: PointerEvent) {
      if (!geometry || !field || reduced.matches || event.pointerType === "touch" ||
        reading.current.phase === "completing") return;
      const { left, top, width, height } = sheet.getBoundingClientRect();
      if (!width || !height) return;
      const now = performance.now();
      const x = (event.clientX - left) / width, y = (event.clientY - top) / height;
      const travel = Math.hypot((x - pointer.x) * width, (y - pointer.y) * height);
      if (!pointer.amount || (now - pointer.at > 155 && travel > 13)) {
        Object.assign(pointer, { x, y, amount: 1, at: now });
      }
    }

    function pause() {
      if (frame !== null) cancelAnimationFrame(frame);
      frame = last = null;
      pointer.amount = 0;
    }

    function visibility() {
      pause();
      surface.toggleAttribute("data-folio-paused", document.hidden);
      refresh();
    }

    function preferences() {
      pause();
      if (forced.matches) sheet.removeAttribute("data-ready");
      else if (!field && !fallback) initialize();
      refresh();
    }

    function contextLost(event: Event) {
      if (!gl) return;
      event.preventDefault();
      pause();
      field = null; // The lost context has already invalidated its resources.
      sheet.removeAttribute("data-ready");
    }

    function contextRestored() {
      initialize();
      refresh();
    }

    const size = new ResizeObserver(refresh);
    for (const element of [surface, title, index, colophon]) size.observe(element);
    const appearance = new MutationObserver(refresh);
    appearance.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["data-theme", "data-palette", "data-adaptive-hue", "style"],
    });
    reduced.addEventListener("change", preferences);
    forced.addEventListener("change", preferences);
    document.addEventListener("visibilitychange", visibility);
    window.addEventListener("resize", refresh);
    surface.addEventListener("pointermove", pointerMove, { passive: true });
    webglSheet.addEventListener("webglcontextlost", contextLost);
    webglSheet.addEventListener("webglcontextrestored", contextRestored);
    wake.current = schedule;
    initialize();
    visibility();

    return () => {
      pause();
      wake.current = null;
      field?.dispose();
      sheet.removeAttribute("data-ready");
      if (sheet !== webglSheet) sheet.remove();
      size.disconnect();
      appearance.disconnect();
      reduced.removeEventListener("change", preferences);
      forced.removeEventListener("change", preferences);
      document.removeEventListener("visibilitychange", visibility);
      window.removeEventListener("resize", refresh);
      surface.removeEventListener("pointermove", pointerMove);
      webglSheet.removeEventListener("webglcontextlost", contextLost);
      webglSheet.removeEventListener("webglcontextrestored", contextRestored);
    };
  }, [canvasRef, titleRef, indexRef, colophonRef]);
}
