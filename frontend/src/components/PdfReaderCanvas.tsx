import { isPublicMode } from "../lib/runtime";
import { PopoverSurface } from "./MotionSurfaces";
import { AnimatePresence } from "motion/react";
import { CopyFeedbackButton } from "./CopyFeedbackButton";
import {
  BookPlus,
  ChevronLeft,
  ChevronRight,
  Download,
  Loader2,
  Maximize2,
  MessageSquare,
  RefreshCw,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import {
  getDocument,
  GlobalWorkerOptions,
  type PDFDocumentProxy,
  setLayerDimensions,
  TextLayer,
} from "pdfjs-dist";
import pdfWorkerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import type { ProcessingProgress } from "../hooks/useProcessingProgress";
import { api } from "../lib/api";
import { scrollBehaviorPref } from "../lib/domUtils";
import { isActiveJob, isPaperReady, isPdfGenerationJob } from "../lib/labels";
import {
  deletedPaperIds, PDF_STATE_STORAGE_KEY, pdfReaderMemory,
  type FitMode, type PdfVariant, type SavedPdfReaderState,
} from "../lib/readerMemory";
import type { JobState, PaperDetail } from "../types/api";
import { SegmentedControl } from "./SegmentedControl";

// Configure bundled PDF worker cleanly via Vite `?url` asset import
GlobalWorkerOptions.workerSrc = pdfWorkerUrl;

interface PageDimensions {
  width: number;
  height: number;
}

const PDF_STATE_MAX_ENTRIES = 100;
const PDF_STATE_SAVE_DELAY = 400;
const MANUAL_MIN_SCALE = 0.35;
const MANUAL_MAX_SCALE = 2.6;

function clamp(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}

function readScrollStatus(root: HTMLElement, paperId: string, page: number): PdfScrollStatus {
  const top = root.scrollTop;
  const travel = Math.max(1, root.scrollHeight - root.clientHeight);
  return { paperId, page, scrolled: top >= 72, progress: clamp(Math.round(top * 100 / travel), 0, 100) };
}

function computeFitScale(viewportWidth: number, pageWidth: number): number {
  const avail = Math.max(120, viewportWidth - 40);
  const maxFitScale = pageWidth >= 900 ? 1.35 : 1.25;
  return clamp(Number((avail / Math.max(1, pageWidth)).toFixed(2)), 0.2, maxFitScale);
}

function readAllStoredPdfStates(): Record<string, SavedPdfReaderState> {
  try {
    const raw = localStorage.getItem(PDF_STATE_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as Record<string, unknown>;
    if (!parsed || typeof parsed !== "object") return {};
    const out: Record<string, SavedPdfReaderState> = {};
    for (const [k, v] of Object.entries(parsed)) {
      if (!v || typeof v !== "object") continue;
      const obj = v as Record<string, unknown>;
      const variant: PdfVariant = obj.variant === "origin" ? "origin" : "dual";
      const page =
        typeof obj.page === "number" && Number.isFinite(obj.page) && obj.page >= 1
          ? Math.round(obj.page)
          : 1;
      const pageOffsetRatio =
        typeof obj.pageOffsetRatio === "number" && Number.isFinite(obj.pageOffsetRatio)
          ? clamp(obj.pageOffsetRatio, 0, 0.99)
          : 0;
      const fitMode: FitMode = obj.fitMode === "manual" ? "manual" : "width";
      const manualScale =
        typeof obj.manualScale === "number" && Number.isFinite(obj.manualScale)
          ? clamp(obj.manualScale, MANUAL_MIN_SCALE, MANUAL_MAX_SCALE)
          : undefined;
      const updatedAt =
        typeof obj.updatedAt === "number" && Number.isFinite(obj.updatedAt) ? obj.updatedAt : 0;
      out[k] = { variant, page, pageOffsetRatio, fitMode, manualScale, updatedAt };
    }
    return out;
  } catch {
    return {};
  }
}

function loadSavedPdfState(paperId: string): SavedPdfReaderState | null {
  const mem = pdfReaderMemory.get(paperId);
  if (mem) return mem;
  const all = readAllStoredPdfStates();
  const hit = all[paperId] ?? null;
  if (hit) pdfReaderMemory.set(paperId, hit);
  return hit;
}

function rememberPdfState(paperId: string, next: Omit<SavedPdfReaderState, "updatedAt">): void {
  if (deletedPaperIds.has(paperId)) return;
  pdfReaderMemory.set(paperId, {
    ...next,
    page: Math.max(1, Math.round(next.page)),
    pageOffsetRatio: clamp(next.pageOffsetRatio, 0, 0.99),
    updatedAt: Date.now(),
  });
}

function persistPdfState(paperId: string): void {
  const entry = pdfReaderMemory.get(paperId);
  if (!entry) return;
  try {
    const all = readAllStoredPdfStates();
    all[paperId] = entry;
    const entries = Object.entries(all);
    if (entries.length > PDF_STATE_MAX_ENTRIES) {
      entries.sort((a, b) => (b[1].updatedAt ?? 0) - (a[1].updatedAt ?? 0));
      const trimmed = Object.fromEntries(entries.slice(0, PDF_STATE_MAX_ENTRIES));
      localStorage.setItem(PDF_STATE_STORAGE_KEY, JSON.stringify(trimmed));
    } else {
      localStorage.setItem(PDF_STATE_STORAGE_KEY, JSON.stringify(all));
    }
  } catch {
    // ignore storage quota failures
  }
}

function resolveAvailableVariant(paper: PaperDetail, preferred?: PdfVariant | null): PdfVariant {
  if (preferred === "origin" && paper.has_origin_pdf) return "origin";
  return paper.has_dual_pdf || (!isPublicMode() && canPrepareDualPdf(paper)) ? "dual" : "origin";
}

function canPrepareDualPdf(paper: PaperDetail): boolean {
  return paper.active_mode === "html" && paper.has_origin_pdf && isPaperReady(paper.pipeline_state);
}

interface PdfReaderCanvasProps {
  paper: PaperDetail;
  activeJob: JobState | null;
  processing: ProcessingProgress | null;
  modeSlot: HTMLElement | null;
  onScrollStatus: (status: PdfScrollStatus) => void;
  onFallbackPdf: (paperId: string, automatic: boolean) => Promise<boolean>;
  onAskPdfSelection: (selectedText: string) => void;
  onAddGlossaryTerm: (source: string) => Promise<void>;
  onToast: (kind: "info" | "success" | "error", text: string) => void;
}

export interface PdfScrollStatus {
  paperId: string;
  scrolled: boolean;
  page: number;
  progress: number;
}

interface PdfPageCanvasProps {
  pdfDoc: PDFDocumentProxy;
  variant: PdfVariant;
  pageNumber: number;
  initialFocusPage: number;
  defaultPageSize: PageDimensions;
  scale: number;
  scrollRoot: HTMLDivElement | null;
  registerPageRef: (pageNum: number, el: HTMLDivElement | null) => void;
}

const PDF_SUBMODES: Array<{ value: PdfVariant; label: string }> = [
  { value: "dual", label: "双语版" },
  { value: "origin", label: "原版" },
];

/**
 * Virtualized single PDF page: initializes immediately with real Page-1 dimensions
 * so 50+ page wide spreads never jump during layout, and renders Canvas + TextLayer
 * ONLY inside a sliding window around the viewport.
 */
function PdfPageCanvas({
  pdfDoc,
  variant,
  pageNumber,
  initialFocusPage,
  defaultPageSize,
  scale,
  scrollRoot,
  registerPageRef,
}: PdfPageCanvasProps) {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const textLayerRef = useRef<HTMLDivElement | null>(null);
  const [inWindow, setInWindow] = useState(Math.abs(pageNumber - initialFocusPage) <= 3);
  const [measuredSize, setMeasuredSize] = useState<PageDimensions | null>(null);
  const baseSize = measuredSize ?? defaultPageSize;

  useLayoutEffect(() => {
    registerPageRef(pageNumber, wrapRef.current);
    return () => registerPageRef(pageNumber, null);
  }, [pageNumber, registerPageRef]);

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const io = new IntersectionObserver(
      (entries) => {
        const entry = entries[0];
        if (entry) {
          setInWindow(entry.isIntersecting);
        }
      },
      {
        root: scrollRoot,
        rootMargin: "1200px 0px",
        threshold: 0,
      },
    );
    io.observe(el);
    return () => io.disconnect();
  }, [scrollRoot]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const textDiv = textLayerRef.current;

    if (!inWindow) {
      if (canvas) {
        canvas.width = 0;
        canvas.height = 0;
      }
      if (textDiv) {
        textDiv.innerHTML = "";
      }
      return;
    }

    let cancelled = false;
    let renderTask: { cancel: () => void; promise: Promise<void> } | null = null;
    let textLayer: TextLayer | null = null;

    const renderPage = async () => {
      try {
        const page = await pdfDoc.getPage(pageNumber);
        if (cancelled) return;

        const baseVp = page.getViewport({ scale: 1 });
        setMeasuredSize((prev) =>
          prev && Math.abs(prev.width - baseVp.width) < 0.5 && Math.abs(prev.height - baseVp.height) < 0.5
            ? prev
            : { width: baseVp.width, height: baseVp.height },
        );

        const viewport = page.getViewport({ scale });
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const cssW = Math.floor(viewport.width);
        const cssH = Math.floor(viewport.height);

        const activeCanvas = canvasRef.current;
        if (!activeCanvas) return;
        const ctx = activeCanvas.getContext("2d");
        if (!ctx) return;

        activeCanvas.width = Math.floor(viewport.width * dpr);
        activeCanvas.height = Math.floor(viewport.height * dpr);
        activeCanvas.style.width = `${cssW}px`;
        activeCanvas.style.height = `${cssH}px`;

        const renderViewport = page.getViewport({ scale: scale * dpr });
        renderTask = page.render({
          canvas: activeCanvas,
          canvasContext: ctx,
          viewport: renderViewport,
        });
        await renderTask.promise;
        if (cancelled) return;

        const activeTextDiv = textLayerRef.current;
        if (activeTextDiv) {
          activeTextDiv.innerHTML = "";
          activeTextDiv.style.setProperty("--scale-factor", String(viewport.scale));
          activeTextDiv.style.setProperty("--total-scale-factor", String(viewport.scale));
          setLayerDimensions(activeTextDiv, viewport);
          const textContent = await page.getTextContent();
          if (cancelled) return;
          textLayer = new TextLayer({
            textContentSource: textContent,
            container: activeTextDiv,
            viewport,
          });
          await textLayer.render();
        }
      } catch {
        // Cancellation or partial render on rapid scroll/zoom/variant switch
      }
    };

    void renderPage();

    return () => {
      cancelled = true;
      renderTask?.cancel();
      textLayer?.cancel();
    };
  }, [pdfDoc, pageNumber, scale, inWindow]);

  const cssWidth = Math.floor(baseSize.width * scale);
  const cssHeight = Math.floor(baseSize.height * scale);
  const isDualSpread = variant === "dual" && measuredSize && measuredSize.height > 0
    && measuredSize.width / measuredSize.height >= 1.25;

  return (
    <div
      ref={wrapRef}
      className={`pf-pdf-page-wrap${isDualSpread ? " is-dual-spread" : ""}`}
      data-pdf-page={pageNumber}
      style={{ width: cssWidth, height: cssHeight }}
    >
      <canvas ref={canvasRef} />
      <div ref={textLayerRef} className="textLayer" />
    </div>
  );
}

export function PdfReaderCanvas({
  paper,
  activeJob,
  processing,
  modeSlot,
  onScrollStatus,
  onFallbackPdf,
  onAskPdfSelection,
  onAddGlossaryTerm,
  onToast,
}: PdfReaderCanvasProps) {
  const [initialSaved] = useState(() => loadSavedPdfState(paper.id));
  const initialVariant = resolveAvailableVariant(paper, initialSaved?.variant);

  const [variant, setVariant] = useState<PdfVariant>(initialVariant);
  const [fitMode, setFitMode] = useState<FitMode>(initialSaved?.fitMode ?? "width");
  const [scale, setScale] = useState<number>(initialSaved?.manualScale ?? 1.0);
  const [defaultPageSize, setDefaultPageSize] = useState<PageDimensions>(() =>
    initialVariant === "dual" ? { width: 1224, height: 792 } : { width: 612, height: 792 },
  );
  const [pdfDoc, setPdfDoc] = useState<PDFDocumentProxy | null>(null);
  const [numPages, setNumPages] = useState(0);
  const [currentPage, setCurrentPage] = useState<number>(initialSaved?.page ?? 1);
  const [pageInput, setPageInput] = useState<string>(String(initialSaved?.page ?? 1));
  const [pageInputFocused, setPageInputFocused] = useState(false);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [loadAttempt, setLoadAttempt] = useState(0);
  const [pdfRequest, setPdfRequest] = useState<"idle" | "starting" | "accepted" | "failed">("idle");
  const [showOriginNote, setShowOriginNote] = useState(false);
  const sawPdfJob = useRef(false);
  const [selectionPill, setSelectionPill] = useState<{
    x: number;
    y: number;
    text: string;
  } | null>(null);
  const selectionPillRef = useRef<HTMLDivElement>(null);

  const pageRefs = useRef<Map<number, HTMLDivElement>>(new Map());
  const containerRef = useRef<HTMLDivElement | null>(null);
  const toolbarRef = useRef<HTMLDivElement>(null);
  const [scrollRoot, setScrollRoot] = useState<HTMLDivElement | null>(null);
  const scrollRootRef = useRef<HTMLDivElement | null>(null);
  scrollRootRef.current = scrollRoot;

  useLayoutEffect(() => {
    const toolbar = toolbarRef.current;
    const shell = containerRef.current;
    if (!toolbar || !shell) return;

    // Give the PDF pages and the sibling pinned dock the same clearance when the toolbar wraps.
    const insetTarget = shell.closest<HTMLElement>(".pf-center-pane") ?? shell;
    const updateInset = () => insetTarget.style.setProperty("--pf-pdf-toolbar-height", `${toolbar.offsetHeight}px`);
    updateInset();
    const observer = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(updateInset);
    observer?.observe(toolbar);
    return () => {
      observer?.disconnect();
      insetTarget.style.removeProperty("--pf-pdf-toolbar-height");
    };
  }, []);

  useEffect(() => {
    if (!selectionPill) return;
    const dismiss = () => setSelectionPill(null);
    const onPointerDown = (event: PointerEvent) => {
      if (event.target instanceof Node && !selectionPillRef.current?.contains(event.target)) dismiss();
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented || event.isComposing ||
          document.querySelector("dialog[open], .pf-modal-backdrop")) return;
      event.preventDefault();
      dismiss();
    };
    scrollRoot?.addEventListener("scroll", dismiss, { passive: true });
    document.addEventListener("pointerdown", onPointerDown, true);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      scrollRoot?.removeEventListener("scroll", dismiss);
      document.removeEventListener("pointerdown", onPointerDown, true);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [scrollRoot, selectionPill]);

  // Refs keeping latest state synchronously readable during variant switches & unmounts
  const paperIdRef = useRef(paper.id);
  const variantRef = useRef(variant);
  variantRef.current = variant;
  const fitModeRef = useRef(fitMode);
  fitModeRef.current = fitMode;
  const scaleRef = useRef(scale);
  scaleRef.current = scale;
  const manualScaleRef = useRef<number | undefined>(initialSaved?.manualScale);
  const currentPageRef = useRef(currentPage);
  const pageOffsetRatioRef = useRef<number>(initialSaved?.pageOffsetRatio ?? 0);
  const persistTimerRef = useRef<number | undefined>(undefined);
  const defaultPageSizeRef = useRef<PageDimensions>(defaultPageSize);
  defaultPageSizeRef.current = defaultPageSize;

  // Guard scroll-spy until restored page scroll completes
  const restoringRef = useRef<boolean>(true);
  const pendingRestoreRef = useRef<{
    paperId: string;
    variant: PdfVariant;
    page: number;
    pageOffsetRatio: number;
  } | null>({
    paperId: paper.id,
    variant: initialVariant,
    page: initialSaved?.page ?? 1,
    pageOffsetRatio: initialSaved?.pageOffsetRatio ?? 0,
  });

  // Measure exact current page & intra-page vertical offset ratio inside scrollRoot
  const captureCurrentPosition = useCallback((): { page: number; pageOffsetRatio: number } => {
    const root = scrollRootRef.current;
    if (!root || !root.isConnected || root.clientHeight === 0 || pageRefs.current.size === 0) {
      return { page: currentPageRef.current, pageOffsetRatio: pageOffsetRatioRef.current };
    }
    const inset = pageRefs.current.get(1)?.offsetTop ?? 20;
    const probeY = root.scrollTop + inset + 8;
    let bestPage = currentPageRef.current;
    let bestDist = Number.POSITIVE_INFINITY;
    let bestEl: HTMLDivElement | null = null;

    for (const [pageNum, el] of pageRefs.current.entries()) {
      const top = el.offsetTop;
      const bottom = top + el.clientHeight;
      if (top <= probeY && bottom >= probeY) {
        bestPage = pageNum;
        bestEl = el;
        bestDist = 0;
        break;
      }
      const dist = Math.min(Math.abs(top - probeY), Math.abs(bottom - probeY));
      if (dist < bestDist) {
        bestDist = dist;
        bestPage = pageNum;
        bestEl = el;
      }
    }

    if (!bestEl || bestEl.clientHeight <= 0) {
      return { page: bestPage, pageOffsetRatio: pageOffsetRatioRef.current };
    }
    const ratio = clamp((root.scrollTop + inset - bestEl.offsetTop) / bestEl.clientHeight, 0, 0.99);
    return { page: bestPage, pageOffsetRatio: Number(ratio.toFixed(4)) };
  }, []);

  const flushCurrentState = useCallback(
    (targetPaperId: string, override?: Partial<Omit<SavedPdfReaderState, "updatedAt">>) => {
      const captured = restoringRef.current
        ? { page: currentPageRef.current, pageOffsetRatio: pageOffsetRatioRef.current }
        : captureCurrentPosition();
      const nextFitMode = override?.fitMode ?? fitModeRef.current;
      const nextManualScale =
        override && "manualScale" in override
          ? override.manualScale
          : nextFitMode === "manual"
            ? scaleRef.current
            : manualScaleRef.current;

      rememberPdfState(targetPaperId, {
        variant: override?.variant ?? variantRef.current,
        page: override?.page ?? captured.page,
        pageOffsetRatio: override?.pageOffsetRatio ?? captured.pageOffsetRatio,
        fitMode: nextFitMode,
        manualScale: nextManualScale,
      });
      window.clearTimeout(persistTimerRef.current);
      persistTimerRef.current = undefined;
      persistPdfState(targetPaperId);
    },
    [captureCurrentPosition],
  );

  // Capture any pending scroll frame before the page elements detach on unmount.
  useLayoutEffect(() => {
    const flush = () => flushCurrentState(paperIdRef.current);
    window.addEventListener("pagehide", flush);
    return () => {
      window.removeEventListener("pagehide", flush);
      flush();
    };
  }, [flushCurrentState]);

  // Handle paper switch without losing previous paper's exact scroll state
  useEffect(() => {
    if (paperIdRef.current === paper.id) return;
    flushCurrentState(paperIdRef.current);
    paperIdRef.current = paper.id;

    const saved = loadSavedPdfState(paper.id);
    const nextVariant = resolveAvailableVariant(paper, saved?.variant);
    const nextPage = saved?.page ?? 1;
    const nextOffset = saved?.pageOffsetRatio ?? 0;
    const nextFitMode: FitMode = saved?.fitMode ?? "width";

    restoringRef.current = true;
    manualScaleRef.current = saved?.manualScale;
    currentPageRef.current = nextPage;
    pageOffsetRatioRef.current = nextOffset;
    pendingRestoreRef.current = {
      paperId: paper.id,
      variant: nextVariant,
      page: nextPage,
      pageOffsetRatio: nextOffset,
    };

    setVariant(nextVariant);
    setFitMode(nextFitMode);
    if (nextFitMode === "manual" && saved?.manualScale) {
      setScale(saved.manualScale);
    }
    setCurrentPage(nextPage);
    setPageInput(String(nextPage));
  }, [paper, flushCurrentState]);

  const variantAvailable =
    (variant === "dual" && paper.has_dual_pdf) || (variant === "origin" && paper.has_origin_pdf);

  const pdfUrl = api.pdfUrl(paper.id, variant);
  const downloadUrl = api.pdfDownloadUrl(paper.id, variant);
  const opensPdf = isPublicMode() && downloadUrl === pdfUrl;

  // Switch between 双语版 and 原版 while preserving exact page & intra-page offset!
  const handleSelectVariant = useCallback(
    (nextVariant: PdfVariant) => {
      if (nextVariant === variantRef.current) return;
      const pos = restoringRef.current
        ? { page: currentPageRef.current, pageOffsetRatio: pageOffsetRatioRef.current }
        : captureCurrentPosition();
      currentPageRef.current = pos.page;
      pageOffsetRatioRef.current = pos.pageOffsetRatio;
      restoringRef.current = true;
      pendingRestoreRef.current = {
        paperId: paper.id,
        variant: nextVariant,
        page: pos.page,
        pageOffsetRatio: pos.pageOffsetRatio,
      };
      flushCurrentState(paper.id, {
        variant: nextVariant,
        page: pos.page,
        pageOffsetRatio: pos.pageOffsetRatio,
      });
      setVariant(nextVariant);
    },
    [paper.id, captureCurrentPosition, flushCurrentState],
  );

  // Load PDF document + await real Page-1 dimensions before mounting placeholders
  useEffect(() => {
    setPdfDoc(null);
    setNumPages(0);
    setSelectionPill(null);
    pageRefs.current.clear();

    if (!variantAvailable) {
      setLoading(false);
      setLoadError(null);
      restoringRef.current = false;
      return;
    }

    let cancelled = false;
    let loadedDoc: PDFDocumentProxy | null = null;
    setLoading(true);
    setLoadError(null);
    restoringRef.current = true;

    const loadingTask = getDocument({
      url: pdfUrl, withCredentials: false,
      ...(isPublicMode() ? { disableStream: true, disableAutoFetch: true, rangeChunkSize: 1048576 } : {}),
    });

    loadingTask.promise
      .then(async (doc) => {
        if (cancelled) {
          void doc.cleanup();
          return;
        }
        loadedDoc = doc;

        let realSize: PageDimensions =
          variant === "dual" ? { width: 1224, height: 792 } : { width: 612, height: 792 };
        try {
          const firstPage = await doc.getPage(1);
          if (cancelled) return;
          const vp = firstPage.getViewport({ scale: 1 });
          if (vp.width > 0 && vp.height > 0) {
            realSize = { width: vp.width, height: vp.height };
          }
        } catch {
          // keep fallback dimensions
        }
        if (cancelled) return;

        defaultPageSizeRef.current = realSize;
        setDefaultPageSize(realSize);

        if (fitModeRef.current === "width" && scrollRootRef.current) {
          const nextFitScale = computeFitScale(scrollRootRef.current.clientWidth, realSize.width);
          scaleRef.current = nextFitScale;
          setScale(nextFitScale);
        } else if (manualScaleRef.current) {
          scaleRef.current = manualScaleRef.current;
          setScale(manualScaleRef.current);
        }

        // Ensure pendingRestore exists for this load (even if paper.has_dual_pdf became newly true)
        if (
          !pendingRestoreRef.current ||
          pendingRestoreRef.current.paperId !== paper.id ||
          pendingRestoreRef.current.variant !== variant
        ) {
          const saved = loadSavedPdfState(paper.id);
          pendingRestoreRef.current = {
            paperId: paper.id,
            variant,
            page: saved?.page ?? currentPageRef.current ?? 1,
            pageOffsetRatio: saved?.pageOffsetRatio ?? pageOffsetRatioRef.current ?? 0,
          };
        }

        setPdfDoc(doc);
        setNumPages(doc.numPages);
        setLoading(false);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setPdfDoc(null);
        setNumPages(0);
        setLoading(false);
        restoringRef.current = false;
        setLoadError(err instanceof Error ? err.message : "PDF 加载失败");
      });

    return () => {
      cancelled = true;
      void loadingTask.destroy();
      if (loadedDoc) {
        void loadedDoc.cleanup();
      }
    };
  }, [paper.id, variant, pdfUrl, variantAvailable, loadAttempt]);

  // Restore exact saved (page, pageOffsetRatio) once pages mount with accurate dimensions
  useLayoutEffect(() => {
    const pending = pendingRestoreRef.current;
    if (!pending || !scrollRoot || !pdfDoc || numPages === 0) return;
    if (pending.paperId !== paper.id || pending.variant !== variant) return;

    const targetPage = clamp(pending.page, 1, numPages);
    const targetRatio = clamp(pending.pageOffsetRatio, 0, 0.99);
    let innerRaf = 0;

    const outerRaf = window.requestAnimationFrame(() => {
      const el = pageRefs.current.get(targetPage);
      if (!el || !scrollRoot.isConnected) return;
      const offsetPx = targetRatio * el.clientHeight;
      scrollRoot.scrollTo({
        top: Math.max(0, Math.round(el.offsetTop - (pageRefs.current.get(1)?.offsetTop ?? 20) + offsetPx)),
        behavior: "instant" as ScrollBehavior,
      });
      currentPageRef.current = targetPage;
      pageOffsetRatioRef.current = targetRatio;
      setCurrentPage(targetPage);
      setPageInput(String(targetPage));
      pendingRestoreRef.current = null;
      innerRaf = window.requestAnimationFrame(() => {
        restoringRef.current = false;
        onScrollStatus(readScrollStatus(scrollRoot, paper.id, targetPage));
      });
    });

    return () => {
      window.cancelAnimationFrame(outerRaf);
      if (innerRaf) window.cancelAnimationFrame(innerRaf);
    };
  }, [pdfDoc, numPages, paper.id, variant, scrollRoot, scale, onScrollStatus]);

  // Fit immediately on entry, then wait for sidebar animations or drags to settle.
  useEffect(() => {
    if (!scrollRoot || fitMode !== "width") return;

    const applyFit = () => {
      if (scrollRoot.clientWidth <= 0) return;
      const next = computeFitScale(scrollRoot.clientWidth, defaultPageSizeRef.current.width);
      if (Math.abs(next - scaleRef.current) >= 0.01) {
        // Keep current page anchored cleanly when width changes
        if (!restoringRef.current && pageRefs.current.size > 0) {
          const pos = captureCurrentPosition();
          currentPageRef.current = pos.page;
          pageOffsetRatioRef.current = pos.pageOffsetRatio;
          restoringRef.current = true;
          pendingRestoreRef.current = {
            paperId: paperIdRef.current,
            variant: variantRef.current,
            page: pos.page,
            pageOffsetRatio: pos.pageOffsetRatio,
          };
        }
        scaleRef.current = next;
        setScale(next);
      }
    };

    applyFit();
    if (typeof ResizeObserver === "undefined") return;
    let timer: number | undefined;
    let observedWidth = scrollRoot.clientWidth;
    const ro = new ResizeObserver(() => {
      const width = scrollRoot.clientWidth;
      if (width === observedWidth) return;
      observedWidth = width;
      window.clearTimeout(timer);
      timer = window.setTimeout(applyFit, 130);
    });
    ro.observe(scrollRoot);
    return () => {
      ro.disconnect();
      window.clearTimeout(timer);
    };
  }, [scrollRoot, fitMode, defaultPageSize.width, captureCurrentPosition]);

  useEffect(() => {
    onScrollStatus({ paperId: paper.id, scrolled: false, page: 1, progress: 0 });
  }, [paper.id, onScrollStatus]);

  // rAF scroll-spy + continuous position memory (strictly guarded by restoringRef)
  useEffect(() => {
    if (!scrollRoot || numPages === 0) return;

    let raf = 0;
    const handleScroll = () => {
      raf = 0;
      if (restoringRef.current) return;
      const pos = captureCurrentPosition();
      currentPageRef.current = pos.page;
      pageOffsetRatioRef.current = pos.pageOffsetRatio;
      setCurrentPage((prev) => (prev === pos.page ? prev : pos.page));
      onScrollStatus(readScrollStatus(scrollRoot, paper.id, pos.page));
      rememberPdfState(paper.id, {
        variant: variantRef.current,
        page: pos.page,
        pageOffsetRatio: pos.pageOffsetRatio,
        fitMode: fitModeRef.current,
        manualScale: fitModeRef.current === "manual" ? scaleRef.current : manualScaleRef.current,
      });
      window.clearTimeout(persistTimerRef.current);
      persistTimerRef.current = window.setTimeout(() => {
        persistTimerRef.current = undefined;
        persistPdfState(paper.id);
      }, PDF_STATE_SAVE_DELAY);
    };

    const onScroll = () => {
      if (!raf) raf = window.requestAnimationFrame(handleScroll);
    };

    scrollRoot.addEventListener("scroll", onScroll, { passive: true });
    return () => {
      scrollRoot.removeEventListener("scroll", onScroll);
      if (raf) window.cancelAnimationFrame(raf);
    };
  }, [scrollRoot, numPages, pdfDoc, paper.id, captureCurrentPosition, onScrollStatus]);

  useEffect(() => {
    if (!pageInputFocused) {
      setPageInput(String(currentPage));
    }
  }, [currentPage, pageInputFocused]);

  const registerPageRef = useCallback((pageNum: number, el: HTMLDivElement | null) => {
    if (el) pageRefs.current.set(pageNum, el);
    else pageRefs.current.delete(pageNum);
  }, []);

  const jumpToPage = (target: number) => {
    const clamped = clamp(target, 1, numPages || 1);
    currentPageRef.current = clamped;
    pageOffsetRatioRef.current = 0;
    setCurrentPage(clamped);
    setPageInput(String(clamped));
    const root = scrollRootRef.current;
    const el = pageRefs.current.get(clamped);
    if (root && root.isConnected && el) {
      root.scrollTo({
        top: Math.max(0, Math.round(el.offsetTop - (pageRefs.current.get(1)?.offsetTop ?? 20))),
        behavior: "instant" as ScrollBehavior,
      });
    } else {
      el?.scrollIntoView({ behavior: scrollBehaviorPref(), block: "start" });
    }
    flushCurrentState(paper.id, { page: clamped, pageOffsetRatio: 0 });
  };

  const handleManualZoom = (delta: number) => {
    const next = clamp(
      Number((scaleRef.current + delta).toFixed(2)),
      MANUAL_MIN_SCALE,
      MANUAL_MAX_SCALE,
    );
    fitModeRef.current = "manual";
    manualScaleRef.current = next;
    scaleRef.current = next;
    setFitMode("manual");
    setScale(next);
    flushCurrentState(paper.id, { fitMode: "manual", manualScale: next });
  };

  const handleFitWidth = () => {
    fitModeRef.current = "width";
    setFitMode("width");
    if (scrollRoot) {
      const next = computeFitScale(scrollRoot.clientWidth, defaultPageSizeRef.current.width);
      scaleRef.current = next;
      setScale(next);
    }
    flushCurrentState(paper.id, { fitMode: "width" });
  };

  const handleMouseUp = () => {
    const root = containerRef.current;
    if (!root) return;
    window.setTimeout(() => {
      const sel = window.getSelection();
      if (!sel || sel.isCollapsed || sel.rangeCount === 0) {
        setSelectionPill(null);
        return;
      }
      const text = sel.toString().trim();
      if (!text) {
        setSelectionPill(null);
        return;
      }
      const range = sel.getRangeAt(0);
      if (!root.contains(range.commonAncestorContainer)) {
        setSelectionPill(null);
        return;
      }
      const rect = range.getBoundingClientRect();
      setSelectionPill({
        x: Math.max(130, Math.min(rect.left + rect.width / 2, window.innerWidth - 130)),
        y: Math.max(60, rect.top - 10),
        text,
      });
    }, 10);
  };

  const pdfJob = activeJob?.paper_id === paper.id && isPdfGenerationJob(activeJob) ? activeJob : null;
  const isPdfTranslating = isActiveJob(pdfJob);
  const pdfJobFailed = pdfJob?.status === "failed" || pdfJob?.status === "cancelled" || pdfJob?.status === "interrupted";
  const dualMissing = variant === "dual" && !paper.has_dual_pdf;
  const mayPrepareDual = !isPublicMode() && canPrepareDualPdf(paper) && pdfRequest !== "failed" && !showOriginNote;
  const pdfProgress = processing?.paperId === paper.id ? processing : null;

  useEffect(() => {
    if (isPdfTranslating) sawPdfJob.current = true;
    if (!dualMissing || !mayPrepareDual || isPdfTranslating || pdfJobFailed ||
      sawPdfJob.current || pdfRequest !== "idle") return;
    setPdfRequest("starting");
    void onFallbackPdf(paper.id, true).then(
      (accepted) => setPdfRequest(accepted ? "accepted" : "failed"),
      () => setPdfRequest("failed"),
    );
  }, [dualMissing, mayPrepareDual, isPdfTranslating, pdfJobFailed, pdfRequest, onFallbackPdf, paper.id]);

  useEffect(() => {
    if (!dualMissing || !paper.has_origin_pdf || isPdfTranslating) return;
    const fallBack = () => {
      setShowOriginNote(!isPublicMode());
      handleSelectVariant("origin");
    };
    if (!mayPrepareDual || pdfJobFailed) {
      fallBack();
    } else if (pdfRequest === "accepted" || sawPdfJob.current) {
      // A finished job can clear before the snapshot containing the new PDF arrives.
      const timer = window.setTimeout(fallBack, 2500);
      return () => window.clearTimeout(timer);
    }
  }, [dualMissing, paper.has_origin_pdf, isPdfTranslating, mayPrepareDual, pdfJobFailed, pdfRequest, handleSelectVariant]);

  const initialFocusPage = pendingRestoreRef.current?.page ?? currentPage;

  return (
    <div className="pf-pdf-shell" ref={containerRef} onMouseUp={isPublicMode() ? undefined : handleMouseUp}>
      {modeSlot && createPortal(
        <SegmentedControl
          id="pdf-variant"
          label="PDF 版本"
          tabs
          value={variant}
          onChange={handleSelectVariant}
          options={PDF_SUBMODES.filter(({ value }) => !isPublicMode() ||
            (value === "dual" ? paper.has_dual_pdf : paper.has_origin_pdf)).map((option) => {
            const enabled = option.value === "dual"
              ? paper.has_dual_pdf || mayPrepareDual || variant === "dual"
              : paper.has_origin_pdf;
            return { ...option, disabled: !enabled, title: option.label };
          })}
        />,
        modeSlot,
      )}
      <div className="pf-pdf-toolbar" ref={toolbarRef}>
        {(isPdfTranslating || (showOriginNote && !paper.has_dual_pdf)) && (
          <div className="pf-pdf-toolbar-group pf-pdf-toolbar-status"
            role={isPdfTranslating ? "group" : "status"}
            aria-label={isPdfTranslating ? "正在准备双语 PDF" : undefined}>
            {isPdfTranslating ? (
              <>
                <span className="pf-pulse-dot" aria-hidden="true" />
                <span className="pf-status-pct" role="progressbar" aria-label="双语 PDF 准备进度"
                  aria-valuenow={pdfProgress?.pct ?? 0}>{pdfProgress?.pct ?? 0}%</span>
                {pdfProgress?.compactEta && <span className="pf-status-eta">· {pdfProgress.compactEta}</span>}
              </>
            ) : "当前显示原版"}
          </div>
        )}

        <div className="pf-pdf-toolbar-group" role="group" aria-label="PDF 阅读工具">
          <button
            type="button"
            className="pf-icon-btn"
            disabled={currentPage <= 1}
            onClick={() => jumpToPage(currentPage - 1)}
            title="上一页"
            aria-label="上一页"
          >
            <ChevronLeft size={15} />
          </button>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              const parsed = Number.parseInt(pageInput, 10);
              if (!Number.isNaN(parsed)) jumpToPage(parsed);
            }}
            className="pf-pdf-page-jump"
          >
            <input
              className="pf-input"
              value={pageInput}
              onFocus={() => setPageInputFocused(true)}
              onBlur={() => setPageInputFocused(false)}
              onChange={(e) => setPageInput(e.target.value)}
              aria-label="当前页码"
            />
            <span>/ {numPages || "—"}</span>
          </form>
          <button
            type="button"
            className="pf-icon-btn"
            disabled={currentPage >= numPages}
            onClick={() => jumpToPage(currentPage + 1)}
            title="下一页"
            aria-label="下一页"
          >
            <ChevronRight size={15} />
          </button>

          <span className="pf-floating-divider" />

          <button
            type="button"
            className="pf-icon-btn"
            disabled={scale <= MANUAL_MIN_SCALE}
            onClick={() => handleManualZoom(-0.15)}
            title="缩小"
            aria-label="缩小页面"
          >
            <ZoomOut size={15} />
          </button>
          <span className="pf-pdf-zoom-pct">{Math.round(scale * 100)}%</span>
          <button
            type="button"
            className="pf-icon-btn"
            disabled={scale >= MANUAL_MAX_SCALE}
            onClick={() => handleManualZoom(0.15)}
            title="放大"
            aria-label="放大页面"
          >
            <ZoomIn size={15} />
          </button>
          <button
            type="button"
            className={`pf-btn pf-btn-xs ${fitMode === "width" ? "pf-btn-soft" : "pf-btn-ghost"}`}
            aria-pressed={fitMode === "width"}
            onClick={handleFitWidth}
            title="适应当前视口宽度"
            aria-label="适应当前视口宽度"
          >
            <Maximize2 size={11.5} />
            <span className="pf-pdf-btn-label">适应宽度</span>
          </button>

          {!isPublicMode() && paper.has_dual_pdf && !isPdfTranslating && (
            <button
              type="button"
              className="pf-icon-btn"
              onClick={() => void onFallbackPdf(paper.id, false)}
              title="刷新双语 PDF"
              aria-label="刷新双语 PDF"
            >
              <RefreshCw size={14} />
            </button>
          )}

          {variantAvailable && (
            <a
              href={downloadUrl}
              download={opensPdf ? undefined : `${paper.arxiv_id || paper.id}_${variant}.pdf`}
              target={opensPdf ? "_blank" : undefined} rel={opensPdf ? "noopener noreferrer" : undefined}
              className="pf-btn pf-btn-xs"
              style={{ textDecoration: "none" }}
              title={opensPdf ? "在新标签页打开 PDF" : "下载当前 PDF"}
              aria-label={opensPdf ? "在新标签页打开 PDF" : "下载当前 PDF"}
            >
              <Download size={12} />
              <span className="pf-pdf-btn-label">{opensPdf ? "打开" : "下载"}</span>
            </a>
          )}
        </div>
      </div>

      <div className="pf-pdf-pages" ref={setScrollRoot}>
        {!variantAvailable ? (
          <div className="pf-reader-waiting pf-pdf-waiting" role="status">
            {dualMissing && (mayPrepareDual || isPdfTranslating)
              ? <><span className="pf-filament" aria-hidden="true" />正在准备双语 PDF…</>
              : "暂无可用的 PDF"}
          </div>
        ) : loading ? (
          <div
            style={{
              display: "flex",
              alignItems: "center",
              gap: 8,
              marginTop: 64,
              color: "var(--pf-text-secondary)",
            }}
          >
            <Loader2 size={16} className="pf-spin" color="var(--pf-accent)" />
            <span>正在加载 PDF 页面…</span>
          </div>
        ) : loadError ? (
          <div className="pf-card" style={{ maxWidth: 420, marginTop: 48, padding: 20 }}>
            <div style={{ color: "var(--pf-danger)", fontWeight: 600, marginBottom: 4 }}>
              PDF 加载失败
            </div>
            <div style={{ fontSize: 12.5, color: "var(--pf-text-secondary)" }}>{loadError}</div>
            <button type="button" className="pf-btn pf-btn-soft" style={{ marginTop: 12 }}
              onClick={() => setLoadAttempt((attempt) => attempt + 1)}>
              <RefreshCw size={13} aria-hidden="true" /> 重新加载
            </button>
          </div>
        ) : (
          pdfDoc &&
          Array.from({ length: numPages }, (_, idx) => (
            <PdfPageCanvas
              key={`${paper.id}-${variant}-${idx + 1}`}
              pdfDoc={pdfDoc}
              variant={variant}
              pageNumber={idx + 1}
              initialFocusPage={initialFocusPage}
              defaultPageSize={defaultPageSize}
              scale={scale}
              scrollRoot={scrollRoot}
              registerPageRef={registerPageRef}
            />
          ))
        )}
      </div>

      {/* Text Selection Action Bar */}
      {createPortal(
        <AnimatePresence>
        {!isPublicMode() && selectionPill &&
        <PopoverSurface offsetY={5}
          ref={selectionPillRef}
          className="pf-floating-bar"
          style={{ left: selectionPill.x, top: selectionPill.y }}
          onMouseDown={(e) => e.stopPropagation()}
          onMouseUp={(e) => e.stopPropagation()}
        >
          <button
            type="button"
            className="pf-btn pf-btn-primary pf-btn-xs"
            onClick={() => {
              onAskPdfSelection(selectionPill.text);
              window.getSelection()?.removeAllRanges();
              setSelectionPill(null);
            }}
          >
            <MessageSquare size={11.5} />
            <span>问助手</span>
          </button>
          <button
            type="button"
            className="pf-btn pf-btn-xs"
            onClick={async () => {
              await onAddGlossaryTerm(selectionPill.text);
              window.getSelection()?.removeAllRanges();
              setSelectionPill(null);
            }}
          >
            <BookPlus size={11.5} />
            <span>设为专有名词</span>
          </button>
          <CopyFeedbackButton className="pf-btn pf-btn-xs" size={11.5} text={selectionPill.text}
            onCopied={() => onToast("success", "已复制选中文字")} onCopyError={() => onToast("error", "复制失败")}>
            <span>复制</span>
          </CopyFeedbackButton>
        </PopoverSurface>}
        </AnimatePresence>,
        document.body,
      )}
    </div>
  );
}
