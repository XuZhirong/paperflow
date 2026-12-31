import { communityInputs, lookupCommunity, type CommunityImported } from "./lib/community";
import { getPreviewParams, isPublicMode, readLocalValue, writeLocalValue } from "./lib/runtime";
import { CommunityShareModal } from "./components/CommunityShareModal";
import { LocalDeployModal } from "./components/LocalDeployModal";
import { OnboardingModal } from "./components/OnboardingModal";
import type { CommunityCheckItem } from "./types/community";
import { AnimatePresence, m, useIsPresent } from "motion/react";
import { flushSync } from "react-dom";
import { WorkspaceView } from "./components/MotionSurfaces";
import { prefersReducedMotion } from "./lib/domUtils";
import { fadeVariants, MOTION, usePrefersReducedMotion } from "./lib/motion";
import {
  Loader2,
} from "lucide-react";
import {
  lazy,
  Suspense,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { toast } from "sonner";
import { BatchIngestModal } from "./components/BatchIngestModal";
import { BookmarkletConfirmModal } from "./components/BookmarkletConfirmModal";
import { BrandMark } from "./components/BrandMark";
import { CommandPalette } from "./components/CommandPalette";
import { DeletePaperDialog } from "./components/DeletePaperDialog";
import type { DiscoverScrollState } from "./components/DiscoverCanvas";
import { FocusHud, type FocusFilter } from "./components/FocusHud";
import { HtmlReaderCanvas } from "./components/HtmlReaderCanvas";
import { HomeLibraryCanvas, type LibraryScrollState } from "./components/HomeLibraryCanvas";
import { paperOrgIconUrl } from "./components/PaperCardParts";
import { ReaderTocNav, useReaderTocLayout } from "./components/ReaderTocNav";
import type { PdfScrollStatus } from "./components/PdfReaderCanvas";
import { PinnedVisualDock } from "./components/PinnedVisualDock";
import { RightRail } from "./components/RightRail";
import { ToastHost } from "./components/ToastHost";
import { TopBar } from "./components/TopBar";
import { usePaperSync } from "./hooks/usePaperSync";
import { usePinnedVisuals } from "./hooks/usePinnedVisuals";
import { useProcessingProgress } from "./hooks/useProcessingProgress";
import {
  MIN_RIGHT_WIDTH,
  MOBILE_RAIL_QUERY,
  useRailResize,
} from "./hooks/useRailResize";
import { adaptiveAccent, fallbackAccentHue, sampleEmblemHue } from "./lib/adaptiveAccent";
import {
  api,
  ApiError,
  BUILTIN_DISCOVER_INTERESTS,
  DEFAULT_DISCOVER_VENUES,
  PAPER_INGEST_LIMIT,
  hydrateDiscoverItem,
  mergeDiscoverEnrichmentCache,
  resolveDiscoverLocalStatus,
  type DiscoverEnrichmentCacheEntry,
} from "./lib/api";
import { isEditableTarget, triggerDownload } from "./lib/domUtils";
import { isActiveJob, isLibraryPaperProcessing, isPaperReady, isPipelineRunning, isPrimaryProcessing, splitSectionLabel } from "./lib/labels";
import { isLlmUnconfigured } from "./lib/llmErrors";
import { clearPrimaryProgressKey } from "./lib/progressEta";
import { deletedPaperIds, forgetDeletedPaper } from "./lib/readerMemory";
import { compareLastOpened, paperTimestamp } from "./lib/libraryOrder";
import { isExistingIngest } from "./lib/paperOmni";
import { LIBRARY_SCOPES, LIBRARY_SCOPES_WITH_ARCHIVED, type LibraryScope } from "./lib/homeNavigation";
import type {
  Annotation,
  AnnotationColor,
  AnnotationCreate,
  DiscoverChannel,
  DiscoverCommunitySubsource,
  DiscoverEnrichmentData,
  DiscoverPaperItem,
  DiscoverTier,
  DiscoverVenue,
  DiscoverVenueOption,
  DiscoverWindow,
  FocusBlockItem,
  FocusMapResponse,
  InlineTurn,
  PaperBlock,
  PaperDetail,
  PaperIngestResultItem,
  PaperLayoutHints,
  PaperSort,
  PaperSummary,
  Settings,
  ThemeMode,
} from "./types/api";
import type {
  ChatContextSeed,
  ColorPalette,
  FormulaCardEntry,
  InlineExplainEntry,
  InlineSelectionAnchor,
  HomeTab,
  ReaderViewMode,
  RightRailTab,
} from "./types/ui";

const DEFAULT_SETTINGS: Settings = {
  base_url: "",
  api_key_configured: false,
  api_key_preview: null,
  default_model: "",
  prescan_model: "",
  translate_model: "",
  polish_model: "",
  companion_model: "",
  fallback_model: "",
  paper_concurrency: 2,
  llm_concurrency: 6,
  theme: "system",
  enabled_glossary_categories: ["LLM", "Agent", "Infra", "RecSys", "Custom"],
};

function normalizeSectionLabel(value: string): string {
  return value.normalize("NFKC").toLowerCase().trim()
    .replace(/^(?:section|sec\.?|appendix)\s+/i, "")
    .replace(/^第\s*([a-z\d.]+)\s*[节章节]\s*/i, "$1 ")
    .replace(/^[#\s]+|[\s.:。]+$/g, "")
    .replace(/\s+/g, " ");
}

const SECTION_NUMBER = /^([a-z]\.\d+(?:\.\d+)*|\d+(?:\.\d+)*|[a-z])(?=$|[\s.:、\p{Script=Han}])/u;
const PAPER_SORT_KEY = "pf_paper_sort";
const EMPTY_INLINE_ENTRIES: Record<string, InlineExplainEntry> = {};
type ReadingPosition = Pick<PaperSummary, "reading_status" | "reading_progress" | "last_scroll_anchor">;

function DiscoverRailSurface({ children }: { children: React.ReactNode }) {
  const present = useIsPresent();
  const reduced = usePrefersReducedMotion();
  return <m.div className={`pf-rail-surface${present ? "" : " is-exiting"}`} inert={!present}
    initial={false} animate="animate" exit="exit"
    variants={fadeVariants(MOTION.viewEnter, reduced ? MOTION.reducedFade : MOTION.panelExit)}>
    {children}
  </m.div>;
}

const DiscoverCanvas = lazy(() =>
  import("./components/DiscoverCanvas").then((mod) => ({ default: mod.DiscoverCanvas })),
);
const PdfReaderCanvas = lazy(() =>
  import("./components/PdfReaderCanvas").then((mod) => ({ default: mod.PdfReaderCanvas })),
);
const DiscoverPreviewDrawer = lazy(() =>
  import("./components/DiscoverPreviewDrawer").then((mod) => ({
    default: mod.DiscoverPreviewDrawer,
  })),
);
const SettingsGlossaryModal = lazy(() =>
  import("./components/SettingsGlossaryModal").then((mod) => ({
    default: mod.SettingsGlossaryModal,
  })),
);

function readPref<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    return raw ? (JSON.parse(raw) as T) : fallback;
  } catch {
    return fallback;
  }
}

function writePref(key: string, val: unknown): void {
  try {
    localStorage.setItem(key, JSON.stringify(val));
  } catch {
    // ignore storage quota failures
  }
}

function stripHtmlTags(html: string): string {
  return html.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();
}

function withoutPaper<T>(values: Record<string, T>, paperId: string): Record<string, T> {
  if (!Object.hasOwn(values, paperId)) return values;
  const next = { ...values };
  delete next[paperId];
  return next;
}

export function App() {
  const publicMode = isPublicMode();
  const previewParams = publicMode ? getPreviewParams() : null;
  // Bootstrap & Core Domain State
  const [booting, setBooting] = useState(true);
  const [bootError, setBootError] = useState<string | null>(null);
  const [bootRetrying, setBootRetrying] = useState(false);
  const bootRetryingRef = useRef(false);
  const bookmarkletHandledRef = useRef(false);
  const mountedRef = useRef(true);
  const [clientToken, setClientToken] = useState("");
  const [settings, setSettings] = useState<Settings>(DEFAULT_SETTINGS);
  const [papers, setPapers] = useState<PaperSummary[]>([]);
  const papersRef = useRef(papers);
  papersRef.current = papers;
  // Capture the incoming link before bootstrap removes the bookmarklet credentials.
  const [initialBookmarklet] = useState(() => {
    const params = new URLSearchParams(window.location.search);
    return {
      paperId: params.get("paper")?.trim() ?? null,
      openUrl: !publicMode && params.get("open")?.trim() || null,
      urlToken: !publicMode && params.get("token")?.trim() || null,
      openTitle: !publicMode && params.get("title")?.trim() || null,
    };
  });
  const [selectedPaperId, setSelectedPaperId] = useState<string | null>(null);
  const [recentPaperIds, setRecentPaperIds] = useState<string[]>([]);
  const beforeBootstrapLocation = useRef<{ paperId: string | null; homeTab: HomeTab }>({
    paperId: initialBookmarklet.paperId, homeTab: "library",
  });
  const libraryReadyRef = useRef(false);
  const locationLookupRef = useRef<AbortController | null>(null);
  const [paperSort, setPaperSort] = useState<PaperSort>(() => {
    const saved = readPref<unknown>(PAPER_SORT_KEY, null);
    return saved === "last_read" || saved === "rating" || saved === "year" ? saved : "recent";
  });
  const sortRef = useRef(paperSort);
  const openedAtByPaper = useRef(new Map<string, { timestamp: string }>());
  const libraryReqRef = useRef(0);
  const cardMetaRequested = useRef(new Set<string>());
  const ratingRequests = useRef(new Set<string>());
  const referenceIngests = useRef(new Map<string, Promise<{ paperId: string | null; existed: boolean }>>());
  const [savingRatings, setSavingRatings] = useState<Record<string, number | null>>({});

  // Workbench Layout & Reading Preferences — Right Rail defaults collapsed for a spacious canvas
  const [palette, setPalette] = useState<ColorPalette>(() => {
    const stored = readPref<unknown>("pf_palette", null);
    return stored === "slate" || stored === "adaptive" ? stored : "paper";
  });
  const sampledEmblemHues = useRef(new Map<string, number | null>());
  const [accentRevision, refreshAccent] = useState(0);
  const [mobileRails, setMobileRails] = useState(() => window.matchMedia(MOBILE_RAIL_QUERY).matches);
  const [homeTab, setHomeTab] = useState<HomeTab>("library");
  const isHome = selectedPaperId === null;
  const isDiscover = !publicMode && isHome && homeTab === "discover";
  const [libraryScrollState, setLibraryScrollState] = useState<LibraryScrollState>("top");
  const [libraryOmniVisible, setLibraryOmniVisible] = useState(true);
  const [scopeFilter, setScopeFilter] = useState<LibraryScope>("all");
  const libraryOmniInput = useRef<HTMLTextAreaElement>(null);
  const [libraryTopRequest, setLibraryTopRequest] = useState(0);
  const [libraryFocalPaper, setLibraryFocalPaper] = useState<PaperSummary | null>(null);
  const libraryFocalScrolling = useRef(false);
  const adaptiveHueDeferred = useRef(false);
  const onLibraryFocalScrollChange = useCallback((scrolling: boolean) => {
    libraryFocalScrolling.current = scrolling;
    if (!scrolling && adaptiveHueDeferred.current) refreshAccent((revision) => revision + 1);
  }, []);
  const adaptiveProperties = useRef<string[]>([]);
  const [libraryRevision, setLibraryRevision] = useState(0);
  const [centerPane, setCenterPane] = useState<HTMLElement | null>(null);
  const { tocDocked, tocOpen, setTocOpen } = useReaderTocLayout(centerPane);
  const tocButtonRef = useRef<HTMLButtonElement>(null);

  // Discover Plaza State (decoupled from reading RightRail state)
  const [discoverChannel, setDiscoverChannel] = useState<DiscoverChannel>("all");
  const [discoverChannelSelectRequest, setDiscoverChannelSelectRequest] = useState(0);
  const [discoverRemoteSearchActive, setDiscoverRemoteSearchActive] = useState(false);
  const [discoverInitialSearch, setDiscoverInitialSearch] = useState<string>();
  const [discoverCommunitySubsource, setDiscoverCommunitySubsource] = useState<DiscoverCommunitySubsource>("all");
  const [discoverWindow, setDiscoverWindow] = useState<DiscoverWindow>("7d");
  const [discoverVenue, setDiscoverVenue] = useState<DiscoverVenue>("ICLR");
  const [discoverVenueYear, setDiscoverVenueYear] = useState<number>(2026);
  const [discoverTier, setDiscoverTier] = useState<DiscoverTier>("all");
  const [discoverVenues, setDiscoverVenues] = useState<DiscoverVenueOption[]>(DEFAULT_DISCOVER_VENUES);
  const [discoverInterests, setDiscoverInterests] = useState<string[]>([]);
  const [discoverProfileHash, setDiscoverProfileHash] = useState<string>("");
  const discoverProfileHashRef = useRef(discoverProfileHash);
  discoverProfileHashRef.current = discoverProfileHash;
  const [discoverLlmAvailable, setDiscoverLlmAvailable] = useState<boolean>(true);
  const [discoverSavingInterests, setDiscoverSavingInterests] = useState<boolean>(false);
  const [discoverActiveInterest, setDiscoverActiveInterest] = useState<string | null>(null);
  const [discoverEnrichmentByKey, setDiscoverEnrichmentByKey] = useState<
    Record<string, DiscoverEnrichmentCacheEntry>
  >({});
  const [discoverPreviewItem, setDiscoverPreviewItem] = useState<DiscoverPaperItem | null>(null);
  const [discoverPreviewProfileHash, setDiscoverPreviewProfileHash] = useState<string>("");
  const [discoverScrollState, setDiscoverScrollState] = useState<DiscoverScrollState>("top");
  const [discoverSearchVisible, setDiscoverSearchVisible] = useState(true);
  const discoverSearchInput = useRef<HTMLInputElement>(null);
  const [discoverTopRequest, setDiscoverTopRequest] = useState(0);
  const [discoverImportingKeys, setDiscoverImportingKeys] = useState<ReadonlySet<string>>(
    () => new Set(),
  );
  const [importedKeyToPaperId, setImportedKeyToPaperId] = useState<Record<string, string>>({});
  const discoverImportingRef = useRef<Set<string>>(new Set());
  const lastDiscoverPreviewRef = useRef<DiscoverPaperItem | null>(null);

  const [rightCollapsed, setRightCollapsed] = useState(true);
  const effectiveRightCollapsed = isHome ? !(homeTab === "discover" && discoverPreviewItem) : rightCollapsed;
  const { rightWidth, maxRightWidth, startRailResize, resetRailWidth, resizeRailWithKey } =
    useRailResize(effectiveRightCollapsed || mobileRails);
  const [rightBadgeDot, setRightBadgeDot] = useState(false);
  const [rightTab, setRightTab] = useState<RightRailTab>("overview");
  const [viewMode, setViewMode] = useState<ReaderViewMode>("interleaved");
  const [unveilingPaperId, setUnveilingPaperId] = useState<string | null>(null);
  const [fontSize, setFontSize] = useState<number>(() => {
    const v3 = readPref<number | null>("pf_font_size_v3", null);
    if (typeof v3 === "number" && v3 >= 13 && v3 <= 20) return Math.max(14, v3);
    const v2 = readPref<number | null>("pf_font_size_v2", null);
    if (typeof v2 === "number" && v2 !== 15 && v2 >= 13 && v2 <= 20) {
      return Math.max(14, v2);
    }
    return 16;
  });
  const [liveReadingProgress, setLiveReadingProgress] = useState<number | null>(null);
  const pendingReadingSaves = useRef(new Map<string, Promise<void>>());
  const savedReadingPositions = useRef(new Map<string, { revision: number; position: ReadingPosition }>());
  const readingRevision = useRef(0);
  const [readerScrolled, setReaderScrolled] = useState<boolean>(false);
  const [pdfScroll, setPdfScroll] = useState<PdfScrollStatus | null>(null);
  const [pdfModeSlot, setPdfModeSlot] = useState<HTMLDivElement | null>(null);
  const [systemDark, setSystemDark] = useState<boolean>(() =>
    typeof window !== "undefined"
      ? window.matchMedia("(prefers-color-scheme: dark)").matches
      : false,
  );

  // Interactive Reader State
  const [activeTocSectionId, setActiveTocSectionId] = useState<string | null>(null);
  const [jumpRequest, setJumpRequest] = useState<{ blockId: string; nonce: number } | null>(null);
  const [unanchoredIds, setUnanchoredIds] = useState<Set<string>>(new Set());
  const [relocatedNotes, setRelocatedNotes] = useState<ReadonlyMap<string, string>>(new Map());
  const handleAnnotationAnchors = useCallback((ids: Set<string>, relocated?: Map<string, string>) => {
    setUnanchoredIds(ids);
    setRelocatedNotes(relocated ?? new Map());
  }, []);
  const [retranslatingBlockIds, setRetranslatingBlockIds] = useState<Set<string>>(new Set());
  const [chatSeed, setChatSeed] = useState<ChatContextSeed | null>(null);
  const [formulaCardsByPaper, setFormulaCardsByPaper] = useState<
    Record<string, FormulaCardEntry[]>
  >({});
  const [formulaLoading, setFormulaLoading] = useState(false);

  // AI-Native State: In-Situ Inline Explain, Smart Focus Spotlight, Method Diagram Trigger
  const [inlineByPaper, setInlineByPaper] = useState<
    Record<string, Record<string, InlineExplainEntry>>
  >({});
  const [focusByPaper, setFocusByPaper] = useState<Record<string, FocusMapResponse>>({});
  const [focusActive, setFocusActive] = useState(false);
  const [focusFilter, setFocusFilter] = useState<FocusFilter>("all");
  const [focusLoading, setFocusLoading] = useState(false);
  const [currentFocusBlockId, setCurrentFocusBlockId] = useState<string | null>(null);
  const [diagramRefreshKey, setDiagramRefreshKey] = useState(0);
  const [layoutHintsByPaper, setLayoutHintsByPaper] = useState<Record<string, PaperLayoutHints>>(
    {},
  );

  // Lightbox & Center Pane Layout Tracking (Zero Overlap + Strict Shortcut Blocking)
  const [rightRailModalOpen, setRightRailModalOpen] = useState(false);
  const [visualLightboxOpen, setVisualLightboxOpen] = useState(false);

  // Modals & Overlays
  const [commandPalette, setCommandPalette] = useState<{ question?: string } | null>(null);
  const cmdkOpen = commandPalette !== null;
  const [ingestOpen, setIngestOpen] = useState(false);
  const [localDeployOpen, setLocalDeployOpen] = useState(false);
  const [sharePaper, setSharePaper] = useState<PaperSummary | null>(null);
  const [onboardingOpen, setOnboardingOpen] = useState(false);
  const [discoverCommunityHit, setDiscoverCommunityHit] = useState<{ key: string; hit: CommunityCheckItem } | null>(null);
  const discoverCommunityCheck = useRef(new Set<string>());
  const dropInProgress = useRef(false);
  const [deletePaperTarget, setDeletePaperTarget] = useState<PaperSummary | null>(null);
  const [pendingPaperActions, setPendingPaperActions] = useState<ReadonlySet<string>>(() => new Set());
  const pendingPaperActionsRef = useRef(new Set<string>());
  const [settingsModal, setSettingsModal] = useState<{
    open: boolean;
    tab: "settings" | "glossary";
    section?: "community";
  }>({ open: false, tab: "settings" });
  const [bookmarkletConfirm, setBookmarkletConfirm] = useState<{
    url: string;
    title: string | null;
    submitting: boolean;
  } | null>(null);

  const pendingJumpRef = useRef<{ paperId: string; blockId: string } | null>(null);
  const lastPaperIdForModeRef = useRef<string | null>(null);
  const autoSwitchedToPdfRef = useRef(false);
  const prevOverviewKeyRef = useRef<string | null>(null);
  const rightCollapsedRef = useRef(rightCollapsed);
  rightCollapsedRef.current = rightCollapsed;
  const inlineByPaperRef = useRef(inlineByPaper);
  inlineByPaperRef.current = inlineByPaper;
  const autoAppliedPolishIdsRef = useRef<Set<string>>(new Set());
  const inlineSeqRef = useRef(0);
  const focusReqIdRef = useRef(0);
  const formulaReqIdRef = useRef(0);
  const formulaRequestPaperIdRef = useRef<string | null>(null);
  const focusPrefetchRef = useRef<AbortController | null>(null);
  const activePaperIdRef = useRef<string | null>(selectedPaperId);
  activePaperIdRef.current = selectedPaperId;
  const readerLockedRef = useRef(false);
  const librarySnapshotRef = useRef(new Map<string, PaperSummary["pipeline_state"]>());
  const completionTimers = useRef(new Map<string, number>());
  const [justCompletedPaperIds, setJustCompletedPaperIds] = useState<ReadonlySet<string>>(() => new Set());
  const autoPdfRequests = useRef(new Map<string, Promise<boolean>>());

  const resetFormulaRequest = useCallback(() => {
    formulaReqIdRef.current += 1;
    formulaRequestPaperIdRef.current = null;
    setFormulaLoading(false);
  }, []);

  useLayoutEffect(resetFormulaRequest, [selectedPaperId, resetFormulaRequest]);

  const handleViewModeChange = useCallback((mode: ReaderViewMode) => {
    if (readerLockedRef.current) return;
    if (publicMode && mode === "pdf") {
      const selected = papersRef.current.find((item) => item.id === activePaperIdRef.current);
      if (!selected?.has_origin_pdf && !selected?.has_dual_pdf) return;
    }
    autoSwitchedToPdfRef.current = false;
    setViewMode(mode);
  }, [publicMode]);

  useEffect(() => {
    const timers = completionTimers.current;
    return () => {
      for (const timer of timers.values()) window.clearTimeout(timer);
      timers.clear();
    };
  }, []);

  useEffect(() => {
    const query = window.matchMedia(MOBILE_RAIL_QUERY);
    const update = () => setMobileRails(query.matches);
    query.addEventListener("change", update);
    return () => query.removeEventListener("change", update);
  }, []);

  const openRightRail = useCallback((tab?: RightRailTab) => {
    if (tab) setRightTab(publicMode && tab === "chat" ? "overview" : tab);
    setRightCollapsed(false);
    setRightBadgeDot(false);
    if (!tocDocked) setTocOpen(false);
  }, [publicMode, tocDocked, setTocOpen]);

  const toggleRightRail = useCallback(() => {
    if (rightCollapsedRef.current) openRightRail();
    else setRightCollapsed(true);
  }, [openRightRail]);

  const pushToast = useCallback((kind: "info" | "success" | "error", text: string) => {
    toast[kind](text, { id: text });
  }, []);

  // Floating Pinned Visual Dock — Extracted Hook with Sub-Reference Pin Keys
  const {
    currentPaperPinned,
    pinnedKeys,
    pinnedBlockIds,
    pinnedDockExpanded,
    setPinnedDockExpanded,
    activePinnedId,
    setActivePinnedId,
    pinnedLightboxOpen,
    setPinnedLightboxOpen,
    togglePinVisual: handleTogglePinVisual,
    unpinVisual: handleUnpinVisual,
    clearPaperVisuals,
  } = usePinnedVisuals(selectedPaperId, pushToast);

  const resetReaderTransientState = useCallback(() => {
    pendingJumpRef.current = null;
    lastPaperIdForModeRef.current = null;
    autoSwitchedToPdfRef.current = false;
    focusReqIdRef.current += 1;
    focusPrefetchRef.current?.abort();
    setRightCollapsed(true);
    setRightBadgeDot(false);
    setRightTab("overview");
    setTocOpen(null);
    setViewMode("interleaved");
    setUnveilingPaperId(null);
    setFocusActive(false);
    setFocusFilter("all");
    setFocusLoading(false);
    setCurrentFocusBlockId(null);
    setJumpRequest(null);
    setActiveTocSectionId(null);
    setLiveReadingProgress(null);
    setReaderScrolled(false);
    setPdfScroll(null);
    setChatSeed(null);
    setUnanchoredIds(new Set());
    setRelocatedNotes(new Map());
    setVisualLightboxOpen(false);
    setPinnedLightboxOpen(false);
    setRightRailModalOpen(false);
  }, [setTocOpen, setPinnedLightboxOpen]);

  const navigatePaper = useCallback((
    paperId: string | null,
    mode: "push" | "replace" | "pop",
    nextHomeTab: HomeTab = "library",
  ) => {
    locationLookupRef.current?.abort();
    locationLookupRef.current = null;
    resetReaderTransientState();
    if (paperId && activePaperIdRef.current !== paperId) {
      const openedAt = new Date().toISOString();
      const entry = { timestamp: openedAt };
      openedAtByPaper.current.set(paperId, entry);
      setPapers((current) => current.map((item) => item.id === paperId ? { ...item, last_opened_at: openedAt } : item));
      void api.updatePaper(paperId, { mark_opened: true }).then(({ last_opened_at }) => {
        if (!last_opened_at || openedAtByPaper.current.get(paperId) !== entry) return;
        entry.timestamp = last_opened_at;
        setPapers((current) => current.map((item) => item.id === paperId &&
          (item.last_opened_at === openedAt || paperTimestamp(item.last_opened_at) < paperTimestamp(last_opened_at))
          ? { ...item, last_opened_at } : item));
      }).catch(() => { /* Keep the local resume shortcut on transient save failures. */ });
    }
    activePaperIdRef.current = paperId;
    setSelectedPaperId(paperId);
    setHomeTab(publicMode ? "library" : nextHomeTab);
    if (nextHomeTab === "library") setDiscoverInitialSearch(undefined);
    setDiscoverPreviewItem(null);
    setDiscoverCommunityHit(null);
    if (paperId) {
      setRecentPaperIds((previous) => [paperId, ...previous.filter((id) => id !== paperId)].slice(0, 8));
    }

    if (mode === "pop") return;
    const url = new URL(window.location.href);
    if (paperId) url.searchParams.set("paper", paperId);
    else url.searchParams.delete("paper");
    const dest = !publicMode && !paperId && mode === "replace" ? "/" : url.pathname + url.search + url.hash;
    const state = { ...window.history.state, homeTab: publicMode ? "library" : nextHomeTab };
    if (mode === "push" && dest !== window.location.pathname + window.location.search + window.location.hash) {
      window.history.pushState(state, "", dest);
    } else {
      window.history.replaceState(state, "", dest);
    }
  }, [publicMode, resetReaderTransientState]);

  const restorePaperLocation = useCallback(async (
    paperId: string | null,
    nextHomeTab: HomeTab,
    knownPapers: readonly PaperSummary[],
  ) => {
    locationLookupRef.current?.abort();
    locationLookupRef.current = null;
    if (paperId === null) {
      navigatePaper(null, "pop", nextHomeTab);
      return;
    }
    if (!paperId || deletedPaperIds.has(paperId)) {
      navigatePaper(null, "replace");
      return;
    }
    if (!knownPapers.some((item) => item.id === paperId)) {
      if (publicMode) {
        navigatePaper(null, "replace");
        return;
      }
      // The listing is capped. Check the paper itself before discarding an unfamiliar deep link.
      const lookup = new AbortController();
      locationLookupRef.current = lookup;
      try {
        await api.getPaperState(paperId, lookup.signal);
      } catch (error) {
        if (lookup.signal.aborted) return;
        if (error instanceof ApiError && (error.status === 404 || error.status === 410)) {
          navigatePaper(null, "replace");
          return;
        }
        // Keep the URL on a transient failure so the reader can offer a retry.
      }
      if (lookup.signal.aborted) return;
      if (deletedPaperIds.has(paperId)) {
        navigatePaper(null, "replace");
        return;
      }
    }
    navigatePaper(paperId, "pop");
  }, [navigatePaper, publicMode]);

  useEffect(() => {
    const onPopState = (event: PopStateEvent) => {
      const params = new URLSearchParams(window.location.search);
      const paperId = params.get("paper")?.trim() ?? null;
      const nextHomeTab = !publicMode && event.state?.homeTab === "discover" ? "discover" : "library";
      if (!libraryReadyRef.current) {
        beforeBootstrapLocation.current = { paperId, homeTab: nextHomeTab };
        return;
      }
      void restorePaperLocation(paperId, nextHomeTab, papersRef.current);
    };
    window.addEventListener("popstate", onPopState);
    return () => {
      window.removeEventListener("popstate", onPopState);
      locationLookupRef.current?.abort();
    };
  }, [publicMode, restorePaperLocation]);

  const handleOpenLibrary = useCallback(() => {
    navigatePaper(null, "push");
    setLibraryTopRequest((request) => request + 1);
  }, [navigatePaper]);

  const handleHomeTabChange = useCallback((tab: HomeTab) => {
    if (publicMode && tab !== "library") return;
    setHomeTab(tab);
    if (tab === "library") {
      setDiscoverPreviewItem(null);
      setDiscoverInitialSearch(undefined);
    }
    window.history.replaceState({ ...window.history.state, homeTab: tab }, "");
  }, [publicMode]);

  const handleSearchDiscover = useCallback((query: string) => {
    setDiscoverInitialSearch(query);
    setDiscoverActiveInterest(null);
    handleHomeTabChange("discover");
  }, [handleHomeTabChange]);

  const handleDiscoverChannelSelect = useCallback((channel: DiscoverChannel) => {
    setDiscoverInitialSearch(undefined);
    setDiscoverChannel(channel);
    setDiscoverChannelSelectRequest((request) => request + 1);
  }, []);

  const focusDiscoverSearch = useCallback(() => {
    const input = discoverSearchInput.current;
    if (!input) return;
    input.focus({ preventScroll: true });
    setDiscoverTopRequest((request) => request + 1);
  }, []);

  const handleSelectPaper = useCallback((paperId: string, jumpBlockId?: string | null) => {
    if (deletedPaperIds.has(paperId)) return;
    const alreadyOpen = activePaperIdRef.current === paperId;
    if (!alreadyOpen) navigatePaper(paperId, "push");
    if (jumpBlockId) {
      setViewMode("interleaved");
      if (alreadyOpen) setJumpRequest({ blockId: jumpBlockId, nonce: Date.now() });
      else pendingJumpRef.current = { paperId, blockId: jumpBlockId };
    }
  }, [navigatePaper]);

  const handlePdfScroll = useCallback((status: PdfScrollStatus) => {
    setPdfScroll((previous) => previous?.paperId === status.paperId &&
      previous.page === status.page && previous.progress === status.progress &&
      previous.scrolled === status.scrolled ? previous : status);
  }, []);

  const withLatestOpen = useCallback((item: PaperSummary): PaperSummary => {
    const local = openedAtByPaper.current.get(item.id)?.timestamp;
    return local && paperTimestamp(local) > paperTimestamp(item.last_opened_at)
      ? { ...item, last_opened_at: local } : item;
  }, []);

  const captureReadingPosition = useCallback(() => {
    // A GET started before a save was acknowledged can return an older position.
    const revision = readingRevision.current;
    return <T extends PaperSummary,>(item: T): T => {
      const saved = savedReadingPositions.current.get(item.id);
      return saved && saved.revision > revision ? { ...item, ...saved.position } : item;
    };
  }, []);

  const refreshLibrary = useCallback(async () => {
    const requestId = ++libraryReqRef.current;
    const reconcilePosition = captureReadingPosition();
    try {
      const listedPapers = await api.listPapers({ sort: sortRef.current });
      if (requestId !== libraryReqRef.current) return;
      const paperList = listedPapers.filter((item) => !deletedPaperIds.has(item.id)).map(reconcilePosition).map(withLatestOpen);
      const previous = librarySnapshotRef.current;
      librarySnapshotRef.current = new Map(paperList.map((item) => [item.id, item.pipeline_state]));
      if (previous.size > 0) {
        const readyIds = paperList.filter((item) =>
          item.id !== activePaperIdRef.current && isPaperReady(item.pipeline_state) &&
          isPipelineRunning(previous.get(item.id))).map((item) => item.id);
        if (readyIds.length) {
          setJustCompletedPaperIds((ids) => new Set([...ids, ...readyIds]));
          for (const id of readyIds) {
            window.clearTimeout(completionTimers.current.get(id));
            completionTimers.current.set(id, window.setTimeout(() => {
              completionTimers.current.delete(id);
              setJustCompletedPaperIds((ids) => new Set([...ids].filter((value) => value !== id)));
            }, 4000));
          }
        }
      }
      setPapers(paperList);
      return paperList;
    } catch {
      // ignore transient errors during refresh
    }
  }, [captureReadingPosition, withLatestOpen]);

  const handlePaperSort = useCallback((sort: PaperSort) => {
    if (sortRef.current === sort) return;
    sortRef.current = sort;
    setPaperSort(sort);
    void refreshLibrary();
  }, [refreshLibrary]);

  const handlePaperUpdatedFromSync = useCallback((detail: PaperDetail) => {
    setPapers((prev) => {
      if (deletedPaperIds.has(detail.id)) return prev;
      const idx = prev.findIndex((p) => p.id === detail.id);
      if (idx === -1) return [withLatestOpen(detail), ...prev];
      const next = prev.slice();
      next[idx] = withLatestOpen({ ...prev[idx], ...detail });
      return next;
    });
  }, [withLatestOpen]);

  const handleLayoutReadyFromSync = useCallback((readyPaperId: string) => {
    api
      .getPaperLayout(readyPaperId)
      .then((hints) => {
        if (deletedPaperIds.has(readyPaperId)) return;
        setLayoutHintsByPaper((prev) => ({ ...prev, [readyPaperId]: hints }));
      })
      .catch(() => {
        // ignore transient fetch errors
      });
  }, []);

  const prefetchFocus = useCallback((targetPaperId: string) => {
    if (activePaperIdRef.current !== targetPaperId) return;
    focusPrefetchRef.current?.abort();
    const controller = new AbortController();
    focusPrefetchRef.current = controller;
    void api.getFocusMap(targetPaperId, controller.signal).then((map) => {
      if (
        controller.signal.aborted || activePaperIdRef.current !== targetPaperId ||
        map.paper_id !== targetPaperId || !map.items.length
      ) return;
      setFocusByPaper((prev) => {
        const cached = prev[targetPaperId];
        if (cached && Date.parse(cached.generated_at) > Date.parse(map.generated_at)) return prev;
        return { ...prev, [targetPaperId]: map };
      });
    }).catch(() => {
      // Cache misses and transient errors leave the manual generation path available.
    });
  }, []);

  // DB-First Authoritative Paper State + SSE Sync
  const {
    loading: paperLoading,
    error: paperError,
    paper: syncedPaper,
    activeJob,
    blocks,
    annotations,
    refreshState,
    setPaper,
    setAnnotations,
    replaceSingleBlock,
  } = usePaperSync({
    paperId: selectedPaperId,
    captureReadingPosition,
    onPaperUpdated: handlePaperUpdatedFromSync,
    onLayoutReady: handleLayoutReadyFromSync,
    onFocusReady: prefetchFocus,
    onDiagramReady: () => setDiagramRefreshKey((key) => key + 1),
    onBlogReady: () => {
      if (rightCollapsedRef.current) setRightBadgeDot(true);
    },
    onToast: pushToast,
  });

  const paper = syncedPaper?.id === selectedPaperId ? syncedPaper : null;
  const paperForActions = paper ?? papers.find((item) => item.id === selectedPaperId);
  const canCancelCurrentJob = isPipelineRunning(paperForActions?.pipeline_state) ||
    (activeJob?.paper_id === selectedPaperId && isActiveJob(activeJob)) ||
    (!paper && typeof paperForActions?.job_progress === "number");
  const primaryProcessing = Boolean(paper && isPrimaryProcessing(paper, activeJob));
  const readingPaperId = paper?.id;
  const readerUnveiling = unveilingPaperId !== null && unveilingPaperId === readingPaperId;
  const readerChromeProcessing = primaryProcessing || readerUnveiling;
  const readerLocked = Boolean(paper && (readerChromeProcessing || !isPaperReady(paper.pipeline_state)));
  readerLockedRef.current = readerLocked;
  const canToggleToc = Boolean(paper?.toc.length && viewMode === "interleaved" && !readerLocked && !primaryProcessing);
  const toggleToc = useCallback(() => {
    if (!canToggleToc) return;
    if (!tocOpen && mobileRails) setRightCollapsed(true);
    setTocOpen(!tocOpen);
  }, [canToggleToc, tocOpen, mobileRails, setTocOpen]);

  const closeTocDrawer = useCallback(() => {
    setTocOpen(false);
    tocButtonRef.current?.focus({ preventScroll: true });
  }, [setTocOpen]);

  useEffect(() => {
    if (!canToggleToc && !tocDocked && tocOpen) setTocOpen(null);
  }, [canToggleToc, tocDocked, tocOpen, setTocOpen]);

  const handleUnveilingChange = useCallback((unveiling: boolean) => {
    if (!readingPaperId) return;
    setUnveilingPaperId((current) => {
      if (unveiling) return readingPaperId;
      // An outgoing reader can only clear its own unveil.
      return current === readingPaperId ? null : current;
    });
  }, [readingPaperId]);
  const readingProgress = paper ? liveReadingProgress ?? paper.reading_progress : 0;
  const activeHeading = useMemo(() => {
    if (!activeTocSectionId) return { number: "", title: "" };
    const section = paper?.toc.find((item) => item.section_id === activeTocSectionId);
    const title = section?.title_zh || section?.title_en ||
      blocks.find((block) => block.section_id === activeTocSectionId && block.section_title)?.section_title || "";
    const heading = splitSectionLabel(title);
    return { ...heading, number: heading.number || splitSectionLabel(section?.title_en ?? "").number };
  }, [paper?.toc, activeTocSectionId, blocks]);
  const activeSectionTitle = activeHeading.number
    ? `§${activeHeading.number}${activeHeading.title ? ` ${activeHeading.title}` : ""}`
    : activeHeading.title || null;
  const handleReadingProgressChange = useCallback((progress: number) => {
    if (!readingPaperId || activePaperIdRef.current !== readingPaperId || deletedPaperIds.has(readingPaperId)) return;
    setLiveReadingProgress(progress);
  }, [readingPaperId]);

  // Notify subtle badge dot when overview newly becomes ready while Right Rail is collapsed
  useEffect(() => {
    if (!paper) {
      prevOverviewKeyRef.current = null;
      return;
    }
    const overviewKey = paper.overview ? `${paper.id}:ready` : `${paper.id}:none`;
    const prevKey = prevOverviewKeyRef.current;
    prevOverviewKeyRef.current = overviewKey;

    if (
      prevKey === `${paper.id}:none` &&
      overviewKey === `${paper.id}:ready` &&
      rightCollapsedRef.current
    ) {
      setRightBadgeDot(true);
    }
  }, [paper?.id, paper?.overview]);

  // Periodic background refresh of library when any paper is translating
  const hasAnyActivePaper = useMemo(
    () =>
      papers.some(isLibraryPaperProcessing) ||
      isActiveJob(activeJob),
    [papers, activeJob],
  );

  useEffect(() => {
    if (!hasAnyActivePaper) return;
    const id = window.setInterval(() => {
      void refreshLibrary();
    }, 4500);
    return () => window.clearInterval(id);
  }, [hasAnyActivePaper, refreshLibrary]);

  // Resolved Theme + CSS custom properties sync
  useEffect(() => {
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const listener = (e: MediaQueryListEvent) => setSystemDark(e.matches);
    mq.addEventListener("change", listener);
    return () => mq.removeEventListener("change", listener);
  }, []);

  const resolvedTheme: "light" | "dark" =
    settings.theme === "system" ? (systemDark ? "dark" : "light") : settings.theme;

  const accentPaper = isHome ? (isDiscover ? null : libraryFocalPaper) : paper;
  const emblemUrl = palette === "adaptive" ? paperOrgIconUrl(accentPaper) : null;
  const identity = accentPaper?.primary_org?.trim() || accentPaper?.title?.trim() ||
    accentPaper?.title_zh?.trim() || accentPaper?.id || "";
  const adaptiveHue = palette === "adaptive"
    ? (emblemUrl ? sampledEmblemHues.current.get(emblemUrl) : null) ?? fallbackAccentHue(identity)
    : null;

  useEffect(() => {
    if (!emblemUrl || sampledEmblemHues.current.has(emblemUrl)) return;
    const controller = new AbortController();
    void sampleEmblemHue(emblemUrl, controller.signal).then((hue) => {
      if (controller.signal.aborted) return;
      sampledEmblemHues.current.set(emblemUrl, hue);
      if (libraryFocalScrolling.current) adaptiveHueDeferred.current = true;
      else refreshAccent((revision) => revision + 1);
    });
    return () => controller.abort();
  }, [emblemUrl]);

  useLayoutEffect(() => {
    const root = document.documentElement;
    root.dataset.theme = resolvedTheme;
    root.dataset.palette = palette;
  }, [resolvedTheme, palette]);

  useLayoutEffect(() => {
    if (discoverChannel === "community" && !discoverRemoteSearchActive) {
      setDiscoverPreviewItem(null);
      setDiscoverCommunityHit(null);
    }
  }, [discoverChannel, discoverRemoteSearchActive]);

  useLayoutEffect(() => {
    if (palette !== "adaptive") return;
    const root = document.documentElement;
    return () => {
      for (const key of adaptiveProperties.current) root.style.removeProperty(key);
      adaptiveProperties.current = [];
      adaptiveHueDeferred.current = false;
      delete root.dataset.adaptiveHue;
    };
  }, [palette]);

  useLayoutEffect(() => {
    if (adaptiveHue === null) return;
    if (libraryFocalScrolling.current && adaptiveProperties.current.length) {
      adaptiveHueDeferred.current = true;
      return;
    }
    adaptiveHueDeferred.current = false;
    const root = document.documentElement;
    const variables = Object.entries(adaptiveAccent(adaptiveHue, resolvedTheme));
    for (const [key, color] of variables) {
      if (root.style.getPropertyValue(key) !== color) root.style.setProperty(key, color);
    }
    adaptiveProperties.current = variables.map(([key]) => key);
    if (root.dataset.adaptiveHue !== String(adaptiveHue)) root.dataset.adaptiveHue = String(adaptiveHue);
  }, [resolvedTheme, adaptiveHue, accentRevision]);

  useEffect(() => writePref("pf_palette", palette), [palette]);
  useEffect(() => writePref(PAPER_SORT_KEY, paperSort), [paperSort]);

  useLayoutEffect(() => {
    document.documentElement.style.setProperty("--pf-reader-font-size", `${fontSize}px`);
  }, [fontSize]);
  useEffect(() => {
    const timer = window.setTimeout(() => writePref("pf_font_size_v3", fontSize), 250);
    return () => window.clearTimeout(timer);
  }, [fontSize]);

  useEffect(() => {
    if (!readingPaperId || viewMode === "pdf") setReaderScrolled(false);
    if (viewMode !== "pdf") setPdfScroll(null);
  }, [readingPaperId, viewMode]);

  // Auto-switch to PDF viewer for PDF-only papers, and restore 精读 mode when returning
  useLayoutEffect(() => {
    if (!paper) return;
    const paperChanged = lastPaperIdForModeRef.current !== paper.id;
    lastPaperIdForModeRef.current = paper.id;
    if (paperChanged) {
      focusReqIdRef.current += 1;
      setRightBadgeDot(false);
      setFocusActive(false);
      setFocusFilter("all");
      setFocusLoading(false);
      setCurrentFocusBlockId(null);
    }

    const isPdfOnlyPaper = paper.active_mode !== "html" && blocks.length === 0;
    if (primaryProcessing) {
      autoSwitchedToPdfRef.current = true;
      setViewMode("interleaved");
    } else if (isPdfOnlyPaper && isPaperReady(paper.pipeline_state)) {
      autoSwitchedToPdfRef.current = true;
      setViewMode("pdf");
    } else if (
      (paperChanged || autoSwitchedToPdfRef.current) &&
      (paper.active_mode === "html" || blocks.length > 0)
    ) {
      autoSwitchedToPdfRef.current = false;
      setViewMode((curr) => (curr === "pdf" ? "interleaved" : curr));
    }
  }, [paper?.id, paper?.active_mode, paper?.pipeline_state, primaryProcessing, blocks.length]);

  // Silently fetch PDF-aligned editorial layout profile & cached LLM hints when a paper opens
  const hasBlocksLoaded = blocks.length > 0;
  useEffect(() => {
    if (paper?.id && hasBlocksLoaded) prefetchFocus(paper.id);
    return () => focusPrefetchRef.current?.abort();
  }, [paper?.id, hasBlocksLoaded, prefetchFocus]);

  useEffect(() => {
    if (!paper?.id || !hasBlocksLoaded) return;
    const targetPaperId = paper.id;
    const ac = new AbortController();
    api
      .getPaperLayout(targetPaperId, ac.signal)
      .then((hints) => {
        if (!ac.signal.aborted && activePaperIdRef.current === targetPaperId && !deletedPaperIds.has(targetPaperId)) {
          setLayoutHintsByPaper((prev) => ({ ...prev, [targetPaperId]: hints }));
        }
      })
      .catch(() => {
        // gracefully fall back to client-side deterministic masthead/exhibit grouping
      });
    return () => ac.abort();
  }, [paper?.id, hasBlocksLoaded]);

  // Silently auto-apply any legacy un-applied polished translation once in the background
  useEffect(() => {
    if (
      publicMode || !paper ||
      !paper.polish_ready ||
      paper.polish_applied ||
      isPipelineRunning(paper.pipeline_state)
    ) {
      return;
    }
    if (autoAppliedPolishIdsRef.current.has(paper.id)) return;
    autoAppliedPolishIdsRef.current.add(paper.id);
    const targetPaperId = paper.id;
    void api
      .applyPolish(targetPaperId)
      .then(() => {
        if (activePaperIdRef.current === targetPaperId) {
          return refreshState();
        }
      })
      .catch(() => {
        autoAppliedPolishIdsRef.current.delete(targetPaperId);
      });
  }, [paper?.id, paper?.polish_ready, paper?.polish_applied, paper?.pipeline_state, publicMode, refreshState]);

  // Execute pending jump block ONLY for the exact paper it was requested for
  useEffect(() => {
    const pending = pendingJumpRef.current;
    if (!pending || !paper || pending.paperId !== paper.id || blocks.length === 0) return;
    if (blocks.some((b) => b.block_id === pending.blockId)) {
      pendingJumpRef.current = null;
      setJumpRequest({ blockId: pending.blockId, nonce: Date.now() });
    }
  }, [paper, blocks]);

  // Bootstrap + Browser Shortcut Security Handler
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const runBootstrap = useCallback(
    async (isCancelled: () => boolean) => {
      const { openUrl, urlToken, openTitle } = initialBookmarklet;
      const boot = await api.bootstrap();
      if (isCancelled()) return;
      setClientToken(boot.client_token);
      setSettings(boot.settings);
      setViewMode("interleaved");

      const listedPapers = await api.listPapers({ sort: sortRef.current });
      if (isCancelled()) return;
      const paperList = listedPapers.filter((item) => !deletedPaperIds.has(item.id));
      librarySnapshotRef.current = new Map(paperList.map((item) => [item.id, item.pipeline_state]));
      papersRef.current = paperList;
      libraryReadyRef.current = true;
      setPapers(paperList);

      const location = beforeBootstrapLocation.current;
      if (publicMode && getPreviewParams() && paperList[0]) navigatePaper(paperList[0].id, "replace");
      else await restorePaperLocation(location.paperId, location.homeTab, paperList);
      if (isCancelled()) return;

      setBootError(null);

      if (!publicMode && !boot.settings.base_url.trim() && !paperList.length && !openUrl &&
          !readLocalValue("pf_onboarding_dismissed")) setOnboardingOpen(true);
      if (openUrl && !bookmarkletHandledRef.current) {
        bookmarkletHandledRef.current = true;
        if (urlToken && urlToken === boot.client_token) {
          try {
            const res = await api.submitBookmarklet({
              url: openUrl,
              title: openTitle,
              token: urlToken,
              auto_start: true,
            });
            if (isCancelled()) return;
            if (res.status === "error" || !res.paper_id) {
              throw new Error(res.error || "请稍后重试");
            }
            navigatePaper(res.paper_id, "replace");
            await refreshLibrary();
            if (isCancelled()) return;
            pushToast(
              "success",
              res.deduplicated ? "已在论文库中，已为你打开" : "已添加，正在准备",
            );
          } catch (err) {
            if (isCancelled()) return;
            pushToast(
              "error",
              `添加失败：${err instanceof Error ? err.message : "请稍后重试"}`,
            );
          }
        } else {
          setBookmarkletConfirm({ url: openUrl, title: openTitle, submitting: false });
        }
      }
    },
    [initialBookmarklet, navigatePaper, publicMode, pushToast, refreshLibrary, restorePaperLocation],
  );

  useEffect(() => {
    let cancelled = false;

    const url = new URL(window.location.href);
    if (!publicMode && ["open", "token", "title"].some((param) => url.searchParams.has(param))) {
      for (const param of ["open", "token", "title"]) url.searchParams.delete(param);
      window.history.replaceState(window.history.state, "", url.pathname + url.search + url.hash);
    }

    const init = async () => {
      try {
        await runBootstrap(() => cancelled);
      } catch (err) {
        if (!cancelled) {
          setBootError(err instanceof Error ? err.message : "无法连接到本地 PaperFlow 服务");
        }
      } finally {
        if (!cancelled) setBooting(false);
      }
    };

    void init();
    return () => {
      cancelled = true;
    };
  }, [publicMode, runBootstrap]);

  const handleRetryBoot = useCallback(async () => {
    if (bootRetryingRef.current) return;
    bootRetryingRef.current = true;
    setBootRetrying(true);
    try {
      await runBootstrap(() => !mountedRef.current);
    } catch (err) {
      if (mountedRef.current) {
        setBootError(err instanceof Error ? err.message : "无法连接到本地 PaperFlow 服务");
      }
    } finally {
      bootRetryingRef.current = false;
      if (mountedRef.current) setBootRetrying(false);
    }
  }, [runBootstrap]);

  const cardMetaPaperId = !publicMode && paper && paper.source_origin !== "community" && (paper.pipeline_state === "completed" || paper.pipeline_state === "partial") &&
    (paper.ai_rating == null || !paper.primary_org || !paper.icon_url) ? paper.id : null;
  useEffect(() => {
    if (!cardMetaPaperId || cardMetaRequested.current.has(cardMetaPaperId)) return;
    cardMetaRequested.current.add(cardMetaPaperId);
    void api.refreshCardMeta(cardMetaPaperId).then((detail) => {
      if (detail.id !== cardMetaPaperId) return;
      const { primary_org, org_domain, icon_kind, icon_url, ai_rating, ai_rating_reason } = detail;
      const meta = { primary_org, org_domain, icon_kind, icon_url, ai_rating, ai_rating_reason };
      setPapers((prev) => prev.map((item) => item.id === cardMetaPaperId ? { ...item, ...meta } : item));
      setPaper((prev) => prev?.id === cardMetaPaperId ? { ...prev, ...meta } : prev);
    }).catch(() => {
      cardMetaRequested.current.delete(cardMetaPaperId);
    });
  }, [cardMetaPaperId, setPaper]);

  const libraryPapers = useMemo(() => papers.map((item) =>
    Object.hasOwn(savingRatings, item.id) ? { ...item, user_rating: savingRatings[item.id] ?? null } : item,
  ), [papers, savingRatings]);
  const scopeOptions = papers.some((item) => item.reading_status === "archived")
    ? LIBRARY_SCOPES_WITH_ARCHIVED : LIBRARY_SCOPES;
  const libraryScope = scopeOptions.some(({ value }) => value === scopeFilter) ? scopeFilter : "all";
  const processing = useProcessingProgress(paper, activeJob, libraryPapers);

  const libraryPaperIndices = useMemo(() => {
    const byId = new Map<string, PaperSummary>();
    const byCanonicalKey = new Map<string, PaperSummary>();
    const byArxivId = new Map<string, PaperSummary>();
    for (const item of libraryPapers) {
      byId.set(item.id, item);
      if (item.canonical_key) byCanonicalKey.set(item.canonical_key, item);
      if (item.arxiv_id) byArxivId.set(item.arxiv_id.toLowerCase(), item);
    }
    return { byId, byCanonicalKey, byArxivId };
  }, [libraryPapers]);

  const hydratedDiscoverPreview = useMemo(() => {
    if (!discoverPreviewItem) return null;
    return hydrateDiscoverItem(
      discoverPreviewItem,
      discoverEnrichmentByKey,
      discoverProfileHash,
      discoverPreviewProfileHash,
    );
  }, [
    discoverPreviewItem,
    discoverEnrichmentByKey,
    discoverProfileHash,
    discoverPreviewProfileHash,
  ]);

  if (hydratedDiscoverPreview) {
    lastDiscoverPreviewRef.current = hydratedDiscoverPreview;
  }
  const activeDrawerItem =
    hydratedDiscoverPreview ?? (isDiscover ? lastDiscoverPreviewRef.current : null);

  const drawerItemStatus = useMemo(() => {
    if (!activeDrawerItem) {
      return { state: "none" as const, paperId: null, progress: null, justCompleted: false };
    }
    return resolveDiscoverLocalStatus(
      activeDrawerItem,
      libraryPaperIndices.byId,
      libraryPaperIndices.byCanonicalKey,
      libraryPaperIndices.byArxivId,
      processing.library,
      justCompletedPaperIds,
      discoverImportingKeys,
      importedKeyToPaperId,
      deletedPaperIds,
    );
  }, [
    activeDrawerItem,
    libraryPaperIndices,
    processing.library,
    justCompletedPaperIds,
    discoverImportingKeys,
    importedKeyToPaperId,
  ]);

  // Smart Focus computed structures (strictly gated off in Discover mode)
  const currentFocusMap = paper ? (focusByPaper[paper.id] ?? null) : null;
  const canUseFocus = Boolean(!isDiscover && paper && !readerLocked && viewMode !== "pdf" && blocks.length > 0 &&
    (!publicMode || currentFocusMap?.items.length));

  const focusItemsByBlockId = useMemo(() => {
    const map = new Map<string, FocusBlockItem>();
    if (!currentFocusMap) return map;
    for (const item of currentFocusMap.items) {
      map.set(item.block_id, item);
    }
    return map;
  }, [currentFocusMap]);

  const orderedFocusItems = useMemo(() => blocks.flatMap((block) => {
    const item = focusItemsByBlockId.get(block.block_id);
    return item ? [item] : [];
  }), [blocks, focusItemsByBlockId]);

  const filteredFocusItems = useMemo(() => focusFilter === "all" ? orderedFocusItems :
    orderedFocusItems.filter((item) => item.category === focusFilter),
  [focusFilter, orderedFocusItems]);

  const selectFirstFocus = useCallback((items: FocusBlockItem[]) => {
    const ids = new Set(items.map((item) => item.block_id));
    const first = blocks.find((block) => ids.has(block.block_id));
    setFocusActive(Boolean(first));
    setFocusFilter("all");
    setCurrentFocusBlockId(first?.block_id ?? null);
    return Boolean(first);
  }, [blocks]);

  const currentFocusIndex = useMemo(() => {
    if (!currentFocusBlockId) return -1;
    return filteredFocusItems.findIndex((it) => it.block_id === currentFocusBlockId);
  }, [filteredFocusItems, currentFocusBlockId]);

  const exitFocus = useCallback(() => {
    setFocusActive(false);
    setCurrentFocusBlockId(null);
  }, []);

  const handleFocusPick = useCallback((blockId: string) => {
    const item = focusItemsByBlockId.get(blockId);
    if (!item || !canUseFocus) return;
    setFocusFilter((filter) => filter === "all" || filter === item.category ? filter : "all");
    setCurrentFocusBlockId(blockId);
    setFocusActive(true);
  }, [canUseFocus, focusItemsByBlockId]);

  const handleFocusFilter = (filter: FocusFilter) => {
    setFocusFilter(filter);
    if (filter === "all" || focusItemsByBlockId.get(currentFocusBlockId ?? "")?.category === filter) return;
    setCurrentFocusBlockId(orderedFocusItems.find((item) => item.category === filter)?.block_id ?? null);
  };

  const handleToggleFocus = useCallback(async () => {
    if (!paper || readerLockedRef.current || viewMode === "pdf" || blocks.length === 0 || focusLoading) return;
    if (focusActive) {
      focusReqIdRef.current += 1;
      exitFocus();
      return;
    }

    const targetPaperId = paper.id;
    const cached = focusByPaper[targetPaperId];
    if (cached && selectFirstFocus(cached.items)) return;
    if (publicMode) return;

    focusPrefetchRef.current?.abort();
    focusReqIdRef.current += 1;
    const reqId = focusReqIdRef.current;
    setFocusLoading(true);
    try {
      let data = await api.getFocusMap(targetPaperId);
      if (focusReqIdRef.current !== reqId || activePaperIdRef.current !== targetPaperId) return;
      if (!data.items || data.items.length === 0) {
        data = await api.generateFocusMap(targetPaperId, false);
        if (focusReqIdRef.current !== reqId || activePaperIdRef.current !== targetPaperId) return;
      }
      setFocusByPaper((prev) => ({ ...prev, [targetPaperId]: data }));
      if (!selectFirstFocus(data.items)) {
        pushToast("info", "当前论文暂无可提炼的正文段落");
      }
    } catch (err) {
      if (focusReqIdRef.current !== reqId || activePaperIdRef.current !== targetPaperId) return;
      pushToast("error", `提炼重点失败：${err instanceof Error ? err.message : "请稍后重试"}`);
    } finally {
      if (focusReqIdRef.current === reqId) {
        setFocusLoading(false);
      }
    }
  }, [paper, viewMode, blocks.length, focusLoading, focusActive, focusByPaper, selectFirstFocus, exitFocus, pushToast, publicMode]);

  const handleRefreshFocus = useCallback(async () => {
    if (publicMode || !paper || focusLoading) return;
    const targetPaperId = paper.id;
    focusPrefetchRef.current?.abort();
    focusReqIdRef.current += 1;
    const reqId = focusReqIdRef.current;
    setFocusLoading(true);
    try {
      const data = await api.generateFocusMap(targetPaperId, true);
      if (focusReqIdRef.current !== reqId || activePaperIdRef.current !== targetPaperId) return;
      setFocusByPaper((prev) => ({ ...prev, [targetPaperId]: data }));
      if (selectFirstFocus(data.items)) {
        pushToast("success", `已重新提炼 ${data.items.length} 处核心重点`);
      }
    } catch (err) {
      if (focusReqIdRef.current !== reqId || activePaperIdRef.current !== targetPaperId) return;
      pushToast("error", `重新提炼失败：${err instanceof Error ? err.message : "请稍后重试"}`);
    } finally {
      if (focusReqIdRef.current === reqId) {
        setFocusLoading(false);
      }
    }
  }, [paper, focusLoading, selectFirstFocus, pushToast]);

  const handleStepFocus = useCallback(
    (delta: -1 | 1) => {
      const length = filteredFocusItems.length;
      if (!length) return;
      const next = currentFocusIndex < 0 ? (delta > 0 ? 0 : length - 1) :
        (currentFocusIndex + delta + length) % length;
      setCurrentFocusBlockId(filteredFocusItems[next]?.block_id ?? null);
    },
    [filteredFocusItems, currentFocusIndex],
  );

  const anyModalOrLightboxOpen = Boolean(
    cmdkOpen || ingestOpen || settingsModal.open || bookmarkletConfirm || deletePaperTarget ||
    rightRailModalOpen || pinnedLightboxOpen || visualLightboxOpen || localDeployOpen || sharePaper || onboardingOpen,
  );

  // Global shortcuts respect text input, composition, and modal focus.
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.isComposing || e.defaultPrevented) return;

      if (!e.repeat && (e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        if (anyModalOrLightboxOpen && !cmdkOpen) return;
        e.preventDefault();
        const input = libraryOmniInput.current;
        if (!cmdkOpen && isHome && !isDiscover && libraryOmniVisible &&
            input && document.activeElement !== input) {
          input.focus({ preventScroll: true });
        } else if (!cmdkOpen && isDiscover && discoverSearchInput.current &&
            document.activeElement !== discoverSearchInput.current) {
          focusDiscoverSearch();
        } else {
          setCommandPalette(cmdkOpen ? null : {});
        }
        return;
      }

      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (isEditableTarget(e.target)) return;
      if (anyModalOrLightboxOpen) return;

      if (isDiscover && discoverPreviewItem) {
        if (
          e.key === "Escape" &&
          !document.querySelector(":is(.pf-dropdown-panel, .pf-glass-select-list):not([inert])")
        ) {
          e.preventDefault();
          setDiscoverPreviewItem(null);
          return;
        }
      }

      if (e.key === "Escape" && canToggleToc && !tocDocked && tocOpen &&
          !document.querySelector(":is(.pf-dropdown-panel, .pf-ref-popover, .pf-floating-bar, .pf-glass-select-list):not([inert])")) {
        e.preventDefault();
        closeTocDrawer();
        return;
      }

      if (canUseFocus && focusActive) {
        const key = e.key.toLowerCase();
        if (key === "escape" && !document.querySelector(":is(.pf-dropdown-panel, .pf-ref-popover, .pf-floating-bar, .pf-glass-select-list):not([inert])")) {
          e.preventDefault();
          exitFocus();
          return;
        }
        if (orderedFocusItems.length > 0 && (key === "arrowdown" || key === "j" || key === "arrowup" || key === "k")) {
          e.preventDefault();
          handleStepFocus(key === "arrowdown" || key === "j" ? 1 : -1);
          return;
        }
      }
      if (e.repeat) return;

      switch (e.key) {
        case "[":
          if (canToggleToc) {
            e.preventDefault();
            toggleToc();
          }
          break;
        case "]":
          if (selectedPaperId) {
            e.preventDefault();
            toggleRightRail();
          } else if (isDiscover && discoverPreviewItem) {
            e.preventDefault();
            setDiscoverPreviewItem(null);
          }
          break;
        case "f":
        case "F":
          if (!isDiscover && canUseFocus && !focusLoading) {
            e.preventDefault();
            void handleToggleFocus();
          }
          break;
        case "1":
          if (selectedPaperId && !readerLocked) {
            e.preventDefault();
            handleViewModeChange("interleaved");
          }
          break;
        case "2":
          if (selectedPaperId && !readerLocked) {
            e.preventDefault();
            handleViewModeChange("pdf");
          }
          break;
        case "n":
        case "N":
          if (publicMode) break;
          e.preventDefault();
          setIngestOpen(true);
          break;
        case ",":
          e.preventDefault();
          setSettingsModal({ open: true, tab: "settings" });
          break;
        case "g":
        case "G":
          if (publicMode) break;
          e.preventDefault();
          setSettingsModal({ open: true, tab: "glossary" });
          break;
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    isHome,
    isDiscover,
    libraryOmniVisible,
    focusDiscoverSearch,
    selectedPaperId,
    readerLocked,
    discoverPreviewItem,
    cmdkOpen,
    anyModalOrLightboxOpen,
    publicMode,
    canToggleToc,
    tocDocked,
    tocOpen,
    closeTocDrawer,
    canUseFocus,
    focusLoading,
    focusActive,
    orderedFocusItems.length,
    handleStepFocus,
    exitFocus,
    handleToggleFocus,
    handleViewModeChange,
    toggleToc,
    toggleRightRail,
  ]);

  // Handlers
  const handleDiscoverVenueChange = useCallback(
    (nextVenue: DiscoverVenue) => {
      if (nextVenue === discoverVenue) return;
      const nextYear = discoverVenues.find((item) => item.venue === nextVenue)?.default_year ?? discoverVenueYear;
      setDiscoverVenue(nextVenue);
      setDiscoverVenueYear(nextYear);
      setDiscoverTier("all");
    },
    [discoverVenue, discoverVenueYear, discoverVenues],
  );

  const handleDiscoverVenueYearChange = useCallback(
    (nextYear: number) => {
      if (nextYear === discoverVenueYear) return;
      setDiscoverVenueYear(nextYear);
      setDiscoverTier("all");
    },
    [discoverVenueYear],
  );

  const handleDiscoverFeedMeta = useCallback(
    (meta: {
      interests: string[];
      profileHash: string;
      availableVenues: DiscoverVenueOption[];
      llmAvailable: boolean;
    }) => {
      setDiscoverInterests(meta.interests);
      if (meta.profileHash) setDiscoverProfileHash(meta.profileHash);
      setDiscoverLlmAvailable(meta.llmAvailable);
      if (meta.availableVenues.length > 0) {
        setDiscoverVenues(meta.availableVenues);
      }
    },
    [],
  );

  const handleDiscoverEnrichmentsMerged = useCallback(
    (
      items: Record<string, DiscoverEnrichmentData>,
      llmAvailable: boolean,
      nextProfileHash: string,
    ) => {
      const currentProfileHash = discoverProfileHashRef.current;
      if (currentProfileHash && nextProfileHash && currentProfileHash !== nextProfileHash) return;
      setDiscoverLlmAvailable(llmAvailable);
      if (nextProfileHash) setDiscoverProfileHash((previous) => previous || nextProfileHash);
      if (Object.keys(items).length === 0) return;

      setDiscoverEnrichmentByKey((prev) =>
        mergeDiscoverEnrichmentCache(prev, items, nextProfileHash),
      );
    },
    [],
  );

  const handleSelectDiscoverPreview = useCallback(
    (item: DiscoverPaperItem, sourceProfileHash: string) => {
      setDiscoverPreviewItem(item);
      setDiscoverPreviewProfileHash(sourceProfileHash);
    },
    [],
  );

  const handleDiscoverAddInterest = useCallback(
    async (raw: string): Promise<boolean> => {
      const clean = raw.trim().slice(0, 40);
      if (!clean) return false;
      if (discoverInterests.some((it) => it.trim().toLowerCase() === clean.toLowerCase())) {
        pushToast("info", `「${clean}」已在关注方向中`);
        return true;
      }
      if (discoverInterests.length >= 24) {
        pushToast("info", "最多可保存 24 个关注方向");
        return false;
      }
      setDiscoverSavingInterests(true);
      try {
        const res = await api.updateDiscoverInterests([...discoverInterests, clean]);
        setDiscoverInterests(res.interests);
        setDiscoverProfileHash(res.profile_hash);
        pushToast("success", `已添加关注方向：${clean}`);
        return true;
      } catch (err) {
        pushToast("error", `保存关注方向失败：${err instanceof Error ? err.message : "请稍后重试"}`);
        return false;
      } finally {
        setDiscoverSavingInterests(false);
      }
    },
    [discoverInterests, pushToast],
  );

  const handleDiscoverRemoveInterest = useCallback(
    async (target: string): Promise<void> => {
      const next = discoverInterests.filter(
        (it) => it.trim().toLowerCase() !== target.trim().toLowerCase(),
      );
      if (next.length === discoverInterests.length) return;
      setDiscoverSavingInterests(true);
      try {
        const res = await api.updateDiscoverInterests(next);
        setDiscoverInterests(res.interests);
        setDiscoverProfileHash(res.profile_hash);
        const isBuiltin = BUILTIN_DISCOVER_INTERESTS.some(
          (chip) => chip.toLowerCase() === target.trim().toLowerCase(),
        );
        if (
          !isBuiltin &&
          discoverActiveInterest?.trim().toLowerCase() === target.trim().toLowerCase()
        ) {
          setDiscoverActiveInterest(null);
        }
      } catch (err) {
        pushToast("error", `移除关注方向失败：${err instanceof Error ? err.message : "请稍后重试"}`);
      } finally {
        setDiscoverSavingInterests(false);
      }
    },
    [discoverInterests, discoverActiveInterest, pushToast],
  );

  const parseDiscoverPaper = useCallback(
    async (item: DiscoverPaperItem) => {
      const key = item.canonical_key;
      if (item.item_kind === "article" || key.trim().toLowerCase().startsWith("article:")) return;
      if (discoverImportingRef.current.has(key)) return;
      discoverImportingRef.current.add(key);
      setDiscoverImportingKeys(new Set(discoverImportingRef.current));

      try {
        const res = await api.importDiscoverPaper({
          canonical_key: item.canonical_key,
          item_kind: item.item_kind,
          arxiv_id: item.arxiv_id,
          paper_url: item.paper_url,
          pdf_url: item.pdf_url,
          title: item.title,
          authors: item.authors,
          abstract: item.abstract,
          year: item.year,
          venue: item.venue_label,
        });
        setImportedKeyToPaperId((prev) => ({ ...prev, [key]: res.paper_id }));
        void refreshLibrary();
        pushToast("success", res.deduplicated ? "已在本地论文库中" : "已加入后台精读队列");
      } catch (err) {
        pushToast("error", `导入失败：${err instanceof Error ? err.message : "请稍后重试"}`);
      } finally {
        discoverImportingRef.current.delete(key);
        setDiscoverImportingKeys(new Set(discoverImportingRef.current));
      }
    },
    [refreshLibrary, pushToast],
  );

  const handleDiscoverImport = useCallback(async (item: DiscoverPaperItem) => {
    const key = item.canonical_key;
    if (publicMode || item.item_kind === "article" || discoverCommunityCheck.current.has(key) ||
        discoverImportingRef.current.has(key)) return;
    discoverCommunityCheck.current.add(key);
    try {
      const inputs = settings.community_source_url ? communityInputs([key]) : [];
      const checked = (await lookupCommunity(inputs))[0];
      if (checked?.status === "local_existing" && checked.paper_id) {
        handleSelectPaper(checked.paper_id);
      } else if (checked?.status === "community_hit" && checked.slug) {
        setDiscoverPreviewItem(item);
        setDiscoverCommunityHit({ key, hit: checked });
      } else {
        await parseDiscoverPaper(item);
      }
    } finally {
      discoverCommunityCheck.current.delete(key);
    }
  }, [handleSelectPaper, parseDiscoverPaper, publicMode, settings.community_source_url]);

  const handleCommunityImported = useCallback<CommunityImported>(async (result, open = true) => {
    await refreshLibrary();
    if (open) handleSelectPaper(result.paper_id);
    pushToast("success", result.status === "existing" ? "已在书库" : "社区精读已入库");
  }, [refreshLibrary, handleSelectPaper, pushToast]);

  const handleJumpToBlock = useCallback((blockId: string) => {
    if (!blockId || blocks.length === 0 || !blocks.some((b) => b.block_id === blockId)) return;
    setViewMode((curr) => (curr === "pdf" ? "interleaved" : curr));
    setJumpRequest({ blockId, nonce: Date.now() });
  }, [blocks]);

  const handleJumpToSection = useCallback((section: string) => {
    const toc = paper?.toc;
    const target = normalizeSectionLabel(section);
    if (!toc || !target) return false;
    const exact = toc.find((item) =>
      [item.section_id, item.first_block_id, item.title_en, item.title_zh].some((value) =>
        value && normalizeSectionLabel(value) === target,
      ),
    );
    const matches = exact ? [exact] : toc.filter((item) =>
      [item.title_en, item.title_zh].some((title) => {
        if (!title) return false;
        const heading = normalizeSectionLabel(title);
        const number = heading.match(SECTION_NUMBER)?.[1];
        return Boolean(number && (number === target ||
          heading.slice(number.length).replace(/^[\s.:、]+/, "") === target));
      }),
    );
    const blockId = matches.length === 1 ? matches[0]?.first_block_id : null;
    if (!blockId || !blocks.some((block) => block.block_id === blockId)) return false;
    handleJumpToBlock(blockId);
    return true;
  }, [paper?.toc, blocks, handleJumpToBlock]);

  const handleOpenInterpretation = useCallback(() => openRightRail("overview"), [openRightRail]);

  const handleOpenPaperInsight = useCallback((paperId: string) => {
    handleSelectPaper(paperId);
    openRightRail("overview");
  }, [handleSelectPaper, openRightRail]);

  const handlePersistReadingPosition = useCallback(
    (paperId: string, progress: number, anchorBlockId?: string | null) => {
      if (deletedPaperIds.has(paperId)) return;
      // Keep the last scroll position ordered even when a later scroll moves backwards.
      const saves = pendingReadingSaves.current;
      const save = (saves.get(paperId) ?? Promise.resolve()).then(async () => {
        if (deletedPaperIds.has(paperId)) return;
        const { reading_status, reading_progress, last_scroll_anchor } = await api.updatePaper(paperId, {
          reading_progress: progress,
          ...(anchorBlockId !== undefined ? { last_scroll_anchor: anchorBlockId } : {}),
        });
        if (deletedPaperIds.has(paperId)) return;
        const position = { reading_status, reading_progress, last_scroll_anchor };
        savedReadingPositions.current.set(paperId, { revision: ++readingRevision.current, position });
        setPapers((current) => current.map((item) => item.id === paperId ? { ...item, ...position } : item));
        setPaper((current) => current?.id === paperId ? { ...current, ...position } : current);
      }).catch(() => {
        // The reader still retains its session scroll position if a background save fails.
      });
      saves.set(paperId, save);
      void save.then(() => {
        if (saves.get(paperId) === save) saves.delete(paperId);
      });
    },
    [setPaper],
  );

  useEffect(() => {
    if (!publicMode || viewMode !== "pdf" || !pdfScroll?.scrolled || pdfScroll.paperId !== selectedPaperId) return;
    const timer = window.setTimeout(() => {
      handlePersistReadingPosition(pdfScroll.paperId, pdfScroll.progress / 100);
    }, 450);
    return () => window.clearTimeout(timer);
  }, [publicMode, viewMode, selectedPaperId, pdfScroll, handlePersistReadingPosition]);

  const themeTransition = useRef<ViewTransition | null>(null);
  const themeSwitch = useRef(0);
  const pendingAppearance = useRef<Array<() => void>>([]);
  const applyAppearanceChange = useCallback((update: () => void) => {
    pendingAppearance.current.push(update);
    const version = ++themeSwitch.current;
    const root = document.documentElement;
    themeTransition.current?.skipTransition();
    root.dataset.themeSwitching = "";
    const release = () => {
      if (version !== themeSwitch.current) return;
      delete root.dataset.themeSwitching;
      themeTransition.current = null;
    };
    const commit = () => {
      if (version !== themeSwitch.current) return;
      const changes = pendingAppearance.current.splice(0);
      flushSync(() => { for (const change of changes) change(); });
    };
    if (!prefersReducedMotion() && typeof document.startViewTransition === "function") {
      const transition = document.startViewTransition(commit);
      themeTransition.current = transition;
      void transition.finished.then(release, release);
    } else {
      commit();
      requestAnimationFrame(() => requestAnimationFrame(release));
    }
  }, []);

  const handleThemeModeChange = useCallback(async (nextTheme: ThemeMode) => {
    applyAppearanceChange(() => setSettings((prev) => ({ ...prev, theme: nextTheme })));
    try {
      await api.updateSettings({ theme: nextTheme });
    } catch {
      // keep local switch responsive
    }
  }, [applyAppearanceChange]);

  const handleToggleTheme = useCallback(() => {
    const nextTheme: ThemeMode = resolvedTheme === "dark" ? "light" : "dark";
    void handleThemeModeChange(nextTheme);
  }, [resolvedTheme, handleThemeModeChange]);

  const handleIngestedBatch = useCallback(async (items: PaperIngestResultItem[], {
    stayInLibrary = false, readOnlyExisting = false, tagsRequested = false,
  } = {}) => {
    const okItems = items.filter((item) => item.status !== "error" && item.paper_id);
    const first = okItems[0];
    const knownPaper = papersRef.current.find(({ id }) => id === first?.paper_id);
    const existingCount = okItems.filter(isExistingIngest).length;
    const refreshed = !readOnlyExisting || tagsRequested || existingCount < okItems.length ||
      okItems.some(({ paper_id }) => !papersRef.current.some(({ id }) => id === paper_id))
      ? await refreshLibrary() : undefined;
    if (!first?.paper_id) return;
    if (okItems.length === items.length) setIngestOpen(false);

    if (items.length === 1) {
      if (!stayInLibrary || existingCount) handleSelectPaper(first.paper_id);
      if (existingCount && tagsRequested) {
        pushToast("success", "已为书库中的论文应用标签");
      } else if (existingCount) {
        const existing = refreshed?.find(({ id }) => id === first.paper_id) ?? knownPaper ??
          (await api.getPaperState(first.paper_id).catch(() => undefined))?.paper;
        const title = existing?.title_zh?.trim() || existing?.title?.trim();
        pushToast("info", title ? `《${title}》已在书库中` : "论文已在书库中，已为你打开");
      } else {
        pushToast("success", first.deduplicated ? "已加入重新翻译队列" : "已添加，正在准备");
      }
      return;
    }
    if (!stayInLibrary) {
      handleOpenLibrary();
      if (okItems.length === items.length) setLibraryRevision((revision) => revision + 1);
    }
    const requeuedCount = okItems.filter((item) => item.status === "queued" && item.deduplicated).length;
    const newCount = okItems.length - existingCount - requeuedCount;
    pushToast("success", [
      newCount > 0 && `新增 ${newCount} 篇`,
      requeuedCount > 0 && `已将 ${requeuedCount} 篇加入重新翻译队列`,
      existingCount > 0 && (tagsRequested
        ? `已为 ${existingCount} 篇已有论文应用标签`
        : `已跳过 ${existingCount} 篇重复论文`),
    ].filter(Boolean).join("，"));
  }, [refreshLibrary, handleSelectPaper, handleOpenLibrary, pushToast]);

  const handleOmniIngested = useCallback((items: PaperIngestResultItem[]) => (
    handleIngestedBatch(items, { stayInLibrary: items.length > 1 && isHome && !isDiscover, readOnlyExisting: true })
  ), [handleIngestedBatch, isHome, isDiscover]);

  const handleDropFiles = useCallback(async (dropped: File[]) => {
    if (dropInProgress.current) return;
    const files = dropped.filter((file) => file.type === "application/pdf" || /\.pdf$/i.test(file.name));
    if (!files.length) {
      pushToast("error", "请拖入 PDF 格式的论文文件");
      return;
    }
    if (files.length > PAPER_INGEST_LIMIT) {
      pushToast("error", `每批最多导入 ${PAPER_INGEST_LIMIT} 篇论文`);
      return;
    }
    dropInProgress.current = true;
    try {
      if (files.length < dropped.length) pushToast("info", "已跳过非 PDF 文件");
      pushToast("info", `正在导入 ${files.length} 个 PDF…`);
      const items: PaperIngestResultItem[] = [];
      for (const file of files) {
        try {
          items.push(await api.uploadPaperPdf(file));
        } catch (error) {
          items.push({
            input_raw: file.name, paper_id: null, job_id: null, deduplicated: false, status: "error",
            error: error instanceof Error ? error.message : "上传失败",
          });
        }
      }
      await handleIngestedBatch(items);
      const failed = items.filter((item) => item.status === "error" || !item.paper_id);
      if (failed.length > 0) {
        pushToast("error", `${failed.length} 个 PDF 导入失败：${failed[0]?.error || "请稍后重试"}`);
      }
    } finally {
      dropInProgress.current = false;
    }
  }, [handleIngestedBatch, pushToast]);

  const handleIngestReference = useCallback((ingestInput: string, label?: string) => {
    const pending = referenceIngests.current.get(ingestInput);
    if (pending) return pending;

    const request = (async () => {
      const prefix = label ? `《${label}》` : "参考文献";
      try {
        const { items: [item] } = await api.ingestPapers({ inputs: [ingestInput] });
        if (!item?.paper_id || item.status === "error") {
          throw new Error(item?.error || "未收到导入结果，请重试");
        }
        const existed = item.deduplicated || item.status === "existing";
        void refreshLibrary();
        pushToast("success", existed ? `${prefix}已在论文库中` : `${prefix}已加入论文库，等待处理`);
        return { paperId: item.paper_id, existed };
      } catch (err) {
        pushToast("error", `${prefix}导入失败：${err instanceof Error ? err.message : "请稍后重试"}`);
        return { paperId: null, existed: false };
      } finally {
        referenceIngests.current.delete(ingestInput);
      }
    })();
    referenceIngests.current.set(ingestInput, request);
    return request;
  }, [refreshLibrary, pushToast]);

  const handleToggleStar = useCallback(
    async (target: PaperSummary) => {
      try {
        const { starred } = await api.updatePaper(target.id, { starred: !target.starred });
        setPapers((prev) => prev.map((p) => (p.id === target.id ? { ...p, starred } : p)));
        setPaper((prev) => prev?.id === target.id ? { ...prev, starred } : prev);
      } catch (err) {
        pushToast("error", `更新收藏失败：${err instanceof Error ? err.message : ""}`);
      }
    },
    [setPaper, pushToast],
  );

  const handleRatePaper = useCallback(
    async (paperId: string, rating: number | null) => {
      if (ratingRequests.current.has(paperId)) return;
      ratingRequests.current.add(paperId);
      setSavingRatings((prev) => ({ ...prev, [paperId]: rating }));
      try {
        const updated = await api.updatePaper(paperId, { user_rating: rating });
        const user_rating = updated.user_rating === undefined ? rating : updated.user_rating;
        libraryReqRef.current += 1; // Ignore list responses started before this write finished.
        setPapers((prev) => prev.map((item) => item.id === paperId ? { ...item, user_rating } : item));
        setPaper((prev) => prev?.id === paperId ? { ...prev, user_rating } : prev);
        if (sortRef.current === "rating") void refreshLibrary();
      } catch (err) {
        pushToast("error", `评分保存失败：${err instanceof Error ? err.message : "请稍后重试"}`);
      } finally {
        ratingRequests.current.delete(paperId);
        setSavingRatings((prev) => {
          const next = { ...prev };
          delete next[paperId];
          return next;
        });
      }
    },
    [setPaper, refreshLibrary, pushToast],
  );

  // Pipeline Controls
  const beginPaperAction = useCallback((paperId: string) => {
    const pending = pendingPaperActionsRef.current;
    if (pending.has(paperId) || deletedPaperIds.has(paperId)) return false;
    pending.add(paperId);
    setPendingPaperActions(new Set(pending));
    return true;
  }, []);

  const endPaperAction = useCallback((paperId: string) => {
    const pending = pendingPaperActionsRef.current;
    pending.delete(paperId);
    setPendingPaperActions(new Set(pending));
  }, []);

  const dismissDeletePaper = () => {
    if (!deletePaperTarget || !pendingPaperActionsRef.current.has(deletePaperTarget.id)) {
      setDeletePaperTarget(null);
    }
  };

  const handleDeletePaper = async () => {
    const target = deletePaperTarget;
    if (!target || !beginPaperAction(target.id)) return;
    const paperId = target.id;
    try {
      const { deleted } = await api.deletePaper(paperId);
      if (!deleted) throw new Error("服务未确认删除，请重试");

      if (formulaRequestPaperIdRef.current === paperId) resetFormulaRequest();
      forgetDeletedPaper(paperId);
      openedAtByPaper.current.delete(paperId);
      savedReadingPositions.current.delete(paperId);
      setPapers((current) => current.filter((item) => item.id !== paperId));
      setLayoutHintsByPaper((current) => withoutPaper(current, paperId));
      setInlineByPaper((current) => withoutPaper(current, paperId));
      setFocusByPaper((current) => withoutPaper(current, paperId));
      setFormulaCardsByPaper((current) => withoutPaper(current, paperId));
      setSavingRatings((current) => withoutPaper(current, paperId));
      clearPaperVisuals(paperId);
      clearPrimaryProgressKey(paperId);
      librarySnapshotRef.current.delete(paperId);
      cardMetaRequested.current.delete(paperId);
      autoAppliedPolishIdsRef.current.delete(paperId);
      autoPdfRequests.current.delete(paperId);
      window.clearTimeout(completionTimers.current.get(paperId));
      completionTimers.current.delete(paperId);
      setJustCompletedPaperIds((current) => {
        if (!current.has(paperId)) return current;
        const next = new Set(current);
        next.delete(paperId);
        return next;
      });

      const isDeletedPreview = (item: DiscoverPaperItem | null) => Boolean(item && (
        item.local_paper_id === paperId || importedKeyToPaperId[item.canonical_key] === paperId ||
        item.canonical_key === target.canonical_key ||
        (target.arxiv_id && item.arxiv_id?.toLowerCase() === target.arxiv_id.toLowerCase())
      ));
      if (isDeletedPreview(lastDiscoverPreviewRef.current)) lastDiscoverPreviewRef.current = null;
      setDiscoverPreviewItem((item) => isDeletedPreview(item) ? null : item);
      setImportedKeyToPaperId((current) =>
        Object.fromEntries(Object.entries(current).filter(([, id]) => id !== paperId)));
      if (pendingJumpRef.current?.paperId === paperId) pendingJumpRef.current = null;
      if (activePaperIdRef.current === paperId) navigatePaper(null, "replace");
      setDeletePaperTarget(null);
      pushToast("success", "已删除论文");
      void refreshLibrary();
    } catch (err) {
      pushToast("error", `删除失败：${err instanceof Error ? err.message : "请稍后重试"}`);
    } finally {
      endPaperAction(paperId);
    }
  };

  const handleCancelPaperJob = useCallback(async (paperId: string) => {
    if (!beginPaperAction(paperId)) return;
    try {
      const { cancelled } = await api.cancelPaperJob(paperId);
      await Promise.all([
        refreshLibrary(),
        activePaperIdRef.current === paperId ? refreshState() : undefined,
      ]);
      if (cancelled) pushToast("success", "已取消任务");
      else pushToast("info", "当前没有可取消的任务");
    } catch (err) {
      pushToast("error", `取消失败：${err instanceof Error ? err.message : "请稍后重试"}`);
    } finally {
      endPaperAction(paperId);
    }
  }, [beginPaperAction, endPaperAction, refreshLibrary, refreshState, pushToast]);

  const handleResumeJob = useCallback(async () => {
    if (!paper) return;
    const action = paper.pipeline_state === "failed" ? "重试" : "继续翻译";
    try {
      await api.resumePaper(paper.id);
      await refreshState();
      pushToast("success", `已${action}`);
    } catch (err) {
      pushToast("error", `${action}失败：${err instanceof Error ? err.message : ""}`);
    }
  }, [paper, refreshState, pushToast]);

  const handleRetranslateHtml = useCallback(async () => {
    if (!paper) return;
    try {
      await api.retranslatePaper(paper.id);
      await refreshState();
      pushToast("info", "已开始重新翻译");
    } catch (err) {
      pushToast("error", `重新翻译失败：${err instanceof Error ? err.message : ""}`);
    }
  }, [paper, refreshState, pushToast]);

  const handleFallbackPdf = useCallback((paperId: string, automatic: boolean): Promise<boolean> => {
    const pending = autoPdfRequests.current;
    const previous = automatic ? pending.get(paperId) : undefined;
    if (previous) return previous;
    if (activePaperIdRef.current !== paperId || readerLockedRef.current) return Promise.resolve(false);
    const request = api.fallbackPdf(paperId).then(async () => {
      if (activePaperIdRef.current === paperId) {
        await refreshState();
        if (!automatic) pushToast("info", "已开始重新生成双语 PDF");
      }
      return true;
    }, (err: unknown) => {
      if (!automatic && activePaperIdRef.current === paperId) {
        pushToast("error", `启动失败：${err instanceof Error ? err.message : ""}`);
      }
      return false;
    }).finally(() => {
      if (automatic) pending.delete(paperId);
    });
    if (automatic) pending.set(paperId, request);
    return request;
  }, [refreshState, pushToast]);

  const handleRetranslateBlock = useCallback(
    async (blockId: string, hint?: string) => {
      if (!paper) return;
      setRetranslatingBlockIds((prev) => new Set(prev).add(blockId));
      try {
        const updated = await api.retranslateBlock(paper.id, blockId, { hint: hint ?? null });
        replaceSingleBlock(updated);
        pushToast("success", "该段已重新翻译");
      } catch (err) {
        pushToast("error", `重新翻译失败：${err instanceof Error ? err.message : ""}`);
      } finally {
        setRetranslatingBlockIds((prev) => {
          const next = new Set(prev);
          next.delete(blockId);
          return next;
        });
      }
    },
    [paper, replaceSingleBlock, pushToast],
  );

  // Annotations & Proper Nouns
  const handleCreateAnnotation = useCallback(
    async (payload: AnnotationCreate): Promise<Annotation | null> => {
      if (!paper || activePaperIdRef.current !== paper.id) return null;
      try {
        const created = await api.createAnnotation(paper.id, payload);
        if (activePaperIdRef.current !== paper.id) return null;
        setAnnotations((prev) => [created, ...prev.filter((ann) => ann.id !== created.id)]);
        pushToast("success", payload.kind === "insight" || payload.note_md ? "已保存笔记" : "已高亮");
        return created;
      } catch (err) {
        if (activePaperIdRef.current === paper.id) {
          pushToast("error", `保存失败：${err instanceof Error ? err.message : ""}`);
        }
        return null;
      }
    },
    [paper, setAnnotations, pushToast],
  );

  const handleUpdateAnnotation = useCallback(
    async (annotationId: string, patch: { color?: AnnotationColor; note_md?: string }) => {
      try {
        const updated = await api.updateAnnotation(annotationId, patch);
        setAnnotations((prev) => prev.map((a) => (a.id === annotationId ? updated : a)));
        pushToast("success", "笔记已更新");
      } catch (err) {
        pushToast("error", `更新失败：${err instanceof Error ? err.message : ""}`);
      }
    },
    [setAnnotations, pushToast],
  );

  const handleDeleteAnnotation = useCallback(
    async (annotationId: string) => {
      try {
        await api.deleteAnnotation(annotationId);
        setAnnotations((prev) => prev.filter((a) => a.id !== annotationId));
        pushToast("info", "已删除笔记");
      } catch (err) {
        pushToast("error", `删除失败：${err instanceof Error ? err.message : ""}`);
      }
    },
    [setAnnotations, pushToast],
  );

  const handleAddGlossaryTerm = useCallback(
    async (source: string) => {
      const clean = source.trim();
      if (!clean) return;
      try {
        await api.createGlossaryTerm({
          category: "Custom",
          source: clean,
          target: "",
          keep_english: true,
          enabled: true,
          note: "阅读时添加",
        });
        pushToast("success", `已加入专有名词：${clean}`);
      } catch (err) {
        pushToast("error", `添加失败：${err instanceof Error ? err.message : ""}`);
      }
    },
    [pushToast],
  );

  // =========================================================================
  // AI-Native In-Situ Inline Explain + Zero-Prompt Contextual Questions
  // =========================================================================

  const patchInlineEntry = useCallback(
    (
      paperId: string,
      blockId: string,
      updater: (prev: InlineExplainEntry | undefined) => InlineExplainEntry | null,
    ) => {
      setInlineByPaper((prev) => {
        if (deletedPaperIds.has(paperId)) return prev;
        const paperMap = { ...(prev[paperId] ?? {}) };
        const nextEntry = updater(paperMap[blockId]);
        if (nextEntry === null) {
          delete paperMap[blockId];
        } else {
          paperMap[blockId] = nextEntry;
        }
        return { ...prev, [paperId]: paperMap };
      });
    },
    [],
  );

  const runInlineExplainCall = useCallback(
    async (params: {
      paperId: string;
      blockId: string;
      sessionId: number;
      selectedText: string | null;
      formulaLatex: string | null;
      selectionAnchor: InlineSelectionAnchor | null;
      question: string | null;
      history: InlineTurn[];
      anchorLabel: string;
      preserveSuggestions?: boolean;
    }) => {
      const {
        paperId,
        blockId,
        sessionId,
        selectedText,
        formulaLatex,
        selectionAnchor,
        question,
        history,
        anchorLabel,
        preserveSuggestions = true,
      } = params;

      const reqId = ++inlineSeqRef.current;
      const nextHistory: InlineTurn[] = question
        ? [...history, { role: "user", content: question }]
        : history;

      patchInlineEntry(paperId, blockId, (prev) => ({
        sessionId,
        activeReqId: reqId,
        blockId,
        anchorLabel: anchorLabel || prev?.anchorLabel || "",
        selectedText,
        formulaLatex,
        selectionAnchor,
        collapsed: false,
        loading: true,
        suggestLoading: false,
        savingNote: false,
        error: null,
        suggestedQuestions: preserveSuggestions ? (prev?.suggestedQuestions ?? []) : [],
        history: nextHistory,
        latestResponse: prev && prev.sessionId === sessionId ? prev.latestResponse : null,
        savedNote: false,
      }));

      try {
        const res = await api.inlineExplain({
          paper_id: paperId,
          block_id: blockId,
          selected_text: selectedText,
          formula_latex: formulaLatex,
          question,
          history,
        });

        patchInlineEntry(paperId, blockId, (prev) => {
          if (!prev || prev.sessionId !== sessionId || prev.activeReqId !== reqId) return prev ?? null;
          const updatedHistory: InlineTurn[] = [
            ...prev.history,
            { role: "assistant", content: res.answer_md },
          ];
          return {
            ...prev,
            loading: false,
            error: null,
            latestResponse: res,
            history: updatedHistory,
            savedNote: false,
          };
        });
      } catch (err) {
        patchInlineEntry(paperId, blockId, (prev) => {
          if (!prev || prev.sessionId !== sessionId || prev.activeReqId !== reqId) return prev ?? null;
          return {
            ...prev,
            loading: false,
            error: err instanceof Error ? err.message : "解读失败，请稍后重试",
          };
        });
      }
    },
    [patchInlineEntry],
  );

  const handleOpenInlineFormula = useCallback(
    ({ blockId, latex }: { blockId: string; latex: string }) => {
      if (!paper) return;
      const sessionId = ++inlineSeqRef.current;
      void runInlineExplainCall({
        paperId: paper.id,
        blockId,
        sessionId,
        selectedText: null,
        formulaLatex: latex,
        selectionAnchor: null,
        question: null,
        history: [],
        anchorLabel: "数学公式",
        preserveSuggestions: false,
      });
    },
    [paper, runInlineExplainCall],
  );

  const handleOpenInlineSelection = useCallback(
    ({
      blockId,
      selectedText,
      selectionAnchor,
    }: {
      blockId: string;
      selectedText: string;
      selectionAnchor: InlineSelectionAnchor;
    }) => {
      if (!paper) return;
      const sessionId = ++inlineSeqRef.current;
      const compact = selectedText.replace(/\s+/g, " ").trim();
      void runInlineExplainCall({
        paperId: paper.id,
        blockId,
        sessionId,
        selectedText: compact,
        formulaLatex: null,
        selectionAnchor,
        question: null,
        history: [],
        anchorLabel: compact.length > 26 ? `${compact.slice(0, 26)}…` : compact,
        preserveSuggestions: false,
      });
    },
    [paper, runInlineExplainCall],
  );

  const handleOpenInlineSuggest = useCallback(
    async (block: PaperBlock) => {
      if (!paper) return;
      const paperId = paper.id;
      const existing = inlineByPaperRef.current[paperId]?.[block.block_id];
      if (existing) {
        patchInlineEntry(paperId, block.block_id, (prev) =>
          prev ? { ...prev, collapsed: false } : null,
        );
        return;
      }

      const sessionId = ++inlineSeqRef.current;
      const reqId = ++inlineSeqRef.current;

      patchInlineEntry(paperId, block.block_id, () => ({
        sessionId,
        activeReqId: reqId,
        blockId: block.block_id,
        anchorLabel: block.section_title || "当前段落",
        selectedText: null,
        formulaLatex: null,
        selectionAnchor: null,
        collapsed: false,
        loading: false,
        suggestLoading: true,
        savingNote: false,
        error: null,
        suggestedQuestions: [],
        history: [],
        latestResponse: null,
        savedNote: false,
      }));

      try {
        const res = await api.suggestQuestions({
          paper_id: paperId,
          block_id: block.block_id,
        });
        patchInlineEntry(paperId, block.block_id, (prev) => {
          if (!prev || prev.sessionId !== sessionId || prev.activeReqId !== reqId) return prev ?? null;
          return {
            ...prev,
            suggestLoading: false,
            suggestedQuestions: res.questions,
          };
        });
      } catch (err) {
        patchInlineEntry(paperId, block.block_id, (prev) => {
          if (!prev || prev.sessionId !== sessionId || prev.activeReqId !== reqId) return prev ?? null;
          return {
            ...prev,
            suggestLoading: false,
            error: err instanceof Error ? err.message : "问题生成失败，可直接输入追问",
          };
        });
      }
    },
    [paper, patchInlineEntry],
  );

  const handleInlineAsk = useCallback(
    (blockId: string, question: string) => {
      if (!paper) return;
      const existing = inlineByPaperRef.current[paper.id]?.[blockId];
      const sessionId = existing?.sessionId ?? ++inlineSeqRef.current;
      void runInlineExplainCall({
        paperId: paper.id,
        blockId,
        sessionId,
        selectedText: existing?.selectedText ?? null,
        formulaLatex: existing?.formulaLatex ?? null,
        selectionAnchor: existing?.selectionAnchor ?? null,
        question,
        history: existing?.history ?? [],
        anchorLabel: existing?.anchorLabel ?? "",
      });
    },
    [paper, runInlineExplainCall],
  );

  const handleInlineRetry = useCallback(
    (blockId: string) => {
      if (!paper) return;
      const existing = inlineByPaperRef.current[paper.id]?.[blockId];
      if (!existing) return;
      const lastTurn = existing.history[existing.history.length - 1];
      const retryQuestion = lastTurn?.role === "user" ? lastTurn.content : null;
      const priorHistory =
        lastTurn?.role === "user" ? existing.history.slice(0, -1) : existing.history;

      void runInlineExplainCall({
        paperId: paper.id,
        blockId,
        sessionId: existing.sessionId,
        selectedText: existing.selectedText ?? null,
        formulaLatex: existing.formulaLatex ?? null,
        selectionAnchor: existing.selectionAnchor ?? null,
        question: retryQuestion,
        history: priorHistory,
        anchorLabel: existing.anchorLabel,
      });
    },
    [paper, runInlineExplainCall],
  );

  const handleInlineSaveNote = useCallback(
    async (block: PaperBlock) => {
      if (!paper) return;
      const paperId = paper.id;
      const entry = inlineByPaperRef.current[paperId]?.[block.block_id];
      if (!entry?.latestResponse || entry.savingNote || entry.savedNote) return;

      const targetSessionId = entry.sessionId;
      patchInlineEntry(paperId, block.block_id, (prev) =>
        prev && prev.sessionId === targetSessionId ? { ...prev, savingNote: true } : prev ?? null,
      );

      const noteParts: string[] = [];
      if (entry.latestResponse.key_takeaway) {
        noteParts.push(`**核心结论**：${entry.latestResponse.key_takeaway}`);
      }
      noteParts.push(entry.latestResponse.answer_md);
      const noteMd = noteParts.join("\n\n");

      let payload: AnnotationCreate;
      if (entry.selectionAnchor) {
        payload = {
          block_id: block.block_id,
          target_lang: entry.selectionAnchor.target_lang,
          text_version: entry.selectionAnchor.text_version,
          start_offset: entry.selectionAnchor.start_offset,
          end_offset: entry.selectionAnchor.end_offset,
          selected_text: entry.selectionAnchor.selected_text,
          prefix: entry.selectionAnchor.prefix,
          suffix: entry.selectionAnchor.suffix,
          color: "blue",
          note_md: noteMd,
        };
      } else {
        const zhText =
          (block.active_zh_version === "polished" ? block.polished_zh : null) ||
          block.draft_zh ||
          (block.draft_zh_html ? stripHtmlTags(block.draft_zh_html) : "");
        const enText = block.en_plain || stripHtmlTags(block.en_html);
        const useZh = Boolean(zhText.trim());
        const baseText = (useZh ? zhText : enText).trim();
        const fallbackExcerpt = entry.formulaLatex
          ? `公式：${entry.formulaLatex.slice(0, 48)}`
          : baseText.slice(0, 64);
        payload = {
          kind: "insight",
          block_id: block.block_id,
          target_lang: useZh ? "zh" : "en",
          text_version: block.version,
          start_offset: 0,
          end_offset: 0,
          selected_text: fallbackExcerpt || "段落解读",
          prefix: "",
          suffix: "",
          color: "blue",
          note_md: noteMd,
        };
      }

      const created = await handleCreateAnnotation(payload);
      patchInlineEntry(paperId, block.block_id, (prev) =>
        prev && prev.sessionId === targetSessionId
          ? { ...prev, savingNote: false, savedNote: Boolean(created) }
          : prev ?? null,
      );
    },
    [paper, handleCreateAnnotation, patchInlineEntry],
  );

  const handleInlineToggleCollapse = useCallback(
    (blockId: string) => {
      if (!paper) return;
      patchInlineEntry(paper.id, blockId, (prev) =>
        prev ? { ...prev, collapsed: !prev.collapsed } : null,
      );
    },
    [paper, patchInlineEntry],
  );

  const handleInlineClose = useCallback(
    (blockId: string) => {
      if (!paper) return;
      patchInlineEntry(paper.id, blockId, () => null);
    },
    [paper, patchInlineEntry],
  );

  // Assistant & Formula Breakdown
  const handleAskSelection = useCallback(
    (params: { blockId: string; selectedText: string; scope: "selection" | "block" }) => {
      openRightRail("chat");
      setChatSeed({
        id: Date.now(),
        scope: params.scope,
        blockId: params.blockId,
        selectedText: params.selectedText,
        autoQuestion:
          params.scope === "selection"
            ? "请结合论文上下文，用清晰直白的语言解释这段选中内容："
            : "请帮我梳理这一段落的核心观点与前提假设。",
      });
    },
    [openRightRail],
  );

  const handleAskPdfSelection = useCallback(
    (selectedText: string) => {
      openRightRail("chat");
      setChatSeed({
        id: Date.now(),
        scope: "selection",
        selectedText,
        autoQuestion: "请结合论文上下文解释这段选中的内容：",
      });
    },
    [openRightRail],
  );

  const handleExplainFormula = useCallback(
    async (params: { blockId: string | null; latex: string; surroundingText: string }) => {
      if (!paper) return;
      const reqId = ++formulaReqIdRef.current;
      formulaRequestPaperIdRef.current = paper.id;
      openRightRail("chat");
      setFormulaLoading(true);
      try {
        const res = await api.explainFormula({
          paper_id: paper.id,
          block_id: params.blockId,
          latex: params.latex,
          surrounding_text: params.surroundingText,
        });
        if (deletedPaperIds.has(paper.id)) return;
        const entry: FormulaCardEntry = {
          id: `f_${Date.now()}`,
          blockId: params.blockId,
          result: res,
          createdAt: Date.now(),
        };
        setFormulaCardsByPaper((prev) => ({
          ...prev,
          [paper.id]: [entry, ...(prev[paper.id] ?? [])],
        }));
        if (activePaperIdRef.current === paper.id && rightCollapsedRef.current) {
          setRightBadgeDot(true);
        }
      } catch (err) {
        if (!deletedPaperIds.has(paper.id)) {
          pushToast("error", `公式拆解失败：${err instanceof Error ? err.message : "请稍后重试"}`);
        }
      } finally {
        if (formulaReqIdRef.current === reqId) resetFormulaRequest();
      }
    },
    [paper, openRightRail, pushToast, resetFormulaRequest],
  );

  const handleExport = useCallback(
    async (fmt: "markdown" | "bibtex", action: "copy" | "download") => {
      if (!paper) return;
      try {
        const res = await api.exportPaper(paper.id, fmt);
        if (action === "copy") {
          await navigator.clipboard.writeText(res.content);
          pushToast(
            "success",
            fmt === "markdown" ? "已复制笔记到剪贴板" : "已复制引用 (BibTeX)",
          );
        } else {
          triggerDownload(res.filename, res.content, res.mime_type);
          pushToast("success", `已下载 ${res.filename}`);
        }
      } catch (err) {
        pushToast("error", `导出失败：${err instanceof Error ? err.message : ""}`);
      }
    },
    [paper, pushToast],
  );

  const handleConfirmBookmarklet = useCallback(async () => {
    if (!bookmarkletConfirm) return;
    setBookmarkletConfirm((prev) => (prev ? { ...prev, submitting: true } : null));
    try {
      const res = await api.submitBookmarklet({
        url: bookmarkletConfirm.url,
        title: bookmarkletConfirm.title,
        token: clientToken,
        auto_start: true,
      });
      if (res.status === "error" || !res.paper_id) {
        throw new Error(res.error || "请稍后重试");
      }
      await refreshLibrary();
      navigatePaper(res.paper_id, "replace");
      setBookmarkletConfirm(null);
      pushToast("success", res.deduplicated ? "已在论文库中，已为你打开" : "已添加，正在准备");
    } catch (err) {
      setBookmarkletConfirm((prev) => (prev ? { ...prev, submitting: false } : null));
      pushToast("error", `添加失败：${err instanceof Error ? err.message : "请稍后重试"}`);
    }
  }, [bookmarkletConfirm, clientToken, refreshLibrary, navigatePaper, pushToast]);

  const recentPapers = useMemo(() => {
    const byId = new Map(papers.map((item) => [item.id, item]));
    const recentlyOpened = recentPaperIds.flatMap((id) => {
      const item = byId.get(id);
      if (!item) return [];
      byId.delete(id);
      return [item];
    });
    return [...recentlyOpened, ...[...byId.values()].sort(compareLastOpened)].slice(0, 8);
  }, [papers, recentPaperIds]);

  const handlePublicSourceChanged = async () => {
    const sourcePapers = await api.listPapers({ sort: sortRef.current });
    libraryReqRef.current += 1;
    if (previewParams && !selectedPaperId && sourcePapers[0]) navigatePaper(sourcePapers[0].id, "replace");
    if (!previewParams) {
      if (selectedPaperId) navigatePaper(null, "replace");
      setRecentPaperIds([]);
      setFocusByPaper({});
      setLayoutHintsByPaper({});
      setLibraryFocalPaper(null);
      setLibraryRevision((value) => value + 1);
      openedAtByPaper.current.clear();
      savedReadingPositions.current.clear();
    }
    libraryReadyRef.current = true;
    librarySnapshotRef.current = new Map(sourcePapers.map((item) => [item.id, item.pipeline_state]));
    setPapers(sourcePapers);
    setBootError(null);
  };

  const handleBackupImported = async () => {
    if (publicMode) {
      savedReadingPositions.current.clear();
      openedAtByPaper.current.clear();
    }
    await refreshLibrary();
    if (selectedPaperId) await refreshState();
  };

  const closeOnboarding = () => {
    writeLocalValue("pf_onboarding_dismissed", "1");
    setOnboardingOpen(false);
  };
  const applySettings = (next: Settings) => {
    setSettings(next);
    if (next.base_url.trim()) setDiscoverLlmAvailable(true);
  };

  const currentFormulaCards = paper ? (formulaCardsByPaper[paper.id] ?? []) : [];
  const currentInlineEntries = (paper && inlineByPaper[paper.id]) || EMPTY_INLINE_ENTRIES;
  const activePdfScroll = pdfScroll?.paperId === paper?.id ? pdfScroll : null;

  if (booting) {
    return (
      <div
        style={{
          height: "100vh",
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "center",
          gap: 14,
          color: "var(--pf-text-secondary)",
        }}
      >
        <BrandMark size={40} />
        <div style={{ display: "inline-flex", alignItems: "center", gap: 8, fontSize: 13 }}>
          <Loader2 size={14} className="pf-spin" color="var(--pf-accent)" />
          <span>正在准备 PaperFlow…</span>
        </div>
      </div>
    );
  }

  const handleRetryPublicBoot = async () => {
    if (bootRetryingRef.current) return;
    bootRetryingRef.current = true;
    setBootRetrying(true);
    try {
      await handlePublicSourceChanged();
    } catch (err) {
      if (mountedRef.current) {
        setBootError(err instanceof Error ? err.message : "社区数据暂不可用，请稍后重试");
      }
    } finally {
      bootRetryingRef.current = false;
      if (mountedRef.current) setBootRetrying(false);
    }
  };

  if (bootError && !publicMode) {
    return (
      <div
        style={{
          height: "100vh",
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "center",
          gap: 12,
          padding: 24,
        }}
      >
        <BrandMark size={40} />
        <h2 style={{ margin: 0, fontSize: 17, fontWeight: 620 }}>无法连接到 PaperFlow 服务</h2>
        <div role="alert" style={{ color: "var(--pf-text-secondary)", fontSize: 13, textAlign: "center", maxWidth: 420 }}>
          {bootError}
        </div>
        <button
          type="button"
          className="pf-btn pf-btn-primary"
          disabled={bootRetrying}
          aria-busy={bootRetrying}
          onClick={() => void handleRetryBoot()}
        >
          {bootRetrying && <Loader2 size={14} className="pf-spin" aria-hidden="true" />}
          <span>{bootRetrying ? "正在重试连接…" : "重试连接"}</span>
        </button>
      </div>
    );
  }

  return (
    <div className="pf-app">
      <button type="button" className="pf-mobile-rail-scrim pf-transition-scrim" aria-label="关闭侧边栏"
        data-open={!effectiveRightCollapsed || undefined} inert={effectiveRightCollapsed}
        onClick={() => isDiscover ? setDiscoverPreviewItem(null) : toggleRightRail()} />
      <main ref={setCenterPane}
        className={`pf-center-pane${canToggleToc ? " has-reader-toc" : ""}${canUseFocus && focusActive ? " has-focus-hud" : ""}`}>
        <TopBar
          paper={paper}
          previewPr={previewParams?.pr}
          onLocalDeploy={() => setLocalDeployOpen(true)}
          onShareCommunity={paper ? () => setSharePaper(paper) : undefined}
          paperId={selectedPaperId}
          primary={readerChromeProcessing}
          home={isHome ? {
            paperCount: papers.length,
            onTabChange: handleHomeTabChange,
            onSettings: () => setSettingsModal({ open: true, tab: "settings" }),
            ...(isDiscover ? {
              tab: "discover",
              expanded: discoverScrollState !== "top" && !discoverSearchVisible,
              onScrollToTop: () => setDiscoverTopRequest((request) => request + 1),
              onSearch: focusDiscoverSearch,
              channel: discoverChannel,
              remoteSearchActive: discoverRemoteSearchActive,
              onChannelChange: handleDiscoverChannelSelect,
            } : {
              tab: "library",
              expanded: libraryScrollState !== "top" && !libraryOmniVisible,
              onScrollToTop: () => setLibraryTopRequest((request) => request + 1),
              onSearch: () => setCommandPalette({}),
              scope: libraryScope,
              scopeOptions,
              onScopeChange: setScopeFilter,
            }),
          } : null}
          recentPapers={recentPapers}
          onSelectPaper={handleSelectPaper}
          onOpenLibrary={handleOpenLibrary}
          overlayOpen={anyModalOrLightboxOpen}
          tocOpen={tocOpen}
          tocDocked={tocDocked}
          canToggleToc={canToggleToc}
          tocButtonRef={tocButtonRef}
          rightCollapsed={effectiveRightCollapsed}
          rightBadgeDot={rightBadgeDot}
          viewMode={viewMode}
          palette={palette}
          themeMode={settings.theme}
          fontSize={fontSize}
          readingProgress={viewMode === "pdf" ? (activePdfScroll?.progress ?? 0) / 100 : readingProgress}
          activeHeadingTitle={viewMode === "pdf" ? `第 ${activePdfScroll?.page ?? 1} 页` : activeHeading.title}
          activeHeadingNum={viewMode === "pdf" ? "" : activeHeading.number}
          scrolled={
            isHome
              ? (isDiscover ? discoverScrollState === "scrolled" : libraryScrollState !== "top")
              : !readerChromeProcessing &&
                Boolean(paper && (viewMode === "pdf" ? activePdfScroll?.scrolled : readerScrolled))
          }
          canUseFocus={canUseFocus}
          focusActive={focusActive}
          focusLoading={focusLoading}
          focusReady={Boolean(currentFocusMap?.items.length)}
          paperActions={paperForActions ? {
            busy: pendingPaperActions.has(paperForActions.id),
            onDelete: () => setDeletePaperTarget(paperForActions),
            onCancel: canCancelCurrentJob ? () => void handleCancelPaperJob(paperForActions.id) : undefined,
          } : null}
          pdfModeSlotRef={setPdfModeSlot}
          onToggleToc={toggleToc}
          onToggleRight={toggleRightRail}
          onToggleFocus={() => void handleToggleFocus()}
          onViewModeChange={handleViewModeChange}
          onPaletteChange={(next) => { if (next !== palette) applyAppearanceChange(() => setPalette(next)); }}
          onThemeModeChange={(m) => void handleThemeModeChange(m)}
          onFontSizeChange={setFontSize}
          onResumeJob={() => void handleResumeJob()}
          onRetranslateHtml={() => void handleRetranslateHtml()}
          onExport={(fmt, act) => void handleExport(fmt, act)}
        />

        {canToggleToc && paper && (
          <ReaderTocNav items={paper.toc} activeSectionId={activeTocSectionId}
            docked={tocDocked} open={tocOpen} onJumpToBlock={handleJumpToBlock} onClose={closeTocDrawer} />
        )}

        <AnimatePresence initial={false}>
        <WorkspaceView key={isHome ? homeTab : viewMode === "pdf" && !readerLocked ? "pdf" : "reader"}>
        {isDiscover ? (
          <Suspense fallback={<div className="pf-reader-waiting" role="status">
            <Loader2 size={16} className="pf-spin" /> 正在打开发现…
          </div>}>
            <DiscoverCanvas
              initialSearch={discoverInitialSearch}
              channel={discoverChannel}
              channelSelectRequest={discoverChannelSelectRequest}
              communitySubsource={discoverCommunitySubsource}
              windowRange={discoverWindow}
              venue={discoverVenue}
              venueYear={discoverVenueYear}
              tier={discoverTier}
              venues={discoverVenues}
              activeInterest={discoverActiveInterest}
              interests={discoverInterests}
              profileHash={discoverProfileHash}
              llmAvailable={discoverLlmAvailable}
              enrichmentByKey={discoverEnrichmentByKey}
              selectedPreviewKey={discoverPreviewItem?.canonical_key ?? null}
              scrollToTopRequest={discoverTopRequest}
              searchInputRef={discoverSearchInput}
              onSearchVisibilityChange={setDiscoverSearchVisible}
              onRemoteSearchActiveChange={setDiscoverRemoteSearchActive}
              interactionPaused={anyModalOrLightboxOpen}
              papers={libraryPapers}
              communitySourceUrl={settings.community_source_url ?? ""}
              onCommunityImported={handleCommunityImported}
              onOpenCommunitySettings={() => setSettingsModal({ open: true, tab: "settings", section: "community" })}
              processingByPaper={processing.library}
              justCompletedPaperIds={justCompletedPaperIds}
              importingKeys={discoverImportingKeys}
              importedKeyToPaperId={importedKeyToPaperId}
              deletedPaperIds={deletedPaperIds}
              onCommunitySubsourceChange={setDiscoverCommunitySubsource}
              onWindowChange={setDiscoverWindow}
              onVenueChange={handleDiscoverVenueChange}
              onVenueYearChange={handleDiscoverVenueYearChange}
              onTierChange={setDiscoverTier}
              savingInterests={discoverSavingInterests}
              onChannelChange={setDiscoverChannel}
              onActiveInterestChange={setDiscoverActiveInterest}
              onAddInterest={handleDiscoverAddInterest}
              onRemoveInterest={handleDiscoverRemoveInterest}
              onFeedMeta={handleDiscoverFeedMeta}
              onEnrichmentsMerged={handleDiscoverEnrichmentsMerged}
              onSelectPreview={handleSelectDiscoverPreview}
              onImportItem={handleDiscoverImport}
              onOpenPaper={handleSelectPaper}
              onScrollStateChange={setDiscoverScrollState}
            />
          </Suspense>
        ) : isHome && bootError ? (
          <div className="pf-reader-waiting">
            <p role="alert">{bootError}</p>
            <button
              type="button"
              className="pf-btn pf-btn-soft"
              disabled={bootRetrying}
              aria-busy={bootRetrying}
              onClick={() => void handleRetryPublicBoot()}
            >
              {bootRetrying && <Loader2 size={14} className="pf-spin" aria-hidden="true" />}
              <span>{bootRetrying ? "正在重试…" : "重试"}</span>
            </button>
          </div>
        ) : isHome ? (
          <HomeLibraryCanvas
            key={libraryRevision}
            papers={libraryPapers}
            sort={paperSort}
            scope={libraryScope}
            scopeOptions={scopeOptions}
            onScopeChange={setScopeFilter}
            processingByPaper={processing.library}
            pendingPaperActions={pendingPaperActions}
            justCompletedPaperIds={justCompletedPaperIds}
            savingRatings={savingRatings}
            scrollToTopRequest={libraryTopRequest}
            shortcutsPaused={anyModalOrLightboxOpen}
            onSortChange={handlePaperSort}
            onSelectPaper={handleSelectPaper}
            onToggleStar={handleToggleStar}
            onDeletePaper={setDeletePaperTarget}
            onCancelPaperJob={handleCancelPaperJob}
            onRatePaper={handleRatePaper}
            onDropFiles={(files) => void handleDropFiles(files)}
            onOpenBatchIngest={() => setIngestOpen(true)}
            onFocalPaperChange={setLibraryFocalPaper}
            onFocalScrollChange={onLibraryFocalScrollChange}
            onIngested={handleOmniIngested}
            onCommunityImported={!publicMode && settings.community_source_url ? handleCommunityImported : undefined}
            omniInputRef={libraryOmniInput}
            onOmniVisibilityChange={setLibraryOmniVisible}
            onAskLibrary={(question) => setCommandPalette({ question })}
            onSearchDiscover={handleSearchDiscover}
            onToast={pushToast}
            onScrollStateChange={setLibraryScrollState}
          />
        ) : !paper && (paperLoading || syncedPaper) ? (
          <div
            style={{
              flex: 1,
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              gap: 8,
              color: "var(--pf-text-secondary)",
            }}
          >
            <Loader2 size={16} className="pf-spin" color="var(--pf-accent)" />
            <span>正在打开论文…</span>
          </div>
        ) : paperError && !paper ? (
          <div style={{ padding: 40, textAlign: "center" }}>
            <div style={{ color: "var(--pf-danger)", marginBottom: 12 }}>{paperError}</div>
            <button type="button" className="pf-btn" onClick={() => void refreshState()}>
              重新加载
            </button>
          </div>
        ) : paper ? (
          viewMode === "pdf" && !readerLocked ? (
            <Suspense fallback={<div className="pf-reader-waiting pf-pdf-waiting" role="status">
              <Loader2 size={16} className="pf-spin" /> 正在打开 PDF…
            </div>}>
              <PdfReaderCanvas
                key={`pdf:${paper.id}`}
                paper={paper}
                activeJob={activeJob}
                processing={processing.current}
                modeSlot={pdfModeSlot}
                onScrollStatus={handlePdfScroll}
                onFallbackPdf={handleFallbackPdf}
                onAskPdfSelection={handleAskPdfSelection}
                onAddGlossaryTerm={handleAddGlossaryTerm}
                onToast={pushToast}
              />
            </Suspense>
          ) : (
            <HtmlReaderCanvas
              key={`html:${paper.id}`}
              paper={paper}
              activeJob={activeJob}
              processing={processing.current}
              papers={papers}
              blocks={blocks}
              annotations={annotations}
              layoutHints={layoutHintsByPaper[paper.id] ?? null}
              retranslatingBlockIds={retranslatingBlockIds}
              pinnedBlockIds={pinnedBlockIds}
              pinnedKeys={pinnedKeys}
              onOpenPaperInsight={handleOpenPaperInsight}
              onIngestReference={handleIngestReference}
              jumpRequest={jumpRequest}
              focusActive={focusActive}
              focusFilter={focusFilter}
              focusItemsByBlockId={focusItemsByBlockId}
              currentFocusBlockId={currentFocusBlockId}
              focusCounter={`${currentFocusIndex + 1} / ${filteredFocusItems.length}`}
              onFocusPick={handleFocusPick}
              inlineEntries={currentInlineEntries}
              onActiveSectionChange={setActiveTocSectionId}
              onReadingProgressChange={handleReadingProgressChange}
              onScrolledChange={setReaderScrolled}
              onUnveilingChange={handleUnveilingChange}
              onPersistReadingPosition={handlePersistReadingPosition}
              onUnanchoredChange={handleAnnotationAnchors}
              onRetranslateBlock={handleRetranslateBlock}
              onCreateAnnotation={handleCreateAnnotation}
              onAddGlossaryTerm={handleAddGlossaryTerm}
              onAskSelection={handleAskSelection}
              onExplainFormula={handleExplainFormula}
              onOpenInlineFormula={handleOpenInlineFormula}
              onOpenInlineSelection={handleOpenInlineSelection}
              onOpenInlineSuggest={handleOpenInlineSuggest}
              onInlineAsk={handleInlineAsk}
              onInlineRetry={handleInlineRetry}
              onInlineSaveNote={handleInlineSaveNote}
              onInlineToggleCollapse={handleInlineToggleCollapse}
              onInlineClose={handleInlineClose}
              onTogglePinVisual={handleTogglePinVisual}
              onVisualLightboxOpenChange={setVisualLightboxOpen}
              onResumeJob={() => void handleResumeJob()}
              onToast={pushToast}
            />
          )
        ) : null}
        </WorkspaceView>
        </AnimatePresence>

        <AnimatePresence initial={false}>
        {canUseFocus && focusActive && orderedFocusItems.length > 0 && (
          <FocusHud items={filteredFocusItems} allItems={orderedFocusItems}
            index={currentFocusIndex} filter={focusFilter} loading={focusLoading}
            onFilter={handleFocusFilter} onPick={handleFocusPick} onStep={handleStepFocus}
            onRefresh={() => void handleRefreshFocus()} onExit={exitFocus} />
        )}
        </AnimatePresence>

        {/* Floating Frosted Pinned Figure Dock */}
        {paper && !readerLocked && <PinnedVisualDock
          key={`pinned:${paper?.id ?? "none"}`}
          visuals={currentPaperPinned}
          expanded={pinnedDockExpanded}
          activeVisualId={activePinnedId}
          onExpandedChange={setPinnedDockExpanded}
          onActiveVisualChange={setActivePinnedId}
          onJumpToBlock={handleJumpToBlock}
          onUnpinVisual={handleUnpinVisual}
          onLightboxOpenChange={setPinnedLightboxOpen}
        />}
      </main>

        <div className={`pf-rail-slot pf-right-slot${effectiveRightCollapsed ? " collapsed" : ""}`}>
          {!effectiveRightCollapsed && !mobileRails && (
            <div
              className="pf-rail-resizer"
              role="separator"
              tabIndex={0}
              aria-orientation="vertical"
              aria-label="调整右侧边栏宽度"
              aria-valuemin={MIN_RIGHT_WIDTH}
              aria-valuemax={maxRightWidth}
              aria-valuenow={rightWidth}
              title="拖动调整宽度，双击恢复默认"
              onPointerDown={startRailResize}
              onDoubleClick={resetRailWidth}
              onKeyDown={resizeRailWithKey}
            />
          )}

          <AnimatePresence initial={false}>
          {isDiscover && (
            <DiscoverRailSurface key="discover-preview">
            <Suspense fallback={null}>
              <DiscoverPreviewDrawer
                collapsed={!discoverPreviewItem}
                item={activeDrawerItem}
                status={drawerItemStatus}
                llmAvailable={discoverLlmAvailable}
                onClose={() => setDiscoverPreviewItem(null)}
                communityHit={discoverCommunityHit?.key === activeDrawerItem?.canonical_key ? discoverCommunityHit?.hit : undefined}
                onCommunityImported={async (result) => {
                  if (discoverCommunityHit) setImportedKeyToPaperId((current) => ({ ...current, [discoverCommunityHit.key]: result.paper_id }));
                  setDiscoverCommunityHit(null);
                  await handleCommunityImported(result);
                }}
                onParseItem={(item) => { setDiscoverCommunityHit(null); void parseDiscoverPaper(item); }}
                onImportItem={(item) => void handleDiscoverImport(item)}
                onOpenPaper={(pid) => handleSelectPaper(pid)}
                onEnrichmentMerged={handleDiscoverEnrichmentsMerged}
              />
            </Suspense>
            </DiscoverRailSurface>
          )}
          </AnimatePresence>

          {!isHome && <div className="pf-rail-surface"><RightRail
            collapsed={effectiveRightCollapsed}
            activeTab={rightTab}
            onTabChange={setRightTab}
            onCollapse={toggleRightRail}
            paper={paper}
            primaryProcessing={primaryProcessing}
            activeSectionTitle={activeSectionTitle}
            blocks={blocks}
            annotations={annotations}
            unanchoredIds={unanchoredIds}
            relocatedNotes={relocatedNotes}
            chatSeed={chatSeed}
            formulaCards={currentFormulaCards}
            formulaLoading={formulaLoading}
            onDismissFormulaCard={(id) => {
              if (!paper) return;
              setFormulaCardsByPaper((prev) => ({
                ...prev, [paper.id]: (prev[paper.id] ?? []).filter((card) => card.id !== id),
              }));
            }}
            diagramRefreshKey={diagramRefreshKey}
            onClearChatSeed={() => setChatSeed(null)}
            onJumpToBlock={handleJumpToBlock}
            onJumpToSection={handleJumpToSection}
            onCreateAnnotation={handleCreateAnnotation}
            onUpdateAnnotation={handleUpdateAnnotation}
            onDeleteAnnotation={handleDeleteAnnotation}
            onExportNotes={() => void handleExport("markdown", "download")}
            onBlogGenerated={(paperId, blogMd, insight) =>
              setPaper((prev) => (prev?.id === paperId ? { ...prev, blog_md: blogMd, insight } : prev))
            }
            onModalOpenChange={setRightRailModalOpen}
            onToast={pushToast}
          /></div>}
        </div>

      {/* Global Command Palette & Omni-Ask (Cmd+K) */}
      <CommandPalette
        open={cmdkOpen}
        initialQuestion={commandPalette?.question}
        checkCommunityEnabled={!publicMode && Boolean(settings.community_source_url)}
        onCommunityImported={handleCommunityImported}
        onIngested={handleOmniIngested}
        onToast={pushToast}
        discoverMode={isDiscover}
        hasDiscoverPreview={Boolean(discoverPreviewItem)}
        papers={papers}
        currentPaperId={selectedPaperId}
        readerLocked={readerLocked}
        canToggleToc={canToggleToc}
        canUseFocus={canUseFocus}
        focusActive={focusActive}
        resolvedTheme={resolvedTheme}
        onClose={() => setCommandPalette(null)}
        onSelectPaper={handleSelectPaper}
        onViewModeChange={handleViewModeChange}
        onToggleToc={toggleToc}
        onToggleRight={() => {
          if (isDiscover) setDiscoverPreviewItem(null);
          else toggleRightRail();
        }}
        onToggleFocus={() => void handleToggleFocus()}
        onOpenInterpretation={handleOpenInterpretation}
        onOpenBatchIngest={() => setIngestOpen(true)}
        onOpenSettings={(tab) => setSettingsModal({ open: true, tab })}
        onToggleTheme={handleToggleTheme}
      />

      {/* Add Paper Modal (N) */}
      {!publicMode && <BatchIngestModal
        open={ingestOpen}
        checkCommunityEnabled={Boolean(settings.community_source_url)}
        llmUnconfigured={isLlmUnconfigured(settings)}
        onOpenSettings={() => {
          setIngestOpen(false);
          setSettingsModal({ open: true, tab: "settings" });
        }}
        onOpenOnboarding={() => {
          setIngestOpen(false);
          setOnboardingOpen(true);
        }}
        onCommunityImported={handleCommunityImported}
        onClose={() => setIngestOpen(false)}
        onIngested={(items, tagsRequested) => handleIngestedBatch(items, { stayInLibrary: isHome && !isDiscover, tagsRequested })}
        onOpenPaper={(pid) => handleSelectPaper(pid)}
      />}

      <AnimatePresence initial={false}>
        {publicMode && localDeployOpen && <LocalDeployModal key="deploy" onClose={() => setLocalDeployOpen(false)} />}
        {!publicMode && sharePaper && <CommunityShareModal key={sharePaper.id} paper={sharePaper}
          gateway={settings.community_gateway_url} onClose={() => setSharePaper(null)} />}
        {!publicMode && onboardingOpen && <OnboardingModal key="onboarding" onClose={closeOnboarding}
          onSettingsSaved={applySettings} onImported={handleCommunityImported} />}
      </AnimatePresence>

      {/* Settings & Proper Nouns Modal (, / G) */}
      <AnimatePresence initial={false}>
      {settingsModal.open && (
        <Suspense key="settings" fallback={null}>
          <SettingsGlossaryModal
            open={settingsModal.open}
            initialTab={settingsModal.tab}
            initialSection={settingsModal.section}
            settings={settings}
            clientToken={clientToken}
            onClose={() => setSettingsModal((prev) => ({ ...prev, open: false }))}
            onSettingsSaved={applySettings}
            onSourceChanged={handlePublicSourceChanged}
            onBackupImported={handleBackupImported}
            onToast={pushToast}
          />
        </Suspense>
      )}

      </AnimatePresence>

      {/* External Link Security Confirmation Dialog */}
      <AnimatePresence initial={false}>
      {bookmarkletConfirm && (
        <BookmarkletConfirmModal
          url={bookmarkletConfirm.url}
          submitting={bookmarkletConfirm.submitting}
          onConfirm={() => void handleConfirmBookmarklet()}
          onCancel={() => setBookmarkletConfirm(null)}
        />
      )}

      </AnimatePresence>

      <ToastHost theme={resolvedTheme} />
      <AnimatePresence>
      {deletePaperTarget && (
        <DeletePaperDialog
          key={deletePaperTarget.id}
          title={deletePaperTarget.title_zh || deletePaperTarget.title || deletePaperTarget.input_raw}
          submitting={pendingPaperActions.has(deletePaperTarget.id)}
          onDismiss={dismissDeletePaper}
          onConfirm={() => void handleDeletePaper()}
        />
      )}
      </AnimatePresence>
    </div>
  );
}
