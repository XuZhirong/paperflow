import { getGithubRepo, isPublicMode } from "../lib/runtime";
import { ChromeButton, PopoverSurface } from "./MotionSurfaces";
import { GithubIcon } from "./GithubIcon";
import { MOTION, usePrefersReducedMotion, viewVariants } from "../lib/motion";
import {
  ArrowLeft, BookOpen, Check, ChevronDown, Copy, Download, FileCode2, Focus, Share2,
  ListTree, Loader2, MoreHorizontal, Palette, PanelRight, Play, RefreshCw,
  Search, Settings, Square, Trash2,
} from "lucide-react";
import { AnimatePresence, m } from "motion/react";
import { useEffect, useLayoutEffect, useRef, useState, type Ref, type RefCallback } from "react";
import { DISCOVER_CHANNELS, type LibraryScope } from "../lib/homeNavigation";
import type { DiscoverChannel, PaperDetail, PaperSummary, ThemeMode } from "../types/api";
import type { ColorPalette, HomeTab, ReaderViewMode } from "../types/ui";
import { PaperFlowWordmark } from "./BrandMark";
import { GlassSelect } from "./GlassSelect";
import { READER_TOC_ID } from "./ReaderTocNav";
import { SegmentedControl } from "./SegmentedControl";

type HomeChrome = {
  paperCount: number;
  expanded: boolean;
  onScrollToTop: () => void;
  onTabChange: (tab: HomeTab) => void;
  onSearch: () => void;
  onSettings: () => void;
} & ({
  tab: "library";
  scope: LibraryScope;
  scopeOptions: ReadonlyArray<{ value: LibraryScope; label: string }>;
  onScopeChange: (scope: LibraryScope) => void;
} | {
  tab: "discover";
  channel: DiscoverChannel;
  remoteSearchActive: boolean;
  onChannelChange: (channel: DiscoverChannel) => void;
});

interface TopBarProps {
  paper: PaperDetail | null;
  primary: boolean;
  home: HomeChrome | null;
  paperId: string | null;
  recentPapers: readonly PaperSummary[];
  onSelectPaper: (paperId: string) => void;
  onOpenLibrary: () => void;
  overlayOpen: boolean;
  tocOpen: boolean;
  tocDocked: boolean;
  canToggleToc: boolean;
  tocButtonRef: Ref<HTMLButtonElement>;
  rightCollapsed: boolean;
  rightBadgeDot: boolean;
  viewMode: ReaderViewMode;
  palette: ColorPalette;
  themeMode: ThemeMode;
  fontSize: number;
  readingProgress: number;
  activeHeadingTitle: string;
  activeHeadingNum: string;
  scrolled: boolean;
  canUseFocus: boolean;
  focusActive: boolean;
  focusLoading: boolean;
  focusReady: boolean;
  paperActions: {
    busy: boolean;
    onCancel?: () => void;
    onDelete: () => void;
  } | null;
  pdfModeSlotRef: RefCallback<HTMLDivElement>;
  onToggleToc: () => void;
  onToggleRight: () => void;
  onToggleFocus: () => void;
  onViewModeChange: (mode: ReaderViewMode) => void;
  onPaletteChange: (palette: ColorPalette) => void;
  onThemeModeChange: (mode: ThemeMode) => void;
  onFontSizeChange: (size: number) => void;
  onResumeJob: () => void;
  onRetranslateHtml: () => void;
  onLocalDeploy?: () => void;
  onShareCommunity?: () => void;
  previewPr?: string;
  onExport: (fmt: "markdown" | "bibtex", action: "copy" | "download") => void;
}

const VIEW_MODES = [
  { value: "interleaved", label: "精读", title: "精读 (1)" },
  { value: "pdf", label: "PDF", title: "PDF (2)" },
] as const;
const THEME_OPTIONS = [
  { value: "system", label: "跟随系统" },
  { value: "light", label: "浅色" },
  { value: "dark", label: "深色" },
] as const;
const PALETTE_OPTIONS = [
  { value: "paper", label: "宣纸" },
  { value: "slate", label: "青墨" },
  { value: "adaptive", label: "随文" },
] as const;

type TopBarMenu = "switcher" | "appearance" | "more";

export function TopBar({
  paper, paperId, primary, home, recentPapers, onSelectPaper, onOpenLibrary, overlayOpen,
  tocOpen, tocDocked, canToggleToc, tocButtonRef, rightCollapsed, rightBadgeDot, viewMode, palette,
  themeMode, fontSize, readingProgress, scrolled, activeHeadingTitle,
  activeHeadingNum, canUseFocus, focusActive, focusLoading, focusReady, paperActions, pdfModeSlotRef,
  onToggleToc, onToggleRight, onToggleFocus, onViewModeChange,
  onPaletteChange, onThemeModeChange, onFontSizeChange,
  onResumeJob, onRetranslateHtml, onExport, onLocalDeploy, onShareCommunity, previewPr,
}: TopBarProps) {
  const publicMode = isPublicMode();
  const reduceMotion = usePrefersReducedMotion();
  const chromeMotion = {
    variants: viewVariants(reduceMotion, 3), initial: "initial", animate: "animate", exit: "exit",
  } as const;
  const [openMenu, setOpenMenu] = useState<TopBarMenu | null>(null);
  const switcherButtonRef = useRef<HTMLButtonElement>(null);
  const appearanceButtonRef = useRef<HTMLButtonElement>(null);
  const moreButtonRef = useRef<HTMLButtonElement>(null);
  const homeIslandRef = useRef<HTMLDivElement>(null);
  const homeBrandRef = useRef<HTMLButtonElement>(null);
  const canOpenMore = !home && Boolean(publicMode ? paper : paperActions);
  const canSwitch = !home && recentPapers.length > 0;
  const homeTab = home?.tab;
  const homeExpanded = home?.expanded;

  useLayoutEffect(() => {
    const island = homeIslandRef.current;
    if (!island || homeExpanded) return;
    const extension = island.querySelector(".pf-home-island-extension");
    const popupId = extension?.querySelector(".pf-island-context")?.getAttribute("aria-controls");
    const focused = document.activeElement;
    if (extension?.contains(focused) || (popupId && document.getElementById(popupId)?.contains(focused))) {
      const focusTarget = publicMode ? homeBrandRef.current : island.querySelector<HTMLButtonElement>('[role="tab"][aria-selected="true"]');
      focusTarget?.focus({ preventScroll: true });
    }
  }, [homeExpanded, publicMode]);

  useEffect(() => setOpenMenu(null), [paperId, homeTab]);

  useEffect(() => {
    if (!openMenu) return;
    if (overlayOpen || (openMenu === "more" && !canOpenMore) ||
        (openMenu === "switcher" && !canSwitch)) {
      setOpenMenu(null);
      return;
    }
    const trigger = {
      switcher: switcherButtonRef,
      appearance: appearanceButtonRef,
      more: moreButtonRef,
    }[openMenu];
    const hasModal = () => document.querySelector("dialog[open], .pf-modal-backdrop:not([inert])");
    const dismissOutside = (event: Event) => {
      if (event.target instanceof Element &&
          !event.target.closest(".pf-topbar-panel, [data-pf-menu-trigger]")) setOpenMenu(null);
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented || event.isComposing || hasModal()) return;
      event.preventDefault();
      event.stopImmediatePropagation();
      trigger.current?.focus();
      setOpenMenu(null);
    };
    document.addEventListener("pointerdown", dismissOutside, true);
    document.addEventListener("focusin", dismissOutside);
    window.addEventListener("keydown", onKeyDown, true);
    return () => {
      document.removeEventListener("pointerdown", dismissOutside, true);
      document.removeEventListener("focusin", dismissOutside);
      window.removeEventListener("keydown", onKeyDown, true);
    };
  }, [openMenu, overlayOpen, canOpenMore, canSwitch]);

  const toggleMenu = (menu: TopBarMenu) => setOpenMenu((current) => current === menu ? null : menu);
  const canResume = !publicMode && !home && !primary && paper &&
    (paper.pipeline_state === "interrupted" || paper.pipeline_state === "failed");
  const showReadingActions = paper && !primary && !canResume;
  const cancelPaperJob = publicMode ? undefined : paperActions?.onCancel;
  const runPaperAction = (action: () => void) => {
    moreButtonRef.current?.focus();
    setOpenMenu(null);
    action();
  };
  const failed = paper?.pipeline_state === "failed";
  const resumeLabel = failed ? "重试" : "继续翻译";
  const readPct = Math.round(Math.max(0, Math.min(1, readingProgress)) * 100);
  const chapterLabel = [activeHeadingNum, activeHeadingTitle].filter(Boolean).join(" ");
  const showReaderModes = !home && paper && !primary && !canResume;
  const isPdf = Boolean(showReaderModes && viewMode === "pdf");
  const showChapter = showReaderModes && scrolled && chapterLabel && (!canToggleToc || !tocDocked || !tocOpen);
  const brandLabel = homeTab === "discover" ? "PaperFlow，返回发现顶部" : "PaperFlow，返回书库顶部";
  const communityDiscover = home?.tab === "discover" && home.channel === "community" && !home.remoteSearchActive;

  return (
    <header data-public={publicMode || undefined} className={`pf-topbar ${home ? "is-home" : "is-reader"}${primary ? " is-processing" : ""}${scrolled ? " scrolled" : ""}${isPdf ? " has-pdf" : ""}${homeTab === "discover" ? " is-discover" : ""}`}>
      <div className="pf-topbar-left pf-reading-island">
        {home ? (
          <button type="button" ref={homeBrandRef} className="pf-topbar-brand" aria-label={brandLabel} onClick={home.onScrollToTop}>
            <PaperFlowWordmark />
          </button>
        ) : (
          <>
            <button type="button" className="pf-btn pf-btn-ghost pf-library-back" onClick={onOpenLibrary}
              aria-label="返回书库">
              <ArrowLeft size={15} aria-hidden="true" /><span>书库</span>
            </button>
            {canSwitch && (
              <button type="button" ref={switcherButtonRef} data-pf-menu-trigger
                className={`pf-icon-btn pf-recent-trigger${openMenu === "switcher" ? " active" : ""}`}
                onClick={() => toggleMenu("switcher")} title="最近论文" aria-label="最近论文"
                aria-expanded={openMenu === "switcher"} aria-controls={openMenu === "switcher" ? "recent-papers" : undefined}>
                <BookOpen size={14} aria-hidden="true" />
                <span className="pf-recent-label">最近论文</span>
                <ChevronDown size={12} className="pf-recent-label" aria-hidden="true" />
              </button>
            )}
            {canToggleToc && <button type="button" className={`pf-icon-btn${tocOpen ? " active" : ""}`}
              ref={tocButtonRef} aria-label="切换目录" title="切换目录 ([)" aria-expanded={tocOpen}
              aria-controls={READER_TOC_ID} onClick={onToggleToc}>
              <ListTree size={16} strokeWidth={1.7} aria-hidden="true" />
            </button>}
            <AnimatePresence initial={false}>
              {showChapter && <m.div className="pf-chapter" {...chromeMotion} title={`${chapterLabel} · ${readPct}%`}>
                <span className="pf-chapter-label">
                  <AnimatePresence initial={false}>
                    <m.span key={chapterLabel} className="pf-chapter-copy"
                      initial={{ opacity: 0, y: reduceMotion ? undefined : 3 }}
                      animate={{ opacity: 1, y: reduceMotion ? undefined : 0 }}
                      exit={{ opacity: 0, transition: reduceMotion ? MOTION.reducedFade : MOTION.viewExit }}
                      transition={reduceMotion ? MOTION.reducedFade : MOTION.chapter}>
                      {activeHeadingNum && <span className="pf-chapter-num">{activeHeadingNum}</span>}
                      <span className="pf-chapter-title">{activeHeadingTitle}</span>
                    </m.span>
                  </AnimatePresence>
                </span>
                <span className="pf-chapter-progress">{readPct}%</span>
              </m.div>}
            </AnimatePresence>
          </>
        )}
      </div>

      {home ? (
        <div ref={homeIslandRef} className="pf-topbar-center pf-reading-island pf-home-island" data-expanded={home.expanded || undefined}>
          {publicMode ? (
            <span className="pf-library-counter">书库 <span>{home.paperCount}</span></span>
          ) : (
            <SegmentedControl<HomeTab> id="home-tab" label="首页导航" value={home.tab} onChange={home.onTabChange} tabs
              options={[
                { value: "library", label: "书库", badge: home.paperCount, panelId: "home-library-panel" },
                { value: "discover", label: "发现", panelId: "home-discover-panel" },
              ]} />
          )}
          <div className="pf-home-island-extension" inert={!home.expanded}>
            <div className="pf-home-island-controls">
              {home.tab === "library"
                ? <GlassSelect label="书库范围" value={home.scope} options={home.scopeOptions} onChange={home.onScopeChange}
                  appearance="paper" align="left" className="pf-island-context" />
                : <GlassSelect label="发现频道" placeholder="全网检索" value={home.remoteSearchActive ? null : home.channel}
                  options={DISCOVER_CHANNELS} onChange={home.onChannelChange}
                  appearance="paper" align="left" className="pf-island-context" />}
              <button type="button" className="pf-home-island-search" onClick={home.onSearch}
                aria-label={home.tab === "discover" ? (communityDiscover ? "筛选社区精读或全网检索" : "筛选榜单或全网检索") : publicMode ? "搜索书库" : "搜索或全局提问"} aria-keyshortcuts="Meta+K Control+K">
                <Search size={14} aria-hidden="true" />
                <span>{home.tab === "discover" ? (communityDiscover ? "筛选社区精读或全网搜…" : "筛选榜单或全网搜 arXiv…") : publicMode ? "搜索书库…" : "搜索、问 AI 或粘贴链接…"}</span>
                <kbd className="pf-command-hint" aria-hidden="true">⌘K</kbd>
              </button>
            </div>
          </div>
        </div>
      ) : showReaderModes && (
        <div className="pf-topbar-center pf-reading-island">
          <SegmentedControl id="reader-mode" label="阅读视图" options={publicMode && !paper.has_origin_pdf && !paper.has_dual_pdf ? VIEW_MODES.slice(0, 1) : VIEW_MODES}
            value={viewMode} onChange={onViewModeChange} tabs />
          <div className="pf-pdf-mode-slot" data-active={isPdf || undefined} ref={pdfModeSlotRef} />
        </div>
      )}

      <div className="pf-topbar-right pf-reading-island">
        {previewPr && <span className="pf-community-preview-pill">PR #{previewPr} 预览</span>}
        {canResume && (
          <button type="button" className="pf-status-capsule warn" onClick={onResumeJob}
            disabled={paperActions?.busy}
            title={failed ? "处理失败，点击重试" : "翻译已暂停，点击继续翻译"} aria-label={resumeLabel}>
            <Play size={11} />
            <span className="pf-status-label">{resumeLabel}</span>
          </button>
        )}
        {!home && paper && !primary && canUseFocus && (!publicMode || focusReady) && (
          <button type="button" className={`pf-icon-btn pf-focus-toggle${focusActive || focusLoading ? " active" : ""}${focusReady ? " is-ready" : ""}`}
            onClick={onToggleFocus} disabled={focusLoading} aria-pressed={focusActive}
            title={focusReady ? "重点聚光灯已就绪 (F)" : "重点聚光灯 (F)"} aria-label="切换重点聚光灯">
            {focusLoading ? <Loader2 size={13} className="pf-spin" /> : <Focus size={14} className="pf-focus-icon" />}
            {focusReady && !focusLoading && <span className="pf-focus-ready-dot" aria-hidden="true" />}
            <span className="pf-focus-btn-label">{focusLoading ? "提炼中…" : "重点"}</span>
          </button>
        )}

        {home && publicMode && <>
          <a className="pf-icon-btn pf-github-link" href={`https://github.com/${getGithubRepo()}`}
            title="GitHub" aria-label="GitHub" target="_blank" rel="noopener noreferrer"><GithubIcon size={15} /></a>
          <ChromeButton type="button" className="pf-btn pf-btn-xs pf-btn-soft pf-local-deploy" onClick={onLocalDeploy}>本地部署</ChromeButton>
          <span className="pf-topbar-action-divider" aria-hidden="true" />
        </>}

        <button type="button" ref={appearanceButtonRef} data-pf-menu-trigger className={`pf-icon-btn${openMenu === "appearance" ? " active" : ""}`}
          onClick={() => toggleMenu("appearance")}
          title="外观与主题" aria-label="外观与主题" aria-expanded={openMenu === "appearance"}>
          <Palette size={15} />
        </button>
        {home && <button type="button" className="pf-icon-btn" title="设置 (,)" aria-label="打开设置" onClick={home.onSettings}>
          <Settings size={15} />
        </button>}
        {canOpenMore && (
          <button type="button" ref={moreButtonRef} data-pf-menu-trigger className={`pf-icon-btn${openMenu === "more" ? " active" : ""}`}
            onClick={() => toggleMenu("more")}
            title="更多操作" aria-label="更多论文操作" aria-expanded={openMenu === "more"}>
            <MoreHorizontal size={16} />
          </button>
        )}
        <AnimatePresence initial={false}>
        {!home && rightCollapsed && (
          <ChromeButton type="button" className="pf-icon-btn" onClick={onToggleRight}
            title="展开右侧边栏 (])" aria-label="展开右侧边栏">
            <PanelRight size={16} strokeWidth={1.7} />
            {rightBadgeDot && <span className="pf-icon-badge-dot" />}
          </ChromeButton>
        )}
        </AnimatePresence>
      </div>

      <AnimatePresence initial={false} mode="wait">
        {canSwitch && openMenu === "switcher" && (
          <PopoverSurface key="switcher" id="recent-papers" className="pf-dropdown-panel pf-topbar-panel pf-topbar-switcher"
            offsetY={-5} style={{ transformOrigin: "top left" }} role="group" aria-label="最近论文">
            {recentPapers.map((item) => {
              const title = item.title_zh || item.title || item.input_raw;
              return <button key={item.id} type="button" className="pf-menu-item" title={title}
                aria-current={item.id === paperId ? "page" : undefined} onClick={() => {
                  switcherButtonRef.current?.focus();
                  setOpenMenu(null);
                  if (item.id !== paperId) onSelectPaper(item.id);
                }}>
                <span>{title}</span>{item.id === paperId && <Check size={14} aria-hidden="true" />}
              </button>;
            })}
          </PopoverSurface>
        )}
        {openMenu === "appearance" && (
          <PopoverSurface key="appearance" className="pf-dropdown-panel pf-topbar-panel pf-appearance-panel"
            offsetY={-5} style={{ transformOrigin: "top right" }}>
            <div className="pf-appearance-heading">色彩</div>
            <div className="pf-palette-swatches" role="group" aria-label="色彩">
              {PALETTE_OPTIONS.map(({ value, label }) => (
                <button key={value} type="button" className="pf-btn pf-palette-option" data-swatch={value}
                  aria-pressed={palette === value} onClick={() => onPaletteChange(value)}>
                  <span className="pf-palette-sample" aria-hidden="true"><i /></span>
                  {label}
                </button>
              ))}
            </div>

            <div className="pf-appearance-heading">外观</div>
            <SegmentedControl id="reader-theme" label="外观" options={THEME_OPTIONS} value={themeMode} onChange={onThemeModeChange} />

            <div className="pf-appearance-heading"><span>字号</span><output>{fontSize}px</output></div>
            <div className="pf-appearance-size">
              <button type="button" className="pf-btn pf-btn-xs"
                disabled={fontSize <= 14} onClick={() => onFontSizeChange(Math.max(14, fontSize - 1))} aria-label="减小字号">A-</button>
              <input type="range" className="pf-range" min={14} max={20} step={0.5} value={fontSize}
                onChange={(event) => onFontSizeChange(Number(event.target.value))} aria-label="调节字号" />
              <button type="button" className="pf-btn pf-btn-xs"
                disabled={fontSize >= 20} onClick={() => onFontSizeChange(Math.min(20, fontSize + 1))} aria-label="增大字号">A+</button>
            </div>
          </PopoverSurface>
        )}
        {canOpenMore && openMenu === "more" && (
          <PopoverSurface key="more" className="pf-dropdown-panel pf-topbar-panel pf-topbar-more"
            offsetY={-5} style={{ transformOrigin: "top right" }}>
            {showReadingActions && <>
              <button type="button" className="pf-menu-item" onClick={() => { setOpenMenu(null); onExport("markdown", "download"); }}>
                <Download size={14} />下载笔记 (.md)
              </button>
              <button type="button" className="pf-menu-item" onClick={() => { setOpenMenu(null); onExport("markdown", "copy"); }}>
                <Copy size={14} />复制笔记
              </button>
              <button type="button" className="pf-menu-item" onClick={() => { setOpenMenu(null); onExport("bibtex", "copy"); }}>
                <FileCode2 size={14} />复制引用 (BibTeX)
              </button>
              {!publicMode && <>
                <div className="pf-menu-divider" />
                <button type="button" className="pf-menu-item" disabled={paperActions?.busy}
                  onClick={() => runPaperAction(onRetranslateHtml)}>
                  <RefreshCw size={14} />重新翻译
                </button>
                {onShareCommunity && paper && (paper.arxiv_id || paper.doi) &&
                  (paper.pipeline_state === "completed" || paper.pipeline_state === "partial") &&
                  <button type="button" className="pf-menu-item" onClick={() => runPaperAction(onShareCommunity)}>
                    <Share2 size={14} />分享到社区
                  </button>}
              </>}
            </>}
            {cancelPaperJob && (
              <button type="button" className="pf-menu-item" disabled={paperActions?.busy}
                onClick={() => runPaperAction(cancelPaperJob)}>
                <Square size={14} />{paperActions?.busy ? "正在取消…" : "取消处理"}
              </button>
            )}
            {!publicMode && paperActions && <>
            {(showReadingActions || cancelPaperJob) && <div className="pf-menu-divider" />}
            <button type="button" className="pf-menu-item pf-menu-item-danger" disabled={paperActions?.busy}
              onClick={() => runPaperAction(paperActions.onDelete)}>
              <Trash2 size={14} />删除论文
            </button>
            </>}
          </PopoverSurface>
        )}
      </AnimatePresence>

    </header>
  );
}
