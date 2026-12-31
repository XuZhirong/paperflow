import { isPublicMode } from "../lib/runtime";
import type { CommunityImported } from "../lib/community";
import { useCommunityHits } from "../hooks/useCommunityHits";
import { CommunityHitPrompt } from "./CommunityHitPrompt";
import { MOTION, usePrefersReducedMotion } from "../lib/motion";
import { StateGlyph } from "./CopyFeedbackButton";
import { Bookmark, Check, ChevronRight, Compass, Loader2, Plus, Search, Sparkles, Square, Trash2, Upload, X } from "lucide-react";
import { m } from "motion/react";
import { memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type DragEvent, type RefObject } from "react";
import { useOverlapFan } from "../hooks/useOverlapFan";
import { useSearchBarVisibility } from "../hooks/useSearchBarVisibility";
import { FanRuler } from "./FanRuler";
import { STICKY_TOP } from "../lib/libraryFan";
import {
  classifyOmniInput, indexPaperInputs, indexPaperSearch, ingestPaperLinks, librarySearchTerms, matchPaperInput,
} from "../lib/paperOmni";
import { isEditableTarget } from "../lib/domUtils";
import { formatPipelineLabel, isLibraryPaperProcessing, normalizePaperDomain, PAPER_DOMAIN_LABELS, type PaperDomain } from "../lib/labels";
import { compareLastOpened, compareLibraryPapers } from "../lib/libraryOrder";
import type { PaperIngestResultItem, PaperSort, PaperSummary } from "../types/api";
import type { LibraryScope } from "../lib/homeNavigation";
import { GlassSelect } from "./GlassSelect";
import { HalfStarRating } from "./HalfStarRating";
import { CommunityAttribution, effectiveReadingStatus, PaperOrgMark, PaperSpecimenPlate, pipelineDotColor, readingProgressPercent, ReadingProgressRing } from "./PaperCardParts";

interface HomeLibraryCanvasProps {
  papers: PaperSummary[];
  sort: PaperSort;
  scope: LibraryScope;
  scopeOptions: ReadonlyArray<{ value: LibraryScope; label: string }>;
  onScopeChange: (scope: LibraryScope) => void;
  processingByPaper?: Readonly<Record<string, number>>;
  pendingPaperActions: ReadonlySet<string>;
  justCompletedPaperIds: ReadonlySet<string>;
  savingRatings: Readonly<Record<string, number | null>>;
  scrollToTopRequest: number;
  shortcutsPaused?: boolean;
  onSortChange: (sort: PaperSort) => void;
  onSelectPaper: (paperId: string) => void;
  onToggleStar: (paper: PaperSummary) => void;
  onDeletePaper: (paper: PaperSummary) => void;
  onCancelPaperJob: (paperId: string) => void;
  onRatePaper: (paperId: string, rating: number | null) => void;
  onDropFiles: (files: File[]) => void;
  omniInputRef: RefObject<HTMLTextAreaElement | null>;
  onOmniVisibilityChange: (visible: boolean) => void;
  onAskLibrary: (question: string) => void;
  onSearchDiscover: (query: string) => void;
  onOpenBatchIngest: () => void;
  onFocalPaperChange: (paper: PaperSummary | null) => void;
  onFocalScrollChange?: (scrolling: boolean) => void;
  onCommunityImported?: CommunityImported;
  onIngested: (items: PaperIngestResultItem[]) => Promise<void>;
  onToast: (kind: "info" | "success" | "error", text: string) => void;
  onScrollStateChange: (state: LibraryScrollState) => void;
}

export type LibraryScrollState = "top" | "scrolled";

const SORT_OPTIONS = [
  { value: "recent", label: "最近加入" },
  { value: "last_read", label: "最近阅读" },
  { value: "rating", label: "推荐度" },
  { value: "year", label: "发表年份" },
] as const;

const paperTitle = (paper: PaperSummary) => paper.title_zh?.trim() || paper.title.trim() || paper.input_raw;

const LIBRARY_DOMAINS = Object.entries(PAPER_DOMAIN_LABELS) as [PaperDomain, string][];
const ALL_DOMAINS = { value: "", label: "全部领域" } as const;

function paperDomains(paper: PaperSummary) {
  const domains = new Set<PaperDomain>();
  for (const tag of paper.tags) {
    const domain = normalizePaperDomain(tag);
    if (domain) domains.add(domain);
    if (domains.size === 2) break;
  }
  return [...domains];
}

type PaperActions = Pick<HomeLibraryCanvasProps, "onSelectPaper" | "onRatePaper" | "onToggleStar" | "onDeletePaper" | "onCancelPaperJob">;

function libraryPaperStatus(paper: PaperSummary, jobProgress: number | undefined) {
  const state = paper.pipeline_state;
  const running = isLibraryPaperProcessing(paper);
  const attention = !running && (state === "failed" || state === "interrupted");
  const readingStatus = effectiveReadingStatus(paper.reading_progress, paper.reading_status);
  const percent = readingProgressPercent(paper.reading_progress, readingStatus);
  const rawProgress = jobProgress ?? (typeof paper.job_progress === "number" ? Math.round(paper.job_progress * 100) : null);
  return {
    running, attention, percent,
    progress: running && rawProgress !== null ? Math.max(0, Math.min(100, rawProgress)) : null,
    readingLabel: readingStatus === "read" ? "已读完" : readingStatus === "archived" ? "已归档" :
      readingStatus === "unread" ? "未读" : percent > 0 ? `已读 ${percent}%` : "在读",
    pipelineLabel: attention ? formatPipelineLabel(state) : state === "queued" ? "排队中" : "处理中",
  };
}

type PaperStatus = ReturnType<typeof libraryPaperStatus>;

function LibraryPipeline({ paper, status }: { paper: PaperSummary; status: PaperStatus }) {
  const { progress, pipelineLabel, attention } = status;
  const title = attention && paper.error_message ? `${pipelineLabel}：${paper.error_message}` : pipelineLabel;
  return (
    <span className="pf-library-job" title={title}>
      <span className="pf-status-dot" aria-hidden="true" style={{ background: pipelineDotColor(paper.pipeline_state) }} />
      <span className="pf-library-job-copy">
        <span className="pf-library-job-label">{progress === null ? pipelineLabel : `${progress}%`}</span>
        {!attention && (
          <span className="pf-library-track" role={progress === null ? undefined : "progressbar"}
            aria-hidden={progress === null ? true : undefined} aria-label={progress === null ? undefined : "论文准备进度"}
            aria-valuenow={progress ?? undefined} style={{ color: pipelineDotColor(paper.pipeline_state) }}>
            <span style={{ transform: `scaleX(${progress === null ? 0.22 : progress / 100})` }} />
          </span>
        )}
      </span>
    </span>
  );
}

interface PresentationProps {
  paper: PaperSummary;
  status: PaperStatus;
  pending: boolean;
  completed: boolean;
  savingRating: boolean;
  actions: PaperActions;
}

function LibraryPaperActions({ paper, status, pending, actions }: Pick<PresentationProps, "paper" | "status" | "pending" | "actions">) {
  const starredLabel = paper.starred ? "取消收藏" : "收藏论文";
  const actionLabel = status.running ? "取消处理" : "删除论文";
  return (
    <div className="pf-library-rail-actions">
      <button type="button" className="pf-icon-btn pf-library-bookmark" title={starredLabel}
        aria-label={starredLabel} aria-pressed={paper.starred} onClick={() => actions.onToggleStar(paper)}>
        <StateGlyph state={paper.starred} commitScale={paper.starred ? 1.22 : undefined}>
          <Bookmark size={15} fill={paper.starred ? "currentColor" : "none"} aria-hidden="true" />
        </StateGlyph>
      </button>
      {!isPublicMode() && <button type="button" className={`pf-icon-btn pf-library-action${status.running ? " is-cancel" : " is-delete"}`}
        title={actionLabel} aria-label={`${actionLabel}：${paperTitle(paper)}`} disabled={pending}
        onClick={() => status.running ? actions.onCancelPaperJob(paper.id) : actions.onDeletePaper(paper)}>
        {pending ? <Loader2 size={14} className="pf-spin" /> : status.running ? <Square size={12} /> : <Trash2 size={14} />}
      </button>}
    </div>
  );
}

const LibraryPaperCard = memo(function LibraryPaperCard({
  paper, domainKeys, jobProgress, pending, completed, savingRating, actions,
  resume, index, onMove,
}: Omit<PresentationProps, "status"> & {
  domainKeys: readonly PaperDomain[];
  jobProgress: number | undefined;
  resume: boolean;
  index: number;
  onMove: (index: number) => void;
}) {
  const domains = domainKeys.map((key) => PAPER_DOMAIN_LABELS[key]);
  const status = libraryPaperStatus(paper, jobProgress);
  const onReturn = () => onMove(index);
  const title = paperTitle(paper);
  const original = paper.title.trim();
  const language = paper.title_zh?.trim() ? "zh-CN" : "en";
  const org = paper.primary_org?.trim();
  const venue = paper.venue?.trim();
  const venueLabel = paper.arxiv_id?.trim() && venue && /^arxiv\b/i.test(venue) ? null : venue;
  const provenance = [org, paper.year, venueLabel].filter(Boolean).join(" · ");
  const openPaper = () => actions.onSelectPaper(paper.id);
  const openLabel = status.attention ? "查看状态" : status.running ? "查看进度" :
    paper.last_opened_at || status.percent ? "继续精读" : "开始精读";
  return (
    <div className="pf-library-slot">
      <article className="pf-library-card" id={`pf-library-paper-${paper.id}`} data-paper-id={paper.id} data-fan-card={paper.id}
        onClick={(event) => {
          if (!(event.target instanceof Element) || event.target.closest("button, a, .pf-paper-rating") ||
              window.getSelection()?.toString()) return;
          if (event.currentTarget.parentElement?.hasAttribute("data-tucked")) onReturn();
          else openPaper();
        }}>
        <span className="pf-card-sheen-clip" aria-hidden="true"><span data-card-sheen /></span>
        <header className="pf-library-rail">
          <div className="pf-library-byline" data-fan-byline>
            <PaperOrgMark paper={paper} />
            <div className="pf-library-rail-labels">
              <span className="pf-library-provenance" data-fan-provenance title={provenance || undefined}>
                {org && <span className="pf-library-org-name">{org}</span>}
                {paper.year && <span className="pf-library-year">
                  {org && <span className="pf-library-year-dot" aria-hidden="true">·</span>}{paper.year}
                </span>}
                {venueLabel && <span className="pf-library-venue">{venueLabel}</span>}
                {resume && <span className="pf-library-resume">正在精读</span>}
                {completed && !status.running && <Check size={12} className="pf-paper-ready-check" role="img" aria-label="论文已就绪" />}
              </span>
              <button type="button" className="pf-library-tucked-title" data-fan-spine inert aria-hidden="true" lang={language}
                title={title} onClick={onReturn}>{title}</button>
            </div>
          </div>
          <div className="pf-library-rail-controls" data-fan-actions>
            <div className="pf-library-telemetry" data-user-rated={paper.user_rating != null || undefined}>
              <HalfStarRating paper={paper} saving={savingRating} onChange={(rating) => actions.onRatePaper(paper.id, rating)} />
              <span className="pf-library-telemetry-rule" aria-hidden="true" />
              <div className="pf-library-status">
                {status.running || status.attention ? <LibraryPipeline paper={paper} status={status} /> : (
                  <span className="pf-library-reading" data-complete={status.percent === 100 || undefined}>
                    <ReadingProgressRing percent={status.percent} />{status.readingLabel}
                  </span>
                )}
              </div>
            </div>
            <LibraryPaperActions paper={paper} status={status} pending={pending} actions={actions} />
          </div>
        </header>

        <div className="pf-library-card-body" data-fan-body>
          <div className="pf-library-folio-text">
            <div>
              <h2 className="pf-library-title">
                <button type="button" className="pf-library-title-open" data-fan-focus lang={language} onClick={openPaper}>{title}</button>
              </h2>
              {original && original !== title && <p className="pf-library-original" lang="en" title={original}>{original}</p>}
            </div>
            <p className="pf-library-summary" data-fan-summary hidden={!paper.one_line_summary} lang="zh-CN">{paper.one_line_summary}</p>
            <div className="pf-library-colophon" data-fan-colophon>
              {domains.length > 0 && <span className="pf-library-domain-text">{domains.join(" · ")}</span>}
              <CommunityAttribution handle={paper.community_contributor} className="pf-library-credit" />
              <button type="button" className="pf-library-open-cue" onClick={openPaper}>
                {openLabel}<ChevronRight size={13} aria-hidden="true" />
              </button>
            </div>
          </div>
          <div className="pf-library-plate"><PaperSpecimenPlate paper={paper} domains={domains} /></div>
        </div>

        <span className="pf-library-filament" data-fan-filament hidden={status.percent <= 0} aria-hidden="true"
          data-complete={status.percent === 100 || undefined}
          style={{ "--pf-library-read-ratio": status.percent / 100 } as CSSProperties} />
      </article>
    </div>
  );
});

export function HomeLibraryCanvas({
  papers, sort, scope, scopeOptions, onScopeChange, processingByPaper, pendingPaperActions,
  justCompletedPaperIds, savingRatings, scrollToTopRequest, shortcutsPaused, onSortChange, onSelectPaper, onToggleStar,
  onDeletePaper, onCancelPaperJob, onRatePaper, onDropFiles,
  onIngested, onCommunityImported, onToast, onScrollStateChange, onOpenBatchIngest, onFocalPaperChange, onFocalScrollChange,
  omniInputRef, onOmniVisibilityChange, onAskLibrary, onSearchDiscover,
}: HomeLibraryCanvasProps) {
  const [selectedDomain, setSelectedDomain] = useState<PaperDomain | "">("");
  const [settledFocalIndex, setSettledFocalIndex] = useState(0);
  const [dragging, setDragging] = useState(false);
  const [input, setInput] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const ingestPending = useRef(false);
  const formRef = useRef<HTMLFormElement>(null);
  const dragDepth = useRef(0);
  const canvasRef = useRef<HTMLDivElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const scrollState = useRef<LibraryScrollState>("top");
  const reduceMotion = usePrefersReducedMotion();

  const domainsByPaper = useMemo(() => new Map(papers.map((paper) => [paper.id, paperDomains(paper)])), [papers]);
  const domains = useMemo(() => {
    const counts = new Map<PaperDomain, number>();
    for (const keys of domainsByPaper.values()) {
      for (const key of keys) counts.set(key, (counts.get(key) ?? 0) + 1);
    }
    return LIBRARY_DOMAINS.map(([value, label]) => ({ value, label, count: counts.get(value) ?? 0 }))
      .filter(({ count }) => count > 0).sort((a, b) => b.count - a.count);
  }, [domainsByPaper]);

  const domain = domains.some(({ value }) => value === selectedDomain) ? selectedDomain : "";
  const publicMode = isPublicMode();
  const intent = useMemo(() => publicMode && input.trim() ? { kind: "search" as const, query: input.trim() } : classifyOmniInput(input), [input, publicMode]);
  const [parseInputs, setParseInputs] = useState<string[]>([]);
  const inputIndex = useMemo(() => indexPaperInputs(papers), [papers]);
  const searchIndex = useMemo(() => indexPaperSearch(papers), [papers]);
  const existingPaper = intent.kind === "import" && intent.inputs.length === 1
    ? matchPaperInput(intent.inputs[0]!, inputIndex) : null;
  const query = intent.kind === "search" || intent.kind === "question" ? intent.query : "";
  const isQuestion = intent.kind === "question";
  const lookupInputs = intent.kind === "import" ? intent.inputs.filter((value) => !matchPaperInput(value, inputIndex)) : [];
  const community = useCommunityHits(lookupInputs, Boolean(!publicMode && onCommunityImported));
  const hits = community.items.filter((item) => item.status === "community_hit" && item.slug && !parseInputs.includes(item.input));
  const hasFilters = scope !== "all" || Boolean(domain || query || existingPaper);
  const filteredPapers = useMemo(() => {
    if (existingPaper) return [existingPaper];
    const terms = librarySearchTerms(query, isQuestion);
    return papers.filter((paper) =>
      (scope === "all" || (scope === "starred" ? paper.starred :
        effectiveReadingStatus(paper.reading_progress, paper.reading_status) === scope)) &&
      (!domain || domainsByPaper.get(paper.id)?.includes(domain)) &&
      terms.every((term) => searchIndex.get(paper.id)?.includes(term)),
    ).sort((a, b) => compareLibraryPapers(a, b, sort));
  }, [papers, scope, domain, domainsByPaper, sort, query, isQuestion, searchIndex, existingPaper]);

  const resumePaper = useMemo(() => filteredPapers.reduce<PaperSummary | null>((current, paper) => {
    if (!paper.last_opened_at || effectiveReadingStatus(paper.reading_progress, paper.reading_status) !== "reading") return current;
    return !current || compareLastOpened(paper, current) < 0 ? paper : current;
  }, null), [filteredPapers]);

  const paperOrder = useMemo(() => JSON.stringify(filteredPapers.map(({ id }) => id)), [filteredPapers]);
  const viewKey = JSON.stringify([scope, domain, sort]);
  const { navigation, focal, requested, fanFocus } = useOverlapFan({
    canvasRef, listRef, paperOrder, viewKey, onFocalSettled: setSettledFocalIndex, onFocalScrollChange,
    scrollToTopRequest, paused: shortcutsPaused,
  });
  const rulerPapers = useMemo(() => filteredPapers.map((paper) => ({ id: paper.id, title: paperTitle(paper) })), [filteredPapers]);
  useLayoutEffect(() => {
    scrollState.current = "top";
    onScrollStateChange("top");
  }, [viewKey, onScrollStateChange]);
  useSearchBarVisibility(canvasRef, formRef, onOmniVisibilityChange);

  const focalPaper = filteredPapers[Math.min(settledFocalIndex, filteredPapers.length - 1)] ?? null;
  useLayoutEffect(() => { onFocalPaperChange(focalPaper); }, [focalPaper, onFocalPaperChange]);
  const actions = useMemo(() => ({ onSelectPaper, onToggleStar, onDeletePaper, onCancelPaperJob, onRatePaper }),
    [onSelectPaper, onToggleStar, onDeletePaper, onCancelPaperJob, onRatePaper]);
  const moveToCard = useCallback((index: number) => navigation.current?.moveTo(index), [navigation]);

  async function submit(parsed = false) {
    if (publicMode || ingestPending.current || community.checking || (!parsed && hits.length)) return;
    if (intent.kind === "empty") {
      onOpenBatchIngest();
    } else if (intent.kind === "question") {
      onAskLibrary(intent.query);
    } else if (intent.kind === "search") {
      if (!filteredPapers.length) onSearchDiscover(intent.query);
    } else if (existingPaper) {
      onSelectPaper(existingPaper.id);
    } else {
      ingestPending.current = true;
      setSubmitting(true);
      try {
        const results = await ingestPaperLinks(intent.inputs, inputIndex);
        const failed = results.filter((item) => item.status === "error" || !item.paper_id);
        if (failed.length) onToast("error", `${failed.length} 篇导入失败：${failed[0]?.error || "请检查输入后重试"}`);
        await onIngested(results);
        setInput([...new Set(failed.map(({ input_raw }) => input_raw))].join("\n"));
      } catch (error) {
        onToast("error", error instanceof Error ? error.message : "导入失败，请稍后重试");
      } finally {
        ingestPending.current = false;
        setSubmitting(false);
      }
    }
  }

  useEffect(() => {
    if (shortcutsPaused || !filteredPapers.length) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.isComposing || isEditableTarget(event.target) ||
          document.querySelector("dialog[open], .pf-dropdown-panel:not([inert]), .pf-glass-select-list:not([inert])")) return;
      if (["PageUp", "PageDown", "Home", "End", " "].includes(event.key)) {
        requested.current = null;
        return;
      }
      if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
      const target = event.target instanceof HTMLElement ? event.target : null;
      const control = target?.closest<HTMLElement>("a, button, [role=tab], [role=slider], [role=button]");
      const index = requested.current ?? focal.current;
      if (event.key === "Enter" && !event.repeat && !control) {
        const paper = filteredPapers[index];
        if (!paper) return;
        event.preventDefault();
        navigation.current?.clearHover();
        onSelectPaper(paper.id);
        return;
      }
      const direction = event.key === "j" || event.key === "ArrowDown" ? 1 :
        event.key === "k" || event.key === "ArrowUp" ? -1 : 0;
      if (!direction || control?.closest(".pf-paper-rating, .pf-library-controls, .pf-fan-ruler")) return;
      if (!filteredPapers[index + direction]) return;
      event.preventDefault();
      if (control?.closest(".pf-library-card")) control.blur();
      navigation.current?.moveTo(index + direction);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [filteredPapers, focal, navigation, onSelectPaper, requested, shortcutsPaused]);

  function acceptFileDrag(e: DragEvent<HTMLDivElement>) {
    if (publicMode) return false;
    e.stopPropagation();
    if (!e.dataTransfer.types.includes("Files")) return false;
    e.preventDefault();
    return true;
  }

  return (
    <div id="home-library-panel" role={publicMode ? "region" : "tabpanel"} aria-label={publicMode ? "书库" : undefined}
      aria-labelledby={publicMode ? undefined : "home-tab-library"} data-public={publicMode || undefined}
      className="pf-library-canvas" ref={canvasRef}
      style={{ "--pf-fan-dock": `${STICKY_TOP}px` } as CSSProperties}
      onScroll={(event) => {
        const next = event.currentTarget.scrollTop >= 28 ? "scrolled" : "top";
        if (next !== scrollState.current) {
          scrollState.current = next;
          onScrollStateChange(next);
        }
      }}
      onDragEnterCapture={(e) => {
        if (acceptFileDrag(e) && ++dragDepth.current === 1) setDragging(true);
      }}
      onDragOverCapture={acceptFileDrag}
      onDragLeaveCapture={(e) => {
        if (!acceptFileDrag(e)) return;
        dragDepth.current = Math.max(0, dragDepth.current - 1);
        if (!dragDepth.current) setDragging(false);
      }}
      onDropCapture={(e) => {
        if (!acceptFileDrag(e)) return;
        dragDepth.current = 0;
        setDragging(false);
        onDropFiles(Array.from(e.dataTransfer.files));
      }}>
      <section className="pf-library-deck" aria-label="论文索引">
        <form className="pf-library-ingest" ref={formRef} aria-label={publicMode ? "书库搜索" : "书库搜索、问答与导入"}
          onSubmit={(event) => { event.preventDefault(); void submit(); }}>
          <Search size={17} className="pf-library-ingest-icon" aria-hidden="true" />
          <textarea rows={1} ref={omniInputRef} className="pf-library-ingest-input" aria-label={publicMode ? "搜索书库" : "搜索书库、问 AI 或导入论文"}
            placeholder={publicMode ? "搜索书库…" : "搜索书库、问 AI，或粘贴 arXiv / DOI 链接 / 拖入 PDF…"}
            value={input} readOnly={submitting} spellCheck={false}
            onChange={(event) => { setInput(event.target.value); setParseInputs([]); }}
            onKeyDown={(event) => {
              if (event.key !== "Enter" || event.shiftKey || event.nativeEvent.isComposing) return;
              event.preventDefault();
              void submit();
            }} />
          {input && <button type="button" className="pf-icon-btn pf-library-ingest-clear" aria-label="清除书库搜索"
            disabled={submitting} onClick={() => { setInput(""); omniInputRef.current?.focus(); }}>
            <X size={15} aria-hidden="true" />
          </button>}
          {intent.kind === "empty" && <>
            <kbd className="pf-command-hint" aria-hidden="true">⌘K</kbd>
            {!publicMode && <button type="submit" className="pf-btn pf-library-ingest-idle">
              <Plus size={14} aria-hidden="true" />导入论文
            </button>}
          </>}
          {intent.kind === "import" && !hits.length && <button type="submit" className={`pf-btn ${existingPaper ? "pf-library-ingest-idle" : "pf-btn-primary"}`}
            disabled={submitting || community.checking} aria-busy={submitting || community.checking}>
            {submitting ? <><Loader2 size={13} className="pf-spin" aria-hidden="true" />正在导入</> :
              community.checking ? "正在查找…" : existingPaper ? "已在书库 · 打开" : intent.inputs.length === 1 ? "开始导入" : `导入 ${intent.inputs.length} 篇`}
          </button>}
          {intent.kind === "question" && <button type="submit" className="pf-btn pf-btn-primary">
            <Sparkles size={13} aria-hidden="true" />问书库 AI
          </button>}
        </form>
        {onCommunityImported && hits.map((hit) => <CommunityHitPrompt key={hit.input} hit={hit}
          onImported={async (result) => {
            const single = intent.kind === "import" && intent.inputs.length === 1;
            await onCommunityImported(result, single);
            setInput((value) => value.split(/\r?\n/).filter((line) => line.trim() !== hit.input).join("\n"));
          }}
          onParse={() => {
            setParseInputs((items) => [...items, hit.input]);
            if (intent.kind === "import" && intent.inputs.length === 1) void submit(true);
          }} />)}
        {!publicMode && query && <div className="pf-library-omni-actions">
          {intent.kind === "search" && <button type="button" className="pf-btn pf-btn-ghost pf-btn-xs" onClick={() => onAskLibrary(query)}>
            <Sparkles size={13} aria-hidden="true" />跨论文问 AI
          </button>}
          <button type="button" className={`pf-btn pf-btn-xs ${filteredPapers.length || intent.kind === "question" ? "pf-btn-ghost" : "pf-btn-primary"}`}
            onClick={() => onSearchDiscover(query)}>
            <Compass size={13} aria-hidden="true" />去发现搜 arXiv
          </button>
        </div>}
        {papers.length ? <>
          <div className="pf-library-controls">
            <div className="pf-library-scopes" role="group" aria-label="书库范围">
              {scopeOptions.map(({ value, label }) => (
                <button key={value} type="button" aria-pressed={scope === value} onClick={() => onScopeChange(value)}>
                  {label}
                  {scope === value && <m.span aria-hidden="true" className="pf-library-scope-active"
                    layoutId={reduceMotion ? undefined : "pf-lib-scope-rule"}
                    transition={MOTION.spatialSpring} />}
                </button>
              ))}
            </div>
            <div className="pf-library-utilities">
              {hasFilters && <span className="pf-library-count" role={filteredPapers.length ? "status" : undefined}>{filteredPapers.length} / {papers.length}</span>}
              {domains.length > 0 && <GlassSelect label="领域" value={domain} options={[ALL_DOMAINS, ...domains]}
                onChange={setSelectedDomain} appearance="paper" className="pf-library-ghost" />}
              <GlassSelect label="排序" value={sort} options={SORT_OPTIONS} onChange={onSortChange}
                appearance="paper" className="pf-library-ghost" />
            </div>
          </div>
          <div className="pf-library-list" ref={listRef}>
            {filteredPapers.map((paper, index) => <LibraryPaperCard
              key={paper.id} paper={paper} domainKeys={domainsByPaper.get(paper.id)!}
              jobProgress={processingByPaper?.[paper.id]}
              pending={pendingPaperActions.has(paper.id)} completed={justCompletedPaperIds.has(paper.id)}
              savingRating={Object.hasOwn(savingRatings, paper.id)} actions={actions}
              resume={paper.id === resumePaper?.id} index={index} onMove={moveToCard} />)}
            {!filteredPapers.length && <p className="pf-library-no-results" role="status">暂无符合条件的论文</p>}
          </div>
        </> : <p className="pf-library-no-results">书库还没有论文</p>}
      </section>
      <FanRuler papers={rulerPapers} focus={fanFocus} onMove={moveToCard} />
      {!publicMode && <div className="pf-library-drop-overlay" role="status" data-active={dragging || undefined} aria-hidden={!dragging}>
        <Upload size={26} aria-hidden="true" />松开以导入 PDF
      </div>}
    </div>
  );
}
