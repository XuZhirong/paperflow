import { AnimatePresence, m, useIsPresent } from "motion/react";
import { fadeVariants, MOTION, usePrefersReducedMotion } from "../lib/motion";
import { useOverlapFan } from "../hooks/useOverlapFan";
import { useSearchBarVisibility } from "../hooks/useSearchBarVisibility";
import { DISCOVER_CHANNELS } from "../lib/homeNavigation";
import { DISCOVER_FAN_STEP, STICKY_TOP } from "../lib/libraryFan";
import { RefreshGlyph } from "./CopyFeedbackButton";
import { FanRuler } from "./FanRuler";
import {
  AlertCircle,
  ArrowUpRight,
  BookOpen,
  Check,
  ChevronDown,
  Compass,
  Info,
  Library,
  Loader2,
  Plus,
  Search,
  Sparkles,
  X,
} from "lucide-react";
import {
  memo,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type FormEvent,
  type KeyboardEvent,
  type RefObject,
} from "react";
import {
  api,
  BUILTIN_DISCOVER_INTERESTS,
  discoverEnrichmentInput,
  formatCompactCount,
  formatDiscoverDate,
  hydrateDiscoverItem,
  isSafeHttpUrl,
  isSafeOrgIconUrl,
  resolveDiscoverLocalStatus,
  type DiscoverEnrichmentCacheEntry,
  type DiscoverResolvedStatus,
} from "../lib/api";
import { blurPointerClick } from "../lib/domUtils";
import { communityOrgIconUrl, communityVersion, findCommunityPaper, numericVersion, type CommunityImported } from "../lib/community";
import { displayDiscoverTitle, displayTagLabel, initialsMonogram, normalizePaperDomain } from "../lib/labels";
import { indexPaperInputs } from "../lib/paperOmni";
import { contributorLogin } from "../lib/publicDataSource";
import type {
  DiscoverChannel,
  DiscoverCommunitySubsource,
  DiscoverEnrichmentData,
  DiscoverFeedResponse,
  DiscoverPaperItem,
  DiscoverSort,
  DiscoverSourceId,
  DiscoverSourceWarning,
  DiscoverTier,
  DiscoverVenue,
  DiscoverVenueOption,
  DiscoverVenueTier,
  DiscoverWindow,
  PaperSummary,
} from "../types/api";
import type { CommunityCatalogItem, CommunityCatalogResponse } from "../types/community";
import { GlassSelect } from "./GlassSelect";
import { ReadOnlyStarRating } from "./HalfStarRating";
import { CommunityAttribution } from "./PaperCardParts";

const SOURCE_DISPLAY_NAMES: Record<DiscoverSourceId, string> = {
  hf: "HuggingFace",
  alphaxiv: "alphaXiv",
  venue: "顶会源",
  hn: "HN",
  github: "GitHub",
  media: "实验室与媒体",
  arxiv: "arXiv",
  openalex: "OpenAlex",
};

const COMMUNITY_SOURCES = [
  { value: "all", label: "全部" },
  { value: "github", label: "GitHub" },
  { value: "hn", label: "HN" },
  { value: "media", label: "实验室与媒体" },
] as const;

const WINDOW_OPTIONS = [
  { value: "1d", label: "今日" },
  { value: "7d", label: "本周" },
  { value: "30d", label: "本月" },
] as const;

const FEED_CACHE_LIMIT = 24;
const FEED_PAGE_SIZE = 40;
const CARD_BATCH_SIZE = 20;
const COUNT_FORMAT = new Intl.NumberFormat("zh-CN");
const SWR_DELAYS = [2500, 5000, 10000];
const feedSliceCache = new Map<string, DiscoverFeedResponse>();

function rememberFeedSlice(key: string, response: DiscoverFeedResponse) {
  feedSliceCache.delete(key);
  feedSliceCache.set(key, response);
  if (feedSliceCache.size > FEED_CACHE_LIMIT) {
    const oldest = feedSliceCache.keys().next();
    if (!oldest.done) feedSliceCache.delete(oldest.value);
  }
}

const TIER_LABELS: Record<DiscoverTier, string> = {
  all: "全部",
  oral: "Oral",
  spotlight: "Spotlight",
  poster: "Poster",
};

const SORT_OPTIONS = [
  { value: "hot", label: "综合热度" },
  { value: "relevance", label: "最贴合我" },
  { value: "newest", label: "最新发布" },
] as const;

const INTEREST_ALIASES: Record<string, readonly string[]> = {
  llm: [
    "llm",
    "large language model",
    "language model",
    "transformer",
    "pretraining",
    "post-training",
    "finetuning",
    "大模型",
    "语言模型",
  ],
  agent: [
    "agent",
    "agentic",
    "tool use",
    "multi-agent",
    "computer use",
    "coding agent",
    "gui agent",
    "智能体",
  ],
  推理: [
    "reasoning",
    "chain-of-thought",
    "cot",
    "test-time",
    "math",
    "theorem",
    "verifier",
    "推理",
  ],
  多模态: [
    "multimodal",
    "vision-language",
    "vlm",
    "vla",
    "image",
    "video",
    "audio",
    "diffusion",
    "3d",
    "多模态",
    "视觉",
  ],
  infra: [
    "infra",
    "infrastructure",
    "kernel",
    "cuda",
    "quantization",
    "kv cache",
    "serving",
    "distributed",
    "compiler",
    "fp8",
    "fp4",
    "flashattention",
    "system",
    "基础设施",
    "系统",
  ],
  rl: [
    "rl",
    "reinforcement learning",
    "rlhf",
    "grpo",
    "ppo",
    "dpo",
    "reward model",
    "policy optimization",
    "强化学习",
  ],
  recsys: [
    "recsys",
    "recommendation",
    "recommender",
    "ctr",
    "ranking",
    "retrieval",
    "搜广推",
    "推荐",
  ],
};

const ORG_TONES = [
  "var(--pf-accent)",
  "var(--pf-sem-method)",
  "var(--pf-sem-result)",
  "var(--pf-sem-limit)",
];

function formatFreshness(fetchedAt: string | null, nowMs: number): string {
  if (!fetchedAt) return "";
  const ms = Date.parse(fetchedAt);
  if (!Number.isFinite(ms)) return "";
  const diffMin = Math.max(0, Math.floor((nowMs - ms) / 60_000));
  if (diffMin < 1) return "刚刚更新";
  if (diffMin < 60) return `${diffMin} 分钟前更新`;
  const diffHours = Math.floor(diffMin / 60);
  if (diffHours < 24) return `${diffHours} 小时前更新`;
  const d = new Date(ms);
  return `${d.getMonth() + 1}/${d.getDate()} 更新`;
}

function escapeRegExp(str: string): string {
  return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function matchesToken(haystack: string, token: string): boolean {
  const clean = token.trim().toLowerCase();
  if (!clean) return false;
  if (/^[a-z0-9]{1,3}$/.test(clean)) {
    return new RegExp(`(?:^|[^a-z0-9])${escapeRegExp(clean)}(?:$|[^a-z0-9])`, "i").test(haystack);
  }
  return haystack.includes(clean);
}

function matchesInterest(item: DiscoverPaperItem, interest: string): boolean {
  const key = interest.trim().toLowerCase();
  if (!key) return true;
  const haystack = [
    item.title,
    item.title_zh ?? "",
    item.tldr_zh ?? "",
    item.abstract,
    item.venue_label ?? "",
    item.relevance_reason ?? "",
    ...item.topics,
  ]
    .join(" \n ")
    .toLowerCase();

  const aliases = INTEREST_ALIASES[key];
  if (aliases) {
    return aliases.some((alias) => matchesToken(haystack, alias));
  }
  return matchesToken(haystack, key);
}

function matchesLocalQuery(item: DiscoverPaperItem, query: string): boolean {
  const tokens = query
    .trim()
    .toLowerCase()
    .split(/\s+/)
    .filter(Boolean);
  if (tokens.length === 0) return true;
  const haystack = [
    item.title,
    item.title_zh ?? "",
    item.tldr_zh ?? "",
    item.abstract,
    item.primary_org ?? "",
    item.venue_label ?? "",
    item.arxiv_id ?? "",
    ...item.authors,
    ...item.topics,
  ]
    .join(" \n ")
    .toLowerCase();
  return tokens.every((tok) => haystack.includes(tok));
}

export function DiscoverOrgMark({
  org,
  iconUrl,
  validateIconUrl = isSafeOrgIconUrl,
  size = "sm",
}: {
  org: string | null;
  iconUrl: string | null;
  validateIconUrl?: (url: string) => boolean;
  size?: "sm" | "md";
}) {
  const [image, setImage] = useState<{ url: string; status: "loaded" | "failed" } | null>(null);
  const status = image?.url === iconUrl ? image?.status : undefined;
  const safeIcon = iconUrl && validateIconUrl(iconUrl) && status !== "failed" ? iconUrl : null;
  const loaded = status === "loaded";
  const cleanOrg = org?.trim() ?? "";

  const monogram = initialsMonogram(cleanOrg, true);

  const hash = Array.from(cleanOrg.toLowerCase()).reduce(
    (seed, ch) => (seed * 31 + (ch.codePointAt(0) ?? 0)) >>> 0,
    0,
  );
  const tint = cleanOrg ? ORG_TONES[hash % ORG_TONES.length] : "var(--pf-text-muted)";

  if (!safeIcon && !monogram) return null;

  return (
    <span
      className={`pf-discover-org-mark is-${size}${loaded ? " has-img" : ""}`}
      style={{ "--pf-org-tint": tint } as CSSProperties}
      aria-hidden="true"
    >
      {!loaded && <span>{monogram}</span>}
      {safeIcon && (
        <img
          key={safeIcon}
          src={safeIcon}
          alt=""
          loading="lazy"
          decoding="async"
          referrerPolicy="no-referrer"
          onLoad={({ currentTarget: { naturalWidth, naturalHeight } }) => {
            setImage({ url: safeIcon, status: naturalWidth > 0 && naturalHeight > 0 ? "loaded" : "failed" });
          }}
          onError={() => setImage({ url: safeIcon, status: "failed" })}
        />
      )}
    </span>
  );
}

function channelHeading(
  channel: DiscoverChannel,
  venue: DiscoverVenue,
  venueYear: number,
  remoteSearchQuery: string | null,
): string {
  if (remoteSearchQuery) return `“${remoteSearchQuery}”`;
  switch (channel) {
    case "hf":
      return "HuggingFace 每日论文";
    case "alphaxiv":
      return "alphaXiv 热门";
    case "venue":
      return `${venue} ${venueYear} 顶会精选`;
    case "hn":
      return "社区与媒体热议";
    case "community":
      return "社区精读";
    default:
      return "综合热榜";
  }
}

function publishedTimestamp(item: DiscoverPaperItem): number {
  if (item.published_at) {
    const iso = item.published_at;
    const ms = Date.parse(/T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?$/.test(iso) ? `${iso}Z` : iso);
    if (Number.isFinite(ms)) return ms;
  }
  return 0;
}

function compareTitles(a: DiscoverPaperItem, b: DiscoverPaperItem): number {
  const left = a.title.toLowerCase();
  const right = b.title.toLowerCase();
  return left < right ? -1 : left > right ? 1 : 0;
}

function DiscoverTitle({ item }: { item: { title: string; title_zh?: string | null } }) {
  const enriched = Boolean(item.title_zh?.trim());
  const titleEn = displayDiscoverTitle(item.title);
  const previous = useRef(enriched);
  const title = useRef<HTMLHeadingElement>(null);
  useLayoutEffect(() => {
    if (enriched && !previous.current && title.current) title.current.dataset.liveEnriched = "";
    previous.current = enriched;
  }, [enriched]);

  return <div className="pf-discover-titles">
    {enriched ? <>
      <h2 className="pf-discover-title-zh" ref={title}>{displayDiscoverTitle(item.title_zh ?? "")}</h2>
      <div className="pf-discover-title-en" lang="en">{titleEn}</div>
    </> : <h2 className="pf-discover-title-en-primary" lang="en">{titleEn}</h2>}
  </div>;
}

function DiscoverResults({ children }: { children: React.ReactNode }) {
  const present = useIsPresent();
  const reduced = usePrefersReducedMotion();
  const transition = reduced ? MOTION.reducedFade : MOTION.contentFade;
  return <m.div className="pf-discover-results-view" data-exiting={present ? undefined : ""} inert={!present}
    variants={fadeVariants(transition, transition)} initial="initial" animate="animate" exit="exit">
    {children}
  </m.div>;
}

type DiscoverStatus = ReturnType<typeof resolveDiscoverLocalStatus>;

function DiscoverIngestButton({ status, onImport, onOpen }: {
  status: DiscoverStatus;
  onImport: () => void;
  onOpen: (paperId: string) => void;
}) {
  const reduced = usePrefersReducedMotion();
  const { state, paperId, progress, justCompleted } = status;
  const pending = state === "processing" || state === "queued";
  const visualState = pending ? "pending" : state === "ready" && justCompleted ? "completed" : state;
  const label = {
    none: "导入", importing: "导入中", ready: justCompleted ? "已导入" : "打开", failed: "查看状态",
    queued: progress === null ? "排队中" : `准备中 ${progress}%`,
    processing: progress === null ? "准备中" : `准备中 ${progress}%`,
  }[state];
  const accessibleLabel = state === "ready" ? (justCompleted ? "已导入，打开精读" : "打开精读") : label;
  const tone = {
    none: "import", importing: "progress", queued: "progress", processing: "progress",
    ready: "ready", failed: "warn",
  }[state];
  const titles = {
    ready: "已在本地论文库就绪，点击打开精读",
    failed: "本地处理已暂停或中断，点击查看",
  };
  const title = pending ? "点击前往查看精读准备进度" : state === "ready" || state === "failed" ? titles[state] : undefined;
  const transition = reduced ? MOTION.reducedFade : MOTION.popoverExit;
  return <button type="button" className={`pf-discover-action-btn is-${tone}`} aria-label={accessibleLabel} title={title}
    disabled={state === "importing"} onClick={() => {
      if (state === "none") onImport();
      else if (paperId) onOpen(paperId);
    }}>
    <AnimatePresence initial={false}>
      <m.span key={visualState} className="pf-discover-action-content" aria-hidden="true"
        variants={fadeVariants(transition, transition)} initial="initial" animate="animate" exit="exit">
        {state === "none" && <Plus size={13} />}
        {state === "importing" && <Loader2 size={12} className="pf-spin" />}
        {pending && <span className="pf-pulse-dot" />}
        {state === "ready" && (justCompleted ? <Check size={12.5} strokeWidth={2.2} /> : <BookOpen size={12.5} />)}
        <span>{label}</span>
      </m.span>
    </AnimatePresence>
  </button>;
}

export type DiscoverScrollState = "top" | "near-top" | "scrolled";

interface DiscoverCanvasProps {
  channel: DiscoverChannel;
  channelSelectRequest?: number;
  communitySubsource: DiscoverCommunitySubsource;
  windowRange: DiscoverWindow;
  venue: DiscoverVenue;
  venueYear: number;
  tier: DiscoverTier;
  venues: DiscoverVenueOption[];
  activeInterest: string | null;
  interests: string[];
  profileHash: string;
  llmAvailable: boolean;
  enrichmentByKey: Readonly<Record<string, DiscoverEnrichmentCacheEntry>>;
  selectedPreviewKey: string | null;
  scrollToTopRequest?: number;
  searchInputRef: RefObject<HTMLInputElement | null>;
  onSearchVisibilityChange: (visible: boolean) => void;
  onRemoteSearchActiveChange?: (active: boolean) => void;
  initialSearch?: string;
  interactionPaused?: boolean;
  papers: PaperSummary[];
  communitySourceUrl: string;
  onCommunityImported: CommunityImported;
  onOpenCommunitySettings: () => void;
  processingByPaper: Readonly<Record<string, number>>;
  justCompletedPaperIds: ReadonlySet<string>;
  importingKeys: ReadonlySet<string>;
  importedKeyToPaperId: Readonly<Record<string, string>>;
  deletedPaperIds: ReadonlySet<string>;
  savingInterests: boolean;
  onChannelChange: (channel: DiscoverChannel) => void;
  onActiveInterestChange: (interest: string | null) => void;
  onAddInterest: (interest: string) => Promise<boolean>;
  onRemoveInterest: (interest: string) => Promise<void>;
  onCommunitySubsourceChange: (subsource: DiscoverCommunitySubsource) => void;
  onWindowChange: (window: DiscoverWindow) => void;
  onVenueChange: (venue: DiscoverVenue) => void;
  onVenueYearChange: (year: number) => void;
  onTierChange: (tier: DiscoverTier) => void;
  onFeedMeta: (meta: {
    interests: string[];
    profileHash: string;
    availableVenues: DiscoverVenueOption[];
    llmAvailable: boolean;
  }) => void;
  onEnrichmentsMerged: (
    items: Record<string, DiscoverEnrichmentData>,
    llmAvailable: boolean,
    profileHash: string,
  ) => void;
  onSelectPreview: (item: DiscoverPaperItem, sourceProfileHash: string) => void;
  onImportItem: (item: DiscoverPaperItem) => void;
  onOpenPaper: (paperId: string) => void;
  onScrollStateChange: (state: DiscoverScrollState) => void;
}

function DiscoverSignal({ source, label, comments }: {
  source: DiscoverSourceId;
  label: string;
  comments?: number | null;
}) {
  // Feed labels carry the displayed count. Venue years and media names are plain labels.
  const metric = source !== "venue" && source !== "media"
    ? /^(.+?)( ★)? (\d+(?:\.\d+)?[kKmMbB]?)$/.exec(label)
    : null;

  return (
    <span className="pf-discover-signal" title={comments == null ? undefined : `${comments} 条评论`}>
      {metric ? <>
        <span className="pf-discover-signal-label">{metric[1]}</span>
        {metric[2] && <>{" "}<span className="pf-discover-signal-star">★</span></>}
        {" "}<span className="pf-discover-signal-value">{metric[3]}</span>
      </> : label}
    </span>
  );
}

function DiscoverTopics({ topics }: { topics: string[] }) {
  if (!topics.length) return null;
  return (
    <span className="pf-discover-topics">
      {topics.slice(0, 3).map((topic) => (
        <span key={topic} className="pf-discover-topic-tag">{displayTagLabel(topic.replace(/^#+\s*/, ""))}</span>
      ))}
    </span>
  );
}

const DiscoverRow = memo(function DiscoverRow({
  item, index, title, status, isSelected, reduced, profileHash, onMove, onSelectPreview, onImportItem, onOpenPaper,
}: Pick<DiscoverCanvasProps, "profileHash" | "onSelectPreview" | "onImportItem" | "onOpenPaper"> & {
  item: DiscoverPaperItem;
  index: number;
  title: string;
  status: DiscoverResolvedStatus;
  isSelected: boolean;
  reduced: boolean;
  onMove: (index: number) => void;
}) {
  const dateLabel = formatDiscoverDate(item.published_at, item.year);
  const highRelevance =
    item.relevance_score !== null && item.relevance_score >= 75;
  const ghStars = formatCompactCount(item.github_stars);
  const showCode = item.github_url && !item.sources.some((src) => src.source === "github");
  const isArticle = item.item_kind === "article";
  const articleUrl = isArticle && isSafeHttpUrl(item.paper_url) ? item.paper_url : null;
  const signalSources = item.venue_label
    ? item.sources.filter((src) => src.source !== "venue")
    : item.sources;
  const hasSignals = signalSources.length > 0 || showCode;
  const returnToCard = () => onMove(index);
  const activateCard = (card: HTMLElement) => {
    if (card.parentElement?.hasAttribute("data-tucked")) returnToCard();
    else onSelectPreview(item, profileHash);
  };

  return (
    <li className="pf-discover-slot">
      <article
        className={`pf-discover-row${isSelected ? " is-selected" : ""}${status.justCompleted ? " is-newly-ready" : ""}`}
        data-fan-card={item.canonical_key}
        onClick={(e) => {
          if (!(e.target instanceof Element) || e.target.closest("button, a") || window.getSelection()?.toString()) return;
          activateCard(e.currentTarget);
        }}
      >
        <span className="pf-card-sheen-clip" aria-hidden="true"><span data-card-sheen /></span>
        {isSelected && <m.span className="pf-discover-active-rule" aria-hidden="true"
          layoutId={reduced ? undefined : "discover-active-row"} transition={MOTION.spatialSpring} />}
        <header className="pf-discover-rail">
          <div className="pf-discover-byline" data-fan-byline>
            <span data-fan-org aria-hidden="true">
              <DiscoverOrgMark org={item.primary_org} iconUrl={item.org_icon_url} />
            </span>
            <div className="pf-discover-rail-labels">
              <div className="pf-discover-provenance" data-fan-provenance>
                {item.primary_org && (
                  <span className="pf-discover-org-name" title={item.primary_org}>{item.primary_org}</span>
                )}

                {dateLabel && <>
                  {item.primary_org && <span aria-hidden="true">·</span>}
                  <span className="pf-discover-date">{dateLabel}</span>
                </>}

                {item.venue_label && (
                  <span
                    className={`pf-discover-venue${
                      item.venue_tier === "oral" || item.venue_tier === "spotlight"
                        ? " is-distinguished"
                        : ""
                    }`}
                    title={item.venue_label}
                  >
                    {item.venue_label}
                  </span>
                )}

                {isArticle && <span className="pf-discover-article-label">外部文章</span>}

                {highRelevance && (
                  <span
                    className="pf-discover-relevance"
                    title={item.relevance_reason ?? `与你的关注方向高度贴合（${Math.round(item.relevance_score ?? 0)}）`}
                  >
                    <Sparkles size={11} aria-hidden="true" />
                    <span>贴合</span>
                  </span>
                )}
              </div>
              <button type="button" className="pf-discover-tucked-title" data-fan-spine inert aria-hidden="true"
                lang={item.title_zh?.trim() ? "zh-CN" : "en"} title={title} onClick={returnToCard}>{title}</button>
            </div>
          </div>
        </header>

        <div
          className="pf-discover-row-main"
          data-fan-body data-fan-focus
          role="button"
          tabIndex={0}
          aria-label={title}
          aria-pressed={isSelected}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              if (e.currentTarget.parentElement) activateCard(e.currentTarget.parentElement);
            }
          }}
        >
          <div className="pf-discover-folio-body">
            <DiscoverTitle item={item} />
            <div data-fan-summary>
              {item.tldr_zh ? (
                <p className="pf-discover-tldr">{item.tldr_zh}</p>
              ) : item.abstract ? (
                <p className="pf-discover-abstract-snippet" lang="en">{item.abstract}</p>
              ) : null}
              {highRelevance && item.relevance_reason && (
                <p className="pf-discover-reason">{item.relevance_reason}</p>
              )}
            </div>
          </div>

          <div className="pf-discover-colophon" data-fan-colophon
            hidden={!hasSignals && !item.topics.length}>
            {hasSignals && (
              <span className="pf-discover-signals">
                {signalSources.map((src, idx) => (
                  <DiscoverSignal key={`${src.source}-${src.label}-${idx}`}
                    source={src.source} label={src.label} comments={src.comments} />
                ))}
                {showCode && <DiscoverSignal source="github" label={ghStars ? `GitHub ★ ${ghStars}` : "GitHub"} />}
              </span>
            )}
            <DiscoverTopics topics={item.topics} />
          </div>
        </div>

        <div className="pf-discover-action-col" data-fan-actions>
          {articleUrl ? (
            <a
              className="pf-discover-action-btn is-external"
              href={articleUrl}
              target="_blank"
              rel="noopener noreferrer"
            >
              <span>阅读原文</span>
              <ArrowUpRight size={13} aria-hidden="true" />
            </a>
          ) : !isArticle && (
            <DiscoverIngestButton status={status} onImport={() => onImportItem(item)} onOpen={onOpenPaper} />
          )}
        </div>
      </article>
    </li>
  );
});

const CommunityDiscoverRow = memo(function CommunityDiscoverRow({
  item, index, title, topics, sourceUrl, existing, importedId, pending, onMove, onImport, onOpenPaper,
}: {
  item: CommunityCatalogItem;
  index: number;
  title: string;
  topics: string[];
  sourceUrl: string;
  existing: PaperSummary | null;
  importedId?: string;
  pending: boolean;
  onMove: (index: number) => void;
  onImport: (slug: string, upgrade: boolean) => void;
  onOpenPaper: (paperId: string) => void;
}) {
  const version = communityVersion(item.arxiv_version);
  const availableVersion = numericVersion(item.arxiv_version);
  const localVersion = numericVersion(existing?.arxiv_version);
  const upgrade = Boolean(existing && availableVersion !== null && localVersion !== null && availableVersion > localVersion);
  const openId = upgrade ? null : existing?.id ?? importedId;
  const contributor = contributorLogin(item);
  const rating = item.ai_rating;
  const label = pending ? "导入中" : openId ? "打开" : upgrade ? `升级至 ${version}` : "1 秒导入";

  return <li className="pf-discover-slot">
    <article className="pf-discover-row pf-discover-community-row" data-fan-card={item.slug} onClick={(event) => {
      if (event.currentTarget.parentElement?.hasAttribute("data-tucked") &&
          event.target instanceof Element && !event.target.closest("button, a")) onMove(index);
    }}>
      <span className="pf-card-sheen-clip" aria-hidden="true"><span data-card-sheen /></span>
      <header className="pf-discover-rail">
        <div className="pf-discover-byline" data-fan-byline>
          <span data-fan-org aria-hidden="true">
            <DiscoverOrgMark org={item.primary_org ?? null} iconUrl={communityOrgIconUrl(sourceUrl, item)} validateIconUrl={isSafeHttpUrl} />
          </span>
          <div className="pf-discover-rail-labels">
            <div className="pf-discover-provenance" data-fan-provenance>
              {item.primary_org && <span className="pf-discover-org-name" title={item.primary_org}>{item.primary_org}</span>}
              {item.year && <>
                {item.primary_org && <span aria-hidden="true">·</span>}
                <span className="pf-discover-date">{item.year}</span>
              </>}
              {version && <>
                {(item.primary_org || item.year) && <span aria-hidden="true">·</span>}
                <span className="pf-discover-version-pill">{version}</span>
              </>}
            </div>
            <button type="button" className="pf-discover-tucked-title" data-fan-spine inert aria-hidden="true"
              lang={item.title_zh?.trim() ? "zh-CN" : "en"} title={title} onClick={() => onMove(index)}>{title}</button>
          </div>
        </div>
      </header>
      <div className="pf-discover-row-main" data-fan-body>
        <div className="pf-discover-folio-body">
          <DiscoverTitle item={item} />
          <div data-fan-summary>{item.one_line_summary && <p className="pf-discover-tldr">{item.one_line_summary}</p>}</div>
        </div>
        <div className="pf-discover-colophon" data-fan-colophon hidden={rating == null && !contributor && !topics.length}>
          {(rating != null || contributor) && (
            <span className="pf-discover-community-meta">
              {rating != null && <ReadOnlyStarRating rating={rating} />}
              {rating != null && contributor && <span className="pf-discover-attribution-divider" aria-hidden="true" />}
              <CommunityAttribution handle={contributor} />
            </span>
          )}
          <DiscoverTopics topics={topics} />
        </div>
      </div>
      <div className="pf-discover-action-col" data-fan-actions>
        <button type="button" data-fan-focus className={`pf-discover-action-btn ${pending ? "is-progress" : openId ? "is-ready" : "is-import"}`}
          disabled={pending} onClick={() => openId ? onOpenPaper(openId) : onImport(item.slug, upgrade)}>
          <span className="pf-discover-action-content">
            {pending ? <Loader2 size={12} className="pf-spin" aria-hidden="true" />
              : openId ? <BookOpen size={12.5} aria-hidden="true" /> : !upgrade && <Plus size={13} aria-hidden="true" />}
            <span>{label}</span>
          </span>
        </button>
      </div>
    </article>
  </li>;
});

export function DiscoverCanvas({
  channel,
  channelSelectRequest,
  communitySubsource,
  windowRange,
  venue,
  venueYear,
  tier,
  venues,
  activeInterest,
  interests,
  profileHash,
  llmAvailable,
  enrichmentByKey,
  selectedPreviewKey,
  scrollToTopRequest,
  searchInputRef,
  onSearchVisibilityChange,
  onRemoteSearchActiveChange,
  initialSearch,
  interactionPaused,
  papers,
  communitySourceUrl,
  onCommunityImported,
  onOpenCommunitySettings,
  processingByPaper,
  justCompletedPaperIds,
  importingKeys,
  importedKeyToPaperId,
  deletedPaperIds,
  savingInterests,
  onChannelChange,
  onActiveInterestChange,
  onAddInterest,
  onRemoveInterest,
  onCommunitySubsourceChange,
  onWindowChange,
  onVenueChange,
  onVenueYearChange,
  onTierChange,
  onFeedMeta,
  onEnrichmentsMerged,
  onSelectPreview,
  onImportItem,
  onOpenPaper,
  onScrollStateChange,
}: DiscoverCanvasProps) {
  const reduced = usePrefersReducedMotion();
  const [addingInterest, setAddingInterest] = useState(false);
  const [interestInput, setInterestInput] = useState("");
  const interestOptions = useMemo(() => {
    const persisted = new Map(interests.filter((word) => word.trim()).map((word) => [word.trim().toLowerCase(), word]));
    const options = new Map<string, string>(BUILTIN_DISCOVER_INTERESTS.map((word) => [word.toLowerCase(), word]));
    for (const [key, word] of persisted) {
      if (!options.has(key)) options.set(key, word.trim());
    }
    return [...options].map(([key, word]) => ({ key, word, saved: persisted.get(key) }));
  }, [interests]);

  const [sort, setSort] = useState<DiscoverSort>("hot");
  const [searchInput, setSearchInput] = useState(initialSearch ?? "");
  const [remoteSearchQuery, setRemoteSearchQuery] = useState<string | null>(initialSearch ?? null);
  const [debouncedVenueQuery, setDebouncedVenueQuery] = useState("");
  const [communityTag, setCommunityTag] = useState("");
  const [catalogSnapshot, setCatalogSnapshot] = useState<{
    sourceUrl: string;
    response?: CommunityCatalogResponse;
    loading: boolean;
  }>();
  const [communityImports, setCommunityImports] = useState<ReadonlySet<string>>(new Set());
  const [importedCommunityIds, setImportedCommunityIds] = useState<Record<string, string>>({});
  const [communityImportError, setCommunityImportError] = useState<{ sourceUrl: string; message: string }>();
  const previousChannelSelect = useRef(channelSelectRequest);
  const handleClearSearch = useCallback(() => {
    setSearchInput("");
    setRemoteSearchQuery(null);
    setDebouncedVenueQuery("");
  }, []);
  useLayoutEffect(() => {
    if (previousChannelSelect.current === channelSelectRequest) return;
    previousChannelSelect.current = channelSelectRequest;
    handleClearSearch();
  }, [channelSelectRequest, handleClearSearch]);
  const remoteSearchActive = Boolean(remoteSearchQuery);
  useLayoutEffect(() => {
    onRemoteSearchActiveChange?.(remoteSearchActive);
  }, [onRemoteSearchActiveChange, remoteSearchActive]);
  const isVenueFeed = channel === "venue" && !remoteSearchQuery;
  const isCommunityFeed = channel === "community" && !remoteSearchQuery;
  const venueQuery = isVenueFeed ? debouncedVenueQuery : "";
  const venueSearchInput = searchInput.trim();
  const subsource = channel === "hn" && !remoteSearchQuery ? communitySubsource : "all";
  const venueYears = venues.find((option) => option.venue === venue)?.years ?? [venueYear];
  const venueKey = `venue:${venue}:${venueYear}:${JSON.stringify(venueQuery)}`;
  const sliceKey = remoteSearchQuery
    ? `search:${remoteSearchQuery}`
    : isVenueFeed ? `${venueKey}:${tier}` : `${channel}:${windowRange}:${subsource}`;
  const sortedSliceKey = remoteSearchQuery ? sliceKey : `${sliceKey}|sort:${sort}`;
  const fetchKey = sort === "relevance" ? `${sortedSliceKey}|profile:${profileHash}` : sortedSliceKey;
  const feedParams = useMemo(
    () => channel === "community" ? null :
      { channel, subsource, window: windowRange, venue, year: venueYear, tier, sort, q: venueQuery, limit: FEED_PAGE_SIZE },
    [channel, subsource, windowRange, venue, venueYear, tier, sort, venueQuery],
  );

  const [rawItems, setRawItems] = useState<DiscoverPaperItem[]>([]);
  const [totalCount, setTotalCount] = useState<number>();
  const [hasMore, setHasMore] = useState(false);
  const [allCount, setAllCount] = useState(0);
  const [availableTiers, setAvailableTiers] = useState<DiscoverVenueTier[]>([]);
  const [tierCounts, setTierCounts] = useState<NonNullable<DiscoverFeedResponse["tier_counts"]>>({});
  const [nextOffset, setNextOffset] = useState(0);
  const [loadingMore, setLoadingMore] = useState(false);
  const [loadMoreError, setLoadMoreError] = useState(false);
  const [feedProfileHash, setFeedProfileHash] = useState("");
  const [fetchedAt, setFetchedAt] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [warnings, setWarnings] = useState<DiscoverSourceWarning[]>([]);
  const [nowMs, setNowMs] = useState(() => Date.now());
  const [enrichTick, setEnrichTick] = useState(0);

  const scrollRef = useRef<HTMLDivElement | null>(null);
  const searchBarRef = useRef<HTMLDivElement>(null);
  const listRef = useRef<HTMLOListElement>(null);
  const scrollState = useRef<DiscoverScrollState>("top");
  const mountedRef = useRef(true);
  const catalogRequestRef = useRef<{ sourceUrl: string } | null>(null);
  const communityImportsInFlight = useRef(new Set<string>());
  const feedControllerRef = useRef<AbortController | null>(null);
  const loadMoreControllerRef = useRef<AbortController | null>(null);
  const swrTimerRef = useRef<number | null>(null);
  const settledCardKeysRef = useRef<Set<string>>(new Set());
  const inFlightCardKeysRef = useRef<Set<string>>(new Set());
  const enrichControllerRef = useRef<AbortController | null>(null);
  const onFeedMetaRef = useRef(onFeedMeta);
  onFeedMetaRef.current = onFeedMeta;
  const onEnrichmentsMergedRef = useRef(onEnrichmentsMerged);
  onEnrichmentsMergedRef.current = onEnrichmentsMerged;

  const currentCatalog = catalogSnapshot?.sourceUrl === communitySourceUrl ? catalogSnapshot : undefined;
  const catalog = currentCatalog?.response;
  const catalogLoading = currentCatalog?.loading ?? true;
  const loadCommunityCatalog = useCallback(async (refresh = false) => {
    if (catalogRequestRef.current?.sourceUrl === communitySourceUrl) return;
    const request = { sourceUrl: communitySourceUrl };
    catalogRequestRef.current = request;
    setCatalogSnapshot((current) => ({ ...request, loading: true,
      response: current?.sourceUrl === communitySourceUrl ? current.response : undefined }));
    const response = await api.getCommunityCatalog(refresh).catch((err): CommunityCatalogResponse => ({
      configured: Boolean(communitySourceUrl),
      reachable: false,
      items: [],
      error: err instanceof Error && err.message ? err.message : null,
    }));
    if (!mountedRef.current || catalogRequestRef.current !== request) return;
    catalogRequestRef.current = null;
    setCatalogSnapshot({ ...request, response, loading: false });
  }, [communitySourceUrl]);

  useEffect(() => {
    if (isCommunityFeed && !catalog) void loadCommunityCatalog();
  }, [isCommunityFeed, catalog, loadCommunityCatalog]);

  const importCommunity = useCallback(async (slug: string, upgrade: boolean) => {
    const pending = communityImportsInFlight.current;
    if (pending.has(slug)) return;
    pending.add(slug);
    setCommunityImports(new Set(pending));
    setCommunityImportError(undefined);
    try {
      const result = upgrade ? await api.importCommunity(slug, true) : await api.importCommunity(slug);
      // Older imports can fall outside the current library page.
      setImportedCommunityIds((current) => ({ ...current, [slug]: result.paper_id }));
      await onCommunityImported(result, false);
    } catch (err) {
      setCommunityImportError({ sourceUrl: communitySourceUrl,
        message: err instanceof Error ? err.message : "请稍后重试" });
    } finally {
      pending.delete(slug);
      setCommunityImports(new Set(pending));
    }
  }, [communitySourceUrl, onCommunityImported]);

  // Periodic minute clock for relative "X 分钟前更新" freshness caption
  useEffect(() => {
    const id = window.setInterval(() => setNowMs(Date.now()), 60_000);
    return () => window.clearInterval(id);
  }, []);

  // Keep a conference query when refining its venue, year or tier.
  const navKey = `${channel}:${windowRange}:${venue}:${venueYear}:${tier}`;
  const previousNavRef = useRef({ key: navKey, channel });
  useEffect(() => {
    const previous = previousNavRef.current;
    if (previous.key === navKey) return;
    previousNavRef.current = { key: navKey, channel };
    setRemoteSearchQuery(null);
    if (!isVenueFeed || previous.channel !== "venue") {
      setSearchInput("");
      setDebouncedVenueQuery("");
    }
  }, [navKey, channel, isVenueFeed]);

  useEffect(() => {
    if (!isVenueFeed) return;
    const timer = window.setTimeout(() => setDebouncedVenueQuery(venueSearchInput), 260);
    return () => window.clearTimeout(timer);
  }, [isVenueFeed, venueSearchInput]);

  // Clean up enrichment and scroll state on unmount.
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      onScrollStateChange("top");
      enrichControllerRef.current?.abort();
      enrichControllerRef.current = null;
      inFlightCardKeysRef.current.clear();
    };
  }, [onScrollStateChange]);

  const applyVenueMeta = useCallback((res: DiscoverFeedResponse) => {
    const tiers = res.available_tiers ?? [];
    setAllCount(res.all_count ?? res.total_count ?? res.items.length);
    setAvailableTiers(tiers);
    setTierCounts(res.tier_counts ?? {});
    if (isVenueFeed && tier !== "all" && !tiers.includes(tier)) {
      onTierChange("all");
    }
  }, [isVenueFeed, tier, onTierChange]);

  const applyFeedResponse = useCallback(
    (res: DiscoverFeedResponse, publishMeta = true) => {
      setRawItems(res.items);
      setTotalCount(res.total_count);
      setHasMore(res.has_more ?? false);
      applyVenueMeta(res);
      setNextOffset((res.offset ?? 0) + res.items.length);
      setFeedProfileHash(res.profile_hash);
      setFetchedAt(res.fetched_at);
      setRefreshing(res.refreshing);
      setWarnings(res.source_warnings ?? []);
      setError(null);
      setNowMs(Date.now());
      if (publishMeta) {
        onFeedMetaRef.current({
          interests: res.interests ?? [],
          profileHash: res.profile_hash ?? "",
          availableVenues: res.available_venues ?? [],
          llmAvailable: res.llm_available,
        });
      }
    },
    [applyVenueMeta],
  );

  const cancelFeed = useCallback(() => {
    feedControllerRef.current?.abort();
    feedControllerRef.current = null;
    loadMoreControllerRef.current?.abort();
    loadMoreControllerRef.current = null;
    if (swrTimerRef.current !== null) {
      window.clearTimeout(swrTimerRef.current);
      swrTimerRef.current = null;
    }
  }, []);

  const loadFeed = useCallback(
    ({ forceRefresh = false, silent = false }: { forceRefresh?: boolean; silent?: boolean } = {}) => {
      const slice = remoteSearchQuery ? { query: remoteSearchQuery } : feedParams;
      if (!slice) return;
      cancelFeed();
      setLoadingMore(false);
      setLoadMoreError(false);
      const controller = new AbortController();
      feedControllerRef.current = controller;
      const cached = forceRefresh ? undefined : feedSliceCache.get(fetchKey);
      const background = silent || cached !== undefined;

      if (cached) {
        rememberFeedSlice(fetchKey, cached);
        // Cached rows may predate changes to the current interest profile or venue options.
        applyFeedResponse(cached, false);
        setLoading(false);
      } else if (!background) {
        setLoading(true);
        setError(null);
        setRawItems([]);
        setTotalCount(undefined);
        setHasMore(false);
        setAllCount(0);
        setAvailableTiers([]);
        setTierCounts({});
        setNextOffset(0);
        setWarnings([]);
      }
      if (forceRefresh) setRefreshing(true);

      const sync = async (attempt: number) => {
        if (controller.signal.aborted) return;
        try {
          const res = "query" in slice
            ? await api.searchDiscover(slice.query, { limit: 25, signal: controller.signal })
            : await api.getDiscoverFeed(
                { ...slice, refresh: forceRefresh && attempt === 0 },
                controller.signal,
              );
          if (controller.signal.aborted) return;

          const previous = feedSliceCache.get(fetchKey);
          if (previous && Boolean(previous.items.length && !res.items.length && res.source_warnings?.length)) {
            applyFeedResponse({
              ...previous,
              refreshing: res.refreshing,
              source_warnings: res.source_warnings,
            }, false);
          } else {
            rememberFeedSlice(fetchKey, res);
            applyFeedResponse(res);
          }
          setLoading(false);

          const delay = SWR_DELAYS[attempt];
          if (res.refreshing && delay !== undefined) {
            swrTimerRef.current = window.setTimeout(() => {
              swrTimerRef.current = null;
              void sync(attempt + 1);
            }, delay);
          } else if (res.refreshing) {
            setRefreshing(false);
          }
        } catch (err) {
          if (controller.signal.aborted) return;
          if (!background && attempt === 0) {
            setError(err instanceof Error ? err.message : "榜单加载失败，请稍后重试");
          }
          setLoading(false);
          setRefreshing(false);
        }
      };
      void sync(0);
    },
    [cancelFeed, fetchKey, remoteSearchQuery, feedParams, applyFeedResponse],
  );

  const loadMore = async () => {
    if (!feedParams || !hasMore || loading || refreshing || error || remoteSearchQuery || loadMoreControllerRef.current) return;

    // A pending page-zero revalidation must not replace the appended rows.
    cancelFeed();
    const controller = new AbortController();
    loadMoreControllerRef.current = controller;
    setLoadingMore(true);
    setLoadMoreError(false);

    // Advance by server rows, even when canonical-key deduplication hides some of them.
    const offset = Math.max(rawItems.length, nextOffset);
    try {
      const res = await api.getDiscoverFeed({ ...feedParams, offset }, controller.signal);
      if (controller.signal.aborted) return;
      setRawItems((current) => {
        const seen = new Set(current.map((item) => item.canonical_key));
        const appended = res.items.filter((item) => {
          if (seen.has(item.canonical_key)) return false;
          seen.add(item.canonical_key);
          return true;
        });
        return [...current, ...appended];
      });
      setNextOffset((res.offset ?? offset) + res.items.length);
      setHasMore(Boolean(res.has_more && res.items.length));
      if (res.total_count !== undefined) setTotalCount(res.total_count);
      applyVenueMeta(res);
    } catch {
      if (!controller.signal.aborted) setLoadMoreError(true);
    } finally {
      if (loadMoreControllerRef.current === controller) {
        loadMoreControllerRef.current = null;
        setLoadingMore(false);
      }
    }
  };

  // Hydrate revisited slices before paint. Remote search sorts client-side.
  useLayoutEffect(() => {
    if (isCommunityFeed) return;
    loadFeed();
    return cancelFeed;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [fetchKey, isCommunityFeed]);

  // Index local papers for O(1) live status resolution
  const paperIndices = useMemo(() => {
    const byId = new Map<string, PaperSummary>();
    const byCanonicalKey = new Map<string, PaperSummary>();
    const byArxivId = new Map<string, PaperSummary>();
    for (const p of papers) {
      byId.set(p.id, p);
      if (p.canonical_key) byCanonicalKey.set(p.canonical_key, p);
      if (p.arxiv_id) byArxivId.set(p.arxiv_id.toLowerCase(), p);
    }
    return { byId, byCanonicalKey, byArxivId };
  }, [papers]);

  const effectiveProfileHash = profileHash || feedProfileHash;
  const prevProfileHashRef = useRef(effectiveProfileHash);
  if (prevProfileHashRef.current !== effectiveProfileHash) {
    prevProfileHashRef.current = effectiveProfileHash;
    settledCardKeysRef.current.clear();
  }

  // Clear settled cache whenever LLM availability recovers (e.g. after saving Settings)
  const prevLlmAvailableRef = useRef(llmAvailable);
  useEffect(() => {
    if (!prevLlmAvailableRef.current && llmAvailable) {
      settledCardKeysRef.current.clear();
      setEnrichTick((t) => t + 1);
    }
    prevLlmAvailableRef.current = llmAvailable;
  }, [llmAvailable]);

  // Abort active card enrichment ONLY on channel/slice change or profile_hash change
  // (never on card click, detail enrich, sort toggle, or typing in local filter).
  useEffect(() => {
    return () => {
      enrichControllerRef.current?.abort();
      enrichControllerRef.current = null;
      inFlightCardKeysRef.current.clear();
    };
  }, [sliceKey, effectiveProfileHash]);

  const hydratedItems = useMemo(
    () =>
      rawItems.map((item) =>
        hydrateDiscoverItem(item, enrichmentByKey, effectiveProfileHash, feedProfileHash),
      ),
    [rawItems, enrichmentByKey, effectiveProfileHash, feedProfileHash],
  );

  const localQuery = isVenueFeed || remoteSearchQuery ? "" : searchInput.trim();
  const visibleItems = useMemo(() => {
    if (isCommunityFeed) return [];
    const filtered = hydratedItems.filter((item) => {
      if (activeInterest && !matchesInterest(item, activeInterest)) return false;
      if (localQuery && !matchesLocalQuery(item, localQuery)) return false;
      return true;
    });
    if (isVenueFeed && sort !== "relevance") return filtered;

    const sorted = filtered.slice();
    if (sort === "relevance") {
      sorted.sort((a, b) => {
        const ra = a.relevance_score ?? -1;
        const rb = b.relevance_score ?? -1;
        if (rb !== ra) return rb - ra;
        return isVenueFeed ? 0 : b.hot_score - a.hot_score;
      });
    } else if (sort === "newest") {
      sorted.sort((a, b) => {
        const ta = publishedTimestamp(a);
        const tb = publishedTimestamp(b);
        if (tb !== ta) return tb - ta;
        return b.hot_score - a.hot_score;
      });
    } else {
      sorted.sort((a, b) =>
        b.hot_score - a.hot_score || publishedTimestamp(b) - publishedTimestamp(a) || compareTitles(a, b),
      );
    }
    return sorted;
  }, [hydratedItems, activeInterest, isCommunityFeed, isVenueFeed, localQuery, sort]);

  const { communityEntries, communityTagOptions } = useMemo(() => {
    const options = new Map<string, string>();
    const entries = (catalog?.items ?? []).map((item) => {
      const tags = new Map<string, string>();
      for (const tag of item.tags ?? []) {
        const value = normalizePaperDomain(tag) ?? tag.trim().toLowerCase();
        if (!value || tags.has(value)) continue;
        const label = displayTagLabel(tag.trim());
        tags.set(value, label);
        if (!options.has(value)) options.set(value, label);
      }
      const text = [item.title, item.title_zh, item.canonical_key, item.primary_org,
        item.one_line_summary, item.venue, item.arxiv_id, item.doi,
        ...(item.authors ?? []), ...(item.tags ?? []), ...tags.values(), contributorLogin(item)]
        .filter(Boolean).join("\n").toLowerCase();
      return { item, tags, text, topics: [...new Set(tags.values())] };
    });
    return {
      communityEntries: entries,
      communityTagOptions: [...options].map(([value, label]) => ({ value, label }))
        .sort((a, b) => a.label.localeCompare(b.label, "zh-CN")),
    };
  }, [catalog]);
  const selectedCommunityTag = communityTagOptions.some(({ value }) => value === communityTag) ? communityTag : "";
  const visibleCommunity = useMemo(() => {
    if (!isCommunityFeed || !catalog?.reachable) return [];
    const tokens = localQuery.toLowerCase().split(/\s+/).filter(Boolean);
    return communityEntries.filter(({ tags, text }) =>
      (!selectedCommunityTag || tags.has(selectedCommunityTag)) && tokens.every((token) => text.includes(token)));
  }, [isCommunityFeed, catalog, localQuery, communityEntries, selectedCommunityTag]);
  const communityPaperIndex = useMemo(() => isCommunityFeed ? indexPaperInputs(papers) : new Map<string, PaperSummary>(),
    [isCommunityFeed, papers]);

  const rulerPapers = useMemo(() => isCommunityFeed ? visibleCommunity.map(({ item }) => ({
    id: item.slug, title: displayDiscoverTitle(item.title_zh?.trim() || item.title),
  })) : visibleItems.map((item) => ({
    id: item.canonical_key, title: displayDiscoverTitle(item.title_zh?.trim() || item.title),
  })), [isCommunityFeed, visibleCommunity, visibleItems]);
  const paperOrder = useMemo(() => JSON.stringify(rulerPapers.map(({ id }) => id)), [rulerPapers]);
  const itemStatuses = useMemo(() => visibleItems.map((item) => resolveDiscoverLocalStatus(
    item, paperIndices.byId, paperIndices.byCanonicalKey, paperIndices.byArxivId,
    processingByPaper, justCompletedPaperIds, importingKeys, importedKeyToPaperId, deletedPaperIds,
  )), [visibleItems, paperIndices, processingByPaper, justCompletedPaperIds, importingKeys, importedKeyToPaperId, deletedPaperIds]);
  const viewKey = isCommunityFeed
    ? JSON.stringify([channel, communitySourceUrl, localQuery, selectedCommunityTag])
    : JSON.stringify([sliceKey, sort, localQuery, activeInterest, interests]);
  const { navigation, fanFocus } = useOverlapFan({
    canvasRef: scrollRef, listRef, paperOrder, viewKey, scrollToTopRequest,
    // The previous list can stay mounted during its exit animation.
    active: rulerPapers.length > 0,
    paused: interactionPaused || Boolean(selectedPreviewKey), releaseAtEnd: true, fanStep: DISCOVER_FAN_STEP,
    variableCardHeight: true,
  });
  useSearchBarVisibility(scrollRef, searchBarRef, onSearchVisibilityChange);
  const moveToCard = useCallback((index: number) => navigation.current?.moveTo(index), [navigation]);
  useLayoutEffect(() => {
    scrollState.current = "top";
    onScrollStateChange("top");
  }, [viewKey, onScrollStateChange]);

  // Limit automatic enrichment to the first feed page, regardless of pagination or reranking.
  useEffect(() => {
    if (isCommunityFeed || !llmAvailable || loading || hydratedItems.length === 0) return;
    if (inFlightCardKeysRef.current.size > 0) return;

    const hasInterests = interests.length > 0;
    const batchItems: DiscoverPaperItem[] = [];
    for (const item of hydratedItems.slice(0, FEED_PAGE_SIZE)) {
      if (item.item_kind === "paper" && item.arxiv_id && !item.abstract.trim()) continue;
      const attemptKey = `${effectiveProfileHash}::${item.canonical_key}`;
      if (
        settledCardKeysRef.current.has(attemptKey) ||
        inFlightCardKeysRef.current.has(attemptKey)
      ) {
        continue;
      }
      const missingCore = !item.enriched || !item.title_zh || !item.tldr_zh;
      const missingRelevance = hasInterests && item.relevance_score === null;
      if (missingCore || missingRelevance) {
        batchItems.push(item);
        if (batchItems.length >= CARD_BATCH_SIZE) break;
      }
    }
    if (batchItems.length === 0) return;

    const batchKeys = batchItems.map((it) => `${effectiveProfileHash}::${it.canonical_key}`);
    const timer = window.setTimeout(() => {
      if (!mountedRef.current || inFlightCardKeysRef.current.size > 0) return;

      const controller = new AbortController();
      enrichControllerRef.current = controller;
      for (const k of batchKeys) inFlightCardKeysRef.current.add(k);

      void api
        .enrichDiscover(
          {
            mode: "card",
            items: batchItems.map(discoverEnrichmentInput),
          },
          controller.signal,
        )
        .then((res) => {
          if (controller.signal.aborted || !mountedRef.current) return;
          for (const k of batchKeys) settledCardKeysRef.current.add(k);
          onEnrichmentsMergedRef.current(res.items, res.llm_available, res.profile_hash);
        })
        .catch(() => {
          // Only mark settled on non-aborted failures so aborted keys can retry cleanly
          if (!controller.signal.aborted) {
            for (const k of batchKeys) settledCardKeysRef.current.add(k);
          }
        })
        .finally(() => {
          if (enrichControllerRef.current === controller) {
            for (const k of batchKeys) inFlightCardKeysRef.current.delete(k);
            enrichControllerRef.current = null;
          }
          if (!controller.signal.aborted && mountedRef.current) {
            setEnrichTick((t) => t + 1);
          }
        });
    }, 180);

    return () => {
      window.clearTimeout(timer);
    };
  }, [isCommunityFeed, llmAvailable, loading, hydratedItems, interests.length, effectiveProfileHash, enrichTick]);

  const handleSubmitRemoteSearch = useCallback(() => {
    const clean = searchInput.trim();
    if (!clean) {
      setRemoteSearchQuery(null);
      return;
    }
    setRemoteSearchQuery(clean);
  }, [searchInput]);

  const handleSearchKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter" && !e.nativeEvent.isComposing) {
      e.preventDefault();
      handleSubmitRemoteSearch();
    } else if (e.key === "Escape") {
      e.preventDefault();
      handleClearSearch();
    }
  };

  const handleScroll = () => {
    const top = scrollRef.current?.scrollTop ?? 0;
    const next = top >= 36 ? "scrolled" : top > 0 ? "near-top" : "top";
    if (scrollState.current !== next) {
      scrollState.current = next;
      onScrollStateChange(next);
    }
  };

  const headingTitle = channelHeading(channel, venue, venueYear, remoteSearchQuery);
  const freshnessText = formatFreshness(fetchedAt, nowMs);
  const firstTier = availableTiers[0];
  const showTierBar = availableTiers.length >= 2 ||
    (firstTier !== undefined && (tier !== "all" || (tierCounts[firstTier] ?? 0) < allCount));
  const warningSources = useMemo(
    () =>
      Array.from(
        new Set(warnings.map((w) => SOURCE_DISPLAY_NAMES[w.source] ?? w.source)),
      ),
    [warnings],
  );
  const canLoadMore = !isCommunityFeed && hasMore && !loading && !error && !remoteSearchQuery;
  const emptyInterestPage = Boolean(activeInterest) && visibleItems.length === 0 && canLoadMore;
  const loadMoreButton = canLoadMore && (
    <button
      type="button"
      className="pf-btn pf-discover-load-more"
      disabled={loadingMore || refreshing}
      aria-busy={loadingMore}
      onClick={() => void loadMore()}
    >
      {loadingMore
        ? <Loader2 size={14} className="pf-spin" aria-hidden="true" />
        : <ChevronDown size={14} aria-hidden="true" />}
      <span>
        {loadingMore
          ? "正在加载…"
          : `加载更多（已显示 ${COUNT_FORMAT.format(rawItems.length)}${totalCount === undefined ? "" : ` / ${COUNT_FORMAT.format(totalCount)}`} 篇）`}
      </span>
    </button>
  );
  const pageError = loadMoreError && (
    <span className="pf-discover-page-error" role="status">加载失败，请重试。</span>
  );
  const communityReady = Boolean(catalog?.configured && catalog.reachable);
  const searchScope = channel === "community" ? "社区精读" : "榜单";

  async function addInterest(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const word = interestInput.trim();
    if (!word || savingInterests) return;
    if (await onAddInterest(word)) {
      setInterestInput("");
      setAddingInterest(false);
    }
  }

  return (
    <div id="home-discover-panel" role="tabpanel" aria-labelledby="home-tab-discover"
      className="pf-discover-canvas" data-community={isCommunityFeed || undefined} ref={scrollRef} onScroll={handleScroll}
      style={{ "--pf-fan-dock": `${STICKY_TOP}px` } as CSSProperties}>
      <div className="pf-discover-shell">
        <header className="pf-discover-header">
          <div className="pf-discover-search" ref={searchBarRef}>
            <Search size={17} className="pf-discover-search-icon" aria-hidden="true" />
            <input
              ref={searchInputRef}
              type="text"
              className="pf-discover-search-input"
              maxLength={300}
              placeholder={isVenueFeed
                ? "搜索当前会议，或回车全网检索…"
                : `筛选${channel === "community" ? "社区精读" : "当前榜单"}，或回车全网检索 arXiv / OpenAlex…`}
              aria-label={isVenueFeed ? "搜索当前会议或全网检索论文" : `筛选${searchScope}或全网检索论文`}
              value={searchInput}
              onChange={(e) => {
                const val = e.target.value;
                setSearchInput(val);
                if (!val.trim()) {
                  setRemoteSearchQuery(null);
                  setDebouncedVenueQuery("");
                }
              }}
              onKeyDown={handleSearchKeyDown}
            />
            {searchInput.trim() ? (
              <div className="pf-discover-search-actions">
                <button
                  type="button"
                  className="pf-icon-btn pf-discover-search-clear"
                  title={`清空并返回${searchScope}`}
                  aria-label="清空检索"
                  onClick={handleClearSearch}
                >
                  <X size={13} />
                </button>
                <button
                  type="button"
                  className={`pf-discover-search-submit${remoteSearchQuery === searchInput.trim() ? " is-active" : ""}`}
                  onClick={handleSubmitRemoteSearch}
                >
                  <span>全网检索</span>
                  <ArrowUpRight size={12} aria-hidden="true" />
                </button>
              </div>
            ) : <kbd className="pf-command-hint">回车全网搜</kbd>}
          </div>

          <div className="pf-discover-toolbar">
            <nav className="pf-discover-channel-list" aria-label="发现频道">
              {DISCOVER_CHANNELS.map(({ value, label }) => (
                <button key={value} type="button" className="pf-discover-channel-btn"
                  aria-current={channel === value && !remoteSearchQuery ? "page" : undefined}
                  onClick={(event) => {
                    blurPointerClick(event);
                    if (channel !== value || remoteSearchQuery) handleClearSearch();
                    onChannelChange(value);
                  }}>
                  {label}
                  {channel === value && !remoteSearchQuery && <m.span className="pf-discover-channel-active" aria-hidden="true"
                    layoutId={reduced ? undefined : "discover-active-channel"} transition={MOTION.spatialSpring} />}
                </button>
              ))}
            </nav>

            {isCommunityFeed ? <div className="pf-discover-toolbar-controls">
              {communityReady && <GlassSelect label="社区主题" value={selectedCommunityTag} onChange={setCommunityTag}
                appearance="paper" className="pf-library-ghost pf-discover-community-tag"
                options={[{ value: "", label: "全部主题" }, ...communityTagOptions]} />}
              <div className="pf-discover-status-group">
                {communityReady && <span className="pf-discover-freshness" role="status">
                  共 {COUNT_FORMAT.format(visibleCommunity.length)} 篇
                </span>}
                <button type="button" className="pf-icon-btn pf-discover-refresh-btn" title="刷新社区精读"
                  aria-label="刷新社区精读" disabled={catalogLoading || !catalog?.configured}
                  onClick={() => void loadCommunityCatalog(true)}>
                  <RefreshGlyph loading={catalogLoading} size={14} />
                </button>
              </div>
            </div> : <div className="pf-discover-toolbar-controls">
              <GlassSelect label="榜单排序" options={SORT_OPTIONS} value={sort} onChange={setSort}
                appearance="paper" className="pf-library-ghost" />
              {!remoteSearchQuery && !isVenueFeed && (
                <GlassSelect label="时间窗" options={WINDOW_OPTIONS} value={windowRange} onChange={onWindowChange}
                  appearance="paper" className="pf-library-ghost" />
              )}
              {isVenueFeed && <>
                <GlassSelect label="会议选择" value={venue}
                  options={venues.map(({ venue }) => ({ value: venue, label: venue }))}
                  onChange={onVenueChange} appearance="paper" className="pf-library-ghost" />
                <GlassSelect label="顶会年份" value={String(venueYear)}
                  options={venueYears.map((year) => ({ value: String(year), label: String(year) }))}
                  onChange={(next) => onVenueYearChange(Number(next))}
                  appearance="paper" className="pf-library-ghost" />
                {showTierBar && <GlassSelect label="收录级别" value={tier}
                  options={(["all", ...availableTiers] as const).map((value) => ({
                    value, label: TIER_LABELS[value], count: value === "all" ? allCount : (tierCounts[value] ?? 0),
                  }))}
                  onChange={onTierChange} appearance="paper" className="pf-library-ghost" />}
              </>}
              {!remoteSearchQuery && channel === "hn" && (
                <GlassSelect label="社区与媒体来源" options={COMMUNITY_SOURCES} value={subsource}
                  onChange={onCommunitySubsourceChange} appearance="paper" className="pf-library-ghost" />
              )}

              <div className="pf-discover-status-group">
                {(refreshing || loading) && rawItems.length > 0 ? (
                  <span className="pf-discover-freshness" role="status">正在更新…</span>
                ) : freshnessText ? (
                  <span className="pf-discover-freshness">{freshnessText}</span>
                ) : null}
                <button
                  type="button"
                  className="pf-icon-btn pf-discover-refresh-btn"
                  title={remoteSearchQuery ? "重新检索" : "刷新当前榜单"}
                  aria-label={remoteSearchQuery ? "重新检索" : "刷新当前榜单"}
                  disabled={loading || refreshing}
                  onClick={() => loadFeed({ forceRefresh: !remoteSearchQuery, silent: rawItems.length > 0 })}
                >
                  <RefreshGlyph loading={refreshing || (loading && rawItems.length > 0)} size={14} />
                </button>
              </div>
            </div>}
          </div>

          {!isCommunityFeed && <div className="pf-discover-interests">
            <span className="pf-discover-nav-label">关注</span>
            <div className="pf-discover-interest-wrap" role="group" aria-label="关注方向筛选">
              {interestOptions.map(({ key, word, saved }) => {
                const active = activeInterest?.trim().toLowerCase() === key;
                return (
                  <span key={key} className={`pf-discover-interest-chip${active ? " active" : ""}${saved ? " is-custom" : ""}`}>
                    <button type="button" className="pf-discover-interest-btn" aria-pressed={active}
                      title={saved ? "已加入关注画像" : undefined}
                      onClick={(event) => {
                        blurPointerClick(event);
                        onActiveInterestChange(active ? null : word);
                      }}>
                      {saved && <span className="pf-discover-interest-dot" aria-hidden="true" />}
                      <span className="pf-discover-interest-text">{word}</span>
                    </button>
                    {saved && <button type="button" className="pf-discover-interest-remove" disabled={savingInterests}
                      aria-label={`移除关注词 ${saved}`} onClick={() => void onRemoveInterest(saved)}>
                      <X size={11} />
                    </button>}
                  </span>
                );
              })}
              {activeInterest && <button type="button" className="pf-micro-action" onClick={() => onActiveInterestChange(null)}>
                清除筛选
              </button>}
              {isVenueFeed && !loading && totalCount !== undefined &&
                (venueQuery || (!showTierBar && totalCount > 0)) && (
                  <span className="pf-discover-venue-count" role="status">
                    共 {COUNT_FORMAT.format(totalCount)} 篇{venueQuery ? "匹配" : ""}
                  </span>
                )}
              {addingInterest ? (
                <form className="pf-discover-add-interest-form" onSubmit={(event) => void addInterest(event)}>
                  <input className="pf-input pf-discover-add-interest-input" aria-label="输入关注方向词"
                    maxLength={40} placeholder="如 KV Cache" value={interestInput} disabled={savingInterests} autoFocus
                    onChange={(event) => setInterestInput(event.target.value)}
                    onKeyDown={(event) => {
                      if (event.key !== "Escape" || event.nativeEvent.isComposing) return;
                      event.preventDefault();
                      setAddingInterest(false);
                      setInterestInput("");
                    }} />
                  <button type="submit" className="pf-btn pf-btn-primary pf-btn-xs"
                    disabled={!interestInput.trim() || savingInterests}>添加</button>
                </form>
              ) : interests.length < 24 && (
                <button type="button" className="pf-discover-add-interest-trigger" aria-label="添加关注词"
                  onClick={() => setAddingInterest(true)}>
                  <Plus size={12} aria-hidden="true" />添加
                </button>
              )}
            </div>
          </div>}

          {!isCommunityFeed && ((activeInterest && !emptyInterestPage) || remoteSearchQuery) && (
            <div className="pf-discover-filter-bar">
              {remoteSearchQuery && (
                <span className="pf-discover-filter-note">
                  {loading ? "正在全网检索 arXiv 与 OpenAlex…" : `全网检索结果 · ${visibleItems.length} 篇`}
                </span>
              )}
              {activeInterest && !loading && (
                <span className="pf-discover-filter-note">
                  方向筛选：{activeInterest}（{visibleItems.length} / {hydratedItems.length} 篇）
                </span>
              )}
              {remoteSearchQuery && (
                <div className="pf-discover-filter-actions">
                  <button
                    type="button"
                    className="pf-micro-action"
                    onClick={handleClearSearch}
                  >
                    返回{searchScope}
                  </button>
                </div>
              )}
            </div>
          )}

          {!isCommunityFeed && warningSources.length > 0 && (
            <div className="pf-discover-warning" role="status">
              <Info size={13} aria-hidden="true" />
              <span>部分源暂不可达（{warningSources.join("、")}），已展示其余榜单</span>
            </div>
          )}
          {isCommunityFeed && communityImportError?.sourceUrl === communitySourceUrl && (
            <div className="pf-discover-warning pf-discover-community-error" role="alert">
              <AlertCircle size={14} aria-hidden="true" />
              <span>社区精读导入失败 · {communityImportError.message}</span>
            </div>
          )}
        </header>

        {/* Main Archival Index */}
        <div className="pf-discover-results">
        <AnimatePresence initial={false}>
        {(isCommunityFeed ? !catalog : loading && rawItems.length === 0) ? (
          <DiscoverResults key="skeleton">
          <div className="pf-discover-skeleton-list" role="status" aria-busy="true"
            aria-label={isCommunityFeed ? "正在读取社区书库" : "正在加载论文榜单"}>
            {[0, 1, 2, 3, 4].map((idx) => (
              <div key={idx} className="pf-discover-skeleton-row">
                <div className="pf-discover-skel-meta" />
                <div className="pf-discover-skel-title" />
                <div className="pf-discover-skel-sub" />
                <div className="pf-discover-skel-line" />
              </div>
            ))}
          </div>
          </DiscoverResults>
        ) : <DiscoverResults key="results">
        {isCommunityFeed ? (
          !communityReady ? <div className="pf-discover-empty">
            {catalog?.configured ? <AlertCircle size={20} strokeWidth={1.6} aria-hidden="true" />
              : <Library size={20} strokeWidth={1.6} aria-hidden="true" />}
            <div className="pf-discover-empty-title" role="status">
              {catalog?.configured ? "暂时无法连接社区书库" : "尚未连接社区精读库"}
            </div>
            {catalog?.configured && catalog.error && (
              <p className="pf-discover-empty-desc" role="alert">{catalog.error}</p>
            )}
            <div className="pf-discover-empty-actions">
              {catalog?.configured ? <>
                <button type="button" className="pf-btn pf-btn-soft pf-btn-xs" disabled={catalogLoading}
                  onClick={() => void loadCommunityCatalog(true)}>{catalogLoading ? "正在重试…" : "重试"}</button>
                <button type="button" className="pf-btn pf-btn-ghost pf-btn-xs"
                  onClick={onOpenCommunitySettings}>前往设置</button>
              </> : <button type="button" className="pf-btn pf-btn-soft pf-btn-xs" onClick={onOpenCommunitySettings}>前往设置</button>}
            </div>
          </div> : visibleCommunity.length === 0 ? <div className="pf-discover-empty">
            <Compass size={20} strokeWidth={1.5} aria-hidden="true" />
            <div className="pf-discover-empty-title" role="status">
              {localQuery || selectedCommunityTag ? "没有匹配的社区精读" : "社区书库暂无论文"}
            </div>
          </div> : <ol className="pf-discover-list" ref={listRef} role="list" aria-label={headingTitle}>
            {visibleCommunity.map(({ item, topics }, index) => {
              const importedId = importedCommunityIds[item.slug];
              return <CommunityDiscoverRow key={item.slug} item={item} index={index} title={rulerPapers[index]!.title}
                topics={topics} sourceUrl={communitySourceUrl} pending={communityImports.has(item.slug)} onMove={moveToCard}
                existing={paperIndices.byCanonicalKey.get(item.canonical_key) ?? findCommunityPaper(item, communityPaperIndex) ?? null}
                importedId={importedId && !deletedPaperIds.has(importedId) ? importedId : undefined}
                onImport={importCommunity} onOpenPaper={onOpenPaper} />;
            })}
          </ol>
        ) : error && rawItems.length === 0 ? (
          <div className="pf-discover-empty">
            <AlertCircle size={20} strokeWidth={1.6} aria-hidden="true" />
            <div className="pf-discover-empty-title">暂时无法加载该榜单</div>
            <p className="pf-discover-empty-desc">{error}</p>
            <button
              type="button"
              className="pf-btn pf-btn-soft pf-btn-xs"
              onClick={() => loadFeed({ forceRefresh: false })}
            >
              重新加载
            </button>
          </div>
        ) : emptyInterestPage ? (
          <div className="pf-discover-empty">
            <div className="pf-discover-empty-title" role="status">
              当前已加载的 {COUNT_FORMAT.format(rawItems.length)} 篇中暂无匹配该方向的论文
            </div>
            <div className="pf-discover-empty-actions is-paginated">
              {loadMoreButton}
              <button type="button" className="pf-btn pf-btn-soft" onClick={() => onActiveInterestChange(null)}>
                查看全部方向
              </button>
            </div>
            {pageError}
          </div>
        ) : visibleItems.length === 0 ? (
          <div className="pf-discover-empty">
            <Compass size={20} strokeWidth={1.5} aria-hidden="true" />
            <div className="pf-discover-empty-title">
              {remoteSearchQuery
                ? `未找到与 “${remoteSearchQuery}” 相关的论文`
                : activeInterest || venueQuery || (!isVenueFeed && searchInput.trim())
                  ? "当前筛选条件下没有匹配条目"
                  : "当前频道暂无内容"}
            </div>
            <p className="pf-discover-empty-desc">
              {venueQuery
                ? "可清空会议搜索，或尝试全网检索 arXiv 与 OpenAlex。"
                : !remoteSearchQuery && searchInput.trim()
                  ? "当前仅在本榜单内筛选，可尝试直接全网检索 arXiv 与 OpenAlex。"
                  : "可以切换时间窗、清除方向筛选，或刷新榜单重试。"}
            </p>
            <div className="pf-discover-empty-actions">
              {!remoteSearchQuery && searchInput.trim() && (
                <button
                  type="button"
                  className="pf-btn pf-btn-primary pf-btn-xs"
                  onClick={handleSubmitRemoteSearch}
                >
                  <Search size={12} />
                  全网检索 “{searchInput.trim()}”
                </button>
              )}
              {activeInterest && (
                <button
                  type="button"
                  className="pf-btn pf-btn-soft pf-btn-xs"
                  onClick={() => onActiveInterestChange(null)}
                >
                  查看全部方向
                </button>
              )}
              {remoteSearchQuery && (
                <button
                  type="button"
                  className="pf-btn pf-btn-soft pf-btn-xs"
                  onClick={handleClearSearch}
                >
                  返回{channel === "community" ? "社区精读" : "频道榜单"}
                </button>
              )}
            </div>
          </div>
        ) : (
          <ol className="pf-discover-list" ref={listRef} role="list" aria-label={headingTitle}>
            {visibleItems.map((item, index) => (
              <DiscoverRow key={item.canonical_key} item={item} index={index} title={rulerPapers[index]!.title}
                isSelected={selectedPreviewKey === item.canonical_key} reduced={reduced}
                status={itemStatuses[index]!} profileHash={effectiveProfileHash} onMove={moveToCard}
                onSelectPreview={onSelectPreview} onImportItem={onImportItem} onOpenPaper={onOpenPaper} />
            ))}
          </ol>
        )}
        </DiscoverResults>}
        </AnimatePresence>
        </div>

        <div className="pf-discover-pagination">
          {canLoadMore && !emptyInterestPage && <>{loadMoreButton}{pageError}</>}
        </div>
      </div>
      <FanRuler papers={rulerPapers} focus={fanFocus} onMove={moveToCard} />
    </div>
  );
}
