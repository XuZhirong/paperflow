import { CommunityHitPrompt } from "./CommunityHitPrompt";
import type { CommunityImported } from "../lib/community";
import type { CommunityCheckItem } from "../types/community";
import {
  ArrowUpRight,
  BookOpen,
  Check,
  Loader2,
  Plus,
  Sparkles,
  X,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import {
  api,
  discoverEnrichmentInput,
  formatCompactCount,
  formatDiscoverDate,
  isSafeHttpUrl,
  type DiscoverResolvedStatus,
} from "../lib/api";
import { displayDiscoverTitle, displayTagLabel } from "../lib/labels";
import type { DiscoverEnrichmentData, DiscoverPaperItem } from "../types/api";
import { DiscoverOrgMark } from "./DiscoverCanvas";

interface DiscoverPreviewDrawerProps {
  collapsed: boolean;
  item: DiscoverPaperItem | null;
  status: DiscoverResolvedStatus;
  llmAvailable: boolean;
  onClose: () => void;
  communityHit?: CommunityCheckItem;
  onCommunityImported?: CommunityImported;
  onParseItem?: (item: DiscoverPaperItem) => void;
  onImportItem: (item: DiscoverPaperItem) => void;
  onOpenPaper: (paperId: string) => void;
  onEnrichmentMerged: (
    items: Record<string, DiscoverEnrichmentData>,
    llmAvailable: boolean,
    profileHash: string,
  ) => void;
}

export function DiscoverPreviewDrawer({
  collapsed,
  item,
  status,
  llmAvailable,
  onClose,
  onImportItem,
  communityHit, onCommunityImported, onParseItem,
  onOpenPaper,
  onEnrichmentMerged,
}: DiscoverPreviewDrawerProps) {
  const [translatingKey, setTranslatingKey] = useState<string | null>(null);
  const [retryTick, setRetryTick] = useState(0);
  const settledDetailRef = useRef<Set<string>>(new Set());
  const prevLlmAvailableRef = useRef(llmAvailable);
  const onEnrichmentMergedRef = useRef(onEnrichmentMerged);
  onEnrichmentMergedRef.current = onEnrichmentMerged;

  useEffect(() => {
    if (!prevLlmAvailableRef.current && llmAvailable) {
      settledDetailRef.current.clear();
      setRetryTick((t) => t + 1);
    }
    prevLlmAvailableRef.current = llmAvailable;
  }, [llmAvailable]);

  const itemKey = item?.canonical_key ?? null;
  const hasAbstractZh = Boolean(item?.abstract_zh?.trim());
  const hasAbstractEn = Boolean(item?.abstract?.trim());

  // On-demand single-item full bilingual abstract translation (`mode: "detail"`)
  // StrictMode & abort-safe: only mark settled after non-aborted completion, always clear shimmer on cleanup.
  useEffect(() => {
    if (collapsed || !item || !itemKey || hasAbstractZh || !hasAbstractEn || !llmAvailable) {
      setTranslatingKey(null);
      return;
    }
    if (settledDetailRef.current.has(itemKey)) {
      setTranslatingKey(null);
      return;
    }

    const controller = new AbortController();
    setTranslatingKey(itemKey);

    void api
      .enrichDiscover(
        {
          mode: "detail",
          items: [discoverEnrichmentInput(item)],
        },
        controller.signal,
      )
      .then((res) => {
        if (controller.signal.aborted) return;
        settledDetailRef.current.add(itemKey);
        onEnrichmentMergedRef.current(res.items, res.llm_available, res.profile_hash);
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          settledDetailRef.current.add(itemKey);
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setTranslatingKey((curr) => (curr === itemKey ? null : curr));
        }
      });

    return () => {
      controller.abort();
      setTranslatingKey((curr) => (curr === itemKey ? null : curr));
    };
    // Depend only on identity/availability so parent re-renders don't cancel in-flight translation
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [collapsed, itemKey, hasAbstractZh, hasAbstractEn, llmAvailable, retryTick]);

  const isTranslatingAbstract = Boolean(itemKey && translatingKey === itemKey && !hasAbstractZh);
  const isArticle = item?.item_kind === "article";
  const previewLabel = isArticle ? "资讯预览" : "论文预览";
  const dateLabel = item ? formatDiscoverDate(item.published_at, item.year) : "";
  const safePaperUrl = isSafeHttpUrl(item?.paper_url) ? item.paper_url : null;
  const safePdfUrl = isSafeHttpUrl(item?.pdf_url) ? item.pdf_url : null;
  const hasGithubBadge = item?.sources.some((src) => src.source === "github" && isSafeHttpUrl(src.url));
  const safeGithubUrl = !hasGithubBadge && isSafeHttpUrl(item?.github_url) ? item.github_url : null;
  const ghStars = formatCompactCount(item?.github_stars);

  return (
    <aside
      className={`pf-right-rail pf-discover-drawer${collapsed ? " collapsed" : ""}`}
      aria-label={previewLabel}
      inert={collapsed}
    >
      <div className="pf-right-header pf-discover-drawer-header">
        <div className="pf-discover-drawer-header-meta">
          <span className="pf-discover-drawer-kicker">{previewLabel}</span>
          {item?.arxiv_id && (
            <span className="pf-discover-drawer-arxiv">arXiv:{item.arxiv_id}</span>
          )}
        </div>
        <button
          type="button"
          className="pf-icon-btn"
          title="关闭预览 (Esc)"
          aria-label={`关闭${previewLabel}`}
          onClick={onClose}
        >
          <X size={15} />
        </button>
      </div>

      {item && (
        <>
          <div className="pf-right-scroll pf-discover-drawer-body">
            <div className="pf-discover-drawer-meta">
              {(item.primary_org || item.org_icon_url) && (
                <span className="pf-discover-org">
                  <DiscoverOrgMark org={item.primary_org} iconUrl={item.org_icon_url} size="md" />
                  {item.primary_org && (
                    <span className="pf-discover-org-name">{item.primary_org}</span>
                  )}
                </span>
              )}
              {dateLabel && (
                <>
                  {(item.primary_org || item.org_icon_url) && (
                    <span className="pf-discover-sep" aria-hidden="true">·</span>
                  )}
                  <span className="pf-discover-date">{dateLabel}</span>
                </>
              )}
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
            </div>

            <div className="pf-discover-drawer-titles">
              {item.title_zh ? (
                <>
                  <h2 className="pf-discover-drawer-title-zh">{displayDiscoverTitle(item.title_zh)}</h2>
                  <div className="pf-discover-drawer-title-en" lang="en">
                    {displayDiscoverTitle(item.title)}
                  </div>
                </>
              ) : (
                <h2 className="pf-discover-drawer-title-en-primary" lang="en">
                  {displayDiscoverTitle(item.title)}
                </h2>
              )}
            </div>

            {item.authors.length > 0 && (
              <div className="pf-discover-drawer-authors" lang="en">
                {item.authors.join(", ")}
              </div>
            )}

            {item.relevance_score !== null &&
              item.relevance_score >= 60 &&
              item.relevance_reason && (
                <div className="pf-discover-drawer-callout is-relevance">
                  <div className="pf-discover-drawer-callout-head">
                    <Sparkles size={12} aria-hidden="true" />
                    <span>贴合度 {Math.round(item.relevance_score)}%</span>
                  </div>
                  <p>{item.relevance_reason}</p>
                </div>
              )}

            {item.tldr_zh && (
              <div className="pf-discover-drawer-callout">
                <div className="pf-discover-drawer-callout-head">
                  <span>一句话要点</span>
                </div>
                <p>{item.tldr_zh}</p>
              </div>
            )}

            {/* Verified External & Consensus Links */}
            {(safePaperUrl || safePdfUrl || safeGithubUrl || item.sources.length > 0) && (
              <section className="pf-discover-drawer-section">
                <h3 className="pf-editorial-heading">来源与链接</h3>
                <div className="pf-discover-drawer-links">
                  {safePaperUrl && (
                    <a
                      className="pf-discover-ext-link"
                      href={safePaperUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                    >
                      <span>{isArticle ? "原文页面" : item.arxiv_id ? "arXiv 主页" : "论文主页"}</span>
                      <ArrowUpRight size={12} aria-hidden="true" />
                    </a>
                  )}
                  {safePdfUrl && (
                    <a
                      className="pf-discover-ext-link"
                      href={safePdfUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                    >
                      <span>PDF 原文</span>
                      <ArrowUpRight size={12} aria-hidden="true" />
                    </a>
                  )}
                  {safeGithubUrl && (
                    <a
                      className="pf-discover-ext-link"
                      href={safeGithubUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                    >
                      <span>{ghStars ? `GitHub ★ ${ghStars}` : "GitHub 代码"}</span>
                      <ArrowUpRight size={12} aria-hidden="true" />
                    </a>
                  )}
                  {item.sources.map((src, idx) => {
                    const safeSrcUrl = isSafeHttpUrl(src.url) && !(isArticle && src.url === safePaperUrl)
                      ? src.url
                      : null;
                    return safeSrcUrl ? (
                      <a
                        key={`${src.source}-${src.label}-${idx}`}
                        className="pf-discover-ext-link"
                        href={safeSrcUrl}
                        target="_blank"
                        rel="noopener noreferrer"
                      >
                        <span>{src.label}</span>
                        <ArrowUpRight size={12} aria-hidden="true" />
                      </a>
                    ) : (
                      <span
                        key={`${src.source}-${src.label}-${idx}`}
                        className="pf-discover-signal-pill"
                      >
                        {src.label}
                      </span>
                    );
                  })}
                </div>
              </section>
            )}

            {/* Full Bilingual Abstract */}
            {(hasAbstractEn || hasAbstractZh) && (
              <section className="pf-discover-drawer-section">
                <h3 className="pf-editorial-heading">{isArticle ? "内容摘录" : "摘要"}</h3>

                {isTranslatingAbstract && (
                  <div className="pf-discover-abstract-loading" aria-busy="true">
                    <div className="pf-discover-abstract-loading-label">
                      <span className="pf-filament" aria-hidden="true" />
                      <span>正在翻译中文摘要…</span>
                    </div>
                    <div className="pf-discover-skel-line" />
                    <div className="pf-discover-skel-line is-mid" />
                    <div className="pf-discover-skel-line is-short" />
                  </div>
                )}

                {hasAbstractZh && (
                  <p className="pf-discover-abstract-zh">{item.abstract_zh}</p>
                )}

                {hasAbstractEn && (
                  <div className={`pf-discover-abstract-en${hasAbstractZh ? " has-zh" : ""}`} lang="en">
                    {hasAbstractZh && (
                      <div className="pf-discover-abstract-sublabel">
                        {isArticle ? "ORIGINAL EXCERPT" : "ORIGINAL ABSTRACT"}
                      </div>
                    )}
                    <p>{item.abstract}</p>
                  </div>
                )}
              </section>
            )}

            {item.topics.length > 0 && (
              <section className="pf-discover-drawer-section">
                <h3 className="pf-editorial-heading">主题标签</h3>
                <div className="pf-discover-drawer-topics">
                  {item.topics.map((topic) => (
                    <span key={topic} className="pf-discover-topic-pill">
                      {displayTagLabel(topic)}
                    </span>
                  ))}
                </div>
              </section>
            )}
          </div>

          {(!isArticle || safePaperUrl) && <footer className="pf-discover-drawer-footer">
            {isArticle && safePaperUrl ? (
                <a
                  className="pf-btn pf-discover-cta is-external"
                  href={safePaperUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                >
                  <span>阅读原文</span>
                  <ArrowUpRight size={14} aria-hidden="true" />
                </a>
            ) : status.state === "importing" ? (
              <button type="button" className="pf-btn pf-btn-primary pf-discover-cta" disabled>
                <Loader2 size={14} className="pf-spin" aria-hidden="true" />
                <span>正在加入精读队列…</span>
              </button>
            ) : status.state === "queued" || status.state === "processing" ? (
              <button
                type="button"
                className="pf-btn pf-btn-soft pf-discover-cta"
                onClick={() => {
                  if (status.paperId) onOpenPaper(status.paperId);
                }}
              >
                <span className="pf-pulse-dot" aria-hidden="true" />
                <span>
                  {status.progress !== null
                    ? `查看进度 ${status.progress}%`
                    : "已加入队列 · 查看进度"}
                </span>
              </button>
            ) : status.state === "ready" ? (
              <button
                type="button"
                className="pf-btn pf-discover-cta is-ready"
                onClick={() => {
                  if (status.paperId) onOpenPaper(status.paperId);
                }}
              >
                {status.justCompleted ? (
                  <Check size={14} strokeWidth={2.2} aria-hidden="true" />
                ) : (
                  <BookOpen size={14} aria-hidden="true" />
                )}
                <span>打开精读</span>
              </button>
            ) : status.state === "failed" ? (
              <button
                type="button"
                className="pf-btn pf-discover-cta is-warn"
                onClick={() => {
                  if (status.paperId) onOpenPaper(status.paperId);
                }}
              >
                <span>打开查看处理状态</span>
              </button>
            ) : communityHit && onCommunityImported && onParseItem ? (
              <CommunityHitPrompt hit={communityHit} onImported={onCommunityImported} onParse={() => onParseItem(item)} />
            ) : (
              <button
                type="button"
                className="pf-btn pf-btn-primary pf-discover-cta"
                onClick={() => onImportItem(item)}
              >
                <Plus size={15} aria-hidden="true" />
                <span>导入 PaperFlow 精读</span>
              </button>
            )}
          </footer>}
        </>
      )}
    </aside>
  );
}
