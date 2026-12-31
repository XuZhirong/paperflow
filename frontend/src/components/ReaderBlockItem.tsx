import { isPublicMode } from "../lib/runtime";
import { AnimatePresence } from "motion/react";
import {
  BookOpenText,
  ImageOff,
  MessageSquarePlus,
  Pin,
  RefreshCw,
} from "lucide-react";
import { memo, useEffect, useMemo, useRef, useState } from "react";
import { detectPinnableVisual, distinctHeadingTranslation, getBlockZhHtml } from "../lib/domUtils";
import { FOCUS_CATEGORY_LABELS } from "../lib/labels";
import { renderPaperLead, sanitizePaperHtml } from "../lib/markdown";
import type { FocusBlockItem, LayoutCalloutItem, PaperBlock } from "../types/api";
import type { InlineExplainEntry } from "../types/ui";
import { InlineExplainCard } from "./InlineExplainCard";

interface ReaderBlockItemProps {
  block: PaperBlock;
  tocSectionId?: string;
  formatZhHtml: (html: string) => string;
  annotationCount: number;
  retranslating: boolean;
  flashed: boolean;
  isPinned: boolean;
  focusActive: boolean;
  focusItem: FocusBlockItem | null;
  focusCurrent: boolean;
  focusCounter: string;
  inlineEntry: InlineExplainEntry | null;
  editorialRole?: string | null;
  callout?: LayoutCalloutItem | null;
  isCompact?: boolean;
  inExhibit?: boolean;
  inGridGroup?: boolean;
  stepNumber?: number;
  marginNote?: string | null;
  isFirstH1?: boolean;
  isAppendixDivider?: boolean;
  onRetranslateBlock: (blockId: string, hint?: string) => void;
  onPinBlock: (block: PaperBlock) => void;
  onAskBlock: (block: PaperBlock) => void;
  onOpenInlineSuggest: (block: PaperBlock) => void;
  onInlineAsk: (blockId: string, question: string) => void;
  onInlineRetry: (blockId: string) => void;
  onInlineSaveNote: (block: PaperBlock) => void;
  onInlineToggleCollapse: (blockId: string) => void;
  onInlineClose: (blockId: string) => void;
}

const EXISTING_LIST_MARKER_RE =
  /^(\d+[.)]|[•·\-–—*]|\([a-z0-9]+\)|[a-z]\)|[ivx]+\.)\s/i;

const MIN_ROSTER_NAMES = 6;
const ROSTER_NAME_WORD = /^(?=[\p{L}\p{M}'’\p{Pd}]*\p{Ll})(?:\p{Ll}['’])?\p{Lu}[\p{L}\p{M}]*(?:['’\p{Pd}]\p{L}[\p{L}\p{M}]*)*$/u;
const ROSTER_INITIAL = /^(?:\p{Lu}|(?:\p{Lu}\.)+)$/u;
const ROSTER_NAME_PARTICLE = /^(?!of$|and$|for$|the$)\p{Ll}{1,3}$/u;

function isRosterName(name: string): boolean {
  const words = name.split(" ");
  return words.length <= 5 && words.some((word) => ROSTER_NAME_WORD.test(word)) &&
    words.every((word, index) => ROSTER_NAME_WORD.test(word) || ROSTER_INITIAL.test(word) ||
      (index > 0 && index < words.length - 1 && ROSTER_NAME_PARTICLE.test(word)));
}

function flowLegacyRoster(html: string): string {
  const template = document.createElement("template");
  template.innerHTML = html;
  const { content } = template;
  if (content.querySelector(".pf-author-roster, .pf-math, .katex, math, code, pre, img, svg, table")) return html;
  const breaks = [...content.querySelectorAll("br.ltx_break")];
  const parent = breaks[0]?.parentNode;
  if (!parent || breaks.length < MIN_ROSTER_NAMES - 1 || !breaks.every((br) => br.parentNode === parent)) return html;
  const children = [...parent.childNodes];
  if (children.some((node) => node instanceof Element && !node.matches("br.ltx_break, a, span, b, strong, em, i, sup"))) return html;

  const roster = document.createElement("span");
  roster.className = "pf-author-roster";
  let name = document.createElement("span");
  name.className = "pf-roster-name";
  for (const node of children) {
    if (!(node instanceof HTMLBRElement && node.classList.contains("ltx_break"))) {
      name.append(node);
      continue;
    }
    node.remove();
    if (name.textContent?.trim()) {
      roster.append(name);
      name = name.cloneNode(false) as HTMLSpanElement;
    }
  }
  if (name.textContent?.trim()) roster.append(name);
  const entries = [...roster.children];
  const names = entries.map((entry) => (entry.textContent ?? "").normalize("NFC").trim().replace(/\s+/g, " "));
  const lead = entries[0];
  const boldLead = lead?.querySelector("b, strong, .ltx_font_bold") ||
    [...(lead?.querySelectorAll<HTMLElement>("[style]") ?? [])].some((el) =>
      /^(?:bold|bolder|[6-9]\d{2}|1000)$/.test(el.style.fontWeight));
  if (new Set(names.map((value) => value.toLowerCase())).size < MIN_ROSTER_NAMES ||
      boldLead || !names.every(isRosterName)) return html;

  for (const entry of entries.slice(1)) {
    const separator = document.createElement("span");
    separator.className = "pf-roster-sep";
    separator.setAttribute("aria-hidden", "true");
    separator.textContent = "·";
    entry.before(separator);
  }
  parent.appendChild(roster);
  return template.innerHTML;
}

function normalizedCopyText(html: string): string {
  const template = document.createElement("template");
  template.innerHTML = html;
  if (template.content.querySelector("img, svg, math, .katex, table, pre")) return "";
  for (const br of template.content.querySelectorAll("br")) br.replaceWith("\n");
  for (const paragraph of template.content.querySelectorAll("p, li, div")) paragraph.before("\n");
  return (template.content.textContent ?? "").normalize("NFC").replace(/[\s、,，·;；]+/g, " ").trim();
}

export const ReaderBlockItem = memo(function ReaderBlockItem({
  block,
  tocSectionId,
  formatZhHtml,
  annotationCount,
  retranslating,
  flashed,
  isPinned,
  focusActive,
  focusItem,
  focusCurrent,
  focusCounter,
  inlineEntry,
  editorialRole = null,
  callout = null,
  isCompact = false,
  inExhibit = false,
  inGridGroup = false,
  stepNumber,
  marginNote = null,
  isFirstH1 = false,
  isAppendixDivider = false,
  onRetranslateBlock,
  onPinBlock,
  onAskBlock,
  onOpenInlineSuggest,
  onInlineAsk,
  onInlineRetry,
  onInlineSaveNote,
  onInlineToggleCollapse,
  onInlineClose,
}: ReaderBlockItemProps) {
  const leadKind = block.kind === "caption" ? "caption" :
    block.kind === "heading" && block.section_level <= 1 && editorialRole !== "runin_heading" ? "section" : null;
  const isRoster = block.dom_attrs?.["data-pf-roster"] === "true";
  const flowRoster = isRoster || (isCompact && block.kind === "paragraph");
  const safeEnHtml = useMemo(() => {
    const html = sanitizePaperHtml(block.en_html);
    if (leadKind && html) return renderPaperLead(html, leadKind);
    return flowRoster && html.includes("ltx_break") ? flowLegacyRoster(html) : html;
  }, [block.en_html, leadKind, flowRoster]);
  const rawZhHtml = getBlockZhHtml(block);
  const isHeading = block.kind === "heading" || block.kind === "title";
  const safeZhHtml = useMemo(
    () => {
      const html = rawZhHtml ? formatZhHtml(sanitizePaperHtml(rawZhHtml)) : null;
      const formatted = leadKind && html ? renderPaperLead(html, leadKind) : html;
      if (!formatted) return formatted;
      if (isHeading) return distinctHeadingTranslation(safeEnHtml, formatted);
      const enText = normalizedCopyText(safeEnHtml);
      if (enText && enText === normalizedCopyText(formatted)) return null;
      return isRoster && formatted.includes("ltx_break") ? flowLegacyRoster(formatted) : formatted;
    },
    [rawZhHtml, formatZhHtml, leadKind, isHeading, isRoster, safeEnHtml],
  );
  const visualInfo = useMemo(() => detectPinnableVisual(block), [block]);
  const missingVisual = block.dom_attrs?.["data-missing-visual"] === "true" ||
    safeEnHtml.includes('data-missing-visual="true"');

  // Subtle fade-lift entrance ONLY when a block freshly receives its streamed translation
  const hadTranslation = useRef(Boolean(safeZhHtml));
  const [justTranslated, setJustTranslated] = useState(false);

  useEffect(() => {
    const streamed = !hadTranslation.current && Boolean(safeZhHtml);
    hadTranslation.current = Boolean(safeZhHtml);
    if (streamed) {
      setJustTranslated(true);
      const timer = window.setTimeout(() => setJustTranslated(false), 220);
      return () => window.clearTimeout(timer);
    }
    setJustTranslated(false);
  }, [safeZhHtml]);

  const domClass = block.dom_attrs?.class || "";
  const isRunInHeading =
    editorialRole === "runin_heading" ||
    (block.kind === "heading" &&
      (block.section_level >= 4 ||
        domClass.includes("ltx_title_paragraph") ||
        block.en_html.includes("ltx_title_paragraph")));

  const isBibliography =
    editorialRole === "bibliography" ||
    block.en_html.includes("ltx_bibliography") ||
    domClass.includes("ltx_bibliography");

  const hasDisplayMath = useMemo(() => {
    if (!safeEnHtml.includes('data-display="block"')) return false;
    const template = document.createElement("template");
    template.innerHTML = safeEnHtml;
    return Boolean(template.content.querySelector('.pf-math[data-display="block"]'));
  }, [safeEnHtml]);
  const isEquationBlock =
    !visualInfo.isVisual &&
    (hasDisplayMath ||
      block.en_html.includes("ltx_eqn_table") ||
      block.en_html.includes("ltx_equation") ||
      block.en_html.includes("ltx_equationgroup") ||
      block.dom_tag.toLowerCase() === "math" ||
      block.dom_attrs?.["data-block-kind"] === "equation" ||
      block.dom_attrs?.role === "math" ||
      (block.kind === "passthrough" &&
        block.en_html.includes("<math") &&
        !block.en_html.includes("<figure") &&
        !block.en_html.includes("ltx_tabular")));

  const hClass = (() => {
    if (block.kind !== "heading") return "";
    if (isRunInHeading) return "pf-block-runin pf-block-runin-heading";
    if (block.section_level <= 1) {
      return isFirstH1 || isAppendixDivider
        ? "pf-block-heading pf-block-heading-1"
        : "pf-block-heading pf-block-heading-1 pf-block-h1-divider";
    }
    if (block.section_level === 2) return "pf-block-heading pf-block-heading-2";
    return "pf-block-heading pf-block-heading-3";
  })();

  const isListItem = block.kind === "list_item";
  const needsSyntheticBullet =
    isListItem &&
    !block.en_html.includes("ltx_tag_item") &&
    !EXISTING_LIST_MARKER_RE.test((block.en_plain || "").trim());

  const kindClasses = [
    hClass,
    block.kind === "footnote" ? "pf-block-footnote" : "",
    block.kind === "caption" ? "pf-block-caption" : "",
    block.kind === "theorem" ? "pf-block-theorem" : "",
    block.kind === "blockquote" ? "pf-block-blockquote" : "",
    isListItem ? "pf-block-list-item" : "",
    needsSyntheticBullet ? "pf-list-bullet" : "",
    isAppendixDivider ? "pf-block-appendix" : "",
    isBibliography ? "pf-block-bibliography" : "",
    isEquationBlock ? "pf-block-equation" : "",
    visualInfo.isVisual ? "pf-block-visual" : "",
    inExhibit ? "pf-block-in-exhibit" : "",
    inGridGroup ? "pf-block-in-grid-group" : "",
    callout ? `pf-block-callout pf-callout-${callout.style}` : "",
    isCompact || isRoster ? "pf-block-compact" : "",
  ]
    .filter(Boolean)
    .join(" ");

  const isTranslating = block.status === "translating" || retranslating;
  const domId = block.dom_attrs?.id?.trim() || undefined;
  const wrapperId = domId && !block.en_html.includes(`id="${domId}"`) ? domId : undefined;
  const captionPreview = block.dom_attrs?.caption_text?.trim() || block.dom_attrs?.["data-caption-preview"]?.trim();
  const visualLabel = block.dom_attrs?.visual_label?.trim();
  const tocHeadingId = tocSectionId ?? (block.kind === "heading" ? block.section_id ?? undefined : undefined);
  const revealClass = justTranslated ? "pf-zh-reveal" : "";

  const focusClass = !focusActive
    ? ""
    : focusItem
      ? `pf-focus-hit pf-focus-cat-${focusItem.category}${focusCurrent ? " pf-focus-current" : ""}`
      : "pf-focus-dim";

  const focusCaption =
    focusActive && focusItem && focusCurrent ? (
      <div className="pf-focus-caption">
        <span className="pf-focus-cat-pill">
          {focusCounter} · {FOCUS_CATEGORY_LABELS[focusItem.category]}
        </span>
        {focusItem.reason && (
          <span className="pf-focus-reason" title={focusItem.reason}>
            {focusItem.reason}
          </span>
        )}
      </div>
    ) : null;

  const calloutHeader = callout ? (
    <div className="pf-callout-head">
      <span className="pf-callout-badge">{callout.badge}</span>
    </div>
  ) : null;

  const hasOpenedInline = useRef(false);
  if (inlineEntry) hasOpenedInline.current = true;
  const inlineCardNode = hasOpenedInline.current ? (
    <AnimatePresence>
    {inlineEntry && <InlineExplainCard
      entry={inlineEntry}
      onAskQuestion={(q) => onInlineAsk(block.block_id, q)}
      onRetry={() => onInlineRetry(block.block_id)}
      onSaveAsNote={() => onInlineSaveNote(block)}
      onToggleCollapse={() => onInlineToggleCollapse(block.block_id)}
      onClose={() => onInlineClose(block.block_id)}
    />}
    </AnimatePresence>
  ) : null;

  const isExhibitVisual = inExhibit && visualInfo.isVisual && !isEquationBlock;

  const annotationBadge =
    !isExhibitVisual && annotationCount > 0 ? (
      <span
        className="pf-block-note-indicator"
        title={`本段有 ${annotationCount} 条笔记`}
        aria-label={`本段有 ${annotationCount} 条笔记`}
      >
        <span className="pf-block-note-dot" aria-hidden="true" />
        <span>{annotationCount}</span>
      </span>
    ) : null;

  const toolbar = isExhibitVisual ? (
    <div className="pf-exhibit-toolbar-strip">
      {annotationCount > 0 && (
        <span className="pf-badge pf-badge-accent" style={{ height: 20, fontSize: 10.5 }}>
          {annotationCount} 笔记
        </span>
      )}
      <button
        type="button"
        className={`pf-icon-btn ${isPinned ? "active" : ""}`}
        style={{ height: 24, minWidth: 24, fontSize: 11.5, padding: "0 6px" }}
        title={isPinned ? "点击取消钉住" : "钉住此图表以便对照阅读"}
        aria-label={isPinned ? "取消钉住此图表" : "钉住此图表"}
        aria-pressed={isPinned}
        onClick={() => onPinBlock(block)}
      >
        <Pin size={12} fill={isPinned ? "currentColor" : "none"} />
        <span>{isPinned ? "已钉住" : "钉住"}</span>
      </button>
      {!isPublicMode() && block.translatable && (
        <button
          type="button"
          className="pf-icon-btn"
          style={{ height: 24, minWidth: 24 }}
          title="重新翻译此段"
          aria-label="重新翻译此段"
          disabled={isTranslating}
          onClick={() => onRetranslateBlock(block.block_id)}
        >
          <RefreshCw size={12} className={isTranslating ? "pf-spin" : ""} />
        </button>
      )}
      {!isPublicMode() && <button
        type="button"
        className={`pf-icon-btn ${inlineEntry ? "active" : ""}`}
        style={{ height: 24, minWidth: 24, fontSize: 11.5, padding: "0 6px" }}
        title="就地解读与推荐提问"
        aria-label="就地解读此段"
        onClick={() => onOpenInlineSuggest(block)}
      >
        <BookOpenText size={12} />
        <span>解读</span>
      </button>}
      {!isPublicMode() && <button
        type="button"
        className="pf-icon-btn"
        style={{ height: 24, minWidth: 24 }}
        title="去右侧助手提问"
        aria-label="向右侧助手提问本段"
        onClick={() => onAskBlock(block)}
      >
        <MessageSquarePlus size={12} />
      </button>}
    </div>
  ) : !isPublicMode() || (visualInfo.isVisual && !isEquationBlock) ? (
    <div className="pf-block-tools">
      {visualInfo.isVisual && !isEquationBlock && (
        <button
          type="button"
          className={`pf-icon-btn ${isPinned ? "active" : ""}`}
          style={{ height: 24, minWidth: 24, padding: 0 }}
          title={isPinned ? "点击取消钉住" : "钉住此图表以便对照阅读"}
          aria-label={isPinned ? "取消钉住此图表" : "钉住此图表"}
          aria-pressed={isPinned}
          onClick={() => onPinBlock(block)}
        >
          <Pin size={12.5} fill={isPinned ? "currentColor" : "none"} />
        </button>
      )}
      {!isPublicMode() && <button
        type="button"
        className={`pf-icon-btn ${inlineEntry ? "active" : ""}`}
        style={{ height: 24, minWidth: 24, padding: 0 }}
        title="就地解读此段"
        aria-label="就地解读此段"
        onClick={() => onOpenInlineSuggest(block)}
      >
        <BookOpenText size={12.5} />
      </button>}
      {!isPublicMode() && block.translatable && (
        <button
          type="button"
          className="pf-icon-btn"
          style={{ height: 24, minWidth: 24, padding: 0 }}
          title="重新翻译此段"
          aria-label="重新翻译此段"
          disabled={isTranslating}
          onClick={() => onRetranslateBlock(block.block_id)}
        >
          <RefreshCw size={12} className={isTranslating ? "pf-spin" : ""} />
        </button>
      )}
      {!isPublicMode() && <button
        type="button"
        className="pf-icon-btn"
        style={{ height: 24, minWidth: 24, padding: 0 }}
        title="去右侧助手提问"
        aria-label="向右侧助手提问本段"
        onClick={() => onAskBlock(block)}
      >
        <MessageSquarePlus size={12.5} />
      </button>}
    </div>
  ) : null;

  const marginNoteLabel = marginNote && <span className="pf-margin-note">{marginNote}</span>;
  const blockControls = inGridGroup ? (
    <div className="pf-grid-block-toolbar">
      {annotationBadge}
      {marginNoteLabel}
      {toolbar}
    </div>
  ) : (
    <>
      {stepNumber !== undefined && <span className="pf-layout-step-number" aria-hidden="true">{stepNumber}</span>}
      {annotationBadge}
      {marginNoteLabel}
      {toolbar}
    </>
  );

  // Non-translatable passthrough block (figures, tables, equations, bibliography)
  if (!block.translatable) {
    return (
      <div
        id={wrapperId}
        className={`pf-block ${kindClasses} ${focusClass} ${flashed ? "flash-highlight" : ""} ${visualInfo.isVisual && !isEquationBlock ? "tools-pinned" : ""}`}
        data-block-id={block.block_id}
        data-block-kind={isEquationBlock ? "equation" : block.kind}
        data-dom-id={domId}
        data-caption-preview={captionPreview}
        data-visual-label={visualLabel}
        data-section-id={block.section_id ?? undefined}
        data-toc-heading-id={tocHeadingId}
      >
        {blockControls}
        {focusCaption}
        <div
          className="pf-block-text pf-block-en-primary"
          data-block-id={block.block_id}
          data-lang="en"
          dangerouslySetInnerHTML={{ __html: safeEnHtml }}
        />
        {missingVisual && (
          <div className="pf-missing-visual-notice">
            <ImageOff size={16} aria-hidden="true" />
            <span>原图暂未在网页版解析，可切换顶部 PDF 视图查看原图</span>
          </div>
        )}
        {inlineCardNode}
      </div>
    );
  }

  // Default Bilingual Interleaved: English Original ON TOP, Chinese Translation BELOW
  return (
    <div
      id={wrapperId}
      className={`pf-block ${kindClasses} ${focusClass} ${flashed ? "flash-highlight" : ""} ${visualInfo.isVisual && !isEquationBlock ? "tools-pinned" : ""}`}
      data-block-id={block.block_id}
      data-block-kind={isEquationBlock ? "equation" : block.kind}
      data-dom-id={domId}
      data-caption-preview={captionPreview}
      data-visual-label={visualLabel}
      data-section-id={block.section_id ?? undefined}
      data-toc-heading-id={tocHeadingId}
    >
      {blockControls}
      {isAppendixDivider && <div className="pf-appendix-eyebrow">附录 · APPENDIX</div>}
      {calloutHeader}
      {focusCaption}
      <div
        className="pf-block-text pf-block-en-top"
        data-block-id={block.block_id}
        data-lang="en"
        dangerouslySetInnerHTML={{ __html: safeEnHtml }}
      />
      {safeZhHtml && (
        <div
          className={`pf-block-text pf-block-zh-bottom ${revealClass}`}
          data-block-id={block.block_id}
          data-lang="zh"
          dangerouslySetInnerHTML={{ __html: safeZhHtml }}
        />
      )}
      {inlineCardNode}
    </div>
  );
});
