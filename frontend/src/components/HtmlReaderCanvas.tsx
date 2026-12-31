import { isPublicMode } from "../lib/runtime";
import { ModalSurface, PopoverSurface } from "./MotionSurfaces";
import { CopyFeedbackButton } from "./CopyFeedbackButton";
import { GithubIcon } from "./GithubIcon";
import { MOTION, usePrefersReducedMotion } from "../lib/motion";
import {
  BookPlus,
  Box,
  ChevronDown,
  CornerDownRight,
  Database,
  ExternalLink,
  Globe,
  Highlighter,
  Mail,
  MessageSquare,
  Pin,
  Play,
  RefreshCw,
  Sigma,
  Sparkles,
  X,
} from "lucide-react";
import { AnimatePresence, m, useIsPresent } from "motion/react";
import { lazy, memo, Suspense, useCallback, useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import type { ProcessingProgress } from "../hooks/useProcessingProgress";
import { parseCitation, safeHttpUrl, type Citation } from "../lib/citationParser";
import {
  buildFootnoteIndex,
  buildFootnotePreview,
  cloneNodeSanitizedHtml,
  detectPinnableVisual,
  distinctHeadingTranslation,
  extractLatexFromElement,
  getBlockZhHtml,
  isTableVisualBlock,
  numberedCaption,
  resolveAnchorTarget,
  scrollBehaviorPref,
  visualCaptionPreview,
} from "../lib/domUtils";
import {
  clearAllHighlights,
  extractSelectionAnchor,
  syncAnnotationsToHighlights,
} from "../lib/highlights";
import { displayTagLabel, getPrimaryJob, isPaperReady, isPrimaryProcessing, splitSectionLabel } from "../lib/labels";
import { escapeHtml, sanitizePaperHtml } from "../lib/markdown";
import { deletedPaperIds, HTML_SCROLL_STORAGE_KEY, htmlScrollMemory } from "../lib/readerMemory";
import type {
  Annotation,
  AnnotationColor,
  AnnotationCreate,
  FocusBlockItem,
  FrontMatterAuthor,
  FrontMatterLink,
  FrontMatterLinkKind,
  JobState,
  LayoutCalloutItem,
  LayoutGroupKind,
  PaperBlock,
  PaperDetail,
  PaperLayoutHints,
  PaperSummary,
} from "../types/api";
import type {
  InlineExplainEntry,
  InlineSelectionAnchor,
  PinnedVisual,
} from "../types/ui";
import { CitationPreview, citationKey } from "./CitationPreview";
import { ReaderBlockItem } from "./ReaderBlockItem";
import { ManuscriptSpine } from "./ManuscriptSpine";
import { effectiveReadingStatus } from "./PaperCardParts";
import type { FocusFilter } from "./FocusHud";

const PaperProcessingCanvas = lazy(() => import("./PaperProcessingCanvas"));

interface HtmlReaderCanvasProps {
  paper: PaperDetail;
  activeJob?: JobState | null;
  processing: ProcessingProgress | null;
  papers: PaperSummary[];
  blocks: PaperBlock[];
  annotations: Annotation[];
  layoutHints: PaperLayoutHints | null;
  retranslatingBlockIds: Set<string>;
  pinnedBlockIds: Set<string>;
  pinnedKeys: Set<string>;
  onOpenPaperInsight: (paperId: string) => void;
  onIngestReference: (ingestInput: string, label?: string) => Promise<{ paperId: string | null; existed: boolean }>;
  jumpRequest: { blockId: string; nonce: number } | null;
  focusActive: boolean;
  focusFilter: FocusFilter;
  focusItemsByBlockId: Map<string, FocusBlockItem>;
  currentFocusBlockId: string | null;
  focusCounter: string;
  onFocusPick: (blockId: string) => void;
  inlineEntries: Record<string, InlineExplainEntry>;
  onActiveSectionChange: (sectionId: string | null) => void;
  onReadingProgressChange: (progress: number) => void;
  onScrolledChange?: (scrolled: boolean) => void;
  onUnveilingChange?: (unveiling: boolean) => void;
  onPersistReadingPosition: (paperId: string, progress: number, anchorBlockId: string | null) => void;
  onUnanchoredChange: (ids: Set<string>, relocated?: Map<string, string>) => void;
  onRetranslateBlock: (blockId: string, hint?: string) => void;
  onCreateAnnotation: (payload: AnnotationCreate) => Promise<Annotation | null>;
  onAddGlossaryTerm: (source: string) => Promise<void>;
  onAskSelection: (params: {
    blockId: string;
    selectedText: string;
    scope: "selection" | "block";
  }) => void;
  onExplainFormula: (params: {
    blockId: string | null;
    latex: string;
    surroundingText: string;
  }) => void;
  onOpenInlineFormula: (params: { blockId: string; latex: string }) => void;
  onOpenInlineSelection: (params: {
    blockId: string;
    selectedText: string;
    selectionAnchor: InlineSelectionAnchor;
  }) => void;
  onOpenInlineSuggest: (block: PaperBlock) => void;
  onInlineAsk: (blockId: string, question: string) => void;
  onInlineRetry: (blockId: string) => void;
  onInlineSaveNote: (block: PaperBlock) => void;
  onInlineToggleCollapse: (blockId: string) => void;
  onInlineClose: (blockId: string) => void;
  onTogglePinVisual: (item: PinnedVisual) => void;
  onVisualLightboxOpenChange: (open: boolean) => void;
  onResumeJob: () => void;
  onToast: (kind: "info" | "success" | "error", text: string) => void;
}

interface RefPopoverState {
  x: number;
  y: number;
  maxHeight: number;
  placement: "below" | "above";
  anchorRect: { left: number; top: number; bottom: number; width: number };
  anchorElement: HTMLAnchorElement;
  label: string;
  kind: "figure" | "table" | "equation" | "citation" | "footnote" | "ref" | "section";
  index?: string;
  citation?: Citation;
  sanitizedHtml: string;
  sectionPreview?: { paragraphs: string[]; subsections: string[] };
  footnoteReference?: { href: string; text: string };
  targetElement: HTMLElement | null;
  targetBlockId: string | null;
  pinKey: string;
  locked: boolean;
  focusOnOpen: boolean;
}

const REF_LABELS: Record<RefPopoverState["kind"], string> = {
  citation: "参考文献",
  section: "章节",
  ref: "交叉引用",
  footnote: "脚注",
  figure: "插图",
  table: "表格",
  equation: "公式",
};

function normalizeMastheadNote(text: string): string {
  return text.trim().replace(/^(?:[*†‡§¶]+\s*|(?:\[\d+\]|\(\d+\)|\d+[.)]?)\s+)/u, "")
    .replace(/\s+/g, " ").toLowerCase();
}

function previewBlockText(block: PaperBlock): string {
  const zh = (block.active_zh_version === "polished" && (block.polished_zh_html || block.polished_zh)) ||
    block.draft_zh_html || block.draft_zh || "";
  const template = document.createElement("template");
  template.innerHTML = zh;
  template.content.querySelectorAll("script, style").forEach((el) => el.remove());
  const text = template.content.textContent?.trim() || block.en_plain || block.en_text;
  return text.replace(/\s+/g, " ").trim();
}

function collectSectionPreview(blocks: PaperBlock[], heading: PaperBlock) {
  const paragraphs: string[] = [];
  const subsections: string[] = [];
  const start = blocks.findIndex((block) => block.block_id === heading.block_id);
  for (const block of blocks.slice(start + 1)) {
    if (block.kind === "heading") {
      if (block.section_level <= heading.section_level) break;
      if (subsections.length < 5 && block.section_level === heading.section_level + 1) {
        const title = previewBlockText(block);
        if (title) subsections.push(title);
      }
    } else if (block.kind === "paragraph" && paragraphs.length < 2) {
      const text = previewBlockText(block);
      if (text) paragraphs.push(text.length > 260 ? `${text.slice(0, 260).trimEnd()}…` : text);
    }
    if (paragraphs.length === 2 && subsections.length === 5) break;
  }
  return { paragraphs, subsections };
}

interface FormulaBarState {
  x: number;
  y: number;
  latex: string;
  blockId: string | null;
  surroundingText: string;
}

interface SelectionBarState {
  x: number;
  y: number;
  blockId: string;
  targetLang: "en" | "zh";
  startOffset: number;
  endOffset: number;
  selectedText: string;
  prefix: string;
  suffix: string;
  noteOpen: boolean;
  noteColor: AnnotationColor;
  noteText: string;
}

type EditorialRenderGroup =
  | { type: "abstract"; key: string; blocks: PaperBlock[]; headingBlockId?: string }
  | { type: "exhibit"; key: string; blocks: PaperBlock[]; isHero: boolean }
  | { type: "callout"; key: string; calloutId: string; titleBlock: PaperBlock | null; calloutTitle: string; bodyBlocks: PaperBlock[] }
  | { type: "layout"; key: string; variant: "grid" | "steps" | "secondary"; title?: string; blocks: PaperBlock[] }
  | { type: "block"; key: string; block: PaperBlock; isFirstH1: boolean; isAppendixDivider: boolean };

const layoutGroupVariants: Record<LayoutGroupKind, "grid" | "steps" | "secondary"> = {
  key_points: "grid",
  comparison: "grid",
  steps: "steps",
  secondary_detail: "secondary",
};

const HL_SWATCHES: Array<{ color: AnnotationColor; cssVar: string; label: string }> = [
  { color: "yellow", cssVar: "var(--pf-hl-swatch-yellow)", label: "黄色高亮" },
  { color: "blue", cssVar: "var(--pf-hl-swatch-blue)", label: "蓝色高亮" },
  { color: "green", cssVar: "var(--pf-hl-swatch-green)", label: "绿色高亮" },
  { color: "pink", cssVar: "var(--pf-hl-swatch-pink)", label: "粉色高亮" },
];

function readSavedHtmlScroll(paperId: string): number | null {
  const mem = htmlScrollMemory.get(paperId);
  if (typeof mem === "number" && Number.isFinite(mem)) return mem;
  try {
    const raw = sessionStorage.getItem(HTML_SCROLL_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Record<string, unknown>;
    const val = parsed?.[paperId];
    if (typeof val === "number" && Number.isFinite(val) && val >= 0) {
      htmlScrollMemory.set(paperId, val);
      return val;
    }
  } catch {
    // ignore storage errors
  }
  return null;
}

function saveHtmlScroll(paperId: string, scrollTop: number): void {
  if (deletedPaperIds.has(paperId)) return;
  const clean = Math.max(0, Math.round(scrollTop));
  htmlScrollMemory.set(paperId, clean);
  try {
    const raw = sessionStorage.getItem(HTML_SCROLL_STORAGE_KEY);
    const parsed = raw ? (JSON.parse(raw) as Record<string, number>) : {};
    parsed[paperId] = clean;
    const keys = Object.keys(parsed);
    if (keys.length > 100) {
      delete parsed[keys[0]!];
    }
    sessionStorage.setItem(HTML_SCROLL_STORAGE_KEY, JSON.stringify(parsed));
  } catch {
    // ignore storage errors
  }
}

function formatZhInlineCode(html: string): string {
  if (!html.includes("`")) return html;

  const template = document.createElement("template");
  template.innerHTML = html;
  const walker = document.createTreeWalker(template.content, NodeFilter.SHOW_TEXT);
  let node = walker.nextNode() as Text | null;
  while (node) {
    const text = node;
    node = walker.nextNode() as Text | null;
    if (text.parentElement?.closest("code, pre, math, script, style, textarea, svg, .pf-math, .katex")) continue;

    const parts = text.data.split(/(?<![`\\])`([^`\r\n]+)`(?!`)/);
    if (parts.length === 1) continue;

    const fragment = document.createDocumentFragment();
    parts.forEach((part, index) => {
      if (index % 2 === 0) {
        fragment.append(part);
      } else {
        const code = document.createElement("code");
        code.textContent = part;
        fragment.append(code);
      }
    });
    text.replaceWith(fragment);
  }
  return template.innerHTML;
}

function isLoneAbstractHeading(block: PaperBlock | undefined): boolean {
  if (!block || block.kind !== "heading") return false;
  const plain = (block.en_plain || "").replace(/\s+/g, " ").trim().toLowerCase();
  return plain === "abstract" || plain === "摘要";
}

function getCalloutId(block?: PaperBlock): string | undefined {
  const id = block?.dom_attrs?.callout_id;
  return id?.trim() ? id : undefined;
}

const MAX_EXHIBIT_CAPTIONS = 24;
const PANEL_CAPTION = /^\s*\({1,2}[a-z0-9]+\){1,2}(?=\s|[:.]|$)/i;
const tocReadingOffset = (viewportHeight: number) => Math.min(180, viewportHeight * 0.3);

function findCanvasBlock(canvas: HTMLElement, blockId: string) {
  return canvas.querySelector<HTMLElement>(`[data-block-id="${CSS.escape(blockId)}"]`);
}

function captionMatchesVisual(
  caption: ReturnType<typeof numberedCaption>,
  visual: PaperBlock,
  visualRef: ReturnType<typeof numberedCaption>,
): boolean {
  return !caption ||
    (caption.table === (visualRef?.table ?? isTableVisualBlock(visual)) &&
      (!visualRef || caption.number === visualRef.number));
}

function matchesCaptionPreview(text: string, preview: string): boolean {
  const normalize = (value: string) => value.normalize("NFKC")
    .replace(/\s+/g, " ")
    .replace(/\s+([),.;:!?])/g, "$1")
    .replace(/([(])\s+/g, "$1")
    .trim();
  const caption = normalize(text);
  const normalizedPreview = normalize(preview);
  return Boolean(caption && (normalizedPreview === caption || normalizedPreview.startsWith(`${caption} `)));
}

const MASTHEAD_LINKS = {
  github: { icon: GithubIcon, label: "GitHub" },
  huggingface: { icon: Sparkles, label: "Hugging Face" },
  modelscope: { icon: Box, label: "ModelScope" },
  project: { icon: Globe, label: "Project" },
  dataset: { icon: Database, label: "Dataset" },
  demo: { icon: Play, label: "Demo" },
  email: { icon: Mail, label: "Email" },
  other: { icon: ExternalLink, label: "Link" },
} satisfies Record<FrontMatterLinkKind, { icon: typeof ExternalLink; label: string }>;

function MastheadAuthors({ authors }: { authors: FrontMatterAuthor[] }) {
  const [expanded, setExpanded] = useState(false);
  const authorsId = useId();
  const canExpand = authors.length > 16;
  const visibleAuthors = canExpand && !expanded ? authors.slice(0, 12) : authors;

  return (
    <div className="pf-masthead-byline">
      <span id={authorsId} translate="no">
        {visibleAuthors.map((author, index) => {
          const marks = `${author.affil_ids.join(",")}${author.marks.join("")}`;
          return (
            <span className="pf-masthead-author" key={index}>
              {author.name}{marks && <sup>{marks}</sup>}
            </span>
          );
        })}
      </span>
      {canExpand && (
        <button
          type="button"
          className="pf-masthead-authors-toggle"
          aria-controls={authorsId}
          aria-expanded={expanded}
          onClick={() => setExpanded((value) => !value)}
        >
          {expanded ? "收起" : `展开全部 ${authors.length} 位作者`}
          <ChevronDown size={12} aria-hidden="true" />
        </button>
      )}
    </div>
  );
}

function safeMastheadHttpUrl(value: string): string | undefined {
  const href = safeHttpUrl(value);
  if (!href) return;

  // Check the canonical host so alternate IPv4 spellings resolve to the same policy.
  const host = new URL(href).hostname.replace(/\.+$/, "");
  if (host.startsWith("[")) {
    if (host === "[::]" || host === "[::1]" || /^\[(?:f[cd][\da-f]{2}:|fe[89ab][\da-f]:|::ffff:)/.test(host)) return;
    return href;
  }
  if (!host.includes(".") || /\.(?:localhost|local|internal)$/.test(host)) return;

  if (/^\d+(?:\.\d+){3}$/.test(host)) {
    const octets = host.split(".", 2);
    const first = Number(octets[0]);
    const second = Number(octets[1]);
    if (
      first === 0 || first === 10 || first === 127 ||
      (first === 169 && second === 254) ||
      (first === 172 && second >= 16 && second <= 31) ||
      (first === 192 && second === 168)
    ) return;
  }
  return href;
}

function MastheadResources({ links }: { links: FrontMatterLink[] }) {
  const resources = links.flatMap((link) => {
    const url = link.url.trim();
    const isEmail = /^mailto:[^\s\u0000-\u001f\u007f]+$/i.test(url);
    const href = isEmail ? url : safeMastheadHttpUrl(url);
    return href ? [{ ...link, href, isEmail }] : [];
  });
  if (resources.length === 0) return null;

  return (
    <div className="pf-masthead-resources">
      {resources.map(({ kind, label, href, isEmail }, index) => {
        const resource = MASTHEAD_LINKS[kind] ?? MASTHEAD_LINKS.other;
        const Icon = resource.icon;
        return (
          <a
            className="pf-masthead-resource"
            key={index}
            href={href}
            target={isEmail ? undefined : "_blank"}
            rel={isEmail ? undefined : "noopener noreferrer"}
          >
            <Icon size={14} aria-hidden="true" />
            <span>{label.trim() || resource.label}</span>
          </a>
        );
      })}
    </div>
  );
}

export const HtmlReaderCanvas = memo(function HtmlReaderCanvas({
  paper,
  activeJob,
  processing,
  papers,
  blocks,
  annotations,
  layoutHints,
  retranslatingBlockIds,
  pinnedBlockIds,
  pinnedKeys,
  onOpenPaperInsight,
  onIngestReference,
  jumpRequest,
  focusActive,
  focusFilter,
  focusItemsByBlockId,
  currentFocusBlockId,
  focusCounter,
  onFocusPick,
  inlineEntries,
  onActiveSectionChange,
  onReadingProgressChange,
  onScrolledChange,
  onUnveilingChange,
  onPersistReadingPosition,
  onUnanchoredChange,
  onRetranslateBlock,
  onCreateAnnotation,
  onAddGlossaryTerm,
  onAskSelection,
  onExplainFormula,
  onOpenInlineFormula,
  onOpenInlineSelection,
  onOpenInlineSuggest,
  onInlineAsk,
  onInlineRetry,
  onInlineSaveNote,
  onInlineToggleCollapse,
  onInlineClose,
  onTogglePinVisual,
  onVisualLightboxOpenChange,
  onResumeJob,
  onToast,
}: HtmlReaderCanvasProps) {
  const reducedMotion = usePrefersReducedMotion();
  const present = useIsPresent();
  // App keys this reader by paper ID, so a new paper never inherits an armed unveil.
  const [unveilState, setUnveilState] = useState<"idle" | "armed" | "pdf-only" | "done">("idle");
  const isPrimaryRunning = isPrimaryProcessing(paper, activeJob);
  const primaryJobType = getPrimaryJob(paper, activeJob)?.job_type;
  const ready = isPaperReady(paper.pipeline_state);
  const showPaper = !isPrimaryRunning && ready;
  // The ready event can arrive before the snapshot containing the finished blocks.
  const canUnveil = !isPrimaryRunning && primaryJobType !== "fallback_babeldoc" &&
    ready && paper.active_mode === "html";
  const unveiling = canUnveil && unveilState === "armed";
  const showProcessing = isPrimaryRunning || unveiling;
  const finishUnveil = useCallback(() => setUnveilState("done"), []);

  useLayoutEffect(() => {
    if (isPrimaryRunning) {
      setUnveilState((state) => {
        if (primaryJobType === "fallback_babeldoc") return "pdf-only";
        if (!primaryJobType && state === "pdf-only") return state;
        return "armed";
      });
    } else if (!canUnveil) {
      setUnveilState("idle");
    }
  }, [primaryJobType, isPrimaryRunning, canUnveil]);

  useLayoutEffect(() => {
    if (!unveiling) return;
    onUnveilingChange?.(true);
    const timer = window.setTimeout(finishUnveil, reducedMotion ? 120 : 900);
    return () => {
      window.clearTimeout(timer);
      onUnveilingChange?.(false);
    };
  }, [unveiling, reducedMotion, finishUnveil, onUnveilingChange]);

  const hasBlocks = !showProcessing && ready && blocks.length > 0;
  const paperProgress = processing?.paperId === paper.id && processing.scope === "primary" ? processing : null;
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLDivElement | null>(null);
  const hoverTimerRef = useRef<number | null>(null);
  const referenceJumpRef = useRef<AbortController | null>(null);
  const refDismissTimer = useRef<number | undefined>(undefined);
  const selectionTimerRef = useRef<number | undefined>(undefined);
  const flashTimerRef = useRef<number | undefined>(undefined);
  const cancelRefDismiss = useCallback(() => {
    window.clearTimeout(refDismissTimer.current);
    refDismissTimer.current = undefined;
  }, []);
  const scheduleRefDismiss = useCallback((anchor?: HTMLAnchorElement) => {
    cancelRefDismiss();
    refDismissTimer.current = window.setTimeout(() => {
      setRefPopover((prev) => prev && !prev.locked && (!anchor || prev.anchorElement === anchor) ? null : prev);
    }, 220);
  }, [cancelRefDismiss]);
  const restoredAnchorPaperIdRef = useRef<string | null>(null);
  const userScrolledPaperIdRef = useRef<string | null>(null);
  const latestScrollTopRef = useRef<number | null>(null);
  const prevScrolledRef = useRef<boolean>(false);
  const suppressSaveUntilRef = useRef<number>(0);
  const lastSavedProgressRef = useRef<number>(paper.reading_progress ?? 0);
  const lastSavedAnchorRef = useRef<string | null>(paper.last_scroll_anchor ?? null);
  const lastSavedStatusRef = useRef(paper.reading_status);

  const [flashedBlockId, setFlashedBlockId] = useState<string | null>(null);
  const flashBlock = useCallback((blockId: string) => {
    window.clearTimeout(flashTimerRef.current);
    setFlashedBlockId(blockId);
    flashTimerRef.current = window.setTimeout(() => {
      flashTimerRef.current = undefined;
      setFlashedBlockId(null);
    }, 1600);
  }, []);
  const [refPopover, setRefPopover] = useState<RefPopoverState | null>(null);
  const [refPopoverPos, setRefPopoverPos] = useState<{
    left: number;
    top: number;
    maxHeight: number;
    placement: "below" | "above";
  } | null>(null);
  const refPopoverElRef = useRef<HTMLDivElement | null>(null);
  const dismissRefPopover = useCallback(() => {
    if (refPopoverElRef.current?.contains(document.activeElement)) {
      refPopover?.anchorElement.focus({ preventScroll: true });
    }
    setRefPopover(null);
  }, [refPopover]);
  const [formulaBar, setFormulaBar] = useState<FormulaBarState | null>(null);
  const [selectionBar, setSelectionBar] = useState<SelectionBarState | null>(null);
  const formulaBarRef = useRef<HTMLDivElement>(null);
  const selectionBarRef = useRef<HTMLDivElement>(null);
  const [tagsExpanded, setTagsExpanded] = useState(false);
  const [visualLightbox, setVisualLightbox] = useState<{
    src: string;
    alt: string;
    label: string;
  } | null>(null);

  const blockMap = useMemo(() => {
    const m = new Map<string, PaperBlock>();
    for (const b of blocks) m.set(b.block_id, b);
    return m;
  }, [blocks]);

  const blockVersions = useMemo(() => {
    const m = new Map<string, number>();
    for (const b of blocks) m.set(b.block_id, b.version);
    return m;
  }, [blocks]);

  const annotationCounts = useMemo(() => {
    const counts = new Map<string, number>();
    for (const a of annotations) {
      counts.set(a.block_id, (counts.get(a.block_id) ?? 0) + 1);
    }
    return counts;
  }, [annotations]);

  const calloutsByBlockId = useMemo(() => {
    const map = new Map<string, LayoutCalloutItem>();
    for (const c of layoutHints?.callouts ?? []) {
      if (c.block_id) map.set(c.block_id, c);
    }
    return map;
  }, [layoutHints?.callouts]);

  const marginNotesByBlockId = useMemo(() => {
    const notes = new Map<string, string>();
    const hints = layoutHints?.margin_notes;
    if (!Array.isArray(hints)) return notes;
    for (const note of hints) {
      if (!note?.block_id || typeof note.label !== "string" || notes.has(note.block_id)) continue;
      const label = note.label.trim();
      if (label) notes.set(note.block_id, label);
    }
    return notes;
  }, [layoutHints?.margin_notes]);

  const compactBlockIds = useMemo(
    () => new Set(layoutHints?.compact_block_ids ?? []),
    [layoutHints?.compact_block_ids],
  );

  const blockRoles = useMemo(() => layoutHints?.block_roles ?? {}, [layoutHints?.block_roles]);

  const abstractTocSectionId = useMemo(() => {
    const match = paper.toc.find(
      (t) =>
        t.section_id.toLowerCase().includes("abstract") ||
        t.title_en.trim().toLowerCase() === "abstract" ||
        (t.title_zh ?? "").trim() === "摘要",
    );
    return match?.section_id ?? null;
  }, [paper.toc]);
  const initialTocSectionId = abstractTocSectionId ?? paper.toc[0]?.section_id ?? null;

  const frontMatter = paper.front_matter;
  const mastheadNotes = showPaper ? frontMatter?.notes : undefined;
  const hasStructuredAuthors = frontMatter != null && frontMatter.authors.length > 0;
  const subtitle = frontMatter?.subtitle.trim() ?? "";

  // Extract front-matter blocks into the cohesive Academic Paper Masthead
  const { emblemBlock, titleBlock, authorsBlocks, bodyBlocks } = useMemo(() => {
    let emblem: PaperBlock | null = null;
    let title: PaperBlock | null = null;
    const authors: PaperBlock[] = [];
    const frontIds = new Set<string>();

    const normalizedSubtitle = subtitle.replace(/\s+/g, " ").toLowerCase();
    const leading: PaperBlock[] = [];
    let foundTitle = false;
    for (const block of blocks) {
      if (block.kind === "abstract" || block.kind === "heading") break;
      if (block.kind === "paragraph") {
        const text = (block.en_plain || block.en_text).trim().replace(/\s+/g, " ");
        if (normalizedSubtitle && text.toLowerCase() === normalizedSubtitle) {
          frontIds.add(block.block_id);
          continue;
        }
        if (foundTitle && text.length >= 260) break;
      }
      if (block.kind === "footnote" || getCalloutId(block)) continue;
      leading.push(block);
      foundTitle ||= block.kind === "title" || blockRoles[block.block_id] === "masthead_title";
    }
    const titleIdx = leading.findIndex(
      (b) => b.kind === "title" || blockRoles[b.block_id] === "masthead_title",
    );
    if (titleIdx !== -1 && leading[titleIdx]) {
      title = leading[titleIdx];
      frontIds.add(title.block_id);
    }

    for (let idx = 0; idx < leading.length; idx += 1) {
      const b = leading[idx];
      if (!b || frontIds.has(b.block_id)) continue;
      const role = blockRoles[b.block_id];
      const html = b.en_html || "";
      const hasFigureOrTable =
        html.includes("ltx_figure") ||
        html.includes("<figure") ||
        html.includes("ltx_table") ||
        html.includes("<table");

      if (
        !emblem &&
        (role === "masthead_emblem" ||
          (!hasFigureOrTable &&
            /<img\b/i.test(html) &&
            !b.dom_attrs?.caption_text &&
            !b.dom_attrs?.visual_label &&
            (titleIdx === -1 ? idx <= 1 : idx < titleIdx)))
      ) {
        emblem = b;
        frontIds.add(b.block_id);
        continue;
      }

      if (
        role === "masthead_authors" ||
        html.includes("ltx_authors") ||
        b.dom_attrs?.class?.includes("ltx_authors") ||
        html.includes("ltx_creator") ||
        html.includes("ltx_date")
      ) {
        authors.push(b);
        frontIds.add(b.block_id);
      }
    }

    return {
      emblemBlock: emblem,
      titleBlock: title,
      authorsBlocks: authors,
      bodyBlocks: frontIds.size ? blocks.filter((block) => !frontIds.has(block.block_id)) : blocks,
    };
  }, [blocks, blockRoles, subtitle]);

  const safeEmblemHtml = useMemo(
    () => (emblemBlock ? sanitizePaperHtml(emblemBlock.en_html) : ""),
    [emblemBlock],
  );
  const safeTitleEnHtml = useMemo(
    () => (titleBlock ? sanitizePaperHtml(titleBlock.en_html) : ""),
    [titleBlock],
  );
  const safeTitleZhHtml = useMemo(() => {
    const raw = titleBlock && getBlockZhHtml(titleBlock);
    const en = safeTitleEnHtml || escapeHtml(paper.title || paper.input_raw);
    const zh = (raw && sanitizePaperHtml(raw)) || escapeHtml(paper.title_zh || "");
    return distinctHeadingTranslation(en, zh);
  }, [titleBlock, safeTitleEnHtml, paper.title, paper.title_zh, paper.input_raw]);
  const safeAuthorHtmls = useMemo(
    () =>
      hasStructuredAuthors ? [] : authorsBlocks.map((b) => ({
        blockId: b.block_id,
        html: sanitizePaperHtml(b.en_html),
      })),
    [authorsBlocks, hasStructuredAuthors],
  );

  const footnoteIndex = useMemo(() => buildFootnoteIndex(blocks, bodyBlocks, [
    safeEmblemHtml, safeTitleEnHtml, safeTitleZhHtml, ...safeAuthorHtmls.map(({ html }) => html),
  ]), [blocks, bodyBlocks, safeEmblemHtml, safeTitleEnHtml, safeTitleZhHtml, safeAuthorHtmls]);
  const hiddenFootnoteIds = useMemo(() => {
    const hidden = new Set([...footnoteIndex.referencedBlockIds].filter((id) => !annotationCounts.has(id)));
    if (!mastheadNotes?.length) return hidden;

    const notes = new Set(mastheadNotes.map(normalizeMastheadNote).filter(Boolean));
    const template = document.createElement("template");
    for (const block of blocks) {
      if (block.kind !== "footnote" || annotationCounts.has(block.block_id) || hidden.has(block.block_id)) continue;
      let text = block.en_plain.trim();
      if (!text) {
        template.innerHTML = block.en_html;
        text = template.content.textContent || block.en_text;
      }
      if (notes.has(normalizeMastheadNote(text))) hidden.add(block.block_id);
    }
    return hidden;
  }, [footnoteIndex, annotationCounts, blocks, mastheadNotes]);
  const visibleBlocks = useMemo(() => hiddenFootnoteIds.size
    ? blocks.filter((block) => !hiddenFootnoteIds.has(block.block_id)) : blocks,
  [blocks, hiddenFootnoteIds]);

  const footnoteNavigationTargets = useMemo(() => {
    const targets = new Map<string, string>();
    if (!hiddenFootnoteIds.size) return targets;
    // Older reading positions can point to a footnote which is now in a popover.
    let neighbor = visibleBlocks.at(-1)?.block_id;
    for (let i = blocks.length - 1; i >= 0; i -= 1) {
      const id = blocks[i]!.block_id;
      if (!hiddenFootnoteIds.has(id)) neighbor = id;
      else if (neighbor) targets.set(id, neighbor);
    }
    return targets;
  }, [blocks, visibleBlocks, hiddenFootnoteIds]);

  const readerToc = useMemo(() => {
    if (!paper.toc.some(({ first_block_id }) => first_block_id && footnoteNavigationTargets.has(first_block_id))) {
      return paper.toc;
    }
    return paper.toc.map((section) => {
      const target = section.first_block_id && footnoteNavigationTargets.get(section.first_block_id);
      return target ? { ...section, first_block_id: target } : section;
    });
  }, [paper.toc, footnoteNavigationTargets]);

  const tocSectionsByBlockId = useMemo(() => {
    const sections = new Map<string, string>();
    for (const { first_block_id, section_id } of readerToc) {
      if (first_block_id && !sections.has(first_block_id)) sections.set(first_block_id, section_id);
    }
    return sections;
  }, [readerToc]);

  const footnotePreviewId = useId();
  const footnoteReference = refPopover?.footnoteReference;
  const popoverFootnote = refPopover?.footnoteReference && refPopover.targetBlockId
    ? blockMap.get(refPopover.targetBlockId) : undefined;
  const footnotePreview = useMemo(() => popoverFootnote && footnoteReference
    ? buildFootnotePreview(popoverFootnote, footnoteReference.href, footnoteReference.text, footnotePreviewId)
    : null, [popoverFootnote, footnoteReference, footnotePreviewId]);
  const refIndex = footnotePreview?.index ?? refPopover?.index;
  const canJumpToReference = popoverFootnote
    ? !hiddenFootnoteIds.has(popoverFootnote.block_id) : Boolean(refPopover?.targetElement);

  const bodyGroups = useMemo(() => {
    // Group the body in source order. Abstracts and exhibits cannot absorb blocks from a callout.
    const remaining = hiddenFootnoteIds.size
      ? bodyBlocks.filter((block) => !hiddenFootnoteIds.has(block.block_id)) : bodyBlocks;
    const hasExplicitAppendixRole = visibleBlocks.some((block) => blockRoles[block.block_id] === "appendix_divider");
    const groups: EditorialRenderGroup[] = [];

    const addExhibit = (index: number, label: string, leadingCaptions: PaperBlock[] = []): number => {
      const visual = remaining[index]!;
      const exhibitBlocks = [...leadingCaptions, visual];
      const visualRef = numberedCaption(label);
      let hasMain = leadingCaptions.length > 0;
      let end = index + 1;

      while (end - index <= MAX_EXHIBIT_CAPTIONS && remaining[end]?.kind === "caption") {
        const cap = remaining[end]!;
        if (getCalloutId(cap)) break;
        if (cap.dom_attrs?.caption_role !== "subcaption") {
          const text = cap.en_plain || cap.en_text;
          if (/^\s*(?:algorithm|listing|program|算法|清单)\s+\d+/i.test(text)) break;
          const reference = numberedCaption(text);
          const panel = reference?.panel || PANEL_CAPTION.test(text);
          if (!captionMatchesVisual(reference, visual, visualRef) || (hasMain && (reference || panel))) break;

          const following = remaining[end + 1];
          if (following && !getCalloutId(following) && !panel && (!reference || !visualRef)) {
            const nextVisual = detectPinnableVisual(following);
            if (nextVisual.isVisual) {
              const nextRef = numberedCaption(nextVisual.label);
              const belongsToNext = reference
                ? nextRef?.table === reference.table && nextRef.number === reference.number
                : matchesCaptionPreview(text, visualCaptionPreview(following));
              if (belongsToNext) break;
            } else if (!reference && matchesCaptionPreview(text, visualCaptionPreview(following))) {
              break;
            }
          }
          if (reference && !panel) hasMain = true;
        }
        exhibitBlocks.push(cap);
        end += 1;
      }
      groups.push({
        type: "exhibit",
        key: `exhibit_${visual.block_id}`,
        blocks: exhibitBlocks,
        isHero: visual.dom_attrs?.["data-hero-visual"] === "true" ||
          (visual.dom_attrs?.class ?? "").split(/\s+/).includes("pf-hero-figure"),
      });
      return end;
    };

    let seenFirstH1 = false;
    let seenFirstAppendix = false;
    let i = 0;

    while (i < remaining.length) {
      const curr = remaining[i];
      if (!curr) break;
      const next = remaining[i + 1];

      const calloutId = getCalloutId(curr);
      if (calloutId) {
        let end = i + 1;
        while (remaining[end]?.dom_attrs?.callout_id === calloutId) end += 1;
        const titleBlock = curr.dom_attrs.callout_role === "title" ? curr : null;
        groups.push({
          type: "callout",
          key: `callout_${curr.block_id}`,
          calloutId,
          titleBlock,
          calloutTitle: titleBlock ? "" : curr.dom_attrs.callout_title || "",
          bodyBlocks: remaining.slice(titleBlock ? i + 1 : i, end),
        });
        i = end;
        continue;
      }

      // 1. Grouped Academic Abstract Card (absorbing any lone "Abstract"/"摘要" heading right before)
      if (
        curr.kind === "abstract" ||
        (isLoneAbstractHeading(curr) && next?.kind === "abstract" && !getCalloutId(next))
      ) {
        const absBlocks: PaperBlock[] = [];
        let j = curr.kind === "abstract" ? i : i + 1;
        while (remaining[j]?.kind === "abstract" && !getCalloutId(remaining[j])) {
          absBlocks.push(remaining[j]!);
          j += 1;
        }
        if (absBlocks.length > 0) {
          groups.push({
            type: "abstract",
            key: `abs_${absBlocks[0]!.block_id}`,
            blocks: absBlocks,
            headingBlockId: curr.kind === "abstract" ? undefined : curr.block_id,
          });
          i = j;
          continue;
        }
      }

      // 2. An exhibit can have two caption paragraphs above its visual.
      if (curr.kind === "caption") {
        const captions = next?.kind === "caption" ? [curr, next] : [curr];
        const visualIndex = i + captions.length;
        const candidate = remaining[visualIndex];
        if (candidate && !getCalloutId(candidate)) {
          const visual = detectPinnableVisual(candidate);
          const visualRef = numberedCaption(visual.label);
          if (visual.isVisual && captions.every((caption) => {
            const text = caption.en_plain || caption.en_text;
            const reference = numberedCaption(text);
            return !getCalloutId(caption) && caption.dom_attrs?.caption_role !== "subcaption" &&
              !reference?.panel && !PANEL_CAPTION.test(text) && captionMatchesVisual(reference, candidate, visualRef);
          })) {
            i = addExhibit(visualIndex, visual.label, captions);
            continue;
          }
        }
      }

      // 3. Unified Exhibit Card: Visual (+ adjacent caption(s) BELOW, e.g. Figure + Caption)
      const visual = detectPinnableVisual(curr);
      if (visual.isVisual) {
        i = addExhibit(i, visual.label);
        continue;
      }

      // 4. Regular Block (track first H1 & unique first appendix divider)
      const role = blockRoles[curr.block_id];
      const currClass = curr.dom_attrs?.class || "";
      const isRunIn =
        role === "runin_heading" ||
        (curr.kind === "heading" &&
          (curr.section_level >= 4 ||
            currClass.includes("ltx_title_paragraph") ||
            curr.en_html.includes("ltx_title_paragraph")));
      const isH1 = curr.kind === "heading" && curr.section_level <= 1 && !isRunIn;
      const isFirstH1 = isH1 && !seenFirstH1;
      if (isH1) seenFirstH1 = true;

      const isAppendixDivider = hasExplicitAppendixRole
        ? role === "appendix_divider"
        : !seenFirstAppendix &&
          curr.kind === "heading" &&
          (currClass.includes("ltx_title_appendix") ||
            /^appendix\b/i.test((curr.en_plain || "").trim()));
      if (isAppendixDivider) seenFirstAppendix = true;

      groups.push({
        type: "block",
        key: curr.block_id,
        block: curr,
        isFirstH1,
        isAppendixDivider,
      });
      i += 1;
    }

    const hints = layoutHints?.groups;
    if (!Array.isArray(hints) || !hints.length) return groups;

    // Apply hints after native grouping so even captions consumed by an exhibit are ineligible.
    const blockIndexes = new Map<string, number>();
    groups.forEach((group, index) => {
      if (group.type === "block") blockIndexes.set(group.block.block_id, index);
    });
    const layouts = new Map<number, Extract<EditorialRenderGroup, { type: "layout" }>>();
    for (const hint of hints) {
      const ids = hint?.block_ids;
      if (!Array.isArray(ids) || ids.length < 2 || !Object.hasOwn(layoutGroupVariants, hint.kind)) continue;
      const start = blockIndexes.get(ids[0]!);
      if (start === undefined || layouts.has(start)) continue;
      const members: PaperBlock[] = [];
      for (const id of ids) {
        const member = groups[start + members.length];
        if (member?.type !== "block" || member.block.block_id !== id || blockRoles[id] || calloutsByBlockId.has(id) ||
            (member.block.kind !== "paragraph" && member.block.kind !== "list_item")) break;
        members.push(member.block);
      }
      if (members.length !== ids.length) continue;
      layouts.set(start, {
        type: "layout",
        key: `layout_${members[0]!.block_id}`,
        variant: layoutGroupVariants[hint.kind],
        title: typeof hint.title === "string" ? hint.title.trim() : undefined,
        blocks: members,
      });
    }
    if (!layouts.size) return groups;

    const arranged: EditorialRenderGroup[] = [];
    for (let index = 0; index < groups.length;) {
      const layout = layouts.get(index);
      arranged.push(layout ?? groups[index]!);
      index += layout?.blocks.length ?? 1;
    }
    return arranged;
  }, [bodyBlocks, hiddenFootnoteIds, visibleBlocks, blockRoles, calloutsByBlockId, layoutHints?.groups]);

  const annotatedBlocksSignature = useMemo(() => {
    if (annotations.length === 0) return "none";
    const parts: string[] = [];
    for (const blockId of annotationCounts.keys()) {
      const b = blockMap.get(blockId);
      if (b) {
        parts.push(
          `${blockId}:${b.version}:${b.active_zh_version}:${b.draft_zh_html ? 1 : 0}:${b.polished_zh_html ? 1 : 0}`,
        );
      }
    }
    return parts.join("|");
  }, [annotations.length, annotationCounts, blockMap]);

  // Synchronize CSS Custom Highlight API (external scoped.css removed — our CSS owns .paper-canvas)
  const blockVersionsRef = useRef(blockVersions);
  blockVersionsRef.current = blockVersions;

  useLayoutEffect(() => {
    let rafId = 0;
    const runSync = () => {
      const relocated = new Map<string, string>();
      const unanchored = syncAnnotationsToHighlights(
        canvasRef.current,
        annotations,
        blockVersionsRef.current, relocated,
      );
      onUnanchoredChange(unanchored, relocated);
    };

    if (annotations.length === 0) {
      clearAllHighlights();
      onUnanchoredChange(new Set());
      return;
    }

    rafId = window.requestAnimationFrame(runSync);
    return () => {
      window.cancelAnimationFrame(rafId);
      clearAllHighlights();
    };
  }, [paper.id, annotations, annotatedBlocksSignature, bodyGroups, onUnanchoredChange, showProcessing]);

  useLayoutEffect(() => {
    setRefPopover(null);
    setFormulaBar(null);
    setSelectionBar(null);
    setVisualLightbox(null);
    return () => {
      window.clearTimeout(hoverTimerRef.current ?? undefined);
      hoverTimerRef.current = null;
      referenceJumpRef.current?.abort();
      cancelRefDismiss();
      window.clearTimeout(selectionTimerRef.current);
      selectionTimerRef.current = undefined;
      window.clearTimeout(flashTimerRef.current);
      flashTimerRef.current = undefined;
    };
  }, [paper.id, cancelRefDismiss]);

  // Reset per-paper scroll tracking & tag expansion cleanly when switching papers
  useEffect(() => {
    restoredAnchorPaperIdRef.current = null;
    userScrolledPaperIdRef.current = null;
    latestScrollTopRef.current = null;
    suppressSaveUntilRef.current = 0;
    if (prevScrolledRef.current) {
      prevScrolledRef.current = false;
      onScrolledChange?.(false);
    }
    lastSavedProgressRef.current = paper.reading_progress ?? 0;
    lastSavedAnchorRef.current = paper.last_scroll_anchor ?? null;
    lastSavedStatusRef.current = paper.reading_status;
    setTagsExpanded(false);
  }, [paper.id, onScrolledChange]);

  // Jump & flash target block
  const jumpBlockId = jumpRequest && (footnoteNavigationTargets.get(jumpRequest.blockId) ?? jumpRequest.blockId);
  useEffect(() => {
    if (!jumpBlockId || !canvasRef.current) return;
    restoredAnchorPaperIdRef.current = paper.id;
    const target = findCanvasBlock(canvasRef.current, jumpBlockId);
    if (target) {
      const scrollEl = scrollRef.current;
      if (scrollEl && target.hasAttribute("data-toc-heading-id")) {
        const viewport = scrollEl.getBoundingClientRect();
        const offset = target.getBoundingClientRect().top - viewport.top - tocReadingOffset(viewport.height);
        scrollEl.scrollTo({ top: Math.ceil(scrollEl.scrollTop + offset), behavior: scrollBehaviorPref() });
      } else {
        target.scrollIntoView({ behavior: scrollBehaviorPref(), block: "center" });
      }
      flashBlock(jumpBlockId);
    }
  }, [jumpRequest, jumpBlockId, paper.id, showProcessing, flashBlock]);

  const focusReplacement = currentFocusBlockId && footnoteNavigationTargets.get(currentFocusBlockId);
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!focusActive || !currentFocusBlockId || !canvas) return;
    const target = focusReplacement ? findCanvasBlock(canvas, focusReplacement) : canvas.querySelector(
      `.pf-focus-current[data-block-id="${CSS.escape(currentFocusBlockId)}"]`,
    );
    target?.scrollIntoView({ behavior: scrollBehaviorPref(), block: "center", inline: "nearest" });
  }, [focusActive, currentFocusBlockId, focusReplacement, showProcessing]);

  // Cancel any pending anchor restoration immediately on first user scroll gesture
  useEffect(() => {
    const scrollEl = scrollRef.current;
    if (!present || !scrollEl) return;
    const markUserInteracted = () => {
      referenceJumpRef.current?.abort();
      userScrolledPaperIdRef.current = paper.id;
      suppressSaveUntilRef.current = 0;
      scrollEl.style.removeProperty("overflow-anchor");
    };
    scrollEl.addEventListener("wheel", markUserInteracted, { passive: true });
    scrollEl.addEventListener("touchstart", markUserInteracted, { passive: true });
    scrollEl.addEventListener("pointerdown", markUserInteracted, { passive: true });
    return () => {
      scrollEl.removeEventListener("wheel", markUserInteracted);
      scrollEl.removeEventListener("touchstart", markUserInteracted);
      scrollEl.removeEventListener("pointerdown", markUserInteracted);
    };
  }, [paper.id, present]);

  // Auto-restore exact session scrollTop (instant across 精读 <-> PDF switches) or fallback DB anchor
  const savedAnchor = paper.last_scroll_anchor;
  const visibleAnchor = savedAnchor && footnoteNavigationTargets.get(savedAnchor);
  const resumePositionRef = useRef({ savedAnchor, visibleAnchor, progress: paper.reading_progress });
  useLayoutEffect(() => {
    resumePositionRef.current = { savedAnchor, visibleAnchor, progress: paper.reading_progress };
  }, [savedAnchor, visibleAnchor, paper.reading_progress]);

  const hasJumpRequest = jumpRequest !== null;
  useEffect(() => {
    const scrollEl = scrollRef.current;
    const canvasEl = canvasRef.current;
    if (!present || !hasBlocks || !canvasEl || !scrollEl) return;
    if (restoredAnchorPaperIdRef.current === paper.id) return;
    if (userScrolledPaperIdRef.current === paper.id || hasJumpRequest) {
      restoredAnchorPaperIdRef.current = paper.id;
      return;
    }

    // Capture the position for this restoration. A later PATCH can update the paper while it runs.
    const { savedAnchor, visibleAnchor, progress } = resumePositionRef.current;
    const savedSessionTop = htmlScrollMemory.get(paper.id) ?? (visibleAnchor ? null : readSavedHtmlScroll(paper.id));
    if (savedSessionTop !== null) {
      latestScrollTopRef.current = savedSessionTop;
      const settleMs = 400;
      suppressSaveUntilRef.current = Date.now() + settleMs;
      // Lazy figures and font swaps must not move the restored offset.
      scrollEl.style.overflowAnchor = "none";
      scrollEl.scrollTo({ top: savedSessionTop, behavior: "instant" as ScrollBehavior });
      const raf = window.requestAnimationFrame(() => {
        if (userScrolledPaperIdRef.current === paper.id) return;
        scrollEl.scrollTo({ top: savedSessionTop, behavior: "instant" as ScrollBehavior });
        restoredAnchorPaperIdRef.current = paper.id;
        const actualTop =
          scrollEl.isConnected && scrollEl.clientHeight > 0 ? scrollEl.scrollTop : savedSessionTop;
        latestScrollTopRef.current = actualTop;
        const nextScrolled = actualTop >= 72;
        prevScrolledRef.current = nextScrolled;
        onScrolledChange?.(nextScrolled);
        const maxScroll = Math.max(1, scrollEl.scrollHeight - scrollEl.clientHeight);
        onReadingProgressChange(
          Math.max(0, Math.min(1, Number((actualTop / maxScroll).toFixed(4)))),
        );
      });
      const release = window.setTimeout(() => scrollEl.style.removeProperty("overflow-anchor"), settleMs);
      return () => {
        window.cancelAnimationFrame(raf);
        window.clearTimeout(release);
        scrollEl.style.removeProperty("overflow-anchor");
      };
    }

    if (!savedAnchor) {
      restoredAnchorPaperIdRef.current = paper.id;
      onReadingProgressChange(0);
      return;
    }

    const raf = window.requestAnimationFrame(() => {
      if (userScrolledPaperIdRef.current === paper.id) return;
      const el = findCanvasBlock(canvasEl, visibleAnchor || savedAnchor);
      if (!el) return;
      suppressSaveUntilRef.current = Date.now() + 900;
      el.scrollIntoView({ behavior: visibleAnchor ? "instant" : scrollBehaviorPref(), block: "start" });
      restoredAnchorPaperIdRef.current = paper.id;
      if (visibleAnchor) {
        latestScrollTopRef.current = scrollEl.scrollTop;
        const maxScroll = Math.max(1, scrollEl.scrollHeight - scrollEl.clientHeight);
        onReadingProgressChange(Math.max(0, Math.min(1, Number((scrollEl.scrollTop / maxScroll).toFixed(4)))));
      } else {
        onReadingProgressChange(progress ?? 0);
      }
    });
    return () => window.cancelAnimationFrame(raf);
  }, [
    paper.id,
    present,
    hasBlocks,
    blocks.length,
    hasJumpRequest,
    onReadingProgressChange,
    onScrolledChange,
  ]);

  // Smooth scroll reading-progress tracker + immediate sessionStorage memory + debounced DB persistence
  useLayoutEffect(() => {
    const scrollEl = scrollRef.current;
    const canvasEl = canvasRef.current;
    if (!present || !scrollEl || !canvasEl || !hasBlocks) return;

    let rafId = 0;
    let saveTimer: number | null = null;
    let pendingProgress: number | null = null;

    const findTopVisibleBlockId = (): string | null => {
      const rootTop = scrollEl.getBoundingClientRect().top + 28;
      const blockEls = canvasEl.querySelectorAll("[data-block-id]");
      let bestId: string | null = null;
      for (let i = 0; i < blockEls.length; i += 1) {
        const el = blockEls[i] as HTMLElement;
        const rect = el.getBoundingClientRect();
        if (rect.bottom >= rootTop) {
          bestId = el.getAttribute("data-block-id");
          break;
        }
      }
      return bestId;
    };

    const scrollRatio = (top: number) => {
      const maxScroll = Math.max(1, scrollEl.scrollHeight - scrollEl.clientHeight);
      return Math.max(0, Math.min(1, Number((top / maxScroll).toFixed(4))));
    };

    const persistPosition = () => {
      if (saveTimer !== null) window.clearTimeout(saveTimer);
      saveTimer = null;
      if (pendingProgress === null) return;
      const progress = pendingProgress;
      pendingProgress = null;
      const anchor = canvasEl.isConnected ? findTopVisibleBlockId() : lastSavedAnchorRef.current;
      const status = effectiveReadingStatus(progress, lastSavedStatusRef.current);
      const delta = Math.abs(progress - lastSavedProgressRef.current);
      if (status !== lastSavedStatusRef.current || delta >= 0.015 || (anchor && anchor !== lastSavedAnchorRef.current)) {
        lastSavedStatusRef.current = status;
        lastSavedProgressRef.current = progress;
        lastSavedAnchorRef.current = anchor;
        onPersistReadingPosition(paper.id, progress, anchor);
      }
    };

    const handleScrollFrame = () => {
      rafId = 0;
      if (!scrollEl.isConnected || scrollEl.clientHeight === 0) return;
      const top = scrollEl.scrollTop;
      latestScrollTopRef.current = top;
      const nextScrolled = top >= 72;
      if (prevScrolledRef.current !== nextScrolled) {
        prevScrolledRef.current = nextScrolled;
        onScrolledChange?.(nextScrolled);
      }
      const clamped = scrollRatio(top);
      onReadingProgressChange(clamped);

      if (Date.now() < suppressSaveUntilRef.current) return;

      // Immediately persist exact scrollTop in memory + sessionStorage (no 1200ms loss!)
      saveHtmlScroll(paper.id, top);

      pendingProgress = clamped;
      if (effectiveReadingStatus(clamped, lastSavedStatusRef.current) !== lastSavedStatusRef.current) {
        persistPosition();
      } else {
        if (saveTimer !== null) window.clearTimeout(saveTimer);
        saveTimer = window.setTimeout(persistPosition, 1200);
      }
    };

    const onScroll = () => {
      if (hoverTimerRef.current !== null) {
        window.clearTimeout(hoverTimerRef.current);
        hoverTimerRef.current = null;
      }
      if (scrollEl.isConnected && scrollEl.clientHeight > 0) {
        latestScrollTopRef.current = scrollEl.scrollTop;
      }
      if (!rafId) rafId = window.requestAnimationFrame(handleScrollFrame);
    };

    scrollEl.addEventListener("scroll", onScroll, { passive: true });
    return () => {
      // AnimatePresence keeps the DOM mounted during exit. Flush at the start of that exit.
      scrollEl.removeEventListener("scroll", onScroll);
      if (rafId) {
        window.cancelAnimationFrame(rafId);
        if (scrollEl.clientHeight > 0 && Date.now() >= suppressSaveUntilRef.current) {
          pendingProgress = scrollRatio(scrollEl.scrollTop);
        }
      }
      persistPosition();
      if ((restoredAnchorPaperIdRef.current === paper.id || userScrolledPaperIdRef.current === paper.id) &&
          latestScrollTopRef.current !== null) {
        saveHtmlScroll(paper.id, latestScrollTopRef.current);
      }
    };
  }, [
    paper.id,
    present,
    hasBlocks,
    onReadingProgressChange,
    onScrolledChange,
    onPersistReadingPosition,
  ]);

  // Use the same anchors as TOC clicks, including recovered non-heading blocks.
  useEffect(() => {
    const scrollEl = scrollRef.current;
    const canvasEl = canvasRef.current;
    if (!scrollEl || !canvasEl || !hasBlocks) return;

    const targets: { element: HTMLElement; sectionId: string }[] = [];
    const pending = new Map(tocSectionsByBlockId);
    // Take the first match: bilingual blocks repeat the wrapper's ID on their language panes.
    for (const element of canvasEl.querySelectorAll<HTMLElement>("[data-block-id]")) {
      const blockId = element.dataset.blockId ?? "";
      const sectionId = pending.get(blockId);
      if (sectionId) {
        targets.push({ element, sectionId });
        pending.delete(blockId);
      }
      if (pending.size === 0) break;
    }

    let frame = 0;
    let active: string | null | undefined;
    const update = () => {
      frame = 0;
      const viewport = scrollEl.getBoundingClientRect();
      const atEnd = scrollEl.scrollTop + scrollEl.clientHeight >= scrollEl.scrollHeight - 1;
      const probe = atEnd ? viewport.bottom : viewport.top + tocReadingOffset(viewport.height);
      // Find the last anchor above the reading line, including after fast jumps.
      let lo = 0;
      let hi = targets.length;
      if (scrollEl.scrollTop >= 40) {
        while (lo < hi) {
          const mid = (lo + hi) >>> 1;
          if (targets[mid]!.element.getBoundingClientRect().top <= probe) lo = mid + 1;
          else hi = mid;
        }
      }
      const section = targets[lo - 1]?.sectionId ?? initialTocSectionId;
      if (section !== active) {
        active = section;
        onActiveSectionChange(section);
      }
    };
    const schedule = () => {
      if (!frame) frame = window.requestAnimationFrame(update);
    };
    scrollEl.addEventListener("scroll", schedule, { passive: true });
    const observer = new ResizeObserver(schedule);
    observer.observe(canvasEl);
    observer.observe(scrollEl);
    schedule();
    return () => {
      scrollEl.removeEventListener("scroll", schedule);
      observer.disconnect();
      if (frame) window.cancelAnimationFrame(frame);
    };
  }, [bodyGroups, hasBlocks, hasStructuredAuthors, initialTocSectionId, onActiveSectionChange, tocSectionsByBlockId]);

  // Notify parent when full-size figure/table Lightbox opens/closes to block global shortcuts cleanly
  useEffect(() => {
    onVisualLightboxOpenChange(Boolean(visualLightbox));
    return () => onVisualLightboxOpenChange(false);
  }, [visualLightbox, onVisualLightboxOpenChange]);

  // Capture-phase single-layer ESC handler for figure/table Lightbox
  useEffect(() => {
    if (!visualLightbox) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !document.querySelector("dialog[open]")) {
        e.preventDefault();
        e.stopImmediatePropagation();
        setVisualLightbox(null);
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [visualLightbox]);

  const hasFloatingOverlay = Boolean(refPopover || formulaBar || selectionBar);
  useEffect(() => {
    if (!hasFloatingOverlay) return;
    const dismissBars = () => {
      setFormulaBar(null);
      setSelectionBar(null);
    };
    const onPointerDown = (event: PointerEvent) => {
      if (!(event.target instanceof Node)) return;
      const target = event.target;
      if (!formulaBarRef.current?.contains(target)) setFormulaBar(null);
      if (!selectionBarRef.current?.contains(target)) setSelectionBar(null);
      if (refPopover?.locked && !refPopoverElRef.current?.contains(target) &&
          !refPopover.anchorElement.contains(target)) {
        setRefPopover(null);
      }
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented || event.isComposing ||
          document.querySelector("dialog[open], .pf-modal-backdrop")) return;
      event.preventDefault();
      dismissRefPopover();
      dismissBars();
    };
    const scrollEl = scrollRef.current;
    scrollEl?.addEventListener("scroll", dismissBars, { passive: true });
    document.addEventListener("pointerdown", onPointerDown, true);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      scrollEl?.removeEventListener("scroll", dismissBars);
      document.removeEventListener("pointerdown", onPointerDown, true);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [hasFloatingOverlay, refPopover, dismissRefPopover]);

  useLayoutEffect(() => {
    const bar = selectionBarRef.current;
    if (!selectionBar || !bar) return;
    const place = () => {
      const halfWidth = bar.offsetWidth / 2;
      const min = 12 + halfWidth;
      const max = window.innerWidth - min;
      bar.style.left = `${Math.max(min, Math.min(max, selectionBar.x))}px`;
    };
    place();
    const observer = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(place);
    observer?.observe(bar);
    window.addEventListener("resize", place);
    return () => {
      observer?.disconnect();
      window.removeEventListener("resize", place);
    };
  }, [selectionBar]);

  // Real-measured clamping & smart above/below flipping for floating RefPopover
  useLayoutEffect(() => {
    if (!refPopover) {
      setRefPopoverPos(null);
      return;
    }

    const scrollEl = scrollRef.current;
    const measureAndPlace = () => {
      const popEl = refPopoverElRef.current;
      const margin = 12;
      const gap = 8;
      const vw = window.innerWidth;
      const vh = window.innerHeight;
      const anchor = refPopover.anchorElement.getBoundingClientRect();
      const bounds = scrollEl?.getBoundingClientRect();
      if (!refPopover.anchorElement.isConnected ||
          anchor.bottom <= Math.max(0, bounds?.top ?? 0) || anchor.top >= Math.min(vh, bounds?.bottom ?? vh) ||
          anchor.right <= Math.max(0, bounds?.left ?? 0) || anchor.left >= Math.min(vw, bounds?.right ?? vw)) {
        setRefPopover(null);
        return;
      }

      const topSafe = Math.max(margin, Math.round((bounds?.top ?? 0) + 64));
      const spineReserve = (bounds?.width ?? vw) >= 820 ? 52 : margin;
      const rightSafe = Math.max(margin, Math.round((bounds ? vw - bounds.right : 0) + spineReserve));
      const leftSafe = Math.max(margin, Math.round((bounds?.left ?? 0) + margin));
      const availW = Math.max(200, vw - leftSafe - rightSafe);

      const capMax = Math.min(440, Math.max(120, vh - topSafe - margin));
      const measuredW = Math.min(
        popEl ? popEl.offsetWidth : Math.min(560, availW),
        availW,
      );
      const left = Math.max(leftSafe, Math.min(anchor.left, vw - measuredW - rightSafe));

      const headEl = popEl?.querySelector(".pf-ref-popover-head") as HTMLElement | null;
      const bodyEl = popEl?.querySelector(".pf-ref-popover-body") as HTMLElement | null;
      const naturalH =
        headEl && bodyEl
          ? headEl.offsetHeight + bodyEl.scrollHeight + 4
          : popEl?.offsetHeight || 240;
      const desiredH = Math.min(naturalH, capMax);

      const spaceBelow = Math.max(0, vh - anchor.bottom - gap - margin);
      const spaceAbove = Math.max(0, anchor.top - gap - topSafe);

      let maxHeight: number;
      let top: number;
      const placement = spaceBelow >= desiredH || spaceBelow >= spaceAbove ? "below" : "above";

      if (placement === "below") {
        if (spaceBelow >= 110) {
          maxHeight = Math.floor(Math.min(capMax, spaceBelow));
          const renderedH = Math.min(desiredH, maxHeight);
          top = Math.max(topSafe, Math.min(anchor.bottom + gap, vh - renderedH - margin));
        } else {
          maxHeight = Math.floor(capMax);
          const renderedH = Math.min(desiredH, maxHeight);
          top = Math.max(topSafe, vh - renderedH - margin);
        }
      } else if (spaceAbove >= 110) {
        maxHeight = Math.floor(Math.min(capMax, spaceAbove));
        const renderedH = Math.min(desiredH, maxHeight);
        top = Math.max(topSafe, anchor.top - gap - renderedH);
      } else {
        maxHeight = Math.floor(capMax);
        top = topSafe;
      }

      const next = { left: Math.round(left), top: Math.round(top), maxHeight, placement } as const;
      setRefPopoverPos((prev) =>
        prev &&
        prev.left === next.left &&
        prev.top === next.top &&
        prev.maxHeight === next.maxHeight &&
        prev.placement === next.placement
          ? prev
          : next,
      );
    };

    measureAndPlace();
    if (refPopover.focusOnOpen) refPopoverElRef.current?.querySelector("button")?.focus({ preventScroll: true });

    const onScroll = () => {
      if (refPopover.locked) measureAndPlace();
      else setRefPopover(null);
    };
    window.addEventListener("resize", measureAndPlace);
    scrollEl?.addEventListener("scroll", onScroll, { passive: true });

    let ro: ResizeObserver | null = null;
    if (typeof ResizeObserver !== "undefined" && refPopoverElRef.current) {
      ro = new ResizeObserver(measureAndPlace);
      ro.observe(refPopoverElRef.current);
    }

    return () => {
      window.removeEventListener("resize", measureAndPlace);
      scrollEl?.removeEventListener("scroll", onScroll);
      ro?.disconnect();
    };
  }, [refPopover]);

  // Interaction 1: In-Line Reference Popovers
  const openRefPopoverForAnchor = useCallback((
    anchor: HTMLAnchorElement, lock: boolean, focusOnOpen = false, reference = anchor,
  ) => {
    const canvasEl = canvasRef.current;
    if (!canvasEl?.contains(anchor)) return;
    const href = reference.getAttribute("href");
    if (!href || !href.startsWith("#")) return;
    const anchorText = reference.textContent ?? "";
    const footnote = footnoteIndex.resolve(href);
    const resolved = footnote ? null : resolveAnchorTarget(canvasEl, href, anchorText);
    if (!footnote && !resolved) return;
    cancelRefDismiss();

    const rect = anchor.getBoundingClientRect();
    const bounds = scrollRef.current?.getBoundingClientRect();
    const margin = 12;
    const gap = 8;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const topSafe = Math.max(margin, Math.round((bounds?.top ?? 0) + 64));
    const spineReserve = (bounds?.width ?? vw) >= 820 ? 52 : margin;
    const rightSafe = Math.max(margin, Math.round((bounds ? vw - bounds.right : 0) + spineReserve));
    const leftSafe = Math.max(margin, Math.round((bounds?.left ?? 0) + margin));
    const availW = Math.max(200, vw - leftSafe - rightSafe);
    const popWidth = Math.min(560, availW);
    const left = Math.max(leftSafe, Math.min(rect.left, vw - popWidth - rightSafe));
    const spaceBelow = Math.max(0, vh - rect.bottom - gap - margin);
    const spaceAbove = Math.max(0, rect.top - gap - topSafe);
    const capMax = Math.min(440, Math.max(120, vh - topSafe - margin));
    const preferBelow = spaceBelow >= spaceAbove;
    const maxHeight = Math.floor(
      Math.min(capMax, Math.max(120, preferBelow ? spaceBelow : spaceAbove)),
    );
    const top = preferBelow
      ? Math.max(topSafe, Math.min(rect.bottom + gap, vh - maxHeight - margin))
      : Math.max(topSafe, rect.top - gap - maxHeight);

    const targetElement = resolved?.element ?? null;
    const blockEl = targetElement?.closest<HTMLElement>(".pf-block[data-block-id]") ??
      targetElement?.closest<HTMLElement>("[data-block-id]");
    const targetBlockId = footnote?.block_id ?? blockEl?.getAttribute("data-block-id") ?? null;
    const origId =
      targetElement?.getAttribute("id")?.trim() ||
      targetElement?.getAttribute("data-dom-id")?.trim() ||
      null;
    const targetBlock = targetBlockId ? blockMap.get(targetBlockId) : null;
    const blockDomId = targetBlock?.dom_attrs?.id?.trim() || null;
    const pinKey =
      targetBlockId && (!origId || origId === blockDomId)
        ? `block:${targetBlockId}`
        : `ref:${targetBlockId ?? "none"}:${origId || resolved?.label}`;

    const sectionPreview = resolved?.kind === "ref" && targetBlock?.kind === "heading"
      ? collectSectionPreview(blocks, targetBlock) : undefined;
    const citation = resolved?.kind === "citation" ? parseCitation(resolved.element, anchorText) : undefined;
    const headingText = sectionPreview && targetBlock ? previewBlockText(targetBlock) : "";
    const appendixNumber = /^(?:Appendix\s+|附录\s*)/i.test(anchorText.trim()) ? splitSectionLabel(anchorText).number : "";
    const sectionLabel = appendixNumber && headingText.startsWith(`${appendixNumber} `) ? `Appendix ${headingText}` : headingText;
    const sectionNumber = sectionLabel && (splitSectionLabel(sectionLabel).number || appendixNumber);
    const previewElement = targetElement?.matches(".pf-block")
      ? targetElement.querySelector<HTMLElement>(":scope > .pf-block-text") ?? targetElement
      : targetElement;
    const sanitizedHtml = !previewElement || sectionPreview || citation?.title ? "" : cloneNodeSanitizedHtml(
      previewElement,
      `pf_pop_${Date.now().toString(36)}`,
      citation ? "citation" : "external",
    ) + (resolved?.caption ? `<p>${escapeHtml(resolved.caption)}</p>` : "");

    const next: RefPopoverState = {
      x: Math.round(left),
      y: Math.round(top),
      maxHeight,
      placement: preferBelow ? "below" : "above",
      anchorRect: {
        left: rect.left,
        top: rect.top,
        bottom: rect.bottom,
        width: rect.width,
      },
      anchorElement: anchor,
      label: sectionLabel || resolved?.label || REF_LABELS.footnote,
      kind: sectionPreview ? "section" : resolved?.kind ?? "footnote",
      index: sectionNumber ? `§${sectionNumber}` : citation?.index ?? resolved?.index,
      citation,
      sanitizedHtml,
      sectionPreview,
      footnoteReference: footnote ? { href, text: anchorText } : undefined,
      targetElement: sectionPreview && blockEl ? blockEl : targetElement,
      targetBlockId,
      pinKey,
      locked: lock,
      focusOnOpen,
    };
    setRefPopover((current) => !lock && current?.locked ? current : next);
  }, [blockMap, blocks, cancelRefDismiss, footnoteIndex]);

  const jumpToReference = () => {
    const canvas = canvasRef.current;
    if (!refPopover || !canvas) return;
    const { targetBlockId, kind, anchorRect } = refPopover;
    const targetElement = popoverFootnote ? findCanvasBlock(canvas, popoverFootnote.block_id) : refPopover.targetElement;
    if (!targetElement || !canvas.contains(targetElement)) {
      dismissRefPopover();
      return;
    }
    const scrollEl = scrollRef.current;
    const distant = Math.abs(targetElement.getBoundingClientRect().top - anchorRect.top) > window.innerHeight * 2;
    const canCorrect = kind === "citation" && scrollEl && "onscrollend" in scrollEl;
    const behavior = distant && !canCorrect ? "instant" : scrollBehaviorPref();
    const alignment = { block: "center", inline: "nearest" } as const;

    referenceJumpRef.current?.abort();
    if (distant && canCorrect && behavior === "smooth") {
      const controller = new AbortController();
      referenceJumpRef.current = controller;
      // Lazy figures can move the bibliography while a long smooth scroll is in flight.
      scrollEl.addEventListener("scrollend", () => {
        if (!scrollEl.contains(targetElement)) return;
        const viewport = scrollEl.getBoundingClientRect();
        const target = targetElement.getBoundingClientRect();
        if (target.bottom <= viewport.top || target.top >= viewport.bottom) {
          targetElement.scrollIntoView({ ...alignment, behavior: "instant" });
        }
      }, { once: true, signal: controller.signal });
      window.setTimeout(() => controller.abort(), 1800);
    }
    targetElement.scrollIntoView({ ...alignment, behavior });
    if (targetBlockId) flashBlock(targetBlockId);
    setRefPopover(null);
  };

  const handleCanvasMouseOver = useCallback(
    (e: React.MouseEvent) => {
      const target = e.target as HTMLElement | null;
      const anchor = target?.closest('a[href^="#"]') as HTMLAnchorElement | null;
      if (!anchor) return;
      if (e.relatedTarget instanceof Node && anchor.contains(e.relatedTarget)) return;
      cancelRefDismiss();
      if (hoverTimerRef.current) window.clearTimeout(hoverTimerRef.current);
      hoverTimerRef.current = window.setTimeout(() => {
        hoverTimerRef.current = null;
        openRefPopoverForAnchor(anchor, false);
      }, 220);
    },
    [openRefPopoverForAnchor, cancelRefDismiss],
  );

  const handleCanvasMouseOut = useCallback((e: React.MouseEvent) => {
    const target = e.target as HTMLElement | null;
    const anchor = target?.closest<HTMLAnchorElement>('a[href^="#"]');
    if (!anchor || (e.relatedTarget instanceof Node && anchor.contains(e.relatedTarget))) return;
    if (hoverTimerRef.current) {
      window.clearTimeout(hoverTimerRef.current);
      hoverTimerRef.current = null;
    }
    if (!(e.relatedTarget instanceof Node && refPopoverElRef.current?.contains(e.relatedTarget))) {
      scheduleRefDismiss(anchor);
    }
  }, [scheduleRefDismiss]);

  const handleCanvasClick = useCallback(
    (e: React.MouseEvent) => {
      const target = e.target as HTMLElement | null;
      if (!target) return;
      if (target.closest(".pf-inline-card")) return;

      const sel = window.getSelection();
      if (sel && !sel.isCollapsed && sel.toString().trim().length > 0) return;

      const anchor = target.closest('a[href^="#"]') as HTMLAnchorElement | null;
      if (anchor) {
        e.preventDefault();
        setFormulaBar(null);
        if (hoverTimerRef.current) window.clearTimeout(hoverTimerRef.current);
        hoverTimerRef.current = null;
        openRefPopoverForAnchor(anchor, true, e.detail === 0);
        return;
      }

      const cropImg = target.closest("img.pf-pdf-crop-img") as HTMLImageElement | null;
      if (cropImg && canvasRef.current?.contains(cropImg)) {
        const src = cropImg.getAttribute("src") || cropImg.src;
        if (src) {
          e.stopPropagation();
          const blockEl = cropImg.closest("[data-block-id]") as HTMLElement | null;
          const blockId = blockEl?.getAttribute("data-block-id") ?? null;
          const block = blockId ? blockMap.get(blockId) : null;
          const visualInfo = block ? detectPinnableVisual(block) : null;
          const label =
            visualInfo?.label ||
            cropImg.getAttribute("alt")?.trim().slice(0, 64) ||
            "图表预览";
          setRefPopover(null);
          setFormulaBar(null);
          setSelectionBar(null);
          setVisualLightbox({
            src,
            alt: cropImg.alt || label,
            label,
          });
          return;
        }
      }

      const mathTarget = target.closest(
        "math, .pf-math, .ltx_equation, .ltx_equationgroup, .ltx_Math",
      ) as HTMLElement | null;
      if (mathTarget && canvasRef.current?.contains(mathTarget)) {
        e.stopPropagation();
        const blockEl = mathTarget.closest("[data-block-id]") as HTMLElement | null;
        const blockId = blockEl?.getAttribute("data-block-id") ?? null;
        const block = blockId ? blockMap.get(blockId) : null;
        const latex = extractLatexFromElement(mathTarget, block);
        if (latex) {
          const rect = mathTarget.getBoundingClientRect();
          setRefPopover(null);
          setSelectionBar(null);
          setFormulaBar({
            x: Math.max(150, Math.min(rect.left + rect.width / 2, window.innerWidth - 170)),
            y: Math.max(58, rect.top - 8),
            latex,
            blockId,
            surroundingText: block?.en_plain || block?.en_text || "",
          });
          return;
        }
      }

      setFormulaBar(null);
      setRefPopover((prev) => (prev ? null : prev));
    },
    [blockMap, openRefPopoverForAnchor],
  );

  const handleCanvasMouseUp = useCallback(() => {
    const canvasEl = canvasRef.current;
    if (!canvasEl) return;
    window.clearTimeout(selectionTimerRef.current);
    selectionTimerRef.current = window.setTimeout(() => {
      selectionTimerRef.current = undefined;
      const sel = window.getSelection();
      if (!sel || sel.isCollapsed) {
        setSelectionBar((prev) => (prev?.noteOpen ? prev : null));
        return;
      }
      const anchor = extractSelectionAnchor(sel, canvasEl);
      if (!anchor || anchor.selectedText.length < 1) {
        setSelectionBar(null);
        return;
      }
      setFormulaBar(null);
      setSelectionBar({
        x: anchor.rect.left + anchor.rect.width / 2,
        y: Math.max(58, anchor.rect.top - 10),
        blockId: anchor.blockId,
        targetLang: anchor.targetLang,
        startOffset: anchor.startOffset,
        endOffset: anchor.endOffset,
        selectedText: anchor.selectedText,
        prefix: anchor.prefix,
        suffix: anchor.suffix,
        noteOpen: false,
        noteColor: "yellow",
        noteText: "",
      });
    }, 10);
  }, []);

  const handlePinBlock = useCallback(
    (block: PaperBlock) => {
      const canvasEl = canvasRef.current;
      const visualInfo = detectPinnableVisual(block);
      let sanitizedHtml = "";
      if (canvasEl) {
        const el = canvasEl.querySelector(
          `[data-block-id="${CSS.escape(block.block_id)}"]`,
        ) as HTMLElement | null;
        if (el) {
          const innerVisual = (el.querySelector(
            "figure.pf-pdf-visual, figure, .ltx_figure, .ltx_table, table:not(.ltx_eqn_table)",
          ) ??
            el.querySelector(".pf-block-text") ??
            el) as HTMLElement;
          sanitizedHtml = cloneNodeSanitizedHtml(
            innerVisual,
            `pf_pin_${block.block_id}_${Date.now().toString(36)}`,
          );
        }
      }
      if (!sanitizedHtml) {
        const tmp = document.createElement("div");
        tmp.innerHTML = sanitizePaperHtml(block.en_html);
        sanitizedHtml = cloneNodeSanitizedHtml(
          tmp,
          `pf_pin_${block.block_id}_${Date.now().toString(36)}`,
        );
      }

      onTogglePinVisual({
        id: `pin_${paper.id}_${block.block_id}`,
        pinKey: `block:${block.block_id}`,
        paperId: paper.id,
        blockId: block.block_id,
        label: visualInfo.label || "图表",
        kind: (numberedCaption(visualInfo.label)?.table ?? isTableVisualBlock(block)) ? "table" : "figure",
        sanitizedHtml,
        pinnedAt: Date.now(),
      });
    },
    [paper.id, onTogglePinVisual],
  );

  const handleAskBlock = useCallback(
    (block: PaperBlock) => {
      const preferredText =
        (block.active_zh_version === "polished" ? block.polished_zh : null) ||
        block.draft_zh ||
        block.en_plain;
      onAskSelection({
        blockId: block.block_id,
        selectedText: preferredText.trim(),
        scope: "block",
      });
    },
    [onAskSelection],
  );

  const commitHighlight = async (color: AnnotationColor, noteMd: string) => {
    if (!selectionBar) return;
    const block = blockMap.get(selectionBar.blockId);
    const created = await onCreateAnnotation({
      block_id: selectionBar.blockId,
      target_lang: selectionBar.targetLang,
      text_version: block?.version ?? 1,
      start_offset: selectionBar.startOffset,
      end_offset: selectionBar.endOffset,
      selected_text: selectionBar.selectedText,
      prefix: selectionBar.prefix,
      suffix: selectionBar.suffix,
      color,
      note_md: noteMd,
    });
    if (created) {
      window.getSelection()?.removeAllRanges();
      setSelectionBar(null);
    }
  };

  const visibleFocusItems = useMemo(() => focusFilter === "all" ? focusItemsByBlockId :
    new Map(Array.from(focusItemsByBlockId).filter(([, item]) => item.category === focusFilter)),
  [focusFilter, focusItemsByBlockId]);
  const focusVisualActive = focusActive && visibleFocusItems.size > 0;

  const date = frontMatter?.date.trim() ?? "";
  const hasStructuredFrontMatter = Boolean(frontMatter && (
    frontMatter.authors.length || frontMatter.affiliations.length || frontMatter.links.length ||
    subtitle || frontMatter.notes.length || date
  ));
  const mastheadCentered = (layoutHints?.masthead_style ?? "centered_academic") !== "editorial_left";
  const mastheadHasRules = (layoutHints?.has_title_rules ?? true) !== false;

  const year = paper.year ? String(paper.year) : "";
  const dateIncludesYear = year && new RegExp(`\\b${year}\\b`).test(date);
  const arxivLabel = paper.arxiv_id
    ? `arXiv:${paper.arxiv_id}${paper.arxiv_version ? ` ${paper.arxiv_version}` : ""}`
    : "";
  const eyebrow = [
    /\btechnical report\b/i.test(paper.title) ? "TECHNICAL REPORT"
      : paper.venue || (paper.arxiv_id ? "RESEARCH PREPRINT" : "RESEARCH PAPER"),
    hasStructuredFrontMatter ? arxivLabel.toUpperCase() : paper.arxiv_id && `ARXIV:${paper.arxiv_id}`,
    dateIncludesYear ? "" : year,
    date,
  ].filter(Boolean).join(" · ");
  const metaParts: string[] = [];
  if (!hasStructuredFrontMatter) {
    if (arxivLabel) metaParts.push(arxivLabel);
    if (year) metaParts.push(year);
    if (paper.venue) metaParts.push(paper.venue);
  }

  const visibleTags = tagsExpanded ? paper.tags : paper.tags.slice(0, 4);
  const hiddenTagCount = Math.max(0, paper.tags.length - 4);

  const renderBlockItem = (
    block: PaperBlock,
    opts?: {
      inExhibit?: boolean; inCallout?: boolean; inGridGroup?: boolean; stepNumber?: number;
      isFirstH1?: boolean; isAppendixDivider?: boolean;
    },
  ) => (
    <ReaderBlockItem
      key={block.block_id}
      block={block}
      tocSectionId={tocSectionsByBlockId.get(block.block_id)}
      formatZhHtml={formatZhInlineCode}
      annotationCount={annotationCounts.get(block.block_id) ?? 0}
      retranslating={retranslatingBlockIds.has(block.block_id)}
      flashed={flashedBlockId === block.block_id}
      isPinned={pinnedBlockIds.has(block.block_id)}
      focusActive={focusVisualActive}
      focusItem={visibleFocusItems.get(block.block_id) ?? null}
      focusCurrent={currentFocusBlockId === block.block_id}
      focusCounter={currentFocusBlockId === block.block_id ? focusCounter : ""}
      inlineEntry={inlineEntries[block.block_id] ?? null}
      editorialRole={blockRoles[block.block_id] ?? null}
      callout={opts?.inCallout ? null : calloutsByBlockId.get(block.block_id) ?? null}
      isCompact={compactBlockIds.has(block.block_id)}
      inExhibit={opts?.inExhibit || opts?.inCallout || false}
      inGridGroup={opts?.inGridGroup}
      stepNumber={opts?.stepNumber}
      marginNote={marginNotesByBlockId.get(block.block_id)}
      isFirstH1={opts?.isFirstH1 ?? false}
      isAppendixDivider={opts?.isAppendixDivider ?? false}
      onRetranslateBlock={onRetranslateBlock}
      onPinBlock={handlePinBlock}
      onAskBlock={handleAskBlock}
      onOpenInlineSuggest={onOpenInlineSuggest}
      onInlineAsk={onInlineAsk}
      onInlineRetry={onInlineRetry}
      onInlineSaveNote={onInlineSaveNote}
      onInlineToggleCollapse={onInlineToggleCollapse}
      onInlineClose={onInlineClose}
    />
  );

  return (
    <>
    <div ref={scrollRef} className="pf-reader-scroll">
      {showPaper && (
      <m.article
        key={paper.id}
        ref={canvasRef}
        initial={unveiling ? false : { opacity: 0 }}
        animate={unveiling ? undefined : { opacity: 1 }}
        transition={reducedMotion ? MOTION.reducedFade : MOTION.viewEnter}
        inert={unveiling}
        className={`paper-canvas${focusVisualActive ? " pf-focus-active" : ""}${unveiling ? " is-unveiling" : ""}`}
        onMouseOver={handleCanvasMouseOver}
        onMouseOut={handleCanvasMouseOut}
        onClick={handleCanvasClick}
        onMouseUp={handleCanvasMouseUp}
      >
        {/* Cohesive Academic Paper Masthead */}
        <header
          className={`pf-paper-masthead ${mastheadCentered ? "centered" : "editorial-left"} ${mastheadHasRules ? "with-rules" : ""}`}
        >
          <p className="pf-masthead-kicker pf-editorial-kicker">{eyebrow}</p>
          {emblemBlock && safeEmblemHtml && (
            <div
              className="pf-masthead-emblem"
              data-block-id={emblemBlock.block_id}
              dangerouslySetInnerHTML={{ __html: safeEmblemHtml }}
            />
          )}

          <div className="pf-masthead-title-frame">
            {titleBlock ? (
              <div
                className="pf-block-text pf-masthead-title-en"
                lang="en"
                data-block-id={titleBlock.block_id}
                data-lang="en"
                dangerouslySetInnerHTML={{ __html: safeTitleEnHtml }}
              />
            ) : (
              <h1 className="pf-masthead-title-en" lang="en">{paper.title || paper.input_raw}</h1>
            )}
            {subtitle && <p className="pf-masthead-subtitle" lang="en">{subtitle}</p>}
            {safeTitleZhHtml && (
              <div
                className="pf-block-text pf-masthead-title-zh"
                lang="zh-CN"
                data-block-id={titleBlock?.block_id}
                data-lang="zh"
                dangerouslySetInnerHTML={{ __html: safeTitleZhHtml }}
              />
            )}
          </div>

          {hasStructuredAuthors ? (
            <MastheadAuthors key={paper.id} authors={frontMatter.authors} />
          ) : safeAuthorHtmls.length > 0 ? (
            <div className="pf-masthead-authors">
              {safeAuthorHtmls.map((item) => (
                <div
                  key={item.blockId}
                  className="pf-masthead-author-block"
                  data-block-id={item.blockId}
                  dangerouslySetInnerHTML={{ __html: item.html }}
                />
              ))}
            </div>
          ) : (
            paper.authors.length > 0 && (
              <div className="pf-masthead-authors">{paper.authors.join(" · ")}</div>
            )
          )}

          {frontMatter && frontMatter.affiliations.length > 0 && (
            <div className="pf-masthead-affiliations" translate="no">
              {frontMatter.affiliations.map(({ id, name }, index) => (
                <span key={index}>{id && <sup>{id}</sup>}{name}</span>
              ))}
            </div>
          )}
          {mastheadNotes && mastheadNotes.length > 0 && (
            <div className="pf-masthead-notes" translate="no">
              {mastheadNotes.map((note, index) => <span key={index}>{note}</span>)}
            </div>
          )}
          {frontMatter && <MastheadResources links={frontMatter.links} />}
          {frontMatter && frontMatter.keywords.length > 0 && (
            <div className="pf-masthead-keywords">
              {frontMatter.keywords.map((keyword, index) => <span key={index}>{keyword}</span>)}
            </div>
          )}

          {(metaParts.length > 0 || paper.tags.length > 0) && (
            <div className="pf-masthead-meta">
              {metaParts.map((part, index) => <span key={index} className="pf-masthead-meta-text">{part}</span>)}
              {visibleTags.map((t) => <span key={t} className="pf-meta-pill">{displayTagLabel(t)}</span>)}
              {hiddenTagCount > 0 && (
                <button type="button" className="pf-meta-pill pf-meta-pill-toggle"
                  aria-expanded={tagsExpanded} onClick={() => setTagsExpanded((v) => !v)}>
                  {tagsExpanded ? "收起" : `+${hiddenTagCount}`}
                </button>
              )}
            </div>
          )}
        </header>

        {blocks.length === 0 ? (
          <div
            style={{
              textAlign: "center",
              padding: "64px 20px",
              color: "var(--pf-text-secondary)",
            }}
          >
            <div style={{ fontSize: 15, fontWeight: 600, marginBottom: 6 }}>
              {paper.active_mode !== "html" ? "此论文使用原版 PDF 排版阅读" : "暂无正文"}
            </div>
            <div style={{ fontSize: 13, color: "var(--pf-text-muted)" }}>
              {paper.has_origin_pdf && "可在 PDF 中阅读原文。"}
            </div>
          </div>
        ) : (
          bodyGroups.map((group) => {
            if (group.type === "abstract") {
              return (
                <section
                  key={group.key}
                  className="pf-abstract-box"
                  data-block-id={group.headingBlockId}
                  data-toc-heading-id={abstractTocSectionId ?? "abstract"}
                  data-section-id={abstractTocSectionId ?? "abstract"}
                  aria-label="论文摘要"
                >
                  <div className="pf-abstract-eyebrow">ABSTRACT · 摘要</div>
                  {group.blocks.map((b) => renderBlockItem(b))}
                </section>
              );
            }
            if (group.type === "exhibit") {
              const exhibitHasPinned = group.blocks.some((b) => pinnedBlockIds.has(b.block_id));
              const exhibitHasInline = group.blocks.some((b) => Boolean(inlineEntries[b.block_id]));
              return (
                <div
                  key={group.key}
                  className={`pf-exhibit-card ${group.isHero ? "pf-hero-figure" : ""} ${exhibitHasPinned ? "has-pinned" : ""} ${exhibitHasInline ? "has-inline" : ""}`}
                >
                  {group.blocks.map((b) => renderBlockItem(b, { inExhibit: true }))}
                </div>
              );
            }
            if (group.type === "callout") {
              return (
                <div key={group.key} className="pf-callout-card" data-callout-id={group.calloutId}>
                  {(group.titleBlock || group.calloutTitle) && (
                    <div className="pf-callout-header">
                      {group.titleBlock
                        ? renderBlockItem(group.titleBlock, { inCallout: true })
                        : group.calloutTitle}
                    </div>
                  )}
                  {group.bodyBlocks.length > 0 && (
                    <div className="pf-callout-body">
                      {group.bodyBlocks.map((block) => renderBlockItem(block, { inCallout: true }))}
                    </div>
                  )}
                </div>
              );
            }
            if (group.type === "layout") {
              return (
                <div key={group.key} className={`pf-layout-group pf-layout-group-${group.variant}`}>
                  {group.title && <div className="pf-layout-group-title">{group.title}</div>}
                  {group.blocks.map((block, index) => renderBlockItem(block, {
                    inGridGroup: group.variant === "grid",
                    stepNumber: group.variant === "steps" ? index + 1 : undefined,
                  }))}
                </div>
              );
            }
            return renderBlockItem(group.block, {
              isFirstH1: group.isFirstH1,
              isAppendixDivider: group.isAppendixDivider,
            });
          })
        )}
      </m.article>
      )}

      {!isPrimaryRunning && !ready && (
        <div className="pf-reader-waiting is-recoverable">
          <div role="status">
            {paper.pipeline_state === "interrupted" ? "论文准备已暂停" : "暂未能准备好这篇论文"}
            {paper.error_message && <p>{paper.error_message}</p>}
          </div>
          {(paper.pipeline_state === "failed" || paper.pipeline_state === "interrupted") && (
            <button type="button" className="pf-btn pf-btn-soft" onClick={onResumeJob}>
              {paper.pipeline_state === "failed" ? "重试" : "继续翻译"}
            </button>
          )}
        </div>
      )}

      {/* Floating Reference Preview Popover */}
      {createPortal(
        <AnimatePresence>
        {!showProcessing && ready && refPopover &&
        <PopoverSurface offsetY={(refPopoverPos?.placement ?? refPopover.placement) === "above" ? 5 : -5}
          ref={refPopoverElRef}
          data-ref-kind={refPopover.kind}
          data-placement={refPopoverPos?.placement ?? refPopover.placement}
          data-citation-numbered={refPopover.citation?.index ? "" : undefined}
          className="pf-ref-popover"
          role="dialog"
          aria-label={`${refPopover.label}${(refPopover.citation?.index ?? footnotePreview?.index) ? ` ${refIndex}` : ""}`}
          style={{
            left: refPopoverPos?.left ?? refPopover.x,
            top: refPopoverPos?.top ?? refPopover.y,
            maxHeight: refPopoverPos?.maxHeight ?? refPopover.maxHeight,
          }}
          onMouseEnter={cancelRefDismiss}
          onMouseLeave={(event) => {
            if (!(event.relatedTarget instanceof Node && refPopover.anchorElement.contains(event.relatedTarget))) {
              scheduleRefDismiss(refPopover.anchorElement);
            }
          }}
        >
          <div className="pf-ref-popover-head">
            <div className="pf-ref-popover-heading">
              {refIndex && <span className="pf-reading-index">{refIndex}</span>}
              <span className="pf-ref-popover-title" title={refPopover.label}>
                {refPopover.kind === "section"
                  ? splitSectionLabel(refPopover.label).title || REF_LABELS.section
                  : REF_LABELS[refPopover.kind]}
              </span>
            </div>
            <div className="pf-ref-popover-actions">
              {(refPopover.kind === "figure" ||
                refPopover.kind === "table" ||
                refPopover.kind === "equation") && (() => {
                const isRefPinned = pinnedKeys.has(refPopover.pinKey);
                return (
                  <button
                    type="button"
                    className={`pf-btn pf-btn-xs ${isRefPinned ? "pf-btn-soft" : ""}`}
                    aria-pressed={isRefPinned}
                    title={isRefPinned ? "点击取消钉住" : "钉住此图表以便对照阅读"}
                    onClick={() => {
                      const target = refPopover.targetElement;
                      if (!target || !canvasRef.current?.contains(target)) {
                        setRefPopover(null);
                        return;
                      }
                      onTogglePinVisual({
                        id: `pin_${paper.id}_${refPopover.pinKey}`,
                        pinKey: refPopover.pinKey,
                        paperId: paper.id,
                        blockId: refPopover.targetBlockId,
                        label: refPopover.label,
                        kind:
                          refPopover.kind === "table"
                            ? "table"
                            : refPopover.kind === "equation"
                              ? "equation"
                              : "figure",
                        sanitizedHtml: cloneNodeSanitizedHtml(
                          target,
                          `pf_pin_ref_${Date.now().toString(36)}`,
                        ),
                        pinnedAt: Date.now(),
                      });
                      setRefPopover(null);
                    }}
                  >
                    <Pin size={11} fill={isRefPinned ? "currentColor" : "none"} />
                    <span>{isRefPinned ? "已钉住" : "钉住"}</span>
                  </button>
                );
              })()}
              {canJumpToReference && (
                <button type="button" className="pf-btn pf-btn-xs" onClick={jumpToReference}>
                  <CornerDownRight size={11} />
                  <span>定位</span>
                </button>
              )}
              <button
                type="button"
                className="pf-icon-btn"
                onClick={dismissRefPopover}
                title="关闭预览"
                aria-label="关闭预览"
              >
                <X size={13} />
              </button>
            </div>
          </div>
          {refPopover.sectionPreview ? (
            <div className="pf-ref-popover-body pf-section-preview">
              {refPopover.sectionPreview.paragraphs.map((text, i) => <p key={i}>{text}</p>)}
              {refPopover.sectionPreview.subsections.length > 0 && (
                <ul aria-label="子章节">
                  {refPopover.sectionPreview.subsections.map((text, i) => <li key={i}>{text}</li>)}
                </ul>
              )}
              {!refPopover.sectionPreview.paragraphs.length && !refPopover.sectionPreview.subsections.length && (
                <p>本节暂无可预览的正文</p>
              )}
            </div>
          ) : footnotePreview ? (
            <div className="pf-ref-popover-body" onClick={(event) => {
              const link = event.target instanceof Element && event.target.closest<HTMLAnchorElement>('a[href^="#"]');
              if (link) {
                event.preventDefault();
                openRefPopoverForAnchor(refPopover.anchorElement, true, event.detail === 0, link);
              }
            }}>
              {footnotePreview.panes.map(({ lang, html }) => (
                <div key={lang} className="pf-ref-footnote-pane" lang={lang} dangerouslySetInnerHTML={{ __html: html }} />
              ))}
            </div>
          ) : refPopover.kind === "citation" && refPopover.citation ? (
            <CitationPreview key={citationKey(refPopover.citation)} citation={refPopover.citation}
              fallbackHtml={refPopover.sanitizedHtml} papers={papers} onIngestReference={onIngestReference}
              onOpenPaperInsight={(paperId) => {
                dismissRefPopover();
                onOpenPaperInsight(paperId);
              }} />
          ) : (
            <div className="pf-ref-popover-body" dangerouslySetInnerHTML={{ __html: refPopover.sanitizedHtml }} />
          )}
        </PopoverSurface>}
        </AnimatePresence>,
        document.body,
      )}

      {/* Formula Click Action Bar — In-Situ Primary + Copy + Right Assistant */}
      {createPortal(
        <AnimatePresence>
        {!showProcessing && ready && formulaBar &&
        <PopoverSurface offsetY={5}
          ref={formulaBarRef}
          className="pf-floating-bar"
          style={{ left: formulaBar.x, top: formulaBar.y }}
          onMouseDown={(e) => e.stopPropagation()}
        >
          <span
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: 4,
              fontSize: 11.5,
              color: "var(--pf-text-muted)",
              padding: "0 5px",
            }}
          >
            <Sigma size={12.5} />
            公式
          </span>
          {!isPublicMode() && <><button
            type="button"
            className="pf-btn pf-btn-primary pf-btn-xs"
            onClick={() => {
              if (formulaBar.blockId) {
                onOpenInlineFormula({
                  blockId: formulaBar.blockId,
                  latex: formulaBar.latex,
                });
              } else {
                onExplainFormula({
                  blockId: null,
                  latex: formulaBar.latex,
                  surroundingText: formulaBar.surroundingText,
                });
              }
              setFormulaBar(null);
            }}
          >
            <Sparkles size={11.5} />
            <span>就地解读</span>
          </button></>}
          <CopyFeedbackButton className="pf-btn pf-btn-xs" size={11.5} text={formulaBar.latex}
            onCopied={() => onToast("success", "已复制公式")} onCopyError={() => onToast("error", "复制失败")}>
            <span>{isPublicMode() ? "复制 LaTeX" : "复制公式"}</span>
          </CopyFeedbackButton>
          {!isPublicMode() && <><button
            type="button"
            className="pf-btn pf-btn-ghost pf-btn-xs"
            onClick={() => {
              onExplainFormula({
                blockId: formulaBar.blockId,
                latex: formulaBar.latex,
                surroundingText: formulaBar.surroundingText,
              });
              setFormulaBar(null);
            }}
          >
            <MessageSquare size={11.5} />
            <span>去右侧助手</span>
          </button></>}
          <button
            type="button"
            className="pf-icon-btn"
            style={{ height: 24, minWidth: 24 }}
            onClick={() => setFormulaBar(null)}
            aria-label="关闭公式工具栏"
          >
            <X size={12.5} />
          </button>
        </PopoverSurface>}
        </AnimatePresence>,
        document.body,
      )}

      {/* Selection Floating Action Bar — In-Situ Explain Primary */}
      {createPortal(
        <AnimatePresence>
        {!showProcessing && ready && selectionBar &&
        <PopoverSurface offsetY={5}
          ref={selectionBarRef}
          className="pf-floating-bar"
          style={{
            left: selectionBar.x,
            top: selectionBar.y,
            flexDirection: selectionBar.noteOpen ? "column" : "row",
            alignItems: selectionBar.noteOpen ? "stretch" : "center",
          }}
          onMouseDown={(e) => e.stopPropagation()}
        >
          <div className="pf-selection-actions">
            {!isPublicMode() && <><button
              type="button"
              className="pf-btn pf-btn-primary pf-btn-xs"
              onClick={() => {
                const block = blockMap.get(selectionBar.blockId);
                onOpenInlineSelection({
                  blockId: selectionBar.blockId,
                  selectedText: selectionBar.selectedText,
                  selectionAnchor: {
                    target_lang: selectionBar.targetLang,
                    text_version: block?.version ?? 1,
                    start_offset: selectionBar.startOffset,
                    end_offset: selectionBar.endOffset,
                    selected_text: selectionBar.selectedText,
                    prefix: selectionBar.prefix,
                    suffix: selectionBar.suffix,
                  },
                });
                window.getSelection()?.removeAllRanges();
                setSelectionBar(null);
              }}
            >
              <Sparkles size={11.5} />
              <span>就地解读</span>
            </button>

            <span className="pf-floating-divider" /></>}

            {HL_SWATCHES.map((sw) => (
              <button
                key={sw.color}
                type="button"
                className="pf-hl-swatch"
                style={{ background: sw.cssVar }}
                title={sw.label}
                aria-label={sw.label}
                onClick={() => void commitHighlight(sw.color, "")}
              />
            ))}

            <button
              type="button"
              className={`pf-icon-btn ${selectionBar.noteOpen ? "active" : ""}`}
              style={{ height: 24, minWidth: 24 }}
              title="高亮并写笔记"
              aria-label="高亮并写笔记"
              onClick={() =>
                setSelectionBar((prev) => (prev ? { ...prev, noteOpen: !prev.noteOpen } : null))
              }
            >
              <Highlighter size={12.5} />
            </button>

            {!isPublicMode() && <><span className="pf-floating-divider" />

            <button
              type="button"
              className="pf-btn pf-btn-ghost pf-btn-xs"
              onClick={() => {
                onAskSelection({
                  blockId: selectionBar.blockId,
                  selectedText: selectionBar.selectedText,
                  scope: "selection",
                });
                window.getSelection()?.removeAllRanges();
                setSelectionBar(null);
              }}
            >
              <MessageSquare size={11.5} />
              <span>问助手</span>
            </button>
            <button
              type="button"
              className="pf-btn pf-btn-ghost pf-btn-xs"
              onClick={() => {
                onRetranslateBlock(selectionBar.blockId);
                window.getSelection()?.removeAllRanges();
                setSelectionBar(null);
              }}
            >
              <RefreshCw size={11.5} />
              <span>重译</span>
            </button>
            <button
              type="button"
              className="pf-btn pf-btn-ghost pf-btn-xs"
              onClick={async () => {
                await onAddGlossaryTerm(selectionBar.selectedText);
                window.getSelection()?.removeAllRanges();
                setSelectionBar(null);
              }}
            >
              <BookPlus size={11.5} />
              <span>保留原文</span>
            </button></>}
            <CopyFeedbackButton className="pf-icon-btn" title="复制选中文字" aria-label="复制选中文字"
              text={selectionBar.selectedText} onCopied={() => onToast("success", "已复制选中文字")}
              onCopyError={() => onToast("error", "复制失败")} />
          </div>

          {selectionBar.noteOpen && (
            <div
              style={{
                marginTop: 7,
                paddingTop: 7,
                borderTop: "1px solid var(--pf-border-subtle)",
                width: 320,
                display: "flex",
                flexDirection: "column",
                gap: 7,
              }}
            >
              <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <span style={{ fontSize: 11.5, color: "var(--pf-text-muted)" }}>颜色：</span>
                {HL_SWATCHES.map((sw) => (
                  <button
                    key={sw.color}
                    type="button"
                    className="pf-hl-swatch"
                    style={{
                      background: sw.cssVar,
                      borderColor:
                        selectionBar.noteColor === sw.color
                          ? "var(--pf-text-primary)"
                          : "transparent",
                    }}
                    aria-label={sw.label}
                    onClick={() =>
                      setSelectionBar((prev) => (prev ? { ...prev, noteColor: sw.color } : null))
                    }
                  />
                ))}
              </div>
              <textarea
                className="pf-textarea"
                rows={2}
                placeholder="写下你的笔记…"
                value={selectionBar.noteText}
                onChange={(e) =>
                  setSelectionBar((prev) => (prev ? { ...prev, noteText: e.target.value } : null))
                }
                autoFocus
              />
              <div style={{ display: "flex", justifyContent: "flex-end", gap: 6 }}>
                <button
                  type="button"
                  className="pf-btn pf-btn-ghost pf-btn-xs"
                  onClick={() => setSelectionBar(null)}
                >
                  取消
                </button>
                <button
                  type="button"
                  className="pf-btn pf-btn-primary pf-btn-xs"
                  onClick={() => void commitHighlight(selectionBar.noteColor, selectionBar.noteText)}
                >
                  保存笔记
                </button>
              </div>
            </div>
          )}
        </PopoverSurface>}
        </AnimatePresence>,
        document.body,
      )}

      {/* Full-Size Frosted Lightbox for PDF-Cropped Figures & Tables */}
      {createPortal(
        <AnimatePresence>
        {!showProcessing && ready && visualLightbox && <ModalSurface
            className="pf-modal wide pf-visual-lightbox"
            onClick={() => setVisualLightbox(null)} role="dialog" aria-modal="true" aria-label={visualLightbox.label}
          >
              <div className="pf-modal-head">
                <h3
                  className="pf-modal-title"
                  style={{
                    minWidth: 0,
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                    whiteSpace: "nowrap",
                  }}
                >
                  {visualLightbox.label}
                </h3>
                <button
                  type="button"
                  className="pf-icon-btn"
                  onClick={() => setVisualLightbox(null)}
                  aria-label="关闭大图预览"
                >
                  <X size={15} />
                </button>
              </div>
              <div className="pf-modal-body pf-visual-lightbox-body">
                <div className="pf-visual-lightbox-stage">
                  <img
                    className="pf-visual-lightbox-img"
                    src={visualLightbox.src}
                    alt={visualLightbox.alt}
                  />
                </div>
              </div>
          </ModalSurface>}
        </AnimatePresence>,
        document.body,
      )}
    </div>
    {showProcessing && (
      <Suspense fallback={null}>
        <PaperProcessingCanvas
          key={`folio:${paper.id}`}
          seedKey={paper.id}
          title={paper.title_zh || paper.title || paper.input_raw}
          titleLang={paper.title_zh ? "zh-CN" : "en"}
          pct={unveiling ? 100 : (paperProgress?.pct ?? 0)}
          compactEta={paperProgress?.compactEta ?? ""}
          phase={unveiling ? "completing" : "processing"}
          onFinish={unveiling ? finishUnveil : undefined}
        />
      </Suspense>
    )}
    {!showProcessing && ready && visibleBlocks.length > 0 && <ManuscriptSpine scrollRef={scrollRef} canvasRef={canvasRef} toc={readerToc}
      blocks={visibleBlocks} focus={visibleFocusItems} annotations={annotations} onFocusPick={onFocusPick} />}
    </>
  );
});
