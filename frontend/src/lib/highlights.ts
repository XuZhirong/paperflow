import type { Annotation, AnnotationColor, AnnotationLang } from "../types/api";

const HIGHLIGHT_COLORS: AnnotationColor[] = ["yellow", "blue", "green", "pink", "purple"];

export function supportsCssHighlights(): boolean {
  return (
    typeof window !== "undefined" &&
    typeof CSS !== "undefined" &&
    Boolean(CSS.highlights) &&
    typeof Highlight !== "undefined"
  );
}

/**
 * Walk text nodes inside a block container to locate exact `[startOffset, endOffset]`
 * as a DOM Range. Never mutates the DOM and safely spans alongside `<math>` elements.
 */
function buildRangeFromOffsets(
  root: HTMLElement,
  startOffset: number,
  endOffset: number,
): Range | null {
  if (endOffset <= startOffset) return null;

  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  let pos = 0;
  let startNode: Text | null = null;
  let startLocal = 0;
  let endNode: Text | null = null;
  let endLocal = 0;

  let current = walker.nextNode() as Text | null;
  while (current) {
    const len = current.nodeValue?.length ?? 0;
    const nextPos = pos + len;

    if (!startNode && startOffset >= pos && startOffset < nextPos) {
      startNode = current;
      startLocal = startOffset - pos;
    }
    if (startNode && endOffset >= pos && endOffset <= nextPos) {
      endNode = current;
      endLocal = endOffset - pos;
      break;
    }

    pos = nextPos;
    current = walker.nextNode() as Text | null;
  }

  if (!startNode || !endNode) return null;
  try {
    const range = document.createRange();
    range.setStart(startNode, startLocal);
    range.setEnd(endNode, endLocal);
    return range;
  } catch {
    return null;
  }
}

/**
 * Fallback re-anchoring when text_version changed (e.g., after polish applied):
 * tries locating `prefix + selected_text + suffix` or `selected_text` in root textContent.
 */
function findAnnotationRange(
  root: HTMLElement,
  ann: Annotation,
  currentBlockVersion: number | undefined,
): Range | null {
  const fullText = root.textContent ?? "";
  if (!fullText) return null;

  // 1. Exact version + exact offset match
  if (
    (currentBlockVersion === undefined || ann.text_version === currentBlockVersion) &&
    ann.start_offset >= 0 &&
    ann.end_offset <= fullText.length
  ) {
    const slice = fullText.slice(ann.start_offset, ann.end_offset);
    if (!ann.selected_text || slice === ann.selected_text) {
      const exact = buildRangeFromOffsets(root, ann.start_offset, ann.end_offset);
      if (exact) return exact;
    }
  }

  // 2. Context re-anchoring via prefix + selected_text + suffix
  if (ann.selected_text) {
    const composite = `${ann.prefix}${ann.selected_text}${ann.suffix}`;
    if (composite.length > ann.selected_text.length) {
      const idx = fullText.indexOf(composite);
      if (idx !== -1) {
        const s = idx + ann.prefix.length;
        return buildRangeFromOffsets(root, s, s + ann.selected_text.length);
      }
    }
    const directIdx = fullText.indexOf(ann.selected_text);
    if (directIdx !== -1) {
      return buildRangeFromOffsets(root, directIdx, directIdx + ann.selected_text.length);
    }
  }

  return null;
}

function findAcrossBlocks(containers: HTMLElement[], ann: Annotation): Range | null {
  if (!ann.selected_text) return null;
  const terms = [
    ...(ann.prefix || ann.suffix ? [{ text: ann.prefix + ann.selected_text + ann.suffix, offset: ann.prefix.length }] : []),
    ...(ann.selected_text.length >= 16 ? [{ text: ann.selected_text, offset: 0 }] : []),
  ];
  for (const term of terms) {
    let hit: { root: HTMLElement; start: number } | null = null;
    let ambiguous = false;
    for (const root of containers) {
      const text = root.textContent ?? "";
      const index = text.indexOf(term.text);
      if (index === -1) continue;
      if (hit || text.indexOf(term.text, index + 1) !== -1) {
        ambiguous = true;
        break;
      }
      hit = { root, start: index + term.offset };
    }
    if (hit && !ambiguous) return buildRangeFromOffsets(hit.root, hit.start, hit.start + ann.selected_text.length);
  }
  return null;
}

/**
 * Compute character offsets + prefix/suffix for a DOM Selection inside a `.pf-block-text`.
 */
export function extractSelectionAnchor(
  selection: Selection,
  canvasEl: HTMLElement,
): {
  blockId: string;
  targetLang: AnnotationLang;
  startOffset: number;
  endOffset: number;
  selectedText: string;
  prefix: string;
  suffix: string;
  rect: DOMRect;
} | null {
  if (selection.isCollapsed || selection.rangeCount === 0) return null;
  const range = selection.getRangeAt(0);
  const selectedText = selection.toString().trim();
  if (!selectedText) return null;

  const anchorEl =
    range.commonAncestorContainer.nodeType === Node.ELEMENT_NODE
      ? (range.commonAncestorContainer as HTMLElement)
      : range.commonAncestorContainer.parentElement;

  const blockTextEl = anchorEl?.closest(
    ".pf-block-text[data-block-id][data-lang]",
  ) as HTMLElement | null;

  if (!blockTextEl || !canvasEl.contains(blockTextEl)) return null;

  const blockId = blockTextEl.getAttribute("data-block-id");
  const langAttr = blockTextEl.getAttribute("data-lang");
  if (!blockId || (langAttr !== "en" && langAttr !== "zh")) return null;

  // Measure offsets AFTER trimming leading/trailing whitespace so double-click selections match
  const preRange = document.createRange();
  preRange.selectNodeContents(blockTextEl);
  preRange.setEnd(range.startContainer, range.startOffset);
  const rawStartOffset = preRange.toString().length;

  const rawSelected = range.toString();
  const leadingWs = rawSelected.length - rawSelected.trimStart().length;
  const trimmedSelected = rawSelected.trim();
  if (!trimmedSelected) return null;

  const startOffset = rawStartOffset + leadingWs;
  const endOffset = startOffset + trimmedSelected.length;
  const fullText = blockTextEl.textContent ?? "";

  const prefix = fullText.slice(Math.max(0, startOffset - 24), startOffset);
  const suffix = fullText.slice(endOffset, Math.min(fullText.length, endOffset + 24));
  const rect = range.getBoundingClientRect();

  return {
    blockId,
    targetLang: langAttr,
    startOffset,
    endOffset,
    selectedText: trimmedSelected,
    prefix,
    suffix,
    rect,
  };
}

/**
 * Synchronize all annotations onto the active paper canvas using the native
 * CSS Custom Highlight API (zero DOM mutation, 100% MathML safe).
 * Returns a Set of annotation IDs that could not be anchored (e.g., stale after polish).
 */
export function syncAnnotationsToHighlights(
  canvasEl: HTMLElement | null,
  annotations: Annotation[],
  blockVersions: Map<string, number>,
  relocated?: Map<string, string>,
): Set<string> {
  const unanchored = new Set<string>();
  const highlights = annotations.filter((ann) =>
    ann.kind !== "insight" && (ann.start_offset !== 0 || ann.end_offset !== 0),
  );

  const byLanguage = new Map<AnnotationLang, HTMLElement[]>();
  function locate(ann: Annotation): { range: Range | null; hidden: boolean } {
    let containers = byLanguage.get(ann.target_lang);
    if (!containers) {
      containers = Array.from(canvasEl?.querySelectorAll<HTMLElement>(`.pf-block-text[data-lang="${ann.target_lang}"]`) ?? []);
      byLanguage.set(ann.target_lang, containers);
    }
    const original = containers.find((root) => root.dataset.blockId === ann.block_id);
    const range = (original && findAnnotationRange(original, ann, blockVersions.get(ann.block_id))) ??
      findAcrossBlocks(containers, ann);
    if (range && !original?.contains(range.startContainer)) {
      const target = range.startContainer.parentElement?.closest<HTMLElement>(".pf-block-text[data-block-id]")?.dataset.blockId;
      if (target && target !== ann.block_id) relocated?.set(ann.id, target);
    }
    // The other translation can be hidden in single-language view.
    const hidden = !original && Array.from(canvasEl?.querySelectorAll<HTMLElement>("[data-block-id]") ?? [])
      .some((el) => el.dataset.blockId === ann.block_id);
    return { range, hidden };
  }

  if (supportsCssHighlights() && CSS.highlights) {
    for (const color of HIGHLIGHT_COLORS) {
      CSS.highlights.delete(`pf-hl-${color}`);
    }

    if (!canvasEl || highlights.length === 0) return unanchored;

    const buckets: Record<AnnotationColor, Range[]> = {
      yellow: [],
      blue: [],
      green: [],
      pink: [],
      purple: [],
    };

    for (const ann of highlights) {
      const { range, hidden } = locate(ann);
      if (range) buckets[ann.color].push(range);
      else if (!hidden) unanchored.add(ann.id);
    }

    for (const color of HIGHLIGHT_COLORS) {
      const ranges = buckets[color];
      if (ranges.length > 0) {
        CSS.highlights.set(`pf-hl-${color}`, new Highlight(...ranges));
      }
    }
    return unanchored;
  }

  // Non-CSS.highlights fallback: never wrap inside a formula, clean previous spans first
  if (!canvasEl) return unanchored;
  canvasEl.querySelectorAll("span[data-pf-hl-fallback]").forEach((span) => {
    const parent = span.parentNode;
    if (!parent) return;
    while (span.firstChild) parent.insertBefore(span.firstChild, span);
    parent.removeChild(span);
    parent.normalize();
  });

  for (const ann of highlights) {
    const { range, hidden } = locate(ann);
    if (!range) {
      if (!hidden) unanchored.add(ann.id);
      continue;
    }
    // Only wrap a single text node outside formulas.
    if (
      range.startContainer === range.endContainer &&
      range.startContainer.nodeType === Node.TEXT_NODE &&
      !range.startContainer.parentElement?.closest("math, .pf-math, .katex")
    ) {
      try {
        const span = document.createElement("span");
        span.setAttribute("data-pf-hl-fallback", ann.id);
        span.className = `pf-hl-fallback-${ann.color}`;
        range.surroundContents(span);
      } catch {
        unanchored.add(ann.id);
      }
    } else {
      unanchored.add(ann.id);
    }
  }

  return unanchored;
}

export function clearAllHighlights(): void {
  if (supportsCssHighlights() && CSS.highlights) {
    for (const color of HIGHLIGHT_COLORS) {
      CSS.highlights.delete(`pf-hl-${color}`);
    }
  }
}
