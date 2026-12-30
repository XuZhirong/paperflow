import type { PaperBlock, PlaceholderItem } from "../types/api";
import { safeHttpUrl } from "./citationParser";
import { escapeHtml, sanitizePaperHtml } from "./markdown";

export function restorePlaceholderText(
  text: string,
  placeholders: readonly PlaceholderItem[] = [],
  keepUnresolved = false,
): string {
  return text.replace(
    /<ph\s+id\s*=\s*(?:"([^"]+)"|'([^']+)'|([^\s/>]+))\s*(?:\/\s*>|>([\s\S]*?)<\/ph\s*>)/gi,
    (tag, doubleQuoted, singleQuoted, unquoted, content) => {
      const placeholder = placeholders.find(({ id }) => id === (doubleQuoted ?? singleQuoted ?? unquoted));
      const inlineText = content?.trim();
      if (!placeholder) return inlineText || (keepUnresolved ? tag : "");

      const summary = placeholder.summary?.trim();
      if (summary === "[Uncaptioned image]" && placeholder.kind === "inline_html") return "";
      return placeholder.latex?.trim() || summary || inlineText || "";
    },
  );
}

export function getBlockZhHtml(block: PaperBlock): string | null {
  const polished = block.active_zh_version === "polished";
  const html = (polished && block.polished_zh_html) || block.draft_zh_html;
  if (html) return html;

  const text = (polished && block.polished_zh) || block.draft_zh;
  return text ? `<p>${escapeHtml(restorePlaceholderText(text, block.placeholders))}</p>` : null;
}

export function distinctHeadingTranslation(enHtml: string, zhHtml: string): string {
  if (!zhHtml || enHtml === zhHtml) return "";
  const en = document.createElement("template");
  const zh = document.createElement("template");
  en.innerHTML = enHtml;
  zh.innerHTML = zhHtml;
  const enText = normalizedText(en.content);
  if (enText && enText === normalizedText(zh.content)) return "";

  const images = new Set(Array.from(en.content.querySelectorAll("img[src]"), (img) => img.getAttribute("src")));
  if (images.size) {
    zh.content.querySelectorAll("img[src]").forEach((img) => {
      if (images.has(img.getAttribute("src"))) img.remove();
    });
  }
  if (!normalizedText(zh.content) && !zh.content.querySelector("img, svg, math")) return "";
  return images.size ? zh.innerHTML : zhHtml;
}

function normalizedText(root: Node): string {
  return (root.textContent ?? "").normalize("NFKC").replace(/[\u200B\uFEFF]/g, "").replace(/\s+/g, " ").trim();
}

export function blurPointerClick(event: { detail: number; currentTarget: HTMLElement }): void {
  if (event.detail > 0) event.currentTarget.blur();
}

const BLOCK_CHROME = [
  ".pf-block-tools", ".pf-exhibit-toolbar-strip", ".pf-grid-block-toolbar", ".pf-block-note-indicator",
  ".pf-margin-note", ".pf-layout-step-number", ".pf-focus-caption", ".pf-inline-card",
].join(", ");

function prefixPreviewId(element: Element, prefix: string) {
  const id = element.getAttribute("id");
  if (id) {
    element.setAttribute("data-orig-id", id);
    element.setAttribute("id", `${prefix}_${id}`);
  }
}

/**
 * Clone a DOM node and strip/prefix every `id` attribute inside the subtree so
 * popovers and docked Pinned Figures NEVER collide with in-page anchors.
 */
export function cloneNodeSanitizedHtml(node: HTMLElement, idPrefix: string, links?: "external" | "citation"): string {
  if (node.matches(BLOCK_CHROME)) return "";
  const clone = node.cloneNode(true) as HTMLElement;
  clone.querySelectorAll(`${BLOCK_CHROME}, script, iframe, object, embed, foreignObject`).forEach((bad) => {
    bad.remove();
  });
  const rewriteId = (el: Element) => {
    prefixPreviewId(el, idPrefix);
    // Remove potentially disruptive interactive hooks or scripts
    el.removeAttribute("onclick");
  };

  rewriteId(clone);
  clone.querySelectorAll("[id]").forEach(rewriteId);

  const sanitized = sanitizePaperHtml(clone.outerHTML);
  if (!links) return sanitized;

  const template = document.createElement("template");
  template.innerHTML = sanitized;
  setPreviewLinkTargets(template.content, links);
  return template.innerHTML;
}

function setPreviewLinkTargets(fragment: DocumentFragment, links: "external" | "citation") {
  for (const link of fragment.querySelectorAll("a")) {
    const rawHref = link.getAttribute("href") ?? link.getAttribute("xlink:href");
    if (!rawHref) continue;
    if (links === "citation") {
      const href = safeHttpUrl(rawHref);
      link.removeAttribute("xlink:href");
      if (!href) {
        link.removeAttribute("href");
        continue;
      }
      link.setAttribute("href", href);
    } else {
      if (rawHref.startsWith("#")) continue;
      const href = link instanceof HTMLAnchorElement ? link.href : rawHref;
      if (!/^(?:https?|mailto):/i.test(href)) continue;
    }
    link.setAttribute("target", "_blank");
    link.setAttribute("rel", "noopener noreferrer");
  }
}

/**
 * Extract raw LaTeX from a clicked formula or its equation container,
 * falling back to matching PaperBlock placeholders if available.
 */
export function extractLatexFromElement(
  target: HTMLElement,
  block?: PaperBlock | null,
): string {
  const latex = target.closest(".pf-math")?.getAttribute("data-latex");
  if (latex?.trim()) return latex;

  const mathEl =
    target.tagName.toLowerCase() === "math"
      ? target
      : (target.closest("math") as HTMLElement | null) ??
        (target.querySelector("math") as HTMLElement | null);

  if (mathEl) {
    const alttext = mathEl.getAttribute("alttext");
    if (alttext && alttext.trim()) return alttext.trim();

    const annotation = mathEl.querySelector(
      'annotation[encoding*="tex"], annotation[encoding*="TeX"], annotation',
    );
    if (annotation?.textContent?.trim()) {
      return annotation.textContent.trim();
    }

    const dataLatex = mathEl.getAttribute("data-latex");
    if (dataLatex && dataLatex.trim()) return dataLatex.trim();
  }

  const eqContainer = target.closest(
    ".ltx_equation, .ltx_equationgroup, .ltx_Math",
  ) as HTMLElement | null;
  if (eqContainer) {
    const alt = eqContainer.getAttribute("alttext") || eqContainer.getAttribute("data-latex");
    if (alt && alt.trim()) return alt.trim();
    const innerMaths = eqContainer.querySelectorAll("math");
    if (!mathEl || innerMaths.length <= 1) {
      const innerMath = eqContainer.querySelector("math[alttext]");
      if (innerMath?.getAttribute("alttext")?.trim()) {
        return innerMath.getAttribute("alttext")!.trim();
      }
      const innerLatex = eqContainer.querySelector(".pf-math[data-latex]")?.getAttribute("data-latex");
      if (innerLatex?.trim()) return innerLatex;
    }
  }

  // Fallback: inspect block placeholders ONLY when match is exact or unambiguous;
  // NEVER silently fall back to the paragraph's first formula if matching fails.
  const clickedText = (mathEl?.textContent || target.textContent || "").trim();
  if (block && block.placeholders.length > 0) {
    const mathPlaceholders = block.placeholders.filter(
      (ph) => ph.latex && ph.latex.trim().length > 0,
    );
    const normalize = (s: string) => s.replace(/\s+/g, "").toLowerCase();
    const clickedNorm = normalize(clickedText);

    if (clickedNorm) {
      const exactMatches = mathPlaceholders.filter((ph) => {
        const sumNorm = normalize(ph.summary || "");
        const texNorm = normalize(ph.latex || "");
        return (sumNorm && sumNorm === clickedNorm) || (texNorm && texNorm === clickedNorm);
      });
      const exactMatch = exactMatches.length === 1 ? exactMatches[0] : undefined;
      if (exactMatch?.latex) {
        return exactMatch.latex.trim();
      }

      if (clickedNorm.length >= 4) {
        const partialMatches = mathPlaceholders.filter((ph) => {
          const sumNorm = normalize(ph.summary || "");
          return (
            sumNorm.length >= 4 &&
            (sumNorm.includes(clickedNorm) || clickedNorm.includes(sumNorm))
          );
        });
        const partialMatch = partialMatches.length === 1 ? partialMatches[0] : undefined;
        if (partialMatch?.latex) {
          return partialMatch.latex.trim();
        }
      }
    }

    const solePlaceholder = mathPlaceholders.length === 1 ? mathPlaceholders[0] : undefined;
    if (solePlaceholder?.latex) {
      const blockEl = target.closest("[data-block-id]") as HTMLElement | null;
      const domMathCount = blockEl ? blockEl.querySelectorAll("math").length : 0;
      const htmlMathCount = (block.en_html.match(/<math\b/gi) || []).length;
      if (domMathCount <= 1 && htmlMathCount <= 1) {
        return solePlaceholder.latex.trim();
      }
    }
  }

  return clickedText;
}

interface ReferenceTarget {
  element: HTMLElement;
  kind: "figure" | "table" | "equation" | "citation" | "footnote" | "ref";
  label: string;
  index?: string;
  caption?: string;
}

const FIGURE_TARGET = "figure, .ltx_figure";
const NATIVE_TABLE_TARGET = "table:not(.ltx_eqn_table, .ltx_equation, .ltx_equationgroup)";
const TABLE_TARGET = ".ltx_table, " + NATIVE_TABLE_TARGET;
const EQUATION_TARGET = ".ltx_equation, .ltx_equationgroup";
const CITATION_TARGET = ".ltx_bibitem, li[id*='bib'], [class*='bibitem']:not(.ltx_tag_bibitem), .pf-block-bibliography li";
const FOOTNOTE_TARGET = ".ltx_note, .pf-block-footnote, .pf-block[data-block-kind='footnote']";
const BLOCK_TEXT = ":scope > .pf-block-text";

function decodeAnchorFragment(href: string): string | null {
  const hash = href.indexOf("#");
  if (hash === -1) return null;
  try {
    return decodeURIComponent(href.slice(hash + 1)).trim() || null;
  } catch {
    return null;
  }
}

// Match the ASCII case folding of the DOM attribute selector's `i` flag.
const foldAnchorId = (id: string) => id.replace(/[A-Z]/g, (letter) => letter.toLowerCase());

export function buildFootnoteIndex(
  blocks: readonly PaperBlock[],
  referenceBlocks: readonly PaperBlock[] = blocks,
  mastheadHtml: readonly string[] = [],
) {
  const exact = new Map<string, PaperBlock>();
  const folded = new Map<string, PaperBlock>();
  const template = document.createElement("template");
  for (const block of blocks) {
    if (block.kind !== "footnote") continue;
    template.innerHTML = block.en_html;
    const ids = [block.dom_attrs?.id, block.dom_attrs?.["data-footnote-id"], block.block_id,
      ...Array.from(template.content.querySelectorAll("[id]"), (node) => node.getAttribute("id"))];
    for (const value of ids) {
      const id = value?.trim();
      if (!id) continue;
      if (!exact.has(id)) exact.set(id, block);
      const key = foldAnchorId(id);
      if (!folded.has(key)) folded.set(key, block);
    }
  }

  const resolve = (href: string): PaperBlock | undefined => {
    const id = decodeAnchorFragment(href);
    return id ? exact.get(id) ?? folded.get(foldAnchorId(id)) : undefined;
  };
  const referencedBlockIds = new Set<string>();
  if (exact.size) {
    const collectReferences = (html: string | null) => {
      if (!html?.includes("#") || !/<a[\s>]/i.test(html)) return;
      template.innerHTML = html;
      for (const anchor of template.content.querySelectorAll('a[href^="#"]')) {
        const footnote = resolve(anchor.getAttribute("href") ?? "");
        if (footnote) referencedBlockIds.add(footnote.block_id);
      }
    };
    for (const block of referenceBlocks) {
      // A reference in a footnote may disappear along with its source block.
      if (block.kind === "footnote") continue;
      collectReferences(block.en_html);
      if (block.translatable) collectReferences(getBlockZhHtml(block));
    }
    mastheadHtml.forEach(collectReferences);
  }
  return { resolve, referencedBlockIds };
}

const FOOTNOTE_MARK = ".ltx_tag_note, .ltx_note_mark";
const FOOTNOTE_MEDIA = "img, svg, math, .pf-math";

function footnoteNumber(text: string) {
  return text.trim().match(/^(?:\[(\d+)\]|\((\d+)\)|(\d+)[.)]?)$/)?.slice(1).find(Boolean);
}

function stripFootnoteNumber(fragment: DocumentFragment, number: string, allowBare: boolean): boolean {
  const walker = document.createTreeWalker(fragment, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT, (node) => {
    if (node instanceof Text && node.data.trim()) return NodeFilter.FILTER_ACCEPT;
    if (node instanceof Element && node.matches(`${FOOTNOTE_MEDIA}, a, code, pre, li`)) return NodeFilter.FILTER_ACCEPT;
    return NodeFilter.FILTER_SKIP;
  });
  const first = walker.nextNode();
  if (!(first instanceof Text)) return false;
  const mark = first.parentElement?.closest(`${FOOTNOTE_MARK}, sup`);
  if (mark && footnoteNumber(mark.textContent ?? "") === number) {
    mark.remove();
    return true;
  }

  const prefix = first.data.match(/^\s*(\[\d+\]|\(\d+\)|\d+[.)]?)(\s+|$)/);
  if (!prefix || footnoteNumber(prefix[1]!) !== number) return false;
  const text = normalizedText(fragment);
  if (!prefix[2] && !text.startsWith(`${prefix[1]} `)) return false;
  if (prefix[1] === number && (!allowBare || number.length > 3) &&
      !safeHttpUrl(text.slice(number.length).trim())) return false;
  first.deleteData(0, prefix[0].length);
  return true;
}

function footnoteFragment(html: string) {
  const template = document.createElement("template");
  template.innerHTML = sanitizePaperHtml(html);
  template.content.querySelectorAll(BLOCK_CHROME).forEach((node) => node.remove());
  return template;
}

export function buildFootnotePreview(
  block: PaperBlock, href: string, anchorText: string, idPrefix: string,
) {
  const english = footnoteFragment(block.en_html || escapeHtml(block.en_plain || block.en_text));
  const tag = english.content.querySelector(FOOTNOTE_MARK)?.textContent ?? "";
  const marks = [block.dom_attrs?.["data-footnote-mark"] ?? "", tag, anchorText].map((mark) => mark.trim());
  const symbol = marks.find((mark) => /^[*†‡§¶‖∗⁎※＊]+$/u.test(mark));
  const anchorId = decodeAnchorFragment(href);
  const number = symbol ? undefined : marks.map(footnoteNumber).find(Boolean) ??
    block.dom_attrs?.id?.match(/\d+$/)?.[0] ?? (anchorId !== block.block_id ? anchorId?.match(/\d+$/)?.[0] : undefined);
  const strippedEnglish = number ? stripFootnoteNumber(english.content, number, false) : false;
  const enText = normalizedText(english.content);
  const enUrl = safeHttpUrl(enText);

  let chinese: HTMLTemplateElement | undefined;
  const zhHtml = getBlockZhHtml(block);
  if (zhHtml) {
    const candidate = footnoteFragment(zhHtml);
    // The translator can flatten a tagged source marker into plain text.
    if (number) stripFootnoteNumber(candidate.content, number, strippedEnglish && !/^\d/.test(enText));
    const text = normalizedText(candidate.content);
    const hasMedia = Boolean(candidate.content.querySelector(FOOTNOTE_MEDIA));
    const distinctText = text && text !== enText && (!enUrl || safeHttpUrl(text) !== enUrl);
    if ((hasMedia || distinctText) && candidate.innerHTML !== english.innerHTML) {
      chinese = candidate;
    }
  }

  const pane = (lang: "en" | "zh", template: HTMLTemplateElement) => {
    const { content } = template;
    content.querySelectorAll("[id]").forEach((node) => prefixPreviewId(node, `${idPrefix}_${lang}`));
    const text = content.textContent?.trim() ?? "";
    const url = safeHttpUrl(text);
    if (url && !content.querySelector(`a[href], ${FOOTNOTE_MEDIA}`)) {
      const link = document.createElement("a");
      link.href = url;
      link.textContent = text;
      content.replaceChildren(link);
    }
    setPreviewLinkTargets(content, "external");
    return { lang, html: template.innerHTML };
  };
  const panes = [pane("en", english)];
  if (chinese) panes.push(pane("zh", chinese));
  return { index: symbol ?? number, panes };
}

/**
 * Resolve an in-page anchor to its enclosing semantic element or the content of a reader block.
 */
export function resolveAnchorTarget(
  canvasEl: HTMLElement,
  href: string,
  anchorText = "",
): ReferenceTarget | null {
  const rawId = decodeAnchorFragment(href);
  if (!rawId) return null;

  const escaped = CSS.escape(rawId);
  let found: HTMLElement | null = null;
  let matchedBySection = false;
  try {
    found = canvasEl.querySelector(`[id="${escaped}"]`) as HTMLElement | null;
  } catch {
    found = null;
  }

  if (!found) {
    const byGlobal = document.getElementById(rawId);
    if (byGlobal && canvasEl.contains(byGlobal)) {
      found = byGlobal;
    }
  }

  if (!found) {
    // Match preserved block DOM id (e.g. extracted footnotes `#footnote1`, paragraph ids)
    found = canvasEl.querySelector(`[data-dom-id="${escaped}"]`) as HTMLElement | null;
  }

  if (!found) {
    // Match block_id directly
    found = canvasEl.querySelector(`[data-block-id="${escaped}"]`) as HTMLElement | null;
  }

  if (!found) {
    // Match section cross-references (e.g. `#A3.SS1`, `#S2.SS1`) preferring the section heading
    found =
      (canvasEl.querySelector(`[data-toc-heading-id="${escaped}"]`) as HTMLElement | null) ??
      (canvasEl.querySelector(`[data-section-id="${escaped}"]`) as HTMLElement | null);
    if (found) matchedBySection = true;
  }

  if (!found) {
    for (const attr of ["id", "data-dom-id", "data-block-id", "data-toc-heading-id", "data-section-id"]) {
      found = canvasEl.querySelector<HTMLElement>(`[${attr}="${escaped}" i]`);
      if (!found) continue;
      matchedBySection = attr === "data-toc-heading-id" || attr === "data-section-id";
      break;
    }
  }

  if (!found) return null;

  const closest = (selector: string) => {
    const element = found.closest<HTMLElement>(selector);
    return element && canvasEl.contains(element) ? element : null;
  };
  const block = closest(".pf-block");
  const isHeading = block?.matches("[data-block-kind='heading'], .pf-block-heading");
  const content = found === block ? block.querySelector<HTMLElement>(BLOCK_TEXT) ?? block : null;
  // A LaTeXML table can itself be a figure. For wrapper IDs, prefer the outermost element.
  const enclosing = closest(".ltx_table") ?? closest(NATIVE_TABLE_TARGET) ?? closest(FIGURE_TARGET) ??
    closest(EQUATION_TARGET) ?? closest(CITATION_TARGET) ?? closest(FOOTNOTE_TARGET);
  const child = !enclosing && content && !isHeading
    ? content.querySelector<HTMLElement>(`${TABLE_TARGET}, ${FIGURE_TARGET}, ${EQUATION_TARGET}, ${CITATION_TARGET}, :scope > .ltx_note`)
    : null;
  const target = enclosing ?? (child?.closest(".pf-block") === block ? child : null);

  if (target?.matches(`${TABLE_TARGET}, ${FIGURE_TARGET}`)) {
    return resolveVisualTarget(target, block, anchorText);
  }

  const eq = target?.matches(EQUATION_TARGET) ? target
    : !target && block?.dataset.blockKind === "equation" ? content : null;
  if (eq) {
    const tag = (eq.querySelector(".ltx_tag_equation, .ltx_eqn_eqno")?.textContent || anchorText).trim();
    const number = tag.match(/\(([A-Za-z]?\d+[\w.]*)\)|^([A-Za-z]?\d+[\w.]*)$/)?.slice(1).find(Boolean);
    const index = number ? `(${number})` : undefined;
    return { element: eq, kind: "equation", index, label: index ? `公式 ${index}` : "公式" };
  }

  if (target?.matches(CITATION_TARGET) && (enclosing || content?.querySelectorAll(CITATION_TARGET).length === 1)) {
    return { element: target, kind: "citation", label: "参考文献" };
  }

  const fn = target?.matches(FOOTNOTE_TARGET) ? target : null;
  if (fn) {
    const tag = fn.querySelector(".ltx_note_mark, .ltx_tag_note, .ltx_tag")?.textContent ?? "";
    const number = tag.match(/\d+/)?.[0] ?? anchorText.match(/\d+/)?.[0] ?? rawId.match(/\d+$/)?.[0];
    return { element: fn, kind: "footnote", index: number, label: number ? `脚注 ${number}` : "脚注" };
  }

  const blockEl = closest("[data-block-id]") ?? found;
  if (matchedBySection || isHeading) {
    const heading = block ?? blockEl;
    const headingContent = heading.querySelector<HTMLElement>(BLOCK_TEXT) ?? heading;
    const headingText = headingContent.textContent?.replace(/\s+/g, " ").trim() ?? "";
    return {
      element: headingContent,
      kind: "ref",
      label: headingText ? `章节 · ${headingText.slice(0, 40)}` : "章节预览",
    };
  }
  return {
    element: content ?? blockEl,
    kind: "ref",
    label: "交叉引用预览",
  };
}

function resolveVisualTarget(element: HTMLElement, block: HTMLElement | null, anchorText: string): ReferenceTarget {
  const isTable = element.matches(TABLE_TARGET);
  const inlineCaption = element.querySelector("figcaption, caption, .ltx_caption")?.textContent?.trim();
  const tag = element.querySelector(isTable ? ".ltx_tag_table" : ".ltx_tag_figure")?.textContent?.trim();
  const anchorLabel = numberedCaption(anchorText)?.table === isTable ? anchorText.match(CAPTION_PREFIX_RE)?.[0].trim() : "";
  const visualLabel = tag || block?.dataset.visualLabel || anchorLabel || "";
  const visualNumber = numberedCaption(visualLabel)?.number;
  let caption = inlineCaption || element.dataset.captionPreview?.trim() || block?.dataset.captionPreview?.trim() || "";
  if (!caption && block) {
    for (const sibling of [block.nextElementSibling, block.previousElementSibling]) {
      if (!sibling?.matches(".pf-block[data-block-kind='caption']")) continue;
      const text = (sibling.querySelector(BLOCK_TEXT) ?? sibling).textContent?.trim() ?? "";
      const reference = numberedCaption(text);
      if (reference && !reference.panel && reference.table === isTable && (!visualNumber || reference.number === visualNumber)) {
        caption = text;
        break;
      }
    }
  }
  return {
    element,
    kind: isTable ? "table" : "figure",
    index: tag?.match(CAPTION_PREFIX_RE)?.[2] ?? caption.match(CAPTION_PREFIX_RE)?.[2] ??
      visualLabel.match(CAPTION_PREFIX_RE)?.[2],
    label: formatVisualLabel(visualLabel, caption, isTable),
    caption: inlineCaption ? undefined : caption || undefined,
  };
}

function decodeHtmlEntities(raw: string): string {
  return raw
    .replaceAll("&amp;", "&")
    .replaceAll("&quot;", '"')
    .replaceAll("&#39;", "'")
    .replaceAll("&#x27;", "'")
    .replaceAll("&lt;", "<")
    .replaceAll("&gt;", ">");
}

function extractCaptionPreviewAttr(html: string): string {
  const m = html.match(/data-caption-preview=(["'])([\s\S]*?)\1/i);
  if (!m?.[2]) return "";
  return decodeHtmlEntities(m[2]).replace(/\s+/g, " ").trim();
}

function truncateLabelPart(text: string, maxLen = 34): string {
  const clean = text.replace(/\s+/g, " ").trim();
  if (clean.length <= maxLen) return clean;
  return `${clean.slice(0, maxLen).trimEnd()}…`;
}

const CAPTION_PREFIX_RE =
  /^\s*((?:Figure|Fig\.?|Table|Tab\.?)\s+|附图|图|附表|表)\s*((?:[a-z]{1,2}[.-]?)?\d+(?:[.-]\d+)*|[ivxlcdm]+|[一二三四五六七八九十百]+)([a-z]|\s*[(（][a-z][)）])?(?=[\s:：.．,、·–—\u3400-\u9fff-]|$)/i;

export function numberedCaption(text: string) {
  const match = text.match(CAPTION_PREFIX_RE);
  if (!match) return null;
  return {
    table: /^(?:tab|附?表)/i.test(match[1]!),
    number: match[2]!.toLowerCase(),
    panel: Boolean(match[3]),
  };
}

function captionBody(text: string, prefix: string): string {
  return text.slice(prefix.length).replace(/^\s*[:：.．,、·–—-]?\s*/, "").trim();
}

function formatVisualLabel(visualLabel: string, captionText: string, isTable: boolean): string {
  const cleanLabel = visualLabel.replace(/\s+/g, " ").trim();
  const cleanCaption = captionText.replace(/\s+/g, " ").trim();

  if (cleanLabel) {
    let body = cleanCaption;
    if (body) {
      const prefix = body.match(CAPTION_PREFIX_RE)?.[0];
      if (prefix) body = captionBody(body, prefix);
      else if (body.toLowerCase().startsWith(cleanLabel.toLowerCase())) body = captionBody(body, cleanLabel);
    }
    return body ? `${cleanLabel} · ${truncateLabelPart(body, 32)}` : cleanLabel;
  }

  if (cleanCaption) {
    const m = cleanCaption.match(CAPTION_PREFIX_RE);
    if (m) {
      const head = m[0].trim();
      const body = captionBody(cleanCaption, m[0]);
      return body ? `${head} · ${truncateLabelPart(body, 32)}` : head;
    }
    const prefix = isTable ? "表格" : "图表";
    return `${prefix} · ${truncateLabelPart(cleanCaption, 32)}`;
  }

  return isTable ? "表格" : "图表";
}

export function visualCaptionPreview(block: PaperBlock): string {
  return block.dom_attrs?.caption_text?.trim() ||
    block.dom_attrs?.["data-caption-preview"]?.trim() ||
    extractCaptionPreviewAttr(block.en_html || "");
}

function hasFigureContainer(block: PaperBlock): boolean {
  return block.dom_tag.toLowerCase() === "figure" ||
    /\b(?:ltx_figure|pf-pdf-visual-figure)\b|<figure\b/i.test(`${block.dom_attrs?.class ?? ""} ${block.en_html || ""}`);
}

export function isTableVisualBlock(block: PaperBlock): boolean {
  const html = block.en_html || "";
  if (/\b(?:ltx_table|pf-pdf-visual-table)\b/i.test(`${block.dom_attrs?.class ?? ""} ${html}`)) return true;
  if (hasFigureContainer(block)) return false;
  return block.dom_tag.toLowerCase() === "table" || /<table\b/i.test(html) && !html.includes("ltx_eqn_table");
}

function hasTabularData(html: string): boolean {
  const template = document.createElement("template");
  template.innerHTML = html;
  if (Array.from(template.content.querySelectorAll("caption, figcaption, .ltx_caption")).some(
    (caption) => caption.textContent?.trim(),
  )) return true;
  const tables = Array.from(template.content.querySelectorAll<HTMLTableElement>("table.ltx_tabular"));
  if (!tables.length) return true;
  return tables.some((table) => {
    const rows = Array.from(table.rows);
    if (table.tHead?.rows.length || rows.some((row) => Array.from(row.cells).some(
      (cell) => cell.matches("th, .ltx_th"),
    ))) return true;
    table.querySelectorAll("svg").forEach((node) => node.remove());
    const hasDataRows = rows.filter((row) =>
      Array.from(row.cells).filter((cell) => cell.textContent?.trim()).length >= 2,
    ).length >= 2;
    if (!hasDataRows) return false;
    table.querySelectorAll('a[href^="http://" i], a[href^="https://" i]').forEach((node) => node.remove());
    return Boolean(table.textContent?.trim());
  });
}

/**
 * Determine whether a PaperBlock contains a pinnable Figure or Table.
 * Excludes uncaptioned pre-title decorative logos/icons and never exposes internal block IDs.
 */
export function detectPinnableVisual(
  block: PaperBlock,
  options?: { allowUncaptionedHeaderImg?: boolean },
): { isVisual: boolean; label: string } {
  const html = block.en_html || "";
  const tag = block.dom_tag.toLowerCase();
  const codeFloatClass = /(?:^|\s)(?:ltx_float_algorithm|ltx_lstlisting|ltx_listing)(?=\s|$)/;
  const figureClass = html.match(/^\s*<figure\b[^>]*\sclass\s*=\s*["']([^"']*)["']/i)?.[1] ?? "";
  if (codeFloatClass.test(block.dom_attrs?.class ?? "") || codeFloatClass.test(figureClass)) {
    return { isVisual: false, label: "" };
  }

  const isEqnBlock =
    (html.includes("ltx_eqn_table") ||
      html.includes("ltx_equation") ||
      html.includes("ltx_equationgroup") ||
      tag === "math") &&
    !html.includes("ltx_table") &&
    !html.includes("ltx_figure") &&
    !html.includes("pf-pdf-visual");
  if (isEqnBlock) {
    return { isVisual: false, label: "" };
  }

  const isTable = isTableVisualBlock(block);
  const hasFigure = hasFigureContainer(block);

  const visualLabel = (block.dom_attrs?.visual_label || "").trim();
  const captionPreview = visualCaptionPreview(block);
  const hasVisualMeta = Boolean(visualLabel || captionPreview);

  if (isTable && !hasVisualMeta && html.includes("ltx_tabular") &&
    !html.includes("pf-pdf-visual-table") && !hasTabularData(html)) {
    return { isVisual: false, label: "" };
  }

  const hasImg = tag === "img" || /<img\b/i.test(html);

  // Skip uncaptioned standalone pre-title decorative logos/icons (e.g. header brand butterfly logo)
  if (
    !options?.allowUncaptionedHeaderImg &&
    !isTable &&
    !hasFigure &&
    !hasVisualMeta &&
    hasImg &&
    (block.order_index <= 2 || block.kind === "title")
  ) {
    return { isVisual: false, label: "" };
  }

  const isFig = !isTable && (hasFigure || hasImg);
  if (!isFig && !isTable) return { isVisual: false, label: "" };

  const fallbackPlain = (() => {
    const candidate = (block.draft_zh || block.en_plain || "").replace(/\s+/g, " ").trim();
    if (!candidate) return "";
    // For figures/tables without explicit caption attrs, only use plain text when it looks like a caption
    if (CAPTION_PREFIX_RE.test(candidate)) return candidate;
    if (!isTable && candidate.length <= 120) return candidate;
    return "";
  })();

  const bestCaption = captionPreview || fallbackPlain;
  return {
    isVisual: true,
    label: formatVisualLabel(visualLabel, bestCaption, isTable),
  };
}

export function isEditableTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName.toLowerCase();
  if (tag === "input" || tag === "textarea" || tag === "select") return true;
  if (target.isContentEditable) return true;
  return false;
}

export function buildBookmarkletHref(origin: string, clientToken: string): string {
  const base = origin.replace(/\/+$/, "");
  const code = `javascript:(function(){var u=encodeURIComponent(location.href);var t=encodeURIComponent(${JSON.stringify(clientToken)});window.open(${JSON.stringify(base)}+"/?open="+u+"&token="+t,"_blank","noopener");})();`;
  return code;
}

export function prefersReducedMotion(): boolean {
  return (
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );
}

export function scrollBehaviorPref(): ScrollBehavior {
  return prefersReducedMotion() ? "auto" : "smooth";
}

export function triggerDownload(filename: string, content: string, mimeType = "text/plain;charset=utf-8"): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
