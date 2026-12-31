import DOMPurify from "dompurify";
import katex from "katex";
import { marked } from "marked";
import { isAllowedPaperAssetUrl, mapPaperSrcset } from "./assetUrl";
import { isPublicMode } from "./runtime";

marked.setOptions({
  gfm: true,
  breaks: true,
});

const FORBIDDEN_CONTENT_TAGS = [
  "script", "iframe", "object", "embed", "form", "style", "video", "audio", "source",
  "track", "picture", "foreignObject", "base", "meta", "link", "animate", "animateMotion",
  "animateTransform", "set",
];
const CSS_ESCAPE_OR_COMMENT_RE = /\\|\/\*/;
const DANGEROUS_STYLE_DECL_RE =
  /(?:url|src|image(?:-set)?|expression)\s*\(|@import|-moz-binding|behavior\s*:/i;
const RASTER_DATA_URL_RE =
  /^data:image\/(?:png|jpe?g|webp|gif);base64,[a-z0-9+/\t\n\f\r ]+={0,2}$/i;
const SVG_NS = "http://www.w3.org/2000/svg";
const SVG_IMAGE_TAGS = new Set(["image", "feimage"]);
const SVG_FRAGMENT_HREF_TAGS = new Set([
  "use", "mask", "pattern", "marker", "symbol", "lineargradient", "radialgradient",
  "filter", "textpath", "mpath", "tref", "altglyph", "glyphref",
]);
const SVG_PRESENTATION_URL_ATTRS = new Set([
  "fill", "stroke", "filter", "mask", "clip-path", "marker", "marker-start", "marker-mid", "marker-end", "cursor", "color-profile",
]);
const SVG_FRAGMENT_RE = /^#[^\s"'()\\\x00-\x1f\x7f]+$/;
const SVG_LOCAL_CSS_URL_RE = /url\(\s*(['"]?)#[^\s"'()\\\x00-\x1f\x7f]+\1\s*\)/gi;

function hasUnsafeSvgCss(css: string): boolean {
  return CSS_ESCAPE_OR_COMMENT_RE.test(css) ||
    DANGEROUS_STYLE_DECL_RE.test(css.replace(SVG_LOCAL_CSS_URL_RE, ""));
}

DOMPurify.addHook("uponSanitizeAttribute", (node, data) => {
  if (data.attrName === "style" && data.attrValue) {
    if (CSS_ESCAPE_OR_COMMENT_RE.test(data.attrValue)) {
      data.keepAttr = false;
    } else if (DANGEROUS_STYLE_DECL_RE.test(data.attrValue)) {
      const safeDecls = data.attrValue
        .split(";")
        .map((decl) => decl.trim())
        .filter((decl) => decl && !DANGEROUS_STYLE_DECL_RE.test(decl));
      if (safeDecls.length === 0) {
        data.keepAttr = false;
      } else {
        data.attrValue = safeDecls.join("; ");
      }
    }
  }

  // SVG references may only use same-document symbols or offline raster images.
  const tagName = node.nodeName.toLowerCase();
  const isHref = data.attrName === "href" || data.attrName === "xlink:href";
  if (tagName === "img" && data.attrName === "src") {
    const val = data.attrValue.trim();
    if (!isAllowedPaperAssetUrl(val) && (isPublicMode() || !RASTER_DATA_URL_RE.test(val))) data.keepAttr = false;
  } else if (tagName === "img" && data.attrName === "srcset") {
    const srcset = mapPaperSrcset(data.attrValue, (url) => isAllowedPaperAssetUrl(url) ? url : null);
    if (srcset === null) data.keepAttr = false;
    else data.attrValue = srcset;
  } else if (isHref) {
    const val = data.attrValue.trim();
    if (SVG_IMAGE_TAGS.has(tagName)) {
      if (!isAllowedPaperAssetUrl(val) && (isPublicMode() || !RASTER_DATA_URL_RE.test(val))) data.keepAttr = false;
    } else if (tagName !== "a" && (node.namespaceURI === SVG_NS || SVG_FRAGMENT_HREF_TAGS.has(tagName))) {
      if (!SVG_FRAGMENT_RE.test(val)) data.keepAttr = false;
    }
  } else if (
    data.attrName === "xml:base" || data.attrName === "background" || data.attrName === "poster" ||
    (tagName !== "img" && (data.attrName === "src" || data.attrName === "srcset")) ||
    (SVG_PRESENTATION_URL_ATTRS.has(data.attrName) && hasUnsafeSvgCss(data.attrValue))
  ) {
    data.keepAttr = false;
  }
});

DOMPurify.addHook("afterSanitizeAttributes", (node) => {
  if (node.nodeName.toLowerCase() !== "a" || !["href", "xlink:href"].some(
    (attr) => /^https?:\/\//i.test(node.getAttribute(attr)?.trim() ?? ""),
  )) return;
  node.setAttribute("target", "_blank");
  node.setAttribute("rel", "noopener noreferrer");
});

const KATEX_ALLOWED_TAGS = [
  "math",
  "semantics",
  "mrow",
  "mi",
  "mo",
  "mn",
  "msup",
  "msub",
  "msubsup",
  "mfrac",
  "msqrt",
  "mroot",
  "mtable",
  "mtr",
  "mtd",
  "mtext",
  "mspace",
  "mover",
  "munder",
  "munderover",
  "mpadded",
  "mphantom",
  "menclose",
  "mstyle",
  "annotation",
  "svg",
  "path",
  "line",
  "rect",
  "g",
];

const KATEX_ALLOWED_ATTR = [
  "class",
  "style",
  "xmlns",
  "encoding",
  "aria-hidden",
  "display",
  "mathvariant",
  "stretchy",
  "fence",
  "separator",
  "accent",
  "lspace",
  "rspace",
  "columnalign",
  "rowspacing",
  "columnspacing",
  "viewBox",
  "d",
  "width",
  "height",
  "preserveAspectRatio",
  "alttext",
];

/**
 * Render Markdown containing KaTeX math (`$$...$$`, `\[...\]`, `$...$`, `\(...\)`)
 * safely with DOMPurify sanitization.
 */
export function renderMarkdownWithMath(md: string): string {
  if (!md) return "";

  const codePlaceholders: string[] = [];
  const mathPlaceholders: string[] = [];

  // 1. Protect fenced code blocks & inline code from math regexes
  let working = md.replace(/```[\s\S]*?```|`[^`\n]+`/g, (match) => {
    const idx = codePlaceholders.length;
    codePlaceholders.push(match);
    return `@@PFCODE_${idx}@@`;
  });

  const pushMath = (tex: string, displayMode: boolean): string => {
    const idx = mathPlaceholders.length;
    try {
      const rendered = katex.renderToString(tex.trim(), {
        displayMode,
        throwOnError: false,
        strict: "ignore",
      });
      mathPlaceholders.push(rendered);
    } catch {
      mathPlaceholders.push(`<code>${escapeHtml(tex)}</code>`);
    }
    return `@@PFMATH_${idx}@@`;
  };

  // 2. Display math: $$...$$ and \[...\]
  working = working.replace(/\$\$([\s\S]+?)\$\$/g, (_, tex: string) => pushMath(tex, true));
  working = working.replace(/\\\[([\s\S]+?)\\\]/g, (_, tex: string) => pushMath(tex, true));

  // 3. Inline math: \(...\) and $...$ (avoid matching currency like "$5 and $10")
  working = working.replace(/\\\((.+?)\\\)/g, (_, tex: string) => pushMath(tex, false));
  working = working.replace(/(^|[^\\$])\$([^\s$](?:[^$\n]*?[^\s$])?)\$(?!\d)/g, (_, pre: string, tex: string) => {
    return `${pre}${pushMath(tex, false)}`;
  });

  // 4. Restore code spans before marked parses them
  working = working.replace(/@@PFCODE_(\d+)@@/g, (_, i: string) => codePlaceholders[Number(i)] ?? "");

  // 5. Parse Markdown
  let html = marked.parse(working, { async: false }) as string;

  // 6. Restore rendered KaTeX fragments
  html = html.replace(/@@PFMATH_(\d+)@@/g, (_, i: string) => mathPlaceholders[Number(i)] ?? "");

  // 7. Strict DOMPurify sanitization (forbid <img> in AI Markdown so remote probes cannot fire)
  const fragment = DOMPurify.sanitize(html, {
    ADD_TAGS: KATEX_ALLOWED_TAGS,
    ADD_ATTR: KATEX_ALLOWED_ATTR,
    FORBID_TAGS: [...FORBIDDEN_CONTENT_TAGS, "img"],
    RETURN_DOM_FRAGMENT: true,
  });
  if (!fragment) return "";
  for (const table of fragment.querySelectorAll("table")) {
    const frame = document.createElement("div");
    frame.className = "pf-booktabs-scroll";
    table.replaceWith(frame);
    frame.append(table);
  }
  const template = document.createElement("template");
  template.content.append(fragment);
  return template.innerHTML;
}

const SECTION_LEAD = /^\s*((?:\d+|[A-Z])(?:\.\d+)*\.?)(?=[\s、:：\p{Script=Han}])/u;
const CAPTION_LEAD = /^\s*((?:fig(?:ure)?\.?|table|[图表])\s*(?:[A-Z][.-]?)?\d+(?:[.-]\d+)*[a-z]?\s*[:：])/iu;

function markEditorialLead(root: Node & ParentNode, kind: "section" | "caption") {
  const existing = kind === "section" ? ".ltx_tag_section, .ltx_tag_appendix" : ".ltx_tag_figure, .ltx_tag_table";
  if (root.querySelector(existing)) return;
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  for (let node = walker.nextNode() as Text | null; node; node = walker.nextNode() as Text | null) {
    if (!node.data.trim()) continue;
    if (node.parentElement?.closest("math, svg, code, .pf-math, .katex")) return;
    const match = node.data.match(kind === "section" ? SECTION_LEAD : CAPTION_LEAD);
    if (!match?.[1]) return;
    const start = match[0].length - match[1].length;
    const lead = start ? node.splitText(start) : node;
    lead.splitText(match[1].length);
    const span = document.createElement("span");
    span.className = kind === "section" ? "pf-section-lead" : "pf-caption-lead";
    lead.replaceWith(span);
    span.append(lead);
    return;
  }
}

export function renderPaperLead(html: string, kind: "section" | "caption"): string {
  const template = document.createElement("template");
  template.innerHTML = html;
  markEditorialLead(template.content, kind);
  return template.innerHTML;
}

function markEditorialProse(root: DocumentFragment) {
  for (const heading of root.querySelectorAll("h1")) markEditorialLead(heading, "section");
  for (const caption of root.querySelectorAll("p, figcaption, caption")) {
    markEditorialLead(caption, "caption");
  }
}

export function renderEditorialMarkdown(md: string): string {
  const template = document.createElement("template");
  template.innerHTML = renderMarkdownWithMath(md);
  markEditorialProse(template.content);
  return template.innerHTML;
}

function readingBadge(index: number): HTMLSpanElement {
  const badge = document.createElement("span");
  badge.className = "pf-reading-index";
  badge.setAttribute("aria-hidden", "true");
  badge.textContent = String(index).padStart(2, "0");
  return badge;
}

function pointLead(item: Element) {
  const content = item.firstElementChild?.tagName === "P" ? item.firstElementChild : item;
  const strong = content.firstElementChild;
  if (strong?.tagName !== "STRONG" || !strong.textContent?.trim() || strong.textContent.length > 72) return;
  for (let node = content.firstChild; node && node !== strong; node = node.nextSibling) {
    if (node.nodeType !== Node.COMMENT_NODE && (node.nodeType !== Node.TEXT_NODE || node.textContent?.trim())) return;
  }
  const next = strong.nextSibling;
  const last = strong.lastChild;
  if (next instanceof Text && /^\s*[:：]/.test(next.data)) {
    return { strong, colon: next, body: next.data.replace(/^\s*[:：]\s*/, "") };
  }
  if (last instanceof Text && /[:：]\s*$/.test(last.data)) {
    return { strong, colon: last, body: last.data.replace(/\s*[:：]\s*$/, "") };
  }
}

function formatMonographList(list: Element, takeaways: boolean) {
  const items = Array.from(list.children).filter((item) => item.tagName === "LI");
  const leads = items.map(pointLead);
  if (!items.length || (!takeaways && (items.length < 2 || !leads.every(Boolean)))) return;

  list.classList.add(takeaways ? "pf-dd-takeaways" : "pf-dd-details");
  if (list.tagName === "UL") list.setAttribute("role", "list");
  items.forEach((item, index) => {
    const head = document.createElement("div");
    head.className = "pf-dd-point-head";
    if (takeaways) head.append(readingBadge(index + 1));
    const lead = leads[index];
    if (lead) {
      const paragraph = lead.strong.parentElement;
      lead.colon.data = lead.body;
      head.append(lead.strong);
      if (paragraph?.tagName === "P" && !paragraph.textContent?.trim() && !paragraph.children.length) paragraph.remove();
    }
    const body = document.createElement("div");
    body.className = "pf-dd-point-body";
    body.append(...item.childNodes);
    item.append(head, body);
  });
}

function formatMonograph(root: DocumentFragment, thesisLabel: string) {
  const blocks = Array.from(root.children);
  const introEnd = blocks.findIndex((node) => /^(H2|UL|OL)$/.test(node.tagName));
  const opening = introEnd < 0 ? blocks : blocks.slice(0, introEnd);
  const introStart = opening.findIndex((node) => /^(P|BLOCKQUOTE)$/.test(node.tagName));
  if (introStart >= 0) {
    const thesis = document.createElement("div");
    thesis.className = "pf-dd-thesis";
    const label = document.createElement("div");
    label.className = "pf-editorial-kicker";
    label.textContent = thesisLabel;
    thesis.append(label);
    opening[introStart]!.before(thesis);
    for (const paragraph of opening.slice(introStart)) {
      if (!/^(P|BLOCKQUOTE)$/.test(paragraph.tagName)) break;
      thesis.append(paragraph);
    }
  }

  let section = 0;
  for (const block of blocks) {
    if (block.tagName === "H2") {
      block.classList.add("pf-dd-section");
      const label = document.createElement("span");
      label.append(...block.childNodes);
      block.append(readingBadge(++section), label);
    } else if (block.tagName === "UL" || (section > 0 && block.tagName === "OL")) {
      formatMonographList(block, section === 0);
    }
  }
}

export function renderMonograph(md: string, thesisLabel: string): { lead: string; continuation: string } {
  const placeholder = "data-pf-essay-visual";
  const source = marked.lexer(md).map((token) => token.type === "code"
    ? token.raw
    : token.raw.replace(/`+[^`\n]+`+|<!--\s*INTERACTIVE_VISUAL\s*-->/gi,
      (match) => match.startsWith("`") ? match : `\n\n<div ${placeholder}=""></div>\n\n`)).join("");
  const template = document.createElement("template");
  template.innerHTML = renderMarkdownWithMath(source);
  markEditorialProse(template.content);
  formatMonograph(template.content, thesisLabel);
  const markers = Array.from(template.content.querySelectorAll(`[${placeholder}]`));
  const first = markers[0];
  let boundary: ChildNode | null = null;
  if (first) {
    let block: Node = first;
    while (block.parentNode && block.parentNode !== template.content) block = block.parentNode;
    boundary = block.nextSibling;
  } else {
    const blocks = Array.from(template.content.children);
    const h2 = blocks.findIndex((node) => node.tagName === "H2");
    const nextHeading = blocks.findIndex((node, index) => index > h2 && /^(H1|H2)$/.test(node.tagName));
    const lead = blocks.findIndex((node) => node.matches(".pf-dd-thesis, .pf-dd-takeaways"));
    boundary = h2 >= 0 ? blocks[nextHeading] ?? (lead >= 0 && lead < h2 ? blocks[h2]! : blocks[h2 + 2] ?? null)
      : blocks.filter((node) => node.matches(".pf-dd-thesis, .pf-dd-takeaways")).at(-1)?.nextSibling ?? null;
  }
  while (boundary instanceof Element && boundary.hasAttribute(placeholder)) boundary = boundary.nextSibling;
  markers.forEach((node) => node.remove());
  const tail = document.createElement("template");
  while (boundary) {
    const next: ChildNode | null = boundary.nextSibling;
    tail.content.append(boundary);
    boundary = next;
  }
  return { lead: template.innerHTML, continuation: tail.innerHTML };
}

export function renderInlineMathText(text: string): string {
  // Latin/digit boundaries exclude identifiers even when adjacent to Chinese prose.
  const pattern = /(?<![\\$])\$\$([\s\S]+?)\$\$(?!\$)|\\\[([\s\S]+?)\\\]|\\\((.+?)\\\)|(?<![\\$])\$([^\s$](?:[^$\n]*?[^\s$])?)\$(?![\d$])|(?<![\p{Script=Latin}\p{N}_\\{])([A-Za-z]_(?:\{[A-Za-z0-9]{1,12}\}|[A-Za-z0-9]))(?![\p{Script=Latin}\p{N}_}])/gu;
  let result = "";
  let end = 0;
  for (const match of text.matchAll(pattern)) {
    const [, dollars, brackets, parens, inline, subscript] = match;
    result += escapeHtml(text.slice(end, match.index)) + renderLatexInline(dollars ?? brackets ?? parens ?? inline ?? subscript ?? "", false);
    end = match.index + match[0].length;
  }
  return result + escapeHtml(text.slice(end));
}

export function renderLatexInline(latex: string, displayMode = true): string {
  if (!latex.trim()) return "";
  try {
    const html = katex.renderToString(latex.trim(), {
      displayMode,
      throwOnError: false,
      strict: "ignore",
    });
    return DOMPurify.sanitize(html, {
      ADD_TAGS: KATEX_ALLOWED_TAGS,
      ADD_ATTR: KATEX_ALLOWED_ATTR,
    });
  } catch {
    return `<code>${escapeHtml(latex)}</code>`;
  }
}

const SVG_PAPER_TAGS = [
  "svg",
  "g",
  "path",
  "line",
  "rect",
  "circle",
  "ellipse",
  "polygon",
  "polyline",
  "text",
  "tspan",
  "defs",
  "clipPath",
  "use",
  "image",
  "mask",
  "pattern",
  "marker",
  "symbol",
  "linearGradient",
  "radialGradient",
  "stop",
  "title",
];

const SVG_PAPER_ATTR = [
  "x",
  "y",
  "dx",
  "dy",
  "cx",
  "cy",
  "r",
  "rx",
  "ry",
  "x1",
  "y1",
  "x2",
  "y2",
  "points",
  "transform",
  "fill",
  "fill-opacity",
  "stroke",
  "stroke-width",
  "stroke-dasharray",
  "stroke-linecap",
  "stroke-linejoin",
  "stroke-opacity",
  "opacity",
  "font-size",
  "font-family",
  "font-weight",
  "font-style",
  "text-anchor",
  "dominant-baseline",
  "clip-path",
  "xlink:href",
  "preserveAspectRatio",
  "viewBox",
];

function restoreSpanTable(source: Element): void {
  if (source.closest("svg, math")) return;
  const table = document.createElement("table");
  const positiveSpan = /^[1-9]\d*$/;
  const copyAttributes = (from: Element, to: Element) => {
    for (const { name, value } of from.attributes) {
      if ((name === "colspan" || name === "rowspan") && !positiveSpan.test(value)) continue;
      to.setAttribute(name, value);
    }
  };
  const isGridContainer = (node: Element) =>
    [...node.childNodes].every((child) => child.nodeType !== Node.TEXT_NODE || !child.textContent?.trim());
  const appendRow = (sourceRow: Element, parent: HTMLElement) => {
    if (!sourceRow.matches(".ltx_tr") || !sourceRow.children.length || !isGridContainer(sourceRow)) return false;
    const row = document.createElement("tr");
    copyAttributes(sourceRow, row);
    for (const sourceCell of sourceRow.children) {
      if (!sourceCell.matches(".ltx_td, .ltx_th")) return false;
      const cell = document.createElement(sourceCell.matches(".ltx_th") ? "th" : "td");
      copyAttributes(sourceCell, cell);
      for (const name of sourceCell.classList) {
        const span = /^ltx_(colspan|rowspan)_([1-9]\d*)$/.exec(name);
        if (span?.[1] && span[2]) cell.setAttribute(span[1], span[2]);
      }
      cell.append(...[...sourceCell.childNodes].map((node) => node.cloneNode(true)));
      row.append(cell);
    }
    parent.append(row);
    return true;
  };
  if (!source.children.length || !isGridContainer(source)) return;
  for (const child of source.children) {
    const group = (["thead", "tbody", "tfoot"] as const).find((name) => child.matches(".ltx_" + name));
    if (!group) {
      if (!appendRow(child, table)) return;
      continue;
    }
    const section = document.createElement(group);
    copyAttributes(child, section);
    if (!isGridContainer(child) || ![...child.children].every((row) => appendRow(row, section))) return;
    table.append(section);
  }
  copyAttributes(source, table);
  table.classList.add("pf-span-table");
  source.replaceWith(table);
}

function normalizeLatexmlLayout(fragment: DocumentFragment): void {
  const excluded = "svg, img, math, .pf-math, .ltx_rule, [hidden]";
  for (const box of fragment.querySelectorAll<HTMLElement>(".ltx_inline-block[style]")) {
    const width = box.style?.width;
    const inSpanTable = box.closest("span.ltx_tabular :is(.ltx_td, .ltx_th)");
    if (!width || (!inSpanTable && !/^[+-]?0(?:\.0+)?[a-z%]*$/i.test(width))) continue;
    if (box.closest(excluded) || box.querySelector(excluded) || !/[^\s\p{Cc}\p{Cf}]/u.test(box.textContent ?? "")) continue;
    box.classList.add("pf-inline-width-auto");
  }
  for (const table of [...fragment.querySelectorAll("span.ltx_tabular")].reverse()) restoreSpanTable(table);
}

function renderPaperMath(latex: string, displayMode: boolean, hasMathmlFallback = false): DocumentFragment | null {
  try {
    let requiresTrust = false;
    // HTML-only output keeps selection offsets from counting hidden MathML and TeX.
    const rendered = katex.renderToString(latex, {
      displayMode,
      output: "html",
      throwOnError: hasMathmlFallback,
      strict: "ignore",
      maxSize: 100,
      trust: () => {
        requiresTrust = true;
        return false;
      },
    });
    // KaTeX can render denied commands as error text even in throw-on-error mode.
    if (hasMathmlFallback && requiresTrust) return null;
    return DOMPurify.sanitize(rendered, {
      ADD_TAGS: KATEX_ALLOWED_TAGS,
      ADD_ATTR: KATEX_ALLOWED_ATTR,
      FORBID_TAGS: [...FORBIDDEN_CONTENT_TAGS, "img"],
      RETURN_DOM_FRAGMENT: true,
    });
  } catch {
    return null;
  }
}

function normalizeAlgorithmLines(fragment: DocumentFragment): void {
  for (const line of fragment.querySelectorAll(".ltx_float_algorithm .ltx_listingline")) {
    if (line.querySelector(":scope > .pf-algorithm-statement")) continue;
    const statement = document.createElement("span");
    statement.className = "pf-algorithm-statement";
    const comments: HTMLElement[] = [];
    for (const node of [...line.childNodes]) {
      if (node instanceof HTMLElement && node.classList.contains("ltx_tag_listingline")) continue;
      if (node instanceof HTMLElement && node.style.float === "right") {
        node.classList.add("pf-algorithm-comment");
        comments.push(node);
        continue;
      }
      // Keep inline text, punctuation and math together as a single flex item.
      if (!statement.parentNode && node.textContent?.trim()) node.before(statement);
      statement.append(node);
    }
    if (!statement.parentNode && statement.childElementCount) line.append(statement);
    line.append(...comments);
  }
}

export function sanitizePaperHtml(rawHtml: string): string {
  if (!rawHtml) return "";
  const fragment = DOMPurify.sanitize(rawHtml, {
    ADD_TAGS: [...KATEX_ALLOWED_TAGS, ...SVG_PAPER_TAGS, "figure", "figcaption", "cite", "semantics"],
    ADD_DATA_URI_TAGS: ["feimage"],
    ADD_ATTR: [
      ...KATEX_ALLOWED_ATTR,
      ...SVG_PAPER_ATTR,
      "id",
      "href",
      "src",
      "srcset",
      "alt",
      "title",
      "colspan",
      "rowspan",
      "data-block-id",
      "data-latex",
      "data-display",
      "data-caption-preview",
      "data-missing-visual",
    ],
    FORBID_TAGS: FORBIDDEN_CONTENT_TAGS,
    RETURN_DOM_FRAGMENT: true,
  });
  if (!fragment) return "";

  normalizeLatexmlLayout(fragment);
  for (const el of fragment.querySelectorAll("span.pf-math[data-latex]")) {
    const latex = el.getAttribute("data-latex") ?? "";
    el.replaceChildren(renderPaperMath(latex, el.getAttribute("data-display") === "block") ?? latex);
  }
  for (const math of fragment.querySelectorAll(":is(.ltx_float_algorithm, .ltx_listing, .ltx_lstlisting) math")) {
    if (!fragment.contains(math) || math.closest(".pf-math, .katex")) continue;
    const latex = math.querySelector('annotation[encoding="application/x-tex"]')?.textContent?.trim() ||
      math.getAttribute("alttext")?.trim();
    if (!latex) continue;
    const displayMode = math.getAttribute("display") === "block";
    const rendered = renderPaperMath(latex, displayMode, true);
    if (!rendered) continue;
    const inline = document.createElement("span");
    inline.className = "pf-math";
    inline.dataset.latex = latex;
    if (displayMode) inline.dataset.display = "block";
    if (math.id) inline.id = math.id;
    inline.setAttribute("role", "math");
    inline.setAttribute("aria-label", latex);
    inline.append(rendered);
    math.replaceWith(inline);
  }
  normalizeAlgorithmLines(fragment);
  const template = document.createElement("template");
  template.content.append(fragment);
  return template.innerHTML;
}

export function sanitizeDiagramSvg(rawSvg: string): string {
  if (!rawSvg) return "";
  const fragment = DOMPurify.sanitize(rawSvg, {
    USE_PROFILES: { svg: true, svgFilters: true },
    // Mermaid's HTML labels need an SVG integration point, but only for inert text markup.
    ADD_TAGS: ["style", "foreignObject", "div", "span", "p", "br", "b", "strong", "i", "em"],
    HTML_INTEGRATION_POINTS: { foreignobject: true },
    FORBID_TAGS: ["script", "iframe", "object", "embed", "a", "image", "animate", "animateMotion", "animateTransform", "set"],
    FORBID_ATTR: ["href", "xlink:href", "src", "srcset"],
    RETURN_DOM_FRAGMENT: true,
  });
  if (!fragment) return "";
  for (const style of fragment.querySelectorAll("style")) {
    // Fail closed on CSS comments and escapes rather than rewriting ambiguous tokens.
    if (style.namespaceURI !== SVG_NS || hasUnsafeSvgCss(style.textContent ?? "")) style.remove();
  }
  const template = document.createElement("template");
  template.content.append(fragment);
  return template.innerHTML;
}

/**
 * Rewrite every internal `id` and `#id` fragment reference inside a sanitized SVG string
 * so inline and lightbox copies never collide on duplicate DOM IDs (e.g. arrowhead markers).
 */
export function rewriteSvgIds(svgHtml: string, suffix: string): string {
  if (!svgHtml || typeof DOMParser === "undefined") return svgHtml;
  try {
    const parser = new DOMParser();
    const doc = parser.parseFromString(svgHtml, "image/svg+xml");
    const svgEl = doc.documentElement;
    if (!svgEl || svgEl.nodeName.toLowerCase() !== "svg") return svgHtml;

    const idMap = new Map<string, string>();
    const allEls = [svgEl, ...Array.from(svgEl.querySelectorAll("*"))];
    for (const el of allEls) {
      const oldId = el.getAttribute("id");
      if (oldId) {
        const nextId = `${oldId}_${suffix}`;
        idMap.set(oldId, nextId);
        el.setAttribute("id", nextId);
      }
    }
    if (idMap.size === 0) return svgHtml;

    const replaceHashRefs = (val: string): string => {
      let out = val.replace(/url\(\s*(['"]?)#([^)'"\s]+)\1\s*\)/g, (m, q: string, id: string) => {
        const mapped = idMap.get(id);
        return mapped ? `url(${q}#${mapped}${q})` : m;
      });
      if (out.startsWith("#")) {
        const mapped = idMap.get(out.slice(1));
        if (mapped) out = `#${mapped}`;
      }
      return out;
    };

    for (const el of allEls) {
      if (el.nodeName.toLowerCase() === "style" && el.textContent) {
        let css = el.textContent;
        for (const [oldId, nextId] of idMap.entries()) {
          const escaped = oldId.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
          css = css.replace(new RegExp(`#${escaped}(?=[\\s{,:.)\\[]|$)`, "g"), `#${nextId}`);
        }
        el.textContent = css;
      }
      for (const attr of Array.from(el.attributes)) {
        if (attr.name === "id") continue;
        if (attr.name === "aria-labelledby" || attr.name === "aria-describedby") {
          const nextVal = attr.value
            .split(/\s+/)
            .map((tok) => idMap.get(tok) ?? tok)
            .join(" ");
          el.setAttribute(attr.name, nextVal);
        } else if (attr.value.includes("#")) {
          const nextVal = replaceHashRefs(attr.value);
          if (nextVal !== attr.value) {
            el.setAttribute(attr.name, nextVal);
          }
        }
      }
    }
    return new XMLSerializer().serializeToString(svgEl);
  } catch {
    return svgHtml;
  }
}

export function escapeHtml(str: string): string {
  return str
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}
