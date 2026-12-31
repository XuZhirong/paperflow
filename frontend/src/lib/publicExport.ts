import type { ExportResponse, PaperStateSnapshot, PlaceholderItem } from "../types/api";
import { safeHttpUrl } from "./citationParser";

const PH_TAG_RE =
  /<ph\b[^>]*?\bid\s*=\s*(?:"([^"]+)"|'([^']+)'|([^\s/>]+))[^>]*?(?:\/\s*>|>([\s\S]*?)<\/ph\s*>)/gi;

function bibtexValue(value: string): string {
  return value.replace(/[{}\\%&#_$^~]/g, (character) => `\\${character}`).replace(/\s+/g, " ");
}

function stripHtmlText(rawHtml: string): string {
  if (!rawHtml) return "";
  if (typeof document !== "undefined") {
    const template = document.createElement("template");
    template.innerHTML = rawHtml;
    template.content.querySelectorAll("script, style").forEach((node) => node.remove());
    return (template.content.textContent ?? "").replace(/\s+/g, " ").trim();
  }
  return rawHtml
    .replace(/<(script|style)\b[^>]*>[\s\S]*?<\/\1>/gi, " ")
    .replace(/<br\s*\/?>/gi, " ")
    .replace(/<[^>]+>/g, " ")
    .replace(/&nbsp;/gi, " ")
    .replace(/&amp;/gi, "&")
    .replace(/&lt;/gi, "<")
    .replace(/&gt;/gi, ">")
    .replace(/&quot;/gi, '"')
    .replace(/&#39;|&#x27;/gi, "'")
    .replace(/\s+/g, " ")
    .trim();
}

function extractSafeLinkHref(rawHtml: string): string | null {
  if (!rawHtml) return null;
  if (typeof document !== "undefined") {
    const template = document.createElement("template");
    template.innerHTML = rawHtml;
    const href = template.content.querySelector("a[href]")?.getAttribute("href");
    return href ? (safeHttpUrl(href) ?? null) : null;
  }
  const match = rawHtml.match(/<a\b[^>]*\bhref\s*=\s*(?:"([^"]+)"|'([^']+)'|([^\s>]+))/i);
  const rawHref = match?.[1] ?? match?.[2] ?? match?.[3];
  return rawHref ? (safeHttpUrl(rawHref) ?? null) : null;
}

function formatPlaceholderForMarkdown(item: PlaceholderItem, inlineText: string): string {
  if (item.kind === "math") {
    const raw = (item.latex || item.summary || stripHtmlText(item.raw_html) || inlineText).trim();
    if (!raw) return "";
    let stripped = raw;
    let isDisplay =
      /display\s*=\s*["']?block["']?/i.test(item.raw_html) ||
      /\bltx_equation(?:group)?\b/i.test(item.raw_html);
    if (stripped.startsWith("$$") && stripped.endsWith("$$") && stripped.length > 4) {
      stripped = stripped.slice(2, -2).trim();
      isDisplay = true;
    } else if (stripped.startsWith("$") && stripped.endsWith("$") && stripped.length > 2) {
      stripped = stripped.slice(1, -1).trim();
    } else if (stripped.startsWith("\\[") && stripped.endsWith("\\]") && stripped.length > 4) {
      stripped = stripped.slice(2, -2).trim();
      isDisplay = true;
    } else if (stripped.startsWith("\\(") && stripped.endsWith("\\)") && stripped.length > 4) {
      stripped = stripped.slice(2, -2).trim();
    }
    if (!stripped) return "";
    return isDisplay ? `$$${stripped}$$` : `$${stripped}$`;
  }

  if (item.kind === "code") {
    const codeText = (item.summary || stripHtmlText(item.raw_html) || inlineText).trim();
    if (!codeText) return "";
    const backtickRuns = codeText.match(/`+/g);
    if (backtickRuns) {
      const maxRun = Math.max(...backtickRuns.map((run) => run.length));
      const fence = "`".repeat(maxRun + 1);
      return `${fence} ${codeText} ${fence}`;
    }
    return `\`${codeText}\``;
  }

  if (item.kind === "link") {
    const label = (item.summary || stripHtmlText(item.raw_html) || inlineText).trim();
    const href = extractSafeLinkHref(item.raw_html);
    if (href) {
      if (!label || label === href) return href;
      const safeLabel = label.replace(/([[\]])/g, "\\$1");
      const safeHref = href.replace(/\(/g, "%28").replace(/\)/g, "%29");
      return `[${safeLabel}](${safeHref})`;
    }
    return label;
  }

  const summary = item.summary?.trim() ?? "";
  if (item.kind === "inline_html" && summary === "[Uncaptioned image]") return "";
  return (summary || stripHtmlText(item.raw_html) || inlineText).trim();
}

export function renderMarkdownPlaceholders(
  text: string,
  placeholders: readonly PlaceholderItem[] = [],
  options: { preserveWhitespace?: boolean } = {},
): string {
  if (!text) return "";
  const lookup = new Map(placeholders.map((item) => [item.id, item]));
  const rendered = text.replace(
    PH_TAG_RE,
    (_tag, doubleQuoted?: string, singleQuoted?: string, unquoted?: string, content?: string) => {
      const id = doubleQuoted ?? singleQuoted ?? unquoted ?? "";
      const inlineText = content?.trim() ?? "";
      const item = lookup.get(id);
      if (!item) return inlineText;
      return formatPlaceholderForMarkdown(item, inlineText);
    },
  );
  if (options.preserveWhitespace) return rendered.trim();
  return rendered.replace(/[ \t]{2,}/g, " ").replace(/^[ \t]+|[ \t]+$/gm, "").trim();
}

export function exportPublicPaper(snapshot: PaperStateSnapshot, format: "markdown" | "bibtex"): ExportResponse {
  const { paper, blocks, annotations } = snapshot;
  if (format === "bibtex") {
    const fields = [
      ["title", paper.title], ["author", paper.authors.join(" and ")], ["year", paper.year?.toString()],
      ["doi", paper.doi], ["eprint", paper.arxiv_id], ["archivePrefix", paper.arxiv_id ? "arXiv" : null],
      ["url", paper.original_url ?? paper.source_url],
    ].filter((field): field is [string, string] => Boolean(field[1]));
    const fallback = `@misc{${paper.id},\n${fields.map(([key, value]) => `  ${key} = {${bibtexValue(value)}}`).join(",\n")}\n}\n`;
    return { filename: `${paper.id}.bib`, mime_type: "application/x-bibtex", content: paper.bibtex || fallback };
  }

  const titlePlaceholders = blocks.find((block) => block.kind === "title")?.placeholders ?? [];
  const abstractPlaceholders = blocks.find((block) => block.kind === "abstract")?.placeholders ?? [];
  const resolvedTitleZh = paper.title_zh ? renderMarkdownPlaceholders(paper.title_zh, titlePlaceholders) : "";
  const resolvedTitleEn = renderMarkdownPlaceholders(paper.title, titlePlaceholders);
  const resolvedAbstract = renderMarkdownPlaceholders(
    paper.abstract_zh || paper.abstract_en || "",
    abstractPlaceholders,
  );

  const lines = [`# ${resolvedTitleZh || resolvedTitleEn}`];
  if (resolvedTitleZh && resolvedTitleEn && resolvedTitleZh !== resolvedTitleEn) lines.push(resolvedTitleEn);
  if (paper.authors.length) lines.push(paper.authors.join(", "));
  if (resolvedAbstract) lines.push("## 摘要", resolvedAbstract);
  if (paper.blog_md) lines.push("## 解读", paper.blog_md);
  for (const block of blocks) {
    if (block.kind === "title" || block.kind === "abstract") continue;
    const rawTranslation =
      (block.active_zh_version === "polished" ? block.polished_zh : block.draft_zh) || block.draft_zh || "";
    const rawSource = block.en_text || block.en_plain || "";
    const preserveWhitespace = block.kind === "passthrough" || block.dom_tag === "pre";
    const translation = renderMarkdownPlaceholders(rawTranslation, block.placeholders, { preserveWhitespace });
    const source = renderMarkdownPlaceholders(rawSource, block.placeholders, { preserveWhitespace });
    if (block.kind === "heading") {
      const heading = translation || source;
      if (heading) lines.push(`${"#".repeat(Math.min(6, Math.max(2, block.section_level + 1)))} ${heading}`);
    } else {
      if (source) lines.push(source);
      if (translation && translation !== source) lines.push(translation);
    }
  }
  if (annotations.length) {
    lines.push("## 笔记与高亮");
    for (const note of annotations) {
      if (note.selected_text) lines.push(note.selected_text.split("\n").map((line) => `> ${line}`).join("\n"));
      if (note.note_md) lines.push(note.note_md);
    }
  }
  return { filename: `${paper.id}.md`, mime_type: "text/markdown; charset=utf-8", content: `${lines.join("\n\n")}\n` };
}
