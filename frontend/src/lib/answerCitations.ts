import { splitSectionLabel } from "./labels";

const BLOCK_ID = String.raw`b_(?:\d{3,}|[0-9a-f]{6,})(?![\w-])`;
const CITATION = String.raw`\[\s*${BLOCK_ID}(?:\s*[,，]\s*${BLOCK_ID})*\s*\]`;
const CITATION_RUN = new RegExp(String.raw`([ \t]*)(${CITATION}(?:[ \t]*${CITATION})*)([ \t]*)`, "g");
const CITATION_ONLY = new RegExp(String.raw`^\s*${CITATION}(?:\s*${CITATION})*\s*$`);
const BLOCK_IDS = new RegExp(BLOCK_ID, "g");
const CITE_BUTTON = "button[data-pf-cite-block]";

interface InlineCitation {
  label: string;
  excerpt?: string;
  group?: string;
}

export function sectionCitationLabel(title?: string | null): string {
  const { number, title: name } = splitSectionLabel(title ?? "");
  return number ? `§${number}` : name || "正文";
}

export function citationExcerpt(text: string): string {
  const excerpt = text.replace(CITATION_RUN, " ").replace(/\s+/g, " ").trim();
  return excerpt.length > 150 ? `${excerpt.slice(0, 149).trimEnd()}…` : excerpt;
}

// Work on sanitized Markdown HTML so citation labels and excerpts only enter the DOM as text.
export function renderAnswerCitations(
  html: string,
  resolve?: (id: string) => InlineCitation | undefined,
): string {
  if (!html.includes("b_") && !html.includes("data-pf-cite-block")) return html;

  const template = document.createElement("template");
  template.innerHTML = html;
  for (const element of template.content.querySelectorAll("[data-pf-cite-block]")) {
    element.removeAttribute("data-pf-cite-block");
  }
  for (const code of template.content.querySelectorAll("code:not(pre code, .katex code)")) {
    if (CITATION_ONLY.test(code.textContent ?? "")) code.replaceWith(code.textContent ?? "");
  }
  template.content.normalize();
  const walker = document.createTreeWalker(template.content, NodeFilter.SHOW_TEXT);
  const nodes: Text[] = [];
  for (let node = walker.nextNode(); node; node = walker.nextNode()) nodes.push(node as Text);

  for (const node of nodes) {
    if (node.parentElement?.closest("pre, code, .katex")) continue;
    const matches = [...node.data.matchAll(CITATION_RUN)];
    if (!matches.length) continue;
    const replacement = document.createDocumentFragment();
    const insideControl = node.parentElement?.closest("a, button");
    let end = 0;
    for (const match of matches) {
      const [run, leading = "", refs = "", trailing = ""] = match;
      const start = match.index;
      replacement.append(node.data.slice(end, start));
      end = start + run.length;
      let previousGroup: string | undefined;
      for (const [id] of refs.matchAll(BLOCK_IDS)) {
        const cite = insideControl ? undefined : resolve?.(id);
        if (!cite) continue;
        const group = cite.group ?? cite.label;
        if (group === previousGroup) continue;
        replacement.append(previousGroup === undefined ? leading : " ");
        previousGroup = group;
        const button = document.createElement("button");
        button.type = "button";
        button.className = "pf-inline-citation";
        button.dataset.pfCiteBlock = id;
        button.textContent = cite.label;
        if (cite.excerpt) button.title = cite.excerpt;
        replacement.append(button);
      }
      if (previousGroup !== undefined) {
        replacement.append(trailing);
      } else {
        const before = node.data[start - 1] ?? node.previousSibling?.textContent?.at(-1);
        const after = node.data[end] ?? node.nextSibling?.textContent?.[0];
        if ((leading || trailing) && before && after &&
            !/[([{（【\s]/.test(before) && !/[.,;:!?)}\]，。；：！？、）】\s]/.test(after)) {
          replacement.append(" ");
        }
      }
    }
    replacement.append(node.data.slice(end));
    node.replaceWith(replacement);
  }
  return template.innerHTML;
}

export function inlineCitationBlock(target: EventTarget | null): string | undefined {
  return target instanceof Element ? target.closest<HTMLButtonElement>(CITE_BUTTON)?.dataset.pfCiteBlock : undefined;
}
