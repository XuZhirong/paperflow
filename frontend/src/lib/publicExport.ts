import type { ExportResponse, PaperStateSnapshot } from "../types/api";

function bibtexValue(value: string): string {
  return value.replace(/[{}\\%&#_$^~]/g, (character) => `\\${character}`).replace(/\s+/g, " ");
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

  const lines = [`# ${paper.title_zh || paper.title}`];
  if (paper.title_zh) lines.push(paper.title);
  if (paper.authors.length) lines.push(paper.authors.join(", "));
  if (paper.abstract_zh || paper.abstract_en) lines.push("## 摘要", paper.abstract_zh || paper.abstract_en);
  if (paper.blog_md) lines.push("## 解读", paper.blog_md);
  for (const block of blocks) {
    if (block.kind === "title" || block.kind === "abstract") continue;
    const translation = (block.active_zh_version === "polished" ? block.polished_zh : block.draft_zh) || block.draft_zh;
    const source = block.en_text || block.en_plain;
    if (block.kind === "heading") {
      lines.push(`${"#".repeat(Math.min(6, Math.max(2, block.section_level + 1)))} ${translation || source}`);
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
