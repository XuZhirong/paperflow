"""Markdown (Obsidian/Feishu-ready) and BibTeX exporters for PaperFlow."""

from __future__ import annotations

import re
import unicodedata
from typing import Literal

from bs4 import BeautifulSoup

from .db import utc_now_iso
from .schemas import (
    Annotation,
    ExportResponse,
    PaperBlock,
    PaperDetail,
    PlaceholderItem,
)

_PH_TAG_RE = re.compile(r"<ph\s+id=[\"']([A-Za-z0-9_-]+)[\"']\s*/?>")
_CONFERENCE_HINTS: tuple[str, ...] = (
    "neurips",
    "nips",
    "icml",
    "iclr",
    "acl",
    "emnlp",
    "naacl",
    "cvpr",
    "iccv",
    "eccv",
    "aaai",
    "ijcai",
    "kdd",
    "sigir",
    "www",
    "thewebconf",
    "recsys",
    "osdi",
    "sosp",
    "nsdi",
    "mlsys",
    "asplos",
    "eurosys",
    "sigmod",
    "vldb",
    "icde",
    "chi",
    "uist",
    "conference",
    "proceedings",
    "symposium",
    "workshop",
)
_COLOR_LABELS: dict[str, str] = {
    "yellow": "黄色",
    "blue": "蓝色",
    "green": "绿色",
    "pink": "粉色",
    "purple": "紫色",
}


def _slugify(value: str, fallback: str = "paper") -> str:
    normalized = unicodedata.normalize("NFKD", value)
    ascii_only = normalized.encode("ascii", "ignore").decode("ascii")
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", ascii_only).strip("-._")
    cleaned = re.sub(r"-{2,}", "-", cleaned)
    return (cleaned[:64].rstrip("-._") or fallback).lower()


def _yaml_scalar(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("\r", " ").replace("\n", " ")
    return f'"{escaped}"'


def _strip_html_text(raw_html: str) -> str:
    if not raw_html:
        return ""
    return BeautifulSoup(raw_html, "lxml").get_text(" ", strip=True)


def _format_placeholder_for_markdown(item: PlaceholderItem) -> str:
    if item.kind == "math":
        latex = (item.latex or item.summary or "").strip()
        if not latex:
            latex = _strip_html_text(item.raw_html)
        if not latex:
            return ""
        # Strip outer math delimiters before wrapping cleanly for Markdown / KaTeX.
        stripped = latex
        is_display = 'display="block"' in item.raw_html.lower() or "ltx_equation" in item.raw_html.lower()
        if stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4:
            stripped = stripped[2:-2].strip()
            is_display = True
        elif stripped.startswith("$") and stripped.endswith("$") and len(stripped) > 2:
            stripped = stripped[1:-1].strip()
        elif stripped.startswith(r"\[") and stripped.endswith(r"\]"):
            stripped = stripped[2:-2].strip()
            is_display = True
        elif stripped.startswith(r"\(") and stripped.endswith(r"\)"):
            stripped = stripped[2:-2].strip()
        return f"$${stripped}$$" if is_display else f"${stripped}$"

    if item.kind == "code":
        code_text = (item.summary or _strip_html_text(item.raw_html)).strip()
        if not code_text:
            return ""
        if "`" in code_text:
            return f"`` {code_text} ``"
        return f"`{code_text}`"

    label = (item.summary or _strip_html_text(item.raw_html)).strip()
    return label


def render_block_markdown_with_latex(
    text: str, placeholders: list[PlaceholderItem]
) -> str:
    """Restore `<ph id="..."/>` placeholders into Obsidian/Feishu Markdown with raw LaTeX."""
    if not text:
        return ""
    lookup = {item.id: item for item in placeholders}

    def _replace(match: re.Match[str]) -> str:
        item = lookup.get(match.group(1))
        if item is None:
            return ""
        return _format_placeholder_for_markdown(item)

    rendered = _PH_TAG_RE.sub(_replace, text)
    return re.sub(r"[ \t]{2,}", " ", rendered).strip()


def _escape_bibtex_value(text: str) -> str:
    cleaned = " ".join(text.split())
    cleaned = cleaned.replace("&", r"\&").replace("%", r"\%").replace("#", r"\#")
    return cleaned


def _build_cite_key(paper: PaperDetail) -> str:
    author_part = "paper"
    if paper.authors:
        first_author = paper.authors[0].strip()
        if "," in first_author:
            surname = first_author.split(",", 1)[0].strip()
        else:
            tokens = first_author.split()
            surname = tokens[-1] if tokens else "paper"
        author_slug = re.sub(r"[^A-Za-z0-9]", "", surname).lower()
        if author_slug:
            author_part = author_slug

    year_part = str(paper.year) if paper.year else ""
    if not year_part and paper.arxiv_id:
        m = re.match(r"^(\d{2})\d{2}\.", paper.arxiv_id)
        if m:
            year_part = f"20{m.group(1)}"

    stop_words = {"a", "an", "the", "on", "of", "for", "in", "to", "with", "via", "towards", "toward"}
    title_word = ""
    for tok in re.findall(r"[A-Za-z0-9]+", paper.title or ""):
        low = tok.lower()
        if low not in stop_words and len(low) >= 2:
            title_word = low
            break

    key = f"{author_part}{year_part}{title_word}"
    if not key or key == "paper":
        key = re.sub(r"[^A-Za-z0-9_]", "", paper.id) or "paperflow_entry"
    return key


def _synthesize_bibtex(paper: PaperDetail) -> str:
    if paper.bibtex and paper.bibtex.strip().startswith("@"):
        return paper.bibtex.strip()

    cite_key = _build_cite_key(paper)
    venue = (paper.venue or "").strip()
    is_conf = any(hint in venue.lower() for hint in _CONFERENCE_HINTS) if venue else False
    entry_type = "inproceedings" if is_conf else "article"

    fields: list[tuple[str, str]] = []
    title = _escape_bibtex_value(paper.title or paper.input_raw)
    fields.append(("title", f"{{{title}}}"))

    if paper.authors:
        authors_str = " and ".join(_escape_bibtex_value(a) for a in paper.authors if a.strip())
        if authors_str:
            fields.append(("author", authors_str))

    year = paper.year
    if year is None and paper.arxiv_id:
        m = re.match(r"^(\d{2})\d{2}\.", paper.arxiv_id)
        if m:
            year = int(f"20{m.group(1)}")
    if year is not None:
        fields.append(("year", str(year)))

    if venue:
        fields.append(("booktitle" if is_conf else "journal", _escape_bibtex_value(venue)))
    elif paper.arxiv_id:
        fields.append(("journal", f"arXiv preprint arXiv:{paper.arxiv_id}"))

    if paper.arxiv_id:
        fields.append(("eprint", paper.arxiv_id))
        fields.append(("archivePrefix", "arXiv"))
    if paper.doi:
        fields.append(("doi", paper.doi.strip()))

    url = paper.original_url or paper.source_url
    if not url and paper.arxiv_id:
        url = f"https://arxiv.org/abs/{paper.arxiv_id}"
    if url:
        fields.append(("url", url.strip()))

    lines = [f"@{entry_type}{{{cite_key},"]
    for idx, (k, v) in enumerate(fields):
        comma = "," if idx < len(fields) - 1 else ""
        lines.append(f"  {k} = {{{v}}}{comma}")
    lines.append("}")
    return "\n".join(lines)


def _export_filename(paper: PaperDetail, ext: str) -> str:
    if paper.arxiv_id:
        base = _slugify(f"arxiv-{paper.arxiv_id}", fallback=paper.id)
    elif paper.title:
        base = _slugify(paper.title, fallback=paper.id)
    else:
        base = _slugify(paper.id, fallback="paper")
    return f"{base}.{ext}"


def export_paper_bibtex(paper: PaperDetail) -> ExportResponse:
    """Export a clean BibTeX entry (using fetched BibTeX when present or synthesized metadata)."""
    content = _synthesize_bibtex(paper) + "\n"
    return ExportResponse(
        filename=_export_filename(paper, "bib"),
        mime_type="application/x-bibtex; charset=utf-8",
        content=content,
    )


def export_paper_markdown(
    paper: PaperDetail,
    blocks: list[PaperBlock],
    annotations: list[Annotation],
) -> ExportResponse:
    """Export Obsidian/Feishu-ready Markdown with frontmatter, AI overview, annotations, and BibTeX."""
    lines: list[str] = ["---"]
    lines.append(f"title: {_yaml_scalar(paper.title or paper.input_raw)}")
    if paper.title_zh:
        lines.append(f"title_zh: {_yaml_scalar(paper.title_zh)}")
    if paper.authors:
        lines.append("authors:")
        for author in paper.authors:
            lines.append(f"  - {_yaml_scalar(author)}")
    else:
        lines.append("authors: []")
    if paper.year is not None:
        lines.append(f"year: {paper.year}")
    if paper.venue:
        lines.append(f"venue: {_yaml_scalar(paper.venue)}")
    if paper.arxiv_id:
        lines.append(f"arxiv_id: {_yaml_scalar(paper.arxiv_id)}")
    if paper.doi:
        lines.append(f"doi: {_yaml_scalar(paper.doi)}")
    source_link = paper.original_url or paper.source_url or (
        f"https://arxiv.org/abs/{paper.arxiv_id}" if paper.arxiv_id else None
    )
    if source_link:
        lines.append(f"url: {_yaml_scalar(source_link)}")
    if paper.tags:
        lines.append("tags:")
        for tag in paper.tags:
            lines.append(f"  - {_yaml_scalar(tag)}")
    else:
        lines.append("tags: []")
    lines.append(f"reading_status: {_yaml_scalar(paper.reading_status)}")
    lines.append(f"starred: {'true' if paper.starred else 'false'}")
    lines.append(f"exported_at: {_yaml_scalar(utc_now_iso())}")
    lines.append("---")
    lines.append("")

    # Title & metadata header
    lines.append(f"# {paper.title or paper.input_raw}")
    if paper.title_zh:
        lines.append(f"\n> {paper.title_zh}")

    meta_parts: list[str] = []
    if paper.authors:
        author_preview = ", ".join(paper.authors[:8])
        if len(paper.authors) > 8:
            author_preview += f" et al. ({len(paper.authors)} authors)"
        meta_parts.append(f"**作者**：{author_preview}")
    if paper.year:
        meta_parts.append(f"**年份**：{paper.year}")
    if paper.venue:
        meta_parts.append(f"**发表**：{paper.venue}")
    if paper.arxiv_id:
        ver = paper.arxiv_version or ""
        meta_parts.append(
            f"**arXiv**：[{paper.arxiv_id}{ver}](https://arxiv.org/abs/{paper.arxiv_id})"
        )
    if meta_parts:
        lines.append("")
        lines.append(" · ".join(meta_parts))

    # AI Overview / TL;DR
    lines.append("\n## AI 导读与核心总结")
    if paper.overview:
        ov = paper.overview
        if ov.one_line_summary:
            lines.append(f"\n**TL;DR**：{ov.one_line_summary}")
        if ov.problem_statement:
            lines.append(f"\n**研究问题**：{ov.problem_statement}")
        if ov.core_method:
            lines.append(f"\n**核心方法**：{ov.core_method}")
        if ov.key_contributions:
            lines.append("\n**核心贡献**：")
            for item in ov.key_contributions:
                lines.append(f"- {item}")
        if ov.key_results:
            lines.append("\n**关键实验结论**：")
            for item in ov.key_results:
                lines.append(f"- {item}")
        if ov.limitations:
            lines.append("\n**局限性**：")
            for item in ov.limitations:
                lines.append(f"- {item}")
    elif paper.one_line_summary or (paper.brief and paper.brief.summary_zh):
        tldr = paper.one_line_summary or (paper.brief.one_line_summary_zh if paper.brief else "")
        if tldr:
            lines.append(f"\n**TL;DR**：{tldr}")
        if paper.brief and paper.brief.summary_zh:
            lines.append(f"\n{paper.brief.summary_zh}")
    else:
        lines.append("\n*尚未生成 AI 导读。*")

    if paper.abstract_zh or paper.abstract_en:
        lines.append("\n## 摘要")
        if paper.abstract_zh:
            lines.append(f"\n{paper.abstract_zh}")
        if paper.abstract_en:
            lines.append(f"\n> {paper.abstract_en}")

    # User Highlights & Annotations
    lines.append("\n## 高亮与批注")
    block_map = {b.block_id: b for b in blocks}
    if not annotations:
        lines.append("\n*暂无高亮与批注。*")
    else:
        sorted_anns = sorted(
            annotations,
            key=lambda a: (
                block_map[a.block_id].order_index if a.block_id in block_map else 10**9,
                a.start_offset,
                a.created_at,
            ),
        )
        for idx, ann in enumerate(sorted_anns, start=1):
            blk = block_map.get(ann.block_id)
            sec_title = blk.section_title if blk else ""
            if ann.kind == "insight" or not ann.block_id:
                lines.append(f"\n### {idx}. 解读笔记（{sec_title or '全篇'}）")
            else:
                color_zh = _COLOR_LABELS.get(ann.color, ann.color)
                lines.append(f"\n### {idx}. {sec_title or ann.block_id}（{color_zh}高亮 · `{ann.block_id}`）")

            if ann.selected_text.strip():
                lines.append(f"\n**摘录**：`{ann.selected_text.strip()}`")

            if blk is not None:
                en_md = render_block_markdown_with_latex(blk.en_text, blk.placeholders)
                zh_raw = blk.active_zh_text()
                zh_md = (
                    render_block_markdown_with_latex(zh_raw, blk.placeholders) if zh_raw else ""
                )
                if en_md:
                    lines.append("\n**原文（EN）**：")
                    lines.append(f"> {en_md}")
                if zh_md:
                    lines.append("\n**译文（ZH）**：")
                    lines.append(f"> {zh_md}")

            if ann.note_md.strip():
                lines.append("\n**个人批注**：")
                lines.append(ann.note_md.strip())

    # BibTeX snippet
    lines.append("\n## BibTeX")
    lines.append("\n```bibtex")
    lines.append(_synthesize_bibtex(paper))
    lines.append("```")
    lines.append("")

    return ExportResponse(
        filename=_export_filename(paper, "md"),
        mime_type="text/markdown; charset=utf-8",
        content="\n".join(lines),
    )


def export_paper(
    paper: PaperDetail,
    blocks: list[PaperBlock],
    annotations: list[Annotation],
    fmt: Literal["markdown", "bibtex"],
) -> ExportResponse:
    """Dispatch paper export to Markdown or BibTeX formatter."""
    if fmt == "markdown":
        return export_paper_markdown(paper, blocks, annotations)
    if fmt == "bibtex":
        return export_paper_bibtex(paper)
    raise ValueError(f"Unsupported export format: {fmt!r}")
