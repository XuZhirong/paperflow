"""Deterministic completeness checks for the structured reader body."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import pymupdf
from bs4 import BeautifulSoup

from backend.config import get_paper_assets_dir
from backend.schemas import PaperBlock, QualityIssue, QualitySeverity
from backend.security import PAPER_ASSET_PATH_RE, RASTER_DATA_URL_RE

from .dom_extractor import _has_visual_body, _plain_without_annotations, _svg_image_href
from .pdf_visuals import (
    _classify_visual_block,
    _find_orphan_captions,
    _is_caption_like_block,
    _parse_caption_identity,
    _rect_containment,
    _scan_pdf,
    _visual_block_kind,
)
from .pymupdf_lock import open_pdf
from .tex_engine import extract_tex_structure

_ROMAN_NUMBERS = {
    roman: str(number) for number, roman in enumerate(
        ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X",
         "XI", "XII", "XIII", "XIV", "XV", "XVI", "XVII", "XVIII", "XIX", "XX"),
        start=1,
    )
}
INTEGRITY_ISSUE_CODES = frozenset({
    "missing_visual", "broken_image_asset", "orphan_caption", "dangling_internal_ref",
    "tex_integrity_unavailable", "tex_visual_gap", "tex_section_gap", "pdf_integrity_unavailable",
    "pdf_visual_gap", "pdf_section_gap", "pdf_text_truncation", "pdf_text_divergence",
})
TEX_PDF_SAME_VERSION = "tex_pdf_same_version"


def tex_matches_origin_pdf(issues: list[QualityIssue]) -> bool:
    codes = {issue.code for issue in issues}
    return TEX_PDF_SAME_VERSION in codes and "pdf_text_divergence" not in codes
_NON_BODY_BOOKMARKS = {
    "abstract", "references", "bibliography", "acknowledgments", "acknowledgements",
    "author list", "contents", "table of contents", "title",
}
_BOOKMARK_PREFIX_RE = re.compile(r"^(?:[ivxlcdm]+|\d+(?:\.\d+)*|[a-z])(?:[.)]|\s)+", re.IGNORECASE)
_FLAT_SUBSECTION_RE = re.compile(r"^(?:\d+|[a-z])\.\d+", re.IGNORECASE)


def _is_body_level1_bookmark(title: str) -> bool:
    cleaned = " ".join(title.strip().split())
    if not cleaned or _FLAT_SUBSECTION_RE.match(cleaned):
        return False
    folded = cleaned.casefold()
    stripped = _BOOKMARK_PREFIX_RE.sub("", folded).strip()
    return folded not in _NON_BODY_BOOKMARKS and (not stripped or stripped not in _NON_BODY_BOOKMARKS)


def _normalize_visual_number(number: str) -> str:
    if number in _ROMAN_NUMBERS:
        return _ROMAN_NUMBERS[number]
    # Keep boundaries between numeric components (e.g. 1.12 is not 11.2).
    return re.sub(r"(?<=[a-z])\.(?=\d)", "", number.lower().replace("-", "."))


def _asset_is_available(url: str, paper_id: str, assets_dir: Path) -> bool:
    if RASTER_DATA_URL_RE.fullmatch(url):
        return True
    local = PAPER_ASSET_PATH_RE.fullmatch(url)
    if not local or local["paper_id"] != paper_id:
        return False
    try:
        path = (assets_dir / local["asset"]).resolve()
        return path.is_relative_to(assets_dir) and path.is_file() and path.stat().st_size > 0
    except (OSError, RuntimeError):
        return False


def _visual_severity(missing: int, expected: int) -> QualitySeverity:
    return "fail" if expected >= 2 and missing * 2 >= expected else "warn"


def _is_complete_pdf_scan(scan: dict[str, Any]) -> bool:
    page_count = scan.get("page_count")
    pages = scan.get("page_text_blocks")
    return (
        type(page_count) is int
        and page_count >= 0
        and isinstance(scan.get("outline"), list)
        and isinstance(pages, dict)
        and len(pages) == page_count
        and all(isinstance(pages.get(n), list) for n in range(1, page_count + 1))
    )


def _read_pdf_scan(path: Path) -> dict[str, Any]:
    with open_pdf(path) as pdf:
        return _scan_pdf(pdf)


def verify_cross_source_integrity(
    paper_id: str,
    blocks: list[PaperBlock],
    *,
    tex_source_path: Path | None = None,
    origin_pdf_path: Path | None = None,
    data_dir: Path | None = None,
    pdf_scan_cache: dict[str, Any] | None = None,
) -> list[QualityIssue]:
    """Return audit issues for the final HTML, using whichever original sources are available."""
    issues: list[QualityIssue] = []

    def add(code: str, severity: QualitySeverity, message: str, count: int = 1, sample: str | None = None) -> None:
        issues.append(QualityIssue(code=code, severity=severity, message=message, count=count, sample=sample))

    assets_dir = get_paper_assets_dir(paper_id, data_dir=data_dir).resolve()
    targets = {i: target for i in range(len(blocks)) if (target := _classify_visual_block(blocks, i))}
    expected_html: Counter[str] = Counter()
    valid_html: Counter[str] = Counter()
    numbered_html: set[tuple[str, str]] = set()
    html_chars = 0
    html_chars_without_math = 0
    figure_crops: dict[int, list[pymupdf.Rect]] = defaultdict(list)
    missing_blocks: list[str] = []
    broken_images: list[str] = []
    anchor_ids: set[str] = set()
    internal_refs: set[str] = set()
    for idx, block in enumerate(blocks):
        if anchor := block.dom_attrs.get("id"):
            anchor_ids.add(anchor)
        if block.kind == "heading" and block.section_id:
            anchor_ids.add(block.section_id)
        dom = BeautifulSoup(block.en_html, "lxml")
        anchor_ids.update(str(tag["id"]) for tag in dom.find_all(id=True))
        internal_refs.update(
            unquote(str(ref["href"])[1:]) for ref in dom.select('a[href^="#"]') if ref["href"] != "#"
        )
        invalid_images = [
            url or block.block_id
            for tag in dom.find_all(["img", "image"])
            if not _asset_is_available(
                url := str(tag.get("src", "")).strip() if tag.name == "img" else _svg_image_href(tag),
                paper_id,
                assets_dir,
            )
        ]
        broken_images.extend(invalid_images)
        target = targets.get(idx)
        kind = target.kind if target else _visual_block_kind(block) or block.dom_attrs.get("text_visual_kind")
        marked_missing = bool(
            block.dom_attrs.get("data-missing-visual")
            or dom.find(attrs={"data-missing-visual": True})
        )
        missing = marked_missing or bool(kind and (invalid_images or not _has_visual_body(dom)))
        raster_figure = False
        if kind == "figure" and not missing and block.dom_attrs.get("visual_source") == "vlm_crop":
            if crop := block.dom_attrs.get("pdf_crop_rect"):
                try:
                    page_no = int(block.dom_attrs.get("pdf_page", ""))
                    rect = pymupdf.Rect(json.loads(crop))
                    if page_no > 0 and rect.is_valid and not (rect.is_empty or rect.is_infinite):
                        figure_crops[page_no].append(rect)
                        raster_figure = True
                except (TypeError, ValueError):
                    pass
        if not (marked_missing or raster_figure):
            text_chars = len(" ".join(block.en_plain.split()))
            html_chars += text_chars
            math_nodes = dom.select("math, .pf-math")
            if math_nodes:
                for math in math_nodes:
                    if not math.decomposed:
                        math.decompose()
                text_chars = min(text_chars, len(" ".join(_plain_without_annotations(dom).split())))
            html_chars_without_math += text_chars
        if missing:
            missing_blocks.append(block.block_id)
        if not kind:
            continue
        expected_html[kind] += 1
        if not missing:
            valid_html[kind] += 1
            if target and not target.is_unnumbered:
                numbered_html.add((kind, _normalize_visual_number(target.number)))
            elif target is None:
                identity = _parse_caption_identity(block.dom_attrs.get("caption_text", ""))
                if identity and identity[0] == kind:
                    numbered_html.add((kind, _normalize_visual_number(identity[1])))

    orphans = _find_orphan_captions(blocks, targets)
    expected_html.update(kind for _, _, kind in orphans)
    missing_count = expected_html.total() - valid_html.total()
    if missing_blocks:
        add("missing_visual", _visual_severity(missing_count, expected_html.total()),
            f"{len(missing_blocks)} HTML visual block(s) are still incomplete",
            len(missing_blocks), missing_blocks[0])
    if broken_images:
        add("broken_image_asset", "warn", f"{len(broken_images)} image(s) have no usable local source",
            len(broken_images), broken_images[0])
    if orphans:
        add("orphan_caption", _visual_severity(missing_count, expected_html.total()),
            f"{len(orphans)} numbered caption(s) have no matching adjacent HTML visual",
            len(orphans), orphans[0][1][:160])
    if dangling := sorted(internal_refs - anchor_ids):
        add("dangling_internal_ref", "warn", f"{len(dangling)} internal reference target(s) are missing",
            len(dangling), f"#{dangling[0]}")

    html_sections = sum(b.kind == "heading" and (b.section_level or 1) == 1 for b in blocks)
    if tex_source_path is not None:
        try:
            tex_visuals, tex_sections = extract_tex_structure(tex_source_path)
        except Exception:
            add("tex_integrity_unavailable", "warn", "TeX source could not be read for integrity checks")
        else:
            expected = sum(tex_visuals.values())
            missing_count = sum(max(0, count - valid_html[kind]) for kind, count in tex_visuals.items())
            if missing_count:
                add("tex_visual_gap", _visual_severity(missing_count, expected),
                    f"HTML is missing {missing_count} of {expected} figure/table floats declared in TeX", missing_count)
            if tex_sections >= 4 and html_sections * 2 < tex_sections:
                add("tex_section_gap", "fail",
                    f"HTML has only {html_sections} top-level headings for {tex_sections} TeX sections",
                    tex_sections - html_sections)

    pdf_scan = pdf_scan_cache if pdf_scan_cache is not None and _is_complete_pdf_scan(pdf_scan_cache) else None
    if pdf_scan is not None or origin_pdf_path is not None:
        pdf_chars = 0
        pdf_visuals: set[tuple[str, str]] = set()
        try:
            if pdf_scan is None:
                assert origin_pdf_path is not None
                pdf_scan = _read_pdf_scan(origin_pdf_path)
            page_count = pdf_scan["page_count"]
            outline = pdf_scan["outline"]
            for page_no, page_blocks in pdf_scan["page_text_blocks"].items():
                crops = figure_crops.get(page_no, ())
                for text_block in page_blocks:
                    if _is_caption_like_block(text_block) and (identity := _parse_caption_identity(text_block.text, pdf=True)):
                        pdf_visuals.add((identity[0], _normalize_visual_number(identity[1])))
                    if crops and text_block.line_rects:
                        text = " ".join(
                            line for line, rect in zip(text_block.lines, text_block.line_rects, strict=True)
                            if not any(_rect_containment(rect, crop) >= 0.85 for crop in crops)
                        )
                        pdf_chars += len(" ".join(text.split()))
                    else:
                        pdf_chars += len(text_block.text)
        except Exception:
            add("pdf_integrity_unavailable", "warn", "Original PDF could not be read for integrity checks")
        else:
            pdf_sections = sum(
                level == 1 and _is_body_level1_bookmark(title)
                for level, title, _ in outline
            )
            html_headings_1_2 = sum(b.kind == "heading" and 1 <= (b.section_level or 1) <= 2 for b in blocks)
            if pdf_sections >= 4 and html_sections * 2 < pdf_sections and html_headings_1_2 < pdf_sections:
                add("pdf_section_gap", "fail",
                    f"HTML has only {html_sections} top-level headings for {pdf_sections} PDF outline sections",
                    pdf_sections - html_sections)

            # Different source formats can label the same visuals differently. Only report a count deficit.
            missing_by_kind = Counter(kind for kind, _ in pdf_visuals) - valid_html
            if missing_count := missing_by_kind.total():
                kind, number = min(pair for pair in pdf_visuals - numbered_html if pair[0] in missing_by_kind)
                add("pdf_visual_gap", _visual_severity(missing_count, len(pdf_visuals)),
                    f"HTML has {missing_count} fewer figure/table visuals than {len(pdf_visuals)} PDF captions",
                    missing_count, f"{kind.capitalize()} {number}")

            if page_count >= 4 and pdf_chars >= 6000:
                if html_chars * 100 < pdf_chars * 50:
                    add("pdf_text_truncation", "fail",
                        f"HTML has only {html_chars:,} text characters ({html_chars / pdf_chars:.0%} of {pdf_chars:,} PDF characters)")
                elif html_chars_without_math * 100 > pdf_chars * 175:
                    add("pdf_text_divergence", "fail",
                        f"HTML has {html_chars_without_math:,} text characters outside formulas "
                        f"({html_chars_without_math / pdf_chars:.0%} of {pdf_chars:,} PDF characters)")

    return issues
