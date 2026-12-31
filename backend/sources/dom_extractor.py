"""LaTeXML/HTML DOM sanitizer, quality gate, footnote extractor, and block tokenizer."""

from __future__ import annotations

import copy
import html
import re
import unicodedata
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import groupby
from math import isclose, isfinite
from pathlib import Path
from typing import Any

from bs4 import (
    BeautifulSoup,
    Comment,
    Doctype,
    NavigableString,
    ProcessingInstruction,
    Tag,
)

from backend.db import render_plain_with_placeholders
from backend.schemas import (
    BlockKind,
    PaperBlock,
    PlaceholderItem,
    QualityDecision,
    QualityIssue,
    QualityReport,
    SourceKind,
    TocItem,
)
from backend.security import _SVG_CAMEL_ATTRS, _split_top_level, sanitize_html

from .pymupdf_lock import PYMUPDF_LOCK, open_pdf

# ---------------------------------------------------------------------------
# Class & Element Classification Constants
# ---------------------------------------------------------------------------

_CHROME_CLASSES: frozenset[str] = frozenset(
    {
        "ltx_page_navbar",
        "ltx_page_header",
        "ltx_page_footer",
        "ltx_page_logo",
        "ltx_TOC",
        "ar5iv-footer",
        "ar5iv-header",
        "ar5iv-toggle-color-scheme",
        "ltx_dates",
    }
)

_AUTHOR_CLASSES: frozenset[str] = frozenset(
    {
        "ltx_authors",
        "ltx_author_notes",
        "ltx_contact",
        "ltx_classification",
        "ltx_keywords",
    }
)

_EQUATION_CLASSES: frozenset[str] = frozenset(
    {
        "ltx_equation",
        "ltx_equationgroup",
        "ltx_eqn_table",
        "ltx_eqn_row",
        "ltx_eqn_cell",
        "ltx_displaymath",
        "ltx_DisplayMath",
        "ltx_Math",
    }
)

_PASSTHROUGH_FLOAT_CLASSES: frozenset[str] = frozenset(
    {
        "ltx_figure",
        "ltx_table",
        "ltx_float_algorithm",
        "ltx_float",
        "ltx_listing",
    }
)

_NON_TRANSLATABLE_DIRECT_CLASSES: frozenset[str] = frozenset(
    {
        "ltx_equation",
        "ltx_equationgroup",
        "ltx_eqn_table",
        "ltx_tabular",
        "ltx_verbatim",
        "ltx_listingline",
        "ltx_bibliography",
    }
)

_HEADING_TAGS: frozenset[str] = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_INLINE_MATH_PATTERN = (
    r"(?<![\\$])\$(?![\s$]|\d[\d,]*(?:\.\d+)?\s+[^\W\d_]{3})"
    r"((?:\\[^\n]|[^$\\\n])+?)(?<!\s)\$(?![\d$])"
)
_ABSTRACT_LABELS = {"abstract", "摘要"}
_KEYWORDS_LABEL = re.compile(r"^\s*(?:key\s*words|index\s+terms)\s*[:：]\s*", re.IGNORECASE)
_MATH_OR_MEDIA = "math, .pf-math, img, svg"
_RENDERABLE_NON_PROSE = f"{_MATH_OR_MEDIA}, table, pre, a, cite, code"
_LIST_OR_BIBLIOGRAPHY = "ol, ul, dl, li, .ltx_item, .ltx_bibliography, .ltx_bibitem"
_TEXT_FORMATTING_TAGS = frozenset({"a", "b", "em", "i", "small", "span", "strong", "sup"})
_CITATION_INLINE_TAGS = _TEXT_FORMATTING_TAGS | {"cite", "sub"}
_ROSTER_INLINE_TAGS = _TEXT_FORMATTING_TAGS | {"br"}
_ROSTER_SEPARATOR = re.compile(r"[,;]")
_ROSTER_MARKERS = re.compile(r"\s*[*†‡⁰¹²³⁴⁵⁶⁷⁸⁹]+$")
_ROSTER_SUPERSCRIPT = re.compile(r"[\w, *†‡]{1,8}")
_NAME_PART_SEPARATOR = re.compile(r"[-‐‑'’]")
_MIN_ROSTER_ENTRIES = 6
_MATH_ANNOTATIONS = frozenset({"annotation", "annotation-xml"})
_ZERO_DIMENSION_DECL = re.compile(
    r"\s*(width|height)\s*:\s*[+-]?(?:0+(?:\.0+)?|\.0+)[a-z%]*(?:\s*!\s*important)?\s*", re.I,
)
_BOX_SPACING_DECL = re.compile(r"\s*(padding|margin)(?:-[a-z]+)*\s*:\s*(.*?)\s*", re.I | re.S)
_NEGATIVE_LENGTH = re.compile(r"-(?:0*[1-9]\d*(?:\.\d+)?|0*\.\d*[1-9]\d*)[a-z%]+", re.I)
_WIDTH_EXCLUDED = f"{_MATH_OR_MEDIA}, .ltx_rule, [hidden]"
_TITLE_NOTES = ".ltx_pubnotes, .ltx_pubnote, .ltx_role_thanks, .ltx_note, .ltx_footnote"
_THANKS_LEAD = re.compile(r"(?<!\S)(?:thanks|acknowledg(?:e)?ments?|致谢)\s*[:：]", re.I)
_NOTE_CONTACT = re.compile(r"@[\w.-]+\.[a-z]{2,}\b", re.I)
_LEAKED_ITEM_MARK = re.compile(r"^\s*([^\x00-\x7f])\s+(\\[A-Za-z]+)(?=\s|$)(?!\s*[\\{\[])")
_EMBLEM_TAGS = {"img", "svg"}
_NON_EMBLEM_CLASSES = (
    _CHROME_CLASSES | _AUTHOR_CLASSES | _PASSTHROUGH_FLOAT_CLASSES | _NON_TRANSLATABLE_DIRECT_CLASSES
    | {"ltx_caption", "pf-math"}
)
_SECTION_TITLE_LEVELS = {
    "ltx_title_chapter": 1,
    "ltx_title_section": 1,
    "ltx_title_appendix": 1,
    "ltx_title_abstract": 1,
    "ltx_title_subsection": 2,
    "ltx_title_subsubsection": 3,
    "ltx_title_paragraph": 4,
}
_INLINE_CONTAINER_TAGS: frozenset[str] = frozenset(
    {
        "a",
        "abbr",
        "b",
        "bdi",
        "bdo",
        "br",
        "cite",
        "code",
        "data",
        "del",
        "dfn",
        "em",
        "i",
        "img",
        "ins",
        "kbd",
        "mark",
        "math",
        "q",
        "rp",
        "rt",
        "ruby",
        "s",
        "samp",
        "small",
        "span",
        "strong",
        "sub",
        "sup",
        "svg",
        "time",
        "tt",
        "u",
        "var",
        "wbr",
    }
)
_BLOCK_DESCENDANT_TAGS: frozenset[str] = frozenset(
    {
        "address",
        "article",
        "aside",
        "blockquote",
        "dd",
        "details",
        "div",
        "dl",
        "dt",
        "figcaption",
        "figure",
        "footer",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "li",
        "main",
        "nav",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "ul",
    }
)
_STRUCTURAL_LTX_CLASSES: frozenset[str] = (
    _CHROME_CLASSES
    | _AUTHOR_CLASSES
    | _NON_TRANSLATABLE_DIRECT_CLASSES
    | _PASSTHROUGH_FLOAT_CLASSES
    | frozenset(
        {
            "ltx_abstract",
            "ltx_appendix",
            "ltx_caption",
            "ltx_item",
            "ltx_p",
            "ltx_para",
            "ltx_proof",
            "ltx_quote",
            "ltx_section",
            "ltx_subsection",
            "ltx_subsubsection",
            "ltx_theorem",
            "ltx_title",
            "ltx_title_abstract",
            "ltx_title_appendix",
            "ltx_title_bibliography",
            "ltx_title_document",
            "ltx_title_paragraph",
            "ltx_title_section",
            "ltx_title_subsection",
            "ltx_title_subsubsection",
        }
    )
)
_MATH_ERROR_HINTS_RE = re.compile(
    r"(?:formula\s+does\s+not\s+parse|matherror|\\(?:frac|sum|int|prod|mathbb|mathcal|mathbf|operatorname|begin\s*\{(?:align|equation|matrix|cases|gather))|unexpected\s+token)",
    re.IGNORECASE,
)
_FATAL_LATEXML_RE = re.compile(
    r"(?:conversion\s+failed|fatal\s*:|unable\s+to\s+convert)",
    re.IGNORECASE,
)
_LTX_ERROR_CLASS_RE = re.compile(r"\bltx_ERROR\b", re.IGNORECASE)
_UNDEFINED_MACROS_RE = re.compile(r"(?:\\[A-Za-z]+\s*)+")
_LTX_PARAGRAPH_FRAGMENT_ID_RE = re.compile(r"((?:.+\.)?p\d+)\.(\d+)")

# Safe allowlists for converting LaTeXML SVG <foreignObject> labels to native SVG <text>
_SAFE_SVG_TRANSFORM_RE = re.compile(
    r"^(?:(?:matrix|translate|scale|rotate|skewX|skewY)\s*\([0-9eE.,\s+\-]+\)\s*)+$"
)
_LTX_YFLIP_MATRIX_RE = re.compile(
    r"^matrix\(\s*1(?:\.0+)?[\s,]+0(?:\.0+)?[\s,]+0(?:\.0+)?[\s,]+-1(?:\.0+)?[\s,]+([\-0-9.]+)[\s,]+([\-0-9.]+)\s*\)$"
)
_SAFE_SVG_COLOR_RE = re.compile(
    r"^(?:#[0-9A-Fa-f]{3,8}|rgb\(\s*\d{1,3}\s*,\s*\d{1,3}\s*,\s*\d{1,3}\s*\)|rgba\(\s*\d{1,3}\s*,\s*\d{1,3}\s*,\s*\d{1,3}\s*,\s*(?:0|1|0?\.\d+)\s*\)|[A-Za-z]{3,20})$"
)
_SAFE_SVG_FONT_SIZE_RE = re.compile(r"^\d+(?:\.\d+)?(?:px|pt|em|rem|%)?$")
_CSS_FG_COLOR_RE = re.compile(r"(?:--ltx-fg-color|(?<![A-Za-z0-9\-])color)\s*:\s*([^;]+)", re.IGNORECASE)
_CSS_FONT_SIZE_RE = re.compile(r"(?<![A-Za-z0-9\-])font-size\s*:\s*([^;]+)", re.IGNORECASE)
_CSS_FONT_WEIGHT_RE = re.compile(r"(?<![A-Za-z0-9\-])font-weight\s*:\s*([^;]+)", re.IGNORECASE)
_CSS_FONT_STYLE_RE = re.compile(r"(?<![A-Za-z0-9\-])font-style\s*:\s*([^;]+)", re.IGNORECASE)
_FO_SKIP_TAGS: frozenset[str] = frozenset(
    {"script", "style", "iframe", "object", "embed", "annotation", "annotation-xml", "noscript"}
)
_TEXT_BOX_CLASS = "pf-svg-text-box"
_CALLOUT_CLASSES = {_TEXT_BOX_CLASS, "ltx_framed_rectangle"}
_PRINTED_TOC_SELECTOR = '.ltx_TOC, .ltx_toclist, nav[role="doc-toc"]'
_CAPTION_NUMBER_RE = re.compile(
    r"^((?i:Figure|Fig\.?|Table|Tab\.?))\s+((?:[A-Za-z]{1,2}[.-]?)?\d+(?:[.-]\d+)*[a-z]?|[IVXLCDM]+)"
    r"(?=\s|[:：.|–—]|$)"
)
_OT1_TOKEN_RE = re.compile(r"¡—([A-Za-z0-9_][A-Za-z0-9_.:+/-]{0,79})—¿")


def _tag_classes(tag: Tag) -> set[str]:
    raw = tag.get("class")
    if not raw:
        return set()
    if isinstance(raw, list):
        return {str(c) for c in raw}
    return set(str(raw).split())


def _has_any_class(tag: Tag, names: frozenset[str] | set[str]) -> bool:
    return bool(_tag_classes(tag) & names)


def _is_bold_tag(tag: Tag) -> bool:
    if tag.name in {"strong", "b"} or "ltx_font_bold" in _tag_classes(tag):
        return True
    weight = _CSS_FONT_WEIGHT_RE.search(str(tag.get("style", "")))
    return bool(weight and re.match(r"bold\b|[6-9]00\b", weight[1].strip(), re.I))


def _is_inside_any_class(tag: Tag, names: frozenset[str]) -> bool:
    for parent in tag.parents:
        if isinstance(parent, Tag) and _has_any_class(parent, names):
            return True
    return False


def _is_inside_tag(tag: Tag | NavigableString, tag_names: frozenset[str]) -> bool:
    for parent in tag.parents:
        if isinstance(parent, Tag) and parent.name.lower() in tag_names:
            return True
    return False


def _clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _plain_without_annotations(fragment: Tag, separator: str = " ", *, strip: bool = True) -> str:
    text = separator.join(
        part.strip() if strip else part
        for part in fragment.strings
        if not _is_inside_tag(part, _MATH_ANNOTATIONS)
    )
    return _clean_ws(text) if strip else text


def normalize_paper_title(text: str) -> str:
    return re.sub(r"\s+(?=[:：,，;；.!?。！？])", "", _clean_ws(text))


def _remove_title_notes(root: Tag) -> None:
    for note in root.select(_TITLE_NOTES):
        if not note.decomposed:
            note.decompose()


def strip_title_note_translation(text: str, original_title_html: str) -> str:
    """Remove a translated thanks suffix only when it repeats the source note's contact."""
    notes = _parse_reader_html(original_title_html).select(_TITLE_NOTES)
    contacts = {
        contact.lower() for note in notes for contact in _NOTE_CONTACT.findall(_plain_without_annotations(note))
    }
    if contacts:
        for lead in _THANKS_LEAD.finditer(text):
            if lead.start() and contacts.intersection(c.lower() for c in _NOTE_CONTACT.findall(text[lead.end():])):
                return text[:lead.start()].rstrip()
    return text


def _is_abstract_label(text: str) -> bool:
    return "".join(text.split()).rstrip(":：.").casefold() in _ABSTRACT_LABELS


def keyword_list_text(text: str) -> str:
    label = _KEYWORDS_LABEL.match(text)
    return text[label.end():].strip() if label else ""


def _separate_abstract_keywords(block: PaperBlock) -> PaperBlock:
    if block.kind != "abstract" or not keyword_list_text(block.en_plain or block.en_text):
        return block
    classes = block.dom_attrs.get("class", "").split()
    attrs = {**block.dom_attrs, "class": " ".join(dict.fromkeys([*classes, "ltx_keywords"]))}
    return block.model_copy(update={"kind": "paragraph", "dom_attrs": attrs})


def _remove_abstract_labels(node: Tag) -> None:
    for child in node.find_all(True):
        if child.decomposed:
            continue
        classes = _tag_classes(child)
        if "ltx_title_abstract" in classes or (
            (child.name in _BLOCK_DESCENDANT_TAGS or "ltx_p" in classes)
            and _is_abstract_label(_plain_without_annotations(child))
            and child.select_one(_MATH_OR_MEDIA) is None
        ):
            child.decompose()


# ---------------------------------------------------------------------------
# SVG <foreignObject> -> XSS-Safe Native SVG <text>/<tspan> Conversion
# ---------------------------------------------------------------------------


def _extract_safe_color(style_str: str) -> str | None:
    if not style_str:
        return None
    m = _CSS_FG_COLOR_RE.search(style_str)
    if not m:
        return None
    candidate = m.group(1).strip()
    if _SAFE_SVG_COLOR_RE.match(candidate) and candidate.lower() not in {"inherit", "initial", "unset"}:
        return candidate
    return None


def _extract_safe_font_size(style_str: str) -> str | None:
    if not style_str:
        return None
    m = _CSS_FONT_SIZE_RE.search(style_str)
    if not m:
        return None
    candidate = m.group(1).strip()
    if _SAFE_SVG_FONT_SIZE_RE.match(candidate):
        return candidate
    return None


@dataclass(slots=True)
class _SvgTextRun:
    text: str
    fill: str | None = None
    font_weight: str | None = None
    font_style: str | None = None
    script_shift: int = 0  # 0 normal, +2 sub, -3 sup


def _describe_inline_svg_icon(svg_tag: Tag, fallback_fill: str | None) -> _SvgTextRun | None:
    """Represent tiny inline legend markers (dots / dashed lines) inside LaTeXML foreignObjects."""
    g_el = svg_tag.find("g") or svg_tag
    path_el = svg_tag.find(["path", "line", "circle", "rect", "polygon"])
    stroke_dash = (
        (g_el.get("stroke-dasharray") if isinstance(g_el, Tag) else None)
        or (path_el.get("stroke-dasharray") if isinstance(path_el, Tag) else None)
    )
    raw_stroke = (
        (g_el.get("stroke") if isinstance(g_el, Tag) else None)
        or (path_el.get("stroke") if isinstance(path_el, Tag) else None)
    )
    raw_fill = (
        (g_el.get("fill") if isinstance(g_el, Tag) else None)
        or (path_el.get("fill") if isinstance(path_el, Tag) else None)
    )

    def _safe_c(val: Any) -> str | None:
        if not val:
            return None
        s = str(val).strip()
        if s.lower() == "none":
            return None
        return s if _SAFE_SVG_COLOR_RE.match(s) else None

    if stroke_dash:
        color = _safe_c(raw_stroke) or _safe_c(raw_fill) or fallback_fill
        return _SvgTextRun(text="---", fill=color)
    color = _safe_c(raw_fill) or _safe_c(raw_stroke) or fallback_fill
    if path_el is not None:
        return _SvgTextRun(text="●", fill=color)
    return None


def _collect_foreign_object_runs(
    node: Any,
    *,
    fill: str | None,
    font_weight: str | None,
    font_style: str | None,
    script_shift: int,
    runs: list[_SvgTextRun],
) -> None:
    """Extract plain text runs and safe styling from `<foreignObject>` children without HTML."""
    if isinstance(node, NavigableString):
        raw = str(node)
        # Preserve single/typographic spaces inside inline runs while collapsing newlines
        cleaned = re.sub(r"[\r\n\t]+", " ", raw)
        if cleaned:
            runs.append(
                _SvgTextRun(
                    text=cleaned,
                    fill=fill,
                    font_weight=font_weight,
                    font_style=font_style,
                    script_shift=script_shift,
                )
            )
        return

    if not isinstance(node, Tag):
        return

    name = node.name.split(":")[-1].lower()
    if name in _FO_SKIP_TAGS:
        return

    if name == "svg":
        icon_run = _describe_inline_svg_icon(node, fill)
        if icon_run is not None:
            runs.append(icon_run)
        return

    if name == "br":
        runs.append(
            _SvgTextRun(
                text=" ",
                fill=fill,
                font_weight=font_weight,
                font_style=font_style,
                script_shift=script_shift,
            )
        )
        return

    classes = _tag_classes(node)
    style_str = str(node.get("style") or "")

    next_fill = _extract_safe_color(style_str)
    if next_fill is None:
        mathcolor = str(node.get("mathcolor") or "").strip()
        if mathcolor and _SAFE_SVG_COLOR_RE.match(mathcolor):
            next_fill = mathcolor
    if next_fill is None:
        next_fill = fill

    next_weight = font_weight
    if "ltx_font_bold" in classes or name in {"b", "strong"}:
        next_weight = "bold"
    elif "ltx_font_medium" in classes:
        next_weight = "normal"
    else:
        mw = _CSS_FONT_WEIGHT_RE.search(style_str)
        if mw:
            wv = mw.group(1).strip().lower()
            if wv in {"bold", "bolder", "600", "700", "800", "900"}:
                next_weight = "bold"
            elif wv in {"normal", "400", "500"}:
                next_weight = "normal"

    next_style = font_style
    if "ltx_font_italic" in classes or name in {"i", "em"}:
        next_style = "italic"
    else:
        ms = _CSS_FONT_STYLE_RE.search(style_str)
        if ms:
            sv = ms.group(1).strip().lower()
            if sv in {"italic", "oblique"}:
                next_style = "italic"
            elif sv == "normal":
                next_style = "normal"

    next_shift = script_shift
    if name == "sub" or "ltx_sub" in classes:
        next_shift = 2
    elif name == "sup" or "ltx_sup" in classes:
        next_shift = -3

    for child in node.children:
        _collect_foreign_object_runs(
            child,
            fill=next_fill,
            font_weight=next_weight,
            font_style=next_style,
            script_shift=next_shift,
            runs=runs,
        )


def _merge_svg_runs(runs: list[_SvgTextRun]) -> list[_SvgTextRun]:
    """Merge adjacent runs with identical styling and trim outer leading/trailing whitespace."""
    merged: list[_SvgTextRun] = []
    for run in runs:
        if (
            merged
            and merged[-1].fill == run.fill
            and merged[-1].font_weight == run.font_weight
            and merged[-1].font_style == run.font_style
            and merged[-1].script_shift == run.script_shift
        ):
            merged[-1].text += run.text
        else:
            merged.append(
                _SvgTextRun(
                    text=run.text,
                    fill=run.fill,
                    font_weight=run.font_weight,
                    font_style=run.font_style,
                    script_shift=run.script_shift,
                )
            )
    while merged and not merged[0].text.strip():
        merged.pop(0)
    while merged and not merged[-1].text.strip():
        merged.pop()
    if merged:
        merged[0].text = merged[0].text.lstrip()
        merged[-1].text = merged[-1].text.rstrip()
    return [r for r in merged if r.text]


_SVG_NUMBER_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_SVG_PATH_SIZE = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "T": 2, "A": 7, "Z": 0}
type _SvgPoint = tuple[float, float]
type _SvgBounds = tuple[_SvgPoint, _SvgPoint]
type _SvgSegment = tuple[_SvgPoint, _SvgPoint, list[_SvgPoint]]
type _SvgTransform = tuple[float, float, float, float, float, float]


def _box_subpath(segments: list[_SvgSegment]) -> tuple[bool, _SvgPoint, _SvgPoint] | None:
    """Recognize a rectangular subpath with optional rounded corners, or a straight rule."""
    points = [start for start, _, _ in segments] + [segments[-1][1]]
    left, right = min(p[0] for p in points), max(p[0] for p in points)
    bottom, top = min(p[1] for p in points), max(p[1] for p in points)
    if left == right or bottom == top:
        if (left != right or bottom != top) and not any(controls for _, _, controls in segments):
            return False, (left, bottom), (right, top)
        return None
    if points[0] != points[-1]:
        return None

    def sides(point: _SvgPoint) -> set[tuple[int, float]]:
        return {
            (axis, edge) for axis, edges in enumerate(((left, right), (bottom, top))) for edge in edges
            if isclose(point[axis], edge, abs_tol=1e-8)
        }

    straight_sides = set()
    for start, end, controls in segments:
        start_sides, end_sides = sides(start), sides(end)
        if controls:
            # A rounded edge can begin at an extreme corner and span the full short side.
            if not (len(start_sides) == 1 or len(end_sides) == 1) or not any(
                axis != other_axis for axis, _ in start_sides for other_axis, _ in end_sides
            ):
                return None
            if not all(
                min(a, b) - 1e-8 <= value <= max(a, b) + 1e-8
                for point in controls for a, b, value in zip(start, end, point, strict=True)
            ):
                return None
        elif start != end:
            edge = start_sides & end_sides
            if not edge:
                return None
            straight_sides.update(edge)
    has_opposite_sides = len(straight_sides) == 2 and len({axis for axis, _ in straight_sides}) == 1
    return (True, (left, bottom), (right, top)) if len(straight_sides) >= 3 or has_opposite_sides else None


def _box_path_shapes(path: Tag) -> list[tuple[bool, _SvgPoint, _SvgPoint]]:
    """Read SVG path coordinates, including repeated, relative and smooth commands."""
    data = str(path.get("d", "")).strip()
    commands = re.findall(r"([A-DF-Za-df-z])([^A-DF-Za-df-z]*)", data)
    if not commands or commands[0][0].upper() != "M" or not data[0].isalpha():
        return []
    subpaths: list[list[_SvgSegment]] = []
    segments: list[_SvgSegment] = []
    point = start = (0.0, 0.0)
    previous = ""
    control = point

    for command, coords in commands:
        kind = command.upper()
        size = _SVG_PATH_SIZE.get(kind)
        values = [float(n) for n in _SVG_NUMBER_RE.findall(coords)]
        if size is None or not all(map(isfinite, values)) or _SVG_NUMBER_RE.sub("", coords).strip(" ,\t\r\n"):
            return []
        if kind == "Z":
            if values or not segments:
                return []
            segments.append((point, start, []))
            point, previous = start, kind
            continue
        if not values or len(values) % size:
            return []
        for offset in range(0, len(values), size):
            args = values[offset : offset + size]
            x, y = point if command.islower() else (0.0, 0.0)
            if kind == "H":
                end = (x + args[0], point[1])
            elif kind == "V":
                end = (point[0], y + args[0])
            else:
                end = (x + args[-2], y + args[-1])
            if kind == "M":
                if segments:
                    subpaths.append(segments)
                    segments = []
                start = point = end
                kind, previous = "L", "M"
                continue

            controls: list[_SvgPoint] = []
            if kind in "CSQT":
                controls = [(x + args[i], y + args[i + 1]) for i in range(0, size - 2, 2)]
                if kind in "ST":
                    family = "CS" if kind == "S" else "QT"
                    reflected = (2 * point[0] - control[0], 2 * point[1] - control[1])
                    controls.insert(0, reflected if previous and previous in family else point)
                control = controls[-1]
            elif kind == "A":
                rx, ry, rotation, large, sweep, _, _ = args
                if abs(rotation) % 180 == 90:
                    rx, ry = ry, rx
                elif rotation % 180 and not isclose(rx, ry):
                    return []
                if (
                    large != 0 or sweep not in {0, 1} or min(rx, ry) <= 0
                    or not isclose(rx, abs(end[0] - point[0]), rel_tol=0.01)
                    or not isclose(ry, abs(end[1] - point[1]), rel_tol=0.01)
                ):
                    return []
                controls = [point, end]
            segments.append((point, end, controls))
            point, previous = end, kind

    if segments:
        subpaths.append(segments)
    shapes = []
    for subpath in subpaths:
        if (shape := _box_subpath(subpath)) is None:
            return []
        shapes.append(shape)
    return shapes


def _is_tick_mark_pattern(rules: list[tuple[_SvgPoint, _SvgPoint]]) -> bool:
    """Identify repeated short parallel strokes sharing an axis, as in a ruled plot."""
    for start, end in rules:
        axis = int(start[0] == end[0])
        low, high = start[axis], end[axis]
        parallel = [
            other[1 - axis] for other, tip in rules
            if isclose(low, other[axis]) and isclose(high, tip[axis])
            and isclose(other[1 - axis], tip[1 - axis])
        ]
        if len(set(parallel)) >= 3 and high - low < max(parallel) - min(parallel):
            return True
    return False


def _in_nested_svg_badge(tag: Tag, svg: Tag) -> bool:
    for parent in tag.parents:
        if parent is svg:
            break
        if parent.name == "svg" or "ltx_nestedsvg" in _tag_classes(parent):
            return True
    return False


def _svg_length(tag: Tag, name: str, default: float = 0.0) -> float:
    return float(str(tag.get(name, default)).strip().removesuffix("px"))


def _svg_axis_transforms(tag: Tag, *, nested_viewport: bool) -> list[_SvgTransform] | None:
    transform = str(tag.get("transform", "")).strip()
    if transform and not _SAFE_SVG_TRANSFORM_RE.fullmatch(transform):
        return None
    transforms: list[_SvgTransform] = []
    for name, args in re.findall(r"([A-Za-z]+)\s*\(([^)]*)\)", transform):
        values = [float(value) for value in _SVG_NUMBER_RE.findall(args)]
        if not all(map(isfinite, values)):
            return None
        if name == "matrix" and len(values) == 6:
            a, b, c, d, x, y = values
            if not (b == c == 0 or a == d == 0):
                return None
            transforms.append((a, b, c, d, x, y))
        elif name == "translate" and len(values) in {1, 2}:
            x, y = (values + [0.0])[:2]
            transforms.append((1, 0, 0, 1, x, y))
        elif name == "scale" and len(values) in {1, 2}:
            x, y = (values + values[:1])[:2]
            transforms.append((x, 0, 0, y, 0, 0))
        elif name == "rotate" and len(values) in {1, 3} and not values[0] % 90:
            angle, x, y = (values + [0.0, 0.0])[:3]
            cos, sin = ((1, 0), (0, 1), (-1, 0), (0, -1))[int(angle % 360) // 90]
            transforms.append((cos, sin, -sin, cos, x - cos * x + sin * y, y - sin * x - cos * y))
        elif not (name.startswith("skew") and len(values) == 1 and not values[0] % 180):
            return None

    if nested_viewport:
        try:
            x, y = _svg_length(tag, "x"), _svg_length(tag, "y")
            if viewbox := tag.get("viewbox"):
                left, top, width, height = map(float, re.split(r"[\s,]+", str(viewbox).strip()))
                vw, vh = _svg_length(tag, "width", width), _svg_length(tag, "height", height)
                if min(width, height, vw, vh) <= 0:
                    return None
                sx, sy = vw / width, vh / height
                align, *mode = str(tag.get("preserveaspectratio") or "xMidYMid").split()
                if align != "none":
                    sx = sy = max(sx, sy) if mode == ["slice"] else min(sx, sy)
                    alignment = {"Min": 0, "Mid": 0.5, "Max": 1}
                    x += alignment.get(align[1:4], 0.5) * (vw - width * sx)
                    y += alignment.get(align[5:8], 0.5) * (vh - height * sy)
                transforms.append((sx, 0, 0, sy, x - left * sx, y - top * sy))
            else:
                transforms.append((1, 0, 0, 1, x, y))
        except ValueError:
            return None
    return transforms


def _svg_mapped_bounds(start: _SvgPoint, end: _SvgPoint, transforms: list[_SvgTransform]) -> _SvgBounds:
    x1, y1 = start
    x2, y2 = end
    for a, b, c, d, x, y in reversed(transforms):
        x1, y1 = a * x1 + c * y1 + x, b * x1 + d * y1 + y
        x2, y2 = a * x2 + c * y2 + x, b * x2 + d * y2 + y
    return (min(x1, x2), min(y1, y2)), (max(x1, x2), max(y1, y2))


def _svg_contains(outer: _SvgBounds, inner: _SvgBounds) -> bool:
    return all(
        lo - 1e-6 <= start and end <= hi + 1e-6
        for lo, start, end, hi in zip(outer[0], inner[0], inner[1], outer[1], strict=True)
    )


def _has_svg_box_frame(frames: list[_SvgBounds], rules: list[_SvgBounds]) -> bool:
    if not frames:
        return False
    outer, *decorations = sorted(
        frames, key=lambda frame: (frame[1][0] - frame[0][0]) * (frame[1][1] - frame[0][1]), reverse=True,
    )
    (left, top), (right, _) = outer
    inner = outer
    badge = badge_inner = None
    for frame in decorations:
        (x1, y1), (x2, y2) = frame
        if _svg_contains(inner, frame):
            inner = frame
        elif badge_inner is not None and _svg_contains(badge_inner, frame):
            badge_inner = frame
        elif badge is None and left <= x1 < x2 <= right and y1 - 1e-6 <= top <= y2 + 1e-6:
            badge = badge_inner = frame
        else:
            return False
    return all(_svg_contains(outer, rule) or badge is not None and _svg_contains(badge, rule) for rule in rules)


def _svg_box_badges(svg: Tag, objects: list[Tag]) -> list[Tag] | None:
    """Return native badge labels when all remaining SVG geometry is box decoration."""
    hidden = {id(fo) for fo in objects}
    frames: list[_SvgBounds] = []
    rules: list[_SvgBounds] = []
    badges = []
    coordinate_systems: dict[int, list[_SvgTransform]] = {}
    for tag in [svg, *svg.find_all(True)]:
        if any(id(parent) in hidden for parent in tag.parents):
            continue
        name = tag.name.split(":")[-1].lower()
        transforms = coordinate_systems.get(id(tag.parent), [])
        if name in {"g", "svg", "rect", "line", "path"}:
            local = _svg_axis_transforms(tag, nested_viewport=name == "svg" and tag is not svg)
            if local is None:
                return None
            transforms = transforms + local
            coordinate_systems[id(tag)] = transforms
        if name in {"defs", "clippath", "title", "desc", "metadata"}:
            hidden.add(id(tag))
        elif name == "text" and _in_nested_svg_badge(tag, svg):
            badges.append(tag)
            hidden.add(id(tag))
        elif name in {"rect", "line"}:
            try:
                if name == "rect":
                    x, y, w, h = (_svg_length(tag, attr) for attr in ("x", "y", "width", "height"))
                    if w <= 0 or h <= 0:
                        return None
                    frames.append(_svg_mapped_bounds((x, y), (x + w, y + h), transforms))
                else:
                    x1, y1, x2, y2 = (_svg_length(tag, attr) for attr in ("x1", "y1", "x2", "y2"))
                    if x1 != x2 and y1 != y2:
                        return None
                    rules.append(_svg_mapped_bounds((x1, y1), (x2, y2), transforms))
            except ValueError:
                return None
        elif name == "path":
            if not (shapes := _box_path_shapes(tag)):
                return None
            for frame, start, end in shapes:
                (frames if frame else rules).append(_svg_mapped_bounds(start, end, transforms))
        elif name not in {"g", "svg", "foreignobject"}:
            return None
    if not all(isfinite(value) for bounds in [*frames, *rules] for point in bounds for value in point):
        return None
    return badges if _has_svg_box_frame(frames, rules) and not _is_tick_mark_pattern(rules) else None


def _svg_foreign_prose(fo: Tag, *, in_figure: bool) -> bool:
    text = _plain_without_annotations(fo)
    if len(text) >= 80 and sum(map(_is_natural_letter, text)) >= len(text) / 2:
        return True
    passages = {_plain_without_annotations(node) for node in fo.select("p, .ltx_p, li, tr, pre")}
    substantive = sum(
        sum(map(_is_natural_letter, passage)) >= 12
        and (
            len(passage.split()) >= 5 or passage.endswith(("。", "！", "？"))
            or len(passage.split()) >= 3 and passage.endswith((".", "!", "?"))
        )
        for passage in passages
    )
    return substantive >= (2 if in_figure else 1)


def _unwrap_svg_text_box(soup: BeautifulSoup, svg: Tag, objects: list[Tag]) -> bool:
    if not objects or "ltx_picture" not in _tag_classes(svg):
        return False
    in_figure = svg.find_parent("figure") is not None or svg.find_parent(class_="ltx_figure") is not None
    prose = {id(fo) for fo in objects if _svg_foreign_prose(fo, in_figure=in_figure)}
    if not prose or (native_badges := _svg_box_badges(svg, objects)) is None:
        return False

    def is_title(fo: Tag) -> bool:
        text = _plain_without_annotations(fo)
        return (
            0 < len(text) <= 120 and len(fo.select("p, .ltx_p")) <= 1
            and not fo.select_one("table, pre, br, img, svg, math, ul, ol")
        )

    title = None
    badge_text = _clean_ws(" ".join(_plain_without_annotations(badge, "", strip=False) for badge in native_badges))
    if not badge_text and len(objects) > 1:
        title = next((fo for fo in objects if is_title(fo) and _in_nested_svg_badge(fo, svg)), None)
        if title is None and is_title(objects[0]) and any(id(fo) in prose for fo in objects[1:]):
            title = objects[0]
    if title is not None:
        objects = [title, *(fo for fo in objects if fo is not title)]

    box = soup.new_tag("blockquote", attrs={"class": _TEXT_BOX_CLASS})
    if svg.get("id"):
        box["id"] = svg["id"]
    if badge_text:
        header = soup.new_tag("p", attrs={"data-callout-header": "true"})
        header.string = badge_text
        box.append(header)
    for fo in objects:
        content = soup.new_tag("div")
        if fo is title:
            content["data-callout-header"] = "true"
        for child in list(fo.contents):
            content.append(child.extract())
        for node in reversed(content.find_all(True)):
            # Dimensions/positioning were relative to the SVG viewBox, not the reading column.
            node.attrs.pop("style", None)
            if node.name == "span":
                if node.find(_BLOCK_DESCENDANT_TAGS):
                    node.name = "div"
                    if "ltx_p" in _tag_classes(node):
                        node["class"] = [cls for cls in node.get_attribute_list("class") if cls != "ltx_p"]
                elif "ltx_p" in _tag_classes(node):
                    node.name = "p"
            if node.name in {"div", "span"} and (
                _tag_classes(node) & {"ltx_inline-block", "ltx_foreignobject_container", "ltx_foreignobject_content"}
            ):
                node.attrs.pop("class", None)
        for text in list(content.find_all(string=True)):
            if _is_text_node(text) and len(text.strip()) >= 100 and "\n" in text.strip() and not text.find_parent(
                ["pre", "code", "math", "annotation", "annotation-xml", "script", "style"]
            ):
                for i, line in enumerate(text.strip().splitlines()):
                    if i:
                        text.insert_before(soup.new_tag("br"))
                    text.insert_before(NavigableString(line))
                text.extract()
        box.append(content)
    svg.replace_with(box)
    for parent in box.parents:
        if parent.name not in {"span", "p"}:
            break
        parent.name = "div"
        if "ltx_p" in _tag_classes(parent):
            parent["class"] = [cls for cls in parent.get_attribute_list("class") if cls != "ltx_p"]
    return True


def _convert_svg_foreign_objects(raw_html: str) -> str:
    """Convert `<foreignObject>` inside `<svg>` into XSS-safe native SVG `<text>` before sanitization.

    Preserves LaTeXML TikZ/PGFPlots axis labels, ticks, titles, and legends while keeping
    `<foreignObject>` strictly banned in `backend.security.sanitize_html`.
    """
    if not raw_html or "foreignobject" not in raw_html.lower():
        return raw_html

    soup = BeautifulSoup(raw_html, "lxml")
    changed = False

    for svg in soup.find_all("svg"):
        if not isinstance(svg, Tag) or getattr(svg, "decomposed", False):
            continue
        # Only convert outermost <foreignObject> elements belonging directly to this <svg>
        fos = [
            fo
            for fo in svg.find_all(
                lambda t: isinstance(t, Tag) and t.name.split(":")[-1].lower() == "foreignobject"
            )
        ]
        outer_fos = [fo for fo in fos if not any(anc in fos for anc in fo.parents)]
        has_unsupported_media = any(fo.select_one("img, svg, canvas, video, image, .ltx_graphics") for fo in outer_fos)
        if has_unsupported_media:
            for shell in (svg, svg.find_parent(_is_float_node), svg.find_parent(class_="ltx_picture")):
                if shell is not None:
                    shell["data-missing-visual"] = "true"
        elif _unwrap_svg_text_box(soup, svg, outer_fos):
            changed = True
            continue
        for fo in outer_fos:
            if getattr(fo, "decomposed", False):
                continue

            fo_style = str(fo.get("style") or "")
            base_fill = _extract_safe_color(fo_style)
            font_size = _extract_safe_font_size(fo_style) or "10pt"

            raw_runs: list[_SvgTextRun] = []
            for child in fo.children:
                _collect_foreign_object_runs(
                    child,
                    fill=base_fill,
                    font_weight=None,
                    font_style=None,
                    script_shift=0,
                    runs=raw_runs,
                )
            runs = _merge_svg_runs(raw_runs)
            if not runs:
                fo.decompose()
                changed = True
                continue

            raw_tf = _clean_ws(str(fo.get("transform") or ""))
            safe_tf = raw_tf if (raw_tf and _SAFE_SVG_TRANSFORM_RE.match(raw_tf)) else None

            text_attrs: dict[str, str] = {
                "stroke": "none",
                "font-size": font_size,
                "font-family": "Inter, system-ui, -apple-system, sans-serif",
            }

            if safe_tf:
                text_attrs["transform"] = safe_tf
                m_flip = _LTX_YFLIP_MATRIX_RE.match(safe_tf)
                if m_flip:
                    # LaTeXML Y-flip matrix(1 0 0 -1 tx T): y=T lands exactly on baseline y_parent=0
                    text_attrs["x"] = "0"
                    text_attrs["y"] = m_flip.group(2)
                else:
                    text_attrs["x"] = str(fo.get("x") or "0")
                    text_attrs["y"] = str(fo.get("y") or "0")
                    text_attrs["dominant-baseline"] = "hanging"
            else:
                try:
                    x_val = float(str(fo.get("x") or "0"))
                except ValueError:
                    x_val = 0.0
                try:
                    y_val = float(str(fo.get("y") or "0"))
                except ValueError:
                    y_val = 0.0
                text_attrs["x"] = f"{x_val:g}"
                text_attrs["y"] = f"{y_val:g}"
                text_attrs["dominant-baseline"] = "hanging"

            text_tag = soup.new_tag("text", attrs=text_attrs)

            if len(runs) == 1 and runs[0].script_shift == 0:
                only = runs[0]
                if only.fill:
                    text_tag["fill"] = only.fill
                if only.font_weight:
                    text_tag["font-weight"] = only.font_weight
                if only.font_style:
                    text_tag["font-style"] = only.font_style
                text_tag.string = only.text
            else:
                cur_shift = 0
                for run in runs:
                    tspan = soup.new_tag("tspan")
                    if run.fill:
                        tspan["fill"] = run.fill
                    if run.font_weight:
                        tspan["font-weight"] = run.font_weight
                    if run.font_style:
                        tspan["font-style"] = run.font_style
                    if run.script_shift != 0:
                        tspan["font-size"] = "75%"
                    delta = run.script_shift - cur_shift
                    if delta != 0:
                        tspan["dy"] = f"{delta:g}"
                        cur_shift = run.script_shift
                    tspan.string = run.text
                    text_tag.append(tspan)

            fo.replace_with(text_tag)
            changed = True

    if not changed:
        return raw_html
    if soup.body is not None:
        return soup.body.decode_contents()
    return str(soup)


# ---------------------------------------------------------------------------
# Quality Gate Helpers
# ---------------------------------------------------------------------------


def _is_empty_math(math_tag: Tag) -> bool:
    """Return True if a `<math>` element renders no visible mathematical content."""
    has_visual_leaf = False
    for desc in math_tag.descendants:
        if isinstance(desc, Tag):
            name = desc.name.lower()
            if name in {"annotation", "annotation-xml", "semantics", "mrow", "mstyle", "mpadded", "mphantom"}:
                continue
            if name in {"mglyph", "mrule"}:
                has_visual_leaf = True
                break
        elif isinstance(desc, NavigableString):
            # Ignore text inside <annotation>
            if _is_inside_tag(desc, frozenset({"annotation", "annotation-xml"})):
                continue
            if str(desc).strip():
                has_visual_leaf = True
                break
    return not has_visual_leaf


def _is_formula_ltx_error(err_tag: Tag) -> bool:
    """Classify `.ltx_ERROR` as fatal formula corruption vs decorative macro warning."""
    if _is_inside_tag(err_tag, frozenset({"math"})):
        return True
    if _has_any_class(err_tag, _EQUATION_CLASSES) or _is_inside_any_class(err_tag, _EQUATION_CLASSES):
        return True
    if err_tag.find("math") is not None or err_tag.select_one("span.pf-math") is not None:
        return True
    err_text = _plain_without_annotations(err_tag)
    return bool(_MATH_ERROR_HINTS_RE.search(err_text))


def _is_bare_undefined_macro(tag: Tag) -> bool:
    return (
        tag.name == "span"
        and bool(_tag_classes(tag) & {"undefined", "ltx_undefined"})
        and _UNDEFINED_MACROS_RE.fullmatch(_plain_without_annotations(tag, "", strip=False).strip()) is not None
        and tag.select_one(_RENDERABLE_NON_PROSE) is None
    )


def _math_span_html(latex: str, *, display: bool = False) -> str:
    mode = "block" if display else "inline"
    return (
        f'<span class="pf-math" data-latex="{html.escape(latex, quote=True)}" '
        f'data-display="{mode}">{html.escape(latex)}</span>'
    )


def _display_equation_html(
    latex: str, number: str = "", *, orig_id: str | None = None, anchors: str = "",
) -> str:
    eqno = f'<td class="ltx_eqn_cell ltx_eqn_eqno">{html.escape(number)}</td>' if number else ""
    wrapper_class = "pf-scroll-x ltx_equation" if orig_id or anchors else "pf-scroll-x"
    id_attr = f' id="{html.escape(orig_id, quote=True)}"' if orig_id else ""
    return (
        f'<div class="{wrapper_class}"{id_attr}><table class="ltx_equation ltx_eqn_table">'
        '<tr class="ltx_equation ltx_eqn_row"><td class="ltx_eqn_cell ltx_eqn_center_padleft"></td>'
        f'<td class="ltx_eqn_cell">{_math_span_html(latex, display=True)}</td>'
        f'<td class="ltx_eqn_cell ltx_eqn_center_padright"></td>{eqno}</tr></table>{anchors}</div>'
    )


def _inspect_and_clean_errors(root: Tag) -> tuple[int, int, int, int, list[QualityIssue]]:
    """Run severity-based `.ltx_ERROR` and `<math>` audit before DOM extraction.

    Remove bare decorative macro tokens and clean warning styles on intact text.
    Formula errors and empty `<math>` trigger BabelDOC PDF fallback.
    """
    issues: list[QualityIssue] = []

    math_tags = root.find_all("math")
    math_count = len(math_tags)
    empty_math_count = 0
    for math in math_tags:
        if math.parent is None or not _is_empty_math(math):
            continue
        latex = _extract_math_latex(math, allow_untyped_annotation=False)
        if not latex:
            empty_math_count += 1
            continue
        display = str(math.get("display", "")).lower() == "block" or _is_inside_any_class(
            math, _EQUATION_CLASSES - {"ltx_Math"}
        )
        fragment = BeautifulSoup(_math_span_html(latex, display=display), "lxml")
        span = fragment.span
        assert span is not None
        if "id" in math.attrs:
            span["id"] = math["id"]
        math.replace_with(span)
    if empty_math_count > 0:
        issues.append(
            QualityIssue(
                code="empty_math",
                severity="fail",
                message=f"Detected {empty_math_count} empty <math> node(s); falling back to BabelDOC PDF",
                count=empty_math_count,
            )
        )

    formula_errors: list[str] = []
    decorative_errors: list[str] = []
    fatal_messages: list[str] = []

    for err in root.find_all(class_=_LTX_ERROR_CLASS_RE):
        if err.decomposed:
            continue
        sample = _plain_without_annotations(err)[:120]
        if _FATAL_LATEXML_RE.search(sample):
            fatal_messages.append(sample)
        elif _is_formula_ltx_error(err):
            formula_errors.append(sample)
        else:
            decorative_errors.append(sample)
            err["data-ltx-error-cleaned"] = "true"
            if _is_bare_undefined_macro(err):
                if isinstance(err.parent, Tag):
                    err.parent["data-ltx-error-cleaned"] = "true"
                err.decompose()
                continue
            # Strip warning styling without dropping intact text.
            classes = [
                c
                for c in _tag_classes(err)
                if c.lower() not in {"ltx_error", "ltx_undefined"}
            ]
            if classes:
                err["class"] = classes
            else:
                err.attrs.pop("class", None)
            style_val = str(err.get("style", ""))
            if "red" in style_val.lower() or "color" in style_val.lower():
                err.attrs.pop("style", None)

    if fatal_messages:
        issues.append(
            QualityIssue(
                code="fatal_latexml_error",
                severity="fail",
                message="LaTeXML conversion emitted a fatal error banner",
                count=len(fatal_messages),
                sample=fatal_messages[0],
            )
        )

    if formula_errors:
        issues.append(
            QualityIssue(
                code="formula_error",
                severity="fail",
                message=(
                    f"Detected {len(formula_errors)} .ltx_ERROR node(s) in math/equation context; "
                    "routing to BabelDOC PDF"
                ),
                count=len(formula_errors),
                sample=formula_errors[0],
            )
        )

    if decorative_errors:
        issues.append(
            QualityIssue(
                code="decorative_ltx_error",
                severity="warn",
                message=(
                    f"Cleaned {len(decorative_errors)} decorative LaTeXML undefined-macro warning(s)"
                ),
                count=len(decorative_errors),
                sample=decorative_errors[0],
            )
        )

    # Check for <img> tags missing a usable src attribute
    broken_imgs = [
        img for img in root.find_all("img") if not str(img.get("src", "")).strip()
    ]
    if broken_imgs:
        issues.append(
            QualityIssue(
                code="missing_image_src",
                severity="warn",
                message=f"Found {len(broken_imgs)} <img> tag(s) missing src attribute",
                count=len(broken_imgs),
            )
        )

    return math_count, empty_math_count, len(formula_errors), len(decorative_errors), issues


# ---------------------------------------------------------------------------
# Overflow-Safe Scroll Wrapping & Footnote Extraction
# ---------------------------------------------------------------------------


_SVG_ATTRIBUTE_CASE = _SVG_CAMEL_ATTRS | {
    name.lower(): name for name in (
        "attributeName", "baseFrequency", "clipPath", "filterUnits", "kernelMatrix", "keyPoints", "keySplines",
        "keyTimes", "lengthAdjust", "maskContentUnits", "maskUnits", "pathLength", "patternContentUnits",
        "primitiveUnits", "spreadMethod", "startOffset", "textLength",
    )
}
_SVG_TAG_CASE = {
    name.lower(): name for name in ("clipPath", "linearGradient", "radialGradient", "textPath")
}


def _restore_reader_svg_case(soup: BeautifulSoup) -> None:
    # HTML parsers fold SVG names to lowercase, even after sanitization restored them.
    for svg in soup.find_all("svg"):
        if "ltx_picture" in _tag_classes(svg) and str(svg.get("overflow", "")).strip().lower() == "visible":
            del svg["overflow"]
        if svg.find_parent("svg") is not None:
            continue
        for tag in [svg, *svg.find_all(True)]:
            tag.name = _SVG_TAG_CASE.get(tag.name, tag.name)
            for attr in tag.attrs.keys() & _SVG_ATTRIBUTE_CASE.keys():
                tag.attrs[_SVG_ATTRIBUTE_CASE[attr]] = tag.attrs.pop(attr)


def _parse_reader_html(markup: str) -> BeautifulSoup:
    soup = BeautifulSoup(markup, "lxml")
    _restore_reader_svg_case(soup)
    return soup


def _has_visible_text(tag: Tag) -> bool:
    return any(
        not char.isspace() and unicodedata.category(char) not in {"Cc", "Cf"} for char in _plain_without_annotations(tag)
    )


def _clean_inline_layout(root: Tag) -> bool:
    changed = False
    for box in root.select("[style]"):
        style = str(box["style"])
        if "-" not in style and "width" not in style.lower():
            continue
        declarations = _split_top_level(style, ";")
        zero_width = {
            decl for decl in declarations if (match := _ZERO_DIMENSION_DECL.fullmatch(decl)) and match[1].lower() == "width"
        }
        reset_width = bool(
            zero_width and "ltx_inline-block" in _tag_classes(box)
            and not (box.css.closest(_WIDTH_EXCLUDED) or box.select_one(_WIDTH_EXCLUDED)) and _has_visible_text(box)
        )
        kept = []
        for decl in declarations:
            if reset_width and decl in zero_width:
                continue
            spacing = _BOX_SPACING_DECL.fullmatch(decl)
            # Negative margins are valid CSS. Drop them when undoing a zero-width text box.
            if spacing and (spacing[1].lower() == "padding" or reset_width) and any(
                _NEGATIVE_LENGTH.fullmatch(value) for value in spacing[2].split()
            ):
                continue
            kept.append(decl)
        if len(kept) == len(declarations):
            continue
        if any(decl.strip() for decl in kept):
            box["style"] = ";".join(kept).strip()
        else:
            del box["style"]
        changed = True
    return changed


def _is_spacer_table(table: Tag) -> bool:
    if (
        "ltx_tabular" not in _tag_classes(table)
        or table.has_attr("data-missing-visual")
        or table.select_one("caption, img, svg, math, .pf-math, canvas, video, hr, [data-missing-visual]")
        or not table.find(["td", "th"])
        or _has_visible_text(table)
    ):
        return False
    for node in table.select("[style], .ltx_rule"):
        style = str(node.get("style", ""))
        if "ltx_rule" in _tag_classes(node):
            if not any(_ZERO_DIMENSION_DECL.fullmatch(decl) for decl in _split_top_level(style, ";")):
                return False
        elif re.search(r"\b(?:background|bg-color)\b", style, re.I):
            return False
    return True


def _is_stored_spacer_table(block: PaperBlock) -> bool:
    if block.kind != "passthrough" or block.dom_tag != "table" or block.dom_attrs.get("caption_text"):
        return False
    root = _parse_reader_html(block.en_html)
    tables = root.find_all("table")
    return (
        len(tables) == 1 and not _has_visible_text(root)
        and not root.select_one("img, svg, math, .pf-math, canvas, video, [data-missing-visual]")
        and _is_spacer_table(tables[0])
    )


def _repair_stored_title(block: PaperBlock) -> PaperBlock:
    if not any(token in block.en_html for token in ("ltx_pubnote", "ltx_role_thanks", "ltx_note", "ltx_footnote")):
        return block
    soup = _parse_reader_html(block.en_html)
    root = soup.body or soup
    notes = root.select(_TITLE_NOTES)
    if not notes:
        return block
    filtered_text, _, placeholders = _tokenize_inline_content(root, math_visible=True, omit={id(n) for n in notes})
    _remove_title_notes(root)
    if not filtered_text:
        return block
    stored = {p.id: p for p in block.placeholders}
    placeholders = [stored.get(p.id, p) for p in placeholders]
    updates: dict[str, Any] = {
        "en_html": root.decode_contents(), "en_text": normalize_paper_title(filtered_text),
        "en_plain": normalize_paper_title(render_plain_with_placeholders(filtered_text, placeholders)),
        "placeholders": placeholders,
    }
    for field in ("draft_zh", "polished_zh"):
        text = getattr(block, field)
        markup = getattr(block, f"{field}_html")
        if text and (cleaned := strip_title_note_translation(text, block.en_html)) != text:
            # Keep rendered translations with structure unless their tail is plain text.
            if not markup or markup.strip() in {text.strip(), html.escape(text.strip())}:
                updates[field] = cleaned
                if markup:
                    updates[f"{field}_html"] = html.escape(cleaned)
    return block.model_copy(update=updates)


def _leaked_item_mark(text: str) -> re.Match[str] | None:
    match = _LEAKED_ITEM_MARK.match(text)
    return match if match and unicodedata.category(match[1])[0] in {"P", "S"} else None


def _remove_leaked_item_command(text: str, match: re.Match[str]) -> str:
    return text[:match.end(1)] + text[match.end(2):]


def _repair_reader_fragment(
    markup: str, marker: tuple[str, ...] = (),
) -> tuple[str, bool]:
    """Repair a stored fragment without reserializing it when nothing changed."""
    if "style=" not in markup and not (marker and marker[1] in markup):
        return markup, False
    soup = _parse_reader_html(markup)
    root = soup.body or soup
    changed = _clean_inline_layout(root)
    removed = False
    if marker:
        # The old extractor flattened the marker into the first prose text node.
        first = next((node for node in root.strings if node.strip()), None)
        if (
            first is not None
            and not first.parent.css.closest("a, code, pre, kbd, samp, tt, .ltx_font_typewriter, math, svg, .pf-math")
            and (match := _leaked_item_mark(first)) and match.groups() == marker
        ):
            first.replace_with(_remove_leaked_item_command(first, match))
            removed = changed = True
    return (root.decode_contents() if changed else markup), removed


def repair_stored_block_markup(
    blocks: list[PaperBlock], *, annotated_ids: set[str] | None = None,
) -> list[PaperBlock]:
    """Repair legacy layout and flattened list markers while keeping block identity."""
    repaired = []
    for block in blocks:
        if block.block_id not in (annotated_ids or ()) and _is_stored_spacer_table(block):
            continue
        block = _separate_abstract_keywords(block)
        if block.kind == "title":
            block = _repair_stored_title(block)
        updates: dict[str, Any] = {}
        mark = _leaked_item_mark(block.en_text) if block.kind == "list_item" else None
        marker = mark.groups() if mark else ()
        for text_field, html_field in (
            ("en_text", "en_html"), ("draft_zh", "draft_zh_html"), ("polished_zh", "polished_zh_html"),
        ):
            markup = getattr(block, html_field) or ""
            fixed, removed = _repair_reader_fragment(markup, marker)
            if fixed != markup:
                updates[html_field] = fixed
            if text_field == "en_text" and not removed:
                marker = ()
            text = getattr(block, text_field)
            if removed and text and (match := _leaked_item_mark(text)) and match.groups() == marker:
                updates[text_field] = _remove_leaked_item_command(text, match)
        if marker and (plain_mark := _leaked_item_mark(block.en_plain)) and plain_mark.groups() == marker:
            updates["en_plain"] = _remove_leaked_item_command(block.en_plain, plain_mark)
        # Old LaTeXML listings could be marked as missing visuals despite having a usable text body.
        markup = updates.get("en_html", block.en_html)
        attrs = block.dom_attrs
        if (
            ("ltx_lstlisting" in attrs.get("class", "").split() or "ltx_lstlisting" in markup)
            and (attrs.get("data-missing-visual") == "true" or "data-missing-visual" in markup)
        ):
            soup = _parse_reader_html(markup)
            root = soup.body or soup
            if (
                ("ltx_lstlisting" in attrs.get("class", "").split() or root.select_one(".ltx_lstlisting"))
                and _has_visible_text(root) and not root.select_one('svg[data-missing-visual="true"]')
                and all(str(img.get("src") or "").strip() for img in root.find_all("img"))
                and all(_svg_image_href(image) for image in root.select("svg image"))
            ):
                if attrs.get("data-missing-visual") == "true":
                    updates["dom_attrs"] = {key: value for key, value in attrs.items() if key != "data-missing-visual"}
                marked = root.select('[data-missing-visual="true"]')
                if marked:
                    for tag in marked:
                        del tag["data-missing-visual"]
                    updates["en_html"] = root.decode_contents()
        if block.placeholders:
            placeholders = []
            for placeholder in block.placeholders:
                fixed, _ = _repair_reader_fragment(placeholder.raw_html)
                placeholders.append(
                    placeholder.model_copy(update={"raw_html": fixed}) if fixed != placeholder.raw_html else placeholder
                )
            if placeholders != block.placeholders:
                updates["placeholders"] = placeholders
        repaired.append(block.model_copy(update=updates) if updates else block)
    return repaired


def _wrap_scroll_x(soup: BeautifulSoup, tag: Tag) -> Tag:
    """Wrap wide tables and display equations in `<div class="pf-scroll-x">` once."""
    parent = tag.parent
    if isinstance(parent, Tag) and "pf-scroll-x" in _tag_classes(parent):
        return parent
    wrapper = soup.new_tag("div", attrs={"class": "pf-scroll-x"})
    tag.wrap(wrapper)
    return wrapper


def _wrap_wide_elements_in_fragment(fragment_html: str) -> str:
    """Ensure every table and display equation inside a passthrough block is scroll-wrapped."""
    frag_soup = _parse_reader_html(fragment_html)
    container = frag_soup.body or frag_soup
    targets: list[Tag] = []
    for tag in container.find_all(True):
        if not isinstance(tag, Tag):
            continue
        classes = _tag_classes(tag)
        is_eq = bool(classes & {"ltx_equation", "ltx_equationgroup", "ltx_eqn_table", "ltx_displaymath", "ltx_DisplayMath"})
        is_table = (tag.name == "table" or "ltx_tabular" in classes) and "ltx_eqn_table" not in classes
        if is_eq or is_table:
            # Avoid double-wrapping nested tables inside an already-queued table/equation
            if any(anc in targets for anc in tag.parents):
                continue
            targets.append(tag)
    for t in targets:
        _wrap_scroll_x(frag_soup, t)
    return container.decode_contents() if isinstance(container, Tag) else str(frag_soup)


@dataclass(slots=True)
class _ExtractedFootnote:
    fn_id: str
    mark: str
    content_tag: Tag


def _extract_inline_footnotes(
    soup: BeautifulSoup,
    container: Tag,
    block_id: str,
) -> list[_ExtractedFootnote]:
    """Detach inline `<span class="ltx_note">` footnotes and replace with superscript refs."""
    extracted: list[_ExtractedFootnote] = []
    notes = [
        n
        for n in container.find_all(
            lambda t: isinstance(t, Tag)
            and bool(_tag_classes(t) & {"ltx_note", "ltx_footnote"})
        )
    ]
    # Process outermost notes only
    outer_notes = [n for n in notes if not any(anc in notes for anc in n.parents)]

    for idx, note in enumerate(outer_notes, start=1):
        mark_tag = note.find(class_="ltx_note_mark")
        mark = _plain_without_annotations(mark_tag) if mark_tag else str(idx)
        content_tag = note.find(class_="ltx_note_content") or note

        # Clone content tag and strip redundant leading footnote mark inside the body
        content_soup = _parse_reader_html(str(content_tag))
        cloned_body = content_soup.body.find(True) if content_soup.body else content_soup
        if isinstance(cloned_body, Tag):
            inner_mark = cloned_body.find(class_="ltx_note_mark")
            if inner_mark is not None:
                inner_mark.decompose()
            for outer_mark in list(cloned_body.find_all(class_="ltx_note_type")):
                if not getattr(outer_mark, "decomposed", False):
                    outer_mark.decompose()

        if not isinstance(cloned_body, Tag) or not (
            _plain_without_annotations(cloned_body) or cloned_body.select_one(_RENDERABLE_NON_PROSE)
        ):
            note.decompose()
            continue
        fn_id = note.get("id") or content_tag.get("id") or f"fn_{block_id}_{idx}"
        fn_id = str(fn_id)

        # Replace inline note with compact superscript anchor so sentence stays unbroken
        ref_link = soup.new_tag(
            "a",
            attrs={
                "class": "pf-footnote-ref",
                "href": f"#{fn_id}",
                "data-footnote-id": fn_id,
            },
        )
        sup = soup.new_tag("sup")
        sup.string = mark
        ref_link.append(sup)
        note.replace_with(ref_link)

        extracted.append(_ExtractedFootnote(fn_id=fn_id, mark=mark, content_tag=cloned_body))

    return extracted


# ---------------------------------------------------------------------------
# Atomic Inline Placeholder Extraction (`<ph id="0"/>`)
# ---------------------------------------------------------------------------


def _extract_math_latex(math_tag: Tag, *, allow_untyped_annotation: bool = True) -> str | None:
    alttext = math_tag.get("data-latex" if math_tag.name == "span" else "alttext")
    if isinstance(alttext, str) and alttext.strip():
        return alttext.strip()
    for ann in math_tag.find_all("annotation"):
        enc = str(ann.get("encoding", "")).lower()
        if "tex" in enc or (allow_untyped_annotation and not enc):
            txt = ann.get_text().strip()
            if txt:
                return txt
    return None


def _is_atomic_inline(tag: Tag) -> tuple[bool, str]:
    """Identify outermost atomic non-translatable inline nodes."""
    name = tag.name.lower()
    if name == "math" or (name == "span" and "pf-math" in _tag_classes(tag)):
        return True, "math"
    if name == "cite" or "ltx_cite" in _tag_classes(tag):
        return True, "cite"
    if name == "a":
        # Skip empty named anchors; keep visible references, footnote refs, and links
        text = _plain_without_annotations(tag)
        href = str(tag.get("href", "")).strip()
        if not text and not tag.find(["img", "svg", "math", "sup"]):
            return False, ""
        # The source HTML keeps the link. Expose descriptive labels as prose in translation.
        literal = re.fullmatch(r"(?:(?:https?://|www\.)\S+|[^\s@]+@[^\s@]+|[\w.-]+\.[a-z]{2,}(?:/\S*)?)", text, re.I)
        if text and not href.startswith("#") and not literal and _has_translatable_prose(text):
            return False, ""
        return True, "link"
    if name in {"code", "kbd", "samp", "tt"}:
        return True, "code"
    if name in {"img", "svg"}:
        return True, "inline_html"
    if name in {"sup", "sub"} and tag.find(["math", "a", "cite", "code"]) is None:
        # Preserve compact superscripts/subscripts (e.g., footnote numbers, CO2) if leaf-like
        txt = _plain_without_annotations(tag)
        if txt and len(txt) <= 12:
            return True, "inline_html"
    return False, ""


def _tokenize_inline_content(
    element: Tag, *, math_visible: bool = False, omit: set[int] | None = None, emphasis: bool = False,
) -> tuple[str, str, list[PlaceholderItem]]:
    """Walk an element top-down, replacing outermost atomic inline nodes with `<ph id="N"/>`.

    Returns `(en_text_with_ph, en_plain_readable, placeholders)`.
    """
    placeholders: list[PlaceholderItem] = []
    runs: list[tuple[str, str]] = []
    next_ph_id = 0

    def _walk(node: Any, omitted: bool = False, marker: str = "") -> None:
        nonlocal next_ph_id
        if isinstance(node, NavigableString):
            val = str(node)
            if val and not omitted:
                runs.append((val, marker))
            return

        if not isinstance(node, Tag):
            return

        name = node.name.lower()
        omitted = omitted or (omit is not None and id(node) in omit)
        if name in _MATH_ANNOTATIONS:
            return
        if name == "ph":
            if not omitted:
                runs.append((_plain_without_annotations(node, "", strip=False), ""))
            return
        if name == "br":
            if not omitted:
                runs.append((" ", marker))
            return

        is_atomic, ph_kind = _is_atomic_inline(node)
        if is_atomic:
            ph_id = str(next_ph_id)
            next_ph_id += 1
            if omitted:
                return
            latex: str | None = None
            if ph_kind == "math":
                latex = _extract_math_latex(node)
                visible = _plain_without_annotations(node)
                if math_visible and visible and not (node.get("alttext") or node.get("data-latex")):
                    summary = visible[:100]
                else:
                    summary = (latex or visible or "formula")[:100]
            elif ph_kind == "cite":
                summary = _clean_ws(_plain_without_annotations(node, "", strip=False))[:100] or "[citation]"
            elif ph_kind == "link":
                summary = _clean_ws(_plain_without_annotations(node, "", strip=False))[:100]
                if not summary and node.find("img") is None:
                    summary = str(node.get("href", ""))[:100]
            elif ph_kind == "code":
                summary = _clean_ws(_plain_without_annotations(node, "", strip=False))[:100] or "code"
            elif name == "img":
                summary = ""
            else:
                summary = (
                    str(node.get("alt", "")).strip()
                    or _clean_ws(_plain_without_annotations(node, "", strip=False))[:60]
                    or f"[{name}]"
                )

            placeholders.append(
                PlaceholderItem(
                    id=ph_id,
                    kind=ph_kind,  # type: ignore[arg-type]
                    raw_html=str(node),
                    summary=summary,
                    latex=latex,
                )
            )
            runs.append((f'<ph id="{ph_id}"/>', marker))
            return

        if emphasis:
            if _is_bold_tag(node):
                marker = "***" if marker in {"*", "***"} else "**"
            elif name in {"em", "i"} or "ltx_font_italic" in _tag_classes(node):
                marker = "***" if marker in {"**", "***"} else "*"
        for child in node.children:
            _walk(child, omitted, marker)

    for child in element.children:
        _walk(child)

    plain_text = _clean_ws("".join(text for text, _ in runs))
    if not emphasis:
        return plain_text, render_plain_with_placeholders(plain_text, placeholders), placeholders

    segments = [
        (marker, "".join(part for part, _ in group))
        for marker, group in groupby(runs, key=lambda run: run[1])
    ]
    marked: list[str] = []
    for index, (marker, text) in enumerate(segments):
        value = text.strip()
        if not marker or "*" in value or not _has_translatable_prose(value):
            marked.append(text)
            continue
        before = text[:len(text) - len(text.lstrip())]
        after = text[len(text.rstrip()):]
        left = marked[-1][-1:] if marked and not before else ""
        right = segments[index + 1][1][:1] if index + 1 < len(segments) and not after else ""
        # Where the delimiters would be ambiguous, keep the source text verbatim.
        if left in {"*", "\\"} or right == "*" or (
            marker == "*" and any(ch.isascii() and ch.isalnum() for ch in (left, right))
        ):
            marked.append(text)
        else:
            marked.append(f"{before}{marker}{value}{marker}{after}")
    return _clean_ws("".join(marked)), render_plain_with_placeholders(plain_text, placeholders), placeholders


def _is_natural_letter(ch: str) -> bool:
    """Return True for natural-language Unicode letters, excluding math-symbol letter blocks."""
    if not ch.isalpha():
        return False
    cat = unicodedata.category(ch)
    if cat not in {"Lu", "Ll", "Lt", "Lo"}:
        return False
    cp = ord(ch)
    # Exclude Letterlike math symbols (ℝ, ℤ, ℂ, ℏ, ℓ) & Mathematical Alphanumeric Symbols (𝑥, 𝛼, ...)
    return not (0x1D400 <= cp <= 0x1D7FF or 0x2100 <= cp <= 0x214F)


def _has_translatable_prose(en_text: str) -> bool:
    """Return True if text contains meaningful natural-language letters outside `<ph>` tags."""
    without_ph = re.sub(r"<ph\s+id=[\"'][^\"']+[\"']\s*/?>", " ", en_text)
    cleaned = _clean_ws(without_ph)
    if not cleaned:
        return False
    return any(_is_natural_letter(ch) for ch in cleaned)


def _is_punctuation_or_digits(text: str) -> bool:
    return all(ch.isspace() or ch.isdecimal() or unicodedata.category(ch).startswith("P") for ch in text)


def _collect_dom_attrs(tag: Tag) -> dict[str, str]:
    attrs: dict[str, str] = {}
    for key in ("id", "class", "data-footnote-mark", "data-footnote-id", "data-caption-preview"):
        val = tag.get(key)
        if not val:
            continue
        if isinstance(val, list):
            attrs[key] = " ".join(str(x) for x in val)
        else:
            attrs[key] = str(val)
    if tag.get("data-ltx-error-cleaned") or tag.select_one("[data-ltx-error-cleaned]"):
        attrs["ltx_error_cleaned"] = "true"
    return attrs


def _clean_caption_preview_text(caption: Tag) -> str:
    txt = _normalize_subcaption_label(_plain_without_annotations(caption))
    return re.sub(r" +(?=[:：])", "", txt)[:500]


_DOUBLE_SUBLABEL_RE = re.compile(r"^(\s*)\(\(([A-Za-z0-9]+)\)\)")
_BARE_SUBCAPTION_RE = re.compile(r"\([A-Za-z0-9]+\)")


def _normalize_subcaption_label(text: str) -> str:
    return _DOUBLE_SUBLABEL_RE.sub(r"\1(\2)", text)


def _normalize_caption_tags(caption: Tag) -> bool:
    changed = False
    for container in [caption, *caption.select(".ltx_tag_figure, .ltx_tag_table")]:
        leading_text = next((node for node in container.strings if node.strip()), None)
        if leading_text is not None and (normalized := _normalize_subcaption_label(leading_text)) != leading_text:
            leading_text.replace_with(normalized)
            changed = True
    return changed


def _is_caption_node(tag: Tag) -> bool:
    return tag.name in {"figcaption", "caption"} or "ltx_caption" in _tag_classes(tag)


def _is_float_node(tag: Tag) -> bool:
    return tag.name == "figure" or bool(_tag_classes(tag) & _PASSTHROUGH_FLOAT_CLASSES)


def _caption_number(caption: Tag, text: str | None = None) -> tuple[str, str] | None:
    if match := _CAPTION_NUMBER_RE.match(text if text is not None else _clean_caption_preview_text(caption)):
        return ("table" if match[1].lower().startswith("tab") else "figure", match[2].lower())
    return None


def _float_anchor_number(anchor: str) -> tuple[str, str] | None:
    if match := re.search(r"(?:^|\.)([FT])(\d+[a-z]?)$", anchor):
        return ("table" if match[1] == "T" else "figure", match[2])
    return None


def _normalize_inline_code(soup: BeautifulSoup, root: Tag) -> None:
    for span in root.select("span.ltx_font_typewriter"):
        if span.find(True) is None and re.fullmatch(r"\S{1,80}", _plain_without_annotations(span)):
            span.name = "code"
    for text in list(root.find_all(string=_OT1_TOKEN_RE)):
        if not _is_text_node(text) or text.find_parent(["math", "annotation", "annotation-xml", "svg"]):
            continue
        offset = 0
        for match in _OT1_TOKEN_RE.finditer(text):
            text.insert_before(NavigableString(text[offset:match.start()]))
            token = f"<|{match[1]}|>"
            if text.find_parent(["code", "pre", "kbd", "samp", "tt"]):
                text.insert_before(NavigableString(token))
            else:
                code = soup.new_tag("code")
                code.string = token
                text.insert_before(code)
            offset = match.end()
        text.replace_with(NavigableString(text[offset:]))


def _svg_image_href(image: Tag) -> str:
    return str(image.get("href", image.get("xlink:href", ""))).strip()


def _has_visual_body(root: Tag) -> bool:
    return bool(
        root.find("img", src=lambda src: bool(src and src.strip()))
        or root.select_one("svg :is(path, line, rect, circle, ellipse, polygon, polyline, use, text)")
        or any(_svg_image_href(image) for image in root.select("svg image"))
        or root.find(["td", "th", "math", "canvas", "video"])
        or root.select_one(".ltx_tabular")
        or _plain_without_annotations(root)
    )


def _has_textual_visual_body(body: Tag) -> bool:
    if body.find(lambda tag: tag.name == "pre" or _has_any_class(tag, _CALLOUT_CLASSES)):
        return True
    if body.has_attr("data-ltx-error-cleaned") or body.select_one("[data-ltx-error-cleaned]"):
        return False
    if any(_has_translatable_prose(_plain_without_annotations(tag)) for tag in body.select("blockquote, ul, ol")):
        return True
    # Short panel labels such as (a) or (b) are not body prose.
    return any(
        sum(map(_is_natural_letter, _plain_without_annotations(tag))) >= 12
        for tag in body.select("p, .ltx_p")
    )


# ---------------------------------------------------------------------------
# Main Document Tree Walker
# ---------------------------------------------------------------------------


def _section_level_from_tag(tag: Tag) -> int:
    name = tag.name.lower()
    classes = _tag_classes(tag)
    if "ltx_title_document" in classes:
        return 0
    for cls, level in _SECTION_TITLE_LEVELS.items():
        if cls in classes:
            return level
    if name in _HEADING_TAGS:
        return max(1, int(name[1]) - 1)
    return 1


def _is_theorem_title(classes: Iterable[str]) -> bool:
    return any(cls.startswith(("ltx_title_theorem", "ltx_title_proof")) for cls in classes)


def _is_theorem_container(tag: Tag) -> bool:
    return any(cls in {"ltx_theorem", "ltx_proof"} or cls.startswith("ltx_theorem_") for cls in _tag_classes(tag))


def _is_block_level_nontranslatable(tag: Tag) -> bool:
    name = tag.name.lower()
    classes = _tag_classes(tag)
    if name in {"table", "pre", "figure"}:
        return True
    if classes & (_NON_TRANSLATABLE_DIRECT_CLASSES | _PASSTHROUGH_FLOAT_CLASSES | _AUTHOR_CLASSES | {_TEXT_BOX_CLASS}):
        return True
    return _is_display_math(tag)


def _is_display_math(tag: Tag) -> bool:
    return (
        tag.name == "math" and str(tag.get("display", "")).lower() == "block"
    ) or (
        tag.name == "span" and "pf-math" in _tag_classes(tag) and tag.get("data-display") == "block"
    )


def _is_text_node(node: Any) -> bool:
    """Return True for real text nodes (excluding HTML comments, PIs, and doctypes)."""
    return isinstance(node, NavigableString) and not isinstance(
        node, (Comment, ProcessingInstruction, Doctype)
    )


def _is_citation_only_paragraph(tag: Tag) -> bool:
    """Recognize LaTeXML's standalone runs of otherwise invisible citations."""
    if len(tag.find_all("cite", limit=2)) < 2 or tag.css.closest(_LIST_OR_BIBLIOGRAPHY):
        return False
    cites = 0
    for child in tag.descendants:
        if isinstance(child, Tag):
            if child.name not in _CITATION_INLINE_TAGS:
                return False
            if _tag_classes(child) & (_EQUATION_CLASSES | _STRUCTURAL_LTX_CLASSES | {"pf-math"}):
                return False
            if child.name == "cite" and child.find_parent("cite") is None:
                cites += 1
        elif _is_text_node(child) and child.strip() and child.find_parent("cite") is None:
            return False
    return cites >= 2


def _split_roster_entries(tag: Tag, *, line_breaks: bool) -> list[list[Tag | NavigableString]]:
    """Split at HTML line breaks or text delimiters, keeping inline markup with each entry."""
    entries: list[list[Tag | NavigableString]] = [[]]
    for child in tag.children:
        if _is_text_node(child):
            parts = [str(child)] if line_breaks else _ROSTER_SEPARATOR.split(str(child))
            pieces = [[NavigableString(part)] if part else [] for part in parts]
        elif not isinstance(child, Tag):
            continue
        elif child.name == "br":
            pieces = [[], []]
        elif child.name == "sup":
            pieces = [[copy.copy(child)]]
        else:
            pieces = []
            attrs = child.attrs.copy()
            for part in _split_roster_entries(child, line_breaks=line_breaks):
                if not part:
                    pieces.append([])
                    continue
                wrapper = Tag(name=child.name, attrs=attrs.copy())
                wrapper.extend(part)
                pieces.append([wrapper])
                attrs.pop("id", None)
                attrs.pop("name", None)
        entries[-1].extend(pieces[0])
        entries.extend(pieces[1:])
    return entries


def _roster_entries(tag: Tag, *, line_breaks: bool) -> list[tuple[Tag, str]]:
    entries = []
    for nodes in _split_roster_entries(tag, line_breaks=line_breaks):
        span = Tag(name="span", attrs={"class": ["pf-roster-name"]})
        span.extend(nodes)
        if not span.get_text(strip=True):
            continue
        name = "".join(str(part) for part in span.strings if part.find_parent("sup") is None)
        entries.append((span, _ROSTER_MARKERS.sub("", _clean_ws(name))))
    return entries


def _is_name_token(token: str) -> bool:
    if token.endswith("."):
        return all(len(part) == 1 and part.isupper() for part in token[:-1].split("."))
    if len(token) == 1:
        return token.isupper()
    parts = _NAME_PART_SEPARATOR.split(token)
    starts_like_name = token[0].isupper() or (
        len(parts) > 1 and parts[1][:1].isupper() and ("'" in token or "’" in token)
    )
    return (
        all(part.isalpha() for part in parts)
        and starts_like_name
        and not token.isupper()
    )


def _extract_person_name_roster(tag: Tag) -> list[tuple[Tag, str]] | None:
    if tag.name not in {"p", "div"} or any(
        isinstance(child, Tag) and child.name not in _ROSTER_INLINE_TAGS for child in tag.children
    ):
        return None
    breaks = tag.find_all("br", limit=_MIN_ROSTER_ENTRIES - 1)
    if breaks:
        if len(breaks) < _MIN_ROSTER_ENTRIES - 1:
            return None
    elif len(_ROSTER_SEPARATOR.findall(tag.get_text())) < _MIN_ROSTER_ENTRIES - 1:
        return None
    if tag.css.closest(f"{_LIST_OR_BIBLIOGRAPHY}, blockquote, .ltx_quote, figure, table, pre"):
        return None
    for child in tag.find_all(True):
        if child.name not in _ROSTER_INLINE_TAGS or _tag_classes(child) & (
            _EQUATION_CLASSES | _STRUCTURAL_LTX_CLASSES | {"pf-math", "ltx_font_typewriter", "ltx_note", "ltx_footnote"}
        ):
            return None
        if child.name == "sup" and (
            child.find("br") is not None or not _ROSTER_SUPERSCRIPT.fullmatch(child.get_text(strip=True))
        ):
            return None

    entries = _roster_entries(tag, line_breaks=bool(breaks))
    names = [unicodedata.normalize("NFC", name) for _, name in entries]
    if len({name.casefold() for name in names}) < _MIN_ROSTER_ENTRIES:
        return None
    # A single emphasized lead line can be a heading inside the paragraph.
    if entries[0][0].find(_is_bold_tag) and not any(span.find(_is_bold_tag) for span, _ in entries[1:]):
        return None
    tokens = [name.split() for name in names]
    for words in tokens:
        if not 1 <= len(words) <= 5 or not _is_name_token(words[0]) or not _is_name_token(words[-1]):
            return None
        if not any(len(word) > 1 and word[0].isupper() and any(ch.islower() for ch in word) for word in words):
            return None
        particles = [word for word in words[1:-1] if not _is_name_token(word)]
        if len(particles) > 2 or any(not (word.isalpha() and word.islower() and len(word) <= 3) for word in particles):
            return None
    if sum(len(words) == 1 for words in tokens) * _MIN_ROSTER_ENTRIES > len(tokens):
        return None

    # Plain title case also describes glossaries and headings. Require name
    # punctuation, affiliation markup, or ordering by given/family name.
    if any(
        span.find("sup") or _ROSTER_MARKERS.search(span.get_text(strip=True))
        or any(ch in ".’'" for ch in name)
        for span, name in entries
    ):
        return entries
    for index in (0, -1):
        keys = [words[index].casefold() for words in tokens]
        if keys == sorted(keys):
            return entries
    return None


def _is_inline_child_node(node: Any) -> bool:
    """Return True if `node` can join a container's inline prose run rather than walking as a block."""
    if _is_text_node(node):
        return True
    if not isinstance(node, Tag):
        return False
    name = node.name.lower()
    if name not in _INLINE_CONTAINER_TAGS:
        return False
    if _is_display_math(node):
        return False
    classes = _tag_classes(node)
    if classes & _STRUCTURAL_LTX_CLASSES or _is_theorem_title(classes):
        return False
    return not any(
        isinstance(desc, Tag)
        and (
            desc.name.lower() in _BLOCK_DESCENDANT_TAGS
            or bool(_tag_classes(desc) & _STRUCTURAL_LTX_CLASSES)
            or _is_display_math(desc)
        )
        for desc in node.descendants
    )


def _latexml_paragraph_fragment_id(tag: Tag) -> re.Match[str] | None:
    classes = _tag_classes(tag)
    if tag.name not in {"p", "div"} or "ltx_p" not in classes or classes & (_CALLOUT_CLASSES | {"ltx_para"}):
        return None
    match = _LTX_PARAGRAPH_FRAGMENT_ID_RE.fullmatch(str(tag.get("id", "")))
    if match and tag.find_parent(class_="ltx_abstract") and keyword_list_text(_plain_without_annotations(tag)):
        return None
    return match if match and all(_is_inline_child_node(child) for child in tag.children) else None


def _needs_paragraph_fragment_space(left: str, right: str) -> bool:
    if not left or not right or left[-1].isspace() or right[0].isspace():
        return False
    if left[-1] in "\"'" or unicodedata.category(left[-1]) in {"Ps", "Pi"}:
        return False
    # Some source text uses a right quote as an opener (e.g. "reads ’" + "通义…’").
    if left[-1] in "’”" and (len(left) == 1 or left[-2].isspace()):
        return False
    closing_punctuation = ",.;:!?，。；：！？、"
    if right[0] in closing_punctuation or unicodedata.category(right[0]) == "Pe":
        return False
    # A right quote followed immediately by text can open a quote, as in ”远”and.
    return not (
        right[0] in "\"'’”"
        and (len(right) == 1 or right[1].isspace() or right[1] in closing_punctuation)
    )


def _merge_latexml_paragraph_fragments(root: Tag) -> None:
    """Rejoin inline LaTeXML paragraph fragments within a single sibling run."""
    for first in root.select("p.ltx_p[id], div.ltx_p[id]"):
        if (fragment_id := _latexml_paragraph_fragment_id(first)) is None:
            continue
        prefix, number = fragment_id[1], int(fragment_id[2])
        left = _plain_without_annotations(first, "", strip=False)
        empty_anchors: list[Tag] = []
        for sibling in first.next_siblings:
            if isinstance(sibling, NavigableString) and (not _is_text_node(sibling) or not sibling.strip()):
                continue
            if not isinstance(sibling, Tag):
                break
            if (
                sibling.name in {"a", "span"}
                and sibling.attrs.keys() <= {"id", "name", "aria-hidden"}
                and all(_is_text_node(child) and not child.strip() for child in sibling.children)
            ):
                empty_anchors.append(sibling)
                continue
            next_id = _latexml_paragraph_fragment_id(sibling)
            if not next_id or next_id[1] != prefix or (next_number := int(next_id[2])) <= number:
                break

            right = _plain_without_annotations(sibling, "", strip=False)
            first.extend(empty_anchors)
            empty_anchors.clear()
            if _needs_paragraph_fragment_space(left, right):
                first.append(NavigableString(" "))
            # Keep the fragment's anchor and any inline language/formatting attributes.
            sibling.name = "span"
            classes = [cls for cls in sibling.get_attribute_list("class") if cls != "ltx_p"]
            if classes:
                sibling["class"] = classes
            else:
                del sibling["class"]
            first.append(sibling)
            left = right or left
            number = next_number


def _clone_dom_node(item: Any) -> Any:
    if isinstance(item, NavigableString):
        return NavigableString(str(item))
    return copy.deepcopy(item)


class _DomBlockBuilder:
    def __init__(self, paper_id: str, soup: BeautifulSoup, document_title: Tag | None) -> None:
        self.paper_id = paper_id
        self.soup = soup
        self._pending_document_title = document_title
        self.blocks: list[PaperBlock] = []
        self._section_ids: set[str] = set()

        self.current_section_id: str | None = None
        self.current_section_title: str = ""
        self.current_section_level: int = 0
        self.in_abstract: bool = False
        self.in_theorem: bool = False
        self.in_blockquote: bool = False
        self.in_callout: bool = False
        self._callout_count = 0

        self.table_count: int = 0
        self.figure_count: int = 0

    def _next_block_id(self) -> str:
        return f"b_{len(self.blocks) + 1:04d}"

    def _emit_pre_title_media(self, nodes: list[Any]) -> None:
        """Keep an inline run only if it contains images/SVGs without surrounding content."""
        media: list[Tag] = []
        pending = nodes[::-1]
        while pending:
            node = pending.pop()
            if isinstance(node, Tag):
                if _tag_classes(node) & _NON_EMBLEM_CLASSES:
                    return
                if node.name in _EMBLEM_TAGS:
                    media.append(node)
                elif node.name in {"a", "b", "br", "em", "i", "span", "strong"}:
                    pending.extend(reversed(node.contents))
                else:
                    return
            elif _is_text_node(node) and node.strip():
                return
        for tag in media:
            if "pf-masthead-emblem" not in _tag_classes(tag):
                tag["class"] = [*tag.get_attribute_list("class"), "pf-masthead-emblem"]
            self.emit_passthrough(tag)

    def emit_passthrough(
        self,
        tag: Tag,
        *,
        html_override: str | None = None,
        dom_tag_override: str | None = None,
        dom_attrs_override: dict[str, str] | None = None,
        plain_override: str | None = None,
        span_full_width: bool = True,
    ) -> None:
        raw_html = html_override if html_override is not None else str(tag)
        wrapped_html = _wrap_wide_elements_in_fragment(raw_html)
        if not wrapped_html.strip():
            return
        plain = plain_override
        if plain is None:
            plain = render_plain_with_placeholders(_plain_without_annotations(BeautifulSoup(wrapped_html, "lxml")))
        block_id = self._next_block_id()
        self.blocks.append(
            PaperBlock(
                paper_id=self.paper_id,
                block_id=block_id,
                order_index=len(self.blocks),
                section_id=self.current_section_id,
                section_title=self.current_section_title,
                section_level=self.current_section_level,
                kind="passthrough",
                translatable=False,
                span_full_width=span_full_width,
                dom_tag=dom_tag_override or tag.name.lower(),
                dom_attrs=dom_attrs_override if dom_attrs_override is not None else _collect_dom_attrs(tag),
                en_html=wrapped_html,
                en_text="",
                en_plain=plain,
                placeholders=[],
                status="skipped",
            )
        )

    def _emit_person_name_roster(self, tag: Tag, entries: list[tuple[Tag, str]]) -> None:
        roster = self.soup.new_tag("div", attrs={"class": "pf-author-roster"})
        for index, (span, _) in enumerate(entries):
            if index:
                separator = self.soup.new_tag("span", attrs={"class": "pf-roster-sep", "aria-hidden": "true"})
                separator.string = "·"
                roster.append(separator)
            roster.append(span)
        self.emit_passthrough(
            tag,
            html_override=str(roster),
            dom_tag_override="div",
            dom_attrs_override={**_collect_dom_attrs(tag), "data-pf-roster": "true"},
            plain_override=" · ".join(name for _, name in entries),
            span_full_width=False,
        )

    def emit_translatable(
        self,
        tag: Tag,
        kind: BlockKind,
        *,
        dom_tag_override: str | None = None,
        extra_attrs: dict[str, str] | None = None,
        heading_level: int | None = None,
    ) -> str | None:
        block_id = self._next_block_id()
        if kind == "title":
            _remove_title_notes(tag)
        if kind == "caption":
            _normalize_caption_tags(tag)
        footnotes = _extract_inline_footnotes(self.soup, tag, block_id)
        en_text, en_plain, placeholders = _tokenize_inline_content(
            tag, math_visible=kind in {"title", "heading"}, emphasis=kind not in {"title", "heading"},
        )

        if not en_text or (kind == "abstract" and _is_abstract_label(en_text)):
            self._emit_footnotes(footnotes)
            return None

        # Keep renderable non-prose, but not bare paragraph markers.
        bare_subcaption = kind == "caption" and _BARE_SUBCAPTION_RE.fullmatch(en_text)
        if kind not in {"title", "heading"} and not bare_subcaption and not _has_translatable_prose(en_text):
            renderable = any("pf-footnote-ref" not in _tag_classes(t) for t in tag.select(_RENDERABLE_NON_PROSE))
            marker_only = _is_punctuation_or_digits(re.sub(r'<ph id="\d+"/>', "", en_text))
            if renderable or not marker_only:
                self.emit_passthrough(tag)
            self._emit_footnotes(footnotes)
            return None

        dom_attrs = _collect_dom_attrs(tag)
        if extra_attrs:
            dom_attrs.update(extra_attrs)

        en_html = tag.decode_contents() if tag.name.lower() in {"p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "figcaption", "caption", "blockquote", "div", "span"} else str(tag)

        if kind == "title":
            en_text, en_plain = normalize_paper_title(en_text), normalize_paper_title(en_plain)
        block = PaperBlock(
            paper_id=self.paper_id,
            block_id=block_id,
            order_index=len(self.blocks),
            section_id=self.current_section_id,
            section_title=self.current_section_title,
            section_level=self.current_section_level if heading_level is None else heading_level,
            kind=kind,
            translatable=True,
            span_full_width=False,
            dom_tag=dom_tag_override or tag.name.lower(),
            dom_attrs=dom_attrs,
            en_html=en_html,
            en_text=en_text,
            en_plain=en_plain,
            placeholders=placeholders,
            status="pending",
        )
        self.blocks.append(_separate_abstract_keywords(block))
        self._emit_footnotes(footnotes)
        return block_id

    def _emit_footnotes(self, footnotes: list[_ExtractedFootnote]) -> None:
        for fn in footnotes:
            fn_en_text, fn_en_plain, fn_placeholders = _tokenize_inline_content(fn.content_tag, emphasis=True)
            translatable = _has_translatable_prose(fn_en_text)
            fn_block_id = self._next_block_id()
            self.blocks.append(
                PaperBlock(
                    paper_id=self.paper_id,
                    block_id=fn_block_id,
                    order_index=len(self.blocks),
                    section_id=self.current_section_id,
                    section_title=self.current_section_title,
                    section_level=self.current_section_level,
                    kind="footnote",
                    translatable=translatable,
                    span_full_width=False,
                    dom_tag="aside",
                    dom_attrs={
                        "id": fn.fn_id,
                        "class": "pf-footnote",
                        "data-footnote-mark": fn.mark,
                    },
                    en_html=fn.content_tag.decode_contents(),
                    en_text=fn_en_text if translatable else "",
                    en_plain=fn_en_plain if translatable else _plain_without_annotations(fn.content_tag),
                    placeholders=fn_placeholders if translatable else [],
                    status="pending" if translatable else "skipped",
                )
            )

    def _current_prose_kind(self) -> BlockKind:
        if self.in_abstract:
            return "abstract"
        if self.in_theorem:
            return "theorem"
        if self.in_blockquote or self.in_callout:
            return "blockquote"
        return "paragraph"

    def _flush_inline_buffer(
        self,
        buffer: list[Any],
        *,
        kind: BlockKind,
        wrapper_tag: str = "p",
        dom_tag_override: str | None = None,
    ) -> None:
        if not buffer:
            return
        items = list(buffer)
        buffer.clear()

        non_ws = [
            it
            for it in items
            if (isinstance(it, Tag) or (_is_text_node(it) and str(it).strip()))
        ]
        if not non_ws:
            return

        if self._pending_document_title is not None:
            self._emit_pre_title_media(non_ws)
            return

        # Keep standalone media children (`<img>`/`<svg>` with no surrounding prose) with their exact tag/attrs
        if (
            len(non_ws) == 1
            and isinstance(non_ws[0], Tag)
            and non_ws[0].name.lower() in _EMBLEM_TAGS
            and kind != "caption"
        ):
            self.emit_passthrough(non_ws[0])
            return

        wrapper = self.soup.new_tag(wrapper_tag)
        for item in items:
            wrapper.append(_clone_dom_node(item))

        plain_text = _plain_without_annotations(wrapper)
        if not _has_translatable_prose(plain_text) and wrapper.select_one(_RENDERABLE_NON_PROSE) is None:
            return

        self.emit_translatable(wrapper, kind, dom_tag_override=dom_tag_override)

    def _walk_container_children(
        self,
        node: Tag,
        *,
        prose_kind: BlockKind | None = None,
        skip_tag: Callable[[Tag], bool] | None = None,
    ) -> None:
        """Walk container children in DOM order, preserving direct text/inline nodes alongside block children."""
        buffer: list[Any] = []
        resolved_kind = prose_kind or self._current_prose_kind()

        for child in list(node.children):
            if isinstance(child, (Comment, ProcessingInstruction, Doctype)):
                continue
            if isinstance(child, Tag) and skip_tag is not None and skip_tag(child):
                self._flush_inline_buffer(buffer, kind=resolved_kind)
                continue
            if _is_inline_child_node(child):
                buffer.append(child)
            elif isinstance(child, Tag):
                self._flush_inline_buffer(buffer, kind=resolved_kind)
                self.walk(child)

        self._flush_inline_buffer(buffer, kind=resolved_kind)

    def _emit_caption_tag(self, caption_tag: Tag) -> None:
        """Emit all caption content in DOM order, preserving both `<p>` children and sibling text/inline nodes."""
        has_block_child = any(
            isinstance(child, Tag) and not _is_inline_child_node(child)
            for child in caption_tag.children
        )
        if not has_block_child:
            self.emit_translatable(caption_tag, "caption", dom_tag_override="figcaption")
            return

        buffer: list[Any] = []
        for child in list(caption_tag.children):
            if isinstance(child, (Comment, ProcessingInstruction, Doctype)):
                continue
            if _is_inline_child_node(child):
                buffer.append(child)
            elif isinstance(child, Tag):
                self._flush_inline_buffer(
                    buffer,
                    kind="caption",
                    wrapper_tag="figcaption",
                    dom_tag_override="figcaption",
                )
                if _is_block_level_nontranslatable(child):
                    self.walk(child)
                    continue
                child_has_block = any(
                    isinstance(gc, Tag) and not _is_inline_child_node(gc)
                    for gc in child.children
                )
                if child_has_block:
                    self._emit_caption_tag(child)
                else:
                    self.emit_translatable(child, "caption", dom_tag_override="figcaption")

        self._flush_inline_buffer(
            buffer,
            kind="caption",
            wrapper_tag="figcaption",
            dom_tag_override="figcaption",
        )

    def _handle_standalone_table(self, tag: Tag) -> None:
        """Emit a standalone data `<table>`, extracting any `<caption>` as a translatable caption block."""
        if _is_spacer_table(tag):
            return
        if self.in_callout and "ltx_tabular" in _tag_classes(tag) and self._unwrap_callout_table(tag):
            return
        self.table_count += 1
        captions = [
            c
            for c in tag.find_all("caption")
            if isinstance(c, Tag) and c.find_parent("table") is tag
        ]
        first_body_seen = False
        caption_before_body = True
        for child in tag.children:
            if not isinstance(child, Tag):
                continue
            cname = child.name.lower()
            if cname == "caption":
                caption_before_body = not first_body_seen
                break
            if cname in {"thead", "tbody", "tfoot", "tr"}:
                first_body_seen = True

        body = copy.deepcopy(tag)
        for cap in body.find_all("caption"):
            if cap.find_parent("table") is body:
                cap.decompose()
        if caption_before_body:
            self._emit_bound_captions(captions)
        self._emit_visual_body(tag, body, captions[-1] if captions else None, captions)
        if not caption_before_body:
            self._emit_bound_captions(captions)

    def _unwrap_callout_table(self, tag: Tag) -> bool:
        if tag.select_one('caption, thead, table, [rowspan]:not([rowspan="1"]), [colspan]:not([colspan="1"])'):
            return False
        rows = [row for row in tag.find_all("tr") if row.find_parent("table") is tag]
        cells = [row.find_all(["th", "td"], recursive=False) for row in rows]
        if not cells or any(len(row) != 2 or row[1].name == "th" or row[0].get("scope") in {"col", "colgroup"}
                            for row in cells):
            return False
        labels, bodies = zip(*[
            [_plain_without_annotations(cell) for cell in row] for row in cells
        ], strict=True)
        if not all(0 < len(label) <= 28 for label in labels) or sum(map(len, bodies)) < 40 * len(rows):
            return False
        if len(rows) > 1 and len(bodies[0]) < 25:
            return False
        prose_rows = sum(
            len(text) >= 25 and sum(ch.isalpha() for ch in text) >= len(text) / 2
            for text in bodies
        )
        if prose_rows * 2 <= len(rows):
            return False
        for index, (row, (left, right), label) in enumerate(zip(rows, cells, labels, strict=True)):
            wrapper = self.soup.new_tag("blockquote")
            label_tag = self.soup.new_tag("strong", attrs={"class": "pf-callout-item-label"})
            label_tag.string = label
            wrapper.append(label_tag)
            wrapper.append(NavigableString(" "))
            for child in right.contents:
                wrapper.append(_clone_dom_node(child))
            anchors = [tag] if index == 0 else []
            anchors.extend([row, left, *left.find_all(id=True), right])
            for anchor in anchors:
                if anchor_id := anchor.get("id"):
                    wrapper.insert(0, self.soup.new_tag("span", attrs={"id": anchor_id, "aria-hidden": "true"}))
            self.emit_translatable(wrapper, "blockquote")
        return True

    def _handle_callout(self, tag: Tag) -> None:
        if self.in_callout:
            self._walk_container_children(tag, prose_kind="blockquote")
            return
        self._callout_count += 1
        callout_id = f"callout-{self._callout_count:04d}"
        tag["data-callout-id"] = callout_id
        header = tag.find(attrs={"data-callout-header": "true"}, recursive=False)
        if header is None:
            first = next((node for node in tag.descendants if isinstance(node, Tag) and (
                node.name in _HEADING_TAGS | {"p", "pre", "table", "img", "svg", "li"} or "ltx_p" in _tag_classes(node)
            )), None)
            if first is not None and (first.name in _HEADING_TAGS or first.name == "p" or "ltx_p" in _tag_classes(first)):
                first_text = _plain_without_annotations(first)
                bold = any(
                    _is_bold_tag(child) and _plain_without_annotations(child) == first_text
                    for child in [first, *first.find_all(True)]
                )
                if first.name in _HEADING_TAGS or bold:
                    header = first
        start = len(self.blocks)
        self.in_callout = True
        self._walk_container_children(tag, prose_kind="blockquote")
        self.in_callout = False
        members = self.blocks[start:]
        if not members:
            return
        first_block = members[0]
        title = _plain_without_annotations(header) if header is not None else ""
        if 0 < len(title) <= 120 and first_block.translatable and _clean_ws(first_block.en_plain) == title:
            first_block.dom_attrs["callout_role"] = "title"
        else:
            title = ""
        for block in members:
            block.dom_attrs["callout_id"] = callout_id
            if title:
                block.dom_attrs["callout_title"] = title
        if anchor := tag.get("id"):
            if primary := first_block.dom_attrs.get("id"):
                first_block.en_html = self._with_anchor_aliases(first_block.en_html, [str(anchor)], primary)
            else:
                first_block.dom_attrs["id"] = str(anchor)

    def _emit_bound_captions(self, captions: list[Tag], main: Tag | None = None) -> None:
        for caption in captions:
            clone = copy.deepcopy(caption)
            clone.attrs.pop("id", None)  # The corresponding visual owns the original anchor.
            first = len(self.blocks)
            self._emit_caption_tag(clone)
            if main is not None and caption is not main:
                for block in self.blocks[first:]:
                    if block.kind == "caption":
                        block.dom_attrs["caption_role"] = "subcaption"

    def _split_numbered_float(
        self, tag: Tag, numbered: list[Tag], main: Tag, inherited_anchor: str | None,
    ) -> bool:
        """Split caption-delimited panels if each has a separate visual body."""
        def panel_media(container: Tag) -> list[Tag]:
            media_nodes = container.select(f"img, svg, table, .ltx_tabular, canvas, video, .{_TEXT_BOX_CLASS}")
            media_ids = {id(node) for node in media_nodes}
            return [
                node for node in media_nodes
                if not any(id(parent) in media_ids or _is_caption_node(parent) for parent in node.parents)
            ]

        media = panel_media(tag)
        media_ids = {id(node) for node in media}
        if len(media) < len(numbered) or any(id(parent) in media_ids for caption in numbered for parent in caption.parents):
            # A caption inside its table cannot serve as a boundary between panels.
            return False
        caption_positions = {id(caption): i for i, caption in enumerate(numbered)}
        captions_first = any(node is media[0] for node in numbered[0].next_elements)
        grouped = len(media) == len(numbered) and (
            any(node is numbered[0] for node in media[-1].next_elements)
            or any(node is media[0] for node in numbered[-1].next_elements)
        )
        markers = caption_positions | ({id(node): i for i, node in enumerate(media)} if grouped else {})
        ancestors = {id(parent) for marker in [*numbered, *(media if grouped else [])] for parent in marker.parents}
        position = 0

        def partition(node: Tag) -> dict[int, Tag]:
            parts: dict[int, Tag] = {}

            def append(index: int, child: Tag | NavigableString) -> None:
                if index not in parts:
                    attrs = copy.deepcopy(node.attrs)
                    if (node is tag and numbered[index] is not main) or (node is not tag and parts):
                        attrs.pop("id", None)
                    parts[index] = self.soup.new_tag(node.name, attrs=attrs)
                parts[index].append(child)

            nonlocal position
            for child in node.children:
                if id(child) in markers:
                    position = markers[id(child)]
                    append(position, _clone_dom_node(child))
                    if id(child) in caption_positions and not captions_first:
                        position = min(position + 1, len(numbered) - 1)
                elif isinstance(child, Tag) and id(child) in ancestors:
                    for index, part in partition(child).items():
                        append(index, part)
                else:
                    append(position, _clone_dom_node(child))
            return parts

        parts = partition(tag)
        if len(parts) != len(numbered):
            return False
        for part in parts.values():
            body = _clone_dom_node(part)
            for caption in body.find_all(_is_caption_node):
                if not caption.decomposed:
                    caption.decompose()
            if not panel_media(body) or not _has_visual_body(body):
                return False
        for index, part in sorted(parts.items()):
            self._handle_figure_or_float(part, inherited_anchor=inherited_anchor if numbered[index] is main else None)
        return True

    def _handle_figure_or_float(self, tag: Tag, *, inherited_anchor: str | None = None) -> None:
        """Split a figure/table/algorithm float into non-translatable body + translatable captions."""
        classes = _tag_classes(tag)
        captions = [cap for cap in tag.find_all(_is_caption_node) if cap.find_parent(_is_caption_node) is None]
        main_captions = [cap for cap in captions if cap.find_parent(_is_float_node) is tag]
        anchor = str(tag.get("id") or "")
        anchor_number = _float_anchor_number(anchor)
        numbered = [(cap, number) for cap in main_captions if (number := _caption_number(cap))]
        main = next((cap for cap, number in reversed(numbered) if number == anchor_number), None)
        if main is None:
            main = numbered[-1][0] if numbered else (main_captions[-1] if main_captions else None)
        main_number = _caption_number(main) if main is not None else None
        distinct_panels = {number: cap for cap, number in numbered if main_number and number[0] == main_number[0]}
        if main is not None and main_number is not None and len(distinct_panels) > 1:
            distinct_panels[main_number] = main
            panel_ids = {id(panel) for panel in distinct_panels.values()}
            independent = [cap for cap in main_captions if id(cap) in panel_ids]
            if self._split_numbered_float(tag, independent, main, inherited_anchor):
                return

        # Independently numbered nested panels are separate visuals, unlike (a)/(b) subfigures.
        panels: list[tuple[Tag, tuple[str, str]]] = []
        for child in tag.find_all(_is_float_node):
            if child.find_parent(_is_float_node) is not tag:
                continue
            for cap in reversed(captions):
                if cap.find_parent(_is_float_node) is not child:
                    continue
                if (number := _caption_number(cap)) and (
                    main is None or (main_number and number != main_number)
                ):
                    panels.append((child, number))
                    break
        panel_ids = {id(child) for child, _ in panels}
        extra_captions = [cap for cap, number in numbered if main_number and number[0] != main_number[0]]
        detached = {id(cap) for cap in extra_captions}
        bound_captions = [
            cap for cap in captions
            if id(cap) not in detached and not any(id(parent) in panel_ids for parent in cap.parents)
        ]

        body = copy.deepcopy(tag)
        for original, clone in zip(tag.find_all(True), body.find_all(True), strict=True):
            if not clone.decomposed and (id(original) in panel_ids or _is_caption_node(original)):
                clone.decompose()
        # An outer wrapper may carry the anchor of one of its child tables.
        wrapper_only = bool(panels) and main is None and not _has_visual_body(body)
        anchor_panel = None
        if wrapper_only and anchor:
            anchor_panel = next((panel for panel, number in panels if number == anchor_number), panels[0][0])
        for panel, _ in panels:
            panel_anchor = anchor if panel is anchor_panel else None
            self._handle_figure_or_float(panel, inherited_anchor=panel_anchor)
        if wrapper_only:
            return

        is_other_float = bool(classes & {"ltx_float_algorithm", "ltx_listing", "ltx_lstlisting"})
        is_table = not is_other_float and (
            main_number is not None and main_number[0] == "table"
            or main_number is None and (
                "ltx_table" in classes or ("ltx_figure" not in classes and body.select_one("table, .ltx_tabular") is not None)
            )
        )
        is_figure = not is_other_float and not is_table and (tag.name == "figure" or "ltx_figure" in classes)
        self.table_count += is_table
        self.figure_count += is_figure

        first_child = tag.find(True, recursive=False)
        caption_first = not is_figure and (
            (first_child is not None and _is_caption_node(first_child))
            or any(cap.name == "caption" for cap in bound_captions)
        )
        if caption_first:
            self._emit_bound_captions(bound_captions, main)
        self._emit_visual_body(
            tag, body, main, bound_captions, inherited_anchor=inherited_anchor,
            visual_kind="table" if is_table else "figure" if is_figure else None,
        )
        if not caption_first:
            self._emit_bound_captions(bound_captions, main)
        for caption in extra_captions:
            self._emit_caption_tag(caption)

    def _emit_visual_body(
        self,
        tag: Tag,
        body: Tag,
        caption: Tag | None,
        bound_captions: list[Tag],
        *,
        inherited_anchor: str | None = None,
        visual_kind: str | None = None,
    ) -> None:
        attrs = _collect_dom_attrs(tag)
        aliases = [str(cap["id"]) for cap in bound_captions if cap.get("id")]
        if inherited_anchor:
            if attrs.get("id"):
                aliases.append(attrs["id"])
            attrs["id"] = body["id"] = inherited_anchor
        if visual_kind:
            classes = [cls for cls in body.get_attribute_list("class") if cls not in {"ltx_figure", "ltx_table"}]
            body["class"] = [f"ltx_{visual_kind}", *classes]
            attrs["class"] = " ".join(body["class"])
        has_body = _has_visual_body(body)
        if not (
            has_body or caption is not None or attrs.get("id")
            or (visual_kind and (attrs.get("ltx_error_cleaned") or body.has_attr("data-missing-visual")))
        ):
            return
        preview = _clean_caption_preview_text(caption) if caption is not None else ""
        if preview:
            attrs.update({"caption_text": preview, "data-caption-preview": preview})
            body["data-caption-preview"] = preview
        media = body.select("img, svg, table, .ltx_tabular, canvas, video, [data-missing-visual]")
        has_outer_media = any(
            not _is_inside_any_class(node, _CALLOUT_CLASSES)
            or (visual_kind == "table" and node.name != "table" and "ltx_tabular" in _tag_classes(node))
            for node in media
        )
        first = len(self.blocks)
        if (
            self.in_callout and visual_kind == "table" and caption is None
            and len(media) == 1 and media[0].name == "table" and "ltx_tabular" in _tag_classes(media[0])
            and _plain_without_annotations(body) == _plain_without_annotations(media[0])
        ):
            self._unwrap_callout_table(media[0])
        elif (
            visual_kind and not has_outer_media and not body.has_attr("data-missing-visual")
            and _has_textual_visual_body(body)
        ):
            self._walk_container_children(body)
        if len(self.blocks) > first:
            block = self.blocks[first]
            if block.dom_attrs.get("id"):
                aliases.append(block.dom_attrs["id"])
            block.dom_attrs.update({
                **{k: attrs[k] for k in ("id", "caption_text") if k in attrs},
                "text_visual_kind": visual_kind,
            })
            block.en_html = self._with_anchor_aliases(block.en_html, aliases, block.dom_attrs.get("id"))
            return
        for alias in dict.fromkeys(aliases):
            if alias != attrs.get("id") and body.find(id=alias) is None:
                body.append(self.soup.new_tag("span", attrs={"id": alias, "aria-hidden": "true"}))
        if (
            (not has_body and "ltx_lstlisting" not in _tag_classes(tag))
            or (visual_kind and not has_outer_media)
            or body.has_attr("data-missing-visual")
            or body.find(attrs={"data-missing-visual": True})
            or any(not str(img.get("src") or "").strip() for img in body.find_all("img"))
            or any(not _svg_image_href(image) for image in body.select("svg image"))
        ):
            attrs["data-missing-visual"] = body["data-missing-visual"] = "true"
        self.emit_passthrough(tag, html_override=str(body), dom_attrs_override=attrs)

    def _with_anchor_aliases(self, html: str, aliases: list[str], primary: str | None) -> str:
        return "".join(
            str(self.soup.new_tag("span", attrs={"id": alias, "aria-hidden": "true"}))
            for alias in dict.fromkeys(aliases) if alias != primary
        ) + html

    def _handle_paragraph_like(self, tag: Tag, kind: BlockKind) -> None:
        """Emit a paragraph, splitting out any embedded display equations/tables/figures."""
        embedded_blocks = tag.find_all(_is_block_level_nontranslatable)
        if not embedded_blocks:
            self.emit_translatable(tag, kind)
            return

        block_ids = {id(child) for child in embedded_blocks}
        containers = {id(parent) for child in embedded_blocks for parent in child.parents}

        def split(wrapper: Tag) -> Iterable[tuple[Tag, bool]]:
            run: Tag | None = None
            attrs = copy.deepcopy(wrapper.attrs)

            for child in wrapper.children:
                if id(child) in block_ids:
                    parts = ((child, True),)
                elif id(child) in containers:
                    parts = split(child)
                else:
                    parts = ((_clone_dom_node(child), False),)
                for part, is_block in parts:
                    if is_block:
                        if run is not None:
                            yield run, False
                            run = None
                        yield part, True
                    else:
                        if run is None:
                            run = self.soup.new_tag(wrapper.name, attrs=attrs.copy())
                            attrs.pop("id", None)
                        run.append(part)
            if run is not None:
                yield run, False

        for part, is_block in split(tag):
            if is_block:
                self.walk(part)
            else:
                self.emit_translatable(part, kind)

    def walk(self, node: Tag) -> None:
        if not isinstance(node, Tag):
            return
        name = node.name.lower()
        classes = _tag_classes(node)
        # Walk through wrappers on the way to the title without treating the preamble as body content.
        if self._pending_document_title is not None:
            if node is self._pending_document_title:
                self._pending_document_title = None
                self.emit_translatable(node, "title", dom_tag_override="h1")
            elif any(parent is node for parent in self._pending_document_title.parents):
                self._walk_container_children(node)
            elif classes & _AUTHOR_CLASSES:
                self.emit_passthrough(node)
            elif not classes & _NON_EMBLEM_CLASSES:
                if name in _EMBLEM_TAGS:
                    self._emit_pre_title_media([node])
                elif name == "p" or "ltx_p" in classes:
                    self._emit_pre_title_media(node.contents)
                elif name in {"article", "div", "header", "main", "section"} and not node.select_one(
                    ":scope > :is(figcaption, caption, .ltx_caption)"
                ):
                    self._walk_container_children(node)
            return

        # 1. Skip pure navigation / footer / TOC chrome
        if classes & _CHROME_CLASSES or (name == "nav" and not classes):
            return

        if classes & _CALLOUT_CLASSES:
            self._handle_callout(node)
            return

        # 2. Author / affiliation blocks -> non-translatable passthrough
        if classes & _AUTHOR_CLASSES:
            self.emit_passthrough(node)
            return

        # 3. Bibliography -> single non-translatable passthrough (siblings AFTER it like Appendix still walk!)
        if "ltx_bibliography" in classes or (
            name == "section" and str(node.get("id", "")).lower() in {"bib", "references", "bibliography"}
        ):
            self.emit_passthrough(node)
            return

        # 4. Paper document title
        if "ltx_title_document" in classes:
            self.emit_translatable(node, "title", dom_tag_override="h1")
            return

        # 5. Abstract container
        if "ltx_abstract" in classes:
            prev_sec = (self.current_section_id, self.current_section_title, self.current_section_level)
            self.current_section_id = str(node.get("id") or "abstract")
            self.current_section_title = "Abstract"
            self.current_section_level = 1
            prev_abs = self.in_abstract
            self.in_abstract = True

            first_before = len(self.blocks)
            _remove_abstract_labels(node)
            self._walk_container_children(node, prose_kind="abstract")
            if len(self.blocks) > first_before:
                self._section_ids.add(self.current_section_id)
            self.in_abstract = prev_abs
            self.current_section_id, self.current_section_title, self.current_section_level = prev_sec
            return

        # 6. Figures, Tables, Algorithm/Code floats (keep captions translatable, body passthrough)
        if name == "figure" or bool(classes & _PASSTHROUGH_FLOAT_CLASSES):
            self._handle_figure_or_float(node)
            return

        # 7. Standalone display equations, data tables, code/verbatim blocks -> non-translatable passthrough
        if name == "span" and _is_display_math(node) and (latex := _extract_math_latex(node)):
            self.emit_passthrough(node, html_override=_display_equation_html(latex), dom_tag_override="div")
            return
        if (
            name in {"table", "pre"}
            or bool(classes & _NON_TRANSLATABLE_DIRECT_CLASSES)
            or _is_display_math(node)
        ):
            if name == "table" and not bool(classes & {"ltx_eqn_table", "ltx_equation", "ltx_equationgroup"}):
                self._handle_standalone_table(node)
                return
            if "ltx_tabular" in classes and name != "table":
                self.table_count += 1
            self.emit_passthrough(node)
            return

        # 8. Standalone block-level SVG or IMG outside figures
        if name in _EMBLEM_TAGS:
            self.emit_passthrough(node)
            return

        # 9. Section / subsection headings
        theorem_title = _is_theorem_title(classes)
        if name in _HEADING_TAGS or classes & _SECTION_TITLE_LEVELS.keys() or theorem_title:
            # Ignore caption titles inside figures (already handled) or bibliography titles
            if "ltx_title_bibliography" in classes:
                return
            level = _section_level_from_tag(node)
            dom_tag = name if name in _HEADING_TAGS else f"h{min(level + 1, 6)}"
            # Prefer enclosing <section>'s id only when it hasn't already been claimed by a parent heading;
            # otherwise use the heading's own id or a deterministic unique fallback so flat h3/h4 headings
            # never collide with their parent <section id> and get dropped from TOC.
            sec_parent = node.find_parent("section")
            parent_sec_id = (
                str(sec_parent.get("id")).strip()
                if isinstance(sec_parent, Tag) and sec_parent.get("id")
                else None
            )
            own_id = str(node.get("id")).strip() if node.get("id") else None
            deep_heading = level >= 4 or name in {"h5", "h6"}
            if self.in_theorem or self.in_callout or theorem_title or deep_heading:
                extra = None
                if (
                    deep_heading and not own_id and parent_sec_id and parent_sec_id not in self._section_ids
                    and not any(block.dom_attrs.get("id") == parent_sec_id for block in self.blocks)
                ):
                    extra = {"id": parent_sec_id}
                self.emit_translatable(
                    node, "heading", dom_tag_override=dom_tag, heading_level=max(4, level), extra_attrs=extra,
                )
                return
            if parent_sec_id and parent_sec_id not in self._section_ids:
                sec_id = parent_sec_id
            elif own_id and own_id not in self._section_ids:
                sec_id = own_id
            else:
                base_prefix = parent_sec_id or "sec"
                idx_num = len(self._section_ids) + 1
                sec_id = f"{base_prefix}_h{level}_{idx_num}"
                while sec_id in self._section_ids:
                    idx_num += 1
                    sec_id = f"{base_prefix}_h{level}_{idx_num}"

            title_plain = render_plain_with_placeholders(_plain_without_annotations(node, "", strip=False))
            self.current_section_id = sec_id
            self.current_section_title = title_plain
            self.current_section_level = level
            extra = {"id": sec_id} if not own_id else None
            bid = self.emit_translatable(
                node,
                "heading",
                dom_tag_override=dom_tag,
                extra_attrs=extra,
            )
            if bid:
                self._section_ids.add(sec_id)
            return

        # 10. Theorem / Proof containers
        if _is_theorem_container(node):
            prev_thm = self.in_theorem
            self.in_theorem = True
            self._walk_container_children(node, prose_kind="theorem")
            self.in_theorem = prev_thm
            return

        # 11. Blockquotes
        if name == "blockquote" or "ltx_quote" in classes:
            has_block_children = any(
                isinstance(c, Tag) and not _is_inline_child_node(c)
                for c in node.children
            )
            if has_block_children:
                prev_bq = self.in_blockquote
                self.in_blockquote = True
                self._walk_container_children(node, prose_kind="blockquote")
                self.in_blockquote = prev_bq
            else:
                self.emit_translatable(node, "blockquote", dom_tag_override="blockquote")
            return

        # 12. List items (innermost-block deduplication)
        if name == "li" or "ltx_item" in classes:
            block_children = [
                c
                for c in node.children
                if isinstance(c, Tag)
                and (
                    c.name.lower() in {"p", "div", "ul", "ol", "table", "figure", "pre", "blockquote"}
                    or bool(_tag_classes(c) & {"ltx_p", "ltx_para", "ltx_itemize", "ltx_enumerate", "ltx_equation", "ltx_equationgroup"})
                )
            ]
            if not block_children:
                self._handle_paragraph_like(node, "list_item")
                return
            # Check for a single simple paragraph child inside `<li>` (common in LaTeXML: `<li class="ltx_item"><div class="ltx_para"><p class="ltx_p">...</p></div></li>`)
            inner_ps = [
                p
                for p in node.find_all(
                    lambda t: isinstance(t, Tag) and (t.name.lower() == "p" or "ltx_p" in _tag_classes(t))
                )
            ]
            has_sublist_or_eq = node.find(
                lambda t: isinstance(t, Tag)
                and (t.name.lower() in {"ul", "ol", "table", "figure", "pre"} or bool(_tag_classes(t) & _NON_TRANSLATABLE_DIRECT_CLASSES))
            ) is not None
            if len(inner_ps) == 1 and not has_sublist_or_eq:
                # Preserve leading item tag (`ltx_tag_item`) if outside `<p>`
                item_tag = node.find(class_="ltx_tag_item")
                if item_tag and item_tag not in inner_ps[0].descendants:
                    tag_text = _plain_without_annotations(item_tag)
                    if tag_text and not _plain_without_annotations(inner_ps[0]).startswith(tag_text):
                        inner_ps[0].insert(0, NavigableString(f"{tag_text} "))
                self._handle_paragraph_like(inner_ps[0], "list_item")
                return

            # Complex list item with multiple paragraphs / sublists / equations: walk children in DOM order
            self._walk_container_children(
                node,
                prose_kind="list_item",
                skip_tag=lambda t: "ltx_tag_item" in _tag_classes(t),
            )
            return

        # 13. Captions appearing standalone outside <figure>
        if name in {"figcaption", "caption"} or "ltx_caption" in classes:
            self._emit_caption_tag(node)
            return

        if (name == "p" or "ltx_p" in classes) and _is_citation_only_paragraph(node):
            return
        if self._current_prose_kind() == "paragraph" and (roster := _extract_person_name_roster(node)) is not None:
            self._emit_person_name_roster(node, roster)
            return

        # 14. Paragraphs (`<p>` or `.ltx_p`)
        if name == "p" or "ltx_p" in classes:
            # Guard against nested `<p>` wrapper duplication
            if node.find(lambda t: isinstance(t, Tag) and (t.name.lower() == "p" or "ltx_p" in _tag_classes(t))):
                self._walk_container_children(node)
                return

            self._handle_paragraph_like(node, self._current_prose_kind())
            return

        # 15. Structural container tags (`section`, `article`, `div`, `ul`, `ol`, `main`, etc.) -> descend in DOM order
        self._walk_container_children(node)


# ---------------------------------------------------------------------------
# Public API: Metadata Extraction & Block/Quality Extraction
# ---------------------------------------------------------------------------


def extract_document_metadata(html_str: str) -> dict[str, Any]:
    """Extract title, authors, abstract, year, and DOI from raw HTML (LaTeXML or meta tags)."""
    soup = BeautifulSoup(html_str or "", "lxml")
    for err in soup.find_all("span", class_=_LTX_ERROR_CLASS_RE):
        if not err.decomposed and _is_bare_undefined_macro(err) and not _is_formula_ltx_error(err):
            err.decompose()
    meta: dict[str, Any] = {
        "title": "",
        "authors": [],
        "abstract_en": "",
        "year": None,
        "doi": None,
    }

    # Title: prefer LaTeXML h1.ltx_title_document > citation_title > og:title > <title>
    h1 = soup.select_one("h1.ltx_title_document") or soup.select_one(".ltx_title_document")
    if h1:
        _remove_title_notes(h1)
        meta["title"] = render_plain_with_placeholders(_plain_without_annotations(h1))
    if not meta["title"]:
        for selector in (
            'meta[name="citation_title"]',
            'meta[name="dc.title"]',
            'meta[property="og:title"]',
        ):
            m = soup.select_one(selector)
            if m and m.get("content"):
                meta["title"] = render_plain_with_placeholders(str(m["content"]))
                if meta["title"]:
                    break
    if not meta["title"] and soup.title:
        meta["title"] = render_plain_with_placeholders(_plain_without_annotations(soup.title))
    if not meta["title"]:
        any_h1 = soup.select_one("article h1, main h1, h1")
        if any_h1:
            _remove_title_notes(any_h1)
            meta["title"] = render_plain_with_placeholders(_plain_without_annotations(any_h1))

    meta["title"] = normalize_paper_title(meta["title"])

    # Authors: remove markup for notes, simulated superscripts and email addresses.
    authors: list[str] = []
    for person in soup.select(".ltx_authors .ltx_personname"):
        clone = BeautifulSoup(str(person), "lxml")
        for note in clone.select('.ltx_note, .ltx_email, .ltx_contact, sup, a[href^="mailto:" i]'):
            if not getattr(note, "decomposed", False):
                note.decompose()
        for span in clone.select("span[style]"):
            if span.decomposed:
                continue
            style = str(span.get("style", ""))
            if re.search(r"(?:^|;)\s*position\s*:\s*relative\b", style, re.I) and re.search(
                r"(?:^|;)\s*bottom\s*:", style, re.I,
            ):
                span.decompose()
        name_txt = _plain_without_annotations(clone).strip(",;*†‡ ")
        if name_txt and len(name_txt) <= 160 and name_txt not in authors:
            authors.append(name_txt)
    if not authors:
        for m in soup.select('meta[name="citation_author"], meta[name="dc.creator"]'):
            val = _clean_ws(str(m.get("content", "")))
            if val and val not in authors:
                authors.append(val)
    meta["authors"] = authors

    # Abstract
    abs_el = soup.select_one(".ltx_abstract")
    if abs_el:
        _remove_abstract_labels(abs_el)
        for paragraph in abs_el.select("p, .ltx_p"):
            if not paragraph.decomposed and not paragraph.select_one("p, .ltx_p") and keyword_list_text(
                _plain_without_annotations(paragraph)
            ):
                paragraph.decompose()
        abstract = _plain_without_annotations(abs_el)
        if not _is_abstract_label(abstract) and not keyword_list_text(abstract):
            meta["abstract_en"] = abstract
    else:
        for selector in ('meta[name="citation_abstract"]', 'meta[name="description"]'):
            m = soup.select_one(selector)
            if m and m.get("content"):
                lines = iter(str(m["content"]).splitlines())
                for line in lines:
                    if line.strip() and not _is_abstract_label(line) and not keyword_list_text(line):
                        meta["abstract_en"] = _clean_ws(" ".join([line, *(tail for tail in lines if not keyword_list_text(tail))]))
                        break
                if meta["abstract_en"]:
                    break

    # Year
    for selector in (
        'meta[name="citation_publication_date"]',
        'meta[name="citation_date"]',
        'meta[name="citation_online_date"]',
    ):
        m = soup.select_one(selector)
        if m and m.get("content"):
            ym = re.search(r"\b(19\d{2}|20\d{2})\b", str(m["content"]))
            if ym:
                meta["year"] = int(ym.group(1))
                break

    # DOI
    for selector in ('meta[name="citation_doi"]', 'meta[name="dc.identifier"]'):
        m = soup.select_one(selector)
        if m and m.get("content"):
            dm = re.search(r"(10\.\d{4,9}/[^\s\"'<>]+)", str(m["content"]))
            if dm:
                meta["doi"] = dm.group(1).rstrip(".,;)")
                break

    return meta


def _abstract_key(text: str) -> str:
    text = re.sub(r"^\s*(?:abstract\b|摘要)\s*[:.：]?\s*", "", text, flags=re.I)
    return "".join(ch for ch in unicodedata.normalize("NFKC", text).casefold() if ch.isalnum())


def early_abstract_blocks(blocks: list[PaperBlock], abstract_en: str) -> list[PaperBlock]:
    """Recognize an unmarked abstract without mistaking later mentions for front matter."""
    if len(abstract_en.strip()) < 80:
        return []
    target = _abstract_key(abstract_en)
    if not target:
        return []
    runs: list[list[tuple[PaperBlock, str]]] = [[]]
    for block in blocks:
        if block.kind == "heading":
            break
        if block.kind in {"paragraph", "blockquote"} and block.translatable:
            if key := _abstract_key(block.en_plain or block.en_text):
                runs[-1].append((block, key))
        elif block.kind != "footnote" and runs[-1]:
            runs.append([])

    best: list[PaperBlock] = []
    best_score = 0.90
    matcher = SequenceMatcher(None, "", target, autojunk=False)
    for run in runs:
        for start in range(len(run)):
            merged = ""
            for end in range(start, len(run)):
                merged += run[end][1]
                if target in merged:
                    return [block for block, _ in run[start:end + 1]]
                if len(merged) * 9 > len(target) * 11:
                    break
                matcher.set_seq1(merged)
                if (
                    matcher.real_quick_ratio() > best_score and matcher.quick_ratio() > best_score
                    and (score := matcher.ratio()) > best_score
                ):
                    best_score = score
                    best = [block for block, _ in run[start:end + 1]]
    return best


def ensure_abstract_block(
    paper_id: str, blocks: list[PaperBlock], abstract_en: str,
) -> list[PaperBlock]:
    abstract = _clean_ws(abstract_en)
    if (
        not blocks or len(abstract) < 80 or any(b.kind == "abstract" for b in blocks)
        or early_abstract_blocks(blocks, abstract)
    ):
        return blocks
    position = next(
        (i for i, block in enumerate(blocks) if block.kind == "heading"),
        next((i for i, block in enumerate(blocks) if block.translatable and block.kind != "title"), len(blocks)),
    )
    next_id = max(
        (int(b.block_id[2:]) for b in blocks if re.fullmatch(r"b_[0-9]+", b.block_id)), default=0,
    ) + 1
    block = PaperBlock(
        paper_id=paper_id, block_id=f"b_{next_id:04d}", order_index=position,
        section_id="abstract", section_title="Abstract", section_level=1, kind="abstract",
        dom_tag="p", en_html=html.escape(abstract), en_text=abstract, en_plain=abstract,
    )
    combined = [*blocks[:position], block, *blocks[position:]]
    return [b.model_copy(update={"order_index": i}) if b.order_index != i else b for i, b in enumerate(combined)]


def order_pre_section_abstract(blocks: list[PaperBlock]) -> list[PaperBlock]:
    """Place the abstract before introductory prose while keeping standalone visuals in place."""
    end = next((i for i, block in enumerate(blocks) if block.kind == "heading"
                and not block.dom_attrs.get("callout_id") and not _is_abstract_label(block.en_plain)), len(blocks))
    preamble = blocks[:end]
    abstracts = [i for i, block in enumerate(preamble) if block.kind == "abstract"
                 and not block.dom_attrs.get("callout_id") and not keyword_list_text(block.en_plain or block.en_text)]
    if not abstracts:
        return blocks
    last = abstracts[-1]
    section = preamble[last].section_id
    while section and last + 1 < end and preamble[last + 1].section_id == section:
        last += 1

    def is_prose(block: PaperBlock) -> bool:
        return (
            block.kind in {"paragraph", "blockquote"} and not block.dom_attrs.get("text_visual_kind")
            and not keyword_list_text(block.en_plain or block.en_text)
        )

    callouts = {block.dom_attrs["callout_id"] for block in preamble[:last]
                if block.dom_attrs.get("callout_id") and is_prose(block)}
    keep, move = [], []
    following_prose = False
    for i, block in enumerate(preamble):
        following_prose = block.dom_attrs.get("callout_id") in callouts or (
            i < last and (is_prose(block) or block.kind == "footnote" and following_prose)
        )
        (move if following_prose else keep).append(block)
        if i == last:
            insert_at = len(keep)
    if not move:
        return blocks
    reordered = [*keep[:insert_at], *move, *keep[insert_at:]]
    for i, (old, block) in enumerate(zip(preamble, reordered, strict=True)):
        if block.order_index != old.order_index:
            reordered[i] = block.model_copy(update={"order_index": old.order_index})
    return [*reordered, *blocks[end:]]


def _toc_title(text: str | None, placeholders: list[PlaceholderItem] | None = None) -> str:
    plain = render_plain_with_placeholders(text or "", placeholders)
    plain = re.sub(r"</?ph\b[^>]*>", "", plain, flags=re.IGNORECASE)
    return _clean_ws(re.sub(_INLINE_MATH_PATTERN, r"\1", plain))


def reconcile_toc_with_blocks(
    blocks: list[PaperBlock], existing_toc: list[TocItem] | None = None, *, max_level: int = 3,
) -> list[TocItem]:
    """Rebuild the TOC from the reader body, retaining matching translated labels."""
    ordered = sorted(blocks, key=lambda block: block.order_index)
    existing = existing_toc or []
    by_block = {item.first_block_id: item for item in existing if item.first_block_id}
    by_section = {item.section_id: item for item in existing}
    toc: list[TocItem] = []
    used: set[str] = set()

    def add(block: PaperBlock, section_id: str, level: int, title_en: str, title_zh: str | None) -> None:
        toc.append(TocItem(
            section_id=section_id, first_block_id=block.block_id, level=level,
            title_en=title_en, title_zh=title_zh,
        ))
        used.add(section_id)

    abstracts = [block for block in ordered if block.kind == "abstract" and not block.dom_attrs.get("callout_id")]
    if abstracts:
        first = abstracts[0]
        abstract_ids = {block.block_id for block in abstracts}
        old = next((
            item for item in existing
            if item.first_block_id in abstract_ids or item.section_id in {"abstract", "abstract1"}
            or _is_abstract_label(_toc_title(item.title_en))
        ), None)
        add(
            first, first.section_id or (old.section_id if old else None) or "abstract", 1,
            "Abstract", _toc_title(old.title_zh if old else None) or "摘要",
        )

    reserved = {block.section_id for block in blocks if block.section_id}
    for block in ordered:
        level = block.section_level or 1
        if not _is_toc_heading(block) or not 1 <= level <= max_level:
            continue
        title_en = _toc_title(block.en_plain, block.placeholders) or _toc_title(block.en_text, block.placeholders)
        if abstracts and _is_abstract_label(title_en):
            continue

        section_id = block.section_id
        if not section_id or section_id in used:
            base = f"section-{block.block_id}"
            section_id = base
            suffix = 2
            while section_id in used or section_id in reserved:
                section_id = f"{base}-{suffix}"
                suffix += 1

        matches = [by_block.get(block.block_id), by_section.get(section_id)]
        fallback_en = next((title for item in matches if item and (title := _toc_title(item.title_en))), "")
        fallback_zh = next((title for item in matches if item and (title := _toc_title(item.title_zh))), None)
        add(
            block, section_id, level,
            title_en or fallback_en or _toc_title(block.section_title, block.placeholders) or "Section",
            _toc_title(block.active_zh_text(), block.placeholders) or fallback_zh,
        )
    return update_toc_progress(ordered, _normalize_appendix_toc_hierarchy(toc))


def update_toc_progress(blocks: list[PaperBlock], toc: list[TocItem]) -> list[TocItem]:
    """Count translatable blocks between consecutive TOC anchors in reading order."""
    ordered = sorted(blocks, key=lambda block: block.order_index)
    positions = {block.block_id: i for i, block in enumerate(ordered)}
    anchors = []
    for item in toc:
        position = positions.get(item.first_block_id)
        if position is None or ordered[position].dom_attrs.get("callout_id"):
            continue
        anchors.append((position, item))
    anchors.sort(key=lambda pair: pair[0])
    ends = [pos for pos, _ in anchors[1:]] + [len(ordered)]
    items = []
    for (start, item), end in zip(anchors, ends):
        block = ordered[start]
        is_abstract = block.kind == "abstract"
        translated = None if is_abstract else _toc_title(block.active_zh_text(), block.placeholders)
        members = [
            b for b in ordered[start:end]
            if b.translatable and (b.kind == "abstract") == is_abstract
            and not (is_abstract and b.dom_attrs.get("callout_id"))
        ]
        items.append(item.model_copy(update={
            "total_count": len(members),
            "translated_count": sum(bool((b.active_zh_text() or "").strip()) for b in members),
            "title_zh": translated or item.title_zh,
        }))
    return items


_SECTION_NUMBER_RE = re.compile(
    r"^((?:\d+|[A-Z])(?:\.\d+)*)(?:[):]\s*|\.(?!\d)\s*|\s+|$)"
)
_APPENDIX_PREFIX_RE = re.compile(r"^(?:appendix\b|appendices\b|附录)\s*[.:]?\s*", re.IGNORECASE)
_APPENDIX_BANNERS = {"appendix", "appendices", "附录"}
_STANDARD_TOC_TITLES = _ABSTRACT_LABELS | _APPENDIX_BANNERS | {
    "references", "bibliography", "acknowledgments", "acknowledgements", "contributors",
    "author list", "author contributions", "ethics statement", "broader impact", "impact statement",
    "resource availability", "limitations", "conclusion", "conclusions",
}


def _outline_title_parts(title: str) -> tuple[str, str]:
    title = unicodedata.normalize("NFKC", _clean_ws(title))
    appendix = _APPENDIX_PREFIX_RE.match(title)
    content = (title[appendix.end():] if appendix else title) or title
    prefix = _SECTION_NUMBER_RE.match(content)
    number = prefix[1] if prefix else ""
    words = content[prefix.end():] if prefix else content
    key = " ".join(re.findall(r"[^\W_]+", words.casefold()))
    if appendix and number and not key:
        key = f"appendix {number.casefold()}"
    return key, number


def _outline_title_key(title: str) -> str:
    return _outline_title_parts(title)[0]


def _is_toc_heading(block: PaperBlock) -> bool:
    classes = block.dom_attrs.get("class", "").split()
    return (
        block.kind == "heading" and not block.dom_attrs.get("callout_id")
        and block.dom_tag.lower() not in {"h5", "h6"}
        and "ltx_title_paragraph" not in classes
        and not _is_theorem_title(classes)
    )


def _normalize_appendix_toc_hierarchy(toc: list[TocItem]) -> list[TocItem]:
    """Nest lettered appendices under a preceding standalone appendix banner."""
    banner_level = base_level = None
    appendix_root = ""
    root_level = shift = 0
    result = []
    for item in toc:
        key, number = _outline_title_parts(item.title_en)
        level = item.level
        if key in _APPENDIX_BANNERS and not number:
            banner_level, base_level = level, None
            appendix_root, shift = "", 0
        elif number and number[0].isalpha():
            letter, *sublevels = number.split(".")
            if banner_level is not None and base_level is None:
                base_level = max(1, level - len(sublevels))
                shift = int(base_level <= banner_level)
            level += shift
            if banner_level is not None:
                level = max(level, banner_level + 1 + len(sublevels))
            if not sublevels:
                appendix_root, root_level = letter, level
            elif letter == appendix_root:
                level = root_level + len(sublevels)
        elif base_level is not None and level > base_level and not number:
            level += shift
        else:
            banner_level = base_level = None
            appendix_root, shift = "", 0
        level = max(1, min(level, 4))
        result.append(item.model_copy(update={"level": level}) if level != item.level else item)
    return result


def _printed_toc_entries(root: Tag) -> list[str]:
    printed = []
    for nav in root.select(_PRINTED_TOC_SELECTOR):
        if nav.decomposed:
            continue
        entries = nav.select("a, .ltx_tocentry") or nav.select("li")
        printed.extend(_plain_without_annotations(entry) for entry in entries)
        nav.decompose()
    return list(dict.fromkeys(filter(None, printed)))


def read_pdf_outline(pdf_path: Path | None) -> list[tuple[int, str, int]]:
    if pdf_path is None:
        return []
    try:
        with open_pdf(pdf_path) as doc, PYMUPDF_LOCK:
            return [(level, title, page) for level, title, page in doc.get_toc(simple=True)]
    except (OSError, RuntimeError, ValueError):
        return []


def _outline_titles_match(left: tuple[str, str], right: tuple[str, str]) -> bool:
    key, number = left
    other_key, other_number = right
    return bool(
        key and (key == other_key or key in _APPENDIX_BANNERS and other_key in _APPENDIX_BANNERS)
        and (not number or not other_number or number == other_number)
    )


def _align_outline_titles(
    body: list[tuple[str, str]], outline: list[tuple[str, str]], structural: set[int],
) -> list[tuple[int, int]]:
    """Align in reading order, prioritizing structural anchors and exact section numbers."""
    scores = [[(0, 0, 0)] * (len(outline) + 1) for _ in range(len(body) + 1)]
    steps = [[0] * len(outline) for _ in body]
    for i in reversed(range(len(body))):
        for j in reversed(range(len(outline))):
            skip_body, skip_outline = scores[i + 1][j], scores[i][j + 1]
            best, step = (skip_body, 1) if skip_body > skip_outline else (skip_outline, 2)
            if _outline_titles_match(body[i], outline[j]):
                strong, numbered, matched = scores[i + 1][j + 1]
                match = (strong + (i in structural), numbered + bool(body[i][1] == outline[j][1] != ""), matched + 1)
                if match >= best:
                    best, step = match, 0
            scores[i][j], steps[i][j] = best, step

    pairs = []
    i = j = 0
    while i < len(body) and j < len(outline):
        step = steps[i][j]
        if step == 0:
            pairs.append((i, j))
        if step != 2:
            i += 1
        if step != 1:
            j += 1
    return pairs


def _is_clean_outline_label(text: str) -> bool:
    normalized = unicodedata.normalize("NFKC", text)
    label = _APPENDIX_PREFIX_RE.sub("", normalized) or normalized
    label = _SECTION_NUMBER_RE.sub("", label)
    return bool(
        (label or _outline_title_key(normalized)) and len(text) <= 140 and not re.search(r"[.!?]\s|[。！？]|[!?]$", label)
    )


def _recover_outline_gap(
    blocks: list[PaperBlock], entries: list[tuple[int, str]], heading_titles: set[tuple[str, str]],
) -> list[tuple[PaperBlock, str, int]]:
    candidates: dict[str, list[tuple[PaperBlock, str]]] = {}
    for block in blocks:
        if (
            block.kind not in {"paragraph", "list_item"} or block.dom_attrs.get("callout_id")
            or block.dom_tag.lower() in {"h5", "h6"}
            or "ltx_title_paragraph" in block.dom_attrs.get("class", "").split()
        ):
            continue
        title = _toc_title(block.en_plain or block.en_text, block.placeholders)
        if _is_clean_outline_label(title):
            candidates.setdefault(_outline_title_key(title), []).append((block, title))

    titles = [_outline_title_parts(title) for _, title in entries]
    matches = []
    for (level, outline_title), parts in zip(entries, titles, strict=True):
        key, number = parts
        if (
            level > 3 or not key or titles.count(parts) != 1
            or any(_outline_titles_match(heading, parts) for heading in heading_titles)
        ):
            continue
        matching = [
            (block, title) for block, title in candidates.get(key, [])
            if _outline_titles_match(_outline_title_parts(title), parts)
            and (not title.endswith(".") or number and title == _clean_ws(outline_title))
        ]
        if len(matching) == 1:
            block, title = matching[0]
            matches.append((block, title, level))

    # Discard ambiguous anchors and pairs that cross within the gap.
    positions = [block.order_index for block, _, _ in matches]
    return [
        match for i, match in enumerate(matches)
        if max(positions[:i], default=-1) < positions[i] < min(positions[i + 1 :], default=float("inf"))
    ]


def reconcile_toc_with_pdf_outline(
    blocks: list[PaperBlock], toc: list[TocItem], *, pdf_path: Path | None,
    printed_toc_titles: Sequence[str] = (),
) -> list[TocItem]:
    """Validate section anchors and hierarchy using the native PDF outline."""
    outline = [
        (max(1, min(level, 4)), title)
        for level, title, _ in read_pdf_outline(pdf_path) if _outline_title_key(title)
    ]
    body_toc = reconcile_toc_with_blocks(blocks, toc, max_level=3)
    if not outline:
        return body_toc

    ordered = sorted(blocks, key=lambda block: block.order_index)
    positions = {block.block_id: i for i, block in enumerate(ordered)}
    anchors = [ordered[positions[item.first_block_id]] for item in body_toc]
    printed_keys = {_outline_title_key(title) for title in printed_toc_titles}
    body_titles = [_outline_title_parts(item.title_en) for item in body_toc]
    structural = {
        i for i, ((key, number), anchor) in enumerate(zip(body_titles, anchors, strict=True))
        if number or key in _STANDARD_TOC_TITLES or key in printed_keys or anchor.dom_attrs.get("printed_toc_entry")
        or _SECTION_TITLE_LEVELS.keys() & set(anchor.dom_attrs.get("class", "").split())
    }
    clean_titles = [
        parts if i in structural or _is_clean_outline_label(item.title_en) and not item.title_en.endswith(".")
        else ("", "")
        for i, (item, parts) in enumerate(zip(body_toc, body_titles, strict=True))
    ]
    aligned = _align_outline_titles(clean_titles, [_outline_title_parts(title) for _, title in outline], structural)
    matched = dict(aligned)
    results = [
        item.model_copy(update={"level": outline[matched[i]][0] if i in matched else anchors[i].section_level or 1})
        for i, item in enumerate(body_toc) if i in structural or i in matched or len(outline) < 3
    ]

    heading_titles = set(body_titles)
    heading_titles.update(
        _outline_title_parts(_toc_title(block.en_plain or block.en_text, block.placeholders))
        for block in ordered if block.kind == "heading" and not block.dom_attrs.get("callout_id")
    )
    old_by_anchor = {item.first_block_id: item for item in toc}
    section_ids = {item.section_id for item in results}
    boundaries = [(positions[anchors[i].block_id], j) for i, j in aligned]
    for (left, before), (right, after) in zip(boundaries, [*boundaries[1:], (len(ordered), len(outline))]):
        if after <= before + 1:
            continue
        between = ordered[left + 1 : right]
        for block, title, level in _recover_outline_gap(between, outline[before + 1 : after], heading_titles):
            old = old_by_anchor.get(block.block_id)
            base = f"section-{block.block_id}"
            section_id = (old.section_id if old else block.dom_attrs.get("id")) or base
            suffix = 2
            while section_id in section_ids:
                section_id = f"{base}-{suffix}"
                suffix += 1
            section_ids.add(section_id)
            results.append(TocItem(
                section_id=section_id, first_block_id=block.block_id, level=level, title_en=title,
                title_zh=old.title_zh if old else None,
            ))

    results.sort(key=lambda item: positions[item.first_block_id])
    return update_toc_progress(ordered, _normalize_appendix_toc_hierarchy(results))


def _preceded_by_substantive_content(root: Tag, candidate: Tag) -> bool:
    """Return True if real headings, abstract, floats, or multi-word prose precede a fallback `<h1>`."""
    for node in root.descendants:
        if node is candidate:
            return False
        if not isinstance(node, Tag):
            continue
        name = node.name.lower()
        classes = _tag_classes(node)
        if classes & _CHROME_CLASSES or name == "nav":
            continue
        if name in {"h2", "h3", "h4", "h5", "h6", "section", "figure", "table"} or "ltx_abstract" in classes:
            if not any(parent is node for parent in candidate.parents):
                return True
        elif name == "p" or "ltx_p" in classes:
            if any(parent is node for parent in candidate.parents):
                continue
            text = _plain_without_annotations(node)
            if len(text) >= 40 or len(text.split()) >= 6:
                return True
    return False


def extract_blocks_and_quality(
    paper_id: str,
    html_str: str,
    *,
    source_kind: SourceKind,
    source_url: str | None = None,
    abstract_en: str = "",
    printed_toc_titles: list[str] | None = None,
) -> tuple[list[PaperBlock], list[TocItem], QualityReport]:
    """Sanitize HTML, enforce severity-based quality gate, and extract ordered PaperBlocks & TOC."""
    svg_converted_html = _convert_svg_foreign_objects(html_str or "")
    clean_html = sanitize_html(svg_converted_html)
    soup = _parse_reader_html(clean_html)

    root = (
        soup.select_one("article.ltx_document")
        or soup.select_one(".ltx_document")
        or soup.select_one(".ltx_page_main")
        or soup.find("article")
        or soup.find("main")
        or soup.body
        or soup
    )
    entries = _printed_toc_entries(root)
    if printed_toc_titles is not None:
        printed_toc_titles.extend(entries)

    math_count, empty_math_count, formula_error_count, decorative_error_count, issues = (
        _inspect_and_clean_errors(root)
    )
    _merge_latexml_paragraph_fragments(root)
    for listing_data in root.select(".ltx_listing_data"):
        listing_data.decompose()
    _normalize_inline_code(soup, root)
    _clean_inline_layout(root)

    document_title = (
        root.select_one("h1.ltx_title_document")
        or root.select_one(".ltx_title_document")
        or next((
            h for h in root.find_all("h1")
            if not (_tag_classes(h) & (_CHROME_CLASSES | _SECTION_TITLE_LEVELS.keys()))
            and not _is_inside_any_class(h, _CHROME_CLASSES | _NON_EMBLEM_CLASSES | _CALLOUT_CLASSES | {"ltx_abstract"})
            and not (_is_theorem_title(_tag_classes(h)) or h.find_parent(_is_theorem_container))
            and h.find_parent(["nav", "section", "footer", "aside", "figure", "blockquote", "table"]) is None
            and _plain_without_annotations(h)
            and not _preceded_by_substantive_content(root, h)
        ), None)
    )
    builder = _DomBlockBuilder(paper_id=paper_id, soup=soup, document_title=document_title)
    builder.walk(root)

    translatable_blocks = [b for b in builder.blocks if b.translatable]
    total_chars = sum(len(b.en_plain) for b in translatable_blocks)

    if not translatable_blocks:
        issues.append(
            QualityIssue(
                code="empty_content",
                severity="fail",
                message="No translatable prose blocks extracted from HTML; routing to BabelDOC PDF",
                count=1,
            )
        )
    elif source_kind in {"arxiv_html", "ar5iv_html"} and len(translatable_blocks) < 2 and total_chars < 150:
        issues.append(
            QualityIssue(
                code="severe_structural_corruption",
                severity="fail",
                message=(
                    f"Extracted only {len(translatable_blocks)} block(s) ({total_chars} chars) "
                    "from LaTeXML HTML; routing to BabelDOC PDF"
                ),
                count=1,
            )
        )

    has_fail = any(issue.severity == "fail" for issue in issues)
    if has_fail:
        passed = False
        decision: QualityDecision = "fallback_babeldoc"
    elif decorative_error_count > 0:
        passed = True
        decision = "html_cleaned"
    else:
        passed = True
        decision = "html_ok"

    report = QualityReport(
        passed=passed,
        decision=decision,
        source_kind=source_kind,
        source_url=source_url,
        has_tex_source=False,
        math_count=math_count,
        empty_math_count=empty_math_count,
        formula_error_count=formula_error_count,
        decorative_error_count=decorative_error_count,
        table_count=builder.table_count,
        figure_count=builder.figure_count,
        assets_saved=0,
        assets_failed=0,
        issues=issues,
    )

    blocks = builder.blocks
    if report.passed:
        blocks = order_pre_section_abstract(ensure_abstract_block(paper_id, blocks, abstract_en))
    printed_keys = {_outline_title_key(title) for title in entries}
    for block in blocks:
        if block.kind == "heading" and _outline_title_key(block.en_plain) in printed_keys:
            block.dom_attrs["printed_toc_entry"] = "true"
    from .citations import normalize_citations

    blocks = normalize_citations(blocks, source_kind=source_kind)
    return blocks, reconcile_toc_with_blocks(blocks), report
