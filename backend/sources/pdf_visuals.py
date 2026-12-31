"""Multi-source PDF-anchored visual alignment and precision cropping for PaperFlow.

Priority hierarchy for every eligible HTML figure/table block:
1. Standalone exact `.tex` figure asset (figures only; single non-TikZ, non-composite
   `\\includegraphics` pointing to an existing `.pdf` or high-res raster >= 300px).
2. Ground-truth precision crop from `origin.pdf`:
   - Step 2a: Exact PDF caption matching (number + body token overlap, rejecting prose citations).
   - Step 2b: Hybrid DocLayout-YOLO ONNX layout detection + PyMuPDF vector/image/text ink snapping,
     clamped strictly against captions, neighboring figures/tables, and body prose barriers,
     with a deterministic pure-PyMuPDF geometry fallback when ONNX is unavailable.
   - Step 2c: High-DPI (3x) render, NumPy whitespace auto-trim + uniform 16px white padding,
     optical display width calculation, and anchor-preserving HTML replacement.
"""

from __future__ import annotations

import ast
import hashlib
import html
import io
import logging
import os
import re
import struct
import threading
import unicodedata
import uuid
from bisect import bisect_right
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal, TypedDict

import numpy as np
import pymupdf
from bs4 import BeautifulSoup
from PIL import Image

from backend.config import get_paper_assets_dir
from backend.schemas import PaperBlock

from .dom_extractor import _normalize_caption_tags, _normalize_subcaption_label
from .internal_refs import fragment_id, parse_fragment
from .pymupdf_lock import PYMUPDF_LOCK, open_pdf
from .tex_engine import TexStandaloneFigureAsset, extract_standalone_tex_figures

logger = logging.getLogger(__name__)
_TEXT_DICT_FLAGS: int = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
MAX_RASTER_PIXELS: int = 40_000_000
BROKEN_TABLE_AUDITED = "broken_table_audited"
VISUAL_AUDITED = "visual_audited"
PDF_VISUAL_UNRESOLVED = "pdf_visual_unresolved"
PDF_VISUAL_PAGE_HINT = "pdf_visual_page_hint"
TRUNCATED_CROP = "truncated_crop"

# ---------------------------------------------------------------------------
# Constants & Regexes
# ---------------------------------------------------------------------------

DEFAULT_DOCLAYOUT_MODEL_PATH: Path = (
    Path.home() / ".cache" / "babeldoc" / "models" / "doclayout_yolo_docstructbench_imgsz1024.onnx"
)
DOCLAYOUT_DEFAULT_NAMES: dict[int, str] = {
    0: "title",
    1: "plain text",
    2: "abandon",
    3: "figure",
    4: "figure_caption",
    5: "table",
    6: "table_caption",
    7: "table_footnote",
    8: "isolate_formula",
    9: "formula_caption",
}

RENDER_SCALE_DPI: float = 3.0
MAX_RENDER_DIM_PX: int = 2400
TRIM_WHITE_THRESHOLD: int = 248
TRIM_PAD_PX: int = 16
MIN_CROP_SIDE_PX: int = 60
MIN_THIN_VISUAL_SIDE_PX: int = 18
MAX_CROP_ASPECT_RATIO: float = 20.0
MAX_THIN_VISUAL_ASPECT_RATIO: float = 60.0
MIN_INK_RATIO: float = 0.0005
MIN_TABLE_TEXT_TOKENS = 12
MIN_TABLE_TEXT_COVERAGE = 0.80
_TABLE_TEXT_FLAGS = (
    (pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_PRESERVE_LIGATURES) | pymupdf.TEXT_DEHYPHENATE
)

OPTICAL_PT_TO_PX: float = 1.65
OPTICAL_MIN_PX: int = 240
OPTICAL_MAX_PX: int = 920

_SKIP_BLOCK_CLASSES: frozenset[str] = frozenset(
    {
        "ltx_eqn_table",
        "ltx_equation",
        "ltx_equationgroup",
        "ltx_float_algorithm",
        "ltx_listing",
        "ltx_lstlisting",
        "ltx_bibliography",
        "ltx_authors",
        "ltx_author_notes",
    }
)

# English caption heads: case-insensitive only on prefix so Roman numerals [IVXLCDM]+ stay strictly uppercase
# Supports: Figure 4, Fig. 2a, Fig. A.1, Figure S2, Table IV, Table B-1, etc.
_EN_CAPTION_HEAD_RE = re.compile(
    r"((?i:Figure|Fig\.?|Table|Tab\.?))\s*"
    r"((?:[A-Za-z]{1,2}[.\-]?)?\d+(?:[.\-]\d+)*[a-z]?|(?<=[\s.])[IVXLCDM]+)"
    r"(?:[^\S\r\n]*([:：.．|–—\-]|\r?\n)|\s+(?=\S)|$)"
)
# Chinese caption heads: supports 图 1, 图1：, 附图 2, 图 A.1, 图1-2, 图一, 表 1, 表2：, 附表 S1, 表三, etc.
_ZH_CAPTION_HEAD_RE = re.compile(
    r"(附图|图|附表|表)\s*"
    r"((?:[A-Za-z]{1,2}[.\-]?)?\d+(?:[.\-]\d+)*[a-z]?|[IVXLCDM]+|[一二三四五六七八九十百]+)"
    r"(?:[^\S\r\n]*([:：.．|–—\-、]|\r?\n)|\s+(?=\S)|(?=[\u3400-\u9fff（(])|$)"
)
_CJK_RUN_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]+")
_UNICODE_WORD_RE = re.compile(
    r"[^\W_\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]+",
    re.UNICODE,
)

# Prose citation verbs immediately following "Figure N " without colon/period
_PROSE_CITATION_VERBS: frozenset[str] = frozenset(
    {
        "shows",
        "show",
        "illustrates",
        "illustrate",
        "presents",
        "present",
        "depicts",
        "depict",
        "compares",
        "compare",
        "plots",
        "plot",
        "lists",
        "list",
        "summarizes",
        "summarize",
        "gives",
        "give",
        "reports",
        "report",
        "contains",
        "contain",
        "demonstrates",
        "demonstrate",
        "displays",
        "display",
        "provides",
        "provide",
        "describes",
        "describe",
        "details",
        "detail",
        "breaks",
        "break",
        "uses",
        "use",
        "highlights",
        "highlight",
        "reveals",
        "reveal",
        "evaluates",
        "evaluate",
        "measures",
        "measure",
        "tracks",
        "track",
        "visualizes",
        "visualize",
        "confirms",
        "confirm",
        "is",
        "are",
        "was",
        "were",
        "can",
        "will",
        "may",
        "also",
        "further",
        "then",
        "above",
        "below",
        "and",
        "or",
        "to",
        "in",
        "of",
        "for",
        "with",
    }
)
_ZH_PROSE_CITATION_PREFIXES: tuple[str, ...] = (
    "展示了",
    "展示",
    "显示了",
    "显示",
    "给出了",
    "给出",
    "列出了",
    "列出",
    "对比了",
    "对比",
    "比较了",
    "比较",
    "汇报了",
    "报告了",
    "总结了",
    "说明了",
    "描述了",
    "呈现了",
    "体现了",
    "绘制了",
    "可视化了",
    "表明",
    "证实",
    "所示",
    "可以",
    "可见",
    "中",
    "的",
    "是",
    "为",
    "和",
    "与",
    "及",
)

_SUBLABEL_RE = re.compile(r"^\([a-z0-9]{1,3}\)\s*", re.IGNORECASE)
_PDF_CAPTION_PREFIX_RE = re.compile(r"\b(?:Figure|Fig\.?|Table|Tab\.?)\s+|(?:附图|图|附表|表)\s*", re.I)
_TABLE_FOOTNOTE_START_RE = re.compile(
    r"^(?:[*∗†‡§¶]|\d+\s+[A-Z]|Notes?\s*[:.]|Source\s*[:.]|注\s*[:：]|说明\s*[:：])",
    re.IGNORECASE,
)
_SECTION_HEADING_RE = re.compile(
    r"^(?:(?:\d+(?:\.\d+)*|[A-Z](?:\.\d+)+)\.?\s+[A-Z\u4e00-\u9fff]|Appendix\s+[A-Z0-9]|References$|Acknowledgments?$|附录\s*[A-Z0-9一二三四五六七八九十]*|参考文献$|致谢$)"
)
_CAPTION_CHILD_ID_RE = re.compile(r"((?:.+\.)?[FT]\d+)\.\d+")
_ATTR_CAPTION_PREVIEW_RE = re.compile(
    r"""\bdata-caption-preview\s*=\s*["']([^"']+)["']""", re.IGNORECASE
)
_ASSET_URL_FILE_RE = re.compile(r"/api/papers/[^/\"'\s]+/assets/([^\"'?\s<>)]+)")


# ---------------------------------------------------------------------------
# Public Report & Internal Data Models
# ---------------------------------------------------------------------------


class UnresolvedVisual(TypedDict):
    block_id: str
    kind: Literal["figure", "table"]
    label: str
    source: str
    page: int | None


@dataclass(slots=True)
class VisualAlignmentReport:
    """Summary of visual upgrades performed by `align_blocks_with_pdf_visuals`."""

    total_visuals: int = 0
    upgraded_count: int = 0
    tex_asset_count: int = 0
    pdf_crop_count: int = 0
    skipped_count: int = 0
    failed_count: int = 0
    details: list[dict[str, Any]] = field(default_factory=list)
    unresolved_targets: list[UnresolvedVisual] = field(default_factory=list)


@dataclass(slots=True)
class _VisualTarget:
    block_index: int
    block: PaperBlock
    kind: Literal["figure", "table"]
    number: str
    visual_label: str
    caption_text: str
    caption_body: str
    orig_id: str | None
    is_unnumbered: bool = False


@dataclass(slots=True)
class _PdfTextBlock:
    block_idx: int
    rect: pymupdf.Rect
    text: str
    line_count: int
    avg_font_size: float
    is_bold: bool
    lines: tuple[str, ...] = ()
    line_rects: tuple[pymupdf.Rect, ...] = ()


@dataclass(slots=True)
class _MatchedPdfCaption:
    page_no: int  # 1-indexed
    rect: pymupdf.Rect
    text: str
    block_indices: tuple[int, ...]
    score: float
    kind: Literal["figure", "table"]


@dataclass(slots=True)
class _YoloBox:
    label: str
    conf: float
    rect: pymupdf.Rect


@dataclass(slots=True)
class _VisualSeed:
    rect: pymupdf.Rect
    direction: Literal["above", "below"]
    enclosed: bool = False


# ---------------------------------------------------------------------------
# Cached DocLayout-YOLO ONNX Inference Engine
# ---------------------------------------------------------------------------

_YOLO_LOCK = threading.Lock()
_YOLO_CONCURRENCY = 2
_YOLO_CONCURRENCY_SEM = threading.Semaphore(_YOLO_CONCURRENCY)
_YOLO_CACHE: dict[str, tuple[Any, dict[int, str], str, int]] = {}


def _resolve_doclayout_model_path() -> Path | None:
    env_override = os.environ.get("PAPERFLOW_DOCLAYOUT_MODEL", "").strip()
    if env_override:
        p = Path(env_override).expanduser()
        return p if p.is_file() else None
    return DEFAULT_DOCLAYOUT_MODEL_PATH if DEFAULT_DOCLAYOUT_MODEL_PATH.is_file() else None


def _get_yolo_session(model_path: Path) -> tuple[Any, dict[int, str], str, int] | None:
    key = str(model_path.resolve())
    with _YOLO_LOCK:
        cached = _YOLO_CACHE.get(key)
        if cached is not None:
            return cached
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = min(4, max(1, (os.cpu_count() or 2) // 2))
            opts.inter_op_num_threads = 1
            sess = ort.InferenceSession(
                key,
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            input_name = sess.get_inputs()[0].name
            meta = sess.get_modelmeta().custom_metadata_map or {}
            names = dict(DOCLAYOUT_DEFAULT_NAMES)
            raw_names = meta.get("names")
            if raw_names:
                try:
                    parsed = ast.literal_eval(raw_names)
                    if isinstance(parsed, dict):
                        names = {int(k): str(v) for k, v in parsed.items()}
                except Exception:
                    pass
            imgsz = 1024
            raw_imgsz = meta.get("imgsz")
            if raw_imgsz:
                try:
                    parsed_sz = ast.literal_eval(raw_imgsz)
                    if isinstance(parsed_sz, (list, tuple)) and parsed_sz:
                        imgsz = int(parsed_sz[0])
                    elif isinstance(parsed_sz, int):
                        imgsz = parsed_sz
                except Exception:
                    pass
            entry = (sess, names, input_name, imgsz)
            _YOLO_CACHE[key] = entry
            return entry
        except Exception as exc:
            logger.warning("DocLayout-YOLO ONNX unavailable (%s); using PyMuPDF fallback", exc)
            return None


def _rect_area(r: pymupdf.Rect) -> float:
    return max(0.0, r.width) * max(0.0, r.height)


def _rect_iou(a: pymupdf.Rect, b: pymupdf.Rect) -> float:
    inter = a & b
    if inter.is_empty:
        return 0.0
    inter_area = _rect_area(inter)
    union_area = _rect_area(a) + _rect_area(b) - inter_area
    return inter_area / union_area if union_area > 0 else 0.0


def _rect_containment(inner: pymupdf.Rect, outer: pymupdf.Rect) -> float:
    inner_area = _rect_area(inner)
    if inner_area <= 0:
        return 0.0
    inter = inner & outer
    if inter.is_empty:
        return 0.0
    return _rect_area(inter) / inner_area


def _copy_pixmap_rgb(pix: pymupdf.Pixmap) -> np.ndarray:
    """Copy pixels while the caller holds PYMUPDF_LOCK; the returned array owns its data."""
    return np.frombuffer(pix.samples_mv, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()


def _run_yolo_on_page(
    page: pymupdf.Page, model_path: Path, *, abort: threading.Event | None = None,
) -> list[_YoloBox]:
    loaded = _get_yolo_session(model_path)
    if loaded is None:
        return []
    sess, names_map, input_name, imgsz = loaded

    with PYMUPDF_LOCK:
        if abort is not None and abort.is_set():
            return []
        bounds = page.rect
        w_pt, h_pt = bounds.width, bounds.height
        if w_pt <= 0 or h_pt <= 0:
            return []

        scale = imgsz / max(w_pt, h_pt)
        pix = page.get_pixmap(
            matrix=pymupdf.Matrix(scale, scale),
            colorspace=pymupdf.csRGB,
            alpha=False,
        )
        try:
            arr = _copy_pixmap_rgb(pix)
        finally:
            del pix

    # Letterbox into (imgsz, imgsz, 3) padded with standard YOLO value 114
    height, width, _ = arr.shape
    pad_h = max(0, (imgsz - height) // 2)
    pad_w = max(0, (imgsz - width) // 2)
    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    h_copy = min(height, imgsz - pad_h)
    w_copy = min(width, imgsz - pad_w)
    canvas[pad_h : pad_h + h_copy, pad_w : pad_w + w_copy] = arr[:h_copy, :w_copy]

    inp = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    with _YOLO_CONCURRENCY_SEM:
        if abort is not None and abort.is_set():
            return []
        raw_out = sess.run(None, {input_name: inp})[0]
    if raw_out.ndim == 3:
        raw_out = raw_out[0]

    dets: list[_YoloBox] = []
    for row in raw_out:
        if len(row) < 6:
            continue
        x1, y1, x2, y2, conf, cls_id = (
            float(row[0]),
            float(row[1]),
            float(row[2]),
            float(row[3]),
            float(row[4]),
            int(round(float(row[5]))),
        )
        if conf < 0.20:
            continue
        px1 = max(0.0, min(w_pt, (x1 - pad_w) / scale))
        py1 = max(0.0, min(h_pt, (y1 - pad_h) / scale))
        px2 = max(0.0, min(w_pt, (x2 - pad_w) / scale))
        py2 = max(0.0, min(h_pt, (y2 - pad_h) / scale))
        rect = pymupdf.Rect(px1 + bounds.x0, py1 + bounds.y0, px2 + bounds.x0, py2 + bounds.y0)
        if rect.width < 4.0 or rect.height < 4.0:
            continue
        label = names_map.get(cls_id, str(cls_id))
        dets.append(_YoloBox(label=label, conf=conf, rect=rect))

    # Suppress duplicate/nested same-class boxes (e.g., partial box inside a wider detection)
    dets.sort(key=lambda d: d.conf, reverse=True)
    cleaned: list[_YoloBox] = []
    for cand in dets:
        drop = False
        for kept in cleaned:
            if kept.label != cand.label:
                continue
            if _rect_iou(cand.rect, kept.rect) >= 0.72:
                drop = True
                break
            if _rect_containment(cand.rect, kept.rect) >= 0.90:
                drop = True
                break
        if not drop:
            cleaned.append(cand)
    return cleaned


# ---------------------------------------------------------------------------
# Block Classification & Caption Parsing
# ---------------------------------------------------------------------------


def _tokenize_text(text: str) -> list[str]:
    """Unicode-aware tokenizer supporting Latin, Greek, Cyrillic, Arabic, and CJK (bigrams)."""
    lowered = (text or "").lower()
    tokens: list[str] = []
    for tok in _UNICODE_WORD_RE.findall(lowered):
        if len(tok) >= 2 or tok.isdigit():
            tokens.append(tok)
    for run in _CJK_RUN_RE.findall(lowered):
        if len(run) == 1:
            tokens.append(run)
        else:
            for i in range(len(run) - 1):
                tokens.append(run[i : i + 2])
    return tokens


def _table_text_tokens(text: str) -> list[str]:
    return _tokenize_text(unicodedata.normalize("NFKC", text).replace("\u00ad", ""))


def _table_body_tokens(block: PaperBlock, caption: str) -> Counter[str]:
    body = block.en_plain
    if "<table" in block.en_html.lower():
        fragment = BeautifulSoup(block.en_html, "lxml")
        for tag in fragment.select("caption, figcaption, cite, annotation, annotation-xml"):
            tag.decompose()
        body = fragment.get_text(" ", strip=True) or body
    else:
        for placeholder in block.placeholders:
            if placeholder.kind == "cite" and placeholder.summary:
                body = body.replace(placeholder.summary, " ", 1)
        # Older visual blocks flattened the displayed math and its TeX annotation into en_plain.
        if block.dom_attrs.get("visual_source") == "pdf_crop":
            body = re.sub(r"\\[A-Za-z]+", " ", body)
    tokens = _table_text_tokens(body)
    caption_tokens = _table_text_tokens(caption)
    count = len(caption_tokens)
    if count and tokens[:count] == caption_tokens:
        tokens = tokens[count:]
    elif count and tokens[-count:] == caption_tokens:
        tokens = tokens[:-count]
    return Counter(tokens)


def _pdf_table_tokens(page: pymupdf.Page, rect: pymupdf.Rect) -> Counter[str]:
    with PYMUPDF_LOCK:
        return Counter(_table_text_tokens(page.get_text(clip=rect * page.derotation_matrix, flags=_TABLE_TEXT_FLAGS)))


def _table_crop_coverage(
    page: pymupdf.Page, rect: pymupdf.Rect, expected: Counter[str],
) -> float | None:
    """Measure how much of the reference body is present, counting repeated rows."""
    total = expected.total()
    if total < MIN_TABLE_TEXT_TOKENS:
        return None
    return (expected & _pdf_table_tokens(page, rect)).total() / total


def _deduplicate_legacy_table_numbers(expected: Counter[str], page_tokens: Counter[str]) -> None:
    # Legacy en_plain may contain both rendered numerals and their MathML source.
    # Keep absent values and prose as evidence; only cap repeated numerals already present on the page.
    for token, count in expected.items():
        if token.isdecimal() and 0 < page_tokens[token] < count:
            expected[token] = page_tokens[token]


def _matches_table_text(tokens: Counter[str], expected: Counter[str]) -> bool:
    matched = (tokens & expected).total()
    return (matched >= 3 and matched >= 0.60 * tokens.total()) or (len(tokens) == 2 and matched == tokens.total())


def _match_caption_head(text: str, pos: int = 0) -> tuple[re.Match[str], Literal["figure", "table"], bool] | None:
    """Match an English or Chinese figure/table caption prefix -> `(match, kind, is_zh)`."""
    m_en = _EN_CAPTION_HEAD_RE.match(text, pos)
    if m_en:
        kind: Literal["figure", "table"] = (
            "figure" if m_en.group(1).lower().startswith("fig") else "table"
        )
        return m_en, kind, False
    m_zh = _ZH_CAPTION_HEAD_RE.match(text, pos)
    if m_zh:
        zh_kind: Literal["figure", "table"] = "figure" if "图" in m_zh.group(1) else "table"
        return m_zh, zh_kind, True
    return None


def _match_pdf_caption_head(text: str) -> tuple[re.Match[str], Literal["figure", "table"], bool] | None:
    if direct := _match_caption_head(text):
        return direct
    if panel := _SUBLABEL_RE.match(text):
        for prefix in _PDF_CAPTION_PREFIX_RE.finditer(text, panel.end(), min(400, len(text))):
            # A delimiter distinguishes a real caption from references within a panel label.
            if (matched := _match_caption_head(text, prefix.start())) and matched[0][3]:
                return matched
    return None


def _parse_caption_identity(
    caption_text: str, *, pdf: bool = False,
) -> tuple[Literal["figure", "table"], str, str] | None:
    """Parse `(kind, number, body_after_prefix)` from an English or Chinese caption string."""
    cleaned = " ".join((caption_text or "").split()).strip()
    if not cleaned:
        return None
    matched = _match_pdf_caption_head(cleaned) if pdf else _match_caption_head(cleaned)
    if matched is None:
        return None
    m, kind, _ = matched
    number = m.group(2)
    body = cleaned[m.end() :].strip(" :：.．–—-、\t")
    return kind, number, body


def _extract_orig_id(block: PaperBlock) -> str | None:
    dom_id = (block.dom_attrs.get("id") or "").strip()
    if dom_id:
        return dom_id
    # The first descendant ID is not necessarily the visual's own anchor.
    root = BeautifulSoup(block.en_html or "", "lxml").select_one(
        "figure[id], table[id], .ltx_figure[id], .ltx_table[id], .ltx_tabular[id]"
    )
    return str(root["id"]).strip() if root else None


def _caption_parent_anchor(block: PaperBlock) -> str | None:
    text = _parse_caption_identity(block.en_plain or block.en_text)
    if not text:
        return None
    soup = BeautifulSoup(block.en_html, "lxml")
    prefix = "F" if text[0] == "figure" else "T"
    for span in soup.select("span[id]"):
        anchor = _CAPTION_CHILD_ID_RE.fullmatch(str(span["id"]))
        number_text = _parse_caption_identity(span.get_text(" ", strip=True))
        if (
            anchor and anchor[1].rsplit(".", 1)[-1].startswith(prefix)
            and number_text and number_text[:2] == text[:2] and not number_text[2]
        ):
            return anchor[1]
    return None


def _caption_neighbor_index(blocks: list[PaperBlock], idx: int, step: int) -> int:
    neighbor = idx + step
    # Skip subcaptions and continuation paragraphs, but never cross another numbered caption.
    while 0 <= neighbor < len(blocks) and blocks[neighbor].kind == "caption":
        block = blocks[neighbor]
        if block.dom_attrs.get("caption_role") != "subcaption" and _parse_caption_identity(block.en_plain or block.en_text):
            break
        neighbor += step
    return neighbor


def _caption_in_preview(caption: str, preview: str) -> bool:
    def normalize(text: str) -> str:
        return re.sub(r" +(?=[:：])", "", " ".join(text.split()))

    cap, prev = normalize(caption), normalize(preview)
    return bool(cap and prev and (cap in prev or (len(prev) >= 80 and cap.startswith(prev))))


def _neighbor_caption_owned_by_other(blocks: list[PaperBlock], cap_idx: int, self_idx: int, cand: str) -> bool:
    """Prevent an uncaptioned visual from stealing an adjacent caption explicitly bound to another visual."""
    for step in (-1, 1):
        other_idx = _caption_neighbor_index(blocks, cap_idx, step)
        if other_idx == self_idx or not (0 <= other_idx < len(blocks)):
            continue
        ob = blocks[other_idx]
        if ob.translatable or ob.kind != "passthrough":
            continue
        other_cap = (
            ob.dom_attrs.get("caption_text") or ob.dom_attrs.get("data-caption-preview") or ""
        ).strip()
        if _caption_in_preview(cand, other_cap):
            return True
    return False


def _extract_caption_text_for_block(
    blocks: list[PaperBlock],
    idx: int,
    *,
    is_table_el: bool = False,
) -> str:
    blk = blocks[idx]
    for key in ("caption_text", "data-caption-preview"):
        val = (blk.dom_attrs.get(key) or "").strip()
        if val:
            return " ".join(val.split())

    m = _ATTR_CAPTION_PREVIEW_RE.search(blk.en_html or "")
    if m:
        val = html.unescape(m.group(1)).strip()
        if val:
            return " ".join(val.split())

    # Look through adjacent subcaptions to find the main caption.
    neighbor_order = (-1, 1) if is_table_el else (1, -1)
    expected_kind: Literal["figure", "table"] = "table" if is_table_el else "figure"
    for step in neighbor_order:
        neighbor_idx = idx + step
        while (
            0 <= neighbor_idx < len(blocks) and blocks[neighbor_idx].kind == "caption"
            and blocks[neighbor_idx].dom_attrs.get("caption_role") == "subcaption"
            and blocks[neighbor_idx].section_id == blk.section_id
        ):
            neighbor_idx += step
        if 0 <= neighbor_idx < len(blocks):
            nb = blocks[neighbor_idx]
            if nb.kind == "caption" and nb.dom_attrs.get("caption_role") != "subcaption":
                cand = " ".join((nb.en_plain or nb.en_text or "").split()).strip()
                if not cand:
                    continue
                if _neighbor_caption_owned_by_other(blocks, neighbor_idx, idx, cand):
                    continue
                parsed = _parse_caption_identity(cand)
                if parsed is not None and parsed[0] != expected_kind:
                    continue
                parent_id = _caption_parent_anchor(nb)
                if parent_id and (own_id := _extract_orig_id(blk)) and parent_id != own_id:
                    continue
                return cand
    return ""


def is_broken_table_shell(blk: PaperBlock) -> bool:
    """Recognize LaTeXML span tables and unusable native table bodies."""
    attrs = blk.dom_attrs
    classes = set(attrs.get("class", "").split())
    text_kind = attrs.get("text_visual_kind")
    is_table = text_kind == "table" or blk.dom_tag == "table" or "ltx_table" in classes
    is_passthrough = blk.kind == "passthrough" and not blk.translatable
    if (
        classes & _SKIP_BLOCK_CLASSES
        or attrs.get("visual_recovered_by")
        or attrs.get("visual_source") == "vlm_table"
        or not (is_passthrough or (text_kind == "table" and blk.kind in {"paragraph", "blockquote", "list_item"}))
        or text_kind == "figure" or ("ltx_figure" in classes and not is_table)
    ):
        return False
    markup = blk.en_html
    if not any(
        token in markup for token in ("ltx_tabular", "ltx_tr", "ltx_td", "ltx_th", "ltx_colspan", "ltx_rowspan", "<table")
    ):
        return False
    fragment = BeautifulSoup(markup, "lxml")
    if fragment.select_one(".ltx_tabular:not(table)"):
        return True
    if fragment.select_one("table td, table th"):
        return False
    return (is_table or "ltx_tabular" in classes) and bool(
        fragment.select_one("span:is(.ltx_tr, .ltx_td, .ltx_th, [class*='ltx_colspan'], [class*='ltx_rowspan'])")
        or (fragment.table and not fragment.select_one("img[src]:not([src=''])"))
    )


def _visual_block_kind(blk: PaperBlock) -> Literal["figure", "table"] | None:
    if blk.translatable or blk.kind != "passthrough":
        return "table" if is_broken_table_shell(blk) else None
    classes = set((blk.dom_attrs.get("class") or "").split())
    if classes & _SKIP_BLOCK_CLASSES:
        return None
    dom_tag = (blk.dom_tag or "").lower()
    if dom_tag == "table" or "ltx_table" in classes or is_broken_table_shell(blk):
        return "table"
    if dom_tag == "figure" or "ltx_figure" in classes:
        return "figure"
    return None


def _classify_visual_block(blocks: list[PaperBlock], idx: int) -> _VisualTarget | None:
    blk = blocks[idx]
    if blk.dom_attrs.get("visual_source") == "vlm_table":
        return None
    kind = _visual_block_kind(blk)
    if kind is None:
        return None

    caption_text = _extract_caption_text_for_block(blocks, idx, is_table_el=kind == "table")
    if not caption_text:
        return None

    parsed = _parse_caption_identity(caption_text)
    if parsed is not None:
        kind, number, body = parsed
        matched_head = _match_caption_head(caption_text)
        is_zh = matched_head[2] if matched_head else False
        if is_zh:
            zh_prefix = matched_head[0].group(1) if matched_head else ("图" if kind == "figure" else "表")
            visual_label = f"{zh_prefix} {number}"
        else:
            visual_label = f"Figure {number}" if kind == "figure" else f"Table {number}"
        return _VisualTarget(
            block_index=idx,
            block=blk,
            kind=kind,
            number=number,
            visual_label=visual_label,
            caption_text=caption_text,
            caption_body=body,
            orig_id=_extract_orig_id(blk),
            is_unnumbered=False,
        )

    # Support unnumbered captions bound via DOM `<figcaption>`/`<caption>` structural relationship
    cap_tokens = _tokenize_text(caption_text)
    if len(cap_tokens) < 2 and len(caption_text) < 6:
        return None
    is_zh_cap = bool(_CJK_RUN_RE.search(caption_text))
    visual_label = ("表" if kind == "table" else "图") if is_zh_cap else ("Table" if kind == "table" else "Figure")
    return _VisualTarget(
        block_index=idx,
        block=blk,
        kind=kind,
        number=blk.block_id,
        visual_label=visual_label,
        caption_text=caption_text,
        caption_body=caption_text,
        orig_id=_extract_orig_id(blk),
        is_unnumbered=True,
    )


def _find_orphan_captions(
    blocks: list[PaperBlock], targets: dict[int, _VisualTarget]
) -> list[tuple[int, str, Literal["figure", "table"]]]:
    orphans: list[tuple[int, str, Literal["figure", "table"]]] = []
    numbered = {(target.kind, target.number.lower()) for target in targets.values() if not target.is_unnumbered}
    numbered.update(
        (identity[0], identity[1].lower()) for block in blocks
        if (
            (block.dom_attrs.get("text_visual_kind") or block.dom_attrs.get("visual_source") == "vlm_table")
            and (identity := _parse_caption_identity(block.dom_attrs.get("caption_text", "")))
        )
    )
    for idx, block in enumerate(blocks):
        if block.kind != "caption" or block.dom_attrs.get("caption_role") == "subcaption":
            continue
        caption = block.en_plain or block.en_text
        identity = _parse_caption_identity(caption)
        if identity is None:
            continue
        kind, number, _ = identity
        key = (kind, number.lower())
        if key in numbered:
            continue
        parent_id = _caption_parent_anchor(block)
        attached = False
        for step in (-1, 1):
            neighbor = _caption_neighbor_index(blocks, idx, step)
            if not 0 <= neighbor < len(blocks):
                continue
            target = targets.get(neighbor)
            neighbor_kind = target.kind if target else _visual_block_kind(blocks[neighbor])
            if neighbor_kind != kind:
                continue
            neighbor_id = target.orig_id if target else _extract_orig_id(blocks[neighbor])
            if (
                not (parent_id and neighbor_id and parent_id != neighbor_id)
                and (
                    target is None or target.is_unnumbered or target.number.lower() == number.lower()
                    or _caption_in_preview(caption, target.caption_text)
                )
            ):
                attached = True
                break
        if not attached:
            orphans.append((idx, caption, kind))
            numbered.add(key)
    return orphans


def _synthesize_orphan_visuals(blocks: list[PaperBlock]) -> list[PaperBlock]:
    targets = {i: target for i in range(len(blocks)) if (target := _classify_visual_block(blocks, i))}
    orphans = _find_orphan_captions(blocks, targets)
    if not orphans:
        return list(blocks)

    ids = {block.block_id for block in blocks}
    next_id = max(
        (int(bid[2:]) for bid in ids if re.fullmatch(r"b_[0-9]+", bid)), default=0
    ) + 1
    anchors = {block.dom_attrs["id"] for block in blocks if block.dom_attrs.get("id")}
    for block in blocks:
        if "id=" in block.en_html:
            anchors.update(_extract_descendant_ids(block.en_html))

    insertions: dict[int, list[PaperBlock]] = {}
    moved_caption_anchors: set[int] = set()
    for idx, caption, kind in orphans:
        while f"b_{next_id:04d}" in ids:
            next_id += 1
        block_id = f"b_{next_id:04d}"
        next_id += 1
        cap_block = blocks[idx]
        attrs = {"class": f"ltx_{kind}", "data-missing-visual": "true", "data-caption-preview": caption[:500]}
        own_anchor = cap_block.dom_attrs.get("id")
        anchor = own_anchor or _caption_parent_anchor(cap_block)
        if anchor and (own_anchor or anchor not in anchors):
            attrs["id"] = anchor
            anchors.add(anchor)
            if own_anchor:
                moved_caption_anchors.add(idx)
        html_attrs = " ".join(f'{key}="{html.escape(value, quote=True)}"' for key, value in attrs.items())
        visual = PaperBlock(
            paper_id=cap_block.paper_id,
            block_id=block_id,
            order_index=0,
            section_id=cap_block.section_id,
            section_title=cap_block.section_title,
            section_level=cap_block.section_level,
            kind="passthrough",
            translatable=False,
            span_full_width=True,
            dom_tag="figure",
            dom_attrs={**attrs, "caption_text": caption[:500]},
            en_html=f"<figure {html_attrs}></figure>",
            en_text="",
            status="skipped",
        )
        # Tables have captions above their body; insert after any continuation paragraphs.
        position = idx
        if kind == "table":
            position += 1
            while position < len(blocks) and blocks[position].kind == "caption":
                if _parse_caption_identity(blocks[position].en_plain or blocks[position].en_text):
                    break
                position += 1
        insertions.setdefault(position, []).append(visual)

    combined: list[PaperBlock] = []
    for idx, block in enumerate(blocks):
        combined.extend(insertions.get(idx, ()))
        if idx in moved_caption_anchors:
            block = block.model_copy(update={"dom_attrs": {k: v for k, v in block.dom_attrs.items() if k != "id"}})
        combined.append(block)
    combined.extend(insertions.get(len(blocks), ()))
    return [block.model_copy(update={"order_index": idx}) for idx, block in enumerate(combined)]


def _stabilize_figure_order(blocks: list[PaperBlock]) -> list[PaperBlock]:
    captions: dict[tuple[str, str], list[int]] = {}
    for i, block in enumerate(blocks):
        if (
            block.kind == "caption" and block.dom_attrs.get("caption_role") != "subcaption"
            and (identity := _parse_caption_identity(block.en_plain or block.en_text))
        ):
            captions.setdefault((identity[0], identity[1].lower()), []).append(i)

    moved: dict[int, PaperBlock] = {}
    replaced: dict[int, PaperBlock] = {}
    removed: set[int] = set()
    for i, visual in enumerate(blocks):
        if _visual_block_kind(visual) != "figure" or not (target := _classify_visual_block(blocks, i)):
            continue
        choices = [
            j for j in captions.get(("figure", target.number.lower()), [])
            if blocks[j].section_id == visual.section_id
        ]
        if not choices:
            continue
        cap_idx = min(choices, key=lambda j: (not _caption_in_preview(blocks[j].en_plain, target.caption_text), abs(j - i)))
        bare_idx = min(i, cap_idx) - 1
        if (
            bare_idx >= 0 and abs(i - cap_idx) == 1 and bare_idx not in removed
            and visual.dom_attrs.get("visual_source") != "vlm_crop"
        ):
            bare = blocks[bare_idx]
            if (
                bare.dom_tag == "img" and not bare.translatable and bare.section_id == visual.section_id
                and not bare.dom_attrs.get("caption_text")
            ):
                figure = BeautifulSoup(visual.en_html, "lxml").select_one("figure, .ltx_figure")
                image = BeautifulSoup(bare.en_html, "lxml").find("img", src=True)
                missing = bool(visual.dom_attrs.get("data-missing-visual"))
                if figure is not None and image and (missing or figure.find("img", src=image["src"])):
                    attrs = dict(visual.dom_attrs)
                    if missing:
                        for marked in figure.select("[data-missing-visual]"):
                            marked.decompose()
                        figure.attrs.pop("data-missing-visual", None)
                        attrs.pop("data-missing-visual", None)
                        figure.insert(0, image)
                    elif (anchor := bare.dom_attrs.get("id") or image.get("id")) and figure.find(id=anchor) is None:
                        alias = BeautifulSoup("", "lxml").new_tag("span", attrs={"id": anchor, "aria-hidden": "true"})
                        figure.append(alias)
                    visual = visual.model_copy(update={"en_html": str(figure), "dom_attrs": attrs})
                    removed.add(bare_idx)
        if cap_idx < i and cap_idx not in moved and all(b.kind == "caption" for b in blocks[cap_idx + 1:i]):
            moved[cap_idx] = visual
            removed.add(i)
        else:
            replaced[i] = visual

    out: list[PaperBlock] = []
    for i, block in enumerate(blocks):
        if i in moved:
            out.append(moved[i])
        if i not in removed:
            out.append(replaced.get(i, block))
    return _reindex_blocks(out)


def _reindex_blocks(blocks: list[PaperBlock]) -> list[PaperBlock]:
    return [block.model_copy(update={"order_index": i}) if block.order_index != i else block for i, block in enumerate(blocks)]


def _adjacent_bound_caption_indices(
    blocks: list[PaperBlock], visual_index: int, kind: Literal["figure", "table"], caption_text: str,
) -> list[int]:
    """Find the adjacent caption run on each side without crossing another exhibit's caption."""
    visual = blocks[visual_index]
    identity = _parse_caption_identity(caption_text)
    owner_id = _extract_orig_id(visual)
    preferred_side = -1 if kind == "table" else 1
    indices = []
    for step in (-1, 1):
        run = []
        through_main = 0
        index = visual_index + step
        while 0 <= index < len(blocks):
            block = blocks[index]
            if block.kind != "caption" or block.section_id != visual.section_id:
                break
            if block.dom_attrs.get("caption_role") != "subcaption":
                text = block.en_plain or block.en_text
                parsed = _parse_caption_identity(text)
                if parsed:
                    parent_id = _caption_parent_anchor(block)
                    if (
                        not identity or (parsed[0], parsed[1].casefold()) != (identity[0], identity[1].casefold())
                        or (parent_id and owner_id and parent_id != owner_id)
                    ):
                        # The labels between two numbered captions have ambiguous ownership.
                        del run[through_main:]
                        break
                    through_main = len(run) + 1
                elif _caption_in_preview(text, caption_text):
                    through_main = len(run) + 1
            run.append(index)
            index += step

        neighbor_kind = _visual_block_kind(blocks[index]) if run and 0 <= index < len(blocks) else None
        if through_main or neighbor_kind is None or (kind == neighbor_kind and step == preferred_side):
            indices.extend(run)
    return sorted(indices)


def _exhibit_reference_pattern(caption: str) -> re.Pattern[str] | None:
    if not (identity := _parse_caption_identity(caption)):
        return None
    kind, number, _ = identity
    prefix = r"(?:(?<!\w)(?:Figure|Fig\.?)|附?图)" if kind == "figure" else r"(?:(?<!\w)(?:Table|Tab\.?)|附?表)"
    return re.compile(rf"{prefix}\s*{re.escape(number)}(?![A-Za-z0-9_]|[.．-]\d)", re.IGNORECASE)


def relocate_stranded_heading_floats(blocks: list[PaperBlock]) -> list[PaperBlock]:
    """Move an exhibit between a heading and its deeper child into that child's prose."""
    removed: set[int] = set()
    insert_after: dict[int, list[PaperBlock]] = {}
    for index, visual in enumerate(blocks):
        if index == 0 or blocks[index - 1].kind not in {"heading", "caption"}:
            continue
        kind = _visual_block_kind(visual)
        if kind is None:
            continue
        caption = _extract_caption_text_for_block(blocks, index, is_table_el=kind == "table")
        members = sorted([index, *_adjacent_bound_caption_indices(blocks, index, kind, caption)])
        first, last = members[0], members[-1]
        if first == 0 or last + 1 >= len(blocks):
            continue
        parent, child = blocks[first - 1], blocks[last + 1]
        if parent.kind != "heading" or child.kind != "heading" or child.section_level <= parent.section_level:
            continue

        anchors = set(_extract_descendant_ids(visual.en_html))
        if identifier := _extract_orig_id(visual):
            anchors.add(identifier)
        label_pattern = _exhibit_reference_pattern(caption or visual.dom_attrs.get("visual_label", ""))
        target_index = None
        paragraph_count = 0
        for pos in range(last + 2, len(blocks)):
            block = blocks[pos]
            if block.kind == "heading" and block.section_level <= child.section_level:
                break
            if block.kind != "paragraph" or not (text := (block.en_plain or block.en_text).strip()):
                continue
            if target_index is None:
                target_index = pos
            if (label_pattern and label_pattern.search(text)) or (
                anchors and "href" in block.en_html and any(
                    fragment_id(link["href"]) in anchors
                    for link in parse_fragment(block.en_html).find_all("a", href=True)
                )
            ):
                target_index = pos
                break
            paragraph_count += 1
            if paragraph_count == 6:
                break
        if target_index is None:
            continue
        target = blocks[target_index]
        section = {key: getattr(target, key) for key in ("section_id", "section_title", "section_level")}
        insert_after.setdefault(target_index, []).extend(blocks[i].model_copy(update=section) for i in members)
        removed.update(members)

    if not removed:
        return blocks
    out = []
    for index, block in enumerate(blocks):
        if index not in removed:
            out.append(block)
        out.extend(insert_after.get(index, ()))
    return _reindex_blocks(out)


def _is_already_upgraded(blk: PaperBlock, assets_dir: Path | None) -> bool:
    if blk.dom_attrs.get("data-missing-visual"):
        return False
    src_kind = (blk.dom_attrs.get("visual_source") or "").strip()
    if src_kind == "vlm_table":
        return True
    if src_kind not in {"pdf_crop", "tex_asset", "vlm_crop"}:
        return False
    if assets_dir is None:
        return True
    asset_name = (blk.dom_attrs.get("visual_asset") or "").strip()
    if not asset_name:
        m = _ASSET_URL_FILE_RE.search(blk.en_html or "")
        asset_name = m.group(1) if m else ""
    if not asset_name:
        return False
    candidate = (assets_dir / asset_name).resolve()
    return candidate.is_file() and candidate.stat().st_size > 0


def has_unupgraded_visual_blocks(
    blocks: list[PaperBlock],
    *,
    paper_id: str | None = None,
    data_dir: Path | None = None,
) -> bool:
    """Return True if any eligible figure/table block has not yet been upgraded to a local crop/asset."""
    assets_dir = (
        get_paper_assets_dir(paper_id, data_dir=data_dir)
        if paper_id is not None
        else None
    )
    targets = {i: target for i in range(len(blocks)) if (target := _classify_visual_block(blocks, i))}
    return any(not _is_already_upgraded(target.block, assets_dir) for target in targets.values()) or bool(
        _find_orphan_captions(blocks, targets)
    )


# ---------------------------------------------------------------------------
# Image Processing, Atomic Save & HTML Builder
# ---------------------------------------------------------------------------


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _peek_raster_dimensions(data: bytes) -> tuple[int, int] | None:
    """Inspect PNG/JPEG/WebP header dimensions without decoding full pixel buffers (bomb guard)."""
    n = len(data)
    # PNG: 8-byte signature + IHDR chunk (width, height at bytes 16..24)
    if n >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR":
        w, h = struct.unpack(">II", data[16:24])
        return int(w), int(h)
    # WebP: RIFF....WEBP
    if n >= 30 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        chunk = data[12:16]
        if chunk == b"VP8X" and n >= 30:
            w = 1 + int.from_bytes(data[24:27], "little")
            h = 1 + int.from_bytes(data[27:30], "little")
            return w, h
        if chunk == b"VP8 " and n >= 30 and data[23:26] == b"\x9d\x01\x2a":
            w, h = struct.unpack("<HH", data[26:30])
            return int(w & 0x3FFF), int(h & 0x3FFF)
        if chunk == b"VP8L" and n >= 25 and data[20] == 0x2F:
            bits = int.from_bytes(data[21:25], "little")
            return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    # JPEG: scan SOF0..SOF3/SOF5..SOF7/SOF9..SOF11/SOF13..SOF15 markers
    if n >= 4 and data[:2] == b"\xff\xd8":
        i = 2
        while i + 4 <= n:
            if data[i] != 0xFF:
                i += 1
                continue
            while i < n and data[i] == 0xFF:
                i += 1
            if i >= n:
                break
            marker = data[i]
            i += 1
            if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
                continue
            if i + 2 > n:
                break
            seg_len = struct.unpack(">H", data[i : i + 2])[0]
            if seg_len < 2 or i + seg_len > n:
                break
            if marker in (
                0xC0,
                0xC1,
                0xC2,
                0xC3,
                0xC5,
                0xC6,
                0xC7,
                0xC9,
                0xCA,
                0xCB,
                0xCD,
                0xCE,
                0xCF,
            ) and seg_len >= 7:
                h, w = struct.unpack(">HH", data[i + 3 : i + 7])
                return int(w), int(h)
            i += seg_len
    return None


def _encode_rgb_webp(padded: np.ndarray) -> bytes:
    """Encode an RGB uint8 array as WebP (`quality=90`, `method=4`; lossless if smaller on <=100k px)."""
    image = Image.fromarray(padded, mode="RGB")
    lossy_buf = io.BytesIO()
    image.save(lossy_buf, format="WEBP", quality=90, method=4)
    lossy_bytes = lossy_buf.getvalue()
    if image.width * image.height <= 100_000:
        lossless_buf = io.BytesIO()
        image.save(lossless_buf, format="WEBP", lossless=True, method=4)
        lossless_bytes = lossless_buf.getvalue()
        if len(lossless_bytes) < len(lossy_bytes):
            return lossless_bytes
    return lossy_bytes


def _trim_and_pad_rgb(
    arr: np.ndarray,
    *,
    scale: float,
    white_threshold: int = TRIM_WHITE_THRESHOLD,
    pad_px: int = TRIM_PAD_PX,
    has_visual_content: bool = False,
    image_format: Literal["png", "webp"] = "png",
) -> tuple[bytes, float, int, int] | None:
    """Trim excess near-white outer border, validate non-degeneracy, add white padding, encode image.

    When `has_visual_content=True` (PDF vector drawings or raster images verified inside the crop),
    thin/wide vector diagrams (e.g., sparklines, pipeline strips, legends) are preserved cleanly
    instead of being rejected by rigid 60px/20:1 cutoffs.
    Returns `(image_bytes, trimmed_width_pt, out_w_px, out_h_px)` or None if degenerate.
    """
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.size == 0:
        return None

    ink_mask = np.any(arr < white_threshold, axis=2)
    if not ink_mask.any():
        return None

    ys = np.where(ink_mask.any(axis=1))[0]
    xs = np.where(ink_mask.any(axis=0))[0]
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    x0, x1 = int(xs[0]), int(xs[-1]) + 1

    trim_h = y1 - y0
    trim_w = x1 - x0
    min_side = min(trim_w, trim_h)
    max_side = max(trim_w, trim_h)
    if has_visual_content:
        if min_side < MIN_THIN_VISUAL_SIDE_PX or max_side < MIN_CROP_SIDE_PX:
            return None
        max_aspect = MAX_THIN_VISUAL_ASPECT_RATIO
    else:
        if min_side < MIN_CROP_SIDE_PX:
            return None
        max_aspect = MAX_CROP_ASPECT_RATIO

    aspect = max_side / max(1, min_side)
    if aspect > max_aspect:
        return None

    trimmed_ink_ratio = float(ink_mask[y0:y1, x0:x1].mean())
    if trimmed_ink_ratio < MIN_INK_RATIO:
        return None

    trimmed = arr[y0:y1, x0:x1]
    out_h = trim_h + 2 * pad_px
    out_w = trim_w + 2 * pad_px
    padded = np.full((out_h, out_w, 3), 255, dtype=np.uint8)
    padded[pad_px : pad_px + trim_h, pad_px : pad_px + trim_w] = trimmed

    trimmed_width_pt = trim_w / max(scale, 0.1)
    if image_format == "webp":
        return _encode_rgb_webp(padded), trimmed_width_pt, out_w, out_h

    raw_bytes = np.ascontiguousarray(padded).tobytes()
    with PYMUPDF_LOCK:
        pix = pymupdf.Pixmap(pymupdf.csRGB, out_w, out_h, raw_bytes, False)
        try:
            png_bytes = pix.tobytes("png")
        finally:
            del pix
    return png_bytes, trimmed_width_pt, out_w, out_h


def _compute_optical_display_px(width_pt: float) -> int:
    return min(OPTICAL_MAX_PX, max(OPTICAL_MIN_PX, round(width_pt * OPTICAL_PT_TO_PX)))


def _clip_has_pdf_visual_content(
    clip_rect: pymupdf.Rect,
    drawings: list[pymupdf.Rect] | None,
    images: list[pymupdf.Rect] | None,
) -> bool:
    """Return True when real vector drawings or embedded images sit inside `clip_rect`."""
    if images:
        for ir in images:
            if not (ir & clip_rect).is_empty and max(ir.width, ir.height) >= 8.0:
                return True
    if drawings:
        meaningful_drawings = 0
        for dr in drawings:
            inter = dr & clip_rect
            if not inter.is_empty and max(inter.width, inter.height) >= 8.0:
                meaningful_drawings += 1
                if meaningful_drawings >= 1 and (inter.width >= 20.0 or inter.height >= 20.0):
                    return True
        if meaningful_drawings >= 2:
            return True
    return False


def _render_pdf_rect(
    page: pymupdf.Page,
    clip_rect: pymupdf.Rect,
    *,
    has_visual_content: bool = False,
    scale: float = RENDER_SCALE_DPI,
    image_format: Literal["png", "webp"] = "webp",
) -> tuple[bytes, float, int, int] | None:
    with PYMUPDF_LOCK:
        clipped = clip_rect & page.rect
    min_dim_pt = 6.0 if has_visual_content else 12.0
    if clipped.is_empty or min(clipped.width, clipped.height) < min_dim_pt or max(clipped.width, clipped.height) < 12.0:
        return None

    max_side = max(clipped.width, clipped.height)
    if max_side * scale > MAX_RENDER_DIM_PX:
        scale = MAX_RENDER_DIM_PX / max_side

    with PYMUPDF_LOCK:
        pix = page.get_pixmap(
            matrix=pymupdf.Matrix(scale, scale),
            clip=clipped,
            colorspace=pymupdf.csRGB,
            alpha=False,
        )
        try:
            arr = _copy_pixmap_rgb(pix)
        finally:
            del pix
    return _trim_and_pad_rgb(
        arr,
        scale=scale,
        has_visual_content=has_visual_content,
        image_format=image_format,
    )


def _render_pdf_rect_to_png(
    page: pymupdf.Page,
    clip_rect: pymupdf.Rect,
    *,
    has_visual_content: bool = False,
    scale: float = RENDER_SCALE_DPI,
) -> tuple[bytes, float, int, int] | None:
    return _render_pdf_rect(
        page,
        clip_rect,
        has_visual_content=has_visual_content,
        scale=scale,
        image_format="png",
    )


def _render_pdf_rect_to_webp(
    page: pymupdf.Page,
    clip_rect: pymupdf.Rect,
    *,
    has_visual_content: bool = False,
    scale: float = RENDER_SCALE_DPI,
) -> tuple[bytes, float, int, int] | None:
    return _render_pdf_rect(
        page,
        clip_rect,
        has_visual_content=has_visual_content,
        scale=scale,
        image_format="webp",
    )


def _safe_filename_stem(number: str, block_id: str, used_names: set[str], prefix: str) -> str:
    safe_num = re.sub(r"[^A-Za-z0-9._-]+", "_", number).strip("_.") or block_id
    base = f"{prefix}_{safe_num}"
    if base not in used_names:
        used_names.add(base)
        return base
    alt = f"{base}_{block_id}"
    used_names.add(alt)
    return alt


def _extract_descendant_ids(raw_html: str, exclude_id: str | None = None) -> list[str]:
    """Collect nested element `id` attributes so subfigure/table-cell cross-refs remain resolvable."""
    seen: set[str] = {exclude_id} if exclude_id else set()
    nested: list[str] = []
    for tag in BeautifulSoup(raw_html or "", "lxml").find_all(id=True):
        cleaned = str(tag["id"]).strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            nested.append(cleaned)
    return nested


def _anchor_preserve_spans(identifiers: list[str]) -> str:
    return "".join(
        f'\n  <span id="{html.escape(identifier, quote=True)}" class="pf-anchor-preserve" aria-hidden="true"></span>'
        for identifier in identifiers
    )


def _normalize_stored_subcaption(block: PaperBlock) -> PaperBlock:
    if (
        block.dom_attrs.get("caption_role") != "subcaption"
        or _parse_caption_identity(block.en_plain or block.en_text)
        or not any("((" in text for text in (block.en_plain, block.en_text, block.en_html))
    ):
        return block
    fragment = parse_fragment(block.en_html)
    return block.model_copy(update={
        "en_html": str(fragment) if _normalize_caption_tags(fragment) else block.en_html,
        "en_text": _normalize_subcaption_label(block.en_text),
        "en_plain": _normalize_subcaption_label(block.en_plain),
    })


def _count_distinct_crop_panels(crop: pymupdf.Rect, graphics: list[pymupdf.Rect]) -> int:
    panels: list[pymupdf.Rect] = []
    for rect in sorted(graphics, key=_rect_area, reverse=True):
        if (
            rect in crop and rect.width >= 0.20 * crop.width and rect.height >= 0.20 * crop.height
            and _rect_area(rect) >= 0.08 * _rect_area(crop)
            and all(not rect.intersects(panel) for panel in panels)
        ):
            panels.append(rect)
    return len(panels)


def _compact_caption_text(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKC", text).casefold() if ch.isalnum())


def _prune_verified_pdf_subcaptions(
    blocks: list[PaperBlock],
    target: _VisualTarget,
    crop: pymupdf.Rect,
    page_blocks: list[_PdfTextBlock],
    graphics: list[pymupdf.Rect],
) -> set[int]:
    """Preserve anchors and return indices of short captions verified in a rendered figure crop."""
    if target.kind != "figure":
        return set()
    figure = blocks[target.block_index]
    before_end, end_tag, after_end = figure.en_html.rpartition("</figure>")
    if not end_tag:
        return set()
    candidates = {}
    for index in _adjacent_bound_caption_indices(blocks, target.block_index, target.kind, target.caption_text):
        block = _normalize_stored_subcaption(blocks[index])
        blocks[index] = block
        if block.dom_attrs.get("caption_role") != "subcaption":
            continue
        plain = (block.en_plain or block.en_text).strip()
        if 0 < len(plain) <= 120 and _parse_caption_identity(plain) is None:
            candidates[index] = plain
    if not candidates:
        return set()

    crop_lines = [
        _normalize_subcaption_label(text)
        for block in page_blocks
        for rect, text in zip(block.line_rects, block.lines, strict=True)
        if rect in crop
    ]
    crop_text = " ".join(crop_lines)
    compact = _compact_caption_text(crop_text)
    tokens = Counter(_table_text_tokens(crop_text))
    crop_labels = {match[0].strip().casefold() for line in crop_lines if (match := _SUBLABEL_RE.match(line))}
    bare_count = sum(bool(_SUBLABEL_RE.fullmatch(plain)) for plain in candidates.values())
    unlabeled_panels = bare_count and not crop_labels and _count_distinct_crop_panels(crop, graphics) >= max(2, bare_count)

    pruned: set[int] = set()
    anchors = dict.fromkeys(_extract_descendant_ids(figure.en_html))
    if figure.dom_attrs.get("id"):
        anchors[figure.dom_attrs["id"]] = None
    new_anchors: list[str] = []
    for index, plain in candidates.items():
        if _SUBLABEL_RE.fullmatch(plain):
            verified = plain.casefold() in crop_labels or unlabeled_panels
        else:
            body = _SUBLABEL_RE.sub("", plain)
            expected = Counter(_table_text_tokens(body))
            normalized = _compact_caption_text(body)
            verified = (
                len(normalized) >= 4 and normalized in compact
                or expected.total() > 0 and (expected & tokens).total() >= 0.70 * expected.total()
            )
        if not verified:
            continue
        pruned.add(index)
        block = blocks[index]
        ids = [
            identifier
            for markup in (block.en_html, block.draft_zh_html, block.polished_zh_html) if markup
            for identifier in _extract_descendant_ids(markup)
        ]
        if identifier := block.dom_attrs.get("id"):
            ids.insert(0, identifier)
        for identifier in ids:
            if identifier not in anchors:
                anchors[identifier] = None
                new_anchors.append(identifier)
    if pruned:
        attrs = dict(figure.dom_attrs)
        prior = attrs.get("pruned_subcaptions", "0")
        attrs["pruned_subcaptions"] = str(len(pruned) + (int(prior) if prior.isascii() and prior.isdecimal() else 0))
        blocks[target.block_index] = figure.model_copy(update={
            "dom_attrs": attrs,
            "en_html": before_end.rstrip() + _anchor_preserve_spans(new_anchors) + "\n" + end_tag + after_end,
        })
    return pruned


def _build_upgraded_block(
    target: _VisualTarget,
    *,
    paper_id: str,
    filename: str,
    content_hash8: str,
    display_px: int,
    visual_source: Literal["pdf_crop", "tex_asset", "vlm_crop"],
    pdf_page: int | None,
) -> PaperBlock:
    blk = target.block
    kind_cls = (
        "ltx_figure pf-pdf-visual pf-pdf-visual-figure"
        if target.kind == "figure"
        else "ltx_table pf-pdf-visual pf-pdf-visual-table"
    )
    cap_escaped = html.escape(target.caption_text[:500], quote=True)
    alt_escaped = html.escape(target.caption_text[:280] or target.visual_label, quote=True)
    src_url = f"/api/papers/{paper_id}/assets/{filename}?v={content_hash8}"

    fig_attrs = [f'class="{kind_cls}"']
    if target.orig_id:
        fig_attrs.insert(0, f'id="{html.escape(target.orig_id, quote=True)}"')
    if cap_escaped:
        fig_attrs.append(f'data-caption-preview="{cap_escaped}"')
    fig_attrs.append(f'data-visual-source="{visual_source}"')
    if pdf_page is not None:
        fig_attrs.append(f'data-pdf-page="{pdf_page}"')

    descendant_ids = _extract_descendant_ids(blk.en_html or "", target.orig_id)
    anchor_spans = _anchor_preserve_spans(descendant_ids)

    new_html = (
        f"<figure {' '.join(fig_attrs)}>\n"
        f'  <img class="pf-pdf-crop-img" src="{src_url}" alt="{alt_escaped}" width="{display_px}" loading="lazy" />'
        f"{anchor_spans}\n"
        f"</figure>"
    )

    new_attrs = dict(blk.dom_attrs)
    new_attrs.pop("data-missing-visual", None)
    new_attrs.pop("empty_visual", None)
    new_attrs.pop(BROKEN_TABLE_AUDITED, None)
    new_attrs.pop(VISUAL_AUDITED, None)
    new_attrs.pop(PDF_VISUAL_UNRESOLVED, None)
    new_attrs.pop(PDF_VISUAL_PAGE_HINT, None)
    updates: dict[str, Any] = {}
    if is_broken_table_shell(blk):
        new_attrs.pop("text_visual_kind", None)
        updates = {
            "kind": "passthrough", "translatable": False, "status": "skipped", "en_text": "",
            "placeholders": [], "draft_zh": None, "draft_zh_html": None, "polished_zh": None,
            "polished_zh_html": None, "active_zh_version": "draft", "qa_flags": [], "retry_count": 0,
        }
    if target.orig_id:
        new_attrs["id"] = target.orig_id
    new_attrs["class"] = kind_cls
    if target.caption_text:
        new_attrs["caption_text"] = target.caption_text[:500]
        new_attrs["data-caption-preview"] = target.caption_text[:500]
    new_attrs["visual_source"] = visual_source
    new_attrs["visual_label"] = target.visual_label
    new_attrs["visual_asset"] = filename
    new_attrs["visual_hash"] = content_hash8
    new_attrs["visual_width_px"] = str(display_px)
    if pdf_page is not None:
        new_attrs["pdf_page"] = str(pdf_page)
    else:
        new_attrs.pop("pdf_page", None)

    return blk.model_copy(
        update={
            **updates,
            "dom_tag": "figure",
            "dom_attrs": new_attrs,
            "en_html": new_html,
            "span_full_width": True,
        }
    )


# ---------------------------------------------------------------------------
# Step 1: Standalone Exact `.tex` Figure Asset Matching
# ---------------------------------------------------------------------------


def _caption_overlap_score(body_a: str, body_b: str) -> tuple[float, int]:
    toks_a = set(_tokenize_text(body_a))
    toks_b = set(_tokenize_text(body_b))
    if not toks_a or not toks_b:
        return 0.0, 0
    inter = toks_a & toks_b
    recall_a = len(inter) / len(toks_a)
    recall_b = len(inter) / len(toks_b)
    f1 = (2.0 * recall_a * recall_b / (recall_a + recall_b)) if (recall_a + recall_b) > 0 else 0.0
    return f1, len(inter)


def _match_tex_standalone_asset(
    target: _VisualTarget,
    tex_assets: list[TexStandaloneFigureAsset],
    claimed_indices: set[int],
) -> tuple[int, TexStandaloneFigureAsset] | None:
    if target.kind != "figure" or not tex_assets:
        return None

    html_body_norm = " ".join(target.caption_body.lower().split())
    orig_id_norm = (target.orig_id or "").strip().lower()
    target_num_norm = target.number.strip().lower()
    best: tuple[float, int, TexStandaloneFigureAsset] | None = None

    for idx, asset in enumerate(tex_assets):
        if idx in claimed_indices:
            continue
        tex_cap = " ".join(asset.caption_text.split())
        parsed_tex = _parse_caption_identity(tex_cap)
        tex_body = parsed_tex[2] if parsed_tex else tex_cap
        tex_body_norm = " ".join(tex_body.lower().split())

        label_norm = (asset.label or "").strip().lower()
        label_matches = bool(
            label_norm
            and orig_id_norm
            and (
                label_norm == orig_id_norm
                or label_norm.replace(":", ".") == orig_id_norm
                or orig_id_norm.endswith(label_norm)
            )
        )
        num_matches = str(asset.figure_index).lower() == target_num_norm

        if html_body_norm and tex_body_norm and html_body_norm == tex_body_norm:
            score = 2.0 + (0.5 if label_matches else 0.0) + (0.15 if num_matches else 0.0)
        else:
            f1, shared = _caption_overlap_score(target.caption_body, tex_body)
            min_shared = 3 if len(_tokenize_text(target.caption_body)) >= 4 else 1
            if label_matches and f1 >= 0.40:
                score = 1.6 + f1
            elif f1 >= 0.60 and shared >= min_shared:
                score = f1 + (0.15 if num_matches else 0.0)
            else:
                continue

        if best is None or score > best[0]:
            best = (score, idx, asset)

    if best is None:
        return None
    return best[1], best[2]


def _materialize_tex_asset(
    asset: TexStandaloneFigureAsset,
    *,
    assets_dir: Path,
    stem: str,
) -> tuple[str, int, str] | None:
    """Persist a standalone `.tex` figure asset into `assets_dir` -> `(filename, display_px, sha8)`."""
    ext = asset.asset_ext.lower()
    if ext == ".pdf":
        try:
            with open_pdf(stream=asset.data, filetype="pdf") as subdoc:
                with PYMUPDF_LOCK:
                    if len(subdoc) != 1:
                        return None
                    sub_page = subdoc[0]
                    bounds = sub_page.rect
                    drawings = _visible_drawing_rects(sub_page)
                    images = _visible_image_rects(sub_page)
                rendered = _render_pdf_rect_to_webp(
                    sub_page,
                    bounds,
                    has_visual_content=_clip_has_pdf_visual_content(bounds, drawings, images),
                )
                if rendered is None:
                    return None
                img_bytes, trimmed_w_pt, _, _ = rendered
                filename = f"{stem}.webp"
                _atomic_write_bytes(assets_dir / filename, img_bytes)
                sha8 = hashlib.sha256(img_bytes).hexdigest()[:8]
                return filename, _compute_optical_display_px(trimmed_w_pt), sha8
        except Exception as exc:
            logger.debug("Standalone TeX PDF asset render failed (%s): %s", asset.asset_path, exc)
            return None

    if ext in {".png", ".jpg", ".jpeg", ".webp"}:
        try:
            peeked = _peek_raster_dimensions(asset.data)
            if peeked is not None:
                pw, ph = peeked
                if pw < 300 or ph < 60 or (pw * ph) > MAX_RASTER_PIXELS:
                    return None
                aspect = max(pw / max(1, ph), ph / max(1, pw))
                if aspect > MAX_CROP_ASPECT_RATIO:
                    return None
            with Image.open(io.BytesIO(asset.data)) as img:
                w, h = int(img.width), int(img.height)
                img.verify()
            if w < 300 or h < 60 or (w * h) > MAX_RASTER_PIXELS:
                return None
            aspect = max(w / max(1, h), h / max(1, w))
            if aspect > MAX_CROP_ASPECT_RATIO:
                return None
            filename = f"{stem}{ext}"
            _atomic_write_bytes(assets_dir / filename, asset.data)
            sha8 = hashlib.sha256(asset.data).hexdigest()[:8]
            display_px = min(
                OPTICAL_MAX_PX,
                max(OPTICAL_MIN_PX, w if w <= 760 else round(w * 0.5)),
            )
            return filename, display_px, sha8
        except Exception as exc:
            logger.debug("Standalone TeX raster asset failed (%s): %s", asset.asset_path, exc)
            return None
    return None


# ---------------------------------------------------------------------------
# Step 2a: PDF Text Block Extraction & Exact Caption Matching
# ---------------------------------------------------------------------------


def _split_parallel_caption_lines(lines: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Separate disjoint caption columns that PyMuPDF grouped into one text block."""
    if len(lines) < 2:
        return [lines]
    heads = sorted(
        (pymupdf.Rect(line["bbox"]) for line in lines if _probable_pdf_caption_head(
            "".join(span.get("text", "") for span in line.get("spans", [])).strip()
        )),
        key=lambda rect: rect.x0,
    )
    gutters = []
    for left, right in pairwise(heads):
        split = (left.x1 + right.x0) / 2
        if (
            right.x0 - left.x1 >= 8.0
            and max(left.y0, right.y0) < min(left.y1, right.y1)
            and not any(line["bbox"][0] < split < line["bbox"][2] for line in lines)
        ):
            gutters.append(split)
    if not gutters:
        return [lines]
    columns: list[list[dict[str, Any]]] = [[] for _ in range(len(gutters) + 1)]
    for line in lines:
        columns[bisect_right(gutters, line["bbox"][0])].append(line)
    return columns


def _split_pre_caption_lines(lines: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    # PyMuPDF can group panel labels or prose with the numbered caption below them.
    texts = ["".join(span.get("text", "") for span in line.get("spans", [])).strip() for line in lines]
    starts = [0]
    for index in range(1, len(texts)):
        # A caption can wrap between "Figure" and its number. The match must
        # still start on this line, rather than in the lookahead line.
        if (head := _probable_pdf_caption_head(" ".join(texts[index:index + 2]))) and head[0].start() < len(texts[index]):
            starts.append(index)
    return [lines[start:end] for start, end in pairwise([*starts, len(lines)])]


def _extract_page_text_blocks(
    page: pymupdf.Page, *, clip: pymupdf.Rect | None = None,
) -> tuple[list[_PdfTextBlock], float]:
    """Extract structured text blocks and line bounds in display coordinates."""
    with PYMUPDF_LOCK:
        rotation = page.rotation_matrix if page.rotation else None
        native_clip = clip * page.derotation_matrix if clip is not None and rotation is not None else clip
        raw_dict = page.get_text("dict", flags=_TEXT_DICT_FLAGS, clip=native_clip)
    if rotation is not None:
        for block in raw_dict.get("blocks", []):
            for line in block.get("lines", []):
                line["bbox"] = tuple(pymupdf.Rect(line["bbox"]) * rotation)
    blocks: list[_PdfTextBlock] = []
    size_weights: Counter[int] = Counter()

    text_blocks = (
        lines
        for blk in raw_dict.get("blocks", []) if blk.get("type") == 0
        for column in _split_parallel_caption_lines(blk.get("lines", []))
        for lines in _split_pre_caption_lines(column) if lines
    )
    for lines in text_blocks:
        line_texts: list[str] = []
        line_rects: list[pymupdf.Rect] = []
        weighted_size = 0.0
        total_chars = 0
        bold_chars = 0
        rect = pymupdf.Rect()

        for line in lines:
            line_rect = pymupdf.Rect(line["bbox"])
            rect |= line_rect
            span_parts: list[str] = []
            for span in line.get("spans", []):
                stxt = str(span.get("text") or "")
                if not stxt:
                    continue
                span_parts.append(stxt)
                n_chars = len(stxt.strip())
                if n_chars > 0:
                    fsize = float(span.get("size") or 10.0)
                    weighted_size += fsize * n_chars
                    total_chars += n_chars
                    size_weights[round(fsize * 2)] += n_chars
                    flags = int(span.get("flags") or 0)
                    fname = str(span.get("font") or "").lower()
                    if (flags & 16) or "bold" in fname or "bx" in fname:
                        bold_chars += n_chars
            joined_line = "".join(span_parts).strip()
            if joined_line:
                line_texts.append(joined_line)
                line_rects.append(line_rect)

        full_text = " ".join(" ".join(line_texts).split()).strip()
        if not full_text:
            continue
        avg_size = (weighted_size / total_chars) if total_chars > 0 else 10.0
        blocks.append(
            _PdfTextBlock(
                block_idx=len(blocks),
                rect=rect,
                text=full_text,
                line_count=len(line_texts),
                avg_font_size=avg_size,
                is_bold=(bold_chars > total_chars * 0.5) if total_chars > 0 else False,
                lines=tuple(line_texts),
                line_rects=tuple(line_rects),
            )
        )

    body_font_size = (size_weights.most_common(1)[0][0] / 2.0) if size_weights else 10.0
    return blocks, body_font_size


def _pdf_display_text(page: pymupdf.Page, clip: pymupdf.Rect | None = None) -> str:
    with PYMUPDF_LOCK:
        if not page.rotation:
            return page.get_text(clip=clip, sort=True).strip()
    # PyMuPDF's sorted text mode can normalize rotation by mutating the page.
    blocks, _ = _extract_page_text_blocks(page, clip=clip)
    lines = [(rect, line) for block in blocks for rect, line in zip(block.line_rects, block.lines, strict=True)]
    lines.sort(key=lambda item: (item[0].y1, item[0].x0))
    return "\n".join(line for _, line in lines)


def _scan_pdf(doc: pymupdf.Document) -> dict[str, Any]:
    with PYMUPDF_LOCK:
        count, outline = len(doc), doc.get_toc(simple=True)
    text, fonts = {}, {}
    for index in range(count):
        with PYMUPDF_LOCK:
            page = doc[index]
        text[index + 1], fonts[index + 1] = _extract_page_text_blocks(page)
    return {"page_count": count, "page_text_blocks": text, "page_body_font": fonts, "outline": outline}


def _probable_pdf_caption_head(text: str) -> tuple[re.Match[str], Literal["figure", "table"], bool] | None:
    """Find a caption prefix, excluding prose references such as 'Figure 2 shows...'."""
    if (head := _match_pdf_caption_head(text)) and (
        head[0][3] or _has_caption_context(text[head[0].end():].strip(), is_zh=head[2])
    ):
        return head
    return None


def _maybe_extend_wrapped_caption(
    start_idx: int,
    page_blocks: list[_PdfTextBlock],
    html_body: str,
) -> tuple[pymupdf.Rect, str, tuple[int, ...]]:
    """Merge immediately following continuation block(s) if PyMuPDF split a multi-line caption."""
    base = page_blocks[start_idx]
    merged_rect = pymupdf.Rect(base.rect)
    merged_text = base.text
    indices = [base.block_idx]

    base_score, _ = _caption_overlap_score(html_body, base.text)
    sorted_others = sorted(page_blocks, key=lambda b: (b.rect.y0, b.rect.x0))

    for cand in sorted_others:
        if cand.block_idx in indices:
            continue
        gap_y = cand.rect.y0 - merged_rect.y1
        if gap_y < -2.0 or gap_y > 5.0:
            continue
        # Must sit in the same horizontal column and NOT start a new caption/heading
        horiz_overlap = min(merged_rect.x1, cand.rect.x1) - max(merged_rect.x0, cand.rect.x0)
        if horiz_overlap < min(merged_rect.width, cand.rect.width) * 0.45:
            continue
        if _match_pdf_caption_head(cand.text) is not None or _SECTION_HEADING_RE.match(cand.text):
            continue
        if abs(cand.avg_font_size - base.avg_font_size) > 1.2:
            continue

        new_text = f"{merged_text} {cand.text}".strip()
        new_score, _ = _caption_overlap_score(html_body, new_text)
        if new_score > base_score + 0.04:
            merged_rect |= cand.rect
            merged_text = new_text
            indices.append(cand.block_idx)
            base_score = new_score

    return merged_rect, merged_text, tuple(indices)


def _match_all_captions_in_pdf(
    targets: list[_VisualTarget],
    page_text_blocks: dict[int, list[_PdfTextBlock]],
) -> dict[int, _MatchedPdfCaption]:
    """Match each HTML visual target (numbered EN/ZH or unnumbered DOM caption) to its PDF caption."""
    candidates: list[tuple[float, int, _MatchedPdfCaption]] = []
    numbered_candidates = [
        (page_no, p_blocks, i, head)
        for page_no, p_blocks in page_text_blocks.items()
        for i, blk in enumerate(p_blocks)
        if (head := _match_pdf_caption_head(blk.text))
    ]

    for target in targets:
        html_toks = set(_tokenize_text(target.caption_body))
        html_norm = " ".join(target.caption_body.lower().split())
        html_compact = "".join(ch for ch in html_norm if ch.isalnum())

        if target.is_unnumbered:
            if not html_toks:
                continue
            for page_no, p_blocks in page_text_blocks.items():
                for i, blk in enumerate(p_blocks):
                    if _is_caption_like_block(blk) or _SECTION_HEADING_RE.match(blk.text):
                        continue
                    rect, full_txt, idx_tuple = _maybe_extend_wrapped_caption(
                        i, p_blocks, target.caption_body
                    )
                    pdf_norm = " ".join(full_txt.lower().split())
                    pdf_toks = set(_tokenize_text(full_txt))
                    if not pdf_toks:
                        continue
                    shared = len(html_toks & pdf_toks)
                    recall = shared / len(html_toks)
                    precision = shared / len(pdf_toks)
                    f1 = (2.0 * recall * precision / (recall + precision)) if (recall + precision) > 0 else 0.0
                    exact_match = bool(html_norm and pdf_norm == html_norm)
                    if not exact_match and (f1 < 0.70 or shared < min(3, len(html_toks))):
                        continue
                    score = (2.8 if exact_match else f1 * 2.5) + (0.1 if blk.is_bold else 0.0)
                    candidates.append(
                        (
                            score,
                            target.block_index,
                            _MatchedPdfCaption(
                                page_no=page_no,
                                rect=rect,
                                text=full_txt,
                                block_indices=idx_tuple,
                                score=score,
                                kind=target.kind,
                            ),
                        )
                    )
            continue

        for page_no, p_blocks, i, (head, kind, is_zh) in numbered_candidates:
            if kind != target.kind or head[2].lower() != target.number.lower():
                continue
            has_delim = bool(head[3])
            rect, full_txt, idx_tuple = _maybe_extend_wrapped_caption(i, p_blocks, target.caption_body)
            pdf_body = full_txt[head.end():]
            pdf_toks = set(_tokenize_text(pdf_body))
            # PDF fonts can omit between-word spaces. Require the same opening and
            # corroborate it with the rest of the caption when textual cues are weak.
            pdf_compact = "".join(ch for ch in pdf_body.lower() if ch.isalnum())
            prefix_length = min(32, len(html_compact), len(pdf_compact))
            same_opening = prefix_length >= 16 and html_compact[:prefix_length] == pdf_compact[:prefix_length]
            if not has_delim and not _has_caption_context(pdf_body.strip(), is_zh=is_zh) and not same_opening:
                continue
            if not html_toks:
                if not has_delim and len(pdf_toks) > 4:
                    continue
                overlap_score = 1.0 if len(pdf_toks) <= 4 else 0.4
            else:
                if not pdf_toks:
                    continue
                shared = len(html_toks & pdf_toks)
                f1 = 2.0 * shared / (len(html_toks) + len(pdf_toks))
                overlap_score = max(f1, 0.85 * shared / min(len(html_toks), len(pdf_toks)))
                if same_opening and (
                    html_compact.startswith(pdf_compact) or pdf_compact.startswith(html_compact)
                ):
                    overlap_score = 1.0
                min_req = (0.40 if has_delim else 0.58) if len(html_toks) >= 4 else (0.25 if has_delim else 0.45)
                if overlap_score < min_req:
                    continue
            score = overlap_score * 3.0 + (0.6 if has_delim else 0.0) + (0.15 if p_blocks[i].is_bold else 0.0)
            candidates.append((score, target.block_index, _MatchedPdfCaption(page_no, rect, full_txt, idx_tuple, score, kind)))

    # Greedy unique assignment by highest score
    assigned: dict[int, _MatchedPdfCaption] = {}
    claimed_pdf_blocks: set[tuple[int, int]] = set()

    def assign(matches: list[tuple[float, int, _MatchedPdfCaption]]) -> None:
        for _, target_bidx, match in sorted(matches, key=lambda item: item[0], reverse=True):
            keys = {(match.page_no, bidx) for bidx in match.block_indices}
            if target_bidx not in assigned and not keys & claimed_pdf_blocks:
                assigned[target_bidx] = match
                claimed_pdf_blocks.update(keys)

    assign(candidates)
    # LaTeXML can consume a figure counter for a subpanel. Prefer exact numbers first, then
    # recover only unambiguous, high-overlap captions of the same kind from unclaimed blocks.
    fallback: list[tuple[float, int, _MatchedPdfCaption]] = []
    for target in targets:
        if target.is_unnumbered or target.block_index in assigned:
            continue
        eligible: list[_MatchedPdfCaption] = []
        for page_no, p_blocks, i, (head, kind, is_zh) in numbered_candidates:
            if kind != target.kind or (page_no, p_blocks[i].block_idx) in claimed_pdf_blocks:
                continue
            if head[2].lower() == target.number.lower():
                continue
            if not head[3] and not _has_caption_context(p_blocks[i].text[head.end():].strip(), is_zh=is_zh):
                continue
            rect, full_txt, idx_tuple = _maybe_extend_wrapped_caption(i, p_blocks, target.caption_body)
            if any((page_no, idx) in claimed_pdf_blocks for idx in idx_tuple):
                continue
            score, shared = _caption_overlap_score(target.caption_body, full_txt[head.end():])
            if score >= 0.72 and shared >= 4:
                eligible.append(_MatchedPdfCaption(page_no, rect, full_txt, idx_tuple, score, kind))
        eligible.sort(key=lambda match: match.score, reverse=True)
        if eligible and (len(eligible) == 1 or eligible[0].score - eligible[1].score >= 0.10):
            best = eligible[0]
            fallback.append((best.score, target.block_index, best))
    assign(fallback)
    return assigned


# ---------------------------------------------------------------------------
# Step 2b: Column-Aware Zone Bounding, Hybrid YOLO + PyMuPDF Ink Snapping
# ---------------------------------------------------------------------------


def _detect_page_two_column(
    page_blocks: list[_PdfTextBlock],
    page_width: float,
    body_font_size: float,
    *,
    page_x0: float = 0.0,
) -> bool:
    """Return True if the page uses a 2-column academic layout (including sparse figure pages)."""
    mid = page_x0 + page_width * 0.5
    left_blocks: list[_PdfTextBlock] = []
    right_blocks: list[_PdfTextBlock] = []
    spanning_body_blocks = 0

    for blk in page_blocks:
        if blk.line_count < 2 or abs(blk.avg_font_size - body_font_size) > 2.2:
            continue
        if blk.rect.width < page_width * 0.20:
            continue
        if blk.rect.x1 <= mid + 10.0:
            left_blocks.append(blk)
        elif blk.rect.x0 >= mid - 10.0:
            right_blocks.append(blk)
        elif blk.rect.x0 < page_x0 + page_width * 0.35 and blk.rect.x1 > page_x0 + page_width * 0.65:
            spanning_body_blocks += 1

    if len(left_blocks) >= 2 and len(right_blocks) >= 2:
        return True
    # Sparse 2-column page (e.g. 1 column of prose + 1 column figure/caption with clean center gutter)
    if len(left_blocks) >= 1 and len(right_blocks) >= 1 and spanning_body_blocks == 0:
        max_left_x1 = max(b.rect.x1 for b in left_blocks)
        min_right_x0 = min(b.rect.x0 for b in right_blocks)
        if min_right_x0 - max_left_x1 >= 8.0:
            return True
    return False


def _caption_visual_band(
    caption: pymupdf.Rect,
    other: pymupdf.Rect,
    graphics: list[pymupdf.Rect],
) -> pymupdf.Rect | None:
    """Find the run of graphics closest to this caption on its side of the page."""
    nearby = []
    for rect in graphics:
        overlap = min(rect.x1, caption.x1) - max(rect.x0, caption.x0)
        other_overlap = min(rect.x1, other.x1) - max(rect.x0, other.x0)
        if overlap >= min(24.0, caption.width * 0.25) and other_overlap <= overlap * 0.25:
            nearby.append(rect)
    above = sorted((r for r in nearby if r.y1 <= caption.y0 + 2), key=lambda r: -r.y1)
    below = sorted((r for r in nearby if r.y0 >= caption.y1 - 2), key=lambda r: r.y0)
    above_gap = caption.y0 - above[0].y1 if above else float("inf")
    below_gap = below[0].y0 - caption.y1 if below else float("inf")
    if min(above_gap, below_gap) > 48.0:
        return None

    is_above = above_gap <= below_gap
    run = above if is_above else below
    band = pymupdf.Rect(run[0])
    for rect in run[1:]:
        gap = band.y0 - rect.y1 if is_above else rect.y0 - band.y1
        if gap > 28.0:
            break
        band |= rect
    return band


def _caption_gutter(
    left_x: float,
    right_x: float,
    ink: list[pymupdf.Rect],
    top: float,
    bottom: float,
) -> float:
    """Find a split between captions, accounting for visuals wider than their captions."""
    left_edge, right_edge = left_x, right_x
    for rect in ink:
        if rect.y0 >= bottom or rect.y1 <= top:
            continue
        if rect.x0 <= left_x < rect.x1 < right_x:
            left_edge = max(left_edge, rect.x1)
        elif left_x < rect.x0 < right_x <= rect.x1:
            right_edge = min(right_edge, rect.x0)
    if left_edge < right_edge:
        return (left_edge + right_edge) / 2
    return (left_x + right_x) / 2


def _resolve_column_bounds(
    cap_rect: pymupdf.Rect,
    page_width: float | pymupdf.Rect,
    is_two_column: bool,
    page_captions: tuple[pymupdf.Rect, ...] = (),
    ink: list[pymupdf.Rect] | None = None,
    *,
    graphics: list[pymupdf.Rect] | None = None,
) -> tuple[float, float]:
    # Width-only callers work in page-local coordinates.
    x0, x1 = (page_width.x0, page_width.x1) if isinstance(page_width, pymupdf.Rect) else (0.0, page_width)
    width = x1 - x0
    left, right = x0, x1
    ink = ink or []
    graphics = ink if graphics is None else graphics
    for other in page_captions:
        if other.x1 >= cap_rect.x0 and cap_rect.x1 >= other.x0:
            continue
        vertical_gap = max(other.y0 - cap_rect.y1, cap_rect.y0 - other.y1)
        cap_band = _caption_visual_band(cap_rect, other, graphics)
        other_band = _caption_visual_band(other, cap_rect, graphics)
        shared_visual_band = (
            cap_band is not None and other_band is not None
            and min(cap_band.y1, other_band.y1) > max(cap_band.y0, other_band.y0)
        )
        # A table caption can sit above its ink while a neighboring figure caption sits below.
        if vertical_gap > 12.0 and not shared_visual_band:
            continue
        top, bottom = min(cap_rect.y0, other.y0), max(cap_rect.y1, other.y1)
        for band in (cap_band, other_band):
            if band is not None:
                top, bottom = min(top, band.y0 - 18.0), max(bottom, band.y1 + 18.0)
        on_left = cap_rect.x1 < other.x0
        left_x, right_x = (cap_rect.x1, other.x0) if on_left else (other.x1, cap_rect.x0)
        left_band, right_band = (cap_band, other_band) if on_left else (other_band, cap_band)
        if left_band is not None and right_band is not None and left_band.x1 < right_band.x0:
            left_x, right_x = left_band.x1, right_band.x0
        gutter = _caption_gutter(left_x, right_x, ink, top, bottom)
        if on_left:
            right = min(right, gutter)
        else:
            left = max(left, gutter)
    if (left, right) != (x0, x1):
        return left, right

    if not is_two_column:
        return x0, x1
    # Full-width float spanning the center gutter
    if cap_rect.x0 < x0 + width * 0.44 and cap_rect.x1 > x0 + width * 0.56:
        return x0, x1
    if cap_rect.x1 <= x0 + width * 0.53:
        return x0, x0 + width * 0.52
    if cap_rect.x0 >= x0 + width * 0.47:
        return x0 + width * 0.48, x1
    return x0, x1


def _horiz_overlap_ratio(a: pymupdf.Rect, col_x0: float, col_x1: float) -> float:
    if a.width <= 0:
        return 0.0
    ov = min(a.x1, col_x1) - max(a.x0, col_x0)
    return max(0.0, ov) / a.width


def _table_column_bounds(
    columns: tuple[float, float], caption: pymupdf.Rect, seed: _VisualSeed | None,
    page: pymupdf.Rect, blocks: list[_PdfTextBlock], table_text_ids: set[int],
) -> tuple[float, float]:
    """A table and its caption can share the page with prose only in their own vertical band."""
    mid = (page.x0 + page.x1) / 2
    if caption.x0 < mid < caption.x1:
        return columns
    band = pymupdf.Rect(caption)
    if seed is not None:
        band |= seed.rect
    else:
        for block in blocks:
            if block.block_idx in table_text_ids and _rect_near(caption, block.rect, pad_x=8.0, pad_y=48.0):
                band |= block.rect
        if band == caption:
            return columns
    neighbors = [
        b.rect for b in blocks if b.line_count >= 2 and b.rect.width >= page.width * 0.15
        and min(b.rect.y1, band.y1) > max(b.rect.y0, band.y0)
    ]
    if band.x0 >= mid:
        left = [r.x1 for r in neighbors if r.x0 < mid and r.x1 <= band.x0 - 4]
        if left:
            return max(columns[0], (max(left) + band.x0) / 2), columns[1]
    if band.x1 <= mid:
        right = [r.x0 for r in neighbors if r.x1 > mid and r.x0 >= band.x1 + 4]
        if right:
            return columns[0], min(columns[1], (min(right) + band.x1) / 2)
    return columns


def _visual_caption_gap(rect: pymupdf.Rect, caption: pymupdf.Rect) -> float:
    overlap = min(rect.x1, caption.x1) - max(rect.x0, caption.x0)
    if overlap < min(rect.width, caption.width) * 0.40:
        return float("inf")
    distance = max(caption.y0 - rect.y1, rect.y0 - caption.y1)
    return max(0.0, distance) if distance >= -1.5 else float("inf")


def _nearby_visual_seed(
    kind: Literal["figure", "table"], cap: pymupdf.Rect, page: pymupdf.Rect,
    columns: tuple[float, float], captions: tuple[pymupdf.Rect, ...],
    yolo_boxes: list[_YoloBox], drawings: list[pymupdf.Rect],
) -> _VisualSeed | None:
    """Bind a confident detection to its caption, using a PDF enclosure when present."""
    candidates: list[tuple[float, float, _VisualSeed]] = []
    for box in yolo_boxes:
        if box.label != kind or box.conf < 0.80 or box.rect.is_empty:
            continue
        proposals = [(box.rect, False)]
        if kind == "figure":
            proposals.extend(
                (frame | box.rect, True) for frame in drawings
                if _rect_containment(box.rect, frame) >= 0.93
                and 1.12 * _rect_area(box.rect) <= _rect_area(frame) <= 5.0 * _rect_area(box.rect)
                and frame.width <= page.width * 0.92 and frame.height <= page.height * 0.90
            )
        for rect, enclosed in proposals:
            if _horiz_overlap_ratio(rect, *columns) < 0.92:
                continue
            distance = _visual_caption_gap(rect, cap)
            if distance > min(48.0, page.height * 0.06):
                continue
            band = rect | cap
            if any(
                _rect_iou(other, cap) < 0.5 and (
                    _rect_containment(other, band) >= 0.5 or _visual_caption_gap(rect, other) + 4.0 < distance
                ) for other in captions
            ):
                continue
            direction = "above" if rect.y1 <= cap.y0 + 1.5 else "below"
            preferred = (direction == "above") == (kind == "figure")
            candidates.append((distance - 2.0 * preferred, -box.conf, _VisualSeed(rect, direction, enclosed)))
    return min(candidates, key=lambda item: item[:2])[2] if candidates else None


def _is_page_chrome(blk: _PdfTextBlock, page_rect: pymupdf.Rect) -> bool:
    # Bottom page numbers / footers or top running headers
    if blk.rect.y0 >= page_rect.y0 + page_rect.height * 0.91 and len(blk.text) <= 80:
        return True
    if blk.rect.y1 <= page_rect.y0 + page_rect.height * 0.06 and len(blk.text) <= 120:
        return True
    # Vertical side-margin watermarks (e.g. rotated arXiv stamp along left edge)
    return (
        (blk.rect.x1 <= page_rect.x0 + page_rect.width * 0.10
         or blk.rect.x0 >= page_rect.x1 - page_rect.width * 0.10)
        and blk.rect.height > blk.rect.width * 2.5
    )


def _is_side_margin_stamp(rect: pymupdf.Rect, page_width: float, *, page_x0: float = 0.0) -> bool:
    """Detect rotated margin stamps like the arXiv left-edge watermark so they never split pages."""
    in_left_margin = rect.x1 <= page_x0 + page_width * 0.12
    in_right_margin = rect.x0 >= page_x0 + page_width * 0.88
    return (in_left_margin or in_right_margin) and rect.height > rect.width * 2.0


def _has_caption_context(rest: str, *, is_zh: bool) -> bool:
    if not rest:
        return True
    if rest.startswith("("):
        panel = re.match(r"\([a-zA-Z0-9]+\)\s*", rest)
        if not panel:
            return False
        rest = rest[panel.end() :]
        if not rest or rest.startswith((":", "：", ".", "．", "-", "–", "—")):
            return True
    if rest.startswith(","):
        return False
    if is_zh:
        return not rest.startswith(_ZH_PROSE_CITATION_PREFIXES)
    first = re.match(r"(?:[a-z]+ly\s+)*([a-z]+)\b", rest, re.IGNORECASE)
    return not first or first[1].lower() not in _PROSE_CITATION_VERBS


def _is_caption_like_block(blk: _PdfTextBlock) -> bool:
    return _probable_pdf_caption_head(blk.text) is not None


_PROSE_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "of",
        "and",
        "in",
        "to",
        "a",
        "is",
        "that",
        "for",
        "with",
        "we",
        "are",
        "as",
        "on",
        "by",
        "from",
        "this",
        "be",
        "an",
        "at",
        "or",
        "it",
        "which",
        "not",
        "can",
        "our",
        "each",
        "all",
        "have",
        "has",
        "was",
        "were",
        "their",
        "into",
        "than",
        "when",
        "more",
        "also",
    }
)


def _is_section_heading(blk: _PdfTextBlock, body_font_size: float) -> bool:
    return bool(
        _SECTION_HEADING_RE.match(blk.text.strip())
        and blk.line_count <= 2
        and blk.avg_font_size >= body_font_size - 0.6
        and (blk.is_bold or blk.avg_font_size >= body_font_size + 0.5)
    )


def _is_body_prose_or_heading(
    blk: _PdfTextBlock,
    *,
    col_width: float,
    body_font_size: float,
    target_plain_tokens: set[str] | None = None,
) -> bool:
    """Deterministic PyMuPDF classifier for body prose paragraphs & section headings."""
    txt = blk.text.strip()
    if not txt:
        return False
    if _SUBLABEL_RE.match(txt) and blk.line_count <= 2:
        return False
    if _TABLE_FOOTNOTE_START_RE.match(txt) and blk.avg_font_size <= body_font_size - 0.4:
        return False

    # Never classify text that clearly belongs to the target figure/table body itself as prose
    if target_plain_tokens:
        blk_toks = set(_tokenize_text(txt))
        if len(blk_toks) >= 3:
            overlap = len(blk_toks & target_plain_tokens) / len(blk_toks)
            if overlap >= 0.45:
                return False

    # Section heading (e.g., "2.1.2 Inference")
    if _is_section_heading(blk, body_font_size):
        return True

    # Guard against tabular numeric rows masquerading as multi-line paragraphs
    all_words = re.findall(r"[A-Za-z0-9.]+", txt)
    if all_words:
        num_tokens = sum(1 for w in all_words if re.fullmatch(r"\d+(?:\.\d+)?%?", w))
        if num_tokens / len(all_words) >= 0.25:
            return False

    # Multi-line body prose paragraph (English or CJK/Unicode prose)
    near_body_font = abs(blk.avg_font_size - body_font_size) <= 1.2
    alpha_words = re.findall(r"[A-Za-z]{2,}", txt)
    stop_ratio = (
        sum(1 for w in alpha_words if w.lower() in _PROSE_STOPWORDS) / max(1, len(alpha_words))
    )
    if (
        near_body_font
        and blk.line_count >= 2
        and blk.rect.width >= col_width * 0.55
        and len(alpha_words) >= 8
        and stop_ratio >= 0.14
    ):
        return True

    cjk_chars = sum(len(r) for r in _CJK_RUN_RE.findall(txt))
    if (
        near_body_font
        and blk.rect.width >= col_width * 0.55
        and (
            (blk.line_count >= 2 and cjk_chars >= 24)
            or (blk.line_count == 1 and cjk_chars >= 18 and txt.endswith(("。", "！", "？", "：")))
        )
    ):
        return True

    non_latin_words = [
        w
        for w in _UNICODE_WORD_RE.findall(txt)
        if len(w) >= 2 and not w.isascii() and any(ch.isalpha() for ch in w)
    ]
    if (
        near_body_font
        and blk.line_count >= 2
        and blk.rect.width >= col_width * 0.55
        and len(non_latin_words) >= 8
    ):
        return True

    # Single-line full-width prose sentence ending with sentence punctuation
    return bool(
        near_body_font
        and blk.line_count == 1
        and blk.rect.width >= col_width * 0.55
        and len(alpha_words) >= 7
        and stop_ratio >= 0.14
        and txt.endswith((".", ":", "?", "!"))
    )


def _collect_barriers(
    *,
    page_rect: pymupdf.Rect,
    page_blocks: list[_PdfTextBlock],
    yolo_boxes: list[_YoloBox],
    own_caption: _MatchedPdfCaption,
    all_page_captions: list[_MatchedPdfCaption],
    col_x0: float,
    col_x1: float,
    body_font_size: float,
    target_plain_tokens: set[str] | None = None,
    table_body_tokens: Counter[str] | None = None,
    table_text_ids: set[int] | None = None,
    visual_seed: _VisualSeed | None = None,
    kind: Literal["figure", "table"] = "figure",
) -> tuple[list[pymupdf.Rect], set[int]]:
    """Collect hard barriers from neighboring visuals, captions, prose, headings, and page chrome.

    Returns `(barrier_rects, barrier_text_block_indices)`.
    """
    barriers: list[pymupdf.Rect] = []
    barrier_bidxs: set[int] = set(own_caption.block_indices)
    col_width = col_x1 - col_x0
    page_w, page_h = page_rect.width, page_rect.height
    column_blocks = [b for b in page_blocks if _horiz_overlap_ratio(b.rect, col_x0, col_x1) >= 0.30]
    heading_rects = [
        b.rect for b in column_blocks if b.line_count <= 2 and _SECTION_HEADING_RE.match(b.text)
    ] if kind == "table" else []

    # 1. Other captions and the visual boxes that belong to them.
    other_captions: dict[str, list[pymupdf.Rect]] = {"figure": [], "table": []}
    for cap in all_page_captions:
        if cap.block_indices == own_caption.block_indices:
            continue
        if _horiz_overlap_ratio(cap.rect, col_x0, col_x1) >= 0.30:
            other_captions[cap.kind].append(cap.rect)
            barriers.append(cap.rect)
        barrier_bidxs.update(cap.block_indices)

    for blk in column_blocks:
        if blk.block_idx not in barrier_bidxs and (head := _probable_pdf_caption_head(blk.text)):
            other_captions[head[1]].append(blk.rect)

    seed = visual_seed.rect if visual_seed is not None else None
    excluded_visual_bidxs: set[int] = set()
    for yb in yolo_boxes:
        rect = yb.rect
        if (
            yb.label not in other_captions or yb.conf < 0.45
            or _horiz_overlap_ratio(rect, col_x0, col_x1) < 0.30
        ):
            continue
        if yb.label != kind:
            opposite_captions = other_captions[yb.label]
            if not opposite_captions:
                continue
            if seed is None:
                # A misclassified figure may need this box as its fallback seed.
                own_gap = _visual_caption_gap(rect, own_caption.rect)
                if not any(_visual_caption_gap(rect, cap) < own_gap for cap in opposite_captions):
                    continue
            elif (
                _rect_iou(rect, seed) >= 0.15
                or _rect_containment(rect, seed) >= 0.50
                or _rect_containment(seed, rect) >= 0.50
            ):
                continue
        else:
            if seed is None or _rect_iou(rect, seed) >= 0.10:
                continue
            # A neighboring panel stays mergeable unless a different caption owns it.
            own_gap = _visual_caption_gap(rect, own_caption.rect)
            if not any(
                (seed.y1 <= rect.y0 and rect.y1 <= cap.y0 or cap.y1 <= rect.y0 and rect.y1 <= seed.y0)
                and _visual_caption_gap(rect, cap) < own_gap
                for cap in other_captions[kind]
            ):
                continue
        barriers.append(rect)
        excluded_visual_bidxs.update(
            blk.block_idx for blk in page_blocks if _rect_containment(blk.rect, rect) >= 0.50
        )
    # Matching table tokens can also occur in a neighboring figure's legend.
    barrier_bidxs.update(excluded_visual_bidxs)

    # Active YOLO visual boxes so we don't misclassify figure/table internal text as prose barriers
    visual_yolo = [
        y
        for y in yolo_boxes
        if y.label in {"figure", "table", "table_footnote"}
        and y.conf >= 0.30
        and _horiz_overlap_ratio(y.rect, col_x0, col_x1) >= 0.35
    ]
    # Layout detectors often put a chart's heading and subtitle above their figure box.
    # Use the native text block so a title split into separate YOLO boxes stays with the panel.
    panel_labels = [
        blk for blk in column_blocks
        if blk.block_idx not in barrier_bidxs
        and not _SECTION_HEADING_RE.match(blk.text)
        and (
            (blk.rect.width < col_width * 0.55 and any(
                vy.label == "figure"
                and 0 <= vy.rect.y0 - blk.rect.y1 <= 18.0
                and _horiz_overlap_ratio(blk.rect, vy.rect.x0, vy.rect.x1) >= 0.80
                for vy in visual_yolo
            ))
            or (
                kind == "figure" and visual_seed is not None and _SUBLABEL_RE.match(blk.text)
                and _rect_near(visual_seed.rect, blk.rect, pad_x=12.0, pad_y=22.0)
            )
        )
    ]
    panel_label_indices = {blk.block_idx for blk in panel_labels}
    table_text_blocks = [blk for blk in column_blocks if blk.block_idx not in barrier_bidxs] if table_body_tokens else []
    table_lines = [
        (rect, _table_text_tokens(text))
        for blk in table_text_blocks
        for rect, text in (zip(blk.line_rects, blk.lines, strict=True) if blk.line_rects else [(blk.rect, blk.text)])
    ]
    table_content = {
        blk.block_idx: blk.rect for blk in table_text_blocks
        if blk.block_idx in (table_text_ids or ())
    }
    table_rows = list(table_content.values())

    def between_table_rows(rect: pymupdf.Rect) -> bool:
        # PDF formula glyphs and short labels may have no direct token match.
        if rect.y1 <= own_caption.rect.y0:
            rows = [r for r in table_rows if r.y1 <= own_caption.rect.y0]
        else:
            rows = [r for r in table_rows if r.y0 >= own_caption.rect.y1]
        before = [r for r in rows if -2.0 <= rect.y0 - r.y1 <= 36.0]
        after = [r for r in rows if -2.0 <= r.y0 - rect.y1 <= 36.0]
        return bool(before and after and _horiz_overlap_ratio(
            rect, min(r.x0 for r in rows), max(r.x1 for r in rows),
        ) >= 0.90)

    def inside_visual(rect: pymupdf.Rect) -> bool:
        if visual_seed is None or not (visual_seed.enclosed or kind == "table"):
            return False
        seed = visual_seed.rect
        return seed.y0 <= rect.y0 and rect.y1 <= seed.y1 and _horiz_overlap_ratio(rect, seed.x0, seed.x1) >= 0.90

    # 2. YOLO structural barriers (plain text, title, isolate_formula, header/footer abandon, real other captions)
    yolo_text_barriers: list[pymupdf.Rect] = []
    for yb in yolo_boxes:
        if _horiz_overlap_ratio(yb.rect, col_x0, col_x1) < 0.30:
            continue
        if _rect_containment(yb.rect, own_caption.rect) >= 0.60 or _rect_iou(yb.rect, own_caption.rect) >= 0.50:
            continue
        if yb.label in {"plain text", "title", "isolate_formula"} and yb.conf >= 0.55:
            if yb.label == "title" and any(
                max(_rect_containment(rect, yb.rect), _rect_containment(yb.rect, rect)) >= 0.45
                for rect in heading_rects
            ):
                yolo_text_barriers.append(yb.rect)
                continue
            # Skip if heavily overlapping a detected figure/table/table_footnote
            if inside_visual(yb.rect) or any(_rect_containment(yb.rect, vy.rect) >= 0.45 for vy in visual_yolo):
                continue
            if yb.label != "isolate_formula" and any(
                _rect_containment(yb.rect, blk.rect) >= 0.55 for blk in panel_labels
            ):
                continue
            if table_body_tokens:
                box_tokens = Counter(
                    token for rect, tokens in table_lines
                    if _rect_containment(rect, yb.rect) >= 0.45
                    for token in tokens
                )
                if (
                    any(_rect_containment(yb.rect, rect) >= 0.55 for rect in table_rows)
                    or _matches_table_text(box_tokens, table_body_tokens)
                    or (
                        (yb.label == "isolate_formula" or 0 < box_tokens.total() <= 2
                         and box_tokens <= table_body_tokens)
                        and between_table_rows(yb.rect)
                    )
                ):
                    continue
            yolo_text_barriers.append(yb.rect)
        elif yb.label == "abandon" and yb.conf >= 0.35:
            # Ignore vertical side-margin watermarks (e.g., arXiv left-edge stamp); only keep horizontal header/footer
            if _is_side_margin_stamp(yb.rect, page_w, page_x0=page_rect.x0):
                continue
            if yb.rect.y1 <= page_rect.y0 + page_h * 0.14 or yb.rect.y0 >= page_rect.y1 - page_h * 0.12:
                barriers.append(yb.rect)
        elif (
            yb.label in {"figure_caption", "table_caption"}
            and yb.conf >= 0.45
            and _rect_iou(yb.rect, own_caption.rect) < 0.25
        ):
            # Only treat YOLO caption box as a barrier if its underlying text is a real Figure/Table caption
            # (never sub-panel labels like "(a) Planning: ..." that YOLO occasionally tags as figure_caption!)
            overlapping_txt = [
                b for b in page_blocks if _rect_containment(b.rect, yb.rect) >= 0.45
            ]
            if any(_is_caption_like_block(b) for b in overlapping_txt):
                barriers.append(yb.rect)
    barriers.extend(yolo_text_barriers)

    # 3. PyMuPDF text-block barriers (page chrome, other captions, body prose/headings)
    for blk in column_blocks:
        if blk.block_idx in own_caption.block_indices or blk.block_idx in excluded_visual_bidxs:
            continue

        if _is_page_chrome(blk, page_rect):
            # Side-margin watermarks are marked as non-content (barrier_bidxs) so they never snap into figures,
            # but only top/bottom horizontal headers/footers act as vertical flow barriers!
            if not _is_side_margin_stamp(blk.rect, page_w, page_x0=page_rect.x0):
                barriers.append(blk.rect)
            barrier_bidxs.add(blk.block_idx)
            continue

        if _is_caption_like_block(blk) or (kind == "table" and _is_section_heading(blk, body_font_size)):
            barriers.append(blk.rect)
            barrier_bidxs.add(blk.block_idx)
            continue

        # A loose model box must never override native multi-line prose across the column.
        if inside_visual(blk.rect) or (blk.block_idx in panel_label_indices and _SUBLABEL_RE.match(blk.text)):
            continue
        if blk.block_idx in table_content:
            continue
        full_width_prose = (
            blk.line_count >= 2 and blk.rect.width >= col_width * 0.70
            and _is_body_prose_or_heading(blk, col_width=col_width, body_font_size=body_font_size)
        )
        if not full_width_prose and (
            blk.block_idx in panel_label_indices
            or any(_rect_containment(blk.rect, vy.rect) >= 0.45 for vy in visual_yolo)
        ):
            continue

        in_yolo_barrier = any(_rect_containment(blk.rect, rect) >= 0.55 for rect in yolo_text_barriers)
        if full_width_prose or in_yolo_barrier or _is_body_prose_or_heading(
            blk,
            col_width=col_width,
            body_font_size=body_font_size,
            target_plain_tokens=target_plain_tokens,
        ):
            if kind == "table" and col_width < page_w and blk.line_rects:
                # A wrapped paragraph can start beside the table and resume below it.
                barriers.extend(r for r in blk.line_rects if _horiz_overlap_ratio(r, col_x0, col_x1) >= 0.30)
            else:
                barriers.append(blk.rect)
            barrier_bidxs.add(blk.block_idx)

    return barriers, barrier_bidxs


def _compute_safe_zones(
    cap_rect: pymupdf.Rect,
    barriers: list[pymupdf.Rect],
    page_rect: pymupdf.Rect,
    col_x0: float,
    col_x1: float,
    *,
    kind: Literal["figure", "table"] = "figure",
    drawings: list[pymupdf.Rect] | None = None,
) -> tuple[pymupdf.Rect, pymupdf.Rect]:
    """Compute `(above_zone, below_zone)` strictly bounded by nearest barriers and `cap_rect`."""
    top_y = float(page_rect.y0) + 2.0
    bot_y = float(page_rect.y1) - 2.0

    for br in barriers:
        if br.y1 <= cap_rect.y0 + 2.0:
            top_y = max(top_y, br.y1 + 1.0)
        elif br.y0 >= cap_rect.y1 - 2.0:
            bot_y = min(bot_y, br.y0 - 1.0)

    above_y1 = max(top_y, cap_rect.y0 - 0.5)
    below_y0 = min(bot_y, cap_rect.y1 + 0.1)

    # Preserve tight booktabs `\toprule` right beneath table captions (e.g., math subscript captions
    # whose PyMuPDF descent bbox extends within 0.4pt of the top rule).
    if kind == "table" and drawings:
        top_rules = [
            r
            for r in drawings
            if r.width >= 60.0
            and r.height <= 3.0
            and _horiz_overlap_ratio(r, col_x0, col_x1) >= 0.40
            and (cap_rect.y1 - 0.5) <= r.y0 <= (cap_rect.y1 + 6.0)
        ]
        if top_rules:
            nearest_rule_y = min(r.y0 for r in top_rules)
            below_y0 = min(below_y0, max(cap_rect.y1 - 0.5, nearest_rule_y - 0.6))

    above_zone = pymupdf.Rect(col_x0, top_y, col_x1, above_y1)
    below_zone = pymupdf.Rect(col_x0, below_y0, col_x1, bot_y)
    return above_zone, below_zone


def _table_rules_precede_caption(
    caption: pymupdf.Rect, above: pymupdf.Rect, below: pymupdf.Rect, drawings: list[pymupdf.Rect],
) -> bool:
    """Prefer the closer ruled table when no confirmed layout box supplies the side."""
    above_gap = below_gap = float("inf")
    for rule in drawings:
        if rule.height > 3.0 or rule.width < max(40.0, caption.width * 0.25):
            continue
        overlap = min(rule.x1, caption.x1) - max(rule.x0, caption.x0)
        if overlap < min(rule.width, caption.width) * 0.40:
            continue
        if _rect_containment(rule, above) >= 0.50:
            above_gap = min(above_gap, max(0.0, caption.y0 - rule.y1))
        if _rect_containment(rule, below) >= 0.50:
            below_gap = min(below_gap, max(0.0, rule.y0 - caption.y1))
    return above_gap <= 35.0 and above_gap + 3.0 < below_gap


def _visible_drawing_rects(page: pymupdf.Page) -> list[pymupdf.Rect]:
    pw, ph = float(page.rect.width), float(page.rect.height)
    rotation = page.rotation_matrix
    rects: list[pymupdf.Rect] = []
    for d in page.get_drawings():
        if d.get("fill") is None and d.get("color") is None:
            continue
        r = d.get("rect")
        if r is None:
            continue
        rx0, ry0, rx1, ry1 = float(r.x0), float(r.y0), float(r.x1), float(r.y1)
        if rx1 < rx0:
            rx0, rx1 = rx1, rx0
        if ry1 < ry0:
            ry0, ry1 = ry1, ry0
        # Reject degenerate zero-area points while preserving zero-thickness horizontal/vertical rules!
        if (rx1 - rx0) < 0.5 and (ry1 - ry0) < 0.5:
            continue
        # Expand thin/zero-thickness strokes BEFORE constructing Rect / checking is_empty
        if (ry1 - ry0) < 1.5:
            mid_y = (ry0 + ry1) * 0.5
            ry0, ry1 = mid_y - 0.75, mid_y + 0.75
        if (rx1 - rx0) < 1.5:
            mid_x = (rx0 + rx1) * 0.5
            rx0, rx1 = mid_x - 0.75, mid_x + 0.75
        rect = pymupdf.Rect(rx0, ry0, rx1, ry1) * rotation
        if rect.is_empty:
            continue
        # Skip page-wide background fills
        if rect.width > pw * 0.92 and rect.height > ph * 0.92:
            continue
        rects.append(rect)
    return rects


def _visible_image_rects(page: pymupdf.Page) -> list[pymupdf.Rect]:
    pw, ph = float(page.rect.width), float(page.rect.height)
    rotation = page.rotation_matrix
    rects: list[pymupdf.Rect] = []
    for info in page.get_image_info(xrefs=False):
        bbox = info.get("bbox")
        if not bbox:
            continue
        rect = pymupdf.Rect(bbox) * rotation
        if rect.is_empty or rect.width < 4.0 or rect.height < 4.0:
            continue
        if rect.width > pw * 0.95 and rect.height > ph * 0.95:
            continue
        rects.append(rect)
    return rects


def _rect_near(a: pymupdf.Rect, b: pymupdf.Rect, pad_x: float, pad_y: float) -> bool:
    expanded = pymupdf.Rect(a.x0 - pad_x, a.y0 - pad_y, a.x1 + pad_x, a.y1 + pad_y)
    return not (expanded & b).is_empty


def _is_large_raster(rect: pymupdf.Rect) -> bool:
    return rect.height >= 60.0 or _rect_area(rect) >= 6000.0


def _snap_crop_with_pymupdf(
    seed_rect: pymupdf.Rect,
    *,
    kind: Literal["figure", "table"],
    safe_zone: pymupdf.Rect,
    drawings: list[pymupdf.Rect],
    images: list[pymupdf.Rect],
    non_barrier_texts: list[_PdfTextBlock],
    table_text_ids: set[int] | None = None,
) -> pymupdf.Rect:
    """Refine `seed_rect` by snapping to overlapping/tightly-adjacent ink inside `safe_zone`."""
    crop = seed_rect & safe_zone
    if crop.is_empty:
        return crop

    zone_drawings = [r for r in drawings if _rect_containment(r, safe_zone) >= 0.50]
    zone_images = [
        r for r in images
        if _rect_containment(r, safe_zone) >= 0.50
        and (kind != "table" or not _is_large_raster(r) or _rect_containment(r, seed_rect) >= 0.10)
    ]
    zone_texts = [t for t in non_barrier_texts if _rect_containment(t.rect, safe_zone) >= 0.50]

    for _ in range(3):
        prev = pymupdf.Rect(crop)
        for dr in zone_drawings:
            if _rect_near(crop, dr, pad_x=20.0, pad_y=14.0):
                crop |= dr
        for ir in zone_images:
            if _rect_near(crop, ir, pad_x=20.0, pad_y=14.0):
                crop |= ir
        for tb in zone_texts:
            pad_y = 18.0 if kind == "figure" else 8.0
            pad_x = 28.0 if kind == "figure" else 16.0
            if tb.block_idx in (table_text_ids or ()):
                pad_y = 28.0
            if kind == "figure" and _SUBLABEL_RE.match(tb.text):
                # Sub-panel headings like "(a) Planning..." often sit 6-24pt above their panel
                pad_y = 26.0
            if _rect_near(crop, tb.rect, pad_x=pad_x, pad_y=pad_y):
                crop |= tb.rect
        crop &= safe_zone
        if (
            abs(crop.x0 - prev.x0) < 0.5
            and abs(crop.y0 - prev.y0) < 0.5
            and abs(crop.x1 - prev.x1) < 0.5
            and abs(crop.y1 - prev.y1) < 0.5
        ):
            break

    return crop & safe_zone


def _attach_table_footnotes(
    table_rect: pymupdf.Rect,
    *,
    safe_zone: pymupdf.Rect,
    yolo_boxes: list[_YoloBox],
    page_blocks: list[_PdfTextBlock],
    barrier_bidxs: set[int],
    html_table_plain: str,
    body_font_size: float,
) -> pymupdf.Rect:
    """Extend a table crop to include directly adjacent `table_footnote` blocks when verified."""
    crop = pymupdf.Rect(table_rect)
    html_toks = set(_tokenize_text(html_table_plain))

    # 1. Explicit YOLO `table_footnote` detections sitting directly beneath the table
    for yb in sorted(yolo_boxes, key=lambda b: b.rect.y0):
        if yb.label != "table_footnote" or yb.conf < 0.40:
            continue
        if _rect_containment(yb.rect, safe_zone) < 0.50:
            continue
        gap = yb.rect.y0 - crop.y1
        if -4.0 <= gap <= 18.0:
            # Verify horizontal alignment
            ov = min(crop.x1, yb.rect.x1) - max(crop.x0, yb.rect.x0)
            if ov >= min(crop.width, yb.rect.width) * 0.40:
                crop |= yb.rect

    # 2. PyMuPDF footnote blocks right underneath matching table `en_plain` (also works without YOLO)
    for tb in sorted(page_blocks, key=lambda b: b.rect.y0):
        if tb.block_idx in barrier_bidxs:
            continue
        if _rect_containment(tb.rect, safe_zone) < 0.60:
            continue
        gap = tb.rect.y0 - crop.y1
        if gap < -2.0 or gap > 16.0:
            continue
        ov = min(crop.x1, tb.rect.x1) - max(crop.x0, tb.rect.x0)
        if ov < min(crop.width, tb.rect.width) * 0.40:
            continue

        tb_toks = set(_tokenize_text(tb.text))
        overlap_ratio = (len(tb_toks & html_toks) / max(1, len(tb_toks))) if tb_toks else 0.0
        is_fn_style = _TABLE_FOOTNOTE_START_RE.match(tb.text) or (
            tb.avg_font_size <= body_font_size - 0.6
        )
        if overlap_ratio >= 0.35 or (is_fn_style and overlap_ratio >= 0.18):
            crop |= tb.rect

    return crop & safe_zone


def _pure_pymupdf_zone_crop(
    *,
    kind: Literal["figure", "table"],
    cap_rect: pymupdf.Rect,
    direction: Literal["above", "below"],
    safe_zone: pymupdf.Rect,
    drawings: list[pymupdf.Rect],
    images: list[pymupdf.Rect],
    non_barrier_texts: list[_PdfTextBlock],
    table_text_ids: set[int] | None = None,
) -> pymupdf.Rect | None:
    """Deterministic pure-PyMuPDF geometry crop inside `safe_zone` when YOLO misses or is absent."""
    if safe_zone.height < 8.0 or safe_zone.width < 30.0:
        return None

    pad_y = 28.0 if kind == "figure" else 16.0
    primitives = [(r, pad_y) for r in (*drawings, *images) if _rect_containment(r, safe_zone) >= 0.50]
    primitives.extend(
        (t.rect, 28.0 if t.block_idx in (table_text_ids or ()) else pad_y)
        for t in non_barrier_texts if _rect_containment(t.rect, safe_zone) >= 0.50
    )

    if not primitives:
        return None

    # Seed with elements adjacent to the caption (within 42pt)
    seeds: list[pymupdf.Rect] = []
    for pr, _ in primitives:
        dist = (cap_rect.y0 - pr.y1) if direction == "above" else (pr.y0 - cap_rect.y1)
        if -4.0 <= dist <= 48.0:
            seeds.append(pr)

    if not seeds:
        # Take the closest primitive in the safe zone if slightly further away (up to 90pt)
        if direction == "above":
            closest = max(primitives, key=lambda item: item[0].y1)[0]
            if cap_rect.y0 - closest.y1 <= 90.0:
                seeds.append(closest)
        else:
            closest = min(primitives, key=lambda item: item[0].y0)[0]
            if closest.y0 - cap_rect.y1 <= 90.0:
                seeds.append(closest)

    if not seeds:
        return None

    if kind == "table":
        large_images = {r for r in images if _is_large_raster(r)}
        if large_images:
            # With no detector seed, let the closest ink anchor the table. Keep
            # raster-only tables eligible while excluding adjacent large images.
            nearest = max(seeds, key=lambda r: r.y1) if direction == "above" else min(seeds, key=lambda r: r.y0)
            anchor = pymupdf.Rect(nearest)
            if nearest not in large_images:
                for rect in seeds:
                    if rect not in large_images:
                        anchor |= rect
            excluded = {r for r in large_images if _rect_containment(r, anchor) < 0.10}
            seeds = [r for r in seeds if r not in excluded]
            primitives = [(r, gap) for r, gap in primitives if r not in excluded]

    cluster = pymupdf.Rect(seeds[0])
    for s in seeds[1:]:
        cluster |= s

    # Iteratively grow connected cluster inside `safe_zone`
    pad_x = 36.0
    for _ in range(10):
        grew = False
        for pr, gap in primitives:
            if _rect_containment(pr, cluster) >= 0.99:
                continue
            if _rect_near(cluster, pr, pad_x=pad_x, pad_y=gap):
                cluster |= pr
                grew = True
        if not grew:
            break

    cluster &= safe_zone
    if cluster.width < 20.0 or cluster.height < 8.0:
        return None
    if cluster.height < 18.0 and not _clip_has_pdf_visual_content(cluster, drawings, images):
        return None
    return cluster


def _clear_crop_text_edges(
    crop: pymupdf.Rect,
    seed: pymupdf.Rect,
    safe_zone: pymupdf.Rect,
    page_blocks: list[_PdfTextBlock],
    barrier_bidxs: set[int],
    *,
    kind: Literal["figure", "table"],
) -> pymupdf.Rect:
    """Keep whole label lines inside the crop and whole barrier lines outside it."""
    lines = [
        (rect, text, block.block_idx in barrier_bidxs)
        for block in page_blocks
        for rect, text in (zip(block.line_rects, block.lines, strict=True) if block.line_rects else [(block.rect, block.text)])
        if _horiz_overlap_ratio(rect, safe_zone.x0, safe_zone.x1) > 0
    ]
    limit = pymupdf.Rect(safe_zone)
    initial = pymupdf.Rect(crop)
    tolerance = 1.5
    clearance = 2.0

    if kind == "figure":
        labels = [
            rect for rect, text, barrier in lines
            if not barrier and rect in limit and _SUBLABEL_RE.match(_normalize_subcaption_label(text))
        ]
        included = [
            rect for rect in labels
            if rect.intersects(crop) or (
                rect.y1 >= seed.y1 and rect.y0 <= seed.y1 + 14.0
                and _horiz_overlap_ratio(rect, crop.x0, crop.x1) > 0
            )
        ]
        for rect in labels:
            if any(
                min(rect.y1, other.y1) - max(rect.y0, other.y0) >= 0.5 * min(rect.height, other.height)
                for other in included
            ):
                crop |= pymupdf.Rect(rect.x0, rect.y0 - clearance, rect.x1, rect.y1 + clearance)
        crop &= limit

    while not crop.is_empty:
        previous = pymupdf.Rect(crop)
        # Tighten the limit first. It can only shrink, so clearing nearby labels
        # cannot repeatedly reintroduce a line that a barrier forced us to exclude.
        for rect, _, barrier in lines:
            if not _horiz_overlap_ratio(rect, crop.x0, crop.x1) or (not barrier and rect in limit):
                continue
            # Check the swept edge as well as the current one: snapping a label
            # may have moved the edge past an entire line of barrier text.
            if rect.y0 - tolerance <= max(initial.y0, crop.y0) and crop.y0 < rect.y1 + 1.0:
                limit.y0 = max(limit.y0, rect.y1 + 1.0)
            if rect.y0 - 1.0 < crop.y1 and min(initial.y1, crop.y1) <= rect.y1 + tolerance:
                limit.y1 = min(limit.y1, rect.y0 - 1.0)
        crop &= limit
        if crop.is_empty:
            break

        for rect, _, barrier in lines:
            if barrier or rect not in limit or not _horiz_overlap_ratio(rect, crop.x0, crop.x1):
                continue
            if any(rect.y0 - tolerance <= y <= rect.y1 + tolerance for y in (crop.y0, crop.y1)):
                crop |= pymupdf.Rect(rect.x0, rect.y0 - clearance, rect.x1, rect.y1 + clearance)
        crop &= limit
        if crop == previous:
            break
    return crop


def _find_crop_rect_in_zone(
    *,
    kind: Literal["figure", "table"],
    cap_rect: pymupdf.Rect,
    direction: Literal["above", "below"],
    safe_zone: pymupdf.Rect,
    yolo_boxes: list[_YoloBox],
    page_blocks: list[_PdfTextBlock],
    barrier_bidxs: set[int],
    drawings: list[pymupdf.Rect],
    images: list[pymupdf.Rect],
    html_plain: str,
    body_font_size: float,
    visual_seed: pymupdf.Rect | None = None,
    table_text_ids: set[int] | None = None,
) -> pymupdf.Rect | None:
    if kind == "figure" and direction == "above":
        safe_zone = pymupdf.Rect(safe_zone)
        safe_zone.y1 = min(safe_zone.y1, cap_rect.y0 - 0.8)
    if safe_zone.height < 8.0 or safe_zone.width < 30.0:
        return None

    non_barrier_texts = [tb for tb in page_blocks if tb.block_idx not in barrier_bidxs]

    # 1. Try DocLayout-YOLO detections inside `safe_zone`
    target_label = "figure" if kind == "figure" else "table"
    zone_yolo = [
        yb
        for yb in yolo_boxes
        if yb.label == target_label
        and yb.conf >= 0.25
        and _rect_containment(yb.rect, safe_zone) >= 0.45
    ]

    # Occasionally YOLO classifies a schematic diagram table-like grid as the opposite class
    if not zone_yolo and kind == "figure":
        zone_yolo = [
            yb
            for yb in yolo_boxes
            if yb.label == "table"
            and yb.conf >= 0.45
            and _rect_containment(yb.rect, safe_zone) >= 0.55
        ]

    seed_rect: pymupdf.Rect | None = None
    anchored = visual_seed is not None and _rect_containment(visual_seed, safe_zone) >= 0.45
    if anchored:
        zone_yolo.insert(0, _YoloBox(target_label, 1.0, visual_seed))
    if zone_yolo:
        if kind == "figure":
            # Anchor on figure box(es) closest to caption, then selectively merge sibling panels
            # (side-by-side Fig 13 or tightly stacked Fig 20) without merging unrelated distant boxes!
            def _fig_dist_to_cap(box: _YoloBox) -> tuple[float, float]:
                v_dist = (
                    abs(cap_rect.y0 - box.rect.y1)
                    if direction == "above"
                    else abs(box.rect.y0 - cap_rect.y1)
                )
                h_ov = max(0.0, min(cap_rect.x1, box.rect.x1) - max(cap_rect.x0, box.rect.x0))
                h_penalty = 0.0 if h_ov > 0 else 200.0
                return (v_dist + h_penalty, -box.conf)

            if not anchored:
                zone_yolo.sort(key=_fig_dist_to_cap)
            seed_rect = pymupdf.Rect(zone_yolo[0].rect)
            merged_idxs = {0}
            for _ in range(len(zone_yolo)):
                grew = False
                for idx, yb in enumerate(zone_yolo):
                    if idx in merged_idxs:
                        continue
                    r = yb.rect
                    # Side-by-side panels in same vertical band (e.g. Fig 13 a/b)
                    v_ov = min(seed_rect.y1, r.y1) - max(seed_rect.y0, r.y0)
                    v_ratio = v_ov / max(1.0, min(seed_rect.height, r.height))
                    h_gap = max(0.0, max(r.x0 - seed_rect.x1, seed_rect.x0 - r.x1))
                    # Vertically stacked panels in same figure (e.g. Fig 20 a/b, gap ~35pt)
                    h_ov = min(seed_rect.x1, r.x1) - max(seed_rect.x0, r.x0)
                    h_ratio = h_ov / max(1.0, min(seed_rect.width, r.width))
                    v_gap = max(0.0, max(r.y0 - seed_rect.y1, seed_rect.y0 - r.y1))

                    is_side_by_side = v_ratio >= 0.35 and h_gap <= 50.0
                    is_stacked = h_ratio >= 0.50 and v_gap <= 55.0
                    if is_side_by_side or is_stacked:
                        seed_rect |= r
                        merged_idxs.add(idx)
                        grew = True
                if not grew:
                    break
        else:
            # For tables, start from the box closest to the caption and merge contiguous segments
            if not anchored:
                zone_yolo.sort(key=lambda b: b.rect.y0 if direction == "below" else -b.rect.y1)
            seed_rect = pymupdf.Rect(zone_yolo[0].rect)
            for yb in zone_yolo[1:]:
                if _rect_near(seed_rect, yb.rect, pad_x=24.0, pad_y=20.0):
                    seed_rect |= yb.rect

    if seed_rect is not None:
        seed_rect = _snap_crop_with_pymupdf(
            seed_rect,
            kind=kind,
            safe_zone=safe_zone,
            drawings=drawings,
            images=images,
            non_barrier_texts=non_barrier_texts,
            table_text_ids=table_text_ids,
        )

    # 2. Pure-PyMuPDF deterministic fallback if YOLO missing or missed the box
    if seed_rect is None or seed_rect.is_empty or seed_rect.width < 20.0 or seed_rect.height < 8.0:
        seed_rect = _pure_pymupdf_zone_crop(
            kind=kind,
            cap_rect=cap_rect,
            direction=direction,
            safe_zone=safe_zone,
            drawings=drawings,
            images=images,
            non_barrier_texts=non_barrier_texts,
            table_text_ids=table_text_ids,
        )

    if seed_rect is None or seed_rect.is_empty:
        return None

    # 3. Attach verified table footnotes right below the table
    if kind == "table" and direction == "below":
        seed_rect = _attach_table_footnotes(
            seed_rect,
            safe_zone=safe_zone,
            yolo_boxes=yolo_boxes,
            page_blocks=page_blocks,
            barrier_bidxs=barrier_bidxs,
            html_table_plain=html_plain,
            body_font_size=body_font_size,
        )

    # Add 3pt anti-aliasing safety margin strictly clamped to safe_zone
    final_rect = pymupdf.Rect(
        seed_rect.x0 - 3.0,
        seed_rect.y0 - 3.0,
        seed_rect.x1 + 3.0,
        seed_rect.y1 + 3.0,
    ) & safe_zone
    final_rect = _clear_crop_text_edges(final_rect, seed_rect, safe_zone, page_blocks, barrier_bidxs, kind=kind)
    return final_rect if not final_rect.is_empty else None


# ---------------------------------------------------------------------------
# Public Entry Point: `align_blocks_with_pdf_visuals`
# ---------------------------------------------------------------------------


def align_blocks_with_pdf_visuals(
    paper_id: str,
    blocks: list[PaperBlock],
    *,
    pdf_path: Path | None = None,
    tex_archive_path: Path | None = None,
    data_dir: Path | None = None,
    force: bool = False,
    use_yolo: bool = True,
    pdf_scan_out: dict[str, Any] | None = None,
    pdf_scan_cache: dict[str, Any] | None = None,
    existing_assets_dir: Path | None = None,
    prefer_tex: bool = False,
    target_block_ids: set[str] | None = None,
) -> tuple[list[PaperBlock], VisualAlignmentReport]:
    """Upgrade HTML figure & table blocks using `.tex` standalone assets and `origin.pdf` crops.

    Keep prose, translation state and anchors on surviving blocks. Numbered orphans
    get adjacent visual slots, and stranded exhibits move into the child subsection.
    Short subcaptions verified in a rendered figure crop become anchors in the figure.
    Existing VLM crops are protected from heuristic recropping even when forced.
    With explicit targets, keep the surrounding blocks in their original order.
    """
    report = VisualAlignmentReport()
    if not blocks:
        return list(blocks), report

    assets_dir = get_paper_assets_dir(paper_id, data_dir=data_dir)
    pdf_available = pdf_path is not None and Path(pdf_path).is_file()
    if target_block_ids is None:
        blocks = [_normalize_stored_subcaption(block) for block in blocks]
        blocks = relocate_stranded_heading_floats(_stabilize_figure_order(_synthesize_orphan_visuals(blocks)))
    out_blocks = list(blocks)

    def record_failure(
        index: int, kind: Literal["figure", "table"], reason: str, label: str, page: int | None = None,
    ) -> None:
        block = blocks[index]
        if page is None:
            known = block.dom_attrs.get("pdf_page") or block.dom_attrs.get("data-pdf-page") or ""
            if known.isascii() and known.isdecimal():
                page = int(known) or None
        report.failed_count += 1
        failure: UnresolvedVisual = {
            "block_id": block.block_id, "kind": kind, "label": label, "source": reason, "page": page,
        }
        report.unresolved_targets.append(failure)
        report.details.append(dict(failure))
        # The returned blocks also carry the handoff across import/persistence boundaries.
        attrs = {**block.dom_attrs, PDF_VISUAL_UNRESOLVED: reason}
        attrs.pop(PDF_VISUAL_PAGE_HINT, None)
        if page is not None:
            attrs[PDF_VISUAL_PAGE_HINT] = str(page)
        out_blocks[index] = block.model_copy(update={"dom_attrs": attrs})

    used_stems: set[str] = set()
    targets: list[_VisualTarget] = []
    if target_block_ids is not None:
        used_stems.update(
            Path(asset).stem for block in blocks
            if block.block_id not in target_block_ids and (asset := block.dom_attrs.get("visual_asset"))
        )
    for idx, block in enumerate(blocks):
        if target_block_ids is not None and block.block_id not in target_block_ids:
            continue
        target = _classify_visual_block(blocks, idx)
        if target is None:
            kind = _visual_block_kind(block)
            if (
                pdf_available and (kind == "figure" or kind == "table" and target_block_ids is not None)
                and not _is_already_upgraded(block, existing_assets_dir or assets_dir)
            ):
                report.total_visuals += 1
                record_failure(idx, kind, "miss_caption", kind.capitalize())
            continue
        report.total_visuals += 1
        is_vlm_crop = target.block.dom_attrs.get("visual_source") == "vlm_crop"
        try_tex_first = is_vlm_crop and prefer_tex and tex_archive_path is not None
        if (not force or is_vlm_crop) and not try_tex_first and _is_already_upgraded(
            target.block, existing_assets_dir or assets_dir,
        ):
            report.skipped_count += 1
            asset = target.block.dom_attrs.get("visual_asset")
            if asset:
                used_stems.add(Path(asset).stem)
            continue
        targets.append(target)

    if not targets:
        return out_blocks, report

    if tex_archive_path is None and pdf_path is None:
        report.failed_count += len(targets)
        return out_blocks, report

    assets_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # Tier 1: Exact Standalone `.tex` Figure Assets (Figures only)
    # -----------------------------------------------------------------------
    tex_assets: list[TexStandaloneFigureAsset] = []
    if tex_archive_path is not None and Path(tex_archive_path).is_file():
        try:
            tex_assets = extract_standalone_tex_figures(Path(tex_archive_path))
        except Exception as exc:
            logger.warning("TeX standalone figure extraction failed for %s: %s", paper_id, exc)

    remaining_targets: list[_VisualTarget] = []
    claimed_tex_indices: set[int] = set()

    for target in targets:
        matched_tex = _match_tex_standalone_asset(target, tex_assets, claimed_tex_indices)
        if matched_tex is not None:
            tex_idx, tex_asset = matched_tex
            stem = _safe_filename_stem(target.number, target.block.block_id, used_stems, "tex_fig")
            mat = _materialize_tex_asset(tex_asset, assets_dir=assets_dir, stem=stem)
            if mat is not None:
                filename, display_px, sha8 = mat
                claimed_tex_indices.add(tex_idx)
                out_blocks[target.block_index] = _build_upgraded_block(
                    target,
                    paper_id=paper_id,
                    filename=filename,
                    content_hash8=sha8,
                    display_px=display_px,
                    visual_source="tex_asset",
                    pdf_page=None,
                )
                report.upgraded_count += 1
                report.tex_asset_count += 1
                report.details.append(
                    {
                        "block_id": target.block.block_id,
                        "label": target.visual_label,
                        "source": "tex_asset",
                        "asset": filename,
                        "width_px": display_px,
                    }
                )
                continue
        if prefer_tex and target.block.dom_attrs.get("visual_source") == "vlm_crop" and _is_already_upgraded(
            target.block, existing_assets_dir or assets_dir,
        ):
            report.skipped_count += 1
        else:
            remaining_targets.append(target)

    if not remaining_targets:
        return out_blocks, report

    # -----------------------------------------------------------------------
    # Tier 2: Ground-Truth Precision Cropping from `origin.pdf`
    # -----------------------------------------------------------------------
    if not pdf_available:
        report.failed_count += len(remaining_targets)
        return out_blocks, report

    model_path = _resolve_doclayout_model_path() if use_yolo else None
    pruned_subcaptions: set[int] = set()

    with open_pdf(pdf_path) as doc:
        scan = pdf_scan_cache if pdf_scan_cache is not None and "page_body_font" in pdf_scan_cache else _scan_pdf(doc)
        page_count = scan["page_count"]
        page_text_blocks = scan["page_text_blocks"]
        page_body_font = scan["page_body_font"]
        if pdf_scan_out is not None:
            pdf_scan_out.update(scan)
        if page_count == 0:
            report.failed_count += len(remaining_targets)
            return out_blocks, report

        matched_captions = _match_all_captions_in_pdf(remaining_targets, page_text_blocks)

        # Group matched captions by page so we cache YOLO + drawings per page
        captions_by_page: dict[int, list[_MatchedPdfCaption]] = {}
        for cap in matched_captions.values():
            captions_by_page.setdefault(cap.page_no, []).append(cap)

        yolo_cache: dict[int, list[_YoloBox]] = {}
        if model_path is not None and captions_by_page:
            def detect(page_no: int) -> list[_YoloBox]:
                with PYMUPDF_LOCK:
                    page = doc[page_no - 1]
                return _run_yolo_on_page(page, model_path)

            with ThreadPoolExecutor(max_workers=_YOLO_CONCURRENCY) as executor:
                yolo_cache.update(zip(captions_by_page, executor.map(detect, captions_by_page), strict=True))
        drawings_cache: dict[int, list[pymupdf.Rect]] = {}
        images_cache: dict[int, list[pymupdf.Rect]] = {}
        two_col_cache: dict[int, bool] = {}
        caption_rects_cache: dict[int, tuple[pymupdf.Rect, ...]] = {}

        for target in remaining_targets:
            cap_match = matched_captions.get(target.block_index)
            if cap_match is None:
                hints = [
                    page for page, text_blocks in page_text_blocks.items() if any(
                        (head := _probable_pdf_caption_head(block.text)) and head[1] == target.kind
                        and head[0][2].casefold() == target.number.casefold() for block in text_blocks
                    )
                ]
                record_failure(
                    target.block_index, target.kind, "miss_caption", target.visual_label,
                    hints[0] if len(hints) == 1 else None,
                )
                continue

            p_no = cap_match.page_no
            with PYMUPDF_LOCK:
                page = doc[p_no - 1]
                page_rect = page.rect
            p_blocks = page_text_blocks[p_no]
            b_font = page_body_font[p_no]

            if p_no not in drawings_cache:
                with PYMUPDF_LOCK:
                    drawings_cache[p_no] = _visible_drawing_rects(page)
                    images_cache[p_no] = _visible_image_rects(page)
                two_col_cache[p_no] = _detect_page_two_column(
                    p_blocks, page_rect.width, b_font, page_x0=page_rect.x0,
                )
                matched = captions_by_page[p_no]
                matched_indices = {idx for cap in matched for idx in cap.block_indices}
                caption_rects_cache[p_no] = (
                    *(cap.rect for cap in matched),
                    *(blk.rect for blk in p_blocks if blk.block_idx not in matched_indices and _is_caption_like_block(blk)),
                )

            graphics = [*drawings_cache[p_no], *images_cache[p_no]]
            col_x0, col_x1 = _resolve_column_bounds(
                cap_match.rect, page_rect, two_col_cache[p_no], caption_rects_cache[p_no],
                [*graphics, *(block.rect for block in p_blocks)], graphics=graphics,
            )
            visual_seed = _nearby_visual_seed(
                target.kind, cap_match.rect, page_rect, (col_x0, col_x1), caption_rects_cache[p_no],
                yolo_cache.get(p_no, []), drawings_cache[p_no],
            )
            table_tokens = _table_body_tokens(target.block, target.caption_text) if target.kind == "table" else Counter()
            if table_tokens and target.block.dom_attrs.get("visual_source") == "pdf_crop":
                _deduplicate_legacy_table_numbers(table_tokens, _pdf_table_tokens(page, page_rect))
            table_text_ids = {
                block.block_idx for block in p_blocks
                if not _is_page_chrome(block, page_rect)
                and not _is_caption_like_block(block)
                and not _is_section_heading(block, b_font)
                and _matches_table_text(Counter(_table_text_tokens(block.text)), table_tokens)
            } if table_tokens else set()
            if target.kind == "table" and (visual_seed is not None or table_text_ids):
                col_x0, col_x1 = _table_column_bounds(
                    (col_x0, col_x1), cap_match.rect, visual_seed, page_rect, p_blocks, table_text_ids,
                )
            barriers, barrier_bidxs = _collect_barriers(
                page_rect=page_rect,
                page_blocks=p_blocks,
                yolo_boxes=yolo_cache.get(p_no, []),
                own_caption=cap_match,
                all_page_captions=captions_by_page.get(p_no, []),
                col_x0=col_x0,
                col_x1=col_x1,
                body_font_size=b_font,
                target_plain_tokens=set(_tokenize_text(target.block.en_plain)) if target.kind == "figure" else None,
                table_body_tokens=table_tokens,
                table_text_ids=table_text_ids,
                visual_seed=visual_seed,
                kind=target.kind,
            )
            above_zone, below_zone = _compute_safe_zones(
                cap_match.rect,
                barriers,
                page_rect,
                col_x0,
                col_x1,
                kind=target.kind,
                drawings=drawings_cache[p_no],
            )

            # Match detector geometry first. In its absence, prefer the usual
            # caption placement unless table rules establish the opposite side.
            primary_dir: Literal["above", "below"] = "above" if target.kind == "figure" else "below"
            if visual_seed is not None:
                primary_dir = visual_seed.direction
            elif target.kind == "table" and _table_rules_precede_caption(
                cap_match.rect, above_zone, below_zone, drawings_cache[p_no],
            ):
                primary_dir = "above"
            secondary_dir: Literal["above", "below"] = (
                "below" if primary_dir == "above" else "above"
            )
            primary_zone = above_zone if primary_dir == "above" else below_zone
            secondary_zone = below_zone if primary_dir == "above" else above_zone

            crop_rect = None
            coverage = None
            rejected_coverage = []
            for direction, zone in ((primary_dir, primary_zone), (secondary_dir, secondary_zone)):
                crop_rect = _find_crop_rect_in_zone(
                    kind=target.kind,
                    cap_rect=cap_match.rect,
                    direction=direction,
                    safe_zone=zone,
                    yolo_boxes=yolo_cache.get(p_no, []),
                    page_blocks=p_blocks,
                    barrier_bidxs=barrier_bidxs,
                    drawings=drawings_cache[p_no],
                    images=images_cache[p_no],
                    html_plain=target.block.en_plain,
                    body_font_size=b_font,
                    visual_seed=visual_seed.rect if visual_seed is not None and direction == primary_dir else None,
                    table_text_ids=table_text_ids,
                )
                if crop_rect is None:
                    continue
                coverage = _table_crop_coverage(page, crop_rect, table_tokens)
                if coverage is None or coverage >= MIN_TABLE_TEXT_COVERAGE:
                    break
                rejected_coverage.append(coverage)
                crop_rect = None

            if crop_rect is None:
                reason = TRUNCATED_CROP if rejected_coverage else "miss_bbox"
                record_failure(target.block_index, target.kind, reason, target.visual_label, p_no)
                if rejected_coverage:
                    report.details[-1]["text_coverage"] = round(max(rejected_coverage), 4)
                continue

            has_visual = _clip_has_pdf_visual_content(
                crop_rect,
                drawings_cache[p_no],
                images_cache[p_no],
            )
            rendered = _render_pdf_rect_to_webp(
                page,
                crop_rect,
                has_visual_content=has_visual,
            )
            if rendered is None:
                record_failure(target.block_index, target.kind, "degenerate_crop", target.visual_label, p_no)
                continue

            img_bytes, trimmed_w_pt, out_w_px, out_h_px = rendered
            prefix = "pdf_fig" if target.kind == "figure" else "pdf_tbl"
            stem = _safe_filename_stem(target.number, target.block.block_id, used_stems, prefix)
            filename = f"{stem}.webp"
            _atomic_write_bytes(assets_dir / filename, img_bytes)
            sha8 = hashlib.sha256(img_bytes).hexdigest()[:8]

            display_px = _compute_optical_display_px(trimmed_w_pt)
            out_blocks[target.block_index] = _build_upgraded_block(
                target,
                paper_id=paper_id,
                filename=filename,
                content_hash8=sha8,
                display_px=display_px,
                visual_source="pdf_crop",
                pdf_page=p_no,
            )
            pruned_subcaptions.update(_prune_verified_pdf_subcaptions(out_blocks, target, crop_rect, p_blocks, graphics))
            report.upgraded_count += 1
            report.pdf_crop_count += 1
            report.details.append(
                {
                    "block_id": target.block.block_id,
                    "label": target.visual_label,
                    "source": "pdf_crop",
                    "page": p_no,
                    "asset": filename,
                    "png_size": f"{out_w_px}x{out_h_px}",
                    "width_px": display_px,
                    "rect_pt": [
                        round(crop_rect.x0, 1),
                        round(crop_rect.y0, 1),
                        round(crop_rect.x1, 1),
                        round(crop_rect.y1, 1),
                    ],
                }
            )
            if coverage is not None:
                report.details[-1]["text_coverage"] = round(coverage, 4)

    if pruned_subcaptions:
        out_blocks = _reindex_blocks([block for index, block in enumerate(out_blocks) if index not in pruned_subcaptions])
    return out_blocks, report
