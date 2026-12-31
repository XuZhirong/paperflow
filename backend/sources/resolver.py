"""Multi-source paper input resolver, arXiv version canonicalizer, and high-confidence matcher."""

from __future__ import annotations

import asyncio
import difflib
import hashlib
import html as html_lib
import json
import logging
import os
import re
import unicodedata
import xml.etree.ElementTree as ET
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urljoin, urlparse
from uuid import uuid4

import httpx
import pymupdf
from bs4 import BeautifulSoup

from backend.config import (
    DATA_DIR,
    SAFE_FETCH_MAX_HTML_BYTES,
    SAFE_FETCH_MAX_PDF_BYTES,
    get_paper_dir,
)
from backend.schemas import InputKind, PaperDetail
from backend.security import FetchSizeLimitError, ResolverFn, safe_fetch

from .pymupdf_lock import PYMUPDF_LOCK, open_pdf

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public ResolvedInput Dataclass
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ResolvedInput:
    """Canonical resolution record produced from any URL, ID, DOI, or uploaded PDF."""

    input_raw: str
    input_kind: InputKind
    canonical_key: str
    arxiv_id: str | None = None
    arxiv_version: str | None = None
    doi: str | None = None
    original_url: str | None = None
    pdf_url: str | None = None
    html_url: str | None = None
    origin_pdf_path: Path | None = None
    title_hint: str | None = None
    authors_hint: list[str] = field(default_factory=list)
    abstract_hint: str = ""
    year_hint: int | None = None
    venue_hint: str | None = None
    citation_count: int | None = None
    academic_doi_verified: bool = False

    @property
    def preferred_pdf_url(self) -> str | None:
        """An authoritative replacement for a PDF supplied as input."""
        if self.input_kind not in ("pdf_upload", "pdf_url"):
            return None
        url = (
            f"https://arxiv.org/pdf/{self.arxiv_id}{self.arxiv_version or ''}.pdf"
            if self.arxiv_id else self.pdf_url
        )
        supplied_url = self.original_url or (self.input_raw if self.input_kind == "pdf_url" else None)
        return url if url != supplied_url else None


def resolved_to_dict(resolved: ResolvedInput) -> dict[str, Any]:
    """Serialize a resolution record for a job payload."""
    data = asdict(resolved)
    data["origin_pdf_path"] = str(resolved.origin_pdf_path) if resolved.origin_pdf_path is not None else None
    return data


def discard_staged_pdf_url(resolved: ResolvedInput | None, *, data_dir: Path | None = None) -> None:
    """Remove a temporary `pdf_url` copy staged under `<data_dir>/uploads` once no longer needed."""
    if resolved is None or resolved.input_kind != "pdf_url" or resolved.origin_pdf_path is None:
        return
    uploads_dir = (data_dir or DATA_DIR).resolve() / "uploads"
    if resolved.origin_pdf_path.parent == uploads_dir:
        resolved.origin_pdf_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Identifier Parsing (arXiv new/old, OpenReview, DOI, Conference/PDF URLs)
# ---------------------------------------------------------------------------

_LEGACY_ARXIV_ARCHIVES: tuple[str, ...] = (
    "astro-ph",
    "cond-mat",
    "cs",
    "econ",
    "eess",
    "gr-qc",
    "hep-ex",
    "hep-lat",
    "hep-ph",
    "hep-th",
    "math",
    "math-ph",
    "nlin",
    "nucl-ex",
    "nucl-th",
    "physics",
    "q-bio",
    "q-fin",
    "quant-ph",
    "stat",
    "acc-phys",
    "adap-org",
    "alg-geom",
    "ao-sci",
    "atom-ph",
    "bayes-an",
    "chao-dyn",
    "chem-ph",
    "cmp-lg",
    "comp-gas",
    "dg-ga",
    "funct-an",
    "mtrl-th",
    "patt-sol",
    "plasm-ph",
    "q-alg",
    "solv-int",
    "supr-con",
)

_LEGACY_ARCHIVE_ALT = "|".join(re.escape(a) for a in sorted(_LEGACY_ARXIV_ARCHIVES, key=len, reverse=True))

_NEW_ARXIV_ID_RE = re.compile(r"^(?P<base>\d{4}\.\d{4,5})(?P<ver>v\d+)?$", re.IGNORECASE)
_OLD_ARXIV_ID_RE = re.compile(
    rf"^(?P<base>(?:{_LEGACY_ARCHIVE_ALT})(?:\.[A-Z]{{2}})?/\d{{7}})(?P<ver>v\d+)?$",
    re.IGNORECASE,
)
_INLINE_ARXIV_ID_RE = re.compile(
    rf"arXiv\s*:\s*(?P<id>(?:\d{{4}}\.\d{{4,5}}|(?:{_LEGACY_ARCHIVE_ALT})(?:\.[A-Z]{{2}})?/\d{{7}})(?:v\d+)?)",
    re.IGNORECASE,
)
_ARXIV_DOI_RE = re.compile(r"^10\.48550/arXiv\.(?P<id>\d{4}\.\d{4,5})(?:v\d+)?$", re.IGNORECASE)
_DOI_BARE_RE = re.compile(r"^(?:doi\s*:\s*)?(?P<doi>10\.\d{4,9}/[^\s\"'<>]+)$", re.IGNORECASE)
_DOI_IN_TEXT_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"'<>)\]]+)", re.IGNORECASE)

_ARXIV_HOSTS: frozenset[str] = frozenset(
    {
        "arxiv.org",
        "www.arxiv.org",
        "export.arxiv.org",
        "browse.arxiv.org",
        "ar5iv.org",
        "ar5iv.labs.arxiv.org",
    }
)
_ARXIV_PATH_PREFIX_RE = re.compile(r"^/(?:abs|pdf|html|src|e-print|format)/(.+)$", re.IGNORECASE)


def parse_arxiv_id(raw: str) -> tuple[str, str | None] | None:
    """Parse a bare arXiv ID (new or old style, optional `arXiv:` prefix) into `(base_id, version)`."""
    cleaned = raw.strip()
    if not cleaned:
        return None
    cleaned = re.sub(r"^arxiv\s*:\s*", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"\.pdf$", "", cleaned, flags=re.IGNORECASE).strip("/")

    m_new = _NEW_ARXIV_ID_RE.match(cleaned)
    if m_new:
        ver = m_new.group("ver")
        return m_new.group("base"), (ver.lower() if ver else None)

    m_old = _OLD_ARXIV_ID_RE.match(cleaned)
    if m_old:
        base = m_old.group("base")
        ver = m_old.group("ver")
        # Normalize archive prefix casing while keeping subject class uppercase if present
        if "/" in base:
            arch, num = base.split("/", 1)
            if "." in arch:
                main_arch, sub = arch.split(".", 1)
                base = f"{main_arch.lower()}.{sub.upper()}/{num}"
            else:
                base = f"{arch.lower()}/{num}"
        return base, (ver.lower() if ver else None)

    return None


def parse_arxiv_url(url: str) -> tuple[str, str | None] | None:
    """Extract `(base_id, version)` from any arXiv or ar5iv URL path."""
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    if host not in _ARXIV_HOSTS and not host.endswith(".arxiv.org"):
        return None

    m = _ARXIV_PATH_PREFIX_RE.match(parsed.path)
    if not m:
        return None
    tail = m.group(1).strip("/")
    # Handle trailing files like `/html/2612.35428v1/index.html` or `/pdf/2612.35428v1.pdf`
    direct = parse_arxiv_id(tail)
    if direct:
        return direct

    parts = [p for p in tail.split("/") if p]
    if len(parts) >= 2:
        # Old style `archive/YYMMNNN` takes 2 segments
        old_try = parse_arxiv_id(f"{parts[0]}/{parts[1]}")
        if old_try:
            return old_try
    if parts:
        new_try = parse_arxiv_id(parts[0])
        if new_try:
            return new_try
    return None


def parse_openreview_id(url: str) -> tuple[str, bool] | None:
    """Extract `(forum_id, is_pdf_url)` from OpenReview URLs."""
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    if host not in {"openreview.net", "www.openreview.net"}:
        return None
    path = parsed.path.lower().rstrip("/")
    if path not in {"/forum", "/pdf", "/attachment"}:
        return None
    qs = parse_qs(parsed.query)
    ids = qs.get("id")
    if not ids or not ids[0].strip():
        return None
    return ids[0].strip(), path == "/pdf"


def is_known_proceedings_paper_url(url: str) -> bool:
    """Recognize paper URLs in supported proceedings, not arbitrary PDFs on those hosts."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return False
    host = (parsed.hostname or "").removeprefix("www.")
    path = parsed.path.rstrip("/")
    return (
        (host == "aclanthology.org" and bool(re.fullmatch(
            r"/(?:\d{4}\.[\w.-]+|[A-Z]\d{2}-\d{4})", path.removesuffix(".pdf"),
        )))
        or (host == "openaccess.thecvf.com" and (
            ("/html/" in path and path.endswith("_paper.html")) or ("/papers/" in path and path.endswith("_paper.pdf"))
        ))
    )


def parse_doi(raw: str) -> str | None:
    """Extract a normalized DOI from a bare DOI, `doi:...`, or `doi.org` URL."""
    cleaned = raw.strip()
    if not cleaned:
        return None
    if cleaned.lower().startswith(("http://", "https://")):
        parsed = urlparse(cleaned)
        host = (parsed.hostname or "").lower()
        if host in {"doi.org", "dx.doi.org", "www.doi.org"}:
            candidate = parsed.path.lstrip("/").strip()
            m = _DOI_BARE_RE.match(candidate)
            if m:
                return m.group("doi").rstrip(".,;)")
        return None
    m = _DOI_BARE_RE.match(cleaned)
    if m:
        return m.group("doi").rstrip(".,;)")
    return None


def infer_year_from_arxiv_id(base_id: str) -> int | None:
    """Infer publication year from an arXiv identifier."""
    m_new = re.match(r"^(\d{2})\d{2}\.\d{4,5}$", base_id)
    if m_new:
        return 2000 + int(m_new.group(1))
    m_old = re.search(r"/(\d{2})\d{5}$", base_id)
    if m_old:
        yy = int(m_old.group(1))
        return (1900 + yy) if yy >= 91 else (2000 + yy)
    return None


def _compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Strict High-Confidence Title + Author Matching
# ---------------------------------------------------------------------------

_TITLE_STOPWORDS = frozenset({
    "a", "an", "the", "of", "for", "in", "on", "to", "with", "via", "by", "and", "or", "from", "using",
})


def normalize_title(title: str) -> str:
    """Normalize paper titles for strict comparison (NFKC, ASCII-folded, alphanumeric tokens)."""
    if not title:
        return ""
    s = html_lib.unescape(title)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    # Strip lightweight LaTeX wrappers
    s = re.sub(r"\\(?:emph|textbf|textit|texttt|textsc|mathrm|mathbf)\{([^}]*)\}", r"\1", s)
    s = re.sub(r"[{}$\\]", " ", s)
    s = s.lower()
    s = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", s)
    return " ".join(s.split()).strip()


def extract_author_surnames(authors: list[str]) -> set[str]:
    """Extract ASCII-folded lowercase author surnames from author strings."""
    surnames: set[str] = set()
    noise = {"et", "al", "jr", "sr", "ii", "iii", "phd", "dr", "prof", "and"}
    for raw in authors:
        cleaned = unicodedata.normalize("NFKD", raw or "")
        cleaned = "".join(ch for ch in cleaned if not unicodedata.combining(ch))
        cleaned = re.sub(r"\bet\s+al\.?", "", cleaned, flags=re.IGNORECASE).strip()
        if not cleaned:
            continue
        if "," in cleaned:
            # Format: "Surname, Given Name"
            surname_part = cleaned.split(",", 1)[0].strip()
            tokens = [t for t in re.findall(r"[A-Za-z]+", surname_part.lower()) if t not in noise]
            if tokens:
                surnames.add(tokens[-1])
        else:
            tokens = [t for t in re.findall(r"[A-Za-z]+", cleaned.lower()) if t not in noise]
            if tokens:
                surnames.add(tokens[-1])
    return surnames


def compute_title_similarity(title_a: str, title_b: str) -> tuple[float, float]:
    """Return `(sequence_ratio, token_f1)` between two normalized titles."""
    na = normalize_title(title_a)
    nb = normalize_title(title_b)
    if not na or not nb:
        return 0.0, 0.0
    if na == nb:
        return 1.0, 1.0

    seq_ratio = difflib.SequenceMatcher(None, na, nb).ratio()
    toks_a = set(na.split())
    toks_b = set(nb.split())
    if not toks_a or not toks_b:
        return seq_ratio, 0.0
    overlap = len(toks_a & toks_b)
    token_f1 = (2.0 * overlap) / (len(toks_a) + len(toks_b))
    return seq_ratio, token_f1


def is_high_confidence_paper_match(
    query_title: str,
    query_authors: list[str],
    cand_title: str,
    cand_authors: list[str],
    *,
    pdf_metadata: dict[str, Any] | None = None,
    cand_abstract: str = "",
) -> bool:
    """Match titles and authors, allowing stronger title evidence for a PDF with an uncertain byline."""
    norm_q = normalize_title(query_title)
    norm_c = normalize_title(cand_title)
    if not norm_q or not norm_c:
        return False

    q_surnames = extract_author_surnames(query_authors)
    c_surnames = extract_author_surnames(cand_authors)
    has_both_authors = bool(q_surnames and c_surnames)
    author_overlap = bool(q_surnames & c_surnames)

    if pdf_metadata is not None and not author_overlap:
        seq_ratio, token_f1 = compute_title_similarity(norm_q, norm_c)
        if seq_ratio < 0.98 or token_f1 < 0.96:
            return False
        if (
            extract_author_surnames(pdf_metadata.get("byline_authors", [])) & c_surnames
            or _matching_abstracts(pdf_metadata.get("abstract", ""), cand_abstract)
        ):
            return True
        if norm_q != norm_c or has_both_authors:
            return False
        title_words = {word for word in norm_q.split() if len(word) >= 3 and word not in _TITLE_STOPWORDS}
        return len(norm_q) >= 30 and len(title_words) >= 5

    if has_both_authors and not author_overlap:
        return False

    if norm_q == norm_c:
        # Very short 1-word generic titles require author confirmation
        return not (len(norm_q.split()) < 2 and not has_both_authors)

    if len(norm_q) < 12 or len(norm_c) < 12:
        return False

    seq_ratio, token_f1 = compute_title_similarity(norm_q, norm_c)
    if has_both_authors:
        return seq_ratio >= 0.92 and token_f1 >= 0.92
    # Without authors to verify, require even stricter title agreement
    return seq_ratio >= 0.96 and token_f1 >= 0.95


def _matching_abstracts(local: str, remote: str) -> bool:
    left, right = normalize_title(local).split()[:100], normalize_title(remote).split()[:100]
    length = min(len(left), len(right))
    return length >= 24 and difflib.SequenceMatcher(None, left[:length], right[:length]).ratio() >= 0.9


# ---------------------------------------------------------------------------
# PyMuPDF Metadata Extraction (`import pymupdf`)
# ---------------------------------------------------------------------------

_JUNK_TITLE_RE = re.compile(
    r"^(?:untitled(?:\s+document)?|document\d*|microsoft\s+word|powerpoint|latex|"
    r"(?:[\w -]+\s+)?latex\s+template(?:\s+[\w.-]+)?|arxiv\s*:\s*[\d.v]+|.*\.(?:pdf|tex|dvi|docx?))$",
    re.IGNORECASE,
)
_AFFILIATION_HINT_RE = re.compile(
    r"(?:university|institute|college|department|laboratory|lab\b|google|meta\b|openai|anthropic|microsoft|bytedance|deepmind|nvidia|amazon|stanford|mit\b|cmu\b|berkeley|@|http|proceedings|preprint|under review|published as)",
    re.IGNORECASE,
)
_BYLINE_END_RE = re.compile(
    r"^(?:abstract\b|(?:fig(?:ure)?\.?|table)\s*(?:\d|[:.]|$)|(?:table of )?contents\b"
    r"|(?:\d+[. ]+)?introduction\b|摘要|图\s*\d|表\s*\d|目录)",
    re.IGNORECASE,
)
_BYLINE_METRIC_RE = re.compile(
    r"\b(?:[A-Z]{2,}\s+(?:BW|Cap|Peak|Peers)|[A-Z]+\d+[A-Z]*|"
    r"(?:Open[- ]Weight|Proprietary)\s+Peers|tokens?\s*/\s*s)\b",
)
_NAME_WORD_RE = re.compile(r"[^\W\d_]+(?:['’.-][^\W\d_]+)*\.?", re.UNICODE)


def _parse_byline(line: str) -> list[str]:
    if any(unicodedata.category(ch).startswith("C") for ch in line) or _BYLINE_METRIC_RE.search(line):
        return []
    names = []
    for piece in re.split(r",|;|\band\b", line):
        name = re.sub(r"\s*[\d⁰¹²³⁴⁵⁶⁷⁸⁹*†‡§¶]+$", "", piece.strip()).strip()
        words = name.split()
        if 1 <= len(words) <= 4 and all(_NAME_WORD_RE.fullmatch(w) and w[0].isupper() for w in words):
            if len(words) > 1 or len(name) >= 3:
                names.append(name)
    return names


class NonPaperPDFError(ValueError):
    """Positive evidence that a PDF is not a paper or research report."""


def extract_pdf_metadata(pdf_source: Path | bytes) -> dict[str, Any]:
    """Extract title, authors, abstract snippet, and optional arXiv/DOI hints from a PDF."""
    meta: dict[str, Any] = {
        "title": "",
        "authors": [],
        "abstract": "",
        "arxiv_id": None,
        "doi": None,
    }
    text_dict_flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    source_args = {"stream": pdf_source, "filetype": "pdf"} if isinstance(pdf_source, bytes) else {"filename": str(pdf_source)}
    page_texts: list[str] = []
    page_dict: dict[str, Any] = {}
    page_height = 792.0
    page_width: float | None = None
    try:
        with open_pdf(**source_args) as doc:
            with PYMUPDF_LOCK:
                pdf_info = doc.metadata or {}
                max_pages = min(len(doc), 2)
            for pno in range(max_pages):
                with PYMUPDF_LOCK:
                    page = doc[pno]
                    page_texts.append((page.get_text("text") or "")[:16_000])
                    if pno == 0:
                        page_dict = page.get_text("dict", flags=text_dict_flags)
                        page_height = float(page.rect.height or 792.0)
                        page_width = float(page.rect.width)
    except Exception as exc:
        logger.warning("PyMuPDF failed to read PDF metadata: %s", exc)
        return meta
    return _parse_pdf_metadata(
        meta, pdf_info, page_texts, page_dict, page_height, page_width=page_width,
        filename=pdf_source.name if isinstance(pdf_source, Path) else "",
    )


def extract_pdf_text_excerpt(pdf_path: Path, max_chars: int) -> str:
    """Read selectable PDF text in page order, bounded by the prompt's character budget."""
    chunks: list[str] = []
    with PYMUPDF_LOCK, pymupdf.open(str(pdf_path)) as doc:
        for page in doc:
            if max_chars <= 0:
                break
            text = page.get_text("text").strip()
            if text:
                chunks.append(text[:max_chars])
                max_chars -= len(text) + 2
    return "\n\n".join(chunks)


def read_pdf_front_matter(
    paper: PaperDetail, *, data_dir: Path | None = None, max_chars: int | None = 2500,
) -> str:
    """Read only the first page; later pages are not affiliation evidence."""
    paths = [get_paper_dir(paper.id, data_dir=data_dir) / "origin.pdf"]
    if paper.origin_pdf_path:
        paths.insert(0, Path(paper.origin_pdf_path))
    for path in dict.fromkeys(paths):
        if path.is_file():
            try:
                with PYMUPDF_LOCK, pymupdf.open(str(path)) as doc:
                    return doc[0].get_text("text", sort=True).strip()[:max_chars] if len(doc) else ""
            except (OSError, RuntimeError, ValueError) as exc:
                logger.debug("PDF front matter unavailable for %s: %s", paper.id, exc)
    return ""


def _parse_pdf_metadata(
    meta: dict[str, Any],
    pdf_info: dict[str, Any],
    page_texts: list[str],
    page_dict: dict[str, Any],
    page_height: float,
    page_width: float | None = None,
    *,
    filename: str = "",
) -> dict[str, Any]:
    raw_meta_title = " ".join(str(pdf_info.get("title") or "").split()).strip()
    raw_meta_author = " ".join(str(pdf_info.get("author") or "").split()).strip()
    layout_title = ""
    layout_authors: list[str] = []
    top_lines: list[tuple[tuple[float, float, float, float], float, str]] = []
    for blk in page_dict.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for line in blk.get("lines", []):
            # Skip rotated margin stamps (e.g. vertical arXiv watermark).
            direction = line.get("dir", (1.0, 0.0))
            box = line["bbox"]
            y0 = box[1]
            if abs(direction[0]) < 0.8 or y0 > page_height * 0.60:
                continue
            spans = line.get("spans", [])
            text = " ".join(str(s.get("text", "")).strip() for s in spans if str(s.get("text", "")).strip())
            if text:
                max_sz = max(float(s.get("size", 0.0)) for s in spans)
                top_lines.append((box, max_sz, " ".join(text.split())))

    # Ignore tiny conference headers at the top when selecting the title font size.
    candidate_sizes = [sz for _, sz, txt in top_lines if len(txt) >= 4 and not _AFFILIATION_HINT_RE.search(txt)]
    if candidate_sizes:
        peak_size = max(candidate_sizes)
        title_parts: list[str] = []
        title_boxes = []
        for box, sz, txt in top_lines:
            if sz >= peak_size * 0.88 and len(title_parts) < 4:
                if _AFFILIATION_HINT_RE.search(txt) and not title_parts:
                    continue
                title_parts.append(txt)
                title_boxes.append(box)
            elif title_parts:
                break
        layout_title = " ".join(title_parts).strip()

        if title_boxes:
            left = min(box[0] for box in title_boxes)
            right = max(box[2] for box in title_boxes)
            bottom = max(box[3] for box in title_boxes)
            if page_width and abs((left + right) / 2 - page_width / 2) <= page_width * 0.12:
                left, right = page_width * 0.08, page_width * 0.92
            for (x0, y0, x1, _), size, txt in sorted(
                top_lines, key=lambda line: (round(line[0][1] / 3), line[0][0]),
            ):
                if y0 >= bottom + page_height * 0.12:
                    continue
                if y0 < bottom - 2 or x1 <= left or x0 >= right:
                    continue
                if _BYLINE_END_RE.match(txt):
                    break
                if size < 7 or _AFFILIATION_HINT_RE.search(txt):
                    continue
                names = _parse_byline(txt)
                if not names and len(txt.split()) >= 10:
                    break
                layout_authors.extend(name for name in names if name not in layout_authors)
    meta["byline_authors"] = layout_authors

    metadata_key = normalize_title(raw_meta_title)
    filename_key = normalize_title(Path(filename).stem)
    layout_key = normalize_title(layout_title)
    layout_supported = (
        bool(layout_authors) and len(layout_key.split()) >= 3
        and not _JUNK_TITLE_RE.match(layout_title)
        and metadata_key not in normalize_title(" ".join(page_texts))
        and compute_title_similarity(raw_meta_title, layout_title)[0] < 0.70
    )
    if layout_title and (
        not raw_meta_title or _JUNK_TITLE_RE.match(raw_meta_title) or len(raw_meta_title) < 8
        or bool(filename_key and metadata_key == filename_key) or layout_supported
    ):
        meta["title"] = layout_title
    else:
        meta["title"] = raw_meta_title or layout_title

    if raw_meta_author and not _JUNK_TITLE_RE.match(raw_meta_author):
        parts = [
            " ".join(p.split()).strip()
            for p in re.split(r"[;,]|\band\b", raw_meta_author)
            if p.strip()
        ]
        meta["authors"] = parts or layout_authors
    else:
        meta["authors"] = layout_authors

    if page_texts:
        m_arxiv = _INLINE_ARXIV_ID_RE.search(page_texts[0])
        if m_arxiv and (parsed := parse_arxiv_id(m_arxiv.group("id"))):
            meta["arxiv_id"] = parsed[0]
        if m_doi := _DOI_IN_TEXT_RE.search(page_texts[0]):
            meta["doi"] = m_doi.group(1).rstrip(".,;)")

    abs_match = re.search(
        r"(?:^|\n)\s*Abstract\s*[:.\-]?\s*\n?(.*?)(?:\n\s*(?:1\.?\s+Introduction|I\.?\s+INTRODUCTION|Keywords|Index Terms)\b)",
        "\n".join(page_texts),
        re.IGNORECASE | re.DOTALL,
    )
    if abs_match:
        meta["abstract"] = " ".join(abs_match.group(1).split())[:2000]
    return meta


# ---------------------------------------------------------------------------
# Remote Metadata Queries (arXiv API, OpenReview, CrossRef, Semantic Scholar)
# ---------------------------------------------------------------------------

_ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def _parse_arxiv_atom_feed(xml_bytes: bytes, *, warn_on_error: bool = True) -> list[dict[str, Any]]:
    """Parse entries from `export.arxiv.org/api/query` Atom XML."""
    entries: list[dict[str, Any]] = []
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        if not warn_on_error:
            raise
        logger.warning("Failed to parse arXiv Atom XML: %s", exc)
        return entries

    for entry in root.findall("atom:entry", _ATOM_NS):
        entry_id = (entry.findtext("atom:id", default="", namespaces=_ATOM_NS) or "").strip()
        title = " ".join((entry.findtext("atom:title", default="", namespaces=_ATOM_NS) or "").split())
        if not entry_id or "/api/errors#" in entry_id or title.lower() == "error":
            continue

        parsed_id = parse_arxiv_url(entry_id)
        if not parsed_id:
            continue
        base_id, version = parsed_id

        summary = " ".join((entry.findtext("atom:summary", default="", namespaces=_ATOM_NS) or "").split())
        authors: list[str] = []
        for author_el in entry.findall("atom:author", _ATOM_NS):
            name = " ".join((author_el.findtext("atom:name", default="", namespaces=_ATOM_NS) or "").split())
            if name:
                authors.append(name)

        published = (entry.findtext("atom:published", default="", namespaces=_ATOM_NS) or "").strip()
        year: int | None = None
        if len(published) >= 4 and published[:4].isdigit():
            year = int(published[:4])
        else:
            year = infer_year_from_arxiv_id(base_id)

        doi = (entry.findtext("arxiv:doi", default="", namespaces=_ATOM_NS) or "").strip() or None

        entries.append(
            {
                "arxiv_id": base_id,
                "arxiv_version": version,
                "title": title,
                "authors": authors,
                "abstract": summary,
                "year": year,
                "doi": doi,
            }
        )
    return entries


async def query_arxiv_by_id(
    base_id: str,
    *,
    client: httpx.AsyncClient | None = None,
    resolver: ResolverFn | None = None,
    rate_limiter: Any = None,
) -> dict[str, Any] | None:
    """Query `export.arxiv.org/api/query?id_list={base_id}` (respecting `ArxivRateLimiter`)."""
    from .fetcher import rate_limited_safe_fetch

    url = f"https://export.arxiv.org/api/query?id_list={quote(base_id, safe='/')}"
    try:
        res = await rate_limited_safe_fetch(
            url,
            client=client,
            max_bytes=SAFE_FETCH_MAX_HTML_BYTES,
            resolver=resolver,
            rate_limiter=rate_limiter,
        )
    except Exception as exc:
        logger.warning("arXiv id_list query failed for %s: %s", base_id, exc)
        return None
    if res.status_code != 200:
        return None
    entries = _parse_arxiv_atom_feed(res.content)
    for entry in entries:
        if entry["arxiv_id"].lower() == base_id.lower():
            return entry
    return entries[0] if entries else None


async def search_arxiv_by_title(
    title: str,
    authors: list[str],
    *,
    client: httpx.AsyncClient | None = None,
    resolver: ResolverFn | None = None,
    rate_limiter: Any = None,
    pdf_metadata: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Search arXiv API by title and return ONLY a strict high-confidence match."""
    from .fetcher import rate_limited_safe_fetch

    norm_q = normalize_title(title)
    if not norm_q or len(norm_q) < 10:
        return None

    # Build a clean quoted Lucene title query first
    clean_phrase = " ".join(norm_q.split()[:18])
    queries = [f'ti:"{clean_phrase}"']

    # Add keyword-AND fallback query in case punctuation/subtitles split the phrase
    key_tokens = [tok for tok in norm_q.split() if len(tok) >= 3 and tok not in _TITLE_STOPWORDS]
    if len(key_tokens) >= 3:
        top_tokens = sorted(key_tokens[:12], key=len, reverse=True)[:6]
        queries.append("+AND+".join(f"ti:{tok}" for tok in top_tokens))

    for q_idx, raw_query in enumerate(queries):
        encoded_q = quote(raw_query, safe=':"+')
        url = f"https://export.arxiv.org/api/query?search_query={encoded_q}&start=0&max_results=5"
        try:
            res = await rate_limited_safe_fetch(
                url,
                client=client,
                max_bytes=SAFE_FETCH_MAX_HTML_BYTES,
                resolver=resolver,
                rate_limiter=rate_limiter,
            )
        except Exception as exc:
            logger.warning("arXiv title search failed (attempt %d): %s", q_idx + 1, exc)
            continue
        if res.status_code != 200:
            continue

        entries = _parse_arxiv_atom_feed(res.content)
        matches = [
            entry for entry in entries
            if is_high_confidence_paper_match(
                title, authors, entry["title"], entry["authors"],
                pdf_metadata=pdf_metadata, cand_abstract=entry["abstract"],
            )
        ]
        if matches and (pdf_metadata is None or len({entry["arxiv_id"] for entry in matches}) == 1):
            return matches[0]
        if entries:
            # We got candidates from exact phrase query, none met strict threshold -> don't loosen
            break
    return None


async def query_crossref_doi(
    doi: str,
    *,
    client: httpx.AsyncClient | None = None,
    resolver: ResolverFn | None = None,
) -> dict[str, Any] | None:
    """Fetch metadata for a DOI from CrossRef API via `safe_fetch`."""
    url = f"https://api.crossref.org/works/{quote(doi, safe='')}"
    try:
        res = await safe_fetch(
            url,
            client=client,
            max_bytes=2 * 1024 * 1024,
            headers={"Accept": "application/json"},
            resolver=resolver,
        )
    except Exception as exc:
        logger.debug("CrossRef lookup failed for %s: %s", doi, exc)
        return None
    if res.status_code != 200:
        return None
    try:
        payload = json.loads(res.content.decode("utf-8", errors="replace"))
    except json.JSONDecodeError:
        return None

    msg = payload.get("message") or {}
    titles = msg.get("title") or []
    title = " ".join(str(titles[0]).split()) if titles else ""
    authors: list[str] = []
    for a in msg.get("author") or []:
        given = str(a.get("given") or "").strip()
        family = str(a.get("family") or "").strip()
        full = f"{given} {family}".strip()
        if full:
            authors.append(full)

    year: int | None = None
    for date_key in ("published-print", "published-online", "issued", "created"):
        parts = ((msg.get(date_key) or {}).get("date-parts") or [[]])[0]
        if parts and isinstance(parts[0], int):
            year = parts[0]
            break

    pdf_url: str | None = None
    for link in msg.get("link") or []:
        if "pdf" in str(link.get("content-type", "")).lower() and link.get("URL"):
            pdf_url = str(link["URL"])
            break

    container = msg.get("container-title") or []
    venue = str(container[0]).strip() if container else None
    abstract_raw = str(msg.get("abstract") or "")
    abstract = BeautifulSoup(abstract_raw, "lxml").get_text(" ", strip=True) if abstract_raw else ""

    return {
        "title": title,
        "authors": authors,
        "year": year,
        "venue": venue,
        "abstract": abstract,
        "url": msg.get("URL"),
        "pdf_url": pdf_url,
        "citation_count": msg.get("is-referenced-by-count"),
        "work_type": msg.get("type"),
        "work_subtype": msg.get("subtype"),
    }


def is_academic_doi_record(record: dict[str, Any] | None) -> bool:
    """Use the registration agency's structured work type, not DOI-like text in a PDF."""
    if not record or not record.get("title"):
        return False
    work_type = record.get("work_type")
    return work_type in ("journal-article", "proceedings-article", "dissertation") or (
        work_type == "posted-content" and record.get("work_subtype") in ("preprint", "working-paper")
    )


async def query_semantic_scholar_by_doi(
    doi: str,
    *,
    client: httpx.AsyncClient | None = None,
    resolver: ResolverFn | None = None,
) -> dict[str, Any] | None:
    """Query Semantic Scholar Graph API by DOI for ArXiv cross-IDs & OpenAccess PDF links."""
    fields = "title,authors,year,venue,abstract,externalIds,openAccessPdf,citationCount"
    url = f"https://api.semanticscholar.org/graph/v1/paper/DOI:{quote(doi, safe='')}?fields={fields}"
    try:
        res = await safe_fetch(
            url,
            client=client,
            max_bytes=2 * 1024 * 1024,
            headers={"Accept": "application/json"},
            resolver=resolver,
        )
    except Exception as exc:
        logger.debug("Semantic Scholar DOI lookup failed for %s: %s", doi, exc)
        return None
    if res.status_code != 200:
        return None
    try:
        data = json.loads(res.content.decode("utf-8", errors="replace"))
    except json.JSONDecodeError:
        return None

    ext_ids = data.get("externalIds") or {}
    arxiv_raw = ext_ids.get("ArXiv") or ext_ids.get("arXiv")
    arxiv_id = parse_arxiv_id(str(arxiv_raw))[0] if arxiv_raw and parse_arxiv_id(str(arxiv_raw)) else None
    oa_pdf = (data.get("openAccessPdf") or {}).get("url")
    authors = [str(a.get("name", "")).strip() for a in (data.get("authors") or []) if a.get("name")]

    return {
        "title": str(data.get("title") or "").strip(),
        "authors": authors,
        "year": data.get("year"),
        "venue": data.get("venue"),
        "abstract": str(data.get("abstract") or "").strip(),
        "arxiv_id": arxiv_id,
        "pdf_url": oa_pdf,
        "citation_count": data.get("citationCount"),
    }


async def query_semantic_scholar_by_title(
    title: str,
    authors: list[str],
    *,
    client: httpx.AsyncClient | None = None,
    resolver: ResolverFn | None = None,
    pdf_metadata: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Find arXiv IDs or open-access links in matching Semantic Scholar records."""
    norm = normalize_title(title)
    if not norm or len(norm) < 12:
        return None
    fields = "title,authors,year,externalIds,openAccessPdf,abstract"
    url = (
        f"https://api.semanticscholar.org/graph/v1/paper/search"
        f"?query={quote(title[:200])}&limit=3&fields={fields}"
    )
    try:
        res = await safe_fetch(
            url,
            client=client,
            max_bytes=2 * 1024 * 1024,
            headers={"Accept": "application/json"},
            resolver=resolver,
        )
    except Exception as exc:
        logger.debug("Semantic Scholar title search failed: %s", exc)
        return None
    if res.status_code != 200:
        return None
    try:
        payload = json.loads(res.content.decode("utf-8", errors="replace"))
    except json.JSONDecodeError:
        return None

    open_pdf = None
    for item in payload.get("data") or []:
        cand_title = str(item.get("title") or "").strip()
        cand_authors = [str(a.get("name", "")).strip() for a in (item.get("authors") or []) if a.get("name")]
        abstract = str(item.get("abstract") or "").strip()
        if not is_high_confidence_paper_match(
            title, authors, cand_title, cand_authors, pdf_metadata=pdf_metadata, cand_abstract=abstract,
        ):
            continue
        ext_ids = item.get("externalIds") or {}
        arxiv_raw = ext_ids.get("ArXiv") or ext_ids.get("arXiv")
        parsed = parse_arxiv_id(str(arxiv_raw)) if arxiv_raw else None
        record = {
            "arxiv_id": parsed[0] if parsed else None,
            "title": cand_title,
            "authors": cand_authors,
            "year": item.get("year"),
            "abstract": abstract,
            "pdf_url": (item.get("openAccessPdf") or {}).get("url"),
        }
        if parsed:
            return record
        if pdf_metadata is not None and _verified_open_pdf(pdf_metadata, record):
            open_pdf = open_pdf or record
    return open_pdf


async def _fetch_openreview_metadata(
    forum_id: str,
    *,
    client: httpx.AsyncClient | None = None,
    resolver: ResolverFn | None = None,
) -> dict[str, Any]:
    """Retrieve OpenReview paper metadata via API v2, API v1, or HTML meta tags."""
    meta: dict[str, Any] = {
        "title": "",
        "authors": [],
        "abstract": "",
        "year": None,
        "venue": "OpenReview",
    }

    for api_url in (
        f"https://api2.openreview.net/notes?id={quote(forum_id)}",
        f"https://api.openreview.net/notes?id={quote(forum_id)}",
    ):
        try:
            res = await safe_fetch(
                api_url,
                client=client,
                max_bytes=2 * 1024 * 1024,
                headers={"Accept": "application/json"},
                resolver=resolver,
            )
            if res.status_code != 200:
                continue
            data = json.loads(res.content.decode("utf-8", errors="replace"))
            notes = data.get("notes") or []
            if not notes:
                continue
            content = notes[0].get("content") or {}

            def _unwrap(field_val: Any) -> Any:
                return field_val.get("value") if isinstance(field_val, dict) and "value" in field_val else field_val

            title = str(_unwrap(content.get("title")) or "").strip()
            authors_val = _unwrap(content.get("authors")) or []
            abstract = str(_unwrap(content.get("abstract")) or "").strip()
            venue = str(_unwrap(content.get("venue")) or "").strip() or "OpenReview"
            if title:
                meta["title"] = title
                meta["authors"] = [str(a).strip() for a in authors_val if str(a).strip()]
                meta["abstract"] = abstract
                meta["venue"] = venue
                ym = re.search(r"\b(20\d{2})\b", venue)
                if ym:
                    meta["year"] = int(ym.group(1))
                return meta
        except Exception as exc:
            logger.debug("OpenReview API query failed for %s: %s", api_url, exc)

    # Fallback: parse OpenReview HTML forum page meta tags
    try:
        res = await safe_fetch(
            f"https://openreview.net/forum?id={quote(forum_id)}",
            client=client,
            max_bytes=SAFE_FETCH_MAX_HTML_BYTES,
            resolver=resolver,
        )
        if res.status_code == 200:
            parsed = _parse_conference_html_meta(res.content.decode("utf-8", errors="replace"), res.url)
            meta.update({k: v for k, v in parsed.items() if v})
    except Exception as exc:
        logger.debug("OpenReview HTML fallback failed for %s: %s", forum_id, exc)

    return meta


def _parse_conference_html_meta(html_text: str, page_url: str) -> dict[str, Any]:
    """Extract citation metadata, PDF links, DOI, and arXiv hints from conference/publisher HTML."""
    soup = BeautifulSoup(html_text, "lxml")
    meta: dict[str, Any] = {
        "title": "",
        "authors": [],
        "abstract": "",
        "year": None,
        "doi": None,
        "pdf_url": None,
        "arxiv_id": None,
        "venue": None,
        "is_latexml": bool(soup.select_one(".ltx_document, .ltx_page_main")),
    }

    for sel in (
        'meta[name="citation_title"]',
        'meta[name="dc.title"]',
        'meta[name="DC.Title"]',
        'meta[property="og:title"]',
    ):
        el = soup.select_one(sel)
        if el and el.get("content"):
            meta["title"] = " ".join(str(el["content"]).split()).strip()
            break
    if not meta["title"] and soup.title:
        meta["title"] = " ".join(soup.title.get_text(" ", strip=True).split()).strip()

    authors: list[str] = []
    for el in soup.select('meta[name="citation_author"], meta[name="dc.creator"], meta[name="DC.Creator"]'):
        val = " ".join(str(el.get("content", "")).split()).strip()
        if val and val not in authors:
            authors.append(val)
    meta["authors"] = authors

    for sel in ('meta[name="citation_abstract"]', 'meta[name="description"]', 'meta[property="og:description"]'):
        el = soup.select_one(sel)
        if el and el.get("content"):
            meta["abstract"] = " ".join(str(el["content"]).split()).strip()
            break

    for sel in ('meta[name="citation_conference_title"]', 'meta[name="citation_journal_title"]'):
        el = soup.select_one(sel)
        if el and el.get("content"):
            meta["venue"] = " ".join(str(el["content"]).split()).strip()
            break

    for sel in ('meta[name="citation_publication_date"]', 'meta[name="citation_date"]', 'meta[name="dc.date"]'):
        el = soup.select_one(sel)
        if el and el.get("content"):
            ym = re.search(r"\b(19\d{2}|20\d{2})\b", str(el["content"]))
            if ym:
                meta["year"] = int(ym.group(1))
                break

    for sel in ('meta[name="citation_doi"]', 'meta[name="dc.identifier"]'):
        el = soup.select_one(sel)
        if el and el.get("content"):
            dm = _DOI_IN_TEXT_RE.search(str(el["content"]))
            if dm:
                meta["doi"] = dm.group(1).rstrip(".,;)")
                break

    # PDF URL discovery: citation_pdf_url > direct <a href="...pdf">
    pdf_meta = soup.select_one('meta[name="citation_pdf_url"]')
    if pdf_meta and pdf_meta.get("content"):
        meta["pdf_url"] = urljoin(page_url, str(pdf_meta["content"]).strip())
    else:
        for a in soup.find_all("a", href=True):
            href = str(a["href"]).strip()
            href_lower = href.lower()
            link_text = a.get_text(" ", strip=True).lower()
            if href_lower.endswith(".pdf") or ("pdf" in link_text and "pdf" in href_lower):
                meta["pdf_url"] = urljoin(page_url, href)
                break

    # arXiv hint discovery: citation_arxiv_id meta or explicit arxiv.org link on page
    arxiv_meta = soup.select_one('meta[name="citation_arxiv_id"]')
    if arxiv_meta and arxiv_meta.get("content"):
        parsed = parse_arxiv_id(str(arxiv_meta["content"]))
        if parsed:
            meta["arxiv_id"] = parsed[0]
    if not meta["arxiv_id"]:
        for a in soup.find_all("a", href=True):
            href = urljoin(page_url, str(a["href"]).strip())
            parsed = parse_arxiv_url(href)
            if parsed:
                meta["arxiv_id"] = parsed[0]
                break

    return meta


def _verified_open_pdf(pdf_metadata: dict[str, Any], record: dict[str, Any]) -> bool:
    url = record.get("pdf_url")
    if not isinstance(url, str):
        return False
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None:
            return False
    except ValueError:
        return False
    authors = pdf_metadata["authors"]
    candidate_authors = record["authors"]
    seq_ratio, token_f1 = compute_title_similarity(pdf_metadata["title"], record["title"])
    if seq_ratio < 0.98 or token_f1 < 0.96:
        return False
    return is_high_confidence_paper_match(
        pdf_metadata["title"], authors, record["title"], candidate_authors,
        pdf_metadata=pdf_metadata, cand_abstract=record.get("abstract", ""),
    ) and bool(
        extract_author_surnames(authors + pdf_metadata.get("byline_authors", []))
        & extract_author_surnames(candidate_authors)
        or _matching_abstracts(pdf_metadata["abstract"], record.get("abstract", ""))
    )


async def _match_non_arxiv_to_arxiv(
    *,
    title: str,
    authors: list[str],
    arxiv_id_hint: str | None = None,
    doi_hint: str | None = None,
    client: httpx.AsyncClient | None = None,
    resolver: ResolverFn | None = None,
    rate_limiter: Any = None,
    pdf_metadata: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Find the latest arXiv record, or a verified open PDF for a PDF input."""

    def matches(entry: dict[str, Any]) -> bool:
        return (not title and pdf_metadata is None) or is_high_confidence_paper_match(
            title, authors, entry["title"], entry["authors"],
            pdf_metadata=pdf_metadata, cand_abstract=entry.get("abstract", ""),
        )

    # 1. Explicit arXiv ID hint (e.g., page link, PDF stamp, or arXiv DOI) -> verify with title if available
    if arxiv_id_hint:
        entry = await query_arxiv_by_id(
            arxiv_id_hint, client=client, resolver=resolver, rate_limiter=rate_limiter
        )
        if entry and matches(entry):
            return entry

    lookups = {}
    if title:
        lookups["arxiv"] = search_arxiv_by_title(
            title, authors, client=client, resolver=resolver, rate_limiter=rate_limiter, pdf_metadata=pdf_metadata,
        )
        lookups["s2_title"] = query_semantic_scholar_by_title(
            title, authors, client=client, resolver=resolver, pdf_metadata=pdf_metadata,
        )
    if doi_hint:
        lookups["s2_doi"] = query_semantic_scholar_by_doi(doi_hint, client=client, resolver=resolver)
        if title and pdf_metadata is not None:
            lookups["crossref"] = query_crossref_doi(doi_hint, client=client, resolver=resolver)
    tasks = {name: asyncio.create_task(lookup) for name, lookup in lookups.items()}
    group = asyncio.gather(*tasks.values(), return_exceptions=True)
    try:
        if arxiv := tasks.get("arxiv"):
            direct, = await asyncio.gather(arxiv, return_exceptions=True)
            if isinstance(direct, dict) and direct:
                return direct
        results = await group
    finally:
        if not group.done():
            for task in tasks.values():
                task.cancel()
            await asyncio.gather(*tasks.values(), return_exceptions=True)
    records = {name: result for name, result in zip(lookups, results, strict=True) if isinstance(result, dict)}

    s2_records = [records.get("s2_doi"), records.get("s2_title")]
    ids = dict.fromkeys(record["arxiv_id"] for record in s2_records if record and record.get("arxiv_id"))
    entries = await asyncio.gather(*(
        query_arxiv_by_id(arxiv_id, client=client, resolver=resolver, rate_limiter=rate_limiter)
        for arxiv_id in ids if arxiv_id != arxiv_id_hint
    ), return_exceptions=True)
    for entry in entries:
        if isinstance(entry, dict) and entry and matches(entry):
            return entry

    if pdf_metadata is not None and title:
        for record in s2_records:
            if record and _verified_open_pdf(pdf_metadata, record):
                return {**record, "arxiv_id": None}
        if record := records.get("crossref"):
            if is_academic_doi_record(record) and _verified_open_pdf(pdf_metadata, record):
                return {**record, "doi": doi_hint, "academic_doi_verified": True}
    return None


def _resolved_pdf(
    *,
    input_raw: str,
    input_kind: InputKind,
    original_url: str | None,
    path: Path,
    digest: str,
    metadata: dict[str, Any],
    matched: dict[str, Any] | None,
) -> ResolvedInput:
    entry = matched or {}
    base_id = entry.get("arxiv_id")
    version = entry.get("arxiv_version")
    latest_id = f"{base_id}{version or ''}" if base_id else None
    verified_doi = entry.get("doi") if entry.get("academic_doi_verified") else None
    canonical_key = (
        f"arxiv:{base_id}" if base_id else f"doi:{verified_doi.lower()}" if verified_doi else f"sha256:{digest}"
    )
    return ResolvedInput(
        input_raw=input_raw,
        input_kind=input_kind,
        canonical_key=canonical_key,
        arxiv_id=base_id,
        arxiv_version=version,
        doi=entry.get("doi") or metadata.get("doi"),
        original_url=original_url,
        pdf_url=f"https://arxiv.org/pdf/{latest_id}.pdf" if latest_id else entry.get("pdf_url") or original_url,
        html_url=f"https://arxiv.org/html/{latest_id}" if latest_id else None,
        origin_pdf_path=path,
        title_hint=entry.get("title") or metadata.get("title") or (path.stem if input_kind == "pdf_upload" else None),
        authors_hint=list(entry.get("authors") or metadata.get("authors") or []),
        abstract_hint=entry.get("abstract") or metadata.get("abstract", ""),
        year_hint=entry.get("year") or (infer_year_from_arxiv_id(base_id) if base_id else None),
        venue_hint=entry.get("venue"),
        citation_count=entry.get("citation_count"),
        academic_doi_verified=bool(verified_doi),
    )


def _stage_pdf_bytes(pdf_bytes: bytes, digest: str, data_dir: Path | None) -> Path:
    """Stage a private copy so concurrent ingests can move or discard it independently."""
    root = (data_dir or DATA_DIR).resolve()
    uploads_dir = root / "uploads"
    uploads_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = uploads_dir / f"{digest}_{uuid4().hex}.pdf"
    tmp = target.with_suffix(".tmp")
    try:
        tmp.write_bytes(pdf_bytes)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


async def _resolve_arxiv_canonical(
    *,
    base_id: str,
    input_raw: str,
    input_kind: InputKind,
    original_url: str | None = None,
    client: httpx.AsyncClient | None = None,
    resolver: ResolverFn | None = None,
    rate_limiter: Any = None,
) -> ResolvedInput:
    """Resolve an arXiv base ID to its latest version and metadata via arXiv API."""
    entry = await query_arxiv_by_id(
        base_id, client=client, resolver=resolver, rate_limiter=rate_limiter
    )
    latest_version: str | None = entry["arxiv_version"] if entry else None
    latest_id = f"{base_id}{latest_version}" if latest_version else base_id

    return ResolvedInput(
        input_raw=input_raw,
        input_kind=input_kind,
        canonical_key=f"arxiv:{base_id}",
        arxiv_id=base_id,
        arxiv_version=latest_version,
        doi=entry.get("doi") if entry else None,
        original_url=original_url,
        pdf_url=f"https://arxiv.org/pdf/{latest_id}.pdf",
        html_url=f"https://arxiv.org/html/{latest_id}",
        origin_pdf_path=None,
        title_hint=entry.get("title") if entry else None,
        authors_hint=list(entry.get("authors") or []) if entry else [],
        abstract_hint=entry.get("abstract", "") if entry else "",
        year_hint=(entry.get("year") if entry else None) or infer_year_from_arxiv_id(base_id),
    )


async def _resolve_direct_pdf_bytes(
    *,
    pdf_bytes: bytes,
    raw_input: str,
    original_url: str,
    data_dir: Path | None,
    client: httpx.AsyncClient | None = None,
    resolver: ResolverFn | None = None,
    rate_limiter: Any = None,
) -> ResolvedInput:
    digest = hashlib.sha256(pdf_bytes).hexdigest()
    pdf_meta = await asyncio.to_thread(extract_pdf_metadata, pdf_bytes)

    matched = await _match_non_arxiv_to_arxiv(
        title=pdf_meta["title"],
        authors=pdf_meta["authors"],
        arxiv_id_hint=pdf_meta.get("arxiv_id"),
        doi_hint=pdf_meta.get("doi"),
        client=client,
        resolver=resolver,
        rate_limiter=rate_limiter,
        pdf_metadata=pdf_meta,
    )
    staging = asyncio.create_task(asyncio.to_thread(_stage_pdf_bytes, pdf_bytes, digest, data_dir))
    try:
        staged_path = await asyncio.shield(staging)
    except asyncio.CancelledError:
        with suppress(OSError):
            (await staging).unlink(missing_ok=True)
        raise

    return _resolved_pdf(
        input_raw=raw_input,
        input_kind="pdf_url",
        original_url=original_url,
        path=staged_path, digest=digest, metadata=pdf_meta, matched=matched,
    )


# ---------------------------------------------------------------------------
# Public Entry Point: `resolve_input`
# ---------------------------------------------------------------------------


async def resolve_input(
    raw_input: str,
    *,
    upload_pdf_path: Path | None = None,
    data_dir: Path | None = None,
    client: httpx.AsyncClient | None = None,
    resolver: ResolverFn | None = None,
    rate_limiter: Any = None,
) -> ResolvedInput:
    """Resolve any user input (arXiv URL/ID, OpenReview, DOI, conference/PDF URL, local PDF)."""
    owns_client = client is None
    if client is None:
        client = httpx.AsyncClient(
            follow_redirects=False,
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )
    try:
        return await _resolve_input(
            raw_input, upload_pdf_path=upload_pdf_path, data_dir=data_dir,
            client=client, resolver=resolver, rate_limiter=rate_limiter,
        )
    finally:
        if owns_client:
            await client.aclose()


async def _resolve_input(
    raw_input: str,
    *,
    upload_pdf_path: Path | None,
    data_dir: Path | None,
    client: httpx.AsyncClient,
    resolver: ResolverFn | None,
    rate_limiter: Any,
) -> ResolvedInput:
    cleaned = (raw_input or "").strip()

    # 1. Local uploaded PDF
    if upload_pdf_path is not None:
        pdf_path = Path(upload_pdf_path).resolve()
        if not pdf_path.exists():
            raise FileNotFoundError(f"Uploaded PDF does not exist: {pdf_path}")

        digest = await asyncio.to_thread(_compute_file_sha256, pdf_path)
        pdf_meta = await asyncio.to_thread(extract_pdf_metadata, pdf_path)
        matched = await _match_non_arxiv_to_arxiv(
            title=pdf_meta["title"],
            authors=pdf_meta["authors"],
            arxiv_id_hint=pdf_meta.get("arxiv_id"),
            doi_hint=pdf_meta.get("doi"),
            client=client,
            resolver=resolver,
            rate_limiter=rate_limiter,
            pdf_metadata=pdf_meta,
        )
        return _resolved_pdf(
            input_raw=cleaned or pdf_path.name,
            input_kind="pdf_upload",
            original_url=None,
            path=pdf_path, digest=digest, metadata=pdf_meta, matched=matched,
        )

    if not cleaned:
        raise ValueError("Input cannot be empty")

    # 2. Bare arXiv ID (new or old style, strips old vN)
    bare_arxiv = parse_arxiv_id(cleaned)
    if bare_arxiv is not None:
        base_id, _ = bare_arxiv
        return await _resolve_arxiv_canonical(
            base_id=base_id,
            input_raw=cleaned,
            input_kind="arxiv_id",
            original_url=f"https://arxiv.org/abs/{base_id}",
            client=client,
            resolver=resolver,
            rate_limiter=rate_limiter,
        )

    # 3. arXiv / ar5iv URL (strips old vN)
    url_arxiv = parse_arxiv_url(cleaned)
    if url_arxiv is not None:
        base_id, _ = url_arxiv
        return await _resolve_arxiv_canonical(
            base_id=base_id,
            input_raw=cleaned,
            input_kind="arxiv_url",
            original_url=cleaned,
            client=client,
            resolver=resolver,
            rate_limiter=rate_limiter,
        )

    # 4. DOI (bare, doi:, or doi.org URL)
    doi = parse_doi(cleaned)
    if doi is not None:
        m_arxiv_doi = _ARXIV_DOI_RE.match(doi)
        if m_arxiv_doi:
            base_id = m_arxiv_doi.group("id")
            res = await _resolve_arxiv_canonical(
                base_id=base_id,
                input_raw=cleaned,
                input_kind="doi",
                original_url=f"https://doi.org/{doi}",
                client=client,
                resolver=resolver,
                rate_limiter=rate_limiter,
            )
            res.doi = doi
            return res

        cr, s2 = await asyncio.gather(
            query_crossref_doi(doi, client=client, resolver=resolver),
            query_semantic_scholar_by_doi(doi, client=client, resolver=resolver),
        )
        title_hint = (cr or {}).get("title") or (s2 or {}).get("title") or None
        authors_hint = (cr or {}).get("authors") or (s2 or {}).get("authors") or []
        abstract_hint = (cr or {}).get("abstract") or (s2 or {}).get("abstract") or ""
        year_hint = (cr or {}).get("year") or (s2 or {}).get("year")
        venue_hint = (cr or {}).get("venue") or (s2 or {}).get("venue")
        citation_count = next(
            (
                count
                for source in (s2, cr)
                if type(count := (source or {}).get("citation_count")) is int and count >= 0
            ),
            None,
        )
        pdf_url = (s2 or {}).get("pdf_url") or (cr or {}).get("pdf_url")
        orig_url = (cr or {}).get("url") or f"https://doi.org/{doi}"

        matched = await _match_non_arxiv_to_arxiv(
            title=title_hint or "",
            authors=authors_hint,
            arxiv_id_hint=(s2 or {}).get("arxiv_id"),
            doi_hint=None,
            client=client,
            resolver=resolver,
            rate_limiter=rate_limiter,
        )
        if matched:
            base_id = matched["arxiv_id"]
            ver = matched.get("arxiv_version")
            latest_id = f"{base_id}{ver}" if ver else base_id
            return ResolvedInput(
                input_raw=cleaned,
                input_kind="doi",
                canonical_key=f"arxiv:{base_id}",
                arxiv_id=base_id,
                arxiv_version=ver,
                doi=doi,
                original_url=orig_url,
                pdf_url=pdf_url or f"https://arxiv.org/pdf/{latest_id}.pdf",
                html_url=f"https://arxiv.org/html/{latest_id}",
                origin_pdf_path=None,
                title_hint=matched.get("title") or title_hint,
                authors_hint=list(matched.get("authors") or authors_hint),
                abstract_hint=matched.get("abstract") or abstract_hint,
                year_hint=matched.get("year") or year_hint,
                venue_hint=venue_hint,
                citation_count=citation_count,
            )

        return ResolvedInput(
            input_raw=cleaned,
            input_kind="doi",
            canonical_key=f"doi:{doi.lower()}",
            arxiv_id=None,
            arxiv_version=None,
            doi=doi,
            original_url=orig_url,
            pdf_url=pdf_url,
            html_url=None,
            origin_pdf_path=None,
            title_hint=title_hint,
            authors_hint=authors_hint,
            abstract_hint=abstract_hint,
            year_hint=year_hint,
            venue_hint=venue_hint,
            citation_count=citation_count,
            academic_doi_verified=is_academic_doi_record(cr),
        )

    # 5. OpenReview URL (`/forum?id=...` or `/pdf?id=...`)
    or_parsed = parse_openreview_id(cleaned)
    if or_parsed is not None:
        forum_id, is_pdf_link = or_parsed
        or_pdf_url = f"https://openreview.net/pdf?id={forum_id}"
        or_meta = await _fetch_openreview_metadata(forum_id, client=client, resolver=resolver)
        title_hint = or_meta.get("title") or None
        authors_hint = list(or_meta.get("authors") or [])
        abstract_hint = or_meta.get("abstract", "")
        year_hint = or_meta.get("year")
        venue_hint = or_meta.get("venue")

        matched = await _match_non_arxiv_to_arxiv(
            title=title_hint or "",
            authors=authors_hint,
            client=client,
            resolver=resolver,
            rate_limiter=rate_limiter,
        )
        if matched:
            base_id = matched["arxiv_id"]
            ver = matched.get("arxiv_version")
            latest_id = f"{base_id}{ver}" if ver else base_id
            return ResolvedInput(
                input_raw=cleaned,
                input_kind="pdf_url" if is_pdf_link else "html_url",
                canonical_key=f"arxiv:{base_id}",
                arxiv_id=base_id,
                arxiv_version=ver,
                doi=matched.get("doi"),
                original_url=cleaned,
                pdf_url=f"https://arxiv.org/pdf/{latest_id}.pdf" if is_pdf_link else or_pdf_url,
                html_url=f"https://arxiv.org/html/{latest_id}",
                origin_pdf_path=None,
                title_hint=matched.get("title") or title_hint,
                authors_hint=list(matched.get("authors") or authors_hint),
                abstract_hint=matched.get("abstract") or abstract_hint,
                year_hint=matched.get("year") or year_hint,
                venue_hint=venue_hint,
            )

        return ResolvedInput(
            input_raw=cleaned,
            input_kind="pdf_url" if is_pdf_link else "html_url",
            canonical_key=f"openreview:{forum_id}",
            arxiv_id=None,
            arxiv_version=None,
            doi=None,
            original_url=cleaned,
            pdf_url=or_pdf_url,
            html_url=None,
            origin_pdf_path=None,
            title_hint=title_hint,
            authors_hint=authors_hint,
            abstract_hint=abstract_hint,
            year_hint=year_hint,
            venue_hint=venue_hint,
        )

    # 6. General HTTP(S) URL: direct `.pdf` link or conference/publisher page
    parsed_url = urlparse(cleaned)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.hostname:
        raise ValueError(f"Unsupported paper input format: {cleaned!r}")

    path_lower = parsed_url.path.lower()
    looks_like_pdf = path_lower.endswith(".pdf") or "/pdf/" in path_lower
    initial_cap = SAFE_FETCH_MAX_PDF_BYTES if looks_like_pdf else SAFE_FETCH_MAX_HTML_BYTES
    try:
        resp = await safe_fetch(
            cleaned,
            client=client,
            max_bytes=initial_cap,
            resolver=resolver,
        )
    except FetchSizeLimitError:
        if looks_like_pdf:
            raise
        # Non-.pdf URL exceeded HTML cap (20 MB): safely probe first 1 KB to allow only genuine PDFs
        probe = await safe_fetch(
            cleaned,
            client=client,
            max_bytes=SAFE_FETCH_MAX_HTML_BYTES,
            headers={"Range": "bytes=0-1023"},
            resolver=resolver,
        )
        probe_is_pdf = (
            "application/pdf" in probe.content_type.lower()
            or probe.content[:1024].lstrip().startswith(b"%PDF-")
        )
        if not probe_is_pdf:
            raise
        resp = await safe_fetch(
            cleaned,
            client=client,
            max_bytes=SAFE_FETCH_MAX_PDF_BYTES,
            resolver=resolver,
        )

    # Check if URL redirected to an arXiv URL
    redir_arxiv = parse_arxiv_url(resp.url)
    if redir_arxiv is not None:
        base_id, _ = redir_arxiv
        return await _resolve_arxiv_canonical(
            base_id=base_id,
            input_raw=cleaned,
            input_kind="arxiv_url",
            original_url=cleaned,
            client=client,
            resolver=resolver,
            rate_limiter=rate_limiter,
        )

    # Check if response body is a PDF (direct .pdf link or content-type application/pdf)
    is_pdf_resp = (
        "application/pdf" in resp.content_type.lower()
        or resp.content[:1024].lstrip().startswith(b"%PDF-")
    )
    if is_pdf_resp:
        return await _resolve_direct_pdf_bytes(
            pdf_bytes=resp.content,
            raw_input=cleaned,
            original_url=cleaned,
            data_dir=data_dir,
            client=client,
            resolver=resolver,
            rate_limiter=rate_limiter,
        )

    # HTML conference / publisher / blog paper page
    html_text = resp.content.decode("utf-8", errors="replace")
    page_meta = _parse_conference_html_meta(html_text, resp.url)
    title_hint = page_meta.get("title") or None
    authors_hint = list(page_meta.get("authors") or [])
    doi_hint = page_meta.get("doi")
    pdf_url = page_meta.get("pdf_url")

    matched = await _match_non_arxiv_to_arxiv(
        title=title_hint or "",
        authors=authors_hint,
        arxiv_id_hint=page_meta.get("arxiv_id"),
        doi_hint=doi_hint,
        client=client,
        resolver=resolver,
        rate_limiter=rate_limiter,
    )
    if matched:
        base_id = matched["arxiv_id"]
        ver = matched.get("arxiv_version")
        latest_id = f"{base_id}{ver}" if ver else base_id
        return ResolvedInput(
            input_raw=cleaned,
            input_kind="html_url",
            canonical_key=f"arxiv:{base_id}",
            arxiv_id=base_id,
            arxiv_version=ver,
            doi=matched.get("doi") or doi_hint,
            original_url=cleaned,
            pdf_url=pdf_url or f"https://arxiv.org/pdf/{latest_id}.pdf",
            html_url=f"https://arxiv.org/html/{latest_id}",
            origin_pdf_path=None,
            title_hint=matched.get("title") or title_hint,
            authors_hint=list(matched.get("authors") or authors_hint),
            abstract_hint=matched.get("abstract") or page_meta.get("abstract", ""),
            year_hint=matched.get("year") or page_meta.get("year"),
            venue_hint=page_meta.get("venue"),
        )

    # Non-arXiv conference page: compute canonical key from DOI or normalized URL
    if doi_hint:
        canonical_key = f"doi:{doi_hint.lower()}"
    else:
        norm_url = f"{urlparse(resp.url).hostname.lower()}{urlparse(resp.url).path.rstrip('/')}"  # type: ignore[union-attr]
        if urlparse(resp.url).query:
            norm_url += f"?{urlparse(resp.url).query}"
        url_hash = hashlib.sha256(norm_url.encode("utf-8")).hexdigest()[:24]
        canonical_key = f"url:{url_hash}"

    # Only use direct HTML rendering if no PDF link or page itself looks like a structured HTML paper
    direct_html_url = resp.url if (page_meta.get("is_latexml") or not pdf_url) else None

    return ResolvedInput(
        input_raw=cleaned,
        input_kind="html_url",
        canonical_key=canonical_key,
        arxiv_id=None,
        arxiv_version=None,
        doi=doi_hint,
        original_url=cleaned,
        pdf_url=pdf_url,
        html_url=direct_html_url,
        origin_pdf_path=None,
        title_hint=title_hint,
        authors_hint=authors_hint,
        abstract_hint=page_meta.get("abstract", ""),
        year_hint=page_meta.get("year"),
        venue_hint=page_meta.get("venue"),
    )
