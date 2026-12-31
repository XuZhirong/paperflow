"""Rate-limited arXiv/remote fetcher, anti-fake-200 guard, and offline asset solidification."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import mimetypes
import os
import posixpath
import re
import shutil
import time
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse
from uuid import uuid4
from weakref import WeakKeyDictionary

import httpx
from bs4 import BeautifulSoup, Tag
from lxml import etree

from backend.config import (
    ARXIV_MIN_INTERVAL_SEC,
    DATA_DIR,
    SAFE_FETCH_MAX_ASSET_BYTES,
    SAFE_FETCH_MAX_HTML_BYTES,
    SAFE_FETCH_MAX_PDF_BYTES,
    SAFE_FETCH_MAX_REDIRECTS,
    SAFE_FETCH_MAX_TEX_BYTES,
    SAFE_FETCH_TIMEOUT_SEC,
    get_paper_assets_dir,
    get_paper_dir,
)
from backend.schemas import (
    PaperBlock,
    QualityIssue,
    QualityReport,
    RenderMode,
    SourceKind,
    TocItem,
)
from backend.security import (
    ResolverFn,
    SafeFetchResult,
    safe_fetch,
    sanitize_and_scope_css,
    sanitize_html,
)

from .dom_extractor import (
    extract_blocks_and_quality,
    extract_document_metadata,
    normalize_paper_title,
    reconcile_toc_with_pdf_outline,
)
from .integrity import (
    TEX_PDF_SAME_VERSION,
    _read_pdf_scan,
    tex_matches_origin_pdf,
    verify_cross_source_integrity,
)
from .pdf_visuals import _visual_block_kind, align_blocks_with_pdf_visuals
from .pymupdf_lock import PYMUPDF_LOCK, open_pdf
from .resolver import (
    ResolvedInput,
    _compute_file_sha256,
    infer_year_from_arxiv_id,
    parse_arxiv_url,
)
from .tex_engine import TexContext, extract_tex_context

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global ArXiv Rate Limiter (>= 3.0s spacing across arxiv.org / export / ar5iv)
# ---------------------------------------------------------------------------


def is_arxiv_url(url: str) -> bool:
    """Return True if URL targets arxiv.org, export.arxiv.org, ar5iv.labs.arxiv.org, or *.arxiv.org."""
    host = (urlparse(url).hostname or "").strip().rstrip(".").lower()
    return host == "arxiv.org" or host.endswith(".arxiv.org") or host == "ar5iv.org"


class ArxivRateLimiter:
    """Global async rate limiter enforcing >= `min_interval` seconds between arXiv requests."""

    def __init__(
        self,
        min_interval: float = ARXIV_MIN_INTERVAL_SEC,
        *,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        self.min_interval = float(min_interval)
        self._clock = clock or time.monotonic
        self._sleep = sleep or asyncio.sleep
        self._last_request_at: float | None = None
        self._locks: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = WeakKeyDictionary()

    def _get_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        lock = self._locks.get(loop)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[loop] = lock
        return lock

    async def wait(self) -> float:
        """Wait until at least `min_interval` seconds have elapsed since the previous arXiv call."""
        lock = self._get_lock()
        async with lock:
            waited = 0.0
            now = self._clock()
            if self._last_request_at is not None:
                elapsed = now - self._last_request_at
                remaining = self.min_interval - elapsed
                if remaining > 0:
                    await self._sleep(remaining)
                    waited = remaining
            self._last_request_at = self._clock()
            return waited

    def reset(self) -> None:
        self._last_request_at = None


_GLOBAL_ARXIV_LIMITER = ArxivRateLimiter(min_interval=ARXIV_MIN_INTERVAL_SEC)


def get_arxiv_rate_limiter() -> ArxivRateLimiter:
    """Return the process-wide arXiv rate limiter singleton."""
    return _GLOBAL_ARXIV_LIMITER


async def rate_limited_safe_fetch(
    url: str,
    *,
    client: httpx.AsyncClient | None = None,
    max_bytes: int = SAFE_FETCH_MAX_HTML_BYTES,
    timeout: float = SAFE_FETCH_TIMEOUT_SEC,
    max_redirects: int = SAFE_FETCH_MAX_REDIRECTS,
    headers: dict[str, str] | None = None,
    resolver: ResolverFn | None = None,
    rate_limiter: ArxivRateLimiter | None = None,
) -> SafeFetchResult:
    """Execute `safe_fetch`, applying `ArxivRateLimiter` spacing for all arXiv/ar5iv hosts."""
    if is_arxiv_url(url):
        limiter = rate_limiter or get_arxiv_rate_limiter()
        await limiter.wait()
    return await safe_fetch(
        url,
        client=client,
        max_bytes=max_bytes,
        timeout=timeout,
        max_redirects=max_redirects,
        headers=headers,
        resolver=resolver,
    )


# ---------------------------------------------------------------------------
# Anti-Fake-200 LaTeXML Guard
# ---------------------------------------------------------------------------

_LTX_ROOT_MARKER_RE = re.compile(
    r"""class\s*=\s*["'][^"']*\b(?:ltx_document|ltx_page_main)\b[^"']*["']""",
    re.IGNORECASE,
)
_NO_HTML_STUB_RE = re.compile(
    r"(?:html\s+is\s+not\s+available|no\s+html\s+(?:for|available)|could\s+not\s+convert|failed\s+to\s+convert|conversion\s+failed|not\s+yet\s+available\s+in\s+html)",
    re.IGNORECASE,
)


def _has_substantive_semantic_html(soup: BeautifulSoup) -> bool:
    """Return True when HTML contains clean semantic paper markup (`<article>`, `<main>`, `<section>`) with prose."""
    # Reject arXiv `/abs/` landing page markup when no real paper article/section exists
    containers = [
        tag
        for tag in soup.find_all(["article", "main", "section"])
        if isinstance(tag, Tag)
        and tag.find_parent(["nav", "header", "footer", "aside"]) is None
    ]
    if not containers:
        return False

    # Use outermost semantic roots so nested <section> inside <article> isn't double-counted
    outer_roots = [c for c in containers if not any(anc in containers for anc in c.parents)]
    if soup.select_one("#abs, #abs-outer") is not None and not any(
        c.name.lower() in {"article", "section"} for c in containers
    ):
        return False

    para_lengths: list[int] = []
    heading_count = 0
    total_chars = 0
    all_text_parts: list[str] = []

    for root in outer_roots:
        for h in root.find_all(["h1", "h2", "h3", "h4"]):
            if (
                isinstance(h, Tag)
                and h.find_parent(["nav", "header", "footer"]) is None
                and " ".join(h.get_text(" ", strip=True).split())
            ):
                heading_count += 1
        for p in root.find_all("p"):
            if not isinstance(p, Tag) or p.find_parent(["nav", "header", "footer", "script", "style"]) is not None:
                continue
            txt = " ".join(p.get_text(" ", strip=True).split())
            if len(txt) >= 20:
                para_lengths.append(len(txt))
                total_chars += len(txt)
                all_text_parts.append(txt)

        # Also recognize clean semantic containers holding direct substantive prose without `<p>` wrappers
        if not para_lengths:
            clone = BeautifulSoup(str(root), "lxml")
            for noise in list(clone.find_all(["nav", "header", "footer", "script", "style"])):
                if not getattr(noise, "decomposed", False):
                    noise.decompose()
            raw_txt = " ".join(clone.get_text(" ", strip=True).split())
            if len(raw_txt) >= 180 and (heading_count >= 1 or len(root.find_all("section")) >= 1):
                total_chars += len(raw_txt)
                all_text_parts.append(raw_txt)

    if total_chars < 80:
        return False

    combined_sample = " ".join(all_text_parts)
    if len(combined_sample) < 1200 and _NO_HTML_STUB_RE.search(combined_sample):
        return False

    # Accept >= 2 substantive paragraphs (>= 80 total chars), OR 1 long paragraph (>= 120 chars) + heading/section
    if len(para_lengths) >= 2 and total_chars >= 80:
        return True
    if len(para_lengths) == 1 and para_lengths[0] >= 120 and (heading_count >= 1 or len(containers) >= 2):
        return True
    return bool(total_chars >= 180 and (heading_count >= 1 or len(containers) >= 2))


def is_valid_latexml_html(
    final_url: str,
    status_code: int,
    content_type: str,
    html_text: str,
) -> tuple[bool, str]:
    """Validate fetched paper HTML: reject fake-200 `/abs/` redirects/stubs; accept LaTeXML or semantic HTML."""
    if status_code != 200:
        return False, f"HTTP {status_code}"

    ct = (content_type or "").lower()
    if "application/pdf" in ct:
        return False, "Response is PDF, not HTML"

    parsed = urlparse(final_url)
    path_lower = parsed.path.lower()
    if "/abs/" in path_lower or path_lower.endswith("/abs"):
        return False, f"Redirected to /abs/ abstract page ({final_url})"

    if not html_text or len(html_text) < 100:
        return False, "Empty or truncated HTML payload"

    # Fast check + authoritative DOM check for `.ltx_document` / `.ltx_page_main`
    if _LTX_ROOT_MARKER_RE.search(html_text):
        return True, "ok"

    soup = BeautifulSoup(html_text, "lxml")
    if soup.select_one(".ltx_document, .ltx_page_main") is not None:
        return True, "ok"

    # Accept clean semantic HTML (<article>, <main>, <section>) with substantive paper prose
    if _has_substantive_semantic_html(soup):
        return True, "ok"

    return False, "Missing paper document structure (no LaTeXML or semantic <article>/<main>/<section> content)"


# ---------------------------------------------------------------------------
# Offline Asset Solidification (Images + CSS with recursive `@import`)
# ---------------------------------------------------------------------------

_CSS_IMPORT_RE = re.compile(
    r"""@import\s+(?:url\(\s*['"]?([^'")]+?)['"]?\s*\)|['"]([^'"]+?)['"])\s*([^;]*);""",
    re.IGNORECASE,
)

_ALLOWED_ASSET_EXTS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg", ".avif", ".bmp"}
)


def _guess_image_ext(url: str, content_type: str) -> str:
    path_ext = posixpath.splitext(urlparse(url).path)[1].lower()
    if path_ext in _ALLOWED_ASSET_EXTS:
        return path_ext
    ct_base = content_type.split(";", 1)[0].strip().lower()
    ct_map = {
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/jpg": ".jpg",
        "image/webp": ".webp",
        "image/gif": ".gif",
        "image/svg+xml": ".svg",
        "image/avif": ".avif",
    }
    if ct_base in ct_map:
        return ct_map[ct_base]
    guessed = mimetypes.guess_extension(ct_base) or ""
    if guessed.lower() in _ALLOWED_ASSET_EXTS:
        return guessed.lower()
    return ".png"


_SVG_NS = "http://www.w3.org/2000/svg"
_SVG_ALLOWED_TAGS: frozenset[str] = frozenset("""
    svg g defs symbol use image path rect circle ellipse line polyline polygon text tspan
    textpath switch marker mask clippath pattern lineargradient radialgradient stop filter
    feblend fecolormatrix fecomponenttransfer fecomposite feconvolvematrix fediffuselighting
    fedisplacementmap fedistantlight fedropshadow feflood fefunca fefuncb fefuncg fefuncr
    fegaussianblur femerge femergenode femorphology feoffset fepointlight fespecularlighting
    fespotlight fetile feturbulence title desc metadata
""".split())
_SVG_BLOCKED_ATTRS: frozenset[str] = frozenset({
    "action", "formaction", "srcdoc", "ping", "manifest", "background", "poster", "data",
    "codebase", "archive", "profile", "http-equiv", "contenteditable", "autofocus",
    "attributionsrc", "sizes", "xml:base", "base", "longdesc", "lowsrc", "dynsrc",
    "src", "srcset",
})
_SVG_CSS_ATTRS: frozenset[str] = frozenset({
    "style", "fill", "stroke", "filter", "mask", "clip-path", "marker", "marker-start",
    "marker-mid", "marker-end", "cursor", "color-profile",
})
_SVG_LOCAL_FRAGMENT = re.compile(r"#[A-Za-z0-9_.:-]+")
_SVG_URL_CSS = re.compile(r"url\s*\(\s*(['\"]?)([^)'\"]*)\1\s*\)", re.IGNORECASE)
_SVG_UNSAFE_CSS = re.compile(
    r"@(?!media\b|supports\b)[\w-]+|(?:image|image-set|src|expression|paint)\s*\("
    r"|behavior\s*:|-moz-binding|[\\\x00]",
    re.IGNORECASE,
)
_SVG_ALLOWED_ATTR_NS: frozenset[str | None] = frozenset(
    {None, "http://www.w3.org/1999/xlink", "http://www.w3.org/XML/1998/namespace"}
)


_SVG_CSS_STRING_OR_COMMENT_RE = re.compile(
    r"""(?P<str>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|(?P<comment>/\*.*?\*/)""",
    re.DOTALL,
)
_SVG_CSS_CUSTOM_PROP_RE = re.compile(
    r"(--[A-Za-z0-9_-]{1,64})\s*:\s*([^;{}]{1,120})",
)
_SVG_SAFE_VAR_VALUE_RE = re.compile(
    r"^(?:#[0-9a-fA-F]{3,8}|[A-Za-z]{1,32}|(?:rgb|rgba|hsl|hsla)\([0-9.,%\s/+-]{1,64}\)|[0-9.+-]{1,16}(?:px|em|rem|%)?)$",
)
_SVG_VAR_CALL_RE = re.compile(
    r"var\(\s*(--[A-Za-z0-9_-]{1,64})\s*(?:,\s*([^()]{1,120}))?\)",
    re.IGNORECASE,
)


def _strip_css_at_blocks(css: str) -> str:
    """Drop nested @media/@supports/... blocks so only base default declarations remain."""
    out: list[str] = []
    i = 0
    n = len(css)
    while i < n:
        if css[i] == "@":
            brace = css.find("{", i)
            semi = css.find(";", i)
            if semi != -1 and (brace == -1 or semi < brace):
                i = semi + 1
                continue
            if brace != -1:
                depth = 1
                j = brace + 1
                while j < n and depth > 0:
                    if css[j] == "{":
                        depth += 1
                    elif css[j] == "}":
                        depth -= 1
                    j += 1
                i = j
                continue
        out.append(css[i])
        i += 1
    return "".join(out)


def _extract_svg_css_vars(root: etree._Element) -> dict[str, str]:
    """Extract safe base custom property definitions from <style> blocks before stripping <style>."""
    props: dict[str, str] = {}
    for element in root.iter():
        if not isinstance(element.tag, str):
            continue
        qname = etree.QName(element)
        if qname.localname.lower() != "style" or qname.namespace not in {None, _SVG_NS}:
            continue
        raw_css = "".join(element.itertext())
        cleaned = re.sub(r"/\*.*?\*/", "", raw_css, flags=re.DOTALL)
        base_css = _strip_css_at_blocks(cleaned)
        for match in _SVG_CSS_CUSTOM_PROP_RE.finditer(base_css):
            name = match.group(1).strip()
            val = re.sub(r"\s*!important\s*$", "", match.group(2).strip(), flags=re.IGNORECASE).strip()
            if _SVG_SAFE_VAR_VALUE_RE.fullmatch(val):
                props[name] = val
    return props


def _inline_svg_css_vars(value: str, props: dict[str, str]) -> str:
    if "var(" not in value.lower():
        return value

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        fallback = (match.group(2) or "").strip()
        if name in props:
            return props[name]
        if fallback and _SVG_SAFE_VAR_VALUE_RE.fullmatch(fallback):
            return fallback
        return match.group(0)

    resolved = value
    for _ in range(3):
        updated = _SVG_VAR_CALL_RE.sub(replace, resolved)
        if updated == resolved:
            break
        resolved = updated
    return resolved


def _is_safe_svg_css(text: str) -> bool:
    css = _SVG_CSS_STRING_OR_COMMENT_RE.sub(lambda m: m.group("str") or "", text)
    return (
        not _SVG_UNSAFE_CSS.search(css)
        and not re.search(r"url\s*\(", _SVG_URL_CSS.sub("", css), re.IGNORECASE)
        and all(_SVG_LOCAL_FRAGMENT.fullmatch(match[2].strip()) for match in _SVG_URL_CSS.finditer(css))
    )


def _sanitize_svg_bytes(svg_bytes: bytes) -> bytes:
    """Strictly sanitize downloaded SVG assets using hardened lxml XML parsing and allowlists."""
    parser = etree.XMLParser(
        resolve_entities=False,
        no_network=True,
        load_dtd=False,
        huge_tree=False,
        remove_pis=True,
        remove_comments=True,
    )
    try:
        root = etree.fromstring(svg_bytes, parser=parser)
    except (etree.XMLSyntaxError, ValueError) as exc:
        raise ValueError("Invalid SVG XML payload") from exc

    if not isinstance(root.tag, str) or root.tag not in {"svg", f"{{{_SVG_NS}}}svg"}:
        raise ValueError("Expected a standalone SVG root element")

    dtd = root.getroottree().docinfo.internalDTD
    if dtd is not None and dtd.entities():
        raise ValueError("SVG internal DTD entities are not allowed")

    css_vars = _extract_svg_css_vars(root)

    for element in list(root.iter()):
        if not isinstance(element.tag, str):
            parent = element.getparent()
            if parent is not None:
                parent.remove(element)
            continue
        qname = etree.QName(element)
        local_name = qname.localname.lower()
        if local_name not in _SVG_ALLOWED_TAGS or qname.namespace not in {None, _SVG_NS}:
            parent = element.getparent()
            if parent is not None:
                parent.remove(element)
            continue
        for attr, value in list(element.attrib.items()):
            attr_qname = etree.QName(attr)
            local_attr = attr_qname.localname.lower()
            if local_attr in _SVG_CSS_ATTRS or local_attr in {"color", "stop-color", "flood-color", "lighting-color"}:
                resolved = _inline_svg_css_vars(value, css_vars)
                if resolved != value:
                    value = resolved
                    element.attrib[attr] = resolved
            if (
                local_attr.startswith("on")
                or local_attr in _SVG_BLOCKED_ATTRS
                or attr_qname.namespace not in _SVG_ALLOWED_ATTR_NS
                or (local_attr == "href" and not _SVG_LOCAL_FRAGMENT.fullmatch(value.strip()))
                or (local_attr in _SVG_CSS_ATTRS and not _is_safe_svg_css(value))
            ):
                del element.attrib[attr]

    return etree.tostring(root, encoding="utf-8")


async def _fetch_and_inline_css(
    css_url: str,
    *,
    visited: set[str],
    depth: int = 0,
    max_depth: int = 3,
    client: httpx.AsyncClient | None = None,
    resolver: ResolverFn | None = None,
    rate_limiter: ArxivRateLimiter | None = None,
    load_css: Callable[[str], Awaitable[tuple[bytes, str] | None]] | None = None,
) -> str:
    """Safely download a CSS stylesheet and recursively inline `@import` rules."""
    if depth > max_depth or css_url in visited:
        return ""
    parsed = urlparse(css_url)
    if parsed.scheme not in {"http", "https"}:
        return ""

    visited.add(css_url)
    try:
        if load_css is not None:
            loaded = await load_css(css_url)
        else:
            res = await rate_limited_safe_fetch(
                css_url,
                client=client,
                max_bytes=SAFE_FETCH_MAX_ASSET_BYTES,
                resolver=resolver,
                rate_limiter=rate_limiter,
            )
            loaded = (res.content, res.url) if res.status_code == 200 and res.content else None
    except Exception as exc:
        logger.debug("Skipping remote CSS %s: %s", css_url, exc)
        return ""
    if loaded is None:
        return ""

    data, base_css_url = loaded
    raw_css = data.decode("utf-8", errors="replace")

    out_chunks: list[str] = []
    last_idx = 0
    for match in _CSS_IMPORT_RE.finditer(raw_css):
        out_chunks.append(raw_css[last_idx : match.start()])
        last_idx = match.end()

        target = (match.group(1) or match.group(2) or "").strip()
        media = (match.group(3) or "").strip()
        if not target or media.lower() == "print":
            continue
        imported_url = urljoin(base_css_url, target)
        inlined = await _fetch_and_inline_css(
            imported_url,
            visited=visited,
            depth=depth + 1,
            max_depth=max_depth,
            client=client,
            resolver=resolver,
            rate_limiter=rate_limiter,
            load_css=load_css,
        )
        if inlined:
            if media and media.lower() not in {"all", "screen"}:
                out_chunks.append(f"@media {media} {{\n{inlined}\n}}")
            else:
                out_chunks.append(inlined)

    out_chunks.append(raw_css[last_idx:])
    return "\n".join(out_chunks)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@dataclass(slots=True)
class _HtmlAssetPlan:
    soup: BeautifulSoup
    effective_base_url: str
    stylesheet_urls: list[str]
    inline_styles: list[str]
    media_urls: list[str]


def _extract_html_asset_plan(html_str: str, response_url: str) -> _HtmlAssetPlan:
    """Parse HTML off the event loop and collect stylesheet + media URLs for solidification."""
    soup = BeautifulSoup(html_str or "", "lxml")

    effective_base_url = response_url
    base_tag = soup.find("base", href=True)
    if isinstance(base_tag, Tag) and base_tag.get("href"):
        effective_base_url = urljoin(response_url, str(base_tag["href"]).strip())
        base_tag.decompose()

    stylesheet_urls: list[str] = []
    for link in list(soup.find_all("link")):
        if not isinstance(link, Tag) or getattr(link, "decomposed", False):
            continue
        rels = (
            [r.lower() for r in (link.get("rel") or [])]
            if isinstance(link.get("rel"), list)
            else [str(link.get("rel") or "").lower()]
        )
        if "stylesheet" not in rels:
            continue
        href = str(link.get("href") or "").strip()
        media = str(link.get("media") or "").strip().lower()
        link.decompose()
        if not href or media == "print":
            continue
        abs_css_url = urljoin(effective_base_url, href)
        if abs_css_url not in stylesheet_urls:
            stylesheet_urls.append(abs_css_url)

    inline_styles: list[str] = []
    for style_tag in list(soup.find_all("style")):
        if not isinstance(style_tag, Tag) or getattr(style_tag, "decomposed", False):
            continue
        inline_css = style_tag.get_text() or ""
        style_tag.decompose()
        if inline_css.strip():
            inline_styles.append(inline_css)

    for tag in soup.find_all(["object", "embed"]):
        src = str(tag.get("data" if tag.name == "object" else "src") or "").strip()
        media_type = str(tag.get("type") or "").split(";", 1)[0].strip().lower()
        try:
            ext = posixpath.splitext(urlparse(src).path)[1].lower()
        except ValueError:
            continue
        if ext == ".pdf" or media_type == "application/pdf":
            if (fallback := tag.find("img")) is not None:
                if tag.get("id") and not fallback.get("id"):
                    fallback["id"] = tag["id"]
                tag.replace_with(fallback.extract())
            elif tag.find_parent(["figure", "table"]) or tag.find_parent(
                class_=re.compile(r"^ltx_(?:figure|table|float(?:_.*)?|listing)$")
            ):
                marker = soup.new_tag("div", attrs={
                    "class": "pf-missing-visual", "data-missing-visual": "pdf_object",
                })
                if tag.get("id"):
                    marker["id"] = tag["id"]
                tag.replace_with(marker)
        elif src and (
            media_type.startswith("image/") or ext in _ALLOWED_ASSET_EXTS or "ltx_graphics" in tag.get("class", [])
        ):
            img = soup.new_tag("img", attrs={
                key: tag[key] for key in ("id", "class", "width", "height", "style", "alt") if key in tag.attrs
            })
            img["src"] = src
            tag.replace_with(img)

    media_urls: list[str] = []
    seen_media: set[str] = set()

    def _queue_media(raw_url: str) -> None:
        cleaned = raw_url.strip()
        if not cleaned or cleaned.startswith("#"):
            return
        lower = cleaned.lower()
        if lower.startswith(("data:", "javascript:", "vbscript:", "file:")):
            return
        try:
            abs_url = urljoin(effective_base_url, cleaned)
            scheme = urlparse(abs_url).scheme
        except ValueError:
            return
        if scheme in {"http", "https"} and abs_url not in seen_media:
            seen_media.add(abs_url)
            media_urls.append(abs_url)

    for tag in soup.find_all(["img", "source", "image"]):
        if not isinstance(tag, Tag):
            continue
        name = tag.name.lower()
        if name in {"img", "source"}:
            src_val = tag.get("src")
            if isinstance(src_val, str) and src_val.strip():
                _queue_media(src_val)
            srcset_val = tag.get("srcset")
            if isinstance(srcset_val, str) and srcset_val.strip():
                for entry in srcset_val.split(","):
                    part = entry.strip()
                    if part:
                        _queue_media(part.split()[0])
        elif name == "image":
            for attr in ("href", "xlink:href"):
                val = tag.get(attr)
                if isinstance(val, str) and val.strip():
                    _queue_media(val)

    return _HtmlAssetPlan(
        soup=soup,
        effective_base_url=effective_base_url,
        stylesheet_urls=stylesheet_urls,
        inline_styles=inline_styles,
        media_urls=media_urls,
    )


def _rewrite_media_urls(
    soup: BeautifulSoup, lookup: Callable[[str], str | None],
) -> None:
    for tag in soup.find_all(["img", "source", "image"]):
        if not isinstance(tag, Tag):
            continue
        name = tag.name.lower()
        attrs = ("src",) if name in {"img", "source"} else ("href", "xlink:href")
        for attr in attrs:
            val = tag.get(attr)
            if isinstance(val, str) and val.strip():
                if rewritten := lookup(val):
                    tag[attr] = rewritten
                else:
                    tag.attrs.pop(attr, None)

        srcset_val = tag.get("srcset")
        if name in {"img", "source"} and isinstance(srcset_val, str) and srcset_val.strip():
            new_entries: list[str] = []
            for entry in srcset_val.split(","):
                tokens = entry.split()
                if tokens and (rewritten := lookup(tokens[0])):
                    new_entries.append(" ".join([rewritten, *tokens[1:]]))
            if new_entries:
                tag["srcset"] = ", ".join(new_entries)
            else:
                tag.attrs.pop("srcset", None)


def _rewrite_solidified_html(
    soup: BeautifulSoup,
    effective_base_url: str,
    url_to_local: dict[str, str],
) -> str:
    """Rewrite asset URLs and relative links on parsed soup off the event loop."""

    def _lookup_rewritten(raw_url: str) -> str | None:
        cleaned = raw_url.strip()
        if not cleaned or cleaned.startswith("#"):
            return cleaned
        lower = cleaned.lower()
        if lower.startswith("data:"):
            return cleaned
        if lower.startswith(("javascript:", "vbscript:", "file:")):
            return None
        try:
            return url_to_local.get(urljoin(effective_base_url, cleaned))
        except ValueError:
            return None

    _rewrite_media_urls(soup, _lookup_rewritten)

    for anchor in soup.find_all("a", href=True):
        if not isinstance(anchor, Tag):
            continue
        href = str(anchor["href"]).strip()
        if not href or href.startswith(("#", "http://", "https://", "mailto:", "javascript:", "vbscript:")):
            continue
        anchor["href"] = urljoin(effective_base_url, href)

    return str(soup)


def _find_cached_asset(assets_dir: Path, digest: str) -> Path | None:
    """Return an existing solidified local asset file for `digest` if already cached on disk."""
    for ext in _ALLOWED_ASSET_EXTS:
        candidate = assets_dir / f"img_{digest}{ext}"
        if candidate.exists() and candidate.stat().st_size > 0:
            return candidate
    return None


async def _solidify_css(
    plan: _HtmlAssetPlan,
    assets_dir: Path,
    *,
    client: httpx.AsyncClient | None,
    resolver: ResolverFn | None,
    rate_limiter: ArxivRateLimiter | None,
    load_css: Callable[[str], Awaitable[tuple[bytes, str] | None]] | None = None,
) -> str | None:
    css_parts: list[str] = []
    visited_css: set[str] = set()

    async def inline_url(url: str, visited: set[str]) -> str:
        return await _fetch_and_inline_css(
            url, visited=visited, client=client, resolver=resolver,
            rate_limiter=rate_limiter, load_css=load_css,
        )

    if load_css is None:
        for url in plan.stylesheet_urls:
            if inlined_css := await inline_url(url, visited_css):
                css_parts.append(inlined_css)
    else:
        # Separate import trees preserve stylesheet order regardless of download completion.
        styles = await asyncio.gather(*(inline_url(url, set()) for url in plan.stylesheet_urls))
        css_parts.extend(style for style in styles if style)

    for inline_css in plan.inline_styles:
        expanded_chunks: list[str] = []
        last_idx = 0
        for match in _CSS_IMPORT_RE.finditer(inline_css):
            expanded_chunks.append(inline_css[last_idx : match.start()])
            last_idx = match.end()
            target = (match.group(1) or match.group(2) or "").strip()
            if target:
                abs_imp = urljoin(plan.effective_base_url, target)
                expanded_chunks.append(await inline_url(abs_imp, visited_css))
        expanded_chunks.append(inline_css[last_idx:])
        css_parts.append("\n".join(expanded_chunks))

    if css_parts:
        combined_css = "\n\n".join(css_parts)
        scoped_css = await asyncio.to_thread(sanitize_and_scope_css, combined_css, ".paper-canvas")
        if scoped_css.strip():
            css_file = assets_dir / "scoped.css"
            await asyncio.to_thread(_atomic_write_bytes, css_file, scoped_css.encode("utf-8"))
            return str(css_file)
    return None


async def _download_html_image(
    paper_id: str,
    assets_dir: Path,
    url: str,
    *,
    client: httpx.AsyncClient | None,
    resolver: ResolverFn | None,
    rate_limiter: ArxivRateLimiter | None,
) -> str | None:
    digest = _url_digest(url)
    cached = _find_cached_asset(assets_dir, digest)
    if cached is not None:
        return f"/api/papers/{paper_id}/assets/{cached.name}"
    try:
        res = await rate_limited_safe_fetch(
            url, client=client, max_bytes=SAFE_FETCH_MAX_ASSET_BYTES,
            resolver=resolver, rate_limiter=rate_limiter,
        )
        if res.status_code != 200 or not res.content:
            return None
        ext = _guess_image_ext(res.url, res.content_type)
        rel_path = f"img_{digest}{ext}"
        data = res.content
        if ext == ".svg" or "svg" in res.content_type.lower():
            data = await asyncio.to_thread(_sanitize_svg_bytes, data)
        await asyncio.to_thread(_atomic_write_bytes, assets_dir / rel_path, data)
        return f"/api/papers/{paper_id}/assets/{rel_path}"
    except Exception as exc:
        logger.debug("Failed to solidify asset %s: %s", url, exc)
        return None


def _url_digest(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]


_PENDING_ASSET_RE = re.compile(r"/api/papers/[\w-]+/assets/_pending_[0-9a-f]{16}", re.ASCII)


def _static_css_cache_path(url: str, cache_dir: Path | None) -> Path | None:
    if cache_dir is None:
        return None
    parsed = urlparse(url)
    if (parsed.hostname == "arxiv.org" and parsed.path.startswith("/static/")) or (
        parsed.hostname == "ar5iv.labs.arxiv.org" and parsed.path.startswith("/assets/")
    ):
        return cache_dir / f"{hashlib.sha256(url.encode('utf-8')).hexdigest()}.css"
    return None


async def _defer_html_assets(
    paper_id: str,
    html: str,
    response_url: str,
    *,
    assets_dir: Path,
    css_cache_dir: Path | None,
    client: httpx.AsyncClient,
    resolver: ResolverFn | None,
    rate_limiter: ArxivRateLimiter | None,
) -> tuple[str, str | None, dict[str, str]]:
    plan = await asyncio.to_thread(_extract_html_asset_plan, html, response_url)
    non_arxiv = asyncio.Semaphore(8)
    arxiv = asyncio.Lock()
    loaded: dict[str, tuple[bytes, str] | None] = {}
    locks: dict[str, asyncio.Lock] = {}

    async def load_css(url: str) -> tuple[bytes, str] | None:
        async with locks.setdefault(url, asyncio.Lock()):
            if url in loaded:
                return loaded[url]
            cache_path = _static_css_cache_path(url, css_cache_dir)
            if cache_path is not None:
                with suppress(OSError):
                    if cached := await asyncio.to_thread(cache_path.read_bytes):
                        loaded[url] = (cached, url)
                        return loaded[url]
            async with arxiv if is_arxiv_url(url) else non_arxiv:
                res = await rate_limited_safe_fetch(
                    url, client=client, max_bytes=SAFE_FETCH_MAX_ASSET_BYTES,
                    resolver=resolver, rate_limiter=rate_limiter,
                )
            result = (res.content, res.url) if res.status_code == 200 and res.content else None
            # Only cache a response at its original URL so relative imports keep their base.
            if result is not None and cache_path is not None and res.url == url:
                with suppress(OSError):
                    await asyncio.to_thread(_atomic_write_bytes, cache_path, res.content)
            loaded[url] = result
            return result

    scoped_css = await _solidify_css(
        plan, assets_dir, client=client, resolver=resolver, rate_limiter=rate_limiter, load_css=load_css,
    )
    url_to_pending = {url: f"/api/papers/{paper_id}/assets/_pending_{_url_digest(url)}" for url in plan.media_urls}
    rewritten = await asyncio.to_thread(
        _rewrite_solidified_html, plan.soup, plan.effective_base_url, url_to_pending,
    )
    return rewritten, scoped_css, {pending: url for url, pending in url_to_pending.items()}


def _surviving_pending_paths(blocks: list[PaperBlock]) -> set[str]:
    return {
        path
        for block in blocks
        for fragment in (block.en_html, *(ph.raw_html for ph in block.placeholders))
        for path in _PENDING_ASSET_RE.findall(fragment)
    }


def _rewrite_pending_blocks(blocks: list[PaperBlock], downloaded: dict[str, str | None]) -> None:
    def rewrite(fragment: str) -> tuple[str, bool]:
        if not _PENDING_ASSET_RE.search(fragment):
            return fragment, False
        missing = False

        def lookup(url: str) -> str | None:
            nonlocal missing
            url = url.strip()
            if not _PENDING_ASSET_RE.fullmatch(url):
                return url
            local = downloaded.get(url)
            missing |= local is None
            return local

        soup = BeautifulSoup(fragment, "lxml")
        _rewrite_media_urls(soup, lookup)
        # Restore SVG attribute casing after parsing the modified fragment.
        return sanitize_html(str(soup)), missing

    for block in blocks:
        block.en_html, missing = rewrite(block.en_html)
        for ph in block.placeholders:
            ph.raw_html, missing_placeholder = rewrite(ph.raw_html)
            missing |= missing_placeholder
        if missing and _visual_block_kind(block) is not None:
            block.dom_attrs["data-missing-visual"] = "true"


async def _solidify_pending_assets(
    paper_id: str,
    blocks: list[PaperBlock],
    pending_map: dict[str, str],
    quality_report: QualityReport,
    *,
    assets_dir: Path,
    client: httpx.AsyncClient,
    resolver: ResolverFn | None,
    rate_limiter: ArxivRateLimiter | None,
) -> None:
    surviving = await asyncio.to_thread(_surviving_pending_paths, blocks)
    if not surviving:
        return
    downloaded: dict[str, str | None] = {}
    sem = asyncio.Semaphore(8)
    urls = {path: url for path, url in pending_map.items() if path in surviving}

    async def download(path: str, url: str) -> None:
        downloaded[path] = await _download_html_image(
            paper_id, assets_dir, url, client=client, resolver=resolver, rate_limiter=rate_limiter,
        )

    async def download_non_arxiv(path: str, url: str) -> None:
        async with sem:
            await download(path, url)

    async def download_arxiv() -> None:
        for path, url in urls.items():
            if is_arxiv_url(url):
                await download(path, url)

    await asyncio.gather(
        download_arxiv(),
        *(download_non_arxiv(path, url) for path, url in urls.items() if not is_arxiv_url(url)),
    )
    await asyncio.to_thread(_rewrite_pending_blocks, blocks, downloaded)

    failed_urls = [url for path, url in urls.items() if downloaded[path] is None]
    quality_report.assets_saved += len(downloaded) - len(failed_urls)
    quality_report.assets_failed += len(failed_urls)
    if failed_urls:
        quality_report.issues.append(QualityIssue(
            code="asset_download_failed",
            severity="warn",
            message=f"{len(failed_urls)} remote asset(s) failed to solidify offline",
            count=len(failed_urls),
            sample=failed_urls[0],
        ))


# ---------------------------------------------------------------------------
# BibTeX Generation & Origin PDF Preservation
# ---------------------------------------------------------------------------


def _escape_bibtex_value(val: str) -> str:
    return " ".join((val or "").replace("{", "\\{").replace("}", "\\}").split())


def build_bibtex(
    *,
    title: str,
    authors: list[str],
    year: int | None,
    arxiv_id: str | None,
    doi: str | None,
    url: str | None,
    venue: str | None = None,
) -> str | None:
    """Synthesize a clean BibTeX entry from acquired metadata."""
    if not title:
        return None

    first_surname = "paper"
    if authors:
        tokens = re.findall(r"[A-Za-z]+", authors[0])
        if tokens:
            first_surname = tokens[-1].lower()
    first_word = "work"
    title_words = [w.lower() for w in re.findall(r"[A-Za-z]{3,}", title) if w.lower() not in {"the", "for", "with", "from", "using"}]
    if title_words:
        first_word = title_words[0]
    cite_year = str(year) if year else "nd"
    cite_key = f"{first_surname}{cite_year}{first_word}"

    entry_type = "article" if (arxiv_id or venue) else "misc"
    lines = [f"@{entry_type}{{{cite_key},"]
    lines.append(f"  title = {{{_escape_bibtex_value(title)}}},")
    if authors:
        author_str = " and ".join(_escape_bibtex_value(a) for a in authors)
        lines.append(f"  author = {{{author_str}}},")
    if year:
        lines.append(f"  year = {{{year}}},")
    if arxiv_id:
        lines.append(f"  journal = {{arXiv preprint arXiv:{arxiv_id}}},")
        lines.append(f"  eprint = {{{arxiv_id}}},")
        lines.append("  archivePrefix = {arXiv},")
    elif venue:
        lines.append(f"  journal = {{{_escape_bibtex_value(venue)}}},")
    if doi:
        lines.append(f"  doi = {{{doi}}},")
    final_url = url or (f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else None)
    if final_url:
        lines.append(f"  url = {{{final_url}}},")
    lines[-1] = lines[-1].rstrip(",")
    lines.append("}")
    return "\n".join(lines)


def _copy_file_atomic(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if src.resolve() == dst.resolve():
        return dst
    tmp = dst.with_name(f".{dst.name}.{uuid4().hex}.tmp")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
    return dst


def _readable_pdf(content: bytes) -> bool:
    if not content[:1024].lstrip().startswith(b"%PDF-"):
        return False
    try:
        with open_pdf(stream=content, filetype="pdf") as doc, PYMUPDF_LOCK:
            return doc.is_pdf and not doc.needs_pass and doc.page_count > 0 and doc.load_page(0) is not None
    except (RuntimeError, ValueError):
        return False


def _origin_from_url(path: Path, url: str) -> bool:
    try:
        source, digest = path.with_suffix(".pdf.source").read_text("ascii").split()
        return source == hashlib.sha256(url.encode()).hexdigest() and digest == _compute_file_sha256(path)
    except (OSError, ValueError):
        return False


def _store_downloaded_pdf(path: Path, content: bytes, url: str) -> None:
    _atomic_write_bytes(path, content)
    # Bind the source URL to these bytes so a subsequent replacement invalidates it.
    source = hashlib.sha256(url.encode()).hexdigest()
    digest = hashlib.sha256(content).hexdigest()
    with suppress(OSError):
        _atomic_write_bytes(path.with_suffix(".pdf.source"), f"{source} {digest}\n".encode("ascii"))


async def _persist_local_pdf(origin: Path, source: Path | None) -> Path | None:
    if origin.is_file() and origin.stat().st_size > 0:
        return origin
    if source is not None and source.is_file() and source.stat().st_size > 0:
        return await asyncio.to_thread(_copy_file_atomic, source, origin)
    return None


async def ensure_origin_pdf(
    paper_id: str,
    resolved: ResolvedInput,
    *,
    data_dir: Path | None = None,
    client: httpx.AsyncClient | None = None,
    resolver: ResolverFn | None = None,
    rate_limiter: ArxivRateLimiter | None = None,
) -> Path | None:
    """Prepare origin.pdf, retaining a local copy until a verified replacement is ready."""
    paper_dir = get_paper_dir(paper_id, data_dir=data_dir)
    paper_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    origin_pdf = paper_dir / "origin.pdf"

    local = await _persist_local_pdf(origin_pdf, resolved.origin_pdf_path)
    preferred = resolved.preferred_pdf_url
    if local and (not preferred or await asyncio.to_thread(_origin_from_url, local, preferred)):
        return local

    arxiv_pdf_url = (
        f"https://arxiv.org/pdf/{resolved.arxiv_id}{resolved.arxiv_version or ''}.pdf"
        if resolved.arxiv_id else None
    )
    urls = (preferred,) if local else (
        preferred, resolved.pdf_url, arxiv_pdf_url,
        resolved.original_url if resolved.input_kind == "pdf_url" else None,
    )
    for pdf_url in dict.fromkeys(urls):
        if not pdf_url:
            continue
        try:
            res = await rate_limited_safe_fetch(
                pdf_url,
                client=client,
                max_bytes=SAFE_FETCH_MAX_PDF_BYTES,
                resolver=resolver,
                rate_limiter=rate_limiter,
            )
            if res.status_code == 200 and await asyncio.to_thread(_readable_pdf, res.content):
                await asyncio.to_thread(_store_downloaded_pdf, origin_pdf, res.content, pdf_url)
                return origin_pdf
        except Exception as exc:
            logger.warning("Failed to download origin PDF from %s: %s", pdf_url, exc)

    return local


# ---------------------------------------------------------------------------
# Public AcquiredPaperSources & Multi-Source Acquisition Orchestrator
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class AcquiredPaperSources:
    """Complete Stage-1 acquisition output handed off to API / TranslationPipeline."""

    paper_id: str
    resolved: ResolvedInput
    source_kind: SourceKind
    source_url: str | None
    title: str
    authors: list[str]
    abstract_en: str
    year: int | None
    arxiv_id: str | None
    arxiv_version: str | None
    doi: str | None
    bibtex: str | None
    quality_report: QualityReport
    blocks: list[PaperBlock]
    toc: list[TocItem]
    tex_context: TexContext | None
    tex_source_path: str | None
    origin_pdf_path: str | None
    scoped_css_path: str | None
    available_modes: list[RenderMode]
    recommended_mode: RenderMode
    fallback_reason: str | None = None


async def _fetch_arxiv_tex_source(
    paper_id: str,
    latest_id: str,
    *,
    paper_dir: Path,
    origin_pdf_path: Path | None,
    client: httpx.AsyncClient | None = None,
    resolver: ResolverFn | None = None,
    rate_limiter: ArxivRateLimiter | None = None,
) -> tuple[TexContext | None, str | None, Path | None]:
    """Fetch `https://arxiv.org/e-print/<latest_id>`, extract TeX context safely."""
    eprint_url = f"https://arxiv.org/e-print/{latest_id}"
    try:
        res = await rate_limited_safe_fetch(
            eprint_url,
            client=client,
            max_bytes=SAFE_FETCH_MAX_TEX_BYTES,
            resolver=resolver,
            rate_limiter=rate_limiter,
        )
    except Exception as exc:
        logger.warning("Failed to fetch arXiv e-print %s: %s", eprint_url, exc)
        return None, None, origin_pdf_path

    if res.status_code != 200 or not res.content:
        return None, None, origin_pdf_path

    # PDF-only arXiv submission: preserve as origin.pdf only if user hasn't supplied one
    if res.content[:1024].lstrip().startswith(b"%PDF-"):
        target_pdf = paper_dir / "origin.pdf"
        if origin_pdf_path is None and not target_pdf.exists():
            await asyncio.to_thread(_atomic_write_bytes, target_pdf, res.content)
            origin_pdf_path = target_pdf
        return None, None, origin_pdf_path

    ext = ".tar.gz" if res.content.startswith(b"\x1f\x8b") else ".tex"
    tex_file = paper_dir / f"source{ext}"
    await asyncio.to_thread(_atomic_write_bytes, tex_file, res.content)

    try:
        tex_ctx = await asyncio.to_thread(extract_tex_context, tex_file)
    except Exception as exc:
        logger.warning("Failed to extract TeX context from %s: %s", tex_file, exc)
        return None, None, origin_pdf_path

    if not tex_ctx.full_text and not tex_ctx.macros:
        return None, None, origin_pdf_path

    return tex_ctx, str(tex_file), origin_pdf_path


async def acquire_paper_sources(
    paper_id: str,
    resolved: ResolvedInput,
    *,
    data_dir: Path | None = None,
    client: httpx.AsyncClient | None = None,
    resolver: ResolverFn | None = None,
    rate_limiter: ArxivRateLimiter | None = None,
) -> AcquiredPaperSources:
    """Acquire HTML (with offline asset solidification), `.tex` context, `origin.pdf`, and visual alignment.

    When HTML passes quality checks, `origin.pdf` is fetched eagerly (non-fatal if unavailable)
    so PDF-anchored visual cropping can upgrade figures & tables immediately. When HTML fails
    quality checks or is unavailable, `origin.pdf` is fetched immediately for BabelDOC fallback.
    """
    owns_client = client is None
    css_cache_dir = (data_dir or DATA_DIR).resolve() / "cache" / "css" if owns_client and resolver is None else None
    if client is None:
        client = httpx.AsyncClient(
            follow_redirects=False,
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )
    try:
        return await _acquire_paper_sources(
            paper_id, resolved, data_dir=data_dir, client=client, resolver=resolver,
            rate_limiter=rate_limiter, css_cache_dir=css_cache_dir,
        )
    finally:
        if owns_client:
            await client.aclose()


async def _acquire_paper_sources(
    paper_id: str,
    resolved: ResolvedInput,
    *,
    data_dir: Path | None,
    client: httpx.AsyncClient,
    resolver: ResolverFn | None,
    rate_limiter: ArxivRateLimiter | None,
    css_cache_dir: Path | None,
) -> AcquiredPaperSources:
    paper_dir = get_paper_dir(paper_id, data_dir=data_dir)
    paper_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    # Resolve a supplied PDF before HTML and TeX tools use it for alignment.
    origin_pdf_file: Path | None = None
    existing_origin = paper_dir / "origin.pdf"
    had_origin = existing_origin.is_file() or resolved.origin_pdf_path is not None
    if had_origin and resolved.preferred_pdf_url:
        origin_pdf_file = await ensure_origin_pdf(
            paper_id, resolved, data_dir=data_dir, client=client, resolver=resolver, rate_limiter=rate_limiter,
        )
    else:
        origin_pdf_file = await _persist_local_pdf(existing_origin, resolved.origin_pdf_path)

    latest_id: str | None = None
    if resolved.arxiv_id:
        latest_id = (
            f"{resolved.arxiv_id}{resolved.arxiv_version}"
            if resolved.arxiv_version
            else resolved.arxiv_id
        )

    # 1. Probe HTML candidates (arXiv official HTML > ar5iv HTML > direct HTML)
    raw_html: str | None = None
    final_html_url: str | None = None
    chosen_source_kind: SourceKind = (
        "local_pdf" if (resolved.origin_pdf_path or resolved.input_kind == "pdf_upload") else "pdf_only"
    )
    html_probe_notes: list[str] = []

    if resolved.arxiv_id and latest_id:
        probes: list[tuple[str, SourceKind]] = [
            (f"https://arxiv.org/html/{latest_id}", "arxiv_html"),
            (f"https://ar5iv.labs.arxiv.org/html/{latest_id}", "ar5iv_html"),
        ]
        if resolved.arxiv_version:
            # Fallback unversioned ar5iv probe if latest version not yet indexed on ar5iv
            probes.append((f"https://ar5iv.labs.arxiv.org/html/{resolved.arxiv_id}", "ar5iv_html"))

        for probe_url, kind in probes:
            try:
                res = await rate_limited_safe_fetch(
                    probe_url,
                    client=client,
                    max_bytes=SAFE_FETCH_MAX_HTML_BYTES,
                    resolver=resolver,
                    rate_limiter=rate_limiter,
                )
                decoded = res.content.decode("utf-8", errors="replace")
                ok, reason = is_valid_latexml_html(res.url, res.status_code, res.content_type, decoded)
                if ok:
                    raw_html = decoded
                    final_html_url = res.url
                    chosen_source_kind = kind
                    break
                html_probe_notes.append(f"{kind} rejected ({reason})")
            except Exception as exc:
                html_probe_notes.append(f"{kind} error ({exc})")

    elif resolved.html_url:
        try:
            res = await rate_limited_safe_fetch(
                resolved.html_url,
                client=client,
                max_bytes=SAFE_FETCH_MAX_HTML_BYTES,
                resolver=resolver,
                rate_limiter=rate_limiter,
            )
            if res.status_code == 200 and "application/pdf" not in res.content_type.lower():
                decoded = res.content.decode("utf-8", errors="replace")
                if len(decoded.strip()) >= 200:
                    raw_html = decoded
                    final_html_url = res.url
                    chosen_source_kind = "html_direct"
        except Exception as exc:
            html_probe_notes.append(f"html_direct error ({exc})")

    # 2. Fetch `.tex` source whenever arXiv ID is available
    tex_context: TexContext | None = None
    tex_source_path: str | None = None
    if resolved.arxiv_id and latest_id:
        tex_context, tex_source_path, origin_pdf_file = await _fetch_arxiv_tex_source(
            paper_id,
            latest_id,
            paper_dir=paper_dir,
            origin_pdf_path=origin_pdf_file,
            client=client,
            resolver=resolver,
            rate_limiter=rate_limiter,
        )
    preferred = resolved.preferred_pdf_url

    async def check_origin_revision(path: Path | None) -> tuple[bool, bool]:
        if path is None:
            return False, False
        verified = bool(preferred and await asyncio.to_thread(_origin_from_url, path, preferred))
        # Only a canonical, versioned PDF can establish a revision match by provenance.
        same_revision = bool(
            tex_source_path and resolved.arxiv_version and (
                verified or (
                    not preferred and not had_origin
                    and (
                        not resolved.pdf_url
                        or parse_arxiv_url(resolved.pdf_url) == (resolved.arxiv_id, resolved.arxiv_version)
                    )
                )
            )
        )
        return verified, same_revision

    verified_origin, canonical_tex_revision = await check_origin_revision(origin_pdf_file)
    local_pdf_fallback = bool(preferred and had_origin and origin_pdf_file and not verified_origin)
    if verified_origin and raw_html is None:
        chosen_source_kind = "pdf_only"
    same_version_issue = QualityIssue(
        code=TEX_PDF_SAME_VERSION, severity="ok", message="Original PDF and TeX use the same source revision",
    )

    # 3. Extract HTML with pending media URLs, then solidify only what survives alignment.
    blocks: list[PaperBlock] = []
    toc: list[TocItem] = []
    scoped_css_path: str | None = None
    html_meta: dict[str, Any] = {}
    fallback_reason: str | None = None

    if raw_html is not None and final_html_url is not None:
        html_meta = await asyncio.to_thread(extract_document_metadata, raw_html)
        assets_dir = get_paper_assets_dir(paper_id, data_dir=data_dir)
        html_with_pending, scoped_css_path, pending_map = await _defer_html_assets(
            paper_id, raw_html, final_html_url, assets_dir=assets_dir, css_cache_dir=css_cache_dir,
            client=client, resolver=resolver, rate_limiter=rate_limiter,
        )

        printed_toc_titles: list[str] = []
        blocks, toc, quality_report = await asyncio.to_thread(
            extract_blocks_and_quality,
            paper_id,
            html_with_pending,
            source_kind=chosen_source_kind,
            source_url=final_html_url,
            abstract_en=resolved.abstract_hint or html_meta.get("abstract_en", ""),
            printed_toc_titles=printed_toc_titles,
        )
        quality_report.has_tex_source = tex_source_path is not None

        tex_archive = Path(tex_source_path) if tex_source_path else None
        pdf_scan: dict[str, Any] = {}
        # A translated upload may have different page counts and layouts from arXiv HTML.
        html_pdf = None if local_pdf_fallback else origin_pdf_file
        if quality_report.passed:
            # Eagerly fetch origin.pdf (non-fatal) so PDF-anchored figure/table crops run immediately
            if origin_pdf_file is None:
                try:
                    origin_pdf_file = await ensure_origin_pdf(
                        paper_id,
                        resolved,
                        data_dir=data_dir,
                        client=client,
                        resolver=resolver,
                        rate_limiter=rate_limiter,
                    )
                except Exception as exc:
                    logger.warning("Eager origin.pdf fetch skipped for %s: %s", paper_id, exc)
                _, canonical_tex_revision = await check_origin_revision(origin_pdf_file)
                html_pdf = origin_pdf_file

            if blocks:
                try:
                    visual_tex_archive = None
                    if canonical_tex_revision and html_pdf is not None:
                        # Check the text before Tier 1 can write any assets. Media integrity is
                        # checked again after the pending HTML assets have been resolved.
                        try:
                            pdf_scan = await asyncio.to_thread(_read_pdf_scan, html_pdf)
                        except (OSError, RuntimeError, ValueError):
                            logger.debug("Initial PDF scan unavailable for %s", paper_id)
                        pdf_issues = await asyncio.to_thread(
                            verify_cross_source_integrity, paper_id, blocks,
                            origin_pdf_path=html_pdf, data_dir=data_dir, pdf_scan_cache=pdf_scan,
                        )
                        if tex_matches_origin_pdf([same_version_issue, *quality_report.issues, *pdf_issues]):
                            visual_tex_archive = tex_archive
                    blocks, visual_report = await asyncio.to_thread(
                        align_blocks_with_pdf_visuals,
                        paper_id,
                        blocks,
                        pdf_path=html_pdf,
                        tex_archive_path=visual_tex_archive,
                        data_dir=data_dir,
                        pdf_scan_out=pdf_scan,
                        pdf_scan_cache=pdf_scan,
                    )
                    if visual_report.upgraded_count > 0:
                        quality_report.assets_saved += visual_report.upgraded_count
                except Exception as exc:
                    logger.warning("PDF/TeX visual alignment skipped for %s: %s", paper_id, exc)

        await _solidify_pending_assets(
            paper_id, blocks, pending_map, quality_report, assets_dir=assets_dir,
            client=client, resolver=resolver, rate_limiter=rate_limiter,
        )
        toc = await asyncio.to_thread(
            reconcile_toc_with_pdf_outline, blocks, toc,
            pdf_path=html_pdf, printed_toc_titles=printed_toc_titles,
        )
        if quality_report.passed:
            quality_report.issues.extend(await asyncio.to_thread(
                verify_cross_source_integrity,
                paper_id,
                blocks,
                tex_source_path=tex_archive,
                origin_pdf_path=html_pdf,
                data_dir=data_dir,
                pdf_scan_cache=pdf_scan,
            ))
        fail_msgs = [issue.message for issue in quality_report.issues if issue.severity == "fail"]
        if fail_msgs:
            quality_report.passed = False
            quality_report.decision = "fallback_babeldoc"

        if quality_report.passed:
            recommended_mode: RenderMode = "html"
            available_modes: list[RenderMode] = ["html"]
            if origin_pdf_file is not None:
                available_modes.append("pdf_origin")
        else:
            fallback_reason = "; ".join(fail_msgs) or "HTML failed quality gate"
            recommended_mode = "pdf_babeldoc"
            if origin_pdf_file is None:
                origin_pdf_file = await ensure_origin_pdf(
                    paper_id,
                    resolved,
                    data_dir=data_dir,
                    client=client,
                    resolver=resolver,
                    rate_limiter=rate_limiter,
                )
                _, canonical_tex_revision = await check_origin_revision(origin_pdf_file)
            available_modes = ["pdf_babeldoc"]
            if origin_pdf_file is not None:
                available_modes.append("pdf_origin")
    else:
        # No usable HTML -> route directly to BabelDOC PDF mode
        fallback_reason = (
            "; ".join(html_probe_notes)
            if html_probe_notes
            else "No HTML representation available for this paper"
        )
        if origin_pdf_file is None:
            origin_pdf_file = await ensure_origin_pdf(
                paper_id,
                resolved,
                data_dir=data_dir,
                client=client,
                resolver=resolver,
                rate_limiter=rate_limiter,
            )
            _, canonical_tex_revision = await check_origin_revision(origin_pdf_file)
        quality_report = QualityReport(
            passed=False,
            decision="fallback_babeldoc",
            source_kind=chosen_source_kind,
            source_url=resolved.original_url or resolved.pdf_url,
            has_tex_source=tex_source_path is not None,
            issues=[
                QualityIssue(
                    code="no_html_source",
                    severity="fail",
                    message=fallback_reason,
                    count=1,
                )
            ],
        )
        recommended_mode = "pdf_babeldoc"
        available_modes = ["pdf_babeldoc"]
        if origin_pdf_file is not None:
            available_modes.append("pdf_origin")

    if (
        canonical_tex_revision and origin_pdf_file
        and tex_matches_origin_pdf([same_version_issue, *quality_report.issues])
    ):
        quality_report.issues.append(same_version_issue)

    # 4. Assemble final metadata & BibTeX
    title = normalize_paper_title(
        html_meta.get("title")
        or resolved.title_hint
        or (f"arXiv:{resolved.arxiv_id}" if resolved.arxiv_id else resolved.input_raw)
    )
    authors_hint = resolved.authors_hint or []
    authors = (
        authors_hint if authors_hint and all(0 < len(name.strip()) <= 160 for name in authors_hint)
        else html_meta.get("authors") or authors_hint
    )
    abstract_en = resolved.abstract_hint or html_meta.get("abstract_en") or ""
    year = (
        html_meta.get("year")
        or resolved.year_hint
        or (infer_year_from_arxiv_id(resolved.arxiv_id) if resolved.arxiv_id else None)
    )
    doi = resolved.doi or html_meta.get("doi")
    source_url = final_html_url or resolved.original_url or resolved.pdf_url

    bibtex = build_bibtex(
        title=title,
        authors=authors,
        year=year,
        arxiv_id=resolved.arxiv_id,
        doi=doi,
        url=resolved.original_url or source_url,
        venue=resolved.venue_hint,
    )

    return AcquiredPaperSources(
        paper_id=paper_id,
        resolved=resolved,
        source_kind=chosen_source_kind,
        source_url=source_url,
        title=title,
        authors=authors,
        abstract_en=abstract_en,
        year=year,
        arxiv_id=resolved.arxiv_id,
        arxiv_version=resolved.arxiv_version,
        doi=doi,
        bibtex=bibtex,
        quality_report=quality_report,
        blocks=blocks,
        toc=toc,
        tex_context=tex_context,
        tex_source_path=tex_source_path,
        origin_pdf_path=str(origin_pdf_file) if origin_pdf_file else None,
        scoped_css_path=scoped_css_path,
        available_modes=available_modes,
        recommended_mode=recommended_mode,
        fallback_reason=fallback_reason,
    )
