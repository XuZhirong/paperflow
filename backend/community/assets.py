"""Portable asset conversion, reference rewriting, and script-free markup."""

from __future__ import annotations

import asyncio
import io
import os
import re
import shutil
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import pymupdf
from bs4 import BeautifulSoup
from bs4.element import Comment
from lxml import etree
from PIL import Image

from ..sources.pymupdf_lock import PYMUPDF_LOCK
from .bundle import MAX_FILE_BYTES, BundleLimitError, CommunityError, asset_path
from .privacy import scrub_text

AssetMapper = Callable[[str], str | None]
_LOCAL_URL = re.compile(r'/api/papers/[A-Za-z0-9_.-]+/assets/[^\s"\'<>),;]+')
_INLINE_URL = re.compile(r'''(?P<external>(?i:https?)://[^\s"'<>]+)|''' + _LOCAL_URL.pattern)
_BLOCKED_TAGS = {
    "script", "foreignobject", "iframe", "frame", "frameset", "object", "embed", "link", "base",
    "form", "input", "textarea", "select", "video", "audio", "source", "track", "meta",
    "applet", "animate", "animatemotion", "animatetransform", "set", "discard", "handler", "template",
}
_IMAGE_TAGS = {"img", "image", "feimage"}
_SVG_RESOURCE_TAGS = _IMAGE_TAGS | {"use", "mpath", "textpath", "pattern", "lineargradient", "radialgradient"}
_SVG_TAGS = frozenset("""
    svg g defs symbol use image path rect circle ellipse line polyline polygon text tspan
    textpath switch marker mask clippath pattern lineargradient radialgradient stop filter
    feblend fecolormatrix fecomponenttransfer fecomposite feconvolvematrix fediffuselighting
    fedisplacementmap fedistantlight fedropshadow feflood fefunca fefuncb fefuncg fefuncr
    fegaussianblur femerge femergenode femorphology feoffset fepointlight fespecularlighting
    fespotlight fetile feturbulence title desc metadata style
""".split())
_HTML_TAGS = _SVG_TAGS | frozenset("""
    html head body title style article section main header footer aside nav div p span
    h1 h2 h3 h4 h5 h6 em strong b i u s strike del ins small big sub sup abbr cite dfn q
    blockquote pre code kbd samp var tt mark bdi bdo br wbr hr ul ol li dl dt dd figure
    figcaption img a table caption thead tbody tfoot colgroup col tr th td details summary
    time address label button ph annotation math semantics mrow mi mn mo mtext mspace ms
    mfrac msqrt mroot mstyle merror mpadded mphantom mfenced menclose msub msup msubsup
    munder mover munderover mmultiscripts mprescripts none mtable mtr mtd mlabeledtr
""".split())
_BLOCKED_ATTRS = {
    "action", "formaction", "srcdoc", "ping", "manifest", "background", "poster", "data", "codebase",
    "archive", "profile", "http-equiv", "contenteditable", "autofocus", "attributionsrc", "sizes",
    "xml:base", "base", "longdesc", "lowsrc", "dynsrc",
}
_LOCAL_FRAGMENT = re.compile(r"#[A-Za-z0-9_.:-]+")
_URL_CSS = re.compile(r"url\s*\(\s*(['\"]?)([^)'\"]*)\1\s*\)", re.IGNORECASE)
_UNSAFE_CSS = re.compile(
    r"@(?!media\b|supports\b)[\w-]+|(?:image|image-set|src|expression|paint)\s*\("
    r"|behavior\s*:|-moz-binding|[\\\x00]", re.IGNORECASE,
)
_CSS_ATTRS = {
    "style", "fill", "stroke", "filter", "mask", "clip-path", "marker", "marker-start",
    "marker-mid", "marker-end", "cursor", "color-profile",
}
_SVG_NS = "http://www.w3.org/2000/svg"

_IMAGE_FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP", ".png": "PNG"}
_MAX_IMAGE_PIXELS = 40_000_000


async def write_in_thread[T](work: Callable[[], T]) -> T:
    """Keep staging files alive until a running writer finishes, even on cancellation."""
    task = asyncio.create_task(asyncio.to_thread(work))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.gather(task, return_exceptions=True)
        raise


def safe_link(value: str, *, allow_fragment: bool = True) -> bool:
    if allow_fragment and value.startswith(("#", "./#")):
        return True
    if re.search(r"[\x00-\x20\x7f\\]", value):
        return False
    try:
        url = urlsplit(value)
        if allow_fragment and url.scheme == "mailto":
            return not (url.netloc or url.query or url.fragment) and bool(re.fullmatch(r"[^@]+@[^@]+", url.path))
        return (
            url.scheme in {"http", "https"} and bool(url.hostname)
            and url.username is None and url.password is None
            and url.port != 0
        )
    except ValueError:
        return False


def _safe_css(text: str) -> bool:
    css = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return not _UNSAFE_CSS.search(css) and not re.search(r"url\s*\(", _URL_CSS.sub("", css), re.IGNORECASE) and all(
        _LOCAL_FRAGMENT.fullmatch(match[2].strip()) for match in _URL_CSS.finditer(css)
    )


def _rewrite_url(value: str, mapper: AssetMapper, *, importing: bool) -> str | None:
    if importing:
        return mapper(value) if value.startswith("assets/") else None
    return mapper(value) if _LOCAL_URL.fullmatch(value) else None


def clean_attrs(
    tag_name: str,
    attrs: dict[str, str],
    mapper: AssetMapper,
    *,
    importing: bool,
    svg: bool = False,
) -> dict[str, str]:
    clean: dict[str, str] = {}
    for name, raw in attrs.items():
        attr = name.lower()
        if attr.rsplit(":", 1)[-1].startswith("on") or attr in _BLOCKED_ATTRS:
            continue
        if attr in {"src", "href", "xlink:href", "srcset"}:
            if attr == "srcset":
                if tag_name in _IMAGE_TAGS:
                    sources = []
                    for item in raw.split(","):
                        parts = item.split()
                        if parts and (url := _rewrite_url(parts[0], mapper, importing=importing)):
                            sources.append(" ".join([url, *parts[1:2]]))
                    if sources:
                        clean[name] = ", ".join(sources)
                continue
            value = _rewrite_url(raw, mapper, importing=importing) if tag_name in _IMAGE_TAGS else None
            if value is not None:
                clean[name] = value
            elif attr in {"href", "xlink:href"} and (
                ((svg or tag_name in _SVG_RESOURCE_TAGS) and _LOCAL_FRAGMENT.fullmatch(raw))
                or (not svg and tag_name == "a" and safe_link(raw))
            ):
                clean[name] = raw
        elif attr == "visual_asset":
            value = mapper(raw)
            if value:
                clean["visual_asset"] = Path(value).name if importing else value
        elif attr not in _CSS_ATTRS or _safe_css(raw):
            clean[name] = raw
    return clean


def clean_html(html: str | None, mapper: AssetMapper, *, importing: bool) -> str | None:
    if html is None or "<" not in html:
        return html
    soup = BeautifulSoup(html, "html.parser")
    for comment in soup.find_all(string=lambda value: isinstance(value, Comment)):
        comment.extract()
    for tag in soup.find_all(True):
        if getattr(tag, "decomposed", False) or tag.attrs is None or not tag.name:
            continue
        name = tag.name.lower().split(":")[-1]
        if name in _BLOCKED_TAGS or (name == "style" and not _safe_css(tag.get_text())):
            tag.decompose()
            continue
        if name not in _HTML_TAGS or name != tag.name:
            tag.unwrap()
            continue
        attrs = {name: " ".join(value) if isinstance(value, list) else str(value) for name, value in tag.attrs.items()}
        cleaned = clean_attrs(name, attrs, mapper, importing=importing, svg=tag.find_parent("svg") is not None)
        if cleaned != attrs:
            for attr in attrs.keys() - cleaned.keys():
                del tag.attrs[attr]
            for attr, value in cleaned.items():
                if value != attrs[attr]:
                    tag.attrs[attr] = value
    return str(soup)


def sanitize_svg(data: bytes) -> bytes:
    try:
        parser = etree.XMLParser(resolve_entities=False, no_network=True, remove_pis=True, remove_comments=True)
        root = etree.fromstring(data, parser)
        if root.tag not in {"svg", f"{{{_SVG_NS}}}svg"} or root.getroottree().docinfo.doctype:
            raise CommunityError("Expected a standalone SVG image")
        for element in list(root.iter()):
            name = etree.QName(element).localname.lower()
            if name not in _SVG_TAGS or etree.QName(element).namespace not in {None, _SVG_NS}:
                element.getparent().remove(element)
                continue
            if name == "style" and not _safe_css("".join(element.itertext())):
                element.getparent().remove(element)
                continue
            for attr, value in list(element.attrib.items()):
                local = etree.QName(attr).localname.lower()
                if (
                    local.startswith("on") or local in _BLOCKED_ATTRS | {"src", "srcset"}
                    or etree.QName(attr).namespace not in {None, "http://www.w3.org/1999/xlink", "http://www.w3.org/XML/1998/namespace"}
                    or local == "href" and not _LOCAL_FRAGMENT.fullmatch(value.strip())
                    or local in _CSS_ATTRS and not _safe_css(value)
                ):
                    del element.attrib[attr]
                else:
                    element.attrib[attr] = scrub_text(value)
            if element.text:
                element.text = scrub_text(element.text)
            if element.tail:
                element.tail = scrub_text(element.tail)
        return etree.tostring(root, encoding="utf-8")
    except (etree.XMLSyntaxError, ValueError) as exc:
        raise CommunityError("Invalid SVG asset") from exc


def validate_asset_file(path: Path, declared_path: str) -> None:
    suffix = Path(asset_path(declared_path)).suffix
    if suffix == ".svg":
        path.write_bytes(sanitize_svg(path.read_bytes()))
        return
    try:
        with Image.open(path, formats=[_IMAGE_FORMATS[suffix]]) as image:
            if image.width * image.height > _MAX_IMAGE_PIXELS:
                raise CommunityError("Community image exceeds the pixel limit")
            image.verify()
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise CommunityError("Invalid community image") from exc


def _transcode(source: Path, destination: Path) -> None:
    with Image.open(source, formats=["PNG", "ICO"]) as image:
        if image.width * image.height > _MAX_IMAGE_PIXELS:
            raise CommunityError("Community image exceeds the pixel limit")
        converted = image.convert("RGBA" if "A" in image.getbands() or "transparency" in image.info else "RGB")
        converted.save(destination, format="WEBP", quality=88)
        if converted.width * converted.height <= 100_000:
            buffer = io.BytesIO()
            converted.save(buffer, format="WEBP", lossless=True)
            if buffer.tell() < destination.stat().st_size:
                destination.write_bytes(buffer.getbuffer())


class ExportAssets:
    def __init__(self, paper_id: str, paper_dir: Path, output: Path) -> None:
        self._prefix = f"/api/papers/{paper_id}/assets/"
        self._source = paper_dir / "assets"
        self._output = output
        self._mapped: dict[str, str | None] = {}
        self._sources: dict[str, Path] = {}
        self._used_folded: set[str] = set()
        self.raw_bytes = 0

    @property
    def paths(self) -> list[str]:
        return sorted(self._sources)

    def rewrite_inline_text(self, text: str) -> str:
        """Rewrite display text using assets already registered by structured references."""
        def replacement(match: re.Match[str]) -> str:
            if match["external"]:
                return match[0]
            url = match[0].partition("?")[0]
            if url.startswith(self._prefix):
                return self._mapped.get("assets/" + url.removeprefix(self._prefix)) or ""
            return ""

        return _INLINE_URL.sub(replacement, text) if _LOCAL_URL.search(text) else text

    def __call__(self, raw: str) -> str | None:
        raw = raw.partition("?")[0]
        if raw.startswith(self._prefix):
            path = "assets/" + raw.removeprefix(self._prefix)
        elif not raw.startswith(("/", "http:", "https:")):
            path = raw if raw.startswith("assets/") else "assets/" + raw
        else:
            return None
        if path not in self._mapped:
            self._mapped[path] = self._register(path)
        return self._mapped[path]

    def _register(self, path: str) -> str | None:
        try:
            asset_path(path, local=True)
        except CommunityError:
            return None
        source = self._source.parent / path
        if not source.is_file() or not source.resolve().is_relative_to(self._source.absolute()):
            return None
        if source.stat().st_size > MAX_FILE_BYTES:
            raise BundleLimitError("Community image exceeds 150 MB")
        suffix = source.suffix.lower()
        output_suffix = ".webp" if suffix in {".png", ".ico"} else suffix
        stem = f"assets/{Path(path).stem[:230]}"
        target = f"{stem}{output_suffix}"
        counter = 1
        while target.casefold() in self._used_folded:
            target = f"{stem}-{counter}{output_suffix}"
            counter += 1
        self._sources[asset_path(target)] = source
        self._used_folded.add(target.casefold())
        return target

    def materialize(self) -> None:
        if not self._sources:
            return
        (self._output / "assets").mkdir(parents=True, exist_ok=True)
        Image.init()
        with ThreadPoolExecutor(max_workers=min(6, len(self._sources), os.cpu_count() or 4)) as executor:
            # Observe errors in registration order even when jobs finish out of order.
            self.raw_bytes = sum(executor.map(self._write, self._sources.items()))

    def _write(self, asset: tuple[str, Path]) -> int:
        target, source = asset
        # The source may have changed since the HTML registered its path.
        if not source.resolve().is_relative_to(self._source.absolute()):
            raise CommunityError("Community asset path changed during export")
        if source.stat().st_size > MAX_FILE_BYTES:
            raise BundleLimitError("Community image exceeds 150 MB")
        destination = self._output / target
        suffix = source.suffix.lower()
        if suffix == ".svg":
            destination.write_bytes(sanitize_svg(source.read_bytes()))
        elif suffix in {".png", ".ico"}:
            _transcode(source, destination)
        else:
            shutil.copyfile(source, destination)
            validate_asset_file(destination, target)
        return source.stat().st_size


def pdf_page_count(path: Path) -> int:
    try:
        with PYMUPDF_LOCK, pymupdf.open(path) as document:
            if document.is_pdf and not document.needs_pass and (pages := document.page_count) > 0:
                return pages
    except (RuntimeError, pymupdf.mupdf.FzErrorBase) as exc:
        raise CommunityError("Invalid community PDF") from exc
    raise CommunityError("Invalid community PDF")


def optimize_pdf(source: Path, destination: Path) -> None:
    """Select the smaller readable PDF copy without modifying the source."""
    pages = pdf_page_count(source)
    try:
        with PYMUPDF_LOCK, pymupdf.open(source) as document:
            document.subset_fonts()
            document.save(destination, garbage=4, deflate=True, clean=True, no_new_id=True)
        if destination.stat().st_size < source.stat().st_size:
            with PYMUPDF_LOCK, pymupdf.open(destination) as optimized:
                if not optimized.is_repaired and optimized.page_count == pages:
                    return
    except (OSError, RuntimeError, ValueError, pymupdf.mupdf.FzErrorBase):
        destination.unlink(missing_ok=True)
    if source.stat().st_size > MAX_FILE_BYTES:
        raise BundleLimitError("Community PDF exceeds 150 MB after optimization")
    shutil.copyfile(source, destination)
