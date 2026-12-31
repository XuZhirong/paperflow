"""Identity, paths, and typed wire structures shared by import and export."""

from __future__ import annotations

import hashlib
import json
import re
from math import isfinite
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import unquote, urlsplit

from pydantic import BaseModel, Field, StringConstraints, model_validator

from ..schemas import (
    DiagramResponse,
    FocusMapResponse,
    PaperBlock,
    PaperDetail,
    PaperLayoutHints,
)
from ..sources.resolver import parse_arxiv_id, parse_arxiv_url

MAX_FILE_BYTES = 150 * 1024 * 1024
MAX_BUNDLE_BYTES = 250 * 1024 * 1024
SCHEMA_VERSION = 1
ARXIV_KEY = re.compile(r"arxiv:(?:[0-9]{4}\.[0-9]{4,5}|[a-z-]+(?:\.[A-Za-z]{2})?/[0-9]{7})")
DOI_KEY = re.compile(r'doi:10\.[0-9]{4,9}/[^\s<>"{}|\\^`\x00-\x1f\x7f-\x9f]+')
ASSET_TYPES = {
    ".png": "image/png", ".webp": "image/webp", ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg", ".svg": "image/svg+xml",
}
FILE_TYPES = {"bundle.json": "application/json", "origin.pdf": "application/pdf", "dual.pdf": "application/pdf"}
_SLUG_PATTERN = r"^(?:arxiv_(?:[0-9]{4}\.[0-9]{4,5}|[a-z-]+(?:\.[a-z]{2})?__[0-9]{7})|doi_[a-f0-9]{16})$"
_PATH_SEGMENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,254}")

Slug = Annotated[str, StringConstraints(pattern=_SLUG_PATTERN, max_length=120)]
Revision = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{12}$", min_length=12, max_length=12)]
SHA256 = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$", min_length=64, max_length=64)]
GitHubLogin = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*$", max_length=39)]


class CommunityError(ValueError):
    """A malformed, unsafe, or unavailable community edition."""


class BundleLimitError(CommunityError):
    """A community edition exceeds its file or aggregate size budget."""


class ImportConflictError(CommunityError):
    """Local work changed the paper while a community edition was downloading."""


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def parse_wire_json(raw: bytes) -> Any:
    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise CommunityError("Community JSON contains duplicate keys")
            result[key] = value
        return result

    def invalid_number(_: str) -> None:
        raise CommunityError("Community JSON contains a non-finite number")

    def finite_number(value: str) -> float:
        number = float(value)
        if not isfinite(number):
            invalid_number(value)
        return number

    try:
        payload = json.loads(
            raw, object_pairs_hook=unique_object, parse_constant=invalid_number, parse_float=finite_number,
        )
        pending = [payload]
        while pending:
            value = pending.pop()
            if isinstance(value, dict):
                pending.extend(value)
                pending.extend(value.values())
            elif isinstance(value, list):
                pending.extend(value)
            elif isinstance(value, str):
                value.encode("utf-8")
        return payload
    except (ValueError, RecursionError):
        raise CommunityError("Invalid community JSON") from None


def canonical_slug(canonical_key: str) -> str:
    if len(canonical_key) > 2048:
        raise CommunityError("Invalid community canonical key")
    if ARXIV_KEY.fullmatch(canonical_key):
        return "arxiv_" + canonical_key[6:].lower().replace("/", "__")
    if DOI_KEY.fullmatch(canonical_key) and canonical_key == canonical_key.lower():
        return "doi_" + hashlib.sha256(canonical_key[4:].encode()).hexdigest()[:16]
    raise CommunityError("Invalid community canonical key")


def doi_key(value: str | None) -> str | None:
    if not value:
        return None
    key = "doi:" + value.lower().strip().removeprefix("doi:")
    return key if len(key) <= 2048 and DOI_KEY.fullmatch(key) else None


def paper_keys(arxiv_id: str | None, doi: str | None) -> tuple[str, ...]:
    arxiv = parse_arxiv_id(arxiv_id or "")
    key = f"arxiv:{arxiv[0]}" if arxiv else ""
    return tuple(k for k in (key if ARXIV_KEY.fullmatch(key) else None, doi_key(doi)) if k)


def resolve_input(value: str) -> tuple[str, ...]:
    """Parse a local arXiv/DOI identity without calling a metadata provider."""
    value = value.strip()
    try:
        parsed = urlsplit(value)
        is_web = parsed.scheme in {"http", "https"}
        if arxiv := parse_arxiv_id(value) or (parse_arxiv_url(value) if is_web else None):
            return paper_keys(arxiv[0], None)
        if is_web:
            if parsed.hostname not in {"doi.org", "dx.doi.org", "www.doi.org"}:
                return ()
            value = unquote(parsed.path.lstrip("/"))
    except ValueError:
        return ()
    if key := doi_key(re.sub(r"^doi\s*:\s*", "", value, flags=re.IGNORECASE)):
        alias = re.fullmatch(r"doi:10\.48550/arxiv\.(.+)", key)
        if alias and (arxiv := parse_arxiv_id(alias[1])):
            return (*paper_keys(arxiv[0], None), key)
        return (key,)
    return ()


def numeric_version(value: str | int | None) -> int | None:
    text = str(value or "").lower()
    return int(text.removeprefix("v")) if re.fullmatch(r"v?[0-9]{1,9}", text) else None


def asset_path(path: str, *, local: bool = False) -> str:
    """Validate each path segment before a bundle path reaches disk or the network."""
    parts = path.split("/")
    if (
        len(path) > (512 if local else 255) or len(parts) < 2 or (not local and len(parts) != 2)
        or parts[0] != "assets"
        or any(not _PATH_SEGMENT.fullmatch(part) or ".." in part for part in parts[1:])
    ):
        raise CommunityError("Invalid community asset path")
    suffix = Path(path).suffix
    if suffix not in ASSET_TYPES and not (local and suffix.lower() in {*ASSET_TYPES, ".ico"}):
        raise CommunityError("Unsupported community asset format")
    return path


def content_type(path: str) -> str:
    if path in FILE_TYPES:
        return FILE_TYPES[path]
    return ASSET_TYPES[Path(asset_path(path)).suffix]


class Contributor(BaseModel):
    github_login: GitHubLogin | None = None
    submitted_at: str
    app_version: str
    models_used: dict[str, str] | None = None


class CatalogContributor(BaseModel):
    github_login: GitHubLogin | None = None


class BundleFile(BaseModel):
    path: str
    size: int = Field(gt=0, le=MAX_FILE_BYTES, strict=True)
    sha256: SHA256
    content_type: str

    @model_validator(mode="after")
    def validate_file_type(self) -> BundleFile:
        if self.content_type != content_type(self.path):
            raise ValueError("Unexpected community file content type")
        return self


class CommunityPaper(PaperDetail):
    """Reader fields validated using the local schema and serialized by an explicit allowlist."""

    id: str = ""
    input_raw: str = ""
    input_kind: Literal["arxiv_id", "doi"] = "arxiv_id"
    icon_rel_path: str | None = None
    cover_rel_path: str | None = None


PAPER_FIELDS = (
    "canonical_key", "title", "title_zh", "authors", "abstract_en", "abstract_zh", "year",
    "venue", "citation_count", "primary_org", "org_domain", "icon_rel_path", "icon_kind",
    "cover_rel_path", "ai_rating", "ai_rating_reason", "arxiv_id", "arxiv_version", "doi",
    "source_url", "original_url", "source_kind", "pipeline_state", "active_mode", "available_modes",
    "has_origin_pdf", "has_dual_pdf", "total_blocks", "translated_blocks", "polished_blocks",
    "failed_blocks", "polish_ready", "polish_applied", "tags", "one_line_summary", "brief",
    "suggested_questions", "overview", "blog_md", "insight", "front_matter", "toc", "bibtex",
    "created_at", "updated_at",
)


class PortableBlock(PaperBlock):
    paper_id: str = ""


class PortableDiagram(DiagramResponse):
    paper_id: str = ""


class PortableLayout(PaperLayoutHints):
    paper_id: str = ""


class PortableFocusMap(FocusMapResponse):
    paper_id: str = ""


class Bundle(BaseModel):
    schema_version: Literal[1]
    canonical_key: str
    slug: Slug
    revision: Revision
    arxiv_version: str | None = None
    exported_at: str
    contributor: Contributor
    paper: CommunityPaper
    blocks: list[PortableBlock] = Field(max_length=50_000)
    diagram: PortableDiagram | None = None
    layout_hints: PortableLayout | None = None
    focus_map: PortableFocusMap | None = None

    @model_validator(mode="after")
    def validate_edition(self) -> Bundle:
        keys = paper_keys(self.paper.arxiv_id, self.paper.doi)
        if (
            self.canonical_key != self.paper.canonical_key
            or self.canonical_key.casefold() not in {key.casefold() for key in keys}
            or self.slug != canonical_slug(self.canonical_key)
            or self.paper.pipeline_state not in {"completed", "partial"}
            or self.arxiv_version != self.paper.arxiv_version
        ):
            raise ValueError("Inconsistent community edition metadata")
        if len({block.block_id for block in self.blocks}) != len(self.blocks) or (
            len({block.order_index for block in self.blocks}) != len(self.blocks)
        ):
            raise ValueError("Duplicate community block ID or order")
        return self


class CatalogItem(BaseModel):
    canonical_key: str
    slug: Slug
    revision: Revision
    arxiv_id: str | None = None
    arxiv_version: str | int | None = None
    doi: str | None = None
    contributor: Contributor | CatalogContributor | GitHubLogin
    title: str
    title_zh: str | None = None
    ai_rating: float | None = None
    one_line_summary: str | None = None
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str | None = None
    citation_count: int | None = None
    tags: list[str] = Field(default_factory=list)
    primary_org: str | None = None
    org_domain: str | None = None
    icon_rel_path: str | None = None
    icon_kind: Literal["emblem", "org"] | None = None
    cover_rel_path: str | None = None
    has_origin_pdf: bool = False
    has_dual_pdf: bool = False
    pipeline_state: Literal["completed", "partial"] = "completed"
    available_modes: list[str] = Field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""
    files: list[BundleFile] | None = None
    published_prefix: str | None = None

    @model_validator(mode="after")
    def validate_entry(self) -> CatalogItem:
        if self.slug != canonical_slug(self.canonical_key):
            raise ValueError("Community slug does not match its canonical key")
        if self.published_prefix is not None and self.published_prefix != f"{self.slug}/{self.revision}":
            raise ValueError("Unexpected community publication path")
        for path in (self.icon_rel_path, self.cover_rel_path):
            if path is not None:
                asset_path(path)
        if self.files is not None:
            validate_file_list(self.files)
        return self

    def identity_keys(self) -> tuple[str, ...]:
        return (self.canonical_key, *paper_keys(self.arxiv_id, self.doi))


def validate_file_list(files: list[BundleFile]) -> None:
    paths = {file.path for file in files}
    if len({path.casefold() for path in paths}) != len(files) or "bundle.json" not in paths or len(paths) > 300:
        raise CommunityError("Invalid community file list")
    if sum(file.size for file in files) > MAX_BUNDLE_BYTES:
        raise BundleLimitError("Community bundle exceeds 250 MB")


def compute_revision(
    bundle_sha256: str,
    origin_pdf_sha256: str | None,
    dual_pdf_sha256: str | None,
    assets: list[tuple[str, str]],
) -> str:
    payload = {
        "bundle_sha256": bundle_sha256,
        "origin_pdf_sha256": origin_pdf_sha256,
        "dual_pdf_sha256": dual_pdf_sha256,
        "assets": [{"path": path, "sha256": digest} for path, digest in sorted(assets)],
    }
    return hashlib.sha256(canonical_json(payload)).hexdigest()[:12]
