"""Build a portable edition from a read-only snapshot of a local library."""

from __future__ import annotations

import hashlib
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import partial
from ipaddress import ip_address
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import aiosqlite
from pydantic import BaseModel, ValidationError

from .. import __version__
from ..config import get_paper_dir
from ..db import Database
from ..exporter import export_paper_bibtex
from ..sources.resolver import parse_arxiv_id
from .assets import (
    ExportAssets,
    clean_attrs,
    clean_html,
    optimize_pdf,
    safe_link,
    write_in_thread,
)
from .bundle import (
    MAX_BUNDLE_BYTES,
    MAX_FILE_BYTES,
    PAPER_FIELDS,
    SCHEMA_VERSION,
    Bundle,
    BundleFile,
    BundleLimitError,
    CatalogItem,
    CommunityError,
    CommunityPaper,
    Contributor,
    PortableBlock,
    PortableDiagram,
    PortableFocusMap,
    PortableLayout,
    canonical_json,
    canonical_slug,
    compute_revision,
    content_type,
    doi_key,
    numeric_version,
    paper_keys,
    validate_file_list,
)
from .privacy import scrub_text, scrub_value

_PAPER_COLUMNS = (
    "canonical_key, title, title_zh, authors_json, abstract_en, abstract_zh, year, venue, citation_count, "
    "primary_org, org_domain, icon_url, icon_kind, ai_rating, ai_rating_reason, arxiv_id, arxiv_version, doi, "
    "source_url, original_url, source_kind, pipeline_state, active_mode, available_modes_json, origin_pdf_path, "
    "dual_pdf_path, total_blocks, translated_blocks, polished_blocks, failed_blocks, polish_ready, polish_applied, "
    "tags_json, one_line_summary, brief_json, suggested_questions_json, overview_json, blog_md, insight_json, "
    "front_matter_json, toc_json, created_at, updated_at"
)
_BLOCK_COLUMNS = (
    "block_id, order_index, section_id, section_title, section_level, kind, translatable, span_full_width, "
    "dom_tag, dom_attrs_json, en_html, en_text, en_plain, placeholders_json, draft_zh, draft_zh_html, polished_zh, "
    "polished_zh_html, active_zh_version, status, qa_flags_json, retry_count, version, updated_at"
)
_DIAGRAM_COLUMNS = "title, summary, mermaid_code, visual_kind, visual_html, nodes_json, model_used, updated_at"
_JSON_DEFAULTS = {"authors": [], "available_modes": [], "tags": [], "suggested_questions": [], "toc": []}
_CACHE_FILES = {"layout_hints": PortableLayout, "focus_map": PortableFocusMap}


@dataclass(slots=True)
class ExportResult:
    bundle: Bundle
    manifest: dict[str, Any]
    files: list[BundleFile]
    raw_bytes: int

    def catalog_item(self) -> CatalogItem:
        paper = self.bundle.paper
        return CatalogItem.model_validate({
            **paper.model_dump(include=set(PAPER_FIELDS)),
            "slug": self.bundle.slug,
            "revision": self.bundle.revision,
            "published_prefix": f"{self.bundle.slug}/{self.bundle.revision}",
            "contributor": {"github_login": self.bundle.contributor.github_login},
        })


@asynccontextmanager
async def read_snapshot(db_path: Path) -> AsyncIterator[aiosqlite.Connection]:
    async with aiosqlite.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA busy_timeout=10000")
        await conn.execute("BEGIN")
        yield conn


def eligible_key(arxiv_id: str | None, doi: str | None, state: str, current_key: str) -> str | None:
    keys = paper_keys(arxiv_id, doi)
    if state not in {"completed", "partial"} or not keys:
        return None
    if current_key in keys:
        return current_key
    return keys[0]


def _decode_columns(row: aiosqlite.Row) -> dict[str, Any]:
    columns = dict(row)
    return {
        key.removesuffix("_json"): (json.loads(value) if value else _JSON_DEFAULTS.get(key[:-5]))
        if key.endswith("_json") else value
        for key, value in columns.items()
    }


def _existing_pdf(raw: str | None, paper_dir: Path, filename: str) -> Path | None:
    # Only the PDF belonging to this paper may leave the local library.
    if not raw:
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = paper_dir / filename
    return path if path.is_file() and path.resolve().is_relative_to(paper_dir) else None


def _public_reference(value: str | None) -> str | None:
    if not value or not safe_link(value, allow_fragment=False):
        return None
    url = urlsplit(value)
    # User-provided signed URLs and tracking parameters do not belong in a published edition.
    host = (url.hostname or "").rstrip(".").lower()
    if "." not in host or host.endswith((".local", ".localhost", ".lan", ".internal", ".home", ".corp", ".arpa")):
        return None
    try:
        ip_address(host)
    except ValueError:
        return urlunsplit(url._replace(query="", fragment=""))
    return None


def _sanitize_front_matter_link(link: Any) -> dict[str, Any] | None:
    if not isinstance(link, dict):
        return None
    raw_url = link.get("url")
    if not isinstance(raw_url, str) or not raw_url.strip():
        return None
    url = raw_url.strip()
    parsed = urlsplit(url)
    if parsed.scheme.lower() == "mailto":
        if parsed.netloc:
            return None
        cleaned_mailto = f"mailto:{parsed.path.strip()}"
        if not safe_link(cleaned_mailto, allow_fragment=True):
            return None
        domain = parsed.path.strip().rpartition("@")[2].rstrip(".").lower()
        if "." not in domain or "[" in domain or "]" in domain or domain.endswith(
            (".local", ".localhost", ".lan", ".internal", ".home", ".corp", ".arpa")
        ):
            return None
        try:
            ip_address(domain)
        except ValueError:
            return {**link, "url": cleaned_mailto}
        return None
    cleaned = _public_reference(url)
    if not cleaned:
        return None
    return {**link, "url": cleaned}


def _read_cache(path: Path, model: type[BaseModel], paper_id: str) -> dict[str, Any] | None:
    if not path.is_file() or path.is_symlink() or path.stat().st_size > MAX_FILE_BYTES:
        return None
    try:
        cached = model.model_validate_json(path.read_bytes())
    except (OSError, ValidationError):
        return None
    if getattr(cached, "paper_id", "") not in {"", paper_id}:
        return None
    return cached.model_dump(mode="json", exclude={"paper_id"})


def _describe_file(output: Path, path: str) -> BundleFile:
    absolute = output / path
    size = absolute.stat().st_size
    if size > MAX_FILE_BYTES:
        raise BundleLimitError(f"{path} exceeds the 150 MB per-file limit")
    with absolute.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return BundleFile(path=path, size=size, sha256=digest, content_type=content_type(path))


def _build_export(
    paper_id: str,
    paper_dir: Path,
    output: Path,
    paper: dict[str, Any],
    blocks: list[dict[str, Any]],
    diagram: dict[str, Any] | None,
    *,
    contributor: str | None = None,
) -> ExportResult:
    key = eligible_key(paper["arxiv_id"], paper["doi"], paper["pipeline_state"], paper["canonical_key"])
    if key is None:
        raise CommunityError("Only completed or partial papers with an arXiv ID or DOI can be shared")
    slug = canonical_slug(key)
    attribution = Contributor(
        github_login=contributor, submitted_at=paper["updated_at"], app_version=__version__,
        models_used=scrub_value(paper.get("models_used")),
    )
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise CommunityError("Bundle export directory must be empty")
    assets = ExportAssets(paper_id, paper_dir, output)
    paper["icon_rel_path"] = assets(paper["icon_url"]) if paper["icon_url"] else None
    paper["cover_rel_path"] = assets(paper["cover_image_url"]) if paper["cover_image_url"] else None
    paper["canonical_key"] = key
    arxiv = parse_arxiv_id(paper["arxiv_id"] or "")
    paper["arxiv_id"] = arxiv[0] if arxiv else None
    normalized_doi = doi_key(paper["doi"])
    paper["doi"] = normalized_doi[4:] if normalized_doi else None
    for field in ("source_url", "original_url"):
        paper[field] = _public_reference(paper[field])
    if isinstance(front_matter := paper.get("front_matter"), dict) and isinstance(front_matter.get("links"), list):
        paper["front_matter"] = {
            **front_matter,
            "links": [
                cleaned
                for item in front_matter["links"]
                if (cleaned := _sanitize_front_matter_link(item)) is not None
            ],
        }
    version = numeric_version(paper["arxiv_version"] or (arxiv[1] if arxiv else None))
    paper["arxiv_version"] = f"v{version}" if arxiv and version else None

    pdf_paths: list[str] = []
    raw_size = 0
    for variant in ("origin", "dual"):
        name = f"{variant}.pdf"
        source = _existing_pdf(paper[f"{variant}_pdf_path"], paper_dir, name)
        paper[f"has_{variant}_pdf"] = source is not None
        if source:
            raw_size += source.stat().st_size
            optimize_pdf(source, output / name)
            pdf_paths.append(name)
    modes = [mode for mode in paper["available_modes"] if (
        mode == "html" or mode == "pdf_origin" and paper["has_origin_pdf"]
        or mode == "pdf_babeldoc" and paper["has_dual_pdf"]
    )]
    if blocks and "html" not in modes:
        modes.append("html")
    for variant, mode in (("origin", "pdf_origin"), ("dual", "pdf_babeldoc")):
        if paper[f"has_{variant}_pdf"] and mode not in modes:
            modes.append(mode)
    paper["available_modes"] = modes
    if modes and paper["active_mode"] not in modes:
        paper["active_mode"] = modes[0]
    public_paper = CommunityPaper.model_validate({
        field: paper[field] if field in {"canonical_key", "arxiv_id", "doi"} else scrub_value(paper[field], markup=True)
        for field in PAPER_FIELDS if field in paper
    })
    cite_paper = public_paper.model_copy(update={"id": slug, "input_raw": key})
    public_paper.bibtex = export_paper_bibtex(cite_paper).content

    html_fields = ("en_html", "draft_zh_html", "polished_zh_html")
    for block in blocks:
        for field in html_fields:
            block[field] = clean_html(block[field], assets, importing=False)
        block["dom_attrs"] = clean_attrs(block["dom_tag"], block["dom_attrs"], assets, importing=False)
        for placeholder in block["placeholders"]:
            placeholder["raw_html"] = clean_html(placeholder["raw_html"], assets, importing=False) or ""

    public_diagram = None
    mode = public_paper.insight.visual.mode if public_paper.insight and public_paper.insight.visual else None
    if diagram and (mode == "mechanism_diagram" or public_paper.insight is None) and (
        diagram["visual_html"] or diagram["mermaid_code"]
    ):
        markup = clean_html(diagram["visual_html"], assets, importing=False) or ""
        diagram["visual_html"] = assets.rewrite_inline_text(markup)
        public_diagram = PortableDiagram.model_validate(scrub_value(diagram, markup=True))

    # Inline text can mention packaged images, but it cannot add files to the bundle.
    public_blocks = []
    for block in blocks:
        for field in (*html_fields, "en_text", "en_plain", "draft_zh", "polished_zh"):
            if block[field] is not None:
                block[field] = scrub_value(assets.rewrite_inline_text(block[field]), markup=field in html_fields)
        block["dom_attrs"] = scrub_value({
            name: assets.rewrite_inline_text(value) for name, value in block["dom_attrs"].items()
        })
        for placeholder in block["placeholders"]:
            placeholder["raw_html"] = scrub_value(assets.rewrite_inline_text(placeholder["raw_html"]), markup=True)
            placeholder["summary"] = scrub_text(placeholder["summary"])
            if placeholder["latex"]:
                placeholder["latex"] = scrub_text(placeholder["latex"])
        public_blocks.append(PortableBlock.model_validate(block))

    assets.materialize()
    files = [_describe_file(output, path) for path in (*pdf_paths, *assets.paths)]
    raw_size += assets.raw_bytes
    paper_payload = public_paper.model_dump(mode="json", include=set(PAPER_FIELDS))
    if isinstance(paper_payload.get("brief"), dict):
        paper_payload["brief"].pop("organization_reviewed", None)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "canonical_key": key,
        "slug": slug,
        "arxiv_version": public_paper.arxiv_version,
        "exported_at": paper["updated_at"],
        "contributor": attribution.model_dump(mode="json"),
        "paper": paper_payload,
        "blocks": [block.model_dump(mode="json", exclude={"paper_id"}) for block in public_blocks],
        "diagram": public_diagram.model_dump(mode="json", exclude={"paper_id"}) if public_diagram else None,
        **{key: scrub_value(_read_cache(paper_dir / f"{key}.json", model, paper_id)) for key, model in _CACHE_FILES.items()},
    }
    hashes = {f.path: f.sha256 for f in files}
    digest = hashlib.sha256(canonical_json(payload)).hexdigest()
    payload["revision"] = compute_revision(
        digest, hashes.get("origin.pdf"), hashes.get("dual.pdf"),
        [(path, hashes[path]) for path in assets.paths],
    )
    bundle = Bundle.model_validate(payload)
    wire = canonical_json(payload)
    if len(wire) > MAX_FILE_BYTES:
        raise BundleLimitError("bundle.json exceeds the 150 MB per-file limit")
    (output / "bundle.json").write_bytes(wire)
    files.insert(0, _describe_file(output, "bundle.json"))
    validate_file_list(files)
    manifest = {
        **{field: payload[field] for field in ("schema_version", "canonical_key", "slug", "revision", "arxiv_version", "contributor")},
        **public_paper.model_dump(include={
            "arxiv_id", "doi", "title", "title_zh", "authors", "year", "venue", "tags", "one_line_summary",
            "primary_org", "org_domain", "icon_rel_path", "icon_kind", "cover_rel_path", "ai_rating", "citation_count",
        }),
        "translatable_blocks": sum(block.translatable for block in public_blocks),
        "files": [file.model_dump() for file in files],
    }
    manifest_bytes = canonical_json(manifest)
    if sum(file.size for file in files) + len(manifest_bytes) > MAX_BUNDLE_BYTES:
        raise BundleLimitError("Community bundle exceeds 250 MB")
    (output / "manifest.json").write_bytes(manifest_bytes)
    return ExportResult(bundle, manifest, files, raw_size + len(wire))


async def export_paper_bundle(db: Database, paper_id: str, output: Path, *, contributor: str | None = None) -> ExportResult:
    """Export into an empty directory owned by the caller."""
    async with read_snapshot(db.db_path) as conn:
        columns = {row["name"] for row in await conn.execute_fetchall("PRAGMA table_info(papers)")}
        optional = ", ".join(col if col in columns else f"NULL AS {col}" for col in ("cover_image_url", "models_used_json"))
        rows = await conn.execute_fetchall(f"SELECT {_PAPER_COLUMNS}, {optional} FROM papers WHERE id = ?", (paper_id,))
        if not rows:
            raise CommunityError("Paper not found")
        paper = _decode_columns(rows[0])
        rows = await conn.execute_fetchall(
            f"SELECT {_BLOCK_COLUMNS} FROM paper_blocks WHERE paper_id = ? ORDER BY order_index, block_id", (paper_id,),
        )
        blocks = [_decode_columns(row) for row in rows]
        diagrams = await conn.execute_fetchall(
            f"SELECT {_DIAGRAM_COLUMNS} FROM paper_diagrams WHERE paper_id = ?", (paper_id,),
        )
        diagram = _decode_columns(diagrams[0]) if diagrams else None
        if not paper["cover_image_url"]:
            covers = await db._fetch_cover_image_urls(conn, [paper_id])
            paper["cover_image_url"] = covers.get(paper_id)
    paper_dir = get_paper_dir(paper_id, db.asset_data_dir)
    return await write_in_thread(partial(_build_export, paper_id, paper_dir, output, paper, blocks, diagram, contributor=contributor))
