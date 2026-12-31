"""Download, validate, and install portable editions into the local library."""

from __future__ import annotations

import asyncio
import hashlib
import tempfile
from functools import partial
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError

from ..config import get_paper_dir
from ..db import Database, new_id
from .assets import (
    clean_attrs,
    clean_html,
    pdf_page_count,
    validate_asset_file,
    write_in_thread,
)
from .bundle import (
    MAX_BUNDLE_BYTES,
    MAX_FILE_BYTES,
    Bundle,
    BundleLimitError,
    CatalogItem,
    CommunityError,
    asset_path,
    canonical_json,
    compute_revision,
    parse_wire_json,
)
from .source import fetch_file, private_source_enabled


class ImportResult(BaseModel):
    status: Literal["imported", "existing", "upgraded"]
    paper_id: str


def _localized_bundle(bundle: Bundle, paper_id: str) -> set[str]:
    used: set[str] = set()

    def asset_url(raw: str) -> str:
        path = asset_path(raw)
        used.add(path)
        if len(used) > 299:
            raise CommunityError("Too many community assets")
        return f"/api/papers/{paper_id}/{path}"

    paper = bundle.paper
    paper.icon_url = asset_url(paper.icon_rel_path) if paper.icon_rel_path else None
    paper.cover_image_url = asset_url(paper.cover_rel_path) if paper.cover_rel_path else None
    for block in bundle.blocks:
        block.paper_id = paper_id
        block.dom_attrs = clean_attrs(block.dom_tag, block.dom_attrs, asset_url, importing=True)
        for field in ("en_html", "draft_zh_html", "polished_zh_html"):
            setattr(block, field, clean_html(getattr(block, field), asset_url, importing=True))
        for placeholder in block.placeholders:
            placeholder.raw_html = clean_html(placeholder.raw_html, asset_url, importing=True) or ""
    if bundle.diagram:
        mode = paper.insight.visual.mode if paper.insight and paper.insight.visual else None
        if paper.insight and mode != "mechanism_diagram":
            bundle.diagram = None
        else:
            bundle.diagram.paper_id = paper_id
            bundle.diagram.visual_html = clean_html(bundle.diagram.visual_html, asset_url, importing=True) or ""
    return used


async def import_paper_bundle(db: Database, source: str, item: CatalogItem, *, upgrade: bool) -> ImportResult:
    existing = await db.find_existing_paper(canonical_key=item.canonical_key, arxiv_id=item.arxiv_id, doi=item.doi)
    if existing and (not upgrade or existing.community_revision == item.revision):
        return ImportResult(status="existing", paper_id=existing.id)

    base_url = f"{source}/{item.slug}/{item.revision}"
    private = private_source_enabled()
    expected = {entry.path: entry for entry in item.files or []}
    hashes: dict[str, str] = {}
    total = 0

    async def download(path: str) -> bytes:
        nonlocal total
        remaining = MAX_BUNDLE_BYTES - total
        entry = expected.get(path)
        if remaining <= 0:
            raise BundleLimitError("Community bundle exceeds 250 MB")
        cap = min(remaining, entry.size if entry else MAX_FILE_BYTES)
        content = await fetch_file(f"{base_url}/{path}", max_bytes=cap, private=private, timeout=120.0)
        if not content or len(content) > cap:
            raise BundleLimitError("Community file is empty or exceeds its size limit")
        hashes[path] = hashlib.sha256(content).hexdigest()
        if entry and (len(content) != entry.size or hashes[path] != entry.sha256):
            raise CommunityError("Community file does not match its published checksum")
        total += len(content)
        return content

    try:
        payload = parse_wire_json(await download("bundle.json"))
        bundle = Bundle.model_validate(payload)
        payload.pop("revision")
        bundle_hash = hashlib.sha256(canonical_json(payload)).hexdigest()
    except ValidationError:
        raise CommunityError("Invalid community bundle") from None
    if (bundle.slug, bundle.revision, bundle.canonical_key) != (item.slug, item.revision, item.canonical_key):
        raise CommunityError("Community bundle does not match its catalog entry")
    if isinstance(item.contributor, str):
        catalog_login = item.contributor
    else:
        catalog_login = item.contributor.github_login
    bundle_login = bundle.contributor.github_login
    if (bundle_login.casefold() if bundle_login else None) != (catalog_login.casefold() if catalog_login else None):
        raise CommunityError("Community contributor does not match its catalog entry")

    candidate_id = existing.id if existing else new_id("pap_")
    assets = await asyncio.to_thread(_localized_bundle, bundle, candidate_id)
    paths = sorted(assets)
    for variant in ("origin", "dual"):
        if getattr(bundle.paper, f"has_{variant}_pdf"):
            paths.append(f"{variant}.pdf")
    if expected and {*paths, "bundle.json"} != expected.keys():
        raise CommunityError("Community file list does not match its references")
    if len(paths) > 299:
        raise CommunityError("Too many community files")

    staging_root = get_paper_dir(candidate_id, db.asset_data_dir).parent
    staging_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".community-", dir=staging_root) as work:
        directory = Path(work) / "edition"
        directory.mkdir(mode=0o700)
        for path in paths:
            destination = directory / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            content = await download(path)
            await write_in_thread(partial(_write_resource, destination, path, content))
            del content
        revision = compute_revision(
            bundle_hash, hashes.get("origin.pdf"), hashes.get("dual.pdf"),
            [(path, hashes[path]) for path in assets],
        )
        if revision != bundle.revision:
            raise CommunityError("Community revision does not match the downloaded files")
        for name, cache in (("layout_hints", bundle.layout_hints), ("focus_map", bundle.focus_map)):
            if cache:
                cache.paper_id = candidate_id
                (directory / f"{name}.json").write_text(cache.model_dump_json(), encoding="utf-8")

        status, paper_id = await db.install_community_edition(bundle, candidate_id, directory, upgrade=upgrade)
        return ImportResult(status=status, paper_id=paper_id)


def _write_resource(destination: Path, path: str, content: bytes) -> None:
    destination.write_bytes(content)
    try:
        if path.endswith(".pdf"):
            pdf_page_count(destination)
        else:
            validate_asset_file(destination, path)
    except (ValueError, RuntimeError, OSError):
        raise CommunityError("Invalid community PDF or image") from None
