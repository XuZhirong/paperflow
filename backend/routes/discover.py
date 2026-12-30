"""Discover Plaza (`发现` Tab) REST API routes."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request

from ..db import ActiveJobExistsError, Database, PaperAlreadyExistsError
from ..discover import (
    DiscoverService,
    compute_profile_hash,
    extract_arxiv_id_from_any,
    map_pipeline_to_local_state,
    sanitize_external_url,
)
from ..discover.enricher import discard_stale_card_enrichment
from ..scheduler import JobScheduler
from ..schemas import (
    DiscoverChannel,
    DiscoverCommunitySubsource,
    DiscoverEnrichRequest,
    DiscoverEnrichResponse,
    DiscoverFeedResponse,
    DiscoverImportRequest,
    DiscoverImportResponse,
    DiscoverInterestsRequest,
    DiscoverInterestsResponse,
    DiscoverSort,
    DiscoverTier,
    DiscoverVenue,
    PaperDetail,
)
from ..sources.resolver import (
    infer_year_from_arxiv_id,
    parse_arxiv_id,
    parse_doi,
    parse_openreview_id,
)
from .papers import _find_existing_paper, _ingest_single_input

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/discover", tags=["discover"])


def _get_db(request: Request) -> Database:
    return request.app.state.db


def _get_scheduler(request: Request) -> JobScheduler:
    return request.app.state.scheduler


def _get_data_dir(request: Request) -> Path:
    return request.app.state.data_dir


def _get_discover_service(request: Request) -> DiscoverService:
    return request.app.state.discover_service


@router.get("/feed", response_model=DiscoverFeedResponse)
async def get_discover_feed(
    request: Request,
    channel: DiscoverChannel = Query(default="all"),
    subsource: DiscoverCommunitySubsource = Query(default="all", description="Source filter for the community channel."),
    window: Literal["1d", "3d", "7d", "30d"] = Query(default="7d"),
    venue: DiscoverVenue = Query(default="ICLR"),
    year: int | None = Query(default=None, ge=1990, le=2100),
    tier: DiscoverTier = Query(default="all"),
    sort: DiscoverSort = Query(default="hot"),
    refresh: bool = Query(default=False),
    limit: int = Query(default=40, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    q: str | None = Query(default=None, max_length=300),
) -> DiscoverFeedResponse:
    """Return Discover Plaza feed with per-slice SWR caching, dedup, scoring, and library matching."""
    service = _get_discover_service(request)
    return await service.get_feed(
        channel=channel,
        subsource=subsource,
        window="1d" if window == "3d" else window,
        venue=venue,
        year=year,
        tier=tier,
        sort=sort,
        refresh=refresh,
        limit=limit,
        offset=offset,
        q=q,
    )


@router.get("/search", response_model=DiscoverFeedResponse)
async def search_discover(
    request: Request,
    q: str = Query(default="", max_length=300),
    limit: int = Query(default=25, ge=1, le=50),
) -> DiscoverFeedResponse:
    """Search arXiv + OpenAlex in parallel with 30-minute SQLite cache and deduplication."""
    service = _get_discover_service(request)
    return await service.search(query=q, limit=limit)


@router.post("/enrich", response_model=DiscoverEnrichResponse)
async def enrich_discover_items(
    payload: DiscoverEnrichRequest,
    request: Request,
) -> DiscoverEnrichResponse:
    """Silently enrich Discover cards (`mode='card'`) or full abstract (`mode='detail'`) via LLM."""
    service = _get_discover_service(request)
    return await service.enrich(mode=payload.mode, items=payload.items)


@router.put("/interests", response_model=DiscoverInterestsResponse)
async def put_discover_interests(
    payload: DiscoverInterestsRequest,
    request: Request,
) -> DiscoverInterestsResponse:
    """Persist Discover interest keywords in KV `settings` row `discover_interests` (isolated from `Settings`)."""
    db = _get_db(request)
    saved = await db.set_discover_interests(payload.interests)
    return DiscoverInterestsResponse(
        interests=saved,
        profile_hash=compute_profile_hash(saved),
    )


async def _import_response(
    db: Database, paper: PaperDetail, *, deduplicated: bool, job_id: str | None = None,
) -> DiscoverImportResponse:
    active_job = await db.get_active_job_for_paper(paper.id)
    state, _ = map_pipeline_to_local_state(
        paper.pipeline_state,
        active_job_status=active_job.status if active_job else None,
        active_job_type=active_job.job_type if active_job else None,
        active_job_progress=active_job.progress if active_job else None,
    )
    return DiscoverImportResponse(
        paper_id=paper.id,
        job_id=job_id or (active_job.id if active_job else None),
        state=state,
        deduplicated=deduplicated,
        canonical_key=paper.canonical_key,
        resolved_arxiv_id=paper.arxiv_id,
    )


def _extract_validated_arxiv_id(payload: DiscoverImportRequest) -> str | None:
    for candidate in (payload.arxiv_id, payload.paper_url, payload.pdf_url):
        found = extract_arxiv_id_from_any(candidate)
        if found:
            return found
    if payload.canonical_key.lower().startswith("arxiv:"):
        suffix = payload.canonical_key.split(":", 1)[1].strip()
        parsed = parse_arxiv_id(suffix)
        if parsed:
            return parsed[0]
    return None


@router.post("/import", response_model=DiscoverImportResponse)
async def import_discover_paper(
    payload: DiscoverImportRequest,
    request: Request,
) -> DiscoverImportResponse:
    """Import a Discover paper into the local library cleanly and silently.

    - Validated `arxiv_id` fast-path (<15ms): dedup in SQLite -> create paper with Discover
      metadata hints & cached `title_zh` -> enqueue `ingest_and_translate` with `payload={}`.
    - Non-arXiv path (OpenReview / DOI / venue URL): dedup in SQLite -> delegate to shared
      `_ingest_single_input` (`sources.resolve_input` using `safe_fetch`, NEVER `reference_resolver`).
    """
    if payload.item_kind == "article" or payload.canonical_key.strip().lower().startswith("article:"):
        raise HTTPException(
            status_code=400,
            detail="该条目为外部资讯文章，无论文原文可供导入，请直接打开原文阅读",
        )

    db = _get_db(request)
    scheduler = _get_scheduler(request)
    data_dir = _get_data_dir(request)

    arxiv_id = _extract_validated_arxiv_id(payload)
    safe_paper_url = sanitize_external_url(payload.paper_url)
    safe_pdf_url = sanitize_external_url(payload.pdf_url)
    urls = (safe_paper_url, safe_pdf_url)
    doi = parse_doi(safe_paper_url or "") or parse_doi(safe_pdf_url or "")
    if not doi and payload.canonical_key.lower().startswith("doi:"):
        doi = parse_doi(payload.canonical_key)
    clean_title = (payload.title or "").strip()[:512]
    clean_authors = [
        a.strip()[:120] for a in payload.authors if isinstance(a, str) and a.strip()
    ][:64]
    clean_abstract = (payload.abstract or "").strip()[:16000]
    clean_venue = (payload.venue or "").strip()[:200] or None

    # ------------------------------------------------------------------
    # Fast Path: Validated arXiv ID (<15ms, worker resolves latest vN)
    # ------------------------------------------------------------------
    if arxiv_id is not None:
        canonical_key = f"arxiv:{arxiv_id}"
        arxiv_url = f"https://arxiv.org/abs/{arxiv_id}"
        arxiv_urls = (*urls, arxiv_url)
        existing = await _find_existing_paper(
            db, canonical_key=canonical_key, arxiv_id=arxiv_id, doi=doi, urls=arxiv_urls,
        )
        if existing is not None:
            return await _import_response(db, existing, deduplicated=True)

        # Hydrate cached Chinese title/abstract from discover_enrichments when present
        enr_map = await db.get_discover_enrichments([canonical_key, payload.canonical_key])
        cached_enr = discard_stale_card_enrichment(
            enr_map.get(canonical_key) or enr_map.get(payload.canonical_key) or {}, clean_abstract,
        )
        cached_title_zh = cached_enr.get("title_zh")
        cached_abstract_zh = cached_enr.get("abstract_zh")

        try:
            paper = await db.create_paper(
                canonical_key=canonical_key,
                input_raw=arxiv_id,
                input_kind="arxiv_id",
                title=clean_title or arxiv_id,
                title_zh=cached_title_zh,
                authors=clean_authors,
                abstract_en=clean_abstract,
                abstract_zh=cached_abstract_zh,
                year=payload.year or infer_year_from_arxiv_id(arxiv_id),
                venue=clean_venue,
                arxiv_id=arxiv_id,
                doi=doi,
                source_url=arxiv_url,
                original_url=safe_paper_url or arxiv_url,
                dedup_urls=arxiv_urls,
            )
        except PaperAlreadyExistsError as exc:
            return await _import_response(db, exc.paper, deduplicated=True)

        try:
            job = await scheduler.enqueue_job(
                paper.id,
                job_type="ingest_and_translate",
                payload={},
                stage_label="排队等待采集与翻译",
            )
            return DiscoverImportResponse(
                paper_id=paper.id,
                job_id=job.id,
                state="queued",
                deduplicated=False,
                canonical_key=paper.canonical_key,
                resolved_arxiv_id=arxiv_id,
            )
        except ActiveJobExistsError:
            return await _import_response(db, paper, deduplicated=True)

    # ------------------------------------------------------------------
    # Non-arXiv Path: OpenReview / DOI / Conference URL via _ingest_single_input
    # ------------------------------------------------------------------
    raw_input = safe_paper_url or safe_pdf_url
    if raw_input is None and doi:
        raw_input = f"https://doi.org/{doi}"

    if not raw_input:
        raise HTTPException(
            status_code=400,
            detail="缺少有效的公开论文链接（HTTP/HTTPS）或合法 arXiv ID",
        )

    openreview_id: str | None = None
    for cand_url in (safe_paper_url, safe_pdf_url):
        if cand_url:
            parsed_or = parse_openreview_id(cand_url)
            if parsed_or:
                openreview_id = parsed_or[0]
                break

    canonical_key = f"openreview:{openreview_id}" if openreview_id else f"doi:{doi.lower()}" if doi else None
    existing = await _find_existing_paper(
        db, canonical_key=canonical_key, doi=doi, urls=urls,
        title_hint=clean_title if canonical_key is None else None,
    )
    if existing is not None:
        return await _import_response(db, existing, deduplicated=True)

    async def backfill_metadata(paper: PaperDetail) -> None:
        enr_map = await db.get_discover_enrichments([paper.canonical_key, payload.canonical_key])
        cached_enr = discard_stale_card_enrichment(
            enr_map.get(paper.canonical_key) or enr_map.get(payload.canonical_key) or {},
            paper.abstract_en or clean_abstract,
        )
        defaults = {
            "title_zh": cached_enr.get("title_zh"),
            "abstract_zh": cached_enr.get("abstract_zh"),
            "abstract_en": clean_abstract,
            "authors": clean_authors,
            "year": payload.year,
            "venue": clean_venue,
        }
        backfill = {field: value for field, value in defaults.items() if value and not getattr(paper, field)}
        if backfill:
            await db.update_paper(paper.id, **backfill)

    ingest_result = await _ingest_single_input(
        db=db,
        scheduler=scheduler,
        data_dir=data_dir,
        raw_input=raw_input,
        title_override=clean_title or None,
        before_enqueue=backfill_metadata,
    )
    if (
        (ingest_result.status == "error" or not ingest_result.paper_id)
        and safe_pdf_url
        and safe_pdf_url != raw_input
    ):
        logger.info(
            "Discover import landing URL failed (%s); falling back to OA PDF URL %s",
            ingest_result.error,
            safe_pdf_url,
        )
        ingest_result = await _ingest_single_input(
            db=db,
            scheduler=scheduler,
            data_dir=data_dir,
            raw_input=safe_pdf_url,
            title_override=clean_title or None,
            before_enqueue=backfill_metadata,
        )
    if ingest_result.status == "error" or not ingest_result.paper_id:
        raise HTTPException(
            status_code=422,
            detail=ingest_result.error or "无法解析并导入该论文链接",
        )

    paper = await db.get_paper(ingest_result.paper_id)
    if paper is None:
        raise HTTPException(status_code=500, detail="论文导入后未能读取记录")

    return await _import_response(
        db, paper, deduplicated=ingest_result.deduplicated, job_id=ingest_result.job_id,
    )
