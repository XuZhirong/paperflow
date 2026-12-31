"""Paper ingestion, lifecycle, SSE streaming, asset serving, PDF serving, and export routes."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import sqlite3
import tempfile
import uuid
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse

from ..config import (
    SAFE_FETCH_MAX_PDF_BYTES,
    get_paper_assets_dir,
    get_paper_dir,
    validate_safe_id,
)
from ..db import (
    ActiveJobExistsError,
    Database,
    PaperAlreadyExistsError,
    PaperStructureChangedError,
)
from ..events import EventBus
from ..exporter import export_paper
from ..scheduler import JobScheduler
from ..schemas import (
    ApplyPolishRequest,
    BookmarkletPayload,
    ExportResponse,
    InputKind,
    JobState,
    PaperBlock,
    PaperDetail,
    PaperIngestRequest,
    PaperIngestResponse,
    PaperIngestResultItem,
    PaperLayoutHints,
    PaperPipelineState,
    PaperSort,
    PaperStateSnapshot,
    PaperSummary,
    PaperUpdateRequest,
    ReadingStatus,
    RetranslateBlockRequest,
)
from ..security import verify_client_token
from ..sources.integrity import tex_matches_origin_pdf
from ..sources.resolver import (
    NonPaperPDFError,
    ResolvedInput,
    parse_arxiv_id,
    parse_arxiv_url,
    parse_doi,
    resolved_to_dict,
)
from ..translator.llm_client import LLMAuthError, LLMConfigError
from ..translator.pipeline import refresh_pdf_visual_blocks
from ._errors import raise_llm_http_error

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["papers"])

_UPLOAD_CHUNK_BYTES: int = 64 * 1024


def _get_db(request: Request) -> Database:
    return request.app.state.db


def _get_scheduler(request: Request) -> JobScheduler:
    return request.app.state.scheduler


def _get_event_bus(request: Request) -> EventBus:
    return request.app.state.event_bus


def _get_data_dir(request: Request) -> Path:
    return request.app.state.data_dir


def _merge_tags(existing: list[str], additions: list[str]) -> list[str]:
    seen = {t.lower() for t in existing}
    merged = list(existing)
    for tag in additions:
        cleaned = tag.strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            merged.append(cleaned)
    return merged


def _parse_form_tags(raw: str | None) -> list[str]:
    if not raw or not raw.strip():
        return []
    text = raw.strip()
    if text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except json.JSONDecodeError:
            pass
    return [part.strip() for part in re.split(r"[,;\n]+", text) if part.strip()]


async def _find_existing_paper(
    db: Database,
    *,
    canonical_key: str | None = None,
    arxiv_id: str | None = None,
    doi: str | None = None,
    urls: Iterable[str | None] = (),
    title_hint: str | None = None,
) -> PaperDetail | None:
    return await db.find_existing_paper(
        canonical_key=canonical_key, arxiv_id=arxiv_id, doi=doi, urls=urls, title=title_hint,
    )


async def _attach_collection_and_tags(
    db: Database,
    paper: PaperDetail,
    *,
    collection_id: str | None = None,
    tags: list[str] | None = None,
) -> None:
    if collection_id:
        try:
            await db.add_paper_to_collection(paper.id, collection_id)
        except sqlite3.IntegrityError:
            # Ignore invalid collection_id rather than aborting deduplicated paper lookup
            logger.debug("Ignored unknown collection_id %r during ingest", collection_id)
    if tags:
        merged = _merge_tags(paper.tags, tags)
        if merged != paper.tags:
            await db.update_paper(paper.id, tags=merged)


def _discard_staged_url_pdf(resolved: ResolvedInput, data_dir: Path) -> None:
    from ..sources.resolver import discard_staged_pdf_url

    discard_staged_pdf_url(resolved, data_dir=data_dir)


async def _reuse_existing_paper(
    db: Database,
    scheduler: JobScheduler,
    paper: PaperDetail,
    *,
    raw_input: str,
    collection_id: str | None,
    tags: list[str] | None,
    force_retranslate: bool = False,
    batch_paper_ids: set[str] | None = None,
) -> PaperIngestResultItem:
    await _attach_collection_and_tags(db, paper, collection_id=collection_id, tags=tags)
    retranslate = force_retranslate and (batch_paper_ids is None or paper.id not in batch_paper_ids)
    active_job = (
        await scheduler.preempt_auto_dual_pdf(paper.id)
        if retranslate else await db.get_active_job_for_paper(paper.id)
    )
    status: Literal["queued", "existing"] = "existing"
    if retranslate and active_job is None:
        try:
            active_job = await scheduler.enqueue_job(
                paper.id, job_type="retranslate_html", stage_label="排队重新翻译",
            )
            status = "queued"
        except ActiveJobExistsError:
            active_job = await db.get_active_job_for_paper(paper.id)
    return PaperIngestResultItem(
        input_raw=raw_input,
        paper_id=paper.id,
        job_id=active_job.id if active_job else None,
        deduplicated=True,
        status=status,
    )


async def _handle_resolution_error(
    *,
    db: Database,
    scheduler: JobScheduler,
    raw_input: str,
    exc: Exception,
    collection_id: str | None,
    tags: list[str] | None,
    force_retranslate: bool,
    upload_pdf_path: Path | None = None,
    batch_paper_ids: set[str] | None = None,
) -> PaperIngestResultItem:
    if upload_pdf_path is None:
        # A URL variant can fail to fetch even when its normalized URL is in the library.
        try:
            arxiv = parse_arxiv_id(raw_input) or parse_arxiv_url(raw_input)
            doi = parse_doi(raw_input)
        except ValueError:
            arxiv, doi = None, None
        canonical_key = f"arxiv:{arxiv[0]}" if arxiv else f"doi:{doi.lower()}" if doi else None
        existing = await _find_existing_paper(
            db, canonical_key=canonical_key, arxiv_id=arxiv[0] if arxiv else None, doi=doi, urls=(raw_input,),
        )
        if existing is not None:
            return await _reuse_existing_paper(
                db, scheduler, existing, raw_input=raw_input, collection_id=collection_id,
                tags=tags, force_retranslate=force_retranslate, batch_paper_ids=batch_paper_ids,
            )
    logger.warning("Failed to resolve input %r: %s", raw_input, exc)
    return PaperIngestResultItem(input_raw=raw_input, status="error", error=str(exc))


async def _ingest_single_input(
    *,
    db: Database,
    scheduler: JobScheduler,
    data_dir: Path,
    raw_input: str,
    collection_id: str | None = None,
    tags: list[str] | None = None,
    force_retranslate: bool = False,
    upload_pdf_path: Path | None = None,
    input_kind_override: InputKind | None = None,
    title_override: str | None = None,
    pre_resolved: ResolvedInput | None = None,
    before_enqueue: Callable[[PaperDetail], Awaitable[None]] | None = None,
    batch_paper_ids: set[str] | None = None,
) -> PaperIngestResultItem:
    from .. import sources as sources_mod

    try:
        resolved = pre_resolved if pre_resolved is not None else await sources_mod.resolve_input(
            raw_input,
            upload_pdf_path=upload_pdf_path,
            data_dir=data_dir,
        )
    except Exception as exc:
        return await _handle_resolution_error(
            db=db, scheduler=scheduler, raw_input=raw_input, exc=exc, collection_id=collection_id,
            tags=tags, force_retranslate=force_retranslate, upload_pdf_path=upload_pdf_path,
            batch_paper_ids=batch_paper_ids,
        )

    try:
        return await _ingest_resolved_input(
            db=db, scheduler=scheduler, data_dir=data_dir, raw_input=raw_input, resolved=resolved,
            collection_id=collection_id, tags=tags, force_retranslate=force_retranslate,
            upload_pdf_path=upload_pdf_path, input_kind_override=input_kind_override, title_override=title_override,
            before_enqueue=before_enqueue, batch_paper_ids=batch_paper_ids,
        )
    except (NonPaperPDFError, LLMAuthError, LLMConfigError) as exc:
        return PaperIngestResultItem(input_raw=raw_input, status="error", error=str(exc))
    finally:
        _discard_staged_url_pdf(resolved, data_dir)


async def _ingest_resolved_input(
    *,
    db: Database,
    scheduler: JobScheduler,
    data_dir: Path,
    raw_input: str,
    resolved: ResolvedInput,
    collection_id: str | None,
    tags: list[str] | None,
    force_retranslate: bool,
    upload_pdf_path: Path | None,
    input_kind_override: InputKind | None,
    title_override: str | None,
    before_enqueue: Callable[[PaperDetail], Awaitable[None]] | None,
    batch_paper_ids: set[str] | None,
) -> PaperIngestResultItem:
    from ..sources.fetcher import _persist_local_pdf

    urls = (resolved.original_url, resolved.html_url, resolved.pdf_url, raw_input if upload_pdf_path is None else None)
    has_strong_id = (
        resolved.arxiv_id or resolved.doi
        or resolved.canonical_key.startswith(("arxiv:", "doi:", "openreview:"))
    )
    use_title = not has_strong_id and (
        upload_pdf_path is not None
        or resolved.canonical_key.startswith(("pdf:", "sha256:"))
        or resolved.input_kind in {"html_url", "pdf_url", "pdf_upload", "bookmarklet"}
    )
    title_hint = resolved.title_hint if use_title else None
    existing = await _find_existing_paper(
        db, canonical_key=resolved.canonical_key, arxiv_id=resolved.arxiv_id,
        doi=resolved.doi, urls=urls, title_hint=title_hint,
    )
    if existing is not None:
        return await _reuse_existing_paper(
            db, scheduler, existing, raw_input=raw_input, collection_id=collection_id,
            tags=tags, force_retranslate=force_retranslate, batch_paper_ids=batch_paper_ids,
        )

    screened_origin = (
        resolved.origin_pdf_path is not None
        and await scheduler.screen_pdf_import(resolved, resolved.origin_pdf_path)
    )
    chosen_kind: InputKind = input_kind_override or resolved.input_kind
    chosen_title = (resolved.title_hint or title_override or raw_input).strip()
    try:
        paper = await db.create_paper(
            canonical_key=resolved.canonical_key,
            input_raw=raw_input,
            input_kind=chosen_kind,
            title=chosen_title,
            authors=list(resolved.authors_hint or []),
            abstract_en=resolved.abstract_hint,
            year=resolved.year_hint,
            venue=resolved.venue_hint,
            arxiv_id=resolved.arxiv_id,
            arxiv_version=resolved.arxiv_version,
            doi=resolved.doi,
            source_url=resolved.html_url or resolved.pdf_url,
            original_url=resolved.original_url,
            tags=list(tags or []),
            collection_id=collection_id,
            dedup_urls=urls,
            dedup_title=title_hint,
        )
    except PaperAlreadyExistsError as exc:
        return await _reuse_existing_paper(
            db, scheduler, exc.paper, raw_input=raw_input, collection_id=collection_id, tags=tags,
        )

    dest_pdf: Path | None = None
    if upload_pdf_path is not None and upload_pdf_path.is_file():
        paper_dir = get_paper_dir(paper.id, data_dir=data_dir)
        paper_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        dest_pdf = paper_dir / "origin.pdf"
        await asyncio.to_thread(os.replace, upload_pdf_path, dest_pdf)
    elif resolved.origin_pdf_path is not None and resolved.origin_pdf_path.is_file():
        origin = get_paper_dir(paper.id, data_dir=data_dir) / "origin.pdf"
        dest_pdf = await _persist_local_pdf(origin, resolved.origin_pdf_path)

    resolved_for_job = resolved
    if dest_pdf is not None:
        _discard_staged_url_pdf(resolved, data_dir)
        await db.update_paper(
            paper.id,
            origin_pdf_path=str(dest_pdf),
            available_modes=["pdf_origin"],
        )
        resolved_for_job = replace(resolved, origin_pdf_path=dest_pdf)

    if before_enqueue is not None:
        await before_enqueue(paper)

    payload: dict[str, Any] = {"resolved": resolved_to_dict(resolved_for_job)}
    if screened_origin and dest_pdf is not None:
        payload["screened_pdf_path"] = str(dest_pdf)
    try:
        job = await scheduler.enqueue_job(
            paper.id,
            job_type="ingest_and_translate",
            payload=payload,
            stage_label="排队等待采集与翻译",
        )
        return PaperIngestResultItem(
            input_raw=raw_input,
            paper_id=paper.id,
            job_id=job.id,
            deduplicated=False,
            status="queued",
        )
    except ActiveJobExistsError:
        active = await db.get_active_job_for_paper(paper.id)
        return PaperIngestResultItem(
            input_raw=raw_input,
            paper_id=paper.id,
            job_id=active.id if active else None,
            deduplicated=True,
            status="existing",
        )


# ---------------------------------------------------------------------------
# Ingestion Endpoints (Batch URLs, PDF Upload, Bookmarklet)
# ---------------------------------------------------------------------------


@router.post("/papers/ingest", response_model=PaperIngestResponse)
async def ingest_papers(payload: PaperIngestRequest, request: Request) -> PaperIngestResponse:
    """Ingest one or more URLs / arXiv IDs / DOIs (supports multi-line entries and deduplication)."""
    from .. import sources as sources_mod

    db = _get_db(request)
    scheduler = _get_scheduler(request)
    data_dir = _get_data_dir(request)

    expanded_inputs: list[str] = []
    for raw_entry in payload.inputs:
        for line in raw_entry.splitlines():
            cleaned = line.strip()
            if cleaned:
                expanded_inputs.append(cleaned)

    if not expanded_inputs:
        raise HTTPException(status_code=400, detail="请至少提供一个有效的论文链接、arXiv ID 或 DOI")

    resolve_sem = asyncio.Semaphore(4)

    async def resolve(raw: str) -> ResolvedInput | Exception:
        try:
            async with resolve_sem:
                return await sources_mod.resolve_input(raw, data_dir=data_dir)
        except Exception as exc:
            return exc

    inputs = expanded_inputs[:50]
    tasks = [asyncio.create_task(resolve(raw)) for raw in inputs]
    items: list[PaperIngestResultItem] = []
    batch_paper_ids: set[str] = set()
    try:
        resolutions = await asyncio.gather(*tasks)
        for raw_item, result in zip(inputs, resolutions, strict=True):
            if isinstance(result, Exception):
                item = await _handle_resolution_error(
                    db=db, scheduler=scheduler, raw_input=raw_item, exc=result, collection_id=payload.collection_id,
                    tags=payload.tags, force_retranslate=payload.force_retranslate,
                    batch_paper_ids=batch_paper_ids,
                )
            else:
                item = await _ingest_single_input(
                    db=db,
                    scheduler=scheduler,
                    data_dir=data_dir,
                    raw_input=raw_item,
                    collection_id=payload.collection_id,
                    tags=payload.tags,
                    force_retranslate=payload.force_retranslate,
                    pre_resolved=result,
                    batch_paper_ids=batch_paper_ids,
                )
            if item.paper_id is not None:
                batch_paper_ids.add(item.paper_id)
            items.append(item)
        return PaperIngestResponse(items=items)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        for result in await asyncio.gather(*tasks, return_exceptions=True):
            if isinstance(result, ResolvedInput):
                _discard_staged_url_pdf(result, data_dir)


@router.post("/papers/upload", response_model=PaperIngestResultItem)
async def upload_paper_pdf(
    request: Request,
    file: UploadFile = File(...),
    collection_id: str | None = Form(default=None),
    tags: str | None = Form(default=None),
) -> PaperIngestResultItem:
    """Upload a local PDF with content and metadata deduplication and size/header validation."""
    db = _get_db(request)
    scheduler = _get_scheduler(request)
    data_dir = _get_data_dir(request)

    filename = (file.filename or "uploaded.pdf").strip()
    staging_dir = (data_dir / "papers" / ".uploads").resolve()
    staging_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp_path = staging_dir / f"upload_{uuid.uuid4().hex}.pdf"

    total_bytes = 0
    header_probe = bytearray()
    try:
        with tmp_path.open("wb") as fh:
            while True:
                chunk = await file.read(_UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > SAFE_FETCH_MAX_PDF_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"PDF 文件体积超过上限（{SAFE_FETCH_MAX_PDF_BYTES // (1024 * 1024)} MB）",
                    )
                if len(header_probe) < 1024:
                    header_probe.extend(chunk[: 1024 - len(header_probe)])
                await asyncio.to_thread(fh.write, chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="上传的 PDF 文件为空")
        if b"%PDF" not in bytes(header_probe):
            raise HTTPException(status_code=400, detail="文件不是有效的 PDF 格式（缺少 %PDF 文件头）")

        parsed_tags = _parse_form_tags(tags)
        return await _ingest_single_input(
            db=db,
            scheduler=scheduler,
            data_dir=data_dir,
            raw_input=filename,
            collection_id=collection_id,
            tags=parsed_tags,
            upload_pdf_path=tmp_path,
            input_kind_override="pdf_upload",
        )
    finally:
        await file.close()
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


@router.post("/papers/bookmarklet", response_model=PaperIngestResultItem)
async def ingest_bookmarklet(
    payload: BookmarkletPayload, request: Request
) -> PaperIngestResultItem:
    """Ingest a paper URL sent from the browser Bookmarklet after verifying client token."""
    expected_token: str = request.app.state.client_token
    if payload.token is not None and not verify_client_token(payload.token, expected_token):
        raise HTTPException(status_code=403, detail="Invalid bookmarklet token")
    if payload.auto_start and not verify_client_token(payload.token, expected_token):
        raise HTTPException(status_code=403, detail="Bookmarklet auto_start requires valid token")

    db = _get_db(request)
    scheduler = _get_scheduler(request)
    data_dir = _get_data_dir(request)

    return await _ingest_single_input(
        db=db,
        scheduler=scheduler,
        data_dir=data_dir,
        raw_input=payload.url.strip(),
        input_kind_override="bookmarklet",
        title_override=payload.title,
    )


# ---------------------------------------------------------------------------
# Paper Listing, Inspection, Patch, Delete & DB-First SSE
# ---------------------------------------------------------------------------


@router.get("/papers", response_model=list[PaperSummary])
async def list_papers(
    request: Request,
    reading_status: ReadingStatus | None = None,
    starred: bool | None = None,
    collection_id: str | None = None,
    tag: str | None = None,
    pipeline_state: PaperPipelineState | None = None,
    sort: PaperSort | None = None,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> list[PaperSummary]:
    db = _get_db(request)
    return await db.list_papers(
        reading_status=reading_status,
        starred=starred,
        collection_id=collection_id,
        tag=tag,
        pipeline_state=pipeline_state,
        sort=sort,
        limit=limit,
        offset=offset,
    )


@router.get("/papers/{paper_id}", response_model=PaperDetail)
async def get_paper(paper_id: str, request: Request) -> PaperDetail:
    db = _get_db(request)
    paper = await db.get_paper(paper_id)
    if paper is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    return paper


@router.post("/papers/{paper_id}/refresh-structure", response_model=PaperDetail)
async def refresh_paper_structure(paper_id: str, request: Request, audit_visuals: bool = False) -> PaperDetail:
    """Reconcile the masthead, hero illustration and TOC without replacing translations."""
    try:
        paper = await request.app.state.translation_pipeline.refresh_structure(
            paper_id, force=True, audit_visuals=audit_visuals,
        )
    except (LLMAuthError, LLMConfigError) as exc:
        raise_llm_http_error(exc, fallback_detail="论文结构刷新失败", context="Paper structure refresh")
    except PaperStructureChangedError as exc:
        raise HTTPException(status_code=409, detail="Paper changed during structure refresh") from exc
    if paper is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    return paper


@router.get("/papers/{paper_id}/state", response_model=PaperStateSnapshot)
async def get_paper_state(paper_id: str, request: Request) -> PaperStateSnapshot:
    """Authoritative DB-First state snapshot for initial SSE sync and resync."""
    db = _get_db(request)
    snapshot = await db.get_paper_state_snapshot(paper_id)
    if snapshot is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    return snapshot


@router.get("/papers/{paper_id}/events")
async def stream_paper_events(paper_id: str, request: Request) -> StreamingResponse:
    """Server-Sent Events stream of `SSEEvent` JSON payloads for a single paper."""
    db = _get_db(request)
    paper = await db.get_paper(paper_id)
    if paper is None:
        raise HTTPException(status_code=404, detail="Paper not found")

    event_bus = _get_event_bus(request)
    return StreamingResponse(
        event_bus.stream_sse(paper_id, request=request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.patch("/papers/{paper_id}", response_model=PaperDetail)
async def patch_paper(
    paper_id: str, payload: PaperUpdateRequest, request: Request
) -> PaperDetail:
    db = _get_db(request)
    raw_updates = payload.model_dump(exclude_unset=True, exclude={"mark_opened"})
    nullable_fields = {"last_scroll_anchor", "title_zh", "user_rating"}
    updates = {
        k: v
        for k, v in raw_updates.items()
        if v is not None or (k in nullable_fields and k in payload.model_fields_set)
    }
    updated = await db.update_paper(paper_id, mark_opened=payload.mark_opened, **updates)
    if updated is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    if "title_zh" in updates:
        await db.reindex_paper_fts(paper_id)
    return updated


@router.delete("/papers/{paper_id}")
async def delete_paper(paper_id: str, request: Request) -> dict[str, bool]:
    db = _get_db(request)
    scheduler = _get_scheduler(request)
    data_dir = _get_data_dir(request)

    existing = await db.get_paper(paper_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="Paper not found")

    await scheduler.cancel_all_paper_tasks(paper_id)
    deleted = await db.delete_paper(paper_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Paper not found")

    try:
        paper_dir = get_paper_dir(paper_id, data_dir=data_dir)
        if paper_dir.exists():
            await asyncio.to_thread(shutil.rmtree, paper_dir, True)
    except ValueError:
        pass
    return {"deleted": True}


# ---------------------------------------------------------------------------
# Job Control, Polish Application & Single-Block Retranslation
# ---------------------------------------------------------------------------


@router.post("/papers/{paper_id}/resume", response_model=JobState)
async def resume_paper(paper_id: str, request: Request) -> JobState:
    db = _get_db(request)
    scheduler = _get_scheduler(request)
    paper = await db.get_paper(paper_id)
    if paper is None:
        raise HTTPException(status_code=404, detail="Paper not found")

    active_job = await scheduler.preempt_auto_dual_pdf(paper_id)
    if active_job is not None:
        if active_job.job_type == "fallback_babeldoc":
            raise HTTPException(status_code=409, detail="该论文已有其他进行中的任务，请先取消")
        return active_job

    try:
        return await scheduler.enqueue_job(
            paper_id,
            job_type="ingest_and_translate",
            payload={"resume": True},
            stage_label="正在从断点继续处理",
        )
    except ActiveJobExistsError:
        active = await db.get_active_job_for_paper(paper_id)
        if active is not None and active.job_type != "fallback_babeldoc":
            return active
        raise HTTPException(status_code=409, detail="该论文已有进行中的任务") from None


@router.post("/papers/{paper_id}/cancel")
async def cancel_paper(paper_id: str, request: Request) -> dict[str, bool]:
    db = _get_db(request)
    scheduler = _get_scheduler(request)
    paper = await db.get_paper(paper_id)
    if paper is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    cancelled = await scheduler.cancel_paper_job(paper_id)
    return {"cancelled": cancelled}


@router.post("/papers/{paper_id}/retranslate", response_model=JobState)
async def retranslate_paper(paper_id: str, request: Request) -> JobState:
    db = _get_db(request)
    scheduler = _get_scheduler(request)
    paper = await db.get_paper(paper_id)
    if paper is None:
        raise HTTPException(status_code=404, detail="Paper not found")

    active = await scheduler.preempt_auto_dual_pdf(paper_id)
    if active is not None:
        if active.job_type == "retranslate_html":
            return active
        raise HTTPException(status_code=409, detail="该论文已有其他进行中的任务，请先取消")

    try:
        return await scheduler.enqueue_job(
            paper_id,
            job_type="retranslate_html",
            stage_label="排队重新翻译 HTML 正文",
        )
    except ActiveJobExistsError:
        active = await db.get_active_job_for_paper(paper_id)
        if active is not None and active.job_type == "retranslate_html":
            return active
        raise HTTPException(status_code=409, detail="该论文已有进行中的任务") from None


@router.post("/papers/{paper_id}/fallback-pdf", response_model=JobState)
async def fallback_pdf(paper_id: str, request: Request) -> JobState:
    db = _get_db(request)
    scheduler = _get_scheduler(request)
    paper = await db.get_paper(paper_id)
    if paper is None:
        raise HTTPException(status_code=404, detail="Paper not found")

    await scheduler.cancel_pending_auto_dual_pdf(paper_id)
    active = await db.get_active_job_for_paper(paper_id)
    if active is not None:
        if active.job_type == "fallback_babeldoc":
            return active
        raise HTTPException(status_code=409, detail="该论文已有其他进行中的任务，请先取消")

    try:
        return await scheduler.enqueue_job(
            paper_id,
            job_type="fallback_babeldoc",
            stage_label="排队生成双语 PDF",
        )
    except ActiveJobExistsError:
        active = await db.get_active_job_for_paper(paper_id)
        if active is not None and active.job_type == "fallback_babeldoc":
            return active
        raise HTTPException(status_code=409, detail="该论文已有进行中的任务") from None


@router.post("/papers/{paper_id}/apply-polish")
async def apply_polish(
    paper_id: str,
    request: Request,
    payload: ApplyPolishRequest | None = None,
) -> dict[str, int]:
    db = _get_db(request)
    paper = await db.get_paper(paper_id)
    if paper is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    block_ids = payload.block_ids if payload else None
    applied = await db.apply_polished_blocks(paper_id, block_ids=block_ids, data_dir=_get_data_dir(request))
    return {"applied_count": applied}


@router.post("/papers/{paper_id}/refresh-visuals")
async def refresh_paper_visuals(
    paper_id: str,
    request: Request,
    force: bool = Query(default=True),
) -> dict[str, object]:
    """Upgrade figures and tables while preserving translations and verified PDF crops."""
    from .. import sources as sources_mod

    db = _get_db(request)
    data_dir = _get_data_dir(request)
    event_bus = _get_event_bus(request)

    paper = await db.get_paper(paper_id)
    if paper is None:
        raise HTTPException(status_code=404, detail="Paper not found")

    blocks = await db.list_blocks(paper_id)
    if not blocks:
        return {
            "paper_id": paper_id,
            "total_visuals": 0,
            "upgraded_count": 0,
            "tex_asset_count": 0,
            "pdf_crop_count": 0,
            "skipped_count": 0,
            "failed_count": 0,
            "updated_block_ids": [],
            "has_origin_pdf": bool(paper.origin_pdf_path),
        }

    paper_dir = get_paper_dir(paper_id, data_dir=data_dir)
    origin_pdf: Path | None = None
    if paper.origin_pdf_path and Path(paper.origin_pdf_path).is_file():
        origin_pdf = Path(paper.origin_pdf_path)
    elif (paper_dir / "origin.pdf").is_file():
        origin_pdf = paper_dir / "origin.pdf"

    if origin_pdf is None:
        resolved_pdf: ResolvedInput | None = None
        try:
            resolved_pdf = await sources_mod.resolve_input(paper.input_raw, data_dir=data_dir)
            with tempfile.TemporaryDirectory(prefix=".refresh-pdf-", dir=data_dir) as stage:
                fetched_pdf = await sources_mod.ensure_origin_pdf(
                    paper_id, resolved_pdf, data_dir=Path(stage),
                )
                if fetched_pdf and Path(fetched_pdf).is_file():
                    staged_pdf = Path(fetched_pdf)
                    origin_pdf = paper_dir / "origin.pdf"
                    if not await db.write_paper_cache(
                        paper_id, lambda: None if origin_pdf.is_file() else staged_pdf.replace(origin_pdf),
                        data_dir=data_dir,
                    ):
                        raise HTTPException(status_code=404, detail="Paper not found")
                    if await db.update_paper(
                        paper_id, origin_pdf_path=str(origin_pdf), add_available_modes=("pdf_origin",),
                    ) is None:
                        raise HTTPException(status_code=404, detail="Paper not found")
        except HTTPException:
            raise
        except Exception as exc:
            logger.warning("Failed to fetch origin.pdf during refresh-visuals for %s: %s", paper_id, exc)
        finally:
            if resolved_pdf is not None:
                _discard_staged_url_pdf(resolved_pdf, data_dir)

    tex_path: Path | None = None
    if paper.tex_source_path and Path(paper.tex_source_path).is_file():
        tex_path = Path(paper.tex_source_path)
    else:
        for cand_name in ("source.tar.gz", "source.tex"):
            cand = paper_dir / cand_name
            if cand.is_file():
                tex_path = cand
                break

    if tex_path is not None and paper.quality_report is not None:
        issues = paper.quality_report.issues
        if any(issue.code == "pdf_text_divergence" for issue in issues) or (
            origin_pdf is not None and not tex_matches_origin_pdf(issues)
        ):
            tex_path = None

    if origin_pdf is None and tex_path is None:
        raise HTTPException(
            status_code=400,
            detail="无法获取论文原始 PDF 或 TeX 源码，无法升级图表",
        )

    pdf_only = paper.source_kind in {"local_pdf", "pdf_only"} or (
        paper.source_kind is None and paper.input_kind in {"pdf_upload", "pdf_url"}
    )
    protect_vlm_crops = pdf_only and any(block.dom_attrs.get("visual_source") == "vlm_crop" for block in blocks)
    try:
        report, updated_block_ids, changed = await refresh_pdf_visual_blocks(
            db, paper, blocks, data_dir=data_dir, pdf_path=origin_pdf, tex_path=tex_path,
            force=force and not protect_vlm_crops,
        )
    except PaperStructureChangedError as exc:
        if await db.get_paper(paper_id) is None:
            raise HTTPException(status_code=404, detail="Paper not found") from exc
        raise HTTPException(status_code=409, detail="Paper changed during visual refresh") from exc

    if changed:
        await event_bus.emit(
            paper_id,
            "resync",
            {
                "reason": "visuals_refreshed",
                "upgraded_count": report.upgraded_count,
                "updated_block_ids": updated_block_ids,
            },
        )

    return {
        "paper_id": paper_id,
        "total_visuals": report.total_visuals,
        "upgraded_count": report.upgraded_count,
        "tex_asset_count": report.tex_asset_count,
        "pdf_crop_count": report.pdf_crop_count,
        "skipped_count": report.skipped_count,
        "failed_count": report.failed_count,
        "updated_block_ids": updated_block_ids,
        "has_origin_pdf": origin_pdf is not None,
    }


@router.get("/papers/{paper_id}/layout", response_model=PaperLayoutHints)
async def get_paper_layout(paper_id: str, request: Request) -> PaperLayoutHints:
    """Return cached `layout_hints.json` or fast deterministic PDF/DOM layout profile (zero LLM latency)."""
    from .. import sources as sources_mod

    db = _get_db(request)
    data_dir = _get_data_dir(request)
    paper = await db.get_paper(paper_id)
    if paper is None:
        raise HTTPException(status_code=404, detail="Paper not found")

    cached = await asyncio.to_thread(sources_mod.load_layout_hints, paper_id, data_dir=data_dir)
    if cached is not None:
        return cached

    blocks = await db.list_blocks(paper_id)
    paper_dir = get_paper_dir(paper_id, data_dir=data_dir)
    origin_pdf: Path | None = None
    if paper.origin_pdf_path and Path(paper.origin_pdf_path).is_file():
        origin_pdf = Path(paper.origin_pdf_path)
    elif (paper_dir / "origin.pdf").is_file():
        origin_pdf = paper_dir / "origin.pdf"

    return await asyncio.to_thread(
        sources_mod.analyze_pdf_layout_profile,
        origin_pdf,
        blocks,
        paper_id=paper_id,
    )


@router.post("/papers/{paper_id}/optimize-layout", response_model=PaperLayoutHints)
async def optimize_paper_layout(paper_id: str, request: Request) -> PaperLayoutHints:
    """Run deterministic PDF/DOM layout analysis + LLM dynamic editorial optimization and persist."""
    from .. import sources as sources_mod

    db = _get_db(request)
    data_dir = _get_data_dir(request)
    paper = await db.get_paper(paper_id)
    if paper is None:
        raise HTTPException(status_code=404, detail="Paper not found")

    blocks = await db.list_blocks(paper_id)
    paper_dir = get_paper_dir(paper_id, data_dir=data_dir)
    origin_pdf: Path | None = None
    if paper.origin_pdf_path and Path(paper.origin_pdf_path).is_file():
        origin_pdf = Path(paper.origin_pdf_path)
    elif (paper_dir / "origin.pdf").is_file():
        origin_pdf = paper_dir / "origin.pdf"

    pdf_profile = await asyncio.to_thread(
        sources_mod.analyze_pdf_layout_profile,
        origin_pdf,
        blocks,
        paper_id=paper_id,
    )
    llm_client = getattr(request.app.state, "llm_client", None)
    enriched = await sources_mod.optimize_layout_with_llm(
        paper,
        blocks,
        pdf_profile,
        llm=llm_client,
        data_dir=data_dir,
        db=db,
    )
    if not enriched.llm_enriched:
        await db.write_paper_cache(
            paper_id, lambda: sources_mod.save_layout_hints(paper_id, enriched, data_dir=data_dir), data_dir=data_dir
        )
    return enriched


@router.post("/papers/{paper_id}/blocks/{block_id}/retranslate", response_model=PaperBlock)
async def retranslate_block(
    paper_id: str,
    block_id: str,
    request: Request,
    payload: RetranslateBlockRequest | None = None,
) -> PaperBlock:
    db = _get_db(request)
    pipeline = request.app.state.translation_pipeline

    paper = await db.get_paper(paper_id)
    if paper is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    block = await db.get_block(paper_id, block_id)
    if block is None:
        raise HTTPException(status_code=404, detail="Block not found")

    try:
        updated = await pipeline.retranslate_single_block(
            paper_id,
            block_id,
            hint=payload.hint if payload else None,
            model_override=payload.model_override if payload else None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise_llm_http_error(
            exc, fallback_detail="单段重译失败，请稍后重试", context=f"Retranslate block ({paper_id}/{block_id})",
        )

    return updated


# ---------------------------------------------------------------------------
# Offline Assets (Strict Path Confinement), PDF Variants & Export
# ---------------------------------------------------------------------------


@router.get("/papers/{paper_id}/assets/{asset_path:path}")
async def serve_paper_asset(paper_id: str, asset_path: str, request: Request) -> FileResponse:
    """Serve solidified offline images/CSS strictly confined within `data/papers/<id>/assets/`."""
    data_dir = _get_data_dir(request)
    try:
        validate_safe_id(paper_id, label="paper_id")
    except ValueError:
        raise HTTPException(status_code=404, detail="Asset not found") from None

    if (
        not asset_path
        or "\x00" in asset_path
        or "\\" in asset_path
        or asset_path.startswith("/")
    ):
        raise HTTPException(status_code=404, detail="Asset not found")

    posix_parts = PurePosixPath(asset_path).parts
    if not posix_parts or any(part in {"..", "."} for part in posix_parts):
        raise HTTPException(status_code=404, detail="Asset not found")

    assets_dir = get_paper_assets_dir(paper_id, data_dir=data_dir).resolve()
    candidate = (assets_dir / asset_path).resolve()
    if candidate.is_relative_to(assets_dir) and candidate != assets_dir and candidate.is_file():
        headers: dict[str, str] = {
            "Cache-Control": "public, max-age=86400",
            "X-Content-Type-Options": "nosniff",
        }
        suffix_lower = candidate.suffix.lower()
        media_type: str | None = {
            ".webp": "image/webp",
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".gif": "image/gif",
            ".avif": "image/avif",
            ".ico": "image/x-icon",
            ".svg": "image/svg+xml",
            ".svgz": "image/svg+xml",
            ".css": "text/css; charset=utf-8",
        }.get(suffix_lower)
        if suffix_lower in {".svg", ".svgz"}:
            headers["Content-Security-Policy"] = "default-src 'none'; sandbox"
        elif suffix_lower in {".html", ".htm", ".xhtml", ".xml"}:
            headers["Content-Security-Policy"] = "default-src 'none'; sandbox"
        return FileResponse(
            candidate,
            media_type=media_type,
            headers=headers,
        )

    # Support scoped.css if saved directly under data/papers/<id>/scoped.css
    if asset_path == "scoped.css":
        paper_dir = get_paper_dir(paper_id, data_dir=data_dir).resolve()
        css_candidate = (paper_dir / "scoped.css").resolve()
        if css_candidate.is_relative_to(paper_dir) and css_candidate.is_file():
            return FileResponse(
                css_candidate,
                media_type="text/css; charset=utf-8",
                headers={
                    "Cache-Control": "public, max-age=86400",
                    "X-Content-Type-Options": "nosniff",
                },
            )

    raise HTTPException(status_code=404, detail="Asset not found")


@router.get("/papers/{paper_id}/pdf/{variant}")
async def serve_paper_pdf(
    paper_id: str,
    variant: Literal["origin", "mono", "dual"],
    request: Request,
    download: bool = Query(default=False),
) -> FileResponse:
    """Serve `origin.pdf`, `mono.pdf`, or `dual.pdf` with optional attachment download."""
    db = _get_db(request)
    data_dir = _get_data_dir(request)

    paper = await db.get_paper(paper_id)
    if paper is None:
        raise HTTPException(status_code=404, detail="Paper not found")

    paper_dir = get_paper_dir(paper_id, data_dir=data_dir).resolve()
    path_map = {
        "origin": paper.origin_pdf_path,
        "mono": paper.mono_pdf_path,
        "dual": paper.dual_pdf_path,
    }
    raw_path = path_map[variant]
    candidate = Path(raw_path).resolve() if raw_path else (paper_dir / f"{variant}.pdf").resolve()

    if not candidate.is_file():
        fallback = (paper_dir / f"{variant}.pdf").resolve()
        if fallback.is_file():
            candidate = fallback
        else:
            raise HTTPException(status_code=404, detail=f"PDF variant {variant!r} not available")

    if not candidate.is_relative_to(paper_dir):
        raise HTTPException(status_code=404, detail="PDF path out of bounds")

    safe_prefix = re.sub(r"[^A-Za-z0-9._-]+", "_", paper.arxiv_id or paper.id)
    dl_filename = f"{safe_prefix}_{variant}.pdf"
    disposition = "attachment" if download else "inline"
    return FileResponse(
        candidate,
        media_type="application/pdf",
        headers={"Content-Disposition": f'{disposition}; filename="{dl_filename}"'},
    )


@router.get("/papers/{paper_id}/export/{fmt}", response_model=ExportResponse)
async def export_paper_route(
    paper_id: str,
    fmt: Literal["markdown", "bibtex"],
    request: Request,
) -> ExportResponse:
    db = _get_db(request)
    paper = await db.get_paper(paper_id)
    if paper is None:
        raise HTTPException(status_code=404, detail="Paper not found")

    blocks = await db.list_blocks(paper_id) if fmt == "markdown" else []
    annotations = await db.list_annotations(paper_id) if fmt == "markdown" else []
    return export_paper(paper, blocks, annotations, fmt)
