"""System config, search, annotations, collections, and glossary REST routes."""

from __future__ import annotations

import sqlite3

from fastapi import APIRouter, HTTPException, Query, Request

from .. import __version__
from ..community.notes import NotesBackup, NotesImportResult, import_notes
from ..config import BABELDOC_PYTHON
from ..db import Database
from ..schemas import (
    Annotation,
    AnnotationCreate,
    AnnotationUpdate,
    BootstrapResponse,
    Collection,
    CollectionCreate,
    CollectionUpdate,
    GlossaryCategory,
    GlossaryTerm,
    GlossaryTermCreate,
    GlossaryTermUpdate,
    HealthResponse,
    ModelInfo,
    PublicSettings,
    SearchResponse,
    SettingsUpdate,
)
from ._errors import raise_llm_http_error

router = APIRouter(prefix="/api", tags=["library"])


def _get_db(request: Request) -> Database:
    return request.app.state.db


@router.post("/library/import-notes")
async def import_library_notes(payload: NotesBackup, request: Request) -> NotesImportResult:
    return await import_notes(_get_db(request), payload)


# ---------------------------------------------------------------------------
# System & Config
# ---------------------------------------------------------------------------


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request) -> HealthResponse:
    scheduler = getattr(request.app.state, "scheduler", None)
    db_ready = bool(getattr(request.app.state, "db_ready", False))
    return HealthResponse(
        status="ok",
        version=__version__,
        db_ready=db_ready,
        babeldoc_ready=BABELDOC_PYTHON.is_file(),
        active_jobs=scheduler.active_job_count if scheduler is not None else 0,
    )


@router.get("/bootstrap", response_model=BootstrapResponse)
async def bootstrap(request: Request) -> BootstrapResponse:
    db = _get_db(request)
    settings = await db.get_settings()
    return BootstrapResponse(
        client_token=request.app.state.client_token,
        version=__version__,
        settings=settings.to_public(),
    )


@router.get("/settings", response_model=PublicSettings)
async def get_settings(request: Request) -> PublicSettings:
    db = _get_db(request)
    return (await db.get_settings()).to_public()


@router.patch("/settings", response_model=PublicSettings)
async def patch_settings(payload: SettingsUpdate, request: Request) -> PublicSettings:
    db = _get_db(request)
    updated = await db.update_settings(payload)
    scheduler = getattr(request.app.state, "scheduler", None)
    if scheduler is not None:
        scheduler.notify()
    return updated.to_public()


@router.get("/models", response_model=list[ModelInfo])
async def list_models(request: Request) -> list[ModelInfo]:
    db = _get_db(request)
    llm_client = request.app.state.llm_client
    settings = await db.get_settings()
    try:
        return await llm_client.list_models(settings)
    except Exception as exc:
        raise_llm_http_error(exc, fallback_detail="无法获取模型列表，请稍后重试", context="List models")


# ---------------------------------------------------------------------------
# Full-Text Search (FTS5 Trigram + LIKE Fallback)
# ---------------------------------------------------------------------------


@router.get("/search", response_model=SearchResponse)
async def search_library(
    request: Request,
    q: str = Query(default=""),
    paper_id: str | None = Query(default=None),
    limit: int = Query(default=30, ge=1, le=200),
) -> SearchResponse:
    db = _get_db(request)
    return await db.search(q, paper_id=paper_id, limit=limit)


# ---------------------------------------------------------------------------
# Annotations CRUD
# ---------------------------------------------------------------------------


@router.get("/papers/{paper_id}/annotations", response_model=list[Annotation])
async def list_paper_annotations(paper_id: str, request: Request) -> list[Annotation]:
    db = _get_db(request)
    paper = await db.get_paper(paper_id)
    if paper is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    return await db.list_annotations(paper_id)


@router.post("/papers/{paper_id}/annotations", response_model=Annotation)
async def create_paper_annotation(
    paper_id: str, payload: AnnotationCreate, request: Request
) -> Annotation:
    db = _get_db(request)
    paper = await db.get_paper(paper_id)
    if paper is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    return await db.create_annotation(paper_id, payload)


@router.patch("/annotations/{annotation_id}", response_model=Annotation)
async def update_annotation(
    annotation_id: str, payload: AnnotationUpdate, request: Request
) -> Annotation:
    db = _get_db(request)
    updated = await db.update_annotation(annotation_id, payload)
    if updated is None:
        raise HTTPException(status_code=404, detail="Annotation not found")
    return updated


@router.delete("/annotations/{annotation_id}")
async def delete_annotation(annotation_id: str, request: Request) -> dict[str, bool]:
    db = _get_db(request)
    deleted = await db.delete_annotation(annotation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Annotation not found")
    return {"deleted": True}


# ---------------------------------------------------------------------------
# Collections CRUD
# ---------------------------------------------------------------------------


@router.get("/collections", response_model=list[Collection])
async def list_collections(request: Request) -> list[Collection]:
    db = _get_db(request)
    return await db.list_collections()


@router.post("/collections", response_model=Collection)
async def create_collection(payload: CollectionCreate, request: Request) -> Collection:
    db = _get_db(request)
    try:
        return await db.create_collection(payload)
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail="同名专题集合已存在") from exc


@router.patch("/collections/{collection_id}", response_model=Collection)
async def update_collection(
    collection_id: str, payload: CollectionUpdate, request: Request
) -> Collection:
    db = _get_db(request)
    try:
        updated = await db.update_collection(collection_id, payload)
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail="同名专题集合已存在") from exc
    if updated is None:
        raise HTTPException(status_code=404, detail="Collection not found")
    return updated


@router.delete("/collections/{collection_id}")
async def delete_collection(collection_id: str, request: Request) -> dict[str, bool]:
    db = _get_db(request)
    deleted = await db.delete_collection(collection_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Collection not found")
    return {"deleted": True}


@router.post("/collections/{collection_id}/papers/{paper_id}")
async def add_paper_to_collection(
    collection_id: str, paper_id: str, request: Request
) -> dict[str, bool]:
    db = _get_db(request)
    paper = await db.get_paper(paper_id)
    if paper is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    collections = await db.list_collections()
    if not any(c.id == collection_id for c in collections):
        raise HTTPException(status_code=404, detail="Collection not found")
    await db.add_paper_to_collection(paper_id, collection_id)
    return {"ok": True}


@router.delete("/collections/{collection_id}/papers/{paper_id}")
async def remove_paper_from_collection(
    collection_id: str, paper_id: str, request: Request
) -> dict[str, bool]:
    db = _get_db(request)
    await db.remove_paper_from_collection(paper_id, collection_id)
    return {"ok": True}


# ---------------------------------------------------------------------------
# Glossary CRUD
# ---------------------------------------------------------------------------


@router.get("/glossary", response_model=list[GlossaryTerm])
async def list_glossary(
    request: Request,
    category: GlossaryCategory | None = Query(default=None),
    enabled_only: bool = Query(default=False),
) -> list[GlossaryTerm]:
    db = _get_db(request)
    categories = [category] if category is not None else None
    return await db.list_glossary_terms(enabled_only=enabled_only, categories=categories)


@router.post("/glossary", response_model=GlossaryTerm)
async def upsert_glossary(payload: GlossaryTermCreate, request: Request) -> GlossaryTerm:
    db = _get_db(request)
    return await db.upsert_glossary_term(payload)


@router.patch("/glossary/{term_id}", response_model=GlossaryTerm)
async def update_glossary(
    term_id: int, payload: GlossaryTermUpdate, request: Request
) -> GlossaryTerm:
    db = _get_db(request)
    try:
        updated = await db.update_glossary_term(term_id, payload)
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail="该分类下已存在相同术语") from exc
    if updated is None:
        raise HTTPException(status_code=404, detail="Glossary term not found")
    return updated


@router.delete("/glossary/{term_id}")
async def delete_glossary(term_id: int, request: Request) -> dict[str, bool]:
    db = _get_db(request)
    deleted = await db.delete_glossary_term(term_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Glossary term not found")
    return {"deleted": True}
