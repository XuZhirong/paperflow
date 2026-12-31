"""AI Companion, AI-Native reading capabilities, and dry-run model connection routes."""

from __future__ import annotations

from typing import NoReturn

from fastapi import APIRouter, Body, HTTPException, Query, Request
from pydantic import BaseModel

from ..ai_native import AINativeService
from ..companion import AICompanionService
from ..db import Database
from ..domain_errors import InvalidAIRequest, ResourceNotFound
from ..schemas import (
    AskLibraryRequest,
    AskLibraryResponse,
    BlogGenerateResponse,
    ChatMessage,
    ChatSendRequest,
    ChatSendResponse,
    ChatThread,
    CompareRequest,
    CompareResult,
    DiagramResponse,
    FocusMapResponse,
    FormulaExplainRequest,
    FormulaExplainResponse,
    InlineExplainRequest,
    InlineExplainResponse,
    ModelInfo,
    ModelTestRequest,
    PaperDetail,
    ReferenceResolveRequest,
    ReferenceResolveResponse,
    Settings,
    SuggestQuestionsRequest,
    SuggestQuestionsResponse,
)
from ..sources.paper_identity import CARD_META_FIELDS
from ..sources.reference_resolver import resolve_reference
from ._errors import raise_llm_http_error

router = APIRouter(prefix="/api", tags=["ai"])


class BlogGenerateRequest(BaseModel):
    force: bool = False


class ForceGenerateRequest(BaseModel):
    force: bool = False


def _get_db(request: Request) -> Database:
    return request.app.state.db


def _get_companion(request: Request) -> AICompanionService:
    return request.app.state.companion


def _get_ai_native(request: Request) -> AINativeService:
    return request.app.state.ai_native_service


def _raise_ai_http_error(exc: Exception, *, fallback_detail: str, context: str) -> NoReturn:
    if isinstance(exc, ResourceNotFound):
        raise HTTPException(status_code=404, detail=str(exc.args[0])) from exc
    if isinstance(exc, InvalidAIRequest):
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    raise_llm_http_error(exc, fallback_detail=fallback_detail, context=context)


@router.post("/references/resolve", response_model=ReferenceResolveResponse)
async def resolve_paper_reference(
    payload: ReferenceResolveRequest, request: Request
) -> ReferenceResolveResponse:
    return await resolve_reference(payload, _get_db(request))


# ---------------------------------------------------------------------------
# Dry-Run Model Connection Test (Does NOT mutate saved settings)
# ---------------------------------------------------------------------------


@router.post("/models/test", response_model=list[ModelInfo])
async def test_model_connection(
    payload: ModelTestRequest, request: Request
) -> list[ModelInfo]:
    llm_client = request.app.state.llm_client
    if payload.api_key is None:
        saved = await _get_db(request).get_settings()
        if payload.base_url.strip().rstrip("/") == saved.base_url.strip().rstrip("/"):
            effective_api_key = saved.api_key
        else:
            effective_api_key = ""
    else:
        effective_api_key = payload.api_key
    draft_settings = Settings(base_url=payload.base_url, api_key=effective_api_key)
    try:
        return await llm_client.list_models(draft_settings)
    except Exception as exc:
        _raise_ai_http_error(
            exc,
            fallback_detail="无法连接到模型服务，请检查接口地址和网络状态",
            context="Dry-run model connection test",
        )


# ---------------------------------------------------------------------------
# Companion Chat, Formula Breakdown, Blog & Cross-Paper Compare
# ---------------------------------------------------------------------------


@router.get("/papers/{paper_id}/chat/threads", response_model=list[ChatThread])
async def list_paper_chat_threads(paper_id: str, request: Request) -> list[ChatThread]:
    db = _get_db(request)
    paper = await db.get_paper(paper_id)
    if paper is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    return await db.list_chat_threads(paper_id=paper_id)


@router.get("/chat/threads/{thread_id}/messages", response_model=list[ChatMessage])
async def list_chat_thread_messages(thread_id: str, request: Request) -> list[ChatMessage]:
    db = _get_db(request)
    thread = await db.get_chat_thread(thread_id)
    if thread is None:
        raise HTTPException(status_code=404, detail="Chat thread not found")
    return await db.list_chat_messages(thread_id)


@router.post("/chat/send", response_model=ChatSendResponse)
async def send_chat_message(payload: ChatSendRequest, request: Request) -> ChatSendResponse:
    companion = _get_companion(request)
    try:
        return await companion.send_chat(payload)
    except Exception as exc:
        _raise_ai_http_error(
            exc,
            fallback_detail="助手服务暂时不可用，请稍后重试",
            context="AI companion chat",
        )


@router.delete("/chat/threads/{thread_id}")
async def delete_chat_thread(thread_id: str, request: Request) -> dict[str, bool]:
    db = _get_db(request)
    deleted = await db.delete_chat_thread(thread_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Chat thread not found")
    return {"deleted": True}


@router.post("/ai/formula-explain", response_model=FormulaExplainResponse)
async def explain_formula(
    payload: FormulaExplainRequest, request: Request
) -> FormulaExplainResponse:
    companion = _get_companion(request)
    try:
        return await companion.explain_formula(payload)
    except Exception as exc:
        _raise_ai_http_error(
            exc,
            fallback_detail="公式拆解暂时不可用，请稍后重试",
            context="Formula explanation",
        )


@router.post("/papers/{paper_id}/blog", response_model=BlogGenerateResponse)
async def generate_paper_blog(
    paper_id: str,
    request: Request,
    force: bool = Query(default=False),
    body: BlogGenerateRequest | None = Body(default=None),
) -> BlogGenerateResponse:
    companion = _get_companion(request)
    should_force = force or (body.force if body is not None else False)
    try:
        blog_md, insight = await companion.generate_insight(paper_id, force=should_force)
    except Exception as exc:
        _raise_ai_http_error(
            exc,
            fallback_detail="深度解读生成失败，请稍后重试",
            context=f"Blog generation ({paper_id})",
        )
    return BlogGenerateResponse(blog_md=blog_md, insight=insight)


@router.post("/papers/{paper_id}/suggested-questions")
async def generate_paper_suggested_questions(
    paper_id: str,
    request: Request,
    force: bool = Query(default=False),
    body: ForceGenerateRequest | None = Body(default=None),
) -> dict[str, list[str]]:
    companion = _get_companion(request)
    should_force = force or (body.force if body is not None else False)
    try:
        questions = await companion.ensure_suggested_questions(paper_id, force=should_force)
    except Exception as exc:
        _raise_ai_http_error(
            exc,
            fallback_detail="开场问题生成失败，请稍后重试",
            context=f"Starter questions ({paper_id})",
        )
    return {"questions": questions}


@router.post("/papers/{paper_id}/refresh-card-meta", response_model=PaperDetail)
async def refresh_paper_card_meta(
    paper_id: str,
    request: Request,
    force: bool = Query(default=False),
    body: ForceGenerateRequest | None = Body(default=None),
) -> PaperDetail:
    should_force = force or (body.force if body is not None else False)
    try:
        paper = await _get_companion(request).ensure_paper_card_metadata(paper_id, force=should_force)
    except Exception as exc:
        _raise_ai_http_error(
            exc, fallback_detail="论文卡片信息刷新失败，请稍后重试", context=f"Paper card ({paper_id})"
        )
    await request.app.state.event_bus.emit(
        paper_id, "paper_meta_ready", paper.model_dump(mode="json", include=CARD_META_FIELDS)
    )
    return paper


@router.post("/ai/compare", response_model=CompareResult)
async def compare_papers(payload: CompareRequest, request: Request) -> CompareResult:
    companion = _get_companion(request)
    try:
        return await companion.compare_papers(payload)
    except Exception as exc:
        _raise_ai_http_error(
            exc,
            fallback_detail="跨论文对比暂时不可用，请稍后重试",
            context="Cross-paper compare",
        )


# ---------------------------------------------------------------------------
# AI-Native Reading Endpoints
# ---------------------------------------------------------------------------


@router.post("/ai/inline-explain", response_model=InlineExplainResponse)
async def inline_explain(
    payload: InlineExplainRequest, request: Request
) -> InlineExplainResponse:
    service = _get_ai_native(request)
    try:
        return await service.inline_explain(payload)
    except Exception as exc:
        _raise_ai_http_error(
            exc,
            fallback_detail="就地解读暂时不可用，请稍后重试",
            context="Inline explain",
        )


@router.post("/ai/suggest-questions", response_model=SuggestQuestionsResponse)
async def suggest_questions(
    payload: SuggestQuestionsRequest, request: Request
) -> SuggestQuestionsResponse:
    service = _get_ai_native(request)
    try:
        return await service.suggest_questions(payload)
    except Exception as exc:
        _raise_ai_http_error(
            exc,
            fallback_detail="推荐追问暂时不可用，请稍后重试",
            context="Suggest questions",
        )


@router.get("/papers/{paper_id}/focus", response_model=FocusMapResponse)
async def get_paper_focus(paper_id: str, request: Request) -> FocusMapResponse:
    service = _get_ai_native(request)
    try:
        return await service.get_focus_map(paper_id)
    except Exception as exc:
        _raise_ai_http_error(
            exc,
            fallback_detail="获取重点聚光灯失败，请稍后重试",
            context=f"Get smart focus ({paper_id})",
        )


@router.post("/papers/{paper_id}/focus", response_model=FocusMapResponse)
async def generate_paper_focus(
    paper_id: str,
    request: Request,
    force: bool = Query(default=False),
    body: ForceGenerateRequest | None = Body(default=None),
) -> FocusMapResponse:
    service = _get_ai_native(request)
    should_force = force or (body.force if body is not None else False)
    try:
        return await service.generate_focus_map(paper_id, force=should_force)
    except Exception as exc:
        _raise_ai_http_error(
            exc,
            fallback_detail="重点聚光灯提炼失败，请稍后重试",
            context=f"Smart focus generation ({paper_id})",
        )


@router.get("/papers/{paper_id}/diagram", response_model=DiagramResponse)
async def get_paper_diagram(paper_id: str, request: Request) -> DiagramResponse:
    service = _get_ai_native(request)
    try:
        return await service.get_diagram(paper_id)
    except Exception as exc:
        _raise_ai_http_error(
            exc,
            fallback_detail="获取可视化解读失败，请稍后重试",
            context=f"Get diagram ({paper_id})",
        )


@router.post("/papers/{paper_id}/diagram", response_model=DiagramResponse)
async def generate_paper_diagram(
    paper_id: str,
    request: Request,
    force: bool = Query(default=False),
    body: ForceGenerateRequest | None = Body(default=None),
) -> DiagramResponse:
    service = _get_ai_native(request)
    should_force = force or (body.force if body is not None else False)
    try:
        return await service.generate_diagram(paper_id, force=should_force)
    except Exception as exc:
        _raise_ai_http_error(
            exc,
            fallback_detail="可视化解读生成失败，请稍后重试",
            context=f"Diagram generation ({paper_id})",
        )


@router.post("/ai/ask-library", response_model=AskLibraryResponse)
async def ask_library(
    payload: AskLibraryRequest, request: Request
) -> AskLibraryResponse:
    service = _get_ai_native(request)
    try:
        return await service.ask_library(payload)
    except Exception as exc:
        _raise_ai_http_error(
            exc,
            fallback_detail="跨库问答暂时不可用，请稍后重试",
            context="Omni-Ask library query",
        )
