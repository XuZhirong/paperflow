"""Local community discovery, import, GitHub login, and submission endpoints."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import aclosing
from pathlib import Path
from typing import Annotated, Any, Literal

from anyio import CancelScope, create_task_group
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, StringConstraints, model_validator
from starlette.types import Receive, Scope, Send

from ..community.bundle import (
    BundleLimitError,
    CatalogItem,
    CommunityError,
    ImportConflictError,
    Slug,
    canonical_slug,
    numeric_version,
    paper_keys,
    resolve_input,
)
from ..community.export import existing_pdf, read_snapshot
from ..community.github_auth import (
    DevicePoll,
    DeviceStart,
    GitHubAuth,
    GitHubAuthError,
    GitHubStatus,
)
from ..community.importer import ImportResult, import_paper_bundle
from ..community.share import (
    GatewayAnonymousDisabled,
    GatewayApprovalRequired,
    GatewayAuthExpired,
    GatewayRateLimited,
    ProgressCallback,
    ShareResult,
    SubmissionIneligible,
    check_gateway,
    share_paper,
    submission_preflight,
)
from ..community.source import CatalogResponse, CommunityCatalog
from ..config import get_paper_dir
from ..db import Database
from ..schemas import PaperSummary

router = APIRouter(prefix="/api", tags=["community"])
logger = logging.getLogger(__name__)
CheckInput = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2048)]
VersionAction = Literal["new", "upgrade", "same", "downgrade"]
DualPdfStatus = Literal["ready", "generating", "missing", "unavailable"]


class CheckRequest(BaseModel):
    inputs: list[CheckInput] | None = Field(default=None, min_length=1, max_length=100)
    input: CheckInput | None = None

    @model_validator(mode="after")
    def choose_inputs(self) -> CheckRequest:
        if (self.inputs is None) == (self.input is None):
            raise ValueError("Supply either input or inputs")
        return self


class CheckItem(BaseModel):
    input: str
    canonical_key: str | None = None
    status: Literal["local_existing", "community_hit", "miss"] = "miss"
    paper_id: str | None = None
    slug: str | None = None
    revision: str | None = None
    arxiv_version: str | int | None = None
    contributor: str | None = None
    title: str | None = None
    title_zh: str | None = None
    ai_rating: float | None = None
    one_line_summary: str | None = None


class CheckResponse(BaseModel):
    items: list[CheckItem]


class ImportRequest(BaseModel):
    slug: Slug
    upgrade: bool = False


class PollRequest(BaseModel):
    device_code: str = Field(min_length=1, max_length=128)


class ShareRequest(BaseModel):
    allow_custom_gateway: bool = False
    anonymous: bool = False


class PrivateCounts(BaseModel):
    annotations: int = 0
    chats: int = 0


class SharePreview(BaseModel):
    eligible: bool
    reason: str | None = None
    canonical_key: str | None = None
    slug: str | None = None
    arxiv_version: str | None = None
    existing_community_version: str | int | None = None
    version_action: VersionAction = "new"
    estimated_size_bytes: int = 0
    stripped_private_counts: PrivateCounts = Field(default_factory=PrivateCounts)
    dual_pdf_status: DualPdfStatus = "unavailable"


def _db(request: Request) -> Database:
    return request.app.state.db


def _catalog(request: Request) -> CommunityCatalog:
    return request.app.state.community_catalog


def _github(request: Request) -> GitHubAuth:
    return request.app.state.community_github


def _login(item: CatalogItem) -> str | None:
    return item.contributor if isinstance(item.contributor, str) else item.contributor.github_login


def _find_hit(items: list[CatalogItem], keys: tuple[str, ...]) -> CatalogItem | None:
    aliases = {key.casefold() for key in keys}
    return next((item for item in items if any(key.casefold() in aliases for key in item.identity_keys())), None)


@router.get("/community/catalog")
async def get_catalog(request: Request, refresh: bool = False) -> CatalogResponse:
    settings = await _db(request).get_settings()
    return await _catalog(request).get(settings.community_source_url, refresh=refresh)


async def _catalog_version(request: Request, paper: PaperSummary, key: str) -> tuple[CatalogItem | None, VersionAction]:
    catalog = await get_catalog(request)
    if not (catalog.configured and catalog.reachable):
        return None, "new"
    hit = _find_hit(catalog.items, (key, *paper_keys(paper.arxiv_id, paper.doi)))
    if hit is None:
        return None, "new"
    ours = numeric_version(paper.arxiv_version)
    theirs = numeric_version(hit.arxiv_version)
    if ours is None or theirs is None or ours == theirs:
        return hit, "same"
    return hit, "upgrade" if ours > theirs else "downgrade"


@router.post("/community/check", response_model_exclude_none=True)
async def check_inputs(payload: CheckRequest, request: Request) -> CheckResponse:
    db = _db(request)
    catalog: CatalogResponse | None = None
    checked = []
    inputs = payload.inputs or ([payload.input] if payload.input is not None else [])
    for value in inputs:
        keys = resolve_input(value)
        result = CheckItem(input=value, canonical_key=keys[0] if keys else None)
        local = await db.find_existing_paper(
            canonical_key=result.canonical_key,
            arxiv_id=next((key[6:] for key in keys if key.startswith("arxiv:")), None),
            doi=next((key[4:] for key in keys if key.startswith("doi:")), None),
            urls=(value,),
        )
        if local:
            result.status = "local_existing"
            result.canonical_key = local.canonical_key
            result.paper_id = local.id
        elif keys:
            if catalog is None:
                catalog = await get_catalog(request)
            hit = _find_hit(catalog.items, keys)
            if hit:
                result = CheckItem(
                    input=value, status="community_hit", canonical_key=hit.canonical_key, slug=hit.slug,
                    revision=hit.revision, arxiv_version=hit.arxiv_version, contributor=_login(hit),
                    title=hit.title, title_zh=hit.title_zh, ai_rating=hit.ai_rating, one_line_summary=hit.one_line_summary,
                )
        checked.append(result)
    return CheckResponse(items=checked)


@router.post("/community/import")
async def import_edition(payload: ImportRequest, request: Request) -> ImportResult:
    db = _db(request)
    source = (await db.get_settings()).community_source_url
    catalog = await _catalog(request).get(source)
    if not catalog.configured:
        raise HTTPException(409, "Community source is not configured")
    if not catalog.reachable:
        raise HTTPException(502, catalog.error)
    item = next((item for item in catalog.items if item.slug == payload.slug), None)
    if item is None:
        raise HTTPException(404, "Community edition not found")
    try:
        return await import_paper_bundle(db, source, item, upgrade=payload.upgrade)
    except BundleLimitError as exc:
        raise HTTPException(413, str(exc)) from None
    except ImportConflictError as exc:
        raise HTTPException(409, str(exc)) from None
    except (CommunityError, OSError) as exc:
        detail = str(exc) if isinstance(exc, CommunityError) else "Could not write the community edition"
        raise HTTPException(502, detail) from None


@router.get("/community/github/status")
async def github_status(request: Request) -> GitHubStatus:
    return _github(request).status()


@router.post("/community/github/device-start")
async def github_device_start(request: Request) -> DeviceStart:
    github = _github(request)
    if not github.client_id():
        raise HTTPException(409, "GitHub OAuth client ID is not configured")
    try:
        return await github.start()
    except GitHubAuthError as exc:
        raise HTTPException(502, str(exc)) from None


@router.post("/community/github/device-poll")
async def github_device_poll(payload: PollRequest, request: Request) -> DevicePoll:
    try:
        return await _github(request).poll(payload.device_code)
    except (GitHubAuthError, OSError) as exc:
        detail = str(exc) if isinstance(exc, GitHubAuthError) else "Could not save GitHub authorization"
        raise HTTPException(502, detail) from None


@router.delete("/community/github/disconnect")
async def github_disconnect(request: Request) -> GitHubStatus:
    github = _github(request)
    await github.disconnect()
    return github.status()


def _rough_size(paper_dir: Path) -> int:
    size = 0
    assets = paper_dir / "assets"
    candidates = [paper_dir / "origin.pdf", paper_dir / "dual.pdf", *assets.glob("*")]
    for path in candidates:
        try:
            if path.is_file() and not path.is_symlink() and path.suffix.lower() in {".pdf", ".ico", ".png", ".jpg", ".jpeg", ".webp", ".svg"}:
                size += path.stat().st_size
        except FileNotFoundError:
            continue
    return size


def _probe_pdfs(paper_dir: Path, dual_path: str | None, origin_path: str | None) -> tuple[bool, bool]:
    return (
        existing_pdf(dual_path, paper_dir, "dual.pdf") is not None,
        existing_pdf(origin_path, paper_dir, "origin.pdf") is not None,
    )


async def _dual_pdf_status(request: Request, db: Database, paper_id: str) -> DualPdfStatus:
    # Check active generation before reading the latest DB row so a completion
    # racing with `_catalog_version()` can never be misclassified as `"missing"`.
    scheduler = getattr(request.app.state, "scheduler", None)
    in_progress = bool(scheduler is not None and scheduler.is_dual_pdf_in_progress(paper_id))
    if not in_progress:
        active = await db.get_active_job_for_paper(paper_id)
        in_progress = active is not None and active.job_type == "fallback_babeldoc"
    fresh = await db.get_paper(paper_id)
    if fresh is None:
        return "unavailable"
    paper_dir = get_paper_dir(paper_id, db.asset_data_dir)
    has_dual, has_origin = await asyncio.to_thread(
        _probe_pdfs, paper_dir, fresh.dual_pdf_path, fresh.origin_pdf_path,
    )
    if has_dual:
        return "ready"
    if in_progress:
        return "generating"
    return "missing" if has_origin else "unavailable"


@router.post("/papers/{paper_id}/community-preview")
async def community_preview(paper_id: str, request: Request) -> SharePreview:
    db = _db(request)
    paper = await db.get_paper(paper_id)
    if paper is None:
        raise HTTPException(404, "Paper not found")
    key, reason = await submission_preflight(db, paper)
    if reason is not None:
        return SharePreview(eligible=False, reason=reason)
    assert key is not None
    hit, action = await _catalog_version(request, paper, key)
    async with read_snapshot(db.db_path) as conn:
        [counts] = await conn.execute_fetchall(
            """
            SELECT (SELECT count(*) FROM annotations WHERE paper_id = ?) AS annotations,
                   (SELECT count(*) FROM chat_threads WHERE paper_id = ?) AS chats,
                   (SELECT coalesce(sum(length(en_html) + coalesce(length(draft_zh_html), 0) +
                     coalesce(length(polished_zh_html), 0)), 0) FROM paper_blocks WHERE paper_id = ?) AS html_size
            """, (paper_id, paper_id, paper_id),
        )
    size = await asyncio.to_thread(_rough_size, get_paper_dir(paper_id, db.asset_data_dir))
    dual_status = await _dual_pdf_status(request, db, paper_id)
    return SharePreview(
        eligible=True, canonical_key=key, slug=canonical_slug(key), arxiv_version=paper.arxiv_version,
        existing_community_version=hit.arxiv_version if hit else None,
        version_action=action, estimated_size_bytes=size + counts["html_size"],
        stripped_private_counts=PrivateCounts(annotations=counts["annotations"], chats=counts["chats"]),
        dual_pdf_status=dual_status,
    )


def _rejected_submission(reason: str) -> JSONResponse:
    return JSONResponse(status_code=409, content={"eligible": False, "reason": reason, "detail": reason})


class _ShareStreamingResponse(StreamingResponse):
    def __init__(self, events: AsyncGenerator[str, None]) -> None:
        super().__init__(
            events, media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
        self._events = events

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Watch for disconnects even when the export is silent between writes.
        async with aclosing(self._events), create_task_group() as group:
            async def cancel_on_disconnect() -> None:
                await self.listen_for_disconnect(receive)
                group.cancel_scope.cancel()

            group.start_soon(cancel_on_disconnect)
            try:
                await self.stream_response(send)
            except OSError:
                # ASGI servers may also signal a closed connection during send().
                pass
            finally:
                group.cancel_scope.cancel()


async def _share_events(
    submit: Callable[[ProgressCallback], Awaitable[ShareResult]],
) -> AsyncGenerator[str, None]:
    events = asyncio.Queue[dict[str, Any] | None]()

    def on_progress(event: dict[str, Any]) -> None:
        events.put_nowait({"type": "progress", **event})

    async def run() -> ShareResult:
        try:
            return await submit(on_progress)
        finally:
            events.put_nowait(None)

    task = asyncio.create_task(run())
    try:
        while (event := await events.get()) is not None:
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        try:
            result = await task
        except SubmissionIneligible as exc:
            event = {"type": "error", "status": 409, "detail": str(exc)}
        except HTTPException as exc:
            event = {"type": "error", "status": exc.status_code, "detail": exc.detail}
        except Exception:
            logger.exception("Unexpected community share failure")
            event = {"type": "error", "status": 500, "detail": "提交失败，请重试"}
        else:
            event = {"type": "done", "result": result.model_dump()}
        yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
    finally:
        task.cancel()
        with CancelScope(shield=True):
            await asyncio.gather(task, return_exceptions=True)


@router.post("/papers/{paper_id}/community-share", response_model=ShareResult)
async def community_share(
    paper_id: str, request: Request, payload: ShareRequest | None = None,
) -> ShareResult | JSONResponse | StreamingResponse:
    db = _db(request)
    paper = await db.get_paper(paper_id)
    if paper is None:
        raise HTTPException(404, "Paper not found")
    key, reason = await submission_preflight(db, paper)
    if reason is not None:
        return _rejected_submission(reason)
    assert key is not None
    hit, action = await _catalog_version(request, paper, key)
    if action == "same":
        return _rejected_submission("社区书库已收录该版本，无需重复提交")
    if action == "downgrade":
        assert hit is not None
        return _rejected_submission(
            f"社区书库已有更新版本 v{numeric_version(hit.arxiv_version)}，无需提交旧版本"
        )

    settings = await db.get_settings()
    allow_custom = bool(payload and payload.allow_custom_gateway)
    try:
        check_gateway(settings.community_gateway_url, allow_custom)
    except GatewayApprovalRequired as exc:
        return JSONResponse(status_code=403, content={"detail": str(exc), "code": "custom_gateway_approval_required"})
    except CommunityError as exc:
        raise HTTPException(409, str(exc)) from None

    async def submit(on_progress: ProgressCallback | None = None) -> ShareResult:
        try:
            if payload and payload.anonymous:
                return await share_paper(
                    db, paper_id, settings.community_gateway_url, credential=None,
                    allow_custom_gateway=allow_custom, on_progress=on_progress,
                )
            github = _github(request)
            if github.credential() is None:
                raise HTTPException(401, "未连接 GitHub")
            credential = await github.valid_credential()
            if credential is None:
                raise HTTPException(401, "GitHub 授权已过期，请重新连接 GitHub")
            retried = False
            while True:
                try:
                    return await share_paper(
                        db, paper_id, settings.community_gateway_url, credential,
                        allow_custom_gateway=allow_custom, on_progress=on_progress,
                    )
                except GatewayAuthExpired:
                    token = credential.token.get_secret_value()
                    if not retried:
                        refreshed = await github.refresh(force=True, expected_token=token)
                        if refreshed is not None:
                            credential = refreshed
                            retried = True
                            continue
                    await github.invalidate(expected_token=token)
                    raise HTTPException(401, "GitHub 授权已过期或已失效，请重新连接 GitHub") from None
        except GatewayAnonymousDisabled as exc:
            raise HTTPException(403, str(exc)) from None
        except GatewayRateLimited as exc:
            raise HTTPException(429, str(exc)) from None
        except SubmissionIneligible:
            raise
        except BundleLimitError as exc:
            raise HTTPException(413, str(exc)) from None
        except (CommunityError, OSError, ValueError) as exc:
            detail = str(exc) if isinstance(exc, CommunityError) else "Could not prepare the community submission"
            raise HTTPException(502, detail) from None

    if "text/event-stream" in request.headers.get("accept", "").lower():
        return _ShareStreamingResponse(_share_events(submit))
    try:
        return await submit()
    except SubmissionIneligible as exc:
        return _rejected_submission(str(exc))
