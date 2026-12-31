"""FastAPI application factory, lifespan wiring, security middleware, and SPA static hosting."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path, PurePosixPath
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import __version__
from .ai_native import AINativeService
from .community.github_auth import GitHubAuth
from .community.source import CommunityCatalog
from .companion import AICompanionService
from .config import FRONTEND_DIST_DIR, ensure_data_dirs, get_data_dir
from .db import Database
from .discover import DiscoverService
from .events import EventBus
from .routes import (
    ai_router,
    community_router,
    discover_router,
    library_router,
    papers_router,
)
from .scheduler import JobScheduler
from .security import PaperFlowSecurityMiddleware, get_or_create_client_token
from .storage_cleanup import cleanup_stale_storage

logger = logging.getLogger(__name__)

MAX_JSON_BODY_BYTES: int = 2 * 1024 * 1024
MAX_NOTES_BODY_BYTES: int = 10 * 1024 * 1024


class _PayloadTooLargeError(HTTPException):
    """Internal sentinel raised when an inbound request stream exceeds max_bytes."""


class RequestBodySizeLimitMiddleware:
    """Pure ASGI body size guard with a larger limit for notes backups.

    Exempts `/api/papers/upload` which enforces its own 100 MB PDF upload cap.
    """

    def __init__(self, app: ASGIApp, *, max_bytes: int = MAX_JSON_BODY_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        method = str(scope.get("method", "GET")).upper()
        path = str(scope.get("path", ""))
        if (
            method not in {"POST", "PUT", "PATCH", "DELETE"}
            or not path.startswith("/api/")
            or path == "/api/papers/upload"
            or path.startswith("/api/papers/upload/")
        ):
            await self.app(scope, receive, send)
            return

        max_bytes = MAX_NOTES_BODY_BYTES if method == "POST" and path == "/api/library/import-notes" else self.max_bytes
        size_error = {"detail": f"请求体过大，单次请求不能超过 {max_bytes / (1024 * 1024):g} MB"}
        # Fast-path reject via Content-Length header before reading any body bytes
        for raw_name, raw_val in scope.get("headers") or ():
            if raw_name.lower() == b"content-length":
                try:
                    if int(raw_val.decode("ascii").strip()) > max_bytes:
                        resp = JSONResponse(status_code=413, content=size_error)
                        await resp(scope, receive, send)
                        return
                except ValueError:
                    pass
                break

        received_bytes = 0
        response_started = False

        async def _limited_receive() -> Message:
            nonlocal received_bytes
            message = await receive()
            if message.get("type") == "http.request":
                body = message.get("body") or b""
                received_bytes += len(body)
                if received_bytes > max_bytes:
                    raise _PayloadTooLargeError(status_code=413, detail=size_error["detail"])
            return message

        async def _tracking_send(message: Message) -> None:
            nonlocal response_started
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, _limited_receive, _tracking_send)
        except _PayloadTooLargeError:
            if not response_started:
                resp = JSONResponse(status_code=413, content=size_error)
                await resp(scope, receive, send)

_FALLBACK_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>PaperFlow — 前端尚未构建</title>
  <style>
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #0f1115;
      color: #e6e8ec;
      display: flex;
      align-items: center;
      justify-content: center;
      min-height: 100vh;
      margin: 0;
    }
    .card {
      max-width: 540px;
      padding: 28px 32px;
      border-radius: 12px;
      background: #171a21;
      border: 1px solid #2a2f3a;
      line-height: 1.65;
    }
    h1 { margin: 0 0 12px; font-size: 20px; }
    code {
      background: #232834;
      padding: 2px 6px;
      border-radius: 4px;
      font-size: 13px;
    }
    a { color: #8ab4f8; }
  </style>
</head>
<body>
  <div class="card">
    <h1>PaperFlow 后端服务运行正常</h1>
    <p>前端构建产物 <code>frontend/dist</code> 尚未生成。请在项目根目录执行：</p>
    <p><code>cd frontend &amp;&amp; npm install &amp;&amp; VITE_APP_MODE=local npm run build</code></p>
    <p>构建完成后刷新此页面即可进入工作台。接口健康检查：<a href="/api/health">/api/health</a></p>
  </div>
</body>
</html>
"""


def _resolve_storage_paths(
    db_path: Path | str | None,
    data_dir: Path | str | None,
    token_path: Path | str | None,
) -> tuple[Path, Path, Path]:
    if data_dir is not None:
        resolved_data = Path(data_dir).expanduser().resolve()
    elif db_path is not None:
        resolved_data = Path(db_path).expanduser().resolve().parent
    else:
        resolved_data = get_data_dir()

    resolved_db = (
        Path(db_path).expanduser().resolve()
        if db_path is not None
        else (resolved_data / "paperflow.db").resolve()
    )
    resolved_token = (
        Path(token_path).expanduser().resolve()
        if token_path is not None
        else (resolved_data / ".client_token").resolve()
    )
    return resolved_data, resolved_db, resolved_token


def create_app(
    *,
    db_path: Path | str | None = None,
    data_dir: Path | str | None = None,
    client_token: str | None = None,
    token_path: Path | str | None = None,
    frontend_dist_dir: Path | str | None = None,
    llm_client: Any | None = None,
    translation_pipeline: Any | None = None,
    babel_runner: Any | None = None,
    event_bus: EventBus | None = None,
    start_scheduler: bool = True,
) -> FastAPI:
    """Create and wire a complete PaperFlow FastAPI application."""
    resolved_data_dir, resolved_db_path, resolved_token_path = _resolve_storage_paths(
        db_path, data_dir, token_path
    )
    ensure_data_dirs(resolved_data_dir)
    active_token = client_token or get_or_create_client_token(resolved_token_path)
    dist_dir = (
        Path(frontend_dist_dir).expanduser().resolve()
        if frontend_dist_dir is not None
        else FRONTEND_DIST_DIR.resolve()
    )

    db = Database(resolved_db_path, data_dir=resolved_data_dir)
    bus = event_bus or EventBus()

    if llm_client is None or translation_pipeline is None or babel_runner is None:
        from .translator import BabelDocRunner, LLMClient, TranslationPipeline

        client_inst = llm_client or LLMClient(db.get_settings)
        pipeline_inst = translation_pipeline or TranslationPipeline(
            db=db,
            llm=client_inst,
            emit_event=bus.publish,
            data_dir=resolved_data_dir,
        )
        babel_inst = babel_runner or BabelDocRunner()
    else:
        client_inst = llm_client
        pipeline_inst = translation_pipeline
        babel_inst = babel_runner

    companion = AICompanionService(
        db=db,
        llm=client_inst,
        data_dir=resolved_data_dir,
    )
    ai_native_service = AINativeService(
        db=db,
        llm=client_inst,
        data_dir=resolved_data_dir,
    )
    scheduler = JobScheduler(
        db=db,
        event_bus=bus,
        pipeline=pipeline_inst,
        babel_runner=babel_inst,
        data_dir=resolved_data_dir,
        ai_native_service=ai_native_service,
        companion=companion,
        llm_client=client_inst,
    )
    discover_service = DiscoverService(
        db=db,
        llm_client=client_inst,
        scheduler=scheduler,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        ensure_data_dirs(resolved_data_dir)
        await db.init_db()
        app.state.db_ready = True
        recovered = await db.recover_interrupted_jobs()
        if recovered:
            logger.info("Recovered %d interrupted job(s) from prior run", recovered)
        try:
            known_paper_ids = await db.list_paper_ids()
            cleaned = await asyncio.to_thread(
                cleanup_stale_storage,
                resolved_data_dir,
                known_paper_ids,
            )
            if any(cleaned.values()):
                logger.info("Startup storage cleanup summary: %s", cleaned)
        except Exception as exc:
            logger.warning("Startup storage cleanup skipped: %s", exc)
        if start_scheduler:
            await scheduler.start()
        try:
            yield
        finally:
            await bus.close()
            await discover_service.aclose()
            await scheduler.stop()
            if hasattr(client_inst, "aclose"):
                await client_inst.aclose()
            app.state.db_ready = False
            await db.close()

    app = FastAPI(
        title="PaperFlow",
        version=__version__,
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )

    app.state.db = db
    app.state.db_ready = False
    app.state.data_dir = resolved_data_dir
    app.state.client_token = active_token
    app.state.event_bus = bus
    app.state.llm_client = client_inst
    app.state.translation_pipeline = pipeline_inst
    app.state.babel_runner = babel_inst
    app.state.scheduler = scheduler
    app.state.companion = companion
    app.state.ai_native_service = ai_native_service
    app.state.discover_service = discover_service
    app.state.community_catalog = CommunityCatalog()
    app.state.community_github = GitHubAuth(resolved_data_dir)

    # Enforce 2 MB inbound body cap on API calls (exempting PDF uploads) and loopback security
    app.add_middleware(RequestBodySizeLimitMiddleware, max_bytes=MAX_JSON_BODY_BYTES)
    app.add_middleware(PaperFlowSecurityMiddleware, client_token=active_token)

    # Register all /api/* routes before SPA fallback
    app.include_router(library_router)
    app.include_router(papers_router)
    app.include_router(ai_router)
    app.include_router(discover_router)
    app.include_router(community_router)

    def _serve_frontend_path(full_path: str) -> Response:
        cleaned = full_path.lstrip("/")
        if cleaned == "api" or cleaned.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")

        if not dist_dir.is_dir():
            return HTMLResponse(_FALLBACK_HTML, status_code=200)

        if cleaned and "\x00" not in cleaned and "\\" not in cleaned:
            parts = PurePosixPath(cleaned).parts
            if parts and not any(p in {"..", "."} for p in parts):
                candidate = (dist_dir / cleaned).resolve()
                if candidate.is_relative_to(dist_dir) and candidate.is_file():
                    return FileResponse(candidate)

        index_file = (dist_dir / "index.html").resolve()
        if index_file.is_relative_to(dist_dir) and index_file.is_file():
            return FileResponse(index_file)

        return HTMLResponse(_FALLBACK_HTML, status_code=200)

    @app.get("/", include_in_schema=False)
    async def spa_root() -> Response:
        return _serve_frontend_path("")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def spa_fallback(full_path: str) -> Response:
        return _serve_frontend_path(full_path)

    return app
