"""Background two-level paper job scheduler with cancellation, checkpoint resume, and BabelDOC orchestration."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import tempfile
from collections.abc import Awaitable, Callable, Coroutine
from pathlib import Path
from typing import Any, TypeVar

import pymupdf
from pydantic import TypeAdapter, ValidationError

from .config import DATA_DIR, PRESCAN_MAX_CHARS, get_paper_dir
from .credentials import redact_secret_text
from .db import (
    ActiveJobExistsError,
    Database,
    PaperStructureChangedError,
    utc_now_iso,
)
from .events import EventBus
from .sources.layout_enricher import optimize_layout_with_llm
from .paper_domains import replace_paper_domain_tags
from .schemas import (
    JobState,
    JobType,
    PaperBlock,
    PaperDetail,
    PaperPipelineState,
    QualityIssue,
    QualityReport,
    RenderMode,
    SSEEventType,
)
from .sources.resolver import (
    NonPaperPDFError,
    ResolvedInput,
    discard_staged_pdf_url,
    is_academic_doi_record,
    is_high_confidence_paper_match,
    is_known_proceedings_paper_url,
    parse_arxiv_id,
    parse_arxiv_url,
    parse_doi,
    parse_openreview_id,
    query_crossref_doi,
    resolved_to_dict,
)
from .storage_cleanup import (
    cleanup_completed_tex_source,
    collect_referenced_assets,
    prune_unreferenced_paper_assets,
)
from .translator.llm_client import (
    LLMAuthError,
    LLMClient,
    LLMConfigError,
    LLMPriority,
    gather_cancellable,
    llm_priority,
)
from .translator.pipeline import refresh_pdf_visual_blocks
from .translator.provenance import (
    capture_translation_models,
    capture_usage_stats,
    current_usage_stats,
    track_stage,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")
_VLM_PARSE_ISSUE = "pdf_vlm_parsed"
_HTML_PROGRESS = (0.12, 0.22, 0.76, 0.99)
_VLM_PROGRESS = (0.32, 0.40, 0.78, 0.99)
_RETRANSLATE_PROGRESS = (0.0, 0.12, 0.76, 0.99)
_HEAL_TERMINAL_ERRORS = (LLMAuthError, LLMConfigError, NonPaperPDFError)
_HEAL_TERMINAL_ERROR_PREFIXES = tuple(f"{cls.__name__}:" for cls in _HEAL_TERMINAL_ERRORS)
_RESOLVED_INPUT_ADAPTER = TypeAdapter(ResolvedInput)


def _pdf_page_count(path: Path) -> int:
    with pymupdf.open(path) as document:
        return document.page_count


class _BabelDocQualityError(RuntimeError):
    """The generated PDF did not meet the automatic delivery threshold."""


def _babeldoc_has_substantial_failures(stats: dict[str, int]) -> bool:
    failed = stats.get("fallback_count", 0) + stats.get("truncated_count", 0)
    total = stats.get("total_segments") or stats.get("translated_count", 0) + failed
    return failed >= 3 or (total > 0 and failed / total >= 0.05)


def _is_pdf_only_repair(job: JobState) -> bool:
    return job.job_type == "fallback_babeldoc" and bool(job.payload.get("repair_pdf_only"))


def _decode_resolved(payload: object) -> ResolvedInput | None:
    if not isinstance(payload, dict):
        return None
    try:
        resolved = _RESOLVED_INPUT_ADAPTER.validate_python(payload)
        if not resolved.input_raw.strip() or not resolved.canonical_key.strip():
            return None
        if resolved.origin_pdf_path is not None and not resolved.origin_pdf_path.is_file():
            resolved.origin_pdf_path = None
        if resolved.input_kind == "pdf_upload" and resolved.origin_pdf_path is None and not resolved.preferred_pdf_url:
            return None
        return resolved
    except (ValidationError, OSError, ValueError):
        return None


def _is_vlm_parsed(paper: PaperDetail) -> bool:
    return bool(paper.quality_report and any(
        issue.code == _VLM_PARSE_ISSUE for issue in paper.quality_report.issues
    ))


def _merge_unique_modes(existing: list[RenderMode], *extras: RenderMode) -> list[RenderMode]:
    out: list[RenderMode] = []
    for mode in [*existing, *extras]:
        if mode and mode not in out:
            out.append(mode)
    return out


class JobScheduler:
    """Coordinates paper-level concurrency, lifecycle checkpoints, cancellation, and SSE updates."""

    def __init__(
        self,
        *,
        db: Database,
        event_bus: EventBus,
        pipeline: Any,
        babel_runner: Any,
        data_dir: Path | None = None,
        poll_interval: float = 1.0,
        ai_native_service: Any | None = None,
        companion: Any | None = None,
        llm_client: LLMClient | None = None,
        artifact_settle_timeout: float = 120.0,
        layout_wait_timeout: float = 5.0,
        artifact_retry_delays: tuple[float, ...] = (3.0, 8.0),
        heal_retry_delays: tuple[float, ...] = (20.0, 60.0, 180.0),
        dual_pdf_retry_delay: float = 5.0,
    ) -> None:
        self.db = db
        self.event_bus = event_bus
        self.pipeline = pipeline
        self.babel_runner = babel_runner
        self.ai_native_service = ai_native_service
        self.companion = companion
        self.llm_client = llm_client if llm_client is not None else getattr(pipeline, "llm", None)
        self.data_dir = (data_dir or DATA_DIR).resolve()
        self.poll_interval = poll_interval
        self.artifact_settle_timeout = artifact_settle_timeout
        self.layout_wait_timeout = layout_wait_timeout
        self.artifact_retry_delays = artifact_retry_delays[:2]
        self.heal_retry_delays = heal_retry_delays[:3]
        self.dual_pdf_retry_delay = dual_pdf_retry_delay

        self._active_tasks: dict[str, asyncio.Task[None]] = {}
        self._cancel_events: dict[str, asyncio.Event] = {}
        self._active_job_ids: dict[str, str] = {}
        self._lazy_pdf_tasks: dict[str, asyncio.Task[Any]] = {}
        self._layout_tasks: dict[str, asyncio.Task[Any]] = {}
        self._prewarm_tasks: dict[str, asyncio.Task[Any]] = {}
        self._auto_dual_pdf_tasks: dict[str, asyncio.Task[Any]] = {}
        self._startup_dual_pdf_queue: set[str] = set()
        self._heal_tasks: dict[str, asyncio.Task[Any]] = {}
        self._dispatch_lock = asyncio.Lock()
        self._usage_write_lock = asyncio.Lock()
        self._auto_pdf_slot = asyncio.Semaphore(1)
        self._wakeup_event = asyncio.Event()
        self._stop_event = asyncio.Event()
        self._dispatcher_task: asyncio.Task[None] | None = None
        self._startup_sweep_task: asyncio.Task[None] | None = None

    @property
    def active_job_count(self) -> int:
        return len(self._active_tasks)

    @property
    def is_running(self) -> bool:
        return self._dispatcher_task is not None and not self._dispatcher_task.done()

    def _background_task_maps(self) -> tuple[dict[str, asyncio.Task[Any]], ...]:
        return (
            self._lazy_pdf_tasks,
            self._layout_tasks,
            self._prewarm_tasks,
            self._auto_dual_pdf_tasks,
            self._heal_tasks,
        )

    def notify(self) -> None:
        """Wake the dispatcher immediately when new work is queued or concurrency changes."""
        self._wakeup_event.set()

    async def start(self) -> None:
        """Start the background dispatcher loop (MUST be called after `db.recover_interrupted_jobs`)."""
        if self.is_running:
            return
        self._stop_event.clear()
        self._wakeup_event.set()
        self._dispatcher_task = asyncio.create_task(
            self._dispatch_loop(), name="paperflow-job-dispatcher"
        )
        if self.llm_client is not None:
            self._startup_sweep_task = asyncio.create_task(
                self._startup_sweep(), name="paperflow-startup-sweep"
            )

    async def stop(self, timeout: float | None = None) -> None:
        """Gracefully cancel and await all running paper jobs and background tasks on shutdown."""
        if timeout is None:
            kill_grace = getattr(self.babel_runner, "kill_grace_sec", None)
            if isinstance(kill_grace, (float, int)) and not isinstance(kill_grace, bool):
                timeout = max(5.0, float(kill_grace) + 3.0)
            else:
                timeout = 8.0
        self._stop_event.set()
        self._wakeup_event.set()

        for cancel_evt in list(self._cancel_events.values()):
            cancel_evt.set()

        service_tasks = [t for t in (self._dispatcher_task, self._startup_sweep_task) if t is not None]
        for task in service_tasks:
            task.cancel()
        await asyncio.gather(*service_tasks, return_exceptions=True)
        self._dispatcher_task = self._startup_sweep_task = None

        active = list(self._active_tasks.values())
        if active:
            _, pending = await asyncio.wait(active, timeout=timeout)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

        bg = [task for task_map in self._background_task_maps() for task in task_map.values()]
        for task in bg:
            if not task.cancelling():
                task.cancel()
        if bg:
            await asyncio.gather(*bg, return_exceptions=True)

        self._active_tasks.clear()
        self._cancel_events.clear()
        self._active_job_ids.clear()
        self._startup_dual_pdf_queue.clear()
        for task_map in self._background_task_maps():
            task_map.clear()

    async def _is_supplemental_pdf_job(
        self, job: JobState, paper: PaperDetail | None = None
    ) -> bool:
        if job.job_type != "fallback_babeldoc":
            return False
        if paper is None:
            paper = await self.db.get_paper(job.paper_id)
        return (
            paper is not None
            and "html" in paper.available_modes
            and (
                bool(job.payload.get("auto"))
                or (paper.pipeline_state in {"completed", "partial"} and paper.translated_blocks > 0)
            )
        )

    async def enqueue_job(
        self,
        paper_id: str,
        *,
        job_type: JobType = "ingest_and_translate",
        payload: dict[str, Any] | None = None,
        stage_label: str = "排队等待处理",
    ) -> JobState:
        """Create a queued job in SQLite and wake the dispatcher."""
        job = await self.db.create_job(
            paper_id,
            job_type=job_type,
            payload=payload,
            stage_label=stage_label,
        )
        if not _is_pdf_only_repair(job) and not await self._is_supplemental_pdf_job(job):
            await self._cancel_heal(paper_id)
            await self.db.update_paper(
                paper_id,
                pipeline_state="queued",
                stage_label=stage_label,
                error_message=None,
            )
            await self.event_bus.emit(
                paper_id,
                "stage_changed",
                {"pipeline_state": "queued", "stage_label": stage_label},
                job_id=job.id,
            )
        self.notify()
        return job

    async def cancel_paper_job(
        self, paper_id: str, *, timeout: float = 3.0, expected_job_id: str | None = None
    ) -> bool:
        """Cancel a queued or actively running job for `paper_id` and await settlement."""
        async with self._dispatch_lock:
            task = self._active_tasks.get(paper_id)
            cancel_evt = self._cancel_events.get(paper_id)
            tracked_job_id = self._active_job_ids.get(paper_id)
            if task is None and cancel_evt is None:
                active = await self.db.get_active_job_for_paper(paper_id)
                if active is None or (expected_job_id is not None and active.id != expected_job_id):
                    if expected_job_id is None:
                        return await self._cancel_reading_artifacts(paper_id, timeout=timeout)
                    return False
                await self._cancel_reading_artifacts(paper_id, timeout=timeout)
                await self._cancel_untracked_job(active)
                return True
            if expected_job_id is not None and tracked_job_id != expected_job_id:
                return False
            if cancel_evt is not None:
                cancel_evt.set()
            await self._cancel_reading_artifacts(paper_id, timeout=timeout)

        if task is not None and not task.done():
            # Preemption must not interrupt BabelDOC's cooperative process-group shutdown.
            grace = timeout if expected_job_id is not None else min(0.5, max(0.05, timeout / 4.0))
            _, pending = await asyncio.wait({task}, timeout=grace)
            if pending:
                if expected_job_id is not None:
                    return False
                task.cancel()
                await asyncio.wait({task}, timeout=max(0.1, timeout - grace))

        # Never settle a replacement job that was queued while the cancelled worker exited.
        still_active = await self.db.get_active_job_for_paper(paper_id)
        if still_active is not None and still_active.id == tracked_job_id:
            await self._cancel_untracked_job(still_active)
        return True

    async def _cancel_reading_artifacts(self, paper_id: str, *, timeout: float | None = None) -> bool:
        tasks = [
            task for task_map in (
                self._layout_tasks, self._prewarm_tasks, self._heal_tasks, self._auto_dual_pdf_tasks,
            )
            if (task := task_map.get(paper_id)) is not None and not task.done()
        ]
        for task in tasks:
            if not task.cancelling():
                task.cancel()
        if tasks:
            await asyncio.wait(tasks, timeout=timeout)
        return bool(tasks)

    async def _cancel_heal(self, paper_id: str) -> None:
        task = self._heal_tasks.get(paper_id)
        if task is not None and not task.done() and task is not asyncio.current_task():
            if not task.cancelling():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _cancel_untracked_job(self, active_job: JobState) -> None:
        paper_id = active_job.paper_id
        now = utc_now_iso()
        await self.db.update_job(
            active_job.id,
            status="cancelled",
            stage="cancelled",
            stage_label="任务已取消",
            finished_at=now,
        )
        if not _is_pdf_only_repair(active_job) and not await self._is_supplemental_pdf_job(active_job):
            await self.db.update_paper(
                paper_id,
                pipeline_state="interrupted",
                stage_label="任务已取消",
            )
            await self.event_bus.emit(
                paper_id,
                "stage_changed",
                {"pipeline_state": "interrupted", "stage_label": "任务已取消"},
                job_id=active_job.id,
            )
        await self.event_bus.emit(
            paper_id,
            "job_progress",
            {
                "job_type": active_job.job_type,
                "status": "cancelled",
                "stage": "cancelled",
                "stage_label": "任务已取消",
                "progress": active_job.progress,
                "completed_steps": active_job.completed_steps,
                "total_steps": active_job.total_steps,
                "failed_steps": active_job.failed_steps,
            },
            job_id=active_job.id,
        )

    def is_dual_pdf_in_progress(self, paper_id: str) -> bool:
        pending = self._auto_dual_pdf_tasks.get(paper_id)
        return (pending is not None and not pending.done()) or paper_id in self._startup_dual_pdf_queue

    async def cancel_pending_auto_dual_pdf(self, paper_id: str) -> None:
        self._startup_dual_pdf_queue.discard(paper_id)
        pending = self._auto_dual_pdf_tasks.get(paper_id)
        if pending is not None and not pending.done():
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
        # A healer may also be about to enqueue a replacement supplemental job.
        await self._cancel_heal(paper_id)

    async def preempt_auto_dual_pdf(self, paper_id: str) -> JobState | None:
        """Let explicit translation requests take priority over optional PDF work."""
        await self.cancel_pending_auto_dual_pdf(paper_id)
        active = await self.db.get_active_job_for_paper(paper_id)
        if active is not None and active.job_type == "fallback_babeldoc" and active.payload.get("auto"):
            kill_grace = getattr(self.babel_runner, "kill_grace_sec", 0.0)
            timeout = 3.0 + kill_grace if isinstance(kill_grace, (float, int)) else 3.0
            await self.cancel_paper_job(paper_id, expected_job_id=active.id, timeout=timeout)
            return await self.db.get_active_job_for_paper(paper_id)
        return active

    async def cancel_all_paper_tasks(self, paper_id: str, *, timeout: float = 8.0) -> bool:
        """Cancel a paper's job and all tracked background work before deletion."""
        cancel_evt = self._cancel_events.get(paper_id)
        if cancel_evt is not None:
            cancel_evt.set()
        # Settle auto-enqueue before checking queued jobs, and drain late tasks after the worker exits.
        before = await self._cancel_background_paper_tasks(paper_id, timeout)
        cancelled = await self.cancel_paper_job(paper_id, timeout=timeout)
        after = await self._cancel_background_paper_tasks(paper_id, timeout)
        return cancelled or before or after or cancel_evt is not None

    async def _cancel_background_paper_tasks(self, paper_id: str, timeout: float) -> bool:
        background = [
            task
            for task_map in self._background_task_maps()
            if (task := task_map.get(paper_id)) is not None and not task.done()
        ]
        for task in background:
            if not task.cancelling():
                task.cancel()
        if background:
            await asyncio.wait(background, timeout=timeout)
        return bool(background)

    # -----------------------------------------------------------------------
    # Dispatcher Loop
    # -----------------------------------------------------------------------

    async def _dispatch_loop(self) -> None:
        while not self._stop_event.is_set():
            self._wakeup_event.clear()
            try:
                settings = await self.db.get_settings()
                max_concurrency = max(1, int(settings.paper_concurrency))

                while len(self._active_tasks) < max_concurrency and not self._stop_event.is_set():
                    async with self._dispatch_lock:
                        job = await self.db.claim_next_queued_job(exclude_paper_ids=tuple(self._active_tasks))
                        if job is None:
                            break
                        cancel_evt = asyncio.Event()
                        self._cancel_events[job.paper_id] = cancel_evt
                        self._active_job_ids[job.paper_id] = job.id
                        task = asyncio.create_task(
                            self._execute_job(job, cancel_evt),
                            name=f"paper-job-{job.paper_id}",
                        )
                        self._active_tasks[job.paper_id] = task
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Scheduler dispatch iteration failed: %s", exc)

            if self._stop_event.is_set():
                break
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._wakeup_event.wait(), timeout=self.poll_interval)

    # -----------------------------------------------------------------------
    # Stage & Cancellation Helpers
    # -----------------------------------------------------------------------

    async def _await_cancellable(
        self, coro: Coroutine[Any, Any, T], cancel_event: asyncio.Event
    ) -> T:
        """Await a coroutine while racing against `cancel_event` for responsive cancellation."""
        if cancel_event.is_set():
            coro.close()
            raise asyncio.CancelledError("Job cancelled before stage started")

        work_task = asyncio.create_task(coro)
        cancel_task = asyncio.create_task(cancel_event.wait())
        try:
            done, pending = await asyncio.wait(
                {work_task, cancel_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for p in pending:
                p.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

            if cancel_task in done and work_task not in done:
                raise asyncio.CancelledError("Job cancelled by user")
            return work_task.result()
        except asyncio.CancelledError:
            work_task.cancel()
            cancel_task.cancel()
            await asyncio.gather(work_task, cancel_task, return_exceptions=True)
            raise

    async def _set_stage(
        self,
        paper_id: str,
        job_id: str,
        *,
        pipeline_state: PaperPipelineState,
        stage: str,
        stage_label: str,
        progress: float,
        completed_steps: int | None = None,
        total_steps: int | None = None,
        failed_steps: int | None = None,
        preserve_paper_state: bool = False,
    ) -> None:
        job_fields: dict[str, Any] = {
            "stage": stage,
            "stage_label": stage_label,
            "progress": max(0.0, min(1.0, progress)),
        }
        if completed_steps is not None:
            job_fields["completed_steps"] = completed_steps
        if total_steps is not None:
            job_fields["total_steps"] = total_steps
        if failed_steps is not None:
            job_fields["failed_steps"] = failed_steps

        job = await self.db.update_job(job_id, **job_fields)
        if not preserve_paper_state:
            await self.db.update_paper(
                paper_id,
                pipeline_state=pipeline_state,
                stage_label=stage_label,
            )
            await self.event_bus.emit(
                paper_id,
                "stage_changed",
                {"pipeline_state": pipeline_state, "stage_label": stage_label},
                job_id=job_id,
            )
        await self.event_bus.emit(
            paper_id,
            "job_progress",
            {
                **({"job_type": job.job_type} if job else {}),
                "status": job.status if job else "running",
                "stage": stage,
                "stage_label": stage_label,
                "progress": job.progress if job else progress,
                "completed_steps": job.completed_steps if job else (completed_steps or 0),
                "total_steps": job.total_steps if job else (total_steps or 0),
                "failed_steps": job.failed_steps if job else (failed_steps or 0),
            },
            job_id=job_id,
        )
    def _start_background_task(
        self,
        task_map: dict[str, asyncio.Task[Any]],
        paper_id: str,
        work: Coroutine[Any, Any, T],
        *,
        name: str,
    ) -> asyncio.Task[T] | None:
        if self._stop_event.is_set():
            work.close()
            return None
        async def tracked() -> T:
            result = await work
            if not self._stop_event.is_set():
                await self._persist_usage_summary(paper_id)
            return result

        task = asyncio.create_task(tracked(), name=f"{name}-{paper_id}")
        task_map[paper_id] = task

        def _cleanup(done_task: asyncio.Task[Any]) -> None:
            if inspect.getcoroutinestate(work) == inspect.CORO_CREATED:
                work.close()
            if task_map.get(paper_id) is done_task:
                task_map.pop(paper_id, None)

        task.add_done_callback(_cleanup)
        return task

    def _schedule_lazy_origin_pdf(self, paper_id: str, resolved: Any = None) -> None:
        """Schedule low-priority background download of `origin.pdf` without blocking HTML reading."""
        existing = self._lazy_pdf_tasks.get(paper_id)
        if existing is not None and not existing.done():
            return

        async def _download() -> None:
            source = resolved
            try:
                from . import sources as sources_mod
                from .sources.resolver import discard_staged_pdf_url

                if source is None:
                    paper = await self.db.get_paper(paper_id)
                    if paper is None or paper.input_kind == "pdf_upload":
                        return
                    source = await sources_mod.resolve_input(paper.input_raw, data_dir=self.data_dir)
                fetched = await sources_mod.ensure_origin_pdf(paper_id, source, data_dir=self.data_dir)
                if not fetched or not (pdf_path := Path(fetched)).is_file():
                    return
                paper = await self.db.update_paper(
                    paper_id, origin_pdf_path=str(pdf_path), add_available_modes=("pdf_origin",),
                )
                if paper is None or "html" not in paper.available_modes:
                    return
                changed = await self.db.reconcile_paper_pdf_toc(paper_id, pdf_path)
                if not await self.db.get_active_job_for_paper(paper_id):
                    blocks = await self.db.list_blocks(paper_id)
                    try:
                        if sources_mod.has_unupgraded_visual_blocks(blocks, paper_id=paper_id, data_dir=self.data_dir):
                            _, _, aligned = await refresh_pdf_visual_blocks(
                                self.db, paper, blocks, data_dir=self.data_dir, pdf_path=pdf_path, require_idle=True,
                            )
                            changed |= aligned
                    except PaperStructureChangedError:
                        pass  # A job or another block update won the race.
                    except Exception as exc:
                        logger.warning("Background visual upgrade skipped for %s: %s", paper_id, exc)
                if changed:
                    await self.event_bus.emit(paper_id, "resync", {"reason": "origin_pdf_reconciled"})
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Background origin.pdf fetch failed for %s: %s", paper_id, exc)
            finally:
                if resolved is None:
                    discard_staged_pdf_url(source, data_dir=self.data_dir)

        self._start_background_task(self._lazy_pdf_tasks, paper_id, _download(), name="lazy-pdf")

    def _schedule_background_layout_enrichment(self, paper_id: str) -> None:
        """Run optional PDF + LLM editorial layout optimization asynchronously without holding the job slot."""
        existing = self._layout_tasks.get(paper_id)
        if existing is not None and not existing.done():
            return

        async def _enrich() -> None:
            try:
                from . import sources as sources_mod
                from .sources.layout_enricher import CURRENT_LAYOUT_VERSION

                cached_layout = await asyncio.to_thread(
                    sources_mod.load_layout_hints, paper_id, data_dir=self.data_dir
                )
                if (
                    cached_layout is not None and cached_layout.llm_enriched
                    and cached_layout.layout_version >= CURRENT_LAYOUT_VERSION
                ):
                    return
                cur_paper = await self.db.get_paper(paper_id)
                if cur_paper is None:
                    return
                cur_blocks = await self.db.list_blocks(paper_id)
                if not cur_blocks:
                    return
                paper_dir = get_paper_dir(paper_id, data_dir=self.data_dir)
                origin_pdf = (
                    Path(cur_paper.origin_pdf_path)
                    if cur_paper.origin_pdf_path and Path(cur_paper.origin_pdf_path).is_file()
                    else (paper_dir / "origin.pdf" if (paper_dir / "origin.pdf").is_file() else None)
                )
                pdf_profile = await asyncio.to_thread(
                    sources_mod.analyze_pdf_layout_profile,
                    origin_pdf,
                    cur_blocks,
                    paper_id=paper_id,
                )
                llm_client = getattr(self.pipeline, "llm", None)
                hints = pdf_profile
                if llm_client is not None:
                    with track_stage("layout"):
                        hints = await optimize_layout_with_llm(
                            cur_paper,
                            cur_blocks,
                            pdf_profile,
                            llm=llm_client,
                            data_dir=self.data_dir,
                            db=self.db,
                        )
                if not hints.llm_enriched:
                    if cached_layout is not None and cached_layout.llm_enriched:
                        return  # Keep the usable v1 layout until enrichment succeeds.
                    if not await self.db.write_paper_cache(
                        paper_id, lambda: sources_mod.save_layout_hints(paper_id, hints, data_dir=self.data_dir),
                        data_dir=self.data_dir,
                    ):
                        return
                await self.event_bus.emit(
                    paper_id,
                    "layout_ready",
                    {
                        "llm_enriched": hints.llm_enriched,
                        "callouts_count": len(hints.callouts),
                    },
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("Background layout enrichment skipped for %s: %s", paper_id, exc)

        with llm_priority(2):
            self._start_background_task(self._layout_tasks, paper_id, _enrich(), name="bg-layout")

    def _schedule_background_ai_prewarm(self, paper_id: str, *, include_focus: bool = True) -> None:
        """Overlap reading artifacts with translation until the job reaches its delivery barrier."""
        if self.ai_native_service is None and self.companion is None:
            return
        existing = self._prewarm_tasks.get(paper_id)
        if existing is not None and not existing.done():
            return

        priority = LLMPriority(2)

        async def _prewarm() -> bool | None:
            try:
                ready = await self._prepare_reading_artifacts(
                    paper_id, include_focus=include_focus, priority=priority,
                    retry_delays=self.artifact_retry_delays,
                )
                if not ready and await self._healable_paper(paper_id) is not None:
                    self._schedule_heal(paper_id)
                return ready
            except (LLMAuthError, LLMConfigError) as exc:
                logger.warning("AI prewarm cannot run for %s: %s", paper_id, exc)
                return None
            except Exception:
                logger.exception("AI prewarm failed for %s", paper_id)
                return False

        self._start_background_task(self._prewarm_tasks, paper_id, _prewarm(), name="bg-ai")

    async def _prepare_reading_artifacts(
        self,
        paper_id: str,
        *,
        include_focus: bool,
        priority: LLMPriority,
        retry_delays: tuple[float, ...] = (),
        only_missing: bool = False,
    ) -> bool:
        """Return whether all applicable artifacts are available; preserve the insight's visual routing."""
        async def _publish(
            event: SSEEventType, work: Callable[[], Awaitable[dict[str, Any] | None]],
        ) -> bool:
            reason: Exception | str = "no usable output"
            for attempt in range(len(retry_delays) + 1):
                if attempt:
                    await asyncio.sleep(retry_delays[attempt - 1])
                try:
                    with llm_priority(priority):
                        data = await work()
                    if data:
                        await self.event_bus.emit(paper_id, event, data)
                        if event == "blog_ready":
                            paper = await self.db.get_paper(paper_id)
                            if paper is not None and paper.insight is not None:
                                await self.event_bus.emit(paper_id, "insight_ready", data)
                    if data is not None:
                        return True
                except (LLMAuthError, LLMConfigError):
                    raise
                except Exception as exc:
                    reason = exc
            log = logger.debug if only_missing else logger.warning
            log("AI artifact %s unavailable for %s: %s", event, paper_id, reason)
            return False

        async def _focus() -> dict[str, Any] | None:
            if not await self.db.count_translatable_blocks(paper_id):
                return {}
            if only_missing and hasattr(self.ai_native_service, "get_focus_map"):
                cached = await self.ai_native_service.get_focus_map(paper_id)
                if cached.items:
                    return {}
            result = await self.ai_native_service.generate_focus_map(paper_id, force=False)
            return {"items_count": len(result.items)} if result.items else None

        async def _diagram() -> dict[str, Any] | None:
            paper = await self.db.get_paper(paper_id)
            if paper is None or (paper.insight is not None and paper.insight.visual.mode != "mechanism_diagram"):
                return {}
            if only_missing and hasattr(self.ai_native_service, "get_diagram"):
                cached = await self.ai_native_service.get_diagram(paper_id)
                if cached.visual_html or cached.mermaid_code:
                    return {}
            result = await self.ai_native_service.generate_diagram(paper_id, force=False)
            return {"has_diagram": True} if (result.visual_html or result.mermaid_code) else None

        async def _blog() -> dict[str, Any] | None:
            if only_missing:
                paper = await self.db.get_paper(paper_id)
                if paper is None or (paper.blog_md or "").strip() or paper.insight is not None:
                    return {}
            blog_md = await self.companion.generate_blog(paper_id, force=False)
            return {"blog_len": len(blog_md)} if blog_md.strip() else None

        async def _starter_questions() -> dict[str, Any] | None:
            paper = await self.db.get_paper(paper_id)
            if paper is None or paper.suggested_questions:
                return {}
            questions = await self.companion.ensure_suggested_questions(paper_id, force=False)
            if not questions:
                return None
            updated = await self.db.get_paper(paper_id)
            return {
                "suggested_questions": questions,
                **({"brief": updated.brief.model_dump(mode="json")} if updated and updated.brief else {}),
            }

        layout_waited = False

        async def _card_meta() -> dict[str, Any]:
            from .sources.paper_identity import CARD_META_FIELDS

            nonlocal layout_waited
            if only_missing:
                current = await self.db.get_paper(paper_id)
                if current is None or (
                    current.ai_rating is not None and current.ai_rating_reason
                    and current.primary_org and current.org_domain
                    and current.icon_url and current.icon_kind == "org"
                ):
                    return {}
            layout = self._layout_tasks.get(paper_id)
            if layout is not None and not layout_waited:
                layout_waited = True
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(asyncio.shield(layout), timeout=self.layout_wait_timeout)
            paper = await self.companion.ensure_paper_card_metadata(paper_id)
            if paper.primary_org or paper.icon_url or paper.ai_rating is not None:
                return paper.model_dump(mode="json", include=CARD_META_FIELDS)
            # No verifiable metadata is a clean miss; the service owns its cooldown.
            return {}

        async def _blog_then_diagram() -> bool:
            blog_ready = self.companion is None or await _publish("blog_ready", _blog)
            if not blog_ready:
                return False
            return self.ai_native_service is None or await _publish("diagram_ready", _diagram)

        work = [_blog_then_diagram()]
        if self.ai_native_service is not None and include_focus:
            work.append(_publish("focus_ready", _focus))
        if hasattr(self.companion, "ensure_suggested_questions"):
            work.append(_publish("brief_ready", _starter_questions))
        if hasattr(self.companion, "ensure_paper_card_metadata"):
            work.append(_publish("paper_meta_ready", _card_meta))
        return all(await gather_cancellable(*work))

    async def _settle_reading_artifacts(
        self, paper_id: str, job_id: str, cancel_event: asyncio.Event,
        task: asyncio.Task[Any] | None, *, progress: float,
        preserve_paper_state: bool = False,
    ) -> bool | None:
        """Wait for a snapshot of prewarm progress while leaving the task tracked on timeout."""
        if task is None:
            return True

        async def wait() -> bool | None:
            return await asyncio.shield(task)

        try:
            async with asyncio.timeout(self.artifact_settle_timeout):
                return await self._await_cancellable(wait(), cancel_event)
        except TimeoutError:
            logger.debug("AI artifacts are still preparing for %s", paper_id)
            return False

    def _has_babeldoc_runtime(self) -> bool:
        runtime = getattr(self.babel_runner, "babeldoc_python", None)
        return isinstance(runtime, (str, Path)) and Path(runtime).is_file()

    def _local_origin_pdf(self, paper: PaperDetail) -> Path | None:
        if paper.origin_pdf_path and (saved := Path(paper.origin_pdf_path)).is_file():
            return saved
        local = get_paper_dir(paper.id, data_dir=self.data_dir) / "origin.pdf"
        return local if local.is_file() else None

    async def screen_pdf_import(self, source: ResolvedInput | PaperDetail, origin: Path) -> bool:
        """Screen unverified PDFs; return whether this file needs no further check in the same job."""
        if source.arxiv_id and parse_arxiv_id(source.arxiv_id):
            return True
        if isinstance(source, ResolvedInput):
            if source.academic_doi_verified:
                return True
            urls = (source.original_url, source.pdf_url)
            title, authors = source.title_hint or "", source.authors_hint
        else:
            urls = (source.original_url, source.source_url)
            title, authors = source.title, source.authors
        if any(
            url and (parse_arxiv_url(url) or parse_openreview_id(url) or is_known_proceedings_paper_url(url))
            for url in urls
        ):
            return True
        if self.llm_client is None or not (await self.db.get_settings()).base_url.strip():
            return False

        # A DOI found in a text layer can belong to a cited work. Verify the document identity.
        if title and source.doi and (doi := parse_doi(source.doi)):
            try:
                async with asyncio.timeout(3):
                    record = await query_crossref_doi(doi)
            except (OSError, TypeError, ValueError, AttributeError):
                record = None
            if record and is_academic_doi_record(record) and is_high_confidence_paper_match(
                title, authors, record["title"], record["authors"],
            ):
                return True

        from .sources.pdf_vlm_parser import screen_pdf_document

        with track_stage("pdf_screening"):
            await screen_pdf_document(origin, llm_client=self.llm_client)
        return True

    async def _screen_job_pdf(
        self, paper: PaperDetail, origin: Path, job_id: str, cancel_event: asyncio.Event,
        *, resolved: ResolvedInput | None = None,
    ) -> None:
        job = await self.db.get_job(job_id)
        payload = job.payload if job is not None else {}
        if payload.get("screened_pdf_path") == str(origin):
            return
        if resolved is None:
            resolved = _decode_resolved(payload.get("resolved"))
        screened = await self._await_cancellable(self.screen_pdf_import(resolved or paper, origin), cancel_event)
        if screened and job is not None:
            await self.db.update_job(job_id, payload={**payload, "screened_pdf_path": str(origin)})

    def _can_generate_dual_pdf(self, paper: PaperDetail, *, allow_download: bool = False) -> bool:
        return (
            self._has_babeldoc_runtime()
            and paper.pipeline_state in {"completed", "partial"}
            and "html" in paper.available_modes
            and paper.translated_blocks > 0
            and not (paper.dual_pdf_path and Path(paper.dual_pdf_path).is_file())
            and (self._local_origin_pdf(paper) is not None or (allow_download and paper.input_kind != "pdf_upload"))
        )

    async def _enqueue_auto_dual_pdf(
        self, paper_id: str, *, only_if_idle: bool = False, heal_attempt: int = 0,
        allow_download: bool = False, repair_pdf_only: bool = False,
    ) -> bool:
        async with self._dispatch_lock:
            paper = await self.db.get_paper(paper_id)
            if (
                self._stop_event.is_set() or paper is None
                or await self.db.get_active_job_for_paper(paper_id)
            ):
                return False
            if repair_pdf_only:
                if not (
                    self._has_babeldoc_runtime() and paper.active_mode == "pdf_babeldoc"
                    and paper.pipeline_state == "partial" and self._local_origin_pdf(paper) is not None
                ):
                    return False
            elif not self._can_generate_dual_pdf(paper, allow_download=allow_download):
                return False
            payload: dict[str, Any] = {"auto": True}
            if repair_pdf_only:
                payload["repair_pdf_only"] = True
            if heal_attempt:
                payload["heal_attempt"] = heal_attempt
            try:
                await self.db.create_job(
                    paper_id, job_type="fallback_babeldoc", payload=payload, stage_label="后台生成双语 PDF",
                    require_idle=only_if_idle,
                )
            except ActiveJobExistsError:
                return False
            self.notify()
            return True

    def _schedule_auto_dual_pdf(self, paper_id: str, job_id: str | None = None, *, allow_download: bool = True) -> None:
        """Generate a supplemental PDF after the primary HTML job has committed."""
        if not self._has_babeldoc_runtime() or not callable(getattr(self.babel_runner, "translate_pdf", None)):
            return
        existing = self._auto_dual_pdf_tasks.get(paper_id)
        if self._stop_event.is_set() or (existing is not None and not existing.done()):
            return

        async def generate() -> None:
            try:
                lazy_pdf = self._lazy_pdf_tasks.get(paper_id)
                if lazy_pdf is not None:
                    await asyncio.shield(lazy_pdf)
                paper = await self.db.get_paper(paper_id)
                if (
                    paper is None or await self.db.get_active_job_for_paper(paper_id)
                    or not self._can_generate_dual_pdf(paper, allow_download=allow_download)
                ):
                    return
                await self._run_import_dual_pdf(paper, job_id)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Background dual PDF generation failed for %s: %s", paper_id, exc)

        self._start_background_task(self._auto_dual_pdf_tasks, paper_id, generate(), name="auto-pdf")

    async def _record_translation_stage(
        self, paper_id: str, stage: str, work: Awaitable[Any], *, completed_key: str,
    ) -> None:
        with capture_translation_models() as models, track_stage(stage):
            result = await work
        if models and isinstance(result, dict) and result.get(completed_key):
            await self.db.record_translation_models(paper_id, stage, models)

    async def _translate_pdf_artifacts(
        self,
        paper: PaperDetail,
        origin: Path,
        cancel_event: asyncio.Event,
        on_progress: Callable[[float, str], Awaitable[None]] | None,
        *,
        background_auto: bool = False,
        parallel_with_html: bool = False,
    ) -> tuple[Path | None, Path | None, dict[str, int]]:
        settings = await self.db.get_settings()
        glossary_terms = await self.db.list_glossary_terms(
            enabled_only=True, categories=settings.enabled_glossary_categories,
        )
        paper_dir = get_paper_dir(paper.id, data_dir=self.data_dir)
        paper_dir.mkdir(parents=True, exist_ok=True)
        gated = parallel_with_html or background_auto
        # The download endpoint can serve fixed filenames even before the DB is updated.
        output = (
            tempfile.TemporaryDirectory(prefix=".babel-stage-", dir=paper_dir)
            if gated else contextlib.nullcontext(paper_dir)
        )
        stats: dict[str, int] = {}
        with output as output_dir:
            with capture_translation_models() as models, track_stage("dual_pdf"):
                mono, dual = await self.babel_runner.translate_pdf(
                    paper_id=paper.id, input_pdf=origin, output_dir=Path(output_dir),
                    settings=settings, glossary_terms=glossary_terms, brief=paper.brief,
                    on_progress=on_progress, cancel_event=cancel_event, stats_out=stats,
                    background_auto=background_auto, parallel_with_html=parallel_with_html,
                )
            if cancel_event.is_set():
                raise asyncio.CancelledError("Job cancelled during BabelDOC translation")
            if gated:
                if _babeldoc_has_substantial_failures(stats):
                    fallback = stats.get("fallback_count", 0)
                    truncated = stats.get("truncated_count", 0)
                    raise _BabelDocQualityError(
                        f"双语 PDF 未发布：空响应回退 {fallback} 处，截断 {truncated} 处"
                    )
                if not (dual and Path(dual).is_file()):
                    raise RuntimeError("BabelDOC did not produce dual PDF file")
                if mono and Path(mono).is_file():
                    mono = Path(mono).replace(paper_dir / "mono.pdf")
                else:
                    mono = None
                    stale_mono = paper_dir / "mono.pdf"
                    if stale_mono.exists() and not stale_mono.is_symlink() and stale_mono.is_file():
                        with contextlib.suppress(OSError):
                            stale_mono.unlink()
                dual = Path(dual).replace(paper_dir / "dual.pdf")
            else:
                mono = Path(mono) if (mono and Path(mono).is_file()) else None
        if models and dual:
            await self.db.record_translation_models(paper.id, "pdf_translate", models)
        return mono, dual, stats

    async def _run_import_dual_pdf(self, paper: PaperDetail, job_id: str | None) -> None:
        paper_id = paper.id
        cancel_event = asyncio.Event()
        origin = self._local_origin_pdf(paper)
        if origin is None:
            from . import sources as sources_mod

            job = await self.db.get_job(job_id) if job_id else None
            resolved = _decode_resolved(job.payload.get("resolved")) if job else None
            if resolved is None:
                resolved = await sources_mod.resolve_input(
                    paper.arxiv_id or paper.input_raw, data_dir=self.data_dir,
                )
            try:
                origin = await sources_mod.ensure_origin_pdf(paper_id, resolved, data_dir=self.data_dir)
            finally:
                discard_staged_pdf_url(resolved, data_dir=self.data_dir)
        if origin is None:
            return
        origin = Path(origin)
        if job_id is None:
            await self.screen_pdf_import(paper, origin)
        else:
            await self._screen_job_pdf(paper, origin, job_id, cancel_event)

        delays = (0.0, self.dual_pdf_retry_delay, *self.heal_retry_delays)
        for index, delay in enumerate(delays):
            if delay:
                await asyncio.sleep(delay)
            try:
                async with self._auto_pdf_slot:
                    if self._stop_event.is_set() or await self.db.get_active_job_for_paper(paper_id):
                        return
                    latest = await self.db.get_paper(paper_id)
                    if latest is None or not self._can_generate_dual_pdf(latest):
                        return
                    mono, dual, _ = await self._translate_pdf_artifacts(
                        latest, origin, cancel_event, None, background_auto=True,
                    )
                    saved = await self.db.update_paper(
                        paper_id,
                        origin_pdf_path=str(origin),
                        mono_pdf_path=str(mono) if mono is not None else None,
                        dual_pdf_path=str(dual),
                        add_available_modes=("pdf_origin", "pdf_babeldoc"),
                    )
            except _HEAL_TERMINAL_ERRORS:
                raise
            except Exception as exc:
                if index + 1 == len(delays):
                    raise
                logger.warning("Supplemental PDF attempt %d failed for %s: %s", index + 1, paper_id, exc)
            else:
                if saved is not None:
                    await self.event_bus.emit(paper_id, "dual_pdf_ready", {
                        "active_mode": saved.active_mode,
                        "available_modes": saved.available_modes,
                        "pipeline_state": saved.pipeline_state,
                    }, job_id=job_id)
                    await self.event_bus.emit(paper_id, "resync", {"reason": "dual_pdf_ready"})
                return

    async def _healable_paper(self, paper_id: str, *, allow_supplemental: bool = True) -> PaperDetail | None:
        paper = await self.db.get_paper(paper_id)
        if self._stop_event.is_set() or paper is None or paper.pipeline_state not in {"completed", "partial"}:
            return None
        active_job = await self.db.get_active_job_for_paper(paper_id)
        if active_job is not None and (
            not allow_supplemental or not await self._is_supplemental_pdf_job(active_job, paper)
        ):
            return None
        return paper

    async def _heal_reading(
        self, paper: PaperDetail, pending_polish: set[str], *, priority: LLMPriority,
        include_artifacts: bool = True,
    ) -> bool:
        paper_id = paper.id
        failed = await self.db.list_failed_block_ids(paper_id) if paper.active_mode == "html" else set()
        if failed:
            await self._record_translation_stage(
                paper_id, "translate", self.pipeline.run_translate_html(paper_id, failed_block_ids=failed),
                completed_key="translated",
            )
            remaining = await self.db.list_failed_block_ids(paper_id)
            pending_polish.update(failed - remaining)
            failed = remaining
        recovered_blocks = bool(pending_polish)
        polish_error: LLMAuthError | LLMConfigError | None = None
        if recovered_blocks:
            try:
                await self._record_translation_stage(
                    paper_id, "polish", self.pipeline.run_polish_html(paper_id, block_ids=pending_polish),
                    completed_key="polished",
                )
            except (LLMAuthError, LLMConfigError) as exc:
                # Deliver verified drafts and any valid polish already written, then stop all LLM work.
                polish_error = exc
            applied = await self.db.apply_polished_blocks(
                paper_id, block_ids=list(pending_polish), data_dir=self.data_dir,
            )
            pending_polish.clear()
            paper = await self.db.get_paper(paper_id)
            if paper is None:
                return True
            if applied:
                await self.db.update_paper(paper_id, polish_ready=True)
                await self.event_bus.emit(paper_id, "polish_ready", {
                    "polished_blocks": paper.polished_blocks,
                    "total_blocks": paper.total_blocks,
                    "auto_applied": True,
                })
        if (
            not failed and paper.active_mode == "html" and paper.pipeline_state == "partial"
            and (recovered_blocks or 0 < paper.total_blocks == paper.translated_blocks)
        ):
            stage = {"pipeline_state": "completed", "stage_label": "翻译完成"}
            healed_paper = await self.db.update_paper(paper_id, **stage, error_message=None, failed_blocks=0)
            if healed_paper is not None:
                paper = await self._cleanup_completed_tex_source(healed_paper)
            await self.event_bus.emit(paper_id, "stage_changed", stage)
            await self.event_bus.emit(paper_id, "paper_ready", {
                "active_mode": paper.active_mode,
                "available_modes": paper.available_modes,
                "pipeline_state": "completed",
                "failed_blocks": 0,
            })
        if polish_error is not None:
            raise polish_error
        artifacts_ready = not include_artifacts or await self._prepare_reading_artifacts(
            paper_id, include_focus=True, priority=priority, only_missing=True,
        )
        return not failed and artifacts_ready

    def _schedule_heal(
        self, paper_id: str, *, pdf_attempt: int | None = None, include_artifacts: bool = True,
        retry_prescan: bool = False,
    ) -> None:
        """Retry missing output without occupying a primary paper-job slot."""
        existing = self._heal_tasks.get(paper_id)
        if existing is not None and not existing.done():
            return
        delays = self.heal_retry_delays[pdf_attempt or 0:]
        if not delays:
            return

        async def _heal() -> None:
            pending_polish: set[str] = set()
            priority = LLMPriority(2)
            for delay in delays:
                await asyncio.sleep(delay)
                try:
                    paper = await self._healable_paper(paper_id)
                    if paper is None:
                        return
                    ready = pdf_attempt is not None or await self._heal_reading(
                        paper, pending_polish, priority=priority, include_artifacts=include_artifacts,
                    )
                    paper = await self._healable_paper(paper_id)
                    if paper is None:
                        return
                    # Failed supplemental jobs carry their retry count across worker boundaries.
                    repair_pdf_only = paper.active_mode == "pdf_babeldoc" and paper.pipeline_state == "partial"
                    if repair_pdf_only or self._can_generate_dual_pdf(paper, allow_download=True):
                        jobs = await self.db.list_jobs(paper_id=paper_id, limit=1)
                        last = jobs[0] if jobs else None
                        if last and (
                            (repair_pdf_only and last.status == "partial")
                            or (last.job_type == "fallback_babeldoc" and last.payload.get("auto") and last.status == "failed")
                        ):
                            if (last.error_message or "").startswith(_HEAL_TERMINAL_ERROR_PREFIXES):
                                return
                            attempt = last.payload.get("heal_attempt", 0) + 1
                            if attempt <= len(self.heal_retry_delays):
                                enqueued = await self._enqueue_auto_dual_pdf(
                                    paper_id, only_if_idle=True, heal_attempt=attempt,
                                    allow_download=True, repair_pdf_only=repair_pdf_only,
                                )
                                if enqueued and repair_pdf_only:
                                    # The PDF retry also reruns prescan if it is still missing.
                                    return
                                ready = ready and enqueued
                    if retry_prescan and paper.brief is None and (origin := self._local_origin_pdf(paper)):
                        from .sources.resolver import extract_pdf_text_excerpt

                        text = await asyncio.to_thread(extract_pdf_text_excerpt, origin, PRESCAN_MAX_CHARS)
                        if text.strip():
                            brief, overview = await self.pipeline.run_prescan(
                                paper_id, tex_text=text, preserve_paper_state=True,
                            )
                            paper = await self._sync_prescan_fields(paper, brief, overview)
                            ready = ready and paper.brief is not None
                    if ready:
                        return
                except _HEAL_TERMINAL_ERRORS as exc:
                    logger.debug("Auto-heal cannot run for %s: %s", paper_id, exc)
                    return
                except Exception:
                    logger.debug("Auto-heal round failed for %s", paper_id, exc_info=True)

        with llm_priority(2):
            self._start_background_task(self._heal_tasks, paper_id, _heal(), name="heal")

    async def _startup_sweep(self) -> None:
        async def _repair(paper_id: str) -> None:
            paper = await self._healable_paper(paper_id, allow_supplemental=False)
            # PDF-only and community-imported papers have no local HTML recovery to resume at startup.
            if paper is None or paper.source_origin == "community" or "html" not in paper.available_modes:
                return
            await self._heal_reading(paper, set(), priority=LLMPriority(2))
            self._schedule_auto_dual_pdf(paper_id, allow_download=False)

        async def _repair_dual_pdf(paper_id: str) -> None:
            paper = await self._healable_paper(paper_id, allow_supplemental=False)
            if (
                paper is None
                or paper.source_origin == "community"
                or not self._can_generate_dual_pdf(paper, allow_download=False)
            ):
                return
            await self._run_import_dual_pdf(paper, None)

        try:
            if self.llm_client is None or not (await self.db.get_settings()).base_url.strip():
                return
            scheduled_pdf: set[str] = set()
            for paper_id in await self.db.list_recent_idle_html_paper_ids(limit=10):
                if paper_id in self._heal_tasks or paper_id in self._prewarm_tasks:
                    continue
                with llm_priority(2):
                    task = self._start_background_task(self._heal_tasks, paper_id, _repair(paper_id), name="startup-heal")
                if task is None:
                    return
                try:
                    await asyncio.shield(task)
                    if paper_id in self._auto_dual_pdf_tasks:
                        scheduled_pdf.add(paper_id)
                except asyncio.CancelledError:
                    if (current := asyncio.current_task()) is not None and current.cancelling():
                        if not task.cancelling():
                            task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                        raise
                except (LLMAuthError, LLMConfigError) as exc:
                    logger.debug("Startup sweep stopped: %s", exc)
                    return
                except Exception:
                    logger.debug("Startup heal failed for %s", paper_id, exc_info=True)

            if self._has_babeldoc_runtime() and callable(getattr(self.babel_runner, "translate_pdf", None)):
                missing_ids = [
                    pid
                    for pid in await self.db.list_idle_html_paper_ids_missing_dual_pdf(limit=50)
                    if pid not in scheduled_pdf and pid not in self._auto_dual_pdf_tasks
                ]
                self._startup_dual_pdf_queue.update(missing_ids)
                try:
                    for paper_id in missing_ids:
                        if self._stop_event.is_set():
                            return
                        if paper_id not in self._startup_dual_pdf_queue:
                            continue
                        if paper_id in self._heal_tasks or paper_id in self._prewarm_tasks or paper_id in self._auto_dual_pdf_tasks:
                            self._startup_dual_pdf_queue.discard(paper_id)
                            continue
                        task = self._start_background_task(
                            self._auto_dual_pdf_tasks, paper_id, _repair_dual_pdf(paper_id), name="startup-auto-pdf",
                        )
                        if task is None:
                            return
                        try:
                            await asyncio.shield(task)
                        except asyncio.CancelledError:
                            if (current := asyncio.current_task()) is not None and current.cancelling():
                                if not task.cancelling():
                                    task.cancel()
                                await asyncio.gather(task, return_exceptions=True)
                                raise
                        except (LLMAuthError, LLMConfigError) as exc:
                            logger.debug("Startup dual PDF sweep stopped: %s", exc)
                            return
                        except Exception as exc:
                            logger.warning("Startup dual PDF recovery failed for %s: %s", paper_id, exc)
                        finally:
                            self._startup_dual_pdf_queue.discard(paper_id)
                finally:
                    self._startup_dual_pdf_queue.clear()
        except Exception:
            logger.exception("Startup sweep failed")

    # -----------------------------------------------------------------------
    # Job Execution Lifecycle
    # -----------------------------------------------------------------------

    async def _persist_usage_summary(self, paper_id: str, *, ready: bool = False, supplemental: bool = False) -> None:
        stats = current_usage_stats()
        if stats is None or (not ready and stats.ready_elapsed_ms is None):
            return
        if ready:
            stats.mark_ready()
        try:
            async with self._usage_write_lock:
                paper = await self.db.get_paper(paper_id)
                if paper is None:
                    return
                report = paper.quality_report
                previous = report.usage_summary if report else None
                if not ready and (not previous or previous.get("job_id") != stats.job_id):
                    return
                page_count = previous.get("page_count") if previous else None
                if page_count is None and (origin := self._local_origin_pdf(paper)):
                    with contextlib.suppress(OSError, ValueError, RuntimeError):
                        page_count = await asyncio.to_thread(_pdf_page_count, origin) or None
                summary = stats.summary(page_count, previous=previous if supplemental or not ready else None)
                if report is None:
                    report = QualityReport(
                        passed=paper.active_mode == "html",
                        decision="html_ok" if paper.active_mode == "html" else "fallback_babeldoc",
                        source_kind=paper.source_kind or ("html_direct" if paper.active_mode == "html" else "pdf_only"),
                    )
                if summary != previous:
                    await self.db.update_paper(paper_id, quality_report=report.model_copy(update={"usage_summary": summary}))
            if ready:
                logger.info(
                    "Paper %s ready: %.2fs, pages=%s, tokens=%d (cached=%d, usage=%d/%d calls)",
                    paper_id, (summary["total_elapsed_ms"] or 0) / 1000, page_count, summary["total_tokens"],
                    summary["cached_tokens"], summary["calls_with_usage"], summary["llm_calls"],
                )
        except Exception:
            logger.exception("Could not persist usage summary for %s", paper_id)

    async def _execute_job(self, job: JobState, cancel_event: asyncio.Event) -> None:
        with capture_usage_stats() as stats:
            stats.job_id = job.id
            await self._execute_job_impl(job, cancel_event)

    async def _execute_job_impl(self, job: JobState, cancel_event: asyncio.Event) -> None:
        paper_id = job.paper_id
        job_id = job.id
        supplemental_pdf = False
        repair_pdf_only = _is_pdf_only_repair(job)
        try:
            paper = await self.db.get_paper(paper_id)
            if paper is None:
                await self.db.update_job(
                    job_id,
                    status="failed",
                    stage="failed",
                    stage_label="论文记录不存在",
                    error_message="Paper record not found",
                    finished_at=utc_now_iso(),
                )
                return

            if job.job_type == "fallback_babeldoc":
                supplemental_pdf = await self._is_supplemental_pdf_job(job, paper)
                if not supplemental_pdf:
                    await self._cancel_heal(paper_id)
                await self._run_pdf_babeldoc_pipeline(
                    paper, job_id, cancel_event, supplemental_pdf=supplemental_pdf
                )
            else:
                await self._cancel_heal(paper_id)
                if job.job_type == "retranslate_html":
                    await self._run_retranslate_html(paper, job, cancel_event)
                elif job.job_type == "polish_only":
                    await self._run_polish_only(paper, job_id, cancel_event)
                else:
                    await self._run_ingest_or_resume(paper, job, cancel_event)

        except asyncio.CancelledError:
            now = utc_now_iso()
            logger.info("Job %s for paper %s cancelled", job_id, paper_id)
            try:
                await self._cancel_reading_artifacts(paper_id)
                settled_job = await self.db.update_job(
                    job_id,
                    status="cancelled",
                    stage="cancelled",
                    stage_label="任务已取消",
                    finished_at=now,
                )
                if not supplemental_pdf and not repair_pdf_only:
                    await self.db.update_paper(
                        paper_id,
                        pipeline_state="interrupted",
                        stage_label="任务已取消",
                    )
                    await self.event_bus.emit(
                        paper_id,
                        "stage_changed",
                        {"pipeline_state": "interrupted", "stage_label": "任务已取消"},
                        job_id=job_id,
                    )
                await self.event_bus.emit(
                    paper_id,
                    "job_progress",
                    {
                        **({"job_type": settled_job.job_type} if settled_job else {}),
                        "status": "cancelled",
                        "stage": "cancelled",
                        "stage_label": "任务已取消",
                        "progress": settled_job.progress if settled_job else 0.0,
                        "completed_steps": settled_job.completed_steps if settled_job else 0,
                        "total_steps": settled_job.total_steps if settled_job else 0,
                        "failed_steps": settled_job.failed_steps if settled_job else 0,
                    },
                    job_id=job_id,
                )
            except Exception:
                logger.exception("Failed to record cancellation state for job %s", job_id)
        except Exception as exc:
            api_key = ""
            with contextlib.suppress(Exception):
                api_key = (await self.db.get_settings()).api_key
            if isinstance(exc, LLMConfigError):
                raw_detail = str(exc).strip()
                formatted_err = (
                    f"LLMConfigError: 请先在「设置」中配置模型接口地址、模型名称或 API Key（{raw_detail}）"
                    if raw_detail
                    else "LLMConfigError: 请先在「设置」中配置模型接口地址、模型名称或 API Key"
                )
            else:
                formatted_err = f"{type(exc).__name__}: {exc}"
            err_msg = redact_secret_text(formatted_err, api_key)[:1000]
            logger.error("Job %s for paper %s failed: %s", job_id, paper_id, err_msg)
            now = utc_now_iso()
            try:
                if not supplemental_pdf:
                    await self._cancel_reading_artifacts(paper_id)
                settled_job = await self.db.update_job(
                    job_id,
                    status="failed",
                    stage="failed",
                    stage_label="处理失败",
                    error_message=err_msg,
                    finished_at=now,
                )
                if repair_pdf_only:
                    restored = await self.db.update_paper(
                        paper_id, pipeline_state="partial", stage_label="双语 PDF 待修复",
                    )
                    if restored is not None:
                        await self.event_bus.emit(
                            paper_id, "stage_changed",
                            {"pipeline_state": restored.pipeline_state, "stage_label": restored.stage_label},
                            job_id=job_id,
                        )
                elif not supplemental_pdf:
                    await self.db.update_paper(
                        paper_id,
                        pipeline_state="failed",
                        stage_label="处理失败",
                        error_message=err_msg,
                    )
                    await self.event_bus.emit(
                        paper_id,
                        "paper_failed",
                        {"error_message": err_msg},
                        job_id=job_id,
                    )
                await self.event_bus.emit(
                    paper_id,
                    "job_progress",
                    {
                        **({"job_type": settled_job.job_type} if settled_job else {}),
                        "status": "failed",
                        "stage": "failed",
                        "stage_label": "处理失败",
                        "progress": settled_job.progress if settled_job else 0.0,
                        "completed_steps": settled_job.completed_steps if settled_job else 0,
                        "total_steps": settled_job.total_steps if settled_job else 0,
                        "failed_steps": settled_job.failed_steps if settled_job else 0,
                    },
                    job_id=job_id,
                )
                if (
                    (supplemental_pdf or repair_pdf_only) and job.payload.get("auto") and not cancel_event.is_set()
                    and not isinstance(exc, _HEAL_TERMINAL_ERRORS)
                ):
                    self._schedule_heal(paper_id, pdf_attempt=job.payload.get("heal_attempt", 0))
            except Exception:
                logger.exception("Failed to record failure state for job %s", job_id)
        finally:
            if (
                self._active_tasks.get(paper_id) is asyncio.current_task()
                and self._active_job_ids.get(paper_id) == job_id
            ):
                self._active_tasks.pop(paper_id, None)
                if self._cancel_events.get(paper_id) is cancel_event:
                    self._cancel_events.pop(paper_id, None)
                self._active_job_ids.pop(paper_id, None)
            self._wakeup_event.set()

    # -----------------------------------------------------------------------
    # Individual Pipeline Orchestrators
    # -----------------------------------------------------------------------

    async def _save_tex_macros(self, paper_id: str, macros: dict[str, str]) -> None:
        if not macros:
            return
        try:
            path = get_paper_dir(paper_id, data_dir=self.data_dir) / "tex_macros.json"
            await self.db.write_paper_cache(
                paper_id, lambda: path.write_text(json.dumps(macros, ensure_ascii=False, indent=2), "utf-8"),
                data_dir=self.data_dir,
            )
        except Exception as exc:
            logger.warning("Failed to persist tex_macros.json for %s: %s", paper_id, exc)

    async def _prune_paper_assets(self, paper: PaperDetail | None, blocks: list[PaperBlock]) -> None:
        if paper is None or not blocks:
            return
        try:
            extra_texts: tuple[str | None, ...] = ()
            if hasattr(self.db, "get_paper_diagram"):
                try:
                    diagram = await self.db.get_paper_diagram(paper.id)
                    if diagram and diagram.visual_html:
                        extra_texts = (diagram.visual_html,)
                except Exception:
                    extra_texts = ()
            referenced = collect_referenced_assets(paper, blocks, extra_texts=extra_texts)
            await asyncio.to_thread(
                prune_unreferenced_paper_assets,
                get_paper_dir(paper.id, data_dir=self.data_dir),
                referenced,
            )
        except Exception as exc:
            logger.debug("Asset pruning skipped for %s: %s", paper.id, exc)

    async def _cleanup_completed_tex_source(self, paper: PaperDetail) -> PaperDetail:
        try:
            paper_dir = get_paper_dir(paper.id, data_dir=self.data_dir)
            _removed, _freed, clear_db = await asyncio.to_thread(
                cleanup_completed_tex_source,
                paper_dir,
                paper.tex_source_path,
            )
            if clear_db and paper.tex_source_path is not None:
                updated = await self.db.update_paper(paper.id, tex_source_path=None)
                if updated is not None:
                    return updated
        except Exception as exc:
            logger.debug("Completed TeX source cleanup skipped for %s: %s", paper.id, exc)
        return paper

    async def _acquire_sources(
        self, paper: PaperDetail, job_id: str, cancel_event: asyncio.Event
    ) -> tuple[PaperDetail, Any, Any]:
        """Run Stage 1 multi-source acquisition, persist metadata & blocks, and reindex FTS."""
        from . import sources as sources_mod

        await self._set_stage(
            paper.id,
            job_id,
            pipeline_state="resolving",
            stage="resolving",
            stage_label="正在解析并采集论文多源内容",
            progress=0.0,
        )

        existing_pdf = (
            Path(paper.origin_pdf_path)
            if paper.origin_pdf_path and Path(paper.origin_pdf_path).is_file()
            else None
        )
        job = await self.db.get_job(job_id)
        resolved = _decode_resolved(job.payload.get("resolved")) if job is not None else None
        if resolved is None and job and job.payload.get("resume") and paper.input_kind in ("pdf_upload", "pdf_url"):
            for previous in await self.db.list_jobs(paper_id=paper.id, limit=12):
                if previous.id != job_id and (resolved := _decode_resolved(previous.payload.get("resolved"))):
                    await self.db.update_job(job_id, payload={**job.payload, "resolved": resolved_to_dict(resolved)})
                    break
        freshly_resolved = resolved is None
        if freshly_resolved:
            resolved = await self._await_cancellable(
                sources_mod.resolve_input(
                    paper.input_raw,
                    upload_pdf_path=existing_pdf,
                    data_dir=self.data_dir,
                ),
                cancel_event,
            )
        try:
            acquired = await self._await_cancellable(
                sources_mod.acquire_paper_sources(
                    paper.id,
                    resolved,
                    data_dir=self.data_dir,
                ),
                cancel_event,
            )
        finally:
            if freshly_resolved:
                from .sources.resolver import discard_staged_pdf_url

                discard_staged_pdf_url(resolved, data_dir=self.data_dir)

        origin_pdf_path = acquired.origin_pdf_path or (str(existing_pdf) if existing_pdf else None)
        modes = _merge_unique_modes(
            [mode for mode in paper.available_modes if mode != "html" or acquired.quality_report.passed],
            *acquired.available_modes,
            *(("pdf_origin",) if origin_pdf_path else ()),
        )
        if not paper.dual_pdf_path:
            modes = [mode for mode in modes if mode != "pdf_babeldoc"]
        active_mode: RenderMode = (
            "html" if acquired.quality_report.passed else "pdf_babeldoc" if paper.dual_pdf_path else "pdf_origin"
        )

        # Save .tex macros to disk for instant formula breakdown access
        if acquired.tex_context:
            await self._save_tex_macros(paper.id, acquired.tex_context.macros)

        update_fields: dict[str, Any] = {
            "title": acquired.title or paper.title,
            "authors": acquired.authors or paper.authors,
            "abstract_en": acquired.abstract_en or paper.abstract_en,
            "year": acquired.year if acquired.year is not None else paper.year,
            "venue": resolved.venue_hint or paper.venue,
            "citation_count": (
                resolved.citation_count if resolved.citation_count is not None else paper.citation_count
            ),
            "arxiv_id": acquired.arxiv_id or paper.arxiv_id,
            "arxiv_version": acquired.arxiv_version or paper.arxiv_version,
            "doi": acquired.doi or paper.doi,
            "source_url": acquired.source_url or paper.source_url,
            "original_url": resolved.original_url or paper.original_url,
            "source_kind": acquired.source_kind,
            "bibtex": acquired.bibtex or paper.bibtex,
            "quality_report": acquired.quality_report,
            "toc": acquired.toc,
            "tex_source_path": acquired.tex_source_path or paper.tex_source_path,
            "origin_pdf_path": origin_pdf_path,
            "scoped_css_path": acquired.scoped_css_path,
            "available_modes": modes,
            "active_mode": active_mode,
        }
        if acquired.blocks:
            updated_paper = await self.db.replace_paper_blocks(
                paper.id, acquired.blocks, data_dir=self.data_dir, **update_fields,
            )
            await self._prune_paper_assets(updated_paper, acquired.blocks)
        else:
            updated_paper = await self.db.update_paper(paper.id, **update_fields)
            await self.db.reindex_paper_fts(paper.id)
        assert updated_paper is not None

        await self.event_bus.emit(
            paper.id,
            "stage_changed",
            {
                "pipeline_state": "resolving",
                "stage_label": "多源内容采集完成",
                "active_mode": active_mode,
            },
            job_id=job_id,
        )
        return updated_paper, resolved, acquired

    async def _postprocess_sources(
        self,
        paper: PaperDetail,
        blocks: list[PaperBlock],
        job_id: str,
        cancel_event: asyncio.Event,
        *,
        allow_pdf_parse: bool = True,
    ) -> tuple[PaperDetail, bool, bool]:
        """Return the paper, HTML readiness, and whether this job already audited visual pages."""
        from .sources.dom_extractor import reconcile_toc_with_pdf_outline
        from .sources.fetcher import build_bibtex
        from .sources.integrity import (
            INTEGRITY_ISSUE_CODES,
            TEX_PDF_SAME_VERSION,
            tex_matches_origin_pdf,
            verify_cross_source_integrity,
        )
        from .sources.pdf_visuals import (
            _visual_block_kind,
            align_blocks_with_pdf_visuals,
        )
        from .sources.pdf_vlm_parser import (
            parse_pdf_with_vlm,
            repair_html_bad_blocks_with_vlm,
        )

        if cancel_event.is_set():
            raise asyncio.CancelledError
        report = paper.quality_report
        html_ready = bool(blocks) and (report is None or report.passed)
        origin = Path(paper.origin_pdf_path) if paper.origin_pdf_path else None
        if origin is None or not origin.is_file():
            candidate = get_paper_dir(paper.id, data_dir=self.data_dir) / "origin.pdf"
            origin = candidate if candidate.is_file() else None
        tex_archive = Path(paper.tex_source_path) if paper.tex_source_path else None
        if tex_archive is not None and not tex_archive.is_file():
            tex_archive = None
        original_issues = report.issues if report else []
        same_version_tex = tex_archive if tex_matches_origin_pdf(original_issues) else None
        diverged = any(issue.code == "pdf_text_divergence" for issue in original_issues)
        if origin is not None:
            await self._screen_job_pdf(paper, origin, job_id, cancel_event)
        source_kind = "local_pdf" if paper.source_kind == "local_pdf" else "pdf_only"

        async def pdf_fallback(
            reason: str | None = None, *, integrity_issues: list[QualityIssue] | None = None,
        ) -> tuple[PaperDetail, bool, bool]:
            if cancel_event.is_set():
                raise asyncio.CancelledError
            failed = report or QualityReport(
                passed=False, decision="fallback_babeldoc", source_kind=paper.source_kind or source_kind,
            )
            issues = [issue for issue in failed.issues if issue.code != _VLM_PARSE_ISSUE]
            if integrity_issues:
                issues.extend(issue for issue in integrity_issues if issue not in issues)
            if reason:
                logger.info("PDF VLM parsing skipped for %s: %s", paper.id, reason)
                issues = [issue for issue in issues if issue.code != "pdf_vlm_failed"]
                issues.append(QualityIssue(code="pdf_vlm_failed", severity="warn", message=reason))
            failed = failed.model_copy(update={
                "passed": False, "decision": "fallback_babeldoc", "issues": issues, "has_tex_source": bool(tex_archive),
            })
            modes: list[RenderMode] = []
            if origin or "pdf_origin" in paper.available_modes:
                modes.append("pdf_origin")
            if paper.dual_pdf_path:
                modes.append("pdf_babeldoc")
            fields = {
                "quality_report": failed, "available_modes": modes,
                "active_mode": "pdf_babeldoc" if paper.dual_pdf_path else "pdf_origin",
                "origin_pdf_path": str(origin) if origin else paper.origin_pdf_path,
                "toc": [], "scoped_css_path": None,
            }
            if blocks:
                updated = await self.db.replace_paper_blocks(paper.id, [], data_dir=self.data_dir, **fields)
            else:
                updated = await self.db.update_paper(paper.id, **fields)
            return updated or paper, False, False

        if not paper.dual_pdf_path and ("pdf_babeldoc" in paper.available_modes or paper.active_mode == "pdf_babeldoc"):
            paper = await self.db.update_paper(
                paper.id, available_modes=[mode for mode in paper.available_modes if mode != "pdf_babeldoc"],
                active_mode="html" if html_ready else "pdf_origin",
            ) or paper
        llm = self.llm_client
        if llm is None or origin is None or (html_ready and _is_vlm_parsed(paper)):
            return (paper, True, False) if html_ready else await pdf_fallback()

        modes: list[RenderMode] = ["html", "pdf_origin"]
        if paper.dual_pdf_path:
            modes.append("pdf_babeldoc")
        if report and blocks and not diverged and not report.passed:
            with track_stage("visual_audit"):
                repaired, audited = await repair_html_bad_blocks_with_vlm(
                    paper.id, blocks, report, pdf_path=origin, llm_client=llm,
                    tex_source_path=tex_archive,
                    data_dir=self.data_dir, cancel_event=cancel_event, audit_pages=True,
                )
            if audited is not report:
                html_ready = audited.passed
                if html_ready:
                    updated = await self.db.replace_paper_blocks(
                        paper.id, repaired, expected_blocks=blocks, preserve_translation_state=True,
                        data_dir=self.data_dir, quality_report=audited, active_mode="html", available_modes=modes,
                        origin_pdf_path=str(origin), toc=await asyncio.to_thread(
                            reconcile_toc_with_pdf_outline, repaired, paper.toc, pdf_path=origin,
                        ),
                    )
                    if repaired:
                        await self._prune_paper_assets(updated or paper, repaired)
                    audited_visual_pages = all(
                        issue.code in INTEGRITY_ISSUE_CODES for issue in report.issues if issue.severity == "fail"
                    )
                    return updated or paper, True, audited_visual_pages
                report = report.model_copy(update={
                    "passed": False, "decision": "fallback_babeldoc",
                    "issues": [
                        *report.issues,
                        *(issue for issue in audited.issues if issue.severity == "fail" and issue not in report.issues),
                    ],
                })
        if html_ready:
            return paper, True, False
        if not allow_pdf_parse:
            return await pdf_fallback()

        await self._set_stage(
            paper.id, job_id, pipeline_state="resolving", stage="vlm_parse",
            stage_label="正在多模态解析 PDF", progress=0.06,
            completed_steps=0, total_steps=0, failed_steps=0,
        )

        async def progress(done: int, total: int) -> None:
            await self._set_stage(
                paper.id, job_id, pipeline_state="resolving", stage="vlm_parse",
                stage_label=f"正在多模态解析 PDF（第 {done}/{total} 页）",
                progress=0.06 + 0.26 * (done / total if total else 0.0),
                completed_steps=done, total_steps=total,
            )

        with track_stage("vlm_parse"):
            parsed = await parse_pdf_with_vlm(
                paper.id, origin, llm_client=llm, settings=await self.db.get_settings(),
                data_dir=self.data_dir, cancel_event=cancel_event, on_progress=progress, arxiv_id=paper.arxiv_id,
            )
        if cancel_event.is_set():
            parsed.discard_assets()
            raise asyncio.CancelledError
        if parsed.failure_reason or not parsed.blocks:
            return await pdf_fallback(parsed.failure_reason or "No document blocks were extracted")

        try:
            integrity_issues = await self._await_cancellable(
                asyncio.to_thread(
                    verify_cross_source_integrity, paper.id, parsed.blocks,
                    tex_source_path=same_version_tex, origin_pdf_path=origin, data_dir=self.data_dir,
                ),
                cancel_event,
            )
            if cancel_event.is_set():
                raise asyncio.CancelledError
        except BaseException:
            parsed.discard_assets()
            raise
        if failures := [issue.message for issue in integrity_issues if issue.severity == "fail"]:
            parsed.discard_assets()
            return await pdf_fallback("; ".join(failures), integrity_issues=integrity_issues)
        if tex_archive and not diverged:
            try:
                parsed.blocks, _ = await self._await_cancellable(asyncio.to_thread(
                    align_blocks_with_pdf_visuals, paper.id, parsed.blocks, pdf_path=origin,
                    tex_archive_path=tex_archive, data_dir=self.data_dir, prefer_tex=True,
                ), cancel_event)
                parsed.toc = await asyncio.to_thread(
                    reconcile_toc_with_pdf_outline, parsed.blocks, parsed.toc, pdf_path=origin,
                )
            except asyncio.CancelledError:
                parsed.discard_assets()
                raise
            except Exception as exc:
                logger.warning("PDF/TeX visual alignment skipped for %s: %s", paper.id, exc)

        authoritative = bool(
            paper.arxiv_id or paper.doi or paper.canonical_key.startswith("openreview:")
            or parse_openreview_id(paper.original_url or "")
        )
        known_title = paper.title not in {paper.input_raw, f"arXiv:{paper.arxiv_id}"}
        title = (paper.title if authoritative and known_title else parsed.title) or paper.title
        authors = (paper.authors if authoritative and paper.authors else parsed.authors) or paper.authors
        abstract = (paper.abstract_en if authoritative and paper.abstract_en else parsed.abstract_en) or paper.abstract_en
        bibtex = build_bibtex(
            title=title, authors=authors, year=paper.year, arxiv_id=paper.arxiv_id,
            doi=paper.doi, url=paper.original_url or paper.source_url, venue=paper.venue,
        )
        report = QualityReport(
            passed=True, decision="html_ok", source_kind=source_kind, source_url=paper.source_url,
            has_tex_source=bool(tex_archive),
            math_count=sum(b.en_html.count('class="pf-math"') for b in parsed.blocks),
            figure_count=sum(_visual_block_kind(b) == "figure" for b in parsed.blocks),
            table_count=sum(_visual_block_kind(b) == "table" for b in parsed.blocks),
            assets_saved=sum(b.dom_attrs.get("visual_source") == "vlm_crop" for b in parsed.blocks),
            issues=[QualityIssue(code=_VLM_PARSE_ISSUE, severity="ok", message="Structured from original PDF"),
                    *(i.model_copy(update={"severity": "warn"}) if i.code == "pdf_text_divergence" else i
                      for i in original_issues if i.code in {TEX_PDF_SAME_VERSION, "pdf_text_divergence"}), *integrity_issues],
        )
        updated = await self.db.replace_paper_blocks(
            paper.id, parsed.blocks, data_dir=self.data_dir, title=title, authors=authors, abstract_en=abstract,
            bibtex=bibtex or parsed.bibtex, toc=parsed.toc, quality_report=report, source_kind=source_kind,
            front_matter=parsed.front_matter or paper.front_matter,
            active_mode="html", available_modes=modes, origin_pdf_path=str(origin), scoped_css_path=None,
        )
        if parsed.blocks:
            await self._prune_paper_assets(updated or paper, parsed.blocks)
        return updated or paper, True, False

    async def _run_prescan_and_sync(
        self,
        paper: PaperDetail,
        job_id: str,
        cancel_event: asyncio.Event,
        *,
        tex_text: str | None = None,
        tex_macros: dict[str, str] | None = None,
        term_candidates: list[str] | None = None,
        progress: float = 0.12,
        preserve_paper_state: bool = False,
    ) -> PaperDetail:
        await self._set_stage(
            paper.id,
            job_id,
            pipeline_state="prescanning",
            stage="prescan",
            stage_label="正在全篇预扫描与提取术语表",
            progress=progress,
            preserve_paper_state=preserve_paper_state,
        )
        with track_stage("prescan"):
            brief, overview = await self._await_cancellable(
                self.pipeline.run_prescan(
                    paper.id,
                    tex_text=tex_text,
                    tex_macros=tex_macros,
                    term_candidates=term_candidates,
                    preserve_paper_state=preserve_paper_state,
                ),
                cancel_event,
            )
        return await self._sync_prescan_fields(paper, brief, overview)

    async def _sync_prescan_fields(self, paper: PaperDetail, brief: Any, overview: Any) -> PaperDetail:
        # `pipeline.run_prescan` is the authoritative emitter of `brief_ready` & `overview_ready`.
        # Sync any missing fields (e.g. user tags merge or lightweight test doubles) without re-emitting.
        refreshed = await self.db.get_paper(paper.id) or paper
        suggested_tags = [brief.domain, *brief.suggested_tags] if brief else []
        if overview:
            suggested_tags.extend(overview.tags)
        merged_tags = replace_paper_domain_tags(refreshed.tags, suggested_tags)
        one_line = (
            (overview.one_line_summary if overview else "")
            or (brief.one_line_summary_zh if brief else "")
            or refreshed.one_line_summary
        )
        patch_fields: dict[str, Any] = {}
        if refreshed.brief is None and brief is not None:
            patch_fields["brief"] = brief
        if refreshed.overview is None and overview is not None:
            patch_fields["overview"] = overview
        if one_line and one_line != refreshed.one_line_summary:
            patch_fields["one_line_summary"] = one_line
        if merged_tags != refreshed.tags:
            patch_fields["tags"] = merged_tags

        if patch_fields:
            updated = await self.db.update_paper(paper.id, **patch_fields)
            assert updated is not None
            return updated
        return refreshed

    async def _run_html_translation_stages(
        self,
        paper: PaperDetail,
        job_id: str,
        cancel_event: asyncio.Event,
        *,
        tex_context: Any | None = None,
        skip_existing_prescan: bool = True,
        retranslate: bool = False,
        retry_origin: bool = False,
        visual_pages_audited: bool = False,
    ) -> None:
        if cancel_event.is_set():
            raise asyncio.CancelledError("Job cancelled before HTML processing")
        vlm_parsed = _is_vlm_parsed(paper)
        if retranslate:
            prescan_start, translate_start, polish_start, progress_end = _RETRANSLATE_PROGRESS
        elif vlm_parsed:
            prescan_start, translate_start, polish_start, progress_end = _VLM_PROGRESS
        else:
            prescan_start, translate_start, polish_start, progress_end = _HTML_PROGRESS
        if not vlm_parsed and (prepare := getattr(self.pipeline, "prepare_html_source", None)):
            await prepare(paper, cancel_event=cancel_event, audit_visuals=not visual_pages_audited)
        # Source parsing is done; layout does not need the prescan brief.
        self._schedule_background_layout_enrichment(paper.id)
        # Stage 2: Prescan
        if not (skip_existing_prescan and paper.brief is not None and paper.overview is not None):
            diverged = paper.quality_report and any(i.code == "pdf_text_divergence" for i in paper.quality_report.issues)
            if diverged:
                tex_context = None
            elif tex_context is None and paper.tex_source_path:
                tex_path = Path(paper.tex_source_path)
                if tex_path.is_file():
                    from . import sources as sources_mod

                    try:
                        tex_context = await self._await_cancellable(
                            asyncio.to_thread(sources_mod.extract_tex_context, tex_path), cancel_event,
                        )
                    except Exception as exc:
                        logger.debug("TeX context reload skipped for %s: %s", paper.id, exc)
                    else:
                        await self._save_tex_macros(paper.id, tex_context.macros)
            tex_text = tex_context.prescan_excerpt if tex_context else None
            tex_macros = tex_context.macros if tex_context else None
            term_candidates = tex_context.term_candidates if tex_context else None
            paper = await self._run_prescan_and_sync(
                paper,
                job_id,
                cancel_event,
                tex_text=tex_text,
                tex_macros=tex_macros,
                term_candidates=term_candidates,
                progress=prescan_start,
            )
        elif retranslate:
            translate_start = prescan_start

        if cancel_event.is_set():
            raise asyncio.CancelledError("Job cancelled after prescan")

        blocks = await self.db.list_blocks(paper.id)
        started_prewarm = bool(blocks and paper.brief is not None)
        if started_prewarm:
            self._schedule_background_ai_prewarm(paper.id)
        prewarm = self._prewarm_tasks.get(paper.id)
        try:
            await self._translate_and_polish_html(
                paper.id, job_id, cancel_event, blocks,
                progress_range=(translate_start, polish_start, progress_end),
            )
            html_paper = await self.db.get_paper(paper.id)
            assert html_paper is not None
            failed_blocks = len(await self.db.list_failed_block_ids(paper.id))
            if html_paper.translated_blocks == 0 and failed_blocks:
                raise RuntimeError("所有可译段落均翻译失败，请检查模型配置或稍后重试")
            if cancel_event.is_set():
                raise asyncio.CancelledError("Job cancelled before HTML delivery")
        except (Exception, asyncio.CancelledError):
            await self._cancel_reading_artifacts(paper.id)
            raise

        if failed_blocks:
            final_state: PaperPipelineState = "partial"
            final_label = f"翻译完成（{failed_blocks} 个段落待自动修复）"
        else:
            final_state = "completed"
            final_label = "翻译完成"

        final_paper = await self.db.update_paper(
            paper.id,
            active_mode="html",
            add_available_modes=("html",),
            pipeline_state=final_state,
            stage_label=final_label,
            failed_blocks=failed_blocks,
            error_message=None,
        )
        assert final_paper is not None
        if final_state == "completed":
            final_paper = await self._cleanup_completed_tex_source(final_paper)
        finished_job = await self.db.update_job(
            job_id,
            status=final_state,
            stage=final_state,
            stage_label=final_label,
            progress=1.0,
            total_steps=final_paper.total_blocks,
            completed_steps=final_paper.translated_blocks,
            failed_steps=failed_blocks,
            finished_at=utc_now_iso(),
        )
        await self._persist_usage_summary(paper.id, ready=True)
        await self.event_bus.emit(
            paper.id,
            "paper_ready",
            {
                "active_mode": "html",
                "available_modes": final_paper.available_modes,
                "pipeline_state": final_state,
            },
            job_id=job_id,
        )
        await self.event_bus.emit(
            paper.id,
            "job_progress",
            {
                **({"job_type": finished_job.job_type} if finished_job else {}),
                "status": final_state,
                "stage": final_state,
                "stage_label": final_label,
                "progress": 1.0,
                "completed_steps": final_paper.translated_blocks,
                "total_steps": final_paper.total_blocks,
                "failed_steps": failed_blocks,
            },
            job_id=job_id,
        )
        if not cancel_event.is_set():
            if not started_prewarm:
                self._schedule_background_ai_prewarm(paper.id)
            artifacts_failed = bool(
                prewarm is not None and prewarm.done() and not prewarm.cancelled() and prewarm.result() is False
            )
            if not retranslate and final_paper.translated_blocks > 0 and (
                retry_origin or self._local_origin_pdf(final_paper) is not None or paper.id in self._lazy_pdf_tasks
            ):
                self._schedule_auto_dual_pdf(paper.id, job_id, allow_download=retry_origin)
            if failed_blocks or artifacts_failed:
                self._schedule_heal(paper.id, include_artifacts=artifacts_failed)

    async def _translate_and_polish_html(
        self, paper_id: str, job_id: str, cancel_event: asyncio.Event, blocks: list[PaperBlock],
        *, progress_range: tuple[float, float, float],
    ) -> None:
        translate_start, polish_start, progress_end = progress_range
        polish_tasks: list[asyncio.Task[None]] = []
        scheduled: set[str] = set()
        run_translate = getattr(self.pipeline, "run_translate_html", None)

        def start_polish(block_ids: set[str]) -> None:
            fresh_ids = block_ids - scheduled
            if not fresh_ids or cancel_event.is_set():
                return
            scheduled.update(fresh_ids)
            polish_tasks.append(asyncio.create_task(self._record_translation_stage(
                paper_id, "polish", self.pipeline.run_polish_html(
                    paper_id, job_id=job_id, cancel_event=cancel_event, block_ids=fresh_ids,
                ), completed_key="polished",
            )))

        try:
            pending_blocks = [block for block in blocks if block.translatable and block.status not in ("draft", "polished")]
            if pending_blocks:
                await self._set_stage(
                    paper_id, job_id, pipeline_state="translating", stage="translate",
                    stage_label="正在逐句并发翻译正文", progress=translate_start,
                    total_steps=sum(block.translatable for block in blocks),
                    completed_steps=sum(block.translatable and block.draft_zh is not None for block in blocks),
                )
                overlap = "on_draft_chunk" in inspect.signature(run_translate).parameters
                await self._record_translation_stage(
                    paper_id, "translate", run_translate(
                        paper_id, job_id=job_id, cancel_event=cancel_event,
                        progress_range=(translate_start, polish_start),
                        **({"on_draft_chunk": start_polish} if overlap else {}),
                    ), completed_key="translated",
                )
                if cancel_event.is_set():
                    raise asyncio.CancelledError("Job cancelled during HTML translation")

            remaining = {
                block.block_id for block in await self.db.list_blocks(paper_id)
                if block.translatable and block.draft_zh and not block.polished_zh and block.block_id not in scheduled
            }
            if polish_tasks or remaining:
                await self._set_stage(
                    paper_id, job_id, pipeline_state="polishing", stage="polish",
                    stage_label="正在全篇对照终审润色", progress=polish_start,
                )
                work = list(polish_tasks)
                if remaining:
                    work.append(asyncio.create_task(self._record_translation_stage(
                        paper_id, "polish", self.pipeline.run_polish_html(
                            paper_id, job_id=job_id, cancel_event=cancel_event,
                            progress_range=(polish_start, progress_end),
                            **({"block_ids": remaining} if scheduled else {}),
                        ), completed_key="polished",
                    )))
                await gather_cancellable(*work)
            if cancel_event.is_set():
                raise asyncio.CancelledError("Job cancelled during polish")
        finally:
            for task in polish_tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*polish_tasks, return_exceptions=True)

        await self._promote_polish(paper_id, job_id)

    async def _promote_polish(self, paper_id: str, job_id: str) -> None:
        paper = await self.db.get_paper(paper_id)
        if paper is None:
            return
        if paper.polished_blocks:
            applied = await self.db.apply_polished_blocks(paper_id, data_dir=self.data_dir)
            if not paper.polish_ready:
                await self.db.update_paper(paper_id, polish_ready=True)
            if (sync_meta := getattr(self.pipeline, "_sync_paper_toc_and_meta", None)) and await sync_meta(paper_id):
                await self.db.reindex_paper_fts(paper_id)
            if applied or not paper.polish_ready:
                await self.event_bus.emit(
                    paper_id, "polish_ready",
                    {"polished_blocks": paper.polished_blocks, "total_blocks": paper.total_blocks, "auto_applied": True},
                    job_id=job_id,
                )
        else:
            await self.db.reindex_paper_fts(paper_id)

    async def _run_pdf_babeldoc_pipeline(
        self,
        paper: PaperDetail,
        job_id: str,
        cancel_event: asyncio.Event,
        *,
        resolved: Any | None = None,
        supplemental_pdf: bool | None = None,
    ) -> None:
        from . import sources as sources_mod
        from .sources.resolver import extract_pdf_text_excerpt

        job = await self.db.get_job(job_id)
        if supplemental_pdf is None:
            supplemental_pdf = job is not None and await self._is_supplemental_pdf_job(job, paper)
        preserve_paper_state = supplemental_pdf or (job is not None and _is_pdf_only_repair(job))
        await self._set_stage(
            paper.id,
            job_id,
            pipeline_state="resolving",
            stage="ensure_pdf",
            stage_label="正在准备原始 PDF 文件",
            progress=0.10,
            preserve_paper_state=preserve_paper_state,
        )

        origin_pdf = self._local_origin_pdf(paper)
        if resolved is None and job is not None:
            resolved = _decode_resolved(job.payload.get("resolved"))
        if origin_pdf is None or (resolved and resolved.preferred_pdf_url and paper.source_kind is None):
            freshly_resolved = resolved is None
            if freshly_resolved:
                source = paper.arxiv_id if paper.input_kind == "pdf_upload" and paper.arxiv_id else paper.input_raw
                resolved = await self._await_cancellable(
                    sources_mod.resolve_input(source, data_dir=self.data_dir),
                    cancel_event,
                )
            try:
                origin_pdf = await self._await_cancellable(
                    sources_mod.ensure_origin_pdf(paper.id, resolved, data_dir=self.data_dir),
                    cancel_event,
                ) or origin_pdf
            finally:
                if freshly_resolved:
                    from .sources.resolver import discard_staged_pdf_url

                    discard_staged_pdf_url(resolved, data_dir=self.data_dir)

        if origin_pdf is None or not Path(origin_pdf).is_file():
            raise RuntimeError("无法获取原始 PDF 文件，无法生成双语 PDF")

        origin_pdf = Path(origin_pdf)
        await self._screen_job_pdf(paper, origin_pdf, job_id, cancel_event, resolved=resolved)
        modes = _merge_unique_modes(paper.available_modes, "pdf_origin")
        paper = (
            await self.db.update_paper(
                paper.id,
                origin_pdf_path=str(origin_pdf),
                available_modes=modes,
            )
            or paper
        )

        # Best-effort prescan on extracted PDF text for overview + domain glossary brief
        prescan_failed = False
        if paper.brief is None and not supplemental_pdf:
            try:
                pdf_text = await asyncio.to_thread(extract_pdf_text_excerpt, origin_pdf, PRESCAN_MAX_CHARS)
                if pdf_text.strip():
                    paper = await self._run_prescan_and_sync(
                        paper,
                        job_id,
                        cancel_event,
                        tex_text=pdf_text,
                        preserve_paper_state=preserve_paper_state,
                    )
                    prescan_failed = paper.brief is None
            except asyncio.CancelledError:
                raise
            except (LLMAuthError, LLMConfigError):
                raise
            except Exception as exc:
                prescan_failed = True
                logger.warning("Optional PDF prescan skipped for %s: %s", paper.id, exc)

        if cancel_event.is_set():
            raise asyncio.CancelledError("Job cancelled before BabelDOC translation")

        if not supplemental_pdf:
            self._schedule_background_ai_prewarm(paper.id, include_focus=False)
        prewarm = self._prewarm_tasks.get(paper.id)

        await self._set_stage(
            paper.id,
            job_id,
            pipeline_state="translating",
            stage="babeldoc",
            stage_label="正在生成双语 PDF",
            progress=0.28,
            preserve_paper_state=preserve_paper_state,
        )

        async def _on_babel_progress(pct: float, stage_text: str) -> None:
            pct = max(0.0, min(1.0, pct))
            scaled = 0.28 + 0.71 * pct
            label = stage_text.strip() or "正在生成双语 PDF"
            babel_job = await self.db.update_job(
                job_id,
                stage="babeldoc",
                stage_label=label,
                progress=scaled,
            )
            await self.event_bus.emit(
                paper.id,
                "job_progress",
                {
                    **({"job_type": babel_job.job_type} if babel_job else {"job_type": "fallback_babeldoc"}),
                    "status": "running",
                    "stage": "babeldoc",
                    "stage_label": label,
                    "progress": babel_job.progress if babel_job else scaled,
                    "completed_steps": int(round(pct * 100)),
                    "total_steps": 100,
                    "failed_steps": 0,
                },
                job_id=job_id,
            )

        mono_path, dual_path, babel_stats = await self._translate_pdf_artifacts(
            paper, origin_pdf, cancel_event, _on_babel_progress,
            background_auto=bool(job and job.payload.get("auto")),
        )

        translated_count = int(babel_stats.get("translated_count", 0))
        fallback_count = int(babel_stats.get("fallback_count", 0))
        truncated_count = int(babel_stats.get("truncated_count", 0))
        babel_failed = fallback_count + truncated_count

        if babel_failed > 0:
            logger.warning(
                "PDF translation for %s finished with incomplete paragraphs: translated=%d, fallback=%d, truncated=%d",
                paper.id,
                translated_count,
                fallback_count,
                truncated_count,
            )

        substantial_failure = _babeldoc_has_substantial_failures(babel_stats)
        final_state: PaperPipelineState = "partial" if substantial_failure else "completed"
        if babel_failed > 0:
            final_label = f"双语 PDF 已生成（{babel_failed} 处段落回退或截断）"
            warn_msg: str | None = (
                f"双语 PDF 生成有 {babel_failed} 处段落未完整翻译"
                f"（空响应回退 {fallback_count}，截断 {truncated_count}）"
            )
        else:
            final_label = "PDF 翻译完成"
            warn_msg = None

        if cancel_event.is_set():
            raise asyncio.CancelledError("Job cancelled before PDF delivery")

        refreshed = await self.db.get_paper(paper.id) or paper
        final_modes = _merge_unique_modes(refreshed.available_modes, "pdf_babeldoc", "pdf_origin")
        paper_updates: dict[str, Any] = {
            "mono_pdf_path": str(mono_path) if (mono_path and Path(mono_path).is_file()) else None,
            "dual_pdf_path": str(dual_path) if dual_path else None,
            "available_modes": final_modes,
        }
        if not supplemental_pdf:
            paper_updates.update(
                active_mode="pdf_babeldoc",
                pipeline_state=final_state,
                stage_label=final_label,
                error_message=warn_msg,
                failed_blocks=babel_failed,
            )
        final_paper = await self.db.update_paper(paper.id, **paper_updates) or refreshed
        await self.db.reindex_paper_fts(paper.id)
        finished_job = await self.db.update_job(
            job_id,
            status=final_state,
            stage=final_state,
            stage_label=final_label,
            progress=1.0,
            completed_steps=100,
            total_steps=100,
            failed_steps=babel_failed,
            error_message=warn_msg,
            finished_at=utc_now_iso(),
        )
        await self._persist_usage_summary(paper.id, ready=True, supplemental=supplemental_pdf)
        await self.event_bus.emit(
            paper.id,
            "dual_pdf_ready" if supplemental_pdf else "paper_ready",
            {
                "active_mode": final_paper.active_mode,
                "available_modes": final_modes,
                "pipeline_state": final_paper.pipeline_state,
                "failed_blocks": final_paper.failed_blocks,
            },
            job_id=job_id,
        )
        if supplemental_pdf:
            await self.event_bus.emit(paper.id, "resync", {"reason": "dual_pdf_ready"})
        await self.event_bus.emit(
            paper.id,
            "job_progress",
            {
                "job_type": finished_job.job_type if finished_job else "fallback_babeldoc",
                "status": final_state,
                "stage": final_state,
                "stage_label": final_label,
                "progress": 1.0,
                "completed_steps": 100,
                "total_steps": 100,
                "failed_steps": babel_failed,
            },
            job_id=job_id,
        )
        repair_pdf = substantial_failure and not supplemental_pdf and self._has_babeldoc_runtime()
        artifacts_failed = bool(
            prewarm is not None and prewarm.done() and not prewarm.cancelled() and prewarm.result() is False
        )
        if not cancel_event.is_set() and (prescan_failed or repair_pdf or artifacts_failed):
            self._schedule_heal(paper.id, retry_prescan=prescan_failed, include_artifacts=artifacts_failed)

    async def _run_ingest_or_resume(
        self, paper: PaperDetail, job: JobState, cancel_event: asyncio.Event
    ) -> None:
        is_resume = bool(job.payload.get("resume"))
        existing_blocks = await self.db.list_blocks(paper.id)
        already_acquired = is_resume and (
            bool(existing_blocks)
            or bool(paper.dual_pdf_path)
            or (paper.source_kind is not None and bool(paper.origin_pdf_path))
        )

        resolved = _decode_resolved(job.payload.get("resolved")) if already_acquired else None
        tex_context = None
        if not already_acquired:
            with track_stage("source"):
                paper, resolved, acquired = await self._acquire_sources(paper, job.id, cancel_event)
            tex_context = acquired.tex_context
            existing_blocks = await self.db.list_blocks(paper.id)

        paper, html_ready, visual_pages_audited = await self._postprocess_sources(
            paper, existing_blocks, job.id, cancel_event, allow_pdf_parse=not (is_resume and paper.dual_pdf_path),
        )

        if cancel_event.is_set():
            raise asyncio.CancelledError("Job cancelled during source postprocessing")
        if html_ready:
            # Kick off low-priority lazy download of origin.pdf in the background if missing
            retry_origin = self._local_origin_pdf(paper) is None and (resolved is not None or paper.input_kind != "pdf_upload")
            if retry_origin:
                self._schedule_lazy_origin_pdf(paper.id, resolved)
            await self._run_html_translation_stages(
                paper,
                job.id,
                cancel_event,
                tex_context=tex_context,
                skip_existing_prescan=is_resume,
                retry_origin=retry_origin,
                visual_pages_audited=visual_pages_audited,
            )
        else:
            await self._run_pdf_babeldoc_pipeline(
                paper,
                job.id,
                cancel_event,
                resolved=resolved,
            )

    async def _run_retranslate_html(
        self, paper: PaperDetail, job: JobState, cancel_event: asyncio.Event
    ) -> None:
        await self._cancel_reading_artifacts(paper.id)
        if cancel_event.is_set():
            raise asyncio.CancelledError("Job cancelled before retranslation")
        blocks = await self.db.list_blocks(paper.id)
        tex_context = None
        visual_pages_audited = False
        reacquire = not blocks or (paper.quality_report is not None and not paper.quality_report.passed)
        if reacquire:
            paper, resolved, acquired = await self._acquire_sources(paper, job.id, cancel_event)
            tex_context = acquired.tex_context
            paper, html_ready, visual_pages_audited = await self._postprocess_sources(
                paper, await self.db.list_blocks(paper.id), job.id, cancel_event,
            )
            if not html_ready:
                await self._run_pdf_babeldoc_pipeline(
                    paper, job.id, cancel_event, resolved=resolved
                )
                return
        else:
            # Opportunistically upgrade un-upgraded figures/tables if origin.pdf or .tex is already on disk
            try:
                from . import sources as sources_mod

                paper_dir = get_paper_dir(paper.id, data_dir=self.data_dir)
                origin_pdf: Path | None = None
                if paper.origin_pdf_path and Path(paper.origin_pdf_path).is_file():
                    origin_pdf = Path(paper.origin_pdf_path)
                elif (paper_dir / "origin.pdf").is_file():
                    origin_pdf = paper_dir / "origin.pdf"

                tex_path: Path | None = None
                if paper.tex_source_path and Path(paper.tex_source_path).is_file():
                    tex_path = Path(paper.tex_source_path)
                elif (paper_dir / "source.tar.gz").is_file():
                    tex_path = paper_dir / "source.tar.gz"

                if (origin_pdf is not None or tex_path is not None) and sources_mod.has_unupgraded_visual_blocks(
                    blocks, paper_id=paper.id, data_dir=self.data_dir
                ):
                    blocks, _ = await asyncio.to_thread(
                        sources_mod.align_blocks_with_pdf_visuals,
                        paper.id,
                        blocks,
                        pdf_path=origin_pdf,
                        tex_archive_path=tex_path,
                        data_dir=self.data_dir,
                    )
            except Exception as exc:
                logger.warning("Visual upgrade during retranslate skipped for %s: %s", paper.id, exc)

            reset_blocks = [
                blk.model_copy(
                    update={
                        "draft_zh": None,
                        "draft_zh_html": None,
                        "polished_zh": None,
                        "polished_zh_html": None,
                        "active_zh_version": "draft",
                        "status": "pending" if blk.translatable else "skipped",
                        "qa_flags": [],
                        "retry_count": 0,
                    }
                )
                for blk in blocks
            ]
            updated_retranslate = await self.db.replace_paper_blocks(paper.id, reset_blocks, data_dir=self.data_dir)
            if reset_blocks:
                await self._prune_paper_assets(updated_retranslate or paper, reset_blocks)
            paper = updated_retranslate or await self.db.get_paper(paper.id) or paper

        if cancel_event.is_set():
            raise asyncio.CancelledError("Job cancelled during source postprocessing")
        await self._run_html_translation_stages(
            paper,
            job.id,
            cancel_event,
            tex_context=tex_context,
            skip_existing_prescan=not bool(job.payload.get("refresh_prescan")),
            retranslate=not reacquire,
            visual_pages_audited=visual_pages_audited,
        )
        if not cancel_event.is_set():
            self._schedule_auto_dual_pdf(paper.id, job.id)

    async def _run_polish_only(
        self, paper: PaperDetail, job_id: str, cancel_event: asyncio.Event
    ) -> None:
        await self._set_stage(
            paper.id,
            job_id,
            pipeline_state="polishing",
            stage="polish",
            stage_label="正在执行全篇对照终审润色",
            progress=0.0,
        )
        run_polish = self.pipeline.run_polish_html
        params = inspect.signature(run_polish).parameters
        # Keep injected pipeline adapters that predate progress ranges usable.
        progress_args = (
            {"progress_range": (0.0, 0.99)}
            if "progress_range" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            else {}
        )
        await self._record_translation_stage(
            paper.id, "polish", run_polish(
                paper.id, job_id=job_id, cancel_event=cancel_event, **progress_args,
            ), completed_key="polished",
        )
        if cancel_event.is_set():
            raise asyncio.CancelledError("Job cancelled during polish")

        final_paper = await self.db.get_paper(paper.id)
        assert final_paper is not None

        await self._promote_polish(paper.id, job_id)
        final_paper = await self.db.get_paper(paper.id)
        assert final_paper is not None

        final_state: PaperPipelineState = "partial" if final_paper.failed_blocks > 0 else "completed"
        await self.db.update_paper(
            paper.id,
            pipeline_state=final_state,
            stage_label="终审润色完成",
        )
        await self.db.update_job(
            job_id,
            status=final_state,
            stage=final_state,
            stage_label="终审润色完成",
            progress=1.0,
            finished_at=utc_now_iso(),
        )
        await self._persist_usage_summary(paper.id, ready=True)
        await self.event_bus.emit(
            paper.id,
            "paper_ready",
            {
                "active_mode": final_paper.active_mode,
                "available_modes": final_paper.available_modes,
                "pipeline_state": final_state,
            },
            job_id=job_id,
        )
