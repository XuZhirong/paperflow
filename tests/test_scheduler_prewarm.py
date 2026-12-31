"""First-import background work and preservation of ready HTML state."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pymupdf
import pytest

from backend import sources
from backend.ai_native import AINativeService
from backend.companion import AICompanionService
from backend.config import get_paper_dir
from backend.db import Database, utc_now_iso
from backend.events import EventBus
from backend.routes.papers import _ingest_single_input
from backend.scheduler import JobScheduler
from backend.schemas import (
    DiagramResponse,
    FocusMapResponse,
    JobState,
    PaperBlock,
    PaperDetail,
    PaperInsight,
    PaperOverview,
    QualityReport,
    SettingsUpdate,
    SSEEvent,
    TranslationBrief,
)
from backend.security import SafeFetchResult
from backend.sources import pdf_vlm_parser
from backend.sources.resolver import NonPaperPDFError, ResolvedInput
from backend.translator import TranslationPipeline
from backend.translator.llm_client import _LLM_PRIORITY, LLMAuthError, LLMConfigError


@pytest.fixture
async def scheduler(tmp_path: Path) -> AsyncIterator[JobScheduler]:
    db = Database(tmp_path / "paperflow.db")
    await db.init_db()
    scheduler = JobScheduler(
        db=db, event_bus=EventBus(), pipeline=SimpleNamespace(run_polish_html=AsyncMock()),
        babel_runner=None, data_dir=tmp_path,
        artifact_retry_delays=(0, 0), layout_wait_timeout=0.05,
    )
    try:
        yield scheduler
    finally:
        await scheduler.stop()
        await db.close()


async def _create_paper(
    scheduler: JobScheduler, *, html: bool = True, has_questions: bool = True, key: str = "2612.00001",
) -> PaperDetail:
    db = scheduler.db
    paper = await db.create_paper(
        canonical_key=f"arxiv:{key}", input_raw=key, input_kind="arxiv_id"
    )
    if html:
        await db.replace_paper_blocks(
            paper.id,
            [
                PaperBlock(
                    paper_id=paper.id,
                    block_id="b_0001",
                    order_index=0,
                    kind="paragraph",
                    en_html="<p>The method ranks candidates.</p>",
                    en_text="The method ranks candidates.",
                    en_plain="The method ranks candidates.",
                    draft_zh="该方法对候选项排序。",
                    draft_zh_html="<p>该方法对候选项排序。</p>",
                    status="draft",
                )
            ],
            preserve_translation_state=True,
        )
    updated = await db.update_paper(
        paper.id,
        brief=TranslationBrief(
            domain="RecSys", summary_zh="方法",
            suggested_questions=["排序模型如何选择候选项？"] if has_questions else [],
        ),
        overview=PaperOverview(one_line_summary="候选项排序"),
        available_modes=["html"] if html else ["pdf_origin"],
        active_mode="html" if html else "pdf_origin",
    )
    assert updated is not None
    return updated


def _drain(queue: asyncio.Queue[SSEEvent]) -> dict[str, dict[str, Any]]:
    return {
        event.event: event.data
        for event in (queue.get_nowait() for _ in range(queue.qsize()))
    }


async def test_prescan_fallback_replaces_stale_domains_and_preserves_open_tags(scheduler: JobScheduler) -> None:
    paper = await _create_paper(scheduler)
    await scheduler.db.update_paper(paper.id, tags=["LLM", "Agent", "Multimodal", "Quantum Physics"])
    brief = TranslationBrief(domain="ReasoningRL", suggested_tags=["Foundation", "推理与强化学习"])
    overview = PaperOverview(tags=["基础设施", "Quantum Computing"])

    updated = await scheduler._sync_prescan_fields(paper, brief, overview)

    assert updated.tags == ["reasoning_rl", "foundation", "Quantum Computing", "Quantum Physics"]
    assert await scheduler.db.get_paper(paper.id) == updated


async def test_html_job_runs_and_applies_polish_despite_legacy_setting(scheduler: JobScheduler) -> None:
    db = scheduler.db
    async with db.write_tx() as conn:
        await conn.execute(
            "INSERT INTO settings (key, value_json, updated_at) VALUES (?, ?, ?)",
            ("enable_polish", "false", utc_now_iso()),
        )
    paper = await _create_paper(scheduler)
    await db.update_block_draft(
        paper.id, "b_0001", draft_zh="该方法对候选项排序。", draft_zh_html="<p>该方法对候选项排序。</p>",
    )
    job = await db.create_job(paper.id)
    polished = "该方法对候选项进行排序。"
    complete = AsyncMock(return_value=(f'<block id="b_0001">{polished}</block>', "mock"))
    scheduler.pipeline = TranslationPipeline(db, SimpleNamespace(complete=complete))

    await scheduler._run_html_translation_stages(paper, job.id, asyncio.Event())

    assert sum(call.kwargs["stage"] == "polish" for call in complete.await_args_list) == 1
    block = await db.get_block(paper.id, "b_0001")
    assert block is not None and block.active_zh_version == "polished"
    assert block.active_zh_text() == polished


@pytest.mark.parametrize("diagram_failures", [0, 1, 3])
async def test_html_paper_ready_does_not_wait_for_overlapped_ai_prewarm(
    scheduler: JobScheduler, diagram_failures: int,
) -> None:
    paper = await _create_paper(scheduler)
    job = await scheduler.db.create_job(paper.id)
    release = asyncio.Event()
    finish_polish = asyncio.Event()
    started = [asyncio.Event() for _ in range(3)]
    calls = 0

    def mock_artifact(index: int, result: Any) -> AsyncMock:
        async def generate(paper_id: str, *, force: bool) -> Any:
            nonlocal calls
            assert paper_id == paper.id and force is False
            assert _LLM_PRIORITY.get() == 2
            started[index].set()
            await release.wait()
            if index == 1:
                calls += 1
                if calls <= diagram_failures:
                    raise RuntimeError("diagram unavailable")
            return result
        return AsyncMock(side_effect=generate)

    async def polish(*args: Any, **kwargs: Any) -> None:
        await finish_polish.wait()

    scheduler.pipeline.run_polish_html = polish
    scheduler.ai_native_service = SimpleNamespace(
        generate_focus_map=mock_artifact(0, SimpleNamespace(items=[object()])),
        generate_diagram=mock_artifact(1, DiagramResponse(
            paper_id=paper.id, visual_kind="interactive_html", visual_html="<div>Step</div>",
        )),
    )
    scheduler.companion = SimpleNamespace(generate_blog=mock_artifact(2, "## Method"))

    async with scheduler.event_bus.subscribe(paper.id) as queue:
        task = asyncio.create_task(scheduler._run_html_translation_stages(paper, job.id, asyncio.Event()))
        try:
            await asyncio.wait_for(asyncio.gather(started[0].wait(), started[2].wait()), 3)
            assert not started[1].is_set() and not task.done()
            prewarm = scheduler._prewarm_tasks[paper.id]
            finish_polish.set()
            await asyncio.wait_for(task, 3)
            early = _drain(queue)
            assert early["paper_ready"]["pipeline_state"] == "completed"
            assert "blog_ready" not in early and "focus_ready" not in early and not prewarm.done()
            release.set()
            assert await asyncio.wait_for(prewarm, 3) == (diagram_failures < 3)
            events = _drain(queue)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert events["blog_ready"] == {"blog_len": len("## Method")}
    assert events["focus_ready"] == {"items_count": 1}
    assert calls == min(diagram_failures + 1, 3)
    if diagram_failures < 3:
        assert list(events).index("blog_ready") < list(events).index("diagram_ready")
    else:
        assert "diagram_ready" not in events and paper.id in scheduler._heal_tasks


@pytest.mark.parametrize("mode", ["none", "ablation_chart", "mechanism_diagram"])
async def test_prewarm_uses_persisted_insight_to_route_diagram(scheduler: JobScheduler, mode: str) -> None:
    paper = await _create_paper(scheduler)
    brief = "Show what happens when both groups use the same sampling window."
    insight = PaperInsight.model_validate({
        "verdict": {"headline": "Try a common sampling window."},
        "visual": {
            "mode": mode, "diagram_brief": brief if mode == "mechanism_diagram" else "",
            "ablation_data": [{"component": "A", "value": 1}, {"component": "B", "value": 2}],
        },
    })
    diagram_llm = AsyncMock(return_value=(
        '{"mermaid_code":"flowchart TD\\nA[Old sampling window] --> B[Common sampling window]"}', "mock",
    ))
    scheduler.ai_native_service = AINativeService(
        scheduler.db, SimpleNamespace(complete=diagram_llm), data_dir=scheduler.data_dir,
    )

    async def generate_blog(paper_id: str, *, force: bool) -> str:
        assert paper_id == paper.id and force is False
        assert not diagram_llm.called
        await scheduler.db.update_paper(paper_id, blog_md=insight.verdict.headline, insight=insight)
        return insight.verdict.headline

    scheduler.companion = SimpleNamespace(generate_blog=generate_blog)
    async with scheduler.event_bus.subscribe(paper.id) as queue:
        scheduler._schedule_background_ai_prewarm(paper.id, include_focus=False)
        await asyncio.wait_for(scheduler._prewarm_tasks[paper.id], timeout=3)
        events = _drain(queue)
    assert "blog_ready" in events
    if mode == "mechanism_diagram":
        assert list(events) == ["blog_ready", "insight_ready", "diagram_ready"]
        diagram_llm.assert_awaited_once()
        assert brief in diagram_llm.await_args.kwargs["user_prompt"]
    else:
        assert "diagram_ready" not in events
        diagram_llm.assert_not_awaited()


@pytest.mark.parametrize("empty_blog", [False, True])
async def test_blog_miss_defers_diagram_until_heal_recovers_insight(
    scheduler: JobScheduler, empty_blog: bool,
) -> None:
    paper = await _create_paper(scheduler)
    job = await scheduler.db.create_job(paper.id)
    scheduler.heal_retry_delays = (0,)
    release_heal = asyncio.Event()
    blog_calls = 0

    async def blog(paper_id: str, *, force: bool) -> str:
        nonlocal blog_calls
        blog_calls += 1
        if blog_calls <= 3:
            if empty_blog:
                return ""
            raise RuntimeError("insight unavailable")
        await release_heal.wait()
        insight = PaperInsight.model_validate({
            "verdict": {"headline": "Findings"},
            "visual": {"mode": "mechanism_diagram", "diagram_brief": "Show the ranking stages."},
        })
        await scheduler.db.update_paper(paper_id, blog_md="## Findings", insight=insight)
        return "## Findings"

    diagram = AsyncMock(return_value=DiagramResponse(paper_id=paper.id, mermaid_code="flowchart TD\nA --> B"))
    scheduler.companion = SimpleNamespace(generate_blog=blog)
    scheduler.ai_native_service = SimpleNamespace(
        generate_diagram=diagram,
        generate_focus_map=AsyncMock(return_value=SimpleNamespace(items=[object()])),
    )
    async with scheduler.event_bus.subscribe(paper.id) as queue:
        await asyncio.wait_for(scheduler._run_html_translation_stages(paper, job.id, asyncio.Event()), 2)
        if prewarm := scheduler._prewarm_tasks.get(paper.id):
            await asyncio.wait_for(prewarm, 2)
        events = _drain(queue)
        assert blog_calls >= 3
        assert events["paper_ready"]["pipeline_state"] == "completed"
        assert "blog_ready" not in events and "diagram_ready" not in events
        diagram.assert_not_awaited()
        heal = scheduler._heal_tasks[paper.id]
        release_heal.set()
        await asyncio.wait_for(heal, 2)
        healed = list(_drain(queue))
        assert healed.index("blog_ready") < healed.index("diagram_ready")
        diagram.assert_awaited_once_with(paper.id, force=False)
        assert blog_calls == 4


@pytest.mark.parametrize("legacy_blog", [False, True])
async def test_diagram_fallback_still_runs_without_structured_insight(
    scheduler: JobScheduler, legacy_blog: bool,
) -> None:
    paper = await _create_paper(scheduler)
    llm = AsyncMock(return_value=("{}", "mock"))
    if legacy_blog:
        await scheduler.db.update_paper(
            paper.id, blog_md="## Legacy prose", ai_rating=3.0, ai_rating_reason="Supported by repeated measurements.",
        )
        scheduler.companion = AICompanionService(
            scheduler.db, SimpleNamespace(complete=llm), data_dir=scheduler.data_dir,
        )
    diagram = AsyncMock(return_value=DiagramResponse(paper_id=paper.id, mermaid_code="flowchart TD\nA --> B"))
    scheduler.ai_native_service = SimpleNamespace(generate_diagram=diagram)
    scheduler._schedule_background_ai_prewarm(paper.id, include_focus=False)
    assert await asyncio.wait_for(scheduler._prewarm_tasks[paper.id], 2) is True
    diagram.assert_awaited_once_with(paper.id, force=False)
    if legacy_blog:
        llm.assert_awaited_once()
        assert llm.await_args.kwargs["stage"] == "prescan"
    else:
        llm.assert_not_awaited()


@pytest.mark.parametrize("shutdown", [False, True])
async def test_ai_prewarm_cancellation_stops_all_llm_calls(
    scheduler: JobScheduler, shutdown: bool
) -> None:
    paper = await _create_paper(scheduler)
    started: asyncio.Queue[str] = asyncio.Queue()
    cancelled: set[str] = set()
    release = asyncio.Event()

    async def complete(*, stage: str, system_prompt: str, **kwargs: Any) -> tuple[str, str]:
        if "<focus>" in system_prompt:
            artifact = "focus"
        elif "visual_html" in system_prompt:
            artifact = "diagram"
        elif stage == "prescan":
            artifact = "card"
        else:
            artifact = "blog"
        started.put_nowait(artifact)
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancelled.add(artifact)
            raise
        return "", "mock"

    llm = SimpleNamespace(complete=complete)
    scheduler.ai_native_service = AINativeService(scheduler.db, llm, data_dir=scheduler.data_dir)
    scheduler.companion = AICompanionService(scheduler.db, llm, data_dir=scheduler.data_dir)
    try:
        async with scheduler.event_bus.subscribe(paper.id) as queue:
            scheduler._schedule_background_ai_prewarm(paper.id)
            task = scheduler._prewarm_tasks[paper.id]
            assert {
                await asyncio.wait_for(started.get(), timeout=3) for _ in range(3)
            } == {"focus", "blog", "card"}
            if shutdown:
                await scheduler.stop()
            else:
                assert await scheduler.cancel_all_paper_tasks(paper.id)
            assert task.cancelled()
            assert cancelled == {"focus", "blog", "card"}
            assert started.empty()
            assert not scheduler._prewarm_tasks
            assert queue.empty()
    finally:
        release.set()


@pytest.mark.parametrize("brief_state", ["missing", "empty", "cached"])
async def test_prewarm_backfills_missing_questions_and_publishes_brief(
    scheduler: JobScheduler, brief_state: str
) -> None:
    paper = await _create_paper(scheduler, html=brief_state != "missing", has_questions=brief_state == "cached")
    if brief_state == "missing":
        await scheduler.db.update_paper(paper.id, brief=None)
    questions = ["排序模型如何选择候选项？"]

    async def backfill(paper_id: str, *, force: bool) -> list[str]:
        assert paper_id == paper.id and not force
        await scheduler.db.set_paper_suggested_questions(paper_id, questions)
        return questions

    ensure = AsyncMock(side_effect=backfill)
    scheduler.companion = SimpleNamespace(
        ensure_suggested_questions=ensure, generate_blog=AsyncMock(return_value="## Method")
    )
    async with scheduler.event_bus.subscribe(paper.id) as queue:
        scheduler._schedule_background_ai_prewarm(paper.id, include_focus=brief_state != "missing")
        await asyncio.wait_for(scheduler._prewarm_tasks[paper.id], timeout=3)
        events = _drain(queue)
    if brief_state == "cached":
        ensure.assert_not_awaited()
    else:
        ensure.assert_awaited_once_with(paper.id, force=False)
        assert events["brief_ready"]["suggested_questions"] == questions
    if brief_state == "missing":
        assert events["brief_ready"] == {"suggested_questions": questions}
    elif brief_state == "empty":
        assert events["brief_ready"]["brief"]["suggested_questions"] == questions
    else:
        assert "brief_ready" not in events
    saved = await scheduler.db.get_paper(paper.id)
    assert saved is not None and saved.suggested_questions == questions
    assert (saved.brief is None) == (brief_state == "missing")


async def test_card_prewarm_publishes_after_masthead_layout(
    scheduler: JobScheduler,
) -> None:
    paper = await _create_paper(scheduler)
    release = asyncio.Event()
    layout_finished = asyncio.Event()

    async def layout() -> None:
        await release.wait()
        layout_finished.set()

    async def card(paper_id: str) -> PaperDetail:
        assert layout_finished.is_set()
        updated = await scheduler.db.update_paper(paper_id, ai_rating=3.5, primary_org="Research Lab")
        assert updated is not None
        return updated

    scheduler._start_background_task(scheduler._layout_tasks, paper.id, layout(), name="test-layout")
    scheduler.companion = SimpleNamespace(
        generate_blog=AsyncMock(return_value=""), ensure_paper_card_metadata=AsyncMock(side_effect=card)
    )
    async with scheduler.event_bus.subscribe(paper.id) as queue:
        scheduler._schedule_background_ai_prewarm(paper.id)
        prewarm = scheduler._prewarm_tasks[paper.id]
        await asyncio.sleep(0)
        assert queue.empty()
        release.set()
        await asyncio.wait_for(prewarm, timeout=3)
        event = queue.get_nowait()
    assert event.event == "paper_meta_ready"
    assert event.data["ai_rating"] == 3.5 and event.data["primary_org"] == "Research Lab"


async def test_slow_layout_does_not_hold_card_metadata_or_paper_ready(scheduler: JobScheduler) -> None:
    paper = await _create_paper(scheduler)
    job = await scheduler.db.create_job(paper.id)
    layout_gate = asyncio.Event()
    layout = scheduler._start_background_task(
        scheduler._layout_tasks, paper.id, layout_gate.wait(), name="test-layout",
    )
    scheduler.companion = SimpleNamespace(
        generate_blog=AsyncMock(return_value="## Method"),
        ensure_paper_card_metadata=AsyncMock(return_value=paper.model_copy(update={"ai_rating": 3})),
    )

    async with scheduler.event_bus.subscribe(paper.id) as queue:
        await asyncio.wait_for(scheduler._run_html_translation_stages(paper, job.id, asyncio.Event()), 2)
        assert layout is not None and not layout.done()
        assert _drain(queue)["paper_ready"]["pipeline_state"] == "completed"
        if prewarm := scheduler._prewarm_tasks.get(paper.id):
            await asyncio.wait_for(prewarm, 2)
        assert _drain(queue)["paper_meta_ready"]["ai_rating"] == 3
        assert not layout.done()
        layout_gate.set()
        await layout


async def test_clean_card_metadata_miss_does_not_sleep_or_schedule_heal(
    scheduler: JobScheduler, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paper = await _create_paper(scheduler)
    job = await scheduler.db.create_job(paper.id)
    await scheduler.db.update_paper(paper.id, blog_md="## Ready")
    scheduler.artifact_retry_delays = (3, 8)
    complete = AsyncMock(return_value=("{}", "mock"))
    scheduler.companion = AICompanionService(
        scheduler.db, SimpleNamespace(complete=complete), data_dir=scheduler.data_dir,
    )
    sleep = AsyncMock()
    monkeypatch.setattr("backend.scheduler.asyncio.sleep", sleep)
    async with scheduler.event_bus.subscribe(paper.id) as queue:
        await asyncio.wait_for(scheduler._run_html_translation_stages(paper, job.id, asyncio.Event()), 2)
        if prewarm := scheduler._prewarm_tasks.get(paper.id):
            await asyncio.wait_for(prewarm, 2)
        events = _drain(queue)
    complete.assert_awaited_once()
    assert paper.id in scheduler.companion._card_meta_attempts
    sleep.assert_not_awaited()
    assert events["paper_ready"]["pipeline_state"] == "completed"
    assert "paper_meta_ready" not in events
    assert paper.id not in scheduler._heal_tasks


async def test_artifact_wait_timeout_leaves_background_prewarm_running(scheduler: JobScheduler) -> None:
    paper = await _create_paper(scheduler)
    job = await scheduler.db.create_job(paper.id)
    scheduler.artifact_settle_timeout = 0.01
    started, release = asyncio.Event(), asyncio.Event()

    async def blog(paper_id: str, *, force: bool) -> str:
        started.set()
        await release.wait()
        return "## Recovered"

    scheduler.companion = SimpleNamespace(generate_blog=AsyncMock(side_effect=blog))
    async with scheduler.event_bus.subscribe(paper.id) as queue:
        await asyncio.wait_for(scheduler._run_html_translation_stages(paper, job.id, asyncio.Event()), 2)
        assert _drain(queue)["paper_ready"]["pipeline_state"] == "completed"
        await asyncio.wait_for(started.wait(), 2)
        task = scheduler._prewarm_tasks[paper.id]
        assert await scheduler._settle_reading_artifacts(
            paper.id, job.id, asyncio.Event(), task, progress=0.99,
        ) is False
        assert not task.done() and paper.id not in scheduler._heal_tasks
        release.set()
        assert await asyncio.wait_for(task, 2) is True
        assert _drain(queue)["blog_ready"] == {"blog_len": len("## Recovered")}
    scheduler.companion.generate_blog.assert_awaited_once()


@pytest.mark.parametrize("stage_failure", [False, True])
async def test_html_stage_failure_or_cancellation_drains_overlapped_prewarm(
    scheduler: JobScheduler, stage_failure: bool,
) -> None:
    paper = await _create_paper(scheduler)
    job = await scheduler.db.create_job(paper.id)
    started, cancelled, cancel_event = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def blog(*args: Any, **kwargs: Any) -> str:
        started.set()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    async def polish(*args: Any, **kwargs: Any) -> None:
        await started.wait()
        if stage_failure:
            raise RuntimeError("polish stage failed")
        cancel_event.set()

    scheduler.companion = SimpleNamespace(generate_blog=blog)
    scheduler.pipeline.run_polish_html = polish
    async with scheduler.event_bus.subscribe(paper.id) as queue:
        with pytest.raises(RuntimeError if stage_failure else asyncio.CancelledError):
            await asyncio.wait_for(scheduler._run_html_translation_stages(paper, job.id, cancel_event), 2)
        assert "paper_ready" not in _drain(queue)
    assert cancelled.is_set() and paper.id not in scheduler._prewarm_tasks and paper.id not in scheduler._heal_tasks


@pytest.mark.parametrize("polish_auth_failure", [False, True])
async def test_heal_translates_polishes_and_promotes_only_failed_blocks(
    scheduler: JobScheduler, polish_auth_failure: bool,
) -> None:
    paper = await _create_paper(scheduler)
    existing = (await scheduler.db.list_blocks(paper.id))[0]
    failed = existing.model_copy(update={
        "block_id": "b_0002", "order_index": 1, "draft_zh": None, "draft_zh_html": None, "status": "failed",
    })
    await scheduler.db.replace_paper_blocks(paper.id, [existing, failed], preserve_translation_state=True)
    await scheduler.db.update_paper(paper.id, pipeline_state="partial")
    scheduler.heal_retry_delays = (0,)
    draft, polished = "该方法对候选项排序。", "该方法对候选项进行排序。"

    async def complete(*, stage: str, user_prompt: str, **_: Any) -> tuple[str, str]:
        assert _LLM_PRIORITY.get() == 2
        assert '<block id="b_0001">' not in user_prompt
        if stage == "polish" and polish_auth_failure:
            raise LLMAuthError("invalid key", status_code=401)
        return f'<block id="b_0002">{draft if stage == "translate" else polished}</block>', "mock"

    llm = AsyncMock(side_effect=complete)
    scheduler.pipeline = TranslationPipeline(
        scheduler.db, SimpleNamespace(complete=llm), emit_event=scheduler.event_bus.publish,
    )
    async with scheduler.event_bus.subscribe(paper.id) as queue:
        scheduler._schedule_heal(paper.id)
        await asyncio.wait_for(scheduler._heal_tasks[paper.id], 2)
        events = _drain(queue)

    assert [call.kwargs["stage"] for call in llm.await_args_list] == ["translate", "polish"]
    assert list(events) == (
        ["block_translated", "stage_changed", "paper_ready"] if polish_auth_failure
        else ["block_translated", "block_polished", "polish_ready", "stage_changed", "paper_ready"]
    )
    assert events["paper_ready"]["pipeline_state"] == "completed"
    saved = await scheduler.db.get_paper(paper.id)
    assert saved is not None and saved.failed_blocks == 0 and saved.pipeline_state == "completed"
    blocks = await scheduler.db.list_blocks(paper.id)
    assert blocks[0].status == "draft" and blocks[0].draft_zh == existing.draft_zh
    assert blocks[1].active_zh_version == ("draft" if polish_auth_failure else "polished")
    assert blocks[1].active_zh_text() == (draft if polish_auth_failure else polished)


@pytest.mark.parametrize("error", [LLMAuthError("invalid key", status_code=401), LLMConfigError("missing model")])
@pytest.mark.parametrize("background", [False, True])
async def test_artifact_auth_and_config_fail_without_retries(
    scheduler: JobScheduler, error: Exception, background: bool,
) -> None:
    paper = await _create_paper(scheduler)
    await scheduler.db.update_paper(paper.id, pipeline_state="completed")
    scheduler.heal_retry_delays = (0, 0, 0)
    blog = AsyncMock(side_effect=error)
    diagram = AsyncMock()
    scheduler.companion = SimpleNamespace(generate_blog=blog)
    scheduler.ai_native_service = SimpleNamespace(
        generate_diagram=diagram, generate_focus_map=AsyncMock(return_value=FocusMapResponse(paper_id=paper.id)),
    )
    if background:
        scheduler._schedule_heal(paper.id)
        task = scheduler._heal_tasks[paper.id]
    else:
        scheduler._schedule_background_ai_prewarm(paper.id)
        task = scheduler._prewarm_tasks[paper.id]
    await asyncio.wait_for(task, 2)
    blog.assert_awaited_once()
    diagram.assert_not_awaited()


@pytest.mark.parametrize("primary_queued", [False, True])
async def test_startup_sweep_uses_actual_blocks_and_runs_pdf_only_when_idle(
    scheduler: JobScheduler, primary_queued: bool,
) -> None:
    scheduler.llm_client = SimpleNamespace()
    await scheduler.db.update_settings(SettingsUpdate(base_url="http://localhost:9999/v1"))
    runtime = scheduler.data_dir / "babeldoc-python"
    runtime.touch()
    async def translate_pdf(*, output_dir: Path, **_: Any):
        return _pdf_outputs(output_dir)

    translate = AsyncMock(side_effect=translate_pdf)
    scheduler.babel_runner = SimpleNamespace(babeldoc_python=runtime, translate_pdf=translate)
    ready_ids: set[str] = set()
    no_focus_id = ""

    for i, (state, html) in enumerate([
        ("completed", True), ("partial", True), ("completed", True),
        ("interrupted", True), ("failed", True), ("partial", False), ("completed", True),
    ]):
        paper = await _create_paper(scheduler, html=html, key=f"2612.{i:05}")
        origin = scheduler.data_dir / f"origin-{i}.pdf"
        origin.touch()
        if i == 2:
            await scheduler.db.replace_paper_blocks(paper.id, [])
            no_focus_id = paper.id
        await scheduler.db.update_paper(
            paper.id, pipeline_state=state, failed_blocks=9 if i in {2, 5} else 0,
            origin_pdf_path=str(origin),
            available_modes=["html", "pdf_origin"] if html else ["pdf_babeldoc", "pdf_origin"],
        )
        if i == 6:
            # An active paper must be skipped even if the state snapshot is still ready.
            job = await scheduler.db.create_job(paper.id)
            if not primary_queued:
                await scheduler.db.update_job(job.id, status="completed")
                ready_ids.add(paper.id)
        elif i < 3:
            ready_ids.add(paper.id)

    in_flight = 0

    async def blog(paper_id: str, *, force: bool) -> str:
        nonlocal in_flight
        assert _LLM_PRIORITY.get() == 2 and in_flight == 0
        in_flight += 1
        await asyncio.sleep(0)
        insight = PaperInsight.model_validate({
            "verdict": {"headline": "Findings"}, "visual": {"mode": "ablation_chart"},
        })
        await scheduler.db.update_paper(paper_id, blog_md="## Findings", insight=insight)
        in_flight -= 1
        return "## Findings"

    scheduler.pipeline.run_translate_html = AsyncMock()
    focus = AsyncMock(return_value=SimpleNamespace(items=[object()]))
    diagram = AsyncMock()
    generate_blog = AsyncMock(side_effect=blog)
    scheduler.companion = SimpleNamespace(generate_blog=generate_blog)
    scheduler.ai_native_service = SimpleNamespace(generate_focus_map=focus, generate_diagram=diagram)
    await asyncio.wait_for(scheduler._startup_sweep(), 2)

    assert {call.args[0] for call in generate_blog.await_args_list} == ready_ids
    assert {call.args[0] for call in focus.await_args_list} == ready_ids - {no_focus_id}
    diagram.assert_not_awaited()
    scheduler.pipeline.run_translate_html.assert_not_awaited()
    assert not scheduler._heal_tasks
    await asyncio.wait_for(asyncio.gather(*scheduler._auto_dual_pdf_tasks.values()), 2)
    queued = await scheduler.db.list_jobs(status="queued")
    assert [job.job_type for job in queued] == (["ingest_and_translate"] if primary_queued else [])
    translated_ids = {call.kwargs["paper_id"] for call in translate.await_args_list}
    assert translated_ids == ready_ids - {no_focus_id}


async def test_startup_sweep_recovers_missing_dual_pdf_beyond_recent_top_ten(
    scheduler: JobScheduler,
) -> None:
    scheduler.llm_client = SimpleNamespace()
    await scheduler.db.update_settings(SettingsUpdate(base_url="http://localhost:9999/v1"))
    runtime = scheduler.data_dir / "babeldoc-python"
    runtime.touch()

    async def translate_pdf(*, output_dir: Path, **_: Any):
        return _pdf_outputs(output_dir)

    translate = AsyncMock(side_effect=translate_pdf)
    scheduler.babel_runner = SimpleNamespace(babeldoc_python=runtime, translate_pdf=translate)

    # Two older local papers missing dual.pdf + one community paper missing dual.pdf.
    missing_local_ids: set[str] = set()
    for i in range(2):
        paper = await _create_paper(scheduler, html=True, key=f"2611.{i:05}")
        origin = scheduler.data_dir / f"origin-miss-{i}.pdf"
        origin.touch()
        await scheduler.db.update_paper(
            paper.id, pipeline_state="completed", origin_pdf_path=str(origin),
            available_modes=["html", "pdf_origin"],
        )
        missing_local_ids.add(paper.id)

    # 11 newer papers that ALREADY have dual.pdf, pushing the older missing papers past LIMIT 10.
    for i in range(11):
        paper = await _create_paper(scheduler, html=True, key=f"2612.{i:05}")
        origin = scheduler.data_dir / f"origin-done-{i}.pdf"
        dual = scheduler.data_dir / f"dual-done-{i}.pdf"
        origin.touch()
        dual.touch()
        await scheduler.db.update_paper(
            paper.id, pipeline_state="completed", origin_pdf_path=str(origin),
            dual_pdf_path=str(dual), available_modes=["html", "pdf_origin", "pdf_babeldoc"],
        )

    # A community-imported paper inside the top-10 most recent papers must NOT trigger LLM/PDF work.
    comm_paper = await _create_paper(scheduler, html=True, key="2612.99999")
    comm_origin = scheduler.data_dir / "origin-comm.pdf"
    comm_origin.touch()
    await scheduler.db.update_paper(
        comm_paper.id, pipeline_state="completed", origin_pdf_path=str(comm_origin),
        available_modes=["html", "pdf_origin"],
    )
    await scheduler.db._write_conn.execute(
        "UPDATE papers SET source_origin = 'community' WHERE id = ?", (comm_paper.id,),
    )
    await scheduler.db._write_conn.commit()

    await asyncio.wait_for(scheduler._startup_sweep(), 2)
    if scheduler._auto_dual_pdf_tasks:
        await asyncio.wait_for(asyncio.gather(*scheduler._auto_dual_pdf_tasks.values()), 2)
    translated_ids = {call.kwargs["paper_id"] for call in translate.await_args_list}
    assert translated_ids == missing_local_ids
    assert comm_paper.id not in translated_ids
    assert not scheduler._startup_dual_pdf_queue


async def test_startup_sweep_aborts_missing_dual_pdf_backlog_on_auth_error(
    scheduler: JobScheduler,
) -> None:
    scheduler.llm_client = SimpleNamespace()
    await scheduler.db.update_settings(SettingsUpdate(base_url="http://localhost:9999/v1"))
    runtime = scheduler.data_dir / "babeldoc-python"
    runtime.touch()
    translate = AsyncMock(side_effect=LLMAuthError("invalid key", status_code=401))
    scheduler.babel_runner = SimpleNamespace(babeldoc_python=runtime, translate_pdf=translate)

    # 3 older local papers missing dual.pdf behind 11 completed papers with dual.pdf.
    for i in range(3):
        paper = await _create_paper(scheduler, html=True, key=f"2610.{i:05}")
        origin = scheduler.data_dir / f"origin-auth-{i}.pdf"
        origin.touch()
        await scheduler.db.update_paper(
            paper.id, pipeline_state="completed", origin_pdf_path=str(origin),
            available_modes=["html", "pdf_origin"],
        )
    for i in range(11):
        paper = await _create_paper(scheduler, html=True, key=f"2613.{i:05}")
        origin = scheduler.data_dir / f"origin-ok-{i}.pdf"
        dual = scheduler.data_dir / f"dual-ok-{i}.pdf"
        origin.touch()
        dual.touch()
        await scheduler.db.update_paper(
            paper.id, pipeline_state="completed", origin_pdf_path=str(origin),
            dual_pdf_path=str(dual), available_modes=["html", "pdf_origin", "pdf_babeldoc"],
        )

    await asyncio.wait_for(scheduler._startup_sweep(), 2)
    # Stops immediately after the first auth error instead of attempting all 3 papers.
    assert translate.await_count == 1
    assert not scheduler._startup_dual_pdf_queue


@pytest.mark.parametrize("configured", [False, True])
async def test_startup_sweep_skips_empty_base_url_and_stops_inflight_heal(
    scheduler: JobScheduler, configured: bool,
) -> None:
    paper = await _create_paper(scheduler)
    await scheduler.db.update_paper(paper.id, pipeline_state="completed")
    scheduler.llm_client = SimpleNamespace()
    await scheduler.db.update_settings(SettingsUpdate(base_url="http://localhost:9999/v1" if configured else ""))
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def blog(*args: Any, **kwargs: Any) -> str:
        started.set()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    scheduler.companion = SimpleNamespace(generate_blog=AsyncMock(side_effect=blog))
    await scheduler.start()
    sweep = scheduler._startup_sweep_task
    assert sweep is not None
    if configured:
        await asyncio.wait_for(started.wait(), 2)
        task = scheduler._heal_tasks[paper.id]
        await scheduler.stop()
        assert sweep.cancelled() and task.cancelled() and cancelled.is_set()
    else:
        await asyncio.wait_for(sweep, 2)
        scheduler.companion.generate_blog.assert_not_awaited()
    assert not scheduler._heal_tasks


@pytest.mark.parametrize(("error", "retries"), [
    (RuntimeError("provider unavailable"), 3),
    (LLMAuthError("invalid key", status_code=401), 0),
    (LLMConfigError("missing model"), 0),
])
async def test_auto_dual_pdf_failure_retries_with_a_bounded_budget(
    scheduler: JobScheduler, error: Exception, retries: int,
) -> None:
    paper = await _create_paper(scheduler)
    origin = scheduler.data_dir / "origin.pdf"
    origin.touch()
    runtime = scheduler.data_dir / "babeldoc-python"
    runtime.touch()
    await scheduler.db.update_paper(paper.id, origin_pdf_path=str(origin), pipeline_state="completed")
    translate = AsyncMock(side_effect=error)
    scheduler.babel_runner = SimpleNamespace(babeldoc_python=runtime, translate_pdf=translate)
    scheduler.heal_retry_delays = (0, 0, 0)
    job = await scheduler.enqueue_job(paper.id, job_type="fallback_babeldoc", payload={"auto": True})
    for attempt in range(retries + 1):
        assert job is not None and job.payload.get("heal_attempt", 0) == attempt
        await scheduler._execute_job(job, asyncio.Event())
        if attempt < retries:
            await asyncio.wait_for(scheduler._heal_tasks[paper.id], 2)
            job = await scheduler.db.get_active_job_for_paper(paper.id)
    assert translate.await_count == retries + 1
    assert paper.id not in scheduler._heal_tasks
    saved = await scheduler.db.get_paper(paper.id)
    assert saved is not None and saved.pipeline_state == "completed"


def _pdf_outputs(output_dir: Path) -> tuple[Path, Path]:
    mono, dual = output_dir / "mono.pdf", output_dir / "dual.pdf"
    mono.touch()
    dual.touch()
    return mono, dual


@pytest.mark.parametrize("origin", [
    "local", "lazy", "lazy-miss", "missing-runtime", "missing-runner", "no-origin", "retranslate", "partial", "existing",
])
async def test_auto_dual_pdf_only_for_eligible_html_imports(
    scheduler: JobScheduler, origin: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    paper = await _create_paper(scheduler)
    job_type = "retranslate_html" if origin == "retranslate" else "ingest_and_translate"
    job = await scheduler.db.create_job(paper.id, job_type=job_type)
    paper_dir = get_paper_dir(paper.id, data_dir=scheduler.data_dir)
    paper_dir.mkdir(parents=True, exist_ok=True)
    origin_path = paper_dir / "origin.pdf"
    runtime = scheduler.data_dir / "babeldoc-python"
    if origin != "missing-runtime":
        runtime.touch()
    release_download = asyncio.Event()
    finish_polish, release_pdf = asyncio.Event(), asyncio.Event()
    pdf_started = asyncio.Event()
    html_started = asyncio.Event()
    eligible = origin in {"local", "lazy", "partial", "retranslate"}

    async def download(*args: Any, **kwargs: Any) -> Path | None:
        await release_download.wait()
        if origin == "lazy-miss":
            return None
        origin_path.touch()
        return origin_path

    async def translate_pdf(*, output_dir: Path, **kwargs: Any) -> tuple[Path, Path]:
        assert kwargs["input_pdf"] == origin_path and origin_path.is_file()
        assert kwargs["background_auto"] and not kwargs["parallel_with_html"]
        assert kwargs["brief"] == paper.brief and kwargs["glossary_terms"]
        pdf_started.set()
        await release_pdf.wait()
        return _pdf_outputs(output_dir)

    async def polish(*_: Any, **kwargs: Any) -> None:
        html_started.set()
        assert "progress_sink" not in kwargs
        await finish_polish.wait()

    translate = AsyncMock(side_effect=translate_pdf)
    scheduler.babel_runner = SimpleNamespace(babeldoc_python=runtime)
    if origin != "missing-runner":
        scheduler.babel_runner.translate_pdf = translate
    scheduler.pipeline.run_polish_html = polish
    if origin in {"lazy", "lazy-miss"}:
        monkeypatch.setattr(sources, "ensure_origin_pdf", download)
        scheduler._schedule_lazy_origin_pdf(paper.id, object())
    elif origin != "no-origin":
        origin_path.touch()

    if origin == "partial":
        existing = await scheduler.db.list_blocks(paper.id)
        failed = existing[0].model_copy(update={
            "block_id": "b_0002", "order_index": 1, "draft_zh": None, "draft_zh_html": None, "status": "failed",
        })
        await scheduler.db.replace_paper_blocks(paper.id, [*existing, failed], preserve_translation_state=True)
        scheduler.pipeline.run_translate_html = AsyncMock()
    if origin == "existing":
        mono, dual = _pdf_outputs(paper_dir)
        updated = await scheduler.db.update_paper(
            paper.id, mono_pdf_path=str(mono), dual_pdf_path=str(dual),
            add_available_modes=("pdf_babeldoc",),
        )
        assert updated is not None
        paper = updated

    async with scheduler.event_bus.subscribe(paper.id) as queue:
        task = asyncio.create_task(scheduler._run_html_translation_stages(paper, job.id, asyncio.Event()))
        try:
            await asyncio.wait_for(html_started.wait(), 3)
            assert not pdf_started.is_set()
            if origin in {"lazy", "lazy-miss"}:
                release_download.set()
            finish_polish.set()
            await asyncio.wait_for(task, 3)
            ready = _drain(queue)["paper_ready"]
            assert ("pdf_babeldoc" in ready["available_modes"]) == (origin == "existing")
            if eligible:
                await asyncio.wait_for(pdf_started.wait(), 3)
                assert (await scheduler.db.get_job(job.id)).status == ready["pipeline_state"]
                release_pdf.set()
            if background := scheduler._auto_dual_pdf_tasks.get(paper.id):
                await asyncio.wait_for(background, 3)
            events = _drain(queue)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert translate.await_count == int(eligible)
    assert ready["pipeline_state"] == ("partial" if origin == "partial" else "completed")
    assert ("dual_pdf_ready" in events) == eligible
    if eligible:
        saved = await scheduler.db.get_paper(paper.id)
        assert saved is not None and saved.dual_pdf_path and Path(saved.dual_pdf_path).is_file()
        assert "pdf_babeldoc" in events["dual_pdf_ready"]["available_modes"]
    assert len(await scheduler.db.list_jobs(paper_id=paper.id)) == 1
    assert paper.id not in scheduler._auto_dual_pdf_tasks


async def test_polish_overlaps_later_translation_and_announces_promotion_once(
    scheduler: JobScheduler, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paper = await _create_paper(scheduler)
    job = await scheduler.db.create_job(paper.id)
    original = (await scheduler.db.list_blocks(paper.id))[0]
    first = original.model_copy(update={
        "kind": "title", "status": "pending", "draft_zh": None, "draft_zh_html": None,
    })
    second = first.model_copy(update={"block_id": "b_0002", "order_index": 1, "kind": "paragraph"})
    await scheduler.db.replace_paper_blocks(paper.id, [first, second])
    polishing_title = asyncio.Event()

    async def complete(*, stage: str, user_prompt: str, **_: Any) -> tuple[str, str]:
        block_id = "b_0002" if ('<block id="b_0002">' in user_prompt or '<item id="b_0002">' in user_prompt) else "b_0001"
        if stage == "translate" and block_id == "b_0002":
            await polishing_title.wait()
        if stage == "polish" and block_id == "b_0001":
            saved = await scheduler.db.get_block(paper.id, "b_0001")
            assert saved is not None and saved.draft_zh
            assert not (await scheduler.db.get_paper(paper.id)).polish_ready
            polishing_title.set()
        return f'<block id="{block_id}">该方法对候选项排序。</block>', "mock"

    scheduler.pipeline = TranslationPipeline(
        scheduler.db, SimpleNamespace(complete=complete), scheduler.event_bus.publish,
    )
    monkeypatch.setattr(scheduler, "_schedule_background_layout_enrichment", Mock())
    async with scheduler.event_bus.subscribe(paper.id) as queue:
        await asyncio.wait_for(scheduler._run_html_translation_stages(paper, job.id, asyncio.Event()), 2)
        observed = [queue.get_nowait() for _ in range(queue.qsize())]
    assert polishing_title.is_set()
    progress = [e.data["progress"] for e in observed if e.event == "job_progress"]
    assert progress == sorted(progress) and progress[-1] == 1.0
    ready = [event for event in observed if event.event == "polish_ready"]
    assert len(ready) == 1 and ready[0].data["auto_applied"]
    assert all(block.active_zh_version == "polished" for block in await scheduler.db.list_blocks(paper.id))


@pytest.mark.parametrize(("failure", "attempts", "generated"), [
    (RuntimeError("temporary failure"), 2, True),
    (RuntimeError("persistent failure"), 3, False),
    (LLMAuthError("wrong key", status_code=401), 1, False),
    (LLMConfigError("missing model"), 1, False),
])
async def test_background_pdf_retry_keeps_html_ready(
    scheduler: JobScheduler, failure: Exception, attempts: int, generated: bool,
) -> None:
    paper = await _create_paper(scheduler)
    job = await scheduler.db.create_job(paper.id)
    paper_dir = get_paper_dir(paper.id, data_dir=scheduler.data_dir)
    paper_dir.mkdir(parents=True)
    (paper_dir / "origin.pdf").touch()
    runtime = scheduler.data_dir / "babeldoc-python"
    runtime.touch()
    scheduler.dual_pdf_retry_delay = 0
    scheduler.heal_retry_delays = (0,)
    calls = 0

    async def translate_pdf(*, output_dir: Path, **_: Any) -> tuple[Path, Path]:
        nonlocal calls
        calls += 1
        if calls == 2 and generated:
            return _pdf_outputs(output_dir)
        raise failure

    scheduler.babel_runner = SimpleNamespace(babeldoc_python=runtime, translate_pdf=translate_pdf)
    async with scheduler.event_bus.subscribe(paper.id) as queue:
        await asyncio.wait_for(scheduler._run_html_translation_stages(paper, job.id, asyncio.Event()), 2)
        if task := scheduler._auto_dual_pdf_tasks.get(paper.id):
            await asyncio.wait_for(task, 2)
        events = _drain(queue)
    assert calls == attempts
    assert events["paper_ready"]["pipeline_state"] == "completed"
    assert "pdf_babeldoc" not in events["paper_ready"]["available_modes"]
    assert ("dual_pdf_ready" in events) is generated
    assert "paper_failed" not in events
    pending = await scheduler.db.get_active_job_for_paper(paper.id)
    assert pending is None and paper.id not in scheduler._heal_tasks


@pytest.mark.parametrize(("stats", "rejected"), [
    ({"fallback_count": 1, "total_segments": 20}, True),
    ({"truncated_count": 1, "translated_count": 19}, True),
    ({"fallback_count": 2, "truncated_count": 1, "total_segments": 100}, True),
    ({"fallback_count": 1, "total_segments": 21}, False),
])
async def test_automatic_pdf_delivery_enforces_quality_gate(
    scheduler: JobScheduler, stats: dict[str, int], rejected: bool, caplog: pytest.LogCaptureFixture,
) -> None:
    paper = await _create_paper(scheduler)
    job = await scheduler.db.create_job(paper.id)
    paper_dir = get_paper_dir(paper.id, data_dir=scheduler.data_dir)
    paper_dir.mkdir(parents=True)
    origin = paper_dir / "origin.pdf"
    origin.touch()
    scheduler.heal_retry_delays = (0,)
    scheduler.dual_pdf_retry_delay = 0
    staged_dirs: list[Path] = []

    async def translate_pdf(
        *, output_dir: Path, stats_out: dict[str, int], parallel_with_html: bool, background_auto: bool, **_: Any,
    ) -> tuple[Path, Path]:
        assert parallel_with_html != background_auto
        assert output_dir.parent == paper_dir
        staged_dirs.append(output_dir)
        stats_out.update(stats)
        outputs = _pdf_outputs(output_dir)
        assert not (paper_dir / "dual.pdf").exists()
        return outputs

    scheduler.babel_runner = SimpleNamespace(babeldoc_python=origin, translate_pdf=translate_pdf)
    async with scheduler.event_bus.subscribe(paper.id) as queue:
        await scheduler._run_html_translation_stages(paper, job.id, asyncio.Event())
        if task := scheduler._auto_dual_pdf_tasks.get(paper.id):
            await asyncio.wait_for(task, 2)
        events = _drain(queue)

    saved = await scheduler.db.get_paper(paper.id)
    assert saved is not None and saved.pipeline_state == "completed"
    assert "pdf_babeldoc" not in events["paper_ready"]["available_modes"]
    assert ("dual_pdf_ready" in events) == (not rejected)
    assert ("pdf_babeldoc" in saved.available_modes) == (not rejected)
    assert len(staged_dirs) == (3 if rejected else 1) and not any(path.exists() for path in staged_dirs)
    assert await scheduler.db.get_active_job_for_paper(paper.id) is None
    assert (paper_dir / "mono.pdf").is_file() == (not rejected)
    assert (paper_dir / "dual.pdf").is_file() == (not rejected)
    if rejected:
        assert saved.dual_pdf_path is None and "双语 PDF 未发布" in caplog.text
    assert origin.is_file()


@pytest.mark.parametrize("html_error", [False, True])
async def test_cancel_or_fail_primary_import_does_not_start_dual_pdf(
    scheduler: JobScheduler, monkeypatch: pytest.MonkeyPatch, html_error: bool,
) -> None:
    paper = await _create_paper(scheduler)
    job = await scheduler.db.create_job(paper.id, payload={"resume": True})
    paper_dir = get_paper_dir(paper.id, data_dir=scheduler.data_dir)
    paper_dir.mkdir(parents=True)
    (paper_dir / "origin.pdf").touch()
    runtime = scheduler.data_dir / "babeldoc-python"
    runtime.touch()
    cancel_event, polish_started = asyncio.Event(), asyncio.Event()

    async def polish(*_: Any, **__: Any) -> None:
        polish_started.set()
        if html_error:
            raise RuntimeError("HTML failed")
        await cancel_event.wait()

    translate = AsyncMock()
    scheduler.babel_runner = SimpleNamespace(babeldoc_python=runtime, translate_pdf=translate)
    scheduler.pipeline.run_polish_html = polish
    monkeypatch.setattr(scheduler, "_postprocess_sources", AsyncMock(return_value=(paper, True, False)))
    async with scheduler.event_bus.subscribe(paper.id) as queue:
        task = asyncio.create_task(scheduler._execute_job(job, cancel_event))
        await asyncio.wait_for(polish_started.wait(), 2)
        if not html_error:
            cancel_event.set()
        await asyncio.wait_for(task, 2)
        assert "paper_ready" not in _drain(queue)
    translate.assert_not_awaited()
    settled = await scheduler.db.get_job(job.id)
    assert settled is not None and settled.status == ("failed" if html_error else "cancelled")
    assert paper.id not in scheduler._auto_dual_pdf_tasks


@pytest.mark.parametrize("html", [False, True])
async def test_pdf_pipeline_preserves_html_and_prewarms_pdf_only(
    scheduler: JobScheduler, html: bool
) -> None:
    paper = await _create_paper(scheduler, html=html)
    origin = scheduler.data_dir / "origin.pdf"
    origin.touch()
    updated = await scheduler.db.update_paper(
        paper.id,
        origin_pdf_path=str(origin),
        pipeline_state="partial" if html else "queued",
        failed_blocks=2 if html else 0,
        translated_blocks=1 if html else 0,
    )
    assert updated is not None
    job = await scheduler.enqueue_job(
        paper.id, job_type="fallback_babeldoc", payload={"auto": True} if html else None,
    )

    async def translate_pdf(
        *, output_dir: Path, stats_out: dict[str, int], **kwargs: Any
    ) -> tuple[Path, Path]:
        assert kwargs["background_auto"] is html
        during = await scheduler.db.get_paper(paper.id)
        assert during is not None
        assert during.pipeline_state == ("partial" if html else "translating")
        stats_out.update(translated_count=100, fallback_count=1)
        mono, dual = output_dir / "mono.pdf", output_dir / "dual.pdf"
        mono.touch()
        dual.touch()
        return mono, dual

    scheduler.babel_runner = SimpleNamespace(translate_pdf=translate_pdf)
    focus = AsyncMock()
    diagram = AsyncMock(return_value=DiagramResponse(paper_id=paper.id, mermaid_code="flowchart TD\nA --> B"))
    blog = AsyncMock(return_value="## Method")
    scheduler.ai_native_service = SimpleNamespace(generate_focus_map=focus, generate_diagram=diagram)
    scheduler.companion = SimpleNamespace(generate_blog=blog)
    async with scheduler.event_bus.subscribe(paper.id) as queue:
        await scheduler._execute_job(job, asyncio.Event())
        if prewarm := scheduler._prewarm_tasks.get(paper.id):
            await asyncio.wait_for(prewarm, 2)
        events = _drain(queue)
    final = await scheduler.db.get_paper(paper.id)
    assert final is not None
    assert final.dual_pdf_path is not None and Path(final.dual_pdf_path).is_file()
    assert final.active_mode == ("html" if html else "pdf_babeldoc")
    assert final.pipeline_state == ("partial" if html else "completed")
    assert final.failed_blocks == (2 if html else 1)
    assert events["dual_pdf_ready" if html else "paper_ready"] == {
        "active_mode": final.active_mode,
        "available_modes": final.available_modes,
        "pipeline_state": final.pipeline_state,
        "failed_blocks": final.failed_blocks,
    }
    focus.assert_not_awaited()
    assert events["job_progress"]["job_type"] == "fallback_babeldoc"
    if html:
        assert "stage_changed" not in events
        diagram.assert_not_awaited()
        blog.assert_not_awaited()
    else:
        diagram.assert_awaited_once_with(paper.id, force=False)
        blog.assert_awaited_once_with(paper.id, force=False)
        assert events["diagram_ready"] == {"has_diagram": True}
        assert events["blog_ready"] == {"blog_len": len("## Method")}
        assert list(events).index("diagram_ready") < list(events).index("paper_ready")


@pytest.mark.parametrize("partial", [False, True])
async def test_pdf_only_reschedules_failed_prescan_and_partial_translation(
    scheduler: JobScheduler, monkeypatch: pytest.MonkeyPatch, partial: bool,
) -> None:
    paper = await _create_paper(scheduler, html=False)
    origin = scheduler.data_dir / "origin.pdf"
    origin.touch()
    await scheduler.db.update_paper(paper.id, origin_pdf_path=str(origin), brief=None, overview=None)
    monkeypatch.setattr("backend.sources.resolver.extract_pdf_text_excerpt", lambda *_: "Valid paper text")
    prescan = AsyncMock(side_effect=[
        RuntimeError("temporary outage"),
        (TranslationBrief(summary_zh="已恢复简报"), PaperOverview(one_line_summary="Recovered")),
    ])
    scheduler.pipeline = SimpleNamespace(run_prescan=prescan)
    scheduler.heal_retry_delays = (0,)
    phases: list[bool] = []

    async def translate(*, output_dir: Path, stats_out: dict[str, int], background_auto: bool, **_: Any):
        phases.append(background_auto)
        stats_out.update(fallback_count=3 if partial and not background_auto else 0, total_segments=100)
        return _pdf_outputs(output_dir)

    scheduler.babel_runner = SimpleNamespace(babeldoc_python=origin, translate_pdf=translate)
    job = await scheduler.db.create_job(paper.id, job_type="fallback_babeldoc")
    await scheduler._execute_job(job, asyncio.Event())
    if task := scheduler._heal_tasks.get(paper.id):
        await asyncio.wait_for(task, 2)
    retry = await scheduler.db.get_active_job_for_paper(paper.id)
    if partial:
        assert retry is not None and retry.payload.get("repair_pdf_only") is True
        existing = await scheduler.db.get_paper(paper.id)
        assert existing is not None and existing.pipeline_state == "partial"
        await scheduler._execute_job(retry, asyncio.Event())
        assert prescan.await_args.kwargs["preserve_paper_state"] is True
    else:
        assert retry is None and prescan.await_args.kwargs["preserve_paper_state"] is True
    current = await scheduler.db.get_paper(paper.id)
    assert current is not None and current.pipeline_state == "completed" and current.brief is not None
    assert current.brief.summary_zh == "已恢复简报"
    assert phases == ([False, True] if partial else [False])


@pytest.mark.parametrize("outcome", ["failure", "queued_cancel", "translating_cancel", "prewarm_cancel"])
async def test_pdf_only_repair_preserves_readable_partial_state(
    scheduler: JobScheduler, monkeypatch: pytest.MonkeyPatch, outcome: str,
) -> None:
    paper = await _create_paper(scheduler, html=False)
    paper_dir = get_paper_dir(paper.id, data_dir=scheduler.data_dir)
    paper_dir.mkdir(parents=True, exist_ok=True)
    origin = paper_dir / "origin.pdf"
    origin.touch()
    old_dual = paper_dir / "dual.pdf"
    old_dual.write_bytes(b"existing readable PDF")
    await scheduler.db.update_paper(
        paper.id, pipeline_state="partial", stage_label="已生成部分译文", active_mode="pdf_babeldoc",
        available_modes=["pdf_origin", "pdf_babeldoc"], origin_pdf_path=str(origin), dual_pdf_path=str(old_dual),
        brief=None, failed_blocks=3,
    )
    monkeypatch.setattr("backend.sources.resolver.extract_pdf_text_excerpt", lambda *_: "Valid paper text")

    async def assert_partial() -> None:
        current = await scheduler.db.get_paper(paper.id)
        assert current is not None and current.pipeline_state == "partial"
        assert current.dual_pdf_path == str(old_dual) and old_dual.is_file()

    async def prescan(_: str, *, preserve_paper_state: bool, **kwargs: Any):
        assert preserve_paper_state
        await assert_partial()
        return TranslationBrief(summary_zh="PDF 简报"), PaperOverview(one_line_summary="PDF")

    scheduler.pipeline = SimpleNamespace(run_prescan=prescan)
    cancel_event = asyncio.Event()
    at_translation = asyncio.Event()

    async def translate_pdf(*, output_dir: Path, stats_out: dict[str, int], **_: Any):
        await assert_partial()
        at_translation.set()
        if outcome == "translating_cancel":
            await cancel_event.wait()
            raise asyncio.CancelledError
        if outcome == "failure":
            stats_out.update(fallback_count=3, total_segments=100)
        return _pdf_outputs(output_dir)

    if outcome == "prewarm_cancel":
        async def prepare(*_: Any, **__: Any) -> None:
            await asyncio.Event().wait()

        scheduler.companion = SimpleNamespace(generate_blog=prepare)
    scheduler.babel_runner = SimpleNamespace(translate_pdf=translate_pdf)
    async with scheduler.event_bus.subscribe(paper.id) as queue:
        job = await scheduler.enqueue_job(
            paper.id, job_type="fallback_babeldoc", payload={"auto": True, "repair_pdf_only": True},
        )
        await assert_partial()
        if outcome == "queued_cancel":
            assert await scheduler.cancel_paper_job(paper.id)
            events = [queue.get_nowait() for _ in range(queue.qsize())]
        else:
            events = []
            task = asyncio.create_task(scheduler._execute_job(job, cancel_event))
            try:
                if outcome == "translating_cancel":
                    await asyncio.wait_for(at_translation.wait(), 2)
                if outcome == "prewarm_cancel":
                    await asyncio.wait_for(task, 2)
                    assert "paper_ready" in _drain(queue)
                    prewarm = scheduler._prewarm_tasks[paper.id]
                    assert not prewarm.done()
                    assert await scheduler.cancel_paper_job(paper.id)
                    assert prewarm.cancelled()
                    settled = await scheduler.db.get_job(job.id)
                    assert settled is not None and settled.status == "completed"
                    return
                if outcome != "failure":
                    cancel_event.set()
                await asyncio.wait_for(task, 2)
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
            events.extend(queue.get_nowait() for _ in range(queue.qsize()))
    await assert_partial()
    if outcome != "prewarm_cancel":
        assert old_dual.read_bytes() == b"existing readable PDF"
    status = "failed" if outcome == "failure" else "cancelled"
    settled = await scheduler.db.get_job(job.id)
    assert settled is not None and settled.status == status
    assert any(event.event == "job_progress" and event.data["status"] == status for event in events)
    states = [event.data for event in events if event.event == "stage_changed"]
    assert states == ([{"pipeline_state": "partial", "stage_label": "双语 PDF 待修复"}] if outcome == "failure" else [])


async def test_non_paper_pdf_is_not_retried_after_lazy_download_fails(
    scheduler: JobScheduler, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paper = await _create_paper(scheduler)
    await scheduler.db.update_paper(paper.id, pipeline_state="completed", translated_blocks=1)
    origin = scheduler.data_dir / "download.pdf"
    origin.touch()
    scheduler.babel_runner = SimpleNamespace(babeldoc_python=origin, translate_pdf=AsyncMock())
    scheduler.heal_retry_delays = (0, 0, 0)
    resolve = AsyncMock(return_value=ResolvedInput(
        input_raw="https://docs.example/document.pdf", input_kind="pdf_url", canonical_key="sha256:document",
    ))
    ensure = AsyncMock(side_effect=[None, origin])
    reject = AsyncMock(side_effect=NonPaperPDFError("该 PDF 是合同。"))
    scheduler.llm_client = SimpleNamespace(complete=AsyncMock())
    await scheduler.db.update_settings(SettingsUpdate(base_url="https://models.example/v1"))
    monkeypatch.setattr(sources, "resolve_input", resolve)
    monkeypatch.setattr(sources, "ensure_origin_pdf", ensure)
    monkeypatch.setattr(pdf_vlm_parser, "screen_pdf_document", reject)
    scheduler._schedule_lazy_origin_pdf(paper.id)
    if download := scheduler._lazy_pdf_tasks.get(paper.id):
        await asyncio.wait_for(download, 2)
    assert await scheduler._enqueue_auto_dual_pdf(paper.id, allow_download=True)
    job = await scheduler.db.get_active_job_for_paper(paper.id)
    assert job is not None
    await scheduler._execute_job(job, asyncio.Event())
    assert paper.id not in scheduler._heal_tasks
    failed = await scheduler.db.get_job(job.id)
    assert failed is not None and failed.status == "failed"
    assert (failed.error_message or "").startswith("NonPaperPDFError:")

    # A separate heal request must also honor the persisted terminal failure.
    scheduler._schedule_heal(paper.id, pdf_attempt=0)
    await asyncio.wait_for(scheduler._heal_tasks[paper.id], 2)
    assert await scheduler.db.get_active_job_for_paper(paper.id) is None
    reject.assert_awaited_once_with(origin, llm_client=scheduler.llm_client)
    assert ensure.await_count == 2
    scheduler.babel_runner.translate_pdf.assert_not_awaited()


@pytest.mark.parametrize("fields", [
    {"arxiv_id": "2612.12345"},
    {"original_url": "https://openreview.net/pdf?id=forum"},
    {"pdf_url": "https://openaccess.thecvf.com/content/CVPR2025/papers/Example_paper.pdf"},
    {"original_url": "https://aclanthology.org/2025.acl-long.1.pdf"},
    {"doi": "10.1234/work", "academic_doi_verified": True},
])
async def test_pdf_screening_short_circuits_for_resolved_authority(
    scheduler: JobScheduler, monkeypatch: pytest.MonkeyPatch, fields: dict[str, Any],
) -> None:
    read_settings = AsyncMock()
    monkeypatch.setattr(scheduler.db, "get_settings", read_settings)
    assert await scheduler.screen_pdf_import(
        ResolvedInput(input_raw="input.pdf", input_kind="pdf_upload", canonical_key="sha256:paper", **fields),
        scheduler.data_dir / "origin.pdf",
    )
    read_settings.assert_not_awaited()


async def test_pdf_screening_skips_unconfigured_model(scheduler: JobScheduler, monkeypatch: pytest.MonkeyPatch) -> None:
    source = ResolvedInput(input_raw="input.pdf", input_kind="pdf_upload", canonical_key="sha256:paper")
    probe = AsyncMock()
    monkeypatch.setattr(pdf_vlm_parser, "screen_pdf_document", probe)
    await scheduler.db.update_settings(SettingsUpdate(base_url="https://models.example/v1"))
    assert not await scheduler.screen_pdf_import(source, scheduler.data_dir / "origin.pdf")
    scheduler.llm_client = SimpleNamespace(complete=AsyncMock())
    await scheduler.db.update_settings(SettingsUpdate(base_url=""))
    assert not await scheduler.screen_pdf_import(source, scheduler.data_dir / "origin.pdf")
    probe.assert_not_awaited()


@pytest.mark.parametrize(("type_", "matches", "screened_by_model"), [
    ("journal-article", True, False),
    ("journal-article", False, True),
    ("book-chapter", True, True),
])
async def test_pdf_doi_hint_is_not_itself_authoritative(
    scheduler: JobScheduler, monkeypatch: pytest.MonkeyPatch, type_: str, matches: bool, screened_by_model: bool,
) -> None:
    title = "Measuring memory usage in parallel inference"
    source = ResolvedInput(
        input_raw="input.pdf", input_kind="pdf_upload", canonical_key="sha256:paper",
        doi="10.1234/work", title_hint=title,
    )
    await scheduler.db.update_settings(SettingsUpdate(base_url="https://models.example/v1"))
    scheduler.llm_client = SimpleNamespace(complete=AsyncMock())
    record = AsyncMock(return_value={
        "title": title if matches else "A Different Document", "authors": [], "work_type": type_,
    })
    probe = AsyncMock()
    monkeypatch.setattr("backend.scheduler.query_crossref_doi", record)
    monkeypatch.setattr(pdf_vlm_parser, "screen_pdf_document", probe)
    assert await scheduler.screen_pdf_import(source, scheduler.data_dir / "origin.pdf")
    record.assert_awaited_once_with("10.1234/work")
    assert probe.await_count == int(screened_by_model)


async def test_scheduler_redacts_pdf_errors_in_db_and_sse(
    scheduler: JobScheduler, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paper = await _create_paper(scheduler, html=False)
    await scheduler.db.update_settings(SettingsUpdate(api_key="known-provider-key"))
    job = await scheduler.db.create_job(paper.id, job_type="fallback_babeldoc")
    monkeypatch.setattr(scheduler, "_run_pdf_babeldoc_pipeline", AsyncMock(
        side_effect=RuntimeError("worker failed with known-provider-key; Authorization: Bearer injected-token"),
    ))
    async with scheduler.event_bus.subscribe(paper.id) as queue:
        await scheduler._execute_job(job, asyncio.Event())
        events = _drain(queue)
    failed = await scheduler.db.get_job(job.id)
    assert failed is not None and failed.status == "failed"
    assert failed.error_message == events["paper_failed"]["error_message"]
    assert not any(secret in (failed.error_message or "") for secret in ("known-provider-key", "injected-token"))
    assert "[redacted]" in (failed.error_message or "")


@pytest.mark.parametrize("retranslate", [False, True])
async def test_html_resume_and_retranslate_recover_missing_dual_pdf(
    scheduler: JobScheduler, monkeypatch: pytest.MonkeyPatch, retranslate: bool,
) -> None:
    paper = await _create_paper(scheduler)
    job = await scheduler.db.create_job(
        paper.id, job_type="retranslate_html" if retranslate else "ingest_and_translate",
        payload={"resume": True},
    )
    origin = scheduler.data_dir / "origin.pdf"
    origin.touch()
    runtime = scheduler.data_dir / "babeldoc-python"
    runtime.touch()
    scheduler.babel_runner = SimpleNamespace(babeldoc_python=runtime, translate_pdf=AsyncMock())
    resolved = SimpleNamespace(origin_pdf_path=None, input_kind="arxiv_id")
    resolve = AsyncMock(return_value=resolved)
    monkeypatch.setattr(sources, "resolve_input", resolve)
    # Resume tries fetching the source first; the background job retries it if it is still absent.
    monkeypatch.setattr(sources, "ensure_origin_pdf", AsyncMock(return_value=None))

    async def stages(*args: Any, retry_origin: bool = False, **kwargs: Any) -> None:
        assert retry_origin is not retranslate
        await scheduler.db.update_paper(paper.id, pipeline_state="completed", translated_blocks=1)
        await scheduler.db.update_job(job.id, status="completed")
        if retry_origin:
            scheduler._schedule_auto_dual_pdf(paper.id)

    monkeypatch.setattr(scheduler, "_run_html_translation_stages", stages)
    await scheduler._execute_job(job, asyncio.Event())
    if task := scheduler._auto_dual_pdf_tasks.get(paper.id):
        await asyncio.wait_for(task, 2)
    assert resolve.await_count == (1 if retranslate else 2)
    pending = await scheduler.db.get_active_job_for_paper(paper.id)
    assert pending is None


@pytest.mark.parametrize("interrupted", [False, True])
async def test_resume_keeps_the_selected_upload_origin(
    scheduler: JobScheduler, monkeypatch: pytest.MonkeyPatch, interrupted: bool,
) -> None:
    db = scheduler.db
    upload = scheduler.data_dir / "staged.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 72), "Local copy")
        uploaded = doc.tobytes()
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 72), "Authoritative original")
        online = doc.tobytes()
    upload.write_bytes(uploaded)
    url = "https://arxiv.org/pdf/2507.12345v2.pdf"
    resolved = ResolvedInput(
        "upload.pdf", "pdf_upload", "arxiv:2507.12345", arxiv_id="2507.12345", arxiv_version="v2",
        origin_pdf_path=upload, pdf_url=url, html_url="https://arxiv.org/html/2507.12345v2",
    )
    item = await _ingest_single_input(
        db=db, scheduler=scheduler, data_dir=scheduler.data_dir, raw_input="upload.pdf",
        pre_resolved=resolved, upload_pdf_path=upload,
    )
    assert item.paper_id and item.job_id and not upload.exists()
    paper = await db.get_paper(item.paper_id)
    assert paper and paper.origin_pdf_path
    origin = Path(paper.origin_pdf_path)
    assert origin.read_bytes() == uploaded
    first_job = await db.get_job(item.job_id)
    assert first_job

    pdf_requests = 0

    async def fetch(target: str, **_: Any) -> SafeFetchResult:
        nonlocal pdf_requests
        if target == url:
            pdf_requests += 1
            if interrupted:
                return SafeFetchResult(url, url, 200, {}, "application/pdf", online)
        return SafeFetchResult(target, target, 404, {}, "", b"")

    monkeypatch.setattr("backend.sources.fetcher.rate_limited_safe_fetch", fetch)
    if interrupted:
        saved = sources.ResolvedInput(
            "upload.pdf", "pdf_upload", paper.canonical_key, arxiv_id="2507.12345", arxiv_version="v2",
            origin_pdf_path=origin, pdf_url=url,
        )
        await sources.ensure_origin_pdf(paper.id, saved, data_dir=scheduler.data_dir)
        # Simulate interruption after the atomic replacement and before acquisition updates SQLite.
    else:
        paper, _, _ = await scheduler._acquire_sources(paper, first_job.id, asyncio.Event())
    await db.update_job(first_job.id, status="cancelled")

    expected = online if interrupted else uploaded
    assert origin.read_bytes() == expected
    resume = await db.create_job(paper.id, payload={"resume": True})
    monkeypatch.setattr(sources, "resolve_input", AsyncMock(side_effect=AssertionError("Resume should reuse resolution")))

    async def translate(_paper: PaperDetail, input_pdf: Path, *args: Any, **kwargs: Any) -> tuple:
        assert input_pdf == origin and input_pdf.read_bytes() == expected
        return None, None, {}

    runner = AsyncMock(side_effect=translate)
    monkeypatch.setattr(scheduler, "_translate_pdf_artifacts", runner)
    await scheduler._run_ingest_or_resume(paper, resume, asyncio.Event())
    runner.assert_awaited_once()
    assert pdf_requests == 1
    assert (await db.get_job(resume.id)).status == "completed"


async def test_dispatch_leaves_replacement_queued_until_previous_worker_settles(
    scheduler: JobScheduler, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = scheduler.db
    await db.update_settings(SettingsUpdate(paper_concurrency=2))
    paper = await _create_paper(scheduler)
    other = await db.create_paper(canonical_key="arxiv:2612.00002", input_raw="2612.00002", input_kind="arxiv_id")
    first = await db.create_job(paper.id)
    settling, release, other_started, replacement_started = (asyncio.Event() for _ in range(4))

    async def run(active_paper: PaperDetail, job: JobState, cancel_event: asyncio.Event) -> None:
        if job.id == first.id:
            await db.update_job(job.id, status="completed")
            settling.set()
            await release.wait()
            return
        if active_paper.id == other.id:
            other_started.set()
        else:
            replacement_started.set()
        await db.update_job(job.id, status="completed")

    monkeypatch.setattr(scheduler, "_run_ingest_or_resume", run)
    await scheduler.start()
    try:
        await asyncio.wait_for(settling.wait(), timeout=3)
        replacement = await scheduler.enqueue_job(paper.id)
        await scheduler.enqueue_job(other.id)
        await asyncio.wait_for(other_started.wait(), timeout=3)
        waiting = await db.get_job(replacement.id)
        assert waiting is not None and waiting.status == "queued"
        assert scheduler._active_job_ids[paper.id] == first.id
        assert not replacement_started.is_set()

        release.set()
        await asyncio.wait_for(replacement_started.wait(), timeout=3)
    finally:
        release.set()


@pytest.mark.parametrize("fallback_count", [0, 3])
async def test_manual_pdf_fallback_recovers_untranslated_html(
    scheduler: JobScheduler, monkeypatch: pytest.MonkeyPatch, fallback_count: int
) -> None:
    from backend.sources import resolver

    paper = await _create_paper(scheduler)
    origin = scheduler.data_dir / "origin.pdf"
    origin.touch()
    db = scheduler.db
    await db.update_paper(
        paper.id, origin_pdf_path=str(origin), pipeline_state="failed", error_message="Stale HTML failure",
        translated_blocks=0, failed_blocks=1, brief=None,
    )
    await db.set_paper_suggested_questions(paper.id, ["Existing PDF question?"])
    monkeypatch.setattr(resolver, "extract_pdf_text_excerpt", lambda *_: "PDF method text")
    prescan = AsyncMock(
        return_value=(TranslationBrief(summary_zh="PDF 方法"), PaperOverview(one_line_summary="PDF"))
    )
    scheduler.pipeline = SimpleNamespace(run_prescan=prescan)

    async def translate_pdf(
        *, output_dir: Path, stats_out: dict[str, int], **kwargs: Any
    ) -> tuple[Path, Path]:
        assert kwargs["brief"].summary_zh == "PDF 方法"
        stats_out.update(translated_count=100, fallback_count=fallback_count)
        return output_dir / "mono.pdf", output_dir / "dual.pdf"

    scheduler.babel_runner = SimpleNamespace(translate_pdf=translate_pdf)
    job = await scheduler.enqueue_job(paper.id, job_type="fallback_babeldoc")
    await scheduler._execute_job(job, asyncio.Event())
    prescan.assert_awaited_once()
    assert prescan.await_args.kwargs["tex_text"] == "PDF method text"

    final = await db.get_paper(paper.id)
    finished = await db.get_job(job.id)
    assert final is not None and finished is not None
    assert final.active_mode == "pdf_babeldoc" and "html" in final.available_modes
    assert final.pipeline_state == finished.status == ("partial" if fallback_count else "completed")
    assert final.failed_blocks == fallback_count
    assert "Stale HTML failure" not in (final.error_message or "")
    if not fallback_count:
        assert final.error_message is None


async def test_empty_ai_artifacts_do_not_emit_ready_events(scheduler: JobScheduler) -> None:
    paper = await _create_paper(scheduler)
    scheduler.ai_native_service = SimpleNamespace(
        generate_focus_map=AsyncMock(return_value=FocusMapResponse(paper_id=paper.id)),
        generate_diagram=AsyncMock(return_value=DiagramResponse(paper_id=paper.id)),
    )
    scheduler.companion = SimpleNamespace(generate_blog=AsyncMock(return_value=""))
    async with scheduler.event_bus.subscribe(paper.id) as queue:
        scheduler._schedule_background_ai_prewarm(paper.id)
        await asyncio.wait_for(scheduler._prewarm_tasks[paper.id], timeout=3)
        assert queue.empty()


async def test_cancel_all_drains_late_background_tasks(
    scheduler: JobScheduler, monkeypatch: pytest.MonkeyPatch
) -> None:
    paper = await _create_paper(scheduler)
    cancelled = asyncio.Event()
    started = asyncio.Event()

    async def work() -> None:
        started.set()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    async def settle(*args: Any, **kwargs: Any) -> bool:
        scheduler._start_background_task(scheduler._layout_tasks, paper.id, work(), name="late")
        await asyncio.wait_for(started.wait(), timeout=3)
        return False

    monkeypatch.setattr(scheduler, "cancel_paper_job", settle)
    assert await scheduler.cancel_all_paper_tasks(paper.id)
    assert cancelled.is_set() and not scheduler._layout_tasks

    await scheduler.stop()
    after_stop = work()
    scheduler._start_background_task(scheduler._layout_tasks, paper.id, after_stop, name="too-late")
    assert after_stop.cr_frame is None and not scheduler._layout_tasks


async def test_cancel_during_source_acquisition_does_not_start_lazy_pdf(
    scheduler: JobScheduler, monkeypatch: pytest.MonkeyPatch
) -> None:
    paper = await _create_paper(scheduler)
    cancel_event = asyncio.Event()
    job = await scheduler.db.create_job(paper.id)

    async def acquire(*args: Any) -> tuple[PaperDetail, object, SimpleNamespace]:
        cancel_event.set()
        return paper, object(), SimpleNamespace(recommended_mode="html", tex_context=None)

    monkeypatch.setattr(scheduler, "_acquire_sources", acquire)
    with pytest.raises(asyncio.CancelledError):
        await scheduler._run_ingest_or_resume(paper, job, cancel_event)
    assert not scheduler._lazy_pdf_tasks


@pytest.mark.parametrize("source", ["html", "html_no_polish", "vlm", "fallback"])
async def test_ingest_reuses_resolution_and_keeps_source_progress_monotonic(
    scheduler: JobScheduler, monkeypatch: pytest.MonkeyPatch, source: str,
) -> None:
    db = scheduler.db
    paper = await db.create_paper(
        canonical_key="arxiv:2612.01234", input_raw="2612.01234", input_kind="arxiv_id",
        title="Ranks the candidates",
    )
    origin = scheduler.data_dir / "origin.pdf"
    origin.touch()
    resolved = sources.ResolvedInput(
        paper.input_raw, paper.input_kind, paper.canonical_key, arxiv_id="2612.01234",
        origin_pdf_path=origin, title_hint="Already resolved",
    )
    payload = {
        "input_raw": resolved.input_raw, "input_kind": resolved.input_kind, "canonical_key": resolved.canonical_key,
        "arxiv_id": resolved.arxiv_id, "origin_pdf_path": str(origin), "title_hint": "Already resolved",
    }
    job_payload: dict[str, Any] = {"resolved": payload}
    if source == "fallback":
        job_payload["resolved"] = {**payload, "authors_hint": {"malformed": 1}}
    elif source == "html_no_polish":
        job_payload = {}
    job = await db.create_job(paper.id, payload=job_payload)
    html = source.startswith("html")
    kind = "html_direct" if html else "pdf_only"
    block = PaperBlock(
        paper_id=paper.id, block_id="b_0001", order_index=0, kind="title",
        en_text="Ranks the candidates", en_html="<h1>Ranks the candidates</h1>",
    )
    acquired = sources.AcquiredPaperSources(
        paper_id=paper.id, resolved=resolved, source_kind=kind, source_url=None, title=paper.title,
        authors=[], abstract_en="", year=None, arxiv_id=resolved.arxiv_id, arxiv_version=None, doi=None,
        bibtex=None, quality_report=QualityReport(
            passed=html, decision="html_ok" if html else "fallback_babeldoc", source_kind=kind,
        ),
        blocks=[block] if html else [], toc=[], tex_context=None, tex_source_path=None,
        origin_pdf_path=str(origin), scoped_css_path=None,
        available_modes=["html", "pdf_origin"] if html else ["pdf_origin"],
        recommended_mode="html" if html else "pdf_origin",
    )
    resolve = AsyncMock(return_value=resolved)
    acquire = AsyncMock(return_value=acquired)
    monkeypatch.setattr(sources, "resolve_input", resolve)
    monkeypatch.setattr(sources, "acquire_paper_sources", acquire)
    monkeypatch.setattr("backend.sources.integrity.verify_cross_source_integrity", lambda *args, **kwargs: [])
    monkeypatch.setattr("backend.sources.resolver.extract_pdf_text_excerpt", lambda *args: "")
    reindex = AsyncMock(wraps=db.reindex_paper_fts)
    monkeypatch.setattr(db, "reindex_paper_fts", reindex)

    layout_started = asyncio.Event()
    layout_release = asyncio.Event()

    async def enrich(*args: Any, **kwargs: Any) -> Any:
        assert _LLM_PRIORITY.get() == 2
        layout_started.set()
        await layout_release.wait()
        return SimpleNamespace(llm_enriched=True, callouts=[])

    monkeypatch.setattr(sources, "analyze_pdf_layout_profile", lambda *args, **kwargs: object())
    monkeypatch.setattr("backend.scheduler.optimize_layout_with_llm", enrich)

    async def parse(*args: Any, on_progress: Any, **kwargs: Any) -> pdf_vlm_parser.PDFVLMResult:
        for done in (2, 1, 4):
            await on_progress(done, 4)
        if source == "fallback":
            return pdf_vlm_parser.PDFVLMResult(failure_reason="Parser did not find usable blocks")
        return pdf_vlm_parser.PDFVLMResult(blocks=[block])

    monkeypatch.setattr(pdf_vlm_parser, "parse_pdf_with_vlm", parse)

    async def complete(*, stage: str, **kwargs: Any) -> tuple[str, str]:
        if stage == "prescan":
            # Early layout must be started before this foreground stage finishes.
            await asyncio.wait_for(layout_started.wait(), 2)
            return json.dumps({
                "brief": {"domain": "LLM", "summary_zh": "排序"},
                "overview": {"one_line_summary": "overviewkeyword"},
            }), "mock"
        if stage == "polish" and source == "html_no_polish":
            return "", "mock"
        return '<block id="b_0001">排序 translatedkeyword</block>', "mock"

    async def babel(*, on_progress: Any, output_dir: Path, background_auto: bool, **kwargs: Any) -> tuple[Path, Path]:
        assert background_auto is False
        for pct in (0.0, 0.6, 0.1, 1.0):
            await on_progress(pct, "PDF translation")
        return output_dir / "mono.pdf", output_dir / "dual.pdf"

    scheduler.llm_client = SimpleNamespace(complete=complete)
    scheduler.pipeline = TranslationPipeline(db, scheduler.llm_client, scheduler.event_bus.publish)
    scheduler.babel_runner = SimpleNamespace(translate_pdf=babel)
    async with scheduler.event_bus.subscribe(paper.id) as queue:
        await scheduler._execute_job(job, asyncio.Event())
        reports = [
            event.data for event in (queue.get_nowait() for _ in range(queue.qsize()))
            if event.event == "job_progress"
        ]
    layout_release.set()
    if source in ("fallback", "html_no_polish"):
        resolve.assert_awaited_once()
    else:
        resolve.assert_not_awaited()
        reused = acquire.await_args.args[1]
        assert reused.origin_pdf_path == origin and reused.title_hint == "Already resolved"

    assert reports[0]["stage"] == "resolving" and reports[0]["progress"] == 0
    assert reports[-1]["status"] == "completed" and reports[-1]["progress"] == 1
    progress = [report["progress"] for report in reports]
    assert progress == sorted(progress)

    def by_stage(stage: str) -> list[float]:
        return [report["progress"] for report in reports if report["stage"] == stage]

    if not html:
        assert by_stage("vlm_parse") == pytest.approx([0.06, 0.19, 0.19, 0.32])
    if source == "fallback":
        assert by_stage("babeldoc") == pytest.approx([0.32, 0.32, 0.706, 0.706, 0.99])
    else:
        prescan_start, translate_start, polish_start = (0.12, 0.22, 0.76) if html else (0.32, 0.40, 0.78)
        assert by_stage("prescan") == [prescan_start]
        assert by_stage("translate") == [translate_start]
        assert by_stage("translating") == [translate_start, polish_start]
        assert by_stage("polish") == [polish_start]
        assert all(polish_start <= progress <= 0.99 for progress in by_stage("polish") + by_stage("polishing"))
        assert reindex.await_count == (3 if source in ("vlm", "html_no_polish") else 2)
        assert any(hit.field == "title" for hit in (await db.search("translatedkeyword", paper_id=paper.id)).hits)
        assert any(hit.field == "overview" for hit in (await db.search("overviewkeyword", paper_id=paper.id)).hits)


@pytest.mark.parametrize("retranslate", [False, True])
async def test_cancellation_and_retranslation_settle_reading_artifacts(
    scheduler: JobScheduler, monkeypatch: pytest.MonkeyPatch, retranslate: bool,
) -> None:
    paper = await _create_paper(scheduler)
    entered = [asyncio.Event() for _ in range(3)]
    settled: set[int] = set()

    async def work(index: int) -> None:
        entered[index].set()
        try:
            await asyncio.Future()
        finally:
            settled.add(index)

    scheduler._start_background_task(scheduler._layout_tasks, paper.id, work(0), name="layout")
    scheduler._start_background_task(scheduler._prewarm_tasks, paper.id, work(1), name="prewarm")
    scheduler._start_background_task(scheduler._heal_tasks, paper.id, work(2), name="heal")
    await asyncio.wait_for(asyncio.gather(*(event.wait() for event in entered)), 2)
    job = await scheduler.db.create_job(paper.id)
    if retranslate:
        replace = scheduler.db.replace_paper_blocks

        async def replace_after_cancel(*args: Any, **kwargs: Any) -> None:
            assert settled == {0, 1, 2}
            await replace(*args, **kwargs)

        monkeypatch.setattr(scheduler.db, "replace_paper_blocks", replace_after_cancel)
        monkeypatch.setattr(scheduler, "_run_html_translation_stages", AsyncMock())
        await scheduler._run_retranslate_html(paper, job, asyncio.Event())
    else:
        assert await scheduler.cancel_paper_job(paper.id)
        cancelled = await scheduler.db.get_job(job.id)
        assert cancelled is not None and cancelled.status == "cancelled"
    assert settled == {0, 1, 2}
