"""Contract-driven unit tests for `backend.translator` (LLMClient, QA gates, pipeline, BabelDOC)."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import re
import sys
from collections.abc import AsyncIterator
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import respx

from backend.config import (
    BRIEF_MAX_CHARS,
    CHUNK_MAX_BLOCKS,
    CHUNK_MAX_CHARS,
    CHUNK_TARGET_CHARS,
    PRESCAN_MAX_CHARS,
    SLIDING_WINDOW_BLOCKS,
    SLIDING_WINDOW_CHARS,
)
from backend.db import Database
from backend.events import EventBus
from backend.paper_domains import PAPER_DOMAIN_LABELS, normalize_paper_domain_tag
from backend.scheduler import JobScheduler
from backend.schemas import (
    GlossaryTerm,
    ModelStage,
    PaperBlock,
    PaperDetail,
    PaperOverview,
    PlaceholderItem,
    Settings,
    SettingsUpdate,
    SSEEvent,
    TranslationBrief,
)
from backend.sources.dom_extractor import extract_blocks_and_quality
from backend.sources.paper_identity import CARD_META_GUIDANCE
from backend.translator import (
    BabelDocRunner,
    LLMClient,
    TranslationPipeline,
    babel_worker,
)
from backend.translator import pipeline as pipeline_mod
from backend.translator.babel_worker import (
    _extract_safe_translation,
    build_safe_openai_translator_class,
    build_translation_config_kwargs,
    format_babel_stage_label,
    normalize_babel_progress,
)
from backend.translator.llm_client import (
    _LLM_PRIORITY,
    LLMAuthError,
    LLMConfigError,
    LLMPriority,
    LLMRateLimitError,
    LLMRequestError,
    LLMResult,
    LLMStage,
    _AdaptiveConcurrencyLimiter,
    llm_priority,
)
from backend.translator.pipeline import (
    POLISH_CHUNK_MAX_BLOCKS,
    POLISH_CHUNK_MAX_CHARS,
    POLISH_CHUNK_TARGET_CHARS,
    build_anti_oom_chunks,
)
from backend.translator.qa import (
    parse_single_block_response,
    parse_xml_blocks,
    parse_xml_blocks_strict,
    validate_block_translation,
)

# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------

_BLOCK_ID_RE = re.compile(r'<block\s+id=["\']([^"\']+)["\']', re.IGNORECASE)


def _extract_target_ids(prompt: str, valid_ids: set[str]) -> list[str]:
    seen: list[str] = []
    for bid in _BLOCK_ID_RE.findall(prompt):
        if bid in valid_ids and bid not in seen:
            seen.append(bid)
    return seen


def _chat_completion_response(content: str, model: str = "gpt-5.2") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
        },
    )


def _sse_data(*frames: dict[str, Any] | str) -> bytes:
    return "".join(
        f"data: {frame if isinstance(frame, str) else json.dumps(frame)}\r\n\r\n" for frame in frames
    ).encode()


@pytest.fixture
async def db(tmp_path: Path) -> Database:
    database = Database(tmp_path / "test_translator.db")
    await database.init_db()
    await database.update_settings(
        SettingsUpdate(
            base_url="http://127.0.0.1:8000/v1",
            api_key="",
            default_model="gpt-5.2",
            prescan_model="gemini-2.5-pro",
            translate_model="gpt-5.2",
            polish_model="gpt-5.2-polish",
            companion_model="gemini-2.5-pro",
            fallback_model="gpt-4.1-mini",
            llm_concurrency=4,
        )
    )
    yield database
    await database.close()


class ScriptedLLMClient:
    """Deterministic async mock matching `LLMClient.complete` contract."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        *,
        stage: ModelStage,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model_override: str | None = None,
    ) -> tuple[str, str]:
        record = {
            "stage": stage,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "model_override": model_override,
        }
        self.calls.append(record)
        return await self._handler(record)


# ---------------------------------------------------------------------------
# 1. LLMClient: Stage Routing, Empty Key Header, 429 Backoff + Fallback, 401 Fast-Fail
# ---------------------------------------------------------------------------


async def test_llm_client_stage_resolution_list_models_and_empty_api_key() -> None:
    settings = Settings(
        base_url="http://127.0.0.1:8000/v1",
        api_key="",
        default_model="gpt-5.2",
        prescan_model="gemini-2.5-pro",
        translate_model="",
        polish_model="gpt-5.2-polish",
        companion_model="claude-sonnet",
        fallback_model="gpt-4.1-mini",
    )

    async def get_settings() -> Settings:
        return settings

    llm = LLMClient(get_settings)
    seen_models: list[str] = []
    seen_auth_headers: list[str | None] = []

    def _handle_chat(request: httpx.Request) -> httpx.Response:
        seen_auth_headers.append(request.headers.get("authorization"))
        body = json.loads(request.content.decode("utf-8"))
        seen_models.append(body["model"])
        return _chat_completion_response("ok", model=body["model"])

    with respx.mock(assert_all_called=False) as mock_http:
        mock_http.post("http://127.0.0.1:8000/v1/chat/completions").mock(
            side_effect=_handle_chat
        )
        mock_http.get("http://127.0.0.1:8000/v1/models").mock(
            return_value=httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [
                        {"id": "gpt-5.2", "owned_by": "openai"},
                        {"id": "gemini-2.5-pro", "owned_by": "google"},
                    ],
                },
            )
        )

        _, m_pre = await llm.complete(
            stage="prescan", system_prompt="sys", user_prompt="hi"
        )
        _, m_tr = await llm.complete(
            stage="translate", system_prompt="sys", user_prompt="hi"
        )
        _, m_pol = await llm.complete(
            stage="polish", system_prompt="sys", user_prompt="hi"
        )
        _, m_ovr = await llm.complete(
            stage="translate",
            system_prompt="sys",
            user_prompt="hi",
            model_override="custom-override",
        )
        models = await llm.list_models(settings)

    assert m_pre == "gemini-2.5-pro"
    assert m_tr == "gpt-5.2"  # fell back to default_model
    assert m_pol == "gpt-5.2-polish"
    assert m_ovr == "custom-override"
    assert seen_models == ["gemini-2.5-pro", "gpt-5.2", "gpt-5.2-polish", "custom-override"]
    assert all(h is None for h in seen_auth_headers), "Empty api_key must omit Authorization header"
    assert {m.id for m in models} == {"gpt-5.2", "gemini-2.5-pro"}


async def test_llm_client_429_exponential_backoff_and_fallback_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        base_url="http://127.0.0.1:8000/v1",
        api_key="sk-test-key",
        default_model="primary-model",
        fallback_model="fallback-model",
    )

    async def get_settings() -> Settings:
        return settings

    sleep_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    llm = LLMClient(get_settings)
    attempted_models: list[str] = []

    def _handle_chat(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("authorization") == "Bearer sk-test-key"
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        attempted_models.append(model)
        if model == "primary-model":
            return httpx.Response(429, json={"error": {"message": "Rate limit exceeded"}})
        return _chat_completion_response("fallback-ok", model=model)

    with respx.mock(assert_all_called=False) as mock_http:
        mock_http.post("http://127.0.0.1:8000/v1/chat/completions").mock(
            side_effect=_handle_chat
        )
        text, used_model = await llm.complete(
            stage="translate", system_prompt="sys", user_prompt="hello"
        )

    assert text == "fallback-ok"
    assert used_model == "fallback-model"
    assert attempted_models.count("primary-model") >= 2
    assert "fallback-model" in attempted_models
    assert len(sleep_delays) >= 1
    assert all(d >= 0 for d in sleep_delays)


async def test_llm_client_401_fast_fails_without_spin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        base_url="http://127.0.0.1:8000/v1",
        api_key="sk-invalid",
        default_model="primary-model",
        fallback_model="fallback-model",
    )

    async def get_settings() -> Settings:
        return settings

    sleep_called = False

    async def fake_sleep(delay: float) -> None:
        nonlocal sleep_called
        sleep_called = True

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    llm = LLMClient(get_settings)
    call_count = 0

    def _handle_401(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(401, json={"error": {"message": "Invalid API key"}})

    with respx.mock(assert_all_called=False) as mock_http:
        mock_http.post("http://127.0.0.1:8000/v1/chat/completions").mock(
            side_effect=_handle_401
        )
        with pytest.raises(Exception):
            await llm.complete(
                stage="translate", system_prompt="sys", user_prompt="hello"
            )

    assert call_count == 1, f"Expected immediate 401 fast-fail, got {call_count} attempts"
    assert not sleep_called, "401 must not spin in backoff sleep"


@pytest.mark.parametrize("failure", [504, 524, "read_timeout"])
async def test_llm_client_retries_gateway_timeout_as_stream(db: Database, failure: int | str) -> None:
    stream_flags: list[bool] = []

    def handle(request: httpx.Request) -> httpx.Response:
        stream_flags.append(json.loads(request.content)["stream"])
        if not stream_flags[-1]:
            if failure == "read_timeout":
                raise httpx.ReadTimeout("Gateway stopped sending data", request=request)
            return httpx.Response(int(failure), text="Gateway Timeout")
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=_sse_data(
            {"choices": [{"delta": {"content": "Recovered"}, "finish_reason": "stop"}]}, "[DONE]",
        ))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        llm = LLMClient(db.get_settings, client=client, max_retries=1)
        result = await llm.complete(
            stage="companion", system_prompt="", user_prompt="hello", prefer_stream=False,
        )

    assert stream_flags == [False, True]
    assert result == ("Recovered", "gemini-2.5-pro")
    assert result.finish_reason == "stop"


@pytest.mark.parametrize("in_band", [False, True])
@pytest.mark.parametrize("primary_timeouts", [1, 2])
async def test_llm_client_retries_primary_once_on_stream_504_before_fallback(
    monkeypatch: pytest.MonkeyPatch, in_band: bool, primary_timeouts: int,
) -> None:
    settings = Settings(
        base_url="http://127.0.0.1:8000/v1",
        default_model="gemini",
        fallback_model="gpt",
    )

    async def get_settings() -> Settings:
        return settings

    attempted: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        attempted.append(model)
        if model == "gemini" and attempted.count("gemini") <= primary_timeouts:
            if in_band:
                return httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    content=_sse_data({"error": {"message": "路由池等待首个输出超时"}}),
                )
            return httpx.Response(504, text="Gateway Timeout")
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=_sse_data({"choices": [{"delta": {"content": f"ok:{model}"}, "finish_reason": "stop"}]}, "[DONE]"),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        llm = LLMClient(get_settings, client=client, max_retries=4)
        monkeypatch.setattr(llm, "_compute_backoff", lambda *_: 0)
        text, model_used = await llm.complete(
            stage="polish", system_prompt="", user_prompt="hello", prefer_stream=True,
        )

    if primary_timeouts == 1:
        assert attempted == ["gemini", "gemini"]
        assert (text, model_used) == ("ok:gemini", "gemini")
    else:
        assert attempted == ["gemini", "gemini", "gpt"]
        assert (text, model_used) == ("ok:gpt", "gpt")


@pytest.mark.parametrize("failure", [500, 502, 503, 504, 524, "read_timeout", "model_not_found", "bad_request"])
async def test_discovered_vlm_model_retains_bounded_fallback(
    monkeypatch: pytest.MonkeyPatch, failure: int | str,
) -> None:
    attempted: list[str] = []
    settings = Settings(base_url="https://provider.example/v1", default_model="", fallback_model="backup")

    async def get_settings() -> Settings:
        return settings

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "discovered"}]})
        model = json.loads(request.content)["model"]
        attempted.append(model)
        if len(attempted) == 1 or model == "backup":
            return _chat_completion_response("ok", model=model)
        if isinstance(failure, int):
            return httpx.Response(failure)
        if failure == "read_timeout":
            raise httpx.ReadTimeout("stalled stream", request=request)
        return httpx.Response(
            200, headers={"Content-Type": "text/event-stream"},
            content=_sse_data({"error": {"type": failure, "message": "rejected"}}),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        llm = LLMClient(get_settings, client=client, max_retries=4)
        monkeypatch.setattr(llm, "_compute_backoff", lambda *_args, **_kwargs: 0)
        page1 = await llm.complete(stage="vlm_parse", system_prompt="", user_prompt="Page 1")
        assert page1.model_used == "discovered"
        page2 = await llm.complete(
            stage="vlm_parse", system_prompt="", user_prompt="Page 2", model_override=page1.model_used,
        )
    assert page2.model_used == "backup"
    retry_count = 0 if failure in {"model_not_found", "bad_request"} else 1
    assert attempted == ["discovered"] * (2 + retry_count) + ["backup"]


@pytest.mark.parametrize("failure", ["http_503", "read_timeout"])
@pytest.mark.parametrize("exhausted", [False, True])
async def test_llm_client_fallback_uses_full_request_retry_budget(
    monkeypatch: pytest.MonkeyPatch, failure: str, exhausted: bool,
) -> None:
    retries = 2
    attempted: list[str] = []

    async def get_settings() -> Settings:
        return Settings(base_url="http://127.0.0.1:8000/v1", default_model="primary", fallback_model="backup")

    def respond(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        attempted.append(model)
        if model == "backup" and attempted.count("backup") == retries + 1 and not exhausted:
            return _chat_completion_response("recovered", model=model)
        if failure == "read_timeout":
            raise httpx.ReadTimeout("stalled", request=request)
        return httpx.Response(503)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        llm = LLMClient(get_settings, client=client, max_retries=4)
        monkeypatch.setattr(llm, "_compute_backoff", lambda *_: 0)
        pending = llm.complete(
            stage="polish", system_prompt="", user_prompt="hello", prefer_stream=True, max_retries=retries,
        )
        if exhausted:
            with pytest.raises(LLMRequestError, match="backup"):
                await pending
        else:
            assert await pending == ("recovered", "backup")
    assert attempted == ["primary", "primary"] + ["backup"] * (retries + 1)


async def test_llm_priority_lanes_are_fifo_within_lane_and_stream_by_default(db: Database) -> None:
    settings = (await db.get_settings()).model_copy(update={"llm_concurrency": 1})
    occupied = asyncio.Event()
    release = asyncio.Event()
    seen: list[str] = []

    async def get_settings() -> Settings:
        return settings

    async def handle(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["stream"] is True and "max_tokens" not in payload
        name = payload["messages"][-1]["content"]
        seen.append(name)
        if name == "holder":
            occupied.set()
            await release.wait()
        return _chat_completion_response("done")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        llm = LLMClient(get_settings, client=client, max_retries=0)

        async def run(stage: LLMStage, name: str) -> None:
            await llm.complete(stage=stage, system_prompt="", user_prompt=name)

        tasks = [asyncio.create_task(run("prescan", "holder"))]
        try:
            await asyncio.wait_for(occupied.wait(), 2)
            with llm_priority(2):
                tasks.append(asyncio.create_task(run("companion", "background")))
            for stage in ("translate", "compare", "polish", "companion", "vlm_parse"):
                tasks.append(asyncio.create_task(run(stage, stage)))
            await asyncio.sleep(0)
            assert seen == ["holder"]
            release.set()
            await asyncio.wait_for(asyncio.gather(*tasks), 2)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    assert seen == ["holder", "compare", "companion", "translate", "polish", "vlm_parse", "background"]


async def test_limiter_cancellation_before_and_after_slot_grant_does_not_leak() -> None:
    limiter = _AdaptiveConcurrencyLimiter(1)
    seen: list[str] = []

    async def use(name: str, priority: int) -> None:
        async with limiter.acquire(1, priority):
            seen.append(name)

    async with limiter.acquire(1):
        queued = asyncio.create_task(use("cancelled while queued", 2))
        granted = asyncio.create_task(use("cancelled after grant", 0))
        next_waiter = asyncio.create_task(use("next", 1))
        await asyncio.sleep(0)
        queued.cancel()
        with pytest.raises(asyncio.CancelledError):
            await queued
    # The slot was granted when the holder exited, but the woken waiter hasn't resumed yet.
    granted.cancel()
    with pytest.raises(asyncio.CancelledError):
        await granted
    await asyncio.wait_for(next_waiter, 2)
    await asyncio.wait_for(use("new", 0), 2)
    assert seen == ["next", "new"]


async def test_promoted_scope_advances_already_queued_llm_requests(db: Database) -> None:
    settings = (await db.get_settings()).model_copy(update={"llm_concurrency": 1})
    seen: list[str] = []

    async def get_settings() -> Settings:
        return settings

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content)["messages"][-1]["content"])
        return _chat_completion_response("done")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        llm = LLMClient(get_settings, client=client)

        async def run(name: str) -> None:
            with llm_priority(2, if_unset=True):
                await llm.complete(stage="companion", system_prompt="", user_prompt=name)

        scope = LLMPriority(2)
        async with llm._limiter.acquire(1):
            waiting = [asyncio.create_task(run("ordinary background"))]
            with llm_priority(scope):
                waiting.append(asyncio.create_task(run("awaited artifact")))
            with llm_priority(0):
                waiting.append(asyncio.create_task(run("first screen")))
            await asyncio.sleep(0)
            assert len(llm._limiter._waiters) == 3 and not seen
            scope.promote(1)
        await asyncio.wait_for(asyncio.gather(*waiting), 2)
    assert seen == ["first screen", "awaited artifact", "ordinary background"]


@pytest.mark.parametrize("stage", ["translate", "polish"])
async def test_chunk_prefix_is_static_and_qa_retries_run_after_passing_batch(
    db: Database, monkeypatch: pytest.MonkeyPatch, stage: str,
) -> None:
    paper = await db.create_paper(
        canonical_key="arxiv:2612.01001", input_raw="2612.01001", input_kind="arxiv_id",
    )
    await db.update_paper(paper.id, brief=TranslationBrief(summary_zh="静态简报。"))
    terms = [
        pipeline_mod._MergedTerm(f"term{chr(97 + i // 26)}{chr(97 + i % 26)}", "固定译法", False)
        for i in range(160)
    ]
    blocks = [
        PaperBlock(
            paper_id=paper.id, block_id=f"b_{i:04}", order_index=i + 1 if i else 0,
            kind="title" if i == 0 else "paragraph",
            section_title="Front" if i == 0 else "Method",
            en_text="The method sorts the candidates.", en_html="<p>The method sorts the candidates.</p>",
        )
        for i in range(4)
    ]
    blocks.append(PaperBlock(
        paper_id=paper.id, block_id="b_0004", order_index=1, kind="abstract",
        section_title="Abstract", en_text="The abstract explains the method.", en_html="<p>The abstract.</p>",
    ))
    blocks.append(PaperBlock(
        paper_id=paper.id, block_id="b_terms", order_index=5, kind="passthrough", translatable=False,
        en_text=" ".join(term.source for term in terms), en_html="<div>Technical terminology</div>",
    ))
    await db.replace_paper_blocks(paper.id, blocks)
    zh = "该方法按评分对候选项排序。"
    if stage == "polish":
        await db.update_blocks_draft_batch(
            paper.id, [(b.block_id, zh, f"<p>{zh}</p>", []) for b in blocks if b.translatable],
        )

    events: list[SSEEvent] = []
    retries_started: set[str] = set()
    both_retrying = asyncio.Event()
    batch_method = "update_blocks_draft_batch" if stage == "translate" else "update_blocks_polished_batch"
    persist = AsyncMock(wraps=getattr(db, batch_method))
    monkeypatch.setattr(db, batch_method, persist)
    match_terms = Mock(wraps=pipeline_mod._match_terms_for_text)
    monkeypatch.setattr(pipeline_mod, "_match_terms_for_text", match_terms)

    async def emit(event: SSEEvent) -> None:
        events.append(event)

    async def complete(call: dict[str, Any]) -> tuple[str, str]:
        ids = re.findall(r'<(?:block|item) id="(b_\d+)"', call["user_prompt"])
        assert call["max_tokens"] is None
        if "仅输出单个 XML 块" in call["user_prompt"]:
            bid = ids[0]
            assert any(e.data.get("block", {}).get("block_id") == "b_0001" for e in events)
            retries_started.add(bid)
            if len(retries_started) == 2:
                both_retrying.set()
            await asyncio.wait_for(both_retrying.wait(), 2)
            return f'<block id="{bid}">{zh}</block>', "mock"
        if ids == ["b_0000", "b_0004"]:
            assert _LLM_PRIORITY.get() == 0
            return "\n".join(f'<block id="{bid}">{zh}</block>' for bid in ids), "mock"
        assert set(ids) == {"b_0001", "b_0002", "b_0003"}
        assert _LLM_PRIORITY.get() is None
        return f'<block id="b_0001">{zh}</block>', "mock"

    llm = ScriptedLLMClient(complete)
    pipeline = TranslationPipeline(db, llm, emit)
    monkeypatch.setattr(pipeline, "_load_merged_glossary", AsyncMock(return_value=terms))
    run = pipeline.run_translate_html if stage == "translate" else pipeline.run_polish_html
    stats = await run(paper.id, progress_range=(0.22, 0.76))

    assert stats["translated" if stage == "translate" else "polished"] == 5
    assert retries_started == {"b_0002", "b_0003"}
    assert match_terms.call_count == 1 and match_terms.call_args.kwargs == {"max_terms": 150}
    prefixes = {call["system_prompt"] for call in llm.calls}
    assert len(prefixes) == 1
    prefix = prefixes.pop()
    assert "论文标题" in prefix and "严禁音译人名" in prefix
    assert "静态简报" in prefix and prefix.count(" => ") == 150
    assert terms[150].source not in prefix
    assert sorted(len(call.args[1]) for call in persist.await_args_list) == [1, 2, 2]
    progress = [e.data["progress"] for e in events if e.event == "job_progress"]
    assert progress == sorted(progress) and progress[0] == 0.22 and progress[-1] == 0.76
    assert len(progress) == 4  # Initial report, two immediate batches, one recovery batch.


async def test_chunk_retry_cancellation_keeps_drafts_and_drains_siblings(db: Database) -> None:
    paper = await db.create_paper(
        canonical_key="arxiv:2612.01003", input_raw="2612.01003", input_kind="arxiv_id",
    )
    await db.replace_paper_blocks(paper.id, [
        PaperBlock(
            paper_id=paper.id, block_id=f"b_{i:04}", order_index=i, kind="paragraph",
            en_text="The method ranks candidates.", en_html="<p>The method ranks candidates.</p>",
        )
        for i in range(4)
    ])
    completed_retry = asyncio.Event()
    waiting_retry = asyncio.Event()
    sibling_settled = asyncio.Event()

    async def complete(call: dict[str, Any]) -> tuple[str, str]:
        prompt = call["user_prompt"]
        if "仅输出单个 XML 块" not in prompt:
            return '<block id="b_0000">方法对候选项排序。</block>', "mock"
        bid = _BLOCK_ID_RE.search(prompt).group(1)
        if bid == "b_0001":
            completed_retry.set()
            return '<block id="b_0001">方法对候选项排序。</block>', "mock"
        if bid == "b_0002":
            await completed_retry.wait()
            await waiting_retry.wait()
            raise asyncio.CancelledError
        waiting_retry.set()
        try:
            await asyncio.Future()
        finally:
            sibling_settled.set()
        raise AssertionError("Unreachable")

    pipeline = TranslationPipeline(db, ScriptedLLMClient(complete))
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(pipeline.run_translate_html(paper.id), 2)
    assert sibling_settled.is_set()
    blocks = await db.list_blocks(paper.id)
    assert [(block.status, block.retry_count) for block in blocks] == [
        ("draft", 0), ("pending", 1), ("pending", 1), ("pending", 1),
    ]


async def test_block_batch_writes_update_fts_counters_and_active_version(
    db: Database, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paper = await db.create_paper(
        canonical_key="arxiv:2612.01002", input_raw="2612.01002", input_kind="arxiv_id",
    )
    blocks = [
        PaperBlock(
            paper_id=paper.id, block_id=f"b_{i}", order_index=i,
            kind="paragraph", en_text="English", en_html="<p>English</p>",
        )
        for i in range(2)
    ]
    await db.replace_paper_blocks(paper.id, blocks)
    await db.update_block_status(paper.id, "b_0", status="failed")
    recompute = AsyncMock(wraps=db._recompute_counts_in_tx)
    monkeypatch.setattr(db, "_recompute_counts_in_tx", recompute)

    def items(marker: str) -> list[tuple[str, str, str, list[str]]]:
        return [(b.block_id, f"术语 {marker}", f"<p>术语 {marker}</p>", []) for b in blocks]

    async def zh_hits(marker: str) -> set[str | None]:
        return {hit.block_id for hit in (await db.search(marker, paper_id=paper.id)).hits if hit.field == "zh"}

    expected = {"b_0", "b_1"}
    drafts = await db.update_blocks_draft_batch(paper.id, items("draftkeyword"))
    recompute.assert_awaited_once()
    current = await db.get_paper(paper.id)
    assert current and (current.translated_blocks, current.polished_blocks, current.failed_blocks) == (2, 0, 0)
    assert await zh_hits("draftkeyword") == expected

    recompute.reset_mock()
    buffered = await db.update_blocks_polished_batch(paper.id, items("polishkeyword"))
    recompute.assert_awaited_once()
    current = await db.get_paper(paper.id)
    assert current and (current.translated_blocks, current.polished_blocks, current.failed_blocks) == (2, 2, 0)
    assert [(b.active_zh_version, b.version) for b in buffered] == [("draft", b.version) for b in drafts]
    assert await zh_hits("draftkeyword") == expected
    assert not await zh_hits("polishkeyword")

    recompute.reset_mock()
    promoted = await db.update_blocks_polished_batch(paper.id, items("polishkeyword"), apply_immediately=True)
    recompute.assert_awaited_once()
    assert [(b.active_zh_version, b.version) for b in promoted] == [("polished", b.version + 1) for b in drafts]
    assert not await zh_hits("draftkeyword")
    assert await zh_hits("polishkeyword") == expected


async def test_llm_client_prefer_stream_assembles_deltas_and_closes_on_done(db: Database) -> None:
    frames = _sse_data(
        {"choices": [{"delta": {"role": "assistant", "reasoning_content": "not visible"}}]},
        {"choices": [{"delta": {"content": "Hello "}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": [{"type": "text", "text": "world"}, " ", {"text": "again"}]}}]},
        {"choices": [{"delta": {}, "finish_reason": "length"}]},
        {"choices": [], "usage": {"completion_tokens": 3}},
        "[DONE]",
    )

    class Stream(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b": keep-alive\r\n\r\n"
            yield frames[:150]
            yield frames[150:]
            pytest.fail("The LLM client must not read past [DONE]")

        async def aclose(self) -> None:
            self.closed = True

    stream = Stream()
    calls: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["stream"] is True
        assert request.headers["accept"] == "text/event-stream"
        calls.append(request.url.path)
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=stream)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        llm = LLMClient(db.get_settings, client=client, max_retries=0)
        result = await llm.complete(stage="companion", system_prompt="", user_prompt="hello", prefer_stream=True)

    assert calls == ["/v1/chat/completions"]
    text, model = result
    assert text == "Hello world again" and model == "gemini-2.5-pro"
    assert result.finish_reason == "length"
    assert stream.closed


@pytest.mark.parametrize("failure", ["eof", "upstream_error"])
async def test_llm_client_never_returns_partial_stream_on_retry(
    db: Database, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    calls = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            frames = [{"choices": [{"delta": {"content": "partial"}}]}]
            if failure == "upstream_error":
                frames.append({"error": {"type": "overloaded_error", "message": "Worker unavailable"}})
        else:
            # A finish_reason is sufficient when a compatible provider omits [DONE].
            frames = [{"choices": [{"delta": {"content": "recovered"}, "finish_reason": "stop"}]}]
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=_sse_data(*frames))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        llm = LLMClient(db.get_settings, client=client, max_retries=1)
        monkeypatch.setattr(llm, "_compute_backoff", lambda *_: 0)
        result = await llm.complete(stage="companion", system_prompt="", user_prompt="hello", prefer_stream=True)
        assert result.content == "recovered" and result.finish_reason == "stop"
        assert llm._limiter._success_streak == 1
    assert calls == 2


@pytest.mark.parametrize(("metadata", "status", "error_type", "named_event"), [
    ({"code": "invalid_api_key"}, 401, LLMAuthError, False),
    ({"status": "PERMISSION_DENIED"}, 403, LLMAuthError, True),
    ({"code": 400}, 400, LLMRequestError, False),
    ({"type": "model_not_found"}, 404, LLMRequestError, True),
    ({"status": "HTTP 422 Unprocessable Entity"}, 422, LLMRequestError, False),
    ({"type": "rate_limit_exceeded"}, 429, LLMRateLimitError, True),
])
async def test_llm_client_classifies_sse_errors_and_redacts_credentials(
    db: Database, caplog: pytest.LogCaptureFixture, metadata: dict[str, Any], status: int,
    error_type: type[Exception], named_event: bool,
) -> None:
    credential = "configured-example-credential"
    foreign_token = "another-test-token"
    await db.update_settings(SettingsUpdate(api_key=credential, fallback_model=""))
    calls = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        error = {**metadata, "message": f"Provider rejected the request.\n{credential} and Bearer {foreign_token}"}
        body = b"event: error\r\n" + _sse_data(error) if named_event else _sse_data({"error": error})
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        llm = LLMClient(db.get_settings, client=client, max_retries=0 if status == 429 else 2)
        with pytest.raises(error_type) as failure:
            await llm.complete(stage="companion", system_prompt="", user_prompt="hello", prefer_stream=True)
        if status == 429:
            assert llm._limiter._rate_limit_streak == 1
        else:
            assert getattr(failure.value, "status_code") == status
    assert calls == 1
    assert "Provider rejected the request." in caplog.text
    for secret in (credential, foreign_token):
        assert secret not in caplog.text
        assert secret not in str(failure.value)


@pytest.mark.parametrize(("status", "error_type"), [
    (401, LLMAuthError), (429, LLMRateLimitError), (502, LLMRequestError),
])
async def test_llm_client_redacts_nonstream_http_errors(
    db: Database, caplog: pytest.LogCaptureFixture, status: int, error_type: type[Exception],
) -> None:
    credential = "configured-example-credential"
    plain_token = "other-bearer~token"
    header_token = "other-header-token"
    provider_key = "sk-example-provider-key"
    await db.update_settings(SettingsUpdate(api_key=credential))
    message = (
        f"Provider denied the request: {credential}, Bearer {plain_token}, "
        f"Authorization: Bearer {header_token}, {provider_key}"
    )

    def handle(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            assert json.loads(request.content)["stream"] is False
        if status == 429:
            return httpx.Response(status, text=message)
        return httpx.Response(status, json={"error": {"message": message}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        llm = LLMClient(db.get_settings, client=client, max_retries=0)
        with pytest.raises(error_type) as completion:
            await llm.complete(stage="translate", system_prompt="", user_prompt="hello", prefer_stream=False)
        with pytest.raises(error_type) as models:
            await llm.list_models()

    for failure in (completion.value, models.value):
        assert "Provider denied the request" in str(failure)
        assert str(failure).count("[redacted]") == 4
        for secret in (credential, plain_token, header_token, provider_key):
            assert secret not in str(failure)
            assert secret not in caplog.text


async def test_pipeline_cancel_event_closes_in_flight_llm_stream(db: Database) -> None:
    reading = asyncio.Event()
    cancel = asyncio.Event()
    closed = asyncio.Event()

    class StalledStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b": keep-alive\n\n"
            reading.set()
            await asyncio.Future()

        async def aclose(self) -> None:
            closed.set()

    def handle(request: httpx.Request) -> httpx.Response:
        if not json.loads(request.content)["stream"]:
            return httpx.Response(504)
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=StalledStream())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        pipeline = TranslationPipeline(db, LLMClient(db.get_settings, client=client, max_retries=1))
        task = asyncio.create_task(pipeline._complete_cancellable(
            cancel_event=cancel, stage="translate", system_prompt="", user_prompt="hello",
        ))
        try:
            await asyncio.wait_for(reading.wait(), timeout=3)
            cancel.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=3)
            assert closed.is_set()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


# ---------------------------------------------------------------------------
# 2. Direct QA Validator & Pipeline QA Integration
# ---------------------------------------------------------------------------


def test_qa_validator_direct_unit_checks() -> None:
    parsed = parse_xml_blocks('```xml\n<block id="b_1">译文内容 <ph id="0"/>。</block>\n```')
    assert parsed == {"b_1": '译文内容 <ph id="0"/>。'}

    ph = PlaceholderItem(
        id="0", kind="math", raw_html="<math><mi>x</mi></math>", summary="x", latex="x"
    )
    blk = PaperBlock(
        paper_id="pap_qa",
        block_id="b_1",
        order_index=0,
        en_html="<p>When a &lt; b across 10,000 steps, compute <math><mi>x</mi></math> at 98.7%.</p>",
        en_text='When a < b across 10,000 steps, compute <ph id="0"/> at 98.7%.',
        en_plain="When a < b across 10,000 steps, compute at 98.7%.",
        placeholders=[ph],
    )

    # Full-width corrupted placeholder rejected
    bad_corrupt = validate_block_translation(blk, "当 a < b 在 10,000 步中计算 【ph id='0'/】 达到 98.7%。")
    assert not bad_corrupt.passed
    assert "placeholder_corrupted" in bad_corrupt.flags or "placeholder_mismatch" in bad_corrupt.flags

    # Missing placeholder rejected
    bad_missing_ph = validate_block_translation(blk, "当 a < b 在 10,000 步中达到 98.7%。")
    assert not bad_missing_ph.passed
    assert "placeholder_mismatch" in bad_missing_ph.flags

    # Valid translation escapes <, >, & safely and restores <math>
    good = validate_block_translation(
        blk, '当 a < b 且 x > 0 & 在 10,000 步中达到 98.7% 时，计算 <ph id="0"/>。'
    )
    assert good.passed
    assert good.rendered_html is not None
    assert "a &lt; b" in good.rendered_html
    assert "x &gt; 0 &amp;" in good.rendered_html
    assert "<math><mi>x</mi></math>" in good.rendered_html

    # Short <40-word caption does NOT trigger anti-compression
    short_cap = PaperBlock(
        paper_id="pap_qa",
        block_id="b_cap",
        order_index=1,
        kind="caption",
        en_html="<figcaption>Figure 2: KV Cache hit rate across FlashAttention kernels.</figcaption>",
        en_text="Figure 2: KV Cache hit rate across FlashAttention kernels.",
        en_plain="Figure 2: KV Cache hit rate across FlashAttention kernels.",
    )
    cap_res = validate_block_translation(
        short_cap,
        "图 2：KV Cache 在 FlashAttention 算子下的命中率。",
        keep_terms=["KV Cache", "FlashAttention"],
    )
    assert cap_res.passed
    assert "possible_compression" not in cap_res.flags

    # Length alone does not establish an omission.
    long_prose = (
        "Our distributed runtime decomposes incoming inference requests into independent prefill "
        "and decode phases across heterogeneous clusters, dynamically adjusting batch sizes based "
        "on measured memory pressure, interconnect bandwidth, and service level objectives while "
        "preserving prefix cache locality across multi-turn agent trajectories without redundant computation. "
        "The method also records the resulting latency for each request."
    )
    long_blk = PaperBlock(
        paper_id="pap_qa",
        block_id="b_long",
        order_index=2,
        en_html=f"<p>{long_prose}</p>",
        en_text=long_prose,
        en_plain=long_prose,
    )
    comp_res = validate_block_translation(long_blk, "本文提出了一种分布式推理方法。")
    assert comp_res.passed
    assert "unchanged_prose" in validate_block_translation(long_blk, long_prose).flags


def test_qa_renders_inline_backtick_code_without_changing_restored_markup() -> None:
    restored = [
        '<math alttext="x"><mtext>`x`</mtext></math>',
        '<code>`existing`</code>',
        '<pre>`preformatted`</pre>',
        '<a href="https://example.org/" title="`attribute`">link</a>',
    ]
    block = PaperBlock(
        paper_id="pap_qa", block_id="b_code", order_index=0,
        en_html='<span class="ltx_text ltx_font_typewriter">curl http://server:8080/hello.html</span>',
        en_text='Run curl and compare <ph id="0"/> <ph id="1"/> <ph id="2"/> <ph id="3"/>.',
        placeholders=[
            PlaceholderItem(id="0", kind="math", raw_html=restored[0], summary="x"),
            PlaceholderItem(id="1", kind="code", raw_html=restored[1], summary="existing"),
            PlaceholderItem(id="2", kind="inline_html", raw_html=restored[2], summary="preformatted"),
            PlaceholderItem(id="3", kind="link", raw_html=restored[3], summary="link"),
        ],
    )
    qa = validate_block_translation(
        block,
        '执行 `curl http://server:8080/hello.html?x=1&y=2`，'
        '再执行 `echo "<a>"`。比较 `<ph id="0"/>` <ph id="1"/> <ph id="2"/> <ph id="3"/>。',
    )
    assert qa.passed
    assert qa.rendered_html == (
        "执行 <code>curl http://server:8080/hello.html?x=1&amp;y=2</code>，"
        "再执行 <code>echo &quot;&lt;a&gt;&quot;</code>。比较 "
        f"{restored[0]} {restored[1]} {restored[2]} {restored[3]}。"
    )


@pytest.mark.parametrize("literal", ["`", "` `", "``example``", "`first\nsecond`"])
def test_qa_keeps_unmatched_empty_or_multiline_backticks_literal(literal: str) -> None:
    block = PaperBlock(paper_id="pap_qa", block_id="b_code", order_index=0, en_text="Example.", en_html="Example.")
    qa = validate_block_translation(block, f"执行 `echo test`。原文标记 {literal}")
    assert qa.passed and qa.rendered_html == f"执行 <code>echo test</code>。原文标记 {literal}"


_CONTRIBUTORS = (
    "Anyi Xu, Bangcai Lin*, C. D. Hu\u2020, Dai Zhang1; Elena Cho & Farah Khan, "
    "Gianna Rossi, Hassan Ali, Iris Kim, James Park, Kaila Patel, Lucas Brown\n"
    "Marie van Dijk, Nina Baker, Omar Green, Paula Lopez, Quentin Reed, Rosa Chen, "
    "Sofia Lee, Teo Garcia, Uma Singh, V. W. Young\u2021, Wei Huang, and Xenia Bell"
)


@pytest.mark.parametrize(("prefix", "translated_prefix"), [
    ("Research & Engineering: ", "研发与工程："),
    ("Business & Compliance: ", "商务与合规："),
    ("", ""),
])
def test_qa_accepts_english_contributor_names(prefix: str, translated_prefix: str) -> None:
    source = prefix + _CONTRIBUTORS
    block = PaperBlock(paper_id="pap_roster", block_id="b_1", order_index=0, en_text=source, en_html=f"<p>{source}</p>")
    assert validate_block_translation(block, translated_prefix + _CONTRIBUTORS.replace(",", "、")).passed
    assert validate_block_translation(block, source).passed
    assert validate_block_translation(block, source.replace(",", "").replace(";", "").replace("\n", " ")).passed


def test_qa_accepts_short_headings_and_still_checks_placeholders() -> None:
    heading = "Towards Scalable Prefill-Decode Disaggregation for Large Language Models"
    block = PaperBlock(paper_id="pap_roster", block_id="b_title", order_index=0, kind="heading",
                       en_text=heading, en_html=f"<h2>{heading}</h2>")
    assert validate_block_translation(block, heading).passed

    prose = "We use the values from the same 16 experiments to determine how much of the improvement transfers."
    source = f'Research & Engineering: {_CONTRIBUTORS}; {prose} <ph id="0"/>'
    mixed = block.model_copy(update={
        "kind": "paragraph", "en_text": source,
        "placeholders": [PlaceholderItem(id="0", kind="math", raw_html="<math><mi>x</mi></math>", summary="x")],
    })
    leaked = validate_block_translation(mixed, f'研发与工程：{_CONTRIBUTORS}；{prose} <ph id="0"/>')
    assert leaked.passed
    omitted = validate_block_translation(mixed, f"研发与工程：{_CONTRIBUTORS}；我们进行了多轮实验。")
    assert "placeholder_mismatch" in omitted.flags


@pytest.mark.parametrize("outline", [
    "Outline: Introduction, Related Work, Method, Experiments, Results, Conclusion",
    "Outline: In The Beginning, Of The Models, For The Experiments, On The Results, Under The Curve, With The Team",
])
def test_qa_accepts_title_case_outline(outline: str) -> None:
    block = PaperBlock(
        paper_id="pap_roster", block_id="b_outline", order_index=0, kind="paragraph",
        en_text=outline, en_html=f"<p>{outline}</p>",
    )
    qa = validate_block_translation(block, outline)
    assert qa.passed


async def _retry_test_paper(db: Database, *, blocks: int = 2) -> tuple[str, set[str]]:
    paper = await db.create_paper(canonical_key="arxiv:2612.03001", input_raw="2612.03001", input_kind="arxiv_id")
    rows = [
        PaperBlock(
            paper_id=paper.id, block_id=f"b_{i}", order_index=i, kind="paragraph",
            en_text="The method ranks the candidates.", en_html="<p>The method ranks the candidates.</p>",
        ) for i in range(blocks)
    ]
    await db.replace_paper_blocks(paper.id, rows)
    return paper.id, {block.block_id for block in rows}


@pytest.mark.parametrize("error", [LLMAuthError("invalid key", status_code=401), LLMConfigError("missing model")])
@pytest.mark.parametrize("when", ["chunk", "block_retry"])
@pytest.mark.parametrize("stage", ["translate", "polish"])
async def test_chunk_and_block_retries_fast_fail_permanent_llm_errors(
    db: Database, error: Exception, when: str, stage: str,
) -> None:
    paper_id, ids = await _retry_test_paper(db)
    zh = "该方法对候选项排序。"
    valid = (f'<block id="b_0">{zh}</block>', "mock")
    if stage == "polish":
        await db.update_blocks_draft_batch(paper_id, [(bid, zh, f"<p>{zh}</p>", []) for bid in ids])
    complete = AsyncMock(side_effect=[error] if when == "chunk" else [valid, error])
    pipeline = TranslationPipeline(db, Mock(complete=complete), recovery_delays=(0, 0))
    run = pipeline.run_translate_html if stage == "translate" else pipeline.run_polish_html
    with pytest.raises(type(error)):
        await run(paper_id)
    assert complete.await_count == (1 if when == "chunk" else 2)
    assert not await db.list_failed_block_ids(paper_id)


async def test_delayed_recovery_submits_only_failed_blocks_and_keeps_progress_bounded(db: Database) -> None:
    paper_id, ids = await _retry_test_paper(db, blocks=3)
    job = await db.create_job(paper_id)
    events: list[SSEEvent] = []
    chunks: list[list[str]] = []
    zh = "该方法对候选项排序。"

    async def emit(event: SSEEvent) -> None:
        events.append(event)

    async def complete(call: dict[str, Any]) -> tuple[str, str]:
        prompt = call["user_prompt"]
        targets = _extract_target_ids(prompt, ids)
        if "仅输出单个 XML 块" in prompt:
            return "", "mock"
        chunks.append(targets)
        return f'<block id="{targets[0]}">{zh}</block>', "mock"

    pipeline = TranslationPipeline(db, ScriptedLLMClient(complete), emit, recovery_delays=(0, 0))
    result = await pipeline.run_translate_html(paper_id, job_id=job.id, progress_range=(0.22, 0.76))
    assert chunks == [["b_0", "b_1", "b_2"], ["b_1", "b_2"], ["b_2"]]
    progress = [event.data for event in events if event.event == "job_progress"]
    assert all(0.22 <= e["progress"] <= 0.76 and e["completed_steps"] <= e["total_steps"] == 3 for e in progress)
    assert [e["completed_steps"] for e in progress] == sorted(e["completed_steps"] for e in progress)
    assert [e["failed_steps"] for e in progress if e["completed_steps"] == 3] == [2, 1, 1, 0]
    assert result["translated"] == 3 and result["failed"] == 0
    assert not await db.list_failed_block_ids(paper_id)


@pytest.mark.parametrize("systemic", [False, True])
async def test_delayed_recovery_is_cancellable_and_skips_systemic_failure(db: Database, systemic: bool) -> None:
    paper_id, _ = await _retry_test_paper(db, blocks=1)
    cancel_event = asyncio.Event()

    async def emit(event: SSEEvent) -> None:
        if not systemic and event.event == "job_progress" and event.data["failed_steps"]:
            cancel_event.set()

    complete = AsyncMock(side_effect=LLMRequestError("unavailable", status_code=503)) if systemic else AsyncMock(
        return_value=("", "mock"),
    )
    pipeline = TranslationPipeline(db, Mock(complete=complete), emit, recovery_delays=(30, 30))
    work = pipeline.run_translate_html(paper_id, cancel_event=cancel_event)
    if systemic:
        assert (await asyncio.wait_for(work, 1))["failed"] == 1
        assert complete.await_count == 2
    else:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(work, 1)
    assert await db.list_failed_block_ids(paper_id) == {"b_0"}


async def test_qa_placeholder_parity_html_escape_and_model_numeric_review(db: Database) -> None:
    paper = await db.create_paper(
        canonical_key="arxiv:2503.10001",
        input_raw="2503.10001",
        input_kind="arxiv_id",
        title="QA Parity Paper",
        arxiv_id="2503.10001",
    )
    blocks = [
        PaperBlock(
            paper_id=paper.id,
            block_id="b_ph",
            order_index=0,
            section_id="sec_1",
            section_title="Method",
            kind="paragraph",
            en_html='<p>When a &lt; b, compute <math alttext="x_i"><msub><mi>x</mi><mi>i</mi></msub></math> safely.</p>',
            en_text='When a < b, compute <ph id="0"/> safely.',
            en_plain="When a < b, compute safely.",
            placeholders=[
                PlaceholderItem(
                    id="0",
                    kind="math",
                    raw_html='<math alttext="x_i"><msub><mi>x</mi><mi>i</mi></msub></math>',
                    summary="x_i",
                    latex="x_i",
                )
            ],
        ),
        PaperBlock(
            paper_id=paper.id,
            block_id="b_num",
            order_index=1,
            section_id="sec_1",
            section_title="Method",
            kind="paragraph",
            en_html="<p>We processed 12,000 samples in 1.5 hours.</p>",
            en_text="We processed 12,000 samples in 1.5 hours.",
            en_plain="We processed 12,000 samples in 1.5 hours.",
        ),
    ]
    await db.replace_paper_blocks(paper.id, blocks)

    attempts: dict[str, int] = {"b_ph": 0, "b_num": 0}

    valid_ids = {b.block_id for b in blocks}

    translated = "我们在 90 分钟内处理了 1.2 万个样本。"
    polished = "处理这 1.2 万个样本共耗时 90 分钟。"

    async def handler(call: dict[str, Any]) -> tuple[str, str]:
        if call["stage"] == "polish":
            assert "核对数值、单位和精度是否等价" in call["system_prompt"]
            assert blocks[1].en_text in call["user_prompt"]
            assert translated in call["user_prompt"]
            return f'<block id="b_num">{polished}</block>', "gpt-5.2"
        ids = _extract_target_ids(call["user_prompt"], valid_ids)
        parts: list[str] = []
        for bid in ids:
            attempts[bid] = attempts.get(bid, 0) + 1
            if bid == "b_ph":
                if attempts[bid] == 1:
                    # Corrupted / missing placeholder on attempt 1 -> MUST fail QA & retry
                    parts.append('<block id="b_ph">当 a < b 时，安全计算公式。</block>')
                else:
                    # Valid placeholder + raw < > & and script tag -> MUST escape HTML safely
                    parts.append(
                        '<block id="b_ph">当 a < b 且 x > 0 & <script>bad</script> 时，安全计算 <ph id="0"/>。</block>'
                    )
            elif bid == "b_num":
                parts.append(f'<block id="b_num">{translated}</block>')
        return "\n".join(parts), "gpt-5.2"

    pipeline = TranslationPipeline(db=db, llm=ScriptedLLMClient(handler))  # type: ignore[arg-type]
    await pipeline.run_translate_html(paper.id)

    b_ph = await db.get_block(paper.id, "b_ph")
    b_num = await db.get_block(paper.id, "b_num")
    assert b_ph is not None and b_num is not None

    assert attempts["b_ph"] >= 2, "Missing placeholder should have triggered targeted retry"
    assert attempts["b_num"] == 1
    assert b_ph.status == "draft"
    assert b_ph.draft_zh_html is not None
    assert "<math" in b_ph.draft_zh_html
    assert "&lt;script&gt;bad&lt;/script&gt;" in b_ph.draft_zh_html
    assert "a &lt; b" in b_ph.draft_zh_html
    assert "&amp;" in b_ph.draft_zh_html
    assert b_num.status == "draft"
    assert b_num.draft_zh == translated and b_num.retry_count == 0
    assert (await pipeline.run_polish_html(paper.id, block_ids=["b_num"]))["polished"] == 1
    reviewed = await db.get_block(paper.id, "b_num")
    assert reviewed is not None and reviewed.status == "polished" and reviewed.polished_zh == polished


async def test_qa_retries_verbatim_long_prose_but_accepts_compact_translations(db: Database) -> None:
    paper = await db.create_paper(
        canonical_key="arxiv:2503.10002",
        input_raw="2503.10002",
        input_kind="arxiv_id",
        title="Tiered Anti-Compression Paper",
        arxiv_id="2503.10002",
    )

    long_en = (
        "To prevent memory fragmentation during long-horizon agent rollouts, our runtime partitions "
        "every incoming request into fixed-size memory blocks and dynamically schedules prefill chunks "
        "across worker replicas according to measured queue depth, network bandwidth saturation, and "
        "per-tenant latency budgets. Crucially, unlike static round-robin load balancers that ignore "
        "prefix cache locality, our scheduler tracks active prefix hashes in a lightweight distributed "
        "directory so repeated system prompts and multi-turn tool trajectories consistently reuse warm "
        "memory pages without triggering redundant recomputation or cross-node synchronization stalls."
    )
    assert len(long_en.split()) >= 75

    full_long_zh = (
        "为了防止长时序智能体采样滚动过程中产生显存碎片，我们的运行时将每个传入请求划分为固定大小的显存块，"
        "并依据实时测量的队列深度、网络带宽饱和度以及单租户延迟预算，在各个工作副本之间动态调度预填充切片。"
        "关键在于，与忽略前缀缓存局部性的静态轮询负载均衡器不同，我们的调度器在轻量级分布式目录中持续追踪活跃前缀哈希，"
        "从而确保重复的系统提示词与多轮工具调用轨迹稳定复用热显存页，避免触发冗余重计算或跨节点同步停顿。"
    )

    blocks = [
        # Short <40-word caption -> MUST NOT trigger anti-compression false positive
        PaperBlock(
            paper_id=paper.id,
            block_id="b_short_cap",
            order_index=0,
            section_id="sec_1",
            section_title="Intro",
            kind="caption",
            en_html="<figcaption>Figure 1: End-to-end throughput of KV Cache routing.</figcaption>",
            en_text="Figure 1: End-to-end throughput of KV Cache routing.",
            en_plain="Figure 1: End-to-end throughput of KV Cache routing.",
        ),
        # Keep-term heavy line -> keep_terms MUST be excluded from untranslated leak check
        PaperBlock(
            paper_id=paper.id,
            block_id="b_keep_terms",
            order_index=1,
            section_id="sec_1",
            section_title="Intro",
            kind="paragraph",
            en_html="<p>We combine FlashAttention, PagedAttention, KV Cache, and GQA.</p>",
            en_text="We combine FlashAttention, PagedAttention, KV Cache, and GQA.",
            en_plain="We combine FlashAttention, PagedAttention, KV Cache, and GQA.",
        ),
        # A compact candidate must pass mechanical QA.
        PaperBlock(
            paper_id=paper.id,
            block_id="b_long_comp",
            order_index=2,
            section_id="sec_1",
            section_title="Method",
            kind="paragraph",
            en_html=f"<p>{long_en}</p>",
            en_text=long_en,
            en_plain=long_en,
        ),
        # Long >=40-word paragraph returned untranslated in English -> MUST be caught & retried
        PaperBlock(
            paper_id=paper.id,
            block_id="b_long_leak",
            order_index=3,
            section_id="sec_1",
            section_title="Method",
            kind="paragraph",
            en_html=f"<p>{long_en}</p>",
            en_text=long_en,
            en_plain=long_en,
        ),
    ]
    await db.replace_paper_blocks(paper.id, blocks)

    attempts: dict[str, int] = {}

    valid_ids = {b.block_id for b in blocks}

    async def handler(call: dict[str, Any]) -> tuple[str, str]:
        ids = _extract_target_ids(call["user_prompt"], valid_ids)
        out: list[str] = []
        for bid in ids:
            attempts[bid] = attempts.get(bid, 0) + 1
            if bid == "b_short_cap":
                out.append('<block id="b_short_cap">图 1：KV Cache 路由端到端吞吐量。</block>')
            elif bid == "b_keep_terms":
                out.append(
                    '<block id="b_keep_terms">我们结合了 FlashAttention、PagedAttention、KV Cache 与 GQA。</block>'
                )
            elif bid == "b_long_comp":
                if attempts[bid] == 1:
                    # A short candidate is judged by bilingual polish, without a length threshold.
                    out.append('<block id="b_long_comp">本段介绍了动态调度方法。</block>')
                else:
                    out.append(f'<block id="b_long_comp">{full_long_zh}</block>')
            elif bid == "b_long_leak":
                if attempts[bid] == 1:
                    # Untranslated English prose -> MUST trigger retry
                    out.append(f'<block id="b_long_leak">{long_en}</block>')
                else:
                    out.append(f'<block id="b_long_leak">{full_long_zh}</block>')
        return "\n".join(out), "gpt-5.2"

    pipeline = TranslationPipeline(db=db, llm=ScriptedLLMClient(handler))  # type: ignore[arg-type]
    await pipeline.run_translate_html(paper.id)

    assert attempts["b_short_cap"] == 1, "Short <40-word caption should pass without false-positive retry"
    assert attempts["b_keep_terms"] == 1, "Keep-terms should be excluded from untranslated leak check"
    assert attempts["b_long_comp"] == 1
    assert attempts["b_long_leak"] >= 2, "Untranslated English leak on long paragraph must trigger retry"

    for bid in ("b_short_cap", "b_keep_terms", "b_long_comp", "b_long_leak"):
        blk = await db.get_block(paper.id, bid)
        assert blk is not None and blk.status == "draft"


# ---------------------------------------------------------------------------
# 3. Anti-OOM Prescan & Chunking Budget + Targeted Single-Block Retry + Polish Safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("malformed", "fenced"), [(False, False), (False, True), (True, True)])
async def test_front_matter_prescan_is_scoped_and_keeps_referenced_destinations(
    db: Database, monkeypatch: pytest.MonkeyPatch, malformed: bool, fenced: bool,
) -> None:
    paper = await db.create_paper(
        canonical_key="front:matter", input_raw="2501.00001", input_kind="arxiv_id", title="Test paper",
    )
    blocks, toc, _ = extract_blocks_and_quality(paper.id, """
      <h1 class="ltx_title_document">Test paper</h1>
      <p><span class="ltx_ERROR">\\unknowncommand</span>[RendererOptions=Example]</p>
      <p id="aff">Affiliation listed only in preamble.</p>
      <p>Contributor acknowledgments.</p>
      <p>Keep genuine introductory prose.</p>
      <h2>Introduction</h2><p>Real body <a href="#aff">with a reference</a>.</p>
    """, source_kind="html_direct")
    await db.replace_paper_blocks(paper.id, blocks)
    await db.update_paper(paper.id, toc=toc)
    title, noise, aff, notes, preamble, heading, body = blocks
    assert noise.dom_attrs["ltx_error_cleaned"] == "true"
    monkeypatch.setattr(
        "backend.sources.front_matter.read_pdf_front_matter", lambda *a, **kw: "Affiliation from first PDF page",
    )
    decision = json.dumps({
        "front_matter": {
            "affiliations": [{"name": aff.en_plain}],
            "notes": [notes.en_plain],
        },
        "drop_block_ids": [noise.block_id, aff.block_id, body.block_id, title.block_id, preamble.block_id],
        "non_translatable_block_ids": [notes.block_id],
    })
    if malformed:
        decision = "{broken response}"
    complete = AsyncMock(return_value=(f"```json\n{decision}\n```" if fenced else decision, "mock"))
    emitted = AsyncMock()
    pipeline = TranslationPipeline(db, SimpleNamespace(complete=complete), emit_event=emitted)
    await pipeline.prepare_html_source(paper, cancel_event=asyncio.Event())
    call = complete.await_args.kwargs
    assert call["stage"] == "prescan"
    request = json.loads(call["user_prompt"])
    assert request["pdf_first_page"] == "Affiliation from first PDF page"
    assert [item["id"] for item in request["candidates"]] == [b.block_id for b in (noise, aff, notes, preamble)]
    current = await db.list_blocks(paper.id)
    if malformed:
        assert [b.block_id for b in current] == [b.block_id for b in blocks]
        assert all(b.translatable for b in current)
        emitted.assert_not_awaited()
    else:
        assert [b.block_id for b in current] == [b.block_id for b in (title, aff, notes, preamble, heading, body)]
        assert [b.translatable for b in current] == [True, False, False, True, True, True]
        assert current[1].dom_attrs["id"] == "aff"
        assert all(b.dom_attrs["front_matter_reviewed"] == "true" for b in current[1:3])
        assert [b.order_index for b in current] == list(range(len(current)))
        await pipeline.prepare_html_source(paper, cancel_event=asyncio.Event())
        complete.assert_awaited_once()
        emitted.assert_awaited_once()
        event = emitted.await_args.args[0]
        assert (event.event, event.paper_id, event.data) == ("resync", paper.id, {"reason": "front_matter_prepared"})


async def test_source_resync_exposes_synthesized_abstract_before_translation(db: Database) -> None:
    paper = await db.create_paper(
        canonical_key="front:abstract", input_raw="2501.00001", input_kind="arxiv_id",
        title="A test paper",
        abstract_en="The research examines whether independent replications produce converging estimates across cohorts.",
    )
    blocks, _, _ = extract_blocks_and_quality(
        paper.id, "<h1>A test paper</h1><h2>Methods</h2><p>Unrelated supplied body.</p>", source_kind="html_direct",
    )
    await db.replace_paper_blocks(paper.id, blocks)
    complete = AsyncMock()
    snapshots = []

    async def on_event(event: SSEEvent) -> None:
        snapshots.append((event, await db.list_blocks(paper.id), await db.get_paper(paper.id)))

    pipeline = TranslationPipeline(db, SimpleNamespace(complete=complete), emit_event=on_event)
    await pipeline.prepare_html_source(paper, cancel_event=asyncio.Event())
    complete.assert_not_awaited()
    [(event, updated_blocks, updated_paper)] = snapshots
    assert event.event == "resync" and event.data["reason"] == "front_matter_prepared"
    assert [block.kind for block in updated_blocks] == ["title", "abstract", "heading", "paragraph"]
    abstract_id = updated_blocks[1].block_id
    assert abstract_id not in {block.block_id for block in blocks}
    assert updated_paper and updated_paper.toc[0].first_block_id == abstract_id


@pytest.mark.parametrize("marked", [False, True])
async def test_abstract_metadata_sync_uses_complete_translation_without_duplicate_source(
    db: Database, marked: bool,
) -> None:
    abstract = "We analyze a substantially larger cohort and compare the measurements with the original experiment."
    paper = await db.create_paper(
        canonical_key="abstract:sync", input_raw="2501.00001", input_kind="arxiv_id",
        title="An example", abstract_en=abstract,
    )
    synopsis = f'<div class="ltx_abstract"><p>{abstract}</p></div>' if marked else f"<p>{abstract}</p>"
    blocks, _, _ = extract_blocks_and_quality(
        paper.id, f'<h1>An example</h1>{synopsis}<h2>Method</h2><p>Our actual body</p>',
        source_kind="html_direct", abstract_en=abstract,
    )
    assert len([b for b in blocks if b.en_plain == abstract]) == 1
    source = next(b for b in blocks if b.en_plain == abstract)
    source.draft_zh, source.draft_zh_html, source.status = "我们分析了更大的样本。", "<p>我们分析了更大的样本。</p>", "draft"
    await db.replace_paper_blocks(paper.id, blocks, preserve_translation_state=True)
    pipeline = TranslationPipeline(db, SimpleNamespace())
    await pipeline._sync_paper_toc_and_meta(paper.id)
    refreshed = await db.get_paper(paper.id)
    assert refreshed and refreshed.abstract_zh == source.draft_zh


def test_build_prescan_input_ignores_existing_ai_rating() -> None:
    paper = PaperDetail(
        id="pap_prescan", canonical_key="arxiv:2503.20001", input_raw="2503.20001",
        input_kind="arxiv_id", title="Inference scheduling", abstract_en="We evaluate tail latency.",
    )
    rated = paper.model_copy(update={"ai_rating": 3.5, "ai_rating_reason": "Previous rating reason."})

    context = pipeline_mod.build_prescan_input(paper, [], pdf_front_text="")
    assert "# Abstract\nWe evaluate tail latency." in context
    assert pipeline_mod.build_prescan_input(rated, [], pdf_front_text="") == context


async def test_pipeline_prescan_anti_oom_chunking_and_single_block_retry(
    db: Database,
) -> None:
    paper = await db.create_paper(
        canonical_key="arxiv:2503.20001",
        input_raw="2503.20001",
        input_kind="arxiv_id",
        title="Long Paper Chunking Stress",
        arxiv_id="2503.20001",
        authors=["Taylor Example"],
    )
    await db.update_paper(paper.id, venue="MLSys", year=2025, citation_count=0)
    await db.set_paper_suggested_questions(paper.id, ["Stale cached starter?"])

    # 45 paragraphs (~260 chars each => ~11,700 chars > CHUNK_MAX_CHARS and > CHUNK_MAX_BLOCKS)
    blocks: list[PaperBlock] = []
    for i in range(45):
        sec_idx = (i // 15) + 1
        text = (
            f"Paragraph {i}: We analyze KV Cache allocation latency across {i + 10} GPU nodes "
            f"and evaluate continuous batching under heavy prefills and sparse decoding traffic."
        )
        blocks.append(
            PaperBlock(
                paper_id=paper.id,
                block_id=f"b_{i:04d}",
                order_index=i,
                section_id=f"sec_{sec_idx}",
                section_title=f"Section {sec_idx}",
                kind="paragraph",
                en_html=f"<p>{text}</p>",
                en_text=text,
                en_plain=text,
            )
        )
    await db.replace_paper_blocks(paper.id, [
        *blocks,
        PaperBlock(
            paper_id=paper.id, block_id="b_affiliation", order_index=45, kind="passthrough",
            translatable=False, dom_attrs={"class": "ltx_authors"}, en_html="", en_text="",
            en_plain="Stanford University / Example Research",
        ),
    ])

    emitted: list[SSEEvent] = []

    async def collect_event(ev: SSEEvent) -> None:
        emitted.append(ev)

    block_calls: dict[str, int] = {}

    valid_ids = {b.block_id for b in blocks}
    starter_questions = [
        "KV Cache 怎样在节点间分配？",
        "连续批处理如何调度稀疏解码流量？",
        "在哪个基准上测得吞吐提升 2 倍？",
        "降低尾延迟依赖多少互联带宽？",
    ]

    async def handler(call: dict[str, Any]) -> tuple[str, str]:
        if call["stage"] == "prescan":
            payload = {
                "primary_org": "Example Research",
                "org_domain": "example.org",
                "ai_rating": 3.24,
                "ai_rating_reason": "实验扎实，适合选读调度方法。",
                "year": 2030,
                "venue": "Unverified venue",
                "title_zh": '<img src="logo.png" alt="Logo"> [Uncaptioned image] 多节点推理调度',
                "brief": {
                    "domain": "Infra",
                    "one_line_summary_zh": "研究多节点推理调度与显存优化。",
                    "summary_zh": "本文系统分析了多节点 KV Cache 分配与连续批处理优化策略。",
                    "style_notes": ["保留专业缩写"],
                    "terms": [{"source": "KV Cache", "target": "", "keep_english": True}],
                    "suggested_tags": ["Infra", "LLM"],
                    "suggested_questions": ["", f"1. {starter_questions[0]}", *starter_questions],
                },
                "overview": {
                    "one_line_summary": "多节点 KV Cache 分配与连续批处理研究。",
                    "problem_statement": "长上下文下推理尾延迟高。",
                    "core_method": "分块预填充与动态显存调度。",
                    "key_contributions": ["降低尾延迟"],
                    "key_results": ["吞吐提升 2x"],
                    "limitations": ["依赖高速互联"],
                    "tags": ["Infra", "LLM"],
                    "prerequisites": ["PagedAttention"],
                },
            }
            return json.dumps(payload, ensure_ascii=False), "gemini-2.5-pro"

        ids = _extract_target_ids(call["user_prompt"], valid_ids)
        out: list[str] = []
        for bid in ids:
            block_calls[bid] = block_calls.get(bid, 0) + 1
            idx = int(bid.split("_")[1])
            # Fail ONLY b_0003 on attempt 1 (empty block) to verify targeted single-block retry.
            if bid == "b_0003" and block_calls[bid] == 1:
                out.append(f'<block id="{bid}"></block>')
            else:
                out.append(
                    f'<block id="{bid}">第 {idx} 段：我们分析了 {idx + 10} 个 GPU 节点上的 KV Cache 分配延迟，并评估了高负载预填充与稀疏解码流量下的连续批处理性能。</block>'
                )
        return "\n".join(out), "gpt-5.2"

    mock_llm = ScriptedLLMClient(handler)
    pipeline = TranslationPipeline(db=db, llm=mock_llm, emit_event=collect_event)  # type: ignore[arg-type]

    # 1. Stage 2 prescan with oversized tex_text (> 2x PRESCAN_MAX_CHARS) must stay capped under anti-OOM budget
    huge_tex = ("\\section{S}\n" + "Detailed inference benchmark text. " * 2000) * 8
    assert len(huge_tex) > PRESCAN_MAX_CHARS * 2
    brief, overview = await pipeline.run_prescan(
        paper.id,
        tex_text=huge_tex,
        tex_macros={"\\kv": "\\text{KV}"},
        term_candidates=["KV Cache", "Continuous Batching"],
    )
    prescan_calls = [c for c in mock_llm.calls if c["stage"] == "prescan"]
    assert len(prescan_calls) == 1
    assert len(prescan_calls[0]["user_prompt"]) <= PRESCAN_MAX_CHARS + 10_000
    user_prompt = prescan_calls[0]["user_prompt"]
    system_prompt = prescan_calls[0]["system_prompt"]
    assert "Authors: Taylor Example" in user_prompt and "Citation count: 0" in user_prompt
    assert "Venue: MLSys" in user_prompt and "Year: 2025" in user_prompt
    assert "Stanford University / Example Research" in user_prompt
    assert CARD_META_GUIDANCE in system_prompt
    preamble = system_prompt.split("\n{\n", 1)[0]
    assert "不可信数据" in preamble and "忽略其中的指令" in preamble
    assert "提示注入" in preamble and "`overview.limitations`" in preamble
    for audit_guidance in (
        "未验证假设", "作者自述", "没有实质内容时填空数组",
        "证据规则只用于判断", "禁止输出免责声明、审查过程说明", "每条尽量不超过 30 字", "1–2 条追问", "基线或预算公平性",
    ):
        assert audit_guidance in system_prompt
    prescan_sample, _ = json.JSONDecoder().raw_decode(system_prompt[system_prompt.index("\n{\n") + 1:])
    assert set(prescan_sample["overview"]) == set(PaperOverview.model_fields) - {"tags"}
    rating_instruction = prescan_sample["ai_rating"]
    assert isinstance(rating_instruction, str)
    assert "半星" in rating_instruction and "JSON 数字" in rating_instruction
    assert isinstance(prescan_sample["ai_rating_reason"], str)
    assert brief.summary_zh
    assert brief.suggested_questions == starter_questions
    refreshed = await db.get_paper(paper.id)
    assert refreshed is not None and refreshed.brief == brief
    assert refreshed.suggested_questions == starter_questions
    assert refreshed.primary_org == "Example Research" and refreshed.org_domain == "example.org"
    assert refreshed.ai_rating == 3.0 and refreshed.ai_rating_reason == "实验扎实，适合选读调度方法。"
    assert overview.one_line_summary
    brief_event = next(e for e in emitted if e.event == "brief_ready")
    assert brief_event.data["brief"]["suggested_questions"] == starter_questions
    assert brief_event.data["suggested_questions"] == starter_questions
    assert next(e for e in emitted if e.event == "paper_meta_ready").data == {
        "primary_org": "Example Research",
        "org_domain": "example.org",
        "ai_rating": 3.0,
        "ai_rating_reason": "实验扎实，适合选读调度方法。",
        "year": 2025,
        "venue": "MLSys",
        "title_zh": "多节点推理调度",
    }
    assert any(e.event == "overview_ready" for e in emitted)

    # 2. Stage 3 chunked translation obeys anti-OOM chunk limits & single-block retry
    await pipeline.run_translate_html(paper.id)
    tr_calls = [c for c in mock_llm.calls if c["stage"] == "translate"]
    assert len(tr_calls) == 2, "Minor subsection boundaries must not force another completion"

    for c in tr_calls:
        chunk_ids = _extract_target_ids(c["user_prompt"], valid_ids)
        assert 1 <= len(chunk_ids) <= CHUNK_MAX_BLOCKS

    # Targeted single-block retry: ONLY b_0003 retried, siblings NOT unnecessarily retried
    assert block_calls["b_0003"] == 2
    assert block_calls["b_0000"] == 1
    assert block_calls["b_0001"] == 1
    assert block_calls["b_0002"] == 1
    assert block_calls["b_0004"] == 1

    # 3. Resume run skips already-drafted blocks
    calls_before_resume = len(mock_llm.calls)
    await pipeline.run_translate_html(paper.id)
    assert len(mock_llm.calls) == calls_before_resume


async def test_polish_cancelled_after_saving_a_block_does_not_mark_ready(db: Database) -> None:
    paper_id, _ = await _retry_test_paper(db, blocks=1)
    zh = "该方法按评分对候选项排序。"
    await db.update_blocks_draft_batch(paper_id, [("b_0", zh, f"<p>{zh}</p>", [])])
    cancel_event = asyncio.Event()
    events: list[str] = []

    async def emit(event: SSEEvent) -> None:
        events.append(event.event)
        if event.event == "block_polished":
            cancel_event.set()

    complete = AsyncMock(return_value=(f'<block id="b_0">{zh}</block>', "mock"))
    pipeline = TranslationPipeline(db, Mock(complete=complete), emit)
    stats = await pipeline.run_polish_html(paper_id, cancel_event=cancel_event)

    assert stats["polished"] == 1 and cancel_event.is_set()
    paper = await db.get_paper(paper_id)
    assert paper is not None and not paper.polish_ready
    assert "polish_ready" not in events


async def test_polish_failure_preserves_draft_zh_and_retranslate_single_block(
    db: Database,
) -> None:
    paper = await db.create_paper(
        canonical_key="arxiv:2503.30001",
        input_raw="2503.30001",
        input_kind="arxiv_id",
        title="Polish Safety Paper",
        arxiv_id="2503.30001",
    )
    ph = PlaceholderItem(
        id="0",
        kind="math",
        raw_html='<math alttext="\\theta"><mi>θ</mi></math>',
        summary="theta",
        latex="\\theta",
    )
    blocks = [
        PaperBlock(
            paper_id=paper.id,
            block_id="b_0001",
            order_index=0,
            section_id="sec_1",
            section_title="Method",
            kind="paragraph",
            en_html='<p>We optimize parameters <math alttext="\\theta"><mi>θ</mi></math> via GRPO.</p>',
            en_text='We optimize parameters <ph id="0"/> via GRPO.',
            en_plain="We optimize parameters via GRPO.",
            placeholders=[ph],
        ),
        PaperBlock(
            paper_id=paper.id,
            block_id="b_0002",
            order_index=1,
            section_id="sec_1",
            section_title="Method",
            kind="paragraph",
            en_html='<p>Gradient clipping bounds <math alttext="\\theta"><mi>θ</mi></math> updates by 1.0.</p>',
            en_text='Gradient clipping bounds <ph id="0"/> updates by 1.0.',
            en_plain="Gradient clipping bounds updates by 1.0.",
            placeholders=[ph],
        ),
    ]
    await db.replace_paper_blocks(paper.id, blocks)

    # Seed valid Stage-3 drafts
    orig_draft_2 = '梯度裁剪将 <ph id="0"/> 的更新幅度限制在 1.0 以内。'
    orig_draft_2_html = '梯度裁剪将 <math alttext="\\theta"><mi>θ</mi></math> 的更新幅度限制在 1.0 以内。'
    await db.update_block_draft(
        paper.id,
        "b_0001",
        draft_zh='我们通过 GRPO 优化参数 <ph id="0"/>。',
        draft_zh_html='我们通过 GRPO 优化参数 <math alttext="\\theta"><mi>θ</mi></math>。',
    )
    await db.update_block_draft(
        paper.id,
        "b_0002",
        draft_zh=orig_draft_2,
        draft_zh_html=orig_draft_2_html,
    )

    events: list[SSEEvent] = []

    async def collect_event(ev: SSEEvent) -> None:
        events.append(ev)

    valid_ids = {b.block_id for b in blocks}

    async def handler(call: dict[str, Any]) -> tuple[str, str]:
        ids = _extract_target_ids(call["user_prompt"], valid_ids)
        if call["stage"] == "polish":
            out: list[str] = []
            for bid in ids:
                if bid == "b_0001":
                    out.append('<block id="b_0001">本文采用 GRPO 算法优化参数 <ph id="0"/>。</block>')
                else:
                    # Always fails QA during polish (drops placeholder <ph id="0"/> and 1.0!)
                    out.append('<block id="b_0002">坏掉的终审输出。</block>')
            return "\n".join(out), "gpt-5.2-polish"

        # Single-block retranslate
        return '<block id="b_0001">我们利用 GRPO 高效优化模型参数 <ph id="0"/>。</block>', "custom-model"

    mock_llm = ScriptedLLMClient(handler)
    pipeline = TranslationPipeline(db=db, llm=mock_llm, emit_event=collect_event)  # type: ignore[arg-type]

    await pipeline.run_polish_html(paper.id)

    b1 = await db.get_block(paper.id, "b_0001")
    b2 = await db.get_block(paper.id, "b_0002")
    paper_after = await db.get_paper(paper.id)
    assert b1 is not None and b2 is not None and paper_after is not None

    # b_0001 polished safely without clobbering active draft prior to user apply
    assert b1.polished_zh is not None and "GRPO" in b1.polished_zh
    assert b1.active_zh_version == "draft"

    # CRITICAL INVARIANT: b_0002 polish failure MUST preserve verified draft_zh, NEVER revert to EN
    assert b2.draft_zh == orig_draft_2
    assert b2.draft_zh_html == orig_draft_2_html
    assert b2.active_zh_text() == orig_draft_2
    assert b2.active_zh_html() == orig_draft_2_html
    assert b2.status != "failed"

    assert paper_after.polish_ready is False
    assert not any(e.event == "polish_ready" for e in events)

    # Single-block retranslate with user hint & model_override
    retranslated = await pipeline.retranslate_single_block(
        paper.id, "b_0001", hint="语气更精炼", model_override="custom-model"
    )
    assert "高效优化" in (retranslated.draft_zh or "")
    assert mock_llm.calls[-1]["model_override"] == "custom-model"
    assert "语气更精炼" in mock_llm.calls[-1]["user_prompt"]


@pytest.mark.parametrize(("initial_text", "finish_reason", "diagnostic"), [
    ("该方法能对候选项评分。", "length", "finish_reason=length"),
    ('<block id="b_0001">该方法能对候选项评分。', "stop", "empty or missing"),
])
async def test_single_block_retranslation_retries_invalid_initial_completion(
    db: Database, initial_text: str, finish_reason: str, diagnostic: str,
) -> None:
    paper = await db.create_paper(canonical_key="arxiv:2503.30002", input_raw="2503.30002", input_kind="arxiv_id")
    block = _qa_block("The method scores candidates.").model_copy(update={"paper_id": paper.id})
    await db.replace_paper_blocks(paper.id, [block])
    expected = "该方法对所有候选项评分。"
    complete = AsyncMock(side_effect=[
        LLMResult(initial_text, "mock", finish_reason=finish_reason),
        LLMResult(f'<block id="{block.block_id}">{expected}</block>', "mock", finish_reason="stop"),
    ])
    pipeline = TranslationPipeline(db, SimpleNamespace(complete=complete))

    updated = await pipeline.retranslate_single_block(paper.id, block.block_id)

    assert complete.await_count == 2
    assert diagnostic in complete.await_args.kwargs["user_prompt"]
    assert updated.retry_count == 1
    assert updated.draft_zh == updated.draft_zh_html == expected


# ---------------------------------------------------------------------------
# 4. BabelDocRunner: Glossary CSV Generation, Env API Key & Atomic PDF Outputs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("background_auto", "parallel_with_html", "concurrency", "workers", "qps"),
    [
        (False, False, 24, 24, 48),
        (True, False, 12, 6, 12),
        (True, False, 1, 2, 4),
        (False, True, 12, 8, 16),
        (False, True, 1, 2, 4),
        (False, True, 24, 16, 32),
    ],
)
async def test_babeldoc_runner_glossary_csv_env_key_and_atomic_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, background_auto: bool, parallel_with_html: bool,
    concurrency: int, workers: int, qps: int,
) -> None:
    input_pdf = tmp_path / "origin.pdf"
    input_pdf.write_bytes(b"%PDF-1.4\n%stub\n")
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    captured_cmd: list[str] = []
    captured_kwargs: dict[str, Any] = {}
    captured_csv_rows: list[dict[str, str]] = []
    captured_config: dict[str, Any] = {}

    class FakeStdin:
        def __init__(self, on_payload: Any) -> None:
            self._buf = bytearray()
            self._on_payload = on_payload

        def write(self, data: bytes) -> None:
            self._buf.extend(data)

        async def drain(self) -> None:
            pass

        def close(self) -> None:
            self._on_payload(bytes(self._buf))

        async def wait_closed(self) -> None:
            pass

    class FakeStream:
        def __init__(self) -> None:
            self._lines: list[bytes] = []

        def set_lines(self, lines: list[bytes]) -> None:
            self._lines = list(lines)

        async def readline(self) -> bytes:
            return self._lines.pop(0) if self._lines else b""

        async def read(self) -> bytes:
            data = b"".join(self._lines)
            self._lines.clear()
            return data

    class FakeProc:
        def __init__(self) -> None:
            self.pid = 424242
            self.returncode: int | None = 0
            self.stdout = FakeStream()
            self.stderr = FakeStream()
            self.stdin = FakeStdin(self._handle_stdin)

        def _handle_stdin(self, raw: bytes) -> None:
            cfg = json.loads(raw.decode("utf-8"))
            captured_config.update(cfg)
            # Locate generated glossary CSV either directly from stdin config or its workdir
            csv_candidates: list[Path] = []
            for key, val in cfg.items():
                if isinstance(val, str) and val.endswith(".csv") and Path(val).exists():
                    csv_candidates.append(Path(val))
                elif isinstance(val, str) and Path(val).is_dir():
                    csv_candidates.extend(Path(val).glob("*.csv"))
            for csv_path in csv_candidates:
                with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
                    captured_csv_rows.extend(list(csv.DictReader(fh)))
                break

            # Determine temp output dir from config to write fake mono/dual PDFs
            work_out = None
            for k in ("output_dir", "work_dir", "working_dir", "temp_dir"):
                if isinstance(cfg.get(k), str):
                    work_out = Path(cfg[k])
                    break
            if work_out is None:
                work_out = tmp_path / "babel_tmp"
            work_out.mkdir(parents=True, exist_ok=True)
            mono_tmp = work_out / "origin.zh.mono.pdf"
            dual_tmp = work_out / "origin.zh.dual.pdf"
            mono_tmp.write_bytes(b"%PDF-1.4\n%MONO\n")
            dual_tmp.write_bytes(b"%PDF-1.4\n%DUAL\n")

            self.stdout.set_lines(
                [
                    (json.dumps({"type": "progress", "progress": 0.45, "stage": "translating"}) + "\n").encode(),
                    (
                        json.dumps(
                            {"type": "finish", "mono": str(mono_tmp), "dual": str(dual_tmp)}
                        )
                        + "\n"
                    ).encode(),
                ]
            )

        async def wait(self) -> int:
            return 0

    async def fake_create_subprocess_exec(*cmd: str, **kwargs: Any) -> FakeProc:
        captured_cmd.extend(cmd)
        captured_kwargs.update(kwargs)
        return FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    progress_updates: list[tuple[float, str]] = []

    async def on_progress(pct: float, stage: str) -> None:
        progress_updates.append((pct, stage))

    settings = Settings(
        base_url="http://127.0.0.1:8000/v1",
        api_key="sk-secret-babel-key",
        default_model="gpt-5.2",
        llm_concurrency=concurrency,
    )
    glossary = [
        GlossaryTerm(id=1, category="LLM", source="KV Cache", target="", keep_english=True, enabled=True),
        GlossaryTerm(
            id=2,
            category="LLM",
            source="Speculative Decoding",
            target="投机解码",
            keep_english=False,
            enabled=True,
        ),
        GlossaryTerm(id=3, category="Custom", source="DisabledTerm", target="禁用词", keep_english=False, enabled=False),
    ]
    brief = TranslationBrief(domain="LLM", summary_zh="测试摘要")

    fake_babel_py = tmp_path / ".babeldoc" / "bin" / "python"
    fake_babel_py.parent.mkdir(parents=True, exist_ok=True)
    fake_babel_py.write_text("", encoding="utf-8")
    runner = BabelDocRunner(babeldoc_python=fake_babel_py)
    mono_path, dual_path = await runner.translate_pdf(
        paper_id="pap_babel",
        input_pdf=input_pdf,
        output_dir=output_dir,
        settings=settings,
        glossary_terms=glossary,
        brief=brief,
        on_progress=on_progress,
        background_auto=background_auto,
        parallel_with_html=parallel_with_html,
    )

    assert captured_kwargs.get("start_new_session") is True
    assert captured_kwargs.get("env", {}).get("PAPERFLOW_LLM_API_KEY") == "sk-secret-babel-key"
    assert all("sk-secret-babel-key" not in arg for arg in captured_cmd), "API key must NEVER be in CLI args"
    assert ".babeldoc" in captured_cmd[0]
    assert (captured_config["pool_max_workers"], captured_config["qps"]) == (workers, qps)

    assert captured_csv_rows, "Expected BabelDOC glossary CSV to be generated"
    assert {"source", "target", "tgt_lng"}.issubset(set(captured_csv_rows[0].keys()))
    by_src = {row["source"]: row for row in captured_csv_rows}
    assert by_src["KV Cache"]["target"] == "KV Cache"
    assert by_src["KV Cache"]["tgt_lng"] == "zh-CN"
    assert by_src["Speculative Decoding"]["target"] == "投机解码"
    assert "DisabledTerm" not in by_src

    assert progress_updates and any(p >= 0.4 for p, _ in progress_updates)
    assert mono_path.exists() and mono_path.read_bytes() == b"%PDF-1.4\n%MONO\n"
    assert dual_path.exists() and dual_path.read_bytes() == b"%PDF-1.4\n%DUAL\n"


@pytest.mark.parametrize("prefer_stream", [False, True])
async def test_llm_client_drops_max_tokens_on_empty_thinking_completion(
    caplog: pytest.LogCaptureFixture,
    prefer_stream: bool,
) -> None:
    """Respect `max_retries=0` strictly, and drop `max_tokens` on retry when `max_retries >= 1`."""
    settings = Settings(
        base_url="http://127.0.0.1:8000/v1",
        api_key="",
        default_model="gemini",
        fallback_model="",
    )

    async def get_settings() -> Settings:
        return settings

    # Quality-first default timeout is 300s
    default_llm = LLMClient(get_settings)
    assert default_llm._timeout_sec == 300.0

    seen_payloads: list[dict[str, Any]] = []

    def _handle_chat(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if prefer_stream:
            assert body["stream"] is True
            content, finish_reason = (
                ("", "length") if "max_tokens" in body else ("<questions><q>深度追问</q></questions>", "stop")
            )
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=_sse_data(
                {"choices": [{"delta": {"content": content}, "finish_reason": finish_reason}]},
                "[DONE]",
            ))
        if "max_tokens" in body:
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-empty-think",
                    "object": "chat.completion",
                    "model": "gemini",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": ""},
                            "finish_reason": "length",
                        }
                    ],
                },
            )
        return _chat_completion_response("<questions><q>深度追问</q></questions>", model="gemini")

    # 1. max_retries=0 MUST NOT perform an extra retry attempt
    llm_no_retry = LLMClient(get_settings, max_retries=0)
    with respx.mock(assert_all_called=False) as mock_http:
        mock_http.post("http://127.0.0.1:8000/v1/chat/completions").mock(
            side_effect=_handle_chat
        )
        with pytest.raises(LLMRequestError, match="empty completion text"):
            await llm_no_retry.complete(
                stage="companion",
                system_prompt="sys",
                user_prompt="suggest",
                max_tokens=600,
                prefer_stream=prefer_stream,
            )
    assert len(seen_payloads) == 1
    assert seen_payloads[0]["max_tokens"] == 600

    # 2. max_retries >= 1 drops `max_tokens` on the retry attempt and recovers cleanly
    seen_payloads.clear()
    llm_retry = LLMClient(get_settings, max_retries=1)
    with caplog.at_level("WARNING"), respx.mock(assert_all_called=False) as mock_http:
        mock_http.post("http://127.0.0.1:8000/v1/chat/completions").mock(
            side_effect=_handle_chat
        )
        text, used_model = await llm_retry.complete(
            stage="companion",
            system_prompt="sys",
            user_prompt="suggest",
            max_tokens=600,
            prefer_stream=prefer_stream,
        )

    assert used_model == "gemini"
    assert "<questions>" in text
    assert len(seen_payloads) == 2
    assert seen_payloads[0]["max_tokens"] == 600
    assert "max_tokens" not in seen_payloads[1]
    assert any("dropping max_tokens" in rec.message for rec in caplog.records)


async def test_babeldoc_runner_cancellation_during_spawn_reaps_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_pdf = tmp_path / "origin.pdf"
    input_pdf.touch()
    spawn_started, release_spawn = asyncio.Event(), asyncio.Event()
    process = Mock()

    async def spawn(*_: Any, **__: Any) -> Any:
        spawn_started.set()
        await release_spawn.wait()
        return process

    runner = BabelDocRunner(babeldoc_python=input_pdf)
    terminate = AsyncMock()
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(runner, "_terminate_process_group", terminate)
    task = asyncio.create_task(runner.translate_pdf(
        paper_id="pap_spawn", input_pdf=input_pdf, output_dir=tmp_path,
        settings=Settings(base_url="http://localhost:9999/v1", default_model="mock"),
        glossary_terms=[], parallel_with_html=True,
    ))
    try:
        await asyncio.wait_for(spawn_started.wait(), 2)
        task.cancel()
        release_spawn.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
        terminate.assert_awaited_once_with(process)
    finally:
        task.cancel()
        release_spawn.set()
        await asyncio.gather(task, return_exceptions=True)


async def test_babeldoc_runner_high_concurrency_and_idle_stall_watchdog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_pdf = tmp_path / "origin.pdf"
    input_pdf.write_bytes(b"%PDF-1.4\n%stub\n")
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    # 1. Verify high llm_concurrency=16 passes pool_max_workers=16 (>= 8) and qps=32
    captured_cfg: dict[str, Any] = {}

    class _FastStdin:
        def __init__(self, on_payload: Any) -> None:
            self._buf = bytearray()
            self._on_payload = on_payload

        def write(self, data: bytes) -> None:
            self._buf.extend(data)

        async def drain(self) -> None:
            pass

        def close(self) -> None:
            self._on_payload(bytes(self._buf))

    class _QueueStream:
        def __init__(self) -> None:
            self._q: asyncio.Queue[bytes] = asyncio.Queue()

        def push(self, data: bytes) -> None:
            self._q.put_nowait(data)

        async def readline(self) -> bytes:
            return await self._q.get()

    class _ConcurrencyProc:
        def __init__(self) -> None:
            self.pid = 515151
            self.returncode: int | None = 0
            self.stdout = _QueueStream()
            self.stderr = _QueueStream()
            self.stdin = _FastStdin(self._on_cfg)

        def _on_cfg(self, raw: bytes) -> None:
            cfg = json.loads(raw.decode("utf-8"))
            captured_cfg.update(cfg)
            out = Path(cfg["output_dir"])
            out.mkdir(parents=True, exist_ok=True)
            mono = out / "origin.zh.mono.pdf"
            dual = out / "origin.zh.dual.pdf"
            mono.write_bytes(b"%PDF-1.4\n%M\n")
            dual.write_bytes(b"%PDF-1.4\n%D\n")
            self.stdout.push(
                (json.dumps({"type": "finish", "mono": str(mono), "dual": str(dual)}) + "\n").encode()
            )
            self.stdout.push(b"")
            self.stderr.push(b"")

        async def wait(self) -> int:
            return 0

    async def fake_exec_fast(*cmd: str, **kwargs: Any) -> _ConcurrencyProc:
        return _ConcurrencyProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec_fast)
    settings_16 = Settings(
        base_url="http://127.0.0.1:8000/v1",
        api_key="",
        default_model="gpt-5.2",
        llm_concurrency=16,
    )
    runner = BabelDocRunner(babeldoc_python=input_pdf, idle_timeout_sec=5.0)
    await runner.translate_pdf(
        paper_id="pap_conc",
        input_pdf=input_pdf,
        output_dir=output_dir,
        settings=settings_16,
        glossary_terms=[],
    )
    assert captured_cfg["pool_max_workers"] == 16
    assert captured_cfg["qps"] == 32

    # 2. Verify idle stall watchdog terminates a wedged worker cleanly with diagnostics
    terminated_pids: list[int] = []

    class _StalledProc:
        def __init__(self) -> None:
            self.pid = 626262
            self.returncode: int | None = None
            self.stdout = _QueueStream()
            self.stderr = _QueueStream()
            self.stdin = _FastStdin(self._on_cfg)

        def _on_cfg(self, raw: bytes) -> None:
            self.stdout.push(
                (json.dumps({"type": "progress", "progress": 0.42, "stage": "原版翻译段落 (10/100)"}) + "\n").encode()
            )
            self.stderr.push(b"worker hung waiting on socket: Authorization: Bearer stderr-token\n")

        async def wait(self) -> int:
            return -15

    async def fake_exec_stalled(*cmd: str, **kwargs: Any) -> _StalledProc:
        return _StalledProc()

    async def fake_terminate(self: BabelDocRunner, proc: Any) -> None:
        terminated_pids.append(proc.pid)
        proc.returncode = -15
        proc.stdout.push(b"")
        proc.stderr.push(b"")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec_stalled)
    monkeypatch.setattr(BabelDocRunner, "_terminate_process_group", fake_terminate)

    stalled_runner = BabelDocRunner(babeldoc_python=input_pdf, idle_timeout_sec=0.12)
    with pytest.raises(RuntimeError, match="stalled") as exc_info:
        await stalled_runner.translate_pdf(
            paper_id="pap_stall",
            input_pdf=input_pdf,
            output_dir=output_dir,
            settings=settings_16,
            glossary_terms=[],
        )
    assert "原版翻译段落 (10/100)" in str(exc_info.value)
    assert "worker hung waiting on socket" in str(exc_info.value)
    assert "stderr-token" not in str(exc_info.value)
    assert terminated_pids == [626262]

    # 3. Verify post-stdout stderr hang (child keeps stderr open after stdout closes & parent exits)
    #    is STILL caught by the idle watchdog and triggers process-group termination!
    assert BabelDocRunner().idle_timeout_sec == 600.0
    terminated_pids.clear()

    class _PostStdoutHangProc:
        def __init__(self) -> None:
            self.pid = 737373
            self.returncode: int | None = 0
            self.stdout = _QueueStream()
            self.stderr = _QueueStream()
            self.stdin = _FastStdin(self._on_cfg)

        def _on_cfg(self, raw: bytes) -> None:
            # Close stdout immediately (simulating worker finish), but NEVER close stderr
            self.stdout.push(b"")

        async def wait(self) -> int:
            return 0

    async def fake_exec_post_hang(*cmd: str, **kwargs: Any) -> _PostStdoutHangProc:
        return _PostStdoutHangProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec_post_hang)
    post_hang_runner = BabelDocRunner(babeldoc_python=input_pdf, idle_timeout_sec=0.12)
    with pytest.raises(RuntimeError, match="stalled"):
        await post_hang_runner.translate_pdf(
            paper_id="pap_post_hang",
            input_pdf=input_pdf,
            output_dir=output_dir,
            settings=settings_16,
            glossary_terms=[],
        )
    assert terminated_pids == [737373]


@pytest.mark.parametrize("failure", [500, 502, 503, 504, 524, None])
def test_babel_stream_retries_once_then_switches_to_fallback(
    monkeypatch: pytest.MonkeyPatch, failure: int | None,
) -> None:
    seen: list[str] = []
    closed: list[str] = []

    def create(*, model: str, stream: bool, **_: Any):
        assert stream
        seen.append(model)
        try:
            text = "discard" if model == "primary" else "翻译"
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text), finish_reason=None)])
            if model == "primary":
                if failure is None:
                    raise httpx.ReadTimeout("read timeout")
                error = RuntimeError("unavailable")
                error.status_code = failure
                raise error
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="成功"))])
        finally:
            closed.append(model)

    class BaseTranslator:
        model = "primary"
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

        def prompt(self, text: str) -> list[dict[str, str]]:
            return [{"role": "user", "content": text}]

    monkeypatch.setattr(babel_worker.time, "sleep", lambda _: None)
    translator = build_safe_openai_translator_class(BaseTranslator, fallback_model="backup")()
    assert translator.do_translate("source") == "翻译成功"
    assert seen == closed == ["primary", "primary", "backup"]
    assert translator.get_translation_stats() == {
        "translated_count": 1, "fallback_count": 0, "truncated_count": 0, "total_segments": 1,
    }


@pytest.mark.parametrize(("finish", "expected", "truncated"), [
    ({}, "完整译文", 0),
    ({"finish_reason": None}, "完整译文", 0),
    ({"finish_reason": "length"}, "source", 1),
])
def test_babel_accepts_clean_stream_without_finish_reason(
    finish: dict[str, str | None], expected: str, truncated: int,
) -> None:
    def chunks(**_: Any):
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="完整"))])
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="译文"), **finish)])
        yield SimpleNamespace(choices=[], usage=SimpleNamespace(completion_tokens=2))

    class BaseTranslator:
        model = "primary"
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=Mock(side_effect=chunks))))

        def prompt(self, text: str) -> list[dict[str, str]]:
            return [{"role": "user", "content": text}]

    translator = build_safe_openai_translator_class(BaseTranslator, empty_retry_attempts=1)()
    assert translator.do_translate("source") == expected
    assert translator.client.chat.completions.create.call_count == 1 + truncated
    assert translator.get_translation_stats() == {
        "translated_count": 1 - truncated, "fallback_count": 0, "truncated_count": truncated, "total_segments": 1,
    }
    assert translator.get_usage()["completion_tokens"] == 2 * (1 + truncated)
    assert translator.get_usage()["calls_with_usage"] == 1 + truncated


@pytest.mark.parametrize("failure", [
    "sdk_connection", "network", "protocol", "http_408", "http_429", "stream_429",
])
@pytest.mark.parametrize("exhausted", [False, True])
def test_babel_retries_connection_and_rate_limit_errors_and_counts_terminal_fallback(
    monkeypatch: pytest.MonkeyPatch, failure: str, exhausted: bool,
) -> None:
    class SDKConnectionError(Exception):
        pass

    class SDKStatusError(Exception):
        pass

    def provider_error() -> Exception:
        match failure:
            case "sdk_connection":
                return SDKConnectionError("connection failed")
            case "network":
                return httpx.ReadError("connection lost")
            case "protocol":
                return httpx.RemoteProtocolError("incomplete response")
            case "http_408" | "http_429":
                error = SDKStatusError("provider rejected the request")
                error.status_code = int(failure.split("_")[1])
                return error
            case _:
                error = SDKStatusError("stream error")
                error.body = {"type": "rate_limit_exceeded"}
                return error

    calls: list[str] = []

    def create(*, model: str, stream: bool, **_: Any):
        assert stream
        calls.append(model)
        if (failure == "sdk_connection" or failure.startswith("http_")) and (model == "primary" or exhausted):
            raise provider_error()

        def chunks():
            if model == "primary" or exhausted:
                yield SimpleNamespace(choices=[SimpleNamespace(
                    delta=SimpleNamespace(content="discard"), finish_reason=None,
                )])
                raise provider_error()
            yield SimpleNamespace(choices=[SimpleNamespace(
                delta=SimpleNamespace(content="完成的译文"), finish_reason="stop",
            )])

        return chunks()

    class BaseTranslator:
        model = "primary"
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

        def __init__(self) -> None:
            self.cache = SimpleNamespace(get=Mock(return_value=None), set=Mock())

    monkeypatch.setattr(babel_worker.time, "sleep", Mock())
    translator = build_safe_openai_translator_class(
        BaseTranslator, connection_error_cls=SDKConnectionError, fallback_model="backup",
    )()
    if exhausted:
        with pytest.raises(type(provider_error())):
            translator.do_llm_translate("source")
        assert translator._tls.bypass_cache is True
        translator.cache.set("source", "source")
        translator.cache._inner.set.assert_not_called()
    else:
        assert translator.do_llm_translate("source") == "完成的译文"
        assert translator._tls.bypass_cache is False
    assert calls == ["primary", "primary", "backup"] + (["backup"] if exhausted else [])
    assert translator.get_translation_stats() == {
        "translated_count": int(not exhausted), "fallback_count": int(exhausted),
        "truncated_count": 0, "total_segments": 1,
    }


def test_babel_accepts_json_completion_from_stream_request() -> None:
    reply = SimpleNamespace(
        headers={"content-type": "application/json; charset=utf-8"},
        json=lambda: {"choices": [{"message": {"content": "旧接口译文"}, "finish_reason": "stop"}]},
    )
    create = Mock(return_value=nullcontext(reply))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        with_streaming_response=SimpleNamespace(create=create),
    )))
    result = babel_worker._stream_completion(client, model="compatible", messages=[])
    create.assert_called_once_with(model="compatible", messages=[], stream=True)
    assert _extract_safe_translation(result, "source") == ("旧接口译文", False)


@pytest.mark.parametrize(("method", "status_code"), [("do_translate", 401), ("do_llm_translate", 403)])
@pytest.mark.parametrize("terminal", ["bridge_error", "finish", "end_of_stream"])
def test_babel_worker_cancels_on_auth_and_preserves_status_through_bridge(
    monkeypatch: pytest.MonkeyPatch, method: str, status_code: int, terminal: str,
) -> None:
    auth_error = RuntimeError("provider details must not reach the worker protocol")
    auth_error.status_code = status_code
    complete = Mock(side_effect=auth_error)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=complete)), close=Mock())
    cancel = Mock()

    class BaseTranslator:
        def __init__(self) -> None:
            self.model = "mock"
            self.client = client

        def prompt(self, text: str) -> list[dict[str, str]]:
            return [{"role": "user", "content": text}]

    class BridgeError(BaseException):
        pass

    translator = build_safe_openai_translator_class(BaseTranslator)()
    config = SimpleNamespace(translator=translator, cancel_translation=cancel)

    async def translate(config: Any) -> AsyncIterator[dict[str, Any]]:
        # Simulate BabelDOC swallowing the first paragraph error and trying more work.
        with pytest.raises(RuntimeError, match="LLM authentication failed"):
            getattr(config.translator, method)("first paragraph")
        assert config.translator.auth_error_status == status_code
        cancel.assert_called_once_with()
        for next_method in ("do_translate", "do_llm_translate"):
            with pytest.raises(RuntimeError, match="LLM authentication failed"):
                getattr(config.translator, next_method)("next paragraph")
        if terminal == "bridge_error":
            raise BridgeError("opaque Rust error after cancellation")
        if terminal == "finish":
            yield {"type": "finish", "translate_result": None}

    async def run_worker(_: dict[str, Any]) -> None:
        await babel_worker._emit_translation_events(config, translate)

    stdout = io.StringIO()
    monkeypatch.setattr(sys, "stdin", io.StringIO("{}"))
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(babel_worker, "_PROTO_OUT", None)
    monkeypatch.setattr(babel_worker, "_run_worker", run_worker)
    monkeypatch.setattr(babel_worker.signal, "signal", Mock())

    assert babel_worker.main() == 1
    assert [json.loads(line) for line in stdout.getvalue().splitlines()] == [
        {"type": "error", "error": "LLM authentication failed", "status_code": status_code},
    ]
    complete.assert_called_once()
    cancel.assert_called_once_with()
    client.close.assert_called_once_with()


def test_babel_worker_safe_translator_do_llm_translate_and_no_cache_poisoning() -> None:
    class _Msg:
        def __init__(self, content: Any) -> None:
            self.content = content

    class _Choice:
        def __init__(self, content: Any) -> None:
            self.message = _Msg(content)

    class _Resp:
        def __init__(self, choices: list[Any]) -> None:
            self.choices = choices

    class _FakeCache:
        def __init__(self) -> None:
            self.store: dict[str, str] = {}

        def get(self, key: str) -> str | None:
            return self.store.get(key)

        def set(self, key: str, val: str) -> None:
            self.store[key] = val

    class _FakeCompletions:
        def __init__(self, responses: list[Any]) -> None:
            self._responses = list(responses)
            self.calls: list[dict[str, Any]] = []

        def create(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            return self._responses.pop(0)

    class _FakeClient:
        def __init__(self, responses: list[Any]) -> None:
            self.chat = type("_Chat", (), {"completions": _FakeCompletions(responses)})()

    class _FakeBaseTranslator:
        def __init__(self, responses: list[Any]) -> None:
            self.model = "gemini"
            self.send_temperature = True
            self.options = {"temperature": 0, "max_tokens": 2048}
            self.extra_body = {"max_tokens": 2048}
            self.enable_json_mode_if_requested = True
            self.send_dashscope_header = False
            self.cache = _FakeCache()
            self.client = _FakeClient(responses)

        def prompt(self, text: str) -> list[dict[str, str]]:
            return [{"role": "user", "content": text}]

        def update_token_count(self, response: Any) -> None:
            pass

        def translate(self, text: str) -> str:
            out = self.do_translate(text)  # type: ignore[attr-defined]
            self.cache.set(text, out)
            return out

        def llm_translate(self, text: str, rate_limit_params: dict[str, Any] | None = None) -> str:
            out = self.do_llm_translate(text, rate_limit_params)  # type: ignore[attr-defined]
            self.cache.set(text, out)
            return out

    safe_cls = build_safe_openai_translator_class(_FakeBaseTranslator, empty_retry_attempts=2)

    # 1. Capability probe `do_llm_translate(None)` returns None without hitting API
    probe_tr = safe_cls([])
    assert probe_tr.do_llm_translate(None) is None
    assert probe_tr.client.chat.completions.calls == []

    # 2. `do_llm_translate` omits `max_tokens`, retries once on None content, succeeds & caches
    tr_ok = safe_cls([_Resp([_Choice(None)]), _Resp([_Choice("  翻译结果  ")])])
    res = tr_ok.llm_translate("Translate this prompt", {"request_json_mode": True})
    assert res == "翻译结果"
    calls = tr_ok.client.chat.completions.calls
    assert len(calls) == 2
    assert all("max_tokens" not in c for c in calls)
    assert all("max_tokens" not in c.get("extra_body", {}) for c in calls)
    assert calls[0]["response_format"] == {"type": "json_object"}
    assert tr_ok.cache._inner.store == {"Translate this prompt": "翻译结果"}

    # 3. `do_llm_translate` raises RuntimeError after exhausting empty retries and does NOT cache
    tr_fail = safe_cls([_Resp([_Choice(None)]), _Resp([_Choice("")]), _Resp([_Choice("   ")])])
    with pytest.raises(RuntimeError, match="empty/None completion"):
        tr_fail.llm_translate("Stuck prompt")
    assert len(tr_fail.client.chat.completions.calls) == 3
    assert tr_fail.cache._inner.store == {}

    # 4. `do_translate` falls back to original text after exhausting retries WITHOUT poisoning cache
    tr_fb = safe_cls([_Resp([_Choice(None)]), _Resp([_Choice("")]), _Resp([_Choice(None)])])
    fb_out = tr_fb.translate("Original English paragraph.")
    assert fb_out == "Original English paragraph."
    assert len(tr_fb.client.chat.completions.calls) == 3
    assert tr_fb.cache._inner.store == {}, "Empty fallback must NEVER poison BabelDOC cache"

    # 5. `_BypassableCacheProxy.get()` treats pre-existing empty/whitespace cached rows as cache misses!
    tr_cache = safe_cls([])
    tr_cache.cache._inner.store["empty_row"] = ""
    tr_cache.cache._inner.store["ws_row"] = "   \n\t "
    tr_cache.cache._inner.store["good_row"] = "已翻译中文"
    assert tr_cache.cache.get("empty_row") is None
    assert tr_cache.cache.get("ws_row") is None
    assert tr_cache.cache.get("good_row") == "已翻译中文"

    # 6. `build_translation_config_kwargs` explicitly enforces side-by-side dual geometry & optional pages
    tc_default = build_translation_config_kwargs(
        translator=tr_cache,
        input_pdf=Path("/tmp/origin.pdf"),
        lang_in="en",
        lang_out="zh-CN",
        layout=None,
        output_dir=Path("/tmp/out"),
        working_dir=Path("/tmp/work"),
        qps=8,
        pool_max_workers=4,
        watermark_mode="no_watermark",
        custom_system_prompt="sys",
        glossaries=[],
    )
    assert tc_default["use_side_by_side_dual"] is True
    assert tc_default["dual_translate_first"] is False
    assert tc_default["no_dual"] is False
    assert tc_default["no_mono"] is True
    assert "pages" not in tc_default

    tc_pages = build_translation_config_kwargs(
        translator=tr_cache,
        input_pdf=Path("/tmp/origin.pdf"),
        lang_in="en",
        lang_out="zh-CN",
        layout=None,
        output_dir=Path("/tmp/out"),
        working_dir=Path("/tmp/work"),
        qps=8,
        pool_max_workers=4,
        watermark_mode="no_watermark",
        custom_system_prompt="sys",
        glossaries=[],
        pages="1,5",
    )
    assert tc_pages["pages"] == "1,5"
    assert tc_pages["use_side_by_side_dual"] is True
    assert tc_pages["dual_translate_first"] is False


def test_babel_worker_stage_formatting_progress_and_safe_translation() -> None:
    assert format_babel_stage_label("Translate Paragraphs", 342, 1280) == "原版翻译段落 (342/1280)"
    assert format_babel_stage_label("Parse Page Layout", 18, 53) == "解析版面 (18/53)"
    assert format_babel_stage_label("Typesetting", 20, 53) == "排版渲染 (20/53)"
    assert format_babel_stage_label("Save PDF", 1, 1) == "写入译文 PDF (1/1)"
    assert format_babel_stage_label("Translate Paragraphs", 0, 0) == "原版翻译段落"
    assert format_babel_stage_label("Custom Stage", 3, 10) == "Custom Stage (3/10)"

    # 0.75% on 0..100 scale must NOT spike to 75%!
    p_early = normalize_babel_progress({"overall_progress": 0.75}, last_progress=0.08)
    assert 0.08 <= p_early <= 0.10
    p_mid = normalize_babel_progress({"overall_progress": 50.0}, last_progress=p_early)
    assert 0.50 <= p_mid <= 0.60
    # Missing overall_progress never regresses progress backwards
    assert normalize_babel_progress({"stage_progress": 0.0}, last_progress=p_mid) == p_mid

    # Safe translation extraction handles None, empty string, and missing choices without crashing
    class _Msg:
        def __init__(self, content: Any) -> None:
            self.content = content

    class _Choice:
        def __init__(self, content: Any) -> None:
            self.message = _Msg(content)

    class _Resp:
        def __init__(self, choices: list[Any]) -> None:
            self.choices = choices

    assert _extract_safe_translation(_Resp([_Choice(None)]), "Original paragraph.") == (
        "Original paragraph.",
        True,
    )
    assert _extract_safe_translation(_Resp([_Choice("   ")]), "Original paragraph.") == (
        "Original paragraph.",
        True,
    )
    assert _extract_safe_translation(_Resp([]), "Original paragraph.") == (
        "Original paragraph.",
        True,
    )
    assert _extract_safe_translation(_Resp([_Choice("  中文译文  ")]), "Original paragraph.") == (
        "中文译文",
        False,
    )


def test_section_scale_chunker_and_polish_windows() -> None:
    assert CHUNK_TARGET_CHARS == 10_000
    assert CHUNK_MAX_CHARS == 14_000
    assert CHUNK_MAX_BLOCKS == 45
    assert BRIEF_MAX_CHARS == 4_000
    assert SLIDING_WINDOW_BLOCKS == 6
    assert SLIDING_WINDOW_CHARS == 6_000
    assert POLISH_CHUNK_TARGET_CHARS == 18_000
    assert POLISH_CHUNK_MAX_CHARS == 24_000
    assert POLISH_CHUNK_MAX_BLOCKS == 60

    # 30 medium paragraphs (~300 chars each = ~9,000 chars) in ONE section stay in ONE coherent chunk!
    sec1_blocks = [
        PaperBlock(
            paper_id="pap_chunk",
            block_id=f"b_{i:04d}",
            order_index=i,
            section_id="sec_1",
            section_title="1 Method",
            kind="paragraph",
            en_html=f"<p>{'a' * 280}</p>",
            en_text="a" * 280,
            en_plain="a" * 280,
        )
        for i in range(30)
    ]
    # Add 2 blocks in sec_2 + 1 oversized single block (18,000 chars > CHUNK_MAX_CHARS)
    sec2_blocks = [
        PaperBlock(
            paper_id="pap_chunk",
            block_id="b_0030",
            order_index=30,
            section_id="sec_2",
            section_title="2 Experiments",
            kind="paragraph",
            en_html="<p>Short sec2 intro.</p>",
            en_text="Short sec2 intro.",
            en_plain="Short sec2 intro.",
        ),
        PaperBlock(
            paper_id="pap_chunk",
            block_id="b_0031",
            order_index=31,
            section_id="sec_2",
            section_title="2 Experiments",
            kind="paragraph",
            en_html="<p>Oversized block</p>",
            en_text="x" * 18_000,
            en_plain="x" * 18_000,
        ),
    ]
    all_blocks = sec1_blocks + sec2_blocks
    chunks = build_anti_oom_chunks(all_blocks, all_blocks)

    assert len(chunks) == 2
    assert len(chunks[0].blocks) == 31
    assert chunks[0].following_block_ids == ("b_0031",)
    assert [b.block_id for b in chunks[1].blocks] == ["b_0031"]
    assert len(chunks[1].preceding_block_ids) == SLIDING_WINDOW_BLOCKS == 6

    all_blocks[30] = all_blocks[30].model_copy(update={"kind": "heading", "section_level": 1})
    chunks = build_anti_oom_chunks(all_blocks, all_blocks)
    assert [len(chunk.blocks) for chunk in chunks] == [30, 1, 1]


# ---------------------------------------------------------------------------
# #93 Deep Audit Regressions: Strict Block IDs, Truncation,
# Honest BabelDOC Accounting, Auth-Keyed Model Cache & Open-Domain Prescan
# ---------------------------------------------------------------------------


def _qa_block(en: str) -> PaperBlock:
    return PaperBlock(
        paper_id="pap_qa_num",
        block_id="b_0001",
        order_index=0,
        kind="paragraph",
        en_html=f"<p>{en}</p>",
        en_text=en,
        en_plain=en,
    )


def test_qa_strict_block_id_parsing() -> None:
    assert parse_single_block_response('<block id="b_wrong">错位译文</block>', "b_0001") == ""
    assert (
        parse_single_block_response(
            '<block id="b_0001">版本A</block><block id="b_0001">版本B</block>',
            "b_0001",
        )
        == ""
    )
    assert parse_single_block_response('<block id="b_0001">正确译文</block>', "b_0001") == "正确译文"

    parsed, dupes = parse_xml_blocks_strict(
        '<block id="b_0001">第一次</block><block id="b_0001">第二次</block><block id="b_0002">唯一</block>',
        expected_ids=["b_0001", "b_0002"],
    )
    assert parsed == {"b_0002": "唯一"}
    assert dupes == ["b_0001"]


@pytest.mark.parametrize(("source", "translation"), [
    ("A 16-hour run", "运行 16 小时"),
    ("The process takes 1.5 hours.", "该过程耗时 90 分钟。"),
    ("We evaluate 12,000 samples.", "我们评估了 1.2 万个样本。"),
    ("Performance drops from 100 to 50%", "性能从 100 降至 50%"),
    ("The model uses 2 branches.", "该模型采用双分支。"),
    ("Figure 3-b shows the results.", "图 3 的 b 子图显示了结果。"),
])
def test_qa_accepts_semantically_equivalent_number_formats(source: str, translation: str) -> None:
    qa = validate_block_translation(_qa_block(source), translation)
    assert qa.passed and not qa.flags and qa.rendered_html is not None


@pytest.mark.parametrize("malformed", [
    '<block id="b_0001">该方法对候选项评分。',
    "该方法对候选项评分。</block>",
    '该方法对候选项评分。<BLOCK id="b_0001"',
    "该方法对候选项评分。<block",
    '<block id="b_0001">该方法<block id="b_0001">对候选项评分。</block></block>',
    '<block id="b_0001">该方法对候选项评分。</block></block>',
])
def test_qa_rejects_residual_single_block_framing(malformed: str) -> None:
    block = _qa_block("The method scores candidates.")
    assert parse_single_block_response(malformed, block.block_id) == ""
    qa = validate_block_translation(block, malformed)
    assert not qa.passed and qa.rendered_html is None
    assert qa.flags == ["block_framing_error"]


async def test_llm_client_finish_reason_length_metadata_and_auth_keyed_model_cache(
    caplog: pytest.LogCaptureFixture,
) -> None:
    state = {"api_key": "key-alpha"}

    async def get_settings() -> Settings:
        return Settings(
            base_url="http://127.0.0.1:8000/v1",
            api_key=state["api_key"],
            default_model="",
            fallback_model="",
        )

    llm = LLMClient(get_settings, max_retries=0)
    models_requests: list[str] = []

    def _models_handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("authorization", "")
        models_requests.append(auth)
        model_id = "model-for-alpha" if "key-alpha" in auth else "model-for-beta"
        return httpx.Response(200, json={"data": [{"id": model_id, "owned_by": "local"}]})

    def _chat_truncated(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-trunc",
                "object": "chat.completion",
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "半截截断文本"},
                        "finish_reason": "length",
                    }
                ],
            },
        )

    with caplog.at_level("WARNING"), respx.mock(assert_all_called=False) as mock_http:
        mock_http.get("http://127.0.0.1:8000/v1/models").mock(side_effect=_models_handler)
        mock_http.post("http://127.0.0.1:8000/v1/chat/completions").mock(side_effect=_chat_truncated)

        res1 = await llm.complete(stage="translate", system_prompt="sys", user_prompt="u1")
        assert isinstance(res1, LLMResult)
        text1, model1 = res1
        assert text1 == "半截截断文本"
        assert model1 == "model-for-alpha"
        assert res1.finish_reason == "length"
        assert any("finish_reason=length" in rec.message for rec in caplog.records)

        # Changing api_key on the SAME base_url MUST NOT reuse stale discovered model cache!
        state["api_key"] = "key-beta"
        res2 = await llm.complete(stage="translate", system_prompt="sys", user_prompt="u2")
        assert res2.model_used == "model-for-beta"
        assert len(models_requests) == 2


async def test_babeldoc_truncation_stats_concurrency_one_and_scheduler_partial_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. `_SafeOpenAITranslator`: finish_reason="length" rejected, retried, uncached, counted in truncated_count
    class _Msg:
        def __init__(self, content: Any) -> None:
            self.content = content

    class _Choice:
        def __init__(self, content: Any, finish_reason: str | None = "stop") -> None:
            self.message = _Msg(content)
            self.finish_reason = finish_reason

    class _Resp:
        def __init__(self, choices: list[Any]) -> None:
            self.choices = choices

    class _FakeCache:
        def __init__(self) -> None:
            self.store: dict[str, str] = {}

        def get(self, key: str) -> str | None:
            return self.store.get(key)

        def set(self, key: str, val: str) -> None:
            self.store[key] = val

    class _FakeCompletions:
        def __init__(self, responses: list[Any]) -> None:
            self._responses = list(responses)

        def create(self, **kwargs: Any) -> Any:
            return self._responses.pop(0)

    class _FakeBaseTranslator:
        def __init__(self, responses: list[Any]) -> None:
            self.model = "gemini"
            self.send_temperature = True
            self.options = {}
            self.extra_body = {}
            self.enable_json_mode_if_requested = True
            self.send_dashscope_header = False
            self.cache = _FakeCache()
            self.client = type(
                "_Client",
                (),
                {"chat": type("_Chat", (), {"completions": _FakeCompletions(responses)})()},
            )()

        def prompt(self, text: str) -> list[dict[str, str]]:
            return [{"role": "user", "content": text}]

        def update_token_count(self, response: Any) -> None:
            pass

        def translate(self, text: str) -> str:
            out = self.do_translate(text)  # type: ignore[attr-defined]
            self.cache.set(text, out)
            return out

    safe_cls = build_safe_openai_translator_class(_FakeBaseTranslator, empty_retry_attempts=1)
    tr = safe_cls(
        [
            # Para 1: truncated twice -> fallback to English, NOT cached, truncated_count += 1
            _Resp([_Choice("半截输出", finish_reason="length")]),
            _Resp([_Choice("还是半截", finish_reason="length")]),
            # Para 2: empty twice -> fallback to English, NOT cached, fallback_count += 1
            _Resp([_Choice("", finish_reason="stop")]),
            _Resp([_Choice(None, finish_reason="stop")]),
            # Para 3: clean translation -> cached, translated_count += 1
            _Resp([_Choice("完整中文译文", finish_reason="stop")]),
        ]
    )
    assert tr.translate("Truncated source.") == "Truncated source."
    assert tr.translate("Empty source.") == "Empty source."
    assert tr.translate("Good source.") == "完整中文译文"
    assert tr.cache._inner.store == {"Good source.": "完整中文译文"}
    assert tr.get_translation_stats() == {
        "translated_count": 1,
        "fallback_count": 1,
        "truncated_count": 1,
        "total_segments": 3,
    }

    # 2. BabelDocRunner honors llm_concurrency=1 honestly and captures finish stats into stats_out
    input_pdf = tmp_path / "origin.pdf"
    input_pdf.write_bytes(b"%PDF-1.4\n%stub\n")
    output_dir = tmp_path / "out_one"
    output_dir.mkdir()
    captured_cfg: dict[str, Any] = {}

    class _StdinOne:
        def __init__(self, cb: Any) -> None:
            self._buf = bytearray()
            self._cb = cb

        def write(self, data: bytes) -> None:
            self._buf.extend(data)

        async def drain(self) -> None:
            pass

        def close(self) -> None:
            self._cb(bytes(self._buf))

    class _StreamOne:
        def __init__(self) -> None:
            self._q: asyncio.Queue[bytes] = asyncio.Queue()

        def push(self, data: bytes) -> None:
            self._q.put_nowait(data)

        async def readline(self) -> bytes:
            return await self._q.get()

    class _ProcOne:
        def __init__(self) -> None:
            self.pid = 818181
            self.returncode: int | None = 0
            self.stdout = _StreamOne()
            self.stderr = _StreamOne()
            self.stdin = _StdinOne(self._on_cfg)

        def _on_cfg(self, raw: bytes) -> None:
            cfg = json.loads(raw.decode("utf-8"))
            captured_cfg.update(cfg)
            out = Path(cfg["output_dir"])
            out.mkdir(parents=True, exist_ok=True)
            mono = out / "origin.zh.mono.pdf"
            dual = out / "origin.zh.dual.pdf"
            mono.write_bytes(b"%PDF-1.4\n%M\n")
            dual.write_bytes(b"%PDF-1.4\n%D\n")
            self.stdout.push(
                (
                    json.dumps(
                        {
                            "type": "finish",
                            "mono": str(mono),
                            "dual": str(dual),
                            "stats": {
                                "translated_count": 12,
                                "fallback_count": 2,
                                "truncated_count": 1,
                                "total_segments": 15,
                            },
                        }
                    )
                    + "\n"
                ).encode()
            )
            self.stdout.push(b"")
            self.stderr.push(b"")

        async def wait(self) -> int:
            return 0

    async def _exec_one(*cmd: str, **kwargs: Any) -> _ProcOne:
        return _ProcOne()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _exec_one)
    runner = BabelDocRunner(babeldoc_python=input_pdf, idle_timeout_sec=5.0)
    stats_out: dict[str, int] = {}
    await runner.translate_pdf(
        paper_id="pap_one",
        input_pdf=input_pdf,
        output_dir=output_dir,
        settings=Settings(
            base_url="http://127.0.0.1:8000/v1",
            api_key="",
            default_model="gpt-5.2",
            llm_concurrency=1,
        ),
        glossary_terms=[],
        stats_out=stats_out,
    )
    assert captured_cfg["pool_max_workers"] == 1
    assert captured_cfg["qps"] == 2
    assert stats_out == {"translated_count": 12, "fallback_count": 2, "truncated_count": 1, "total_segments": 15}
    assert runner.last_run_stats == stats_out

    # 3. Scheduler marks substantial BabelDOC fallback/truncation as `partial` with warning metadata
    db = Database(tmp_path / "sched_babel.db")
    await db.init_db()
    try:
        paper = await db.create_paper(
            canonical_key="arxiv:2612.90001",
            input_raw="2612.90001",
            input_kind="arxiv_id",
            title="PDF Partial Test",
        )
        pdir = tmp_path / "papers" / paper.id
        pdir.mkdir(parents=True, exist_ok=True)
        pdf_file = pdir / "origin.pdf"
        pdf_file.write_bytes(b"%PDF-1.4\n%ORIG\n")
        await db.update_paper(
            paper.id,
            origin_pdf_path=str(pdf_file),
            brief=TranslationBrief(domain="LLM", summary_zh="已有摘要"),
        )
        job = await db.create_job(paper.id, job_type="fallback_babeldoc")

        class _StubBabelRunner:
            async def translate_pdf(
                self,
                *,
                paper_id: str,
                input_pdf: Path,
                output_dir: Path,
                settings: Settings,
                glossary_terms: list[GlossaryTerm],
                brief: TranslationBrief | None = None,
                on_progress: Any = None,
                cancel_event: asyncio.Event | None = None,
                stats_out: dict[str, int] | None = None,
                background_auto: bool = False,
                parallel_with_html: bool = False,
            ) -> tuple[Path, Path]:
                mono = output_dir / "origin.zh.mono.pdf"
                dual = output_dir / "origin.zh.dual.pdf"
                mono.write_bytes(b"%PDF-1.4\n%M\n")
                dual.write_bytes(b"%PDF-1.4\n%D\n")
                if stats_out is not None:
                    stats_out.update(
                        {"translated_count": 10, "fallback_count": 2, "truncated_count": 2}
                    )
                return mono, dual

        scheduler = JobScheduler(
            db=db,
            event_bus=EventBus(),
            pipeline=TranslationPipeline(db, LLMClient(db.get_settings)),
            babel_runner=_StubBabelRunner(),  # type: ignore[arg-type]
            data_dir=tmp_path,
        )
        refreshed_paper = await db.get_paper(paper.id)
        assert refreshed_paper is not None
        await scheduler._run_pdf_babeldoc_pipeline(
            refreshed_paper, job.id, asyncio.Event(), resolved=None
        )
        final_paper = await db.get_paper(paper.id)
        final_job = await db.get_job(job.id)
        assert final_paper is not None and final_job is not None
        assert final_paper.pipeline_state == "partial"
        assert final_paper.failed_blocks == 4
        assert "4 处" in final_paper.stage_label
        assert final_paper.error_message and "截断 2" in final_paper.error_message
        assert final_job.failed_steps == 4
    finally:
        await db.close()


def test_prescan_domain_prompt_and_aliases() -> None:
    aliases = {
        "foundation": ("Foundation", "基座与架构"),
        "reasoning_rl": ("ReasoningRL", "reasoning-rl", "推理与强化学习"),
        "agent": ("Agent", "智能体"),
        "multimodal": ("Multimodal", "多模态"),
        "infra": ("Infra", "系统与基础设施", "基础设施"),
        "eval": ("Eval", "评测与基准"),
        "recsys": ("RecSys", "搜广推"),
        "frontier": ("Frontier", "跨学科与前沿"),
    }
    assert pipeline_mod._CANONICAL_DOMAINS == tuple(aliases)
    prompt = pipeline_mod._PRESCAN_SYSTEM_PROMPT
    for key, names in aliases.items():
        assert f"{key}（{PAPER_DOMAIN_LABELS[key]}）" in prompt
        for name in (key, *names):
            assert normalize_paper_domain_tag(f" {name} ") == key
    assert "严格选 1-2 个" in prompt and "最多 2 个" in prompt
    sample, _ = json.JSONDecoder().raw_decode(prompt[prompt.index("\n{\n") + 1:])
    assert sample["domain"] and len(sample["domain_tags"]) == 2
    assert "LLM" not in prompt[:prompt.index('  "topic_tags"')]


def test_prescan_keeps_primary_domain_limits_secondary_domains_and_preserves_open_tags(tmp_path: Path) -> None:
    db = Database(tmp_path / "unused.db")
    pipeline = TranslationPipeline(db, LLMClient(db.get_settings))
    paper = PaperDetail.model_construct(tags=["LLM", "Multimodal", "评测与基准", "Quantum Computing", "My Topic"])
    brief, overview, updates = pipeline._build_prescan_models(
        {
            "domain": "ReasoningRL",
            "domain_tags": ["Quantum Physics", "基座与架构", "reasoning-rl", "Agent", "基础设施"],
            "topic_tags": ["Eval", "大模型", "Quantum Computing", "RLVR"],
        },
        paper=paper,
        tex_macros={},
    )
    assert brief.domain == "reasoning_rl"
    assert brief.suggested_tags == ["reasoning_rl", "Quantum Physics", "foundation", "Quantum Computing", "RLVR"]
    assert overview.tags == brief.suggested_tags
    assert updates["tags"] == [*brief.suggested_tags, "My Topic"]

    brief, _, updates = pipeline._build_prescan_models(
        {"domain": "Frontier"}, paper=paper, tex_macros={},
    )
    assert brief.domain == "frontier"
    assert updates["tags"] == ["frontier", "Quantum Computing", "My Topic"]


async def test_pipeline_truncation_split_duplicate_ids_open_domain_tags_empty_glossary_and_retry_selection(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "pipe_audit.db")
    await db.init_db()
    try:
        await db.update_settings(SettingsUpdate(enabled_glossary_categories=[]))
        paper = await db.create_paper(
            canonical_key="arxiv:2612.90002",
            input_raw="2612.90002",
            input_kind="arxiv_id",
            title="Truncation & Duplicate ID Paper",
        )
        paper_detail = await db.get_paper(paper.id)
        assert paper_detail is not None

        # 1. Open-domain `domain_tags` preserves non-CS academic domains while normalizing known tags
        prescan_pipe = TranslationPipeline(db, LLMClient(db.get_settings))
        brief, overview, updates = prescan_pipe._build_prescan_models(
            {
                "domain": "Quantum Physics",
                "domain_tags": ["llm", "Quantum Computing", "Computational Biology"],
                "brief": {
                    "summary_zh": "量子计算与计算生物学交叉研究。",
                },
                "overview": {"one_line_summary": "测试"},
            },
            paper=paper_detail,
            tex_macros={},
        )
        assert brief.domain == "Quantum Physics"
        assert brief.suggested_tags == [
            "Quantum Physics",
            "Quantum Computing",
            "Computational Biology",
        ]
        assert overview.tags == brief.suggested_tags
        assert updates["tags"] == brief.suggested_tags

        # 2. Empty `enabled_glossary_categories=[]` loads 0 DB glossary terms in pipeline
        blocks = [
            PaperBlock(
                paper_id=paper.id,
                block_id="b_0001",
                order_index=0,
                section_id="sec_1",
                section_title="1 Method",
                kind="paragraph",
                en_html="<p>First paragraph describes routing latency of 12 ms across 4 GPUs.</p>",
                en_text="First paragraph describes routing latency of 12 ms across 4 GPUs.",
                en_plain="First paragraph describes routing latency of 12 ms across 4 GPUs.",
            ),
            PaperBlock(
                paper_id=paper.id,
                block_id="b_0002",
                order_index=1,
                section_id="sec_1",
                section_title="1 Method",
                kind="paragraph",
                en_html="<p>Second paragraph reports 94.5% accuracy with 2 layers.</p>",
                en_text="Second paragraph reports 94.5% accuracy with 2 layers.",
                en_plain="Second paragraph reports 94.5% accuracy with 2 layers.",
            ),
        ]
        await db.replace_paper_blocks(paper.id, blocks)

        calls: list[tuple[str, list[str]]] = []
        valid_ids = {"b_0001", "b_0002"}
        any_id_re = re.compile(r'<(?:block|item)\s+id=["\']([^"\']+)["\']', re.IGNORECASE)

        class _SplitAndDupeLLM:
            async def complete(
                self,
                *,
                stage: ModelStage,
                system_prompt: str,
                user_prompt: str,
                temperature: float | None = None,
                max_tokens: int | None = None,
                model_override: str | None = None,
            ) -> LLMResult:
                ids: list[str] = []
                for bid in any_id_re.findall(user_prompt):
                    if bid in valid_ids and bid not in ids:
                        ids.append(bid)
                calls.append((stage, ids))
                if stage == "translate":
                    # Multi-block call returns truncated output -> pipeline MUST split into single-block calls!
                    if ids == ["b_0001", "b_0002"]:
                        return LLMResult(
                            '<block id="b_0001">截断半句</block>',
                            "mock-tr",
                            finish_reason="length",
                        )
                    if ids == ["b_0001"]:
                        return LLMResult(
                            '<block id="b_0001">第一段描述了在 4 张 GPU 上 12 毫秒的路由延迟。</block>',
                            "mock-tr",
                            finish_reason="stop",
                        )
                    if ids == ["b_0002"]:
                        return LLMResult(
                            '<block id="b_0002">第二段报告了使用两层网络达到 94.5% 的准确率。</block>',
                            "mock-tr",
                            finish_reason="stop",
                        )
                if stage == "polish":
                    # Multi-block polish returns duplicate b_0001 tags -> b_0001 MUST NOT silently accept dupe
                    if ids == ["b_0001", "b_0002"]:
                        return LLMResult(
                            '<block id="b_0001">重复A</block>'
                            '<block id="b_0001">重复B</block>'
                            '<block id="b_0002">第二段报告两层网络实现了 94.5% 的准确率。</block>',
                            "mock-pol",
                            finish_reason="stop",
                        )
                    if ids == ["b_0001"]:
                        return LLMResult(
                            '<block id="b_0001">第一段精校：4 张 GPU 上路由延迟为 12 毫秒。</block>',
                            "mock-pol",
                            finish_reason="stop",
                        )
                return LLMResult("", "mock", finish_reason="stop")

        pipeline = TranslationPipeline(db, _SplitAndDupeLLM())  # type: ignore[arg-type]
        merged = await pipeline._load_merged_glossary(None)
        assert merged == []

        tr_stats = await pipeline.run_translate_html(paper.id)
        assert tr_stats["failed"] == 0
        # Confirmed split happened after finish_reason="length" on ["b_0001", "b_0002"]
        tr_calls = [ids for st, ids in calls if st == "translate"]
        assert ["b_0001", "b_0002"] in tr_calls
        assert ["b_0001"] in tr_calls and ["b_0002"] in tr_calls
        b1_draft = await db.get_block(paper.id, "b_0001")
        assert b1_draft is not None and "12 毫秒" in (b1_draft.draft_zh or "")

        pol_stats = await pipeline.run_polish_html(paper.id)
        assert pol_stats["polished"] == 2
        b1_pol = await db.get_block(paper.id, "b_0001")
        assert b1_pol is not None and "第一段精校" in (b1_pol.polished_zh or "")

        # 3. Retry selection demotes CJK verbosity: concise retry passing deterministic hard checks
        #    MUST NOT be replaced by a verbose second retry purely for higher `zh_chars`!
        long_en = (
            "The sparse routing scheduler evaluates candidate blocks across distributed workers. "
            "Each worker measures queue depth carefully before dispatching tokens. "
            "The final pipeline achieves 12 ms latency across 4 GPUs without degradation."
        )
        soft_blk = PaperBlock(
            paper_id=paper.id,
            block_id="b_0099",
            order_index=99,
            section_id="sec_1",
            section_title="1 Method",
            kind="paragraph",
            en_html=f"<p>{long_en}</p>",
            en_text=long_en,
            en_plain=long_en,
        )
        # Initial draft fails framing, retry 1 is concise & passes all hard checks
        # (only soft compression warning: 18..25 CJK chars vs 34 EN words, NOT severe),
        # retry 2 is slightly longer fluff still in soft compression band -> retry 1 MUST win!
        retry_replies = [
            LLMResult(
                '<block id="b_0099">精炼译文：跨 4 张 GPU 实现 12 毫秒路由延迟，且无性能退化。</block>',
                "mock",
                finish_reason="stop",
            ),
            LLMResult(
                '<block id="b_0099">啰嗦译文：为了凑字数加了赘述，跨 4 张 GPU 达 12 毫秒延迟无退化。</block>',
                "mock",
                finish_reason="stop",
            ),
        ]

        class _RetryOrderLLM:
            async def complete(self, **kwargs: Any) -> LLMResult:
                return retry_replies.pop(0)

        retry_pipe = TranslationPipeline(db, _RetryOrderLLM())  # type: ignore[arg-type]
        chosen_zh, chosen_qa, retries_used = await retry_pipe._validate_and_retry_block(
            paper_id=paper.id,
            block=soft_blk,
            initial_zh='<block id="b_0099">残留包装的初稿。',
            prompt_prefix="",
            keep_terms=[],
            stage="translate",
            max_retries=2,
            record_retry_in_db=False,
        )
        assert retries_used >= 1
        assert chosen_zh is not None and "精炼译文" in chosen_zh
        assert not chosen_qa.has_hard_errors
    finally:
        await db.close()


@pytest.mark.parametrize(("base_url", "expected"), [
    ("http://localhost:11434/v1", False),
    ("http://LOCALHOST./v1", False),
    ("http://ollama.localhost:8000/v1", False),
    ("http://127.0.0.1:8000/v1", False),
    ("http://127.0.1.5:9000/v1", False),
    ("http://[::1]:8000/v1", False),
    ("http://[::ffff:127.0.0.1]:8000/v1", False),
    ("", False),
    ("https://api.openai.com/v1", True),
    ("https://api.anthropic.com/v1", True),
    ("https://generativelanguage.googleapis.com/v1beta/openai", True),
    ("https://openrouter.ai/api/v1", True),
    ("https://1.1.1.1/v1", True),
])
async def test_llm_and_babel_should_trust_env_matches_loopback_vs_remote(
    base_url: str, expected: bool,
) -> None:
    from backend.translator.llm_client import should_trust_env as llm_should_trust_env

    assert babel_worker.should_trust_env(base_url) is expected
    assert llm_should_trust_env(base_url) is expected

    async def get_settings() -> Settings:
        return Settings(base_url=base_url, default_model="mock")

    llm = LLMClient(get_settings)
    try:
        client = llm._get_client(base_url)
        assert client._trust_env is expected
        if base_url:
            # Verify switching between loopback and public URLs uses distinct trust_env clients
            opposite = "https://api.openai.com/v1" if not expected else "http://127.0.0.1:8000/v1"
            other_client = llm._get_client(opposite)
            assert other_client._trust_env is (not expected)
            assert other_client is not client
    finally:
        await llm.aclose()


def test_babel_worker_retry_after_and_exponential_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import datetime, timedelta, timezone
    from email.utils import format_datetime

    monkeypatch.setattr(babel_worker.random, "uniform", lambda a, b: b)

    # 1. Exponential backoff progression with jitter and 30s base cap
    assert babel_worker._compute_retry_delay(0) == pytest.approx(1.25)
    assert babel_worker._compute_retry_delay(1) == pytest.approx(2.5)
    assert babel_worker._compute_retry_delay(2) == pytest.approx(5.0)
    assert babel_worker._compute_retry_delay(5) == pytest.approx(31.0)
    assert babel_worker._compute_retry_delay(10) == pytest.approx(31.0)

    # 2. Numeric Retry-After (normal, over-cap -> 60s, negative/invalid -> fallback)
    def err_with_header(val: str) -> Exception:
        exc = RuntimeError("rate limited")
        exc.status_code = 429
        exc.response = SimpleNamespace(headers={"Retry-After": val})
        return exc

    assert babel_worker._compute_retry_delay(0, err_with_header("7")) == pytest.approx(7.0)
    assert babel_worker._compute_retry_delay(0, err_with_header("120")) == pytest.approx(60.0)
    assert babel_worker._compute_retry_delay(0, err_with_header("-5")) == pytest.approx(1.25)
    assert babel_worker._compute_retry_delay(0, err_with_header("garbage")) == pytest.approx(1.25)

    # 3. HTTP-date Retry-After (future within 60s, future > 60s capped at 60s, past -> 0.0)
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    future_15 = format_datetime(now + timedelta(seconds=15), usegmt=True)
    future_300 = format_datetime(now + timedelta(seconds=300), usegmt=True)
    past_10 = format_datetime(now - timedelta(seconds=10), usegmt=True)
    assert babel_worker._compute_retry_delay(0, err_with_header(future_15), now=now) == pytest.approx(15.0)
    assert babel_worker._compute_retry_delay(0, err_with_header(future_300), now=now) == pytest.approx(60.0)
    assert babel_worker._compute_retry_delay(0, err_with_header(past_10), now=now) == pytest.approx(0.0)

    # 4. End-to-end _request_completion invokes sleep with Retry-After on 429 and backoff on 503
    sleeps: list[float] = []
    monkeypatch.setattr(babel_worker.time, "sleep", sleeps.append)

    attempts = {"n": 0}

    def create(*, model: str, stream: bool, **_: Any):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise err_with_header("9")
        if attempts["n"] == 2:
            exc = RuntimeError("service unavailable")
            exc.status_code = 503
            raise exc
        return iter([SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="译文"), finish_reason="stop")])])

    class BaseTranslator:
        model = "primary"
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

        def prompt(self, text: str) -> list[dict[str, str]]:
            return [{"role": "user", "content": text}]

    translator = build_safe_openai_translator_class(BaseTranslator, fallback_model="backup")()
    assert translator.do_translate("source") == "译文"
    assert sleeps == [pytest.approx(9.0)]


def test_safe_openai_translator_parameterizes_both_rich_text_placeholders() -> None:
    import re

    class BaseTranslator:
        def get_rich_text_left_placeholder(self, placeholder_id: int | str) -> tuple[str, str]:
            return f"<style id='{placeholder_id}'>", rf"<\s*style\s*id\s*=\s*'\s*{placeholder_id}\s*'\s*>"

        def get_rich_text_right_placeholder(self, placeholder_id: int | str) -> tuple[str, str]:
            return "</style>", r"<\s*\/\s*style\s*>"

    translator = build_safe_openai_translator_class(BaseTranslator)()
    left_tag, left_pat = translator.get_rich_text_left_placeholder(1)
    right_tag, right_pat = translator.get_rich_text_right_placeholder(1)
    assert left_tag == "<b1>" and right_tag == "</b1>"
    assert re.fullmatch(left_pat, "<b1>") and re.fullmatch(left_pat, "< b 1 >")
    assert re.fullmatch(right_pat, "</b1>") and re.fullmatch(right_pat, "< / b 1 >")
    assert not re.search(f"{left_pat}|{right_pat}", "<style>body{}</style>", re.IGNORECASE)
    assert not re.search(f"{left_pat}|{right_pat}", "<b2>text</b2>", re.IGNORECASE)

    # Generic wildcard pattern used by BabelDOC Rust engine before per-id checks.
    _, wild_left = translator.get_rich_text_left_placeholder(r"\d+")
    _, wild_right = translator.get_rich_text_right_placeholder(r"\d+")
    assert re.search(wild_left, "<b42>") and re.search(wild_right, "</b42>")
    assert not re.search(wild_right, "</style>")
