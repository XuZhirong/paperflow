"""Async OpenAI-compatible LLM client with adaptive concurrency, retries, and model fallback."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import random
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterator
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from contextvars import ContextVar
from typing import Any, Literal

import httpx

from ..config import DEFAULT_LLM_CONCURRENCY
from ..credentials import redact_secret_text
from ..schemas import ModelInfo, ModelStage, Settings
from .babel_worker import should_trust_env
from .provenance import normalize_llm_usage, record_llm_usage
from .provider import (
    DEFAULT_REASONING_EFFORT,
    FALLBACK_SERVER_ERRORS,
    FALLBACK_TRANSIENT_RETRIES,
    ChatParameterProbe,
    ChatParameterSupport,
    chat_error_text,
    is_vision_rejection,
    normalize_finish_reason,
    provider_error_details,
)

logger = logging.getLogger(__name__)

LLMStage = ModelStage | Literal["compare", "vlm_parse"]
ChatMessages = list[dict[str, str | list[dict[str, Any]]]]

_LLM_PRIORITY: ContextVar[int | None] = ContextVar("llm_priority", default=None)
_DEFAULT_STREAM_STAGES = frozenset({"prescan", "translate", "polish", "companion", "compare", "vlm_parse"})


class LLMPriority:
    """A shared lane for a task group whose queued requests may be promoted."""

    def __init__(self, lane: int) -> None:
        self.lane = lane

    def promote(self, lane: int) -> None:
        self.lane = min(self.lane, lane)


_LLM_PRIORITY_SCOPE: ContextVar[LLMPriority | None] = ContextVar("llm_priority_scope", default=None)


@contextmanager
def llm_priority(lane: int | LLMPriority, *, if_unset: bool = False) -> Iterator[None]:
    """Set the priority lane for completions in this context and its child tasks."""
    if if_unset and _LLM_PRIORITY.get() is not None:
        yield
        return
    scope = lane if isinstance(lane, LLMPriority) else None
    scope_token = _LLM_PRIORITY_SCOPE.set(scope)
    token = _LLM_PRIORITY.set(scope.lane if scope is not None else lane)
    try:
        yield
    finally:
        _LLM_PRIORITY.reset(token)
        _LLM_PRIORITY_SCOPE.reset(scope_token)


async def gather_cancellable[T](*work: Awaitable[T]) -> list[T]:
    """Cancel and drain sibling work when one child fails or is cancelled."""
    tasks = [asyncio.ensure_future(item) for item in work]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


async def with_cancel_event[T](work: Coroutine[Any, Any, T], event: asyncio.Event | None) -> T:
    if event is None:
        return await work
    if event.is_set():
        work.close()
        raise asyncio.CancelledError
    task = asyncio.create_task(work)
    watcher = asyncio.create_task(event.wait())
    try:
        await asyncio.wait((task, watcher), return_when=asyncio.FIRST_COMPLETED)
        if event.is_set():
            raise asyncio.CancelledError
        return task.result()
    finally:
        task.cancel()
        watcher.cancel()
        await asyncio.gather(task, watcher, return_exceptions=True)


_STREAM_RETRY_STATUS_CODES: frozenset[int] = frozenset({504, 524})
_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503}) | _STREAM_RETRY_STATUS_CODES
_AUTH_STATUS_CODES: frozenset[int] = frozenset({401, 403})
_MODEL_DISCOVERY_CACHE_TTL_SEC: float = 60.0


class LLMError(RuntimeError):
    """Base exception for LLM configuration, requests, and inference errors."""


class LLMConfigError(LLMError):
    """Raised when endpoint URL or model configuration is missing or invalid."""


class LLMAuthError(LLMError):
    """Raised on HTTP 401/403 authentication or authorization failures (never retried)."""

    def __init__(self, message: str, *, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


class LLMRateLimitError(LLMError):
    """Raised when HTTP 429 retries are exhausted."""


class LLMRequestError(LLMError):
    """Raised when non-auth HTTP or transport errors exhaust retries."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class LLMVisionUnsupportedError(LLMRequestError):
    """The provider rejected the image input format or model capability."""


class _InBandResponseError(LLMRequestError):
    """An in-band provider error, which is terminal unless its status is retryable."""

    def __init__(self, message: str, *, status_code: int | None, body: object) -> None:
        super().__init__(message, status_code=status_code)
        self.body = body


class _PrematureStreamEOF(httpx.RemoteProtocolError):
    """The provider closed a stream before signaling completion."""


def _is_retryable_status(status: int | None, *, in_band: bool = False) -> bool:
    return status in _RETRYABLE_STATUS_CODES or (
        in_band and (status is None or (500 <= status < 600 and status not in {501, 505}))
    )


class LLMResult(tuple[str, str]):
    """2-tuple `(content, model_used)` preserving `finish_reason` metadata for truncation checks."""

    finish_reason: str | None
    usage: dict[str, int]

    def __new__(
        cls,
        content: str,
        model_used: str,
        *,
        finish_reason: str | None = None,
        usage: dict[str, int] | None = None,
    ) -> LLMResult:
        obj = super().__new__(cls, (content, model_used))
        obj.finish_reason = finish_reason
        obj.usage = usage or {}
        return obj

    @property
    def content(self) -> str:
        return self[0]

    @property
    def model_used(self) -> str:
        return self[1]


def require_complete(result: tuple[str, str]) -> tuple[str, str]:
    if getattr(result, "finish_reason", None) == "length":
        raise LLMRequestError("The model truncated its response (finish_reason=length)")
    return result


class _AdaptiveConcurrencyLimiter:
    """Dynamic concurrency gate synced with `settings.llm_concurrency` plus 429 adaptive throttling."""

    def __init__(self, initial_limit: int = DEFAULT_LLM_CONCURRENCY) -> None:
        self._waiters: dict[asyncio.Future[None], tuple[int | LLMPriority, float]] = {}
        self._configured_limit = max(1, int(initial_limit))
        self._throttle_cap: int | None = None
        self._in_flight = 0
        self._rate_limit_streak = 0
        self._success_streak = 0
        self._last_throttle_ts = 0.0

    @property
    def configured_limit(self) -> int:
        return self._configured_limit

    @property
    def effective_limit(self) -> int:
        if self._throttle_cap is None:
            return self._configured_limit
        return max(1, min(self._configured_limit, self._throttle_cap))

    def _sync_limit(self, new_limit: int) -> None:
        clamped = max(1, int(new_limit))
        if clamped != self._configured_limit:
            self._configured_limit = clamped
            if self._throttle_cap is not None and self._throttle_cap >= clamped:
                self._throttle_cap = None

    def _wake_waiters(self) -> None:
        # These mutations never await, so granting and returning a slot are atomic on the loop.
        now = time.monotonic()

        def effective_lane(waiter: asyncio.Future[None]) -> int:
            priority, queued_at = self._waiters[waiter]
            lane = priority.lane if isinstance(priority, LLMPriority) else priority
            return min(lane, 1) if now - queued_at >= 5.0 else lane

        while self._waiters and self._in_flight < self.effective_limit:
            # Resolve lanes at grant time so existing waiters see promotions.
            # Dict insertion order preserves FIFO when two waiters have the same lane.
            waiter = min(self._waiters, key=effective_lane)
            del self._waiters[waiter]
            if not waiter.done():
                self._in_flight += 1
                waiter.set_result(None)

    async def sync_limit(self, new_limit: int) -> None:
        self._sync_limit(new_limit)
        self._wake_waiters()

    @asynccontextmanager
    async def acquire(self, configured_limit: int, priority: int | LLMPriority = 1) -> AsyncIterator[None]:
        self._sync_limit(configured_limit)
        waiter = asyncio.get_running_loop().create_future()
        self._waiters[waiter] = (priority, time.monotonic())
        self._wake_waiters()
        try:
            await waiter
        except asyncio.CancelledError:
            if waiter.cancelled():
                self._waiters.pop(waiter, None)
            else:
                # The grant beat cancellation, but the caller never entered the context.
                self._in_flight -= 1
            self._wake_waiters()
            raise
        try:
            yield
        finally:
            self._in_flight -= 1
            self._wake_waiters()

    async def record_rate_limit(self) -> int:
        """Temporarily reduce effective concurrency when HTTP 429 streaks occur."""
        self._rate_limit_streak += 1
        self._success_streak = 0
        self._last_throttle_ts = time.monotonic()
        current = self.effective_limit
        if self._rate_limit_streak >= 2 and current > 1:
            self._throttle_cap = max(1, current // 2)
            logger.warning(
                "LLM 429 streak (%d): throttling effective concurrency %d -> %d",
                self._rate_limit_streak,
                current,
                self._throttle_cap,
            )
        elif current >= 4 and self._throttle_cap is None and self._rate_limit_streak == 1:
            self._throttle_cap = current - 1
        return self.effective_limit

    async def record_success(self) -> None:
        """Gradually recover concurrency after consecutive successful requests."""
        self._rate_limit_streak = 0
        self._success_streak += 1
        if self._throttle_cap is None:
            return
        elapsed = time.monotonic() - self._last_throttle_ts
        if self._success_streak >= 4 or elapsed >= 20.0:
            next_cap = self._throttle_cap + 1
            self._success_streak = 0
            self._throttle_cap = None if next_cap >= self._configured_limit else next_cap
            self._wake_waiters()


def resolve_stage_model(settings: Settings, stage: str) -> str:
    """Resolve model name for any pipeline stage (including `compare`) with default fallback."""
    normalized = "companion" if stage == "compare" else stage
    if normalized in ("prescan", "translate", "polish", "companion"):
        return settings.resolve_model(normalized)  # type: ignore[arg-type]
    return settings.default_model.strip()


def _extract_error_detail(response: httpx.Response, api_key: str) -> str:
    fallback = f"HTTP {response.status_code}"
    try:
        payload = response.json()
    except ValueError:
        return redact_secret_text(response.text, api_key)[:300] or fallback

    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict):
            detail = err.get("message") or err.get("code") or err.get("type")
        else:
            detail = err.strip() if isinstance(err, str) else None
        detail = detail or payload.get("detail") or payload.get("message")
        if detail:
            return redact_secret_text(str(detail), api_key)[:400] or fallback
    return fallback


def _chat_error_text(response: httpx.Response) -> str:
    try:
        return chat_error_text(response.json())
    except ValueError:
        return response.text


async def _iter_sse_frames(response: httpx.Response) -> AsyncIterator[tuple[str, str]]:
    event = ""
    parts: list[str] = []
    async for line in response.aiter_lines():
        if not line:
            if parts:
                yield event, "\n".join(parts)
                parts.clear()
            event = ""
            continue
        field, _, value = line.partition(":")
        if field == "event":
            event = value.strip()
        elif field == "data":
            parts.append(value.removeprefix(" "))
    if parts:
        yield event, "\n".join(parts)


def _parse_in_band_error(payload: object, authorization: str) -> _InBandResponseError:
    status, message = provider_error_details(payload)
    detail = redact_secret_text(message or chat_error_text(payload), authorization.removeprefix("Bearer "))[:400]
    return _InBandResponseError(detail or "Upstream returned an in-band error", status_code=status, body=payload)


def _parse_retry_after(response: httpx.Response, max_backoff_sec: float) -> float | None:
    raw = response.headers.get("retry-after")
    if not raw:
        return None
    try:
        val = float(raw.strip())
    except ValueError:
        return None
    if val < 0:
        return None
    return min(val, max_backoff_sec)


def _extract_content_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text_val = item.get("text")
                if isinstance(text_val, str):
                    parts.append(text_val)
        return "".join(parts)
    if content is None:
        return ""
    return str(content)


def _extract_completion_text(payload: object) -> str:
    choices = payload.get("choices") if isinstance(payload, dict) else None
    if not isinstance(choices, list) or not choices:
        raise LLMRequestError("LLM response contained no choices")
    first = choices[0]
    if not isinstance(first, dict):
        raise LLMRequestError("Malformed choice object in LLM response")
    message = first.get("message")
    if not isinstance(message, dict) or not message:
        # Support legacy text completion fallback if proxy returned `text`
        if isinstance(first.get("text"), str):
            return first["text"]
        raise LLMRequestError("Malformed message object in LLM response")
    content = message.get("content")
    if content is not None and not isinstance(content, (str, list)):
        raise LLMRequestError("Malformed message content in LLM response")
    return _extract_content_text(content)


def _extract_finish_reason(payload: dict[str, Any]) -> str | None:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, dict):
        return None
    return normalize_finish_reason(first.get("finish_reason"))


def _parse_json_completion(response: httpx.Response, model: str, authorization: str) -> LLMResult:
    data = response.json()
    if isinstance(data, dict) and data.get("error") is not None:
        raise _parse_in_band_error(data, authorization)
    return LLMResult(
        _extract_completion_text(data), model, finish_reason=_extract_finish_reason(data),
        usage=normalize_llm_usage(data.get("usage") if isinstance(data, dict) else None),
    )


class LLMClient:
    """OpenAI-compatible async client with per-stage model selection and shared throttling."""

    def __init__(
        self,
        settings_getter: Callable[[], Awaitable[Settings]],
        *,
        timeout_sec: float = 300.0,
        max_retries: int = 4,
        base_backoff_sec: float = 1.0,
        max_backoff_sec: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings_getter = settings_getter
        self._timeout_sec = timeout_sec
        self._max_retries = max(0, int(max_retries))
        self._base_backoff_sec = max(0.05, float(base_backoff_sec))
        self._max_backoff_sec = max(self._base_backoff_sec, float(max_backoff_sec))
        self._limiter = _AdaptiveConcurrencyLimiter(DEFAULT_LLM_CONCURRENCY)
        self._external_client = client
        self._owned_clients: dict[bool, httpx.AsyncClient] = {}
        self._discovered_model_cache: dict[tuple[str, str], tuple[float, str]] = {}
        self._chat_parameter_support: dict[tuple[str, str], ChatParameterSupport] = {}
        self._chat_parameter_probes: dict[tuple[str, str], asyncio.Event] = {}

    def _get_client(self, base_url: str = "") -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        trust_env = should_trust_env(base_url)
        client = self._owned_clients.get(trust_env)
        if client is None or client.is_closed:
            client = httpx.AsyncClient(
                trust_env=trust_env,
                timeout=httpx.Timeout(
                    connect=15.0,
                    read=self._timeout_sec,
                    write=30.0,
                    pool=30.0,
                ),
                limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
            )
            self._owned_clients[trust_env] = client
        return client

    async def aclose(self) -> None:
        clients = list(self._owned_clients.values())
        self._owned_clients.clear()
        for client in clients:
            if not client.is_closed:
                await client.aclose()

    @staticmethod
    def _build_headers(settings: Settings) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        api_key = (settings.api_key or "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    @staticmethod
    def _normalize_base_url(settings: Settings) -> str:
        base_url = (settings.base_url or "").strip().rstrip("/")
        if not base_url:
            raise LLMConfigError("LLM base_url is empty; please configure it in Settings.")
        return base_url

    @staticmethod
    def _auth_fingerprint(settings: Settings) -> str:
        api_key = (settings.api_key or "").strip()
        if not api_key:
            return "noauth"
        return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]

    async def _resolve_effective_model(
        self,
        settings: Settings,
        stage: str,
        model_override: str | None = None,
    ) -> str:
        if model_override and model_override.strip():
            return model_override.strip()

        chosen = resolve_stage_model(settings, stage)
        if chosen:
            return chosen

        # Auto-discover first model from /models keyed by (base_url, auth_fingerprint)
        base_url = self._normalize_base_url(settings)
        cache_key = (base_url, self._auth_fingerprint(settings))
        cached = self._discovered_model_cache.get(cache_key)
        now = time.monotonic()
        if cached and (now - cached[0]) < _MODEL_DISCOVERY_CACHE_TTL_SEC:
            return cached[1]

        models = await self.list_models(settings)
        if models:
            discovered = models[0].id
            self._discovered_model_cache[cache_key] = (now, discovered)
            return discovered

        raise LLMConfigError(
            "No LLM model configured and /models returned an empty list. "
            "Set `default_model` in Settings before translating."
        )

    def _compute_backoff(self, attempt: int, retry_after: float | None = None) -> float:
        if retry_after is not None:
            return min(self._max_backoff_sec, retry_after + random.uniform(0.05, 0.35))
        exp_delay = min(self._max_backoff_sec, self._base_backoff_sec * (2**attempt))
        return exp_delay * random.uniform(0.65, 1.25)

    @asynccontextmanager
    async def _chat_response(
        self,
        *,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        capability_key: tuple[str, str],
        reasoning_effort: str | None,
        stream: bool,
        has_images: bool,
        concurrency_limit: int,
        priority: int | LLMPriority,
    ) -> AsyncIterator[tuple[httpx.Response, Callable[[], Awaitable[None]] | None]]:
        support = self._chat_parameter_support.setdefault(capability_key, {})
        probe = ChatParameterProbe(support, reasoning_effort=reasoning_effort, stream=stream)
        client = self._get_client(url)
        if stream:
            headers = {**headers, "Accept": "text/event-stream"}

        def release_probe() -> None:
            self._chat_parameter_probes.pop(capability_key).set()

        async with AsyncExitStack() as request_slot, AsyncExitStack() as probe_scope:
            while True:
                await request_slot.enter_async_context(self._limiter.acquire(concurrency_limit, priority))
                needs_probe = probe.needs_probe()
                if not needs_probe:
                    break
                active = self._chat_parameter_probes.get(capability_key)
                if active is None:
                    self._chat_parameter_probes[capability_key] = asyncio.Event()
                    probe_scope.callback(release_probe)
                    break
                # Keep the limiter's priority order, but return the slot while another request probes.
                await request_slot.aclose()
                await active.wait()
            parameters = probe.start()

            async def accept() -> None:
                probe.accept()
                await probe_scope.aclose()

            while True:
                async with client.stream(
                    "POST", url, headers=headers, json={**payload, "stream": stream, **parameters},
                ) as response:
                    if response.is_error:
                        await response.aread()
                        if needs_probe and response.status_code in {400, 422}:
                            retry = probe.retry(
                                response.status_code, _chat_error_text(response), has_images=has_images,
                            )
                            if retry is not None:
                                parameters = retry
                                continue
                        response.raise_for_status()
                    yield response, accept if response.is_success and needs_probe else None
                    return

    @staticmethod
    async def _parse_stream_completion(
        response: httpx.Response, model: str, authorization: str,
        accept: Callable[[], Awaitable[None]] | None,
    ) -> LLMResult:
        parts: list[str] = []
        finish_reason: str | None = None
        saw_done = False
        usage: dict[str, int] = {}
        async for event, chunk in _iter_sse_frames(response):
            chunk = chunk.strip()
            if chunk == "[DONE]" and event != "error":
                saw_done = True
                break
            if not chunk and event != "error":
                continue
            try:
                data = json.loads(chunk)
            except ValueError:
                if event != "error":
                    raise
                data = chunk
            if event == "error" or (isinstance(data, dict) and data.get("error") is not None):
                error = _parse_in_band_error(data, authorization)
                logger.warning("LLM stream error on %s (status=%s): %s", model, error.status_code, error)
                raise error
            if not isinstance(data, dict):
                raise LLMRequestError("Malformed chunk in LLM stream")
            usage = normalize_llm_usage(data.get("usage")) or usage
            choices = data.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                continue
            delta = choices[0].get("delta")
            text = ""
            if isinstance(delta, dict):
                if isinstance(content := delta.get("content"), (str, list)):
                    text = _extract_content_text(content)
                    parts.append(text)
                reasoning = delta.get("reasoning_content") or delta.get("reasoning")
            else:
                reasoning = None
            finish_reason = _extract_finish_reason(data) or finish_reason
            if accept is not None and (text or reasoning or finish_reason in {"stop", "length"}):
                await accept()
                accept = None
        if not saw_done and finish_reason is None:
            raise _PrematureStreamEOF("LLM stream ended prematurely before completion")
        return LLMResult("".join(parts), model, finish_reason=finish_reason, usage=usage)

    async def _complete_with_model(
        self,
        *,
        settings: Settings,
        stage: str,
        base_url: str,
        model: str,
        messages: ChatMessages,
        temperature: float | None,
        max_tokens: int | None,
        reasoning_effort: str | None,
        prefer_stream: bool,
        max_retries: int,
        priority: int | LLMPriority,
        transient_max_retries: int | None = None,
    ) -> LLMResult:
        url = f"{base_url}/chat/completions"
        headers = self._build_headers(settings)
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        attempt = 0
        transient_failures = 0
        use_stream = prefer_stream
        has_images = any(
            part.get("type") == "image_url"
            for message in messages
            if isinstance(parts := message.get("content"), list)
            for part in parts
        )

        while True:
            started = time.perf_counter()
            result = None
            try:
                try:
                    async with self._chat_response(
                        url=url,
                        headers=headers,
                        payload=payload,
                        capability_key=(base_url, model),
                        reasoning_effort=reasoning_effort,
                        stream=use_stream,
                        has_images=has_images,
                        concurrency_limit=settings.llm_concurrency,
                        priority=priority,
                    ) as (response, accept):
                        media_type = response.headers.get("content-type", "").partition(";")[0].strip().lower()
                        authorization = headers.get("Authorization", "")
                        if use_stream and media_type != "application/json":
                            result = await self._parse_stream_completion(
                                response, model, authorization, accept,
                            )
                        else:
                            await response.aread()
                            result = _parse_json_completion(response, model, authorization)
                            if accept is not None:
                                await accept()
                finally:
                    record_llm_usage(
                        stage, result.usage if result is not None else None,
                        (time.perf_counter() - started) * 1000,
                    )
            except (httpx.HTTPStatusError, _InBandResponseError) as exc:
                response = exc.response if isinstance(exc, httpx.HTTPStatusError) else None
                status = response.status_code if response is not None else exc.status_code
                detail = _extract_error_detail(response, settings.api_key) if response is not None else str(exc)
                if has_images and status in {400, 422, None} and is_vision_rejection(
                    _chat_error_text(response) if response is not None else chat_error_text(exc.body)
                ):
                    raise LLMVisionUnsupportedError(
                        f"Model {model} rejected image input", status_code=status
                    ) from exc
                if status in _AUTH_STATUS_CODES:
                    raise LLMAuthError(
                        f"LLM authentication failed (HTTP {status}) for {base_url}: {detail}. "
                        "Please check your API key and permissions in Settings.",
                        status_code=status,
                    ) from exc

                if status == 429:
                    await self._limiter.record_rate_limit()
                    if attempt >= max_retries:
                        raise LLMRateLimitError(
                            f"LLM rate limit (HTTP 429) for model {model}: {detail}"
                        ) from exc
                    retry_after = _parse_retry_after(response, self._max_backoff_sec) if response is not None else None
                    delay = self._compute_backoff(attempt, retry_after=retry_after)
                    logger.warning(
                        "LLM 429 on %s (attempt %d/%d, effective concurrency=%d): retrying in %.2fs",
                        model,
                        attempt + 1,
                        max_retries + 1,
                        self._limiter.effective_limit,
                        delay,
                    )
                elif _is_retryable_status(status, in_band=response is None):
                    if status in FALLBACK_SERVER_ERRORS:
                        transient_failures += 1
                    if attempt >= max_retries or (
                        transient_max_retries is not None and transient_failures > transient_max_retries
                    ):
                        raise LLMRequestError(
                            f"LLM server error (HTTP {status}) for model {model}: {detail}",
                            status_code=status,
                        ) from exc
                    if not use_stream and status in _STREAM_RETRY_STATUS_CODES:
                        logger.warning("LLM HTTP %d on %s; retrying with streaming", status, model)
                        use_stream = True
                        attempt += 1
                        continue
                    delay = self._compute_backoff(attempt)
                    remaining_retries = max_retries - attempt
                    if transient_max_retries is not None and status in FALLBACK_SERVER_ERRORS:
                        remaining_retries = min(
                            remaining_retries,
                            transient_max_retries - transient_failures + 1,
                        )
                    logger.warning(
                        "LLM HTTP %d on %s (attempt %d/%d): retrying in %.2fs",
                        status,
                        model,
                        attempt + 1,
                        attempt + 1 + remaining_retries,
                        delay,
                    )
                else:
                    if isinstance(exc, _InBandResponseError):
                        raise
                    raise LLMRequestError(
                        f"LLM request rejected (HTTP {status}) for model {model}: {detail}",
                        status_code=status,
                    ) from exc
                attempt += 1
                await asyncio.sleep(delay)
                continue
            except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError) as exc:
                detail = redact_secret_text(str(exc), settings.api_key)
                last_error = LLMRequestError(
                    f"Transient transport error calling {model} at {url}: {detail}"
                )
                transient_failures += 1
                if attempt < max_retries and (
                    transient_max_retries is None or transient_failures <= transient_max_retries
                ):
                    if not use_stream and isinstance(exc, httpx.ReadTimeout):
                        logger.warning("LLM read timeout on %s; retrying with streaming", model)
                        use_stream = True
                        attempt += 1
                        continue
                    delay = self._compute_backoff(attempt)
                    logger.warning(
                        "LLM transport error on %s (attempt %d/%d): %s; retrying in %.2fs",
                        model,
                        attempt + 1,
                        max_retries + 1,
                        detail,
                        delay,
                    )
                    attempt += 1
                    await asyncio.sleep(delay)
                    continue
                raise last_error from exc
            except (ValueError, RecursionError, LLMRequestError) as exc:
                if attempt < max_retries:
                    delay = self._compute_backoff(attempt)
                    attempt += 1
                    await asyncio.sleep(delay)
                    continue
                raise LLMRequestError(f"Failed to parse completion from {model}: {exc}") from exc

            if not result.content.strip():
                if attempt < max_retries:
                    if "max_tokens" in payload:
                        dropped_limit = payload.pop("max_tokens")
                        logger.warning(
                            "Model %s returned empty completion text (finish_reason=%s, max_tokens=%s); "
                            "dropping max_tokens and retrying (attempt %d/%d)",
                            model,
                            result.finish_reason or "unknown",
                            dropped_limit,
                            attempt + 1,
                            max_retries + 1,
                        )
                        attempt += 1
                        continue
                    delay = self._compute_backoff(attempt)
                    attempt += 1
                    await asyncio.sleep(delay)
                    continue
                raise LLMRequestError(f"Model {model} returned empty completion text")

            if result.finish_reason == "length":
                logger.warning(
                    "Model %s returned truncated completion (finish_reason=length, chars=%d, max_tokens=%s)",
                    model,
                    len(result.content),
                    payload.get("max_tokens"),
                )

            await self._limiter.record_success()
            return result

    async def complete(
        self,
        *,
        stage: LLMStage,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model_override: str | None = None,
        messages: ChatMessages | None = None,
        prefer_stream: bool | None = None,
        max_retries: int | None = None,
        reasoning_effort: str | None = DEFAULT_REASONING_EFFORT,
    ) -> LLMResult:
        """Run a chat completion for `stage`. Pass None or an empty effort to omit it."""
        priority = _LLM_PRIORITY_SCOPE.get() or _LLM_PRIORITY.get()
        if priority is None:
            priority = 0 if stage in ("companion", "compare") else 1
        if prefer_stream is None:
            prefer_stream = stage in _DEFAULT_STREAM_STAGES
        settings = await self._settings_getter()
        await self._limiter.sync_limit(settings.llm_concurrency)
        base_url = self._normalize_base_url(settings)
        primary_model = await self._resolve_effective_model(settings, stage, model_override)

        retries = self._max_retries if max_retries is None else max(0, max_retries)
        req_messages: ChatMessages
        if messages is not None:
            req_messages = messages
        else:
            req_messages = []
            if system_prompt:
                req_messages.append({"role": "system", "content": system_prompt})
            req_messages.append({"role": "user", "content": user_prompt})

        fallback_model = (settings.fallback_model or "").strip()
        pinned_override = isinstance(model_override, str) and bool(model_override.strip())
        stage_default_model = resolve_stage_model(settings, stage)
        if not stage_default_model:
            discovery = self._discovered_model_cache.get((base_url, self._auth_fingerprint(settings)))
            if discovery is not None:
                stage_default_model = discovery[1]
        suppress_fallback = pinned_override and primary_model != stage_default_model
        can_fallback = bool(not suppress_fallback and fallback_model and fallback_model != primary_model)

        try:
            return await self._complete_with_model(
                settings=settings,
                stage=stage,
                base_url=base_url,
                model=primary_model,
                messages=req_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                prefer_stream=prefer_stream,
                max_retries=retries,
                priority=priority,
                transient_max_retries=FALLBACK_TRANSIENT_RETRIES if can_fallback else None,
            )
        except (LLMAuthError, LLMConfigError):
            raise
        except LLMError as primary_exc:
            if not can_fallback:
                raise
            logger.warning(
                "Primary model %s failed for stage=%s (%s); switching to fallback model %s",
                primary_model, stage, primary_exc, fallback_model,
            )
            try:
                return await self._complete_with_model(
                    settings=settings,
                    stage=stage,
                    base_url=base_url,
                    model=fallback_model,
                    messages=req_messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    reasoning_effort=reasoning_effort,
                    prefer_stream=prefer_stream,
                    max_retries=retries,
                    priority=priority,
                )
            except LLMVisionUnsupportedError:
                if not (
                    isinstance(primary_exc, LLMRateLimitError)
                    or (
                        isinstance(primary_exc, LLMRequestError)
                        and not isinstance(primary_exc, LLMVisionUnsupportedError)
                        and _is_retryable_status(primary_exc.status_code, in_band=True)
                    )
                ):
                    raise
            raise

    async def list_models(self, settings: Settings | None = None) -> list[ModelInfo]:
        """Query `{base_url}/models` honoring proxy env for remote APIs and optional Bearer auth."""
        active_settings = settings or await self._settings_getter()
        base_url = self._normalize_base_url(active_settings)
        url = f"{base_url}/models"
        headers = self._build_headers(active_settings)
        client = self._get_client(base_url)

        try:
            response = await client.get(url, headers=headers, timeout=20.0)
        except httpx.HTTPError as exc:
            raise LLMRequestError(f"Failed to query models at {url}: {exc}") from exc

        if response.status_code >= 400:
            detail = _extract_error_detail(response, active_settings.api_key)
            if response.status_code in _AUTH_STATUS_CODES:
                raise LLMAuthError(
                    f"LLM authentication failed (HTTP {response.status_code}) querying {url}: {detail}",
                    status_code=response.status_code,
                )
            if response.status_code == 429:
                raise LLMRateLimitError(f"LLM rate limit (HTTP 429) querying {url}: {detail}")
            raise LLMRequestError(
                f"Failed to list models (HTTP {response.status_code}) from {url}: {detail}",
                status_code=response.status_code,
            )

        try:
            payload = response.json()
        except Exception as exc:
            raise LLMRequestError(f"Invalid JSON returned from {url}: {exc}") from exc

        raw_items: list[Any]
        if isinstance(payload, dict) and isinstance(payload.get("data"), list):
            raw_items = payload["data"]
        elif isinstance(payload, list):
            raw_items = payload
        else:
            raw_items = []

        seen: set[str] = set()
        models: list[ModelInfo] = []
        for item in raw_items:
            if isinstance(item, dict):
                mid = str(item.get("id") or "").strip()
                owned_by = str(item.get("owned_by") or "").strip()
            elif isinstance(item, str):
                mid = item.strip()
                owned_by = ""
            else:
                continue
            if mid and mid not in seen:
                seen.add(mid)
                models.append(ModelInfo(id=mid, owned_by=owned_by))

        models.sort(key=lambda m: m.id.lower())
        return models
