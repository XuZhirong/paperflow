"""Optional parameter negotiation across async completions and BabelDOC."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from backend.schemas import Settings
from backend.translator import babel_worker
from backend.translator.llm_client import (
    LLMClient,
    LLMRequestError,
    LLMVisionUnsupportedError,
)

EFFORT = "reasoning_effort"
USAGE = "stream_options"
BOTH = frozenset({EFFORT, USAGE})
TRANSLATED = {"choices": [{"message": {"content": "译文"}, "finish_reason": "stop"}]}
COMMON = {"stage": "translate", "system_prompt": "", "user_prompt": "source"}
IMAGE_MESSAGES = [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,A"}},
]}]


def _settings(*, concurrency: int = 6) -> AsyncMock:
    return AsyncMock(return_value=Settings(
        base_url="https://mock.example/v1", default_model="model", llm_concurrency=concurrency,
    ))


def _parameters(payload: dict[str, Any]) -> frozenset[str]:
    if EFFORT in payload:
        assert payload[EFFORT] == "medium"
    if USAGE in payload:
        assert payload[USAGE] == {"include_usage": True}
    return BOTH.intersection(payload)


@pytest.mark.parametrize(("rejected", "named", "probing"), [
    (set(), True, []),
    ({EFFORT}, True, [BOTH]),
    ({USAGE}, True, [BOTH]),
    (BOTH, True, [BOTH, {USAGE}]),
    ({EFFORT}, False, [BOTH]),
    ({USAGE}, False, [BOTH, {USAGE}]),
    (BOTH, False, [BOTH, {USAGE}, {EFFORT}]),
])
async def test_stream_parameters_probe_once_under_concurrency(
    rejected: set[str], named: bool, probing: list[set[str]],
) -> None:
    requests: list[frozenset[str]] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["stream"] is True and payload["temperature"] == 0.2
        sent = _parameters(payload)
        requests.append(sent)
        await asyncio.sleep(0)
        if refused := sorted(sent & rejected):
            body = {"error": {"message": "Unsupported parameter", "param": refused[0]}} if named else {
                "detail": [{"msg": "Invalid request", "input": payload}],
            }
            return httpx.Response(422, json=body)
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text=(
            'data: {"choices":[{"delta":{"content":"译文"},"finish_reason":"stop"}]}\n\n'
            'data: [DONE]\n\n'
        ))

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        llm = LLMClient(_settings(concurrency=4), client=http, max_retries=0)
        results = await asyncio.wait_for(asyncio.gather(*(
            llm.complete(**COMMON, temperature=0.2) for _ in range(4)
        )), timeout=3)
    assert [result.content for result in results] == ["译文"] * 4
    assert requests == [*probing, *([BOTH - rejected] * 4)]


async def test_nonstream_probe_is_shared_with_stream_and_scoped_by_endpoint_and_model() -> None:
    requests: list[tuple[str, str, frozenset[str]]] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        sent = _parameters(payload)
        requests.append((request.url.host, payload["model"], sent))
        await asyncio.sleep(0)
        if request.url.host == "first.example" and payload["model"] == "legacy" and EFFORT in sent:
            return httpx.Response(400, text="Unsupported parameter: reasoning_effort")
        return httpx.Response(200, json=TRANSLATED)

    settings = AsyncMock(return_value=Settings(
        base_url="https://first.example/v1", default_model="legacy", llm_concurrency=3,
    ))
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        llm = LLMClient(settings, client=http, max_retries=0)
        results = await asyncio.wait_for(asyncio.gather(*(
            llm.complete(**COMMON, prefer_stream=False) for _ in range(3)
        )), timeout=3)
        assert [result.content for result in results] == ["译文"] * 3
        await llm.complete(**COMMON)
        await llm.complete(**COMMON, prefer_stream=False, model_override="modern")
        settings.return_value = Settings(base_url="https://second.example/v1", default_model="legacy")
        await llm.complete(**COMMON, prefer_stream=False)
    assert requests == [
        ("first.example", "legacy", {EFFORT}),
        *([("first.example", "legacy", set())] * 3),
        ("first.example", "legacy", {USAGE}),
        ("first.example", "modern", {EFFORT}),
        ("second.example", "legacy", {EFFORT}),
    ]


async def test_reasoning_effort_override_disable_and_value_specific_cache() -> None:
    received: list[str | None] = []

    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        received.append(payload.get(EFFORT))
        assert USAGE not in payload and (EFFORT not in payload or payload[EFFORT])
        if payload.get(EFFORT) == "high":
            return httpx.Response(400, json={"error": {"message": "Unsupported reasoning effort value"}})
        return httpx.Response(200, json=TRANSLATED)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        llm = LLMClient(_settings(), client=http, max_retries=0)
        await llm.complete(**COMMON, prefer_stream=False)
        for effort in (None, "", " \t", " low ", "high", "high", "medium"):
            await llm.complete(**COMMON, prefer_stream=False, reasoning_effort=effort)
    assert received == ["medium", None, None, None, "low", "high", None, None, "medium"]


@pytest.mark.parametrize(("status", "once"), [(400, False), (422, True)])
async def test_warm_parameters_are_retained_on_unrelated_errors(status: int, once: bool) -> None:
    requests: list[frozenset[str]] = []
    failed = False

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal failed
        payload = json.loads(request.content)
        requests.append(_parameters(payload))
        if payload["messages"][-1]["content"] == "bad input" and (not once or not failed):
            failed = True
            return httpx.Response(status, json={"error": {"message": "Invalid input"}})
        return httpx.Response(200, json=TRANSLATED)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        llm = LLMClient(_settings(), client=http, max_retries=0)
        await llm.complete(**COMMON)
        with pytest.raises(LLMRequestError) as failure:
            await llm.complete(**{**COMMON, "user_prompt": "bad input"})
        assert failure.value.status_code == status
        await llm.complete(**COMMON)
    assert requests == [BOTH] * 3


async def test_partial_cache_retries_only_the_unknown_parameter() -> None:
    requests: list[frozenset[str]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent = _parameters(json.loads(request.content))
        requests.append(sent)
        if USAGE in sent:
            return httpx.Response(422, text="Invalid request")
        return httpx.Response(200, json=TRANSLATED)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        llm = LLMClient(_settings(), client=http, max_retries=0)
        await llm.complete(**COMMON, prefer_stream=False)
        await llm.complete(**COMMON)
        await llm.complete(**COMMON)
    assert requests == [{EFFORT}, BOTH, {EFFORT}, {EFFORT}]


@pytest.mark.parametrize(("reject_effort", "reasoning_field"), [
    (False, "reasoning_content"), (True, "reasoning"),
])
async def test_probe_releases_slot_while_waiting_and_wakes_on_reasoning(
    reject_effort: bool, reasoning_field: str,
) -> None:
    first_started = asyncio.Event()
    other_started = asyncio.Event()
    reading_body = asyncio.Event()
    allow_reasoning = asyncio.Event()
    next_started = asyncio.Event()
    first_requests: list[frozenset[str]] = []

    class WaitingStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
            reading_body.set()
            await allow_reasoning.wait()
            frame = {"choices": [{"delta": {reasoning_field: "generating"}}]}
            yield f"data: {json.dumps(frame)}\n\n".encode()
            await next_started.wait()
            yield b'data: {"choices":[{"delta":{"content":"done"},"finish_reason":"stop"}]}\n\n'

    async def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if payload["model"] == "other":
            other_started.set()
        elif payload["messages"][-1]["content"] == "first":
            first_requests.append(_parameters(payload))
            if len(first_requests) == 1:
                first_started.set()
                await other_started.wait()
                if reject_effort:
                    return httpx.Response(422, json={"error": {"param": EFFORT}})
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=WaitingStream())
        else:
            next_started.set()
        return httpx.Response(200, json=TRANSLATED)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        llm = LLMClient(_settings(concurrency=2), client=http, max_retries=0)
        async with asyncio.timeout(3), asyncio.TaskGroup() as work:
            first = work.create_task(llm.complete(**{**COMMON, "user_prompt": "first"}))
            await first_started.wait()
            work.create_task(llm.complete(**COMMON))
            await asyncio.sleep(0)
            work.create_task(llm.complete(**COMMON, model_override="other"))
            await reading_body.wait()
            assert not next_started.is_set()
            assert not llm._chat_parameter_support[("https://mock.example/v1", "model")]
            allow_reasoning.set()
        assert first.result().content == "done"
        assert not llm._chat_parameter_probes
    assert first_requests == ([BOTH, {USAGE}] if reject_effort else [BOTH])


@pytest.mark.parametrize("status", [400, 504])
async def test_failed_probes_do_not_cache_and_timeouts_keep_medium(status: int) -> None:
    requests: list[frozenset[str]] = []
    failing = True

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(_parameters(json.loads(request.content)))
        if failing:
            return httpx.Response(status, json={"error": {"message": "Provider rejected the request"}})
        return httpx.Response(200, json=TRANSLATED)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        llm = LLMClient(_settings(), client=http, max_retries=0)
        with pytest.raises(LLMRequestError) as failure:
            await llm.complete(**COMMON)
        assert failure.value.status_code == status
        failing = False
        await llm.complete(**COMMON)
    assert requests == ([BOTH, {USAGE}, {EFFORT}, set(), BOTH] if status == 400 else [BOTH, BOTH])


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("body", [
    {"detail": [
        {"loc": ["body", "messages", "image_url"], "msg": "Unsupported input"},
        {"loc": ["body", EFFORT], "msg": "Extra input"},
    ]},
    {"detail": [{
        "type": "string_type", "loc": ["body", "messages", 0, "content"],
        "msg": "Input should be a valid string", "input": IMAGE_MESSAGES[0]["content"],
    }]},
    {"error": {"type": "string_type", "message": "Input should be a valid string"}},
    {"error": {"code": "string_type", "message": "Input should be a valid string"}},
])
async def test_structured_image_rejection_does_not_probe(stream: bool, body: dict[str, Any]) -> None:
    requests: list[frozenset[str]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(_parameters(json.loads(request.content)))
        return httpx.Response(422, json=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        llm = LLMClient(_settings(), client=http, max_retries=0)
        with pytest.raises(LLMVisionUnsupportedError) as failure:
            await llm.complete(**COMMON, prefer_stream=stream, messages=IMAGE_MESSAGES)
        assert failure.value.status_code == 422
    assert requests == [BOTH if stream else {EFFORT}]


@pytest.mark.parametrize("invalid", ["sse", "json", "empty", "malformed", "choices", "read_timeout"])
async def test_unvalidated_http_200_leaves_parameters_unknown(invalid: str) -> None:
    requests: list[frozenset[str]] = []

    class UnreadableStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"delta":{"role":"assistant","reasoning_content":""}}]}\n\n'
            raise httpx.ReadTimeout("Failed to read the response body")

    def respond(request: httpx.Request) -> httpx.Response:
        sent = _parameters(json.loads(request.content))
        requests.append(sent)
        if len(requests) > 1:
            if EFFORT in sent:
                return httpx.Response(400, json={"error": {"param": EFFORT}})
            return httpx.Response(200, json=TRANSLATED)
        error = {"error": {"status": 422, "message": "Invalid input", "param": EFFORT}}
        match invalid:
            case "sse":
                return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text=(
                    'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
                    f"data: {json.dumps(error)}\n\n"
                ))
            case "json":
                return httpx.Response(200, json={**TRANSLATED, **error})
            case "empty":
                return httpx.Response(200, json={"choices": []})
            case "malformed":
                return httpx.Response(200, headers={"Content-Type": "application/json"}, content=b"{")
            case "choices":
                return httpx.Response(200, json={"choices": [{"message": {}}]})
            case _:
                return httpx.Response(
                    200, headers={"Content-Type": "text/event-stream"}, stream=UnreadableStream(),
                )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http, asyncio.timeout(3):
        llm = LLMClient(_settings(), client=http, max_retries=0)
        with pytest.raises(LLMRequestError):
            await llm.complete(**COMMON)
        assert requests == [BOTH]
        assert (await llm.complete(**COMMON)).content == "译文"
        assert not llm._chat_parameter_probes
    assert requests == [BOTH, BOTH, {USAGE}]


async def test_stream_rejection_after_http_200_does_not_confirm_removed_parameter() -> None:
    requests: list[frozenset[str]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent = _parameters(json.loads(request.content))
        requests.append(sent)
        if len(requests) == 1:
            return httpx.Response(400, json={"error": {"param": EFFORT}})
        if len(requests) == 2:
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text=(
                'data: {"error":{"code":422,"message":"This model does not support image_url"}}\n\n'
            ))
        return httpx.Response(200, json=TRANSLATED)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        llm = LLMClient(_settings(), client=http, max_retries=0)
        with pytest.raises(LLMVisionUnsupportedError):
            await llm.complete(**COMMON, messages=IMAGE_MESSAGES)
        await llm.complete(**COMMON)
    assert requests == [BOTH, {USAGE}, BOTH]


class _WorkerRequestError(Exception):
    def __init__(self, status: int, body: dict[str, Any]) -> None:
        super().__init__(str(body))
        self.status_code = status
        self.body = body


def _worker_translator(create, **options: Any):
    class BaseTranslator:
        model = "primary"
        send_temperature = True

        def __init__(self) -> None:
            self.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
            self.options = {EFFORT: "high", USAGE: {}, "temperature": 0.2}
            self.extra_body = {EFFORT: "low", USAGE: {}, "vendor_field": True}

        def prompt(self, text: str) -> list[dict[str, str]]:
            return [{"role": "user", "content": text}]

    return babel_worker.build_safe_openai_translator_class(BaseTranslator, **options)()


@pytest.mark.parametrize(("rejected", "probing"), [
    (set(), []),
    ({EFFORT}, [BOTH]),
    ({USAGE}, [BOTH]),
    (BOTH, [BOTH]),
])
def test_babel_parameters_probe_once_and_keep_sdk_options(
    rejected: set[str], probing: list[set[str]],
) -> None:
    requests: list[frozenset[str]] = []
    start = threading.Barrier(4, timeout=3)

    def create(**kwargs: Any) -> Any:
        assert kwargs["stream"] is True and kwargs["temperature"] == 0.2
        assert kwargs["extra_body"] == {"vendor_field": True}
        sent = _parameters(kwargs)
        requests.append(sent)
        if refused := sorted(sent & rejected):
            raise _WorkerRequestError(422, {"detail": [
                {"loc": ["body", name], "msg": "Extra input"} for name in refused
            ]})
        return babel_worker._completion("译文", "stop", None)

    translator = _worker_translator(create)

    def translate(index: int) -> str:
        start.wait()
        return translator.do_translate("source") if index % 2 else translator.do_llm_translate("source")

    with ThreadPoolExecutor(max_workers=4) as threads:
        assert list(threads.map(translate, range(4))) == ["译文"] * 4
    assert requests == [*probing, *([BOTH - rejected] * 4)]
    assert translator.extra_body[EFFORT] == "low"


@pytest.mark.parametrize(("status", "once"), [(400, False), (422, True)])
def test_babel_warm_parameters_are_retained_on_unrelated_errors(status: int, once: bool) -> None:
    requests: list[frozenset[str]] = []
    failed = False

    def create(**kwargs: Any) -> Any:
        nonlocal failed
        requests.append(_parameters(kwargs))
        if kwargs["messages"][-1]["content"] == "bad input" and (not once or not failed):
            failed = True
            raise _WorkerRequestError(status, {"message": "Invalid input"})
        return babel_worker._completion("译文", "stop", None)

    translator = _worker_translator(create)
    assert translator.do_translate("source") == "译文"
    with pytest.raises(_WorkerRequestError) as failure:
        translator.do_translate("bad input")
    assert failure.value.status_code == status
    assert translator.do_translate("source") == "译文"
    assert requests == [BOTH] * 3


@pytest.mark.parametrize("first_choice", [
    SimpleNamespace(delta=SimpleNamespace(reasoning_content="generating")),
    SimpleNamespace(delta=SimpleNamespace(reasoning="generating")),
    SimpleNamespace(finish_reason=" STOP "),
])
def test_babel_cold_waiters_open_requests_concurrently_after_first_valid_frame(first_choice: Any) -> None:
    model_lock = threading.Lock()
    count_lock = threading.Lock()
    first_started = threading.Event()
    all_waiting = threading.Event()
    all_followers_started = threading.Event()
    followers = threading.Barrier(3, action=all_followers_started.set, timeout=3)
    entered = 0

    class ObservedLock:
        def __enter__(self) -> None:
            nonlocal entered
            with count_lock:
                entered += 1
                if entered == 4:
                    all_waiting.set()
            model_lock.acquire()

        def __exit__(self, *_: Any) -> None:
            model_lock.release()

    def first_stream() -> Iterator[Any]:
        yield SimpleNamespace(choices=[first_choice])
        assert all_followers_started.wait(3)
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="译文"))])

    def create(**kwargs: Any) -> Any:
        assert _parameters(kwargs) == BOTH
        if kwargs["messages"][-1]["content"] == "first":
            first_started.set()
            assert all_waiting.wait(3)
            return first_stream()
        followers.wait()
        return babel_worker._completion("译文", "stop", None)

    translator = _worker_translator(create)
    translator._chat_parameter_locks["primary"] = ObservedLock()
    with ThreadPoolExecutor(max_workers=4) as threads:
        first = threads.submit(translator.do_translate, "first")
        assert first_started.wait(3)
        waiting = [threads.submit(translator.do_translate, "follower") for _ in range(3)]
        assert [result.result(timeout=4) for result in [first, *waiting]] == ["译文"] * 4
    assert entered == 4


def test_babel_content_filter_skips_probes_and_fallback() -> None:
    requests: list[tuple[str, frozenset[str]]] = []
    blocked = True

    class ContentFilterError(Exception):
        pass

    def create(**kwargs: Any) -> Any:
        requests.append((kwargs["model"], _parameters(kwargs)))
        if blocked:
            raise _WorkerRequestError(400, {"message": (
                "系统检测到输入或生成内容可能包含不安全或敏感内容，"
                "请您避免输入易产生敏感内容的提示语，感谢您的配合。"
            )})
        return babel_worker._completion("译文", "stop", None)

    translator = _worker_translator(
        create, bad_request_error_cls=_WorkerRequestError,
        content_filter_error_cls=ContentFilterError, fallback_model="backup",
    )
    with pytest.raises(ContentFilterError):
        translator.do_llm_translate("source")
    blocked = False
    assert translator.do_translate("source") == "译文"
    assert requests == [("primary", BOTH)] * 2


def test_babel_failed_primary_probe_does_not_contaminate_fallback_model() -> None:
    requests: list[tuple[str, frozenset[str]]] = []

    def create(**kwargs: Any) -> Any:
        model = kwargs["model"]
        sent = _parameters(kwargs)
        requests.append((model, sent))
        if model == "primary" and EFFORT in sent:
            raise _WorkerRequestError(400, {"error": {"param": EFFORT}})
        if model == "primary":
            raise _WorkerRequestError(404, {"error": {"message": "Model not found"}})
        return babel_worker._completion("译文", "stop", None)

    translator = _worker_translator(create, fallback_model="backup")
    assert translator.do_llm_translate("source") == "译文"
    assert translator.do_llm_translate("source") == "译文"
    assert requests == [("primary", BOTH), ("primary", {USAGE}), ("backup", BOTH)] * 2


@pytest.mark.parametrize("wire_format", ["json", "sse", "invalid_choices"])
def test_babel_unvalidated_http_200_leaves_parameters_unknown(wire_format: str) -> None:
    requests: list[frozenset[str]] = []
    error = {"status": 422, "param": EFFORT, "loc": ["body", EFFORT]}
    rejected_body = {**TRANSLATED, "error": error}

    def create(**kwargs: Any) -> Any:
        sent = _parameters(kwargs)
        requests.append(sent)
        if len(requests) > 1:
            if EFFORT in sent:
                raise _WorkerRequestError(400, {"error": {"param": EFFORT}})
            return nullcontext(SimpleNamespace(
                headers={"content-type": "application/json"},
                json=lambda: TRANSLATED,
            ))
        if wire_format == "sse":
            return nullcontext(SimpleNamespace(
                headers={"content-type": "text/event-stream"},
                parse=lambda: iter([SimpleNamespace(error=error, choices=[])]),
            ))
        payload = rejected_body if wire_format == "json" else {"choices": [{"message": {}}]}
        return nullcontext(SimpleNamespace(headers={"content-type": "application/json"}, json=lambda: payload))

    translator = _worker_translator(create, empty_retry_attempts=0)
    translator.client.chat.completions.with_streaming_response = SimpleNamespace(create=create)
    with pytest.raises(RuntimeError) as failure:
        translator.do_llm_translate("bad input")
    if wire_format == "json":
        assert failure.value.body is rejected_body
        assert failure.value.status_code == 422
        assert EFFORT in str(failure.value)
    assert requests == [BOTH]
    assert translator.do_llm_translate("source") == "译文"
    assert requests == [BOTH, BOTH, {USAGE}]


def test_babel_in_band_rejection_does_not_confirm_removed_parameter() -> None:
    requests: list[frozenset[str]] = []

    def rejected_stream():
        yield SimpleNamespace(choices=[])
        raise _WorkerRequestError(422, {"message": "Invalid input"})

    def create(**kwargs: Any) -> Any:
        sent = _parameters(kwargs)
        requests.append(sent)
        if len(requests) == 1:
            raise _WorkerRequestError(400, {"error": {"param": EFFORT}})
        if len(requests) == 2:
            return rejected_stream()
        return babel_worker._completion("译文", "stop", None)

    translator = _worker_translator(create)
    with pytest.raises(_WorkerRequestError, match="Invalid input"):
        translator.do_translate("source")
    assert translator.do_translate("source") == "译文"
    assert requests == [BOTH, {USAGE}, BOTH]
