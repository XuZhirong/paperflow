"""Standalone BabelDOC 0.8.2 worker executed exclusively under `.babeldoc/bin/python`.

Protocol:
- Reads JSON job config from stdin.
- Reads API key strictly from `PAPERFLOW_LLM_API_KEY` env var (never CLI args).
- Emits newline-delimited JSON progress/finish/error events to stdout while redirecting
  any stray library logging/prints to stderr.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import ipaddress
import json
import logging
import math
import os
import random
import signal
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

import httpx

from ..credentials import redact_secret_text
from .provenance import UsageStats, normalize_llm_usage
from .provider import (
    DEFAULT_REASONING_EFFORT,
    FALLBACK_SERVER_ERRORS,
    FALLBACK_TRANSIENT_RETRIES,
    OPTIONAL_CHAT_PARAMETERS,
    ChatParameterProbe,
    ChatParameterSupport,
    chat_error_text,
    is_dashscope_content_filter,
    normalize_finish_reason,
    provider_error_details,
)

# Real stdout handle for JSON-line IPC (redirected in `main()` so imports stay side-effect free)
_PROTO_OUT: Any = None
logger = logging.getLogger("paperflow.babel_worker")

_BACKOFF_BASE_SEC: float = 1.0
_BACKOFF_CAP_SEC: float = 30.0
_RETRY_AFTER_CAP_SEC: float = 60.0


def should_trust_env(base_url: str) -> bool:
    """Return False only for loopback endpoints so proxies never hijack local LLM servers."""
    raw = (base_url or "").strip()
    if not raw:
        return False
    parsed = urlsplit(raw if "://" in raw else f"http://{raw}")
    hostname = (parsed.hostname or "").strip().rstrip(".").lower()
    if not hostname:
        return False
    if hostname in {"localhost", "ip6-localhost", "ip6-loopback"} or hostname.endswith(".localhost"):
        return False
    try:
        addr = ipaddress.ip_address(hostname)
    except ValueError:
        return True
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return not (addr.is_loopback or addr.is_unspecified)


def _get_header_ci(headers: Any, name: str) -> str | None:
    if headers is None:
        return None
    if hasattr(headers, "get"):
        val = headers.get(name)
        if val is not None:
            return str(val)
        val = headers.get(name.lower())
        if val is not None:
            return str(val)
    if isinstance(headers, dict):
        target = name.lower()
        for key, value in headers.items():
            if str(key).lower() == target and value is not None:
                return str(value)
    return None


def _parse_retry_after(
    exc: BaseException | None,
    *,
    now: datetime | None = None,
    max_delay: float = _RETRY_AFTER_CAP_SEC,
) -> float | None:
    """Parse numeric or HTTP-date `Retry-After` from an exception's response/headers (capped at 60s)."""
    if exc is None:
        return None
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers is None:
        headers = getattr(exc, "headers", None)
    raw = _get_header_ci(headers, "Retry-After")
    if not raw or not raw.strip():
        return None
    text = raw.strip()
    try:
        seconds = float(text)
    except ValueError:
        seconds = None
    if seconds is not None:
        if not math.isfinite(seconds) or seconds < 0:
            return None
        return min(max_delay, seconds)
    try:
        dt = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError):
        return None
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    reference = now if now is not None else datetime.now(timezone.utc)
    delta = (dt - reference).total_seconds()
    if not math.isfinite(delta):
        return None
    return max(0.0, min(max_delay, delta))


def _compute_retry_delay(
    attempt: int,
    exc: BaseException | None = None,
    *,
    now: datetime | None = None,
) -> float:
    """Compute Retry-After-aware exponential backoff with small jitter."""
    retry_after = _parse_retry_after(exc, now=now)
    if retry_after is not None:
        return retry_after
    base = min(_BACKOFF_CAP_SEC, _BACKOFF_BASE_SEC * (2 ** max(0, attempt)))
    return base + random.uniform(0.0, min(1.0, base * 0.25))

_BABEL_STAGE_LABELS: dict[str, str] = {
    "parse pdf and create intermediate representation": "解析 PDF 结构",
    "detectscannedfile": "检测扫描页面",
    "detect scanned file": "检测扫描页面",
    "parse page layout": "解析版面",
    "parse table": "识别表格结构",
    "parse paragraphs": "重组段落",
    "parse formulas and styles": "识别公式与样式",
    "automatic term extraction": "提取术语",
    "translate paragraphs": "原版翻译段落",
    "typesetting": "排版渲染",
    "add fonts": "嵌入中文字体",
    "generate drawing instructions": "生成绘图指令",
    "subset font": "子集化字体",
    "save pdf": "写入译文 PDF",
}


def format_babel_stage_label(
    stage: str | None,
    stage_current: Any = None,
    stage_total: Any = None,
) -> str:
    """Format BabelDOC stage names into concise Chinese labels with `(current/total)` counts."""
    raw = str(stage or "").strip()
    key = raw.lower()
    label = _BABEL_STAGE_LABELS.get(key)
    if not label:
        if "translate" in key:
            label = "原版翻译段落"
        elif "layout" in key:
            label = "解析版面"
        elif "typeset" in key:
            label = "排版渲染"
        elif "formula" in key:
            label = "识别公式与样式"
        elif "table" in key:
            label = "识别表格结构"
        elif "paragraph" in key:
            label = "重组段落"
        elif "term" in key or "glossary" in key:
            label = "提取术语"
        elif "subset" in key:
            label = "子集化字体"
        elif "font" in key:
            label = "嵌入中文字体"
        elif "drawing" in key:
            label = "生成绘图指令"
        elif "save" in key:
            label = "写入译文 PDF"
        elif "scan" in key:
            label = "检测扫描页面"
        elif "parse" in key:
            label = "解析 PDF 结构"
        else:
            label = raw or "原版 PDF 翻译中"

    try:
        total = int(stage_total) if stage_total is not None else 0
    except (TypeError, ValueError):
        total = 0
    if total > 0:
        try:
            current = int(stage_current) if stage_current is not None else 0
        except (TypeError, ValueError):
            current = 0
        current = max(0, min(total, current))
        return f"{label} ({current}/{total})"
    return label


def normalize_babel_progress(
    event: dict[str, Any],
    *,
    last_progress: float = 0.08,
) -> float:
    """Normalize BabelDOC 0..100 `overall_progress` onto monotonic `[0.08, 0.99]`."""
    overall_raw = event.get("overall_progress")
    if overall_raw is None:
        return round(max(0.08, min(0.99, last_progress)), 4)
    try:
        overall_val = float(overall_raw)
    except (TypeError, ValueError):
        return round(max(0.08, min(0.99, last_progress)), 4)
    frac = max(0.0, min(1.0, overall_val / 100.0))
    mapped = 0.08 + 0.91 * frac
    return round(max(last_progress, min(0.99, mapped)), 4)


def _is_truncated_completion(response: Any) -> bool:
    """Return True if the completion stopped due to `finish_reason == 'length'`."""
    choices = getattr(response, "choices", None)
    if not choices:
        return False
    return normalize_finish_reason(getattr(choices[0], "finish_reason", None)) == "length"


def _completion(content: Any, finish: str | None, usage: Any) -> Any:
    return SimpleNamespace(
        usage=usage, choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish)],
    )


class _WorkerResponseError(RuntimeError):
    def __init__(self, body: object) -> None:
        status, message = provider_error_details(body)
        super().__init__(message or chat_error_text(body) or "Provider error while translating a PDF")
        self.status_code = status
        self.body = body


def _collect_stream(response: Any, accept: Callable[[], None] | None = None) -> Any:
    if (error := getattr(response, "error", None)) is not None:
        raise _WorkerResponseError({"error": error})
    if hasattr(response, "choices"):
        choices = response.choices
        if accept is not None and isinstance(choices, list) and choices:
            message = getattr(choices[0], "message", None)
            if hasattr(message, "content") and (message.content is None or isinstance(message.content, (str, list))):
                accept()
        return response
    parts: list[str] = []
    finish = usage = None
    try:
        for chunk in response:
            if (error := getattr(chunk, "error", None)) is not None:
                raise _WorkerResponseError({"error": error})
            usage = getattr(chunk, "usage", None) or usage
            choices = getattr(chunk, "choices", None)
            if not isinstance(choices, list) or not choices:
                continue
            choice = choices[0]
            delta = getattr(choice, "delta", None)
            content = getattr(delta, "content", None)
            if isinstance(content, str):
                parts.append(content)
            finish = normalize_finish_reason(getattr(choice, "finish_reason", None)) or finish
            if accept is not None and (
                (parts and parts[-1]) or finish in ("stop", "length")
                or getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
            ):
                accept()
                accept = None
    finally:
        if callable(close := getattr(response, "close", None)):
            close()
    return _completion("".join(parts), finish, usage)


def _stream_completion(
    client: Any, *,
    on_open: Callable[[], None] | None = None,
    accept: Callable[[], None] | None = None,
    **kwargs: Any,
) -> Any:
    completions = client.chat.completions
    # Some OpenAI-compatible endpoints ignore stream=True and return a JSON completion.
    if (streaming := getattr(completions, "with_streaming_response", None)) is not None:
        with streaming.create(**kwargs, stream=True) as response:
            if on_open is not None:
                on_open()
            if response.headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
                return _collect_stream(response.parse(), accept)
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError("Invalid JSON completion")
            if payload.get("error") is not None:
                raise _WorkerResponseError(payload)
            choices = payload.get("choices")
            choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
            message = choice.get("message")
            content = message.get("content") if isinstance(message, dict) else None
            usage = payload.get("usage")
            if accept is not None and isinstance(message, dict) and message and (
                content is None or isinstance(content, (str, list))
            ):
                accept()
            return _completion(content, choice.get("finish_reason"), SimpleNamespace(**usage) if isinstance(usage, dict) else None)
    response = completions.create(**kwargs, stream=True)
    if on_open is not None:
        on_open()
    return _collect_stream(response, accept)


def _extract_safe_translation(response: Any, fallback_text: str) -> tuple[str, bool]:
    """Extract stripped translation text; treats `None`, empty, or truncated (`finish_reason=='length'`) as failure."""
    choices = getattr(response, "choices", None)
    if not choices or _is_truncated_completion(response):
        return fallback_text, True
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        content = "".join(parts)
    if isinstance(content, str):
        cleaned = content.strip()
        if cleaned:
            return cleaned, False
    return fallback_text, True


def _chat_exception_text(exc: Exception) -> str:
    return chat_error_text(getattr(exc, "body", None)) or str(getattr(exc, "message", exc))


class _BypassableCacheProxy:
    """Cache wrapper that prevents untranslated/empty fallback outputs from poisoning BabelDOC cache."""

    def __init__(self, inner: Any, tls: threading.local) -> None:
        self._inner = inner
        self._tls = tls

    def get(self, original_text: str) -> Any:
        val = self._inner.get(original_text)
        if not isinstance(val, str) or not val.strip():
            return None
        return val

    def set(self, original_text: str, translation: Any) -> Any:
        if getattr(self._tls, "bypass_cache", False):
            self._tls.bypass_cache = False
            return None
        if not isinstance(translation, str) or not translation.strip():
            return None
        return self._inner.set(original_text, translation)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def build_translation_config_kwargs(
    *,
    translator: Any,
    input_pdf: Path,
    lang_in: str,
    lang_out: str,
    layout: Any,
    output_dir: Path,
    working_dir: Path,
    qps: int,
    pool_max_workers: int,
    watermark_mode: Any,
    custom_system_prompt: str | None,
    glossaries: list[Any],
    pages: str | None = None,
    supported_params: Any = None,
) -> dict[str, Any]:
    """Build BabelDOC `TranslationConfig` kwargs with explicit side-by-side dual geometry."""
    tc_kwargs: dict[str, Any] = {
        "translator": translator,
        "input_file": input_pdf,
        "lang_in": lang_in,
        "lang_out": lang_out,
        "doc_layout_model": layout,
        "output_dir": output_dir,
        "working_dir": working_dir,
        "no_dual": False,
        "no_mono": True,
        "use_side_by_side_dual": True,
        "dual_translate_first": False,
        "qps": qps,
        "pool_max_workers": pool_max_workers,
        "use_rich_pbar": False,
        "watermark_output_mode": watermark_mode,
        "table_model": None,
        "figure_table_protection_threshold": 0.9,
        "custom_system_prompt": custom_system_prompt,
        "glossaries": glossaries or None,
        "auto_extract_glossary": False,
        "save_auto_extracted_glossary": False,
        "translate_table_text": False,
    }
    pages_clean = str(pages).strip() if pages is not None else ""
    if pages_clean:
        tc_kwargs["pages"] = pages_clean

    if supported_params is not None:
        return {k: v for k, v in tc_kwargs.items() if k in supported_params}
    return tc_kwargs


class _WorkerAuthError(RuntimeError):
    def __init__(self, status_code: int) -> None:
        super().__init__("LLM authentication failed")
        self.status_code = status_code


def build_safe_openai_translator_class(
    base_cls: type[Any],
    *,
    bad_request_error_cls: type[BaseException] | None = None,
    content_filter_error_cls: type[BaseException] | None = None,
    connection_error_cls: type[BaseException] = ConnectionError,
    fallback_model: str = "",
    empty_retry_attempts: int = 2,
) -> type[Any]:
    """Build an OpenAITranslator subclass that omits `max_tokens`, retries empty output, and avoids cache poisoning."""
    max_attempts = max(1, 1 + int(empty_retry_attempts))

    class _SafeOpenAITranslator(base_cls):  # type: ignore[valid-type, misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._tls = threading.local()
            self._stats_lock = threading.Lock()
            self._usage = UsageStats()
            self._chat_parameter_support: dict[str, ChatParameterSupport] = {}
            self._chat_parameter_locks: dict[str, threading.Lock] = {}
            self.translated_count: int = 0
            self.models_used: set[str] = set()
            self.fallback_count: int = 0
            self.truncated_count: int = 0
            self.auth_error_status: int | None = None
            self.cancel_translation: Callable[[], None] | None = None
            cache_obj = getattr(self, "cache", None)
            if cache_obj is not None and not isinstance(cache_obj, _BypassableCacheProxy):
                self.cache = _BypassableCacheProxy(cache_obj, self._tls)

        def get_rich_text_left_placeholder(self, placeholder_id: int | str) -> tuple[str, str]:
            # Parameterize both opening and closing tags with `placeholder_id`.
            # Upstream `OpenAITranslator` hardcodes `</style>` without the ID, which traps
            # BabelDOC's collision-avoidance loop in an infinite spin on PDFs containing `</style>`.
            return f"<b{placeholder_id}>", rf"<\s*b\s*{placeholder_id}\s*>"

        def get_rich_text_right_placeholder(self, placeholder_id: int | str) -> tuple[str, str]:
            return f"</b{placeholder_id}>", rf"<\s*/\s*b\s*{placeholder_id}\s*>"

        def get_translation_stats(self) -> dict[str, int]:
            with self._stats_lock:
                return {
                    "translated_count": self.translated_count,
                    "fallback_count": self.fallback_count,
                    "truncated_count": self.truncated_count,
                    "total_segments": self.translated_count + self.fallback_count + self.truncated_count,
                }

        def get_usage(self) -> dict[str, int]:
            with self._stats_lock:
                return dict(self._usage.by_stage.get("dual_pdf", {}))

        def _complete_with_usage(self, model: str, **kwargs: Any) -> Any:
            started = time.perf_counter()
            usage: dict[str, int] = {}
            try:
                response = self._probe_completion(model, **kwargs)
                usage = normalize_llm_usage(getattr(response, "usage", None))
                return response
            finally:
                with self._stats_lock:
                    self._usage.add("dual_pdf", usage, (time.perf_counter() - started) * 1000)

        def _probe_completion(self, model: str, **kwargs: Any) -> Any:
            with self._stats_lock:
                support = self._chat_parameter_support.setdefault(model, {})
                probe = ChatParameterProbe(support, reasoning_effort=DEFAULT_REASONING_EFFORT, stream=True)
                lock = self._chat_parameter_locks.setdefault(model, threading.Lock()) if probe.needs_probe() else None

            with contextlib.ExitStack() as probe_lock:
                if lock is not None:
                    probe_lock.enter_context(lock)
                with self._stats_lock:
                    needs_probe = probe.needs_probe()
                    parameters = probe.start()
                if not needs_probe:
                    probe_lock.close()
                opened = False

                def accept() -> None:
                    with self._stats_lock:
                        probe.accept()
                    probe_lock.close()

                def on_open() -> None:
                    nonlocal opened
                    opened = True

                while True:
                    try:
                        return _stream_completion(
                            self.client, model=model, on_open=on_open,
                            accept=accept if needs_probe else None, **kwargs, **parameters,
                        )
                    except Exception as exc:
                        if opened or not needs_probe:
                            raise
                        retry = probe.retry(getattr(exc, "status_code", None), _chat_exception_text(exc))
                        if retry is None:
                            raise
                        parameters = retry

        def _record_success(self) -> None:
            with self._stats_lock:
                self.translated_count += 1
                if model := getattr(self._tls, "effective_model", None):
                    self.models_used.add(model)

        def _record_failure(self, *, truncated: bool) -> None:
            with self._stats_lock:
                if truncated:
                    self.truncated_count += 1
                else:
                    self.fallback_count += 1

        def raise_if_auth_failed(self) -> None:
            if (status := self.auth_error_status) is not None:
                raise _WorkerAuthError(status) from None

        def _request_completion(self, **kwargs: Any) -> Any:
            primary = kwargs.pop("model")
            models = (primary, fallback_model) if fallback_model and fallback_model != primary else (primary,)
            for model in models:
                for attempt in range(FALLBACK_TRANSIENT_RETRIES + 1):
                    self.raise_if_auth_failed()
                    try:
                        response = self._complete_with_usage(model, **kwargs)
                        self._tls.effective_model = model
                        return response
                    except Exception as exc:
                        status = getattr(exc, "status_code", None)
                        if status is None:
                            status, _ = provider_error_details(getattr(exc, "body", None))
                        if status in (401, 403):
                            # BabelDOC catches some paragraph errors; latch auth failure across threads.
                            with self._stats_lock:
                                first_failure = self.auth_error_status is None
                                self.auth_error_status = self.auth_error_status or status
                            if first_failure and self.cancel_translation is not None:
                                self.cancel_translation()
                            raise _WorkerAuthError(status) from None
                        transient = status in FALLBACK_SERVER_ERRORS or status in (408, 429) or isinstance(
                            exc, (
                                connection_error_cls, TimeoutError, httpx.TimeoutException,
                                httpx.NetworkError, httpx.RemoteProtocolError,
                            ),
                        )
                        if transient and attempt < FALLBACK_TRANSIENT_RETRIES:
                            time.sleep(_compute_retry_delay(attempt, exc))
                            continue
                        if (
                            model == primary and len(models) > 1
                            and (transient or status in (400, 404, 422))
                            and not is_dashscope_content_filter(_chat_exception_text(exc))
                        ):
                            logger.warning("BabelDOC primary request failed; switching to the configured fallback model")
                            break
                        self._tls.bypass_cache = True
                        self._record_failure(truncated=False)
                        raise

        def _build_safe_options(
            self,
            rate_limit_params: dict[str, Any] | None = None,
            *,
            allow_json_mode: bool = False,
        ) -> tuple[dict[str, Any], dict[str, Any]]:
            options: dict[str, Any] = {}
            if getattr(self, "send_temperature", False):
                options.update(getattr(self, "options", {}) or {})
            if (
                allow_json_mode
                and getattr(self, "enable_json_mode_if_requested", False)
                and isinstance(rate_limit_params, dict)
                and rate_limit_params.get("request_json_mode", False)
            ):
                options["response_format"] = {"type": "json_object"}

            raw_extra = getattr(self, "extra_body", None)
            extra_body = dict(raw_extra) if isinstance(raw_extra, dict) else {}
            for key in ("max_tokens", "max_completion_tokens", *OPTIONAL_CHAT_PARAMETERS):
                options.pop(key, None)
                extra_body.pop(key, None)
            return options, extra_body

        def do_translate(
            self,
            text: str,
            rate_limit_params: dict[str, Any] | None = None,
        ) -> str:
            self._tls.bypass_cache = False
            options, extra_body = self._build_safe_options(rate_limit_params, allow_json_mode=False)
            saw_truncated = False

            for attempt in range(max_attempts):
                response = self._request_completion(
                    model=self.model,
                    **options,
                    messages=self.prompt(text),
                    extra_body=extra_body,
                )
                if hasattr(self, "update_token_count"):
                    self.update_token_count(response)
                was_truncated = _is_truncated_completion(response)
                translated, used_fallback = _extract_safe_translation(response, text)
                if not used_fallback:
                    self._record_success()
                    return translated
                if was_truncated:
                    saw_truncated = True
                if attempt + 1 < max_attempts:
                    reason = "truncated (finish_reason=length)" if was_truncated else "empty/None"
                    logger.warning(
                        "BabelDOC do_translate returned %s content (attempt %d/%d); retrying",
                        reason,
                        attempt + 1,
                        max_attempts,
                    )

            self._tls.bypass_cache = True
            self._record_failure(truncated=saw_truncated)
            logger.warning(
                "BabelDOC do_translate returned %s content after %d attempts; "
                "returning original text without caching (%d chars)",
                "truncated" if saw_truncated else "empty/None",
                max_attempts,
                len(text or ""),
            )
            return text

        def do_llm_translate(
            self,
            text: str | None,
            rate_limit_params: dict[str, Any] | None = None,
        ) -> str | None:
            # BabelDOC probes LLM support by calling `do_llm_translate(None)`
            if text is None:
                return None

            self._tls.bypass_cache = False
            options, extra_body = self._build_safe_options(rate_limit_params, allow_json_mode=True)
            extra_headers: dict[str, str] = {}
            if getattr(self, "send_dashscope_header", False):
                extra_headers["X-DashScope-DataInspection"] = (
                    '{"input": "disable", "output": "disable"}'
                )
            saw_truncated = False

            for attempt in range(max_attempts):
                try:
                    response = self._request_completion(
                        model=self.model,
                        **options,
                        messages=[{"role": "user", "content": text}],
                        extra_headers=extra_headers,
                        extra_body=extra_body,
                    )
                except Exception as exc:
                    if (
                        bad_request_error_cls is not None
                        and content_filter_error_cls is not None
                        and isinstance(exc, bad_request_error_cls)
                        and is_dashscope_content_filter(_chat_exception_text(exc))
                    ):
                        raise content_filter_error_cls(str(getattr(exc, "message", exc))) from exc
                    raise
                if hasattr(self, "update_token_count"):
                    self.update_token_count(response)
                was_truncated = _is_truncated_completion(response)
                translated, used_fallback = _extract_safe_translation(response, "")
                if not used_fallback:
                    self._record_success()
                    return translated
                if was_truncated:
                    saw_truncated = True
                if attempt + 1 < max_attempts:
                    reason = "truncated (finish_reason=length)" if was_truncated else "empty/None"
                    logger.warning(
                        "BabelDOC do_llm_translate returned %s content (attempt %d/%d); retrying",
                        reason,
                        attempt + 1,
                        max_attempts,
                    )

            self._tls.bypass_cache = True
            self._record_failure(truncated=saw_truncated)
            reason = "truncated (finish_reason=length)" if saw_truncated else "empty/None"
            raise RuntimeError(
                f"BabelDOC LLM returned {reason} completion after {max_attempts} attempts"
            )

    return _SafeOpenAITranslator


def _emit(payload: dict[str, Any]) -> None:
    out = _PROTO_OUT if _PROTO_OUT is not None else sys.stdout
    out.write(json.dumps(payload, ensure_ascii=False) + "\n")
    out.flush()


def _strip_auth_header(request: Any) -> None:
    request.headers.pop("authorization", None)
    request.headers.pop("Authorization", None)


async def _run_worker(cfg: dict[str, Any]) -> None:
    import openai
    from babeldoc.babeldoc_exception.BabelDOCException import ContentFilterError
    from babeldoc.docvision.doclayout import DocLayoutModel
    from babeldoc.format.pdf.high_level import async_translate
    from babeldoc.format.pdf.high_level import init as babeldoc_init
    from babeldoc.format.pdf.translation_config import (
        TranslationConfig,
        WatermarkOutputMode,
    )
    from babeldoc.glossary import Glossary
    from babeldoc.translator.translator import (
        OpenAITranslator,
        set_translate_rate_limiter,
    )
    babeldoc_init()

    input_pdf = Path(cfg["input_pdf"]).resolve()
    output_dir = Path(cfg["output_dir"]).resolve()
    working_dir = Path(cfg["working_dir"]).resolve()
    base_url = str(cfg["base_url"]).strip().rstrip("/")
    model = str(cfg["model"]).strip()
    lang_in = str(cfg.get("lang_in") or "en")
    lang_out = str(cfg.get("lang_out") or "zh-CN")
    qps = max(1, int(cfg.get("qps") or 4))
    pool_max_workers = max(1, int(cfg.get("pool_max_workers") or qps))
    custom_system_prompt = cfg.get("custom_system_prompt")
    glossary_csv = cfg.get("glossary_csv")
    ignore_cache = bool(cfg.get("ignore_cache", False))

    if not input_pdf.is_file():
        raise FileNotFoundError(f"Input PDF not found: {input_pdf}")
    if not model:
        raise ValueError("BabelDOC worker requires a non-empty `model` name")

    output_dir.mkdir(parents=True, exist_ok=True)
    working_dir.mkdir(parents=True, exist_ok=True)

    # Read API key strictly from environment (never CLI args or config payload)
    api_key = os.environ.get("PAPERFLOW_LLM_API_KEY", "").strip()

    set_translate_rate_limiter(qps)
    _emit({"type": "progress", "progress": 0.02, "stage": "初始化 PDF 翻译引擎"})

    safe_translator_cls = build_safe_openai_translator_class(
        OpenAITranslator,
        bad_request_error_cls=openai.BadRequestError,
        content_filter_error_cls=ContentFilterError,
        connection_error_cls=openai.APIConnectionError,
        fallback_model=str(cfg.get("fallback_model") or "").strip(),
        empty_retry_attempts=2,
    )

    translator = safe_translator_cls(
        lang_in=lang_in,
        lang_out=lang_out,
        model=model,
        base_url=base_url,
        api_key=api_key or "paperflow-local-no-auth",
        ignore_cache=ignore_cache,
    )

    # Replace underlying httpx client to honor system proxy for remote APIs (while bypassing
    # proxies on loopback servers), use quality-first timeouts, and strip Authorization when empty
    old_client = getattr(translator, "client", None)
    event_hooks = {"request": [_strip_auth_header]} if not api_key else None
    custom_http = httpx.Client(
        trust_env=should_trust_env(base_url),
        limits=httpx.Limits(max_connections=None, max_keepalive_connections=None),
        timeout=httpx.Timeout(connect=20.0, read=180.0, write=30.0, pool=30.0),
        event_hooks=event_hooks,
    )
    translator.client = openai.OpenAI(
        base_url=base_url,
        api_key=api_key or "paperflow-local-no-auth",
        max_retries=0,
        http_client=custom_http,
    )
    if old_client is not None:
        with contextlib.suppress(Exception):
            old_client.close()

    _emit({"type": "progress", "progress": 0.05, "stage": "加载版面分析 ONNX 模型"})
    layout = await asyncio.to_thread(DocLayoutModel.load_onnx)
    if hasattr(layout, "init_font_mapper"):
        try:
            layout.init_font_mapper({})
        except TypeError:
            layout.init_font_mapper()

    glossaries: list[Glossary] = []
    if glossary_csv:
        csv_path = Path(glossary_csv)
        if csv_path.is_file() and csv_path.stat().st_size > 0:
            loaded_glossary = Glossary.from_csv(csv_path, lang_out)
            if getattr(loaded_glossary, "entries", None):
                glossaries.append(loaded_glossary)

    cfg_params = inspect.signature(TranslationConfig.__init__).parameters
    filtered_kwargs = build_translation_config_kwargs(
        translator=translator,
        input_pdf=input_pdf,
        lang_in=lang_in,
        lang_out=lang_out,
        layout=layout,
        output_dir=output_dir,
        working_dir=working_dir,
        qps=qps,
        pool_max_workers=pool_max_workers,
        watermark_mode=WatermarkOutputMode.NoWatermark,
        custom_system_prompt=custom_system_prompt,
        glossaries=glossaries,
        pages=cfg.get("pages"),
        supported_params=cfg_params,
    )
    translation_config = TranslationConfig(**filtered_kwargs)
    _emit({"type": "progress", "progress": 0.08, "stage": "开始解析并生成双语 PDF"})
    await _emit_translation_events(translation_config, async_translate)


async def _emit_translation_events(
    translation_config: Any,
    translate: Callable[[Any], AsyncIterator[dict[str, Any]]],
) -> None:
    translator = translation_config.translator
    translator.cancel_translation = translation_config.cancel_translation

    finished = False
    last_progress = 0.08
    try:
        async for event in translate(translation_config):
            etype = event.get("type")
            if etype in ("progress_start", "progress_update", "progress_end"):
                norm_progress = normalize_babel_progress(event, last_progress=last_progress)
                last_progress = norm_progress
                stage_label = format_babel_stage_label(
                    event.get("stage"),
                    event.get("stage_current"),
                    event.get("stage_total"),
                )
                _emit(
                    {
                        "type": "progress",
                        "progress": norm_progress,
                        "stage": stage_label,
                    }
                )
            elif etype == "finish":
                translator.raise_if_auth_failed()
                res = event.get("translate_result")
                mono_path = None
                dual_path = None
                if res is not None:
                    mono_obj = getattr(res, "no_watermark_mono_pdf_path", None) or getattr(
                        res, "mono_pdf_path", None
                    )
                    dual_obj = getattr(res, "no_watermark_dual_pdf_path", None) or getattr(
                        res, "dual_pdf_path", None
                    )
                    mono_path = str(mono_obj) if mono_obj else None
                    dual_path = str(dual_obj) if dual_obj else None
                _emit({"type": "progress", "progress": 1.0, "stage": "PDF 翻译完成"})
                _emit(
                    {
                        "type": "finish",
                        "mono": mono_path,
                        "dual": dual_path,
                        "stats": translator.get_translation_stats(),
                        "usage": translator.get_usage(),
                        "models_used": sorted(translator.models_used),
                    }
                )
                finished = True
            elif etype == "error":
                error = event.get("error")
                if isinstance(error, BaseException):
                    raise error
                raise RuntimeError(str(error or "Unknown BabelDOC error"))
    except BaseException:
        # The Rust bridge can raise a BaseException without the HTTP status.
        translator.raise_if_auth_failed()
        raise
    finally:
        with contextlib.suppress(Exception):
            translator.client.close()

    translator.raise_if_auth_failed()
    if not finished:
        raise RuntimeError("BabelDOC exited without emitting a finish event")


def main() -> int:
    global _PROTO_OUT
    _PROTO_OUT = sys.stdout
    sys.stdout = sys.stderr

    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s [babel_worker] %(levelname)s %(message)s",
    )

    def _handle_sigterm(signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt(f"Received signal {signum}")

    signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        raw_stdin = sys.stdin.read()
        if not raw_stdin.strip():
            raise ValueError("No JSON configuration provided on stdin")
        cfg = json.loads(raw_stdin)
        if not isinstance(cfg, dict):
            raise ValueError("stdin configuration must be a JSON object")
        asyncio.run(_run_worker(cfg))
        return 0
    except KeyboardInterrupt as exc:
        _emit({"type": "error", "error": f"Cancelled: {exc}"})
        return 130
    except BaseException as exc:
        status_code = getattr(exc, "status_code", None)
        if status_code in (401, 403):
            _emit({"type": "error", "error": "LLM authentication failed", "status_code": status_code})
            return 1
        detail = redact_secret_text(str(exc), os.environ.get("PAPERFLOW_LLM_API_KEY", ""))
        logger.error("BabelDOC worker failed (%s): %s", type(exc).__name__, detail)
        _emit({"type": "error", "error": detail})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
