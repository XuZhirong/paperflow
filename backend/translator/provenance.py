"""Collect model routes, provider token usage, and wall times for a paper job."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

_MODELS: ContextVar[set[str] | None] = ContextVar("translation_models", default=None)
_USAGE: ContextVar[UsageStats | None] = ContextVar("llm_usage", default=None)
_STAGE: ContextVar[str | None] = ContextVar("llm_usage_stage", default=None)
_TOKEN_KEYS = ("prompt_tokens", "cached_tokens", "completion_tokens", "total_tokens")


def normalize_llm_usage(usage: Any) -> dict[str, int]:
    """Accept both HTTP JSON and OpenAI SDK usage objects."""
    if usage is None:
        return {}

    def get(obj: Any, key: str) -> Any:
        return obj.get(key) if isinstance(obj, Mapping) else getattr(obj, key, None)

    def count(value: Any) -> int:
        return value if isinstance(value, int) and value >= 0 else 0

    prompt = get(usage, "prompt_tokens")
    completion = get(usage, "completion_tokens")
    total = get(usage, "total_tokens")
    cached = get(get(usage, "prompt_tokens_details"), "cached_tokens")
    if cached is None:
        cached = get(usage, "cache_read_input_tokens")
    if all(value is None for value in (prompt, completion, total, cached)):
        return {}
    return {
        "prompt_tokens": count(prompt),
        "cached_tokens": count(cached),
        "completion_tokens": count(completion),
        "total_tokens": count(total) if total is not None else count(prompt) + count(completion),
    }


@dataclass
class UsageStats:
    job_id: str | None = None
    started: float = field(default_factory=perf_counter)
    ready_elapsed_ms: int | None = None
    stage_timings_ms: dict[str, float] = field(default_factory=dict)
    by_stage: dict[str, dict[str, int]] = field(default_factory=dict)
    _active_timings: dict[str, tuple[int, float]] = field(default_factory=dict)

    def add(self, stage: str, usage: Mapping[str, int], elapsed_ms: float, *, calls: int = 1) -> None:
        row = self.by_stage.setdefault(stage, {})
        for key in _TOKEN_KEYS:
            row[key] = row.get(key, 0) + usage.get(key, 0)
        row["llm_calls"] = row.get("llm_calls", 0) + calls
        row["calls_with_usage"] = row.get("calls_with_usage", 0) + usage.get(
            "calls_with_usage", calls if any(k in usage for k in _TOKEN_KEYS) else 0
        )
        row["llm_elapsed_ms"] = row.get("llm_elapsed_ms", 0) + round(elapsed_ms)

    def mark_ready(self) -> None:
        self.ready_elapsed_ms = round((perf_counter() - self.started) * 1000)

    def summary(self, page_count: int | None, *, previous: Mapping[str, Any] | None = None) -> dict[str, Any]:
        baseline = previous or {}
        rows = {**baseline.get("by_stage", {}), **{stage: dict(row) for stage, row in sorted(self.by_stage.items())}}
        timings = {**baseline.get("stage_timings_ms", {}), **self.stage_timings_ms}
        totals = {key: sum(row.get(key, 0) for row in rows.values()) for key in (
            "llm_calls", "calls_with_usage", *_TOKEN_KEYS,
        )}
        elapsed_ms = baseline.get("total_elapsed_ms", self.ready_elapsed_ms)
        per_page = {
            key: round(totals[key] / page_count, 2) for key in _TOKEN_KEYS
        } if page_count and totals["calls_with_usage"] else None
        return {
            "job_id": baseline.get("job_id", self.job_id),
            "total_elapsed_ms": elapsed_ms,
            "stage_timings_ms": {stage: round(ms) for stage, ms in sorted(timings.items())},
            "page_count": page_count,
            "sec_per_page": round(elapsed_ms / (page_count * 1000), 3) if page_count and elapsed_ms is not None else None,
            **totals,
            "tokens_per_page": per_page["total_tokens"] if per_page else None,
            "token_breakdown_per_page": per_page,
            "by_stage": rows,
        }


@contextmanager
def capture_usage_stats() -> Iterator[UsageStats]:
    stats = UsageStats()
    token = _USAGE.set(stats)
    try:
        yield stats
    finally:
        _USAGE.reset(token)


def current_usage_stats() -> UsageStats | None:
    return _USAGE.get()


def record_llm_usage(stage: str, usage: Mapping[str, int] | None, elapsed_ms: float) -> None:
    if (stats := _USAGE.get()) is not None:
        stats.add(_STAGE.get() or stage, usage or {}, elapsed_ms)


def record_stage_timing(stage: str, elapsed_ms: float) -> None:
    if (stats := _USAGE.get()) is not None:
        stats.stage_timings_ms[stage] = stats.stage_timings_ms.get(stage, 0) + elapsed_ms


@contextmanager
def track_stage(stage: str) -> Iterator[None]:
    """Attribute nested calls and measure overlapping work in this stage once."""
    token = _STAGE.set(stage)
    stats = _USAGE.get()
    if stats is not None:
        count, start = stats._active_timings.get(stage, (0, perf_counter()))
        stats._active_timings[stage] = (count + 1, start)
    try:
        yield
    finally:
        if stats is not None:
            count, start = stats._active_timings[stage]
            if count == 1:
                del stats._active_timings[stage]
                record_stage_timing(stage, (perf_counter() - start) * 1000)
            else:
                stats._active_timings[stage] = (count - 1, start)
        _STAGE.reset(token)


@contextmanager
def capture_translation_models() -> Iterator[set[str]]:
    models: set[str] = set()
    token = _MODELS.set(models)
    try:
        yield models
    finally:
        _MODELS.reset(token)


def record_translation_model(model: str) -> None:
    models = _MODELS.get()
    if models is not None and isinstance(model, str) and model.strip():
        models.add(model.strip())
