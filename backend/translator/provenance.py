"""Collect actual model routes reported by translation calls in one job stage."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_MODELS: ContextVar[set[str] | None] = ContextVar("translation_models", default=None)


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
