"""PaperFlow translation engine: OpenAI-compatible LLM client, pipeline, and BabelDOC runner.

Exports use PEP 562 lazy attribute loading so `.babeldoc/bin/python -m backend.translator.babel_worker`
can execute without pulling `.venv`-only dependencies such as `aiosqlite` or `bs4`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .babel_runner import BabelDocRunner
    from .llm_client import LLMClient
    from .pipeline import TranslationPipeline

__all__ = [
    "LLMClient",
    "TranslationPipeline",
    "BabelDocRunner",
]


def __getattr__(name: str) -> Any:
    if name == "LLMClient":
        from .llm_client import LLMClient

        return LLMClient
    if name == "TranslationPipeline":
        from .pipeline import TranslationPipeline

        return TranslationPipeline
    if name == "BabelDocRunner":
        from .babel_runner import BabelDocRunner

        return BabelDocRunner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
