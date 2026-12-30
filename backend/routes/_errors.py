"""Safe HTTP responses for upstream LLM failures."""

import logging
from typing import NoReturn

from fastapi import HTTPException

from ..translator.llm_client import LLMAuthError, LLMConfigError, LLMRateLimitError

logger = logging.getLogger(__name__)


def raise_llm_http_error(exc: Exception, *, fallback_detail: str, context: str) -> NoReturn:
    if isinstance(exc, LLMAuthError):
        raise HTTPException(
            status_code=401, detail="模型接口鉴权失败，请在设置中检查 API Key"
        ) from exc
    if isinstance(exc, LLMRateLimitError):
        raise HTTPException(status_code=429, detail="模型请求过于频繁，请稍后再试") from exc
    if isinstance(exc, LLMConfigError):
        raise HTTPException(
            status_code=400, detail="模型配置不完整，请先在设置中检查接口地址与模型"
        ) from exc
    logger.warning("%s failed (%s)", context, type(exc).__name__)
    raise HTTPException(status_code=502, detail=fallback_detail) from exc
