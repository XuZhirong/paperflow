"""Provider retry and optional parameter policy shared with the isolated BabelDOC worker."""

import re
from typing import Any

DEFAULT_REASONING_EFFORT = "medium"
FALLBACK_SERVER_ERRORS = frozenset({500, 502, 503, 504, 524})
FALLBACK_TRANSIENT_RETRIES = 1

_VISION_REJECTION_RE = re.compile(
    r"image_url|vision|multi[- ]?modal|content.{0,40}(?:must be|expected) a (?:valid )?string|"
    r"does not support image|unsupported content|image input|only supports text|text[- ]only|string_type",
    re.IGNORECASE,
)
_DASHSCOPE_CONTENT_FILTER_MSG = (
    "系统检测到输入或生成内容可能包含不安全或敏感内容，"
    "请您避免输入易产生敏感内容的提示语，感谢您的配合。"
)
_OPTION_NAMES = {
    "reasoning_effort": re.compile(r"\breasoning[_ -]?effort\b", re.IGNORECASE),
    "stream_options": re.compile(r"\b(?:stream[_ -]?options|include[_ -]?usage)\b", re.IGNORECASE),
}
OPTIONAL_CHAT_PARAMETERS = tuple(_OPTION_NAMES)
_ERROR_FIELDS = (
    "error", "message", "msg", "detail", "details", "errors", "param", "loc", "field", "path", "type", "code",
)

# Effort values can differ in support even for the same model.
ChatParameterSupport = dict[tuple[str, str | None], bool]


def chat_error_text(body: object) -> str:
    """Read validation messages and field paths without including echoed request input."""
    if isinstance(body, str):
        return body
    if isinstance(body, dict):
        body = [body[key] for key in _ERROR_FIELDS if key in body]
    if isinstance(body, list):
        return " ".join(filter(None, map(chat_error_text, body)))
    return ""


def is_vision_rejection(detail: str) -> bool:
    return bool(_VISION_REJECTION_RE.search(detail))


def is_dashscope_content_filter(detail: str) -> bool:
    return _DASHSCOPE_CONTENT_FILTER_MSG in detail


def normalize_finish_reason(reason: object) -> str | None:
    return (reason.strip().lower() or None) if isinstance(reason, str) else None


class ChatParameterProbe:
    """Try the largest remaining set of optional chat parameters first."""

    def __init__(self, support: ChatParameterSupport, *, reasoning_effort: str | None, stream: bool) -> None:
        self._support = support
        self._values: dict[str, Any] = {}
        reasoning_effort = (reasoning_effort or "").strip()
        if reasoning_effort:
            self._values["reasoning_effort"] = reasoning_effort
        if stream:
            self._values["stream_options"] = {"include_usage": True}
        self._keys = {
            name: (name, reasoning_effort if name == "reasoning_effort" else None)
            for name in self._values
        }

    def needs_probe(self) -> bool:
        return any(key not in self._support for key in self._keys.values())

    def start(self) -> dict[str, Any]:
        # Read the cache after acquiring the probe lock. Confirmed fields stay fixed in every attempt.
        known = tuple(name for name, key in self._keys.items() if self._support.get(key) is True)
        self._probing = tuple(name for name, key in self._keys.items() if key not in self._support)
        self._active = known + self._probing
        self._remaining = [tuple(name for name in self._active if name != drop) for drop in self._probing]
        if len(self._probing) == 2:
            self._remaining.append(known)
        self._rejected: set[str] = set()
        return {name: self._values[name] for name in self._active}

    def retry(self, status: int | None, detail: str, *, has_images: bool = False) -> dict[str, Any] | None:
        if (
            not self._remaining
            or status not in {400, 422}
            or is_dashscope_content_filter(detail)
            or (has_images and is_vision_rejection(detail))
        ):
            return None
        self._rejected.update(name for name in self._active if _OPTION_NAMES[name].search(detail))
        while self._remaining:
            candidate = self._remaining.pop(0)
            if self._rejected.isdisjoint(candidate):
                self._active = candidate
                return {name: self._values[name] for name in candidate}
        return None

    def accept(self) -> None:
        for name in self._probing:
            self._support[self._keys[name]] = name in self._active


_STATUS_BY_NAME = {
    "authentication_error": 401, "invalid_api_key": 401, "unauthenticated": 401, "unauthorized": 401,
    "permission_error": 403, "permission_denied": 403, "forbidden": 403,
    "rate_limit_error": 429, "rate_limit_exceeded": 429, "too_many_requests": 429, "resource_exhausted": 429,
    "invalid_request_error": 400, "bad_request": 400, "invalid_argument": 400,
    "not_found": 404, "not_found_error": 404, "model_not_found": 404,
    "unprocessable_entity": 422, "validation_error": 422,
    "server_error": 500, "internal_error": 500, "internal_server_error": 500,
    "upstream_error": 502, "bad_gateway": 502,
    "overloaded_error": 503, "service_unavailable": 503, "unavailable": 503, "gateway_timeout": 504,
}


def provider_error_details(payload: object) -> tuple[int | None, str]:
    envelope = payload if isinstance(payload, dict) else {}
    error = envelope.get("error", payload)
    fields = error if isinstance(error, dict) else {}
    message = fields.get("message") or envelope.get("message") or error
    message = message if isinstance(message, str) else ""
    codes = [
        str(obj[key]).strip().lower()
        for obj in (fields, envelope)
        for key in ("status", "status_code", "code", "type")
        if isinstance(obj.get(key), (str, int))
    ]
    for code in codes:
        if match := re.match(r"(?:http\s+)?([45]\d{2})\b", code):
            return int(match[1]), message
    for code in codes:
        if status := _STATUS_BY_NAME.get(re.sub(r"[-\s]+", "_", code)):
            return status, message
    if match := re.search(r"(?:^|\b(?:http|status|code)\s*[:=]?\s+)([45]\d{2})\b", message, re.I):
        return int(match[1]), message
    for phrase, status in (
        ("invalid api key", 401), ("unauthorized", 401), ("forbidden", 403),
        ("rate limit", 429), ("too many requests", 429), ("upstream", 502),
        ("bad gateway", 502), ("overloaded", 503), ("unavailable", 503),
        ("timeout", 504), ("timed out", 504), ("超时", 504),
    ):
        if phrase in message.lower():
            return status, message
    return None, message
