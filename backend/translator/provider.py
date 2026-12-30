"""Provider retry policy shared with the isolated BabelDOC worker."""

import re

FALLBACK_SERVER_ERRORS = frozenset({500, 502, 503, 504, 524})
FALLBACK_TRANSIENT_RETRIES = 1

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
