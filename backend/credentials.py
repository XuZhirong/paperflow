"""Credential redaction shared by provider clients and isolated workers."""

import json
import re
from urllib.parse import quote, quote_plus

_SECRET_RE = re.compile(
    r"""\bbearer\s+[\w.~+/=-]+|\bsk-[\w-]{8,}|"""
    r"""\b(?:api[_ -]?key|token|secret|password|(?:proxy-)?authorization)\b["']?\s*[:=]\s*"""
    r"""(?:"[^"]*"|'[^']*'|(?:bearer\s+)?[^\s,;]+)""",
    re.IGNORECASE,
)


def redact_secret_text(text: str, api_key: str = "", *, preserve_whitespace: bool = False) -> str:
    if secret := api_key.strip():
        encoded = {secret, quote(secret, safe=""), quote_plus(secret), json.dumps(secret, ensure_ascii=False)[1:-1]}
        for variant in sorted(encoded, key=len, reverse=True):
            text = text.replace(variant, "[redacted]")
    redacted = _SECRET_RE.sub("[redacted]", text)
    return redacted if preserve_whitespace else " ".join(redacted.split())
