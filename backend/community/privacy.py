"""Remove credential-like text and local filesystem paths from public records."""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Any
from urllib.parse import unquote

from bs4 import BeautifulSoup, NavigableString

_WINDOWS_ROOT = (
    r"Users|Windows|Program[ \t]*Files(?:[ \t]*\(x86\))?|ProgramData|Temp|"
    r"Documents|Desktop|Downloads|home|work|projects?|data"
)
_WINDOWS_SEGMENT = r"""[^\\/:\s<>"'{}$^_]+"""
_PATH_REFERENCE = re.compile(
    r"""(?P<web>(?i:https?)://[^\s<>"]+)"""
    r"""|(?i:file://)[^\s<>"']*"""
    r"""|(?<![\w/])/(?:Users|home)/[^\s/<>"']+(?:/[^\s<>"']*)?"""
    rf"""|(?<![\w\\])[A-Za-z]:[\\/](?i:{_WINDOWS_ROOT})[\\/][^\s<>"']*"""
    rf"""|(?<![\w\\])[A-Za-z]:(?P<generic_drive>[\\/]{_WINDOWS_SEGMENT}(?:[\\/]{_WINDOWS_SEGMENT})+[\\/]?)"""
    r"""(?=$|[\s<>"'])""",
)
_TEX_COMMANDS = re.compile(r"(?:\\[A-Za-z]+)+[.,;:!?)]*")
_TEX_CONTROL_WORD = re.compile(r"\\[A-Za-z]+")
_TEX_MATH = re.compile(
    r"(?<!\\)(?:\$\$.*?\$\$|\$(?:\\.|[^$\\])*\$|\\\(.*?\\\)|\\\[.*?\\\])",
    re.DOTALL,
)
_SECRET = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{16,}|"
    r"github_pat_[A-Za-z0-9_]{16,}|(?:AKIA|ASIA)[A-Z0-9]{16}|"
    r"AIza[A-Za-z0-9_-]{35}|xox[baprs]-[A-Za-z0-9-]{16,})(?![\w-])"
    r"|\b(?i:Bearer)[ \t]+[A-Za-z0-9._~+/=-]{20,}"
    r"|\b(?i:api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|private[_-]?key|aws_secret_access_key)"
    r"""\s*[:=]\s*["']?[A-Za-z0-9._~+/=-]{16,}["']?""",
)
_PRIVATE_KEY = re.compile(
    r"-----BEGIN (?P<label>(?:[A-Z0-9]+ )*PRIVATE KEY)-----(?:.*?-----END (?P=label)-----)?",
    re.DOTALL,
)
_INVALID_TEXT = re.compile(r"[\x00\ud800-\udfff]")
_PRIVATE_FIELDS = frozenset("""
    annotations chat_threads chat_messages api_key user_rating starred reading_progress reading_status
    input_raw quality_report tex_source_path scoped_css_path last_scroll_anchor last_opened_at
    collection_ids error_message paper_id
""".split())
_MARKUP = re.compile(r"<(?:[a-z][a-z0-9:_-]*(?=[\s/>])|[?!])", re.IGNORECASE)


def _redact(text: str) -> str:
    math_spans: list[tuple[int, int]] | None = None

    def redact_path(match: re.Match[str]) -> str:
        nonlocal math_spans
        if match["web"]:
            return match[0]
        tail = match["generic_drive"]
        if tail and _TEX_CONTROL_WORD.match(tail):
            # Generic backslash paths and bare TeX control words can look identical.
            if _TEX_COMMANDS.fullmatch(tail):
                return match[0]
            if math_spans is None:
                math_spans = [formula.span() for formula in _TEX_MATH.finditer(text)]
            if any(start <= match.start() < end for start, end in math_spans):
                return match[0]
        return "[local path removed]"

    text = _PATH_REFERENCE.sub(redact_path, text)
    return _SECRET.sub("[redacted]", _PRIVATE_KEY.sub("[redacted]", text))


def scrub_text(text: str) -> str:
    clean = _redact(_INVALID_TEXT.sub("", text))
    # Catch encoded credentials and paths without decoding the entire source string.
    def scrub_encoded(match: re.Match[str]) -> str:
        token = match[0]
        decoded = unicodedata.normalize("NFKC", html.unescape(unquote(token)))
        if decoded != token and _redact(decoded) != decoded:
            return "[redacted]"
        return token

    if "%" in clean or "&" in clean or not clean.isascii():
        clean = re.sub(r"[^\s<>\"']+", scrub_encoded, clean)
    return clean


def scrub_value(value: Any, *, markup: bool = False) -> Any:
    if isinstance(value, dict):
        return {
            scrub_text(key): scrub_value(child, markup=markup) for key, child in value.items()
            if key.lower() not in _PRIVATE_FIELDS and not key.lower().endswith("_pdf_path")
        }
    if isinstance(value, list):
        return [scrub_value(child, markup=markup) for child in value]
    if not isinstance(value, str):
        return value
    clean = scrub_text(value)
    if clean == value or not markup or not _MARKUP.search(value):
        return clean
    soup = BeautifulSoup(value, "html.parser")
    for element in soup.find_all(True):
        for name, attribute in element.attrs.items():
            if isinstance(attribute, list):
                element.attrs[name] = [scrub_text(item) for item in attribute]
            else:
                element.attrs[name] = scrub_text(attribute)
    for item in soup.find_all(string=True):
        if type(item) is NavigableString:
            item.replace_with(scrub_text(str(item)))
    return str(soup)
