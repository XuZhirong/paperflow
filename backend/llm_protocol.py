"""Shared LLM writing guidance and tolerant XML/JSON parsing for PaperFlow."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from itertools import islice
from typing import Any

RESEARCH_NOTES_STYLE_GUIDANCE = (
    "像有经验的研究者给同事写阅读笔记。用具体的名词和动词，写自然的中文短句。"
    "直接写改了什么、结果差多少、缺哪项对照。避免刻意对仗和宣传口吻。"
    "禁用「核心洞见」「底层逻辑」「范式」「赋能」「值得关注」「最有价值的是」"
    "「从……维度来看」「不仅……更……」等套话。"
)

_XML_ATTR_RE = re.compile(r'([A-Za-z_][A-Za-z0-9_-]*)\s*=\s*(?:"([^"]*)"|\'([^\']*)\')')
_XML_Q_RE = re.compile(
    r"<q[ \t]*>"
    r"(?:((?:(?!<q[ \t]*>).)*?)</q(?![A-Za-z0-9_-])[ \t]*>?"
    r"|[ \t]*([^\n]*?)(?=<q[ \t]*>|</(?:followups|questions)(?![A-Za-z0-9_-])|\n|$))",
    re.DOTALL | re.IGNORECASE,
)
_JSON_FENCE_RE = re.compile(r"```(?:json\b)?\s*([\[{].*?)\s*```", re.DOTALL | re.IGNORECASE)
_JSON_START_RE = re.compile(r'\{\s*(?=["}])|\[\s*(?=[\[\]{"0-9-]|(?:true|false|null)\b)')
# \b, \f and \r rarely precede a word in prose. Use command names for \n and \t
# so ordinary newlines and tabs such as "\nHowever" and "\tIndented" survive.
_LATEX_COLLISIONS = re.compile(
    r"\\(?:[bfr][a-z]+|(?:text[A-Za-z]*|tfrac|tbinom|tan|tanh|top|triangle[A-Za-z]*|tau|theta|"
    r"times|tilde|to|tag|tiny|therefore|thick(?:approx|sim|space)|thinspace|tt|twohead(?:left|right)arrow|"
    r"nabla|natural|ne|nearrow|neg(?:medspace|thickspace|thinspace)?|neq|newline|newcommand|nexists|"
    r"nobreak(?:space)?|noindent|nolimits|nonumber|norm(?:alsize)?|not|notag|notin|notni|ni|nu|"
    r"n(?:[lL](?:eft|eftright)|[rR]ight)arrow|n(?:leq|geq)(?:q|slant)?|n(?:less|gtr|cong|sim)|"
    r"n(?:short)?(?:mid|parallel)|n(?:sub|sup)seteq(?:q)?|n(?:prec|succ)(?:eq)?|"
    r"ntriangle[A-Za-z]*|n[vV][dD]ash|nwarrow)(?![A-Za-z]))"
)
_JSON_UNICODE = re.compile(r"\\u[0-9a-fA-F]{4}")


def _read_json_container(raw: str, start: int) -> tuple[str, int] | None:
    """Balance the JSON envelope while repairing escapes inside its strings."""
    out: list[str] = []
    depth, index = 0, start
    in_string = False
    while index < len(raw):
        char = raw[index]
        if in_string:
            if char == "\\" and index + 1 < len(raw):
                following = raw[index + 1]
                if (
                    _LATEX_COLLISIONS.match(raw, index)
                    or (following not in '"\\/bfnrt' and not _JSON_UNICODE.match(raw, index))
                ):
                    out.append("\\")
                out.append(raw[index:index + 2])
                index += 2
                continue
            if char == '"':
                in_string = False
            elif ord(char) < 32:
                char = json.dumps(char)[1:-1]
        elif char == '"':
            in_string = True
        elif char in "{[":
            depth += 1
        elif char in "}]":
            depth -= 1
            if depth == 0:
                return "".join(out) + char, index + 1
        out.append(char)
        index += 1
    return None


def parse_xml_attrs(attr_str: str) -> dict[str, str]:
    """Parse key="value" / key='value' attributes from an XML opening tag."""
    attrs: dict[str, str] = {}
    for m in _XML_ATTR_RE.finditer(attr_str):
        key = m.group(1).strip().lower()
        val = (m.group(2) if m.group(2) is not None else m.group(3) or "").strip()
        attrs[key] = val
    return attrs


def iter_json_payloads(raw: str) -> Iterator[Any]:
    """Yield whole JSON envelopes from model prose or Markdown fences."""
    text = raw.strip()
    if text.startswith("<"):
        return  # Legacy XML answers can contain literal JSON in their bodies.
    for match in _JSON_FENCE_RE.finditer(text):
        if extracted := _read_json_container(match[1], 0):
            try:
                yield json.loads(extracted[0])
            except (ValueError, RecursionError):
                pass
    consumed_until = 0
    for match in islice(_JSON_START_RE.finditer(text), 32):
        start = match.start()
        if start < consumed_until:
            continue
        extracted = _read_json_container(text, start)
        if extracted is None:
            return  # Never accept a child of an incomplete response.
        candidate, consumed_until = extracted
        try:
            value = json.loads(candidate)
        except (ValueError, RecursionError):
            continue
        if isinstance(value, dict) or start == 0 or any(isinstance(item, (dict, str)) for item in value):
            yield value


def try_parse_json_payload(raw: str) -> Any | None:
    """Read an object or array, tolerating Markdown fences and bare LaTeX."""
    array = None
    for value in iter_json_payloads(raw):
        if isinstance(value, dict):
            return value
        if array is None:
            array = value
    return array


def clean_short_line(text: str, max_chars: int = 160) -> str:
    """Collapse whitespace, strip leading bullet/number markers, and cap length."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    cleaned = re.sub(r"^(?:[-*•]+|\d+[.)、])\s*", "", cleaned).strip()
    if len(cleaned) > max_chars:
        return cleaned[: max_chars - 1].rstrip() + "…"
    return cleaned


def dedupe_nonempty(items: list[str], *, limit: int = 3, max_chars: int = 180) -> list[str]:
    """Normalize, deduplicate case-insensitively, and cap a list of short lines."""
    seen: set[str] = set()
    result: list[str] = []
    for raw in items:
        cleaned = clean_short_line(str(raw), max_chars=max_chars)
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(cleaned)
        if len(result) >= limit:
            break
    return result


def normalize_starter_questions(raw: Any) -> list[str]:
    """Accept only short, distinct strings from a model's question list."""
    if not isinstance(raw, list):
        return []
    return dedupe_nonempty([item for item in raw if isinstance(item, str)], limit=4)


def extract_xml_tag(
    raw: str,
    tag: str,
    *,
    stop_tags: tuple[str, ...] = (),
    stop_at_newline: bool = False,
) -> tuple[str | None, tuple[int, int] | None]:
    """Extract content of an XML protocol tag, tolerating unclosed or missing-'>' tags."""
    esc = re.escape(tag)
    closed_re = re.compile(
        rf"<{esc}(?![A-Za-z0-9_-])(?:[ \t]*>|[ \t:：]*)(.*?)</{esc}(?![A-Za-z0-9_-])[ \t]*>?",
        re.DOTALL | re.IGNORECASE,
    )
    m_closed = closed_re.search(raw)
    if m_closed:
        return m_closed.group(1), m_closed.span()

    open_re = re.compile(
        rf"<{esc}(?![A-Za-z0-9_-])(?:[ \t]*>|[ \t:：]*)",
        re.IGNORECASE,
    )
    m_open = open_re.search(raw)
    if not m_open:
        return None, None

    content_start = m_open.end()
    if stop_at_newline and m_open.group(0).endswith(">"):
        while content_start < len(raw) and raw[content_start] in " \t\r\n":
            content_start += 1

    end_idx = len(raw)
    if stop_tags:
        stop_alt = "|".join(re.escape(t) for t in sorted(stop_tags, key=len, reverse=True))
        m_stop = re.search(
            rf"</?(?:{stop_alt})(?![A-Za-z0-9_-])",
            raw[content_start:],
            re.IGNORECASE,
        )
        if m_stop:
            end_idx = min(end_idx, content_start + m_stop.start())

    if stop_at_newline:
        nl_pos = raw.find("\n", content_start, end_idx)
        if nl_pos != -1:
            end_idx = nl_pos

    return raw[content_start:end_idx], (m_open.start(), end_idx)


def strip_xml_block(
    text: str,
    tag: str,
    *,
    stop_tags: tuple[str, ...] = (),
    strip_unclosed: bool = False,
) -> str:
    """Remove full `<tag>...</tag>` sections (and optionally unclosed `<tag>...` blocks)."""
    esc = re.escape(tag)
    cleaned = re.sub(
        rf"<{esc}(?![A-Za-z0-9_-])(?:\s+[^<>\n]*>|[ \t]*>|[ \t:：]*).*?</{esc}(?![A-Za-z0-9_-])[ \t]*>?",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if not strip_unclosed:
        return cleaned

    open_re = re.compile(
        rf"<{esc}(?![A-Za-z0-9_-])(?:\s+[^<>\n]*>|[ \t]*>|[ \t:：]*)",
        re.IGNORECASE,
    )
    while True:
        m = open_re.search(cleaned)
        if not m:
            break
        end_idx = len(cleaned)
        if stop_tags:
            stop_alt = "|".join(re.escape(t) for t in sorted(stop_tags, key=len, reverse=True))
            m_stop = re.search(
                rf"</?(?:{stop_alt})(?![A-Za-z0-9_-])",
                cleaned[m.end() :],
                re.IGNORECASE,
            )
            if m_stop:
                end_idx = m.end() + m_stop.start()
        cleaned = cleaned[: m.start()] + cleaned[end_idx:]
    return cleaned


def strip_protocol_tags(text: str, tags: tuple[str, ...]) -> str:
    """Strip complete, malformed/unclosed, and trailing partial XML protocol tags without harming math."""
    if not text or not tags:
        return text

    sorted_tags = sorted(tags, key=len, reverse=True)
    all_alt = "|".join(re.escape(t) for t in sorted_tags)
    multi_tags = tuple(t for t in sorted_tags if len(t) > 1)

    cleaned = text
    # 1. Complete tags with closing `>`: <tag>, </tag>, <tag attr="v">
    cleaned = re.sub(
        rf"</?(?:{all_alt})(?![A-Za-z0-9_-])(?:\s+[^<>]*)?\s*>",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    # 2. Malformed closing tags missing `>`: </tag
    cleaned = re.sub(
        rf"</(?:{all_alt})(?![A-Za-z0-9_-])[ \t]*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    if multi_tags:
        multi_alt = "|".join(re.escape(t) for t in multi_tags)
        # 3. Malformed opening tags missing `>` with attributes (including truncated quotes at EOL)
        cleaned = re.sub(
            rf"<(?:{multi_alt})(?![A-Za-z0-9_-])"
            r"(?:\s+[A-Za-z_][A-Za-z0-9_-]*\s*=\s*(?:\"[^\"\n]*(?:\"|$)|'[^'\n]*(?:'|$)|[^\s<>\"'\n]+))+[ \t]*",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        # 4. Malformed opening multi-letter protocol tags missing `>`: <key_takeaway, <answer, ...
        cleaned = re.sub(
            rf"<(?:{multi_alt})(?![A-Za-z0-9_-])[ \t]*",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
    # 5. Standalone unclosed `<q` line (never collides with math like `$p < q$`)
    if "q" in tags:
        cleaned = re.sub(
            r"(?m)^[ \t]*<q(?![A-Za-z0-9_-])[ \t]*$",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )

    # 6. Truncated partial protocol tag at end of output (e.g. `</answ`, `</`, `<foll`, `<key_take`)
    rstripped = cleaned.rstrip()
    tail_m = re.search(r"(</?)([A-Za-z_]*)$", rstripped)
    if tail_m:
        prefix, ident = tail_m.group(1), tail_m.group(2).lower()
        is_closing_prefix = prefix == "</" and (
            not ident or any(t.startswith(ident) for t in sorted_tags)
        )
        is_opening_prefix = (
            prefix == "<"
            and len(ident) >= 2
            and any(t.startswith(ident) for t in multi_tags)
        )
        if is_closing_prefix or is_opening_prefix:
            cleaned = rstripped[: tail_m.start()].rstrip()

    return cleaned


def extract_q_items(text: str, *, tags: tuple[str, ...], limit: int = 3) -> list[str]:
    """Extract `<q>` items (closed or unclosed) and strip protocol tags cleanly."""
    items: list[str] = []
    for m in _XML_Q_RE.finditer(text):
        raw_q = m.group(1) if m.group(1) is not None else (m.group(2) or "")
        cleaned = strip_protocol_tags(raw_q, tags)
        if cleaned:
            items.append(cleaned)
    return dedupe_nonempty(items, limit=limit)


def derive_takeaway_from_answer(answer_md: str) -> str:
    """Derive a clean short takeaway from the first non-empty line without damaging math `>`."""
    first_line = next((ln.strip() for ln in answer_md.splitlines() if ln.strip()), "")
    if not first_line:
        return ""
    cleaned = re.sub(r"^(?:[>#]+\s*|(?:[-*•]+)\s+)+", "", first_line)
    cleaned = re.sub(r"(\*\*|__|~~|`)", "", cleaned)
    return clean_short_line(cleaned, max_chars=100)


def _normalize_takeaway_strict(text: str) -> str:
    """Normalize whitespace, markdown emphasis, leading labels, and trailing sentence punctuation.

    Strictly preserves ALL digits, signs (`+`, `-`, `±`), operators (`%`, `<`, `>`, `/`), and units
    so numerically or sign-distinct lines (e.g. `-8%` vs `8%`) never collide.
    """
    cleaned = text.strip()
    cleaned = re.sub(r"^(?:[>#]+\s*|(?:[-*•]+)\s+)+", "", cleaned)
    cleaned = re.sub(r"(\*\*|__|~~|`)", "", cleaned)
    if len(cleaned) >= 2 and cleaned[0] == "*" and cleaned[-1] == "*":
        cleaned = cleaned[1:-1].strip()
    cleaned = re.sub(
        r"^(?:核心要点|核心结论|一句话总结|核心总结|要点|结论|总结|key\s*takeaway|takeaway)\s*[:：—]\s*(?=\S)",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"[。！？.!?;；:：]+$", "", cleaned.strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned.casefold()


def dedupe_leading_takeaway(answer_md: str, key_takeaway: str) -> str:
    """Drop the first non-empty line of `answer_md` only on a strict normalized match with `key_takeaway`."""
    if not answer_md or not key_takeaway:
        return answer_md
    lines = answer_md.splitlines()
    first_idx = next((i for i, ln in enumerate(lines) if ln.strip()), None)
    if first_idx is None:
        return answer_md
    rest = "\n".join(lines[first_idx + 1 :]).strip()
    if not rest:
        return answer_md

    nt = _normalize_takeaway_strict(key_takeaway)
    nf = _normalize_takeaway_strict(lines[first_idx])
    if nt and nf and nt == nf:
        return rest
    return answer_md
