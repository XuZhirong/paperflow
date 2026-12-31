"""Validate translation framing and source integrity."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from ..schemas import PaperBlock
from ..security import (
    PlaceholderRestoreError,
    normalize_translation_placeholders,
    render_translated_html,
    translation_emphasis_counts,
)

# XML block framing & placeholder patterns
_CODE_FENCE_RE = re.compile(r"^\s*```(?:xml|html|markdown|text)?\s*\n?(.*?)\n?```\s*$", re.DOTALL | re.IGNORECASE)
_XML_BLOCK_RE = re.compile(
    r"<block\s+id\s*=\s*[\"']([^\"']+)[\"']\s*>(.*?)</block>",
    re.DOTALL | re.IGNORECASE,
)
_BLOCK_TAG_RE = re.compile(r"<\s*/?\s*block(?=[\s/>]|$)", re.IGNORECASE)
_VALID_PH_RE = re.compile(r"<ph\s+id=[\"']([A-Za-z0-9_-]+)[\"']\s*/?>")
_CORRUPTED_PH_RE = re.compile(
    r"(?:<\s*/?\s*ph\b|＜\s*/?\s*ph\b|【\s*ph\b|［\s*ph\b|\[\s*ph\s+id\s*=|\{\s*ph\s+id\s*=|\bph\s+id\s*[=＝])",
    re.IGNORECASE,
)

# Text normalization helpers
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_LATEX_CMD_RE = re.compile(r"\\[A-Za-z]+")
_LATEX_MACRO_RE = re.compile(r"(?<!\\)\\([A-Za-z@]+)\*?[ \t]*(?:\[[^\]\r\n]*\][ \t]*)*\{")
_INLINE_CODE_SPAN_RE = re.compile(r"(?<![\\`])`[^`\r\n]+`(?!`)")
_CODE_IDENT_RE = re.compile(r"\b[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+(?:/[A-Za-z0-9_.-]+)*\b")
_EN_WORD_RE = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*")
_ACRONYM_OR_MIXED_RE = re.compile(
    r"^(?:[A-Z0-9]{2,}|[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Za-z]+\d+[A-Za-z0-9.-]*|\d+[A-Za-z]+)$"
)
_PROSE_WORD_RE = re.compile(r"\b(?:the|this|that|which|with|from|were|have|been|because|while|using|into|for|and|of|on|our)\b")
_PROSE_SENTENCE_RE = re.compile(r"[a-z][.!?](?:\s|$)")
_REPEATED_OUTPUT_RE = re.compile(r"(.{12,180}?[。！？.!?])(?:\s*\1){3,}\s*$", re.DOTALL)


@dataclass(slots=True)
class BlockQAResult:
    """Validation outcome for a single translated or polished block."""

    passed: bool
    rendered_html: str | None = None
    flags: list[str] = field(default_factory=list)
    hard_errors: list[str] = field(default_factory=list)

    @property
    def has_hard_errors(self) -> bool:
        return bool(self.hard_errors)

    @property
    def diagnostic(self) -> str:
        return "; ".join(self.hard_errors)


# ---------------------------------------------------------------------------
# XML Block Framing Parser
# ---------------------------------------------------------------------------


def _unwrap_code_fence(raw_text: str) -> str:
    text = (raw_text or "").strip()
    m = _CODE_FENCE_RE.match(text)
    if m:
        return m.group(1).strip()
    return text


def parse_xml_blocks_strict(
    raw_text: str,
    expected_ids: list[str] | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Extract `<block id="...">...</block>` segments, rejecting and reporting duplicate block IDs."""
    unwrapped = _unwrap_code_fence(raw_text)
    occurrences: dict[str, list[str]] = {}
    for match in _XML_BLOCK_RE.finditer(unwrapped):
        block_id = match.group(1).strip()
        body = normalize_translation_placeholders(match.group(2).strip())
        if not block_id:
            continue
        occurrences.setdefault(block_id, []).append(body)

    allowed = set(expected_ids) if expected_ids is not None else None
    parsed: dict[str, str] = {}
    duplicate_ids: list[str] = []
    for bid, bodies in occurrences.items():
        if allowed is not None and bid not in allowed:
            continue
        if len(bodies) > 1:
            duplicate_ids.append(bid)
            continue
        parsed[bid] = bodies[0]
    return parsed, duplicate_ids


def parse_xml_blocks(
    raw_text: str,
    expected_ids: list[str] | None = None,
) -> dict[str, str]:
    """Extract unique `<block id="...">...</block>` segments (excluding duplicate IDs)."""
    parsed, _ = parse_xml_blocks_strict(raw_text, expected_ids=expected_ids)
    return parsed


def parse_single_block_response(raw_text: str, block_id: str) -> str:
    """Accept plain text or one complete wrapper with the expected ID."""
    unwrapped = _unwrap_code_fence(raw_text)
    tags = _BLOCK_TAG_RE.findall(unwrapped)
    if not tags:
        return normalize_translation_placeholders(unwrapped)
    match = _XML_BLOCK_RE.search(unwrapped)
    if len(tags) != 2 or match is None or match.group(1).strip() != block_id:
        return ""
    return normalize_translation_placeholders(match.group(2).strip())


# ---------------------------------------------------------------------------
# Text Cleaning & Token Counting
# ---------------------------------------------------------------------------


def strip_placeholders(text: str) -> str:
    return _VALID_PH_RE.sub(" ", normalize_translation_placeholders(text or ""))


def _strip_keep_terms(text: str, keep_terms: Iterable[str]) -> str:
    cleaned = text
    terms = sorted(
        {t.strip() for t in keep_terms if t and t.strip()},
        key=len,
        reverse=True,
    )
    for term in terms:
        pattern = re.compile(
            rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])",
            re.IGNORECASE,
        )
        cleaned = pattern.sub(" ", cleaned)
    return cleaned


def _extract_prose_english_words(text: str, keep_terms: Iterable[str]) -> list[str]:
    no_ph = strip_placeholders(text)
    no_urls = _URL_RE.sub(" ", no_ph)
    no_latex = _LATEX_CMD_RE.sub(" ", no_urls)
    no_code = _CODE_IDENT_RE.sub(" ", _INLINE_CODE_SPAN_RE.sub(" ", no_latex))
    no_keep = _strip_keep_terms(no_code, keep_terms)

    prose_words: list[str] = []
    for tok in _EN_WORD_RE.findall(no_keep):
        if len(tok) <= 1:
            continue
        if _ACRONYM_OR_MIXED_RE.match(tok):
            continue
        prose_words.append(tok)
    return prose_words


def validate_block_translation(
    block: PaperBlock,
    zh_text: str | None,
    *,
    keep_terms: Iterable[str] = (),
) -> BlockQAResult:
    """Reject only output with a concrete integrity failure."""
    flags: list[str] = []
    hard_errors: list[str] = []

    if zh_text is None or not zh_text.strip():
        return BlockQAResult(
            passed=False,
            flags=["empty_output"],
            hard_errors=["Translation output is empty or missing for this block."],
        )

    zh = normalize_translation_placeholders(zh_text.strip())
    if _BLOCK_TAG_RE.search(zh):
        return BlockQAResult(
            passed=False,
            flags=["block_framing_error"],
            hard_errors=["Translation contains residual <block> framing tags."],
        )

    # 1. Hard Check: Placeholder corruption & exact multiset parity
    expected_ids = [p.id for p in block.placeholders]
    found_ids = _VALID_PH_RE.findall(zh)

    stripped_valid_ph = _VALID_PH_RE.sub("", zh)
    if _CORRUPTED_PH_RE.search(stripped_valid_ph):
        flags.append("placeholder_corrupted")
        hard_errors.append(
            "Detected corrupted or malformed <ph> placeholder syntax (e.g. full-width brackets or broken tag)."
        )

    expected_counts = Counter(expected_ids)
    found_counts = Counter(found_ids)
    if expected_counts != found_counts:
        missing_ph = sorted((expected_counts - found_counts).elements())
        extra_ph = sorted((found_counts - expected_counts).elements())
        flags.append("placeholder_mismatch")
        hard_errors.append(
            f"Placeholder mismatch: missing={missing_ph}, extra={extra_ph}. "
            "Keep EVERY <ph id=\"...\"/> tag verbatim."
        )

    # 2. Hard Check: HTML safety during rendering and placeholder restoration
    rendered_html: str | None = None
    try:
        rendered_html = render_translated_html(zh, block.placeholders, strict=True)
    except PlaceholderRestoreError as exc:
        if "placeholder_mismatch" not in flags:
            flags.append("html_render_error")
        hard_errors.append(f"Safe HTML rendering failed: {exc}")

    plain_zh = strip_placeholders(zh)
    source_macros = set(_LATEX_MACRO_RE.findall(_URL_RE.sub(" ", strip_placeholders(block.en_text))))
    zh_prose = _INLINE_CODE_SPAN_RE.sub(" ", plain_zh)
    leaked_macros = set(_LATEX_MACRO_RE.findall(_URL_RE.sub(" ", zh_prose))) - source_macros
    if leaked_macros:
        flags.append("raw_latex")
        hard_errors.append(
            "Raw LaTeX commands in translation: "
            + ", ".join("\\" + macro for macro in sorted(leaked_macros))
            + ". Restore source math, citations and references through their placeholders."
        )

    source = strip_placeholders(block.en_text).strip()
    target = plain_zh.strip()
    source_emphasis = translation_emphasis_counts(normalize_translation_placeholders(block.en_text))
    target_emphasis = translation_emphasis_counts(zh)
    if any(expected > 0 and actual == 0 for actual, expected in zip(target_emphasis, source_emphasis, strict=True)):
        flags.append("missing_emphasis")
        hard_errors.append("Preserve the source bold and italic spans using **...** and *...*.")

    # Only unchanged, sentence-shaped long English prose is a deterministic miss.
    # Name rosters, references, code, and English terminology can be valid translations.
    if (
        block.kind in {"paragraph", "abstract"}
        and block.dom_tag not in {"code", "pre"}
        and not _CJK_CHAR_RE.search(target)
        and re.sub(r"\s+", " ", target) == re.sub(r"\s+", " ", source)
        and bool(_PROSE_SENTENCE_RE.search(source))
        and len(_PROSE_WORD_RE.findall(source.casefold())) >= 5
        and len(_extract_prose_english_words(source, keep_terms)) >= 35
    ):
        flags.append("unchanged_prose")
        hard_errors.append("The long English prose was returned verbatim. Translate its sentences into Chinese.")
    if _REPEATED_OUTPUT_RE.search(target) and not _REPEATED_OUTPUT_RE.search(source):
        flags.append("repeated_output")
        hard_errors.append("The translation ends in an unintended repetition loop.")

    return BlockQAResult(
        passed=not hard_errors,
        rendered_html=rendered_html if not hard_errors else None,
        flags=flags,
        hard_errors=hard_errors,
    )
