"""Tiered integrity, placeholder parity, and zero-omission anti-compression QA validator."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from ..config import QA_COMPRESSION_MIN_EN_WORDS, QA_COMPRESSION_MIN_ZH_RATIO
from ..schemas import PaperBlock
from ..security import PlaceholderRestoreError, render_translated_html

# Default anti-compression threshold (triggers targeted single-block retry)
DEFAULT_COMPRESSION_MIN_ZH_RATIO: float = 0.75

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
_ROSTER_LABEL_RE = re.compile(r"^[^,;，；:\uFF1A\n]{1,64}[:\uFF1A]")
_ROSTER_ITEM_RE = re.compile(r"[^,;，；、\n&]+")
_NAME_WORD = r"[^\W\d_]+(?:[-'\u2019][^\W\d_]+)*"
_NAME_WORD_RE = re.compile(_NAME_WORD)
_NAME_TOKEN_RE = re.compile(rf"(?:[A-Z]\.)+|{_NAME_WORD}\.?")
_ROSTER_MARKER_RE = re.compile(r"[\s*\u2020\u2021\u00a7\u00b9\u00b2\u00b3\u2070-\u2079\d]+$")
_NAME_PARTICLES = frozenset({"al", "da", "de", "del", "di", "dos", "du", "la", "le", "van", "von"})

# Common English function / narrative words for untranslated prose run detection
_COMMON_PROSE_RUN_RE = re.compile(
    r"(?:^|[^A-Za-z])([a-z]{2,}(?:\s+[a-zA-Z]{2,}){11,})(?:$|[^A-Za-z])"
)

# Abbreviations masked before counting English sentences
_EN_ABBREV_RE = re.compile(
    r"\b(?:e\.g|i\.e|et\s+al|etc|vs|fig|figs|tab|eq|eqs|sec|secs|app|ref|refs|dr|prof|mr|ms|mrs|no|vol|cf|al)\.",
    re.IGNORECASE,
)
_DECIMAL_DOT_RE = re.compile(r"(?<=\d)\.(?=\d)")

@dataclass(slots=True)
class BlockQAResult:
    """Validation outcome for a single translated or polished block."""

    passed: bool
    rendered_html: str | None = None
    flags: list[str] = field(default_factory=list)
    hard_errors: list[str] = field(default_factory=list)
    compression_errors: list[str] = field(default_factory=list)
    en_prose_words: int = 0
    zh_chars: int = 0
    zh_ratio: float | None = None
    sentence_collapse: bool = False

    @property
    def has_hard_errors(self) -> bool:
        return len(self.hard_errors) > 0

    @property
    def severe_compression(self) -> bool:
        return self.sentence_collapse or (
            self.zh_ratio is not None
            and self.en_prose_words >= QA_COMPRESSION_MIN_EN_WORDS
            and self.zh_ratio < QA_COMPRESSION_MIN_ZH_RATIO
        )

    @property
    def diagnostic(self) -> str:
        parts = [*self.hard_errors, *self.compression_errors]
        return "; ".join(parts)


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
        body = match.group(2).strip()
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
        return unwrapped
    match = _XML_BLOCK_RE.search(unwrapped)
    if len(tags) != 2 or match is None or match.group(1).strip() != block_id:
        return ""
    return match.group(2).strip()


# ---------------------------------------------------------------------------
# Text Cleaning & Token Counting
# ---------------------------------------------------------------------------


def strip_placeholders(text: str) -> str:
    return _VALID_PH_RE.sub(" ", text or "")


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
    no_code = _CODE_IDENT_RE.sub(" ", no_latex)
    no_keep = _strip_keep_terms(no_code, keep_terms)

    prose_words: list[str] = []
    for tok in _EN_WORD_RE.findall(no_keep):
        if len(tok) <= 1:
            continue
        if _ACRONYM_OR_MIXED_RE.match(tok):
            continue
        prose_words.append(tok)
    return prose_words


def _count_cjk_chars(text: str) -> int:
    return len(_CJK_CHAR_RE.findall(strip_placeholders(text)))


def _roster_name(item: str) -> str | None:
    name = _ROSTER_MARKER_RE.sub("", item.strip().removeprefix("and ").lstrip())
    tokens = name.split()
    if not 1 <= len(tokens) <= 4:
        return None
    capitalized = [t for t in tokens if t[0].isupper() and _NAME_TOKEN_RE.fullmatch(t)]
    if not capitalized or len(capitalized) < len(tokens) - 1:
        return None
    if any(t not in capitalized and t not in _NAME_PARTICLES for t in tokens):
        return None
    return name


def _has_roster_shape(names: list[str]) -> bool:
    if sum(len(name.split()) >= 2 for name in names) * 5 < len(names) * 3:
        return False
    # Repeated words in the middle of list items suggest a title-case outline.
    middle = Counter(word for name in names for word in set(name.casefold().split()[1:-1]))
    return all(count * 2 < len(names) for count in middle.values())


def _split_roster_prose(source: str, translated: str) -> tuple[str, str, set[str]]:
    """Remove only name-shaped list items, leaving category labels and prose subject to QA."""
    plain_source = strip_placeholders(source)
    source = plain_source.replace("&amp;", "&")
    label = _ROSTER_LABEL_RE.match(source)
    start = label.end() if label and len(_NAME_WORD_RE.findall(label[0])) <= 5 else 0
    items = [item for item in _ROSTER_ITEM_RE.finditer(source, start) if item[0].strip()]
    if len(items) < 6:
        return plain_source, translated, set()
    names = [_roster_name(item[0]) for item in items]
    matched = [(item, name) for item, name in zip(items, names, strict=True) if name is not None]
    if len(matched) * 4 >= len(items) * 3 and _has_roster_shape([name for _, name in matched]):
        roster = matched
    else:
        # A roster can sit next to prose in the same block. Only exempt runs that
        # independently meet the list requirement in that case.
        roster = []
        run: list[tuple[re.Match[str], str]] = []

        def _flush_run() -> None:
            if len(run) >= 6 and _has_roster_shape([name for _, name in run]):
                roster.extend(run)
            run.clear()

        for item, name in zip(items, names, strict=True):
            if name is not None:
                run.append((item, name))
            else:
                _flush_run()
        _flush_run()
    if not roster:
        return plain_source, translated, set()

    roster_names = {name for _, name in roster}
    joined_names = {name for item, name in roster if item[0].lstrip().startswith("and ")}
    roster_tokens = {
        word.casefold() for name in roster_names for word in _NAME_WORD_RE.findall(name)
    }
    for item, _ in reversed(roster):
        source = source[:item.start()] + " " + source[item.end():]
    translated = translated.replace("&amp;", "&")
    for name in sorted(roster_names, key=lambda name: (-len(name), name)):
        pattern = r"\s+".join(re.escape(token) for token in name.split())
        if name in joined_names:
            pattern = rf"(?:and\s+)?{pattern}"
        translated = re.sub(rf"(?<![A-Za-z]){pattern}(?![A-Za-z])", " ", translated, flags=re.IGNORECASE)
    return source, translated, roster_tokens


def _count_en_sentences(en_text: str) -> int:
    text = strip_placeholders(en_text)
    text = _URL_RE.sub(" ", text)
    text = _EN_ABBREV_RE.sub(" ABBR ", text)
    text = _DECIMAL_DOT_RE.sub("_", text)
    parts = re.split(r"[.!?]+(?:\s+|$)", text)
    return sum(1 for p in parts if len(_EN_WORD_RE.findall(p)) >= 2)


def _count_zh_sentences(zh_text: str) -> int:
    text = strip_placeholders(zh_text)
    parts = re.split(r"[。！？!?；;]+", text)
    return sum(bool(_CJK_CHAR_RE.search(p)) for p in parts)


# ---------------------------------------------------------------------------
# Main Block Validator
# ---------------------------------------------------------------------------


def validate_block_translation(
    block: PaperBlock,
    zh_text: str | None,
    *,
    keep_terms: Iterable[str] = (),
    min_en_words_for_compression: int = QA_COMPRESSION_MIN_EN_WORDS,
    min_zh_ratio: float = DEFAULT_COMPRESSION_MIN_ZH_RATIO,
) -> BlockQAResult:
    """Validate a translated/polished block against hard integrity checks and tiered anti-compression."""
    flags: list[str] = []
    hard_errors: list[str] = []
    compression_errors: list[str] = []

    if zh_text is None or not zh_text.strip():
        return BlockQAResult(
            passed=False,
            flags=["empty_output"],
            hard_errors=["Translation output is empty or missing for this block."],
        )

    zh = zh_text.strip()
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

    # 3. Hard Check: Untranslated English leak check (after stripping <ph> and keep_terms)
    en_text, zh_text, roster_tokens = _split_roster_prose(block.en_text, plain_zh)
    en_prose = _extract_prose_english_words(en_text, keep_terms)
    zh_prose_en = _extract_prose_english_words(zh_text, keep_terms)
    zh_chars = _count_cjk_chars(zh_text)
    en_word_count = len(en_prose)
    zh_en_leak_count = len(zh_prose_en)

    en_norm_plain = re.sub(r"\s+", " ", en_text).strip().lower()
    zh_norm_plain = re.sub(r"\s+", " ", zh_text).strip().lower()

    if roster_tokens:
        # CJK text must not merge with adjacent Latin names during tokenization.
        translated_tokens = {
            w.casefold() for w in _NAME_WORD_RE.findall(_CJK_CHAR_RE.sub(" ", plain_zh))
        }
        retained = len(roster_tokens & translated_tokens)
        if retained / len(roster_tokens) < 0.85:
            flags.append("missing_roster_names")
            hard_errors.append(
                f"Retained only {retained}/{len(roster_tokens)} distinct roster name tokens. "
                "Preserve the contributor list; do not summarize it."
            )

    unchanged_prose = (
        en_word_count >= 4 and zh_norm_plain == en_norm_plain
    ) or (
        roster_tokens and en_prose and zh_chars == 0
        and [w.lower() for w in en_prose] == [w.lower() for w in zh_prose_en]
    )
    if unchanged_prose:
        flags.append("untranslated_english")
        hard_errors.append("Translation returned the original English text unchanged.")
    elif en_word_count >= 6 and zh_chars == 0:
        flags.append("untranslated_english")
        hard_errors.append(
            f"Translation contains zero Chinese characters for a {en_word_count}-word English block."
        )
    elif en_word_count >= 10:
        has_long_en_run = bool(_COMMON_PROSE_RUN_RE.search(_strip_keep_terms(zh_text, keep_terms)))
        heavy_leak = (
            zh_en_leak_count >= max(12, int(en_word_count * 0.45))
            and zh_chars < zh_en_leak_count * 1.2
        )
        if heavy_leak or (has_long_en_run and zh_en_leak_count >= 14):
            flags.append("untranslated_english")
            hard_errors.append(
                f"Detected substantial untranslated English prose ({zh_en_leak_count} non-keep English words remaining)."
            )

    # 4. Short clauses can be joined in Chinese if the translation retains its length.
    zh_ratio = zh_chars / en_word_count if en_word_count else None
    en_sentences = _count_en_sentences(en_text)
    zh_sentences = _count_zh_sentences(zh_text)
    collapse_ratio = 1.0 if en_word_count < QA_COMPRESSION_MIN_EN_WORDS else 1.15
    check_length = en_word_count >= min_en_words_for_compression
    ratio_too_low = zh_ratio is not None and check_length and zh_ratio < min_zh_ratio
    sentence_collapse = zh_ratio is not None and (
        (en_sentences >= 4 and zh_sentences <= 1 and zh_ratio < collapse_ratio)
        or (check_length and en_sentences >= 6 and zh_sentences <= en_sentences // 3 and zh_ratio < 1.0)
    )

    if ratio_too_low or sentence_collapse:
        flags.append("possible_compression")
        compression_errors.append(
            f"Suspected compression/omission: source has {en_word_count} prose words "
            f"({en_sentences} sentences), translation has {zh_chars} Chinese chars "
            f"({zh_sentences} Chinese sentences). "
            "Translate EVERY sentence, qualifier, condition, and parenthetical faithfully without summarizing."
        )

    passed = len(hard_errors) == 0 and len(compression_errors) == 0
    return BlockQAResult(
        passed=passed,
        rendered_html=rendered_html if not hard_errors else None,
        flags=flags,
        hard_errors=hard_errors,
        compression_errors=compression_errors,
        en_prose_words=en_word_count,
        zh_chars=zh_chars,
        zh_ratio=zh_ratio,
        sentence_collapse=sentence_collapse,
    )
