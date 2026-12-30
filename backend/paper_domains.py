"""Canonical paper domains shared by prescan and tag backfills."""

from __future__ import annotations

import re
from collections.abc import Iterable
from itertools import chain

PAPER_DOMAIN_LABELS = {
    "foundation": "基座与架构",
    "reasoning_rl": "推理与强化学习",
    "agent": "智能体",
    "multimodal": "多模态",
    "infra": "系统与基础设施",
    "eval": "评测与基准",
    "recsys": "搜广推",
    "frontier": "跨学科与前沿",
}


def _domain_key(tag: str) -> str:
    return re.sub(r"[\s_-]+", "", tag.casefold())


_DOMAIN_ALIASES = {
    **{_domain_key(key): key for key in PAPER_DOMAIN_LABELS},
    **{label: key for key, label in PAPER_DOMAIN_LABELS.items()},
    "基础设施": "infra",
}
_GENERIC_DOMAIN_TAGS = {"llm", "大模型", "general"}


def normalize_paper_domain_tag(tag: str) -> str | None:
    """Return a canonical domain key when the tag names one of the eight domains."""
    return _DOMAIN_ALIASES.get(_domain_key(tag))


def normalize_paper_tags(tags: Iterable[str]) -> list[str]:
    """Keep up to two distinct domains in priority order and preserve open tags."""
    normalized: dict[str, str] = {}
    domain_count = 0
    for tag in tags:
        cleaned = tag.strip()
        if not cleaned or cleaned.casefold() in _GENERIC_DOMAIN_TAGS:
            continue
        domain = normalize_paper_domain_tag(cleaned)
        if domain:
            if domain_count == 2 or domain in normalized:
                continue
            domain_count += 1
        normalized.setdefault(domain or cleaned.casefold(), domain or cleaned)
    return list(normalized.values())


def replace_paper_domain_tags(existing_tags: Iterable[str], suggested_tags: Iterable[str]) -> list[str]:
    """Apply new domains and preserve existing open tags, or retain domains if none were suggested."""
    suggestions = normalize_paper_tags(suggested_tags)
    if any(tag in PAPER_DOMAIN_LABELS for tag in suggestions):
        existing_tags = (tag for tag in existing_tags if normalize_paper_domain_tag(tag) is None)
    return normalize_paper_tags(chain(suggestions, existing_tags))
