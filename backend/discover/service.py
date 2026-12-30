"""Discover Plaza orchestration service: per-slice SWR caching, cross-source dedup, scoring, and library matching."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
import time
from bisect import bisect_right
from collections import OrderedDict, defaultdict
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import accumulate
from typing import Any, Literal
from urllib.parse import urlencode

import httpx

from ..db import Database, utc_now_iso
from ..schemas import (
    DiscoverChannel,
    DiscoverCommunitySubsource,
    DiscoverEnrichInputItem,
    DiscoverEnrichResponse,
    DiscoverFeedResponse,
    DiscoverLocalState,
    DiscoverPaperItem,
    DiscoverSort,
    DiscoverSourceBadge,
    DiscoverSourceId,
    DiscoverSourceWarning,
    DiscoverTier,
    DiscoverVenue,
    DiscoverVenueTier,
    DiscoverWindow,
)
from ..security import safe_fetch
from ..sources.fetcher import rate_limited_safe_fetch
from ..sources.resolver import normalize_title, parse_openreview_id
from .enricher import (
    DiscoverEnricher,
    compute_profile_hash,
    discard_stale_card_enrichment,
)
from .sources import (
    AVAILABLE_VENUES,
    DISCOVER_MAX_BYTES,
    LAB_MEDIA_LABELS,
    VENUE_DEFAULT_YEAR,
    VENUE_TIER_ORDER,
    _filter_media_items,
    _parse_arxiv_search_xml,
    fetch_alphaxiv_papers,
    fetch_github_papers,
    fetch_hf_papers,
    fetch_hn_papers,
    fetch_media_items,
    fetch_venue_papers,
    media_base_strength,
    official_virtual_url,
    parse_timestamp,
    parse_virtual_abstract,
    search_discover_papers,
)

logger = logging.getLogger(__name__)

FEED_TTL_SEC = 30 * 60.0
VENUE_TTL_SEC = 24 * 3600.0
SEARCH_TTL_SEC = 30 * 60.0
REFRESH_COOLDOWN_SEC = 30.0
EMPTY_SLICE_COOLDOWN_SEC = 180.0
SWR_ERROR_BACKOFF_SEC = 60.0
PARSED_SLICE_CACHE_SIZE = 8
VENUE_PAGE_SIZE = 40
METADATA_CACHE_SIZE = 2000
METADATA_MISS_TTL_SEC = 900.0

_ROLLING_TTLS = {
    "hn": {"1d": 15 * 60, "7d": FEED_TTL_SEC, "30d": 2 * 3600},
    "hf": {"1d": FEED_TTL_SEC, "7d": 3600, "30d": 4 * 3600},
    "alphaxiv": {"1d": FEED_TTL_SEC, "7d": 3600, "30d": 4 * 3600},
    "github": {"1d": 3600, "7d": 2 * 3600, "30d": 6 * 3600},
}


def _slice_ttl_sec(source: str, window: DiscoverWindow, *, venue_year: int | None = None) -> float:
    if source == "venue":
        return 14 * 86400 if venue_year is not None and venue_year < datetime.now(UTC).year else VENUE_TTL_SEC
    if source == "media":
        return 3 * 3600
    if source == "search":
        return SEARCH_TTL_SEC
    return _ROLLING_TTLS[source][window]


def _refresh_cooldown_sec(source: DiscoverSourceId) -> float:
    return 120.0 if source in ("venue", "github") else REFRESH_COOLDOWN_SEC


_CANONICAL_PRIORITY = {
    "arxiv:": 0,
    "openreview:": 1,
    "doi:": 2,
    "title:": 3,
    "article:": 4,
}

_COMMUNITY_SOURCES: tuple[DiscoverSourceId, ...] = ("hn", "github", "media")
_ENGAGEMENT_FLOORS = {
    "1d": {"hf": 25, "alphaxiv": 60, "hn": 40, "github": 30},
    "7d": {"hf": 50, "alphaxiv": 300, "hn": 80, "github": 100},
    "30d": {"hf": 80, "alphaxiv": 600, "hn": 120, "github": 200},
}
_SOURCE_WEIGHTS = {
    "hf": 1.00, "alphaxiv": 0.98, "hn": 0.92, "github": 0.90, "venue": 0.95,
    "media": 0.84, "arxiv": 0.85, "openalex": 0.85,
}
_FRESHNESS_WINDOWS = {"1d": (1, 2), "7d": (7, 28), "30d": (30, 75)}
_SYNTHETIC_DATE = re.compile(r"\d{4}-01-01")
_AUTHORITATIVE_TITLE_SOURCES = frozenset({"hf", "alphaxiv", "venue", "arxiv", "openalex"})


@dataclass(slots=True)
class _SliceResult:
    source: DiscoverSourceId
    items: list[DiscoverPaperItem]
    fetched_at: str | None
    stale: bool
    refreshing: bool
    warnings: list[DiscoverSourceWarning]
    cached: bool = True
    cache_snapshot: tuple[str, str] | None = None  # (key, original serialized payload)


@dataclass(slots=True)
class _VenueProgram:
    hot: list[DiscoverPaperItem]
    newest: list[DiscoverPaperItem]
    tier_counts: dict[DiscoverVenueTier, int]
    search_words: str
    search_ends: list[int]
    search_keys: list[list[str]]

    def matching_keys(self, tokens: list[str]) -> set[str]:
        matching: set[str] | None = None
        for token in sorted(set(tokens), key=lambda word: (word.isalpha(), -len(word))):
            keys: set[str] = set()
            start = 0
            while (offset := self.search_words.find(token, start)) != -1:
                index = bisect_right(self.search_ends, offset)
                start = self.search_ends[index]
                if offset + len(token) < start:
                    keys.update(self.search_keys[index])
            matching = keys if matching is None else matching & keys
            if not matching:
                break
        return matching or set()


@dataclass(slots=True)
class _ParsedSlice:
    payload: str
    items: list[DiscoverPaperItem]
    needs_arxiv: bool
    revision: int | None = None
    program: _VenueProgram | None = None


def _item_timestamp(item: DiscoverPaperItem) -> float:
    dt = parse_timestamp(item.published_at)
    return dt.timestamp() if dt else 0.0


def _needs_arxiv_metadata(item: DiscoverPaperItem) -> bool:
    return item.item_kind == "paper" and bool(item.arxiv_id) and (not item.abstract.strip() or not item.authors)


def _canonical_rank(key: str) -> int:
    for prefix, rank in _CANONICAL_PRIORITY.items():
        if key.startswith(prefix):
            return rank
    return 9


def _serialize_items(items: list[DiscoverPaperItem]) -> str:
    return json.dumps(
        [item.model_dump(mode="json", exclude_none=True, exclude_defaults=True) for item in items],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _deserialize_items(payload_json: str) -> list[DiscoverPaperItem]:
    try:
        raw = json.loads(payload_json)
    except Exception:
        return []
    if not isinstance(raw, list):
        return []
    out: list[DiscoverPaperItem] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        # Strip retired badges before validating older cached items.
        badges = entry.get("sources")
        if isinstance(badges, list) and badges:
            remaining = [badge for badge in badges if not (isinstance(badge, dict) and badge.get("source") == "forum")]
            if not remaining:
                continue
            entry["sources"] = remaining
        try:
            out.append(DiscoverPaperItem.model_validate(entry))
        except Exception:
            continue
    return out


def _feed_search_text(item: DiscoverPaperItem) -> str:
    return " ".join((
        item.title, *item.authors, item.primary_org or "", item.venue_label or "",
        item.arxiv_id or "", *item.topics, item.title_zh or "", item.tldr_zh or "", item.abstract,
    )).casefold()


def _raw_score(badge: DiscoverSourceBadge) -> float:
    score = float(badge.score or 0)
    return score if math.isfinite(score) and score > 0 else 0.0


def _direct_strength(badge: DiscoverSourceBadge, item: DiscoverPaperItem, now: datetime) -> float:
    score = _raw_score(badge)
    if badge.source == "media":
        baseline = media_base_strength(badge.label, is_paper=item.item_kind == "paper")
        return min(score, baseline) if score else baseline
    if badge.source == "venue":
        tier_base = {"oral": 88.0, "spotlight": 74.0, "poster": 58.0}.get(item.venue_tier or "", 54.0)
        bonus_cap = 12.0 if item.venue_tier else 3.0
        return tier_base + bonus_cap * (1.0 - math.exp(-math.log1p(score) / 3.0))
    if badge.source == "openalex":
        return min(82.0, 8.0 * math.log1p(score) + 20.0)
    age_years = max(0, now.year - item.year) if item.year is not None else 5
    recency_bonus = 14.0 if age_years <= 2 else 9.0 if age_years <= 5 else 4.0 if age_years <= 10 else 0.0
    return 64.0 + recency_bonus


def _score_items(items: list[DiscoverPaperItem], window: DiscoverWindow | None) -> None:
    now = datetime.now(UTC)
    floors = _ENGAGEMENT_FLOORS[window or "30d"]
    strengths: list[dict[str, float]] = [{} for _ in items]
    engagement: dict[str, list[tuple[int, DiscoverSourceBadge]]] = defaultdict(list)

    def _record(index: int, badge: DiscoverSourceBadge, score: float) -> None:
        bucket = strengths[index]
        weight = (
            0.64 if badge.source == "media" and items[index].item_kind == "article"
            else _SOURCE_WEIGHTS[badge.source]
        )
        bucket[badge.source] = max(bucket.get(badge.source, 0.0), weight * score)

    for index, item in enumerate(items):
        for badge in item.sources:
            if badge.source in floors:
                engagement[badge.source].append((index, badge))
            else:
                _record(index, badge, _direct_strength(badge, item, now))

    for group, entries in engagement.items():
        entries.sort(key=lambda entry: (
            -_raw_score(entry[1]), -_item_timestamp(items[entry[0]]), items[entry[0]].title.lower(),
        ))
        floor = floors[group]
        log_floor = math.log1p(floor)
        log_ref = math.log1p(max(floor, _raw_score(entries[0][1])))
        for rank, (index, badge) in enumerate(entries):
            log_score = math.log1p(_raw_score(badge))
            adequacy = min(1.0, log_score / log_floor)
            rank_score = 100.0 * adequacy * 18.0 / (18.0 + rank)
            intensity = 100.0 * log_score / log_ref
            _record(index, badge, 0.45 * rank_score + 0.55 * intensity)

    for item, bucket in zip(items, strengths, strict=True):
        first, second, third, *rest = sorted(bucket.values(), reverse=True) + [0.0, 0.0, 0.0]
        score = first + 0.44 * second + 0.24 * third + 0.10 * sum(rest)
        if bucket and "github" not in bucket and item.github_stars and item.github_stars > 0:
            score += min(3.5, 0.45 * math.log1p(min(item.github_stars, 50_000)))
        if window and "venue" not in bucket:
            dt = parse_timestamp(item.published_at)
            if dt:
                grace, scale = _FRESHNESS_WINDOWS[window]
                age_days = max(0.0, (now - dt).total_seconds() / 86400.0)
                score *= 0.78 + 0.22 * math.exp(-max(0.0, age_days - grace) / scale)
            else:
                score *= 0.88
        item.hot_score = round(score, 2)


def compute_hot_score(item: DiscoverPaperItem) -> float:
    """Score an isolated item; feeds use the full slice as the ranking reference."""
    item = item.model_copy(update={"sources": _merge_badges([], item.sources)})
    _score_items([item], None)
    return item.hot_score


def _merge_badges(
    existing: list[DiscoverSourceBadge], incoming: list[DiscoverSourceBadge]
) -> list[DiscoverSourceBadge]:
    by_source: dict[str, DiscoverSourceBadge] = {}

    def _priority(badge: DiscoverSourceBadge) -> tuple[bool, float, bool]:
        return badge.source == "media" and badge.label in LAB_MEDIA_LABELS, _raw_score(badge), bool(badge.url)

    for badge in (*existing, *incoming):
        prev = by_source.get(badge.source)
        if prev is None or _priority(badge) > _priority(prev):
            by_source[badge.source] = badge.model_copy()
    return list(by_source.values())


def _title_priority(item: DiscoverPaperItem) -> int:
    if any(badge.source in _AUTHORITATIVE_TITLE_SOURCES for badge in item.sources):
        return 2
    if any(badge.source == "media" and badge.label == "Takara Daily" for badge in item.sources):
        return 1
    return 0


def _merge_two_items(base: DiscoverPaperItem, inc: DiscoverPaperItem) -> DiscoverPaperItem:
    if base.item_kind == "article" and inc.item_kind == "paper":
        base, inc = inc, base
    same_kind = base.item_kind == inc.item_kind
    merged = base.model_copy(deep=True)
    prefer_incoming_metadata = same_kind and _title_priority(inc) > _title_priority(base)
    if prefer_incoming_metadata:
        merged.title = inc.title
    if _canonical_rank(inc.canonical_key) < _canonical_rank(merged.canonical_key):
        merged.canonical_key = inc.canonical_key
    if not merged.arxiv_id and inc.arxiv_id:
        merged.arxiv_id = inc.arxiv_id
    if same_kind and len(inc.abstract) > len(merged.abstract):
        merged.abstract = inc.abstract
    if len(inc.authors) > len(merged.authors):
        merged.authors = list(inc.authors[:12])
    if not merged.primary_org and inc.primary_org:
        merged.primary_org = inc.primary_org
    if not merged.org_icon_url and inc.org_icon_url:
        merged.org_icon_url = inc.org_icon_url
    base_date = parse_timestamp(merged.published_at)
    incoming_date = parse_timestamp(inc.published_at)
    if incoming_date is not None and (
        base_date is None
        or (
            not _SYNTHETIC_DATE.fullmatch(inc.published_at or "")
            and (_SYNTHETIC_DATE.fullmatch(merged.published_at or "") or incoming_date > base_date)
        )
    ):
        merged.published_at = inc.published_at
    if inc.year is not None and (merged.year is None or prefer_incoming_metadata):
        merged.year = inc.year
    if not merged.venue_label and inc.venue_label:
        merged.venue_label = inc.venue_label
    if not merged.venue_tier and inc.venue_tier:
        merged.venue_tier = inc.venue_tier
    if inc.github_stars is not None and (
        merged.github_stars is None or inc.github_stars > merged.github_stars
    ):
        merged.github_stars = inc.github_stars
        merged.github_url = inc.github_url or merged.github_url
    elif not merged.github_url and inc.github_url:
        merged.github_url = inc.github_url
    if not merged.code_url and inc.code_url:
        merged.code_url = inc.code_url
    if same_kind and not merged.pdf_url and inc.pdf_url:
        merged.pdf_url = inc.pdf_url
    if same_kind and not merged.paper_url and inc.paper_url:
        merged.paper_url = inc.paper_url

    # Merge topics deduplicated case-insensitively (cap 6)
    seen_topics = {t.casefold() for t in merged.topics}
    for topic in inc.topics:
        if topic.casefold() not in seen_topics and len(merged.topics) < 6:
            seen_topics.add(topic.casefold())
            merged.topics.append(topic)

    merged.sources = _merge_badges(merged.sources, inc.sources)
    return merged


def _merge_items(raw_items: list[DiscoverPaperItem]) -> list[DiscoverPaperItem]:
    merged_list: list[DiscoverPaperItem] = []
    by_identity: dict[str, int] = {}
    replaced: dict[int, int] = {}

    def _root(index: int) -> int:
        while index in replaced:
            index = replaced[index]
        return index

    for raw in raw_items:
        item = raw.model_copy(deep=True)
        keys = {item.canonical_key.lower()}
        if item.arxiv_id:
            keys.add(f"arxiv:{item.arxiv_id.lower()}")
        matches = sorted({_root(by_identity[key]) for key in keys if key in by_identity})
        if not matches:
            idx = len(merged_list)
            item.sources = _merge_badges([], item.sources)
            merged_list.append(item)
        else:
            idx = matches[0]
            for other in matches[1:]:
                merged_list[idx] = _merge_two_items(merged_list[idx], merged_list[other])
                replaced[other] = idx
            merged_list[idx] = _merge_two_items(merged_list[idx], item)
        by_identity.update(dict.fromkeys(keys, idx))

    by_title: dict[str, list[int]] = defaultdict(list)
    for index, item in enumerate(merged_list):
        if index not in replaced and len(title := normalize_title(item.title)) >= 12:
            by_title[title].append(index)

    for group in by_title.values():
        if len(group) < 2 or all(merged_list[index].item_kind == "article" for index in group):
            continue
        # A newsletter or discussion can give several distinct papers the same title.
        arxiv_ids = {arxiv_id.lower() for index in group if (arxiv_id := merged_list[index].arxiv_id)}
        if len(arxiv_ids) > 1:
            continue
        head, *others = group
        for index in others:
            merged_list[head] = _merge_two_items(merged_list[head], merged_list[index])
            replaced[index] = head
    return [item for index, item in enumerate(merged_list) if index not in replaced]


def merge_and_score_items(
    raw_items: list[DiscoverPaperItem], *, window: DiscoverWindow | None = None,
) -> list[DiscoverPaperItem]:
    """Deduplicate before ranking, without modifying input badges or cached items."""
    items = _merge_items(raw_items)
    _score_items(items, window)
    return items


def map_pipeline_to_local_state(
    pipeline_state: str,
    *,
    active_job_status: str | None = None,
    active_job_type: str | None = None,
    active_job_progress: float | None = None,
) -> tuple[DiscoverLocalState, float | None]:
    """Map PaperFlow's paper pipeline_state + active job into DiscoverLocalState and 0..100 progress."""
    if pipeline_state in {"completed", "partial"}:
        if active_job_type == "retranslate_html" and active_job_status == "running":
            pct = (
                round(max(0.0, min(1.0, active_job_progress)) * 100.0, 1)
                if active_job_progress is not None
                else 0.0
            )
            return "processing", pct
        return "ready", None

    if pipeline_state == "queued":
        pct = (
            round(max(0.0, min(1.0, active_job_progress)) * 100.0, 1)
            if active_job_progress is not None
            else 0.0
        )
        return "queued", pct

    if pipeline_state in {"resolving", "prescanning", "translating", "polishing"}:
        pct = (
            round(max(0.0, min(1.0, active_job_progress)) * 100.0, 1)
            if active_job_progress is not None
            else 0.0
        )
        return "processing", pct

    if active_job_status == "queued":
        pct = (
            round(max(0.0, min(1.0, active_job_progress)) * 100.0, 1)
            if active_job_progress is not None
            else 0.0
        )
        return "queued", pct

    if active_job_status == "running":
        pct = (
            round(max(0.0, min(1.0, active_job_progress)) * 100.0, 1)
            if active_job_progress is not None
            else 0.0
        )
        return "processing", pct

    return "failed", None


class DiscoverService:
    """Stateful Discover Plaza coordinator registered on `app.state.discover_service`."""

    def __init__(
        self,
        *,
        db: Database,
        llm_client: Any,
        scheduler: Any = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.db = db
        self.llm_client = llm_client
        self.scheduler = scheduler
        self._clock = clock or time.monotonic
        self.enricher = DiscoverEnricher(db=db, llm_client=llm_client, clock=self._clock)

        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._bg_refresh_by_key: dict[str, asyncio.Task[Any]] = {}
        self._inflight_fetches: dict[str, asyncio.Task[tuple[list[DiscoverPaperItem], str | None]]] = {}
        self._inflight_searches: dict[str, asyncio.Task[tuple[list[DiscoverPaperItem], list[DiscoverSourceWarning], str | None]]] = {}
        self._parsed_slice_cache: OrderedDict[tuple[str, str], _ParsedSlice] = OrderedDict()
        self._last_refresh_at: OrderedDict[str, float] = OrderedDict()
        self._empty_until: OrderedDict[str, float] = OrderedDict()
        self._swr_error_until: OrderedDict[str, float] = OrderedDict()
        self._arxiv_metadata: OrderedDict[str, DiscoverPaperItem] = OrderedDict()
        self._arxiv_missing_until: OrderedDict[str, float] = OrderedDict()
        self._arxiv_hydration_lock = asyncio.Lock()
        self._arxiv_retry_after = float("-inf")
        self._virtual_abstracts: OrderedDict[str, str] = OrderedDict()
        self._virtual_abstract_missing_until: OrderedDict[str, float] = OrderedDict()
        self._virtual_abstract_semaphore = asyncio.Semaphore(10)
        self._virtual_abstract_write_lock = asyncio.Lock()
        self._closed = False

    async def aclose(self) -> None:
        """Cancel and drain all background SWR refresh tasks cleanly before DB shutdown."""
        self._closed = True
        tasks = list(self._bg_tasks)
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._bg_tasks.clear()
        self._bg_refresh_by_key.clear()
        self._inflight_fetches.clear()
        self._inflight_searches.clear()
        self._parsed_slice_cache.clear()
        self._last_refresh_at.clear()
        self._swr_error_until.clear()

    def _track_bg_task(self, cache_key: str, coro: Coroutine[Any, Any, Any]) -> None:
        existing = self._bg_refresh_by_key.get(cache_key)
        if self._closed or (existing is not None and not existing.done()):
            coro.close()
            return
        task = asyncio.create_task(coro, name=f"discover-swr-{cache_key}")
        self._bg_tasks.add(task)
        self._bg_refresh_by_key[cache_key] = task

        def _cleanup(done_task: asyncio.Task[Any]) -> None:
            self._bg_tasks.discard(done_task)
            if self._bg_refresh_by_key.get(cache_key) is done_task:
                self._bg_refresh_by_key.pop(cache_key, None)

        task.add_done_callback(_cleanup)

    def _note_empty_fetch(self, cache_key: str) -> None:
        self._remember_timestamp(self._empty_until, cache_key, self._clock() + EMPTY_SLICE_COOLDOWN_SEC)

    @staticmethod
    def _remember_timestamp(cache: OrderedDict[str, float], key: str, value: float) -> None:
        cache[key] = value
        cache.move_to_end(key)
        if len(cache) > 256:
            cache.popitem(last=False)

    def _note_swr_error(self, cache_key: str) -> None:
        self._remember_timestamp(self._swr_error_until, cache_key, self._clock() + SWR_ERROR_BACKOFF_SEC)

    def _parsed_slice(
        self, cache_key: str, fetched_at: str, payload: str, *, items: list[DiscoverPaperItem] | None = None
    ) -> _ParsedSlice:
        key = (cache_key, fetched_at)
        parsed = self._parsed_slice_cache.get(key)
        if parsed is None or parsed.payload != payload:
            items = items if items is not None else _deserialize_items(payload)
            parsed = _ParsedSlice(payload, items, any(_needs_arxiv_metadata(item) for item in items))
            self._parsed_slice_cache[key] = parsed
        self._parsed_slice_cache.move_to_end(key)
        if len(self._parsed_slice_cache) > PARSED_SLICE_CACHE_SIZE:
            self._parsed_slice_cache.popitem(last=False)
        return parsed

    async def _read_venue_slice(self, cache_key: str) -> tuple[str, str] | None:
        revision = await self.db.discover_feed_cache_revision()
        for (key, fetched_at), parsed in reversed(self._parsed_slice_cache.items()):
            if key == cache_key and parsed.revision == revision:
                return parsed.payload, fetched_at
        cached = await self.db.get_discover_feed_cache(cache_key)
        if cached is not None:
            payload, fetched_at = cached
            self._parsed_slice(cache_key, fetched_at, payload).revision = revision
        return cached

    async def _coalesced_live_fetch(
        self,
        cache_key: str,
        fetch_fn: Callable[[], Awaitable[list[DiscoverPaperItem]]],
    ) -> tuple[list[DiscoverPaperItem], str | None]:
        async def _runner() -> tuple[list[DiscoverPaperItem], str | None]:
            items = await fetch_fn()
            self._swr_error_until.pop(cache_key, None)
            if not items:
                # Keep both the stored payload and its timestamp intact.
                self._note_empty_fetch(cache_key)
                return [], None
            items = [item.model_copy() if _needs_arxiv_metadata(item) else item for item in items]
            await self._hydrate_arxiv(items, allow_fetch=True)
            now_iso = utc_now_iso()
            if not self._closed:
                payload = _serialize_items(items)
                await self.db.set_discover_feed_cache(
                    cache_key,
                    payload,
                    fetched_at=now_iso,
                )
                items = self._parsed_slice(cache_key, now_iso, payload, items=items).items
            self._empty_until.pop(cache_key, None)
            self._remember_timestamp(self._last_refresh_at, cache_key, self._clock())
            return items, now_iso

        return await self._coalesce(cache_key, _runner, self._inflight_fetches)

    async def _coalesce[T](
        self, cache_key: str, run: Callable[[], Coroutine[Any, Any, T]], inflight: dict[str, asyncio.Task[T]],
    ) -> T:
        existing = inflight.get(cache_key)
        if existing is not None and not existing.done():
            return await asyncio.shield(existing)
        task = asyncio.create_task(run(), name=f"discover-fetch-{cache_key}")
        self._bg_tasks.add(task)
        inflight[cache_key] = task

        def _cleanup(done_task: asyncio.Task[T]) -> None:
            self._bg_tasks.discard(done_task)
            if inflight.get(cache_key) is done_task:
                inflight.pop(cache_key, None)
            # Mark any unhandled exception retrieved so GC never logs "Future exception was never retrieved"
            if not done_task.cancelled():
                _ = done_task.exception()

        task.add_done_callback(_cleanup)
        return await asyncio.shield(task)

    async def _get_slice(
        self,
        *,
        source: DiscoverSourceId,
        cache_key: str,
        ttl_sec: float,
        refresh: bool,
        fetch_fn: Callable[[], Awaitable[list[DiscoverPaperItem]]],
    ) -> _SliceResult:
        cached = (
            await self._read_venue_slice(cache_key) if source == "venue"
            else await self.db.get_discover_feed_cache(cache_key)
        )
        cache_snapshot = (cache_key, cached[0]) if cached is not None else None
        now_dt = datetime.now(UTC)

        cached_items: list[DiscoverPaperItem] = []
        cached_fetched_at: str | None = None
        age_sec: float | None = None
        if cached is not None:
            payload_json, cached_fetched_at = cached
            cached_items = self._parsed_slice(cache_key, cached_fetched_at, payload_json).items
            parsed_ts = parse_timestamp(cached_fetched_at)
            if parsed_ts is not None:
                age_sec = max(0.0, (now_dt - parsed_ts).total_seconds())

        now_mono = self._clock()
        empty_until = self._empty_until.get(cache_key)
        empty_cooldown = empty_until is not None and now_mono < empty_until
        stale = bool(cached_items) and (empty_until is not None or age_sec is None or age_sec > ttl_sec)
        cooldown_sec = _refresh_cooldown_sec(source)
        last_mono = self._last_refresh_at.get(cache_key)
        if last_mono is not None:
            in_cooldown = now_mono - last_mono < cooldown_sec
        else:
            in_cooldown = age_sec is not None and age_sec < cooldown_sec

        if cached_items and not refresh and not empty_cooldown:
            refreshing = stale and now_mono >= self._swr_error_until.get(cache_key, float("-inf"))
            if refreshing:
                async def _bg_worker() -> None:
                    try:
                        await self._coalesced_live_fetch(cache_key, fetch_fn)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        self._note_swr_error(cache_key)
                        logger.warning("Discover SWR background refresh failed for %s: %s", cache_key, exc)

                self._track_bg_task(cache_key, _bg_worker())
            return _SliceResult(
                source, cached_items, cached_fetched_at, stale, refreshing, warnings=[], cache_snapshot=cache_snapshot,
            )

        # Only cold misses and manual refreshes need a synchronous fetch.
        if not empty_cooldown and not (cached_items and in_cooldown):
            try:
                items, fetched_at = await self._coalesced_live_fetch(cache_key, fetch_fn)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Discover live fetch failed for %s: %s", cache_key, exc)
                action = "刷新" if refresh else "获取"
                return _SliceResult(
                    source=source,
                    items=cached_items,
                    fetched_at=cached_fetched_at if cached_items else None,
                    stale=bool(cached_items),
                    refreshing=False,
                    warnings=[DiscoverSourceWarning(source=source, message=f"{source} {action}失败：{exc}")],
                    cache_snapshot=cache_snapshot,
                )
            if items:
                parsed = self._parsed_slice_cache.get((cache_key, fetched_at)) if fetched_at else None
                snapshot = (cache_key, parsed.payload) if parsed is not None and parsed.items is items else None
                return _SliceResult(
                    source, items, fetched_at, stale=False, refreshing=False, warnings=[], cached=False,
                    cache_snapshot=snapshot,
                )
            empty_cooldown = True
            stale = bool(cached_items)

        warnings = []
        if refresh and empty_cooldown and cached_items:
            warnings.append(DiscoverSourceWarning(source=source, message=f"{source} 暂无新结果，已保留上次数据"))
        return _SliceResult(
            source, cached_items, cached_fetched_at if cached_items else None,
            stale=stale, refreshing=False, warnings=warnings, cache_snapshot=cache_snapshot,
        )

    async def _hydrate_arxiv(self, items: list[DiscoverPaperItem], *, allow_fetch: bool) -> bool:
        candidates = [item for item in items if _needs_arxiv_metadata(item)]
        if not candidates:
            return False
        ids = list(dict.fromkeys(item.arxiv_id for item in candidates if item.arxiv_id))

        def _pending(keys: list[str]) -> list[str]:
            now = self._clock()
            return [
                key for key in keys if key not in self._arxiv_metadata
                and now >= self._arxiv_missing_until.get(key, float("-inf"))
            ]

        if allow_fetch and self._clock() >= self._arxiv_retry_after and (missing := _pending(ids)):
            async with self._arxiv_hydration_lock:
                try:
                    pending = _pending(missing)[:80]
                    for start in range(0, len(pending), 40):
                        if self._clock() < self._arxiv_retry_after:
                            break
                        batch = pending[start:start + 40]
                        params = urlencode({"id_list": ",".join(batch), "max_results": len(batch)})
                        async with asyncio.timeout(12.0):
                            res = await rate_limited_safe_fetch(
                                f"https://export.arxiv.org/api/query?{params}",
                                max_bytes=DISCOVER_MAX_BYTES, timeout=12.0,
                            )
                        if res.status_code != 200:
                            raise RuntimeError(f"arXiv returned HTTP {res.status_code}")
                        fetched = {
                            paper.arxiv_id: paper for paper in _parse_arxiv_search_xml(res.content, strict=True)
                            if paper.arxiv_id in batch
                        }
                        missing_until = self._clock() + METADATA_MISS_TTL_SEC
                        for key in batch:
                            if paper := fetched.get(key):
                                self._arxiv_metadata[key] = paper
                                self._arxiv_missing_until.pop(key, None)
                            else:
                                self._arxiv_missing_until[key] = missing_until
                                self._arxiv_missing_until.move_to_end(key)
                        while len(self._arxiv_metadata) > 1000:
                            self._arxiv_metadata.popitem(last=False)
                        while len(self._arxiv_missing_until) > METADATA_CACHE_SIZE:
                            self._arxiv_missing_until.popitem(last=False)
                except Exception as exc:
                    self._arxiv_retry_after = self._clock() + 30.0
                    logger.info("Discover arXiv metadata lookup unavailable: %s", exc)

        hydrated = False
        for item in candidates:
            key = item.arxiv_id
            if not key or not (paper := self._arxiv_metadata.get(key)):
                continue
            self._arxiv_metadata.move_to_end(key)
            if not any(badge.source in _AUTHORITATIVE_TITLE_SOURCES for badge in item.sources):
                item.title = paper.title
            from_media = bool(item.sources) and all(badge.source == "media" for badge in item.sources)
            if paper.abstract.strip() and (not item.abstract.strip() or from_media):
                item.abstract = paper.abstract
            item.authors = item.authors or list(paper.authors)
            if parse_timestamp(paper.published_at) and (
                not parse_timestamp(item.published_at) or _SYNTHETIC_DATE.fullmatch(item.published_at or "")
            ):
                item.published_at = paper.published_at
            item.year = paper.year or item.year
            item.topics = item.topics or list(paper.topics)
            item.pdf_url = paper.pdf_url or item.pdf_url
            item.paper_url = paper.paper_url or item.paper_url
            hydrated = True
        return hydrated

    async def _repair_cached_slices(self, slices: list[_SliceResult]) -> None:
        cached = []
        for sl in slices:
            if not sl.cached or not sl.items:
                continue
            if sl.cache_snapshot is not None and sl.fetched_at is not None:
                parsed = self._parsed_slice_cache.get((sl.cache_snapshot[0], sl.fetched_at))
                if parsed is not None and parsed.items is sl.items and not parsed.needs_arxiv:
                    continue
            cached.append((sl, [item.model_copy() if _needs_arxiv_metadata(item) else item for item in sl.items]))
        if not await self._hydrate_arxiv([item for _, items in cached for item in items], allow_fetch=True):
            return
        for sl, items in cached:
            await self._persist_slice_repair(sl, items)

    async def _persist_slice_repair(self, sl: _SliceResult, items: list[DiscoverPaperItem]) -> None:
        if items == sl.items:
            return
        sl.items = items
        if sl.cache_snapshot is None or not sl.fetched_at or self._closed:
            return
        key, original_payload = sl.cache_snapshot
        try:
            payload = _serialize_items(items)
            if await self.db.update_discover_feed_cache_payload(
                key, payload, expected_payload=original_payload, fetched_at=sl.fetched_at,
            ):
                sl.items = self._parsed_slice(key, sl.fetched_at, payload, items=items).items
                sl.cache_snapshot = (key, payload)
        except Exception as exc:
            logger.debug("Discover could not persist repaired metadata for %s: %s", key, exc)

    async def _hydrate_virtual_abstracts(
        self, page: list[DiscoverPaperItem], sl: _SliceResult,
    ) -> list[DiscoverPaperItem]:
        abstracts: dict[str, str] = {}
        pending: dict[str, None] = {}
        for item in page:
            if item.abstract.strip():
                continue
            badge_url = item.sources[0].url if item.sources else None
            url = official_virtual_url(badge_url) or official_virtual_url(item.paper_url)
            if not url:
                continue
            if abstract := self._virtual_abstracts.get(url):
                self._virtual_abstracts.move_to_end(url)
                abstracts[url] = abstract
            elif self._clock() >= self._virtual_abstract_missing_until.get(url, float("-inf")):
                pending[url] = None

        async def _get_abstract(url: str, client: httpx.AsyncClient) -> None:
            abstract = ""
            try:
                async with self._virtual_abstract_semaphore, asyncio.timeout(6.0):
                    res = await safe_fetch(url, client=client, timeout=6.0, max_bytes=512 * 1024, max_redirects=2)
                if res.status_code == 200 and official_virtual_url(res.url):
                    abstract = await asyncio.to_thread(parse_virtual_abstract, res.content)
            except Exception as exc:
                logger.debug("Discover could not fetch virtual abstract for %s: %s", url, exc)
            if abstract:
                abstracts[url] = abstract
                self._virtual_abstracts[url] = abstract
                self._virtual_abstracts.move_to_end(url)
                self._virtual_abstract_missing_until.pop(url, None)
                if len(self._virtual_abstracts) > METADATA_CACHE_SIZE:
                    self._virtual_abstracts.popitem(last=False)
            else:
                self._virtual_abstract_missing_until[url] = self._clock() + METADATA_MISS_TTL_SEC
                self._virtual_abstract_missing_until.move_to_end(url)
                if len(self._virtual_abstract_missing_until) > METADATA_CACHE_SIZE:
                    self._virtual_abstract_missing_until.popitem(last=False)

        if pending:
            async with httpx.AsyncClient(follow_redirects=False) as client:
                await asyncio.gather(*(_get_abstract(url, client) for url in pending))
        if not abstracts:
            return page

        def _apply(items: list[DiscoverPaperItem]) -> list[DiscoverPaperItem]:
            amended = []
            for item in items:
                badge_url = item.sources[0].url if item.sources else None
                abstract = abstracts.get(badge_url or "") or abstracts.get(item.paper_url or "")
                if abstract and not item.abstract.strip():
                    item = item.model_copy(update={"abstract": abstract})
                amended.append(item)
            return amended

        async with self._virtual_abstract_write_lock:
            if sl.cache_snapshot is not None and sl.fetched_at is not None:
                key, _ = sl.cache_snapshot
                # Another page may have repaired this snapshot while the HTTP requests were in flight.
                if parsed := self._parsed_slice_cache.get((key, sl.fetched_at)):
                    sl.items = parsed.items
                    sl.cache_snapshot = (key, parsed.payload)
                await self._persist_slice_repair(sl, _apply(sl.items))
        return _apply(page)

    async def _overlay_enrichments_and_library(
        self,
        items: list[DiscoverPaperItem],
        *,
        profile_hash: str,
        enrichments: dict[str, dict[str, Any]] | None = None,
    ) -> list[DiscoverPaperItem]:
        if not items:
            return []

        if enrichments is None:
            enrichments, local_rows = await asyncio.gather(
                self.db.get_discover_enrichments([item.canonical_key for item in items]),
                self.db.list_papers_for_discover_match(),
            )
        else:
            local_rows = await self.db.list_papers_for_discover_match()

        # Build full-library lookup maps
        by_ck: dict[str, dict[str, Any]] = {}
        by_arxiv: dict[str, dict[str, Any]] = {}
        by_doi: dict[str, dict[str, Any]] = {}
        by_openreview: dict[str, dict[str, Any]] = {}
        by_title: dict[str, dict[str, Any]] = {}

        for row in local_rows:
            ck = row["canonical_key"].lower()
            if ck:
                by_ck[ck] = row
            if row["arxiv_id"]:
                by_arxiv[str(row["arxiv_id"]).lower()] = row
            if row["doi"]:
                by_doi[str(row["doi"]).lower()] = row
            if ck.startswith("openreview:"):
                by_openreview[ck.removeprefix("openreview:")] = row
            if row["original_url"]:
                or_parsed = parse_openreview_id(str(row["original_url"]))
                if or_parsed:
                    by_openreview[or_parsed[0].lower()] = row
            norm_t = normalize_title(row["title"])
            if len(norm_t) >= 12:
                by_title[norm_t] = row

        hydrated: list[DiscoverPaperItem] = []
        for raw_item in items:
            item = raw_item.model_copy(deep=True)

            # 1. Overlay SQLite LLM enrichments
            enr = enrichments.get(item.canonical_key)
            if enr is not None:
                enr = discard_stale_card_enrichment(enr, item.abstract)
                item.title_zh = enr.get("title_zh")
                item.tldr_zh = enr.get("tldr_zh")
                item.abstract_zh = enr.get("abstract_zh")
                if enr.get("tags"):
                    seen_t = {t.casefold() for t in item.topics}
                    merged_topics = list(item.topics)
                    for tag in enr["tags"]:
                        if tag.casefold() not in seen_t and len(merged_topics) < 6:
                            seen_t.add(tag.casefold())
                            merged_topics.append(tag)
                    item.topics = merged_topics

                same_profile = enr.get("profile_hash") == profile_hash
                if same_profile:
                    item.relevance_score = enr.get("relevance_score")
                    item.relevance_reason = enr.get("relevance_reason")
                else:
                    item.relevance_score = None
                    item.relevance_reason = None
                item.enriched = bool(item.title_zh and item.tldr_zh and same_profile)
            else:
                item.enriched = False

            if item.item_kind == "article":
                item.local_paper_id, item.local_state, item.local_progress = None, "none", None
                hydrated.append(item)
                continue

            # 2. Match against full local papers table
            matched: dict[str, Any] | None = by_ck.get(item.canonical_key.lower())
            if matched is None and item.arxiv_id:
                matched = by_arxiv.get(item.arxiv_id.lower())
            if matched is None and item.canonical_key.startswith("doi:"):
                matched = by_doi.get(item.canonical_key.removeprefix("doi:").lower())
            if matched is None:
                or_id: str | None = None
                if item.canonical_key.startswith("openreview:"):
                    or_id = item.canonical_key.removeprefix("openreview:").lower()
                elif item.paper_url:
                    or_parsed = parse_openreview_id(item.paper_url)
                    if or_parsed:
                        or_id = or_parsed[0].lower()
                if or_id:
                    matched = by_openreview.get(or_id)
            if matched is None:
                norm_t = normalize_title(item.title)
                if len(norm_t) >= 12:
                    matched = by_title.get(norm_t)

            if matched is not None:
                local_state, local_progress = map_pipeline_to_local_state(
                    matched["pipeline_state"],
                    active_job_status=matched["active_job_status"],
                    active_job_type=matched["active_job_type"],
                    active_job_progress=matched["active_job_progress"],
                )
                item.local_paper_id = matched["id"]
                item.local_state = local_state
                item.local_progress = local_progress
            else:
                item.local_paper_id = None
                item.local_state = "none"
                item.local_progress = None

            hydrated.append(item)

        return hydrated

    @staticmethod
    def _rank_search_items(
        items: list[DiscoverPaperItem], *, query: str, limit: int
    ) -> list[DiscoverPaperItem]:
        """Rank remote search results cleanly: consensus first, then balanced blend of arXiv & OpenAlex."""
        query_tokens = [tok for tok in normalize_title(query).split() if len(tok) >= 2]

        def _title_bonus(item: DiscoverPaperItem) -> float:
            if not query_tokens:
                return 0.0
            title_norm = normalize_title(item.title)
            if not title_norm:
                return 0.0
            hits = sum(1 for tok in query_tokens if tok in title_norm)
            return round(12.0 * (hits / len(query_tokens)), 2)

        def _sort_key(item: DiscoverPaperItem) -> tuple[float, float, str]:
            return (
                -(item.hot_score + _title_bonus(item)),
                -_item_timestamp(item),
                item.title.lower(),
            )

        consensus = sorted([it for it in items if len(it.sources) >= 2], key=_sort_key)
        arxiv_only = sorted(
            [it for it in items if len(it.sources) == 1 and it.sources[0].source == "arxiv"],
            key=_sort_key,
        )
        other_only = sorted(
            [it for it in items if len(it.sources) < 2 and not (len(it.sources) == 1 and it.sources[0].source == "arxiv")],
            key=_sort_key,
        )

        blended: list[DiscoverPaperItem] = list(consensus)
        ia = 0
        io = 0
        # Interleave arXiv and OpenAlex single-source matches so neither dominates narrow limits
        while len(blended) < limit and (ia < len(arxiv_only) or io < len(other_only)):
            if ia < len(arxiv_only):
                blended.append(arxiv_only[ia])
                ia += 1
            if len(blended) < limit and io < len(other_only):
                blended.append(other_only[io])
                io += 1
        return blended[:limit]

    @staticmethod
    def _sort_items(items: list[DiscoverPaperItem], sort: DiscoverSort) -> list[DiscoverPaperItem]:
        if sort == "newest":
            return sorted(
                items,
                key=lambda x: (
                    0 if x.published_at else 1,
                    -_item_timestamp(x),
                    -x.hot_score,
                    x.title.lower(),
                ),
            )
        # Default: hot
        return sorted(
            items,
            key=lambda x: (
                -x.hot_score,
                -_item_timestamp(x),
                x.title.lower(),
            ),
        )

    def _venue_program(self, cache_key: str, sl: _SliceResult) -> _VenueProgram:
        parsed = self._parsed_slice_cache.get((cache_key, sl.fetched_at)) if sl.fetched_at else None
        if parsed is not None and parsed.items is sl.items and parsed.program is not None:
            return parsed.program

        items = _merge_items(sl.items)
        _score_items(items, None)
        counts: dict[DiscoverVenueTier, int] = {}
        by_word: dict[str, list[str]] = defaultdict(list)
        for item in items:
            if item.venue_tier is not None:
                counts[item.venue_tier] = counts.get(item.venue_tier, 0) + 1
            for word in set(_feed_search_text(item).split()):
                by_word[word].append(item.canonical_key)
        program = _VenueProgram(
            hot=self._sort_items(items, "hot"),
            newest=self._sort_items(items, "newest"),
            tier_counts={tier: counts[tier] for tier in VENUE_TIER_ORDER if tier in counts},
            # Scan the unique vocabulary for substring matches, not every copy of each word.
            search_words="".join(word + "\0" for word in by_word),
            search_ends=list(accumulate(len(word) + 1 for word in by_word)),
            search_keys=list(by_word.values()),
        )
        if parsed is not None and parsed.items is sl.items:
            parsed.program = program
        return program

    async def get_feed(
        self,
        *,
        channel: DiscoverChannel = "all",
        subsource: DiscoverCommunitySubsource = "all",
        window: DiscoverWindow | Literal["3d"] = "7d",
        venue: DiscoverVenue = "ICLR",
        year: int | None = None,
        tier: DiscoverTier = "all",
        sort: DiscoverSort = "hot",
        refresh: bool = False,
        limit: int = 40,
        offset: int = 0,
        q: str | None = None,
    ) -> DiscoverFeedResponse:
        window = "1d" if window == "3d" else window
        interests = await self.db.get_discover_interests()
        profile_hash = compute_profile_hash(interests)

        if channel == "venue":
            effective_year = year if year is not None else VENUE_DEFAULT_YEAR[venue]
            venue_cache_key = f"feed:venue:full:{venue}:{effective_year}"
            slices = [
                await self._get_slice(
                    source="venue",
                    cache_key=venue_cache_key,
                    ttl_sec=_slice_ttl_sec("venue", window, venue_year=effective_year),
                    refresh=refresh,
                    fetch_fn=lambda: fetch_venue_papers(venue, effective_year),
                )
            ]
        else:
            venue_cache_key = None
            fetchers = {
                "hf": fetch_hf_papers,
                "alphaxiv": fetch_alphaxiv_papers,
                "hn": fetch_hn_papers,
                "github": fetch_github_papers,
                "media": fetch_media_items,
            }
            sources: tuple[DiscoverSourceId, ...]
            if channel == "all":
                sources = ("hf", "alphaxiv", *_COMMUNITY_SOURCES)
            elif channel == "hn":
                sources = _COMMUNITY_SOURCES if subsource == "all" else (subsource,)
            else:
                sources = (channel,)

            async def _load(source: DiscoverSourceId) -> _SliceResult:
                fetch_fn = fetchers[source]
                slice_window = "30d" if source == "media" else window
                return await self._get_slice(
                    source=source, cache_key=f"feed:v2:{source}:{slice_window}",
                    ttl_sec=_slice_ttl_sec(source, slice_window),
                    refresh=refresh, fetch_fn=lambda: fetch_fn(slice_window),
                )

            slices = await asyncio.gather(
                *(_load(source) for source in sources),
            )

        await self._repair_cached_slices(slices)

        raw_items: list[DiscoverPaperItem] = []
        warnings: list[DiscoverSourceWarning] = []
        fetched_timestamps: list[str] = []
        nonempty_timestamps: list[str] = []
        any_stale = False
        any_refreshing = False

        for sl in slices:
            if sl.source == "media":
                sl.items = _filter_media_items(
                    sl.items, window, datetime.now(UTC),
                    allow_daily_fallback=channel == "hn" and subsource == "media",
                )
            raw_items.extend(sl.items)
            warnings.extend(sl.warnings)
            if sl.fetched_at:
                fetched_timestamps.append(sl.fetched_at)
                if sl.items:
                    nonempty_timestamps.append(sl.fetched_at)
            if sl.stale:
                any_stale = True
            if sl.refreshing:
                any_refreshing = True

        tier_counts: dict[DiscoverVenueTier, int] = {}
        available_tiers: list[DiscoverVenueTier] = []
        program: _VenueProgram | None = None
        if venue_cache_key is not None:
            program = self._venue_program(venue_cache_key, slices[0])
            tier_counts = program.tier_counts
            available_tiers = list(tier_counts)
            candidates = program.newest if sort == "newest" else program.hot
        else:
            candidates = _merge_items(raw_items)
            if channel == "all":
                papers = [item for item in candidates if item.item_kind == "paper"]
                articles = [item for item in candidates if item.item_kind == "article"]
                articles.sort(key=lambda item: (-_item_timestamp(item), item.title.lower()))
                candidates = papers + articles[:4]
            _score_items(candidates, window)

        tokens = (q or "").casefold().split()
        enrichments: dict[str, dict[str, Any]] | None = None
        if tokens:
            # English searches stay in memory. For other scripts, also check any translated cards.
            if any(not token.isascii() for token in tokens):
                enrichments = await self.db.get_discover_enrichments([item.canonical_key for item in candidates])

            if program is not None and not enrichments:
                matching = program.matching_keys(tokens)
                candidates = [item for item in candidates if item.canonical_key in matching]
            else:
                def _matches(item: DiscoverPaperItem) -> bool:
                    text = _feed_search_text(item)
                    if enrichments and (row := enrichments.get(item.canonical_key)):
                        row = discard_stale_card_enrichment(row, item.abstract)
                        text += " " + " ".join((
                            row.get("title_zh") or "", row.get("tldr_zh") or "", *(row.get("tags") or []),
                        )).casefold()
                    return all(token in text for token in tokens)

                candidates = [item for item in candidates if _matches(item)]

        all_count = len(candidates)
        if program is not None:
            if tokens:
                tier_counts = dict.fromkeys(available_tiers, 0)
                for item in candidates:
                    if item.venue_tier is not None:
                        tier_counts[item.venue_tier] += 1
            if tier != "all":
                candidates = [item for item in candidates if item.venue_tier == tier]
        if sort == "relevance":
            if enrichments is None:
                enrichments = await self.db.get_discover_enrichments([item.canonical_key for item in candidates])

            def _relevance_key(item: DiscoverPaperItem) -> tuple[bool, float, float, str]:
                score = item.relevance_score
                if row := enrichments.get(item.canonical_key):
                    row = discard_stale_card_enrichment(row, item.abstract)
                    score = row["relevance_score"] if row.get("profile_hash") == profile_hash else None
                return score is None, -(score or 0.0), -item.hot_score, item.title.lower()

            candidates = sorted(candidates, key=_relevance_key)
        elif venue_cache_key is None:
            candidates = self._sort_items(candidates, sort)
        total_count = len(candidates)
        offset = max(0, offset)
        page_size = VENUE_PAGE_SIZE if program is not None else 100
        page = candidates[offset : offset + max(1, min(limit, page_size))]
        if program is not None:
            page = await self._hydrate_virtual_abstracts(page, slices[0])
        items = await self._overlay_enrichments_and_library(
            page, profile_hash=profile_hash, enrichments=enrichments,
        )

        fetched_at = min(
            nonempty_timestamps or fetched_timestamps,
            key=lambda ts: parse_timestamp(ts) or datetime.min.replace(tzinfo=UTC),
            default=None,
        )
        return DiscoverFeedResponse(
            channel=channel,
            items=items,
            total_count=total_count,
            all_count=all_count,
            offset=offset,
            has_more=offset + len(page) < total_count,
            tier_counts=tier_counts,
            fetched_at=fetched_at,
            stale=any_stale,
            refreshing=any_refreshing,
            source_warnings=warnings,
            interests=interests,
            profile_hash=profile_hash,
            available_venues=list(AVAILABLE_VENUES),
            available_tiers=available_tiers,
            llm_available=await self.enricher.is_llm_available(),
        )

    async def search(
        self,
        *,
        query: str,
        limit: int = 25,
    ) -> DiscoverFeedResponse:
        interests = await self.db.get_discover_interests()
        profile_hash = compute_profile_hash(interests)

        cleaned_q = " ".join(query.strip().split())
        if not cleaned_q:
            return DiscoverFeedResponse(
                channel="all",
                items=[],
                fetched_at=utc_now_iso(),
                stale=False,
                refreshing=False,
                source_warnings=[],
                interests=interests,
                profile_hash=profile_hash,
                available_venues=list(AVAILABLE_VENUES),
                llm_available=await self.enricher.is_llm_available(),
            )

        norm_q = cleaned_q.lower()
        q_hash = hashlib.sha256(norm_q.encode("utf-8")).hexdigest()[:16]
        limit = max(1, min(limit, 50))
        cache_key = f"search:{q_hash}:{limit}"

        cached = await self.db.get_discover_feed_cache(cache_key)
        now_dt = datetime.now(UTC)
        cached_items: list[DiscoverPaperItem] = []
        cached_fetched_at: str | None = None
        age_sec: float | None = None
        if cached is not None:
            payload_json, cached_fetched_at = cached
            cached_items = self._parsed_slice(cache_key, cached_fetched_at, payload_json).items
            parsed_ts = parse_timestamp(cached_fetched_at)
            if parsed_ts is not None:
                age_sec = max(0.0, (now_dt - parsed_ts).total_seconds())

        stale = False
        refreshing = False
        warnings: list[DiscoverSourceWarning] = []
        raw_items: list[DiscoverPaperItem]
        fetched_at: str | None

        now_mono = self._clock()
        empty_until = self._empty_until.get(cache_key)
        empty_cooldown = empty_until is not None and now_mono < empty_until

        async def _live_search() -> tuple[list[DiscoverPaperItem], list[DiscoverSourceWarning], str | None]:
            found, source_warnings = await search_discover_papers(cleaned_q, limit=max(limit, 25))
            found = merge_and_score_items(found)
            ts = utc_now_iso() if found else None
            # Partial results can be displayed but must not replace a complete snapshot.
            if source_warnings:
                self._note_swr_error(cache_key)
            elif not self._closed:
                self._swr_error_until.pop(cache_key, None)
                if ts is None:
                    self._note_empty_fetch(cache_key)
                else:
                    payload = _serialize_items(found)
                    await self.db.set_discover_feed_cache(cache_key, payload, fetched_at=ts)
                    self._parsed_slice(cache_key, ts, payload, items=found)
                    self._empty_until.pop(cache_key, None)
            return found, source_warnings, ts

        if cached_items and empty_until is None and age_sec is not None and age_sec <= SEARCH_TTL_SEC:
            raw_items = cached_items
            fetched_at = cached_fetched_at
        elif cached_items:
            raw_items = cached_items
            fetched_at = cached_fetched_at
            stale = True
            refreshing = not empty_cooldown and now_mono >= self._swr_error_until.get(cache_key, float("-inf"))

            async def _bg_search_refresh() -> None:
                try:
                    await self._coalesce(cache_key, _live_search, self._inflight_searches)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self._note_swr_error(cache_key)
                    logger.warning("Discover search SWR refresh failed for %s: %s", cache_key, exc)

            if refreshing:
                self._track_bg_task(cache_key, _bg_search_refresh())
        elif empty_cooldown:
            raw_items, fetched_at = [], None
        else:
            raw_items, warnings, fetched_at = await self._coalesce(cache_key, _live_search, self._inflight_searches)

        merged = merge_and_score_items(raw_items)
        hydrated = await self._overlay_enrichments_and_library(
            merged, profile_hash=profile_hash
        )
        sorted_items = self._rank_search_items(
            hydrated, query=cleaned_q, limit=limit,
        )

        return DiscoverFeedResponse(
            channel="all",
            items=sorted_items,
            total_count=len(sorted_items),
            all_count=len(sorted_items),
            fetched_at=fetched_at,
            stale=stale,
            refreshing=refreshing,
            source_warnings=warnings,
            interests=interests,
            profile_hash=profile_hash,
            available_venues=list(AVAILABLE_VENUES),
            llm_available=await self.enricher.is_llm_available(),
        )

    async def enrich(
        self,
        *,
        mode: str,
        items: list[DiscoverEnrichInputItem],
    ) -> DiscoverEnrichResponse:
        return await self.enricher.enrich(mode=mode, items=items)  # type: ignore[arg-type]
