"""Verified zero-auth Discover Plaza upstream fetchers and URL/image sanitizers.

ALL outbound HTTP requests go through `safe_fetch` / `rate_limited_safe_fetch` so
SSRF protection, byte limits, timeouts, and `_GLOBAL_ARXIV_LIMITER` are never bypassed.
"""

from __future__ import annotations

import asyncio
import hashlib
import html as html_lib
import ipaddress
import json
import logging
import os
import posixpath
import re
import socket
import xml.etree.ElementTree as ET
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from email.utils import parsedate_to_datetime
from typing import Any, Literal
from urllib.parse import (
    quote,
    unquote_plus,
    urlencode,
    urljoin,
    urlparse,
    urlsplit,
    urlunsplit,
)

import httpx
from bs4 import BeautifulSoup, Tag

from ..schemas import (
    DiscoverPaperItem,
    DiscoverSourceBadge,
    DiscoverSourceWarning,
    DiscoverVenue,
    DiscoverVenueOption,
    DiscoverVenueTier,
    DiscoverWindow,
)
from ..security import ResolverFn, is_ip_public, safe_fetch
from ..sources.fetcher import rate_limited_safe_fetch
from ..sources.resolver import (
    infer_year_from_arxiv_id,
    is_known_proceedings_paper_url,
    normalize_title,
    parse_arxiv_id,
    parse_arxiv_url,
    parse_doi,
    parse_openreview_id,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants & Verified Venue Defaults
# ---------------------------------------------------------------------------

DISCOVER_MAX_BYTES: int = 5 * 1024 * 1024  # 5 MB hard cap per upstream call
HF_DAILY_CONCURRENCY = 4
OFFICIAL_VENUE_JSON_MAX_BYTES = 35 * 1024 * 1024
PAPERS_COOL_PAGE_SIZE = 1000
PAPERS_COOL_MAX_SKIP = 10000
OPENALEX_VENUE_PAGE_SIZE = 200
OPENALEX_VENUE_MAX_PAGES = 15
HN_ITEM_MAX_BYTES: int = 256 * 1024
HN_TOP_SCAN_LIMIT: int = 80
HN_CONCURRENCY: int = 12

AVAILABLE_VENUES: tuple[DiscoverVenueOption, ...] = (
    DiscoverVenueOption(venue="ICLR", years=[2026, 2025, 2024], default_year=2026),
    DiscoverVenueOption(venue="NeurIPS", years=[2026, 2025, 2024], default_year=2026),
    DiscoverVenueOption(venue="ICML", years=[2026, 2025, 2024], default_year=2026),
    DiscoverVenueOption(venue="ACL", years=[2026, 2025, 2024], default_year=2026),
    DiscoverVenueOption(venue="CVPR", years=[2026, 2025, 2024], default_year=2026),
    DiscoverVenueOption(venue="EMNLP", years=[2026, 2025, 2024], default_year=2026),
    DiscoverVenueOption(venue="AAAI", years=[2026, 2025, 2024], default_year=2026),
    DiscoverVenueOption(venue="COLM", years=[2026, 2025, 2024], default_year=2026),
    DiscoverVenueOption(venue="ECCV", years=[2026, 2024, 2022], default_year=2026),
    DiscoverVenueOption(venue="ICCV", years=[2025, 2023], default_year=2025),
    DiscoverVenueOption(venue="MLSys", years=[2026, 2025, 2024], default_year=2026),
    DiscoverVenueOption(venue="KDD", years=[2026, 2025, 2024], default_year=2026),
    DiscoverVenueOption(venue="WWW", years=[2026, 2025, 2024], default_year=2026),
    DiscoverVenueOption(venue="SIGIR", years=[2026, 2025, 2024], default_year=2026),
    DiscoverVenueOption(venue="RecSys", years=[2026, 2025, 2024], default_year=2026),
)

VENUE_DEFAULT_YEAR: dict[DiscoverVenue, int] = {
    opt.venue: opt.default_year for opt in AVAILABLE_VENUES
}

_LOCAL_HOST_SUFFIXES: tuple[str, ...] = (
    ".localhost",
    ".local",
    ".internal",
    ".lan",
    ".home",
    ".corp",
    ".arpa",
)

_CONTROL_OR_SPACE_RE = re.compile(r"[\x00-\x1f\x7f\s\\]")
_NUMERIC_HOST_LABEL_RE = re.compile(r"^(?:0[xX][0-9a-fA-F]+|\d+)$")

_ORG_ICON_EXACT_HOSTS: frozenset[str] = frozenset(
    {
        "cdn-avatars.huggingface.co",
        "huggingface.co",
        "avatars.githubusercontent.com",
        "lh3.googleusercontent.com",
        "storage.googleapis.com",
        "alphaxiv.org",
        "www.alphaxiv.org",
        "api.alphaxiv.org",
        "cdn.alphaxiv.org",
        "assets.alphaxiv.org",
        "pbs.twimg.com",
    }
)
_ORG_ICON_SUFFIXES: tuple[str, ...] = (
    ".alphaxiv.org",
    ".huggingface.co",
    ".googleusercontent.com",
)
_ORG_ICON_EXTENSIONLESS_HOSTS: frozenset[str] = frozenset(
    {
        "avatars.githubusercontent.com",
        "lh3.googleusercontent.com",
        "cdn-avatars.huggingface.co",
    }
)
_RASTER_IMAGE_EXTS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".gif", ".avif"}
)

_HF_PAPER_PATH_RE = re.compile(r"^/papers/([^/?#]+)", re.IGNORECASE)
_ALPHAXIV_PAPER_PATH_RE = re.compile(r"^/(?:abs|pdf|overview)/([^/?#]+)", re.IGNORECASE)
_ALPHAXIV_SLUG_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_ARXIV_DOI_RE = re.compile(r"^10\.48550/arXiv\.(?P<id>\d{4}\.\d{4,5})(?:v\d+)?$", re.IGNORECASE)

_ARXIV_PAPER_HOSTS = frozenset(
    {
        "arxiv.org",
        "www.arxiv.org",
        "export.arxiv.org",
        "browse.arxiv.org",
        "ar5iv.org",
        "ar5iv.labs.arxiv.org",
    }
)

_ATOM_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}

_SourceWindow = DiscoverWindow | Literal["3d"]
_ALPHAXIV_INTERVAL_MAP: dict[DiscoverWindow, str] = {
    "1d": "3 Days",
    "7d": "7 Days",
    "30d": "30 Days",
}

_OPENALEX_VENUE_SOURCES: dict[DiscoverVenue, str] = {
    "KDD": "S4363608767",
    "WWW": "S7407088480",
    "SIGIR": "S4363608773",
    "RecSys": "S7407086088",
}

_OFFICIAL_VENUE_JSON: dict[DiscoverVenue, str] = {
    "NeurIPS": "https://neurips.cc/static/virtual/data/neurips-{year}-orals-posters.json",
    "ECCV": "https://eccv.ecva.net/static/virtual/data/eccv-{year}-orals-posters.json",
    "ICLR": "https://iclr.cc/static/virtual/data/iclr-{year}-orals-posters.json",
    "ICML": "https://icml.cc/static/virtual/data/icml-{year}-orals-posters.json",
    "CVPR": "https://cvpr.thecvf.com/static/virtual/data/cvpr-{year}-orals-posters.json",
    "ICCV": "https://iccv.thecvf.com/static/virtual/data/iccv-{year}-orals-posters.json",
}
_OFFICIAL_VIRTUAL_HOSTS = frozenset(urlparse(url).hostname for url in _OFFICIAL_VENUE_JSON.values())


# ---------------------------------------------------------------------------
# URL, Org Icon & Identifier Helpers
# ---------------------------------------------------------------------------


def sanitize_external_url(raw: str | None) -> str | None:
    """Validate and return a strict public `http://` or `https://` URL without credentials/control chars."""
    if not raw or not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned or len(cleaned) > 2048 or _CONTROL_OR_SPACE_RE.search(cleaned):
        return None
    try:
        parsed = urlparse(cleaned)
    except ValueError:
        return None
    if parsed.scheme.lower() not in {"http", "https"}:
        return None
    if parsed.username or parsed.password:
        return None
    try:
        _ = parsed.port
    except ValueError:
        return None
    hostname = (parsed.hostname or "").strip().rstrip(".").lower()
    if not hostname:
        return None
    if hostname in {"localhost", "ip6-localhost", "ip6-loopback"} or hostname.endswith(
        _LOCAL_HOST_SUFFIXES
    ):
        return None
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        # Reject BSD/POSIX shorthand, octal, hex, or integer IPv4 encodings (e.g. 127.1, 0177.0.0.1, 0x7f000001)
        try:
            socket.inet_aton(hostname)
        except OSError:
            pass
        else:
            return None
        labels = hostname.split(".")
        if len(labels) < 2 or all(_NUMERIC_HOST_LABEL_RE.match(lbl) for lbl in labels):
            return None
    else:
        if not is_ip_public(hostname):
            return None
    return cleaned


def sanitize_org_icon_url(raw: str | None) -> str | None:
    """Allowlist strictly safe HTTPS raster org icon URLs (rejects svg/data/http/private hosts)."""
    safe_url = sanitize_external_url(raw)
    if not safe_url:
        return None
    parsed = urlparse(safe_url)
    if parsed.scheme.lower() != "https":
        return None
    hostname = (parsed.hostname or "").strip().rstrip(".").lower()
    if hostname not in _ORG_ICON_EXACT_HOSTS and not hostname.endswith(_ORG_ICON_SUFFIXES):
        return None

    path_lower = parsed.path.lower()
    query_lower = parsed.query.lower()
    if "svg" in path_lower or "format=svg" in query_lower or "image/svg" in query_lower:
        return None

    ext = posixpath.splitext(path_lower)[1]
    if ext:
        if ext not in _RASTER_IMAGE_EXTS:
            return None
    elif hostname not in _ORG_ICON_EXTENSIONLESS_HOSTS:
        return None

    return safe_url


def extract_arxiv_id_from_any(raw: str | None) -> str | None:
    """Extract a version-stripped base arXiv ID from a bare ID, arXiv/HF/alphaXiv URL, or arXiv DOI."""
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None

    parsed_id = parse_arxiv_id(text)
    if parsed_id:
        return parsed_id[0]

    parsed_url = parse_arxiv_url(text)
    if parsed_url:
        return parsed_url[0]

    doi = parse_doi(text)
    if doi:
        m = _ARXIV_DOI_RE.match(doi)
        if m:
            return m.group("id")

    if text.lower().startswith(("http://", "https://")):
        parsed = urlparse(text)
        host = (parsed.hostname or "").lower()
        if host in {"huggingface.co", "www.huggingface.co"}:
            m = _HF_PAPER_PATH_RE.match(parsed.path)
            if m:
                candidate = parse_arxiv_id(m.group(1))
                if candidate:
                    return candidate[0]
        elif host in {"alphaxiv.org", "www.alphaxiv.org"}:
            m = _ALPHAXIV_PAPER_PATH_RE.match(parsed.path)
            if m:
                candidate = parse_arxiv_id(m.group(1))
                if candidate:
                    return candidate[0]
    return None


def make_canonical_key(
    *,
    arxiv_id: str | None = None,
    openreview_id: str | None = None,
    doi: str | None = None,
    title: str = "",
) -> str:
    """Construct a deterministic Discover `canonical_key`."""
    if arxiv_id:
        parsed = parse_arxiv_id(arxiv_id)
        base = parsed[0] if parsed else arxiv_id.strip()
        if base:
            return f"arxiv:{base}"
    if openreview_id and openreview_id.strip():
        return f"openreview:{openreview_id.strip()}"
    if doi and doi.strip():
        return f"doi:{doi.strip().lower()}"
    norm = normalize_title(title) or title.strip().lower() or "untitled"
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
    return f"title:{digest}"


def format_compact_count(value: int | float | None) -> str:
    """Format counts concisely for source badges (e.g. `2400` -> `2.4k`)."""
    if value is None:
        return ""
    num = float(value)
    if num >= 1_000_000:
        return f"{num / 1_000_000:.1f}M".replace(".0M", "M")
    if num >= 1_000:
        return f"{num / 1_000:.1f}k".replace(".0k", "k")
    return str(int(round(num)))


def _clean_text(value: Any, *, max_chars: int = 0) -> str:
    if not isinstance(value, str):
        return ""
    cleaned = re.sub(r"\s+", " ", html_lib.unescape(value)).strip()
    if max_chars > 0 and len(cleaned) > max_chars:
        return cleaned[: max_chars - 1].rstrip() + "…"
    return cleaned


def _parse_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(round(value))
    if isinstance(value, str):
        cleaned = value.strip().replace(",", "")
        if cleaned.isdigit():
            return int(cleaned)
    return None


def _parse_year_from_iso(iso_str: str | None) -> int | None:
    if not iso_str or len(iso_str) < 4:
        return None
    prefix = iso_str[:4]
    if prefix.isdigit():
        yr = int(prefix)
        if 1800 <= yr <= 2100:
            return yr
    return None


def parse_timestamp(raw: str | None) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def _window_start(window: _SourceWindow, now: datetime) -> datetime:
    return now - timedelta(days=int(window[:-1]))


async def _fetch_json(
    url: str,
    *,
    client: httpx.AsyncClient,
    resolver: ResolverFn | None,
    timeout: float,
    headers: dict[str, str] | None = None,
) -> Any:
    async with asyncio.timeout(timeout):
        res = await safe_fetch(
            url, client=client, resolver=resolver, timeout=timeout,
            max_bytes=DISCOVER_MAX_BYTES, headers={"Accept": "application/json", **(headers or {})},
            max_redirects=0,
        )
    if res.status_code != 200:
        raise RuntimeError(f"{urlparse(url).hostname} returned HTTP {res.status_code}")
    return json.loads(res.content)


def _clean_topics(raw_topics: list[Any], *, limit: int = 6) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    generic = {"computer science", "general", "other"}
    filtered: list[str] = []
    for raw in raw_topics:
        text = _clean_text(raw, max_chars=40)
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        filtered.append(text)

    non_generic = [t for t in filtered if t.casefold() not in generic]
    chosen = non_generic if non_generic else filtered
    for t in chosen[:limit]:
        cleaned.append(t)
    return cleaned


def _reconstruct_openalex_abstract(inverted_index: Any) -> str:
    if not isinstance(inverted_index, dict) or not inverted_index:
        return ""
    max_pos = -1
    pairs: list[tuple[int, str]] = []
    for word, positions in inverted_index.items():
        if not isinstance(word, str) or not isinstance(positions, list):
            continue
        for pos in positions:
            if isinstance(pos, int) and 0 <= pos <= 10000:
                pairs.append((pos, word))
                if pos > max_pos:
                    max_pos = pos
    if not pairs or max_pos < 0:
        return ""
    tokens = [""] * (max_pos + 1)
    for pos, word in pairs:
        tokens[pos] = word
    return _clean_text(" ".join(t for t in tokens if t), max_chars=8000)


# ---------------------------------------------------------------------------
# 1. HuggingFace Daily Papers
# ---------------------------------------------------------------------------


def _parse_hf_payload(
    payload: Any, *, date_range: tuple[date, date] | None = None,
) -> list[DiscoverPaperItem]:
    if not isinstance(payload, list):
        return []
    items: dict[str, tuple[tuple[int, int, int, int], DiscoverPaperItem]] = {}
    for entry in payload:
        if not isinstance(entry, dict):
            continue
        paper = entry.get("paper") if isinstance(entry.get("paper"), dict) else entry
        raw_id = str(paper.get("id") or "").strip()
        arxiv_id = extract_arxiv_id_from_any(raw_id)
        title = _clean_text(paper.get("title") or entry.get("title"), max_chars=512)
        if not title:
            continue
        abstract = _clean_text(
            paper.get("summary") or entry.get("summary") or paper.get("ai_summary") or "",
            max_chars=8000,
        )

        raw_authors = paper.get("authors") or []
        authors: list[str] = []
        if isinstance(raw_authors, list):
            for author in raw_authors:
                if isinstance(author, dict):
                    if author.get("hidden"):
                        continue
                    name = _clean_text(author.get("name"), max_chars=120)
                elif isinstance(author, str):
                    name = _clean_text(author, max_chars=120)
                else:
                    continue
                if name:
                    authors.append(name)
                if len(authors) >= 12:
                    break

        upvotes = _parse_int(paper.get("upvotes")) or 0
        num_comments = _parse_int(entry.get("numComments")) or 0
        github_url = sanitize_external_url(paper.get("githubRepo"))
        github_stars = _parse_int(paper.get("githubStars"))

        org_obj = paper.get("organization") or entry.get("organization")
        primary_org: str | None = None
        org_icon_url: str | None = None
        if isinstance(org_obj, dict):
            primary_org = _clean_text(
                org_obj.get("fullname") or org_obj.get("name"), max_chars=100
            ) or None
            org_icon_url = sanitize_org_icon_url(org_obj.get("avatar"))

        paper_date = _clean_text(paper.get("publishedAt"), max_chars=64)
        published_at = _clean_text(
            paper.get("submittedOnDailyAt") or entry.get("submittedOnDailyAt")
            or paper_date or entry.get("publishedAt"),
            max_chars=64,
        ) or None
        if date_range:
            posted = parse_timestamp(published_at)
            if posted is None or not date_range[0] <= posted.astimezone(UTC).date() <= date_range[1]:
                continue
        year = (
            _parse_year_from_iso(paper_date)
            or (infer_year_from_arxiv_id(arxiv_id) if arxiv_id else None)
            or _parse_year_from_iso(published_at)
        )

        raw_keywords = paper.get("ai_keywords")
        topics = _clean_topics(raw_keywords if isinstance(raw_keywords, list) else [])

        hf_url = sanitize_external_url(f"https://huggingface.co/papers/{arxiv_id}") if arxiv_id else None
        paper_url = (
            sanitize_external_url(f"https://arxiv.org/abs/{arxiv_id}") if arxiv_id else hf_url
        )
        pdf_url = (
            sanitize_external_url(f"https://arxiv.org/pdf/{arxiv_id}.pdf") if arxiv_id else None
        )
        canonical_key = make_canonical_key(arxiv_id=arxiv_id, title=title)

        badge_label = f"HF {format_compact_count(upvotes)}" if upvotes > 0 else "HF"
        badge = DiscoverSourceBadge(
            source="hf",
            label=badge_label,
            url=hf_url,
            score=upvotes if upvotes > 0 else max(0, num_comments),
        )

        priority = (upvotes, bool(abstract) + bool(authors), len(abstract), len(authors))
        previous = items.get(canonical_key)
        if previous is not None and priority <= previous[0]:
            continue
        items[canonical_key] = (
            priority,
            DiscoverPaperItem(
                canonical_key=canonical_key,
                arxiv_id=arxiv_id,
                title=title,
                abstract=abstract,
                authors=authors,
                primary_org=primary_org,
                org_icon_url=org_icon_url,
                published_at=published_at,
                year=year,
                topics=topics,
                github_url=github_url,
                github_stars=github_stars,
                pdf_url=pdf_url,
                paper_url=paper_url,
                sources=[badge],
            ),
        )
    return [item for _, item in items.values()]


async def fetch_hf_papers(
    window: _SourceWindow = "7d",
    *,
    client: httpx.AsyncClient | None = None,
    resolver: ResolverFn | None = None,
) -> list[DiscoverPaperItem]:
    """Fetch HuggingFace Daily Papers using UTC issue dates."""
    today = datetime.now(UTC).date()
    days = [today - timedelta(days=offset) for offset in range(4 if window == "1d" else int(window[:-1]))]
    owns_client = client is None
    active_client = client or httpx.AsyncClient()
    sem = asyncio.Semaphore(HF_DAILY_CONCURRENCY)

    async def _load(query: str) -> list[Any]:
        async with sem:
            payload = await _fetch_json(
                f"https://huggingface.co/api/daily_papers?{query}",
                client=active_client, resolver=resolver, timeout=10.0,
            )
        if not isinstance(payload, list):
            raise TypeError("Invalid HuggingFace Daily Papers response")
        return payload

    try:
        if window == "1d":
            for day in days:
                with suppress(httpx.HTTPError, OSError, RuntimeError, TypeError, ValueError):
                    if items := _parse_hf_payload(await _load(f"date={day}&limit=50")):
                        return items
            return _parse_hf_payload(await _load("limit=40"))

        date_range = None
        if window == "30d":
            months = dict.fromkeys(f"{day:%Y-%m}" for day in days)
            queries = [f"month={month}&limit=100" for month in months]
            date_range = (days[-1], today)
        else:
            queries = [f"date={day}&limit=50" for day in days]
        batches = await asyncio.gather(*(_load(query) for query in queries), return_exceptions=True)
        payload = [entry for batch in batches if isinstance(batch, list) for entry in batch]
        if items := _parse_hf_payload(payload, date_range=date_range):
            return items
        if window == "30d":
            return _parse_hf_payload(await _load("limit=40"), date_range=date_range)
        for batch in batches:
            if isinstance(batch, BaseException):
                raise batch
        return []
    finally:
        if owns_client:
            await active_client.aclose()


# ---------------------------------------------------------------------------
# 2. alphaXiv v3 Feed
# ---------------------------------------------------------------------------


def _extract_alphaxiv_summary(paper: dict[str, Any]) -> str:
    raw_abs = paper.get("abstract")
    if isinstance(raw_abs, str) and raw_abs.strip():
        return _clean_text(raw_abs, max_chars=8000)
    raw_summary = paper.get("paper_summary")
    if isinstance(raw_summary, str) and raw_summary.strip():
        return _clean_text(raw_summary, max_chars=8000)
    if isinstance(raw_summary, dict):
        for key in ("summary", "abstract", "overview", "tldr"):
            val = raw_summary.get(key)
            if isinstance(val, str) and val.strip():
                return _clean_text(val, max_chars=8000)
    return _clean_text(paper.get("feed_description") or "", max_chars=8000)


def _parse_alphaxiv_payload(payload: Any) -> list[DiscoverPaperItem]:
    papers_raw = payload.get("papers") if isinstance(payload, dict) else payload
    if not isinstance(papers_raw, list):
        return []

    items: list[DiscoverPaperItem] = []
    for entry in papers_raw:
        if not isinstance(entry, dict):
            continue
        raw_uid = entry.get("universal_paper_id") or entry.get("canonical_id")
        raw_uid = raw_uid.strip() if isinstance(raw_uid, str) else ""
        arxiv_id = None
        with suppress(ValueError):
            arxiv_id = extract_arxiv_id_from_any(raw_uid)
        title = _clean_text(entry.get("title"), max_chars=512)
        if not title:
            continue
        abstract = _extract_alphaxiv_summary(entry)

        authors: list[str] = []
        raw_authors = entry.get("authors") or entry.get("full_authors") or []
        if isinstance(raw_authors, list):
            for author in raw_authors:
                if isinstance(author, str):
                    name = _clean_text(author, max_chars=120)
                elif isinstance(author, dict):
                    name = _clean_text(
                        author.get("full_name") or author.get("name"), max_chars=120
                    )
                else:
                    continue
                if name:
                    authors.append(name)
                if len(authors) >= 12:
                    break

        primary_org: str | None = None
        org_icon_url: str | None = None
        org_info = entry.get("organization_info")
        if isinstance(org_info, list):
            for org in org_info:
                if not isinstance(org, dict):
                    continue
                if primary_org is None:
                    org_name = _clean_text(org.get("name"), max_chars=100)
                    if org_name:
                        primary_org = org_name
                if org_icon_url is None:
                    icon = sanitize_org_icon_url(org.get("image"))
                    if icon:
                        org_icon_url = icon
                if primary_org and org_icon_url:
                    break

        topics = _clean_topics(
            entry.get("topics") if isinstance(entry.get("topics"), list) else []
        )
        github_url = sanitize_external_url(entry.get("github_url"))
        github_stars = _parse_int(entry.get("github_stars"))

        published_at = _clean_text(
            entry.get("publication_date") or entry.get("first_publication_date") or "",
            max_chars=64,
        ) or None
        year = _parse_year_from_iso(published_at) or (
            infer_year_from_arxiv_id(arxiv_id) if arxiv_id else None
        )

        metrics = entry.get("metrics") if isinstance(entry.get("metrics"), dict) else {}
        visits_obj = metrics.get("visits_count") if isinstance(metrics.get("visits_count"), dict) else {}
        visits_7d = _parse_int(visits_obj.get("last_7_days"))
        visits_all = _parse_int(visits_obj.get("all"))
        visits = visits_7d if visits_7d is not None else visits_all
        votes = _parse_int(metrics.get("public_total_votes"))
        if votes is None:
            votes = _parse_int(metrics.get("total_votes"))

        ax_id = arxiv_id or (raw_uid if _ALPHAXIV_SLUG_RE.fullmatch(raw_uid) else None)
        ax_url = sanitize_external_url(f"https://www.alphaxiv.org/abs/{ax_id}") if ax_id else None
        paper_url = (
            sanitize_external_url(f"https://arxiv.org/abs/{arxiv_id}")
            if arxiv_id
            else sanitize_external_url(entry.get("external_link"))
        )
        pdf_url = sanitize_external_url(entry.get("external_pdf_url")) or (
            sanitize_external_url(f"https://arxiv.org/pdf/{arxiv_id}.pdf") if arxiv_id else None
        )
        canonical_key = make_canonical_key(arxiv_id=arxiv_id, title=title)

        primary_metric = visits if (visits is not None and visits > 0) else votes
        if visits is not None and visits > 0:
            badge_label = f"alphaXiv {format_compact_count(visits)}"
        elif votes is not None and votes > 0:
            badge_label = f"alphaXiv {format_compact_count(votes)}"
        else:
            badge_label = "alphaXiv"

        badge = DiscoverSourceBadge(
            source="alphaxiv",
            label=badge_label,
            url=ax_url,
            score=primary_metric,
        )

        items.append(
            DiscoverPaperItem(
                canonical_key=canonical_key,
                arxiv_id=arxiv_id,
                title=title,
                abstract=abstract,
                authors=authors,
                primary_org=primary_org,
                org_icon_url=org_icon_url,
                published_at=published_at,
                year=year,
                topics=topics,
                github_url=github_url,
                github_stars=github_stars,
                pdf_url=pdf_url,
                paper_url=paper_url or ax_url,
                sources=[badge],
            )
        )
    return items


async def fetch_alphaxiv_papers(
    window: _SourceWindow = "7d",
    *,
    client: httpx.AsyncClient | None = None,
    resolver: ResolverFn | None = None,
) -> list[DiscoverPaperItem]:
    """Fetch trending papers from alphaXiv v3 feed via `safe_fetch`."""
    interval = _ALPHAXIV_INTERVAL_MAP["1d" if window == "3d" else window]
    url = (
        "https://api.alphaxiv.org/papers/v3/feed"
        f"?pageNum=0&pageSize=35&sort=Hot&interval={quote(interval)}"
    )
    res = await safe_fetch(
        url,
        client=client,
        max_bytes=DISCOVER_MAX_BYTES,
        timeout=10.0,
        headers={"Accept": "application/json"},
        resolver=resolver,
    )
    if res.status_code != 200:
        raise RuntimeError(f"alphaXiv API returned HTTP {res.status_code}")
    payload = json.loads(res.content.decode("utf-8", errors="replace"))
    return _parse_alphaxiv_payload(payload)


# ---------------------------------------------------------------------------
# 3. Top Conferences
# ---------------------------------------------------------------------------

_VENUE_NEGATIVE_DECISION = re.compile(
    r"\b(?:reject\w*|withdraw\w*|desk|declin\w*|retract\w*|under review|"
    r"submitted|pending|(?:not|non) accept(?:ed)?)\b",
    re.IGNORECASE,
)
_VENUE_ACCEPTED_DECISION = re.compile(
    r"\b(?:accept(?:ed)?|orals?|spotlights?|highlights?|posters?)\b", re.IGNORECASE,
)
_VENUE_NON_MAIN_EVENT = re.compile(
    r"\b(?:workshops?|tutorials?|social|town halls?|invited|keynotes?|diversity|affinity|demos?|"
    r"competitions?|expo|doctoral|bridging the future|findings|journal track|tmlr|mlrc|student abstracts?)\b",
    re.IGNORECASE,
)
VENUE_TIER_ORDER: tuple[DiscoverVenueTier, ...] = ("oral", "spotlight", "poster")
_VENUE_TIER_RANK = {tier: i for i, tier in enumerate((*VENUE_TIER_ORDER, None))}


def _parse_venue_tier(text: str) -> DiscoverVenueTier | None:
    text = text.replace("_", " ")
    if re.search(r"\borals?\b", text, re.IGNORECASE):
        return "oral"
    if re.search(r"\b(?:spotlights?|highlights?)\b", text, re.IGNORECASE):
        return "spotlight"
    if re.search(r"\bposters?\b", text, re.IGNORECASE):
        return "poster"
    return None


def _parse_papers_cool_html(
    html_text: str, *, venue: DiscoverVenue, year: int
) -> list[DiscoverPaperItem]:
    items, _, _ = _parse_papers_cool_page(html_text, venue=venue, year=year)
    return items


def _parse_papers_cool_page(
    html_text: str, *, venue: DiscoverVenue, year: int,
) -> tuple[list[DiscoverPaperItem], int, set[str]]:
    cards = BeautifulSoup(html_text, "lxml").select("div.paper")
    raw_count = sum("panel" in (card.get("class") or []) for card in cards)
    raw_ids = {str(card["id"]) for card in cards if card.get("id")}
    items: list[DiscoverPaperItem] = []

    for card in cards:
        if not isinstance(card, Tag):
            continue
        subjects = card.select_one("p.subjects")
        subject_text = subjects.get_text(" ", strip=True) if subjects is not None else ""
        subject_labels = re.sub(r"[\s_-]+", " ", subject_text)
        if (
            _VENUE_NEGATIVE_DECISION.search(subject_labels)
            or _VENUE_NON_MAIN_EVENT.search(subject_labels)
            or re.search(r"\berrat\w*\b", subject_labels, re.IGNORECASE)
        ):
            continue
        title_link = card.select_one("a.title-link")
        if title_link is None:
            continue
        title = _clean_text(title_link.get_text(" ", strip=True), max_chars=512)
        if not title:
            continue

        # External link sits on the index anchor inside <h2 class="title">
        paper_url: str | None = None
        h2 = card.select_one("h2.title")
        if isinstance(h2, Tag):
            for anchor in h2.find_all("a", href=True):
                classes = set(anchor.get("class") or [])
                if classes & {"title-link", "title-pdf", "title-copy", "title-kimi", "title-rel"}:
                    continue
                candidate = sanitize_external_url(str(anchor["href"]))
                if candidate:
                    paper_url = candidate
                    break
        if paper_url is None:
            rel_href = str(title_link.get("href") or "").strip()
            if rel_href:
                paper_url = sanitize_external_url(urljoin("https://papers.cool", rel_href))

        # Direct PDF URL sits on `a.title-pdf[data="<url>||md5=..."]`
        pdf_url: str | None = None
        popularity_score: int = 0
        pdf_anchor = card.select_one("a.title-pdf")
        if isinstance(pdf_anchor, Tag):
            raw_data = str(pdf_anchor.get("data") or "").strip()
            if raw_data:
                pdf_url = sanitize_external_url(raw_data.split("||", 1)[0].strip())
            sup = pdf_anchor.find("sup")
            if sup is not None:
                popularity_score += _parse_int(sup.get_text(strip=True)) or 0
        kimi_anchor = card.select_one("a.title-kimi")
        if isinstance(kimi_anchor, Tag):
            sup = kimi_anchor.find("sup")
            if sup is not None:
                popularity_score += _parse_int(sup.get_text(strip=True)) or 0

        authors: list[str] = []
        for author_el in card.select("a.author"):
            name = _clean_text(author_el.get_text(" ", strip=True), max_chars=120)
            if name:
                authors.append(name)
            if len(authors) >= 12:
                break

        summary_el = card.select_one("p.summary")
        abstract = _clean_text(summary_el.get_text(" ", strip=True) if summary_el else "", max_chars=8000)

        tier: DiscoverVenueTier | None = None
        subject_anchors = subjects.select("a") if subjects is not None else []
        for sub_a in subject_anchors:
            tier = _parse_venue_tier(sub_a.get_text(" ", strip=True))
            if tier:
                break
        if tier is None:
            tier = _parse_venue_tier(subject_text)

        raw_keywords = str(card.get("keywords") or "")
        topics = _clean_topics([k.strip() for k in raw_keywords.split(",") if k.strip()])

        # Extract canonical identifiers (arXiv > OpenReview > DOI > title hash)
        card_id = str(card.get("id") or "").strip()
        arxiv_id = extract_arxiv_id_from_any(paper_url) or extract_arxiv_id_from_any(pdf_url)
        openreview_id: str | None = None
        for url_cand in (paper_url, pdf_url):
            if url_cand:
                or_parsed = parse_openreview_id(url_cand)
                if or_parsed:
                    openreview_id = or_parsed[0]
                    break
        if openreview_id is None and card_id.endswith("@OpenReview"):
            prefix = card_id.removesuffix("@OpenReview").strip()
            if prefix:
                openreview_id = prefix

        doi = parse_doi(paper_url or "")
        canonical_key = make_canonical_key(
            arxiv_id=arxiv_id,
            openreview_id=openreview_id,
            doi=doi,
            title=title,
        )

        tier_display = tier.capitalize() if tier else None
        venue_label = f"{venue} {year} · {tier_display}" if tier_display else f"{venue} {year}"
        badge_label = f"{venue} {year} {tier_display}" if tier_display else f"{venue} {year}"

        badge = DiscoverSourceBadge(
            source="venue",
            label=badge_label,
            url=paper_url,
            score=popularity_score if popularity_score > 0 else None,
        )

        items.append(
            DiscoverPaperItem(
                canonical_key=canonical_key,
                arxiv_id=arxiv_id,
                title=title,
                abstract=abstract,
                authors=authors,
                published_at=f"{year}-01-01",
                year=year,
                venue_label=venue_label,
                venue_tier=tier,
                topics=topics,
                pdf_url=pdf_url,
                paper_url=paper_url,
                sources=[badge],
            )
        )
    return items, raw_count, raw_ids


def _dedup_venue_items(items: list[DiscoverPaperItem]) -> list[DiscoverPaperItem]:
    keys: set[str] = set()
    titles: set[str] = set()
    unique: list[DiscoverPaperItem] = []
    for item in items:
        key = item.canonical_key.casefold()
        title = normalize_title(item.title) or item.title.casefold()
        if key not in keys and title not in titles:
            unique.append(item)
        keys.add(key)
        titles.add(title)
    return unique


async def _fetch_papers_cool_all(
    venue: DiscoverVenue,
    year: int,
    *,
    client: httpx.AsyncClient | None = None,
    resolver: ResolverFn | None = None,
) -> list[DiscoverPaperItem]:
    slug = "MLSYS" if venue == "MLSys" else venue
    items: list[DiscoverPaperItem] = []
    seen_card_ids: set[str] = set()
    for skip in range(0, PAPERS_COOL_MAX_SKIP, PAPERS_COOL_PAGE_SIZE):
        res = await safe_fetch(
            f"https://papers.cool/venue/{quote(slug)}.{year}?show={PAPERS_COOL_PAGE_SIZE}&skip={skip}",
            client=client, resolver=resolver, max_bytes=16 * 1024 * 1024, timeout=15.0,
        )
        if res.status_code != 200:
            raise RuntimeError(f"papers.cool returned HTTP {res.status_code}")
        page, raw_count, card_ids = await asyncio.to_thread(
            _parse_papers_cool_page, res.content.decode("utf-8", errors="replace"), venue=venue, year=year,
        )
        items.extend(page)
        if raw_count < PAPERS_COOL_PAGE_SIZE or not (card_ids - seen_card_ids):
            break
        seen_card_ids.update(card_ids)
    items.sort(key=lambda item: _VENUE_TIER_RANK[item.venue_tier])
    return _dedup_venue_items(items)


_EXCLUDED_OPENALEX_TYPES: frozenset[str] = frozenset(
    {
        "book", "book-chapter", "book-series", "edited-book", "monograph", "reference-book",
        "paratext", "erratum", "retraction", "editorial", "letter",
    }
)


def _parse_openalex_work(
    work: dict[str, Any],
    *,
    venue_label_override: str | None = None,
    badge_source: str = "openalex",
) -> DiscoverPaperItem | None:
    work_type = str(work.get("type") or "").strip().lower()
    if work.get("is_paratext") or work.get("is_retracted") or work_type in _EXCLUDED_OPENALEX_TYPES:
        return None
    if badge_source == "venue" and work_type not in {"article", "conference-paper"}:
        return None
    title = _clean_text(work.get("display_name") or work.get("title"), max_chars=512)
    if not title:
        return None

    ids = work.get("ids") if isinstance(work.get("ids"), dict) else {}
    primary_loc = (
        work.get("primary_location") if isinstance(work.get("primary_location"), dict) else {}
    )
    best_oa = (
        work.get("best_oa_location") if isinstance(work.get("best_oa_location"), dict) else {}
    )
    locations = [
        loc
        for loc in [best_oa, primary_loc, *(work.get("locations") or [])]
        if isinstance(loc, dict)
    ]

    doi = parse_doi(str(work.get("doi") or "")) or parse_doi(str(ids.get("doi") or ""))
    arxiv_id: str | None = None
    openreview_id: str | None = None

    url_candidates: list[str] = []
    if doi:
        url_candidates.append(doi)
    for val in ids.values():
        if isinstance(val, str):
            url_candidates.append(val)
    oa_info = work.get("open_access") if isinstance(work.get("open_access"), dict) else {}
    if isinstance(oa_info.get("oa_url"), str):
        url_candidates.append(oa_info["oa_url"])
    for loc in locations:
        for key in ("landing_page_url", "pdf_url"):
            val = loc.get(key)
            if isinstance(val, str):
                url_candidates.append(val)

    for cand in url_candidates:
        if arxiv_id is None:
            arxiv_id = extract_arxiv_id_from_any(cand)
        if openreview_id is None:
            or_parsed = parse_openreview_id(cand)
            if or_parsed:
                openreview_id = or_parsed[0]

    pdf_url: str | None = None
    for loc in locations:
        cand = sanitize_external_url(loc.get("pdf_url"))
        if cand:
            pdf_url = cand
            break
    if pdf_url is None and arxiv_id:
        pdf_url = sanitize_external_url(f"https://arxiv.org/pdf/{arxiv_id}.pdf")

    paper_url = (
        sanitize_external_url(f"https://arxiv.org/abs/{arxiv_id}")
        if arxiv_id
        else sanitize_external_url(primary_loc.get("landing_page_url"))
        or sanitize_external_url(oa_info.get("oa_url"))
        or (sanitize_external_url(f"https://doi.org/{doi}") if doi else None)
    )

    authors: list[str] = []
    primary_org: str | None = None
    authorships = work.get("authorships") if isinstance(work.get("authorships"), list) else []
    for auth in authorships:
        if not isinstance(auth, dict):
            continue
        author_obj = auth.get("author") if isinstance(auth.get("author"), dict) else {}
        name = _clean_text(author_obj.get("display_name"), max_chars=120)
        if name and len(authors) < 12:
            authors.append(name)
        if primary_org is None and isinstance(auth.get("institutions"), list):
            for inst in auth["institutions"]:
                if isinstance(inst, dict):
                    inst_name = _clean_text(inst.get("display_name"), max_chars=100)
                    if inst_name:
                        primary_org = inst_name
                        break

    abstract = _reconstruct_openalex_abstract(work.get("abstract_inverted_index"))
    raw_year = _parse_int(work.get("publication_year"))
    year = raw_year if (raw_year is not None and 1800 <= raw_year <= 2100) else None
    published_at = _clean_text(work.get("publication_date") or "", max_chars=64) or (
        f"{year}-01-01" if year else None
    )
    cited_by = _parse_int(work.get("cited_by_count")) or 0

    raw_topics: list[str] = []
    for field_name in ("topics", "concepts"):
        entries = work.get(field_name)
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, dict) and entry.get("display_name"):
                    raw_topics.append(str(entry["display_name"]))
    topics = _clean_topics(raw_topics)

    venue_label = venue_label_override
    if venue_label is None:
        source_obj = primary_loc.get("source") if isinstance(primary_loc.get("source"), dict) else {}
        src_name = _clean_text(source_obj.get("display_name"), max_chars=80)
        if src_name and src_name.lower() not in {"arxiv", "arxiv (cornell university)"}:
            venue_label = f"{src_name} {year}" if year else src_name

    canonical_key = make_canonical_key(
        arxiv_id=arxiv_id,
        openreview_id=openreview_id,
        doi=doi,
        title=title,
    )

    if badge_source == "venue":
        badge = DiscoverSourceBadge(
            source="venue",
            label=venue_label or "Venue",
            url=paper_url,
            score=cited_by if cited_by > 0 else None,
        )
    else:
        badge_label = f"引用 {format_compact_count(cited_by)}" if cited_by > 0 else "OpenAlex"
        badge = DiscoverSourceBadge(
            source="openalex",
            label=badge_label,
            url=paper_url,
            score=cited_by if cited_by > 0 else None,
        )

    return DiscoverPaperItem(
        canonical_key=canonical_key,
        arxiv_id=arxiv_id,
        title=title,
        abstract=abstract,
        authors=authors,
        primary_org=primary_org,
        published_at=published_at,
        year=year,
        venue_label=venue_label,
        topics=topics,
        pdf_url=pdf_url,
        paper_url=paper_url,
        sources=[badge],
    )


async def _fetch_venue_openalex_fallback(
    venue: DiscoverVenue,
    year: int,
    *,
    client: httpx.AsyncClient | None = None,
    resolver: ResolverFn | None = None,
) -> list[DiscoverPaperItem]:
    source_id = _OPENALEX_VENUE_SOURCES.get(venue)
    if not source_id:
        return []
    # OpenAlex classifies the 2026 ACM proceedings as conference-paper, not article.
    params = {
        "filter": (
            f"primary_location.source.id:{source_id},publication_year:{year},"
            "type:article|conference-paper,is_paratext:false,is_retracted:false"
        ),
        "sort": "cited_by_count:desc",
        "per-page": OPENALEX_VENUE_PAGE_SIZE,
        "select": (
            "type,is_paratext,is_retracted,display_name,title,ids,doi,primary_location,best_oa_location,"
            "locations,open_access,authorships,abstract_inverted_index,publication_year,publication_date,"
            "cited_by_count,topics,concepts"
        ),
    }
    cursor = "*"
    seen_cursors = {cursor}
    numbered = False
    items: list[DiscoverPaperItem] = []

    async def _fetch_page(**pagination: str | int):
        query = urlencode({**params, **pagination})
        return await safe_fetch(
            f"https://api.openalex.org/works?{query}",
            client=client, max_bytes=16 * 1024 * 1024, timeout=10.0,
            headers={"Accept": "application/json"}, resolver=resolver,
        )

    for page in range(1, OPENALEX_VENUE_MAX_PAGES + 1):
        res = await _fetch_page(page=page) if numbered else await _fetch_page(cursor=cursor)
        if (
            not numbered and res.status_code == 401
            and b"API key required for cursor paging" in res.content
        ):
            # OpenAlex still permits anonymous numbered pages within our bounded range.
            numbered = True
            res = await _fetch_page(page=page)
        if res.status_code != 200:
            raise RuntimeError(f"OpenAlex venue lookup returned HTTP {res.status_code}")
        payload = json.loads(res.content)
        results = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(results, list):
            raise ValueError("OpenAlex venue response has no results array")
        items.extend(
            item for work in results if isinstance(work, dict)
            if (item := _parse_openalex_work(
                work, venue_label_override=f"{venue} {year}", badge_source="venue",
            )) is not None
        )
        if len(results) < OPENALEX_VENUE_PAGE_SIZE:
            break
        if numbered:
            continue
        meta = payload.get("meta")
        next_cursor = meta.get("next_cursor") if isinstance(meta, dict) else None
        if not isinstance(next_cursor, str) or not next_cursor or next_cursor in seen_cursors:
            break
        cursor = next_cursor
        seen_cursors.add(cursor)
    return _dedup_venue_items(items)


def _official_venue_tier(row: dict[str, Any]) -> DiscoverVenueTier | None:
    if row.get("visible") is False or row.get("diversity_event"):
        return None
    decision = str(row.get("decision") or "").strip()
    decision = re.sub(r"[\s_-]+", " ", decision)
    if decision and (_VENUE_NEGATIVE_DECISION.search(decision) or not _VENUE_ACCEPTED_DECISION.search(decision)):
        return None
    event = f"{row.get('eventtype') or ''} {row.get('event_type') or ''}"
    labels = re.sub(r"[\s_-]+", " ", unquote_plus(f"{decision} {event} {row.get('sourceurl') or ''}"))
    if _VENUE_NON_MAIN_EVENT.search(labels):
        return None
    return _parse_venue_tier(f"{decision} {event}")


def _official_paper_url(raw: str | None) -> str | None:
    url = sanitize_external_url(raw)
    if not url:
        return None
    parsed = urlparse(url)
    placeholders = {"none", "null", "undefined", "placeholder", "tbd", "n/a"}
    if not parsed.path.strip("/") or parsed.path.rstrip("/").rsplit("/", 1)[-1].lower() in placeholders:
        return None
    if parsed.hostname in {"openreview.net", "www.openreview.net"}:
        review = parse_openreview_id(url)
        if not review or review[0].lower() in placeholders:
            return None
    return url


def official_virtual_url(raw: str | None) -> str | None:
    url = sanitize_external_url(raw)
    if url:
        parsed = urlparse(url)
        if (
            parsed.hostname in _OFFICIAL_VIRTUAL_HOSTS
            and parsed.path.startswith("/virtual/")
            and parsed.port in (None, 443 if parsed.scheme == "https" else 80)
        ):
            return url
    return None


def parse_virtual_abstract(content: bytes) -> str:
    soup = BeautifulSoup(content, "lxml")
    for selector in ("#abstractExample", ".abstract-section", "div.abstract"):
        for section in soup.select(selector):
            text = section.get_text(" ", strip=True)
            text = re.sub(r"^Abstract\b[\s:]*", "", text, flags=re.IGNORECASE)
            if abstract := _clean_text(text, max_chars=8000):
                return abstract
    return ""


def _official_code_url(raw: str | None) -> str | None:
    url = sanitize_external_url(raw)
    if not url:
        return None
    parsed = urlparse(url)
    if parsed.hostname == "github.com":
        pattern = r"(?:/[\w.-]+){2}/?"
    elif parsed.hostname == "gitlab.com":
        pattern = r"(?:/[\w.][\w.-]*){2,}/?"
    elif parsed.hostname == "huggingface.co" and not parsed.path.startswith(("/papers/", "/docs/")):
        pattern = r"(?:/(?:datasets|spaces))?(?:/[\w.-]+){2}/?"
    else:
        return None
    return url if re.fullmatch(pattern, parsed.path, re.ASCII) else None


def _parse_official_venue_json(
    content: bytes, *, venue: DiscoverVenue, year: int, base_url: str,
) -> list[DiscoverPaperItem]:
    payload = json.loads(content)
    rows = payload.get("results") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise ValueError("Official conference JSON has no results array")
    items: list[DiscoverPaperItem] = []
    seen: set[str] = set()
    classified = [
        (tier, row, _official_paper_url(row.get("paper_url")), _official_paper_url(row.get("paper_pdf_url")))
        for row in rows if isinstance(row, dict) and (tier := _official_venue_tier(row))
    ]
    # Prefer rows with a real paper link when a presentation appears in multiple sessions.
    classified.sort(key=lambda entry: (
        _VENUE_TIER_RANK[entry[0]], not (entry[2] or entry[3]), not (entry[2] and entry[3]),
    ))
    links_by_title: dict[str, dict[str, str]] = {}
    for _, row, paper_url, pdf_url in classified:
        virtual_url = None
        raw_virtual = row.get("virtualsite_url")
        raw_virtual = raw_virtual.strip() if isinstance(raw_virtual, str) else ""
        if raw_virtual and not _CONTROL_OR_SPACE_RE.search(raw_virtual):
            with suppress(ValueError):
                virtual_url = official_virtual_url(urljoin(base_url, raw_virtual))
        title = _clean_text(row.get("name") or row.get("title"), max_chars=512)
        links = links_by_title.setdefault(normalize_title(title) or title.casefold(), {})
        for field, url in (
            ("paper", paper_url), ("pdf", pdf_url), ("virtual", virtual_url), ("code", _official_code_url(row.get("url"))),
        ):
            if url:
                links.setdefault(field, url)

    for tier, row, paper_url, pdf_url in classified:
        title = _clean_text(row.get("name") or row.get("title"), max_chars=512)
        if not title:
            continue
        authors = row.get("authors")
        authors = authors if isinstance(authors, list) else []
        names = [
            name for author in authors[:12]
            if (name := _clean_text(
                author.get("fullname") or author.get("name") if isinstance(author, dict) else author,
                max_chars=120,
            ))
        ]
        if not names and not (paper_url or pdf_url):
            continue  # A virtual schedule URL alone is not evidence of a paper.
        title_key = normalize_title(title) or title.casefold()
        links = links_by_title[title_key]
        paper_url, pdf_url = paper_url or links.get("paper"), pdf_url or links.get("pdf")
        virtual_url, code_url = links.get("virtual"), links.get("code")
        arxiv_id = extract_arxiv_id_from_any(paper_url) or extract_arxiv_id_from_any(pdf_url)
        openreview = parse_openreview_id(paper_url or "") or parse_openreview_id(pdf_url or "")
        openreview_id = openreview[0] if openreview else None
        if not pdf_url and openreview_id:
            pdf_url = f"https://openreview.net/pdf?id={quote(openreview_id, safe='')}"
        if not pdf_url and arxiv_id:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        paper_url = paper_url or pdf_url
        key = make_canonical_key(
            arxiv_id=arxiv_id, openreview_id=openreview_id, doi=parse_doi(paper_url or ""), title=title,
        )
        if key in seen or title_key in seen:
            continue  # Virtual programs can list the same oral in both sessions.
        seen.update((key, title_key))
        org = _clean_text(
            authors[0].get("institution") if authors and isinstance(authors[0], dict) else None,
            max_chars=100,
        )
        topics = _clean_text(row.get("topic")).split("->")
        keywords = row.get("keywords")
        if isinstance(keywords, list):
            topics.extend(keywords)
        items.append(DiscoverPaperItem(
            canonical_key=key, title=title, arxiv_id=arxiv_id, authors=names, primary_org=org or None,
            abstract=_clean_text(row.get("abstract"), max_chars=8000),
            published_at=f"{year}-01-01", year=year, topics=_clean_topics(topics),
            venue_label=f"{venue} {year} · {tier.capitalize()}", venue_tier=tier,
            paper_url=paper_url or virtual_url, pdf_url=pdf_url, code_url=code_url,
            github_url=code_url if code_url and urlparse(code_url).hostname == "github.com" else None,
            sources=[DiscoverSourceBadge(
                source="venue", label=f"{venue} {year} {tier.capitalize()}", url=virtual_url or paper_url,
            )],
        ))
    return items


def _merge_venue_programs(
    indexed: list[DiscoverPaperItem], official: list[DiscoverPaperItem],
) -> list[DiscoverPaperItem]:
    items = list(indexed)
    by_key = {item.canonical_key.casefold(): item for item in items}
    by_title = {normalize_title(item.title) or item.title.casefold(): item for item in items}
    for row in official:
        key = row.canonical_key.casefold()
        title = normalize_title(row.title) or row.title.casefold()
        item = by_key.get(key) or by_title.get(title)
        if item is None:
            items.append(row)
            by_key[key] = by_title[title] = row
            continue
        if not item.abstract.strip():
            item.abstract = row.abstract
        item.primary_org = item.primary_org or row.primary_org
        item.pdf_url = item.pdf_url or row.pdf_url
        item.code_url = item.code_url or row.code_url
        item.github_url = item.github_url or row.github_url
        item.paper_url = item.paper_url or row.paper_url
        badge, official_badge = item.sources[0], row.sources[0]
        if not badge.url or official_virtual_url(official_badge.url):
            badge.url = official_badge.url
        if _VENUE_TIER_RANK[row.venue_tier] < _VENUE_TIER_RANK[item.venue_tier]:
            item.venue_tier = row.venue_tier
            item.venue_label = row.venue_label
            badge.label = official_badge.label
    items.sort(key=lambda item: _VENUE_TIER_RANK[item.venue_tier])
    return items


async def fetch_venue_papers(
    venue: DiscoverVenue,
    year: int,
    *,
    client: httpx.AsyncClient | None = None,
    resolver: ResolverFn | None = None,
) -> list[DiscoverPaperItem]:
    """Prefer the full indexed program and use official data to fill coverage gaps."""
    year = int(year)
    owns_client = client is None
    active_client = client or httpx.AsyncClient(follow_redirects=False)
    try:
        if venue in _OPENALEX_VENUE_SOURCES:
            items = await _fetch_venue_openalex_fallback(venue, year, client=active_client, resolver=resolver)
        else:
            try:
                items = await _fetch_papers_cool_all(venue, year, client=active_client, resolver=resolver)
            except Exception as exc:
                logger.info("papers.cool failed for %s.%s: %s", venue, year, exc)
                items = []
            official_url = _OFFICIAL_VENUE_JSON.get(venue)
            if official_url and (len(items) < 500 or not any(item.venue_tier for item in items)):
                try:
                    res = await safe_fetch(
                        official_url.format(year=year), client=active_client, resolver=resolver,
                        max_bytes=OFFICIAL_VENUE_JSON_MAX_BYTES, timeout=20.0, max_redirects=0,
                    )
                    if res.status_code != 200:
                        raise RuntimeError(f"Official conference program returned HTTP {res.status_code}")
                    official_items = await asyncio.to_thread(
                        _parse_official_venue_json, res.content, venue=venue, year=year, base_url=res.url,
                    )
                    items = _merge_venue_programs(items, official_items) if items else official_items
                except Exception as exc:
                    logger.info("Official conference program failed for %s.%s: %s", venue, year, exc)
    finally:
        if owns_client:
            await active_client.aclose()
    if not items:
        raise RuntimeError(f"No verified program available for {venue} {year}")
    return items


# ---------------------------------------------------------------------------
# 4. Community Paper Stories
# ---------------------------------------------------------------------------


def _is_hn_academic_paper_url(url: str) -> bool:
    if not sanitize_external_url(url):
        return False
    parsed = urlparse(url)
    host = parsed.hostname or ""
    if host in _ARXIV_PAPER_HOSTS or host.endswith(".arxiv.org"):
        return host in _ARXIV_PAPER_HOSTS and parse_arxiv_url(url) is not None
    if host in {"openreview.net", "www.openreview.net"}:
        return parse_openreview_id(url) is not None
    if host in {"huggingface.co", "www.huggingface.co", "alphaxiv.org", "www.alphaxiv.org"}:
        return extract_arxiv_id_from_any(url) is not None
    return (
        parse_doi(url) is not None
        or parsed.path.lower().endswith(".pdf")
        or is_known_proceedings_paper_url(url)
        or (host in {"www.nature.com", "nature.com"} and bool(re.fullmatch(r"/articles/s[\w-]+", parsed.path)))
        or (host.removeprefix("www.") in {"science.org", "dl.acm.org"} and "/doi/" in parsed.path
            and re.search(r"/10\.\d{4,9}/[^/]+", parsed.path) is not None)
    )


def _linked_paper(
    *,
    url: str,
    title: str,
    posted: datetime,
    badge: DiscoverSourceBadge,
    abstract: str = "",
) -> DiscoverPaperItem:
    arxiv_id = extract_arxiv_id_from_any(url)
    openreview = parse_openreview_id(url)
    openreview_id = openreview[0] if openreview else None
    pdf_url = None
    if arxiv_id:
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    elif openreview_id:
        pdf_url = f"https://openreview.net/pdf?id={quote(openreview_id, safe='')}"
    elif urlparse(url).path.lower().endswith(".pdf"):
        pdf_url = url
    return DiscoverPaperItem(
        canonical_key=make_canonical_key(
            arxiv_id=arxiv_id, openreview_id=openreview_id, doi=parse_doi(url), title=title,
        ),
        title=title, arxiv_id=arxiv_id, abstract=abstract,
        published_at=posted.isoformat(timespec="seconds"),
        year=(infer_year_from_arxiv_id(arxiv_id) if arxiv_id else None) or posted.year,
        paper_url=f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else url,
        pdf_url=pdf_url, sources=[badge],
    )


async def _fetch_hn_firebase(
    client: httpx.AsyncClient, resolver: ResolverFn | None,
) -> list[Any]:
    base = "https://hacker-news.firebaseio.com/v0"
    raw_ids = await _fetch_json(f"{base}/topstories.json", client=client, resolver=resolver, timeout=8.0)
    if not isinstance(raw_ids, list):
        raise ValueError("Invalid Hacker News topstories response")
    sem = asyncio.Semaphore(HN_CONCURRENCY)

    async def _story(sid: int) -> Any:
        async with sem, asyncio.timeout(6.0):
            res = await safe_fetch(
                f"{base}/item/{sid}.json", client=client, resolver=resolver,
                timeout=6.0, max_bytes=HN_ITEM_MAX_BYTES,
            )
            return json.loads(res.content) if res.status_code == 200 else None

    return await asyncio.gather(*(
        _story(sid) for sid in raw_ids[:HN_TOP_SCAN_LIMIT] if type(sid) is int
    ), return_exceptions=True)


def _hn_story_items(stories: list[Any], cutoff: datetime) -> list[DiscoverPaperItem]:
    candidates: list[tuple[int, DiscoverPaperItem]] = []
    for story in stories:
        if not isinstance(story, dict) or story.get("deleted") or story.get("dead"):
            continue
        url = sanitize_external_url(story.get("url"))
        title = _clean_text(story.get("title"), max_chars=512)
        story_id = _parse_int(story.get("objectID") or story.get("id"))
        epoch = _parse_int(story.get("created_at_i") or story.get("time"))
        if not url or not title or not story_id or not epoch or not _is_hn_academic_paper_url(url):
            continue
        try:
            posted = datetime.fromtimestamp(epoch, tz=UTC)
        except (OverflowError, OSError, ValueError):
            continue
        if posted < cutoff:
            continue
        points = _parse_int(story.get("points") if "points" in story else story.get("score")) or 0
        comments = _parse_int(story.get("num_comments") if "num_comments" in story else story.get("descendants"))
        candidates.append((story_id, _linked_paper(
            url=url, title=title, posted=posted,
            badge=DiscoverSourceBadge(
                source="hn", label=f"HN {format_compact_count(points)}", score=points, comments=comments,
                url=f"https://news.ycombinator.com/item?id={story_id}",
            ),
        )))

    seen_ids: set[int] = set()
    items: dict[str, DiscoverPaperItem] = {}
    for story_id, item in sorted(
        candidates, key=lambda pair: (pair[1].sources[0].score or 0, pair[1].published_at or ""), reverse=True,
    ):
        if story_id not in seen_ids:
            seen_ids.add(story_id)
            items.setdefault(item.canonical_key, item)
    return list(items.values())


async def fetch_hn_papers(
    window: _SourceWindow = "7d",
    *,
    client: httpx.AsyncClient | None = None,
    resolver: ResolverFn | None = None,
) -> list[DiscoverPaperItem]:
    """Search Hacker News by academic URL, falling back only if every Algolia query fails."""
    now = datetime.now(UTC)
    cutoff = _window_start(window, now)
    owns_client = client is None
    active_client = client or httpx.AsyncClient(limits=httpx.Limits(max_connections=HN_CONCURRENCY))

    async def _search(domain: str, since: datetime) -> list[Any]:
        params = urlencode({
            "query": domain, "restrictSearchableAttributes": "url", "tags": "story",
            "numericFilters": f"created_at_i>{int(since.timestamp())}", "hitsPerPage": 40,
        })
        data = await _fetch_json(
            f"https://hn.algolia.com/api/v1/search?{params}", client=active_client,
            resolver=resolver, timeout=6.0,
        )
        if not isinstance(data, dict) or not isinstance(data.get("hits"), list):
            raise ValueError("Invalid HN Algolia response")
        return data["hits"]

    async def _algolia(since: datetime) -> list[Any] | None:
        batches = await asyncio.gather(*(
            _search(domain, since) for domain in ("arxiv.org", "alphaxiv.org", "openreview.net", "huggingface.co/papers")
        ), return_exceptions=True)
        successes = [batch for batch in batches if isinstance(batch, list)]
        return [story for batch in successes for story in batch] if successes else None

    try:
        stories = await _algolia(cutoff)
        if stories is None:
            stories = await _fetch_hn_firebase(active_client, resolver)
            wider_cutoff = _window_start("3d", now)
            items = _hn_story_items(stories, cutoff)
            return _hn_story_items(stories, wider_cutoff) if window == "1d" and len(items) < 5 else items

        items = _hn_story_items(stories, cutoff)
        if window == "1d" and len(items) < 5:
            wider_cutoff = _window_start("3d", now)
            wider = await _algolia(wider_cutoff)
            if wider is not None:
                return _hn_story_items(stories + wider, wider_cutoff)
        return items
    finally:
        if owns_client:
            await active_client.aclose()


# ---------------------------------------------------------------------------
# 5. GitHub Repositories
# ---------------------------------------------------------------------------


_ARXIV_ID_TEXT = r"(?P<id>\d{4}\.\d{4,5})(?:v\d+)?(?![\w\d])"
_ARXIV_MENTION_RE = re.compile(
    r"(?<![\w.-])(?:arxiv\s*:\s*|10\.48550/arxiv\."
    r"|(?:(?:www|export|browse)\.)?arxiv\.org/(?:abs|pdf|html)/"
    r"|(?:ar5iv\.org|ar5iv\.labs\.arxiv\.org)/html/"
    r"|(?:www\.)?alphaxiv\.org/(?:abs|pdf|overview)/"
    r"|(?:www\.)?huggingface\.co/papers/|tldr\.takara\.ai/p/)" + _ARXIV_ID_TEXT,
    re.IGNORECASE,
)
_BARE_ARXIV_RE = re.compile(r"(?<![\w./-])" + _ARXIV_ID_TEXT, re.IGNORECASE)
_GITHUB_SEGMENT_RE = re.compile(r"[A-Za-z0-9._-]+")
_GITHUB_NON_PAPER_RE = re.compile(
    r"(?<![a-z0-9])(?:awesome|survey|paper[-_ ]list|reading[-_ ]list|curated|daily|"
    r"zotero|bibtex|paperscroll|latex)(?![a-z0-9])|(?:^|[^a-z0-9])mcp-",
    re.IGNORECASE,
)


def _arxiv_ids(text: str, *, bare: bool = False) -> list[str]:
    matches = _ARXIV_MENTION_RE.finditer(text)
    ids = dict.fromkeys(m.group("id") for m in matches)
    if bare:
        ids.update(dict.fromkeys(m.group("id") for m in _BARE_ARXIV_RE.finditer(text)))
    return list(ids)


def _is_recent_arxiv(arxiv_id: str, reference: datetime, months: int) -> bool:
    year = infer_year_from_arxiv_id(arxiv_id)
    month = int(arxiv_id[2:4])
    if not year or not 1 <= month <= 12:
        return False
    age = 12 * (reference.year - year) + reference.month - month
    return -1 <= age <= months


async def fetch_github_papers(
    window: _SourceWindow = "7d",
    *,
    client: httpx.AsyncClient | None = None,
    resolver: ResolverFn | None = None,
) -> list[DiscoverPaperItem]:
    now = datetime.now(UTC)
    cutoff = _window_start(window, now)
    token = os.getenv("GITHUB_TOKEN", "").strip()
    headers = {"Authorization": f"Bearer {token}"} if token else None
    sem = asyncio.Semaphore(5)
    owns_client = client is None
    active_client = client or httpx.AsyncClient()

    async def _readme(owner: str, repo: str, branch: str) -> list[str]:
        if any(not _GITHUB_SEGMENT_RE.fullmatch(s) or s in {".", ".."} for s in (owner, repo)):
            return []
        if not branch or branch in {".", ".."}:
            return []
        base = f"https://raw.githubusercontent.com/{owner}/{repo}/{quote(branch, safe='')}"
        async with sem, asyncio.timeout(4.0):
            for filename in ("README.md", "readme.md"):
                res = await safe_fetch(
                    f"{base}/{filename}", client=active_client, resolver=resolver,
                    max_bytes=128 * 1024, timeout=4.0, max_redirects=0,
                )
                if res.status_code == 200:
                    return _arxiv_ids(res.content[:20_000].decode("utf-8", errors="replace")[:5000], bare=True)
                if res.status_code != 404:
                    break
        return []

    async def _search(since: datetime, *, before: datetime | None = None) -> list[DiscoverPaperItem]:
        params = urlencode({
            "q": f"arxiv in:description created:>={since.date()}",
            "sort": "stars", "order": "desc", "per_page": 30,
        })
        payload = await _fetch_json(
            f"https://api.github.com/search/repositories?{params}", client=active_client,
            resolver=resolver, timeout=6.0, headers=headers,
        )
        if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
            raise ValueError("Invalid GitHub repository search response")

        ready: list[tuple[dict[str, Any], datetime, str, str]] = []
        pending: list[tuple[dict[str, Any], datetime, str, str, str, str]] = []
        for repo in payload["items"][:30]:
            if not isinstance(repo, dict):
                continue
            name = _clean_text(repo.get("name"), max_chars=120)
            desc = _clean_text(repo.get("description"), max_chars=1000)
            posted = parse_timestamp(repo.get("created_at"))
            url = sanitize_external_url(repo.get("html_url"))
            if (
                not posted or posted < since or (before is not None and posted >= before)
                or not url or urlparse(url).hostname != "github.com"
                or not name or _GITHUB_NON_PAPER_RE.search(f"{name} {desc}")
            ):
                continue
            ids = _arxiv_ids(f"{desc} {repo.get('homepage') or ''}", bare=True)
            if len(ids) >= 4:
                continue
            if arxiv_id := next((i for i in ids if _is_recent_arxiv(i, now, 18)), None):
                ready.append((repo, posted, name, arxiv_id))
            elif len(pending) < 12:
                owner_obj = repo.get("owner")
                owner = owner_obj.get("login") if isinstance(owner_obj, dict) else None
                branch = repo.get("default_branch")
                if isinstance(owner, str) and isinstance(branch, str):
                    pending.append((repo, posted, name, owner, str(repo["name"]), branch))

        results = await asyncio.gather(*(
            _readme(owner, name, branch) for _, _, _, owner, name, branch in pending
        ), return_exceptions=True)
        for (repo, posted, name, *_), ids in zip(pending, results, strict=True):
            if isinstance(ids, list) and len(ids) < 4 and (
                arxiv_id := next((i for i in ids if _is_recent_arxiv(i, now, 18)), None)
            ):
                ready.append((repo, posted, name, arxiv_id))

        items = []
        for repo, posted, name, arxiv_id in ready:
            stars = _parse_int(repo.get("stargazers_count")) or 0
            url = repo["html_url"].strip()
            item = _linked_paper(
                url=f"https://arxiv.org/abs/{arxiv_id}", title=name, posted=posted,
                badge=DiscoverSourceBadge(
                    source="github", label=f"GitHub ★ {format_compact_count(stars)}", score=stars, url=url,
                ),
            )
            item.github_url, item.github_stars = url, stars
            items.append(item)
        return items

    try:
        items = await _search(cutoff)
        if window == "1d" and len(items) < 5:
            try:
                items += await _search(_window_start("3d", now), before=cutoff)
            except Exception:
                if not items:
                    raise
                logger.debug("GitHub 3-day fallback failed", exc_info=True)
        return items
    finally:
        if owns_client:
            await active_client.aclose()


# ---------------------------------------------------------------------------
# 6. Lab and Research Media Feeds
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _MediaFeed:
    name: str
    url: str
    tier: str


_MEDIA_ENTRIES_PER_FEED = 40
_MEDIA_FEEDS = (
    _MediaFeed("Google DeepMind", "https://deepmind.google/blog/rss.xml", "lab"),
    _MediaFeed("Google Research", "https://research.google/blog/rss/", "lab"),
    _MediaFeed("OpenAI", "https://openai.com/news/rss.xml", "lab"),
    _MediaFeed("HuggingFace Blog", "https://huggingface.co/blog/feed.xml", "lab"),
    _MediaFeed("BAIR Blog", "https://bair.berkeley.edu/blog/feed.xml", "lab"),
    _MediaFeed("Microsoft Research", "https://www.microsoft.com/en-us/research/feed/", "lab"),
    _MediaFeed("Meta AI Engineering", "https://engineering.fb.com/category/ai-research/feed/", "lab"),
    _MediaFeed("Takara Daily", "https://papers.takara.ai/api/feed", "media"),
    _MediaFeed("Ahead of AI", "https://magazine.sebastianraschka.com/feed", "media"),
    _MediaFeed("Interconnects", "https://www.interconnects.ai/feed", "media"),
    _MediaFeed("Import AI", "https://importai.substack.com/feed", "media"),
    _MediaFeed("Latent Space", "https://www.latent.space/feed", "media"),
    _MediaFeed("MIT Tech Review AI", "https://www.technologyreview.com/topic/artificial-intelligence/feed", "media"),
)
LAB_MEDIA_LABELS = frozenset(feed.name for feed in _MEDIA_FEEDS if feed.tier == "lab")


def media_base_strength(label: str, *, is_paper: bool) -> float:
    if label in LAB_MEDIA_LABELS:
        return 74.0 if is_paper else 60.0
    return 64.0 if is_paper else 54.0


@dataclass(slots=True)
class _MediaEntry:
    title: str
    url: str
    posted: datetime
    excerpt: str
    arxiv_ids: list[str]
    pdf_url: str | None


def _plain_html(fragment: str, *, max_chars: int) -> str:
    return _clean_text(BeautifulSoup(fragment, "lxml").get_text(" ", strip=True), max_chars=max_chars)


def _media_links(links: list[str], text: str, *, feed: _MediaFeed, now: datetime) -> tuple[list[str], str | None]:
    months = 18 if feed.tier == "lab" else 12
    ids = [
        arxiv_id for arxiv_id in _arxiv_ids(" ".join([*links, text]))
        if _is_recent_arxiv(arxiv_id, now, months)
    ]
    pdf = next((
        link for link in links
        if urlparse(link).path.lower().endswith(".pdf") and not extract_arxiv_id_from_any(link)
    ), None)
    return ids[:2], pdf


def _parse_media_feed(content: bytes, *, feed: _MediaFeed, now: datetime, base_url: str) -> list[_MediaEntry]:
    root = ET.fromstring(content)
    if root.tag not in {"rss", f"{{{_ATOM_NS['atom']}}}feed"}:
        raise ValueError("Expected an RSS or Atom feed")
    rows = root.findall("./channel/item") if root.tag == "rss" else root.findall("atom:entry", _ATOM_NS)
    entries = []
    for row in rows:
        fields: dict[str, list[ET.Element]] = {}
        for node in row:
            fields.setdefault(node.tag.rsplit("}", 1)[-1], []).append(node)

        def _text(*keys: str) -> str:
            for key in keys:
                for node in fields.get(key, []):
                    if text := "".join(node.itertext()).strip():
                        return text
            return ""

        title = _plain_html(_text("title"), max_chars=512)
        raw_link = next((
            (node.get("href") or node.text or "").strip()
            for node in fields.get("link", [])
            if node.get("rel", "alternate") == "alternate" and (node.get("href") or node.text)
        ), "")
        url = sanitize_external_url(urljoin(base_url, raw_link)) if raw_link else None
        date_text = _text("pubDate", "published", "updated", "date")
        posted = parse_timestamp(date_text)
        if not posted and date_text:
            try:
                posted = parsedate_to_datetime(date_text)
                if not posted.tzinfo:
                    posted = posted.replace(tzinfo=UTC)
            except (TypeError, ValueError, OverflowError):
                pass
        if not title or not url or not posted or posted < _window_start("30d", now):
            continue
        parts = urlsplit(url)
        url = urlunsplit(parts._replace(fragment=""))
        summary = _text("description", "summary", "content", "encoded")
        content_text = _text("encoded", "content")
        html = BeautifulSoup(f"{summary} {content_text}", "lxml")
        raw_links = [
            str(a["href"]) for a in html.find_all("a", href=True)
        ] + [
            node.get("href") or node.get("url") or ""
            for node in row.iter()
            if node.tag.rsplit("}", 1)[-1] in {"a", "enclosure", "link"}
            and (node.tag.rsplit("}", 1)[-1] != "link" or node.get("rel") == "enclosure")
        ]
        links = [url, *(
            safe for link in raw_links if link
            if (safe := sanitize_external_url(urljoin(url, link))) is not None
        )]
        excerpt = _plain_html(summary, max_chars=1500)
        ids, pdf = _media_links(links, html.get_text(" ", strip=True), feed=feed, now=now)
        entries.append(_MediaEntry(title, url, posted, excerpt, ids, pdf))
    return sorted(entries, key=lambda e: (e.posted, e.url), reverse=True)


def _media_entry_items(
    entry: _MediaEntry, feed: _MediaFeed, *, window: _SourceWindow, now: datetime,
) -> list[DiscoverPaperItem]:
    age_days = max(0.0, (now - entry.posted).total_seconds() / 86400)
    is_paper = bool(
        entry.arxiv_ids or entry.pdf_url
        or (_is_hn_academic_paper_url(entry.url) and not extract_arxiv_id_from_any(entry.url))
    )
    base = media_base_strength(feed.name, is_paper=is_paper)
    strength = base - 5 * (age_days / (age_days + int(window[:-1])))
    badge = DiscoverSourceBadge(source="media", label=feed.name, url=entry.url, score=round(strength, 2))
    if is_paper:
        urls = [f"https://arxiv.org/abs/{i}" for i in entry.arxiv_ids] or [entry.pdf_url or entry.url]
        items = [_linked_paper(
            url=url, title=entry.title, posted=entry.posted, badge=badge, abstract=entry.excerpt,
        ) for url in urls]
        for item in items:
            item.primary_org = feed.name
        return items
    return [DiscoverPaperItem(
        canonical_key=f"article:{hashlib.sha256(entry.url.encode()).hexdigest()[:16]}",
        item_kind="article", title=entry.title, abstract=entry.excerpt, primary_org=feed.name,
        published_at=entry.posted.isoformat(timespec="seconds"), year=entry.posted.year,
        paper_url=entry.url, sources=[badge],
    )]


def _filter_media_items(
    items: list[DiscoverPaperItem], window: _SourceWindow, now: datetime,
    *, allow_daily_fallback: bool = False,
) -> list[DiscoverPaperItem]:
    windows = ("1d", "3d") if window == "1d" and allow_daily_fallback else (window,)
    for candidate in windows:
        cutoff = _window_start(candidate, now)
        selected = [
            item for item in items
            if (posted := parse_timestamp(item.published_at)) is not None and cutoff <= posted <= now
        ]
        if selected:
            return selected
    return []


async def fetch_media_items(
    window: _SourceWindow = "7d",
    *,
    client: httpx.AsyncClient | None = None,
    resolver: ResolverFn | None = None,
) -> list[DiscoverPaperItem]:
    now = datetime.now(UTC)
    owns_client = client is None
    active_client = client or httpx.AsyncClient()
    sem = asyncio.Semaphore(6)

    async def _load(feed: _MediaFeed) -> list[_MediaEntry]:
        async with sem, asyncio.timeout(5.0):
            res = await safe_fetch(
                feed.url, client=active_client, resolver=resolver,
                max_bytes=DISCOVER_MAX_BYTES, timeout=5.0,
            )
            if res.status_code != 200:
                raise RuntimeError(f"{feed.name} returned HTTP {res.status_code}")
            return await asyncio.to_thread(_parse_media_feed, res.content, feed=feed, now=now, base_url=res.url)

    async def _check_deepmind(entry: _MediaEntry, feed: _MediaFeed) -> None:
        if urlparse(entry.url).hostname != "deepmind.google":
            return
        async with asyncio.timeout(4.5):
            res = await safe_fetch(
                entry.url, client=active_client, resolver=resolver,
                max_bytes=512 * 1024, timeout=4.5, max_redirects=0,
            )
        if res.status_code == 200:
            soup = BeautifulSoup(res.content, "lxml")
            body = soup.select_one("article, main") or soup
            links = [
                safe for a in body.find_all("a", href=True)
                if (safe := sanitize_external_url(urljoin(entry.url, str(a["href"])))) is not None
            ]
            entry.arxiv_ids, entry.pdf_url = _media_links(links, "", feed=feed, now=now)

    try:
        batches = await asyncio.gather(*(_load(feed) for feed in _MEDIA_FEEDS), return_exceptions=True)
        cutoff = _window_start(window, now)
        selected = [
            (feed, entry)
            for feed, batch in zip(_MEDIA_FEEDS, batches, strict=True)
            if isinstance(batch, list)
            for entry in batch[:_MEDIA_ENTRIES_PER_FEED] if cutoff <= entry.posted <= now
        ]
        if not selected and any(isinstance(batch, BaseException) for batch in batches):
            raise RuntimeError("No recent items available from lab and media feeds")
        deepmind = [
            (entry, feed) for feed, entry in selected
            if feed.name == "Google DeepMind" and not entry.arxiv_ids and not entry.pdf_url
        ]
        await asyncio.gather(*(_check_deepmind(*pair) for pair in deepmind[:2]), return_exceptions=True)
        items = [
            item for feed, entry in selected
            for item in _media_entry_items(entry, feed, window=window, now=now)
        ]
        return _filter_media_items(items, window, now)
    finally:
        if owns_client:
            await active_client.aclose()


# ---------------------------------------------------------------------------
# 7. Full-Web Search (Parallel arXiv API + OpenAlex)
# ---------------------------------------------------------------------------


def _parse_arxiv_search_xml(xml_bytes: bytes, *, strict: bool = False) -> list[DiscoverPaperItem]:
    items: list[DiscoverPaperItem] = []
    try:
        root = ET.fromstring(xml_bytes)
        if root.tag != f"{{{_ATOM_NS['atom']}}}feed":
            raise ET.ParseError("Expected an arXiv Atom feed")
    except ET.ParseError as exc:
        if strict:
            raise
        logger.warning("Failed to parse arXiv search Atom XML: %s", exc)
        return items

    for entry in root.findall("atom:entry", _ATOM_NS):
        entry_id = (entry.findtext("atom:id", default="", namespaces=_ATOM_NS) or "").strip()
        title = _clean_text(entry.findtext("atom:title", default="", namespaces=_ATOM_NS), max_chars=512)
        if not entry_id or not title or "/api/errors#" in entry_id or title.lower() == "error":
            continue

        parsed = parse_arxiv_url(entry_id)
        if not parsed:
            continue
        arxiv_id, _ = parsed
        abstract = _clean_text(
            entry.findtext("atom:summary", default="", namespaces=_ATOM_NS), max_chars=8000
        )

        authors: list[str] = []
        for author_el in entry.findall("atom:author", _ATOM_NS):
            name = _clean_text(
                author_el.findtext("atom:name", default="", namespaces=_ATOM_NS), max_chars=120
            )
            if name:
                authors.append(name)
            if len(authors) >= 12:
                break

        published_at = _clean_text(
            entry.findtext("atom:published", default="", namespaces=_ATOM_NS), max_chars=64
        ) or None
        year = _parse_year_from_iso(published_at) or infer_year_from_arxiv_id(arxiv_id)

        raw_cats: list[str] = []
        for cat_el in entry.findall("atom:category", _ATOM_NS):
            term = (cat_el.attrib.get("term") or "").strip()
            if term:
                raw_cats.append(term)
        topics = _clean_topics(raw_cats)

        paper_url = sanitize_external_url(f"https://arxiv.org/abs/{arxiv_id}")
        pdf_url = sanitize_external_url(f"https://arxiv.org/pdf/{arxiv_id}.pdf")
        canonical_key = make_canonical_key(arxiv_id=arxiv_id, title=title)

        badge = DiscoverSourceBadge(
            source="arxiv",
            label="arXiv",
            url=paper_url,
            score=None,
        )

        items.append(
            DiscoverPaperItem(
                canonical_key=canonical_key,
                arxiv_id=arxiv_id,
                title=title,
                abstract=abstract,
                authors=authors,
                published_at=published_at,
                year=year,
                topics=topics,
                pdf_url=pdf_url,
                paper_url=paper_url,
                sources=[badge],
            )
        )
    return items


async def _search_arxiv(
    query: str,
    *,
    max_results: int = 25,
    client: httpx.AsyncClient | None = None,
    resolver: ResolverFn | None = None,
    rate_limiter: Any = None,
) -> list[DiscoverPaperItem]:
    cleaned = query.strip()
    arxiv_direct = extract_arxiv_id_from_any(cleaned)
    if arxiv_direct:
        url = f"https://export.arxiv.org/api/query?id_list={quote(arxiv_direct, safe='/')}"
    else:
        q_clean = re.sub(r'["()]+', " ", cleaned)
        q_clean = " ".join(q_clean.split())[:200]
        url = (
            "https://export.arxiv.org/api/query"
            f"?search_query=all:{quote(q_clean)}"
            f"&start=0&max_results={max(1, min(max_results, 30))}"
        )

    res = await rate_limited_safe_fetch(
        url,
        client=client,
        max_bytes=DISCOVER_MAX_BYTES,
        timeout=12.0,
        resolver=resolver,
        rate_limiter=rate_limiter,
    )
    if res.status_code != 200:
        raise RuntimeError(f"arXiv search returned HTTP {res.status_code}")
    return _parse_arxiv_search_xml(res.content)


async def _search_openalex(
    query: str,
    *,
    max_results: int = 25,
    client: httpx.AsyncClient | None = None,
    resolver: ResolverFn | None = None,
) -> list[DiscoverPaperItem]:
    cleaned = " ".join(query.strip().split())[:200]
    url = (
        "https://api.openalex.org/works"
        f"?search={quote(cleaned)}"
        "&filter=type:article|preprint|conference-paper"
        f"&per-page={max(1, min(max_results, 30))}"
    )
    res = await safe_fetch(
        url,
        client=client,
        max_bytes=DISCOVER_MAX_BYTES,
        timeout=10.0,
        headers={"Accept": "application/json"},
        resolver=resolver,
    )
    if res.status_code != 200:
        raise RuntimeError(f"OpenAlex search returned HTTP {res.status_code}")
    payload = json.loads(res.content.decode("utf-8", errors="replace"))
    results = payload.get("results") if isinstance(payload, dict) else []
    if not isinstance(results, list):
        return []
    items: list[DiscoverPaperItem] = []
    for work in results:
        if isinstance(work, dict):
            item = _parse_openalex_work(work, badge_source="openalex")
            if item is not None:
                items.append(item)
    return items


async def search_discover_papers(
    query: str,
    *,
    limit: int = 25,
    client: httpx.AsyncClient | None = None,
    resolver: ResolverFn | None = None,
    rate_limiter: Any = None,
) -> tuple[list[DiscoverPaperItem], list[DiscoverSourceWarning]]:
    """Query arXiv API and OpenAlex in parallel, degrading cleanly if one upstream fails."""
    results = await asyncio.gather(
        _search_arxiv(
            query,
            max_results=limit,
            client=client,
            resolver=resolver,
            rate_limiter=rate_limiter,
        ),
        _search_openalex(
            query,
            max_results=limit,
            client=client,
            resolver=resolver,
        ),
        return_exceptions=True,
    )

    items: list[DiscoverPaperItem] = []
    warnings: list[DiscoverSourceWarning] = []

    arxiv_res, openalex_res = results
    if isinstance(arxiv_res, BaseException):
        if isinstance(arxiv_res, asyncio.CancelledError):
            raise arxiv_res
        logger.warning("Discover arXiv search failed: %s", arxiv_res)
        warnings.append(
            DiscoverSourceWarning(source="arxiv", message=f"arXiv 检索暂时不可用：{arxiv_res}")
        )
    else:
        items.extend(arxiv_res)

    if isinstance(openalex_res, BaseException):
        if isinstance(openalex_res, asyncio.CancelledError):
            raise openalex_res
        logger.warning("Discover OpenAlex search failed: %s", openalex_res)
        warnings.append(
            DiscoverSourceWarning(
                source="openalex", message=f"OpenAlex 检索暂时不可用：{openalex_res}"
            )
        )
    else:
        items.extend(openalex_res)

    return items, warnings
