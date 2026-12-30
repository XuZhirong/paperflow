"""Resolve bibliography entries against public indexes and the current paper library."""

from __future__ import annotations

import asyncio
import html
import json
import re
import time
from calendar import month_abbr, month_name
from collections import OrderedDict
from dataclasses import dataclass
from difflib import SequenceMatcher
from ipaddress import ip_address
from typing import Any, Literal
from urllib.parse import quote, unquote, urlsplit

import httpx

from ..db import Database
from ..schemas import PaperSummary, ReferenceResolveRequest, ReferenceResolveResponse
from ..security import _LOCAL_HOST_SUFFIXES, is_ip_public, safe_fetch
from .fetcher import rate_limited_safe_fetch
from .resolver import (
    _parse_arxiv_atom_feed,
    normalize_title,
    parse_arxiv_id,
    parse_arxiv_url,
    parse_doi,
    parse_openreview_id,
)

_ARXIV_API = "https://export.arxiv.org/api/query"
_OPENALEX_API = "https://api.openalex.org/works"
_CROSSREF_API = "https://api.crossref.org/works"
_ARXIV_DOI_PREFIX = "10.48550/arxiv."
_DOI_HOSTS = {"doi.org", "dx.doi.org", "www.doi.org"}
_YEAR = re.compile(r"(?<![0-9])[0-9]{4}(?![0-9])")
_RAW_YEAR = r"(?:18|19|20|21)\d{2}"
_RAW_DATE = re.compile(rf"\(({_RAW_YEAR})[a-z]?\)|(?<![\w.])({_RAW_YEAR})[a-z]?(?!\w)", re.I)
_AUTHOR_YEAR = re.compile(rf"^(.+?)\s*\(({_RAW_YEAR})[a-z]?\)[.,]?\s*", re.I)
_RAW_URL = re.compile(r"""https?://[^\s<>"'\u201c\u201d\u3002\uff0c\uff1b\u300b]+""", re.I)
_RAW_DOI = re.compile(r"""\b(?:doi\s*:\s*)?10\.\d{4,9}/[^\s<>"'\u201c\u201d\u3002\uff0c\uff1b\u300b]+""", re.I)
_RAW_ARXIV = re.compile(
    r"\b(?:CoRR[,\s]+abs/|arXiv(?:\s+(?:preprint|e-prints))?[\s,:\u2013-]+"
    r"(?:pages?\s+)?(?:arXiv[\s:\u2013-]+)?)"
    r"((?:\d{4}\.\d{4,5}|[a-z][\w.-]*/\d{7})(?:v\d+)?)\b", re.I,
)
_MONTH = "|".join(re.escape(name) for name in (*month_name[1:], *month_abbr[1:]))
_TITLE_DATE_TAIL = re.compile(
    rf",\s*(?:(?:{_MONTH})\.?\s+\d{{1,2}},?\s+)?{_RAW_YEAR}[a-z]?(?=$|[.!?](?:\s|$))", re.I,
)
_REFERENCE_LINK = re.compile(
    rf"(?P<url>{_RAW_URL.pattern})|(?P<doi>{_RAW_DOI.pattern})|(?P<arxiv>{_RAW_ARXIV.pattern})", re.I,
)
_CJK_TITLE = re.compile(r"[\u4e00-\u9fff]")
_METADATA_LEAD = re.compile(r"^(?:in\s|arxiv\b|proc\.?\s|proceedings\b|journal\b|conference\b)", re.I)
_UNSAFE_URL_CHARS = re.compile(r"[\s\\\x00-\x1f\x7f\ud800-\udfff]")
_STOP_WORDS = frozenset({"a", "an", "the", "of", "for", "in", "on", "to", "with", "via", "by", "and", "or", "from", "using"})
_MAX_RESULTS = 5
_CACHE_SIZE = 512
_CACHE_TTL_SEC = 600
_MAX_RESPONSE_BYTES = 1024 * 1024


def _is_paper_landing_url(url: str | None) -> bool:
    """Only allow landing URLs that directly resolve to an academic paper PDF (e.g., OpenReview forum)."""
    return bool(url and _is_ingestible_url(url) and parse_openreview_id(url))

type _RemoteSource = Literal["arxiv", "openalex", "crossref"]
type _Source = Literal["parsed", "library", "arxiv", "openalex", "crossref", "none"]
type _CacheKey = tuple[str | None, str]


@dataclass(frozen=True, slots=True)
class _Links:
    arxiv_id: str | None = None
    doi: str | None = None
    pdf_url: str | None = None
    landing_url: str | None = None

    def fill(self, other: _Links) -> _Links:
        return _Links(
            self.arxiv_id or other.arxiv_id,
            self.doi or other.doi,
            self.pdf_url or other.pdf_url,
            self.landing_url or other.landing_url,
        )


@dataclass(frozen=True, slots=True)
class _Reference:
    title: str
    surname: str
    year: int | None
    links: _Links


# Cache source candidates, not decisions: author evidence and local records can change.
_remote_cache: OrderedDict[_CacheKey, tuple[float, dict[_RemoteSource, tuple[_Reference, ...]]]] = OrderedDict()


def _is_ingestible_url(url: str | None) -> bool:
    # Ingestion accepts general HTTP(S) links and checks DNS/redirects when fetching.
    if not url or _UNSAFE_URL_CHARS.search(url):
        return False
    try:
        parsed = urlsplit(url)
        host = (parsed.hostname or "").rstrip(".")
        port = parsed.port
    except ValueError:
        return False
    if (
        parsed.scheme not in {"http", "https"}
        or not host
        or parsed.username is not None
        or port == 0
        or host in {"localhost", "ip6-localhost", "ip6-loopback"}
        or host.endswith(_LOCAL_HOST_SUFFIXES)
    ):
        return False
    try:
        ip_address(host)
    except ValueError:
        return True
    return is_ip_public(host)


def _http_url(value: object) -> str | None:
    url = value.strip() if isinstance(value, str) else None
    if not url or not _is_ingestible_url(url):
        return None
    if _is_doi_host(urlsplit(url).hostname) and not _doi(url):
        return None
    return url


def _is_doi_host(host: str | None) -> bool:
    return (host or "").rstrip(".") in _DOI_HOSTS


def _doi(value: object) -> str | None:
    if not isinstance(value, str) or len(value) > 2048:
        return None
    raw = value.strip()
    if raw.lower().startswith(("http://", "https://")):
        if not _is_ingestible_url(raw) or not _is_doi_host((url := urlsplit(raw)).hostname):
            return None
        raw = url.path.lstrip("/")
    raw = re.sub(r"^doi\s*:\s*", "", raw, flags=re.I)
    decoded = doi = unquote(raw)
    while True:
        if _UNSAFE_URL_CHARS.search(decoded) or {".", ".."}.intersection(decoded.split("/")):
            return None
        expanded = unquote(decoded)
        if expanded == decoded:
            return parse_doi(doi)
        decoded = expanded


def _arxiv_from_doi(doi: str | None) -> str | None:
    if doi and doi.lower().startswith(_ARXIV_DOI_PREFIX):
        parsed = parse_arxiv_id(doi[len(_ARXIV_DOI_PREFIX):])
        return parsed[0] if parsed else None
    return None


def _arxiv(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    url = _http_url(value)
    parsed = parse_arxiv_id(value) or (parse_arxiv_url(url) if url else None)
    return parsed[0] if parsed else _arxiv_from_doi(_doi(value))


def _pdf_link(url: str | None) -> str | None:
    if not url:
        return None
    path = urlsplit(url).path.lower()
    openreview = parse_openreview_id(url)
    if path.endswith(".pdf") or "/pdf/" in path or (openreview and openreview[1]):
        return url
    return None


def _links_from_fields(arxiv_id: str | None, doi: str | None, url: str | None) -> _Links:
    url = _http_url(url)
    url_arxiv = _arxiv(url)
    url_doi = _doi(url)
    doi = _doi(doi) or url_doi
    pdf = _pdf_link(url)
    return _Links(
        _arxiv(arxiv_id) or url_arxiv or _arxiv_from_doi(doi),
        doi,
        pdf,
        url if not (pdf or url_arxiv or url_doi) else None,
    )


def _title(value: object) -> str:
    return normalize_title(value) if isinstance(value, str) and len(value) <= 1024 else ""


def _surname(value: object) -> str:
    if not isinstance(value, str):
        return ""
    first = re.split(r"[,;&]|\band\b|\bet\s+al\b", value, maxsplit=1, flags=re.IGNORECASE)[0]
    words = normalize_title(first).split()
    while len(words) > 1 and len(words[-1]) == 1:
        words.pop()
    return words[-1] if words else ""


def _year(value: object) -> int | None:
    match = _YEAR.search(str(value))
    return int(match[0]) if match else None


def _trim_link_closers(value: str) -> str:
    for left, right in (("(", ")"), ("[", "]")):
        while value.endswith(right) and value.count(right) > value.count(left):
            value = value[:-1]
    return value


def linkify_reference_text(text: str) -> str:
    """Escape a bibliography entry and link only validated HTTP(S) destinations."""
    parts: list[str] = []
    offset = 0
    for match in _REFERENCE_LINK.finditer(text):
        parts.append(html.escape(text[offset:match.start()]))
        label = _trim_link_closers(match[0].rstrip(".,;"))
        url = None
        if match["url"]:
            url = _http_url(label)
        elif match["doi"] and (doi := _doi(label)):
            url = f"https://doi.org/{quote(doi, safe='/')}"
        elif (raw_id := _RAW_ARXIV.fullmatch(label)) and (arxiv_id := _arxiv(raw_id[1])):
            url = f"https://arxiv.org/abs/{arxiv_id}"
        escaped = html.escape(label)
        parts.append(f'<a href="{html.escape(url, quote=True)}">{escaped}</a>' if url else escaped)
        parts.append(html.escape(match[0][len(label):]))
        offset = match.end()
    parts.append(html.escape(text[offset:]))
    return "".join(parts)


_DOTTED_INITIALS = r"(?:[^\W\d_]\.)+(?:[‐‑-](?:[^\W\d_]\.)+)*"
_NAME_TOKEN = re.compile(rf"(?:{_DOTTED_INITIALS}|al\.|[^\W_]+(?:(?:[.'’‐‑-]|\.[‐‑-])[^\W_]+)*)")
_NAME_PARTICLES = {"al", "bin", "da", "de", "del", "der", "di", "dos", "du", "la", "le", "van", "von"}


def _looks_like_authors(value: str) -> bool:
    value = re.sub(r"\bet\s+al\.?$", "", value.strip(), flags=re.I).strip(" ,;，；")
    names = re.split(r"[,;，、]\s*(?:and\b|&)\s*|[,;，、]|\s+(?:and|&)\s+", value, flags=re.I)
    return all(
        1 <= len(words := name.split()) <= 8
        and any(ch.isupper() or _CJK_TITLE.fullmatch(ch) for ch in name)
        and all(
            _NAME_TOKEN.fullmatch(word) and (
                word[0].isupper() or word.rstrip(".") in _NAME_PARTICLES or _CJK_TITLE.fullmatch(word[0])
                or (any(ch.isdigit() for ch in word) and any(ch.isupper() for ch in word))
            )
            for word in words
        )
        for name in names
    )


def _reference_from_text(raw: str) -> _Reference:
    text = re.sub(r"^\s*\[\d+[a-z]?\]\s*", "", raw[:16_384], flags=re.I)
    links = _links_from_fields(_arxiv(text), None, None)

    def take_url(match: re.Match[str]) -> str:
        nonlocal links
        url = _trim_link_closers(match[0].rstrip(",;"))
        if _http_url(url):
            doi_host = _is_doi_host(urlsplit(url).hostname)
            links = links.fill(_links_from_fields(None, None, url if doi_host else url.rstrip(".")))
        return " "

    def take_doi(match: re.Match[str]) -> str:
        nonlocal links
        links = links.fill(_links_from_fields(None, _trim_link_closers(match[0].rstrip(",;")), None))
        return " "

    text = _RAW_DOI.sub(take_doi, _RAW_URL.sub(take_url, text))
    if arxiv := _RAW_ARXIV.search(text):
        links = links.fill(_links_from_fields(arxiv[1], None, None))
    text = " ".join(_RAW_ARXIV.sub(" ", text).split()).strip(" ,;.")

    date = list(_RAW_DATE.finditer(text))
    year = int(date[-1][1] or date[-1][2]) if date else None
    authors = ""
    if (author_year := _AUTHOR_YEAR.match(text)) and _looks_like_authors(author_year[1]):
        authors, year = author_year[1], int(author_year[2])
        text = text[author_year.end():]
    elif date and not _TITLE_DATE_TAIL.search(text):
        text = text[:date[-1].start()] + text[date[-1].end():]
    text = _TITLE_DATE_TAIL.sub("", text).strip(" .,;，。；")
    quoted = re.search(r'["“《]([^"”》]+)["”》]', text)
    if quoted and (not (lead := text[:quoted.start()].strip(" .,;，。；")) or _looks_like_authors(lead)):
        return _Reference(_title(quoted[1]), _surname(authors or lead), year, links)

    # Periods after initials are part of a name, not a bibliography separator.
    parts = re.split(r"(?<!\b[A-Za-z])[.!?]\s+|[。！？]\s*", text, maxsplit=2)
    if len(parts) > 1 and _looks_like_authors(parts[0]) and not _METADATA_LEAD.match(parts[1]):
        # For a natbib label, require evidence that the next sentence really is a name list.
        author_list = parts[0]
        if not authors or (
            re.search(r"[,;，、]|\s(?:and|&)\s|\b[A-Z]\.", author_list)
            and _surname(author_list) == _surname(authors)
        ):
            authors, parts = author_list, parts[1:]
    title = parts[0].strip(" ,;")
    return _Reference("" if _METADATA_LEAD.match(title) else _title(title[:1024]), _surname(authors), year, links)


def _is_chinese_title(title: str) -> bool:
    return len(title.replace(" ", "")) >= 4 and bool(_CJK_TITLE.search(title))


def _doi_key(doi: str | None) -> str | None:
    return doi.casefold() if doi else None


def _same_doi(left: _Links, right: _Links) -> bool:
    return left.doi is not None and _doi_key(left.doi) == _doi_key(right.doi)


def _conflicting_ids(left: _Links, right: _Links) -> bool:
    if left.arxiv_id and right.arxiv_id and left.arxiv_id != right.arxiv_id:
        return True
    # The arXiv deposit and the published version may carry different DOIs.
    if left.doi and right.doi and not _same_doi(left, right):
        return bool(_arxiv_from_doi(left.doi)) == bool(_arxiv_from_doi(right.doi))
    return False


def _score(ref: _Reference, work: _Reference) -> tuple[bool, float, bool, int] | None:
    if _conflicting_ids(ref.links, work.links):
        return None
    same_author = bool(ref.surname and ref.surname == work.surname)
    distance = abs(ref.year - work.year) if ref.year and work.year else None
    year_score = -distance if distance is not None else -4
    if _same_doi(ref.links, work.links):
        return True, 1.0, same_author, year_score
    if not ref.title or (distance is not None and distance > 3):
        return None

    query, candidate = ref.title.split(), work.title.split()
    exact_title = ref.title == work.title
    if ref.surname and work.surname and not same_author and not (exact_title and len(query) >= 5):
        return None
    if min(len(query), len(candidate)) <= 4 and not (same_author or (exact_title and _is_chinese_title(ref.title))):
        return None
    similarity = 1.0
    if not exact_title:
        similarity = SequenceMatcher(None, ref.title, work.title, autojunk=False).ratio()
        left, right = set(query), set(candidate)
        overlap = 2 * len(left & right) / (len(left) + len(right))
        if similarity < 0.85 or overlap < 0.85:
            return None
    return False, similarity, same_author, year_score


def _best_match(ref: _Reference, candidates: tuple[_Reference, ...]) -> _Links | None:
    best_score = None
    best_links: set[_Links] = set()
    for work in candidates:
        if work.links == _Links():
            continue
        score = _score(ref, work)
        if score is not None and (best_score is None or score >= best_score):
            if score != best_score:
                best_score = score
                best_links.clear()
            best_links.add(work.links)
    return best_links.pop() if len(best_links) == 1 else None


def _paper_links(paper: PaperSummary) -> _Links:
    return _links_from_fields(paper.arxiv_id, paper.doi, paper.original_url).fill(
        _links_from_fields(None, None, paper.source_url)
    )


async def _match_library(db: Database, ref: _Reference, links: _Links) -> PaperSummary | None:
    # SQLite LIMIT -1 includes records outside the default first page.
    papers = [(paper, _paper_links(paper)) for paper in await db.list_papers(limit=-1)]
    if links.arxiv_id:
        for paper, known in papers:
            if known.arxiv_id == links.arxiv_id:
                return paper
    for paper, known in papers:
        if _same_doi(links, known) and not _conflicting_ids(links, known):
            return paper

    if len(ref.title) < 10 and not _is_chinese_title(ref.title):
        return None
    best: PaperSummary | None = None
    best_score = 0.0
    for paper, known in papers:
        if _conflicting_ids(links, known) or (ref.year and paper.year and abs(ref.year - paper.year) > 3):
            continue
        titles = [
            title for value in (paper.title, paper.title_zh)
            if (title := _title(value)) and (len(title) >= 10 or title == ref.title)
        ]
        if not titles:
            continue
        score = max(SequenceMatcher(None, ref.title, title, autojunk=False).ratio() for title in titles)
        exact_long_title = any(title == ref.title and len(ref.title.split()) >= 5 for title in titles)
        surname = _surname(paper.authors[0]) if paper.authors else ""
        if ref.surname and surname and ref.surname != surname and not exact_long_title:
            continue
        if score >= 0.94:
            if score > best_score:
                best, best_score = paper, score
            elif score == best_score:
                best = None
    return best


def _object(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _records(value: object) -> list[dict[str, Any]]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _openalex_work(work: dict[str, Any]) -> _Reference:
    ids = _object(work.get("ids"))
    primary = _object(work.get("primary_location"))
    locations = [
        _object(work.get("best_oa_location")),
        primary,
        *_records(work.get("locations")),
    ]
    oa_url = _http_url(_object(work.get("open_access")).get("oa_url"))
    doi = _doi(work.get("doi")) or _doi(ids.get("doi"))
    arxiv_id = next(
        (
            arxiv
            for value in (
                doi, *ids.values(), oa_url,
                *(location.get(key) for location in locations for key in ("landing_page_url", "pdf_url")),
            )
            if (arxiv := _arxiv(value))
        ),
        None,
    )
    pdf = next(
        (
            pdf
            for location in locations
            if location.get("is_oa") is not False
            if (pdf := _http_url(location.get("pdf_url")))
        ),
        _pdf_link(oa_url),
    )
    authorships = _records(work.get("authorships"))
    author = _object(authorships[0].get("author")) if authorships else {}
    return _Reference(
        _title(work.get("display_name") or work.get("title")),
        _surname(author.get("display_name")),
        _year(work.get("publication_year")),
        _Links(arxiv_id, doi, pdf, _http_url(primary.get("landing_page_url"))),
    )


def _crossref_work(work: dict[str, Any]) -> _Reference:
    dates = ("published", "published-online", "published-print", "issued")
    year = None
    for key in dates:
        parts = _object(work.get(key)).get("date-parts")
        if isinstance(parts, list) and parts and isinstance(parts[0], list) and parts[0]:
            year = _year(parts[0][0])
            if year:
                break
    titles = work.get("title")
    authors = _records(work.get("author"))
    doi = _doi(work.get("DOI"))
    primary = _object(_object(work.get("resource")).get("primary"))
    landing = _http_url(primary.get("URL")) or _http_url(work.get("URL"))
    return _Reference(
        _title(titles[0] if isinstance(titles, list) and titles else titles),
        _surname(authors[0].get("family") if authors else None),
        year,
        _Links(_arxiv(landing) or _arxiv_from_doi(doi), doi, landing_url=landing),
    )


async def _fetch_candidates(
    client: httpx.AsyncClient, ref: _Reference, source: _RemoteSource
) -> tuple[_Reference, ...]:
    async def fetch(url: str, params: dict[str, str | int] | None = None) -> bytes:
        get = rate_limited_safe_fetch if source == "arxiv" else safe_fetch
        result = await get(
            str(httpx.URL(url, params=params)), client=client, timeout=5, max_bytes=_MAX_RESPONSE_BYTES,
        )
        if result.status_code != 200:
            raise ValueError(f"{source} HTTP {result.status_code}")
        return result.content

    doi = _doi_key(ref.links.doi)
    if source == "arxiv":
        phrase = " ".join(ref.title.split()[:24])
        doi_phrase = normalize_title(doi or "")
        query = f'ti:"{phrase}"' if phrase else f'all:"{doi_phrase}"'
        content = await fetch(_ARXIV_API, {"search_query": query, "max_results": _MAX_RESULTS})
        return tuple(
            _Reference(
                _title(entry["title"]),
                _surname(entry["authors"][0] if entry["authors"] else None),
                entry["year"],
                _Links(_arxiv(entry["arxiv_id"]), _doi(entry["doi"])),
            )
            for entry in _parse_arxiv_atom_feed(content, warn_on_error=False)[:_MAX_RESULTS]
        )

    if source == "openalex":
        params: dict[str, str | int] = {"per-page": _MAX_RESULTS}
        if doi:
            params["filter"] = f"doi:https://doi.org/{quote(doi, safe='/')}"
        else:
            params["search"] = ref.title
        works = _records(_object(json.loads(await fetch(_OPENALEX_API, params))).get("results"))
        return tuple(_openalex_work(work) for work in works[:_MAX_RESULTS])

    if doi:
        content = await fetch(f"{_CROSSREF_API}/{quote(doi, safe='/')}")
    else:
        content = await fetch(_CROSSREF_API, {"query.bibliographic": ref.title, "rows": _MAX_RESULTS})
    message = _object(_object(json.loads(content)).get("message"))
    works = [message] if doi else _records(message.get("items"))
    return tuple(_crossref_work(work) for work in works[:_MAX_RESULTS])


def _pick_primary(
    ref: _Reference, found: dict[_RemoteSource, tuple[_Reference, ...]]
) -> tuple[_RemoteSource, _Links] | None:
    arxiv = _best_match(ref, found.get("arxiv", ()))
    openalex = _best_match(ref, found.get("openalex", ()))
    if arxiv and arxiv.arxiv_id:
        if openalex and (arxiv.arxiv_id == openalex.arxiv_id or _same_doi(arxiv, openalex)):
            arxiv = arxiv.fill(openalex)
        return "arxiv", arxiv
    if openalex:
        return "openalex", openalex
    return None


async def _search(ref: _Reference) -> tuple[_RemoteSource, _Links] | None:
    key = (_doi_key(ref.links.doi), ref.title)
    now = time.monotonic()
    cached_at, cached = _remote_cache.get(key, (now, {}))
    if now - cached_at >= _CACHE_TTL_SEC:
        _remote_cache.pop(key, None)
        cached_at, cached = now, {}
    elif key in _remote_cache:
        _remote_cache.move_to_end(key)
    if "arxiv" in cached and "openalex" in cached:
        if hit := _pick_primary(ref, cached):
            return hit
        if "crossref" in cached:
            fallback = _best_match(ref, cached["crossref"])
            return ("crossref", fallback) if fallback else None

    async with httpx.AsyncClient() as client:
        async def load(source: _RemoteSource) -> tuple[_Reference, ...]:
            if source in cached:
                return cached[source]
            try:
                candidates = await _fetch_candidates(client, ref, source)
            except Exception:
                return ()
            _remote_cache.setdefault(key, (cached_at, cached))[1][source] = candidates
            _remote_cache.move_to_end(key)
            if len(_remote_cache) > _CACHE_SIZE:
                _remote_cache.popitem(last=False)
            return candidates

        arxiv, openalex = await asyncio.gather(load("arxiv"), load("openalex"))
        if hit := _pick_primary(ref, {"arxiv": arxiv, "openalex": openalex}):
            return hit
        fallback = _best_match(ref, await load("crossref"))
        return ("crossref", fallback) if fallback else None


def _compose(
    options: list[tuple[_Source, _Links]], paper: PaperSummary | None
) -> ReferenceResolveResponse:
    links = _Links()
    for _, candidate in options:
        links = links.fill(candidate)
    arxiv_url = None
    pdf_url = links.pdf_url
    preferred_url = None
    label = ""
    ingest_input = None
    source: _Source = "library" if paper else "none"
    if links.arxiv_id:
        arxiv_url = preferred_url = f"https://arxiv.org/abs/{links.arxiv_id}"
        pdf_url = pdf_url or f"https://arxiv.org/pdf/{links.arxiv_id}.pdf"
        label = f"arXiv:{links.arxiv_id}"
        ingest_input = links.arxiv_id
        source = next(origin for origin, item in options if item.arxiv_id)
    elif pdf_url:
        preferred_url = ingest_input = pdf_url
        label = "PDF 原文"
        source = next(origin for origin, item in options if item.pdf_url)
    elif links.landing_url or links.doi:
        preferred_url = links.landing_url
        if not preferred_url and links.doi:
            preferred_url = f"https://doi.org/{quote(links.doi, safe='/')}"
        label = f"DOI:{links.doi}" if links.doi else "原文页面"
        ingest_input = links.doi or (links.landing_url if _is_paper_landing_url(links.landing_url) else None)
        field = "landing_url" if links.landing_url else "doi"
        source = next(origin for origin, item in options if getattr(item, field))
    return ReferenceResolveResponse(
        arxiv_id=links.arxiv_id,
        arxiv_url=arxiv_url,
        pdf_url=pdf_url,
        landing_url=links.landing_url,
        doi=links.doi,
        preferred_url=preferred_url,
        preferred_label=label,
        ingest_input=ingest_input,
        existing_paper_id=paper.id if paper else None,
        existing_paper_title=paper.title if paper else None,
        source=source,
    )


async def resolve_reference(payload: ReferenceResolveRequest, db: Database) -> ReferenceResolveResponse:
    parsed = _links_from_fields(payload.arxiv_id, payload.doi, payload.url)
    inline = _reference_from_text(payload.raw_text)
    if not _conflicting_ids(parsed, inline.links):
        parsed = parsed.fill(inline.links)
    ref = _Reference(
        _title(payload.title) or inline.title, _surname(payload.authors) or inline.surname,
        _year(payload.year) or inline.year, parsed,
    )
    paper = await _match_library(db, ref, parsed)
    options: list[tuple[_Source, _Links]] = [("parsed", parsed)]
    terms = {word for word in ref.title.split() if len(word) >= 2 and word not in _STOP_WORDS}
    can_search = parsed.doi or len(terms) >= 2 or (not paper and _is_chinese_title(ref.title))
    if can_search and not (parsed.arxiv_id or (paper and _paper_links(paper).arxiv_id)):
        try:
            remote = await _search(ref)
        except (httpx.HTTPError, OSError, ValueError):
            remote = None
        if remote:
            options.append(remote)
            merged = parsed.fill(remote[1])
            if (merged.arxiv_id, merged.doi) != (parsed.arxiv_id, parsed.doi):
                paper = await _match_library(db, ref, merged)
    if paper:
        options.append(("library", _paper_links(paper)))
    return _compose(options, paper)
