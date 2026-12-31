"""Async SQLite persistence layer (WAL + single write lock + FTS5 trigram search)."""

from __future__ import annotations

import asyncio
import gzip
import json
import logging
import mimetypes
import os
import re
import sqlite3
import tempfile
import uuid
from collections.abc import AsyncIterator, Callable, Iterable, Iterator
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import parse_qsl, quote, unquote, urlencode, urlsplit, urlunsplit

import aiosqlite
from bs4 import BeautifulSoup, Tag
from pydantic import ValidationError

from .config import DB_PATH, ensure_data_dirs, get_paper_assets_dir, get_paper_dir
from .insight import InsightLandmarks, insight_locations, normalize_block_ref
from .schemas import (
    Annotation,
    AnnotationCreate,
    AnnotationUpdate,
    ChatCitation,
    ChatMessage,
    ChatRole,
    ChatScope,
    ChatThread,
    Collection,
    CollectionCreate,
    CollectionUpdate,
    DiagramNodeInfo,
    DiagramResponse,
    FocusMapResponse,
    GlossaryCategory,
    GlossaryTerm,
    GlossaryTermCreate,
    GlossaryTermUpdate,
    InputKind,
    JobState,
    JobStatus,
    JobType,
    PaperBlock,
    PaperDetail,
    PaperFrontMatter,
    PaperInsight,
    PaperLayoutHints,
    PaperOverview,
    PaperPipelineState,
    PaperSort,
    PaperStateSnapshot,
    PaperSummary,
    PlaceholderItem,
    QualityReport,
    ReadingStatus,
    RenderMode,
    SearchHit,
    SearchMatchMode,
    SearchResponse,
    Settings,
    SettingsUpdate,
    SourceKind,
    TocItem,
    TranslationBrief,
)

logger = logging.getLogger(__name__)

READING_STARTED_PROGRESS = 0.05
READING_COMPLETE_PROGRESS = 0.92

_COVER_FIGURE_CLASSES = {"ltx_figure", "pf-pdf-visual-figure"}
_COVER_EXCLUDED_CLASSES = {"ltx_table", "pf-pdf-visual-table", "pf-masthead-emblem", "badge"}
_COVER_BADGE_MAX_PX = 32

_TRACKING_QUERY_KEYS = {"dclid", "fbclid", "gclid", "igshid", "mc_cid", "mc_eid", "msclkid", "twclid"}


if TYPE_CHECKING:
    from .community.bundle import Bundle


def _paper_doi_key(value: str | None) -> str | None:
    if not value:
        return None
    # The sources package also imports the database layer.
    from .sources.resolver import parse_doi

    with suppress(ValueError):
        if doi := parse_doi(value):
            return doi.lower()
    return None


def _paper_url_key(value: str | None) -> str | None:
    if not value:
        return None
    from .sources.resolver import parse_openreview_id

    try:
        url = urlsplit(value.strip())
        port = url.port
        if url.scheme not in {"http", "https"} or not url.hostname or url.username is not None:
            return None
        host = url.hostname.removeprefix("www.")
        if ":" in host:
            host = f"[{host}]"
        if port is not None and port != (443 if url.scheme == "https" else 80):
            host = f"{host}:{port}"
        path = url.path.rstrip("/")
        if host == "openreview.net" and (openreview := parse_openreview_id(value)):
            return urlunsplit(("", host, "/forum", urlencode({"id": openreview[0]}), ""))
        query = [
            (key, val) for key, val in parse_qsl(url.query, keep_blank_values=True, errors="strict")
            if not key.lower().startswith("utm_") and key.lower() not in _TRACKING_QUERY_KEYS
        ]
        # Preserve case and repeated values for query parameters that identify the paper.
        query.sort(key=lambda pair: pair[0])
        return urlunsplit(("", host, path, urlencode(query), ""))
    except ValueError:
        return None


def _paper_title_key(value: str | None) -> str | None:
    if not value:
        return None
    from .sources.resolver import normalize_title

    title = normalize_title(value)
    words = re.findall(r"[a-z0-9]+", title)
    if len(words) >= 4 and sum(map(len, words)) >= 24:
        return title
    if len(re.findall(r"[\u4e00-\u9fff]", title)) >= 10:
        return title
    return None


_COVER_IMAGE_SUFFIXES: frozenset[str] = frozenset(
    {".webp", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".svgz", ".avif", ".bmp", ".ico"}
)


def _encode_cache_payload(payload_json: str) -> bytes:
    """Compress Discover feed cache payloads transparently with deterministic gzip."""
    return gzip.compress(payload_json.encode("utf-8"), compresslevel=6, mtime=0)


def _decode_cache_payload(raw: Any) -> str:
    """Decode either gzipped bytes or legacy plain-UTF-8 text from `discover_feed_cache`."""
    if isinstance(raw, memoryview):
        raw = bytes(raw)
    if isinstance(raw, (bytes, bytearray)):
        if raw[:2] == b"\x1f\x8b":
            return gzip.decompress(raw).decode("utf-8")
        return bytes(raw).decode("utf-8")
    return str(raw)


def _cover_asset_path(url: str, prefix: str) -> str | None:
    if not url.startswith(prefix) or re.search(r"[\x00-\x20\x7f\\]", url):
        return None
    path = unquote(urlsplit(url).path.removeprefix(prefix))
    if "\0" in path or "\\" in path or any(part in {"", ".", ".."} for part in path.split("/")):
        return None
    if Path(path).suffix.lower() in _COVER_IMAGE_SUFFIXES:
        return path
    media_type, _ = mimetypes.guess_type(path)
    return path if media_type and media_type.startswith("image/") else None


def _cover_asset_exists(assets_dir: Path, path: str) -> bool:
    try:
        candidate = (assets_dir / path).resolve()
        return candidate.is_relative_to(assets_dir) and candidate.is_file()
    except (OSError, RuntimeError):
        return False


def _is_badge_dimension(value: str) -> bool:
    pixels = re.fullmatch(r"(\d+(?:\.\d+)?)(?:px)?", value.strip(), re.IGNORECASE)
    return pixels is not None and float(pixels[1]) <= _COVER_BADGE_MAX_PX


def _cover_from_figure(
    figure: Tag, attrs: dict[str, str], prefix: str, assets_dir: Path,
) -> str | None:
    excluded_paths: set[str] = set()
    images = (figure,) if figure.name in {"img", "image"} else figure.find_all(["img", "image"])
    for image in images:
        # The HTML parser already unescapes attribute values.
        source = image.get("src") if image.name == "img" else image.get("href") or image.get("xlink:href")
        url = (source or "").strip()
        path = _cover_asset_path(url, prefix)
        if path is None:
            continue
        if any(_is_badge_dimension(image.get(key, "")) for key in ("width", "height")) or any(
            tag.name == "table" or "data-missing-visual" in tag.attrs
            or _COVER_EXCLUDED_CLASSES.intersection(tag.get("class", []))
            for tag in (image, *image.parents)
        ):
            excluded_paths.add(path)
        elif _cover_asset_exists(assets_dir, path):
            return url

    asset = attrs.get("visual_asset")
    if asset and not _is_badge_dimension(attrs.get("visual_width_px", "")):
        url = prefix + quote(asset)
        if visual_hash := attrs.get("visual_hash"):
            url += f"?v={quote(visual_hash, safe='')}"
        path = _cover_asset_path(url, prefix)
        if path is not None and path not in excluded_paths and _cover_asset_exists(assets_dir, path):
            return url
    return None


# ---------------------------------------------------------------------------
# Curated Default Keep-Terms (84 terms across LLM / Agent / Infra / RecSys)
# ---------------------------------------------------------------------------

DEFAULT_GLOSSARY_TERMS: dict[GlossaryCategory, tuple[str, ...]] = {
    "LLM": (
        "Transformer",
        "Attention",
        "Self-Attention",
        "Cross-Attention",
        "KV Cache",
        "Prefill",
        "Decode",
        "MoE",
        "RLHF",
        "DPO",
        "GRPO",
        "PPO",
        "SFT",
        "LoRA",
        "QLoRA",
        "RoPE",
        "GQA",
        "MQA",
        "MLA",
        "Tokenizer",
        "Speculative Decoding",
        "Chain of Thought",
    ),
    "Agent": (
        "Agent",
        "Multi-Agent",
        "Agentic Workflow",
        "RAG",
        "ReAct",
        "Tool Calling",
        "Function Calling",
        "MCP",
        "Plan-and-Execute",
        "Reflection",
        "Tree of Thoughts",
        "Code Interpreter",
        "Sandbox",
        "Subagent",
        "Trajectory",
        "Rollout",
        "Reward Model",
        "Verifier",
    ),
    "Infra": (
        "AllReduce",
        "AllGather",
        "ReduceScatter",
        "AllToAll",
        "TP",
        "PP",
        "DP",
        "EP",
        "Context Parallelism",
        "PagedAttention",
        "FlashAttention",
        "FP8",
        "BF16",
        "FP16",
        "INT8",
        "Disaggregated Serving",
        "Continuous Batching",
        "Chunked Prefill",
        "CUDA",
        "NCCL",
        "ZeRO",
        "FSDP",
    ),
    "RecSys": (
        "CTR",
        "CVR",
        "CTCVR",
        "eCPM",
        "Recall",
        "Ranking",
        "Rerank",
        "Embedding",
        "DIN",
        "DIEN",
        "MMoE",
        "PLE",
        "Cold Start",
        "Two-Tower",
        "ANN",
        "HNSW",
        "LTV",
        "GMV",
        "ROAS",
        "DeepFM",
        "Wide & Deep",
        "ItemCF",
    ),
}


class ActiveJobExistsError(RuntimeError):
    """Raised when attempting to enqueue a second active job for the same paper."""


class PaperAlreadyExistsError(RuntimeError):
    """An ingest matched an existing paper while attempting to insert it."""

    def __init__(self, paper: PaperDetail) -> None:
        super().__init__(paper.id)
        self.paper = paper


class PaperStructureChangedError(RuntimeError):
    """A structural update would overwrite live changes or orphan annotations."""


def utc_now_iso(*, timespec: Literal["seconds", "microseconds"] = "seconds") -> str:
    return datetime.now(UTC).isoformat(timespec=timespec)


def new_id(prefix: str = "") -> str:
    raw = uuid.uuid4().hex[:16]
    return f"{prefix}_{raw}" if prefix else raw


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _sync_block_caches(
    paper_dir: Path,
    live_order: list[str],
    translatable_count: int,
    *,
    profile: PaperLayoutHints | None = None,
) -> None:
    """Prune block references in the reader's derived disk caches."""
    positions = {block_id: index for index, block_id in enumerate(live_order)}
    live_ids = positions.keys()
    for name, model in (("layout_hints.json", PaperLayoutHints), ("focus_map.json", FocusMapResponse)):
        path = paper_dir / name
        try:
            try:
                cached = model.model_validate_json(path.read_bytes())
            except (FileNotFoundError, ValidationError):
                cached = None
            if model is PaperLayoutHints:
                hints = cached if isinstance(cached, PaperLayoutHints) else None
                updated = profile or hints
                if updated is None:
                    continue
                if profile is not None and hints is not None and hints.llm_enriched:
                    updated = updated.model_copy(update={
                        # The cached version describes the retained LLM result, not the new PDF profile.
                        "layout_version": hints.layout_version,
                        "masthead_style": hints.masthead_style,
                        "summary_notes": hints.summary_notes,
                        "llm_enriched": hints.llm_enriched,
                        "model_used": hints.model_used,
                        "generated_at": hints.generated_at,
                    })
                elif hints is not None:
                    updated = updated.model_copy(update={
                        "layout_version": max(updated.layout_version, hints.layout_version),
                    })
                editorial = hints or updated
                groups = []
                for group in editorial.groups:
                    size = len(group.block_ids)
                    if size < 2:
                        continue
                    start = positions.get(group.block_ids[0])
                    if start is not None and live_order[start:start + size] == group.block_ids:
                        groups.append(group)
                updated = updated.model_copy(update={
                    "block_roles": {key: role for key, role in updated.block_roles.items() if key in live_ids},
                    "callouts": [item for item in editorial.callouts if item.block_id in live_ids],
                    "compact_block_ids": [key for key in editorial.compact_block_ids if key in live_ids],
                    "groups": groups,
                    "margin_notes": [item for item in editorial.margin_notes if item.block_id in live_ids],
                })
            elif isinstance(cached, FocusMapResponse):
                updated = cached.model_copy(update={
                    "items": [item for item in cached.items if item.block_id in live_ids],
                    "total_translatable": translatable_count,
                })
            else:
                continue
            if updated != cached:
                paper_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=paper_dir, delete=False) as file:
                    tmp = Path(file.name)
                    try:
                        file.write(updated.model_dump_json(indent=2) + "\n")
                        file.close()
                        tmp.replace(path)
                    finally:
                        tmp.unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not synchronize derived reader cache %s", path, exc_info=True)
            with suppress(OSError):
                path.unlink(missing_ok=True)


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


_PH_TAG_RE = re.compile(r"<ph\s+id=[\"']([^\"']+)[\"']\s*/?>")
_IMAGE_TAG_RE = re.compile(r"<img(?=[\s/>])", re.IGNORECASE)
_UNCAPTIONED_IMAGE_RE = re.compile(r"\[\s*uncaptioned\s+image\s*\]", re.IGNORECASE)


def render_plain_with_placeholders(
    text: str,
    placeholders: list[PlaceholderItem] | list[dict[str, Any]] | str | None = None,
) -> str:
    """Expand text placeholders without injecting image alt text into readable plain text."""
    if not text:
        return ""
    summary_map: dict[str, str] = {}
    raw_list: Any = placeholders
    if isinstance(placeholders, str):
        try:
            raw_list = json.loads(placeholders)
        except Exception:
            raw_list = None
    if isinstance(raw_list, list):
        for item in raw_list:
            if isinstance(item, PlaceholderItem):
                pid = item.id
                summary = (item.summary or item.latex or "").strip()
                raw_html = item.raw_html
            elif isinstance(item, dict):
                pid = str(item.get("id", ""))
                summary = str(item.get("summary") or item.get("latex") or "").strip()
                raw_html = str(item.get("raw_html") or "")
            else:
                continue
            if pid and summary and not _IMAGE_TAG_RE.match(raw_html.lstrip()):
                summary_map[pid] = summary

    def _replace(match: re.Match[str]) -> str:
        val = summary_map.get(match.group(1))
        return val if val else " "

    replaced = _PH_TAG_RE.sub(_replace, text)
    if _IMAGE_TAG_RE.search(replaced):
        soup = BeautifulSoup(replaced, "html.parser")
        for image in soup.find_all("img"):
            image.replace_with(" ")
        replaced = soup.get_text()
    replaced = _UNCAPTIONED_IMAGE_RE.sub(" ", replaced)
    return re.sub(r"\s+", " ", replaced).strip()


def _make_excerpt(content: str, query: str, radius: int = 80) -> str:
    if not content:
        return ""
    lower_c = content.lower()
    lower_q = query.lower()
    idx = lower_c.find(lower_q)
    if idx < 0:
        return content[: radius * 2] + ("…" if len(content) > radius * 2 else "")
    start = max(0, idx - radius)
    end = min(len(content), idx + len(query) + radius)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(content) else ""
    return f"{prefix}{content[start:end]}{suffix}"


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS papers (
    id TEXT PRIMARY KEY,
    canonical_key TEXT NOT NULL UNIQUE,
    source_origin TEXT NOT NULL DEFAULT 'local',
    community_revision TEXT,
    community_contributor TEXT,
    community_pr_url TEXT,
    models_used_json TEXT,
    input_raw TEXT NOT NULL,
    input_kind TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    title_zh TEXT,
    authors_json TEXT NOT NULL DEFAULT '[]',
    abstract_en TEXT NOT NULL DEFAULT '',
    abstract_zh TEXT,
    year INTEGER,
    venue TEXT,
    citation_count INTEGER,
    primary_org TEXT,
    org_domain TEXT,
    icon_url TEXT,
    cover_image_url TEXT,
    icon_kind TEXT,
    ai_rating REAL,
    ai_rating_reason TEXT,
    user_rating REAL,
    arxiv_id TEXT,
    arxiv_version TEXT,
    doi TEXT,
    source_url TEXT,
    original_url TEXT,
    source_kind TEXT,
    active_mode TEXT NOT NULL DEFAULT 'html',
    available_modes_json TEXT NOT NULL DEFAULT '[]',
    origin_pdf_path TEXT,
    mono_pdf_path TEXT,
    dual_pdf_path TEXT,
    tex_source_path TEXT,
    scoped_css_path TEXT,
    pipeline_state TEXT NOT NULL DEFAULT 'queued',
    stage_label TEXT NOT NULL DEFAULT '等待处理',
    total_blocks INTEGER NOT NULL DEFAULT 0,
    translated_blocks INTEGER NOT NULL DEFAULT 0,
    polished_blocks INTEGER NOT NULL DEFAULT 0,
    failed_blocks INTEGER NOT NULL DEFAULT 0,
    polish_ready INTEGER NOT NULL DEFAULT 0,
    polish_applied INTEGER NOT NULL DEFAULT 0,
    reading_status TEXT NOT NULL DEFAULT 'unread',
    starred INTEGER NOT NULL DEFAULT 0,
    reading_progress REAL NOT NULL DEFAULT 0.0,
    last_scroll_anchor TEXT,
    last_opened_at TEXT,
    tags_json TEXT NOT NULL DEFAULT '[]',
    one_line_summary TEXT,
    quality_report_json TEXT,
    brief_json TEXT,
    suggested_questions_json TEXT,
    overview_json TEXT,
    toc_json TEXT NOT NULL DEFAULT '[]',
    blog_md TEXT,
    insight_json TEXT,
    front_matter_json TEXT,
    bibtex TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_papers_arxiv_id ON papers(arxiv_id);
CREATE INDEX IF NOT EXISTS idx_papers_reading_status ON papers(reading_status);
CREATE INDEX IF NOT EXISTS idx_papers_starred ON papers(starred);
CREATE INDEX IF NOT EXISTS idx_papers_pipeline_state ON papers(pipeline_state);
CREATE INDEX IF NOT EXISTS idx_papers_created_at ON papers(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_papers_updated_at ON papers(updated_at DESC);

CREATE TABLE IF NOT EXISTS paper_diagrams (
    paper_id TEXT PRIMARY KEY REFERENCES papers(id) ON DELETE CASCADE,
    title TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    mermaid_code TEXT NOT NULL DEFAULT '',
    visual_kind TEXT NOT NULL DEFAULT 'mermaid',
    visual_html TEXT NOT NULL DEFAULT '',
    nodes_json TEXT NOT NULL DEFAULT '[]',
    model_used TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS paper_blocks (
    paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    block_id TEXT NOT NULL,
    order_index INTEGER NOT NULL,
    section_id TEXT,
    section_title TEXT NOT NULL DEFAULT '',
    section_level INTEGER NOT NULL DEFAULT 0,
    kind TEXT NOT NULL DEFAULT 'paragraph',
    translatable INTEGER NOT NULL DEFAULT 1,
    span_full_width INTEGER NOT NULL DEFAULT 0,
    dom_tag TEXT NOT NULL DEFAULT 'p',
    dom_attrs_json TEXT NOT NULL DEFAULT '{}',
    en_html TEXT NOT NULL,
    en_text TEXT NOT NULL,
    en_plain TEXT NOT NULL DEFAULT '',
    placeholders_json TEXT NOT NULL DEFAULT '[]',
    draft_zh TEXT,
    draft_zh_html TEXT,
    polished_zh TEXT,
    polished_zh_html TEXT,
    active_zh_version TEXT NOT NULL DEFAULT 'draft',
    status TEXT NOT NULL DEFAULT 'pending',
    qa_flags_json TEXT NOT NULL DEFAULT '[]',
    retry_count INTEGER NOT NULL DEFAULT 0,
    version INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (paper_id, block_id)
);

CREATE INDEX IF NOT EXISTS idx_paper_blocks_order ON paper_blocks(paper_id, order_index);
CREATE INDEX IF NOT EXISTS idx_paper_blocks_status ON paper_blocks(paper_id, status);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    job_type TEXT NOT NULL DEFAULT 'ingest_and_translate',
    status TEXT NOT NULL DEFAULT 'queued',
    stage TEXT NOT NULL DEFAULT 'queued',
    stage_label TEXT NOT NULL DEFAULT '等待处理',
    progress REAL NOT NULL DEFAULT 0.0,
    total_steps INTEGER NOT NULL DEFAULT 0,
    completed_steps INTEGER NOT NULL DEFAULT 0,
    failed_steps INTEGER NOT NULL DEFAULT 0,
    error_message TEXT,
    payload_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    updated_at TEXT NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_active_paper
    ON jobs(paper_id)
    WHERE status IN ('queued', 'running');
CREATE INDEX IF NOT EXISTS idx_jobs_status_created ON jobs(status, created_at);
CREATE INDEX IF NOT EXISTS idx_jobs_paper_created ON jobs(paper_id, created_at DESC);

CREATE TABLE IF NOT EXISTS annotations (
    id TEXT PRIMARY KEY,
    paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    block_id TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'highlight',
    target_lang TEXT NOT NULL,
    text_version INTEGER NOT NULL DEFAULT 1,
    start_offset INTEGER NOT NULL,
    end_offset INTEGER NOT NULL,
    selected_text TEXT NOT NULL DEFAULT '',
    prefix TEXT NOT NULL DEFAULT '',
    suffix TEXT NOT NULL DEFAULT '',
    color TEXT NOT NULL DEFAULT 'yellow',
    note_md TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_annotations_paper_block ON annotations(paper_id, block_id);

CREATE TABLE IF NOT EXISTS collections (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL DEFAULT '',
    color TEXT NOT NULL DEFAULT '#6366f1',
    icon TEXT NOT NULL DEFAULT 'folder',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS paper_collections (
    paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    collection_id TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
    added_at TEXT NOT NULL,
    PRIMARY KEY (paper_id, collection_id)
);

CREATE TABLE IF NOT EXISTS glossary_terms (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    category TEXT NOT NULL,
    source TEXT NOT NULL COLLATE NOCASE,
    target TEXT NOT NULL DEFAULT '',
    keep_english INTEGER NOT NULL DEFAULT 1,
    enabled INTEGER NOT NULL DEFAULT 1,
    is_builtin INTEGER NOT NULL DEFAULT 0,
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    UNIQUE (category, source)
);

CREATE INDEX IF NOT EXISTS idx_glossary_category ON glossary_terms(category, enabled);

CREATE TABLE IF NOT EXISTS chat_threads (
    id TEXT PRIMARY KEY,
    paper_id TEXT REFERENCES papers(id) ON DELETE CASCADE,
    scope TEXT NOT NULL DEFAULT 'paper',
    anchor_block_id TEXT,
    title TEXT NOT NULL DEFAULT '',
    paper_ids_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chat_threads_paper ON chat_threads(paper_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS chat_messages (
    id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL REFERENCES chat_threads(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content_md TEXT NOT NULL,
    citations_json TEXT NOT NULL DEFAULT '[]',
    model_used TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chat_messages_thread ON chat_messages(thread_id, created_at ASC);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS discover_feed_cache (
    cache_key TEXT PRIMARY KEY,
    payload_json TEXT NOT NULL,
    fetched_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_discover_feed_cache_fetched
    ON discover_feed_cache(fetched_at);

CREATE TABLE IF NOT EXISTS discover_enrichments (
    canonical_key TEXT PRIMARY KEY,
    title_zh TEXT,
    tldr_zh TEXT,
    abstract_zh TEXT,
    tags_json TEXT NOT NULL DEFAULT '[]',
    profile_hash TEXT NOT NULL DEFAULT '',
    relevance_score REAL,
    relevance_reason TEXT,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_discover_enrichments_updated
    ON discover_enrichments(updated_at);

CREATE VIRTUAL TABLE IF NOT EXISTS paper_fts USING fts5(
    paper_id UNINDEXED,
    block_id UNINDEXED,
    field UNINDEXED,
    section_title,
    content,
    tokenize='trigram'
);
"""


class Database:
    """Async SQLite repository with WAL, single write lock (`BEGIN IMMEDIATE`), and FTS5 trigram."""

    def __init__(self, db_path: Path | None = None, *, data_dir: Path | None = None) -> None:
        self.db_path = (db_path or DB_PATH).resolve()
        self._asset_data_dir = data_dir or self.db_path.parent
        self._write_lock = asyncio.Lock()
        self._write_conn: aiosqlite.Connection | None = None
        self._read_conn: aiosqlite.Connection | None = None

    @property
    def asset_data_dir(self) -> Path:
        return self._asset_data_dir

    async def _open_connection(self, *, enable_incremental_vacuum: bool = False) -> aiosqlite.Connection:
        conn = await aiosqlite.connect(
            self.db_path,
            timeout=10.0,
            isolation_level=None,  # Explicit BEGIN IMMEDIATE / COMMIT / ROLLBACK
        )
        conn.row_factory = aiosqlite.Row
        if enable_incremental_vacuum:
            await conn.execute("PRAGMA auto_vacuum=INCREMENTAL")
        await conn.execute("PRAGMA journal_mode=WAL")
        await conn.execute("PRAGMA synchronous=NORMAL")
        await conn.execute("PRAGMA busy_timeout=10000")
        await conn.execute("PRAGMA foreign_keys=ON")
        await conn.create_function("paper_doi_key", 1, _paper_doi_key, deterministic=True)
        await conn.create_function("paper_url_key", 1, _paper_url_key, deterministic=True)
        await conn.create_function("paper_title_key", 1, _paper_title_key, deterministic=True)
        return conn

    async def _incremental_vacuum(self, pages: int = 2000) -> None:
        """Reclaim freelist pages on databases configured with `auto_vacuum = INCREMENTAL`."""
        async with self._write_lock:
            conn = self._write_conn
            if conn is None:
                return
            with suppress(sqlite3.OperationalError):
                await conn.execute(f"PRAGMA incremental_vacuum({max(1, int(pages))})")

    async def init_db(self) -> None:
        """Create schema, set file permissions, and seed curated default glossary terms."""
        ensure_data_dirs(self.db_path.parent)
        is_new_db = (not self.db_path.exists()) or self.db_path.stat().st_size == 0
        self.db_path.touch(mode=0o600, exist_ok=True)
        os.chmod(self.db_path, 0o600)

        if self._write_conn is None:
            self._write_conn = await self._open_connection(enable_incremental_vacuum=is_new_db)
        if self._read_conn is None:
            self._read_conn = await self._open_connection()

        async with self._write_lock:
            await self._write_conn.executescript(SCHEMA_SQL)
            # executescript resets implicit transaction state; ensure PRAGMAs remain active
            await self._write_conn.execute("PRAGMA foreign_keys=ON")
            await self._write_conn.execute("PRAGMA busy_timeout=10000")

        async with self.write_tx() as conn:
            cursor = await conn.execute("PRAGMA table_info(papers)")
            paper_columns = {row["name"] for row in await cursor.fetchall()}
            for name, sql_type in (
                ("citation_count", "INTEGER"),
                ("primary_org", "TEXT"),
                ("org_domain", "TEXT"),
                ("icon_url", "TEXT"),
                ("icon_kind", "TEXT"),
                ("ai_rating", "REAL"),
                ("ai_rating_reason", "TEXT"),
                ("user_rating", "REAL"),
                ("insight_json", "TEXT"),
                ("front_matter_json", "TEXT"),
                ("last_opened_at", "TEXT"),
                ("source_origin", "TEXT NOT NULL DEFAULT 'local'"),
                ("community_revision", "TEXT"),
                ("community_contributor", "TEXT"),
                ("community_pr_url", "TEXT"),
                ("models_used_json", "TEXT"),
                ("cover_image_url", "TEXT"),
            ):
                if name not in paper_columns:
                    await conn.execute(f"ALTER TABLE papers ADD COLUMN {name} {sql_type}")
            if "suggested_questions_json" not in paper_columns:
                await conn.execute("ALTER TABLE papers ADD COLUMN suggested_questions_json TEXT")
                # Wave 2 backfills could create a brief containing only the question list.
                await conn.execute(
                    """
                    UPDATE papers
                    SET suggested_questions_json = json_extract(brief_json, '$.suggested_questions'),
                        brief_json = NULL
                    WHERE CASE WHEN json_valid(brief_json) THEN
                        json_type(brief_json, '$.suggested_questions') = 'array'
                        AND NOT EXISTS (
                            SELECT 1 FROM json_each(papers.brief_json)
                            WHERE key <> 'suggested_questions'
                        )
                    ELSE 0 END
                    """
                )
            cursor = await conn.execute("PRAGMA table_info(paper_diagrams)")
            columns = {row["name"] for row in await cursor.fetchall()}
            if "visual_kind" not in columns:
                await conn.execute(
                    "ALTER TABLE paper_diagrams ADD COLUMN visual_kind TEXT NOT NULL DEFAULT 'mermaid'"
                )
            if "visual_html" not in columns:
                await conn.execute(
                    "ALTER TABLE paper_diagrams ADD COLUMN visual_html TEXT NOT NULL DEFAULT ''"
                )
            cursor = await conn.execute("PRAGMA table_info(annotations)")
            if "kind" not in {row["name"] for row in await cursor.fetchall()}:
                await conn.execute(
                    "ALTER TABLE annotations ADD COLUMN kind TEXT NOT NULL DEFAULT 'highlight'"
                )

        await self._seed_default_glossary()

    async def close(self) -> None:
        async with self._write_lock:
            if self._read_conn is not None:
                await self._read_conn.close()
                self._read_conn = None
            if self._write_conn is not None:
                with suppress(Exception):
                    await self._write_conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                await self._write_conn.close()
                self._write_conn = None

    def _require_write_conn(self) -> aiosqlite.Connection:
        if self._write_conn is None:
            raise RuntimeError("Database.init_db() must be awaited before use")
        return self._write_conn

    def _require_read_conn(self) -> aiosqlite.Connection:
        if self._read_conn is None:
            raise RuntimeError("Database.init_db() must be awaited before use")
        return self._read_conn

    @asynccontextmanager
    async def write_tx(self, *, after_commit: Callable[[], None] | None = None) -> AsyncIterator[aiosqlite.Connection]:
        """Serialize all writes through a single asyncio lock with `BEGIN IMMEDIATE`."""
        conn = self._require_write_conn()

        async def commit_and_sync() -> None:
            await conn.execute("COMMIT")
            if after_commit is not None:
                after_commit()

        async with self._write_lock:
            try:
                await conn.execute("BEGIN IMMEDIATE")
                yield conn
                if after_commit is None:
                    await conn.execute("COMMIT")
                else:
                    # Keep the lock until the committed block set and disk caches agree.
                    commit = asyncio.create_task(commit_and_sync())
                    try:
                        await asyncio.shield(commit)
                    except asyncio.CancelledError:
                        await commit
                        raise
            except BaseException:
                # A cancelled execute may still run on the SQLite thread. Queue rollback behind it.
                with suppress(sqlite3.OperationalError):
                    await asyncio.shield(conn.execute("ROLLBACK"))
                raise

    async def _seed_default_glossary(self) -> None:
        now = utc_now_iso()
        rows: list[tuple[str, str, str, int, int, int, str, str]] = []
        for category, terms in DEFAULT_GLOSSARY_TERMS.items():
            for source in terms:
                rows.append((category, source, "", 1, 1, 1, "", now))

        async with self.write_tx() as conn:
            await conn.executemany(
                """
                INSERT OR IGNORE INTO glossary_terms
                    (category, source, target, keep_english, enabled, is_builtin, note, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    # -----------------------------------------------------------------------
    # Crash Self-Healing
    # -----------------------------------------------------------------------

    async def recover_interrupted_jobs(self) -> int:
        """Mark stale active jobs and orphaned in-flight papers as `interrupted` at startup."""
        now = utc_now_iso()
        async with self.write_tx() as conn:
            cursor = await conn.execute(
                "SELECT id, paper_id FROM jobs WHERE status IN ('queued', 'running')"
            )
            stale_jobs = await cursor.fetchall()
            orphan_cursor = await conn.execute(
                """
                SELECT id FROM papers
                WHERE pipeline_state IN ('queued', 'resolving', 'prescanning', 'translating', 'polishing')
                  AND NOT EXISTS (
                      SELECT 1 FROM jobs
                      WHERE jobs.paper_id = papers.id
                        AND jobs.status IN ('queued', 'running')
                  )
                """
            )
            orphan_papers = await orphan_cursor.fetchall()
            if not stale_jobs and not orphan_papers:
                return 0

            if stale_jobs:
                paper_ids = list({row["paper_id"] for row in stale_jobs})
                await conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'interrupted',
                        stage = 'interrupted',
                        stage_label = '服务重启中断，可一键继续',
                        finished_at = ?,
                        updated_at = ?
                    WHERE status IN ('queued', 'running')
                    """,
                    (now, now),
                )
                placeholders = ",".join("?" for _ in paper_ids)
                await conn.execute(
                    f"""
                    UPDATE papers
                    SET pipeline_state = 'interrupted',
                        stage_label = '任务已中断，点击继续',
                        updated_at = ?
                    WHERE id IN ({placeholders})
                      AND pipeline_state IN ('queued', 'resolving', 'prescanning', 'translating', 'polishing')
                    """,
                    (now, *paper_ids),
                )
                # Reset mid-flight blocks so resume can pick up cleanly
                await conn.execute(
                    f"""
                    UPDATE paper_blocks
                    SET status = CASE WHEN draft_zh IS NOT NULL THEN 'draft' ELSE 'pending' END,
                        updated_at = ?
                    WHERE paper_id IN ({placeholders})
                      AND status IN ('translating', 'polishing')
                    """,
                    (now, *paper_ids),
                )

            if orphan_papers:
                orphan_ids = [str(row["id"]) for row in orphan_papers]
                orphan_placeholders = ",".join("?" for _ in orphan_ids)
                await conn.execute(
                    f"""
                    UPDATE papers
                    SET pipeline_state = 'interrupted',
                        stage_label = '已中断，可点击重试',
                        updated_at = ?
                    WHERE id IN ({orphan_placeholders})
                      AND pipeline_state IN ('queued', 'resolving', 'prescanning', 'translating', 'polishing')
                    """,
                    (now, *orphan_ids),
                )
                await conn.execute(
                    f"""
                    UPDATE paper_blocks
                    SET status = CASE WHEN draft_zh IS NOT NULL THEN 'draft' ELSE 'pending' END,
                        updated_at = ?
                    WHERE paper_id IN ({orphan_placeholders})
                      AND status IN ('translating', 'polishing')
                    """,
                    (now, *orphan_ids),
                )

            return len(stale_jobs) + len(orphan_papers)

    # -----------------------------------------------------------------------
    # Row Deserializers
    # -----------------------------------------------------------------------

    def _row_to_paper_summary(
        self, row: aiosqlite.Row, collection_ids: list[str] | None = None, *, cover_image_url: str | None = None,
    ) -> PaperSummary:
        row_keys = row.keys()
        raw_job_progress = row["active_job_progress"] if "active_job_progress" in row_keys else None
        job_progress = float(raw_job_progress) if raw_job_progress is not None else None
        return PaperSummary(
            id=row["id"],
            canonical_key=row["canonical_key"],
            source_origin=row["source_origin"],
            community_revision=row["community_revision"],
            community_contributor=row["community_contributor"],
            community_pr_url=row["community_pr_url"],
            input_raw=row["input_raw"],
            input_kind=row["input_kind"],
            title=row["title"],
            title_zh=row["title_zh"],
            authors=json.loads(row["authors_json"] or "[]"),
            abstract_en=row["abstract_en"] or "",
            abstract_zh=row["abstract_zh"],
            year=row["year"],
            venue=row["venue"],
            citation_count=row["citation_count"],
            primary_org=row["primary_org"],
            org_domain=row["org_domain"],
            icon_url=row["icon_url"],
            icon_kind=row["icon_kind"],
            cover_image_url=row["cover_image_url"] or cover_image_url,
            ai_rating=row["ai_rating"],
            ai_rating_reason=row["ai_rating_reason"],
            user_rating=row["user_rating"],
            arxiv_id=row["arxiv_id"],
            arxiv_version=row["arxiv_version"],
            doi=row["doi"],
            source_url=row["source_url"],
            original_url=row["original_url"],
            source_kind=row["source_kind"],
            active_mode=row["active_mode"],
            available_modes=json.loads(row["available_modes_json"] or "[]"),
            pipeline_state=row["pipeline_state"],
            stage_label=row["stage_label"],
            job_progress=job_progress,
            total_blocks=row["total_blocks"],
            translated_blocks=row["translated_blocks"],
            polished_blocks=row["polished_blocks"],
            failed_blocks=row["failed_blocks"],
            polish_ready=bool(row["polish_ready"]),
            polish_applied=bool(row["polish_applied"]),
            reading_status=row["reading_status"],
            starred=bool(row["starred"]),
            reading_progress=float(row["reading_progress"] or 0.0),
            last_scroll_anchor=row["last_scroll_anchor"],
            last_opened_at=row["last_opened_at"],
            tags=json.loads(row["tags_json"] or "[]"),
            one_line_summary=row["one_line_summary"],
            collection_ids=collection_ids or [],
            has_origin_pdf=bool(row["origin_pdf_path"]),
            has_mono_pdf=bool(row["mono_pdf_path"]),
            has_dual_pdf=bool(row["dual_pdf_path"]),
            has_tex_source=bool(row["tex_source_path"]),
            error_message=row["error_message"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _row_to_paper_detail(
        self, row: aiosqlite.Row, collection_ids: list[str] | None = None, *, cover_image_url: str | None = None,
    ) -> PaperDetail:
        summary = self._row_to_paper_summary(row, collection_ids=collection_ids, cover_image_url=cover_image_url)
        scoped_css_url = (
            f"/api/papers/{row['id']}/assets/scoped.css" if row["scoped_css_path"] else None
        )
        brief = (
            TranslationBrief.model_validate_json(row["brief_json"]) if row["brief_json"] else None
        )
        saved_questions = row["suggested_questions_json"]
        if saved_questions is not None:
            questions = json.loads(saved_questions)
            if brief is not None:
                brief.suggested_questions = questions
        else:
            questions = brief.suggested_questions if brief else []
        return PaperDetail(
            **summary.model_dump(),
            origin_pdf_path=row["origin_pdf_path"],
            mono_pdf_path=row["mono_pdf_path"],
            dual_pdf_path=row["dual_pdf_path"],
            tex_source_path=row["tex_source_path"],
            scoped_css_url=scoped_css_url,
            quality_report=(
                QualityReport.model_validate_json(row["quality_report_json"])
                if row["quality_report_json"]
                else None
            ),
            brief=brief,
            suggested_questions=questions,
            overview=(
                PaperOverview.model_validate_json(row["overview_json"])
                if row["overview_json"]
                else None
            ),
            blog_md=row["blog_md"],
            insight=self._parse_paper_insight(row["id"], row["insight_json"]),
            front_matter=self._parse_front_matter(row["id"], row["front_matter_json"]),
            toc=[TocItem.model_validate(item) for item in json.loads(row["toc_json"] or "[]")],
            bibtex=row["bibtex"],
        )

    @staticmethod
    def _parse_paper_insight(paper_id: str, raw: str | None) -> PaperInsight | None:
        if raw is not None:
            try:
                return PaperInsight.model_validate_json(raw)
            except Exception:
                logger.warning("Ignoring invalid insight_json for paper %s", paper_id)
        return None

    @staticmethod
    def _parse_front_matter(paper_id: str, raw: str | None) -> PaperFrontMatter | None:
        if raw is not None:
            try:
                return PaperFrontMatter.model_validate_json(raw)
            except (ValidationError, ValueError):
                logger.warning("Ignoring invalid front_matter_json for paper %s", paper_id)
        return None

    def _row_to_block(self, row: aiosqlite.Row) -> PaperBlock:
        return PaperBlock(
            paper_id=row["paper_id"],
            block_id=row["block_id"],
            order_index=row["order_index"],
            section_id=row["section_id"],
            section_title=row["section_title"],
            section_level=row["section_level"],
            kind=row["kind"],
            translatable=bool(row["translatable"]),
            span_full_width=bool(row["span_full_width"]),
            dom_tag=row["dom_tag"],
            dom_attrs=json.loads(row["dom_attrs_json"] or "{}"),
            en_html=row["en_html"],
            en_text=row["en_text"],
            en_plain=row["en_plain"],
            placeholders=[
                PlaceholderItem.model_validate(p)
                for p in json.loads(row["placeholders_json"] or "[]")
            ],
            draft_zh=row["draft_zh"],
            draft_zh_html=row["draft_zh_html"],
            polished_zh=row["polished_zh"],
            polished_zh_html=row["polished_zh_html"],
            active_zh_version=row["active_zh_version"],
            status=row["status"],
            qa_flags=json.loads(row["qa_flags_json"] or "[]"),
            retry_count=row["retry_count"],
            version=row["version"],
            updated_at=row["updated_at"],
        )

    def _row_to_job(self, row: aiosqlite.Row) -> JobState:
        return JobState(
            id=row["id"],
            paper_id=row["paper_id"],
            job_type=row["job_type"],
            status=row["status"],
            stage=row["stage"],
            stage_label=row["stage_label"],
            progress=float(row["progress"] or 0.0),
            total_steps=row["total_steps"],
            completed_steps=row["completed_steps"],
            failed_steps=row["failed_steps"],
            error_message=row["error_message"],
            payload=json.loads(row["payload_json"] or "{}"),
            created_at=row["created_at"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            updated_at=row["updated_at"],
        )

    def _row_to_annotation(self, row: aiosqlite.Row) -> Annotation:
        return Annotation(
            id=row["id"],
            paper_id=row["paper_id"],
            block_id=row["block_id"],
            kind=row["kind"],
            target_lang=row["target_lang"],
            text_version=row["text_version"],
            start_offset=row["start_offset"],
            end_offset=row["end_offset"],
            selected_text=row["selected_text"],
            prefix=row["prefix"],
            suffix=row["suffix"],
            color=row["color"],
            note_md=row["note_md"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    # -----------------------------------------------------------------------
    # Papers CRUD
    # -----------------------------------------------------------------------

    async def _fetch_collection_ids_map(
        self, conn: aiosqlite.Connection, paper_ids: list[str]
    ) -> dict[str, list[str]]:
        if not paper_ids:
            return {}
        placeholders = ",".join("?" for _ in paper_ids)
        cur = await conn.execute(
            f"SELECT paper_id, collection_id FROM paper_collections WHERE paper_id IN ({placeholders})",
            paper_ids,
        )
        mapping: dict[str, list[str]] = {pid: [] for pid in paper_ids}
        for row in await cur.fetchall():
            mapping[row["paper_id"]].append(row["collection_id"])
        return mapping

    async def _fetch_cover_image_urls(
        self, conn: aiosqlite.Connection, paper_ids: list[str],
    ) -> dict[str, str]:
        if not paper_ids:
            return {}
        placeholders = ",".join("?" for _ in paper_ids)
        rows = await conn.execute_fetchall(
            f"""
            SELECT paper_id, dom_tag, dom_attrs_json, en_html
            FROM paper_blocks
            WHERE paper_id IN ({placeholders}) AND kind = 'passthrough'
                AND json_type(dom_attrs_json, '$."data-missing-visual"') IS NULL
                AND (dom_tag = 'figure' OR dom_attrs_json LIKE '%figure%' OR en_html LIKE '%figure%')
                AND (json_type(dom_attrs_json, '$.visual_asset') = 'text'
                     OR en_html LIKE '%<img%' OR en_html LIKE '%<image%')
            ORDER BY paper_id, order_index ASC
            """,
            paper_ids,
        )
        return await asyncio.to_thread(self._select_cover_image_urls, rows) if rows else {}

    def _select_cover_image_urls(self, rows: list[aiosqlite.Row]) -> dict[str, str]:
        covers: dict[str, str] = {}
        heroes: set[str] = set()
        for row in rows:
            paper_id, markup = row["paper_id"], row["en_html"]
            if paper_id in heroes:
                continue
            attrs = json.loads(row["dom_attrs_json"])
            classes = set((attrs.get("class") or "").split())
            hero = "pf-hero-figure" in classes
            if paper_id in covers and not hero and "pf-hero-figure" not in markup:
                continue
            fragment = BeautifulSoup(markup, "lxml")
            root = fragment.body.find(recursive=False) if fragment.body else None
            if root is not None:
                classes.update(root.get("class", []))
            if row["dom_tag"] == "table" or classes & _COVER_EXCLUDED_CLASSES or (
                root is not None and (root.name == "table" or root.has_attr("data-missing-visual"))
            ):
                continue
            hero_tag = fragment.select_one(".pf-hero-figure")
            hero = hero or hero_tag is not None
            if paper_id in covers and not hero:
                continue
            if hero_tag is not None:
                figure = hero_tag
            elif hero or row["dom_tag"] == "figure" or classes & _COVER_FIGURE_CLASSES:
                figure = fragment
            else:
                figure = fragment.select_one(".ltx_figure, .pf-pdf-visual-figure")
                if figure is None:
                    continue
            try:
                assets_dir = get_paper_assets_dir(paper_id, self._asset_data_dir).resolve()
            except (OSError, RuntimeError, ValueError):
                continue
            if url := _cover_from_figure(figure, attrs, f"/api/papers/{paper_id}/assets/", assets_dir):
                covers[paper_id] = url
                if hero:
                    heroes.add(paper_id)
        return covers

    async def create_paper(
        self,
        *,
        canonical_key: str,
        input_raw: str,
        input_kind: InputKind,
        title: str = "",
        title_zh: str | None = None,
        paper_id: str | None = None,
        authors: list[str] | None = None,
        abstract_en: str = "",
        abstract_zh: str | None = None,
        year: int | None = None,
        venue: str | None = None,
        arxiv_id: str | None = None,
        arxiv_version: str | None = None,
        doi: str | None = None,
        source_url: str | None = None,
        original_url: str | None = None,
        source_kind: SourceKind | None = None,
        active_mode: RenderMode = "html",
        available_modes: list[RenderMode] | None = None,
        origin_pdf_path: str | None = None,
        tags: list[str] | None = None,
        collection_id: str | None = None,
        dedup_urls: Iterable[str | None] | None = None,
        dedup_title: str | None = None,
    ) -> PaperDetail:
        """Insert a paper, checking for identity matches atomically when dedup_urls is supplied."""
        pid = paper_id or new_id("pap")
        now = utc_now_iso()
        async with self.write_tx() as conn:
            if dedup_urls is not None:
                # Check again after BEGIN IMMEDIATE so competing imports cannot both insert.
                existing = await self.find_existing_paper(
                    canonical_key=canonical_key, arxiv_id=arxiv_id, doi=doi,
                    urls=dedup_urls, title=dedup_title, _conn=conn,
                )
                if existing is not None:
                    raise PaperAlreadyExistsError(existing)
            await conn.execute(
                """
                INSERT INTO papers (
                    id, canonical_key, input_raw, input_kind, title, title_zh, authors_json,
                    abstract_en, abstract_zh, year, venue, arxiv_id, arxiv_version, doi,
                    source_url, original_url, source_kind, active_mode, available_modes_json,
                    origin_pdf_path, tags_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pid,
                    canonical_key,
                    input_raw,
                    input_kind,
                    title or input_raw,
                    title_zh,
                    _json_dumps(authors or []),
                    abstract_en,
                    abstract_zh,
                    year,
                    venue,
                    arxiv_id,
                    arxiv_version,
                    doi,
                    source_url,
                    original_url,
                    source_kind,
                    active_mode,
                    _json_dumps(available_modes or []),
                    origin_pdf_path,
                    _json_dumps(tags or []),
                    now,
                    now,
                ),
            )
            if collection_id:
                await conn.execute(
                    "INSERT OR IGNORE INTO paper_collections (paper_id, collection_id, added_at) VALUES (?, ?, ?)",
                    (pid, collection_id, now),
                )
            cur = await conn.execute(
                f"SELECT {self._PAPER_SELECT_COLS} FROM papers p WHERE p.id = ?",
                (pid,),
            )
            row = await cur.fetchone()
            assert row is not None
            col_map = await self._fetch_collection_ids_map(conn, [pid])
            return self._row_to_paper_detail(row, collection_ids=col_map.get(pid, []))

    _PAPER_SELECT_COLS = """
        p.*,
        (
            SELECT j.progress
            FROM jobs j
            WHERE j.paper_id = p.id AND j.status IN ('queued', 'running')
            ORDER BY j.created_at DESC
            LIMIT 1
        ) AS active_job_progress
    """

    async def _read_paper_detail(
        self, conn: aiosqlite.Connection, row: aiosqlite.Row | None,
    ) -> PaperDetail | None:
        if row is None:
            return None
        paper_id = row["id"]
        collections = await self._fetch_collection_ids_map(conn, [paper_id])
        covers = await self._fetch_cover_image_urls(conn, [paper_id])
        return self._row_to_paper_detail(row, collections.get(paper_id), cover_image_url=covers.get(paper_id))

    async def _get_paper_row(self, conn: aiosqlite.Connection, paper_id: str) -> aiosqlite.Row | None:
        async with conn.execute(
            f"SELECT {self._PAPER_SELECT_COLS} FROM papers p WHERE p.id = ?",
            (paper_id,),
        ) as cur:
            return await cur.fetchone()

    async def get_paper(self, paper_id: str) -> PaperDetail | None:
        conn = self._require_read_conn()
        return await self._read_paper_detail(conn, await self._get_paper_row(conn, paper_id))

    async def get_paper_by_canonical_key(self, canonical_key: str) -> PaperDetail | None:
        return await self.find_existing_paper(canonical_key=canonical_key)

    async def get_paper_by_arxiv_id(self, arxiv_id: str) -> PaperDetail | None:
        return await self.find_existing_paper(arxiv_id=arxiv_id)

    async def get_paper_by_doi(self, doi: str) -> PaperDetail | None:
        return await self.find_existing_paper(doi=doi)

    async def get_paper_by_urls(self, urls: Iterable[str]) -> PaperDetail | None:
        return await self.find_existing_paper(urls=urls)

    async def get_paper_by_normalized_title(self, title: str) -> PaperDetail | None:
        return await self.find_existing_paper(title=title)

    async def install_community_edition(
        self, bundle: Bundle, paper_id: str, staging_dir: Path, *, upgrade: bool,
    ) -> tuple[Literal["imported", "existing", "upgraded"], str]:
        """Commit public content and its files together while retaining the local paper ID."""
        from .community.bundle import PAPER_FIELDS, ImportConflictError

        paper = bundle.paper
        destination = get_paper_dir(paper_id, self.asset_data_dir)
        backup = staging_dir.with_name("previous")

        async def install() -> tuple[Literal["imported", "existing", "upgraded"], str]:
            moved_old = False
            moved_new = False
            try:
                async with self.write_tx() as conn:
                    existing = await self.find_existing_paper(
                        canonical_key=bundle.canonical_key, arxiv_id=paper.arxiv_id, doi=paper.doi, _conn=conn,
                    )
                    if existing and (not upgrade or existing.community_revision == bundle.revision):
                        return "existing", existing.id
                    if existing:
                        active = await conn.execute_fetchall(
                            "SELECT 1 FROM jobs WHERE paper_id = ? AND status IN ('queued', 'running')", (existing.id,),
                        )
                        if active or existing.id != paper_id:
                            raise ImportConflictError("The local paper changed during import. Retry after its active work finishes.")

                    fields = paper.model_dump(mode="json", include=set(PAPER_FIELDS))
                    for name in ("canonical_key", "icon_rel_path", "cover_rel_path", "has_origin_pdf", "has_dual_pdf"):
                        fields.pop(name)
                    for name in (
                        "authors", "tags", "available_modes", "suggested_questions", "toc", "brief", "overview",
                        "insight", "front_matter",
                    ):
                        value = fields.pop(name)
                        fields[f"{name}_json"] = _json_dumps(value) if value is not None else None
                    fields.update(
                        source_origin="community", community_revision=bundle.revision,
                        community_contributor=bundle.contributor.github_login,
                        models_used_json=_json_dumps(bundle.contributor.models_used) if bundle.contributor.models_used else None,
                        icon_url=paper.icon_url, cover_image_url=paper.cover_image_url,
                        origin_pdf_path=str(destination / "origin.pdf") if paper.has_origin_pdf else None,
                        dual_pdf_path=str(destination / "dual.pdf") if paper.has_dual_pdf else None,
                        mono_pdf_path=None, tex_source_path=None, scoped_css_path=None,
                        quality_report_json=None, error_message=None, stage_label="社区精读",
                    )
                    if existing:
                        fields.pop("created_at")
                        assignments = ", ".join(f"{name} = ?" for name in fields)
                        await conn.execute(f"UPDATE papers SET {assignments} WHERE id = ?", (*fields.values(), paper_id))
                    else:
                        fields.update(
                            id=paper_id, canonical_key=bundle.canonical_key, input_raw=bundle.canonical_key,
                            input_kind="arxiv_id" if bundle.canonical_key.startswith("arxiv:") else "doi",
                        )
                        columns = ", ".join(fields)
                        placeholders = ", ".join("?" for _ in fields)
                        await conn.execute(f"INSERT INTO papers ({columns}) VALUES ({placeholders})", tuple(fields.values()))
                    await self._replace_paper_blocks_in_tx(
                        conn, paper_id, bundle.blocks, utc_now_iso(),
                        preserve_translation_state=False, update_counts=False,
                    )
                    await conn.execute("DELETE FROM paper_diagrams WHERE paper_id = ?", (paper_id,))
                    if bundle.diagram:
                        await self._upsert_diagram_in_tx(conn, bundle.diagram)
                    await self.reindex_paper_fts(paper_id, conn=conn)
                    if destination.exists():
                        destination.rename(backup)
                        moved_old = True
                    staging_dir.rename(destination)
                    moved_new = True
                return ("upgraded" if existing else "imported"), paper_id
            except BaseException:
                if moved_new:
                    destination.rename(staging_dir)
                if moved_old:
                    backup.rename(destination)
                raise

        # Let the transaction and its directory swap settle before the caller removes staging.
        task = asyncio.create_task(install())
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            await task
            raise

    async def find_existing_paper(
        self,
        *,
        canonical_key: str | None = None,
        arxiv_id: str | None = None,
        doi: str | None = None,
        urls: Iterable[str | None] = (),
        title: str | None = None,
        _conn: aiosqlite.Connection | None = None,
    ) -> PaperDetail | None:
        """Match stronger identifiers first and accept a title only when it identifies one row."""
        conn = _conn if _conn is not None else self._require_read_conn()

        def criteria() -> Iterator[tuple[str, tuple[str, ...], int]]:
            if canonical_key is not None:
                yield "p.canonical_key = ?", (canonical_key,), 1
            if arxiv_id is not None:
                predicate = "p.arxiv_id = ? COLLATE NOCASE" if "/" in arxiv_id else "p.arxiv_id = ?"
                yield predicate, (arxiv_id,), 1
            if doi_key := _paper_doi_key(doi):
                yield "paper_doi_key(p.doi) = ?", (doi_key,), 1
            if url_keys := tuple(dict.fromkeys(key for url in urls if (key := _paper_url_key(url)))):
                slots = ",".join("?" for _ in url_keys)
                yield (
                    f"paper_url_key(p.source_url) IN ({slots}) OR paper_url_key(p.original_url) IN ({slots})",
                    url_keys * 2,
                    1,
                )
            if title_key := _paper_title_key(title):
                yield "paper_title_key(p.title) = ?", (title_key,), 2

        for where, params, limit in criteria():
            async with conn.execute(
                f"SELECT {self._PAPER_SELECT_COLS} FROM papers p "
                f"WHERE {where} ORDER BY p.created_at, p.id LIMIT ?",
                (*params, limit),
            ) as cursor:
                rows = await cursor.fetchall()
            if rows:
                return await self._read_paper_detail(conn, rows[0]) if len(rows) == 1 else None
        return None

    async def list_papers(
        self,
        *,
        reading_status: ReadingStatus | None = None,
        starred: bool | None = None,
        collection_id: str | None = None,
        tag: str | None = None,
        pipeline_state: PaperPipelineState | None = None,
        sort: PaperSort | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[PaperSummary]:
        conn = self._require_read_conn()
        clauses: list[str] = []
        params: list[Any] = []
        join_sql = ""

        if collection_id:
            join_sql = "JOIN paper_collections pc ON pc.paper_id = p.id"
            clauses.append("pc.collection_id = ?")
            params.append(collection_id)
        if reading_status:
            clauses.append("p.reading_status = ?")
            params.append(reading_status)
        if starred is not None:
            clauses.append("p.starred = ?")
            params.append(1 if starred else 0)
        if pipeline_state:
            clauses.append("p.pipeline_state = ?")
            params.append(pipeline_state)
        if tag:
            clauses.append("EXISTS (SELECT 1 FROM json_each(p.tags_json) WHERE type = 'text' AND value = ?)")
            params.append(tag)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order_prefix = ""
        if sort == "last_read":
            order_prefix = "(p.last_opened_at IS NULL) ASC, p.last_opened_at DESC, "
        elif sort == "rating":
            order_prefix = "COALESCE(p.user_rating, p.ai_rating, 0) DESC, "
        elif sort == "year":
            order_prefix = "COALESCE(p.year, 0) DESC, "
        sql = f"""
            SELECT {self._PAPER_SELECT_COLS} FROM papers p
            {join_sql}
            {where_sql}
            ORDER BY {order_prefix}p.created_at DESC, p.id DESC
            LIMIT ? OFFSET ?
        """
        params.extend([limit, offset])
        cur = await conn.execute(sql, params)
        rows = await cur.fetchall()
        paper_ids = [r["id"] for r in rows]
        col_map = await self._fetch_collection_ids_map(conn, paper_ids)
        covers = await self._fetch_cover_image_urls(conn, paper_ids)
        return [
            self._row_to_paper_summary(row, col_map.get(row["id"]), cover_image_url=covers.get(row["id"]))
            for row in rows
        ]

    async def list_known_org_domains(self, *, exclude_paper_id: str | None = None) -> list[tuple[str, str]]:
        cursor = await self._require_read_conn().execute(
            """
            SELECT primary_org, org_domain FROM papers
            WHERE primary_org <> '' AND org_domain <> ''
                AND (:exclude_paper_id IS NULL OR id <> :exclude_paper_id)
            GROUP BY primary_org, org_domain
            ORDER BY COUNT(*) DESC, primary_org, org_domain
            """,
            {"exclude_paper_id": exclude_paper_id},
        )
        return [(row["primary_org"], row["org_domain"]) for row in await cursor.fetchall()]

    async def update_paper(
        self, paper_id: str, *, add_available_modes: tuple[RenderMode, ...] = (),
        block_replacement: tuple[list[PaperBlock] | None, list[PaperBlock]] | None = None,
        preserve_translation_state: bool = True,
        publish_assets: Callable[[], None] | None = None,
        data_dir: Path | None = None,
        require_idle: bool = False,
        mark_opened: bool = False,
        **fields: Any,
    ) -> PaperDetail | None:
        """Atomically update a subset of columns on `papers`."""
        if not fields and not mark_opened and not add_available_modes and block_replacement is None:
            return await self.get_paper(paper_id)
        if add_available_modes and "available_modes" in fields:
            raise ValueError("Cannot add and replace available modes in the same update")

        column_map: dict[str, tuple[str, Any]] = {}
        json_model_cols = {
            "quality_report": "quality_report_json",
            "brief": "brief_json",
            "overview": "overview_json",
            "insight": "insight_json",
            "front_matter": "front_matter_json",
        }
        json_list_cols = {
            "authors": "authors_json",
            "available_modes": "available_modes_json",
            "tags": "tags_json",
            "toc": "toc_json",
        }
        bool_cols = {"polish_ready", "polish_applied", "starred"}
        direct_cols = {
            "canonical_key",
            "title",
            "title_zh",
            "abstract_en",
            "abstract_zh",
            "year",
            "venue",
            "citation_count",
            "primary_org",
            "org_domain",
            "icon_url",
            "cover_image_url",
            "icon_kind",
            "ai_rating",
            "ai_rating_reason",
            "user_rating",
            "arxiv_id",
            "arxiv_version",
            "doi",
            "source_url",
            "original_url",
            "source_kind",
            "active_mode",
            "origin_pdf_path",
            "mono_pdf_path",
            "dual_pdf_path",
            "tex_source_path",
            "scoped_css_path",
            "pipeline_state",
            "stage_label",
            "total_blocks",
            "translated_blocks",
            "polished_blocks",
            "failed_blocks",
            "reading_status",
            "reading_progress",
            "last_scroll_anchor",
            "one_line_summary",
            "blog_md",
            "bibtex",
            "error_message",
        }

        for key, value in fields.items():
            if key in json_model_cols:
                col = json_model_cols[key]
                if key == "front_matter" and value is not None:
                    value = PaperFrontMatter.model_validate(value)
                serialized = (
                    value
                    if isinstance(value, PaperInsight)
                    else value.model_dump_json()
                    if hasattr(value, "model_dump_json")
                    else (_json_dumps(value) if value is not None else None)
                )
                column_map[col] = (col, serialized)
                if key == "brief":
                    questions = (
                        value.suggested_questions if isinstance(value, TranslationBrief)
                        else value.get("suggested_questions") if isinstance(value, dict) else None
                    )
                    if questions:
                        column_map["suggested_questions_json"] = ("suggested_questions_json", _json_dumps(questions))
            elif key in json_list_cols:
                col = json_list_cols[key]
                if isinstance(value, list):
                    converted = [
                        item.model_dump() if hasattr(item, "model_dump") else item
                        for item in value
                    ]
                    column_map[col] = (col, _json_dumps(converted))
                else:
                    column_map[col] = (col, _json_dumps(value or []))
            elif key in bool_cols:
                column_map[key] = (key, 1 if value else 0)
            elif key in direct_cols:
                column_map[key] = (key, value)
            else:
                raise ValueError(f"Unsupported paper column: {key!r}")

        now = utc_now_iso()
        replaced: list[PaperBlock] | None = None
        profile: PaperLayoutHints | None = None

        def sync_caches() -> None:
            if replaced is not None:
                _sync_block_caches(
                    get_paper_dir(paper_id, data_dir or self.db_path.parent),
                    [block.block_id for block in sorted(replaced, key=lambda block: block.order_index)],
                    sum(block.translatable for block in replaced),
                    profile=profile,
                )

        async with self.write_tx(after_commit=sync_caches if block_replacement is not None else None) as conn:
            if require_idle and await conn.execute_fetchall(
                "SELECT 1 FROM jobs WHERE paper_id = ? AND status IN ('queued', 'running')", (paper_id,),
            ):
                raise PaperStructureChangedError(paper_id)
            if block_replacement is not None:
                expected, replacement = block_replacement
                if not await conn.execute_fetchall("SELECT 1 FROM papers WHERE id = ?", (paper_id,)):
                    return None
                if expected is not None:
                    current = await conn.execute_fetchall(
                        "SELECT * FROM paper_blocks WHERE paper_id = ? ORDER BY order_index", (paper_id,),
                    )
                    if [self._row_to_block(row) for row in current] != expected:
                        raise PaperStructureChangedError(paper_id)
                if replacement != expected:
                    await self._replace_paper_blocks_in_tx(
                        conn, paper_id, replacement, now, preserve_translation_state=preserve_translation_state,
                    )
                    replaced = replacement
            if add_available_modes:
                rows = await conn.execute_fetchall(
                    "SELECT available_modes_json FROM papers WHERE id = ?", (paper_id,),
                )
                if not rows:
                    return None
                current = json.loads(rows[0]["available_modes_json"] or "[]")
                modes = list(dict.fromkeys([*current, *add_available_modes]))
                column_map["available_modes_json"] = ("available_modes_json", _json_dumps(modes))
            if isinstance(insight := fields.get("insight"), PaperInsight):
                # Generation can overlap re-extraction; check IDs again under the write lock.
                insight = insight.model_copy(deep=True)
                locations = list(insight_locations(insight))
                sections: dict[str, str | None] = {}
                if any(location.block_id for location in locations):
                    block_rows = await conn.execute_fetchall(
                        "SELECT block_id, section_id FROM paper_blocks WHERE paper_id = ?", (paper_id,),
                    )
                    sections = {row["block_id"]: row["section_id"] for row in block_rows}
                refs = [normalize_block_ref(location.block_id) if location.block_id else None
                        for location in locations]
                if any(ref is not None and ref not in sections for ref in refs):
                    current = await conn.execute_fetchall(
                        "SELECT * FROM paper_blocks WHERE paper_id = ?", (paper_id,),
                    )
                    InsightLandmarks(self._row_to_block(row) for row in current).anchor(insight)
                else:
                    for location, ref in zip(locations, refs, strict=True):
                        location.block_id = ref
                        location.section_id = sections.get(ref) if ref is not None else None
                column_map["insight_json"] = ("insight_json", insight.model_dump_json())
            if mark_opened:
                column_map["last_opened_at"] = ("last_opened_at", utc_now_iso(timespec="microseconds"))
            if "reading_progress" in fields and "reading_status" not in fields:
                rows = await conn.execute_fetchall("SELECT reading_status FROM papers WHERE id = ?", (paper_id,))
                if not rows:
                    return None
                status = rows[0]["reading_status"]
                progress = fields["reading_progress"]
                if status not in ("archived", "read"):
                    if progress >= READING_COMPLETE_PROGRESS:
                        column_map["reading_status"] = ("reading_status", "read")
                    elif status == "unread" and progress >= READING_STARTED_PROGRESS:
                        column_map["reading_status"] = ("reading_status", "reading")
            set_clauses = [f"{col} = ?" for col in column_map]
            set_clauses.append("updated_at = ?")
            values = [val for _, val in column_map.values()] + [now, paper_id]
            cur = await conn.execute(
                f"UPDATE papers SET {', '.join(set_clauses)} WHERE id = ?",
                values,
            )
            if cur.rowcount == 0:
                return None
            if replaced is not None:
                profile = await self._sync_derived_block_artifacts_in_tx(
                    conn, paper_id, replaced, data_dir=data_dir or self.db_path.parent,
                )
            if publish_assets is not None:
                publish_assets()
            updated_row = await self._get_paper_row(conn, paper_id)

        return await self._read_paper_detail(self._require_read_conn(), updated_row)

    async def list_paper_ids(self) -> set[str]:
        """Return all known paper IDs currently persisted in SQLite."""
        conn = self._require_read_conn()
        cur = await conn.execute("SELECT id FROM papers")
        return {str(row["id"]) for row in await cur.fetchall()}

    async def delete_paper(self, paper_id: str) -> bool:
        async with self.write_tx() as conn:
            await conn.execute("DELETE FROM paper_fts WHERE paper_id = ?", (paper_id,))
            cur = await conn.execute("DELETE FROM papers WHERE id = ?", (paper_id,))
            deleted = cur.rowcount > 0
        if deleted:
            await self._incremental_vacuum(2000)
        return deleted

    async def write_paper_cache(
        self, paper_id: str, write: Callable[[], object], *, data_dir: Path | None = None
    ) -> bool:
        """Check and write a small disk cache under the same lock as paper deletion."""
        async with self._write_lock:
            conn = self._require_write_conn()
            async with conn.execute("SELECT 1 FROM papers WHERE id = ?", (paper_id,)) as cur:
                if await cur.fetchone() is None:
                    return False
            paper_dir = get_paper_dir(paper_id, data_dir or self.db_path.parent)
            paper_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            rows = await conn.execute_fetchall(
                "SELECT block_id, translatable FROM paper_blocks WHERE paper_id = ? ORDER BY order_index", (paper_id,),
            )
            write()
            # Background generation may have started before the last structural update.
            _sync_block_caches(paper_dir, [row["block_id"] for row in rows], sum(row["translatable"] for row in rows))
            return True

    async def set_paper_suggested_questions(self, paper_id: str, questions: list[str]) -> None:
        """Persist starter questions without creating or overwriting a prescan brief."""
        async with self.write_tx() as conn:
            await conn.execute(
                """
                UPDATE papers
                SET suggested_questions_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (_json_dumps(questions), utc_now_iso(), paper_id),
            )

    async def record_translation_models(self, paper_id: str, stage: str, models: set[str]) -> None:
        """Merge observed model names without racing concurrent HTML and PDF work."""
        async with self.write_tx() as conn:
            rows = await conn.execute_fetchall("SELECT models_used_json FROM papers WHERE id = ?", (paper_id,))
            if rows:
                recorded = json.loads(rows[0]["models_used_json"] or "{}")
                previous = set(recorded.get(stage, "").split(", ")) - {""}
                recorded[stage] = ", ".join(sorted(previous | models))
                await conn.execute("UPDATE papers SET models_used_json = ? WHERE id = ?", (_json_dumps(recorded), paper_id))

    async def set_community_pr_url(self, paper_id: str, pr_url: str) -> None:
        async with self.write_tx() as conn:
            await conn.execute("UPDATE papers SET community_pr_url = ? WHERE id = ?", (pr_url, paper_id))

    async def get_paper_diagram(self, paper_id: str) -> DiagramResponse | None:
        conn = self._require_read_conn()
        cur = await conn.execute("SELECT * FROM paper_diagrams WHERE paper_id = ?", (paper_id,))
        row = await cur.fetchone()
        if row is None:
            return None
        fields = dict(row)
        fields["nodes"] = json.loads(fields.pop("nodes_json"))
        fields["generated_at"] = fields["updated_at"]
        return DiagramResponse.model_validate(fields)

    async def upsert_paper_diagram(self, diagram: DiagramResponse) -> None:
        async with self.write_tx() as conn:
            await self._upsert_diagram_in_tx(conn, diagram)

    async def _upsert_diagram_in_tx(self, conn: aiosqlite.Connection, diagram: DiagramResponse) -> None:
        live_ids = set()
        if any(node.block_id for node in diagram.nodes):
            live_ids = {
                row["block_id"] for row in await conn.execute_fetchall(
                    "SELECT block_id FROM paper_blocks WHERE paper_id = ?", (diagram.paper_id,),
                )
            }
        nodes = self._prune_diagram_anchors(diagram.nodes, live_ids)
        await conn.execute(
            """
            INSERT INTO paper_diagrams (
                paper_id, title, summary, mermaid_code, visual_kind, visual_html,
                nodes_json, model_used, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(paper_id) DO UPDATE SET
                title = excluded.title, summary = excluded.summary,
                mermaid_code = excluded.mermaid_code, visual_kind = excluded.visual_kind,
                visual_html = excluded.visual_html, nodes_json = excluded.nodes_json,
                model_used = excluded.model_used, updated_at = excluded.updated_at
            """,
            (
                diagram.paper_id,
                diagram.title,
                diagram.summary,
                diagram.mermaid_code,
                diagram.visual_kind,
                diagram.visual_html,
                _json_dumps([node.model_dump() for node in nodes]),
                diagram.model_used,
                diagram.updated_at or diagram.generated_at or utc_now_iso(),
            ),
        )

    # -----------------------------------------------------------------------
    # Paper Blocks CRUD (immutable EN + atomic mutable ZH)
    # -----------------------------------------------------------------------

    async def replace_paper_blocks(
        self, paper_id: str, blocks: list[PaperBlock], *, preserve_translation_state: bool = False,
        expected_blocks: list[PaperBlock] | None = None,
        **paper_updates: Any,
    ) -> PaperDetail | None:
        """Replace extracted blocks and publish accompanying paper metadata together."""
        return await self.update_paper(
            paper_id, block_replacement=(expected_blocks, blocks),
            preserve_translation_state=preserve_translation_state, **paper_updates,
        )

    async def _replace_paper_blocks_in_tx(
        self, conn: aiosqlite.Connection, paper_id: str, blocks: list[PaperBlock], now: str,
        *, preserve_translation_state: bool, update_counts: bool = True,
    ) -> None:
        if preserve_translation_state:
            live_versions = {block.block_id: block.version for block in blocks}
            anchors = await conn.execute_fetchall(
                """SELECT annotations.block_id, paper_blocks.version
                   FROM annotations JOIN paper_blocks USING (paper_id, block_id)
                   WHERE paper_id = ?""", (paper_id,),
            )
            if any(live_versions.get(row["block_id"]) != row["version"] for row in anchors):
                raise PaperStructureChangedError(paper_id)
        rows = [
            (
                paper_id,
                b.block_id,
                b.order_index,
                b.section_id,
                b.section_title,
                b.section_level,
                b.kind,
                1 if b.translatable else 0,
                1 if b.span_full_width else 0,
                b.dom_tag,
                _json_dumps(b.dom_attrs),
                b.en_html,
                b.en_text,
                b.en_plain or render_plain_with_placeholders(b.en_text, b.placeholders),
                _json_dumps([p.model_dump() for p in b.placeholders]),
                b.draft_zh,
                b.draft_zh_html,
                b.polished_zh,
                b.polished_zh_html,
                b.active_zh_version,
                b.status if b.translatable else "skipped",
                _json_dumps(b.qa_flags),
                b.retry_count,
                b.version,
                b.updated_at or now,
            )
            for b in blocks
        ]
        translatable_total = sum(1 for b in blocks if b.translatable)

        await conn.execute("DELETE FROM paper_blocks WHERE paper_id = ?", (paper_id,))
        await conn.executemany(
            """
            INSERT INTO paper_blocks (
                paper_id, block_id, order_index, section_id, section_title, section_level,
                kind, translatable, span_full_width, dom_tag, dom_attrs_json,
                en_html, en_text, en_plain, placeholders_json,
                draft_zh, draft_zh_html, polished_zh, polished_zh_html,
                active_zh_version, status, qa_flags_json, retry_count, version, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        if not update_counts:
            return
        if preserve_translation_state:
            await self._recompute_counts_in_tx(conn, paper_id, now)
        else:
            await conn.execute(
                """
                UPDATE papers
                SET total_blocks = ?, translated_blocks = 0, polished_blocks = 0,
                    failed_blocks = 0, polish_ready = 0, polish_applied = 0, updated_at = ?
                WHERE id = ?
                """,
                (translatable_total, now, paper_id),
            )

    @staticmethod
    def _prune_diagram_anchors(nodes: list[DiagramNodeInfo], live_ids: set[str]) -> list[DiagramNodeInfo]:
        return [
            node.model_copy(update={"block_id": None}) if node.block_id and node.block_id not in live_ids else node
            for node in nodes
        ]

    async def _sync_derived_block_artifacts_in_tx(
        self, conn: aiosqlite.Connection, paper_id: str, blocks: list[PaperBlock], *, data_dir: Path,
    ) -> PaperLayoutHints | None:
        from .sources.front_matter import paper_pdf_path
        from .sources.layout_enricher import analyze_pdf_layout_profile

        [row] = await conn.execute_fetchall("SELECT * FROM papers WHERE id = ?", (paper_id,))
        if row["insight_json"] is not None:
            insight = self._parse_paper_insight(paper_id, row["insight_json"])
            if insight is not None:
                InsightLandmarks(blocks).anchor(insight)
                await conn.execute(
                    "UPDATE papers SET insight_json = ? WHERE id = ?",
                    (insight.model_dump_json(), paper_id),
                )
        await conn.execute(
            """
            UPDATE papers SET last_scroll_anchor = NULL
            WHERE id = ? AND last_scroll_anchor IS NOT NULL AND NOT EXISTS (
                SELECT 1 FROM paper_blocks WHERE paper_id = papers.id AND block_id = papers.last_scroll_anchor
            )
            """, (paper_id,),
        )
        diagram = await conn.execute_fetchall("SELECT nodes_json FROM paper_diagrams WHERE paper_id = ?", (paper_id,))
        if diagram:
            nodes = [DiagramNodeInfo.model_validate(node) for node in json.loads(diagram[0]["nodes_json"])]
            pruned = self._prune_diagram_anchors(nodes, {block.block_id for block in blocks})
            if pruned != nodes:
                await conn.execute(
                    "UPDATE paper_diagrams SET nodes_json = ? WHERE paper_id = ?",
                    (_json_dumps([node.model_dump() for node in pruned]), paper_id),
                )
        paper = self._row_to_paper_detail(row)
        await self.reindex_paper_fts(paper_id, conn=conn)
        if pdf_path := paper_pdf_path(paper, data_dir):
            return await asyncio.to_thread(analyze_pdf_layout_profile, pdf_path, blocks, paper_id=paper_id)
        return None

    async def reconcile_paper_pdf_toc(self, paper_id: str, pdf_path: Path) -> bool:
        """Reconcile a late PDF outline against the current blocks and translation progress."""
        from .sources.dom_extractor import reconcile_toc_with_pdf_outline

        async with self.write_tx() as conn:
            rows = await conn.execute_fetchall("SELECT toc_json FROM papers WHERE id = ?", (paper_id,))
            if not rows:
                return False
            blocks = [self._row_to_block(row) for row in await conn.execute_fetchall(
                "SELECT * FROM paper_blocks WHERE paper_id = ? ORDER BY order_index", (paper_id,),
            )]
            previous = [TocItem.model_validate(item) for item in json.loads(rows[0]["toc_json"] or "[]")]
            toc = await asyncio.to_thread(reconcile_toc_with_pdf_outline, blocks, previous, pdf_path=pdf_path)
            if toc == previous:
                return False
            await conn.execute(
                "UPDATE papers SET toc_json = ?, updated_at = ? WHERE id = ?",
                (_json_dumps([item.model_dump() for item in toc]), utc_now_iso(), paper_id),
            )
            return True

    async def list_blocks(self, paper_id: str) -> list[PaperBlock]:
        conn = self._require_read_conn()
        cur = await conn.execute(
            "SELECT * FROM paper_blocks WHERE paper_id = ? ORDER BY order_index ASC",
            (paper_id,),
        )
        return [self._row_to_block(row) for row in await cur.fetchall()]

    async def list_failed_block_ids(self, paper_id: str) -> set[str]:
        conn = self._require_read_conn()
        cur = await conn.execute(
            "SELECT block_id FROM paper_blocks WHERE paper_id = ? AND translatable = 1 AND status = 'failed'",
            (paper_id,),
        )
        return {row["block_id"] for row in await cur.fetchall()}

    async def get_block(self, paper_id: str, block_id: str) -> PaperBlock | None:
        conn = self._require_read_conn()
        cur = await conn.execute(
            "SELECT * FROM paper_blocks WHERE paper_id = ? AND block_id = ?",
            (paper_id, block_id),
        )
        row = await cur.fetchone()
        return self._row_to_block(row) if row else None

    async def get_block_window(
        self, paper_id: str, block_id: str, radius: int = 2
    ) -> list[PaperBlock]:
        """Fetch only the target block and ±radius neighbors by `order_index` without scanning all blocks."""
        conn = self._require_read_conn()
        target_cur = await conn.execute(
            "SELECT * FROM paper_blocks WHERE paper_id = ? AND block_id = ?",
            (paper_id, block_id),
        )
        target_row = await target_cur.fetchone()
        if not target_row:
            return []

        target_order = int(target_row["order_index"])
        clamped_radius = max(0, int(radius))
        if clamped_radius == 0:
            return [self._row_to_block(target_row)]

        prev_cur = await conn.execute(
            """
            SELECT * FROM paper_blocks
            WHERE paper_id = ? AND order_index < ?
            ORDER BY order_index DESC
            LIMIT ?
            """,
            (paper_id, target_order, clamped_radius),
        )
        prev_rows = list(reversed(await prev_cur.fetchall()))

        next_cur = await conn.execute(
            """
            SELECT * FROM paper_blocks
            WHERE paper_id = ? AND order_index > ?
            ORDER BY order_index ASC
            LIMIT ?
            """,
            (paper_id, target_order, clamped_radius),
        )
        next_rows = await next_cur.fetchall()

        return [
            *(self._row_to_block(r) for r in prev_rows),
            self._row_to_block(target_row),
            *(self._row_to_block(r) for r in next_rows),
        ]

    async def get_blocks_by_ids(
        self, paper_id: str, block_ids: list[str]
    ) -> list[PaperBlock]:
        """Fetch a targeted subset of blocks ordered by `order_index`."""
        unique_ids = list(dict.fromkeys(bid for bid in block_ids if bid))
        if not unique_ids:
            return []
        conn = self._require_read_conn()
        placeholders = ",".join("?" for _ in unique_ids)
        cur = await conn.execute(
            f"""
            SELECT * FROM paper_blocks
            WHERE paper_id = ? AND block_id IN ({placeholders})
            ORDER BY order_index ASC
            """,
            (paper_id, *unique_ids),
        )
        return [self._row_to_block(row) for row in await cur.fetchall()]

    async def list_block_previews(self, paper_id: str) -> list[dict[str, Any]]:
        """Lightweight SQL projection omitting heavy HTML/placeholder payloads."""
        conn = self._require_read_conn()
        toc_cur = await conn.execute(
            "SELECT toc_json FROM papers WHERE id = ?",
            (paper_id,),
        )
        toc_row = await toc_cur.fetchone()
        section_zh_map: dict[str, str] = {}
        if toc_row and toc_row["toc_json"]:
            try:
                for item in json.loads(toc_row["toc_json"]):
                    if isinstance(item, dict) and item.get("section_id") and item.get("title_zh"):
                        section_zh_map[str(item["section_id"])] = str(item["title_zh"])
            except Exception:
                pass

        cur = await conn.execute(
            """
            SELECT
                block_id,
                order_index,
                section_id,
                section_title,
                kind,
                translatable,
                en_plain,
                draft_zh,
                polished_zh,
                active_zh_version
            FROM paper_blocks
            WHERE paper_id = ?
            ORDER BY order_index ASC
            """,
            (paper_id,),
        )
        rows = await cur.fetchall()
        previews: list[dict[str, Any]] = []
        for row in rows:
            sid = row["section_id"]
            previews.append(
                {
                    "block_id": row["block_id"],
                    "order_index": int(row["order_index"]),
                    "section_id": sid,
                    "section_title_en": row["section_title"] or "",
                    "section_title_zh": section_zh_map.get(sid) if sid else None,
                    "kind": row["kind"],
                    "translatable": bool(row["translatable"]),
                    "en_plain": row["en_plain"] or "",
                    "draft_zh": row["draft_zh"],
                    "polished_zh": row["polished_zh"],
                    "active_zh_version": row["active_zh_version"] or "draft",
                }
            )
        return previews

    async def count_translatable_blocks(self, paper_id: str) -> int:
        conn = self._require_read_conn()
        cur = await conn.execute(
            "SELECT COUNT(*) AS cnt FROM paper_blocks WHERE paper_id = ? AND translatable = 1",
            (paper_id,),
        )
        row = await cur.fetchone()
        return int(row["cnt"] or 0) if row else 0

    async def count_papers(self) -> int:
        conn = self._require_read_conn()
        cur = await conn.execute("SELECT COUNT(*) AS cnt FROM papers")
        row = await cur.fetchone()
        return int(row["cnt"] or 0) if row else 0

    async def _recompute_counts_in_tx(
        self, conn: aiosqlite.Connection, paper_id: str, now: str
    ) -> dict[str, int]:
        cur = await conn.execute(
            """
            SELECT
                SUM(CASE WHEN translatable = 1 THEN 1 ELSE 0 END) AS total_blocks,
                SUM(CASE WHEN translatable = 1 AND draft_zh IS NOT NULL THEN 1 ELSE 0 END) AS translated_blocks,
                SUM(CASE WHEN translatable = 1 AND polished_zh IS NOT NULL THEN 1 ELSE 0 END) AS polished_blocks,
                SUM(CASE WHEN translatable = 1 AND status = 'failed' THEN 1 ELSE 0 END) AS failed_blocks
            FROM paper_blocks
            WHERE paper_id = ?
            """,
            (paper_id,),
        )
        row = await cur.fetchone()
        counts = {
            "total_blocks": int(row["total_blocks"] or 0),
            "translated_blocks": int(row["translated_blocks"] or 0),
            "polished_blocks": int(row["polished_blocks"] or 0),
            "failed_blocks": int(row["failed_blocks"] or 0),
        }
        await conn.execute(
            """
            UPDATE papers
            SET total_blocks = ?, translated_blocks = ?, polished_blocks = ?,
                failed_blocks = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                counts["total_blocks"],
                counts["translated_blocks"],
                counts["polished_blocks"],
                counts["failed_blocks"],
                now,
                paper_id,
            ),
        )
        return counts

    async def update_block_draft(
        self,
        paper_id: str,
        block_id: str,
        *,
        draft_zh: str,
        draft_zh_html: str,
        status: str = "draft",
        qa_flags: list[str] | None = None,
    ) -> PaperBlock | None:
        """Atomically persist Stage 3 draft translation for a single block and update FTS5."""
        blocks = await self._update_blocks_zh_batch(
            paper_id, [(block_id, draft_zh, draft_zh_html, qa_flags or [])],
            version="draft", status=status, apply_immediately=True,
        )
        return blocks[0] if blocks else None

    async def update_blocks_draft_batch(
        self, paper_id: str, items: list[tuple[str, str, str, list[str]]],
    ) -> list[PaperBlock]:
        """Persist a draft batch of `(block_id, zh, html, qa_flags)` and refresh its FTS rows."""
        return await self._update_blocks_zh_batch(
            paper_id, items, version="draft", status="draft", apply_immediately=True,
        )

    async def update_block_polished(
        self,
        paper_id: str,
        block_id: str,
        *,
        polished_zh: str,
        polished_zh_html: str,
        qa_flags: list[str] | None = None,
        apply_immediately: bool = False,
    ) -> PaperBlock | None:
        """Atomically persist Stage 4 polished translation without clobbering active draft unless requested."""
        blocks = await self.update_blocks_polished_batch(
            paper_id, [(block_id, polished_zh, polished_zh_html, qa_flags or [])],
            apply_immediately=apply_immediately,
        )
        return blocks[0] if blocks else None

    async def update_blocks_polished_batch(
        self,
        paper_id: str,
        items: list[tuple[str, str, str, list[str]]],
        *,
        apply_immediately: bool = False,
    ) -> list[PaperBlock]:
        """Persist a polish batch of `(block_id, zh, html, qa_flags)` without changing active drafts by default."""
        return await self._update_blocks_zh_batch(
            paper_id, items, version="polished", status="polished",
            apply_immediately=apply_immediately,
        )

    async def _update_blocks_zh_batch(
        self,
        paper_id: str,
        items: list[tuple[str, str, str, list[str]]],
        *,
        version: Literal["draft", "polished"],
        status: str,
        apply_immediately: bool,
    ) -> list[PaperBlock]:
        if not items:
            return []
        now = utc_now_iso()
        promote = "active_zh_version = 'polished'," if version == "polished" and apply_immediately else ""
        bump = "version = version + 1," if apply_immediately else ""
        rows: list[aiosqlite.Row] = []
        async with self.write_tx() as conn:
            for block_id, zh, html, qa_flags in items:
                async with conn.execute(
                    f"""
                    UPDATE paper_blocks
                    SET {version}_zh = ?, {version}_zh_html = ?, status = ?, qa_flags_json = ?,
                        {promote} {bump} updated_at = ?
                    WHERE paper_id = ? AND block_id = ? AND translatable = 1
                    RETURNING *
                    """,
                    (zh, html, status, _json_dumps(qa_flags), now, paper_id, block_id),
                ) as cur:
                    if (row := await cur.fetchone()) is not None:
                        rows.append(row)
            if rows and apply_immediately:
                await conn.executemany(
                    "DELETE FROM paper_fts WHERE paper_id = ? AND block_id = ? AND field = 'zh'",
                    [(paper_id, row["block_id"]) for row in rows],
                )
                await conn.executemany(
                    """
                    INSERT INTO paper_fts (paper_id, block_id, field, section_title, content)
                    VALUES (?, ?, 'zh', ?, ?)
                    """,
                    [
                        (paper_id, row["block_id"], row["section_title"], plain)
                        for row in rows
                        if (plain := render_plain_with_placeholders(row[f"{version}_zh"], row["placeholders_json"]))
                    ],
                )
            if rows:
                await self._recompute_counts_in_tx(conn, paper_id, now)
        return [self._row_to_block(row) for row in rows]

    async def update_block_status(
        self,
        paper_id: str,
        block_id: str,
        *,
        status: str | None,
        qa_flags: list[str] | None = None,
        increment_retry: bool = False,
    ) -> PaperBlock | None:
        now = utc_now_iso()
        status_sql = "status = ?," if status is not None else ""
        retry_sql = "retry_count = retry_count + 1," if increment_retry else ""
        flags_sql = "qa_flags_json = ?," if qa_flags is not None else ""
        params: list[Any] = [status] if status is not None else []
        if qa_flags is not None:
            params.append(_json_dumps(qa_flags))
        params.extend([now, paper_id, block_id])

        async with self.write_tx() as conn:
            cur = await conn.execute(
                f"""
                UPDATE paper_blocks
                SET {status_sql} {flags_sql} {retry_sql} updated_at = ?
                WHERE paper_id = ? AND block_id = ? AND translatable = 1
                """,
                params,
            )
            if cur.rowcount == 0:
                return None
            if status is not None:
                await self._recompute_counts_in_tx(conn, paper_id, now)
        return await self.get_block(paper_id, block_id)

    async def apply_polished_blocks(
        self, paper_id: str, block_ids: list[str] | None = None, *, data_dir: Path | None = None,
    ) -> int:
        """Promote validated `polished_zh` to `active_zh_version='polished'` on user confirmation."""
        from .sources.dom_extractor import (
            reconcile_toc_with_pdf_outline,
            update_toc_progress,
        )
        from .sources.front_matter import paper_pdf_path

        now = utc_now_iso()
        async with self.write_tx() as conn:
            if block_ids is not None:
                if not block_ids:
                    return 0
                placeholders = ",".join("?" for _ in block_ids)
                cur = await conn.execute(
                    f"""
                    UPDATE paper_blocks
                    SET active_zh_version = 'polished',
                        version = version + 1,
                        updated_at = ?
                    WHERE paper_id = ? AND block_id IN ({placeholders})
                      AND polished_zh IS NOT NULL AND polished_zh_html IS NOT NULL
                      AND active_zh_version != 'polished'
                    """,
                    (now, paper_id, *block_ids),
                )
            else:
                cur = await conn.execute(
                    """
                    UPDATE paper_blocks
                    SET active_zh_version = 'polished',
                        version = version + 1,
                        updated_at = ?
                    WHERE paper_id = ?
                      AND polished_zh IS NOT NULL AND polished_zh_html IS NOT NULL
                      AND active_zh_version != 'polished'
                    """,
                    (now, paper_id),
                )
            updated = cur.rowcount

            # Failed polish leaves the validated draft in place, typically with status='draft'.
            counts_cur = await conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(polished_zh IS NOT NULL AND polished_zh_html IS NOT NULL AND status != 'failed') AS polished,
                    SUM(active_zh_version != 'polished') AS remaining
                FROM paper_blocks
                WHERE paper_id = ? AND translatable = 1
                """,
                (paper_id,),
            )
            counts_row = await counts_cur.fetchone()
            polish_applied = int(counts_row["total"] > 0 and counts_row["total"] == counts_row["polished"]
                                 and counts_row["remaining"] == 0)

            paper_cur = await conn.execute("SELECT * FROM papers WHERE id = ?", (paper_id,))
            paper_row = await paper_cur.fetchone()
            if paper_row is not None:
                new_title_zh = paper_row["title_zh"]
                new_abstract_zh = paper_row["abstract_zh"]
                old_toc = [TocItem.model_validate(item) for item in json.loads(paper_row["toc_json"] or "[]")]

                # Refresh title_zh from promoted polished title block
                title_cur = await conn.execute(
                    """
                    SELECT polished_zh, placeholders_json FROM paper_blocks
                    WHERE paper_id = ? AND kind = 'title'
                      AND active_zh_version = 'polished' AND polished_zh IS NOT NULL
                    ORDER BY order_index ASC LIMIT 1
                    """,
                    (paper_id,),
                )
                title_blk = await title_cur.fetchone()
                if title_blk and title_blk["polished_zh"]:
                    cleaned_title = render_plain_with_placeholders(
                        title_blk["polished_zh"], title_blk["placeholders_json"]
                    )
                    if cleaned_title:
                        new_title_zh = cleaned_title

                # Refresh abstract_zh when any abstract block has been promoted to polished
                abs_cur = await conn.execute(
                    """
                    SELECT active_zh_version, draft_zh, polished_zh, placeholders_json FROM paper_blocks
                    WHERE paper_id = ? AND kind = 'abstract'
                    ORDER BY order_index ASC
                    """,
                    (paper_id,),
                )
                abs_rows = await abs_cur.fetchall()
                if any(r["active_zh_version"] == "polished" and r["polished_zh"] for r in abs_rows):
                    abs_parts: list[str] = []
                    for r in abs_rows:
                        raw_zh = (
                            r["polished_zh"]
                            if r["active_zh_version"] == "polished" and r["polished_zh"]
                            else r["draft_zh"]
                        )
                        if raw_zh:
                            plain = render_plain_with_placeholders(raw_zh, r["placeholders_json"])
                            if plain:
                                abs_parts.append(plain)
                    if abs_parts:
                        new_abstract_zh = "\n\n".join(abs_parts)

                blocks_cur = await conn.execute("SELECT * FROM paper_blocks WHERE paper_id = ?", (paper_id,))
                blocks = [self._row_to_block(row) for row in await blocks_cur.fetchall()]
                toc_items = update_toc_progress(blocks, old_toc)
                abstract_ids = {block.block_id for block in blocks if block.kind == "abstract"}
                if (
                    not toc_items or len(toc_items) != len(old_toc)
                    or (abstract_ids and not any(item.first_block_id in abstract_ids for item in toc_items))
                ):
                    toc_items = await asyncio.to_thread(
                        reconcile_toc_with_pdf_outline, blocks, old_toc,
                        pdf_path=paper_pdf_path(self._row_to_paper_detail(paper_row), data_dir or self.db_path.parent),
                    )

                await conn.execute(
                    """
                    UPDATE papers
                    SET title_zh = ?,
                        abstract_zh = ?,
                        toc_json = ?,
                        polish_applied = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        new_title_zh,
                        new_abstract_zh,
                        _json_dumps([item.model_dump() for item in toc_items]),
                        polish_applied,
                        now,
                        paper_id,
                    ),
                )

                # Refresh title & abstract FTS5 entries
                await conn.execute(
                    "DELETE FROM paper_fts WHERE paper_id = ? AND field IN ('title', 'abstract')",
                    (paper_id,),
                )
                title_blob = " ".join(
                    part for part in (paper_row["title"], new_title_zh or "") if part
                ).strip()
                if title_blob:
                    await conn.execute(
                        """
                        INSERT INTO paper_fts (paper_id, block_id, field, section_title, content)
                        VALUES (?, NULL, 'title', 'Title', ?)
                        """,
                        (paper_id, title_blob),
                    )
                abstract_blob = " ".join(
                    part for part in (paper_row["abstract_en"] or "", new_abstract_zh or "") if part
                ).strip()
                if abstract_blob:
                    await conn.execute(
                        """
                        INSERT INTO paper_fts (paper_id, block_id, field, section_title, content)
                        VALUES (?, NULL, 'abstract', 'Abstract', ?)
                        """,
                        (paper_id, abstract_blob),
                    )

            # Refresh zh FTS entries for newly applied blocks
            fts_cur = await conn.execute(
                """
                SELECT block_id, section_title, polished_zh, placeholders_json FROM paper_blocks
                WHERE paper_id = ? AND active_zh_version = 'polished' AND polished_zh IS NOT NULL
                """,
                (paper_id,),
            )
            for row in await fts_cur.fetchall():
                await conn.execute(
                    "DELETE FROM paper_fts WHERE paper_id = ? AND block_id = ? AND field = 'zh'",
                    (paper_id, row["block_id"]),
                )
                zh_plain = render_plain_with_placeholders(
                    row["polished_zh"], row["placeholders_json"]
                )
                if zh_plain:
                    await conn.execute(
                        """
                        INSERT INTO paper_fts (paper_id, block_id, field, section_title, content)
                        VALUES (?, ?, 'zh', ?, ?)
                        """,
                        (paper_id, row["block_id"], row["section_title"], zh_plain),
                    )
            return updated

    # -----------------------------------------------------------------------
    # Jobs CRUD (with partial unique index enforcement)
    # -----------------------------------------------------------------------

    async def create_job(
        self,
        paper_id: str,
        *,
        job_type: JobType = "ingest_and_translate",
        payload: dict[str, Any] | None = None,
        stage_label: str = "排队等待处理",
        require_idle: bool = False,
    ) -> JobState:
        jid = new_id("job")
        now = utc_now_iso()
        try:
            async with self.write_tx() as conn:
                if require_idle:
                    cur = await conn.execute("SELECT 1 FROM jobs WHERE status IN ('queued', 'running') LIMIT 1")
                    if await cur.fetchone() is not None:
                        raise ActiveJobExistsError("Background PDF work requires an idle job queue")
                await conn.execute(
                    """
                    INSERT INTO jobs (
                        id, paper_id, job_type, status, stage, stage_label,
                        progress, payload_json, created_at, updated_at
                    ) VALUES (?, ?, ?, 'queued', 'queued', ?, 0.0, ?, ?, ?)
                    """,
                    (jid, paper_id, job_type, stage_label, _json_dumps(payload or {}), now, now),
                )
                cur = await conn.execute("SELECT * FROM jobs WHERE id = ?", (jid,))
                row = await cur.fetchone()
                assert row is not None
                job = self._row_to_job(row)
        except sqlite3.IntegrityError as exc:
            if "idx_jobs_active_paper" in str(exc) or "UNIQUE constraint failed: jobs.paper_id" in str(exc):
                raise ActiveJobExistsError(
                    f"Paper {paper_id!r} already has an active queued or running job"
                ) from exc
            raise
        return job

    async def get_job(self, job_id: str) -> JobState | None:
        conn = self._require_read_conn()
        cur = await conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,))
        row = await cur.fetchone()
        return self._row_to_job(row) if row else None

    async def get_active_job_for_paper(self, paper_id: str) -> JobState | None:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT * FROM jobs
            WHERE paper_id = ? AND status IN ('queued', 'running')
            ORDER BY created_at DESC LIMIT 1
            """,
            (paper_id,),
        )
        row = await cur.fetchone()
        return self._row_to_job(row) if row else None

    async def list_recent_idle_html_paper_ids(self, *, limit: int) -> list[str]:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT p.id FROM papers p WHERE p.pipeline_state IN ('completed', 'partial')
              AND p.source_origin != 'community'
              AND EXISTS (SELECT 1 FROM json_each(p.available_modes_json) WHERE value = 'html')
              AND NOT EXISTS (
                  SELECT 1 FROM jobs j WHERE j.paper_id = p.id AND j.status IN ('queued', 'running')
              )
            ORDER BY p.updated_at DESC, p.rowid DESC LIMIT ?
            """,
            (limit,),
        )
        return [row["id"] for row in await cur.fetchall()]

    async def list_idle_html_paper_ids_missing_dual_pdf(self, *, limit: int) -> list[str]:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT p.id FROM papers p WHERE p.pipeline_state IN ('completed', 'partial')
              AND p.translated_blocks > 0
              AND p.source_origin != 'community'
              AND (p.dual_pdf_path IS NULL OR p.dual_pdf_path = '')
              AND p.origin_pdf_path IS NOT NULL AND p.origin_pdf_path != ''
              AND EXISTS (SELECT 1 FROM json_each(p.available_modes_json) WHERE value = 'html')
              AND NOT EXISTS (
                  SELECT 1 FROM jobs j WHERE j.paper_id = p.id AND j.status IN ('queued', 'running')
              )
            ORDER BY p.updated_at DESC, p.rowid DESC LIMIT ?
            """,
            (limit,),
        )
        return [row["id"] for row in await cur.fetchall()]

    async def list_jobs(
        self,
        *,
        paper_id: str | None = None,
        status: JobStatus | None = None,
        limit: int = 50,
    ) -> list[JobState]:
        conn = self._require_read_conn()
        clauses: list[str] = []
        params: list[Any] = []
        if paper_id:
            clauses.append("paper_id = ?")
            params.append(paper_id)
        if status:
            clauses.append("status = ?")
            params.append(status)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        cur = await conn.execute(
            f"SELECT * FROM jobs {where_sql} ORDER BY created_at DESC, rowid DESC LIMIT ?",
            params,
        )
        return [self._row_to_job(r) for r in await cur.fetchall()]

    async def update_job(self, job_id: str, **fields: Any) -> JobState | None:
        if not fields:
            return await self.get_job(job_id)

        allowed = {
            "status",
            "stage",
            "stage_label",
            "progress",
            "total_steps",
            "completed_steps",
            "failed_steps",
            "error_message",
            "started_at",
            "finished_at",
        }
        set_clauses: list[str] = []
        params: list[Any] = []
        for k, v in fields.items():
            if k == "payload":
                set_clauses.append("payload_json = ?")
                params.append(_json_dumps(v or {}))
            elif k == "progress":
                set_clauses.append("progress = MAX(progress, ?)")
                params.append(max(0.0, min(1.0, v)))
            elif k in allowed:
                set_clauses.append(f"{k} = ?")
                params.append(v)
            else:
                raise ValueError(f"Unsupported job column: {k!r}")

        now = utc_now_iso()
        set_clauses.append("updated_at = ?")
        params.extend([now, job_id])

        async with self.write_tx() as conn:
            cur = await conn.execute(
                f"UPDATE jobs SET {', '.join(set_clauses)} WHERE id = ?",
                params,
            )
            if cur.rowcount == 0:
                return None
        return await self.get_job(job_id)

    async def claim_next_queued_job(self, *, exclude_paper_ids: tuple[str, ...] = ()) -> JobState | None:
        """Atomically claim the oldest queued job whose paper has no settling worker."""
        now = utc_now_iso()
        excluded = ""
        if exclude_paper_ids:
            placeholders = ", ".join("?" for _ in exclude_paper_ids)
            excluded = f" AND paper_id NOT IN ({placeholders})"
        async with self.write_tx() as conn:
            cur = await conn.execute(
                f"SELECT id FROM jobs WHERE status = 'queued'{excluded} ORDER BY created_at ASC LIMIT 1",
                exclude_paper_ids,
            )
            row = await cur.fetchone()
            if not row:
                return None
            jid = row["id"]
            await conn.execute(
                """
                UPDATE jobs
                SET status = 'running', started_at = COALESCE(started_at, ?), updated_at = ?
                WHERE id = ?
                """,
                (now, now, jid),
            )
        return await self.get_job(jid)

    # -----------------------------------------------------------------------
    # Annotations CRUD
    # -----------------------------------------------------------------------

    async def create_annotation(self, paper_id: str, payload: AnnotationCreate) -> Annotation:
        aid = new_id("ann")
        now = utc_now_iso()
        async with self.write_tx() as conn:
            await conn.execute(
                """
                INSERT INTO annotations (
                    id, paper_id, block_id, kind, target_lang, text_version,
                    start_offset, end_offset, selected_text, prefix, suffix,
                    color, note_md, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    aid,
                    paper_id,
                    payload.block_id,
                    payload.kind,
                    payload.target_lang,
                    payload.text_version,
                    payload.start_offset,
                    payload.end_offset,
                    payload.selected_text,
                    payload.prefix,
                    payload.suffix,
                    payload.color,
                    payload.note_md,
                    now,
                    now,
                ),
            )
            note_content = " ".join(
                part for part in (payload.selected_text.strip(), payload.note_md.strip()) if part
            )
            if note_content:
                await conn.execute(
                    """
                    INSERT INTO paper_fts (paper_id, block_id, field, section_title, content)
                    VALUES (?, ?, 'note', ?, ?)
                    """,
                    (paper_id, payload.block_id, f"annotation:{aid}", note_content),
                )
            cur = await conn.execute(
                "SELECT * FROM annotations WHERE id = ?", (aid,)
            )
            row = await cur.fetchone()
            assert row is not None
            return self._row_to_annotation(row)

    async def list_annotations(self, paper_id: str) -> list[Annotation]:
        conn = self._require_read_conn()
        cur = await conn.execute(
            "SELECT * FROM annotations WHERE paper_id = ? ORDER BY created_at ASC",
            (paper_id,),
        )
        return [self._row_to_annotation(r) for r in await cur.fetchall()]

    async def update_annotation(
        self, annotation_id: str, payload: AnnotationUpdate
    ) -> Annotation | None:
        updates = payload.model_dump(exclude_none=True)
        if not updates:
            cur = await self._require_read_conn().execute(
                "SELECT * FROM annotations WHERE id = ?", (annotation_id,)
            )
            row = await cur.fetchone()
            return self._row_to_annotation(row) if row else None

        now = utc_now_iso()
        set_clauses = [f"{k} = ?" for k in updates] + ["updated_at = ?"]
        params = list(updates.values()) + [now, annotation_id]
        async with self.write_tx() as conn:
            cur = await conn.execute(
                f"UPDATE annotations SET {', '.join(set_clauses)} WHERE id = ?",
                params,
            )
            if cur.rowcount == 0:
                return None
            ann_cur = await conn.execute(
                "SELECT * FROM annotations WHERE id = ?", (annotation_id,)
            )
            row = await ann_cur.fetchone()
            assert row is not None
            await conn.execute(
                "DELETE FROM paper_fts WHERE paper_id = ? AND field = 'note' AND section_title = ?",
                (row["paper_id"], f"annotation:{annotation_id}"),
            )
            note_content = " ".join(
                part for part in (row["selected_text"].strip(), row["note_md"].strip()) if part
            )
            if note_content:
                await conn.execute(
                    """
                    INSERT INTO paper_fts (paper_id, block_id, field, section_title, content)
                    VALUES (?, ?, 'note', ?, ?)
                    """,
                    (row["paper_id"], row["block_id"], f"annotation:{annotation_id}", note_content),
                )
            return self._row_to_annotation(row)

    async def delete_annotation(self, annotation_id: str) -> bool:
        async with self.write_tx() as conn:
            cur = await conn.execute(
                "SELECT paper_id FROM annotations WHERE id = ?", (annotation_id,)
            )
            row = await cur.fetchone()
            if not row:
                return False
            await conn.execute(
                "DELETE FROM paper_fts WHERE paper_id = ? AND field = 'note' AND section_title = ?",
                (row["paper_id"], f"annotation:{annotation_id}"),
            )
            del_cur = await conn.execute("DELETE FROM annotations WHERE id = ?", (annotation_id,))
            return del_cur.rowcount > 0

    # -----------------------------------------------------------------------
    # Collections CRUD
    # -----------------------------------------------------------------------

    async def create_collection(self, payload: CollectionCreate) -> Collection:
        cid = new_id("col")
        now = utc_now_iso()
        async with self.write_tx() as conn:
            await conn.execute(
                """
                INSERT INTO collections (id, name, description, color, icon, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (cid, payload.name.strip(), payload.description, payload.color, payload.icon, now, now),
            )
        return Collection(
            id=cid,
            name=payload.name.strip(),
            description=payload.description,
            color=payload.color,
            icon=payload.icon,
            paper_count=0,
            created_at=now,
            updated_at=now,
        )

    async def list_collections(self) -> list[Collection]:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT c.*, COUNT(pc.paper_id) AS paper_count
            FROM collections c
            LEFT JOIN paper_collections pc ON pc.collection_id = c.id
            GROUP BY c.id
            ORDER BY c.name COLLATE NOCASE ASC
            """
        )
        return [
            Collection(
                id=r["id"],
                name=r["name"],
                description=r["description"],
                color=r["color"],
                icon=r["icon"],
                paper_count=int(r["paper_count"] or 0),
                created_at=r["created_at"],
                updated_at=r["updated_at"],
            )
            for r in await cur.fetchall()
        ]

    async def update_collection(
        self, collection_id: str, payload: CollectionUpdate
    ) -> Collection | None:
        updates = payload.model_dump(exclude_none=True)
        if not updates:
            cols = [c for c in await self.list_collections() if c.id == collection_id]
            return cols[0] if cols else None
        now = utc_now_iso()
        set_clauses = [f"{k} = ?" for k in updates] + ["updated_at = ?"]
        params = list(updates.values()) + [now, collection_id]
        async with self.write_tx() as conn:
            cur = await conn.execute(
                f"UPDATE collections SET {', '.join(set_clauses)} WHERE id = ?",
                params,
            )
            if cur.rowcount == 0:
                return None
        cols = [c for c in await self.list_collections() if c.id == collection_id]
        return cols[0] if cols else None

    async def delete_collection(self, collection_id: str) -> bool:
        async with self.write_tx() as conn:
            cur = await conn.execute("DELETE FROM collections WHERE id = ?", (collection_id,))
            return cur.rowcount > 0

    async def add_paper_to_collection(self, paper_id: str, collection_id: str) -> None:
        now = utc_now_iso()
        async with self.write_tx() as conn:
            await conn.execute(
                """
                INSERT OR IGNORE INTO paper_collections (paper_id, collection_id, added_at)
                VALUES (?, ?, ?)
                """,
                (paper_id, collection_id, now),
            )

    async def remove_paper_from_collection(self, paper_id: str, collection_id: str) -> None:
        async with self.write_tx() as conn:
            await conn.execute(
                "DELETE FROM paper_collections WHERE paper_id = ? AND collection_id = ?",
                (paper_id, collection_id),
            )

    # -----------------------------------------------------------------------
    # Glossary CRUD
    # -----------------------------------------------------------------------

    async def list_glossary_terms(
        self,
        *,
        enabled_only: bool = False,
        categories: list[GlossaryCategory] | None = None,
    ) -> list[GlossaryTerm]:
        conn = self._require_read_conn()
        clauses: list[str] = []
        params: list[Any] = []
        if enabled_only:
            clauses.append("enabled = 1")
        if categories is not None:
            if len(categories) == 0:
                return []
            placeholders = ",".join("?" for _ in categories)
            clauses.append(f"category IN ({placeholders})")
            params.extend(categories)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        cur = await conn.execute(
            f"SELECT * FROM glossary_terms {where_sql} ORDER BY category, source COLLATE NOCASE",
            params,
        )
        return [
            GlossaryTerm(
                id=r["id"],
                category=r["category"],
                source=r["source"],
                target=r["target"],
                keep_english=bool(r["keep_english"]),
                enabled=bool(r["enabled"]),
                is_builtin=bool(r["is_builtin"]),
                note=r["note"],
                created_at=r["created_at"],
            )
            for r in await cur.fetchall()
        ]

    async def upsert_glossary_term(self, payload: GlossaryTermCreate) -> GlossaryTerm:
        now = utc_now_iso()
        async with self.write_tx() as conn:
            await conn.execute(
                """
                INSERT INTO glossary_terms
                    (category, source, target, keep_english, enabled, is_builtin, note, created_at)
                VALUES (?, ?, ?, ?, ?, 0, ?, ?)
                ON CONFLICT(category, source) DO UPDATE SET
                    target = excluded.target,
                    keep_english = excluded.keep_english,
                    enabled = excluded.enabled,
                    note = excluded.note
                """,
                (
                    payload.category,
                    payload.source.strip(),
                    payload.target.strip(),
                    1 if payload.keep_english else 0,
                    1 if payload.enabled else 0,
                    payload.note,
                    now,
                ),
            )
            cur = await conn.execute(
                "SELECT * FROM glossary_terms WHERE category = ? AND source = ?",
                (payload.category, payload.source.strip()),
            )
            row = await cur.fetchone()
            assert row is not None
            return GlossaryTerm(
                id=row["id"],
                category=row["category"],
                source=row["source"],
                target=row["target"],
                keep_english=bool(row["keep_english"]),
                enabled=bool(row["enabled"]),
                is_builtin=bool(row["is_builtin"]),
                note=row["note"],
                created_at=row["created_at"],
            )

    async def update_glossary_term(
        self, term_id: int, payload: GlossaryTermUpdate
    ) -> GlossaryTerm | None:
        updates = payload.model_dump(exclude_none=True)
        if not updates:
            cur = await self._require_read_conn().execute(
                "SELECT * FROM glossary_terms WHERE id = ?", (term_id,)
            )
            r = await cur.fetchone()
            return (
                GlossaryTerm(
                    id=r["id"],
                    category=r["category"],
                    source=r["source"],
                    target=r["target"],
                    keep_english=bool(r["keep_english"]),
                    enabled=bool(r["enabled"]),
                    is_builtin=bool(r["is_builtin"]),
                    note=r["note"],
                    created_at=r["created_at"],
                )
                if r
                else None
            )
        set_clauses: list[str] = []
        params: list[Any] = []
        for k, v in updates.items():
            if k in {"keep_english", "enabled"}:
                set_clauses.append(f"{k} = ?")
                params.append(1 if v else 0)
            else:
                set_clauses.append(f"{k} = ?")
                params.append(v.strip() if isinstance(v, str) else v)
        params.append(term_id)
        async with self.write_tx() as conn:
            cur = await conn.execute(
                f"UPDATE glossary_terms SET {', '.join(set_clauses)} WHERE id = ?",
                params,
            )
            if cur.rowcount == 0:
                return None
            row_cur = await conn.execute("SELECT * FROM glossary_terms WHERE id = ?", (term_id,))
            r = await row_cur.fetchone()
            assert r is not None
            return GlossaryTerm(
                id=r["id"],
                category=r["category"],
                source=r["source"],
                target=r["target"],
                keep_english=bool(r["keep_english"]),
                enabled=bool(r["enabled"]),
                is_builtin=bool(r["is_builtin"]),
                note=r["note"],
                created_at=r["created_at"],
            )

    async def delete_glossary_term(self, term_id: int) -> bool:
        async with self.write_tx() as conn:
            cur = await conn.execute("DELETE FROM glossary_terms WHERE id = ?", (term_id,))
            return cur.rowcount > 0

    # -----------------------------------------------------------------------
    # Settings CRUD
    # -----------------------------------------------------------------------

    async def get_settings(self) -> Settings:
        conn = self._require_read_conn()
        cur = await conn.execute("SELECT key, value_json FROM settings")
        stored = {
            row["key"]: json.loads(row["value_json"])
            for row in await cur.fetchall()
            if row["key"] in Settings.model_fields
        }
        return Settings.model_validate(stored)

    async def update_settings(self, patch: SettingsUpdate) -> Settings:
        current = await self.get_settings()
        updates = {
            k: v
            for k, v in patch.model_dump(exclude_unset=True).items()
            if v is not None
        }
        if "base_url" in updates and "api_key" not in updates:
            old_base = current.base_url.strip().rstrip("/")
            new_base = str(updates["base_url"]).strip().rstrip("/")
            if old_base and new_base != old_base:
                updates["api_key"] = ""
        merged = Settings.model_validate({**current.model_dump(), **updates})
        if not updates:
            return merged
        now = utc_now_iso()
        async with self.write_tx() as conn:
            await conn.executemany(
                """
                INSERT INTO settings (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                [(k, _json_dumps(getattr(merged, k)), now) for k in updates],
            )
        return merged

    # -----------------------------------------------------------------------
    # Chat Threads & Messages CRUD
    # -----------------------------------------------------------------------

    async def create_chat_thread(
        self,
        *,
        paper_id: str | None = None,
        scope: ChatScope = "paper",
        anchor_block_id: str | None = None,
        title: str = "新对话",
        paper_ids: list[str] | None = None,
    ) -> ChatThread:
        tid = new_id("thr")
        now = utc_now_iso()
        pids = paper_ids if paper_ids is not None else ([paper_id] if paper_id else [])
        async with self.write_tx() as conn:
            await conn.execute(
                """
                INSERT INTO chat_threads
                    (id, paper_id, scope, anchor_block_id, title, paper_ids_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (tid, paper_id, scope, anchor_block_id, title, _json_dumps(pids), now, now),
            )
        return ChatThread(
            id=tid,
            paper_id=paper_id,
            scope=scope,
            anchor_block_id=anchor_block_id,
            title=title,
            paper_ids=pids,
            created_at=now,
            updated_at=now,
        )

    async def get_chat_thread(self, thread_id: str) -> ChatThread | None:
        conn = self._require_read_conn()
        cur = await conn.execute("SELECT * FROM chat_threads WHERE id = ?", (thread_id,))
        r = await cur.fetchone()
        if not r:
            return None
        return ChatThread(
            id=r["id"],
            paper_id=r["paper_id"],
            scope=r["scope"],
            anchor_block_id=r["anchor_block_id"],
            title=r["title"],
            paper_ids=json.loads(r["paper_ids_json"] or "[]"),
            created_at=r["created_at"],
            updated_at=r["updated_at"],
        )

    async def list_chat_threads(self, paper_id: str | None = None) -> list[ChatThread]:
        conn = self._require_read_conn()
        if paper_id is not None:
            cur = await conn.execute(
                "SELECT * FROM chat_threads WHERE paper_id = ? ORDER BY updated_at DESC",
                (paper_id,),
            )
        else:
            cur = await conn.execute("SELECT * FROM chat_threads ORDER BY updated_at DESC")
        return [
            ChatThread(
                id=r["id"],
                paper_id=r["paper_id"],
                scope=r["scope"],
                anchor_block_id=r["anchor_block_id"],
                title=r["title"],
                paper_ids=json.loads(r["paper_ids_json"] or "[]"),
                created_at=r["created_at"],
                updated_at=r["updated_at"],
            )
            for r in await cur.fetchall()
        ]

    async def add_chat_message(
        self,
        thread_id: str,
        *,
        role: ChatRole,
        content_md: str,
        citations: list[ChatCitation] | None = None,
        model_used: str | None = None,
    ) -> ChatMessage:
        mid = new_id("msg")
        now = utc_now_iso()
        cit_list = citations or []
        async with self.write_tx() as conn:
            await conn.execute(
                """
                INSERT INTO chat_messages (
                    id, thread_id, role, content_md, citations_json, model_used, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mid,
                    thread_id,
                    role,
                    content_md,
                    _json_dumps([c.model_dump() for c in cit_list]),
                    model_used,
                    now,
                ),
            )
            await conn.execute(
                "UPDATE chat_threads SET updated_at = ? WHERE id = ?",
                (now, thread_id),
            )
        return ChatMessage(
            id=mid,
            thread_id=thread_id,
            role=role,
            content_md=content_md,
            citations=cit_list,
            model_used=model_used,
            created_at=now,
        )

    async def list_chat_messages(self, thread_id: str) -> list[ChatMessage]:
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT id, thread_id, role, content_md, citations_json, model_used, created_at
            FROM chat_messages WHERE thread_id = ? ORDER BY created_at ASC, rowid ASC
            """,
            (thread_id,),
        )
        return [
            ChatMessage(
                id=r["id"],
                thread_id=r["thread_id"],
                role=r["role"],
                content_md=r["content_md"],
                citations=[
                    ChatCitation.model_validate(c)
                    for c in json.loads(r["citations_json"] or "[]")
                ],
                model_used=r["model_used"],
                created_at=r["created_at"],
            )
            for r in await cur.fetchall()
        ]

    async def delete_chat_thread(self, thread_id: str) -> bool:
        async with self.write_tx() as conn:
            cur = await conn.execute("DELETE FROM chat_threads WHERE id = ?", (thread_id,))
            return cur.rowcount > 0

    # -----------------------------------------------------------------------
    # FTS5 Trigram Full-Text Indexing & Search (+ 1–2 char LIKE fallback)
    # -----------------------------------------------------------------------

    async def reindex_paper_fts(self, paper_id: str, *, conn: aiosqlite.Connection | None = None) -> int:
        """Rebuild the paper's search index, joining a caller's write transaction when supplied."""
        if conn is not None:
            return await self._reindex_paper_fts_in_tx(conn, paper_id)
        async with self.write_tx() as transaction:
            return await self._reindex_paper_fts_in_tx(transaction, paper_id)

    async def _reindex_paper_fts_in_tx(
        self, conn: aiosqlite.Connection, paper_id: str,
    ) -> int:
        p_cur = await conn.execute("SELECT * FROM papers WHERE id = ?", (paper_id,))
        p_row = await p_cur.fetchone()
        if not p_row:
            return 0
        paper = self._row_to_paper_detail(p_row)
        b_cur = await conn.execute(
            "SELECT * FROM paper_blocks WHERE paper_id = ? ORDER BY order_index ASC", (paper_id,),
        )
        blocks = [self._row_to_block(r) for r in await b_cur.fetchall()]
        a_cur = await conn.execute(
            "SELECT * FROM annotations WHERE paper_id = ? ORDER BY created_at ASC",
            (paper_id,),
        )
        annotations = [self._row_to_annotation(r) for r in await a_cur.fetchall()]

        entries: list[tuple[str, str | None, str, str, str]] = []
        title_blob = " ".join(
            part for part in (paper.title, paper.title_zh or "") if part
        ).strip()
        if title_blob:
            entries.append((paper_id, None, "title", "Title", title_blob))

        abstract_blob = " ".join(
            part for part in (paper.abstract_en, paper.abstract_zh or "") if part
        ).strip()
        if abstract_blob:
            entries.append((paper_id, None, "abstract", "Abstract", abstract_blob))

        if paper.overview:
            overview_blob = "\n".join(
                part
                for part in [
                    paper.overview.one_line_summary,
                    paper.overview.problem_statement,
                    paper.overview.core_method,
                    *paper.overview.key_contributions,
                    *paper.overview.key_results,
                    *paper.overview.limitations,
                ]
                if part
            ).strip()
            if overview_blob:
                entries.append((paper_id, None, "overview", "Overview", overview_blob))

        for blk in blocks:
            en_plain = (
                blk.en_plain or render_plain_with_placeholders(blk.en_text, blk.placeholders)
            ).strip()
            if en_plain:
                entries.append((paper_id, blk.block_id, "en", blk.section_title, en_plain))
            active_zh = blk.active_zh_text()
            if active_zh:
                zh_plain = render_plain_with_placeholders(active_zh, blk.placeholders)
                if zh_plain:
                    entries.append((paper_id, blk.block_id, "zh", blk.section_title, zh_plain))

        live_ids = {block.block_id for block in blocks}
        for ann in annotations:
            note_blob = " ".join(
                part for part in (ann.selected_text.strip(), ann.note_md.strip()) if part
            )
            if note_blob:
                entries.append(
                    (paper_id, ann.block_id if ann.block_id in live_ids else None,
                     "note", f"annotation:{ann.id}", note_blob)
                )

        await conn.execute("DELETE FROM paper_fts WHERE paper_id = ?", (paper_id,))
        await conn.executemany(
            """
            INSERT INTO paper_fts (paper_id, block_id, field, section_title, content)
            VALUES (?, ?, ?, ?, ?)
            """,
            entries,
        )
        return len(entries)

    async def search(
        self,
        query: str,
        *,
        paper_id: str | None = None,
        limit: int = 30,
    ) -> SearchResponse:
        """Full-text Chinese/English search via FTS5 trigram (`>=3` chars) with automatic LIKE fallback (`1-2` chars)."""
        cleaned = query.strip()
        if not cleaned:
            return SearchResponse(query=query, match_mode="fts5_trigram", total=0, hits=[])

        tokens = [t for t in cleaned.split() if t]
        use_like = len(cleaned) < 3 or any(len(t) < 3 for t in tokens)
        match_mode: SearchMatchMode = "like_fallback" if use_like else "fts5_trigram"

        conn = self._require_read_conn()
        hits: list[SearchHit] = []

        if not use_like:
            # Quote each token safely so FTS5 operators/punctuation never cause syntax errors
            fts_expr = " ".join('"' + t.replace('"', '""') + '"' for t in tokens)
            where_paper = "AND f.paper_id = ?" if paper_id else ""
            params: list[Any] = [fts_expr]
            if paper_id:
                params.append(paper_id)
            params.append(limit)
            cur = await conn.execute(
                f"""
                SELECT
                    f.paper_id,
                    f.block_id,
                    f.field,
                    f.section_title,
                    f.content,
                    bm25(paper_fts) AS rank,
                    p.title AS paper_title,
                    p.title_zh AS paper_title_zh
                FROM paper_fts f
                JOIN papers p ON p.id = f.paper_id
                WHERE paper_fts MATCH ?
                {where_paper}
                ORDER BY rank ASC
                LIMIT ?
                """,
                params,
            )
            rows = await cur.fetchall()
            for r in rows:
                hits.append(
                    SearchHit(
                        paper_id=r["paper_id"],
                        paper_title=r["paper_title"],
                        paper_title_zh=r["paper_title_zh"],
                        block_id=r["block_id"],
                        section_title=r["section_title"],
                        field=r["field"],
                        snippet=_make_excerpt(r["content"], tokens[0]),
                        score=float(-r["rank"]) if r["rank"] is not None else 0.0,
                        match_mode="fts5_trigram",
                    )
                )
        else:
            like_clauses = ["(f.content LIKE ? ESCAPE '\\' OR f.section_title LIKE ? ESCAPE '\\')" for _ in tokens]
            params = []
            for tok in tokens:
                pat = f"%{_escape_like(tok)}%"
                params.extend([pat, pat])
            if paper_id:
                like_clauses.append("f.paper_id = ?")
                params.append(paper_id)
            params.append(limit)

            cur = await conn.execute(
                f"""
                SELECT
                    f.paper_id,
                    f.block_id,
                    f.field,
                    f.section_title,
                    f.content,
                    p.title AS paper_title,
                    p.title_zh AS paper_title_zh
                FROM paper_fts f
                JOIN papers p ON p.id = f.paper_id
                WHERE {' AND '.join(like_clauses)}
                ORDER BY
                    CASE f.field
                        WHEN 'title' THEN 0
                        WHEN 'abstract' THEN 1
                        WHEN 'overview' THEN 2
                        WHEN 'zh' THEN 3
                        WHEN 'en' THEN 4
                        ELSE 5
                    END ASC
                LIMIT ?
                """,
                params,
            )
            rows = await cur.fetchall()
            for r in rows:
                hits.append(
                    SearchHit(
                        paper_id=r["paper_id"],
                        paper_title=r["paper_title"],
                        paper_title_zh=r["paper_title_zh"],
                        block_id=r["block_id"],
                        section_title=r["section_title"],
                        field=r["field"],
                        snippet=_make_excerpt(r["content"], tokens[0]),
                        score=1.0,
                        match_mode="like_fallback",
                    )
                )

        return SearchResponse(query=query, match_mode=match_mode, total=len(hits), hits=hits)

    # -----------------------------------------------------------------------
    # DB-First Full State Snapshot
    # -----------------------------------------------------------------------

    async def get_paper_state_snapshot(self, paper_id: str) -> PaperStateSnapshot | None:
        paper = await self.get_paper(paper_id)
        if not paper:
            return None
        active_job = await self.get_active_job_for_paper(paper_id)
        blocks = await self.list_blocks(paper_id)
        annotations = await self.list_annotations(paper_id)
        return PaperStateSnapshot(
            paper=paper,
            active_job=active_job,
            blocks=blocks,
            annotations=annotations,
            server_time=utc_now_iso(),
        )

    # -----------------------------------------------------------------------
    # Discover Plaza Persistence (Interests KV, Feed Cache, Enrichments, Matching)
    # -----------------------------------------------------------------------

    async def get_discover_interests(self) -> list[str]:
        """Read persisted Discover interest keywords from the KV `settings` table."""
        conn = self._require_read_conn()
        cur = await conn.execute(
            "SELECT value_json FROM settings WHERE key = ?",
            ("discover_interests",),
        )
        row = await cur.fetchone()
        if not row or not row["value_json"]:
            return []
        try:
            parsed = json.loads(row["value_json"])
        except Exception:
            return []
        if not isinstance(parsed, list):
            return []
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in parsed:
            text = re.sub(r"\s+", " ", str(item)).strip()
            if text and len(text) <= 40 and text.casefold() not in seen:
                seen.add(text.casefold())
                cleaned.append(text)
            if len(cleaned) >= 24:
                break
        return cleaned

    async def set_discover_interests(self, interests: list[str]) -> list[str]:
        """Persist Discover interest keywords under `key = 'discover_interests'` without touching `Settings`."""
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in interests:
            text = re.sub(r"\s+", " ", str(item)).strip()[:40]
            if text and text.casefold() not in seen:
                seen.add(text.casefold())
                cleaned.append(text)
            if len(cleaned) >= 24:
                break
        now = utc_now_iso()
        async with self.write_tx() as conn:
            await conn.execute(
                """
                INSERT INTO settings (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                ("discover_interests", _json_dumps(cleaned), now),
            )
        return cleaned

    async def get_discover_feed_cache(self, cache_key: str) -> tuple[str, str] | None:
        """Return `(payload_json, fetched_at)` for a Discover upstream slice cache key."""
        conn = self._require_read_conn()
        cur = await conn.execute(
            "SELECT payload_json, fetched_at FROM discover_feed_cache WHERE cache_key = ?",
            (cache_key,),
        )
        row = await cur.fetchone()
        if not row:
            return None
        return _decode_cache_payload(row["payload_json"]), str(row["fetched_at"])

    async def discover_feed_cache_revision(self) -> int:
        """Detect writes from any other SQLite connection without rereading a large cache row."""
        conn = self._require_read_conn()
        async with conn.execute("PRAGMA data_version") as cur:
            row = await cur.fetchone()
            assert row is not None
            return int(row[0])

    async def set_discover_feed_cache(
        self,
        cache_key: str,
        payload_json: str,
        fetched_at: str | None = None,
        *,
        prune_older_than_days: int = 7,
        prune_venue_older_than_days: int = 30,
        max_rows: int = 240,
    ) -> str:
        """Atomically store a Discover upstream slice and prune stale/excess cache entries."""
        ts = fetched_at or utc_now_iso()
        now = datetime.now(UTC)
        cutoff = (now - timedelta(days=max(1, prune_older_than_days))).isoformat(timespec="seconds")
        venue_cutoff = (now - timedelta(days=max(1, prune_venue_older_than_days))).isoformat(timespec="seconds")
        encoded = _encode_cache_payload(payload_json)
        pruned = False
        async with self.write_tx() as conn:
            await conn.execute(
                """
                INSERT INTO discover_feed_cache (cache_key, payload_json, fetched_at)
                VALUES (?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    fetched_at = excluded.fetched_at
                """,
                (cache_key, encoded, ts),
            )
            cur1 = await conn.execute(
                """
                DELETE FROM discover_feed_cache
                WHERE (cache_key NOT LIKE 'feed:venue:%' AND fetched_at < ?)
                   OR (cache_key LIKE 'feed:venue:%' AND fetched_at < ?)
                """,
                (cutoff, venue_cutoff),
            )
            pruned = cur1.rowcount > 0
            if max_rows > 0:
                cur2 = await conn.execute(
                    """
                    DELETE FROM discover_feed_cache
                    WHERE cache_key NOT IN (
                        SELECT cache_key FROM discover_feed_cache
                        ORDER BY fetched_at DESC
                        LIMIT ?
                    )
                    """,
                    (max_rows,),
                )
                pruned = pruned or cur2.rowcount > 0
        if pruned:
            await self._incremental_vacuum(2000)
        return ts

    async def update_discover_feed_cache_payload(
        self, cache_key: str, payload_json: str, *, expected_payload: str, fetched_at: str
    ) -> bool:
        """Repair metadata only if a refresh has not replaced the original snapshot."""
        encoded = _encode_cache_payload(payload_json)
        async with self.write_tx() as conn:
            cur = await conn.execute(
                "SELECT payload_json FROM discover_feed_cache WHERE cache_key = ? AND fetched_at = ?",
                (cache_key, fetched_at),
            )
            row = await cur.fetchone()
            if row is None or _decode_cache_payload(row["payload_json"]) != expected_payload:
                return False
            upd = await conn.execute(
                """
                UPDATE discover_feed_cache SET payload_json = ?
                WHERE cache_key = ? AND fetched_at = ?
                """,
                (encoded, cache_key, fetched_at),
            )
            return upd.rowcount > 0

    async def get_discover_enrichments(
        self, canonical_keys: list[str]
    ) -> dict[str, dict[str, Any]]:
        """Batch-fetch cached Discover enrichments keyed by `canonical_key`."""
        unique_keys = list(dict.fromkeys(k for k in canonical_keys if k))
        if not unique_keys:
            return {}
        conn = self._require_read_conn()
        rows = []
        for start in range(0, len(unique_keys), 400):
            batch = unique_keys[start:start + 400]
            placeholders = ",".join("?" for _ in batch)
            async with conn.execute(
                f"""
                SELECT canonical_key, title_zh, tldr_zh, abstract_zh, tags_json,
                       profile_hash, relevance_score, relevance_reason, updated_at
                FROM discover_enrichments
                WHERE canonical_key IN ({placeholders})
                """,
                batch,
            ) as cur:
                rows.extend(await cur.fetchall())
        result: dict[str, dict[str, Any]] = {}
        for row in rows:
            try:
                tags = json.loads(row["tags_json"] or "[]")
                if not isinstance(tags, list):
                    tags = []
            except Exception:
                tags = []
            result[str(row["canonical_key"])] = {
                "canonical_key": str(row["canonical_key"]),
                "title_zh": row["title_zh"],
                "tldr_zh": row["tldr_zh"],
                "abstract_zh": row["abstract_zh"],
                "tags": [str(t) for t in tags if isinstance(t, str) and t.strip()],
                "profile_hash": str(row["profile_hash"] or ""),
                "relevance_score": (
                    float(row["relevance_score"]) if row["relevance_score"] is not None else None
                ),
                "relevance_reason": row["relevance_reason"],
                "updated_at": str(row["updated_at"] or ""),
            }
        return result

    async def upsert_discover_enrichments(
        self,
        items: list[dict[str, Any]],
        *,
        max_rows: int = 5000,
    ) -> None:
        """Atomically batch-upsert Discover enrichments using COALESCE so card/detail never clobber each other."""
        if not items:
            return
        now = utc_now_iso()
        params: list[tuple[Any, ...]] = []
        for entry in items:
            ck = str(entry.get("canonical_key") or "").strip()
            if not ck:
                continue
            raw_tags = entry.get("tags")
            tags_json = (
                _json_dumps([str(t) for t in raw_tags if isinstance(t, str) and t.strip()])
                if isinstance(raw_tags, list) and raw_tags
                else "[]"
            )
            params.append(
                (
                    ck,
                    entry.get("title_zh"),
                    entry.get("tldr_zh"),
                    entry.get("abstract_zh"),
                    tags_json,
                    str(entry.get("profile_hash") or ""),
                    entry.get("relevance_score"),
                    entry.get("relevance_reason"),
                    now,
                )
            )
        if not params:
            return
        async with self.write_tx() as conn:
            await conn.executemany(
                """
                INSERT INTO discover_enrichments (
                    canonical_key, title_zh, tldr_zh, abstract_zh, tags_json,
                    profile_hash, relevance_score, relevance_reason, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(canonical_key) DO UPDATE SET
                    title_zh = COALESCE(excluded.title_zh, discover_enrichments.title_zh),
                    tldr_zh = COALESCE(excluded.tldr_zh, discover_enrichments.tldr_zh),
                    abstract_zh = COALESCE(excluded.abstract_zh, discover_enrichments.abstract_zh),
                    tags_json = CASE
                        WHEN excluded.tags_json IS NOT NULL AND excluded.tags_json != '[]'
                        THEN excluded.tags_json
                        ELSE discover_enrichments.tags_json
                    END,
                    profile_hash = CASE
                        WHEN excluded.profile_hash IS NOT NULL AND excluded.profile_hash != ''
                        THEN excluded.profile_hash
                        ELSE discover_enrichments.profile_hash
                    END,
                    relevance_score = CASE
                        WHEN excluded.profile_hash IS NOT NULL AND excluded.profile_hash != ''
                        THEN excluded.relevance_score
                        ELSE discover_enrichments.relevance_score
                    END,
                    relevance_reason = CASE
                        WHEN excluded.profile_hash IS NOT NULL AND excluded.profile_hash != ''
                        THEN excluded.relevance_reason
                        ELSE discover_enrichments.relevance_reason
                    END,
                    updated_at = excluded.updated_at
                """,
                params,
            )
            pruned_enrichments = False
            if max_rows > 0:
                cur = await conn.execute(
                    """
                    DELETE FROM discover_enrichments
                    WHERE canonical_key NOT IN (
                        SELECT canonical_key FROM discover_enrichments
                        ORDER BY updated_at DESC
                        LIMIT ?
                    )
                    """,
                    (max_rows,),
                )
                pruned_enrichments = cur.rowcount > 0
        if pruned_enrichments:
            await self._incremental_vacuum(2000)

    async def list_papers_for_discover_match(self) -> list[dict[str, Any]]:
        """Lightweight full-table projection of local papers + active job status for Discover matching."""
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT
                p.id,
                p.canonical_key,
                p.arxiv_id,
                p.doi,
                p.original_url,
                p.title,
                p.pipeline_state,
                j.id AS active_job_id,
                j.status AS active_job_status,
                j.job_type AS active_job_type,
                j.progress AS active_job_progress
            FROM papers p
            LEFT JOIN jobs j
                ON j.paper_id = p.id
                AND j.status IN ('queued', 'running')
            """
        )
        rows = await cur.fetchall()
        return [
            {
                "id": str(r["id"]),
                "canonical_key": str(r["canonical_key"] or ""),
                "arxiv_id": r["arxiv_id"],
                "doi": r["doi"],
                "original_url": r["original_url"],
                "title": str(r["title"] or ""),
                "pipeline_state": str(r["pipeline_state"] or "queued"),
                "active_job_id": r["active_job_id"],
                "active_job_status": r["active_job_status"],
                "active_job_type": r["active_job_type"],
                "active_job_progress": (
                    float(r["active_job_progress"])
                    if r["active_job_progress"] is not None
                    else None
                ),
            }
            for r in rows
        ]

    async def get_recent_library_profile_context(
        self, *, limit: int = 12
    ) -> dict[str, list[str]]:
        """Return compact sample of recent library tags and paper titles for Discover relevance context."""
        conn = self._require_read_conn()
        cur = await conn.execute(
            """
            SELECT title, tags_json
            FROM papers
            ORDER BY starred DESC, updated_at DESC
            LIMIT ?
            """,
            (max(1, limit),),
        )
        rows = await cur.fetchall()
        titles: list[str] = []
        tags: list[str] = []
        seen_tags: set[str] = set()
        for row in rows:
            title = str(row["title"] or "").strip()
            if title and len(titles) < 8:
                titles.append(title[:100])
            try:
                parsed_tags = json.loads(row["tags_json"] or "[]")
            except Exception:
                parsed_tags = []
            if isinstance(parsed_tags, list):
                for raw_tag in parsed_tags:
                    tag = str(raw_tag).strip()
                    if tag and tag.casefold() not in seen_tags:
                        seen_tags.add(tag.casefold())
                        tags.append(tag[:32])
                        if len(tags) >= 16:
                            break
        return {"recent_titles": titles, "recent_tags": tags}
