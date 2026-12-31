"""Pydantic v2 data contracts shared across PaperFlow modules."""

from __future__ import annotations

import os
import re
from math import isfinite
from typing import Annotated, Any, Literal, Self
from urllib.parse import urlsplit

from pydantic import (
    AfterValidator,
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    field_validator,
    model_validator,
)

from . import config
from .config import (
    DEFAULT_LLM_API_KEY,
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_CONCURRENCY,
    DEFAULT_MODEL,
    DEFAULT_PAPER_CONCURRENCY,
    validate_community_url,
)

# ---------------------------------------------------------------------------
# Enumerated Literals
# ---------------------------------------------------------------------------

InputKind = Literal[
    "arxiv_url",
    "arxiv_id",
    "pdf_url",
    "pdf_upload",
    "html_url",
    "doi",
    "bookmarklet",
]
RenderMode = Literal["html", "pdf_babeldoc", "pdf_origin"]
SourceKind = Literal["arxiv_html", "ar5iv_html", "html_direct", "pdf_only", "local_pdf"]
ReadingStatus = Literal["unread", "reading", "read", "archived"]
PaperSort = Literal["recent", "last_read", "rating", "year"]
PaperPipelineState = Literal[
    "queued",
    "resolving",
    "prescanning",
    "translating",
    "polishing",
    "completed",
    "partial",
    "interrupted",
    "failed",
]
BlockKind = Literal[
    "title",
    "abstract",
    "heading",
    "paragraph",
    "caption",
    "footnote",
    "list_item",
    "theorem",
    "blockquote",
    "passthrough",
]
BlockStatus = Literal[
    "pending",
    "translating",
    "draft",
    "polishing",
    "polished",
    "failed",
    "skipped",
]
ActiveZhVersion = Literal["draft", "polished"]
JobStatus = Literal[
    "queued",
    "running",
    "completed",
    "partial",
    "interrupted",
    "cancelled",
    "failed",
]
JobType = Literal[
    "ingest_and_translate",
    "retranslate_html",
    "fallback_babeldoc",
    "polish_only",
]
QualitySeverity = Literal["ok", "warn", "fail"]
QualityDecision = Literal["html_ok", "html_cleaned", "fallback_babeldoc"]
AnnotationLang = Literal["en", "zh"]
AnnotationColor = Literal["yellow", "blue", "green", "pink", "purple"]
GlossaryCategory = Literal["LLM", "Agent", "Infra", "RecSys", "Custom"]
ChatScope = Literal["paper", "block", "formula", "selection", "compare"]
ChatRole = Literal["user", "assistant", "system"]
ThemeMode = Literal["light", "dark", "system"]
ModelStage = Literal["prescan", "translate", "polish", "companion"]
SearchMatchMode = Literal["fts5_trigram", "like_fallback"]
SearchField = Literal["title", "abstract", "en", "zh", "note", "overview"]
SSEEventType = Literal[
    "snapshot",
    "job_progress",
    "stage_changed",
    "overview_ready",
    "brief_ready",
    "paper_meta_ready",
    "block_translated",
    "block_polished",
    "block_failed",
    "polish_ready",
    "layout_ready",
    "focus_ready",
    "diagram_ready",
    "blog_ready",
    "insight_ready",
    "dual_pdf_ready",
    "paper_ready",
    "paper_failed",
    "resync",
    "heartbeat",
]


# ---------------------------------------------------------------------------
# Blocks, Placeholders & Quality Gate
# ---------------------------------------------------------------------------


class PlaceholderItem(BaseModel):
    """Atomic non-translatable inline fragment represented as `<ph id="..."/>`."""

    model_config = ConfigDict(extra="ignore")

    id: str
    kind: Literal["math", "cite", "link", "code", "inline_html"]
    raw_html: str
    summary: str = ""
    latex: str | None = None


class PaperBlock(BaseModel):
    """Row contract for `paper_blocks`: immutable EN fields + mutable ZH fields."""

    model_config = ConfigDict(extra="ignore")

    paper_id: str
    block_id: str
    order_index: int
    section_id: str | None = None
    section_title: str = ""
    section_level: int = 0
    kind: BlockKind = "paragraph"
    translatable: bool = True
    span_full_width: bool = False
    dom_tag: str = "p"
    dom_attrs: dict[str, str] = Field(default_factory=dict)

    # Immutable source columns
    en_html: str
    en_text: str
    en_plain: str = ""
    placeholders: list[PlaceholderItem] = Field(default_factory=list)

    # Mutable translation & QA columns
    draft_zh: str | None = None
    draft_zh_html: str | None = None
    polished_zh: str | None = None
    polished_zh_html: str | None = None
    active_zh_version: ActiveZhVersion = "draft"
    status: BlockStatus = "pending"
    qa_flags: list[str] = Field(default_factory=list)
    retry_count: int = 0
    version: int = 1
    updated_at: str = ""

    def active_zh_html(self) -> str | None:
        """Return the currently active Chinese HTML without dropping valid drafts."""
        if self.active_zh_version == "polished" and self.polished_zh_html:
            return self.polished_zh_html
        return self.draft_zh_html

    def active_zh_text(self) -> str | None:
        """Return the currently active Chinese placeholder text."""
        if self.active_zh_version == "polished" and self.polished_zh:
            return self.polished_zh
        return self.draft_zh


class TocItem(BaseModel):
    section_id: str
    title_en: str
    title_zh: str | None = None
    level: int = 1
    first_block_id: str | None = None
    translated_count: int = 0
    total_count: int = 0


class QualityIssue(BaseModel):
    code: str
    severity: QualitySeverity
    message: str
    count: int = 1
    sample: str | None = None


class QualityReport(BaseModel):
    passed: bool
    decision: QualityDecision
    source_kind: SourceKind
    source_url: str | None = None
    has_tex_source: bool = False
    math_count: int = 0
    empty_math_count: int = 0
    formula_error_count: int = 0
    decorative_error_count: int = 0
    table_count: int = 0
    figure_count: int = 0
    assets_saved: int = 0
    assets_failed: int = 0
    issues: list[QualityIssue] = Field(default_factory=list)
    usage_summary: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Prescan Brief & Reader Overview
# ---------------------------------------------------------------------------


class BriefTerm(BaseModel):
    source: str
    target: str = ""
    keep_english: bool = True
    note: str = ""


class TranslationBrief(BaseModel):
    """Whole-paper context used for translation and polish."""

    domain: str = "General"
    one_line_summary_zh: str = ""
    summary_zh: str = ""
    style_notes: list[str] = Field(default_factory=list)
    terms: list[BriefTerm] = Field(default_factory=list)
    tex_macros: dict[str, str] = Field(default_factory=dict)
    suggested_tags: list[str] = Field(default_factory=list)
    suggested_questions: list[str] = Field(default_factory=list)
    organization_reviewed: bool = False


class PaperOverview(BaseModel):
    """Structured Chinese reading guide shown strictly in the side overview panel."""

    one_line_summary: str = ""
    problem_statement: str = ""
    core_method: str = ""
    key_contributions: list[str] = Field(default_factory=list)
    key_results: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    prerequisites: list[str] = Field(default_factory=list)


_UNPAIRED_SURROGATE = re.compile(r"[\ud800-\udfff]")


def _clean_insight_text(value: Any) -> Any:
    return _UNPAIRED_SURROGATE.sub("\ufffd", value) if isinstance(value, str) else value


class _InsightModel(BaseModel):
    @field_validator("*", mode="wrap")
    @classmethod
    def _tolerate_partial_output(
        cls, value: Any, handler: ValidatorFunctionWrapHandler, info: ValidationInfo,
    ) -> Any:
        if isinstance(value, list):
            value = [_clean_insight_text(item) for item in value]
        else:
            value = _clean_insight_text(value)
        try:
            return handler(value)
        except ValidationError:
            field = cls.model_fields[info.field_name]
            if field.is_required():
                raise
            if field.default_factory is list and isinstance(value, list):
                items: list[Any] = []
                for item in value:
                    try:
                        items.extend(handler([item]))
                    except ValidationError:
                        continue
                return items
            return field.get_default(call_default_factory=True)


def _finite_insight_number(value: float | None) -> float | None:
    return value if value is not None and isfinite(value) else None


class _InsightLocation(_InsightModel):
    block_id: str | None = Field(default=None, validation_alias=AliasChoices("ref", "block_id"))
    section_id: str | None = None


class InsightAnchor(_InsightLocation):
    label: str


class InsightAblationItem(_InsightLocation):
    component: str
    value: float | None = None
    delta: float | None = None
    delta_label: str = ""
    role: Literal["core_driver", "marginal", "regression"] = "core_driver"
    label: str = ""

    _finite_numbers = field_validator("value", "delta")(_finite_insight_number)

    @field_validator("role", mode="before")
    @classmethod
    def _normalize_role(cls, value: Any) -> Any:
        return value if value in ("core_driver", "marginal", "regression") else "marginal"


class InsightVisual(_InsightModel):
    mode: Literal["ablation_chart", "mechanism_diagram", "none"] = "none"
    title: str = ""
    caption: str = ""
    metric_name: str = ""
    unit: str = ""
    higher_is_better: bool = True
    baseline_label: str = ""
    baseline_value: float | None = None
    ablation_data: list[InsightAblationItem] = Field(default_factory=list)
    diagram_brief: str = ""

    _finite_baseline = field_validator("baseline_value")(_finite_insight_number)

    @field_validator("mode", mode="before")
    @classmethod
    def _normalize_mode(cls, value: Any) -> Any:
        return value if value in ("ablation_chart", "mechanism_diagram", "none") else "none"

    @model_validator(mode="after")
    def _limit_chart(self) -> Self:
        self.ablation_data = self.ablation_data[:12]
        if self.mode == "ablation_chart" and sum(
            item.value is not None or item.delta is not None for item in self.ablation_data
        ) < 2:
            self.mode = "none"
        return self


class InsightReadingPointer(InsightAnchor):
    why: str = ""


class InsightVerdict(_InsightModel):
    headline: str = ""
    change: str = ""
    result: str = ""
    cost: str = ""
    anchors: list[InsightAnchor] = Field(default_factory=list)


class InsightPoint(_InsightModel):
    id: str = ""
    title: str = ""
    body_md: str = ""
    anchors: list[InsightAnchor] = Field(default_factory=list)


class InsightRealityItem(_InsightModel):
    id: str = ""
    kind: Literal["strength", "caveat"] = "caveat"
    point: str = ""
    detail: str = ""
    verify: str = ""
    anchors: list[InsightAnchor] = Field(default_factory=list)

    @field_validator("kind", mode="before")
    @classmethod
    def _normalize_kind(cls, value: Any) -> Any:
        return value if value in ("strength", "caveat") else "caveat"

    @field_validator("verify")
    @classmethod
    def _verify_caveat_only(cls, value: str, info: ValidationInfo) -> str:
        return "" if info.data.get("kind") == "strength" else value


class InsightAction(_InsightModel):
    takeaway: str = ""
    must_read: list[InsightReadingPointer] = Field(default_factory=list)


def _migrate_v2_insight(value: dict[str, Any]) -> dict[str, Any]:
    def section(raw: Any) -> dict[str, Any]:
        return raw if isinstance(raw, dict) else {}

    def text(raw: Any) -> str:
        return raw.strip() if isinstance(raw, str) else ""

    def records(raw: Any) -> list[dict[str, Any]]:
        if not isinstance(raw, (list, tuple)):
            return []
        return [item for item in raw if isinstance(item, dict)]

    triage = section(value.get("triage"))
    diff = section(triage.get("minimal_diff"))
    baseline, change = text(diff.get("baseline")), text(diff.get("change"))
    if baseline and change:
        change = f"基线为 {baseline.rstrip('。')}。{change}"

    guide = section(value.get("reading_guide"))
    boundary = section(guide.get("transfer_boundary"))
    takeaway = "。".join(
        f"{prefix}{condition.rstrip('。')}"
        for key, prefix in (("adopt_when", "适合采用的条件是"), ("avoid_when", "不宜采用的情况是"))
        if (condition := text(boundary.get(key)))
    )
    return {
        "schema_version": 3,
        "verdict": {
            "headline": triage.get("one_liner"),
            "change": change or baseline,
            "cost": diff.get("tradeoff"),
            "anchors": diff.get("anchors"),
        },
        "visual": value.get("visual"),
        "insights": [
            {
                "id": layer.get("id"),
                "title": layer.get("hook_title"),
                "body_md": "\n\n".join(filter(None, (text(layer.get("breaking_point")), text(layer.get("mechanism_md"))))),
                "anchors": layer.get("anchors"),
            }
            for layer in records(value.get("onion_layers"))
        ],
        "reality_check": [
            {
                "id": audit.get("id"),
                "kind": "strength" if audit.get("status") == "solid" else "caveat",
                "point": audit.get("claim"),
                "detail": audit.get("finding"),
                "anchors": audit.get("anchors"),
            }
            for audit in records(value.get("evidence_audits"))
        ],
        "action": {"takeaway": takeaway, "must_read": guide.get("load_bearing")},
    }


class PaperInsight(_InsightModel):
    schema_version: int = 3
    verdict: InsightVerdict = Field(default_factory=InsightVerdict)
    visual: InsightVisual = Field(default_factory=InsightVisual)
    insights: list[InsightPoint] = Field(default_factory=list)
    reality_check: list[InsightRealityItem] = Field(default_factory=list)
    action: InsightAction = Field(default_factory=InsightAction)

    @model_validator(mode="before")
    @classmethod
    def _validate_envelope(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        version = value.get("schema_version", 3)
        if version not in (2, 3):
            raise ValueError("Unsupported PaperInsight schema version")
        legacy_sections = {
            "triage": dict, "onion_layers": (list, tuple),
            "evidence_audits": (list, tuple), "reading_guide": dict,
        }
        current_sections = {
            "verdict": (dict, InsightVerdict), "insights": (list, tuple),
            "reality_check": (list, tuple), "action": (dict, InsightAction),
        }
        has_current_keys = bool(current_sections.keys() & value.keys())
        has_legacy_keys = bool(legacy_sections.keys() & value.keys())
        legacy = version == 2 or (has_legacy_keys and not has_current_keys)
        sections = legacy_sections if legacy else current_sections
        if not isinstance(value.get("visual"), (dict, InsightVisual)) and not any(
            isinstance(value.get(key), types) for key, types in sections.items()
        ):
            raise ValueError("Missing PaperInsight sections")
        return _migrate_v2_insight(value) if legacy else value

    @model_validator(mode="after")
    def _limit_insight(self) -> Self:
        # Payload guards, not targets for how much there is to say.
        self.insights = self.insights[:6]
        self.reality_check = self.reality_check[:6]
        self.action.must_read = self.action.must_read[:4]
        return self


class BlogGenerateResponse(BaseModel):
    blog_md: str
    insight: PaperInsight | None = None


# ---------------------------------------------------------------------------
# Papers, Jobs & SSE
# ---------------------------------------------------------------------------


class PaperSummary(BaseModel):
    id: str
    canonical_key: str
    source_origin: Literal["local", "community"] = "local"
    community_revision: str | None = None
    community_contributor: str | None = None
    community_pr_url: str | None = None
    input_raw: str
    input_kind: InputKind
    title: str
    title_zh: str | None = None
    authors: list[str] = Field(default_factory=list)
    abstract_en: str = ""
    abstract_zh: str | None = None
    year: int | None = None
    venue: str | None = None
    citation_count: int | None = None
    primary_org: str | None = None
    org_domain: str | None = None
    icon_url: str | None = None
    icon_kind: Literal["emblem", "org"] | None = None
    cover_image_url: str | None = None
    ai_rating: float | None = None
    ai_rating_reason: str | None = None
    user_rating: float | None = None
    arxiv_id: str | None = None
    arxiv_version: str | None = None
    doi: str | None = None
    source_url: str | None = None
    original_url: str | None = None
    source_kind: SourceKind | None = None
    active_mode: RenderMode = "html"
    available_modes: list[RenderMode] = Field(default_factory=list)
    pipeline_state: PaperPipelineState = "queued"
    stage_label: str = "等待处理"
    job_progress: float | None = None
    total_blocks: int = 0
    translated_blocks: int = 0
    polished_blocks: int = 0
    failed_blocks: int = 0
    polish_ready: bool = False
    polish_applied: bool = False
    reading_status: ReadingStatus = "unread"
    starred: bool = False
    reading_progress: float = 0.0
    last_scroll_anchor: str | None = None
    last_opened_at: str | None = None
    tags: list[str] = Field(default_factory=list)
    one_line_summary: str | None = None
    collection_ids: list[str] = Field(default_factory=list)
    has_origin_pdf: bool = False
    has_mono_pdf: bool = False
    has_dual_pdf: bool = False
    has_tex_source: bool = False
    error_message: str | None = None
    created_at: str = ""
    updated_at: str = ""


class FrontMatterAuthor(BaseModel):
    name: str
    affil_ids: list[str] = Field(default_factory=list)
    marks: list[str] = Field(default_factory=list)


class FrontMatterAffiliation(BaseModel):
    id: str = ""
    name: str


class FrontMatterLink(BaseModel):
    kind: Literal["github", "huggingface", "modelscope", "project", "dataset", "demo", "email", "other"] = "other"
    label: str
    url: str


class PaperFrontMatter(BaseModel):
    subtitle: str = ""
    authors: list[FrontMatterAuthor] = Field(default_factory=list)
    affiliations: list[FrontMatterAffiliation] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    links: list[FrontMatterLink] = Field(default_factory=list)
    date: str = ""
    keywords: list[str] = Field(default_factory=list)


class PaperDetail(PaperSummary):
    origin_pdf_path: str | None = None
    mono_pdf_path: str | None = None
    dual_pdf_path: str | None = None
    tex_source_path: str | None = None
    scoped_css_url: str | None = None
    quality_report: QualityReport | None = None
    brief: TranslationBrief | None = None
    suggested_questions: list[str] = Field(default_factory=list)
    overview: PaperOverview | None = None
    blog_md: str | None = None
    insight: PaperInsight | None = None
    front_matter: PaperFrontMatter | None = None
    toc: list[TocItem] = Field(default_factory=list)
    bibtex: str | None = None


class JobState(BaseModel):
    id: str
    paper_id: str
    job_type: JobType = "ingest_and_translate"
    status: JobStatus = "queued"
    stage: str = "queued"
    stage_label: str = "等待处理"
    progress: float = 0.0
    total_steps: int = 0
    completed_steps: int = 0
    failed_steps: int = 0
    error_message: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: str = ""
    started_at: str | None = None
    finished_at: str | None = None
    updated_at: str = ""


class SSEEvent(BaseModel):
    event: SSEEventType
    paper_id: str
    job_id: str | None = None
    seq: int = 0
    timestamp: str
    data: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Annotations, Collections, Glossary & Settings
# ---------------------------------------------------------------------------


class AnnotationBase(BaseModel):
    block_id: str
    kind: Literal["highlight", "insight"] = "highlight"
    target_lang: AnnotationLang
    text_version: int = 1
    start_offset: int = Field(ge=0)
    end_offset: int = Field(ge=0)
    selected_text: str = ""
    prefix: str = ""
    suffix: str = ""
    color: AnnotationColor = "yellow"
    note_md: str = ""


class AnnotationCreate(AnnotationBase):
    pass


class AnnotationUpdate(BaseModel):
    color: AnnotationColor | None = None
    note_md: str | None = None
    start_offset: int | None = Field(default=None, ge=0)
    end_offset: int | None = Field(default=None, ge=0)
    text_version: int | None = None


class Annotation(AnnotationBase):
    id: str
    paper_id: str
    created_at: str = ""
    updated_at: str = ""


class PaperStateSnapshot(BaseModel):
    """Authoritative full-state snapshot for DB-First SSE initial sync & reconnect."""

    paper: PaperDetail
    active_job: JobState | None = None
    blocks: list[PaperBlock] = Field(default_factory=list)
    annotations: list[Annotation] = Field(default_factory=list)
    server_time: str


CollectionName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]


class CollectionCreate(BaseModel):
    name: CollectionName
    description: str = ""
    color: str = "#6366f1"
    icon: str = "folder"


class CollectionUpdate(BaseModel):
    name: CollectionName | None = None
    description: str | None = None
    color: str | None = None
    icon: str | None = None


class Collection(BaseModel):
    id: str
    name: str
    description: str = ""
    color: str = "#6366f1"
    icon: str = "folder"
    paper_count: int = 0
    created_at: str = ""
    updated_at: str = ""


class GlossaryTermCreate(BaseModel):
    category: GlossaryCategory = "Custom"
    source: str = Field(min_length=1, max_length=160)
    target: str = ""
    keep_english: bool = True
    enabled: bool = True
    note: str = ""


class GlossaryTermUpdate(BaseModel):
    category: GlossaryCategory | None = None
    source: str | None = Field(default=None, min_length=1, max_length=160)
    target: str | None = None
    keep_english: bool | None = None
    enabled: bool | None = None
    note: str | None = None


class GlossaryTerm(BaseModel):
    id: int
    category: GlossaryCategory
    source: str
    target: str = ""
    keep_english: bool = True
    enabled: bool = True
    is_builtin: bool = False
    note: str = ""
    created_at: str = ""


_CommunityURL = Annotated[str, AfterValidator(validate_community_url)]


def mask_api_key(key: str) -> str | None:
    """Return a non-reversible masked preview of a configured API key, or None if empty."""
    cleaned = (key or "").strip()
    if not cleaned:
        return None
    if len(cleaned) >= 10:
        return f"{cleaned[:3]}••••{cleaned[-4:]}"
    return "••••"


class PublicSettings(BaseModel):
    """HTTP-safe projection of `Settings` that never exposes plaintext `api_key`."""

    model_config = ConfigDict(extra="ignore")

    base_url: str = DEFAULT_LLM_BASE_URL
    api_key_configured: bool = False
    api_key_preview: str | None = None
    default_model: str = DEFAULT_MODEL
    prescan_model: str = ""
    translate_model: str = ""
    polish_model: str = ""
    companion_model: str = ""
    fallback_model: str = ""
    community_source_url: _CommunityURL = Field(
        default_factory=lambda: os.environ.get("PAPERFLOW_COMMUNITY_SOURCE_URL", config.OFFICIAL_COMMUNITY_SOURCE_URL),
        validate_default=True,
    )
    community_gateway_url: _CommunityURL = Field(
        default_factory=lambda: os.environ.get("PAPERFLOW_COMMUNITY_GATEWAY_URL", config.OFFICIAL_COMMUNITY_GATEWAY_URL),
        validate_default=True,
    )
    paper_concurrency: int = Field(default=DEFAULT_PAPER_CONCURRENCY, ge=1, le=8)
    llm_concurrency: int = Field(default=DEFAULT_LLM_CONCURRENCY, ge=1, le=24)
    theme: ThemeMode = "system"
    enabled_glossary_categories: list[GlossaryCategory] = Field(
        default_factory=lambda: ["LLM", "Agent", "Infra", "RecSys", "Custom"]
    )


class Settings(BaseModel):
    """Runtime settings and per-stage LLM model choices persisted in SQLite."""

    model_config = ConfigDict(extra="ignore")

    base_url: str = DEFAULT_LLM_BASE_URL
    api_key: str = DEFAULT_LLM_API_KEY
    default_model: str = DEFAULT_MODEL
    prescan_model: str = ""
    translate_model: str = ""
    polish_model: str = ""
    companion_model: str = ""
    fallback_model: str = ""
    community_source_url: _CommunityURL = Field(
        default_factory=lambda: os.environ.get("PAPERFLOW_COMMUNITY_SOURCE_URL", config.OFFICIAL_COMMUNITY_SOURCE_URL),
        validate_default=True,
    )
    community_gateway_url: _CommunityURL = Field(
        default_factory=lambda: os.environ.get("PAPERFLOW_COMMUNITY_GATEWAY_URL", config.OFFICIAL_COMMUNITY_GATEWAY_URL),
        validate_default=True,
    )
    paper_concurrency: int = Field(default=DEFAULT_PAPER_CONCURRENCY, ge=1, le=8)
    llm_concurrency: int = Field(default=DEFAULT_LLM_CONCURRENCY, ge=1, le=24)
    theme: ThemeMode = "system"
    enabled_glossary_categories: list[GlossaryCategory] = Field(
        default_factory=lambda: ["LLM", "Agent", "Infra", "RecSys", "Custom"]
    )

    def resolve_model(self, stage: ModelStage) -> str:
        """Resolve effective model for a given pipeline stage with fallback to default_model."""
        stage_map: dict[ModelStage, str] = {
            "prescan": self.prescan_model,
            "translate": self.translate_model,
            "polish": self.polish_model,
            "companion": self.companion_model,
        }
        chosen = stage_map[stage].strip()
        return chosen if chosen else self.default_model.strip()

    def to_public(self) -> PublicSettings:
        """Convert to HTTP-safe `PublicSettings` without exposing plaintext `api_key`."""
        preview = mask_api_key(self.api_key)
        return PublicSettings(
            **self.model_dump(exclude={"api_key"}),
            api_key_configured=preview is not None,
            api_key_preview=preview,
        )


def _validate_model_base_url(value: str) -> str:
    if not value:
        return value
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise ValueError("模型接口必须是有效的 HTTP 或 HTTPS 地址，且不能在 URL 中携带凭据")
    return value


_ModelBaseURL = Annotated[str, StringConstraints(strip_whitespace=True), AfterValidator(_validate_model_base_url)]


class SettingsUpdate(BaseModel):
    base_url: _ModelBaseURL | None = None
    api_key: str | None = None
    default_model: str | None = None
    prescan_model: str | None = None
    translate_model: str | None = None
    polish_model: str | None = None
    companion_model: str | None = None
    fallback_model: str | None = None
    community_source_url: _CommunityURL | None = None
    community_gateway_url: _CommunityURL | None = None
    paper_concurrency: int | None = Field(default=None, ge=1, le=8)
    llm_concurrency: int | None = Field(default=None, ge=1, le=24)
    theme: ThemeMode | None = None
    enabled_glossary_categories: list[GlossaryCategory] | None = None

# ---------------------------------------------------------------------------
# AI Companion Chat & Cross-Paper Comparison
# ---------------------------------------------------------------------------


class ChatCitation(BaseModel):
    paper_id: str
    block_id: str | None = None
    section_title: str = ""
    excerpt: str = ""


class ChatMessage(BaseModel):
    id: str
    thread_id: str
    role: ChatRole
    content_md: str
    citations: list[ChatCitation] = Field(default_factory=list)
    model_used: str | None = None
    created_at: str = ""


class ChatThread(BaseModel):
    id: str
    paper_id: str | None = None
    scope: ChatScope = "paper"
    anchor_block_id: str | None = None
    title: str = ""
    paper_ids: list[str] = Field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""


class ChatSendRequest(BaseModel):
    thread_id: str | None = None
    paper_id: str
    scope: ChatScope = "paper"
    block_id: str | None = None
    selected_text: str | None = None
    formula_latex: str | None = None
    question: str = Field(min_length=1, max_length=8000)
    ref_block_ids: list[str] = Field(default_factory=list)
    current_section_title: str | None = None

    @field_validator("question")
    @classmethod
    def _require_nonblank_question(cls, question: str) -> str:
        if not question.strip():
            raise ValueError("A question is required")
        return question


class ChatSendResponse(BaseModel):
    thread: ChatThread
    user_message: ChatMessage
    assistant_message: ChatMessage


class FormulaExplainRequest(BaseModel):
    paper_id: str
    block_id: str | None = None
    latex: str = Field(min_length=1, max_length=12000)
    surrounding_text: str = ""


class FormulaExplainResponse(BaseModel):
    latex: str
    explanation_md: str
    symbols: list[dict[str, str]] = Field(default_factory=list)
    macros_used: dict[str, str] = Field(default_factory=dict)


class CompareRequest(BaseModel):
    paper_ids: list[str] = Field(min_length=2, max_length=8)
    dimensions: list[str] = Field(default_factory=list)
    focus_question: str | None = None


class CompareDimensionRow(BaseModel):
    dimension: str
    values: dict[str, str] = Field(default_factory=dict)
    synthesis: str = ""


class CompareResult(BaseModel):
    paper_ids: list[str]
    papers: list[PaperSummary] = Field(default_factory=list)
    rows: list[CompareDimensionRow] = Field(default_factory=list)
    summary_md: str = ""
    thread_id: str | None = None
    model_used: str | None = None
    generated_at: str = ""


# ---------------------------------------------------------------------------
# Ingestion, Bookmarklet, Search & Miscellaneous API Payloads
# ---------------------------------------------------------------------------


class PaperIngestRequest(BaseModel):
    inputs: list[str] = Field(min_length=1, max_length=50)
    collection_id: str | None = None
    tags: list[str] = Field(default_factory=list)
    force_retranslate: bool = False


class PaperIngestResultItem(BaseModel):
    input_raw: str
    paper_id: str | None = None
    job_id: str | None = None
    deduplicated: bool = False
    status: Literal["queued", "existing", "error"]
    error: str | None = None


class PaperIngestResponse(BaseModel):
    items: list[PaperIngestResultItem] = Field(default_factory=list)


class ReferenceResolveRequest(BaseModel):
    title: str = ""
    authors: str = ""
    year: str = ""
    venue: str = ""
    arxiv_id: str | None = None
    doi: str | None = None
    url: str | None = None
    raw_text: str = ""


class ReferenceResolveResponse(BaseModel):
    arxiv_id: str | None = None
    arxiv_url: str | None = None
    pdf_url: str | None = None
    landing_url: str | None = None
    doi: str | None = None
    preferred_url: str | None = None
    preferred_label: str = ""
    ingest_input: str | None = None
    existing_paper_id: str | None = None
    existing_paper_title: str | None = None
    source: Literal["parsed", "library", "arxiv", "openalex", "crossref", "none"] = "none"


class PaperPatchRequest(BaseModel):
    reading_status: ReadingStatus | None = None
    starred: bool | None = None
    reading_progress: float | None = Field(default=None, ge=0.0, le=1.0)
    last_scroll_anchor: str | None = None
    active_mode: RenderMode | None = None
    tags: list[str] | None = None
    title_zh: str | None = None
    user_rating: float | None = Field(default=None, ge=0.5, le=5.0, multiple_of=0.5, strict=True)
    mark_opened: bool = False


PaperUpdateRequest = PaperPatchRequest  # Preserve the existing OpenAPI component name.


class ApplyPolishRequest(BaseModel):
    block_ids: list[str] | None = None


class RetranslateBlockRequest(BaseModel):
    hint: str | None = None
    model_override: str | None = None


class BookmarkletPayload(BaseModel):
    """Payload delivered by the browser bookmarklet via `?open=<url>&token=<token>` or POST."""

    url: str = Field(min_length=1, max_length=2048)
    title: str | None = None
    token: str | None = None
    auto_start: bool = False
    selected_text: str | None = None


class SearchHit(BaseModel):
    paper_id: str
    paper_title: str
    paper_title_zh: str | None = None
    block_id: str | None = None
    section_title: str = ""
    field: SearchField
    snippet: str
    score: float = 0.0
    match_mode: SearchMatchMode


class SearchResponse(BaseModel):
    query: str
    match_mode: SearchMatchMode
    total: int
    hits: list[SearchHit] = Field(default_factory=list)


class ExportResponse(BaseModel):
    filename: str
    mime_type: str
    content: str


class ModelInfo(BaseModel):
    id: str
    owned_by: str = ""


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    db_ready: bool
    babeldoc_ready: bool
    active_jobs: int = 0


class BootstrapResponse(BaseModel):
    client_token: str
    version: str
    settings: PublicSettings


# ---------------------------------------------------------------------------
# AI-Native Reading Capabilities (Inline Explain, Smart Focus, Diagram, Omni-Ask)
# ---------------------------------------------------------------------------


class InlineTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=32_000)


class InlineExplainRequest(BaseModel):
    paper_id: str
    block_id: str
    selected_text: str | None = Field(default=None, max_length=32_000)
    formula_latex: str | None = Field(default=None, max_length=8_000)
    question: str | None = Field(default=None, max_length=16_000)
    history: list[InlineTurn] = Field(default_factory=list, max_length=60)


class InlineExplainResponse(BaseModel):
    answer_md: str
    key_takeaway: str = ""
    followups: list[str] = Field(default_factory=list)
    symbols: list[dict[str, str]] = Field(default_factory=list)
    model_used: str = ""


class SuggestQuestionsRequest(BaseModel):
    paper_id: str
    block_id: str
    selected_text: str | None = Field(default=None, max_length=32_000)
    formula_latex: str | None = Field(default=None, max_length=8_000)


class SuggestQuestionsResponse(BaseModel):
    questions: list[str] = Field(default_factory=list)
    model_used: str = ""


FocusCategory = Literal["core_innovation", "key_method", "key_result", "limitation"]


class FocusBlockItem(BaseModel):
    block_id: str
    category: FocusCategory
    reason: str


class FocusMapResponse(BaseModel):
    paper_id: str
    items: list[FocusBlockItem] = Field(default_factory=list)
    total_translatable: int = 0
    generated_at: str = ""
    model_used: str = ""


class DiagramNodeInfo(BaseModel):
    id: str
    label: str
    detail: str
    block_id: str | None = None
    section_title: str | None = None


class DiagramResponse(BaseModel):
    paper_id: str
    title: str = ""
    summary: str = ""
    mermaid_code: str = ""
    visual_kind: Literal["interactive_html", "mermaid"] = "mermaid"
    visual_html: str = ""
    nodes: list[DiagramNodeInfo] = Field(default_factory=list)
    generated_at: str = ""
    updated_at: str = ""
    model_used: str = ""


class LibraryCitation(BaseModel):
    paper_id: str
    paper_title: str
    block_id: str | None = None
    section_title: str | None = None
    excerpt: str = ""


class AskLibraryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=16_000)
    current_paper_id: str | None = None
    limit_papers: int = Field(default=6, ge=1, le=12)
    history: list[InlineTurn] = Field(default_factory=list, max_length=60)


class AskLibraryResponse(BaseModel):
    answer_md: str
    citations: list[LibraryCitation] = Field(default_factory=list)
    matched_paper_count: int = 0
    context_paper_count: int = 0
    followups: list[str] = Field(default_factory=list)
    model_used: str = ""


class ModelTestRequest(BaseModel):
    base_url: _ModelBaseURL = Field(min_length=1, max_length=2048)
    api_key: str | None = Field(default=None, max_length=2048)


# ---------------------------------------------------------------------------
# PDF-Aligned Editorial Layout Profile & LLM Layout Enrichment
# ---------------------------------------------------------------------------

LayoutMastheadStyle = Literal["centered_academic", "editorial_left"]
LayoutCalloutStyle = Literal["key_takeaway", "contribution", "finding", "note"]
LayoutBodyFontFamily = Literal["serif", "sans"]
LayoutGroupKind = Literal["key_points", "steps", "comparison", "secondary_detail"]


class LayoutCalloutItem(BaseModel):
    block_id: str
    style: LayoutCalloutStyle = "key_takeaway"
    badge: str = "核心结论"


class LayoutBlockGroup(BaseModel):
    block_ids: list[str]
    kind: LayoutGroupKind
    title: str = ""


class LayoutMarginNote(BaseModel):
    block_id: str
    label: str


class PaperLayoutHints(BaseModel):
    paper_id: str
    layout_version: int = 1
    masthead_style: LayoutMastheadStyle = "centered_academic"
    has_title_rules: bool = True
    column_count: int = 1
    body_font_family: LayoutBodyFontFamily = "serif"
    block_roles: dict[str, str] = Field(default_factory=dict)
    callouts: list[LayoutCalloutItem] = Field(default_factory=list)
    compact_block_ids: list[str] = Field(default_factory=list)
    groups: list[LayoutBlockGroup] = Field(default_factory=list)
    margin_notes: list[LayoutMarginNote] = Field(default_factory=list)
    summary_notes: str = ""
    llm_enriched: bool = False
    model_used: str = ""
    generated_at: str = ""


# ---------------------------------------------------------------------------
# Discover Plaza (`发现` Tab) Contracts
# ---------------------------------------------------------------------------

DiscoverChannel = Literal["all", "hf", "alphaxiv", "venue", "hn"]
DiscoverWindow = Literal["1d", "7d", "30d"]
DiscoverVenue = Literal[
    "ICLR", "NeurIPS", "ICML", "ACL", "CVPR", "EMNLP", "AAAI", "COLM",
    "ECCV", "ICCV", "MLSys", "KDD", "WWW", "SIGIR", "RecSys",
]
DiscoverTier = Literal["all", "oral", "spotlight", "poster"]
DiscoverSort = Literal["hot", "relevance", "newest"]
DiscoverLocalState = Literal["none", "queued", "processing", "ready", "failed"]
DiscoverSourceId = Literal["hf", "alphaxiv", "venue", "hn", "github", "media", "arxiv", "openalex"]
DiscoverItemKind = Literal["paper", "article"]
DiscoverCommunitySubsource = Literal["all", "github", "hn", "media"]
DiscoverVenueTier = Literal["oral", "spotlight", "poster"]


class DiscoverSourceBadge(BaseModel):
    source: DiscoverSourceId
    label: str
    url: str | None = None
    score: int | float | None = None
    comments: int | None = None


class DiscoverPaperItem(BaseModel):
    canonical_key: str
    item_kind: DiscoverItemKind = "paper"
    arxiv_id: str | None = None
    title: str
    title_zh: str | None = None
    tldr_zh: str | None = None
    abstract: str = ""
    abstract_zh: str | None = None
    authors: list[str] = Field(default_factory=list)
    primary_org: str | None = None
    org_icon_url: str | None = None
    published_at: str | None = None
    year: int | None = None
    venue_label: str | None = None
    venue_tier: DiscoverVenueTier | None = None
    topics: list[str] = Field(default_factory=list)
    code_url: str | None = None
    github_url: str | None = None
    github_stars: int | None = None
    pdf_url: str | None = None
    paper_url: str | None = None
    sources: list[DiscoverSourceBadge] = Field(default_factory=list)
    hot_score: float = 0.0
    relevance_score: float | None = None
    relevance_reason: str | None = None
    enriched: bool = False
    local_paper_id: str | None = None
    local_state: DiscoverLocalState = "none"
    local_progress: float | None = None


class DiscoverSourceWarning(BaseModel):
    source: DiscoverSourceId
    message: str


class DiscoverVenueOption(BaseModel):
    venue: DiscoverVenue
    years: list[int]
    default_year: int


class DiscoverFeedResponse(BaseModel):
    channel: DiscoverChannel
    items: list[DiscoverPaperItem] = Field(default_factory=list)
    total_count: int = 0
    all_count: int = 0
    offset: int = 0
    has_more: bool = False
    tier_counts: dict[DiscoverVenueTier, int] = Field(default_factory=dict)
    fetched_at: str | None = None
    stale: bool = False
    refreshing: bool = False
    source_warnings: list[DiscoverSourceWarning] = Field(default_factory=list)
    interests: list[str] = Field(default_factory=list)
    profile_hash: str
    available_venues: list[DiscoverVenueOption] = Field(default_factory=list)
    available_tiers: list[DiscoverVenueTier] = Field(default_factory=list)
    llm_available: bool = True


class DiscoverEnrichInputItem(BaseModel):
    canonical_key: str = Field(min_length=1, max_length=256)
    title: str = Field(min_length=1, max_length=512)
    abstract: str = Field(default="", max_length=8000)
    topics: list[str] = Field(default_factory=list, max_length=8)
    venue_label: str | None = Field(default=None, max_length=120)

    @field_validator("topics")
    @classmethod
    def _cap_topic_lengths(cls, values: list[str]) -> list[str]:
        return [v.strip()[:64] for v in values if isinstance(v, str) and v.strip()][:8]


class DiscoverEnrichRequest(BaseModel):
    mode: Literal["card", "detail"]
    items: list[DiscoverEnrichInputItem] = Field(min_length=1, max_length=20)

    @model_validator(mode="after")
    def _enforce_mode_item_cap(self) -> Self:
        if self.mode == "detail" and len(self.items) > 1:
            raise ValueError("detail mode accepts at most 1 item")
        return self


class DiscoverEnrichmentData(BaseModel):
    canonical_key: str
    title_zh: str | None = None
    tldr_zh: str | None = None
    abstract_zh: str | None = None
    tags: list[str] = Field(default_factory=list)
    relevance_score: float | None = None
    relevance_reason: str | None = None


class DiscoverEnrichResponse(BaseModel):
    items: dict[str, DiscoverEnrichmentData] = Field(default_factory=dict)
    llm_available: bool = True
    profile_hash: str


class DiscoverInterestsRequest(BaseModel):
    interests: list[str] = Field(default_factory=list, max_length=24)

    @field_validator("interests")
    @classmethod
    def _validate_interests(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in values:
            item = re.sub(r"\s+", " ", str(raw)).strip()
            if not item:
                continue
            if len(item) > 40:
                raise ValueError("Each interest keyword must be at most 40 characters")
            key = item.casefold()
            if key not in seen:
                seen.add(key)
                cleaned.append(item)
        if len(cleaned) > 24:
            raise ValueError("At most 24 interest keywords are allowed")
        return cleaned


class DiscoverInterestsResponse(BaseModel):
    interests: list[str] = Field(default_factory=list)
    profile_hash: str


class DiscoverImportRequest(BaseModel):
    canonical_key: str = Field(min_length=1, max_length=256)
    item_kind: DiscoverItemKind = "paper"
    arxiv_id: str | None = Field(default=None, max_length=64)
    paper_url: str | None = Field(default=None, max_length=2048)
    pdf_url: str | None = Field(default=None, max_length=2048)
    title: str | None = Field(default=None, max_length=512)
    authors: list[str] = Field(default_factory=list, max_length=64)
    abstract: str | None = Field(default=None, max_length=16000)
    year: int | None = Field(default=None, ge=1800, le=2100)
    venue: str | None = Field(default=None, max_length=200)


class DiscoverImportResponse(BaseModel):
    paper_id: str
    job_id: str | None = None
    state: DiscoverLocalState
    deduplicated: bool = False
    canonical_key: str
    resolved_arxiv_id: str | None = None

