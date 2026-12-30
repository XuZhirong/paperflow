"""Public exports for PaperFlow multi-source resolution, acquisition, TeX & DOM extraction."""

from __future__ import annotations

from .dom_extractor import (
    extract_blocks_and_quality,
    extract_document_metadata,
    reconcile_toc_with_blocks,
)
from .fetcher import (
    AcquiredPaperSources,
    ArxivRateLimiter,
    acquire_paper_sources,
    ensure_origin_pdf,
    get_arxiv_rate_limiter,
    is_valid_latexml_html,
    rate_limited_safe_fetch,
)
from .layout_enricher import (
    analyze_pdf_layout_profile,
    get_layout_hints_path,
    load_layout_hints,
    optimize_layout_with_llm,
    save_layout_hints,
)
from .pdf_visuals import (
    VisualAlignmentReport,
    align_blocks_with_pdf_visuals,
    has_unupgraded_visual_blocks,
    relocate_stranded_heading_floats,
)
from .pymupdf_lock import PYMUPDF_LOCK
from .resolver import (
    ResolvedInput,
    is_high_confidence_paper_match,
    parse_arxiv_id,
    parse_arxiv_url,
    resolve_input,
)
from .tex_engine import (
    TexContext,
    TexStandaloneFigureAsset,
    UnsafeArchiveError,
    extract_standalone_tex_figures,
    extract_tex_context,
)

__all__ = [
    "ResolvedInput",
    "TexContext",
    "TexStandaloneFigureAsset",
    "AcquiredPaperSources",
    "VisualAlignmentReport",
    "resolve_input",
    "acquire_paper_sources",
    "ensure_origin_pdf",
    "extract_tex_context",
    "extract_standalone_tex_figures",
    "extract_blocks_and_quality",
    "align_blocks_with_pdf_visuals",
    "has_unupgraded_visual_blocks",
    "relocate_stranded_heading_floats",
    "analyze_pdf_layout_profile",
    "optimize_layout_with_llm",
    "load_layout_hints",
    "save_layout_hints",
    "get_layout_hints_path",
    "PYMUPDF_LOCK",
    # Supporting utilities
    "ArxivRateLimiter",
    "get_arxiv_rate_limiter",
    "rate_limited_safe_fetch",
    "is_valid_latexml_html",
    "extract_document_metadata",
    "reconcile_toc_with_blocks",
    "parse_arxiv_id",
    "parse_arxiv_url",
    "is_high_confidence_paper_match",
    "UnsafeArchiveError",
]
