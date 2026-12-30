"""PaperFlow Discover Plaza (`发现` Tab) backend package."""

from .enricher import DiscoverEnricher, compute_profile_hash
from .service import (
    FEED_TTL_SEC,
    REFRESH_COOLDOWN_SEC,
    SEARCH_TTL_SEC,
    VENUE_TTL_SEC,
    DiscoverService,
    compute_hot_score,
    map_pipeline_to_local_state,
    merge_and_score_items,
)
from .sources import (
    AVAILABLE_VENUES,
    VENUE_DEFAULT_YEAR,
    extract_arxiv_id_from_any,
    fetch_alphaxiv_papers,
    fetch_hf_papers,
    fetch_hn_papers,
    fetch_venue_papers,
    make_canonical_key,
    sanitize_external_url,
    sanitize_org_icon_url,
    search_discover_papers,
)

__all__ = [
    "AVAILABLE_VENUES",
    "FEED_TTL_SEC",
    "REFRESH_COOLDOWN_SEC",
    "SEARCH_TTL_SEC",
    "VENUE_DEFAULT_YEAR",
    "VENUE_TTL_SEC",
    "DiscoverEnricher",
    "DiscoverService",
    "compute_hot_score",
    "compute_profile_hash",
    "extract_arxiv_id_from_any",
    "fetch_alphaxiv_papers",
    "fetch_hf_papers",
    "fetch_hn_papers",
    "fetch_venue_papers",
    "make_canonical_key",
    "map_pipeline_to_local_state",
    "merge_and_score_items",
    "sanitize_external_url",
    "sanitize_org_icon_url",
    "search_discover_papers",
]
