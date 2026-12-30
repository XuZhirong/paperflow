"""REST API routers for PaperFlow."""

from .ai import router as ai_router
from .community import router as community_router
from .discover import router as discover_router
from .library import router as library_router
from .papers import router as papers_router

__all__ = ["ai_router", "community_router", "discover_router", "library_router", "papers_router"]
