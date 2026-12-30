"""Central configuration, filesystem layout, and anti-OOM budgets for PaperFlow."""

from __future__ import annotations

import os
import re
from ipaddress import ip_address
from pathlib import Path
from urllib.parse import urlsplit

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


def get_data_dir() -> Path:
    """Resolve the active data directory (honors PAPERFLOW_DATA_DIR override)."""
    raw = os.environ.get("PAPERFLOW_DATA_DIR")
    return Path(raw).expanduser().resolve() if raw else (PROJECT_ROOT / "data").resolve()


DATA_DIR: Path = get_data_dir()
DB_PATH: Path = DATA_DIR / "paperflow.db"
CLIENT_TOKEN_PATH: Path = DATA_DIR / ".client_token"

FRONTEND_DIST_DIR: Path = PROJECT_ROOT / "frontend" / "dist"
BABELDOC_PYTHON: Path = PROJECT_ROOT / ".babeldoc" / "bin" / "python"

# Network access is strictly loopback
ALLOWED_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost"})

# Providers are configured by the user.
DEFAULT_LLM_BASE_URL: str = ""
DEFAULT_LLM_API_KEY: str = ""
DEFAULT_MODEL: str = ""

# Official public community catalog, submission gateway, and GitHub Device Flow OAuth App.
OFFICIAL_COMMUNITY_SOURCE_URL: str = "https://paperflow-cdn.nowlab.app/published"
OFFICIAL_COMMUNITY_GATEWAY_URL: str = "https://paperflow-api.nowlab.app"
GITHUB_OAUTH_CLIENT_ID: str = "Ov23liRQXeoCfX4sbEZN"


def validate_community_url(value: str) -> str:
    """Normalize a community endpoint base URL, without credentials or URL parameters."""
    value = value.strip()
    if not value:
        return ""
    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname or ""
        if (
            re.search(r"[\x00-\x20\x7f\\?#]", value)
            or parsed.scheme not in {"http", "https"}
            or not hostname
            or "%" in parsed.netloc
            or parsed.username is not None
            or parsed.password is not None
            or parsed.port == 0
            or parsed.netloc.endswith(":")
            or any(part in {".", ".."} for part in parsed.path.split("/"))
            or re.search(r"%(?![0-9a-fA-F]{2})", parsed.path)
            or re.search(r"%(?:25)*(?:2e|2f|5c)", parsed.path, re.IGNORECASE)
        ):
            raise ValueError
        try:
            ip_address(hostname)
        except ValueError:
            name = hostname.rstrip(".").encode("idna").decode("ascii")
            if len(name) > 253 or any(
                not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", label)
                for label in name.split(".")
            ) or hostname.endswith(".."):
                raise ValueError from None
    except (ValueError, UnicodeError):
        raise ValueError("Expected an HTTP(S) community URL without credentials, query, or fragment") from None
    return value.rstrip("/")

# 500K-calibrated context & section-scale chunking budgets (lossless full-paper reading on 50–100+ page papers)
PRESCAN_MAX_CHARS: int = 240_000
CHUNK_TARGET_CHARS: int = 10_000
CHUNK_MAX_CHARS: int = 14_000
CHUNK_MAX_BLOCKS: int = 45
BRIEF_MAX_CHARS: int = 4_000
SLIDING_WINDOW_BLOCKS: int = 6
SLIDING_WINDOW_CHARS: int = 6_000
COMPANION_MAX_CONTEXT_TOKENS: int = 240_000
COMPARE_MAX_CONTEXT_TOKENS: int = 240_000

# Two-level concurrency & arXiv rate limiting
DEFAULT_PAPER_CONCURRENCY: int = 2
DEFAULT_LLM_CONCURRENCY: int = 6
ARXIV_MIN_INTERVAL_SEC: float = 3.0
ARXIV_USER_AGENT: str = "PaperFlow/0.1 (local-academic-reader; +http://127.0.0.1:8765)"

# Safe remote fetch caps (SSRF + DoS protection)
SAFE_FETCH_TIMEOUT_SEC: float = 30.0
SAFE_FETCH_MAX_REDIRECTS: int = 5
SAFE_FETCH_MAX_HTML_BYTES: int = 20 * 1024 * 1024
SAFE_FETCH_MAX_ASSET_BYTES: int = 15 * 1024 * 1024
SAFE_FETCH_MAX_PDF_BYTES: int = 100 * 1024 * 1024
SAFE_FETCH_MAX_TEX_BYTES: int = 50 * 1024 * 1024

# Translation QA thresholds
QA_COMPRESSION_MIN_EN_WORDS: int = 40
QA_COMPRESSION_MIN_ZH_RATIO: float = 0.55
QA_MAX_BLOCK_RETRIES: int = 2

SSE_HEARTBEAT_INTERVAL_SEC: float = 20.0

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def ensure_data_dirs(data_dir: Path | None = None) -> Path:
    """Create data/, data/papers/, and data/logs/ with owner-only permissions."""
    root = (data_dir or DATA_DIR).resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    (root / "papers").mkdir(mode=0o700, parents=True, exist_ok=True)
    (root / "logs").mkdir(mode=0o700, parents=True, exist_ok=True)
    return root


def validate_safe_id(identifier: str, label: str = "id") -> str:
    """Reject path traversal or malformed identifiers before filesystem access."""
    if not identifier or not _SAFE_ID_RE.match(identifier) or ".." in identifier:
        raise ValueError(f"Invalid {label}: {identifier!r}")
    return identifier


def get_paper_dir(paper_id: str, data_dir: Path | None = None) -> Path:
    """Return the validated storage directory for a paper."""
    safe_id = validate_safe_id(paper_id, label="paper_id")
    base = ((data_dir or DATA_DIR).resolve() / "papers").resolve()
    target = (base / safe_id).resolve()
    if base not in target.parents:
        raise ValueError(f"Paper path escapes papers directory: {paper_id!r}")
    return target


def get_paper_assets_dir(paper_id: str, data_dir: Path | None = None) -> Path:
    """Return the offline assets directory for a paper."""
    return get_paper_dir(paper_id, data_dir=data_dir) / "assets"
