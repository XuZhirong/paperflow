"""Bounded requests to community sources and an app-local catalog cache."""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any

import httpx
from pydantic import BaseModel, Field, ValidationError

from .. import security
from .bundle import CatalogItem, CommunityError, parse_wire_json

CATALOG_TTL_SECONDS = 600
CATALOG_BYTES = 10 * 1024 * 1024


class CatalogResponse(BaseModel):
    configured: bool
    reachable: bool
    items: list[CatalogItem] = Field(default_factory=list)
    error: str | None = None


async def fetch_file(url: str, *, max_bytes: int, private: bool, timeout: float = 30.0) -> bytes:
    try:
        response = await security.safe_fetch(
            url, max_bytes=max_bytes, timeout=timeout, allow_private=private, https_only=not private,
        )
    except security.SSRFBlockedError:
        raise CommunityError("Community source address is blocked by the network policy") from None
    except (httpx.HTTPError, httpx.InvalidURL, OSError, TimeoutError, ValueError):
        raise CommunityError("Could not fetch a community file within its resource limits") from None
    if response.status_code != 200:
        raise CommunityError(f"Community source returned HTTP {response.status_code}")
    return response.content


def private_source_enabled() -> bool:
    return os.environ.get("PAPERFLOW_ALLOW_PRIVATE_COMMUNITY_SOURCE") == "1"


def _parse_catalog(content: bytes) -> list[CatalogItem]:
    try:
        payload: Any = parse_wire_json(content)
        if isinstance(payload, dict):
            if payload.get("schema_version", 1) != 1:
                raise CommunityError("Unsupported community catalog version")
            payload = payload.get("papers", payload.get("items"))
        if not isinstance(payload, list):
            raise CommunityError("Invalid community catalog")
        items = [CatalogItem.model_validate(item) for item in payload]
    except ValidationError:
        raise CommunityError("Invalid community catalog") from None
    if len({item.slug for item in items}) != len(items):
        raise CommunityError("Duplicate community catalog slug")
    return items


class CommunityCatalog:
    def __init__(self) -> None:
        self._entry: tuple[tuple[str, bool], float, CatalogResponse] | None = None
        self._lock = asyncio.Lock()

    async def get(self, url: str, *, refresh: bool = False) -> CatalogResponse:
        if not url:
            return CatalogResponse(configured=False, reachable=False)
        target = (url, private_source_enabled())
        async with self._lock:
            if not refresh and self._entry and self._entry[0] == target and self._entry[1] > time.monotonic():
                return self._entry[2]
            try:
                content = await fetch_file(f"{url}/catalog.json", max_bytes=CATALOG_BYTES, private=target[1], timeout=8.0)
                items = _parse_catalog(content)
            except CommunityError as exc:
                self._entry = None
                return CatalogResponse(configured=True, reachable=False, error=str(exc))
            response = CatalogResponse(configured=True, reachable=True, items=items)
            self._entry = (target, time.monotonic() + CATALOG_TTL_SECONDS, response)
            return response
