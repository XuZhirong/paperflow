"""Offline tests for paper identity icons, ratings, and card backfill."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import socket
from collections.abc import AsyncIterator
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend import security
from backend.companion import AICompanionService
from backend.config import get_paper_assets_dir, get_paper_dir
from backend.db import Database
from backend.main import create_app
from backend.schemas import FrontMatterLink, PaperBlock, PaperDetail, PaperFrontMatter, PaperLayoutHints
from backend.sources import fetcher as paper_fetcher
from backend.sources import paper_identity
from backend.sources import resolver as paper_resolver
from backend.sources.dom_extractor import extract_blocks_and_quality
from backend.sources.layout_enricher import (
    _build_layout_llm_prompt,
    analyze_pdf_layout_profile,
    load_layout_hints,
    optimize_layout_with_llm,
    save_layout_hints,
)
from backend.sources.paper_identity import (
    CARD_META_FIELDS,
    _icon_image,
    card_assessment_updates,
    fetch_org_icon,
    find_paper_emblem,
    normalize_ai_rating,
    normalize_org_domain,
)
from backend.translator.llm_client import _LLM_PRIORITY, LLMRequestError, llm_priority
from backend.translator.pipeline import TranslationPipeline, build_prescan_input


def _image_bytes(image: Image.Image, image_format: str = "PNG", **options: Any) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=image_format, **options)
    return buffer.getvalue()


_PNG = _image_bytes(Image.new("RGB", (48, 48), "navy"))
_UNPEEKABLE_WEBP = b"RIFF\x0c\0\0\0WEBPJUNK\0\0\0\0"
_CLASS_ONLY_SVG = (
    b'<svg xmlns="http://www.w3.org/2000/svg"><style>.a{fill:red}.b{fill:blue}</style>'
    b'<path class="a" d="M0 0h10v10z"/><polygon class="b" points="0,10 10,0 10,10"/></svg>'
)
_EXAMPLE_ICON_SERVICE_URLS = [
    "https://www.google.com/s2/favicons?domain=example.org&sz=128",
    "https://www.google.com/s2/favicons?domain=www.example.org&sz=128",
    "https://icons.duckduckgo.com/ip3/example.org.ico",
    "https://icons.duckduckgo.com/ip3/www.example.org.ico",
]
_TOKEN = "paper-card-metadata-test-token"
_HEADERS = {"X-PF-Token": _TOKEN, "Origin": "http://127.0.0.1:8765"}


@pytest.fixture
async def db(tmp_path: Path) -> AsyncIterator[Database]:
    db = Database(tmp_path / "paperflow.db")
    await db.init_db()
    try:
        yield db
    finally:
        await db.close()


async def _paper(db: Database, key: str = "example") -> PaperDetail:
    return await db.create_paper(
        canonical_key=f"paper:{key}", input_raw="2603.00001", input_kind="arxiv_id",
        title=f"Paper {key}", authors=["Taylor Example"],
    )


def _write_emblem(paper_id: str, data_dir: Path) -> str:
    folder = get_paper_assets_dir(paper_id, data_dir=data_dir)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "emblem.png").write_bytes(_PNG)
    return f"/api/papers/{paper_id}/assets/emblem.png"


def _image_block(paper_id: str, src: str, *, order_index: int = 0) -> PaperBlock:
    return PaperBlock(
        paper_id=paper_id, block_id="b_logo", order_index=order_index, translatable=False,
        kind="passthrough", dom_tag="img", en_html=f'<img src="{src}">', en_text="",
    )


async def test_card_metadata_additive_migration_preserves_old_rows(db: Database) -> None:
    old = await _paper(db)
    expected_columns = CARD_META_FIELDS | {"citation_count"}
    async with db.write_tx() as conn:
        for column in sorted(expected_columns):
            await conn.execute(f"ALTER TABLE papers DROP COLUMN {column}")
    await db.init_db()
    await db.init_db()
    migrated = await db.get_paper(old.id)
    assert migrated is not None and migrated.title == old.title
    assert all(getattr(migrated, field) is None for field in expected_columns)
    async with db.write_tx() as conn:
        cursor = await conn.execute("PRAGMA table_info(papers)")
        columns = {row["name"]: (row["type"], row["notnull"]) for row in await cursor.fetchall()}
    numeric = {"ai_rating": "REAL", "user_rating": "REAL", "citation_count": "INTEGER"}
    assert all(columns[name] == (numeric.get(name, "TEXT"), 0) for name in expected_columns)


def test_rating_override_can_be_cleared_and_controls_list_sort(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path, client_token=_TOKEN, start_scheduler=False)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        db = app.state.db

        async def seed() -> list[str]:
            papers = [await _paper(db, key) for key in ("target", "older", "newer", "unrated")]
            for paper, rating in zip(papers, (5.0, 4.0, 4.0, None), strict=True):
                await db.update_paper(paper.id, ai_rating=rating, primary_org="Research Lab")
            async with db.write_tx() as conn:
                await conn.executemany(
                    "UPDATE papers SET created_at = ?, updated_at = ? WHERE id = ?",
                    [("2020-01-01", "2020-01-02", papers[1].id), ("2020-01-02", "2020-01-01", papers[2].id)],
                )
            return [paper.id for paper in papers]

        assert client.portal is not None
        target, older, newer, unrated = client.portal.call(seed)
        endpoint = f"/api/papers/{target}"
        patched = client.patch(endpoint, json={"user_rating": 3.5}, headers=_HEADERS)
        assert patched.status_code == 200
        assert patched.json()["user_rating"] == 3.5 and patched.json()["ai_rating"] == 5.0
        for bad_rating in (0.0, 5.5, 3.6, True):
            assert client.patch(endpoint, json={"user_rating": bad_rating}, headers=_HEADERS).status_code == 422
        assert client.patch(endpoint, json={"starred": True}, headers=_HEADERS).json()["user_rating"] == 3.5
        ordered = client.get("/api/papers?sort=rating").json()
        assert [paper["id"] for paper in ordered] == [newer, older, target, unrated]
        assert all(paper.keys() >= CARD_META_FIELDS for paper in ordered)

        cleared = client.patch(endpoint, json={"user_rating": None}, headers=_HEADERS)
        assert cleared.status_code == 200
        assert cleared.json()["user_rating"] is None and cleared.json()["ai_rating"] == 5.0
        ordered = client.get("/api/papers?sort=rating").json()
        assert [paper["id"] for paper in ordered] == [target, newer, older, unrated]


def test_sort_by_year_orders_before_pagination(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path, client_token=_TOKEN, start_scheduler=False)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        db = app.state.db

        async def seed() -> list[str]:
            rows = [
                (2026, "2026-02-01", "2026-01-01"),
                (2026, "2026-01-01", "2026-02-01"),
                (2024, "2026-03-01", "2026-03-01"),
                (None, "2026-04-01", "2026-04-01"),
            ]
            papers = [await _paper(db, str(i)) for i in range(len(rows))]
            async with db.write_tx() as conn:
                await conn.executemany(
                    "UPDATE papers SET year = ?, created_at = ?, updated_at = ? WHERE id = ?",
                    [(*row, paper.id) for row, paper in zip(rows, papers, strict=True)],
                )
            return [paper.id for paper in papers]

        assert client.portal is not None
        expected = client.portal.call(seed)
        for offset in (0, 2):
            response = client.get("/api/papers", params={"sort": "year", "limit": 2, "offset": offset})
            assert response.status_code == 200
            assert [paper["id"] for paper in response.json()] == expected[offset:offset + 2]


@pytest.mark.parametrize("org_available", [True, False])
async def test_org_icon_takes_priority_over_paper_emblem(
    db: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, org_available: bool
) -> None:
    paper = await _paper(db)
    emblem = _write_emblem(paper.id, tmp_path)
    save_layout_hints(
        paper.id, PaperLayoutHints(paper_id=paper.id, block_roles={"b_logo": "masthead_emblem"}),
        data_dir=tmp_path,
    )
    await db.replace_paper_blocks(paper.id, [_image_block(paper.id, emblem, order_index=18)])
    await db.update_paper(
        paper.id, primary_org="Example Research", org_domain="example.org",
        ai_rating=3.0, ai_rating_reason="适合选读方法章节。",
    )
    org_icon = f"/api/papers/{paper.id}/assets/org_icon.png"
    fetch = AsyncMock(return_value=org_icon if org_available else None)
    monkeypatch.setattr("backend.sources.paper_identity.fetch_org_icon", fetch)

    service = AICompanionService(db, None, data_dir=tmp_path)
    updated = await service.ensure_paper_card_metadata(paper.id)
    fetch.assert_awaited_once()
    if org_available:
        assert (updated.icon_url, updated.icon_kind) == (org_icon, "org")
    else:
        assert (updated.icon_url, updated.icon_kind) == (emblem, "emblem")


@pytest.mark.parametrize("in_figure", [False, True])
async def test_paper_emblem_uses_nested_image_in_document_title(
    db: Database, tmp_path: Path, in_figure: bool,
) -> None:
    paper = await _paper(db)
    emblem = _write_emblem(paper.id, tmp_path)
    image = f'<img alt="[Uncaptioned image]" src="{emblem}">'
    wrapper = f'<figure class="ltx_figure">{image}</figure>' if in_figure else f"<span>{image}</span>"
    title = PaperBlock(
        paper_id=paper.id, block_id="b_title", order_index=7, kind="title", dom_tag="h1",
        dom_attrs={"class": "ltx_title ltx_title_document"},
        en_html=f"{wrapper} Paper Title",
        en_text='<ph id="0"/> Paper Title', en_plain="Paper Title",
    )
    await db.replace_paper_blocks(paper.id, [title])

    updated = await AICompanionService(db, None, data_dir=tmp_path).ensure_paper_card_metadata(paper.id)
    assert (updated.icon_url, updated.icon_kind) == ((None, None) if in_figure else (emblem, "emblem"))


@pytest.mark.parametrize("title_attrs", [' class="ltx_title_document"', ""])
def test_extracted_pre_title_image_is_the_paper_emblem(tmp_path: Path, title_attrs: str) -> None:
    paper_id = "pap_emblem"
    emblem = _write_emblem(paper_id, tmp_path)
    html = f"""
    <article>
      <p>Conference running header.</p>
      <img class="ltx_graphics" id="p1.g1" src="{emblem}" alt="Lab logo">
      <header><h1{title_attrs}>Paper Title</h1></header>
      <p>Body paragraph.</p>
    </article>
    """
    blocks, _, _ = extract_blocks_and_quality(paper_id, html, source_kind="html_direct")
    logo, title, paragraph = blocks

    assert (logo.kind, logo.dom_tag, logo.en_plain) == ("passthrough", "img", "")
    assert logo.dom_attrs == {"id": "p1.g1", "class": "ltx_graphics pf-masthead-emblem"}
    assert (title.kind, title.en_plain, paragraph.kind) == ("title", "Paper Title", "paragraph")
    assert find_paper_emblem(paper_id, blocks, data_dir=tmp_path) == emblem
    assert analyze_pdf_layout_profile(None, blocks).block_roles == {
        logo.block_id: "masthead_emblem", title.block_id: "masthead_title",
    }


def test_layout_prompt_marks_omitted_and_sampled_blocks() -> None:
    paper = PaperDetail(id="paper", canonical_key="fixture", input_kind="html_url", input_raw="", title="A study")
    blocks = [
        PaperBlock(
            paper_id=paper.id, block_id=f"row_{i}", order_index=i, en_html="<p>Source text.</p>",
            en_text="Some technical evidence. " * 8,
        )
        for i in range(75)
    ]
    blocks[2] = blocks[2].model_copy(update={"kind": "footnote"})
    blocks[4] = blocks[4].model_copy(update={"kind": "passthrough", "translatable": False})
    profile = analyze_pdf_layout_profile(None, blocks)
    assert profile.layout_version == 2
    full = _build_layout_llm_prompt(paper, blocks, profile, callout_budget=5)
    assert "[row_2 |" not in full and "[row_4 |" not in full
    assert [line for line in full.splitlines() if line.startswith("---")] == ["--- [BREAK] ---"] * 2

    sampled = _build_layout_llm_prompt(paper, blocks, profile, callout_budget=5, max_chars=4000)
    assert len(sampled) <= 4000
    rows = [line for line in sampled.splitlines() if line.startswith(("[row_", "---"))]
    previous = -1
    broken = False
    seen = []
    for line in rows:
        if line == "--- [BREAK] ---":
            assert not broken
            broken = True
            continue
        index = int(line.split()[0].removeprefix("[row_"))
        assert broken == (index != previous + 1)
        previous = index
        broken = False
        seen.append(index)
    assert seen[0] == 0 and seen[-1] == 74 and len(seen) < len(blocks) - 2


async def test_layout_enrichment_validates_groups_and_margin_notes(tmp_path: Path) -> None:
    paper = PaperDetail(id="paper", canonical_key="fixture", input_kind="html_url", input_raw="", title="A study")
    blocks = [
        PaperBlock(
            paper_id=paper.id, block_id=f"b{i}", order_index=i + int(i >= 30), en_html="<p>Source text.</p>",
            en_text="Source text.", kind={6: "footnote", 12: "theorem", 13: "blockquote", 17: "list_item"}.get(
                i, "paragraph",
            ),
            translatable=i != 14,
            dom_attrs={8: {"callout_id": "box"}, 10: {"text_visual_kind": "table"}}.get(i, {}),
        )
        for i in range(45)
    ]
    profile = analyze_pdf_layout_profile(None, blocks)
    original = [block.model_dump() for block in blocks]

    def group(kind: str, *indices: int) -> dict[str, Any]:
        return {"kind": kind, "block_ids": [f"b{i}" for i in indices], "title": "  A title with more than twenty characters"}

    response = {
        "callouts": [{"block_id": f"b{i}"} for i in (3, 2, 0, 1)],
        "block_roles": {"b4": "runin_heading"},
        "groups": [
            group("steps", 0, 1), group("steps", 4, 5), group("steps", 5, 7),
            group("steps", 8, 9), group("steps", 10, 11), group("steps", 12, 13), group("steps", 14, 15),
            group("key_points", 15, 16, 17, 18, 19), group("steps", 16, 15), group("steps", 15, 15),
            group("steps", 29, 30), group("steps", 34, 999), group("unknown", 34, 35),
            group("steps", *range(34, 41)), group("secondary_detail", *range(34, 43)),
            group("key_points", 15, 16), group("steps", 16, 17), group("comparison", 17, 18),
            group("steps", 19, 20, 21), group("secondary_detail", 22, 23),
            group("key_points", 24, 25), group("comparison", 26, 27), group("steps", 28, 29),
        ],
        "compact_block_ids": ["b22", "b23", "b28", "b28", "b0"],
        "margin_notes": [
            *[{"block_id": f"b{i}", "label": "Invalid"} for i in (0, 3, 6, 8, 10, 14, 15, 18, 999)],
            {"block_id": "b19", "label": "\n  "},
            {"block_id": "b19", "label": "  Main\tresult over the limit "},
            {"block_id": "b19", "label": "Duplicate"},
            *[{"block_id": f"b{i}", "label": "Evidence"} for i in (12, 13, 22, *range(28, 45))],
        ],
    }
    llm = SimpleNamespace(complete=AsyncMock(return_value=(json.dumps(response), "fixture")))
    get_paper_dir(paper.id, tmp_path).mkdir(parents=True)
    hints = await optimize_layout_with_llm(paper, blocks, profile, llm, data_dir=tmp_path)

    assert hints.layout_version == 2 and hints.llm_enriched and hints.block_roles == {"b4": "runin_heading"}
    assert [item.block_id for item in hints.callouts] == ["b0", "b3"]
    assert [(g.kind, g.block_ids) for g in hints.groups] == [
        ("key_points", ["b15", "b16"]), ("comparison", ["b17", "b18"]), ("steps", ["b19", "b20", "b21"]),
        ("secondary_detail", ["b22", "b23"]), ("key_points", ["b24", "b25"]), ("comparison", ["b26", "b27"]),
    ]
    assert all(g.title == "A title with more th" for g in hints.groups)
    assert hints.compact_block_ids == ["b28"]
    assert [note.block_id for note in hints.margin_notes] == ["b19", "b12", "b13", "b22", *[f"b{i}" for i in range(28, 36)]]
    assert hints.margin_notes[0].label == "Main result"
    assert load_layout_hints(paper.id, data_dir=tmp_path) == hints
    assert [block.model_dump() for block in blocks] == original


@pytest.mark.parametrize(("position", "markup", "attrs", "marked"), [
    (2, '<figure class="ltx_figure"><img src="{src}"></figure>', {}, False),
    (2, '<img src="{src}">', {}, True),
    (0, '<figure><img src="{src}"></figure>', {}, False),
    (0, '<div class="ltx_figure"><img src="{src}"></div>', {}, True),
    (0, '<img src="{src}">', {"class": "ltx_table"}, False),
    (0, '<div class="pf-pdf-visual"><img src="{src}"></div>', {}, False),
    (0, '<img src="{src}">', {"visual_label": "Figure 1"}, True),
])
def test_paper_emblem_excludes_teasers_and_visual_blocks(
    tmp_path: Path, position: int, markup: str, attrs: dict[str, str], marked: bool
) -> None:
    paper_id = "pap_emblem"
    src = _write_emblem(paper_id, tmp_path)
    image = _image_block(paper_id, src, order_index=position).model_copy(
        update={"en_html": markup.format(src=src), "dom_attrs": attrs},
    )
    title = PaperBlock(
        paper_id=paper_id, block_id="b_title", order_index=1, kind="title", en_html="<h1>Title</h1>", en_text="Title",
    )
    if marked:
        save_layout_hints(
            paper_id, PaperLayoutHints(paper_id=paper_id, block_roles={image.block_id: "masthead_emblem"}),
            data_dir=tmp_path,
        )
    assert find_paper_emblem(paper_id, sorted([image, title], key=lambda block: block.order_index), data_dir=tmp_path) is None


@pytest.mark.parametrize("scenario", ["cached", "network-error", "private-redirect", "oversized"])
async def test_org_icon_uses_ssrf_guard_magic_bytes_and_fallback(
    db: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    paper = await _paper(db)
    await db.update_paper(
        paper.id, primary_org="Example Research", org_domain="example.org",
        ai_rating=3.0, ai_rating_reason="适合选读方法章节。",
    )
    urls: list[str] = []

    async def transport(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        if scenario == "network-error":
            raise httpx.ConnectError("offline", request=request)
        if scenario == "private-redirect":
            return httpx.Response(302, headers={"Location": "https://127.0.0.1/favicon.ico"})
        if request.url.path == "/":
            return httpx.Response(200, text="<html><head><title>Organization</title></head></html>")
        if scenario == "oversized":
            return httpx.Response(200, content=_PNG + b"x" * (512 * 1024))
        if request.url.path == "/apple-touch-icon.png":
            return httpx.Response(200, headers={"Content-Type": "image/png"}, content=b"<html>not an image</html>")
        return httpx.Response(200, content=_PNG)

    async def public_dns(host: str, port: int) -> list[str]:
        assert host in {"example.org", "www.example.org", "www.google.com", "icons.duckduckgo.com"} and port == 443
        return ["93.184.215.14"]

    real_safe_fetch = security.safe_fetch
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        async def guarded_fetch(url: str, **kwargs: Any) -> security.SafeFetchResult:
            expected_cap = 2 * 1024 * 1024 if url.endswith("example.org/") else 512 * 1024
            assert kwargs["max_bytes"] == expected_cap
            assert kwargs["timeout"] == (2.0 if url in _EXAMPLE_ICON_SERVICE_URLS else 3.0)
            return await real_safe_fetch(url, client=client, resolver=public_dns, **kwargs)

        monkeypatch.setattr(security, "safe_fetch", guarded_fetch)
        service = AICompanionService(db, None, data_dir=tmp_path)
        first = await service.ensure_paper_card_metadata(paper.id)
        second = await service.ensure_paper_card_metadata(paper.id)
        assert second == first
    apex_urls = [f"https://example.org/{path}" for path in ("", "apple-touch-icon.png", "favicon.ico")]
    if scenario == "private-redirect":
        assert urls == apex_urls[:1]
    elif scenario == "cached":
        assert urls == apex_urls
    else:
        assert urls == apex_urls + [
            url.replace("//example.org/", "//www.example.org/") for url in apex_urls
        ] + _EXAMPLE_ICON_SERVICE_URLS
    assets = get_paper_assets_dir(paper.id, data_dir=tmp_path)
    if scenario == "cached":
        sha8 = hashlib.sha256(_PNG).hexdigest()[:8]
        assert first.icon_kind == "org"
        assert first.icon_url == f"/api/papers/{paper.id}/assets/org_icon.png?v={sha8}"
        assert (assets / "org_icon.png").read_bytes() == _PNG
        assert not list(assets.glob("*.tmp"))
    else:
        assert first.icon_url is None and first.icon_kind is None
        assert not list(assets.glob("org_icon.*"))


@pytest.mark.parametrize("apex_dns", ["missing", "empty", "private"])
async def test_org_icon_www_fallback_only_for_missing_dns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, apex_dns: str,
) -> None:
    domain = "example.edu"
    private_ip = "10.0.0.1"
    ico = _image_bytes(Image.new("RGBA", (24, 24), (0, 64, 128, 192)), "ICO", sizes=[(16, 16), (24, 24)])
    with Image.open(io.BytesIO(ico)) as source:
        assert source.info["sizes"] == {(16, 16), (24, 24)}
    assets = get_paper_assets_dir("pap_icon", data_dir=tmp_path)
    assets.mkdir(parents=True)
    lookups: list[str] = []
    requests: list[str] = []

    async def getaddrinfo(host: str, port: int, **kwargs: Any) -> list[tuple]:
        lookups.append(host)
        if host == domain:
            if apex_dns == "missing":
                raise socket.gaierror(socket.EAI_NONAME, "No DNS record")
            if apex_dns == "empty":
                return []
            ip = private_ip
        else:
            assert host == f"www.{domain}"
            ip = "93.184.215.14"
        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip, port))]

    def transport(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        if request.url.path == "/favicon.ico":
            return httpx.Response(200, content=ico)
        return httpx.Response(404)

    caplog.set_level("DEBUG", logger=paper_identity.__name__)
    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", getaddrinfo)
    safe_fetch = security.safe_fetch
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        async def guarded_fetch(url: str, **kwargs: Any) -> security.SafeFetchResult:
            return await safe_fetch(url, client=client, **kwargs)

        monkeypatch.setattr(security, "safe_fetch", guarded_fetch)
        icon_url = await fetch_org_icon("pap_icon", domain, data_dir=tmp_path)

    if apex_dns == "private":
        assert lookups == [domain] and requests == []
        assert icon_url is None and not list(assets.iterdir())
        assert private_ip not in caplog.text
    else:
        assert lookups == [domain] * 3 + [f"www.{domain}"] * 3
        assert requests == [f"https://www.{domain}/{path}" for path in ("", "apple-touch-icon.png", "favicon.ico")]
        assert icon_url and "/org_icon.png?v=" in icon_url
        with Image.open(assets / "org_icon.png") as result:
            assert result.format == "PNG" and result.size == (24, 24)
            assert result.getpixel((12, 12)) == (0, 64, 128, 192)


async def test_org_icon_falls_back_when_apple_icon_stalls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    attempted: list[str] = []

    async def guarded_fetch(url: str, **kwargs: Any) -> security.SafeFetchResult:
        attempted.append(url)
        if url.endswith("example.org/"):
            return security.SafeFetchResult(url, url, 404, {}, "", b"")
        if url.endswith("/apple-touch-icon.png"):
            await asyncio.Event().wait()
        return security.SafeFetchResult(url, url, 200, {}, "", _PNG)

    monkeypatch.setattr(paper_identity, "_ICON_ATTEMPT_TIMEOUT", 0.01)
    monkeypatch.setattr(security, "safe_fetch", guarded_fetch)
    assets = get_paper_assets_dir("pap_icon", data_dir=tmp_path)
    assets.mkdir(parents=True)
    old_icon = assets / "org_icon.ico"
    old_icon.write_bytes(b"old icon")
    icon_url = await asyncio.wait_for(fetch_org_icon("pap_icon", "example.org", data_dir=tmp_path), timeout=1)
    assert attempted == ["https://example.org/", "https://example.org/apple-touch-icon.png", "https://example.org/favicon.ico"]
    assert icon_url and icon_url.startswith("/api/papers/pap_icon/assets/org_icon.png?v=")
    assert not old_icon.exists()
    assert (assets / "org_icon.png").read_bytes() == _PNG


@pytest.mark.parametrize("website", ["waf", "oversized", "valid-icon"])
async def test_card_icon_prefers_website_then_verified_hf_publisher(
    db: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, website: str,
) -> None:
    paper = await _paper(db)
    await db.update_paper(
        paper.id, primary_org="Signal Lab", org_domain="example.org", ai_rating=4.0,
        ai_rating_reason="实验证据充分。",
        front_matter=PaperFrontMatter(links=[
            FrontMatterLink(label="Paper", url="https://huggingface.co/papers/2603.00001"),
            FrontMatterLink(label="Docs", url="https://huggingface.co/docs/hub/index"),
            FrontMatterLink(label="Publisher", url="https://huggingface.co/Signal-Lab"),
            FrontMatterLink(label="Data", url="https://huggingface.co/datasets/signal-lab/Data"),
            FrontMatterLink(label="Code", url="https://github.com/signal-lab/Model"),
        ]),
    )
    api = "https://huggingface.co/api/organizations/Signal-Lab/avatar"
    avatar = "https://cdn-avatars.huggingface.co/signal-lab.png"

    async def fetch(url: str, **kwargs: Any) -> security.SafeFetchResult:
        if url == api:
            assert kwargs["max_bytes"] == 16 * 1024 and kwargs["max_redirects"] == 0
            content = json.dumps({"avatarUrl": avatar}).encode()
        elif url == avatar or (website == "valid-icon" and url == "https://example.org/favicon.ico"):
            assert kwargs["max_bytes"] == 512 * 1024
            content = _PNG + b"padding"
        else:
            assert url.startswith(("https://example.org/", "https://www.example.org/"))
            if website != "oversized":
                return security.SafeFetchResult(url, url, 403, {}, "", b"")
            if url.endswith("/"):
                assert kwargs["max_bytes"] == 2 * 1024 * 1024
                raise security.FetchSizeLimitError("homepage exceeds cap")
            content = b"<html>Not an icon</html>"
        return security.SafeFetchResult(url, url, 200, {}, "", content)

    network = AsyncMock(side_effect=fetch)
    monkeypatch.setattr(security, "safe_fetch", network)
    updated = await AICompanionService(db, None, data_dir=tmp_path).ensure_paper_card_metadata(paper.id)

    sha8 = hashlib.sha256(_PNG).hexdigest()[:8]
    assert (updated.icon_kind, updated.icon_url) == ("org", f"/api/papers/{paper.id}/assets/org_icon.png?v={sha8}")
    assets = get_paper_assets_dir(paper.id, data_dir=tmp_path)
    assert list(assets.iterdir()) == [assets / "org_icon.png"]
    assert (assets / "org_icon.png").read_bytes() == _PNG
    calls = [call.args[0] for call in network.await_args_list]
    site_calls = [f"https://example.org/{path}" for path in ("", "apple-touch-icon.png", "favicon.ico")]
    assert calls == (site_calls if website == "valid-icon" else (
        site_calls + [url.replace("://", "://www.", 1) for url in site_calls] + [api, avatar]
    ))


@pytest.mark.parametrize(("links", "account", "requests"), [
    (["huggingface.co/owner/model", "huggingface.co/other/model"], None, []),
    (["huggingface.co/owner/model", "github.com/other/model"], None, []),
    (["huggingface.co/owner/model", "huggingface.co/datasets/other/data"], None, []),
    (["huggingface.co/owner", "github.com/other/eval"], None, []),
    (["huggingface.co/collections/owner/models", "github.com/other/eval"], None, []),
    (["github.com/owner", "github.com/other/eval"], None, []),
    (["github.com/orgs/owner/repositories", "github.com/other/eval"], None, []),
    (["huggingface.co/papers/2603.00001", "huggingface.co/docs/hub", "huggingface.co/datasets"], None, []),
    (["huggingface.co.example.org/owner/model", "other.org@huggingface.co/owner/model"], None, []),
    (["huggingface.co/owner/%2e%2e/papers/2603.00001"], None, []),
    (["huggingface.co/owner/model"], None, ["huggingface"]),
    (["huggingface.co/collections/owner/models"], None, ["huggingface"]),
    (["github.com/owner/model"], "User", ["github"]),
    (["github.com/orgs/owner/repositories"], "Organization", ["github", "avatar"]),
    ([
        "github.com/owner", "github.com/login", "huggingface.co/pricing", "huggingface.co/blog",
        "github.com/about", "github.com/explore", "github.com/settings", "github.com/enterprise",
        "huggingface.co/organizations", "huggingface.co/models", "huggingface.co/datasets",
        "huggingface.co/spaces", "huggingface.co/papers", "huggingface.co/docs", "github.com/features",
        "github.com/marketplace", "github.com/sponsors", "github.com/topics", "github.com/orgs",
        "huggingface.co/collections",
    ], "Organization", ["github", "avatar"]),
    (["huggingface.co/owner/model", "github.com/owner/model"], "Organization", ["huggingface", "github", "avatar"]),
])
async def test_org_icon_accepts_only_an_unambiguous_verified_publisher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, links: list[str], account: str | None, requests: list[str],
) -> None:
    assets = get_paper_assets_dir("pap_icon", data_dir=tmp_path)
    assets.mkdir(parents=True)
    urls = {
        "huggingface": "https://huggingface.co/api/organizations/owner/avatar",
        "github": "https://api.github.com/users/owner",
        "avatar": "https://avatars.githubusercontent.com/u/234",
    }

    async def fetch(url: str, **kwargs: Any) -> security.SafeFetchResult:
        if url.startswith(("https://example.org/", "https://www.example.org/")):
            return security.SafeFetchResult(url, url, 403, {}, "", b"")
        if url == urls["huggingface"] or url in _EXAMPLE_ICON_SERVICE_URLS:
            return security.SafeFetchResult(url, url, 404, {}, "", b"")
        if url == urls["github"] and account:
            payload = json.dumps({"type": account, "avatar_url": urls["avatar"]}).encode()
        elif url == urls["avatar"] and account == "Organization":
            payload = _PNG
        else:
            raise AssertionError(f"Unexpected fallback request: {url}")
        return security.SafeFetchResult(url, url, 200, {}, "", payload)

    network = AsyncMock(side_effect=fetch)
    monkeypatch.setattr(security, "safe_fetch", network)
    result = await fetch_org_icon(
        "pap_icon", "example.org", data_dir=tmp_path, links=[f"https://{link}" for link in links],
    )
    accepted = "avatar" in requests
    assert bool(result) == accepted
    assert list(assets.iterdir()) == ([assets / "org_icon.png"] if accepted else [])
    assert [call.args[0] for call in network.await_args_list[6:]] == (
        [urls[request] for request in requests] + ([] if accepted else _EXAMPLE_ICON_SERVICE_URLS)
    )


@pytest.mark.parametrize("has_website_icon", [False, True])
async def test_org_icon_skips_blocked_homepage_icon_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, has_website_icon: bool,
) -> None:
    assets = get_paper_assets_dir("pap_icon", data_dir=tmp_path)
    assets.mkdir(parents=True)
    homepage = "https://example.org/"
    blocked = "https://localhost/icon.svg"
    other_icon = homepage + "icon.png"
    api = "https://huggingface.co/api/organizations/owner/avatar"
    avatar = "https://cdn-avatars.huggingface.co/owner.png"

    async def fetch(url: str, **_: Any) -> security.SafeFetchResult:
        if url == homepage:
            content = f'<link rel="icon" href="{blocked}"><link rel="icon" href="{other_icon}">'.encode()
        elif url == blocked:
            raise security.SSRFBlockedError("blocked local hostname")
        elif url == api:
            content = json.dumps({"avatarUrl": avatar}).encode()
        elif url == avatar or (url == other_icon and has_website_icon):
            content = _PNG
        else:
            return security.SafeFetchResult(url, url, 404, {}, "", b"")
        return security.SafeFetchResult(url, url, 200, {}, "", content)

    network = AsyncMock(side_effect=fetch)
    monkeypatch.setattr(security, "safe_fetch", network)
    assert await fetch_org_icon(
        "pap_icon", "example.org", data_dir=tmp_path, links=["https://huggingface.co/owner"],
    )
    calls = [call.args[0] for call in network.await_args_list]
    assert calls[:3] == [homepage, blocked, other_icon]
    assert (assets / "org_icon.png").read_bytes() == _PNG
    if has_website_icon:
        assert len(calls) == 3
    else:
        assert calls[-2:] == [api, avatar]


@pytest.mark.parametrize("payload", [
    b"<html>Blocked</html>", _PNG + b"x" * (512 * 1024), security.SSRFBlockedError("avatar redirect blocked"),
], ids=["html", "oversized", "unsafe-redirect"])
async def test_org_icon_rejects_invalid_avatar_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: bytes | security.SSRFBlockedError,
) -> None:
    assets = get_paper_assets_dir("pap_icon", data_dir=tmp_path)
    assets.mkdir(parents=True)
    avatar = "https://cdn-avatars.huggingface.co/owner.png"

    async def fetch(url: str, **kwargs: Any) -> security.SafeFetchResult:
        if url == avatar:
            if isinstance(payload, security.SSRFBlockedError):
                raise payload
            return security.SafeFetchResult(url, url, 200, {}, "image/png", payload)
        if url == "https://huggingface.co/api/organizations/owner/avatar":
            return security.SafeFetchResult(url, url, 200, {}, "", json.dumps({"avatarUrl": avatar}).encode())
        return security.SafeFetchResult(url, url, 403, {}, "", b"")

    network = AsyncMock(side_effect=fetch)
    monkeypatch.setattr(security, "safe_fetch", network)
    assert await fetch_org_icon(
        "pap_icon", "example.org", data_dir=tmp_path, links=["https://huggingface.co/owner/model"],
    ) is None
    assert [call.args[0] for call in network.await_args_list[-5:]] == [avatar, *_EXAMPLE_ICON_SERVICE_URLS]
    assert not list(assets.iterdir())


@pytest.mark.parametrize("avatar_stalls", [False, True])
async def test_org_icon_shares_total_deadline_with_avatar_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, avatar_stalls: bool,
) -> None:
    assets = get_paper_assets_dir("pap_icon", data_dir=tmp_path)
    assets.mkdir(parents=True)
    avatar = "https://cdn-avatars.huggingface.co/owner.png"
    api = "https://huggingface.co/api/organizations/owner/avatar"
    calls: list[str] = []

    async def fetch(url: str, **kwargs: Any) -> security.SafeFetchResult:
        calls.append(url)
        if url == "https://example.org/" or (url == avatar and avatar_stalls):
            await asyncio.Event().wait()
        if url in _EXAMPLE_ICON_SERVICE_URLS:
            return security.SafeFetchResult(url, url, 404, {}, "", b"")
        payload = json.dumps({"avatarUrl": avatar}).encode() if url == api else _PNG
        return security.SafeFetchResult(url, url, 200, {}, "", payload)

    monkeypatch.setattr(paper_identity, "_ICON_TOTAL_TIMEOUT", 0.3)
    monkeypatch.setattr(security, "safe_fetch", fetch)
    result = await asyncio.wait_for(fetch_org_icon(
        "pap_icon", "example.org", data_dir=tmp_path, links=["https://huggingface.co/owner/model"],
    ), timeout=1)
    assert calls == ["https://example.org/", api, avatar] + (_EXAMPLE_ICON_SERVICE_URLS if avatar_stalls else [])
    assert bool(result) == (not avatar_stalls)
    assert list(assets.iterdir()) == ([] if avatar_stalls else [assets / "org_icon.png"])


@pytest.mark.parametrize("with_db", [False, True])
async def test_late_org_icon_does_not_recreate_deleted_paper_dir(
    db: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_db: bool,
) -> None:
    paper = await _paper(db)
    paper_dir = get_paper_assets_dir(paper.id, data_dir=tmp_path).parent
    paper_dir.mkdir(parents=True)

    async def guarded_fetch(url: str, **kwargs: Any) -> security.SafeFetchResult:
        if url.endswith("example.org/"):
            return security.SafeFetchResult(url, url, 404, {}, "", b"")
        assert await db.delete_paper(paper.id)
        paper_dir.rmdir()
        return security.SafeFetchResult(url, url, 200, {}, "", _PNG)

    monkeypatch.setattr(security, "safe_fetch", guarded_fetch)
    icon_url = await fetch_org_icon(paper.id, "example.org", data_dir=tmp_path, db=db if with_db else None)
    assert icon_url is None
    assert not paper_dir.exists()


@pytest.mark.parametrize(("svg_content", "svg_valid"), [
    (_PNG[:8], False), (_CLASS_ONLY_SVG, False),
    (b'<svg xmlns="http://www.w3.org/2000/svg"><rect width="16" height="16"/></svg>', True),
], ids=["invalid-image", "class-only-svg", "standalone-svg"])
async def test_homepage_icon_uses_redirect_base_and_prefers_vector_then_largest_png(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, svg_content: bytes, svg_valid: bool,
) -> None:
    assets = get_paper_assets_dir("pap_icon", data_dir=tmp_path)
    assets.mkdir(parents=True)
    redirected = "https://www.example.org/department/home"
    home = b"<html><head><!--" + b"x" * (600 * 1024) + b"""-->
      <link rel="icon" type="image/svg+xml" href="/department/home">
      <link rel="shortcut icon" href="/favicon.ico">
      <link rel="icon" sizes="32x32" href="small.png">
      <link rel="apple-touch-icon-precomposed" sizes="180x180 512x512" href="//media.example.org/large">
      <link rel="icon" type="image/svg+xml" href="../branding/mark">
      <link rel="stylesheet" href="not-an-icon.css">
    </head></html>
    """
    calls: list[str] = []

    async def fetch(url: str, **kwargs: Any) -> security.SafeFetchResult:
        calls.append(url)
        content = {
            "https://example.org/": home,
            "https://www.example.org/branding/mark": svg_content,
            "https://media.example.org/large": _PNG + b"\0padding",
        }[url]
        assert len(content) <= kwargs["max_bytes"]
        return security.SafeFetchResult(
            redirected if content is home else url, url, 200, {}, "", content,
        )

    monkeypatch.setattr(security, "safe_fetch", fetch)
    result = await fetch_org_icon("pap_icon", "example.org", data_dir=tmp_path)
    expected = "svg" if svg_valid else "png"
    assert result and f"/org_icon.{expected}?v=" in result
    assert calls == ["https://example.org/", "https://www.example.org/branding/mark"] + (
        [] if svg_valid else ["https://media.example.org/large"]
    )
    assert (assets / f"org_icon.{expected}").is_file()
    if not svg_valid:
        assert (assets / "org_icon.png").read_bytes() == _PNG


async def test_org_icon_checks_redirected_and_candidate_root_paths_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assets = get_paper_assets_dir("pap_icon", data_dir=tmp_path)
    assets.mkdir(parents=True)
    home = "https://example.org/"
    redirected = "https://www.example.org/department/home"
    calls: list[str] = []

    async def fetch(url: str, **kwargs: Any) -> security.SafeFetchResult:
        calls.append(url)
        if url == home:
            html = b'<link rel="apple-touch-icon" href="/apple-touch-icon.png">'
            return security.SafeFetchResult(redirected, url, 200, {}, "text/html", html)
        if url == home + "favicon.ico":
            return security.SafeFetchResult(url, url, 200, {}, "image/png", _PNG)
        return security.SafeFetchResult(url, url, 404, {}, "", b"")

    monkeypatch.setattr(security, "safe_fetch", fetch)
    result = await fetch_org_icon("pap_icon", "example.org", data_dir=tmp_path)
    assert result and "/org_icon.png?v=" in result
    assert calls == [
        home, "https://www.example.org/apple-touch-icon.png", "https://www.example.org/favicon.ico",
        home + "apple-touch-icon.png", home + "favicon.ico",
    ]


async def test_org_icon_checks_www_homepage_before_guessing_paths_on_a_stalled_apex(tmp_path, monkeypatch):
    assets = get_paper_assets_dir("pap_icon", data_dir=tmp_path)
    assets.mkdir(parents=True)
    home = "https://www.example.org/"
    icon = home + "brand/apple.png"
    calls = []

    async def fetch(url, **kwargs):
        calls.append(url)
        if url == "https://example.org/":
            raise httpx.ConnectTimeout("homepage stalled")
        if url == home:
            return security.SafeFetchResult(url, url, 200, {}, "text/html", b'<link rel="apple-touch-icon" href="/brand/apple.png">')
        assert url == icon
        return security.SafeFetchResult(url, url, 200, {}, "image/png", _PNG)

    monkeypatch.setattr(security, "safe_fetch", fetch)
    assert await fetch_org_icon("pap_icon", "example.org", data_dir=tmp_path)
    assert calls == ["https://example.org/", home, icon]
    assert (assets / "org_icon.png").read_bytes() == _PNG


@pytest.mark.parametrize("larger_source", ["same-page", "www", "publisher", "service", "blocked-www", "none"])
async def test_small_official_favicon_is_a_fallback(tmp_path, monkeypatch, larger_source):
    assets = get_paper_assets_dir("pap_icon", data_dir=tmp_path)
    assets.mkdir(parents=True)
    home = "https://example.org/"
    www = "https://www.example.org/"
    icon = _image_bytes(Image.new("RGB", (16, 16), "red"), "ICO")
    small_service = _image_bytes(Image.new("RGB", (24, 24), "blue"))
    avatar = "https://avatars.githubusercontent.com/u/42?v=4"
    payloads = {
        home: b'<link rel="apple-touch-icon" href="/small.ico" sizes="180x180">',
        home + "small.ico": icon,
    }
    if larger_source == "same-page":
        payloads[home] += b'<link rel="icon" href="/large.png" sizes="48x48">'
        payloads[home + "large.png"] = _PNG
    elif larger_source == "www":
        payloads[www] = b'<link rel="icon" href="/large.png" sizes="48x48">'
        payloads[www + "large.png"] = _PNG
    elif larger_source == "publisher":
        payloads["https://api.github.com/users/signal-lab"] = json.dumps(
            {"avatar_url": avatar, "type": "Organization"}
        ).encode()
        payloads[avatar] = _PNG
    payloads[_EXAMPLE_ICON_SERVICE_URLS[0]] = _PNG if larger_source == "service" else small_service

    async def fetch(url, **kwargs):
        if larger_source == "blocked-www" and url == www:
            raise security.SSRFBlockedError("Private address")
        payload = payloads.get(url)
        return security.SafeFetchResult(url, url, 200 if payload is not None else 404, {}, "", payload or b"")

    monkeypatch.setattr(security, "safe_fetch", fetch)
    result = await fetch_org_icon(
        "pap_icon", "example.org", data_dir=tmp_path, links=["https://github.com/signal-lab/research"],
    )
    assert result and "/org_icon.png?v=" in result
    with Image.open(assets / "org_icon.png") as stored:
        if larger_source in {"blocked-www", "none"}:
            assert stored.size == (16, 16)
            assert stored.getpixel((8, 8)) == (255, 0, 0, 255)
        else:
            assert (assets / "org_icon.png").read_bytes() == _PNG


@pytest.mark.parametrize("pixels", [1, 12])
async def test_tiny_site_raster_cannot_shadow_a_usable_favicon(tmp_path, monkeypatch, pixels):
    assets = get_paper_assets_dir("pap_icon", data_dir=tmp_path)
    assets.mkdir(parents=True)
    favicon = _image_bytes(Image.new("RGB", (16, 16), "navy"))
    responses = {
        "https://example.org/apple-touch-icon.png": _image_bytes(Image.new("RGB", (pixels, pixels), "red")),
        "https://example.org/favicon.ico": favicon,
    }

    async def fetch(url, **kwargs):
        body = responses.get(url)
        return security.SafeFetchResult(url, url, 200 if body else 404, {}, "", body or b"")

    monkeypatch.setattr(security, "safe_fetch", fetch)
    assert await fetch_org_icon("pap_icon", "example.org", data_dir=tmp_path)
    assert (assets / "org_icon.png").read_bytes() == favicon


@pytest.mark.parametrize("scenario", [
    "raster", "path", "query", "redirect", "real-avatar", "asymmetric-avatar", "official-raster",
])
async def test_org_icon_filters_github_and_gravatar_identicons(tmp_path, monkeypatch, scenario):
    assets = get_paper_assets_dir("pap_icon", data_dir=tmp_path)
    assets.mkdir(parents=True)
    default = "https://avatars.githubusercontent.com/identicons/signal-lab.png"
    avatar = {
        "path": default,
        "query": "https://secure.gravatar.com/avatar/abc?d=identicon",
    }.get(scenario, "https://avatars.githubusercontent.com/u/42?v=4")
    image = Image.new("RGB", (420, 420), "#f0f0f0" if scenario != "real-avatar" else "white")
    draw = ImageDraw.Draw(image)
    cells = [(0, 0), (4, 0), (1, 2), (3, 2), (2, 4)]
    if scenario == "asymmetric-avatar":
        cells.remove((4, 0))
    for x, y in cells:
        draw.rectangle((35 + 70 * x, 35 + 70 * y, 104 + 70 * x, 104 + 70 * y), fill="green")
    raster = _image_bytes(image)
    network_calls = []

    async def fetch(url, **kwargs):
        network_calls.append(url)
        if url == "https://api.github.com/users/signal-lab":
            profile = json.dumps({"avatar_url": avatar, "type": "Organization"}).encode()
            return security.SafeFetchResult(url, url, 200, {}, "", profile)
        if url == avatar or (scenario == "official-raster" and url == "https://example.org/favicon.ico"):
            final_url = default if scenario == "redirect" else url
            return security.SafeFetchResult(final_url, url, 200, {}, "image/png", raster)
        if url == _EXAMPLE_ICON_SERVICE_URLS[0]:
            return security.SafeFetchResult(url, url, 200, {}, "image/png", _PNG)
        return security.SafeFetchResult(url, url, 404, {}, "", b"")

    monkeypatch.setattr(security, "safe_fetch", fetch)
    assert await fetch_org_icon(
        "pap_icon", "example.org", data_dir=tmp_path, links=["https://github.com/signal-lab/research"],
    )
    if scenario in {"path", "query", "official-raster"}:
        assert avatar not in network_calls
    expected = raster if scenario in {"real-avatar", "asymmetric-avatar", "official-raster"} else _PNG
    assert (assets / "org_icon.png").read_bytes() == expected


def test_large_github_avatar_skips_pixel_decoding(monkeypatch):
    avatar = _image_bytes(Image.new("RGB", (1025, 1025), "#f0f0f0"))
    open_image = Mock(side_effect=AssertionError("oversized avatar reached the pixel decoder"))
    monkeypatch.setattr(Image, "open", open_image)

    assert paper_identity._github_avatar_image(avatar) == ("png", avatar)
    open_image.assert_not_called()


@pytest.mark.parametrize("damage", ["frame", "dimensions", "offset"])
def test_ico_uses_next_largest_frame_when_the_largest_is_invalid(damage):
    ico = bytearray(_image_bytes(Image.new("RGB", (48, 48), "navy"), "ICO", sizes=[(16, 16), (24, 24), (48, 48)]))
    frame_count = int.from_bytes(ico[4:6], "little")
    largest = next(entry for entry in range(6, 6 + frame_count * 16, 16) if ico[entry:entry + 2] == bytes((48, 48)))
    offset = int.from_bytes(ico[largest + 12:largest + 16], "little")
    if damage == "frame":
        ico[offset:offset + 8] = b"\0" * 8
    elif damage == "dimensions":
        ico[largest:largest + 2] = bytes((64, 64))
    else:
        ico[largest + 12:largest + 16] = len(ico).to_bytes(4, "little")

    normalized = _icon_image(bytes(ico))
    assert normalized is not None
    ext, png = normalized
    with Image.open(io.BytesIO(png)) as result:
        assert ext == "png" and result.format == "PNG" and result.size == (24, 24)
        assert result.getpixel((12, 12)) == (0, 0, 128, 255)


def test_icon_image_inlines_css_vars_and_rejects_unresolved_var_paints():
    adaptive_svg = b"""<svg xmlns="http://www.w3.org/2000/svg" width="180" height="180" fill="none">
      <style>
        :root { --primary-fill: #fff; --secondary-fill: #000; }
        @media (prefers-color-scheme: dark) {
          :root { --primary-fill: #000; --secondary-fill: #fff; }
        }
      </style>
      <rect width="180" height="180" fill="var(--primary-fill)" rx="90"/>
      <path fill="var(--secondary-fill)" d="M10 10h20v20H10z"/>
    </svg>"""
    accepted = _icon_image(adaptive_svg)
    assert accepted is not None and accepted[0] == "svg"
    svg_text = accepted[1].decode("utf-8")
    assert 'fill="#fff"' in svg_text and 'fill="#000"' in svg_text
    assert "<style" not in svg_text.lower() and "var(" not in svg_text

    unresolved_svg = b"""<svg xmlns="http://www.w3.org/2000/svg" width="180" height="180" fill="none">
      <rect width="180" height="180" fill="var(--undefined-primary)"/>
      <path fill="var(--undefined-secondary)" d="M10 10h20v20H10z"/>
    </svg>"""
    assert _icon_image(unresolved_svg) is None


async def test_org_icon_tries_parent_after_exact_origins_and_accepts_a_small_direct_ico(tmp_path, monkeypatch):
    assets = get_paper_assets_dir("pap_icon", data_dir=tmp_path)
    assets.mkdir(parents=True)
    ico = _image_bytes(Image.new("RGB", (24, 24), "navy"), "ICO", sizes=[(24, 24)])
    parent_home = "https://example.edu.cn/"
    icon = parent_home + "favicon.ico"
    calls = []

    async def fetch(url, **kwargs):
        calls.append(url)
        if url == icon:
            return security.SafeFetchResult(url, url, 200, {}, "image/x-icon", ico)
        if url == parent_home:
            homepage = b'<link rel="icon" href="/favicon.ico" sizes="24x24">'
            return security.SafeFetchResult(url, url, 200, {}, "text/html", homepage)
        return security.SafeFetchResult(url, url, 403, {}, "", b"")

    monkeypatch.setattr(security, "safe_fetch", fetch)
    result = await fetch_org_icon("pap_icon", "dept.example.edu.cn", data_dir=tmp_path)
    assert result and "/org_icon.png?v=" in result
    assert calls == [
        f"https://{host}/{path}"
        for host in ("dept.example.edu.cn", "www.dept.example.edu.cn")
        for path in ("", "apple-touch-icon.png", "favicon.ico")
    ] + [parent_home, icon]
    with Image.open(assets / "org_icon.png") as stored:
        assert stored.format == "PNG" and stored.size == (24, 24)


@pytest.mark.parametrize("suffix", [
    "github.io", "pages.dev", "netlify.app", "vercel.app", "hf.space", "readthedocs.io",
    "notion.site", "streamlit.app", "workers.dev", "firebaseapp.com",
    "edu.cn", "ac.cn", "org.cn", "com.cn", "gov.cn",
    "ac.uk", "co.uk", "ac.ae", "co.jp", "ne.jp", "or.jp", "edu.au", "edu.hk", "edu.sg",
])
def test_icon_parent_skips_hosting_and_public_suffixes(suffix):
    assert paper_identity._parent_icon_domain(f"lab.{suffix}") is None
    assert paper_identity._parent_icon_domain(f"www.lab.{suffix}") is None
    assert paper_identity._parent_icon_domain("www.lab.anl.gov") == "anl.gov"


async def test_org_icon_does_not_prepend_duplicate_www_on_parent_host(tmp_path, monkeypatch):
    assets = get_paper_assets_dir("pap_icon", data_dir=tmp_path)
    assets.mkdir(parents=True)
    calls: list[str] = []

    async def fetch(url: str, **kwargs: Any) -> security.SafeFetchResult:
        calls.append(url)
        return security.SafeFetchResult(url, url, 404, {}, "", b"")

    monkeypatch.setattr(security, "safe_fetch", fetch)
    assert await fetch_org_icon("pap_icon", "sub.www.example.org", data_dir=tmp_path) is None
    assert not any("www.www." in url for url in calls)
    assert any("https://www.example.org/" in url for url in calls)


@pytest.mark.parametrize("source", ["google", "duckduckgo", "small", "too-small", "miss"])
async def test_favicon_service_prefers_large_icons_and_requires_a_successful_response(tmp_path, monkeypatch, source):
    assets = get_paper_assets_dir("pap_icon", data_dir=tmp_path)
    assets.mkdir(parents=True)
    small_icon = _image_bytes(Image.new("RGB", (16, 16), "red"))
    too_small = _image_bytes(Image.new("RGB", (15, 15), "red"))
    ico = _image_bytes(Image.new("RGB", (48, 48), "navy"), "ICO", sizes=[(16, 16), (48, 48)])
    hosts = ["aps.anl.gov", "www.aps.anl.gov", "anl.gov", "www.anl.gov"]
    google_urls = [f"https://www.google.com/s2/favicons?domain={host}&sz=128" for host in hosts]
    duckduckgo_urls = [f"https://icons.duckduckgo.com/ip3/{host}.ico" for host in hosts]
    calls = []

    async def fetch(url, **kwargs):
        calls.append(url)
        status = 404 if source == "miss" else 200
        fallback = too_small if source == "too-small" else small_icon
        if url in google_urls:
            data = _PNG if source == "google" and url == google_urls[-1] else fallback
            return security.SafeFetchResult(url, url, status, {}, "image/png", data)
        if url in duckduckgo_urls:
            data = ico if source == "duckduckgo" and url == duckduckgo_urls[-1] else fallback
            return security.SafeFetchResult(url, url, status, {}, "", data)
        return security.SafeFetchResult(url, url, 403, {}, "", b"")

    monkeypatch.setattr(security, "safe_fetch", fetch)
    result = await fetch_org_icon("pap_icon", "aps.anl.gov", data_dir=tmp_path)
    assert calls == [
        f"https://{host}/{path}" for host in hosts for path in ("", "apple-touch-icon.png", "favicon.ico")
    ] + google_urls + ([] if source == "google" else duckduckgo_urls)
    if source in {"miss", "too-small"}:
        assert result is None and not list(assets.iterdir())
    else:
        assert result and "/org_icon.png?v=" in result
        with Image.open(assets / "org_icon.png") as stored:
            assert stored.format == "PNG" and stored.size == ((16, 16) if source == "small" else (48, 48))
            assert stored.convert("RGB").getpixel((0, 0)) == ((255, 0, 0) if source == "small" else (0, 0, 128))


def test_padded_icon_images_require_a_complete_png_and_jpeg_header() -> None:
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, (0, 0, 2, 2), False)
    pixmap.clear_with(128)
    jpeg = pixmap.tobytes("jpeg")
    assert _icon_image(jpeg + b"\0trailing metadata") == ("jpg", jpeg)
    assert _icon_image(jpeg[:-2] + b"no end marker") is None
    assert _icon_image(b"\xff\xd8\xff\xd9" + b"missing frame header") is None
    assert _icon_image(_PNG[:33] + _PNG[-12:] + b"missing pixel chunk") is None


def test_webp_icon_requires_valid_header_dimensions():
    webp = _image_bytes(Image.new("RGB", (16, 16), "navy"), "WEBP")
    large_canvas = b"RIFF\x16\0\0\0WEBPVP8X\x0a\0\0\0\0\0\0\0\0\x20\0\x0f\0\0"
    assert _icon_image(webp) == ("webp", webp)
    assert _icon_image(_UNPEEKABLE_WEBP) is None
    assert _icon_image(large_canvas) is None


async def test_concurrent_atomic_asset_writes_use_distinct_staging_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    barrier = Barrier(2)
    real_os = paper_fetcher.os
    destination = tmp_path / "icon.png"
    staged: list[Path] = []

    def replace(source: Path, target: Path) -> None:
        staged.append(source)
        barrier.wait(timeout=3)
        real_os.replace(source, target)

    monkeypatch.setattr(paper_fetcher, "os", SimpleNamespace(replace=replace, getpid=real_os.getpid))
    await asyncio.gather(
        asyncio.to_thread(paper_fetcher._atomic_write_bytes, destination, b"first"),
        asyncio.to_thread(paper_fetcher._atomic_write_bytes, destination, b"second"),
    )
    assert len(set(staged)) == 2
    assert destination.read_bytes() in {b"first", b"second"}
    assert list(tmp_path.iterdir()) == [destination]


def test_org_domain_requires_at_least_two_character_tld() -> None:
    assert normalize_org_domain("example.x") is None
    assert normalize_org_domain("example.uk") == "example.uk"


@pytest.mark.parametrize("primary_org", [None, "Example Research"])
async def test_assessed_paper_with_unknown_affiliation_gets_one_prescan_per_cooldown(
    db: Database, tmp_path: Path, primary_org: str | None,
) -> None:
    paper = await _paper(db)
    emblem = _write_emblem(paper.id, tmp_path)
    await db.replace_paper_blocks(paper.id, [_image_block(paper.id, emblem, order_index=0)])
    await db.update_paper(
        paper.id, primary_org=primary_org, org_domain=None, ai_rating=3.0,
        ai_rating_reason="适合选读方法章节。", abstract_en="Evidence for the card assessment.",
    )
    complete = AsyncMock(return_value=('{"ai_rating": 5, "ai_rating_reason": "New rating reason"}', "mock"))
    service = AICompanionService(db, SimpleNamespace(complete=complete), data_dir=tmp_path)
    updated = await service.ensure_paper_card_metadata(paper.id)
    assert updated.primary_org == primary_org and updated.org_domain is None
    assert (updated.icon_url, updated.icon_kind) == (emblem, "emblem")
    assert (updated.ai_rating, updated.ai_rating_reason) == (3.0, "适合选读方法章节。")
    assert await service.ensure_paper_card_metadata(paper.id) == updated
    complete.assert_awaited_once()


async def test_metadata_reuses_normalized_org_from_library_without_prescan(
    db: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    known, current, invalid = [await _paper(db, key) for key in ("known", "current", "invalid")]
    await db.update_paper(known.id, primary_org="Sample   RESEARCH", org_domain="research.example.org")
    await db.update_paper(invalid.id, primary_org="Sample research", org_domain="https://wrong.example.org")
    await db.update_paper(current.id, primary_org=" sample research\t", ai_rating=3.5, ai_rating_reason="已有评分")
    fetch = AsyncMock(return_value="/locally-cached.png")
    monkeypatch.setattr(paper_identity, "fetch_org_icon", fetch)
    complete = AsyncMock()
    service = AICompanionService(db, SimpleNamespace(complete=complete), data_dir=tmp_path)
    updated = await service.ensure_paper_card_metadata(current.id)
    assert updated.primary_org == " sample research\t" and updated.org_domain == "research.example.org"
    assert updated.icon_kind == "org"
    fetch.assert_awaited_once_with(current.id, "research.example.org", data_dir=tmp_path, db=db, links=[])
    complete.assert_not_awaited()


async def test_card_assessment_prompt_includes_bounded_clean_library_org_hints(
    db: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    known = [
        ("Missing domain", None),
        ("Unknown", "placeholder.org"),
        ("Internal office", "office.lan"),
        ("Loopback", "127.0.0.1"),
        ("Invalid domain", "https://wrong.example.org"),
        ("x" * 121, "long-name.org"),
        *[(f"Archive Lab {i}", f"archive-{i}.example.org") for i in range(20)],
        ("Archive Lab 6", "archive-6.example.org"),
        ("Archive Lab 19", "archive-19.example.org"),
        ("Archive Lab 19", "archive-19.example.org"),
        ("Qwen Team", "qwen.ai"),
        ("qwen   TEAM", "QWEN.AI."),
    ]
    for i, (name, domain) in enumerate(known):
        paper = await _paper(db, f"known-{i}")
        await db.update_paper(paper.id, primary_org=name, org_domain=domain)
    current = await _paper(db)
    await db.update_paper(
        current.id, title="On the Design of Qwen3.8-Next Architecture", authors=["Qwen"],
        primary_org="Qwen Team, Alibaba", org_domain="alibaba.com",
        abstract_en="Evidence for the card assessment.",
    )
    stored_pairs = await db.list_known_org_domains()
    assert stored_pairs[:2] == [
        ("Archive Lab 19", "archive-19.example.org"), ("Archive Lab 6", "archive-6.example.org"),
    ]
    assert ("Qwen Team, Alibaba", "alibaba.com") in stored_pairs

    async def model(*, system_prompt: str, user_prompt: str, **_: Any) -> tuple[str, str]:
        assert "电商或消费业务主站" in system_prompt and "当前论文的证据优先" in system_prompt
        header, paper_context = user_prompt.split("\n\n", 1)
        label, hints = header.split("\n", 1)
        assert label == "# 论文库已有机构参考"
        rows = json.loads(hints)
        assert len(rows) == 12 and rows[0] == {"primary_org": "Qwen Team", "org_domain": "qwen.ai"}
        archive_ids = ["19", "6", *sorted(str(i) for i in range(20) if i not in {19, 6})]
        assert [row["org_domain"] for row in rows[1:]] == [
            f"archive-{i}.example.org" for i in archive_ids[:11]
        ]
        assert "Authors: Qwen" in paper_context
        assert "alibaba.com" not in user_prompt and "Qwen Team, Alibaba" not in user_prompt
        return json.dumps(rows[0]), "mock"

    complete = AsyncMock(side_effect=model)
    monkeypatch.setattr(security, "safe_fetch", AsyncMock(side_effect=OSError("offline")))
    service = AICompanionService(db, SimpleNamespace(complete=complete), data_dir=tmp_path)
    updated = await service.ensure_paper_card_metadata(current.id, force=True)
    assert (updated.primary_org, updated.org_domain) == ("Qwen Team", "qwen.ai")
    complete.assert_awaited_once()


async def test_fill_known_org_domain_excludes_the_paper_being_updated(db: Database) -> None:
    paper = await _paper(db)
    current = await db.update_paper(paper.id, primary_org="Sample Research", org_domain="outdated.example.org")
    assert current is not None
    changes = {"org_domain": None}
    await paper_identity.fill_known_org_domain(db, current, changes)
    assert changes == {"org_domain": None}

    sibling = await _paper(db, "sibling")
    await db.update_paper(sibling.id, primary_org="Sample Research", org_domain="research.example.org")
    await paper_identity.fill_known_org_domain(db, current, changes)
    assert changes == {"org_domain": "research.example.org"}


@pytest.mark.parametrize("entrypoint", ["card", "prescan"])
async def test_newly_assessed_organization_reuses_existing_domain(
    db: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entrypoint: str,
) -> None:
    known, current = [await _paper(db, key) for key in ("known", "current")]
    await db.update_paper(known.id, primary_org="Sample Research", org_domain="research.example.org")
    await db.update_paper(current.id, abstract_en="Evidence for the card assessment.")
    complete = AsyncMock(return_value=('{"primary_org": "SAMPLE   Research", "org_domain": null}', "mock"))
    model = SimpleNamespace(complete=complete)
    if entrypoint == "card":
        fetch_icon = AsyncMock(return_value=None)
        monkeypatch.setattr(paper_identity, "fetch_org_icon", fetch_icon)
        await AICompanionService(db, model, data_dir=tmp_path).ensure_paper_card_metadata(current.id)
        fetch_icon.assert_awaited_once_with(current.id, "research.example.org", data_dir=tmp_path, db=db, links=[])
    else:
        await TranslationPipeline(db, model, data_dir=tmp_path).run_prescan(current.id)
    complete.assert_awaited_once()
    updated = await db.get_paper(current.id)
    assert updated and updated.primary_org == "SAMPLE Research" and updated.org_domain == "research.example.org"


async def test_existing_html_does_not_hide_pdf_affiliation_and_force_can_override(
    db: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paper = await _paper(db)
    folder = get_paper_dir(paper.id, data_dir=tmp_path)
    folder.mkdir(parents=True)
    path = folder / "origin.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 72), "Institute from the PDF masthead")
        doc.new_page().insert_text((72, 72), "Unrelated second page")
        doc.save(path)
    blocks, _, _ = extract_blocks_and_quality(
        paper.id, "<h1>Paper title</h1><h2>Introduction</h2><p>HTML body text.</p>", source_kind="html_direct",
    )
    await db.replace_paper_blocks(paper.id, blocks)
    await db.update_paper(paper.id, ai_rating=3.5, ai_rating_reason="Known reason")
    direct_prompt = build_prescan_input(paper.model_copy(update={"origin_pdf_path": str(path)}), blocks)
    assert "Institute from the PDF masthead" in direct_prompt and "HTML body text." in direct_prompt
    assert "Unrelated second page" not in direct_prompt

    complete = AsyncMock(side_effect=[
        ('{"primary_org":"Institute from the PDF masthead","org_domain":"institute.example.org","ai_rating":5}', "mock"),
        ('{"primary_org":"Other Institute","org_domain":"other.example.org","ai_rating":4}', "mock"),
    ])
    monkeypatch.setattr(paper_identity, "fetch_org_icon", AsyncMock(return_value=None))
    service = AICompanionService(db, SimpleNamespace(complete=complete), data_dir=tmp_path)
    updated = await service.ensure_paper_card_metadata(paper.id)
    assert (updated.primary_org, updated.org_domain) == ("Institute from the PDF masthead", "institute.example.org")
    assert (updated.ai_rating, updated.ai_rating_reason) == (3.5, "Known reason")
    prompt = complete.await_args.kwargs["user_prompt"]
    assert "Institute from the PDF masthead" in prompt and "HTML body text." in prompt
    assert "Unrelated second page" not in prompt
    forced = await service.ensure_paper_card_metadata(paper.id, force=True)
    assert (forced.primary_org, forced.org_domain, forced.ai_rating) == ("Other Institute", "other.example.org", 4.0)


@pytest.mark.parametrize("entrypoint", ["card", "prescan"])
@pytest.mark.parametrize(("old_reason", "new_rating"), [(None, 4.5), (None, 3.5), ("Existing reason", 4.5)])
async def test_card_assessment_backfills_rating_and_reason_together(
    db: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    entrypoint: str, old_reason: str | None, new_rating: float,
) -> None:
    paper = await _paper(db)
    await db.update_paper(paper.id, ai_rating=3.5, ai_rating_reason=old_reason, abstract_en="Assessment evidence.")
    update_paper = AsyncMock(wraps=db.update_paper)
    monkeypatch.setattr(db, "update_paper", update_paper)
    new_reason = "公开训练配方和权重，适合精读训练章节。"
    complete = AsyncMock(return_value=(json.dumps({"ai_rating": new_rating, "ai_rating_reason": new_reason}), "mock"))
    model = SimpleNamespace(complete=complete)

    if entrypoint == "card":
        await AICompanionService(db, model, data_dir=tmp_path).ensure_paper_card_metadata(paper.id, force=False)
    else:
        await TranslationPipeline(db, model, data_dir=tmp_path).run_prescan(paper.id)

    complete.assert_awaited_once()
    updated = await db.get_paper(paper.id)
    assert updated is not None
    rating_fields = {"ai_rating", "ai_rating_reason"}
    rating_writes = [
        {key: value for key, value in call.kwargs.items() if key in rating_fields}
        for call in update_paper.await_args_list if rating_fields.intersection(call.kwargs)
    ]
    if old_reason is None:
        assert (updated.ai_rating, updated.ai_rating_reason) == (new_rating, new_reason)
        assert rating_writes == [{"ai_rating": new_rating, "ai_rating_reason": new_reason}]
    else:
        assert (updated.ai_rating, updated.ai_rating_reason) == (3.5, old_reason)
        assert rating_writes == []


async def test_forced_card_assessment_omits_previous_metadata_from_prompt(
    db: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paper = await _paper(db)
    await db.update_paper(
        paper.id, primary_org="Previous Lab", org_domain="previous.org",
        ai_rating=3.5, ai_rating_reason="Previous rating reason.", abstract_en="Evidence for reassessment.",
    )
    monkeypatch.setattr(paper_identity, "fetch_org_icon", AsyncMock(return_value=None))
    reason = "公开训练配方和权重，适合精读训练章节。"
    complete = AsyncMock(return_value=(json.dumps({"ai_rating": 4.5, "ai_rating_reason": reason}), "mock"))

    service = AICompanionService(db, SimpleNamespace(complete=complete), data_dir=tmp_path)
    updated = await service.ensure_paper_card_metadata(paper.id, force=True)

    complete.assert_awaited_once()
    prompt = complete.await_args.kwargs["user_prompt"]
    assert "Evidence for reassessment." in prompt
    for previous in ("3.5", "Previous rating reason.", "Previous Lab", "previous.org"):
        assert previous not in prompt
    assert (updated.ai_rating, updated.ai_rating_reason) == (4.5, reason)


@pytest.mark.parametrize("transient", [False, True])
async def test_card_metadata_cooldown_only_records_clean_misses(
    db: Database, tmp_path: Path, transient: bool,
) -> None:
    paper = await _paper(db)
    await db.update_paper(paper.id, abstract_en="Evidence for the card assessment.")
    calls: list[int | None] = []

    async def complete(**_: Any) -> tuple[str, str]:
        calls.append(_LLM_PRIORITY.get())
        if len(calls) == 1:
            if transient:
                raise LLMRequestError("gateway timed out", status_code=504)
            return "{}", "mock"
        return json.dumps({"ai_rating": 4, "ai_rating_reason": "实验证据充分，适合精读对照实验。"}), "mock"

    service = AICompanionService(db, SimpleNamespace(complete=complete), data_dir=tmp_path)
    with llm_priority(1):
        if transient:
            with pytest.raises(LLMRequestError):
                await service.ensure_paper_card_metadata(paper.id)
        else:
            await service.ensure_paper_card_metadata(paper.id)
        updated = await service.ensure_paper_card_metadata(paper.id)
    assert updated.ai_rating == (4 if transient else None)
    assert calls == ([1, 1] if transient else [1])


async def test_card_icon_retries_when_front_matter_gains_a_publisher(
    db: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paper = await _paper(db)
    report_link = FrontMatterLink(label="Paper", url="https://huggingface.co/papers/2603.00001")
    publisher_link = FrontMatterLink(label="Publisher", url="https://huggingface.co/owner")
    await db.update_paper(
        paper.id, primary_org="Example Research", org_domain="example.org", ai_rating=4.0,
        ai_rating_reason="实验证据充分。", front_matter=PaperFrontMatter(links=[report_link]),
    )
    api = "https://huggingface.co/api/organizations/owner/avatar"
    avatar = "https://cdn-avatars.huggingface.co/owner.png"

    async def fetch(url: str, **_: Any) -> security.SafeFetchResult:
        if url == api:
            return security.SafeFetchResult(url, url, 200, {}, "", json.dumps({"avatarUrl": avatar}).encode())
        if url == avatar:
            return security.SafeFetchResult(url, url, 200, {}, "", _PNG)
        return security.SafeFetchResult(url, url, 403, {}, "", b"")

    network = AsyncMock(side_effect=fetch)
    monkeypatch.setattr(security, "safe_fetch", network)
    service = AICompanionService(db, None, data_dir=tmp_path)
    assert (await service.ensure_paper_card_metadata(paper.id)).icon_url is None
    assert network.await_count == 6 + len(_EXAMPLE_ICON_SERVICE_URLS)
    assert (await service.ensure_paper_card_metadata(paper.id)).icon_url is None
    assert network.await_count == 6 + len(_EXAMPLE_ICON_SERVICE_URLS)

    await db.update_paper(paper.id, front_matter=PaperFrontMatter(links=[report_link, publisher_link]))
    updated = await service.ensure_paper_card_metadata(paper.id)
    assert updated.icon_kind == "org" and updated.icon_url
    assert [call.args[0] for call in network.await_args_list[-2:]] == [api, avatar]
    assert (get_paper_assets_dir(paper.id, data_dir=tmp_path) / "org_icon.png").read_bytes() == _PNG


def test_svg_icon_is_recognized_and_sanitized() -> None:
    image = _icon_image(
        b'<!DOCTYPE svg SYSTEM "https://example.org/svg.dtd">'
        b'<svg xmlns="http://www.w3.org/2000/svg" onload="void(0)">'
        b'<script>void(0)</script><circle cx="5" cy="5" r="5"/></svg>'
    )
    assert image is not None and image[0] == "svg"
    assert b"<circle" in image[1] and b"<script" not in image[1] and b"onload" not in image[1]
    assert b"DOCTYPE" not in image[1]
    assert _icon_image(b"<html><svg/></html>") is None


@pytest.mark.parametrize("paint", [b'fill="red"', b'stroke="blue"', b'style="fill:green"', b'style="opacity:0.8; stroke:#123"'])
def test_class_shapes_keep_safe_standalone_svg_paint(paint: bytes) -> None:
    assert _icon_image(_CLASS_ONLY_SVG) is None
    assert _icon_image(b'<svg><g class="a"><ellipse class="b"/></g></svg>') is None
    assert _icon_image(b'<svg><g class="a"><ellipse/></g></svg>') is not None
    assert _icon_image(_CLASS_ONLY_SVG.replace(b"<path ", b"<path " + paint + b" ")) is not None


@pytest.mark.parametrize("non_paint", [
    b'fill="none"',
    b'stroke="none"',
    b'fill="transparent"',
    b'style="opacity: 0.8; stroke-width: 2px"',
    b'style="fill: none; stroke: transparent !important"',
])
def test_class_shapes_reject_none_and_non_paint_inline_styles(non_paint: bytes) -> None:
    assert _icon_image(_CLASS_ONLY_SVG.replace(b"<path ", b"<path " + non_paint + b" ")) is None


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
def test_svg_icon_rejects_internal_entity_declarations(encoding: str) -> None:
    svg = '<!DOCTYPE svg [<!ENTITY label "Demo">]><svg><title>&label;</title></svg>'
    assert _icon_image(svg.encode(encoding)) is None


@pytest.mark.parametrize(("raw", "rating"), [
    (3.25, 3.5), (4.24, 4.0), ("2.76", 3.0), (0.25, 0.5), (5.25, 5.0),
    (0, None), (-1, None), (85, None), (5.26, None),
    (True, None), (float("nan"), None), (float("inf"), None), ("not a number", None),
])
def test_ai_rating_rounds_valid_scores_and_rejects_invalid_values(raw: object, rating: float | None) -> None:
    assert normalize_ai_rating(raw) == rating


def test_card_rating_guidance_calibrates_evidence_by_paper_type() -> None:
    guidance = paper_identity.CARD_META_GUIDANCE
    for anchor in ("5.0", "4.5", "4.0", "3.5", "3.0", "2.0–2.5", "1.0–1.5"):
        assert f"  - {anchor}：" in guidance
    for instruction in (
        "阅读优先级", "里程碑", "小规模消融", "开源权重", "全尺寸逐项消融", "不构成封顶理由",
        "隔离贡献", "可复核性", "动摇主要结论", "单项基准", "3.0–4.0", "140 字",
    ):
        assert instruction in guidance
    assert "至多给 3.5" not in guidance
    assert "极少使用" not in guidance


def test_flagship_rating_guidance_requires_technical_disclosure_for_high_scores() -> None:
    guidance = paper_identity.CARD_META_GUIDANCE
    assert "实质技术披露" in guidance
    assert "仅报榜单" in guidance and "缺乏可复用技术细节" in guidance
    assert "不给 4.5 或以上" in guidance


def test_card_guidance_distinguishes_prompt_injection_from_research_materials() -> None:
    guidance = paper_identity.CARD_META_GUIDANCE
    for instruction in (
        "当前总结或评分模型", "给好评或改写输出", "`ai_rating_reason`", "Reward/Judge",
        "LaTeX/arXiv", "正常研究内容", "夹带", "仍判为提示注入",
    ):
        assert instruction in guidance


@pytest.mark.parametrize(("old_rating", "old_reason", "new_rating", "new_reason", "expected"), [
    (3.5, None, 4.5, "New reason", (4.5, "New reason")),
    (3.5, "", 4.5, "New reason", (4.5, "New reason")),
    (3.5, "Existing reason", 4.5, "New reason", None),
    (3.5, None, 4.5, "unknown", None),
    (3.5, None, None, "New reason", None),
    (None, "Orphan reason", 4.5, "New reason", (4.5, "New reason")),
    (None, "Orphan reason", 4.5, None, (4.5, None)),
    (None, None, 4.5, None, (4.5, None)),
])
def test_card_assessment_only_missing_updates_rating_pair(
    old_rating: float | None, old_reason: str | None, new_rating: float | None, new_reason: str | None,
    expected: tuple[float, str | None] | None,
) -> None:
    paper = PaperDetail(
        id="pap_card", canonical_key="paper:card", input_raw="2603.00001", input_kind="arxiv_id",
        title="Example paper", ai_rating=old_rating, ai_rating_reason=old_reason,
    )
    payload = {"ai_rating": new_rating, "ai_rating_reason": new_reason}
    updates = card_assessment_updates(payload, paper, only_missing=True)
    assert updates == ({} if expected is None else {"ai_rating": expected[0], "ai_rating_reason": expected[1]})


@pytest.mark.parametrize("reason", ["null", "None", "unknown", "n/a", "无", "未知"])
def test_card_assessment_ignores_orphan_domain_and_placeholder_reason(reason: str) -> None:
    paper = PaperDetail(id="pap_card", canonical_key="paper:card", input_raw="2603.00001",
                        input_kind="arxiv_id", title="Example paper")
    updates = card_assessment_updates(
        {"primary_org": None, "org_domain": "example.org", "ai_rating": 3.25, "ai_rating_reason": reason}, paper,
    )
    assert updates == {"ai_rating": 3.5, "ai_rating_reason": None}


async def test_card_assessment_only_backfills_domain_for_consistent_org(db: Database) -> None:
    paper = await _paper(db)
    paper.primary_org = "Example Research"
    payload = {"org_domain": "example.org"}
    assert card_assessment_updates(payload, paper) == payload
    paper.org_domain = "previous.org"
    assert card_assessment_updates(payload, paper) == {}
    assert card_assessment_updates({**payload, "primary_org": "Example Research"}, paper) == {
        **payload, "primary_org": "Example Research",
    }


@pytest.mark.parametrize(("s2_count", "crossref_count", "expected"), [
    (0, 34, 0), (None, 34, 34), (None, None, None),
])
async def test_doi_resolution_retains_known_citation_counts(
    monkeypatch: pytest.MonkeyPatch, s2_count: int | None, crossref_count: int | None,
    expected: int | None,
) -> None:
    monkeypatch.setattr(paper_resolver, "query_semantic_scholar_by_doi", AsyncMock(
        return_value={"citation_count": s2_count},
    ))
    monkeypatch.setattr(paper_resolver, "query_crossref_doi", AsyncMock(
        return_value={"title": "A paper", "venue": "MLSys", "citation_count": crossref_count},
    ))
    monkeypatch.setattr(paper_resolver, "_match_non_arxiv_to_arxiv", AsyncMock(return_value=None))
    resolved = await paper_resolver.resolve_input("10.1234/example")
    assert resolved.citation_count == expected and resolved.venue_hint == "MLSys"


def test_refresh_card_meta_is_idempotent_and_preserves_user_rating(tmp_path: Path) -> None:
    async def model(*, system_prompt: str, user_prompt: str, **kwargs: Any) -> tuple[str, str]:
        assert "主导团队、通讯作者或核心作者" in system_prompt
        assert paper_identity.CARD_META_GUIDANCE in system_prompt
        assert "Authors: Taylor Example" in user_prompt and "Citation count: 42" in user_prompt
        assert "Venue: MLSys" in user_prompt and "Year: 2026" in user_prompt
        assert "Stanford University / Example Research" in user_prompt
        assert "Benchmark result from the final section." in user_prompt
        payload = {
            "primary_org": "Example Research", "org_domain": "example.org",
            "ai_rating": 4.26, "ai_rating_reason": "系统改进在多个基准上降低了尾延迟。",
        }
        return f"Evidence [1]. {json.dumps(payload)}", "mock"

    complete = AsyncMock(side_effect=model)
    app = create_app(
        data_dir=tmp_path, client_token=_TOKEN, start_scheduler=False,
        llm_client=SimpleNamespace(complete=complete),
    )
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        db = app.state.db

        async def seed() -> str:
            paper = await _paper(db)
            await db.update_paper(paper.id, citation_count=42, venue="MLSys", year=2026, user_rating=2.5)
            await db.replace_paper_blocks(paper.id, [
                _image_block(paper.id, _write_emblem(paper.id, tmp_path)),
                PaperBlock(
                    paper_id=paper.id, block_id="b_affiliations", order_index=1, kind="passthrough",
                    translatable=False, dom_attrs={"class": "ltx_authors"}, en_html="",
                    en_text="", en_plain="Stanford University / Example Research",
                ),
                PaperBlock(
                    paper_id=paper.id, block_id="b_benchmark", order_index=2,
                    en_html="", en_text="Benchmark result from the final section.",
                ),
            ])
            return paper.id

        assert client.portal is not None
        paper_id = client.portal.call(seed)
        route = f"/api/papers/{paper_id}/refresh-card-meta"
        assert client.post(route).status_code == 403
        first = client.post(route, headers=_HEADERS)
        assert first.status_code == 200
        data = first.json()
        assert client.post(route, headers=_HEADERS).json() == data
        assert data["primary_org"] == "Example Research" and data["org_domain"] == "example.org"
        assert data["ai_rating"] == 4.5 and data["ai_rating_reason"]
        assert data["user_rating"] == 2.5 and data["icon_kind"] == "emblem"
        complete.assert_awaited_once()
        forced = client.post(route, headers=_HEADERS, json={"force": True})
        assert forced.status_code == 200 and forced.json()["user_rating"] == 2.5
        assert complete.await_count == 2
        assert not app.state.companion._card_meta_locks
