"""Offline tests for portable bundles and the community REST workflow."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import re
import sqlite3
import stat
from pathlib import Path
from threading import Barrier
from unittest.mock import AsyncMock

import httpx
import pymupdf
import pytest
import respx
from PIL import Image

from backend import config, security
from backend.community import assets as community_assets
from backend.community import github_auth
from backend.community import share as community_sharing
from backend.community.assets import clean_html
from backend.community.bundle import (
    PAPER_FIELDS,
    BundleFile,
    CommunityError,
    canonical_json,
    canonical_slug,
    compute_revision,
    resolve_input,
)
from backend.community.export import export_paper_bundle
from backend.community.privacy import scrub_text, scrub_value
from backend.community.seed_export import seed_export
from backend.community.share import ShareResult, SubmissionIneligible, check_gateway, share_paper
from backend.db import Database
from backend.main import create_app
from backend.routes import community as community_routes
from backend.schemas import (
    AnnotationCreate,
    DiagramResponse,
    PaperBlock,
    PlaceholderItem,
    SettingsUpdate,
)
from backend.translator.provenance import record_translation_model

TOKEN_HEADER = {"X-PF-Token": "community-test-local-client-token"}
SOURCE_URL = "https://community.example/published"
GATEWAY = "https://gw.example.org"
LOGIN = "wave1-tester"
GITHUB_TOKEN_URL = "https://github.com/login/oauth/access_token"
SSE_HEADERS = {"Accept": "application/json, Text/Event-Stream"}


@pytest.mark.parametrize("url", [
    "https://www.cms.org.cn/Home/comp/comp/cid/12.html",
    "http://example.org/home/research/data",
    "https://example.org/Users/research/data",
    "https://example.org/content'/home/research/data",
    "https://example.org/%68ome/research/data?format=html&amp;lang=en",
])
def test_privacy_preserves_public_urls_with_home_paths(url):
    assert scrub_text(url) == url
    fragment = f'<a href="{url}">{url}</a>'
    assert scrub_value(fragment, markup=True) == fragment
    assert scrub_text(f"{url} or /home/bob/private") == f"{url} or [local path removed]"


def test_privacy_unix_home_prefixes_are_case_sensitive():
    assert scrub_text("/Home/comp/data /users/research/data") == "/Home/comp/data /users/research/data"


def test_privacy_preserves_academic_token_prose():
    fragment = "<span>Compute the next state for each token:</span>"
    assert scrub_text(fragment) == fragment
    assert scrub_value(fragment, markup=True) == fragment
    assert scrub_text("token: representation. auth_token: optional.") == "token: representation. auth_token: optional."


@pytest.mark.parametrize("formula", [
    r"$f:\mathbb{R}^d \to \mathbb{R}$",
    r"$g:\mathcal{X}$",
    r"$T:\Omega$",
    r"$x:\text{nonempty}$",
    r"$h:\alpha\beta$",
    r"$h:\alpha/2-1 + y$",
    r"\(g:\alpha\beta + z\)",
    r"f:\mathrm{R}",
    r"f:\alpha\beta",
    r"f:\alpha\beta.",
])
def test_privacy_preserves_latex_after_single_letter_colon(formula):
    assert scrub_text(formula) == formula
    fragment = f"<p>{formula}</p>"
    assert scrub_value(fragment, markup=True) == fragment


@pytest.mark.parametrize("path", [
    "/Users/alice/secret",
    "/home/bob/private",
    r"C:\Users\alice\secret",
    r"d:\program files (x86)\private.ini",
    r"Z:\scratch\output.txt",
    "D:/scratch/results",
    "file:///Users/alice/secret",
])
def test_privacy_redacts_local_paths(path):
    assert scrub_text(f"Read {path} first.") == "Read [local path removed] first."


@pytest.mark.parametrize("secret", [
    "sk-" + "A1" * 12,
    "sk-proj-" + "A1" * 12,
    "sk-ant-" + "A1" * 12,
    "ghp_" + "A1" * 18,
    "gho_" + "A1" * 18,
    "ghu_" + "A1" * 18,
    "ghs_" + "A1" * 18,
    "github_pat_" + "A1_" * 18,
    "AKIA" + "A1" * 8,
    "AIza" + "a" * 34 + "-",
    "xoxb-" + "12ab-" * 8 + "end",
    "-----BEGIN OPENSSH PRIVATE KEY-----\nsample\n-----END OPENSSH PRIVATE KEY-----",
    "Bearer " + "A1" * 10,
    'client_secret = "' + "A1" * 8 + '"',
])
def test_privacy_redacts_credential_formats(secret):
    assert scrub_text(f"Found {secret} here.") == "Found [redacted] here."
    assert scrub_value(f"<span>{secret}</span>", markup=True) == "<span>[redacted]</span>"


def test_privacy_redacts_encoded_secrets_and_local_paths():
    assert scrub_text("%2FUsers%2Falice%2Fsecret") == "[redacted]"
    assert scrub_text("sk%2D" + "A1" * 12) == "[redacted]"


@pytest.mark.parametrize("importing", [True, False])
def test_community_html_drops_nested_blocked_tags(importing):
    def unexpected_asset(path):
        pytest.fail(f"Blocked markup must not register {path}")

    markup = (
        '<svg><foreignObject><div><img src="assets/unused.webp"/>x</div></foreignObject></svg>'
        '<form><section><p>form body</p></section></form><p>Keep this</p>'
    )
    assert clean_html(markup, unexpected_asset, importing=importing) == "<svg></svg><p>Keep this</p>"


@pytest.mark.parametrize("attribute", ["marker", "color-profile"])
def test_reader_svg_removes_external_presentation_urls(attribute):
    markup = (
        f'<svg><path {attribute}="url(https://tracker.example/value)"/>'
        f'<path {attribute}="url(#local)"/></svg>'
    )
    result = security.sanitize_html(markup)
    assert "tracker.example" not in result
    assert f'{attribute}="url(#local)"' in result
    assert result.count(f"{attribute}=") == 1


@pytest.fixture
async def app_env(tmp_path, monkeypatch):
    for name in (
        "PAPERFLOW_COMMUNITY_SOURCE_URL", "PAPERFLOW_COMMUNITY_GATEWAY_URL",
        "PAPERFLOW_ALLOW_PRIVATE_COMMUNITY_SOURCE", "PAPERFLOW_GITHUB_OAUTH_CLIENT_ID",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(config, "OFFICIAL_COMMUNITY_SOURCE_URL", "")
    monkeypatch.setattr(config, "OFFICIAL_COMMUNITY_GATEWAY_URL", "")
    monkeypatch.setattr(config, "GITHUB_OAUTH_CLIENT_ID", "")
    app = create_app(data_dir=tmp_path / "local", client_token=TOKEN_HEADER["X-PF-Token"], start_scheduler=False)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://localhost", headers=TOKEN_HEADER,
    ) as client:
        yield app, client, app.state.db


@pytest.fixture
async def source_db(tmp_path):
    db = Database(tmp_path / "source" / "test.db")
    await db.init_db()
    try:
        yield db
    finally:
        await db.close()


@pytest.fixture
def public_dns(monkeypatch):
    async def resolve(host, port):
        return ["93.184.216.34"]

    monkeypatch.setattr(security, "_default_resolve_host", resolve)


def make_pdf(path: Path, label: str) -> bytes:
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((72, 72), label)
        document.update_stream(page.get_contents()[0], b"% " + b"repeated uncompressed bytes " * 2500 + b"\n" + page.read_contents(), compress=False)
        document.save(path, deflate=False)
    return path.read_bytes()


async def populate_paper(db: Database, *, arxiv_version: str = "v10", insight_mode: str | None = None):
    paper = await db.create_paper(
        input_raw="PRIVATE original upload location", input_kind="arxiv_id",
        canonical_key="arxiv:2501.12948", arxiv_id="2501.12948", doi="10.1000/TEST",
        arxiv_version=arxiv_version, title=f"Learned alignment {arxiv_version}", authors=["A. Researcher"],
        original_url="https://arxiv.org/abs/2501.12948?access_token=PRIVATE",
        source_url="file:///Users/private/source.html", year=2025, tags=["foundation"],
    )
    directory = db.asset_data_dir / "papers" / paper.id
    assets = directory / "assets"
    assets.mkdir(parents=True)
    Image.new("RGB", (64, 64), "#875321").save(assets / "demo.png")
    Image.new("RGBA", (32, 32), "#ff4080").save(assets / "org.ico")
    Image.new("RGB", (16, 16), "white").save(assets / "unused.jpg")
    (assets / "scoped.css").write_text("/* PRIVATE */")
    (directory / "source.tar.gz").write_bytes(b"PRIVATE")
    (directory / "tex_macros.json").write_bytes(b"PRIVATE")
    (assets / "clean.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">'
        '<script>gone</script><foreignObject>gone</foreignObject>'
        '<image xlink:href="https://example.org/x"/><use href="#shape" />'
        '<rect id="shape" width="10" onclick="gone()"/></svg>',
    )
    prefix = f"/api/papers/{paper.id}/assets"
    body = (
        f'<p>Learned alignment {arxiv_version}<img src="{prefix}/demo.png?v=2" '
        'alt="original"><img src="https://external.example/tracker.png"><script>gone</script></p>'
    )
    block = PaperBlock(
        paper_id=paper.id, block_id="b_0001", order_index=0, en_html=body, en_text="Learned alignment",
        en_plain="Learned alignment", draft_zh="学习对齐", polished_zh="学习对齐机制",
        draft_zh_html=f'<p>学习对齐<img src="{prefix}/demo.png?v=3"></p>',
        polished_zh_html=f'<p>学习对齐机制<img src="{prefix}/clean.svg?v=4"></p>',
        active_zh_version="polished", status="polished", dom_attrs={
            "visual_asset": "demo.png", "data-resolved": f"prefix {prefix}/demo.png?v=4", "onclick": "gone()",
        },
        placeholders=[PlaceholderItem(id="p1", kind="inline_html", raw_html=f'<img src="{prefix}/demo.png?v=9">')],
    )
    await db.replace_paper_blocks(paper.id, [block], preserve_translation_state=True)
    for variant in ("origin", "dual"):
        make_pdf(directory / f"{variant}.pdf", variant)
    (directory / "mono.pdf").write_bytes(b"PRIVATE")
    fields = {}
    if insight_mode is not None:
        fields["insight"] = {"visual": {"mode": insight_mode}}
    await db.update_paper(
        paper.id, pipeline_state="completed", icon_url=f"{prefix}/org.ico?v=7", icon_kind="org",
        cover_image_url=f"{prefix}/demo.png?v=8", origin_pdf_path=str(directory / "origin.pdf"),
        dual_pdf_path=str(directory / "dual.pdf"), mono_pdf_path=str(directory / "mono.pdf"),
        reading_status="read", starred=True, reading_progress=0.9, last_scroll_anchor="b_0001", user_rating=4.5,
        blog_md="# Learning", one_line_summary="One-line summary", polish_ready=True, polish_applied=True,
        error_message="PRIVATE", bibtex="@private{PRIVATE}", **fields,
    )
    await db.upsert_paper_diagram(DiagramResponse(
        paper_id=paper.id, title="Architecture", visual_kind="interactive_html",
        visual_html='<html><body onload="execute()"><script>never share()</script><svg viewBox="0 0 2 2"><rect/></svg></body></html>',
        generated_at="2026-01-02T00:00:00Z",
    ))
    (directory / "layout_hints.json").write_text(json.dumps({"paper_id": paper.id, "column_count": 2}))
    (directory / "focus_map.json").write_text(json.dumps({
        "paper_id": paper.id, "generated_at": "2026-01-02T00:00:00Z", "total_translatable": 1,
        "items": [{"block_id": "b_0001", "category": "key_method", "reason": "Test"}],
    }))
    return paper, directory


async def add_private_data(db: Database, paper_id: str):
    note = await db.create_annotation(paper_id, AnnotationCreate(
        block_id="b_0001", target_lang="en", start_offset=0, end_offset=7, selected_text="Learned", note_md="PRIVATE note",
    ))
    thread = await db.create_chat_thread(paper_id=paper_id, scope="paper", title="PRIVATE chat")
    await db.add_chat_message(thread_id=thread.id, role="user", content_md="PRIVATE message")
    return note, thread


@pytest.mark.parametrize(("key", "slug"), [
    ("arxiv:2501.12948", "arxiv_2501.12948"),
    ("arxiv:math.AG/0601001", "arxiv_math.ag__0601001"),
    ("arxiv:hep-th/9901001", "arxiv_hep-th__9901001"),
    ("doi:10.1000/a/b", "doi_" + hashlib.sha256(b"10.1000/a/b").hexdigest()[:16]),
])
def test_canonical_slug(key, slug):
    assert canonical_slug(key) == slug


@pytest.mark.parametrize("key", ["arxiv:2501.12948v2", "arxiv:../0601001", "doi:10.1000/UPPER", "doi:10.1000/a\\b"])
def test_rejects_invalid_canonical_key(key):
    with pytest.raises(CommunityError):
        canonical_slug(key)


def test_identifier_parsing_is_local():
    assert resolve_input("https://arxiv.org/pdf/math.ag/0601001v10.pdf") == ("arxiv:math.AG/0601001",)
    assert resolve_input("https://doi.org/10.1000/Hello%28World%29") == ("doi:10.1000/hello(world)",)
    assert resolve_input("10.48550/arXiv.2501.12948") == ("arxiv:2501.12948", "doi:10.48550/arxiv.2501.12948")
    assert resolve_input("https://example.org/10.1000/test") == ()


async def test_export_allowlist_assets_and_pdf(source_db, tmp_path):
    paper, directory = await populate_paper(source_db)
    await add_private_data(source_db, paper.id)
    await source_db.update_settings(SettingsUpdate(default_model="current-settings-only"))
    original_pdf = (directory / "dual.pdf").read_bytes()
    output = tmp_path / "export"
    exported = await export_paper_bundle(source_db, paper.id, output, contributor=LOGIN)
    raw = (output / "bundle.json").read_bytes()
    payload = json.loads(raw)
    assert set(payload["paper"]) == set(PAPER_FIELDS)
    for marker in (b"PRIVATE", paper.id.encode(), b"current-settings-only", b"quality_report", b"scope.css", b"mono.pdf", b".ico"):
        assert marker not in raw
    assert payload["contributor"]["models_used"] is None
    assert payload["paper"]["source_url"] is None
    assert payload["paper"]["original_url"] == "https://arxiv.org/abs/2501.12948"
    assert "@article{" in payload["paper"]["bibtex"]
    assert payload["paper"]["icon_rel_path"] == "assets/org.webp"
    assert payload["paper"]["cover_rel_path"] == "assets/demo.webp"
    block, = payload["blocks"]
    assert block["dom_attrs"] == {"data-resolved": "prefix assets/demo.webp", "visual_asset": "assets/demo.webp"}
    assert block["placeholders"][0]["raw_html"] == '<img src="assets/demo.webp"/>'
    assert 'src="assets/demo.webp"' in block["en_html"] and "tracker" not in block["en_html"]
    assert 'src="assets/demo.webp"' in block["draft_zh_html"]
    assert 'src="assets/clean.svg"' in block["polished_zh_html"]
    assert {path.name for path in (output / "assets").iterdir()} == {"org.webp", "demo.webp", "clean.svg"}
    for path in (output / "assets").glob("*.webp"):
        with Image.open(path) as image:
            assert image.format == "WEBP"
    svg = (output / "assets" / "clean.svg").read_text()
    assert "foreignObject" not in svg and "onclick" not in svg and "example.org" not in svg and "<script" not in svg
    assert '#shape' in svg
    diagram = payload["diagram"]["visual_html"]
    assert "<svg" in diagram and "<script" not in diagram and "onload" not in diagram
    assert "paper_id" not in payload["focus_map"] and "paper_id" not in payload["layout_hints"]
    assert (directory / "dual.pdf").read_bytes() == original_pdf
    assert (output / "dual.pdf").stat().st_size < len(original_pdf)
    with pymupdf.open(output / "dual.pdf") as pdf:
        assert pdf.page_count == 1
        assert pdf[0].get_text().strip() == "dual"
    assert all(file.size == (output / file.path).stat().st_size for file in exported.files)
    assert all(file.sha256 == hashlib.sha256((output / file.path).read_bytes()).hexdigest() for file in exported.files)
    digest = hashlib.sha256(canonical_json({k: v for k, v in payload.items() if k != "revision"})).hexdigest()
    hashes = {file.path: file.sha256 for file in exported.files}
    assert payload["revision"] == compute_revision(
        digest, hashes["origin.pdf"], hashes["dual.pdf"],
        [(path, value) for path, value in hashes.items() if path.startswith("assets/")],
    )
    repeat = await export_paper_bundle(source_db, paper.id, tmp_path / "repeat", contributor=LOGIN)
    assert repeat.bundle.revision == exported.bundle.revision


async def test_export_materializes_assets_concurrently_with_stable_paths_and_hashes(source_db, tmp_path, monkeypatch):
    paper, directory = await populate_paper(source_db)
    assets = directory / "assets"
    (assets / "figures").mkdir()
    Image.new("RGB", (400, 300), "navy").save(assets / "figures/DEMO.png")
    [block] = await source_db.list_blocks(paper.id)
    block.en_html += f'<img src="/api/papers/{paper.id}/assets/figures/DEMO.png">'
    await source_db.replace_paper_blocks(paper.id, [block], preserve_translation_state=True)

    barrier = Barrier(2)
    transcode = community_assets._transcode

    def run_together(source, destination):
        if source.name in {"org.ico", "demo.png"}:
            barrier.wait(timeout=5)
        transcode(source, destination)

    monkeypatch.setattr(community_assets.os, "cpu_count", lambda: 2)
    monkeypatch.setattr(community_assets, "_transcode", run_together)
    output = tmp_path / "first"
    first = await export_paper_bundle(source_db, paper.id, output)
    repeat = await export_paper_bundle(source_db, paper.id, tmp_path / "second")

    expected_paths = ["assets/DEMO-1.webp", "assets/clean.svg", "assets/demo.webp", "assets/org.webp"]
    assert [file.path for file in first.files if file.path.startswith("assets/")] == expected_paths
    assert 'src="assets/DEMO-1.webp"' in first.bundle.blocks[0].en_html
    assert first.files == repeat.files
    assert first.bundle.revision == repeat.bundle.revision
    assert (output / "assets/DEMO-1.webp").read_bytes()[12:16] == b"VP8 "
    assert (output / "assets/demo.webp").read_bytes()[12:16] == b"VP8L"
    assert first.raw_bytes == (output / "bundle.json").stat().st_size + sum(
        (directory / name).stat().st_size for name in (
            "origin.pdf", "dual.pdf", "assets/figures/DEMO.png", "assets/demo.png", "assets/org.ico", "assets/clean.svg",
        )
    )


async def test_orphan_diagram_and_recorded_provenance(app_env, tmp_path):
    app, _, db = app_env
    paper, _ = await populate_paper(db, insight_mode="none")

    async def translate():
        record_translation_model("effective-fallback")
        return {"translated": 1}

    async def empty_polish():
        record_translation_model("unused-model")
        return {"polished": 0}

    await app.state.scheduler._record_translation_stage(paper.id, "translate", translate(), completed_key="translated")
    await app.state.scheduler._record_translation_stage(paper.id, "polish", empty_polish(), completed_key="polished")
    result = await export_paper_bundle(db, paper.id, tmp_path / "export", contributor=LOGIN)
    assert result.bundle.diagram is None
    assert result.bundle.contributor.models_used == {"translate": "effective-fallback"}


async def test_export_does_not_package_local_asset_anchors_or_inline_only_files(source_db, tmp_path):
    paper, directory = await populate_paper(source_db)
    [block] = await source_db.list_blocks(paper.id)
    prefix = f"/api/papers/{paper.id}/assets/"
    for name in ("anchor-only.png", "text-only.png"):
        Image.new("RGB", (8, 8)).save(directory / "assets" / name)
    block.en_html += (
        f'<a href="{prefix}anchor-only.png?v=2">Anchor only</a>'
        f'<a href="{prefix}demo.png?v=2">Packaged image link</a>'
        '<a href="https://example.org/paper">Citation</a>'
        f'<p>Raw reference {prefix}text-only.png</p>'
    )
    await source_db.replace_paper_blocks(paper.id, [block], preserve_translation_state=True)
    exported = await export_paper_bundle(source_db, paper.id, tmp_path / "export", contributor=LOGIN)
    [public_block] = exported.bundle.blocks
    assert "<a>Anchor only</a>" in public_block.en_html
    assert "<a>Packaged image link</a>" in public_block.en_html
    assert '<a href="https://example.org/paper">Citation</a>' in public_block.en_html
    assert prefix not in public_block.en_html
    assert not any("anchor-only" in file.path or "text-only" in file.path for file in exported.files)


def mock_catalog(routes, *items):
    return routes.get(f"{SOURCE_URL}/catalog.json").mock(return_value=httpx.Response(200, json={"schema_version": 1, "papers": list(items)}))


def mock_edition(routes, exported, output, *, mutate=None):
    item = exported.catalog_item().model_dump()
    payload = json.loads((output / "bundle.json").read_bytes())
    if mutate:
        mutate(payload)
        payload.pop("revision")
        digest = hashlib.sha256(canonical_json(payload)).hexdigest()
        files = {file.path: file.sha256 for file in exported.files}
        revision = compute_revision(
            digest, files.get("origin.pdf"), files.get("dual.pdf"),
            [(path, sha) for path, sha in files.items() if path.startswith("assets/")],
        )
        payload["revision"] = revision
        item.update(revision=revision, published_prefix=f"{item['slug']}/{revision}")
    prefix = f"{SOURCE_URL}/{item['slug']}/{item['revision']}"
    body = routes.get(f"{prefix}/bundle.json").mock(return_value=httpx.Response(200, content=canonical_json(payload)))
    for file in exported.files:
        if file.path != "bundle.json":
            routes.get(f"{prefix}/{file.path}").mock(return_value=httpx.Response(200, content=(output / file.path).read_bytes()))
    return item, body


async def test_catalog_private_ssrf_and_opt_in(app_env, monkeypatch):
    _, client, _ = app_env
    assert (await client.get("/api/community/catalog")).json() == {
        "configured": False, "reachable": False, "items": [], "error": None,
    }
    for url in ("file:///tmp", "https://user:password@host.example", "https://host.example:0", "https://host.example?redirect=x"):
        assert (await client.patch("/api/settings", json={"community_source_url": url})).status_code == 422
    assert (await client.patch("/api/settings", json={"community_source_url": "http://127.0.0.1:9090"})).status_code == 200
    with respx.mock(assert_all_called=False) as routes:
        route = routes.get("http://127.0.0.1:9090/catalog.json").mock(return_value=httpx.Response(200, json={"papers": []}))
        blocked = (await client.get("/api/community/catalog")).json()
        assert blocked["configured"] and not blocked["reachable"] and "blocked" in blocked["error"]
        assert route.call_count == 0
        monkeypatch.setenv("PAPERFLOW_ALLOW_PRIVATE_COMMUNITY_SOURCE", "1")
        assert (await client.get("/api/community/catalog")).json()["reachable"]
        assert route.call_count == 1


@pytest.mark.parametrize("path", ["%2e%2E/published", "archive%2Fpublished", "archive%5cpublished", "%252e%252e/published"])
async def test_community_settings_reject_encoded_traversal(app_env, path):
    _, client, _ = app_env
    url = f"https://example.org/{path}"
    result = await client.patch("/api/settings", json={"community_source_url": url})
    assert result.status_code == 422
    result = await client.patch("/api/settings", json={"community_gateway_url": url})
    assert result.status_code == 422


async def test_community_import_rejects_invalid_slug_at_api_boundary(app_env):
    _, client, _ = app_env
    response = await client.post("/api/community/import", json={"slug": "arxiv_../../outside"})
    assert response.status_code == 422


async def test_public_community_redirect_to_private_is_blocked(app_env, public_dns):
    _, client, _ = app_env
    await client.patch("/api/settings", json={"community_source_url": SOURCE_URL})
    with respx.mock(assert_all_called=False) as routes:
        routes.get(f"{SOURCE_URL}/catalog.json").mock(return_value=httpx.Response(302, headers={"Location": "http://169.254.169.254/private"}))
        internal = routes.get("http://169.254.169.254/private").mock(return_value=httpx.Response(200, json=[]))
        result = (await client.get("/api/community/catalog")).json()
        assert not result["reachable"] and not internal.called


async def test_import_idempotency_upgrade_and_search(app_env, source_db, public_dns, tmp_path):
    _, client, target = app_env
    article, _ = await populate_paper(source_db, arxiv_version="v2")
    first = await export_paper_bundle(source_db, article.id, tmp_path / "first", contributor=LOGIN)
    await source_db.update_paper(article.id, arxiv_version="v10", title="Improved community edition")
    upgrade = await export_paper_bundle(source_db, article.id, tmp_path / "upgrade", contributor=LOGIN)

    await client.patch("/api/settings", json={"community_source_url": SOURCE_URL})
    with respx.mock(assert_all_called=False) as routes:
        item, bundle_route = mock_edition(routes, first, tmp_path / "first")
        index = mock_catalog(routes, item)
        checked = await client.post("/api/community/check", json={"inputs": ["https://arxiv.org/pdf/2501.12948v4", "doi:10.1000/TEST", "unresolved"]})
        assert [entry["status"] for entry in checked.json()["items"]] == ["community_hit", "community_hit", "miss"]
        assert checked.json()["items"][0]["contributor"] == LOGIN
        assert (await client.get("/api/community/catalog")).json()["items"][0]["slug"] == first.bundle.slug
        assert index.call_count == 1
        imported = await client.post("/api/community/import", json={"slug": first.bundle.slug})
        assert imported.status_code == 200, imported.text
        paper_id = imported.json()["paper_id"]
        assert imported.json()["status"] == "imported"
        local = (await client.post("/api/community/check", json={"input": article.arxiv_id})).json()["items"][0]
        assert local["status"] == "local_existing" and local["paper_id"] == paper_id
        detail = await target.get_paper(paper_id)
        assert detail.source_origin == "community" and detail.community_contributor == LOGIN
        assert detail.community_revision == first.bundle.revision and detail.polished_blocks == 1
        prefix = f"/api/papers/{paper_id}/assets/"
        assert detail.cover_image_url == f"{prefix}demo.webp" and detail.icon_url == f"{prefix}org.webp"
        [block] = await target.list_blocks(paper_id)
        assert block.dom_attrs["visual_asset"] == "demo.webp"
        assert block.dom_attrs["data-resolved"] == "prefix assets/demo.webp"
        assert prefix in block.placeholders[0].raw_html
        assert all(prefix in field for field in (block.en_html, block.draft_zh_html, block.polished_zh_html))
        paper_dir = target.asset_data_dir / "papers" / paper_id
        assert (paper_dir / "dual.pdf").is_file() and not (paper_dir / "mono.pdf").exists()
        assert json.loads((paper_dir / "layout_hints.json").read_text())["paper_id"] == paper_id
        assert json.loads((paper_dir / "focus_map.json").read_text())["paper_id"] == paper_id
        assert (await target.get_paper_diagram(paper_id)).paper_id == paper_id

        note, thread = await add_private_data(target, paper_id)
        await target.update_paper(
            paper_id, starred=True, reading_status="reading", reading_progress=0.65,
            user_rating=4.5, last_scroll_anchor="b_0001",
        )
        existing = await client.post("/api/community/import", json={"slug": first.bundle.slug})
        assert existing.json() == {"status": "existing", "paper_id": paper_id}
        assert bundle_route.call_count == 1

        def insert_active_markup(bundle):
            bundle["diagram"]["visual_html"] += '<script>bad()</script><svg onclick="bad()"/>'
            bundle["blocks"][0]["en_html"] += "<script>bad()</script>"

        next_item, next_bundle = mock_edition(routes, upgrade, tmp_path / "upgrade", mutate=insert_active_markup)
        index.mock(return_value=httpx.Response(200, json={"papers": [next_item]}))
        await client.get("/api/community/catalog", params={"refresh": True})
        updated = await client.post("/api/community/import", json={"slug": first.bundle.slug, "upgrade": True})
        assert updated.status_code == 200, updated.text
        assert updated.json() == {"status": "upgraded", "paper_id": paper_id}
        assert next_bundle.call_count == 1
        after = await target.get_paper(paper_id)
        assert after.title == "Improved community edition" and after.arxiv_version == "v10"
        assert after.starred and after.reading_status == "reading" and after.reading_progress == 0.65
        assert after.user_rating == 4.5 and after.last_scroll_anchor == "b_0001"
        assert (await target.list_annotations(paper_id))[0] == note
        assert (await target.list_chat_threads(paper_id))[0].id == thread.id
        assert (await target.list_chat_messages(thread.id))[0].content_md == "PRIVATE message"
        assert "<script" not in (await target.get_paper_diagram(paper_id)).visual_html
        assert "onclick" not in (await target.get_paper_diagram(paper_id)).visual_html
        assert "<script" not in (await target.list_blocks(paper_id))[0].en_html
        queried = await client.get("/api/search", params={"q": "Improved community"})
        assert any(hit["paper_id"] == paper_id for hit in queried.json()["hits"])


@pytest.mark.parametrize(("bundle_login", "catalog_login"), [(None, None), (None, LOGIN), (LOGIN, None)])
async def test_import_checks_anonymous_catalog_attribution(app_env, source_db, public_dns, tmp_path, bundle_login, catalog_login):
    _, client, target = app_env
    paper, _ = await populate_paper(source_db)
    output = tmp_path / "export"
    exported = await export_paper_bundle(source_db, paper.id, output, contributor=bundle_login)
    await client.patch("/api/settings", json={"community_source_url": SOURCE_URL})
    with respx.mock(assert_all_called=False) as routes:
        item, _ = mock_edition(routes, exported, output)
        item["contributor"] = {"github_login": catalog_login}
        mock_catalog(routes, item)
        hit = (await client.post("/api/community/check", json={"input": paper.arxiv_id})).json()["items"][0]
        assert hit["status"] == "community_hit" and hit.get("contributor") == catalog_login
        result = await client.post("/api/community/import", json={"slug": item["slug"]})
        if bundle_login != catalog_login:
            assert result.status_code == 502
            assert result.json()["detail"] == "Community contributor does not match its catalog entry"
        else:
            assert result.status_code == 200, result.text
            imported = await target.get_paper(result.json()["paper_id"])
            assert imported.source_origin == "community" and imported.community_contributor is None


async def test_import_only_discovers_structured_asset_references(app_env, source_db, public_dns, tmp_path):
    _, client, target = app_env
    paper, directory = await populate_paper(source_db)
    [block] = await source_db.list_blocks(paper.id)
    Image.new("RGB", (8, 8)).save(directory / "assets" / "visual-only.png")
    block.dom_attrs["visual_asset"] = "visual-only.png"
    await source_db.replace_paper_blocks(paper.id, [block], preserve_translation_state=True)
    output = tmp_path / "export"
    exported = await export_paper_bundle(source_db, paper.id, output, contributor=LOGIN)
    prose = "assets/liabilities and assets/config.yaml and assets/demo.gif"

    def append_prose(bundle):
        block = bundle["blocks"][0]
        for field in ("en_text", "en_plain", "draft_zh", "polished_zh"):
            block[field] = prose
        for field in ("en_html", "draft_zh_html", "polished_zh_html"):
            block[field] += f'<p title="{prose}">{prose}</p>'
        block["en_html"] += (
            '<img srcset="assets/demo.webp 1x, assets/clean.svg 2x"/>'
            '<svg><image href="assets/demo.webp" xlink:href="assets/clean.svg"/></svg>'
        )
        block["dom_attrs"]["data-example"] = prose
        block["placeholders"][0]["raw_html"] += f"<span>{prose}</span>"
        bundle["diagram"]["visual_html"] += (
            "<svg><foreignObject><div>discarded</div></foreignObject></svg>"
            f"<form><p>discarded</p></form><p>{prose}</p>"
        )

    await client.patch("/api/settings", json={"community_source_url": SOURCE_URL})
    with respx.mock(assert_all_called=False) as routes:
        item, _ = mock_edition(routes, exported, output, mutate=append_prose)
        mock_catalog(routes, item)
        result = await client.post("/api/community/import", json={"slug": item["slug"]})
        assert result.status_code == 200, result.text
        assert not any("config.yaml" in str(call.request.url) for call in routes.calls)
    paper_id = result.json()["paper_id"]
    [imported] = await target.list_blocks(paper_id)
    for field in ("en_text", "en_plain", "draft_zh", "polished_zh"):
        assert getattr(imported, field) == prose
    for field in ("en_html", "draft_zh_html", "polished_zh_html"):
        assert f'<p title="{prose}">{prose}</p>' in getattr(imported, field)
    assert imported.dom_attrs["data-example"] == prose
    assert imported.dom_attrs["visual_asset"] == "visual-only.webp"
    assert (target.asset_data_dir / "papers" / paper_id / "assets" / "visual-only.webp").is_file()
    prefix = f"/api/papers/{paper_id}/assets/"
    assert f'srcset="{prefix}demo.webp 1x, {prefix}clean.svg 2x"' in imported.en_html
    assert f'href="{prefix}demo.webp"' in imported.en_html
    assert f'xlink:href="{prefix}clean.svg"' in imported.en_html
    assert prose in imported.placeholders[0].raw_html
    diagram = await target.get_paper_diagram(paper_id)
    assert prose in diagram.visual_html and "discarded" not in diagram.visual_html


@pytest.mark.parametrize("invalid", ["assets/../escape.png", "assets/%2e%2e%2fescape.png", "assets/nested/ok.png"])
async def test_import_rejects_unsafe_paths(app_env, source_db, public_dns, tmp_path, invalid):
    _, client, db = app_env
    paper, _ = await populate_paper(source_db)
    exported = await export_paper_bundle(source_db, paper.id, tmp_path / "export", contributor=LOGIN)
    await client.patch("/api/settings", json={"community_source_url": SOURCE_URL})

    def invalid_path(bundle):
        bundle["blocks"][0]["dom_attrs"]["visual_asset"] = invalid

    with respx.mock(assert_all_called=False) as routes:
        item, _ = mock_edition(routes, exported, tmp_path / "export", mutate=invalid_path)
        mock_catalog(routes, item)
        response = await client.post("/api/community/import", json={"slug": item["slug"]})
        assert response.status_code == 502 and "asset path" in response.text
        assert await db.count_papers() == 0
        assert not list((db.asset_data_dir / "papers").iterdir())


async def test_notes_import_large_body_annotations_and_idempotency(app_env):
    _, client, db = app_env
    paper, _ = await populate_paper(db)
    original, _ = await add_private_data(db, paper.id)
    backup = {
        "schema_version": 1,
        "paper_states": [
            {"canonical_key": paper.canonical_key, "reading_status": "read", "reading_progress": 0.95,
             "starred": False, "user_rating": 3.5, "last_scroll_anchor": "b_0001"},
            {"canonical_key": "arxiv:2504.10001", "reading_progress": 0.8},
        ],
        "annotations": [
            {**original.model_dump(), "paper_id": paper.canonical_key},
            {"id": "public-note", "paper_id": paper.canonical_key, "block_id": "b_0001",
             "target_lang": "en", "start_offset": 1, "end_offset": 2, "note_md": "x" * (2 * 1024 * 1024 + 512)},
        ],
    }
    imported = await client.post("/api/library/import-notes", json=backup)
    assert imported.status_code == 200, imported.text
    assert imported.json() == {
        "matched_papers": 1, "missing_papers": 1, "updated_papers": 1,
        "imported_annotations": 1, "skipped_annotations": 1,
    }
    detail = await db.get_paper(paper.id)
    assert detail.starred and detail.user_rating == 3.5 and detail.reading_progress == 0.95
    repeated = await client.post("/api/library/import-notes", json=backup)
    assert repeated.json()["imported_annotations"] == 0
    assert len(await db.list_annotations(paper.id)) == 2
    over = b" " * (10 * 1024 * 1024 + 1)
    assert (await client.post("/api/library/import-notes", content=over)).status_code == 413
    assert (await client.post("/api/community/check", content=over)).status_code == 413


@pytest.mark.parametrize("updated_at", [None, "2026-01-01T00:00:00Z"])
async def test_notes_undated_or_stale_backup_preserves_local_state_and_imports_annotations(app_env, updated_at):
    _, client, db = app_env
    paper, _ = await populate_paper(db)
    async with db.write_tx() as conn:
        await conn.execute("UPDATE papers SET last_opened_at = ? WHERE id = ?", ("2026-01-02T00:00:00Z", paper.id))
    before = await db.get_paper(paper.id)
    state = {
        "canonical_key": paper.canonical_key, "reading_status": "archived", "reading_progress": 1.0,
        "last_scroll_anchor": "remote-anchor", "user_rating": 5.0,
    }
    if updated_at is not None:
        state["updated_at"] = updated_at
    response = await client.post("/api/library/import-notes", json={
        "paper_states": [state],
        "annotations": [{
            "id": "remote-note", "paper_id": paper.canonical_key, "block_id": "b_0001",
            "target_lang": "en", "start_offset": 0, "end_offset": 1, "note_md": "Keep imported notes",
        }],
    })
    assert response.status_code == 200
    assert response.json()["updated_papers"] == 0
    assert response.json()["imported_annotations"] == 1
    assert await db.get_paper(paper.id) == before


@pytest.mark.parametrize(("status", "progress"), [("unread", 0.0), ("reading", 0.4)])
async def test_notes_newer_incomplete_backup_cannot_regress_local_values(app_env, status, progress):
    _, client, db = app_env
    paper, _ = await populate_paper(db)
    async with db.write_tx() as conn:
        await conn.execute("UPDATE papers SET last_opened_at = ? WHERE id = ?", ("2026-01-02T00:00:00Z", paper.id))
    before = await db.get_paper(paper.id)
    response = await client.post("/api/library/import-notes", json={
        "paper_states": [{
            "canonical_key": paper.canonical_key, "updated_at": "2026-01-03T00:00:00Z", "starred": False,
            "reading_progress": progress, "reading_status": status, "user_rating": None, "last_scroll_anchor": None,
        }],
    })
    assert response.status_code == 200
    assert response.json()["updated_papers"] == 0
    assert await db.get_paper(paper.id) == before


async def test_notes_equally_dated_backup_can_promote_local_state(app_env):
    _, client, db = app_env
    paper, _ = await populate_paper(db)
    await db.update_paper(paper.id, reading_status="unread", starred=False, reading_progress=0, user_rating=None)
    stamp = "2026-01-02T00:00:00Z"
    async with db.write_tx() as conn:
        await conn.execute("UPDATE papers SET last_opened_at = ? WHERE id = ?", (stamp, paper.id))
    response = await client.post("/api/library/import-notes", json={
        "paper_states": [{
            "canonical_key": paper.canonical_key, "updated_at": stamp, "reading_status": "read",
            "reading_progress": 0.95, "last_scroll_anchor": "new-anchor", "starred": True, "user_rating": 4.0,
        }],
    })
    assert response.json()["updated_papers"] == 1
    detail = await db.get_paper(paper.id)
    assert detail.reading_status == "read" and detail.reading_progress == 0.95
    assert detail.starred and detail.user_rating == 4.0 and detail.last_scroll_anchor == "new-anchor"


async def test_github_device_flow_and_token_mode(app_env, public_dns, monkeypatch):
    app, client, db = app_env
    monkeypatch.setenv("PAPERFLOW_GITHUB_OAUTH_CLIENT_ID", "unit-test-client")
    current = 100.0
    monkeypatch.setattr(github_auth, "time", type("Clock", (), {
        "monotonic": lambda: current, "time": lambda: 1_800_000_000 + current,
    }))
    start_url = "https://github.com/login/device/code"
    token = "gho_offline_test_token_1234"
    refresh_token = "ghr_offline_test_token_1234"
    with respx.mock as routes:
        start = routes.post(start_url).mock(return_value=httpx.Response(200, json={
            "device_code": "remote-secret-code", "user_code": "AAAA-BBBB", "verification_uri": "https://github.com/login/device",
            "expires_in": 600, "interval": 5,
        }))
        poll = routes.post(GITHUB_TOKEN_URL).mock(side_effect=[
            httpx.Response(200, json={"error": "authorization_pending"}),
            httpx.Response(200, json={"error": "slow_down"}),
            httpx.Response(200, json={
                "access_token": token, "scope": "read:user", "token_type": "bearer", "expires_in": 28_800,
                "refresh_token": refresh_token, "refresh_token_expires_in": 15_811_200,
            }),
        ])
        user = routes.get("https://api.github.com/user").mock(return_value=httpx.Response(200, json={
            "login": LOGIN, "avatar_url": "https://avatars.githubusercontent.com/u/1",
        }))
        assert not (await client.get("/api/community/github/status")).json()["connected"]
        response = await client.post("/api/community/github/device-start")
        assert response.status_code == 200 and b"remote-secret-code" not in response.content
        assert start.calls.last.request.content == b"client_id=unit-test-client&scope=read%3Auser"
        body = {"device_code": response.json()["device_code"]}
        assert (await client.post("/api/community/github/device-poll", json=body)).json()["status"] == "authorization_pending"
        assert not poll.called
        current += 5
        assert (await client.post("/api/community/github/device-poll", json=body)).json()["status"] == "authorization_pending"
        current += 5
        slowed = (await client.post("/api/community/github/device-poll", json=body)).json()
        assert slowed["status"] == "slow_down" and slowed["interval"] == 10
        current += 10
        connected = await client.post("/api/community/github/device-poll", json=body)
        assert connected.json()["status"] == "connected" and token not in connected.text
        assert user.calls.last.request.headers["Authorization"] == f"Bearer {token}"
        assert poll.call_count == 3
    token_path = db.asset_data_dir / ".github_token"
    assert stat.S_IMODE(token_path.stat().st_mode) == 0o600
    stored = app.state.community_github.credential()
    assert stored.login == LOGIN and stored.refresh_token.get_secret_value() == refresh_token
    assert stored.expires_at == 1_800_000_000 + current + 28_800
    assert stored.refresh_token_expires_at == 1_800_000_000 + current + 15_811_200
    status = await client.get("/api/community/github/status")
    assert status.json()["login"] == LOGIN
    assert token not in status.text and refresh_token not in status.text and refresh_token not in connected.text
    assert not (await client.delete("/api/community/github/disconnect")).json()["connected"]
    assert not token_path.exists()


async def test_github_loads_legacy_credential(tmp_path):
    path = tmp_path / ".github_token"
    path.write_text(json.dumps({"token": "gho_legacy_offline_token", "login": LOGIN}), encoding="utf-8")
    path.chmod(0o600)
    auth = github_auth.GitHubAuth(tmp_path)
    with respx.mock:
        credential = await auth.valid_credential()
    assert auth.status().connected and credential.login == LOGIN
    assert credential.refresh_token is credential.expires_at is credential.refresh_token_expires_at is None


async def test_github_refresh_rotates_before_expiry_and_reuses_new_token(tmp_path, public_dns, monkeypatch):
    monkeypatch.setenv("PAPERFLOW_GITHUB_OAUTH_CLIENT_ID", "unit-test-client")
    now = 1_800_000_000.0
    monkeypatch.setattr(github_auth, "time", type("Clock", (), {"time": lambda: now}))
    auth = github_auth.GitHubAuth(tmp_path)
    original = github_auth.Credential(
        token="gho_original_offline_token", login=LOGIN, avatar_url="https://avatars.githubusercontent.com/u/1",
        expires_at=now + 300, refresh_token="ghr_original_offline_token", refresh_token_expires_at=now + 10_000,
    )
    auth._save(original)
    refresh_tokens = iter(["ghr_original_offline_token", "ghr_rotated_offline_token_1"])
    rotations = iter([1, 2])

    async def exchange(request):
        assert request.headers["accept"] == "application/json"
        assert request.content.decode() == (
            f"client_id=unit-test-client&grant_type=refresh_token&refresh_token={next(refresh_tokens)}"
        )
        await asyncio.sleep(0)
        rotation = next(rotations)
        return httpx.Response(200, json={
            "access_token": f"gho_rotated_offline_token_{rotation}", "expires_in": 28_800,
            "refresh_token": f"ghr_rotated_offline_token_{rotation}", "refresh_token_expires_in": 15_811_200,
        })

    with respx.mock as routes:
        refresh = routes.post(GITHUB_TOKEN_URL).mock(side_effect=exchange)
        assert await auth.valid_credential() == original and not refresh.called
        now += 240
        first, concurrent = await asyncio.gather(auth.valid_credential(), auth.valid_credential())
        assert refresh.call_count == 1
        assert first == concurrent == auth.credential()
        assert first.login == LOGIN and first.avatar_url == original.avatar_url
        assert first.expires_at == now + 28_800 and first.refresh_token_expires_at == now + 15_811_200
        assert stat.S_IMODE((tmp_path / ".github_token").stat().st_mode) == 0o600
        await auth.invalidate(expected_token=original.token.get_secret_value())
        assert auth.credential() == first
        now = first.expires_at
        assert auth.status().connected
        second, concurrent = await asyncio.gather(auth.refresh(force=True), auth.refresh(force=True))
        assert second == concurrent == auth.credential()
        assert refresh.call_count == 2
        assert second.refresh_token.get_secret_value() == "ghr_rotated_offline_token_2"


@pytest.mark.parametrize("failure", [
    httpx.Response(401), httpx.Response(200, json={"error": "bad_refresh_token"}),
    httpx.Response(400, json={"error": "invalid_grant"}), httpx.Response(401, json={"error": "access_denied"}),
    httpx.Response(401, json={"message": "Bad credentials"}),
], ids=["bare-401", "bad-refresh-token", "invalid-grant", "access-denied", "bad-credentials-401"])
async def test_github_refresh_clears_definitively_rejected_credential(tmp_path, public_dns, monkeypatch, failure):
    monkeypatch.setenv("PAPERFLOW_GITHUB_OAUTH_CLIENT_ID", "unit-test-client")
    auth = github_auth.GitHubAuth(tmp_path)
    auth._save(github_auth.Credential(
        token="gho_expired_offline_token", login=LOGIN, expires_at=0, refresh_token="ghr_expired_offline_token",
    ))
    with respx.mock as routes:
        routes.post(GITHUB_TOKEN_URL).mock(return_value=failure)
        assert await auth.valid_credential() is None
    assert not (tmp_path / ".github_token").exists()


@pytest.mark.parametrize("failure", [
    httpx.Response(400),
    httpx.Response(401, json={"error": "temporarily_unavailable"}),
    httpx.Response(401, json={"error": "incorrect_client_credentials"}),
    httpx.Response(401, json={"message": "Private upstream response"}),
    httpx.Response(400, json={"error": "new_unknown_error"}),
    httpx.Response(503, text="<html>Private upstream response</html>"),
    httpx.ConnectError("Private upstream response"),
    httpx.Response(200, json={"error": "temporarily_unavailable", "error_description": "Private upstream response"}),
    httpx.Response(200, json={"access_token": "gho_unsafe_scope_token", "scope": "read:user,repo"}),
    httpx.Response(200, json={"access_token": "Private upstream response", "scope": "read:user"}),
    httpx.Response(200, json={"access_token": "gho_offline_test_token", "refresh_token": "Private upstream response"}),
], ids=[
    "bare-400", "transient-401", "incorrect-client", "unknown-401", "unknown-error", "http-503", "network",
    "transient-oauth-error", "scope", "access-token-format", "refresh-token-format",
])
async def test_github_refresh_preserves_credential_on_unusable_response(tmp_path, public_dns, monkeypatch, failure):
    monkeypatch.setenv("PAPERFLOW_GITHUB_OAUTH_CLIENT_ID", "unit-test-client")
    auth = github_auth.GitHubAuth(tmp_path)
    original = github_auth.Credential(
        token="gho_current_offline_token", login=LOGIN,
        expires_at=github_auth.time.time() + 300, refresh_token="ghr_current_offline_token",
    )
    auth._save(original)
    with respx.mock as routes:
        routes.post(GITHUB_TOKEN_URL).mock(side_effect=[failure])
        with pytest.raises(github_auth.GitHubAuthError) as err:
            await auth.refresh(force=True)
    assert "Private upstream response" not in str(err.value)
    assert auth.credential() == original


async def test_github_refresh_saves_rotation_after_the_waiter_is_cancelled(tmp_path, public_dns, monkeypatch):
    monkeypatch.setenv("PAPERFLOW_GITHUB_OAUTH_CLIENT_ID", "unit-test-client")
    auth = github_auth.GitHubAuth(tmp_path)
    auth._save(github_auth.Credential(
        token="gho_expired_offline_token", login=LOGIN, expires_at=0, refresh_token="ghr_current_offline_token",
    ))
    exchanging = asyncio.Event()
    finish_exchange = asyncio.Event()

    async def exchange(request):
        assert b"refresh_token=ghr_current_offline_token" in request.content
        exchanging.set()
        await finish_exchange.wait()
        return httpx.Response(200, json={
            "access_token": "gho_rotated_offline_token", "refresh_token": "ghr_rotated_offline_token",
            "scope": None, "expires_in": 28_800,
        })

    with respx.mock as routes:
        refresh = routes.post(GITHUB_TOKEN_URL).mock(side_effect=exchange)
        pending = asyncio.create_task(auth.valid_credential())
        await asyncio.wait_for(exchanging.wait(), timeout=2)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        next_call = asyncio.create_task(auth.valid_credential())
        finish_exchange.set()
        updated = await asyncio.wait_for(next_call, timeout=2)
    assert updated == auth.credential()
    assert updated.refresh_token.get_secret_value() == "ghr_rotated_offline_token"
    assert refresh.call_count == 1


async def test_forced_github_refresh_uses_newer_refresh_token_if_its_access_token_expired(tmp_path, public_dns, monkeypatch):
    monkeypatch.setenv("PAPERFLOW_GITHUB_OAUTH_CLIENT_ID", "unit-test-client")
    auth = github_auth.GitHubAuth(tmp_path)
    auth._save(github_auth.Credential(
        token="gho_newer_offline_token", login=LOGIN, expires_at=0, refresh_token="ghr_newer_offline_token",
    ))

    def exchange(request):
        assert b"refresh_token=ghr_newer_offline_token" in request.content
        return httpx.Response(200, json={"access_token": "gho_rotated_offline_token"})

    with respx.mock as routes:
        routes.post(GITHUB_TOKEN_URL).mock(side_effect=exchange)
        updated = await auth.refresh(force=True, expected_token="gho_replaced_offline_token")
    assert updated == auth.credential()
    assert updated.token.get_secret_value() == "gho_rotated_offline_token"


async def test_attributed_share_without_a_github_credential_is_distinct_from_expiry(app_env, monkeypatch):
    _, client, db = app_env
    paper, _ = await populate_paper(db)
    monkeypatch.setattr(config, "OFFICIAL_COMMUNITY_GATEWAY_URL", GATEWAY)
    await client.patch("/api/settings", json={"community_gateway_url": GATEWAY})
    shared = await client.post(f"/api/papers/{paper.id}/community-share")
    assert shared.status_code == 401
    assert shared.json()["detail"] == "未连接 GitHub"


def test_equivalent_official_gateway_url_does_not_require_consent():
    gateway = "https://PAPERFLOW-api.nowlab.app:443"
    assert check_gateway(f"{gateway}/", allow_custom_gateway=False) == gateway


@pytest.mark.parametrize("refresh_token", [None, "ghr_expired_offline_token"])
async def test_community_share_rejects_expired_credential_before_upload(app_env, monkeypatch, refresh_token):
    app, client, db = app_env
    paper, _ = await populate_paper(db)
    monkeypatch.setattr(config, "OFFICIAL_COMMUNITY_GATEWAY_URL", GATEWAY)
    monkeypatch.setenv("PAPERFLOW_GITHUB_OAUTH_CLIENT_ID", "unit-test-client")
    await client.patch("/api/settings", json={"community_gateway_url": GATEWAY})
    app.state.community_github._save(github_auth.Credential(
        token="gho_expired_offline_token", login=LOGIN, expires_at=0,
        refresh_token=refresh_token, refresh_token_expires_at=0 if refresh_token else None,
    ))
    with respx.mock:
        status = await client.get("/api/community/github/status")
        shared = await client.post(f"/api/papers/{paper.id}/community-share")
    assert status.json() == {"connected": False, "login": None, "avatar_url": None, "oauth_configured": True}
    assert shared.status_code == 401
    assert shared.json()["detail"] == "GitHub 授权已过期，请重新连接 GitHub"


def share_events(response):
    assert response.status_code == 200
    assert response.headers["content-type"].split(";")[0] == "text/event-stream"
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    assert response.text.endswith("\n\n")
    frames = response.text.removesuffix("\n\n").split("\n\n")
    assert all(frame.startswith("data: ") for frame in frames)
    return [json.loads(frame.removeprefix("data: ")) for frame in frames]


@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
@pytest.mark.parametrize(("catalog_state", "version", "rejected"), [
    ("same", "v10", "社区书库已收录该版本，无需重复提交"),
    ("downgrade", "v11", "社区书库已有更新版本 v11，无需提交旧版本"),
    ("downgrade", 11, "社区书库已有更新版本 v11，无需提交旧版本"),
    ("new", None, None),
    ("upgrade", "v2", None),
    ("unreachable", None, None),
    ("unconfigured", None, None),
])
async def test_share_checks_catalog_version_before_submission(
    app_env, public_dns, monkeypatch, stream, catalog_state, version, rejected,
):
    _, client, db = app_env
    paper, _ = await populate_paper(db)
    settings = {} if catalog_state == "unconfigured" else {"community_source_url": SOURCE_URL}
    if rejected is None:
        monkeypatch.setattr(config, "OFFICIAL_COMMUNITY_GATEWAY_URL", GATEWAY)
        settings["community_gateway_url"] = GATEWAY
    assert (await client.patch("/api/settings", json=settings)).status_code == 200

    slug = canonical_slug(paper.canonical_key)
    revision = "abc123456789"
    result = ShareResult(
        pr_number=42, pr_url="https://github.com/owner/paperflow-library/pull/42",
        branch=f"submit/{slug}-{revision}", slug=slug, revision=revision,
    )
    submit = AsyncMock(return_value=result)
    monkeypatch.setattr(community_routes, "share_paper", submit)

    with respx.mock as routes:
        if catalog_state == "unreachable":
            routes.get(f"{SOURCE_URL}/catalog.json").mock(return_value=httpx.Response(503))
        elif version is not None:
            mock_catalog(routes, {
                "canonical_key": paper.canonical_key, "slug": slug, "arxiv_version": version,
                "revision": revision, "contributor": LOGIN, "title": "Published edition",
            })
        elif catalog_state == "new":
            mock_catalog(routes)
        shared = await client.post(
            f"/api/papers/{paper.id}/community-share", headers=SSE_HEADERS if stream else {}, json={"anonymous": True},
        )
        preview = await client.post(f"/api/papers/{paper.id}/community-preview")

    assert preview.status_code == 200
    assert preview.json()["eligible"] is True
    assert preview.json()["version_action"] == (catalog_state if version is not None else "new")
    assert preview.json()["existing_community_version"] == version
    if rejected is not None:
        submit.assert_not_awaited()
        assert shared.status_code == 409
        assert shared.json() == {"eligible": False, "reason": rejected, "detail": rejected}
    else:
        submit.assert_awaited_once()
        assert shared.status_code == 200
        if stream:
            assert share_events(shared) == [{"type": "done", "result": result.model_dump()}]
        else:
            assert shared.json() == result.model_dump()


@pytest.mark.parametrize(("failure", "status", "detail"), [
    ("database", 500, "提交失败，请重试"),
    ("corrupt-pdf", 502, "Invalid community PDF"),
])
async def test_share_emits_terminal_export_error(app_env, monkeypatch, caplog, failure, status, detail):
    _, client, db = app_env
    paper, directory = await populate_paper(db)
    monkeypatch.setattr(config, "OFFICIAL_COMMUNITY_GATEWAY_URL", GATEWAY)
    await client.patch("/api/settings", json={"community_gateway_url": GATEWAY})

    async def fail_export(*args, **kwargs):
        raise sqlite3.OperationalError("test database failure")

    if failure == "database":
        monkeypatch.setattr(community_sharing, "export_paper_bundle", fail_export)
    else:
        (directory / "origin.pdf").write_bytes(b"%PDF-1.7\ncorrupt")

    with respx.mock:
        response = await client.post(
            f"/api/papers/{paper.id}/community-share", headers=SSE_HEADERS, json={"anonymous": True},
        )
    progress, error = share_events(response)
    assert (progress["type"], progress["phase"], progress["progress"]) == ("progress", "export", 0.08)
    assert error == {"type": "error", "status": status, "detail": detail}
    assert "test database failure" not in response.text
    if failure == "database":
        assert any(record.exc_info and record.exc_info[0] is sqlite3.OperationalError for record in caplog.records)


async def test_upload_progress_counts_chunks_and_throttles_an_async_callback(tmp_path, monkeypatch):
    path = tmp_path / "bundle.json"
    chunk_size = 256 * 1024
    payload = b"x" * (2 * chunk_size + 1)
    path.write_bytes(payload)
    spec = BundleFile(
        path=path.name, content_type="application/json", size=len(payload), sha256=hashlib.sha256(payload).hexdigest(),
    )
    events = []
    now = 0.0
    monkeypatch.setattr(community_sharing, "monotonic", lambda: now)

    async def on_progress(event):
        await asyncio.sleep(0)
        events.append(event)

    progress = community_sharing._UploadProgress(on_progress, [spec])
    await progress.emit()
    chunks = community_sharing._file_chunks(path, progress)
    now = 0.05
    assert len(await anext(chunks)) == chunk_size and len(events) == 1
    now = 0.12
    assert len(await anext(chunks)) == chunk_size and len(events) == 2
    now = 0.13
    assert await anext(chunks) == b"x" and len(events) == 2
    with pytest.raises(StopAsyncIteration):
        await anext(chunks)
    await progress.file_uploaded()
    assert [(e["uploaded_bytes"], e["uploaded_files"]) for e in events] == [
        (0, 0), (len(payload) - 1, 0), (len(payload), 1),
    ]


async def test_early_upload_failure_cancels_siblings(source_db, public_dns, monkeypatch):
    paper, _ = await populate_paper(source_db)
    monkeypatch.setattr(config, "OFFICIAL_COMMUNITY_GATEWAY_URL", GATEWAY)
    credential = github_auth.Credential(token="gho_mocked_local_token", login=LOGIN)
    upload_root = "https://bucket.example.net"
    failed_path = "bundle.json"
    sibling_paths = set()
    started = set()
    cancelled = set()
    all_started = asyncio.Event()
    progress = []

    def presign(request):
        files = json.loads(request.content)["files"]
        sibling_paths.update(file["path"] for file in files if file["path"] != failed_path)
        return httpx.Response(200, json={
            "staging_id": f"{LOGIN}/ba56e88a-b72a-4fa1-91e3-8133a63d8305",
            "github_login": LOGIN,
            "uploads": [{
                "path": file["path"],
                "url": f"{upload_root}/{file['path']}",
                "headers": {
                    "Content-Type": file["content_type"],
                    "Content-Length": str(file["size"]),
                    "x-amz-checksum-sha256": base64.b64encode(bytes.fromhex(file["sha256"])).decode("ascii"),
                },
            } for file in files],
        })

    async def put(request):
        path = request.url.path.removeprefix("/")
        if path == failed_path:
            await all_started.wait()
            return httpx.Response(403)
        started.add(path)
        if started == sibling_paths:
            all_started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            await asyncio.sleep(0)
            cancelled.add(path)
            raise

    with respx.mock as routes:
        routes.post(f"{GATEWAY}/api/submit/presign").mock(side_effect=presign)
        routes.put(url__regex=re.compile(r"^https://bucket\.example\.net/")).mock(side_effect=put)
        async with asyncio.timeout(5):
            with pytest.raises(CommunityError, match="Community upload returned HTTP 403"):
                await share_paper(source_db, paper.id, GATEWAY, credential, on_progress=progress.append)

    assert cancelled == started == sibling_paths and sibling_paths
    assert {event["uploaded_files"] for event in progress if event["phase"] == "upload"} == {0}
    assert "pr" not in {event["phase"] for event in progress}


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
async def test_share_sends_progress_before_export_finishes_and_cancels_on_disconnect(
    app_env, monkeypatch, spec_version,
):
    app, client, db = app_env
    paper, _ = await populate_paper(db)
    monkeypatch.setattr(config, "OFFICIAL_COMMUNITY_GATEWAY_URL", GATEWAY)
    await client.patch("/api/settings", json={"community_gateway_url": GATEWAY})
    path = f"/api/papers/{paper.id}/community-share"
    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": spec_version},
        "http_version": "1.1", "method": "POST", "scheme": "http", "path": path,
        "query_string": b"", "server": ("localhost", 80), "client": ("127.0.0.1", 1234),
        "headers": [
            (b"host", b"localhost"), (b"content-type", b"application/json"),
            (b"accept", b"text/event-stream"), (b"x-pf-token", TOKEN_HEADER["X-PF-Token"].encode()),
        ],
    }
    request_body = b'{"anonymous": true}'
    disconnect = asyncio.Event()
    received_progress = asyncio.Event()
    export_started = asyncio.Event()
    export_cancelled = asyncio.Event()
    directories = []
    frames = []

    async def receive():
        nonlocal request_body
        if request_body:
            body, request_body = request_body, b""
            return {"type": "http.request", "body": body, "more_body": False}
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.start":
            assert message["status"] == 200
        elif message["body"]:
            frames.append(json.loads(message["body"].decode().removeprefix("data: ")))
            received_progress.set()

    async def blocked_export(db, paper_id, output, *, contributor):
        directories.append(output)
        export_started.set()
        try:
            await asyncio.Future()
        finally:
            await asyncio.sleep(0)
            assert output.is_dir()
            export_cancelled.set()

    monkeypatch.setattr(community_sharing, "export_paper_bundle", blocked_export)
    request = asyncio.create_task(app(scope, receive, send))
    try:
        async with asyncio.timeout(5):
            await export_started.wait()
            await received_progress.wait()
            assert frames == [{
                "type": "progress", "phase": "export", "label": "正在打包正文、图表与 PDF…", "progress": 0.08,
            }]
    finally:
        disconnect.set()
        await asyncio.wait_for(request, timeout=5)
    assert export_cancelled.is_set()
    assert directories and all(not directory.exists() for directory in directories)
    assert len(frames) == 1
    assert (await db.get_paper(paper.id)).community_pr_url is None


@pytest.mark.parametrize(("custom", "reject_at", "stream"), [
    (False, None, False), (True, None, False), (False, "presign", False), (False, "pr", False),
    (False, "concurrent-refresh", False), (False, "anonymous", False), (True, "anonymous", False),
    (False, None, True), (False, "presign", True), (True, "anonymous", True),
])
async def test_community_share_upload_contract(app_env, public_dns, monkeypatch, custom, reject_at, stream):
    app, client, db = app_env
    paper, _ = await populate_paper(db)
    await add_private_data(db, paper.id)
    token = "gho_mocked_local_token"
    new_token = "gho_refreshed_offline_token"
    credential = github_auth.Credential(
        token=token, login=LOGIN, refresh_token="ghr_mocked_local_token" if reject_at in {"presign", "pr"} else None,
    )
    anonymous = reject_at == "anonymous"
    if anonymous:
        reject_at = None
        def unexpected_credential():
            pytest.fail("Anonymous submission must not read the GitHub credential")
        monkeypatch.setattr(app.state.community_github, "credential", unexpected_credential)
    else:
        app.state.community_github._save(credential)
    monkeypatch.setenv("PAPERFLOW_GITHUB_OAUTH_CLIENT_ID", "unit-test-client")
    monkeypatch.setattr(config, "OFFICIAL_COMMUNITY_GATEWAY_URL", "https://official.example.org" if custom else GATEWAY)
    await client.patch("/api/settings", json={"community_gateway_url": GATEWAY, "community_source_url": SOURCE_URL})
    upload_root = "https://bucket.example.net/s3"
    uploader = None if anonymous else LOGIN
    staged = f"{uploader or '_anon'}/ba56e88a-b72a-4fa1-91e3-8133a63d8305"
    challenge = f"1800000300.12.{'a' * 32}.{'b' * 64}"
    submission_token = f"1800000900.{'c' * 64}"
    uploaded = {}
    expected_files = {}
    submission_clients = set()
    fetch = security.safe_fetch

    async def track_submission_client(url, **kwargs):
        if url.startswith((GATEWAY, upload_root)):
            outbound = kwargs["client"]
            assert not outbound.is_closed
            assert not kwargs.get("allow_private", False)
            assert kwargs.get("https_only") is True and kwargs["max_redirects"] == 0
            assert outbound._trust_env is True
            submission_clients.add(outbound)
        return await fetch(url, **kwargs)

    monkeypatch.setattr(security, "safe_fetch", track_submission_client)

    def issue_challenge(request):
        assert "authorization" not in request.headers
        return httpx.Response(
            200, json={"challenge": challenge, "difficulty": 12, "expires_in": 300},
            headers={"Set-Cookie": "challenge=offline-cookie; Path=/"},
        )

    def presign(request):
        assert "cookie" not in request.headers
        auth_header = request.headers.get("authorization")
        if auth_header == f"Bearer {token}" and reject_at in {"presign", "concurrent-refresh"}:
            if reject_at == "concurrent-refresh":
                app.state.community_github._save(github_auth.Credential(token=new_token, login=LOGIN))
            return httpx.Response(401, text="<html>Rejected</html>")
        body = json.loads(request.content)
        if anonymous:
            assert auth_header is None
            proof = body["pow"]
            assert proof["challenge"] == challenge
            assert hashlib.sha256(f"{challenge}:{proof['solution']}".encode()).hexdigest().startswith("000")
        else:
            assert auth_header in {f"Bearer {token}", f"Bearer {new_token}"} and "pow" not in body
        assert body["canonical_key"] == paper.canonical_key and body["slug"] == "arxiv_2501.12948"
        expected_files.update({file["path"]: file for file in body["files"]})
        return httpx.Response(200, headers={"Set-Cookie": "presign=offline-cookie; Path=/"}, json={
            "staging_id": staged, "github_login": uploader,
            **({"submission_token": submission_token} if anonymous else {}),
            "uploads": [{
                "path": path, "url": f"{upload_root}/{path}?X-Amz-Signature=signed",
                "headers": {
                    "x-amz-checksum-sha256": base64.b64encode(bytes.fromhex(file["sha256"])).decode("ascii"),
                    "Content-Type": file["content_type"],
                    "Content-Length": str(file["size"]),
                },
            } for path, file in expected_files.items()],
        })

    def put(request):
        path = request.url.path.removeprefix("/s3/")
        file = expected_files[path]
        assert "authorization" not in request.headers
        assert "cookie" not in request.headers
        expected_b64 = base64.b64encode(bytes.fromhex(file["sha256"])).decode("ascii")
        actual_b64 = base64.b64encode(hashlib.sha256(request.content).digest()).decode("ascii")
        assert request.headers["x-amz-checksum-sha256"] == expected_b64 == actual_b64
        assert int(request.headers["content-length"]) == file["size"] == len(request.content)
        assert request.headers["content-type"] == file["content_type"]
        uploaded[path] = request.content
        return httpx.Response(200)

    def create_pr(request):
        assert "cookie" not in request.headers
        auth_header = request.headers.get("authorization")
        if anonymous:
            assert auth_header is None and request.headers["x-submission-token"] == submission_token
        else:
            assert auth_header in {f"Bearer {token}", f"Bearer {new_token}"}
        body = json.loads(request.content)
        manifest = body["manifest"]
        assert body["staging_id"] == manifest["staging_id"] == staged
        assert {entry["path"] for entry in manifest["files"]} == uploaded.keys() == expected_files.keys()
        assert manifest["translatable_blocks"] == 1 and b"PRIVATE" not in uploaded["bundle.json"]
        assert manifest["contributor"]["github_login"] == json.loads(uploaded["bundle.json"])["contributor"]["github_login"] == uploader
        if auth_header == f"Bearer {token}" and reject_at == "pr":
            return httpx.Response(401)
        return httpx.Response(201, json={
            "pr_number": 42, "pr_url": "https://github.com/owner/paperflow-library/pull/42",
            "branch": f"submit/{manifest['slug']}-{manifest['revision']}",
        })

    with respx.mock(assert_all_called=False) as routes:
        mock_catalog(routes, {
            "canonical_key": paper.canonical_key, "slug": "arxiv_2501.12948",
            "arxiv_version": "v2", "revision": "abc123456789", "contributor": {"github_login": LOGIN}, "title": "Previous",
        })
        challenge_route = routes.get(f"{GATEWAY}/api/submit/challenge").mock(side_effect=issue_challenge)
        presign_route = routes.post(f"{GATEWAY}/api/submit/presign").mock(side_effect=presign)
        put_route = routes.put(url__regex=re.compile(r"^https://bucket\.example\.net/s3/")).mock(side_effect=put)
        pr_route = routes.post(f"{GATEWAY}/api/submit/pr").mock(side_effect=create_pr)
        refresh = routes.post(GITHUB_TOKEN_URL).mock(return_value=httpx.Response(200, json={
            "access_token": new_token, "refresh_token": "ghr_rotated_offline_token", "scope": "",
        }))
        preview = await client.post(f"/api/papers/{paper.id}/community-preview")
        assert preview.json()["version_action"] == "upgrade"
        assert preview.json()["stripped_private_counts"] == {"annotations": 1, "chats": 1}
        if custom:
            guarded = await client.post(
                f"/api/papers/{paper.id}/community-share",
                headers=SSE_HEADERS if stream else {}, json={"anonymous": anonymous},
            )
            assert guarded.status_code == 403 and not challenge_route.called and not presign_route.called
            assert guarded.json()["code"] == "custom_gateway_approval_required"
        shared = await client.post(
            f"/api/papers/{paper.id}/community-share",
            headers=SSE_HEADERS if stream else {}, json={"allow_custom_gateway": custom, "anonymous": anonymous},
        )
        assert shared.status_code == 200, shared.text
        if stream:
            *progress, done = share_events(shared)
            assert all(event["type"] == "progress" for event in progress)
            start = [
                ("export", "正在打包正文、图表与 PDF…", 0.08),
                ("export", "打包完成，准备上传…", 0.24),
                ("presign", "正在申请上传通道…", 0.28),
            ] * (2 if reject_at else 1)
            assert [(e["phase"], e["label"], e["progress"]) for e in progress[:len(start)]] == start
            assert progress[-1] == {"type": "progress", "phase": "pr", "label": "正在创建社区审核 PR…", "progress": 0.96}
            upload_events = progress[len(start):-1]
            total_files = len(expected_files)
            total_bytes = sum(file["size"] for file in expected_files.values())
            assert {event["phase"] for event in upload_events} == {"upload"}
            assert {event["total_files"] for event in upload_events} == {total_files}
            assert {event["total_bytes"] for event in upload_events} == {total_bytes}
            file_counts = [event["uploaded_files"] for event in upload_events]
            byte_counts = [event["uploaded_bytes"] for event in upload_events]
            assert file_counts == sorted(file_counts) and set(file_counts) == set(range(total_files + 1))
            assert byte_counts == sorted(byte_counts) and (byte_counts[0], byte_counts[-1]) == (0, total_bytes)
            assert [event["progress"] for event in upload_events] == pytest.approx([
                0.30 + 0.62 * size / total_bytes for size in byte_counts
            ])
            manifest = json.loads(pr_route.calls.last.request.content)["manifest"]
            assert done == {"type": "done", "result": {
                **pr_route.calls.last.response.json(), "slug": manifest["slug"], "revision": manifest["revision"],
            }}
            result = done["result"]
        else:
            result = shared.json()
        assert result["pr_number"] == 42 and len(result["revision"]) == 12 and token not in shared.text
        assert (await db.get_paper(paper.id)).community_pr_url == result["pr_url"]
        assert challenge_route.call_count == int(anonymous)
        assert refresh.call_count == int(reject_at in {"presign", "pr"})
        assert presign_route.call_count == (2 if reject_at else 1)
        assert pr_route.call_count == (2 if reject_at == "pr" else 1)
        assert put_route.call_count == pr_route.call_count * len(expected_files)
        assert len(submission_clients) == presign_route.call_count
        assert all(outbound.is_closed for outbound in submission_clients)
        if not anonymous:
            assert pr_route.calls.last.request.headers["authorization"] == f"Bearer {new_token if reject_at else token}"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(("upstream_status", "error", "expected_status", "detail"), [
    (403, "anonymous submissions are disabled", 403, "社区暂未开放匿名分享，请勾选 GitHub 署名后提交"),
    (429, "daily anonymous IP submission limit reached", 429, "当前 IP 今日匿名分享次数已达上限，勾选 GitHub 署名可继续提交"),
    (429, "daily global staging limit reached", 429, "社区今日上传容量已达上限，请明天再试"),
    (409, "challenge already used", 502, "本次匿名分享凭证已失效，请重新提交"),
    (403, "Private upstream response", 502, "Community gateway returned HTTP 403"),
])
async def test_anonymous_gateway_errors_have_safe_messages(
    app_env, public_dns, monkeypatch, upstream_status, error, expected_status, detail, stream,
):
    _, client, db = app_env
    paper, _ = await populate_paper(db)
    monkeypatch.setattr(config, "OFFICIAL_COMMUNITY_GATEWAY_URL", GATEWAY)
    await client.patch("/api/settings", json={"community_gateway_url": GATEWAY})
    with respx.mock(assert_all_called=False) as routes:
        presign = routes.post(f"{GATEWAY}/api/submit/presign").mock(return_value=httpx.Response(upstream_status, json={"error": error}))
        challenge = httpx.Response(200, json={"challenge": f"1800000300.12.{'a' * 32}.{'b' * 64}", "difficulty": 12})
        if error == "anonymous submissions are disabled":
            challenge = httpx.Response(upstream_status, json={"error": error})
        routes.get(f"{GATEWAY}/api/submit/challenge").mock(return_value=challenge)
        result = await client.post(
            f"/api/papers/{paper.id}/community-share", headers=SSE_HEADERS if stream else {}, json={"anonymous": True},
        )
    assert presign.call_count == int(error != "anonymous submissions are disabled")
    if stream:
        *progress, terminal = share_events(result)
        assert [event["phase"] for event in progress] == ["export", "export", "presign"]
        assert terminal == {"type": "error", "status": expected_status, "detail": detail}
    else:
        assert result.status_code == expected_status and result.json() == {"detail": detail}


@pytest.mark.parametrize("difficulty", [11, 25])
async def test_anonymous_share_rejects_pow_outside_supported_difficulty(app_env, public_dns, monkeypatch, difficulty):
    _, client, db = app_env
    paper, _ = await populate_paper(db)
    monkeypatch.setattr(config, "OFFICIAL_COMMUNITY_GATEWAY_URL", GATEWAY)
    await client.patch("/api/settings", json={"community_gateway_url": GATEWAY})
    with respx.mock as routes:
        routes.get(f"{GATEWAY}/api/submit/challenge").mock(return_value=httpx.Response(200, json={
            "challenge": f"1800000300.{difficulty}.{'a' * 32}.{'b' * 64}", "difficulty": difficulty,
        }))
        result = await client.post(f"/api/papers/{paper.id}/community-share", json={"anonymous": True})
    assert result.status_code == 502 and result.json()["detail"] == "社区网关返回了无效的匿名分享挑战"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("refresh_status", [None, 200, 503], ids=["legacy", "retry-401", "refresh-unavailable"])
async def test_community_share_handles_gateway_401(app_env, public_dns, monkeypatch, refresh_status, stream):
    app, client, db = app_env
    paper, _ = await populate_paper(db)
    monkeypatch.setattr(config, "OFFICIAL_COMMUNITY_GATEWAY_URL", GATEWAY)
    monkeypatch.setenv("PAPERFLOW_GITHUB_OAUTH_CLIENT_ID", "unit-test-client")
    await client.patch("/api/settings", json={"community_gateway_url": GATEWAY})
    auth = app.state.community_github
    original = github_auth.Credential(
        token="gho_current_offline_token", login=LOGIN,
        refresh_token="ghr_current_offline_token" if refresh_status else None,
    )
    auth._save(original)
    with respx.mock(assert_all_called=False) as routes:
        presign = routes.post(f"{GATEWAY}/api/submit/presign").mock(return_value=httpx.Response(
            401, text=f"<html>{original.token.get_secret_value()}</html>",
        ))
        refresh = routes.post(GITHUB_TOKEN_URL).mock(return_value=httpx.Response(refresh_status or 500, json={
            "access_token": "gho_rotated_offline_token", "refresh_token": "ghr_rotated_offline_token", "scope": "read:user",
        }))
        shared = await client.post(f"/api/papers/{paper.id}/community-share", headers=SSE_HEADERS if stream else {})
    assert presign.call_count == (2 if refresh_status == 200 else 1)
    assert refresh.call_count == int(refresh_status is not None)
    if refresh_status == 503:
        status, detail = 502, "GitHub authorization returned HTTP 503"
        assert auth.credential() == original
    else:
        status, detail = 401, "GitHub 授权已过期或已失效，请重新连接 GitHub"
        assert not (db.asset_data_dir / ".github_token").exists()
    if stream:
        *progress, terminal = share_events(shared)
        assert [event["phase"] for event in progress] == ["export", "export", "presign"] * presign.call_count
        assert terminal == {"type": "error", "status": status, "detail": detail}
    else:
        assert shared.status_code == status and shared.json() == {"detail": detail}


@pytest.mark.parametrize(("changes", "expected"), [
    ({"title": " \t "}, "title"),
    ({"authors": []}, "authors"),
    ({"authors": ["A. Researcher", " "]}, "authors"),
    ({"one_line_summary": " "}, "summary"),
    ({"tags": ["machine-learning", "基座与架构"]}, "domain tag"),
    ({}, "translated block"),
])
async def test_share_quality_preflight_runs_before_gateway(app_env, public_dns, monkeypatch, changes, expected):
    app, client, db = app_env
    paper, _ = await populate_paper(db)
    if changes:
        await db.update_paper(paper.id, **changes)
    else:
        [block] = await db.list_blocks(paper.id)
        block.draft_zh_html = "<p> &nbsp; </p>"
        block.polished_zh_html = "<math><mi>x</mi></math>"
        await db.replace_paper_blocks(paper.id, [block], preserve_translation_state=True)
        assert (await db.get_paper(paper.id)).translated_blocks == 1

    app.state.community_github._save(github_auth.Credential(token="gho_mocked_local_token", login=LOGIN))
    monkeypatch.setattr(config, "OFFICIAL_COMMUNITY_GATEWAY_URL", GATEWAY)
    await client.patch("/api/settings", json={"community_source_url": SOURCE_URL, "community_gateway_url": GATEWAY})
    with respx.mock(assert_all_called=False) as routes:
        catalog = mock_catalog(routes)
        gateway = routes.post(f"{GATEWAY}/api/submit/presign").mock(return_value=httpx.Response(500))
        preview = await client.post(f"/api/papers/{paper.id}/community-preview")
        assert preview.status_code == 200
        eligibility = preview.json()
        assert eligibility["eligible"] is False and expected in eligibility["reason"]
        rejected = await client.post(f"/api/papers/{paper.id}/community-share")
        assert rejected.status_code == 409
        assert rejected.json() == {"eligible": False, "reason": eligibility["reason"], "detail": eligibility["reason"]}
        assert not catalog.called and not gateway.called


async def test_anonymous_share_skips_pow_if_exported_paper_fails_quality(source_db, public_dns, monkeypatch):
    paper, _ = await populate_paper(source_db)
    await source_db.update_paper(paper.id, one_line_summary="")
    monkeypatch.setattr(config, "OFFICIAL_COMMUNITY_GATEWAY_URL", GATEWAY)
    with respx.mock(assert_all_called=False) as routes:
        challenge = routes.get(f"{GATEWAY}/api/submit/challenge").mock(return_value=httpx.Response(503))
        with pytest.raises(SubmissionIneligible, match="one-line summary"):
            await share_paper(source_db, paper.id, GATEWAY)
        assert not challenge.called


async def test_seed_and_existing_database_migration(source_db, tmp_path):
    paper, _ = await populate_paper(source_db)
    output = tmp_path / "seed"
    assert await seed_export(output, LOGIN, db_path=source_db.db_path, data_dir=source_db.asset_data_dir) == 1
    published = output / "published"
    [item] = json.loads((published / "catalog.json").read_bytes())["papers"]
    slug, revision = item["slug"], item["revision"]
    assert item["published_prefix"] == f"{slug}/{revision}"
    manifest = json.loads((output / "manifests" / slug / "manifest.json").read_bytes())
    assert manifest["revision"] == revision
    for file in manifest["files"]:
        resource = (published / slug / revision / file["path"]).read_bytes()
        assert len(resource) == file["size"] and hashlib.sha256(resource).hexdigest() == file["sha256"]
    assert not (output / "bundles").exists() and not (output / "catalog.json").exists()
    await source_db.close()
    with sqlite3.connect(source_db.db_path) as conn:
        for column in ("source_origin", "community_revision", "community_contributor", "community_pr_url", "models_used_json"):
            conn.execute(f"ALTER TABLE papers DROP COLUMN {column}")
    await source_db.init_db()
    await source_db.init_db()
    migrated = await source_db.get_paper(paper.id)
    assert migrated.source_origin == "local" and migrated.community_revision is None


async def test_chunked_notes_body_limit(app_env):
    _, client, _ = app_env

    async def body():
        for _ in range(11):
            yield b" " * (1024 * 1024)

    response = await client.post("/api/library/import-notes", headers={"content-type": "application/json"}, content=body())
    assert response.status_code == 413


async def test_bad_community_revision_rolls_back_upgrade(app_env, source_db, public_dns, tmp_path):
    _, client, target = app_env
    source, _ = await populate_paper(source_db)
    local, local_dir = await populate_paper(target)
    note, _ = await add_private_data(target, local.id)
    original = (local_dir / "dual.pdf").read_bytes()
    await source_db.update_paper(source.id, title="Corrupted upgrade")
    output = tmp_path / "export"
    export = await export_paper_bundle(source_db, source.id, output, contributor=LOGIN)
    await client.patch("/api/settings", json={"community_source_url": SOURCE_URL})
    with respx.mock(assert_all_called=False) as routes:
        item, bundle = mock_edition(routes, export, output)
        payload = json.loads((output / "bundle.json").read_bytes())
        payload["paper"]["title"] = "Tampered content"
        bundle.mock(return_value=httpx.Response(200, json=payload))
        mock_catalog(routes, item)
        response = await client.post("/api/community/import", json={"slug": item["slug"], "upgrade": True})
        assert response.status_code == 502 and "revision" in response.text
    assert (local_dir / "dual.pdf").read_bytes() == original
    assert (await target.get_paper(local.id)).title != "Tampered content"
    assert await target.list_annotations(local.id) == [note]


async def test_settings_env_defaults_and_overrides(app_env, monkeypatch):
    _, client, _ = app_env
    monkeypatch.setenv("PAPERFLOW_COMMUNITY_SOURCE_URL", SOURCE_URL + "/")
    monkeypatch.setenv("PAPERFLOW_COMMUNITY_GATEWAY_URL", GATEWAY + "/")
    settings = (await client.get("/api/settings")).json()
    assert settings["community_source_url"] == SOURCE_URL
    assert settings["community_gateway_url"] == GATEWAY
    await client.patch("/api/settings", json={"theme": "light"})
    monkeypatch.setenv("PAPERFLOW_COMMUNITY_SOURCE_URL", "https://new-source.example")
    assert (await client.get("/api/settings")).json()["community_source_url"] == "https://new-source.example"
    await client.patch("/api/settings", json={"community_source_url": ""})
    assert (await client.get("/api/settings")).json()["community_source_url"] == ""


@pytest.mark.parametrize(("status", "error", "expected"), [
    (403, "GitHub account is too new", "GitHub 账号注册时间过短，暂不支持署名提交，可取消勾选署名改用匿名分享"),
    (409, "submission branch already exists", "该论文已有正在处理中的提交分支，请稍后再试或前往仓库查看现有 PR"),
    (409, "submission branches already exist", "该论文已有正在处理中的提交分支，请稍后再试或前往仓库查看现有 PR"),
])
def test_gateway_403_too_new_and_409_branch_exists_map_to_chinese(status, error, expected):
    resp = security.SafeFetchResult(
        url=f"{GATEWAY}/api/submit/presign",
        initial_url=f"{GATEWAY}/api/submit/presign",
        status_code=status,
        headers={},
        content_type="application/json",
        content=json.dumps({"error": error}).encode("utf-8"),
    )
    exc = community_sharing._gateway_error(resp, attributed=True)
    assert isinstance(exc, CommunityError)
    assert str(exc) == expected


@pytest.mark.parametrize(("translated_count", "expected_ok"), [
    (8, False),
    (9, True),
    (10, True),
])
async def test_submission_preflight_enforces_90_percent_translation_coverage(
    source_db, translated_count, expected_ok,
):
    paper, _ = await populate_paper(source_db)
    blocks = []
    for idx in range(10):
        zh = f"<p>第 {idx} 段译文</p>" if idx < translated_count else None
        blocks.append(
            PaperBlock(
                paper_id=paper.id,
                block_id=f"b_{idx:04d}",
                order_index=idx,
                translatable=True,
                en_html=f"<p>Paragraph {idx}</p>",
                en_text=f"Paragraph {idx}",
                en_plain=f"Paragraph {idx}",
                draft_zh=f"第 {idx} 段译文" if zh else None,
                draft_zh_html=zh,
                status="draft" if zh else "pending",
            )
        )
    # Non-translatable passthrough blocks must not penalize translation coverage
    for idx in range(5):
        blocks.append(
            PaperBlock(
                paper_id=paper.id,
                block_id=f"b_pt_{idx:04d}",
                order_index=10 + idx,
                kind="passthrough",
                translatable=False,
                en_html="<figure><img src='x.png'/></figure>",
                en_text="",
                en_plain="",
                status="skipped",
            )
        )
    await source_db.replace_paper_blocks(paper.id, blocks, preserve_translation_state=True)
    latest = await source_db.get_paper(paper.id)
    key, reason = await community_sharing.submission_preflight(source_db, latest)
    assert key == paper.canonical_key
    if expected_ok:
        assert reason is None
    else:
        assert reason is not None and "90%" in reason


async def test_export_sanitizes_front_matter_links_and_sets_read_snapshot_busy_timeout(
    source_db, tmp_path,
):
    from backend.community.export import read_snapshot
    from backend.schemas import FrontMatterLink, PaperFrontMatter

    async with read_snapshot(source_db.db_path) as conn:
        [row] = await conn.execute_fetchall("PRAGMA busy_timeout")
        assert row[0] == 10000

    paper, _ = await populate_paper(source_db)
    await source_db.update_paper(
        paper.id,
        front_matter=PaperFrontMatter(
            links=[
                FrontMatterLink(
                    kind="github",
                    label="Code",
                    url="https://github.com/org/repo?utm_source=twitter&token=abc#readme",
                ),
                FrontMatterLink(kind="email", label="Email", url="mailto:author@stanford.edu"),
                FrontMatterLink(kind="email", label="BadEmail", url="mailto:root@localhost"),
                FrontMatterLink(kind="demo", label="Local", url="http://127.0.0.1:8080/demo"),
                FrontMatterLink(kind="other", label="LAN", url="http://intranet.local/doc"),
                FrontMatterLink(kind="other", label="XSS", url="javascript:alert(1)"),
                FrontMatterLink(kind="other", label="File", url="file:///etc/passwd"),
            ]
        ),
    )
    exported = await export_paper_bundle(source_db, paper.id, tmp_path / "export_fm", contributor=LOGIN)
    fm = exported.bundle.paper.front_matter
    assert fm is not None
    assert [(link.kind, link.url) for link in fm.links] == [
        ("github", "https://github.com/org/repo"),
        ("email", "mailto:author@stanford.edu"),
    ]


async def test_community_clients_support_tun_fake_ip_and_https_proxy(
    app_env, monkeypatch,
):
    _, client, _ = app_env

    async def tun_dns(_host, _port):
        return ["198.18.16.46"]

    monkeypatch.setattr(security, "_default_resolve_host", tun_dns)
    monkeypatch.setenv("PAPERFLOW_GITHUB_OAUTH_CLIENT_ID", "unit-test-client")
    await client.patch("/api/settings", json={"community_source_url": SOURCE_URL})

    with respx.mock(assert_all_called=False) as routes:
        routes.get(f"{SOURCE_URL}/catalog.json").mock(
            return_value=httpx.Response(200, json={"schema_version": 1, "papers": []})
        )
        routes.post("https://github.com/login/device/code").mock(
            return_value=httpx.Response(200, json={
                "device_code": "dc",
                "user_code": "AAAA-BBBB",
                "verification_uri": "https://github.com/login/device",
                "expires_in": 600,
                "interval": 5,
            })
        )
        cat = (await client.get("/api/community/catalog")).json()
        assert cat["reachable"] is True
        dev = await client.post("/api/community/github/device-start")
        assert dev.status_code == 200

    # Non-HTTPS public community source is blocked when private mode is disabled
    await client.patch("/api/settings", json={"community_source_url": "http://community.example/published"})
    blocked = (await client.get("/api/community/catalog", params={"refresh": True})).json()
    assert blocked["reachable"] is False and "blocked" in (blocked["error"] or "")

    # Verify community source client honors HTTPS_PROXY
    seen = []

    async def proxy(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            headers = await reader.readuntil(b"\r\n\r\n")
            seen.append(headers.split(b"\r\n", 1)[0])
            writer.write(b"HTTP/1.1 502 ProxyHit\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
        monkeypatch.delenv(key, raising=False)
        monkeypatch.delenv(key.lower(), raising=False)
    server = await asyncio.start_server(proxy, "127.0.0.1", 0)
    monkeypatch.setenv("HTTPS_PROXY", f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}")
    await client.patch("/api/settings", json={"community_source_url": SOURCE_URL})
    async with server:
        proxied = (await client.get("/api/community/catalog", params={"refresh": True})).json()
    assert proxied["reachable"] is False
    assert seen == [b"CONNECT community.example:443 HTTP/1.1"]


async def test_export_strips_internal_brief_organization_reviewed(source_db: Database, tmp_path: Path):
    from backend.schemas import TranslationBrief

    paper, _ = await populate_paper(source_db)
    await source_db.update_paper(
        paper.id,
        brief=TranslationBrief(domain="AI", organization_reviewed=True),
    )
    out = tmp_path / "export_brief"
    await export_paper_bundle(source_db, paper.id, out, contributor=LOGIN)
    raw = json.loads((out / "bundle.json").read_bytes())
    assert "organization_reviewed" not in raw["paper"]["brief"]


async def test_community_preview_reports_dual_pdf_status(app_env):
    app, client, db = app_env
    paper, directory = await populate_paper(db)

    with respx.mock as routes:
        mock_catalog(routes)

        # 1. Ready when dual.pdf exists and is recorded in DB.
        ready = await client.post(f"/api/papers/{paper.id}/community-preview")
        assert ready.status_code == 200 and ready.json()["dual_pdf_status"] == "ready"

        # 2. Missing when dual.pdf is absent but origin.pdf exists and nothing is running.
        (directory / "dual.pdf").unlink()
        await db.update_paper(paper.id, dual_pdf_path=None)
        missing = await client.post(f"/api/papers/{paper.id}/community-preview")
        assert missing.status_code == 200 and missing.json()["dual_pdf_status"] == "missing"

        # 3. Generating when an in-memory auto dual PDF task is active.
        gate = asyncio.Event()
        task = asyncio.create_task(gate.wait())
        app.state.scheduler._auto_dual_pdf_tasks[paper.id] = task
        try:
            generating_auto = await client.post(f"/api/papers/{paper.id}/community-preview")
            assert generating_auto.status_code == 200
            assert generating_auto.json()["dual_pdf_status"] == "generating"
        finally:
            gate.set()
            await task
            app.state.scheduler._auto_dual_pdf_tasks.pop(paper.id, None)

        # 4. Generating when an active fallback_babeldoc job is queued in DB.
        job = await db.create_job(paper.id, job_type="fallback_babeldoc", stage_label="排队生成双语 PDF")
        try:
            generating_job = await client.post(f"/api/papers/{paper.id}/community-preview")
            assert generating_job.status_code == 200
            assert generating_job.json()["dual_pdf_status"] == "generating"
        finally:
            await db.update_job(job.id, status="cancelled", stage="cancelled")

        # 5. Unavailable when neither dual.pdf nor origin.pdf exists.
        (directory / "origin.pdf").unlink()
        await db.update_paper(paper.id, origin_pdf_path=None)
        unavailable = await client.post(f"/api/papers/{paper.id}/community-preview")
        assert unavailable.status_code == 200 and unavailable.json()["dual_pdf_status"] == "unavailable"


async def test_community_preview_avoids_toctou_when_dual_pdf_finishes_mid_request(app_env, monkeypatch):
    from backend.routes import community as community_routes

    app, client, db = app_env
    paper, directory = await populate_paper(db)
    dual_bytes = (directory / "dual.pdf").read_bytes()
    (directory / "dual.pdf").unlink()
    await db.update_paper(paper.id, dual_pdf_path=None)

    orig_catalog_version = community_routes._catalog_version

    async def finish_dual_during_catalog(request, p, key):
        (directory / "dual.pdf").write_bytes(dual_bytes)
        await db.update_paper(p.id, dual_pdf_path=str(directory / "dual.pdf"))
        return await orig_catalog_version(request, p, key)

    monkeypatch.setattr(community_routes, "_catalog_version", finish_dual_during_catalog)
    with respx.mock as routes:
        mock_catalog(routes)
        resp = await client.post(f"/api/papers/{paper.id}/community-preview")
    assert resp.status_code == 200
    assert resp.json()["dual_pdf_status"] == "ready"

