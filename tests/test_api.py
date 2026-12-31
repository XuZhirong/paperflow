"""End-to-end REST & SSE API contract tests using FastAPI TestClient (offline, mocked LLM/sources)."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import signal
import sys
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient

from backend.config import get_paper_assets_dir, get_paper_dir
from backend.db import Database, utc_now_iso
from backend.main import create_app
from backend.schemas import (
    PaperBlock,
    PaperOverview,
    PlaceholderItem,
    QualityReport,
    SSEEvent,
    TranslationBrief,
)
from backend.security import SafeFetchResult
from backend.sources import AcquiredPaperSources, ResolvedInput
from backend.sources.dom_extractor import extract_blocks_and_quality
from backend.translator.llm_client import (
    LLMAuthError,
    LLMConfigError,
    LLMRateLimitError,
    LLMRequestError,
)

# ---------------------------------------------------------------------------
# Fixtures & Deterministic Stubs
# ---------------------------------------------------------------------------


def _build_test_app(tmp_path: Path) -> Any:
    sig = inspect.signature(create_app)
    kwargs: dict[str, Any] = {}
    if "data_dir" in sig.parameters:
        kwargs["data_dir"] = tmp_path
    if "db_path" in sig.parameters:
        kwargs["db_path"] = tmp_path / "paperflow.db"
    return create_app(**kwargs)


def _get_app_db(client: TestClient) -> Database:
    db = getattr(client.app.state, "db", None)
    assert db is not None, "Expected app.state.db to be initialized during FastAPI lifespan"
    return db


@pytest.fixture
def api_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, str, Path]:
    monkeypatch.setenv("PAPERFLOW_DATA_DIR", str(tmp_path))

    # Mock LLM calls deterministically across routes (formula-explain, compare, chat, blog)
    from backend.translator import LLMClient

    async def fake_complete(
        self: Any,
        *,
        stage: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model_override: str | None = None,
        prefer_stream: bool = False,
    ) -> tuple[str, str]:
        prompt_lower = (system_prompt + "\n" + user_prompt).lower()
        if "formula" in prompt_lower or "latex" in prompt_lower or "公式" in user_prompt:
            payload = {
                "explanation_md": "该公式定义了缩放点积注意力：$\\mathrm{softmax}(QK^T / \\sqrt{d_k})V$。",
                "symbols": [
                    {"symbol": "Q", "meaning": "查询矩阵"},
                    {"symbol": "d_k", "meaning": "键向量维度"},
                ],
            }
            return json.dumps(payload, ensure_ascii=False), "mock-companion"
        if "compare" in prompt_lower or "对比" in user_prompt or "matrix" in prompt_lower:
            payload = {
                "rows": [
                    {
                        "dimension": "核心机制",
                        "values": {"p1": "稀疏注意力", "p2": "分离式推理"},
                        "synthesis": "前者优化算子复杂度，后者优化系统部署吞吐。",
                    }
                ],
                "summary_md": "两篇论文在算法与系统层面高度互补。",
            }
            return json.dumps(payload, ensure_ascii=False), "mock-companion"
        return "这是基于论文上下文生成的深度技术回答（含 KV Cache 分析）。", "mock-companion"

    monkeypatch.setattr(LLMClient, "complete", fake_complete)

    app = _build_test_app(tmp_path)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        boot = client.get("/api/bootstrap")
        assert boot.status_code == 200
        token = boot.json()["client_token"]
        yield client, token, tmp_path


def _auth_headers(token: str) -> dict[str, str]:
    return {
        "X-PF-Token": token,
        "Origin": "http://127.0.0.1:8765",
    }


def _run_coro(client: TestClient, async_fn: Any, *args: Any) -> Any:
    """Run an async DB helper on the TestClient portal event loop."""
    return client.portal.call(async_fn, *args)  # type: ignore[attr-defined]


def test_refresh_structure_keeps_research_translation_and_emits_resync(
    api_env: tuple[TestClient, str, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, token, tmp_path = api_env
    db = _get_app_db(client)
    summary = "A controlled experiment documents the measured effects across independently selected cohorts."

    async def seed() -> tuple[str, str, str]:
        paper = await db.create_paper(
            canonical_key="local:refresh-structure", input_raw="fixture.pdf", input_kind="pdf_upload",
            title="An experiment", abstract_en=summary,
        )
        pdf_dir = get_paper_dir(paper.id, data_dir=tmp_path)
        pdf_dir.mkdir(parents=True, exist_ok=True)
        with pymupdf.open() as doc:
            page = doc.new_page(width=600, height=800)
            page.insert_text((55, 60), paper.title)
            page.insert_text((55, 105), "A. Reader, Laboratory of Readers")
            page.insert_text((55, 137), "First published 2026")
            page.draw_rect(pymupdf.Rect(100, 259, 500, 405), fill=(0.55, 0.78, 1))
            doc.set_toc([[1, "Introduction", 1], [2, "Analysis", 1], [3, "Appendix", 1]])
            doc.save(pdf_dir / "origin.pdf")
        blocks, toc, _ = extract_blocks_and_quality(
            paper.id, f"""
            <h1>An experiment</h1><p>We repeated the measurements across independent cohorts.</p>
            <p>Laboratory of Readers</p>
            <div class="ltx_abstract"><p>{summary}</p></div>
            <h2>Introduction</h2><h2>An ornamental heading</h2><h2>Analysis</h2><p>Appendix</p>
            """, source_kind="html_direct",
        )
        await db.replace_paper_blocks(paper.id, blocks)
        await db.update_paper(paper.id, toc=toc)
        translated, removable = [block for block in blocks if block.kind == "paragraph"][:2]
        await db.update_block_draft(
            paper.id, translated.block_id, draft_zh="我们在独立队列中重复测量。",
            draft_zh_html="<p>我们在独立队列中重复测量。</p>",
        )
        await db.update_block_draft(
            paper.id, removable.block_id, draft_zh="读者实验室", draft_zh_html="<p>读者实验室</p>",
        )
        return paper.id, translated.block_id, removable.block_id

    paper_id, translated_id, removable_id = _run_coro(client, seed)
    complete = AsyncMock(return_value=(json.dumps({
        "front_matter": {"affiliations": [{"name": "Laboratory of Readers"}], "date": "First published 2026"},
        "hero_visual_bbox_1000": [130, 300, 880, 530],
        "drop_block_ids": [translated_id, removable_id],
    }), "offline"))
    emit = AsyncMock()
    pipeline = client.app.state.translation_pipeline
    monkeypatch.setattr(pipeline.llm, "complete", complete)
    monkeypatch.setattr(pipeline, "emit_event", emit)

    url = f"/api/papers/{paper_id}/refresh-structure"
    assert client.post(url).status_code == 403
    assert client.post("/api/papers/unknown/refresh-structure", headers=_auth_headers(token)).status_code == 404
    complete.assert_not_awaited()
    response = client.post(url, headers=_auth_headers(token))
    assert response.status_code == 200, response.text
    assert response.json()["front_matter"]["date"] == "First published 2026"
    assert [(item["title_en"], item["level"]) for item in response.json()["toc"]] == [
        ("Abstract", 1), ("Introduction", 1), ("Analysis", 2), ("Appendix", 3),
    ]
    stored = _run_coro(client, db.list_blocks, paper_id)
    assert removable_id not in {b.block_id for b in stored}
    translated = next(b for b in stored if b.block_id == translated_id)
    assert translated.draft_zh == "我们在独立队列中重复测量。"
    assert translated.draft_zh_html == "<p>我们在独立队列中重复测量。</p>"
    assert translated.translatable and translated.status == "draft"
    assert (get_paper_assets_dir(paper_id, data_dir=tmp_path) / "pdf_hero_p1.webp").is_file()
    emit.assert_awaited_once()
    event = emit.await_args.args[0]
    assert (event.event, event.paper_id, event.data) == ("resync", paper_id, {"reason": "structure_refreshed"})
    complete.assert_awaited_once()


@pytest.mark.parametrize(("error", "status"), [
    (LLMAuthError("test provider credentials rejected", status_code=401), 401),
    (LLMConfigError("test missing model"), 400),
])
def test_refresh_structure_reports_llm_errors(
    api_env: tuple[TestClient, str, Path], monkeypatch: pytest.MonkeyPatch, error: Exception, status: int,
) -> None:
    client, token, _ = api_env
    db = _get_app_db(client)

    async def seed() -> str:
        paper = await db.create_paper(
            canonical_key="fixture:refresh-error", input_raw="fixture.html", input_kind="html_url", title="Study",
        )
        blocks, _, _ = extract_blocks_and_quality(
            paper.id, '<h1>Study</h1><div class="ltx_authors">Ada Author</div>', source_kind="html_direct",
        )
        await db.replace_paper_blocks(paper.id, blocks)
        return paper.id

    paper_id = _run_coro(client, seed)
    complete = AsyncMock(side_effect=error)
    pipeline = client.app.state.translation_pipeline
    monkeypatch.setattr(pipeline.llm, "complete", complete)
    response = client.post(f"/api/papers/{paper_id}/refresh-structure", headers=_auth_headers(token))
    assert response.status_code == status and str(error) not in response.text
    complete.assert_awaited_once()


# ---------------------------------------------------------------------------
# 1. Security Guards (Host / Origin / X-PF-Token) & Bootstrap / Settings
# ---------------------------------------------------------------------------


def test_security_middleware_and_bootstrap_and_settings(
    api_env: tuple[TestClient, str, Path],
) -> None:
    client, token, _ = api_env

    # Allowed Host
    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["db_ready"] is True

    # Disallowed Host -> 403
    bad_host = client.get("/api/health", headers={"Host": "evil.example.com:8765"})
    assert bad_host.status_code == 403

    # Mutating call missing X-PF-Token -> 403
    no_tok = client.post("/api/collections", json={"name": "NoToken"})
    assert no_tok.status_code == 403

    # Mutating call wrong X-PF-Token -> 403
    bad_tok = client.post(
        "/api/collections",
        json={"name": "BadToken"},
        headers={"X-PF-Token": "wrong-token", "Origin": "http://127.0.0.1:8765"},
    )
    assert bad_tok.status_code == 403

    # Mutating call disallowed Origin -> 403
    bad_origin = client.post(
        "/api/collections",
        json={"name": "BadOrigin"},
        headers={"X-PF-Token": token, "Origin": "https://attacker.evil"},
    )
    assert bad_origin.status_code == 403

    # Bootstrap & Settings round-trip
    boot = client.get("/api/bootstrap").json()
    assert boot["client_token"] == token
    assert "settings" in boot
    assert boot["settings"]["base_url"] == ""

    patch = client.patch(
        "/api/settings",
        json={
            "default_model": "gpt-5.2",
            "prescan_model": "gemini-2.5-pro",
            "llm_concurrency": 6,
        },
        headers=_auth_headers(token),
    )
    assert patch.status_code == 200
    assert patch.json()["default_model"] == "gpt-5.2"
    assert patch.json()["prescan_model"] == "gemini-2.5-pro"

    fetched = client.get("/api/settings")
    assert fetched.status_code == 200
    assert fetched.json()["default_model"] == "gpt-5.2"


def test_collection_names_and_model_url_are_validated(api_env: tuple[TestClient, str, Path]) -> None:
    client, token, _ = api_env
    headers = _auth_headers(token)
    collection = client.post("/api/collections", json={"name": "  Systems  "}, headers=headers)
    assert collection.status_code == 200 and collection.json()["name"] == "Systems"
    url = f"/api/collections/{collection.json()['id']}"
    renamed = client.patch(url, json={"name": "  Evaluation  "}, headers=headers)
    assert renamed.status_code == 200 and renamed.json()["name"] == "Evaluation"
    assert client.post("/api/collections", json={"name": " \t "}, headers=headers).status_code == 422
    assert client.patch(url, json={"name": " \n "}, headers=headers).status_code == 422
    assert client.patch("/api/settings", json={"base_url": "file:///tmp/config"}, headers=headers).status_code == 422
    assert client.patch("/api/settings", json={"base_url": " https://models.example/v1 "}, headers=headers).json()[
        "base_url"
    ] == "https://models.example/v1"


@pytest.mark.parametrize("base_url", [
    "ftp://models.example/v1",
    "https:///v1",
    "https://user@models.example/v1",
    "https://:password@models.example/v1",
    "https://@models.example/v1",
    " \t ",
])
def test_settings_and_model_test_share_base_url_validation(
    api_env: tuple[TestClient, str, Path], monkeypatch: pytest.MonkeyPatch, base_url: str,
) -> None:
    client, token, _ = api_env
    list_models = AsyncMock()
    monkeypatch.setattr(client.app.state.llm_client, "list_models", list_models)
    headers = _auth_headers(token)
    draft = {"base_url": base_url}
    model_test = client.post("/api/models/test", json=draft, headers=headers)
    saved = client.patch("/api/settings", json=draft, headers=headers)
    assert model_test.status_code == 422
    assert model_test.json()["detail"][0]["loc"] == ["body", "base_url"]
    if base_url.strip():
        assert saved.status_code == 422
        assert saved.json()["detail"] == model_test.json()["detail"]
    else:
        assert saved.status_code == 200 and saved.json()["base_url"] == ""
    list_models.assert_not_awaited()


@pytest.mark.parametrize("direct_url", [False, True])
def test_pdf_ingest_uses_model_verdict_before_creating_job(
    api_env: tuple[TestClient, str, Path], monkeypatch: pytest.MonkeyPatch, direct_url: bool,
) -> None:
    client, token, data_dir = api_env
    monkeypatch.setattr("backend.sources.resolver._match_non_arxiv_to_arxiv", AsyncMock(return_value=None))
    complete = AsyncMock(return_value=(json.dumps({
        "is_academic_paper": False, "document_type": "resume", "reason": "该文档是个人求职简历。",
    }), "mock"))
    monkeypatch.setattr(client.app.state.llm_client, "complete", complete)
    headers = _auth_headers(token)
    assert client.patch("/api/settings", json={"base_url": "https://models.example/v1"}, headers=headers).is_success
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((60, 70), "Curriculum Vitae\nProfessional experience and qualifications")
        content = pdf.tobytes()
    if direct_url:
        url = "https://docs.example/input.pdf"
        fetch = AsyncMock(return_value=SafeFetchResult(url, url, 200, {}, "application/pdf", content))
        monkeypatch.setattr("backend.sources.resolver.safe_fetch", fetch)
        res = client.post("/api/papers/ingest", json={"inputs": [url]}, headers=headers)
        assert res.status_code == 200
        [item] = res.json()["items"]
        fetch.assert_awaited_once()
        assert not list((data_dir / "uploads").glob("*.pdf"))
    else:
        res = client.post(
            "/api/papers/upload", files={"file": ("input.pdf", content, "application/pdf")},
            headers=headers,
        )
        assert res.status_code == 200
        item = res.json()
    assert item["status"] == "error" and "该文档是个人求职简历" in item["error"]
    assert item["paper_id"] is None and item["job_id"] is None
    complete.assert_awaited_once()


@pytest.mark.parametrize("error", [KeyError("private field"), json.JSONDecodeError("private value", "", 0)])
def test_ai_routes_do_not_expose_internal_key_or_parse_errors(
    api_env: tuple[TestClient, str, Path], monkeypatch: pytest.MonkeyPatch, error: Exception,
) -> None:
    client, token, _ = api_env
    monkeypatch.setattr(client.app.state.ai_native_service, "generate_diagram", AsyncMock(side_effect=error))
    response = client.post("/api/papers/pap_fake/diagram", headers=_auth_headers(token))
    assert response.status_code == 502
    assert "private" not in response.text


@pytest.mark.parametrize("status", [401, 429, 400, 502])
def test_llm_errors_have_safe_statuses_for_models_and_block_retranslation(
    api_env: tuple[TestClient, str, Path], monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture, status: int,
) -> None:
    client, token, _ = api_env
    db = _get_app_db(client)
    secret = "unredacted-provider-test-credential"
    error = {
        401: LLMAuthError(secret, status_code=403),
        429: LLMRateLimitError(secret),
        400: LLMConfigError(secret),
        502: LLMRequestError(secret, status_code=503),
    }[status]
    llm = client.app.state.llm_client
    monkeypatch.setattr(llm, "list_models", AsyncMock(side_effect=error))
    monkeypatch.setattr(llm, "complete", AsyncMock(side_effect=error))

    async def seed() -> str:
        paper = await db.create_paper(
            canonical_key="arxiv:2612.03002", input_raw="2612.03002", input_kind="arxiv_id",
        )
        await db.replace_paper_blocks(paper.id, [
            PaperBlock(
                paper_id=paper.id, block_id="b_0", order_index=0, kind="paragraph",
                en_text="A test paragraph.", en_html="<p>A test paragraph.</p>",
            ),
        ])
        return paper.id

    paper_id = _run_coro(client, seed)
    models = client.get("/api/models")
    block = client.post(f"/api/papers/{paper_id}/blocks/b_0/retranslate", headers=_auth_headers(token))
    for response in (models, block):
        assert response.status_code == status
        assert response.json()["detail"] and secret not in response.text
    assert secret not in caplog.text


def test_paper_list_rejects_invalid_sort(api_env: tuple[TestClient, str, Path]) -> None:
    client, _, _ = api_env
    for sort in ("recent", "last_read", "rating", "year"):
        assert client.get("/api/papers", params={"sort": sort}).status_code == 200
    response = client.get("/api/papers", params={"sort": "title"})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["query", "sort"]


def test_paper_cover_images_are_selected_and_batched(api_env: tuple[TestClient, str, Path]) -> None:
    client, _, data_dir = api_env
    db = _get_app_db(client)

    async def seed() -> dict[str, str | None]:
        async def add_paper(paper_id: str, title: str, figures: list[tuple[str, str, dict[str, str]]]) -> str:
            await db.create_paper(
                paper_id=paper_id, canonical_key=f"fixture:{paper_id}",
                input_raw=paper_id, input_kind="html_url", title=title,
            )
            assets = get_paper_assets_dir(paper_id, data_dir)
            assets.mkdir(parents=True)
            svg = '<svg xmlns="http://www.w3.org/2000/svg" width="240" height="100"/>'
            for name in ("early.svg", "later.svg", "badge.svg", "table.svg", "hero.svg", "figure one.svg"):
                (assets / name).write_text(svg, encoding="utf-8")
            prefix = f"/api/papers/{paper_id}/assets/"
            await db.replace_paper_blocks(paper_id, [
                PaperBlock(
                    paper_id=paper_id, block_id=f"b{i}", order_index=i, dom_tag=tag, dom_attrs=attrs,
                    kind="passthrough", translatable=False, en_html=markup.replace("{assets}", prefix), en_text="",
                )
                for i, (tag, markup, attrs) in enumerate(figures)
            ])
            return prefix

        early_figure = '<figure><img src="{assets}early.svg"></figure>'
        table = '<figure class="pf-pdf-visual-table"><img src="{assets}table.svg"></figure>'
        hero = {"class": "pf-hero-figure"}
        hero_prefix = await add_paper("pap_hero", "Hero paper", [
            ("figure", early_figure, {}),
            ("figure", early_figure, {**hero, "data-missing-visual": ""}),
            ("figure", "", {**hero, "visual_asset": "gone.svg"}),
            ("figure", '<figure class="pf-hero-figure"><img src="{assets}hero.svg?v=42&amp;rev=1"></figure>', {}),
            ("figure", "", {**hero, "visual_asset": "later.svg"}),
        ])
        figure_prefix = await add_paper("pap_figure", "Paper with figures", [
            ("figure", early_figure, {"class": "ltx_table"}),
            ("figure", table, {}),
            ("figure", '<figure><img src="{assets}badge.svg" height="20px"></figure>', {"visual_asset": "badge.svg"}),
            ("figure", '<figure><img src="https://remote.example{assets}early.svg"></figure>', {}),
            ("figure", '<figure><img src="/api/papers/pap_hero/assets/hero.svg"></figure>', {}),
            ("div", "", {"class": "ltx_figure", "visual_asset": "figure one.svg", "visual_hash": "123abc"}),
            ("figure", early_figure, {}),
        ])
        html_prefix = await add_paper("pap_html", "Paper with HTML figures", [
            ("figure", early_figure, {"data-missing-visual": "true"}),
            ("figure", '<figure><img src="{assets}later.svg?v=7"></figure>', {}),
            ("figure", early_figure, {}),
        ])
        await add_paper("pap_essay", "From AGI to ASI", [
            ("figure", table, {"visual_asset": "table.svg"}),
            ("figure", '<figure><img src="{assets}missing.svg"></figure>', {}),
            ("figure", '<figure><a href="{assets}early.svg">Download</a></figure>', {}),
        ])
        return {
            "pap_hero": f"{hero_prefix}hero.svg?v=42&rev=1",
            "pap_figure": f"{figure_prefix}figure%20one.svg?v=123abc",
            "pap_html": f"{html_prefix}later.svg?v=7",
            "pap_essay": None,
        }

    expected = _run_coro(client, seed)
    queries: list[str] = []
    reader = db._require_read_conn()
    _run_coro(client, reader.set_trace_callback, queries.append)
    try:
        response = client.get("/api/papers")
    finally:
        _run_coro(client, reader.set_trace_callback, None)
    assert response.status_code == 200
    assert {paper["id"]: paper["cover_image_url"] for paper in response.json()} == expected
    [cover_query] = [sql for sql in queries if "FROM paper_blocks" in sql]
    assert all(f"'{paper_id}'" in cover_query for paper_id in expected)

    for paper_id, cover_url in expected.items():
        detail = client.get(f"/api/papers/{paper_id}")
        assert detail.status_code == 200
        assert detail.json()["cover_image_url"] == cover_url
        if cover_url:
            assert client.get(cover_url).status_code == 200


@pytest.fixture
def library_sort_papers(api_env: tuple[TestClient, str, Path]) -> tuple[str, str, str]:
    client, _, _ = api_env
    db = _get_app_db(client)
    paper_ids = ("pap_new_b", "pap_new_a", "pap_old")

    async def seed() -> None:
        for paper_id in reversed(paper_ids):
            await db.create_paper(
                paper_id=paper_id, canonical_key=f"fixture:{paper_id}",
                input_raw=paper_id, input_kind="html_url",
            )
        async with db.write_tx() as conn:
            await conn.executemany(
                "UPDATE papers SET created_at = ?, updated_at = ? WHERE id = ?",
                [
                    ("2020-01-02", "2020-01-03", paper_ids[0]),
                    ("2020-01-02", "2020-01-02", paper_ids[1]),
                    ("2020-01-01", "2020-01-01", paper_ids[2]),
                ],
            )

    _run_coro(client, seed)
    return paper_ids


def test_recent_paper_sort_stays_stable_after_updates(
    api_env: tuple[TestClient, str, Path], library_sort_papers: tuple[str, str, str],
) -> None:
    client, token, _ = api_env
    _, background_id, oldest_id = library_sort_papers

    def assert_recent_order() -> None:
        for params in ({}, {"sort": "recent"}):
            response = client.get("/api/papers", params=params)
            assert response.status_code == 200
            assert tuple(paper["id"] for paper in response.json()) == library_sort_papers

    assert_recent_order()
    for field, value in (("reading_progress", 0.5), ("starred", True), ("user_rating", 4.0)):
        response = client.patch(f"/api/papers/{oldest_id}", json={field: value}, headers=_auth_headers(token))
        assert response.status_code == 200
        paper = response.json()
        assert paper[field] == value
        assert paper["last_opened_at"] is None
        assert_recent_order()

    async def refresh_in_background() -> None:
        db = _get_app_db(client)
        before = await db.get_paper(background_id)
        refreshed = await db.update_paper(background_id, stage_label="Metadata refreshed")
        assert before is not None and refreshed is not None and refreshed.updated_at > before.updated_at

    _run_coro(client, refresh_in_background)
    assert_recent_order()


def test_reading_progress_advances_status_without_undoing_it_on_backscroll(
    api_env: tuple[TestClient, str, Path], library_sort_papers: tuple[str, str, str],
) -> None:
    client, token, _ = api_env
    paper_id, reset_id, _ = library_sort_papers
    headers = _auth_headers(token)
    for progress, explicit_status, expected in (
        (0.01, None, "unread"),
        (0.05, None, "reading"),
        (0.02, None, "reading"),
        (0.9199, None, "reading"),
        (0.92, None, "read"),
        (0.25, None, "read"),
        (0.95, "archived", "archived"),
        (1.0, None, "archived"),
        (0.95, "unread", "unread"),
    ):
        anchor = f"block-{progress}"
        payload = {"reading_progress": progress, "last_scroll_anchor": anchor}
        if explicit_status is not None:
            payload["reading_status"] = explicit_status
        response = client.patch(f"/api/papers/{paper_id}", json=payload, headers=headers)
        assert response.status_code == 200
        assert response.json()["reading_status"] == expected
        listing = client.get("/api/papers", params={"reading_status": expected})
        saved = next(paper for paper in listing.json() if paper["id"] == paper_id)
        assert saved["reading_progress"] == progress
        assert saved["last_scroll_anchor"] == anchor

    response = client.patch(f"/api/papers/{reset_id}", json={"reading_progress": 0.92}, headers=headers)
    assert response.status_code == 200
    assert response.json()["reading_status"] == "read"


def test_mark_opened_persists_server_time_and_controls_last_read_sort(
    api_env: tuple[TestClient, str, Path], library_sort_papers: tuple[str, str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, token, _ = api_env
    newest_id, middle_id, oldest_id = library_sort_papers
    headers = _auth_headers(token)
    clock = Mock(wraps=datetime)
    clock.now.return_value = datetime(2026, 1, 1, microsecond=100_000, tzinfo=UTC)
    monkeypatch.setattr("backend.db.datetime", clock)

    def last_read_order() -> list[tuple[str, str | None]]:
        response = client.get("/api/papers", params={"sort": "last_read"})
        assert response.status_code == 200
        return [(paper["id"], paper["last_opened_at"]) for paper in response.json()]

    def mark_opened(paper_id: str) -> str:
        response = client.patch(f"/api/papers/{paper_id}", json={"mark_opened": True}, headers=headers)
        assert response.status_code == 200
        opened_at = response.json()["last_opened_at"]
        assert opened_at == clock.now.return_value.isoformat()
        return opened_at

    assert last_read_order() == [(paper_id, None) for paper_id in library_sort_papers]
    first_opened_at = mark_opened(middle_id)
    assert last_read_order() == [(middle_id, first_opened_at), (newest_id, None), (oldest_id, None)]

    clock.now.return_value = clock.now.return_value.replace(microsecond=200_000)
    second_opened_at = mark_opened(oldest_id)
    expected = [(oldest_id, second_opened_at), (middle_id, first_opened_at), (newest_id, None)]
    assert last_read_order() == expected

    endpoint = f"/api/papers/{oldest_id}"
    detail = client.get(endpoint)
    assert detail.status_code == 200 and detail.json()["last_opened_at"] == second_opened_at
    clock.now.return_value = clock.now.return_value.replace(second=1)
    unchanged = client.patch(endpoint, json={"mark_opened": False}, headers=headers)
    assert unchanged.status_code == 200
    assert unchanged.json()["last_opened_at"] == second_opened_at
    assert unchanged.json()["updated_at"] == detail.json()["updated_at"]
    assert last_read_order() == expected


@pytest.mark.parametrize("artifact", ["focus", "optimize-layout", "layout-fallback"])
def test_late_ai_artifact_does_not_recreate_deleted_paper_dir(
    api_env: tuple[TestClient, str, Path], monkeypatch: pytest.MonkeyPatch, artifact: str,
) -> None:
    client, token, data_dir = api_env
    db = _get_app_db(client)

    async def seed() -> str:
        paper = await db.create_paper(
            canonical_key="arxiv:2612.03003", input_raw="2612.03003", input_kind="arxiv_id",
        )
        await db.replace_paper_blocks(paper.id, [
            PaperBlock(
                paper_id=paper.id, block_id="b_0", order_index=0, kind="paragraph",
                en_text="The model improves throughput.", en_html="<p>The model improves throughput.</p>",
            ),
        ])
        get_paper_dir(paper.id, data_dir=data_dir).mkdir()
        return paper.id

    paper_id = _run_coro(client, seed)
    paper_dir = get_paper_dir(paper_id, data_dir=data_dir)

    async def complete(**kwargs: Any) -> tuple[str, str]:
        assert await db.delete_paper(paper_id)
        paper_dir.rmdir()
        if artifact == "focus":
            return '<focus><item block_id="b_0" category="key_result">Measured change.</item></focus>', "mock"
        if artifact == "layout-fallback":
            raise LLMRequestError("Upstream unavailable", status_code=503)
        return "{}", "mock"

    monkeypatch.setattr(client.app.state.llm_client, "complete", complete)
    endpoint = "focus" if artifact == "focus" else "optimize-layout"
    response = client.post(f"/api/papers/{paper_id}/{endpoint}", headers=_auth_headers(token))
    assert response.status_code == 200
    if artifact == "focus":
        assert response.json()["items"][0]["block_id"] == "b_0"
    else:
        assert response.json()["llm_enriched"] is (artifact != "layout-fallback")
    assert not paper_dir.exists()


def test_settings_ignore_retired_keys_in_sqlite_and_patch(api_env: tuple[TestClient, str, Path]) -> None:
    client, token, _ = api_env
    db = _get_app_db(client)
    retired = {
        "default_view_mode": "bilingual",
        "auto_apply_polish_unread": True,
        "dark_invert_figures": True,
        "enable_polish": False,
    }

    async def seed() -> None:
        async with db.write_tx() as conn:
            await conn.executemany(
                "INSERT INTO settings (key, value_json, updated_at) VALUES (?, ?, ?)",
                [(key, json.dumps(value), utc_now_iso()) for key, value in retired.items()],
            )

    _run_coro(client, seed)
    before = client.get("/api/settings")
    assert before.status_code == 200 and retired.keys().isdisjoint(before.json())

    patched = client.patch(
        "/api/settings", json={**retired, "llm_concurrency": 3}, headers=_auth_headers(token),
    )
    assert patched.status_code == 200 and retired.keys().isdisjoint(patched.json())
    assert client.get("/api/settings").json() == patched.json()
    assert patched.json()["llm_concurrency"] == 3


# ---------------------------------------------------------------------------
# 2. Batch Ingest Deduplication (v1 vs v2 vs /pdf/) & Active-Job Reuse
# ---------------------------------------------------------------------------


def test_batch_ingest_deduplication_and_active_job_reuse(
    api_env: tuple[TestClient, str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, token, tmp_path = api_env
    gate = asyncio.Event()

    async def fake_resolve(
        raw_input: str, *, upload_pdf_path: Path | None = None, data_dir: Path | None = None
    ) -> ResolvedInput:
        return ResolvedInput(
            input_raw=raw_input,
            input_kind="arxiv_url",
            canonical_key="arxiv:2612.35428",
            arxiv_id="2612.35428",
            arxiv_version="v3",
            doi=None,
            original_url=raw_input,
            pdf_url="https://arxiv.org/pdf/2612.35428v3.pdf",
            html_url="https://arxiv.org/html/2612.35428v3",
            origin_pdf_path=None,
            title_hint="Test Dedup Paper",
            authors_hint=["Alice"],
        )

    async def blocked_acquire(
        paper_id: str, resolved: ResolvedInput, *, data_dir: Path | None = None
    ) -> AcquiredPaperSources:
        await gate.wait()
        return AcquiredPaperSources(
            paper_id=paper_id,
            resolved=resolved,
            source_kind="arxiv_html",
            source_url=resolved.html_url,
            title="Test Dedup Paper",
            authors=["Alice"],
            abstract_en="Abstract",
            year=2026,
            arxiv_id="2612.35428",
            arxiv_version="v3",
            doi=None,
            bibtex=None,
            quality_report=QualityReport(
                passed=True, decision="html_ok", source_kind="arxiv_html"
            ),
            blocks=[],
            toc=[],
            tex_context=None,
            tex_source_path=None,
            origin_pdf_path=None,
            scoped_css_path=None,
            available_modes=["html"],
            recommended_mode="html",
        )

    # Patch both package and potential route/scheduler references cleanly
    import backend.sources as sources_pkg

    monkeypatch.setattr(sources_pkg, "resolve_input", fake_resolve)
    monkeypatch.setattr(sources_pkg, "acquire_paper_sources", blocked_acquire)
    for mod_name in ("backend.routes.papers", "backend.scheduler"):
        try:
            mod = __import__(mod_name, fromlist=["resolve_input", "acquire_paper_sources"])
            if hasattr(mod, "resolve_input"):
                monkeypatch.setattr(mod, "resolve_input", fake_resolve)
            if hasattr(mod, "acquire_paper_sources"):
                monkeypatch.setattr(mod, "acquire_paper_sources", blocked_acquire)
        except Exception:
            pass

    try:
        res = client.post(
            "/api/papers/ingest",
            json={
                "inputs": [
                    "https://arxiv.org/abs/2612.35428v1",
                    "https://arxiv.org/abs/2612.35428v2",
                    "https://arxiv.org/pdf/2612.35428.pdf",
                ]
            },
            headers=_auth_headers(token),
        )
        assert res.status_code == 200
        items = res.json()["items"]
        assert len(items) == 3
        first_pid = items[0]["paper_id"]
        first_jid = items[0]["job_id"]
        assert first_pid is not None
        assert first_jid is not None
        assert items[0]["deduplicated"] is False

        # Subsequent duplicates in same batch MUST map to same paper_id & reuse active job_id
        for dup in items[1:]:
            assert dup["paper_id"] == first_pid
            assert dup["deduplicated"] is True
            assert dup["job_id"] == first_jid

        # Re-ingesting while job is still active MUST reuse active job without 500
        res2 = client.post(
            "/api/papers/ingest",
            json={"inputs": ["2612.35428"]},
            headers=_auth_headers(token),
        )
        assert res2.status_code == 200
        item2 = res2.json()["items"][0]
        assert item2["paper_id"] == first_pid
        assert item2["deduplicated"] is True
        assert item2["job_id"] == first_jid

        # Cancel active job cleanly before teardown
        cancel_res = client.post(
            f"/api/papers/{first_pid}/cancel", headers=_auth_headers(token)
        )
        assert cancel_res.status_code == 200
    finally:
        gate.set()


# ---------------------------------------------------------------------------
# 3. DB-First /state + SSE Stream + Apply Polish
# ---------------------------------------------------------------------------


def test_db_first_state_snapshot_apply_polish_and_sse_stream(
    api_env: tuple[TestClient, str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, token, _ = api_env
    db = _get_app_db(client)

    async def seed() -> str:
        p = await db.create_paper(
            canonical_key="arxiv:2504.00001",
            input_raw="2504.00001",
            input_kind="arxiv_id",
            title="SSE State Paper",
            arxiv_id="2504.00001",
        )
        await db.replace_paper_blocks(
            p.id,
            [
                PaperBlock(
                    paper_id=p.id,
                    block_id="b_0001",
                    order_index=0,
                    section_id="sec_1",
                    section_title="Intro",
                    kind="paragraph",
                    en_html="<p>Hello world.</p>",
                    en_text="Hello world.",
                    en_plain="Hello world.",
                )
            ],
        )
        await db.update_block_draft(
            p.id, "b_0001", draft_zh="你好世界。", draft_zh_html="<p>你好世界。</p>"
        )
        await db.update_block_polished(
            p.id,
            "b_0001",
            polished_zh="你好，世界。",
            polished_zh_html="<p>你好，世界。</p>",
            apply_immediately=False,
        )
        return p.id

    paper_id = _run_coro(client, seed)

    state_res = client.get(f"/api/papers/{paper_id}/state")
    assert state_res.status_code == 200
    snap = state_res.json()
    assert snap["paper"]["id"] == paper_id
    assert len(snap["blocks"]) == 1
    assert snap["blocks"][0]["active_zh_version"] == "draft"
    assert snap["server_time"]

    # Apply polished blocks via REST
    apply_res = client.post(
        f"/api/papers/{paper_id}/apply-polish",
        json={},
        headers=_auth_headers(token),
    )
    assert apply_res.status_code == 200
    assert apply_res.json()["applied_count"] == 1

    snap2 = client.get(f"/api/papers/{paper_id}/state").json()
    assert snap2["blocks"][0]["active_zh_version"] == "polished"

    # Verify real HTTP SSE stream (`GET /api/papers/{id}/events`) and EventBus overflow resync
    event_bus = getattr(client.app.state, "event_bus", None)
    assert event_bus is not None
    monkeypatch.setattr(event_bus, "heartbeat_interval", 0.25)

    def _emit_delayed() -> None:
        _run_coro(
            client,
            event_bus.emit,
            paper_id,
            "stage_changed",
            {"pipeline_state": "completed", "stage_label": "完成"},
        )

    timer = threading.Timer(0.05, _emit_delayed)
    timer.start()
    try:
        with client.stream("GET", f"/api/papers/{paper_id}/events") as sse_resp:
            assert sse_resp.status_code == 200
            assert "text/event-stream" in sse_resp.headers.get("content-type", "")
            event_line = ""
            data_line = ""
            for raw_line in sse_resp.iter_lines():
                if raw_line.startswith("event:"):
                    event_line = raw_line
                elif raw_line.startswith("data:"):
                    data_line = raw_line
                    break
            assert event_line in {"event: stage_changed", "event: heartbeat"}
            payload = SSEEvent.model_validate_json(data_line.removeprefix("data:").strip())
            assert payload.paper_id == paper_id
    finally:
        timer.cancel()

    # Verify bounded subscriber queue overflow emits a single `resync` event
    async def _check_overflow_resync() -> None:
        async with event_bus.subscribe(paper_id, maxsize=2) as queue:
            for idx in range(5):
                await event_bus.emit(paper_id, "job_progress", {"step": idx})
            item = await asyncio.wait_for(queue.get(), timeout=1.0)
            assert item.event == "resync"
            assert item.data.get("reason") == "queue_overflow"

    _run_coro(client, _check_overflow_resync)


async def test_sigterm_drains_active_sse_before_uvicorn_lifespan_shutdown(tmp_path: Path) -> None:
    db = Database(tmp_path / "paperflow.db")
    try:
        await db.init_db()
        paper = await db.create_paper(canonical_key="arxiv:2612.00001", input_raw="2612.00001", input_kind="arxiv_id")
    finally:
        await db.close()

    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "backend.server", "--port", "0", "--timeout-graceful-shutdown", "10",
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "PAPERFLOW_DATA_DIR": str(tmp_path)},
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
    )
    assert process.stdout is not None
    try:
        startup_log = bytearray()
        async with asyncio.timeout(15):
            while line := await process.stdout.readline():
                startup_log.extend(line)
                if b"Uvicorn running on " in line:
                    base_url = line.partition(b"Uvicorn running on ")[2].split()[0].decode()
                    break
            else:
                pytest.fail(startup_log.decode())

        path = f"/api/papers/{paper.id}/events"
        async with (
            httpx.AsyncClient(base_url=base_url, timeout=3, trust_env=False) as client,
            client.stream("GET", path) as first,
            client.stream("GET", path) as second,
        ):
            for response in (first, second):
                assert response.status_code == 200
                assert response.headers["content-type"].startswith("text/event-stream")

            process.send_signal(signal.SIGTERM)
            async with asyncio.timeout(3):
                await asyncio.gather(first.aread(), second.aread())
                shutdown_log, _ = await process.communicate()

        assert process.returncode in (0, -signal.SIGTERM), shutdown_log.decode()
        assert b"Application shutdown complete" in shutdown_log
        assert b"timeout graceful shutdown exceeded" not in shutdown_log
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


# ---------------------------------------------------------------------------
# 4. Annotations, Collections, Glossary, FTS5 Search & Markdown/BibTeX Export
# ---------------------------------------------------------------------------


def test_annotations_collections_glossary_search_and_export(
    api_env: tuple[TestClient, str, Path],
) -> None:
    client, token, _ = api_env
    db = _get_app_db(client)
    headers = _auth_headers(token)

    async def seed_paper() -> str:
        p = await db.create_paper(
            canonical_key="arxiv:2504.00002",
            input_raw="https://arxiv.org/abs/2504.00002",
            input_kind="arxiv_url",
            title="Sparse Attention and Disaggregated Serving",
            authors=["Alice Smith", "Bob Jones"],
            abstract_en="We study sparse attention and disaggregated serving.",
            arxiv_id="2504.00002",
            arxiv_version="v2",
        )
        await db.update_paper(
            p.id,
            year=2026,
            venue="ICML",
            tags=["LLM", "Infra"],
            overview=PaperOverview(
                one_line_summary="稀疏注意力与分离式推理协同优化。",
                problem_statement="长上下文显存与尾延迟瓶颈。",
                core_method="解耦预填充与解码节点并融合稀疏算子。",
                key_contributions=["算子融合"],
                key_results=["P99 延迟降低 45%"],
                limitations=["需多机互联"],
                tags=["LLM", "Infra"],
            ),
        )
        await db.replace_paper_blocks(
            p.id,
            [
                PaperBlock(
                    paper_id=p.id,
                    block_id="b_0001",
                    order_index=0,
                    section_id="sec_1",
                    section_title="Introduction",
                    kind="paragraph",
                    en_html="<p>Disaggregated serving decouples KV Cache prefill from decode.</p>",
                    en_text="Disaggregated serving decouples KV Cache prefill from decode.",
                    en_plain="Disaggregated serving decouples KV Cache prefill from decode.",
                )
            ],
        )
        await db.update_block_draft(
            p.id,
            "b_0001",
            draft_zh="分离式推理架构将稀疏注意力预填充与解码节点彻底解耦。",
            draft_zh_html="<p>分离式推理架构将稀疏注意力预填充与解码节点彻底解耦。</p>",
        )
        await db.reindex_paper_fts(p.id)
        return p.id

    paper_id = _run_coro(client, seed_paper)

    # Annotations CRUD
    ann_create = client.post(
        f"/api/papers/{paper_id}/annotations",
        json={
            "block_id": "b_0001",
            "target_lang": "zh",
            "text_version": 2,
            "start_offset": 0,
            "end_offset": 5,
            "selected_text": "分离式推理",
            "prefix": "",
            "suffix": "架构",
            "color": "blue",
            "note_md": "重点关注跨节点通信开销",
        },
        headers=headers,
    )
    assert ann_create.status_code in {200, 201}
    ann_id = ann_create.json()["id"]

    anns = client.get(f"/api/papers/{paper_id}/annotations")
    assert anns.status_code == 200
    assert len(anns.json()) == 1

    ann_patch = client.patch(
        f"/api/annotations/{ann_id}",
        json={"color": "green", "note_md": "更新后的批注内容"},
        headers=headers,
    )
    assert ann_patch.status_code == 200
    assert ann_patch.json()["color"] == "green"

    # Collections CRUD & Membership
    col_res = client.post(
        "/api/collections",
        json={"name": "Infra Reading List", "description": "Serving papers"},
        headers=headers,
    )
    assert col_res.status_code in {200, 201}
    col_id = col_res.json()["id"]

    add_mem = client.post(f"/api/collections/{col_id}/papers/{paper_id}", headers=headers)
    assert add_mem.status_code == 200

    filtered = client.get(f"/api/papers?collection_id={col_id}")
    assert filtered.status_code == 200
    assert [p["id"] for p in filtered.json()] == [paper_id]

    col_upd = client.patch(
        f"/api/collections/{col_id}", json={"name": "LLM Infra"}, headers=headers
    )
    assert col_upd.status_code == 200
    assert col_upd.json()["name"] == "LLM Infra"

    # Glossary CRUD
    glos_list = client.get("/api/glossary")
    assert glos_list.status_code == 200
    assert len(glos_list.json()) >= 80

    glos_create = client.post(
        "/api/glossary",
        json={
            "category": "Custom",
            "source": "PrefixCache",
            "target": "前缀缓存",
            "keep_english": False,
        },
        headers=headers,
    )
    assert glos_create.status_code in {200, 201}
    term_id = glos_create.json()["id"]

    glos_upd = client.patch(
        f"/api/glossary/{term_id}",
        json={"target": "共享前缀缓存", "enabled": True},
        headers=headers,
    )
    assert glos_upd.status_code == 200
    assert glos_upd.json()["target"] == "共享前缀缓存"

    assert client.delete(f"/api/glossary/{term_id}", headers=headers).status_code == 200

    # FTS5 trigram Chinese search (>= 3 chars) + 1-2 char LIKE fallback
    srch_tri = client.get("/api/search", params={"q": "稀疏注意力"})
    assert srch_tri.status_code == 200
    assert srch_tri.json()["match_mode"] == "fts5_trigram"
    assert srch_tri.json()["total"] >= 1

    srch_short_zh = client.get("/api/search", params={"q": "解耦"})
    assert srch_short_zh.status_code == 200
    assert srch_short_zh.json()["match_mode"] == "like_fallback"
    assert srch_short_zh.json()["total"] >= 1

    srch_short_en = client.get("/api/search", params={"q": "KV"})
    assert srch_short_en.status_code == 200
    assert srch_short_en.json()["match_mode"] == "like_fallback"
    assert srch_short_en.json()["total"] >= 1

    # Export Markdown & BibTeX
    exp_md = client.get(f"/api/papers/{paper_id}/export/markdown")
    assert exp_md.status_code == 200
    md_body = exp_md.json()
    assert md_body["filename"].endswith(".md")
    assert "Sparse Attention and Disaggregated Serving" in md_body["content"]
    assert "更新后的批注内容" in md_body["content"]

    exp_bib = client.get(f"/api/papers/{paper_id}/export/bibtex")
    assert exp_bib.status_code == 200
    bib_body = exp_bib.json()
    assert bib_body["filename"].endswith(".bib")
    assert "@" in bib_body["content"] and "Sparse Attention" in bib_body["content"]

    # Cleanup deletions
    assert client.delete(f"/api/annotations/{ann_id}", headers=headers).status_code == 200
    assert client.delete(f"/api/collections/{col_id}/papers/{paper_id}", headers=headers).status_code == 200
    assert client.delete(f"/api/collections/{col_id}", headers=headers).status_code == 200


# ---------------------------------------------------------------------------
# 5. Formula Explain, Cross-Paper Compare, Chat & Blog (Mocked LLM)
# ---------------------------------------------------------------------------


def test_formula_explain_cross_paper_compare_and_chat(
    api_env: tuple[TestClient, str, Path],
) -> None:
    client, token, _ = api_env
    db = _get_app_db(client)
    headers = _auth_headers(token)

    async def seed_two_papers() -> tuple[str, str]:
        p1 = await db.create_paper(
            canonical_key="arxiv:2505.00001",
            input_raw="2505.00001",
            input_kind="arxiv_id",
            title="Sparse Attention Paper",
            arxiv_id="2505.00001",
        )
        await db.update_paper(
            p1.id,
            brief=TranslationBrief(
                domain="LLM",
                summary_zh="提出稀疏注意力降低复杂度。",
                tex_macros={"\\Attn": "\\mathrm{Attention}"},
            ),
            overview=PaperOverview(
                one_line_summary="稀疏注意力方法",
                core_method="块稀疏注意力",
            ),
        )
        await db.replace_paper_blocks(
            p1.id,
            [
                PaperBlock(
                    paper_id=p1.id,
                    block_id="b_0001",
                    order_index=0,
                    section_id="sec_1",
                    section_title="Method",
                    kind="paragraph",
                    en_html='<p>Attention <math alttext="\\Attn(Q,K,V)"><mi>A</mi></math>.</p>',
                    en_text='Attention <ph id="0"/>.',
                    en_plain="Attention.",
                    placeholders=[
                        PlaceholderItem(
                            id="0", kind="math", raw_html="<math><mi>A</mi></math>", latex="\\Attn(Q,K,V)"
                        )
                    ],
                )
            ],
        )

        p2 = await db.create_paper(
            canonical_key="arxiv:2505.00002",
            input_raw="2505.00002",
            input_kind="arxiv_id",
            title="Disaggregated Serving Paper",
            arxiv_id="2505.00002",
        )
        await db.update_paper(
            p2.id,
            brief=TranslationBrief(domain="Infra", summary_zh="提出分离式推理架构。"),
            overview=PaperOverview(
                one_line_summary="分离式推理系统",
                core_method="Prefill 与 Decode 分离",
            ),
        )
        return p1.id, p2.id

    p1_id, p2_id = _run_coro(client, seed_two_papers)

    # Formula explain
    f_res = client.post(
        "/api/ai/formula-explain",
        json={
            "paper_id": p1_id,
            "block_id": "b_0001",
            "latex": "\\Attn(Q, K, V) = \\mathrm{softmax}(QK^T / \\sqrt{d_k})V",
            "surrounding_text": "Standard scaled dot-product attention.",
        },
        headers=headers,
    )
    assert f_res.status_code == 200
    f_body = f_res.json()
    assert f_body["latex"]
    assert f_body["explanation_md"]

    # Cross-paper compare
    cmp_res = client.post(
        "/api/ai/compare",
        json={
            "paper_ids": [p1_id, p2_id],
            "dimensions": ["核心机制", "部署复杂度"],
            "focus_question": "对比两者的延迟优化路径",
        },
        headers=headers,
    )
    assert cmp_res.status_code == 200
    cmp_body = cmp_res.json()
    assert set(cmp_body["paper_ids"]) == {p1_id, p2_id}
    assert cmp_body["summary_md"] or cmp_body["rows"]

    # Companion Chat + Thread listing
    chat_res = client.post(
        "/api/chat/send",
        json={
            "paper_id": p1_id,
            "scope": "paper",
            "question": "请解释这篇文章的核心创新点",
        },
        headers=headers,
    )
    assert chat_res.status_code == 200
    tid = chat_res.json()["thread"]["id"]
    msgs = client.get(f"/api/chat/threads/{tid}/messages")
    assert msgs.status_code == 200
    assert len(msgs.json()) == 2

    # Blog generation
    blog_res = client.post(f"/api/papers/{p1_id}/blog", headers=headers)
    assert blog_res.status_code == 200
    assert blog_res.json()["blog_md"]


@pytest.mark.parametrize("payload", [{}, {"question": " \n"}, {"question": "x" * 8001}])
def test_chat_requires_a_nonblank_question_within_length_limit(
    api_env: tuple[TestClient, str, Path], payload: dict[str, str],
) -> None:
    client, token, _ = api_env
    response = client.post(
        "/api/chat/send", json={"paper_id": "pap_test", **payload}, headers=_auth_headers(token),
    )
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "question"]


@pytest.mark.parametrize("structured", [True, False])
def test_blog_route_returns_v3_or_legacy_markdown(
    api_env: tuple[TestClient, str, Path], monkeypatch: pytest.MonkeyPatch, structured: bool,
) -> None:
    client, token, _ = api_env
    db = _get_app_db(client)
    abstract = "The study compares repeated measurements under controlled conditions."
    markdown = "原文只比较了受控条件下的重复测量。"
    raw = json.dumps({
        "schema_version": 3,
        "verdict": {"headline": markdown},
        "action": {"must_read": [{"label": "Section 2", "why": "看实验如何控制变量", "ref": None}]},
    }, ensure_ascii=False) if structured else f"\n{markdown}\n"
    complete = AsyncMock(return_value=(raw, "mock"))
    monkeypatch.setattr(client.app.state.companion.llm, "complete", complete)

    async def seed() -> str:
        paper = await db.create_paper(
            canonical_key="pdf:output", input_raw="output.pdf", input_kind="pdf_upload", abstract_en=abstract,
        )
        await db.update_paper(paper.id, blog_md="Old cached result")
        return paper.id

    paper_url = f"/api/papers/{_run_coro(client, seed)}"
    headers = _auth_headers(token)
    cached = client.post(f"{paper_url}/blog", headers=headers)
    assert cached.json() == {"blog_md": "Old cached result", "insight": None}
    complete.assert_not_awaited()

    response = client.post(f"{paper_url}/blog", headers=headers, json={"force": True})
    assert response.status_code == 200
    body = response.json()
    assert body.keys() == {"blog_md", "insight"} and markdown in body["blog_md"]
    detail = client.get(paper_url)
    assert detail.status_code == 200
    assert detail.json()["insight"] == body["insight"] and detail.json()["blog_md"] == body["blog_md"]
    if structured:
        assert body["insight"]["schema_version"] == 3
        assert body["insight"]["verdict"]["headline"] == markdown
        pointer, = body["insight"]["action"]["must_read"]
        assert pointer == {"label": "Section 2", "why": "看实验如何控制变量", "block_id": None, "section_id": None}
        complete.assert_awaited_once()
    else:
        assert body == {"blog_md": markdown, "insight": None}
        assert complete.await_count == 2


def test_paper_detail_migrates_stored_v2_insight_without_rewriting_it(api_env: tuple[TestClient, str, Path]) -> None:
    client, _, _ = api_env
    db = _get_app_db(client)
    raw = json.dumps({
        "schema_version": 2,
        "triage": {"one_liner": "Legacy summary"},
        "reading_guide": {
            "load_bearing": [{"label": "Table 2", "why": "Compare costs", "block_id": "b_0001", "section_id": "results"}],
            "socratic_hooks": [{"question": "What changed?", "socratic_hint": "Retired field"}],
        },
    })

    async def seed() -> str:
        paper = await db.create_paper(canonical_key="pdf:legacy", input_raw="old.pdf", input_kind="pdf_upload")
        async with db.write_tx() as conn:
            await conn.execute("UPDATE papers SET insight_json = ? WHERE id = ?", (raw, paper.id))
        return paper.id

    async def stored_insight(paper_id: str) -> str:
        rows = await db._require_read_conn().execute_fetchall("SELECT insight_json FROM papers WHERE id = ?", (paper_id,))
        return rows[0]["insight_json"]

    paper_id = _run_coro(client, seed)
    response = client.get(f"/api/papers/{paper_id}")
    assert response.status_code == 200
    insight = response.json()["insight"]
    assert set(insight) == {"schema_version", "verdict", "visual", "insights", "reality_check", "action"}
    assert insight["schema_version"] == 3 and insight["verdict"]["headline"] == "Legacy summary"
    pointer, = insight["action"]["must_read"]
    assert pointer == {"label": "Table 2", "why": "Compare costs", "block_id": "b_0001", "section_id": "results"}
    assert _run_coro(client, stored_insight, paper_id) == raw


@pytest.mark.parametrize(
    "raw", ["{truncated", '{"schema_version":1,"triage":{}}', '{"legacy":true}', '{"triage":17}', ""],
)
def test_corrupt_insight_does_not_break_paper_get(
    api_env: tuple[TestClient, str, Path], caplog: pytest.LogCaptureFixture, raw: str,
) -> None:
    client, _, _ = api_env
    db = _get_app_db(client)

    async def seed() -> str:
        paper = await db.create_paper(canonical_key="pdf:old", input_raw="old.pdf", input_kind="pdf_upload")
        async with db.write_tx() as conn:
            await conn.execute(
                "UPDATE papers SET insight_json = ?, blog_md = ? WHERE id = ?", (raw, "Saved notes", paper.id),
            )
        return paper.id

    paper_id = _run_coro(client, seed)
    response = client.get(f"/api/papers/{paper_id}")
    assert response.status_code == 200
    assert response.json()["insight"] is None and response.json()["blog_md"] == "Saved notes"
    assert f"Ignoring invalid insight_json for paper {paper_id}" in caplog.text


def test_paper_starter_questions_route_backfills_caches_and_forces(
    api_env: tuple[TestClient, str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, token, _ = api_env
    db = _get_app_db(client)
    first = ["RULER 随上下文长度怎样变化？"]
    regenerated = ["128K 上下文的峰值显存是多少？"]
    complete = AsyncMock(
        side_effect=[
            (json.dumps({"suggested_questions": values}), "mock-companion")
            for values in (first, regenerated)
        ]
    )
    monkeypatch.setattr(client.app.state.llm_client, "complete", complete)

    async def seed() -> str:
        paper = await db.create_paper(
            canonical_key="arxiv:2608.00008", input_raw="2608.00008", input_kind="arxiv_id",
            title="Long Context Cache", abstract_en="We measure memory and RULER quality at 128K.",
        )
        return paper.id

    pid = _run_coro(client, seed)
    path = f"/api/papers/{pid}/suggested-questions"
    headers = _auth_headers(token)
    assert client.post(path).status_code == 403
    for _ in range(2):
        response = client.post(path, headers=headers)
        assert response.status_code == 200 and response.json() == {"questions": first}
    complete.assert_awaited_once()

    response = client.post(path, headers=headers, json={"force": True})
    assert response.status_code == 200 and response.json() == {"questions": regenerated}
    assert complete.await_count == 2
    paper = _run_coro(client, db.get_paper, pid)
    assert paper.brief is None and paper.suggested_questions == regenerated
    assert client.get(f"/api/papers/{pid}").json()["suggested_questions"] == regenerated
    assert client.post("/api/papers/pap_missing/suggested-questions", headers=headers).status_code == 404


@pytest.mark.parametrize(("action", "expected_type"), [
    ("resume", "ingest_and_translate"), ("retranslate", "retranslate_html"), ("force-ingest", "retranslate_html"),
])
@pytest.mark.parametrize("running", [False, True])
def test_explicit_translation_preempts_auto_dual_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str, expected_type: str, running: bool,
) -> None:
    app = create_app(data_dir=tmp_path, start_scheduler=running)
    scheduler = app.state.scheduler
    pdf_started = asyncio.Event()
    pdf_settled = asyncio.Event()

    async def pdf_pipeline(
        paper: Any, job_id: str, cancel_event: asyncio.Event, **kwargs: Any,
    ) -> None:
        assert kwargs["supplemental_pdf"]
        pdf_started.set()
        await cancel_event.wait()
        await asyncio.sleep(0.55)  # Simulate cooperative process cleanup taking longer than 0.5s.
        pdf_settled.set()
        raise asyncio.CancelledError

    async def explicit_pipeline(paper: Any, job: Any, cancel_event: asyncio.Event) -> None:
        assert pdf_settled.is_set()
        await cancel_event.wait()
        raise asyncio.CancelledError

    monkeypatch.setattr(scheduler, "_run_pdf_babeldoc_pipeline", pdf_pipeline)
    monkeypatch.setattr(scheduler, "_run_ingest_or_resume", explicit_pipeline)
    monkeypatch.setattr(scheduler, "_run_retranslate_html", explicit_pipeline)
    monkeypatch.setattr("backend.sources.resolve_input", AsyncMock(return_value=ResolvedInput(
        input_raw="2609.00030", input_kind="arxiv_id", canonical_key="arxiv:2609.00030",
    )))
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        db = _get_app_db(client)

        async def seed() -> tuple[str, str]:
            paper = await db.create_paper(
                canonical_key="arxiv:2609.00030", input_raw="2609.00030", input_kind="arxiv_id",
                available_modes=["html"],
            )
            await db.update_paper(paper.id, pipeline_state="completed", translated_blocks=2)
            job = await scheduler.enqueue_job(paper.id, job_type="fallback_babeldoc", payload={"auto": True})
            if running:
                await asyncio.wait_for(pdf_started.wait(), timeout=3)
            return paper.id, job.id

        paper_id, auto_id = _run_coro(client, seed)
        token = client.get("/api/bootstrap").json()["client_token"]
        headers = _auth_headers(token)
        if action == "force-ingest":
            response = client.post(
                "/api/papers/ingest", json={"inputs": ["2609.00030"], "force_retranslate": True}, headers=headers,
            )
            assert response.status_code == 200, response.text
            item = response.json()["items"][0]
            assert item["status"] == "queued" and item["job_id"] != auto_id
            queued = _run_coro(client, db.get_job, item["job_id"])
            assert queued.job_type == expected_type
        else:
            response = client.post(f"/api/papers/{paper_id}/{action}", headers=headers)
            assert response.status_code == 200, response.text
            assert response.json()["id"] != auto_id and response.json()["job_type"] == expected_type
        assert _run_coro(client, db.get_job, auto_id).status == "cancelled"
        assert pdf_settled.is_set() == running


def test_resume_conflicts_on_unsettled_pdf_preemption(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = create_app(data_dir=tmp_path, start_scheduler=False)
    scheduler = app.state.scheduler
    monkeypatch.setattr(scheduler, "cancel_paper_job", AsyncMock(return_value=False))
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        db = _get_app_db(client)

        async def seed() -> str:
            paper = await db.create_paper(canonical_key="arxiv:2609.00031", input_raw="2609.00031", input_kind="arxiv_id")
            await db.create_job(paper.id, job_type="fallback_babeldoc", payload={"auto": True})
            return paper.id

        paper_id = _run_coro(client, seed)
        token = client.get("/api/bootstrap").json()["client_token"]
        assert client.post(f"/api/papers/{paper_id}/resume", headers=_auth_headers(token)).status_code == 409
        assert _run_coro(client, db.get_active_job_for_paper, paper_id).job_type == "fallback_babeldoc"


def test_manual_pdf_fallback_cancels_pending_auto_enqueue(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path, start_scheduler=False)
    scheduler = app.state.scheduler
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        db = _get_app_db(client)

        async def seed() -> tuple[str, asyncio.Task[Any]]:
            paper = await db.create_paper(canonical_key="arxiv:2609.00032", input_raw="2609.00032", input_kind="arxiv_id")
            scheduler._start_background_task(
                scheduler._auto_dual_pdf_tasks, paper.id, asyncio.Event().wait(), name="pending-pdf",
            )
            return paper.id, scheduler._auto_dual_pdf_tasks[paper.id]

        paper_id, pending = _run_coro(client, seed)
        token = client.get("/api/bootstrap").json()["client_token"]
        response = client.post(f"/api/papers/{paper_id}/fallback-pdf", headers=_auth_headers(token))
        assert response.status_code == 200
        assert response.json()["job_type"] == "fallback_babeldoc" and response.json()["payload"] == {}
        assert pending.cancelled()


# ---------------------------------------------------------------------------
# 6. Bookmarklet Valid vs Invalid Token & Asset Path Traversal Rejection
# ---------------------------------------------------------------------------


def test_bookmarklet_token_validation_and_asset_path_traversal(
    api_env: tuple[TestClient, str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, token, tmp_path = api_env
    headers = _auth_headers(token)

    # Mock resolve/acquire so bookmarklet does not hit network
    async def fake_resolve(
        raw_input: str, *, upload_pdf_path: Path | None = None, data_dir: Path | None = None
    ) -> ResolvedInput:
        return ResolvedInput(
            input_raw=raw_input,
            input_kind="bookmarklet",
            canonical_key="arxiv:2506.00001",
            arxiv_id="2506.00001",
            arxiv_version="v1",
            doi=None,
            original_url=raw_input,
            pdf_url="https://arxiv.org/pdf/2506.00001v1.pdf",
            html_url="https://arxiv.org/html/2506.00001v1",
            origin_pdf_path=None,
            title_hint="Bookmarklet Paper",
            authors_hint=[],
        )

    import backend.sources as sources_pkg

    monkeypatch.setattr(sources_pkg, "resolve_input", fake_resolve)
    try:
        import backend.routes.papers as papers_route

        if hasattr(papers_route, "resolve_input"):
            monkeypatch.setattr(papers_route, "resolve_input", fake_resolve)
    except Exception:
        pass

    # Invalid payload token -> 403
    bad_bm = client.post(
        "/api/papers/bookmarklet",
        json={"url": "https://arxiv.org/abs/2506.00001", "token": "forged-token"},
        headers=headers,
    )
    assert bad_bm.status_code == 403

    # Missing X-PF-Token -> 403
    no_hdr_bm = client.post(
        "/api/papers/bookmarklet",
        json={"url": "https://arxiv.org/abs/2506.00001", "token": token},
    )
    assert no_hdr_bm.status_code == 403

    # Valid header + matching payload token -> accepted
    good_bm = client.post(
        "/api/papers/bookmarklet",
        json={"url": "https://arxiv.org/abs/2506.00001", "token": token},
        headers=headers,
    )
    assert good_bm.status_code == 200
    pid = good_bm.json()["paper_id"]
    assert pid is not None
    client.post(f"/api/papers/{pid}/cancel", headers=headers)

    # Asset path confinement & traversal rejection
    assets_dir = get_paper_assets_dir(pid, data_dir=tmp_path)
    assets_dir.mkdir(parents=True, exist_ok=True)
    (assets_dir / "fig1.png").write_bytes(b"\x89PNG\r\n\x1a\nOK")
    secret_sibling = assets_dir.parent / "secret.txt"
    secret_sibling.write_text("TOP_SECRET_DATA", encoding="utf-8")

    ok_asset = client.get(f"/api/papers/{pid}/assets/fig1.png")
    assert ok_asset.status_code == 200
    assert ok_asset.content == b"\x89PNG\r\n\x1a\nOK"

    for traversal in (
        "../secret.txt",
        "%2e%2e/secret.txt",
        "sub/../../secret.txt",
        "../../.client_token",
    ):
        resp = client.get(f"/api/papers/{pid}/assets/{traversal}")
        assert resp.status_code in {400, 403, 404}, f"Traversal {traversal!r} returned {resp.status_code}"
        assert "TOP_SECRET_DATA" not in resp.text
        assert token not in resp.text


def test_settings_mask_api_key_and_model_test_key_isolation(
    api_env: tuple[TestClient, str, Path],
) -> None:
    from backend.schemas import mask_api_key

    assert mask_api_key("") is None
    assert mask_api_key("   \t ") is None
    assert mask_api_key("short") == "••••"
    assert mask_api_key("123456789") == "••••"
    assert mask_api_key("1234567890") == "123••••7890"
    assert mask_api_key("sk-proj-secret-1234") == "sk-••••1234"

    client, token, _ = api_env
    headers = _auth_headers(token)
    secret_key = "sk-super-secret-live-9876"
    seen_settings: list[Any] = []

    async def fake_list_models(settings: Any = None) -> list[Any]:
        seen_settings.append(settings)
        return []

    client.app.state.llm_client.list_models = fake_list_models

    # Default state: no plaintext key, unconfigured
    boot0 = client.get("/api/bootstrap").json()
    assert "api_key" not in boot0["settings"]
    assert boot0["settings"]["api_key_configured"] is False
    assert boot0["settings"]["api_key_preview"] is None

    # Save real key -> PATCH, GET /api/settings, GET /api/bootstrap NEVER leak plaintext
    patched = client.patch(
        "/api/settings",
        json={"base_url": "https://api.example.com/v1", "api_key": secret_key},
        headers=headers,
    )
    assert patched.status_code == 200
    for resp_json, raw_text in (
        (patched.json(), patched.text),
        (client.get("/api/settings").json(), client.get("/api/settings").text),
        (client.get("/api/bootstrap").json()["settings"], client.get("/api/bootstrap").text),
    ):
        assert "api_key" not in resp_json
        assert secret_key not in raw_text
        assert resp_json["api_key_configured"] is True
        assert resp_json["api_key_preview"] == "sk-••••9876"

    # Short non-empty key masks to "••••"
    short_patch = client.patch("/api/settings", json={"api_key": "tinykey"}, headers=headers)
    assert short_patch.status_code == 200
    assert short_patch.json()["api_key_configured"] is True
    assert short_patch.json()["api_key_preview"] == "••••"
    assert "tinykey" not in short_patch.text

    # Restore full secret key for /api/models/test isolation checks
    assert client.patch("/api/settings", json={"api_key": secret_key}, headers=headers).status_code == 200

    # 1. Omitting api_key on matching base_url (even with trailing slash) uses stored key
    res_same = client.post(
        "/api/models/test",
        json={"base_url": "https://api.example.com/v1/"},
        headers=headers,
    )
    assert res_same.status_code == 200
    assert seen_settings[-1].api_key == secret_key

    # 2. Omitting api_key on a DIFFERENT base_url MUST NOT exfiltrate stored key
    for other_url in (
        "https://attacker.example/v1",
        "http://api.example.com/v1",
        "https://api.example.com/v2",
        "https://api.example.com:8443/v1",
    ):
        res_other = client.post("/api/models/test", json={"base_url": other_url}, headers=headers)
        assert res_other.status_code == 200
        assert seen_settings[-1].api_key == "", f"Stored key leaked to {other_url!r}"

    # 3. Explicit empty api_key="" on matching base_url uses "" (does not fall back)
    res_empty = client.post(
        "/api/models/test",
        json={"base_url": "https://api.example.com/v1", "api_key": ""},
        headers=headers,
    )
    assert res_empty.status_code == 200
    assert seen_settings[-1].api_key == ""

