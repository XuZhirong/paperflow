"""Phase-1 foundation unit tests: SQLite DB, FTS5 trigram + LIKE fallback, jobs, recovery, SSRF, and sanitizer."""

from __future__ import annotations

import asyncio
import os
import stat
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import respx
from bs4 import BeautifulSoup

from backend.db import ActiveJobExistsError, Database
from backend.schemas import (
    AnnotationCreate,
    CompareResult,
    PaperBlock,
    PlaceholderItem,
    SettingsUpdate,
    TocItem,
    TranslationBrief,
)
from backend.security import (
    FetchSizeLimitError,
    PlaceholderRestoreError,
    SSRFBlockedError,
    _check_direct_connection,
    get_or_create_client_token,
    is_allowed_host,
    is_allowed_origin,
    is_ip_public,
    render_translated_html,
    safe_fetch,
    sanitize_and_scope_css,
    sanitize_html,
    validate_request_security,
)
from backend.sources.dom_extractor import (
    extract_blocks_and_quality,
    extract_document_metadata,
    reconcile_toc_with_blocks,
)


@pytest.fixture
async def db(tmp_path: Path) -> Database:
    database = Database(tmp_path / "test_paperflow.db")
    await database.init_db()
    yield database
    await database.close()


# ---------------------------------------------------------------------------
# Database Initialization, Glossary Seeding & Settings Tests
# ---------------------------------------------------------------------------


async def test_last_opened_at_migration_preserves_existing_papers(db: Database) -> None:
    paper = await db.create_paper(canonical_key="arxiv:2609.1", input_raw="2609.1", input_kind="arxiv_id")
    async with db.write_tx() as conn:
        await conn.execute("ALTER TABLE papers DROP COLUMN last_opened_at")
        await conn.execute("DROP INDEX idx_papers_created_at")

    await db.init_db()
    assert await db.get_paper(paper.id) == paper
    async with db.write_tx() as conn:
        [column] = await conn.execute_fetchall(
            "SELECT type, [notnull] FROM pragma_table_info('papers') WHERE name = 'last_opened_at'"
        )
        assert tuple(column) == ("TEXT", 0)
        [index_column] = await conn.execute_fetchall(
            "SELECT name, [desc] FROM pragma_index_xinfo('idx_papers_created_at') WHERE [key] = 1"
        )
        assert tuple(index_column) == ("created_at", 1)

    opened = await db.update_paper(paper.id, mark_opened=True)
    assert opened is not None and opened.last_opened_at is not None
    await db.init_db()
    assert await db.get_paper(paper.id) == opened


async def test_update_paper_returns_written_values_during_an_older_read_snapshot(db: Database) -> None:
    paper = await db.create_paper(canonical_key="arxiv:2612.1", input_raw="2612.1", input_kind="arxiv_id")
    await db.create_paper(canonical_key="arxiv:2612.2", input_raw="2612.2", input_kind="arxiv_id")
    async with db._require_read_conn().execute("SELECT id FROM papers ORDER BY id") as cursor:
        assert await cursor.fetchone() is not None  # Keep the read snapshot open by leaving one row unread.
        updated = await db.update_paper(paper.id, stage_label="New stage")
        assert updated is not None and updated.stage_label == "New stage"

    assert await db.get_paper(paper.id) == updated


async def test_suggested_questions_migrate_and_preserve_missing_brief(db: Database) -> None:
    paper = await db.create_paper(canonical_key="arxiv:2609.1", input_raw="2609.1", input_kind="arxiv_id")
    async with db.write_tx() as conn:
        await conn.execute("ALTER TABLE papers DROP COLUMN suggested_questions_json")
        await conn.execute(
            "UPDATE papers SET brief_json = ? WHERE id = ?",
            ('{"suggested_questions":["Legacy question?"]}', paper.id),
        )

    await db.init_db()
    await db.init_db()
    migrated = await db.get_paper(paper.id)
    assert migrated is not None and migrated.brief is None
    assert migrated.suggested_questions == ["Legacy question?"]

    await db.set_paper_suggested_questions(paper.id, ["Updated question?"])
    async with db.write_tx() as conn:
        cur = await conn.execute(
            "SELECT brief_json, suggested_questions_json FROM papers WHERE id = ?", (paper.id,)
        )
        row = await cur.fetchone()
        assert row is not None and row["brief_json"] is None
        assert row["suggested_questions_json"] == '["Updated question?"]'
    updated = await db.update_paper(paper.id, brief=TranslationBrief(summary_zh="真实简报"))
    assert updated is not None and updated.brief is not None
    assert updated.brief.summary_zh == "真实简报"
    assert updated.brief.suggested_questions == updated.suggested_questions == ["Updated question?"]


async def test_db_init_seeds_curated_glossary_and_wal_mode(db: Database) -> None:
    terms = await db.list_glossary_terms()
    assert len(terms) >= 80
    categories = {t.category for t in terms}
    assert {"LLM", "Agent", "Infra", "RecSys"}.issubset(categories)

    # Verify idempotent re-init does not duplicate terms
    await db.init_db()
    terms_after = await db.list_glossary_terms()
    assert len(terms_after) == len(terms)

    # Verify WAL mode and foreign_keys are active
    conn = db._require_read_conn()
    journal_mode = (await (await conn.execute("PRAGMA journal_mode")).fetchone())[0]
    fk_enabled = (await (await conn.execute("PRAGMA foreign_keys")).fetchone())[0]
    assert journal_mode.lower() == "wal"
    assert fk_enabled == 1

    # Verify per-stage model selection settings persistence
    updated = await db.update_settings(
        SettingsUpdate(
            default_model="gpt-5.2",
            prescan_model="gemini-2.5-pro",
            polish_model="gpt-5.2",
            llm_concurrency=8,
        )
    )
    assert updated.resolve_model("prescan") == "gemini-2.5-pro"
    assert updated.resolve_model("translate") == "gpt-5.2"
    assert updated.resolve_model("polish") == "gpt-5.2"
    reloaded = await db.get_settings()
    assert reloaded.llm_concurrency == 8
    assert reloaded.prescan_model == "gemini-2.5-pro"


# ---------------------------------------------------------------------------
# FTS5 Trigram Chinese Search + 1-2 Char LIKE Fallback
# ---------------------------------------------------------------------------


async def test_fts5_trigram_chinese_and_short_like_fallback(db: Database) -> None:
    paper = await db.create_paper(
        canonical_key="arxiv:2612.35428",
        input_raw="https://arxiv.org/abs/2612.35428",
        input_kind="arxiv_url",
        title="Scaling Test-Time Compute with Speculative Decoding",
        arxiv_id="2612.35428",
    )
    blocks = [
        PaperBlock(
            paper_id=paper.id,
            block_id="b_0001",
            order_index=0,
            section_id="sec_1",
            section_title="Introduction",
            kind="paragraph",
            en_html="<p>We study KV Cache compression and sparse attention mechanisms.</p>",
            en_text="We study KV Cache compression and sparse attention mechanisms.",
            en_plain="We study KV Cache compression and sparse attention mechanisms.",
        ),
        PaperBlock(
            paper_id=paper.id,
            block_id="b_0002",
            order_index=1,
            section_id="sec_2",
            section_title="Method",
            kind="paragraph",
            en_html="<p>Disaggregated serving separates prefill from decode nodes.</p>",
            en_text="Disaggregated serving separates prefill from decode nodes.",
            en_plain="Disaggregated serving separates prefill from decode nodes.",
        ),
    ]
    await db.replace_paper_blocks(paper.id, blocks)
    await db.update_block_draft(
        paper.id,
        "b_0001",
        draft_zh="本文研究稀疏注意力机制与 KV Cache 显存压缩策略。",
        draft_zh_html="<p>本文研究稀疏注意力机制与 KV Cache 显存压缩策略。</p>",
    )
    await db.update_block_draft(
        paper.id,
        "b_0002",
        draft_zh="分离式推理架构将预填充与解码节点解耦，显著降低尾延迟。",
        draft_zh_html="<p>分离式推理架构将预填充与解码节点解耦，显著降低尾延迟。</p>",
    )
    await db.reindex_paper_fts(paper.id)

    # >= 3 Chinese chars -> FTS5 trigram match
    res_zh = await db.search("稀疏注意力")
    assert res_zh.match_mode == "fts5_trigram"
    assert res_zh.total >= 1
    assert any(h.block_id == "b_0001" and h.field == "zh" for h in res_zh.hits)

    # >= 3 English chars -> FTS5 trigram match
    res_en = await db.search("Disaggregated")
    assert res_en.match_mode == "fts5_trigram"
    assert any(h.block_id == "b_0002" and h.field == "en" for h in res_en.hits)

    # 2-char Chinese query -> automatic LIKE fallback
    res_short_zh = await db.search("解耦")
    assert res_short_zh.match_mode == "like_fallback"
    assert any(h.block_id == "b_0002" and h.field == "zh" for h in res_short_zh.hits)

    # 2-char English query -> automatic LIKE fallback
    res_short_en = await db.search("KV")
    assert res_short_en.match_mode == "like_fallback"
    assert any(h.block_id == "b_0001" for h in res_short_en.hits)

    # Verify annotation creation & search indexing + polish application safety
    ann = await db.create_annotation(
        paper.id,
        AnnotationCreate(
            block_id="b_0001",
            target_lang="zh",
            text_version=2,
            start_offset=4,
            end_offset=9,
            selected_text="稀疏注意力",
            prefix="本文研究",
            suffix="机制与",
            color="blue",
            note_md="重点关注算子融合实现",
        ),
    )
    assert ann.id.startswith("ann_")
    res_note = await db.search("算子融合")
    assert any(h.field == "note" and h.block_id == "b_0001" for h in res_note.hits)

    # Polish does not overwrite active draft until explicitly applied
    pol = await db.update_block_polished(
        paper.id,
        "b_0001",
        polished_zh="本文系统研究了稀疏注意力机制及 KV Cache 显存压缩策略。",
        polished_zh_html="<p>本文系统研究了稀疏注意力机制及 KV Cache 显存压缩策略。</p>",
        apply_immediately=False,
    )
    assert pol is not None
    assert pol.active_zh_version == "draft"
    applied = await db.apply_polished_blocks(paper.id)
    assert applied == 1
    pol_after = await db.get_block(paper.id, "b_0001")
    assert pol_after is not None
    assert pol_after.active_zh_version == "polished"


# ---------------------------------------------------------------------------
# Job Partial Unique Index & Crash Self-Healing
# ---------------------------------------------------------------------------


async def test_job_partial_unique_index_and_crash_recovery(db: Database) -> None:
    paper = await db.create_paper(
        canonical_key="arxiv:2501.00001",
        input_raw="2501.00001",
        input_kind="arxiv_id",
        title="Test Paper",
        arxiv_id="2501.00001",
    )
    await db.replace_paper_blocks(
        paper.id,
        [
            PaperBlock(
                paper_id=paper.id,
                block_id="b_0001",
                order_index=0,
                en_html="<p>Hello world.</p>",
                en_text="Hello world.",
                en_plain="Hello world.",
                status="translating",
            )
        ],
    )

    job1 = await db.create_job(paper.id, job_type="ingest_and_translate")
    assert job1.status == "queued"

    # Second active job for the same paper MUST be rejected by partial unique index
    with pytest.raises(ActiveJobExistsError):
        await db.create_job(paper.id, job_type="retranslate_html")

    # Claim job -> transitions to running; still blocks second active job
    claimed = await db.claim_next_queued_job()
    assert claimed is not None and claimed.id == job1.id and claimed.status == "running"
    with pytest.raises(ActiveJobExistsError):
        await db.create_job(paper.id, job_type="retranslate_html")

    # Simulate restart crash recovery
    recovered = await db.recover_interrupted_jobs()
    assert recovered == 1

    job1_after = await db.get_job(job1.id)
    paper_after = await db.get_paper(paper.id)
    blk_after = await db.get_block(paper.id, "b_0001")
    assert job1_after is not None and job1_after.status == "interrupted"
    assert paper_after is not None and paper_after.pipeline_state == "interrupted"
    assert blk_after is not None and blk_after.status == "pending"

    # Once interrupted, a new resume job can be created cleanly without deadlocking!
    job2 = await db.create_job(paper.id, job_type="ingest_and_translate")
    assert job2.status == "queued"


# ---------------------------------------------------------------------------
# Security: Token, Host/Origin Guards, SSRF `safe_fetch`, HTML/CSS Sanitizer
# ---------------------------------------------------------------------------


def test_client_token_and_request_guards(tmp_path: Path) -> None:
    token_path = tmp_path / ".client_token"
    tok1 = get_or_create_client_token(token_path)
    tok2 = get_or_create_client_token(token_path)
    assert tok1 == tok2
    assert len(tok1) >= 32
    mode = stat.S_IMODE(os.stat(token_path).st_mode)
    assert mode == 0o600

    assert is_allowed_host("127.0.0.1:8765")
    assert is_allowed_host("localhost:8765")
    assert not is_allowed_host("evil.com:8765")
    assert not is_allowed_host("127.0.0.1.evil.com")

    assert is_allowed_origin("http://127.0.0.1:8765", "127.0.0.1:8765")
    assert not is_allowed_origin("http://evil.com", "127.0.0.1:8765")
    assert not is_allowed_origin("http://127.0.0.1:9999", "127.0.0.1:8765")

    ok, code, _ = validate_request_security(
        method="POST",
        path="/api/papers/ingest",
        host_header="127.0.0.1:8765",
        origin_header="http://127.0.0.1:8765",
        token_header=tok1,
        expected_token=tok1,
    )
    assert ok and code == 200

    ok_no_tok, code_no_tok, _ = validate_request_security(
        method="POST",
        path="/api/papers/ingest",
        host_header="127.0.0.1:8765",
        origin_header="http://127.0.0.1:8765",
        token_header=None,
        expected_token=tok1,
    )
    assert not ok_no_tok and code_no_tok == 403


def test_is_ip_public_blocks_private_loopback_and_ipv6_mapped() -> None:
    assert is_ip_public("93.184.216.34")
    assert is_ip_public("2606:2800:220:1:248:1893:25c8:1946")
    for blocked in (
        "127.0.0.1",
        "10.0.0.1",
        "172.16.0.5",
        "192.168.1.10",
        "169.254.169.254",
        "100.64.0.1",
        "198.18.16.46",
        "0.0.0.0",
        "::1",
        "fc00::1",
        "fe80::1",
        "::ffff:127.0.0.1",
        "::ffff:169.254.169.254",
        "::ffff:10.0.0.8",
    ):
        assert not is_ip_public(blocked), f"Expected {blocked} to be blocked"


async def test_safe_fetch_blocks_ssrf_redirects_and_oversized_bodies() -> None:
    # Direct private IP / localhost blocked before network call
    with pytest.raises(SSRFBlockedError):
        await safe_fetch("http://127.0.0.1:8765/api/bootstrap")
    with pytest.raises(SSRFBlockedError):
        await safe_fetch("http://[::ffff:127.0.0.1]/secret")
    with pytest.raises(SSRFBlockedError):
        await safe_fetch("http://169.254.169.254/latest/meta-data/")
    with pytest.raises(SSRFBlockedError):
        await safe_fetch("http://198.18.16.46/direct-fake-ip")
    with pytest.raises(SSRFBlockedError):
        await safe_fetch("file:///etc/passwd")

    # Hop-by-hop redirect to private IP MUST be blocked; TUN Fake-IP for public FQDN is allowed
    async def fake_resolver(host: str, port: int) -> list[str]:
        if host == "public.example":
            return ["93.184.216.34"]
        if host == "tun.arxiv.org":
            return ["198.18.16.46"]
        if host == "internal.example":
            return ["10.0.0.42"]
        return ["93.184.216.34"]

    with respx.mock(assert_all_called=False) as router:
        router.get("https://public.example/start").mock(
            return_value=httpx.Response(302, headers={"Location": "http://internal.example/admin"})
        )
        router.get("https://public.example/ok").mock(
            return_value=httpx.Response(200, content=b"hello paper", headers={"Content-Type": "text/html"})
        )
        router.get("https://tun.arxiv.org/abs/2511.14460").mock(
            return_value=httpx.Response(200, content=b"tun ok", headers={"Content-Type": "text/html"})
        )
        router.get("https://public.example/huge").mock(
            return_value=httpx.Response(200, content=b"A" * 2048)
        )

        async with httpx.AsyncClient(follow_redirects=False) as client:
            with pytest.raises(SSRFBlockedError):
                await safe_fetch("https://public.example/start", client=client, resolver=fake_resolver)

            tun_res = await safe_fetch("https://tun.arxiv.org/abs/2511.14460", client=client, resolver=fake_resolver)
            assert tun_res.status_code == 200 and tun_res.content == b"tun ok"

            res = await safe_fetch("https://public.example/ok", client=client, resolver=fake_resolver)
            assert res.status_code == 200
            assert res.content == b"hello paper"

            with pytest.raises(FetchSizeLimitError):
                await safe_fetch(
                    "https://public.example/huge",
                    client=client,
                    max_bytes=512,
                    resolver=fake_resolver,
                )


async def test_safe_fetch_strips_credentials_after_cross_origin_redirect_and_caps_total_time() -> None:
    async def public_dns(_host: str, _port: int) -> list[str]:
        return ["93.184.216.34"]

    seen: list[httpx.Request] = []

    async def redirect(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.host == "source.example":
            target = "/same-origin" if request.url.path == "/start" else "https://other.example/end"
            return httpx.Response(302, headers={"Location": target})
        return httpx.Response(200, text="paper")

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(redirect),
        auth=("paperflow", "test-password"),
        headers={"Cookie": "session=test-cookie", "X-Api-Key": "test-key", "Accept": "text/plain"},
    ) as client:
        result = await safe_fetch("https://source.example/start", client=client, resolver=public_dns)
    assert result.content == b"paper"
    for req in seen[:2]:
        assert all(header in req.headers for header in ("authorization", "cookie", "x-api-key"))
    assert all(header not in seen[2].headers for header in ("authorization", "cookie", "x-api-key"))
    assert seen[2].headers["accept"] == "text/plain" and seen[2].headers["host"] == "other.example"

    class Drip(httpx.AsyncByteStream):
        async def __aiter__(self):
            for _ in range(100):
                await asyncio.sleep(0.005)
                yield b"x"

    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=Drip()))) as client:
        with pytest.raises(TimeoutError):
            await safe_fetch("https://source.example/slow", client=client, resolver=public_dns, timeout=0.04)


@pytest.mark.parametrize(("peer", "allowed"), [
    ("1.1.1.1", True), ("127.0.0.1", False), ("10.0.0.5", False), ("::ffff:127.0.0.1", False),
])
async def test_safe_fetch_checks_actual_peer_and_allows_rotating_public_ips(peer: str, allowed: bool) -> None:
    resolve = AsyncMock(return_value=["93.184.216.34"])
    stream = SimpleNamespace(get_extra_info=lambda _: (peer, 443), aclose=AsyncMock())

    async def request(req: httpx.Request) -> httpx.Response:
        trace = req.extensions["trace"]
        await trace("connection.connect_tcp.started", {"host": "checked.example", "port": 443})
        await trace("connection.connect_tcp.complete", {"return_value": stream})
        return httpx.Response(200, text="paper")

    async with httpx.AsyncClient(transport=httpx.MockTransport(request)) as client:
        pending = safe_fetch("https://checked.example/paper", client=client, resolver=resolve)
        if allowed:
            assert (await pending).content == b"paper"
            stream.aclose.assert_not_awaited()
        else:
            with pytest.raises(SSRFBlockedError):
                await pending
            stream.aclose.assert_awaited_once()
    resolve.assert_awaited_once_with("checked.example", 443)


async def test_safe_fetch_peer_check_does_not_treat_proxy_as_target() -> None:
    trace = _check_direct_connection(httpx.URL("https://checked.example/paper"))
    await trace("connection.connect_tcp.started", {"host": "checked.example", "port": 8080})
    stream = SimpleNamespace(get_extra_info=lambda _: ("127.0.0.1", 8080), aclose=AsyncMock())
    await trace("connection.connect_tcp.complete", {"return_value": stream})
    stream.aclose.assert_not_awaited()


@pytest.mark.parametrize("scheme", ["http", "https"])
async def test_safe_fetch_default_client_honors_environment_proxy(
    monkeypatch: pytest.MonkeyPatch, scheme: str,
) -> None:
    seen = []

    async def proxy(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            headers = await reader.readuntil(b"\r\n\r\n")
            seen.append(headers.split(b"\r\n", 1)[0])
            if scheme == "http":
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\npaper")
            else:
                writer.write(b"HTTP/1.1 502 Fixture\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
        monkeypatch.delenv(key, raising=False)
        monkeypatch.delenv(key.lower(), raising=False)
    server = await asyncio.start_server(proxy, "127.0.0.1", 0)
    monkeypatch.setenv(f"{scheme.upper()}_PROXY", f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}")
    resolve = AsyncMock(return_value=["93.184.216.34"])
    async with server:
        pending = safe_fetch(f"{scheme}://checked.example/paper", resolver=resolve, timeout=2)
        if scheme == "http":
            assert (await pending).content == b"paper"
            assert seen == [b"GET http://checked.example/paper HTTP/1.1"]
        else:
            with pytest.raises(httpx.ProxyError, match="502"):
                await pending
            assert seen == [b"CONNECT checked.example:443 HTTP/1.1"]
    resolve.assert_awaited_once_with("checked.example", 80 if scheme == "http" else 443)


async def test_list_papers_matches_exact_json_tag_and_empty_polish_does_nothing(db: Database) -> None:
    tag = 'input "quoted" %'
    tagged = await db.create_paper(
        canonical_key="test:a", input_raw="a", input_kind="pdf_upload", tags=[tag],
    )
    await db.create_paper(canonical_key="test:b", input_raw="b", input_kind="pdf_upload", tags=[tag + " more"])
    found = await db.list_papers(tag=tag)
    assert [paper.id for paper in found] == [tagged.id]
    block = PaperBlock(
        paper_id=tagged.id, block_id="b_1", order_index=0, kind="paragraph", en_html="<p>Paper</p>", en_text="Paper",
        draft_zh="初稿", draft_zh_html="初稿", polished_zh="终稿", polished_zh_html="终稿", status="polished",
    )
    await db.replace_paper_blocks(tagged.id, [block], preserve_translation_state=True)
    assert await db.apply_polished_blocks(tagged.id, block_ids=[]) == 0
    assert (await db.list_blocks(tagged.id))[0].active_zh_version == "draft"
    assert await db.apply_polished_blocks(tagged.id) == 1


def test_duplicate_toc_ids_keep_counts_for_their_own_blocks() -> None:
    blocks = [
        PaperBlock(
            paper_id="pap_counts", block_id=f"b_{i}", order_index=i, section_id="duplicated",
            section_level=1, kind="heading" if i in {0, 2} else "paragraph",
            en_html="<p>Text</p>", en_text=f"Content {i}", en_plain=f"Content {i}", draft_zh="译文" if i in {1, 3, 4} else None,
        )
        for i in range(5)
    ]
    first, second = reconcile_toc_with_blocks(blocks)
    assert first.section_id != second.section_id
    assert (first.total_count, first.translated_count) == (2, 1)
    assert (second.total_count, second.translated_count) == (3, 2)


def test_latexml_masthead_preserves_title_images_without_alt_text_or_preamble() -> None:
    html = r"""
    <article class="ltx_document">
      <div class="ltx_para"><p class="ltx_p"><span class="undefined">\correspondence</span>
        <span class="undefined">\checkdata</span></p></div>
      <p>Conference note <span class="undefined">\keepnote</span>.</p>
      <h1 class="ltx_title_document"><span><img src="/api/papers/pap_masthead/assets/logo.png"
        alt="[Uncaptioned image]"></span> Agent-R1: A Unified Framework</h1>
      <section id="method">
        <h2><img src="/api/papers/pap_masthead/assets/icon.png" alt="Workflow logo"> Method</h2>
        <p>We evaluate <img src="/api/papers/pap_masthead/assets/mark.png"
          alt="[Uncaptioned image]"> three stages.</p>
        <p><span class="undefined">\bodymacro</span></p>
      </section>
    </article>
    """
    blocks, toc, report = extract_blocks_and_quality("pap_masthead", html, source_kind="arxiv_html")
    assert report.passed
    assert [block.en_plain for block in blocks] == [
        "Agent-R1: A Unified Framework",
        "Method",
        "We evaluate three stages.",
        r"\bodymacro",
    ]
    assert extract_document_metadata(html)["title"] == "Agent-R1: A Unified Framework"
    assert toc[0].title_en == "Method"

    title = next(block for block in blocks if block.kind == "title")
    assert '[Uncaptioned image]' in title.en_html
    assert '<ph id="0"/>' in title.en_text
    rendered = render_translated_html('<ph id="0"/> Agent-R1：统一框架', title.placeholders)
    assert "<img" in rendered and "Agent-R1：统一框架" in rendered


def test_pre_title_svg_survives_but_media_with_surrounding_prose_does_not() -> None:
    html = """
    <article>
      <nav><h1>Site navigation title</h1></nav>
      <p><img src="banner.png"> Conference banner</p>
      <div class="ltx_figure"><img src="teaser.png"><p class="ltx_caption">Teaser</p></div>
      <div><span><svg id="emblem"><title>Lab emblem</title><path d="M0 0 L5 5"/></svg></span></div>
      <h1>Paper Title</h1>
      <p>Body paragraph.</p>
    </article>
    """
    blocks, _, _ = extract_blocks_and_quality("pap_svg", html, source_kind="html_direct")
    assert [(b.kind, b.dom_tag) for b in blocks] == [
        ("passthrough", "svg"), ("title", "h1"), ("paragraph", "p"),
    ]
    assert blocks[0].dom_attrs["id"] == "emblem" and "<path" in blocks[0].en_html


def test_html_css_sanitizer_and_placeholder_renderer() -> None:
    dirty = """
    <div onclick="alert(1)" class="ltx_p">
      <script>alert('xss')</script>
      <iframe src="https://evil.com"></iframe>
      <object data="x.swf"></object>
      <embed src="x.swf"/>
      <base href="https://evil.com/"/>
      <meta http-equiv="refresh" content="0;url=https://evil.com"/>
      <a href="javascript:alert(2)" onmouseover="evil()">Bad Link</a>
      <a href="#sec2">Section 2</a>
      <math alttext="x^2"><msup><mi>x</mi><mn>2</mn></msup></math>
      <svg viewBox="0 0 100 50">
        <script>evilSvg()</script>
        <foreignObject><body>bad</body></foreignObject>
        <path d="M0 0 L10 10" onload="evil()"/>
      </svg>
    </div>
    """
    clean = sanitize_html(dirty)
    for forbidden in (
        "<script",
        "<iframe",
        "<object",
        "<embed",
        "<base",
        "<meta",
        "foreignobject",
        "onclick",
        "onmouseover",
        "onload",
        "javascript:",
    ):
        assert forbidden not in clean.lower()

    # Safe MathML, SVG path, viewBox, and safe anchor preserved
    assert "<math" in clean and "<msup>" in clean
    assert 'href="#sec2"' in clean
    assert 'viewBox="0 0 100 50"' in clean
    assert "<path" in clean

    # CSS scoping under .paper-canvas & stripping global pollution
    raw_css = """
    @import url("https://evil.com/x.css");
    html, body, :root { position: fixed; overflow: hidden; color: #222; }
    .ltx_p { margin: 8px 0; background: url("https://evil.com/track.png"); }
    @media (max-width: 800px) { .ltx_table { font-size: 12px; } }
    """
    scoped = sanitize_and_scope_css(raw_css, ".paper-canvas")
    assert "@import" not in scoped
    assert "evil.com" not in scoped
    assert "position: fixed" not in scoped
    assert "overflow: hidden" not in scoped
    assert ".paper-canvas { color: #222; }" in scoped or ".paper-canvas, .paper-canvas" in scoped
    assert ".paper-canvas .ltx_p { margin: 8px 0; }" in scoped
    assert "@media (max-width: 800px)" in scoped
    assert ".paper-canvas .ltx_table { font-size: 12px; }" in scoped

    # Safe placeholder rendering escapes raw < > & before restoring sanitized fragments
    placeholders = [
        PlaceholderItem(
            id="0",
            kind="math",
            raw_html='<math><mi>x</mi></math>',
            summary="x",
            latex="x",
        )
    ]
    rendered = render_translated_html(
        '当 a < b 且 x > 0 时，<script>bad</script> 对应 <ph id="0"/>。',
        placeholders,
    )
    assert "&lt;script&gt;bad&lt;/script&gt;" in rendered
    assert "a &lt; b" in rendered
    assert "<math><mi>x</mi></math>" in rendered

    with pytest.raises(PlaceholderRestoreError):
        render_translated_html("丢失占位符的译文", placeholders)


def test_sanitize_html_nested_elements_inside_forbidden_tags() -> None:
    """Regression test: decomposing outer forbidden tags must not crash on nested descendants."""
    nested_html = """
    <section class="ltx_section">
      <p>Keep this leading prose.</p>
      <form action="/search" class="arxiv-form">
        <div class="field">
          <label for="q"><span class="lbl">Search</span></label>
          <input id="q" type="text" value="test"/>
          <button type="submit"><svg viewBox="0 0 16 16"><path d="M1 1"/></svg></button>
        </div>
      </form>
      <script type="application/json">{"nested": "<div><span>x</span></div>"}</script>
      <iframe src="https://evil.example"><p><span>fallback</span></p></iframe>
      <object data="a.swf"><param name="x" value="y"/><div>fallback</div></object>
      <svg viewBox="0 0 120 80">
        <foreignObject width="100" height="50">
          <div class="fo-inner"><p onclick="evil()"><span>Nested HTML in SVG</span></p></div>
        </foreignObject>
        <script><span>ignored</span></script>
        <g class="diagram"><rect width="20" height="10" fill="currentColor"/></g>
      </svg>
      <p>Keep this trailing prose.</p>
    </section>
    """
    clean = sanitize_html(nested_html)
    assert "Keep this leading prose." in clean
    assert "Keep this trailing prose." in clean
    assert "<rect" in clean
    assert 'viewBox="0 0 120 80"' in clean
    for stripped in (
        "<form",
        "<button",
        "<input",
        "arxiv-form",
        "<script",
        "<iframe",
        "<object",
        "foreignobject",
        "fo-inner",
        "Nested HTML in SVG",
    ):
        assert stripped.lower() not in clean.lower()


@pytest.mark.parametrize("tag", [
    "use", "mask", "pattern", "marker", "symbol", "linearGradient", "radialGradient",
    "filter", "textPath", "mpath", "tref", "altGlyph", "glyphRef", "svg", "rect",
])
def test_svg_non_link_hrefs_must_point_to_local_fragments(tag: str) -> None:
    html = f"""<svg>
      <{tag} id="remote" href="https://example.org/probe.svg#shape" xlink:href="//example.org/probe.svg#shape"/>
      <{tag} id="local" href="#local.shape" xlink:href="#local.shape"/>
      <a id="link" xlink:href="https://example.org/paper"><text>Reference</text></a>
    </svg>"""
    soup = BeautifulSoup(sanitize_html(html), "lxml")
    assert soup.select_one("#remote").attrs == {"id": "remote"}
    assert soup.select_one("#local")["href"] == soup.select_one("#local")["xlink:href"] == "#local.shape"
    assert soup.select_one("#link")["xlink:href"] == "https://example.org/paper"


@pytest.mark.parametrize("tag", ["image", "feImage"])
def test_svg_image_urls_only_allow_paper_assets_and_raster_data(tag: str) -> None:
    asset = "/api/papers/pap_svg/assets/figure.png?v=123"
    raster = "data:image/png;base64,aW1n"
    html = f"""<svg><filter>
      <{tag} id="bad" href="https://example.org/probe.png" xlink:href="data:image/svg+xml;base64,PHN2Zz4="
        src="{asset}" srcset="{asset} 2x"/>
      <{tag} id="local" href="{asset}" xlink:href="{raster}"/>
    </filter></svg>"""
    soup = BeautifulSoup(sanitize_html(html), "lxml")
    assert soup.select_one("#bad").attrs == {"id": "bad"}
    assert soup.select_one("#local")["href"] == asset
    assert soup.select_one("#local")["xlink:href"] == raster


@pytest.mark.parametrize("attr", [
    "fill", "stroke", "filter", "mask", "clip-path", "marker-start", "marker-mid", "marker-end", "cursor",
])
def test_svg_presentation_urls_must_be_same_document_references(attr: str) -> None:
    html = rf"""<svg>
      <path id="remote" {attr}="url(#local.shape) URL(https://example.org/probe.svg)"/>
      <path id="relative" {attr}="url(./probe.svg#shape)"/>
      <path id="data" {attr}="url(data:image/svg+xml;base64,PHN2Zz4=)"/>
      <path id="escaped" {attr}="u\72l(https://example.org/probe.svg)"/>
      <path id="local" {attr}="url( '#local.shape' )"/>
    </svg>"""
    soup = BeautifulSoup(sanitize_html(html), "lxml")
    for elem_id in ("remote", "relative", "data", "escaped"):
        assert attr not in soup.select_one(f"#{elem_id}").attrs
    assert soup.select_one("#local")[attr] == "url( '#local.shape' )"


async def test_write_tx_rolls_back_cleanly_on_cancelled_error(db: Database) -> None:
    """P0 regression: CancelledError inside write_tx must roll back and leave DB writable."""
    entered = asyncio.Event()
    gate = asyncio.Event()

    async def cancelled_writer() -> None:
        async with db.write_tx() as conn:
            await conn.execute(
                """
                INSERT INTO papers (
                    id, canonical_key, input_raw, input_kind, title, created_at, updated_at
                ) VALUES ('pap_cancel', 'arxiv:9999.00001', '9999.00001', 'arxiv_id', 'Uncommitted', '2026-01-01', '2026-01-01')
                """
            )
            entered.set()
            await gate.wait()

    task = asyncio.create_task(cancelled_writer())
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert not db._require_write_conn().in_transaction
    assert await db.get_paper("pap_cancel") is None

    # Subsequent writes MUST succeed without 'cannot start a transaction within a transaction'
    paper = await db.create_paper(
        canonical_key="arxiv:9999.00002",
        input_raw="9999.00002",
        input_kind="arxiv_id",
        title="Recovered Write",
    )
    assert paper.title == "Recovered Write"


async def test_write_tx_rolls_back_when_cancelled_during_begin_immediate(db: Database) -> None:
    """Codex P1 regression: cancellation during BEGIN IMMEDIATE must roll back and never wedge _write_conn."""
    conn = db._require_write_conn()
    real_execute = conn.execute
    cancelled_once = False

    async def _cancel_after_begin(sql: str, *args: Any, **kwargs: Any) -> Any:
        nonlocal cancelled_once
        cursor = await real_execute(sql, *args, **kwargs)
        if not cancelled_once and sql.strip().upper() == "BEGIN IMMEDIATE":
            cancelled_once = True
            raise asyncio.CancelledError("cancelled right as BEGIN IMMEDIATE settled")
        return cursor

    conn.execute = _cancel_after_begin  # type: ignore[method-assign]
    try:
        with pytest.raises(asyncio.CancelledError):
            async with db.write_tx():
                pass
    finally:
        conn.execute = real_execute  # type: ignore[method-assign]

    assert cancelled_once is True
    assert not conn.in_transaction
    recovered = await db.create_paper(
        canonical_key="arxiv:9999.00003",
        input_raw="9999.00003",
        input_kind="arxiv_id",
        title="Recovered After BEGIN Cancel",
    )
    assert recovered.title == "Recovered After BEGIN Cancel"


async def test_apply_polished_blocks_refreshes_metadata_toc_fts_and_guards_empty(
    db: Database,
) -> None:
    """P1 regression: apply_polished_blocks updates title/abstract/toc/FTS and guards 0-polished state."""
    paper = await db.create_paper(
        canonical_key="arxiv:2612.99999",
        input_raw="2612.99999",
        input_kind="arxiv_id",
        title="Adaptive Sparse Routing",
        abstract_en="We introduce adaptive sparse routing.",
    )
    await db.update_paper(
        paper.id,
        toc=[
            TocItem(
                section_id="sec_1",
                title_en="1 Introduction",
                title_zh="1 引言初译",
                level=1,
                first_block_id="b_0003",
            )
        ],
    )
    await db.replace_paper_blocks(
        paper.id,
        [
            PaperBlock(
                paper_id=paper.id,
                block_id="b_0001",
                order_index=0,
                kind="title",
                en_html="<h1>Adaptive Sparse Routing</h1>",
                en_text='<ph id="0"/> Adaptive Sparse Routing',
                en_plain="Adaptive Sparse Routing",
                placeholders=[PlaceholderItem(
                    id="0", kind="inline_html", raw_html='<img alt="Routing logo" src="logo.png">',
                    summary="Routing logo",
                )],
            ),
            PaperBlock(
                paper_id=paper.id,
                block_id="b_0002",
                order_index=1,
                kind="abstract",
                en_html="<p>We introduce adaptive sparse routing.</p>",
                en_text="We introduce adaptive sparse routing.",
                en_plain="We introduce adaptive sparse routing.",
            ),
            PaperBlock(
                paper_id=paper.id,
                block_id="b_0003",
                order_index=2,
                section_id="sec_1",
                section_title="1 Introduction",
                kind="heading",
                en_html="<h2>1 Introduction</h2>",
                en_text="1 Introduction",
                en_plain="1 Introduction",
            ),
        ],
    )

    # Calling apply_polished_blocks before any block is polished must NOT set polish_applied=True
    assert await db.apply_polished_blocks(paper.id) == 0
    before = await db.get_paper(paper.id)
    assert before is not None and not before.polish_applied

    await db.update_block_draft(
        paper.id, "b_0001", draft_zh="自适应稀疏路由初稿", draft_zh_html="<h1>自适应稀疏路由初稿</h1>"
    )
    await db.update_block_draft(
        paper.id, "b_0002", draft_zh="我们提出稀疏路由初稿。", draft_zh_html="<p>我们提出稀疏路由初稿。</p>"
    )
    await db.update_block_draft(
        paper.id, "b_0003", draft_zh="1 引言初译", draft_zh_html="<h2>1 引言初译</h2>"
    )
    await db.update_block_polished(
        paper.id,
        "b_0001",
        polished_zh='<ph id="0"/> [Uncaptioned image] 自适应稀疏路由终审标题',
        polished_zh_html="<h1>自适应稀疏路由终审标题</h1>",
        apply_immediately=False,
    )
    await db.update_block_polished(
        paper.id,
        "b_0002",
        polished_zh="本文系统提出自适应稀疏路由终审摘要。",
        polished_zh_html="<p>本文系统提出自适应稀疏路由终审摘要。</p>",
        apply_immediately=False,
    )
    await db.update_block_polished(
        paper.id,
        "b_0003",
        polished_zh="1 绪论终审",
        polished_zh_html="<h2>1 绪论终审</h2>",
        apply_immediately=False,
    )

    applied = await db.apply_polished_blocks(paper.id)
    assert applied == 3

    after = await db.get_paper(paper.id)
    assert after is not None
    assert after.polish_applied is True
    assert after.title_zh == "自适应稀疏路由终审标题"
    assert after.abstract_zh == "本文系统提出自适应稀疏路由终审摘要。"
    assert [(item.first_block_id, item.title_zh) for item in after.toc] == [
        ("b_0002", "摘要"), ("b_0003", "1 绪论终审"),
    ]

    # Title & abstract FTS5 entries must reflect the polished strings immediately
    res_title = await db.search("终审标题", paper_id=paper.id)
    assert any(h.field == "title" for h in res_title.hits)
    res_abs = await db.search("终审摘要", paper_id=paper.id)
    assert any(h.field == "abstract" for h in res_abs.hits)


async def test_reindex_paper_fts_atomic_under_concurrent_writes(db: Database) -> None:
    """P2 regression: reindex_paper_fts reads + writes atomically inside write_tx."""
    paper = await db.create_paper(
        canonical_key="arxiv:2612.88888",
        input_raw="2612.88888",
        input_kind="arxiv_id",
        title="Concurrent FTS Test",
    )
    await db.replace_paper_blocks(
        paper.id,
        [
            PaperBlock(
                paper_id=paper.id,
                block_id="b_0001",
                order_index=0,
                en_html="<p>Alpha beta gamma.</p>",
                en_text="Alpha beta gamma.",
                en_plain="Alpha beta gamma.",
            )
        ],
    )
    await asyncio.gather(
        db.update_block_draft(
            paper.id,
            "b_0001",
            draft_zh="并发写入索引校验文本",
            draft_zh_html="<p>并发写入索引校验文本</p>",
        ),
        db.reindex_paper_fts(paper.id),
    )
    # Final state must cleanly contain the written draft in FTS5
    await db.reindex_paper_fts(paper.id)
    res = await db.search("索引校验文本", paper_id=paper.id)
    assert any(h.block_id == "b_0001" and h.field == "zh" for h in res.hits)


def test_compare_result_thread_id_and_origin_default_ports_and_css_edge_cases() -> None:
    """P1/P2 regressions: CompareResult.thread_id, implicit Origin/Host port normalization, CSS parser."""
    cmp_default = CompareResult(paper_ids=["p1", "p2"])
    assert cmp_default.thread_id is None
    cmp_with_thread = CompareResult(paper_ids=["p1", "p2"], thread_id="thr_abc123")
    assert cmp_with_thread.thread_id == "thr_abc123"

    # Implicit default port normalization (http -> 80, https -> 443)
    assert not is_allowed_origin("http://localhost", "localhost:8765")
    assert not is_allowed_origin("https://localhost", "localhost:8765")
    assert not is_allowed_origin("http://localhost:8765", "localhost")
    assert not is_allowed_origin("https://localhost", "localhost", request_scheme="http")
    assert is_allowed_origin("http://localhost", "localhost")
    assert is_allowed_origin("http://localhost:80", "localhost")
    assert is_allowed_origin("https://localhost", "localhost", request_scheme="https")
    assert is_allowed_origin("https://localhost:443", "localhost", request_scheme="https")

    # CSS parser: quoted braces, @keyframes external url stripping, paren-aware :is()/:where()
    tricky_css = """
    .quote-rule::after { content: "}"; color: #111; background: url("https://evil.com/x.png"); }
    @keyframes exfil {
      from { background: url("https://evil.com/leak.png"); opacity: 0; }
      to { opacity: 1; }
    }
    :is(.ltx_p, .ltx_note), :where(h1, h2) { margin: 4px; }
    """
    scoped = sanitize_and_scope_css(tricky_css, ".paper-canvas")
    assert 'content: "}"' in scoped
    assert "color: #111" in scoped
    assert "evil.com" not in scoped
    assert "@keyframes exfil" in scoped
    assert "opacity: 0" in scoped and "opacity: 1" in scoped
    assert ".paper-canvas :is(.ltx_p, .ltx_note), .paper-canvas :where(h1, h2)" in scoped


async def test_empty_glossary_categories_preserved_not_coerced_to_all(db: Database) -> None:
    """P1 regression: empty `categories=[]` MUST return 0 terms and persist across settings reloads."""
    all_terms = await db.list_glossary_terms(enabled_only=True, categories=None)
    assert len(all_terms) >= 80

    empty_terms = await db.list_glossary_terms(enabled_only=True, categories=[])
    assert empty_terms == []

    updated = await db.update_settings(SettingsUpdate(enabled_glossary_categories=[]))
    assert updated.enabled_glossary_categories == []

    reloaded = await db.get_settings()
    assert reloaded.enabled_glossary_categories == []
    assert (
        await db.list_glossary_terms(
            enabled_only=True, categories=reloaded.enabled_glossary_categories
        )
        == []
    )


@pytest.mark.parametrize("peer", [
    "198.18.0.1",
    "198.18.16.46",
    "198.19.255.254",
    "::ffff:198.18.16.46",
])
async def test_check_direct_connection_allows_tun_fake_ip_for_public_fqdn(peer: str) -> None:
    trace = _check_direct_connection(httpx.URL("https://arxiv.org/abs/2501.00001"))
    stream = SimpleNamespace(get_extra_info=lambda _: (peer, 443), aclose=AsyncMock())
    await trace("connection.connect_tcp.started", {"host": "arxiv.org", "port": 443})
    await trace("connection.connect_tcp.complete", {"return_value": stream})
    stream.aclose.assert_not_awaited()


@pytest.mark.parametrize("peer", [
    "127.0.0.1",
    "127.0.1.5",
    "::1",
    "::ffff:127.0.0.1",
    "10.0.0.1",
    "172.16.0.5",
    "192.168.1.10",
    "169.254.169.254",
    "fe80::1",
    "fc00::1",
    "0.0.0.0",
    "224.0.0.1",
    "100.64.0.1",
])
async def test_check_direct_connection_still_blocks_private_loopback_and_link_local(peer: str) -> None:
    trace = _check_direct_connection(httpx.URL("https://arxiv.org/abs/2501.00001"))
    stream = SimpleNamespace(get_extra_info=lambda _: (peer, 443), aclose=AsyncMock())
    await trace("connection.connect_tcp.started", {"host": "arxiv.org", "port": 443})
    with pytest.raises(SSRFBlockedError):
        await trace("connection.connect_tcp.complete", {"return_value": stream})
    stream.aclose.assert_awaited_once()


async def test_check_direct_connection_blocks_tun_fake_ip_for_ip_literal_or_strict_mode() -> None:
    for url, kwargs in (
        ("http://198.18.16.46/direct", {}),
        ("https://arxiv.org/abs/2501.00001", {"allow_tun_fake_ip": False}),
    ):
        parsed = httpx.URL(url)
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        trace = _check_direct_connection(parsed, **kwargs)
        stream = SimpleNamespace(get_extra_info=lambda _: ("198.18.16.46", port), aclose=AsyncMock())
        await trace("connection.connect_tcp.started", {"host": parsed.host, "port": port})
        with pytest.raises(SSRFBlockedError):
            await trace("connection.connect_tcp.complete", {"return_value": stream})
        stream.aclose.assert_awaited_once()


async def test_safe_fetch_end_to_end_permits_tun_fake_ip_peer_and_enforces_https_only() -> None:
    resolve = AsyncMock(return_value=["198.18.16.46"])
    stream = SimpleNamespace(get_extra_info=lambda _: ("198.18.16.47", 443), aclose=AsyncMock())

    async def request(req: httpx.Request) -> httpx.Response:
        trace = req.extensions["trace"]
        await trace("connection.connect_tcp.started", {"host": "tun.example.org", "port": 443})
        await trace("connection.connect_tcp.complete", {"return_value": stream})
        return httpx.Response(200, text="tun-ok")

    async with httpx.AsyncClient(transport=httpx.MockTransport(request)) as client:
        res = await safe_fetch("https://tun.example.org/paper", client=client, resolver=resolve, https_only=True)
        assert res.content == b"tun-ok"
        stream.aclose.assert_not_awaited()

        with pytest.raises(SSRFBlockedError):
            await safe_fetch("http://tun.example.org/paper", client=client, resolver=resolve, https_only=True)



