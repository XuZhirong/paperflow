"""Regressions for translation evidence, provider usage, and deferred delivery."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pymupdf
import pytest

from backend.ai_native import _validate_interactive_visual_html
from backend.companion import assemble_full_paper_text
from backend.db import Database
from backend.events import EventBus
from backend.sources.layout_enricher import optimize_layout_with_llm
from backend.llm_protocol import try_parse_json_payload
from backend.scheduler import JobScheduler
from backend.schemas import (
    PaperBlock,
    PaperDetail,
    PaperLayoutHints,
    PaperOverview,
    PlaceholderItem,
    Settings,
    TranslationBrief,
)
from backend.security import render_translated_html
from backend.translator import TranslationPipeline
from backend.translator.llm_client import LLMClient, LLMResult
from backend.translator.pipeline import build_prescan_input
from backend.translator.provenance import (
    capture_usage_stats,
    record_llm_usage,
    track_stage,
)
from backend.translator.qa import (
    parse_single_block_response,
    validate_block_translation,
)


def _event_stream(content: str, *, usage: dict[str, Any] | None = None) -> httpx.Response:
    frames = [{"choices": [{"delta": {"content": content}, "finish_reason": "stop"}]}]
    if usage:
        frames.append({"choices": [], "usage": usage})
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"},
        text="".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n",
    )


async def test_usage_counts_stream_and_json_and_probes_unsupported_model_once() -> None:
    requests: list[tuple[str, bool]] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        model = payload["model"]
        include_usage = payload.get("stream_options") == {"include_usage": True}
        requests.append((model, include_usage))
        if model == "legacy":
            if include_usage:
                return httpx.Response(422, json={"error": {"message": "unsupported stream_options"}})
            return _event_stream("legacy")
        if payload["stream"]:
            return _event_stream("stream", usage={
                "prompt_tokens": 20, "prompt_tokens_details": {"cached_tokens": 11},
                "completion_tokens": 6, "total_tokens": 26,
            })
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "json"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 13, "cache_read_input_tokens": 7, "completion_tokens": 9, "total_tokens": 22},
        })

    async def settings() -> Settings:
        return Settings(default_model="modern", base_url="https://model.example/v1", llm_concurrency=6)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        client = LLMClient(settings, client=http, max_retries=0)
        common = {"system_prompt": "", "user_prompt": "test"}
        with capture_usage_stats() as stats:
            with track_stage("front_matter"):
                result = await client.complete(stage="prescan", **common)
            assert result.usage["cached_tokens"] == 11
            await client.complete(stage="companion", prefer_stream=False, **common)
            await asyncio.gather(*(
                client.complete(stage="translate", model_override="legacy", **common) for _ in range(3)
            ))
            stats.mark_ready()
        assert requests.count(("legacy", True)) == 1
        assert requests.count(("legacy", False)) == 3
        summary = stats.summary(2)
        assert summary["llm_calls"] == 5 and summary["calls_with_usage"] == 2
        assert summary["by_stage"]["front_matter"]["cached_tokens"] == 11
        assert summary["by_stage"]["translate"]["calls_with_usage"] == 0
        assert summary["total_tokens"] == 48 and summary["tokens_per_page"] == 24
        assert summary["token_breakdown_per_page"] == {
            "prompt_tokens": 16.5, "cached_tokens": 9, "completion_tokens": 7.5, "total_tokens": 24,
        }


@pytest.mark.parametrize("failure", [httpx.NetworkError, httpx.RemoteProtocolError, None])
async def test_failover_bounds_transport_and_early_eof_retries(failure: type[Exception] | None) -> None:
    models: list[str] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        models.append(model)
        if model == "backup":
            return _event_stream("complete")
        if failure:
            raise failure("interrupted")
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"},
            text='data: {"choices":[{"delta":{"content":"partial"}}]}\n\n',
        )

    async def settings() -> Settings:
        return Settings(default_model="primary", fallback_model="backup", base_url="https://model.example/v1")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        client = LLMClient(settings, client=http, base_backoff_sec=0.05)
        assert await client.complete(stage="translate", system_prompt="", user_prompt="test") == ("complete", "backup")
    assert models == ["primary", "primary", "backup"]


def test_latex_json_preserves_bare_commands_and_existing_json_whitespace() -> None:
    raw = r'{"math":"\beta \frac{1}{2} \theta \nabla \times \Rightarrow","text":"One\nNext\tIndented","arrow":"\u2192"}'
    assert try_parse_json_payload(raw) == {
        "math": r"\beta \frac{1}{2} \theta \nabla \times \Rightarrow",
        "text": "One\nNext\tIndented",
        "arrow": "→",
    }
    assert try_parse_json_payload('{"partial":{"accepted":true}') is None


def test_emphasis_does_not_touch_literals_and_accepts_empty_paired_placeholders() -> None:
    placeholder = PlaceholderItem(id="0", kind="math", raw_html="<math><mi>x</mi></math>", latex="x")
    block = PaperBlock(
        paper_id="pap_test", block_id="b_test", order_index=0,
        en_text='**Value <ph id="0"/>** and *scale*', en_html="<p>Value and scale</p>", placeholders=[placeholder],
    )
    translated = '**数值 <ph id="0"></ph>** 和 *缩放*'
    qa = validate_block_translation(block, translated)
    assert qa.passed and qa.rendered_html == "<strong>数值 <math><mi>x</mi></math></strong> 和 <em>缩放</em>"
    assert parse_single_block_response(f'<block id="b_test">{translated}</block>', "b_test").count('<ph id="0"/>') == 1
    assert validate_block_translation(block, '数值 <ph id="0"/> 和缩放').flags == ["missing_emphasis"]
    literals = r'* list; a*b*c; $a*b*c$; https://example.com/*x*; <a title="**literal**">link</a>; `*code*`'
    rendered = render_translated_html(literals, [])
    assert "<strong>" not in rendered and "<em>" not in rendered
    assert "<code>*code*</code>" in rendered


def test_prescan_and_reader_include_tables_and_original_math() -> None:
    paper = PaperDetail(id="pap_test", canonical_key="fixture", input_raw="fixture", input_kind="arxiv_id", title="Fixture")
    blocks = [
        PaperBlock(
            paper_id=paper.id, block_id="b_table", order_index=0, kind="passthrough", translatable=False,
            en_text="", en_html="<table><tr><th>Model</th><th>Accuracy</th></tr><tr><td>A</td><td>97%</td></tr></table>",
        ),
        PaperBlock(
            paper_id=paper.id, block_id="b_math", order_index=1, kind="passthrough", translatable=False,
            en_html=r'<math display="block"><mrow><mi>fragment</mi></mrow><annotation encoding="application/x-tex">\theta^2</annotation></math>',
            en_text="", en_plain=r"fragment\theta^2",
        ),
        PaperBlock(
            paper_id=paper.id, block_id="b_inline", order_index=2,
            en_text='Let <ph id="0"/> be the desired parameter.', en_html="<p>Parameter</p>",
            placeholders=[PlaceholderItem(id="0", kind="math", raw_html="<math/>", latex=r"\beta_1")],
        ),
    ]
    reader, fits, included = assemble_full_paper_text(blocks, max_tokens=10_000)
    prescan = build_prescan_input(paper, blocks, tex_text="Supplemental source", pdf_front_text="")
    assert fits and included == blocks
    for evidence in (reader, prescan):
        assert "A | 97%" in evidence and r"$$\theta^2$$" in evidence and r"\beta_1" in evidence
        assert "fragment" not in evidence


def test_offline_visual_accepts_local_open_parent_check_and_css_unicode() -> None:
    fragment = r"""
<svg viewBox="0 0 10 10"><rect width="10" height="10"/></svg>
<style>.arrow::after { content: '\2192'; }</style>
<script>const panel = { open() { return true; } }; window.parent && panel.open();</script>
"""
    assert _validate_interactive_visual_html(fragment, require_graphic=True)
    assert _validate_interactive_visual_html('<svg><rect/></svg><script>open("/offline")</script>', require_graphic=True) is None
    remote_css = r'<svg><rect/></svg><style>rect { fill: u\72 l(https://example.org/asset); }</style>'
    assert _validate_interactive_visual_html(remote_css, require_graphic=True) is None


async def test_layout_reads_full_abstract_and_refuses_truncated_json(tmp_path: Path) -> None:
    db = Database(tmp_path / "paperflow.db")
    await db.init_db()
    try:
        paper = await db.create_paper(
            canonical_key="arxiv:2612.99811", input_raw="2612.99811", input_kind="arxiv_id",
            abstract_en="A" * 1_000 + " abstract-tail",
        )
        blocks = [PaperBlock(
            paper_id=paper.id, block_id="b_0001", order_index=0, en_html="<p>Text</p>", en_text="B" * 400 + " block-tail",
        )]
        await db.replace_paper_blocks(paper.id, blocks)
        profile = PaperLayoutHints(paper_id=paper.id)

        async def complete(*, user_prompt: str, **_: Any) -> LLMResult:
            assert "abstract-tail" in user_prompt and "block-tail" in user_prompt
            return LLMResult('{"masthead_style":"centered_academic"}', "mock", finish_reason="length")

        result = await optimize_layout_with_llm(
            paper, blocks, profile, SimpleNamespace(complete=complete), data_dir=tmp_path, db=db,
        )
        assert result is profile and not result.llm_enriched
    finally:
        await db.close()


async def test_paper_report_keeps_delivery_time_and_adds_background_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = Database(tmp_path / "paperflow.db")
    await db.init_db()
    release = asyncio.Event()
    scheduler = JobScheduler(
        db=db, event_bus=EventBus(), pipeline=SimpleNamespace(), babel_runner=None, data_dir=tmp_path,
    )
    try:
        paper = await db.create_paper(canonical_key="arxiv:2612.99812", input_raw="2612.99812", input_kind="arxiv_id")
        origin = tmp_path / "origin.pdf"
        with pymupdf.open() as document:
            document.new_page()
            document.new_page()
            document.save(origin)
        await db.update_paper(
            paper.id, origin_pdf_path=str(origin), active_mode="html", available_modes=["html", "pdf_origin"],
            brief=TranslationBrief(summary_zh="摘要"), overview=PaperOverview(),
        )
        await db.replace_paper_blocks(paper.id, [PaperBlock(
            paper_id=paper.id, block_id="b_0001", order_index=0, en_text="The model.", en_html="<p>The model.</p>",
        )])

        async def complete(*, stage: str, **_: Any) -> tuple[str, str]:
            record_llm_usage(stage, {"prompt_tokens": 12, "cached_tokens": 4, "completion_tokens": 8, "total_tokens": 20}, 10)
            return '<block id="b_0001">模型。</block>', "mock"

        async def generate_blog(*_: Any, **__: Any) -> str:
            await release.wait()
            with track_stage("insight"):
                record_llm_usage("companion", {"prompt_tokens": 18, "completion_tokens": 2, "total_tokens": 20}, 20)
            return "## Notes"

        scheduler.pipeline = TranslationPipeline(db, SimpleNamespace(complete=complete), data_dir=tmp_path)
        monkeypatch.setattr(scheduler, "_schedule_background_layout_enrichment", lambda _paper_id: None)

        async def prepared(*_: Any, **__: Any) -> None:
            pass

        monkeypatch.setattr(scheduler.pipeline, "prepare_html_source", prepared)
        scheduler.companion = SimpleNamespace(generate_blog=generate_blog)
        job = await db.create_job(paper.id, payload={"resume": True})
        await asyncio.wait_for(scheduler._execute_job(job, asyncio.Event()), 3)
        finished = await db.get_paper(paper.id)
        usage = finished.quality_report.usage_summary
        assert finished.pipeline_state == "completed"
        assert usage["page_count"] == 2 and usage["tokens_per_page"] == 20
        assert usage["job_id"] == job.id and usage["total_elapsed_ms"] > 0
        assert set(usage["by_stage"]) >= {"translate", "polish"}
        assert "insight" not in usage["by_stage"]

        artifact = scheduler._prewarm_tasks[paper.id]
        release.set()
        await asyncio.wait_for(artifact, 2)
        updated = (await db.get_paper(paper.id)).quality_report.usage_summary
        assert updated["total_elapsed_ms"] == usage["total_elapsed_ms"]
        assert updated["total_tokens"] == 60 and updated["tokens_per_page"] == 30
        assert updated["by_stage"]["insight"]["total_tokens"] == 20
    finally:
        await scheduler.stop()
        await db.close()


async def test_citation_batches_run_concurrently_and_keep_successful_reviews(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.sources import citations
    from backend.translator.llm_client import LLMRequestError

    monkeypatch.setattr(citations, "_BATCH_SIZE", 1)
    suspects = [
        SimpleNamespace(
            query=SimpleNamespace(label=f"Citation {index}", old_id=None, hint=None),
            context="Earlier methods", reason="ambiguous", choice=None, rejected=False,
        )
        for index in range(2)
    ]
    resolver = SimpleNamespace(bib=SimpleNamespace(entries={"bib": SimpleNamespace(text="Paper reference")}))
    monkeypatch.setattr(citations, "_review_groups", lambda _resolver: [[item] for item in suspects])
    monkeypatch.setattr(citations, "_shortlist", lambda *_: ["bib"])
    both_started = asyncio.Event()
    sent = set()

    async def complete(*, user_prompt: str, **request: Any) -> tuple[str, str]:
        assert request["prefer_stream"] and "max_tokens" not in request and "max_retries" not in request
        request_id = json.loads(user_prompt)["citations"][0]["id"]
        sent.add(request_id)
        if len(sent) == 2:
            both_started.set()
        await both_started.wait()
        if request_id == "r1":
            raise LLMRequestError("batch unavailable")
        return json.dumps({"repairs": [{"id": "r2", "confidence": "high", "bib_id": "bib"}]}), "mock"

    await asyncio.wait_for(citations._review_suspects(resolver, SimpleNamespace(complete=complete), None), 2)
    assert suspects[0].choice is None and suspects[1].choice == "bib"


def test_wave2_blind_audit_regressions() -> None:
    from backend.sources.dom_extractor import extract_blocks_and_quality
    from backend.sources.fetcher import _is_safe_svg_css
    from backend.sources.front_matter import PageOneEvidence, ground_front_matter
    from backend.translator.provenance import UsageStats

    # 1. CSS comment-in-string & escape-to-comment bypasses rejected in visual HTML & SVG
    assert _validate_interactive_visual_html(
        r'<style>a{content:"\2f*"} @import url("https://evil.example/x.css"); a{content:"*\2f"}</style><div>hi</div>'
    ) is None
    assert _validate_interactive_visual_html(
        '<style>a{content:"/*"} body{background:url(https://evil.example/x.png)} a{content:"*/"}</style><div>hi</div>'
    ) is None
    assert not _is_safe_svg_css("--a:'/*'; background:url(https://evil.example/x.png); --b:'*/'")

    # 2. <ph> inside <strong> stays unified and natural Chinese consolidation passes QA
    html = '<article><p><strong>We achieve <math><mi>92.5%</mi></math> accuracy on ImageNet.</strong></p></article>'
    blocks, _, _ = extract_blocks_and_quality("pap_emp", html, source_kind="arxiv_html")
    para = next(b for b in blocks if b.kind == "paragraph")
    assert para.en_text.count("**") == 2 and '<ph id="0"/>' in para.en_text
    qa = validate_block_translation(para, '**我们在 ImageNet 上取得了 <ph id="0"/> 的准确率。**')
    assert qa.passed and not qa.hard_errors

    # 3. Normal text-layer PDF without page-1 URLs must reject hallucinated VLM links
    grounded = ground_front_matter(
        {"links": [{"kind": "code", "label": "Code", "url": "https://github.com/hallucinated/repo"}]},
        PageOneEvidence(text="Attention Is All You Need\nAshish Vaswani"),
        [],
        arxiv_id=None,
    )
    assert grounded is None or not grounded.links

    # 4. Zero-usage BabelDOC stats must not turn tokens_per_page into 0.0
    stats = UsageStats()
    stats.add("dual_pdf", {"llm_calls": 50, "calls_with_usage": 0, "llm_elapsed_ms": 12000}, 12000, calls=50)
    summary = stats.summary(10)
    assert summary["calls_with_usage"] == 0 and summary["tokens_per_page"] is None

    # 5. Currency $10...$3 and inline backticks inside **bold** render cleanly
    rendered_currency = render_translated_html("训练花费 $10，**大幅降低成本**至 $3。", [])
    assert "<strong>大幅降低成本</strong>" in rendered_currency
    rendered_code = render_translated_html("**我们的 `FastAttn` 方法**表现更好。", [])
    assert "<strong>我们的 <code>FastAttn</code> 方法</strong>" in rendered_code
