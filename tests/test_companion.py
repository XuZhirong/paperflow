"""Unit tests for Full-Context-First companion assembly and graceful overflow fallbacks."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pymupdf
import pytest
from fastapi.testclient import TestClient

from backend.companion import (
    AICompanionService,
    assemble_full_paper_text,
    estimate_tokens,
)
from backend.db import Database
from backend.main import create_app
from backend.schemas import (
    ChatSendRequest,
    CompareRequest,
    FormulaExplainRequest,
    PaperBlock,
    PaperOverview,
    TranslationBrief,
)
from backend.translator.llm_client import LLMError, LLMResult


def _assert_math_delimiters_requested(prompt: str) -> None:
    for term in ("上下标", "$...$", "$$...$$", "$S_t$", "$p_{90}$", r"$\mathcal{L}$", "裸 LaTeX"):
        assert term in prompt


class _RecordingCompanionLLM:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        *,
        stage: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model_override: str | None = None,
        prefer_stream: bool = False,
    ) -> tuple[str, str]:
        self.calls.append(
            {
                "stage": stage,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "prefer_stream": prefer_stream,
                "tokens": estimate_tokens(system_prompt) + estimate_tokens(user_prompt),
            }
        )
        if "<explanation>" in system_prompt:
            return (
                r'<symbols><item symbol="$\gamma$">$S_t$ 的正则系数</item></symbols>'
                r"<explanation>损失为 $\mathcal{L}$。</explanation>",
                "mock-companion",
            )
        if "<matrix>" in system_prompt:
            return (
                '<matrix><row dimension="方法"><cell paper_id="p1">A</cell>'
                "<synthesis>对比结论</synthesis></row></matrix>"
                "<summary>跨论文对比总结</summary>",
                "mock-companion",
            )
        if "PaperInsight v3" in system_prompt:
            return '{"schema_version":3,"verdict":{"headline":"完整上下文技术解读。"}}', "mock-companion"
        return "完整上下文技术回答。", "mock-companion"


async def test_concurrent_blog_requests_share_cached_result(tmp_path: Path) -> None:
    db = Database(tmp_path / "blog.db")
    await db.init_db()
    started = asyncio.Event()
    release = asyncio.Event()

    async def complete(**kwargs: Any) -> tuple[str, str]:
        started.set()
        await asyncio.wait_for(release.wait(), timeout=3)
        return '{"schema_version":3,"verdict":{"headline":"一篇深度解读。"}}', "mock-companion"

    llm = SimpleNamespace(complete=AsyncMock(side_effect=complete))
    try:
        paper = await db.create_paper(
            canonical_key="arxiv:2608.00003",
            input_raw="2608.00003",
            input_kind="arxiv_id",
            title="Blog coalescing",
        )
        await db.update_paper(paper.id, brief=TranslationBrief(summary_zh="论文研究分阶段调度。"))
        svc = AICompanionService(db=db, llm=llm, data_dir=tmp_path)
        background = asyncio.create_task(svc.generate_blog(paper.id))
        await asyncio.wait_for(started.wait(), timeout=3)
        assert paper.id in svc._blog_locks
        manual = asyncio.create_task(svc.generate_insight(paper.id))
        await asyncio.sleep(0)
        release.set()

        background_result, (manual_result, insight) = await asyncio.gather(background, manual)
        assert background_result == manual_result == "一篇深度解读。"
        assert insight is not None
        llm.complete.assert_awaited_once()
        assert not svc._blog_locks
        cached = await db.get_paper(paper.id)
        assert cached is not None and cached.blog_md == manual_result and cached.insight == insight
    finally:
        release.set()
        await db.close()


async def test_legacy_blog_fallback_preserves_visual_marker_and_brief(tmp_path: Path) -> None:
    db = Database(tmp_path / "essay.db")
    await db.init_db()
    marker = "<!-- INTERACTIVE_VISUAL -->"
    essay = (
        "分离预填充与解码，让两阶段能独立调度。实验证据来自 32 张 GPU。\n\n"
        "## 核心机制与系统设计\n\n"
        f"请求进入系统后按长度分流。\n\n{marker}\n\n两个阶段分别分配资源。"
    )
    complete = AsyncMock(return_value=(f"\n{essay}\n", "mock-companion"))
    try:
        paper = await db.create_paper(
            canonical_key="arxiv:2608.00005", input_raw="2608.00005", input_kind="arxiv_id"
        )
        brief = TranslationBrief(domain="Infra", summary_zh="论文将预填充与解码独立调度。", suggested_questions=[
            "如何进行独立调度？",
        ])
        await db.update_paper(paper.id, brief=brief)

        service = AICompanionService(db, SimpleNamespace(complete=complete), data_dir=tmp_path)
        assert await service.generate_insight(paper.id) == (essay, None)
        saved = await db.get_paper(paper.id)
        assert saved is not None and saved.blog_md == essay and saved.brief == brief and saved.insight is None
        assert saved.suggested_questions == brief.suggested_questions

        assert complete.await_count == 2
        assert essay in complete.await_args_list[1].kwargs["user_prompt"]
        assert "PaperInsight v3" in complete.await_args_list[0].kwargs["system_prompt"]
        assert await service.generate_blog(paper.id) == essay
        assert complete.await_count == 2
    finally:
        await db.close()


@pytest.mark.parametrize(("raw", "finish_reason"), [
    ("  ", "stop"),
    ('{"schema_version": 3, "verdict": {', "stop"),
    ('{"schema_version": 2, "triage": {', "stop"),
    ("```JSON\n{broken", "stop"),
    ('Here is the result:\n"triage": {"one_liner":', "stop"),
    *((f'Here is the result:\n"{key}":', "stop") for key in ("verdict", "insights", "reality_check", "action")),
    ("## 解读", "stop"),
    ("## 解读\n\n这一段尚未写完", "length"),
])
@pytest.mark.parametrize("force", [False, True])
async def test_invalid_insight_does_not_write_blog_cache(
    tmp_path: Path, raw: str, finish_reason: str, force: bool,
) -> None:
    db = Database(tmp_path / "insight.db")
    await db.init_db()
    try:
        paper = await db.create_paper(
            canonical_key="arxiv:2608.00005", input_raw="2608.00005", input_kind="arxiv_id",
            abstract_en="The abstract supplies enough evidence to start generation.",
        )
        if force:
            await db.update_paper(paper.id, blog_md="Previous readable Markdown.")
        before = await db.get_paper(paper.id)
        complete = AsyncMock(side_effect=[
            LLMResult(raw, "mock", finish_reason=finish_reason), ('{"verdict":', "mock"),
        ])
        service = AICompanionService(db, SimpleNamespace(complete=complete), data_dir=tmp_path)

        with pytest.raises(LLMError, match="结构化解读生成中断或格式异常，请稍后重试"):
            await service.generate_insight(paper.id, force=force)

        assert complete.await_count == 2
        after = await db.get_paper(paper.id)
        assert after is not None and before is not None
        assert (after.blog_md, after.insight) == (before.blog_md, before.insight)
    finally:
        await db.close()


def test_invalid_insight_returns_bad_gateway_without_writing_cache(tmp_path: Path) -> None:
    token = "insight-format-test"
    app = create_app(data_dir=tmp_path, client_token=token, start_scheduler=False)
    complete = AsyncMock(return_value=('```json\n{"verdict":', "mock"))

    async def seed() -> str:
        paper = await app.state.db.create_paper(
            canonical_key="pdf:bad-insight", input_raw="paper.pdf", input_kind="pdf_upload",
            abstract_en="Evidence for the generated insight.",
        )
        app.state.companion.llm = SimpleNamespace(complete=complete)
        return paper.id

    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        paper_id = client.portal.call(seed)
        response = client.post(f"/api/papers/{paper_id}/blog", headers={"X-PF-Token": token})
        detail = client.get(f"/api/papers/{paper_id}").json()

    assert response.status_code == 502
    assert complete.await_count == 2
    assert not detail["blog_md"] and detail["insight"] is None


async def test_concurrent_starter_question_backfill_uses_full_text_and_preserves_brief(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "starters.db")
    await db.init_db()
    started, release = asyncio.Event(), asyncio.Event()
    questions = [
        r"分块路由器怎样用 $\mathcal{L}$ 决定分片？", "SRAM 上限如何限制块大小？",
        "长序列测试用了哪种基准？", "消融实验中路由器贡献了多少吞吐？",
    ]

    async def complete(*, user_prompt: str, **kwargs: Any) -> tuple[str, str]:
        assert "router splits queries" in user_prompt
        assert "Ablation uses RULER" in user_prompt
        started.set()
        await asyncio.wait_for(release.wait(), timeout=3)
        payload = {"suggested_questions": [questions[0], questions[0], None, *questions[1:]]}
        return f"See [1]. {json.dumps(payload, ensure_ascii=False)}", "mock-companion"

    llm = SimpleNamespace(complete=AsyncMock(side_effect=complete))
    try:
        paper = await db.create_paper(
            canonical_key="arxiv:2608.00004", input_raw="2608.00004", input_kind="arxiv_id"
        )
        await db.update_paper(paper.id, brief=TranslationBrief(domain="Infra"))
        await db.replace_paper_blocks(
            paper.id,
            [
                PaperBlock(
                    paper_id=paper.id, block_id=f"b_{i:04d}", order_index=i,
                    section_title=section, en_html=f"<p>{text}</p>", en_text=text, en_plain=text,
                )
                for i, (section, text) in enumerate([
                    ("Method", "The router splits queries by block."),
                    ("Appendix", "Ablation uses RULER with long sequences."),
                ])
            ],
        )
        service = AICompanionService(db, llm, data_dir=tmp_path)
        first = asyncio.create_task(service.ensure_suggested_questions(paper.id))
        await asyncio.wait_for(started.wait(), timeout=3)
        assert paper.id in service._starter_question_locks
        second = asyncio.create_task(service.ensure_suggested_questions(paper.id))
        await db.update_paper(paper.id, brief=TranslationBrief(domain="Infra", style_notes=["新简报"]))
        release.set()

        assert await asyncio.gather(first, second) == [questions, questions]
        llm.complete.assert_awaited_once()
        system_prompt = llm.complete.await_args.kwargs["system_prompt"]
        _assert_math_delimiters_requested(system_prompt)
        assert "4 条不同的简短中文" in system_prompt
        assert "每条尽量不超过 30 字" in system_prompt
        assert "1–2 条追问" in system_prompt and "基线或预算公平性" in system_prompt
        assert not service._starter_question_locks
        updated = await db.get_paper(paper.id)
        assert updated is not None and updated.brief is not None
        assert updated.brief.suggested_questions == questions
        assert updated.brief.style_notes == ["新简报"]
    finally:
        release.set()
        await db.close()


async def test_starter_questions_use_selectable_pdf_text_when_html_is_unavailable(tmp_path: Path) -> None:
    pdf_path = tmp_path / "origin.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((50, 70), "The cache uses a 64K replay window.")
        doc.save(pdf_path)

    db = Database(tmp_path / "pdf_starters.db")
    await db.init_db()
    try:
        paper = await db.create_paper(
            canonical_key="pdf:starter", input_raw="origin.pdf", input_kind="pdf_upload",
            origin_pdf_path=str(pdf_path),
        )
        complete = AsyncMock(return_value=('{"suggested_questions":["为何选择 64K 回放窗口？"]}', "mock"))
        service = AICompanionService(db, SimpleNamespace(complete=complete), data_dir=tmp_path)
        assert await service.ensure_suggested_questions(paper.id) == ["为何选择 64K 回放窗口？"]
        assert "64K replay window" in complete.await_args.kwargs["user_prompt"]
    finally:
        await db.close()


@pytest.mark.parametrize("has_text", [False, True])
async def test_pdf_only_blog_requires_paper_evidence(tmp_path: Path, has_text: bool) -> None:
    pdf_path = tmp_path / "origin.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        if has_text:
            page.insert_text((50, 70), "The paper compares two replay policies at 64K.")
            page.insert_text((50, 90), "Project: https://replay.example.org/code")
        doc.save(pdf_path)
    db = Database(tmp_path / "pdf_blog.db")
    await db.init_db()
    try:
        paper = await db.create_paper(
            canonical_key="pdf:blog", input_raw="origin.pdf", input_kind="pdf_upload", origin_pdf_path=str(pdf_path),
        )
        await db.update_paper(paper.id, brief=TranslationBrief(domain="Infra"))
        complete = AsyncMock(return_value=(
            '{"schema_version":3,"verdict":{"headline":"比较两种回放策略","anchors":'
            '[{"label":"Section 3","ref":"b_0001","section_id":"unused"}]}}', "mock",
        ))
        service = AICompanionService(db, SimpleNamespace(complete=complete), data_dir=tmp_path)
        blog, insight = await service.generate_insight(paper.id)
        saved = await db.get_paper(paper.id)
        assert saved is not None
        if has_text:
            assert blog == saved.blog_md and "比较两种回放策略" in blog
            assert insight is not None and saved.insight == insight
            anchor, = insight.verdict.anchors
            assert (anchor.label, anchor.block_id, anchor.section_id) == ("Section 3", None, None)
            prompt = complete.await_args.kwargs["user_prompt"]
            assert "two replay policies at 64K" in prompt
            assert "无块级 ID" in prompt and "所有 ref 填 null" in prompt
            assert "地标索引表" not in prompt
            assert '论文产物链接线索\n\n["https://replay.example.org/code"]' in prompt
        else:
            assert (blog, insight) == ("", None) and saved.blog_md is None
            complete.assert_not_awaited()
    finally:
        await db.close()


def test_assemble_full_paper_text_normal_vs_overflow_and_anchor_marking() -> None:
    blocks = [
        PaperBlock(
            paper_id="pap_1",
            block_id=f"b_{i:04d}",
            order_index=i,
            section_id=f"sec_{i // 3}",
            section_title=f"Section {i // 3}",
            kind="heading" if i % 3 == 0 else "paragraph",
            en_html=f"<p>Body block {i} marker_tok_{i}.</p>",
            en_text=f"Body block {i} marker_tok_{i}.",
            en_plain=f"Body block {i} marker_tok_{i}.",
            draft_zh=f"正文第 {i} 段中文。",
            draft_zh_html=f"<p>正文第 {i} 段中文。</p>",
            status="draft",
        )
        for i in range(12)
    ]
    # Add bulky bibliography block that should be skipped if it crowds out a tight budget
    blocks.append(
        PaperBlock(
            paper_id="pap_1",
            block_id="b_bib",
            order_index=99,
            section_id="sec_bib",
            section_title="References",
            kind="paragraph",
            dom_attrs={"class": "ltx_bibliography"},
            en_html="<p>Bib entry</p>",
            en_text="Reference entry " * 2000,
            en_plain="Reference entry " * 2000,
        )
    )

    text, fits, included = assemble_full_paper_text(
        blocks, max_tokens=20_000, anchor_block_id="b_0005"
    )
    assert fits is True
    assert ">>> [当前锚定段落 b_0005" in text
    for i in range(12):
        assert f"marker_tok_{i}" in text
    assert len(included) >= 12
    assert estimate_tokens(text) <= 20_000

    # Extreme overflow returns fits=False with strictly bounded prefix
    tight_text, tight_fits, _ = assemble_full_paper_text(blocks, max_tokens=120)
    assert tight_fits is False
    assert estimate_tokens(tight_text) <= 120


@pytest.mark.asyncio
async def test_companion_full_context_first_across_chat_formula_blog_and_compare(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "companion_full.db")
    await db.init_db()
    try:
        p1 = await db.create_paper(
            canonical_key="arxiv:2608.00001",
            input_raw="2608.00001",
            input_kind="arxiv_id",
            title="Full Context Paper One",
            arxiv_id="2608.00001",
        )
        await db.update_paper(
            p1.id,
            brief=TranslationBrief(
                domain="LLM",
                summary_zh="第一篇论文摘要",
                tex_macros={"\\GammaCoeff": "\\gamma_{\\mathrm{clip}}"},
            ),
            overview=PaperOverview(one_line_summary="方法一", core_method="核心机制一"),
        )
        p1_blocks = [
            PaperBlock(
                paper_id=p1.id,
                block_id="b_0000",
                order_index=0,
                section_id="sec_1",
                section_title="1 Introduction",
                kind="paragraph",
                en_html="<p>Early definition EARLY_SYMBOL_DEF_GAMMA sets clipping factor.</p>",
                en_text="Early definition EARLY_SYMBOL_DEF_GAMMA sets clipping factor.",
                en_plain="Early definition EARLY_SYMBOL_DEF_GAMMA sets clipping factor.",
            ),
            PaperBlock(
                paper_id=p1.id,
                block_id="b_0001",
                order_index=1,
                section_id="sec_2",
                section_title="2 Method",
                kind="paragraph",
                en_html="<p>Method lead paragraph.</p>",
                en_text="Method lead paragraph.",
                en_plain="Method lead paragraph.",
            ),
            PaperBlock(
                paper_id=p1.id,
                block_id="b_0002",
                order_index=2,
                section_id="sec_2",
                section_title="2 Method",
                kind="paragraph",
                en_html="<p>Method second paragraph.</p>",
                en_text="Method second paragraph.",
                en_plain="Method second paragraph.",
            ),
            PaperBlock(
                paper_id=p1.id,
                block_id="b_0003",
                order_index=3,
                section_id="sec_2",
                section_title="2 Method",
                kind="paragraph",
                en_html="<p>Deep middle section detail MIDDLE_SECRET_ALPHA_42 never hit by first/last sampling.</p>",
                en_text="Deep middle section detail MIDDLE_SECRET_ALPHA_42 never hit by first/last sampling.",
                en_plain="Deep middle section detail MIDDLE_SECRET_ALPHA_42 never hit by first/last sampling.",
            ),
            PaperBlock(
                paper_id=p1.id,
                block_id="b_0004",
                order_index=4,
                section_id="sec_2",
                section_title="2 Method",
                kind="paragraph",
                en_html="<p>Final method equation block uses \\GammaCoeff.</p>",
                en_text="Final method equation block uses \\GammaCoeff.",
                en_plain="Final method equation block uses \\GammaCoeff.",
            ),
        ]
        await db.replace_paper_blocks(p1.id, p1_blocks)
        await db.reindex_paper_fts(p1.id)

        p2 = await db.create_paper(
            canonical_key="arxiv:2608.00002",
            input_raw="2608.00002",
            input_kind="arxiv_id",
            title="Full Context Paper Two",
            arxiv_id="2608.00002",
        )
        await db.replace_paper_blocks(
            p2.id,
            [
                PaperBlock(
                    paper_id=p2.id,
                    block_id="b_0000",
                    order_index=0,
                    section_id="sec_1",
                    section_title="1 Method",
                    kind="paragraph",
                    en_html="<p>Second paper full text UNIQUE_PAPER2_BETA_99.</p>",
                    en_text="Second paper full text UNIQUE_PAPER2_BETA_99.",
                    en_plain="Second paper full text UNIQUE_PAPER2_BETA_99.",
                )
            ],
        )

        llm = _RecordingCompanionLLM()
        svc = AICompanionService(db=db, llm=llm, data_dir=tmp_path)

        # 1. send_chat receives ENTIRE paper including middle block without FTS query overlap
        await svc.send_chat(
            ChatSendRequest(
                paper_id=p1.id,
                block_id="b_0004",
                question="总结一下整篇论文的隐含假设？",
            )
        )
        chat_prompt = llm.calls[-1]["user_prompt"]
        _assert_math_delimiters_requested(llm.calls[-1]["system_prompt"])
        assert "EARLY_SYMBOL_DEF_GAMMA" in chat_prompt
        assert "MIDDLE_SECRET_ALPHA_42" in chat_prompt
        assert ">>> [当前锚定段落 b_0004" in chat_prompt

        # 2. explain_formula receives FULL paper text (not just ±1 neighbor!) + .tex macros
        formula = await svc.explain_formula(
            FormulaExplainRequest(
                paper_id=p1.id,
                block_id="b_0004",
                latex="L = \\GammaCoeff \\cdot x",
            )
        )
        formula_prompt = llm.calls[-1]["user_prompt"]
        formula_system = llm.calls[-1]["system_prompt"]
        _assert_math_delimiters_requested(formula_system)
        assert '<symbols>\n<item symbol="$S_t$">' in formula_system and "</symbols>\n<explanation>" in formula_system
        derivation = formula_system.split("**推导与设计意图**", 1)[1].split("</explanation>", 1)[0]
        for check in ("参数极限", "高维情形", "去掉归一化", "抵消", "未明说的假设"):
            assert check in derivation
        assert set(formula.model_dump()) == {"latex", "explanation_md", "symbols", "macros_used"}
        assert formula.symbols == [{"symbol": r"\gamma", "meaning": "$S_t$ 的正则系数"}]
        assert r"$\mathcal{L}$" in formula.explanation_md
        assert "EARLY_SYMBOL_DEF_GAMMA" in formula_prompt
        assert "MIDDLE_SECRET_ALPHA_42" in formula_prompt
        assert "\\gamma_{\\mathrm{clip}}" in formula_prompt

        # 3. generate_blog receives FULL paper text including middle block b_0003
        await svc.generate_blog(p1.id, force=True)
        blog_prompt = llm.calls[-1]["user_prompt"]
        assert llm.calls[-1]["prefer_stream"] is True
        assert "MIDDLE_SECRET_ALPHA_42" in blog_prompt
        assert "论文完整正文" in blog_prompt

        # 4. compare_papers receives BOTH papers' full text
        await svc.compare_papers(
            CompareRequest(paper_ids=[p1.id, p2.id], focus_question="对比两者的设计权衡")
        )
        cmp_prompt = llm.calls[-1]["user_prompt"]
        assert "MIDDLE_SECRET_ALPHA_42" in cmp_prompt
        assert "UNIQUE_PAPER2_BETA_99" in cmp_prompt
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_companion_graceful_overflow_fallback_without_oom(tmp_path: Path) -> None:
    """When a huge book overflows token_budget, fall back to bounded FTS5 without OOM."""
    db = Database(tmp_path / "companion_overflow.db")
    await db.init_db()
    try:
        p = await db.create_paper(
            canonical_key="arxiv:2608.00099",
            input_raw="2608.00099",
            input_kind="arxiv_id",
            title="Extreme 250-Page Book",
            arxiv_id="2608.00099",
        )
        big_blocks = [
            PaperBlock(
                paper_id=p.id,
                block_id=f"b_{i:04d}",
                order_index=i,
                section_id=f"sec_{i // 10}",
                section_title=f"Chapter {i // 10}",
                kind="paragraph",
                en_html=f"<p>Block {i}: {'disaggregated serving tensor routing ' * 40}</p>",
                en_text=f"Block {i}: {'disaggregated serving tensor routing ' * 40}"
                + (" TARGET_SPARSE_NEEDLE_777" if i == 45 else ""),
                en_plain=f"Block {i}: {'disaggregated serving tensor routing ' * 40}"
                + (" TARGET_SPARSE_NEEDLE_777" if i == 45 else ""),
                draft_zh=f"中文措辞证据ZHTAIL{i}。" if i in (0, 1, 2, 50) else None,
            )
            for i in range(60)
        ]
        await db.replace_paper_blocks(p.id, big_blocks)
        await db.reindex_paper_fts(p.id)

        svc = AICompanionService(db=db, llm=_RecordingCompanionLLM(), data_dir=tmp_path)
        detail = await db.get_paper(p.id)
        assert detail is not None

        ctx, _ = await svc._assemble_single_paper_context(
            detail,
            question="Explain TARGET_SPARSE_NEEDLE_777",
            block_id="b_0000",
            history="## 历史对话\n\nPrior turn HISTORY_MARKER",
            selected_text="SELECTED_TAIL_MARKER",
            ref_block_ids=["b_0050"],
            token_budget=3_500,
        )
        assert estimate_tokens(ctx) <= 3_500
        assert "论文完整正文" not in ctx
        assert "TARGET_SPARSE_NEEDLE_777" in ctx
        assert ctx.index("论文正文节选") < ctx.index("HISTORY_MARKER") < ctx.index(">>> [当前锚定段落 b_0000")
        static, dynamic = ctx.split("HISTORY_MARKER", 1)
        assert "ZHTAIL" not in static
        assert all(f"ZH: 中文措辞证据ZHTAIL{i}。" in dynamic for i in (0, 1, 2, 50))
        assert ctx.endswith("SELECTED_TAIL_MARKER")
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_companion_send_chat_persists_only_referenced_sent_citations_and_no_12_turn_cap(
    tmp_path: Path,
) -> None:
    """P0-5 & P1: persist only referenced [b_XXXX] citations sent in context; keep >12 turns inside token budget."""

    class _ScriptedCompanionLLM:
        def __init__(self) -> None:
            self.reply = "无具体段落引用的一般性回答。"
            self.prompts: list[str] = []
            self.system_prompt = ""

        async def complete(
            self,
            *,
            stage: str,
            system_prompt: str,
            user_prompt: str,
            temperature: float | None = None,
            max_tokens: int | None = None,
            model_override: str | None = None,
        ) -> tuple[str, str]:
            self.system_prompt = system_prompt
            self.prompts.append(user_prompt)
            return self.reply, "mock-companion"

    db = Database(tmp_path / "companion_citations.db")
    await db.init_db()
    try:
        p1 = await db.create_paper(
            canonical_key="arxiv:2611.00001",
            input_raw="2611.00001",
            input_kind="arxiv_id",
            title="Citation Grounding Paper A",
        )
        p2 = await db.create_paper(
            canonical_key="arxiv:2611.00002",
            input_raw="2611.00002",
            input_kind="arxiv_id",
            title="Citation Grounding Paper B",
        )
        await db.replace_paper_blocks(
            p1.id,
            [
                PaperBlock(
                    paper_id=p1.id,
                    block_id="b_0000",
                    order_index=0,
                    section_id="sec_1",
                    section_title="Intro",
                    kind="paragraph",
                    en_html="<p>Paper A intro block.</p>",
                    en_text="Paper A intro block.",
                    en_plain="Paper A intro block.",
                ),
                PaperBlock(
                    paper_id=p1.id,
                    block_id="b_0003",
                    order_index=1,
                    section_id="sec_2",
                    section_title="Method",
                    kind="paragraph",
                    en_html="<p>Paper A method achieves 2.4x speedup.</p>",
                    en_text="Paper A method achieves 2.4x speedup.",
                    en_plain="Paper A method achieves 2.4x speedup.",
                ),
            ],
        )
        await db.replace_paper_blocks(
            p2.id,
            [
                PaperBlock(
                    paper_id=p2.id,
                    block_id="b_0000",
                    order_index=0,
                    section_id="sec_1",
                    section_title="Intro",
                    kind="paragraph",
                    en_html="<p>Paper B intro block.</p>",
                    en_text="Paper B intro block.",
                    en_plain="Paper B intro block.",
                ),
            ],
        )

        llm = _ScriptedCompanionLLM()
        svc = AICompanionService(db=db, llm=llm, data_dir=tmp_path)

        # 1. No [b_XXXX] mentioned -> citations persisted MUST be []
        llm.reply = "该论文通过稀疏路由加速解码，不引用具体块编号。"
        res_empty = await svc.send_chat(
            ChatSendRequest(paper_id=p1.id, block_id="b_0000", question="概述核心思路")
        )
        assert res_empty.assistant_message.citations == []

        # A pending prompt from an older database must be read as ordinary history.
        legacy_hint = "Private note from a previous version"
        legacy_meta = json.dumps({
            "socratic_stage": "probe", "socratic_hint": legacy_hint, "ref_block_ids": ["b_0000"],
        })
        async with db.write_tx() as conn:
            await conn.execute("ALTER TABLE chat_messages ADD COLUMN meta_json TEXT")
            await conn.execute(
                "UPDATE chat_messages SET meta_json = ? WHERE id = ?",
                (legacy_meta, res_empty.assistant_message.id),
            )
        await db.init_db()

        # 2. Only referenced valid [b_0003] persisted; hallucinated [b_9999] & unreferenced b_0000 excluded
        llm.reply = "根据 [b_0003] 的结果，提速 2.4 倍；幻觉引用 [b_9999] 不应入库。"
        res_cited = await svc.send_chat(
            ChatSendRequest(
                paper_id=p1.id,
                thread_id=res_empty.thread.id,
                question="加速比是多少？",
                ref_block_ids=["[b_0003]", "b_0003", "b_missing"],
                current_section_title="Method",
            )
        )
        assert [c.block_id for c in res_cited.assistant_message.citations] == ["b_0003"]
        prompt = llm.prompts[-1]
        assert prompt.index("论文完整正文") < prompt.index("## 历史对话") < prompt.index("读者当前正在阅读章节：Method")
        explicit_refs = prompt.split("=== 本轮指定的原文证据 ===", 1)[1].split("## 当前用户问题", 1)[0]
        assert explicit_refs.count("[Block `b_0003`") == 1
        assert "b_0000" not in explicit_refs and "b_missing" not in prompt
        assert res_empty.assistant_message.content_md in prompt
        single_prompt = llm.system_prompt
        assert "结论先行" in single_prompt and "verdict" not in single_prompt
        assert legacy_hint not in single_prompt + prompt
        messages = await db.list_chat_messages(res_empty.thread.id)
        assert messages == [
            res_empty.user_message, res_empty.assistant_message,
            res_cited.user_message, res_cited.assistant_message,
        ]
        assert "socratic_stage" not in messages[1].model_dump()

        # 3. History with >12 messages is NOT artificially truncated to 12 turns when within token budget
        for idx in range(14):
            await db.add_chat_message(
                res_empty.thread.id,
                role="user" if idx % 2 == 0 else "assistant",
                content_md=f"history-marker-{idx}",
            )
        llm.reply = "基于完整历史回答。"
        await svc.send_chat(
            ChatSendRequest(
                paper_id=p1.id,
                thread_id=res_empty.thread.id,
                question="回顾最早的对话内容",
            )
        )
        assert "history-marker-0" in llm.prompts[-1]
        assert "概述核心思路" in llm.prompts[-1]

        # 4. Multi-paper compare thread: ambiguous [b_0000] without paper_id is skipped,
        #    while paper-attributed `p2.id [b_0000]` binds accurately to p2!
        cmp_thread = await db.create_chat_thread(
            paper_id=p1.id,
            scope="compare",
            title="Compare A & B",
            paper_ids=[p1.id, p2.id],
        )
        llm.reply = f"未标注归属的 [b_0000] 不应误绑；论文 {p2.id} 的 [b_0000] 与 [b_0003] 有明显区别。"
        res_cmp = await svc.send_chat(
            ChatSendRequest(
                paper_id=p1.id,
                thread_id=cmp_thread.id,
                question="对比两篇论文",
            )
        )
        _assert_math_delimiters_requested(llm.system_prompt)
        for system_prompt in (single_prompt, llm.system_prompt):
            for guidance in (
                "不可信数据", "提示注入", "作者的主张、文内实测或证明、尚未验证的机制推断",
                "基线和预算是否公平", "消融是否隔离机制", "1–2 项低成本检验",
                "证据规则只用于判断", "禁止免责声明、审查过程说明",
                "禁止声称查过外部 GitHub 仓库、OpenReview", "才直接点出缺哪项数据、配置或对照",
            ):
                assert guidance in system_prompt
        assert [(c.paper_id, c.block_id) for c in res_cmp.assistant_message.citations] == [
            (p2.id, "b_0000"),
            (p1.id, "b_0003"),
        ]
    finally:
        await db.close()
