"""Cross-store block replacement and bilingual rendering regressions."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import httpx
import pymupdf
import pytest
from bs4 import BeautifulSoup
from fastapi import FastAPI

from backend import sources
from backend.config import (
    QA_COMPRESSION_MIN_ZH_RATIO,
    get_paper_assets_dir,
    get_paper_dir,
)
from backend.db import Database, PaperStructureChangedError
from backend.routes.papers import router
from backend.scheduler import JobScheduler
from backend.schemas import (
    AnnotationCreate,
    DiagramNodeInfo,
    DiagramResponse,
    FocusBlockItem,
    FocusMapResponse,
    InsightAnchor,
    InsightVerdict,
    LayoutBlockGroup,
    LayoutCalloutItem,
    LayoutMarginNote,
    PaperBlock,
    PaperDetail,
    PaperInsight,
    PaperLayoutHints,
    PlaceholderItem,
    QualityIssue,
    QualityReport,
    TocItem,
)
from backend.security import render_translated_html
from backend.sources.front_matter import FrontMatterReview
from backend.sources.integrity import TEX_PDF_SAME_VERSION
from backend.sources.pdf_visuals import BROKEN_TABLE_AUDITED, VISUAL_AUDITED, VisualAlignmentReport
from backend.translator import pipeline as pipeline_mod
from backend.translator.llm_client import LLMAuthError, LLMConfigError
from backend.translator.pipeline import TranslationPipeline
from backend.translator.qa import validate_block_translation


@pytest.fixture
async def db(tmp_path: Path) -> AsyncIterator[Database]:
    database = Database(tmp_path / "test.db")
    await database.init_db()
    try:
        yield database
    finally:
        await database.close()


def _block(paper_id: str, block_id: str, order: int, text: str, **fields: Any) -> PaperBlock:
    return PaperBlock(
        paper_id=paper_id, block_id=block_id, order_index=order,
        en_html=f"<p>{text}</p>", en_text=text, en_plain=text, **fields,
    )


def _make_pdf(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "origin.pdf"
    with pymupdf.open() as doc:
        doc.new_page()
        doc.set_toc([[1, "Introduction", 1], [2, "Methods", 1], [3, "Appendix", 1]])
        doc.save(path)
    return path


def _app(db: Database, data_dir: Path) -> FastAPI:
    app = FastAPI()
    app.include_router(router)
    app.state.db = db
    app.state.data_dir = data_dir
    app.state.event_bus = SimpleNamespace(emit=AsyncMock())
    app.state.translation_pipeline = TranslationPipeline(db, SimpleNamespace(), data_dir=data_dir)
    return app


async def _paper(db: Database) -> PaperDetail:
    return await db.create_paper(
        canonical_key="fixture:article", input_raw="https://example.org/article",
        input_kind="html_url", title="Fixture article",
    )


async def test_structure_refresh_cleans_title_metadata_and_preserves_annotated_spacers(
    db: Database, tmp_path: Path,
) -> None:
    paper = await _paper(db)
    polluted_zh = "对照试验\n致谢：研究团队。@example.org"
    title = _block(
        paper.id, "title", 0, "A controlled trial Thanks: Research team. @example.org",
        kind="title", dom_tag="h1",
        draft_zh=polluted_zh, draft_zh_html=polluted_zh, status="draft",
    )
    title.en_html = 'A controlled trial<span class="ltx_pubnotes">Thanks: Research team. @example.org</span>'
    spacer = PaperBlock(
        paper_id=paper.id, block_id="gap", order_index=1, kind="passthrough", dom_tag="table", translatable=False,
        en_text="", en_html='<div class="pf-scroll-x"><table class="ltx_tabular"><tr><td>'
        '<span class="ltx_rule" style="width:24pt;height:0pt"></span></td></tr></table></div>',
    )
    kept = spacer.model_copy(update={"block_id": "kept", "order_index": 2})
    await db.replace_paper_blocks(paper.id, [title, spacer, kept])
    await db.update_paper(paper.id, title=title.en_text, title_zh=polluted_zh.replace("\n", " "))
    annotation = await db.create_annotation(paper.id, AnnotationCreate(
        block_id="kept", target_lang="en", start_offset=0, end_offset=0, note_md="Keep this anchor.",
    ))
    pipeline = TranslationPipeline(db, SimpleNamespace(), data_dir=tmp_path)
    updated = await pipeline.refresh_structure(paper.id)
    assert updated.title == "A controlled trial" and updated.title_zh == "对照试验"
    clean_title, saved_spacer = await db.list_blocks(paper.id)
    assert clean_title.en_text == clean_title.en_html == "A controlled trial"
    assert clean_title.draft_zh == clean_title.draft_zh_html == "对照试验"
    assert saved_spacer.block_id == kept.block_id and saved_spacer.order_index == 1
    assert await db.list_annotations(paper.id) == [annotation]
    await pipeline.refresh_structure(paper.id)
    assert await db.list_blocks(paper.id) == [clean_title, saved_spacer]


async def test_prescan_injects_deduplicated_library_org_hints_excluding_current_paper(
    db: Database, tmp_path: Path,
) -> None:
    current = await _paper(db)
    await db.update_paper(current.id, primary_org="Current author institution", org_domain="current.example.org")
    for number, org in enumerate(("Example Lab", "EXAMPLE LAB", "Another Institute")):
        prior = await db.create_paper(canonical_key=f"fixture:org-{number}", input_raw="fixture", input_kind="html_url")
        domain = "example.org" if number < 2 else "institute.example.com"
        await db.update_paper(prior.id, primary_org=org, org_domain=domain)
    block = _block(current.id, "intro", 0, "This work was developed at Example Lab.")
    await db.replace_paper_blocks(current.id, [block])
    complete = AsyncMock(return_value=("{}", "offline"))
    pipeline = TranslationPipeline(db, SimpleNamespace(complete=complete), data_dir=tmp_path)
    await pipeline.run_prescan(current.id)
    prompt = complete.await_args.kwargs["user_prompt"]
    heading, hint_json, *_ = prompt.splitlines()
    assert heading == "# 论文库已有机构参考"
    hints = json.loads(hint_json)
    assert [hint["org_domain"] for hint in hints] == ["example.org", "institute.example.com"]


@pytest.mark.parametrize("visual_source", [None, "pdf_crop", "vlm_crop"])
async def test_refresh_structure_repairs_legacy_blocks_and_preserves_notes(
    db: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, visual_source: str | None,
) -> None:
    paper = await _paper(db)
    zero_box = '<span class="ltx_inline-block" style="width:0.0pt;color:navy">3.1</span>'
    heading = _block(paper.id, "heading", 0, "3.1 Measurements", kind="heading").model_copy(update={
        "en_html": f"{zero_box} Measurements",
    })
    item = _block(
        paper.id, "item", 1, r"◇ \diamond Inspect the results.", kind="list_item", status="polished",
        draft_zh="查看结果。", draft_zh_html="<p>查看结果。</p>", active_zh_version="polished",
        polished_zh=r"◇ \diamond 检查实验结果。", polished_zh_html=r"<p>◇ \diamond 检查实验结果。</p>",
    )
    controls = [
        _block(paper.id, "prose", 2, r"◇ \diamond Inspect the results."),
        _block(paper.id, "code", 3, r"""<code>◇ \diamond Inspect the results.</code>""", kind="list_item"),
        _block(paper.id, "multi", 4, r"◇ \diamond \times Inspect the results.", kind="list_item"),
        _block(paper.id, "command", 5, r"◇ \command{arg} is a macro.", kind="list_item"),
    ]
    controls[1].en_text = r"◇ \diamond Inspect the results."
    table = _block(
        paper.id, "table", 6, "Score 0.95", status="draft",
        dom_attrs={"text_visual_kind": "table", "id": "T1", "caption_text": "Table 1: Trial scores."},
        draft_zh="分数", draft_zh_html="<p>分数</p>",
    ).model_copy(update={
        "en_html": '<span class="ltx_tabular"><span class="ltx_tr"><span class="ltx_td">Score 0.95</span></span></span>',
    })
    await db.replace_paper_blocks(paper.id, [heading, item, *controls, table])
    annotation = await db.create_annotation(paper.id, AnnotationCreate(
        block_id=item.block_id, target_lang="en", start_offset=11, end_offset=18, selected_text="Inspect",
        note_md="Read the results later.",
    ))
    monkeypatch.setattr(pipeline_mod, "verify_front_matter", AsyncMock(return_value=FrontMatterReview()))
    if visual_source:
        from backend.sources import visual_audit

        directory = get_paper_dir(paper.id, tmp_path)
        directory.mkdir(parents=True, exist_ok=True)
        with pymupdf.open() as doc:
            page = doc.new_page(width=500, height=700)
            if visual_source == "pdf_crop":
                page.insert_text((45, 70), table.dom_attrs["caption_text"])
            page.draw_rect(pymupdf.Rect(50, 90, 400, 180))
            page.insert_text((60, 110), "Score 0.95")
            doc.save(directory / "origin.pdf")
        inspect = AsyncMock(return_value={"visuals": [{
            "kind": "table", "after_block_id": table.block_id, "missing_block_id": table.block_id,
            "bbox_1000": [90, 123, 810, 267],
        }]})
        monkeypatch.setattr(visual_audit, "ask_page_structure", inspect)
    app = _app(db, tmp_path)
    app.state.translation_pipeline.llm = SimpleNamespace(complete=AsyncMock())
    original = await db.list_blocks(paper.id)
    url = f"/api/papers/{paper.id}/refresh-structure"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://tests") as client:
        result = await client.post(url)
        assert result.status_code == 200, result.text
        saved = await db.list_blocks(paper.id)
        assert "width:" not in saved[0].en_html and "color:navy" in saved[0].en_html
        assert saved[1].en_html == "<p>◇ Inspect the results.</p>"
        assert saved[1].en_plain == saved[1].en_text == "◇ Inspect the results."
        assert saved[1].draft_zh_html == item.draft_zh_html
        assert saved[1].polished_zh_html == "<p>◇ 检查实验结果。</p>" and saved[1].status == "polished"
        assert saved[2:6] == original[2:6]
        assert await db.list_annotations(paper.id) == [annotation]
        assert saved[6].block_id == table.block_id
        if visual_source:
            assert inspect.await_count == int(visual_source == "vlm_crop")
            assert saved[6].dom_attrs["visual_source"] == visual_source
            asset = get_paper_assets_dir(paper.id, data_dir=tmp_path) / saved[6].dom_attrs["visual_asset"]
            assert asset.read_bytes().startswith(b"\x89PNG")
            assert await db.update_block_draft(
                paper.id, table.block_id, draft_zh="旧的翻译任务", draft_zh_html="<p>旧的翻译任务</p>",
            ) is None
            assert await db.update_block_status(paper.id, table.block_id, status="failed") is None
        else:
            assert saved[6] == original[6]
        assert (await client.post(url)).status_code == 200
        assert await db.list_blocks(paper.id) == saved


@pytest.mark.parametrize("provider", ["available", "auth_error", "config_error", "unavailable"])
async def test_default_structure_refresh_audits_only_new_broken_tables(
    db: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str,
) -> None:
    paper = await _paper(db)
    pdf = tmp_path / "origin.pdf"
    with pymupdf.open() as doc:
        for number in range(1, 4):
            page = doc.new_page()
            page.draw_rect(pymupdf.Rect(50, 90, 400, 180))
            page.insert_text((45, 210), f"Figure {number}: Independent trial.")
        doc.save(pdf)
    await db.update_paper(paper.id, origin_pdf_path=str(pdf))
    table = PaperBlock(
        paper_id=paper.id, block_id="grid", order_index=0, kind="passthrough",
        status="skipped", dom_tag="span", translatable=False, dom_attrs={"pdf_page": "2"},
        en_html='<span class="ltx_tabular"><span class="ltx_tr"><span class="ltx_td">Score</span></span></span>',
        en_text="",
    )
    figure = table.model_copy(update={
        "block_id": "figure", "order_index": 1, "dom_tag": "figure",
        "dom_attrs": {"pdf_page": "3", "id": "F3", "caption_text": "Figure 3: Independent trial."},
        "en_html": '<figure class="ltx_figure"><svg class="ltx_picture" viewBox="0 0 10 10">'
                   '<text x="0" y="40">Clipped</text></svg></figure>',
    })
    await db.replace_paper_blocks(paper.id, [table, figure])
    monkeypatch.setattr(pipeline_mod, "verify_front_matter", AsyncMock(return_value=FrontMatterReview()))
    align = Mock(side_effect=lambda _paper_id, blocks, *_: (blocks, {}, VisualAlignmentReport()))
    monkeypatch.setattr(pipeline_mod, "_stage_structure_visuals", align)
    complete = AsyncMock(return_value=(json.dumps({"visuals": [{
        "kind": "figure", "caption": "Figure 2: Independent trial.", "after_block_id": table.block_id,
        "bbox_1000": [70, 100, 700, 240],
    }]}), "mock"))
    complete.side_effect = {
        "auth_error": LLMAuthError("provider rejected", status_code=401),
        "config_error": LLMConfigError("missing model"),
    }.get(provider)
    llm = None if provider == "unavailable" else SimpleNamespace(complete=complete)
    pipeline = TranslationPipeline(db, llm, data_dir=tmp_path)
    original = await db.list_blocks(paper.id)

    for _ in range(2):
        assert await pipeline.refresh_structure(paper.id) is not None
        saved = await db.list_blocks(paper.id)
        assert len(saved) == 2 and saved[1] == original[1]
        assert saved[0].en_html == original[0].en_html
        assert saved[0].dom_attrs.get(BROKEN_TABLE_AUDITED) == ("true" if provider == "available" else None)
        assert saved[0].dom_attrs.get(VISUAL_AUDITED) == ("true" if provider == "available" else None)
    assert [call.args[-1] for call in align.call_args_list] == [{"grid"}] * (1 if provider == "available" else 2)
    assert complete.await_count == {"available": 1, "auth_error": 2, "config_error": 2, "unavailable": 0}[provider]
    for call in complete.await_args_list:
        evidence = json.loads(call.kwargs["user_prompt"])
        assert evidence["page"] == 2 and evidence["missing_shells"] == evidence["broken_table_shells"] == ["grid"]
        assert evidence["missing_captions"] == evidence["suspect_svg_shells"] == []
    assert not list(get_paper_assets_dir(paper.id, data_dir=tmp_path).glob("*.png"))
    if provider == "available":
        audited_figure = saved[1].model_copy(update={"dom_attrs": {**saved[1].dom_attrs, VISUAL_AUDITED: "true"}})
        explicit = AsyncMock(return_value=([saved[0], audited_figure], {}))
        monkeypatch.setattr(pipeline_mod, "audit_html_visuals", explicit)
        assert await pipeline.refresh_structure(paper.id, audit_visuals=True) is not None
        assert align.call_args.args[-1] == {"grid", "figure"}
        explicit.assert_awaited_once()
        assert await pipeline.refresh_structure(paper.id, audit_visuals=True) is not None
        assert align.call_args.args[-1] == {"grid"}


@pytest.mark.parametrize("phase", ["initial", "draft", "polished"])
async def test_single_retranslation_handles_blocks_replaced_by_visuals(
    db: Database, monkeypatch: pytest.MonkeyPatch, phase: str,
) -> None:
    paper = await _paper(db)
    block = _block(paper.id, "scores", 0, "The method scores candidates based on the observed measurements.")
    visual = block.model_copy(update={
        "kind": "passthrough", "translatable": False, "status": "skipped", "en_html": '<img src="scores.png">',
    })
    complete = AsyncMock(return_value=('<block id="scores">该方法根据观测数据对候选项进行评分。</block>', "mock"))
    emit = AsyncMock()
    pipeline = TranslationPipeline(db, SimpleNamespace(complete=complete), emit_event=emit)
    if phase == "initial":
        await db.replace_paper_blocks(paper.id, [visual])
        with pytest.raises(ValueError, match="Block is not translatable"):
            await pipeline.retranslate_single_block(paper.id, block.block_id)
        complete.assert_not_awaited()
    else:
        # Also exercise draft rejection when an existing polished translation would normally be updated.
        block.polished_zh = "旧译文。"
        await db.replace_paper_blocks(paper.id, [block])
        method = f"update_block_{phase}"
        write = getattr(db, method)

        async def replace_before_write(*args, **kwargs):
            await db.replace_paper_blocks(paper.id, [visual])
            return await write(*args, **kwargs)

        monkeypatch.setattr(db, method, replace_before_write)
        if phase == "draft":
            monkeypatch.setattr(db, "update_block_polished", AsyncMock())
        updated = await pipeline.retranslate_single_block(paper.id, block.block_id)
        complete.assert_awaited_once()
        if phase == "draft":
            db.update_block_polished.assert_not_awaited()
        assert updated == await db.get_block(paper.id, block.block_id)
        assert updated.status == "skipped" and updated.draft_zh is updated.polished_zh is None
    emit.assert_not_awaited()


async def test_stage_three_does_not_fail_or_retry_a_block_converted_during_translation(db: Database) -> None:
    paper = await _paper(db)
    block = _block(paper.id, "scores", 0, "The table contains independent scores.")
    await db.replace_paper_blocks(paper.id, [block])

    async def complete(**_):
        await db.replace_paper_blocks(paper.id, [block.model_copy(update={
            "kind": "passthrough", "translatable": False, "status": "skipped",
        })])
        return "", "mock"

    llm = SimpleNamespace(complete=AsyncMock(side_effect=complete))
    emit = AsyncMock()
    pipeline = TranslationPipeline(db, llm, emit_event=emit, recovery_delays=(0, 0))
    stats = await pipeline.run_translate_html(paper.id)
    assert stats["failed"] == stats["retried"] == 0
    llm.complete.assert_awaited_once()
    assert all(call.args[0].event != "block_failed" for call in emit.await_args_list)
    assert (await db.get_block(paper.id, block.block_id)).status == "skipped"


@pytest.mark.parametrize("entrypoint", ["replace", "update", "structure", "visuals", "pdf_visuals"])
async def test_block_mutations_synchronize_reader_artifacts(
    db: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entrypoint: str,
) -> None:
    paper = await _paper(db)
    if entrypoint == "pdf_visuals":
        await db.update_paper(paper.id, source_kind="local_pdf")
    paper_dir = get_paper_dir(paper.id, tmp_path)
    _make_pdf(paper_dir)
    body = _block(
        paper.id, "body", 0, "Live body evidence.", dom_attrs={"visual_source": "vlm_crop"},
        draft_zh="这段译文会保留。", draft_zh_html="<p>这段译文会保留。</p>", status="draft",
    )
    divider = _block(
        paper.id, "old-divider", 1, "Appendix retiredword", kind="heading",
        section_id="appendix", section_title="Appendix", section_level=1, dom_tag="h2",
    )
    await db.replace_paper_blocks(paper.id, [body, divider], preserve_translation_state=True)
    await db.update_paper(
        paper.id, last_scroll_anchor=divider.block_id,
        insight=PaperInsight(verdict=InsightVerdict(anchors=[InsightAnchor(
            label="Appendix", block_id=divider.block_id,
        )])),
    )
    diagram = DiagramResponse(paper_id=paper.id, mermaid_code="graph TD; old --> live", nodes=[
        DiagramNodeInfo(id="old", label="Old", detail="Still useful", block_id=divider.block_id),
        DiagramNodeInfo(id="live", label="Live", detail="Still anchored", block_id=body.block_id),
    ])
    await db.upsert_paper_diagram(diagram)
    annotation = await db.create_annotation(paper.id, AnnotationCreate(
        block_id=body.block_id, target_lang="en", start_offset=0, end_offset=4, note_md="evidencenote",
    ))
    hints_path = paper_dir / "layout_hints.json"
    focus_path = paper_dir / "focus_map.json"
    hints = PaperLayoutHints(
        paper_id=paper.id, llm_enriched=True, masthead_style="editorial_left", summary_notes="Cached notes",
        block_roles={divider.block_id: "appendix_divider", body.block_id: "runin_heading"},
        callouts=[LayoutCalloutItem(block_id=b.block_id) for b in (body, divider)],
        compact_block_ids=[body.block_id, divider.block_id],
    )
    focus = FocusMapResponse(
        paper_id=paper.id, total_translatable=99, generated_at="fixture",
        items=[FocusBlockItem(block_id=b.block_id, reason="Evidence", category="key_result") for b in (body, divider)],
    )
    hints_path.write_text(hints.model_dump_json(exclude={"layout_version", "groups", "margin_notes"}), encoding="utf-8")
    focus_path.write_text(focus.model_dump_json(), encoding="utf-8")
    assert (await db.search("retiredword", paper_id=paper.id)).total == 1

    original = await db.list_blocks(paper.id)
    fresh = divider.model_copy(update={
        "block_id": "new-divider", "en_text": "Appendix freshword",
        "en_plain": "Appendix freshword", "en_html": "<h2>Appendix freshword</h2>",
    })
    replacement = [original[0], fresh]
    if entrypoint == "replace":
        await db.replace_paper_blocks(paper.id, replacement, preserve_translation_state=True)
    elif entrypoint == "update":
        await db.update_paper(paper.id, block_replacement=(original, replacement))
    else:
        app = _app(db, tmp_path)
        if entrypoint == "structure":
            monkeypatch.setattr(pipeline_mod, "verify_front_matter", AsyncMock(return_value=FrontMatterReview()))
            audit = AsyncMock(return_value=(replacement, {}))
            monkeypatch.setattr(pipeline_mod, "audit_html_visuals", audit)
            url = f"/api/papers/{paper.id}/refresh-structure?audit_visuals=true"
        else:
            def align(paper_id, blocks, *, force, **kwargs):
                assert paper_id == paper.id and force == (entrypoint == "visuals")
                assert blocks[0].dom_attrs["visual_source"] == "vlm_crop"
                visual = blocks[0]
                if force:
                    visual = visual.model_copy(update={"dom_attrs": {"visual_source": "pdf_crop"}})
                return [visual, fresh], VisualAlignmentReport(upgraded_count=int(force))

            monkeypatch.setattr(sources, "align_blocks_with_pdf_visuals", align)
            url = f"/api/papers/{paper.id}/refresh-visuals?force=true"
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://tests") as client:
            response = await client.post(url)
        assert response.status_code == 200, response.text
        if entrypoint == "structure":
            audit.assert_awaited_once()
        else:
            expected_updates = [body.block_id, fresh.block_id] if entrypoint == "visuals" else [fresh.block_id]
            assert response.json()["updated_block_ids"] == expected_updates
            app.state.event_bus.emit.assert_awaited_once()

    current = await db.get_paper(paper.id)
    assert current.last_scroll_anchor is None
    assert current.insight.verdict.anchors[0].block_id == fresh.block_id
    assert current.translated_blocks == 1
    assert (await db.get_block(paper.id, body.block_id)).draft_zh == body.draft_zh
    assert await db.list_annotations(paper.id) == [annotation]
    stored_diagram = await db.get_paper_diagram(paper.id)
    assert [(node.id, node.block_id) for node in stored_diagram.nodes] == [("old", None), ("live", body.block_id)]
    assert stored_diagram.mermaid_code == diagram.mermaid_code
    assert (await db.search("retiredword", paper_id=paper.id)).total == 0
    assert {hit.block_id for hit in (await db.search("freshword", paper_id=paper.id)).hits} == {fresh.block_id}
    assert {hit.block_id for hit in (await db.search("evidencenote", paper_id=paper.id)).hits} == {body.block_id}

    updated_hints = PaperLayoutHints.model_validate_json(hints_path.read_bytes())
    assert updated_hints.layout_version == 1 and updated_hints.groups == updated_hints.margin_notes == []
    assert updated_hints.block_roles == {fresh.block_id: "appendix_divider"}
    assert updated_hints.compact_block_ids == [body.block_id]
    assert [item.block_id for item in updated_hints.callouts] == [body.block_id]
    assert (updated_hints.llm_enriched, updated_hints.masthead_style, updated_hints.summary_notes) == (
        True, "editorial_left", "Cached notes",
    )
    updated_focus = FocusMapResponse.model_validate_json(focus_path.read_bytes())
    assert updated_focus.items == [focus.items[0]] and updated_focus.total_translatable == 2


@pytest.mark.parametrize("publish_late", [False, True])
async def test_layout_groups_survive_only_while_contiguous(
    db: Database, tmp_path: Path, publish_late: bool,
) -> None:
    paper = await _paper(db)
    paper_dir = get_paper_dir(paper.id, tmp_path)
    _make_pdf(paper_dir)
    blocks = [_block(paper.id, f"block_{i}", i, f"Paragraph {i}") for i in range(8)]
    await db.replace_paper_blocks(paper.id, blocks)
    group = LayoutBlockGroup(block_ids=["block_0", "block_1"], kind="key_points", title="Core results")
    hints = PaperLayoutHints(
        paper_id=paper.id, layout_version=2, llm_enriched=True,
        groups=[
            group,
            LayoutBlockGroup(block_ids=["block_2", "block_3"], kind="steps"),
            LayoutBlockGroup(block_ids=["block_4", "block_5"], kind="secondary_detail"),
            LayoutBlockGroup(block_ids=["block_7", "block_6"], kind="comparison"),
            LayoutBlockGroup(block_ids=["block_6"], kind="steps"),
        ],
        margin_notes=[
            LayoutMarginNote(block_id="block_2", label="Kept"),
            LayoutMarginNote(block_id="block_4", label="Removed"),
        ],
    )
    path = paper_dir / "layout_hints.json"
    if not publish_late:
        path.write_text(hints.model_dump_json(), encoding="utf-8")

    footnote = _block(paper.id, "footnote", 0, "Footnote", translatable=False, kind="footnote")
    replacement = [*blocks[:3], footnote, blocks[3], *blocks[5:]]
    await db.replace_paper_blocks(paper.id, [
        block.model_copy(update={"order_index": index}) for index, block in enumerate(replacement)
    ])
    if publish_late:
        await db.write_paper_cache(paper.id, lambda: path.write_text(hints.model_dump_json(), encoding="utf-8"))

    updated = PaperLayoutHints.model_validate_json(path.read_bytes())
    assert updated.layout_version == 2 and updated.llm_enriched
    assert updated.groups == [group]
    assert updated.margin_notes == hints.margin_notes[:1]


async def test_deleted_block_references_are_pruned_without_a_pdf(db: Database, tmp_path: Path) -> None:
    paper = await _paper(db)
    removed = _block(paper.id, "gone", 0, "Old appendix", kind="heading")
    await db.replace_paper_blocks(paper.id, [removed])
    paper_dir = get_paper_dir(paper.id, tmp_path)
    paper_dir.mkdir(parents=True, exist_ok=True)
    hints = PaperLayoutHints(paper_id=paper.id, block_roles={removed.block_id: "appendix_divider"})
    path = paper_dir / "layout_hints.json"
    path.write_text(hints.model_dump_json(), encoding="utf-8")
    await db.replace_paper_blocks(paper.id, [])
    assert PaperLayoutHints.model_validate_json(path.read_bytes()).block_roles == {}

    # A cache or diagram generated against the old block set can finish after the replacement.
    await db.write_paper_cache(paper.id, lambda: path.write_text(hints.model_dump_json(), encoding="utf-8"))
    assert PaperLayoutHints.model_validate_json(path.read_bytes()).block_roles == {}
    await db.upsert_paper_diagram(DiagramResponse(paper_id=paper.id, nodes=[
        DiagramNodeInfo(id="n", label="Old", detail="Old notes", block_id=removed.block_id),
    ]))
    assert (await db.get_paper_diagram(paper.id)).nodes[0].block_id is None


async def test_annotated_block_refuses_non_destructive_replacement(
    db: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paper = await _paper(db)
    _make_pdf(get_paper_dir(paper.id, tmp_path))
    block = _block(paper.id, "annotated", 0, "Indexed passage")
    await db.replace_paper_blocks(paper.id, [block], last_scroll_anchor=block.block_id)
    annotation = await db.create_annotation(paper.id, AnnotationCreate(
        block_id=block.block_id, target_lang="en", start_offset=0, end_offset=7,
    ))
    before = await db.list_blocks(paper.id)
    with pytest.raises(PaperStructureChangedError):
        await db.replace_paper_blocks(paper.id, [], expected_blocks=before, preserve_translation_state=True)

    def align(paper_id, blocks, *, data_dir, **kwargs):
        new_assets = get_paper_assets_dir(paper_id, data_dir)
        new_assets.mkdir(parents=True)
        (new_assets / "candidate.png").write_bytes(b"preview")
        return [], VisualAlignmentReport()

    monkeypatch.setattr(sources, "align_blocks_with_pdf_visuals", align)
    app = _app(db, tmp_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://tests") as client:
        response = await client.post(f"/api/papers/{paper.id}/refresh-visuals")
    assert response.status_code == 409
    assert await db.list_blocks(paper.id) == before
    assert await db.list_annotations(paper.id) == [annotation]
    assert (await db.get_paper(paper.id)).last_scroll_anchor == block.block_id
    assert (await db.search("Indexed", paper_id=paper.id)).total == 1
    assert not (get_paper_assets_dir(paper.id, tmp_path) / "candidate.png").exists()


@pytest.mark.parametrize(
    ("has_pdf", "issue_codes", "use_tex"),
    [
        pytest.param(True, None, True, id="legacy-without-report"),
        pytest.param(True, [], False, id="unverified-revision"),
        pytest.param(True, [TEX_PDF_SAME_VERSION], True, id="matched-revision"),
        pytest.param(True, [TEX_PDF_SAME_VERSION, "pdf_text_divergence"], False, id="divergence-overrides-match"),
        pytest.param(False, [], True, id="tex-only"),
        pytest.param(False, ["pdf_text_divergence"], False, id="known-divergence-without-pdf"),
    ],
)
async def test_visual_refresh_uses_only_compatible_tex(
    db: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    has_pdf: bool, issue_codes: list[str] | None, use_tex: bool,
) -> None:
    paper = await _paper(db)
    paper_dir = get_paper_dir(paper.id, tmp_path)
    paper_dir.mkdir(parents=True)
    origin = _make_pdf(paper_dir) if has_pdf else None
    tex = paper_dir / "source.tex"
    tex.write_text(r"\begin{document}Example\end{document}", encoding="utf-8")
    report = None if issue_codes is None else QualityReport(
        passed=True, decision="html_ok", source_kind="html_direct",
        issues=[QualityIssue(code=code, severity="warn", message=code) for code in issue_codes],
    )
    block = _block(paper.id, "body", 0, "Figure evidence.")
    await db.replace_paper_blocks(paper.id, [block], quality_report=report)
    monkeypatch.setattr(sources, "resolve_input", AsyncMock(return_value=sources.ResolvedInput(
        paper.input_raw, paper.input_kind, paper.canonical_key,
    )))
    monkeypatch.setattr(sources, "ensure_origin_pdf", AsyncMock(return_value=None))
    align = Mock(side_effect=lambda paper_id, blocks, **kwargs: (blocks, VisualAlignmentReport()))
    monkeypatch.setattr(sources, "align_blocks_with_pdf_visuals", align)

    app = _app(db, tmp_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://tests") as client:
        response = await client.post(f"/api/papers/{paper.id}/refresh-visuals")
    if not has_pdf and not use_tex:
        assert response.status_code == 400
        align.assert_not_called()
    else:
        assert response.status_code == 200, response.text
        align.assert_called_once()
        assert align.call_args.kwargs["pdf_path"] == origin
        assert align.call_args.kwargs["tex_archive_path"] == (tex if use_tex else None)


async def test_visual_refresh_with_empty_staging_does_not_write(
    db: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paper = await _paper(db)
    await db.replace_paper_blocks(paper.id, [_block(paper.id, "body", 0, "Figure evidence.")])
    blocks = await db.list_blocks(paper.id)

    def align(paper_id, blocks, *, data_dir, **kwargs):
        (get_paper_assets_dir(paper_id, data_dir) / "empty").mkdir(parents=True)
        return blocks, VisualAlignmentReport()

    monkeypatch.setattr(sources, "align_blocks_with_pdf_visuals", align)
    replace = AsyncMock(wraps=db.replace_paper_blocks)
    monkeypatch.setattr(db, "replace_paper_blocks", replace)
    _, updated, changed = await pipeline_mod.refresh_pdf_visual_blocks(
        db, paper, blocks, data_dir=tmp_path, pdf_path=None,
    )
    assert updated == [] and not changed
    replace.assert_not_awaited()


@pytest.mark.parametrize("valid_toc", [True, False])
async def test_partial_polish_preserves_or_rebuilds_pdf_toc(
    db: Database, tmp_path: Path, valid_toc: bool,
) -> None:
    paper = await _paper(db)
    _make_pdf(get_paper_dir(paper.id, tmp_path))
    draft = dict(draft_zh="初译", draft_zh_html="<p>初译</p>", status="draft")
    intro = _block(
        paper.id, "intro", 0, "Introduction", kind="heading", section_id="intro", section_level=1, **draft,
    )
    methods = _block(
        paper.id, "methods", 1, "Methods", kind="heading", section_id="method", section_level=1, **draft,
    )
    original_toc = [
        TocItem(section_id="intro", title_en="Introduction", first_block_id=intro.block_id, level=1),
        TocItem(
            section_id="method", title_en="Methods", level=2,
            first_block_id=methods.block_id if valid_toc else "retired",
        ),
    ]
    await db.replace_paper_blocks(paper.id, [intro, methods], preserve_translation_state=True, toc=original_toc)
    await db.update_block_polished(
        paper.id, methods.block_id, polished_zh="研究方法", polished_zh_html="<p>研究方法</p>", apply_immediately=False,
    )
    assert await db.apply_polished_blocks(paper.id) == 1
    current = await db.get_paper(paper.id)
    assert not current.polish_applied
    assert (await db.get_block(paper.id, intro.block_id)).active_zh_text() == "初译"
    assert [(item.first_block_id, item.level, item.title_zh) for item in current.toc] == [
        (intro.block_id, 1, "初译"), (methods.block_id, 2, "研究方法"),
    ]
    await db.update_block_polished(
        paper.id, intro.block_id, polished_zh="引言", polished_zh_html="<p>引言</p>", apply_immediately=False,
    )
    assert await db.apply_polished_blocks(paper.id) == 1
    assert (await db.get_paper(paper.id)).polish_applied


@pytest.mark.parametrize("job_state", ["idle", "active", "raced"])
async def test_lazy_origin_pdf_reconciles_toc_and_aligns_only_without_job_conflicts(
    db: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, job_state: str,
) -> None:
    paper = await _paper(db)
    intro = _block(paper.id, "intro", 0, "Introduction", kind="heading", section_id="intro", section_level=1)
    methods = _block(paper.id, "methods", 1, "Methods", kind="heading", section_id="methods", section_level=1)
    await db.replace_paper_blocks(paper.id, [intro, methods], available_modes=["html"], toc=[
        TocItem(section_id=block.section_id, title_en=block.en_text, first_block_id=block.block_id, level=1)
        for block in (intro, methods)
    ])
    pdf = _make_pdf(get_paper_dir(paper.id, tmp_path))
    emit = AsyncMock()
    scheduler = JobScheduler(
        db=db, event_bus=SimpleNamespace(emit=emit), pipeline=None, babel_runner=None, data_dir=tmp_path,
    )
    monkeypatch.setattr(sources, "ensure_origin_pdf", AsyncMock(return_value=pdf))
    monkeypatch.setattr(sources, "has_unupgraded_visual_blocks", lambda *args, **kwargs: True)
    loop = asyncio.get_running_loop()

    def align(paper_id, blocks, *, force, **kwargs):
        assert job_state != "active" and not force
        if job_state == "raced":
            asyncio.run_coroutine_threadsafe(db.create_job(paper_id), loop).result(timeout=2)
        return [*blocks, _block(paper_id, "figure", 2, "Newly aligned visual")], VisualAlignmentReport()

    monkeypatch.setattr(sources, "align_blocks_with_pdf_visuals", align)
    if job_state == "active":
        await db.create_job(paper.id)
    scheduler._schedule_lazy_origin_pdf(paper.id, object())
    await asyncio.wait_for(scheduler._lazy_pdf_tasks[paper.id], timeout=5)

    current = await db.get_paper(paper.id)
    assert current.origin_pdf_path == str(pdf) and "pdf_origin" in current.available_modes
    assert [(item.first_block_id, item.level) for item in current.toc] == [
        (intro.block_id, 1), (methods.block_id, 2),
    ]
    assert ((await db.get_block(paper.id, "figure")) is not None) == (job_state == "idle")
    emit.assert_awaited_once()


def test_translated_placeholders_strip_html_ids_and_keep_local_svg_references() -> None:
    math = '<a id="cite" href="#ref"><math id="eq" xml:id="legacy"><mi id="symbol">x</mi></math></a>'
    svg = (
        '<svg id="picture" viewBox="0 0 10 10"><defs><clipPath id="clip"><rect width="10"/></clipPath>'
        '<linearGradient id="gradient"><stop offset="0"/></linearGradient><path id="shape"/></defs>'
        '<use xlink:href="#shape" clip-path="url(#clip)" fill="url(#gradient)"/>'
        '<use href="#shape"/></svg>'
    )
    templates = [
        PlaceholderItem(id="0", kind="math", raw_html=math),
        PlaceholderItem(id="1", kind="inline_html", raw_html=svg),
    ]
    translated = render_translated_html('`<ph id="0"/>` `<ph id="1"/>` `echo test`', templates)
    assert "`" not in translated and "<code>echo test</code>" in translated
    zh = BeautifulSoup(translated, "html.parser")
    assert zh.a["href"] == "#ref"
    assert not any(tag.has_attr("id") or tag.has_attr("xml:id") for tag in [zh.a, zh.math, zh.mi])
    ids = {tag["id"] for tag in zh.find_all(id=True)}
    assert len(ids) == 4 and all(block_id.startswith("zh-") for block_id in ids)
    assert 'viewBox="0 0 10 10"' in translated
    assert zh.use["clip-path"] == f'url(#{zh.clippath["id"]})'
    assert zh.use["fill"] == f'url(#{zh.lineargradient["id"]})'
    assert zh.use["xlink:href"] == f'#{zh.path["id"]}'
    assert zh.find_all("use")[1]["href"] == f'#{zh.path["id"]}'
    assert not ids.intersection(tag["id"] for tag in BeautifulSoup(math + svg, "html.parser").find_all(id=True))
    second = BeautifulSoup(render_translated_html('<ph id="1"/>', templates[1:]), "html.parser")
    assert not ids.intersection(tag["id"] for tag in second.find_all(id=True))


_LONG_SOURCE = (
    "The model scores every available candidate before selecting the strongest match. "
    "We compare these matches with a manually labeled validation set. "
    "The team repeats the experiment under several different sampling conditions. "
    "Independent reviewers then verify each result against the original report."
)
_SHORT_SOURCE = "We train. We validate. We deploy. We monitor."
_COLLAPSED = "模型会为所有候选项评分并选择匹配度最高的一项，再结合人工标注的验证集和独立审查核对最后的结果。"


@pytest.mark.parametrize(("source", "translation", "threshold"), [
    (_LONG_SOURCE, _COLLAPSED, 1.15),
    (_SHORT_SOURCE, "训练并做验证。", 1.0),
])
def test_sentence_collapse_is_severe_in_short_and_long_blocks(
    source: str, translation: str, threshold: float,
) -> None:
    block = _block("paper", "b1", 0, source)
    qa = validate_block_translation(block, translation)
    assert QA_COMPRESSION_MIN_ZH_RATIO < qa.zh_ratio < threshold
    assert qa.sentence_collapse and qa.severe_compression and not qa.passed
    assert qa.flags == ["possible_compression"]


@pytest.mark.parametrize(("source", "translation", "threshold"), [
    (_SHORT_SOURCE, "训练，验证，部署，监控。", 1.0),
    (_SHORT_SOURCE, "训练、验证；部署、监控。", 1.0),
    (
        _LONG_SOURCE,
        "模型先为所有可用候选项评分，再选出最佳匹配，然后用人工标注的验证集进行比对，在多种采样条件下重复实验，最后由独立审查人员对照原始报告逐项核验。",
        1.15,
    ),
])
def test_joined_chinese_clauses_can_pass_at_full_length(source: str, translation: str, threshold: float) -> None:
    qa = validate_block_translation(_block("paper", "b1", 0, source), translation)
    assert qa.zh_ratio >= threshold
    assert qa.passed and not qa.sentence_collapse and not qa.severe_compression


async def test_retry_exhaustion_does_not_persist_collapsed_translation(db: Database) -> None:
    paper = await _paper(db)
    block = _block(paper.id, "paragraph", 0, _LONG_SOURCE)
    await db.replace_paper_blocks(paper.id, [block])
    complete = AsyncMock(return_value=(f'<block id="{block.block_id}">{_COLLAPSED}</block>', "test"))
    pipeline = TranslationPipeline(db, SimpleNamespace(complete=complete), recovery_delays=())
    stats = await pipeline.run_translate_html(paper.id)
    stored = await db.get_block(paper.id, block.block_id)
    assert stats["failed"] == 1 and stats["retried"] >= 1 and complete.await_count >= 2
    assert stored.status == "failed" and stored.draft_zh is None and stored.draft_zh_html is None


@pytest.mark.parametrize("command", [r"\textbf{重点}", r"\cite[see]{source}", r"\ref{eq:result}"])
def test_raw_latex_requires_retry_but_restored_source_math_is_allowed(command: str) -> None:
    block = _block("paper", "b1", 0, 'We use <ph id="0"/> as input.')
    block.placeholders = [PlaceholderItem(
        id="0", kind="math", raw_html=r'<math alttext="\textbf{x}"><mi>x</mi></math>',
    )]
    qa = validate_block_translation(block, f'输入为 <ph id="0"/>。{command}')
    assert qa.has_hard_errors and "raw_latex" in qa.flags and qa.rendered_html is None
    assert validate_block_translation(block, '输入为 <ph id="0"/>。').passed


@pytest.mark.parametrize(("literal", "rendered"), [
    (r"\boxed{}", r"\boxed{}"),
    (r"`\boxed{}`", r"<code>\boxed{}</code>"),
])
def test_raw_latex_allows_literal_source_macro(literal: str, rendered: str) -> None:
    block = _block("paper", "b1", 0, r"Put your final answer within \boxed{}.")
    qa = validate_block_translation(block, f"请将最终答案放在 {literal} 中。")
    assert qa.passed and qa.rendered_html == f"请将最终答案放在 {rendered} 中。"


def test_raw_latex_ignores_inline_code_but_rejects_new_macros_in_prose() -> None:
    block = _block("paper", "b1", 0, r"Put your final answer within \boxed{}.")
    translation = r"请将最终答案放在 \boxed{} 中，示例为 `\textbf{重点}`。"
    assert validate_block_translation(block, translation).passed

    qa = validate_block_translation(block, translation + r"参见 \ref{eq:result}。")
    assert qa.flags == ["raw_latex"] and qa.rendered_html is None
    assert r"\ref" in qa.diagnostic and r"\boxed" not in qa.diagnostic and r"\textbf" not in qa.diagnostic
