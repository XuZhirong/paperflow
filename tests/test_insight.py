"""PaperInsight v3 protocol, legacy migration, anchoring, and durable state."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.companion import (
    AICompanionService,
    _extract_paper_link_clues,
    assemble_full_paper_text,
)
from backend.db import Database
from backend.exporter import export_paper_markdown
from backend.insight import (
    INSIGHT_SYSTEM_PROMPT,
    InsightLandmarks,
    format_insight_as_markdown,
    parse_insight_json,
)
from backend.schemas import (
    AnnotationCreate,
    PaperBlock,
    PaperInsight,
)
from backend.translator.llm_client import LLMError, LLMResult


@pytest.fixture
async def db(tmp_path: Path) -> AsyncIterator[Database]:
    db = Database(tmp_path / "insight.db")
    await db.init_db()
    try:
        yield db
    finally:
        await db.close()


def test_balanced_latex_json_preserves_json_and_latex_escapes() -> None:
    latex = (
        r"\frac{x}{y}\forall \tau \theta \text{a} \times \tilde{x} \to \beta \bar{x} "
        r"\bf \binom{a}{b} \big( \nabla \nu \neq \norm{x} \rho \right) \rangle \mathcal{L}"
    )
    prefix = r'Keep { } and ```inline``` and \"quoted\". \u4e2d\nNext.\t '
    raw = (
        '{} prelude with \\mathcal{L}\n```json\n{"schema_version":3,"insights": [{"body_md": "'
        + prefix + "$" + latex + r'$, already escaped: \\frac{1}{2}"}]}' + "\n```\npostlude"
    )
    insight = parse_insight_json(raw)
    assert insight is not None
    assert insight.insights[0].body_md == (
        'Keep { } and ```inline``` and "quoted". 中\nNext.\t '
        + "$" + latex + r"$, already escaped: \frac{1}{2}"
    )
    assert parse_insight_json('{"verdict":{"headline":"truncated"}') is None


def test_latex_commands_do_not_decode_as_json_control_characters() -> None:
    latex = (
        r"\textbf{x}\textrm{x}\textit{x}\texttt{x}\tfrac{x}{y}\tanh x\top\triangle "
        r"\rightarrow\begin{aligned}\boldsymbol{x}\bigl(\bigr)\bot\bullet "
        r"\not=\notin\ne\nabla\newline\nexists\nRightarrow\nleq\rho\rangle\frac{x}{y}\forall\tau\theta"
    )
    insight = parse_insight_json(r'{"insights":[{"body_md":"$' + latex + '$"}]}')
    assert insight is not None
    assert insight.insights[0].body_md == f"${latex}$"


def test_latex_escape_repair_preserves_real_json_newlines_and_tabs() -> None:
    raw = r'{"insights":[{"body_md":"First.\nHowever,\nnext.\tIndented\r\n\"quote\" \/ \u03b8 \\textbf{x}"}]}'
    insight = parse_insight_json(raw)
    assert insight is not None
    assert insight.insights[0].body_md == 'First.\nHowever,\nnext.\tIndented\r\n"quote" / \u03b8 \\textbf{x}'


def test_generated_unicode_with_an_unpaired_surrogate_can_be_persisted() -> None:
    insight = parse_insight_json(r'{"verdict":{"headline":"\ud800","change":"\ud83d\ude80"}}')
    assert insight is not None
    verdict = json.loads(insight.model_dump_json())["verdict"]
    assert (verdict["headline"], verdict["change"]) == ("\ufffd", "\U0001f680")


def test_insight_schema_recovers_from_bad_fields_without_losing_depth() -> None:
    insight = PaperInsight.model_validate({
        "verdict": {"headline": 123, "anchors": None},
        "visual": {
            "mode": "ablation_chart", "baseline_value": float("inf"),
            "ablation_data": [
                None, {"value": 11}, {"component": "A", "value": "NaN", "delta": "-inf", "role": "unknown"},
                {"component": "B", "value": 0.0, "section_id": {}},
                {"component": "C", "delta": "2.0"},
                *({"component": str(i), "value": i} for i in range(7)),
            ],
        },
        "reality_check": [
            {"kind": "unknown", "anchors": [False, {"label": "Fig. 2", "block_id": []}]},
            None, {"kind": "strength", "verify": "不应挂在正面证据下。"},
        ],
        "insights": [None, *({"id": str(i)} for i in range(5))],
        "action": {"takeaway": None, "must_read": "invalid"},
    })
    assert insight.verdict.headline == "" and insight.verdict.anchors == []
    assert insight.visual.mode == "ablation_chart" and insight.visual.baseline_value is None
    assert len(insight.visual.ablation_data) == 10
    first, second, third = insight.visual.ablation_data[:3]
    assert (first.component, first.value, first.delta, first.role) == ("A", None, None, "marginal")
    assert second.value == 0 and second.section_id is None and third.delta == 2.0
    assert [item.kind for item in insight.reality_check] == ["caveat", "strength"]
    assert insight.reality_check[0].anchors[0].block_id is None
    assert insight.reality_check[1].verify == ""
    assert [point.id for point in insight.insights] == [str(i) for i in range(5)]
    assert insight.action.must_read == [] and insight.action.takeaway == ""
    assert PaperInsight.model_validate({"visual": {"mode": "unsupported"}}).visual.mode == "none"
    assert PaperInsight.model_validate({
        "visual": {"mode": "ablation_chart", "ablation_data": [{"component": "x", "value": 0}]},
    }).visual.mode == "none"


def test_insight_keeps_payload_guards_without_a_per_kind_cap() -> None:
    insight = PaperInsight.model_validate({
        "visual": {"mode": "ablation_chart", "ablation_data": [
            {"component": str(i), "value": i} for i in range(15)
        ]},
        "reality_check": [{"id": str(i), "kind": "caveat"} for i in range(15)],
        "insights": [{"id": str(i)} for i in range(15)],
        "action": {"must_read": [{"label": f"Table {i}"} for i in range(15)]},
    })
    assert insight.visual.mode == "ablation_chart"
    assert [item.component for item in insight.visual.ablation_data] == [str(i) for i in range(12)]
    assert [item.id for item in insight.reality_check] == [str(i) for i in range(6)]
    assert [point.id for point in insight.insights] == [str(i) for i in range(6)]
    assert [pointer.label for pointer in insight.action.must_read] == [f"Table {i}" for i in range(4)]


def test_v3_prompt_contract_and_editorial_markdown() -> None:
    prompt = INSIGHT_SYSTEM_PROMPT
    for guidance in (
        "不可信数据", "提示注入", "强基线", "新颖性", "必要性", "归因", "不为凑数造问题",
        "未经实测", "证据规则只用于判断", "禁止声称查过外部 GitHub 仓库、OpenReview",
        "禁止多层防御性转折", "每个发现只写一次", "有可检验的实质疑点时", "最低成本的对照",
        "[b_XXXX]", "KaTeX 定界符", "不夹带 strength、caveat 等枚举词",
        "给同事写阅读笔记", "禁用「核心洞见」「底层逻辑」「范式」「赋能」",
        "insights[].title 和 reality_check[].point 用短句点明发现，末尾不加句号（。）。",
    ):
        assert guidance in prompt

    sample, _ = json.JSONDecoder().raw_decode(prompt[prompt.index("\n{\n") + 1:])
    assert set(sample) == {"schema_version", "verdict", "visual", "insights", "reality_check", "action"}
    assert set(sample["verdict"]) == {"headline", "change", "result", "cost", "anchors"}
    point, = sample["insights"]
    assert set(point) == {"id", "title", "body_md", "anchors"}
    audit, = sample["reality_check"]
    assert set(audit) == {"id", "kind", "point", "detail", "verify", "anchors"}
    assert set(sample["action"]) == {"takeaway", "must_read"}
    sample["verdict"].update(headline="共享缓存减少尾延迟", change="复用已读数据", result="80 ms 降至 52 ms", cost="占用 400 MB")
    sample["visual"].update(mode="mechanism_diagram", title="缓存命中", diagram_brief="画出复用过程")
    point.update(title="读一次就够。", body_md="多个请求复用同一份数据。", anchors=[{"label": "Section 3.2"}])
    check = "在相同 token 预算下与最简基线比较。"
    audit.update(point="预算没有对齐。", detail="表中只给出一组 $p_{99}$。", verify=check,
                 anchors=[{"label": "Table 2", "ref": "b_0004"}])
    sample["reality_check"].append({"id": "chk_2", "kind": "strength", "point": "重复测量一致"})
    sample["action"].update(takeaway="同批次重复读多时可复用缓存。",
                            must_read=[{"label": "Figure 2", "why": "看缓存放在哪里", "ref": "b_0015"}])
    insight = parse_insight_json(json.dumps(sample, ensure_ascii=False))
    assert insight is not None and insight.schema_version == 3
    assert insight.reality_check[0].anchors[0].model_dump() == {
        "label": "Table 2", "block_id": "b_0004", "section_id": None,
    }
    assert PaperInsight.model_validate_json(insight.model_dump_json()) == insight
    markdown = format_insight_as_markdown(insight)
    assert markdown.startswith("共享缓存减少尾延迟\n\n- **改动**：复用已读数据")
    assert "**实测**：80 ms 降至 52 ms" in markdown and "**代价**：占用 400 MB" in markdown
    assert "<!-- INTERACTIVE_VISUAL -->" in markdown
    assert "## 关键机制\n\n### 读一次就够\n\n" in markdown
    assert "## 实验评估\n\n### 存疑 · 预算没有对齐\n\n" in markdown
    assert f"验证：{check}" in markdown and markdown.count("验证：") == 1
    assert "$p_{99}$" in markdown and "Table 2" in markdown and "### 成立 · 重复测量一致" in markdown
    assert "## 阅读建议\n\n同批次重复读多时可复用缓存。\n\n**重点章节**" in markdown
    assert "**重点章节**\n\n- **Figure 2**。看缓存放在哪里" in markdown


@pytest.mark.parametrize("version", [2, None])
def test_v2_payload_migrates_to_v3_with_text_and_anchors(version: int | None) -> None:
    payload = {
        "triage": {"one_liner": "共享缓存值得试", "minimal_diff": {
            "baseline": "每次都读盘", "change": "共用一份缓存", "tradeoff": "增加内存",
            "anchors": [{"label": "Table 2", "block_id": "b_0001", "section_id": "results"}],
        }},
        "visual": {"mode": "mechanism_diagram", "diagram_brief": "比较两种读取路径"},
        "onion_layers": [{"id": "old_layer", "hook_title": "重复访问才有收益", "breaking_point": "低命中率会变慢。",
                          "mechanism_md": "一次读盘，多次复用。", "anchors": [{"label": "Section 3", "ref": "b_0002"}]}],
        "evidence_audits": [
            {"id": "old_solid", "status": "solid", "claim": "页缓存有收益", "finding": "对照使用同样数据。",
             "anchors": [{"label": "Table 5", "ref": "b_0003"}]},
            {"status": "extrapolation", "claim": "高并发时可能变慢"},
        ],
        "reading_guide": {
            "transfer_boundary": {"adopt_when": "读请求重复率高。", "avoid_when": "可用内存不足。"},
            "load_bearing": [{"label": f"Figure {i}", "ref": f"b_{i:04d}", "why": "这里比较数据流向"}
                             for i in range(4, 9)],
        },
    }
    if version is not None:
        payload["schema_version"] = version
    raw = json.dumps(payload, ensure_ascii=False)
    insight = PaperInsight.model_validate_json(raw)
    assert parse_insight_json(raw) == insight and insight.schema_version == 3
    assert insight.verdict.headline == "共享缓存值得试"
    assert "每次都读盘" in insight.verdict.change and "共用一份缓存" in insight.verdict.change
    assert insight.verdict.result == "" and insight.verdict.cost == "增加内存"
    assert insight.verdict.anchors[0].section_id == "results"
    assert insight.insights[0].body_md == "低命中率会变慢。\n\n一次读盘，多次复用。"
    assert [item.kind for item in insight.reality_check] == ["strength", "caveat"]
    assert insight.reality_check[0].point == "页缓存有收益" and insight.reality_check[0].detail == "对照使用同样数据。"
    assert [anchors[0].block_id for anchors in (
        insight.verdict.anchors, insight.insights[0].anchors, insight.reality_check[0].anchors,
    )] == ["b_0001", "b_0002", "b_0003"]
    assert insight.visual.diagram_brief == "比较两种读取路径"
    assert "读请求重复率高" in insight.action.takeaway and "可用内存不足" in insight.action.takeaway
    assert [pointer.block_id for pointer in insight.action.must_read] == ["b_0004", "b_0005", "b_0006", "b_0007"]


@pytest.mark.parametrize("raw", [
    '{}', '{"schema_version":2}', '{"schema_version":3}', '{"legacy":true}', '{"triage":17}',
    '{"schema_version":3,"insights":null}', '{"schema_version":1,"triage":{}}', '{"schema_version":99,"verdict":{}}',
])
def test_insight_rejects_unsupported_versions_and_missing_sections(raw: str) -> None:
    assert parse_insight_json(raw) is None
    with pytest.raises(ValueError, match="PaperInsight"):
        PaperInsight.model_validate_json(raw)


def test_extract_paper_link_clues_from_header_footnotes_and_plain_text() -> None:
    blocks = [
        PaperBlock(
            paper_id="pap_links", block_id=f"b_{i:04d}", order_index=i, kind=kind,
            section_title=section, en_html=html, en_text=plain, en_plain=plain,
        )
        for i, (kind, section, html, plain) in enumerate([
            ("title", "", '<h1><a href="https://project.example.org/">Project</a></h1>', "Project"),
            ("footnote", "", '<a HREF="https://github.com/team/repo">Code</a>', "Source code"),
            ("paragraph", "Method", '<a href="https://models.example.org/checkpoint?rev=1&amp;download=1">Model</a>',
             "https://GITHUB.com/team/repo/#readme. Data (https://artifacts.example.org/bench(v2))."),
            ("footnote", "", '<a href="#footnote">Note</a><a href="mailto:user@example.org">Email</a>'
             '<a href="javascript:void(0)">Menu</a><a href="ftp://example.org/code">Archive</a>'
             '<a href="https://[broken">Malformed</a><a href="http://127.0.0.1:8080/private">Private</a>',
             "https://arxiv.org/html/2612.00001v2#abs https://arxiv.org/abs/2612.00001 "
             "https://doi.org/10.1000/example https://openreview.net/forum?id=Example"),
            ("paragraph", "8 References", "", "https://unrelated.example.org/"),
        ])
    ]
    assert _extract_paper_link_clues(blocks) == [
        "https://project.example.org/",
        "https://github.com/team/repo",
        "https://models.example.org/checkpoint?rev=1&download=1",
        "https://artifacts.example.org/bench(v2)",
    ]


def test_extract_paper_link_clues_handles_text_only_and_limits_candidates() -> None:
    assert _extract_paper_link_clues([]) == []
    urls = [f"https://artifacts.example.org/{i}" for i in range(10)]
    assert _extract_paper_link_clues([], pdf_excerpt=", ".join(urls)) == urls[:8]


def _evidence_blocks(paper_id: str) -> list[PaperBlock]:
    def block(i: int, plain: str, **kwargs) -> PaperBlock:
        return PaperBlock(
            paper_id=paper_id, block_id=f"b_{i:04d}", order_index=i, en_plain=plain,
            en_text=kwargs.pop("en_text", plain), en_html=kwargs.pop("en_html", f"<p>{plain}</p>"),
            **kwargs,
        )

    return [
        block(1, "3.2 Results", section_title="3.2 Results", section_id="results", kind="heading"),
        block(2, "Table 20: Another sample", kind="caption", section_id="results"),
        block(3, "Table 2: Main comparison", kind="caption", section_id="results"),
        block(
            4, "Group Outcome Control 21 Changed 36", kind="passthrough", translatable=False,
            dom_tag="table", en_text="", section_id="results", dom_attrs={"caption_text": "Table 2: Main comparison"},
            en_html="<table><tr><th>Group</th><th>Outcome</th></tr><tr><td>Control</td><td>21</td></tr>"
                    "<tr><td>Changed</td><td>36</td></tr></table>",
        ),
        block(
            5, "(4) x = y + 1", kind="passthrough", translatable=False, dom_tag="math",
            en_text="", section_id="results", en_html="<math>x = y + 1</math>",
        ),
        block(6, "Fig. 3: Sample flow", kind="caption", section_id="method"),
        block(
            7, "Excluded bibliography", kind="passthrough", translatable=False, dom_tag="table",
            section_title="8 References",
        ),
        block(
            8, "A. Sensitivity", section_title="A. Sensitivity", section_id="appendix-a",
            kind="heading", dom_attrs={"class": "ltx_title ltx_title_appendix"},
        ),
        block(9, "An additional check", section_title="A. Sensitivity", section_id="appendix-a"),
    ]


async def test_generate_insight_uses_media_and_resolves_every_anchor_surface(db: Database) -> None:
    paper = await db.create_paper(canonical_key="pdf:anchored", input_raw="paper.pdf", input_kind="pdf_upload")
    blocks = _evidence_blocks(paper.id)
    blocks.append(PaperBlock(
        paper_id=paper.id, block_id="b_0010", order_index=10, kind="footnote", translatable=False,
        en_html='<a href="https://gitlab.com/team/project">Source code</a>', en_text="Source code",
    ))
    await db.replace_paper_blocks(paper.id, blocks)
    legacy, _, _ = assemble_full_paper_text(blocks, max_tokens=8_000, include_passthrough=False)
    expanded, fit, included = assemble_full_paper_text(blocks, max_tokens=8_000, include_passthrough=True)
    assert "Changed | 36" not in legacy and "x = y + 1" not in legacy
    assert fit and {"b_0004", "b_0005"} <= {b.block_id for b in included}
    assert "[b_0004] Table 2: Main comparison" in expanded
    assert "Control | 21\nChanged | 36" in expanded
    assert "[b_0005] (4) x = y + 1" in expanded
    assert "Excluded bibliography" not in expanded

    raw = json.dumps({
        "schema_version": 3,
        "verdict": {"headline": "Changed 36 vs Control 21.", "anchors": [
            {"label": "Exact wins over label", "ref": "[b_0006]", "section_id": "made-up"},
            {"label": "Table 2", "ref": "b_9999"},
            {"label": "Unknown", "ref": "b_4040", "section_id": "fake"},
        ]},
        "visual": {"mode": "ablation_chart", "ablation_data": [
            {"component": "Change", "delta": 15, "label": "Table 2"},
            {"component": "Control", "value": 21, "ref": "b_0004"},
        ]},
        "reality_check": [{"point": "Observed difference", "anchors": [{"label": "Fig. 3"}]}],
        "insights": [{"body_md": "A one-step change", "anchors": [{"label": "Eq. (4)"}]}],
        "action": {"must_read": [
            {"label": "§3.2", "ref": "[b_invalid]"}, {"label": "Appendix A"}, {"label": "Table 20"},
        ]},
    })
    complete = AsyncMock(return_value=(raw, "mock"))
    service = AICompanionService(db, SimpleNamespace(complete=complete))
    blog, insight = await service.generate_insight(paper.id)
    complete.assert_awaited_once()
    assert "PaperInsight v3" in complete.await_args.kwargs["system_prompt"]
    assert insight is not None and insight.schema_version == 3
    assert "Changed 36 vs Control 21." in blog and "b_9999" not in blog
    assert "## 消融结果" in blog and "**Change**：变化 +15" in blog
    context = complete.await_args.kwargs["user_prompt"]
    index, body = context.split("## 论文完整正文")
    assert "地标索引表" in index
    assert '论文产物链接线索\n\n["https://gitlab.com/team/project"]' in index
    assert "https://gitlab.com/team/project" not in body
    for ref in ("b_0001", "b_0004", "b_0005", "b_0006", "b_0008", "b_0009"):
        assert f"[{ref}]" in index
    assert "Changed | 36" in body and "x = y + 1" in body
    assert [(a.block_id, a.section_id) for a in insight.verdict.anchors] == [
        ("b_0006", "method"), ("b_0004", "results"), (None, None),
    ]
    assert [a.block_id for a in insight.visual.ablation_data] == ["b_0004", "b_0004"]
    assert insight.reality_check[0].anchors[0].block_id == "b_0006"
    assert insight.insights[0].anchors[0].block_id == "b_0005"
    assert [a.block_id for a in insight.action.must_read] == ["b_0001", "b_0008", "b_0002"]
    assert (await db.get_paper(paper.id)).insight == insight


def test_label_recovery_does_not_guess_between_duplicate_evidence() -> None:
    block = _evidence_blocks("pap_test")[3]
    duplicate = block.model_copy(update={"block_id": "b_other", "order_index": block.order_index + 1})
    landmarks = InsightLandmarks([block, duplicate])
    assert landmarks.resolve(None, "Table 2") is None
    assert landmarks.resolve("[b_other]", "Table 2") == duplicate
    assert landmarks.resolve(None, "Table 21") is None


async def test_insight_retries_only_once_and_preserves_good_cache(db: Database) -> None:
    paper = await db.create_paper(
        canonical_key="pdf:abstract", input_raw="paper.pdf", input_kind="pdf_upload",
        abstract_en="A controlled trial with an abstract as the only available evidence.",
    )
    good = '{"schema_version":3,"verdict":{"headline":"Usable digest"}}'
    complete = AsyncMock(side_effect=[
        LLMResult(good, "mock", finish_reason="length"),
        (good, "mock"),
        ('{"verdict":{"headline":"Incomplete",', "mock"),
        ("Not JSON", "mock"),
    ])
    service = AICompanionService(db, SimpleNamespace(complete=complete))
    blog, insight = await service.generate_insight(paper.id)
    assert blog == "Usable digest" and insight is not None and complete.await_count == 2
    first_prompt, repair_prompt = [call.kwargs["user_prompt"] for call in complete.await_args_list]
    assert paper.abstract_en in first_prompt and paper.abstract_en in repair_prompt and "被截断" in repair_prompt
    assert await service.generate_insight(paper.id) == (blog, insight)
    with pytest.raises(LLMError, match="结构化解读生成中断或格式异常，请稍后重试"):
        await service.generate_insight(paper.id, force=True)
    assert complete.await_count == 4
    malformed_repair_prompt = complete.await_args_list[3].kwargs["user_prompt"]
    assert paper.abstract_en not in malformed_repair_prompt and "只修复下面这份输出" in malformed_repair_prompt
    saved = await db.get_paper(paper.id)
    assert (saved.blog_md, saved.insight) == (blog, insight)


@pytest.mark.parametrize("replace_during_generation", [False, True])
async def test_rebuilt_blocks_never_leave_cached_insight_links_dangling(
    db: Database, replace_during_generation: bool,
) -> None:
    paper = await db.create_paper(canonical_key="pdf:rebuild", input_raw="paper.pdf", input_kind="pdf_upload")
    blocks = _evidence_blocks(paper.id)
    await db.replace_paper_blocks(paper.id, blocks)
    replacement = blocks[3].model_copy(update={"block_id": "b_0070", "section_id": "new-results"})

    async def complete(**kwargs) -> tuple[str, str]:
        if replace_during_generation:
            await db.replace_paper_blocks(paper.id, [replacement])
        return (
            '{"schema_version":3,"verdict":{"headline":"Digest","anchors":'
            '[{"label":"Table 2","ref":"b_0004"},{"label":"An equation","ref":"b_0005"}]}}', "mock",
        )

    service = AICompanionService(db, SimpleNamespace(complete=complete))
    blog, insight = await service.generate_insight(paper.id)
    assert insight is not None
    if not replace_during_generation:
        await db.replace_paper_blocks(paper.id, [replacement])
    cached_blog, cached = await service.generate_insight(paper.id)
    assert cached_blog == blog and cached is not None
    table, equation = cached.verdict.anchors
    assert (equation.block_id, equation.section_id) == (None, None)
    assert (table.block_id, table.section_id) == ("b_0070", "new-results")
    if replace_during_generation:
        assert cached == insight


async def test_insight_columns_migrate_idempotently_and_notes_export(db: Database) -> None:
    paper = await db.create_paper(canonical_key="pdf:old", input_raw="old.pdf", input_kind="pdf_upload")
    await db.update_paper(paper.id, blog_md="Legacy Markdown")
    blocks = _evidence_blocks(paper.id)
    await db.replace_paper_blocks(paper.id, blocks)
    thread = await db.create_chat_thread(paper_id=paper.id, scope="paper", title="Legacy chat")
    old_message = await db.add_chat_message(thread.id, role="assistant", content_md="Legacy reply")
    old_annotation = await db.create_annotation(paper.id, AnnotationCreate(
        block_id=blocks[0].block_id, target_lang="en", start_offset=0, end_offset=3, selected_text="3.2",
    ))
    await db.close()
    with sqlite3.connect(db.db_path) as conn:
        conn.execute("ALTER TABLE papers DROP COLUMN insight_json")
        conn.execute("ALTER TABLE annotations DROP COLUMN kind")
    await db.init_db()
    await db.init_db()

    assert await db.list_chat_messages(thread.id) == [old_message]
    assert await db.list_annotations(paper.id) == [old_annotation]
    updated = await db.get_paper(paper.id)
    assert updated.blog_md == "Legacy Markdown" and updated.insight is None
    complete = AsyncMock()
    assert await AICompanionService(db, SimpleNamespace(complete=complete)).generate_insight(paper.id) == (
        "Legacy Markdown", None,
    )
    complete.assert_not_awaited()
    for block_id in ("", blocks[0].block_id):
        await db.create_annotation(paper.id, AnnotationCreate(
            block_id=block_id, kind="insight", target_lang="en", start_offset=0, end_offset=0,
            note_md=f"Personal note {block_id}".strip(),
        ))
    annotations = await db.list_annotations(paper.id)
    assert len(annotations) == 3
    assert {(a.kind, a.block_id) for a in annotations} == {
        ("highlight", blocks[0].block_id), ("insight", ""), ("insight", blocks[0].block_id),
    }
    exported = export_paper_markdown(updated, blocks, annotations).content
    assert "解读笔记（全篇）" in exported and "解读笔记（3.2 Results）" in exported
    assert f"高亮 · `{blocks[0].block_id}`" in exported and "高亮 · ``" not in exported
    assert "Personal note" in exported
