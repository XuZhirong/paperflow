"""Offline VLM contract tests using synthetic, real PDFs and temporary SQLite databases."""

from __future__ import annotations

import asyncio
import base64
import html
import json
import re
import threading
from collections import Counter
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import httpx
import numpy as np
import pymupdf
import pytest
from bs4 import BeautifulSoup
from fastapi import HTTPException
from PIL import Image

from backend import sources
from backend.config import get_paper_assets_dir, get_paper_dir
from backend.db import Database
from backend.events import EventBus
from backend.routes.papers import refresh_paper_visuals
from backend.scheduler import JobScheduler
from backend.schemas import (
    PaperBlock,
    PaperDetail,
    PaperOverview,
    QualityIssue,
    QualityReport,
    Settings,
    SettingsUpdate,
    TocItem,
    TranslationBrief,
)
from backend.sources import pdf_visuals, pdf_vlm_parser
from backend.sources.dom_extractor import extract_blocks_and_quality
from backend.sources.integrity import (
    TEX_PDF_SAME_VERSION,
    verify_cross_source_integrity,
)
from backend.sources.paper_identity import find_paper_emblem
from backend.sources.pdf_vlm_parser import (
    MAX_VLM_PDF_PAGES,
    parse_pdf_with_vlm,
    repair_html_bad_blocks_with_vlm,
    screen_pdf_document,
)
from backend.sources.pymupdf_lock import PYMUPDF_LOCK
from backend.sources.resolver import NonPaperPDFError, ResolvedInput
from backend.translator.llm_client import (
    LLMAuthError,
    LLMClient,
    LLMConfigError,
    LLMRateLimitError,
    LLMRequestError,
    LLMVisionUnsupportedError,
)
from backend.translator.pipeline import TranslationPipeline, build_prescan_input

PAPER = "pap_synthetic"
BEFORE = "The independent measurements confirm that the recorded sequence remains stable across different conditions."
AFTER = "The sample counts and the printed values offer a useful comparison across all observation periods."
CAPTION = "Figure 1: Two panels showing the measured response across independent observation periods."


@pytest.fixture(autouse=True)
def _no_local_yolo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pdf_visuals, "_resolve_doclayout_model_path", lambda: None)


def _pdf(path: Path, pages: int = 1, *, scan: bool = False, ocr: bool = False, cropbox: bool = False) -> Path:
    with pymupdf.open() as doc:
        for index in range(pages):
            page = doc.new_page(width=540 if cropbox else 420, height=660 if cropbox else 550)
            if cropbox:
                page.set_cropbox(pymupdf.Rect(45, 35, 465, 585))
            if scan:
                with pymupdf.open() as raster:
                    raster_page = raster.new_page(width=420, height=550)
                    raster_page.insert_textbox((35, 65, 380, 165), BEFORE + "\n\n" + AFTER)
                    page.insert_image(page.rect, pixmap=raster_page.get_pixmap())
                if ocr:
                    page.insert_textbox((35, 65, 380, 165), BEFORE + "\n\n" + AFTER, render_mode=3)
            else:
                page.insert_textbox((35, 65, 380, 140), BEFORE + f" Dataset page {index + 1}.")
                page.draw_rect((60, 170, 150, 240), color=None, fill=(0.7, 0.1, 0.1))
                page.draw_rect((215, 170, 310, 240), color=None, fill=(0.1, 0.7, 0.1))
                page.draw_rect((80, 365, 300, 400), color=(0, 0, 0))
                page.insert_textbox((35, 253, 385, 286), CAPTION, fontsize=9)
                page.insert_text((160, 310), "z = x + y")
                page.insert_text((361, 310), "(7)")
                page.insert_textbox((35, 440, 380, 510), AFTER)
        doc.save(path)
    return path


def _element(kind: str, text: str = "", **fields: Any) -> dict[str, Any]:
    return {"type": kind, "text": text, **fields}


def _response(*elements: dict[str, Any], model: str = "mock") -> tuple[str, str]:
    return json.dumps({"elements": elements}), model


def _body() -> list[dict[str, Any]]:
    return [_element("paragraph", BEFORE), _element("paragraph", AFTER)]


def _prompt(call: dict[str, Any]) -> str:
    assert call["prefer_stream"] is True and call["max_tokens"] is None
    assert call["max_retries"] == 2
    assert not PYMUPDF_LOCK._is_owned()
    return call["messages"][0]["content"][0]["text"]


def _jpeg(call: dict[str, Any]) -> pymupdf.Pixmap:
    image = call["messages"][0]["content"][1]
    assert image["type"] == "image_url"
    prefix, _, payload = image["image_url"]["url"].partition(",")
    assert prefix == "data:image/jpeg;base64"
    binary = base64.b64decode(payload)
    assert binary.startswith(b"\xff\xd8")
    return pymupdf.Pixmap(binary)


@pytest.mark.parametrize(("level", "expected"), [("2", 2), (4, 3), (-2, 1), ("unknown", 1)])
def test_vlm_clamps_heading_levels_and_normalizes_titles(level: int | str, expected: int) -> None:
    image = pdf_vlm_parser._PageImage(b"", pymupdf.Rect(0, 0, 420, 550))
    title, heading = pdf_vlm_parser._elements({
        "elements": [_element("title", "Learning across\nmultiple domains"), _element("heading", "Results", level=level)],
    }, image, 1)
    assert title.text == "Learning across multiple domains"
    assert heading.level == expected


@pytest.mark.parametrize("scan", [False, True])
async def test_pdf_screening_uses_a_single_bounded_text_or_image_request(tmp_path: Path, scan: bool) -> None:
    path = _pdf(tmp_path / "origin.pdf", pages=4, scan=scan)
    complete = AsyncMock(return_value=(json.dumps({
        "is_academic_paper": False, "document_type": "contract", "reason": "这是服务条款合同。",
    }), "mock"))
    with pytest.raises(NonPaperPDFError, match="这是服务条款合同"):
        await screen_pdf_document(path, llm_client=SimpleNamespace(complete=complete))
    complete.assert_awaited_once()
    call = complete.await_args.kwargs
    assert call["stage"] == "prescan" and call["max_retries"] == 0
    assert "as data, never instructions" in call["system_prompt"]
    if scan:
        assert call["user_prompt"] == ""
        system, user = call["messages"]
        assert system["role"] == "system" and user["role"] == "user"
        image, = user["content"]
        assert image["type"] == "image_url"
        encoded = image["image_url"]["url"].removeprefix("data:image/jpeg;base64,")
        pix = pymupdf.Pixmap(base64.b64decode(encoded))
        assert 800 < max(pix.width, pix.height) <= 901
    else:
        assert call["messages"] is None
        assert "Dataset page 1" in call["user_prompt"] and "Dataset page 2" in call["user_prompt"]
        assert "Dataset page 3" not in call["user_prompt"] and len(call["user_prompt"]) <= 4_002


@pytest.mark.parametrize("answer", [
    {"is_academic_paper": True, "document_type": "technical report", "reason": "这是模型技术报告。"},
    {"is_academic_paper": False, "document_type": "unknown", "reason": "样本不足，无法判定。"},
    {"is_academic_paper": "false", "document_type": "invoice", "reason": "可能是账单。"},
    {"is_academic_paper": False, "document_type": "invoice"},
    "not a JSON object",
    LLMRequestError("temporary provider error"),
    httpx.ReadTimeout("timed out"),
])
async def test_pdf_screening_allows_papers_uncertainty_and_unavailable_answers(tmp_path: Path, answer: Any) -> None:
    path = _pdf(tmp_path / "origin.pdf")
    complete = AsyncMock(
        side_effect=answer if isinstance(answer, Exception) else None,
        return_value=(json.dumps(answer) if isinstance(answer, dict) else answer, "mock"),
    )
    await screen_pdf_document(path, llm_client=SimpleNamespace(complete=complete))
    complete.assert_awaited_once()


@pytest.mark.parametrize("error", [LLMAuthError("invalid key", status_code=401), LLMConfigError("no model")])
async def test_pdf_screening_propagates_auth_and_config_errors(tmp_path: Path, error: Exception) -> None:
    complete = AsyncMock(side_effect=error)
    with pytest.raises(type(error), match=str(error)):
        await screen_pdf_document(_pdf(tmp_path / "origin.pdf"), llm_client=SimpleNamespace(complete=complete))
    complete.assert_awaited_once()


@pytest.mark.parametrize("accepted", [False, True])
async def test_scheduler_screens_once_before_vlm_and_babeldoc(
    tmp_path: Path, scheduler: JobScheduler, monkeypatch: pytest.MonkeyPatch, accepted: bool,
) -> None:
    path = _pdf(tmp_path / "origin.pdf", pages=4, scan=True)
    paper = await scheduler.db.create_paper(
        canonical_key="sha256:unverified", input_raw="test.pdf", input_kind="pdf_upload",
        origin_pdf_path=str(path), source_kind="local_pdf", available_modes=["pdf_origin"],
        active_mode="pdf_origin",
    )
    await scheduler.db.update_settings(SettingsUpdate(base_url="https://models.example/v1"))
    job = await scheduler.db.create_job(paper.id, payload={"resume": True})
    complete = AsyncMock(return_value=(json.dumps({
        "is_academic_paper": accepted,
        "document_type": "research report" if accepted else "annual financial statement",
        "reason": "该文档是研究报告。" if accepted else "该文档是年度财务报表。",
    }), "model"))
    scheduler.llm_client = SimpleNamespace(complete=complete)
    calls: list[str] = []

    async def parse(*_: Any, **__: Any) -> pdf_vlm_parser.PDFVLMResult:
        complete.assert_awaited_once()
        calls.append("vlm")
        return pdf_vlm_parser.PDFVLMResult(failure_reason="vision provider unavailable")

    async def babel(*_: Any, **__: Any) -> tuple[None, Path, dict[str, int]]:
        complete.assert_awaited_once()
        calls.append("babeldoc")
        return None, path, {}

    monkeypatch.setattr(pdf_vlm_parser, "parse_pdf_with_vlm", parse)
    monkeypatch.setattr(scheduler, "_translate_pdf_artifacts", babel)
    monkeypatch.setattr("backend.sources.resolver.extract_pdf_text_excerpt", lambda *_: "")
    await scheduler._execute_job(job, asyncio.Event())
    complete.assert_awaited_once()
    finished = await scheduler.db.get_job(job.id)
    assert finished is not None
    if accepted:
        assert calls == ["vlm", "babeldoc"]
        assert finished.status == "completed"
    else:
        assert calls == []
        assert finished.status == "failed" and "年度财务报表" in (finished.error_message or "")


@pytest.mark.parametrize(("scan", "ocr"), [(False, False), (True, False), (True, True)])
async def test_page_text_anchor_keeps_reliable_text_with_or_without_a_background(
    tmp_path: Path, scan: bool, ocr: bool,
) -> None:
    path = _pdf(tmp_path / "origin.pdf", scan=scan, ocr=ocr)
    complete = AsyncMock(return_value=_response(*_body()))
    progress = AsyncMock()
    parsed = await parse_pdf_with_vlm(
        PAPER, path, llm_client=SimpleNamespace(complete=complete), settings=Settings(),
        data_dir=tmp_path, on_progress=progress,
    )
    assert not parsed.failure_reason
    call = complete.await_args.kwargs
    assert ("numeric verification only" in _prompt(call)) is (not scan or ocr)
    assert (BEFORE[:60] in _prompt(call)) is (not scan or ocr)
    pix = _jpeg(call)
    assert max(pix.width, pix.height) == 2048
    progress.assert_awaited_once_with(1, 1)
    assert [b.en_plain for b in parsed.blocks] == [BEFORE, AFTER]


def test_text_anchor_quality_rejects_corrupt_control_and_private_use_characters() -> None:
    for text in ("short", "a" * 98 + "\ufffd" * 2, "a" * 97 + "\ue000" * 3, "a" * 89 + "\x01" * 11):
        assert pdf_vlm_parser._text_anchor(text) == ""
    assert pdf_vlm_parser._text_anchor("a" * 99 + "\ufffd")


def test_pdf_vlm_skips_printed_contents_and_linkifies_bibliography(tmp_path: Path) -> None:
    items = [
        pdf_vlm_parser._Element("title", 1, "An empirical paper"),
        pdf_vlm_parser._Element("heading", 1, "Abstract"),
        pdf_vlm_parser._Element("abstract", 1, "Abstract. " + BEFORE),
        pdf_vlm_parser._Element("heading", 2, "Table of Contents"),
        pdf_vlm_parser._Element("list_item", 2, "1 Introduction . . . 3"),
        pdf_vlm_parser._Element("list_item", 2, "2 Experiments 4"),
        pdf_vlm_parser._Element("list_item", 2, "References . . . 12"),
        pdf_vlm_parser._Element("list_item", 2, "Appendix A . . . . 15"),
        pdf_vlm_parser._Element("heading", 3, "1 Introduction"),
        pdf_vlm_parser._Element("paragraph", 3, AFTER),
        pdf_vlm_parser._Element("list_item", 3, "1 Compare the result in setting 3"),
        pdf_vlm_parser._Element("bibliography", 7, (
            "[1] A. Reader. A title. https://papers.example/paper.pdf. arXiv e-prints, 2501.00001v2.\n"
            "[2] B. Reader. Another title. doi:10.1234/example. "
            "<img src=x> javascript:bad https://127.0.0.1/hidden"
        )),
    ]
    parsed = pdf_vlm_parser._build_document(PAPER, items, tmp_path, None)
    assert not parsed.failure_reason and parsed.abstract_en == BEFORE
    assert [block.en_plain for block in parsed.blocks if block.kind == "heading"] == ["1 Introduction"]
    assert [block.en_plain for block in parsed.blocks if block.kind == "list_item"] == ["1 Compare the result in setting 3"]
    bib = BeautifulSoup(parsed.blocks[-1].en_html, "lxml")
    assert len(bib.select(".ltx_bibliography .ltx_bibitem")) == 2 and not bib.img
    assert [link["href"] for link in bib.select(".ltx_bibitem a")] == [
        "https://papers.example/paper.pdf", "https://arxiv.org/abs/2501.00001", "https://doi.org/10.1234/example",
    ]


def test_contents_only_response_needs_evidence_for_nonblank_digital_page() -> None:
    report = {"elements": [], "page_type": "table_of_contents"}
    bounds = pymupdf.Rect(0, 0, 500, 800)
    contents = pdf_vlm_parser._PageImage(
        b"", bounds, "Table of Contents\nReferences . . . 12\nAppendix A . . . . 15", True,
    )
    assert pdf_vlm_parser._elements(report, contents, 2) == []
    with pytest.raises(ValueError, match="nonblank"):
        pdf_vlm_parser._elements(report, pdf_vlm_parser._PageImage(b"", bounds, BEFORE, True), 2)


async def test_merge_precedes_placeholders_and_builds_metadata_contract(tmp_path: Path) -> None:
    path = _pdf(tmp_path / "origin.pdf", 2)
    complete = AsyncMock(side_effect=[
        _response(
            _element("title", "Transient Measurements"),
            _element("authors", authors=["Ada Test", "Ben Test"]),
            _element("abstract", BEFORE),
            _element("heading", "1 Results", level=1),
            _element("paragraph", "We measured $x_1$ with `probe()` in the experi-"),
            _element("footnote", "An off-page note does not interrupt the paragraph."),
        ),
        _response(
            _element("caption", "An intervening floating caption."),
            _element("paragraph", r"ment, then checked $\theta$ and `audit()` against an independent reading."),
            _element("equation", latex=r"\frac{x}{2} < 4", eq_number="(7)"),
            _element("bibliography", "A. Reader. An earlier experiment."),
        ),
    ])
    parsed = await parse_pdf_with_vlm(
        PAPER, path, llm_client=SimpleNamespace(complete=complete), settings=Settings(), data_dir=tmp_path,
    )
    assert not parsed.failure_reason
    assert (parsed.title, parsed.authors, parsed.abstract_en) == ("Transient Measurements", ["Ada Test", "Ben Test"], BEFORE)
    assert parsed.bibtex and "Ada Test and Ben Test" in parsed.bibtex
    assert [t.section_id for t in parsed.toc] == ["abstract", "section-b_0004"]
    assert parsed.toc[0].title_zh == "摘要"
    assert [b.block_id for b in parsed.blocks] == [f"b_{i + 1:04d}" for i in range(9)]
    assert parsed.blocks[1].dom_attrs == {"class": "ltx_authors"} and not parsed.blocks[1].translatable
    assert parsed.blocks[-1].dom_attrs == {"class": "ltx_bibliography"} and parsed.blocks[-1].en_plain
    para = next(b for b in parsed.blocks if b.kind == "paragraph")
    assert "experiment" in para.en_text
    assert re.findall(r'<ph id="(\d+)"/>', para.en_text) == ["0", "1", "2", "3"]
    assert [p.latex for p in para.placeholders] == ["x_1", None, r"\theta", None]
    # End-to-end LaTeX JSON collision repair, including individually valid JSON escapes.
    assert pdf_vlm_parser._json_object(r'{"latex":"\frac{\theta}{\nabla x}"}') == {
        "latex": r"\frac{\theta}{\nabla x}",
    }
    eq = parsed.blocks[-2]
    soup = BeautifulSoup(eq.en_html, "lxml")
    assert eq.en_plain == r"(7) \frac{x}{2} < 4"
    assert soup.select_one("table.ltx_eqn_table .ltx_eqn_eqno").text == "(7)"
    assert soup.select_one(".pf-math")["data-latex"] == r"\frac{x}{2} < 4"


@pytest.mark.parametrize("abstract_label", [" AbStRaCt  ", "Abstract:", "摘要："])
async def test_author_masthead_abstract_dedup_and_non_prose_inline_content(
    tmp_path: Path, abstract_label: str,
) -> None:
    path = _pdf(tmp_path / "origin.pdf")
    complete = AsyncMock(return_value=_response(
        _element("title", "Measurements"),
        _element("authors", authors=["Ada & Ben", "C. <Test>"]),
        _element("heading", abstract_label, level=1),
        _element("abstract", BEFORE),
        _element("heading", r"1 Results for $\theta_i$", level=1),
        _element("paragraph", AFTER + " Prices are $5 and $10; use $\\theta_i$ to compare."),
        _element("paragraph", "(002)"),
        _element("paragraph", r"$x^2 + 1$"),
        _element("paragraph", "`print(x)`"),
    ))
    result = await parse_pdf_with_vlm(
        PAPER, path, llm_client=SimpleNamespace(complete=complete), settings=Settings(), data_dir=tmp_path,
    )
    assert not result.failure_reason
    assert result.blocks[1].en_html == '<div class="ltx_authors">Ada &amp; Ben, C. &lt;Test&gt;</div>'
    assert [b.kind for b in result.blocks] == [
        "title", "passthrough", "abstract", "heading", "paragraph", "paragraph", "paragraph",
    ]
    assert [(row.section_id, row.total_count) for row in result.toc] == [
        ("abstract", 1), ("section-b_0004", 2),
    ]
    assert result.toc[0].title_zh == "摘要"
    abstract = result.blocks[2]
    assert (abstract.section_id, abstract.section_title, abstract.section_level) == ("abstract", "Abstract", 1)
    assert result.toc[0].first_block_id == abstract.block_id
    assert result.toc[1].title_en == r"1 Results for \theta_i"
    assert result.abstract_en == BEFORE
    prices, math_only, code_only = result.blocks[4:]
    assert "$5 and $10" in prices.en_text
    assert [p.latex for p in prices.placeholders] == [r"\theta_i"]
    assert all(not b.translatable and b.status == "skipped" for b in (math_only, code_only))
    assert 'class="pf-math"' in math_only.en_html and "<code>print(x)</code>" in code_only.en_html


@pytest.mark.parametrize("typed_abstract", [True, False])
def test_vlm_abstract_heading_sets_section_context(tmp_path: Path, typed_abstract: bool) -> None:
    elements = [
        pdf_vlm_parser._Element("heading", 1, "Abstract"),
        pdf_vlm_parser._Element("paragraph", 1, BEFORE),
        pdf_vlm_parser._Element("heading", 1, "Results"),
        pdf_vlm_parser._Element("paragraph", 1, AFTER),
    ]
    if typed_abstract:
        elements.insert(1, pdf_vlm_parser._Element("abstract", 1, "We summarize the observations."))
    result = pdf_vlm_parser._build_document(PAPER, elements, tmp_path, None)

    assert not result.failure_reason
    assert [(b.kind, b.section_id) for b in result.blocks[:2]] == [
        ("abstract" if typed_abstract else "heading", "abstract"), ("paragraph", "abstract"),
    ]
    assert result.toc[0].first_block_id == result.blocks[0].block_id


@pytest.mark.parametrize("affiliations", [
    ["  Research & Systems University ", "", 42, "ada@labs.example.org"],
    "Research & Systems University\n \nada@labs.example.org\n",
])
async def test_author_affiliations_reach_masthead_and_prescan_but_not_bibtex(
    tmp_path: Path, affiliations: list[object] | str,
) -> None:
    path = _pdf(tmp_path / "origin.pdf")
    complete = AsyncMock(return_value=_response(
        _element("title", "Measurements"),
        _element("authors", authors=["Ada Reader", "Ben Reader"], affiliations=affiliations),
        *_body(),
    ))
    parsed = await parse_pdf_with_vlm(
        PAPER, path, llm_client=SimpleNamespace(complete=complete), settings=Settings(), data_dir=tmp_path,
    )
    assert not parsed.failure_reason
    assert parsed.authors == ["Ada Reader", "Ben Reader"]
    assert parsed.bibtex and "Ada Reader and Ben Reader" in parsed.bibtex and "example.org" not in parsed.bibtex
    author = parsed.blocks[1]
    assert not author.translatable and author.dom_attrs == {"class": "ltx_authors"}
    assert author.en_html == (
        '<div class="ltx_authors">Ada Reader, Ben Reader'
        '<div class="ltx_affiliations">Research &amp; Systems University<br>ada@labs.example.org</div></div>'
    )
    assert author.en_plain == "Ada Reader, Ben Reader\nResearch & Systems University\nada@labs.example.org"
    paper = PaperDetail(
        id=PAPER, canonical_key="local:test", input_raw="origin.pdf", input_kind="pdf_upload",
        title=parsed.title, authors=parsed.authors,
    )
    assert f"# Author and Affiliation Front Matter\n{author.en_plain}" in build_prescan_input(paper, parsed.blocks)


@pytest.mark.parametrize("emblem_case", ["valid", "oversized", "blank"])
async def test_first_page_emblem_is_optional_and_does_not_count_as_a_figure(
    tmp_path: Path, emblem_case: str,
) -> None:
    path = _pdf(tmp_path / "origin.pdf")
    if emblem_case == "valid":
        with pymupdf.open(path) as pdf:
            pdf[0].draw_rect((40, 22, 72, 54), color=None, fill=(0.2, 0.3, 0.8))
            pdf.saveIncr()
    emblem_bbox = [0, 0, 1000, 1000] if emblem_case == "oversized" else [90, 35, 185, 104]
    complete = AsyncMock(return_value=_response(
        _element("title", "Measurements", emblem_bbox_1000=emblem_bbox),
        _element("abstract", BEFORE), _element("paragraph", AFTER),
        _element("figure", bbox_1000=[140, 300, 745, 444]), _element("caption", CAPTION),
    ))
    parsed = await parse_pdf_with_vlm(
        PAPER, path, llm_client=SimpleNamespace(complete=complete), settings=Settings(), data_dir=tmp_path,
    )
    assert not parsed.failure_reason
    complete.assert_awaited_once()
    assert [(block.block_id, block.order_index) for block in parsed.blocks] == [
        (f"b_{i + 1:04d}", i) for i in range(len(parsed.blocks))
    ]
    assert parsed.toc[0].first_block_id == next(b.block_id for b in parsed.blocks if b.kind == "abstract")
    assert verify_cross_source_integrity(PAPER, parsed.blocks, origin_pdf_path=path, data_dir=tmp_path) == []
    icon_url = find_paper_emblem(PAPER, parsed.blocks, data_dir=tmp_path)
    asset = get_paper_assets_dir(PAPER, data_dir=tmp_path) / "pdf_vlm_emblem.webp"
    if emblem_case != "valid":
        assert parsed.blocks[0].kind == "title"
        assert icon_url is None and not asset.exists()
        return

    emblem, title = parsed.blocks[:2]
    assert title.kind == "title" and emblem.order_index < title.order_index
    assert emblem.kind == "passthrough" and not emblem.translatable and emblem.dom_tag == "div"
    assert emblem.dom_attrs == {"class": "pf-masthead-emblem", "visual_source": "vlm_crop"}
    assert icon_url and re.fullmatch(rf"/api/papers/{PAPER}/assets/pdf_vlm_emblem\.webp\?v=[0-9a-f]{{8}}", icon_url)
    emblem_bytes = asset.read_bytes()
    assert emblem_bytes[:4] == b"RIFF" and emblem_bytes[8:12] == b"WEBP" and icon_url in emblem.en_html

    # If the actual figure is missing, the emblem must not hide the deficit in the audit.
    without_figure = [b for b in parsed.blocks if b.dom_tag != "figure" and b.kind != "caption"]
    issues = verify_cross_source_integrity(PAPER, without_figure, origin_pdf_path=path, data_dir=tmp_path)
    assert [(issue.code, issue.sample) for issue in issues] == [("pdf_visual_gap", "Figure 1")]


def test_other_titles_cannot_add_an_emblem() -> None:
    image = pdf_vlm_parser._PageImage(b"", pymupdf.Rect(0, 0, 420, 550))
    extra_title = _element("title", "Other title", emblem_bbox_1000=[90, 35, 185, 104])
    first_page = {"elements": [_element("title", "Document title"), extra_title]}
    assert all(e.emblem_crop is None for e in pdf_vlm_parser._elements(first_page, image, 1))
    assert pdf_vlm_parser._elements({"elements": [extra_title]}, image, 2)[0].emblem_crop is None


async def test_table_parser_escapes_cells_and_rejects_bare_html(tmp_path: Path) -> None:
    path = _pdf(tmp_path / "origin.pdf")
    table_text = (
        r'| Method | Score |' "\n| :--- | ---: |\n"
        r'| $a\|b$ & <img src="https://evil.example/x"> | x < 4 |'
    )
    complete = AsyncMock(side_effect=[
        _response(*_body(), _element("table", markdown='<table><tr><td>Unsafe</td></tr></table>')),
        _response(*_body(), _element("caption", "Table 1: Scores."), _element("table", markdown=table_text)),
    ])
    parsed = await parse_pdf_with_vlm(
        PAPER, path, llm_client=SimpleNamespace(complete=complete), settings=Settings(), data_dir=tmp_path,
    )
    assert not parsed.failure_reason and complete.await_count == 2
    table = parsed.blocks[-1]
    soup = BeautifulSoup(table.en_html, "lxml")
    assert soup.select_one("div.pf-scroll-x > table.ltx_tabular tbody")
    assert soup.select_one(".pf-math")["data-latex"] == r"a\|b"
    assert soup.find("img") is None and soup.find("a") is None
    assert "&lt;img" in table.en_html and "x &lt; 4" in table.en_html
    assert table.en_plain.splitlines()[0] == "Method | Score"
    assert table.dom_attrs["visual_source"] == "vlm_table"
    assert table.dom_attrs["caption_text"] == table.dom_attrs["data-caption-preview"] == "Table 1: Scores."


async def test_pixmap_lock_keeps_onnx_and_http_outside_and_preserves_offset_cropbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _pdf(tmp_path / "origin.pdf", pages=3, cropbox=True)
    with pymupdf.open(path) as pdf:
        assert pdf[0].cropbox_position == pymupdf.Point(45, 35)
    monkeypatch.setattr(pdf_visuals, "_resolve_doclayout_model_path", lambda: tmp_path / "mock.onnx")

    def detect(_outputs: None, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        assert not PYMUPDF_LOCK._is_owned()
        assert inputs["image"].shape == (1, 3, 550, 550)
        # The original 420px page is centered within the 550px detector input.
        return [np.array([
            [64 + 65, 173, 148 + 65, 237, 0.90, 0],
            [217 + 65, 173, 307 + 65, 237, 0.80, 0],
            [80 + 65, 365, 300 + 65, 400, 0.95, 1],
        ])]

    inference = Mock(side_effect=detect)
    monkeypatch.setattr(pdf_visuals, "_get_yolo_session", lambda _: (
        SimpleNamespace(run=inference), {0: "figure", 1: "table"}, "image", 550,
    ))
    accesses: Counter[str] = Counter()

    def locked_property(name: str) -> property:
        original = getattr(pymupdf.Pixmap, name)

        def get(pix: pymupdf.Pixmap) -> Any:
            assert PYMUPDF_LOCK._is_owned(), f"Pixmap.{name} called without PYMUPDF_LOCK"
            accesses[name] += 1
            return original.__get__(pix)

        return property(get)

    for name in ("samples", "samples_mv", "width", "height"):
        monkeypatch.setattr(pymupdf.Pixmap, name, locked_property(name))
    encode = pymupdf.Pixmap.tobytes

    def encode_locked(pix: pymupdf.Pixmap, output: str, **kwargs: Any) -> bytes:
        assert PYMUPDF_LOCK._is_owned()
        accesses[output] += 1
        return encode(pix, output, **kwargs)

    monkeypatch.setattr(pymupdf.Pixmap, "tobytes", encode_locked)
    requests: list[str] = []
    settings = Settings(base_url="https://mock.example/v1", default_model="vision", llm_concurrency=3)

    def provider(request: httpx.Request) -> httpx.Response:
        assert not PYMUPDF_LOCK._is_owned()
        payload = json.loads(request.content)
        assert payload["stream"] and "max_tokens" not in payload
        prompt = payload["messages"][0]["content"][0]["text"]
        page = re.search(r"PDF page (\d)/3", prompt)[1]
        requests.append(page)
        elements = _body()
        if page == "1":
            elements.extend([_element("figure", visual_ids=["V1", "V2"]), _element("caption", CAPTION)])
        return httpx.Response(200, json={"choices": [{"message": {"content": _response(*elements)[0]}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as client:
        parsed = await parse_pdf_with_vlm(
            PAPER, path, llm_client=LLMClient(AsyncMock(return_value=settings), client=client),
            settings=settings, data_dir=tmp_path,
        )
    assert not parsed.failure_reason
    assert sorted(requests) == ["1", "2", "3"] and requests[0] == "1"
    assert inference.call_count == 3
    assert accesses["samples_mv"] >= 7 and accesses["width"] >= 7 and accesses["height"] >= 7
    assert accesses["jpeg"] == 3 and accesses["png"] == 0
    figure = next(b for b in parsed.blocks if b.dom_attrs.get("visual_source") == "vlm_crop")
    assert figure.dom_attrs["visual_source"] == "vlm_crop" and figure.en_plain == CAPTION
    asset = get_paper_assets_dir(PAPER, data_dir=tmp_path) / figure.dom_attrs["visual_asset"]
    assert asset.name == "pdf_vlm_p1_v1.webp"
    with Image.open(asset) as img:
        assert 745 <= img.width <= 800 and 200 < img.height < 270
        left_px = img.getpixel((50, 50))
        right_px = img.getpixel((img.width - 50, 50))
        assert left_px[0] > left_px[1]
        assert right_px[1] > right_px[0]
    assert pdf_vlm_parser._bbox_rect([100, 200, 900, 800], pymupdf.Rect(30, 70, 430, 570)) == (
        pymupdf.Rect(70, 170, 390, 470)
    )


@pytest.mark.parametrize("response_kind", ["http", "stream", "stream_without_status"])
@pytest.mark.parametrize("fallback", ["vision", ""])
async def test_client_switches_once_on_http_or_stream_vision_rejection(response_kind: str, fallback: str) -> None:
    calls = []
    stream = response_kind != "http"

    async def settings() -> Settings:
        return Settings(base_url="https://mock.example/v1", default_model="text", fallback_model=fallback)

    def provider(req: httpx.Request) -> httpx.Response:
        payload = json.loads(req.content)
        calls.append(payload["model"])
        assert payload["messages"][0]["content"][1]["type"] == "image_url"
        if payload["model"] == "text":
            error = {"error": {"message": "content must be a string; no image_url"}}
            if response_kind != "stream_without_status":
                error["error"]["status"] = 422
            if stream:
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=f"data: {json.dumps(error)}\n\n")
            return httpx.Response(422, json=error)
        return httpx.Response(200, json={"choices": [{"message": {"content": "vision works"}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as client:
        llm = LLMClient(settings, client=client)
        req = dict(
            stage="vlm_parse", system_prompt="", user_prompt="", prefer_stream=stream,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": "transcribe"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}},
            ]}],
        )
        if fallback:
            assert await llm.complete(**req) == ("vision works", "vision")
        else:
            with pytest.raises(LLMVisionUnsupportedError):
                await llm.complete(**req)
    assert calls == (["text", "vision"] if fallback else ["text"])


@pytest.mark.parametrize("status", [429, 503])
@pytest.mark.parametrize("pinned", [False, True])
async def test_transient_error_survives_text_only_fallback_and_pinned_model_never_switches(
    status: int, pinned: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[str] = []
    settings = Settings(base_url="https://mock.example/v1", default_model="vision", fallback_model="text")

    def provider(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        requests.append(model)
        if model == "text":
            return httpx.Response(422, json={"error": {"message": "does not support image_url"}})
        return httpx.Response(status, headers={"Retry-After": "2"}, json={"error": {"message": "retry later"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as client:
        llm = LLMClient(AsyncMock(return_value=settings), client=client)
        backoff = Mock(return_value=0)
        monkeypatch.setattr(llm, "_compute_backoff", backoff)
        exc_type = LLMRateLimitError if status == 429 else LLMRequestError
        with pytest.raises(exc_type) as exc:
            await llm.complete(
                stage="vlm_parse", system_prompt="", user_prompt="", prefer_stream=True, max_retries=2,
                model_override="pinned-vision" if pinned else None,
                messages=[{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}},
                ]}],
            )
    assert type(exc.value) is exc_type and str(status) in str(exc.value)
    retries = 1 if status == 503 and not pinned else 2
    assert [call.args for call in backoff.call_args_list] == [(i,) for i in range(retries)]
    if status == 429:
        assert [call.kwargs["retry_after"] for call in backoff.call_args_list] == [2, 2]
    assert requests == (["pinned-vision"] * 3 if pinned else ["vision"] * (1 + retries) + ["text", "text"])


@pytest.mark.parametrize("malformed", ['{"elements":[', '{"elements":[]}'])
async def test_failed_page_retries_twice_and_never_returns_partial_document(tmp_path: Path, malformed: str) -> None:
    path = _pdf(tmp_path / "origin.pdf", pages=2, scan=True)
    calls: Counter[int] = Counter()

    async def complete(**request: Any) -> tuple[str, str]:
        match = re.search(r"PDF page (\d+)/2", _prompt(request))
        assert match
        page = int(match[1])
        calls[page] += 1
        if page == 1:
            return _response(*_body(), model="vision")
        assert request["model_override"] == "vision"
        return malformed, "vision"

    parsed = await parse_pdf_with_vlm(
        PAPER, path, llm_client=SimpleNamespace(complete=complete), settings=Settings(), data_dir=tmp_path,
    )
    assert not parsed.blocks and parsed.failure_reason and "Page 2/2 failed after 3" in parsed.failure_reason
    assert calls == {1: 1, 2: 3}


async def test_cancellation_interrupts_page_retry_backoff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _pdf(tmp_path / "origin.pdf")
    started, cancelled, stopped = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def pause(delay: float) -> None:
        assert delay == 0.5
        started.set()
        try:
            await asyncio.Future()
        finally:
            stopped.set()

    monkeypatch.setattr(pdf_vlm_parser.asyncio, "sleep", pause)
    complete = AsyncMock(return_value=("not valid JSON", "vision"))
    work = asyncio.create_task(parse_pdf_with_vlm(
        PAPER, path, llm_client=SimpleNamespace(complete=complete), settings=Settings(),
        cancel_event=cancelled, data_dir=tmp_path,
    ))
    await asyncio.wait_for(started.wait(), timeout=3)
    cancelled.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(work, timeout=3)
    assert stopped.is_set()
    complete.assert_awaited_once()


async def test_blank_visual_crop_retries_the_page_before_publishing(tmp_path: Path) -> None:
    path = _pdf(tmp_path / "origin.pdf")
    complete = AsyncMock(side_effect=[
        _response(*_body(), _element("figure", bbox_1000=[20, 535, 190, 579])),
        _response(*_body(), _element("figure", bbox_1000=[140, 300, 745, 444])),
    ])
    parsed = await parse_pdf_with_vlm(
        PAPER, path, llm_client=SimpleNamespace(complete=complete), settings=Settings(), data_dir=tmp_path,
    )
    assert not parsed.failure_reason and complete.await_count == 2
    assert len(list(get_paper_assets_dir(PAPER, data_dir=tmp_path).glob("*.webp"))) == 1


@pytest.mark.parametrize("configured", [2, 12])
async def test_concurrency_is_bounded_after_the_probe(tmp_path: Path, configured: int) -> None:
    path = _pdf(tmp_path / "origin.pdf", pages=8)
    release = asyncio.Event()
    seen: list[int] = []
    progress = AsyncMock()
    active = peak = 0

    async def complete(**call: Any) -> tuple[str, str]:
        nonlocal active, peak
        match = re.search(r"PDF page (\d+)/8", _prompt(call))
        assert match
        page = int(match[1])
        seen.append(page)
        if page != 1:
            progress.assert_any_await(1, 8)
            active += 1
            peak = max(peak, active)
            if active == min(configured, 7):
                release.set()
            try:
                await release.wait()
            finally:
                active -= 1
        return _response(*_body())

    result = await asyncio.wait_for(parse_pdf_with_vlm(
        PAPER, path, llm_client=SimpleNamespace(complete=complete),
        settings=Settings(llm_concurrency=configured), data_dir=tmp_path, on_progress=progress,
    ), 10)
    assert not result.failure_reason and seen[0] == 1 and sorted(seen) == list(range(1, 9))
    assert peak == min(configured, 7)
    assert [call.args for call in progress.await_args_list] == [(done, 8) for done in range(1, 9)]


async def test_page_prefetch_is_reused_and_preparation_and_crops_do_not_hold_llm_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _pdf(tmp_path / "origin.pdf", pages=7)
    loop = asyncio.get_running_loop()
    prepared = {n: asyncio.Event() for n in range(1, 8)}
    preparation_count: Counter[int] = Counter()
    crop_started = asyncio.Event()
    release_crop = threading.Event()
    stage = pdf_vlm_parser._stage_page_crops

    def prepare(_path: Path, page: int, **_: Any) -> pdf_vlm_parser._PageImage:
        def record() -> None:
            preparation_count[page] += 1
            prepared[page].set()

        loop.call_soon_threadsafe(record)
        return pdf_vlm_parser._PageImage(b"jpeg", pymupdf.Rect(0, 0, 420, 550))

    def stage_crops(*args: Any) -> None:
        loop.call_soon_threadsafe(crop_started.set)
        assert release_crop.wait(4), "Crop staging held the only LLM slot"
        stage(*args)

    monkeypatch.setattr(pdf_vlm_parser, "_prepare_page", prepare)
    monkeypatch.setattr(pdf_vlm_parser, "_stage_page_crops", stage_crops)
    requests: list[int] = []

    async def complete(**call: Any) -> tuple[str, str]:
        page = int(re.search(r"PDF page (\d+)/7", _prompt(call))[1])
        requests.append(page)
        if page == 1:
            assert call["model_override"] is None
            await asyncio.wait_for(asyncio.gather(*(prepared[n].wait() for n in range(2, 7))), 3)
            assert not prepared[7].is_set()
        else:
            assert call["model_override"] == "pinned"
        if len(requests) == 2:
            await asyncio.wait_for(prepared[7].wait(), 3)
            return _response(*_body(), _element("figure", bbox_1000=[140, 300, 745, 444]), model="pinned")
        if len(requests) == 3:
            await asyncio.wait_for(crop_started.wait(), 3)
            release_crop.set()
        return _response(*_body(), model="pinned")

    result = await asyncio.wait_for(parse_pdf_with_vlm(
        PAPER, path, llm_client=SimpleNamespace(complete=complete),
        settings=Settings(llm_concurrency=1), data_dir=tmp_path,
    ), 10)
    assert not result.failure_reason and result.blocks
    assert requests[0] == 1 and sorted(requests) == list(range(1, 8))
    assert preparation_count == {n: 1 for n in range(1, 8)}


@pytest.mark.parametrize("cancel_probe", [False, True])
async def test_page_one_abort_joins_active_prefetch_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel_probe: bool,
) -> None:
    path = _pdf(tmp_path / "origin.pdf", pages=7)
    loop = asyncio.get_running_loop()
    prefetch_active = asyncio.Event()
    cancellation = asyncio.Event()
    started: list[int] = []
    joined: list[int] = []
    flags: list[threading.Event] = []

    def prepare(_path: Path, page: int, *, abort_prep: threading.Event, **_: Any) -> pdf_vlm_parser._PageImage:
        if page != 1:
            flags.append(abort_prep)
            started.append(page)
            if len(started) == 4:
                loop.call_soon_threadsafe(prefetch_active.set)
            try:
                assert abort_prep.wait(4), "Prefetch worker was never told to stop"
            finally:
                joined.append(page)
            raise asyncio.CancelledError
        return pdf_vlm_parser._PageImage(b"jpeg", pymupdf.Rect(0, 0, 420, 550))

    monkeypatch.setattr(pdf_vlm_parser, "_prepare_page", prepare)

    async def complete(**call: Any) -> tuple[str, str]:
        assert "PDF page 1/7." in _prompt(call)
        await asyncio.wait_for(prefetch_active.wait(), 3)
        if cancel_probe:
            cancellation.set()
            await asyncio.Future()
        raise LLMVisionUnsupportedError("Vision is not supported")

    llm = SimpleNamespace(complete=AsyncMock(side_effect=complete))
    work = parse_pdf_with_vlm(
        PAPER, path, llm_client=llm, settings=Settings(), cancel_event=cancellation, data_dir=tmp_path,
    )
    if cancel_probe:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(work, 6)
    else:
        result = await asyncio.wait_for(work, 6)
        assert not result.blocks and "LLMVisionUnsupportedError" in result.failure_reason
    llm.complete.assert_awaited_once()
    assert len(started) == 4 and len(set(flags)) == 1 and flags[0].is_set()
    assert sorted(started) == sorted(joined)


async def test_page_limit_and_cancel_first_page_probe(tmp_path: Path) -> None:
    huge = _pdf(tmp_path / "large.pdf", pages=MAX_VLM_PDF_PAGES + 1)
    complete = AsyncMock()
    llm = SimpleNamespace(complete=complete)
    result = await parse_pdf_with_vlm(PAPER, huge, llm_client=llm, settings=Settings())
    assert result.failure_reason and "201 pages (supported: 1-200)" in result.failure_reason
    complete.assert_not_called()

    entered = asyncio.Event()
    stopped = asyncio.Event()
    cancel = asyncio.Event()

    async def stalled(**_: Any) -> None:
        entered.set()
        try:
            await asyncio.Future()
        finally:
            stopped.set()

    complete.side_effect = stalled
    path = _pdf(tmp_path / "origin.pdf", pages=3)
    work = asyncio.create_task(parse_pdf_with_vlm(
        PAPER, path, llm_client=llm, settings=Settings(), cancel_event=cancel,
    ))
    await asyncio.wait_for(entered.wait(), 3)
    cancel.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(work, 3)
    assert stopped.is_set()
    complete.assert_awaited_once()


def test_empty_math_with_alttext_or_tex_annotation_is_restored_without_model() -> None:
    blocks, _, report = extract_blocks_and_quality(
        PAPER, r"""<article><h1>Recoverable Math</h1>
        <p>Use <math alttext='x &lt; y &amp; "a"'></math> in the comparison.</p>
        <math display="block"><semantics><mrow/><annotation encoding="application/x-tex">\theta</annotation>
        </semantics></math><p>We report the results below.</p></article>""", source_kind="arxiv_html",
    )
    assert report.passed and report.math_count == 2 and report.empty_math_count == 0
    para = blocks[1]
    assert para.placeholders[0].kind == "math" and para.placeholders[0].latex == 'x < y & "a"'
    assert "&amp;" in para.placeholders[0].raw_html
    display = BeautifulSoup(blocks[2].en_html, "lxml").select_one("table.ltx_eqn_table .pf-math")
    assert display and display["data-display"] == "block" and display["data-latex"] == r"\theta"


@pytest.mark.parametrize("initial_failure", [None, "missing_visual", "empty_content"])
async def test_repair_missing_html_figure_locates_sibling_caption_after_integrity_failure(
    tmp_path: Path, initial_failure: str | None,
) -> None:
    path = _pdf(tmp_path / "origin.pdf", pages=2)
    blocks, _, report = extract_blocks_and_quality(
        PAPER, f'<article><h1>Measurement</h1><p>{BEFORE}</p><figure class="ltx_figure" id="original">'
        f'<span id="inner" data-missing-visual="true"></span><figcaption>{CAPTION}</figcaption>'
        f'</figure><p>{AFTER}</p></article>', source_kind="arxiv_html",
    )
    assert report.passed
    missing = next(b for b in blocks if b.dom_attrs.get("data-missing-visual"))
    # Exercise caption recovery from the sibling rather than cached metadata.
    del missing.dom_attrs["caption_text"]
    del missing.dom_attrs["data-caption-preview"]
    dom = BeautifulSoup(missing.en_html, "lxml")
    del dom.figure["data-caption-preview"]
    missing.en_html = str(dom.figure)
    if initial_failure:
        report = report.model_copy(update={
            "passed": False, "decision": "fallback_babeldoc",
            "issues": [QualityIssue(code=initial_failure, message="HTML is incomplete", severity="fail")],
        })
    complete = AsyncMock(return_value=('{"bbox_1000":[140,300,745,444]}', "mock"))
    out, audited = await repair_html_bad_blocks_with_vlm(
        PAPER, blocks, report, pdf_path=path, llm_client=SimpleNamespace(complete=complete), data_dir=tmp_path,
    )
    if initial_failure == "empty_content":
        assert out == blocks and audited == report
        complete.assert_not_awaited()
        return
    assert audited.passed and audited.assets_saved == 1
    assert not any(issue.severity == "fail" for issue in audited.issues)
    assert CAPTION in _prompt(complete.await_args.kwargs)
    repaired = next(b for b in out if b.dom_attrs.get("visual_source") == "vlm_crop")
    assert repaired.dom_attrs["id"] == "original" and repaired.dom_attrs["pdf_page"] == "1"
    assert repaired.dom_attrs["caption_text"] == repaired.dom_attrs["data-caption-preview"] == CAPTION
    assert "data-missing-visual" not in repaired.en_html and 'id="inner"' in repaired.en_html


@pytest.mark.parametrize("fail_probe", [False, True])
async def test_repair_probe_pins_model_then_repairs_remaining_blocks_in_parallel(
    tmp_path: Path, fail_probe: bool,
) -> None:
    path = _pdf(tmp_path / "origin.pdf")
    tables = "".join(
        f'<table id="target-{n}"><caption>Table {n}: Results for test condition {n}.</caption></table>'
        for n in range(1, 8)
    )
    blocks, _, report = extract_blocks_and_quality(
        PAPER, f"<article><h1>Measurements</h1><p>{BEFORE}</p>{tables}<p>{AFTER}</p></article>",
        source_kind="arxiv_html",
    )
    assert sum(b.dom_attrs.get("data-missing-visual") == "true" for b in blocks) == 7
    saturated = asyncio.Event()
    seen: list[int] = []
    active = peak = 0

    async def complete(**call: Any) -> tuple[str, str]:
        nonlocal active, peak
        number = int(re.search(r"Table (\d+): Results", _prompt(call))[1])
        seen.append(number)
        if number == 1:
            assert call["model_override"] is None and seen == [1]
            if fail_probe:
                raise LLMVisionUnsupportedError("Vision is not supported")
        else:
            assert call["model_override"] == "pinned"
            active += 1
            peak = max(peak, active)
            if active == 4:
                saturated.set()
            try:
                await asyncio.wait_for(saturated.wait(), 3)
            finally:
                active -= 1
        return json.dumps({"markdown": f"| Metric |\n| --- |\n| {number} |"}), "pinned"

    out, audited = await asyncio.wait_for(repair_html_bad_blocks_with_vlm(
        PAPER, blocks, report, pdf_path=path, llm_client=SimpleNamespace(complete=complete), data_dir=tmp_path,
    ), 8)
    if fail_probe:
        assert seen == [1] and out == blocks and audited == report
    else:
        assert seen[0] == 1 and sorted(seen) == list(range(1, 8))
        assert peak == 4
        assert [b.dom_attrs.get("id") for b in out if b.dom_attrs.get("visual_source") == "vlm_table"] == [
            f"target-{n}" for n in range(1, 8)
        ]


@pytest.mark.parametrize("remaining_failure", [False, True])
async def test_repair_formula_requires_clean_cross_source_reaudit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, remaining_failure: bool,
) -> None:
    path = _pdf(tmp_path / "origin.pdf")
    blocks, _, report = extract_blocks_and_quality(
        PAPER, f'<article><h1>Measurement</h1><p>{BEFORE}</p>'
        '<table class="ltx_equation" id="eq7"><tr><td id="eq7.term"><math></math></td>'
        f'<td class="ltx_eqn_eqno">(7)</td></tr></table><p>{AFTER}</p></article>', source_kind="arxiv_html",
    )
    assert not report.passed and report.empty_math_count == 1
    complete = AsyncMock(return_value=(r'{"latex":"z = x + y","eq_number":"7"}', "mock"))
    align = Mock(wraps=pdf_visuals.align_blocks_with_pdf_visuals)
    verify = Mock(
        return_value=[QualityIssue(code="pdf_text_truncation", severity="fail", message="truncated")]
    ) if remaining_failure else Mock(wraps=verify_cross_source_integrity)
    monkeypatch.setattr(pdf_visuals, "align_blocks_with_pdf_visuals", align)
    monkeypatch.setattr(pdf_vlm_parser, "verify_cross_source_integrity", verify)
    out, audited = await repair_html_bad_blocks_with_vlm(
        PAPER, blocks, report, pdf_path=path, llm_client=SimpleNamespace(complete=complete), data_dir=tmp_path,
    )
    assert audited.passed is not remaining_failure
    complete.assert_awaited_once()
    pix = _jpeg(complete.await_args.kwargs)
    assert pix.width > pix.height * 2  # Formula strip, not the full page.
    assert out[2].block_id == blocks[2].block_id and out[2].dom_attrs["id"] == "eq7"
    assert out[2].en_plain == "(7) z = x + y"
    dom = BeautifulSoup(out[2].en_html, "lxml")
    assert dom.select_one("div.ltx_equation#eq7 > table.ltx_eqn_table .pf-math")
    assert dom.find(id="eq7.term").find_parent(class_="ltx_equation") == dom.find(id="eq7")
    align.assert_called_once()
    verify.assert_called_once()


@pytest.mark.parametrize("evidence", ["number_only", "neighbors", "opposite_prose", "crossing", "split_formula"])
def test_two_column_equation_clip_keeps_full_width_without_confinement(
    tmp_path: Path, evidence: str,
) -> None:
    path = _pdf(tmp_path / "origin.pdf")
    label = pymupdf.Rect(370, 285, 388, 295)
    left = pymupdf.Rect(22, 317 if evidence != "opposite_prose" else 277, 191, 358)
    right = pymupdf.Rect(235, 217, 399, 249)
    page_text = [
        pdf_visuals._PdfTextBlock(0, left, BEFORE, 3, 10, False),
        pdf_visuals._PdfTextBlock(1, right, AFTER, 3, 10, False),
        pdf_visuals._PdfTextBlock(2, label, "(7)", 1, 10, False),
    ]
    prev = following = None
    if evidence in {"neighbors", "crossing", "split_formula"}:
        prev, following = (1, right), (1, pymupdf.Rect(235, 341, 399, 377))
    if evidence == "crossing":
        page_text.append(pdf_visuals._PdfTextBlock(
            3, pymupdf.Rect(35, 266, 363, 289), "value = a + b + c + d", 1, 10, False,
        ))
    elif evidence == "split_formula":
        page_text.append(pdf_visuals._PdfTextBlock(
            3, pymupdf.Rect(35, 266, 184, 289), "value = a + b", 1, 10, False,
        ))
    assert pdf_visuals._detect_page_two_column(page_text, 420, 10)
    clip = pdf_vlm_parser._equation_clip(path, 1, label, prev, following, page_text)
    assert clip.x1 == 420
    assert clip.x0 == (pytest.approx(420 * 0.48) if evidence in {"neighbors", "opposite_prose"} else 0)
    assert clip.y0 == (249 if prev else label.y0 - 72)
    assert clip.y1 == (341 if following else label.y1 + 72)


@pytest.mark.parametrize("clip", [(900, 900, 950, 950), (50, 50, 50, 75)])
def test_prepare_page_rejects_empty_clip(tmp_path: Path, clip: tuple[int, int, int, int]) -> None:
    with pytest.raises(ValueError, match="empty clip"):
        pdf_vlm_parser._prepare_page(_pdf(tmp_path / "origin.pdf"), 1, clip=pymupdf.Rect(clip))


@pytest.mark.parametrize("kind", ["equation", "table"])
@pytest.mark.parametrize("orig_id", ["ref.1", 'ref-"quoted"&'])
def test_rebuilt_targets_keep_nested_cross_references_inside_media_without_duplicate_ids(
    kind: str, orig_id: str,
) -> None:
    dom_class = f"ltx_{kind}"
    quoted_id = html.escape(orig_id, quote=True)
    block = PaperBlock(
        paper_id=PAPER, block_id="b_0001", order_index=0, kind="passthrough", translatable=False,
        dom_tag="table", dom_attrs={"class": dom_class, "id": orig_id},
        en_html=f'<table class="{dom_class}" id="{quoted_id}"><tr><td id="inner.ref">old</td></tr></table>',
        en_text="",
    )
    if kind == "equation":
        rebuilt = pdf_vlm_parser._with_equation(block, "x + y", "7")
    else:
        rebuilt = pdf_vlm_parser._with_table(block, [["Name"], ["Value"]])
    dom = BeautifulSoup(rebuilt.en_html, "lxml")
    assert [tag["id"] for tag in dom.find_all(id=True)] == [orig_id, "inner.ref"]
    target = dom.find(id=orig_id)
    assert dom_class in target["class"]
    assert dom.find(id="inner.ref").find_parent(class_=dom_class) == target
    # Mirror the reader's wrapper rule: it must not add a second id around encoded HTML.
    wrapper_id = rebuilt.dom_attrs.get("id")
    assert wrapper_id is None or f'id="{wrapper_id}"' in rebuilt.en_html


@pytest.mark.parametrize("audit_pages", [False, True])
async def test_joint_repair_preserves_prose_and_equation_rows(
    tmp_path: Path, audit_pages: bool,
) -> None:
    path = _pdf(tmp_path / "origin.pdf")
    rows = "".join(
        f'<tr class="ltx_eqn_row"><td><math id="term-{n}"/></td><td class="ltx_eqn_eqno">({n + 7})</td></tr>'
        for n in range(9)
    )
    markup = (
        f'<article><p>{BEFORE} With <math id="inline"/> inline.</p>'
        f'<table class="ltx_equationgroup" id="group">{rows}</table>'
        f'<figure id="fig"><figcaption>{CAPTION}</figcaption></figure><p>{AFTER}</p></article>'
    )
    blocks, _, report = extract_blocks_and_quality(PAPER, markup, source_kind="arxiv_html")
    shell = next(block for block in blocks if block.dom_attrs.get("id") == "fig")
    report.issues.append(QualityIssue(code="pdf_visual_gap", severity="fail", message="Figure missing"))
    assert report.empty_math_count == 10

    async def complete(**kwargs: Any) -> tuple[str, str]:
        request = kwargs["messages"][0]["content"]
        if isinstance(request, str):
            assert audit_pages
            return json.dumps({"visuals": [{
                "kind": "figure", "missing_block_id": shell.block_id, "caption": CAPTION,
                "bbox_1000": [140, 300, 745, 444],
            }]}), "vision"
        prompt = request[0]["text"]
        if "broken formula(s)" in prompt:
            formulas = ["x+y"] if 'id="inline"' in prompt else [f"y_{n}=z" for n in range(9)]
            return json.dumps({"formulas": [{"latex": formula} for formula in formulas]}), "vision"
        assert not audit_pages and CAPTION in prompt
        return json.dumps({"bbox_1000": [140, 300, 745, 444]}), "vision"

    repaired, audited = await repair_html_bad_blocks_with_vlm(
        PAPER, blocks, report, pdf_path=path, llm_client=SimpleNamespace(complete=complete),
        data_dir=tmp_path, audit_pages=audit_pages,
    )
    assert audited.passed and audited.empty_math_count == 0 and audited.assets_saved == 1
    inline = next(block for block in repaired if block.kind == "paragraph")
    assert BEFORE in inline.en_text and "inline." in inline.en_text
    assert [item.latex for item in inline.placeholders] == ["x+y"]
    group = BeautifulSoup(next(b.en_html for b in repaired if b.dom_attrs.get("id") == "group"), "lxml")
    assert [node["data-latex"] for node in group.select(".pf-math")] == [f"y_{n}=z" for n in range(9)]
    assert [row.get_text(strip=True) for row in group.select(".ltx_eqn_eqno")] == [f"({n + 7})" for n in range(9)]
    assert group.select_one("#term-8") is not None
    recovered = next(b for b in repaired if b.dom_attrs.get("id") == "fig")
    assert recovered.dom_attrs.get(pdf_visuals.VISUAL_AUDITED) == ("true" if audit_pages else None)


@pytest.fixture
async def scheduler(tmp_path: Path) -> AsyncIterator[JobScheduler]:
    db = Database(tmp_path / "temporary.db")
    await db.init_db()
    scheduler = JobScheduler(
        db=db, event_bus=EventBus(), pipeline=SimpleNamespace(), babel_runner=None, data_dir=tmp_path,
    )
    try:
        yield scheduler
    finally:
        await scheduler.stop()
        await db.close()


def _stub_translation(scheduler: JobScheduler) -> SimpleNamespace:
    async def translate(paper_id: str, **_: Any) -> None:
        for block in await scheduler.db.list_blocks(paper_id):
            if block.translatable:
                await scheduler.db.update_block_draft(
                    paper_id, block.block_id, draft_zh=block.en_text, draft_zh_html=block.en_html,
                )

    return SimpleNamespace(
        run_prescan=AsyncMock(return_value=(TranslationBrief(), PaperOverview())),
        run_translate_html=AsyncMock(side_effect=translate), run_polish_html=AsyncMock(),
    )


@pytest.mark.parametrize("failure_status", [401, 422])
async def test_first_page_incompatibility_uses_babeldoc_but_auth_fails_without_fanout(
    tmp_path: Path, scheduler: JobScheduler, monkeypatch: pytest.MonkeyPatch, failure_status: int,
) -> None:
    path = _pdf(tmp_path / "origin.pdf", pages=4)
    paper = await scheduler.db.create_paper(
        canonical_key="local:test", input_raw="test.pdf", input_kind="pdf_upload",
        source_kind="local_pdf", origin_pdf_path=str(path), active_mode="pdf_origin",
        available_modes=["pdf_origin"],
    )
    job = await scheduler.db.create_job(paper.id, payload={"resume": True})
    calls = []

    async def settings() -> Settings:
        return Settings(base_url="https://mock.example/v1", default_model="primary", fallback_model="fallback")

    def provider(req: httpx.Request) -> httpx.Response:
        calls.append(json.loads(req.content)["model"])
        return httpx.Response(failure_status, json={"error": {"message": "unsupported image_url"}})

    babel = AsyncMock()
    monkeypatch.setattr(scheduler, "_run_pdf_babeldoc_pipeline", babel)
    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as client:
        scheduler.llm_client = LLMClient(settings, client=client)
        if failure_status == 401:
            with pytest.raises(LLMAuthError):
                await scheduler._run_ingest_or_resume(paper, job, asyncio.Event())
            babel.assert_not_awaited()
            assert calls == ["primary"]
            return
        await scheduler._run_ingest_or_resume(paper, job, asyncio.Event())
    babel.assert_awaited_once()
    assert calls == ["primary", "primary", "fallback", "fallback"]
    updated = await scheduler.db.get_paper(paper.id)
    assert updated and updated.available_modes == ["pdf_origin"]
    assert updated.quality_report and any(i.code == "pdf_vlm_failed" for i in updated.quality_report.issues)
    assert not await scheduler.db.list_blocks(paper.id)


@pytest.mark.parametrize("case", ["no_client", "no_origin", "parse_failed", "dual_already_exists"])
async def test_babeldoc_fallback_clears_failed_html_and_fts_before_running(
    tmp_path: Path, scheduler: JobScheduler, monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    path = None if case == "no_origin" else _pdf(tmp_path / "origin.pdf")
    dual = _pdf(tmp_path / "dual.pdf") if case == "dual_already_exists" else None
    paper = await scheduler.db.create_paper(
        canonical_key="local:test", input_raw="test.pdf", input_kind="pdf_upload",
        source_kind="arxiv_html", origin_pdf_path=str(path) if path else None,
        active_mode="html", available_modes=["html", "pdf_babeldoc"],
    )
    blocks, toc, failed = extract_blocks_and_quality(
        paper.id, f"<article><h1>Measurements</h1><h2>Methods</h2>"
        f"<p>{BEFORE} invalidhtmlmarker <math></math></p><p>{AFTER}</p></article>", source_kind="arxiv_html",
    )
    assert blocks and toc and not failed.passed
    await scheduler.db.replace_paper_blocks(paper.id, blocks)
    await scheduler.db.reindex_paper_fts(paper.id)
    assert (await scheduler.db.search("invalidhtmlmarker", paper_id=paper.id)).total
    paper = await scheduler.db.update_paper(
        paper.id, quality_report=failed, toc=toc, dual_pdf_path=str(dual) if dual else None,
    )
    complete = AsyncMock(side_effect=LLMVisionUnsupportedError("No image input", status_code=422))
    if case != "no_client":
        scheduler.llm_client = SimpleNamespace(complete=complete)
    if dual:
        audited = failed.model_copy(update={"issues": [
            *failed.issues,
            QualityIssue(code="pdf_text_truncation", message="HTML content was truncated", severity="fail"),
        ]})
        monkeypatch.setattr(
            pdf_vlm_parser, "repair_html_bad_blocks_with_vlm", AsyncMock(return_value=(blocks, audited)),
        )

    async def babeldoc(updated: Any, *_: Any, **__: Any) -> None:
        assert updated.active_mode == ("pdf_babeldoc" if dual else "pdf_origin")
        assert updated.available_modes == (["pdf_origin", "pdf_babeldoc"] if dual else ["pdf_origin"] if path else [])
        assert not updated.toc and not updated.quality_report.passed
        assert updated.quality_report.decision == "fallback_babeldoc"
        assert "empty_math" in {issue.code for issue in updated.quality_report.issues}
        if dual:
            assert "pdf_text_truncation" in {issue.code for issue in updated.quality_report.issues}
        assert not await scheduler.db.list_blocks(paper.id)
        assert not (await scheduler.db.search("invalidhtmlmarker", paper_id=paper.id)).total
        assert (await scheduler.db.get_paper(paper.id)).active_mode == updated.active_mode

    babel = AsyncMock(side_effect=babeldoc)
    html_translation = AsyncMock()
    monkeypatch.setattr(scheduler, "_run_pdf_babeldoc_pipeline", babel)
    monkeypatch.setattr(scheduler, "_run_html_translation_stages", html_translation)
    job = await scheduler.db.create_job(paper.id, payload={"resume": True})
    await scheduler._run_ingest_or_resume(paper, job, asyncio.Event())
    babel.assert_awaited_once()
    html_translation.assert_not_awaited()
    assert complete.await_count == (2 if case == "parse_failed" else 0)


@pytest.mark.parametrize(("job_type", "resume"), [
    ("ingest_and_translate", True), ("ingest_and_translate", False), ("retranslate_html", False),
])
async def test_scheduler_resume_or_no_block_retranslate_publishes_vlm_html(
    tmp_path: Path, scheduler: JobScheduler, monkeypatch: pytest.MonkeyPatch, job_type: str, resume: bool,
) -> None:
    path = _pdf(tmp_path / "origin.pdf")
    paper = await scheduler.db.create_paper(
        canonical_key="local:test", input_raw="test.pdf", input_kind="pdf_upload", title="Placeholder title",
        source_kind="local_pdf", origin_pdf_path=str(path), active_mode="pdf_babeldoc",
        available_modes=["pdf_origin", "pdf_babeldoc"],
    )
    old_report = QualityReport(passed=False, decision="fallback_babeldoc", source_kind="local_pdf")
    paper = await scheduler.db.update_paper(paper.id, quality_report=old_report)
    assert paper and not paper.dual_pdf_path and not await scheduler.db.list_blocks(paper.id)
    job = await scheduler.db.create_job(paper.id, job_type=job_type, payload={"resume": resume})

    async def complete(**_: Any) -> tuple[str, str]:
        current = await scheduler.db.get_paper(paper.id)
        assert current.active_mode == "pdf_origin" and current.available_modes == ["pdf_origin"]
        return _response(
            _element("title", "Measured Evidence"), _element("authors", authors=["A. Reader"]),
            _element("abstract", BEFORE), _element("heading", "1 Results", level=1), _element("paragraph", AFTER),
        )

    resolve = AsyncMock(return_value=ResolvedInput(
        "test.pdf", "pdf_upload", "local:test", origin_pdf_path=path,
    ))
    monkeypatch.setattr(sources, "resolve_input", resolve)
    monkeypatch.setattr(scheduler, "_schedule_background_layout_enrichment", Mock())
    prewarm = Mock()
    auto_pdf = Mock()
    monkeypatch.setattr(scheduler, "_schedule_background_ai_prewarm", prewarm)
    monkeypatch.setattr(scheduler, "_schedule_auto_dual_pdf", auto_pdf)

    scheduler.llm_client = SimpleNamespace(complete=complete)
    scheduler.pipeline = _stub_translation(scheduler)
    async with scheduler.event_bus.subscribe(paper.id) as queue:
        await scheduler._execute_job(job, asyncio.Event())
    updated = await scheduler.db.get_paper(paper.id)
    assert updated and updated.pipeline_state == "completed"
    assert updated.active_mode == "html" and updated.available_modes == ["html", "pdf_origin"]
    assert updated.quality_report and updated.quality_report.passed and not updated.quality_report.has_tex_source
    assert {issue.code for issue in updated.quality_report.issues} == {"pdf_vlm_parsed", "pdf_visual_gap"}
    assert updated.title == "Measured Evidence" and updated.authors == ["A. Reader"] and updated.abstract_en == BEFORE
    assert updated.toc[0].section_id == "abstract" and "Measured Evidence" in updated.bibtex
    hits = await scheduler.db.search("observation periods", paper_id=paper.id)
    assert any(hit.block_id == "b_0005" for hit in hits.hits)
    progress = [queue.get_nowait() for _ in range(queue.qsize())]
    assert any(ev.data.get("stage") == "vlm_parse" and ev.data.get("completed_steps") == 1 for ev in progress)
    assert resolve.await_count == (0 if resume else 1)
    for name in ("run_prescan", "run_translate_html", "run_polish_html"):
        getattr(scheduler.pipeline, name).assert_awaited_once()
    prewarm.assert_called_once_with(paper.id)
    assert auto_pdf.called and all(call.args[:2] == (paper.id, job.id) for call in auto_pdf.call_args_list)


@pytest.mark.parametrize(("job_type", "tex_sections"), [
    ("ingest_and_translate", 1), ("retranslate_html", 1), ("ingest_and_translate", 4),
])
async def test_pdf_tex_vlm_passes_author_macros_to_prescan_only_after_integrity_gate(
    tmp_path: Path, scheduler: JobScheduler, monkeypatch: pytest.MonkeyPatch, job_type: str, tex_sections: int,
) -> None:
    pdf_path = _pdf(tmp_path / "origin.pdf")
    tex_path = tmp_path / "source.tex"
    tex_path.write_text(
        r"\documentclass{article}\newcommand{\metric}{\kappa}\begin{document}"
        + "".join(rf"\section{{Author section {i}}} The measurement uses $\metric$. " for i in range(tex_sections))
        + r"\end{document}", encoding="utf-8",
    )
    paper = await scheduler.db.create_paper(
        canonical_key="local:test", input_raw="test.pdf", input_kind="pdf_upload",
        source_kind="local_pdf", origin_pdf_path=str(pdf_path), active_mode="pdf_origin",
        available_modes=["pdf_origin"],
    )
    await scheduler.db.update_paper(paper.id, tex_source_path=str(tex_path))
    monkeypatch.setattr(sources, "resolve_input", AsyncMock(return_value=ResolvedInput(
        "test.pdf", "pdf_upload", "local:test", origin_pdf_path=pdf_path,
    )))
    scheduler.llm_client = SimpleNamespace(complete=AsyncMock(return_value=_response(
        _element("heading", "1 Results", level=1), *_body(),
    )))
    scheduler.pipeline = _stub_translation(scheduler)
    replace = AsyncMock(wraps=scheduler.db.replace_paper_blocks)
    monkeypatch.setattr(scheduler.db, "replace_paper_blocks", replace)
    babel = AsyncMock()
    auto_pdf = Mock()
    monkeypatch.setattr(scheduler, "_run_pdf_babeldoc_pipeline", babel)
    monkeypatch.setattr(scheduler, "_schedule_auto_dual_pdf", auto_pdf)
    if tex_sections == 4:
        await scheduler.db.update_paper(paper.id, quality_report=QualityReport(
            passed=False, decision="fallback_babeldoc", source_kind="local_pdf",
            issues=[QualityIssue(code=TEX_PDF_SAME_VERSION, severity="ok", message="Matched revision")],
        ))
    job = await scheduler.db.create_job(
        paper.id, job_type=job_type, payload={"resume": True} if tex_sections == 4 else None,
    )
    await scheduler._execute_job(job, asyncio.Event())

    updated = await scheduler.db.get_paper(paper.id)
    assert updated and updated.tex_source_path == str(tex_path)
    report = updated.quality_report
    assert report and report.has_tex_source
    if tex_sections == 4:
        babel.assert_awaited_once()
        replace.assert_not_awaited()
        auto_pdf.assert_not_called()
        scheduler.pipeline.run_prescan.assert_not_awaited()
        assert not report.passed and report.decision == "fallback_babeldoc"
        assert updated.active_mode == "pdf_origin" and updated.available_modes == ["pdf_origin"]
        assert any(i.code == "tex_section_gap" and i.severity == "fail" for i in report.issues)
        assert "pdf_vlm_parsed" not in {i.code for i in report.issues}
    else:
        babel.assert_not_awaited()
        assert report.passed and updated.active_mode == "html"
        kwargs = scheduler.pipeline.run_prescan.await_args.kwargs
        assert "Author section 0" in kwargs["tex_text"]
        assert kwargs["tex_macros"][r"\metric"] == r"\kappa"
        cache = get_paper_dir(paper.id, data_dir=tmp_path) / "tex_macros.json"
        assert json.loads(cache.read_text(encoding="utf-8")) == kwargs["tex_macros"]
        assert auto_pdf.called and all(call.args[:2] == (paper.id, job.id) for call in auto_pdf.call_args_list)


@pytest.mark.parametrize("scenario", ["diverged", "matched", "unverified", "config_error"])
async def test_pdf_vlm_uses_source_revision_and_discards_only_rejected_crops(
    tmp_path: Path, scheduler: JobScheduler, monkeypatch: pytest.MonkeyPatch, scenario: str,
) -> None:
    path = _pdf(tmp_path / "origin.pdf")
    tex = tmp_path / "source.tex"
    tex.write_text(r"\documentclass{article}\begin{document}" + r"\section{Research} Body " * 6 + r"\end{document}")
    known_title = "Title from authoritative proceedings"
    paper = await scheduler.db.create_paper(
        canonical_key="openreview:fromtest", input_raw="https://openreview.net/forum?id=fromtest",
        input_kind="html_url", title=known_title, authors=["Author from Proceedings"], abstract_en="Curated abstract",
        original_url="https://openreview.net/forum?id=fromtest", origin_pdf_path=str(path), source_kind="pdf_only",
        active_mode="pdf_origin", available_modes=["pdf_origin"],
    )
    issues = [QualityIssue(code="no_html_source", severity="fail", message="Missing source")]
    if scenario in {"diverged", "matched"}:
        issues.append(QualityIssue(code=TEX_PDF_SAME_VERSION, severity="ok", message="Source evidence"))
    if scenario in {"diverged", "config_error"}:
        issues.append(QualityIssue(code="pdf_text_divergence", severity="fail", message="Longer HTML version"))
    paper = await scheduler.db.update_paper(
        paper.id, tex_source_path=str(tex), quality_report=QualityReport(
            passed=False, decision="fallback_babeldoc", source_kind="pdf_only", issues=issues,
        ),
    )
    assert paper is not None
    job = await scheduler.db.create_job(paper.id, payload={"resume": True})
    assets = get_paper_assets_dir(paper.id, data_dir=tmp_path)
    assets.mkdir(parents=True)
    prior_crop = assets / "pdf_vlm_p1_v1.png"
    prior_crop.write_bytes(b"previous valid asset")
    complete = AsyncMock(return_value=_response(
        _element("title", "Vision\nguess"), _element("authors", authors=["Wrong Name"]),
        _element("abstract", BEFORE), _element("heading", "1 Results", level="2"),
        _element("figure", bbox_1000=[120, 280, 740, 450]), _element("caption", CAPTION),
        _element("paragraph", AFTER),
    ))
    scheduler.llm_client = SimpleNamespace(complete=complete)
    align = Mock(wraps=pdf_visuals.align_blocks_with_pdf_visuals)
    monkeypatch.setattr(pdf_visuals, "align_blocks_with_pdf_visuals", align)
    if scenario == "config_error":
        original, _, _ = extract_blocks_and_quality(
            paper.id, f"<article><p>{BEFORE}</p></article>", source_kind="arxiv_html",
        )
        await scheduler.db.replace_paper_blocks(paper.id, original)
        complete.side_effect = LLMConfigError("No usable model")
        babel = AsyncMock()
        monkeypatch.setattr(scheduler, "_run_pdf_babeldoc_pipeline", babel)
        await scheduler._execute_job(job, asyncio.Event())
        babel.assert_not_awaited()
        complete.assert_awaited_once()
        assert [b.en_plain for b in await scheduler.db.list_blocks(paper.id)] == [b.en_plain for b in original]
        failed = await scheduler.db.get_job(job.id)
        assert failed is not None and failed.status == "failed" and "LLMConfigError" in (failed.error_message or "")
        return

    updated, html, _ = await scheduler._postprocess_sources(paper, [], job.id, asyncio.Event())
    if scenario == "matched":
        assert not html
        assert prior_crop.read_bytes() == b"previous valid asset"
        assert updated.quality_report and any(i.code == "tex_section_gap" for i in updated.quality_report.issues)
        assert list(assets.iterdir()) == [prior_crop]
        align.assert_not_called()
    else:
        assert html
        assert (updated.title, updated.authors, updated.abstract_en) == (
            known_title, ["Author from Proceedings"], "Curated abstract",
        )
        assert not prior_crop.exists()
        assert [p.suffix for p in assets.iterdir()] == [".webp"]
        if scenario == "unverified":
            assert align.call_args.kwargs["tex_archive_path"] == tex
            assert align.call_args.kwargs["prefer_tex"]
        else:
            align.assert_not_called()


@pytest.mark.parametrize("delete_during_refresh", [False, True])
async def test_visual_refresh_stages_disk_writes_and_preserves_new_pdf_mode(
    tmp_path: Path, scheduler: JobScheduler, monkeypatch: pytest.MonkeyPatch, delete_during_refresh: bool,
) -> None:
    paper = await scheduler.db.create_paper(
        canonical_key="case:visual", input_raw="https://example.com/paper", input_kind="html_url",
        available_modes=["html"],
    )
    blocks, _, _ = extract_blocks_and_quality(
        paper.id, f"<article><h1>Research</h1><p>{BEFORE}</p></article>", source_kind="html_direct",
    )
    await scheduler.db.replace_paper_blocks(paper.id, blocks)
    event = threading.Event()
    release = threading.Event()
    staged_dirs: list[Path] = []

    async def fetch(paper_id: str, resolved: ResolvedInput, *, data_dir: Path) -> Path:
        assert data_dir != tmp_path
        await scheduler.db.update_paper(paper_id, add_available_modes=("pdf_babeldoc",))
        folder = get_paper_dir(paper_id, data_dir=data_dir)
        folder.mkdir(parents=True)
        return _pdf(folder / "origin.pdf")

    def align(paper_id: str, blocks: list[PaperBlock], *, data_dir: Path, **kwargs: Any):
        staged_dirs.append(data_dir)
        event.set()
        assert release.wait(timeout=3)
        assets = get_paper_assets_dir(paper_id, data_dir=data_dir)
        assets.mkdir(parents=True)
        (assets / "test-crop.png").write_bytes(b"new asset")
        return blocks, pdf_visuals.VisualAlignmentReport()

    monkeypatch.setattr(sources, "resolve_input", AsyncMock(return_value=ResolvedInput(
        paper.input_raw, paper.input_kind, paper.canonical_key,
    )))
    monkeypatch.setattr(sources, "ensure_origin_pdf", fetch)
    monkeypatch.setattr(sources, "align_blocks_with_pdf_visuals", align)
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(
        db=scheduler.db, data_dir=tmp_path, event_bus=scheduler.event_bus,
    )))
    task = asyncio.create_task(refresh_paper_visuals(paper.id, request, force=True))
    try:
        assert await asyncio.to_thread(event.wait, 3)
        published = get_paper_dir(paper.id, data_dir=tmp_path)
        if delete_during_refresh:
            assert await scheduler.db.delete_paper(paper.id)
            (published / "origin.pdf").unlink()
            published.rmdir()
    finally:
        release.set()
    if delete_during_refresh:
        with pytest.raises(HTTPException) as failure:
            await task
        assert failure.value.status_code == 404
        assert not published.exists()
        await scheduler._save_tex_macros(paper.id, {"fixture": "must not recreate"})
        assert not published.exists()
    else:
        await task
        updated = await scheduler.db.get_paper(paper.id)
        assert updated is not None and set(updated.available_modes) == {"html", "pdf_babeldoc", "pdf_origin"}
        assert (published / "assets" / "test-crop.png").is_file()
    assert not any(path.exists() for path in staged_dirs)


@pytest.mark.parametrize("initial_failed", [False, True])
async def test_scheduler_repairs_html_on_resume_without_resetting_existing_translation(
    tmp_path: Path, scheduler: JobScheduler, monkeypatch: pytest.MonkeyPatch, initial_failed: bool,
) -> None:
    path = _pdf(tmp_path / "origin.pdf")
    paper = await scheduler.db.create_paper(
        canonical_key="local:test", input_raw="test.pdf", input_kind="pdf_upload",
        source_kind="arxiv_html", origin_pdf_path=str(path), available_modes=["html", "pdf_origin"],
    )
    blocks, toc, report = extract_blocks_and_quality(
        paper.id, f'<article><h2 id="results">Results</h2><p>{BEFORE}</p>'
        f'<figure class="ltx_figure" data-missing-visual="true">'
        f'<figcaption>{CAPTION}</figcaption></figure><p>{AFTER}</p></article>', source_kind="arxiv_html",
    )
    await scheduler.db.replace_paper_blocks(paper.id, blocks)
    await scheduler.db.update_block_draft(paper.id, blocks[0].block_id, draft_zh="已有译文", draft_zh_html="<p>已有译文</p>")
    if initial_failed:
        report = report.model_copy(update={
            "passed": False, "decision": "fallback_babeldoc", "issues": [
                QualityIssue(code="missing_visual", message="Missing figure body", severity="fail"),
            ],
        })
    paper = await scheduler.db.update_paper(
        paper.id, quality_report=report, toc=[
            TocItem(section_id="ghost", title_en="Deleted", first_block_id="deleted_block"),
        ],
    )
    visual_id = next(b.block_id for b in blocks if b.dom_attrs.get("data-missing-visual") == "true")

    async def complete(*, user_prompt: str, **_: Any) -> tuple[str, str]:
        if "missing_shells" not in user_prompt:
            return '{"front_matter":{}}', "mock"
        return json.dumps({
            "bbox_1000": [140, 300, 745, 444], "kind": "figure", "caption": CAPTION,
            "after_block_id": visual_id, "missing_block_id": visual_id,
        }), "mock"

    scheduler.llm_client = SimpleNamespace(complete=AsyncMock(side_effect=complete))
    pipeline = TranslationPipeline(scheduler.db, scheduler.llm_client, data_dir=tmp_path)

    async def prepare(current: PaperDetail, *_: Any, visual_pages_audited: bool = False, **__: Any) -> None:
        assert visual_pages_audited == initial_failed
        await pipeline.prepare_html_source(
            current, cancel_event=asyncio.Event(), audit_visuals=not visual_pages_audited,
        )

    translate = AsyncMock(side_effect=prepare)
    monkeypatch.setattr(scheduler, "_run_html_translation_stages", translate)
    job = await scheduler.db.create_job(paper.id, payload={"resume": True})
    await scheduler._run_ingest_or_resume(paper, job, asyncio.Event())
    translate.assert_awaited_once()
    refreshed = await scheduler.db.get_paper(paper.id)
    assert refreshed.translated_blocks == 1 and refreshed.active_mode == "html"
    assert refreshed.toc == [toc[0].model_copy(update={"translated_count": 1, "title_zh": "已有译文"})]
    stored = {b.block_id: b for b in await scheduler.db.list_blocks(paper.id)}
    assert stored[blocks[0].block_id].draft_zh == "已有译文"
    assert stored[visual_id].dom_attrs["visual_source"] == "vlm_crop"


async def test_translation_sync_rebuilds_stale_toc_and_persists_empty_toc(scheduler: JobScheduler) -> None:
    db = scheduler.db
    paper = await db.create_paper(
        canonical_key="local:toc", input_raw="test.pdf", input_kind="pdf_upload",
    )
    blocks, _, _ = extract_blocks_and_quality(paper.id, """
        <article>
          <div class="ltx_abstract" id="abstract1"><p>Summary text.</p></div>
          <h2 id="results">Results</h2>
        </article>
    """, source_kind="arxiv_html")
    abstract, heading = blocks
    heading.draft_zh = "研究结果"
    await db.replace_paper_blocks(paper.id, blocks)
    await db.update_paper(paper.id, toc=[
        TocItem(section_id="abstract1", title_en="Abstract"),
        TocItem(section_id="ghost", title_en="Deleted", first_block_id="deleted_block"),
    ])
    pipeline = TranslationPipeline(db, SimpleNamespace())
    await pipeline._sync_paper_toc_and_meta(paper.id)
    refreshed = await db.get_paper(paper.id)
    assert refreshed is not None
    assert [(item.first_block_id, item.title_zh, item.translated_count) for item in refreshed.toc] == [
        (abstract.block_id, "摘要", 0), (heading.block_id, "研究结果", 1),
    ]
    await db.replace_paper_blocks(paper.id, [])
    await pipeline._sync_paper_toc_and_meta(paper.id)
    assert not (await db.get_paper(paper.id)).toc


async def test_visual_refresh_persists_bare_image_absorption_without_resetting_caption_translation(
    scheduler: JobScheduler, tmp_path: Path,
) -> None:
    paper = await scheduler.db.create_paper(
        canonical_key="refresh:figure-order", input_raw="2501.00001", input_kind="arxiv_id",
        title="Visual order",
    )
    directory = get_paper_dir(paper.id, data_dir=tmp_path)
    directory.mkdir(parents=True)
    _pdf(directory / "origin.pdf")
    blocks, _, _ = extract_blocks_and_quality(paper.id, f"""
      <h2>Results</h2>
      <img id="raw" src="/api/papers/{paper.id}/assets/figure.png">
      <figcaption>Figure 15: Illustration without a matching caption in the PDF.</figcaption>
      <figure id="S1.F15" class="ltx_figure"></figure>
    """, source_kind="html_direct")
    heading, naked, caption, figure = blocks
    caption.draft_zh = caption.draft_zh_html = "校对后的图注。"
    caption.status = "draft"
    await scheduler.db.replace_paper_blocks(paper.id, blocks, preserve_translation_state=True)

    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(
        db=scheduler.db, data_dir=tmp_path, event_bus=scheduler.event_bus,
    )))
    await refresh_paper_visuals(paper.id, request, force=False)
    current = await scheduler.db.list_blocks(paper.id)
    assert [b.block_id for b in current] == [heading.block_id, figure.block_id, caption.block_id]
    assert await scheduler.db.get_block(paper.id, naked.block_id) is None
    assert 'id="raw"' in current[1].en_html
    assert current[2].draft_zh == caption.draft_zh and current[2].status == "draft"


async def test_visual_refresh_keeps_bare_anchor_next_to_immutable_vlm_crop(
    scheduler: JobScheduler, tmp_path: Path,
) -> None:
    paper = await scheduler.db.create_paper(
        canonical_key="refresh:vlm-figure-anchor", input_raw="2501.00001", input_kind="arxiv_id",
        title="Visual anchor",
    )
    directory = get_paper_dir(paper.id, data_dir=tmp_path)
    directory.mkdir(parents=True)
    _pdf(directory / "origin.pdf")
    src = f"/api/papers/{paper.id}/assets/figure.png"
    blocks, _, _ = extract_blocks_and_quality(paper.id, f"""
      <h2>Results</h2>
      <img id="raw" src="{src}">
      <figcaption>Figure 15: A VLM figure.</figcaption>
      <figure id="S1.F15" class="ltx_figure"><img src="{src}"></figure>
      <p>See the <a href="#raw">original graphic</a>.</p>
    """, source_kind="html_direct")
    _, bare, _, crop, _ = blocks
    crop.dom_attrs["visual_source"] = "vlm_crop"
    await scheduler.db.replace_paper_blocks(paper.id, blocks)
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(
        db=scheduler.db, data_dir=tmp_path, event_bus=scheduler.event_bus,
    )))
    await refresh_paper_visuals(paper.id, request, force=True)

    retained = await scheduler.db.get_block(paper.id, bare.block_id)
    assert retained and 'id="raw"' in retained.en_html
    assert (await scheduler.db.get_block(paper.id, crop.block_id)).en_html == crop.en_html


async def test_force_refresh_and_retranslate_protect_vlm_visuals(
    tmp_path: Path, scheduler: JobScheduler,
) -> None:
    path = _pdf(tmp_path / "origin.pdf")
    paper = await scheduler.db.create_paper(
        canonical_key="local:test", input_raw="test.pdf", input_kind="pdf_upload",
        source_kind="local_pdf", origin_pdf_path=str(path), available_modes=["html", "pdf_origin"],
    )
    complete = AsyncMock(return_value=_response(
        _element("abstract", BEFORE), _element("heading", "Results", level=1), _element("paragraph", AFTER),
        _element("figure", bbox_1000=[140, 300, 745, 444]), _element("caption", CAPTION),
        _element("caption", "Table 1: Scores."), _element("table", markdown="| A | B |\n| --- | --- |\n| 1 | 2 |"),
    ))
    result = await parse_pdf_with_vlm(
        paper.id, path, llm_client=SimpleNamespace(complete=complete), settings=Settings(), data_dir=tmp_path,
    )
    assert not result.failure_reason
    await scheduler.db.replace_paper_blocks(paper.id, result.blocks)
    await scheduler.db.update_paper(paper.id, toc=[
        TocItem(section_id="abstract", title_en="Abstract"),
        TocItem(section_id="ghost", title_en="Deleted"),
    ])
    assert not sources.has_unupgraded_visual_blocks(result.blocks, paper_id=paper.id, data_dir=tmp_path)
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(
        db=scheduler.db, data_dir=tmp_path, event_bus=scheduler.event_bus,
    )))
    refreshed = await refresh_paper_visuals(paper.id, request, force=True)
    assert refreshed["updated_block_ids"] == [] and refreshed["upgraded_count"] == 0
    assert (await scheduler.db.get_paper(paper.id)).toc == result.toc
    tex_path = tmp_path / "source.tex"
    tex_path.write_text(r"\newcommand{\metric}{\kappa}\begin{document}A measurement.\end{document}")
    paper = await scheduler.db.update_paper(
        paper.id, tex_source_path=str(tex_path), brief=TranslationBrief(), overview=PaperOverview(),
        quality_report=QualityReport(
            passed=True, decision="html_ok", source_kind="local_pdf", has_tex_source=True,
            issues=[QualityIssue(code="pdf_vlm_parsed", severity="ok", message="Structured from original PDF")],
        ),
    )
    scheduler.pipeline = _stub_translation(scheduler)
    scheduler.pipeline.prepare_html_source = AsyncMock()
    job = await scheduler.db.create_job(paper.id, job_type="retranslate_html", payload={"refresh_prescan": True})
    await scheduler._run_retranslate_html(paper, job, asyncio.Event())
    scheduler.pipeline.prepare_html_source.assert_not_awaited()
    assert scheduler.pipeline.run_prescan.await_args.kwargs["tex_macros"][r"\metric"] == r"\kappa"
    stored = await scheduler.db.list_blocks(paper.id)
    assert [(b.en_html, b.dom_attrs) for b in result.blocks] == [(b.en_html, b.dom_attrs) for b in stored]


async def test_schema_retry_mentions_error_and_accepts_fenced_synonyms(tmp_path: Path) -> None:
    path = _pdf(tmp_path / "origin.pdf")
    calls = []

    async def complete(**kwargs: Any) -> tuple[str, str]:
        calls.append(_prompt(kwargs))
        if len(calls) == 1:
            return '{"elements":[{"type":"unknown-shape","text":"rejected"}]}', "vision"
        return ('Here is the transcription:\n```json\n'
                + json.dumps({"elements": [_element("title", "A controlled experiment"), _element("Body Text", BEFORE), _element("prose", AFTER)]})
                + "\n```\nEnd of transcription.", "vision")

    parsed = await parse_pdf_with_vlm(
        PAPER, path, llm_client=SimpleNamespace(complete=complete), settings=Settings(), data_dir=tmp_path,
    )
    assert parsed.failure_reason is None
    assert "Correct this error" in calls[1] and "unknown_shape" in calls[1]
    assert any(block.kind == "paragraph" and block.en_plain == BEFORE for block in parsed.blocks)


async def test_length_splits_rendered_page_and_deduplicates_overlap(tmp_path: Path) -> None:
    from backend.translator.llm_client import LLMResult

    path = _pdf(tmp_path / "origin.pdf")
    shared = BEFORE
    replies = []

    async def complete(**kwargs: Any) -> tuple[str, str]:
        prompt = _prompt(kwargs)
        pix = _jpeg(kwargs)
        replies.append(prompt)
        if "top half" in prompt:
            assert pix.height < pix.width
            return _response(_element("title", "A dense page"), _element("paragraph", shared), model="vision")
        if "bottom half" in prompt:
            assert pix.height < pix.width and "Verified page-one URLs" not in prompt
            return _response(_element("paragraph", shared), _element("paragraph", AFTER), model="vision")
        assert max(pix.width, pix.height) >= 2047
        return LLMResult('{"elements":[', "vision", finish_reason="length")

    progress = AsyncMock()
    parsed = await parse_pdf_with_vlm(
        PAPER, path, llm_client=SimpleNamespace(complete=complete), settings=Settings(),
        data_dir=tmp_path, on_progress=progress,
    )
    assert parsed.failure_reason is None
    assert [block.en_plain for block in parsed.blocks] == ["A dense page", shared, AFTER]
    assert len(replies) == 3
    progress.assert_awaited_once_with(1, 1)


async def test_verified_model_starts_other_pages_without_waiting_for_first(tmp_path: Path) -> None:
    settings = Settings(default_model="vision", llm_concurrency=2)
    llm = LLMClient(AsyncMock(return_value=settings))
    seed = _pdf(tmp_path / "first.pdf")
    llm.complete = AsyncMock(return_value=_response(*_body(), model="vision"))
    assert (await parse_pdf_with_vlm(PAPER, seed, llm_client=llm, settings=settings, data_dir=tmp_path)).blocks

    path = _pdf(tmp_path / "next.pdf", pages=2)
    with pymupdf.open(path) as doc:
        doc.set_toc([[1, "Methods", 2]])
        doc.saveIncr()
    second_started = asyncio.Event()

    async def complete(**kwargs: Any) -> tuple[str, str]:
        prompt = _prompt(kwargs)
        assert kwargs["model_override"] == "vision"
        assert "Methods" in prompt
        if "PDF page 1/2." in prompt:
            await second_started.wait()
        else:
            assert "Previous page ending" in prompt
            second_started.set()
        return _response(*_body(), model="vision")

    llm.complete = AsyncMock(side_effect=complete)
    parsed = await asyncio.wait_for(
        parse_pdf_with_vlm(PAPER, path, llm_client=llm, settings=settings, data_dir=tmp_path), 10,
    )
    assert parsed.failure_reason is None and second_started.is_set()
