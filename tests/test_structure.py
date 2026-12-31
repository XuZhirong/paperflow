"""Offline integration coverage for page-one evidence and visual structure."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pymupdf
import pytest
from bs4 import BeautifulSoup
from PIL import Image
from pydantic import ValidationError

from backend.config import get_paper_assets_dir
from backend.db import Database, PaperStructureChangedError
from backend.schemas import (
    AnnotationCreate,
    FrontMatterAuthor,
    PaperBlock,
    PaperDetail,
    PaperFrontMatter,
    Settings,
)
from backend.sources.dom_extractor import (
    extract_blocks_and_quality,
    extract_document_metadata,
    reconcile_toc_with_pdf_outline,
    repair_stored_block_markup,
)
from backend.sources.front_matter import (
    FrontMatterReview,
    PageOneEvidence,
    _cleanup_candidates,
    _metadata_covers,
    _safe_url,
    apply_front_matter_cleanup,
    ground_front_matter,
    read_page_one,
    recover_hero,
    verify_front_matter,
)
from backend.sources.pdf_vlm_parser import parse_pdf_with_vlm
from backend.sources.visual_audit import audit_html_visuals
from backend.translator.llm_client import (
    LLMAuthError,
    LLMConfigError,
    LLMVisionUnsupportedError,
)
from backend.translator.pipeline import TranslationPipeline

PAPER = "pap_structure"
BODY = "We ran a controlled experiment with multiple independent cohorts under equivalent measurement conditions."
MORE = "The validated results document the complete set of differences measured across independent samples and repeated trials."
OUTLINE = [
    [1, "1 Introduction", 1],
    [2, "1.1 Setup", 1],
    [3, "A.2 Implementation", 1],
    [4, "A.2.1 Further details", 1],
]


def _make_pdf(
    path: Path, *, hero: bool = False, captions: list[str] | None = None,
    links: list[str] | None = None, outline: list[list] | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open() as doc:
        for caption in captions or [""]:
            page = doc.new_page(width=600, height=800)
            page.insert_text((65, 80), "A controlled study", fontsize=20)
            page.insert_text((65, 115), "Ada Author, Example Research Lab")
            page.insert_text((65, 143), "Contact: ada@example.org")
            page.insert_text((65, 205), BODY, fontsize=8)
            if hero or caption:
                page.draw_rect(pymupdf.Rect(88, 255, 510, 400), color=(0.2, 0.4, 0.8), fill=(0.8, 0.9, 1))
                page.draw_line(pymupdf.Point(100, 380), pymupdf.Point(500, 269), color=(0.2, 0.3, 0.9))
            if caption:
                page.insert_text((88, 435), caption)
        for index, link in enumerate(links or []):
            doc[0].insert_link({
                "kind": pymupdf.LINK_URI, "from": pymupdf.Rect(70 + 40 * index, 120, 100 + 40 * index, 140),
                "uri": link,
            })
        if outline:
            doc.set_toc(outline)
        doc.save(path)
    return path


def _html(source: str, paper_id: str = PAPER):
    return extract_blocks_and_quality(paper_id, source, source_kind="html_direct")


def _result(payload: dict) -> tuple[str, str]:
    return json.dumps(payload, ensure_ascii=False), "offline"


def _paper(**fields) -> PaperDetail:
    return PaperDetail(
        id=PAPER, canonical_key="fixture:structure", input_raw="test.pdf", input_kind="pdf_upload",
        title="A controlled study", created_at="", updated_at="", **fields,
    )


@pytest.mark.parametrize(("attrs_class", "html_class"), [("ltx_lstlisting", ""), ("", ' class="ltx_lstlisting"')])
@pytest.mark.parametrize(("body", "cleared"), [
    ("  \n", False),
    ("<code>Choose an option.</code>", True),
    ('<code>Choose an option.</code><img src="">', False),
    ('<code>Choose an option.</code><svg><image href=""/></svg>', False),
    ('<code>Choose an option.</code><svg data-missing-visual="true"><path d="M0 0"/></svg>', False),
    ('<code>Choose an option.</code><svg viewBox="0 0 1 1"><path d="M0 0"/></svg>', True),
])
def test_repair_stored_listing_keeps_text_and_real_missing_visual_markers(
    attrs_class: str, html_class: str, body: str, cleared: bool,
) -> None:
    block = PaperBlock(
        paper_id=PAPER, block_id="listing", order_index=0, kind="passthrough", translatable=False,
        dom_attrs={"id": "listing", "class": attrs_class, "data-missing-visual": "true"},
        en_html=f'<div id="listing"{html_class} data-missing-visual="true">{body}</div>',
        en_text="", en_plain="Choose an option.",
    )
    [fixed] = repair_stored_block_markup([block])
    if not cleared:
        assert fixed == block
        return
    assert "data-missing-visual" not in fixed.dom_attrs
    assert "data-missing-visual" not in fixed.en_html
    expected = block.en_html.replace(' data-missing-visual="true"', "")
    assert BeautifulSoup(fixed.en_html, "lxml") == BeautifulSoup(expected, "lxml")
    if "viewBox" in block.en_html:
        assert "viewBox" in fixed.en_html
    assert fixed.en_plain == block.en_plain and fixed.block_id == block.block_id
    assert repair_stored_block_markup([fixed]) == [fixed]


@pytest.mark.parametrize("width", ["0pt", "0.0pt", "0px", ".0em", "0% !important", "0"])
def test_zero_width_text_boxes_keep_styles_and_leave_placeholders_alone(width: str) -> None:
    blocks, _, _ = _html(f"""
      <h2><span id="number" class="ltx_text ltx_inline-block"
          style="width:{width};--ltx-fg-color:#5b616e;font-size:10pt"><b>2.1</b>&ensp;</span>
          The method
          <span id="rule" class="ltx_rule ltx_inline-block" style="width:0pt;height:1pt"></span>
          <span id="gap" class="ltx_inline-block" style="width:0pt">&nbsp;&#8203;</span>
          <span id="media" class="ltx_inline-block" style="width:0pt"><svg><text>x</text></svg></span>
          <span id="fixed" class="ltx_inline-block" style="width:10pt">A</span></h2>
    """)
    heading = BeautifulSoup(blocks[0].en_html, "lxml")
    assert heading.select_one("#number")["style"] == "--ltx-fg-color:#5b616e;font-size:10pt"
    assert heading.select_one("#number").get_text(strip=True) == "2.1"
    for el_id in ("rule", "gap", "media"):
        assert heading.select_one(f"#{el_id}")["style"].startswith("width:0pt")
    assert heading.select_one("#fixed")["style"] == "width:10pt"


def test_math_annotations_do_not_leak_into_heading_metadata_list_markers_or_footnote_marks() -> None:
    math = r'''<math><semantics><mo>∘</mo><annotation encoding="application/x-tex">\circ</annotation>
         <annotation-xml encoding="application/xml"><mi>Hidden</mi></annotation-xml></semantics></math>'''
    source = f"""
      <h1 class="ltx_title_document">Equations with {math}</h1>
      <h2 id="methods">Study of {math}</h2>
      <ul><li><span class="ltx_tag_item">{math}</span><div class="ltx_para">
        <p>Evaluate the composition.<span class="ltx_note" id="note">
        <span class="ltx_note_mark">{math}</span><span class="ltx_note_content">A footnote.</span>
        </span></p>
      </div></li></ul>
    """
    blocks, toc, _ = _html(source)
    assert extract_document_metadata(source)["title"] == "Equations with ∘"
    assert blocks[1].section_title == "Study of ∘"
    assert toc[0].title_en == "Study of ∘"
    assert blocks[1].placeholders[0].latex == r"\circ"
    assert "annotation-xml" in blocks[1].en_html
    item = next(b for b in blocks if b.kind == "list_item")
    assert item.en_plain.startswith("∘ Evaluate the composition.")
    assert r"\circ" not in item.en_html and "Hidden" not in item.en_html
    assert next(b for b in blocks if b.kind == "footnote").dom_attrs["data-footnote-mark"] == "∘"


def test_span_tables_keep_their_body_and_anchors_without_becoming_prose() -> None:
    grid = '<span class="ltx_tr"><span class="ltx_td ltx_colspan_4"><p>Preserve the whole cell.</p></span></span>'
    blocks, _, report = _html(f"""
      <h2>Results</h2>
      <figure class="ltx_table" id="table">
        <figcaption>Table 1: Measurements.</figcaption>
        <div class="ltx_transformed_outer"><span class="ltx_tabular">{grid}</span></div>
      </figure>
      <p>Before <span><span class="ltx_tabular" id="standalone">{grid}</span></span> after.</p>
    """)
    tables = [block for block in blocks if "ltx_tabular" in block.en_html]
    assert report.table_count == len(tables) == 2
    assert all(b.kind == "passthrough" and not b.translatable for b in tables)
    assert tables[0].dom_attrs["caption_text"] == "Table 1: Measurements."
    assert BeautifulSoup(tables[0].en_html, "lxml").select_one("figure#table .ltx_tabular .ltx_colspan_4")
    assert BeautifulSoup(tables[1].en_html, "lxml").select_one("span#standalone")
    assert any(b.kind == "caption" and b.translatable for b in blocks)
    assert [b.en_plain for b in blocks if b.kind == "paragraph"] == ["Before", "after."]


@pytest.mark.parametrize("label", ["", "<span>Figure label</span>"])
def test_foreign_object_loss_marks_the_svg_and_its_float(label: str) -> None:
    blocks, _, _ = _html(f"""
      <figure id="F5"><div class="ltx_picture"><svg id="art"><rect width="20" height="10"/>
        <foreignObject><img src="/picture.png">{label}</foreignObject>
      </svg></div><figcaption>Figure 5: Example output.</figcaption></figure>
    """)
    body = next(b for b in blocks if b.kind == "passthrough")
    markup = BeautifulSoup(body.en_html, "lxml")
    assert body.dom_attrs["data-missing-visual"] == "true"
    assert markup.select_one("figure[data-missing-visual] .ltx_picture[data-missing-visual] svg[data-missing-visual]")
    assert not markup.find("foreignobject")
    if label:
        assert markup.find("text").get_text() == "Figure label"


def test_listing_float_keeps_code_without_marking_a_missing_picture() -> None:
    blocks, _, report = _html("""
      <figure class="ltx_figure ltx_lstlisting" id="listing"><pre>print(result)</pre>
        <figcaption>Listing 1: Report the output.</figcaption>
      </figure>
    """)
    code = next(b for b in blocks if b.kind == "passthrough")
    assert "print(result)" in code.en_html and "data-missing-visual" not in code.en_html
    assert report.figure_count == 0 and report.table_count == 0


def test_title_notes_are_omitted_from_title_blocks_and_metadata() -> None:
    markup = """
      <h1 class="ltx_title_document">A controlled trial<span class="ltx_pubnotes">
        <span class="ltx_pubnote ltx_role_thanks">Thanks: The team.</span>
      </span><span class="ltx_note"><span class="ltx_note_content">Corresponding author</span></span></h1>
      <p>Study details.</p>
    """
    blocks, _, _ = _html(markup)
    title = next(block for block in blocks if block.kind == "title")
    assert extract_document_metadata(markup)["title"] == "A controlled trial"
    assert title.en_html == title.en_text == title.en_plain == "A controlled trial"
    assert not any(block.kind == "footnote" for block in blocks)


_TOKENOMICS_TITLE = "Tokenomics 1: The Arithmetic of Large Language Model Inference"
_TOKENOMICS_SUBTITLE = "Roofline Limits, KV-Cache Economics, and What API Prices Reveal about Model Size"
_TOKENOMICS_KEYWORDS = [
    "large language models", "inference", "roofline model", "KV cache", "mixture of experts",
    "attention variants", "parallelism", "scaling laws", "API pricing",
]
_TOKENOMICS_MATTER = PaperFrontMatter.model_validate({
    "subtitle": _TOKENOMICS_SUBTITLE,
    "authors": [{"name": "Rajat Sainju"}],
    "affiliations": [{"id": "1", "name": "Advanced Photon Source, Argonne National Laboratory, Lemont, IL 60439, USA"}],
    "keywords": _TOKENOMICS_KEYWORDS,
})
_TOKENOMICS_TITLE_HTML = f"""<h1 class="ltx_title ltx_title_document">
<span class="ltx_text ltx_font_bold" id="id1" style="font-size:173%;">Tokenomics 1: The Arithmetic of
<br class="ltx_break" style="--ltx-break-space:2.0pt;"/> Large Language Model Inference
<br class="ltx_break" style="--ltx-break-space:8.0pt;"/></span>
<span class="ltx_text" id="id2" style="font-size:120%;">{_TOKENOMICS_SUBTITLE}
<br class="ltx_break" style="--ltx-break-space:14.0pt;"/></span>
<span class="ltx_text" id="id3" style="font-size:120%;">Rajat Sainju
<br class="ltx_break" style="--ltx-break-space:3.0pt;"/></span>
Advanced Photon Source, Argonne National Laboratory
</h1>"""
_TOKENOMICS_KEYWORDS_HTML = (
    '<p class="ltx_p" id="abstract1.2"><span class="ltx_text ltx_font_bold" id="abstract1.2.1">Keywords:</span> '
    + ", ".join(_TOKENOMICS_KEYWORDS) + ".</p>"
)


@pytest.mark.parametrize("markup", [
    "AI<br>Rajat Sainju",
    "A Researcher Profile of <em>Rajat Sainju</em>",
    "A Comprehensive Study<br>Rajat Sainju<br>Unverified material",
    "A Comprehensive Study<br>Photon Source, Argonn",
    'A Comprehensive Study<br><a href="https://example.org/">Rajat Sainju</a>',
    f"Seed1.8 Model Card: <br>{_TOKENOMICS_SUBTITLE}",
])
def test_masthead_title_keeps_inline_unmatched_referenced_and_continuation_text(markup: str) -> None:
    blocks, _, _ = _html(f'<h1 class="ltx_title_document">{markup}</h1>')
    assert apply_front_matter_cleanup(blocks, FrontMatterReview(front_matter=_TOKENOMICS_MATTER)) == blocks


@pytest.mark.parametrize(("markup", "expected"), [
    ("Scaling Laws for<br/>Machine Learning", "Scaling Laws for Machine Learning"),
    ("Scaling Laws for<br/><strong>Department of Machine Learning</strong>", "Scaling Laws for Department of Machine Learning"),
    ("Scaling Laws Revisited<br/>Machine Learning", "Scaling Laws Revisited Machine Learning"),
    ("<strong>Scaling Laws Revisited<br/>Machine Learning</strong>", "Scaling Laws Revisited Machine Learning"),
    ('Scaling Laws Revisited<br/><span style="font-size:80%">Machine Learning</span>', "Scaling Laws Revisited"),
    ("Scaling Laws Revisited<br/>Machine Learning<br/>Rajat Sainju", "Scaling Laws Revisited"),
])
def test_masthead_title_requires_evidence_before_trimming_affiliation_fragments(markup: str, expected: str) -> None:
    blocks, _, _ = _html(f'<h1 class="ltx_title_document">{markup}</h1>')
    matter = PaperFrontMatter.model_validate({
        "authors": [{"name": "Rajat Sainju"}],
        "affiliations": [{"name": "Department of Machine Learning, CMU"}],
    })
    [cleaned] = apply_front_matter_cleanup(blocks, FrontMatterReview(front_matter=matter))
    assert cleaned.en_plain == expected


def test_masthead_title_can_trim_semantic_spans_and_wrapped_metadata() -> None:
    blocks, _, _ = _html('''<h1 class="ltx_title_document">A Comprehensive Study of <math alttext="x"><mi>x</mi></math>
      <span class="ltx_subtitle">Roofline Limits, KV-Cache Economics,<br>and What API Prices Reveal about Model Size</span>
      <span class="ltx_author">Rajat Sainju</span></h1>''')
    [cleaned] = apply_front_matter_cleanup(blocks, FrontMatterReview(front_matter=_TOKENOMICS_MATTER))
    assert cleaned.en_plain == "A Comprehensive Study of x"
    assert cleaned.en_text == 'A Comprehensive Study of <ph id="0"/>'
    assert [ph.kind for ph in cleaned.placeholders] == ["math"] and "<math" in cleaned.en_html


def test_masthead_title_preserves_annotations_and_cross_reference_destinations() -> None:
    blocks, _, _ = _html(_TOKENOMICS_TITLE_HTML + '<h2>Introduction</h2><p>See <a href="#id3">the author</a>.</p>')
    review = FrontMatterReview(front_matter=_TOKENOMICS_MATTER)
    assert apply_front_matter_cleanup(blocks, review) == blocks
    assert apply_front_matter_cleanup(blocks[:1], review, annotated_ids={blocks[0].block_id}) == blocks[:1]


@pytest.mark.parametrize("explicit_drop", [True, False])
async def test_keyword_cleanup_accepts_legacy_abstract_blocks_and_rejects_partial_coverage(
    tmp_path: Path, explicit_drop: bool,
) -> None:
    blocks, _, _ = _html(f"""<div class="ltx_abstract"><p>{BODY}</p>{_TOKENOMICS_KEYWORDS_HTML}
      <p>Key Words: large language models, unrelated research.</p>
      <p>Index Terms: inference.</p></div><h2>Introduction</h2><p>Keywords: inference.</p>""")
    abstract, keywords, uncovered, index_terms, heading, body = blocks
    blocks[1] = keywords.model_copy(update={"kind": "abstract"})
    flagged = [block.block_id for block in blocks] if explicit_drop else []
    complete = AsyncMock(return_value=_result({"front_matter": {"keywords": _TOKENOMICS_KEYWORDS}, "drop_block_ids": flagged}))
    review = await verify_front_matter(
        SimpleNamespace(complete=complete), _paper(abstract_en=BODY), blocks, pdf_path=None, data_dir=tmp_path,
    )
    assert review.drop == {keywords.block_id, index_terms.block_id}
    assert apply_front_matter_cleanup(blocks, review) == [abstract, uncovered, heading, body]


@pytest.mark.parametrize(("plain_already_clean", "keyword_separator"), [(False, "\n\n"), (True, "")])
async def test_refresh_repairs_tokenomics_title_keywords_and_abstract_order(
    tmp_path: Path, plain_already_clean: bool, keyword_separator: str,
) -> None:
    db = Database(tmp_path / "isolated.sqlite")
    await db.init_db()
    try:
        paper = await db.create_paper(canonical_key="fixture:tokenomics", input_raw="2612.19087v1", input_kind="arxiv_id")
        blocks, toc, _ = _html(f"""{_TOKENOMICS_TITLE_HTML}
          <div class="ltx_framed_rectangle" id="p2.pic1">
            <p class="ltx_p" id="p2.pic1.1.1"><strong>Provenance and series.</strong> This is the first in a planned series.</p>
            <p class="ltx_p" id="p2.pic1.1.2"><strong>What changed in this edition.</strong> Errors in the first edition are corrected.</p>
            <p class="ltx_p" id="p2.pic1.1.3"><strong>How to read this note.</strong> Each section opens with a shaded box.</p>
          </div>
          <div class="ltx_abstract" id="abstract1"><p class="ltx_p" id="abstract1.1">{BODY}</p>{_TOKENOMICS_KEYWORDS_HTML}</div>
          <h2 id="S1">Introduction</h2><p id="S1.p1.1">{MORE}</p>
        """, paper.id)
        dirty_title, abstract, keywords, *rest = blocks
        callout, heading, body = rest[:3], rest[3], rest[4]
        translated_title = "Tokenomics 1：大语言模型推理的算术——Roofline 极限\nRajat Sainju\n阿贡国家实验室先进光子源"
        translated_abstract, translated_keywords = "我们在等效条件下做了对照实验。", "关键词：大语言模型、推理。"
        legacy_title = dirty_title.model_copy(update={
            "en_plain": _TOKENOMICS_TITLE if plain_already_clean else dirty_title.en_plain,
            "draft_zh": translated_title, "draft_zh_html": translated_title,
            "polished_zh": translated_title, "polished_zh_html": translated_title,
            "active_zh_version": "polished", "status": "polished", "version": 3,
        })
        legacy = [
            legacy_title, *callout,
            abstract.model_copy(update={"draft_zh": translated_abstract, "status": "draft"}),
            keywords.model_copy(update={"kind": "abstract", "draft_zh": translated_keywords, "status": "draft"}),
            heading, body,
        ]
        legacy = [block.model_copy(update={"order_index": i}) for i, block in enumerate(legacy)]
        await db.replace_paper_blocks(
            paper.id, legacy, data_dir=tmp_path, title=dirty_title.en_plain, title_zh=translated_title,
            abstract_en=f"{BODY} {keywords.en_plain}",
            abstract_zh=f"{translated_abstract}{keyword_separator}{translated_keywords}", toc=toc,
        )
        complete = AsyncMock(return_value=_result({"front_matter": _TOKENOMICS_MATTER.model_dump()}))
        pipeline = TranslationPipeline(db, SimpleNamespace(complete=complete), emit_event=AsyncMock(), data_dir=tmp_path)
        result = await pipeline.refresh_structure(paper.id, force=True)
        assert result and result.title == _TOKENOMICS_TITLE and result.title_zh is None
        assert result.abstract_en == BODY and result.abstract_zh == translated_abstract
        assert result.front_matter == _TOKENOMICS_MATTER
        saved = await db.list_blocks(paper.id)
        assert [block.block_id for block in saved] == [dirty_title.block_id, abstract.block_id,
                                                      *(block.block_id for block in callout), heading.block_id, body.block_id]
        title = saved[0]
        assert title.en_text == title.en_plain == _TOKENOMICS_TITLE and title.version == 4
        assert title.status == "pending" and all(
            getattr(title, field) is None for field in ("draft_zh", "draft_zh_html", "polished_zh", "polished_zh_html")
        )
        markup = BeautifulSoup(title.en_html, "lxml")
        assert [tag["id"] for tag in markup.find_all(id=True)] == ["id1"] and len(markup.find_all("br")) == 1
        assert saved[1].draft_zh == translated_abstract
        assert [item.first_block_id for item in result.toc] == [abstract.block_id, heading.block_id]
        await pipeline.refresh_structure(paper.id, force=True)
        assert await db.list_blocks(paper.id) == saved
    finally:
        await db.close()


async def test_title_refresh_rejects_an_annotation_added_during_verification(tmp_path: Path) -> None:
    db = Database(tmp_path / "isolated.sqlite")
    await db.init_db()
    try:
        paper = await db.create_paper(canonical_key="fixture:title-race", input_raw="note.pdf", input_kind="pdf_upload")
        blocks, _, _ = _html(_TOKENOMICS_TITLE_HTML + "<p>An introductory note.</p><h2>Introduction</h2>", paper.id)
        title = blocks[0]
        await db.replace_paper_blocks(paper.id, blocks, data_dir=tmp_path, title=title.en_plain)

        async def annotate_title(**kwargs) -> tuple[str, str]:
            await db.create_annotation(paper.id, AnnotationCreate(
                block_id=title.block_id, target_lang="en", text_version=title.version,
                start_offset=0, end_offset=11, selected_text="Tokenomics 1",
            ))
            return _result({"front_matter": _TOKENOMICS_MATTER.model_dump()})

        pipeline = TranslationPipeline(db, SimpleNamespace(complete=annotate_title), data_dir=tmp_path)
        with pytest.raises(PaperStructureChangedError):
            await pipeline.refresh_structure(paper.id, force=True)
        saved = await db.get_paper(paper.id)
        assert saved and saved.title == title.en_plain and saved.front_matter is None
        assert (await db.get_block(paper.id, title.block_id)).version == title.version
        assert len(await db.list_annotations(paper.id)) == 1
    finally:
        await db.close()


def test_placeholder_tables_and_invalid_inline_padding_are_removed() -> None:
    blocks, _, report = _html("""
      <h2><span class="ltx_inline-block" id="number" style="width:0pt;margin-right:-1em;
        padding-left:-2pt;padding:1pt -2pt; padding-right:2pt;bottom:-1pt;vertical-align:-.4em">2.1</span> Results</h2>
      <table class="ltx_tabular" id="gap"><tr><td><span class="ltx_rule" style="width:0.0pt;height:24pt"></span></td></tr></table>
      <table class="ltx_tabular" id="graphic"><tr><td><svg><rect width="10" height="5"/></svg></td></tr></table>
      <table class="ltx_tabular" id="rule"><tr><td><span class="ltx_rule" style="width:12pt;height:1pt"></span></td></tr></table>
    """)
    assert report.table_count == 2
    assert {b.dom_attrs["id"] for b in blocks if b.dom_tag == "table"} == {"graphic", "rule"}
    box = BeautifulSoup(blocks[0].en_html, "lxml").select_one("#number")
    assert "padding-right:2pt" in box["style"]
    assert "bottom:-1pt" in box["style"] and "vertical-align:-.4em" in box["style"]
    assert not any(prop in box["style"] for prop in ("width", "margin-right", "padding-left", "padding:"))


def test_front_matter_distinguishes_links_from_dotted_prose() -> None:
    dotted_prose = "We use torch.nn, nn.Linear, Node.js, train.py, et.al and 1.Introduction."
    page = PageOneEvidence(
        text=(
            f"{dotted_prose}\n"
            "The baseline mentions example.org and https://reference.example.org in the abstract.\n"
            "Code available at https://study.example.org/release\n"
            "github.com/team/project huggingface.co/team/model modelscope.cn/models/team/model\n"
            "other.github.com.evil.example www.mirror.example.org; contact: ada@example.org"
        ),
        annotations=("https://annotated.example.org",),
    )
    links = [{"url": url, "label": "Unverified", "kind": "project"} for url in (
        "https://torch.nn", "https://et.al", "https://node.js", "https://example.org",
    )]
    matter = ground_front_matter({"links": links}, page, [], arxiv_id=None)
    assert matter and {link.url: link.kind for link in matter.links} == {
        "https://study.example.org/release": "project",
        "https://annotated.example.org/": "project",
        "https://github.com/team/project": "github",
        "https://huggingface.co/team/model": "huggingface",
        "https://modelscope.cn/models/team/model": "modelscope",
        "mailto:ada@example.org": "email",
    }
    blocks, _, _ = _html(f"<p>{dotted_prose}</p>")
    assert blocks and not _cleanup_candidates(blocks, set(), has_section=False)


@pytest.mark.parametrize("host", ["127.0.0.0x1", "169.254.169.0xfe", "example.c", "example.c0", "example.xn--"])
def test_front_matter_rejects_ambiguous_numeric_and_invalid_tlds(host: str) -> None:
    assert _safe_url(f"https://{host}/") is None
    assert _safe_url("https://example.中国/") == "https://example.xn--fiqs8s/"


def test_front_matter_coerces_nulls_ids_and_unknown_link_kinds() -> None:
    result = ground_front_matter({
        "subtitle": None, "date": None, "notes": None, "keywords": None,
        "authors": [
            {"name": "Ada Author", "affil_ids": [1, 2, None], "marks": None},
            {"name": "Ben Writer", "affil_ids": 2},
            {"name": None, "affil_ids": None},
        ],
        "affiliations": [
            {"id": 1, "name": "North Lab"}, {"id": 2, "name": "South Lab"},
            {"id": None, "name": None},
        ],
        "links": [
            {"kind": "code", "url": "https://github.com/team/project", "label": None},
            {"kind": "homepage", "url": "https://project.example.org", "label": "Project site"},
            {"kind": "software", "url": "https://reference.example.org/details", "label": "Details"},
            {"kind": "bad entry", "url": None},
        ],
    }, PageOneEvidence(
        text="https://github.com/team/project https://reference.example.org/details",
        annotations=("https://project.example.org",),
    ), [], arxiv_id=None)
    assert result and result.subtitle == result.date == "" and result.notes == result.keywords == []
    assert [author.affil_ids for author in result.authors] == [["1", "2"], ["2"]]
    assert [affiliation.id for affiliation in result.affiliations] == ["1", "2"]
    assert [link.kind for link in result.links] == ["github", "project", "other"]
    assert result.links[0].label == "GitHub"
    empty = ground_front_matter(
        {"authors": None, "affiliations": None, "links": None}, PageOneEvidence(), [], arxiv_id=None,
    )
    assert empty == PaperFrontMatter()


def test_front_matter_deduplicates_link_variants_without_losing_query_distinctions() -> None:
    repo = "https://github.com/Author/learning_to_trade_efficiently"
    email = "mailto:Trader@example.org"
    page = PageOneEvidence(text=f"{repo} {email}", annotations=(
        repo.lower() + "/", "MAILTO:trader@EXAMPLE.ORG", repo + "?tab=releases",
    ))
    matter = ground_front_matter({"links": [
        {"kind": "github", "url": repo, "label": repo},
        {"kind": "github", "url": repo.lower() + "/", "label": "GitHub"},
        {"kind": "email", "url": email, "label": "Email"},
        {"kind": "github", "url": repo + "?tab=releases", "label": "Releases"},
    ]}, page, [], arxiv_id=None)
    assert matter and [(link.url, link.label) for link in matter.links] == [
        (repo, "GitHub"), (email, "Trader@example.org"), (repo + "?tab=releases", "Releases"),
    ]


def test_front_matter_skips_truncated_pdf_text_fallbacks() -> None:
    repo = "https://github.com/team/learning_to_trade"
    model = "https://huggingface.co/team/Robustness"
    full_emails = ("lee_merchant@example.org", "a.baker@example.org", "a-trader@example.org", "ashlee@example.org")
    annotated_prefix = "https://github.com/team/learn"
    independent = (
        "https://github.com/team", "https://github.com/team/learning?tab=releases",
        "mailto:merchant@example.net", "mailto:lee@example.org",
    )
    page = PageOneEvidence(
        text=(
            "https://github.com/team/learning\n_to_trade\n"
            "https://huggingface.co/team/robust\nness\n"
            "lee_\nmerchant@example.org a.\nbaker@example.org a-\ntrader@example.org\n"
            + "\n".join(independent)
        ),
        annotations=(repo, annotated_prefix, *(f"mailto:{email}" for email in full_emails)),
    )
    blocks, _, _ = _html(f'<p>Model <a href="{model}">Robustness</a></p>')
    matter = ground_front_matter(
        {"links": [{"kind": "huggingface", "url": model, "label": "Model"}]}, page, blocks, arxiv_id=None,
    )
    assert matter and {link.url for link in matter.links} == {
        *page.annotations, *independent, model,
    }


def test_front_matter_uses_short_pill_labels_and_disambiguates_github_repos() -> None:
    examples = [
        ("github", "https://github.com/QwenLM/Qwen3", "https://github.com/QwenLM/Qwen3", "QwenLM/Qwen3"),
        ("github", "https://github.com/Example/Qwen3", "github.com/Example/Qwen3", "Example/Qwen3"),
        ("github", "https://github.com/PrimeIntellect-ai/prime-rl", "prime-rl", "prime-rl"),
        ("huggingface", "https://huggingface.co/Qwen", "huggingface.co/Qwen", "Hugging Face"),
        ("modelscope", "https://modelscope.cn/Qwen", "modelscope.cn/Qwen", "ModelScope"),
        ("project", "https://qwen.ai/releases", "https://qwen.ai/releases", "qwen.ai"),
        ("email", "mailto:ada@example.org", "MAILTO:ada@example.org", "ada@example.org"),
    ]
    matter = ground_front_matter({"links": [
        {"kind": kind, "url": url, "label": label} for kind, url, label, _ in examples
    ]}, PageOneEvidence(annotations=tuple(url for _, url, _, _ in examples)), [], arxiv_id=None)
    assert matter and [link.label for link in matter.links] == [expected for _, _, _, expected in examples]


def test_front_matter_uses_service_name_for_a_single_bare_github_label() -> None:
    label = "github.com/Example/Repo"
    url = f"https://{label}"
    matter = ground_front_matter({"links": [
        {"kind": "github", "url": url, "label": label},
    ]}, PageOneEvidence(annotations=(url,)), [], arxiv_id=None)
    assert matter and [link.label for link in matter.links] == ["GitHub"]


@pytest.mark.parametrize("force", [False, True])
async def test_front_matter_force_reconsiders_translated_and_reviewed_metadata(tmp_path: Path, force: bool) -> None:
    blocks, _, _ = _html(f"""
      <h1>A controlled study</h1><p>Example Research Lab</p><p>September 29, 2026</p>
      <p class="ltx_listing">Example Research Lab</p><p>{BODY}</p>
      <p>Example Research Lab measured the effects in independent experiments.</p><p>Another Research Lab</p>
      <h2>Introduction</h2><p>Example Research Lab</p>
    """)
    title, affiliation, date, listing, abstract, prose, unflagged, heading, body = blocks
    affiliation.polished_zh = "示例研究实验室"
    date.kind = "footnote"
    date.dom_attrs["front_matter_reviewed"] = "true"
    prose.draft_zh = "示例研究实验室在独立实验中测量了这些效应。"
    complete = AsyncMock(return_value=_result({
        "front_matter": {
            "affiliations": [{"name": affiliation.en_plain}, {"name": unflagged.en_plain}],
            "date": date.en_plain, "notes": [BODY],
        },
        "drop_block_ids": [block.block_id for block in blocks if block is not unflagged],
    }))
    review = await verify_front_matter(
        SimpleNamespace(complete=complete), _paper(abstract_en=BODY, front_matter=PaperFrontMatter()),
        blocks, pdf_path=None, data_dir=tmp_path, force=force,
    )
    candidates = {item["id"] for item in json.loads(complete.await_args.kwargs["user_prompt"])["candidates"]}
    expected = {prose.block_id, unflagged.block_id}
    force_only = {affiliation.block_id, date.block_id}
    assert candidates == (expected | force_only if force else {unflagged.block_id})
    assert review.drop == {unflagged.block_id} | (force_only if force else set())
    assert apply_front_matter_cleanup(blocks, review) == [
        block for block in (title, affiliation, date, listing, abstract, prose, heading, body)
        if not force or block.block_id not in force_only
    ]


_AUTHOR_LINE = '<span class="ltx_font_bold">Garrett Xu<sup><span>1</span></sup>, Zi Cheng Huang<sup>2</sup></span>'
_EMAIL_LINE = '<sup>1</sup>garrett_xu@brown.edu, <sup>2</sup>ZiChengCaoHuang@gmail.com'
_AFFILIATION_LINE = 'Lemont, IL 60439, USA'
_CLEANUP_METADATA = {
    "authors": [{"name": "Garrett Xu", "marks": ["1", r"\ast"]}, {"name": "Zi Cheng Huang", "marks": ["2", "†"]}],
    "affiliations": [{"id": "a", "name": f"Advanced Photon Source, Argonne National Laboratory, {_AFFILIATION_LINE}"}],
    "links": [
        {"kind": "email", "label": "garrett_xu@brown.edu", "url": "mailto:garrett_xu@brown.edu"},
        {"kind": "email", "label": "ZiChengCaoHuang@gmail.com", "url": "mailto:ZiChengCaoHuang@gmail.com"},
        {"kind": "other", "label": "Lab", "url": "https://lab.example.org/"},
    ],
    "notes": ["Garrett Xu reviewed the results."],
    "keywords": ["Laboratory"],
    "date": "12 Feb 2026",
}


@pytest.mark.parametrize(("markup", "covered"), [
    (_AUTHOR_LINE, True),
    (_EMAIL_LINE, True),
    (_AFFILIATION_LINE, True),
    (f'<a href="https://lab.example.org/">{_AFFILIATION_LINE}</a>', True),
    ("Garrett Xu<sup>１,*</sup>, Zi Cheng Huang<sup>†</sup>", True),
    ("Garrett Xu<sup>1,</sup>, Zi Cheng Huang<sup>A</sup>", True),
    ("Garrett Xu<sup>,</sup>, Zi Cheng Huang<sup>b</sup>", False),
    ("Garrett Xu<sup>3</sup>, Zi Cheng Huang<sup>2</sup>", False),
    ("Garrett Xu explains.", False),
    ("Laboratory", False),
    ("National Lemont", False),
    ("mont, IL 60439, USA", False),
    ("Garrett Xu and garrett.xu@brown.edu", False),
    ("garrett.xu@brown.edu", False),
    (f'{_AFFILIATION_LINE} <math><mi>x</mi></math>', False),
    (f'{_AFFILIATION_LINE} <img src="map.png">', False),
    (f'{_AFFILIATION_LINE} <video src="tour.mp4"></video>', False),
    (f'<a href="https://another.example.org/">{_AFFILIATION_LINE}</a>', False),
])
def test_front_matter_covers_marked_metadata_and_whole_affiliation_fragments(markup: str, covered: bool) -> None:
    plain = BeautifulSoup(markup, "lxml").get_text()
    block = PaperBlock(paper_id=PAPER, block_id="fixture", order_index=0, en_html=markup, en_text=plain, en_plain=plain)
    evidence = PageOneEvidence(annotations=tuple(link["url"] for link in _CLEANUP_METADATA["links"]))
    matter = ground_front_matter(_CLEANUP_METADATA, evidence, [], arxiv_id=None)
    assert _metadata_covers(block, matter) is covered
    assert _metadata_covers(block, matter, infer_duplicate=True) is covered


@pytest.mark.parametrize("verified_response", [True, False])
async def test_front_matter_removes_unlisted_duplicates_only_from_eligible_paragraphs(
    tmp_path: Path, verified_response: bool,
) -> None:
    fragments = [
        ("title", "title", _AUTHOR_LINE),
        ("authors", "paragraph", _AUTHOR_LINE),
        ("emails", "paragraph", _EMAIL_LINE),
        ("affiliation", "paragraph", _AFFILIATION_LINE),
        ("prose", "paragraph", "Garrett Xu reviewed the results."),
        ("single_word", "paragraph", "Laboratory"),
        ("date", "paragraph", "12 Feb 2026"),
        ("keep_visible", "paragraph", "Garrett Xu"),
        ("abstract", "abstract", _AFFILIATION_LINE),
        ("caption", "caption", _AFFILIATION_LINE),
        ("figure", "passthrough", f"<figure>{_AFFILIATION_LINE}</figure>"),
        ("quote", "blockquote", _AFFILIATION_LINE),
        ("intro", "heading", "Introduction"),
        ("body", "paragraph", _AFFILIATION_LINE),
    ]
    blocks = [
        PaperBlock(paper_id=PAPER, block_id=bid, order_index=index, kind=kind, en_html=html,
                   en_text=BeautifulSoup(html, "lxml").get_text(), dom_tag="figure" if bid == "figure" else "p")
        for index, (bid, kind, html) in enumerate(fragments)
    ]
    response = {"drop_block_ids": ["title", "single_word", "abstract", "caption", "figure", "quote", "intro", "body"],
                "non_translatable_block_ids": ["keep_visible"]}
    if verified_response:
        response["front_matter"] = _CLEANUP_METADATA
    review = await verify_front_matter(
        SimpleNamespace(complete=AsyncMock(return_value=_result(response))),
        _paper(front_matter=PaperFrontMatter.model_validate(_CLEANUP_METADATA)),
        blocks, pdf_path=None, data_dir=tmp_path,
    )
    assert review.drop == ({"authors", "emails", "affiliation"} if verified_response else set())
    assert review.untranslated == ({"keep_visible"} if verified_response else set())
    cleaned = apply_front_matter_cleanup(blocks, review)
    assert [block.block_id for block in cleaned] == [bid for bid, _, _ in fragments if bid not in review.drop]
    assert all(block.translatable == (block.block_id not in review.untranslated) for block in cleaned)


async def test_front_matter_cleanup_removes_decorative_link_blocks_and_flagged_markers(tmp_path: Path) -> None:
    repo = "https://github.com/TIGER-AI-Lab/WebsiteBench"
    icon_link = f'<img src="github.png" alt="GitHub"> <a href="{repo}/">TIGER-AI-Lab/WebsiteBench</a>'
    unknown_link = '<a href="https://unknown.example.org/"><img src="other.png" alt=""></a>'
    fragments = {
        "table": f'<table><tr><td><svg></svg> Code at {icon_link}</td></tr></table>',
        "paragraph": f"Project page at {icon_link}",
        "icon_only": f'<a href="{repo}"><img src="github.png" alt="GitHub"></a>',
        "math": f"{icon_link} <math><mi>x</mi></math>",
        "code": f"{icon_link} <code>GitHub</code>",
        "caption": f'<table><caption>Code</caption><tr><td>{icon_link}</td></tr></table>',
        "prose": f"{icon_link} is the reference implementation we used for the baseline.",
        "unverified": f"{icon_link} {unknown_link}",
        "image": '<img src="diagram.png" alt="Diagram"> Code',
        "zero": "0", "dagger": "†", "star": "*", "unflagged": "‡", "number": "42",
    }
    blocks = [
        PaperBlock(
            paper_id=PAPER, block_id=key, order_index=index, en_html=markup,
            en_text=BeautifulSoup(markup, "lxml").get_text(" ", strip=True),
            dom_tag="table" if markup.startswith("<table>") else "p",
        )
        for index, (key, markup) in enumerate(fragments.items())
    ]
    heading = _html("<h2>Introduction</h2>")[0][0]
    heading.order_index = len(blocks)
    blocks.append(heading)
    complete = AsyncMock(return_value=_result({
        "front_matter": {"links": [{"kind": "github", "label": "GitHub", "url": repo}]},
        "drop_block_ids": [key for key in fragments if key != "unflagged"],
        "non_translatable_block_ids": ["unflagged"],
    }))
    pdf = _make_pdf(tmp_path / "origin.pdf", links=[repo])
    review = await verify_front_matter(
        SimpleNamespace(complete=complete), _paper(), blocks, pdf_path=pdf, data_dir=tmp_path, force=True,
    )
    assert review.drop == {"table", "paragraph", "icon_only", "code", "zero", "dagger", "star"}
    assert not review.untranslated


async def test_flagged_fontspec_noise_requires_a_drop_request_and_no_real_content(tmp_path: Path) -> None:
    options = "[BoldFont=Example-ExtraBold.ttf,ItalicFont=Example-Italic.ttf]"
    stub = '<span class="ltx_inline-block"><svg height="1" width="1"><g></g></svg></span>'
    noise = f"{options}\nExample Serif-regular.otf\n[BoldFont=Sans-bold.otf]\n{stub}"
    block = PaperBlock(
        paper_id=PAPER, block_id="noise", order_index=0, en_html=noise,
        en_text=f'{options} Example Serif-regular.otf [BoldFont=Sans-bold.otf] <ph id="0"/>',
        en_plain=f"{options} Example Serif-regular.otf [BoldFont=Sans-bold.otf] [svg]",
        dom_attrs={"ltx_error_cleaned": "true"},
    )
    blocks = [
        block,
        block.model_copy(update={"block_id": "unrequested", "order_index": 1}),
        block.model_copy(update={"block_id": "unflagged", "order_index": 2, "dom_attrs": {}}),
        block.model_copy(update={
            "block_id": "research", "order_index": 3, "en_html": f"{noise}\n<p>{BODY}</p>",
        }),
        block.model_copy(update={
            "block_id": "graphic", "order_index": 4,
            "en_html": f'{options}<svg width="1" height="1"><path d="M0 0L50 50"/></svg>',
        }),
    ]
    complete = AsyncMock(return_value=_result({
        "front_matter": {},
        "drop_block_ids": ["noise", "unflagged", "research", "graphic"],
        "non_translatable_block_ids": ["unrequested"],
    }))
    review = await verify_front_matter(
        SimpleNamespace(complete=complete), _paper(), blocks, pdf_path=None, data_dir=tmp_path,
    )
    assert review.drop == {"noise"}
    assert not review.untranslated
    assert [item.block_id for item in apply_front_matter_cleanup(blocks, review)] == [
        "unrequested", "unflagged", "research", "graphic",
    ]


@pytest.mark.parametrize(("markup", "marker", "covered"), [
    (r'<sup class="ltx_sup"><math alttext="\dagger"><mo>†</mo></math></sup>', r"\dagger", True),
    (r'<math><semantics><mo>∗</mo><annotation>\ast</annotation></semantics></math>', "∗", True),
    ('<sup><math><mn>1</mn></math></sup>', "1", True),
    ('<math display="block"><mo>⋆</mo></math>', "⋆", False),
    ('<math><mn>1</mn></math>', "1", False),
    ('<sup><math><mi>x</mi><mo>+</mo><mn>1</mn></math></sup>', "x+1", False),
])
def test_front_matter_distinguishes_mathml_note_markers_from_formulas(markup: str, marker: str, covered: bool) -> None:
    text = f"Equal contribution {marker} Equal advising."
    block = PaperBlock(paper_id=PAPER, block_id="note", order_index=0, kind="footnote", en_text=text,
                       en_html=f"<p>Equal contribution {markup} Equal advising.</p>")
    assert _metadata_covers(block, PaperFrontMatter(notes=[text])) is covered


def test_front_matter_compares_note_words_across_mathml_boundaries() -> None:
    markup = (
        r'Equal contribution <sup><math alttext="\dagger"><semantics><mo>†</mo>'
        r'<annotation encoding="application/x-tex">\dagger</annotation></semantics></math></sup>Equal advising.'
    )
    block = PaperBlock(
        paper_id=PAPER, block_id="note", order_index=0, kind="footnote",
        en_html=markup, en_plain=r"Equal contribution \daggerEqual advising.",
        en_text='Equal contribution <ph id="0"/>Equal advising.',
    )
    assert _metadata_covers(block, PaperFrontMatter(notes=["Equal contribution † Equal advising."]))
    assert not _metadata_covers(
        block.model_copy(update={"en_html": f"{markup} {BODY}"}),
        PaperFrontMatter(notes=["Equal contribution † Equal advising."]),
    )


async def test_front_matter_marker_cleanup_accepts_internal_refs_and_protects_destinations(tmp_path: Path) -> None:
    stub_html = '<p><a class="pf-footnote-ref" data-footnote-id="note" href="#note"><sup>0</sup></a></p>'
    stub = PaperBlock(paper_id=PAPER, block_id="stub", order_index=0, en_html=stub_html, en_text="0")
    referenced = stub.model_copy(update={"block_id": "referenced", "order_index": 1})
    external = stub.model_copy(update={
        "block_id": "external", "order_index": 2, "en_html": '<a href="https://example.org/"><sup>0</sup></a>',
    })
    note = PaperBlock(paper_id=PAPER, block_id="note", order_index=3, kind="footnote",
                      en_html="Equal contribution.", en_text="Equal contribution.")
    heading = PaperBlock(paper_id=PAPER, block_id="intro", order_index=4, kind="heading",
                         en_html="Introduction", en_text="Introduction")
    body = PaperBlock(paper_id=PAPER, block_id="body", order_index=5,
                      en_html='<p>See <a href="#referenced">note marker</a>.</p>', en_text="See note marker.")
    blocks = [stub, referenced, external, note, heading, body]
    complete = AsyncMock(return_value=_result({
        "front_matter": {"notes": [note.en_text]},
        "drop_block_ids": [block.block_id for block in blocks[:4]],
    }))
    review = await verify_front_matter(
        SimpleNamespace(complete=complete), _paper(), blocks, pdf_path=None, data_dir=tmp_path, force=True,
    )
    assert review.drop == {"stub", "referenced", "note"}
    assert [block.block_id for block in apply_front_matter_cleanup(blocks, review)] == [
        "referenced", "external", "note", "intro", "body",
    ]


@pytest.mark.parametrize(("text", "covered"), [
    ("September 29, 2026", True),
    ("2026-09-29", True),
    ("29 Sep 2026.", True),
    ("September 29, 2026 was the last day of collection.", False),
    ("September 31, 2026", False),
    ("2026", False),
])
def test_front_matter_accepts_only_standalone_valid_dates_as_date_duplicates(text: str, covered: bool) -> None:
    block = PaperBlock(paper_id=PAPER, block_id="date", order_index=0, kind="footnote", en_html=text, en_text=text)
    assert _metadata_covers(block, PaperFrontMatter(date="September 30, 2026")) is covered
    assert not _metadata_covers(block, PaperFrontMatter())


@pytest.mark.parametrize("structured_authors", [False, True])
def test_front_matter_cleanup_ignores_only_hidden_author_footnote_refs(structured_authors: bool) -> None:
    author, other, abstract, caption = _html("""
      <div class="ltx_authors">Ada Author <a href="#author-note">*</a><a href="#shared-note">†</a></div>
      <p>See <a href="#shared-note">the body note</a>.</p>
      <div class="ltx_abstract"><p>Abstract paragraph.</p></div>
      <figcaption>Experiment results.</figcaption>
    """)[0]
    abstract.draft_zh_html = '<a href="#abstract-note">摘要注释</a>'
    caption.polished_zh_html = '<a href="#caption-note">图注</a>'
    footnotes = [
        PaperBlock(paper_id=PAPER, block_id=f"fn_{name}", order_index=index, kind="footnote", dom_tag="aside",
                   dom_attrs={"id": f"{name}-note"}, en_html="An author note", en_text="An author note")
        for index, name in enumerate(("author", "shared", "abstract", "caption"), start=4)
    ]
    review = FrontMatterReview(
        PaperFrontMatter(authors=[FrontMatterAuthor(name="Ada Author")] if structured_authors else []),
        drop={block.block_id for block in footnotes},
    )
    remaining = apply_front_matter_cleanup([author, other, abstract, caption, *footnotes], review)
    assert [block.block_id for block in remaining[4:]] == [
        block.block_id for block in (footnotes[1:] if structured_authors else footnotes)
    ]


@pytest.mark.parametrize("raw", ['{"authors":[]', '{"authors":false}'])
async def test_invalid_stored_front_matter_does_not_break_paper_detail(tmp_path: Path, caplog, raw: str) -> None:
    db = Database(tmp_path / "isolated.sqlite")
    await db.init_db()
    try:
        paper = await db.create_paper(canonical_key="fixture:bad-json", input_raw="test.pdf", input_kind="pdf_upload")
        async with db.write_tx() as conn:
            await conn.execute("UPDATE papers SET front_matter_json = ? WHERE id = ?", (raw, paper.id))
        loaded = await db.get_paper(paper.id)
        assert loaded and loaded.front_matter is None
        assert "Ignoring invalid front_matter_json" in caplog.text
    finally:
        await db.close()


async def test_front_matter_falls_back_to_text_without_using_a_hero_box(tmp_path: Path) -> None:
    pdf = _make_pdf(tmp_path / "origin.pdf", hero=True)
    paper = _paper(origin_pdf_path=str(pdf))
    complete = AsyncMock(side_effect=[
        LLMVisionUnsupportedError("no image input"),
        _result({"front_matter": {"date": "2026"}, "hero_visual_bbox_1000": [100, 315, 900, 520]}),
    ])
    review = await verify_front_matter(
        SimpleNamespace(complete=complete), paper, [], pdf_path=pdf, data_dir=tmp_path,
    )
    assert review.front_matter and review.front_matter.date == "2026"
    assert review.hero_bbox is None and not review.pdf_verified
    image_call, text_call = (call.kwargs for call in complete.await_args_list)
    assert image_call["stage"] == "vlm_parse" and "messages" in image_call
    assert text_call["stage"] == "prescan" and "messages" not in text_call
    assert image_call["user_prompt"] == text_call["user_prompt"]
    assert "ada@example.org" in text_call["user_prompt"]


@pytest.mark.parametrize("error", [LLMAuthError("provider rejected", status_code=401), LLMConfigError("missing model")])
async def test_structure_review_propagates_auth_and_config_errors(tmp_path: Path, error: Exception) -> None:
    pdf = _make_pdf(tmp_path / "origin.pdf", captions=["Figure 1: Trial scores", "Figure 2: Mean scores"])
    blocks, _, _ = _html(f"<h2>Results</h2><p>{BODY}</p>")
    complete = AsyncMock(side_effect=error)
    llm = SimpleNamespace(complete=complete)
    with pytest.raises(type(error)):
        await verify_front_matter(llm, _paper(origin_pdf_path=str(pdf)), blocks, pdf_path=pdf, data_dir=tmp_path)
    with pytest.raises(type(error)):
        await audit_html_visuals(llm, PAPER, blocks, pdf)
    assert complete.await_count == 2


async def test_refresh_uses_fresh_links_and_merges_previous_links_by_canonical_url(tmp_path: Path) -> None:
    current_url = "https://project.example.org/release"
    previous = PaperFrontMatter.model_validate({"links": [
        {"kind": "project", "url": "https://project.EXAMPLE.org:443/Release/", "label": "Old project"},
        {"kind": "project", "url": "https://torch.nn/", "label": "Stale dotted text"},
    ]})
    pdf = _make_pdf(tmp_path / "origin.pdf", links=[current_url])
    paper = _paper(front_matter=previous, origin_pdf_path=str(pdf))
    complete = AsyncMock(return_value=_result({
        "front_matter": {"links": [{"kind": "project", "url": current_url, "label": "Current project"}]},
    }))
    llm = SimpleNamespace(complete=complete)
    merged = await verify_front_matter(llm, paper, [], pdf_path=pdf, data_dir=tmp_path)
    assert merged.front_matter and [link.url for link in merged.front_matter.links] == [
        current_url, "https://torch.nn/", "mailto:ada@example.org",
    ]
    refreshed = await verify_front_matter(llm, paper, [], pdf_path=pdf, data_dir=tmp_path, force=True)
    assert refreshed.front_matter and [(link.url, link.label) for link in refreshed.front_matter.links] == [
        (current_url, "Current project"), ("mailto:ada@example.org", "ada@example.org"),
    ]


@pytest.mark.parametrize("legacy_schema", [False, True])
async def test_front_matter_schema_persistence_and_migration(tmp_path: Path, legacy_schema: bool) -> None:
    db = Database(tmp_path / "isolated.sqlite")
    await db.init_db()
    try:
        paper = await db.create_paper(canonical_key="test:structure", input_raw="test.pdf", input_kind="pdf_upload")
        assert paper.front_matter is None
        if legacy_schema:
            await db.close()
            with sqlite3.connect(db.db_path) as conn:
                conn.execute("ALTER TABLE papers DROP COLUMN front_matter_json")
            await db.init_db()
            saved = await db.get_paper(paper.id)
            assert saved is not None and saved.front_matter is None

        data = PaperFrontMatter(authors=[FrontMatterAuthor(name="Ada Author")], date="2026")
        updated = await db.update_paper(paper.id, front_matter=data)
        assert updated and updated.front_matter == data
        assert "front_matter" not in (await db.list_papers())[0].model_dump()
        await db.close()
        await db.init_db()
        reopened = await db.get_paper(paper.id)
        assert reopened and reopened.front_matter == data
        assert await db.update_paper(paper.id, front_matter=None)
        assert (await db.get_paper(paper.id)).front_matter is None
    finally:
        await db.close()
    assert PaperFrontMatter().authors == []
    assert FrontMatterAuthor(name="Ben Author").affil_ids == []
    with pytest.raises(ValidationError):
        PaperFrontMatter.model_validate({"links": [{"kind": "custom", "label": "site", "url": "https://example.org"}]})


async def test_html_page_one_verification_grounds_links_and_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    audit = AsyncMock(wraps=audit_html_visuals)
    monkeypatch.setattr("backend.translator.pipeline.audit_html_visuals", audit)
    db = Database(tmp_path / "isolated.sqlite")
    await db.init_db()
    try:
        paper = await db.create_paper(
            canonical_key="test:structure", input_raw="2612.01234v2", input_kind="arxiv_id",
            arxiv_id="2612.01234", title="A controlled study", abstract_en=BODY,
        )
        path = _make_pdf(tmp_path / "origin.pdf", hero=True, links=[
            "https://github.com/example/experiment", "https://huggingface.co/example/model",
            "https://experiment.example.org", "https://arxiv.org/abs/2612.01234v2",
            "https://192.168.1.5/local", "javascript:alert(1)", "https://models.internal/path",
        ])
        blocks, toc, _ = _html(f"""
          <h1>A controlled study</h1>
          <div class="ltx_authors">Ada Author<sup>1</sup></div>
          <p>Example Research Lab</p>
          <table><tr><td><a href="https://models.example.org/demo">Open the demo</a></td></tr></table>
          <table id="data">
            <caption>Table 3 — Measured values</caption>
            <tr><td><a href="https://models.example.org/demo">Open the demo</a></td></tr>
          </table>
          <div class="ltx_abstract"><p>{BODY}</p></div>
          <p>{MORE}</p><h2>1 Introduction</h2><p>We describe our experimental procedure.</p>
        """, paper.id)
        await db.replace_paper_blocks(paper.id, blocks)
        await db.update_paper(paper.id, toc=toc, origin_pdf_path=str(path))
        response = {
            "front_matter": {
                "subtitle": "Measurements across cohorts",
                "authors": [{"name": "Ada Author", "affil_ids": ["1", "2"], "marks": [r"\dagger", r"\ddagger"]}],
                "affiliations": [
                    {"id": "1", "name": "Affiliation: Example Research Lab"},
                    {"id": "2", "name": "Example Research Lab"},
                ],
                "notes": [r"\dagger Equal contribution. \ast \star \S"],
                "links": [
                    {"kind": "demo", "label": "Live demo", "url": "https://models.example.org/demo"},
                    {"kind": "project", "label": "Fake", "url": "https://fake.example.org"},
                    {"kind": "project", "label": "Near match", "url": "https://github.com/example/experiment-extra"},
                    {"kind": "other", "label": "Local", "url": "https://192.168.1.5/local"},
                    {"kind": "other", "label": "Self", "url": "https://arxiv.org/abs/2612.01234v2"},
                ],
            },
            "hero_visual_bbox_1000": [130, 310, 868, 515],
            "drop_block_ids": [b.block_id for b in blocks],
            "non_translatable_block_ids": [],
        }
        complete = AsyncMock(return_value=_result(response))
        emitted = AsyncMock()
        pipeline = TranslationPipeline(db, SimpleNamespace(complete=complete), emit_event=emitted, data_dir=tmp_path)
        await pipeline.prepare_html_source(paper, cancel_event=asyncio.Event())
        passed_to_audit = audit.await_args.args[2]
        assert [block.order_index for block in passed_to_audit] == list(range(len(passed_to_audit)))
        complete.assert_awaited_once()  # A caption already represented in HTML adds no audit call.
        call = complete.await_args.kwargs
        assert call["stage"] == "vlm_parse" and call.get("max_tokens") is None
        text, image = call["messages"][1]["content"]
        evidence = json.loads(text["text"])
        assert "Example Research Lab" in evidence["pdf_first_page"]
        assert set(evidence["pdf_links"]) == {
            "https://github.com/example/experiment", "https://huggingface.co/example/model",
            "https://experiment.example.org/",
        }
        with pymupdf.open("jpeg", base64.b64decode(image["image_url"]["url"].split(",", 1)[1])) as jpg:
            assert len(jpg) == 1
        refreshed = await db.get_paper(paper.id)
        assert refreshed and refreshed.front_matter
        matter = refreshed.front_matter
        assert matter.authors[0].marks == ["†", "‡"]
        assert matter.authors[0].affil_ids == ["1"]
        assert [aff.name for aff in matter.affiliations] == ["Example Research Lab"]
        assert matter.notes == ["† Equal contribution. * ★ §"]
        assert {link.kind: link.url for link in matter.links} == {
            "demo": "https://models.example.org/demo", "github": "https://github.com/example/experiment",
            "huggingface": "https://huggingface.co/example/model", "project": "https://experiment.example.org/",
            "email": "mailto:ada@example.org",
        }
        stored = await db.list_blocks(paper.id)
        assert not any(b.en_plain == "Example Research Lab" for b in stored)
        assert not any(b.en_plain == "Open the demo" and b.dom_attrs.get("id") != "data" for b in stored)
        assert any(b.dom_attrs.get("id") == "data" for b in stored)
        assert any(b.en_plain == MORE and b.translatable for b in stored)
        abstract_index = next(i for i, b in enumerate(stored) if b.kind == "abstract")
        hero = stored[abstract_index + 1]
        assert hero.dom_attrs["data-hero-visual"] == "true"
        image = BeautifulSoup(hero.en_html, "lxml").select_one("img.pf-pdf-crop-img")
        assert image and image["alt"] == "Paper overview illustration"
        asset = get_paper_assets_dir(paper.id, data_dir=tmp_path) / "pdf_hero_p1.webp"
        img_bytes = asset.read_bytes()
        assert img_bytes[:4] == b"RIFF" and img_bytes[8:12] == b"WEBP"
        with Image.open(io.BytesIO(img_bytes)) as img:
            assert 1000 < img.width < 1200 and 350 < img.height < 450
        assert [b.order_index for b in stored] == list(range(len(stored)))
        emitted.assert_awaited_once()
        assert emitted.await_args.args[0].event == "resync"

        await pipeline.prepare_html_source(paper, cancel_event=asyncio.Event())
        complete.assert_awaited_once()
        await pipeline.refresh_structure(paper.id, force=True)
        assert (await db.get_paper(paper.id)).front_matter == matter
        assert await db.list_blocks(paper.id) == stored
        assert asset.read_bytes() == img_bytes

        complete.side_effect = RuntimeError("Offline vision provider")
        await pipeline.refresh_structure(paper.id, force=True)
        assert (await db.get_paper(paper.id)).front_matter == matter
        assert await db.list_blocks(paper.id) == stored
    finally:
        await db.close()


@pytest.mark.parametrize("box_kind", ["svg", "framed"])
def test_callout_titles_and_prose_table_rows_preserve_box_and_data_tables(box_kind: str) -> None:
    body = """
      <table class="ltx_tabular" id="questions">
        <tr><td>Q1.</td><td>What capabilities can coding make available to an agent when it predicts a future action?</td></tr>
        <tr id="q2"><td>Q2.</td><td>How should the evaluation preserve <em>all intermediate observations</em> from the experimental run?</td></tr>
        <tr><th scope="row">Q3.</th><td>When do the measured changes appear across the different experimental conditions?</td></tr>
      </table>
      <table class="ltx_tabular"><tr><th>Field</th><th>Value</th></tr><tr><td>Score</td><td>0.95</td></tr></table>
      <pre>run_experiment()</pre>
    """
    box = (
        f"""<svg class="ltx_picture" id="box"><rect width="480" height="370"></rect>
            <foreignObject><p><strong>Key Questions</strong></p></foreignObject>
            <foreignObject><div>{body}</div></foreignObject>
        </svg>"""
        if box_kind == "svg"
        else f'<div class="ltx_framed_rectangle" id="box"><p><strong>Key Questions</strong></p>{body}</div>'
    )
    blocks, toc, _ = _html(f"<h2>1 Methods</h2>{box}<p>Ordinary section text.</p>")
    assert [item.title_en for item in toc] == ["1 Methods"]
    members = blocks[1:-1]
    assert [b.kind for b in members] == ["blockquote"] * 4 + ["passthrough"] * 2
    assert len({b.dom_attrs["callout_id"] for b in members}) == 1
    assert {b.dom_attrs["callout_title"] for b in members} == {"Key Questions"}
    assert members[0].dom_attrs["callout_role"] == "title" and members[0].translatable
    assert "callout_id" not in blocks[-1].dom_attrs
    for index, block in enumerate(members[1:4], 1):
        row = BeautifulSoup(block.en_html, "lxml")
        assert row.select_one("strong.pf-callout-item-label").text == f"Q{index}."
        assert block.translatable and len(block.en_text) >= 40
    assert 'id="questions"' in members[1].en_html and 'id="q2"' in members[2].en_html
    assert "<em>all intermediate observations</em>" in members[2].en_html
    assert "<table" in members[-2].en_html and members[-1].dom_tag == "pre"


def test_textual_visual_shells_emit_their_content_and_keep_original_anchor() -> None:
    blocks, _, _ = _html("""
      <h2>Methods</h2><figure class="ltx_figure" id="example">
        <div class="ltx_framed_rectangle"><p><b>An example</b></p><p>Preserve this research prompt.</p></div>
        <pre>step_one()</pre>
      </figure>
      <div class="ltx_table" id="method"><p>This table wrapper contains only prose.</p></div>
      <figure class="ltx_figure" id="real-gap"><figcaption>Figure 2: Missing.</figcaption></figure>
    """)
    assert not any(b.dom_tag == "figure" and b.dom_attrs.get("id") in {"example", "method"} for b in blocks)
    assert any(b.dom_attrs.get("id") == "example" and b.dom_attrs.get("callout_role") == "title" for b in blocks)
    assert any(b.translatable and "contains only prose" in b.en_plain for b in blocks)
    assert any(b.dom_tag == "pre" and "step_one()" in b.en_plain for b in blocks)
    assert any(b.dom_attrs.get("id") == "real-gap" and b.dom_attrs.get("data-missing-visual") for b in blocks)


def test_broken_figure_shells_with_labels_or_cleaned_errors_stay_visual() -> None:
    blocks, _, _ = _html("""
      <h2>Methods</h2>
      <figure id="labels"><p>(a)</p><p>(b)</p><figcaption>Figure 2: Trial panels.</figcaption></figure>
      <div class="ltx_table" id="conversion">
        <p><span class="ltx_ERROR">The source lost the intended table here.</span></p>
      </div>
      <figure id="listing"><pre><span class="ltx_ERROR">Recovered line of a listing.</span></pre></figure>
    """)
    by_anchor = {block.dom_attrs.get("id"): block for block in blocks}
    for anchor in ("labels", "conversion"):
        shell = by_anchor[anchor]
        assert shell.kind == "passthrough" and shell.dom_attrs["data-missing-visual"] == "true"
        assert "text_visual_kind" not in shell.dom_attrs and 'data-missing-visual="true"' in shell.en_html
    assert by_anchor["listing"].dom_tag == "pre"
    assert "data-missing-visual" not in by_anchor["listing"].dom_attrs


def test_printed_toc_is_removed_and_pdf_outline_fixes_prunes_and_recovers(tmp_path: Path) -> None:
    printed: list[str] = []
    blocks, toc, _ = extract_blocks_and_quality(PAPER, """
      <article>
        <nav role="doc-toc" class="ltx_TOC">
          <ol class="ltx_toclist"><li><a href="#intro">Introduction</a></li>
          <li><a href="#other">Closing remarks</a></li><li><a href="#fake">Printed-only entry</a></li></ol>
        </nav>
        <h1>A controlled study</h1><h2 id="intro">1 Introduction</h2>
        <h2 id="setup">Setup</h2><h4>Prompts for the model</h4>
        <div class="ltx_framed_rectangle"><h2>Box results</h2><p>Body of a card.</p></div>
        <p id="implementation">A.2 Implementation</p>
        <h2>A.2.1 Further details</h2><h2 id="other">Closing remarks</h2><h2>References</h2>
      </article>
    """, source_kind="html_direct", printed_toc_titles=printed)
    assert "Printed-only entry" in printed
    assert not any("Printed-only entry" in b.en_html for b in blocks)
    pdf_path = _make_pdf(tmp_path / "origin.pdf", outline=OUTLINE)
    validated = reconcile_toc_with_pdf_outline(blocks, toc, pdf_path=pdf_path, printed_toc_titles=printed)
    assert [(item.title_en, item.level) for item in validated] == [
        ("1 Introduction", 1), ("Setup", 2), ("A.2 Implementation", 3),
        ("A.2.1 Further details", 4), ("Closing remarks", 1), ("References", 1),
    ]
    recovered = next(b for b in blocks if b.dom_attrs.get("id") == "implementation")
    assert validated[2].first_block_id == recovered.block_id
    assert reconcile_toc_with_pdf_outline(blocks, validated, pdf_path=pdf_path) == validated
    assert all(item.title_en != "Box results" for item in reconcile_toc_with_pdf_outline(blocks, toc, pdf_path=None))


async def test_pure_pdf_vlm_callouts_toc_and_masthead_in_one_page_call(tmp_path: Path) -> None:
    pdf = _make_pdf(tmp_path / "origin.pdf", links=["https://experiment.example.org", "https://github.com/example/run"])
    title = "Direct Evidence and Extracted Memory"
    box = {"box_id": "example", "box_title": title}
    complete = AsyncMock(return_value=_result({
        "front_matter": {
            "authors": [{"name": "Ada Author", "marks": [r"\ast"]}],
            "links": [{"kind": "demo", "url": "https://imagined.example.org/", "label": "Made up"}],
        },
        "elements": [
            {"type": "title", "text": "A controlled study"},
            {"type": "authors", "authors": ["Ada Author"]},
            {"type": "abstract", "text": BODY},
            {"type": "heading", "text": "1 Results"},
            {"type": "heading", "text": title, **box},
            {"type": "paragraph", "text": MORE, **box},
            {"type": "list_item", "text": "Keep the full bilingual example.", **box},
            {"type": "table", "markdown": "| Field | Value |\n| --- | --- |\n| Accuracy | 96% |", **box},
            {"type": "paragraph", "text": "The next text falls outside the example."},
        ],
    }))
    result = await parse_pdf_with_vlm(
        PAPER, pdf, llm_client=SimpleNamespace(complete=complete), settings=Settings(), data_dir=tmp_path,
    )
    assert not result.failure_reason
    complete.assert_awaited_once()
    kwargs = complete.await_args.kwargs
    assert kwargs.get("max_tokens") is None
    prompt = kwargs["messages"][0]["content"][0]["text"]
    assert "https://github.com/example/run" in prompt and '"box_id"' in prompt
    assert [item.title_en for item in result.toc] == ["Abstract", "1 Results"]
    members = [block for block in result.blocks if block.dom_attrs.get("callout_id")]
    assert len(members) == 4 and len({b.dom_attrs["callout_id"] for b in members}) == 1
    assert members[0].kind == "blockquote" and members[0].translatable and members[0].en_plain == title
    assert members[0].dom_attrs["callout_role"] == "title"
    assert members[-1].dom_attrs["visual_source"] == "vlm_table"
    assert len({b.section_id for b in result.blocks[3:]}) == 1
    assert result.front_matter and result.front_matter.authors[0].marks == ["*"]
    assert {link.kind for link in result.front_matter.links} == {"email", "project", "github"}


async def test_pure_pdf_vlm_deduplicates_only_standalone_preabstract_subtitle(tmp_path: Path) -> None:
    pdf = _make_pdf(tmp_path / "origin.pdf")
    subtitle = "An Evidence-Based Study"
    complete = AsyncMock(return_value=_result({
        "front_matter": {"subtitle": subtitle},
        "elements": [
            {"type": "title", "text": "A controlled study"},
            {"type": "paragraph", "text": "An Evidence-Based\n Study"},
            {"type": "paragraph", "text": f"{subtitle}."},
            {"type": "paragraph", "text": subtitle, "box_id": "example"},
            {"type": "abstract", "text": BODY},
            {"type": "paragraph", "text": subtitle},
            {"type": "heading", "text": "1 Results"},
            {"type": "paragraph", "text": MORE},
        ],
    }))
    result = await parse_pdf_with_vlm(
        PAPER, pdf, llm_client=SimpleNamespace(complete=complete), settings=Settings(), data_dir=tmp_path,
    )
    assert not result.failure_reason and result.front_matter and result.front_matter.subtitle == subtitle
    assert [block.en_plain for block in result.blocks] == [
        "A controlled study", f"{subtitle}.", subtitle, BODY, subtitle, "1 Results", MORE,
    ]
    assert result.blocks[2].dom_attrs.get("callout_id")
    assert [block.order_index for block in result.blocks] == list(range(len(result.blocks)))
    assert [item.first_block_id for item in result.toc] == [result.blocks[3].block_id, result.blocks[5].block_id]


async def test_pure_pdf_deduplicates_and_tokenizes_inferred_box_title(tmp_path: Path) -> None:
    pdf = _make_pdf(tmp_path / "origin.pdf")
    complete = AsyncMock(return_value=_result({
        "elements": [
            {"type": "abstract", "text": BODY},
            {"type": "heading", "text": "Prompt\n    inputs & $x$  ", "box_id": "example"},
            {"type": "paragraph", "text": MORE, "box_id": "example"},
        ],
    }))
    parsed = await parse_pdf_with_vlm(
        PAPER, pdf, llm_client=SimpleNamespace(complete=complete), settings=Settings(), data_dir=tmp_path,
    )
    assert not parsed.failure_reason
    title, content = [block for block in parsed.blocks if block.dom_attrs.get("callout_id")]
    assert title.kind == "blockquote" and title.translatable and title.status == "pending"
    assert title.dom_attrs["callout_role"] == "title"
    assert title.dom_attrs["callout_title"] == "Prompt inputs & $x$"
    assert title.en_text == 'Prompt inputs & <ph id="0"/>' and title.en_plain == "Prompt inputs & x"
    assert "inputs &amp;" in title.en_html and title.placeholders[0].latex == "x"
    assert content.kind == "paragraph" and [item.title_en for item in parsed.toc] == ["Abstract"]


@pytest.mark.parametrize("delimiter", [" | ", " — ", "\n"])
async def test_visual_audit_recovers_only_a_missing_visual_after_the_anchor(tmp_path: Path, delimiter: str) -> None:
    pdf = _make_pdf(tmp_path / "origin.pdf", captions=[f"Figure 3{delimiter}Trajectory over independent trials"])
    blocks, _, _ = _html(f"<h2>Results</h2><p>{BODY}</p><p>{MORE}</p>")
    response = {
        "bbox_1000": [133, 304, 869, 516], "kind": "figure",
        "caption": "Figure 3 | Trajectory over independent trials", "after_block_id": blocks[1].block_id,
    }
    complete = AsyncMock(return_value=_result(response))
    llm = SimpleNamespace(complete=complete)
    recovered, assets = await audit_html_visuals(llm, PAPER, blocks, pdf)
    complete.assert_awaited_once()
    assert complete.await_args.kwargs.get("max_tokens") is None
    assert len(assets) == 1
    assert [b.kind for b in recovered] == ["heading", "paragraph", "passthrough", "caption", "paragraph"]
    image, caption = recovered[2:4]
    assert image.dom_attrs["pdf_page"] == "1"
    assert image.dom_attrs["visual_asset"] in assets
    assert pymupdf.Pixmap(assets[image.dom_attrs["visual_asset"]]).width > 1000
    assert caption.translatable and "Trajectory over independent trials" in caption.en_plain
    assert recovered[1] == blocks[1] and recovered[-1] == blocks[-1]
    clean, no_assets = await audit_html_visuals(llm, PAPER, recovered, pdf)
    assert clean == recovered and not no_assets
    complete.assert_awaited_once()


async def test_visual_audit_skips_clean_prose_caps_pages_and_preserves_on_error(tmp_path: Path) -> None:
    blocks, _, _ = _html(f"<h2>Results</h2><p>{BODY}</p>")
    complete = AsyncMock(side_effect=RuntimeError("offline"))
    llm = SimpleNamespace(complete=complete)
    pdf = _make_pdf(tmp_path / "clean.pdf", captions=["Figure 3 shows the recorded trajectory."])
    assert await audit_html_visuals(llm, PAPER, blocks, pdf) == (blocks, {})
    complete.assert_not_awaited()
    pdf = _make_pdf(tmp_path / "many.pdf", captions=[f"Table {n} | Independent trial scores" for n in range(1, 9)])
    assert await audit_html_visuals(llm, PAPER, blocks, pdf) == (blocks, {})
    assert complete.await_count == 8


async def test_visual_audit_stops_after_vision_probe_is_rejected(tmp_path: Path) -> None:
    pdf = _make_pdf(tmp_path / "many.pdf", captions=[f"Figure {n}: Trial scores" for n in range(1, 7)])
    blocks, _, _ = _html(f"<h2>Results</h2><p>{BODY}</p>")
    complete = AsyncMock(side_effect=LLMVisionUnsupportedError("no image input"))
    assert await audit_html_visuals(SimpleNamespace(complete=complete), PAPER, blocks, pdf) == (blocks, {})
    complete.assert_awaited_once()


async def test_visual_audit_cancels_siblings_on_late_vision_rejection(tmp_path: Path) -> None:
    pdf = _make_pdf(tmp_path / "many.pdf", captions=[f"Figure {n}: Trial scores" for n in range(1, 4)])
    blocks, _, _ = _html(f"<h2>Results</h2><p>{BODY}</p>")
    sibling_started = asyncio.Event()
    sibling_finished = asyncio.Event()

    async def complete(**kwargs):
        page = json.loads(kwargs["user_prompt"])["page"]
        if page == 1:
            return _result({"visuals": []})
        if page == 2:
            await sibling_started.wait()
            raise LLMVisionUnsupportedError("vision disabled")
        sibling_started.set()
        try:
            await asyncio.Future()
        finally:
            sibling_finished.set()

    audit = audit_html_visuals(SimpleNamespace(complete=complete), PAPER, blocks, pdf)
    assert await asyncio.wait_for(audit, timeout=5) == (blocks, {})
    assert sibling_finished.is_set()


async def test_visual_audit_cleans_retained_shell_and_keeps_unnumbered_caption(tmp_path: Path) -> None:
    pdf = _make_pdf(tmp_path / "origin.pdf", hero=True)
    blocks, _, _ = _html(f"""
      <h2>Results</h2><p>{BODY}</p>
      <figure id="missing" class="ltx_figure empty_visual" data-missing-visual="true">
        <figcaption>Inputs &amp; outputs</figcaption>
        <p id="retained" class="empty_visual pf-missing-visual" data-missing-visual="true">Preserve this context.</p>
      </figure>
      <p>{MORE}</p><figcaption>Unrelated unnumbered caption</figcaption>
    """)
    shell_index = next(i for i, block in enumerate(blocks) if block.dom_attrs.get("id") == "missing")
    shell = blocks[shell_index]
    # Simulate a structural edit that has shifted the positions without changing old order_index values.
    shell.order_index = 99
    shell.dom_attrs["empty_visual"] = "true"
    shell.en_html = shell.en_html.replace('id="retained"', 'id="retained" empty_visual="true"')
    # Remove the existing caption row to exercise synthesis from the retained shell's caption preview.
    blocks = [block for block in blocks if block.kind != "caption" or block.en_plain != "Inputs & outputs"]
    assert shell.dom_attrs["caption_text"] == "Inputs & outputs"
    complete = AsyncMock(return_value=_result({
        "bbox_1000": [133, 304, 869, 516], "kind": "figure", "caption": "",
        "after_block_id": shell.block_id, "missing_block_id": shell.block_id,
    }))
    recovered, assets = await audit_html_visuals(SimpleNamespace(complete=complete), PAPER, blocks, pdf)
    retained, visual, caption = recovered[shell_index:shell_index + 3]
    assert retained.block_id == shell.block_id and retained.dom_attrs["visual_recovered_by"] == visual.block_id
    assert not {"data-missing-visual", "empty_visual"} & retained.dom_attrs.keys()
    assert "empty_visual" not in retained.dom_attrs["class"]
    fragment = BeautifulSoup(retained.en_html, "lxml")
    assert not fragment.select("[data-missing-visual], [empty_visual], .empty_visual, .pf-missing-visual")
    assert fragment.select_one("#retained").get_text() == "Preserve this context."
    assert visual.dom_attrs["visual_asset"] in assets and visual.dom_attrs["caption_text"] == "Inputs & outputs"
    assert caption.kind == "caption" and caption.en_text == caption.en_plain == "Inputs & outputs"
    assert caption.en_html == "Inputs &amp; outputs"


def test_hero_recovery_ignores_masthead_and_author_badges(tmp_path: Path) -> None:
    pdf = _make_pdf(tmp_path / "origin.pdf", hero=True)
    asset = f"/api/papers/{PAPER}/assets/logo.png"
    blocks, _, _ = _html(f"""
      <img src="{asset}" alt="Logo">
      <h1>A controlled study <img src="{asset}" alt="Badge"></h1>
      <div class="ltx_authors">Ada Author <img src="{asset}" alt="Author badge"></div>
      <div class="ltx_abstract"><p>{BODY}</p></div><h2>Results</h2>
    """)
    assert "pf-masthead-emblem" in blocks[0].dom_attrs["class"].split()
    recovered, assets = recover_hero(PAPER, blocks, pdf, [100, 315, 900, 520])
    assert list(assets) == ["pdf_hero_p1.webp"]
    hero = next(block for block in recovered if block.dom_attrs.get("data-hero-visual") == "true")
    assert BeautifulSoup(hero.en_html, "lxml").select_one("img.pf-pdf-crop-img") is not None


def test_hero_invalid_boxes_and_existing_figure_prevent_insertion(tmp_path: Path) -> None:
    path = _make_pdf(tmp_path / "origin.pdf", hero=True)
    page = read_page_one(path, arxiv_id=None)
    assert page.jpeg and "Ada Author" in page.text
    blocks, _, _ = _html(f"<h1>A controlled study</h1><div class=\"ltx_abstract\">{BODY}</div><h2>Results</h2>")
    for bbox in ([20, 20, 980, 980], [10, 10, 190, 500], [0, 100, 800, 150], [0, 0, float("nan"), 600]):
        assert recover_hero(PAPER, blocks, path, bbox) == (blocks, {})
    with_figure, _, _ = _html(f"""
        <h1>A controlled study</h1><div class="ltx_abstract">{BODY}</div>
        <figure><img src="/api/papers/{PAPER}/assets/already.png"></figure><h2>Results</h2>
    """)
    assert recover_hero(PAPER, with_figure, path, [100, 250, 900, 530]) == (with_figure, {})


def test_front_matter_accepts_public_scan_links_and_reconciles_wraps() -> None:
    value = {"links": [
        {"url": "https://project.example.org/very-\nlong", "kind": "project"},
        {"url": " ada@paper.example.org ", "kind": "email"},
        {"url": "http://127.0.0.1/private", "kind": "other"},
        {"url": "javascript:alert(1)", "kind": "other"},
    ]}
    scanned = ground_front_matter(value, PageOneEvidence(), [], arxiv_id=None)
    assert scanned and {link.url for link in scanned.links} == {
        "https://project.example.org/very-long", "mailto:ada@paper.example.org",
    }
    annotated = ground_front_matter(value, PageOneEvidence(annotations=(
        "http://project.example.org/verylong", "mailto:ada@paper.example.org",
    )), [], arxiv_id=None)
    assert annotated and {link.url for link in annotated.links} == {
        "http://project.example.org/verylong", "mailto:ada@paper.example.org",
    }

    wrapped = ground_front_matter(
        {"links": [{"url": "https://project.example.org/verylong", "kind": "project"}]},
        PageOneEvidence(text="Project page: http://project.example.org/very-\nlong"), [], arxiv_id=None,
    )
    assert wrapped and "https://project.example.org/verylong" in {link.url for link in wrapped.links}


def test_explicit_masthead_cleanup_covers_code_org_and_footnote_ref() -> None:
    matter = ground_front_matter({
        "affiliations": [{"id": "openai", "name": "OpenAI"}],
        "links": [{"url": "mailto:ada@paper.example.org", "kind": "email"}],
    }, PageOneEvidence(), [], arxiv_id=None)
    blocks, _, _ = _html(
        '<p>OpenAI<a href="#fn1"><sup>1</sup></a></p>'
        '<p><code>ada@paper.example.org</code></p><h2>Introduction</h2>',
    )
    metadata_blocks = [block for block in blocks if "OpenAI" in block.en_plain or "@" in block.en_plain]
    assert len(metadata_blocks) == 2
    assert all(_metadata_covers(block, matter, allow_markers=True) for block in metadata_blocks)


async def test_visual_audit_uses_next_slot_while_another_page_is_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.sources import visual_audit

    monkeypatch.setattr(visual_audit, "_AUDIT_CONCURRENCY", 2)
    pdf = _make_pdf(tmp_path / "many.pdf", captions=[f"Figure {n}: Trial scores" for n in range(1, 5)])
    blocks, _, _ = _html(f"<h2>Results</h2><p>{BODY}</p>")
    fourth_started = asyncio.Event()
    active = peak = 0

    async def complete(**kwargs):
        nonlocal active, peak
        page = json.loads(kwargs["user_prompt"])["page"]
        active += 1
        peak = max(active, peak)
        try:
            if page == 2:
                await fourth_started.wait()
            elif page == 4:
                fourth_started.set()
            return _result({"visuals": []})
        finally:
            active -= 1

    audited = await asyncio.wait_for(audit_html_visuals(SimpleNamespace(complete=complete), PAPER, blocks, pdf), 5)
    assert audited == (blocks, {}) and fourth_started.is_set() and peak == 2


@pytest.mark.parametrize("count", [5, 13])
def test_visual_audit_table_coverage_uses_rotated_clips_and_partial_overlap(tmp_path: Path, count: int) -> None:
    from collections import Counter

    from backend.sources.visual_audit import (
        _has_complete_table_crop,
        _render_audit_page,
    )

    words = [f"token{n:02d}" for n in range(count)]
    path = tmp_path / "table.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=400, height=600)
        page.set_rotation(90)
        page.insert_text(pymupdf.Point(45, 120) * page.derotation_matrix, " ".join(words[:-1]), rotate=90)
        page.insert_text(pymupdf.Point(45, 220) * page.derotation_matrix, " ".join(words), rotate=90)
        doc.save(path)
    assert _has_complete_table_crop(path, 1, [60, 250, 950, 325], Counter(words))
    assert not _has_complete_table_crop(path, 1, [60, 250, 180, 325], Counter(words))
    pixmap = pymupdf.Pixmap(_render_audit_page(path, 1))
    assert pixmap.width == 1800
