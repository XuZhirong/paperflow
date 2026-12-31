"""Unit, API, and local 2612.35428 verification tests for PDF-anchored visual alignment."""

from __future__ import annotations

import io
import json
import sqlite3
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.config import get_paper_assets_dir, get_paper_dir
from backend.db import Database, render_plain_with_placeholders
from backend.events import EventBus
from backend.main import create_app
from backend.scheduler import JobScheduler
from backend.schemas import (
    AnnotationCreate,
    PaperBlock,
    PaperDetail,
    PlaceholderItem,
    TocItem,
)
from backend.sources import (
    UnsafeArchiveError,
    align_blocks_with_pdf_visuals,
    analyze_pdf_layout_profile,
    extract_blocks_and_quality,
    extract_standalone_tex_figures,
    has_unupgraded_visual_blocks,
    load_layout_hints,
    optimize_layout_with_llm,
)
from backend.sources.pdf_visuals import (
    _classify_visual_block,
    _find_orphan_captions,
    _is_caption_like_block,
    _match_all_captions_in_pdf,
    _PdfTextBlock,
)


def test_legacy_subfigure_preview_keeps_its_main_caption(tmp_path: Path) -> None:
    blocks, _, _ = extract_blocks_and_quality("pap_subfigures", """
      <figure id="S1.F1">
        <figure><svg><rect/></svg><figcaption>(a) Left side</figcaption></figure>
        <figure><svg><rect/></svg><figcaption>(b) Right side</figcaption></figure>
        <figcaption>Figure 1: Overall results.</figcaption>
      </figure>
      <figure id="S1.F2"><svg><rect/></svg></figure>
    """, source_kind="arxiv_html")
    legacy_preview = "(a) Left side (b) Right side Figure 1 : Overall results."
    blocks[0] = blocks[0].model_copy(update={"dom_attrs": {
        **blocks[0].dom_attrs, "caption_text": legacy_preview, "data-caption-preview": legacy_preview,
    }})
    targets = {i: target for i in range(len(blocks)) if (target := _classify_visual_block(blocks, i))}
    assert list(targets) == [0]
    assert targets[0].is_unnumbered
    assert not _find_orphan_captions(blocks, targets)
    aligned, _ = align_blocks_with_pdf_visuals("pap_subfigures", blocks, data_dir=tmp_path, use_yolo=False)
    assert aligned == blocks


@pytest.mark.parametrize(("anchor", "anchor_panel"), [("A2.T8", 1), ("fig:combined", 0)])
def test_composite_tables_split_by_caption_anchor_and_numbered_subfigure_captions_are_not_orphans(
    tmp_path: Path, anchor: str, anchor_panel: int,
) -> None:
    blocks, _, _ = extract_blocks_and_quality("pap_panels", f"""
      <h2>Experiment</h2>
      <p>See <a href="#{anchor}">combined results</a>.</p>
      <figure id="{anchor}" class="ltx_table"><div>
        <figure id="panel-6"><figcaption id="label-6">Table 6: First independent table.</figcaption>
          <table><tr><td>First table cells</td></tr></table>
        </figure>
        <figure id="panel-8"><figcaption id="label-8">Table 8: Final independent table.</figcaption>
          <table><tr><td>Final table cells</td></tr></table>
        </figure>
      </div></figure>
      <figure id="S1.F9"><svg><rect/></svg>
        <figcaption id="label-7">Figure 7: First panel.</figcaption>
        <figcaption id="label-9">Figure 9: Main caption.</figcaption>
      </figure>
    """, source_kind="html_direct")
    out, report = align_blocks_with_pdf_visuals("pap_panels", blocks, data_dir=tmp_path, use_yolo=False)
    visuals = [b for b in out if b.dom_tag == "figure"]
    assert report.total_visuals == len(visuals) == 3
    first, second, main = visuals
    assert visuals[anchor_panel].dom_attrs["id"] == anchor
    assert sum(f'id="{anchor}"' in b.en_html for b in out) == 1
    assert 'id="panel-6"' in first.en_html and 'id="label-6"' in first.en_html
    assert "First table cells" in first.en_html and "Final table cells" not in first.en_html
    assert 'id="label-8"' in second.en_html
    assert 'id="panel-8"' in second.en_html and "Final table cells" in second.en_html
    assert main.dom_attrs["caption_text"] == "Figure 9: Main caption."
    assert 'id="label-7"' in main.en_html and 'id="label-9"' in main.en_html
    subcaption = next(b for b in out if b.kind == "caption" and b.en_plain.startswith("Figure 7:"))
    assert subcaption.dom_attrs["caption_role"] == "subcaption" and subcaption.order_index > main.order_index


def test_flat_numbered_span_tables_split_into_separate_visuals() -> None:
    blocks, _, _ = extract_blocks_and_quality("pap_panels", """
      <figure class="ltx_table" id="T2">
        <figcaption>Table 1: First panel.</figcaption>
        <span class="ltx_tabular" id="first"><span class="ltx_tr"><span class="ltx_td">One</span></span></span>
        <figcaption>Table 2: Second panel.</figcaption>
        <span class="ltx_tabular" id="second"><span class="ltx_tr"><span class="ltx_td">Two</span></span></span>
      </figure>
    """, source_kind="html_direct")
    first, second = [b for b in blocks if b.kind == "passthrough"]
    assert 'id="first"' in first.en_html and 'id="second"' not in first.en_html
    assert 'id="second"' in second.en_html and 'id="T2"' in second.en_html
    assert [b.en_plain for b in blocks if b.kind == "caption"] == ["Table 1: First panel.", "Table 2: Second panel."]


def test_visual_alignment_absorbs_bare_image_and_deduplicates_nonadjacent_numbered_caption(tmp_path: Path) -> None:
    blocks, _, _ = extract_blocks_and_quality("pap_vis", """
      <h2>Results</h2>
      <img id="raw-figure" src="/api/papers/pap_vis/assets/figure.png">
      <figcaption>Figure 1: Primary display.</figcaption>
      <figure id="S1.F1" class="ltx_figure"></figure>
      <p>Intervening material in the section.</p>
      <figcaption>Figure 1: Primary display.</figcaption>
    """, source_kind="html_direct")
    out, report = align_blocks_with_pdf_visuals("pap_vis", blocks, data_dir=tmp_path, use_yolo=False)
    figures = [b for b in out if b.dom_tag == "figure"]
    assert report.total_visuals == len(figures) == 1
    assert figures[0].dom_attrs["id"] == "S1.F1" and 'id="raw-figure"' in figures[0].en_html
    assert "data-missing-visual" not in figures[0].dom_attrs
    assert not any(b.dom_tag == "img" for b in out)
    assert figures[0].order_index < next(b.order_index for b in out if b.kind == "caption")


@pytest.mark.parametrize("same_image", [False, True])
def test_existing_pdf_crop_only_absorbs_a_bare_image_with_the_same_source(tmp_path: Path, same_image: bool) -> None:
    source = "figure.png" if same_image else "unrelated.png"
    blocks, _, _ = extract_blocks_and_quality("pap_vis", f"""
      <h2>Results</h2>
      <img id="bare-image" src="/assets/{source}">
      <figcaption>Figure 2: Experimental display.</figcaption>
      <figure id="S1.F2" class="ltx_figure"><img src="/assets/figure.png"></figure>
    """, source_kind="html_direct")
    _, bare, caption, figure = blocks
    figure.dom_attrs["visual_source"] = "pdf_crop"

    out, _ = align_blocks_with_pdf_visuals("pap_vis", blocks, data_dir=tmp_path, use_yolo=False)

    kept = {b.block_id: b for b in out}
    assert (bare.block_id in kept) is not same_image
    assert ('id="bare-image"' in kept[figure.block_id].en_html) is same_image
    assert kept[figure.block_id].order_index < kept[caption.block_id].order_index


@pytest.mark.parametrize(("tag", "moves"), [("p", False), ("figcaption", True)])
def test_figure_reordering_never_crosses_non_caption_blocks(tmp_path: Path, tag: str, moves: bool) -> None:
    blocks, _, _ = extract_blocks_and_quality("pap_vis", f"""
      <h2>Results</h2>
      <figcaption>Figure 2: Experimental display.</figcaption>
      <{tag}>Additional details about the experiment.</{tag}>
      <figure id="S1.F2" class="ltx_figure"><img src="/assets/figure.png">
        <figcaption>Figure 2: Experimental display.</figcaption>
      </figure>
    """, source_kind="html_direct")
    # Keep just the caption that appears ahead of the visual, retaining the visual's explicit preview.
    blocks = blocks[:-1]
    _, caption, middle, figure = blocks
    out, _ = align_blocks_with_pdf_visuals("pap_vis", blocks, data_dir=tmp_path, use_yolo=False)
    expected = [figure, caption, middle] if moves else [caption, middle, figure]
    assert [b.block_id for b in out[1:]] == [b.block_id for b in expected]


def test_pdf_caption_matching_prefers_exact_and_falls_back_only_to_unambiguous_same_kind() -> None:
    blocks, _, _ = extract_blocks_and_quality("pap_drift", """
      <figure><rect/><figcaption>Figure 3: Exact numbered calibration response across sensors.</figcaption></figure>
      <figure><rect/><figcaption>Figure 8: Drifted validation response across platforms.</figcaption></figure>
      <figure><rect/><figcaption>Figure 9: Repeated ambiguous caption about response speed.</figcaption></figure>
    """, source_kind="html_direct")
    targets = [t for i in range(len(blocks)) if (t := _classify_visual_block(blocks, i))]
    texts = [
        "(a) Control group (b) A report Figure 3: Exact numbered calibration response across sensors.",
        "Figure 6 Drifted validation response across platforms.",
        "Table 8: Drifted validation response across platforms.",
        "Figure 10: Repeated ambiguous caption about response speed.",
        "Figure 11: Repeated ambiguous caption about response speed.",
    ]
    pages = {i + 1: [_PdfTextBlock(0, pymupdf.Rect(72, 72, 500, 90), text, 1, 10, False)] for i, text in enumerate(texts)}
    matched = _match_all_captions_in_pdf(targets, pages)
    assert [matched[t.block_index].page_no if t.block_index in matched else None for t in targets] == [1, 2, None]


@pytest.mark.parametrize("head", ["Table B4", "TableB4"])
def test_numbered_caption_matches_identical_opening_without_delimiter(head: str) -> None:
    body = "With longer training the optimum changes across all evaluated settings."
    blocks, _, _ = extract_blocks_and_quality("pap_fixture", f"""
      <figure class="ltx_table"><figcaption>Table B4: {body}</figcaption>
        <table><tr><td>Data</td></tr></table>
      </figure>
    """, source_kind="html_direct")
    targets = [t for i in range(len(blocks)) if (t := _classify_visual_block(blocks, i))]
    def row(text: str) -> _PdfTextBlock:
        return _PdfTextBlock(0, pymupdf.Rect(72, 72, 500, 90), text, 1, 10, False)

    assert not _match_all_captions_in_pdf(
        targets, {1: [row("Table B4 demonstrates that training changes the optimum across all settings.")]},
    )
    fused = body.replace("With longer training", "Withlongertraining")
    matched = _match_all_captions_in_pdf(targets, {2: [row(f"{head} {fused}")]})
    assert matched[targets[0].block_index].page_no == 2


@pytest.mark.parametrize(("text", "caption"), [
    ("Figure 2 (a) shows the trend discussed in the text.", False),
    ("Figure 2 (a) clearly shows the trend.", False),
    ("Table 1, we report the results.", False),
    ("Table 1 , we report the results.", False),
    ("Figure 2 (a): Shows the measured trend.", True),
    ("Figure 2: (a) Left, (b) Right.", True),
    ("Table 1 Benchmark results.", True),
])
def test_pdf_caption_detection_distinguishes_prose_references(text: str, caption: bool) -> None:
    block = _PdfTextBlock(0, pymupdf.Rect(72, 72, 500, 90), text, 1, 10, False)
    assert _is_caption_like_block(block) is caption

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_tar_gz(path: Path, members: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return path


def _make_raster_png(width: int, height: int, rgb: tuple[int, int, int] = (40, 110, 210)) -> bytes:
    arr = np.full((height, width, 3), 255, dtype=np.uint8)
    arr[10 : height - 10, 10 : width - 10] = rgb
    pix = pymupdf.Pixmap(pymupdf.csRGB, width, height, np.ascontiguousarray(arr).tobytes(), False)
    return pix.tobytes("png")


def _make_standalone_figure_pdf_bytes(label: str = "Standalone Vector Diagram") -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=320, height=180)
    page.draw_rect(pymupdf.Rect(30, 30, 290, 150), color=(0.1, 0.3, 0.7), fill=(0.9, 0.95, 1.0), width=2)
    page.insert_text((70, 95), label, fontsize=14, color=(0.05, 0.1, 0.3))
    raw = doc.tobytes()
    doc.close()
    return raw


def _make_synthetic_paper_pdf(path: Path) -> Path:
    """Build a multi-page synthetic academic PDF testing:
    - Page 1: Left-margin vertical arXiv watermark, Figure 1 (above caption), inline prose citation
      ("Figure 1 shows..."), body prose, and Figure 2 (above caption) on the same page.
    - Page 2: Table 1 (caption above + booktabs rules + rows + table footnote underneath),
      followed by a section heading and body paragraph.
    - Page 3: Blank white space above Figure 3 caption (to test degenerate crop rejection).
    """
    doc = pymupdf.open()

    # --- Page 1: Multi-figure page + side-margin arXiv watermark + prose citation ---
    p1 = doc.new_page(width=612, height=792)
    # Left-margin vertical arXiv watermark (rotated 90 degrees)
    p1.insert_text(
        (28, 540),
        "arXiv:2612.99999v1 [cs.LG] 24 Dec 2026",
        fontsize=12,
        rotate=90,
        color=(0.5, 0.5, 0.5),
    )
    # Figure 1 vector diagram (y = 70..200)
    p1.draw_rect(pymupdf.Rect(110, 75, 500, 195), color=(0.1, 0.4, 0.8), fill=(0.92, 0.96, 1.0), width=1.5)
    p1.draw_line((160, 135), (440, 135), color=(0.1, 0.2, 0.5), width=2.0)
    p1.insert_text((185, 125), "Prefill Engine -> KV Transfer -> Decode Engine", fontsize=10)
    # Figure 1 caption (y = 212..236)
    p1.insert_textbox(
        pymupdf.Rect(108, 212, 504, 245),
        "Figure 1: Disaggregated serving architecture with asynchronous KV routing.",
        fontsize=9,
    )
    # Inline prose paragraph citing Figure 1 & Figure 2 (MUST NOT be matched as a caption!)
    p1.insert_textbox(
        pymupdf.Rect(108, 262, 504, 345),
        "Figure 1 shows the disaggregated serving layout used across our clusters. "
        "We compare baseline scheduling against sticky session routing across twenty four GPUs. "
        "The experimental setup ensures that every turn reuses cached prefixes without redundant prefill work.",
        fontsize=10,
    )
    p1.insert_textbox(
        pymupdf.Rect(108, 355, 504, 415),
        "Figure 2 illustrates throughput scaling under heavy multi-turn agent workloads. "
        "As concurrency increases, our router maintains low tail latency while keeping memory utilization bounded.",
        fontsize=10,
    )
    # Figure 2 vector diagram (y = 435..565)
    p1.draw_rect(pymupdf.Rect(120, 440, 490, 560), color=(0.8, 0.3, 0.1), fill=(1.0, 0.95, 0.92), width=1.5)
    p1.draw_circle((220, 500), 28, color=(0.8, 0.3, 0.1), fill=(0.95, 0.75, 0.65))
    p1.draw_circle((390, 500), 28, color=(0.1, 0.5, 0.3), fill=(0.75, 0.92, 0.82))
    p1.insert_text((195, 504), "Router", fontsize=9)
    p1.insert_text((365, 504), "Worker", fontsize=9)
    # Figure 2 caption (y = 578..605)
    p1.insert_textbox(
        pymupdf.Rect(108, 578, 504, 610),
        "Figure 2: Multi-turn rollout throughput scaling across worker pools.",
        fontsize=9,
    )

    # --- Page 2: Table 1 with footnote + following heading/body ---
    p2 = doc.new_page(width=612, height=792)
    p2.insert_textbox(
        pymupdf.Rect(108, 72, 504, 102),
        "Table 1: Inference ablation results across serving optimizations on 24 B200 GPUs.",
        fontsize=9,
    )
    # Booktabs rules
    p2.draw_line((108, 108), (504, 108), color=(0, 0, 0), width=1.0)
    p2.insert_text((112, 124), "Configuration", fontsize=9)
    p2.insert_text((280, 124), "Sessions", fontsize=9)
    p2.insert_text((360, 124), "Tok/s/GPU", fontsize=9)
    p2.insert_text((445, 124), "p90 (s)", fontsize=9)
    p2.draw_line((108, 132), (504, 132), color=(0, 0, 0), width=0.6)
    p2.insert_text((112, 148), "vLLM P/D baseline*", fontsize=9)
    p2.insert_text((290, 148), "400", fontsize=9)
    p2.insert_text((370, 148), "462", fontsize=9)
    p2.insert_text((450, 148), "10.9", fontsize=9)
    p2.insert_text((112, 166), "+ bidirectional KV transfer", fontsize=9)
    p2.insert_text((286, 166), "1,300", fontsize=9)
    p2.insert_text((370, 166), "1,561", fontsize=9)
    p2.insert_text((452, 166), "9.4", fontsize=9)
    p2.draw_line((108, 176), (504, 176), color=(0, 0, 0), width=1.0)
    # Table footnote right underneath (gap ~6pt)
    p2.insert_textbox(
        pymupdf.Rect(108, 182, 504, 212),
        "*vLLM P/D baseline sustains 400 sessions before prefill queueing saturates prefix cache.",
        fontsize=8,
    )
    # Following section heading and prose paragraph (must NOT bleed into Table 1!)
    p2.insert_text((108, 250), "2.2 Trainer Architecture", fontsize=11)
    p2.insert_textbox(
        pymupdf.Rect(108, 265, 504, 330),
        "The trainer consumes batches of completed rollouts asynchronously from the orchestrator. "
        "All weights are broadcast over high-bandwidth interconnects once each optimizer step finishes.",
        fontsize=10,
    )

    # --- Page 3: Degenerate blank figure above Figure 3 caption ---
    p3 = doc.new_page(width=612, height=792)
    p3.insert_textbox(
        pymupdf.Rect(108, 420, 504, 450),
        "Figure 3: Intentionally blank empty placeholder region for sanity test.",
        fontsize=9,
    )

    doc.save(path)
    doc.close()
    return path


def _make_figure_block(
    paper_id: str,
    block_id: str,
    order_index: int,
    dom_id: str,
    caption: str,
    plain: str = "diagram text",
) -> PaperBlock:
    return PaperBlock(
        paper_id=paper_id,
        block_id=block_id,
        order_index=order_index,
        kind="passthrough",
        translatable=False,
        span_full_width=True,
        dom_tag="figure",
        dom_attrs={
            "id": dom_id,
            "class": "ltx_figure",
            "caption_text": caption,
            "data-caption-preview": caption,
        },
        en_html=f'<figure id="{dom_id}" class="ltx_figure" data-caption-preview="{caption}"><svg></svg></figure>',
        en_text="",
        en_plain=plain,
        status="skipped",
    )


def _make_table_block(
    paper_id: str,
    block_id: str,
    order_index: int,
    dom_id: str,
    caption: str,
    plain: str,
) -> PaperBlock:
    return PaperBlock(
        paper_id=paper_id,
        block_id=block_id,
        order_index=order_index,
        kind="passthrough",
        translatable=False,
        span_full_width=True,
        dom_tag="figure",
        dom_attrs={
            "id": dom_id,
            "class": "ltx_table",
            "caption_text": caption,
            "data-caption-preview": caption,
        },
        en_html=f'<figure id="{dom_id}" class="ltx_table" data-caption-preview="{caption}"><table class="ltx_tabular"><tr><td>cell</td></tr></table></figure>',
        en_text="",
        en_plain=plain,
        status="skipped",
    )


@pytest.mark.parametrize("representation", ["figure", "span", "paragraph", "blockquote", "list_item"])
def test_pdf_crop_upgrades_span_table_in_place(tmp_path: Path, representation: str) -> None:
    paper_id = "fixture"
    pdf = _make_synthetic_paper_pdf(tmp_path / "origin.pdf")
    caption = "Table 1: Inference ablation results across serving optimizations on 24 B200 GPUs."
    grid = (
        '<span id="grid" class="ltx_tabular"><span class="ltx_tr"><span id="cell" class="ltx_td">'
        'Configuration <table><tr><td>Nested layout</td></tr></table></span></span></span>'
    )
    block = _make_table_block(paper_id, "table", 0, "T1", caption, "Configuration Sessions")
    if representation == "figure":
        block.en_html = f'<figure class="ltx_table" id="T1">{grid}</figure>'
    else:
        block.en_html = grid
        block.dom_tag = representation if representation == "span" else "p"
        block.dom_attrs = {"caption_text": caption, "text_visual_kind": "table"}
    if representation in {"paragraph", "blockquote", "list_item"}:
        block.dom_attrs["empty_visual"] = "true"
        block.kind = representation
        block.translatable = True
        block.status = "polished"
        block.en_text = "Configuration"
        block.draft_zh = block.polished_zh = "配置"
        block.draft_zh_html = block.polished_zh_html = "<p>配置</p>"
    assert has_unupgraded_visual_blocks([block])
    blocks, report = align_blocks_with_pdf_visuals(
        paper_id, [block], pdf_path=pdf, data_dir=tmp_path, use_yolo=False,
    )
    assert report.pdf_crop_count == 1, report.details
    cropped, = blocks
    assert cropped.block_id == block.block_id
    assert cropped.dom_attrs["id"] == ("T1" if representation == "figure" else "grid")
    assert cropped.kind == "passthrough" and not cropped.translatable and cropped.status == "skipped"
    assert "empty_visual" not in cropped.dom_attrs
    assert cropped.en_text == "" and cropped.draft_zh is cropped.polished_zh is None
    assert cropped.draft_zh_html is cropped.polished_zh_html is None
    assert 'id="cell"' in cropped.en_html and 'id="grid"' in cropped.en_html
    assert "ltx_tabular" not in cropped.en_html
    assert (get_paper_assets_dir(paper_id, data_dir=tmp_path) / cropped.dom_attrs["visual_asset"]).is_file()
    assert not has_unupgraded_visual_blocks(blocks, paper_id=paper_id, data_dir=tmp_path)


def test_pdf_visuals_keep_parallel_figure_and_table_in_their_own_columns(tmp_path: Path) -> None:
    pdf_path = tmp_path / "minipages.pdf"
    figure_caption = "Figure 1: Calibration responses for the three sensors in the validation study."
    table_caption = "Table 1: Measurements from the companion assay."
    figure_ink = pymupdf.Rect(50, 65, 251, 175)
    table_ink = pymupdf.Rect(270, 125, 448, 215)
    with pymupdf.open() as doc:
        page = doc.new_page(width=520, height=400)
        page.draw_rect(figure_ink)
        page.insert_textbox(pymupdf.Rect(50, 181, 253, 226), figure_caption, fontsize=9)
        page.insert_textbox(pymupdf.Rect(270, 65, 449, 115), table_caption, fontsize=9)
        for y in (table_ink.y0, 150, table_ink.y1):
            page.draw_line((table_ink.x0, y), (table_ink.x1, y))
        for row, y in enumerate((142, 168, 188, 208), start=1):
            page.insert_text((274, y), f"Measurement {row}                {row / 10:.3f}", fontsize=9)
        page.insert_text((50, 255), "1 Results", fontsize=13, fontname="hebo")
        page.insert_textbox(
            pymupdf.Rect(50, 266, 448, 320),
            "We held the experimental conditions constant across observations to compare the performance "
            "of our sensors with the measurements from the companion assay.",
            fontsize=9,
        )
        doc.save(pdf_path)

    paper_id = "pap_minipages"
    blocks = [
        _make_figure_block(paper_id, "b_0001", 0, "F1", figure_caption),
        _make_table_block(paper_id, "b_0002", 1, "T1", table_caption, "Measurements"),
    ]
    _, report = align_blocks_with_pdf_visuals(paper_id, blocks, pdf_path=pdf_path, data_dir=tmp_path, use_yolo=False)
    assert report.pdf_crop_count == 2
    crops = {detail["label"]: pymupdf.Rect(detail["rect_pt"]) for detail in report.details}
    figure, table = crops["Figure 1"], crops["Table 1"]
    assert figure_ink in figure and table_ink in table
    assert figure.x1 <= table.x0
    assert figure.y1 < 181 and 115 < table.y0 < table_ink.y0


@pytest.mark.parametrize("use_yolo", [False, True])
def test_local_minipages_keep_figure_5_and_table_1_complete(tmp_path: Path, use_yolo: bool) -> None:
    pdf_path = Path(__file__).resolve().parents[1] / "data/papers/pap_1a1dbf8982254ffe/origin.pdf"
    if not pdf_path.is_file():
        pytest.skip("Local minipage PDF fixture is absent")

    paper_id = "pap_minipages"
    blocks = [
        _make_figure_block(
            paper_id, "b_0001", 0, "F5",
            "Figure 5: CLMs perform better than action-based and harness-defined baselines at lower cost "
            "on coding and deep research tasks.",
        ),
        _make_table_block(
            paper_id, "b_0002", 1, "T1",
            "Table 1: CLMs outperform specialized OpenEvolve evolutionary workflows on mathematical optimization problems.",
            "Method Circle packing Heilbronn Min-max min-dist Erdős overlap OE OE-Agent CLM CLM (SA)",
        ),
    ]
    _, report = align_blocks_with_pdf_visuals(paper_id, blocks, pdf_path=pdf_path, data_dir=tmp_path, use_yolo=use_yolo)
    assert report.pdf_crop_count == 2
    assert all(detail["page"] == 7 for detail in report.details)
    crops = {detail["label"]: pymupdf.Rect(detail["rect_pt"]) for detail in report.details}
    figure, table = crops["Figure 5"], crops["Table 1"]
    assert pymupdf.Rect(70.9, 64.9, 334.2, 176.1) in figure
    assert pymupdf.Rect(342.9, 145.1, 540.4, 216.7) in table
    assert 334.2 < table.x0 <= 342.9 and figure.x1 <= table.x0
    assert figure.y1 < 180.7 and table.y0 > 139.7


# ---------------------------------------------------------------------------
# 1. Standalone `.tex` Exact Asset Extraction & Strict Exclusion Criteria
# ---------------------------------------------------------------------------


def test_tex_standalone_figure_extraction_strict_criteria_and_alignment(tmp_path: Path) -> None:
    vec_pdf = _make_standalone_figure_pdf_bytes("Exact Standalone PDF Figure")
    hires_png = _make_raster_png(480, 260, (30, 120, 200))
    lowres_png = _make_raster_png(120, 80, (200, 30, 30))

    main_tex = (
        b"\\documentclass{article}\n"
        b"\\graphicspath{{figs/}}\n"
        b"\\begin{document}\n"
        b"\\begin{figure}[t]\n"
        b"  \\centering\n"
        b"  \\includegraphics[width=\\linewidth]{arch_vec}\n"
        b"  \\caption{Vector system architecture overview.}\n"
        b"  \\label{fig:arch}\n"
        b"\\end{figure}\n"
        b"\\begin{figure}[t]\n"
        b"  \\includegraphics[width=0.9\\linewidth]{raster_hires.png}\n"
        b"  \\caption{High resolution training throughput heatmap.}\n"
        b"  \\label{fig:heat}\n"
        b"\\end{figure}\n"
        b"\\begin{figure}[t]\n"
        b"  \\begin{tikzpicture}\\draw (0,0) -- (1,1);\\end{tikzpicture}\n"
        b"  \\includegraphics{arch_vec.pdf}\n"
        b"  \\caption{Rejected TikZ hybrid figure.}\n"
        b"\\end{figure}\n"
        b"\\begin{figure}[t]\n"
        b"  \\begin{subfigure}{0.45\\linewidth}\\includegraphics{arch_vec.pdf}\\end{subfigure}\n"
        b"  \\caption{Rejected subfigure composite.}\n"
        b"\\end{figure}\n"
        b"\\begin{figure}[t]\n"
        b"  \\includegraphics{arch_vec.pdf}\n"
        b"  \\includegraphics{raster_hires.png}\n"
        b"  \\caption{Rejected multi includegraphics figure.}\n"
        b"\\end{figure}\n"
        b"\\begin{figure}[t]\n"
        b"  \\includegraphics{tiny_icon.png}\n"
        b"  \\caption{Low resolution tiny thumbnail.}\n"
        b"\\end{figure}\n"
        b"\\end{document}\n"
    )

    tar_path = _make_tar_gz(
        tmp_path / "source.tar.gz",
        {
            "main.tex": main_tex,
            "figs/arch_vec.pdf": vec_pdf,
            "figs/raster_hires.png": hires_png,
            "figs/tiny_icon.png": lowres_png,
        },
    )

    extracted = extract_standalone_tex_figures(tar_path)
    # Only the 3 single-includegraphics non-TikZ non-subfigure figures are extracted by tex_engine
    # (low-res raster size check runs during materialization in pdf_visuals)
    captions = [a.caption_text for a in extracted]
    assert any("Vector system architecture overview" in c for c in captions)
    assert any("High resolution training throughput heatmap" in c for c in captions)
    assert not any("Rejected TikZ" in c for c in captions)
    assert not any("Rejected subfigure" in c for c in captions)
    assert not any("Rejected multi includegraphics" in c for c in captions)

    paper_id = "pap_tex_exact"
    blocks = [
        _make_figure_block(paper_id, "b_0001", 0, "S1.F1", "Figure 1: Vector system architecture overview."),
        _make_figure_block(paper_id, "b_0002", 1, "S1.F2", "Figure 2: High resolution training throughput heatmap."),
        _make_figure_block(paper_id, "b_0003", 2, "S1.F3", "Figure 3: Low resolution tiny thumbnail."),
    ]
    aligned, report = align_blocks_with_pdf_visuals(
        paper_id,
        blocks,
        pdf_path=None,
        tex_archive_path=tar_path,
        data_dir=tmp_path,
    )

    assert report.total_visuals == 3
    assert report.tex_asset_count == 2
    assert report.upgraded_count == 2
    assert report.failed_count == 1  # low-res < 300px rejected and no PDF fallback provided

    # Verify Figure 1 (.pdf rendered to PNG) and Figure 2 (high-res .png reused)
    assert aligned[0].dom_attrs["visual_source"] == "tex_asset"
    assert aligned[0].dom_attrs["visual_label"] == "Figure 1"
    assert 'id="S1.F1"' in aligned[0].en_html
    assert "pf-pdf-visual-figure" in aligned[0].en_html
    assert 'width="' in aligned[0].en_html
    assert (get_paper_assets_dir(paper_id, data_dir=tmp_path) / aligned[0].dom_attrs["visual_asset"]).is_file()

    assert aligned[1].dom_attrs["visual_source"] == "tex_asset"
    assert aligned[1].dom_attrs["visual_label"] == "Figure 2"
    assert (get_paper_assets_dir(paper_id, data_dir=tmp_path) / aligned[1].dom_attrs["visual_asset"]).is_file()

    # Low-res figure stays untouched (original HTML preserved)
    assert aligned[2].en_html == blocks[2].en_html


def test_tex_standalone_figure_zip_slip_blocked(tmp_path: Path) -> None:
    malicious = _make_tar_gz(
        tmp_path / "evil.tar.gz",
        {
            "../escape.png": b"\x89PNG\r\n\x1a\n",
            "main.tex": b"\\documentclass{article}\\begin{document}Hi\\end{document}",
        },
    )
    with pytest.raises(UnsafeArchiveError):
        extract_standalone_tex_figures(malicious)


# ---------------------------------------------------------------------------
# 2. Synthetic PDF Multi-Figure, Watermark, Footnote & Pure-PyMuPDF Fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_yolo", [False, True])
def test_pdf_visual_alignment_multi_figure_watermark_footnote_and_guards(
    tmp_path: Path, use_yolo: bool
) -> None:
    pdf_path = _make_synthetic_paper_pdf(tmp_path / "origin.pdf")
    paper_id = f"pap_synth_{'yolo' if use_yolo else 'pymupdf'}"

    logo_block = PaperBlock(
        paper_id=paper_id,
        block_id="b_0001",
        order_index=0,
        kind="passthrough",
        translatable=False,
        span_full_width=True,
        dom_tag="img",
        dom_attrs={"id": "p1.g1", "class": "ltx_graphics"},
        en_html='<img id="p1.g1" src="/api/papers/x/assets/logo.png" />',
        en_text="",
        en_plain="",
        status="skipped",
    )
    eq_block = PaperBlock(
        paper_id=paper_id,
        block_id="b_0002",
        order_index=1,
        kind="passthrough",
        translatable=False,
        span_full_width=True,
        dom_tag="table",
        dom_attrs={"id": "S1.E1", "class": "ltx_equation ltx_eqn_table"},
        en_html='<table id="S1.E1" class="ltx_equation ltx_eqn_table"><tr><td>x=1</td></tr></table>',
        en_text="",
        en_plain="x=1",
        status="skipped",
    )
    fig1 = _make_figure_block(
        paper_id,
        "b_0003",
        2,
        "S1.F1",
        "Figure 1: Disaggregated serving architecture with asynchronous KV routing.",
        plain="Prefill Engine KV Transfer Decode Engine",
    )
    fig2 = _make_figure_block(
        paper_id,
        "b_0004",
        3,
        "S1.F2",
        "Figure 2: Multi-turn rollout throughput scaling across worker pools.",
        plain="Router Worker",
    )
    tbl1 = _make_table_block(
        paper_id,
        "b_0005",
        4,
        "S2.T1",
        "Table 1: Inference ablation results across serving optimizations on 24 B200 GPUs.",
        plain="Configuration Sessions Tok/s/GPU vLLM P/D baseline 400 462 1,300 1,561 *vLLM P/D baseline sustains 400 sessions before prefill queueing saturates prefix cache.",
    )
    blank_fig3 = _make_figure_block(
        paper_id,
        "b_0006",
        5,
        "S3.F3",
        "Figure 3: Intentionally blank empty placeholder region for sanity test.",
        plain="",
    )

    blocks = [logo_block, eq_block, fig1, fig2, tbl1, blank_fig3]
    assert has_unupgraded_visual_blocks(blocks, paper_id=paper_id, data_dir=tmp_path) is True

    aligned, report = align_blocks_with_pdf_visuals(
        paper_id,
        blocks,
        pdf_path=pdf_path,
        data_dir=tmp_path,
        force=True,
        use_yolo=use_yolo,
    )

    assert report.total_visuals == 4
    assert report.pdf_crop_count == 3
    assert report.failed_count == 1  # blank Figure 3 rejected safely

    # Non-targets untouched!
    assert aligned[0].en_html == logo_block.en_html
    assert aligned[1].en_html == eq_block.en_html
    assert aligned[5].en_html == blank_fig3.en_html  # degenerate fallback preserved

    assets_dir = get_paper_assets_dir(paper_id, data_dir=tmp_path)

    # Check Figure 1, Figure 2, Table 1 HTML & metadata contracts
    for blk, expected_id, expected_cls, expected_label, expected_page in (
        (aligned[2], "S1.F1", "ltx_figure pf-pdf-visual pf-pdf-visual-figure", "Figure 1", "1"),
        (aligned[3], "S1.F2", "ltx_figure pf-pdf-visual pf-pdf-visual-figure", "Figure 2", "1"),
        (aligned[4], "S2.T1", "ltx_table pf-pdf-visual pf-pdf-visual-table", "Table 1", "2"),
    ):
        assert blk.dom_attrs["visual_source"] == "pdf_crop"
        assert blk.dom_attrs["visual_label"] == expected_label
        assert blk.dom_attrs["pdf_page"] == expected_page
        assert f'id="{expected_id}"' in blk.en_html
        assert f'class="{expected_cls}"' in blk.en_html
        assert "data-caption-preview=" in blk.en_html
        assert 'class="pf-pdf-crop-img"' in blk.en_html
        assert 'width="' in blk.en_html
        assert "height=" not in blk.en_html
        width_px = int(blk.dom_attrs["visual_width_px"])
        assert 240 <= width_px <= 920
        img_file = assets_dir / blk.dom_attrs["visual_asset"]
        raw = img_file.read_bytes()
        assert img_file.is_file() and img_file.suffix == ".webp"
        assert raw[:4] == b"RIFF" and raw[8:12] == b"WEBP"

    # Verify Table 1 crop actually captured the footnote (y1 >= 190pt) and stopped before heading (y=250)
    tbl_detail = next(d for d in report.details if d["block_id"] == "b_0005")
    rect = tbl_detail["rect_pt"]
    assert rect[1] >= 100.0, f"Table 1 y0 bled into caption: {rect}"
    assert rect[3] >= 190.0, f"Table 1 missed adjacent footnote: {rect}"
    assert rect[3] < 245.0, f"Table 1 bled into following section heading: {rect}"

    # Verify Figure 1 was NOT clipped by the left-margin vertical arXiv watermark (y0 <= 85, y1 <= 212)
    fig1_detail = next(d for d in report.details if d["block_id"] == "b_0003")
    assert fig1_detail["rect_pt"][1] <= 85.0
    assert fig1_detail["rect_pt"][3] <= 212.0


# ---------------------------------------------------------------------------
# 3. REST Endpoint `POST /api/papers/{paper_id}/refresh-visuals` Zero-Loss Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("orphan_figure", [False, True])
def test_refresh_visuals_endpoint_preserves_translations_annotations_and_reading_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    orphan_figure: bool,
) -> None:
    monkeypatch.setenv("PAPERFLOW_DATA_DIR", str(tmp_path))
    app = create_app(data_dir=tmp_path, db_path=tmp_path / "paperflow.db")

    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        boot = client.get("/api/bootstrap").json()
        token = boot["client_token"]
        headers = {"X-PF-Token": token, "Origin": "http://127.0.0.1:8765"}
        db: Database = client.app.state.db

        async def seed() -> str:
            paper = await db.create_paper(
                canonical_key="arxiv:2612.99999",
                input_raw="2612.99999",
                input_kind="arxiv_id",
                title="Refresh Visuals Test Paper",
                arxiv_id="2612.99999",
                active_mode="html",
                available_modes=["html", "pdf_origin"],
            )
            paper_dir = get_paper_dir(paper.id, data_dir=tmp_path)
            paper_dir.mkdir(parents=True, exist_ok=True)
            pdf_file = _make_synthetic_paper_pdf(paper_dir / "origin.pdf")

            await db.update_paper(
                paper.id,
                origin_pdf_path=str(pdf_file),
                reading_status="reading",
                starred=True,
                reading_progress=0.65,
                last_scroll_anchor="b_0001",
            )

            para = PaperBlock(
                paper_id=paper.id,
                block_id="b_0001",
                order_index=0,
                kind="paragraph",
                translatable=True,
                dom_tag="p",
                en_html="<p>Disaggregated serving improves throughput.</p>",
                en_text="Disaggregated serving improves throughput.",
                en_plain="Disaggregated serving improves throughput.",
            )
            fig1 = _make_figure_block(
                paper.id,
                "b_0002",
                1,
                "S1.F1",
                "Figure 1: Disaggregated serving architecture with asynchronous KV routing.",
                plain="Prefill Engine KV Transfer Decode Engine",
            )
            if orphan_figure:
                fig1 = PaperBlock(
                    paper_id=paper.id, block_id=fig1.block_id, order_index=fig1.order_index,
                    kind="caption", dom_tag="figcaption",
                    en_html='<span class="ltx_tag_figure"><span id="S1.F1.3">Figure 1</span>:</span>'
                            ' Disaggregated serving architecture with asynchronous KV routing.',
                    en_text=fig1.dom_attrs["caption_text"], en_plain=fig1.dom_attrs["caption_text"],
                )
            tbl1 = _make_table_block(
                paper.id,
                "b_0003",
                2,
                "S2.T1",
                "Table 1: Inference ablation results across serving optimizations on 24 B200 GPUs.",
                plain="Configuration Sessions Tok/s/GPU vLLM P/D baseline 400 462 *vLLM P/D baseline sustains 400 sessions.",
            )
            await db.replace_paper_blocks(paper.id, [para, fig1, tbl1])
            if orphan_figure:
                await db.update_block_draft(
                    paper.id, fig1.block_id, draft_zh="图 1：系统架构。", draft_zh_html="<p>图 1：系统架构。</p>",
                )
            await db.update_block_draft(
                paper.id,
                "b_0001",
                draft_zh="分离式推理显著提升吞吐量。",
                draft_zh_html="<p>分离式推理显著提升吞吐量。</p>",
            )
            await db.update_block_polished(
                paper.id,
                "b_0001",
                polished_zh="分离式推理架构显著提升了系统吞吐量。",
                polished_zh_html="<p>分离式推理架构显著提升了系统吞吐量。</p>",
                apply_immediately=True,
            )
            await db.create_annotation(
                paper.id,
                AnnotationCreate(
                    block_id="b_0001",
                    target_lang="zh",
                    text_version=2,
                    start_offset=0,
                    end_offset=5,
                    selected_text="分离式推理",
                    color="blue",
                    note_md="保留这条重要笔记",
                ),
            )
            return paper.id

        paper_id = client.portal.call(seed)  # type: ignore[attr-defined]

        # Call refresh-visuals endpoint
        resp = client.post(f"/api/papers/{paper_id}/refresh-visuals", headers=headers)
        assert resp.status_code == 200
        body = resp.json()
        assert body["total_visuals"] == 2
        assert body["upgraded_count"] == 2
        assert body["pdf_crop_count"] == 2
        figure_id = "b_0004" if orphan_figure else "b_0002"
        assert set(body["updated_block_ids"]) == {figure_id, "b_0003"}

        # Inspect full DB-First state snapshot to verify ZERO loss!
        snap = client.get(f"/api/papers/{paper_id}/state").json()
        p_after = snap["paper"]
        assert p_after["reading_status"] == "reading"
        assert p_after["starred"] is True
        assert abs(p_after["reading_progress"] - 0.65) < 1e-6
        assert p_after["last_scroll_anchor"] == "b_0001"
        assert len(snap["annotations"]) == 1
        assert snap["annotations"][0]["note_md"] == "保留这条重要笔记"

        blocks_by_id = {b["block_id"]: b for b in snap["blocks"]}
        # Translation untouched!
        assert blocks_by_id["b_0001"]["draft_zh"] == "分离式推理显著提升吞吐量。"
        assert blocks_by_id["b_0001"]["polished_zh"] == "分离式推理架构显著提升了系统吞吐量。"
        assert blocks_by_id["b_0001"]["active_zh_version"] == "polished"
        if orphan_figure:
            assert list(blocks_by_id) == ["b_0001", "b_0004", "b_0002", "b_0003"]
            assert [block["order_index"] for block in snap["blocks"]] == list(range(4))
            assert blocks_by_id["b_0002"]["draft_zh"] == "图 1：系统架构。"
            assert blocks_by_id[figure_id]["dom_attrs"]["id"] == "S1.F1"

        # Visuals upgraded and assets actually served over HTTP!
        for bid, expected_label in ((figure_id, "Figure 1"), ("b_0003", "Table 1")):
            vb = blocks_by_id[bid]
            assert vb["dom_attrs"]["visual_source"] == "pdf_crop"
            assert vb["dom_attrs"]["visual_label"] == expected_label
            asset_name = vb["dom_attrs"]["visual_asset"]
            asset_resp = client.get(f"/api/papers/{paper_id}/assets/{asset_name}")
            assert asset_resp.status_code == 200
            assert asset_resp.headers["content-type"].startswith("image/webp")
            assert asset_resp.content[:4] == b"RIFF" and asset_resp.content[8:12] == b"WEBP"


# ---------------------------------------------------------------------------
# 4. Local Read-Only Verification Against Real arXiv:2612.35428 (36/36 Visuals)
# ---------------------------------------------------------------------------


def test_local_2612_35428_all_36_visuals_readonly_crop_verification(tmp_path: Path) -> None:
    """Verify 24/24 figures and 12/12 tables on local arXiv:2612.35428 without touching live DB."""
    project_root = Path(__file__).resolve().parent.parent
    live_db = project_root / "data" / "paperflow.db"
    origin_pdf = project_root / "data" / "papers" / "pap_53330299b9824dad" / "origin.pdf"
    tex_tar = project_root / "data" / "papers" / "pap_53330299b9824dad" / "source.tar.gz"
    if not (live_db.is_file() and origin_pdf.is_file()):
        pytest.skip("Local 2612.35428 fixtures not present in data/papers/pap_53330299b9824dad")

    conn = sqlite3.connect(f"file:{live_db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT * FROM paper_blocks
            WHERE paper_id = 'pap_53330299b9824dad'
            ORDER BY order_index ASC
            """
        ).fetchall()
    finally:
        conn.close()

    if not rows:
        pytest.skip("pap_53330299b9824dad blocks not seeded in local paperflow.db")

    blocks = [
        PaperBlock(
            paper_id=r["paper_id"],
            block_id=r["block_id"],
            order_index=r["order_index"],
            section_id=r["section_id"],
            section_title=r["section_title"],
            section_level=r["section_level"],
            kind=r["kind"],
            translatable=bool(r["translatable"]),
            span_full_width=bool(r["span_full_width"]),
            dom_tag=r["dom_tag"],
            dom_attrs=json.loads(r["dom_attrs_json"] or "{}"),
            en_html=r["en_html"],
            en_text=r["en_text"],
            en_plain=r["en_plain"],
            placeholders=[
                PlaceholderItem.model_validate(p)
                for p in json.loads(r["placeholders_json"] or "[]")
            ],
            status=r["status"],
        )
        for r in rows
    ]

    aligned, report = align_blocks_with_pdf_visuals(
        "pap_53330299b9824dad",
        blocks,
        pdf_path=origin_pdf,
        tex_archive_path=tex_tar if tex_tar.is_file() else None,
        data_dir=tmp_path,
        force=True,
        use_yolo=True,
    )

    assert report.total_visuals == 36
    assert report.upgraded_count == 36
    assert report.failed_count == 0

    # Header logo b_0001 MUST NOT be touched
    assert aligned[0].block_id == "b_0001"
    assert aligned[0].en_html == blocks[0].en_html

    details_by_label: dict[str, dict[str, Any]] = {d["label"]: d for d in report.details}
    # Figure 1 must include full 3-panel plot (not clipped by arXiv watermark)
    fig1_rect = details_by_label["Figure 1"]["rect_pt"]
    assert fig1_rect[1] < 475.0 and fig1_rect[3] > 635.0
    # Figure 4 & Figure 5 on p.5 cleanly separated
    assert details_by_label["Figure 4"]["page"] == 5
    assert details_by_label["Figure 5"]["page"] == 5
    assert details_by_label["Figure 4"]["rect_pt"][3] < 225.0
    assert details_by_label["Figure 5"]["rect_pt"][1] > 460.0
    # Table 1 on p.8 includes footnote underneath (y1 > 225pt)
    assert details_by_label["Table 1"]["page"] == 8
    assert details_by_label["Table 1"]["rect_pt"][3] > 225.0
    # Figure 20 on p.41 includes BOTH (a) label (y0 < 76pt) and (b) lower panel (y1 > 320pt)
    assert details_by_label["Figure 20"]["page"] == 41
    assert details_by_label["Figure 20"]["rect_pt"][1] < 76.0
    assert details_by_label["Figure 20"]["rect_pt"][3] > 320.0
    # Figures 17, 18, 19 on p.39 all cleanly separated
    assert details_by_label["Figure 17"]["rect_pt"][3] < details_by_label["Figure 18"]["rect_pt"][1]
    assert details_by_label["Figure 18"]["rect_pt"][3] < details_by_label["Figure 19"]["rect_pt"][1]


# ---------------------------------------------------------------------------
# 5. Placeholder Summary Preservation in TOC/Meta/FTS & Auto-Apply Polish
# ---------------------------------------------------------------------------


async def test_placeholder_summary_preserved_in_toc_meta_and_fts(tmp_path: Path) -> None:
    ph = PlaceholderItem(
        id="0",
        kind="link",
        raw_html='<a href="https://github.com/PrimeIntellect-ai/prime-rl">prime-rl</a>',
        summary="prime-rl",
    )
    assert render_plain_with_placeholders("2.1 训练与评估 (<ph id=\"0\"/>)", [ph]) == "2.1 训练与评估 (prime-rl)"
    assert render_plain_with_placeholders("2.1 训练与评估（<ph id=\"0\"/>）", [ph]) == "2.1 训练与评估（prime-rl）"

    db = Database(tmp_path / "toc_ph.db")
    await db.init_db()
    try:
        paper = await db.create_paper(
            canonical_key="arxiv:2612.88888",
            input_raw="2612.88888",
            input_kind="arxiv_id",
            title="Prime RL Paper",
            arxiv_id="2612.88888",
        )
        await db.update_paper(
            paper.id,
            toc=[
                TocItem(
                    section_id="S2.SS1",
                    title_en="2.1 Training and Evaluation (prime-rl)",
                    title_zh="2.1 训练与评估（）",  # stale stripped legacy title
                    level=2,
                    first_block_id="b_0026",
                )
            ],
        )
        heading_blk = PaperBlock(
            paper_id=paper.id,
            block_id="b_0026",
            order_index=0,
            section_id="S2.SS1",
            section_title="2.1 Training and Evaluation (prime-rl)",
            section_level=2,
            kind="heading",
            translatable=True,
            dom_tag="h3",
            en_html='2.1 Training and Evaluation (<a href="https://github.com/PrimeIntellect-ai/prime-rl">prime-rl</a>)',
            en_text='2.1 Training and Evaluation (<ph id="0"/>)',
            en_plain="2.1 Training and Evaluation (prime-rl)",
            placeholders=[ph],
        )
        await db.replace_paper_blocks(paper.id, [heading_blk])
        await db.update_block_draft(
            paper.id,
            "b_0026",
            draft_zh='2.1 训练与评估 (<ph id="0"/>)',
            draft_zh_html='2.1 训练与评估 (<a href="https://github.com/PrimeIntellect-ai/prime-rl">prime-rl</a>)',
        )
        await db.update_block_polished(
            paper.id,
            "b_0026",
            polished_zh='2.1 训练与评估 (<ph id="0"/>)',
            polished_zh_html='2.1 训练与评估 (<a href="https://github.com/PrimeIntellect-ai/prime-rl">prime-rl</a>)',
            apply_immediately=False,
        )

        # Verify pipeline._sync_paper_toc_and_meta fixes TOC cleanly
        from backend.translator import TranslationPipeline

        pipeline = TranslationPipeline(db=db, llm=None)  # type: ignore[arg-type]
        await pipeline._sync_paper_toc_and_meta(paper.id)
        p_after_draft = await db.get_paper(paper.id)
        assert p_after_draft is not None
        assert p_after_draft.toc[0].title_zh == "2.1 训练与评估 (prime-rl)"

        # Verify apply_polished_blocks ALSO preserves placeholder summary in TOC & FTS
        applied = await db.apply_polished_blocks(paper.id)
        assert applied == 1
        p_after_polish = await db.get_paper(paper.id)
        assert p_after_polish is not None
        assert p_after_polish.toc[0].title_zh == "2.1 训练与评估 (prime-rl)"

        # Verify FTS zh search finds "prime-rl" inside translated heading
        srch = await db.search("prime-rl", paper_id=paper.id)
        assert any(h.field == "zh" and h.block_id == "b_0026" for h in srch.hits)
    finally:
        await db.close()


async def test_scheduler_auto_applies_polished_translations_after_stage4(tmp_path: Path) -> None:
    db = Database(tmp_path / "auto_polish.db")
    await db.init_db()
    bus = EventBus()

    class _StubPipeline:
        async def run_polish_html(
            self,
            paper_id: str,
            *,
            job_id: str | None = None,
            cancel_event: Any = None,
        ) -> dict[str, int]:
            await db.update_block_polished(
                paper_id,
                "b_0001",
                polished_zh="自动生效的终审润色译文。",
                polished_zh_html="<p>自动生效的终审润色译文。</p>",
                apply_immediately=False,
            )
            return {"total": 1, "polished": 1, "kept_draft": 0, "skipped": 0}

    try:
        paper = await db.create_paper(
            canonical_key="arxiv:2612.77777",
            input_raw="2612.77777",
            input_kind="arxiv_id",
            title="Auto Polish Paper",
            arxiv_id="2612.77777",
        )
        await db.replace_paper_blocks(
            paper.id,
            [
                PaperBlock(
                    paper_id=paper.id,
                    block_id="b_0001",
                    order_index=0,
                    kind="paragraph",
                    translatable=True,
                    en_html="<p>Polished translations apply automatically.</p>",
                    en_text="Polished translations apply automatically.",
                    en_plain="Polished translations apply automatically.",
                )
            ],
        )
        await db.update_block_draft(
            paper.id,
            "b_0001",
            draft_zh="初译文本。",
            draft_zh_html="<p>初译文本。</p>",
        )
        job = await db.create_job(paper.id, job_type="polish_only")

        scheduler = JobScheduler(
            db=db,
            event_bus=bus,
            pipeline=_StubPipeline(),
            babel_runner=None,
            data_dir=tmp_path,
        )

        import asyncio

        seen_events: list[tuple[str, dict[str, Any]]] = []
        async with bus.subscribe(paper.id) as queue:
            await scheduler._run_polish_only(paper, job.id, asyncio.Event())
            while not queue.empty():
                evt = queue.get_nowait()
                seen_events.append((evt.event, evt.data))

        blk = await db.get_block(paper.id, "b_0001")
        assert blk is not None
        assert blk.active_zh_version == "polished"
        assert blk.active_zh_text() == "自动生效的终审润色译文。"

        p_final = await db.get_paper(paper.id)
        assert p_final is not None
        assert p_final.polish_ready is True
        assert p_final.polish_applied is True

        event_names = [e[0] for e in seen_events]
        assert "polish_ready" in event_names and "paper_ready" in event_names
        assert event_names.index("polish_ready") < event_names.index("paper_ready")
        polish_evt = next(d for name, d in seen_events if name == "polish_ready")
        assert polish_evt.get("auto_applied") is True
    finally:
        await db.close()


async def test_paper_summary_and_detail_expose_active_job_progress(tmp_path: Path) -> None:
    db = Database(tmp_path / "job_progress.db")
    await db.init_db()
    try:
        paper = await db.create_paper(
            canonical_key="arxiv:2612.66666",
            input_raw="2612.66666",
            input_kind="arxiv_id",
            title="Job Progress Sync Paper",
            arxiv_id="2612.66666",
        )
        assert paper.job_progress is None

        job = await db.create_job(paper.id, job_type="fallback_babeldoc")
        await db.update_job(job.id, status="running", progress=0.75)

        detail = await db.get_paper(paper.id)
        assert detail is not None and detail.job_progress == pytest.approx(0.75)

        listed = await db.list_papers()
        assert len(listed) == 1 and listed[0].job_progress == pytest.approx(0.75)

        await db.update_job(job.id, status="completed", progress=1.0)
        detail_done = await db.get_paper(paper.id)
        assert detail_done is not None and detail_done.job_progress is None
        listed_done = await db.list_papers()
        assert listed_done[0].job_progress is None
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. PDF-Aligned Layout Profile, LLM Dynamic Layout Enricher & Layout Routes
# ---------------------------------------------------------------------------


def test_pdf_layout_profile_detection_on_local_2612_35428() -> None:
    """Verify deterministic PDF masthead & DOM role detection on local 2612.35428 (read-only)."""
    project_root = Path(__file__).resolve().parent.parent
    live_db = project_root / "data" / "paperflow.db"
    origin_pdf = project_root / "data" / "papers" / "pap_53330299b9824dad" / "origin.pdf"
    if not (live_db.is_file() and origin_pdf.is_file()):
        pytest.skip("Local 2612.35428 fixtures not present")

    conn = sqlite3.connect(f"file:{live_db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT * FROM paper_blocks
            WHERE paper_id = 'pap_53330299b9824dad'
            ORDER BY order_index ASC
            """
        ).fetchall()
    finally:
        conn.close()

    if not rows:
        pytest.skip("pap_53330299b9824dad blocks not seeded")

    blocks = [
        PaperBlock(
            paper_id=r["paper_id"],
            block_id=r["block_id"],
            order_index=r["order_index"],
            section_id=r["section_id"],
            section_title=r["section_title"],
            section_level=r["section_level"],
            kind=r["kind"],
            translatable=bool(r["translatable"]),
            span_full_width=bool(r["span_full_width"]),
            dom_tag=r["dom_tag"],
            dom_attrs=json.loads(r["dom_attrs_json"] or "{}"),
            en_html=r["en_html"],
            en_text=r["en_text"],
            en_plain=r["en_plain"],
            status=r["status"],
        )
        for r in rows
    ]

    profile = analyze_pdf_layout_profile(origin_pdf, blocks)
    assert profile.paper_id == "pap_53330299b9824dad"
    assert profile.masthead_style == "centered_academic"
    assert profile.has_title_rules is True
    assert profile.column_count == 1
    assert profile.body_font_family == "serif"
    assert profile.llm_enriched is False

    assert profile.block_roles.get("b_0001") == "masthead_emblem"
    assert profile.block_roles.get("b_0002") == "masthead_title"
    if any(b.block_id == "b_0003" for b in blocks):
        assert profile.block_roles.get("b_0003") == "masthead_authors"
    assert profile.block_roles.get("b_0040") == "runin_heading"
    assert profile.block_roles.get("b_0318") == "bibliography"
    assert profile.block_roles.get("b_0319") == "appendix_divider"
    # Only the first appendix heading should carry appendix_divider
    divider_ids = [bid for bid, role in profile.block_roles.items() if role == "appendix_divider"]
    assert divider_ids == ["b_0319"]


async def test_optimize_layout_with_llm_validation_and_fallback(tmp_path: Path) -> None:
    paper_id = "pap_layout_llm"
    db = Database(tmp_path / "layout_llm.db")
    await db.init_db()
    try:
        paper = await db.create_paper(
            paper_id=paper_id,
            canonical_key="arxiv:2612.55555",
            input_raw="2612.55555",
            input_kind="arxiv_id",
            title="Editorial Layout Paper",
            authors=["Alice Smith"],
            abstract_en="We introduce a high-throughput serving engine.",
        )
        blocks = [
            PaperBlock(
                paper_id=paper_id,
                block_id="b_0001",
                order_index=0,
                kind="title",
                translatable=True,
                dom_tag="h1",
                dom_attrs={"class": "ltx_title ltx_title_document"},
                en_html="Editorial Layout Paper",
                en_text="Editorial Layout Paper",
                en_plain="Editorial Layout Paper",
            ),
            *[
                PaperBlock(
                    paper_id=paper_id,
                    block_id=f"b_{i:04d}",
                    order_index=i - 1,
                    kind="paragraph",
                    translatable=True,
                    section_title="Method" if i < 9 else "Acknowledgments",
                    en_html=f"<p>Paragraph {i} technical content.</p>",
                    en_text=f"Paragraph {i} technical content.",
                    en_plain=f"Paragraph {i} technical content.",
                )
                for i in range(2, 11)
            ],
        ]
        pdf_profile = analyze_pdf_layout_profile(None, blocks, paper_id=paper_id)

        class _MockLayoutLLM:
            async def complete(self, **kwargs: Any) -> tuple[str, str]:
                assert kwargs.get("max_tokens") is None
                assert len(kwargs.get("user_prompt", "")) <= 120_000
                payload = {
                    "masthead_style": "centered_academic",
                    "callouts": [
                        {"block_id": "b_0002", "style": "key_takeaway", "badge": "核心结论"},
                        {"block_id": "b_0003", "style": "contribution", "badge": "核心贡献"},
                        {"block_id": "b_0004", "style": "finding", "badge": "关键发现"},
                        {"block_id": "b_0005", "style": "note", "badge": "工程洞见"},
                        {"block_id": "b_0006", "style": "finding", "badge": "关键发现"},
                        {"block_id": "b_0007", "style": "note", "badge": "工程洞见"},
                        {"block_id": "b_0008", "style": "note", "badge": "工程洞见"},
                        {"block_id": "b_9999", "style": "key_takeaway", "badge": "编造ID"},
                        {"block_id": "b_0001", "style": "key_takeaway", "badge": "标题不可高亮"},
                    ],
                    "compact_block_ids": ["b_0009", "b_0010", "b_0002", "b_8888", "b_0001"],
                    "summary_notes": "居中学术版式，高亮核心结论并弱化致谢段落。",
                }
                return json.dumps(payload, ensure_ascii=False), "mock-layout-llm"

        get_paper_dir(paper_id, data_dir=tmp_path).mkdir(parents=True)
        enriched = await optimize_layout_with_llm(
            paper, blocks, pdf_profile, _MockLayoutLLM(), data_dir=tmp_path
        )
        assert enriched.llm_enriched is True
        assert enriched.model_used == "mock-layout-llm"
        assert [c.block_id for c in enriched.callouts] == ["b_0002", "b_0005", "b_0008"]
        # compact_block_ids filters fabricated b_8888, title b_0001, and callout overlap b_0002
        assert enriched.compact_block_ids == ["b_0009", "b_0010"]

        # Persisted atomically on disk and reloadable
        reloaded = load_layout_hints(paper_id, data_dir=tmp_path)
        assert reloaded is not None and reloaded.llm_enriched is True
        assert reloaded.callouts == enriched.callouts

        # Graceful fallback on LLM error
        class _FailingLLM:
            async def complete(self, **kwargs: Any) -> tuple[str, str]:
                raise RuntimeError("LLM unconfigured")

        fallback = await optimize_layout_with_llm(
            paper, blocks, pdf_profile, _FailingLLM(), data_dir=tmp_path
        )
        assert fallback.llm_enriched is False
        assert fallback.block_roles == pdf_profile.block_roles
    finally:
        await db.close()


def test_layout_get_and_optimize_routes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PAPERFLOW_DATA_DIR", str(tmp_path))
    from backend.translator import LLMClient

    llm_calls = 0

    async def fake_complete(self: Any, **kwargs: Any) -> tuple[str, str]:
        nonlocal llm_calls
        llm_calls += 1
        return (
            json.dumps(
                {
                    "masthead_style": "centered_academic",
                    "callouts": [
                        {"block_id": "b_0004", "style": "key_takeaway", "badge": "核心结论"}
                    ],
                    "compact_block_ids": ["b_0005"],
                    "summary_notes": "标准单栏学术报告排版。",
                },
                ensure_ascii=False,
            ),
            "mock-layout-model",
        )

    monkeypatch.setattr(LLMClient, "complete", fake_complete)

    app = create_app(data_dir=tmp_path, db_path=tmp_path / "layout_api.db")
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        token = client.get("/api/bootstrap").json()["client_token"]
        headers = {"X-PF-Token": token, "Origin": "http://127.0.0.1:8765"}
        db: Database = client.app.state.db

        async def seed() -> str:
            p = await db.create_paper(
                canonical_key="arxiv:2612.44444",
                input_raw="2612.44444",
                input_kind="arxiv_id",
                title="Centered Academic Paper",
                authors=["Alice Smith"],
            )
            paper_dir = get_paper_dir(p.id, data_dir=tmp_path)
            paper_dir.mkdir(parents=True, exist_ok=True)
            pdf_file = paper_dir / "origin.pdf"
            doc = pymupdf.open()
            pg = doc.new_page(width=612, height=792)
            pg.draw_line((108, 118), (504, 118), color=(0, 0, 0), width=1.5)
            pg.insert_text((195, 146), "Centered Academic Paper", fontsize=17)
            pg.draw_line((108, 166), (504, 166), color=(0, 0, 0), width=0.8)
            pg.insert_text((275, 194), "Alice Smith", fontsize=10)
            doc.save(pdf_file)
            doc.close()

            await db.update_paper(p.id, origin_pdf_path=str(pdf_file))
            await db.replace_paper_blocks(
                p.id,
                [
                    PaperBlock(
                        paper_id=p.id,
                        block_id="b_0001",
                        order_index=0,
                        kind="passthrough",
                        translatable=False,
                        dom_tag="img",
                        dom_attrs={"class": "ltx_graphics"},
                        en_html='<img src="/api/papers/x/assets/logo.png" />',
                        en_text="",
                        en_plain="",
                    ),
                    PaperBlock(
                        paper_id=p.id,
                        block_id="b_0002",
                        order_index=1,
                        kind="title",
                        translatable=True,
                        dom_tag="h1",
                        dom_attrs={"class": "ltx_title ltx_title_document"},
                        en_html="Centered Academic Paper",
                        en_text="Centered Academic Paper",
                        en_plain="Centered Academic Paper",
                    ),
                    PaperBlock(
                        paper_id=p.id,
                        block_id="b_0003",
                        order_index=2,
                        kind="heading",
                        translatable=True,
                        section_level=4,
                        dom_tag="h5",
                        dom_attrs={"class": "ltx_title ltx_title_paragraph"},
                        en_html="Key design.",
                        en_text="Key design.",
                        en_plain="Key design.",
                    ),
                    PaperBlock(
                        paper_id=p.id,
                        block_id="b_0004",
                        order_index=3,
                        kind="paragraph",
                        translatable=True,
                        en_html="<p>Our architecture achieves 3.37x throughput improvement.</p>",
                        en_text="Our architecture achieves 3.37x throughput improvement.",
                        en_plain="Our architecture achieves 3.37x throughput improvement.",
                    ),
                    PaperBlock(
                        paper_id=p.id,
                        block_id="b_0005",
                        order_index=4,
                        kind="paragraph",
                        translatable=True,
                        section_title="Acknowledgments",
                        en_html="<p>We thank the compute cluster team for infrastructure support.</p>",
                        en_text="We thank the compute cluster team for infrastructure support.",
                        en_plain="We thank the compute cluster team for infrastructure support.",
                    ),
                ],
            )
            return p.id

        pid = client.portal.call(seed)  # type: ignore[attr-defined]

        # 1. GET /layout returns deterministic PDF profile with ZERO LLM calls
        get1 = client.get(f"/api/papers/{pid}/layout")
        assert get1.status_code == 200
        d1 = get1.json()
        assert llm_calls == 0
        assert d1["masthead_style"] == "centered_academic"
        assert d1["has_title_rules"] is True
        assert d1["block_roles"]["b_0001"] == "masthead_emblem"
        assert d1["block_roles"]["b_0003"] == "runin_heading"
        assert d1["llm_enriched"] is False

        # 2. POST /optimize-layout runs LLM pass and persists layout_hints.json
        post_res = client.post(f"/api/papers/{pid}/optimize-layout", headers=headers)
        assert post_res.status_code == 200
        d2 = post_res.json()
        assert llm_calls == 1
        assert d2["llm_enriched"] is True
        assert d2["callouts"] == [
            {"block_id": "b_0004", "style": "key_takeaway", "badge": "核心结论"}
        ]
        assert d2["compact_block_ids"] == ["b_0005"]

        # 3. Subsequent GET /layout hits cached layout_hints.json without calling LLM
        get2 = client.get(f"/api/papers/{pid}/layout")
        assert get2.status_code == 200
        assert llm_calls == 1
        assert get2.json()["llm_enriched"] is True
        assert get2.json()["callouts"][0]["block_id"] == "b_0004"


# ---------------------------------------------------------------------------
# 7. Codex Audit Regressions: Rules, Descendant Anchors, TeX Options, Roman/S1, Background layout_ready
# ---------------------------------------------------------------------------


def test_zero_thickness_table_rules_preserved_and_nonstandard_numbering(tmp_path: Path) -> None:
    from backend.sources.pdf_visuals import (
        _parse_caption_identity,
        _visible_drawing_rects,
    )

    # Non-standard numbering parsing (Roman numerals uppercase-only, Fig. S1, Fig. A.1)
    assert _parse_caption_identity("Table IV: Summary of ablation results") == (
        "table",
        "IV",
        "Summary of ablation results",
    )
    assert _parse_caption_identity("Fig. S1: Supplementary latency curve") == (
        "figure",
        "S1",
        "Supplementary latency curve",
    )
    assert _parse_caption_identity("Fig. A.1: Appendix routing layout") == (
        "figure",
        "A.1",
        "Appendix routing layout",
    )
    # Lowercase English words like "in" must NOT falsely match Roman numeral [IVXLCDM]+
    assert _parse_caption_identity("Figure in the appendix shows results") is None

    # Zero-thickness horizontal rules (y0 == y1 -> Rect.is_empty == True before expansion)
    pdf_path = tmp_path / "rules_and_roman.pdf"
    doc = pymupdf.open()
    pg = doc.new_page(width=612, height=792)
    pg.insert_textbox(
        pymupdf.Rect(108, 72, 504, 96),
        "Table IV: Throughput comparison across cluster topologies.",
        fontsize=9,
    )
    # Pure horizontal 0-height lines (y0 == y1)
    pg.draw_line((108, 102), (504, 102), color=(0, 0, 0), width=1.0)
    pg.insert_text((112, 118), "Topology   GPUs   Tok/s", fontsize=9)
    pg.draw_line((108, 126), (504, 126), color=(0, 0, 0), width=0.6)
    pg.insert_text((112, 142), "NVLink-8   8      1561", fontsize=9)
    pg.draw_line((108, 152), (504, 152), color=(0, 0, 0), width=1.0)

    # Fig. S1 diagram below
    pg.draw_rect(pymupdf.Rect(120, 260, 480, 360), color=(0.1, 0.3, 0.7), fill=(0.92, 0.96, 1.0), width=1.5)
    pg.insert_text((220, 312), "Supplementary Plot S1", fontsize=11)
    pg.insert_textbox(
        pymupdf.Rect(108, 372, 504, 396),
        "Fig. S1: Supplementary throughput curve under high concurrency.",
        fontsize=9,
    )
    doc.save(pdf_path)

    rects = _visible_drawing_rects(doc[0])
    h_rules = [r for r in rects if r.width >= 300.0 and r.height <= 2.5]
    assert len(h_rules) >= 3, f"Expected 3 zero-thickness horizontal rules preserved, got {len(h_rules)}"
    doc.close()

    paper_id = "pap_roman_s1"
    tbl_blk = PaperBlock(
        paper_id=paper_id,
        block_id="b_0001",
        order_index=0,
        kind="passthrough",
        translatable=False,
        span_full_width=True,
        dom_tag="figure",
        dom_attrs={
            "id": "S4.T4",
            "class": "ltx_table",
            "caption_text": "Table IV: Throughput comparison across cluster topologies.",
            "data-caption-preview": "Table IV: Throughput comparison across cluster topologies.",
        },
        en_html=(
            '<figure id="S4.T4" class="ltx_table">'
            '<table class="ltx_tabular"><tr id="S4.T4.r1"><td id="S4.T4.c1">NVLink-8</td></tr></table>'
            "</figure>"
        ),
        en_text="",
        en_plain="Topology GPUs Tok/s NVLink-8 8 1561",
        status="skipped",
    )
    fig_blk = PaperBlock(
        paper_id=paper_id,
        block_id="b_0002",
        order_index=1,
        kind="passthrough",
        translatable=False,
        span_full_width=True,
        dom_tag="figure",
        dom_attrs={
            "id": "A1.FS1",
            "class": "ltx_figure",
            "caption_text": "Fig. S1: Supplementary throughput curve under high concurrency.",
            "data-caption-preview": "Fig. S1: Supplementary throughput curve under high concurrency.",
        },
        en_html=(
            '<figure id="A1.FS1" class="ltx_figure">'
            '<figure id="A1.FS1.sf1"><svg></svg></figure>'
            '<figure id="A1.FS1.sf2"><svg></svg></figure>'
            "</figure>"
        ),
        en_text="",
        en_plain="Supplementary Plot S1",
        status="skipped",
    )

    aligned, rep = align_blocks_with_pdf_visuals(
        paper_id, [tbl_blk, fig_blk], pdf_path=pdf_path, data_dir=tmp_path, force=True, use_yolo=False
    )
    assert rep.upgraded_count == 2
    assert aligned[0].dom_attrs["visual_label"] == "Table IV"
    assert aligned[1].dom_attrs["visual_label"] == "Figure S1"

    # Descendant anchor spans preserved + ?v=<sha8> cache buster present
    assert '<span id="S4.T4.r1" class="pf-anchor-preserve" aria-hidden="true"></span>' in aligned[0].en_html
    assert '<span id="S4.T4.c1" class="pf-anchor-preserve" aria-hidden="true"></span>' in aligned[0].en_html
    assert '<span id="A1.FS1.sf1" class="pf-anchor-preserve" aria-hidden="true"></span>' in aligned[1].en_html
    assert '<span id="A1.FS1.sf2" class="pf-anchor-preserve" aria-hidden="true"></span>' in aligned[1].en_html
    h0 = aligned[0].dom_attrs["visual_hash"]
    h1 = aligned[1].dom_attrs["visual_hash"]
    assert len(h0) == 8 and f"?v={h0}" in aligned[0].en_html
    assert len(h1) == 8 and f"?v={h1}" in aligned[1].en_html


def test_tex_includegraphics_crop_rotate_multipage_options_routed_to_pdf(tmp_path: Path) -> None:
    vec_pdf = _make_standalone_figure_pdf_bytes("Vector Figure")
    main_tex = (
        b"\\documentclass{article}\n"
        b"\\begin{document}\n"
        b"\\begin{figure}\\includegraphics[trim=10 20 10 20,clip]{v.pdf}\\caption{Trimmed figure.}\\end{figure}\n"
        b"\\begin{figure}\\includegraphics[page=2]{v.pdf}\\caption{Page two figure.}\\end{figure}\n"
        b"\\begin{figure}\\includegraphics[angle=90]{v.pdf}\\caption{Rotated figure.}\\end{figure}\n"
        b"\\begin{figure}\\includegraphics[viewport=0 0 100 100]{v.pdf}\\caption{Viewport figure.}\\end{figure}\n"
        b"\\begin{figure}\\includegraphics[width=0.8\\linewidth]{v.pdf}\\caption{Clean standalone figure.}\\end{figure}\n"
        b"\\end{document}\n"
    )
    tar_path = _make_tar_gz(tmp_path / "opts.tar.gz", {"main.tex": main_tex, "v.pdf": vec_pdf})
    extracted = extract_standalone_tex_figures(tar_path)
    assert len(extracted) == 1
    assert extracted[0].caption_text == "Clean standalone figure."


async def test_scheduler_background_layout_enrichment_nonblocking_and_emits_layout_ready(
    tmp_path: Path,
) -> None:
    import asyncio

    db = Database(tmp_path / "bg_layout.db")
    await db.init_db()
    bus = EventBus()
    gate = asyncio.Event()

    class _SlowLayoutLLM:
        async def complete(self, **kwargs: Any) -> tuple[str, str]:
            await gate.wait()
            return (
                json.dumps(
                    {
                        "masthead_style": "centered_academic",
                        "callouts": [
                            {"block_id": "b_0001", "style": "key_takeaway", "badge": "核心结论"}
                        ],
                        "compact_block_ids": [],
                        "summary_notes": "后台非阻塞精排完成。",
                    },
                    ensure_ascii=False,
                ),
                "mock-slow-layout",
            )

    class _FastPipeline:
        def __init__(self) -> None:
            self.llm = _SlowLayoutLLM()

        async def run_translate_html(self, paper_id: str, **kwargs: Any) -> dict[str, int]:
            await db.update_block_draft(
                paper_id,
                "b_0001",
                draft_zh="分离式推理显著提升吞吐。",
                draft_zh_html="<p>分离式推理显著提升吞吐。</p>",
            )
            return {"total": 1, "translated": 1}

        async def run_polish_html(self, paper_id: str, **kwargs: Any) -> dict[str, int]:
            return {"total": 1, "polished": 0, "kept_draft": 0, "skipped": 0}

    try:
        from backend.schemas import PaperOverview, TranslationBrief

        paper = await db.create_paper(
            canonical_key="arxiv:2612.33333",
            input_raw="2612.33333",
            input_kind="arxiv_id",
            title="Non-blocking Layout Paper",
        )
        await db.update_paper(
            paper.id,
            brief=TranslationBrief(domain="Infra", summary_zh="摘要"),
            overview=PaperOverview(one_line_summary="概览"),
        )
        await db.replace_paper_blocks(
            paper.id,
            [
                PaperBlock(
                    paper_id=paper.id,
                    block_id="b_0001",
                    order_index=0,
                    kind="paragraph",
                    translatable=True,
                    en_html="<p>Disaggregated serving boosts throughput.</p>",
                    en_text="Disaggregated serving boosts throughput.",
                    en_plain="Disaggregated serving boosts throughput.",
                )
            ],
        )
        cache_path = get_paper_dir(paper.id, data_dir=tmp_path) / "layout_hints.json"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({"paper_id": paper.id, "llm_enriched": True}), encoding="utf-8")
        job = await db.create_job(paper.id, job_type="ingest_and_translate")
        scheduler = JobScheduler(
            db=db,
            event_bus=bus,
            pipeline=_FastPipeline(),
            babel_runner=None,
            data_dir=tmp_path,
        )

        async with bus.subscribe(paper.id) as queue:
            # Must finish immediately EVEN THOUGH `_SlowLayoutLLM` is blocked on `gate`!
            await asyncio.wait_for(
                scheduler._run_html_translation_stages(
                    await db.get_paper(paper.id),  # type: ignore[arg-type]
                    job.id,
                    asyncio.Event(),
                    skip_existing_prescan=True,
                ),
                timeout=3.0,
            )
            early_events: list[str] = []
            while not queue.empty():
                early_events.append(queue.get_nowait().event)
            assert "paper_ready" in early_events
            assert "layout_ready" not in early_events
            assert paper.id in scheduler._layout_tasks

            # Now unblock the slow LLM and verify `layout_ready` arrives and persists layout_hints.json
            gate.set()
            evt = await asyncio.wait_for(queue.get(), timeout=3.0)
            assert evt.event == "layout_ready"
            assert evt.data.get("llm_enriched") is True
            assert evt.data.get("callouts_count") == 1

            reloaded = load_layout_hints(paper.id, data_dir=tmp_path)
            assert reloaded is not None and reloaded.llm_enriched is True
            assert reloaded.layout_version == 2
            scheduler._schedule_background_layout_enrichment(paper.id)
            if task := scheduler._layout_tasks.get(paper.id):
                await asyncio.wait_for(task, timeout=3.0)
            assert queue.empty()
            assert load_layout_hints(paper.id, data_dir=tmp_path) == reloaded
        await scheduler.stop()
    finally:
        gate.set()
        await db.close()


# ---------------------------------------------------------------------------
# 8. Generalization Regressions: No-PDF Layout, Dynamic Roles, Chinese/Unnumbered/Thin Visuals
# ---------------------------------------------------------------------------


async def test_layout_enricher_no_pdf_has_title_rules_false_and_llm_dynamic_block_roles(
    tmp_path: Path,
) -> None:
    """No-PDF layout profile defaults `has_title_rules=False`, and LLM can override dynamic `block_roles`."""
    paper_id = "pap_dyn_roles"
    db = Database(tmp_path / "dyn_roles.db")
    await db.init_db()
    try:
        paper = await db.create_paper(
            paper_id=paper_id,
            canonical_key="arxiv:2612.22222",
            input_raw="2612.22222",
            input_kind="arxiv_id",
            title="Dynamic Editorial Roles Paper",
        )
        blocks = [
            PaperBlock(
                paper_id=paper_id,
                block_id="b_0001",
                order_index=0,
                kind="passthrough",
                translatable=False,
                dom_tag="div",
                dom_attrs={"class": "brand-header"},
                en_html='<div class="brand-header"><svg width="40" height="40"><circle cx="20" cy="20" r="18"/></svg></div>',
                en_text="",
                en_plain="",
            ),
            PaperBlock(
                paper_id=paper_id,
                block_id="b_0002",
                order_index=1,
                kind="title",
                translatable=True,
                dom_tag="h1",
                en_html="Dynamic Editorial Roles Paper",
                en_text="Dynamic Editorial Roles Paper",
                en_plain="Dynamic Editorial Roles Paper",
            ),
            PaperBlock(
                paper_id=paper_id,
                block_id="b_0003",
                order_index=2,
                kind="heading",
                section_level=3,
                translatable=True,
                dom_tag="h4",
                en_html="Implementation Notes.",
                en_text="Implementation Notes.",
                en_plain="Implementation Notes.",
            ),
            PaperBlock(
                paper_id=paper_id,
                block_id="b_0004",
                order_index=3,
                kind="paragraph",
                translatable=True,
                en_html="<p>Our serving router reduces p99 latency by 42%.</p>",
                en_text="Our serving router reduces p99 latency by 42%.",
                en_plain="Our serving router reduces p99 latency by 42%.",
            ),
            PaperBlock(
                paper_id=paper_id,
                block_id="b_0005",
                order_index=4,
                kind="heading",
                section_level=1,
                translatable=True,
                dom_tag="h2",
                en_html="Supplementary Material and Extended Proofs",
                en_text="Supplementary Material and Extended Proofs",
                en_plain="Supplementary Material and Extended Proofs",
            ),
        ]

        # 1. No PDF present -> `has_title_rules` MUST be False (not hardcoded True)
        profile = analyze_pdf_layout_profile(None, blocks, paper_id=paper_id)
        assert profile.has_title_rules is False
        assert profile.block_roles.get("b_0002") == "masthead_title"
        assert "b_0005" not in profile.block_roles  # non-regex heading "Supplementary Material"

        class _RoleOverrideLLM:
            async def complete(self, **kwargs: Any) -> tuple[str, str]:
                prompt = kwargs.get("user_prompt", "")
                assert "b_0001" in prompt  # early uncaptioned media exposed to LLM
                return (
                    json.dumps(
                        {
                            "masthead_style": "editorial_left",
                            "block_roles": {
                                "b_0001": "masthead_emblem",
                                "b_0003": "runin_heading",
                                "b_0005": "appendix_divider",
                                "b_0002": "runin_heading",  # protected masthead_title MUST NOT be overwritten
                                "b_9999": "appendix_divider",  # fabricated ID ignored
                                "b_0004": "invalid_role",  # unknown role ignored
                            },
                            "callouts": [
                                {"block_id": "b_0004", "style": "finding", "badge": "关键发现"}
                            ],
                            "compact_block_ids": [],
                            "summary_notes": "动态识别机构徽标、行首小标题与补充材料分界线。",
                        },
                        ensure_ascii=False,
                    ),
                    "mock-role-llm",
                )

        enriched = await optimize_layout_with_llm(
            paper, blocks, profile, _RoleOverrideLLM(), data_dir=tmp_path
        )
        assert enriched.llm_enriched is True
        assert enriched.has_title_rules is False
        assert enriched.masthead_style == "editorial_left"
        assert enriched.block_roles["b_0001"] == "masthead_emblem"
        assert enriched.block_roles["b_0002"] == "masthead_title"
        assert enriched.block_roles["b_0003"] == "runin_heading"
        assert enriched.block_roles["b_0005"] == "appendix_divider"
        assert "b_0004" not in enriched.block_roles
        assert "b_9999" not in enriched.block_roles
    finally:
        await db.close()


@pytest.mark.parametrize(("prose_count", "budget"), [(18, 5), (330, 13), (800, 16)])
async def test_layout_callout_budget_scales_with_prose_and_keeps_middle_sections(
    prose_count: int, budget: int, tmp_path: Path
) -> None:
    paper = PaperDetail(
        id="pap_callouts", canonical_key="arxiv:2609.00011",
        input_kind="arxiv_id", input_raw="2609.00011", title="Latency benchmark",
    )
    blocks = [
        PaperBlock(
            paper_id=paper.id, block_id=f"b_{i:04d}", order_index=i, kind="paragraph",
            section_title=f"Section {i * 5 // prose_count}",
            en_html="<p>Benchmark latency.</p>", en_plain="Benchmark latency. " * 8,
            en_text="Benchmark latency. " * 8,
        )
        for i in range(prose_count)
    ]
    headings = [
        blocks[0].model_copy(update={"block_id": f"h_{i:04d}", "kind": "heading"})
        for i in range(150)
    ]

    class LayoutLLM:
        async def complete(self, *, user_prompt: str, **kwargs: Any) -> tuple[str, str]:
            assert f"最多 {budget} 个" in user_prompt
            assert all(f"Section {i}" in user_prompt for i in range(5))
            return json.dumps({
                "callouts": [{"block_id": headings[0].block_id}]
                + [{"block_id": block.block_id, "style": "note"} for block in blocks],
            }), "mock-layout"

    profile = analyze_pdf_layout_profile(None, blocks, paper_id=paper.id)
    hints = await optimize_layout_with_llm(
        paper, headings + blocks, profile, LayoutLLM(), data_dir=tmp_path
    )
    assert hints.llm_enriched
    assert len(hints.callouts) == budget
    assert all(item.block_id.startswith("b_") and item.badge == "工程洞见" for item in hints.callouts)
    positions = [int(item.block_id[2:]) for item in hints.callouts]
    assert all(b - a >= 3 for a, b in zip(positions, positions[1:]))
    sections = {i * 5 // prose_count for i in positions}
    assert {0, 2, 4} <= sections
    if prose_count > 18:
        assert sections == set(range(5))


def test_pdf_visuals_chinese_captions_unnumbered_captions_and_thin_wide_vector(
    tmp_path: Path,
) -> None:
    """Verify Chinese (图/表) parsing & cropping, unnumbered DOM captions, and thin/wide vector figures."""
    from backend.sources.pdf_visuals import (
        _parse_caption_identity,
        _tokenize_text,
    )

    # 1. Chinese caption parsing & Unicode tokenization
    assert _parse_caption_identity("图 1：异构集群推理系统架构图") == (
        "figure",
        "1",
        "异构集群推理系统架构图",
    )
    assert _parse_caption_identity("表2：不同路由策略在长上下文上的性能对比") == (
        "table",
        "2",
        "不同路由策略在长上下文上的性能对比",
    )
    assert _parse_caption_identity("附图 A.1：扩展消融曲线") == (
        "figure",
        "A.1",
        "扩展消融曲线",
    )
    zh_toks = _tokenize_text("异构集群推理系统架构")
    assert "异构" in zh_toks and "系统" in zh_toks and "架构" in zh_toks
    assert "архитектура" in _tokenize_text("Архитектура модели 2026")
    assert "μέθοδος" in _tokenize_text("Μέθοδος εκπαίδευσης")

    # 2. Build a synthetic PDF with:
    #    - Page 1: Chinese Figure (图 1), Chinese prose citation ("图 1 展示了..."), and Chinese Table (表 2)
    #    - Page 2: Unnumbered figure + unnumbered table matched via DOM captions
    #    - Page 3: Legitimate thin/wide horizontal vector pipeline diagram (460pt x 14pt -> ~42px tall at 3x, aspect ~33:1!)
    pdf_path = tmp_path / "generalized_visuals.pdf"
    doc = pymupdf.open()

    # Page 1: Chinese figure + Chinese table + prose citation trap
    p1 = doc.new_page(width=612, height=792)
    p1.draw_rect(pymupdf.Rect(110, 70, 500, 175), color=(0.1, 0.35, 0.75), fill=(0.92, 0.96, 1.0), width=1.5)
    p1.draw_line((150, 122), (460, 122), color=(0.1, 0.2, 0.5), width=2.0)
    p1.insert_text((210, 115), "Prefill -> KV -> Decode", fontsize=10)
    p1.insert_textbox(
        pymupdf.Rect(108, 190, 504, 218),
        "图 1：异构集群推理系统架构图",
        fontname="china-s",
        fontsize=10,
    )
    # Chinese inline prose citation trap (MUST NOT be matched as caption!)
    p1.insert_textbox(
        pymupdf.Rect(108, 232, 504, 290),
        "图 1 展示了异构集群推理系统架构图在多轮对话下的整体部署方案，我们进一步对比了不同调度器的尾延迟表现与显存开销。",
        fontname="china-s",
        fontsize=10,
    )
    p1.insert_textbox(
        pymupdf.Rect(108, 320, 504, 348),
        "表 2：不同路由策略在长上下文上的性能对比",
        fontname="china-s",
        fontsize=10,
    )
    p1.draw_line((108, 354), (504, 354), color=(0, 0, 0), width=1.0)
    p1.insert_text((116, 370), "Strategy        Tok/s     p90(s)", fontsize=9)
    p1.draw_line((108, 378), (504, 378), color=(0, 0, 0), width=0.6)
    p1.insert_text((116, 394), "Baseline         462      10.9", fontsize=9)
    p1.insert_text((116, 412), "Sticky-KV       1561       9.4", fontsize=9)
    p1.draw_line((108, 422), (504, 422), color=(0, 0, 0), width=1.0)

    # Page 2: Unnumbered figure & unnumbered table
    p2 = doc.new_page(width=612, height=792)
    p2.draw_rect(pymupdf.Rect(120, 80, 490, 190), color=(0.7, 0.25, 0.1), fill=(1.0, 0.95, 0.92), width=1.5)
    p2.draw_circle((220, 135), 24, color=(0.7, 0.25, 0.1), fill=(0.95, 0.78, 0.7))
    p2.draw_circle((390, 135), 24, color=(0.15, 0.55, 0.35), fill=(0.8, 0.94, 0.86))
    p2.insert_textbox(
        pymupdf.Rect(108, 206, 504, 232),
        "Overview of asynchronous rollout scheduling between workers.",
        fontsize=9,
    )
    p2.insert_textbox(
        pymupdf.Rect(108, 310, 504, 336),
        "Latency summary across quantization bitwidths on H200.",
        fontsize=9,
    )
    p2.draw_line((108, 344), (504, 344), color=(0, 0, 0), width=1.0)
    p2.insert_text((116, 360), "Precision     TTFT(ms)    TPOT(ms)", fontsize=9)
    p2.draw_line((108, 368), (504, 368), color=(0, 0, 0), width=0.6)
    p2.insert_text((116, 384), "FP8            42.1         11.3", fontsize=9)
    p2.draw_line((108, 394), (504, 394), color=(0, 0, 0), width=1.0)

    # Page 3: Thin/wide horizontal vector pipeline bar (460pt x 14pt -> 1380px x 42px at 3x, aspect ~33:1)
    p3 = doc.new_page(width=612, height=792)
    p3.draw_rect(pymupdf.Rect(76, 120, 536, 134), color=(0.1, 0.3, 0.7), fill=(0.88, 0.94, 1.0), width=1.2)
    for x_step in (150, 240, 330, 420):
        p3.draw_line((x_step, 120), (x_step, 134), color=(0.1, 0.3, 0.7), width=1.0)
    p3.insert_textbox(
        pymupdf.Rect(76, 150, 536, 176),
        "Figure 9: Compact single-row pipeline timeline legend strip.",
        fontsize=9,
    )

    doc.save(pdf_path)
    doc.close()

    paper_id = "pap_gen_vis"
    zh_fig = _make_figure_block(
        paper_id, "b_0001", 0, "F1", "图 1：异构集群推理系统架构图", plain="Prefill KV Decode"
    )
    zh_tbl = _make_table_block(
        paper_id, "b_0002", 1, "T2", "表 2：不同路由策略在长上下文上的性能对比", plain="Strategy Tok/s Baseline 462 Sticky-KV 1561"
    )
    # Unnumbered figure relying purely on an adjacent DOM caption block (no caption_text attr!)
    unnum_fig = PaperBlock(
        paper_id=paper_id,
        block_id="b_0003",
        order_index=2,
        kind="passthrough",
        translatable=False,
        span_full_width=True,
        dom_tag="figure",
        dom_attrs={"id": "fig-unnum"},
        en_html='<figure id="fig-unnum"><svg></svg></figure>',
        en_text="",
        en_plain="",
        status="skipped",
    )
    unnum_fig_cap = PaperBlock(
        paper_id=paper_id,
        block_id="b_0004",
        order_index=3,
        kind="caption",
        translatable=True,
        dom_tag="figcaption",
        en_html="Overview of asynchronous rollout scheduling between workers.",
        en_text="Overview of asynchronous rollout scheduling between workers.",
        en_plain="Overview of asynchronous rollout scheduling between workers.",
        status="pending",
    )
    unnum_tbl = PaperBlock(
        paper_id=paper_id,
        block_id="b_0005",
        order_index=4,
        kind="passthrough",
        translatable=False,
        span_full_width=True,
        dom_tag="table",
        dom_attrs={
            "id": "tbl-unnum",
            "caption_text": "Latency summary across quantization bitwidths on H200.",
            "data-caption-preview": "Latency summary across quantization bitwidths on H200.",
        },
        en_html='<table id="tbl-unnum"><tr><td>FP8</td><td>42.1</td></tr></table>',
        en_text="",
        en_plain="Precision TTFT TPOT FP8 42.1 11.3",
        status="skipped",
    )
    thin_fig = _make_figure_block(
        paper_id,
        "b_0006",
        5,
        "S9.F9",
        "Figure 9: Compact single-row pipeline timeline legend strip.",
        plain="",
    )

    blocks = [zh_fig, zh_tbl, unnum_fig, unnum_fig_cap, unnum_tbl, thin_fig]
    aligned, report = align_blocks_with_pdf_visuals(
        paper_id,
        blocks,
        pdf_path=pdf_path,
        data_dir=tmp_path,
        force=True,
        use_yolo=False,
    )

    assert report.total_visuals == 5
    assert report.upgraded_count == 5, f"Expected all 5 generalized visuals cropped, details={report.details}"
    assert report.failed_count == 0

    assert aligned[0].dom_attrs["visual_label"] == "图 1"
    assert aligned[0].dom_attrs["pdf_page"] == "1"
    assert aligned[1].dom_attrs["visual_label"] == "表 2"
    assert aligned[1].dom_attrs["pdf_page"] == "1"
    assert aligned[2].dom_attrs["visual_label"] == "Figure"
    assert aligned[2].dom_attrs["pdf_page"] == "2"
    assert aligned[4].dom_attrs["visual_label"] == "Table"
    assert aligned[4].dom_attrs["pdf_page"] == "2"
    assert aligned[5].dom_attrs["visual_label"] == "Figure 9"
    assert aligned[5].dom_attrs["pdf_page"] == "3"

    # Confirm thin/wide vector figure actually produced a valid thin WebP instead of being rejected
    thin_asset = get_paper_assets_dir(paper_id, data_dir=tmp_path) / aligned[5].dom_attrs["visual_asset"]
    assert thin_asset.is_file() and thin_asset.suffix == ".webp"
    with Image.open(thin_asset) as img:
        assert img.width >= 900 and img.height < 120  # legitimately thin/wide!


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_rotated_visual_alignment_reuses_scan_and_detects_pages_concurrently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rotation: int,
) -> None:
    from threading import Barrier

    from backend.sources import pdf_visuals
    from backend.sources.integrity import _read_pdf_scan

    path = tmp_path / "rotated.pdf"
    caption = "The distribution of measurement error across independent devices."
    with pymupdf.open() as doc:
        for n in (1, 2):
            size = (400, 600) if rotation in {90, 270} else (600, 400)
            page = doc.new_page(width=size[0], height=size[1])
            page.set_rotation(rotation)
            page.draw_rect(pymupdf.Rect(95, 70, 465, 217) * page.derotation_matrix, fill=(0.22, 0.40, 0.78))
            page.insert_text(pymupdf.Point(95, 238) * page.derotation_matrix,
                             f"Figure {n}: {caption}", fontsize=10, rotate=rotation)
        doc.save(path)
    blocks, _, _ = extract_blocks_and_quality(
        "pap_rotated", "".join(f"<figure><figcaption>Figure {n}: {caption}</figcaption></figure>" for n in (1, 2)),
        source_kind="arxiv_html",
    )
    scan = _read_pdf_scan(path)
    rendezvous = Barrier(2)

    def detect(page, _model):
        assert page.rect == pymupdf.Rect(0, 0, 600, 400)
        rendezvous.wait(timeout=3)
        return [pdf_visuals._YoloBox("figure", 0.95, pymupdf.Rect(95, 70, 465, 217))]

    def repeated_scan(_page):
        pytest.fail("Visual alignment scanned a page it had already read")

    monkeypatch.setattr(pdf_visuals, "_resolve_doclayout_model_path", lambda: tmp_path / "mock.onnx")
    monkeypatch.setattr(pdf_visuals, "_run_yolo_on_page", detect)
    monkeypatch.setattr(pdf_visuals, "_extract_page_text_blocks", repeated_scan)
    out, report = align_blocks_with_pdf_visuals(
        "pap_rotated", blocks, pdf_path=path, data_dir=tmp_path, pdf_scan_cache=scan,
    )
    assert report.pdf_crop_count == 2
    for visual in (block for block in out if block.dom_attrs.get("visual_source") == "pdf_crop"):
        raster = get_paper_assets_dir("pap_rotated", tmp_path) / visual.dom_attrs["visual_asset"]
        with Image.open(raster) as image:
            width, height = image.size
            r, g, b = image.convert("RGB").getpixel((width // 2, height // 2))
            assert width > height and b > g > r
