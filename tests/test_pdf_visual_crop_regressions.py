from pathlib import Path

import pymupdf
import pytest
from bs4 import BeautifulSoup

from backend.schemas import PaperBlock
from backend.sources import (
    align_blocks_with_pdf_visuals,
    extract_blocks_and_quality,
    relocate_stranded_heading_floats,
)
from backend.sources import pdf_visuals
from backend.sources.pdf_visuals import (
    _classify_visual_block,
    _clear_crop_text_edges,
    _extract_page_text_blocks,
    _find_crop_rect_in_zone,
    _match_all_captions_in_pdf,
)

PAPER_ID = "pap_crop_regression"
LEFT = "(a) Front end of AI Arena platform"
RIGHT = "(b) Text-to-Image Elo Leaderboard"
MAIN = "Figure 16: Comparison of pictured interfaces for public evaluation."
LONG = "(d) This lengthy explanation describes how the comparison was configured and also explains why the source data was collected from two independent systems."
OUTSIDE = "(e) Explanation found only in page prose"
NUMBERED = "Figure 7: Comparison legend for contrast experiments"


def _extract(markup: str) -> list[PaperBlock]:
    return extract_blocks_and_quality(PAPER_ID, f"<article>{markup}</article>", source_kind="html_direct")[0]


def _draw_panels(page: pymupdf.Page, *, count: int = 2) -> None:
    page.draw_rect(pymupdf.Rect(52, 100, 250, 193), fill=(0.2, 0.5, 0.8))
    if count == 2:
        page.draw_rect(pymupdf.Rect(280, 100, 505, 193), fill=(0.5, 0.7, 0.9))


def _panel_pdf(path: Path, *, wrap_caption_head: bool = False) -> Path:
    with pymupdf.open() as doc:
        page = doc.new_page(width=580, height=740)
        _draw_panels(page)
        page.insert_text((56, 210), LEFT, fontsize=8)
        page.insert_text((56, 110), LONG, fontsize=5)
        page.insert_text((56, 159), f"Legend: {NUMBERED}", fontsize=7)
        page.insert_text((286, 210), RIGHT, fontsize=8)
        head = MAIN.replace("Figure ", "Figure\n", 1) if wrap_caption_head else MAIN
        for i, line in enumerate([*head.splitlines(), "The comparison includes the complete ranked leaderboard."]):
            page.insert_text((62, 222 + 12 * i), line, fontsize=8)
        page.insert_text((62, 350), OUTSIDE, fontsize=8)
        doc.save(path)
    return path


@pytest.mark.parametrize("wrap_caption_head", [False, True])
def test_pdf_crop_keeps_both_labels_when_pymupdf_merges_them_with_main_caption(
    tmp_path: Path, wrap_caption_head: bool,
) -> None:
    pdf = _panel_pdf(tmp_path / "paper.pdf", wrap_caption_head=wrap_caption_head)
    blocks = _extract(f'<figure id="S5.F16"><svg><rect/></svg><figcaption>{MAIN}</figcaption></figure>')
    target = _classify_visual_block(blocks, 0)
    assert target is not None

    with pymupdf.open(pdf) as doc:
        page = doc[0]
        raw_texts = [" ".join(raw[4].split()) for raw in page.get_text("blocks")]
        assert any(RIGHT in raw and MAIN in raw and LEFT not in raw for raw in raw_texts)
        extracted, _ = _extract_page_text_blocks(page)
        cap = _match_all_captions_in_pdf([target], {1: extracted})[0]
        label_rects = {
            text: rect for block in extracted if block.block_idx not in cap.block_indices
            for text, rect in zip(block.lines, block.line_rects, strict=True) if text in {LEFT, RIGHT}
        }
        assert set(label_rects) == {LEFT, RIGHT}
        assert cap.text.startswith(MAIN)

        _, report = align_blocks_with_pdf_visuals(PAPER_ID, blocks, pdf_path=pdf, data_dir=tmp_path, use_yolo=False)
        assert report.pdf_crop_count == 1
        crop = pymupdf.Rect(report.details[0]["rect_pt"])
        assert crop.y1 <= cap.rect.y0 - 0.75  # report coordinates are rounded to 0.1pt
        for rect in label_rects.values():
            assert rect in crop
            assert crop.y1 >= min(cap.rect.y0 - 1.0, rect.y1 + 2.0) - 0.05
        text = page.get_text(clip=crop)
        assert LEFT in text and RIGHT in text and MAIN not in text


def test_pdf_crop_snaps_a_distant_sibling_to_the_same_label_row() -> None:
    with pymupdf.open() as doc:
        page = doc.new_page(width=580, height=740)
        page.insert_text((56, 210), LEFT, fontsize=8)
        page.insert_text((350, 210), RIGHT, fontsize=8)
        blocks, font_size = _extract_page_text_blocks(page)

    # Only the left panel seeded the crop. Its right sibling is beyond the horizontal ink snap distance.
    seed = pymupdf.Rect(50, 100, 220, 193)
    safe = pymupdf.Rect(40, 50, 520, 218)
    crop = _find_crop_rect_in_zone(
        kind="figure", cap_rect=pymupdf.Rect(60, 219, 510, 250), direction="above",
        safe_zone=safe, yolo_boxes=[], page_blocks=blocks, barrier_bidxs=set(),
        drawings=[seed], images=[], html_plain="", body_font_size=font_size, visual_seed=seed,
    )
    assert crop is not None and crop in safe
    for block in blocks:
        for line in block.line_rects:
            assert line in crop
            assert crop.y1 >= line.y1 + 2.0


@pytest.mark.parametrize("kind", ["figure", "table"])
def test_final_crop_edges_clear_whole_native_lines_and_exclude_barriers(kind: str) -> None:
    with pymupdf.open() as doc:
        page = doc.new_page(width=580, height=740)
        page.insert_text((60, 90), "Header barrier", fontsize=10)
        page.insert_text((60, 112), "Upper axis label", fontsize=8)
        page.insert_text((60, 197), "Lower axis label", fontsize=8)
        page.insert_text((60, 222), "Caption barrier", fontsize=10)
        blocks, _ = _extract_page_text_blocks(page)

    header, upper, lower, caption = blocks
    barriers = {header.block_idx, caption.block_idx}
    safe = pymupdf.Rect(50, 60, 300, 250)
    crossing = pymupdf.Rect(51, header.rect.y0 + 2, 299, caption.rect.y1 - 2)
    cropped = _clear_crop_text_edges(crossing, crossing, safe, blocks, barriers, kind=kind)
    assert cropped.y0 == pytest.approx(header.rect.y1 + 1)
    assert cropped.y1 == pytest.approx(caption.rect.y0 - 1)
    assert upper.rect in cropped and lower.rect in cropped

    # One edge slices ink, while the other is within 1.5pt of a complete line.
    touching = pymupdf.Rect(51, upper.rect.y0 + 2, 299, lower.rect.y1 + 1)
    cleared = _clear_crop_text_edges(touching, touching, safe, blocks, barriers, kind=kind)
    assert cleared.y0 == pytest.approx(upper.rect.y0 - 2)
    assert cleared.y1 == pytest.approx(lower.rect.y1 + 2)

    # A line crossing the safe-zone boundary cannot be included whole.
    bounded = pymupdf.Rect(50, 60, 300, lower.rect.y1 - 2)
    clamped = _clear_crop_text_edges(touching & bounded, touching, bounded, blocks, barriers, kind=kind)
    assert clamped in bounded and not clamped.intersects(lower.rect)


def test_sibling_snap_does_not_extend_past_a_barrier_line() -> None:
    with pymupdf.open() as doc:
        page = doc.new_page(width=580, height=740)
        page.insert_text((58, 188), "Body text barrier", fontsize=5)
        page.insert_text((150, 199), LEFT, fontsize=8)
        blocks, _ = _extract_page_text_blocks(page)
    barrier, label = blocks
    seed = pymupdf.Rect(50, 90, 280, 180)
    crop = pymupdf.Rect(47, 87, 283, 183)
    safe = pymupdf.Rect(30, 60, 500, 220)
    cleared = _clear_crop_text_edges(crop, seed, safe, blocks, {barrier.block_idx}, kind="figure")
    assert cleared.y1 == pytest.approx(barrier.rect.y0 - 1)
    assert not cleared.intersects(barrier.rect) and not cleared.intersects(label.rect)


@pytest.mark.parametrize("layout", ["vector", "raster", "raster-table-detection-only", "raster-no-detections"])
def test_pdf_crop_separates_adjacent_table_and_figure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str,
) -> None:
    table = pymupdf.Rect(70, 108, 428, 150)
    figure = pymupdf.Rect(70, 166 if layout == "vector" else 161, 428, 310)
    table_caption = "Table 1: Accuracy for the two training procedures."
    figure_caption = "Figure 1: Training curves over the full evaluation period."
    path = tmp_path / "adjacent-visuals.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=580, height=740)
        page.insert_text((70, 95), table_caption, fontsize=9)
        for y in (table.y0, 128, table.y1):
            page.draw_line((table.x0, y), (table.x1, y))
        page.insert_text((74, 122), "Training from scratch", fontsize=9)
        page.insert_text((74, 144), "Accuracy 0.95", fontsize=9)
        if layout == "vector":
            page.draw_rect(figure, fill=(0.8, 0.9, 0.95))
            # The legend matches the table tokens and can bridge the 16pt gap.
            page.insert_text((160, 178), "Training from scratch", fontsize=9)
        else:
            raster = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 100), False)
            raster.set_rect(raster.irect, (75, 130, 190))
            page.insert_image(figure, pixmap=raster, keep_proportion=False)
        page.insert_text((70, 324), figure_caption, fontsize=9)
        doc.save(path)

    boxes = [] if layout == "raster-no-detections" else [pdf_visuals._YoloBox("table", 0.95, table)]
    if layout in {"vector", "raster"}:
        boxes.append(pdf_visuals._YoloBox("figure", 0.95, figure))
    monkeypatch.setattr(pdf_visuals, "_resolve_doclayout_model_path", lambda: path)
    monkeypatch.setattr(pdf_visuals, "_run_yolo_on_page", lambda *_: boxes)
    blocks = _extract(f"""
        <figure class="ltx_table" id="T1"><figcaption>{table_caption}</figcaption>
          <table><tr><th>Training from scratch</th></tr><tr><td>Accuracy 0.95</td></tr></table>
        </figure>
        <figure class="ltx_figure" id="F1"><img src="figure.png"/><figcaption>{figure_caption}</figcaption></figure>
    """)
    target_ids = (
        {block.block_id for block in blocks if block.dom_attrs.get("id") == "T1"}
        if not boxes else None
    )
    _, report = align_blocks_with_pdf_visuals(
        PAPER_ID, blocks, pdf_path=path, data_dir=tmp_path, use_yolo=bool(boxes), target_block_ids=target_ids,
    )
    assert report.pdf_crop_count == (2 if boxes else 1), report.details
    crops = {detail["label"]: pymupdf.Rect(detail["rect_pt"]) for detail in report.details}
    table_crop = crops["Table 1"]
    assert table in table_crop and table_crop.y1 < figure.y0
    if boxes:
        figure_crop = crops["Figure 1"]
        assert figure in figure_crop and table_crop.y1 < figure_crop.y0


@pytest.mark.parametrize("separate_captions", [True, False])
def test_pdf_crop_separates_same_kind_boxes_only_with_their_own_captions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, separate_captions: bool,
) -> None:
    upper = pymupdf.Rect(70, 108, 428, 150)
    lower = pymupdf.Rect(70, 161, 428, 222)
    upper_caption = "Figure 1: Output for the first sensor."
    lower_caption = "Figure 2: Output for the second sensor."
    path = tmp_path / "stacked-figures.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=580, height=740)
        if separate_captions:
            page.insert_text((70, 95), upper_caption, fontsize=9)
        for panel in (upper, lower):
            page.draw_rect(panel, fill=(0.8, 0.9, 0.95))
        page.insert_text((70, 238), lower_caption, fontsize=9)
        doc.save(path)

    boxes = [pdf_visuals._YoloBox("figure", 0.95, panel) for panel in (upper, lower)]
    monkeypatch.setattr(pdf_visuals, "_resolve_doclayout_model_path", lambda: path)
    monkeypatch.setattr(pdf_visuals, "_run_yolo_on_page", lambda *_: boxes)
    # Supply only the lower exhibit to exercise the caption found in the native PDF text.
    blocks = _extract(f"""
        <figure class="ltx_figure" id="F2"><img src="figure.png"/><figcaption>{lower_caption}</figcaption></figure>
    """)
    _, report = align_blocks_with_pdf_visuals(PAPER_ID, blocks, pdf_path=path, data_dir=tmp_path)
    assert report.pdf_crop_count == 1, report.details
    crop = pymupdf.Rect(report.details[0]["rect_pt"])
    assert lower in crop
    if separate_captions:
        assert upper.y1 < crop.y0
    else:
        assert upper in crop


def test_pdf_crop_keeps_table_panel_in_figure_without_its_own_caption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    summary_panel = pymupdf.Rect(70, 100, 428, 150)
    plot_panel = pymupdf.Rect(70, 161, 428, 222)
    caption = "Figure 1: Validation summary and calibration curves."
    path = tmp_path / "mixed-panels.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=580, height=740)
        for panel in (summary_panel, plot_panel):
            page.draw_rect(panel, fill=(0.8, 0.9, 0.95))
        page.insert_text((80, 123), "Recall   0.72", fontsize=9)
        page.insert_text((70, 238), caption, fontsize=9)
        doc.save(path)

    boxes = [
        pdf_visuals._YoloBox("table", 0.95, summary_panel),
        pdf_visuals._YoloBox("figure", 0.95, plot_panel),
    ]
    monkeypatch.setattr(pdf_visuals, "_resolve_doclayout_model_path", lambda: path)
    monkeypatch.setattr(pdf_visuals, "_run_yolo_on_page", lambda *_: boxes)
    blocks = _extract(f"""
        <figure class="ltx_figure"><img src="figure.png"/><figcaption>{caption}</figcaption></figure>
    """)
    _, report = align_blocks_with_pdf_visuals(PAPER_ID, blocks, pdf_path=path, data_dir=tmp_path)
    assert report.pdf_crop_count == 1, report.details
    crop = pymupdf.Rect(report.details[0]["rect_pt"])
    assert summary_panel in crop and plot_panel in crop


@pytest.mark.parametrize("table_caption_origin", [(320, 230), (70, 65)], ids=["other-column", "farther-caption"])
def test_pdf_crop_keeps_misclassified_figure_with_an_unrelated_table_caption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, table_caption_origin: tuple[int, int],
) -> None:
    schematic = pymupdf.Rect(60, 110, 263, 220)
    caption = "Figure 1: Layout of the controller."
    path = tmp_path / "misclassified-figure.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=580, height=740)
        # Only the detector supplies the full bounds, so a native-ink fallback cannot pass.
        page.draw_rect(pymupdf.Rect(90, 140, 230, 218), fill=(0.8, 0.9, 0.95))
        page.insert_text(table_caption_origin, "Table 1: Companion assay results.", fontsize=9)
        page.insert_text((70, 236), caption, fontsize=9)
        doc.save(path)

    boxes = [pdf_visuals._YoloBox("table", 0.95, schematic)]
    monkeypatch.setattr(pdf_visuals, "_resolve_doclayout_model_path", lambda: path)
    monkeypatch.setattr(pdf_visuals, "_run_yolo_on_page", lambda *_: boxes)
    blocks = _extract(f"""
        <figure class="ltx_figure"><img src="figure.png"/><figcaption>{caption}</figcaption></figure>
    """)
    _, report = align_blocks_with_pdf_visuals(PAPER_ID, blocks, pdf_path=path, data_dir=tmp_path)
    assert report.pdf_crop_count == 1, report.details
    assert schematic in pymupdf.Rect(report.details[0]["rect_pt"])


def test_latexml_subfigure_and_subtable_tags_normalize_without_losing_markup() -> None:
    blocks = _extract("""
        <figcaption><span class="ltx_tag ltx_tag_figure" id="panel-a">((a)) </span>Panel <em>one</em>.</figcaption>
        <figure class="ltx_table"><figcaption><span class="ltx_tag_table">((B2)) </span>Panel two.</figcaption>
          <table><tr><td>Value</td></tr></table><figcaption>Table 1: Full result.</figcaption>
        </figure>
        <figcaption>((c)) Caption with a leading text tag.</figcaption>
        <figcaption>((12))</figcaption>
        <p>The notation ((d)) has a different meaning.</p>
    """)
    captions = [block for block in blocks if block.kind == "caption"]
    assert [block.en_plain for block in captions] == [
        "(a) Panel one.", "(B2) Panel two.", "Table 1: Full result.", "(c) Caption with a leading text tag.", "(12)",
    ]
    for block in captions:
        assert "((" not in block.en_text and "((" not in block.en_html
    assert 'id="panel-a"' in captions[0].en_html and "<em>one</em>" in captions[0].en_html
    assert "((d))" in blocks[-1].en_plain


@pytest.mark.parametrize("force", [False, True])
def test_pdf_crop_prunes_only_verified_short_bound_subcaptions_and_keeps_anchors(tmp_path: Path, force: bool) -> None:
    pdf = _panel_pdf(tmp_path / "paper.pdf")
    reference, figure, main, uncropped, missing_main = _extract(f"""
        <p>See <a href="#panel-a">the left panel</a> and <a href="#panel-b-label">the second label</a>.</p>
        <figure id="S5.F16"><svg><rect/></svg><span id="panel-a"></span><figcaption>{MAIN}</figcaption></figure>
        <figure id="F99"><svg><rect/></svg><figcaption>Figure 99: A wholly unrelated apparatus.</figcaption></figure>
    """)
    if force:
        previously_aligned, report = align_blocks_with_pdf_visuals(
            PAPER_ID, [figure, main], pdf_path=pdf, data_dir=tmp_path, use_yolo=False,
        )
        assert report.pdf_crop_count == 1
        figure = previously_aligned[0]

    def subcaption(identifier: str, plain: str, markup: str | None = None) -> PaperBlock:
        return main.model_copy(update={
            "block_id": identifier, "dom_attrs": {"id": identifier, "caption_role": "subcaption"},
            "en_plain": plain, "en_text": plain, "en_html": markup or plain, "draft_zh": "现有译文",
        })

    left = subcaption("panel-a", LEFT)
    right = subcaption("panel-b", "((b))", '<span id="panel-b-label">((b))</span>')
    right.polished_zh_html = '<span id="panel-b-zh">（b）</span>'
    matched_tokens = subcaption("panel-b-desc", "(b) Text-to-Image Elo Leaderboard comparisons")
    unverified = subcaption("panel-c", "(c)")
    long = subcaption("panel-d", LONG)
    outside = subcaption("panel-e", OUTSIDE)
    numbered = subcaption("panel-7", NUMBERED)
    missing_label = subcaption("panel-z", "((z))", '<span class="ltx_tag_figure">((z))</span>')
    blocks = [
        reference, figure, left, right, matched_tokens, unverified, long, outside, numbered, main,
        uncropped, missing_label, missing_main,
    ]
    out, report = align_blocks_with_pdf_visuals(
        PAPER_ID, blocks, pdf_path=pdf, data_dir=tmp_path, force=force, use_yolo=False,
    )
    assert report.pdf_crop_count == 1
    with pymupdf.open(pdf) as doc:
        text = doc[0].get_text(clip=pymupdf.Rect(report.details[0]["rect_pt"]))
        assert LONG in text and NUMBERED in text and OUTSIDE not in text

    assert [b.order_index for b in out] == list(range(len(out)))
    by_id = {b.block_id: b for b in out}
    assert not {left.block_id, right.block_id, matched_tokens.block_id} & by_id.keys()
    for kept in (unverified, long, outside, numbered, reference, main, missing_main):
        assert by_id[kept.block_id] == kept.model_copy(update={"order_index": by_id[kept.block_id].order_index})
    assert by_id[missing_label.block_id].en_plain == "(z)"
    assert by_id[missing_label.block_id].draft_zh == missing_label.draft_zh
    assert "((" not in by_id[missing_label.block_id].en_html
    assert by_id[uncropped.block_id].dom_attrs.get("visual_source") != "pdf_crop"
    saved_figure = by_id[figure.block_id]
    assert saved_figure.dom_attrs["pruned_subcaptions"] == "3"
    soup = BeautifulSoup(saved_figure.en_html, "html.parser")
    for identifier in ("panel-a", "panel-b", "panel-b-label", "panel-b-desc", "panel-b-zh"):
        span, = soup.figure.find_all(id=identifier)
        assert span.name == "span" and span["class"] == ["pf-anchor-preserve"] and span["aria-hidden"] == "true"
    assert by_id[reference.block_id].en_html == reference.en_html


def test_pdf_crop_keeps_matching_text_bound_to_an_adjacent_uncropped_table(tmp_path: Path) -> None:
    pdf = _panel_pdf(tmp_path / "paper.pdf")
    blocks = _extract(f"""
        <figure id="F16"><svg><rect/></svg><figcaption>{MAIN}</figcaption></figure>
        <figure id="T2" class="ltx_table">
          <figcaption>{LEFT}</figcaption><figcaption>Table 2: Unrelated measurements.</figcaption>
          <table><tr><td>Value</td></tr></table>
        </figure>
    """)
    subcaption = next(b for b in blocks if b.en_plain == LEFT)
    assert subcaption.dom_attrs["caption_role"] == "subcaption"
    out, report = align_blocks_with_pdf_visuals(PAPER_ID, blocks, pdf_path=pdf, data_dir=tmp_path, use_yolo=False)
    assert report.pdf_crop_count == 1
    assert next(b for b in out if b.block_id == subcaption.block_id) == subcaption


@pytest.mark.parametrize("panel_count", [1, 2])
def test_bare_subcaptions_without_pdf_text_need_visible_panels(tmp_path: Path, panel_count: int) -> None:
    pdf = tmp_path / "paper.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=580, height=740)
        _draw_panels(page, count=panel_count)
        page.insert_text((62, 216), MAIN, fontsize=8)
        doc.save(pdf)

    blocks = _extract(f"""
        <figure id="S5.F16"><svg><rect/></svg><figcaption>(a)</figcaption>
          <figcaption>(b)</figcaption><figcaption>{MAIN}</figcaption></figure>
    """)
    out, report = align_blocks_with_pdf_visuals(PAPER_ID, blocks, pdf_path=pdf, data_dir=tmp_path, use_yolo=False)
    assert report.pdf_crop_count == 1
    assert [b.en_plain for b in out if b.kind == "caption"] == (["(a)", "(b)", MAIN] if panel_count == 1 else [MAIN])


@pytest.mark.parametrize(("reference", "floating_markup"), [
    ('See <a href="#panel-a">the interface</a>.', f"""
        <figure id="F16"><svg id="panel-a"><rect/></svg>
          <figcaption>(a) Left.</figcaption><figcaption>{MAIN}</figcaption></figure>"""),
    ("As Fig. 16(a) shows, the first interface is simpler.", f"""
        <figure id="F16"><svg><rect/></svg><figcaption>{MAIN}</figcaption></figure>"""),
    ("评估结果见图16所示。", f"""
        <figure id="F16"><svg><rect/></svg><figcaption>{MAIN}</figcaption></figure>"""),
    ("The corresponding numbers appear in Table 3.", """
        <table id="T3"><caption>Table 3: Full comparison.</caption><tr><td>Score</td></tr></table>"""),
    ("实验结果详见表 3。", """
        <table id="T3"><caption>Table 3: Full comparison.</caption><tr><td>Score</td></tr></table>"""),
])
def test_stranded_exhibit_moves_with_captions_to_first_reference(
    tmp_path: Path, reference: str, floating_markup: str,
) -> None:
    blocks = _extract(f"""
        <section id="experiments"><h2>5 Experiments</h2>{floating_markup}
          <section id="human"><h3>5.1 Human Evaluation</h3>
            <p>Figure 160, Figure 16.1, and Table 30 concern other results.</p>
            <p>{reference}</p><p>A later discussion mentions Figure 16 and Table 3 again.</p>
          </section>
        </section>
    """)
    parent, child = [b for b in blocks if b.kind == "heading"]
    paragraphs = [b for b in blocks if b.kind == "paragraph"]
    bundle = blocks[parent.order_index + 1:child.order_index]
    for block in bundle:
        if block.kind == "caption":
            block.draft_zh = "草稿译文"
            block.polished_zh_html = "<em>润色译文</em>"

    out, _ = align_blocks_with_pdf_visuals(PAPER_ID, blocks, data_dir=tmp_path, use_yolo=False)
    expected = [parent, child, paragraphs[0], paragraphs[1], *bundle, paragraphs[2]]
    assert [b.block_id for b in out] == [b.block_id for b in expected]
    for index, (actual, original) in enumerate(zip(out, expected, strict=True)):
        attrs = {"order_index": index}
        if original in bundle:
            attrs.update(section_id=child.section_id, section_title=child.section_title, section_level=child.section_level)
        assert actual == original.model_copy(update=attrs)
    assert relocate_stranded_heading_floats(out) == out

    # Targeted visual repairs preserve the surrounding document order.
    targeted, _ = align_blocks_with_pdf_visuals(
        PAPER_ID, blocks, data_dir=tmp_path, use_yolo=False, target_block_ids={bundle[0].block_id},
    )
    assert targeted == blocks


def test_stranded_float_uses_first_prose_within_six_paragraphs_and_accepts_run_in_heading() -> None:
    blocks = _extract(f"""
        <section id="experiments"><h2>5 Experiments</h2>
          <figure><svg><rect/></svg><figcaption>{MAIN}</figcaption></figure>
          <h5 class="ltx_title_paragraph">Procedure.</h5>
          {"".join(f'<p>Paragraph {i} in the procedure.</p>' for i in range(1, 7))}
          <p>Figure 16 shows more detail here.</p>
        </section>
    """)
    parent, figure, caption, child, first_prose, *rest = blocks
    assert parent.section_id == child.section_id and child.section_level > parent.section_level
    out = relocate_stranded_heading_floats(blocks)
    assert [b.block_id for b in out] == [b.block_id for b in [parent, child, first_prose, figure, caption, *rest]]
    assert out[3].section_level == out[4].section_level == first_prose.section_level


def test_nested_stranded_floats_keep_both_caption_bundles_at_the_same_paragraph() -> None:
    blocks = _extract("""
        <section id="parent"><h2>Experiments</h2>
          <figure id="F1"><svg><rect/></svg><figcaption>Figure 1: Overview.</figcaption></figure>
          <section id="child"><h3>Evaluation</h3>
            <figure id="F2"><svg><rect/></svg><figcaption>Figure 2: Detail.</figcaption></figure>
            <section id="grandchild"><h4>Results</h4><p>Figure 1 and Figure 2 show the main results.</p></section>
          </section>
        </section>
    """)
    parent, fig1, caption1, child, fig2, caption2, grandchild, prose = blocks
    out = relocate_stranded_heading_floats(blocks)
    expected = [parent, child, grandchild, prose, fig1, caption1, fig2, caption2]
    assert [b.block_id for b in out] == [b.block_id for b in expected]
    assert [b.order_index for b in out] == list(range(len(blocks)))
    assert all(
        (b.section_id, b.section_title, b.section_level) == (prose.section_id, prose.section_title, prose.section_level)
        for b in out[4:]
    )


@pytest.mark.parametrize("child_heading", [
    "<h2>Appendix J</h2>",
    "<h3>Appendix I.1</h3><figure><svg><rect/></svg></figure><h3>Appendix I.2</h3>",
])
def test_gallery_stays_put_when_next_heading_is_a_peer_or_child_has_no_prose(child_heading: str) -> None:
    blocks = _extract(f"""
        <h2>Appendix I</h2><figure><svg><rect/></svg><figcaption>Figure S13: Gallery.</figcaption></figure>
        {child_heading}<p>Figure S13 is referenced outside the intended subsection.</p>
    """)
    assert relocate_stranded_heading_floats(blocks) == blocks
