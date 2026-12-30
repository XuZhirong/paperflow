"""Regression coverage for PDF crop boundaries and visual source selection."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pymupdf
import pytest

from backend.config import get_paper_assets_dir, get_paper_dir
from backend.schemas import PaperBlock, QualityIssue, QualityReport
from backend.sources import fetcher, visual_audit
from backend.sources import pdf_visuals as visuals
from backend.sources.integrity import tex_matches_origin_pdf
from backend.sources.resolver import ResolvedInput
from backend.sources.tex_engine import extract_standalone_tex_figures

PAPER_ID = "pap_visual_hardening"


def _figure(number: int, caption: str, *, content: str = "<svg></svg>") -> PaperBlock:
    return PaperBlock(
        paper_id=PAPER_ID, block_id=f"figure_{number}", order_index=number - 1,
        kind="passthrough", dom_tag="figure", translatable=False,
        dom_attrs={"id": f"F{number}", "caption_text": caption},
        en_html=f'<figure id="F{number}">{content}</figure>', en_text="", en_plain="",
    )


def _align(
    path: Path, blocks: list[PaperBlock], tmp_path: Path, *, use_yolo: bool = False,
) -> dict[str, pymupdf.Rect]:
    _, report = visuals.align_blocks_with_pdf_visuals(
        PAPER_ID, blocks, pdf_path=path, data_dir=tmp_path, use_yolo=use_yolo,
    )
    assert report.pdf_crop_count == len(blocks), report.details
    return {detail["label"]: pymupdf.Rect(detail["rect_pt"]) for detail in report.details}


def _text_table(caption: str, rows: list[str], *, broken: bool = False) -> PaperBlock:
    markup = (
        '<span class="ltx_tabular">' + "".join(f'<span class="ltx_td">{row}</span>' for row in rows) + "</span>"
        if broken else "<table>" + "".join(f"<tr><td>{row}</td></tr>" for row in rows) + "</table>"
    )
    block = _figure(1, caption, content=markup)
    block.dom_attrs.update({"id": "T1", "class": "ltx_table"})
    return block.model_copy(update={"en_plain": " ".join(rows)})


@pytest.mark.parametrize("use_yolo", [False, True])
def test_table_prose_and_yolo_titles_do_not_stop_its_crop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_yolo: bool,
) -> None:
    path = tmp_path / "origin.pdf"
    caption = "Table 1: Interview responses from the field trial."
    heading = "Participant response"
    response = (
        "The records are kept at the office and we take a copy when we go to the site. "
        "The clerk can see when the team has checked the details and the supervisor can approve the entry."
    )
    ending = "A separate reviewer checked the archived survey responses."
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=650)
        page.insert_text((65, 100), caption, fontsize=10)
        for y in (115, 138, 223):
            page.draw_line((60, y), (440, y))
        page.insert_text((65, 129), heading, fontsize=10)
        page.insert_textbox(pymupdf.Rect(65, 144, 435, 199), response, fontsize=10)
        page.insert_text((220, 198), "R1 = R2", fontsize=10)
        page.insert_text((65, 215), ending, fontsize=10)
        page.insert_textbox(
            pymupdf.Rect(60, 228, 440, 295),
            "This is a description of a different experiment and of the procedure used in the next phase. "
            "The following paragraph describes who was responsible for the new work.", fontsize=10,
        )
        doc.save(path)
    monkeypatch.setattr(visuals, "_resolve_doclayout_model_path", lambda: path)
    monkeypatch.setattr(visuals, "_run_yolo_on_page", lambda *_: [
        visuals._YoloBox("title", 0.95, pymupdf.Rect(63, 116, 165, 133)),
        visuals._YoloBox("plain text", 0.95, pymupdf.Rect(64, 144, 435, 188)),
        visuals._YoloBox("isolate_formula", 0.95, pymupdf.Rect(218, 189, 262, 202)),
    ])

    rect = _align(path, [_text_table(caption, [heading, response, ending])], tmp_path, use_yolo=use_yolo)["Table 1"]
    assert rect.y0 < 115 and 223 < rect.y1 < 228


@pytest.mark.parametrize("use_yolo", [False, True])
def test_floating_table_uses_its_local_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_yolo: bool,
) -> None:
    path = tmp_path / "origin.pdf"
    caption = "Table 1: Residual measurements."
    rows = ["Calibration method median maximum", "Gradient correction 1.13 1.24",
            "Window alignment 1.41 1.96", "Baseline prediction 1.02 2.60"]
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=650)
        page.insert_text((270, 100), caption, fontsize=10)
        for y in (115, 139, 211):
            page.draw_line((274, y), (443, y))
        for y, row in zip((130, 155, 174, 193), rows, strict=True):
            page.insert_text((278, y), row, fontsize=9)
        page.insert_textbox(
            pymupdf.Rect(55, 129, 251, 211),
            "A paragraph starts on the left of the table and it ends on the same side. "
            "It continues in the left column for many lines.", fontsize=10,
        )
        page.insert_textbox(
            pymupdf.Rect(55, 213, 440, 285),
            "This paragraph begins after the table and it uses the full width of the page. "
            "The data in this paragraph is unrelated to the previous section.", fontsize=10,
        )
        doc.save(path)
    monkeypatch.setattr(visuals, "_resolve_doclayout_model_path", lambda: path)
    monkeypatch.setattr(visuals, "_run_yolo_on_page", lambda *_: [
        visuals._YoloBox("table", 0.98, pymupdf.Rect(273, 113, 444, 212)),
        visuals._YoloBox("plain text", 0.97, pymupdf.Rect(54, 128, 252, 200)),
        visuals._YoloBox("plain text", 0.95, pymupdf.Rect(54, 214, 441, 255)),
    ])
    rect = _align(path, [_text_table(caption, rows)], tmp_path, use_yolo=use_yolo)["Table 1"]
    assert rect.x0 > 251
    assert 211 < rect.y1 <= 213


def test_table_coverage_normalizes_caption_ligatures_and_wrapped_words(tmp_path: Path) -> None:
    path = tmp_path / "origin.pdf"
    caption = "Table 1: Summary of analytical methods."
    rows = ["The eﬃcient approach supported international testing and automatic review of every result."]
    block = _text_table(caption, rows).model_copy(update={
        "en_html": "<figure></figure>", "en_plain": caption + " " + rows[0],
    })
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((60, 105), "The efficient approach supported inter-\nnational testing and automatic review of every result.")
        doc.save(path)
    with pymupdf.open(path) as doc:
        page = doc[0]
        expected = visuals._table_body_tokens(block, caption)
        assert visuals._table_crop_coverage(page, page.rect, expected) == 1.0


def test_table_model_names_are_not_caption_barriers(tmp_path: Path) -> None:
    path = tmp_path / "origin.pdf"
    caption = "Table1: Benchmark results on held-out data."
    rows = ["TabM 89.5 85.0 88.0", "TabLLM 88.1 84.2 87.0", "TableLLM 91.5 87.1 92.0", "TabX 85.6 82.9 84.0"]
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=600)
        page.insert_text((60, 85), caption, fontsize=10)
        page.draw_line((55, 100), (320, 100))
        for n, row in enumerate(rows):
            page.insert_text((60, 113 + 16 * n), row, fontsize=10)
        page.draw_line((55, 168), (320, 168))
        doc.save(path)

    _, captions = visual_audit._read_pdf_pages(path)
    assert set(captions[1]) == {("table", "1")}
    assert visuals._parse_caption_identity("Table IV: Additional results") == ("table", "IV", "Additional results")
    assert visuals._parse_caption_identity("Tab.IX: Additional results") == ("table", "IX", "Additional results")
    rect = _align(path, [_text_table(caption, rows)], tmp_path)["Table 1"]
    assert rect.y0 < 100 and rect.y1 > 168


def test_table_does_not_absorb_a_section_heading_with_matching_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "origin.pdf"
    caption = "Table 1: Comparison of measurement runs."
    rows = ["Method Results Analysis Experiments", "Run 1 2 3 4 5", "Calibration median maximum 0.17 0.23"]
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=600)
        page.insert_text((60, 85), caption, fontsize=10)
        for y in (100, 178):
            page.draw_line((55, y), (340, y))
        for y, row in zip((112, 136, 165), rows, strict=True):
            page.insert_text((60, y), row, fontsize=10)
        page.insert_text((60, 204), "5 Results", fontname="hebo", fontsize=14)
        doc.save(path)
    monkeypatch.setattr(visuals, "_resolve_doclayout_model_path", lambda: path)
    monkeypatch.setattr(visuals, "_run_yolo_on_page", lambda *_: [
        visuals._YoloBox("table", 0.98, pymupdf.Rect(54, 98, 342, 210)),
        visuals._YoloBox("title", 0.95, pymupdf.Rect(57, 188, 135, 209)),
    ])

    for use_yolo in (False, True):
        rect = _align(path, [_text_table(caption, rows)], tmp_path, use_yolo=use_yolo)["Table 1"]
        assert 178 < rect.y1 < 188


async def test_audit_recovers_a_marked_native_table_with_too_little_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "origin.pdf"
    caption = "Table 1: Alignment patterns from the instrument."
    table = _text_table(caption, ["Sample <img />"])
    table.dom_attrs["data-missing-visual"] = "true"
    assert not visuals.is_broken_table_shell(table)
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=600)
        page.insert_text((60, 85), caption, fontsize=10)
        page.draw_rect(pymupdf.Rect(60, 108, 420, 230), fill=(0.2, 0.2, 0.2))
        doc.save(path)
    monkeypatch.setattr(visuals, "_find_crop_rect_in_zone", lambda **_: None)
    aligned, report = visuals.align_blocks_with_pdf_visuals(
        PAPER_ID, [table], pdf_path=path, data_dir=tmp_path, use_yolo=False,
    )
    assert report.unresolved_targets[0]["source"] == "miss_bbox"
    ask = AsyncMock(return_value={"visuals": [{
        "kind": "table", "after_block_id": table.block_id, "missing_block_id": table.block_id,
        "bbox_1000": [110, 170, 860, 400],
    }]})
    monkeypatch.setattr(visual_audit, "ask_page_structure", ask)

    repaired, assets = await visual_audit.audit_html_visuals(SimpleNamespace(), PAPER_ID, aligned, path)

    ask.assert_awaited_once()
    assert repaired[0].block_id == table.block_id
    assert repaired[0].dom_attrs["visual_source"] == "vlm_crop"
    assert "data-missing-visual" not in repaired[0].dom_attrs
    assert len(assets) == 1


@pytest.mark.parametrize(("multipage", "broken"), [(False, False), (True, False), (True, True)])
async def test_truncated_table_handoff_preserves_complete_html_or_recovers_a_shell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, multipage: bool, broken: bool,
) -> None:
    path = tmp_path / "origin.pdf"
    caption = "Table 1: Repeated measurements across trials."
    row = "The protocol records three independent readings for each trial."
    rows = [row] * 9 + ["The last sample has a different temperature and observer."]
    block = _text_table(caption, rows, broken=broken)
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=600)
        page.insert_text((60, 80), caption, fontsize=10)
        page.draw_line((55, 96), (430, 96))
        for index, text in enumerate(rows[:-1] if multipage else rows):
            page.insert_text((60, 112 + index * 18), text, fontsize=10)
        page.draw_line((55, 300), (430, 300))
        if multipage:
            doc.new_page(width=500, height=600).insert_text((60, 112), rows[-1], fontsize=10)
        doc.save(path)
    monkeypatch.setattr(visuals, "_find_crop_rect_in_zone", lambda **_: pymupdf.Rect(54, 93, 430, 118))

    aligned, report = visuals.align_blocks_with_pdf_visuals(
        PAPER_ID, [block], pdf_path=path, data_dir=tmp_path, use_yolo=False,
    )
    assert report.pdf_crop_count == 0
    assert report.unresolved_targets == [{
        "block_id": block.block_id, "kind": "table", "label": "Table 1", "source": "truncated_crop", "page": 1,
    }]
    assert report.details[0]["text_coverage"] == pytest.approx(0.1, abs=0.002)
    assert aligned[0].en_html == block.en_html
    assert not list(get_paper_assets_dir(PAPER_ID, tmp_path).glob("*.png"))

    ask = AsyncMock(return_value={"visuals": [{
        "kind": "table", "after_block_id": block.block_id, "missing_block_id": block.block_id,
        "bbox_1000": [100, 151, 875, 510],
    }]})
    monkeypatch.setattr(visual_audit, "ask_page_structure", ask)
    audited, assets = await visual_audit.audit_html_visuals(SimpleNamespace(), PAPER_ID, aligned, path)
    ask.assert_awaited_once()
    if multipage and not broken:
        assert audited[0].en_html == aligned[0].en_html and assets == {}
        assert audited[0].dom_attrs.get(visuals.VISUAL_AUDITED) == "true"
        assert visuals.PDF_VISUAL_UNRESOLVED not in audited[0].dom_attrs
    else:
        assert audited[0].block_id == block.block_id
        assert audited[0].dom_attrs["visual_source"] == "vlm_crop"
        assert len(assets) == 1


@pytest.mark.parametrize("stacked", [True, False])
def test_pdf_crop_uses_the_actual_caption_row_and_full_graphic_width(tmp_path: Path, stacked: bool) -> None:
    path = tmp_path / "origin.pdf"
    captions = ("Figure 1: Initial calibration.", "Figure 2: Final measurement.")
    left = pymupdf.Rect(45, 65, 360, 167)
    right = pymupdf.Rect(378, 76, 510, 167)
    if stacked:
        left = pymupdf.Rect(45, 65, 510, 167)
        right = pymupdf.Rect(45, 315, 510, 417)
    with pymupdf.open() as doc:
        page = doc.new_page(width=560, height=660)
        page.draw_rect(left)
        page.draw_rect(right)
        page.insert_text((52, 186), captions[0], fontsize=10)
        page.insert_text((355, 436 if stacked else 186), captions[1], fontsize=10)
        doc.save(path)

    crops = _align(path, [_figure(n, cap) for n, cap in enumerate(captions, start=1)], tmp_path)
    first, second = crops["Figure 1"], crops["Figure 2"]
    assert left in first and right in second
    if stacked:
        assert first.y1 < second.y0
    else:
        assert left.x1 <= first.x1 <= second.x0 <= right.x0


def test_offset_page_rect_controls_columns_and_vertical_limits() -> None:
    page = pymupdf.Rect(100, -25, 600, 725)
    caption = pymupdf.Rect(430, 320, 550, 335)
    assert visuals._resolve_column_bounds(caption, page, False) == (100, 600)
    left, right = visuals._resolve_column_bounds(caption, page, True)
    assert (left, right) == (340, 600)
    above, below = visuals._compute_safe_zones(caption, [], page, left, right)
    assert above == pymupdf.Rect(340, -23, 600, 319.5)
    assert below == pymupdf.Rect(340, 335.1, 600, 723)


def test_pdf_with_offset_cropbox_aligns_in_visible_page_coordinates(tmp_path: Path) -> None:
    path = tmp_path / "cropped.pdf"
    caption = "Figure 1: Survey responses."
    with pymupdf.open() as doc:
        page = doc.new_page(width=560, height=660)
        page.draw_rect(pymupdf.Rect(100, 495, 435, 580))
        page.insert_text((100, 598), caption, fontsize=10)
        page.set_cropbox(pymupdf.Rect(40, 65, 520, 620))
        doc.save(path)
    with pymupdf.open(path) as doc:
        assert doc[0].cropbox.tl == pymupdf.Point(40, 65)
    crop = _align(path, [_figure(1, caption)], tmp_path)["Figure 1"]
    assert pymupdf.Rect(60, 430, 395, 515) in crop
    assert crop.y1 < 527


@pytest.mark.parametrize("prefer_tex", [False, True])
def test_force_protects_an_existing_vlm_crop(tmp_path: Path, prefer_tex: bool) -> None:
    path = tmp_path / "origin.pdf"
    caption = "Figure 1: Comparison of responses."
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.draw_rect(pymupdf.Rect(80, 80, 480, 195))
        page.insert_text((80, 214), caption)
        doc.save(path)
    assets = get_paper_assets_dir(PAPER_ID, data_dir=tmp_path)
    assets.mkdir(parents=True)
    existing = assets / "vlm.png"
    existing.write_bytes(b"existing")
    tex = tmp_path / "source.tex"
    tex.write_text(r"\begin{document}No standalone figures.\end{document}")
    block = _figure(1, caption)
    block.dom_attrs.update(visual_source="vlm_crop", visual_asset="vlm.png")
    options = {
        "pdf_path": path, "tex_archive_path": tex, "data_dir": tmp_path,
        "use_yolo": False, "prefer_tex": prefer_tex,
    }
    unchanged, first = visuals.align_blocks_with_pdf_visuals(PAPER_ID, [block], **options)
    assert unchanged == [block] and first.skipped_count == 1
    refreshed, forced = visuals.align_blocks_with_pdf_visuals(PAPER_ID, [block], force=True, **options)
    assert refreshed == [block]
    assert forced.skipped_count == 1 and forced.upgraded_count == 0
    assert list(assets.iterdir()) == [existing] and existing.read_bytes() == b"existing"


def test_noisy_yolo_figure_cannot_swallow_native_body_prose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "origin.pdf"
    caption = "Figure 1: Response by treatment group."
    ink = pymupdf.Rect(50, 183, 465, 275)
    with pymupdf.open() as doc:
        page = doc.new_page(width=520, height=600)
        page.insert_textbox(
            pymupdf.Rect(50, 90, 480, 165),
            "The measurements in this study were collected under identical conditions, and the observed "
            "variation in the response is consistent with the uncertainty of the original measurements.",
            fontsize=11,
        )
        page.draw_rect(ink)
        page.insert_text((50, 295), caption, fontsize=11)
        text, _ = visuals._extract_page_text_blocks(page)
        prose = text[0]
        doc.save(path)

    noisy_box = pymupdf.Rect(48, prose.rect.y0 + 2, 475, 277)
    assert visuals._rect_containment(prose.rect, noisy_box) > 0.45
    monkeypatch.setattr(visuals, "_resolve_doclayout_model_path", lambda: path)
    monkeypatch.setattr(visuals, "_run_yolo_on_page", lambda *_: [visuals._YoloBox("figure", 0.92, noisy_box)])
    crop = _align(path, [_figure(1, caption)], tmp_path, use_yolo=True)["Figure 1"]
    assert ink in crop
    assert crop.y0 >= prose.rect.y1


def test_confident_figure_includes_panel_labels_but_excludes_section_heading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "origin.pdf"
    caption = "Figure 1: Results across experimental panels."
    ink = pymupdf.Rect(50, 110, 465, 247)
    with pymupdf.open() as doc:
        page = doc.new_page(width=520, height=600)
        page.insert_text((50, 95), "2.1. Analysis of the experiments", fontsize=11, fontname="hebo")
        page.draw_rect(ink)
        page.insert_text((50, 268), "(a) Primary outcome (b) Additional measurements", fontsize=11)
        page.insert_text((50, 288), caption, fontsize=11)
        text, _ = visuals._extract_page_text_blocks(page)
        heading, labels, _ = text
        doc.save(path)
    monkeypatch.setattr(visuals, "_resolve_doclayout_model_path", lambda: path)
    monkeypatch.setattr(visuals, "_run_yolo_on_page", lambda *_: [
        visuals._YoloBox("figure", 0.95, ink),
        visuals._YoloBox("plain text", 0.93, labels.rect),
    ])
    crop = _align(path, [_figure(1, caption)], tmp_path, use_yolo=True)["Figure 1"]
    assert ink in crop and labels.rect in crop
    assert crop.y0 >= heading.rect.y1


@pytest.mark.parametrize("kind", ["figure", "table"])
def test_confident_yolo_keeps_prose_inside_a_figure_frame_or_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str,
) -> None:
    path = tmp_path / "origin.pdf"
    caption = f"{kind.title()} 1: Measurement report."
    frame = pymupdf.Rect(50, 120, 465, 420)
    ink = pymupdf.Rect(54, 125, 460, 235)
    with pymupdf.open() as doc:
        page = doc.new_page(width=520, height=600)
        if kind == "table":
            page.insert_text((50, 100), caption, fontsize=11)
        page.draw_rect(frame, fill=(0.96, 0.96, 0.96))
        page.draw_rect(ink)
        page.insert_textbox(
            pymupdf.Rect(55, 270, 460, 390),
            "The reported examples were collected across multiple runs, and each prompt illustrates "
            "a different pattern observed during the tests. These details are part of the display.",
            fontsize=11,
        )
        if kind == "figure":
            page.insert_text((50, 440), caption, fontsize=11)
        doc.save(path)
    block = _figure(1, caption)
    if kind == "table":
        block.dom_attrs.update({"class": "ltx_table", "id": "T1"})
    monkeypatch.setattr(visuals, "_resolve_doclayout_model_path", lambda: path)
    monkeypatch.setattr(visuals, "_run_yolo_on_page", lambda *_: [
        visuals._YoloBox(kind, 0.96, ink if kind == "figure" else frame),
    ])
    crop = _align(path, [block], tmp_path, use_yolo=True)[f"{kind.title()} 1"]
    assert frame in crop


def test_fallback_uses_the_nearer_ruled_table_above_a_caption(tmp_path: Path) -> None:
    path = tmp_path / "origin.pdf"
    caption = "Table 1: Selected task scores."
    with pymupdf.open() as doc:
        page = doc.new_page(width=520, height=620)
        for y in (100, 155, 210, 260, 305, 350):
            page.draw_line((50, y), (462, y), width=0.8)
        page.draw_line((50, 100), (50, 210), width=0.8)
        page.draw_line((50, 260), (50, 350), width=0.8)
        page.insert_text((50, 132), "Task score 92.3", fontsize=11)
        page.insert_text((50, 228), caption, fontsize=10)
        page.insert_text((50, 289), "Unrelated score 13.4", fontsize=11)
        doc.save(path)
    table = _figure(1, caption)
    table.dom_attrs.update({"id": "T1", "class": "ltx_table"})
    crop = _align(path, [table], tmp_path)["Table 1"]
    assert crop.y0 < 100 and 210 <= crop.y1 < 228


def test_tex_rejects_bounding_box_options_and_recognizes_wrapped_figures(tmp_path: Path) -> None:
    archive_path = tmp_path / "figures.tar.gz"
    body = r"""
        \documentclass{article}
        \begin{document}
        \begin{figure}\includegraphics[width=1in, bb = 0 0 10 10]{plot.pdf}\caption{Override bounds}\end{figure}
        \begin{figure}\includegraphics[natwidth=100]{plot.pdf}\caption{Override width}\end{figure}
        \begin{figure}\includegraphics[natheight=100]{plot.pdf}\caption{Override height}\end{figure}
        \begin{wrapfigure}{r}{.3\linewidth}
            \includegraphics[width=\linewidth]{plot.pdf}\caption{Wrapped graphic}
        \end{wrapfigure}
        \begin{SCfigure}[1][h]
            \includegraphics{plot.pdf}\caption{Side caption}
        \end{SCfigure}
        \end{document}
    """
    with pymupdf.open() as doc:
        doc.new_page()
        media = doc.tobytes()
    with tarfile.open(archive_path, "w:gz") as archive:
        for name, data in {"main.tex": body.encode(), "plot.pdf": media}.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
    figures = extract_standalone_tex_figures(archive_path)
    assert [figure.caption_text for figure in figures] == ["Wrapped graphic", "Side caption"]


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("diverged", [False, True])
async def test_acquisition_requires_matching_tex_before_standalone_alignment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, staged: bool, diverged: bool,
) -> None:
    origin = tmp_path / "origin.pdf"
    origin.write_bytes(b"%PDF-")
    archive = tmp_path / "source.tar.gz"
    resolved = ResolvedInput(
        input_raw="2612.12345v2", input_kind="arxiv_id", canonical_key="arxiv:2612.12345",
        arxiv_id="2612.12345", arxiv_version="v2", pdf_url="https://arxiv.org/pdf/2612.12345v2",
        origin_pdf_path=origin if staged else None,
    )
    url = "https://arxiv.org/html/2612.12345v2"
    markup = "<article>Example</article>"
    report = QualityReport(passed=True, decision="html_ok", source_kind="arxiv_html")
    monkeypatch.setattr(fetcher, "rate_limited_safe_fetch", AsyncMock(return_value=SimpleNamespace(
        url=url, status_code=200, content_type="text/html", content=markup.encode(),
    )))
    monkeypatch.setattr(fetcher, "is_valid_latexml_html", lambda *_: (True, ""))
    async def fetch_tex(*_args, origin_pdf_path, **_kwargs):
        return None, str(archive), origin_pdf_path

    monkeypatch.setattr(fetcher, "_fetch_arxiv_tex_source", fetch_tex)
    monkeypatch.setattr(fetcher, "ensure_origin_pdf", AsyncMock(return_value=origin))
    monkeypatch.setattr(fetcher, "_defer_html_assets", AsyncMock(return_value=(markup, None, {})))
    monkeypatch.setattr(fetcher, "_solidify_pending_assets", AsyncMock())
    monkeypatch.setattr(fetcher, "reconcile_toc_with_pdf_outline", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(fetcher, "extract_blocks_and_quality", lambda *_args, **_kwargs: (
        [_figure(1, "Figure 1: Example")], [], report,
    ))
    issues = [QualityIssue(code="pdf_text_divergence", severity="fail", message="Text differs")] if diverged else []
    monkeypatch.setattr(fetcher, "verify_cross_source_integrity", Mock(return_value=issues))
    align = Mock(side_effect=lambda _id, blocks, **_kwargs: (blocks, visuals.VisualAlignmentReport()))
    monkeypatch.setattr(fetcher, "align_blocks_with_pdf_visuals", align)

    result = await fetcher.acquire_paper_sources(PAPER_ID, resolved, data_dir=tmp_path, client=SimpleNamespace())
    matches = not (diverged or staged)
    assert align.call_args.kwargs["tex_archive_path"] == (archive if matches else None)
    expected = get_paper_dir(PAPER_ID, data_dir=tmp_path) / "origin.pdf" if staged else origin
    assert align.call_args.kwargs["pdf_path"] == expected
    assert expected.read_bytes() == origin.read_bytes()
    assert tex_matches_origin_pdf(result.quality_report.issues) == matches


@pytest.mark.parametrize("svg_text", ['x="15" y="70">score', 'x="15" y="20">sc\ufffdre'])
async def test_visual_audit_prioritizes_broken_svg_and_checks_past_six_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, svg_text: str,
) -> None:
    path = tmp_path / "appendix.pdf"
    with pymupdf.open() as doc:
        for number in range(1, 19):
            page = doc.new_page()
            page.insert_text((70, 300), f"Figure {number}: Independent trial scores.")
        doc.save(path)
    healthy = _figure(16, "Figure 16: Independent trial scores.", content=(
        '<svg class="ltx_picture" viewBox="0 0 100 40"><rect width="20" height="10"/>'
        '<text x="15" y="20">score</text></svg>'
    ))
    broken = _figure(18, "Figure 18: Independent trial scores.", content=(
        f'<svg class="ltx_picture" viewBox="0 0 100 40"><rect width="20" height="10"/>'
        f'<text id="score" {svg_text}</text></svg>'
    ))
    suspects = visual_audit._suspect_pages(path, [healthy, broken])
    assert len(suspects) == 16
    assert suspects[0].number == 18 and suspects[0].svg_shells == {broken.block_id}
    assert all(item.number != 16 for item in suspects)
    assert len(visual_audit._suspect_pages(path, [healthy, broken], max_suspect_pages=2)) == 2

    async def inspect(_llm, _prompt, payload, _jpeg):
        if payload["page"] == 18:
            assert payload["suspect_svg_shells"] == [broken.block_id]
            return {"visuals": [{
                "kind": "figure", "after_block_id": broken.block_id, "missing_block_id": broken.block_id,
                "bbox_1000": [100, 100, 700, 300],
            }]}
        return {"visuals": []}

    audit = AsyncMock(side_effect=inspect)
    monkeypatch.setattr(visual_audit, "ask_page_structure", audit)
    monkeypatch.setattr(visual_audit, "_render_audit_page", lambda *_: b"page")
    monkeypatch.setattr(visual_audit, "crop_normalized_visual", lambda *_: (b"cropped", 200.0))
    blocks, assets = await visual_audit.audit_html_visuals(SimpleNamespace(), PAPER_ID, [healthy, broken], path)
    assert audit.await_count == 16
    assert len(assets) == 1 and blocks[0] == healthy
    assert blocks[1].block_id == broken.block_id and 'id="score"' in blocks[1].en_html
    assert blocks[1].dom_attrs["visual_source"] == "vlm_crop" and "<svg" not in blocks[1].en_html


@pytest.mark.parametrize("failed_response", [None, {}, {"visuals": [None]}])
async def test_visual_audit_marks_retained_shells_and_retries_failed_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_response: dict | None,
) -> None:
    path = tmp_path / "origin.pdf"
    figure_caption = "Figure 1: Measured experimental results."
    table_caption = "Table 1: Complete experimental data."
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((60, 215), figure_caption)
        page.insert_text((60, 310), table_caption)
        doc.save(path)
    suspect = _figure(1, figure_caption, content='<svg class="ltx_picture"><text>Axis label</text></svg>')
    suspect.dom_attrs.update({visuals.PDF_VISUAL_UNRESOLVED: "miss_bbox", visuals.PDF_VISUAL_PAGE_HINT: "1"})
    native = _text_table(table_caption, ["Complete experimental data"])
    native.block_id, native.order_index = "native_table", 1
    blocks = [suspect, native]
    inspect = AsyncMock(side_effect=[failed_response, {"visuals": []}])
    monkeypatch.setattr(visual_audit, "ask_page_structure", inspect)

    assert visual_audit.is_suspect_svg_block(suspect)
    assert await visual_audit.audit_html_visuals(SimpleNamespace(), PAPER_ID, blocks, path) == (blocks, {})
    audited, assets = await visual_audit.audit_html_visuals(SimpleNamespace(), PAPER_ID, blocks, path)
    inspect.assert_awaited()
    assert inspect.await_args.args[2]["missing_shells"] == [suspect.block_id]
    assert not assets and audited[1] == native
    assert audited[0].en_html == suspect.en_html
    assert audited[0].dom_attrs == {
        "id": "F1", "caption_text": figure_caption, visuals.VISUAL_AUDITED: "true",
    }
    assert not visual_audit.is_suspect_svg_block(audited[0])
    assert await visual_audit.audit_html_visuals(SimpleNamespace(), PAPER_ID, audited, path) == (audited, {})
    assert inspect.await_count == 2
    target = visuals._classify_visual_block(audited, 0)
    assert target is not None
    upgraded = visuals._build_upgraded_block(
        target, paper_id=PAPER_ID, filename="crop.png", content_hash8="12345678",
        display_px=200, visual_source="pdf_crop", pdf_page=1,
    )
    assert visuals.VISUAL_AUDITED not in upgraded.dom_attrs


async def test_pdf_failures_and_text_only_nested_svg_are_replaced_but_native_table_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "origin.pdf"
    caps = (
        "Figure 1: Main experimental results.", "Table 2: Detailed experimental results.",
        "Figure 3: Additional experimental results.", "Figure 4: Visual without a matching caption.",
    )
    with pymupdf.open() as doc:
        page = doc.new_page()
        for i, caption in enumerate(caps[:3]):
            page.insert_text((55, 210 + i * 160), caption)
        doc.save(path)
    figures = [
        _figure(1, caps[0], content='<svg><rect id="panel" width="100" height="80"/></svg>'),
        _figure(3, caps[2], content='<div class="ltx_picture"><svg><text id="label">Lost graph</text></svg></div>'),
        _figure(4, caps[3], content='<svg><path id="other" d="M 0 0 L 50 50"/></svg>'),
    ]
    table = _figure(2, caps[1], content='<table><tr><td>Full data</td></tr></table>')
    table.dom_attrs.update({"id": "T2", "class": "ltx_table"})
    blocks = [figures[0], table, *figures[1:]]
    monkeypatch.setattr(visuals, "_find_crop_rect_in_zone", lambda **_: None)
    aligned, report = visuals.align_blocks_with_pdf_visuals(
        PAPER_ID, blocks, pdf_path=path, data_dir=tmp_path, use_yolo=False,
        target_block_ids={figures[0].block_id, table.block_id, figures[2].block_id},
    )
    assert [item["source"] for item in report.unresolved_targets] == ["miss_bbox", "miss_bbox", "miss_caption"]
    suspects = visual_audit._suspect_pages(path, aligned)
    assert len(suspects) == 1 and set(suspects[0].shells) == {b.block_id for b in figures}
    assert suspects[0].svg_shells == {figures[1].block_id}
    assert set(visual_audit._suspect_pages(
        path, blocks, unresolved_targets=report.unresolved_targets,
    )[0].shells) == set(suspects[0].shells)
    inspect = AsyncMock(return_value={"visuals": [{
        "kind": "figure", "after_block_id": blk.block_id, "missing_block_id": blk.block_id,
        "bbox_1000": [90, 100 + i * 160, 800, 210 + i * 160],
    } for i, blk in enumerate(figures)]})
    monkeypatch.setattr(visual_audit, "ask_page_structure", inspect)
    monkeypatch.setattr(visual_audit, "crop_normalized_visual", lambda *args: (str(args[-1]).encode(), 200.0))
    repaired, assets = await visual_audit.audit_html_visuals(SimpleNamespace(), PAPER_ID, aligned, path)
    by_id = {b.block_id: b for b in repaired}
    assert by_id[table.block_id] == aligned[1] and len(assets) == 3
    for block, anchor in zip(figures, ("panel", "label", "other"), strict=True):
        cropped = by_id[block.block_id]
        assert cropped.dom_attrs["visual_source"] == "vlm_crop" and f'id="{anchor}"' in cropped.en_html
        assert visuals.PDF_VISUAL_UNRESOLVED not in cropped.dom_attrs


@pytest.mark.parametrize("body", [
    '<span class="ltx_tabular"><span class="ltx_tr"><span class="ltx_td ltx_rowspan_3">Score</span></span></span>',
    '<span class="ltx_colspan_4">Score</span>',
    '<table class="ltx_tabular"><tr></tr></table>',
])
async def test_audit_replaces_broken_table_without_replacing_text_figures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str,
) -> None:
    path = tmp_path / "origin.pdf"
    caption = "Table 1: Independent trial scores."
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=700)
        page.insert_text((45, 70), caption)
        page.draw_rect(pymupdf.Rect(50, 90, 400, 180))
        page.insert_text((60, 110), "Score 0.95")
        page.insert_text((45, 350), "Figure 2: Grading instructions.")
        page.insert_text((45, 490), "Table 3: Controls.")
        doc.save(path)
    broken = PaperBlock(
        paper_id=PAPER_ID, block_id="table", order_index=0, kind="paragraph", status="draft",
        dom_attrs={"id": "T1", "text_visual_kind": "table", "caption_text": caption},
        en_html=f'<div id="table-content">{body}</div>', en_text="Score", en_plain="Score",
        draft_zh="分数", draft_zh_html="<p>分数</p>",
    )
    prompt = broken.model_copy(update={
        "block_id": "prompt", "order_index": 1,
        "dom_attrs": {"id": "F2", "text_visual_kind": "figure", "caption_text": "Figure 2: Grading instructions."},
        "en_html": '<div class="ltx_framed_rectangle"><p>Grade each answer.</p></div>',
        "en_text": "Grade each answer.", "en_plain": "Grade each answer.",
    })
    healthy = _figure(3, "Table 3: Controls.", content="<table><tr><td>Baseline</td></tr></table>")
    healthy.dom_attrs.update({"class": "ltx_table", "id": "T3"})
    table_caption = PaperBlock(
        paper_id=PAPER_ID, block_id="caption", order_index=3, kind="caption", dom_tag="figcaption",
        en_html=caption, en_text=caption, en_plain=caption,
    )
    blocks = [broken, prompt, healthy, table_caption]
    suspects = visual_audit._suspect_pages(path, blocks)
    assert len(suspects) == 1
    assert suspects[0].shells == {broken.block_id: ("table", "1")}
    assert set(suspects[0].captions) == {("table", "1")}

    inspect = AsyncMock(return_value={"visuals": [{
        "kind": "table", "after_block_id": "table", "missing_block_id": "table", "bbox_1000": [90, 123, 810, 267],
    }]})
    monkeypatch.setattr(visual_audit, "ask_page_structure", inspect)
    repaired, assets = await visual_audit.audit_html_visuals(SimpleNamespace(), PAPER_ID, blocks, path)
    inspect.assert_awaited_once()
    assert inspect.await_args.args[2]["broken_table_shells"] == ["table"]
    assert repaired[1:] == blocks[1:]
    assert repaired[0].block_id == broken.block_id and repaired[0].dom_attrs["id"] == "T1"
    assert repaired[0].dom_attrs["visual_source"] == "vlm_crop"
    assert repaired[0].status == "skipped" and repaired[0].draft_zh is None
    assert 'id="table-content"' in repaired[0].en_html and body not in repaired[0].en_html
    assert len(assets) == 1 and next(iter(assets.values())).startswith(b"\x89PNG")
    assert visual_audit._suspect_pages(path, repaired) == []


@pytest.mark.parametrize("kind", ["figure", "table"])
async def test_numbered_missing_visual_does_not_replace_unnumbered_shell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str,
) -> None:
    path = tmp_path / "origin.pdf"
    caption = f"{kind.title()} 2: An independent visual."
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((55, 240), caption)
        doc.save(path)
    body = '<span class="ltx_tabular"><span class="ltx_tr"><span class="ltx_td">Other data</span></span></span>'
    shell = _figure(1, "").model_copy(update={
        "dom_attrs": {"id": "unlabelled", "data-missing-visual": "true", "class": f"ltx_{kind}"},
        "en_html": f'<figure id="unlabelled" data-missing-visual="true">{body if kind == "table" else ""}</figure>',
    })
    inspect = AsyncMock(return_value={"visuals": [{
        "kind": kind, "after_block_id": shell.block_id, "caption": caption, "bbox_1000": [80, 90, 790, 250],
    }]})
    monkeypatch.setattr(visual_audit, "ask_page_structure", inspect)
    monkeypatch.setattr(visual_audit, "crop_normalized_visual", lambda *_: (b"crop", 200.0))
    repaired, assets = await visual_audit.audit_html_visuals(SimpleNamespace(), PAPER_ID, [shell], path)
    retained, visual, caption_block = repaired
    assert len(assets) == 1
    assert retained.block_id == shell.block_id and retained.en_html == shell.en_html
    assert visual.block_id != shell.block_id and visual.dom_attrs["visual_source"] == "vlm_crop"
    assert caption_block.en_plain == caption


@pytest.mark.parametrize("use_yolo", [False, True])
def test_local_deepseek_v4_includes_panel_headers_and_keeps_adjacent_figures_separate(
    tmp_path: Path, use_yolo: bool,
) -> None:
    path = Path(__file__).resolve().parents[1] / "data/papers/pap_63cf7bd6e2bc4e30/origin.pdf"
    if not path.is_file():
        pytest.skip("Local DeepSeek-V4 PDF fixture is absent")
    caps = []
    expected = ((40, 8), (43, 11), (43, 12))
    with pymupdf.open(path) as doc:
        for page_no, number in expected:
            text, _ = visuals._extract_page_text_blocks(doc[page_no - 1])
            caps.append(next(block for block in text if block.text.startswith(f"Figure {number} |")))
        fig8_text, _ = visuals._extract_page_text_blocks(doc[39])
        headers = [block.rect for block in fig8_text if (
            "Practical Regime" in block.text or "Frontier Regime" in block.text
            or block.text == "and bounded sampling."
        )]
    blocks = [_figure(number, cap.text) for (_, number), cap in zip(expected, caps, strict=True)]
    _, report = visuals.align_blocks_with_pdf_visuals(
        PAPER_ID, blocks, pdf_path=path, data_dir=tmp_path, use_yolo=use_yolo,
    )
    assert report.pdf_crop_count == len(expected), report.details
    assert {detail["label"]: detail["page"] for detail in report.details} == {
        f"Figure {number}": page for page, number in expected
    }
    crops = {detail["label"]: pymupdf.Rect(detail["rect_pt"]) for detail in report.details}
    figure8 = crops["Figure 8"]
    assert len(headers) == 3 and all(header in figure8 for header in headers)
    assert pymupdf.Rect(79.7, 135.3, 515.6, 181.5) in figure8
    assert figure8.y1 < caps[0].rect.y0
    left, right = crops["Figure 11"], crops["Figure 12"]
    assert pymupdf.Rect(71, 247, 288, 376) in left
    assert pymupdf.Rect(307, 247, 524, 376) in right
    assert left.x1 <= right.x0
    assert left.y1 < caps[1].rect.y0 and right.y1 < caps[2].rect.y0
