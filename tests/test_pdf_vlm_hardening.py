"""Regression tests for PDF geometry and page-wise VLM transcription."""

import io
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import numpy as np
import pymupdf
import pytest
from bs4 import BeautifulSoup
from PIL import Image

from backend.sources import pdf_vlm_parser as parser

_BODY = (
    "Independent measurements confirm that the recorded sequence remains stable "
    "across different conditions and observation periods."
)


def _display_page(doc: pymupdf.Document, rotation: int) -> pymupdf.Page:
    width, height = (320, 500) if rotation in {90, 270} else (500, 320)
    page = doc.new_page(width=width, height=height)
    page.set_rotation(rotation)
    return page


def _display_text(
    page: pymupdf.Page, point: tuple[float, float], text: str, **kwargs: Any,
) -> None:
    page.insert_text(pymupdf.Point(point) * page.derotation_matrix, text, rotate=page.rotation, **kwargs)


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.parametrize("kind", ["figure", "table"])
def test_crop_snaps_to_display_space_ink_and_labels(tmp_path: Path, rotation: int, kind: str) -> None:
    path = tmp_path / "visual.pdf"
    with pymupdf.open() as doc:
        page = _display_page(doc, rotation)
        derotate = page.derotation_matrix
        page.draw_rect(pymupdf.Rect(142, 114, 250, 206) * derotate, color=None, fill=(1, 0, 0))
        raster = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 12, 16), False)
        raster.set_rect(raster.irect, (0, 0, 255))
        page.insert_image(pymupdf.Rect(254, 140, 262, 168) * derotate, pixmap=raster)
        label = "Column header" if kind == "table" else "Axis label"
        _display_text(page, (166, 105), label, fontsize=9, color=(0, 0.7, 0))
        caption = f"{kind.capitalize()} 1: Measurements"
        _display_text(page, (165, 222), caption, fontsize=8, color=(1, 0, 1))
        doc.save(path)

    bounds = pymupdf.Rect(0, 0, 500, 320)
    bbox = [300, 343.75, 504, 656.25]  # A seed that excludes both the blue image and the green label.
    item = {"type": kind, "bbox_1000": bbox, "plain_text": "Experiment values"}
    element, = parser._elements({"elements": [item]}, parser._PageImage(b"", bounds), 1)
    assert element.crop == pymupdf.Rect(150, 110, 252, 210)
    img_bytes, _ = parser._render_crop(path, 1, element.crop, kind)
    with Image.open(io.BytesIO(img_bytes)) as img:
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8).reshape(-1, 3)
    red, green, blue = rgb[:, :3].T
    assert ((red > 220) & (green < 40) & (blue < 40)).any()
    assert ((blue > 220) & (red < 40) & (green < 40)).any()
    assert ((green > 140) & (red < 60) & (blue < 60)).any()
    assert not ((red > 220) & (blue > 220) & (green < 60)).any()


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_equation_label_and_context_use_the_same_display_coordinates(tmp_path: Path, rotation: int) -> None:
    path = tmp_path / "equations.pdf"
    before = "Observations collected before the expression establish the starting conditions."
    after = "The following comparisons use this expression with independent observations."
    with pymupdf.open() as doc:
        page = _display_page(doc, rotation)
        _display_text(page, (380, 42), "(7)")
        _display_text(page, (45, 93), before)
        _display_text(page, (190, 148), "z = x + y")
        _display_text(page, (380, 148), "(7)")
        _display_text(page, (45, 193), after)
        doc.save(path)

    index = parser._pdf_text_index(path)
    page_text = index[1]
    previous, following = [(1, next(b.rect for b in page_text if b.text == text)) for text in (before, after)]
    hit = parser._locate_equation("7", index, previous, following)
    assert hit is not None
    assert hit[0] == 1 and hit[1].x0 == pytest.approx(190)
    assert hit[1].y0 < 148 < hit[1].y1
    clip = parser._equation_clip(path, 1, hit[1], previous, following, page_text)
    assert (clip.y0, clip.y1) == pytest.approx((previous[1].y1, following[1].y0))
    assert clip.contains(hit[1])
    assert clip.contains(next(b.rect for b in page_text if b.text == "z = x + y (7)"))
    assert not clip.intersects(next(b.rect for b in page_text if b.text == "(7)"))


@pytest.mark.parametrize("scanned", [False, True])
def test_rotated_full_page_background_preserves_crisp_text_anchor(tmp_path: Path, scanned: bool) -> None:
    path = tmp_path / "rotated.pdf"
    with pymupdf.open() as doc:
        page = _display_page(doc, 90)
        if scanned:
            image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 25, 16), False)
            image.clear_with(180)
            page.insert_image(page.rect * page.derotation_matrix, pixmap=image, keep_proportion=False)
        _display_text(page, (50, 100), _BODY[:63], fontsize=9)
        _display_text(page, (50, 118), _BODY[63:], fontsize=9)
        doc.save(path)

    prepared = parser._prepare_page(path, 1, anchors=True)
    assert prepared.bounds == pymupdf.Rect(0, 0, 500, 320)
    assert _BODY[:63].strip() in prepared.text_anchor


@pytest.mark.parametrize(
    ("kind", "left", "right", "marked", "expected"),
    [
        ("paragraph", "We ran an experi-", "ment to compare settings.", False, "We ran an experiment to compare settings."),
        ("list_item", "Apply the method to", "$x + y$ before sampling.", False, "Apply the method to $x + y$ before sampling."),
        ("theorem", "The assertion holds", "(including at the boundary).", False, "The assertion holds (including at the boundary)."),
        ("blockquote", "“An incomplete quotation.", "Even after a period.”", True, "“An incomplete quotation. Even after a period.”"),
        ("abstract", "本研究提出一种新的方", "法，并验证效果。", False, "本研究提出一种新的方法，并验证效果。"),
        ("abstract", "我们提出了一种新方法，", "并分析了它的局限。", False, "我们提出了一种新方法，并分析了它的局限。"),
    ],
)
def test_body_element_continuations_ignore_intervening_floats(
    kind: str, left: str, right: str, marked: bool, expected: str,
) -> None:
    page_image = parser._PageImage(b"", pymupdf.Rect(0, 0, 500, 300))
    first = parser._elements({"elements": [
        {"type": kind, "text": left},
        {"type": "footnote", "text": "A footnote."},
    ]}, page_image, 1)
    second = parser._elements({"elements": [
        {"type": "caption", "text": "Figure 3: A caption."},
        {"type": kind, "text": right, "continues_from_prev": marked},
    ]}, page_image, 2)

    merged = parser._merge_pages([first, second])
    assert [(elem.kind, elem.text) for elem in merged] == [
        (kind, expected), ("footnote", "A footnote."), ("caption", "Figure 3: A caption."),
    ]


@pytest.mark.parametrize(
    ("kind", "left", "right"),
    [
        ("paragraph", "这是独立的一段。", "这也是独立的一段。"),
        ("list_item", "1. First item", "(2) a separate item"),
        ("list_item", "a) First item", "b) a separate item"),
        ("paragraph", "An unfinished paragraph", "A distinct paragraph begins here."),
    ],
)
def test_distinct_body_elements_stay_separate(kind: str, left: str, right: str) -> None:
    merged = parser._merge_pages([[parser._Element(kind, 1, left)], [parser._Element(kind, 2, right)]])
    assert [elem.text for elem in merged] == [left, right]


@pytest.mark.parametrize("continued_id", ["box-1", "box-2", ""])
def test_callout_continuation_reuses_id_and_title(tmp_path: Path, continued_id: str) -> None:
    leading = parser._Element("paragraph", 1, _BODY, box_id="box-1", box_title="Operating instructions")
    repeated_title = [
        parser._Element("heading", 2, "Operating instructions", box_id=continued_id),
    ] if continued_id else []
    continuation = parser._Element(
        "list_item", 2, "Check the instrument after updating the settings.",
        box_id=continued_id, continues_from_prev=True,
    )
    new_box = parser._Element("paragraph", 3, _BODY, box_id="box-1", box_title="Verification steps")
    elements = parser._merge_pages([[leading], [*repeated_title, continuation], [new_box]])
    result = parser._build_document("test", elements, tmp_path, None)

    assert result.failure_reason is None
    assert [block.en_plain for block in result.blocks] == [
        "Operating instructions", _BODY, continuation.text, "Verification steps", _BODY,
    ]
    assert [block.dom_attrs["callout_id"] for block in result.blocks] == [
        "callout-0001", "callout-0001", "callout-0001", "callout-0002", "callout-0002",
    ]
    assert [block.dom_attrs.get("callout_role") for block in result.blocks] == [
        "title", None, None, "title", None,
    ]


def test_callout_can_continue_with_a_table(tmp_path: Path) -> None:
    page_image = parser._PageImage(b"", pymupdf.Rect(0, 0, 500, 300))
    next_page = parser._elements({"elements": [
        {"type": "table", "markdown": "| Sample | Count |\n| --- | --- |\n| A | 1 |",
         "box_id": "new-local-id", "continues_from_prev": True},
        {"type": "paragraph", "text": _BODY, "box_id": "new-local-id"},
    ]}, page_image, 2)
    previous = parser._Element("paragraph", 1, _BODY, box_id="old-local-id")
    result = parser._build_document("test", parser._merge_pages([[previous], next_page]), tmp_path, None)
    assert result.failure_reason is None
    assert [block.kind for block in result.blocks] == ["paragraph", "passthrough", "paragraph"]
    assert {block.dom_attrs["callout_id"] for block in result.blocks} == {"callout-0001"}


@pytest.mark.parametrize("header", ["Appendix Contents", "Table of Contents", "附录目录："])
def test_explicit_appendix_contents_are_stripped_after_real_sections(header: str) -> None:
    before = parser._Element("heading", 1, "1 Introduction")
    body = parser._Element("paragraph", 2, _BODY)
    after = parser._Element("heading", 8, "A.1 Evaluation procedure")
    contents = [
        parser._Element("heading", 6, header),
        parser._Element("paragraph", 6, "评估方法 . . .  8"),
        parser._Element("paragraph", 7, "补充材料 … 10"),
    ]
    merged = parser._merge_pages([[before], [body], contents[:2], contents[2:], [after]])
    assert parser._strip_printed_contents(merged) == [before, body, after]


def test_multiline_contents_and_late_prose_table_guards() -> None:
    real_content = [
        parser._Element("heading", 1, "1 Introduction"),
        parser._Element("heading", 3, "Contents"),
        parser._Element("list_item", 3, "1 Inspect the results in run 4"),
        parser._Element("list_item", 3, "2 Repeat the analysis for sample 7"),
        parser._Element("paragraph", 4, "Unnamed item ... 5"),
        parser._Element("paragraph", 4, "Another unnamed item ... 6"),
        parser._Element("heading", 5, "Table of Contents"),
        parser._Element("table", 5, rows=[["Name", "Page"], ["Setting A", "4"], ["Setting B", "5"]]),
        parser._Element("heading", 6, "Contents"),
        parser._Element("paragraph", 6, "This one row ... 3"),
        parser._Element("paragraph", 6, _BODY),
        parser._Element("heading", 7, "Appendix Contents", box_id="box-1"),
        parser._Element("list_item", 7, "Prompt question . . . 1", box_id="box-1"),
        parser._Element("list_item", 7, "Prompt response . . . 2", box_id="box-1"),
    ]
    inline = parser._Element("paragraph", 8, "Appendix Contents:\nA Baselines .... 9\nB Sensitivity ... 10")
    assert parser._strip_printed_contents([*real_content, inline]) == real_content


def test_bibliography_anchors_citations_and_translation_placeholders(tmp_path: Path) -> None:
    text = (
        "See [1], [1, 2], and [1–3]. Missing [9], mixed [3, 9], and incomplete [1–9]. "
        "Keep `a[1]`, $a_{[2]}$, ``a[3] + '`'``, and $$A[1]$$ as code or math. "
        "也可参阅[2]。"
    )
    elements = [
        parser._Element("paragraph", 1, text),
        parser._Element("paragraph", 1, _BODY),
        parser._Element("table", 1, rows=[["Prior results"], ["Method [2]"]]),
        parser._Element("bibliography", 2, "[3] C. Reader. Survey. https://papers.example/survey.pdf"),
        parser._Element("bibliography", 2, "[1] A. Reader. Experiment.\n2. B. Reader. Analysis."),
        parser._Element("bibliography", 3, "D. Reader. Unnumbered experiment."),
    ]
    result = parser._build_document("test", elements, tmp_path, None)
    assert result.failure_reason is None
    dom = BeautifulSoup("".join(block.en_html for block in result.blocks), "lxml")
    assert [item["id"] for item in dom.select(".ltx_bibliography .ltx_bibitem")] == [
        "bib.bib3", "bib.bib1", "bib.bib2", "bib.bib4",
    ]
    assert dom.find(id="bib.bib3").a["href"] == "https://papers.example/survey.pdf"
    assert [
        [anchor["href"] for anchor in cite.select("a.ltx_ref")]
        for cite in dom.select("cite.ltx_cite")
    ] == [
        ["#bib.bib1"], ["#bib.bib1", "#bib.bib2"], ["#bib.bib1", "#bib.bib2", "#bib.bib3"],
        ["#bib.bib2"], ["#bib.bib2"],
    ]
    assert dom.select("cite.ltx_cite")[2].get_text() == "[1, 2, 3]"
    assert "Missing [9], mixed [3, 9], and incomplete [1–9]" in dom.get_text()
    assert [code.get_text() for code in dom.find_all("code")] == ["a[1]", "a[3] + '`'"]
    assert [math["data-latex"] for math in dom.select(".pf-math")] == ["a_{[2]}", "A[1]"]
    assert [p.kind for p in result.blocks[0].placeholders].count("cite") == 4
    assert "Missing [9], mixed [3, 9], and incomplete [1–9]" in result.blocks[0].en_text


async def test_vlm_parse_repairs_citations_once_before_outline_alignment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "origin.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((50, 50), _BODY)
        doc.set_toc([[1, "1 Results [1, 2]", 1]])
        doc.save(path)

    elements = [
        parser._Element("heading", 1, "1 Results [1-2]"),
        parser._Element("paragraph", 1, _BODY + " See [1]."),
        parser._Element("paragraph", 1, _BODY),
        parser._Element("bibliography", 1, "[1] A. Reader. Experiment.\n[2] B. Reader. Analysis."),
    ]
    payload = {"elements": [{"type": elem.kind, "text": elem.text} for elem in elements]}
    normalize = Mock(wraps=parser.normalize_citations)
    repair = AsyncMock(wraps=parser.repair_citations)
    monkeypatch.setattr(parser, "_ask", AsyncMock(return_value=(payload, "offline")))
    monkeypatch.setattr(parser, "normalize_citations", normalize)
    monkeypatch.setattr(parser, "repair_citations", repair)

    parsed = await parser.parse_pdf_with_vlm(
        "test", path, llm_client=AsyncMock(), settings=parser.Settings(), data_dir=tmp_path,
    )
    assert parsed.failure_reason is None
    normalize.assert_not_called()
    repair.assert_awaited_once()
    assert [item.title_en for item in parsed.toc] == ["1 Results [1, 2]"]

    direct = parser._build_document("test", elements, tmp_path, None)
    normalize.assert_called_once()
    assert parsed.blocks == direct.blocks
    assert parsed.toc == direct.toc
    assert [item.kind for item in direct.blocks[1].placeholders] == ["cite"]


def test_ambiguous_bibliography_labels_do_not_become_targets(tmp_path: Path) -> None:
    elements = [
        parser._Element("paragraph", 1, _BODY + " Compare [1], [2], and [3]."),
        parser._Element("paragraph", 1, _BODY),
        parser._Element("bibliography", 2, "A. Reader. Unnumbered.\n[1] B. Reader. First."),
        parser._Element("bibliography", 3, "[01] C. Reader. Another first.\n[3] D. Reader. Third."),
    ]
    result = parser._build_document("test", elements, tmp_path, None)
    repeat = parser._build_document("test", elements, tmp_path, None)
    assert [block.en_html for block in result.blocks] == [block.en_html for block in repeat.blocks]
    dom = BeautifulSoup("".join(block.en_html for block in result.blocks), "lxml")
    assert [a["href"] for a in dom.select("cite a")] == ["#bib.bib3"]
    ids = [entry["id"] for entry in dom.select(".ltx_bibitem")]
    assert len(set(ids)) == len(ids) == 4


@pytest.mark.parametrize(
    ("text", "currency", "latex"),
    [
        ("A budget of $50 yields $x + y$.", "$50 yields ", ["x + y"]),
        ("A budget of $50 yields$x + y$.", "$50 yields", ["x + y"]),
        (r"Pay $1,250.50, then apply$\theta$ to the estimate.", "$1,250.50, then apply", [r"\theta"]),
        ("The range is $15 to $50.", "$15 to $50", []),
        (r"At \$50, compute $2x + 1$, $50$, and $2 \mathrm{m}$.", r"\$50", ["2x + 1", "50", r"2 \mathrm{m}"]),
    ],
)
def test_currency_stays_text_and_numeric_math_is_preserved(text: str, currency: str, latex: list[str]) -> None:
    dom = BeautifulSoup(parser._inline_html(text), "lxml")
    assert currency in dom.get_text()
    assert [math["data-latex"] for math in dom.select(".pf-math")] == latex


def test_table_math_pipes_and_multiline_display_are_preserved() -> None:
    rows = parser._table_rows(
        r"| Norm | Conditional | Literal |" "\n"
        r"|-|:---|--:|" "\n"
        r"| $\|x\|_2$ | $P(y|x)$ | A \| B |"
    )
    assert rows == [["Norm", "Conditional", "Literal"], [r"$\|x\|_2$", "$P(y|x)$", "A | B"]]
    markup = BeautifulSoup(parser._inline_html("A budget of $10M ($x=5$).\n$$a=1\n+b$$"), "lxml")
    assert "$10M" in markup.get_text()
    assert [node["data-latex"] for node in markup.select(".pf-math")] == ["x=5", "a=1\n+b"]
    assert markup.select_one('[data-display="block"]')


def test_bibliography_splits_author_year_entries_and_keeps_wrapped_years() -> None:
    entry = parser._Element("bibliography", 1, (
        "[1] Ada Reader. An earlier study.\n2024.\n"
        "[2] Ben Reader. A later study.\n"
        "Chen, A., & Bell, B. (2025). An unnumbered article.\n"
        "Ng, D. 2026. An unnumbered follow-up."
    ))
    dom = BeautifulSoup(parser._bibliography_html([entry])[0], "lxml")
    items = dom.select(".ltx_bibitem")
    assert len(items) == 4
    assert items[0].get_text().endswith("2024.")
    assert [item.get_text().split()[0] for item in items] == ["[1]", "[2]", "Chen,", "Ng,"]


def test_preamble_timeline_and_split_callout_prose() -> None:
    timeline = [parser._Element("list_item", 1, f"{n}. Instrument released in {2020+n}") for n in range(1, 4)]
    box = parser._Element("paragraph", 2, "We ran an experi-", box_id="a")
    continuation = parser._Element("paragraph", 3, "ment within the same box.", box_id="b", continues_from_prev=True)
    merged = parser._merge_pages([timeline, [box], [continuation]])
    assert parser._strip_printed_contents(merged) == [*timeline, box]
    assert box.text == "We ran an experiment within the same box."


def test_rotated_table_clip_falls_back_to_native_text_and_keeps_line_bounds(tmp_path: Path) -> None:
    path = tmp_path / "table.pdf"
    with pymupdf.open() as doc:
        page = _display_page(doc, 270)
        box = pymupdf.Rect(55, 90, 390, 160)
        page.draw_rect(box * page.derotation_matrix, color=(0, 0, 0))
        _display_text(page, (65, 109), "Configuration Accuracy Throughput", fontsize=10)
        _display_text(page, (65, 130), "Baseline 89.5 150", fontsize=10)
        _display_text(page, (65, 185), "A following body paragraph.", fontsize=10)
        blocks, _ = parser._display_text_blocks(page)
        assert all(block.rect.contains(rect) for block in blocks for rect in block.line_rects)
        assert any(rect.y0 < 109 < rect.y1 for block in blocks for rect in block.line_rects)
        doc.save(path)

    image = parser._PageImage(b"", pymupdf.Rect(0, 0, 500, 320))
    elements = parser._elements({"elements": [{"type": "Table", "bbox_1000": [110, 281, 780, 500]}]}, image, 1)
    parser._stage_page_crops(path, elements, tmp_path)
    assert "Baseline 89.5 150" in elements[0].text
    assert "following" not in elements[0].text and elements[0].raster[0].is_file()


def test_split_page_keeps_column_reading_order_and_overlap() -> None:
    def elem(text: str, column: str = "") -> parser._Element:
        return parser._Element("paragraph", 1, text, column=column)

    shared = "Shared paragraph in the overlap."
    top = [elem("Full width header."), elem("Top left.", "left"), elem(shared, "left"), elem("Top right.", "right")]
    bottom = [
        elem(shared, "left"), elem("Bottom left.", "left"), elem("Bottom right.", "right"), elem("Full width footer."),
    ]
    result = parser._merge_page_halves(top, bottom, pymupdf.Rect(0, 200, 500, 300))
    assert [item.text for item in result] == [
        "Full width header.", "Top left.", shared, "Bottom left.", "Top right.", "Bottom right.", "Full width footer.",
    ]
