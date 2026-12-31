"""Regression coverage for recoverable visuals and the post-alignment quality gate."""

from __future__ import annotations

import io
import tarfile
from collections import Counter
from pathlib import Path

import httpx
import pymupdf
import pytest
from bs4 import BeautifulSoup

from backend.config import get_paper_assets_dir
from backend.schemas import PaperBlock, QualityReport, TocItem
from backend.sources import (
    ArxivRateLimiter,
    ResolvedInput,
    acquire_paper_sources,
    align_blocks_with_pdf_visuals,
    extract_blocks_and_quality,
    has_unupgraded_visual_blocks,
    reconcile_toc_with_blocks,
)
from backend.sources.fetcher import _defer_html_assets, _solidify_pending_assets
from backend.sources.integrity import verify_cross_source_integrity
from backend.sources.pymupdf_lock import PYMUPDF_LOCK
from backend.sources.tex_engine import extract_tex_structure

PAPER_ID = "pap_integrity"
HTML_URL = "https://arxiv.org/html/2501.00001v1"
PDF_URL = "https://arxiv.org/pdf/2501.00001v1.pdf"
CAPTION = "A detailed architecture diagram with labeled components."


def _html(body: str) -> str:
    return f"""<article class="ltx_document">
    <h1 class="ltx_title_document">A study of systems</h1>
    <section class="ltx_section" id="S1">
    <h2 class="ltx_title_section">1 Introduction</h2>
    <p>We evaluate a new method for coordinating distributed workloads.</p>
    {body}</section></article>"""


def _extract(body: str):
    return extract_blocks_and_quality(PAPER_ID, _html(body), source_kind="arxiv_html")[0]


async def _public_dns(_host: str, _port: int) -> list[str]:
    return ["93.184.216.34"]


async def _extract_with_assets(
    body: str, tmp_path: Path, client: httpx.AsyncClient,
) -> tuple[str, list[PaperBlock], QualityReport]:
    assets = get_paper_assets_dir(PAPER_ID, data_dir=tmp_path)
    fetch = {"client": client, "resolver": _public_dns, "rate_limiter": ArxivRateLimiter(0)}
    html, _, pending = await _defer_html_assets(
        PAPER_ID, _html(body), HTML_URL, assets_dir=assets, css_cache_dir=None, **fetch,
    )
    blocks, _, report = extract_blocks_and_quality(PAPER_ID, html, source_kind="arxiv_html")
    await _solidify_pending_assets(PAPER_ID, blocks, pending, report, assets_dir=assets, **fetch)
    return html, blocks, report


def _draw_figure(page: pymupdf.Page, caption: str) -> None:
    page.draw_rect(pymupdf.Rect(110, 90, 490, 210), color=(0.1, 0.3, 0.8), fill=(0.9, 0.95, 1.0))
    page.insert_text((180, 155), "Architecture diagram", fontsize=12)
    page.insert_text((108, 235), caption, fontsize=9)


def _tex_archive(path: Path, files: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as archive:
        for name, content in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    return path


@pytest.mark.parametrize("abstract_id", ["abstract", "abstract1"])
def test_toc_reconciliation_uses_body_anchors_order_labels_and_counts(abstract_id: str) -> None:
    blocks, toc, _ = extract_blocks_and_quality(PAPER_ID, f"""
        <article>
          <h1 class="ltx_title_document">Study of systems</h1>
          <h2>摘要</h2>
          <div class="ltx_abstract" id="{abstract_id}">
            <h6 class="ltx_title_abstract">Abstract</h6>
            <p>First abstract paragraph.</p><p>Second abstract paragraph.</p>
          </div>
          <section id="methods">
            <h2>Study of <math alttext="x_i"><mi>x</mi></math></h2>
            <p>A translated paragraph.</p><p>A paragraph awaiting translation.</p>
            <pre>not translatable</pre>
            <h3>Measurements</h3><h4>Samples</h4><h5>Not in the rail</h5>
          </section>
        </article>
    """, source_kind="arxiv_html")
    first_abs, second_abs = (b for b in blocks if b.kind == "abstract")
    _, methods, measurements, samples, _ = (b for b in blocks if b.kind == "heading")
    assert [(item.first_block_id, item.level) for item in toc] == [
        (first_abs.block_id, 1), (methods.block_id, 1), (measurements.block_id, 2), (samples.block_id, 3),
    ]
    assert (toc[0].section_id, toc[0].title_en, toc[0].title_zh) == (abstract_id, "Abstract", "摘要")
    assert methods.en_plain == "Study of x_i"
    methods.en_plain = '  Study  of   $x_i$  <ph id="missing"/>  '
    methods.draft_zh = "旧标题"
    methods.polished_zh = '  研究  <ph id="0"/>  '
    methods.active_zh_version = "polished"
    second_abs.draft_zh = "译文"
    translated, pending = (b for b in blocks if b.kind == "paragraph")
    translated.draft_zh = "已有译文"
    pending.draft_zh = "  "

    reconciled = reconcile_toc_with_blocks(blocks[::-1], [
        TocItem(section_id=abstract_id, title_en="Abstract", first_block_id="old_abstract", total_count=99),
        TocItem(section_id="ghost", title_en="Ghost", first_block_id="deleted_block"),
        TocItem(section_id="old_methods", title_en="Old methods", title_zh="旧目录标题", first_block_id=methods.block_id),
        TocItem(section_id=measurements.section_id, title_en="Old measurements", title_zh="测量"),
    ])
    assert [
        (item.section_id, item.first_block_id, item.level, item.title_en, item.title_zh,
         item.total_count, item.translated_count)
        for item in reconciled
    ] == [
        (abstract_id, first_abs.block_id, 1, "Abstract", "摘要", 2, 1),
        ("methods", methods.block_id, 1, "Study of x_i", "研究 x_i", 3, 2),
        (measurements.section_id, measurements.block_id, 2, "Measurements", "测量", 1, 0),
        (samples.section_id, samples.block_id, 3, "Samples", None, 2, 0),
    ]


def test_toc_keeps_each_heading_when_section_ids_are_reused_or_missing() -> None:
    blocks = [
        PaperBlock(
            paper_id=PAPER_ID, block_id=f"b_{i}", order_index=i, kind="heading", section_id=section_id,
            en_html="", en_plain=text, en_text=text,
        )
        for i, (section_id, text) in enumerate([
            ("shared", "First"), ("shared", '<ph id="removed"/>'), (None, "Third"), ("section-b_1", "Fourth"),
        ])
    ]
    old = [
        TocItem(section_id="old", first_block_id="b_1", title_en="Second", title_zh="第二节"),
    ]
    toc = reconcile_toc_with_blocks(blocks, old)
    assert [item.section_id for item in toc] == ["shared", "section-b_1-2", "section-b_2", "section-b_1"]
    assert [(item.first_block_id, item.title_en) for item in toc] == [
        ("b_0", "First"), ("b_1", "Second"), ("b_2", "Third"), ("b_3", "Fourth"),
    ]
    assert toc[1].title_zh == "第二节"
    assert reconcile_toc_with_blocks(blocks, toc) == toc


async def test_image_objects_are_mirrored_and_svg_is_sanitized(tmp_path: Path) -> None:
    raw_svg = b'''<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">
      <script>alert(1)</script><foreignObject><div>unsafe</div></foreignObject>
      <rect width="24" height="24" onload="alert(1)"/>
      <image xlink:href="https://example.org/track.png"/>
    </svg>'''
    requested: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        if request.url.path.endswith("/plot.svg"):
            return httpx.Response(200, content=raw_svg, headers={"Content-Type": "image/svg+xml"})
        return httpx.Response(404)

    body = """
    <figure id="S1.F1"><object id="S1.F1.g1" class="ltx_graphics" width="24" height="24"
       style="aspect-ratio:1" alt="diagram" type="image/svg+xml" data="plots/plot.svg"
       onload="alert(1)"><script>alert(1)</script></object><figcaption>Figure 1: Diagram.</figcaption></figure>
    <figure id="S1.F2"><embed type="image/svg+xml" src="plots/plot.svg"><figcaption>Figure 2: Diagram.</figcaption></figure>
    <figure id="S1.F3"><object data="plots/missing.png"></object><figcaption>Figure 3: Missing.</figcaption></figure>
    <object type="text/html" data="viewer.html"><p>Unsafe fallback</p></object>
    """
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        _, blocks, result = await _extract_with_assets(body, tmp_path, client)
    assert sorted(requested) == ["https://arxiv.org/html/plots/missing.png", "https://arxiv.org/html/plots/plot.svg"]
    assert (result.assets_saved, result.assets_failed) == (1, 1)
    saved_svg, = get_paper_assets_dir(PAPER_ID, data_dir=tmp_path).glob("*.svg")
    clean_svg = saved_svg.read_text()
    assert "<rect" in clean_svg
    assert not any(s in clean_svg for s in ("script", "foreignObject", "onload", "track.png"))
    assert all("<object" not in b.en_html and "<embed" not in b.en_html for b in blocks)
    by_anchor = {b.dom_attrs.get("id"): b for b in blocks}
    for anchor in ("S1.F1", "S1.F2"):
        img = BeautifulSoup(by_anchor[anchor].en_html, "lxml").img
        assert img is not None and img["src"] == f"/api/papers/{PAPER_ID}/assets/{saved_svg.name}"
    img = BeautifulSoup(by_anchor["S1.F1"].en_html, "lxml").img
    assert img is not None and img.attrs == {
        "src": f"/api/papers/{PAPER_ID}/assets/{saved_svg.name}", "id": "S1.F1.g1",
        "class": ["ltx_graphics"], "width": "24", "height": "24", "style": "aspect-ratio:1", "alt": "diagram",
    }
    assert by_anchor["S1.F3"].dom_attrs["data-missing-visual"] == "true"


@pytest.mark.parametrize("use_tex", [True, False])
async def test_pdf_object_and_empty_visuals_survive_extraction_and_recover(
    tmp_path: Path, use_tex: bool,
) -> None:
    body = f"""
    <p>See <a class="ltx_ref" href="#S1.F1">Figure 1</a>.</p>
    <figure id="S1.F1" class="ltx_figure">
      <object id="S1.F1.g1" type="application/pdf" data="plots/vector"></object>
      <figcaption>Figure 1: {CAPTION}</figcaption>
    </figure>
    <figure id="S1.F2"></figure>
    <figure></figure>
    <table id="S1.T1"><caption>Table 1: Empty data table.</caption><tbody></tbody></table>
    <div id="S1.alg" class="ltx_float_algorithm"><div class="ltx_caption">Algorithm 1: Search.</div></div>
    """
    async with httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: pytest.fail(f"Unexpected PDF object download: {request.url}")
    )) as client:
        html, blocks, _ = await _extract_with_assets(body, tmp_path, client)
    assert 'data-missing-visual="pdf_object"' in html
    marked = [b for b in blocks if b.dom_attrs.get("data-missing-visual") == "true"]
    assert [b.dom_attrs.get("id") for b in marked] == ["S1.F1", "S1.F2", "S1.T1", "S1.alg"]
    assert marked[0].dom_attrs["caption_text"] == f"Figure 1: {CAPTION}"
    assert marked[0].dom_attrs["class"] == "ltx_figure"

    pdf_path = tmp_path / "original.pdf"
    with pymupdf.open() as pdf:
        _draw_figure(pdf.new_page(), f"Figure 1: {CAPTION}")
        pdf.save(pdf_path)
    tex_path = None
    if use_tex:
        tex_path = _tex_archive(tmp_path / "source.tar.gz", {
            "main.tex": (
                rf"\documentclass{{article}}\begin{{document}}\begin{{figure}}"
                rf"\includegraphics{{plot.pdf}}\caption{{{CAPTION}}}\end{{figure}}\end{{document}}"
            ).encode(),
            "plot.pdf": pdf_path.read_bytes(),
        })
    aligned, report = align_blocks_with_pdf_visuals(
        PAPER_ID, blocks, pdf_path=pdf_path, tex_archive_path=tex_path, data_dir=tmp_path, use_yolo=False,
    )
    assert report.upgraded_count == 1
    recovered = next(b for b in aligned if b.block_id == marked[0].block_id)
    assert recovered.dom_attrs["visual_source"] == ("tex_asset" if use_tex else "pdf_crop")
    assert 'id="S1.F1"' in recovered.en_html and 'id="S1.F1.g1"' in recovered.en_html
    assert "data-missing-visual" not in recovered.dom_attrs and "data-missing-visual" not in recovered.en_html
    assert [b.block_id for b in aligned] == [b.block_id for b in blocks]
    asset = get_paper_assets_dir(PAPER_ID, data_dir=tmp_path) / recovered.dom_attrs["visual_asset"]
    raw = asset.read_bytes()
    assert raw[:4] == b"RIFF" and raw[8:12] == b"WEBP"


def test_orphan_captions_get_new_ids_in_document_order_and_keep_existing_content(tmp_path: Path) -> None:
    blocks = _extract(f"""
      <p>See <a class="ltx_ref" href="#S1.F8">the architecture diagram</a>.</p>
      <figcaption><span class="ltx_tag_figure"><span id="S1.F8.3">Figure 8</span>:</span> {CAPTION}</figcaption>
      <figcaption><p><span id="S1.T4.3">Table 4</span>: Benchmark results.</p><p>Additional measurements.</p></figcaption>
    """)
    blocks[-1] = blocks[-1].model_copy(update={"block_id": "b_0100", "draft_zh": "已翻译", "version": 7})
    issues = verify_cross_source_integrity(PAPER_ID, blocks, data_dir=tmp_path)
    assert any(i.code == "orphan_caption" and i.count == 2 for i in issues)
    assert has_unupgraded_visual_blocks(blocks)
    pdf_path = tmp_path / "original.pdf"
    with pymupdf.open() as pdf:
        _draw_figure(pdf.new_page(), f"Figure 8: {CAPTION}")
        pdf.save(pdf_path)
    aligned, report = align_blocks_with_pdf_visuals(
        PAPER_ID, blocks, pdf_path=pdf_path, data_dir=tmp_path, use_yolo=False,
    )
    assert report.pdf_crop_count == 1
    old_ids = {b.block_id for b in blocks}
    assert [b for b in aligned if b.block_id in old_ids] == [
        original.model_copy(update={"order_index": current.order_index})
        for original, current in zip(blocks, (b for b in aligned if b.block_id in old_ids), strict=True)
    ]
    assert [b.order_index for b in aligned] == list(range(len(aligned)))
    figure, table = [b for b in aligned if b.block_id not in old_ids]
    assert (figure.block_id, table.block_id) == ("b_0101", "b_0102")
    assert figure.dom_attrs["id"] == "S1.F8" and table.dom_attrs["id"] == "S1.T4"
    assert aligned[figure.order_index + 1].en_plain.startswith("Figure 8")
    assert aligned[table.order_index - 1].en_plain == "Additional measurements."
    assert table.dom_attrs["data-missing-visual"] == "true"
    assert not {"orphan_caption", "dangling_internal_ref"} & {
        issue.code for issue in verify_cross_source_integrity(PAPER_ID, aligned, data_dir=tmp_path)
    }
    again, _ = align_blocks_with_pdf_visuals(PAPER_ID, aligned, data_dir=tmp_path, use_yolo=False)
    assert again == aligned


def test_latexml_subfigure_captions_belong_to_one_visual(tmp_path: Path) -> None:
    blocks = _extract("""
      <figure id="S1.F1" class="ltx_figure">
        <figure id="S1.F1a"><svg><rect/></svg><figcaption>(a) Left</figcaption></figure>
        <figure id="S1.F1b"><svg><circle/></svg><figcaption>(b) Right</figcaption></figure>
        <figcaption><span class="ltx_tag_figure"><span id="S1.F1.3">Figure 1</span>:</span>
          Overall architecture.</figcaption>
      </figure>
    """)
    visual, = [b for b in blocks if b.kind == "passthrough"]
    assert visual.dom_attrs["caption_text"] == "Figure 1: Overall architecture."
    assert [b.en_plain for b in blocks if b.kind == "caption"] == [
        "(a) Left", "(b) Right", "Figure 1: Overall architecture.",
    ]
    aligned, _ = align_blocks_with_pdf_visuals(PAPER_ID, blocks, data_dir=tmp_path, use_yolo=False)
    assert aligned == blocks
    assert verify_cross_source_integrity(PAPER_ID, aligned, data_dir=tmp_path) == []


async def test_pdf_object_uses_its_fallback_image(tmp_path: Path) -> None:
    pdf_object = """
      <figure><object id="surrogate" type="application/pdf" data="plot.pdf">
        <div><img src="fallback.svg" alt="Fallback plot"></div>
      </object><figcaption>Figure 1: A plot.</figcaption></figure>
    """

    def respond(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://arxiv.org/html/fallback.svg"
        return httpx.Response(
            200, content=b'<svg xmlns="http://www.w3.org/2000/svg"><rect width="20" height="20"/></svg>',
            headers={"Content-Type": "image/svg+xml"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        _, blocks, result = await _extract_with_assets(pdf_object, tmp_path, client)
    dom = BeautifulSoup("".join(block.en_html for block in blocks), "lxml")
    assert dom.object is None and dom.img is not None
    assert dom.img["id"] == "surrogate"
    assert dom.img["src"].startswith(f"/api/papers/{PAPER_ID}/assets/")
    assert result.assets_saved == 1
    assert verify_cross_source_integrity(
        PAPER_ID, blocks, data_dir=tmp_path,
    ) == []


@pytest.mark.parametrize("other_shape", ["", "<rect/>"])
def test_empty_svg_image_marks_the_visual_missing(other_shape: str) -> None:
    blocks = _extract(f'<figure><svg>{other_shape}<image href=" " xlink:href=""/></svg></figure>')
    if not other_shape:
        assert not any(b.kind == "passthrough" for b in blocks)
    blocks = _extract(f'<figure id="S1.F1"><svg>{other_shape}<image href=" "/></svg></figure>')
    visual, = [b for b in blocks if b.kind == "passthrough"]
    assert visual.dom_attrs["data-missing-visual"] == "true"
    assert 'data-missing-visual="true"' in visual.en_html


def test_integrity_clean_html_agrees_with_expanded_tex_and_pdf(tmp_path: Path) -> None:
    assets = get_paper_assets_dir(PAPER_ID, data_dir=tmp_path)
    assets.mkdir(parents=True)
    (assets / "plot.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"><rect width="1" height="1"/></svg>')
    tex_path = _tex_archive(tmp_path / "source.tar.gz", {
        "main.tex": br"""\documentclass{article}
        \newcommand{\other}{\begin{figure}}
        \begin{document}\section{Introduction}\input{visuals}\end{document}
        \section{Unreachable}\begin{figure}""",
        "visuals.tex": br"""% \begin{table}\section{Commented}
        \begin{figure*}\end{figure*}
        \begin{verbatim}\begin{figure}\section{Not A Section}\end{verbatim}""",
        "unused.tex": br"\section{Other}\begin{table}\end{table}",
    })
    pdf_path = tmp_path / "original.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        _draw_figure(page, f"Figure 1: {CAPTION}")
        page.insert_text((72, 430), "Figure 2 shows another comparison discussed in the text.", fontsize=11)
        pdf.save(pdf_path)
    blocks = _extract(f"""
      <p><a class="ltx_ref" href="#S1.F1">The figure</a> is in <a class="ltx_ref" href="#S1">Section 1</a>.</p>
      <figure id="S1.F1"><img src="/api/papers/{PAPER_ID}/assets/plot.svg?v=abcd">
        <figcaption>Figure 1: {CAPTION}</figcaption></figure>
    """)
    assert verify_cross_source_integrity(
        PAPER_ID, blocks, tex_source_path=tex_path, origin_pdf_path=pdf_path, data_dir=tmp_path,
    ) == []


def test_integrity_reuses_alignment_scan_and_rescans_if_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = tmp_path / "original.pdf"
    with pymupdf.open() as pdf:
        _draw_figure(pdf.new_page(), f"Figure 1: {CAPTION}")
        _draw_figure(pdf.new_page(), "Figure 2: Unrepresented output series.")
        pdf.set_toc([[1, "Introduction", 1]])
        pdf.save(pdf_path)
    blocks = _extract(f'<figure><figcaption>Figure 1: {CAPTION}</figcaption></figure>')
    scan = {}
    aligned, report = align_blocks_with_pdf_visuals(
        PAPER_ID, blocks, pdf_path=pdf_path, data_dir=tmp_path, use_yolo=False, pdf_scan_out=scan,
    )
    assert report.upgraded_count == 1
    assert scan["page_count"] == 2 and scan["outline"] == [[1, "Introduction", 1]]
    expected = verify_cross_source_integrity(
        PAPER_ID, aligned, origin_pdf_path=pdf_path, data_dir=tmp_path,
        pdf_scan_cache={**scan, "page_text_blocks": {1: scan["page_text_blocks"][1]}},
    )
    assert [issue.code for issue in expected] == ["pdf_visual_gap"]

    def unexpected_open(*args, **kwargs):
        pytest.fail("A complete alignment scan should avoid reopening the PDF")

    monkeypatch.setattr("backend.sources.integrity.open_pdf", unexpected_open)
    assert verify_cross_source_integrity(
        PAPER_ID, aligned, origin_pdf_path=pdf_path, data_dir=tmp_path, pdf_scan_cache=scan,
    ) == expected


def test_integrity_warns_for_an_isolated_missing_visual_and_bad_assets(tmp_path: Path) -> None:
    assets = get_paper_assets_dir(PAPER_ID, data_dir=tmp_path)
    assets.mkdir(parents=True)
    (assets / "empty.png").touch()
    blocks = _extract(f"""
      <p>Compare <a class="ltx_ref" href="#lost%2Eanchor">the other section</a>.</p>
      <figure id="S1.F1"><img><img src="/api/papers/{PAPER_ID}/assets/empty.png">
      <img src="/api/papers/{PAPER_ID}/assets/nonexistent.png">
      <figcaption>Figure 1: The only figure.</figcaption></figure>
      <svg><image href="data:image/png;base64,aW1n"/></svg>
    """)
    issues = {i.code: i for i in verify_cross_source_integrity(PAPER_ID, blocks, data_dir=tmp_path)}
    assert set(issues) == {"missing_visual", "broken_image_asset", "dangling_internal_ref"}
    assert all(i.severity == "warn" for i in issues.values())
    assert issues["broken_image_asset"].count == 3
    assert issues["dangling_internal_ref"].sample == "#lost.anchor"


def test_integrity_detects_severe_tex_and_pdf_visual_gaps(tmp_path: Path) -> None:
    tex_path = tmp_path / "source.tex"
    tex_path.write_text(
        r"\documentclass{article}\begin{document}\section{One}\section{Two}\section{Three}\section{Four}"
        r"\begin{figure}\end{figure}\begin{table*}\end{table*}\end{document}"
    )
    pdf_path = tmp_path / "original.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        _draw_figure(page, f"Figure 1: {CAPTION}")
        page.insert_text((72, 420), "Table 1: Measurements from the experiment.", fontsize=10)
        pdf.save(pdf_path)
    blocks = _extract(f"<figure><svg><rect/></svg><figcaption>Figure 1: {CAPTION}</figcaption></figure>")
    issues = verify_cross_source_integrity(
        PAPER_ID, blocks, tex_source_path=tex_path, origin_pdf_path=pdf_path, data_dir=tmp_path,
    )
    assert {(i.code, i.severity, i.count) for i in issues} == {
        ("tex_section_gap", "fail", 3), ("tex_visual_gap", "fail", 1), ("pdf_visual_gap", "fail", 1),
    }


@pytest.mark.parametrize(("outline_count", "heading_count"), [(4, 1), (4, 2), (4, 4), (3, 1), (0, 1)])
def test_pdf_section_gap_checks_only_top_level_content_bookmarks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outline_count: int, heading_count: int,
) -> None:
    pdf_path = tmp_path / "outline.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page()
        if outline_count:
            pdf.set_toc([
                [1, "  ABSTRACT  ", 1],
                *[[1, f"Section {i}", 1] for i in range(outline_count)],
                [2, "A subsection", 1],
                *[[1, title, 1] for title in (
                    "References", "Bibliography", "Acknowledgments", "Acknowledgements",
                    "Author list", "Contents", "Table  of contents", "Title",
                )],
            ])
        pdf.save(pdf_path)
    get_toc = pymupdf.Document.get_toc

    def locked_toc(doc: pymupdf.Document, simple: bool = True):
        assert PYMUPDF_LOCK._is_owned()
        return get_toc(doc, simple=simple)

    monkeypatch.setattr(pymupdf.Document, "get_toc", locked_toc)
    blocks = _extract("<h3>Subsection</h3>" + "<h2>Section</h2>" * (heading_count - 1))
    issues = verify_cross_source_integrity(PAPER_ID, blocks, origin_pdf_path=pdf_path, data_dir=tmp_path)
    if outline_count == 4 and heading_count == 1:
        issue, = issues
        assert (issue.code, issue.severity, issue.count) == ("pdf_section_gap", "fail", 3)
    else:
        assert issues == []


def test_pdf_visual_gap_ignores_numbering_formats_and_prose_references(tmp_path: Path) -> None:
    pdf_path = tmp_path / "original.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        for y, line in enumerate((
            "Table XX: Benchmark results.",
            "Figure A-1: Architecture.",
            "Figure 9: Additional details.",
            "Figure 2 (a) shows a comparison discussed in the text.",
            "Table 1, we report results for all baselines.",
        ), start=3):
            page.insert_text((72, y * 45), line, fontsize=10)
        pdf.save(pdf_path)
    blocks = _extract("""
      <table><caption>Table 20: Benchmark results.</caption><tr><td>123</td></tr></table>
      <figure><svg><rect/></svg><figcaption>Figure A.1: Architecture.</figcaption></figure>
      <figure><svg><rect/></svg><figcaption>Figure E3: Additional details.</figcaption></figure>
    """)
    assert verify_cross_source_integrity(PAPER_ID, blocks, origin_pdf_path=pdf_path, data_dir=tmp_path) == []

    # The count fallback must not cover a missing table with an extra figure.
    blocks = [b for b in blocks if b.dom_tag != "table" and not b.en_plain.startswith("Table 20:")]
    issues = verify_cross_source_integrity(PAPER_ID, blocks, origin_pdf_path=pdf_path, data_dir=tmp_path)
    assert [(i.code, i.count, i.sample) for i in issues] == [("pdf_visual_gap", 1, "Table 20")]


def test_pdf_visual_gap_reports_the_missing_table_not_an_existing_vlm_table(tmp_path: Path) -> None:
    pdf_path = tmp_path / "original.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 120), "Table 1: Benchmark measurements.", fontsize=10)
        page.insert_text((72, 340), "Table 2: Additional results.", fontsize=10)
        pdf.save(pdf_path)
    blocks = _extract("<table><caption>Table I: Benchmark measurements.</caption><tr><td>42</td></tr></table>")
    table = next(b for b in blocks if b.dom_tag == "table")
    table.dom_attrs["visual_source"] = "vlm_table"
    assert table.dom_attrs["caption_text"].startswith("Table I:")
    issues = verify_cross_source_integrity(PAPER_ID, blocks, origin_pdf_path=pdf_path, data_dir=tmp_path)
    assert [(i.code, i.count, i.sample) for i in issues] == [("pdf_visual_gap", 1, "Table 2")]


@pytest.mark.parametrize(("rows", "expected"), [
    (54, "pdf_text_truncation"), (62, None), (201, None), (216, "pdf_text_divergence"),
])
def test_pdf_text_integrity_checks_both_length_bounds(tmp_path: Path, rows: int, expected: str | None) -> None:
    pdf_path = tmp_path / "authoritative.pdf"
    text = "The benchmark measures throughput and reliability across systems."
    with pymupdf.open() as pdf:
        for _ in range(4):
            page = pdf.new_page()
            assert page.insert_textbox(
                pymupdf.Rect(72, 96, 525, 710), "\n".join([text] * 30), fontsize=10,
            ) >= 0
        pdf.save(pdf_path)
    blocks = _extract(f"<p>{text}</p>" * rows)
    issues = verify_cross_source_integrity(PAPER_ID, blocks, origin_pdf_path=pdf_path, data_dir=tmp_path)
    assert [(i.code, i.severity) for i in issues] == ([(expected, "fail")] if expected else [])


def test_pdf_text_truncation_includes_large_tables_and_bibliography(tmp_path: Path) -> None:
    pdf_path = tmp_path / "original.pdf"
    row = "Benchmark measurements for multiple systems and hardware configurations."
    ref = "Reference work on evaluating the reliability of distributed systems."
    with pymupdf.open() as pdf:
        for text in (row, row, ref, ref):
            page = pdf.new_page()
            assert page.insert_textbox(
                pymupdf.Rect(72, 96, 525, 710), "\n".join([text] * 30), fontsize=10,
            ) >= 0
        pdf.save(pdf_path)
    table = "<table>" + f"<tr><td>{row}</td></tr>" * 60 + "</table>"
    bibliography = '<section class="ltx_bibliography">' + f"<p>{ref}</p>" * 60 + "</section>"
    blocks = _extract(table + bibliography)
    assert [b.dom_tag for b in blocks if not b.translatable] == ["table", "section"]
    assert verify_cross_source_integrity(PAPER_ID, blocks, origin_pdf_path=pdf_path, data_dir=tmp_path) == []

    incomplete = [b.model_copy(update={"dom_attrs": {**b.dom_attrs, "data-missing-visual": "true"}})
                  if not b.translatable else b for b in blocks]
    assert any(
        issue.code == "pdf_text_truncation"
        for issue in verify_cross_source_integrity(PAPER_ID, incomplete, origin_pdf_path=pdf_path, data_dir=tmp_path)
    )


def test_chapters_and_section_h1_are_top_level_headings(tmp_path: Path) -> None:
    tex_path = tmp_path / "report.tex"
    tex_path.write_text(
        r"\documentclass{report}\begin{document}"
        r"\chapter{One}\chapter{Two}\chapter{Three}\chapter{Four}\end{document}"
    )
    html = (
        '<article class="ltx_document"><h1>Report title</h1>'
        + "".join(
            f'<section id="{title}"><{tag} class="ltx_title_chapter">{title}</{tag}><p>Chapter text.</p></section>'
            for title, tag in zip(("One", "Two", "Three", "Four"), ("h1", "h1", "h2", "div"), strict=True)
        )
        + "</article>"
    )
    blocks, toc, _ = extract_blocks_and_quality(PAPER_ID, html, source_kind="arxiv_html")
    assert [(b.kind, b.section_level) for b in blocks if b.kind in {"title", "heading"}] == [
        ("title", 0), ("heading", 1), ("heading", 1), ("heading", 1), ("heading", 1),
    ]
    assert [item.level for item in toc] == [1, 1, 1, 1]
    assert verify_cross_source_integrity(PAPER_ID, blocks, tex_source_path=tex_path, data_dir=tmp_path) == []
    blocks, _, _ = extract_blocks_and_quality(
        PAPER_ID, '<h1 class="ltx_title_section">Introduction</h1><p>Section text.</p>', source_kind="arxiv_html",
    )
    assert (blocks[0].kind, blocks[0].section_level) == ("heading", 1)


def test_tex_structure_ignores_commented_out_floats_and_headings(tmp_path: Path) -> None:
    tex_path = tmp_path / "source.tex"
    tex_path.write_text(r"""
      \begin{document}
      \begin{comment}\chapter{Discarded}\begin{table}\end{table}\end{comment}
      \iffalse
      \chapter{Discarded}
      \begin{table}\end{table}
      \end{document}
      \fi
      \section{Visible}\begin{figure}\end{figure}
      \end{document}
    """)
    assert extract_tex_structure(tex_path) == ({"figure": 1, "table": 0}, 1)


async def test_acquisition_skips_cross_source_checks_for_failed_html(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_audit(*args, **kwargs):
        pytest.fail("Cross-source checks should not run for HTML that already failed extraction")

    monkeypatch.setattr("backend.sources.fetcher.verify_cross_source_integrity", unexpected_audit)
    resolved = ResolvedInput(
        input_raw="2501.00001v1", input_kind="arxiv_id", canonical_key="arxiv:2501.00001",
        arxiv_id="2501.00001", arxiv_version="v1", pdf_url=PDF_URL, html_url=HTML_URL,
    )

    def respond(request: httpx.Request) -> httpx.Response:
        if str(request.url) == HTML_URL:
            return httpx.Response(200, text='<article class="ltx_document"><p>Brief.</p>' + " " * 100 + "</article>")
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        acquired = await acquire_paper_sources(
            PAPER_ID, resolved, data_dir=tmp_path, client=client,
            resolver=_public_dns, rate_limiter=ArxivRateLimiter(0),
        )
    assert acquired.recommended_mode == "pdf_babeldoc"
    assert any(i.code == "severe_structural_corruption" for i in acquired.quality_report.issues)


async def test_acquisition_downloads_only_surviving_image_urls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("backend.sources.pdf_visuals._resolve_doclayout_model_path", lambda: None)
    tex_caption = "Original vector artwork showing system throughput versus the number of agents."
    crop_caption = "Raster experiment showing the comparison between two independent protocols."
    with pymupdf.open() as pdf:
        _draw_figure(pdf.new_page(), f"Figure 2: {crop_caption}")
        pdf_bytes = pdf.tobytes()
    tex_bytes = _tex_archive(tmp_path / "fixture.tar.gz", {
        "main.tex": (
            rf"\documentclass{{article}}\begin{{document}}\begin{{figure}}"
            rf"\includegraphics{{plot.pdf}}\caption{{{tex_caption}}}\end{{figure}}\end{{document}}"
        ).encode(),
        "plot.pdf": pdf_bytes,
    }).read_bytes()
    base = "https://arxiv.org/html/media-test/"
    html = f'<html><head><base href="{base}"></head><body>' + _html(f"""
      <p>These results reproduce the <img id="emblem" src="emblem.svg"> emblem from our study.
        <svg viewBox="0 0 20 20"><image xlink:href="emblem.svg" width="20" height="20"/></svg>
        An optional <img id="broken-inline" src="missing.svg"> icon supports the description.</p>
      <figure id="tex"><img src="discard-tex.svg"><figcaption>Figure 1: {tex_caption}</figcaption></figure>
      <figure id="crop"><object type="image/svg+xml" data="discard-crop.svg"></object>
        <figcaption>Figure 2: {crop_caption}</figcaption></figure>
      <figure id="broken"><picture>
        <source src="missing.svg" srcset="emblem.svg 1x, missing.svg 2x">
        <img src="missing.svg"></picture>
        <figcaption>Figure 3: An unrelated figure without a backup.</figcaption></figure>
    """) + "</body></html>"
    requests: Counter[str] = Counter()

    def respond(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        requests[url] += 1
        if url == HTML_URL:
            return httpx.Response(200, text=html)
        if url == PDF_URL:
            return httpx.Response(200, content=pdf_bytes, headers={"Content-Type": "application/pdf"})
        if "/e-print/" in url:
            return httpx.Response(200, content=tex_bytes)
        if url == base + "emblem.svg":
            return httpx.Response(200, text='<svg xmlns="http://www.w3.org/2000/svg"><rect width="20" height="20"/></svg>',
                                  headers={"Content-Type": "image/svg+xml"})
        return httpx.Response(404)

    resolved = ResolvedInput(
        input_raw="2501.00001v1", input_kind="arxiv_id", canonical_key="arxiv:2501.00001",
        arxiv_id="2501.00001", arxiv_version="v1", pdf_url=PDF_URL, html_url=HTML_URL,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        acquired = await acquire_paper_sources(
            PAPER_ID, resolved, data_dir=tmp_path, client=client,
            resolver=_public_dns, rate_limiter=ArxivRateLimiter(0),
        )
    assert {url: count for url, count in requests.items() if url.startswith(base)} == {
        base + "emblem.svg": 1, base + "missing.svg": 1,
    }
    figures = {b.dom_attrs.get("id"): b for b in acquired.blocks if b.dom_tag == "figure"}
    assert figures["tex"].dom_attrs["visual_source"] == "tex_asset"
    assert figures["crop"].dom_attrs["visual_source"] == "pdf_crop"
    assert figures["broken"].dom_attrs["data-missing-visual"] == "true"
    broken = BeautifulSoup(figures["broken"].en_html, "lxml")
    assert not broken.img.has_attr("src") and not broken.source.has_attr("src")
    assert "/assets/img_" in broken.source["srcset"] and "2x" not in broken.source["srcset"]
    fragments = [b.en_html for b in acquired.blocks]
    placeholders = [ph.raw_html for b in acquired.blocks for ph in b.placeholders]
    assert all("_pending_" not in fragment for fragment in fragments + placeholders)
    placeholder_dom = BeautifulSoup(" ".join(placeholders), "lxml")
    assert "/assets/img_" in placeholder_dom.select_one("img#emblem")["src"]
    assert not placeholder_dom.select_one("img#broken-inline").has_attr("src")
    assert "/assets/img_" in placeholder_dom.select_one("svg image")["xlink:href"]
    assert acquired.quality_report.passed and acquired.quality_report.assets_saved == 3
    assert acquired.quality_report.assets_failed == 1
    issue, = [i for i in acquired.quality_report.issues if i.code == "asset_download_failed"]
    assert issue.count == 1 and issue.sample == base + "missing.svg"
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize(("html_rows", "uploaded", "expected_issue"), [
    (1, False, "pdf_text_truncation"), (120, True, None), (216, True, "pdf_text_divergence"),
])
async def test_three_source_acquisition_checks_html_against_the_authoritative_pdf(
    tmp_path: Path, html_rows: int, uploaded: bool, expected_issue: str | None,
) -> None:
    sentence = "This paragraph describes an important experiment and its implications."
    with pymupdf.open() as pdf:
        for _ in range(4):
            page = pdf.new_page()
            assert page.insert_textbox(
                pymupdf.Rect(72, 96, 525, 710),
                " ".join([sentence] * 30),
                fontsize=10,
            ) >= 0
        pdf_bytes = pdf.tobytes()

    upload_path = tmp_path / "camera-ready.pdf" if uploaded else None
    if upload_path:
        upload_path.write_bytes(pdf_bytes)
    requests: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        requests.append(url)
        if url == HTML_URL:
            return httpx.Response(200, text=_html(f"<p>{sentence}</p>" * html_rows))
        if "/e-print/" in url:
            return httpx.Response(200, content=(
                br"\documentclass{article}\newcommand{\metric}{\kappa}"
                br"\begin{document}\section{Introduction} The reported measurement is $\metric$.\end{document}"
            ))
        if url == PDF_URL:
            assert not uploaded
            return httpx.Response(200, content=pdf_bytes, headers={"Content-Type": "application/pdf"})
        return httpx.Response(404)

    resolved = ResolvedInput(
        input_raw="2501.00001v1", input_kind="arxiv_id", canonical_key="arxiv:2501.00001",
        arxiv_id="2501.00001", arxiv_version="v1", pdf_url=PDF_URL, html_url=HTML_URL, origin_pdf_path=upload_path,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        acquired = await acquire_paper_sources(
            PAPER_ID, resolved, data_dir=tmp_path, client=client,
            resolver=_public_dns, rate_limiter=ArxivRateLimiter(0),
        )
    expected_mode = "pdf_babeldoc" if expected_issue else "html"
    assert acquired.recommended_mode == expected_mode
    assert acquired.available_modes == [expected_mode, "pdf_origin"]
    assert acquired.quality_report.passed is (expected_issue is None)
    failures = {i.code for i in acquired.quality_report.issues if i.severity == "fail"}
    assert failures == ({expected_issue} if expected_issue else set())
    assert acquired.quality_report.has_tex_source and acquired.tex_context.macros[r"\metric"] == r"\kappa"
    assert acquired.origin_pdf_path and Path(acquired.origin_pdf_path).read_bytes() == pdf_bytes
    assert requests.count(PDF_URL) == (0 if uploaded else 1)


def test_integrity_discounts_native_labels_inside_verified_vlm_figure(tmp_path: Path) -> None:
    import json

    sentence = "The benchmark measures throughput and reliability across systems."
    annotation = "One of many visual labels illustrated by the original PDF crop."
    pdf_path = tmp_path / "figure-heavy.pdf"
    with pymupdf.open() as doc:
        for _ in range(4):
            page = doc.new_page()
            for n in range(23):
                page.insert_text((72, 48 + 12 * n), sentence, fontsize=10)
            for n in range(42):
                page.insert_text((72, 345 + 9 * n), annotation, fontsize=7)
        doc.save(pdf_path)

    output = _extract(f"<p>{sentence}</p>" * 92 + (
        f'<figure><img src="/api/papers/{PAPER_ID}/assets/crop.webp"></figure>' * 4
    ))
    assets = get_paper_assets_dir(PAPER_ID, data_dir=tmp_path)
    assets.mkdir(parents=True, exist_ok=True)
    (assets / "crop.webp").write_bytes(b"fixture")
    figures = [block for block in output if block.dom_tag == "figure"]
    for page_no, figure in enumerate(figures, 1):
        figure.dom_attrs.update(visual_source="vlm_crop", pdf_page=str(page_no))
    assert any(i.code == "pdf_text_truncation" for i in verify_cross_source_integrity(
        PAPER_ID, output, origin_pdf_path=pdf_path, data_dir=tmp_path,
    ))
    for figure in figures:
        figure.dom_attrs["pdf_crop_rect"] = json.dumps([60, 330, 535, 740])
    assert not any(i.code == "pdf_text_truncation" for i in verify_cross_source_integrity(
        PAPER_ID, output, origin_pdf_path=pdf_path, data_dir=tmp_path,
    ))


def test_integrity_uses_visible_prose_for_math_heavy_divergence(tmp_path: Path) -> None:
    source = "The empirical distributions remained stable across test conditions."
    pdf_path = tmp_path / "math-heavy.pdf"
    with pymupdf.open() as doc:
        for _ in range(4):
            page = doc.new_page()
            for n in range(30):
                page.insert_text((65, 65 + 20 * n), source, fontsize=10)
        doc.save(pdf_path)
    formulas = '<math display="block"><mi>' + "longExpansions" * 1000 + "</mi></math>"
    blocks = _extract(f"<p>{source}</p>" * 120 + formulas)
    assert sum(len(block.en_plain) for block in blocks) > 18_000
    assert not any(issue.code == "pdf_text_divergence" for issue in verify_cross_source_integrity(
        PAPER_ID, blocks, origin_pdf_path=pdf_path, data_dir=tmp_path,
    ))
