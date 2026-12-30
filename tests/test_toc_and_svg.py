import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from string import ascii_uppercase

import pymupdf
import pytest
from bs4 import BeautifulSoup

from backend.schemas import PaperBlock, TocItem
from backend.sources.dom_extractor import (
    _INLINE_MATH_PATTERN,
    _DomBlockBuilder,
    _outline_title_key,
    extract_blocks_and_quality,
    read_pdf_outline,
    reconcile_toc_with_blocks,
    reconcile_toc_with_pdf_outline,
    update_toc_progress,
)

PAPER_ID = "pap_toc_svg"
PROSE = "Describe the main objects in the image, including their color, size, and relative position."


def _extract(body: str):
    return extract_blocks_and_quality(PAPER_ID, f"<article>{body}</article>", source_kind="html_direct")


def _pdf(path: Path, outline: list[tuple[int, str]]) -> Path:
    with pymupdf.open() as document:
        for _, title in outline:
            document.new_page().insert_text((50, 50), title)
        document.set_toc([(level, title, i) for i, (level, title) in enumerate(outline, 1)])
        document.save(path)
    return path


def test_run_in_theorem_and_callout_headings_keep_the_enclosing_section() -> None:
    blocks, toc, _ = _extract("""
        <section id="methods">
          <h2 class="ltx_title_section">1 Methods</h2>
          <h5 id="local" class="ltx_title_paragraph">Local details.</h5>
          <p>Details following the run-in heading.</p>
          <h6>More details</h6>
          <div class="ltx_theorem_lemma">
            <span class="ltx_title_theorem_lemma">Lemma 1</span>
            <p>The claim follows from convexity.</p>
          </div>
          <div class="ltx_proof"><h3>Proof</h3><p>Apply the inequality.</p></div>
          <blockquote class="ltx_framed_rectangle"><h3>Example</h3><p>Body of the example.</p></blockquote>
          <p>Back to the main text.</p>
          <h3 id="setup" class="ltx_title_subsection">1.1 Setup</h3><p>New subsection body.</p>
        </section>
    """)
    assert [(item.title_en, item.level) for item in toc] == [("1 Methods", 1), ("1.1 Setup", 2)]
    setup = next(i for i, block in enumerate(blocks) if block.en_plain == "1.1 Setup")
    assert {(block.section_id, block.section_title) for block in blocks[:setup]} == {("methods", "1 Methods")}
    assert [(block.en_plain, block.kind, block.section_level) for block in blocks[:setup] if block.kind == "heading"] == [
        ("1 Methods", "heading", 1), ("Local details.", "heading", 4), ("More details", "heading", 5),
        ("Lemma 1", "heading", 4), ("Proof", "heading", 4), ("Example", "heading", 4),
    ]
    assert [block.en_plain for block in blocks if block.kind == "theorem"] == [
        "The claim follows from convexity.", "Apply the inequality.",
    ]
    assert next(block for block in blocks if block.en_plain == "Example").dom_attrs["callout_role"] == "title"
    assert [block.section_id for block in blocks[setup:]] == ["setup", "setup"]


def test_splitting_a_mixed_paragraph_preserves_live_children() -> None:
    soup = BeautifulSoup("""
      <p><span><em>Before the equation.</em></span>
      <span class="ltx_equation"><math display="block"><mi>x</mi></math></span>
      <strong>After the equation.</strong></p>
    """, "lxml")
    paragraph = soup.p
    original = paragraph.decode_contents()
    builder = _DomBlockBuilder(PAPER_ID, soup, document_title=None)
    builder.walk(paragraph)
    assert paragraph.decode_contents() == original
    assert [(block.kind, block.en_plain) for block in builder.blocks] == [
        ("paragraph", "Before the equation."), ("passthrough", "x"), ("paragraph", "After the equation."),
    ]
    assert "<em>" in builder.blocks[0].en_html and "<strong>" in builder.blocks[-1].en_html


@pytest.mark.parametrize("panels", ["nested_float", "wrapped_panel", "flat", "grouped"])
def test_independently_numbered_figures_get_separate_visuals_and_captions(panels: str) -> None:
    def panel(number: int, image: str) -> str:
        content = f'<img src="{image}"><figcaption id="cap-{number}">Figure {number}: {image}</figcaption>'
        if panels == "nested_float":
            return f"<figure>{content}</figure>"
        if panels == "wrapped_panel":
            return f'<div class="minipage">{content}</div>'
        return content

    children = panel(11, "left.png") + panel(12, "right.png")
    anchor = "S1.F12"
    if panels == "nested_float":
        children += "<figcaption>Figure 13: Overall result.</figcaption><img src='overall.png'>"
        anchor = "S1.F13"
    elif panels == "grouped":
        children = """
            <div><img src="left.png"><img src="right.png"></div>
            <div><figcaption id="cap-11">Figure 11: left.png</figcaption>
            <figcaption id="cap-12">Figure 12: right.png</figcaption></div>
        """
    blocks, _, report = _extract(f'<figure id="{anchor}" class="ltx_figure">{children}</figure>')
    images = ["left.png", "right.png"] + (["overall.png"] if panels == "nested_float" else [])
    assert report.figure_count == len(images)
    assert len(blocks) == 2 * len(images)
    for i, image in enumerate(images):
        visual, caption = blocks[2 * i : 2 * i + 2]
        caption_text = f"Figure {11 + i}: {image}" if i < 2 else "Figure 13: Overall result."
        assert visual.kind == "passthrough" and visual.dom_attrs["caption_text"] == caption_text
        assert [node["src"] for node in BeautifulSoup(visual.en_html, "lxml").find_all("img")] == [image]
        assert caption.kind == "caption" and caption.en_plain == visual.dom_attrs["caption_text"]
        assert "caption_role" not in caption.dom_attrs
        if i < 2:
            assert f'id="cap-{11 + i}"' in visual.en_html
    assert blocks[-2].dom_attrs["id"] == anchor


def test_numbered_subcaption_stays_attached_to_a_single_visual() -> None:
    blocks, _, report = _extract("""
        <figure id="S1.F9">
          <svg><svg><rect/></svg></svg>
          <figcaption id="label-7">Figure 7: First panel. <svg><rect/></svg></figcaption>
          <figcaption id="label-9">Figure 9: Main caption.</figcaption>
        </figure>
    """)
    visual, panel, main = blocks
    assert report.figure_count == 1 and visual.kind == "passthrough"
    assert visual.dom_attrs["id"] == "S1.F9" and visual.dom_attrs["caption_text"] == "Figure 9: Main caption."
    assert 'id="label-7"' in visual.en_html and 'id="label-9"' in visual.en_html
    assert panel.kind == "caption" and panel.dom_attrs["caption_role"] == "subcaption"
    assert main.kind == "caption" and "caption_role" not in main.dom_attrs


def test_numbered_captions_inside_tables_keep_their_rows() -> None:
    blocks, _, report = _extract("""
        <figure id="S1.T2" class="ltx_table">
          <table id="table-1"><caption id="caption-1">Table 1: First results.</caption>
            <tr><th>Metric</th><td>Accuracy</td></tr><tr><th>Score</th><td>81</td></tr>
          </table>
          <table id="table-2"><caption id="caption-2">Table 2: Second results.</caption>
            <tr><th>Metric</th><td>Recall</td></tr><tr><th>Score</th><td>94</td></tr>
          </table>
        </figure>
    """)
    visual, = [block for block in blocks if block.kind == "passthrough"]
    assert report.table_count == 1 and "data-missing-visual" not in visual.dom_attrs
    tables = BeautifulSoup(visual.en_html, "lxml").find_all("table")
    assert [(table["id"], [cell.get_text() for cell in table.select("td")]) for table in tables] == [
        ("table-1", ["Accuracy", "81"]), ("table-2", ["Recall", "94"]),
    ]
    captions = [block for block in blocks if block.kind == "caption"]
    assert [caption.en_plain for caption in captions] == ["Table 1: First results.", "Table 2: Second results."]
    assert 'id="caption-1"' in visual.en_html and 'id="caption-2"' in visual.en_html


def test_numbered_float_does_not_split_off_a_caption_with_an_empty_table() -> None:
    blocks, _, report = _extract("""
        <figure class="ltx_table">
          <table></table><figcaption>Table 1: First results.</figcaption>
          <table><tr><td>Second table cells</td></tr></table><figcaption>Table 2: Second results.</figcaption>
        </figure>
    """)
    visual, = [block for block in blocks if block.kind == "passthrough"]
    assert report.table_count == 1 and "Second table cells" in visual.en_html
    assert "data-missing-visual" not in visual.dom_attrs


def test_progress_uses_reading_order_even_with_old_section_ids() -> None:
    blocks, toc, _ = _extract("""
        <div class="ltx_abstract"><p>First abstract paragraph.</p><p>Second abstract paragraph.</p></div>
        <p>Front matter outside the abstract.</p>
        <h2 id="methods">1 Methods</h2><p>Body before a run-in.</p>
        <h5>Preprocessing.</h5><p>Body after the run-in.</p>
        <div class="ltx_framed_rectangle"><h3>Box title</h3><p>Body inside the box.</p></div>
        <pre>non-translatable text</pre><h3 id="results">1.1 Results</h3><p>Body after the TOC boundary.</p>
    """)
    by_text = {block.en_plain: block for block in blocks}
    for text in ("Second abstract paragraph.", "Preprocessing.", "Body after the run-in.", "Body after the TOC boundary."):
        by_text[text].draft_zh = "译文"
    by_text["Body before a run-in."].draft_zh = " "
    by_text["Body after the run-in."].section_id = "legacy-run-in-section"
    by_text["Body after the TOC boundary."].section_id = "methods"
    by_text["1.1 Results"].active_zh_version = "polished"
    by_text["1.1 Results"].polished_zh = "结果"
    invalid = TocItem(section_id="box", title_en="Box title", first_block_id=by_text["Box title"].block_id)
    stale = TocItem(section_id="stale", title_en="Stale", first_block_id="deleted")
    updated = update_toc_progress(blocks[::-1], [toc[-1], stale, invalid, *toc[:-1]])
    assert [(item.title_en, item.total_count, item.translated_count, item.title_zh) for item in updated] == [
        ("Abstract", 2, 1, "摘要"), ("1 Methods", 6, 2, None), ("1.1 Results", 2, 2, "结果"),
    ]


@pytest.mark.parametrize("prefix", [
    "Appendix A ", "Appendix A:", "Appendix A. ", "Appendices ",
    "附录 A ", "附录A：", "A ", "A.1 ", "1 ", "1.2 ",
])
def test_outline_key_strips_section_prefixes(prefix: str) -> None:
    assert _outline_title_key(f"{prefix}Model Architecture") == "model architecture"


@pytest.mark.parametrize("banner", ["Appendix", "Appendices", "附录", ""])
def test_appendix_banner_nesting_survives_pdf_alignment(tmp_path: Path, banner: str) -> None:
    banner_html = f'<h2 class="ltx_title_appendix">{banner}</h2>' if banner else ""
    body = """
        <h2 class="ltx_title_appendix">Appendix A: Data</h2><h3>A.1 Collection</h3>
        <h4 class="ltx_title_subsubsection">A.1.1 Samples</h4>
        <h2>B Benchmark</h2><h3>B.1 Settings</h3><h2>Contributors</h2><h2>Resource Availability</h2>
    """
    blocks, toc, _ = _extract(banner_html + body)
    pdf = _pdf(tmp_path / "appendices.pdf", [
        (1, "Data"), (2, "A.1 Collection"), (1, "B. Benchmark"), (2, "Settings"),
    ])
    expected = ([1, 2, 3, 4, 2, 3] if banner else [1, 2, 3, 1, 2]) + [1, 1]
    assert [item.level for item in toc] == expected
    reconciled = reconcile_toc_with_pdf_outline(blocks, toc, pdf_path=pdf)
    assert [item.level for item in reconciled] == expected
    assert [item.title_en for item in reconciled] == [item.title_en for item in toc]
    assert reconcile_toc_with_blocks(blocks, reconciled) == reconciled
    assert reconcile_toc_with_pdf_outline(blocks, reconciled, pdf_path=pdf) == reconciled


def test_pdf_outline_duplicate_titles_align_by_number_and_order(tmp_path: Path) -> None:
    blocks, toc, _ = _extract("""
        <h2>4 Training</h2><h3 id="first">4.3 Architecture</h3>
        <h2>5 Results</h2><h3 id="second">5.3 Architecture</h3>
        <h2 id="unlisted" class="ltx_title_section">Supplementary findings</h2>
        <h2>Acknowledgments</h2><h2>Ethics Statement</h2>
    """)
    pdf = _pdf(tmp_path / "duplicates.pdf", [
        (1, "Training"), (2, "5.3 Architecture"), (3, "Architecture"), (1, "Results"), (2, "Architecture"),
    ])
    aligned = reconcile_toc_with_pdf_outline(blocks, toc, pdf_path=pdf)
    assert [(item.title_en, item.level) for item in aligned] == [
        ("4 Training", 1), ("4.3 Architecture", 3), ("5 Results", 1), ("5.3 Architecture", 2),
        ("Supplementary findings", 1), ("Acknowledgments", 1), ("Ethics Statement", 1),
    ]
    assert aligned[1].section_id == "first" and aligned[3].section_id == "second"


def test_outline_recovers_only_unambiguous_headings_between_aligned_anchors(tmp_path: Path) -> None:
    blocks, toc, _ = _extract("""
        <p>Before the first anchor</p><h2>1 Introduction</h2>
        <h3>1.1 Setup</h3><p id="valid">1.2 Setup</p><ul><li id="list">1.3 Evaluation</li></ul>
        <p>The input contains a full sentence.</p><p><b>Run-in.</b> This continues in prose.</p>
        <h5 class="ltx_title_paragraph">Token budget</h5><h6>Fine print</h6>
        <p>Duplicated label</p><p>Duplicated label</p><p>2 Closing</p>
        <p>Second crossed label</p><p>First crossed label</p>
        <h2>2 Closing</h2><p>The study uses three datasets.</p>
    """)
    pdf = _pdf(tmp_path / "gaps.pdf", [
        (1, "Before the first anchor"), (1, "Introduction"), (2, "1.1 Setup"), (2, "1.2 Setup"), (2, "Evaluation"),
        (2, "The input contains a full sentence."), (2, "Run-in. This continues in prose."),
        (2, "Token budget"), (2, "Fine print"), (2, "Duplicated label"),
        (2, "First crossed label"), (2, "Second crossed label"),
        (1, "2 Closing"), (1, "The study uses three datasets."),
    ])
    aligned = reconcile_toc_with_pdf_outline(blocks, toc, pdf_path=pdf)
    assert [item.title_en for item in aligned] == [
        "1 Introduction", "1.1 Setup", "1.2 Setup", "1.3 Evaluation", "2 Closing",
    ]
    assert [item.section_id for item in aligned[2:4]] == ["valid", "list"]
    assert aligned[-1].first_block_id == next(block.block_id for block in blocks if
                                              block.kind == "heading" and block.en_plain == "2 Closing")


@pytest.mark.parametrize("label", ["Appendix", "Supplemental Checks"])
def test_outline_recovers_a_clean_trailing_label(tmp_path: Path, label: str) -> None:
    blocks, toc, _ = _extract(f"""
        <h2>Methods</h2><p>{label}</p>
        <h2>Results</h2><h5 class="ltx_title_paragraph">Token budget</h5>
        <p id="trailing">{label}</p><p>The last experiment was inconclusive.</p>
    """)
    pdf = _pdf(tmp_path / "trailing.pdf", [
        (1, "Methods"), (2, "Results"), (3, "Token budget"),
        (3, label), (3, "The last experiment was inconclusive."),
    ])
    aligned = reconcile_toc_with_pdf_outline(blocks, toc, pdf_path=pdf)
    assert [(item.title_en, item.level) for item in aligned] == [("Methods", 1), ("Results", 2), (label, 3)]
    assert aligned[-1].first_block_id == next(block.block_id for block in blocks if block.dom_attrs.get("id") == "trailing")
    assert reconcile_toc_with_pdf_outline(blocks, aligned, pdf_path=pdf) == aligned


def test_bare_appendix_labels_align_and_recover_across_languages(tmp_path: Path) -> None:
    blocks, toc, _ = _extract('<h2>Results</h2><h2 id="first">附录 A</h2><p id="second">Appendix B</p>')
    pdf = _pdf(tmp_path / "bare-appendices.pdf", [(1, "Results"), (2, "Appendix A"), (3, "附录 B")])
    assert _outline_title_key("Appendix A") == _outline_title_key("附录 A") == "appendix a"
    aligned = reconcile_toc_with_pdf_outline(blocks, toc, pdf_path=pdf)
    assert [(item.section_id, item.title_en, item.level) for item in aligned[1:]] == [
        ("first", "附录 A", 2), ("second", "Appendix B", 3),
    ]
    assert reconcile_toc_with_pdf_outline(blocks, aligned, pdf_path=pdf) == aligned


@pytest.mark.parametrize("text", ["Read the prompt.", PROSE])
def test_single_paragraph_svg_box_becomes_translatable_callout(text: str) -> None:
    blocks, _, _ = _extract(f"""
        <div class="ltx_p"><span class="ltx_inline-block">
          <svg class="ltx_picture" id="prompt">
            <path d="M0 0H200V80H0Z M2 2H198V78H2Z"/>
            <foreignObject><p>{text}</p></foreignObject>
          </svg>
        </span></div>
    """)
    prompt, = blocks
    assert prompt.kind == "blockquote" and prompt.translatable and prompt.en_plain == text
    assert prompt.dom_attrs["id"] == "prompt" and prompt.dom_attrs["callout_id"]
    assert "callout_role" not in prompt.dom_attrs and "<svg" not in prompt.en_html


def test_svg_rounded_corner_accepts_compact_signed_decimals_and_exponents() -> None:
    blocks, _, _ = _extract("""
        <svg class="ltx_picture">
          <path d="M+.5 0L1e+2 0C1e2 0 1e2-5.5 95.5-5.5L.5-5.5Z"/>
          <foreignObject><p>Read the prompt.</p></foreignObject>
        </svg>
    """)
    prompt, = blocks
    assert prompt.kind == "blockquote" and prompt.translatable and prompt.en_plain == "Read the prompt."


@pytest.mark.parametrize("badge", [
    "<foreignObject><div>System prompt</div></foreignObject>",
    "<text>System <tspan>prompt</tspan></text>",
])
def test_svg_box_supports_breaks_table_and_nested_title_badge_with_ot1_cleanup(badge: str) -> None:
    blocks, toc, _ = _extract(f"""
        <h2>1 Methods</h2>
        <svg class="ltx_picture" id="badge-box" viewBox="0 -4 200 74" overflow="visible">
          <defs><clipPath id="clip"><rect y="-4" width="200" height="74"/></clipPath></defs>
          <g clip-path="url(#clip)">
            <path d="M0 5 V65 Q0 70 5 70 H195 T200 65 V5 S200 0 195 0 H5 A5 5 0 0 0 0 5Z"/>
            <line x1="0" x2="200" y1="20" y2="20"/>
            <foreignObject><div><span class="ltx_p">
              ¡—im_start—¿system<br/>{PROSE}<br/><span class="ltx_font_typewriter">tool_name</span>
              <table class="ltx_tabular"><tr><th>Function</th><th>Description</th></tr>
                <tr><td>read_image()</td><td>Read an image from the current example.</td></tr></table>
            </span></div></foreignObject>
            <svg class="ltx_nestedsvg" x="10" y="-4" width="90" height="15" viewBox="0 0 90 15">
              <path d="M5 0 H85 Q90 0 90 5 Q90 10 85 10 H5 Q0 10 0 5 Q0 0 5 0 Z"/>
              {badge}
            </svg>
          </g>
        </svg>
        <p>Ordinary text outside the callout.</p>
    """)
    assert [item.title_en for item in toc] == ["1 Methods"]
    title, body, table = [block for block in blocks if block.dom_attrs.get("callout_id")]
    assert title.en_plain == "System prompt" and title.dom_attrs["callout_role"] == "title"
    assert title.dom_attrs["id"] == "badge-box"
    assert len({block.dom_attrs["callout_id"] for block in (title, body, table)}) == 1
    assert '<code>&lt;|im_start|&gt;</code>' in body.en_html
    assert "<br" in body.en_html and "tool_name</code>" in body.en_html and PROSE in body.en_plain
    assert [ph.kind for ph in body.placeholders] == ["code", "code"]
    assert table.kind == "passthrough" and "<table" in table.en_html and "read_image()" in table.en_html
    assert all("<svg" not in block.en_html for block in blocks)


def test_svg_box_accepts_unstructured_natural_language_with_breaks() -> None:
    blocks, _, _ = _extract(f"""
      <svg class="ltx_picture"><rect width="200" height="70"/>
        <foreignObject><div>{PROSE}<br/>Return the answer as plain text.</div></foreignObject>
      </svg>
    """)
    block, = blocks
    assert block.kind == "blockquote" and "<br" in block.en_html and PROSE in block.en_plain


@pytest.mark.parametrize("label", ["Accuracy across benchmarks", PROSE])
def test_bar_chart_with_rectangular_bars_keeps_its_svg(label: str) -> None:
    blocks, _, _ = _extract(f"""
        <figure class="ltx_figure"><svg class="ltx_picture" viewBox="0 0 220 100">
          <line x1="10" y1="90" x2="210" y2="90"/><line x1="10" y1="10" x2="10" y2="90"/>
          <rect x="20" y="52" width="28" height="38"/><rect x="66" y="40" width="28" height="50"/>
          <rect x="112" y="35" width="28" height="55"/><rect x="158" y="20" width="28" height="70"/>
          <foreignObject><span class="ltx_p">{label}</span></foreignObject>
        </svg></figure>
    """)
    visual, = blocks
    assert visual.kind == "passthrough" and "<svg" in visual.en_html and label in visual.en_html
    assert visual.en_html.count("<rect") == 4 and "<text" in visual.en_html


@pytest.mark.parametrize("label", ["Input Encoder", PROSE])
def test_orthogonal_diagram_keeps_translated_node_rectangles_and_labels(label: str) -> None:
    blocks, _, _ = _extract(f"""
        <svg class="ltx_picture" viewBox="0 0 340 90">
          <rect width="340" height="90"/>
          <g transform="translate(10 20)"><rect width="80" height="45"/>
            <foreignObject><span class="ltx_p">{label}</span></foreignObject></g>
          <g transform="translate(130 20)"><rect width="80" height="45"/>
            <foreignObject><span class="ltx_p">Hidden State</span></foreignObject></g>
          <g transform="translate(250 20)"><rect width="80" height="45"/>
            <foreignObject><span class="ltx_p">Output Decoder</span></foreignObject></g>
          <path d="M90 40H130 M210 40H250"/>
        </svg>
    """)
    visual, = blocks
    assert visual.kind == "passthrough" and "<svg" in visual.en_html
    assert visual.en_html.count("<rect") == 4 and visual.en_html.count("<text") == 3
    assert all(text in visual.en_html for text in (label, "Hidden State", "Output Decoder"))


@pytest.mark.parametrize("label", ["Shared Encoder", "Shared Encoder."])
def test_single_frame_with_a_short_label_stays_svg(label: str) -> None:
    blocks, _, _ = _extract(f"""
        <svg class="ltx_picture"><rect width="200" height="70"/>
          <foreignObject><span class="ltx_p">{label}</span></foreignObject>
        </svg>
    """)
    visual, = blocks
    assert visual.kind == "passthrough" and "<svg" in visual.en_html and "<text" in visual.en_html


@pytest.mark.parametrize("geometry", [
    '<circle cx="30" cy="30" r="2"/><circle cx="43" cy="36" r="2"/>',
    '<polygon points="10,10 30,20 70,30"/>',
    '<polyline points="10,10 30,20 70,30"/>',
    '<path d="M10 10 C15 35 80 40 100 60"/>',
    '<path d="M0 30 V35 M30 30 V35 M60 30 V35"/>',
    '<rect width="40" height="20" transform="rotate(12)"/>',
])
def test_chart_geometry_keeps_svg_and_native_labels(geometry: str) -> None:
    blocks, _, _ = _extract(f"""
        <svg class="ltx_picture" viewBox="0 0 200 70" overflow="visible" preserveAspectRatio="xMidYMid meet">
          <defs><clipPath id="clip" clipPathUnits="userSpaceOnUse"><rect width="200" height="70"/></clipPath>
          <linearGradient id="gradient" gradientUnits="userSpaceOnUse"><stop offset="0"/></linearGradient></defs>
          <rect width="200" height="70" fill="url(#gradient)"/>
          <g clip-path="url(#clip)">{geometry}</g>
          <foreignObject><p>{PROSE}</p></foreignObject>
        </svg>
    """)
    chart, = blocks
    assert chart.kind == "passthrough" and "<text" in chart.en_html and PROSE in chart.en_html
    assert '<clipPath' in chart.en_html and '<linearGradient' in chart.en_html
    for attribute in ("viewBox", "preserveAspectRatio", "clipPathUnits", "gradientUnits"):
        assert f'{attribute}="' in chart.en_html and f'{attribute.lower()}="' not in chart.en_html
    assert 'overflow="visible"' not in chart.en_html and "foreignobject" not in chart.en_html.lower()


def test_inline_svg_without_foreign_object_keeps_viewbox_and_loses_overflow() -> None:
    blocks, _, _ = _extract("""
        <p>An inline SVG <svg class="ltx_picture" viewBox="0 0 5 5" overflow="visible"><circle r="2"/></svg>
        is included in this paragraph.</p>
    """)
    block, = blocks
    placeholder, = block.placeholders
    for markup in (block.en_html, placeholder.raw_html):
        assert 'viewBox="0 0 5 5"' in markup and 'overflow="visible"' not in markup


@pytest.mark.parametrize(("subject", "expected"), [
    ("Budget of $50 yields $x + y$", "Budget of $50 yields x + y"),
    ("Budget of $1,200.50 yields$x + y$", "Budget of $1,200.50 yieldsx + y"),
    (r"Cost \$50 and $2 xy$ or $50.5 + y$", r"Cost \$50 and 2 xy or 50.5 + y"),
])
def test_currency_does_not_open_inline_math(subject: str, expected: str) -> None:
    assert re.sub(_INLINE_MATH_PATTERN, r"\1", subject) == expected
    _, toc, _ = _extract(f"<h2>{subject}</h2>")
    assert toc[0].title_en == expected


@pytest.mark.parametrize(("paper", "title_pattern", "letters", "appendix_level"), [
    ("CLM", "Context Language Models%", "ABCDEFG", 1),
    ("MemoraX", "%Dedicated Memory Writers%|%MemoraX%", "AB", 2),
    ("INTELLECT-4", "INTELLECT-4%", ascii_uppercase[:14], 1),
    ("DeepSeek-V3.2", "DeepSeek-V3.2%", "ABCDE", 2),
])
def test_local_paper_blocks_against_original_pdf_outline(
    paper: str, title_pattern: str, letters: str, appendix_level: int,
) -> None:
    database = Path(__file__).resolve().parents[1] / "data" / "paperflow.db"
    if not database.is_file():
        pytest.skip("The local PaperFlow database is absent")
    with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        row = next((
            match for pattern in title_pattern.split("|")
            if (match := connection.execute(
                "SELECT id, origin_pdf_path, toc_json FROM papers WHERE title LIKE ? ORDER BY updated_at DESC LIMIT 1",
                (pattern,),
            ).fetchone()) is not None
        ), None)
        if row is None:
            pytest.skip(f"{paper} is absent from the local PaperFlow database")
        blocks = [
            PaperBlock.model_validate({
                **dict(block), "dom_attrs": json.loads(block["dom_attrs_json"]),
                "placeholders": json.loads(block["placeholders_json"]),
            })
            for block in connection.execute(
                "SELECT * FROM paper_blocks WHERE paper_id = ? ORDER BY order_index", (row["id"],),
            )
        ]
    pdf_path = Path(row["origin_pdf_path"] or "")
    if not pdf_path.is_file():
        pdf_path = database.parent / "papers" / row["id"] / "origin.pdf"
    if not blocks or not pdf_path.is_file():
        pytest.skip(f"{paper} is missing stored blocks or its original PDF")

    assert read_pdf_outline(pdf_path)
    old_toc = [TocItem.model_validate(item) for item in json.loads(row["toc_json"])]
    toc = reconcile_toc_with_pdf_outline(blocks, old_toc, pdf_path=pdf_path)
    by_id = {block.block_id: block for block in blocks}
    assert [by_id[item.first_block_id].order_index for item in toc] == sorted(
        {by_id[item.first_block_id].order_index for item in toc}
    )
    assert all(by_id[item.first_block_id].dom_tag not in {"h5", "h6"} for item in toc)
    appendix = [
        (match[1], item.level) for item in toc
        if (match := re.match(r"^(?:Appendix\s+)?([A-Z])(?:[.:]?\s+)", item.title_en))
    ]
    assert appendix == [(letter, appendix_level) for letter in letters]
    if paper == "INTELLECT-4":
        assert [(item.title_en, item.level) for item in toc if item.title_en.endswith("Architecture")] == [
            ("G.1 Architecture", 2), ("I.1 Architecture", 2),
        ]
    if paper == "MemoraX":
        assert any(item.title_en == "Resource Availability" for item in toc)
        assert all(item.level == 3 for item in toc if re.match(r"^[AB]\.\d+\s", item.title_en))
    if paper == "CLM":
        assert any(item.title_en == "Acknowledgments" for item in toc)
    assert update_toc_progress(blocks, toc) == toc
