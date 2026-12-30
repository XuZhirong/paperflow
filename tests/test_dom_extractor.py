"""Regression tests for LaTeXML paragraph and front-matter extraction."""

import pytest
from bs4 import BeautifulSoup

from backend.sources.dom_extractor import extract_blocks_and_quality, extract_document_metadata


def _extract(body: str):
    blocks, _, report = extract_blocks_and_quality(
        "pap_latexml",
        f'<article class="ltx_document"><h1 class="ltx_title_document">Test paper</h1>{body}</article>',
        source_kind="arxiv_html",
    )
    assert report.passed
    return blocks[1:]


@pytest.mark.parametrize("label", ["Keywords:", "key words：", "INDEX TERMS:"])
def test_standalone_keywords_stay_out_of_abstract_blocks_and_metadata(label):
    prose = "Our study reports how keywords: inference and caching describe the results."
    markup = f"""
      <div class="ltx_abstract" id="abstract1">
        <h6 class="ltx_title_abstract">Abstract</h6>
        <p class="ltx_p" id="abstract1.p1.1">{prose}</p>
        <p class="ltx_p" id="abstract1.p1.2"><span class="ltx_font_bold">{label}</span> inference, KV cache.</p>
      </div>
    """
    abstract, keywords = _extract(markup)
    assert abstract.en_plain == prose and abstract.kind == "abstract"
    assert keywords.en_plain == f"{label} inference, KV cache." and keywords.kind == "paragraph"
    assert "ltx_keywords" in keywords.dom_attrs["class"].split()
    assert extract_document_metadata(markup)["abstract_en"] == prose
    assert extract_document_metadata(
        f'<meta name="citation_abstract" content="Abstract:&#10;{prose}&#10;{label} inference, KV cache.">'
    )["abstract_en"] == prose


def test_abstract_precedes_early_prose_without_crossing_a_teaser_or_section_boundary():
    blocks = _extract("""
      <p id="preamble">An introductory paragraph appears early in the source.</p>
      <figure class="ltx_figure" id="teaser"><img src="teaser.png" alt="Overview">
        <figcaption>Figure 1: An overview of the method.</figcaption></figure>
      <div class="ltx_framed_rectangle" id="p2.pic1">
        <h4>An introductory note</h4><p id="callout-first">Provenance and series.</p>
        <p id="callout-second">What changed in this edition.</p>
      </div>
      <div class="ltx_abstract" id="abstract1"><p id="abstract-first">The abstract begins here.</p>
        <p id="abstract-second">The rest of the abstract follows.</p></div>
      <h2 id="introduction">Introduction</h2>
      <p id="body-prose">Prose inside the section stays in place.</p>
      <div class="ltx_abstract" id="late-abstract"><p id="late">A later abstract stays in place.</p></div>
    """)
    ids = [block.dom_attrs.get("id") for block in blocks]
    assert ids.index("teaser") < ids.index("abstract-first")
    assert next(i for i, block in enumerate(blocks) if block.kind == "caption") < ids.index("abstract-first")
    assert ids.index("abstract-first") + 1 == ids.index("abstract-second")
    assert ids.index("abstract-second") < ids.index("preamble") < ids.index("callout-first") < ids.index("callout-second")
    assert ids[-3:] == ["introduction", "body-prose", "late"]
    callout = [block for block in blocks if block.dom_attrs.get("callout_id")]
    assert [b.en_plain for b in callout] == ["An introductory note", "Provenance and series.", "What changed in this edition."]
    assert [b.order_index for b in callout] == list(range(callout[0].order_index, callout[0].order_index + 3))


def test_top_level_paragraph_fragments_coalesce_and_keep_their_anchors():
    [merged, separate] = _extract('''
        <div class="ltx_para" id="p1">
          <p class="ltx_p" id="p1.1">The first fragment</p>
          <p class="ltx_p" id="p1.2">continues on the same line.</p>
        </div>
        <div class="ltx_para" id="p2"><p class="ltx_p" id="p2.1">A separate paragraph.</p></div>
    ''')

    assert merged.en_plain == "The first fragment continues on the same line."
    assert merged.dom_attrs["id"] == "p1.1"
    assert BeautifulSoup(merged.en_html, "html.parser").select_one("#p1\\.2").name == "span"
    assert separate.dom_attrs["id"] == "p2.1"


def test_qwen_cjk_fragments_merge_with_links_math_and_anchors():
    prefix = "S5.SS3.SSS2.Px2.p1"
    [block] = _extract(f"""
        <div class="ltx_para" id="{prefix}">
          <p class="ltx_p" id="{prefix}.1">In <a class="ltx_ref" href="#{prefix}.5">Figure 20</a>, GPT Image 1 and Seedream 3.0 generate distorted characters (missed</p>
          <!-- TeX mode switch -->
          <p class="ltx_p" id="{prefix}.2"><span class="ltx_text" lang="zh">”远”</span>and</p>
          <span id="cjk-anchor"></span>
          <p class="ltx_p" id="{prefix}.3">”善”in GPT Image 1, missed</p>
          <p class="ltx_p" id="{prefix}.4">”智”and</p>
          <p class="ltx_p" id="{prefix}.5">”机”in Seedream 3.0), while <a class="ltx_ref" href="#{prefix}.2">other models</a> preserve <math alttext="x"><mi>x</mi></math>.</p>
        </div>
    """)

    assert block.kind == "paragraph" and block.translatable
    assert block.dom_attrs["id"] == f"{prefix}.1"
    assert block.en_plain == (
        "In Figure 20, GPT Image 1 and Seedream 3.0 generate distorted characters (missed "
        "”远”and ”善”in GPT Image 1, missed ”智”and ”机”in Seedream 3.0), while other models preserve x."
    )
    fragment = BeautifulSoup(block.en_html, "html.parser")
    assert [(a["href"], a.get_text()) for a in fragment.select("a.ltx_ref")] == [
        (f"#{prefix}.5", "Figure 20"),
        (f"#{prefix}.2", "other models"),
    ]
    assert [tag["id"] for tag in fragment.find_all(id=True)] == [
        f"{prefix}.2", "cjk-anchor", f"{prefix}.3", f"{prefix}.4", f"{prefix}.5",
    ]
    assert fragment.select_one('span[lang="zh"]').get_text() == "”远”"
    assert fragment.select_one("math mi").get_text() == "x"
    assert [placeholder.kind for placeholder in block.placeholders] == ["link", "link", "math"]


def test_z_image_translation_fragments_merge_inside_list_item():
    [first, second] = _extract("""
        <ol class="ltx_enumerate">
          <li class="ltx_item">
            <span class="ltx_tag_item">1.</span>
            <div class="ltx_para" id="A1.I10.i1.p3">
              <p class="ltx_p" id="A1.I10.i1.p3.1">(Translation:</p>
              <p class="ltx_p" id="A1.I10.i1.p3.2">Replace the dog with a Shiba Inu.)</p>
            </div>
          </li>
          <li class="ltx_item"><p class="ltx_p" id="A1.I10.i2.p3.1">Another prompt.</p></li>
        </ol>
    """)

    assert [first.kind, second.kind] == ["list_item", "list_item"]
    assert first.en_plain == "1. (Translation: Replace the dog with a Shiba Inu.)"
    assert first.dom_attrs["id"] == "A1.I10.i1.p3.1"
    assert second.en_plain == "Another prompt."


@pytest.mark.parametrize(("left", "right", "expected"), [
    ('characters "', '世德堂" on it', 'characters "世德堂" on it'),
    ("the heading reads ’", "通义多模态交互出版社’.", "the heading reads ’通义多模态交互出版社’."),
    ("We used (", "one test).", "We used (one test)."),
    ("We confirmed it", ", then ran another test.", "We confirmed it, then ran another test."),
    ("First result ", " confirmed.", "First result confirmed."),
])
def test_paragraph_fragment_spacing_in_nested_divs(left: str, right: str, expected: str):
    [block] = _extract(f"""
        <div class="ltx_para" id="S1.p1"><div>
          <div class="ltx_p" id="S1.p1.1">{left}</div>
          <div class="ltx_p" id="S1.p1.2" lang="en">{right}</div>
        </div></div>
    """)

    assert block.en_plain == expected
    assert BeautifulSoup(block.en_html, "html.parser").find("span", id="S1.p1.2")["lang"] == "en"


def test_paragraph_fragments_stay_separate_on_either_side_of_display_equation():
    [first, equation, last] = _extract("""
        <div class="ltx_para" id="S1.p1">
          <p class="ltx_p" id="S1.p1.1">The objective is defined as follows.</p>
          <table class="ltx_equation" id="S1.E1">
            <tr><td><math alttext="x=y" display="block"><mi>x</mi><mo>=</mo><mi>y</mi></math></td></tr>
          </table>
          <p class="ltx_p" id="S1.p1.2">This is the objective we optimize.</p>
        </div>
    """)

    assert [first.kind, equation.kind, last.kind] == ["paragraph", "passthrough", "paragraph"]
    assert [block.dom_attrs["id"] for block in (first, equation, last)] == ["S1.p1.1", "S1.E1", "S1.p1.2"]
    assert "x=y" in equation.en_html


@pytest.mark.parametrize("barrier", [
    '<figure class="ltx_figure"><img src="plot.png" alt="A plot"></figure>',
    '<table class="ltx_tabular"><tr><td>Value</td></tr></table>',
    '<ul><li>Another item.</li></ul>',
    '<h3>Another heading</h3>',
    '<div class="ltx_framed_rectangle"></div>',
    '<div class="ltx_para" id="S1.p2"></div>',
    'Intervening prose.',
])
def test_paragraph_fragments_stay_separate_across_other_content(barrier: str):
    blocks = _extract(f"""
        <div class="ltx_para" id="S1.p1">
          <p class="ltx_p" id="S1.p1.1">The first passage.</p>
          {barrier}
          <p class="ltx_p" id="S1.p1.2">The next passage.</p>
        </div>
    """)

    assert [(block.dom_attrs["id"], block.en_plain) for block in (blocks[0], blocks[-1])] == [
        ("S1.p1.1", "The first passage."),
        ("S1.p1.2", "The next passage."),
    ]


@pytest.mark.parametrize(("next_parent", "next_id"), [
    ("S1.p2", "S1.p2.1"),
    ("S1.p2", "S1.p1.2"),
])
def test_paragraph_fragments_stay_inside_their_latexml_parent(next_parent: str, next_id: str):
    [first, last] = _extract(f"""
        <div class="ltx_para" id="S1.p1">
          <p class="ltx_p" id="S1.p1.1">The first paragraph.</p>
        </div>
        <div class="ltx_para" id="{next_parent}">
          <p class="ltx_p" id="{next_id}">The next paragraph.</p>
        </div>
    """)

    assert [first.en_plain, last.en_plain] == ["The first paragraph.", "The next paragraph."]


@pytest.mark.parametrize("next_id", ["S1.p1.1", "S1.p2.3"])
def test_direct_siblings_need_the_same_prefix_and_increasing_fragment_numbers(next_id: str):
    [first, last] = _extract(f"""
        <div>
          <p class="ltx_p" id="S1.p1.2">The first paragraph.</p>
          <p class="ltx_p" id="{next_id}">The next paragraph.</p>
        </div>
    """)

    assert [first.en_plain, last.en_plain] == ["The first paragraph.", "The next paragraph."]
