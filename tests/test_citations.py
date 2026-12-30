from __future__ import annotations

import io
import json
import tarfile
import zipfile
import zlib
from html import escape
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pymupdf
import pytest
from bs4 import BeautifulSoup

from backend.config import get_paper_dir
from backend.db import Database
from backend.schemas import PaperBlock, PaperFrontMatter
from backend.security import render_translated_html
from backend.sources import internal_refs, pdf_vlm_parser
from backend.sources.citations import normalize_citations, repair_citations
from backend.sources.dom_extractor import (
    _tokenize_inline_content,
    extract_blocks_and_quality,
)
from backend.sources.reference_resolver import _looks_like_authors
from backend.translator.pipeline import TranslationPipeline

PAPER = "pap_citation_fixture"


def _dom(markup: str | None) -> BeautifulSoup:
    return BeautifulSoup(markup or "", "html.parser")


def _links(markup: str | None) -> list[tuple[str, str]]:
    return [(anchor.get_text(), str(anchor["href"])) for anchor in _dom(markup).select("a[href]")]


def _block(order: int, markup: str, **kwargs) -> PaperBlock:
    text, plain, placeholders = _tokenize_inline_content(_dom(markup))
    attrs = {
        "paper_id": PAPER, "block_id": f"b_{order:04d}", "order_index": order,
        "en_html": markup, "en_text": text, "en_plain": plain, "placeholders": placeholders,
    }
    return PaperBlock(**(attrs | kwargs))


def _items(*entries: str) -> str:
    return '<div class="ltx_bibliography">' + "".join(entries) + "</div>"


def _item(body: str, *, identifier: str = "", tag: str = "") -> str:
    attr = f' id="{escape(identifier)}"' if identifier else ""
    label = f'<span class="ltx_tag_bibitem">{escape(tag)}</span> ' if tag else ""
    return f'<div class="ltx_bibitem"{attr}>{label}{escape(body)}</div>'


def _bib(order: int, *entries: str) -> PaperBlock:
    return _block(
        order, _items(*entries), kind="passthrough", dom_tag="div",
        dom_attrs={"class": "ltx_bibliography"}, translatable=False, status="skipped",
    )


@pytest.mark.parametrize("single_block", [True, False])
async def test_anchors_preserve_existing_ids_and_reserve_numeric_targets(single_block: bool) -> None:
    entries = [
        _item("A. Able. A report. 2025."),
        _item("B. Baker. A method. 2026.", identifier="custom.ref-3", tag="[3]"),
        _item("C. Clay. A study. 2025.", tag="1."),
        _item("D. Das. Other work. 2024.", identifier="collision"),
    ]
    bibs = [_bib(1, *entries)] if single_block else [_bib(i, item) for i, item in enumerate(entries, 1)]
    blocks = [
        _block(0, "For related work see [1, 3]."),
        *bibs,
        _block(5, "An existing independent target.", dom_attrs={"id": "collision"}),
    ]
    repaired = normalize_citations(blocks, source_kind="local_pdf")
    ids = [tag["id"] for block in repaired for tag in _dom(block.en_html).select(".ltx_bibitem")]
    assert ids == ["bib.bib2", "custom.ref-3", "bib.bib1", "bib.bib4"]
    assert _links(repaired[0].en_html) == [("1", "#bib.bib1"), ("3", "#custom.ref-3")]
    assert repaired[-1].dom_attrs["id"] == "collision"
    assert sum(len(_dom(block.en_html).select(".ltx_bibitem[id]")) for block in bibs) == 2
    assert normalize_citations(repaired, source_kind="local_pdf") == repaired
    assert await repair_citations(repaired, source_kind="local_pdf") == repaired


def test_pdf_build_links_author_year_styles_and_numbered_references(tmp_path: Path) -> None:
    text = (
        "Prior work (Chhikara et al. 2025; Fei et al., 2026; Vaswani et al., 2017). "
        "(Jiang, Hao, et al. 2025; Jiang, Yuan, et al. 2025) are two separate works. "
        "The comparison uses (LoCoMo (Maharana et al. 2024), LoCoMo-Refined (Mem-eval-suite Team 2026)). "
        "Other systems include (Mem0 2026; OpenBear AI 2026; Supermemory 2026; ScriptMem Team 2026). "
        "Chhikara et al. (2025), Smith and Jones (2023), and Smith & Jones (2023) report related results. "
        "See Figure 1, Table 2, Section 3.2 and Appendix A."
    )
    _Element = pdf_vlm_parser._Element
    entries = [
        "P. Chhikara, J. Jones, et al. (2025). Results.",
        "Fei, A. and C. Doe. 2026. A report.",
        "A. Vaswani et al. Attention Is All You Need. 2017.",
        "Jiang, B., Z. Hao, et al. (2025). First.",
        "Jiang, B., Y. Yuan, et al. (2025). Second.",
        "Maharana, A., and B. Doe (2024). Results.",
        "Mem-eval-suite Team (2026). Benchmark.",
        "Mem0 (2026). Methods.",
        "OpenBear AI (2026). A report.",
        "Supermemory (2026). Results.",
        "ScriptMem Team (2026). Memory.",
        "Smith, A. and B. Jones. 2023. A controlled trial.",
    ]
    result = pdf_vlm_parser._build_document(PAPER, [
        _Element("heading", 1, "3.2 Methods", level=2),
        _Element("paragraph", 1, text),
        _Element("table", 1, rows=[["Model", "Score"], ["Method", "10"]]),
        _Element("caption", 1, "Table 2: Main results. Compare Figure 1."),
        _Element("caption", 1, "Figure 1: Summary."),
        _Element("heading", 2, "Appendix A. Supplementary results"),
        _Element("paragraph", 2, "The setup evaluates the same outcomes against a second independent control."),
        *[_Element("bibliography", 2, item) for item in entries],
    ], tmp_path, None)
    assert result.failure_reason is None
    body = result.blocks[1]
    hrefs = [href for _, href in _links(body.en_html)]
    assert hrefs[:14] == [
        *(f"#bib.bib{n}" for n in range(1, 12)), "#bib.bib1", "#bib.bib12", "#bib.bib12",
    ]
    assert hrefs[14:] == [
        f"#{result.blocks[4].dom_attrs['id']}",
        f"#{result.blocks[2].dom_attrs['id']}",
        f"#{result.blocks[0].dom_attrs['id']}",
        f"#{result.blocks[5].dom_attrs['id']}",
    ]
    assert _links(result.blocks[3].en_html) == [("Figure 1", hrefs[14])]
    assert not _links(result.blocks[4].en_html)
    assert sum(item.kind == "cite" for item in body.placeholders) == 14


@pytest.mark.parametrize("name", ["Mem0", "Qwen2.5", "GPT-4", "Mem-eval-suite Team", "3Blue1Brown", "OpenBear AI"])
def test_reference_resolver_accepts_organization_names(name: str) -> None:
    assert _looks_like_authors(name)
    assert not _looks_like_authors("Performance increases with additional data")
    assert not _looks_like_authors("Evaluation uses 3 separate benchmarks")


async def test_numeric_citations_and_protected_content() -> None:
    blocks = [
        _block(
            0, "See [1], [1, 2], [1-3], ［２］, [1，3] and [9]. "
            '<cite>[2, 3]</cite> <cite>[1–2]</cite> <code>[1]</code> '
            '<span class="pf-math">[1]</span><math><mtext>[3]</mtext></math>'
            '<svg><text>[1]</text></svg><pre>[2]</pre><a href="#extra">[2]</a> [1–9].',
        ),
        _bib(1, *(_item("A. Author. A study.", tag=f"[{i}]") for i in range(1, 4))),
    ]
    repaired = await repair_citations(blocks)
    doc = _dom(repaired[0].en_html)
    assert [
        [tag["href"] for tag in cite.select("a")] for cite in doc.select("cite")
    ] == [
        ["#bib.bib1"], ["#bib.bib1", "#bib.bib2"], ["#bib.bib1", "#bib.bib2", "#bib.bib3"],
        ["#bib.bib2"], ["#bib.bib1", "#bib.bib3"], ["#bib.bib2", "#bib.bib3"], ["#bib.bib1", "#bib.bib2"],
    ]
    assert "[9]" in doc.get_text() and "[1–9]" in doc.get_text() and "［２］" in doc.get_text()
    assert not doc.select("cite cite, code a, pre a, math a, svg a, .pf-math a, a a")
    assert await repair_citations(repaired) == repaired


@pytest.mark.parametrize("label", ["[0, 1]", "[1, 256]", "[1-3]", "[1-4]", "[1, 2–4]", "[1, 5-2]", "［２，９］"])
async def test_numeric_citation_groups_require_every_printed_number(label: str) -> None:
    text = f"Compare {label}. The explicit form is <cite>{label}</cite>."
    blocks = [
        _block(0, text),
        _bib(1, *(_item("A. Author. A study.", identifier=f"bib.bib{i}", tag=f"[{i}]") for i in (1, 2, 4, 5))),
    ]
    llm = SimpleNamespace(complete=AsyncMock())
    assert normalize_citations(blocks, source_kind="local_pdf") == blocks
    assert await repair_citations(blocks, source_kind="local_pdf", llm=llm) == blocks
    llm.complete.assert_not_awaited()


async def test_linked_html_leaves_plain_numeric_brackets_but_repairs_explicit_cite() -> None:
    blocks = [
        _block(0, 'Prior work <cite>[<a href="#bib.bib1">1</a>]</cite>.'),
        _block(1, 'The intervals [1, 5] and [1-5] include [3]. A citation <cite>[1-5]</cite> follows.'),
        _bib(2, *(_item("A. Author. A study.", identifier=f"bib.bib{i}", tag=f"[{i}]") for i in range(1, 6))),
    ]
    llm = SimpleNamespace(complete=AsyncMock())
    repaired = await repair_citations(blocks, source_kind="arxiv_html", llm=llm)
    assert repaired[0] == blocks[0]
    assert repaired[1].en_html.startswith("The intervals [1, 5] and [1-5] include [3].")
    assert _links(repaired[1].en_html) == [(str(i), f"#bib.bib{i}") for i in range(1, 6)]
    assert await repair_citations(repaired, source_kind="arxiv_html", llm=llm) == repaired
    llm.complete.assert_not_awaited()


@pytest.mark.parametrize("numbered", [False, True])
async def test_latexml_year_anchors_use_preceding_author_within_each_citation(numbered: bool) -> None:
    markup = (
        'Prior <cite>(Vaswani et al., <a href="#bib.bib1">2017</a>; '
        '<em>Devlin</em> et al., <a href="#bib.bib1">2019</a>; '
        'Lee et al. (<a href="#bib.bib2">[2025a]</a>))</cite>.'
    )
    names = [("Vaswani", "2017"), ("Devlin", "2019"), ("Lee", "2025a")]
    blocks = [
        _block(0, markup, draft_zh_html="相关研究见 " + markup),
        _bib(1, *(
            _item(f"A. {name}. A study. {year}.", identifier=f"bib.bib{i}", tag=f"[{i}]" if numbered else f"{name} [{year}]")
            for i, (name, year) in enumerate(names, 1)
        )),
    ]
    llm = SimpleNamespace(complete=AsyncMock())
    repaired = await repair_citations(blocks, source_kind="arxiv_html", llm=llm)
    expected = [("2017", "#bib.bib1"), ("2019", "#bib.bib2"), ("[2025a]", "#bib.bib3")]
    for html in (repaired[0].en_html, repaired[0].draft_zh_html, repaired[0].placeholders[0].raw_html):
        assert _links(html) == expected
    assert await repair_citations(repaired, source_kind="arxiv_html", llm=llm) == repaired
    llm.complete.assert_not_awaited()


async def test_bare_year_is_not_a_numeric_reference_without_numbering_evidence() -> None:
    blocks = [
        _block(
            0, 'Published <a href="#bib.bib1">2017</a>. '
            'Prior work <cite>(the baseline, <a href="#bib.bib1">2017</a>)</cite>. '
            'Explicit number <cite>[<a href="#bib.bib1">2017</a>]</cite>.',
        ),
        _bib(
            1, _item("A. Vaswani. A study. 2017.", identifier="bib.bib1", tag="[1]"),
            _item("A. Doe. Another study. 2025.", identifier="bib.bib2017", tag="[2017]"),
        ),
    ]
    llm = SimpleNamespace(complete=AsyncMock())
    repaired = await repair_citations(blocks, source_kind="arxiv_html", llm=llm)
    assert _links(repaired[0].en_html) == [
        ("2017", "#bib.bib1"), ("2017", "#bib.bib1"), ("2017", "#bib.bib2017"),
    ]
    llm.complete.assert_not_awaited()


async def test_fix_wrong_and_dangling_links_but_preserve_latexml_numeric_author_year_links() -> None:
    blocks = [
        _block(
            0, 'Prior <cite><a href="#bib.missing">Baker 2024</a></cite>, '
            '<cite><a href="#bib.bib3">Able et al. (2025)</a></cite>, '
            '<cite><a href="#bib.bib2">3</a></cite>, '
            '<cite>[<a href="#bib.bib1">1</a>]</cite>, '
            '<cite><a href="#bib.missing">[2]</a></cite>, '
            '<cite>(Baker 2024; Able et al. 2025)</cite>, and <cite>Baker 2024</cite>.',
        ),
        _bib(
            1,
            _item("Anthropic. A report.", identifier="bib.bib1", tag="Anthropic [2026]"),
            _item("Baker, J. (2024). Results.", identifier="bib.bib2", tag="[2]"),
            _item("Able, J. (2025). A study.", identifier="bib.bib3", tag="3."),
        ),
    ]
    # Swap the author-year case so its original destination contradicts the label.
    blocks[0] = _block(0, blocks[0].en_html.replace('href="#bib.bib3">Able', 'href="#bib.bib2">Able'))
    llm = SimpleNamespace(complete=AsyncMock())
    repaired = await repair_citations(blocks, source_kind="arxiv_html", llm=llm)
    assert [href for _, href in _links(repaired[0].en_html)] == [
        "#bib.bib2", "#bib.bib3", "#bib.bib3", "#bib.bib1", "#bib.bib2", "#bib.bib2", "#bib.bib3", "#bib.bib2",
    ]
    assert '<a href="#bib.bib1">1</a>' in repaired[0].en_html
    assert repaired[0].en_text == blocks[0].en_text
    assert not _dom(repaired[0].en_html).select("cite cite")
    assert await repair_citations(repaired, source_kind="arxiv_html", llm=llm) == repaired
    llm.complete.assert_not_awaited()


@pytest.mark.parametrize("separator", [". ", "! ", "? ", "; ", ": ", "。", "\n"])
async def test_narrative_citation_starts_after_sentence_boundary(separator: str) -> None:
    text = f"ImageNet{separator}Foo et al. (2025) report comparable results."
    blocks = [
        _block(0, text),
        _bib(
            1, _item("J.-P. Foo. Comparable results. 2025.", identifier="bib.foo"),
            _item("A different study.", identifier="bib.imagenet-foo", tag="ImageNet Foo [2025]"),
        ),
    ]
    repaired = await repair_citations(blocks, source_kind="local_pdf")
    assert _links(repaired[0].en_html) == [("Foo et al. (2025)", "#bib.foo")]
    assert repaired[0].en_html.startswith(f"ImageNet{separator}<cite")
    assert _dom(repaired[0].en_html).get_text() == text
    assert not _looks_like_authors("ImageNet. Foo")
    assert _looks_like_authors("J.-P. Foo et al.")


async def test_date_and_venue_mentions_do_not_trigger_review_without_a_bibliographic_author() -> None:
    blocks = [
        _block(
            0, 'Earlier <cite><a href="#bib.foo">Foo (2025)</a></cite> introduced the method. '
            'It ran (March 2025) through (November 2026), including an interval (May 2025 - November 2025). '
            'It was discussed at the conference (ICLR 2025). NeurIPS (2026) covered another theme.',
        ),
        _bib(1, _item("A. Foo. The method. 2025.", identifier="bib.foo")),
    ]
    llm = SimpleNamespace(complete=AsyncMock())
    assert await repair_citations(blocks, source_kind="arxiv_html", llm=llm) == blocks
    llm.complete.assert_not_awaited()


async def test_fullwidth_years_and_known_author_names_that_are_also_dates_or_venues() -> None:
    blocks = [
        _block(0, "参见（March ２０２５；ICLR ２０２６）。"),
        _bib(
            1, _item("J. March. A methodology. 2025.", identifier="bib.march"),
            _item("ICLR (2026). Program details.", identifier="bib.iclr"),
        ),
    ]
    repaired = await repair_citations(blocks, source_kind="local_pdf")
    assert _links(repaired[0].en_html) == [("March ２０２５", "#bib.march"), ("ICLR ２０２６", "#bib.iclr")]


async def test_grounded_review_is_batched_and_validates_ids_and_confidence() -> None:
    blocks = [
        _block(
            0, 'The first study <a href="#bib.unknown">Reed (2023)</a> used matched pairs. '
            'An independent result (Reed et al., 2023) has the same protocol. '
            'The third claim is [?]. A fourth citation is (?). The replication follows (Johnson 2024). '
            'The manual is cited (Lee 2022).',
        ),
        _bib(
            1, _item("J. Reed. Matched pairs. 2024.", identifier="bib.reed"),
            _item("T. Lee. Analysis. 2022.", identifier="bib.lee"),
            _item("K. Lee. User manual. 2022.", identifier="bib.lee2"),
            _item("A. Doe. Studies. 2025.", identifier="bib.doe"),
        ),
    ]
    answers = {
        "Reed (2023)": ("bib.reed", "high"),
        "Reed et al., 2023": ("bib.reed", "high"),
        "[?]": ("bib.doe", "high"),
        "(?)": ("bib.doe", "low"),
        "Johnson 2024": ("bib.hallucinated", "high"),
        "Lee 2022": ("bib.lee2", "high"),
    }

    async def complete(**request):
        payload = json.loads(request["user_prompt"])
        assert set(payload["bibliography"]) == {"bib.reed", "bib.lee", "bib.lee2", "bib.doe"}
        return json.dumps({"repairs": [
            {"id": item["id"], "bib_id": answers[item["text"]][0], "confidence": answers[item["text"]][1]}
            for item in payload["citations"]
        ]}), "offline"

    llm = SimpleNamespace(complete=AsyncMock(side_effect=complete))
    repaired = await repair_citations(blocks, source_kind="local_pdf", llm=llm)
    assert _links(repaired[0].en_html) == [
        ("Reed (2023)", "#bib.reed"), ("Reed et al., 2023", "#bib.reed"), ("[?]", "#bib.doe"), ("Lee 2022", "#bib.lee2"),
    ]
    assert "(?)" in repaired[0].en_html and "Johnson 2024" in repaired[0].en_html
    llm.complete.assert_awaited_once()
    assert await repair_citations(repaired, source_kind="local_pdf", llm=llm) == repaired
    followup = json.loads(llm.complete.await_args.kwargs["user_prompt"])
    assert {item["text"] for item in followup["citations"]} == {"(?)", "Johnson 2024"}


async def test_year_outside_existing_anchor_repairs_atomic_placeholder_in_all_views() -> None:
    paragraph = _block(0, '<a href="#bib.wrong">Baker et al.</a> (2024) give a reliable baseline.')
    zh = '可靠基线见 <ph id="0"/>。'
    blocks = [
        paragraph.model_copy(update={"draft_zh": zh, "draft_zh_html": render_translated_html(zh, paragraph.placeholders)}),
        _bib(1, _item("A. Reader. An unrelated report. 2023.", identifier="bib.wrong"),
             _item("B. Baker. A baseline. 2024.", identifier="bib.baker")),
    ]
    llm = SimpleNamespace(complete=AsyncMock())
    repaired = await repair_citations(blocks, source_kind="arxiv_html", llm=llm)
    body = repaired[0]
    for markup in (body.en_html, body.draft_zh_html, body.placeholders[0].raw_html):
        assert _links(markup) == [("Baker et al.", "#bib.baker")]
    assert body.draft_zh == zh and body.en_text == paragraph.en_text
    assert await repair_citations(repaired, source_kind="arxiv_html", llm=llm) == repaired
    llm.complete.assert_not_awaited()


async def test_reviewer_can_confirm_existing_link_despite_an_author_year_typo() -> None:
    blocks = [
        _block(0, 'We follow <cite><a href="#bib.clay">Clay (2023)</a></cite> for the original protocol.'),
        _bib(1, _item("A. Clay. Original protocol. 2024.", identifier="bib.clay")),
    ]
    llm = SimpleNamespace(complete=AsyncMock(return_value=(
        json.dumps({"repairs": [{"id": "r1", "bib_id": "bib.clay", "confidence": "high"}]}), "offline",
    )))
    repaired = await repair_citations(blocks, source_kind="arxiv_html", llm=llm)
    assert _links(repaired[0].en_html) == _links(blocks[0].en_html)
    assert await repair_citations(repaired, source_kind="arxiv_html", llm=llm) == repaired
    llm.complete.assert_awaited_once()


async def test_linked_html_requires_semantic_review_for_plain_author_year_in_each_language() -> None:
    blocks = [
        _block(0, 'Earlier <cite><a href="#bib.model">OpenAI (2025)</a></cite> described the model card.'),
        _block(
            1, "The evaluation follows the penalty scheme of OpenAI (2025) for Codeforces Elo.",
            draft_zh_html="评分使用 OpenAI（2025）的 Codeforces Elo 罚分。",
            polished_zh_html="罚分方案沿用 OpenAI (2025) 的 Codeforces Elo。",
        ),
        _bib(2, _item("OpenAI (2025). GPT-OSS model card.", identifier="bib.model")),
    ]
    # Fresh HTML extraction is synchronous and must leave the isolated mention alone.
    assert normalize_citations(blocks, source_kind="arxiv_html")[1].en_html == blocks[1].en_html

    async def complete(**request):
        payload = json.loads(request["user_prompt"])
        citation, = payload["citations"]
        assert "Codeforces Elo" in citation["context"]
        assert citation["candidates"] == ["bib.model"]
        return json.dumps({"repairs": [{"id": citation["id"], "bib_id": None, "confidence": "high"}]}), "offline"

    llm = SimpleNamespace(complete=AsyncMock(side_effect=complete))
    assert await repair_citations(blocks, source_kind="arxiv_html", llm=llm) == blocks
    llm.complete.assert_awaited_once()


async def test_pdf_named_link_is_only_corroboration(tmp_path: Path) -> None:
    path = tmp_path / "origin.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((50, 60), "Reader et al. (2023)")
        page.insert_text((50, 400), "W. Wrong. A different study, 2023.")
        page.insert_link({"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(48, 48, 170, 63), "uri": "https://example.net/"})
        doc.save(path)
    with pymupdf.open(path) as doc:
        page = doc[0]
        xref = page.get_links()[0]["xref"]
        doc.xref_set_key(xref, "A", "<< /S /GoTo /D (cite.wrong) >>")
        doc.xref_set_key(
            doc.pdf_catalog(), "Names", f"<< /Dests << /Names [(cite.wrong) [{page.xref} 0 R /XYZ 50 389 0]] >> >>",
        )
        doc.saveIncr()

    async def complete(**request):
        payload = json.loads(request["user_prompt"])
        citation, = payload["citations"]
        hint, = citation["pdf_links"]
        assert hint["name"] == "cite.wrong"
        assert "Reader" in hint["label"]
        assert "A different study" in hint["target_text"]
        return json.dumps({"repairs": [{"id": citation["id"], "bib_id": "bib.right", "confidence": "high"}]}), "offline"

    blocks = [
        _block(0, '<a href="#bib.wrong">Reader et al. (2023)</a> reports the current benchmark.'),
        _bib(1, _item("W. Wrong. A different study, 2023.", identifier="bib.wrong"),
             _item("A. Reader. Current benchmark, 2024.", identifier="bib.right")),
    ]
    out = await repair_citations(blocks, pdf_path=path, llm=SimpleNamespace(complete=AsyncMock(side_effect=complete)))
    assert _links(out[0].en_html) == [("Reader et al. (2023)", "#bib.right")]


async def test_bilingual_links_preserve_stored_translation_placeholders_and_svg() -> None:
    blocks = [
        _block(
            0, 'As shown in Figure 1 and Table 2, (Mem0 2026; Smith &amp; Jones 2023) '
            'uses <math id="stable-math"><mi>x</mi></math> and '
            '<cite><a href="#bib.unknown">Jones (2024)</a></cite>. See Section 3.2 and Appendix A.',
        ),
        _block(1, "Figure 1: Schematic. See Table 2.", kind="caption", dom_tag="figcaption"),
        _block(2, "Table 2: Results.", kind="caption", dom_tag="figcaption"),
        _block(3, "3.2. Methods, see Figure 1", kind="heading", section_id="methods", section_level=2),
        _block(4, "Appendix A: Figures", kind="heading", section_id="appendix-a", section_level=1),
        _bib(5, _item("Mem0. A report. 2026."),
             _item("A. Smith and B. Jones. 2023. A study."),
             _item("B. Jones (2024). A study.", identifier="bib.jones")),
    ]
    source = blocks[0]
    draft = '第 3.2 节见图 1 和表 2。附录 A。<ph id="1"/> 讨论 <ph id="0"/>。（Mem0，2026；Smith ＆ Jones 2023）'
    polished = '如图 1 所示（Mem0 2026；Smith and Jones，2023），见表 2、第 3.2 节、附录 A。<ph id="0"/> <ph id="1"/>'
    blocks[0] = source.model_copy(update={
        "draft_zh": draft, "draft_zh_html": render_translated_html(draft, source.placeholders),
        "polished_zh": polished, "polished_zh_html": render_translated_html(polished, source.placeholders),
        "status": "polished", "active_zh_version": "polished", "version": 7,
    })
    blocks[1] = blocks[1].model_copy(update={"draft_zh_html": "<strong>图 1</strong>：概要。见表 2。"})
    repaired = await repair_citations(blocks, source_kind="local_pdf")
    body = repaired[0]
    assert body.en_text == source.en_text and body.en_plain == source.en_plain
    assert body.draft_zh == draft and body.polished_zh == polished
    assert (body.status, body.active_zh_version, body.version) == ("polished", "polished", 7)
    assert [item.id for item in body.placeholders] == ["0", "1"]
    assert body.placeholders[0] == source.placeholders[0]
    assert _links(body.placeholders[1].raw_html) == [("Jones (2024)", "#bib.jones")]
    for markup in (body.en_html, body.draft_zh_html, body.polished_zh_html):
        assert {target for _, target in _links(markup)} == {
            f"#{repaired[1].dom_attrs['id']}", f"#{repaired[2].dom_attrs['id']}",
            "#methods", "#appendix-a", "#bib.bib1", "#bib.bib2", "#bib.jones",
        }
    assert _links(repaired[1].draft_zh_html) == [("表 2", f"#{repaired[2].dom_attrs['id']}")]
    assert not _links(repaired[3].en_html)
    assert not _dom(body.draft_zh_html).find(id="stable-math")
    assert "（" in body.draft_zh_html and "；" in body.draft_zh_html and "，" in body.draft_zh_html
    assert _links(render_translated_html(draft, body.placeholders)) == [("Jones (2024)", "#bib.jones")]
    assert await repair_citations(repaired, source_kind="local_pdf") == repaired


async def test_chinese_figure_and_table_links_require_a_word_boundary_or_reference_cue() -> None:
    words = (
        "这些特征代表 2 个主要类别，试图 1 次迭代。发表 3 篇，列表 2 项，意图 1 个。"
        "图表 1、视图 1、地图 1、蓝图 2、热图 1、流程图 1、草图 1。"
    )
    references = "如图 1，见表 2，在表 3 中。图 1 和图 2；（表 1），附图 1、附表 2。"
    blocks = [
        _block(0, "Figure and table references.", draft_zh_html=words + references, polished_zh_html=words + references),
        *(
            _block(i, f"{kind} {number}: Results.", kind="caption", dom_attrs={"id": f"{kind.lower()}-{number}"})
            for i, (kind, number) in enumerate([("Figure", 1), ("Figure", 2), ("Table", 1), ("Table", 2), ("Table", 3)], 1)
        ),
    ]
    repaired = await repair_citations(blocks)
    for html in (repaired[0].draft_zh_html, repaired[0].polished_zh_html):
        assert html.startswith(words)
        assert _links(html) == [
            ("图 1", "#figure-1"), ("表 2", "#table-2"), ("表 3", "#table-3"),
            ("图 1", "#figure-1"), ("图 2", "#figure-2"), ("表 1", "#table-1"),
            ("图 1", "#figure-1"), ("表 2", "#table-2"),
        ]
    assert await repair_citations(repaired) == repaired


async def test_latexml_paragraph_anchor_root_cause_and_legacy_recovery() -> None:
    body = """
      <section id="A5"><h2 class="ltx_title_section">5 Results</h2>
        <p>For further results see <a href="#A5.SS0.SSS0.Px6">this paragraph</a>.</p>
        <section id="A5.SS0.SSS0.Px6">
          <h5 class="ltx_title_paragraph">Independent validation</h5>
          <p id="A5.SS0.SSS0.Px6.p1.1">The extra dataset tests measurement consistency.</p>
        </section>
        <section id="A5.SS0.SSS0.Px7"><h6 id="own-heading">A second paragraph</h6><p>More data.</p></section>
      </section>
    """
    fresh, toc, _ = extract_blocks_and_quality(PAPER, body, source_kind="arxiv_html")
    assert [item.section_id for item in toc] == ["A5"]
    headings = [block for block in fresh if block.kind == "heading"]
    assert [block.dom_attrs["id"] for block in headings] == ["A5", "A5.SS0.SSS0.Px6", "own-heading"]
    assert all(block.section_id == "A5" for block in headings)
    legacy = [
        block.model_copy(update={"dom_attrs": {"class": "ltx_title_paragraph"}})
        if block is headings[1] else block for block in fresh
    ]
    repaired = await repair_citations(legacy, source_kind="arxiv_html")
    assert repaired == fresh
    assert await repair_citations(repaired, source_kind="arxiv_html") == repaired


async def test_dotted_anchor_can_be_attached_with_no_preceding_heading() -> None:
    blocks = [
        _block(0, 'Follow <a href="#S1.Px1">the example</a>.'),
        _block(1, "The corresponding prose.", dom_attrs={"id": "S1.Px1.p1"}),
    ]
    repaired = await repair_citations(blocks)
    assert repaired[1].dom_attrs["id"] == "S1.Px1.p1"
    assert _dom(repaired[1].en_html).find(id="S1.Px1")
    assert await repair_citations(repaired) == repaired


def _tex_source(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    contents = {
        "paper.tex": r"\documentclass{article}\begin{document}\input{sections/method}\end{document}",
        "sections/method.tex": r"""
          % \footnote{This comment does not count.}
          Validation used the first control\footnote{A separate note for readers}.
          The benchmark source is documented online\footnote{\url{https://example.org/~user/one?q=a\&b=1\#wave-quant}}.
          The second source is documented separately\footnote{See the \href{https://example.org/two}{\textbf{live chart}}.}.
          The final source is the old page\footnote{\href{javascript:alert(1)}{<unsafe>}}.
        """,
    }
    with tarfile.open(path, "w:gz") as archive:
        for name, value in contents.items():
            raw = value.encode()
            member = tarfile.TarInfo(name)
            member.size = len(raw)
            archive.addfile(member, io.BytesIO(raw))


def _footnote_ref(identifier: str, mark: int) -> str:
    return f'<a class="pf-footnote-ref" href="#{identifier}"><sup>{mark}</sup></a>'


async def test_footnotes_from_archive_match_context_escape_html_and_keep_ids(tmp_path: Path) -> None:
    archive = tmp_path / "source.tar.gz"
    _tex_source(archive)
    blocks = [
        _block(0, "Validation used the first control" + _footnote_ref("footnote1", 1) + "."),
        _block(1, "A separate note for readers.", kind="footnote", dom_attrs={"id": "footnote1"}),
        # The source and rendered marks may diverge. Nearby words resolve this case.
        _block(2, "The benchmark source is documented online" + _footnote_ref("footnote7", 7) + "."),
        _block(3, "The second source is documented separately" + _footnote_ref("footnote3", 3) + "."),
        _block(4, "The final source is the old page" + _footnote_ref("footnote4", 4) + "."),
        _block(5, "Again " + _footnote_ref("footnote7", 7) + "."),
        _block(6, "No related note " + _footnote_ref("footnote8", 8) + "."),
    ]
    result = await repair_citations(blocks, tex_path=archive)
    assert [block.order_index for block in result] == list(range(len(result)))
    one, two, three = [block for block in result if block.kind == "footnote"][1:]
    assert result[3] == one and result[5] == two and result[7] == three
    assert one.dom_attrs == {"id": "footnote7", "class": "pf-footnote", "data-footnote-mark": "7"}
    assert one.dom_tag == "aside" and not one.translatable and one.status == "skipped"
    url = "https://example.org/~user/one?q=a&b=1#wave-quant"
    assert _links(one.en_html) == [(url, url)]
    assert two.translatable and two.status == "pending"
    assert _links(two.en_html) == [("live chart", "https://example.org/two")]
    assert "&lt;unsafe&gt;" in three.en_html and not _links(three.en_html)
    assert await repair_citations(result, tex_path=archive) == result


@pytest.mark.parametrize("tilde", ["~", r"\~{}", r"\string~"])
def test_tex_footnote_url_decodes_escapes_without_changing_target_or_label(tilde: str) -> None:
    raw = r"https://example.org/" + tilde + r"user/a\_b?q=hello\%20world\&p=1\#wave-quant"
    url = "https://example.org/~user/a_b?q=hello%20world&p=1#wave-quant"
    assert _links(internal_refs._footnote_html(r"\url{" + raw + "}")) == [(url, url)]
    assert _links(internal_refs._footnote_html(r"\href{" + raw + r"}{\textbf{Live chart}}")) == [("Live chart", url)]
    assert internal_refs._footnote_html(r"\nolinkurl{" + raw + "}") == escape(url)
    assert not _links(internal_refs._footnote_html(r"\url{https://example.org/~user/a b}"))


@pytest.mark.parametrize("error", [zlib.error, zipfile.BadZipFile])
async def test_corrupt_tex_archive_keeps_footnote_repair_optional(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[Exception],
) -> None:
    def corrupt(_path: Path) -> None:
        raise error("Corrupt archive")

    monkeypatch.setattr(internal_refs, "extract_tex_footnotes", corrupt)
    blocks = [_block(0, "See the project page" + _footnote_ref("footnote1", 1) + ".")]
    assert await repair_citations(blocks, tex_path=tmp_path / "source.tar.gz") == blocks


@pytest.mark.parametrize("explicit_path", [False, True])
async def test_refresh_structure_persists_repairs_transactionally(tmp_path: Path, explicit_path: bool) -> None:
    db = Database(tmp_path / "offline.db")
    await db.init_db()
    try:
        paper = await db.create_paper(
            canonical_key="fixture:citations", input_raw="offline.html", input_kind="html_url", title="A study",
        )
        archive = tmp_path / "custom-source.tgz" if explicit_path else get_paper_dir(paper.id, tmp_path) / "source.tar.gz"
        _tex_source(archive)
        await db.update_paper(
            paper.id, source_kind="arxiv_html", front_matter=PaperFrontMatter(),
            tex_source_path=str(archive) if explicit_path else None,
        )
        paragraph = _block(
            0, 'The benchmark source is documented online' + _footnote_ref("footnote2", 2)
            + '. See <a href="#bib.missing">Baker (2024)</a>.',
        )
        draft = '在线记录了基准测试来源<ph id="0"/>。参见<ph id="1"/>。'
        paragraph = paragraph.model_copy(update={
            "draft_zh": draft, "draft_zh_html": render_translated_html(draft, paragraph.placeholders),
            "status": "draft", "version": 3,
        })
        bibliography = _bib(1, _item("A. Baker. A study. 2024."))
        await db.replace_paper_blocks(paper.id, [paragraph, bibliography])
        llm = SimpleNamespace(complete=AsyncMock())
        pipeline = TranslationPipeline(db, llm, data_dir=tmp_path)
        await pipeline.refresh_structure(paper.id)
        result = await db.list_blocks(paper.id)
        assert [block.kind for block in result] == ["paragraph", "footnote", "passthrough"]
        assert (result[0].draft_zh, result[0].version, result[0].status) == (draft, 3, "draft")
        assert _links(result[0].draft_zh_html) == [("2", "#footnote2"), ("Baker (2024)", "#bib.bib1")]
        assert _links(result[1].en_html)[0][1] == "https://example.org/~user/one?q=a&b=1#wave-quant"
        llm.complete.assert_not_awaited()
        await pipeline.refresh_structure(paper.id)
        assert await db.list_blocks(paper.id) == result
    finally:
        await db.close()
