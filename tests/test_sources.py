"""Contract-driven unit tests for `backend.sources` (offline, deterministic)."""

from __future__ import annotations

import asyncio
import gzip
import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pymupdf
import pytest
import respx

import backend.security as security_mod
from backend.config import PRESCAN_MAX_CHARS, get_paper_assets_dir
from backend.routes.papers import _ingest_single_input
from backend.scheduler import _decode_resolved
from backend.security import render_translated_html
from backend.sources import (
    AcquiredPaperSources,
    ResolvedInput,
    TexContext,
    acquire_paper_sources,
    ensure_origin_pdf,
    extract_blocks_and_quality,
    extract_document_metadata,
    extract_tex_context,
    resolve_input,
)
from backend.sources.integrity import TEX_PDF_SAME_VERSION
from backend.sources.resolver import (
    extract_pdf_metadata,
    is_high_confidence_paper_match,
    resolved_to_dict,
)

# ---------------------------------------------------------------------------
# Helpers & Offline Fixtures
# ---------------------------------------------------------------------------


def _make_arxiv_atom_xml(
    arxiv_id_with_ver: str,
    title: str,
    authors: list[str],
    summary: str = "We present a scalable architecture for long-context agents.",
) -> str:
    authors_xml = "\n".join(
        f"    <author><name>{author}</name></author>" for author in authors
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>ArXiv Query</title>
  <entry>
    <id>http://arxiv.org/abs/{arxiv_id_with_ver}</id>
    <updated>2026-12-20T00:00:00Z</updated>
    <published>2026-12-01T00:00:00Z</published>
    <title>{title}</title>
    <summary>{summary}</summary>
{authors_xml}
  </entry>
</feed>
"""


def _make_minimal_pdf(path: Path, title: str, authors: str, body: str = "") -> Path:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), title, fontsize=16)
    page.insert_text((72, 104), authors, fontsize=12)
    if body:
        page.insert_text((72, 140), body, fontsize=10)
    doc.set_metadata({"title": title, "author": authors})
    doc.save(path)
    doc.close()
    return path


def _make_tar_gz(path: Path, members: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return path


def test_pdf_metadata_title_is_unwrapped() -> None:
    with pymupdf.open() as pdf:
        pdf.set_metadata({"title": "Learning What to Remember\nAn empirical assessment"})
        page = pdf.new_page()
        page.insert_text((70, 100), "Technical Report\nAbstract\nWe evaluate a method on public benchmarks.")
        result = extract_pdf_metadata(pdf.tobytes())
    assert result["title"] == "Learning What to Remember An empirical assessment"


@pytest.mark.parametrize("centered", [True, False])
def test_pdf_byline_uses_both_columns_only_for_a_centered_title(centered: bool) -> None:
    title = "Signal Recovery"
    title_width = pymupdf.get_text_length(title, fontsize=20)
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=800)
        page.insert_text(((600 - title_width) / 2 if centered else 70, 80), title, fontsize=20)
        page.insert_text((410, 123.4), "Grace Hopper" if centered else "Model Overview", fontsize=11)
        page.insert_text((70, 124), "Ada Lovelace", fontsize=11)
        page.insert_text((70, 152), "Abstract", fontsize=12)
        page.insert_text((70, 167), "Later Capitalized Words", fontsize=11)
        result = extract_pdf_metadata(pdf.tobytes())
    assert result["title"] == title
    expected = ["Ada Lovelace", "Grace Hopper"] if centered else ["Ada Lovelace"]
    assert result["byline_authors"] == result["authors"] == expected


@pytest.fixture(autouse=True)
def _offline_dns_and_fast_rate_limiter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve test domains to a public IP without real DNS and disable 3s sleep in unit tests."""

    async def fake_resolve_host(hostname: str, port: int) -> list[str]:
        if hostname in {"127.0.0.1", "localhost"} or hostname.endswith(".local"):
            return ["127.0.0.1"]
        return ["93.184.216.34"]

    monkeypatch.setattr(security_mod, "_default_resolve_host", fake_resolve_host)

    # Zero out arXiv rate-limiter interval if backend.sources.fetcher exposes it
    try:
        import backend.sources.fetcher as fetcher_mod  # type: ignore[import-not-found]
    except Exception:
        return

    for attr_name in dir(fetcher_mod):
        obj = getattr(fetcher_mod, attr_name, None)
        if obj is None:
            continue
        for field_name in ("min_interval", "_min_interval", "interval", "min_interval_sec"):
            if hasattr(obj, field_name) and isinstance(getattr(obj, field_name), (int, float)):
                monkeypatch.setattr(obj, field_name, 0.0)
    if hasattr(fetcher_mod, "ARXIV_MIN_INTERVAL_SEC"):
        monkeypatch.setattr(fetcher_mod, "ARXIV_MIN_INTERVAL_SEC", 0.0)


# ---------------------------------------------------------------------------
# 1. arXiv Version Stripping & Latest Resolution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("has_pdf", [False, True])
def test_resolved_input_job_payload_round_trip(tmp_path: Path, has_pdf: bool) -> None:
    resolved = ResolvedInput(
        input_raw="sample.pdf", input_kind="pdf_upload" if has_pdf else "pdf_url", canonical_key="sha256:sample",
        origin_pdf_path=tmp_path / "origin.pdf" if has_pdf else None,
        title_hint="Sample paper", authors_hint=["Ada Lovelace"], year_hint=2026, citation_count=3,
    )
    payload = json.loads(json.dumps(resolved_to_dict(resolved)))
    assert payload["origin_pdf_path"] == (str(tmp_path / "origin.pdf") if has_pdf else None)
    if resolved.origin_pdf_path:
        resolved.origin_pdf_path.touch()
    restored = _decode_resolved(payload)
    assert restored == resolved
    assert restored is not None
    assert payload["origin_pdf_path"] == resolved_to_dict(restored)["origin_pdf_path"]


async def test_doi_lookups_overlap_and_share_owned_http_client(monkeypatch: pytest.MonkeyPatch) -> None:
    entered: list[httpx.AsyncClient] = []
    both_started = asyncio.Event()

    async def lookup(doi: str, *, client: httpx.AsyncClient, resolver: object) -> None:
        assert doi == "10.1234/test" and resolver is None and not client.is_closed
        entered.append(client)
        if len(entered) == 2:
            both_started.set()
        await asyncio.wait_for(both_started.wait(), 2)

    monkeypatch.setattr("backend.sources.resolver.query_crossref_doi", lookup)
    monkeypatch.setattr("backend.sources.resolver.query_semantic_scholar_by_doi", lookup)
    resolved = await resolve_input("10.1234/test")
    assert resolved.canonical_key == "doi:10.1234/test"
    assert len(entered) == 2 and entered[0] is entered[1] and entered[0].is_closed


@pytest.mark.parametrize("preferred", [False, True])
async def test_ingest_persists_downloaded_pdf_before_enqueuing_resolved_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, preferred: bool,
) -> None:
    url = "https://publisher.example/download.pdf"
    staged_dir = tmp_path / "uploads"
    staged_dir.mkdir()
    staged = _make_minimal_pdf(staged_dir / "download.pdf", "Publisher PDF", "Ada Lovelace")
    pdf_bytes = staged.read_bytes()
    preferred_url = "https://repository.example/authoritative.pdf" if preferred else None
    authoritative = _make_minimal_pdf(tmp_path / "reference.pdf", "Authoritative version", "Ada Lovelace").read_bytes()
    resolved = ResolvedInput(
        input_raw=url, input_kind="pdf_url", canonical_key="sha256:download",
        original_url=url, pdf_url=preferred_url or url, origin_pdf_path=staged,
    )
    resolve = AsyncMock()
    monkeypatch.setattr("backend.sources.resolve_input", resolve)
    db = SimpleNamespace(
        find_existing_paper=AsyncMock(return_value=None),
        create_paper=AsyncMock(return_value=SimpleNamespace(id="pap_download")),
        update_paper=AsyncMock(),
    )
    screen = AsyncMock(return_value=True)
    fetch = AsyncMock(return_value=SimpleNamespace(status_code=200, content=authoritative))
    monkeypatch.setattr("backend.sources.fetcher.rate_limited_safe_fetch", fetch)
    queued = {}

    async def enqueue(paper_id: str, *, job_type: str, stage_label: str, payload: dict) -> SimpleNamespace:
        assert paper_id == "pap_download" and job_type == "ingest_and_translate"
        assert stage_label
        saved = tmp_path / "papers" / paper_id / "origin.pdf"
        assert saved.read_bytes() == pdf_bytes
        assert not staged.exists()
        db.update_paper.assert_awaited_once_with(
            paper_id, origin_pdf_path=str(saved), available_modes=["pdf_origin"],
        )
        restored = _decode_resolved(payload["resolved"])
        assert restored is not None and restored.origin_pdf_path == saved
        assert restored.preferred_pdf_url == preferred_url
        queued["resolved"] = restored
        assert payload["screened_pdf_path"] == str(saved)
        return SimpleNamespace(id="job_download")

    item = await _ingest_single_input(
        db=db, scheduler=SimpleNamespace(enqueue_job=enqueue, screen_pdf_import=screen), data_dir=tmp_path,
        raw_input=url, pre_resolved=resolved,
    )
    screen.assert_awaited_once_with(resolved, staged)
    assert item.job_id == "job_download" and not staged.exists()
    assert resolved.origin_pdf_path == staged
    resolve.assert_not_awaited()
    fetch.assert_not_awaited()

    # Stage 1 uses the enqueued record to replace the local PDF after ingest returns.
    acquired = await acquire_paper_sources(item.paper_id, queued["resolved"], data_dir=tmp_path)
    assert acquired.origin_pdf_path == str(queued["resolved"].origin_pdf_path)
    assert Path(acquired.origin_pdf_path).read_bytes() == (authoritative if preferred else pdf_bytes)
    if preferred:
        fetch.assert_awaited_once()
        assert fetch.await_args.args == (preferred_url,)
    else:
        fetch.assert_not_awaited()


@pytest.mark.parametrize(
    "raw_input",
    [
        "https://arxiv.org/abs/2612.35428v1",
        "https://arxiv.org/pdf/2612.35428v2.pdf",
        "https://arxiv.org/html/2612.35428v1",
        "2612.35428v2",
        "arXiv:2612.35428v1",
    ],
)
async def test_arxiv_version_stripping_and_latest_resolution(
    raw_input: str, tmp_path: Path
) -> None:
    atom_xml = _make_arxiv_atom_xml(
        "2612.35428v3",
        "Scaling Test-Time Compute with Speculative Decoding",
        ["Alice Smith", "Bob Jones"],
    )
    with respx.mock(assert_all_called=False) as router:
        router.get(url__regex=r"https?://export\.arxiv\.org/api/query.*").mock(
            return_value=httpx.Response(
                200,
                text=atom_xml,
                headers={"Content-Type": "application/atom+xml"},
            )
        )
        resolved: ResolvedInput = await resolve_input(raw_input, data_dir=tmp_path)

    assert resolved.canonical_key == "arxiv:2612.35428"
    assert resolved.arxiv_id == "2612.35428"
    assert resolved.arxiv_version == "v3"
    assert resolved.title_hint and "Speculative Decoding" in resolved.title_hint


# ---------------------------------------------------------------------------
# 2. ar5iv -> /abs/ Fake-200 Rejection & Official HTML Asset Solidification
# ---------------------------------------------------------------------------


async def test_ar5iv_redirect_to_abs_fake_200_rejected(tmp_path: Path) -> None:
    pdf_bytes = _make_minimal_pdf(
        tmp_path / "stub.pdf",
        "Fallback PDF Paper",
        "Jane Doe",
    ).read_bytes()
    abs_html = """<!doctype html>
<html><head><title>[2501.12345] Fallback PDF Paper</title></head>
<body><div id="abs"><h1>Fallback PDF Paper</h1><blockquote>Abstract only</blockquote></div></body>
</html>"""

    resolved = ResolvedInput(
        input_raw="https://arxiv.org/abs/2501.12345",
        input_kind="arxiv_url",
        canonical_key="arxiv:2501.12345",
        arxiv_id="2501.12345",
        arxiv_version="v2",
        doi=None,
        original_url="https://arxiv.org/abs/2501.12345",
        pdf_url="https://arxiv.org/pdf/2501.12345v2.pdf",
        html_url="https://arxiv.org/html/2501.12345v2",
        origin_pdf_path=None,
        title_hint="Fallback PDF Paper",
        authors_hint=["Jane Doe"],
    )

    with respx.mock(assert_all_called=False) as router:
        router.get(url__regex=r"https://arxiv\.org/html/2501\.12345.*").mock(
            return_value=httpx.Response(404, text="Not Found")
        )
        # ar5iv returns 302 -> /abs/ which returns HTTP 200 without .ltx_document
        router.get(url__regex=r"https://ar5iv\.labs\.arxiv\.org/html/2501\.12345.*").mock(
            return_value=httpx.Response(
                302,
                headers={"Location": "https://arxiv.org/abs/2501.12345"},
            )
        )
        router.get(url__regex=r"https://arxiv\.org/abs/2501\.12345.*").mock(
            return_value=httpx.Response(
                200,
                text=abs_html,
                headers={"Content-Type": "text/html; charset=utf-8"},
            )
        )
        router.get(url__regex=r"https://arxiv\.org/e-print/2501\.12345.*").mock(
            return_value=httpx.Response(404, text="Not Found")
        )
        router.get(url__regex=r"https://arxiv\.org/pdf/2501\.12345.*").mock(
            return_value=httpx.Response(
                200,
                content=pdf_bytes,
                headers={"Content-Type": "application/pdf"},
            )
        )

        acquired: AcquiredPaperSources = await acquire_paper_sources(
            "pap_fake200", resolved, data_dir=tmp_path
        )

    assert acquired.source_kind not in {"arxiv_html", "ar5iv_html"}
    assert acquired.recommended_mode != "html"
    assert acquired.quality_report.decision == "fallback_babeldoc"


async def test_official_html_acquisition_solidifies_assets_and_scopes_css(
    tmp_path: Path,
) -> None:
    sample_html = """<!doctype html>
<html>
<head>
  <link rel="stylesheet" href="assets/paper.css" />
</head>
<body>
<article class="ltx_document">
  <div class="ltx_page_main">
    <h1 class="ltx_title ltx_title_document">Offline Asset Paper</h1>
    <div class="ltx_abstract">
      <p class="ltx_p">We evaluate speculative decoding with <math alttext="k=4"><mrow><mi>k</mi><mo>=</mo><mn>4</mn></mrow></math>.</p>
    </div>
    <section class="ltx_section" id="S1">
      <h2 class="ltx_title ltx_title_section">1 Introduction</h2>
      <div class="ltx_para">
        <p class="ltx_p">As shown in <a href="#S1.F1">Figure 1</a>, throughput improves by 2.4x.</p>
      </div>
      <figure class="ltx_figure" id="S1.F1">
        <img src="figs/arch.png" alt="architecture" />
        <figcaption class="ltx_caption"><p class="ltx_p">Figure 1: System architecture diagram.</p></figcaption>
      </figure>
    </section>
  </div>
</article>
</body>
</html>"""
    raw_css = """
    @import url("https://evil.example/leak.css");
    body { position: fixed; color: #111; }
    .ltx_p { line-height: 1.6; }
    """
    tiny_png = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc```\x00\x00\x00\x04\x00\x01"
        b"\xf6\x178U\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    tex_gz = gzip.compress(
        b"\\documentclass{article}\n"
        b"\\newcommand{\\SpecDec}{\\text{SpecDec}}\n"
        b"\\begin{document}\n\\section{Introduction}\nHello \\texttt{PagedAttention}.\n\\end{document}\n"
    )

    resolved = ResolvedInput(
        input_raw="https://arxiv.org/abs/2502.55555",
        input_kind="arxiv_url",
        canonical_key="arxiv:2502.55555",
        arxiv_id="2502.55555",
        arxiv_version="v1",
        doi=None,
        original_url="https://arxiv.org/abs/2502.55555",
        pdf_url="https://arxiv.org/pdf/2502.55555v1.pdf",
        html_url="https://arxiv.org/html/2502.55555v1",
        origin_pdf_path=None,
        title_hint="Offline Asset Paper",
        authors_hint=["Alice Smith"],
    )

    with respx.mock(assert_all_called=False) as router:
        router.get(url__regex=r"https://arxiv\.org/html/2502\.55555.*").mock(
            return_value=httpx.Response(
                200,
                text=sample_html,
                headers={"Content-Type": "text/html; charset=utf-8"},
            )
        )
        router.get(url__regex=r"https://arxiv\.org/html/.*paper\.css").mock(
            return_value=httpx.Response(
                200, text=raw_css, headers={"Content-Type": "text/css"}
            )
        )
        router.get(url__regex=r"https://arxiv\.org/html/.*arch\.png").mock(
            return_value=httpx.Response(
                200, content=tiny_png, headers={"Content-Type": "image/png"}
            )
        )
        router.get(url__regex=r"https://arxiv\.org/e-print/2502\.55555.*").mock(
            return_value=httpx.Response(
                200, content=tex_gz, headers={"Content-Type": "application/gzip"}
            )
        )

        acquired = await acquire_paper_sources("pap_assets1", resolved, data_dir=tmp_path)

    assert acquired.source_kind == "arxiv_html"
    assert acquired.recommended_mode == "html"
    assert acquired.quality_report.passed is True
    assert acquired.tex_context is not None
    assert "\\SpecDec" in acquired.tex_context.macros or "SpecDec" in str(acquired.tex_context.macros)

    assets_dir = get_paper_assets_dir("pap_assets1", data_dir=tmp_path)
    saved_images = [p for p in assets_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".png"]
    assert saved_images, "Expected offline image to be saved inside paper assets directory"

    all_en_html = "\n".join(b.en_html for b in acquired.blocks)
    assert "/api/papers/pap_assets1/assets/" in all_en_html
    assert "https://arxiv.org/html/" not in all_en_html

    assert acquired.scoped_css_path is not None
    css_text = Path(acquired.scoped_css_path).read_text(encoding="utf-8")
    assert ".paper-canvas" in css_text
    assert "@import" not in css_text
    assert "position: fixed" not in css_text


async def test_official_html_acquisition_eagerly_fetches_origin_pdf_and_aligns_visuals(
    tmp_path: Path,
) -> None:
    """When origin.pdf is reachable alongside valid HTML, acquire_paper_sources fetches it eagerly and crops visuals."""
    pdf_path = tmp_path / "stub_visual.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.draw_rect(pymupdf.Rect(110, 90, 490, 210), color=(0.1, 0.3, 0.8), fill=(0.9, 0.95, 1.0), width=1.5)
    page.insert_text((180, 155), "Eager PDF Figure Diagram", fontsize=12)
    page.insert_textbox(
        pymupdf.Rect(108, 224, 504, 250),
        "Figure 1: System architecture diagram from authoritative PDF.",
        fontsize=9,
    )
    doc.save(pdf_path)
    doc.close()
    pdf_bytes = pdf_path.read_bytes()

    sample_html = """<!doctype html>
<html><body>
<article class="ltx_document"><div class="ltx_page_main">
  <h1 class="ltx_title ltx_title_document">Eager Visual Alignment Paper</h1>
  <section class="ltx_section" id="S1">
    <h2 class="ltx_title ltx_title_section">1 Introduction</h2>
    <p class="ltx_p">See <a href="#S1.F1">Figure 1</a> for the authoritative diagram.</p>
    <p class="ltx_p">Additional body text ensures document structure passes quality gates cleanly.</p>
    <figure class="ltx_figure" id="S1.F1">
      <svg width="200" height="80"><rect width="200" height="80" /></svg>
      <figcaption class="ltx_caption"><p class="ltx_p">Figure 1: System architecture diagram from authoritative PDF.</p></figcaption>
    </figure>
  </section>
</div></article>
</body></html>"""

    resolved = ResolvedInput(
        input_raw="https://arxiv.org/abs/2502.77777",
        input_kind="arxiv_url",
        canonical_key="arxiv:2502.77777",
        arxiv_id="2502.77777",
        arxiv_version="v1",
        doi=None,
        original_url="https://arxiv.org/abs/2502.77777",
        pdf_url="https://arxiv.org/pdf/2502.77777v1.pdf",
        html_url="https://arxiv.org/html/2502.77777v1",
        origin_pdf_path=None,
        title_hint="Eager Visual Alignment Paper",
        authors_hint=["Alice Smith"],
    )

    with respx.mock(assert_all_called=False) as router:
        router.get(url__regex=r"https://arxiv\.org/html/2502\.77777.*").mock(
            return_value=httpx.Response(
                200, text=sample_html, headers={"Content-Type": "text/html; charset=utf-8"}
            )
        )
        router.get(url__regex=r"https://arxiv\.org/e-print/2502\.77777.*").mock(
            return_value=httpx.Response(404, text="Not Found")
        )
        router.get(url__regex=r"https://arxiv\.org/pdf/2502\.77777.*").mock(
            return_value=httpx.Response(
                200, content=pdf_bytes, headers={"Content-Type": "application/pdf"}
            )
        )

        acquired = await acquire_paper_sources("pap_eager_vis", resolved, data_dir=tmp_path)

    assert acquired.recommended_mode == "html"
    assert acquired.origin_pdf_path is not None and Path(acquired.origin_pdf_path).is_file()
    assert "pdf_origin" in acquired.available_modes

    fig_blocks = [b for b in acquired.blocks if b.dom_attrs.get("id") == "S1.F1"]
    assert len(fig_blocks) == 1
    assert fig_blocks[0].dom_attrs.get("visual_source") == "pdf_crop"
    assert fig_blocks[0].dom_attrs.get("visual_label") == "Figure 1"
    assert "pf-pdf-crop-img" in fig_blocks[0].en_html


@pytest.mark.parametrize(("html_available", "arxiv_pdf_available"), [(True, True), (False, True), (True, False)])
async def test_openreview_pdf_checks_tex_revision_after_downloading_origin(
    tmp_path: Path, html_available: bool, arxiv_pdf_available: bool,
) -> None:
    version = "2502.77777v2"
    openreview_url = "https://openreview.net/pdf?id=Example"
    pdf_url = f"https://arxiv.org/pdf/{version}.pdf"
    html_url = f"https://arxiv.org/html/{version}"
    caption = "Throughput increases as more workers participate in the experiment."
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.draw_rect(pymupdf.Rect(110, 90, 490, 210), fill=(0.9, 0.95, 1.0))
        page.insert_text((108, 245), f"Figure 1: {caption}", fontsize=9)
        pdf_bytes = doc.tobytes()
    image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 320, 120), False)
    image.clear_with(64)
    tex_bytes = _make_tar_gz(tmp_path / "fixture.tar.gz", {
        "main.tex": (
            rf"\documentclass{{article}}\begin{{document}}\begin{{figure}}"
            rf"\includegraphics{{plot.png}}\caption{{{caption}}}\end{{figure}}\end{{document}}"
        ).encode(),
        "plot.png": image.tobytes(),
    }).read_bytes()
    html = f"""
    <article class="ltx_document"><div class="ltx_page_main">
      <h1 class="ltx_title ltx_title_document">Comparing Distributed Workloads</h1>
      <section class="ltx_section"><h2 class="ltx_title ltx_title_section">Introduction</h2>
        <p>We evaluate the throughput of independent workers over a range of workload sizes.</p>
        <p>The following figure shows the change in throughput as more workers join.</p>
        <figure class="ltx_figure"><svg width="200" height="80"><rect width="200" height="80"/></svg>
          <figcaption class="ltx_caption">Figure 1: {caption}</figcaption>
        </figure>
      </section>
    </div></article>
    """

    def respond(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == html_url and html_available:
            return httpx.Response(200, text=html)
        if url == f"https://arxiv.org/e-print/{version}":
            return httpx.Response(200, content=tex_bytes)
        if (url == pdf_url and arxiv_pdf_available) or url == openreview_url:
            return httpx.Response(200, content=pdf_bytes, headers={"Content-Type": "application/pdf"})
        return httpx.Response(404)

    resolved = ResolvedInput(
        input_raw=openreview_url, input_kind="pdf_url", canonical_key="arxiv:2502.77777",
        arxiv_id="2502.77777", arxiv_version="v2", original_url=openreview_url, pdf_url=pdf_url, html_url=html_url,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        acquired = await acquire_paper_sources("pap_openreview", resolved, data_dir=tmp_path, client=client)

    assert acquired.origin_pdf_path and Path(acquired.origin_pdf_path).read_bytes() == pdf_bytes
    assert acquired.recommended_mode == ("html" if html_available else "pdf_babeldoc")
    assert any(i.code == TEX_PDF_SAME_VERSION for i in acquired.quality_report.issues) is arxiv_pdf_available
    if html_available:
        figure, = [block for block in acquired.blocks if block.dom_tag == "figure"]
        assert figure.dom_attrs["visual_source"] == ("tex_asset" if arxiv_pdf_available else "pdf_crop")


@pytest.mark.parametrize("css_url", [
    "https://arxiv.org/static/v1/paper.css",
    "https://ar5iv.labs.arxiv.org/assets/v1/paper.css",
])
async def test_static_css_cache_is_shared_only_without_fetch_overrides(tmp_path: Path, css_url: str) -> None:
    url = "https://publisher.example/article"
    html = f"""<html><head><link rel="stylesheet" href="{css_url}"></head><body>
    <article><h1>Measured performance</h1><h2>Introduction</h2>
    <p>We present measurements across a wide range of configurations and datasets.</p>
    <p>Each experiment records an independent set of representative observations.</p>
    </article></body></html>"""
    resolved = ResolvedInput(input_raw=url, input_kind="html_url", canonical_key="url:css", html_url=url)
    with respx.mock as router:
        router.get(url).respond(text=html)
        css = router.get(css_url).respond(text=".measure { color: green; }")
        for paper_id in ("pap_first", "pap_second"):
            acquired = await acquire_paper_sources(paper_id, resolved, data_dir=tmp_path)
            assert acquired.scoped_css_path
            assert ".paper-canvas .measure" in Path(acquired.scoped_css_path).read_text()
        assert css.call_count == 1

    def respond(request: httpx.Request) -> httpx.Response:
        if str(request.url) == css_url:
            return httpx.Response(200, text=".measure { color: blue; }")
        assert str(request.url) == url
        return httpx.Response(200, text=html)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        acquired = await acquire_paper_sources("pap_mock", resolved, data_dir=tmp_path, client=client)
        assert not client.is_closed
    assert acquired.scoped_css_path
    assert "blue" in Path(acquired.scoped_css_path).read_text()
    cache_file, = (tmp_path / "cache" / "css").glob("*.css")
    assert "green" in cache_file.read_text()


# ---------------------------------------------------------------------------
# 3. Non-arXiv High-Confidence Match vs Mismatch Rejection
# ---------------------------------------------------------------------------


async def test_non_arxiv_pdf_high_confidence_match_vs_mismatch_rejection(
    tmp_path: Path,
) -> None:
    pdf_path = _make_minimal_pdf(
        tmp_path / "uploaded.pdf",
        "Speculative Attention for Long Context Agents",
        "Alice Smith, Bob Jones",
        "Abstract: We propose Speculative Attention for multi-agent trajectories.",
    )

    matching_xml = _make_arxiv_atom_xml(
        "2505.99999v2",
        "Speculative Attention for Long Context Agents",
        ["Alice Smith", "Bob Jones"],
    )
    mismatch_xml = _make_arxiv_atom_xml(
        "2505.11111v1",
        "Quantum Topology in Non-Abelian Lattice Gauge Theories",
        ["Charlie Brown", "Diana Prince"],
    )

    # Preserve the upload as the fallback for a versioned arXiv match.
    with respx.mock(assert_all_called=False) as router:
        router.get(url__regex=r"https?://export\.arxiv\.org/api/query.*").mock(
            return_value=httpx.Response(
                200,
                text=matching_xml,
                headers={"Content-Type": "application/atom+xml"},
            )
        )
        matched = await resolve_input(
            str(pdf_path), upload_pdf_path=pdf_path, data_dir=tmp_path
        )

    assert matched.arxiv_id == "2505.99999"
    assert matched.canonical_key == "arxiv:2505.99999"
    assert matched.pdf_url == "https://arxiv.org/pdf/2505.99999v2.pdf"
    assert matched.html_url == "https://arxiv.org/html/2505.99999v2"
    assert matched.origin_pdf_path is not None
    assert Path(matched.origin_pdf_path).exists()

    # Case B: Unrelated result -> MUST reject match and fall back to sha256 canonical key
    with respx.mock(assert_all_called=False) as router:
        router.get(url__regex=r"https?://export\.arxiv\.org/api/query.*").mock(
            return_value=httpx.Response(
                200,
                text=mismatch_xml,
                headers={"Content-Type": "application/atom+xml"},
            )
        )
        unmatched = await resolve_input(
            str(pdf_path), upload_pdf_path=pdf_path, data_dir=tmp_path
        )

    assert unmatched.arxiv_id is None
    assert unmatched.canonical_key.startswith("sha256:")
    assert unmatched.origin_pdf_path is not None
    assert Path(unmatched.origin_pdf_path).exists()


@pytest.mark.parametrize("metadata_author", ["", "Unrelated Analyst"])
async def test_pdf_chart_labels_do_not_prevent_arxiv_matching(tmp_path: Path, metadata_author: str) -> None:
    title = "Adaptive Memory Scheduling for Distributed Sparse Models"
    path = tmp_path / "bilingual.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 70), title, fontsize=16)
        page.insert_text((72, 102), "ExampleLab1", fontsize=11)
        page.insert_text((72, 116), "HBM Cap., GB200 Peers, M4 (Ours", fontsize=8)
        page.insert_text((72, 133), "Figure 1: Scaling benchmarks", fontsize=10)
        page.insert_text((72, 145), "Proprietary Peers, FP Peak, Open-Weight Peers", fontsize=10)
        pdf.set_metadata({"author": metadata_author})
        pdf.save(path)

    metadata = extract_pdf_metadata(path)
    assert metadata["title"] == title
    assert metadata["byline_authors"] == ["ExampleLab"]
    assert metadata["authors"] == [metadata_author or "ExampleLab"]
    atom = _make_arxiv_atom_xml("2507.12345v2", title, ["ExampleLab", "Alice Smith"])
    with respx.mock as router:
        router.get(url__regex=r"https://export\.arxiv\.org/api/query\?.*").respond(text=atom)
        result = await resolve_input(path.name, upload_pdf_path=path)
    assert result.canonical_key == "arxiv:2507.12345"
    assert result.authors_hint == ["ExampleLab", "Alice Smith"]


@pytest.mark.parametrize("author", ["Alice Smith", ""])
async def test_upload_short_title_requires_author_overlap(tmp_path: Path, author: str) -> None:
    path = _make_minimal_pdf(tmp_path / "paper.pdf", "Graph Search", author)
    atom = _make_arxiv_atom_xml("2507.12345v2", "Graph Search", ["Bob Jones"])

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.host == "export.arxiv.org":
            return httpx.Response(200, text=atom)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await resolve_input(path.name, upload_pdf_path=path, client=client)
    assert result.canonical_key.startswith("sha256:") and result.pdf_url is None


@pytest.mark.parametrize(("title", "pdf_authors", "byline", "abstract_matches"), [
    ("Graph Search", ["PDF Translator"], ["Bob Jones"], False),
    ("Sparse Memory Allocation Protocols", ["PDF Translator"], [], True),
    ("Graph Search", [], [], True),
])
def test_short_pdf_title_can_match_with_byline_or_abstract(
    title: str, pdf_authors: list[str], byline: list[str], abstract_matches: bool,
) -> None:
    abstract = (
        "We evaluate a search algorithm on a collection of public benchmarks and show that it reduces "
        "memory use across several graph families while preserving accuracy on each dataset."
    )
    pdf_metadata = {"byline_authors": byline, "abstract": abstract if abstract_matches else ""}
    assert is_high_confidence_paper_match(
        title, pdf_authors, title, ["Bob Jones"], pdf_metadata=pdf_metadata, cand_abstract=abstract,
    )


@pytest.mark.parametrize("network_pdf", ["online", "online-direct-url", "404", "timeout", "invalid", "ssrf", "unmatched"])
async def test_upload_acquisition_uses_online_pdf_or_preserves_local_fallback(
    tmp_path: Path, network_pdf: str,
) -> None:
    title = "Adaptive Memory Scheduling for Distributed Sparse Models"
    upload = _make_minimal_pdf(tmp_path / "upload.pdf", title, "Ada Lovelace", "Bilingual upload.")
    if network_pdf == "404":
        with pymupdf.open(upload) as pdf:
            for _ in range(3):
                page = pdf.new_page()
                assert page.insert_textbox(
                    pymupdf.Rect(65, 70, 550, 740),
                    " ".join(["This paragraph appears twice in the bilingual copy."] * 50),
                    fontsize=9,
                ) >= 0
            pdf.saveIncr()
    online = _make_minimal_pdf(tmp_path / "online.pdf", title, "Ada Lovelace", "English original.").read_bytes()
    direct_url = "https://reports.example/bilingual.pdf"
    uploaded_bytes = upload.read_bytes()
    should_replace = network_pdf.startswith("online")
    version = "2507.12345v2"
    html_url, pdf_url = f"https://arxiv.org/html/{version}", f"https://arxiv.org/pdf/{version}.pdf"
    atom = _make_arxiv_atom_xml(version, title, ["Ada Lovelace"])
    html = f"""
    <article class="ltx_document"><div class="ltx_page_main">
      <h1 class="ltx_title ltx_title_document">{title}</h1>
      <section class="ltx_section"><h2 class="ltx_title ltx_title_section">Introduction</h2>
        <p>The proposed scheduler balances memory reuse across several accelerator configurations.</p>
        <p>We measure results over independent workloads and report accuracy and throughput.</p>
      </section>
    </div></article>
    """
    requests: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        requests.append(url)
        if url == direct_url:
            return httpx.Response(200, content=uploaded_bytes, headers={"Content-Type": "application/pdf"})
        if request.url.host == "export.arxiv.org" and network_pdf != "unmatched":
            return httpx.Response(200, text=atom)
        if url == html_url:
            return httpx.Response(200, text=html)
        if url == pdf_url:
            if network_pdf == "timeout":
                raise httpx.ReadTimeout("timed out", request=request)
            if network_pdf == "ssrf":
                return httpx.Response(302, headers={"Location": "https://127.0.0.1/internal.pdf"})
            if network_pdf == "invalid":
                return httpx.Response(200, content=b"%PDF-1.7\ntruncated")
            if should_replace:
                return httpx.Response(200, content=online)
        assert request.url.host != "127.0.0.1"
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        if network_pdf == "online-direct-url":
            resolved = await resolve_input(direct_url, data_dir=tmp_path, client=client)
            assert resolved.original_url == direct_url and resolved.input_kind == "pdf_url"
            assert resolved.origin_pdf_path and resolved.origin_pdf_path.read_bytes() == uploaded_bytes
        else:
            resolved = await resolve_input(upload.name, upload_pdf_path=upload, client=client)
        origin = tmp_path / "papers" / "pap_upload" / "origin.pdf"
        origin.parent.mkdir(parents=True)
        origin.write_bytes(uploaded_bytes)
        resolved.origin_pdf_path = origin
        acquired = await acquire_paper_sources("pap_upload", resolved, data_dir=tmp_path, client=client)
        assert acquired.origin_pdf_path == str(origin)
        assert origin.read_bytes() == (online if should_replace else uploaded_bytes)
        assert upload.read_bytes() == uploaded_bytes
        if should_replace:
            assert await ensure_origin_pdf("pap_upload", resolved, data_dir=tmp_path, client=client) == origin
    if network_pdf == "unmatched":
        assert resolved.pdf_url is None and acquired.source_kind == "local_pdf"
        assert acquired.recommended_mode == "pdf_babeldoc" and pdf_url not in requests
    else:
        assert resolved.pdf_url == pdf_url and resolved.html_url == html_url
        assert acquired.source_kind == "arxiv_html" and acquired.recommended_mode == "html"
        assert requests.count(pdf_url) == 1


@pytest.mark.parametrize("same_work", [True, False])
async def test_upload_open_access_pdf_requires_same_work(tmp_path: Path, same_work: bool) -> None:
    title = "Adaptive Memory Scheduling for Distributed Sparse Models"
    upload = _make_minimal_pdf(tmp_path / "upload.pdf", title, "Ada Lovelace")
    pdf_url = "https://publisher.example/paper.pdf"

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.semanticscholar.org":
            return httpx.Response(200, json={"data": [{
                "title": title, "authors": [{"name": "Ada Lovelace" if same_work else "Bob Jones"}],
                "openAccessPdf": {"url": pdf_url},
            }]})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await resolve_input(upload.name, upload_pdf_path=upload, client=client)
    assert result.arxiv_id is None and result.origin_pdf_path == upload
    assert result.pdf_url == (pdf_url if same_work else None)


# ---------------------------------------------------------------------------
# 4. .tex Archive Zip-Slip Guard, \input Cycle Protection & Macro/Term Extraction
# ---------------------------------------------------------------------------


def test_tex_archive_zip_slip_rejected(tmp_path: Path) -> None:
    escape_marker = tmp_path / "zip_slip_pwned.txt"
    malicious_archive = _make_tar_gz(
        tmp_path / "malicious.tar.gz",
        {
            "../../zip_slip_pwned.txt": b"ESCAPED!",
            "main.tex": b"\\documentclass{article}\\begin{document}Hi\\end{document}",
        },
    )

    with pytest.raises(ValueError):
        extract_tex_context(malicious_archive)
    assert not escape_marker.exists(), "Zip-Slip archive member escaped extraction directory!"

    abs_archive = _make_tar_gz(
        tmp_path / "abs_path.tar.gz",
        {
            "/tmp/evil_abs.txt": b"ESCAPED!",
            "main.tex": b"\\documentclass{article}\\begin{document}Hi\\end{document}",
        },
    )
    with pytest.raises(ValueError):
        extract_tex_context(abs_archive)


def test_tex_cycle_protection_and_macro_term_extraction(
    tmp_path: Path,
) -> None:
    main_tex = (
        b"\\documentclass{article}\n"
        b"\\title{Cyclic Macro Paper}\n"
        b"\\newcommand{\\myModel}{\\text{SpecAttn}}\n"
        b"\\DeclareMathOperator{\\softmax}{softmax}\n"
        b"\\begin{document}\n"
        b"\\begin{abstract}We evaluate \\texttt{FlashAttention} and \\textsc{KVCache}.\\end{abstract}\n"
        b"% \\input{commented_ghost}\n"
        b"\\input{sec1}\n"
        b"\\end{document}\n"
    )
    sec1_tex = (
        b"\\section{Method}\n"
        b"Our method uses \\myModel{} with \\texttt{PagedAttention} and GRPO.\n"
        b"\\begin{tikzpicture}\\draw (0,0) -- (10,10) node {TIKZ_NOISE_TOKEN};\\end{tikzpicture}\n"
        b"\\begin{tabular}{ccc} 1.0 & 2.0 & 3.0 \\\\ 4.0 & 5.0 & 6.0 \\end{tabular}\n"
        b"\\input{sec2}\n"
    )
    sec2_tex = (
        b"\\section{Experiments}\n"
        b"Evaluated on 10,000 trajectories.\n"
        b"\\input{sec1}\n"  # Intentional cycle back to sec1!
    )

    archive_path = _make_tar_gz(
        tmp_path / "source.tar.gz",
        {
            "main.tex": main_tex,
            "sec1.tex": sec1_tex,
            "sec2.tex": sec2_tex,
            "commented_ghost.tex": b"SHOULD_NEVER_BE_INCLUDED",
        },
    )

    ctx: TexContext = extract_tex_context(archive_path)

    assert "SHOULD_NEVER_BE_INCLUDED" not in ctx.full_text
    assert "TIKZ_NOISE_TOKEN" not in ctx.prescan_excerpt
    assert len(ctx.prescan_excerpt) <= PRESCAN_MAX_CHARS
    assert any("myModel" in k for k in ctx.macros)
    assert any("softmax" in k for k in ctx.macros)
    terms_joined = " ".join(ctx.term_candidates)
    assert "FlashAttention" in terms_joined or "PagedAttention" in terms_joined
    assert any("Method" in s for s in ctx.section_titles)
    assert any("Experiments" in s for s in ctx.section_titles)


def test_tex_prescan_excerpt_caps_very_long_single_gzip_tex(tmp_path: Path) -> None:
    huge_sections = "\n".join(
        f"\\section{{Section {i}}}\n" + ("Long technical prose about KV Cache routing. " * 700)
        for i in range(1, 20)
    )
    raw_tex = (
        "\\documentclass{article}\n"
        "\\title{Very Long 100-Page Paper}\n"
        "\\begin{document}\n"
        "\\begin{abstract}Compact abstract summary.\\end{abstract}\n"
        + huge_sections
        + "\n\\end{document}\n"
    ).encode("utf-8")
    assert len(raw_tex) > PRESCAN_MAX_CHARS * 2

    gz_path = tmp_path / "huge.tex.gz"
    gz_path.write_bytes(gzip.compress(raw_tex))

    ctx = extract_tex_context(gz_path)
    assert len(ctx.prescan_excerpt) <= PRESCAN_MAX_CHARS
    assert len(ctx.prescan_excerpt) > 500
    assert len(ctx.section_titles) >= 10


# ---------------------------------------------------------------------------
# 5. LaTeXML DOM Extraction & Quality Gate
# ---------------------------------------------------------------------------


def test_latexml_preamble_is_not_emitted_before_nested_document_title() -> None:
    html = r"""
    <article class="ltx_document">
      Stray preamble text
      <span class="ltx_ERROR ltx_undefined">\reportnumber</span>
      <p class="ltx_p" id="p1.2">001</p>
      <div class="ltx_para">
        <span class="ltx_ERROR ltx_undefined">\checkdata</span>
        <p class="ltx_p">[Agent-R1]<a href="https://github.com/AgentR1/Agent-R1">https://github.com/AgentR1/Agent-R1</a></p>
      </div>
      <h2>Running title</h2>
      <section>
        <p>Conference banner</p>
        <figure><img src="teaser.png"><figcaption>Conference teaser</figcaption></figure>
        <header><h1 class="ltx_title_document">Document Title</h1></header>
        <div class="ltx_authors">Ada Researcher</div>
        <p>Body paragraph.</p>
      </section>
    </article>
    """
    blocks, toc, report = extract_blocks_and_quality("pap_preamble", html, source_kind="arxiv_html")

    assert [(b.kind, b.en_plain) for b in blocks] == [
        ("title", "Document Title"), ("passthrough", "Ada Researcher"), ("paragraph", "Body paragraph."),
    ]
    assert not toc
    assert report.passed and report.decorative_error_count == 2 and report.figure_count == 0


@pytest.mark.parametrize("label", [" Abstract ", "aBsTrAcT :", "摘要", "摘要："])
def test_abstract_label_paragraph_is_omitted_from_blocks_and_metadata(label: str) -> None:
    html = f"""
    <article class="ltx_document">
      <h1 class="ltx_title_document">Document Title</h1>
      <div class="ltx_abstract" id="abstract1">
        <h6 class="ltx_title_abstract">Abstract</h6>
        <div class="ltx_para"><p class="ltx_p"><span class="ltx_text ltx_font_bold">{label}</span></p></div>
        <p><strong>Abstract</strong> reasoning improves the results.</p>
        <p>We compare the results across three datasets.</p>
      </div>
    </article>
    """
    blocks, toc, report = extract_blocks_and_quality("pap_abs", html, source_kind="arxiv_html")

    assert report.passed
    assert [b.kind for b in blocks] == ["title", "abstract", "abstract"]
    assert [b.en_plain for b in blocks[1:]] == [
        "Abstract reasoning improves the results.", "We compare the results across three datasets.",
    ]
    assert [b.section_id for b in blocks[1:]] == ["abstract1", "abstract1"]
    assert [(t.section_id, t.first_block_id, t.total_count) for t in toc] == [
        ("abstract1", blocks[1].block_id, 2),
    ]
    assert extract_document_metadata(html)["abstract_en"] == (
        "Abstract reasoning improves the results. We compare the results across three datasets."
    )


def test_label_only_abstract_has_no_body_or_toc_entry() -> None:
    html = """
    <article>
      <div class="ltx_abstract"><h6 class="ltx_title_abstract">Abstract</h6><p>Abstract:</p></div>
      <p>First body paragraph of a document without a title.</p>
    </article>
    """
    blocks, toc, _ = extract_blocks_and_quality("pap_abs", html, source_kind="html_direct")
    assert [(b.kind, b.en_plain) for b in blocks] == [
        ("paragraph", "First body paragraph of a document without a title."),
    ]
    assert not toc
    assert extract_document_metadata(html)["abstract_en"] == ""


def test_metadata_strips_only_standalone_abstract_label_lines() -> None:
    html = '<meta name="citation_abstract" content="Abstract:&#10;摘要&#10;Abstract reasoning is useful.">'
    assert extract_document_metadata(html)["abstract_en"] == "Abstract reasoning is useful."


def test_body_discards_bare_markers_but_keeps_meaningful_non_prose() -> None:
    html = """
    <article>
      <h1>Document Title</h1>
      <p id="empty"></p><p id="punctuation">… --</p><p id="digits">(002)</p>
      <p id="math"><math alttext="1+2"><mn>1</mn><mo>+</mo><mn>2</mn></math></p>
      <p id="latex"><span class="pf-math" data-latex="2">2</span></p>
      <p id="code"><code>123</code></p>
      <p id="link"><a href="#main">1</a></p>
      <p id="citation"><cite>[2]</cite></p>
    </article>
    """
    blocks, _, _ = extract_blocks_and_quality("pap_body", html, source_kind="html_direct")
    assert [b.dom_attrs.get("id") for b in blocks] == [None, "math", "latex", "code", "link", "citation"]
    assert all(b.kind == "passthrough" and not b.translatable for b in blocks[1:])


def test_latemxl_dom_extraction_boundaries_footnotes_captions_placeholders_appendix() -> None:
    html_doc = """<!doctype html>
<html><body>
<article class="ltx_document">
  <div class="ltx_page_main">
    <h1 class="ltx_title ltx_title_document">Deep Agentic Routing</h1>
    <div class="ltx_authors">
      <span class="ltx_creator ltx_role_author">Alice Smith, Bob Jones</span>
    </div>
    <div class="ltx_abstract">
      <h6 class="ltx_title ltx_title_abstract">Abstract</h6>
      <p class="ltx_p">We introduce a routing layer achieving 98.7% accuracy.</p>
    </div>

    <section class="ltx_section" id="S1">
      <h2 class="ltx_title ltx_title_section">1 Method</h2>
      <div class="ltx_para">
        <p class="ltx_p">
          The router computes weights<span class="ltx_note"><span class="ltx_note_mark">1</span><span class="ltx_note_content">Weights are normalized across all active experts.</span></span>
          using <math alttext="\\alpha_i = \\text{softmax}(z_i)"><mrow><msub><mi>α</mi><mi>i</mi></msub></mrow></math>,
          following <cite class="ltx_cite"><a href="#bib.bib1">[1]</a></cite>, as illustrated in
          <a href="#S1.F1" class="ltx_ref">Figure 1</a> and implemented via <code>route_tokens()</code>.
        </p>
      </div>

      <table class="ltx_equation ltx_eqn_table" id="S1.E1">
        <tr class="ltx_equation ltx_eqn_row">
          <td class="ltx_eqn_cell">
            <math alttext="L = \\sum_i x_i"><mrow><mi>L</mi><mo>=</mo><msub><mi>x</mi><mi>i</mi></msub></mrow></math>
          </td>
        </tr>
      </table>

      <figure class="ltx_figure" id="S1.F1">
        <img src="/api/papers/pap_dom/assets/fig1.png" alt="Architecture" />
        <figcaption class="ltx_caption">
          <p class="ltx_p">Figure 1: End-to-end architecture of Deep Agentic Routing.</p>
        </figcaption>
      </figure>

      <figure class="ltx_table" id="S1.T1">
        <table class="ltx_tabular">
          <tr><td>Model</td><td>Score</td></tr>
          <tr><td>Baseline</td><td>82.1</td></tr>
          <tr><td>Ours</td><td>98.7</td></tr>
        </table>
        <figcaption class="ltx_caption">
          <p class="ltx_p">Table 1: Accuracy comparison across benchmarks.</p>
        </figcaption>
      </figure>

      <figure class="ltx_float ltx_float_algorithm" id="S1.A1">
        <figcaption class="ltx_caption">Algorithm 1: Token Routing Loop.</figcaption>
        <div class="ltx_listing"><pre>for t in tokens: route(t)</pre></div>
      </figure>
    </section>

    <section class="ltx_bibliography" id="bib">
      <h2 class="ltx_title ltx_title_bibliography">References</h2>
      <ul class="ltx_biblist">
        <li class="ltx_bibitem" id="bib.bib1">Vaswani et al. Attention Is All You Need. 2017.</li>
      </ul>
    </section>

    <section class="ltx_appendix" id="A1">
      <h2 class="ltx_title ltx_title_appendix">Appendix A Convergence Proof</h2>
      <div class="ltx_para">
        <p class="ltx_p">In this appendix we prove convergence under bounded variance.</p>
      </div>
    </section>
  </div>
</article>
</body></html>"""

    blocks, toc, report = extract_blocks_and_quality(
        "pap_dom", html_doc, source_kind="arxiv_html", source_url="https://arxiv.org/html/2501.00001"
    )

    assert report.passed is True
    assert report.decision in {"html_ok", "html_cleaned"}
    assert len(toc) >= 2

    translatable = [b for b in blocks if b.translatable]
    non_translatable = [b for b in blocks if not b.translatable]
    assert non_translatable, "Structural non-translatable blocks (figures/tables/equations) must be kept"

    # 1. Footnote stripped from mid-sentence into its own footnote block
    method_paras = [b for b in translatable if "The router computes weights" in b.en_text]
    assert len(method_paras) == 1
    main_para = method_paras[0]
    assert "Weights are normalized" not in main_para.en_text

    footnotes = [b for b in translatable if b.kind == "footnote"]
    assert any("Weights are normalized" in f.en_text for f in footnotes)

    # 2. Placeholders `<ph id="..."/>` with math alttext & readable summaries
    assert "<ph id=" in main_para.en_text
    assert len(main_para.placeholders) >= 3
    math_phs = [p for p in main_para.placeholders if p.kind == "math"]
    assert math_phs and any(p.latex and "softmax" in p.latex for p in math_phs)
    ref_summaries = " ".join(p.summary for p in main_para.placeholders)
    assert "Figure 1" in ref_summaries or "[1]" in ref_summaries

    # Round-trip placeholder rendering succeeds cleanly
    fake_zh = main_para.en_text.replace("The router computes weights", "路由器计算权重")
    rendered = render_translated_html(fake_zh, main_para.placeholders, strict=True)
    assert "<math" in rendered

    # 3. Non-translatable boundaries: authors, data table cells, algorithm body, bibliography NOT translatable
    all_trans_text = "\n".join(b.en_text for b in translatable)
    assert "Alice Smith, Bob Jones" not in all_trans_text
    assert "for t in tokens: route(t)" not in all_trans_text
    assert "Vaswani et al." not in all_trans_text
    assert not any("Baseline" in b.en_text and "82.1" in b.en_text for b in translatable)

    # 4. Captions translated WITHOUT <figcaption><p> duplication
    fig1_captions = [
        b for b in translatable if "End-to-end architecture of Deep Agentic Routing" in b.en_text
    ]
    assert len(fig1_captions) == 1
    assert fig1_captions[0].kind == "caption"

    tab1_captions = [
        b for b in translatable if "Accuracy comparison across benchmarks" in b.en_text
    ]
    assert len(tab1_captions) == 1
    assert tab1_captions[0].kind == "caption"

    alg1_captions = [b for b in translatable if "Token Routing Loop" in b.en_text]
    assert len(alg1_captions) == 1

    # 5. Appendix AFTER bibliography preserved!
    assert any("prove convergence under bounded variance" in b.en_text for b in translatable)


def test_quality_gate_decorative_warning_vs_severe_equation_error() -> None:
    decorative_html = """<!doctype html>
<html><body><article class="ltx_document"><div class="ltx_page_main">
  <h1 class="ltx_title ltx_title_document">Decorative Warning Paper</h1>
  <section class="ltx_section" id="S1">
    <h2 class="ltx_title ltx_title_section">1 Introduction</h2>
    <p class="ltx_p">We study attention <span class="ltx_ERROR undefined">\\fancyrule</span> scaling with
      <math alttext="O(N)"><mrow><mi>O</mi><mo>(</mo><mi>N</mi><mo>)</mo></mrow></math> complexity.</p>
    <p class="ltx_p">Second <span class="ltx_ERROR ltx_undefined" style="color:red">intact</span> paragraph.</p>
  </section>
</div></article></body></html>"""

    blocks_dec, _, report_dec = extract_blocks_and_quality(
        "pap_dec", decorative_html, source_kind="arxiv_html"
    )
    assert report_dec.passed is True
    assert report_dec.decision in {"html_ok", "html_cleaned"}
    assert report_dec.decorative_error_count == 2
    assert report_dec.formula_error_count == 0
    assert blocks_dec[-2].en_plain.startswith("We study attention scaling with")
    assert r"\fancyrule" not in blocks_dec[-2].en_html
    assert blocks_dec[-1].en_plain == "Second intact paragraph."
    assert "ltx_ERROR" not in blocks_dec[-1].en_html and "color:red" not in blocks_dec[-1].en_html

    severe_eq_html = """<!doctype html>
<html><body><article class="ltx_document"><div class="ltx_page_main">
  <h1 class="ltx_title ltx_title_document">Broken Equation Paper</h1>
  <section class="ltx_section" id="S1">
    <h2 class="ltx_title ltx_title_section">1 Method</h2>
    <p class="ltx_p">The loss is defined below.</p>
    <div class="ltx_equation">
      <span class="ltx_ERROR undefined">\\brokenmathmacro</span>
    </div>
  </section>
</div></article></body></html>"""

    _, _, report_eq = extract_blocks_and_quality(
        "pap_eq_err", severe_eq_html, source_kind="arxiv_html"
    )
    assert report_eq.passed is False
    assert report_eq.decision == "fallback_babeldoc"
    assert report_eq.formula_error_count >= 1

    empty_math_html = """<!doctype html>
<html><body><article class="ltx_document"><div class="ltx_page_main">
  <h1 class="ltx_title ltx_title_document">Empty Math Paper</h1>
  <section class="ltx_section" id="S1">
    <h2 class="ltx_title ltx_title_section">1 Method</h2>
    <p class="ltx_p">Consider <math></math> in the objective.</p>
  </section>
</div></article></body></html>"""

    _, _, report_empty = extract_blocks_and_quality(
        "pap_empty_math", empty_math_html, source_kind="arxiv_html"
    )
    assert report_empty.passed is False
    assert report_empty.decision == "fallback_babeldoc"
    assert report_empty.empty_math_count >= 1


# ---------------------------------------------------------------------------
# 6. Generic Non-LaTeXML HTML Generalization (P0-1 & P1 Fetcher Gate)
# ---------------------------------------------------------------------------


def test_generic_html_direct_container_text_mixed_figcaption_table_caption_and_unicode_prose() -> None:
    """Verify non-LaTeXML HTML preserves direct container text, mixed figcaption, table caption, and Greek/Cyrillic prose."""
    generic_html = """<!doctype html>
<html>
<head><title>Multilingual Semantic Paper</title></head>
<body>
<article>
  <h1>Multilingual Semantic Paper</h1>
  <section id="intro">
    <h2>1 Introduction</h2>
    <div>
      <!-- comment must never become text -->
      Direct lead-in prose inside a div container with <em>emphasis</em>.
      <p>Θεώρημα 1: Η μέθοδος συγκλίνει γρήγορα υπό φραγμένη διακύμανση.</p>
      <p>Мы предлагаем новый алгоритм обучения для длинного контекста.</p>
      <p>𝑥 = 𝑦 + 1</p>
      Trailing container note after paragraphs.
    </div>

    <figure id="fig-arch">
      <img src="/api/papers/pap_gen/assets/arch.png" alt="Pipeline" />
      <figcaption>
        Figure 1: <strong>Pipeline overview</strong>
        <p>Detailed flow across encoder and decoder stages.</p>
        Additional caption suffix outside paragraph.
      </figcaption>
    </figure>

    <table id="tab-bench">
      <caption>Table 1: Benchmark accuracy across multilingual suites.</caption>
      <thead><tr><th>Model</th><th>Score</th></tr></thead>
      <tbody><tr><td>Ours</td><td>94.6</td></tr></tbody>
    </table>
  </section>
</article>
</body>
</html>"""

    blocks, toc, report = extract_blocks_and_quality(
        "pap_gen",
        generic_html,
        source_kind="html_direct",
        source_url="https://example.org/paper.html",
    )

    assert report.passed is True
    assert report.table_count == 1
    assert report.figure_count == 1
    assert any("Introduction" in item.title_en for item in toc)

    translatable = [b for b in blocks if b.translatable]
    trans_texts = [b.en_text for b in translatable]

    # 1. Direct container text before & after <p> preserved in DOM order; comments excluded
    assert any("Direct lead-in prose inside a div container with *emphasis*." in t for t in trans_texts)
    assert any("Trailing container note after paragraphs." in t for t in trans_texts)
    assert not any("comment must never become text" in b.en_text or "comment must never become text" in b.en_plain for b in blocks)

    idx_lead = next(i for i, b in enumerate(blocks) if "Direct lead-in prose" in b.en_text)
    idx_greek = next(i for i, b in enumerate(blocks) if "Θεώρημα 1" in b.en_text)
    idx_cyrillic = next(i for i, b in enumerate(blocks) if "Мы предлагаем новый алгоритм" in b.en_text)
    idx_trail = next(i for i, b in enumerate(blocks) if "Trailing container note" in b.en_text)
    assert idx_lead < idx_greek < idx_cyrillic < idx_trail

    # 2. Greek & Cyrillic paragraphs are translatable; pure math-alphanumeric block stays passthrough
    assert blocks[idx_greek].translatable is True
    assert blocks[idx_cyrillic].translatable is True
    math_only = [b for b in blocks if "𝑥 = 𝑦 + 1" in b.en_plain]
    assert len(math_only) == 1
    assert math_only[0].translatable is False

    # 3. Mixed <figcaption> preserves prefix, <p> body, and trailing note in DOM order
    caption_blocks = [b for b in translatable if b.kind == "caption"]
    cap_texts = [b.en_text for b in caption_blocks]
    idx_c1 = next(i for i, t in enumerate(cap_texts) if "Figure 1: **Pipeline overview**" in t)
    idx_c2 = next(i for i, t in enumerate(cap_texts) if "Detailed flow across encoder" in t)
    idx_c3 = next(i for i, t in enumerate(cap_texts) if "Additional caption suffix" in t)
    assert idx_c1 < idx_c2 < idx_c3

    # 4. Standard <table><caption> extracted as translatable caption AND paired with passthrough table
    assert any("Table 1: Benchmark accuracy across multilingual suites." in t for t in cap_texts)
    table_blocks = [b for b in blocks if not b.translatable and b.dom_tag == "table"]
    assert len(table_blocks) == 1
    assert "Table 1: Benchmark accuracy" in table_blocks[0].dom_attrs.get("caption_text", "")
    assert "<caption>" not in table_blocks[0].en_html.lower()
    # Caption block sits right before the passthrough table block
    tbl_pos = blocks.index(table_blocks[0])
    assert blocks[tbl_pos - 1].kind == "caption"
    assert "Benchmark accuracy" in blocks[tbl_pos - 1].en_text


async def test_fetcher_accepts_semantic_non_latexml_html_and_rejects_stub(tmp_path: Path) -> None:
    """fetcher accepts clean semantic `<article>`/`<section>` HTML without `ltx_*` classes while rejecting stubs."""
    from backend.sources import is_valid_latexml_html

    semantic_html = """<!doctype html>
<html><head><title>Semantic Paper Without LaTeXML</title></head>
<body>
<article>
  <h1>Semantic Paper Without LaTeXML</h1>
  <section id="s1">
    <h2>1 Introduction</h2>
    <p>We study adaptive token routing for long-context scientific reading across diverse HTML publication templates.</p>
    <p>Across twelve benchmarks, our method improves accuracy by 6.4% while keeping latency under twenty milliseconds.</p>
  </section>
</article>
</body></html>"""

    ok, reason = is_valid_latexml_html(
        "https://arxiv.org/html/2506.12345v1", 200, "text/html; charset=utf-8", semantic_html
    )
    assert ok is True, f"Expected semantic non-LaTeXML HTML to pass, got: {reason}"

    stub_html = """<!doctype html>
<html><body><main><p>HTML is not available for this paper yet. Please download the PDF.</p></main></body></html>"""
    ok_stub, _ = is_valid_latexml_html(
        "https://arxiv.org/html/2506.12345v1", 200, "text/html; charset=utf-8", stub_html
    )
    assert ok_stub is False

    resolved = ResolvedInput(
        input_raw="https://arxiv.org/abs/2506.12345",
        input_kind="arxiv_url",
        canonical_key="arxiv:2506.12345",
        arxiv_id="2506.12345",
        arxiv_version="v1",
        doi=None,
        original_url="https://arxiv.org/abs/2506.12345",
        pdf_url="https://arxiv.org/pdf/2506.12345v1.pdf",
        html_url="https://arxiv.org/html/2506.12345v1",
        origin_pdf_path=None,
        title_hint="Semantic Paper Without LaTeXML",
        authors_hint=["Alice Smith"],
    )

    with respx.mock(assert_all_called=False) as router:
        router.get(url__regex=r"https://arxiv\.org/html/2506\.12345.*").mock(
            return_value=httpx.Response(
                200, text=semantic_html, headers={"Content-Type": "text/html; charset=utf-8"}
            )
        )
        router.get(url__regex=r"https://arxiv\.org/e-print/2506\.12345.*").mock(
            return_value=httpx.Response(404, text="Not Found")
        )
        router.get(url__regex=r"https://arxiv\.org/pdf/2506\.12345.*").mock(
            return_value=httpx.Response(404, text="Not Found")
        )
        acquired = await acquire_paper_sources("pap_semantic_html", resolved, data_dir=tmp_path)

    assert acquired.source_kind == "arxiv_html"
    assert acquired.recommended_mode == "html"
    assert acquired.quality_report.passed is True
    assert any("adaptive token routing" in b.en_text for b in acquired.blocks if b.translatable)


async def test_acquire_prefers_resolved_authors_and_recovers_missing_abstract(tmp_path: Path) -> None:
    url = "https://publisher.example/article"
    abstract = "The paper reports an independently replicated improvement on a challenging benchmark. " * 2
    dirty_authors = "Author With Affiliation " * 40
    html = f"""<article class="ltx_document">
      <h1 class="ltx_title_document">A technical report : measurements</h1>
      <div class="ltx_authors"><span class="ltx_personname">{dirty_authors}</span></div>
      <h2>1 Introduction</h2><p>A paragraph distinct from the abstract.</p>
    </article>"""
    resolved = ResolvedInput(
        input_raw=url, input_kind="html_url", canonical_key="url:metadata", html_url=url,
        authors_hint=["Ada Reader", "Ben Researcher"], abstract_hint=abstract,
    )
    with respx.mock as router:
        router.get(url).respond(text=html)
        paper = await acquire_paper_sources("pap_meta", resolved, data_dir=tmp_path)
    assert paper.authors == ["Ada Reader", "Ben Researcher"]
    assert paper.title == "A technical report: measurements"
    synopsis = next(b for b in paper.blocks if b.kind == "abstract")
    section = next(b for b in paper.blocks if b.kind == "heading")
    assert synopsis.en_plain == abstract.strip() and synopsis.order_index == section.order_index - 1
    assert paper.toc[0].first_block_id == synopsis.block_id


def test_metadata_ignores_simulated_superscripts_and_emails() -> None:
    metadata = extract_document_metadata("""
      <h1 class="ltx_title_document">Revisions : a study , with details</h1>
      <div class="ltx_authors">
        <span class="ltx_personname">Ada Example
          <span style="bottom: .65ex; position: relative">7, †</span>
          <a href="mailto:author@example.org">author@example.org</a>
        </span>
        <span class="ltx_personname">Ben Example<sup>3</sup><span class="ltx_email">contact@example.org</span></span>
      </div>
    """)
    assert metadata["title"] == "Revisions: a study, with details"
    assert metadata["authors"] == ["Ada Example", "Ben Example"]


@pytest.mark.parametrize("path", [
    "M 0 0 L 0 100 L 200 100 L 200 0 Z",
    "M 10 10 h 100 L 110 60 h -100 Z",
    "M 10 10 v 50 L 110 60 v -50 Z",
    "M0 0L100 0C100 0 100-5 95-5L0-5Z",
])
def test_dom_unwraps_structured_prompt_without_converting_vector_diagrams(path: str) -> None:
    blocks, _, _ = extract_blocks_and_quality("pap_prompt", f"""
      <h2>Experimental prompts</h2>
      <p class="ltx_p"><span class="ltx_inline-block"><svg class="ltx_picture" id="prompt">
        <path d="{path}"/>
        <foreignObject><span style="width:450px" class="ltx_foreignobject_content">
          <span class="ltx_p">First paragraph of the prompt.</span>
          <p>Second paragraph with <span class="ltx_font_typewriter">result_id</span>
             and ¡—user_text—¿.</p>
          <ul><li>Keep this list item.</li></ul>
          <pre>Line one
Line two</pre>
          <table><tr><td>Field</td><td>Description</td></tr></table>
        </span></foreignObject>
      </svg></span></p>
      <svg class="ltx_picture" id="diagram">
        <line x1="0" y1="0" x2="40" y2="40"/>
        <foreignObject><p>A plotted label</p><p>Another plotted label</p></foreignObject>
      </svg>
    """, source_kind="html_direct")
    first = next(b for b in blocks if "First paragraph" in b.en_plain)
    second = next(b for b in blocks if "Second paragraph" in b.en_plain)
    assert first.translatable and first.dom_attrs["id"] == "prompt" and first.kind == "blockquote"
    assert first.block_id != second.block_id and second.translatable
    assert [(p.kind, p.summary) for p in second.placeholders] == [("code", "result_id"), ("code", "<|user_text|>")]
    assert "<code" in second.en_html and "&lt;|user_text|&gt;" in second.en_html
    assert any(b.kind == "list_item" and b.translatable and "Keep this" in b.en_plain for b in blocks)
    assert any(b.dom_tag == "pre" and "Line one\nLine two" in b.en_html for b in blocks)
    assert any(b.dom_tag == "table" and "<td>Field</td>" in b.en_html for b in blocks)
    vector = next(b for b in blocks if b.dom_attrs.get("id") == "diagram")
    assert not vector.translatable and "<line" in vector.en_html and "<text" in vector.en_html
    assert all("foreignobject" not in b.en_html.lower() for b in blocks)


def test_typewriter_prose_is_translatable_but_short_identifiers_are_code() -> None:
    prompt = "You are a helpful assistant. Please solve this problem and explain each step of your reasoning."
    blocks, _, _ = extract_blocks_and_quality("pap_inline", f"""
      <h2>Prompt</h2>
      <p><span class="ltx_font_typewriter">{prompt}</span></p>
      <p>Start with <span class="ltx_font_typewriter">&lt;|im_start|&gt;</span>
        and call <span class="ltx_font_typewriter">foo_bar</span>.</p>
    """, source_kind="html_direct")
    _, prose, inline = blocks
    assert prose.kind == "paragraph" and prose.translatable and prose.status == "pending"
    assert prose.en_text == prompt and not prose.placeholders
    assert f'<span class="ltx_font_typewriter">{prompt}</span>' in prose.en_html
    assert [(p.kind, p.summary) for p in inline.placeholders] == [("code", "<|im_start|>"), ("code", "foo_bar")]
    assert "<code" in inline.en_html


@pytest.mark.parametrize("label", ["Abstract.", "摘要："])
@pytest.mark.parametrize("between", ["", '<figure><img src="teaser.png"></figure>'])
def test_abstract_dedup_matches_only_contiguous_front_matter_despite_small_rendering_diffs(
    label: str, between: str,
) -> None:
    first = "We analyze a substantially larger cohort and compare the original measurements."
    second = "Across five sites, the pooled estimate of alpha squared agrees with independent replications."
    published = first + " " + second
    blocks, _, _ = extract_blocks_and_quality("pap_abstract", f"""
      <h1>Research findings</h1>
      <p>{label} We analyze a substantially larger cohort and compare the measurements.</p>
      {between}
      <p>Across five sites, the pooled estimate of α² agrees with independent replications.</p>
      <h2>Methods</h2>
      <p>{published}</p>
    """, source_kind="html_direct", abstract_en=published)
    assert sum(block.kind == "abstract" for block in blocks) == int(bool(between))


def test_detached_nonprose_footnotes_survive_and_index_has_no_tex_annotation_duplicates() -> None:
    from backend.sources.integrity import verify_cross_source_integrity

    blocks, _, _ = extract_blocks_and_quality("pap_footnotes", """
      <h2>Introduction</h2>
      <p>Source code<span class="ltx_note" id="url"><sup class="ltx_note_mark">1</sup>
        <span class="ltx_note_content"><a href="https://example.org/code">https://example.org/code</a></span>
      </span> and body prose.</p>
      <p><span class="ltx_note" id="code"><sup class="ltx_note_mark">†</sup>
        <span class="ltx_note_content"><code>f(x)</code></span></span></p>
      <p><a class="pf-footnote-ref" href="#missing"><sup>†</sup></a></p><p>†††</p><p>0</p>
      <pre class="ltx_listing">Code <a class="ltx_listing_data" href="#download">Download</a></pre>
      <div class="ltx_equation"><math display="block"><mi>x</mi>
        <annotation encoding="application/x-tex">raw-duplicate-tex</annotation>
        <annotation-xml><mi>second-duplicate</mi></annotation-xml>
      </math></div>
      <p>Body <a href="#absent">missing destination</a> and <a class="pf-footnote-ref" href="#broken">2</a>.</p>
    """, source_kind="html_direct")
    notes = {b.dom_attrs["id"]: b for b in blocks if b.kind == "footnote"}
    assert set(notes) == {"url", "code"} and all(not n.translatable for n in notes.values())
    assert '<a href="https://example.org/code">' in notes["url"].en_html and "<code>f(x)</code>" in notes["code"].en_html
    assert all("Download" not in b.en_plain and b.en_plain not in {"0", "†", "†††"} for b in blocks)
    equation = next(b for b in blocks if "ltx_equation" in b.dom_attrs.get("class", ""))
    assert equation.en_plain == "x" and "raw-duplicate-tex" in equation.en_html
    dangling = [issue for issue in verify_cross_source_integrity("pap_footnotes", blocks) if issue.code == "dangling_internal_ref"]
    assert len(dangling) == 1 and dangling[0].count == 2 and dangling[0].sample == "#absent"


def test_fallback_h1_never_truncates_preceding_headings_abstract_or_body() -> None:
    """Fallback <h1> selection must not drop earlier headings, abstract, or body when .ltx_title_document is absent."""
    html_after_abstract = """<!doctype html><html><body><article>
      <h2>Real Paper Title</h2>
      <div class="ltx_abstract"><p>This abstract summarizes our core method and findings.</p></div>
      <h1>1. Introduction</h1>
      <p>The introduction expands on the problem formulation in detail.</p>
    </article></body></html>"""
    blocks, _, report = extract_blocks_and_quality("pap_h2_first", html_after_abstract, source_kind="arxiv_html")
    assert report.passed is True
    texts = [b.en_plain for b in blocks if b.translatable]
    assert any("Real Paper Title" in t for t in texts)
    assert any("abstract summarizes" in t for t in texts)
    assert any("1. Introduction" in t for t in texts)

    html_footer_h1 = """<!doctype html><html><body><article>
      <header><h2>Real Paper Title</h2></header>
      <p>First full paragraph explaining the experimental setup across twelve benchmarks.</p>
      <p>Second full paragraph analyzing latency, memory footprint, and accuracy trade-offs.</p>
      <footer><h1>Related Articles</h1></footer>
    </article></body></html>"""
    blocks2, _, report2 = extract_blocks_and_quality("pap_footer_h1", html_footer_h1, source_kind="arxiv_html")
    assert report2.passed is True
    texts2 = [b.en_plain for b in blocks2 if b.translatable]
    assert any("experimental setup" in t for t in texts2)
    assert any("memory footprint" in t for t in texts2)
    assert not any(b.kind == "title" and "Related Articles" in b.en_plain for b in blocks2)


def test_sanitize_svg_bytes_lxml_allowlist_and_xxe_hardening() -> None:
    from backend.sources.fetcher import _sanitize_svg_bytes

    dirty_svg = (
        b'<?xml version="1.0" encoding="UTF-8"?>'
        b'<?xml-stylesheet type="text/xsl" href="https://evil.example/x.xsl"?>'
        b'<!DOCTYPE svg SYSTEM "https://evil.example/svg.dtd">'
        b'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"'
        b' viewBox="0 0 100 100" onload="alert(1)">'
        b'<!-- secret comment -->'
        b'<script>alert("xss")</script>'
        b'<foreignObject><div><img src="https://evil.example/leak.png"/></div></foreignObject>'
        b'<style>@import url(https://evil.example/s.css);</style>'
        b'<a href="javascript:alert(2)"><text>bad</text></a>'
        b'<defs><linearGradient id="g1"><stop offset="0%" stop-color="#000"/></linearGradient>'
        b'<rect id="box" width="10" height="10" fill="url(#g1)"/></defs>'
        b'<use id="local-use" href="#box" onclick="evil()"/>'
        b'<use id="ext-use" href="https://evil.example/sprites.svg#x" xlink:href="javascript:alert(3)"/>'
        b'<image id="ext-img" href="https://evil.example/p.png" xlink:href="data:image/svg+xml;base64,PHN2Zz4="/>'
        b'<path id="safe-path" d="M0 0 L10 10" stroke="url(#g1)" style="fill: url(https://evil.example/t)"/>'
        b'</svg>'
    )
    cleaned = _sanitize_svg_bytes(dirty_svg)
    text = cleaned.decode("utf-8")
    for forbidden in (
        "DOCTYPE",
        "xml-stylesheet",
        "secret comment",
        "<script",
        "foreignObject",
        "<style",
        "onload",
        "onclick",
        "javascript:",
        "data:image",
        "evil.example",
    ):
        assert forbidden.lower() not in text.lower(), f"Forbidden token survived: {forbidden}"

    assert 'href="#box"' in text
    assert 'fill="url(#g1)"' in text
    assert 'stroke="url(#g1)"' in text
    assert 'viewBox="0 0 100 100"' in text

    # Internal DTD entity definitions (XXE / billion laughs) MUST be rejected
    xxe_svg = b'<!DOCTYPE svg [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><svg><text>&xxe;</text></svg>'
    with pytest.raises(ValueError):
        _sanitize_svg_bytes(xxe_svg)

    # Non-SVG root or malformed XML MUST be rejected
    with pytest.raises(ValueError):
        _sanitize_svg_bytes(b"<html><body><svg/></body></html>")
    with pytest.raises(ValueError):
        _sanitize_svg_bytes(b"<svg><unclosed></svg>")


def test_sanitize_svg_bytes_inlines_safe_base_css_vars_before_stripping_style() -> None:
    from backend.sources.fetcher import _sanitize_svg_bytes

    adaptive_svg = b"""<svg xmlns="http://www.w3.org/2000/svg" width="180" height="180" fill="none">
      <style>
        :root { --primary-fill: #fff; --secondary-fill: #000; --bad: url(https://evil.example/x.png); }
        @media (prefers-color-scheme: dark) {
          :root { --primary-fill: #000; --secondary-fill: #fff; }
        }
      </style>
      <rect width="180" height="180" fill="var(--primary-fill)" rx="90"/>
      <path fill="var(--secondary-fill)" d="M0 0h10v10H0z"/>
      <circle cx="5" cy="5" r="2" fill="var(--missing, #123456)"/>
      <circle cx="5" cy="5" r="2" fill="var(--bad)"/>
    </svg>"""
    cleaned = _sanitize_svg_bytes(adaptive_svg).decode("utf-8")
    assert "<style" not in cleaned.lower()
    assert 'fill="#fff"' in cleaned
    assert 'fill="#000"' in cleaned
    assert 'fill="#123456"' in cleaned
    assert "evil.example" not in cleaned
    assert "var(--primary-fill)" not in cleaned
    assert "var(--secondary-fill)" not in cleaned


def test_dom_preserves_emphasis_links_and_media_across_nested_display_math() -> None:
    html = """
    <article><h1><strong>A paper title</strong></h1>
      <div class="ltx_abstract"><p>We use <em>an independent sample</em>.</p></div>
      <h2><span class="ltx_font_bold">Results</span></h2>
      <ul><li>Measure <span class="ltx_font_bold">peak throughput</span>.</li></ul>
      <p>Read <a href="https://paper.example/method"><span class="ltx_font_italic">the setup guide</span></a>
      before running <code><b>run()</b></code>. The result is <b>significant</b> and <i>reproducible</i>.</p>
      <p><span><img src="left.png"/><span><math display="block"><mi>x</mi></math></span><img src="right.png"/></span></p>
      <figure><img src="plot.png"/><figcaption>Plot of <strong>measured latency</strong>.</figcaption></figure>
    </article>
    """
    blocks, _, report = extract_blocks_and_quality("pap_emphasis", html, source_kind="arxiv_html")
    assert report.passed
    assert next(b for b in blocks if b.kind == "title").en_text == "A paper title"
    assert next(b for b in blocks if b.kind == "heading").en_text == "Results"
    assert "*an independent sample*" in next(b.en_text for b in blocks if b.kind == "abstract")
    assert "**peak throughput**" in next(b.en_text for b in blocks if b.kind == "list_item")
    assert "**measured latency**" in next(b.en_text for b in blocks if b.kind == "caption")
    prose = next(b for b in blocks if "setup guide" in b.en_plain)
    assert "*the setup guide*" in prose.en_text and '<a href="https://paper.example/method">' in prose.en_html
    assert "**significant**" in prose.en_text and "*reproducible*" in prose.en_text
    assert "**" not in prose.en_plain and [p.kind for p in prose.placeholders] == ["code"]
    body = [b for b in blocks if any(token in b.en_html for token in ("left.png", "<math", "right.png"))]
    assert len(body) == 3 and all(not b.translatable for b in body)
    assert "left.png" in body[0].en_html and "<math" in body[1].en_html and "right.png" in body[2].en_html


def test_modular_tex_root_and_archive_cache_track_file_revision(tmp_path: Path, monkeypatch) -> None:
    from backend.sources import tex_engine

    archive = tmp_path / "source.tar.gz"
    figure = br"\begin{figure}\includegraphics{plot.pdf}\caption{Results}\end{figure}"
    content = {
        "release/paper-v3.tex": br"\input{header}\input{body}\end{document}",
        "release/header.tex": br"\documentclass{article}\title{Primary Paper}\begin{document}",
        "release/body.tex": br"\section{Methods}\footnote{Source note.}" + figure,
        "release/plot.pdf": b"%PDF-1.7",
        "supplement.tex": (
            br"\documentclass{article}\title{Supplement}\begin{document}\section{Additional details}"
            + b" Extra numerical details." * 600
            + br"\end{document}"
        ),
    }
    _make_tar_gz(archive, content)
    real_gzip = tex_engine.gzip.GzipFile
    reads = 0

    def gzip_open(*args, **kwargs):
        nonlocal reads
        if kwargs.get("mode") == "rb":
            reads += 1
        return real_gzip(*args, **kwargs)

    monkeypatch.setattr(tex_engine.gzip, "GzipFile", gzip_open)
    ctx = extract_tex_context(archive)
    assert "Primary Paper" in ctx.full_text and "Additional details" not in ctx.full_text
    assert tex_engine.extract_tex_structure(archive) == ({"figure": 1, "table": 0}, 1)
    assert tex_engine.extract_tex_footnotes(archive)[0].body == "Source note."
    assert len(tex_engine.extract_standalone_tex_figures(archive)) == 1
    ctx.section_titles.clear()
    assert extract_tex_context(archive).section_titles == ["Methods"]
    assert reads == 1

    _make_tar_gz(archive, {**content, "release/body.tex": br"\section{Updated Results}" + figure})
    assert extract_tex_context(archive).section_titles == ["Updated Results"]
    assert reads == 2


@pytest.mark.parametrize("over_budget", [False, True])
def test_tex_prescan_preserves_tables_until_budget_is_exceeded(tmp_path: Path, over_budget: bool) -> None:
    path = tmp_path / "paper.tex"
    table = "\\begin{tabular}{llll}\n" + ("Ablation & 0.82 & 1.21 & 4.50 \\\\\n" * 90) + "\\end{tabular}"
    gap = "x" * (PRESCAN_MAX_CHARS - 500) if over_budget else "A short description."
    path.write_text(f"\\documentclass{{article}}\\begin{{document}}{gap}\n{table}\\end{{document}}")
    ctx = extract_tex_context(path)
    assert table in ctx.full_text
    assert ("Ablation & 0.82" in ctx.prescan_excerpt) is not over_budget
    assert ("[Tabular data omitted]" in ctx.prescan_excerpt) is over_budget
    assert len(ctx.prescan_excerpt) <= PRESCAN_MAX_CHARS


@pytest.mark.parametrize("metadata", ["LaTeX Template", "Untitled", "release_candidate", "An Unrelated Exported Title"])
def test_pdf_title_prefers_page_layout_over_stale_metadata(tmp_path: Path, metadata: str) -> None:
    path = tmp_path / "release_candidate.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((70, 110), "Reliable Measurements Across Devices", fontsize=22)
        page.insert_text((75, 146), "Ada Researcher, Ben Author", fontsize=11)
        page.insert_text((72, 190), "Abstract", fontsize=14)
        doc.set_metadata({"title": metadata})
        doc.save(path)
    assert extract_pdf_metadata(path)["title"] == "Reliable Measurements Across Devices"


async def test_resolver_overlaps_independent_lookups_and_recovers_after_error(monkeypatch) -> None:
    from backend.sources import resolver

    started = set()
    all_started = asyncio.Event()

    async def response(name: str):
        started.add(name)
        if len(started) == 4:
            all_started.set()
        await all_started.wait()
        if name == "arxiv":
            raise RuntimeError("arXiv title lookup unavailable")
        if name == "s2_title":
            return {"arxiv_id": "2501.00001"}
        return None

    for name, function in (("arxiv", "search_arxiv_by_title"), ("s2_doi", "query_semantic_scholar_by_doi"),
                           ("s2_title", "query_semantic_scholar_by_title"), ("crossref", "query_crossref_doi")):
        monkeypatch.setattr(resolver, function, lambda *args, lookup=name, **kwargs: response(lookup))
    title, authors = "Reliable Measurements Across Devices", ["Ada Researcher"]
    expected = {"title": title, "authors": authors, "arxiv_id": "2501.00001"}
    monkeypatch.setattr(resolver, "query_arxiv_by_id", AsyncMock(return_value=expected))
    found = await asyncio.wait_for(resolver._match_non_arxiv_to_arxiv(
        title=title, authors=authors, doi_hint="10.1234/paper", pdf_metadata={"byline_authors": authors},
    ), 3)
    assert found == expected
