"""Comprehensive tests for storage optimization, crash recovery, WebP visuals, and install scripts."""

from __future__ import annotations

import asyncio
import gzip
import io
import json
import socket
import sqlite3
import subprocess
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.ai_native import AINativeService
from backend.config import get_paper_assets_dir, get_paper_dir
from backend.db import Database, utc_now_iso
from backend.events import EventBus
from backend.main import _FALLBACK_HTML, create_app
from backend.scheduler import JobScheduler
from backend.schemas import (
    PaperBlock,
    PaperOverview,
    PlaceholderItem,
    Settings,
    SettingsUpdate,
    TranslationBrief,
)
from backend.sources import pdf_visuals
from backend.storage_cleanup import (
    cleanup_library_storage,
    cleanup_stale_storage,
    collect_referenced_assets,
    main as cleanup_cli_main,
    prune_unreferenced_paper_assets,
)
from backend.translator.babel_runner import BabelDocRunner
from backend.translator.llm_client import LLMClient, LLMConfigError
from backend.translator.pipeline import TranslationPipeline, _stage_structure_visuals


def _make_pdf_with_redundant_objects(path: Path, *, pages: int = 2) -> Path:
    """Create a valid PDF with repeated embedded images/content so `optimize_pdf` shrinks it."""
    doc = pymupdf.open()
    for i in range(pages):
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 100), f"Synthetic Page {i + 1}: " + ("optimization test " * 40), fontsize=12)
        page.draw_rect(pymupdf.Rect(72, 220, 500, 420), color=(0.1, 0.2, 0.8), fill=(0.9, 0.92, 0.98))
    # Save uncompressed with uncollected garbage so font subsetting + deflate + garbage=4 shrinks it
    doc.save(path, garbage=0, deflate=False)
    doc.close()
    return path


def _make_tex_tar_gz(path: Path, files: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


def _make_sample_webp_bytes(width: int = 120, height: int = 80) -> bytes:
    img = Image.new("RGB", (width, height), (20, 80, 160))
    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=90, method=4)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Optional mono.pdf + dual.pdf optimization + scheduler.stop() grace
# ---------------------------------------------------------------------------


async def test_babel_runner_optional_mono_and_dual_pdf_optimization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    origin_pdf = _make_pdf_with_redundant_objects(tmp_path / "origin.pdf", pages=2)
    origin_bytes_before = origin_pdf.read_bytes()
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    stale_mono = output_dir / "mono.pdf"
    stale_mono.write_bytes(b"stale mono pdf")
    fake_py = tmp_path / ".babeldoc" / "bin" / "python"
    fake_py.parent.mkdir(parents=True)
    fake_py.write_text("", encoding="utf-8")

    unoptimized_dual_size = 0

    class _Stream:
        def __init__(self, lines: list[bytes]) -> None:
            self._lines = list(lines)

        async def readline(self) -> bytes:
            return self._lines.pop(0) if self._lines else b""

    class _Stdin:
        def __init__(self, cb: Any) -> None:
            self._buf = bytearray()
            self._cb = cb

        def write(self, data: bytes) -> None:
            self._buf.extend(data)

        async def drain(self) -> None:
            self._cb(bytes(self._buf))

        def close(self) -> None:
            pass

    class _FakeProc:
        def __init__(self, write_corrupt_dual: bool = False) -> None:
            self.pid = 778899
            self.returncode: int | None = 0
            self.stdout = _Stream([])
            self.stderr = _Stream([])
            self.stdin = _Stdin(self._on_cfg)
            self._corrupt = write_corrupt_dual

        def _on_cfg(self, raw: bytes) -> None:
            nonlocal unoptimized_dual_size
            cfg = json.loads(raw.decode("utf-8"))
            out = Path(cfg["output_dir"])
            out.mkdir(parents=True, exist_ok=True)
            dual_tmp = out / "origin.zh.dual.pdf"
            if self._corrupt:
                dual_tmp.write_bytes(b"%PDF-1.4\n%UNOPTIMIZABLE\n")
            else:
                _make_pdf_with_redundant_objects(dual_tmp, pages=2)
            unoptimized_dual_size = dual_tmp.stat().st_size
            # Notice: mono is None (BabelDOC with no_mono=True)
            self.stdout = _Stream([
                (json.dumps({"type": "finish", "mono": None, "dual": str(dual_tmp)}) + "\n").encode(),
            ])

        async def wait(self) -> int:
            return 0

    corrupt_flag = {"value": False}

    async def fake_exec(*cmd: str, **kwargs: Any) -> _FakeProc:
        return _FakeProc(write_corrupt_dual=corrupt_flag["value"])

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    runner = BabelDocRunner(babeldoc_python=fake_py)
    settings = Settings(base_url="http://127.0.0.1:8000/v1", default_model="gpt-5.2")

    # 1. Valid PDF shrinks via optimize_pdf, mono is None, stale mono removed, origin untouched
    mono_dest, dual_dest = await runner.translate_pdf(
        paper_id="pap_opt",
        input_pdf=origin_pdf,
        output_dir=output_dir,
        settings=settings,
        glossary_terms=[],
    )
    assert mono_dest is None
    assert not stale_mono.exists()
    assert dual_dest == output_dir / "dual.pdf" and dual_dest.is_file()
    assert dual_dest.stat().st_size < unoptimized_dual_size
    with pymupdf.open(dual_dest) as doc:
        assert doc.page_count == 2
    assert origin_pdf.read_bytes() == origin_bytes_before

    # 2. If optimize_pdf raises on non-standard PDF bytes, fall back safely to unoptimized dual.pdf
    corrupt_flag["value"] = True
    mono_dest2, dual_dest2 = await runner.translate_pdf(
        paper_id="pap_opt",
        input_pdf=origin_pdf,
        output_dir=output_dir,
        settings=settings,
        glossary_terms=[],
    )
    assert mono_dest2 is None
    assert dual_dest2.read_bytes() == b"%PDF-1.4\n%UNOPTIMIZABLE\n"


async def test_scheduler_dual_pdf_without_mono_and_mono_404_endpoint(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "paperflow.db",
        data_dir=tmp_path,
        client_token="test-token-1234567890abcdef",
        start_scheduler=False,
    )
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        db: Database = app.state.db
        scheduler: JobScheduler = app.state.scheduler

        async def _run() -> str:
            paper = await db.create_paper(
                canonical_key="arxiv:2612.11111",
                input_raw="2612.11111",
                input_kind="arxiv_id",
                title="No Mono Paper",
            )
            paper_dir = get_paper_dir(paper.id, data_dir=tmp_path)
            paper_dir.mkdir(parents=True, exist_ok=True)
            origin = _make_pdf_with_redundant_objects(paper_dir / "origin.pdf", pages=1)
            await db.update_paper(
                paper.id,
                origin_pdf_path=str(origin),
                brief=TranslationBrief(domain="LLM", summary_zh="摘要"),
            )
            job = await db.create_job(paper.id, job_type="fallback_babeldoc")

            async def fake_translate_pdf(
                *, output_dir: Path, stats_out: dict[str, int] | None = None, **kwargs: Any
            ) -> tuple[Path | None, Path]:
                dual = output_dir / "dual.pdf"
                _make_pdf_with_redundant_objects(dual, pages=1)
                if stats_out is not None:
                    stats_out.update({"translated_count": 5, "fallback_count": 0, "truncated_count": 0})
                return None, dual

            scheduler.babel_runner = SimpleNamespace(
                babeldoc_python=origin,
                kill_grace_sec=5.0,
                translate_pdf=fake_translate_pdf,
            )
            fresh = await db.get_paper(paper.id)
            assert fresh is not None
            await scheduler._run_pdf_babeldoc_pipeline(fresh, job.id, asyncio.Event())
            saved = await db.get_paper(paper.id)
            assert saved is not None
            assert saved.mono_pdf_path is None
            assert saved.dual_pdf_path == str(paper_dir / "dual.pdf")
            assert not (paper_dir / "mono.pdf").exists()
            return paper.id

        paper_id = client.portal.call(_run)
        mono_resp = client.get(f"/api/papers/{paper_id}/pdf/mono")
        assert mono_resp.status_code == 404
        dual_resp = client.get(f"/api/papers/{paper_id}/pdf/dual")
        assert dual_resp.status_code == 200
        assert dual_resp.headers["content-type"] == "application/pdf"


async def test_scheduler_stop_grace_aligned_with_babel_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = Database(tmp_path / "stop.db", data_dir=tmp_path)
    await db.init_db()
    try:
        runner = BabelDocRunner(kill_grace_sec=6.5)
        scheduler = JobScheduler(
            db=db,
            event_bus=EventBus(),
            pipeline=TranslationPipeline(db, LLMClient(db.get_settings), data_dir=tmp_path),
            babel_runner=runner,
            data_dir=tmp_path,
        )
        observed_timeouts: list[float | None] = []
        real_wait = asyncio.wait

        async def spying_wait(fs: Any, *, timeout: float | None = None, **kwargs: Any) -> Any:
            observed_timeouts.append(timeout)
            return await real_wait(fs, timeout=0.05, **kwargs)

        monkeypatch.setattr(asyncio, "wait", spying_wait)

        gate = asyncio.Event()
        dummy_task = asyncio.create_task(gate.wait())
        scheduler._active_tasks["pap_stop"] = dummy_task
        await scheduler.stop()

        assert observed_timeouts
        assert observed_timeouts[0] is not None
        assert observed_timeouts[0] >= runner.kill_grace_sec + 3.0
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 2. WebP rendering + MAX_RENDER_DIM_PX = 2400 + MIME serving
# ---------------------------------------------------------------------------


def test_max_render_dim_px_cap_and_webp_encoding_and_staging(tmp_path: Path) -> None:
    assert pdf_visuals.MAX_RENDER_DIM_PX == 2400

    pdf_path = tmp_path / "wide.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=1200, height=900)
    page.draw_rect(pymupdf.Rect(10, 10, 1190, 890), color=(0, 0, 0), fill=(0.2, 0.4, 0.8), width=4)
    doc.save(pdf_path)
    doc.close()

    with pymupdf.open(pdf_path) as opened:
        rendered = pdf_visuals._render_pdf_rect_to_webp(
            opened[0],
            opened[0].rect,
            has_visual_content=True,
            scale=3.0,
        )
    assert rendered is not None
    data, _width_pt, out_w, out_h = rendered
    assert data[:4] == b"RIFF" and data[8:12] == b"WEBP"
    # Capped at MAX_RENDER_DIM_PX + 2 * TRIM_PAD_PX
    assert max(out_w, out_h) <= pdf_visuals.MAX_RENDER_DIM_PX + 2 * pdf_visuals.TRIM_PAD_PX
    with Image.open(io.BytesIO(data)) as img:
        assert img.format == "WEBP"
        assert (img.width, img.height) == (out_w, out_h)

    # Small crisp graphic <= 100k px chooses lossless WebP when smaller than lossy
    small = pdf_visuals.np.full((120, 200, 3), 255, dtype=pdf_visuals.np.uint8)
    small[20:100, 20:180] = (0, 0, 0)
    encoded_small = pdf_visuals._encode_rgb_webp(small)
    assert encoded_small[:4] == b"RIFF" and encoded_small[8:12] == b"WEBP"
    assert encoded_small[12:16] == b"VP8L"  # lossless is smaller on flat crisp graphics

    # Verify _stage_structure_visuals picks up .webp files from staged assets dir
    fig_pdf = tmp_path / "fig_stage.pdf"
    doc = pymupdf.open()
    p = doc.new_page(width=595, height=842)
    p.draw_rect(pymupdf.Rect(100, 100, 450, 260), color=(0.1, 0.2, 0.7), fill=(0.8, 0.85, 0.95), width=2)
    p.insert_text((100, 285), "Figure 1: Architecture overview diagram.", fontsize=10)
    doc.save(fig_pdf)
    doc.close()

    block = PaperBlock(
        paper_id="pap_stage",
        block_id="b_0001",
        order_index=0,
        kind="passthrough",
        translatable=False,
        dom_tag="figure",
        dom_attrs={"class": "ltx_figure", "id": "S1.F1", "caption_text": "Figure 1: Architecture overview diagram."},
        en_html='<figure id="S1.F1" class="ltx_figure"><img src="x.png"/><figcaption class="ltx_caption">Figure 1: Architecture overview diagram.</figcaption></figure>',
        en_text="",
        en_plain="Figure 1: Architecture overview diagram.",
        status="skipped",
    )
    aligned, staged_assets, report = _stage_structure_visuals(
        "pap_stage", [block], fig_pdf, tmp_path, {"b_0001"},
    )
    assert report.upgraded_count == 1
    assert any(name.endswith(".webp") for name in staged_assets)
    assert aligned[0].dom_attrs["visual_asset"].endswith(".webp")


def test_asset_mime_serving_for_webp_png_jpg_svg(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "paperflow.db",
        data_dir=tmp_path,
        client_token="test-token-1234567890abcdef",
        start_scheduler=False,
    )
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        paper_id = "pap_mime1234"
        assets = get_paper_assets_dir(paper_id, data_dir=tmp_path)
        assets.mkdir(parents=True, exist_ok=True)
        (assets / "fig.webp").write_bytes(_make_sample_webp_bytes())
        (assets / "fig.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        (assets / "fig.jpg").write_bytes(b"\xff\xd8\xff\xd9")
        (assets / "fig.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"></svg>', encoding="utf-8")

        for filename, expected_mime in (
            ("fig.webp", "image/webp"),
            ("fig.png", "image/png"),
            ("fig.jpg", "image/jpeg"),
            ("fig.svg", "image/svg+xml"),
        ):
            resp = client.get(f"/api/papers/{paper_id}/assets/{filename}")
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith(expected_mime)
            if filename.endswith(".svg"):
                assert "sandbox" in resp.headers.get("content-security-policy", "")


# ---------------------------------------------------------------------------
# 3. Asset pruning + automatic source.tar.gz cleanup
# ---------------------------------------------------------------------------


def test_collect_referenced_assets_and_prune_safety(tmp_path: Path) -> None:
    paper_id = "pap_prune"
    paper_dir = get_paper_dir(paper_id, data_dir=tmp_path)
    assets = paper_dir / "assets"
    assets.mkdir(parents=True)

    # Create referenced, protected, unreferenced, nested, and symlinked files
    (assets / "fig 1.webp").write_bytes(b"referenced-url-encoded")
    (assets / "draft_only.png").write_bytes(b"referenced-in-draft")
    (assets / "polish_only.jpg").write_bytes(b"referenced-in-polish")
    (assets / "ph_img.svg").write_bytes(b"<svg/>")
    (assets / "attr_only.webp").write_bytes(b"referenced-in-dom-attr")
    (assets / "cover_custom.webp").write_bytes(b"referenced-in-cover")
    (assets / "icon_custom.png").write_bytes(b"referenced-in-icon")
    (assets / "icon.png").write_bytes(b"protected-icon")
    (assets / "cover.jpg").write_bytes(b"protected-cover")
    (assets / "scoped.css").write_text("body {}", encoding="utf-8")
    (assets / "tex_macros.json").write_text("{}", encoding="utf-8")
    dead1 = assets / "dead_old.png"
    dead2 = assets / "dead_crop.webp"
    dead1.write_bytes(b"x" * 120)
    dead2.write_bytes(b"y" * 80)

    nested_dir = assets / "subdir"
    nested_dir.mkdir()
    nested_file = nested_dir / "nested.png"
    nested_file.write_bytes(b"keep-subdir")

    outside_file = tmp_path / "outside_secret.txt"
    outside_file.write_text("do not delete", encoding="utf-8")
    symlink_asset = assets / "evil_link.png"
    symlink_asset.symlink_to(outside_file)

    paper_meta = {
        "cover_image_url": f"/api/papers/{paper_id}/assets/cover_custom.webp?v=1234",
        "icon_url": f"/api/papers/{paper_id}/assets/icon_custom.png?v=5678",
        "scoped_css_url": f"/api/papers/{paper_id}/assets/scoped.css",
    }
    blocks = [
        PaperBlock(
            paper_id=paper_id,
            block_id="b_0001",
            order_index=0,
            en_html=f'<figure><img src="/api/papers/{paper_id}/assets/fig%201.webp?v=1&amp;r=2"/></figure>',
            en_text="",
            draft_zh_html='<img src="assets/draft_only.png">',
            polished_zh_html=f'<img src="/api/papers/{paper_id}/assets/polish_only.jpg">',
            dom_attrs={"visual_asset": "attr_only.webp"},
            placeholders=[
                PlaceholderItem(
                    id="PH_1",
                    kind="inline_html",
                    raw_html=f'<img src="/api/papers/{paper_id}/assets/ph_img.svg"/>',
                    text="",
                )
            ],
        )
    ]

    refs = collect_referenced_assets(paper_meta, blocks)
    assert {"fig 1.webp", "draft_only.png", "polish_only.jpg", "ph_img.svg", "attr_only.webp",
            "cover_custom.webp", "icon_custom.png", "scoped.css", "tex_macros.json"} <= refs

    removed, freed = prune_unreferenced_paper_assets(paper_dir, refs)
    assert removed == 2
    assert freed == 200
    assert not dead1.exists() and not dead2.exists()
    assert (assets / "fig 1.webp").is_file()
    assert (assets / "draft_only.png").is_file()
    assert (assets / "polish_only.jpg").is_file()
    assert (assets / "ph_img.svg").is_file()
    assert (assets / "attr_only.webp").is_file()
    assert (assets / "cover_custom.webp").is_file()
    assert (assets / "icon_custom.png").is_file()
    assert (assets / "icon.png").is_file()
    assert (assets / "cover.jpg").is_file()
    assert (assets / "scoped.css").is_file()
    assert (assets / "tex_macros.json").is_file()
    assert nested_file.is_file()
    assert symlink_asset.is_symlink() and outside_file.is_file()


async def test_completed_html_ingest_cleans_source_tar_gz_and_preserves_macros(tmp_path: Path) -> None:
    db = Database(tmp_path / "tex_cleanup.db", data_dir=tmp_path)
    await db.init_db()
    try:
        paper = await db.create_paper(
            canonical_key="arxiv:2612.22222",
            input_raw="2612.22222",
            input_kind="arxiv_id",
            title="TeX Cleanup Paper",
            arxiv_id="2612.22222",
            source_kind="arxiv_html",
        )
        paper_dir = get_paper_dir(paper.id, data_dir=tmp_path)
        paper_dir.mkdir(parents=True, exist_ok=True)
        origin_pdf = _make_pdf_with_redundant_objects(paper_dir / "origin.pdf", pages=1)
        tar_path = _make_tex_tar_gz(
            paper_dir / "source.tar.gz",
            {
                "main.tex": (
                    b"\\documentclass{article}\n"
                    b"\\newcommand{\\myop}{\\mathrm{Op}}\n"
                    b"\\begin{document}Test $\\myop(x)$\\end{document}\n"
                ),
            },
        )
        block = PaperBlock(
            paper_id=paper.id,
            block_id="b_0001",
            order_index=0,
            kind="paragraph",
            translatable=True,
            en_html="<p>Test body.</p>",
            en_text="Test body.",
            en_plain="Test body.",
            draft_zh="测试正文。",
            draft_zh_html="<p>测试正文。</p>",
            polished_zh="测试正文。",
            polished_zh_html="<p>测试正文。</p>",
            status="polished",
        )
        await db.replace_paper_blocks(
            paper.id,
            [block],
            data_dir=tmp_path,
            origin_pdf_path=str(origin_pdf),
            tex_source_path=str(tar_path),
            brief=TranslationBrief(domain="LLM", summary_zh="摘要"),
            overview=PaperOverview(one_line_summary="概述"),
        )
        job = await db.create_job(paper.id, job_type="ingest_and_translate")

        pipeline = SimpleNamespace(
            llm=LLMClient(db.get_settings),
            run_translate_html=AsyncMock(return_value={"translated": 0}),
            run_polish_html=AsyncMock(return_value={"polished": 0}),
        )
        scheduler = JobScheduler(
            db=db,
            event_bus=EventBus(),
            pipeline=pipeline,
            babel_runner=SimpleNamespace(babeldoc_python=tmp_path / "missing"),
            data_dir=tmp_path,
        )
        fresh = await db.get_paper(paper.id)
        assert fresh is not None
        await scheduler._run_html_translation_stages(fresh, job.id, asyncio.Event(), skip_existing_prescan=True)

        done = await db.get_paper(paper.id)
        assert done is not None and done.pipeline_state == "completed"
        assert done.tex_source_path is None
        assert not tar_path.exists()

        macro_file = paper_dir / "tex_macros.json"
        assert macro_file.is_file()
        assert json.loads(macro_file.read_text(encoding="utf-8")).get("\\myop") == "\\mathrm{Op}"

        # AINativeService still loads macros cleanly after source.tar.gz deletion
        ai_native = AINativeService(db=db, llm=LLMClient(db.get_settings), data_dir=tmp_path)
        loaded_macros = await ai_native._load_tex_macros(done)
        assert loaded_macros.get("\\myop") == "\\mathrm{Op}"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. Startup storage janitor + one-time library cleanup CLI
# ---------------------------------------------------------------------------


def test_startup_storage_janitor_in_lifespan_and_non_empty_legacy_db_guard(tmp_path: Path) -> None:
    db_path = tmp_path / "paperflow.db"
    # Pre-seed a known paper in DB before app startup
    async def _seed() -> str:
        db = Database(db_path, data_dir=tmp_path)
        await db.init_db()
        try:
            paper = await db.create_paper(
                canonical_key="arxiv:2612.33333",
                input_raw="2612.33333",
                input_kind="arxiv_id",
                title="Known Paper",
            )
            return paper.id
        finally:
            await db.close()

    known_id = asyncio.run(_seed())
    known_dir = get_paper_dir(known_id, data_dir=tmp_path)
    known_dir.mkdir(parents=True, exist_ok=True)
    (known_dir / "origin.pdf").write_bytes(b"%PDF-1.4\n")
    leaked_per_paper = known_dir / ".babel-stage-abc"
    leaked_per_paper.mkdir()
    (leaked_per_paper / "temp.pdf").write_bytes(b"12345")

    leaked_root = tmp_path / ".refresh-visuals-xyz"
    leaked_root.mkdir()
    (leaked_root / "a.tmp").write_bytes(b"abc")

    leaked_papers_temp = tmp_path / "papers" / ".babel_pap_old_123"
    leaked_papers_temp.mkdir(parents=True)
    (leaked_papers_temp / "work.pdf").write_bytes(b"abcdef")

    orphan_dir = tmp_path / "papers" / "pap_orphan999"
    orphan_dir.mkdir(parents=True)
    (orphan_dir / "origin.pdf").write_bytes(b"orphan")

    (tmp_path / "uploads").mkdir(parents=True)
    stale_upload1 = tmp_path / "uploads" / "stale1.pdf"
    stale_upload1.write_bytes(b"u1")
    (tmp_path / "papers" / ".uploads").mkdir(parents=True)
    stale_upload2 = tmp_path / "papers" / ".uploads" / "upload_stale.pdf"
    stale_upload2.write_bytes(b"u2")

    empty_legacy_db = tmp_path / "paper_reader.db"
    empty_legacy_db.write_bytes(b"")

    app = create_app(
        db_path=db_path,
        data_dir=tmp_path,
        client_token="test-token-1234567890abcdef",
        start_scheduler=False,
    )
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        assert client.get("/api/health").status_code == 200

    assert known_dir.is_dir() and (known_dir / "origin.pdf").is_file()
    assert not leaked_per_paper.exists()
    assert not leaked_root.exists()
    assert not leaked_papers_temp.exists()
    assert not orphan_dir.exists()
    assert not stale_upload1.exists()
    assert not stale_upload2.exists()
    assert not empty_legacy_db.exists()

    # Non-zero paper_reader.db MUST NOT be deleted
    non_empty_legacy = tmp_path / "paper_reader.db"
    non_empty_legacy.write_bytes(b"SQLite format 3\x00")
    stats = cleanup_stale_storage(tmp_path, {known_id})
    assert stats["empty_db_removed"] == 0
    assert non_empty_legacy.is_file()


def test_cleanup_library_storage_dry_run_and_apply_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db_path = tmp_path / "paperflow.db"

    async def _seed() -> tuple[str, str, str]:
        db = Database(db_path, data_dir=tmp_path)
        await db.init_db()
        try:
            p_done = await db.create_paper(
                canonical_key="arxiv:2612.44441",
                input_raw="2612.44441",
                input_kind="arxiv_id",
                title="Completed Paper",
            )
            p_partial = await db.create_paper(
                canonical_key="arxiv:2612.44442",
                input_raw="2612.44442",
                input_kind="arxiv_id",
                title="Partial Paper",
            )
            p_empty = await db.create_paper(
                canonical_key="arxiv:2612.44443",
                input_raw="2612.44443",
                input_kind="arxiv_id",
                title="Empty Blocks Paper",
            )

            # Completed paper files
            d_done = get_paper_dir(p_done.id, data_dir=tmp_path)
            (d_done / "assets").mkdir(parents=True)
            (d_done / "origin.pdf").write_bytes(b"%PDF-1.4\nORIG")
            (d_done / "dual.pdf").write_bytes(b"%PDF-1.4\nDUAL")
            (d_done / "mono.pdf").write_bytes(b"%PDF-1.4\nMONO" * 50)
            (d_done / "assets" / "keep.webp").write_bytes(b"keep")
            (d_done / "assets" / "icon.png").write_bytes(b"icon")
            (d_done / "assets" / "scoped.css").write_text("p{}", encoding="utf-8")
            (d_done / "assets" / "dead.png").write_bytes(b"dead" * 100)
            tar_done = _make_tex_tar_gz(
                d_done / "source.tar.gz",
                {"main.tex": b"\\newcommand{\\foo}{\\bar}\\begin{document}x\\end{document}"},
            )
            await db.replace_paper_blocks(
                p_done.id,
                [
                    PaperBlock(
                        paper_id=p_done.id,
                        block_id="b_0001",
                        order_index=0,
                        en_html=f'<img src="/api/papers/{p_done.id}/assets/keep.webp"/>',
                        en_text="",
                    )
                ],
                data_dir=tmp_path,
                pipeline_state="completed",
                mono_pdf_path=str(d_done / "mono.pdf"),
                dual_pdf_path=str(d_done / "dual.pdf"),
                tex_source_path=str(tar_done),
            )

            # Partial paper with source.tar.gz (must NOT delete source.tar.gz)
            d_part = get_paper_dir(p_partial.id, data_dir=tmp_path)
            d_part.mkdir(parents=True)
            tar_part = _make_tex_tar_gz(d_part / "source.tar.gz", {"main.tex": b"partial"})
            await db.update_paper(p_partial.id, pipeline_state="partial", tex_source_path=str(tar_part))

            # Empty-blocks paper with asset (must NOT prune assets)
            d_empty = get_paper_dir(p_empty.id, data_dir=tmp_path)
            (d_empty / "assets").mkdir(parents=True)
            (d_empty / "assets" / "unparsed.png").write_bytes(b"keep-me")

            # Insert uncompressed legacy plain-text discover_feed_cache row
            legacy_payload = json.dumps([{"title": f"Paper {i}", "abstract": "x" * 200} for i in range(40)])
            async with db.write_tx() as conn:
                await conn.execute(
                    "INSERT INTO discover_feed_cache (cache_key, payload_json, fetched_at) VALUES (?, ?, ?)",
                    ("feed:v2:arxiv:7d", legacy_payload, "2026-01-01T00:00:00+00:00"),
                )
            return p_done.id, p_partial.id, p_empty.id
        finally:
            await db.close()

    p_done_id, p_partial_id, p_empty_id = asyncio.run(_seed())
    (tmp_path / "paper_reader.db").write_bytes(b"")
    leaked = tmp_path / "papers" / ".babel-stage-leak"
    leaked.mkdir(parents=True)
    (leaked / "tmp.bin").write_bytes(b"1234")
    orphan = tmp_path / "papers" / "pap_orphan_cli"
    orphan.mkdir(parents=True)
    (orphan / "x.pdf").write_bytes(b"5678")

    # 1. CLI --dry-run must make zero mutations
    rc = cleanup_cli_main(["--data-dir", str(tmp_path), "--dry-run"])
    assert rc == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["mode"] == "dry_run"
    assert dry["temp_dirs_removed"] == 1
    assert dry["orphan_papers_removed"] == 1
    assert dry["empty_db_removed"] == 1
    assert dry["mono_pdfs_removed"] == 1
    assert dry["dead_assets_removed"] == 1
    assert dry["tex_archives_removed"] == 1
    assert dry["cache_rows_compressed"] == 1
    # Verify nothing deleted during dry-run
    assert leaked.exists() and orphan.exists() and (tmp_path / "paper_reader.db").exists()
    d_done = get_paper_dir(p_done_id, data_dir=tmp_path)
    assert (d_done / "mono.pdf").is_file()
    assert (d_done / "assets" / "dead.png").is_file()
    assert (d_done / "source.tar.gz").is_file()

    # 2. CLI --apply performs safe cleanup + DB compaction
    rc2 = cleanup_cli_main(["--data-dir", str(tmp_path), "--apply"])
    assert rc2 == 0
    applied = json.loads(capsys.readouterr().out)
    assert applied["mode"] == "apply"
    assert applied["mono_pdfs_removed"] == 1
    assert applied["dead_assets_removed"] == 1
    assert applied["tex_archives_removed"] == 1
    assert applied["cache_rows_compressed"] == 1

    assert not leaked.exists() and not orphan.exists() and not (tmp_path / "paper_reader.db").exists()
    assert not (d_done / "mono.pdf").exists()
    assert not (d_done / "assets" / "dead.png").exists()
    assert not (d_done / "source.tar.gz").exists()
    assert (d_done / "tex_macros.json").is_file()
    assert (d_done / "origin.pdf").is_file() and (d_done / "dual.pdf").is_file()
    assert (d_done / "assets" / "keep.webp").is_file()
    assert (d_done / "assets" / "icon.png").is_file()
    assert (d_done / "assets" / "scoped.css").is_file()
    # Partial paper's source.tar.gz and empty-block paper's asset are preserved
    assert (get_paper_dir(p_partial_id, data_dir=tmp_path) / "source.tar.gz").is_file()
    assert (get_paper_dir(p_empty_id, data_dir=tmp_path) / "assets" / "unparsed.png").is_file()

    # Verify DB fields cleared, discover_feed_cache gzipped & readable, and auto_vacuum == INCREMENTAL (2)
    conn = sqlite3.connect(db_path)
    try:
        assert conn.execute("PRAGMA auto_vacuum").fetchone()[0] == 2
        row = conn.execute(
            "SELECT mono_pdf_path, tex_source_path FROM papers WHERE id = ?", (p_done_id,)
        ).fetchone()
        assert row == (None, None)
        raw_cache = conn.execute(
            "SELECT payload_json FROM discover_feed_cache WHERE cache_key = 'feed:v2:arxiv:7d'"
        ).fetchone()[0]
        assert isinstance(raw_cache, bytes) and raw_cache[:2] == b"\x1f\x8b"
    finally:
        conn.close()

    async def _verify_db_read() -> None:
        db = Database(db_path, data_dir=tmp_path)
        await db.init_db()
        try:
            cached = await db.get_discover_feed_cache("feed:v2:arxiv:7d")
            assert cached is not None
            parsed = json.loads(cached[0])
            assert len(parsed) == 40
        finally:
            await db.close()

    asyncio.run(_verify_db_read())


# ---------------------------------------------------------------------------
# 5. Database storage, crash recovery & LLMConfigError text
# ---------------------------------------------------------------------------


async def test_db_settings_api_key_preservation_and_explicit_clear(tmp_path: Path) -> None:
    db = Database(tmp_path / "settings.db", data_dir=tmp_path)
    await db.init_db()
    try:
        await db.update_settings(SettingsUpdate(api_key="sk-keep-me", default_model="m0"))
        assert (await db.get_settings()).api_key == "sk-keep-me"

        # Omitted api_key preserves existing value
        await db.update_settings(SettingsUpdate(default_model="m1"))
        s1 = await db.get_settings()
        assert s1.api_key == "sk-keep-me" and s1.default_model == "m1"

        # Explicit None preserves existing value
        await db.update_settings(SettingsUpdate(api_key=None, default_model="m2"))
        s2 = await db.get_settings()
        assert s2.api_key == "sk-keep-me" and s2.default_model == "m2"

        # Explicit empty string clears api_key
        await db.update_settings(SettingsUpdate(api_key=""))
        s3 = await db.get_settings()
        assert s3.api_key == ""

        # Switching base_url without supplying a new api_key clears the previous key
        await db.update_settings(
            SettingsUpdate(base_url="https://api.openai.com/v1", api_key="sk-openai-secret")
        )
        await db.update_settings(SettingsUpdate(base_url="http://127.0.0.1:11434/v1"))
        s4 = await db.get_settings()
        assert s4.base_url == "http://127.0.0.1:11434/v1"
        assert s4.api_key == ""
    finally:
        await db.close()


def test_storage_cleanup_protects_diagrams_org_icon_srcset_and_active_jobs(tmp_path: Path) -> None:
    paper_id = "pap_protect"
    paper_dir = get_paper_dir(paper_id, data_dir=tmp_path)
    assets = paper_dir / "assets"
    assets.mkdir(parents=True)
    for name in ("org_icon.svg", "diag_img.webp", "src1.webp", "src2.webp", "stale.png"):
        (assets / name).write_bytes(b"data")

    blocks = [
        PaperBlock(
            paper_id=paper_id,
            block_id="b_0001",
            order_index=0,
            en_html=f'<img srcset="/api/papers/{paper_id}/assets/src1.webp,/api/papers/{paper_id}/assets/src2.webp 2x"/>',
            en_text="",
        )
    ]
    refs = collect_referenced_assets(
        {},
        blocks,
        extra_texts=(f'<img src="/api/papers/{paper_id}/assets/diag_img.webp"/>',),
    )
    removed, _ = prune_unreferenced_paper_assets(paper_dir, refs)
    assert removed == 1
    assert not (assets / "stale.png").exists()
    for keep in ("org_icon.svg", "diag_img.webp", "src1.webp", "src2.webp"):
        assert (assets / keep).is_file()

    # Refuses --apply while active jobs exist in DB
    db_path = tmp_path / "busy.db"
    async def _seed_busy() -> None:
        db = Database(db_path, data_dir=tmp_path)
        await db.init_db()
        try:
            p = await db.create_paper(
                canonical_key="arxiv:2612.99999",
                input_raw="2612.99999",
                input_kind="arxiv_id",
                title="Busy Paper",
            )
            await db.create_job(p.id, job_type="ingest_and_translate")
        finally:
            await db.close()

    asyncio.run(_seed_busy())
    with pytest.raises(RuntimeError, match="active background jobs"):
        cleanup_library_storage(tmp_path, db_path, apply=True)


async def test_db_recover_interrupted_jobs_recovers_orphan_in_flight_papers(tmp_path: Path) -> None:
    db = Database(tmp_path / "recover.db", data_dir=tmp_path)
    await db.init_db()
    try:
        states = ("queued", "resolving", "prescanning", "translating", "polishing")
        orphan_ids: list[str] = []
        for idx, state in enumerate(states):
            paper = await db.create_paper(
                canonical_key=f"arxiv:2612.5000{idx}",
                input_raw=f"2612.5000{idx}",
                input_kind="arxiv_id",
                title=f"Orphan {state}",
            )
            await db.replace_paper_blocks(
                paper.id,
                [
                    PaperBlock(
                        paper_id=paper.id,
                        block_id="b_0001",
                        order_index=0,
                        en_html="<p>Body</p>",
                        en_text="Body",
                        status="translating",
                    )
                ],
                pipeline_state=state,
            )
            orphan_ids.append(paper.id)

        completed = await db.create_paper(
            canonical_key="arxiv:2612.50099",
            input_raw="2612.50099",
            input_kind="arxiv_id",
            title="Done",
        )
        await db.update_paper(completed.id, pipeline_state="completed", stage_label="翻译完成")

        # No rows in `jobs` at all, yet all 5 orphan in-flight papers MUST be recovered
        recovered = await db.recover_interrupted_jobs()
        assert recovered == len(states)

        for pid in orphan_ids:
            p = await db.get_paper(pid)
            assert p is not None
            assert p.pipeline_state == "interrupted"
            assert p.stage_label == "已中断，可点击重试"
            blk = await db.get_block(pid, "b_0001")
            assert blk is not None and blk.status == "pending"

        done_after = await db.get_paper(completed.id)
        assert done_after is not None and done_after.pipeline_state == "completed"
    finally:
        await db.close()


async def test_db_discover_feed_cache_gzip_legacy_compat_auto_vacuum_and_wal_checkpoint(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "cache.db"
    db = Database(db_path, data_dir=tmp_path)
    await db.init_db()
    try:
        # 1. Fresh DB uses PRAGMA auto_vacuum = INCREMENTAL (2)
        cur = await db._require_read_conn().execute("PRAGMA auto_vacuum")
        row = await cur.fetchone()
        assert row is not None and int(row[0]) == 2

        # 2. Writes gzipped bytes transparently and reads back identical string
        now_ts = utc_now_iso()
        payload = json.dumps([{"id": i, "summary": "repeated content " * 20} for i in range(50)])
        ts = await db.set_discover_feed_cache("feed:v2:hf:7d", payload, fetched_at=now_ts)
        raw_cur = await db._require_read_conn().execute(
            "SELECT payload_json FROM discover_feed_cache WHERE cache_key = 'feed:v2:hf:7d'"
        )
        raw_row = await raw_cur.fetchone()
        assert raw_row is not None
        raw_val = raw_row["payload_json"]
        assert isinstance(raw_val, bytes) and raw_val[:2] == b"\x1f\x8b"
        assert len(raw_val) < len(payload.encode("utf-8")) // 4
        assert await db.get_discover_feed_cache("feed:v2:hf:7d") == (payload, ts)

        # 3. Transparently reads & updates legacy uncompressed plain-text rows
        legacy_json = json.dumps([{"id": "legacy", "title": "Old"}])
        updated_json = json.dumps([{"id": "legacy", "title": "Repaired"}])
        async with db.write_tx() as conn:
            await conn.execute(
                "INSERT INTO discover_feed_cache (cache_key, payload_json, fetched_at) VALUES (?, ?, ?)",
                ("feed:v2:legacy:1d", legacy_json, now_ts),
            )
        assert await db.get_discover_feed_cache("feed:v2:legacy:1d") == (legacy_json, now_ts)
        assert not await db.update_discover_feed_cache_payload(
            "feed:v2:legacy:1d", updated_json, expected_payload="wrong", fetched_at=now_ts,
        )
        assert await db.update_discover_feed_cache_payload(
            "feed:v2:legacy:1d", updated_json, expected_payload=legacy_json, fetched_at=now_ts,
        )
        assert await db.get_discover_feed_cache("feed:v2:legacy:1d") == (updated_json, now_ts)

        # 4. delete_paper triggers incremental_vacuum cleanly
        p = await db.create_paper(
            canonical_key="arxiv:2612.60001", input_raw="2612.60001", input_kind="arxiv_id", title="Del",
        )
        assert await db.delete_paper(p.id)
    finally:
        await db.close()

    # 5. Database.close() ran PRAGMA wal_checkpoint(TRUNCATE)
    wal_path = Path(f"{db_path}-wal")
    assert (not wal_path.exists()) or wal_path.stat().st_size == 0


async def test_scheduler_llm_config_error_emits_clear_chinese_message(tmp_path: Path) -> None:
    db = Database(tmp_path / "llm_cfg.db", data_dir=tmp_path)
    await db.init_db()
    try:
        paper = await db.create_paper(
            canonical_key="arxiv:2612.70001",
            input_raw="2612.70001",
            input_kind="arxiv_id",
            title="Config Error Paper",
        )
        job = await db.create_job(paper.id, job_type="ingest_and_translate")

        scheduler = JobScheduler(
            db=db,
            event_bus=EventBus(),
            pipeline=TranslationPipeline(db, LLMClient(db.get_settings), data_dir=tmp_path),
            babel_runner=SimpleNamespace(),
            data_dir=tmp_path,
        )
        scheduler._run_ingest_or_resume = AsyncMock(side_effect=LLMConfigError("No model configured"))  # type: ignore[method-assign]
        await scheduler._execute_job(job, asyncio.Event())

        failed_paper = await db.get_paper(paper.id)
        failed_job = await db.get_job(job.id)
        assert failed_paper is not None and failed_paper.pipeline_state == "failed"
        assert failed_job is not None and failed_job.status == "failed"
        assert failed_paper.error_message is not None
        assert failed_paper.error_message.startswith("LLMConfigError:")
        assert "设置" in failed_paper.error_message
        assert "API Key" in failed_paper.error_message
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. Install scripts & docs invariants
# ---------------------------------------------------------------------------


def test_scripts_and_docs_invariants(tmp_path: Path) -> None:
    import sys

    root = Path(__file__).resolve().parent.parent

    # Fallback HTML build command uses VITE_APP_MODE=local
    assert "VITE_APP_MODE=local npm run build" in _FALLBACK_HTML

    # README concise OS note
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert "macOS / Linux / WSL2" in readme

    # .github/CONTRIBUTING.md fixed relative link resolves to docs/deploy.md
    contributing = (root / ".github" / "CONTRIBUTING.md").read_text(encoding="utf-8")
    assert "../docs/deploy.md" in contributing
    assert (root / ".github" / "../docs/deploy.md").resolve().is_file()

    # start.sh and scripts/install_launchagent.sh syntax & key flags
    start_sh = (root / "start.sh").read_text(encoding="utf-8")
    assert "uv venv --python 3.12 --clear" in start_sh
    assert start_sh.index("connect_ex") < start_sh.index('if [ "$OPEN_BROWSER" -eq 1 ]')

    launch_sh = (root / "scripts" / "install_launchagent.sh").read_text(encoding="utf-8")
    assert "uv venv --python 3.12 --clear" in launch_sh
    assert "scripts/bootstrap_ui.py" in launch_sh
    assert "VITE_APP_MODE=local npm run build" in launch_sh
    assert "rotate_log_if_large" in launch_sh

    # Verify start.sh port-occupied detection fails fast in an isolated stub workspace (no network/installs on CI)
    sandbox = tmp_path / "start_sandbox"
    (sandbox / ".venv" / "bin").mkdir(parents=True)
    (sandbox / ".babeldoc" / "bin").mkdir(parents=True)
    (sandbox / "frontend" / "dist").mkdir(parents=True)
    (sandbox / "start.sh").write_text(start_sh, encoding="utf-8")
    venv_stub = sandbox / ".venv" / "bin" / "python"
    venv_stub.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
    venv_stub.chmod(0o755)
    babel_stub = sandbox / ".babeldoc" / "bin" / "python"
    babel_stub.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    babel_stub.chmod(0o755)
    (sandbox / "frontend" / "dist" / "index.html").write_text("<html></html>", encoding="utf-8")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        busy_port = srv.getsockname()[1]
        proc = subprocess.run(
            ["bash", str(sandbox / "start.sh"), "--port", str(busy_port)],
            cwd=sandbox,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert proc.returncode == 1
        assert str(busy_port) in proc.stderr
        assert "--port" in proc.stderr
