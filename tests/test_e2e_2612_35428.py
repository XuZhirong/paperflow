"""Live end-to-end stress test against arXiv 2612.35428 (1.48 MB HTML + 147 KB .tex).

Skipped during default offline `pytest`. Run explicitly with:
    uv run pytest -m live -v
or:
    PAPERFLOW_RUN_LIVE=1 uv run pytest tests/test_e2e_2612_35428.py -v
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

from backend.config import (
    CHUNK_MAX_BLOCKS,
    DEFAULT_LLM_BASE_URL,
    PRESCAN_MAX_CHARS,
    get_paper_assets_dir,
)
from backend.db import Database
from backend.schemas import ModelStage, SettingsUpdate
from backend.sources import acquire_paper_sources, resolve_input
from backend.translator import LLMClient, TranslationPipeline

pytestmark = pytest.mark.live

TARGET_ARXIV_ID = "2612.35428"
TARGET_ARXIV_OLD_VERSION_URL = f"https://arxiv.org/abs/{TARGET_ARXIV_ID}v1"

_ASSET_URL_RE = re.compile(r'/api/papers/([^/"\'\s]+)/assets/([^"\'\s<>)]+)')
_BLOCK_TAG_RE = re.compile(r'<block\s+id=["\']([^"\']+)["\'][^>]*>(.*?)</block>', re.DOTALL)
_PH_TAG_RE = re.compile(r'<ph\s+id=["\'][^"\']+["\']\s*/?>')
_NUM_RE = re.compile(r"\b\d+(?:,\d{3})*(?:\.\d+)?%?")


@pytest.fixture(autouse=True)
def _require_live_opt_in(request: pytest.FixtureRequest) -> None:
    """Keep default `pytest` fast and offline unless `-m live` or `PAPERFLOW_RUN_LIVE=1` is set."""
    markexpr = (getattr(request.config.option, "markexpr", "") or "").strip()
    env_enabled = os.environ.get("PAPERFLOW_RUN_LIVE", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    selected_live = "live" in markexpr and "not live" not in markexpr
    if not (selected_live or env_enabled):
        pytest.skip(
            "Live arXiv 2612.35428 stress test skipped by default; run with `pytest -m live`"
        )


def _synthesize_valid_zh(en_text: str) -> str:
    """Build a deterministic QA-passing Chinese translation preserving all `<ph>` and numeric tokens."""
    phs = _PH_TAG_RE.findall(en_text)
    plain = _PH_TAG_RE.sub(" ", en_text)
    nums = _NUM_RE.findall(plain)
    word_count = len(re.findall(r"[A-Za-z]+", plain))

    # Ensure sufficient Chinese length for anti-compression gate on long blocks (>= 40 EN words)
    base = "本段对该长论文中的方法机制、实验条件与关键定量结果进行了完整且逐句无遗漏的中文技术阐述。"
    repeat_times = max(1, (word_count // 12) + 1)
    body = base * repeat_times
    num_suffix = (" 关键数值包括：" + "、".join(nums) + "。") if nums else ""
    ph_suffix = (" " + " ".join(phs)) if phs else ""
    return f"{body}{num_suffix}{ph_suffix}".strip()


class BudgetAuditingMockLLM:
    """Deterministic LLM mock that verifies anti-OOM budgets on real 2612.35428 chunks."""

    def __init__(self, block_en_map: dict[str, str]) -> None:
        self.block_en_map = block_en_map
        self.prescan_prompts: list[str] = []
        self.translate_prompts: list[tuple[int, int]] = []  # (block_count, prompt_chars)

    async def complete(
        self,
        *,
        stage: ModelStage,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model_override: str | None = None,
    ) -> tuple[str, str]:
        if stage == "prescan":
            self.prescan_prompts.append(user_prompt)
            payload = {
                "brief": {
                    "domain": "LLM",
                    "one_line_summary_zh": "针对 2612.35428 长论文的端到端预扫描摘要。",
                    "summary_zh": "本文围绕大规模语言模型与系统方法开展系统实验与理论分析。",
                    "style_notes": ["逐句忠实翻译", "保留数学公式与专有术语"],
                    "terms": [{"source": "Transformer", "target": "", "keep_english": True}],
                    "suggested_tags": ["LLM"],
                },
                "overview": {
                    "one_line_summary": "2612.35428 长论文结构化导读。",
                    "problem_statement": "研究大规模长论文中的核心技术问题。",
                    "core_method": "提出系统化的建模与评估方法。",
                    "key_contributions": ["完整实验验证"],
                    "key_results": ["各项基准显著提升"],
                    "limitations": ["计算开销仍需权衡"],
                    "tags": ["LLM"],
                    "prerequisites": ["Transformer"],
                },
            }
            return json.dumps(payload, ensure_ascii=False), "mock-prescan"

        # Parse requested block IDs from XML prompt (filter to known real block IDs)
        raw_ids = [bid for bid, _ in _BLOCK_TAG_RE.findall(user_prompt)]
        if not raw_ids:
            raw_ids = re.findall(r'<block\s+id=["\']([^"\']+)["\']', user_prompt)
        block_ids: list[str] = []
        for bid in raw_ids:
            if bid in self.block_en_map and bid not in block_ids:
                block_ids.append(bid)

        self.translate_prompts.append((len(block_ids), len(user_prompt)))

        out_blocks: list[str] = []
        for bid in block_ids:
            en_text = self.block_en_map.get(bid, "Short section text.")
            zh_text = _synthesize_valid_zh(en_text)
            out_blocks.append(f'<block id="{bid}">{zh_text}</block>')
        return "\n".join(out_blocks), "mock-translate"


async def test_live_2612_35428_multisource_acquisition_and_anti_oom_pipeline(
    tmp_path: Path,
) -> None:
    # 1. Real latest-version resolution (stripping explicit v1)
    resolved = await resolve_input(TARGET_ARXIV_OLD_VERSION_URL, data_dir=tmp_path)
    assert resolved.canonical_key == f"arxiv:{TARGET_ARXIV_ID}"
    assert resolved.arxiv_id == TARGET_ARXIV_ID
    assert resolved.arxiv_version is not None and resolved.arxiv_version.startswith("v")

    # 2. Real multi-source acquisition (official 1.48 MB HTML + 147 KB .tex)
    paper_id = "pap_live_2612_35428"
    acquired = await acquire_paper_sources(paper_id, resolved, data_dir=tmp_path)

    assert acquired.source_kind in {"arxiv_html", "ar5iv_html"}
    assert acquired.recommended_mode == "html"
    assert acquired.quality_report.passed is True
    assert len(acquired.blocks) >= 30, f"Expected substantial block count, got {len(acquired.blocks)}"
    assert len(acquired.toc) >= 3

    # 3. Verify offline asset solidification has zero broken local asset paths
    assets_dir = get_paper_assets_dir(paper_id, data_dir=tmp_path).resolve()
    referenced_assets: set[str] = set()
    for blk in acquired.blocks:
        for pid_match, asset_ref in _ASSET_URL_RE.findall(blk.en_html):
            assert pid_match == paper_id
            referenced_assets.add(unquote(urlsplit(asset_ref).path))

    for rel_path in referenced_assets:
        local_file = (assets_dir / rel_path).resolve()
        assert assets_dir in local_file.parents, f"Asset path escaped dir: {rel_path}"
        assert local_file.exists() and local_file.stat().st_size > 0, (
            f"Missing or empty solidified asset: {rel_path}"
        )

    if acquired.scoped_css_path:
        css_file = Path(acquired.scoped_css_path)
        assert css_file.exists() and css_file.stat().st_size > 0
        css_text = css_file.read_text(encoding="utf-8")
        assert ".paper-canvas" in css_text
        assert "@import" not in css_text

    # 4. Verify .tex extraction & anti-OOM prescan excerpt cap
    assert acquired.tex_context is not None, "Expected .tex source to be fetched for 2612.35428"
    assert 500 < len(acquired.tex_context.prescan_excerpt) <= PRESCAN_MAX_CHARS
    assert acquired.tex_context.section_titles
    assert acquired.tex_context.macros or acquired.tex_context.term_candidates

    # 5. Persist into SQLite & verify anti-OOM chunked translation budget invariants
    db = Database(tmp_path / "live_2612.db")
    await db.init_db()
    try:
        paper = await db.create_paper(
            paper_id=paper_id,
            canonical_key=resolved.canonical_key,
            input_raw=TARGET_ARXIV_OLD_VERSION_URL,
            input_kind="arxiv_url",
            title=acquired.title,
            authors=acquired.authors,
            abstract_en=acquired.abstract_en,
            arxiv_id=acquired.arxiv_id,
            arxiv_version=acquired.arxiv_version,
            source_url=acquired.source_url,
            source_kind=acquired.source_kind,
            active_mode=acquired.recommended_mode,
            available_modes=acquired.available_modes,
        )
        await db.replace_paper_blocks(paper.id, acquired.blocks)

        block_en_map = {b.block_id: b.en_text for b in acquired.blocks if b.translatable}
        mock_llm = BudgetAuditingMockLLM(block_en_map)
        pipeline = TranslationPipeline(db=db, llm=mock_llm)  # type: ignore[arg-type]

        brief, overview = await pipeline.run_prescan(
            paper.id,
            tex_text=acquired.tex_context.prescan_excerpt,
            tex_macros=acquired.tex_context.macros,
            term_candidates=acquired.tex_context.term_candidates,
        )
        assert brief.summary_zh and overview.one_line_summary
        assert len(mock_llm.prescan_prompts) == 1
        assert len(mock_llm.prescan_prompts[0]) <= PRESCAN_MAX_CHARS + 12_000

        await pipeline.run_translate_html(paper.id)

        assert len(mock_llm.translate_prompts) >= 2, "Long paper 2612.35428 must translate in multiple chunks"
        for block_cnt, prompt_chars in mock_llm.translate_prompts:
            assert 1 <= block_cnt <= CHUNK_MAX_BLOCKS, (
                f"Chunk exceeded CHUNK_MAX_BLOCKS ({CHUNK_MAX_BLOCKS}): {block_cnt}"
            )
            assert prompt_chars <= 24_000, f"Chunk prompt risked Context OOM: {prompt_chars} chars"

        translated_blocks = [
            b for b in await db.list_blocks(paper.id) if b.translatable and b.draft_zh_html
        ]
        assert len(translated_blocks) == len(block_en_map)

        # Verify Chinese FTS5 trigram search indexes the live translated paper
        await db.reindex_paper_fts(paper.id)
        search_res = await db.search("技术阐述", paper_id=paper.id)
        assert search_res.match_mode == "fts5_trigram"
        assert search_res.total >= 1
    finally:
        await db.close()


async def test_live_2612_35428_optional_real_llm_endpoint(tmp_path: Path) -> None:
    """Optional real OpenAI-compatible endpoint smoke check when PAPERFLOW_TEST_API_KEY is set."""
    api_key = os.environ.get("PAPERFLOW_TEST_API_KEY", "").strip()
    if not api_key:
        pytest.skip("Set PAPERFLOW_TEST_API_KEY to run real LLM endpoint verification")

    base_url = os.environ.get("PAPERFLOW_TEST_BASE_URL", DEFAULT_LLM_BASE_URL).strip()
    if not base_url:
        pytest.skip("Set PAPERFLOW_TEST_BASE_URL to run real LLM endpoint verification")
    model_override = os.environ.get("PAPERFLOW_TEST_MODEL", "").strip()

    db = Database(tmp_path / "real_llm.db")
    await db.init_db()
    try:
        settings = await db.update_settings(
            SettingsUpdate(base_url=base_url, api_key=api_key, default_model=model_override)
        )
        llm = LLMClient(db.get_settings)
        models = await llm.list_models(settings)
        assert models, f"No models returned by {base_url}/models"

        chosen_model = model_override or models[0].id
        await db.update_settings(SettingsUpdate(default_model=chosen_model))

        resolved = await resolve_input(TARGET_ARXIV_OLD_VERSION_URL, data_dir=tmp_path)
        acquired = await acquire_paper_sources("pap_real_llm", resolved, data_dir=tmp_path)

        paper = await db.create_paper(
            paper_id="pap_real_llm",
            canonical_key=resolved.canonical_key,
            input_raw=TARGET_ARXIV_OLD_VERSION_URL,
            input_kind="arxiv_url",
            title=acquired.title,
            arxiv_id=acquired.arxiv_id,
            arxiv_version=acquired.arxiv_version,
        )
        # Keep only first 3 translatable blocks so real-endpoint smoke check is fast & low-cost
        sample_blocks = [b for b in acquired.blocks if b.translatable][:3]
        await db.replace_paper_blocks(paper.id, sample_blocks)

        pipeline = TranslationPipeline(db=db, llm=llm)
        brief, overview = await pipeline.run_prescan(
            paper.id,
            tex_text=acquired.tex_context.prescan_excerpt if acquired.tex_context else None,
        )
        assert brief.summary_zh and overview.one_line_summary

        await pipeline.run_translate_html(paper.id)
        done_blocks = await db.list_blocks(paper.id)
        assert any(b.draft_zh_html for b in done_blocks)
    finally:
        await db.close()
