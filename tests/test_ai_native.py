"""Comprehensive unit, security, anti-OOM & REST API tests for PaperFlow AI-Native capabilities."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.ai_native import (
    DIAGRAM_MAX_CONTEXT_TOKENS,
    DIAGRAM_OUTPUT_MAX_TOKENS,
    FOCUS_CHUNK_MAX_CHARS,
    FOCUS_OUTPUT_MAX_TOKENS,
    INLINE_MAX_CONTEXT_TOKENS,
    INLINE_OUTPUT_MAX_TOKENS,
    OMNI_ASK_MAX_CONTEXT_TOKENS,
    OMNI_ASK_OUTPUT_MAX_TOKENS,
    SUGGEST_OUTPUT_MAX_TOKENS,
    AINativeService,
    extract_library_query_terms,
    sanitize_mermaid_code,
)
from backend.companion import estimate_tokens
from backend.config import get_paper_dir
from backend.db import Database
from backend.llm_protocol import dedupe_leading_takeaway, try_parse_json_payload
from backend.main import MAX_JSON_BODY_BYTES, create_app
from backend.schemas import (
    AskLibraryRequest,
    InlineExplainRequest,
    InlineTurn,
    InsightVisual,
    ModelInfo,
    PaperBlock,
    PaperInsight,
    PaperOverview,
    PlaceholderItem,
    Settings,
    SuggestQuestionsRequest,
    TocItem,
    TranslationBrief,
)
from backend.translator.llm_client import LLMAuthError, LLMRateLimitError


def _auth_headers(token: str) -> dict[str, str]:
    return {
        "X-PF-Token": token,
        "Origin": "http://127.0.0.1:8765",
    }


def _run_coro(client: TestClient, async_fn: Any, *args: Any) -> Any:
    return client.portal.call(async_fn, *args)  # type: ignore[attr-defined]


class RecordingFakeLLM:
    """Deterministic async LLM stub recording every prompt, max_tokens, and list_models call."""

    def __init__(self, handler: Any, *, models_handler: Any | None = None) -> None:
        self.handler = handler
        self.models_handler = models_handler
        self.calls: list[dict[str, Any]] = []
        self.model_test_calls: list[Settings] = []

    async def complete(
        self,
        *,
        stage: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model_override: str | None = None,
        prefer_stream: bool = False,
    ) -> tuple[str, str]:
        self.calls.append(
            {
                "stage": stage,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "max_tokens": max_tokens,
                "prefer_stream": prefer_stream,
                "total_tokens": estimate_tokens(system_prompt) + estimate_tokens(user_prompt),
            }
        )
        res = self.handler(stage, system_prompt, user_prompt)
        if asyncio.iscoroutine(res):
            return await res
        return res

    async def list_models(self, settings: Settings | None = None) -> list[ModelInfo]:
        if settings is not None:
            self.model_test_calls.append(settings)
        if self.models_handler is not None:
            return self.models_handler(settings)
        return [ModelInfo(id="gpt-5.2", owned_by="mock"), ModelInfo(id="gemini-2.5-pro", owned_by="mock")]

    async def aclose(self) -> None:
        return None


def _build_client(tmp_path: Path, fake_llm: RecordingFakeLLM) -> tuple[TestClient, str, Database]:
    app = create_app(
        data_dir=tmp_path,
        db_path=tmp_path / "paperflow.db",
        llm_client=fake_llm,
        start_scheduler=False,
    )
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    client.__enter__()
    boot = client.get("/api/bootstrap")
    assert boot.status_code == 200
    token = boot.json()["client_token"]
    return client, token, app.state.db


# ---------------------------------------------------------------------------
# 1. Mermaid Security Sanitizer, External Request Blocking & Auto-Quoter Tests
# ---------------------------------------------------------------------------


def test_sanitize_mermaid_strips_all_xss_external_requests_and_css() -> None:
    malicious = """
```mermaid
%%{init: {'securityLevel': 'loose', 'theme': 'dark', 'themeVariables': {'primaryColor': '#000'}}}%%
flowchart TD
  A[Input Tokens (B, T)] --> B[KV Cache [Paged/Dynamic]]
  X@{ img: "https://evil.example/leak.png", label: "Leak" }
  Y@{
    icon: "fa:server",
    label: "IconNode"
  }
  Z@{ img: "data:image/png;base64,AAAA" } --> B
  click A "https://evil.example/steal" "tooltip"
  click B href "javascript:alert(1)" _blank
  style A fill:#f00,stroke:#000
  classDef bad fill:#000,color:#fff
  linkStyle 0 stroke:#ff0000
  B --> C["<script>alert('xss')</script>Sparse Attention<img src=x onerror=alert(1)>"]
  C --> D["<a href=\\"javascript:alert(2)\\">Router (Top-K)</a>"]; click D call pwn()
  D --> E["Stage 1<br/>Stage 2 <svg onload=alert(3)> https://tracker.evil/px data:text/html,x img:a icon:b"]
  E --> F["<script src=https://evil.example/a.js"]
  href "https://evil.example"
```
"""
    cleaned = sanitize_mermaid_code(malicious)
    first_line = cleaned.splitlines()[0]
    assert first_line == "flowchart TD"

    lower = cleaned.lower()
    for forbidden in (
        "```",
        "%%{",
        "@{",
        "img:",
        "icon:",
        "http://",
        "https://",
        "data:",
        "click ",
        "href",
        "javascript:",
        "style ",
        "classdef ",
        "linkstyle ",
        "<script",
        "<img",
        "<svg",
        "<a ",
        "<br",
        "onerror=",
        "onload=",
    ):
        assert forbidden not in lower, f"Forbidden token survived sanitization: {forbidden!r}"

    # Auto-quoted special labels preserved cleanly
    assert 'A["Input Tokens (B, T)"]' in cleaned
    assert 'B["KV Cache [Paged/Dynamic]"]' in cleaned
    assert 'C["Sparse Attention"]' in cleaned
    assert 'D["Router (Top-K)"]' in cleaned
    assert 'E["Stage 1 Stage 2"]' in cleaned


def test_sanitize_mermaid_preserves_math_comparisons_and_all_orientations() -> None:
    # Math comparisons like `a<b and c>d` must NOT be stripped as HTML tags!
    math_raw = """
flowchart TD
  A["Check a<b and c>d"] --> B[Filter (x<y and z>w)]
  B --> C["<b>Clean</b> Output"]
"""
    cleaned_math = sanitize_mermaid_code(math_raw)
    assert 'A["Check a<b and c>d"]' in cleaned_math
    assert 'B["Filter (x<y and z>w)"]' in cleaned_math
    assert 'C["Clean Output"]' in cleaned_math
    assert "<b>" not in cleaned_math

    # Preserve TD, TB, LR, RL, BT without flipping orientations
    for hdr in ("flowchart TD", "flowchart TB", "flowchart LR", "flowchart RL", "flowchart BT", "graph TB", "graph RL", "graph BT"):
        out = sanitize_mermaid_code(f"{hdr}\n  A[Start] --> B[End]")
        assert out.splitlines()[0] == hdr

    # Various node shapes + bidirectional arrow + edge label + subgraph
    raw = """
Introductory prose that should be ignored
graph TB
  subgraph SG1 [Phase 1 (Prefill)]
    node-1([Query [B, H, D]]) <--> node-2(Key-Value (FP8))
    node-2 -->|Score (Q, K)| node-3{Valid (p>0.5)?}
    node-3---node-4[[Subroutine (Opt)]]
  end
"""
    cleaned = sanitize_mermaid_code(raw)
    lines = cleaned.splitlines()
    assert lines[0] == "graph TB"
    assert "Introductory prose" not in cleaned
    assert 'subgraph SG1 ["Phase 1 (Prefill)"]' in cleaned
    assert 'node-1(["Query [B, H, D]"]) <--> node-2("Key-Value (FP8)")' in cleaned
    assert '|"Score (Q, K)"|' in cleaned
    assert 'node-3{"Valid (p>0.5)?"}' in cleaned
    assert 'node-3---node-4[["Subroutine (Opt)"]]' in cleaned

    # Missing explicit header with valid flowchart edges prepends `flowchart TD`
    no_header = "A[Encoder (L=12)] --> B[Decoder [v2]]"
    cleaned_nh = sanitize_mermaid_code(no_header)
    assert cleaned_nh.splitlines()[0] == "flowchart TD"
    assert 'A["Encoder (L=12)"] --> B["Decoder [v2]"]' in cleaned_nh

    # Pure XSS / empty input yields empty string
    assert sanitize_mermaid_code("") == ""
    assert (
        sanitize_mermaid_code(
            '%%{init: {"securityLevel": "loose"}}%%\nclick A href "javascript:alert(1)"\n<script>alert(1)</script>'
        )
        == ""
    )


def test_extract_library_query_terms_en_and_cjk() -> None:
    terms = extract_library_query_terms("对比论文库中 KV Cache 和稀疏注意力在长上下文推理里的显存开销？")
    lower_terms = [t.lower() for t in terms]
    assert any("kv cache" in t or t == "kv" for t in lower_terms)
    assert any("稀疏" in t or "注意" in t for t in terms)
    assert any("显存" in t or "长上下文" in t or "上下文" in t for t in terms)


# ---------------------------------------------------------------------------
# 2. Inline Explain & Suggest Questions (Window Query, Macros, Bounds, Anti-OOM)
# ---------------------------------------------------------------------------


def test_inline_explain_and_suggest_questions_context_macros_and_budget(
    tmp_path: Path,
) -> None:
    def handler(stage: str, sys_p: str, usr_p: str) -> tuple[str, str]:
        if "追问芯片" in usr_p or "<questions>" in sys_p:
            return (
                "<questions>"
                "<q>为什么块稀疏路由采用 Top-k 而非固定局部窗口？</q>"
                "<q>在 128K 上下文下 KV Cache 压缩会损失多少召回率？</q>"
                "<q>消融实验中关闭动态路由门控后延迟如何变化？</q>"
                "</questions>",
                "mock-companion",
            )
        return (
            "<key_takeaway>通过块级稀疏路由将注意力复杂度降至亚二次方，同时保留关键全局 token。</key_takeaway>"
            "<symbols>"
            '<item symbol="\\Attn">稀疏多头注意力算子</item>'
            '<item symbol="d_k">单头键值向量维度</item>'
            "</symbols>"
            "<answer>核心思路是在 Prefill 阶段按块计算路由分数，仅对 Top-k 块执行 $\\Attn(Q,K,V)$。</answer>"
            "<followups>"
            "<q>块大小 $B$ 增大时硬件 Tensor Core 利用率与精度如何权衡？</q>"
            "<q>Decode 阶段是否需要动态重算路由索引？</q>"
            "<q>与 FlashAttention-3 融合时共享内存瓶颈在哪里？</q>"
            "</followups>",
            "mock-companion",
        )

    fake_llm = RecordingFakeLLM(handler)
    client, token, db = _build_client(tmp_path, fake_llm)
    headers = _auth_headers(token)

    try:
        async def seed() -> str:
            p = await db.create_paper(
                canonical_key="arxiv:2601.10001",
                input_raw="2601.10001",
                input_kind="arxiv_id",
                title="Block-Sparse Attention for Long Contexts",
                arxiv_id="2601.10001",
            )
            await db.update_paper(
                p.id,
                brief=TranslationBrief(
                    domain="LLM",
                    one_line_summary_zh="块稀疏注意力加速长上下文推理",
                    summary_zh="通过块级路由与硬件友好分块实现 128K 序列高效注意力计算。",
                    tex_macros={
                        "\\Attn": "\\mathrm{SparseAttention}(\\Inner)",
                        "\\Inner": "\\Attn",  # intentional cycle to verify bounded deque guard
                    },
                ),
                overview=PaperOverview(
                    one_line_summary="块稀疏注意力方法",
                    core_method="Top-k 块路由 + FlashAttention 算子融合",
                ),
            )
            blocks = []
            for idx in range(10):
                en_txt = f"Block {idx} background overview step {idx}."
                zh_txt = f"第 {idx} 段正文背景介绍步骤 {idx}。"
                placeholders: list[PlaceholderItem] = []
                if idx == 4:
                    en_txt = 'Target block computes <ph id="0"/> with dynamic Top-k routing.'
                    zh_txt = '目标段落使用动态 Top-k 路由计算 <ph id="0"/>。'
                    placeholders = [
                        PlaceholderItem(
                            id="0",
                            kind="math",
                            raw_html="<math><mi>A</mi></math>",
                            latex="\\Attn(Q, K, V) = \\mathrm{softmax}(QK^T/\\sqrt{d_k})V",
                        )
                    ]
                elif idx == 9:
                    en_txt = "Ablation experiment shows dynamic Top-k routing cuts KV Cache memory by 68%."
                    zh_txt = "消融实验表明动态 Top-k 路由可降低 68% 的 KV Cache 显存。"
                blocks.append(
                    PaperBlock(
                        paper_id=p.id,
                        block_id=f"b_{idx:04d}",
                        order_index=idx * 10,  # non-contiguous order_index
                        section_id=f"sec_{idx // 3}",
                        section_title="Method" if idx < 7 else "Experiments",
                        kind="paragraph",
                        en_html=f"<p>{en_txt}</p>",
                        en_text=en_txt,
                        en_plain=en_txt,
                        placeholders=placeholders,
                        draft_zh=zh_txt,
                        draft_zh_html=f"<p>{zh_txt}</p>",
                        status="draft",
                    )
                )
            await db.replace_paper_blocks(p.id, blocks)
            await db.reindex_paper_fts(p.id)
            return p.id

        pid = _run_coro(client, seed)

        # Unauthenticated POST must be blocked
        assert (
            client.post(
                "/api/ai/inline-explain",
                json={"paper_id": pid, "block_id": "b_0004"},
            ).status_code
            == 403
        )

        # Generous schema caps: >12 turns and >4K chars MUST succeed, while exceeding caps returns 422
        assert (
            client.post(
                "/api/ai/inline-explain",
                json={"paper_id": pid, "block_id": "b_0004", "selected_text": "x" * 32_001},
                headers=headers,
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/ai/suggest-questions",
                json={"paper_id": pid, "block_id": "b_0004", "formula_latex": "x" * 8_001},
                headers=headers,
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/ai/inline-explain",
                json={
                    "paper_id": pid,
                    "block_id": "b_0004",
                    "history": [{"role": "user", "content": "hi"} for _ in range(61)],
                },
                headers=headers,
            ).status_code
            == 422
        )
        # 20 turns (> old 12-turn cap) + 6000-char turn (> old 4000-char cap) succeed cleanly with 200
        long_valid = client.post(
            "/api/ai/inline-explain",
            json={
                "paper_id": pid,
                "block_id": "b_0004",
                "selected_text": "dynamic routing " * 350,
                "history": [
                    {
                        "role": "user" if idx % 2 == 0 else "assistant",
                        "content": ("A" * 6_000) if idx == 19 else f"turn-{idx}",
                    }
                    for idx in range(20)
                ],
            },
            headers=headers,
        )
        assert long_valid.status_code == 200

        # Inline explain with multi-turn history & block math triggering cyclic-safe .tex macros
        res = client.post(
            "/api/ai/inline-explain",
            json={
                "paper_id": pid,
                "block_id": "b_0004",
                "selected_text": "dynamic Top-k routing",
                "formula_latex": "\\Attn(Q, K, V) = \\mathrm{softmax}(QK^T / \\sqrt{d_k})V",
                "question": "这个路由开销在长序列上如何控制？",
                "history": [
                    {"role": "user", "content": "先概括一下这一段"},
                    {"role": "assistant", "content": "它用块级稀疏路由替代稠密注意力。"},
                ],
            },
            headers=headers,
        )
        assert res.status_code == 200
        body = res.json()
        assert body["answer_md"]
        assert body["key_takeaway"]
        assert 2 <= len(body["followups"]) <= 3
        assert len(body["symbols"]) == 2
        assert body["model_used"] == "mock-companion"

        # Inspect prompt: ±2 neighbors (b_0002, b_0003, b_0005, b_0006), NOT b_0001/b_0007; macros + FTS b_0009 + history + max_tokens
        call = fake_llm.calls[-1]
        usr = call["user_prompt"]
        assert call["total_tokens"] <= INLINE_MAX_CONTEXT_TOKENS
        assert call["max_tokens"] is None
        assert INLINE_OUTPUT_MAX_TOKENS is None
        assert "300–650 字" in call["system_prompt"]
        nb_section = usr.split("=== 相邻上下文段落（±2 块）===", 1)[1].split("===", 1)[0]
        for nb in ("b_0002", "b_0003", "b_0005", "b_0006"):
            assert nb in nb_section
        assert "b_0001" not in nb_section
        assert "b_0007" not in nb_section
        assert "b_0004" in usr
        assert "\\Attn" in usr and "\\mathrm{SparseAttention}" in usr
        assert "b_0009" in usr
        assert "它用块级稀疏路由替代稠密注意力" in usr

        # Suggest questions chips (explicit conservative max_tokens=600)
        sq = client.post(
            "/api/ai/suggest-questions",
            json={
                "paper_id": pid,
                "block_id": "b_0004",
                "selected_text": "dynamic Top-k routing",
            },
            headers=headers,
        )
        assert sq.status_code == 200
        sq_body = sq.json()
        assert len(sq_body["questions"]) == 3
        assert sq_body["model_used"] == "mock-companion"
        assert fake_llm.calls[-1]["total_tokens"] <= INLINE_MAX_CONTEXT_TOKENS
        assert fake_llm.calls[-1]["max_tokens"] is None
        assert SUGGEST_OUTPUT_MAX_TOKENS is None

        # 404 on unknown block or paper
        assert (
            client.post(
                "/api/ai/inline-explain",
                json={"paper_id": pid, "block_id": "b_does_not_exist"},
                headers=headers,
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/api/ai/suggest-questions",
                json={"paper_id": "pap_missing", "block_id": "b_0004"},
                headers=headers,
            ).status_code
            == 404
        )

        # Anti-OOM guard with max-sized valid history (12 turns x 3800 chars) + max selected_text
        heavy_history = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": "长历史文本内容" * 500}
            for i in range(12)
        ]
        res_heavy = client.post(
            "/api/ai/inline-explain",
            json={
                "paper_id": pid,
                "block_id": "b_0004",
                "selected_text": "long selection text " * 190,
                "question": "请详细分析这个路由复杂度和显存边界 " * 100,
                "history": heavy_history,
            },
            headers=headers,
        )
        assert res_heavy.status_code == 200
        assert fake_llm.calls[-1]["total_tokens"] <= INLINE_MAX_CONTEXT_TOKENS
    finally:
        client.__exit__(None, None, None)


# ---------------------------------------------------------------------------
# 3. AI Smart Focus: Cache, Stale Empty Invalidation, Coalescing & 600-Block Anti-OOM
# ---------------------------------------------------------------------------


def test_smart_focus_cache_validation_and_600_block_anti_oom(tmp_path: Path) -> None:
    block_id_pattern = re.compile(r"\[(b_\d+)\s*\|")

    def handler(stage: str, sys_p: str, usr_p: str) -> tuple[str, str]:
        chunk_ids = block_id_pattern.findall(usr_p)
        categories = ["core_innovation", "key_method", "key_result", "limitation"]
        pick_n = max(1, round(len(chunk_ids) * 0.16))
        step = max(1, len(chunk_ids) // pick_n)
        chosen = chunk_ids[::step][:pick_n]

        lines = ["<focus>"]
        for idx, bid in enumerate(chosen):
            cat = categories[idx % len(categories)]
            lines.append(f'<item block_id="{bid}" category="{cat}">核心高信号段落 {bid} 理由</item>')
        lines.append('<item block_id="b_hallucinated_9999" category="key_result">编造段落</item>')
        lines.append('<item block_id="b_fake_0000" category="core_innovation">不存在段落</item>')
        lines.append("</focus>")
        return "\n".join(lines), "mock-focus-model"

    fake_llm = RecordingFakeLLM(handler)
    client, token, db = _build_client(tmp_path, fake_llm)
    headers = _auth_headers(token)

    try:
        async def seed_large_paper() -> str:
            p = await db.create_paper(
                canonical_key="arxiv:2612.35428",
                input_raw="2612.35428",
                input_kind="arxiv_id",
                title="Ultra-Long 600-Block Research Paper",
                arxiv_id="2612.35428",
            )
            await db.update_paper(
                p.id,
                brief=TranslationBrief(
                    domain="Infra",
                    one_line_summary_zh="面向超长论文的大规模推理与训练优化",
                    summary_zh="提出全栈调度与显存优化方案。",
                ),
            )
            blocks: list[PaperBlock] = []
            for idx in range(600):
                body = (
                    f"Section {idx // 50} paragraph {idx}: "
                    + "Disaggregated KV Cache prefill and decode scheduling improves tail latency " * 4
                )
                zh = (
                    f"第 {idx // 50} 节第 {idx} 段："
                    + "分离式推理架构结合分块预填充与动态批处理显著降低长上下文尾延迟与显存碎片，" * 3
                )
                blocks.append(
                    PaperBlock(
                        paper_id=p.id,
                        block_id=f"b_{idx:04d}",
                        order_index=idx,
                        section_id=f"sec_{idx // 50}",
                        section_title=f"Section {idx // 50}: System Design",
                        kind="paragraph",
                        translatable=True,
                        en_html=f"<p>{body}</p>",
                        en_text=body,
                        en_plain=body,
                        draft_zh=zh,
                        draft_zh_html=f"<p>{zh}</p>",
                        status="draft",
                    )
                )
            await db.replace_paper_blocks(p.id, blocks)
            return p.id

        pid = _run_coro(client, seed_large_paper)

        # Simulate a stale empty focus_map.json written before blocks existed
        cache_file = get_paper_dir(pid, data_dir=tmp_path) / "focus_map.json"
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps(
                {
                    "paper_id": pid,
                    "items": [],
                    "total_translatable": 0,
                    "generated_at": "2026-12-24T00:00:00+00:00",
                    "model_used": "",
                }
            ),
            encoding="utf-8",
        )

        # GET must invalidate stale empty cache because total_translatable == 600 > 0
        pre_get = client.get(f"/api/papers/{pid}/focus")
        assert pre_get.status_code == 200
        pre_body = pre_get.json()
        assert pre_body["items"] == []
        assert pre_body["generated_at"] == ""
        assert pre_body["total_translatable"] == 600
        assert len(fake_llm.calls) == 0

        # POST (force=False) must ALSO ignore stale empty cache and generate fresh items
        gen = client.post(f"/api/papers/{pid}/focus", headers=headers)
        assert gen.status_code == 200
        gen_body = gen.json()
        assert gen_body["paper_id"] == pid
        assert gen_body["total_translatable"] == 600
        assert gen_body["generated_at"]
        assert gen_body["model_used"] == "mock-focus-model"

        # Richer previews span multiple calls without dropping catalog entries.
        chunk_calls = len(fake_llm.calls)
        assert chunk_calls == 2
        sent_ids = set()
        for call in fake_llm.calls:
            assert call["max_tokens"] is None
            assert FOCUS_OUTPUT_MAX_TOKENS is None
            catalog_part = call["user_prompt"].split("约 12%–22%）：\n\n", 1)[1]
            assert len(call["user_prompt"]) <= FOCUS_CHUNK_MAX_CHARS
            sent_ids.update(re.findall(r"\[(b_\d+) \|", catalog_part))
        assert sent_ids == {f"b_{i:04d}" for i in range(600)}

        # Oversized catalog exceeding FOCUS_CHUNK_MAX_CHARS still chunks safely
        previews_600 = _run_coro(client, db.list_block_previews, pid)
        multi_chunks = AINativeService._chunk_focus_previews(previews_600, max_chunk_chars=28_000)
        assert len(multi_chunks) >= 3
        assert all(len(text) <= 28_000 for _, text in multi_chunks)

        items = gen_body["items"]
        assert 72 <= len(items) <= 132
        valid_ids = {f"b_{i:04d}" for i in range(600)}
        returned_ids = [it["block_id"] for it in items]
        assert all(bid in valid_ids for bid in returned_ids)
        assert "b_hallucinated_9999" not in returned_ids
        assert "b_fake_0000" not in returned_ids
        assert returned_ids == sorted(returned_ids)

        assert cache_file.is_file()
        disk_json = json.loads(cache_file.read_text(encoding="utf-8"))
        assert len(disk_json["items"]) == len(items)

        # Subsequent GET and POST(force=False) hit cache with ZERO additional LLM calls
        assert client.get(f"/api/papers/{pid}/focus").status_code == 200
        assert len(fake_llm.calls) == chunk_calls

        assert client.post(f"/api/papers/{pid}/focus", json={"force": False}, headers=headers).status_code == 200
        assert len(fake_llm.calls) == chunk_calls

        # POST with force=True regenerates cleanly
        forced = client.post(f"/api/papers/{pid}/focus?force=true", headers=headers)
        assert forced.status_code == 200
        assert len(fake_llm.calls) == chunk_calls * 2

        assert client.get("/api/papers/pap_unknown/focus").status_code == 404
        assert client.post("/api/papers/pap_unknown/focus", headers=headers).status_code == 404
    finally:
        client.__exit__(None, None, None)


# ---------------------------------------------------------------------------
# 4. Legacy Mermaid Sanitization, Cache, and No-Fabrication
# ---------------------------------------------------------------------------


def test_diagram_generation_sanitization_node_validation_and_cache(tmp_path: Path) -> None:
    def handler(stage: str, sys_p: str, usr_p: str) -> tuple[str, str]:
        return (
            "<title>Disaggregated Prefill-Decode 推理架构</title>"
            "<summary>请求先进入路由调度层，再分流到 Prefill 节点与 Decode 节点通过 RDMA 传输 KV Cache。</summary>"
            "<mermaid>\n"
            "```mermaid\n"
            "%%{init: {'securityLevel': 'loose'}}%%\n"
            "flowchart TD\n"
            "  A[Request Router (Ingress)] --> B[Prefill Worker [Compute-Bound]]\n"
            '  X@{ img: "https://evil.example/leak.png", label: "Leak" }\n'
            '  B --> C["<script>alert(1)</script>KV Cache Transfer (a<b and c>d)"]\n'
            '  click A href "javascript:alert(1)"\n'
            "  style A fill:#f00\n"
            "  C --> D[Decode Worker (Memory-Bound)]\n"
            "```\n"
            "</mermaid>"
            "<nodes>"
            '<node id="A" label="Request Router" block_id="b_0001">全局请求入口与队列调度。</node>'
            '<node id="B" label="Prefill Worker" block_id="b_0002">高算力节点执行首 token 预填充。</node>'
            '<node id="C" label="KV Transfer" block_id="b_invalid_999">跨节点异步传输 KV Cache。</node>'
            "</nodes>",
            "mock-diagram-model",
        )

    fake_llm = RecordingFakeLLM(handler)
    client, token, db = _build_client(tmp_path, fake_llm)
    headers = _auth_headers(token)

    try:
        async def seed() -> str:
            p = await db.create_paper(
                canonical_key="arxiv:2602.20001",
                input_raw="2602.20001",
                input_kind="arxiv_id",
                title="Disaggregated LLM Serving Architecture",
                arxiv_id="2602.20001",
            )
            await db.update_paper(
                p.id,
                overview=PaperOverview(
                    one_line_summary="分离式 Prefill-Decode 推理架构",
                    core_method="将 Prefill 与 Decode 解耦部署并通过 RDMA 传输 KV Cache",
                ),
                toc=[
                    TocItem(section_id="s1", title_en="1 Introduction", level=1, first_block_id="b_0000"),
                    TocItem(section_id="s2", title_en="2 System Architecture", title_zh="2 系统架构", level=1, first_block_id="b_0001"),
                ],
            )
            blocks = [
                PaperBlock(
                    paper_id=p.id,
                    block_id="b_0000",
                    order_index=0,
                    section_id="s1",
                    section_title="1 Introduction",
                    kind="paragraph",
                    en_html="<p>Modern LLM serving faces interference between prefill and decode.</p>",
                    en_text="Modern LLM serving faces interference between prefill and decode.",
                    en_plain="Modern LLM serving faces interference between prefill and decode.",
                ),
                PaperBlock(
                    paper_id=p.id,
                    block_id="b_0001",
                    order_index=1,
                    section_id="s2",
                    section_title="2 System Architecture",
                    kind="paragraph",
                    en_html="<p>The request router dispatches prompts to prefill workers in the pipeline.</p>",
                    en_text="The request router dispatches prompts to prefill workers in the pipeline.",
                    en_plain="The request router dispatches prompts to prefill workers in the pipeline.",
                ),
                PaperBlock(
                    paper_id=p.id,
                    block_id="b_0002",
                    order_index=2,
                    section_id="s2",
                    section_title="2 System Architecture",
                    kind="paragraph",
                    en_html="<p>Prefill workers transfer KV Cache over RDMA to decode workers.</p>",
                    en_text="Prefill workers transfer KV Cache over RDMA to decode workers.",
                    en_plain="Prefill workers transfer KV Cache over RDMA to decode workers.",
                ),
            ]
            for i in range(3, 203):
                filler = f"Architecture detail block {i}: " + "pipeline scheduling tensor parallel " * 30
                blocks.append(
                    PaperBlock(
                        paper_id=p.id,
                        block_id=f"b_{i:04d}",
                        order_index=i,
                        section_id="s2",
                        section_title="2 System Architecture",
                        kind="paragraph",
                        en_html=f"<p>{filler}</p>",
                        en_text=filler,
                        en_plain=filler,
                    )
                )
            await db.replace_paper_blocks(p.id, blocks)
            await db.reindex_paper_fts(p.id)
            return p.id

        pid = _run_coro(client, seed)

        pre = client.get(f"/api/papers/{pid}/diagram")
        assert pre.status_code == 200
        assert pre.json()["mermaid_code"] == ""
        assert pre.json()["generated_at"] == ""

        gen = client.post(f"/api/papers/{pid}/diagram", headers=headers)
        assert gen.status_code == 200
        body = gen.json()
        assert body["paper_id"] == pid
        assert body["title"] == "Disaggregated Prefill-Decode 推理架构"
        assert body["model_used"] == "mock-diagram-model"
        assert body["generated_at"]

        # The new prompt prefers interactive HTML but can still accept legacy Mermaid.
        last_call = fake_llm.calls[-1]
        assert "interactive_html" in last_call["system_prompt"]
        for guidance in (
            "只允许一个横向 SVG", 'viewBox="0 0 640 320"', 'viewBox="0 0 680 380"', "1.6:1–2.0:1",
            "禁止纵向 viewBox（height > width）、纵向堆叠多个 SVG",
            "svg { display: block; width: 100%; max-width: 680px; max-height: 380px; height: auto; margin: 0 auto; }",
            "0.75–0.9px", "1.2–1.35px", 'markerWidth="5"', "1.6px", 'rx="4"', "6–9%",
            "11–12px", "10–10.5px", ">= 14px", ">= 1.8px",
            "在 SVG 下方放一个 34px 高的单行栏", "不超过 36 个字符", "§section",
            "border-top: 1px solid var(--border-subtle)", "禁止顶部栏及 sticky/fixed 定位",
            "#FDFCF9", "#191918", "#B35442", "#3A667A", "#386E58", "#9E6E32",
        ):
            assert guidance in last_call["system_prompt"]
        assert last_call["prefer_stream"] is True
        assert last_call["total_tokens"] <= DIAGRAM_MAX_CONTEXT_TOKENS
        assert last_call["max_tokens"] is None
        assert DIAGRAM_OUTPUT_MAX_TOKENS is None

        code = body["mermaid_code"]
        assert code.startswith("flowchart TD")
        assert "%%{" not in code
        assert "@{" not in code
        assert "https://" not in code
        assert "style " not in code.lower()
        assert "click " not in code.lower()
        assert "href" not in code.lower()
        assert "javascript:" not in code.lower()
        assert "<script" not in code.lower()
        assert 'A["Request Router (Ingress)"]' in code
        assert 'B["Prefill Worker [Compute-Bound]"]' in code
        assert 'C["KV Cache Transfer (a<b and c>d)"]' in code

        nodes_by_id = {n["id"]: n for n in body["nodes"]}
        assert nodes_by_id["A"]["block_id"] == "b_0001"
        assert nodes_by_id["B"]["block_id"] == "b_0002"
        assert nodes_by_id["C"]["block_id"] is None

        persisted = _run_coro(client, db.get_paper_diagram, pid)
        assert persisted is not None and persisted.mermaid_code == code
        assert len(fake_llm.calls) == 1

        cached_get = client.get(f"/api/papers/{pid}/diagram")
        assert cached_get.status_code == 200
        assert cached_get.json()["mermaid_code"] == code
        assert len(fake_llm.calls) == 1

        assert client.post(f"/api/papers/{pid}/diagram", headers=headers).status_code == 200
        assert len(fake_llm.calls) == 1

        assert client.post(f"/api/papers/{pid}/diagram", json={"force": True}, headers=headers).status_code == 200
        assert len(fake_llm.calls) == 2

        assert client.get("/api/papers/pap_missing/diagram").status_code == 404
        assert client.post("/api/papers/pap_missing/diagram", headers=headers).status_code == 404
    finally:
        client.__exit__(None, None, None)


@pytest.mark.asyncio
async def test_diagram_no_fabrication_and_no_cache_for_empty_or_hostile_output(tmp_path: Path) -> None:
    """Unextracted PDF-only papers & XSS-only LLM outputs return empty mermaid_code and write NO cache."""
    db = Database(tmp_path / "no_fab.db")
    await db.init_db()
    try:
        # Case A: Unextracted PDF-only paper (0 blocks) -> 0 LLM calls, empty mermaid, friendly summary, NO cache
        pdf_only = await db.create_paper(
            canonical_key="pdf:unextracted",
            input_raw="local.pdf",
            input_kind="pdf_upload",
            title="Unextracted PDF Paper",
        )
        fake_llm = RecordingFakeLLM(
            lambda stage, sp, up: (
                '<mermaid>%%{init:{"securityLevel":"loose"}}%%\nclick A href "javascript:alert(1)"</mermaid>',
                "mock-bad-llm",
            )
        )
        svc = AINativeService(db=db, llm=fake_llm, data_dir=tmp_path)
        diag_empty = await svc.generate_diagram(pdf_only.id)
        assert diag_empty.mermaid_code == ""
        assert diag_empty.summary == "当前论文暂无可供生成可视化的正文内容"
        assert diag_empty.generated_at == ""
        assert len(fake_llm.calls) == 0
        assert not (get_paper_dir(pdf_only.id, data_dir=tmp_path) / "diagram.json").exists()

        # Case B: Paper WITH text blocks, but hostile LLM emits pure XSS -> empty mermaid, NO cache!
        with_text = await db.create_paper(
            canonical_key="arxiv:2604.00001",
            input_raw="2604.00001",
            input_kind="arxiv_id",
            title="Paper With Text",
        )
        await db.replace_paper_blocks(
            with_text.id,
            [
                PaperBlock(
                    paper_id=with_text.id,
                    block_id="b_0001",
                    order_index=0,
                    section_id="sec_1",
                    section_title="Method",
                    kind="paragraph",
                    en_html="<p>Our pipeline processes tokens.</p>",
                    en_text="Our pipeline processes tokens.",
                    en_plain="Our pipeline processes tokens.",
                )
            ],
        )
        diag_hostile = await svc.generate_diagram(with_text.id)
        assert diag_hostile.mermaid_code == ""
        assert diag_hostile.generated_at == ""
        assert len(fake_llm.calls) == 2  # Initial response and one fallback attempt.
        assert await db.get_paper_diagram(with_text.id) is None
        assert not (get_paper_dir(with_text.id, data_dir=tmp_path) / "diagram.json").exists()
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 5. Targeted SQLite Queries & In-Flight Request Coalescing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_targeted_db_queries_and_inflight_coalescing(tmp_path: Path) -> None:
    db = Database(tmp_path / "coalesce.db")
    await db.init_db()
    try:
        p = await db.create_paper(
            canonical_key="arxiv:2606.00001",
            input_raw="2606.00001",
            input_kind="arxiv_id",
            title="Coalescing Test Paper",
        )
        await db.update_paper(
            p.id,
            toc=[TocItem(section_id="sec_1", title_en="1 Method", title_zh="1 核心方法", level=1, first_block_id="b_0000")],
        )
        blocks = [
            PaperBlock(
                paper_id=p.id,
                block_id=f"b_{i:04d}",
                order_index=i * 5,
                section_id="sec_1",
                section_title="1 Method",
                kind="paragraph",
                en_html=f"<p><b>Heavy HTML {i}</b></p>",
                en_text=f"Heavy HTML {i}",
                en_plain=f"Plain text {i}",
                draft_zh=f"中文草稿 {i}",
                draft_zh_html=f"<p>中文草稿 {i}</p>",
                status="draft",
            )
            for i in range(12)
        ]
        await db.replace_paper_blocks(p.id, blocks)

        # get_block_window returns only target + ±2 neighbors
        win = await db.get_block_window(p.id, "b_0005", radius=2)
        assert [b.block_id for b in win] == ["b_0003", "b_0004", "b_0005", "b_0006", "b_0007"]
        assert await db.get_block_window(p.id, "b_missing", radius=2) == []

        # list_block_previews omits heavy HTML fields and hydrates section_title_zh
        previews = await db.list_block_previews(p.id)
        assert len(previews) == 12
        assert previews[0]["section_title_en"] == "1 Method"
        assert previews[0]["section_title_zh"] == "1 核心方法"
        assert "en_html" not in previews[0]
        assert "draft_zh_html" not in previews[0]

        # Concurrent generate_focus_map and generate_diagram calls coalesce into 1 LLM call each
        gate = asyncio.Event()
        focus_started = asyncio.Event()
        diagram_started = asyncio.Event()

        async def slow_handler(stage: str, sp: str, up: str) -> tuple[str, str]:
            is_focus = "<focus>" in sp
            (focus_started if is_focus else diagram_started).set()
            await asyncio.wait_for(gate.wait(), timeout=3)
            if is_focus:
                return '<focus><item block_id="b_0001" category="key_method">核心段落</item></focus>', "slow-llm"
            return (
                '<title>架构</title><summary>说明</summary>'
                '<mermaid>flowchart TD\nA["输入"] --> B["输出"]</mermaid>'
                '<nodes><node id="A" label="输入" block_id="b_0001">入口</node></nodes>',
                "slow-llm",
            )

        fake_llm = RecordingFakeLLM(slow_handler)
        svc = AINativeService(db=db, llm=fake_llm, data_dir=tmp_path)

        f_tasks = [asyncio.create_task(svc.generate_focus_map(p.id))]
        d_tasks = [asyncio.create_task(svc.generate_diagram(p.id))]
        await asyncio.wait_for(asyncio.gather(focus_started.wait(), diagram_started.wait()), timeout=3)
        assert p.id in svc._focus_locks and p.id in svc._diagram_locks
        f_tasks.append(asyncio.create_task(svc.generate_focus_map(p.id)))
        d_tasks.append(asyncio.create_task(svc.generate_diagram(p.id)))
        await asyncio.sleep(0)
        gate.set()

        f_results = await asyncio.gather(*f_tasks)
        d_results = await asyncio.gather(*d_tasks)

        assert f_results[0] == f_results[1]
        assert len(f_results[0].items) == 1
        assert d_results[0] == d_results[1]
        assert d_results[0].mermaid_code.startswith("flowchart TD")
        # Exactly 1 LLM call for focus + 1 LLM call for diagram.
        assert len(fake_llm.calls) == 2
        assert not svc._focus_locks and not svc._diagram_locks
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. ⌘K Omni-Ask: Grounded Evidence Set, Strict limit_papers=1, Multi-Turn History
# ---------------------------------------------------------------------------


def test_ask_library_empty_grounded_evidence_limit_one_and_multiturn(
    tmp_path: Path,
) -> None:
    def handler(stage: str, sys_p: str, usr_p: str) -> tuple[str, str]:
        paper_ids = re.findall(r"\[paper_id=(pap_[a-z0-9]+)\]", usr_p)
        block_ids = re.findall(r"\[Block `(b_\d+)`", usr_p)
        cites = []
        if paper_ids:
            bid0 = block_ids[0] if block_ids else ""
            # Model tries to invent bogus excerpt text -> backend MUST replace with real ground-truth excerpt!
            cites.append(
                f'<cite paper_id="{paper_ids[0]}" block_id="{bid0}">MODEL_INVENTED_FAKE_EXCERPT</cite>'
            )
        if len(paper_ids) > 1:
            cites.append(
                f'<cite paper_id="{paper_ids[1]}" block_id="b_bogus_999">不存在的块</cite>'
            )
            cites.append(
                f'<cite paper_id="{paper_ids[1]}" block_id="">论文级概览支撑</cite>'
            )
        # Cite a REAL DB paper (gnn) that was NOT selected into the prompt -> MUST be rejected!
        if unselected_pid["gnn"]:
            cites.append(
                f'<cite paper_id="{unselected_pid["gnn"]}" block_id="b_0001">未进入提示词的论文块</cite>'
            )
        cites.append('<cite paper_id="pap_fake_not_in_db" block_id="b_0001">编造论文</cite>')
        return (
            "<answer>论文库中多篇系统论文从显存分页与低秩压缩优化 KV Cache。</answer>"
            f"<citations>{''.join(cites)}</citations>"
            "<followups>"
            "<q>PagedAttention 与分离式推理结合后通信瓶颈如何变化？</q>"
            "<q>在 MoE 模型下哪种 KV 压缩方案显存收益最高？</q>"
            "</followups>",
            "mock-omni-model",
        )

    unselected_pid: dict[str, str] = {"gnn": ""}
    fake_llm = RecordingFakeLLM(handler)
    client, token, db = _build_client(tmp_path, fake_llm)
    headers = _auth_headers(token)

    try:
        # 1. Empty library -> friendly Chinese message, zero jargon, zero LLM calls
        empty_res = client.post(
            "/api/ai/ask-library",
            json={"question": "有哪些论文优化了 KV Cache？"},
            headers=headers,
        )
        assert empty_res.status_code == 200
        empty_body = empty_res.json()
        assert empty_body["matched_paper_count"] == 0
        assert empty_body["context_paper_count"] == 0
        assert empty_body["citations"] == []
        assert empty_body["answer_md"] == "论文库里还没有论文，先添加几篇论文即可跨库提问。"
        assert "Omni-Ask" not in empty_body["answer_md"]
        assert len(fake_llm.calls) == 0

        # 2. Seed 4 papers (with title_zh + an extra b_unseen block that won't match KV Cache query)
        async def seed_library() -> dict[str, str]:
            specs = [
                (
                    "paged",
                    "PagedAttention: Virtual Memory for KV Cache",
                    "PagedAttention：分页显存 KV Cache 管理",
                    "KV Cache 分页显存管理消除碎片，吞吐提升 2.4x。",
                    "PagedAttention eliminates KV Cache memory fragmentation via virtual blocks.",
                ),
                (
                    "disagg",
                    "DistServe: Disaggregated Prefill and Decode",
                    "DistServe：分离式预填充与解码推理",
                    "分离式推理架构解耦 KV Cache 预填充与解码，降低尾延迟。",
                    "Disaggregated serving separates prefill and decode KV Cache phases.",
                ),
                (
                    "mla",
                    "Multi-Head Latent Attention KV Compression",
                    "MLA：多头潜在注意力键值压缩",
                    "低秩键值联合压缩显著减少长上下文 KV Cache 显存占用。",
                    "Low-rank KV Cache compression shrinks inference memory footprint.",
                ),
                (
                    "gnn",
                    "Graph Neural Networks for Molecular Folding",
                    "分子折叠图神经网络",
                    "图神经网络预测蛋白质与分子三维构象。",
                    "Equivariant graph neural networks model molecular geometry.",
                ),
            ]
            ids: dict[str, str] = {}
            for idx, (key, title, title_zh, zh_body, en_body) in enumerate(specs):
                p = await db.create_paper(
                    canonical_key=f"arxiv:2603.0000{idx}",
                    input_raw=f"2603.0000{idx}",
                    input_kind="arxiv_id",
                    title=title,
                    arxiv_id=f"2603.0000{idx}",
                )
                await db.update_paper(
                    p.id,
                    title_zh=title_zh,
                    overview=PaperOverview(one_line_summary=zh_body, core_method=zh_body),
                )
                long_en = en_body + " " + ("detailed system benchmark evaluation " * 80)
                long_zh = zh_body + " " + ("详细系统实验吞吐与延迟分析。" * 60)
                await db.replace_paper_blocks(
                    p.id,
                    [
                        PaperBlock(
                            paper_id=p.id,
                            block_id="b_0001",
                            order_index=0,
                            section_id="sec_1",
                            section_title="Core Mechanism",
                            kind="paragraph",
                            en_html=f"<p>{long_en}</p>",
                            en_text=long_en,
                            en_plain=long_en,
                            draft_zh=long_zh,
                            draft_zh_html=f"<p>{long_zh}</p>",
                            status="draft",
                        ),
                        PaperBlock(
                            paper_id=p.id,
                            block_id="b_unseen",
                            order_index=1,
                            section_id="sec_2",
                            section_title="Appendix",
                            kind="paragraph",
                            en_html="<p>Unrelated appendix table footnotes.</p>",
                            en_text="Unrelated appendix table footnotes.",
                            en_plain="Unrelated appendix table footnotes.",
                            draft_zh="无关附录注释。",
                            draft_zh_html="<p>无关附录注释。</p>",
                            status="draft",
                        ),
                    ],
                )
                await db.reindex_paper_fts(p.id)
                ids[key] = p.id
            return ids

        paper_ids = _run_coro(client, seed_library)
        unselected_pid["gnn"] = paper_ids["gnn"]

        # Multi-turn follow-up with history + current_paper_id priority + strict evidence check
        ask = client.post(
            "/api/ai/ask-library",
            json={
                "question": "它们的 KV Cache 显存和延迟优化有什么区别？",
                "current_paper_id": paper_ids["mla"],
                "limit_papers": 3,
                "history": [
                    {"role": "user", "content": "论文库里有哪些 KV Cache 优化方法？"},
                    {"role": "assistant", "content": "主要有 MLA 低秩压缩、PagedAttention 分页与 DistServe 分离。"},
                ],
            },
            headers=headers,
        )
        assert ask.status_code == 200
        body = ask.json()
        assert body["model_used"] == "mock-omni-model"
        assert body["matched_paper_count"] >= 3
        assert body["context_paper_count"] == 3
        assert len(body["followups"]) == 2

        last_call = fake_llm.calls[-1]
        assert last_call["total_tokens"] <= OMNI_ASK_MAX_CONTEXT_TOKENS
        assert last_call["max_tokens"] is None
        assert OMNI_ASK_OUTPUT_MAX_TOKENS is None
        assert "主要有 MLA 低秩压缩" in last_call["user_prompt"]
        ordered_in_prompt = re.findall(r"\[paper_id=(pap_[a-z0-9]+)\]", last_call["user_prompt"])
        assert len(ordered_in_prompt) == 3
        assert ordered_in_prompt[0] == paper_ids["mla"]
        # Full-Context-First: selected papers include FULL paper text (including appendix block `b_unseen`)!
        assert "Unrelated appendix table footnotes." in last_call["user_prompt"]

        # Grounded evidence enforcement:
        # - `pap_fake_not_in_db` dropped
        # - unselected `gnn` paper's real DB block (NOT in prompt!) dropped
        # - `b_bogus_999` dropped
        # - accepted citation excerpt is REAL ground-truth text, NEVER `MODEL_INVENTED_FAKE_EXCERPT`
        # - paper_title prefers `title_zh`
        citations = body["citations"]
        assert len(citations) == 2
        assert all(c["paper_id"] != "pap_fake_not_in_db" for c in citations)
        assert all(c["paper_id"] != paper_ids["gnn"] for c in citations)
        assert all(c["block_id"] != "b_bogus_999" for c in citations)
        assert citations[0]["paper_id"] == paper_ids["mla"]
        assert citations[0]["block_id"] == "b_0001"
        assert citations[0]["paper_title"] == "MLA：多头潜在注意力键值压缩"
        assert "MODEL_INVENTED_FAKE_EXCERPT" not in citations[0]["excerpt"]
        assert "KV" in citations[0]["excerpt"] or "压缩" in citations[0]["excerpt"]
        assert citations[1]["block_id"] is None  # paper-level overview citation accepted
        assert citations[1]["section_title"] == "解读"

        # Strict limit_papers=1 cap on zero-hit fallback even with current_paper_id set!
        zero_hit = client.post(
            "/api/ai/ask-library",
            json={
                "question": "完全不存在的量子纠缠超导话题",
                "current_paper_id": paper_ids["gnn"],
                "limit_papers": 1,
            },
            headers=headers,
        )
        assert zero_hit.status_code == 200
        zh_body = zero_hit.json()
        assert zh_body["context_paper_count"] == 1
        prompt_pids = re.findall(r"\[paper_id=(pap_[a-z0-9]+)\]", fake_llm.calls[-1]["user_prompt"])
        assert len(prompt_pids) == 1
    finally:
        client.__exit__(None, None, None)


# ---------------------------------------------------------------------------
# 7. ASGI 413 Body Size Limit, Dry-Run POST /api/models/test, Clean Errors & Null Patch
# ---------------------------------------------------------------------------


def test_asgi_413_dry_run_model_test_clean_errors_and_null_scroll_anchor(
    tmp_path: Path,
) -> None:
    mode = {"error": None}

    def handler(stage: str, sys_p: str, usr_p: str) -> tuple[str, str]:
        if mode["error"] == "auth":
            raise LLMAuthError("401 invalid sk-secret-token", status_code=401)
        if mode["error"] == "rate":
            raise LLMRateLimitError("429 quota exceeded")
        if mode["error"] == "boom":
            raise RuntimeError('{"error":{"raw_trace":"sensitive internal detail"}}')
        return "<answer>ok</answer>", "mock"

    def models_handler(settings: Settings | None) -> list[ModelInfo]:
        if settings and settings.api_key == "bad-key":
            raise LLMAuthError("Unauthorized", status_code=401)
        return [ModelInfo(id="draft-model-1", owned_by="draft")]

    fake_llm = RecordingFakeLLM(handler, models_handler=models_handler)
    client, token, db = _build_client(tmp_path, fake_llm)
    headers = _auth_headers(token)

    try:
        # 1. ASGI 413 body size guard (> 2 MB JSON rejected immediately)
        oversized_payload = '{"question":"' + ("a" * (MAX_JSON_BODY_BYTES + 1024)) + '"}'
        too_big = client.post(
            "/api/ai/ask-library",
            content=oversized_payload.encode("utf-8"),
            headers={**headers, "Content-Type": "application/json"},
        )
        assert too_big.status_code == 413

        # 2. Dry-run POST /api/models/test MUST NOT mutate saved DB settings
        save_res = client.patch(
            "/api/settings",
            json={"base_url": "http://127.0.0.1:8000/v1", "api_key": "saved-real-key"},
            headers=headers,
        )
        assert save_res.status_code == 200

        test_ok = client.post(
            "/api/models/test",
            json={"base_url": " HTTPS://models.example/v1 ", "api_key": "draft-temp-key"},
            headers=headers,
        )
        assert test_ok.status_code == 200
        assert test_ok.json() == [{"id": "draft-model-1", "owned_by": "draft"}]
        assert fake_llm.model_test_calls[-1].base_url == "HTTPS://models.example/v1"
        assert fake_llm.model_test_calls[-1].api_key == "draft-temp-key"

        # Failed auth test returns clean 401 and leaves saved settings untouched
        test_401 = client.post(
            "/api/models/test",
            json={"base_url": "http://127.0.0.1:19999/v1", "api_key": "bad-key"},
            headers=headers,
        )
        assert test_401.status_code == 401
        assert "API Key" in test_401.json()["detail"]

        # Confirm saved settings in DB were NEVER modified by dry-run tests & plaintext is masked over HTTP
        after_settings = client.get("/api/settings").json()
        assert after_settings["base_url"] == "http://127.0.0.1:8000/v1"
        assert "api_key" not in after_settings
        assert after_settings["api_key_configured"] is True
        assert after_settings["api_key_preview"] == "sav••••-key"
        stored = _run_coro(client, db.get_settings)
        assert stored.api_key == "saved-real-key"

        # Omitting api_key on matching base_url reuses stored key; different base_url gets ""
        test_reuse = client.post(
            "/api/models/test",
            json={"base_url": "http://127.0.0.1:8000/v1/"},
            headers=headers,
        )
        assert test_reuse.status_code == 200
        assert fake_llm.model_test_calls[-1].api_key == "saved-real-key"

        test_diff_host = client.post(
            "/api/models/test",
            json={"base_url": "https://other.example/v1"},
            headers=headers,
        )
        assert test_diff_host.status_code == 200
        assert fake_llm.model_test_calls[-1].api_key == ""

        # 3. Clean AI error mapping (401 / 429 / sanitized 502 without raw internal error leak)
        async def seed_one() -> str:
            p = await db.create_paper(
                canonical_key="arxiv:2607.00001",
                input_raw="2607.00001",
                input_kind="arxiv_id",
                title="Patch & Error Mapping Paper",
            )
            await db.update_paper(p.id, last_scroll_anchor="b_0001")
            return p.id

        pid = _run_coro(client, seed_one)

        mode["error"] = "auth"
        r401 = client.post(
            "/api/ai/ask-library",
            json={"question": "Patch Error Mapping", "current_paper_id": pid},
            headers=headers,
        )
        assert r401.status_code == 401
        assert "sk-secret-token" not in r401.json()["detail"]

        mode["error"] = "rate"
        r429 = client.post(
            "/api/ai/ask-library",
            json={"question": "Patch Error Mapping", "current_paper_id": pid},
            headers=headers,
        )
        assert r429.status_code == 429
        assert "频繁" in r429.json()["detail"]

        mode["error"] = "boom"
        r502 = client.post(
            "/api/ai/ask-library",
            json={"question": "Patch Error Mapping", "current_paper_id": pid},
            headers=headers,
        )
        assert r502.status_code == 502
        assert "sensitive internal detail" not in r502.json()["detail"]

        # 4. PATCH /api/papers/{id}: omitted last_scroll_anchor preserved, explicit null clears it
        p_keep = client.patch(
            f"/api/papers/{pid}",
            json={"reading_progress": 0.45},
            headers=headers,
        )
        assert p_keep.status_code == 200
        assert p_keep.json()["last_scroll_anchor"] == "b_0001"
        assert p_keep.json()["reading_progress"] == pytest.approx(0.45)

        p_clear = client.patch(
            f"/api/papers/{pid}",
            json={"last_scroll_anchor": None},
            headers=headers,
        )
        assert p_clear.status_code == 200
        assert p_clear.json()["last_scroll_anchor"] is None
    finally:
        client.__exit__(None, None, None)


# ---------------------------------------------------------------------------
# 8. JSON Fallback Parsing Across All 4 Capabilities
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_json_fallback_parsing_across_all_four_capabilities(tmp_path: Path) -> None:
    """Verify JSON-formatted LLM responses parse cleanly alongside the primary XML protocol."""
    db = Database(tmp_path / "json_fallback.db")
    await db.init_db()
    try:
        p = await db.create_paper(
            canonical_key="arxiv:2605.00001",
            input_raw="2605.00001",
            input_kind="arxiv_id",
            title="JSON Fallback Verification Paper",
        )
        await db.replace_paper_blocks(
            p.id,
            [
                PaperBlock(
                    paper_id=p.id,
                    block_id="b_0001",
                    order_index=0,
                    section_id="sec_1",
                    section_title="Method",
                    kind="paragraph",
                    en_html="<p>FlashAttention tiles Q, K, V in SRAM.</p>",
                    en_text="FlashAttention tiles Q, K, V in SRAM.",
                    en_plain="FlashAttention tiles Q, K, V in SRAM.",
                    draft_zh="FlashAttention 在 SRAM 中对 Q, K, V 分块计算。",
                    draft_zh_html="<p>FlashAttention 在 SRAM 中对 Q, K, V 分块计算。</p>",
                    status="draft",
                )
            ],
        )
        await db.reindex_paper_fts(p.id)

        def json_handler(stage: str, sp: str, up: str) -> tuple[str, str]:
            if "<questions>" in sp:
                return (
                    json.dumps(
                        {"questions": ["Q1 SRAM 容量限制？", "Q2 反向传播重计算开销？", "Q3 块大小如何选？"]},
                        ensure_ascii=False,
                    ),
                    "json-llm",
                )
            if "<focus>" in sp:
                return (
                    json.dumps(
                        {"items": [{"block_id": "b_0001", "category": "key_method", "reason": "SRAM 分块核心机制"}]},
                        ensure_ascii=False,
                    ),
                    "json-llm",
                )
            if "visual_html" in sp:
                return (
                    "```json\n"
                    + json.dumps(
                        {
                            "title": "FlashAttention 数据流",
                            "summary": "HBM 与 SRAM 分块调度",
                            "mermaid_code": "flowchart TD\nA[HBM (Q,K,V)] --> B[SRAM Tile [B_r, B_c]]",
                            "nodes": [{"id": "A", "label": "HBM", "detail": "主显存读取", "block_id": "b_0001"}],
                        },
                        ensure_ascii=False,
                    )
                    + "\n```",
                    "json-llm",
                )
            if "<citations>" in sp:
                return (
                    json.dumps(
                        {
                            "answer_md": "FlashAttention 利用 SRAM 分块降低 HBM IO。",
                            "citations": [{"paper_id": p.id, "block_id": "b_0001", "excerpt": "SRAM 分块"}],
                            "followups": ["与 FlashAttention-2 的并行度差异？", "FP8 精度下如何避免溢出？"],
                        },
                        ensure_ascii=False,
                    ),
                    "json-llm",
                )
            return (
                json.dumps(
                    {
                        "answer_md": "通过 SRAM tiling 消除 $O(N^2)$ 中间注意力矩阵写回。",
                        "key_takeaway": "IO-aware 分块大幅减少 HBM 访问。",
                        "followups": ["分块大小受限于什么硬件参数？", "对因果掩码如何跳块？"],
                        "symbols": [{"symbol": "B_r", "meaning": "行分块大小"}],
                    },
                    ensure_ascii=False,
                ),
                "json-llm",
            )

        svc = AINativeService(db=db, llm=RecordingFakeLLM(json_handler), data_dir=tmp_path)

        ie = await svc.inline_explain(InlineExplainRequest(paper_id=p.id, block_id="b_0001"))
        assert "SRAM" in ie.answer_md and ie.key_takeaway and len(ie.followups) == 2 and len(ie.symbols) == 1

        sq = await svc.suggest_questions(SuggestQuestionsRequest(paper_id=p.id, block_id="b_0001"))
        assert len(sq.questions) == 3

        fm = await svc.generate_focus_map(p.id)
        assert len(fm.items) == 1 and fm.items[0].block_id == "b_0001"

        dg = await svc.generate_diagram(p.id)
        assert dg.mermaid_code.startswith("flowchart TD")
        assert 'A["HBM (Q,K,V)"]' in dg.mermaid_code
        assert dg.nodes[0].block_id == "b_0001"

        al = await svc.ask_library(AskLibraryRequest(question="FlashAttention 如何优化 SRAM？"))
        assert "SRAM" in al.answer_md and len(al.citations) == 1 and al.citations[0].block_id == "b_0001"
        assert al.context_paper_count == 1
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 9. Partial / Truncated / Malformed XML Parsing & Deduplication Guards
# ---------------------------------------------------------------------------


def test_inline_explain_truncated_unclosed_answer_and_dedupe() -> None:
    raw = (
        "<key_takeaway>通过块级稀疏路由将注意力复杂度降至亚二次方。</key_takeaway>\n"
        "<symbols>\n"
        '<item symbol="B">分块大小</item>\n'
        '<item symbol="k">Top-k 选中块数\n'
        "</symbols>\n"
        "<answer>\n"
        "**核心结论**：通过块级稀疏路由将注意力复杂度降至亚二次方。\n\n"
        "核心机制是在 Prefill 阶段按块做粗粒度打分，当 $p < q$ 且 $a > b$ 时跳过低分块。\n"
        "</answ"
    )
    answer_md, key_takeaway, followups, symbols = AINativeService._parse_inline_explain_output(raw)
    assert key_takeaway == "通过块级稀疏路由将注意力复杂度降至亚二次方。"
    assert "<key_takeaway" not in key_takeaway
    assert "</key_takeaway" not in key_takeaway
    assert answer_md.startswith("核心机制是在 Prefill 阶段")
    assert "通过块级稀疏路由将注意力复杂度降至亚二次方" not in answer_md
    assert "$p < q$" in answer_md and "$a > b$" in answer_md
    for leak in ("<key_takeaway", "</key_takeaway", "<answer", "</answ", "<symbols", "<item"):
        assert leak not in answer_md
    assert len(symbols) == 2
    assert symbols[1] == {"symbol": "k", "meaning": "Top-k 选中块数"}
    assert followups == []

    # Unclosed <answer> followed directly by <followups>
    raw_with_fups = (
        "<key_takeaway>核心结论</key_takeaway>\n"
        "<answer>\n核心结论\n\n详细解读正文内容。\n"
        "<followups>\n<q>块大小 $B$ 如何选？</q>\n<q>显存带宽瓶颈在哪里？\n"
    )
    ans2, kt2, fups2, _ = AINativeService._parse_inline_explain_output(raw_with_fups)
    assert kt2 == "核心结论"
    assert ans2 == "详细解读正文内容。"
    assert "<followups" not in ans2 and "<q>" not in ans2
    assert fups2 == ["块大小 $B$ 如何选？", "显存带宽瓶颈在哪里？"]

    # Single-line answer matching takeaway must NOT become empty
    raw_single = "<key_takeaway>核心结论</key_takeaway><answer>核心结论</answer>"
    ans3, kt3, _, _ = AINativeService._parse_inline_explain_output(raw_single)
    assert kt3 == "核心结论"
    assert ans3 == "核心结论"


def test_inline_explain_malformed_key_takeaway_fallback_zero_tag_leaks() -> None:
    cases = [
        "<key_takeaway核心结论</key_takeaway\n核心结论\n\n这里是详细推导过程。",
        "<key_takeaway 核心结论，当 a > b 时成立\n这里是详细推导过程。</answer",
        "<key_takeaway>核心结论\n<symbols><item symbol=\"x\">变量 x</item></symbols>\n这里是详细推导过程。\n<followups><q>追问 1？</q>",
        "<key_takeaway 只有一句话被截断</key_take",
    ]
    forbidden = (
        "<key_takeaway",
        "</key_takeaway",
        "</key_take",
        "<answer",
        "</answer",
        "<symbols",
        "</symbols",
        "<item",
        "</item",
        "<followups",
        "</followups",
        "<q>",
        "</q>",
    )
    for raw in cases:
        answer_md, key_takeaway, _, _ = AINativeService._parse_inline_explain_output(raw)
        assert key_takeaway
        assert answer_md
        for tok in forbidden:
            assert tok not in key_takeaway, f"Leaked {tok!r} in key_takeaway for {raw!r}"
            assert tok not in answer_md, f"Leaked {tok!r} in answer_md for {raw!r}"

    # Verify fallback doesn't duplicate the malformed takeaway line in body when prose follows
    ans, kt, _, _ = AINativeService._parse_inline_explain_output(cases[0])
    assert kt == "核心结论"
    assert ans == "这里是详细推导过程。"


def test_omni_ask_and_other_parsers_partial_xml_resilience() -> None:
    # 1. Omni-Ask: unclosed <answer> truncated before </answer>
    raw_omni_trunc = (
        "<answer>\n"
        "多篇论文从分页与低秩压缩降低 KV Cache 占用，当 $L > 32\\text{K}$ 时收益最显著。\n"
        "</ans"
    )
    ans, cites, fups = AINativeService._parse_ask_library_output(raw_omni_trunc)
    assert ans == "多篇论文从分页与低秩压缩降低 KV Cache 占用，当 $L > 32\\text{K}$ 时收益最显著。"
    assert cites == [] and fups == []

    # 2. Omni-Ask: unclosed <answer> followed by <citations> & unclosed <followups>
    raw_omni_unclosed = (
        "<answer>\n综合来看 PagedAttention 消除碎片，MLA 压缩维度。\n"
        "<citations>\n"
        '<cite paper_id="pap_1" block_id="b_0001">分页显存管理消除碎片\n'
        "</citations>\n"
        "<followups>\n<q>两者能否联合使用？</q>\n<q>在 FP8 下精度损失多大？"
    )
    ans2, cites2, fups2 = AINativeService._parse_ask_library_output(raw_omni_unclosed)
    assert ans2 == "综合来看 PagedAttention 消除碎片，MLA 压缩维度。"
    for leak in ("<answer", "<citations", "<cite", "<followups", "<q>"):
        assert leak not in ans2
    assert len(cites2) == 1
    assert cites2[0]["paper_id"] == "pap_1"
    assert cites2[0]["block_id"] == "b_0001"
    assert fups2 == ["两者能否联合使用？", "在 FP8 下精度损失多大？"]

    # 3. Omni-Ask: missing <answer> wrapper completely (fallback must strip <citations>/<followups>)
    raw_omni_no_tag = (
        "综合分析正文内容。\n"
        '<citations><cite paper_id="pap_1" block_id="b_0001">摘录</cite></citations>\n'
        "<followups><q>追问一？</q></followups>"
    )
    ans3, cites3, fups3 = AINativeService._parse_ask_library_output(raw_omni_no_tag)
    assert ans3 == "综合分析正文内容。"
    assert len(cites3) == 1 and fups3 == ["追问一？"]

    # 4. Suggest questions: unclosed <questions> and unclosed <q>
    qs = AINativeService._parse_questions_output(
        "<questions>\n<q>为什么选 Top-k？</q>\n<q>显存瓶颈在哪里？</q\n<q>与 FlashAttention 兼容吗？"
    )
    assert qs == ["为什么选 Top-k？", "显存瓶颈在哪里？", "与 FlashAttention 兼容吗？"]

    # 5. Smart focus: unclosed trailing <item> and truncated </foc
    focus_items = AINativeService._parse_focus_output(
        '<focus>\n<item block_id="b_0001" category="core_innovation">提出块路由</item>\n'
        '<item block_id="b_0002" category="key_result">显存下降 68%</foc',
        {"b_0001", "b_0002"},
    )
    assert len(focus_items) == 2
    assert focus_items[1].block_id == "b_0002"
    assert focus_items[1].reason == "显存下降 68%"
    assert "<" not in focus_items[1].reason

    # 6. Diagram: unclosed <title>, <summary>, <mermaid>, and <node>
    title, summary, mermaid, nodes, html = AINativeService._parse_diagram_output(
        "<title>分离式推理架构\n"
        "<summary>请求经由路由分发至 Prefill 与 Decode 节点。\n"
        "<mermaid>\nflowchart TD\n  A[路由] --> B[Prefill]\n"
        '<nodes>\n<node id="A" label="路由" block_id="b_0001">请求入口</nod',
        {"b_0001"},
    )
    assert title == "分离式推理架构"
    assert summary == "请求经由路由分发至 Prefill 与 Decode 节点。"
    assert mermaid.startswith("flowchart TD")
    assert html == ""
    assert len(nodes) == 1 and nodes[0].block_id == "b_0001" and nodes[0].detail == "请求入口"
    for field in (title, summary, mermaid, nodes[0].label, nodes[0].detail):
        for leak in ("<title", "<summary", "<mermaid", "<nodes", "<node", "</nod"):
            assert leak not in field


def test_dedupe_leading_takeaway_preserves_signs_and_numbers() -> None:
    # Mathematical signs (`-`, `+`, `%`) and numbers must NEVER be stripped or fuzzy-matched away
    body_minus = "显存变化为 -8%\n\n具体实验测量如下。"
    assert dedupe_leading_takeaway(body_minus, "显存变化为 8%") == body_minus

    body_leading_sign = "-8% 吞吐变化\n\n详细消融见表 2。"
    assert dedupe_leading_takeaway(body_leading_sign, "8% 吞吐变化") == body_leading_sign

    body_diff_num = "延迟下降 10x\n\n具体推理基准如下。"
    assert dedupe_leading_takeaway(body_diff_num, "延迟下降 100x") == body_diff_num

    # Strict normalized match (markdown emphasis / label / trailing punctuation) IS deduplicated
    body_dup = "**核心结论**：显存变化为 -8%。\n\n具体实验测量如下。"
    assert dedupe_leading_takeaway(body_dup, "显存变化为 -8%") == "具体实验测量如下。"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('Here is the result.\n```json\n{"items":[1,2]}\n```\nDone.', {"items": [1, 2]}),
        ('Here is the result: {"items":[1,2]} Thanks!', {"items": [1, 2]}),
        ('[1] and [2] are references. Here is {"items":[1,2]}.', {"items": [1, 2]}),
        ('[note] [1] refers to the appendix. Result: {"items":[3]}.', {"items": [3]}),
        ('Sources [1] and [2]: ["draft"] but the result is {"items":[3]}.', {"items": [3]}),
        ('Source [1]: {"draft":true}.\n```json\n{"items":[3]}\n```', {"items": [3]}),
        ('Sources [1] and [2] only.', None),
        ('[1, 2]', [1, 2]),
        ('Paper results [in order]: ["one", "two"].', ["one", "two"]),
        ('<answer>For example: {"items":[1,2]}</answer>', None),
        ('{"items":[1,2]', None),
    ],
)
def test_tolerant_json_extraction_preserves_envelope(raw: str, expected: Any) -> None:
    assert try_parse_json_payload(raw) == expected


def test_questions_and_focus_fall_back_to_xml_when_json_has_no_valid_items() -> None:
    assert AINativeService._parse_questions_output(
        'Draft [1] {"questions": [null, 2, " "]}.\n<questions><q>What changed?</q></questions>'
    ) == ["What changed?"]
    items = AINativeService._parse_focus_output(
        'Draft [2] {"items": [{"block_id": "absent"}]}.\n'
        '<focus><item block_id="b_0001" category="key_result">Measured change.</item></focus>',
        {"b_0001"},
    )
    assert [(item.block_id, item.reason) for item in items] == [("b_0001", "Measured change.")]


def test_json_before_xml_preserves_literal_xml_tags_inside_json_strings() -> None:
    inline_json = json.dumps(
        {
            "key_takeaway": "模型使用 <answer> 标记输出最终结论。",
            "answer_md": "论文在训练阶段要求模型输出 <answer>...</answer> 与 <key_takeaway> 标记以分离思维链。",
            "followups": ["为什么选用 <answer> 而非 JSON 输出？"],
            "symbols": [{"symbol": "L", "meaning": "序列长度"}],
        },
        ensure_ascii=False,
    )
    ans, kt, fups, syms = AINativeService._parse_inline_explain_output(inline_json)
    assert kt == "模型使用 <answer> 标记输出最终结论。"
    assert "<answer>...</answer>" in ans
    assert "<key_takeaway>" in ans
    assert fups == ["为什么选用 <answer> 而非 JSON 输出？"]
    assert syms == [{"symbol": "L", "meaning": "序列长度"}]

    omni_json = (
        "```json\n"
        + json.dumps(
            {
                "answer_md": "两篇论文都用 <answer> 标签包裹最终回复，并用 <citations> 标注出处。",
                "citations": [{"paper_id": "pap_1", "block_id": "b_0001", "excerpt": "标签规范"}],
                "followups": ["不同论文的 <answer> 格式解析失败率如何？"],
            },
            ensure_ascii=False,
        )
        + "\n```"
    )
    omni_ans, omni_cites, omni_fups = AINativeService._parse_ask_library_output(omni_json)
    assert "<answer>" in omni_ans and "<citations>" in omni_ans
    assert len(omni_cites) == 1 and omni_cites[0]["paper_id"] == "pap_1"
    assert omni_fups == ["不同论文的 <answer> 格式解析失败率如何？"]


@pytest.mark.asyncio
async def test_ai_native_full_context_first_and_overflow_fallback(tmp_path: Path) -> None:
    """Inline explain & diagram include full paper blocks on normal papers and fall back cleanly on overflow."""
    db = Database(tmp_path / "ai_native_full.db")
    await db.init_db()
    try:
        p = await db.create_paper(
            canonical_key="arxiv:2609.00001",
            input_raw="2609.00001",
            input_kind="arxiv_id",
            title="Full Context AI Native Paper",
            arxiv_id="2609.00001",
        )
        blocks = [
            PaperBlock(
                paper_id=p.id,
                block_id=f"b_{i:04d}",
                order_index=i,
                section_id=f"sec_{i // 4}",
                section_title="2 Method" if i < 8 else "4 Appendix",
                kind="paragraph",
                en_html=f"<p>Paragraph {i} content.</p>",
                en_text=(
                    f"Paragraph {i} content DISTANT_APPENDIX_CLUE_888."
                    if i == 11
                    else f"Paragraph {i} content {'dense attention kernel ' * 15}"
                ),
                en_plain=(
                    f"Paragraph {i} content DISTANT_APPENDIX_CLUE_888."
                    if i == 11
                    else f"Paragraph {i} content {'dense attention kernel ' * 15}"
                ),
                draft_zh=f"译文措辞INLINETAIL{i}。",
            )
            for i in range(12)
        ]
        await db.replace_paper_blocks(p.id, blocks)
        await db.reindex_paper_fts(p.id)

        def ok_handler(stage: str, sp: str, up: str) -> tuple[str, str]:
            if "visual_html" in sp:
                return (
                    '<title>架构</title><summary>说明</summary>'
                    '<mermaid>flowchart TD\nA["输入"] --> B["输出"]</mermaid>'
                    '<nodes><node id="A" label="输入" block_id="b_0000">入口</node></nodes>',
                    "mock-full",
                )
            return "<key_takeaway>结论</key_takeaway><answer>解析</answer>", "mock-full"

        fake_llm = RecordingFakeLLM(ok_handler)
        svc = AINativeService(db=db, llm=fake_llm, data_dir=tmp_path)

        # Normal paper: inline_explain receives distant appendix block via Full-Context-First
        await svc.inline_explain(InlineExplainRequest(
            paper_id=p.id, block_id="b_0006",
            history=[InlineTurn(role="user", content="PREVIOUS_QUESTION")],
        ))
        prompt = fake_llm.calls[-1]["user_prompt"]
        assert "论文完整正文" in prompt
        assert prompt.index("DISTANT_APPENDIX_CLUE_888") < prompt.index("PREVIOUS_QUESTION") < prompt.index(
            ">>> [当前锚定段落 b_0006"
        )
        assert "INLINETAIL" not in prompt.split("PREVIOUS_QUESTION")[0]
        assert all(f"ZH: 译文措辞INLINETAIL{i}。" in prompt for i in range(4, 9))

        # Normal paper: generate_diagram receives full paper text including appendix
        await db.update_paper(p.id, insight=PaperInsight(
            visual=InsightVisual(mode="mechanism_diagram", diagram_brief="DIAGRAM_GUIDANCE"),
        ))
        await svc.generate_diagram(p.id)
        prompt = fake_llm.calls[-1]["user_prompt"]
        assert "论文完整正文" in prompt and "INLINETAIL" not in prompt
        assert prompt.index("DISTANT_APPENDIX_CLUE_888") < prompt.index("DIAGRAM_GUIDANCE")

        # Extreme tight budget overflow falls back cleanly without OOM
        detail = await db.get_paper(p.id)
        assert detail is not None
        tight_ctx, _, _ = await svc._assemble_inline_context(
            detail,
            block_id="b_0006",
            question="DISTANT_APPENDIX_CLUE_888",
            history="PREVIOUS_QUESTION",
            selected_text="END_OF_SELECTION",
            token_budget=900,
        )
        assert estimate_tokens(tight_ctx) <= 900
        assert "论文完整正文" not in tight_ctx
        assert tight_ctx.index("PREVIOUS_QUESTION") < tight_ctx.index(">>> [当前锚定段落 b_0006")
        assert all(f"ZH: 译文措辞INLINETAIL{i}。" in tight_ctx for i in range(4, 9))
        assert tight_ctx.endswith("END_OF_SELECTION")
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_ask_library_post_pruning_citations_no_fake_fallback_and_honest_zero_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0-5 & P1 regressions: post-pruning allowed_evidence, zero fake fallback citations, honest zero-hit, >12 turns."""
    db = Database(tmp_path / "omni_grounding.db")
    await db.init_db()
    try:
        p = await db.create_paper(
            canonical_key="arxiv:2610.00001",
            input_raw="2610.00001",
            input_kind="arxiv_id",
            title="Sparse Routing Grounding Paper",
            arxiv_id="2610.00001",
        )
        blocks = [
            PaperBlock(
                paper_id=p.id,
                block_id="b_0001",
                order_index=0,
                section_id="sec_1",
                section_title="1 Intro",
                kind="paragraph",
                en_html="<p>Sparse routing saves memory with marker ALPHA_KEPT_BLOCK.</p>",
                en_text="Sparse routing saves memory with marker ALPHA_KEPT_BLOCK.",
                en_plain="Sparse routing saves memory with marker ALPHA_KEPT_BLOCK.",
            ),
            PaperBlock(
                paper_id=p.id,
                block_id="b_0002",
                order_index=1,
                section_id="sec_2",
                section_title="2 Details",
                kind="paragraph",
                en_html="<p>Detailed filler block " + ("sparse routing token budget " * 80) + "</p>",
                en_text="Detailed filler block " + ("sparse routing token budget " * 80),
                en_plain="Detailed filler block " + ("sparse routing token budget " * 80),
            ),
            PaperBlock(
                paper_id=p.id,
                block_id="b_0003",
                order_index=2,
                section_id="sec_3",
                section_title="3 Pruned Tail",
                kind="paragraph",
                en_html="<p>Pruned tail block OMEGA_PRUNED_BLOCK about sparse routing.</p>",
                en_text="Pruned tail block OMEGA_PRUNED_BLOCK about sparse routing.",
                en_plain="Pruned tail block OMEGA_PRUNED_BLOCK about sparse routing.",
            ),
        ]
        await db.replace_paper_blocks(p.id, blocks)
        await db.reindex_paper_fts(p.id)

        reply_mode = {"kind": "no_cites"}

        def handler(stage: str, sp: str, up: str) -> tuple[str, str]:
            if reply_mode["kind"] == "no_cites":
                return (
                    "<answer>该回答未附带任何有效引用。</answer><citations></citations>",
                    "mock-omni",
                )
            return (
                "<answer>综合分析。</answer>"
                "<citations>"
                f'<cite paper_id="{p.id}" block_id="b_0001">有效块</cite>'
                f'<cite paper_id="{p.id}" block_id="b_0003">被裁剪块</cite>'
                "</citations>",
                "mock-omni",
            )

        fake_llm = RecordingFakeLLM(handler)
        svc = AINativeService(db=db, llm=fake_llm, data_dir=tmp_path)

        # 1. Zero search hits with current_paper_id=None MUST return honestly without calling LLM
        zero_res = await svc.ask_library(
            AskLibraryRequest(
                question="completely_nonexistent_superconductor_xyzzy",
                current_paper_id=None,
            )
        )
        assert zero_res.matched_paper_count == 0
        assert zero_res.context_paper_count == 0
        assert zero_res.citations == []
        assert len(fake_llm.calls) == 0

        # 2. LLM emits zero citations -> citations MUST stay [] (NO fake fallback padding!)
        reply_mode["kind"] = "no_cites"
        no_cite_res = await svc.ask_library(
            AskLibraryRequest(
                question="Sparse routing memory savings?",
                history=[
                    {"role": "user" if i % 2 == 0 else "assistant", "content": f"hist-turn-{i}"}
                    for i in range(18)
                ],
            )
        )
        assert no_cite_res.citations == []
        # All 18 turns (> old 12-turn cap) fit easily inside token budget without hard slicing
        assert "hist-turn-0" in fake_llm.calls[-1]["user_prompt"]
        assert "hist-turn-17" in fake_llm.calls[-1]["user_prompt"]

        # 3. Post-pruning allowed_evidence: force truncate_to_token_budget to prune b_0003 from dossier
        import backend.ai_native as ai_native_mod

        orig_truncate = ai_native_mod.truncate_to_token_budget

        def _prune_b0003(text: str, max_tokens: int) -> str:
            if "b_0003" in text and "### 论文 1" in text:
                cut = text.find("b_0003")
                return orig_truncate(text[: max(0, cut - 12)], max_tokens)
            return orig_truncate(text, max_tokens)

        monkeypatch.setattr(ai_native_mod, "truncate_to_token_budget", _prune_b0003)
        reply_mode["kind"] = "cite_pruned"
        pruned_res = await svc.ask_library(
            AskLibraryRequest(question="Sparse routing memory savings?", current_paper_id=p.id)
        )
        assert "b_0003" not in fake_llm.calls[-1]["user_prompt"]
        assert [c.block_id for c in pruned_res.citations] == ["b_0001"]
    finally:
        await db.close()
