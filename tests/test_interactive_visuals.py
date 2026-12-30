"""Interactive visual validation, fallback, and legacy diagram storage compatibility."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import AsyncIterator
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pymupdf
import pytest

from backend.ai_native import AINativeService, _validate_interactive_visual_html
from backend.config import get_paper_dir
from backend.db import Database
from backend.schemas import PaperBlock, PaperDetail

_WIDGET = (
    '<style>.pf-vis { color: var(--ink, var(--text)); } path { fill: url(#paint); }</style>'
    '<div class="pf-vis"><svg viewBox="0 0 300 80">'
    '<defs><linearGradient id="paint"><stop offset="0" stop-color="var(--sem-method)"/>'
    '</linearGradient></defs><path d="M 2 2 L 100 2 L 2 50 Z"/></svg>'
    '<button id="next" type="button">Next stage</button></div>'
    '<script>document.querySelector("#next").addEventListener("click", () => '
    'window.parent.postMessage({type: "pf-jump-section", section_title: "2 Method", section: "2 Method"}, "*"));'
    '</script>'
)
_MERMAID = 'flowchart TD\n  A["Router"] --> B["Worker"]'


@pytest.fixture
async def diagram_paper(tmp_path: Path) -> AsyncIterator[tuple[Database, PaperDetail]]:
    db = Database(tmp_path / "diagram.db")
    await db.init_db()
    try:
        paper = await db.create_paper(
            canonical_key="arxiv:2602.00101",
            input_raw="2602.00101",
            input_kind="arxiv_id",
            title="Routing Architecture",
        )
        yield db, paper
    finally:
        await db.close()


def test_interactive_visual_validator_accepts_offline_widget() -> None:
    assert _validate_interactive_visual_html(f"\n{_WIDGET}\n") == _WIDGET


def test_interactive_visual_validator_allows_functions_labels_and_line_comments() -> None:
    html = """<div class="pf-vis"><input type=" RANGE "><button id="step">Next</button></div>
    <script>
    const data = ["05 EVAL", "env workers", "Eval", "Worker", "Location", "Import", "Cookie"];
    const status = "ok" // comment with a URL: https://example.invalid
    function handleClick() { document.querySelector("#step").innerHTML = data[0]; }
    document.querySelector("#step").addEventListener("click", handleClick);
    </script>"""
    assert _validate_interactive_visual_html(html) == html


def test_visual_validator_allows_dynamic_svg_filters_and_simulated_methods() -> None:
    html = """<div class="pf-vis"><p>p<sub>90</sub> and n<sup>2</sup></p>
    <svg id="plot"><defs><filter id="shadow"><feDropShadow/><feGaussianBlur/><feOffset/>
    <feMerge><feMergeNode/></feMerge><feColorMatrix/></filter></defs></svg></div>
    <script>
    const svg = document.querySelector("#plot");
    const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    dot.setAttribute("r", model.eval(cache.fetch(1)));
    dot.setAttribute("filter", "url(#shadow)");
    svg.append(dot);
    </script>"""
    assert _validate_interactive_visual_html(html, require_graphic=True) == html


@pytest.mark.parametrize(
    "addition",
    [
        '<iframe src="https://example.invalid"></iframe>',
        "<object></object>",
        "<embed>",
        '<meta charset="utf-8">',
        '<base href="/">',
        "<form></form>",
        '<link rel="stylesheet" href="theme.css">',
        '<script src="//example.invalid/widget.js"></script>',
        '<a href="https://example.invalid">external</a>',
        '<a href="&#47;&#47;example.invalid">external</a>',
        '<svg><use href="//example.invalid/defs.svg#node"/></svg>',
        "<svg><g><script>void(0)</script></g></svg>",
        "<svg><script>window.&#x6c;ocation = '/offline'</script></svg>",
        "<svg><style>circle { fill: red }</style></svg>",
        '<style>.pf-vis { background: url(//example.invalid/image); }</style>',
        '<style>@import "theme.css";</style>',
        '<button onclick="void(0)">Next</button>',
        '<script>document.querySelector("button")',
        *(
            f"<script>{script}</script>"
            for script in (
                'fetch("/data")',
                "new XMLHttpRequest()",
                "new WebSocket(endpoint)",
                "new EventSource(endpoint)",
                "window.open(destination)",
                "location.href = destination",
                "location.assign(destination)",
                "location.replace(destination)",
                "document.location = destination",
                "window.location = destination",
                "new RTCPeerConnection()",
                'node.src = "//example.invalid/image"',
                'node.href = "https://example.invalid/url"',
                "document.cookie",
                "window.parent.document",
                "localStorage.getItem(key)",
                'eval("1+1")',
                'new Function("return 1")',
                'location = "/offline"',
                "top?.document",
                "parent.location",
                "const host = window?.parent",
                "window.top",
                "window.opener",
                'open("/offline")',
                "sessionStorage",
                "indexedDB",
                'import("./data.js")',
                'node.setAttribute("src", "https://example.invalid/image")',
                'node.setAttribute("href", "//example.invalid/page")',
                'node.setAttribute("xlink:href", "https://example.invalid/diagram.svg")',
            )
        ),
    ],
)
def test_interactive_visual_validator_rejects_unsafe_fragment(addition: str) -> None:
    assert _validate_interactive_visual_html(_WIDGET + addition) is None


@pytest.mark.parametrize("visual_kind", ["interactive_html", "canvas", "mermaid", "retry", "text_only"])
async def test_generate_visual_persists_safe_result_or_falls_back(
    diagram_paper: tuple[Database, PaperDetail], tmp_path: Path, visual_kind: str
) -> None:
    db, paper = diagram_paper
    await db.replace_paper_blocks(
        paper.id,
        [
            PaperBlock(
                paper_id=paper.id,
                block_id="b_0001",
                order_index=0,
                section_title="2 Method",
                en_html="<p>The router selects a worker.</p>",
                en_text="The router selects a worker.",
                en_plain="The router selects a worker.",
            )
        ],
    )
    markup = {
        "interactive_html": _WIDGET,
        "canvas": (
            '<div class="pf-vis"><canvas id="plot"></canvas></div>'
            '<script>const ctx = document.querySelector("#plot").getContext("2d"); ctx.fillRect(10, 10, 80, 30);'
            '</script>'
        ),
        "text_only": '<div class="pf-vis"><div>Router</div><svg><text>Worker</text></svg></div>',
    }
    payload = {
        "title": "Routing stages",
        "visual_kind": "interactive_html",
        "visual_html": markup.get(visual_kind, "<iframe></iframe>"),
        "mermaid_code": _MERMAID if visual_kind == "mermaid" else "",
        "nodes": [
            {
                "id": "next", "label": "Routing", "description": "Selects a worker",
                "section_title": "2 Method", "block_id": "b_0001",
            }
        ],
    }
    responses = [(f"See [1]. Here is the visualization:\n```json\n{json.dumps(payload)}\n```", "widget-model")]
    if visual_kind in {"retry", "text_only"}:
        responses.append((json.dumps({"title": "Routing", "mermaid_code": _MERMAID}), "fallback"))
    llm = SimpleNamespace(complete=AsyncMock(side_effect=responses))
    service = AINativeService(db, llm, data_dir=tmp_path)

    result = await service.generate_diagram(paper.id)
    if visual_kind in {"interactive_html", "canvas"}:
        assert result.visual_kind == "interactive_html" and result.visual_html == markup[visual_kind]
        assert result.mermaid_code == ""
        assert result.nodes[0].section_title == "2 Method"
        assert result.nodes[0].detail == "Selects a worker"
    else:
        assert result.visual_kind == "mermaid" and result.visual_html == ""
        assert result.mermaid_code == _MERMAID
    assert result.updated_at == result.generated_at and result.updated_at
    assert await db.get_paper_diagram(paper.id) == result
    assert await service.get_diagram(paper.id) == result
    assert await service.generate_diagram(paper.id) == result
    assert llm.complete.await_count == len(responses)
    if visual_kind == "interactive_html":
        prompt = llm.complete.await_args.kwargs["system_prompt"]
        assert "70%" in prompt and "不超过 36 个字符" in prompt
        assert "var(--bg-canvas, var(--bg))" in prompt and "var(--sem-method)" in prompt
        assert "section_title: sectionTitle, section: sectionTitle" in prompt
        assert "Prefill ×13" not in prompt and "2–8 个汉字" in prompt


async def test_pdf_only_diagram_uses_selectable_original_text(
    diagram_paper: tuple[Database, PaperDetail], tmp_path: Path,
) -> None:
    db, paper = diagram_paper
    pdf_path = tmp_path / "origin.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((40, 70), "The paper ranks candidates in three passes.")
        doc.save(pdf_path)
    await db.update_paper(paper.id, origin_pdf_path=str(pdf_path), available_modes=["pdf_origin"])
    llm = SimpleNamespace(complete=AsyncMock(return_value=(json.dumps({"visual_html": _WIDGET}), "mock")))
    service = AINativeService(db, llm, data_dir=tmp_path)

    result = await service.generate_diagram(paper.id)
    assert result.visual_html == _WIDGET
    assert "ranks candidates in three passes" in llm.complete.await_args.kwargs["user_prompt"]
    assert await db.get_paper_diagram(paper.id) == result


async def test_diagram_schema_migration_preserves_legacy_mermaid(
    diagram_paper: tuple[Database, PaperDetail], tmp_path: Path
) -> None:
    db, paper = diagram_paper
    await db.close()
    with closing(sqlite3.connect(db.db_path)) as conn, conn:
        conn.execute("ALTER TABLE paper_diagrams DROP COLUMN visual_kind")
        conn.execute("ALTER TABLE paper_diagrams DROP COLUMN visual_html")
        conn.execute(
            "INSERT INTO paper_diagrams(paper_id, mermaid_code, updated_at) VALUES (?, ?, ?)",
            (paper.id, _MERMAID, "2026-12-24T08:30:00Z"),
        )

    await db.init_db()
    await db.init_db()  # Safe to run the migration again.
    service = AINativeService(db, None, data_dir=tmp_path)
    legacy = await service.get_diagram(paper.id)
    assert legacy.visual_kind == "mermaid" and legacy.visual_html == ""
    assert legacy.mermaid_code == _MERMAID and legacy.updated_at == "2026-12-24T08:30:00Z"

    updated = legacy.model_copy(update={"visual_kind": "interactive_html", "visual_html": _WIDGET})
    await db.upsert_paper_diagram(updated)
    await db.close()
    await db.init_db()
    assert await service.get_diagram(paper.id) == updated


async def test_legacy_diagram_json_still_loads(
    diagram_paper: tuple[Database, PaperDetail], tmp_path: Path
) -> None:
    db, paper = diagram_paper
    path = get_paper_dir(paper.id, data_dir=tmp_path) / "diagram.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"paper_id": paper.id, "mermaid_code": _MERMAID}), encoding="utf-8")
    service = AINativeService(db, None, data_dir=tmp_path)
    assert (await service.get_diagram(paper.id)).mermaid_code == _MERMAID
