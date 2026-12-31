"""AI-Native reading capabilities for PaperFlow.

Implements 4 bounded-context, 500K-calibrated anti-OOM AI capabilities:
1. In-Situ Inline Explain & Zero-Prompt Contextual Question Chips (<= 200,000 tokens)
2. AI Smart Focus / 重点聚光灯 with atomic disk cache, coalescing & <= 180,000-char global chunks
3. Paper-specific interactive visualizations with a sanitized Mermaid fallback (<= 200,000 tokens)
4. ⌘K Omni-Ask Across Entire Library with grounded evidence citations & multi-turn history (<= 160,000 tokens)
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import uuid
from collections import deque
from pathlib import Path
from typing import Any
from weakref import WeakValueDictionary

from bs4 import BeautifulSoup, ParserRejectedMarkup

from .companion import (
    _format_block_excerpt,
    _format_brief_and_overview,
    _format_paper_header,
    _format_reader_window,
    _format_static_dossier,
    _format_toc_outline,
    _has_paper_summary_evidence,
    _read_origin_pdf_excerpt,
    assemble_full_paper_text,
    estimate_tokens,
    truncate_to_token_budget,
)
from .config import DATA_DIR, get_paper_dir
from .db import Database, utc_now_iso
from .domain_errors import ResourceNotFound
from .llm_protocol import (
    clean_short_line as _clean_short_line,
)
from .llm_protocol import (
    dedupe_leading_takeaway as _dedupe_leading_takeaway,
)
from .llm_protocol import (
    dedupe_nonempty as _dedupe_nonempty,
)
from .llm_protocol import (
    derive_takeaway_from_answer as _derive_takeaway_from_answer,
)
from .llm_protocol import (
    extract_q_items as _extract_q_items,
)
from .llm_protocol import (
    extract_xml_tag as _extract_xml_tag,
)
from .llm_protocol import (
    parse_xml_attrs as _parse_xml_attrs,
)
from .llm_protocol import (
    strip_protocol_tags as _strip_protocol_tags,
)
from .llm_protocol import (
    strip_xml_block as _strip_xml_block,
)
from .llm_protocol import (
    try_parse_json_payload as _try_parse_json_payload,
)
from .schemas import (
    AskLibraryRequest,
    AskLibraryResponse,
    DiagramNodeInfo,
    DiagramResponse,
    FocusBlockItem,
    FocusCategory,
    FocusMapResponse,
    InlineExplainRequest,
    InlineExplainResponse,
    LibraryCitation,
    PaperBlock,
    PaperDetail,
    SuggestQuestionsRequest,
    SuggestQuestionsResponse,
)
from .translator.llm_client import (
    LLMAuthError,
    LLMConfigError,
    LLMError,
    gather_cancellable,
    llm_priority,
    require_complete,
)
from .translator.provenance import track_stage

logger = logging.getLogger(__name__)

# 500K-calibrated anti-OOM context budgets; omit artificial output max_tokens for reasoning/thinking models
INLINE_MAX_CONTEXT_TOKENS: int = 200_000
INLINE_HISTORY_MAX_TOKENS: int = 12_000
INLINE_OUTPUT_MAX_TOKENS: int | None = None
SUGGEST_OUTPUT_MAX_TOKENS: int | None = None
FOCUS_CHUNK_MAX_CHARS: int = 180_000
FOCUS_PREVIEW_MAX_CHARS: int = 1_000
FOCUS_CHUNK_CONCURRENCY: int = 4
FOCUS_OUTPUT_MAX_TOKENS: int | None = None
DIAGRAM_MAX_CONTEXT_TOKENS: int = 200_000
DIAGRAM_OUTPUT_MAX_TOKENS: int | None = None
OMNI_ASK_MAX_CONTEXT_TOKENS: int = 160_000
OMNI_ASK_HISTORY_MAX_TOKENS: int = 12_000
OMNI_ASK_OUTPUT_MAX_TOKENS: int | None = None

_MACRO_MAX_DEPTH: int = 3
_MACRO_MAX_ITERS: int = 64
_MACRO_MAX_RESULTS: int = 32

_NO_DIAGRAM_CONTENT_MSG: str = "当前论文暂无可供生成可视化的正文内容"
_DIAGRAM_VISUAL_PROMPT = """为这篇论文设计一张可操作的科研插图。以 Nature 和 Distill.pub 的研究插图为标准：图形先讲清机制，文字只用来点明读图结论。

只允许一个横向 SVG。viewBox 从 viewBox="0 0 640 320" 到 viewBox="0 0 680 380"，宽度 640–680、高度 320–380，宽高比必须为 1.6:1–2.0:1。禁止纵向 viewBox（height > width）、纵向堆叠多个 SVG 或用 Canvas 代替。多种机制视角用紧凑模式标签在同一 SVG 内切换，保持画布尺寸不变。必须使用以下样式。
svg { display: block; width: 100%; max-width: 680px; max-height: 380px; height: auto; margin: 0 auto; }
图形和底栏在 380–560px 宽的侧栏内应一眼看全，无需纵向滚动。在 320px 窄栏至 960px 弹窗内均应可读，不重叠、不裁切、不横向滚动。

至少 70% 的可视区域用于实际图形，不计空白画布、控件、标题或文字区。根据论文证据绘制数据流、逐步流水线、消融或扩展性曲线。可点击高亮相关路径或悬停查看数值。为实验图标明单位和基线。没有数据就画机制，禁止编造数字。禁止用矩形文字卡片网格或列表代替图解。

结构框用 var(--border-strong)，线宽 0.75–0.9px，圆角 rx="4"，用不透明度 6–9%（fill-opacity 0.06–0.09）的主题色填充。数据路径用 1.2–1.35px 的平滑三次贝塞尔曲线，配开口 V 形小箭头（markerWidth="5"）。活跃路径用 1.6px 和 var(--accent)。节点标签用 11–12px 的 var(--font-sans)，常规或中等字重，限 2–8 个汉字或 1–3 个短英文词。数字与索引标注用 10–10.5px 的 var(--font-mono) 和 font-variant-numeric: tabular-nums。禁止 >= 14px 的 SVG 文字和线宽 >= 1.8px 的粗结构框。

带 CSS 类的图形必须用内联 SVG 元素直接绘制，使 PaperFlow 主题样式应用到每个节点。禁止用 <use> 引用 <defs> 中带 CSS 类的图形。所有连接线和曲线的 <path> 必须明确设置 fill="none"，每条有向连线单独写一个 <path> 并加 marker-end（禁止把多段 M 子路径合并进同一带 marker-end 的 <path>）。图标、箭头和曲线不得穿越节点框或碰到文字，只在框的边缘连接，文字四周至少留出 6px 净空且左右距所属方框边界至少留 8px，禁止任何文字溢出边框。

在 SVG 下方放一个 34px 高的单行栏。模式切换胶囊、一句不超过 36 个字符的解释（可含有依据的关键数字）及可选的「§section」跳转胶囊共享此栏。底色透明或极淡，上沿用 border-top: 1px solid var(--border-subtle)，变量缺失时用 var(--border-subtle, var(--border))。模式胶囊用 999px 圆角，选中态用 var(--accent-soft) 底和 var(--accent) 字色，仅保留一个键盘焦点轮廓。窄栏优先保留控件，对解释使用单行省略号。禁止顶部栏及 sticky/fixed 定位。宿主解读已提供图注，iframe 内省略 <h1>、<h2>、多行副标题、长段落、论文标题及摘要。

沿用 PaperFlow 的浅色画布 #FDFCF9 和深色画布 #191918。下列色号只供理解，样式中的颜色和字体仅从 PaperFlow 变量取值。
- 画布和表面用 var(--bg-canvas, var(--bg))、var(--bg-surface, var(--surface))、var(--bg-sheet, var(--surface)) 与 var(--border)。
- 文字用 var(--ink, var(--text)) 和 var(--ink-muted, var(--muted))。
- 强调用 var(--accent)（朱砂 #B35442 / #CC8370）和 var(--accent-soft)。方法用 var(--sem-method)（蓝 #3A667A / #7DA8C0），结果用 var(--sem-result)（绿 #386E58 / #6EAD92），局限用 var(--sem-limit)（赭金 #9E6E32 / #CFA366）。

只输出合法 JSON：{"title":"简短中文标题","summary":"一到两句阅读提示","visual_kind":"interactive_html","visual_html":"HTML 片段","nodes":[{"id":"唯一标识","label":"模块名","description":"技术解释","section_title":"原文章节标题或编号"}]}。
visual_html 必须是自包含片段：<style>...</style><div class="pf-vis">...</div><script>...</script>。
只使用内联 SVG、HTML、CSS 和原生 JavaScript。不得使用外部 URL（http://、https://、//）、CDN、外部资源、fetch、XMLHttpRequest、WebSocket、EventSource、eval、Function、window.open、cookie、localStorage；不得使用 iframe、object、embed、meta、base、form、link 或内联 on* 事件属性。用 addEventListener 绑定交互，script 和 style 不得放在 SVG 内部。
跳转胶囊用 window.parent.postMessage({ type: "pf-jump-section", section_title: sectionTitle, section: sectionTitle }, "*")，两个字段填同一个真实的原文章节标题或编号。不要读取父窗口；无法定位时不发送。
可选提供不含链接、样式指令或 HTML 的 mermaid_code 作为兼容显示，例如 flowchart TD。"""

_DIAGRAM_MERMAID_FALLBACK_PROMPT = """交互图未能通过校验。请基于论文输出合法 JSON，仅包含 title、summary、mermaid_code、nodes。
用简洁的 Mermaid（如 flowchart TD）表达有据可查的核心机制。不要写 HTML、JavaScript、外部链接、样式指令或 click。
nodes 中每项包含 id、label、description、section_title，可选填资料中实际存在的 block_id。"""

_VISUAL_MAX_CHARS = 100_000
_VISUAL_TAGS = frozenset({
    "div", "span", "p", "h1", "h2", "h3", "h4", "header", "section", "article", "footer",
    "strong", "em", "small", "sub", "sup", "code", "pre", "br", "ul", "ol", "li", "dl", "dt", "dd",
    "details", "summary", "figure", "figcaption", "table", "caption", "thead", "tbody", "tfoot",
    "tr", "th", "td", "a", "button", "label", "input", "select", "option", "output", "canvas",
    "style", "script", "svg", "g", "defs", "symbol", "use", "title", "desc", "path", "circle",
    "ellipse", "rect", "line", "polyline", "polygon", "text", "tspan", "marker", "lineargradient",
    "radialgradient", "stop", "clippath", "mask", "pattern", "filter", "fedropshadow",
    "fegaussianblur", "feoffset", "femerge", "femergenode", "fecolormatrix",
})
_VISUAL_BLOCKED_ATTRS = frozenset({
    "src", "srcset", "srcdoc", "action", "formaction", "background", "poster", "ping",
    "target", "download", "attributionsrc", "xml:base", "http-equiv",
})
_VISUAL_CSS_ATTRS = frozenset({
    "style", "fill", "stroke", "filter", "clip-path", "mask", "cursor", "marker",
    "marker-start", "marker-mid", "marker-end",
})
_VISUAL_LOCAL_REF_RE = re.compile(r"#[A-Za-z0-9_.:-]+")
_VISUAL_CSS_URL_RE = re.compile(r"\burl\s*\(([^)]*)\)", re.IGNORECASE)
_VISUAL_UNSAFE_CSS_RE = re.compile(
    r"@(?:import|font-face)\b|(?:image-set|src|expression)\s*\(|https?://|['\"]\s*//",
    re.IGNORECASE,
)
_VISUAL_UNSAFE_SCRIPT_RE = re.compile(
    r"(?<![.\w$])(?:fetch|eval|Function|import)\s*\("
    r"|(?<![.\w$])open\s*\((?![^()]*\)\s*\{)"
    r"|\b(?:XMLHttpRequest|WebSocket|EventSource|sendBeacon)\s*\("
    r"|\bnew\s+(?:Function|RTCPeerConnection)\b|\bRTCPeerConnection\s*\("
    r"|\b(?:window|self|globalThis)\s*(?:\??\.\s*(?:open|location|fetch|eval|Function)\b"
    r"|\[\s*['\"](?:open|location|fetch|eval|Function|parent|top|opener)['\"]\s*\])"
    r"|\bdocument\s*(?:\??\.\s*(?:location|cookie)\b|\[\s*['\"](?:location|cookie)['\"]\s*\])"
    r"|\blocation\s*(?:\??\.\s*(?:href|assign|replace)\b|\[\s*['\"](?:href|assign|replace)['\"]\s*\])"
    r"|\blocation\s*=(?!=)|\b(?:top|parent)\s*\??\.\s*(?:location|document)\b"
    r"|\bwindow\s*\??\.\s*(?:top|opener)\b"
    r"|\bwindow\s*\??\.\s*parent\b(?!\s*(?:&&|\??\.\s*postMessage\s*\())"
    r"|\blocalStorage\s*[.\[]|\b(?:sessionStorage|indexedDB)\b"
)
_VISUAL_SCRIPT_URL_RE = re.compile(
    r"(?:\b(?:src|href)\s*=|\burl\s*\(|@import\s+"
    r"|\bsetAttribute\s*\(\s*['\"](?:src|href|xlink:href)['\"]\s*,)\s*['\"`]\s*(?:[a-z][a-z0-9+.-]*:)?//",
    re.IGNORECASE,
)



_VISUAL_CSS_ESCAPE_RE = re.compile(r"\\(?:([0-9a-f]{1,6})(?:\r\n|[ \t\r\n\f])?|(\r\n|[\r\n\f])|(.))", re.IGNORECASE)
_VISUAL_CSS_STRING_OR_COMMENT_RE = re.compile(
    r"""(?P<str>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|(?P<comment>/\*.*?\*/)""",
    re.DOTALL,
)


def _strip_visual_css_comments(css: str) -> str:
    return _VISUAL_CSS_STRING_OR_COMMENT_RE.sub(lambda m: m.group("str") or "", css)


def _unescape_visual_css(match: re.Match[str]) -> str:
    if hex_value := match[1]:
        value = int(hex_value, 16)
        if 0 < value <= 0x10FFFF and not (0xD800 <= value <= 0xDFFF):
            return chr(value)
        return "\ufffd"
    return match[3] or ""


def _validate_interactive_visual_html(html: str, *, require_graphic: bool = False) -> str | None:
    """Check the offline fragment contract. Consumers must still sandbox generated scripts."""
    def reject(reason: str) -> None:
        logger.debug("Interactive visual rejected: %s", reason)

    fragment = html.strip()
    if not fragment or len(fragment) > _VISUAL_MAX_CHARS or "\0" in fragment:
        return reject("invalid size or NUL")
    try:
        soup = BeautifulSoup(fragment, "html.parser")
    except ParserRejectedMarkup:
        return reject("invalid HTML")
    # The parser can discard a trailing unclosed script or style without raising.
    for raw_tag in ("script", "style"):
        starts = re.findall(rf"<{raw_tag}(?=[\s/>])", fragment, re.IGNORECASE)
        ends = re.findall(rf"</{raw_tag}\s*>", fragment, re.IGNORECASE)
        if len(starts) != len(ends) or len(starts) != len(soup.find_all(raw_tag)):
            return reject("unbalanced script/style")
    tags = soup.find_all(True)
    if not any(tag.name not in {"style", "script"} for tag in tags):
        return reject("empty fragment")
    if require_graphic:
        selector = "canvas, svg :is(path, line, polyline, polygon, rect, circle, ellipse, use)"
        if not (soup.select_one(selector) or (soup.find("svg") and soup.find("script"))):
            return reject("missing canvas or SVG geometry")

    def _safe_css(css: str) -> bool:
        stripped = _strip_visual_css_comments(css)
        unescaped = _VISUAL_CSS_ESCAPE_RE.sub(_unescape_visual_css, stripped)
        for candidate in (stripped, unescaped):
            if _VISUAL_UNSAFE_CSS_RE.search(candidate):
                return False
            if not all(
                _VISUAL_LOCAL_REF_RE.fullmatch(url.strip().strip("'\""))
                for url in _VISUAL_CSS_URL_RE.findall(candidate)
            ):
                return False
        return True

    for tag in tags:
        if tag.name not in _VISUAL_TAGS:
            return reject("disallowed element")
        # SVG foreign content does not use HTML's script/style raw-text rules.
        if tag.name in {"script", "style"} and tag.find_parent("svg") is not None:
            return reject("script/style inside SVG")
        if tag.name == "script":
            if set(tag.attrs) - {"type"} or (tag.get("type") or "").strip().lower() not in {
                "", "text/javascript", "application/javascript"
            }:
                return reject("unsupported script attributes")
            if not tag.string or (
                _VISUAL_UNSAFE_SCRIPT_RE.search(tag.string) or _VISUAL_SCRIPT_URL_RE.search(tag.string)
            ):
                return reject("script failed offline validation")
        elif (tag.name == "style" and not _safe_css(tag.string or "")) or (
            tag.name == "input"
            and (tag.get("type") or "").strip().lower() not in {"range", "checkbox", "radio"}
        ):
            return reject("invalid CSS or input type")

        for attr, raw in tag.attrs.items():
            value = " ".join(raw) if isinstance(raw, list) else str(raw)
            if attr.startswith("on") or attr in _VISUAL_BLOCKED_ATTRS:
                return reject("disallowed attribute")
            if attr in {"href", "xlink:href"} and not _VISUAL_LOCAL_REF_RE.fullmatch(value.strip()):
                return reject("non-local link")
            if (attr in _VISUAL_CSS_ATTRS or _VISUAL_CSS_URL_RE.search(value)) and not _safe_css(value):
                return reject("unsafe CSS attribute")
    return fragment
_EMPTY_LIBRARY_MSG: str = "论文库里还没有论文，先添加几篇论文即可跨库提问。"

_FOCUS_CATEGORY_ALIASES: dict[str, FocusCategory] = {
    "core_innovation": "core_innovation",
    "innovation": "core_innovation",
    "contribution": "core_innovation",
    "novelty": "core_innovation",
    "key_method": "key_method",
    "method": "key_method",
    "architecture": "key_method",
    "algorithm": "key_method",
    "key_result": "key_result",
    "result": "key_result",
    "results": "key_result",
    "experiment": "key_result",
    "ablation": "key_result",
    "limitation": "limitation",
    "limitations": "limitation",
    "weakness": "limitation",
    "caveat": "limitation",
}

_METHOD_SECTION_KEYWORDS: tuple[str, ...] = (
    "method",
    "approach",
    "architecture",
    "framework",
    "system",
    "design",
    "model",
    "algorithm",
    "pipeline",
    "overview",
    "formulation",
    "training",
    "inference",
    "serving",
    "mechanism",
    "module",
    "implementation",
    "preliminar",
    "方法",
    "架构",
    "框架",
    "系统",
    "设计",
    "模型",
    "算法",
    "机制",
    "实现",
)

_MACRO_CMD_RE = re.compile(r"\\([A-Za-z]+)")
_CJK_RUN_RE = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]+")
_EN_TERM_RE = re.compile(r"[A-Za-z][A-Za-z0-9_./+-]{1,31}")
_PH_TAG_RE = re.compile(r"<ph\s+id=[\"'][^\"']+[\"']\s*/?>")

_EN_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "what",
        "how",
        "why",
        "when",
        "where",
        "which",
        "does",
        "are",
        "is",
        "in",
        "of",
        "to",
        "on",
        "by",
        "at",
        "as",
        "or",
        "be",
        "an",
        "can",
        "all",
        "any",
        "its",
        "our",
        "their",
        "these",
        "those",
        "have",
        "has",
        "had",
        "not",
        "but",
        "about",
        "between",
        "across",
        "paper",
        "papers",
        "library",
        "compare",
        "explain",
        "summary",
        "summarize",
        "different",
        "difference",
    }
)

_CJK_SPLIT_STOPWORDS: tuple[str, ...] = (
    "为什么",
    "怎么样",
    "有哪些",
    "有什么",
    "有没有",
    "分别是",
    "论文库",
    "论文中",
    "这篇",
    "这些",
    "哪些",
    "什么",
    "如何",
    "怎么",
    "请问",
    "一下",
    "关于",
    "以及",
    "是否",
    "可以",
    "能够",
    "对比",
    "比较",
    "区别",
    "差异",
    "总结",
    "概括",
    "介绍",
    "分析",
    "解释",
    "论文",
    "文章",
    "目前",
    "当前",
    "里面",
    "其中",
    "通过",
    "基于",
    "使用",
    "采用",
    "用于",
    "进行",
    "存在",
    "主要",
    "的",
    "了",
    "在",
    "是",
    "和",
    "与",
    "及",
    "或",
    "把",
    "被",
    "让",
    "对",
    "为",
    "里",
    "这",
    "那",
    "哪",
    "么",
    "吗",
    "呢",
    "啊",
    "都",
    "也",
    "就",
    "很",
    "更",
    "最",
    "向",
    "从",
    "到",
)

_CJK_SPLIT_RE = re.compile(
    "|".join(re.escape(w) for w in sorted(_CJK_SPLIT_STOPWORDS, key=len, reverse=True))
)

_DEICTIC_CURRENT_RE = re.compile(
    r"(这篇|当前论文|本文|当前文章|this\s+paper|current\s+paper)",
    re.IGNORECASE,
)

# XML protocol tag sets & tolerant extraction patterns
_INLINE_PROTOCOL_TAGS: tuple[str, ...] = (
    "key_takeaway",
    "symbols",
    "item",
    "answer",
    "followups",
    "q",
)
_QUESTIONS_PROTOCOL_TAGS: tuple[str, ...] = ("questions", "q")
_FOCUS_PROTOCOL_TAGS: tuple[str, ...] = ("focus", "item")
_DIAGRAM_PROTOCOL_TAGS: tuple[str, ...] = (
    "title",
    "summary",
    "mermaid",
    "nodes",
    "node",
)
_OMNI_PROTOCOL_TAGS: tuple[str, ...] = (
    "answer",
    "citations",
    "cite",
    "followups",
    "q",
)

_XML_SYMBOL_RE = re.compile(
    r"<item\s+symbol=[\"']([^\"']+)[\"']\s*>"
    r"(?:((?:(?!<item\b).)*?)</item(?![A-Za-z0-9_-])[ \t]*>?"
    r"|([^\n]*?)(?=<item\b|</(?:symbols|item)(?![A-Za-z0-9_-])|<(?:answer|followups|key_takeaway)(?![A-Za-z0-9_-])|\n|$))",
    re.DOTALL | re.IGNORECASE,
)
_XML_FOCUS_ITEM_RE = re.compile(
    r"<item\s+([^>\n]+)>"
    r"(?:((?:(?!<item\b).)*?)</item(?![A-Za-z0-9_-])[ \t]*>?"
    r"|(.*?)(?=<item\b|</(?:focus|item)(?![A-Za-z0-9_-])|$))",
    re.DOTALL | re.IGNORECASE,
)
_XML_NODE_RE = re.compile(
    r"<node\s+([^>\n]+)>"
    r"(?:((?:(?!<node\b).)*?)</node(?![A-Za-z0-9_-])[ \t]*>?"
    r"|(.*?)(?=<node\b|</(?:nodes|node)(?![A-Za-z0-9_-])|$))",
    re.DOTALL | re.IGNORECASE,
)
_XML_CITE_RE = re.compile(
    r"<cite\s+([^>\n]+)>"
    r"(?:((?:(?!<cite\b).)*?)</cite(?![A-Za-z0-9_-])[ \t]*>?"
    r"|(.*?)(?=<cite\b|</(?:citations|cite)(?![A-Za-z0-9_-])|<(?:followups|answer)(?![A-Za-z0-9_-])|$))",
    re.DOTALL | re.IGNORECASE,
)

# Mermaid security & syntax sanitization patterns
_FENCE_EXTRACT_RE = re.compile(r"```(?:mermaid)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_MERMAID_INIT_DIRECTIVE_RE = re.compile(r"%%\{.*?\}%%", re.DOTALL)
_MERMAID_UNCLOSED_INIT_RE = re.compile(r"%%\{[^\n]*")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_HTML_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_HTML_DANGEROUS_BLOCK_RE = re.compile(
    r"<(script|style|iframe|svg|object|embed|foreignobject)\b[^>]*>.*?</\1\s*>",
    re.DOTALL | re.IGNORECASE,
)
_HTML_ENTITY_DANGEROUS_RE = re.compile(
    r"&lt;\s*/?\s*(?:script|style|iframe|svg|img|object|embed|foreignobject|a)\b[^&]*&gt;",
    re.IGNORECASE,
)
# Known multi-letter HTML/SVG tag names (never collides with math like `a<b and c>d`)
_HTML_NAMED_TAG_RE = re.compile(
    r"</?(?:script|style|iframe|svg|img|object|embed|foreignobject|body|head|html|"
    r"input|form|button|textarea|select|link|meta|base|marquee|details|summary|"
    r"video|audio|source|canvas|animate|set|use|template|noscript|frame|frameset|"
    r"applet|div|span|table|tr|td|th|ul|ol|li|pre|code|font|br|hr|h[1-6]|strong|"
    r"em|sub|sup|small|blockquote|section|article|header|footer|nav|main|label)\b[^>]*>",
    re.IGNORECASE,
)
# Exact closing tags or attribute-less tags like `<b>`, `</b>`, `<a>`, `<foo/>`
_HTML_SIMPLE_TAG_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9-]*\s*/?>")
# Any tag carrying an `attr=val` pair like `<a href=...>`, `<b onclick=alert(1)>`
_HTML_ATTR_TAG_RE = re.compile(
    r"<[a-zA-Z][a-zA-Z0-9-]*(?:\s+[^<>]*?=\s*(?:\"[^\"]*\"|'[^']*'|[^\s\"'=<>`]+))[^<>]*>"
)
_HTML_UNCLOSED_DANGEROUS_RE = re.compile(
    r"<(?:script|style|iframe|svg|img|object|embed|foreignobject|body|input|form|"
    r"link|meta|a|div|span|details|marquee)\b[^\n]*",
    re.IGNORECASE,
)
_JS_SCHEME_RE = re.compile(
    r"(?:j\s*a\s*v\s*a\s*s\s*c\s*r\s*i\s*p\s*t|v\s*b\s*s\s*c\s*r\s*i\s*p\s*t)\s*:",
    re.IGNORECASE,
)
_EXTERNAL_URL_RE = re.compile(r"https?://[^\s\"'\]\)\};]+", re.IGNORECASE)
_DATA_URI_RE = re.compile(r"\bdata\s*:[^\s\"'\]\)\};]*", re.IGNORECASE)
_MERMAID_NATIVE_MEDIA_STMT_RE = re.compile(
    r"@\{[^}]*(?:\bimg\b|\bicon\b|https?:|\bdata\s*:)",
    re.IGNORECASE,
)
_MERMAID_NATIVE_BLOCK_RE = re.compile(r"@\{[^}]*\}", re.DOTALL)
_INLINE_MEDIA_KEY_RE = re.compile(
    r"\b(?:img|icon)\s*:\s*(?:\"[^\"]*\"|'[^']*'|[^\s\"'\]\)\},;]*)",
    re.IGNORECASE,
)
_EVENT_HANDLER_RE = re.compile(
    r"\bon[a-z]{2,20}\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s\]\)\"'>]+)",
    re.IGNORECASE,
)
_INLINE_HREF_ATTR_RE = re.compile(
    r"\bhref\s*(?:=\s*(?:\"[^\"]*\"|'[^']*'|[^\s\]\)\"'>]+)|(?:\"[^\"]*\"|'[^']*'))",
    re.IGNORECASE,
)
_BARE_HREF_RE = re.compile(r"\bhref\b", re.IGNORECASE)
_FORBIDDEN_MERMAID_DIRECTIVE_RE = re.compile(
    r"^(?:click|href|style|classDef|linkStyle)\b",
    re.IGNORECASE,
)
_MERMAID_HEADER_RE = re.compile(
    r"^(flowchart|graph)(?:\s+([A-Za-z]{2}))?(?:\s+(.*))?$",
    re.IGNORECASE,
)
_NODE_ID_RE = re.compile(r"[A-Za-z0-9_]+(?:-[A-Za-z0-9_]+)*")
_MERMAID_SPECIAL_LABEL_CHARS_RE = re.compile(r"[()\[\]{}:;/,+*=?&^%$@|<>~'\"\\]")
_MERMAID_STRUCTURE_HINT_RE = re.compile(
    r"(-->|---|-\.->|==>|<\-\->|subgraph\b|[A-Za-z_][A-Za-z0-9_-]*\s*[\[\(\{])"
)

_ALLOWED_MERMAID_DIRECTIONS: frozenset[str] = frozenset({"TD", "TB", "LR", "RL", "BT"})
_ALLOWED_MERMAID_HEADERS: frozenset[str] = frozenset(
    {
        f"{kind} {direction}"
        for kind in ("flowchart", "graph")
        for direction in _ALLOWED_MERMAID_DIRECTIONS
    }
)
_MERMAID_TWO_CHAR_SHAPES: tuple[tuple[str, str], ...] = (
    ("([", "])"),
    ("[[", "]]"),
    ("[(", ")]"),
    ("((", "))"),
    ("{{", "}}"),
)
_MERMAID_ONE_CHAR_SHAPES: dict[str, str] = {
    "[": "]",
    "(": ")",
    "{": "}",
}


# ---------------------------------------------------------------------------
# Atomic Disk Persistence Helpers
# ---------------------------------------------------------------------------


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Persist JSON atomically via temp file + os.replace with owner-only permissions."""
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    raw = json.dumps(payload, ensure_ascii=False, indent=2)
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(raw)
            fh.flush()
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    os.replace(tmp_path, path)
    os.chmod(path, 0o600)


def _read_json_file(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Ignoring corrupt cache file %s: %s", path, exc)
        return None
    return parsed if isinstance(parsed, dict) else None


# ---------------------------------------------------------------------------
# HTML Stripping Helpers (protocol XML/JSON helpers live in `backend/llm_protocol.py`)
# ---------------------------------------------------------------------------


def _strip_html_tags(text: str) -> str:
    """Strip HTML tags cleanly while preserving math comparisons like `a<b and c>d` and `<-->`."""
    cleaned = _HTML_COMMENT_RE.sub("", text)
    cleaned = _HTML_BR_RE.sub(" ", cleaned)
    cleaned = _HTML_DANGEROUS_BLOCK_RE.sub("", cleaned)
    cleaned = _HTML_ENTITY_DANGEROUS_RE.sub("", cleaned)
    cleaned = _HTML_NAMED_TAG_RE.sub("", cleaned)
    cleaned = _HTML_ATTR_TAG_RE.sub("", cleaned)
    cleaned = _HTML_SIMPLE_TAG_RE.sub("", cleaned)
    cleaned = _HTML_UNCLOSED_DANGEROUS_RE.sub("", cleaned)
    return cleaned


def _strip_html_plain(text: str) -> str:
    return re.sub(r"\s+", " ", _strip_html_tags(text)).strip()


# ---------------------------------------------------------------------------
# Query Term Extraction for ⌘K Omni-Ask
# ---------------------------------------------------------------------------


def extract_library_query_terms(question: str, *, max_terms: int = 10) -> list[str]:
    """Extract high-signal English terms and 2-4 char CJK phrases for cross-library search."""
    cleaned = re.sub(r"[?？!！,，。.:：;；()（）\[\]{}\"'`<>《》【】]+", " ", question).strip()
    if not cleaned:
        return []

    terms: list[str] = []
    seen: set[str] = set()

    def _add(term: str) -> None:
        t = term.strip()
        if not t or len(t) < 2:
            return
        low = t.lower()
        if low in _EN_STOPWORDS or low in seen:
            return
        seen.add(low)
        terms.append(t)

    # 1. English multi-word technical phrases (e.g. "KV Cache", "Sparse Attention")
    en_tokens = [m.group(0) for m in _EN_TERM_RE.finditer(cleaned)]
    filtered_en = [t for t in en_tokens if t.lower() not in _EN_STOPWORDS and len(t) >= 2]
    for idx in range(len(filtered_en) - 1):
        first, second = filtered_en[idx], filtered_en[idx + 1]
        if f"{first} {second}" in cleaned and (
            first[0].isupper() or second[0].isupper() or len(first) <= 4
        ):
            _add(f"{first} {second}")
    for tok in sorted(filtered_en, key=len, reverse=True):
        _add(tok)

    # 2. CJK 2-4 char phrases extracted round-robin across all segments so no concept is starved
    segment_candidates: list[list[str]] = []
    for run in _CJK_RUN_RE.findall(cleaned):
        for seg in _CJK_SPLIT_RE.split(run):
            seg = seg.strip()
            if len(seg) < 2:
                continue
            if len(seg) <= 4:
                segment_candidates.append([seg])
            else:
                cands: list[str] = [seg[:4], seg[-3:]]
                for pos in range(1, len(seg) - 2, 2):
                    cands.append(seg[pos : pos + 3])
                cands.append(seg[:2])
                cands.append(seg[-2:])
                segment_candidates.append(cands)

    max_depth = max((len(c) for c in segment_candidates), default=0)
    for depth in range(max_depth):
        for cands in segment_candidates:
            if depth < len(cands):
                _add(cands[depth])

    # 3. Include short cleaned query itself if concise
    if len(cleaned) <= 24:
        _add(cleaned)

    return terms[:max_terms]


# ---------------------------------------------------------------------------
# Security-Hardened Mermaid Sanitizer & Auto-Quoter
# ---------------------------------------------------------------------------


def _split_mermaid_statements(line: str) -> list[str]:
    """Split semicolon-separated statements only outside quotes and shape delimiters."""
    stmts: list[str] = []
    buf: list[str] = []
    in_quote = False
    depth = 0
    for ch in line:
        if ch == '"':
            in_quote = not in_quote
            buf.append(ch)
            continue
        if not in_quote:
            if ch in "[({":
                depth += 1
            elif ch in "])}":
                depth = max(0, depth - 1)
            elif ch == ";" and depth == 0:
                piece = "".join(buf).strip()
                if piece:
                    stmts.append(piece)
                buf = []
                continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        stmts.append(tail)
    return stmts


def _sanitize_label_text(inner: str) -> str:
    text = inner.strip()
    text = text.replace('"', "'")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _format_node_label(opener: str, closer: str, inner: str) -> str:
    raw = inner.strip()
    if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
        core = _sanitize_label_text(raw[1:-1])
        return f'{opener}"{core}"{closer}'
    if _MERMAID_SPECIAL_LABEL_CHARS_RE.search(raw):
        core = _sanitize_label_text(raw)
        return f'{opener}"{core}"{closer}'
    return f"{opener}{raw}{closer}"


def _find_two_char_shape_end(line: str, start: int, opener: str, closer: str) -> int | None:
    """Find matching closer index for 2-char Mermaid node shapes with balanced nesting."""
    n = len(line)
    k = start + 2
    if k >= n:
        return None

    # Already-quoted fast path (falls through to balanced scan if inner quotes are malformed)
    if line[k] == '"':
        q = k + 1
        while q < n and line[q] != '"':
            q += 1
        if q < n and line[q] == '"':
            q += 1
            while q < n and line[q].isspace():
                q += 1
            if line[q : q + 2] == closer:
                return q

    b_depth = opener.count("[")
    p_depth = opener.count("(")
    c_depth = opener.count("{")
    init_b, init_p, init_c = b_depth, p_depth, c_depth
    in_quote = False

    while k < n:
        ch = line[k]
        if ch == '"':
            in_quote = not in_quote
            k += 1
            continue
        if not in_quote:
            if (
                line[k : k + 2] == closer
                and b_depth == init_b
                and p_depth == init_p
                and c_depth == init_c
            ):
                return k
            if ch == "[":
                b_depth += 1
            elif ch == "]":
                b_depth = max(0, b_depth - 1)
            elif ch == "(":
                p_depth += 1
            elif ch == ")":
                p_depth = max(0, p_depth - 1)
            elif ch == "{":
                c_depth += 1
            elif ch == "}":
                c_depth = max(0, c_depth - 1)
        k += 1
    return None


def _find_one_char_shape_end(line: str, start: int, opener: str, closer: str) -> int | None:
    """Find matching closer index for 1-char Mermaid node shapes (`[...]`, `(...)`, `{...}`)."""
    n = len(line)
    k = start + 1
    if k >= n:
        return None

    if line[k] == '"':
        q = k + 1
        while q < n and line[q] != '"':
            q += 1
        if q < n and line[q] == '"':
            q += 1
            while q < n and line[q].isspace():
                q += 1
            if q < n and line[q] == closer:
                return q

    depth = 1
    in_quote = False
    while k < n:
        ch = line[k]
        if ch == '"':
            in_quote = not in_quote
            k += 1
            continue
        if not in_quote:
            if ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    return k
        k += 1
    return None


def _auto_quote_mermaid_line(line: str) -> str:
    """Auto-quote unquoted Mermaid node, subgraph, and edge labels containing special chars."""
    stripped = line.strip()
    if not stripped:
        return ""
    if stripped == "end" or re.match(r"^direction\b", stripped, re.IGNORECASE):
        return stripped

    # Subgraph handling: `subgraph ID [Title (x)]` or `subgraph Title (x)`
    sg_bracket = re.match(
        r"^subgraph\s+([A-Za-z_][A-Za-z0-9_-]*)\s*\[(.+)\]\s*$",
        stripped,
        re.IGNORECASE,
    )
    if sg_bracket:
        sg_id, sg_label = sg_bracket.group(1), sg_bracket.group(2)
        return f"subgraph {sg_id} {_format_node_label('[', ']', sg_label)}"

    sg_plain = re.match(r"^subgraph\s+(.+)$", stripped, re.IGNORECASE)
    if sg_plain:
        rest = sg_plain.group(1).strip()
        if not (rest.startswith('"') and rest.endswith('"')) and _MERMAID_SPECIAL_LABEL_CHARS_RE.search(rest):
            return f'subgraph "{_sanitize_label_text(rest)}"'
        return f"subgraph {rest}"

    out: list[str] = []
    i = 0
    n = len(stripped)

    while i < n:
        ch = stripped[i]

        # Preserve quoted strings verbatim
        if ch == '"':
            end_q = stripped.find('"', i + 1)
            if end_q != -1:
                out.append(stripped[i : end_q + 1])
                i = end_q + 1
                continue

        # Edge label `|...|`
        if ch == "|":
            end_bar = stripped.find("|", i + 1)
            if end_bar != -1:
                raw_edge = stripped[i + 1 : end_bar].strip()
                if (
                    raw_edge
                    and not (raw_edge.startswith('"') and raw_edge.endswith('"'))
                    and _MERMAID_SPECIAL_LABEL_CHARS_RE.search(raw_edge)
                ):
                    out.append(f'|"{_sanitize_label_text(raw_edge)}"|')
                else:
                    out.append(stripped[i : end_bar + 1])
                i = end_bar + 1
                continue

        # Node ID followed immediately by a shape opener
        prev_continues_id = (
            i > 0
            and (
                stripped[i - 1].isalnum()
                or stripped[i - 1] == "_"
                or (
                    stripped[i - 1] == "-"
                    and i >= 2
                    and (stripped[i - 2].isalnum() or stripped[i - 2] == "_")
                )
            )
        )
        if (ch.isalnum() or ch == "_") and not prev_continues_id:
            m = _NODE_ID_RE.match(stripped, i)
            if m:
                node_id = m.group(0)
                j = m.end()
                matched_shape = False

                if j + 1 < n:
                    two = stripped[j : j + 2]
                    for opener, closer in _MERMAID_TWO_CHAR_SHAPES:
                        if two == opener:
                            end_pos = _find_two_char_shape_end(stripped, j, opener, closer)
                            if end_pos is not None:
                                inner = stripped[j + 2 : end_pos]
                                out.append(node_id + _format_node_label(opener, closer, inner))
                                i = end_pos + 2
                                matched_shape = True
                            break

                if not matched_shape and j < n and stripped[j] in _MERMAID_ONE_CHAR_SHAPES:
                    opener = stripped[j]
                    closer = _MERMAID_ONE_CHAR_SHAPES[opener]
                    end_pos = _find_one_char_shape_end(stripped, j, opener, closer)
                    if end_pos is not None:
                        inner = stripped[j + 1 : end_pos]
                        out.append(node_id + _format_node_label(opener, closer, inner))
                        i = end_pos + 1
                        matched_shape = True

                if matched_shape:
                    continue

                out.append(node_id)
                i = j
                continue

        out.append(ch)
        i += 1

    return "".join(out)


def _normalize_mermaid_header(stmt: str) -> tuple[str | None, str]:
    """Normalize a flowchart/graph header preserving TD, TB, LR, RL, and BT orientations."""
    m = _MERMAID_HEADER_RE.match(stmt.strip())
    if not m:
        return None, ""
    kind = m.group(1).lower()
    raw_dir = (m.group(2) or "TD").upper()
    trailing = (m.group(3) or "").strip()

    if raw_dir in _ALLOWED_MERMAID_DIRECTIONS:
        norm_dir = raw_dir
    else:
        trailing = f"{raw_dir} {trailing}".strip()
        norm_dir = "TD"

    header = f"{kind} {norm_dir}"
    assert header in _ALLOWED_MERMAID_HEADERS
    return header, trailing


def sanitize_mermaid_code(raw: str) -> str:
    """Strictly sanitize Mermaid flowchart code against XSS, external requests, and syntax errors.

    Guarantees:
    - Strips markdown fences, `%%{...}%%`, `click`, `href`, `style`/`classDef`/`linkStyle`,
      native media nodes (`@{ img: ... }`, `img:`, `icon:`), external URLs (`http://`, `https://`,
      `data:`), `javascript:`/`vbscript:`, and HTML tags while preserving math (`a<b and c>d`)
      and Mermaid arrows (`-->`, `<-->`).
    - Preserves `TD`, `TB`, `LR`, `RL`, and `BT` orientations without flipping directions.
    - Auto-quotes unquoted node/subgraph/edge labels containing `()` / `[]` or other special chars.
    - Returns `""` if no valid diagram statements remain.
    """
    if not raw or not raw.strip():
        return ""

    text = raw.strip()

    # 1. Unwrap markdown code fence if present
    fence_match = _FENCE_EXTRACT_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()
    else:
        text = re.sub(r"^```(?:mermaid)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)

    # 2. Strip Mermaid init directives (single-line or multi-line) and normalize multiline @{...}
    text = _MERMAID_INIT_DIRECTIVE_RE.sub("", text)
    text = _MERMAID_UNCLOSED_INIT_RE.sub("", text)
    text = _MERMAID_NATIVE_BLOCK_RE.sub(
        lambda m: "@{" + " ".join(m.group(0)[2:-1].split()) + "}",
        text,
    )

    # 3. Strip HTML tags (preserving `a<b and c>d` & `<-->`), event handlers, and JS schemes
    text = _strip_html_tags(text)
    text = _JS_SCHEME_RE.sub("", text)
    text = _EVENT_HANDLER_RE.sub("", text)

    header: str | None = None
    body_lines: list[str] = []

    for raw_line in text.splitlines():
        raw_stripped = raw_line.strip()
        if not raw_stripped or raw_stripped.startswith("%%"):
            continue

        for stmt in _split_mermaid_statements(raw_stripped):
            if not stmt or stmt.startswith("%%"):
                continue

            # Drop click, href, and arbitrary CSS styling directives unconditionally
            if _FORBIDDEN_MERMAID_DIRECTIVE_RE.match(stmt):
                continue

            # Reject Mermaid v11 native image/icon/external media nodes completely
            if _MERMAID_NATIVE_MEDIA_STMT_RE.search(stmt):
                continue

            # Strip any remaining native `@{...}` shape blocks with media or inline external refs
            stmt = _MERMAID_NATIVE_BLOCK_RE.sub("", stmt)
            stmt = _EXTERNAL_URL_RE.sub("", stmt)
            stmt = _DATA_URI_RE.sub("", stmt)
            stmt = _INLINE_MEDIA_KEY_RE.sub("", stmt)
            stmt = _INLINE_HREF_ATTR_RE.sub("", stmt)
            stmt = _BARE_HREF_RE.sub("", stmt)
            stmt = _JS_SCHEME_RE.sub("", stmt)
            stmt = _strip_html_tags(stmt)
            stmt = stmt.strip()
            if not stmt:
                continue

            # Detect and normalize header line
            if header is None:
                norm_header, trailing = _normalize_mermaid_header(stmt)
                if norm_header is not None:
                    header = norm_header
                    body_lines.clear()
                    if trailing:
                        quoted_trailing = _auto_quote_mermaid_line(trailing)
                        if quoted_trailing:
                            body_lines.append("  " + quoted_trailing)
                    continue
            else:
                dup_header, _ = _normalize_mermaid_header(stmt)
                if dup_header is not None:
                    continue

            quoted = _auto_quote_mermaid_line(stmt)
            if quoted:
                body_lines.append("  " + quoted)

    if not body_lines:
        return ""

    if header is None:
        joined = "\n".join(body_lines)
        if not _MERMAID_STRUCTURE_HINT_RE.search(joined):
            return ""
        header = "flowchart TD"

    return "\n".join([header, *body_lines])


# ---------------------------------------------------------------------------
# AI-Native Service
# ---------------------------------------------------------------------------


class AINativeService:
    """Backend service powering PaperFlow's 4 AI-Native reading capabilities."""

    def __init__(
        self,
        db: Database,
        llm: Any,
        *,
        data_dir: Path | None = None,
    ) -> None:
        self.db = db
        self.llm = llm
        self.data_dir = (data_dir or DATA_DIR).resolve()
        self._focus_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._diagram_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

    # -----------------------------------------------------------------------
    # TeX Macro Helpers (bounded deque expansion)
    # -----------------------------------------------------------------------

    async def _load_tex_macros(self, paper: PaperDetail) -> dict[str, str]:
        macros: dict[str, str] = {}
        if paper.brief and paper.brief.tex_macros:
            macros.update(paper.brief.tex_macros)

        try:
            macro_file = get_paper_dir(paper.id, data_dir=self.data_dir) / "tex_macros.json"
            if macro_file.is_file():
                parsed = await asyncio.to_thread(_read_json_file, macro_file)
                if parsed:
                    for k, v in parsed.items():
                        if isinstance(k, str) and isinstance(v, str):
                            macros.setdefault(k, v)
        except Exception as exc:
            logger.debug("Failed to load tex_macros.json for %s: %s", paper.id, exc)

        if not macros and paper.tex_source_path:
            tex_path = Path(paper.tex_source_path)
            if tex_path.is_file():
                try:
                    from . import sources as sources_mod

                    ctx = await asyncio.to_thread(sources_mod.extract_tex_context, tex_path)
                    if ctx and ctx.macros:
                        macros.update(ctx.macros)
                except Exception as exc:
                    logger.debug("Optional tex macro extraction failed for %s: %s", paper.id, exc)

        return macros

    @staticmethod
    def _match_used_macros(latex: str, all_macros: dict[str, str]) -> dict[str, str]:
        if not latex or not all_macros:
            return {}
        used: dict[str, str] = {}
        pending: deque[tuple[str, int]] = deque(
            (cmd, 0) for cmd in _MACRO_CMD_RE.findall(latex)[:_MACRO_MAX_ITERS]
        )
        seen: set[str] = set()
        iterations = 0

        while pending and iterations < _MACRO_MAX_ITERS and len(used) < _MACRO_MAX_RESULTS:
            cmd, depth = pending.popleft()
            iterations += 1
            if cmd in seen:
                continue
            seen.add(cmd)
            slash_key = f"\\{cmd}"
            val = all_macros.get(slash_key) or all_macros.get(cmd)
            if val is not None:
                used[slash_key] = val
                if depth < _MACRO_MAX_DEPTH:
                    for nested in _MACRO_CMD_RE.findall(val)[:16]:
                        if nested not in seen and len(pending) < _MACRO_MAX_ITERS:
                            pending.append((nested, depth + 1))
        return used

    # -----------------------------------------------------------------------
    # 1. In-Situ Inline Explain & Zero-Prompt Contextual Question Chips
    # -----------------------------------------------------------------------

    async def _assemble_inline_context(
        self,
        paper: PaperDetail,
        *,
        block_id: str,
        selected_text: str | None = None,
        formula_latex: str | None = None,
        question: str | None = None,
        token_budget: int = INLINE_MAX_CONTEXT_TOKENS,
        history: str = "",
    ) -> tuple[str, PaperBlock, bool]:
        """Place the English dossier before history and the bilingual reading target."""
        window_blocks = await self.db.get_block_window(paper.id, block_id, radius=2)
        if not window_blocks:
            raise ResourceNotFound(f"Block not found: {block_id}")

        anchor_idx = next(
            (idx for idx, blk in enumerate(window_blocks) if blk.block_id == block_id),
            -1,
        )
        if anchor_idx < 0:
            raise ResourceNotFound(f"Block not found: {block_id}")
        anchor_blk = window_blocks[anchor_idx]

        neighbors = [blk for blk in window_blocks if blk.block_id != anchor_blk.block_id]
        included_ids = {blk.block_id for blk in window_blocks}
        dynamic_parts = [_format_reader_window(anchor_blk, neighbors, token_budget=token_budget)]

        if selected_text and selected_text.strip():
            excerpt = truncate_to_token_budget(selected_text.strip(), min(1_200, token_budget // 12))
            dynamic_parts.append(f"=== 用户划选文本 ===\n{excerpt}")

        math_sources: list[str] = []
        if formula_latex and formula_latex.strip():
            math_sources.append(formula_latex.strip())
        for ph in anchor_blk.placeholders:
            if ph.kind == "math":
                raw_math = (ph.latex or ph.summary or "").strip()
                if raw_math:
                    math_sources.append(raw_math)
        if selected_text and ("\\" in selected_text or "$" in selected_text):
            math_sources.append(selected_text)

        has_math = bool(math_sources)
        if formula_latex and formula_latex.strip():
            latex = truncate_to_token_budget(formula_latex.strip(), min(1_200, token_budget // 12))
            dynamic_parts.append(f"=== 目标公式 (LaTeX) ===\n$${latex}$$")

        if has_math:
            all_macros = await self._load_tex_macros(paper)
            used_macros = self._match_used_macros("\n".join(math_sources), all_macros)
            if used_macros:
                macro_lines = [f"- `{k}` := `{v}`" for k, v in list(used_macros.items())[:32]]
                dynamic_parts.append(truncate_to_token_budget(
                    "=== 论文 .tex 宏定义（真值参考）===\n" + "\n".join(macro_lines),
                    min(1_400, token_budget // 12),
                ))

        dynamic_tail = "\n\n".join(filter(None, dynamic_parts))
        static_budget = token_budget - estimate_tokens(dynamic_tail) - estimate_tokens(history) - 8
        header = _format_static_dossier(paper, static_budget)
        body_budget = max(0, static_budget - estimate_tokens(header) - 40)
        full_text, fits_full = "", False
        if body_budget:
            all_blocks = await self.db.list_blocks(paper.id)
            full_text, fits_full, _ = await asyncio.to_thread(
                assemble_full_paper_text, all_blocks, max_tokens=body_budget,
                anchor_block_id=None, bilingual=False,
            )

        retrieval = ""
        if not fits_full and body_budget > 120:
            query_seed = " ".join(
                part.strip()
                for part in (
                    question or "",
                    selected_text or "",
                    anchor_blk.section_title or "",
                    (anchor_blk.en_plain or anchor_blk.en_text)[:240],
                )
                if part and part.strip()
            )
            fts_block_ids: list[str] = []
            for q in extract_library_query_terms(query_seed, max_terms=5):
                if len(fts_block_ids) >= 3:
                    break
                try:
                    res = await self.db.search(q, paper_id=paper.id, limit=6)
                except Exception as exc:
                    logger.debug("Inline FTS5 query failed (%r): %s", q, exc)
                    continue
                for hit in res.hits:
                    if hit.block_id and hit.block_id not in included_ids and hit.block_id not in fts_block_ids:
                        fts_block_ids.append(hit.block_id)
                        if len(fts_block_ids) >= 3:
                            break

            if fts_block_ids:
                fts_blocks = await self.db.get_blocks_by_ids(paper.id, fts_block_ids)
                fts_sections = ["=== 论文中其他相关片段（Top-3 检索）==="]
                for blk in fts_blocks:
                    fts_sections.append(_format_block_excerpt(blk, max_tokens=600))
                if len(fts_sections) > 1:
                    retrieval = truncate_to_token_budget("\n\n".join(fts_sections), min(2_000, body_budget))
                    full_text = truncate_to_token_budget(full_text, body_budget - estimate_tokens(retrieval) - 4)

        body_label = "=== 论文完整正文（全篇跨章节参考）===" if fits_full else "=== 论文正文节选 ==="
        body = f"{body_label}\n{full_text}" if full_text else ""
        assembled = "\n\n".join(filter(None, (header, body, history, retrieval, dynamic_tail)))
        return assembled, anchor_blk, has_math

    @staticmethod
    def _parse_inline_explain_output(raw: str) -> tuple[str, str, list[str], list[dict[str, str]]]:
        # 1. JSON payload first when response is top-level JSON (avoids XML mis-parsing literal tags inside JSON strings)
        parsed = _try_parse_json_payload(raw)
        if isinstance(parsed, dict):
            answer_md = str(
                parsed.get("answer_md")
                or parsed.get("answer")
                or parsed.get("explanation_md")
                or ""
            ).strip()
            key_takeaway = _clean_short_line(
                str(parsed.get("key_takeaway") or parsed.get("takeaway") or ""),
                max_chars=120,
            )
            followups: list[str] = []
            raw_fups = parsed.get("followups") or parsed.get("follow_ups") or []
            if isinstance(raw_fups, list):
                followups = _dedupe_nonempty([str(x) for x in raw_fups], limit=3)
            symbols: list[dict[str, str]] = []
            raw_syms = parsed.get("symbols") or []
            if isinstance(raw_syms, list):
                for item in raw_syms:
                    if isinstance(item, dict):
                        sym = str(item.get("symbol") or "").strip()
                        meaning = str(item.get("meaning") or "").strip()
                        if sym or meaning:
                            symbols.append({"symbol": sym, "meaning": meaning})
            if answer_md:
                if not key_takeaway:
                    key_takeaway = _derive_takeaway_from_answer(answer_md)
                answer_md = _dedupe_leading_takeaway(answer_md, key_takeaway)
                return answer_md, key_takeaway, followups, symbols

        # 2. XML protocol (primary, tolerant of unclosed/truncated/malformed tags)
        takeaway_raw, takeaway_span = _extract_xml_tag(
            raw,
            "key_takeaway",
            stop_tags=("symbols", "answer", "followups"),
            stop_at_newline=True,
        )
        symbols_raw, _ = _extract_xml_tag(
            raw,
            "symbols",
            stop_tags=("answer", "followups", "key_takeaway"),
        )
        followups_raw, _ = _extract_xml_tag(
            raw,
            "followups",
            stop_tags=("answer", "symbols", "key_takeaway"),
        )
        answer_raw, _ = _extract_xml_tag(
            raw,
            "answer",
            stop_tags=("followups", "symbols", "key_takeaway"),
        )

        symbols = []
        symbol_area = symbols_raw if symbols_raw is not None else raw
        for m in _XML_SYMBOL_RE.finditer(symbol_area):
            sym = _strip_protocol_tags(m.group(1), _INLINE_PROTOCOL_TAGS).strip()
            raw_meaning = m.group(2) if m.group(2) is not None else (m.group(3) or "")
            meaning = _strip_protocol_tags(raw_meaning, _INLINE_PROTOCOL_TAGS).strip()
            if sym or meaning:
                symbols.append({"symbol": sym, "meaning": meaning})

        followups = []
        if followups_raw is not None:
            followups = _extract_q_items(followups_raw, tags=_INLINE_PROTOCOL_TAGS, limit=3)

        key_takeaway = (
            _clean_short_line(
                _strip_protocol_tags(takeaway_raw, _INLINE_PROTOCOL_TAGS),
                max_chars=120,
            )
            if takeaway_raw is not None
            else ""
        )

        if answer_raw is not None:
            cleaned_answer = _strip_xml_block(
                answer_raw,
                "followups",
                stop_tags=("answer", "symbols", "key_takeaway"),
                strip_unclosed=True,
            )
            cleaned_answer = _strip_xml_block(cleaned_answer, "symbols")
            cleaned_answer = _strip_xml_block(cleaned_answer, "key_takeaway")
            answer_md = _strip_protocol_tags(cleaned_answer, _INLINE_PROTOCOL_TAGS).strip()
            if answer_md:
                if not key_takeaway:
                    key_takeaway = _derive_takeaway_from_answer(answer_md)
                answer_md = _dedupe_leading_takeaway(answer_md, key_takeaway)
                return answer_md, key_takeaway, followups, symbols

        # 3. Graceful raw markdown fallback (never leak protocol XML tags or duplicate takeaway)
        fallback_src = raw
        if takeaway_span is not None:
            start, end = takeaway_span
            fallback_src = fallback_src[:start] + fallback_src[end:]
        fallback_src = _strip_xml_block(fallback_src, "key_takeaway")
        fallback_src = _strip_xml_block(fallback_src, "symbols")
        fallback_src = _strip_xml_block(fallback_src, "item")
        fallback_src = _strip_xml_block(
            fallback_src,
            "followups",
            stop_tags=("answer", "symbols", "key_takeaway"),
            strip_unclosed=True,
        )
        cleaned = _strip_protocol_tags(fallback_src, _INLINE_PROTOCOL_TAGS).strip()
        if not cleaned and key_takeaway:
            cleaned = key_takeaway
        if not key_takeaway and cleaned:
            key_takeaway = _derive_takeaway_from_answer(cleaned)
        cleaned = _dedupe_leading_takeaway(cleaned, key_takeaway)
        return cleaned, key_takeaway, followups, symbols

    @staticmethod
    def _parse_questions_output(raw: str) -> list[str]:
        parsed = _try_parse_json_payload(raw)
        questions = parsed.get("questions") if isinstance(parsed, dict) else parsed
        if isinstance(questions, list):
            valid = _dedupe_nonempty([item for item in questions if isinstance(item, str)], limit=3)
            if valid:
                return valid

        q_block, _ = _extract_xml_tag(raw, "questions")
        search_area = q_block if q_block is not None else raw
        xml_qs = _extract_q_items(search_area, tags=_QUESTIONS_PROTOCOL_TAGS, limit=3)
        if xml_qs:
            return xml_qs
        if isinstance(questions, list):
            return []

        candidates: list[str] = []
        for line in raw.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("```"):
                continue
            cleaned = _strip_protocol_tags(stripped, _QUESTIONS_PROTOCOL_TAGS).strip()
            if cleaned:
                candidates.append(cleaned)
        return _dedupe_nonempty(candidates, limit=3)

    async def inline_explain(self, req: InlineExplainRequest) -> InlineExplainResponse:
        paper = await self.db.get_paper(req.paper_id)
        if not paper:
            raise ResourceNotFound(f"Paper not found: {req.paper_id}")

        system_prompt = (
            "你是嵌入在论文精读流中的资深科研伴读专家（专长 LLM、Agent、Infra、推荐系统）。\n"
            "请基于给定的紧凑上下文，对当前段落/划词/公式给出直觉清晰、密度高、不啰嗦的中文原位解析。\n"
            "要求：\n"
            "1. 结论先行，先点破核心直觉与设计意图，再拆解关键机制、推导或实验约束；\n"
            "2. 正文控制在 300–650 字以内，结构紧凑完整，不要无谓冗长铺陈，确保每条论点收尾完整，同时保持足够的技术深度；\n"
            "3. 公式一律使用标准 KaTeX 语法（行内 `$...$`，行间 `$$...$$`），保留常用英文技术术语；\n"
            "4. 若涉及公式或数学符号，在 `<symbols>` 中逐项列出关键变量及含义；否则可留空；\n"
            "5. 在 `<followups>` 中给出 2-3 个紧扣当前段落/公式的具体追问（直指设计权衡、复杂度/显存边界或消融依据，禁止泛泛提问）。\n"
            "请严格按以下 XML 结构输出：\n"
            "<key_takeaway>一句话核心要点（不超过 50 字）</key_takeaway>\n"
            "<symbols>\n"
            "<item symbol=\"符号LaTeX\">含义与维度</item>\n"
            "</symbols>\n"
            "<answer>\n"
            "中文 Markdown + KaTeX 原位解析正文（无需重复 `<key_takeaway>` 原句）\n"
            "</answer>\n"
            "<followups>\n"
            "<q>高度具体的追问 1</q>\n"
            "<q>高度具体的追问 2</q>\n"
            "<q>高度具体的追问 3</q>\n"
            "</followups>"
        )

        question_text = (
            truncate_to_token_budget(req.question.strip(), 1_200)
            if req.question and req.question.strip()
            else ""
        )

        history_lines: list[str] = []
        used_hist_tokens = 0
        for turn in reversed(req.history):
            role_label = "用户" if turn.role == "user" else "助手"
            entry = f"[{role_label}]: {truncate_to_token_budget(turn.content.strip(), 2_000)}"
            toks = estimate_tokens(entry) + 2
            if used_hist_tokens + toks > INLINE_HISTORY_MAX_TOKENS:
                break
            history_lines.append(entry)
            used_hist_tokens += toks
        history_lines.reverse()
        transcript = "## 原位追问历史\n\n" + "\n\n".join(history_lines) if history_lines else ""

        sys_tokens = estimate_tokens(system_prompt)
        q_tokens = estimate_tokens(question_text)
        context_budget = max(
            2_000,
            INLINE_MAX_CONTEXT_TOKENS - sys_tokens - q_tokens - 300,
        )

        context_str, _, _ = await self._assemble_inline_context(
            paper,
            block_id=req.block_id,
            selected_text=req.selected_text,
            formula_latex=req.formula_latex,
            question=question_text,
            token_budget=context_budget,
            history=transcript,
        )

        prompt_parts = [f"## 阅读上下文\n\n{context_str}"]
        if question_text:
            prompt_parts.append(f"## 用户当前问题\n\n{question_text}")
        else:
            prompt_parts.append(
                "## 任务\n\n请用最直观的方式解释当前目标段落/划选片段/公式：它解决了什么问题、核心机制是什么、有哪些隐含前提或工程权衡？"
            )
        user_prompt = "\n\n".join(prompt_parts)

        raw_out, model_used = require_complete(await self.llm.complete(
            stage="companion",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=INLINE_OUTPUT_MAX_TOKENS,
        ))
        answer_md, key_takeaway, followups, symbols = self._parse_inline_explain_output(raw_out)
        return InlineExplainResponse(
            answer_md=answer_md,
            key_takeaway=key_takeaway,
            followups=followups,
            symbols=symbols,
            model_used=model_used or "",
        )

    async def suggest_questions(self, req: SuggestQuestionsRequest) -> SuggestQuestionsResponse:
        paper = await self.db.get_paper(req.paper_id)
        if not paper:
            raise ResourceNotFound(f"Paper not found: {req.paper_id}")

        system_prompt = (
            "你是顶会审稿人兼一线 LLM/Agent/Infra/RecSys 架构师。\n"
            "请基于用户当前正在阅读的段落/划词/公式，生成恰好 3 个高信息密度的中文深度追问（保留关键英文术语）。\n"
            "严格要求：\n"
            "1. 每个问题必须紧扣当前段落或公式中的具体模块、变量、超参或实验设置；\n"
            "2. 聚焦于：为什么这样设计而非替代方案、显存/算力/延迟权衡、边界假设失效条件、或消融实验证据；\n"
            "3. 严禁生成空泛废话（如“这段讲了什么”“有什么优缺点”“能总结一下吗”）；\n"
            "4. 每个问题简洁有力（15-45 字），便于作为一键点击的提问芯片。\n"
            "请严格按以下 XML 输出：\n"
            "<questions>\n"
            "<q>具体深度问题 1</q>\n"
            "<q>具体深度问题 2</q>\n"
            "<q>具体深度问题 3</q>\n"
            "</questions>"
        )

        sys_tokens = estimate_tokens(system_prompt)
        context_budget = max(2_000, INLINE_MAX_CONTEXT_TOKENS - sys_tokens - 400)
        context_str, _, _ = await self._assemble_inline_context(
            paper,
            block_id=req.block_id,
            selected_text=req.selected_text,
            formula_latex=req.formula_latex,
            question=None,
            token_budget=context_budget,
        )

        user_prompt = f"## 当前阅读上下文\n\n{context_str}\n\n请生成 3 个针对当前位置的深度追问芯片。"

        raw_out, model_used = require_complete(await self.llm.complete(
            stage="companion",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=SUGGEST_OUTPUT_MAX_TOKENS,
        ))
        questions = self._parse_questions_output(raw_out)
        return SuggestQuestionsResponse(
            questions=questions[:3],
            model_used=model_used or "",
        )

    # -----------------------------------------------------------------------
    # 2. AI Smart Focus / 重点聚光灯
    # -----------------------------------------------------------------------

    def _focus_cache_path(self, paper_id: str) -> Path:
        return get_paper_dir(paper_id, data_dir=self.data_dir) / "focus_map.json"

    @staticmethod
    def _build_focus_catalog_entry_from_preview(preview: dict[str, Any]) -> str:
        # Use one language throughout, including when draft writes are still in progress.
        text = " ".join(str(preview.get("en_plain") or "").split())
        if len(text) > FOCUS_PREVIEW_MAX_CHARS:
            text = text[:FOCUS_PREVIEW_MAX_CHARS - 1].rstrip() + "…"
        section = str(preview.get("section_title_en") or preview.get("kind") or "").strip()[:120]
        return f"[{preview['block_id']} | {section}] {text}"

    @classmethod
    def _chunk_focus_previews(
        cls,
        previews: list[dict[str, Any]],
        *,
        max_chunk_chars: int = FOCUS_CHUNK_MAX_CHARS,
    ) -> list[tuple[list[dict[str, Any]], str]]:
        """Partition lightweight block previews into <= max_chunk_chars catalog chunks."""
        chunks: list[tuple[list[dict[str, Any]], str]] = []
        cur_items: list[dict[str, Any]] = []
        cur_lines: list[str] = []
        cur_len = 0

        for pv in previews:
            entry = cls._build_focus_catalog_entry_from_preview(pv)
            if len(entry) > max_chunk_chars:
                entry = entry[: max_chunk_chars - 1] + "…"
            added_len = len(entry) + (1 if cur_lines else 0)
            if cur_lines and cur_len + added_len > max_chunk_chars:
                chunks.append((cur_items, "\n".join(cur_lines)))
                cur_items = [pv]
                cur_lines = [entry]
                cur_len = len(entry)
            else:
                cur_items.append(pv)
                cur_lines.append(entry)
                cur_len += added_len

        if cur_lines:
            chunks.append((cur_items, "\n".join(cur_lines)))
        return chunks

    @staticmethod
    def _normalize_focus_category(raw_cat: str) -> FocusCategory:
        key = re.sub(r"[\s\-]+", "_", raw_cat.strip().lower())
        if key in _FOCUS_CATEGORY_ALIASES:
            return _FOCUS_CATEGORY_ALIASES[key]
        if "innov" in key or "contrib" in key:
            return "core_innovation"
        if "result" in key or "exp" in key or "ablat" in key:
            return "key_result"
        if "limit" in key or "weak" in key or "bound" in key:
            return "limitation"
        return "key_method"

    @classmethod
    def _parse_focus_output(
        cls,
        raw: str,
        valid_block_ids: set[str],
    ) -> list[FocusBlockItem]:
        items: list[FocusBlockItem] = []
        seen: set[str] = set()

        if (parsed := _try_parse_json_payload(raw)) is not None:
            raw_list: list[Any] = []
            if isinstance(parsed, dict) and isinstance(parsed.get("items"), list):
                raw_list = parsed["items"]
            elif isinstance(parsed, list):
                raw_list = parsed
            if raw_list:
                for entry in raw_list:
                    if not isinstance(entry, dict):
                        continue
                    bid = str(entry.get("block_id") or entry.get("id") or "").strip()
                    if bid not in valid_block_ids or bid in seen:
                        continue
                    seen.add(bid)
                    cat = str(entry.get("category") or "key_method")
                    reason = _clean_short_line(str(entry.get("reason") or ""), max_chars=120)
                    items.append(
                        FocusBlockItem(
                            block_id=bid,
                            category=cls._normalize_focus_category(cat),
                            reason=reason or "高信息密度核心段落",
                        )
                    )
                if items:
                    return items

        for m in _XML_FOCUS_ITEM_RE.finditer(raw):
            attrs = _parse_xml_attrs(m.group(1))
            bid = attrs.get("block_id") or attrs.get("id") or ""
            cat = attrs.get("category") or "key_method"
            raw_reason = m.group(2) if m.group(2) is not None else (m.group(3) or "")
            reason = _clean_short_line(
                _strip_protocol_tags(raw_reason, _FOCUS_PROTOCOL_TAGS),
                max_chars=120,
            )
            if bid in valid_block_ids and bid not in seen:
                seen.add(bid)
                items.append(
                    FocusBlockItem(
                        block_id=bid,
                        category=cls._normalize_focus_category(cat),
                        reason=reason or "高信息密度核心段落",
                    )
                )

        return items

    async def _load_valid_focus_cache(
        self, paper_id: str, *, current_translatable: int
    ) -> FocusMapResponse | None:
        cache_path = self._focus_cache_path(paper_id)
        cached = await asyncio.to_thread(_read_json_file, cache_path)
        if not cached:
            return None
        try:
            parsed = FocusMapResponse.model_validate(cached)
        except Exception as exc:
            logger.warning("Invalid cached focus_map.json for %s: %s", paper_id, exc)
            return None
        if parsed.paper_id != paper_id or not parsed.generated_at:
            return None
        # Never treat an empty focus_map.json as valid once the paper has translatable blocks
        if len(parsed.items) == 0 and current_translatable > 0:
            return None
        return parsed

    async def get_focus_map(self, paper_id: str) -> FocusMapResponse:
        paper = await self.db.get_paper(paper_id)
        if not paper:
            raise ResourceNotFound(f"Paper not found: {paper_id}")

        total_translatable = await self.db.count_translatable_blocks(paper_id)
        cached = await self._load_valid_focus_cache(
            paper_id, current_translatable=total_translatable
        )
        if cached is not None:
            return cached

        return FocusMapResponse(
            paper_id=paper_id,
            items=[],
            total_translatable=total_translatable,
            generated_at="",
            model_used="",
        )

    async def generate_focus_map(self, paper_id: str, *, force: bool = False) -> FocusMapResponse:
        lock = self._focus_locks.setdefault(paper_id, asyncio.Lock())
        async with lock:
            with llm_priority(2, if_unset=True), track_stage("focus"):
                return await self._generate_focus_map_impl(paper_id, force=force)

    async def _generate_focus_map_impl(
        self, paper_id: str, *, force: bool = False
    ) -> FocusMapResponse:
        paper = await self.db.get_paper(paper_id)
        if not paper:
            raise ResourceNotFound(f"Paper not found: {paper_id}")

        cache_path = self._focus_cache_path(paper_id)
        if not force:
            total_translatable_now = await self.db.count_translatable_blocks(paper_id)
            cached = await self._load_valid_focus_cache(
                paper_id, current_translatable=total_translatable_now
            )
            if cached is not None:
                return cached

        previews = await self.db.list_block_previews(paper_id)
        translatable_previews = [pv for pv in previews if pv["translatable"]]
        total_translatable = len(translatable_previews)

        body_candidates = [
            pv
            for pv in translatable_previews
            if pv["kind"] not in ("title", "heading", "footnote", "passthrough")
        ]
        if not body_candidates:
            body_candidates = translatable_previews

        if not body_candidates:
            # Do not write a stale empty focus_map.json cache when no translatable blocks exist yet
            return FocusMapResponse(
                paper_id=paper_id,
                items=[],
                total_translatable=total_translatable,
                generated_at="",
                model_used="",
            )

        valid_block_ids = {pv["block_id"] for pv in previews}
        order_lookup = {pv["block_id"]: pv["order_index"] for pv in previews}
        source_paper = paper.model_copy(update={"title_zh": None, "abstract_zh": None})
        paper_summary_header = truncate_to_token_budget(
            _format_paper_header(source_paper) + "\n\n" + _format_brief_and_overview(paper),
            4_000,
        )
        chunks = self._chunk_focus_previews(
            body_candidates, max_chunk_chars=FOCUS_CHUNK_MAX_CHARS - len(paper_summary_header) - 1_000,
        )

        system_prompt = (
            "你是资深学术速读编辑，正在为论文构建“重点聚光灯（Smart Focus）”高信号段落索引。\n"
            "请从给定段落目录中严格筛选最高信息密度的 12%–22% 段落，帮助读者一眼锁定最值得精读的位置。\n"
            "分类枚举（四选一，严格匹配英文值）：\n"
            "- `core_innovation`：核心创新点、破局思路或关键定理/洞察\n"
            "- `key_method`：核心架构、关键算法步骤、核心公式或系统设计\n"
            "- `key_result`：关键主实验结果、强力消融结论或显著性能/效率提升\n"
            "- `limitation`：局限性、失败边界、计算开销约束或适用前提\n"
            "硬性约束：\n"
            "1. 只能选择目录中真实出现的 `block_id`，严禁编造或改写 ID；\n"
            "2. 每条 `reason` 用 1 句精炼中文（12-45 字）点明为何值得聚光灯高亮；\n"
            "3. 严格按以下 XML 格式输出：\n"
            "<focus>\n"
            "<item block_id=\"b_0005\" category=\"core_innovation\">简明中文高亮理由</item>\n"
            "</focus>"
        )

        sem = asyncio.Semaphore(FOCUS_CHUNK_CONCURRENCY)
        models_used: list[str] = []

        async def _run_chunk(
            chunk_idx: int,
            chunk_previews: list[dict[str, Any]],
            catalog_text: str,
        ) -> list[FocusBlockItem]:
            chunk_n = len(chunk_previews)
            target_min = max(1, round(chunk_n * 0.12))
            target_max = max(target_min, math.ceil(chunk_n * 0.22))
            user_prompt = (
                f"## 论文概览\n\n{paper_summary_header}\n\n"
                f"## 段落目录（分片 {chunk_idx + 1}/{len(chunks)}，共 {chunk_n} 个正文段落）\n"
                f"请严格挑选 {target_min} 至 {target_max} 个最高价值段落（约 12%–22%）：\n\n"
                f"{catalog_text}"
            )
            async with sem:
                raw_out, model_used = require_complete(await self.llm.complete(
                    stage="companion",
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    max_tokens=FOCUS_OUTPUT_MAX_TOKENS,
                ))
            if model_used:
                models_used.append(model_used)
            chunk_valid_ids = {pv["block_id"] for pv in chunk_previews}
            parsed_items = self._parse_focus_output(raw_out, chunk_valid_ids)
            return parsed_items[:target_max]

        chunk_results = await gather_cancellable(
            *(_run_chunk(idx, c_pvs, c_text) for idx, (c_pvs, c_text) in enumerate(chunks))
        )

        merged: list[FocusBlockItem] = []
        seen_ids: set[str] = set()
        for sub in chunk_results:
            for item in sub:
                if item.block_id in valid_block_ids and item.block_id not in seen_ids:
                    seen_ids.add(item.block_id)
                    merged.append(item)

        max_global = max(1, math.ceil(len(body_candidates) * 0.22))
        if len(merged) > max_global:
            step = len(merged) / max_global
            merged = [merged[int(i * step)] for i in range(max_global)]

        merged.sort(key=lambda it: order_lookup.get(it.block_id, 10**9))

        result = FocusMapResponse(
            paper_id=paper_id,
            items=merged,
            total_translatable=total_translatable,
            generated_at=utc_now_iso() if merged else "",
            model_used=models_used[0] if models_used else "",
        )
        # Only cache non-empty focus maps so empty results never stick permanently
        if merged:
            await self.db.write_paper_cache(
                paper_id, lambda: _atomic_write_json(cache_path, result.model_dump()), data_dir=self.data_dir
            )
        return result

    # -----------------------------------------------------------------------
    # 3. Interactive Method Architecture Diagram
    # -----------------------------------------------------------------------

    def _diagram_cache_path(self, paper_id: str) -> Path:
        return get_paper_dir(paper_id, data_dir=self.data_dir) / "diagram.json"

    async def _assemble_diagram_context(
        self,
        paper: PaperDetail,
        previews: list[dict[str, Any]],
        *,
        token_budget: int = DIAGRAM_MAX_CONTEXT_TOKENS,
        pdf_text: str = "",
    ) -> str:
        """Use full-paper context, falling back to method sections if it does not fit."""
        parts: list[str] = []
        used_tokens = 0
        included_ids: set[str] = set()

        def _append(section: str, max_slice: int | None = None) -> None:
            nonlocal used_tokens
            if not section:
                return
            remaining = token_budget - used_tokens
            if remaining <= 40:
                return
            cap = min(remaining, max_slice) if max_slice is not None else remaining
            clipped = truncate_to_token_budget(section, cap)
            if clipped:
                parts.append(clipped)
                used_tokens += estimate_tokens(clipped)

        _append(_format_paper_header(paper), max_slice=500)
        _append(_format_brief_and_overview(paper), max_slice=3_500)

        if paper.toc:
            toc_lines = ["[目录大纲与首块 ID]"]
            for item in paper.toc[:80]:
                indent = "  " * max(0, min(item.level - 1, 3))
                zh = f" ({item.title_zh})" if item.title_zh else ""
                bid_tag = f" [block_id={item.first_block_id}]" if item.first_block_id else ""
                toc_lines.append(f"{indent}- {item.title_en}{zh}{bid_tag}")
            _append("\n".join(toc_lines), max_slice=2_000)
        else:
            _append(_format_toc_outline(paper), max_slice=1_500)

        if not previews:
            if pdf_text:
                _append("=== 原版 PDF 正文摘录 ===\n" + pdf_text)
            return "\n\n".join(parts)

        full_budget = max(0, token_budget - used_tokens - 40)
        if full_budget > 300:
            all_blocks = await self.db.list_blocks(paper.id)
            full_text, fits_full, _ = await asyncio.to_thread(
                assemble_full_paper_text, all_blocks, max_tokens=full_budget, bilingual=False,
            )
            if fits_full and full_text:
                _append("=== 论文完整正文（含全部方法、架构与实验章节）===\n" + full_text)
                return truncate_to_token_budget("\n\n".join(parts), token_budget)

        # Extreme overflow fallback: prioritize method/architecture sections + FTS5 hits
        selected_method_ids: list[str] = []
        for pv in previews:
            if not pv["translatable"] or pv["kind"] in ("footnote", "passthrough"):
                continue
            sec_combined = f"{pv['section_title_en']} {pv['section_title_zh'] or ''}".lower()
            if any(kw in sec_combined for kw in _METHOD_SECTION_KEYWORDS):
                selected_method_ids.append(pv["block_id"])
                if len(selected_method_ids) >= 60:
                    break

        if len(selected_method_ids) < 3:
            for pv in previews:
                if pv["translatable"] and pv["kind"] not in ("footnote", "passthrough"):
                    if pv["block_id"] not in selected_method_ids:
                        selected_method_ids.append(pv["block_id"])
                    if len(selected_method_ids) >= 24:
                        break

        method_blocks = await self.db.get_blocks_by_ids(paper.id, selected_method_ids)
        method_sections: list[str] = ["=== 方法与系统架构核心段落 ==="]
        method_budget = max(2_000, token_budget - used_tokens - 3_500)
        method_tokens = 0
        for blk in method_blocks:
            ex = _format_block_excerpt(blk, max_tokens=600, bilingual=False)
            toks = estimate_tokens(ex)
            if method_tokens + toks > method_budget:
                break
            method_sections.append(ex)
            method_tokens += toks
            included_ids.add(blk.block_id)
        if len(method_sections) > 1:
            _append("\n\n".join(method_sections), max_slice=method_budget + 100)

        fts_candidate_ids: list[str] = []
        for kw in ("architecture", "pipeline", "algorithm", "framework", "架构", "流程"):
            if len(fts_candidate_ids) >= 8:
                break
            try:
                res = await self.db.search(kw, paper_id=paper.id, limit=4)
            except Exception:
                continue
            for hit in res.hits:
                if hit.block_id and hit.block_id not in included_ids and hit.block_id not in fts_candidate_ids:
                    fts_candidate_ids.append(hit.block_id)
                    if len(fts_candidate_ids) >= 8:
                        break

        if fts_candidate_ids and token_budget - used_tokens > 300:
            fts_blocks = await self.db.get_blocks_by_ids(paper.id, fts_candidate_ids)
            fts_sections = ["=== 架构/算法检索补充片段 ==="]
            for blk in fts_blocks:
                ex = _format_block_excerpt(blk, max_tokens=500, bilingual=False)
                if estimate_tokens("\n\n".join(fts_sections) + "\n\n" + ex) > (
                    token_budget - used_tokens
                ):
                    break
                fts_sections.append(ex)
            if len(fts_sections) > 1:
                _append("\n\n".join(fts_sections))

        return truncate_to_token_budget("\n\n".join(parts), token_budget)

    @staticmethod
    def _parse_diagram_output(
        raw: str,
        valid_block_ids: set[str],
    ) -> tuple[str, str, str, list[DiagramNodeInfo], str]:
        title = ""
        summary = ""
        raw_mermaid = ""
        nodes: list[DiagramNodeInfo] = []
        seen_nodes: set[str] = set()

        # 1. JSON payload first when response is top-level JSON
        parsed = _try_parse_json_payload(raw)
        if isinstance(parsed, dict):
            title = _strip_html_plain(str(parsed.get("title") or ""))
            summary = _strip_html_plain(str(parsed.get("summary") or ""))
            raw_mermaid = str(
                parsed.get("mermaid_code") or parsed.get("mermaid") or ""
            ).strip()
            raw_html = parsed.get("visual_html")
            visual_html = (
                _validate_interactive_visual_html(raw_html, require_graphic=True)
                if isinstance(raw_html, str)
                else None
            )
            raw_nodes = parsed.get("nodes") or []
            if isinstance(raw_nodes, list):
                for item in raw_nodes:
                    if not isinstance(item, dict):
                        continue
                    nid = re.sub(r"[^A-Za-z0-9_-]", "", str(item.get("id") or ""))
                    if not nid or nid in seen_nodes:
                        continue
                    seen_nodes.add(nid)
                    bid_raw = str(item.get("block_id") or "").strip()
                    nodes.append(
                        DiagramNodeInfo(
                            id=nid,
                            label=_strip_html_plain(str(item.get("label") or nid)),
                            detail=_strip_html_plain(
                                str(item.get("description") or item.get("detail") or "")
                            ),
                            block_id=bid_raw if bid_raw in valid_block_ids else None,
                            section_title=_strip_html_plain(
                                str(item.get("section_title") or "")
                            ) or None,
                        )
                    )
            return title, summary, sanitize_mermaid_code(raw_mermaid), nodes, visual_html or ""

        # 2. Legacy XML protocol, tolerant of unclosed/truncated tags.
        title_raw, _ = _extract_xml_tag(
            raw,
            "title",
            stop_tags=("summary", "mermaid", "nodes"),
            stop_at_newline=True,
        )
        summary_raw, _ = _extract_xml_tag(
            raw,
            "summary",
            stop_tags=("mermaid", "nodes", "title"),
        )
        mermaid_raw, _ = _extract_xml_tag(
            raw,
            "mermaid",
            stop_tags=("nodes", "title", "summary"),
        )

        if title_raw is not None:
            title = _strip_html_plain(_strip_protocol_tags(title_raw, _DIAGRAM_PROTOCOL_TAGS))
        if summary_raw is not None:
            summary = _strip_html_plain(_strip_protocol_tags(summary_raw, _DIAGRAM_PROTOCOL_TAGS))
        if mermaid_raw is not None:
            raw_mermaid = _strip_protocol_tags(mermaid_raw, _DIAGRAM_PROTOCOL_TAGS).strip()

        for nm in _XML_NODE_RE.finditer(raw):
            attrs = _parse_xml_attrs(nm.group(1))
            nid = re.sub(r"[^A-Za-z0-9_-]", "", attrs.get("id", ""))
            label = _strip_html_plain(
                _strip_protocol_tags(attrs.get("label", ""), _DIAGRAM_PROTOCOL_TAGS)
            )
            bid_raw = attrs.get("block_id", "").strip()
            bid = bid_raw if bid_raw in valid_block_ids else None
            raw_detail = nm.group(2) if nm.group(2) is not None else (nm.group(3) or "")
            detail = _strip_html_plain(_strip_protocol_tags(raw_detail, _DIAGRAM_PROTOCOL_TAGS))
            if nid and nid not in seen_nodes:
                seen_nodes.add(nid)
                nodes.append(
                    DiagramNodeInfo(
                        id=nid,
                        label=label or nid,
                        detail=detail,
                        block_id=bid,
                    )
                )

        if not raw_mermaid:
            fence = _FENCE_EXTRACT_RE.search(raw)
            if fence:
                raw_mermaid = _strip_protocol_tags(fence.group(1), _DIAGRAM_PROTOCOL_TAGS).strip()

        clean_mermaid = sanitize_mermaid_code(raw_mermaid)
        return title, summary, clean_mermaid, nodes, ""

    @staticmethod
    def _check_cached_diagram(parsed: DiagramResponse, paper_id: str) -> DiagramResponse | None:
        if parsed.paper_id != paper_id:
            return None
        mermaid = sanitize_mermaid_code(parsed.mermaid_code)
        visual_html = (
            _validate_interactive_visual_html(parsed.visual_html) or ""
            if parsed.visual_kind == "interactive_html"
            else ""
        )
        if not visual_html and not mermaid:
            return None
        return parsed.model_copy(
            update={
                "visual_kind": "interactive_html" if visual_html else "mermaid",
                "visual_html": visual_html,
                "mermaid_code": mermaid,
                "updated_at": parsed.updated_at or parsed.generated_at,
            }
        )

    async def _load_valid_diagram_cache(self, paper_id: str) -> DiagramResponse | None:
        try:
            stored = await self.db.get_paper_diagram(paper_id)
            if stored is not None and (valid := self._check_cached_diagram(stored, paper_id)):
                return valid
        except ValueError as exc:
            logger.warning("Invalid SQLite diagram cache for %s: %s", paper_id, exc)

        # Existing installs may have only a diagram.json file.
        cache_path = self._diagram_cache_path(paper_id)
        cached = await asyncio.to_thread(_read_json_file, cache_path)
        if not cached:
            return None
        try:
            parsed = DiagramResponse.model_validate(cached)
        except Exception as exc:
            logger.warning("Invalid cached diagram.json for %s: %s", paper_id, exc)
            return None
        return self._check_cached_diagram(parsed, paper_id)

    async def get_diagram(self, paper_id: str) -> DiagramResponse:
        paper = await self.db.get_paper(paper_id)
        if not paper:
            raise ResourceNotFound(f"Paper not found: {paper_id}")

        cached = await self._load_valid_diagram_cache(paper_id)
        if cached is not None:
            return cached

        return DiagramResponse(
            paper_id=paper_id,
            title="",
            summary="",
            mermaid_code="",
            nodes=[],
            generated_at="",
            model_used="",
        )

    async def generate_diagram(self, paper_id: str, *, force: bool = False) -> DiagramResponse:
        lock = self._diagram_locks.setdefault(paper_id, asyncio.Lock())
        async with lock:
            with llm_priority(2, if_unset=True), track_stage("diagram"):
                return await self._generate_diagram_impl(paper_id, force=force)

    async def _generate_diagram_impl(
        self, paper_id: str, *, force: bool = False
    ) -> DiagramResponse:
        paper = await self.db.get_paper(paper_id)
        if not paper:
            raise ResourceNotFound(f"Paper not found: {paper_id}")

        if not force:
            cached = await self._load_valid_diagram_cache(paper_id)
            if cached is not None:
                return cached

        previews = await self.db.list_block_previews(paper_id)
        has_html_text = any(
            pv["translatable"]
            and any(str(pv.get(key) or "").strip() for key in ("en_plain", "draft_zh", "polished_zh"))
            for pv in previews
        )
        pdf_text = "" if has_html_text else await _read_origin_pdf_excerpt(paper)
        if not (has_html_text or pdf_text or _has_paper_summary_evidence(paper)):
            return DiagramResponse(
                paper_id=paper_id,
                title="",
                summary=_NO_DIAGRAM_CONTENT_MSG,
                mermaid_code="",
                nodes=[],
                generated_at="",
                model_used="",
            )

        diagram_brief = (
            truncate_to_token_budget(paper.insight.visual.diagram_brief, 1_500)
            if paper.insight else ""
        )
        guidance = f"\n\n## 解读给出的画图重点\n\n{diagram_brief}" if diagram_brief else ""
        sys_tokens = estimate_tokens(_DIAGRAM_VISUAL_PROMPT) + estimate_tokens(guidance)
        context_budget = max(3_000, DIAGRAM_MAX_CONTEXT_TOKENS - sys_tokens - 400)
        context_str = await self._assemble_diagram_context(
            paper,
            previews if has_html_text else [],
            token_budget=context_budget,
            pdf_text=pdf_text,
        )
        valid_block_ids = {pv["block_id"] for pv in previews}

        user_prompt = f"## 论文章节、方法与实验证据\n\n{context_str}{guidance}"
        async def complete(prompt: str, context: str) -> tuple[str, str]:
            return await self.llm.complete(
                stage="companion",
                system_prompt=prompt,
                user_prompt=context,
                max_tokens=DIAGRAM_OUTPUT_MAX_TOKENS,
                prefer_stream=True,
            )

        def parse(completion: tuple[str, str]) -> tuple[str, str, str, list[DiagramNodeInfo], str]:
            if getattr(completion, "finish_reason", None) == "length":
                return "", "", "", [], ""
            return self._parse_diagram_output(completion[0], valid_block_ids)

        result = await complete(_DIAGRAM_VISUAL_PROMPT, user_prompt)
        title, summary, mermaid, nodes, visual_html = parse(result)
        model_used = result[1]
        payload = _try_parse_json_payload(result[0])
        needs_repair = isinstance(payload, dict) and bool(payload.get("visual_html"))
        if not visual_html and not mermaid and (needs_repair or getattr(result, "finish_reason", None) == "length"):
            logger.info("Interactive diagram requires repair for paper %s", paper_id)
            try:
                repaired = await complete(
                    _DIAGRAM_VISUAL_PROMPT,
                    user_prompt + "\n\n修复上一次输出。返回完整合法的 JSON 和可离线渲染的 SVG 或 Canvas，"
                    "移除外部链接、网络请求和脚本中的不安全操作，保留论文证据和节点。\n\n" + result[0],
                )
                repaired_diagram = parse(repaired)
                if repaired_diagram[4] or repaired_diagram[2]:
                    title, summary, mermaid, nodes, visual_html = repaired_diagram
                    model_used = repaired[1]
            except (LLMAuthError, LLMConfigError):
                raise
            except LLMError as exc:
                logger.warning("Interactive diagram repair failed for %s: %s", paper_id, exc)


        if not (mermaid or visual_html):
            fallback = await complete(_DIAGRAM_MERMAID_FALLBACK_PROMPT, user_prompt)
            title, summary, mermaid, nodes, visual_html = parse(fallback)
            model_used = fallback[1]
        if not (mermaid or visual_html):
            return DiagramResponse(
                paper_id=paper_id, summary=_NO_DIAGRAM_CONTENT_MSG, model_used=model_used or ""
            )

        now = utc_now_iso()
        result = DiagramResponse(
            paper_id=paper_id,
            title=title or f"{(paper.title_zh or paper.title)[:48]} 论文可视化",
            summary=summary,
            mermaid_code=mermaid,
            visual_kind="interactive_html" if visual_html else "mermaid",
            visual_html=visual_html,
            nodes=nodes,
            generated_at=now,
            updated_at=now,
            model_used=model_used or "",
        )
        await self.db.upsert_paper_diagram(result)
        return result

    # -----------------------------------------------------------------------
    # 4. ⌘K Omni-Ask Across Entire Library
    # -----------------------------------------------------------------------

    @staticmethod
    def _parse_ask_library_output(
        raw: str,
    ) -> tuple[str, list[dict[str, str]], list[str]]:
        # 1. JSON payload first when response is top-level JSON
        parsed = _try_parse_json_payload(raw)
        if isinstance(parsed, dict):
            answer_md = str(parsed.get("answer_md") or parsed.get("answer") or "").strip()
            raw_cites: list[dict[str, str]] = []
            j_cites = parsed.get("citations") or []
            if isinstance(j_cites, list):
                for item in j_cites:
                    if isinstance(item, dict) and item.get("paper_id"):
                        raw_cites.append(
                            {
                                "paper_id": str(item.get("paper_id") or "").strip(),
                                "block_id": str(item.get("block_id") or "").strip(),
                                "excerpt": _clean_short_line(
                                    str(item.get("excerpt") or ""),
                                    max_chars=200,
                                ),
                            }
                        )
            followups: list[str] = []
            j_fups = parsed.get("followups") or []
            if isinstance(j_fups, list):
                followups = _dedupe_nonempty([str(x) for x in j_fups], limit=3)
            if answer_md:
                return answer_md, raw_cites, followups

        # 2. XML protocol (primary, tolerant of unclosed/truncated tags)
        answer_raw, _ = _extract_xml_tag(
            raw,
            "answer",
            stop_tags=("citations", "followups"),
        )
        followups_raw, _ = _extract_xml_tag(
            raw,
            "followups",
            stop_tags=("citations", "answer"),
        )

        raw_cites = []
        for cm in _XML_CITE_RE.finditer(raw):
            attrs = _parse_xml_attrs(cm.group(1))
            pid = attrs.get("paper_id") or ""
            bid = attrs.get("block_id") or ""
            raw_excerpt = cm.group(2) if cm.group(2) is not None else (cm.group(3) or "")
            excerpt = _clean_short_line(
                _strip_protocol_tags(raw_excerpt, _OMNI_PROTOCOL_TAGS),
                max_chars=200,
            )
            if pid:
                raw_cites.append({"paper_id": pid, "block_id": bid, "excerpt": excerpt})

        followups = []
        if followups_raw is not None:
            followups = _extract_q_items(followups_raw, tags=_OMNI_PROTOCOL_TAGS, limit=3)

        if answer_raw is not None:
            cleaned_answer = _strip_xml_block(
                answer_raw,
                "citations",
                stop_tags=("followups", "answer"),
                strip_unclosed=True,
            )
            cleaned_answer = _strip_xml_block(
                cleaned_answer,
                "followups",
                stop_tags=("citations", "answer"),
                strip_unclosed=True,
            )
            cleaned_answer = _strip_xml_block(cleaned_answer, "cite")
            answer_md = _strip_protocol_tags(cleaned_answer, _OMNI_PROTOCOL_TAGS).strip()
            if answer_md:
                return answer_md, raw_cites, followups

        fallback = _strip_xml_block(
            raw,
            "citations",
            stop_tags=("followups", "answer"),
            strip_unclosed=True,
        )
        fallback = _strip_xml_block(fallback, "cite")
        fallback = _strip_xml_block(
            fallback,
            "followups",
            stop_tags=("citations", "answer"),
            strip_unclosed=True,
        )
        return _strip_protocol_tags(fallback, _OMNI_PROTOCOL_TAGS).strip(), raw_cites, followups

    @staticmethod
    def _display_paper_title(paper: PaperDetail) -> str:
        zh = (paper.title_zh or "").strip()
        return zh if zh else paper.title

    async def ask_library(self, req: AskLibraryRequest) -> AskLibraryResponse:
        total_papers = await self.db.count_papers()
        if total_papers == 0:
            return AskLibraryResponse(
                answer_md=_EMPTY_LIBRARY_MSG,
                citations=[],
                matched_paper_count=0,
                context_paper_count=0,
                followups=[],
                model_used="",
            )

        # Build query terms from current question (+ latest user history turn if question is short/follow-up)
        terms = extract_library_query_terms(req.question, max_terms=8)
        if req.history and len(terms) < 4:
            for turn in reversed(req.history):
                if turn.role == "user" and turn.content.strip():
                    for hist_term in extract_library_query_terms(turn.content, max_terms=4):
                        if hist_term not in terms:
                            terms.append(hist_term)
                    break
            terms = terms[:8]

        search_queries: list[str] = []
        cleaned_full = re.sub(r"[?？!！,，。.:：;；]+", " ", req.question).strip()
        if cleaned_full and len(cleaned_full) <= 48:
            search_queries.append(cleaned_full)
        for t in terms:
            if t not in search_queries:
                search_queries.append(t)
        search_queries = search_queries[:9]

        # Full-library search with NO 200-paper cutoff
        paper_scores: dict[str, float] = {}
        paper_matched_terms: dict[str, set[str]] = {}
        paper_hits: dict[str, list[Any]] = {}
        per_query_limit = max(24, req.limit_papers * 4)

        for q in search_queries:
            try:
                res = await self.db.search(q, paper_id=None, limit=per_query_limit)
            except Exception as exc:
                logger.debug("Library search failed for %r: %s", q, exc)
                continue
            for hit in res.hits:
                pid = hit.paper_id
                field_bonus = 1.5 if hit.field in ("title", "abstract", "overview") else 1.0
                base_score = max(0.5, float(hit.score)) * field_bonus
                paper_scores[pid] = paper_scores.get(pid, 0.0) + base_score
                paper_matched_terms.setdefault(pid, set()).add(q.lower())
                paper_hits.setdefault(pid, []).append(hit)

        # Secondary metadata fallback across library only if FTS returned 0 hits
        if not paper_scores and terms:
            offset = 0
            page_size = 200
            while offset < total_papers:
                batch = await self.db.list_papers(limit=page_size, offset=offset)
                if not batch:
                    break
                offset += len(batch)
                for p in batch:
                    haystack = " ".join(
                        part
                        for part in (
                            p.title,
                            p.title_zh or "",
                            p.abstract_en,
                            p.abstract_zh or "",
                            p.one_line_summary or "",
                            " ".join(p.tags),
                        )
                        if part
                    ).lower()
                    matched_t = {t.lower() for t in terms if t.lower() in haystack}
                    if matched_t:
                        paper_scores[p.id] = float(len(matched_t))
                        paper_matched_terms[p.id] = matched_t

        for pid, matched_set in paper_matched_terms.items():
            paper_scores[pid] = paper_scores.get(pid, 0.0) + len(matched_set) * 2.0

        # Prioritize current_paper_id directly by ID (never depends on 200-paper window)
        current_paper: PaperDetail | None = None
        if req.current_paper_id:
            current_paper = await self.db.get_paper(req.current_paper_id)
        current_pid = current_paper.id if current_paper is not None else None

        if current_paper is not None and current_pid is not None:
            cur_haystack = " ".join(
                part
                for part in (
                    current_paper.title,
                    current_paper.title_zh or "",
                    current_paper.abstract_en,
                    current_paper.abstract_zh or "",
                    current_paper.one_line_summary or "",
                    " ".join(current_paper.tags),
                )
                if part
            ).lower()
            has_meta_overlap = any(t.lower() in cur_haystack for t in terms)
            is_deictic = bool(_DEICTIC_CURRENT_RE.search(req.question))
            if current_pid in paper_scores or has_meta_overlap or is_deictic:
                max_existing = max(paper_scores.values(), default=1.0)
                paper_scores[current_pid] = max(paper_scores.get(current_pid, 0.0), max_existing) + 5.0

        matched_paper_ids = [
            pid for pid, _ in sorted(paper_scores.items(), key=lambda kv: kv[1], reverse=True)
        ]
        matched_paper_count = len(matched_paper_ids)

        # Deduplicate and strictly cap selected papers to req.limit_papers.
        # If zero papers matched and no current paper was explicitly selected, report honestly
        # instead of pretending unrelated recent papers matched.
        if matched_paper_ids:
            selected_ids = list(dict.fromkeys(matched_paper_ids))[: req.limit_papers]
        elif current_pid is not None:
            selected_ids = [current_pid]
        else:
            return AskLibraryResponse(
                answer_md="当前论文库中未检索到与该问题直接相关的论文。你可以换用更具体的术语或打开指定论文后再次提问。",
                citations=[],
                matched_paper_count=0,
                context_paper_count=0,
                followups=[],
                model_used="",
            )

        system_prompt = (
            "你是 PaperFlow 全库科研知识助手，专长 LLM、Agent、Infra 与推荐系统论文综合分析。\n"
            "请严格基于检索到的多篇论文导读与原文片段回答用户问题：\n"
            "1. 结论先行，用清晰严谨的中文综合多篇论文观点，明确点出每条结论来自哪篇论文；\n"
            "2. 涉及公式使用 KaTeX（`$...$` / `$$...$$`），保留英文专业术语与具体实验数字；\n"
            "3. 严禁编造论文库中不存在的论文、数据或 `block_id`；若库内资料不足以回答某细节，如实说明；\n"
            "4. 在 `<citations>` 中列出支撑回答的关键引用（`paper_id` 与 `block_id` 必须完全取自上下文），并在 `<followups>` 给出 2-3 个跨论文追问。\n"
            "请严格按以下 XML 格式输出：\n"
            "<answer>\n"
            "中文 Markdown + KaTeX 综合回答\n"
            "</answer>\n"
            "<citations>\n"
            "<cite paper_id=\"pap_xxx\" block_id=\"b_0005\">一句话核心支撑摘录</cite>\n"
            "</citations>\n"
            "<followups>\n"
            "<q>跨论文深度追问 1</q>\n"
            "<q>跨论文深度追问 2</q>\n"
            "<q>跨论文深度追问 3</q>\n"
            "</followups>"
        )

        question_clipped = truncate_to_token_budget(req.question.strip(), 3_000)
        history_lines: list[str] = []
        used_hist_tokens = 0
        for turn in reversed(req.history):
            role_label = "用户" if turn.role == "user" else "助手"
            entry = f"[{role_label}]: {truncate_to_token_budget(turn.content.strip(), 2_000)}"
            toks = estimate_tokens(entry)
            if used_hist_tokens + toks > OMNI_ASK_HISTORY_MAX_TOKENS:
                break
            history_lines.append(entry)
            used_hist_tokens += toks
        history_lines.reverse()

        sys_tokens = estimate_tokens(system_prompt)
        q_tokens = estimate_tokens(question_clipped)
        context_budget = min(
            140_000,
            max(
                3_000,
                OMNI_ASK_MAX_CONTEXT_TOKENS - sys_tokens - q_tokens - used_hist_tokens - 500,
            ),
        )
        per_paper_budget = max(1_500, context_budget // max(len(selected_ids), 1))

        paper_detail_map: dict[str, PaperDetail] = {}
        # Exact grounded evidence registered ONLY after budget pruning confirms inclusion in final prompt:
        # (paper_id, block_id | None) -> (display_title, section_title | None, real_excerpt)
        allowed_evidence: dict[tuple[str, str | None], tuple[str, str | None, str]] = {}
        dossiers: list[str] = []
        used_total_tokens = 0

        for idx, pid in enumerate(selected_ids, start=1):
            remaining_total = context_budget - used_total_tokens
            if remaining_total <= 250:
                break
            paper = (
                current_paper
                if (current_paper is not None and pid == current_paper.id)
                else await self.db.get_paper(pid)
            )
            if not paper:
                continue
            paper_detail_map[pid] = paper
            display_title = self._display_paper_title(paper)

            slice_budget = min(per_paper_budget, remaining_total)
            current_marker = "（当前阅读）" if pid == current_pid else ""
            sub_parts: list[str] = [
                f"### 论文 {idx}{current_marker} [paper_id={paper.id}]",
                _format_paper_header(paper),
                _format_brief_and_overview(paper),
            ]
            sub_tokens = estimate_tokens("\n\n".join(sub_parts))
            sub_remaining = slice_budget - sub_tokens

            overview_excerpt = _clean_short_line(
                (paper.overview.one_line_summary if paper.overview else "")
                or paper.one_line_summary
                or paper.abstract_zh
                or paper.abstract_en
                or display_title,
                max_chars=180,
            )
            overview_section = "解读" if paper.overview else "摘要"

            # Collect candidate evidence staged for this dossier (committed ONLY if block survives pruning!)
            staged_block_evidence: dict[str, tuple[str, str | None, str]] = {}

            seen_bids: set[str] = set()
            candidate_hit_bids: list[tuple[str, str]] = []
            for hit in paper_hits.get(pid, []):
                if hit.block_id and hit.block_id not in seen_bids:
                    seen_bids.add(hit.block_id)
                    candidate_hit_bids.append((hit.block_id, hit.snippet or ""))
                    if len(candidate_hit_bids) >= 5:
                        break
            hit_snippet_map = dict(candidate_hit_bids)

            used_full_text = False

            # Use the whole source when it fits in this paper’s share of the budget.
            if sub_remaining > 250:
                all_blocks = await self.db.list_blocks(pid)
                if all_blocks:
                    full_text, fits_full, included_blocks = await asyncio.to_thread(
                        assemble_full_paper_text, all_blocks, max_tokens=sub_remaining - 40, bilingual=False,
                    )
                    if fits_full and full_text:
                        sub_parts.append("=== 论文完整正文 ===\n" + full_text)
                        used_full_text = True
                        for blk in included_blocks:
                            real_excerpt = _clean_short_line(
                                hit_snippet_map.get(blk.block_id)
                                or _PH_TAG_RE.sub(" ", blk.active_zh_text() or "")
                                or blk.en_plain
                                or blk.en_text,
                                max_chars=180,
                            )
                            staged_block_evidence[blk.block_id] = (
                                display_title,
                                blk.section_title or None,
                                real_excerpt,
                            )

                if not used_full_text and not any(block.translatable for block in all_blocks):
                    excerpt = truncate_to_token_budget(await _read_origin_pdf_excerpt(paper), sub_remaining - 40)
                    if excerpt:
                        sub_parts.append("=== 原版 PDF 正文摘录（无块级 ID）===\n" + excerpt)
                        overview_excerpt = _clean_short_line(excerpt, max_chars=180)
                        overview_section = "原版 PDF 正文"
                        used_full_text = True

            # Overflow fallback: inject top matched FTS hit blocks + lead blocks strictly within slice_budget
            if not used_full_text and candidate_hit_bids and sub_remaining > 180:
                fetched_blocks = await self.db.get_blocks_by_ids(
                    pid, [bid for bid, _ in candidate_hit_bids]
                )
                for blk in fetched_blocks:
                    if sub_remaining <= 180:
                        break
                    ex = _format_block_excerpt(blk, max_tokens=min(600, sub_remaining))
                    ex_toks = estimate_tokens(ex)
                    if ex_toks <= sub_remaining:
                        sub_parts.append(ex)
                        sub_remaining -= ex_toks
                        real_excerpt = _clean_short_line(
                            hit_snippet_map.get(blk.block_id)
                            or _PH_TAG_RE.sub(" ", blk.active_zh_text() or "")
                            or blk.en_plain
                            or blk.en_text,
                            max_chars=180,
                        )
                        staged_block_evidence[blk.block_id] = (
                            display_title,
                            blk.section_title or None,
                            real_excerpt,
                        )

            if (
                not used_full_text
                and not candidate_hit_bids
                and sub_remaining > 220
                and (not paper.overview and not paper.brief)
            ):
                lead_previews = await self.db.list_block_previews(pid)
                lead_ids = [pv["block_id"] for pv in lead_previews if pv["translatable"]][:3]
                lead_blocks = await self.db.get_blocks_by_ids(pid, lead_ids)
                for blk in lead_blocks:
                    ex = _format_block_excerpt(blk, max_tokens=min(500, sub_remaining))
                    ex_toks = estimate_tokens(ex)
                    if ex_toks <= sub_remaining:
                        sub_parts.append(ex)
                        sub_remaining -= ex_toks
                        real_excerpt = _clean_short_line(
                            _PH_TAG_RE.sub(" ", blk.active_zh_text() or "")
                            or blk.en_plain
                            or blk.en_text,
                            max_chars=180,
                        )
                        staged_block_evidence[blk.block_id] = (
                            display_title,
                            blk.section_title or None,
                            real_excerpt,
                        )

            dossier = truncate_to_token_budget("\n\n".join(p for p in sub_parts if p), slice_budget)
            if not dossier:
                continue
            dossiers.append(dossier)
            used_total_tokens += estimate_tokens(dossier)

            # Commit evidence strictly AFTER budget pruning so dropped blocks are NEVER citable
            allowed_evidence[(pid, None)] = (display_title, overview_section, overview_excerpt)
            for bid, ev_tuple in staged_block_evidence.items():
                if re.search(rf"(?<![A-Za-z0-9_-]){re.escape(bid)}(?![A-Za-z0-9_-])", dossier):
                    allowed_evidence[(pid, bid)] = ev_tuple

        context_paper_count = len(paper_detail_map)
        context_str = "\n\n---\n\n".join(dossiers)
        prompt_parts = [
            f"## 论文库检索结果（共收录 {total_papers} 篇，本次载入 {context_paper_count} 篇相关论文）\n\n{context_str}"
        ]
        if history_lines:
            prompt_parts.append("## 跨库对话历史\n\n" + "\n\n".join(history_lines))
        prompt_parts.append(f"## 用户跨库问题\n\n{question_clipped}")
        user_prompt = "\n\n".join(prompt_parts)

        raw_out, model_used = require_complete(await self.llm.complete(
            stage="companion",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=OMNI_ASK_OUTPUT_MAX_TOKENS,
        ))
        answer_md, raw_cites, followups = self._parse_ask_library_output(raw_out)

        # Strictly enforce post-pruning allowed_evidence; NEVER fabricate fallback citations when LLM cites none
        verified_citations: list[LibraryCitation] = []
        seen_cite_keys: set[tuple[str, str | None]] = set()
        for rc in raw_cites:
            pid = rc.get("paper_id", "").strip()
            bid_raw = rc.get("block_id", "").strip()
            key: tuple[str, str | None] = (pid, bid_raw if bid_raw else None)
            if key not in allowed_evidence or key in seen_cite_keys:
                continue
            seen_cite_keys.add(key)
            paper_title, section_title, real_excerpt = allowed_evidence[key]
            verified_citations.append(
                LibraryCitation(
                    paper_id=pid,
                    paper_title=paper_title,
                    block_id=key[1],
                    section_title=section_title,
                    excerpt=real_excerpt,
                )
            )
            if len(verified_citations) >= 8:
                break

        return AskLibraryResponse(
            answer_md=answer_md,
            citations=verified_citations,
            matched_paper_count=matched_paper_count,
            context_paper_count=context_paper_count,
            followups=followups,
            model_used=model_used or "",
        )
