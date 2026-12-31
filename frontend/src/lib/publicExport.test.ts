// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import { annotation, bundle, edition } from "../testFixtures/communityEdition";
import type { PaperBlock, PaperDetail, PaperStateSnapshot, PlaceholderItem } from "../types/api";
import { exportPublicPaper, renderMarkdownPlaceholders } from "./publicExport";

function makeBlock(overrides: Partial<PaperBlock>): PaperBlock {
  return {
    paper_id: edition.slug,
    block_id: "b_test",
    order_index: 1,
    section_id: "s1",
    section_title: "Method",
    section_level: 1,
    kind: "paragraph",
    translatable: true,
    span_full_width: false,
    dom_tag: "p",
    dom_attrs: {},
    en_html: "",
    en_text: "",
    en_plain: "",
    placeholders: [],
    draft_zh: null,
    draft_zh_html: null,
    polished_zh: null,
    polished_zh_html: null,
    active_zh_version: "polished",
    status: "polished",
    qa_flags: [],
    retry_count: 0,
    version: 1,
    updated_at: "2026-12-30",
    ...overrides,
  };
}

function makeSnapshot(blocks: PaperBlock[], paperPatch: Partial<PaperDetail> = {}): PaperStateSnapshot {
  const { icon_rel_path: _i, cover_rel_path: _c, ...paperBase } = bundle.paper;
  const paper: PaperDetail = {
    ...paperBase,
    id: edition.slug,
    paper_id: edition.slug,
    input_raw: edition.canonical_key,
    input_kind: "arxiv_id",
    stage_label: "",
    reading_status: "unread",
    starred: false,
    reading_progress: 0,
    last_scroll_anchor: null,
    collection_ids: [],
    has_mono_pdf: false,
    has_tex_source: false,
    error_message: null,
    origin_pdf_path: null,
    mono_pdf_path: null,
    dual_pdf_path: null,
    tex_source_path: null,
    scoped_css_url: null,
    quality_report: null,
    ...paperPatch,
  };
  return {
    paper,
    active_job: null,
    blocks,
    annotations: [annotation],
    server_time: "2026-12-30T10:00:00Z",
  };
}

describe("renderMarkdownPlaceholders", () => {
  it("resolves inline/display math, code, cite, external/internal links, inline_html, and unknown tags cleanly", () => {
    const placeholders: PlaceholderItem[] = [
      { id: "M1", kind: "math", raw_html: "<math><mi>x</mi></math>", summary: "x", latex: "x_i + y_i" },
      { id: "M2", kind: "math", raw_html: '<math display="block"><mi>E</mi></math>', summary: "E=mc^2", latex: "$$E = mc^2$$" },
      { id: "M3", kind: "math", raw_html: "<math>a</math>", summary: "", latex: "\\(\\alpha + \\beta\\)" },
      { id: "C1", kind: "cite", raw_html: '<a href="#bib1">[Vaswani et al., 2017]</a>', summary: "[Vaswani et al., 2017]", latex: null },
      { id: "L1", kind: "link", raw_html: '<a href="https://github.com/example/repo">GitHub</a>', summary: "GitHub", latex: null },
      { id: "L2", kind: "link", raw_html: '<a href="#S2">Section 2</a>', summary: "", latex: null },
      { id: "L3", kind: "link", raw_html: '<a href="javascript:alert(1)">Unsafe</a>', summary: "Unsafe", latex: null },
      { id: "K1", kind: "code", raw_html: "<code>torch.compile</code>", summary: "torch.compile", latex: null },
      { id: "K2", kind: "code", raw_html: "<code>`nested`</code>", summary: "`nested`", latex: null },
      { id: "H1", kind: "inline_html", raw_html: "<span>Figure <b>1</b></span>", summary: "", latex: null },
      { id: "H2", kind: "inline_html", raw_html: '<img src="assets/logo.webp">', summary: "[Uncaptioned image]", latex: null },
    ];

    const input =
      'Compute <ph id="M1"/> and <ph id="M2"/> with <ph id="M3"/>. ' +
      'See <ph id="C1"/>, <ph id="L1"/>, <ph id="L2"/>, <ph id="L3"/>. ' +
      'Run <ph id="K1"/> or <ph id="K2"/> on <ph id="H1"/> <ph id="H2"/> ' +
      '<ph id="UNKNOWN"/> and <ph id="FALLBACK">kept text</ph>.';

    const rendered = renderMarkdownPlaceholders(input, placeholders);
    expect(rendered).toBe(
      "Compute $x_i + y_i$ and $$E = mc^2$$ with $\\alpha + \\beta$. " +
      "See [Vaswani et al., 2017], [GitHub](https://github.com/example/repo), Section 2, Unsafe. " +
      "Run `torch.compile` or `` `nested` `` on Figure 1 and kept text.",
    );
    expect(rendered).not.toMatch(/<ph\b/i);
  });
});

describe("exportPublicPaper", () => {
  it("never leaks <ph> tags across titles, abstracts, headings, and bilingual body blocks", () => {
    const titleBlock = makeBlock({
      block_id: "b_title",
      kind: "title",
      placeholders: [{ id: "T1", kind: "math", raw_html: "<math>O(N)</math>", summary: "O(N)", latex: "O(N)" }],
    });
    const abstractBlock = makeBlock({
      block_id: "b_abs",
      kind: "abstract",
      placeholders: [{ id: "A1", kind: "math", raw_html: "<math>d</math>", summary: "d", latex: "d_k" }],
    });
    const headingBlock = makeBlock({
      block_id: "b_head",
      kind: "heading",
      section_level: 1,
      en_text: 'Scaled Dot-Product <ph id="H1"/>',
      polished_zh: '缩放点积 <ph id="H1"/>',
      placeholders: [{ id: "H1", kind: "code", raw_html: "<code>Attention</code>", summary: "Attention", latex: null }],
    });
    const bodyBlock = makeBlock({
      block_id: "b_body",
      kind: "paragraph",
      en_text: 'We compute <ph id="P1"/> as in <ph id="P2"/> and release <ph id="P3"/>.',
      polished_zh: '我们参照 <ph id="P2"/> 计算 <ph id="P1"/> 并开源 <ph id="P3"/>。',
      placeholders: [
        { id: "P1", kind: "math", raw_html: '<math class="ltx_equation">QK^T</math>', summary: "QK^T", latex: "\\mathrm{softmax}(QK^\\top / \\sqrt{d_k})V" },
        { id: "P2", kind: "cite", raw_html: "<a>[1]</a>", summary: "[1]", latex: null },
        { id: "P3", kind: "link", raw_html: '<a href="https://example.org/code">our code</a>', summary: "our code", latex: null },
      ],
    });

    const snapshot = makeSnapshot([titleBlock, abstractBlock, headingBlock, bodyBlock], {
      title: 'Attention in <ph id="T1"/>',
      title_zh: '<ph id="T1"/> 复杂度注意力',
      abstract_zh: '本文降低维度 <ph id="A1"/> 下的开销。',
    });

    const exported = exportPublicPaper(snapshot, "markdown");
    expect(exported.mime_type).toBe("text/markdown; charset=utf-8");
    expect(exported.content).not.toMatch(/<ph\b/i);
    expect(exported.content).toContain("# $O(N)$ 复杂度注意力");
    expect(exported.content).toContain("Attention in $O(N)$");
    expect(exported.content).toContain("本文降低维度 $d_k$ 下的开销。");
    expect(exported.content).toContain("## 缩放点积 `Attention`");
    expect(exported.content).toContain("$$\\mathrm{softmax}(QK^\\top / \\sqrt{d_k})V$$");
    expect(exported.content).toContain("[our code](https://example.org/code)");
    expect(exported.content).toContain("Review the bandwidth.");
  });

  it("preserves indentation in code blocks and escapes parentheses in link URLs", () => {
    const linkPh: PlaceholderItem[] = [
      { id: "L1", kind: "link", raw_html: '<a href="https://en.wikipedia.org/wiki/Attention_(ML)">Wiki</a>', summary: "Wiki", latex: null },
    ];
    expect(renderMarkdownPlaceholders('See <ph id="L1"/>', linkPh)).toBe(
      "See [Wiki](https://en.wikipedia.org/wiki/Attention_%28ML%29)",
    );

    const codeBlock = makeBlock({
      block_id: "b_code",
      kind: "passthrough",
      dom_tag: "pre",
      en_text: "def f(x):\n    return x + 1",
    });
    const exported = exportPublicPaper(makeSnapshot([codeBlock]), "markdown");
    expect(exported.content).toContain("def f(x):\n    return x + 1");
  });
});
