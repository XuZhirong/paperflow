// @vitest-environment jsdom
import { act, type ComponentProps } from "react";
import { createRoot, type Root } from "react-dom/client";
import { domAnimation, LazyMotion } from "motion/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { buildFootnoteIndex, buildFootnotePreview } from "../lib/domUtils";
import { extractSelectionAnchor } from "../lib/highlights";
import { HTML_SCROLL_STORAGE_KEY, htmlScrollMemory } from "../lib/readerMemory";
import type { Annotation, PaperBlock, PaperDetail, PaperLayoutHints, TocItem } from "../types/api";
import { HtmlReaderCanvas } from "./HtmlReaderCanvas";

const docsUrl = "https://platform.openai.com/docs/guides";

function layout(options: Partial<PaperLayoutHints>): PaperLayoutHints {
  return {
    masthead_style: "centered_academic", has_title_rules: true, block_roles: {},
    callouts: [], compact_block_ids: [], layout_version: 2, ...options,
  };
}

function block(blockId: string, enHtml: string, overrides: Partial<PaperBlock> = {}): PaperBlock {
  return {
    paper_id: "reader-test", block_id: blockId, order_index: 10, section_id: null, section_title: "",
    section_level: 1, kind: "paragraph", translatable: true, span_full_width: false, dom_tag: "p", dom_attrs: {},
    en_html: enHtml, en_text: "", en_plain: "", placeholders: [],
    draft_zh: null, draft_zh_html: null, polished_zh: null, polished_zh_html: null,
    active_zh_version: "draft", status: "draft", qa_flags: [], retry_count: 0, version: 1, updated_at: "",
    ...overrides,
  };
}

const footnote = block("b_note", `<p id="Foot:2"><span class="ltx_tag_note">2</span> Read the <a href="${docsUrl}">guide</a> and <a href="#S2">Method</a>.</p>`, {
  kind: "footnote",
  dom_attrs: { id: "Footnote2", "data-footnote-id": "Note2", "data-footnote-mark": "2" },
  draft_zh_html: "<p>2 草稿译文。</p>",
  polished_zh_html: `<p id="Foot:2">2 精译。<a href="${docsUrl}">指南</a></p>`,
  active_zh_version: "polished",
});

describe("footnote data", () => {
  it("indexes block aliases and counts only real inline references from other body blocks", () => {
    const orphan = block("b_orphan", `<p id="unlinked">Orphan <a href="#unlinked">self</a>.</p>`, { kind: "footnote" });
    const translated = block("b_zh_note", "Note in the translation", { kind: "footnote" });
    const paragraph = block("b_source", `<a href="#FOOT%3A2">2</a><a href="${docsUrl}#unlinked">External</a><span data-href="#unlinked"></span>`, {
      draft_zh_html: "<a href='#b_zh_note'>3</a>",
    });
    const index = buildFootnoteIndex([paragraph, footnote, orphan, translated]);
    for (const fragment of ["#Footnote2", "#note2", "#b_note", "#FOOT%3A2"]) {
      expect(index.resolve(fragment)).toBe(footnote);
    }
    expect(index.resolve("#%FF")).toBeUndefined();
    expect(index.referencedBlockIds).toEqual(new Set(["b_note", "b_zh_note"]));
  });

  it("shows English followed by the active translation", () => {
    const preview = (note = footnote) => buildFootnotePreview(note, "#footnote2", "2", "preview");
    const bilingual = preview();
    expect(bilingual.index).toBe("2");
    expect(bilingual.panes.map(({ lang }) => lang)).toEqual(["en", "zh"]);
    expect(bilingual.panes[0]?.html).toContain('id="preview_en_Foot:2"');
    expect(bilingual.panes[0]?.html).not.toContain("ltx_tag_note");
    expect(bilingual.panes[1]?.html).toContain('id="preview_zh_Foot:2"');
    expect(bilingual.panes[1]?.html).toContain(">精译。");
    const draftNote = { ...footnote, active_zh_version: "draft" as const };
    const draftPane = { lang: "zh", html: "<p>草稿译文。</p>" };
    expect(preview(draftNote).panes).toEqual([bilingual.panes[0], draftPane]);
    expect(preview({ ...footnote, polished_zh_html: null }).panes).toEqual([bilingual.panes[0], draftPane]);
    expect(preview({ ...footnote, polished_zh_html: null, draft_zh_html: null }).panes).toEqual([bilingual.panes[0]]);
  });

  it.each([
    { mark: "*", attributeMark: "*", tag: "", anchorText: "" },
    { mark: "†", attributeMark: "", tag: '<sup class="ltx_tag_note">†</sup>', anchorText: "" },
    { mark: "‡", attributeMark: "", tag: "", anchorText: " ‡ " },
  ])("uses $mark as the mark and preserves numeric content with a synthetic ID", ({ mark, attributeMark, tag, anchorText }) => {
    const id = "fn_b_0012_1";
    const note = block("b_symbol", `${tag}<p>1. The first item.</p>`, {
      kind: "footnote", dom_attrs: { id, "data-footnote-mark": attributeMark }, draft_zh_html: "<p>1. 第一项。</p>",
    });
    const preview = buildFootnotePreview(note, `#${id}`, anchorText, "preview");
    expect(preview.index).toBe(mark);
    expect(preview.panes[0]?.html).toContain("1. The first item.");
    expect(preview.panes[1]?.html).toContain("1. 第一项。");
  });

  it("shows a URL-only note once and secures its external link", () => {
    const urlNote = block("b_url", `<span class="ltx_tag_note">2</span><a href="${docsUrl}">${docsUrl}</a>`, {
      kind: "footnote", draft_zh_html: `<p>2 ${docsUrl}</p>`,
    });
    const { panes } = buildFootnotePreview(urlNote, "#b_url", "2", "preview");
    expect(panes).toHaveLength(1);
    expect(panes[0]?.lang).toBe("en");
    const preview = document.createElement("template");
    preview.innerHTML = panes[0]!.html;
    expect(preview.content.textContent).toBe(docsUrl);
    const link = preview.content.querySelector("a");
    expect(link?.getAttribute("href")).toBe(docsUrl);
    expect(link?.target).toBe("_blank");
    expect(link?.rel).toBe("noopener noreferrer");
  });

  it("suppresses equal prose and preserves numbers that belong to the note", () => {
    const duplicate = { ...footnote, en_html: '<sup class="ltx_note_mark">2</sup> Read the guide.',
      polished_zh_html: null, draft_zh_html: "<p>2 Read the guide.</p>" };
    expect(buildFootnotePreview(duplicate, "#footnote2", "2", "preview").panes).toHaveLength(1);
    const numeric = { ...footnote, en_html: '<p><span class="ltx_tag_note">2</span> 2 GPUs in 2025.</p>',
      polished_zh_html: "<p>2 张 GPU，于 2025 年。</p>" };
    const { panes } = buildFootnotePreview(numeric, "#footnote2", "2", "preview");
    expect(panes[0]?.html).toContain("2 GPUs in 2025.");
    expect(panes[1]?.html).toContain("2 张 GPU");
    for (const text of ["2025 results", "2.5B model", "2 GPUs", "<b>2</b>025 results"]) {
      const note = { ...footnote, en_html: `<p>${text}</p>` };
      expect(buildFootnotePreview(note, "#footnote2", "2", "preview").panes[0]?.html).toBe(note.en_html);
    }
  });
});

describe("HTML reader", () => {
  let root: Root;
  let host: HTMLDivElement;
  const scrollIntoView = vi.fn();
  const scrollTo = vi.fn();
  const rect = new DOMRect(100, 90, 60, 20);
  const method = block("b_method", '<h2 id="S2">Method</h2>', { kind: "heading" });
  const source = block("b_source", '<p>Read this first<sup><a href="#FOOT%3A2">2</a></sup><sup><a href="#other">3</a></sup>. <a href="#fig-a">Figure 1</a></p>');
  const annotated = block("b_annotated", "<p>Annotated note.</p>", { kind: "footnote", dom_attrs: { id: "other" } });
  const orphan = block("b_orphan", '<p><a id="unlinked"></a>Orphan note.</p>', { kind: "footnote" });
  const figure = block("b_figure", '<figure id="fig-a"><figcaption>Figure 1. Results</figcaption></figure>', { translatable: false });
  const blocks = [source, footnote, method, annotated, orphan, figure];
  const annotation: Annotation = {
    id: "note", paper_id: "reader-test", block_id: annotated.block_id, target_lang: "en", text_version: 1,
    start_offset: 0, end_offset: 9, selected_text: "Annotated", prefix: "", suffix: " note.", color: "yellow",
    note_md: "My note", created_at: "", updated_at: "",
  };
  const toc: TocItem[] = [{ section_id: "sec-method", first_block_id: footnote.block_id, title_en: "Method",
    title_zh: null, level: 1, translated_count: 1, total_count: 1 }];
  const paper: PaperDetail = {
    id: "reader-test", canonical_key: "reader-test", input_raw: "reader-test", input_kind: "html_url",
    title: "Footnote fixtures", title_zh: null, authors: [], abstract_en: "", abstract_zh: null,
    year: null, venue: null, arxiv_id: null, arxiv_version: null, doi: null, source_url: null,
    original_url: null, source_kind: "html_direct", active_mode: "html", available_modes: ["html"],
    pipeline_state: "completed", stage_label: "", total_blocks: blocks.length, translated_blocks: 1,
    polished_blocks: 1, failed_blocks: 0, polish_ready: true, polish_applied: true,
    reading_status: "reading", starred: false, reading_progress: 0, last_scroll_anchor: null,
    tags: [], one_line_summary: null, collection_ids: [], has_origin_pdf: false, has_mono_pdf: false,
    has_dual_pdf: false, has_tex_source: false, error_message: null, created_at: "", updated_at: "",
    origin_pdf_path: null, mono_pdf_path: null, dual_pdf_path: null, tex_source_path: null,
    scoped_css_url: null, quality_report: null, brief: null, overview: null, blog_md: null, toc, bibtex: null,
  };

  beforeEach(() => {
    vi.useFakeTimers();
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
    vi.stubGlobal("CSS", { escape: (id: string) => id });
    vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
    vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
      return this.classList.contains("pf-reader-scroll") ? new DOMRect(0, 0, 920, 600) : rect;
    });
    vi.spyOn(Element.prototype, "clientHeight", "get").mockReturnValue(600);
    vi.spyOn(Element.prototype, "scrollHeight", "get").mockReturnValue(1500);
    vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener() {}, addListener() {} }));
    vi.stubGlobal("scrollTo", scrollTo);
    Object.defineProperties(Element.prototype, {
      scrollIntoView: { configurable: true, value: scrollIntoView }, scrollTo: { configurable: true, value: scrollTo },
    });
    Object.defineProperty(Range.prototype, "getBoundingClientRect", { configurable: true, value: () => rect });
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
  });

  afterEach(() => {
    act(() => root.unmount());
    host.remove();
    Reflect.deleteProperty(Element.prototype, "scrollIntoView");
    Reflect.deleteProperty(Element.prototype, "scrollTo");
    Reflect.deleteProperty(Range.prototype, "getBoundingClientRect");
    sessionStorage.clear();
    htmlScrollMemory.clear();
    vi.clearAllMocks();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  const render = (props: Partial<ComponentProps<typeof HtmlReaderCanvas>> = {}) => {
    const noop = () => {};
    act(() => root.render(<LazyMotion features={domAnimation}>
      <HtmlReaderCanvas paper={paper} blocks={blocks} annotations={[annotation]} papers={[]} processing={null}
        layoutHints={null} retranslatingBlockIds={new Set()} pinnedBlockIds={new Set()} pinnedKeys={new Set()}
        jumpRequest={null} focusActive={false} focusFilter="all" focusItemsByBlockId={new Map()}
        currentFocusBlockId={null} focusCounter="" inlineEntries={{}}
        onOpenPaperInsight={noop} onIngestReference={async () => ({ paperId: null, existed: false })}
        onFocusPick={noop} onActiveSectionChange={noop} onReadingProgressChange={noop}
        onPersistReadingPosition={noop} onUnanchoredChange={noop} onRetranslateBlock={noop}
        onCreateAnnotation={async () => null} onAddGlossaryTerm={async () => {}}
        onAskSelection={noop} onExplainFormula={noop} onOpenInlineFormula={noop} onOpenInlineSelection={noop}
        onOpenInlineSuggest={noop} onInlineAsk={noop} onInlineRetry={noop} onInlineSaveNote={noop}
        onInlineToggleCollapse={noop} onInlineClose={noop} onTogglePinVisual={noop}
        onVisualLightboxOpenChange={noop} onResumeJob={noop} onToast={noop} {...props} />
    </LazyMotion>));
  };

  const getBlock = (id: string) => host.querySelector<HTMLElement>(`.paper-canvas .pf-block[data-block-id="${id}"]`);
  const link = (href: string) => host.querySelector<HTMLAnchorElement>(`.paper-canvas a[href="${href}"]`)!;
  const popover = () => document.querySelector<HTMLElement>(".pf-ref-popover");
  const button = (label: string) => Array.from(popover()?.querySelectorAll("button") ?? [])
    .find((node) => node.textContent === label);
  const click = (element: HTMLElement) => act(() => element.click());
  const mouse = (element: Element, type: string, relatedTarget: Element | null = null) =>
    act(() => element.dispatchEvent(new MouseEvent(type, { bubbles: true, relatedTarget })));
  const tick = (ms: number) => act(() => vi.advanceTimersByTime(ms));
  const rosterNames = ["Alice Smith", "Robin Roy", "María Gómez", "J. M. O’Neill", "Jean-Baptiste Leroux", "Sofie von Essen"];
  const legacyLines = (lines: string[]) => `<p>${lines.join('<br class="ltx_break">')}</p>`;

  it("flows older contributor lists and omits duplicate translations in old and new rosters", () => {
    const legacy = block("legacy", legacyLines(rosterNames.map((name) =>
      name === "María Gómez" ? `<a href="#maria">${name}</a>` : name)), {
      draft_zh_html: `<p>${rosterNames.join("、")}</p>`,
    });
    const current = block("current", '<div class="pf-author-roster"><span class="pf-roster-name">Alice Smith</span>' +
      '<span class="pf-roster-sep" aria-hidden="true">·</span><span class="pf-roster-name">Robin Roy</span></div>', {
      dom_attrs: { "data-pf-roster": "true" }, draft_zh: "Alice Smith，\nRobin Roy",
    });
    const translated = block("translated", legacy.en_html, {
      draft_zh_html: `<p>${rosterNames.join("; ")} 负责模型训练。</p>`,
    });
    render({ blocks: [legacy, current, translated], layoutHints: layout({ compact_block_ids: [legacy.block_id, translated.block_id] }) });

    const legacyBlock = getBlock(legacy.block_id)!;
    expect([...legacyBlock.querySelectorAll(".pf-roster-name")].map((entry) => entry.textContent?.trim()))
      .toEqual(rosterNames);
    expect(legacyBlock.querySelector('.pf-roster-name a[href="#maria"]')).not.toBeNull();
    expect(legacyBlock.querySelector("br.ltx_break")).toBeNull();
    expect(legacyBlock.querySelector('[data-lang="zh"]')).toBeNull();
    expect(getBlock(current.block_id)?.querySelectorAll(".pf-roster-name")).toHaveLength(2);
    expect(getBlock(current.block_id)?.querySelector('[data-lang="zh"]')).toBeNull();
    expect(getBlock(translated.block_id)?.querySelector('[data-lang="zh"]')?.textContent).toContain("负责模型训练。");
  });

  it.each([
    { kind: "short list", lines: rosterNames.slice(0, 5) },
    { kind: "repeated lines", lines: [...rosterNames.slice(0, 5), "ALICE Smith"] },
    { kind: "bold lead-in", lines: ['<span style="font-weight: 700">Project Contributors</span>', ...rosterNames] },
    { kind: "affiliation", lines: ["Department of Physics", "Research Group", "North Campus", "Central Building", "Third Floor", "London Office"] },
    { kind: "prompt", lines: ["Summarize the paper.", "Input: Abstract", "Output: Summary", "Format: Markdown", "Max tokens: 1024", "Send the output!"] },
    { kind: "nested code", lines: [`<span><code>${rosterNames[0]}</code></span>`, ...rosterNames.slice(1)] },
    { kind: "nested formula", lines: [`${rosterNames[0]}<span><span class="pf-math" data-latex="x"></span></span>`, ...rosterNames.slice(1)] },
  ])("keeps compact $kind blocks on separate lines", ({ lines }) => {
    const compact = block("compact", legacyLines(lines));
    render({ blocks: [compact], layoutHints: layout({ compact_block_ids: [compact.block_id] }) });
    const pane = getBlock(compact.block_id)?.querySelector('[data-lang="en"]');
    expect(pane?.querySelector(".pf-author-roster")).toBeNull();
    expect(pane?.querySelectorAll("br.ltx_break")).toHaveLength(lines.length - 1);
  });

  it("preserves mixed-script masthead text and labels the original subtitle and translation by language", () => {
    const title_zh = "MiniMax-M4：将 LLM 扩展至 2.74T";
    const front_matter = {
      subtitle: "Scaling under compute constraints", authors: [], affiliations: [], notes: [], links: [],
      date: "", keywords: [],
    };
    render({ paper: { ...paper, title: "MiniMax-M4", title_zh, front_matter } });
    expect(host.querySelector('.pf-masthead-title-en[lang="en"]')?.textContent).toBe("MiniMax-M4");
    expect(host.querySelector('.pf-masthead-subtitle[lang="en"]')?.textContent).toBe(front_matter.subtitle);
    expect(host.querySelector('.pf-masthead-title-zh[lang="zh-CN"]')?.textContent).toBe(title_zh);
  });

  it.each(["key_points", "comparison"] as const)("renders a continuous %s group with internal tools and preserves highlights", (kind) => {
    const first = block("first", "<p>Annotated insight.</p>", { draft_zh_html: "<p>研究结论。</p>" });
    const second = block("second", "<p>Supporting evidence.</p>");
    const props = {
      blocks: [first, second],
      annotations: [{ ...annotation, block_id: first.block_id, suffix: " insight." }],
      onOpenInlineSuggest: vi.fn(),
      onUnanchoredChange: vi.fn(),
    };
    render(props);
    tick(20);
    expect(getBlock(first.block_id)?.querySelector("[data-pf-hl-fallback]")?.textContent).toBe("Annotated");
    render({ ...props, layoutHints: layout({
      groups: [{ kind, title: "研究发现", block_ids: [first.block_id, second.block_id] }],
    }) });
    tick(20);

    const group = host.querySelector(".paper-canvas > .pf-layout-group-grid");
    expect(group?.querySelector(".pf-layout-group-title")?.textContent).toBe("研究发现");
    expect([...group!.querySelectorAll(".pf-block-in-grid-group")]).toEqual([
      getBlock(first.block_id), getBlock(second.block_id),
    ]);
    const controls = getBlock(first.block_id)?.querySelector(":scope > .pf-grid-block-toolbar");
    expect(controls?.querySelector(".pf-block-note-indicator")?.textContent).toBe("1");
    const explain = controls?.querySelector<HTMLButtonElement>('.pf-block-tools [aria-label="就地解读此段"]');
    expect(explain).toBeDefined();
    click(explain!);
    expect(props.onOpenInlineSuggest).toHaveBeenCalledWith(first);
    expect(getBlock(first.block_id)?.querySelector("[data-pf-hl-fallback]")?.textContent).toBe("Annotated");
    expect(getBlock(first.block_id)?.querySelector('[data-lang="zh"]')?.textContent).toBe("研究结论。");
  });

  it("keeps all three index entries, the following heading, and the bilingual theorem in manuscript order", () => {
    const entries = [1, 2, 3].map((number) => block(`item${number}`, `<p>Finding ${number}.</p>`, {
      kind: "list_item", draft_zh_html: `<p>结论 ${number}。</p>`,
    }));
    const heading = block("appendix-heading", "<h3>A.5.1 Definitions</h3>", {
      kind: "heading", section_level: 3, draft_zh_html: "<h3>A.5.1 定义与预备知识</h3>",
    });
    const theoremTitle = block("theorem-title", "<h4>Theorem 1</h4>", {
      kind: "heading", section_level: 4, dom_attrs: { callout_id: "theorem", callout_role: "title" },
      draft_zh_html: "<h4>定理 1</h4>",
    });
    const theoremBody = block("theorem-body", "<p>Proof in full.</p>", {
      kind: "theorem", dom_attrs: { callout_id: "theorem" }, draft_zh_html: "<p>完整证明。</p>",
    });
    render({ blocks: [...entries, heading, theoremTitle, theoremBody], layoutHints: layout({
      groups: [{ kind: "key_points", title: "核心贡献", block_ids: entries.map(({ block_id }) => block_id) }],
    }) });
    const group = host.querySelector(".paper-canvas > .pf-layout-group-grid")!;
    expect([...group.querySelectorAll(":scope > .pf-block-in-grid-group")]).toEqual(entries.map(({ block_id }) => getBlock(block_id)));
    expect([...group.querySelectorAll('[data-lang="zh"]')].map((node) => node.textContent)).toEqual(["结论 1。", "结论 2。", "结论 3。"]);
    expect(group.nextElementSibling).toBe(getBlock(heading.block_id));
    expect(group.nextElementSibling?.textContent).toContain("定义与预备知识");
    const callout = group.nextElementSibling?.nextElementSibling;
    expect(callout?.className).toBe("pf-callout-card");
    expect(callout?.querySelector(".pf-callout-header")?.textContent).toContain("定理 1");
    expect([...callout!.querySelectorAll(".pf-callout-body .pf-block-text")].map((node) => node.textContent))
      .toEqual(["Proof in full.", "完整证明。"]);
  });

  it("keeps source order when a group contains a gap, stale ID, reversed or repeated ID, native callout, or exhibit caption", () => {
    const first = block("a", "<p>First.</p>");
    const second = block("b", "<p>Second.</p>");
    const third = block("c", "<p>Third.</p>");
    const native = block("native", "<p>Native body.</p>", { dom_attrs: { callout_id: "box" } });
    const caption = block("cap", "<p>Figure 1: Results.</p>", { kind: "caption", en_plain: "Figure 1: Results." });
    const sourceBlocks = [first, second, third, native, caption, figure];
    render({
      blocks: sourceBlocks,
      layoutHints: layout({
        groups: [["a", "c"], ["a", "missing"], ["b", "a"], ["a", "a"], ["c", "native"], ["cap", figure.block_id]]
          .map((block_ids) => ({ kind: "comparison", block_ids })),
      }),
    });
    expect(host.querySelector(".pf-layout-group")).toBeNull();
    expect([...host.querySelectorAll<HTMLElement>(".paper-canvas .pf-block")].map(({ dataset }) => dataset.blockId))
      .toEqual(sourceBlocks.map(({ block_id }) => block_id));
    expect(getBlock(first.block_id)?.parentElement?.classList.contains("paper-canvas")).toBe(true);
    expect(getBlock(native.block_id)?.closest(".pf-callout-card")).not.toBeNull();
    expect(getBlock(caption.block_id)?.closest(".pf-exhibit-card")).toBe(getBlock(figure.block_id)?.parentElement);
  });

  it("does not let a preceding figure exhibit absorb the caption of a following algorithm block", () => {
    const figCap = block("fig_cap", "<p>Figure 2: Pipeline.</p>", { kind: "caption", en_plain: "Figure 2: Pipeline." });
    const algCap = block("alg_cap", "<p>Algorithm 1: Aspect-Ratio Resizing.</p>", {
      kind: "caption", en_plain: "Algorithm 1: Aspect-Ratio Resizing.",
    });
    const algBody = block("alg_body", '<figure class="ltx_float ltx_float_algorithm"><div class="ltx_listingline">1: x</div></figure>', {
      kind: "passthrough",
      translatable: false,
      dom_tag: "figure",
      dom_attrs: { class: "ltx_float ltx_float_algorithm", caption_text: "Algorithm 1: Aspect-Ratio Resizing." },
    });
    render({ blocks: [figure, figCap, algCap, algBody] });
    expect(getBlock(figCap.block_id)?.closest(".pf-exhibit-card")).toBe(getBlock(figure.block_id)?.parentElement);
    expect(getBlock(algCap.block_id)?.closest(".pf-exhibit-card")).toBeNull();
    expect(getBlock(algCap.block_id)?.nextElementSibling).toBe(getBlock(algBody.block_id));
  });

  it("renders steps and secondary prose in order without changing text selection offsets", () => {
    const steps = [block("step1", "<p>First step.</p>"), block("step2", "<p>Second step.</p>")];
    const details = [block("detail1", "<p>Additional context.</p>"), block("detail2", "<p>Further detail.</p>")];
    render({
      blocks: [...steps, ...details],
      layoutHints: layout({
        groups: [
          { kind: "steps", block_ids: ["step1", "step2"] },
          { kind: "secondary_detail", block_ids: ["detail1", "detail2"] },
        ],
        margin_notes: [{ block_id: "step1", label: "流程起点" }, { block_id: "missing", label: "无效边注" }],
      }),
    });
    const canvas = host.querySelector<HTMLElement>(".paper-canvas")!;
    expect([...canvas.querySelectorAll(".pf-layout-group-steps .pf-layout-step-number[aria-hidden=true]")]
      .map((element) => element.textContent)).toEqual(["1", "2"]);
    expect(canvas.querySelector(".pf-layout-group-secondary")?.textContent).toContain("Additional context.");
    expect(canvas.querySelector(".pf-layout-group-secondary")?.textContent).toContain("Further detail.");
    expect(canvas.querySelectorAll(".pf-margin-note")).toHaveLength(1);
    const step = getBlock("step1")!;
    expect(step.querySelector(":scope > .pf-margin-note")?.textContent).toBe("流程起点");
    const text = step.querySelector('.pf-block-text[data-block-id="step1"][data-lang="en"]')!;
    expect(text.textContent).toBe("First step.");
    const selection = window.getSelection()!;
    const range = document.createRange();
    range.setStart(text.querySelector("p")!.firstChild!, 6);
    range.setEnd(text.querySelector("p")!.firstChild!, 10);
    selection.removeAllRanges();
    selection.addRange(range);
    expect(extractSelectionAnchor(selection, canvas)).toMatchObject({
      blockId: "step1", targetLang: "en", startOffset: 6, endOffset: 10, selectedText: "step",
    });
    selection.removeAllRanges();
  });

  it("keeps notes reachable when their only source is replaced by structured front matter", () => {
    const legacyAuthors = block("b_authors", '<div class="ltx_authors">Author<sup><a href="#author-note">*</a></sup></div>');
    const legacySubtitle = block("b_subtitle", '<p>Paper subtitle<sup><a href="#subtitle-note">†</a></sup></p>', {
      en_plain: "Paper subtitle",
    });
    const authorNote = block("b_author_note", "Author note.", { kind: "footnote", dom_attrs: { id: "author-note" } });
    const subtitleNote = block("b_subtitle_note", "Subtitle note.", { kind: "footnote", dom_attrs: { id: "subtitle-note" } });
    const frontMatter = {
      subtitle: "Paper subtitle", authors: [{ name: "Author", affil_ids: [], marks: [] }],
      affiliations: [], notes: [], links: [], date: "", keywords: [],
    };
    const frontMatterBlocks = [legacySubtitle, legacyAuthors, method, authorNote, subtitleNote];
    render({ blocks: frontMatterBlocks, paper: { ...paper, front_matter: frontMatter } });
    expect(link("#author-note")).toBeNull();
    expect(link("#subtitle-note")).toBeNull();
    expect(getBlock(authorNote.block_id)?.textContent).toContain("Author note.");
    expect(getBlock(subtitleNote.block_id)?.textContent).toContain("Subtitle note.");

    render({ blocks: frontMatterBlocks });
    expect(getBlock(authorNote.block_id)).toBeNull();
    expect(getBlock(subtitleNote.block_id)).toBeNull();
    click(link("#author-note"));
    expect(popover()?.textContent).toContain("Author note.");
  });

  it("hides notes duplicated in the masthead while preserving annotations and footnote links", () => {
    const text = "Please send correspondence to the authors.";
    const duplicate = block("b_correspondence", `<p>${text}</p>`, {
      kind: "footnote", en_plain: text, dom_attrs: { id: "correspondence", "data-footnote-mark": "1" },
    });
    const marked = block("b_equal", "<p>† Equal&nbsp;<em>contributions.</em></p>", { kind: "footnote" });
    const other = block("b_other_note", '<p>See <a href="#correspondence">this note</a> for details.</p>', {
      kind: "footnote",
    });
    const paragraph = block("b_same_text", `<p>${text}</p>`, { en_plain: text });
    const noteBlocks = [paragraph, duplicate, marked, other];
    const frontMatter = {
      subtitle: "", authors: [], affiliations: [], links: [], date: "", keywords: [],
      notes: [" 1  PLEASE send correspondence to the authors. ", "*Equal contributions."],
    };
    const paperWithNotes = { ...paper, front_matter: frontMatter };

    render({ blocks: noteBlocks, paper: paperWithNotes, annotations: [] });
    expect(host.querySelectorAll(".pf-masthead-notes > span")).toHaveLength(2);
    expect(getBlock(duplicate.block_id)).toBeNull();
    expect(getBlock(marked.block_id)).toBeNull();
    expect(getBlock(paragraph.block_id)).not.toBeNull();
    expect(getBlock(other.block_id)).not.toBeNull();
    click(link("#correspondence"));
    expect(popover()?.dataset.refKind).toBe("footnote");
    expect(popover()?.textContent).toContain(text);
    expect(button("定位")).toBeUndefined();

    const noteAnnotation = { ...annotation, block_id: duplicate.block_id, end_offset: 6,
      selected_text: "Please", suffix: " send correspondence to the authors." };
    render({ blocks: noteBlocks, paper: paperWithNotes, annotations: [noteAnnotation] });
    expect(getBlock(duplicate.block_id)?.querySelector(".pf-block-note-indicator")?.textContent).toBe("1");
    expect(getBlock(marked.block_id)).toBeNull();

    render({ blocks: noteBlocks, annotations: [] });
    expect(host.querySelector(".pf-masthead-notes")).toBeNull();
    expect(getBlock(duplicate.block_id)).not.toBeNull();
    expect(getBlock(marked.block_id)).not.toBeNull();
  });

  it("hides referenced footnotes, keeps annotated and unlinked blocks, and preserves hover and click locking", () => {
    render();
    tick(20);
    expect(getBlock(footnote.block_id)).toBeNull();
    expect(getBlock(orphan.block_id)?.textContent).toContain("Orphan note.");
    expect(getBlock(annotated.block_id)?.querySelector("[data-pf-hl-fallback]")?.textContent).toBe("Annotated");
    expect(host.querySelector(".pf-spine-mark.annotation")).not.toBeNull();
    const reference = link("#FOOT%3A2");
    mouse(reference, "mouseover");
    tick(230);
    expect(popover()?.dataset.refKind).toBe("footnote");
    expect(popover()?.querySelector(".pf-reading-index")?.textContent).toBe("2");
    expect(popover()?.querySelector('[lang="zh"]')?.textContent).toBe("精译。指南");
    expect(button("定位")).toBeUndefined();

    mouse(reference, "mouseout");
    tick(100);
    mouse(popover()!.querySelector(`a[href="${docsUrl}"]`)!, "mouseover");
    tick(240);
    expect(popover()?.querySelector(`a[href="${docsUrl}"]`)?.getAttribute("target")).toBe("_blank");

    click(reference);
    expect(popover()?.querySelector('[lang="en"]')?.textContent?.trim()).toBe("Read the guide and Method.");
    expect(popover()?.querySelector('[lang="zh"]')?.textContent).toBe("精译。指南");
    mouse(reference, "mouseout");
    mouse(link("#other"), "mouseover", reference);
    tick(250);
    expect(popover()?.querySelector(".pf-reading-index")?.textContent).toBe("2");
    click(link("#other"));
    expect(button("定位")).toBeDefined();
    click(button("定位")!);
    expect(scrollIntoView.mock.contexts.at(-1)).toBe(getBlock(annotated.block_id));
  });

  it("tracks visible geometry and retains section references, selection and figure pins", () => {
    const onActiveSectionChange = vi.fn();
    const onReadingProgressChange = vi.fn();
    const onPersistReadingPosition = vi.fn();
    const onTogglePinVisual = vi.fn();
    render({ onActiveSectionChange, onReadingProgressChange, onPersistReadingPosition, onTogglePinVisual });
    const scroll = host.querySelector<HTMLElement>(".pf-reader-scroll")!;
    scroll.scrollTop = 450;
    act(() => scroll.dispatchEvent(new Event("scroll")));
    tick(1240);
    expect(onActiveSectionChange).toHaveBeenLastCalledWith("sec-method");
    expect(getBlock(method.block_id)?.dataset.tocHeadingId).toBe("sec-method");
    expect(onReadingProgressChange).toHaveBeenLastCalledWith(0.5);
    expect(onPersistReadingPosition).toHaveBeenLastCalledWith(paper.id, 0.5, source.block_id);

    const paragraph = getBlock(source.block_id)!.querySelector("p")!;
    const range = document.createRange();
    range.setStart(paragraph.firstChild!, 0);
    range.setEnd(paragraph.firstChild!, 4);
    const selection = window.getSelection()!;
    selection.removeAllRanges();
    selection.addRange(range);
    expect(selection.toString()).toBe("Read");
    mouse(paragraph, "mouseup");
    tick(20);
    expect(document.querySelector('[title="黄色高亮"]')).not.toBeNull();
    window.getSelection()!.removeAllRanges();

    click(link("#FOOT%3A2"));
    click(popover()!.querySelector('a[href="#S2"]')!);
    expect(popover()?.dataset.refKind).toBe("section");
    click(button("定位")!);
    expect(scrollIntoView.mock.contexts.at(-1)).toBe(getBlock(method.block_id));

    click(link("#fig-a"));
    expect(button("定位")).toBeDefined();
    click(button("钉住")!);
    expect(onTogglePinVisual).toHaveBeenCalledWith(expect.objectContaining({ blockId: figure.block_id, kind: "figure" }));
  });

  it("saves a small threshold crossing immediately and flushes the latest position on exit", () => {
    const onPersistReadingPosition = vi.fn();
    render({ paper: { ...paper, reading_status: "reading", reading_progress: 0.91 }, onPersistReadingPosition });
    const scroll = host.querySelector<HTMLElement>(".pf-reader-scroll")!;
    scroll.scrollTop = 828;
    act(() => scroll.dispatchEvent(new Event("scroll")));
    tick(20);
    expect(onPersistReadingPosition).toHaveBeenCalledExactlyOnceWith(paper.id, 0.92, source.block_id);

    scroll.scrollTop = 225;
    act(() => scroll.dispatchEvent(new Event("scroll")));
    act(() => root.render(null));
    expect(onPersistReadingPosition).toHaveBeenLastCalledWith(paper.id, 0.25, source.block_id);
    tick(1200);
    expect(onPersistReadingPosition).toHaveBeenCalledTimes(2);
  });

  it("restores a saved location at a hidden footnote to the next visible block", () => {
    sessionStorage.setItem(HTML_SCROLL_STORAGE_KEY, JSON.stringify({ [paper.id]: 420 }));
    const onReadingProgressChange = vi.fn();
    render({ paper: { ...paper, last_scroll_anchor: footnote.block_id, reading_progress: 0.4 }, onReadingProgressChange });
    tick(20);
    expect(scrollTo).not.toHaveBeenCalled();
    expect(scrollIntoView.mock.contexts.at(-1)).toBe(getBlock(method.block_id));
    expect(onReadingProgressChange).toHaveBeenLastCalledWith(0);
  });

  it("finishes restoring a session offset when a save response changes the same paper before the next frame", () => {
    htmlScrollMemory.set(paper.id, 360);
    const callbacks = {
      onReadingProgressChange: vi.fn(), onScrolledChange: vi.fn(), onPersistReadingPosition: vi.fn(),
    };
    render({ ...callbacks, paper: { ...paper, reading_progress: 0.1, last_scroll_anchor: source.block_id } });
    const scroll = host.querySelector<HTMLElement>(".pf-reader-scroll")!;
    expect(scrollTo).toHaveBeenCalledTimes(1);
    scroll.scrollTop = 360;
    render({ ...callbacks, paper: { ...paper, reading_progress: 0.4, last_scroll_anchor: method.block_id } });

    expect(scroll.style.overflowAnchor).toBe("none");
    tick(20);
    expect(scrollTo).toHaveBeenCalledTimes(2);
    expect(callbacks.onReadingProgressChange).toHaveBeenLastCalledWith(0.4);
    expect(callbacks.onScrolledChange).toHaveBeenLastCalledWith(true);
    tick(380);
    expect(scroll.style.overflowAnchor).toBe("");
  });

  it("finishes restoring the initial DB anchor across a save response", () => {
    const onReadingProgressChange = vi.fn();
    render({ onReadingProgressChange, paper: { ...paper, reading_progress: 0.4, last_scroll_anchor: method.block_id } });
    render({ onReadingProgressChange, paper: { ...paper, reading_progress: 0.6, last_scroll_anchor: source.block_id } });
    tick(20);
    expect(scrollIntoView.mock.contexts.at(-1)).toBe(getBlock(method.block_id));
    expect(onReadingProgressChange).toHaveBeenLastCalledWith(0.4);
  });

  it.each(["session", "anchor"])("saves a genuine scroll during %s restoration", (restoreFrom) => {
    if (restoreFrom === "session") htmlScrollMemory.set(paper.id, 360);
    const onPersistReadingPosition = vi.fn();
    render({ onPersistReadingPosition, paper: { ...paper, reading_progress: 0.4, last_scroll_anchor: method.block_id } });
    if (restoreFrom === "anchor") tick(20);
    expect(onPersistReadingPosition).not.toHaveBeenCalled();

    const scroll = host.querySelector<HTMLElement>(".pf-reader-scroll")!;
    act(() => {
      scroll.dispatchEvent(new WheelEvent("wheel", { deltaY: 468 }));
      scroll.scrollTop = 828;
      scroll.dispatchEvent(new Event("scroll"));
    });
    if (restoreFrom === "session") act(() => root.render(null));
    else tick(20);
    expect(onPersistReadingPosition).toHaveBeenCalledExactlyOnceWith(paper.id, 0.92, source.block_id);
    expect(htmlScrollMemory.get(paper.id)).toBe(828);
  });
});
