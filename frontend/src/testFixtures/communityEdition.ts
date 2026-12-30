import type { Annotation, PaperBlock } from "../types/api";
import type { CommunityBundle, CommunityCatalogItem } from "../types/community";

export const data = "https://data.example.com/published";
export const gateway = "https://gw.example.com";
export const edition: CommunityCatalogItem = {
  slug: "arxiv_2601.12345", revision: "0a1b2c3d4e5f", canonical_key: "arxiv:2601.12345", arxiv_id: "2601.12345",
  arxiv_version: "v2", title: "A paper about transient attention", title_zh: "瞬态注意力",
  contributor: "alice", authors: ["Alice Example"], tags: ["Transformer"],
  icon_rel_path: "assets/icon.webp", cover_rel_path: "assets/cover.webp", has_origin_pdf: true, has_dual_pdf: true,
};
export const prefix = `${edition.slug}/${edition.revision}`;
export const base = `${data}/${prefix}`;
export const block: Omit<PaperBlock, "paper_id"> = {
  block_id: "b_0001", order_index: 0, section_id: "method", section_title: "Method", section_level: 1,
  kind: "paragraph", translatable: true, span_full_width: false, dom_tag: "p",
  dom_attrs: { visual_asset: "figure.webp" }, en_html: '<p>Transient windowing uses this chart.</p><img src="assets/figure.webp">',
  en_text: "Transient windowing uses this chart.", en_plain: "Transient windowing uses this chart.",
  placeholders: [{ id: "P1", kind: "inline_html", summary: "", raw_html: '<img srcset="assets/figure.webp 1x, assets/twice.webp 2x">', latex: null }],
  draft_zh: "窗口方法", draft_zh_html: '<p>窗口方法</p><svg><image xlink:href="assets/figure.webp"></image></svg>',
  polished_zh: "瞬态开窗", polished_zh_html: '<img src="assets/polished.webp">',
  active_zh_version: "draft", status: "draft", qa_flags: [], retry_count: 0, version: 1, updated_at: "2026-12-30",
};
export const bundle: CommunityBundle = {
  schema_version: 1, slug: edition.slug, revision: edition.revision, canonical_key: edition.canonical_key,
  arxiv_version: "v2", contributor: { github_login: "alice", submitted_at: "2026-12-30", app_version: "0.1.0" },
  exported_at: "2026-12-30", paper: {
    canonical_key: edition.canonical_key, title: edition.title, title_zh: edition.title_zh!, authors: edition.authors!,
    abstract_en: "A community edition with bilingual reading.", abstract_zh: "一份精读版示例", year: 2026, venue: null,
    doi: null, arxiv_id: edition.arxiv_id!, arxiv_version: "v2", icon_rel_path: edition.icon_rel_path,
    cover_rel_path: edition.cover_rel_path, source_url: "https://arxiv.org/abs/2601.12345", original_url: null,
    source_kind: "arxiv_html", pipeline_state: "completed", active_mode: "html",
    available_modes: ["html", "pdf_origin", "pdf_babeldoc"], has_origin_pdf: true, has_dual_pdf: true,
    total_blocks: 1, translated_blocks: 1, polished_blocks: 1, failed_blocks: 0, polish_ready: true, polish_applied: false,
    tags: edition.tags!, one_line_summary: "关于开窗机制的一篇论文", brief: null, overview: null, blog_md: null,
    toc: [], bibtex: "@article{attention, title={A paper about transient attention}}", created_at: "2026-12-30", updated_at: "2026-12-30",
  },
  blocks: [block],
  diagram: {
    title: "Mechanism", summary: "A visual explanation", mermaid_code: "",
    visual_kind: "interactive_html", visual_html: '<div class="mode-bar"><button data-mode="a">Mode</button></div><svg viewBox="0 0 400 200"><rect x="12" y="20" width="360" height="160" fill="#796d9d" /></svg>',
    nodes: [{ id: "a", label: "Windowing", detail: "", block_id: "b_0001", section_title: "Method" }],
    generated_at: "2026-12-30", model_used: "",
  },
  layout_hints: { masthead_style: "centered_academic", has_title_rules: true, block_roles: {}, callouts: [], compact_block_ids: [] },
  focus_map: { items: [{ block_id: "b_0001", category: "key_method", reason: "An explanation" }], total_translatable: 1,
    generated_at: "2026-12-30", model_used: "" },
};

export const annotation: Annotation = {
  id: "ann_1", paper_id: edition.slug, block_id: block.block_id, target_lang: "en", kind: "highlight",
  selected_text: "Transient windowing", start_offset: 0, end_offset: 19, prefix: "", suffix: " uses this chart.",
  color: "yellow", text_version: 1, note_md: "Review the bandwidth.", created_at: "2026-12-30T08:00:00Z", updated_at: "2026-12-30T08:00:00Z",
};
