import type {
  AnnotationCreate, AnnotationUpdate, BootstrapResponse, DiagramResponse, FocusMapResponse, PaperDetail,
  PaperLayoutHints, PaperPatchRequest, PaperStateSnapshot, PaperSummary, PaperSort, ReadingStatus,
  PaperPipelineState, RenderMode, SearchHit, SearchResponse, Settings, SettingsUpdate,
} from "../types/api";
import type { CommunityBundle, CommunityCatalogItem } from "../types/community";
import { mapPaperSrcset } from "./assetUrl";
import { compareLibraryPapers } from "./libraryOrder";
import { isCanonicalKey } from "./notesBackup";
import { exportPublicPaper } from "./publicExport";
import { defaultPaperState, makeAnnotationId, publicStore, type PublicPaperState } from "./publicStore";
import { getCustomSource, getDataBaseUrl, getGatewayUrl, getOfficialDataUrl, getPreviewBaseUrl, getPreviewParams, isGithubLogin, readLocalValue, writeLocalValue } from "./runtime";

export interface PaperFilters {
  sort?: PaperSort;
  reading_status?: ReadingStatus;
  starred?: boolean;
  collection_id?: string;
  tag?: string;
  pipeline_state?: PaperPipelineState;
  limit?: number;
  offset?: number;
}

type PdfVariant = "origin" | "dual" | "mono";
type Preview = NonNullable<ReturnType<typeof getPreviewParams>>;
interface Edition {
  base: string;
  preview: Preview | null;
  item: CommunityCatalogItem;
  allowedFiles?: ReadonlySet<string>;
}
interface PreparedBundle {
  paper: PaperDetail;
  blocks: PaperStateSnapshot["blocks"];
  diagram: DiagramResponse | null;
  focus: FocusMapResponse | null;
  layout: PaperLayoutHints | null;
}

const SLUG = /^(?:arxiv_(?:[0-9]{4}\.[0-9]{4,5}|[a-z-]+(?:\.[a-z]{2})?__[0-9]{7})|doi_[a-f0-9]{16})$/;
const REVISION = /^[a-f0-9]{12}$/;
const ASSET = /^assets\/[a-zA-Z0-9_][a-zA-Z0-9_.-]*$/;
const THEME_KEY = "pf_public_theme";
let sessionTheme: Settings["theme"] | undefined;

function settings(): Settings {
  const theme = sessionTheme ?? readLocalValue(THEME_KEY);
  return {
    base_url: "", api_key_configured: false, api_key_preview: null, default_model: "", prescan_model: "", translate_model: "",
    polish_model: "", companion_model: "", fallback_model: "", paper_concurrency: 1,
    llm_concurrency: 1, theme: theme === "light" || theme === "dark" ? theme : "system",
    enabled_glossary_categories: [],
  };
}

function fileUrl(base: string, file: string, preview: Preview | null) {
  const url = `${base}/${file}`;
  return preview ? `${url}?${new URLSearchParams({ preview_token: preview.token })}` : url;
}

function source() {
  const preview = getPreviewParams();
  const base = preview ? getPreviewBaseUrl(preview) : getDataBaseUrl();
  return { base, preview, key: preview ? fileUrl(base, "manifest.json", preview) : base };
}

async function fetchJson<T>(url: string): Promise<T> {
  const res = await fetch(url, { credentials: "omit", redirect: "error", referrerPolicy: "no-referrer" });
  if (!res.ok) throw new Error(`社区数据暂不可用（HTTP ${res.status}）`);
  return res.json() as Promise<T>;
}

function validItem(item: CommunityCatalogItem): boolean {
  return Boolean(item && isCanonicalKey(item.canonical_key) && SLUG.test(item.slug) &&
    !item.slug.includes("..") && REVISION.test(item.revision) && typeof item.title === "string" &&
    (item.published_prefix == null || item.published_prefix === `${item.slug}/${item.revision}`));
}

function assetUrl(edition: Edition, raw?: string | null, allowBasename = false): string | null {
  if (!raw) return null;
  const path = allowBasename && !raw.includes("/") ? `assets/${raw}` : raw;
  if (!ASSET.test(path) || path.includes("..") || path.length > 255 ||
      (edition.allowedFiles && !edition.allowedFiles.has(path))) return null;
  return fileUrl(edition.base, path, edition.preview);
}

function rewriteHtml(edition: Edition, html: string): string;
function rewriteHtml(edition: Edition, html: string | null): string | null;
function rewriteHtml(edition: Edition, html: string | null): string | null {
  if (!html || !html.includes("assets/")) return html;
  const template = document.createElement("template");
  template.innerHTML = html;
  for (const el of template.content.querySelectorAll("[src], [srcset], [href], [xlink\\:href]")) {
    for (const attr of ["src", "href", "xlink:href"]) {
      const value = el.getAttribute(attr);
      if (!value?.startsWith("assets/")) continue;
      const url = assetUrl(edition, value);
      if (url) el.setAttribute(attr, url);
      else el.removeAttribute(attr);
    }
    const srcset = el.getAttribute("srcset");
    if (srcset?.includes("assets/")) {
      const mapped = mapPaperSrcset(srcset, (url) => assetUrl(edition, url));
      if (mapped) el.setAttribute("srcset", mapped);
      else el.removeAttribute("srcset");
    }
  }
  return template.innerHTML;
}

export function contributorLogin(item: Pick<CommunityCatalogItem, "contributor">): string | null {
  const login = typeof item.contributor === "string" ? item.contributor : item.contributor?.github_login;
  return isGithubLogin(login) ? login : null;
}

function renderModes(modes?: string[]): RenderMode[] {
  return (modes ?? []).filter((mode): mode is RenderMode => mode === "html" || mode === "pdf_babeldoc" || mode === "pdf_origin");
}

function summary(edition: Edition): PaperSummary {
  const { item } = edition;
  const { reading_status, reading_progress, last_scroll_anchor, last_opened_at, starred, user_rating } =
    defaultPaperState(item.canonical_key);
  const modes = renderModes(item.available_modes);
  if (!modes.length) {
    modes.push("html");
    if (item.has_origin_pdf) modes.push("pdf_origin");
    if (item.has_dual_pdf) modes.push("pdf_babeldoc");
  }
  return {
    id: item.slug, paper_id: item.slug, canonical_key: item.canonical_key,
    source_origin: "community", community_revision: item.revision, community_contributor: contributorLogin(item),
    input_raw: item.canonical_key, input_kind: item.arxiv_id ? "arxiv_id" : "doi",
    title: item.title, title_zh: item.title_zh ?? null, authors: item.authors ?? [],
    abstract_en: "", abstract_zh: null, year: item.year ?? null, venue: item.venue ?? null,
    citation_count: item.citation_count, primary_org: item.primary_org, org_domain: item.org_domain,
    icon_url: assetUrl(edition, item.icon_rel_path), icon_kind: item.icon_kind, cover_image_url: assetUrl(edition, item.cover_rel_path),
    ai_rating: item.ai_rating, arxiv_id: item.arxiv_id ?? null,
    arxiv_version: item.arxiv_version == null ? null : String(item.arxiv_version), doi: item.doi ?? null,
    source_url: null, original_url: null, source_kind: null, active_mode: modes[0] ?? "html", available_modes: modes,
    pipeline_state: item.pipeline_state ?? "completed", stage_label: "", total_blocks: 0, translated_blocks: 0,
    polished_blocks: 0, failed_blocks: 0, polish_ready: false, polish_applied: false,
    reading_status, reading_progress, last_scroll_anchor, last_opened_at, starred, user_rating,
    tags: item.tags ?? [], one_line_summary: item.one_line_summary ?? null, collection_ids: [],
    has_origin_pdf: Boolean(item.has_origin_pdf), has_dual_pdf: Boolean(item.has_dual_pdf),
    has_mono_pdf: false, has_tex_source: false, error_message: null,
    created_at: item.created_at ?? "", updated_at: item.updated_at ?? "",
  };
}

function prepare(edition: Edition, bundle: CommunityBundle): PreparedBundle {
  if (bundle.schema_version !== 1 || bundle.slug !== edition.item.slug ||
      bundle.canonical_key !== edition.item.canonical_key || bundle.revision !== edition.item.revision) {
    throw new Error("论文版本与目录不一致");
  }
  const paper_id = bundle.slug;
  const { icon_rel_path, cover_rel_path, ...fields } = bundle.paper;
  const basePaper = summary(edition);
  const paper: PaperDetail = {
    ...basePaper, ...fields, id: paper_id, paper_id, canonical_key: bundle.canonical_key,
    source_origin: "community", community_revision: bundle.revision,
    community_contributor: contributorLogin(edition.item) ?? contributorLogin(bundle),
    reading_status: basePaper.reading_status, reading_progress: 0, starred: false, user_rating: null,
    last_scroll_anchor: null, last_opened_at: null, collection_ids: [],
    icon_url: assetUrl(edition, icon_rel_path ?? edition.item.icon_rel_path),
    cover_image_url: assetUrl(edition, cover_rel_path ?? edition.item.cover_rel_path),
    origin_pdf_path: null, dual_pdf_path: null, mono_pdf_path: null, tex_source_path: null,
    has_mono_pdf: false, has_tex_source: false, scoped_css_url: null, quality_report: null,
  };
  if (!paper.available_modes?.length) paper.available_modes = basePaper.available_modes;
  const blocks = bundle.blocks.map((block) => {
    const { visual_asset, ...dom_attrs } = block.dom_attrs;
    const visual = assetUrl(edition, visual_asset, true);
    if (visual) dom_attrs.visual_asset = visual;
    return {
      ...block, paper_id, dom_attrs,
      en_html: rewriteHtml(edition, block.en_html),
      draft_zh_html: rewriteHtml(edition, block.draft_zh_html),
      polished_zh_html: rewriteHtml(edition, block.polished_zh_html),
      placeholders: block.placeholders.map((p) => ({ ...p, raw_html: rewriteHtml(edition, p.raw_html) })),
    };
  });
  const { diagram } = bundle;
  return {
    paper, blocks, diagram: diagram ? {
      ...diagram, paper_id,
      visual_html: diagram.visual_html == null ? diagram.visual_html : rewriteHtml(edition, diagram.visual_html),
    } : null,
    focus: bundle.focus_map ? { ...bundle.focus_map, paper_id } : null,
    layout: bundle.layout_hints ? { ...bundle.layout_hints, paper_id } : null,
  };
}

let active: {
  key: string;
  editions: Map<string, Edition>;
  bundles: Map<string, Promise<PreparedBundle>>;
  loaded: Map<string, PreparedBundle>;
  catalog?: Promise<Map<string, Edition>>;
} | undefined;

function cachedSource(key: string) {
  if (active?.key !== key) active = { key, editions: new Map(), bundles: new Map(), loaded: new Map() };
  return active;
}

function catalog() {
  const { key, base, preview } = source();
  const cache = cachedSource(key);
  return cache.catalog ??= (async () => {
    if (!base) {
      if (preview) throw new Error("预览网关尚未配置");
      return cache.editions;
    }
    if (preview) {
      // The Worker returns the staging index and file allowlist, with metadata in bundle.json.
      const index = await fetchJson<{ files: Record<string, unknown> }>(fileUrl(base, "manifest.json", preview));
      if (!index.files || !Object.hasOwn(index.files, "bundle.json")) throw new Error("预览尚无可读论文");
      const bundle = await fetchJson<CommunityBundle>(fileUrl(base, "bundle.json", preview));
      const item: CommunityCatalogItem = {
        ...bundle.paper, slug: bundle.slug, canonical_key: bundle.canonical_key, revision: bundle.revision,
        contributor: bundle.contributor, arxiv_version: bundle.arxiv_version,
        pipeline_state: bundle.paper.pipeline_state === "partial" ? "partial" : "completed",
        has_origin_pdf: Object.hasOwn(index.files, "origin.pdf"), has_dual_pdf: Object.hasOwn(index.files, "dual.pdf"),
      };
      if (!validItem(item)) throw new Error("预览论文格式有误");
      const edition = { base, preview, item, allowedFiles: new Set(Object.keys(index.files)) };
      const prepared = prepare(edition, bundle);
      prepared.paper.has_origin_pdf = Boolean(item.has_origin_pdf);
      prepared.paper.has_dual_pdf = Boolean(item.has_dual_pdf);
      cache.editions.set(item.slug, edition);
      cache.loaded.set(item.slug, prepared);
      cache.bundles.set(item.slug, Promise.resolve(prepared));
      return cache.editions;
    }
    const payload = await fetchJson<CommunityCatalogItem[] | {
      schema_version?: number; papers?: CommunityCatalogItem[]; items?: CommunityCatalogItem[];
    }>(`${base}/catalog.json`);
    const items = Array.isArray(payload) ? payload :
      payload && (payload.schema_version ?? 1) === 1 ? payload.papers ?? payload.items : null;
    if (!Array.isArray(items)) throw new Error("社区目录格式有误");
    for (const item of items) {
      if (!validItem(item)) continue;
      const prefix = item.published_prefix ?? `${item.slug}/${item.revision}`;
      cache.editions.set(item.slug, { base: `${base}/${prefix}`, preview, item });
    }
    return cache.editions;
  })().catch((error: unknown) => {
    cache.catalog = undefined;
    throw error;
  });
}

async function editionFor(slug: string) {
  const cache = cachedSource(source().key);
  const edition = (await catalog()).get(slug);
  if (!edition) throw new Error("论文不在当前社区书库中");
  return { edition, cache };
}

async function bundleFor(slug: string, signal?: AbortSignal): Promise<PreparedBundle> {
  signal?.throwIfAborted();
  const { edition, cache } = await editionFor(slug);
  signal?.throwIfAborted();
  let pending = cache.bundles.get(slug);
  if (!pending) {
    pending = fetchJson<CommunityBundle>(fileUrl(edition.base, "bundle.json", edition.preview))
      .then((bundle) => {
        const prepared = prepare(edition, bundle);
        cache.loaded.set(slug, prepared);
        return prepared;
      })
      .catch((error: unknown) => { cache.bundles.delete(slug); throw error; });
    cache.bundles.set(slug, pending);
  }
  const bundle = await pending;
  signal?.throwIfAborted();
  return bundle;
}

function overlay<T extends PaperSummary>(paper: T, state?: PublicPaperState): T {
  if (!state) return paper;
  const { reading_status, reading_progress, last_scroll_anchor, last_opened_at, starred, user_rating } = state;
  return { ...paper, reading_status, reading_progress, last_scroll_anchor, last_opened_at, starred, user_rating };
}

async function getPaperState(slug: string, signal?: AbortSignal): Promise<PaperStateSnapshot> {
  const { paper, blocks } = await bundleFor(slug, signal);
  const [state, notes] = await Promise.all([
    publicStore.getState(paper.canonical_key), publicStore.listAnnotations(paper.canonical_key),
  ]);
  signal?.throwIfAborted();
  return { paper: overlay(paper, state), blocks, annotations: notes.map((note) => ({ ...note, paper_id: slug })),
    active_job: null, server_time: new Date().toISOString() };
}

async function listPapers(filters: PaperFilters = {}) {
  const [editions, states] = await Promise.all([catalog(), publicStore.listStates()]);
  const cache = cachedSource(source().key);
  const byKey = new Map(states.map((state) => [state.canonical_key, state]));
  const papers = Array.from(editions.values(), (edition) => overlay(
    cache.loaded.get(edition.item.slug)?.paper ?? summary(edition), byKey.get(edition.item.canonical_key),
  )).filter((paper) =>
    (!filters.reading_status || filters.reading_status === paper.reading_status) &&
    (filters.starred === undefined || filters.starred === paper.starred) &&
    (!filters.tag || paper.tags.includes(filters.tag)) &&
    (!filters.pipeline_state || filters.pipeline_state === paper.pipeline_state) &&
    (!filters.collection_id || paper.collection_ids.includes(filters.collection_id)),
  );
  const start = filters.offset ?? 0;
  return papers.sort((a, b) => compareLibraryPapers(a, b, filters.sort ?? "recent"))
    .slice(start, filters.limit === undefined ? undefined : start + filters.limit);
}

async function updatePaper(slug: string, patch: PaperPatchRequest): Promise<PaperDetail> {
  const { paper } = await bundleFor(slug);
  const changes: Partial<PublicPaperState> = { bundle_revision: paper.community_revision ?? null };
  for (const field of ["reading_status", "reading_progress", "last_scroll_anchor", "starred", "user_rating"] as const) {
    if (patch[field] !== undefined) Object.assign(changes, { [field]: patch[field] });
  }
  if (patch.mark_opened) changes.last_opened_at = new Date().toISOString();
  return overlay(paper, await publicStore.updateState(paper.canonical_key, (state) => {
    const progress = changes.reading_progress;
    if (progress === undefined || changes.reading_status || state.reading_status === "archived" || state.reading_status === "read") return changes;
    if (progress >= 0.92) return { ...changes, reading_status: "read" };
    if (progress >= 0.05 && state.reading_status === "unread") return { ...changes, reading_status: "reading" };
    return changes;
  }));
}

async function search(query: string, options?: { paperId?: string; limit?: number; signal?: AbortSignal }): Promise<SearchResponse> {
  const term = query.trim().toLowerCase();
  const hits: SearchHit[] = [];
  const response = (): SearchResponse => ({
    query, match_mode: "like_fallback", total: hits.length,
    hits: hits.sort((a, b) => b.score - a.score).slice(0, options?.limit ?? 30),
  });
  if (!term) return response();
  const [papers, notes] = await Promise.all([listPapers(), publicStore.listAnnotations()]);
  options?.signal?.throwIfAborted();
  const notesByKey = new Map<string, typeof notes>();
  for (const note of notes) {
    const group = notesByKey.get(note.canonical_key) ?? [];
    if (!notesByKey.has(note.canonical_key)) notesByKey.set(note.canonical_key, group);
    group.push(note);
  }
  const loaded = cachedSource(source().key).loaded;
  for (const paper of papers) {
    if (options?.paperId && paper.id !== options.paperId) continue;
    const add = (text: string | null | undefined, field: SearchHit["field"], score: number, blockId: string | null = null, section = "") => {
      const index = text?.toLowerCase().indexOf(term) ?? -1;
      if (!text || index < 0) return false;
      hits.push({
        paper_id: paper.id, paper_title: paper.title, paper_title_zh: paper.title_zh, block_id: blockId,
        section_title: section, field, snippet: text.slice(Math.max(index - 60, 0), index + term.length + 100),
        score, match_mode: "like_fallback",
      });
      return true;
    };
    if (!add(paper.title_zh, "title", 5)) {
      add([paper.title, ...paper.authors, paper.canonical_key, ...paper.tags].join(" · "), "title", 5);
    }
    add(paper.one_line_summary, "overview", 2);
    if (!add(paper.abstract_zh, "abstract", 2)) add(paper.abstract_en, "abstract", 2);
    for (const block of loaded.get(paper.id)?.blocks ?? []) {
      const zh = (block.active_zh_version === "polished" ? block.polished_zh : block.draft_zh) || block.draft_zh;
      if (!add(zh, "zh", 1, block.block_id, block.section_title)) {
        add(block.en_text || block.en_plain, "en", 1, block.block_id, block.section_title);
      }
    }
    for (const note of notesByKey.get(paper.canonical_key) ?? []) {
      add(`${note.note_md} ${note.selected_text}`, "note", 3, note.block_id);
    }
  }
  return response();
}

function pdfUrl(slug: string, variant: PdfVariant): string {
  const edition = cachedSource(source().key).editions.get(slug);
  return edition && variant !== "mono" ? fileUrl(edition.base, `${variant}.pdf`, edition.preview) : "";
}

export const publicDataSource = {
  bootstrap: async (): Promise<BootstrapResponse> => ({ client_token: "", version: "", settings: settings() }),
  listPapers, getPaperState, updatePaper, search, pdfUrl,
  async updateSettings(patch: SettingsUpdate): Promise<Settings> {
    if (patch.theme) {
      sessionTheme = writeLocalValue(THEME_KEY, patch.theme) ? undefined : patch.theme;
    }
    return settings();
  },
  async getDiagram(slug: string, signal?: AbortSignal): Promise<DiagramResponse> {
    const { diagram } = await bundleFor(slug, signal);
    return diagram ?? { paper_id: slug, title: "", summary: "", mermaid_code: "", nodes: [], generated_at: "", model_used: "" };
  },
  async getFocusMap(slug: string, signal?: AbortSignal): Promise<FocusMapResponse> {
    const { focus } = await bundleFor(slug, signal);
    return focus ?? { paper_id: slug, items: [], total_translatable: 0, generated_at: "", model_used: "" };
  },
  async getPaperLayout(slug: string, signal?: AbortSignal): Promise<PaperLayoutHints> {
    const { layout } = await bundleFor(slug, signal);
    return layout ?? { paper_id: slug, masthead_style: "centered_academic", has_title_rules: true,
      block_roles: {}, callouts: [], compact_block_ids: [] };
  },
  pdfDownloadUrl(slug: string, variant: PdfVariant): string {
    const edition = cachedSource(source().key).editions.get(slug);
    const gateway = getGatewayUrl();
    if (!edition || variant === "mono") return "";
    const custom = getCustomSource();
    if (edition.preview || !gateway || (custom && custom !== getOfficialDataUrl())) return pdfUrl(slug, variant);
    return `${gateway}/download/${slug}/${edition.item.revision}/${variant}`;
  },
  async createAnnotation(slug: string, payload: AnnotationCreate) {
    const { edition } = await editionFor(slug);
    const now = new Date().toISOString();
    return publicStore.saveAnnotation({
      kind: "highlight", ...payload, id: makeAnnotationId(), paper_id: slug,
      canonical_key: edition.item.canonical_key, created_at: now, updated_at: now,
    });
  },
  async updateAnnotation(id: string, payload: AnnotationUpdate) {
    const note = await publicStore.updateAnnotation(id, payload);
    const editions = await catalog();
    const edition = Array.from(editions.values()).find(({ item }) => item.canonical_key === note.canonical_key);
    return { ...note, paper_id: edition?.item.slug ?? note.paper_id };
  },
  deleteAnnotation: publicStore.deleteAnnotation,
  async exportPaper(slug: string, fmt: "markdown" | "bibtex") {
    return exportPublicPaper(await getPaperState(slug), fmt);
  },
};
