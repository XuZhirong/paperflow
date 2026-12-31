/** TypeScript API contracts mirroring `backend/schemas.py`. */

export type InputKind =
  | "arxiv_url"
  | "arxiv_id"
  | "pdf_url"
  | "pdf_upload"
  | "html_url"
  | "doi"
  | "bookmarklet";

export type RenderMode = "html" | "pdf_babeldoc" | "pdf_origin";

export type SourceKind =
  | "arxiv_html"
  | "ar5iv_html"
  | "html_direct"
  | "pdf_only"
  | "local_pdf";

export type ReadingStatus = "unread" | "reading" | "read" | "archived";

export type PaperPipelineState =
  | "queued"
  | "resolving"
  | "prescanning"
  | "translating"
  | "polishing"
  | "completed"
  | "partial"
  | "interrupted"
  | "failed";

export type BlockKind =
  | "title"
  | "abstract"
  | "heading"
  | "paragraph"
  | "caption"
  | "footnote"
  | "list_item"
  | "theorem"
  | "blockquote"
  | "passthrough";

export type BlockStatus =
  | "pending"
  | "translating"
  | "draft"
  | "polishing"
  | "polished"
  | "failed"
  | "skipped";

export type ActiveZhVersion = "draft" | "polished";

export type JobStatus =
  | "queued"
  | "running"
  | "completed"
  | "partial"
  | "interrupted"
  | "cancelled"
  | "failed";

export type JobType =
  | "ingest_and_translate"
  | "retranslate_html"
  | "fallback_babeldoc"
  | "polish_only";

export type QualitySeverity = "ok" | "warn" | "fail";
export type QualityDecision = "html_ok" | "html_cleaned" | "fallback_babeldoc";
export type AnnotationLang = "en" | "zh";
export type AnnotationColor = "yellow" | "blue" | "green" | "pink" | "purple";
export type GlossaryCategory = "LLM" | "Agent" | "Infra" | "RecSys" | "Custom";
export type ChatScope = "paper" | "block" | "formula" | "selection" | "compare";
export type ChatRole = "user" | "assistant" | "system";
export type ThemeMode = "light" | "dark" | "system";
export type ModelStage = "prescan" | "translate" | "polish" | "companion";
export type SearchMatchMode = "fts5_trigram" | "like_fallback";
export type SearchField = "title" | "abstract" | "en" | "zh" | "note" | "overview";

export type SSEEventType =
  | "snapshot"
  | "job_progress"
  | "stage_changed"
  | "overview_ready"
  | "brief_ready"
  | "paper_meta_ready"
  | "block_translated"
  | "block_polished"
  | "block_failed"
  | "polish_ready"
  | "layout_ready"
  | "focus_ready"
  | "diagram_ready"
  | "blog_ready"
  | "paper_ready"
  | "paper_failed"
  | "resync"
  | "heartbeat";

// ---------------------------------------------------------------------------
// Blocks, Placeholders & Quality Gate
// ---------------------------------------------------------------------------

export interface PlaceholderItem {
  id: string;
  kind: "math" | "cite" | "link" | "code" | "inline_html";
  raw_html: string;
  summary: string;
  latex: string | null;
}

export interface PaperBlock {
  paper_id: string;
  block_id: string;
  order_index: number;
  section_id: string | null;
  section_title: string;
  section_level: number;
  kind: BlockKind;
  translatable: boolean;
  span_full_width: boolean;
  dom_tag: string;
  dom_attrs: Record<string, string>;

  // Immutable source columns
  en_html: string;
  en_text: string;
  en_plain: string;
  placeholders: PlaceholderItem[];

  // Mutable translation & QA columns
  draft_zh: string | null;
  draft_zh_html: string | null;
  polished_zh: string | null;
  polished_zh_html: string | null;
  active_zh_version: ActiveZhVersion;
  status: BlockStatus;
  qa_flags: string[];
  retry_count: number;
  version: number;
  updated_at: string;
}

export interface TocItem {
  section_id: string;
  title_en: string;
  title_zh: string | null;
  level: number;
  first_block_id: string | null;
  translated_count: number;
  total_count: number;
}

export interface QualityIssue {
  code: string;
  severity: QualitySeverity;
  message: string;
  count: number;
  sample: string | null;
}

export interface QualityReport {
  passed: boolean;
  decision: QualityDecision;
  source_kind: SourceKind;
  source_url: string | null;
  has_tex_source: boolean;
  math_count: number;
  empty_math_count: number;
  formula_error_count: number;
  decorative_error_count: number;
  table_count: number;
  figure_count: number;
  assets_saved: number;
  assets_failed: number;
  issues: QualityIssue[];
}

// ---------------------------------------------------------------------------
// Prescan Brief & Reader Overview
// ---------------------------------------------------------------------------

export interface BriefTerm {
  source: string;
  target: string;
  keep_english: boolean;
  note: string;
}

export interface TranslationBrief {
  domain: string;
  one_line_summary_zh: string;
  summary_zh: string;
  style_notes: string[];
  terms: BriefTerm[];
  tex_macros: Record<string, string>;
  suggested_tags: string[];
  suggested_questions?: string[];
}

export interface PaperOverview {
  one_line_summary: string;
  problem_statement: string;
  core_method: string;
  key_contributions: string[];
  key_results: string[];
  limitations: string[];
  tags: string[];
  prerequisites: string[];
}

// ---------------------------------------------------------------------------
// Papers, Jobs & SSE
// ---------------------------------------------------------------------------

export type PaperSort = "recent" | "last_read" | "rating" | "year";

export interface PaperSummary {
  source_origin?: "local" | "community";
  community_revision?: string | null;
  community_contributor?: string | null;
  community_pr_url?: string | null;
  paper_id?: string;
  id: string;
  canonical_key: string;
  input_raw: string;
  input_kind: InputKind;
  title: string;
  title_zh: string | null;
  authors: string[];
  abstract_en: string;
  abstract_zh: string | null;
  year: number | null;
  venue: string | null;
  citation_count?: number | null;
  primary_org?: string | null;
  org_domain?: string | null;
  icon_url?: string | null;
  icon_kind?: "emblem" | "org" | null;
  cover_image_url?: string | null;
  ai_rating?: number | null;
  ai_rating_reason?: string | null;
  user_rating?: number | null;
  arxiv_id: string | null;
  arxiv_version: string | null;
  doi: string | null;
  source_url: string | null;
  original_url: string | null;
  source_kind: SourceKind | null;
  active_mode: RenderMode;
  available_modes: RenderMode[];
  pipeline_state: PaperPipelineState;
  stage_label: string;
  job_progress?: number | null;
  total_blocks: number;
  translated_blocks: number;
  polished_blocks: number;
  failed_blocks: number;
  polish_ready: boolean;
  polish_applied: boolean;
  reading_status: ReadingStatus;
  starred: boolean;
  reading_progress: number;
  last_opened_at?: string | null;
  last_scroll_anchor: string | null;
  tags: string[];
  one_line_summary: string | null;
  collection_ids: string[];
  has_origin_pdf: boolean;
  has_mono_pdf: boolean;
  has_dual_pdf: boolean;
  has_tex_source: boolean;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

interface InsightLocation {
  block_id: string | null;
  section_id: string | null;
}

export interface InsightAnchor {
  label: string;
  block_id: string | null;
  section_id: string | null;
}

export interface InsightVerdict {
  headline: string;
  change: string;
  result: string;
  cost: string;
  anchors: InsightAnchor[];
}

export interface InsightAblationItem extends InsightLocation {
  component: string;
  value: number | null;
  delta: number | null;
  delta_label: string;
  role: "core_driver" | "marginal" | "regression";
  label: string;
}

export interface InsightVisual {
  mode: "ablation_chart" | "mechanism_diagram" | "none";
  title: string;
  caption: string;
  metric_name: string;
  unit: string;
  higher_is_better: boolean;
  baseline_label: string;
  baseline_value: number | null;
  ablation_data: InsightAblationItem[];
  diagram_brief: string;
}

export interface InsightPoint {
  id: string;
  title: string;
  body_md: string;
  anchors: InsightAnchor[];
}

export interface InsightRealityItem {
  id: string;
  kind: "strength" | "caveat";
  point: string;
  detail: string;
  verify: string;
  anchors: InsightAnchor[];
}

export interface InsightReadingPointer extends InsightAnchor {
  why: string;
}

export interface InsightAction {
  takeaway: string;
  must_read: InsightReadingPointer[];
}

export interface PaperInsight {
  schema_version: number;
  verdict: InsightVerdict;
  visual: InsightVisual;
  insights: InsightPoint[];
  reality_check: InsightRealityItem[];
  action: InsightAction;
}

export interface BlogGenerateResponse {
  blog_md: string;
  insight?: PaperInsight | null;
}

export interface FrontMatterAuthor {
  name: string;
  affil_ids: string[];
  marks: string[];
}

export interface FrontMatterAffiliation {
  id: string;
  name: string;
}

export type FrontMatterLinkKind =
  | "github"
  | "huggingface"
  | "modelscope"
  | "project"
  | "dataset"
  | "demo"
  | "email"
  | "other";

export interface FrontMatterLink {
  kind: FrontMatterLinkKind;
  label: string;
  url: string;
}

export interface PaperFrontMatter {
  subtitle: string;
  authors: FrontMatterAuthor[];
  affiliations: FrontMatterAffiliation[];
  notes: string[];
  links: FrontMatterLink[];
  date: string;
  keywords: string[];
}

export interface PaperDetail extends PaperSummary {
  front_matter?: PaperFrontMatter | null;
  suggested_questions?: string[];
  origin_pdf_path: string | null;
  mono_pdf_path: string | null;
  dual_pdf_path: string | null;
  tex_source_path: string | null;
  scoped_css_url: string | null;
  quality_report: QualityReport | null;
  brief: TranslationBrief | null;
  overview: PaperOverview | null;
  blog_md: string | null;
  insight?: PaperInsight | null;
  toc: TocItem[];
  bibtex: string | null;
}

export interface JobState {
  id: string;
  paper_id: string;
  job_type: JobType;
  status: JobStatus;
  stage: string;
  stage_label: string;
  progress: number;
  total_steps: number;
  completed_steps: number;
  failed_steps: number;
  error_message: string | null;
  payload: Record<string, unknown>;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  updated_at: string;
}

export interface SSEEvent {
  event: SSEEventType;
  paper_id: string;
  job_id: string | null;
  seq: number;
  timestamp: string;
  data: Record<string, unknown>;
}

// ---------------------------------------------------------------------------
// Annotations, Collections, Glossary & Settings
// ---------------------------------------------------------------------------

export interface AnnotationBase {
  block_id: string;
  kind?: "highlight" | "insight";
  target_lang: AnnotationLang;
  text_version: number;
  start_offset: number;
  end_offset: number;
  selected_text: string;
  prefix: string;
  suffix: string;
  color: AnnotationColor;
  note_md: string;
}

export type AnnotationCreate = AnnotationBase;

export interface AnnotationUpdate {
  color?: AnnotationColor;
  note_md?: string;
  start_offset?: number;
  end_offset?: number;
  text_version?: number;
}

export interface Annotation extends AnnotationBase {
  id: string;
  paper_id: string;
  created_at: string;
  updated_at: string;
}

export interface PaperStateSnapshot {
  paper: PaperDetail;
  active_job: JobState | null;
  blocks: PaperBlock[];
  annotations: Annotation[];
  server_time: string;
}

export interface CollectionCreate {
  name: string;
  description?: string;
  color?: string;
  icon?: string;
}

export interface CollectionUpdate {
  name?: string;
  description?: string;
  color?: string;
  icon?: string;
}

export interface Collection {
  id: string;
  name: string;
  description: string;
  color: string;
  icon: string;
  paper_count: number;
  created_at: string;
  updated_at: string;
}

export interface GlossaryTermCreate {
  category?: GlossaryCategory;
  source: string;
  target?: string;
  keep_english?: boolean;
  enabled?: boolean;
  note?: string;
}

export interface GlossaryTermUpdate {
  category?: GlossaryCategory;
  source?: string;
  target?: string;
  keep_english?: boolean;
  enabled?: boolean;
  note?: string;
}

export interface GlossaryTerm {
  id: number;
  category: GlossaryCategory;
  source: string;
  target: string;
  keep_english: boolean;
  enabled: boolean;
  is_builtin: boolean;
  note: string;
  created_at: string;
}

export interface Settings {
  community_source_url?: string;
  community_gateway_url?: string;
  base_url: string;
  api_key_configured: boolean;
  api_key_preview?: string | null;
  default_model: string;
  prescan_model: string;
  translate_model: string;
  polish_model: string;
  companion_model: string;
  fallback_model: string;
  paper_concurrency: number;
  llm_concurrency: number;
  theme: ThemeMode;
  enabled_glossary_categories: GlossaryCategory[];
}

export type SettingsUpdate = Partial<Omit<Settings, "api_key_configured" | "api_key_preview">> & {
  api_key?: string;
};

// ---------------------------------------------------------------------------
// AI Companion Chat & Cross-Paper Comparison
// ---------------------------------------------------------------------------

export interface ChatCitation {
  paper_id: string;
  block_id: string | null;
  section_title: string;
  excerpt: string;
}

export interface ChatMessage {
  id: string;
  thread_id: string;
  role: ChatRole;
  content_md: string;
  citations: ChatCitation[];
  model_used: string | null;
  created_at: string;
}

export interface ChatThread {
  id: string;
  paper_id: string | null;
  scope: ChatScope;
  anchor_block_id: string | null;
  title: string;
  paper_ids: string[];
  created_at: string;
  updated_at: string;
}

export interface ChatSendRequest {
  thread_id?: string | null;
  paper_id: string;
  scope?: ChatScope;
  block_id?: string | null;
  selected_text?: string | null;
  formula_latex?: string | null;
  question: string;
  ref_block_ids?: string[];
  current_section_title?: string | null;
}

export interface ChatSendResponse {
  thread: ChatThread;
  user_message: ChatMessage;
  assistant_message: ChatMessage;
}

export interface FormulaExplainRequest {
  paper_id: string;
  block_id?: string | null;
  latex: string;
  surrounding_text?: string;
}

export interface FormulaExplainResponse {
  latex: string;
  explanation_md: string;
  symbols: Array<Record<string, string>>;
  macros_used: Record<string, string>;
}

// ---------------------------------------------------------------------------
// Ingestion, Bookmarklet, Search & Miscellaneous API Payloads
// ---------------------------------------------------------------------------

export interface PaperIngestRequest {
  inputs: string[];
  collection_id?: string | null;
  tags?: string[];
  force_retranslate?: boolean;
}

export interface PaperIngestResultItem {
  input_raw: string;
  paper_id: string | null;
  job_id: string | null;
  deduplicated: boolean;
  status: "queued" | "existing" | "error";
  error: string | null;
}

export interface PaperIngestResponse {
  items: PaperIngestResultItem[];
}

export interface ReferenceResolveRequest {
  title?: string;
  authors?: string;
  year?: string;
  venue?: string;
  arxiv_id?: string | null;
  doi?: string | null;
  url?: string | null;
  raw_text?: string;
}

export interface ReferenceResolveResponse {
  arxiv_id: string | null;
  arxiv_url: string | null;
  pdf_url: string | null;
  landing_url: string | null;
  doi: string | null;
  preferred_url: string | null;
  preferred_label: string;
  ingest_input: string | null;
  existing_paper_id: string | null;
  existing_paper_title: string | null;
  source: "parsed" | "library" | "arxiv" | "openalex" | "crossref" | "none";
}

export interface PaperPatchRequest {
  mark_opened?: boolean;
  user_rating?: number | null;
  reading_status?: ReadingStatus;
  starred?: boolean;
  reading_progress?: number;
  last_scroll_anchor?: string | null;
  active_mode?: RenderMode;
  tags?: string[];
  title_zh?: string | null;
}

export interface ApplyPolishRequest {
  block_ids?: string[] | null;
}

export interface RetranslateBlockRequest {
  hint?: string | null;
  model_override?: string | null;
}

export interface BookmarkletPayload {
  url: string;
  title?: string | null;
  token?: string | null;
  auto_start?: boolean;
  selected_text?: string | null;
}

export interface SearchHit {
  paper_id: string;
  paper_title: string;
  paper_title_zh: string | null;
  block_id: string | null;
  section_title: string;
  field: SearchField;
  snippet: string;
  score: number;
  match_mode: SearchMatchMode;
}

export interface SearchResponse {
  query: string;
  match_mode: SearchMatchMode;
  total: number;
  hits: SearchHit[];
}

export interface ExportResponse {
  filename: string;
  mime_type: string;
  content: string;
}

export interface ModelInfo {
  id: string;
  owned_by: string;
}

export interface HealthResponse {
  status: "ok";
  version: string;
  db_ready: boolean;
  babeldoc_ready: boolean;
  active_jobs: number;
}

export interface BootstrapResponse {
  client_token: string;
  version: string;
  settings: Settings;
}

// ---------------------------------------------------------------------------
// AI-Native Reading Capabilities (Inline Explain, Smart Focus, Diagram, Omni-Ask)
// ---------------------------------------------------------------------------

export interface InlineTurn {
  role: "user" | "assistant";
  content: string;
}

export interface InlineExplainRequest {
  paper_id: string;
  block_id: string;
  selected_text?: string | null;
  formula_latex?: string | null;
  question?: string | null;
  history?: InlineTurn[];
}

export interface InlineExplainResponse {
  answer_md: string;
  key_takeaway: string;
  followups: string[];
  symbols: Array<Record<string, string>>;
  model_used: string;
}

export interface SuggestQuestionsRequest {
  paper_id: string;
  block_id: string;
  selected_text?: string | null;
  formula_latex?: string | null;
}

export interface SuggestQuestionsResponse {
  questions: string[];
  model_used: string;
}

export type FocusCategory = "core_innovation" | "key_method" | "key_result" | "limitation";

export interface FocusBlockItem {
  block_id: string;
  category: FocusCategory;
  reason: string;
}

export interface FocusMapResponse {
  paper_id: string;
  items: FocusBlockItem[];
  total_translatable: number;
  generated_at: string;
  model_used: string;
}

export interface DiagramNodeInfo {
  section_title?: string | null;
  id: string;
  label: string;
  detail: string;
  block_id: string | null;
}

export interface DiagramResponse {
  paper_id: string;
  title: string;
  summary: string;
  mermaid_code: string;
  visual_kind?: "interactive_html" | "mermaid";
  visual_html?: string;
  nodes: DiagramNodeInfo[];
  generated_at: string;
  updated_at?: string;
  model_used: string;
}

export interface LibraryCitation {
  paper_id: string;
  paper_title: string;
  block_id: string | null;
  section_title: string | null;
  excerpt: string;
}

export interface AskLibraryRequest {
  question: string;
  current_paper_id?: string | null;
  limit_papers?: number;
  history?: InlineTurn[];
}

export interface AskLibraryResponse {
  answer_md: string;
  citations: LibraryCitation[];
  matched_paper_count: number;
  context_paper_count?: number;
  followups: string[];
  model_used: string;
}

export interface ModelTestRequest {
  base_url: string;
  api_key?: string;
}

// ---------------------------------------------------------------------------
// PDF-Aligned Editorial Layout & LLM Dynamic Layout Hints
// ---------------------------------------------------------------------------

export type LayoutCalloutStyle = "key_takeaway" | "contribution" | "finding" | "note";

export interface LayoutCalloutItem {
  block_id: string;
  style: LayoutCalloutStyle;
  badge: string;
}

export type LayoutGroupKind = "key_points" | "steps" | "comparison" | "secondary_detail";

export interface LayoutBlockGroup {
  block_ids: string[];
  kind: LayoutGroupKind;
  title?: string;
}

export interface LayoutMarginNote {
  block_id: string;
  label: string;
}

export interface PaperLayoutHints {
  paper_id?: string;
  masthead_style: "centered_academic" | "editorial_left";
  has_title_rules: boolean;
  column_count?: number;
  body_font_family?: "serif" | "sans";
  block_roles: Record<string, string>;
  callouts: LayoutCalloutItem[];
  compact_block_ids: string[];
  layout_version?: number;
  groups?: LayoutBlockGroup[];
  margin_notes?: LayoutMarginNote[];
  summary_notes?: string | null;
  llm_enriched?: boolean;
  generated_at?: string | null;
  model_used?: string | null;
}

// ---------------------------------------------------------------------------
// Discover Plaza (`发现`)
// ---------------------------------------------------------------------------

export type DiscoverFeedChannel = "all" | "hf" | "alphaxiv" | "venue" | "hn";
export type DiscoverChannel = DiscoverFeedChannel | "community";
export type DiscoverWindow = "1d" | "7d" | "30d";
export type DiscoverVenue =
  | "ICLR" | "NeurIPS" | "ICML" | "ACL" | "CVPR" | "EMNLP" | "AAAI" | "COLM"
  | "ECCV" | "ICCV" | "MLSys" | "KDD" | "WWW" | "SIGIR" | "RecSys";
export type DiscoverTier = "all" | "oral" | "spotlight" | "poster";
export type DiscoverSort = "hot" | "relevance" | "newest";
export type DiscoverLocalState = "none" | "queued" | "processing" | "ready" | "failed";
export type DiscoverSourceId = "hf" | "alphaxiv" | "venue" | "hn" | "github" | "media" | "arxiv" | "openalex";
export type DiscoverItemKind = "paper" | "article";
export type DiscoverCommunitySubsource = "all" | "github" | "hn" | "media";
export type DiscoverVenueTier = "oral" | "spotlight" | "poster";

export interface DiscoverSourceBadge {
  source: DiscoverSourceId;
  label: string;
  url: string | null;
  score: number | null;
  comments: number | null;
}

export interface DiscoverPaperItem {
  canonical_key: string;
  item_kind: DiscoverItemKind;
  arxiv_id: string | null;
  title: string;
  title_zh: string | null;
  tldr_zh: string | null;
  abstract: string;
  abstract_zh: string | null;
  authors: string[];
  primary_org: string | null;
  org_icon_url: string | null;
  published_at: string | null;
  year: number | null;
  venue_label: string | null;
  venue_tier: DiscoverVenueTier | null;
  topics: string[];
  github_url: string | null;
  code_url?: string | null;
  github_stars: number | null;
  pdf_url: string | null;
  paper_url: string | null;
  sources: DiscoverSourceBadge[];
  hot_score: number;
  relevance_score: number | null;
  relevance_reason: string | null;
  enriched: boolean;
  local_paper_id: string | null;
  local_state: DiscoverLocalState;
  local_progress: number | null;
}

export interface DiscoverSourceWarning {
  source: DiscoverSourceId;
  message: string;
}

export interface DiscoverVenueOption {
  venue: DiscoverVenue;
  years: number[];
  default_year: number;
}

export interface DiscoverFeedResponse {
  channel: DiscoverFeedChannel;
  items: DiscoverPaperItem[];
  total_count?: number;
  all_count?: number;
  offset?: number;
  has_more?: boolean;
  tier_counts?: Partial<Record<DiscoverVenueTier, number>>;
  fetched_at: string | null;
  stale: boolean;
  refreshing: boolean;
  source_warnings: DiscoverSourceWarning[];
  interests: string[];
  profile_hash: string;
  available_venues: DiscoverVenueOption[];
  available_tiers: DiscoverVenueTier[];
  llm_available: boolean;
}

export interface DiscoverEnrichInputItem {
  canonical_key: string;
  title: string;
  abstract: string;
  topics: string[];
  venue_label: string | null;
}

export interface DiscoverEnrichRequest {
  mode: "card" | "detail";
  items: DiscoverEnrichInputItem[];
}

export interface DiscoverEnrichmentData {
  canonical_key: string;
  title_zh: string | null;
  tldr_zh: string | null;
  abstract_zh: string | null;
  tags: string[];
  relevance_score: number | null;
  relevance_reason: string | null;
}

export interface DiscoverEnrichResponse {
  items: Record<string, DiscoverEnrichmentData>;
  llm_available: boolean;
  profile_hash: string;
}

export interface DiscoverInterestsResponse {
  interests: string[];
  profile_hash: string;
}

export interface DiscoverImportRequest {
  canonical_key: string;
  item_kind?: DiscoverItemKind;
  arxiv_id?: string | null;
  paper_url?: string | null;
  pdf_url?: string | null;
  title?: string | null;
  authors?: string[];
  abstract?: string | null;
  year?: number | null;
  venue?: string | null;
}

export interface DiscoverImportResponse {
  paper_id: string;
  job_id: string | null;
  state: DiscoverLocalState;
  deduplicated: boolean;
  canonical_key: string;
  resolved_arxiv_id: string | null;
}
