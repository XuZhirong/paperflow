import type { AnnotationBase, PaperBlock, PaperDetail, PaperLayoutHints, DiagramResponse, FocusMapResponse, ReadingStatus } from "./api";

interface Contributor {
  github_login: string | null;
  submitted_at: string;
  app_version: string;
  models_used?: Record<string, string> | null;
}

interface AssetPaths {
  icon_rel_path?: string | null;
  cover_rel_path?: string | null;
}

export interface CommunityFile {
  path: string;
  size: number;
  sha256: string;
  content_type: string;
}

export interface CommunityCatalogItem extends AssetPaths {
  canonical_key: string;
  slug: string;
  revision: string;
  contributor: Contributor | { github_login: string | null } | string | null;
  title: string;
  title_zh?: string | null;
  arxiv_id?: string | null;
  arxiv_version?: string | number | null;
  doi?: string | null;
  ai_rating?: number | null;
  one_line_summary?: string | null;
  authors?: string[];
  year?: number | null;
  venue?: string | null;
  citation_count?: number | null;
  tags?: string[];
  primary_org?: string | null;
  org_domain?: string | null;
  icon_kind?: "emblem" | "org" | null;
  has_origin_pdf?: boolean;
  has_dual_pdf?: boolean;
  pipeline_state?: "completed" | "partial";
  available_modes?: string[];
  created_at?: string;
  updated_at?: string;
  files?: CommunityFile[] | null;
  published_prefix?: string | null;
}

type PrivatePaperField =
  | "id" | "input_raw" | "input_kind" | "stage_label" | "reading_status" | "starred"
  | "reading_progress" | "last_scroll_anchor" | "collection_ids" | "has_mono_pdf" | "has_tex_source"
  | "error_message" | "origin_pdf_path" | "mono_pdf_path" | "dual_pdf_path" | "tex_source_path"
  | "scoped_css_url" | "quality_report";

export interface CommunityBundle {
  schema_version: 1;
  canonical_key: string;
  slug: string;
  revision: string;
  arxiv_version: string | null;
  exported_at: string;
  contributor: Contributor;
  paper: Omit<PaperDetail, PrivatePaperField> & AssetPaths;
  blocks: Omit<PaperBlock, "paper_id">[];
  diagram: Omit<DiagramResponse, "paper_id"> | null;
  layout_hints: Omit<PaperLayoutHints, "paper_id"> | null;
  focus_map: Omit<FocusMapResponse, "paper_id"> | null;
}

export interface CommunityCatalogResponse {
  configured: boolean;
  reachable: boolean;
  items: CommunityCatalogItem[];
  error: string | null;
}

export interface CommunityCheckItem {
  input: string;
  status: "local_existing" | "community_hit" | "miss";
  canonical_key?: string;
  paper_id?: string;
  slug?: string;
  revision?: string;
  arxiv_version?: string | number;
  contributor?: string | null;
  title?: string;
  title_zh?: string;
  ai_rating?: number;
  one_line_summary?: string;
}

export interface CommunityImportResult {
  status: "imported" | "existing" | "upgraded";
  paper_id: string;
}

export interface CommunityGithubStatus {
  connected: boolean;
  login: string | null;
  avatar_url: string | null;
  oauth_configured: boolean;
}

export interface CommunityDeviceStart {
  device_code: string;
  user_code: string;
  verification_uri: string;
  expires_in: number;
  interval: number;
}

export interface CommunityDevicePoll {
  status: "authorization_pending" | "slow_down" | "expired_token" | "access_denied" | "connected";
  interval: number | null;
  connected: boolean;
  login: string | null;
  avatar_url: string | null;
}

export type DualPdfStatus = "ready" | "generating" | "missing" | "unavailable";

export interface CommunitySharePreview {
  eligible: boolean;
  reason: string | null;
  canonical_key: string | null;
  slug: string | null;
  arxiv_version: string | null;
  existing_community_version: string | number | null;
  version_action: "new" | "upgrade" | "same" | "downgrade";
  estimated_size_bytes: number;
  stripped_private_counts: { annotations: number; chats: number };
  dual_pdf_status?: DualPdfStatus;
}

export interface CommunityShareResult {
  pr_number: number;
  pr_url: string;
  branch: string;
  slug: string;
  revision: string;
}

export interface CommunityShareProgress {
  phase: "export" | "presign" | "upload" | "pr";
  label: string;
  progress: number;
  uploaded_bytes?: number;
  total_bytes?: number;
  uploaded_files?: number;
  total_files?: number;
}

export interface BackupAnnotation extends AnnotationBase {
  id?: string | null;
  canonical_key?: string | null;
  paper_id?: string;
  created_at?: string;
  updated_at?: string;
}

export interface BackupPaperState {
  canonical_key: string;
  reading_status?: ReadingStatus | null;
  reading_progress?: number | null;
  last_scroll_anchor?: string | null;
  starred?: boolean | null;
  user_rating?: number | null;
  updated_at?: string;
  annotations?: BackupAnnotation[];
  // The local importer ignores these browser-only fields.
  last_opened_at?: string | null;
  bundle_revision?: string | null;
}

export interface NotesBackup {
  schema_version: 1 | 2;
  paper_states: BackupPaperState[];
  annotations: BackupAnnotation[];
}

export interface NotesImportResult {
  matched_papers: number;
  missing_papers: number;
  updated_papers: number;
  imported_annotations: number;
  skipped_annotations: number;
}
