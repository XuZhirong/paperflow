import { publicDataSource, type PaperFilters } from "./publicDataSource";
import type {
  CommunityCatalogResponse, CommunityCheckItem, CommunityDevicePoll, CommunityDeviceStart, CommunityGithubStatus,
  CommunityImportResult, CommunitySharePreview, CommunityShareProgress, CommunityShareResult, NotesBackup, NotesImportResult,
} from "../types/community";
import { isPublicMode, isSafeHttpUrl } from "./runtime";
export { isSafeHttpUrl } from "./runtime";
import { isPaperReady, isPipelineRunning } from "./labels";
import type {
  Annotation,
  AnnotationCreate,
  AnnotationUpdate,
  ApplyPolishRequest,
  BlogGenerateResponse,
  AskLibraryRequest,
  AskLibraryResponse,
  BookmarkletPayload,
  BootstrapResponse,
  ChatMessage,
  ChatSendRequest,
  ChatSendResponse,
  ChatThread,
  Collection,
  CollectionCreate,
  DiagramResponse,
  DiscoverCommunitySubsource,
  DiscoverEnrichInputItem,
  DiscoverEnrichmentData,
  DiscoverEnrichRequest,
  DiscoverEnrichResponse,
  DiscoverFeedChannel,
  DiscoverFeedResponse,
  DiscoverImportRequest,
  DiscoverImportResponse,
  DiscoverInterestsResponse,
  DiscoverLocalState,
  DiscoverPaperItem,
  DiscoverSort,
  DiscoverTier,
  DiscoverVenue,
  DiscoverVenueOption,
  DiscoverWindow,
  ExportResponse,
  FocusMapResponse,
  FormulaExplainRequest,
  FormulaExplainResponse,
  GlossaryCategory,
  GlossaryTerm,
  GlossaryTermCreate,
  GlossaryTermUpdate,
  InlineExplainRequest,
  InlineExplainResponse,
  JobState,
  ModelInfo,
  ModelTestRequest,
  PaperBlock,
  PaperDetail,
  PaperIngestRequest,
  PaperIngestResponse,
  PaperIngestResultItem,
  PaperLayoutHints,
  PaperPatchRequest,
  PaperStateSnapshot,
  PaperSummary,
  PaperSort,
  ReferenceResolveRequest,
  ReferenceResolveResponse,
  RetranslateBlockRequest,
  SearchResponse,
  Settings,
  SettingsUpdate,
  SuggestQuestionsRequest,
  SuggestQuestionsResponse,
} from "../types/api";

export class ApiError extends Error {
  status: number;
  detail: string;
  code?: string;

  constructor(status: number, detail: string, code?: string) {
    super(detail || `HTTP ${status}`);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.code = code;
  }
}

let inMemoryClientToken = "";
export const PAPER_INGEST_LIMIT = 50;

export function setClientToken(token: string): void {
  inMemoryClientToken = token;
}

async function request<T>(
  path: string,
  options: {
    method?: "GET" | "POST" | "PUT" | "PATCH" | "DELETE";
    body?: unknown;
    formData?: FormData;
    accept?: string;
    signal?: AbortSignal;
    parseResponse?: (response: Response) => Promise<T>;
  } = {},
): Promise<T> {
  if (isPublicMode()) throw new ApiError(405, "公开书库不提供此操作");
  const method = options.method ?? "GET";
  const headers = new Headers();
  if (options.accept) headers.set("Accept", options.accept);

  if (method !== "GET" && inMemoryClientToken) {
    headers.set("X-PF-Token", inMemoryClientToken);
  }

  let fetchBody: BodyInit | undefined;
  if (options.formData) {
    fetchBody = options.formData;
  } else if (options.body !== undefined) {
    headers.set("Content-Type", "application/json");
    fetchBody = JSON.stringify(options.body);
  }

  const res = await fetch(path, {
    method,
    headers,
    body: fetchBody,
    signal: options.signal,
    credentials: "same-origin",
  });

  if (!res.ok) {
    let detail = "";
    let code: string | undefined;
    try {
      const data = (await res.json()) as { detail?: unknown; message?: unknown; code?: unknown };
      if (typeof data.code === "string") code = data.code;
      if (typeof data.detail === "string") {
        detail = data.detail;
      } else if (Array.isArray(data.detail)) {
        const msgs = data.detail
          .map((item) => {
            if (item && typeof item === "object" && "msg" in item) {
              return String((item as { msg: unknown }).msg);
            }
            return "";
          })
          .filter(Boolean);
        detail = msgs.length > 0 ? "请求参数有误，请检查输入内容" : "";
      } else if (typeof data.message === "string") {
        detail = data.message;
      }
    } catch {
      // ignore unparseable error bodies
    }
    if (!detail) {
      if (res.status === 401 || res.status === 403) {
        detail = "鉴权失败，请检查设置中的 API Key";
      } else if (res.status === 404) {
        detail = "未找到请求的内容";
      } else if (res.status === 413) {
        detail = "内容超出大小限制";
      } else if (res.status === 429) {
        detail = "请求过于频繁，请稍后再试";
      } else if (res.status >= 500) {
        detail = "服务暂时不可用，请稍后重试";
      } else {
        detail = "请求未能完成，请稍后重试";
      }
    }
    throw new ApiError(res.status, detail, code);
  }

  if (res.status === 204) {
    return undefined as T;
  }
  if (options.parseResponse) return options.parseResponse(res);
  return (await res.json()) as T;
}

interface CommunityShareOptions {
  allowCustomGateway?: boolean;
  anonymous?: boolean;
  onProgress?: (event: CommunityShareProgress) => void;
  signal?: AbortSignal;
}

type CommunityShareEvent =
  | ({ type: "progress" } & CommunityShareProgress)
  | { type: "done"; result: CommunityShareResult }
  | { type: "error"; status?: number; detail?: string; code?: string };

async function readCommunityShare(response: Response, options?: CommunityShareOptions): Promise<CommunityShareResult> {
  const contentType = response.headers.get("Content-Type")?.toLowerCase();
  if (!contentType?.includes("text/event-stream") || !response.body) return response.json();

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  const eventSeparator = /\r?\n\r?\n/;
  let buffer = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      options?.signal?.throwIfAborted();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let separator: RegExpExecArray | null;
      while ((separator = eventSeparator.exec(buffer))) {
        const frame = buffer.slice(0, separator.index);
        buffer = buffer.slice(separator.index + separator[0].length);
        const data = frame.split(/\r?\n/).filter((line) => line.startsWith("data:"))
          .map((line) => line.replace(/^data: ?/, "")).join("\n");
        if (!data) continue;

        const event = JSON.parse(data) as CommunityShareEvent;
        if (event.type === "done") return event.result;
        if (event.type === "error") throw new ApiError(event.status ?? 502, event.detail || "提交失败，请重试", event.code);
        if (event.type === "progress") {
          const { type, ...progress } = event;
          options?.onProgress?.(progress);
        }
      }
    }
  } catch (err) {
    if (err instanceof ApiError || options?.signal?.aborted) throw err;
  } finally {
    void reader.cancel().catch(() => {});
    reader.releaseLock();
  }
  throw new ApiError(502, "分享连接已中断，请重试");
}

function qs(params: Record<string, string | number | boolean | null | undefined>): string {
  const sp = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== "") {
      sp.set(k, String(v));
    }
  }
  const s = sp.toString();
  return s ? `?${s}` : "";
}

export const api = {
  // System & Config
  bootstrap: async () => {
    if (isPublicMode()) return publicDataSource.bootstrap();
    const res = await request<BootstrapResponse>("/api/bootstrap");
    setClientToken(res.client_token);
    return res;
  },
  updateSettings: (patch: SettingsUpdate) =>
    isPublicMode() ? publicDataSource.updateSettings(patch) :
    request<Settings>("/api/settings", { method: "PATCH", body: patch }),
  testModels: (payload: ModelTestRequest) => {
    const body: ModelTestRequest =
      payload.api_key !== undefined
        ? { base_url: payload.base_url, api_key: payload.api_key }
        : { base_url: payload.base_url };
    return request<ModelInfo[]>("/api/models/test", { method: "POST", body });
  },

  // Papers & Jobs
  ingestPapers: (payload: PaperIngestRequest) =>
    request<PaperIngestResponse>("/api/papers/ingest", { method: "POST", body: payload }),
  resolveReference: (payload: ReferenceResolveRequest, signal?: AbortSignal) =>
    request<ReferenceResolveResponse>("/api/references/resolve", { method: "POST", body: payload, signal }),

  uploadPaperPdf: (file: File, options?: { collectionId?: string | null; tags?: string[] }) => {
    const fd = new FormData();
    fd.append("file", file);
    if (options?.collectionId) fd.append("collection_id", options.collectionId);
    if (options?.tags && options.tags.length > 0) fd.append("tags", options.tags.join(","));
    return request<PaperIngestResultItem>("/api/papers/upload", {
      method: "POST",
      formData: fd,
    });
  },

  submitBookmarklet: (payload: BookmarkletPayload) =>
    request<PaperIngestResultItem>("/api/papers/bookmarklet", { method: "POST", body: payload }),

  listPapers: async (filters?: PaperFilters) => {
    if (isPublicMode()) return publicDataSource.listPapers(filters);
    const list = (sort?: PaperSort) => request<PaperSummary[]>(
      `/api/papers${qs({
        sort,
        reading_status: filters?.reading_status,
        starred: filters?.starred,
        collection_id: filters?.collection_id,
        tag: filters?.tag,
        pipeline_state: filters?.pipeline_state,
        limit: filters?.limit ?? 200,
        offset: filters?.offset,
      })}`,
    );
    try {
      return await list(filters?.sort);
    } catch (error) {
      // A frontend built before the API rollout can still sort the available library locally.
      if (filters?.sort !== "last_read" || !(error instanceof ApiError) || error.status !== 422) throw error;
      return list("recent");
    }
  },

  getPaperState: (paperId: string, signal?: AbortSignal) =>
    isPublicMode() ? publicDataSource.getPaperState(paperId, signal) :
    request<PaperStateSnapshot>(`/api/papers/${encodeURIComponent(paperId)}/state`, { signal }),
  updatePaper: (paperId: string, patch: PaperPatchRequest) =>
    isPublicMode() ? publicDataSource.updatePaper(paperId, patch) :
    request<PaperDetail>(`/api/papers/${encodeURIComponent(paperId)}`, {
      method: "PATCH",
      body: patch,
    }),
  deletePaper: (paperId: string) =>
    request<{ deleted: boolean }>(`/api/papers/${encodeURIComponent(paperId)}`, { method: "DELETE" }),
  cancelPaperJob: (paperId: string) =>
    request<{ cancelled: boolean }>(`/api/papers/${encodeURIComponent(paperId)}/cancel`, { method: "POST" }),
  refreshCardMeta: (paperId: string, force = false) =>
    request<PaperDetail>(`/api/papers/${encodeURIComponent(paperId)}/refresh-card-meta?force=${force}`, {
      method: "POST",
    }),

  resumePaper: (paperId: string) =>
    request<JobState>(`/api/papers/${encodeURIComponent(paperId)}/resume`, { method: "POST" }),
  retranslatePaper: (paperId: string) =>
    request<JobState>(`/api/papers/${encodeURIComponent(paperId)}/retranslate`, { method: "POST" }),
  fallbackPdf: (paperId: string) =>
    request<JobState>(`/api/papers/${encodeURIComponent(paperId)}/fallback-pdf`, {
      method: "POST",
    }),
  applyPolish: (paperId: string, payload: ApplyPolishRequest = {}) =>
    request<{ applied_count: number }>(
      `/api/papers/${encodeURIComponent(paperId)}/apply-polish`,
      { method: "POST", body: payload },
    ),
  retranslateBlock: (
    paperId: string,
    blockId: string,
    payload: RetranslateBlockRequest = {},
  ) =>
    request<PaperBlock>(
      `/api/papers/${encodeURIComponent(paperId)}/blocks/${encodeURIComponent(blockId)}/retranslate`,
      { method: "POST", body: payload },
    ),

  exportPaper: (paperId: string, fmt: "markdown" | "bibtex") =>
    isPublicMode() ? publicDataSource.exportPaper(paperId, fmt) :
    request<ExportResponse>(`/api/papers/${encodeURIComponent(paperId)}/export/${fmt}`),

  // Search
  search: (query: string, options?: { paperId?: string; limit?: number; signal?: AbortSignal }) =>
    isPublicMode() ? publicDataSource.search(query, options) :
    request<SearchResponse>(
      `/api/search${qs({
        q: query,
        paper_id: options?.paperId,
        limit: options?.limit ?? 30,
      })}`,
      { signal: options?.signal },
    ),

  // Annotations
  createAnnotation: (paperId: string, payload: AnnotationCreate) =>
    isPublicMode() ? publicDataSource.createAnnotation(paperId, payload) :
    request<Annotation>(`/api/papers/${encodeURIComponent(paperId)}/annotations`, {
      method: "POST",
      body: payload,
    }),
  updateAnnotation: (annotationId: string, payload: AnnotationUpdate) =>
    isPublicMode() ? publicDataSource.updateAnnotation(annotationId, payload) :
    request<Annotation>(`/api/annotations/${encodeURIComponent(annotationId)}`, {
      method: "PATCH",
      body: payload,
    }),
  deleteAnnotation: (annotationId: string) =>
    isPublicMode() ? publicDataSource.deleteAnnotation(annotationId) :
    request<{ deleted: boolean }>(`/api/annotations/${encodeURIComponent(annotationId)}`, {
      method: "DELETE",
    }),

  // Collections
  listCollections: () => isPublicMode() ? Promise.resolve([] as Collection[]) : request<Collection[]>("/api/collections"),
  createCollection: (payload: CollectionCreate) =>
    request<Collection>("/api/collections", { method: "POST", body: payload }),

  // Glossary
  listGlossary: (options?: { category?: GlossaryCategory; enabledOnly?: boolean }) =>
    request<GlossaryTerm[]>(
      `/api/glossary${qs({
        category: options?.category,
        enabled_only: options?.enabledOnly,
      })}`,
    ),
  createGlossaryTerm: (payload: GlossaryTermCreate) =>
    request<GlossaryTerm>("/api/glossary", { method: "POST", body: payload }),
  updateGlossaryTerm: (termId: number, payload: GlossaryTermUpdate) =>
    request<GlossaryTerm>(`/api/glossary/${termId}`, { method: "PATCH", body: payload }),
  deleteGlossaryTerm: (termId: number) =>
    request<{ deleted: boolean }>(`/api/glossary/${termId}`, { method: "DELETE" }),

  // AI Companion, Formula Breakdown & Blog
  listChatThreads: (paperId: string) =>
    request<ChatThread[]>(`/api/papers/${encodeURIComponent(paperId)}/chat/threads`),
  listChatMessages: (threadId: string) =>
    request<ChatMessage[]>(`/api/chat/threads/${encodeURIComponent(threadId)}/messages`),
  sendChatMessage: (payload: ChatSendRequest) =>
    request<ChatSendResponse>("/api/chat/send", { method: "POST", body: payload }),
  deleteChatThread: (threadId: string) =>
    request<{ deleted: boolean }>(`/api/chat/threads/${encodeURIComponent(threadId)}`, {
      method: "DELETE",
    }),
  explainFormula: (payload: FormulaExplainRequest) =>
    request<FormulaExplainResponse>("/api/ai/formula-explain", {
      method: "POST",
      body: payload,
    }),
  generateBlog: (paperId: string, force = false) =>
    request<BlogGenerateResponse>(
      `/api/papers/${encodeURIComponent(paperId)}/blog${force ? "?force=true" : ""}`,
      {
        method: "POST",
        body: { force },
      },
    ),
  // AI-Native Reading Capabilities
  inlineExplain: (payload: InlineExplainRequest) =>
    request<InlineExplainResponse>("/api/ai/inline-explain", {
      method: "POST",
      body: payload,
    }),
  suggestQuestions: (payload: SuggestQuestionsRequest) =>
    request<SuggestQuestionsResponse>("/api/ai/suggest-questions", {
      method: "POST",
      body: payload,
    }),
  ensureSuggestedQuestions: (paperId: string, force = false) =>
    request<{ questions: string[] }>(
      `/api/papers/${encodeURIComponent(paperId)}/suggested-questions?force=${force}`,
      { method: "POST" },
    ),
  getFocusMap: (paperId: string, signal?: AbortSignal) =>
    isPublicMode() ? publicDataSource.getFocusMap(paperId, signal) :
    request<FocusMapResponse>(`/api/papers/${encodeURIComponent(paperId)}/focus`, { signal }),
  generateFocusMap: (paperId: string, force = false) =>
    request<FocusMapResponse>(
      `/api/papers/${encodeURIComponent(paperId)}/focus${force ? "?force=true" : ""}`,
      { method: "POST", body: { force } },
    ),
  getDiagram: (paperId: string, signal?: AbortSignal) =>
    isPublicMode() ? publicDataSource.getDiagram(paperId, signal) :
    request<DiagramResponse>(`/api/papers/${encodeURIComponent(paperId)}/diagram`, { signal }),
  generateDiagram: (paperId: string, force = false) =>
    request<DiagramResponse>(
      `/api/papers/${encodeURIComponent(paperId)}/diagram${force ? "?force=true" : ""}`,
      { method: "POST", body: { force } },
    ),
  askLibrary: (payload: AskLibraryRequest, signal?: AbortSignal) =>
    request<AskLibraryResponse>("/api/ai/ask-library", {
      method: "POST",
      body: payload,
      signal,
    }),

  // PDF-Aligned Editorial Layout Hints
  getPaperLayout: (paperId: string, signal?: AbortSignal) =>
    isPublicMode() ? publicDataSource.getPaperLayout(paperId, signal) :
    request<PaperLayoutHints>(`/api/papers/${encodeURIComponent(paperId)}/layout`, { signal }),

  // Discover Plaza (`发现`)
  getDiscoverFeed: (
    params: {
      channel: DiscoverFeedChannel;
      subsource?: DiscoverCommunitySubsource;
      window?: DiscoverWindow;
      venue?: DiscoverVenue;
      year?: number | null;
      tier?: DiscoverTier;
      sort?: DiscoverSort;
      refresh?: boolean;
      limit?: number;
      offset?: number;
      q?: string;
    },
    signal?: AbortSignal,
  ) =>
    request<DiscoverFeedResponse>(
      `/api/discover/feed${qs({
        channel: params.channel,
        subsource: params.channel === "hn" ? params.subsource : undefined,
        window: params.channel === "venue" ? undefined : params.window,
        venue: params.channel === "venue" ? params.venue : undefined,
        year: params.channel === "venue" ? params.year : undefined,
        tier: params.channel === "venue" ? params.tier : undefined,
        sort: params.sort,
        refresh: params.refresh ? true : undefined,
        limit: params.limit ?? 40,
        offset: params.offset && params.offset > 0 ? params.offset : undefined,
        q: params.q?.trim(),
      })}`,
      { signal },
    ),

  searchDiscover: (
    query: string,
    options?: { limit?: number; signal?: AbortSignal },
  ) =>
    request<DiscoverFeedResponse>(
      `/api/discover/search${qs({
        q: query,
        limit: options?.limit ?? 25,
      })}`,
      { signal: options?.signal },
    ),

  enrichDiscover: (payload: DiscoverEnrichRequest, signal?: AbortSignal) =>
    request<DiscoverEnrichResponse>("/api/discover/enrich", {
      method: "POST",
      body: payload,
      signal,
    }),

  updateDiscoverInterests: (interests: string[]) =>
    request<DiscoverInterestsResponse>("/api/discover/interests", {
      method: "PUT",
      body: { interests },
    }),

  importDiscoverPaper: (payload: DiscoverImportRequest) =>
    request<DiscoverImportResponse>("/api/discover/import", {
      method: "POST",
      body: payload,
    }),

  // Local community and portable backups
  getCommunityCatalog: (refresh = false) =>
    request<CommunityCatalogResponse>(`/api/community/catalog${qs({ refresh: refresh || undefined })}`),
  checkCommunity: (inputs: string[], signal?: AbortSignal) =>
    request<{ items: CommunityCheckItem[] }>("/api/community/check", { method: "POST", body: { inputs }, signal }),
  importCommunity: (slug: string, upgrade = false) =>
    request<CommunityImportResult>("/api/community/import", { method: "POST", body: { slug, upgrade } }),
  getCommunityGithubStatus: () => request<CommunityGithubStatus>("/api/community/github/status"),
  startCommunityGithubDevice: (signal?: AbortSignal) =>
    request<CommunityDeviceStart>("/api/community/github/device-start", { method: "POST", signal }),
  pollCommunityGithubDevice: (deviceCode: string, signal?: AbortSignal) =>
    request<CommunityDevicePoll>("/api/community/github/device-poll", { method: "POST", body: { device_code: deviceCode }, signal }),
  disconnectCommunityGithub: () =>
    request<CommunityGithubStatus>("/api/community/github/disconnect", { method: "DELETE" }),
  previewCommunityShare: (paperId: string) =>
    request<CommunitySharePreview>(`/api/papers/${encodeURIComponent(paperId)}/community-preview`, { method: "POST" }),
  shareCommunity: (paperId: string, options?: CommunityShareOptions | boolean) => {
    const config = typeof options === "boolean" ? { allowCustomGateway: options } : options;
    return request<CommunityShareResult>(`/api/papers/${encodeURIComponent(paperId)}/community-share`, {
      method: "POST",
      accept: config?.onProgress ? "text/event-stream, application/json" : undefined,
      signal: config?.signal,
      body: {
        allow_custom_gateway: config?.allowCustomGateway ?? false,
        anonymous: config?.anonymous ?? false,
      },
      parseResponse: (response) => readCommunityShare(response, config),
    });
  },
  importLibraryNotes: (backup: NotesBackup) =>
    request<NotesImportResult>("/api/library/import-notes", { method: "POST", body: backup }),

  // Static / Stream URL helpers
  pdfUrl: (paperId: string, variant: "origin" | "mono" | "dual") =>
    isPublicMode() ? publicDataSource.pdfUrl(paperId, variant) : `/api/papers/${encodeURIComponent(paperId)}/pdf/${variant}`,
  pdfDownloadUrl: (paperId: string, variant: "origin" | "mono" | "dual") =>
    isPublicMode() ? publicDataSource.pdfDownloadUrl(paperId, variant) :
      `/api/papers/${encodeURIComponent(paperId)}/pdf/${variant}?download=true`,
  eventsUrl: (paperId: string) => `/api/papers/${encodeURIComponent(paperId)}/events`,
};

// ---------------------------------------------------------------------------
// Discover Plaza Pure Helpers & Defaults (shared by App, HomeLibraryCanvas, DiscoverCanvas & lazy views)
// ---------------------------------------------------------------------------

export const DEFAULT_DISCOVER_VENUES: DiscoverVenueOption[] = [
  { venue: "ICLR", years: [2026, 2025, 2024], default_year: 2026 },
  { venue: "NeurIPS", years: [2026, 2025, 2024], default_year: 2026 },
  { venue: "ICML", years: [2026, 2025, 2024], default_year: 2026 },
  { venue: "ACL", years: [2026, 2025, 2024], default_year: 2026 },
  { venue: "CVPR", years: [2026, 2025, 2024], default_year: 2026 },
  { venue: "EMNLP", years: [2026, 2025, 2024], default_year: 2026 },
  { venue: "AAAI", years: [2026, 2025, 2024], default_year: 2026 },
  { venue: "COLM", years: [2026, 2025, 2024], default_year: 2026 },
  { venue: "ECCV", years: [2026, 2024, 2022], default_year: 2026 },
  { venue: "ICCV", years: [2025, 2023], default_year: 2025 },
  { venue: "MLSys", years: [2026, 2025, 2024], default_year: 2026 },
  { venue: "KDD", years: [2026, 2025, 2024], default_year: 2026 },
  { venue: "WWW", years: [2026, 2025, 2024], default_year: 2026 },
  { venue: "SIGIR", years: [2026, 2025, 2024], default_year: 2026 },
  { venue: "RecSys", years: [2026, 2025, 2024], default_year: 2026 },
];

export const BUILTIN_DISCOVER_INTERESTS = [
  "LLM",
  "Agent",
  "推理",
  "多模态",
  "Infra",
  "RL",
  "RecSys",
] as const;

export interface DiscoverEnrichmentCacheEntry {
  title_zh: string | null;
  tldr_zh: string | null;
  abstract_zh: string | null;
  tags: string[];
  relevance_score: number | null;
  relevance_reason: string | null;
  profile_hash: string;
}

export interface DiscoverResolvedStatus {
  state: DiscoverLocalState | "importing";
  paperId: string | null;
  progress: number | null;
  justCompleted: boolean;
}

const ORG_ICON_EXACT_HOSTS = new Set<string>([
  "cdn-avatars.huggingface.co",
  "huggingface.co",
  "avatars.githubusercontent.com",
  "lh3.googleusercontent.com",
  "storage.googleapis.com",
  "alphaxiv.org",
  "www.alphaxiv.org",
  "api.alphaxiv.org",
  "cdn.alphaxiv.org",
  "assets.alphaxiv.org",
  "pbs.twimg.com",
]);

const ORG_ICON_SUFFIXES = [
  ".alphaxiv.org",
  ".huggingface.co",
  ".googleusercontent.com",
] as const;

const ORG_ICON_EXTENSIONLESS_HOSTS = new Set<string>([
  "avatars.githubusercontent.com",
  "lh3.googleusercontent.com",
  "cdn-avatars.huggingface.co",
]);

const RASTER_IMAGE_EXTS = new Set<string>([
  ".png",
  ".jpg",
  ".jpeg",
  ".webp",
  ".gif",
  ".avif",
]);

export function isSafeOrgIconUrl(raw: string | null | undefined): raw is string {
  if (!isSafeHttpUrl(raw)) return false;
  try {
    const parsed = new URL(raw.trim());
    if (parsed.protocol !== "https:") return false;
    const hostname = parsed.hostname.trim().replace(/\.+$/, "").toLowerCase();
    const hostAllowed =
      ORG_ICON_EXACT_HOSTS.has(hostname) ||
      ORG_ICON_SUFFIXES.some((suffix) => hostname.endsWith(suffix));
    if (!hostAllowed) return false;

    const pathLower = parsed.pathname.toLowerCase();
    const queryLower = parsed.search.toLowerCase();
    if (
      pathLower.includes("svg") ||
      queryLower.includes("format=svg") ||
      queryLower.includes("image/svg")
    ) {
      return false;
    }

    const lastSegment = pathLower.slice(pathLower.lastIndexOf("/") + 1);
    const dotIdx = lastSegment.lastIndexOf(".");
    const ext = dotIdx > 0 ? lastSegment.slice(dotIdx) : "";
    if (ext) {
      return RASTER_IMAGE_EXTS.has(ext);
    }
    return ORG_ICON_EXTENSIONLESS_HOSTS.has(hostname);
  } catch {
    return false;
  }
}

export function formatCompactCount(value: number | null | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) return "";
  if (value >= 10000) return `${(value / 1000).toFixed(0)}k`;
  if (value >= 1000) return `${(value / 1000).toFixed(1).replace(/\.0$/, "")}k`;
  return String(Math.round(value));
}

export function formatDiscoverDate(publishedAt: string | null, year: number | null): string {
  if (publishedAt) {
    const ms = Date.parse(publishedAt);
    if (Number.isFinite(ms)) {
      const diffHours = Math.floor((Date.now() - ms) / 3_600_000);
      if (diffHours >= 0 && diffHours < 24) {
        return diffHours <= 1 ? "今天" : `${diffHours} 小时前`;
      }
      const diffDays = Math.floor(diffHours / 24);
      if (diffDays >= 1 && diffDays <= 14) {
        return `${diffDays} 天前`;
      }
      const d = new Date(ms);
      const y = d.getFullYear();
      const m = String(d.getMonth() + 1).padStart(2, "0");
      const day = String(d.getDate()).padStart(2, "0");
      return `${y}-${m}-${day}`;
    }
  }
  return year ? String(year) : "";
}

export function discoverEnrichmentInput(item: DiscoverPaperItem): DiscoverEnrichInputItem {
  return {
    canonical_key: item.canonical_key,
    title: item.title.slice(0, 512),
    abstract: item.abstract.slice(0, 8000),
    topics: item.topics.slice(0, 8),
    venue_label: item.venue_label == null ? null : Array.from(item.venue_label).slice(0, 120).join(""),
  };
}

function mergeDiscoverTopics(base: string[], extra: string[]): string[] {
  const seen = new Set<string>();
  const merged: string[] = [];
  for (const raw of [...base, ...extra]) {
    const clean = raw.trim();
    if (!clean) continue;
    const key = clean.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    merged.push(clean);
    if (merged.length >= 6) break;
  }
  return merged;
}

export function hydrateDiscoverItem(
  raw: DiscoverPaperItem,
  cache: Readonly<Record<string, DiscoverEnrichmentCacheEntry>>,
  activeProfileHash: string,
  sourceProfileHash: string,
): DiscoverPaperItem {
  const entry = cache[raw.canonical_key];
  const titleZh = entry?.title_zh ?? raw.title_zh;
  const tldrZh = entry?.tldr_zh ?? raw.tldr_zh;
  const abstractZh = entry?.abstract_zh ?? raw.abstract_zh;
  const topics =
    entry && entry.tags.length > 0 ? mergeDiscoverTopics(raw.topics, entry.tags) : raw.topics;

  const entryProfileMatches = Boolean(
    entry && (!activeProfileHash || entry.profile_hash === activeProfileHash),
  );
  const sourceProfileMatches =
    !activeProfileHash || !sourceProfileHash || sourceProfileHash === activeProfileHash;

  const relevanceScore = entryProfileMatches
    ? (entry?.relevance_score ?? (sourceProfileMatches ? raw.relevance_score : null))
    : sourceProfileMatches
      ? raw.relevance_score
      : null;
  const relevanceReason = entryProfileMatches
    ? (entry?.relevance_reason ?? (sourceProfileMatches ? raw.relevance_reason : null))
    : sourceProfileMatches
      ? raw.relevance_reason
      : null;

  return {
    ...raw,
    title_zh: titleZh,
    tldr_zh: tldrZh,
    abstract_zh: abstractZh,
    topics,
    relevance_score: relevanceScore,
    relevance_reason: relevanceReason,
    enriched: Boolean(raw.enriched || (titleZh && tldrZh)),
  };
}

export function resolveDiscoverLocalStatus(
  item: DiscoverPaperItem,
  papersById: ReadonlyMap<string, PaperSummary>,
  papersByCanonicalKey: ReadonlyMap<string, PaperSummary>,
  papersByArxivId: ReadonlyMap<string, PaperSummary>,
  processingByPaper: Readonly<Record<string, number>>,
  justCompletedPaperIds: ReadonlySet<string>,
  importingKeys: ReadonlySet<string>,
  importedKeyToPaperId: Readonly<Record<string, string>>,
  deletedPaperIds: ReadonlySet<string>,
): DiscoverResolvedStatus {
  if (item.item_kind === "article") {
    return { state: "none", paperId: null, progress: null, justCompleted: false };
  }
  const candidateId = importedKeyToPaperId[item.canonical_key] ?? item.local_paper_id;
  const mappedId = candidateId && !deletedPaperIds.has(candidateId) ? candidateId : null;
  const localPaper =
    (mappedId ? papersById.get(mappedId) : undefined) ??
    papersByCanonicalKey.get(item.canonical_key) ??
    (item.arxiv_id ? papersByArxivId.get(item.arxiv_id.toLowerCase()) : undefined);

  const paperId = localPaper?.id ?? mappedId ?? null;

  if (importingKeys.has(item.canonical_key)) {
    return { state: "importing", paperId, progress: null, justCompleted: false };
  }

  if (localPaper) {
    const livePct = processingByPaper[localPaper.id];
    if (typeof livePct === "number" || isPipelineRunning(localPaper.pipeline_state)) {
      const progress =
        typeof livePct === "number"
          ? livePct
          : typeof localPaper.job_progress === "number"
            ? Math.max(0, Math.min(100, Math.round(localPaper.job_progress * 100)))
            : null;
      return {
        state: localPaper.pipeline_state === "queued" && progress === null ? "queued" : "processing",
        paperId: localPaper.id,
        progress,
        justCompleted: false,
      };
    }
    if (isPaperReady(localPaper.pipeline_state)) {
      return {
        state: "ready",
        paperId: localPaper.id,
        progress: 100,
        justCompleted: justCompletedPaperIds.has(localPaper.id),
      };
    }
    if (localPaper.pipeline_state === "failed" || localPaper.pipeline_state === "interrupted") {
      return { state: "failed", paperId: localPaper.id, progress: null, justCompleted: false };
    }
    return { state: "queued", paperId: localPaper.id, progress: null, justCompleted: false };
  }

  if (paperId) {
    const livePct = processingByPaper[paperId];
    if (typeof livePct === "number") {
      return { state: "processing", paperId, progress: livePct, justCompleted: false };
    }
    const fallbackState: DiscoverLocalState =
      item.local_state !== "none"
        ? item.local_state
        : Object.hasOwn(importedKeyToPaperId, item.canonical_key)
          ? "queued"
          : "none";
    return {
      state: fallbackState,
      paperId,
      progress: item.local_progress !== null ? Math.round(item.local_progress) : null,
      justCompleted: justCompletedPaperIds.has(paperId),
    };
  }

  return { state: "none", paperId: null, progress: null, justCompleted: false };
}

export function mergeDiscoverEnrichmentCache(
  prev: Readonly<Record<string, DiscoverEnrichmentCacheEntry>>,
  items: Record<string, DiscoverEnrichmentData>,
  nextProfileHash: string,
): Record<string, DiscoverEnrichmentCacheEntry> {
  const entries = Object.values(items);
  if (entries.length === 0) return prev as Record<string, DiscoverEnrichmentCacheEntry>;
  const next = { ...prev };
  for (const item of entries) {
    const old = prev[item.canonical_key];
    const sameProfile = !old || !nextProfileHash || old.profile_hash === nextProfileHash;
    next[item.canonical_key] = {
      title_zh: item.title_zh ?? old?.title_zh ?? null,
      tldr_zh: item.tldr_zh ?? old?.tldr_zh ?? null,
      abstract_zh: item.abstract_zh ?? old?.abstract_zh ?? null,
      tags: item.tags.length > 0 ? item.tags : (old?.tags ?? []),
      relevance_score:
        item.relevance_score ?? (sameProfile ? (old?.relevance_score ?? null) : null),
      relevance_reason:
        item.relevance_reason ?? (sameProfile ? (old?.relevance_reason ?? null) : null),
      profile_hash: nextProfileHash || old?.profile_hash || "",
    };
  }
  return next;
}
