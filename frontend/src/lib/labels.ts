import type {
  FocusCategory,
  GlossaryCategory,
  JobState,
  PaperPipelineState,
  PaperSummary,
  SearchField,
} from "../types/api";

export const FOCUS_CATEGORY_LABELS: Record<FocusCategory, string> = {
  core_innovation: "核心创新",
  key_method: "关键方法",
  key_result: "关键结果",
  limitation: "局限性",
};

export const GLOSSARY_CATEGORIES: GlossaryCategory[] = [
  "LLM",
  "Agent",
  "Infra",
  "RecSys",
  "Custom",
];

export const CATEGORY_LABELS: Record<GlossaryCategory, string> = {
  LLM: "大模型",
  Agent: "智能体",
  Infra: "基础设施",
  RecSys: "搜广推",
  Custom: "自定义",
};

export const PAPER_DOMAIN_LABELS = {
  foundation: "基座与架构",
  reasoning_rl: "推理与强化学习",
  agent: "智能体",
  multimodal: "多模态",
  infra: "系统与基础设施",
  eval: "评测与基准",
  recsys: "搜广推",
  frontier: "跨学科与前沿",
} as const;

export type PaperDomain = keyof typeof PAPER_DOMAIN_LABELS;

const domainTagKey = (tag: string) => tag.toLowerCase().replace(/[\s_-]+/g, "");
const PAPER_DOMAIN_BY_TAG = new Map<string, PaperDomain>([["基础设施", "infra"]]);
for (const domain of Object.keys(PAPER_DOMAIN_LABELS) as PaperDomain[]) {
  PAPER_DOMAIN_BY_TAG.set(domainTagKey(domain), domain);
  PAPER_DOMAIN_BY_TAG.set(domainTagKey(PAPER_DOMAIN_LABELS[domain]), domain);
}

export function normalizePaperDomain(tag: string): PaperDomain | undefined {
  return PAPER_DOMAIN_BY_TAG.get(domainTagKey(tag));
}

const TAG_DISPLAY_MAP = new Map(Object.entries({ ...PAPER_DOMAIN_LABELS, llm: "大模型", custom: "自定义" }));

export function displayCategoryLabel(cat: GlossaryCategory): string {
  return CATEGORY_LABELS[cat] ?? cat;
}

export function displayTagLabel(tag: string): string {
  return TAG_DISPLAY_MAP.get(normalizePaperDomain(tag) ?? tag.trim().toLowerCase()) ?? tag;
}

const ORG_STOP_WORDS = new Set(["of", "the", "and", "for", "at", "in", "on", "de", "la", "van", "von"]);

export function initialsMonogram(text: string, skipOrgStopWords = false): string {
  const words = text.replace(/(\p{Ll})(\p{Lu})/gu, "$1 $2").match(/[\p{L}\p{N}]+/gu) ?? [];
  const significant = skipOrgStopWords ? words.filter((word) => !ORG_STOP_WORDS.has(word.toLowerCase())) : words;
  const initials = significant.length >= 2 ? significant : words;
  return (initials.length > 1
    ? initials.slice(0, 2).map((word) => Array.from(word)[0]).join("")
    : Array.from(initials[0] ?? "").slice(0, 2).join("")).toUpperCase();
}

export function displayDiscoverTitle(title: string): string {
  // Strip matched TeX delimiters. Unpaired, escaped and currency dollars stay in the title.
  return title.replace(/(?<![\\$])\$\$([^$\r\n]+)(?<!\\)\$\$(?!\$)|(?<![\\$])\$(?![$\s])([^$\r\n]*?[^$\\\s])\$(?![$\p{N}])/gu,
    (_, displayMath: string | undefined, inlineMath: string) => displayMath?.trim() ?? inlineMath);
}

export const SEARCH_FIELD_LABELS: Record<SearchField, string> = {
  title: "标题",
  abstract: "摘要",
  en: "原文",
  zh: "译文",
  note: "笔记",
  overview: "解读",
};

export function isPipelineRunning(state: PaperPipelineState | undefined | null): boolean {
  return (
    state === "queued" ||
    state === "resolving" ||
    state === "prescanning" ||
    state === "translating" ||
    state === "polishing"
  );
}

export function isLibraryPaperProcessing(paper: PaperSummary): boolean {
  return isPipelineRunning(paper.pipeline_state) || typeof paper.job_progress === "number";
}

export function isPdfGenerationJob(job: JobState | null | undefined): boolean {
  return Boolean(job && (job.job_type === "fallback_babeldoc" || job.stage === "babeldoc"));
}

export function isPaperReady(state: PaperPipelineState | undefined): boolean {
  return state === "completed" || state === "partial";
}

export function isActiveJob(job?: JobState | null): job is JobState & { status: "running" | "queued" } {
  return job?.status === "running" || job?.status === "queued";
}

export function isSupplementalPdfJob(paper: PaperSummary, job?: JobState | null): boolean {
  return job?.paper_id === paper.id && job.job_type === "fallback_babeldoc" &&
    paper.available_modes.includes("html") && (job.payload?.auto === true || isPaperReady(paper.pipeline_state));
}

export function getPrimaryJob(paper: PaperSummary, job?: JobState | null): JobState | null {
  if (!job || job.paper_id !== paper.id || isSupplementalPdfJob(paper, job)) return null;
  return job.job_type === "ingest_and_translate" || job.job_type === "retranslate_html" ||
    job.job_type === "polish_only" || job.job_type === "fallback_babeldoc" ? job : null;
}

export function isPrimaryProcessing(paper: PaperSummary, job?: JobState | null): boolean {
  return isPipelineRunning(paper.pipeline_state) || isActiveJob(getPrimaryJob(paper, job));
}

export function formatPipelineLabel(state: PaperPipelineState): string {
  switch (state) {
    case "completed":
    case "partial":
      return "已完成";
    case "interrupted":
      return "已暂停";
    case "failed":
      return "翻译中断";
    default:
      return "";
  }
}

const SECTION_LABEL_PREFIXES = [
  /^(\d+(?:\.\d+)*)(?:[.、:：]\s*|\s+)/,
  /^(?:Appendix\s+|附录\s*)([A-Z](?:\.\d+)*)(?:[.、:：]\s*|\s+|$)/i,
  /^([A-Z]\.\d+(?:\.\d+)*)(?:[.、:：]\s*|\s+|$)/,
  /^([A-Z])[.、:：]\s+/,
  /^([A-Z])\s+(?=\p{Script=Han})/u,
  // An English title may begin with the indefinite article "A".
  /^([B-Z])\s+(?=[A-Z])/,
];

export function splitSectionLabel(title: string): { number: string; title: string } {
  const clean = title.trim();
  const normalized = clean.replace(/[０-９．]/g, (char) => char.normalize("NFKC"));
  for (const prefix of SECTION_LABEL_PREFIXES) {
    const match = normalized.match(prefix);
    if (match?.[1]) return { number: match[1], title: clean.slice(match[0].length).trim() };
  }
  return { number: "", title: clean };
}
