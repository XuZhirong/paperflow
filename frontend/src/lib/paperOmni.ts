import type { PaperIngestResultItem, PaperSummary } from "../types/api";
import { api, PAPER_INGEST_LIMIT } from "./api";

const ARXIV_ID = /^(?:arxiv:\s*)?(\d{4}\.\d{4,5}|[a-z][a-z0-9.-]*\/\d{7})(?:v\d+)?$/i;
const DOI = /^(?:doi:\s*)?(10\.\d{4,9}\/\S+)$/i;
const CHINESE_QUESTION = /^(?:请问|能否|能不能|可否|怎么|怎样|如何|为何|为什么|什么是|何谓|哪里有)|(?:如何|为何|为什么|是什么|有哪些|有什么|怎么样|有何|是否|能否)|(?:吗|呢)[。！!]?$/u;
const ENGLISH_QUESTION = /^(?:how|why|what|which|when|where|who|can|could|should|does|do|did|is|are|will|would)\b/i;

export function inputKeys(input: string): string[] {
  const text = input.trim();
  const arxiv = ARXIV_ID.exec(text)?.[1];
  if (arxiv) return [`arxiv:${arxiv.toLowerCase()}`];
  const doi = DOI.exec(text)?.[1];
  if (doi) return [`doi:${doi.toLowerCase()}`];
  if (!/^https?:\/\/[^\s]+$/i.test(text)) return [];

  let url: URL;
  try { url = new URL(text); } catch { return []; }
  if (url.username || url.password) return [];
  const keys: string[] = [];
  if (/^(?:(?:www|export)\.)?arxiv\.org$/.test(url.hostname)) {
    const id = url.pathname.match(/^\/(?:abs|pdf|html|src)\/(.+?)\/?$/)?.[1]?.replace(/\.pdf$/i, "");
    const match = id && ARXIV_ID.exec(id)?.[1];
    if (match) keys.push(`arxiv:${match.toLowerCase()}`);
  }
  if (/^(?:(?:dx|www)\.)?doi\.org$/.test(url.hostname)) {
    let path = url.pathname.slice(1);
    try { path = decodeURIComponent(path); } catch { /* Retain a malformed percent escape literally. */ }
    const match = DOI.exec(path)?.[1];
    if (match) keys.push(`doi:${match.toLowerCase()}`);
  }
  keys.push(`url:${url.host}${url.pathname.replace(/\/+$/, "")}${url.search}`);
  return keys;
}

type OmniIntent =
  | { kind: "empty" }
  | { kind: "import"; inputs: string[] }
  | { kind: "search"; query: string }
  | { kind: "question"; query: string };

export function classifyOmniInput(value: string): OmniIntent {
  const query = value.trim();
  if (!query) return { kind: "empty" };
  const inputs = query.split(/\r\n?|\n/).map((line) => line.trim()).filter(Boolean);
  if (inputs.every((line) => inputKeys(line).length)) return { kind: "import", inputs };
  const question = /[?？]/.test(query) ||
    (query.length >= 8 && (CHINESE_QUESTION.test(query) || ENGLISH_QUESTION.test(query)));
  return { kind: question ? "question" : "search", query };
}

export function indexPaperInputs(papers: readonly PaperSummary[]) {
  const index = new Map<string, PaperSummary>();
  for (const paper of papers) {
    for (const identifier of [paper.arxiv_id, paper.doi, paper.source_url, paper.original_url, paper.input_raw]) {
      if (!identifier) continue;
      for (const key of inputKeys(identifier)) {
        if (!index.has(key)) index.set(key, paper);
      }
    }
  }
  return index;
}

export function matchPaperInput(input: string, index: ReadonlyMap<string, PaperSummary>) {
  for (const key of inputKeys(input)) {
    const paper = index.get(key);
    if (paper) return paper;
  }
  return null;
}

const normalizeSearch = (text: string) => text.normalize("NFKC").toLowerCase();

export function indexPaperSearch(papers: readonly PaperSummary[]) {
  return new Map(papers.map((paper) => [paper.id, normalizeSearch([
    paper.title, paper.title_zh, paper.primary_org, paper.venue, paper.arxiv_id, paper.doi,
    paper.one_line_summary, ...paper.tags, ...paper.authors,
  ].filter(Boolean).join("\n"))]));
}

export function librarySearchTerms(query: string, question: boolean) {
  const text = normalizeSearch(query).replace(/\?/g, " ").trim();
  const keywords = question ? text
    .replace(/^(?:how|why|what|which|when|where|who)\b\s*/i, "")
    .replace(/^(?:is|are|can|could|should|does|do|did|will|would)\s+(?:the\s+)?/i, "")
    .replace(/^(?:请问[，,\s]*)?(?:什么是|何谓|哪里有)\s*/u, "")
    .replace(/(?:的?论文|的?研究)?\s*(?:有哪些|是什么|有什么|怎么样|吗|呢)[。！!]?$/u, "") : text;
  return (keywords || text).split(/\s+/).filter(Boolean);
}

export function isExistingIngest(item: PaperIngestResultItem) {
  return item.status === "existing";
}

export async function ingestPaperLinks(inputs: readonly string[], existing: ReadonlyMap<string, PaperSummary>) {
  const unique: string[] = [];
  const seen = new Map<string, number>();
  const plan = inputs.map((input) => {
    const paper = matchPaperInput(input, existing);
    if (paper) return { input, paper };
    const keys = inputKeys(input);
    const repeat = keys.map((key) => seen.get(key)).find((index) => index !== undefined);
    const index = repeat ?? unique.length;
    if (repeat === undefined) unique.push(input);
    for (const key of keys) seen.set(key, index);
    return { input, index, repeated: repeat !== undefined };
  });
  if (unique.length > PAPER_INGEST_LIMIT) throw new Error(`每批最多导入 ${PAPER_INGEST_LIMIT} 篇论文`);
  const { items } = unique.length ? await api.ingestPapers({ inputs: unique }) : { items: [] };
  return plan.map((entry): PaperIngestResultItem => {
    if (entry.paper) {
      return { input_raw: entry.input, paper_id: entry.paper.id, job_id: null, deduplicated: true, status: "existing", error: null };
    }
    const item = items[entry.index];
    if (!item) {
      return { input_raw: entry.input, paper_id: null, job_id: null, deduplicated: false, status: "error", error: "未收到导入结果" };
    }
    if (entry.repeated && item.paper_id && item.status !== "error") {
      return { ...item, input_raw: entry.input, deduplicated: true, status: "existing" };
    }
    return item;
  });
}
