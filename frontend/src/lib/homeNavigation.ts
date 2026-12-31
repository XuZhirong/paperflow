import type { ReadingStatus } from "../types/api";

export type LibraryScope = "all" | "starred" | ReadingStatus;

export const LIBRARY_SCOPES = [
  { value: "all", label: "全部" },
  { value: "reading", label: "在读" },
  { value: "unread", label: "未读" },
  { value: "read", label: "已读" },
  { value: "starred", label: "收藏" },
] as const;
export const LIBRARY_SCOPES_WITH_ARCHIVED = [...LIBRARY_SCOPES, { value: "archived", label: "已归档" }] as const;

export const DISCOVER_CHANNELS = [
  { value: "all", label: "综合热榜" },
  { value: "hf", label: "HuggingFace" },
  { value: "alphaxiv", label: "alphaXiv" },
  { value: "venue", label: "顶会精选" },
  { value: "hn", label: "社区热议" },
  { value: "community", label: "社区精读" },
] as const;
