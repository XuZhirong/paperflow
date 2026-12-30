import type { PaperSort, PaperSummary } from "../types/api";

export function paperTimestamp(value?: string | null): number {
  const ms = Date.parse(value ?? "");
  if (!Number.isFinite(ms)) return Number.NEGATIVE_INFINITY;
  // Keep the sub-millisecond precision of the API's timestamps.
  const fraction = value?.match(/:\d{2}\.\d{3}(\d{1,3})/)?.[1] ?? "";
  return ms * 1000 + Number(fraction.padEnd(3, "0"));
}

function compareCreated(a: PaperSummary, b: PaperSummary): number {
  return paperTimestamp(b.created_at) - paperTimestamp(a.created_at) || (a.id < b.id ? 1 : a.id > b.id ? -1 : 0);
}

export function compareLastOpened(a: PaperSummary, b: PaperSummary): number {
  return paperTimestamp(b.last_opened_at) - paperTimestamp(a.last_opened_at) || compareCreated(a, b);
}

export function compareLibraryPapers(a: PaperSummary, b: PaperSummary, sort: PaperSort): number {
  if (sort === "last_read") return compareLastOpened(a, b);
  if (sort === "rating") return (b.user_rating ?? b.ai_rating ?? 0) - (a.user_rating ?? a.ai_rating ?? 0) || compareCreated(a, b);
  if (sort === "year") return (b.year ?? 0) - (a.year ?? 0) || compareCreated(a, b);
  return compareCreated(a, b);
}
