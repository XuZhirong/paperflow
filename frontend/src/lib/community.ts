import type { PaperSummary } from "../types/api";
import type { CommunityCatalogItem, CommunityCheckItem, CommunityImportResult } from "../types/community";
import { api } from "./api";
import { inputKeys, matchPaperInput } from "./paperOmni";

export function communityInputs(inputs: readonly string[]) {
  return [...new Set(inputs)].filter((input) => input.length <= 2048 &&
    inputKeys(input).some((key) => key.startsWith("arxiv:") || key.startsWith("doi:"))).slice(0, 50);
}

export async function lookupCommunity(inputs: string[], signal?: AbortSignal): Promise<CommunityCheckItem[]> {
  if (!inputs.length) return [];
  if (signal?.aborted) return [];
  const controller = new AbortController();
  const abort = () => controller.abort();
  const timer = window.setTimeout(abort, 2500);
  signal?.addEventListener("abort", abort, { once: true });
  try {
    return (await api.checkCommunity(inputs, controller.signal)).items;
  } catch {
    return [];
  } finally {
    window.clearTimeout(timer);
    signal?.removeEventListener("abort", abort);
  }
}

export function communityVersion(version?: string | number | null) {
  const value = String(version ?? "");
  return /^v?\d+$/i.test(value) ? `v${value.replace(/^v/i, "")}` : "";
}

export function findCommunityPaper(item: CommunityCatalogItem, index: ReadonlyMap<string, PaperSummary>) {
  return [item.canonical_key, item.arxiv_id, item.doi].filter((id): id is string => Boolean(id))
    .map((id) => matchPaperInput(id, index)).find(Boolean);
}

export type CommunityImported = (result: CommunityImportResult, open?: boolean) => Promise<void>;
