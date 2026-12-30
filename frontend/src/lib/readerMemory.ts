export type PdfVariant = "dual" | "origin";
export type FitMode = "width" | "manual";

export interface SavedPdfReaderState {
  variant: PdfVariant;
  page: number;
  pageOffsetRatio: number;
  fitMode: FitMode;
  manualScale?: number;
  updatedAt: number;
}

export const HTML_SCROLL_STORAGE_KEY = "pf.html.scroll.v1";
export const PDF_STATE_STORAGE_KEY = "pf.pdf.reader.v1";
export const htmlScrollMemory = new Map<string, number>();
export const pdfReaderMemory = new Map<string, SavedPdfReaderState>();
const removedPapers = new Set<string>();
export const deletedPaperIds: ReadonlySet<string> = removedPapers;

function removeStoredPosition(storage: Storage, key: string, paperId: string): void {
  const raw = storage.getItem(key);
  if (!raw) return;
  const positions = JSON.parse(raw) as Record<string, unknown> | null;
  if (!positions || !Object.hasOwn(positions, paperId)) return;
  delete positions[paperId];
  storage.setItem(key, JSON.stringify(positions));
}

export function forgetDeletedPaper(paperId: string): void {
  // Late scroll cleanup and in-flight responses must not recreate deleted entries.
  removedPapers.add(paperId);
  htmlScrollMemory.delete(paperId);
  pdfReaderMemory.delete(paperId);
  try {
    removeStoredPosition(sessionStorage, HTML_SCROLL_STORAGE_KEY, paperId);
  } catch { /* Storage can be unavailable. */ }
  try {
    removeStoredPosition(localStorage, PDF_STATE_STORAGE_KEY, paperId);
  } catch { /* Storage can be unavailable. */ }
}
