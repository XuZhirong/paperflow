import type {
  FormulaExplainResponse,
  InlineExplainResponse,
  InlineTurn,
} from "./api";

export type ReaderViewMode = "interleaved" | "pdf";
export type ColorPalette = "paper" | "slate" | "adaptive";
export type HomeTab = "library" | "discover";
export type RightRailTab = "overview" | "chat" | "annotations";

export interface InlineSelectionAnchor {
  target_lang: "en" | "zh";
  text_version: number;
  start_offset: number;
  end_offset: number;
  selected_text: string;
  prefix: string;
  suffix: string;
}

export interface InlineExplainEntry {
  sessionId: number;
  activeReqId: number;
  blockId: string;
  anchorLabel: string;
  selectedText?: string | null;
  formulaLatex?: string | null;
  selectionAnchor?: InlineSelectionAnchor | null;
  collapsed: boolean;
  loading: boolean;
  suggestLoading: boolean;
  savingNote: boolean;
  error: string | null;
  suggestedQuestions: string[];
  history: InlineTurn[];
  latestResponse: InlineExplainResponse | null;
  savedNote: boolean;
}

export interface PinnedVisual {
  id: string;
  pinKey: string;
  paperId: string;
  blockId: string | null;
  label: string;
  kind: "figure" | "table" | "equation" | "other";
  sanitizedHtml: string;
  pinnedAt: number;
}

export interface ChatContextSeed {
  id: number;
  scope: "paper" | "block" | "formula" | "selection";
  blockId?: string | null;
  selectedText?: string | null;
  formulaLatex?: string | null;
  autoQuestion?: string | null;
}

export interface FormulaCardEntry {
  id: string;
  blockId: string | null;
  result: FormulaExplainResponse;
  createdAt: number;
}
