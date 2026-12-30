import type { AnnotationBase, ReadingStatus } from "../types/api";
import type { BackupAnnotation, BackupPaperState, NotesBackup } from "../types/community";

// Keep these aligned with ARXIV_KEY, DOI_KEY and canonical_slug in backend/community/bundle.py.
const ARXIV_KEY = /^arxiv:(?:[0-9]{4}\.[0-9]{4,5}|[a-z-]+(?:\.[A-Za-z]{2})?\/[0-9]{7})$/;
const DOI_KEY = /^doi:10\.[0-9]{4,9}\/[^\p{White_Space}<>"{}|\\^`\x00-\x1f\x7f-\x9f]+$/u;

export function isCanonicalKey(key: unknown): key is string {
  if (typeof key !== "string" || Array.from(key).length > 2048) return false;
  return ARXIV_KEY.test(key) || (key === key.toLowerCase() && DOI_KEY.test(key));
}

export function annotationFields(note: AnnotationBase): AnnotationBase {
  const { block_id, kind = "highlight", target_lang, text_version, start_offset, end_offset,
    selected_text, prefix, suffix, color, note_md } = note;
  return { block_id, kind, target_lang, text_version, start_offset, end_offset, selected_text, prefix, suffix, color, note_md };
}

function invalidBackup(): never {
  throw new Error("无法读取 PaperFlow 笔记备份，请检查 JSON 格式");
}

function record(value: unknown): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value)) invalidBackup();
  return value as Record<string, unknown>;
}

function array(value: unknown): unknown[] {
  if (value === undefined) return [];
  if (!Array.isArray(value)) invalidBackup();
  return value;
}

function optionalText(value: unknown): string | null | undefined {
  if (value !== undefined && value !== null && typeof value !== "string") invalidBackup();
  return value;
}

function stringValue(value: unknown, fallback?: string): string {
  if (value === undefined && fallback !== undefined) return fallback;
  if (typeof value !== "string") invalidBackup();
  return value;
}

function offset(value: unknown): number {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 0) invalidBackup();
  return value;
}

function annotation(value: unknown, parent?: string): BackupAnnotation {
  const note = record(value);
  const key = parent ?? note.canonical_key ?? note.paper_id;
  const kind = note.kind ?? "highlight";
  const lang = note.target_lang;
  const color = note.color ?? "yellow";
  const version = note.text_version ?? 1;
  const start = offset(note.start_offset);
  const end = offset(note.end_offset);
  if (!isCanonicalKey(key) || (kind !== "highlight" && kind !== "insight") ||
      (lang !== "zh" && lang !== "en") || typeof version !== "number" || !Number.isSafeInteger(version) ||
      (color !== "yellow" && color !== "blue" && color !== "green" && color !== "pink" && color !== "purple") ||
      end < start) invalidBackup();
  return {
    canonical_key: key, id: optionalText(note.id),
    block_id: stringValue(note.block_id), kind, target_lang: lang, color, text_version: version,
    start_offset: start, end_offset: end, selected_text: stringValue(note.selected_text, ""),
    prefix: stringValue(note.prefix, ""), suffix: stringValue(note.suffix, ""), note_md: stringValue(note.note_md, ""),
    created_at: stringValue(note.created_at, ""), updated_at: stringValue(note.updated_at, ""),
  };
}

function paperState(value: unknown): BackupPaperState {
  const state = record(value);
  const key = state.canonical_key;
  const { reading_status, reading_progress, user_rating, starred } = state;
  const statuses: ReadingStatus[] = ["unread", "reading", "read", "archived"];
  if (!isCanonicalKey(key) ||
      (reading_status != null && !statuses.includes(reading_status as ReadingStatus)) ||
      (reading_progress != null && (typeof reading_progress !== "number" || reading_progress < 0 || reading_progress > 1)) ||
      (user_rating != null && (typeof user_rating !== "number" || user_rating < 0.5 || user_rating > 5 || !Number.isInteger(user_rating * 2))) ||
      (starred != null && typeof starred !== "boolean")) invalidBackup();
  return {
    canonical_key: key,
    reading_status: reading_status as BackupPaperState["reading_status"],
    reading_progress, user_rating, starred,
    last_scroll_anchor: optionalText(state.last_scroll_anchor),
    last_opened_at: optionalText(state.last_opened_at),
    bundle_revision: optionalText(state.bundle_revision),
    updated_at: stringValue(state.updated_at, ""),
    annotations: array(state.annotations).map((note) => annotation(note, key)),
  };
}

export function parseNotesBackup(json: string): NotesBackup {
  let value: unknown;
  try {
    value = JSON.parse(json);
  } catch {
    invalidBackup();
  }
  const data = record(value);
  if (data.schema_version !== undefined && data.schema_version !== 1 && data.schema_version !== 2) invalidBackup();
  if (!("paper_states" in data || "papers" in data || "annotations" in data)) invalidBackup();
  return {
    schema_version: data.schema_version === 2 ? 2 : 1,
    paper_states: array(data.paper_states === undefined ? data.papers : data.paper_states).map(paperState),
    annotations: array(data.annotations).map((note) => annotation(note)),
  };
}
