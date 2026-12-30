import type { Annotation, AnnotationUpdate, ReadingStatus } from "../types/api";
import type { BackupPaperState, NotesBackup } from "../types/community";
import { annotationFields, parseNotesBackup } from "./notesBackup";
import { readLocalValue, writeLocalValue } from "./runtime";

const DB_NAME = "paperflow_public_v1";
const STORES = ["paper_states", "annotations"] as const;
type StoreName = typeof STORES[number];

export interface PublicPaperState {
  canonical_key: string;
  reading_status: ReadingStatus;
  reading_progress: number;
  last_scroll_anchor: string | null;
  last_opened_at: string | null;
  starred: boolean;
  user_rating: number | null;
  bundle_revision: string | null;
  updated_at: string;
}

export type PublicAnnotation = Annotation & { canonical_key: string };

interface Records {
  paper_states: PublicPaperState;
  annotations: PublicAnnotation;
}

interface StoreAccess<K extends StoreName> {
  get(key: string): Promise<Records[K] | undefined>;
  all(): Promise<Records[K][]>;
  forPaper(key: string): Promise<Records[K][]>;
  put(value: Records[K]): Promise<void>;
  delete(key: string): Promise<void>;
  clear(): Promise<void>;
}

type Stores = { [K in StoreName]: StoreAccess<K> };

let database: Promise<IDBDatabase | null> | undefined;

function openDatabase(): Promise<IDBDatabase | null> {
  return database ??= new Promise((resolve) => {
    try {
      const request = indexedDB.open(DB_NAME, 1);
      request.onupgradeneeded = () => {
        request.result.createObjectStore("paper_states", { keyPath: "canonical_key" });
        request.result.createObjectStore("annotations", { keyPath: "id" })
          .createIndex("canonical_key", "canonical_key");
      };
      request.onsuccess = () => {
        request.result.onversionchange = () => {
          request.result.close();
          database = undefined;
        };
        resolve(request.result);
      };
      request.onerror = request.onblocked = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

function result<T>(request: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

function idbAccess<K extends StoreName>(store: IDBObjectStore): StoreAccess<K> {
  return {
    get: (key) => result(store.get(key)),
    all: () => result(store.getAll()),
    forPaper: (key) => result(store.index("canonical_key").getAll(key)),
    put: async (value) => { await result(store.put(value)); },
    delete: async (key) => { await result(store.delete(key)); },
    clear: async () => { await result(store.clear()); },
  };
}

type StoreData = { [K in StoreName]: Records[K][] };
let fallbackData: StoreData | undefined;

function readFallback(): StoreData | null {
  try {
    const raw = readLocalValue(DB_NAME);
    if (raw) {
      const data = JSON.parse(raw) as Partial<StoreData> | null;
      if (Array.isArray(data?.paper_states) && Array.isArray(data?.annotations)) {
        return { paper_states: data.paper_states, annotations: data.annotations };
      }
    }
  } catch { /* A damaged fallback must not prevent storage from opening. */ }
  return null;
}
let fallbackQueue: Promise<unknown> = Promise.resolve();

function fallbackAccess<K extends StoreName>(name: K, rows: Records[K][]): StoreAccess<K> {
  const keyField = name === "annotations" ? "id" : "canonical_key";
  const keyOf = (row: Records[K]) => keyField === "id" ? (row as PublicAnnotation).id : row.canonical_key;
  const index = (key: string) => rows.findIndex((row) => keyOf(row) === key);
  return {
    get: async (key) => rows[index(key)],
    all: async () => rows.slice(),
    forPaper: async (key) => rows.filter((row) => row.canonical_key === key),
    put: async (row) => {
      const found = index(keyOf(row));
      if (found < 0) rows.push(row);
      else rows[found] = row;
    },
    delete: async (key) => {
      const found = index(key);
      if (found >= 0) rows.splice(found, 1);
    },
    clear: async () => { rows.length = 0; },
  };
}

async function transact<T>(mode: IDBTransactionMode, work: (stores: Stores) => Promise<T>): Promise<T> {
  const db = await openDatabase();
  let tx: IDBTransaction | undefined;
  try {
    tx = db?.transaction([...STORES], mode);
  } catch {
    // Some restricted contexts expose IndexedDB but disallow transactions.
  }
  if (tx) {
    const transaction = tx;
    const done = new Promise<void>((resolve, reject) => {
      transaction.oncomplete = () => resolve();
      transaction.onabort = () => reject(transaction.error ?? new Error("未能保存个人数据"));
    });
    try {
      const [value] = await Promise.all([work({
        paper_states: idbAccess(transaction.objectStore("paper_states")),
        annotations: idbAccess(transaction.objectStore("annotations")),
      }), done]);
      return value;
    } catch (error) {
      try { transaction.abort(); } catch { /* already settled */ }
      throw error;
    }
  }

  const next = fallbackQueue.then(async () => {
    const stored = fallbackData ?? readFallback();
    const paper_states = [...(stored?.paper_states ?? [])];
    const annotations = [...(stored?.annotations ?? [])];
    const value = await work({
      paper_states: fallbackAccess("paper_states", paper_states),
      annotations: fallbackAccess("annotations", annotations),
    });
    if (mode === "readwrite") {
      fallbackData = { paper_states, annotations };
      writeLocalValue(DB_NAME, JSON.stringify(fallbackData));
    }
    return value;
  });
  fallbackQueue = next.catch(() => undefined);
  return next;
}

export function defaultPaperState(canonical_key: string): PublicPaperState {
  return {
    canonical_key, reading_status: "unread", reading_progress: 0, last_scroll_anchor: null,
    last_opened_at: null, starred: false, user_rating: null, bundle_revision: null, updated_at: "",
  };
}

type StatePatch = Partial<Omit<PublicPaperState, "canonical_key">>;

export function makeAnnotationId(): string {
  const id = crypto.randomUUID?.() ?? Array.from(crypto.getRandomValues(new Uint32Array(4)), (value) => value.toString(16).padStart(8, "0")).join("");
  return `ann_${id}`;
}

export const publicStore = {
  listStates: () => transact("readonly", ({ paper_states }) => paper_states.all()),
  getState: (key: string) => transact("readonly", ({ paper_states }) => paper_states.get(key)),
  updateState: (key: string, patch: StatePatch | ((state: PublicPaperState) => StatePatch)) =>
    transact("readwrite", async ({ paper_states }) => {
      const current = await paper_states.get(key) ?? defaultPaperState(key);
      const next = { ...current, ...(typeof patch === "function" ? patch(current) : patch), updated_at: new Date().toISOString() };
      await paper_states.put(next);
      return next;
    }),
  listAnnotations: (key?: string) => transact("readonly", ({ annotations }) =>
    key === undefined ? annotations.all() : annotations.forPaper(key)),
  saveAnnotation: (note: PublicAnnotation) =>
    transact("readwrite", async ({ annotations }) => {
      await annotations.put(note);
      return note;
    }),
  updateAnnotation: (id: string, patch: AnnotationUpdate) =>
    transact("readwrite", async ({ annotations }) => {
      const current = await annotations.get(id);
      if (!current) throw new Error("未找到这条笔记");
      const next = { ...current, ...patch, updated_at: new Date().toISOString() };
      await annotations.put(next);
      return next;
    }),
  deleteAnnotation: (id: string) =>
    transact("readwrite", async ({ annotations }) => {
      const exists = Boolean(await annotations.get(id));
      if (exists) await annotations.delete(id);
      return { deleted: exists };
    }),
};


export async function exportBackupJson(): Promise<string> {
  return transact("readonly", async ({ paper_states, annotations }) => {
    const [states, notes] = await Promise.all([paper_states.all(), annotations.all()]);
    const backup: NotesBackup = {
      schema_version: 1,
      paper_states: states,
      annotations: notes.map((note) => ({
        ...annotationFields(note), canonical_key: note.canonical_key, id: note.id,
        created_at: note.created_at, updated_at: note.updated_at,
      })),
    };
    return JSON.stringify(backup, null, 2);
  });
}

function mergeState(current: PublicPaperState, entry: BackupPaperState): PublicPaperState {
  const { reading_status, reading_progress, starred, updated_at, ...rest } = entry;
  return {
    ...current, reading_status: reading_status ?? current.reading_status,
    reading_progress: reading_progress ?? current.reading_progress, starred: starred ?? current.starred,
    last_scroll_anchor: rest.last_scroll_anchor === undefined ? current.last_scroll_anchor : rest.last_scroll_anchor,
    last_opened_at: rest.last_opened_at === undefined ? current.last_opened_at : rest.last_opened_at,
    user_rating: rest.user_rating === undefined ? current.user_rating : rest.user_rating,
    bundle_revision: rest.bundle_revision === undefined ? current.bundle_revision : rest.bundle_revision,
    updated_at: updated_at || current.updated_at,
  };
}

export async function importBackupJson(json: string, mode: "merge" | "replace"): Promise<void> {
  const backup = parseNotesBackup(json);
  const timestamp = (value?: string) => Date.parse(value ?? "") || 0;
  await transact("readwrite", async ({ paper_states, annotations }) => {
    if (mode === "replace") await Promise.all([paper_states.clear(), annotations.clear()]);
    const stored = await annotations.all();
    const fingerprint = (note: PublicAnnotation) => JSON.stringify([note.canonical_key, annotationFields(note)]);
    const seen = new Set(stored.map(fingerprint));
    const byId = new Map(stored.map((note) => [note.id, note]));
    const writes: Promise<void>[] = [];
    for (const entry of backup.paper_states) {
      const current = await paper_states.get(entry.canonical_key) ?? defaultPaperState(entry.canonical_key);
      if (timestamp(entry.updated_at) >= timestamp(current.updated_at)) await paper_states.put(mergeState(current, entry));
    }
    for (const entry of [...backup.annotations, ...backup.paper_states.flatMap((state) => state.annotations ?? [])]) {
      const canonical_key = entry.canonical_key!;
      const existing = entry.id ? byId.get(entry.id) : undefined;
      const note: PublicAnnotation = {
        ...annotationFields(entry), canonical_key, paper_id: canonical_key,
        id: entry.id && (!existing || existing.canonical_key === canonical_key) ? entry.id : makeAnnotationId(),
        created_at: entry.created_at || new Date().toISOString(),
        updated_at: entry.updated_at || entry.created_at || "",
      };
      const key = fingerprint(note);
      if (seen.has(key) || (existing?.canonical_key === canonical_key && timestamp(existing.updated_at) >= timestamp(note.updated_at))) continue;
      if (existing?.canonical_key === canonical_key) seen.delete(fingerprint(existing));
      byId.set(note.id, note);
      seen.add(key);
      writes.push(annotations.put(note));
    }
    await Promise.all(writes);
  });
}
