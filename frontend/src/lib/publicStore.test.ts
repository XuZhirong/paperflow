// @vitest-environment jsdom
import { IDBFactory } from "fake-indexeddb";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { annotation, edition } from "../testFixtures/communityEdition";
import { parseNotesBackup } from "./notesBackup";

beforeEach(() => {
  vi.resetModules();
  localStorage.clear();
});
afterEach(() => vi.unstubAllGlobals());

it("uses IndexedDB keypaths and transactions, with backend-compatible backup and merge/replace roundtrip", async () => {
  vi.stubGlobal("indexedDB", new IDBFactory());
  const { publicStore, exportBackupJson, importBackupJson } = await import("./publicStore");
  const canonical_key = edition.canonical_key;
  await Promise.all([
    publicStore.updateState(canonical_key, { starred: true }),
    publicStore.updateState(canonical_key, { reading_status: "reading", reading_progress: 0.53, last_scroll_anchor: "b_0001",
      last_opened_at: "2026-12-30T12:00:00Z", bundle_revision: edition.revision, user_rating: 4.5 }),
  ]);
  await publicStore.saveAnnotation({ ...annotation, canonical_key });
  await publicStore.saveAnnotation({ ...annotation, id: "ann_2", canonical_key: "doi:10.1000/elsewhere" });
  expect(await publicStore.listAnnotations(canonical_key)).toHaveLength(1);
  expect(localStorage.getItem("paperflow_public_v1")).toBeNull();

  const exported = await exportBackupJson();
  expect(parseNotesBackup(exported)).toMatchObject({
    schema_version: 1,
    paper_states: [{ canonical_key, starred: true, reading_status: "reading", reading_progress: 0.53, last_scroll_anchor: "b_0001", user_rating: 4.5 }],
  });
  expect(JSON.parse(exported).annotations[0]).not.toHaveProperty("paper_id");
  await importBackupJson(exported, "merge");
  expect(await publicStore.listAnnotations()).toHaveLength(2);
  await publicStore.updateState("arxiv:2601.22222", { starred: true });
  await publicStore.deleteAnnotation(annotation.id);
  await importBackupJson(exported, "replace");
  expect(await exportBackupJson()).toBe(exported);
  await expect(importBackupJson('{"schema_version":1,"paper_states":[{"canonical_key":"broken"}]}', "replace")).rejects.toThrow();
  expect(await exportBackupJson()).toBe(exported);
});

it("accepts backend backup aliases and falls back to localStorage when IndexedDB is unavailable", async () => {
  vi.stubGlobal("indexedDB", undefined);
  const { publicStore, importBackupJson } = await import("./publicStore");
  const canonical_key = edition.canonical_key;
  await importBackupJson(JSON.stringify({
    schema_version: 2,
    papers: [{ canonical_key, starred: true, annotations: [
      { block_id: "b_0001", start_offset: 0, end_offset: 4, target_lang: "en", selected_text: "test" },
    ] }],
    annotations: [{ ...annotation, paper_id: canonical_key }],
  }), "merge");
  expect(await publicStore.getState(canonical_key)).toMatchObject({ starred: true });
  expect(await publicStore.listAnnotations(canonical_key)).toHaveLength(2);
  vi.resetModules();
  const { publicStore: reloaded } = await import("./publicStore");
  expect(await reloaded.getState(canonical_key)).toMatchObject({ starred: true });
  expect(await reloaded.listAnnotations(canonical_key)).toHaveLength(2);
});

it("retains newer reading state and note edits on a merge", async () => {
  vi.stubGlobal("indexedDB", new IDBFactory());
  const { publicStore, importBackupJson } = await import("./publicStore");
  const canonical_key = edition.canonical_key;
  await publicStore.updateState(canonical_key, { reading_progress: 0.95, reading_status: "read" });
  await publicStore.saveAnnotation({ ...annotation, canonical_key, note_md: "Newer edit", updated_at: "2099-01-01T12:00:00Z" });
  await importBackupJson(JSON.stringify({
    paper_states: [{ canonical_key, reading_progress: 0.2, updated_at: "2000-01-01T00:00:00Z" }],
    annotations: [{ ...annotation, canonical_key }],
  }), "merge");
  expect((await publicStore.getState(canonical_key))?.reading_progress).toBe(0.95);
  expect(await publicStore.listAnnotations()).toMatchObject([{ note_md: "Newer edit" }]);
});
