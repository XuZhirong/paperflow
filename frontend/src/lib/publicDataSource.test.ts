// @vitest-environment jsdom
import { IDBFactory } from "fake-indexeddb";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { annotation, base, bundle, data, edition, gateway, prefix } from "../testFixtures/communityEdition";

beforeEach(() => {
  vi.resetModules();
  localStorage.clear();
  vi.stubEnv("VITE_APP_MODE", "public");
  vi.stubEnv("VITE_PUBLIC_DATA_URL", data);
  vi.stubEnv("VITE_SUBMIT_GATEWAY_URL", gateway);
  vi.stubGlobal("indexedDB", new IDBFactory());
});

afterEach(() => {
  window.history.replaceState(null, "", "/");
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
});

const response = (value: unknown) => new Response(JSON.stringify(value), { headers: { "Content-Type": "application/json" } });
const visualBundle = {
  ...bundle,
  diagram: {
    ...bundle.diagram,
    visual_html: '<img src="assets/figure.webp" srcset="assets/figure.webp 1x, assets/twice.webp 2x"><svg><image xlink:href="assets/figure.webp" /><image href="assets/../private.svg" /></svg>',
  },
};

it("serves a static catalog, normalizes all asset holders and IDs, and caches bundle reads for artifacts", async () => {
  const fetch = vi.fn(async (url: string) => {
    if (url === `${data}/catalog.json`) return response({ schema_version: 1, papers: [{ ...edition, published_prefix: prefix }] });
    if (url === `${base}/bundle.json`) return response(visualBundle);
    throw new Error(`Unexpected fetch ${url}`);
  });
  vi.stubGlobal("fetch", fetch);
  const { api } = await import("./api");
  expect((await api.bootstrap()).settings.theme).toBe("system");
  await api.updateSettings({ theme: "dark" });
  expect((await api.bootstrap()).settings.theme).toBe("dark");
  expect(fetch).not.toHaveBeenCalled();

  expect(await api.listPapers()).toMatchObject([{ id: edition.slug, icon_url: `${base}/assets/icon.webp`,
    cover_image_url: `${base}/assets/cover.webp`, community_contributor: "alice" }]);
  const opened = await api.getPaperState(edition.slug);
  expect(opened.paper).toMatchObject({ paper_id: edition.slug, id: edition.slug, source_origin: "community" });
  expect(opened.blocks[0]).toMatchObject({
    paper_id: edition.slug,
    en_html: expect.stringContaining(`${base}/assets/figure.webp`),
    draft_zh_html: expect.stringContaining(`xlink:href="${base}/assets/figure.webp"`),
    polished_zh_html: expect.stringContaining(`${base}/assets/polished.webp`),
    dom_attrs: { visual_asset: `${base}/assets/figure.webp` },
    placeholders: [{ raw_html: expect.stringContaining(`srcset="${base}/assets/figure.webp 1x, ${base}/assets/twice.webp 2x"`) }],
  });
  const diagram = await api.getDiagram(edition.slug);
  expect(diagram).toMatchObject({ paper_id: edition.slug, title: "Mechanism" });
  expect(diagram.visual_html).toContain(`src="${base}/assets/figure.webp"`);
  expect(diagram.visual_html).toContain(`xlink:href="${base}/assets/figure.webp"`);
  expect(diagram.visual_html).toContain(`srcset="${base}/assets/figure.webp 1x, ${base}/assets/twice.webp 2x"`);
  expect(diagram.visual_html).not.toContain("private.svg");
  expect(await api.getFocusMap(edition.slug)).toMatchObject({ paper_id: edition.slug, items: bundle.focus_map!.items });
  expect(await api.getPaperLayout(edition.slug)).toMatchObject({ paper_id: edition.slug, masthead_style: "centered_academic" });
  expect(api.pdfUrl(edition.slug, "dual")).toBe(`${base}/dual.pdf`);
  expect(api.pdfDownloadUrl(edition.slug, "origin")).toBe(`${gateway}/download/${prefix}/origin`);

  await api.updatePaper(edition.slug, { starred: true, reading_progress: 0.93, last_scroll_anchor: "b_0001" });
  const note = await api.createAnnotation(edition.slug, annotation);
  await api.updateAnnotation(note.id, { note_md: "A note about bandwidth" });
  expect(await api.listPapers({ starred: true, reading_status: "read", sort: "last_read" })).toHaveLength(1);
  expect((await api.getPaperState(edition.slug)).annotations).toMatchObject([{ paper_id: edition.slug, note_md: "A note about bandwidth" }]);
  expect((await api.search("windowing")).hits).toContainEqual(expect.objectContaining({ field: "en", block_id: "b_0001" }));
  expect((await api.search("bandwidth")).hits).toMatchObject([{ field: "note", block_id: "b_0001" }]);
  expect((await api.exportPaper(edition.slug, "markdown")).content).toContain("A note about bandwidth");
  expect((await api.exportPaper(edition.slug, "bibtex")).content).toBe(bundle.paper.bibtex);
  await api.deleteAnnotation(note.id);
  expect((await api.getPaperState(edition.slug)).annotations).toEqual([]);
  expect(fetch.mock.calls.map(([url]) => url)).toEqual([`${data}/catalog.json`, `${base}/bundle.json`]);
});

it("loads a one-paper preview from the real Worker index shape with a single signed bundle read", async () => {
  const token = "1890000000.abcdef";
  const preview = `${gateway}/preview/pr/172`;
  const file = (name: string) => `${preview}/${name}?preview_token=${token}`;
  window.history.replaceState(null, "", `/?preview_pr=172&preview_token=${token}`);
  const fetch = vi.fn(async (url: string) => {
    if (url === file("manifest.json")) return response({
      staging_id: "alice/00000000-0000-4000-8000-000000000000", files: { "bundle.json": {}, "origin.pdf": {}, "assets/icon.webp": {}, "assets/figure.webp": {} },
    });
    if (url === file("bundle.json")) return response(visualBundle);
    throw new Error(`Unexpected fetch ${url}`);
  });
  vi.stubGlobal("fetch", fetch);
  const { api } = await import("./api");
  expect(await api.listPapers()).toMatchObject([{ id: edition.slug, has_origin_pdf: true, has_dual_pdf: false,
    icon_url: file("assets/icon.webp") }]);
  const snapshot = await api.getPaperState(edition.slug);
  expect(snapshot.blocks[0]?.en_html).toContain(file("assets/figure.webp"));
  expect(snapshot.paper.has_dual_pdf).toBe(false);
  const diagram = await api.getDiagram(edition.slug);
  expect(diagram.visual_html).toContain(`xlink:href="${file("assets/figure.webp")}"`);
  expect(diagram.visual_html).not.toContain("twice.webp");
  expect(api.pdfUrl(edition.slug, "origin")).toBe(file("origin.pdf"));
  expect(api.pdfDownloadUrl(edition.slug, "origin")).toBe(file("origin.pdf"));
  expect(fetch.mock.calls.map(([url]) => url)).toEqual([file("manifest.json"), file("bundle.json")]);
});

it.each([
  { catalogHandle: "chiron-xu", expectedHandle: "chiron-xu" },
  { catalogHandle: undefined, expectedHandle: "XuZhirong" },
])("lists $expectedHandle after loading a bundle when catalog contributor is $catalogHandle", async ({ catalogHandle, expectedHandle }) => {
  vi.stubGlobal("fetch", vi.fn(async (url: string) => {
    if (url === `${data}/catalog.json`) return response({ papers: [{ ...edition, contributor: catalogHandle }] });
    if (url === `${base}/bundle.json`) {
      return response({ ...bundle, contributor: { ...bundle.contributor, github_login: "XuZhirong" } });
    }
    throw new Error(`Unexpected fetch ${url}`);
  }));
  const { api } = await import("./api");
  expect(await api.listPapers()).toMatchObject([{ id: edition.slug, community_contributor: catalogHandle ?? null }]);
  expect((await api.getPaperState(edition.slug)).paper.community_contributor).toBe(expectedHandle);
  expect(await api.listPapers()).toMatchObject([{ id: edition.slug, community_contributor: expectedHandle }]);
});

it("accepts only GitHub logins that match the community contributor contract", async () => {
  const { contributorLogin } = await import("./publicDataSource");
  expect(contributorLogin({ contributor: { github_login: "Alice-2" } })).toBe("Alice-2");
  for (const contributor of ["alice--bob", "-alice", "alice-", "a".repeat(40)]) {
    expect(contributorLogin({ contributor })).toBeNull();
  }
});
