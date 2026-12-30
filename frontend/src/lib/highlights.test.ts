// @vitest-environment jsdom
import { afterEach, expect, it, vi } from "vitest";
import { annotation } from "../testFixtures/communityEdition";
import { syncAnnotationsToHighlights } from "./highlights";

afterEach(() => vi.unstubAllGlobals());

it("uses context to move a CSS highlight to a new block in its original language", () => {
  class HighlightShim extends Set<Range> {
    constructor(...ranges: Range[]) { super(ranges); }
  }
  const css = { highlights: new Map<string, HighlightShim>() };
  vi.stubGlobal("CSS", css);
  vi.stubGlobal("Highlight", HighlightShim);
  const canvas = document.createElement("div");
  canvas.innerHTML = `
    <p class="pf-block-text" data-block-id="b_0001" data-lang="en">Removed content.</p>
    <p class="pf-block-text" data-block-id="translation" data-lang="zh">Transient windowing uses this chart.</p>
    <p class="pf-block-text" data-block-id="duplicate" data-lang="en">Transient windowing exists here.</p>
    <p class="pf-block-text" data-block-id="b_0010" data-lang="en">Transient <em>windowing</em> uses this chart.</p>
  `;
  expect(syncAnnotationsToHighlights(canvas, [annotation], new Map([["b_0001", 2]]))).toEqual(new Set());
  const range = [...css.highlights.get("pf-hl-yellow")!][0]!;
  expect(range.toString()).toBe("Transient windowing");
  expect((range.commonAncestorContainer as HTMLElement).dataset.blockId).toBe("b_0010");
});

it("reanchors unique long quotes without context in the wrapping fallback, and rejects duplicates or short quotes", () => {
  const canvas = document.createElement("div");
  canvas.innerHTML = `
    <p class="pf-block-text" data-block-id="b_0009" data-lang="en">New context: Transient windowing works here.</p>
    <p class="pf-block-text" data-block-id="other" data-lang="zh">Transient windowing</p>
  `;
  const direct = { ...annotation, block_id: "removed", suffix: " old context" };
  const short = { ...direct, id: "short", selected_text: "windowing" };
  expect(syncAnnotationsToHighlights(canvas, [direct, short], new Map())).toEqual(new Set(["short"]));
  expect(canvas.querySelector("[data-pf-hl-fallback]")?.textContent).toBe(direct.selected_text);
  canvas.insertAdjacentHTML("beforeend", '<div class="pf-block-text" data-lang="en">Also Transient windowing again.</div>');
  expect(syncAnnotationsToHighlights(canvas, [direct], new Map())).toEqual(new Set([direct.id]));
  expect(canvas.querySelector("[data-pf-hl-fallback]")).toBeNull();
});
