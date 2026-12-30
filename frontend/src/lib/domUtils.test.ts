// @vitest-environment jsdom
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import { cloneNodeSanitizedHtml, resolveAnchorTarget } from "./domUtils";
import { sanitizePaperHtml } from "./markdown";

// jsdom lacks CSS.escape. These fixture IDs are safe inside quoted attribute selectors.
beforeAll(() => vi.stubGlobal("CSS", { escape: (id: string) => id }));
afterAll(() => vi.unstubAllGlobals());

function makeCanvas(html: string) {
  const canvas = document.createElement("article");
  canvas.innerHTML = html;
  return canvas;
}

describe("LaTeXML reader layout", () => {
  it("marks only zero-width boxes with visible text", () => {
    const canvas = makeCanvas(sanitizePaperHtml(`
      <h2><span id="number" class="ltx_inline-block" style="width:0.0pt;color:red"><b>2.1</b></span> Method</h2>
      <span id="whitespace" class="ltx_inline-block" style="width:0px">&ensp;&#8203;</span>
      <span class="ltx_inline-block ltx_rule" style="width:0pt;height:1pt"></span>
      <span class="ltx_inline-block" style="width:0em"><math><mi>x</mi></math></span>
      <span class="ltx_inline-block" style="width:0pt"><svg><text>Y</text></svg></span>
      <span class="ltx_inline-block" style="width:0pt"><img src="image.png" alt="Image"> Y</span>
      <span class="ltx_inline-block" style="width:2em">Label</span>`));
    expect([...canvas.querySelectorAll(".pf-inline-width-auto")].map((box) => box.id)).toEqual(["number"]);
    expect(canvas.querySelector<HTMLElement>("#number")?.style.color).toBe("red");
  });

  it("restores cross-row and cross-column cells in unupgraded span tables", () => {
    const canvas = makeCanvas(sanitizePaperHtml(`
      <figure class="ltx_table"><span id="grid" class="ltx_tabular">
        <span class="ltx_thead"><span class="ltx_tr">
          <span id="header" class="ltx_th ltx_colspan_4">
            <span class="ltx_inline-block" style="width:0.2em">Method and source</span>
          </span>
        </span></span>
        <span class="ltx_tr"><span id="data" class="ltx_td ltx_rowspan_2">Scores</span></span>
      </span></figure>`));
    expect(canvas.querySelector("#grid")?.tagName).toBe("TABLE");
    expect(canvas.querySelector("thead th#header")?.getAttribute("colspan")).toBe("4");
    expect(canvas.querySelector("td#data")?.getAttribute("rowspan")).toBe("2");
    expect(canvas.querySelector("#header .pf-inline-width-auto")?.textContent).toBe("Method and source");
  });

  it("ignores zero and invalid spans from classes and copied attributes", () => {
    const canvas = makeCanvas(sanitizePaperHtml(`
      <span class="ltx_tabular"><span class="ltx_tr">
        <span class="ltx_td ltx_colspan_0 ltx_rowspan_0" rowspan="0" colspan="-2">First</span>
        <span class="ltx_td ltx_colspan_2 ltx_rowspan_3">Second</span>
      </span></span>`));
    const [first, second] = canvas.querySelectorAll("td");
    expect(first?.hasAttribute("colspan")).toBe(false);
    expect(first?.hasAttribute("rowspan")).toBe(false);
    expect(second?.getAttribute("colspan")).toBe("2");
    expect(second?.getAttribute("rowspan")).toBe("3");
  });
});

describe("resolveAnchorTarget", () => {
  it("decodes fragments and prefers exact IDs before falling back to case-insensitive matching", () => {
    const canvas = makeCanvas(`<p id="fn:2">Lowercase</p><p id="Fn:2">Mixed case</p>`);
    expect(resolveAnchorTarget(canvas, "#Fn%3A2")?.element.textContent).toBe("Mixed case");
    expect(resolveAnchorTarget(canvas, "#FN%3A2")?.element.textContent).toBe("Lowercase");
    expect(resolveAnchorTarget(canvas, "#%E0%A4%A")).toBeNull();
  });

  it.each(["#b_0005", "#fig-1"])("resolves figure wrapper %s and finds its adjacent caption", (href) => {
    const canvas = makeCanvas(`
      <div class="pf-block" data-block-id="b_0005" data-dom-id="fig-1">
        <div class="pf-block-text"><figure class="ltx_figure"><img src="figure.png" alt=""></figure></div>
      </div>
      <div class="pf-block" data-block-kind="caption">
        <div class="pf-block-text">Figure 1: End-to-end results.</div>
      </div>
    `);
    expect(resolveAnchorTarget(canvas, href, "Figure 1")).toEqual({
      element: canvas.querySelector("figure"), kind: "figure", index: "1",
      label: "Figure 1 · End-to-end results.", caption: "Figure 1: End-to-end results.",
    });
  });

  it.each(["#tab-1", "#b_0053", "#cell"])("resolves table %s to the semantic wrapper", (href) => {
    const canvas = makeCanvas(`
      <div class="pf-block" id="tab-1" data-block-id="b_0053" data-caption-preview="Table 1: Unified names">
        <div class="pf-block-text">
          <figure class="ltx_table"><table><tbody><tr><td id="cell">Writer</td></tr></tbody></table></figure>
        </div>
      </div>
    `);
    expect(resolveAnchorTarget(canvas, href)).toMatchObject({
      element: canvas.querySelector(".ltx_table"), kind: "table", label: "Table 1 · Unified names", index: "1",
    });
  });

  it("keeps a figure with an internal layout table and ignores an unrelated adjacent caption", () => {
    const canvas = makeCanvas(`
      <div class="pf-block" data-block-id="b_0010">
        <div class="pf-block-text"><figure><table><tbody><tr><td>Layout</td></tr></tbody></table></figure></div>
      </div>
      <div class="pf-block" data-block-kind="caption">Figure 2: Another figure.</div>
    `);
    expect(resolveAnchorTarget(canvas, "#b_0010", "Figure 1")).toEqual({
      element: canvas.querySelector("figure"), kind: "figure", label: "Figure 1", index: "1", caption: undefined,
    });
  });

  it("resolves equation wrappers and keeps the equation number", () => {
    const canvas = makeCanvas(`
      <div class="pf-block" data-block-id="b_0015" data-block-kind="equation">
        <div class="pf-block-text"><div class="ltx_equation"><span class="ltx_tag_equation">(4)</span>x = y</div></div>
      </div>
    `);
    expect(resolveAnchorTarget(canvas, "#b_0015")).toEqual({
      element: canvas.querySelector(".ltx_equation"), kind: "equation", label: "公式 (4)", index: "(4)",
    });
  });

  it.each([["equation", "equation"], ["paragraph", "ref"]])("resolves the %s wrapper to its paper content", (blockKind, kind) => {
    const canvas = makeCanvas(`
      <div class="pf-block" data-block-id="b_0042" data-block-kind="${blockKind}">
        <div class="pf-block-tools"><button>Ask</button></div>
        <div class="pf-block-text" data-block-id="b_0042"><span class="pf-math">x = y</span></div>
        <div class="pf-inline-card">Open inline explanation</div>
      </div>
    `);
    const result = resolveAnchorTarget(canvas, "#b_0042", "(4)");
    expect(result?.kind).toBe(kind);
    expect(result?.element).toBe(canvas.querySelector(".pf-block-text"));
    expect(result?.element.closest("[data-block-id]")?.getAttribute("data-block-id")).toBe("b_0042");
    if (kind === "equation") expect(result?.index).toBe("(4)");
    const preview = makeCanvas(cloneNodeSanitizedHtml(result!.element, "reference", "external"));
    expect(preview.querySelector(".pf-math")?.textContent).toBe("x = y");
    expect(preview.querySelector(".pf-block-tools, .pf-inline-card")).toBeNull();
  });

  it.each(["#bib.bib1", "#bib%2Ebib1", "#b_0172"])("resolves %s to a single bibliography entry", (href) => {
    const canvas = makeCanvas(`
      <div class="pf-block pf-block-bibliography" data-block-id="b_0172">
        <div class="pf-block-text"><div class="ltx_bibliography">
          <div class="ltx_bibitem" id="bib.bib1"><span class="ltx_tag_bibitem">[1]</span>Authors. A paper.</div>
        </div></div>
      </div>
      <div class="pf-block pf-block-bibliography" data-block-id="b_0173">
        <div class="pf-block-text"><div class="ltx_bibitem" id="bib.bib2">Authors. Another paper.</div></div>
      </div>
    `);
    expect(resolveAnchorTarget(canvas, href)).toMatchObject({
      element: canvas.querySelector(".ltx_bibitem"), kind: "citation",
    });
  });

  it("keeps a whole-list anchor generic when the block contains multiple entries", () => {
    const canvas = makeCanvas(`
      <div class="pf-block" data-block-id="b_0180">
        <div class="pf-block-text"><div class="ltx_bibitem">First entry</div><div class="ltx_bibitem">Second entry</div></div>
      </div>
    `);
    expect(resolveAnchorTarget(canvas, "#b_0180")).toMatchObject({
      element: canvas.querySelector(".pf-block-text"), kind: "ref",
    });
  });

  it("prefers the arXiv HTML citation over the equation role of a bibliography wrapper", () => {
    const canvas = makeCanvas(`
      <div class="pf-block pf-block-bibliography" data-block-kind="equation">
        <div class="pf-block-text">
          <ol><li class="ltx_bibitem" id="bib.bib65">Authors. A paper.</li></ol>
        </div>
      </div>
    `);
    expect(resolveAnchorTarget(canvas, "#bib.bib65")).toMatchObject({
      element: canvas.querySelector(".ltx_bibitem"), kind: "citation",
    });
  });

  it("resolves a URL-only footnote from the block kind and preserves the link", () => {
    const url = "https://example.org/notes";
    const canvas = makeCanvas(`
      <div class="pf-block" data-dom-id="footnote1" data-block-kind="footnote">
        <div class="pf-block-text"><a href="${url}">${url}</a></div>
      </div>
    `);
    const target = resolveAnchorTarget(canvas, "#footnote1");
    expect(target).toMatchObject({ element: canvas.querySelector(".pf-block"), kind: "footnote", index: "1" });
    const preview = makeCanvas(cloneNodeSanitizedHtml(target!.element, "preview", "external"));
    expect(preview.querySelector("a")?.href).toBe(url);
    expect(preview.querySelector("a")?.target).toBe("_blank");
  });

  it.each(["#section-b_0040", "#b_0040"])("finds the heading for %s before the section body", (href) => {
    const canvas = makeCanvas(`
      <div class="pf-block" data-section-id="section-b_0040">Preceding content</div>
      <div class="pf-block" data-block-id="b_0040" data-toc-heading-id="section-b_0040" data-block-kind="heading">
        <button>Toolbar</button>
        <div class="pf-block-text" data-block-id="b_0040">3.2 Memory Schema</div>
      </div>
    `);
    expect(resolveAnchorTarget(canvas, href, "Section 3.2")).toEqual({
      element: canvas.querySelector(".pf-block-text"),
      kind: "ref",
      label: "章节 · 3.2 Memory Schema",
    });
  });
});

describe("cloneNodeSanitizedHtml", () => {
  it.each([undefined, "external"] as const)("strips reader UI when cloning a whole block with links mode %s", (links) => {
    const source = makeCanvas(`
      <div class="pf-block">
        <div class="pf-block-tools"><button>Ask</button></div>
        <div class="pf-exhibit-toolbar-strip"><button>Pin</button></div>
        <div class="pf-block-note-indicator">Note</div>
        <div class="pf-grid-block-toolbar"><span>Grid controls</span></div>
        <span class="pf-margin-note">Method</span>
        <span class="pf-layout-step-number" aria-hidden="true">1</span>
        <div class="pf-focus-caption">Focus</div>
        <div class="pf-block-text"><p id="equation">x = y</p></div>
        <div class="pf-inline-card">Open inline explanation</div>
      </div>
    `);
    const block = source.querySelector<HTMLElement>(".pf-block")!;
    const chrome = ".pf-block-tools, .pf-exhibit-toolbar-strip, .pf-block-note-indicator, .pf-grid-block-toolbar, .pf-margin-note, .pf-layout-step-number, .pf-focus-caption, .pf-inline-card";
    const preview = makeCanvas(cloneNodeSanitizedHtml(block, "preview", links));
    expect(preview.querySelector(chrome)).toBeNull();
    expect(preview.querySelector("#preview_equation")?.textContent).toBe("x = y");
    expect(source.querySelectorAll(chrome)).toHaveLength(8);
  });
});
