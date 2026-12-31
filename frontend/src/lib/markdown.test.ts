// @vitest-environment jsdom
import katex from "katex";
import { afterEach, expect, it, vi } from "vitest";
import { sanitizeDiagramSvg, sanitizePaperHtml } from "./markdown";

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllEnvs();
});

const fragment = (html: string) => {
  const template = document.createElement("template");
  template.innerHTML = sanitizePaperHtml(html);
  return template.content;
};

it("renders listing MathML through KaTeX while preserving radicals, anchors and inline punctuation", () => {
  const radical = String.raw`f\leftarrow\sqrt{T/(H\cdot W)}`;
  const dom = fragment(String.raw`
    <figure class="ltx_float_algorithm"><div class="ltx_listingline">
      <span class="ltx_tag_listingline">4:</span>
      <span style="float: right"><math alttext="\triangleright"><mo>⊳</mo></math>Ideal scaling</span>
      Scale <math id="scaling"><semantics>
        <mi>f</mi><annotation encoding="application/x-tex">${radical}</annotation>
      </semantics></math>, then round.
    </div></figure>
    <div class="ltx_lstlisting"><math alttext="x^2"><mi>x</mi></math><math><mi>y</mi></math></div>
    <p><math id="unrelated" alttext="x"><mi>x</mi></math></p>
  `);
  const formula = dom.querySelector("#scaling");
  expect(formula?.getAttribute("data-latex")).toBe(radical);
  expect(formula?.querySelector(".katex-html .sqrt svg path")).not.toBeNull();
  expect(formula?.querySelector(".mbin")?.textContent).toBe("⋅");
  const line = dom.querySelector(".ltx_listingline")!;
  expect([...line.children].map((element) => element.className)).toEqual([
    "ltx_tag_listingline", "pf-algorithm-statement", "pf-algorithm-comment",
  ]);
  expect(dom.querySelector(".pf-algorithm-statement")?.textContent).toMatch(/Scale .*?, then round\./s);
  expect(dom.querySelector(".pf-algorithm-comment .katex-html")).not.toBeNull();
  expect(dom.querySelector(".ltx_lstlisting .katex")).not.toBeNull();
  expect(dom.querySelector(".ltx_lstlisting math")?.textContent).toBe("y");
  expect(dom.querySelector("math#unrelated")).not.toBeNull();
});

it.each([String.raw`\bm{\mycustommacro{x}}`, String.raw`\mathbbm{1}`, String.raw`\mycustommacro{x}`])(
  "preserves the native MathML for unsupported TeX %s",
  (tex) => {
    const dom = fragment(`<div class="ltx_listing">
      <math id="native" alttext="${tex}"><mi mathvariant="bold">x</mi></math>
      <span class="pf-math" data-latex="${tex}"></span>
    </div>`);
    expect(dom.querySelector("math#native > mi")?.textContent).toBe("x");
    expect(dom.querySelector("math#native")?.getAttribute("alttext")).toBe(tex);
    expect(dom.querySelector(".pf-math .katex")?.textContent).toMatch(/\\(?:mathbbm|mycustommacro)/);
  },
);

it("renders known bold macros through KaTeX", () => {
  const dom = fragment(String.raw`<div class="ltx_listing"><math alttext="\bm{x}"><mi mathvariant="bold">x</mi></math></div>`);
  expect(dom.querySelector(".katex .boldsymbol")?.textContent).toBe("x");
});

it("preserves display math when an upgraded listing is sanitized again", () => {
  const html = String.raw`<div class="ltx_listing">
    <math id="display" display="block" alttext="\sqrt{T/(H\cdot W)}"><msqrt><mi>T</mi></msqrt></math>
  </div>`;
  for (const input of [html, sanitizePaperHtml(html)]) {
    const dom = fragment(input);
    expect(dom.querySelector('#display[data-display="block"] > .katex-display .sqrt svg path')).not.toBeNull();
  }
});

it("skips a nested formula after replacing its outer MathML", () => {
  const render = vi.spyOn(katex, "renderToString");
  const nested = '<mrow><math alttext="y"><mi>y</mi></math></mrow>';
  fragment(`<div class="ltx_listing"><math>${nested}</math></div>`);
  expect(render.mock.calls.map(([latex]) => latex)).toEqual(["y"]);
  render.mockClear();

  const dom = fragment(`<div class="ltx_listing"><math alttext="x">${nested}</math></div>`);
  expect(dom.querySelector(".katex")?.textContent).toBe("x");
  expect(render.mock.calls.map(([latex]) => latex)).toEqual(["x"]);
});

it("falls back to sanitized MathML when annotation or alttext TeX requires trust", () => {
  const dom = fragment(String.raw`<div class="ltx_listing">
    <math onclick="alert(1)"><semantics><mi>x</mi><annotation encoding="application/x-tex">
      \href{javascript:alert(1)}{x}+\includegraphics{https://tracker.example/pixel.png}
    </annotation></semantics></math>
    <math alttext="\htmlStyle{background:url(https://tracker.example/pixel.png)}{x}"><mi>x</mi></math>
  </div>`);
  expect(dom.querySelectorAll(".katex")).toHaveLength(0);
  expect([...dom.querySelectorAll("math mi")].map((mi) => mi.textContent)).toEqual(["x", "x"]);
  expect(dom.querySelector("img, a, script, [onclick], [href], [src], [style*='tracker.example']")).toBeNull();
});

it("preserves local paper figures and strips tracking pixels including alternate srcset and SVG links", () => {
  vi.stubEnv("VITE_APP_MODE", "local");
  const asset = "/api/papers/pap_123/assets/a.png";
  const dom = fragment(`
    <img id="valid" src="${asset}" srcset="${asset} 1x, ${asset}?v=x 2x" />
    <img id="bad" src="https://tracker.example/pixel.gif" srcset="${asset} 1x, https://tracker.example/pixel.gif 2x" />
    <svg><image id="svg-good" href="${asset}"></image>
    <image id="svg-bad" href="https://tracker.example/pixel" xlink:href="//tracker.example/also"></image>
    <feImage id="filter-bad" xlink:href="https://tracker.example/filter"></feImage></svg>
  `);
  expect(dom.querySelector("#valid")?.getAttribute("src")).toBe(asset);
  expect(dom.querySelector("#valid")?.getAttribute("srcset")).toContain("?v=x 2x");
  expect(dom.querySelector("#bad")?.hasAttribute("src")).toBe(false);
  expect(dom.querySelector("#bad")?.hasAttribute("srcset")).toBe(false);
  expect(dom.querySelector("#svg-good")?.getAttribute("href")).toBe(asset);
  expect(dom.querySelector("#svg-bad")?.hasAttribute("href")).toBe(false);
  expect(dom.querySelector("#svg-bad")?.hasAttribute("xlink:href")).toBe(false);
  expect(dom.querySelector("#filter-bad")?.hasAttribute("xlink:href")).toBe(false);
});

it("keeps published images and removes local paths, tracking URLs and encoded traversal in public mode", () => {
  vi.stubEnv("VITE_APP_MODE", "public");
  vi.stubEnv("VITE_PUBLIC_DATA_URL", "https://data.example.com/published");
  const url = "https://data.example.com/published/paper/rev/assets/a.webp";
  const dom = fragment(`
    <img src="${url}"><img src="/api/papers/paper/assets/a.webp">
    <img src="https://data.example.com/published/%2e%2e/a.webp"><img src="https://tracker.example/a.webp">
    <svg><image xlink:href="${url}"></image><image xlink:href="https://tracker.example/t.webp"></image></svg>
  `);
  expect([...dom.querySelectorAll("img")].map((img) => img.getAttribute("src"))).toEqual([url, null, null, null]);
  expect([...dom.querySelectorAll("image")].map((img) => img.getAttribute("xlink:href"))).toEqual([url, null]);
});

it("strips external color profiles and marker shorthand while preserving local markers", () => {
  const safe = sanitizeDiagramSvg(`<svg>
    <path id="external" color-profile="url(https://tracker.example/profile)" marker="url(https://tracker.example/arrow.svg#tail)" />
    <path id="local" color-profile="sRGB" marker-start="url(#tail)" />
  </svg>`);
  const template = document.createElement("template");
  template.innerHTML = safe;
  const external = template.content.querySelector("#external");
  const local = template.content.querySelector("#local");
  expect(external?.getAttributeNames()).toEqual(["id"]);
  expect(local?.getAttribute("color-profile")).toBe("sRGB");
  expect(local?.getAttribute("marker-start")).toBe("url(#tail)");
});
