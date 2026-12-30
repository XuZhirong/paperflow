// @vitest-environment jsdom
import { afterEach, expect, it, vi } from "vitest";
import { sanitizeDiagramSvg, sanitizePaperHtml } from "./markdown";

afterEach(() => vi.unstubAllEnvs());

const fragment = (html: string) => {
  const template = document.createElement("template");
  template.innerHTML = sanitizePaperHtml(html);
  return template.content;
};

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
