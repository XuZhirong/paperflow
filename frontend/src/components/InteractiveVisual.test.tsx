// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";
import InteractiveVisual from "./InteractiveVisual";

function renderVisual(html: string) {
  const host = document.createElement("div");
  const root = createRoot(host);
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  try {
    act(() => root.render(<InteractiveVisual html={html} title="Diagram" onJumpToSection={vi.fn()} />));
    return new DOMParser().parseFromString(host.querySelector("iframe")!.srcdoc, "text/html");
  } finally {
    act(() => root.unmount());
    vi.unstubAllGlobals();
  }
}

it("expands local href and xlink instances in place with CSS hooks and transforms", () => {
  const visual = renderVisual(`
    <div class="pf-vis"><svg>
      <defs><g id="box" class="node"><rect id="face" class="face" width="40" height="30"/></g></defs>
      <use href="#box" x="10" y="20" class="plain"/>
      <use id="instance" xlink:href="#box" x="10" y="20" transform="scale(2)"
        class="styled" stroke="var(--accent)" style="opacity:.8" editor:label="instance"/>
    </svg></div>`);
  expect(visual.querySelector("g.plain")?.getAttribute("transform")).toBe("translate(10, 20)");
  const instance = visual.querySelector("g.styled")!;
  expect(instance.getAttribute("transform")).toBe("scale(2) translate(10, 20)");
  expect(instance.getAttribute("stroke")).toBe("var(--accent)");
  expect(instance.getAttribute("style")).toBe("opacity:.8");
  expect(instance.getAttribute("editor:label")).toBe("instance");
  expect(instance.querySelector(".node > rect.face")).not.toBeNull();
  expect(instance.querySelector("[id]")).toBeNull();
  expect(instance.hasAttribute("id")).toBe(false);
  expect(visual.querySelectorAll("#box, #face")).toHaveLength(2);
  expect(visual.querySelector("use")).toBeNull();
});

it("expands nested symbols and caps recursive references at four levels", () => {
  const visual = renderVisual(`
    <svg><defs>
      <symbol id="tile" viewBox="0 0 10 10"><rect class="face" width="10" height="10"/></symbol>
      <g id="nested"><use href="#tile" width="20" height="30"/></g>
      <g id="cycle"><use href="#cycle"/></g>
    </defs>
    <use class="outer" href="#nested"/><use class="bounded" href="#cycle"/>
    </svg>`);
  const tile = visual.querySelector(".outer svg")!;
  expect(tile.getAttribute("viewBox")).toBe("0 0 10 10");
  expect(tile.getAttribute("width")).toBe("20");
  expect(tile.getAttribute("height")).toBe("30");
  expect(tile.querySelector("rect.face")).not.toBeNull();
  expect(visual.querySelectorAll(".bounded g")).toHaveLength(7);
  expect(visual.querySelector(".bounded [id]")).toBeNull();
});

it.each([
  { mode: "public", origin: "local", scripts: true, expected: "" },
  { mode: "local", origin: "community", scripts: true, expected: "" },
  { mode: "local", origin: "local", scripts: false, expected: "" },
  { mode: "local", origin: "local", scripts: true, expected: "allow-scripts" },
] as const)("isolates $mode/$origin diagrams with scripts=$scripts", ({ mode, origin, scripts, expected }) => {
  vi.stubEnv("VITE_APP_MODE", mode);
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  const host = document.createElement("div");
  const root = createRoot(host);
  try {
    const html = '<div class="mode-bar"><button data-mode="a">切换</button></div><svg viewBox="0 0 120 90"><rect width="120" height="90" /></svg>' +
      (scripts ? "<script>document.documentElement.dataset.diagram = 'active';</script>" : "");
    act(() => root.render(<InteractiveVisual html={html} title="Mechanism" sourceOrigin={origin} onJumpToSection={vi.fn()} />));
    const iframe = host.querySelector("iframe")!;
    expect(iframe.getAttribute("sandbox")).toBe(expected);
    const parsed = new DOMParser().parseFromString(iframe.srcdoc, "text/html");
    expect(parsed.querySelector("svg rect")).not.toBeNull();
    if (!expected) {
      expect(parsed.querySelector("script")).toBeNull();
      expect(iframe.srcdoc).toContain(".mode-bar, button[data-mode] { display: none !important; }");
    } else {
      expect(parsed.querySelector("script")).not.toBeNull();
    }
  } finally {
    act(() => root.unmount());
    vi.unstubAllEnvs();
    vi.unstubAllGlobals();
  }
});

it("allows only referenced publication images in the static diagram policy", () => {
  vi.stubEnv("VITE_APP_MODE", "public");
  vi.stubEnv("VITE_PUBLIC_DATA_URL", "https://data.example.com/published");
  const image = "https://data.example.com/published/paper/rev/assets/fig.webp";
  try {
    const doc = renderVisual(`
      <img src="${image}?v=1" srcset="${image} 1x, ${image.replace("fig.webp", "fig-2x.webp")} 2x">
      <svg><image href="${image.replace("fig.webp", "details.png")}"></image></svg>
      <img src="https://third-party.example/pixel.png">
      <img src="https://data.example.com/published/paper/rev/assets/x;img-src.png">
    `);
    const policy = doc.querySelector('meta[http-equiv="Content-Security-Policy"]')?.getAttribute("content");
    expect(policy).toContain("script-src 'none'");
    expect(policy).toContain(`img-src data: ${image} ${image.replace("fig.webp", "fig-2x.webp")} ${image.replace("fig.webp", "details.png")};`);
    expect(policy).not.toMatch(/third-party|x;img-src|\?v=/);
  } finally {
    vi.unstubAllEnvs();
  }
});
