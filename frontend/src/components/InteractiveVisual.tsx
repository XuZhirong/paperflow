import { isAllowedPaperAssetUrl, mapPaperSrcset } from "../lib/assetUrl";
import { isPublicMode } from "../lib/runtime";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import serifNormal from "@fontsource-variable/newsreader/files/newsreader-latin-opsz-normal.woff2?inline";
import serifItalic from "@fontsource-variable/newsreader/files/newsreader-latin-opsz-italic.woff2?inline";
import { observeAppearance } from "../lib/appearance";

const THEME_VARS = {
  "--bg": "--pf-bg-canvas",
  "--bg-canvas": "--pf-bg-canvas",
  "--surface": "--pf-bg-surface",
  "--bg-surface": "--pf-bg-surface",
  "--subtle": "--pf-bg-subtle",
  "--sheet": "--pf-bg-sheet",
  "--bg-sheet": "--pf-bg-sheet",
  "--glass": "--pf-bg-glass",
  "--text": "--pf-text-primary",
  "--ink": "--pf-text-primary",
  "--text-secondary": "--pf-text-secondary",
  "--muted": "--pf-text-muted",
  "--ink-muted": "--pf-text-muted",
  "--accent": "--pf-accent",
  "--accent-ink": "--pf-accent-ink",
  "--accent-hover": "--pf-accent-hover",
  "--accent-border": "--pf-accent-border",
  "--accent-soft": "--pf-accent-soft",
  "--sem-method": "--pf-sem-method",
  "--sem-result": "--pf-sem-result",
  "--sem-limit": "--pf-sem-limit",
  "--sem-star": "--pf-sem-star",
  "--border": "--pf-border",
  "--border-subtle": "--pf-border-subtle",
  "--border-strong": "--pf-border-strong",
  "--font-sans": "--pf-font-sans",
  "--font-serif-zh": "--pf-font-serif-zh",
  "--font-mono": "--pf-font-mono",
};

const SVG_NS = "http://www.w3.org/2000/svg";
const XLINK_NS = "http://www.w3.org/1999/xlink";
const USE_ATTRIBUTES = new Set(["id", "href", "xlink:href", "x", "y", "width", "height", "transform"]);
const SVG_COORDINATE = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?(?:px)?$/i;

function expandSvgUses(fragment: DocumentFragment) {
  // Bound fan-out as well as depth when several uses reference the same large group.
  let remainingNodes = 4096;
  const expand = (use: Element, depth: number): SVGGElement | null => {
    if (depth >= 4 || remainingNodes <= 0 || use.namespaceURI !== SVG_NS) return null;
    const href = (use.getAttribute("href") ?? use.getAttributeNS(XLINK_NS, "href"))?.trim();
    if (!href?.startsWith("#")) return null;
    const source = fragment.getElementById(href.slice(1));
    if (!source || source.namespaceURI !== SVG_NS) return null;
    const size = 1 + source.querySelectorAll("*").length;
    if (size > remainingNodes) return null;
    remainingNodes -= size;

    const group = document.createElementNS(SVG_NS, "g");
    for (const attr of use.attributes) {
      if (!USE_ATTRIBUTES.has(attr.name)) group.setAttributeNodeNS(document.importNode(attr));
    }
    const clone = source.cloneNode(true) as SVGElement;
    clone.removeAttribute("id");
    clone.querySelectorAll("[id]").forEach((element) => element.removeAttribute("id"));
    const nestedUses = clone.localName === "use" ? [clone] : [...clone.querySelectorAll("use")];

    const x = use.getAttribute("x")?.trim() || "0";
    const y = use.getAttribute("y")?.trim() || "0";
    const transforms = [use.getAttribute("transform")?.trim()].filter(Boolean);
    if (transforms[0] === "none") transforms.pop();
    let destination: SVGElement = group;
    if (SVG_COORDINATE.test(x) && SVG_COORDINATE.test(y) && !group.style.transform) {
      // The instance's transform acts on the already translated content.
      transforms.push(`translate(${x.replace(/px$/i, "")}, ${y.replace(/px$/i, "")})`);
    } else {
      // Keep viewport-relative lengths and translations under a CSS transform valid.
      destination = document.createElementNS(SVG_NS, "svg");
      destination.setAttribute("x", x);
      destination.setAttribute("y", y);
      destination.setAttribute("style", "width:100%;height:100%;overflow:visible");
      group.append(destination);
    }
    if (transforms.length) group.setAttribute("transform", transforms.join(" "));

    // A symbol needs an SVG viewport when instantiated outside a use shadow tree.
    let instance = clone;
    if (clone.localName === "symbol") {
      instance = document.createElementNS(SVG_NS, "svg");
      for (const attr of clone.attributes) instance.setAttributeNodeNS(document.importNode(attr));
      instance.append(...clone.childNodes);
    }
    if (instance.localName === "svg") {
      for (const attribute of ["width", "height"]) {
        const value = use.getAttribute(attribute);
        if (value !== null) instance.setAttribute(attribute, value);
      }
    }
    destination.append(instance);
    for (const nested of nestedUses) {
      const expanded = expand(nested, depth + 1);
      if (expanded) nested.replaceWith(expanded);
    }
    return group;
  };

  // Resolve all references before changing the source DOM, including use elements in defs.
  const replacements = [...fragment.querySelectorAll("svg use")].map((use) => [use, expand(use, 0)] as const);
  for (const [use, expanded] of replacements) {
    if (expanded) use.replaceWith(expanded);
  }
}

function readTheme() {
  const root = document.documentElement;
  const style = getComputedStyle(root);
  const vars = Object.fromEntries(Object.entries(THEME_VARS).map(([key, css]) => [
    key, style.getPropertyValue(css).trim(),
  ]));
  vars["--font-serif"] = `${style.getPropertyValue("--pf-font-serif-latin").trim()}, ${vars["--font-serif-zh"]}`;
  return {
    theme: root.dataset.theme === "dark" ? "dark" : "light",
    palette: root.dataset.palette ?? "paper",
    vars,
  };
}

function diagramImageSources(fragment: DocumentFragment): string[] {
  const sources = new Set<string>();
  const recordAsset = (value: string): string | null => {
    if (!isAllowedPaperAssetUrl(value)) return null;
    const url = new URL(value, document.baseURI);
    const source = url.origin + url.pathname;
    // Only exact image paths make it into the policy. Query strings may carry preview tokens.
    if (!/^[a-z0-9._~:/%-]+\.(?:avif|gif|ico|jpe?g|png|svg|webp)$/i.test(source)) return null;
    sources.add(source);
    return value;
  };
  for (const img of fragment.querySelectorAll("img")) {
    recordAsset(img.getAttribute("src") ?? "");
    const srcset = img.getAttribute("srcset");
    if (srcset) mapPaperSrcset(srcset, recordAsset);
  }
  for (const image of fragment.querySelectorAll("image, feImage")) {
    recordAsset(image.getAttribute("href") ?? "");
    recordAsset(image.getAttribute("xlink:href") ?? "");
  }
  return Array.from(sources);
}

function buildVisualDocument(
  html: string, token: string, compact: boolean, heightLimit: number, staticVisual: boolean, bundledVisual: boolean,
): string {
  const fragment = document.createElement("template");
  fragment.innerHTML = html;
  fragment.content.querySelectorAll("meta, base, svg script").forEach((el) => el.remove());
  fragment.content.querySelectorAll('[id="pf-visual-content"]').forEach((el) => el.removeAttribute("id"));
  expandSvgUses(fragment.content);
  if (staticVisual) {
    fragment.content.querySelectorAll("script, iframe, object, embed, link").forEach((node) => node.remove());
    for (const node of fragment.content.querySelectorAll("*")) {
      for (const name of node.getAttributeNames()) {
        if (name.startsWith("on") || name === "tabindex" ||
            (node.localName === "a" && (name === "href" || name === "xlink:href"))) node.removeAttribute(name);
      }
    }
    for (const svg of fragment.content.querySelectorAll<SVGSVGElement>("svg[viewBox]")) {
      if (svg.ownerSVGElement) continue;
      const [, , width, height] = svg.getAttribute("viewBox")!.trim().split(/[ ,]+/).map(Number);
      if (!width || !height || width < 40 || height < 40) continue;
      svg.style.maxWidth = `min(100%, ${Math.round(width * 1.08)}px)`;
      svg.style.maxHeight = `${compact ? 360 : 560}px`;
      svg.style.width = "auto";
      svg.style.height = "auto";
      svg.style.display = "block";
      svg.style.marginInline = "auto";
      svg.setAttribute("preserveAspectRatio", "xMidYMid meet");
    }
  }
  for (const script of fragment.content.querySelectorAll("script")) {
    // Adapt the generated snippet's documented jump call to the authenticated host protocol.
    script.textContent = script.textContent.replace(
      /(?<![\w$.])(?:window\s*(?:\?\.|\.)\s*)?parent\s*(?:\?\.|\.)\s*postMessage\s*\(/g,
      "window.pfVisualPostMessage(",
    );
  }

  const imageSources = ["data:", ...(bundledVisual ? diagramImageSources(fragment.content) : [])].join(" ");
  const { theme, palette, vars } = readTheme();
  const css = Object.entries(vars).map(([key, value]) => `${key}:${value};`).join("");
  const doc = `<!doctype html>
<html lang="zh-CN" data-theme="${theme}" data-palette="${palette}">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; ${staticVisual ? "script-src 'none'" : "script-src 'unsafe-inline'"}; img-src ${imageSources}; font-src data:; base-uri 'none'; form-action 'none';">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer">
<style>
  @font-face { font-family: "Newsreader Variable"; font-style: normal; font-weight: 200 800; font-display: swap; src: url("${serifNormal}") format("woff2"); }
  @font-face { font-family: "Newsreader Variable"; font-style: italic; font-weight: 200 800; font-display: swap; src: url("${serifItalic}") format("woff2"); }
  :root { ${css} color-scheme: ${theme}; overflow: hidden; }
  *, *::before, *::after { box-sizing: border-box; }
  body { margin: 0; padding: 0; background: var(--bg); color: var(--text);
    font: 13px/1.55 var(--font-sans); overflow-x: hidden; }
  button, input, select { font: inherit; }
  #pf-visual-content { display: flow-root; }
  :where(#pf-visual-content) svg[hidden] { display: none !important; }
  ${staticVisual ? ".mode-bar, button[data-mode] { display: none !important; }" : ""}
  ${staticVisual ? "html:root { overflow: auto; } button { display: none !important; }" : ""}
  @media (prefers-reduced-motion: reduce) {
    #pf-visual-content *, #pf-visual-content *::before, #pf-visual-content *::after {
      animation-duration: 0.01ms !important;
      transition-duration: 0.01ms !important;
      scroll-behavior: auto !important;
    }
  }
</style>
<script>
(() => {
  const token = ${JSON.stringify(token)};
  const parentOrigin = ${JSON.stringify(window.location.origin)};
  window.pfVisualPostMessage = (data) => {
    if (data?.type === "pf-jump-section" && typeof data.section === "string") {
      parent.postMessage({ type: data.type, section: data.section, token }, parentOrigin);
    }
  };
  addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !event.isComposing) {
      parent.postMessage({ type: "pf-visual-escape", token }, parentOrigin);
    }
  }, true);
  addEventListener("message", ({ origin, source, data }) => {
    if (source !== parent || origin !== parentOrigin ||
        data?.token !== token || data.type !== "pf-visual-theme") return;
    const root = document.documentElement;
    root.dataset.theme = data.theme;
    root.dataset.palette = data.palette;
    root.style.colorScheme = data.theme;
    for (const [key, value] of Object.entries(data.vars)) root.style.setProperty(key, value);
  });
  window.pfMeasureVisual = (content) => {
    delete window.pfMeasureVisual;
    let last = 0, lastWidth = 0, lastViewport = 0, previousMeasure = 0;
    let lastOverflow = false;
    const guarded = new WeakMap();
    const report = () => {
      if (document.readyState === "loading" || !content.isConnected ||
          content.parentElement !== document.body || content.id !== "pf-visual-content") return;
      for (const svg of content.querySelectorAll("svg[viewBox]")) {
        if (svg.ownerSVGElement) continue;
        const { width, height } = svg.viewBox.baseVal;
        if (width < 40 || height < 40 || guarded.get(svg) === width) continue;
        guarded.set(svg, width);
        svg.style.maxWidth = "min(100%, " + Math.round(width * 1.08) + "px)";
        svg.style.maxHeight = "${compact ? 360 : 560}px";
        svg.style.width = "auto";
        svg.style.height = "auto";
        svg.style.display = "block";
        svg.style.marginInline = "auto";
        svg.setAttribute("preserveAspectRatio", "xMidYMid meet");
      }
      const measured = Math.ceil(content.getBoundingClientRect().height);
      const width = innerWidth;
      const viewport = innerHeight;
      const feedback = last > 0 && width === lastWidth && viewport === last &&
        viewport > lastViewport && measured > previousMeasure &&
        Math.abs(measured - previousMeasure - (viewport - lastViewport)) <= 1;
      // Viewport-dependent content must not grow the frame again in response to its own resize.
      const height = feedback ? last : Math.min(${heightLimit}, Math.max(160, measured));
      const overflow = measured > height;
      lastWidth = width;
      lastViewport = viewport;
      previousMeasure = measured;
      document.documentElement.style.overflowY = overflow ? "auto" : "hidden";
      if (height === last && overflow === lastOverflow) return;
      last = height;
      lastOverflow = overflow;
      parent.postMessage({ type: "pf-visual-height", token, height, overflow }, parentOrigin);
    };
    new ResizeObserver(report).observe(content);
    addEventListener("resize", report);
    addEventListener("DOMContentLoaded", report, { once: true });
  };
})();
</script>
</head>
<body><div id="pf-visual-content" class="pf-visual-document">
<script>window.pfMeasureVisual(document.currentScript.parentElement);</script>${fragment.innerHTML}
<style>
  .pf-visual-document :where(.pf-vis, .pf-dmd) .detail { min-block-size: 34px; padding: 5px 10px; font-size: 12px; }
  ${compact ? ".pf-visual-document .pf-vis button { padding: 2px 8px; font-size: 11.5px; }" : ""}
</style>
</div></body>
</html>`;
  return staticVisual ? doc.replace(/<script\b[^>]*>[\s\S]*?<\/script\s*>/gi, "") : doc;
}

export default function InteractiveVisual({
  html, title, onJumpToSection, onEscape, compact = false, onExpand, sourceOrigin,
}: {
  html: string;
  sourceOrigin?: "local" | "community";
  title: string;
  onJumpToSection: (section: string) => void;
  onEscape?: () => void;
  compact?: boolean;
  onExpand?: () => void;
}) {
  const bundledVisual = isPublicMode() || sourceOrigin === "community";
  const staticVisual = bundledVisual || !/<script[\s>]/i.test(html);
  const iframeRef = useRef<HTMLIFrameElement>(null);
  const [measurement, setMeasurement] = useState<{ token: string; height: number; overflow: boolean }>();
  const heightLimit = compact ? 540 : 1100;
  const token = useMemo(() => crypto.randomUUID?.() ??
    Array.from(crypto.getRandomValues(new Uint32Array(4)), (value) => value.toString(16)).join("-"), [html, compact]);
  const [appearance, setAppearance] = useState(0);
  const [staticHeight, setStaticHeight] = useState(200);
  const srcDoc = useMemo(
    () => buildVisualDocument(html, token, compact, heightLimit, staticVisual, bundledVisual),
    [html, token, compact, heightLimit, staticVisual, bundledVisual, appearance],
  );
  useLayoutEffect(() => {
    const iframe = iframeRef.current;
    if (!staticVisual || !iframe) return;
    const template = document.createElement("template");
    template.innerHTML = html;
    const svg = template.content.querySelector("svg:not([hidden])");
    const dimensions = svg?.getAttribute("viewBox")?.trim().split(/[ ,]+/).map(Number);
    const width = dimensions?.[2] || Number(svg?.getAttribute("width")) || 720;
    const height = dimensions?.[3] || Number(svg?.getAttribute("height")) || 410;
    const size = () => {
      const renderedWidth = Math.min(width * 1.08, iframe.clientWidth || 320);
      const renderedHeight = Math.min(compact ? 360 : 560, Math.ceil(renderedWidth * height / width));
      setStaticHeight(Math.min(heightLimit, Math.max(160, renderedHeight + 86)));
    };
    size();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(size);
    observer.observe(iframe);
    return () => observer.disconnect();
  }, [staticVisual, html, heightLimit, compact]);
  const ready = measurement?.token === token;

  useLayoutEffect(() => {
    if (staticVisual) return;
    const onMessage = ({ source, origin, data }: MessageEvent) => {
      if (origin !== "null" || source !== iframeRef.current?.contentWindow || data?.token !== token) return;
      if (data.type === "pf-visual-height" && typeof data.height === "number" && Number.isFinite(data.height)) {
        const height = Math.min(heightLimit, Math.max(160, Math.ceil(data.height)));
        const overflow = data.overflow === true || data.height > heightLimit;
        setMeasurement((current) => current?.token === token && current.height === height && current.overflow === overflow
          ? current : { token, height, overflow });
      } else if (data.type === "pf-jump-section" && typeof data.section === "string") {
        const section = data.section.trim();
        if (section && section.length <= 240) onJumpToSection(section);
      } else if (data.type === "pf-visual-escape") {
        onEscape?.();
      }
    };
    window.addEventListener("message", onMessage);
    return () => window.removeEventListener("message", onMessage);
  }, [token, heightLimit, onJumpToSection, onEscape, staticVisual]);

  const syncTheme = useCallback(() => {
    if (staticVisual) return;
    iframeRef.current?.contentWindow?.postMessage({ type: "pf-visual-theme", token, ...readTheme() }, "*");
  }, [token, staticVisual]);
  useEffect(() => observeAppearance(staticVisual ? () => setAppearance((value) => value + 1) : syncTheme), [syncTheme, staticVisual]);

  return <><iframe
    ref={iframeRef}
    title={title}
    className={`pf-interactive-visual${ready || staticVisual ? " is-ready" : ""}`}
    sandbox={staticVisual ? "" : "allow-scripts"}
    referrerPolicy="no-referrer"
    srcDoc={srcDoc}
    onLoad={syncTheme}
    style={{ height: staticVisual ? staticHeight : ready ? measurement.height : 200 }}
  />
    {compact && ready && measurement.overflow && onExpand && (
      <div className="pf-visual-overflow">
        <button type="button" className="pf-micro-action" onClick={onExpand}>全屏查看</button>
      </div>
    )}
  </>;
}
