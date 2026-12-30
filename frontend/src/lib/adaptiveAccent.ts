const MINERAL_HUES = [162, 205, 12, 332, 180, 34] as const;
const SAMPLE_SIZE = 24;
const BIN_COUNT = 24;

export function fallbackAccentHue(identity: string): number {
  let hash = 0x811c9dc5;
  for (const character of identity.normalize("NFKC").toLowerCase().trim()) {
    hash = Math.imul(hash ^ character.codePointAt(0)!, 0x01000193);
  }
  return MINERAL_HUES[(hash >>> 0) % MINERAL_HUES.length]!;
}

function dominantHue(pixels: Uint8ClampedArray): number | null {
  const bins = new Float32Array(BIN_COUNT);
  for (let i = 0; i < pixels.length; i += 4) {
    const r = pixels[i]! / 255;
    const g = pixels[i + 1]! / 255;
    const b = pixels[i + 2]! / 255;
    const opacity = pixels[i + 3]! / 255;
    const max = Math.max(r, g, b);
    const min = Math.min(r, g, b);
    const chroma = max - min;
    if (opacity < 0.35 || chroma < 0.12 || (min + max) / 2 < 0.15) continue;
    const sector = max === r ? (g - b) / chroma : max === g ? 2 + (b - r) / chroma : 4 + (r - g) / chroma;
    const hue = (sector * 60 + 360) % 360;
    const bin = Math.round(hue * BIN_COUNT / 360) % BIN_COUNT;
    bins[bin]! += chroma * opacity;
  }

  // Combine neighboring hues so a color split by a bin edge still wins.
  const weightAt = (index: number) => bins[(index + BIN_COUNT) % BIN_COUNT]!;
  let peak = 0;
  let score = 0;
  for (let i = 0; i < BIN_COUNT; i += 1) {
    const weight = weightAt(i) + 0.5 * (weightAt(i - 1) + weightAt(i + 1));
    if (weight > score) { peak = i; score = weight; }
  }
  if (score < 2) return null;
  const previous = weightAt(peak - 1);
  const next = weightAt(peak + 1);
  const offset = (next - previous) / (previous + weightAt(peak) + next);
  return Math.round((360 + (peak + offset) * 360 / BIN_COUNT) % 360) % 360;
}

export function sampleEmblemHue(iconUrl: string, signal: AbortSignal): Promise<number | null> {
  return new Promise((resolve) => {
    if (signal.aborted) { resolve(null); return; }
    let url: URL;
    try {
      url = new URL(iconUrl, document.baseURI);
    } catch {
      resolve(null);
      return;
    }
    if (!["http:", "https:"].includes(url.protocol) && !/^data:image\//i.test(iconUrl)) {
      resolve(null);
      return;
    }

    const image = new Image();
    image.crossOrigin = "anonymous";
    image.referrerPolicy = "no-referrer";
    const finish = (hue: number | null) => {
      clearTimeout(timer);
      signal.removeEventListener("abort", cancel);
      image.onload = image.onerror = null;
      image.removeAttribute("src");
      resolve(hue);
    };
    const cancel = () => finish(null);
    const timer = window.setTimeout(cancel, 3000);
    signal.addEventListener("abort", cancel, { once: true });
    image.onerror = cancel;
    image.onload = () => {
      try {
        const canvas = document.createElement("canvas");
        canvas.width = canvas.height = SAMPLE_SIZE;
        const ctx = canvas.getContext("2d", { willReadFrequently: true });
        if (!ctx || !image.naturalWidth || !image.naturalHeight) { finish(null); return; }
        const scale = SAMPLE_SIZE / Math.max(image.naturalWidth, image.naturalHeight);
        const width = image.naturalWidth * scale;
        const height = image.naturalHeight * scale;
        ctx.drawImage(image, (SAMPLE_SIZE - width) / 2, (SAMPLE_SIZE - height) / 2, width, height);
        finish(dominantHue(ctx.getImageData(0, 0, SAMPLE_SIZE, SAMPLE_SIZE).data));
      } catch {
        finish(null);
      }
    };
    image.src = url.href;
  });
}

function linearChannel(c: number): number {
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
}

function luminance(hue: number, saturation: number, lightness: number): number {
  const l = lightness / 100;
  const a = saturation / 100 * Math.min(l, 1 - l);
  const rgb = [0, 8, 4].map((n) => {
    const k = (n + hue / 30) % 12;
    const c = l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1));
    return linearChannel(c);
  });
  return rgb[0]! * 0.2126 + rgb[1]! * 0.7152 + rgb[2]! * 0.0722;
}

export function adaptiveAccent(hue: number, theme: "light" | "dark") {
  const dark = theme === "dark";
  const saturation = dark ? 40 : 36;
  let lightness = dark ? 65 : 39;
  const onAccent = dark ? "#191918" : "#FFFFFF";
  if (dark) {
    const inkY = linearChannel(25 / 255) * 0.9278 + linearChannel(24 / 255) * 0.0722;
    while ((luminance(hue, saturation, lightness) + 0.05) / (inkY + 0.05) < 4.5) lightness += 1;
  } else {
    while (lightness > 20 && luminance(hue, saturation, lightness) > 0.175) lightness -= 1;
  }
  const color = (l: number, alpha = 1) => alpha === 1
    ? `hsl(${hue}, ${saturation}%, ${l}%)`
    : `hsla(${hue}, ${saturation}%, ${l}%, ${alpha})`;
  // Accent-colored text has a separate contrast target against the page surface.
  const surfaceY = dark ? 0.025 : 0.85;
  let inkLightness = lightness;
  while (inkLightness > 0 && inkLightness < 100) {
    const inkY = luminance(hue, saturation, inkLightness);
    const contrast = (Math.max(inkY, surfaceY) + 0.05) / (Math.min(inkY, surfaceY) + 0.05);
    if (contrast >= 4.5) break;
    inkLightness += dark ? 1 : -1;
  }
  return {
    "--pf-accent": color(lightness),
    "--pf-accent-hover": color(lightness + (dark ? 6 : -6)),
    "--pf-accent-soft": color(lightness, dark ? 0.10 : 0.06),
    "--pf-accent-border": color(lightness, dark ? 0.22 : 0.17),
    "--pf-masthead-halo": color(lightness, dark ? 0.12 : 0.07),
    "--pf-accent-ink": color(inkLightness),
    "--pf-on-accent": onAccent,
    "--pf-on-accent-hover": onAccent,
  };
}
