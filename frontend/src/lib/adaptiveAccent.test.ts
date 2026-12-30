import { expect, it } from "vitest";
import { adaptiveAccent } from "./adaptiveAccent";

function hslToRgb(color: string) {
  const [h, saturation, lightness] = color.match(/-?\d+(?:\.\d+)?/g)!.map(Number) as [number, number, number];
  const l = lightness / 100;
  const chroma = (1 - Math.abs(2 * l - 1)) * saturation / 100;
  const secondary = chroma * (1 - Math.abs((h / 60) % 2 - 1));
  const offset = l - chroma / 2;
  const sectors = [[chroma, secondary, 0], [secondary, chroma, 0], [0, chroma, secondary],
    [0, secondary, chroma], [secondary, 0, chroma], [chroma, 0, secondary]];
  // Round channels to the values a browser can display in an 8-bit sRGB surface.
  return sectors[Math.floor(h / 60)]!.map((channel) => Math.round((channel + offset) * 255));
}

function luminance(rgb: number[]) {
  const weights = [0.2126, 0.7152, 0.0722];
  return rgb.reduce((total, channel, index) => {
    const srgb = channel / 255;
    const linear = srgb <= 0.04045 ? srgb / 12.92 : ((srgb + 0.055) / 1.055) ** 2.4;
    return total + linear * weights[index]!;
  }, 0);
}

it.each([
  ["light", "#FFFFFF", [255, 255, 255]],
  ["dark", "#191918", [25, 25, 24]],
] as const)("keeps all 360 %s accents and hover states readable with %s", (theme, ink, rgb) => {
  const foreground = luminance([...rgb]);
  for (let hue = 0; hue < 360; hue += 1) {
    const colors = adaptiveAccent(hue, theme);
    expect(colors["--pf-on-accent"]).toBe(ink);
    expect(colors["--pf-on-accent-hover"]).toBe(ink);
    for (const token of ["--pf-accent", "--pf-accent-hover"] as const) {
      const background = luminance(hslToRgb(colors[token]));
      const ratio = (Math.max(foreground, background) + 0.05) / (Math.min(foreground, background) + 0.05);
      expect(ratio, `${theme} hue ${hue} ${token}`).toBeGreaterThanOrEqual(4.5);
    }
  }
});
