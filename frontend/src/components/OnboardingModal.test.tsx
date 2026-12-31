// @vitest-environment jsdom
import { domAnimation, LazyMotion } from "motion/react";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../lib/api";
import { OnboardingModal } from "./OnboardingModal";

describe("OnboardingModal VLM vs text-only guidance", () => {
  let host: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
    vi.stubGlobal("matchMedia", (media: string) => ({
      media, matches: false, addEventListener: () => {}, removeEventListener: () => {},
    }));
    vi.stubGlobal("CSS", { supports: () => true });
    Object.defineProperties(HTMLDialogElement.prototype, {
      showModal: { configurable: true, value(this: HTMLDialogElement) { this.open = true; } },
      close: { configurable: true, value(this: HTMLDialogElement) { this.open = false; } },
    });
    host = document.body.appendChild(document.createElement("div"));
    root = createRoot(host);
  });

  afterEach(() => {
    act(() => root.unmount());
    host.remove();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  const buttonByText = (label: string) =>
    [...host.querySelectorAll<HTMLButtonElement>("button")].find((btn) => btn.textContent?.trim() === label);

  it("distinguishes DeepSeek text-only guidance from VLM-capable presets", async () => {
    vi.spyOn(api, "getCommunityCatalog").mockResolvedValue({
      configured: false, reachable: false, items: [], error: null,
    });
    await act(async () => root.render(
      <LazyMotion features={domAnimation}>
        <OnboardingModal onClose={vi.fn()} onSettingsSaved={vi.fn()} onImported={vi.fn().mockResolvedValue(undefined)} />
      </LazyMotion>,
    ));

    const cap = () => host.querySelector(".pf-onboarding-capability")!;
    expect(cap().getAttribute("data-capability")).toBe("text");
    expect(cap().textContent).toContain("纯文本模型");
    expect(cap().textContent).toContain("arXiv HTML");
    expect(cap().textContent).toContain("VLM");

    await act(async () => buttonByText("OpenAI")!.click());
    expect(cap().getAttribute("data-capability")).toBe("vlm");
    expect(cap().textContent).toContain("支持视觉 (VLM)");

    await act(async () => buttonByText("OpenRouter")!.click());
    expect(cap().getAttribute("data-capability")).toBe("vlm");

    await act(async () => buttonByText("火山引擎方舟")!.click());
    expect(cap().getAttribute("data-capability")).toBe("vlm");

    await act(async () => buttonByText("自定义接口")!.click());
    expect(cap().getAttribute("data-capability")).toBe("custom");
    expect(cap().textContent).toContain("Ollama");
  });
});
